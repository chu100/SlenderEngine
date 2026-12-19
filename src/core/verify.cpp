// src/core/verify.cpp - see include/slender/core/verify.hpp.
// HostGraphLaunch (the graph launched by the calling thread, or by a helper thread so this one can serve the doorbells): CUDA builds,
// and HIP gfx103+ builds on Windows & Linux (SLENDER_VERIFY_ASYNC_LAUNCH=1 launches from a helper thread; SLENDER_LAUNCH_PROBE=1 logs the launch timing).
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
#define SLENDER_VERIFY_HGL 1
#endif
#include "slender/core/batch_rows.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/defaults_026.hpp"
#include "slender/platform/slender_env.hpp"
#include "slender/kernels/gfx_arch.hpp"
#include "slender/core/verify.hpp"
#include "slender/core/layer_split_p2p.hpp"
#include "slender/core/expert_cache.hpp"
#include "slender/core/shared_kv_pool.hpp"
#include "slender/core/window_evict.hpp"
#include "slender/core/expert_nibble.hpp"
#include "slender/core/pin_budget.hpp"
#include "slender/core/tap_plan.hpp"
#if defined(SLENDER_VERIFY_HGL)
#include "slender/core/host_graph_launch.hpp"
#endif
#include "slender/core/remote_expert_opt.hpp"
#include "slender/core/dma_batch.hpp"
#include "slender/core/spec_prob.hpp"
#include "slender/core/spec_proposal.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#endif

#include "slender/core/native_head.hpp"
#include "slender/core/on_device.hpp"
#include "slender/core/p2p.hpp"
#include "slender/core/peer_experts.hpp"
#include "slender/core/p2p_expert_pool.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/cpu/expert_layout.hpp"
#include "slender/kernels/cpu/hadamard.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/native_router.hpp"
#include "slender/kernels/native_moe.hpp"
#include "slender/kernels/cpu/expert.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/qsa_prompt_attn.hpp"
#include "slender/kernels/fused_gdn.hpp"
#include "slender/kernels/fused_gr.hpp"
#include "slender/kernels/route_prior.hpp"
#include "slender/kernels/cvec.hpp"
#include "slender/kernels/gr.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/dense_i8_tc.hpp"
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_dense_gemv.hpp"
#endif
#if !defined(SLENDER_GPU_METAL)
#include "slender/kernels/ple_p2p.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"
#include "slender/kernels/vhead_bitplane.hpp"
#endif
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
namespace slender::kernels {
void q80_bp_set_thread_nonfinite(uint32_t* out_nonfinite, int nonfinite_stride) noexcept;
}  // namespace slender::kernels
#endif
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
namespace slender::kernels {
void native_router_topk_doorbell_hitplan(const float* logits, int32_t* ids, float* weights,
                                         int n_expert, int k, int n_tok,
                                         const float* x, int64_t n_x, float* x_out, int32_t* ids_out,
                                         uint32_t* d_seq, uint32_t ring,
                                         const int32_t* res_layer, const uint8_t* cache_base,
                                         const unsigned long long* slot_off, long long blob,
                                         int32_t* hit_pl, long long capx, void* stream,
                                         uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl);
bool shared_expert_q8_0_inline_supported();
bool shared_expert_q8_0_inline(int n_tok, const float* x_f32, const void* x_q8_1,
                               const void* w_gate, const void* w_up, const void* w_down,
                               void* sh_hq, float* sh_out, void* stream);
}  // namespace slender::kernels
#endif
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
namespace slender::kernels {
bool hip_router_topk_doorbell_hitplan_supported(int n_expert, int k, int n_tok);
void hip_router_topk_doorbell_hitplan(const float* logits, int32_t* ids, float* weights,
                                      int n_expert, int k, int n_tok,
                                      const float* x, int64_t n_x, float* x_out, int32_t* ids_out,
                                      uint32_t* d_seq, uint32_t ring,
                                      const int32_t* res_layer, const uint8_t* cache_base,
                                      const unsigned long long* slot_off, long long blob,
                                      int32_t* hit_pl, long long capx, void* stream);
}  // namespace slender::kernels
#endif
#if !defined(SLENDER_GPU_METAL)
namespace slender::kernels {
void write_u32_max(uint32_t* d_flag, uint32_t value, void* stream);
void wait_flag_ge_dual(const uint32_t* d_flag, const uint32_t* m_flag, uint32_t value, const uint32_t* skip,
                       unsigned long long* t_in, unsigned long long* t_out, void* stream);
void wait_copy_i32_unless_cond(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               const uint32_t* skip, unsigned long long* t_out,
                               unsigned long long cond_fetch, unsigned long long cond_run, void* stream);
}  // namespace slender::kernels
#endif
#include "slender/core/dispatch_stats.hpp"
#include "slender/kernels/native_gr_postops.hpp"
#include "slender/kernels/native_ple_postops.hpp"
#include "slender/kernels/native_qsa.hpp"
#include "slender/kernels/native_qsa_indexer.hpp"
#include "slender/kernels/native_rope.hpp"
#include "slender/kernels/ngram.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/ple.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/qsa_decode_attn.hpp"
#include "slender/kernels/qsa_select.hpp"
#include "slender/kernels/qsa_wht_indexer.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/rope.hpp"
#include "slender/kernels/s2_expert_grouped.hpp"
#include "slender/kernels/sampler.hpp"
#include "slender/core/progress.hpp"
#include "slender/kernels/shared_expert.hpp"
#include "slender/kernels/lora.hpp"
#include "slender/kernels/verify_kernels.hpp"
#if defined(SLENDER_HAVE_DFLASH2)
#include "slender/kernels/dflash2.hpp"
#endif

#include <algorithm>
#include <random>
#include <fstream>
#include <sstream>
#include <atomic>
#include <condition_variable>
#include <map>
#include <set>
#include <mutex>
#include <unordered_map>
#include <string>
#include <optional>
#include <thread>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include "slender/platform/cpu_relax.hpp"

#if defined(SLENDER_GPU_METAL)
// The Metal backend's decode window (metal/src/engine/window.cpp): this file's init/run/commit hand over to it.
namespace slender::metal_engine {
void window_destroy(void* w);
void* window_create();
bool window_init(void* w, const slender::core::ModelGeometry& g, slender::core::SessionState& ss, int max_t, int64_t max_cells,
                 int64_t* n_vocab, std::string& err);
bool window_run(void* w, int T, const int32_t* tokens, int64_t pos0, bool head, int32_t* out, std::string& err);
bool window_commit(void* w, int n_keep, std::string& err);
bool window_copy_logits(void* w, int t, float* host);
void window_set_sampling(void* w, const slender::kernels::SamplerParams* sp, const int32_t* hist, int hist_len);
bool window_sample_slot_row(void* w, int row, const slender::kernels::SamplerParams& sp, const int32_t* hist, int hist_len, int32_t* tok, std::string& err);
bool window_init_slots(void* w, const std::vector<slender::core::SessionState*>& slots, std::string& err);
bool window_run_slots(void* w, const int* rows, int S, const int32_t* tokens, const int64_t* pos, int32_t* out, std::string& err);
bool window_taps(void* w, const std::vector<int>& layers, const float** tap_dev, std::string& err);   // dflash2.inc
}  // namespace slender::metal_engine
#endif

namespace slender::core {
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = std::getenv("SLENDER_VERIFY_DEBUG") != nullptr;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
inline bool device_is_sm89_or_sm120() {
    if (slender::qwen_defaults_026()) return false;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        const int cc = ok ? 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr) : 0;
        const char* nv_off = std::getenv("SLENDER_NV_DEFAULTS");
        const char* sm70_off = std::getenv("SLENDER_SM70_PERF");
        const char* sm89_off = std::getenv("SLENDER_SM89_PERF");
        const bool allow_nv = !(nv_off != nullptr && nv_off[0] == '0');
        const bool allow_70 = allow_nv && !(sm70_off != nullptr && sm70_off[0] == '0');
        const bool allow_89 = allow_nv && !(sm89_off != nullptr && sm89_off[0] == '0');
        const bool is_70 = cc == 70 && allow_70;
        const bool is_89 = cc == 89 && allow_89;
        const bool is_120 = allow_nv && slender::sm120_default(maj, mnr);
        per_dev[dev] = (is_70 || is_89 || is_120) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}
// L2 cache residency pinning for contiguous GDN state (sm_80+, SLENDER_L2_PIN=0 disables).
inline bool l2_pin_on() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_L2_PIN");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return !slender::qwen_defaults_026();
}
#endif
inline bool g_lfuse() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_LFUSE");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    return device_is_sm89_or_sm120();
#else
    return false;
#endif
}
inline bool fuse_head_gr_on() {
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_HEAD_GR");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    return true;
#elif !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    return device_is_sm89_or_sm120();
#else
    return false;
#endif
}
// SLENDER_ROUTE_RESIDENT=<margin logits> (+ SLENDER_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemset(p, 0, 8 * sizeof(unsigned long long)) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                for (const auto& kv : c.blocks) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};   // (the counter block allocated above: 8 words)
                    if (cudaSetDevice(kv.first) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
                        cudaMemcpy(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (c.blocks.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, c.margin, c.lo, c.hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
// SLENDER_ROUTE_RESIDENT_RANDOM=<seed> (+ SLENDER_ROUTE_RESIDENT_RANDOM_PCT=<share of experts per layer, default 9>):
// research control for SLENDER_ROUTE_RESIDENT (SUB-KLD).  The swap targets come from a FIXED RANDOM set of experts per
// layer instead of the ones resident in VRAM: the same mechanism with "what happens to be resident" replaced by "any
// set of that size".  Changes the output; the dispatch plan still uses the real residency.  One GPU only.
std::atomic<int32_t*> g_rr_random{nullptr};
void rr_random_init(int n_layers, int n_expert) {
    // MIX-REAP SLENDER_ROUTE_KEEP=<file> (opt-in, changes the output): a keep list, one line per layer "layer id id ...". With
    // SLENDER_ROUTE_RESIDENT=1e30 and SLENDER_ROUTE_RESIDENT_RANKS=0-9, every pick outside the list is replaced by the best kept
    // expert not already picked and the weights become the softmax of the selected logits: the top 10 among the kept experts with
    // the router's renormalisation, i.e. a pruned model's routing (the softmax denominator cancels).  Same table as the random control.
    if (const char* kf = std::getenv("SLENDER_ROUTE_KEEP"); kf != nullptr && *kf != 0 && g_rr_random.load() == nullptr && n_layers > 0) {
        std::vector<int32_t> h((size_t) n_layers * (size_t) n_expert, -1);
        std::ifstream in(kf);
        std::string line;
        int layers_read = 0;
        long long kept = 0;
        while (std::getline(in, line)) {
            std::istringstream ss(line);
            int l = -1, e = -1;
            if (!(ss >> l) || l < 0 || l >= n_layers) continue;
            ++layers_read;
            while (ss >> e)
                if (e >= 0 && e < n_expert) { h[(size_t) l * (size_t) n_expert + (size_t) e] = 0; ++kept; }
        }
        int32_t* d = nullptr;
        if (layers_read != n_layers || cudaMalloc((void**) &d, h.size() * sizeof(int32_t)) != cudaSuccess ||
            cudaMemcpy(d, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d != nullptr) cudaFree(d);
            std::fprintf(stderr, "route-resident: SLENDER_ROUTE_KEEP=%s could not be used (%d of %d layers read)\n", kf, layers_read, n_layers);
            return;
        }
        g_rr_random.store(d);
        std::fprintf(stderr, "route-resident: SLENDER_ROUTE_KEEP=%s is on: routing among %lld kept experts (%d layers; changes the output)\n",
                     kf, kept, layers_read);
        return;
    }
    const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_RANDOM");
    if (v == nullptr || g_rr_random.load() != nullptr || n_layers <= 0 || n_expert <= 0) return;
    const unsigned seed = (unsigned) std::strtoul(v, nullptr, 10);
    double pct = 9.0;
    if (const char* p = std::getenv("SLENDER_ROUTE_RESIDENT_RANDOM_PCT")) pct = std::atof(p);
    const int keep = std::clamp((int) std::lround(pct / 100.0 * n_expert), 1, n_expert);
    std::vector<int32_t> h((size_t) n_layers * (size_t) n_expert, -1);
    std::vector<int> perm((size_t) n_expert);
    for (int l = 0; l < n_layers; ++l) {
        std::mt19937 rng(seed * 1000003u + (unsigned) l);
        for (int e = 0; e < n_expert; ++e) perm[(size_t) e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int q = 0; q < keep; ++q) h[(size_t) l * (size_t) n_expert + (size_t) perm[(size_t) q]] = 0;
    }
    int32_t* d = nullptr;
    if (cudaMalloc((void**) &d, h.size() * sizeof(int32_t)) != cudaSuccess ||
        cudaMemcpy(d, h.data(), h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        if (d != nullptr) cudaFree(d);
        std::fprintf(stderr, "route-resident: the random table could not be made; SLENDER_ROUTE_RESIDENT_RANDOM is off\n");
        return;
    }
    g_rr_random.store(d);
    std::fprintf(stderr, "route-resident: SLENDER_ROUTE_RESIDENT_RANDOM=%u is on: swap targets from a fixed random %d of %d experts "
                         "per layer (research control, changes the output)\n", seed, keep, n_expert);
}
// ROUTE70 (research, opt-in, changes the output; drop mode): SLENDER_ROUTE_RESIDENT_LAYER_LO="a-b:R[,c-d:R]" sets the lowest dropped rank
// per layer (R 10 = nothing dropped there); unlisted layers keep SLENDER_ROUTE_RESIDENT_RANKS' low end.  SLENDER_ROUTE_RESIDENT_WMAX=w also
// drops any non-resident entry whose router weight is below w (any rank).  Both act on the per-entry weights (verify router only).
inline int rr_layer_lo(int64_t l, int dflt) {
    static const std::vector<int> tab = [] {
        std::vector<int> t(256, -1);
        const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_LAYER_LO");
        if (v == nullptr || *v == 0) return t;
        const std::string s = v;
        for (size_t from = 0; from < s.size();) {
            size_t c = s.find(',', from);
            if (c == std::string::npos) c = s.size();
            const std::string part = s.substr(from, c - from);
            from = c + 1;
            const size_t colon = part.find(':'), dash = part.find('-');
            if (colon == std::string::npos) continue;
            const int a = std::atoi(part.c_str());
            const int b = (dash != std::string::npos && dash < colon) ? std::atoi(part.c_str() + dash + 1) : a;
            const int r = std::atoi(part.c_str() + colon + 1);
            for (int q = std::max(0, a); q <= std::min(255, b); ++q) t[(size_t) q] = r;
        }
        std::fprintf(stderr, "route-resident: SLENDER_ROUTE_RESIDENT_LAYER_LO=%s (per-layer lowest dropped rank)\n", v);
        return t;
    }();
    return (l >= 0 && l < (int64_t) tab.size() && tab[(size_t) l] >= 0) ? tab[(size_t) l] : dflt;
}
// SLENDER_ROUTE_RESIDENT_LAYER_WMAX="a-b:w[,c-d:w]" (ROUTE70): per-layer weight threshold; unlisted layers keep SLENDER_ROUTE_RESIDENT_WMAX.
inline float rr_layer_wmax(int64_t l, float dflt) {
    static const std::vector<float> tab = [] {
        std::vector<float> t(256, -1.0f);
        const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_LAYER_WMAX");
        if (v == nullptr || *v == 0) return t;
        const std::string s = v;
        for (size_t from = 0; from < s.size();) {
            size_t c = s.find(',', from);
            if (c == std::string::npos) c = s.size();
            const std::string part = s.substr(from, c - from);
            from = c + 1;
            const size_t colon = part.find(':'), dash = part.find('-');
            if (colon == std::string::npos) continue;
            const int a = std::atoi(part.c_str());
            const int b = (dash != std::string::npos && dash < colon) ? std::atoi(part.c_str() + dash + 1) : a;
            const float w = (float) std::atof(part.c_str() + colon + 1);
            for (int q = std::max(0, a); q <= std::min(255, b); ++q) t[(size_t) q] = w;
        }
        std::fprintf(stderr, "route-resident: SLENDER_ROUTE_RESIDENT_LAYER_WMAX=%s (per-layer weight threshold)\n", v);
        return t;
    }();
    return (l >= 0 && l < (int64_t) tab.size() && tab[(size_t) l] >= 0.0f) ? tab[(size_t) l] : dflt;
}
inline float rr_wmax() {
    static const float w = [] {
        const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_WMAX");
        const float x = v != nullptr ? (float) std::atof(v) : 0.0f;
        if (x > 0.0f) std::fprintf(stderr, "route-resident: SLENDER_ROUTE_RESIDENT_WMAX=%g (non-resident entries below this weight dropped)\n", x);
        return x > 0.0f ? x : 0.0f;
    }();
    return w;
}
// SLENDER_ROUTE_RESIDENT_DROP=1 (SUB-KLD research): the non-allowed tail entries are dropped (weight 0) instead of swapped
inline int g_rr_drop() { static const int on = [] { const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_DROP"); return v != nullptr ? std::clamp(std::atoi(v), 0, 2) : 0; }(); return on; }
RouteResidentCfg& route_resident_cfg() {
    static RouteResidentCfg c;
    static const bool parsed = [] {
        if (const char* v = std::getenv("SLENDER_ROUTE_RESIDENT")) c.margin = (float) std::atof(v);
        if (const char* v = std::getenv("SLENDER_ROUTE_RESIDENT_RANKS")) std::sscanf(v, "%d-%d", &c.lo, &c.hi);
        return true;
    }();
    (void) parsed;
    return c;
}
inline bool g_lfuse_gate() { static const bool on = [] { const char* v = std::getenv("SLENDER_LFUSE_GATE"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_lfuse_pair() { static const bool on = [] { const char* v = std::getenv("SLENDER_LFUSE_PAIR"); return v == nullptr || v[0] != '0'; }(); return on; }
inline bool g_qdedup() { static const bool on = [] { const char* v = std::getenv("SLENDER_VERIFY_QDEDUP"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
// S26 SLENDER_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); SLENDER_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { static const bool on = [] { const char* v = std::getenv("SLENDER_MMVQ_IL"); return v == nullptr || v[0] != '0'; }(); return on; }
// SLENDER_SELECT_LONG=1 (opt-in): a window graph past select_long_at() cells takes the long-context QSA select
// (qsa_block_topk_long's multi-CTA top-k through topk_scratch_, qsa_block_scores_long's shuffle-free decode scorer;
// both compute capability 6.x by default, the same ids and score bits).  Each costs ~6 more kernels a call, which only
// a longer context pays back (4x GP100: 0.5 ms a window more at 1K, even at 30K, 4.0-4.7 ms less at 300K), so the
// verifier keeps a second set of window graphs for it.  Off: no scratch, no second graphs.
inline bool select_long_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (slender::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {   // a build without the multi-CTA kernels: no second graphs
            std::fprintf(stderr, "slender verify: SLENDER_SELECT_LONG=1 needs the CUDA build with SLENDER_EXPERIMENTAL_SM60; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
}
// SLENDER_SELECT_LONG_AT: the threshold in cells (default 65536; 0: always)
inline int64_t select_long_at() {
    static const int64_t at = [] {
        const char* v = std::getenv("SLENDER_SELECT_LONG_AT");
        return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) 65536;
    }();
    return at;
}
// Queue 6.15 (SLENDER_QSA_MTP_SHARE, default ON = 1, =0 opts out): share row 0's QSA top-k KV selection across rows
// 1..n-1 of the SAME contiguous speculative verify chain (appending newly added causal positions pos_0+1..pos_0+r;
// exact identity when seq_len <= topk), skipping redundant indexer GEMV + top-k sort on rows 1..n-1.
// In batched verify (--batch-mtp), sharing is strictly restricted to contiguous rows belonging to the SAME slot.
inline bool qsa_mtp_share_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_MTP_SHARE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
// Queue 6.15 (SLENDER_QSA_PRETRANSLATE, default ON = 1, =0 opts out): translate selected logical cell IDs through the
// page table once per QSA layer (qsa_translate_slots) before decode attention so attention avoids redundant per-head
// and per-split page-table indirections.
inline bool qsa_pretranslate_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_PRETRANSLATE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
// 143-amdk: SLENDER_QFUSE_HC - only the hyper-connection read writes its consumer's q8_1 image (not the GDN recurrence):
// HIP gfx12 and CUDA sm_89/sm_120 default (=0 / 1 forces off / on)
inline bool g_qfuse_hc() {
#if defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QFUSE_HC");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static std::atomic<int8_t> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int8_t cached = per_dev[dev].load(std::memory_order_acquire);
    if (cached == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        slender::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        cached = ok ? 1 : -1;
        per_dev[dev].store(cached, std::memory_order_release);
    }
    return cached > 0;
#elif !defined(SLENDER_GPU_METAL)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_QFUSE_HC");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_sm89_or_sm120();
#else
    return false;
#endif
}
// SLENDER_GRAPH_PRIO=1 (CUDA sm_89/sm_120 default; =0 disables): the window graph's kernel nodes keep their capturing
// stream's priority (side_ high, cs_/side2_ mid, sh_cs_ low).  0: every node at the launch stream's priority.
[[maybe_unused]] inline bool graph_prio_on() {   // (every HIP caller is guarded off)
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_GRAPH_PRIO");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_sm89_or_sm120();
#endif
}
// SLENDER_GRAPH_PRIO: the capture and graph queries by CUDA version (13 renamed the edge-data forms: the same split as
// verify_kernels.cu's and the PDL edge check above).  Nothing is returned for the edge data.
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif
// fork 34a35db + b063c13 (Eddoursul), SLENDER_SIDE_MIXER=1 / =2: the mixer's work that reads only the layer's input on
// branches of the window's graph (bitwise the same outputs); 0 = in line, and no branch stream is created.  Unset: 2 on a
// compute capability 12.0 card (sm120_series.hpp; SLENDER_SM120_PERF=0 turns it off), 0 elsewhere.
inline int g_side_mixer() {
    static const int env = [] { const char* v = std::getenv("SLENDER_SIDE_MIXER"); return v ? std::max(0, std::min(2, std::atoi(v))) : -1; }();
    if (env >= 0) return env;
#if defined(SLENDER_USE_HIP) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok && slender::sm120_default(maj, mnr) ? 2 : 0);
    }
    return per_dev[dev] - 1;
#endif
}
// SLENDER_ROUTE_PRIOR=lambda: residency-biased routing (the top-10 picked again with a logit bonus for the resident
// experts; route_prior.cu).  OFF unless asked for (SLENDER_ROUTE_PRIOR=1.5, slender::kRoutePriorSmallCard in sm120_series.hpp, is the value the
// app's Expert-settings row writes): 0.2.7 turned 1.5 on by itself on a discrete NVIDIA card of 13 GiB or less, and the owner took that default
// back on 2026-10-29 (#4402: repetition loops and weaker results in long agent sessions).  With nothing set this is 0.2.6's behaviour, exactly.
// Measured on an RTX 3060 12 GB only (IQ3_XXS; at 1.5 story +15%, code +37% decode against off).  Any value in the variable wins on every card.
// The value is read once.
inline float g_route_prior() {
    static const char* const env_s = std::getenv("SLENDER_ROUTE_PRIOR");
    static const float lambda = slender::route_prior_resolve(env_s, false, false, 0.0);
    return lambda;
}
inline bool g_qfuse() { static const bool on = [] { const char* v = std::getenv("SLENDER_QFUSE"); return v != nullptr && std::atoi(v) != 0; }(); return on; }
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   SLENDER_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   SLENDER_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] != 0 && e[0] != '0';
}
bool env_default_on(const char* name) {
    const char* e = std::getenv(name);
    return e == nullptr || e[0] == 0 || e[0] != '0';
}
#if defined(SLENDER_USE_HIP)
const bool g_coherent = env_on("SLENDER_VERIFY_COHERENT");
const bool g_doorbell_store = env_default_on("SLENDER_DOORBELL_STORE");
#endif
const bool g_trace = env_on("SLENDER_VERIFY_TRACE");
// SLENDER_LAUNCH_PROBE (STRIX-TDR): process start, and the first windows' launch timing
const Clock::time_point g_proc_t0 = Clock::now();
Clock::time_point probe_proc_t0() { return g_proc_t0; }
const bool g_no_multi_gr = env_on("SLENDER_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("SLENDER_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// SLENDER_BATCH_SELF_COMMIT (default ON; =0 disables): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
// Read at the first use, not at program start: the engine sets the Windows gfx1151 parallel-request defaults (arch_defaults.cpp) in main(),
// after namespace-scope constants are initialised, so a constant here would never see them.
bool batch_self_commit_on() { static const bool v = env_default_on("SLENDER_BATCH_SELF_COMMIT"); return v; }
#define g_batch_self_commit (batch_self_commit_on())
// SLENDER_QSA_SLOTS (default ON; =0 disables): in a batch window, a QSA layer's block scores, top-k and attention run as batched launches
// over the window's rows (up to kQsaAttnMaxSlots = 16 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
bool qsa_slots_on() { static const bool v = env_default_on("SLENDER_QSA_SLOTS"); return v; }
#define g_qsa_slots (qsa_slots_on())
// SLENDER_BATCH_GDN_GROUPS (default ON; =0 disables): in a batch window, all slots' GDN recurrences run in one launch (up to kGdnMaxGroups = 16).
bool batch_gdn_groups_on() { static const bool v = env_default_on("SLENDER_BATCH_GDN_GROUPS"); return v; }

// every row of a batch window is another slot's (no slot has proposal rows)
bool one_row_per_slot(const int* rows, int S) {
    for (int i = 0; i < S; ++i)
        for (int j = i + 1; j < S; ++j)
            if (rows[i] == rows[j]) return false;
    return S >= 1;
}
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }
// SLENDER_BATCH_PLE_POST (default ON; =0 disables): in a batch window, Layer 1 PLE post-projection norms, gate,
// broadcast, dilated conv + residual and per-slot history advance run in 6 launches total (vs 7 * B).
bool batch_ple_post_on() { static const bool v = env_default_on("SLENDER_BATCH_PLE_POST"); return v; }
// Deferred PLE gather state for run_slot_rows: stage_batch prefetches all S*16 NVMe rows asynchronously and returns
// without blocking, so cudaGraphLaunch runs Layer 0 in parallel with NVMe DMA; run_slot_rows collects before *flag = 1.
struct DeferPleBatch {
    uint32_t rows[slender::kernels::kVerifyMaxT * slender::kernels::PLE_N_HEADS] = {};
    bool deferred = false;
};
thread_local DeferPleBatch* t_defer_ple = nullptr;

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  SLENDER_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets SLENDER_SH_STREAM=1 on Linux.  On Windows gfx1151 the fork is slower (0.2.7,
// Qwen IQ3_S: decode -6.4% with it, ids identical), so there the table leaves it out and this default (off on HIP) applies.
// Read on first use, after that table ran.
bool sh_stream_on() {
    static const bool on = [] {
        if (const char* v = std::getenv("SLENDER_SH_STREAM")) return v[0] != '0';
#if defined(SLENDER_USE_HIP)
        return false;
#else
        return true;
#endif
    }();
    return on;
}

#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
bool device_is_rdna_discrete() {
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (slender::kernels::gfx_arch_is_gfx103(p.gcnArchName) ||
                         slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1100") ||
                         slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") ||
                         slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1102") ||
                         slender::kernels::gfx_arch_is_gfx12(p.gcnArchName));
        per_dev[dev] = ok ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

// Pillar A09 (SLENDER_HIP_SDMA_STAGE, default ON = 1 on HIP, 0 disables): zero-fork host-signaled SDMA
// staging overlap in pcie_mode == 2. Overlaps PCIe blob DMA on a dedicated high-priority SDMA stream
// (`copy_`) with VRAM hits & CPU misses without triggering ROCm hipGraph cross-stream fork penalties (#816).
bool hip_sdma_stage_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_SDMA_STAGE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}
#endif

// Queue 9.1 (SLENDER_PCIE_OVERLAP, default ON = 1 on CUDA, opt-in on HIP): overlap narrow-grid fetch_blobs on a side
// stream (`pcie_cs_`) with VRAM grouped experts when `pcie_mode == 2`.  HIP keeps it opt-in by default because
// cross-stream hipGraph forks cost more than they save on RDNA2/RDNA4 (#816); single-stream gpu_hit_plan runs instead.
bool pcie_overlap_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#elif defined(SLENDER_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PCIE_OVERLAP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PCIE_OVERLAP");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Queue 9.4 (SLENDER_GPU_HIT_PLAN): -1 = auto (enabled when pcie_frac_hint_ == 0.0 so resident VRAM hits launch
// immediately without a host roundtrip on m_flagA_), 1 = force ON, 0 = force OFF.  On HIP gfx103 (RDNA2, single-stream
// cs_ with zero hipGraph cross-stream forks), defaults ON = 1 so VRAM hits overlap with host planning & CPU misses.
int gpu_hit_plan_mode() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#elif defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_GPU_HIT_PLAN");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env >= 0) return env;
    return device_is_rdna_discrete() ? 1 : 0;
#else
    static const int mode = [] {
        const char* v = std::getenv("SLENDER_GPU_HIT_PLAN");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
#endif
}

bool df2_overlap_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL) || !defined(CUDART_VERSION) || CUDART_VERSION < 11010
    return false;
#else
    static const bool on = [] {
        const char* e = slender::env_get("DF2_OVERLAP");
        if (e == nullptr) return true;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || !slender::env_truthy(e));
    }();
    return on;
#endif
}

// Queue 9.6 (SLENDER_GPU_HIT_OVERLAP, default ON = 1 on CUDA, opt-in on HIP): 3-way per-layer concurrency combining
// GPU-side resident hit planning on `cs_` (gp_mid) with host plan wait + narrow-grid PCIe blob staging on `pcie_cs_`
// (gp_hi), while the CPU pool computes CPU misses concurrently.  =0 disables for A/B.
bool gpu_hit_overlap_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#elif defined(SLENDER_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_GPU_HIT_OVERLAP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_GPU_HIT_OVERLAP");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Wave 4A (SLENDER_ALL_HIT_BYPASS, opt-in = 1 on CUDA): in partial-VRAM gpu_hit_overlap graphs, when a layer's
// routed experts are 100% resident in VRAM (`s_any_miss == 0`), skip x/ids PCIe copy, set *skip = ring and
// gpu_handled[ring - 1] = 1 so pcie_cs_, combine, and the host pool all fast-bypass.  Default OFF (=0): live
// sm_120 A/B showed the extra +80 prio -5 graph nodes cost +0.06..0.53 ms on UD-Q4_K_M and EXL3-16.5G.
bool all_hit_bypass_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_ALL_HIT_BYPASS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#endif
}

// S04 (SLENDER_MIXED_LOOKAHEAD, default 1 ON on CUDA, =0 disables mixed LUT, =2 also opts in to Mode-2 lookahead):
// unlocks mixed-expert per-tier blob-byte LUT (d_expert_tier_ + d_tier_bytes_) for cross-layer lookahead and
// zero-doorbell paging on mixed-expert packs (e.g. EXL3-16.5G). Speculative Mode-2 cross-layer prefetch itself
// remains opt-in via SLENDER_EXPERT_LOOKAHEAD=1|2, SLENDER_LOOKAHEAD_PRECOPY=1, or SLENDER_MIXED_LOOKAHEAD=2
// because linear L->L+1 router prediction only reaches ~10-17% precision on Qwen4 (net-negative on PCIe 4x8).
int mixed_lookahead_mode() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static const int mode = [] {
        const char* v = slender::env_get("MIXED_LOOKAHEAD");
        return (v == nullptr || v[0] == '\0') ? 1 : std::atoi(v);
    }();
    return mode;
#endif
}

bool mixed_lookahead_on() {
    return mixed_lookahead_mode() != 0;
}

// S04 (SLENDER_UNIFIED_MOE_DISPATCH: -1=auto, 1=force ON, 0=OFF): appends PCIe-staged expert pointers directly onto
// the routed VRAM hit list so ONE grouped MoE launch computes both VRAM hits and PCIe-landed experts (eliminating
// 120 empty PCIe grouped + rebase + resident_hits_plan nodes per window). In auto mode, enables on non-sh9 layers
// with inline Q8_0 shared expert (where run_sh_inline() hides 100% of m_flagA_ latency, e.g. EXL3-16.5G) when demand
// PCIe is infrequent; otherwise preserves full VRAM-hit/PCIe overlap while fused fetch_blobs_narrow still eliminates
// 40 rebase_ptrs nodes via last-block in-place rebase.
int unified_moe_dispatch_mode() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static const int mode = [] {
        const char* v = slender::env_get("UNIFIED_MOE_DISPATCH");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
#endif
}

// Queue 9.2 + Wave 2D + S04 (SLENDER_EXPERT_LOOKAHEAD, default 0 opt-in): L->L+1 lookahead expert pre-copy into a
// 2-buffer ping-pong VRAM staging region on `pcie_cs_`, matched by exact 64-bit UVA pointer equality.
//   0 = off
//   1 = post-MoE pre-attn (fork in pre(l) right after gr_read_group(0), overlap with layer l attention/GDN)
//   2 = post-attn (fork in post(l) right after ev_pcie_join_, overlap with layer l combine + layer l+1 attention/GDN)
// Falls back to legacy SLENDER_LOOKAHEAD_PRECOPY (!= 0 -> mode 2) or SLENDER_MIXED_LOOKAHEAD=2.
int expert_lookahead_mode() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static const int mode = [] {
        if (const char* v = slender::env_get("EXPERT_LOOKAHEAD"); v != nullptr && v[0] != '\0') {
            const int m = std::atoi(v);
            return (m == 1 || m == 2) ? m : 0;
        }
        if (const char* leg = std::getenv("SLENDER_LOOKAHEAD_PRECOPY"); leg != nullptr && leg[0] != '\0') {
            return std::atoi(leg) != 0 ? 2 : 0;
        }
        return mixed_lookahead_mode() >= 2 ? 2 : 0;
    }();
    return mode;
#endif
}

int expert_lookahead_cap() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static const int cap = [] {
        if (const char* v = slender::env_get("EXPERT_LOOKAHEAD_CAP"); v != nullptr && v[0] != '\0') {
            return std::clamp(std::atoi(v), 1, 8);
        }
        return -1;   // auto-sized from PCIe link bandwidth & SM count
    }();
    return cap;
#endif
}

int expert_lookahead_min_votes() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 1;
#else
    static const int mv = [] {
        if (const char* v = slender::env_get("EXPERT_LOOKAHEAD_MIN_VOTES"); v != nullptr && v[0] != '\0') {
            return (std::max)(1, std::atoi(v));
        }
        return 1;
    }();
    return mv;
#endif
}

bool expert_lookahead_stats() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = slender::env_get("EXPERT_LOOKAHEAD_STATS");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Queue 9.5 (SLENDER_ZERO_DOORBELL): -1 = auto (enabled when pcie_frac_hint_ >= 0.85 && T <= 4), 1 = force ON, 0 = OFF.
int zero_doorbell_mode() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return 0;
#else
    static const int mode = [] {
        const char* v = std::getenv("SLENDER_ZERO_DOORBELL");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    return mode;
#endif
}

bool foresight_slots_on() {
    const char* v = std::getenv("SLENDER_FS_SLOTS");
    return v != nullptr && std::atoi(v) > 0;
}

bool adapt_evict_sync_disabled() {
    const char* v = std::getenv("SLENDER_ADAPT_EVICT_SYNC");
    return v != nullptr && v[0] == '0';
}

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  SLENDER_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    static const int mode = [] {
        if (const char* v = std::getenv("SLENDER_VERIFY_EARLY_PLE_FLAG")) return std::atoi(v) < 0 ? 0 : std::min(2, std::atoi(v));
#if defined(SLENDER_USE_HIP)
        return 2;
#else
        return 0;
#endif
    }();
    return mode;
}

// A one-token window always keeps its token, so its graph advances the sequence state itself (the GDN conv history
// and recurrence state) and Verifier::commit launches no commit graph after it (eddoursul's fork, F7).  CUDA only:
// HIP keeps the commit graph after every window (SLENDER_ONE_TOKEN_COMMIT=0 does too).
// The head's hyper-connection read for the window's tokens in one launch set (CUDA; HIP: opt-in SLENDER_HEAD_MIX_MULTI=1, which the
// gfx12 table sets; =0 keeps gr_read per token): bitwise the same sums.
bool head_mix_multi_enabled() {
#if defined(SLENDER_USE_HIP)
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HEAD_MIX_MULTI");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HEAD_MIX_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// 143-amdk: the wait for a host flag folded into the copy that follows it (wait_copy_i32_from_mapped,
// copy_rows_from_mapped_after): same reads, same values, one kernel node fewer each.  A dependent kernel costs ~2.4 us in a
// gfx1201 graph whatever it does; measured on gfx12 only, so it is on there by default.  SLENDER_FUSE_WAIT=0 / 1 forces it
// off / on (HIP builds; a CUDA build never fuses).
// the Turing series (SLENDER_SM75_PERF=1, sm75_series.hpp) defaults of the CUDA build's switches below, read per device
bool device_is_sm75() {
#if defined(SLENDER_USE_HIP)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && slender::sm75_default(maj, mnr) ? 2 : 1;   // a Turing card with SLENDER_SM75_PERF=1
    }
    return per_dev[dev] == 2;
#endif
}

bool fuse_wait_on() {
#if defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_WAIT");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                       (slender::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1100") ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1102") ||
                        slender::kernels::gfx_arch_is_gfx103(p.gcnArchName)) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    // CUDA: SLENDER_FUSE_WAIT=1 folds both waits (the plan's and the CPU rows'), =2 only the plan's, =0 neither.  Turing
    // default 2 (RTX 2080 Ti, Flash-Next Q2_0, two runs each: +0.6..+1.4 % decode); the rows' version makes every row
    // block of the copy poll the flag over PCIe and was -1.5 % there, so it stays opt-in.
    static const int env = [] { const char* v = std::getenv("SLENDER_FUSE_WAIT"); return v != nullptr ? std::atoi(v) : -1; }();
    if (env >= 0) return env == 1 || env == 2;
    return device_is_sm75();
#endif
}
// 143-amdk's rows version of the folded wait (copy_rows_from_mapped_after): HIP with fuse_wait_on, CUDA SLENDER_FUSE_WAIT=1
bool fuse_rows_on() {
#if defined(SLENDER_USE_HIP)
    return fuse_wait_on();
#else
    static const bool on = [] { const char* v = std::getenv("SLENDER_FUSE_WAIT"); return v != nullptr && std::atoi(v) == 1; }();
    return on;
#endif
}

// 143-amdk / Queue 11B D6-b / Pillar A08: SLENDER_FUSE_CONVAB - the GDN conv and the a/b projections in one launch (0-ULP exact).
// Default ON on CUDA and HIP RDNA2/3/4 (gfx103x/gfx11xx/gfx120x), saving 30-36 launches/window; SLENDER_FUSE_CONVAB=0 disables.
bool fuse_convab_on() {
#if defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_CONVAB");
        return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p{};
        per_dev[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (slender::kernels::gfx_arch_is_gfx103(p.gcnArchName) ||
                         slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
                         slender::kernels::gfx_arch_is_gfx12(p.gcnArchName))) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#elif defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_CONVAB");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Queue 11B (Item D2-wire): SLENDER_VERIFY_BP_HEAD (default ON = 1 on CUDA when NativeHead::bitplane_ready()).
// Captures the 2-stage 0-ULP exact Q8_0 bit-plane greedy argmax inside non-batch verify graphs (T <= 8), lazily
// materializing full head_logits_ only for sampled/penalized/biased/logprobs/copy_logits requests.
bool verify_bp_head_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_VERIFY_BP_HEAD");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// SLENDER_VERIFY_BP_HEAD_BATCH (default ON = 1 on CUDA): allow 2-stage 0-ULP bit-plane greedy head on
// all-greedy batch windows; sampled/penalized/biased batch windows automatically use single-pass full-logits
// q80_bp_mmvq_inplace directly so they never pay both stages.
// SLENDER_FUSE_WIDE (default ON = 1): lift fuse_router_db / combine_mapped / hits_in_combine caps from 8 to
// kVerifyMaxT (16) for T = 9..16 batch windows (C=8 +MTP). Set =0 to revert to 8.
bool fuse_wide_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_WIDE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool verify_bp_head_batch_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_VERIFY_BP_HEAD_BATCH");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Queue 11B (Item D6-a) / Pillar A09: SLENDER_FUSE_ROUTER_PLAN (default ON = 1 on CUDA & HIP wave32, 0 disables).
// Fuses top-K router + all-resident grouped plan into 1 CTA on all-resident zero-doorbell graphs (0-ULP exact).
bool fuse_router_plan_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_ROUTER_PLAN");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// W5-D1 / Pillar A09: SLENDER_FUSE_ROUTER_DB (default ON = 1 on CUDA & HIP wave32, 0 disables).
// Fuses top-K router + conditional float4 posted-store doorbell publish + resident_hits_plan into 1 CTA under
// partial-VRAM gpu_hit_overlap / gpu_hit_plan graphs (0-ULP exact).
[[maybe_unused]] bool fuse_router_db_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_ROUTER_DB");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// W5-D1 / Wave 5 / Pillar A09: SLENDER_FUSE_COMBINE_MAP (default ON = 1 on CUDA and discrete RDNA2/3/4 HIP, 0 disables).
// Skips copy_rows_from_mapped and reads CPU miss rows directly from mapped m_ymiss_ inside combine_k_vec4_hits_mapped
// (0-ULP exact).
bool fuse_combine_map_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#elif defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_COMBINE_MAP");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_rdna_discrete();
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_COMBINE_MAP");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Wave E2 / Wave 4A / Wave 5 / Pillar A09: SLENDER_FUSE_COMBINE_POLL (default ON = 1 on CUDA and discrete RDNA2/3/4 HIP, 0 disables).
// Folds the m_flag_ poll (and optional m_bal_ GPU timestamp / all-hit skip) directly into combine_k_vec4_hits_mapped,
// eliminating 40 wait_flag_ge / wait_flag_ge_stamped kernel launches per decode window on partial-residency runs (0-ULP exact).
bool fuse_combine_poll_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#elif defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_COMBINE_POLL");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_rdna_discrete();
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_COMBINE_POLL");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Queue 11B (Item D6-b) / P06: SLENDER_FUSE_GDN_QKV_Z (default ON = 1 on CUDA and HIP gfx103+, 0 disables).
// Fuses GDN attn_qkv + attn_gate (z) Q8_0 projections into 1 launch reading shared Q8_1 once (0-ULP exact).
bool fuse_gdn_qkv_z_on() {
#if defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#elif defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_GDN_QKV_Z");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return slender::kernels::hip_dense_gemv_enabled();
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSE_GDN_QKV_Z");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Wave-2 Pillar S07: SLENDER_GDN_CORE_FUSED (default ON = 1 on CUDA sm_80+, 0 disables for A/B).
// Fuses conv1d + SiLU + L2 norm + alpha/beta + exact exp(double) decay + 256-CTA L2::evict_last recurrence +
// gated RMS norm + optional Q8_1 quantize into ONE kernel launch.
bool gdn_core_fused_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_GDN_CORE_FUSED");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// Wave-2 Pillar S07: SLENDER_ROUTER_FUSED (default ON = 1 on CUDA sm_80+, 0 disables for A/B).
// Fuses 128-CTA cooperative BF16/FP32 router GEMV (L2::evict_first) + shared-expert gate + exact Top-K +
// resident plan / conditional doorbell hit-plan into ONE kernel launch.
bool router_fused_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_ROUTER_FUSED");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
#endif
}

// P06: Inline 2-kernel PDL-chained Q8_0 shared expert on cs_ (zero sh_cs_ fork, unlocks PDL=1 on partial-VRAM EXL3).
// Default ON = 1 on CUDA sm_75+, SLENDER_SH_INLINE=0 disables.
bool sh_inline_on() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_SH_INLINE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on && slender::kernels::shared_expert_q8_0_inline_supported();
#else
    return false;
#endif
}

// P06: CUDA 12.4+ hardware-predicated cudaGraphCondTypeIf subgraphs for partial-VRAM PCIe staging & execution.
// Opt-in (=1 enables; default OFF = 0): live sm_120 A/B showed 80 conditional nodes break PDL chains into combine
// (+0.12 ms/tok steady on UD-Q4_K_M) and add +80..143 ms to graph capture vs PDL-overlapped empty launches.
bool cond_graph_on() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_COND_GRAPH");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

// P06: Skip redundant wait_flag_ge(m_flagB_) in pcie_mode != 0 (e.g. pcie_mode == 2 where P.ptr2 / P.counts[2] are
// already published before m_flagA_ with zero DMA on v->copy_). Default ON = 1, SLENDER_SKIP_FLAGB_PCIE2=0 disables.
bool skip_flagb_pcie2_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_SKIP_FLAGB_PCIE2");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

// P06: Off-critical-path PLE gather mode: default (0) defers gather_batch past Layer-0 doorbell (zero pre-doorbell
// block and zero thread-wakeup overhead for RAM-resident PLE); =1 runs gather_batch on a background worker thread
// (useful for slow NVMe/direct PLE); =2 keeps legacy synchronous gather_batch before Layer-0 doorbell.
int ple_gather_mode() {
    static const int m = [] {
        const char* v = std::getenv("SLENDER_ASYNC_PLE");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v);
    }();
    return m;
}

struct PleGatherWorker {
    std::mutex mu;
    std::condition_variable cv_req, cv_done;
    std::thread th;
    std::function<bool(std::string&)> task;
    bool stop = false;
    bool busy = false;
    bool ok = true;
    std::string err;

    void start_locked() {
        if (th.joinable()) return;
        th = std::thread([this] {
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv_req.wait(lk, [this] { return stop || busy; });
                if (stop && !busy) break;
                auto fn = std::move(task);
                lk.unlock();
                std::string local_err;
                const bool r = fn ? fn(local_err) : true;
                lk.lock();
                ok = r;
                err = std::move(local_err);
                busy = false;
                cv_done.notify_all();
            }
        });
    }

    void submit(std::function<bool(std::string&)> fn) {
        std::unique_lock<std::mutex> lk(mu);
        start_locked();
        cv_done.wait(lk, [this] { return !busy; });
        task = std::move(fn);
        ok = true;
        err.clear();
        busy = true;
        cv_req.notify_one();
    }

    bool wait(std::string& out_err) {
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this] { return !busy; });
        if (!ok && out_err.empty()) out_err = err;
        return ok;
    }

    ~PleGatherWorker() {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [this] { return !busy; });
            stop = true;
            cv_req.notify_all();
        }
        if (th.joinable()) th.join();
    }
};

struct VerifierP06State {
    uint32_t* d_flagB = nullptr;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaStream_t cond_cs = nullptr;
    cudaStream_t cond_pcie_cs = nullptr;
#endif
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    bool hip_copy_prio_ok = false;
    bool hip_sdma_active = false;
#endif
#if defined(SLENDER_VERIFY_HGL)
    HostGraphLauncher graph_launcher;
#endif
    PleGatherWorker ple_worker;
};

std::mutex& p06_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<const Verifier*, VerifierP06State*>& p06_map() {
    static std::unordered_map<const Verifier*, VerifierP06State*> mp;
    return mp;
}
VerifierP06State* p06_get(const Verifier* v) {
    std::lock_guard<std::mutex> lk(p06_mutex());
    auto it = p06_map().find(v);
    return it != p06_map().end() ? it->second : nullptr;
}
VerifierP06State* p06_ensure(const Verifier* v) {
    std::lock_guard<std::mutex> lk(p06_mutex());
    auto& ptr = p06_map()[v];
    if (ptr == nullptr) ptr = new VerifierP06State();
    return ptr;
}
void p06_destroy(const Verifier* v) {
    VerifierP06State* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(p06_mutex());
        auto it = p06_map().find(v);
        if (it != p06_map().end()) {
            st = it->second;
            p06_map().erase(it);
        }
    }
    if (st != nullptr) {
#if !defined(SLENDER_GPU_METAL)
        if (st->d_flagB) cudaFree(st->d_flagB);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if (st->cond_cs) cudaStreamDestroy(st->cond_cs);
        if (st->cond_pcie_cs) cudaStreamDestroy(st->cond_pcie_cs);
#endif
#endif
        delete st;
    }
}

// ---- Pillar S08: Pre-Capture pos0 hint & WDDM TDR-Safe Device-Side WHILE_T1 State ----
struct VerifierS08State {
    int64_t prepare_pos0 = -1;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    bool init_tried = false;
    bool init_ok = false;
    bool active = false;
    int active_sl = 0;
    int device = 0;
    cudaStream_t cs = nullptr;
    uint32_t max_chunk = 16u;
    uint32_t iter_in_chunk = 0u;
    uint32_t go_seq = 0u;
    uint32_t out_seq = 0u;
    unsigned long long watchdog_cycles = 1000000000ull;  // ~500 ms calibrated from device clockRate
    uint32_t* h_go = nullptr;                             // [4] mapped pinned host doorbell: [0]=seq, [1]=cmd(1=next,0=stop)
    uint32_t* d_go = nullptr;                             // device alias of h_go
    slender::kernels::WhileT1HostOut* h_out = nullptr;     // mapped pinned host output cacheline
    slender::kernels::WhileT1HostOut* d_out = nullptr;     // device alias of h_out
    uint32_t* d_state = nullptr;                          // [3] device state: seen, iter, out_seq
    cudaGraphExec_t exec[2] = {nullptr, nullptr};         // per sel_long_ [0..1]
#endif
};

std::mutex& s08_mutex() {
    static std::mutex m;
    return m;
}
std::unordered_map<const Verifier*, VerifierS08State*>& s08_map() {
    static std::unordered_map<const Verifier*, VerifierS08State*> mp;
    return mp;
}
VerifierS08State* s08_get(const Verifier* v) {
    std::lock_guard<std::mutex> lk(s08_mutex());
    auto it = s08_map().find(v);
    return it != s08_map().end() ? it->second : nullptr;
}
VerifierS08State* s08_ensure(const Verifier* v) {
    std::lock_guard<std::mutex> lk(s08_mutex());
    auto& ptr = s08_map()[v];
    if (ptr == nullptr) ptr = new VerifierS08State();
    return ptr;
}

bool while_t1_env_enabled() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_WHILE_T1");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return on;
#else
    return false;
#endif
}

uint32_t while_t1_chunk_limit() {
    static const uint32_t lim = []() -> uint32_t {
        if (const char* v = std::getenv("SLENDER_WHILE_T1_CHUNK"); v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 64) return static_cast<uint32_t>(n);
        }
#if defined(_WIN32)
        return 16u;  // Win11 WDDM TDR-safe (~120-250 ms/chunk << 2000 ms TDR limit)
#else
        return 32u;
#endif
    }();
    return lim;
}

void while_t1_stop_locked(VerifierS08State* st, int device, cudaStream_t cs) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (st == nullptr || !st->active) return;
    if (st->h_go != nullptr) {
        st->h_go[1] = 0u;  // CMD_STOP
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        st->h_go[0] = ++st->go_seq;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
    }
    if (cs != nullptr) {
        const OnDevice on_dev(device);
        (void) cudaStreamSynchronize(cs);
    }
    st->active = false;
    st->iter_in_chunk = 0u;
#else
    (void) st; (void) device; (void) cs;
#endif
}

void s08_destroy(const Verifier* v, int device, cudaStream_t cs) {
    VerifierS08State* st = nullptr;
    {
        std::lock_guard<std::mutex> lk(s08_mutex());
        auto it = s08_map().find(v);
        if (it != s08_map().end()) {
            st = it->second;
            s08_map().erase(it);
        }
    }
    if (st == nullptr) return;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    while_t1_stop_locked(st, device, cs);
    const OnDevice on_dev(device);
    for (int i = 0; i < 2; ++i) {
        if (st->exec[i] != nullptr) {
            (void) cudaGraphExecDestroy(st->exec[i]);
            st->exec[i] = nullptr;
        }
    }
    if (st->d_state != nullptr) (void) cudaFree(st->d_state);
    if (st->h_go != nullptr) (void) cudaFreeHost(st->h_go);
    if (st->h_out != nullptr) (void) cudaFreeHost(st->h_out);
#else
    (void) device; (void) cs;
#endif
    delete st;
}

#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
bool s08_init_while_t1_resources(VerifierS08State* st, int device, cudaStream_t cs) {
    if (st->init_tried) return st->init_ok;
    st->init_tried = true;
    st->device = device;
    st->cs = cs;
    st->max_chunk = while_t1_chunk_limit();
    if (slender::kernels::while_t1_init_kernel_ptr() == nullptr) return false;
    const OnDevice on_dev(device);
    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device) == cudaSuccess && clock_khz > 0) {
        st->watchdog_cycles = static_cast<unsigned long long>(clock_khz) * 500ull;  // ~500 ms << 2000 ms WDDM TDR
    } else {
        (void) cudaGetLastError();
        st->watchdog_cycles = 1000000000ull;
    }
    if (cudaHostAlloc((void**) &st->h_go, 64, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &st->d_go, st->h_go, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &st->h_out, sizeof(slender::kernels::WhileT1HostOut), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &st->d_out, st->h_out, 0) != cudaSuccess ||
        cudaMalloc((void**) &st->d_state, 4 * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(st->d_state, 0, 4 * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (st->d_state != nullptr) { (void) cudaFree(st->d_state); st->d_state = nullptr; }
        if (st->h_go != nullptr) { (void) cudaFreeHost(st->h_go); st->h_go = nullptr; st->d_go = nullptr; }
        if (st->h_out != nullptr) { (void) cudaFreeHost(st->h_out); st->h_out = nullptr; st->d_out = nullptr; }
        return false;
    }
    std::memset(st->h_go, 0, 64);
    std::memset(st->h_out, 0, sizeof(slender::kernels::WhileT1HostOut));
    st->go_seq = 0u;
    st->out_seq = 0u;
    st->init_ok = true;
    return true;
}

template <typename RecordFn, typename PrioFn>
bool s08_capture_while_t1(VerifierS08State* st, int device, cudaStream_t cs, int sl,
                          const int32_t* m_out, const uint32_t* m_nf, const uint32_t* m_plan_err,
                          bool use_prio, RecordFn&& record_fn, PrioFn&& prio_fn, std::string& err) {
    if (sl < 0 || sl > 1) return false;
    if (st->exec[sl] != nullptr) return true;
    if (!s08_init_while_t1_resources(st, device, cs)) {
        err = "verify: WHILE_T1 mapped/state resource init failed";
        return false;
    }
    const auto cap_t0 = std::chrono::steady_clock::now();
    const OnDevice on_dev(device);
    cudaGraph_t outer_g = nullptr;
    cudaGraphConditionalHandle handle{};
    if (cudaGraphCreate(&outer_g, 0) != cudaSuccess ||
        cudaGraphConditionalHandleCreate(&handle, outer_g, 1u, cudaGraphCondAssignDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        if (outer_g != nullptr) (void) cudaGraphDestroy(outer_g);
        err = "verify: WHILE_T1 outer graph/handle create failed";
        return false;
    }
    cudaKernelNodeParams kp{};
    kp.func = slender::kernels::while_t1_init_kernel_ptr();
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(32, 1, 1);
    uint32_t* d_state_arg = st->d_state;
    void* kargs[1] = {&d_state_arg};
    kp.kernelParams = kargs;
    cudaGraphNode_t init_node = nullptr;
    if (cudaGraphAddKernelNode(&init_node, outer_g, nullptr, 0, &kp) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaGraphDestroy(outer_g);
        err = "verify: WHILE_T1 init node failed";
        return false;
    }
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = handle;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t cond_node = nullptr;
#if CUDART_VERSION >= 13000
    const cudaError_t ae = cudaGraphAddNode(&cond_node, outer_g, &init_node, nullptr, 1, &np);
#else
    const cudaError_t ae = cudaGraphAddNode(&cond_node, outer_g, &init_node, 1, &np);
#endif
    if (ae != cudaSuccess || np.conditional.phGraph_out == nullptr || np.conditional.phGraph_out[0] == nullptr) {
        (void) cudaGetLastError();
        (void) cudaGraphDestroy(outer_g);
        err = "verify: WHILE_T1 conditional node failed";
        return false;
    }
    cudaGraph_t body_g = np.conditional.phGraph_out[0];
    if (cudaStreamBeginCaptureToGraph(cs, body_g, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaGraphDestroy(outer_g);
        err = "verify: WHILE_T1 begin capture failed";
        return false;
    }
    std::string rerr;
    const bool rec_ok = record_fn(rerr);
    if (rec_ok) {
        uint64_t handle_bits = 0ull;
        std::memcpy(&handle_bits, &handle, sizeof(handle));
        slender::kernels::while_t1_launch_step_and_poll(
            m_out, m_nf, m_plan_err, st->d_out, st->d_go, st->d_state,
            st->max_chunk, st->watchdog_cycles, handle_bits, cs);
    }
    cudaGraph_t dummy = nullptr;
    const cudaError_t ee = cudaStreamEndCapture(cs, &dummy);
    if (!rec_ok || ee != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaGraphDestroy(outer_g);
        err = !rec_ok ? rerr : (std::string("verify: WHILE_T1 end capture: ") + cudaGetErrorString(ee));
        return false;
    }
    unsigned long long iflags = 0;
    if (use_prio) {
        prio_fn(body_g);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
    }
    cudaGraphExec_t ex = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&ex, outer_g, iflags);
    if (ie != cudaSuccess && iflags != 0) {
        (void) cudaGetLastError();
        ie = cudaGraphInstantiate(&ex, outer_g, 0);
    }
    (void) cudaGraphDestroy(outer_g);
    if (ie != cudaSuccess || ex == nullptr) {
        (void) cudaGetLastError();
        err = std::string("verify: WHILE_T1 instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    st->exec[sl] = ex;
    const cudaError_t ue = cudaGraphUpload(ex, cs);
    const cudaError_t us = cudaStreamSynchronize(cs);
    if (ue != cudaSuccess || us != cudaSuccess) (void) cudaGetLastError();
    std::fprintf(stderr, "slender verify: captured WHILE_T1 (sl=%d, chunk=%u, upload %s, sync %s) in %.1f ms\n",
                 sl, (unsigned) st->max_chunk, cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    return true;
}
#endif

// 143-amdk / Wave 5: SLENDER_FUSE_HITS - moe_hit_add folded into the combine (HIP gfx103/gfx12 and CUDA sm_89/sm_120 default; =0 / 1 forces off / on)
bool fuse_hits_on() {
#if defined(SLENDER_USE_HIP)
    static const int env = [] { const char* v = std::getenv("SLENDER_FUSE_HITS"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp p;
        per_dev[dev] = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                       (slender::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1100") ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") ||
                        slender::kernels::gfx_arch_is(p.gcnArchName, "gfx1102") ||
                        slender::kernels::gfx_arch_is_gfx103(p.gcnArchName)) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#elif !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_FUSE_HITS");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
    return device_is_sm89_or_sm120();
#else
    return false;
#endif
}

bool one_token_self_commit() {
#if defined(SLENDER_USE_HIP)
    static const int env = [] {
        const char* v = std::getenv("SLENDER_ONE_TOKEN_COMMIT");
        return v != nullptr && v[0] != '\0' ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0;
#if !defined(SLENDER_HIP_GFX906)
    return device_is_rdna_discrete();
#else
    return false;
#endif
#else
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_ONE_TOKEN_COMMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#endif
}

#if SLENDER_HAS_CUDA_P2P
bool p2p_handoff_disabled() {
    return !slender::core::layer_split_p2p::enabled_by_env();
}
#endif

bool mapped(size_t bytes, void** h, void** d) {
#if defined(SLENDER_USE_HIP)
    if (g_coherent) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess)
            return false;
        std::memset(*h, 0, bytes);
        return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
    }
#endif
    if (slender::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

slender::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "slenderengine: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// #649: the host side of SLENDER_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: SLENDER_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = [] {
    const char* e = std::getenv("SLENDER_TEST_VERIFY_STALL");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
// The overlapped split's hand-off wait on the GPU is bounded: SLENDER_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("SLENDER_SPLIT_WAIT_MS");
    return (unsigned long long) (e != nullptr ? std::atoll(e) : 30000) * 1000000ull;
}();
// test hook: SLENDER_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = [] {
    const char* e = std::getenv("SLENDER_TEST_HANDOFF_DROP");
    return e != nullptr ? (int64_t) std::atoll(e) : (int64_t) 0;
}();
}  // namespace

void verify_set_prepare_pos0(const Verifier* v, int64_t pos0) {
    if (v == nullptr) return;
    s08_ensure(v)->prepare_pos0 = pos0;
}

void verify_while_t1_stop(const Verifier* v) {
    if (v == nullptr) return;
    VerifierS08State* st = s08_get(v);
    if (st == nullptr) return;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    while_t1_stop_locked(st, st->device, st->cs);
#endif
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    verify_while_t1_stop(this);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    if (P2pExpertPool* pp = verify_get_p2p_pool(this); pp != nullptr && pp->valid()) pp->release_waits();
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    slender_store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_, pcie_cs_}) {
        if (s == nullptr) continue;
        while (cudaStreamQuery(s) == cudaErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    TraceEv& e = g_trace_ring[g_trace_next.fetch_add(1) % kTraceN];
    e = {trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", ""};
    const uint64_t end = g_trace_next.load();
    const uint64_t n = end < 160 ? end : 160;
    std::fprintf(f, "slender verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) n);
    const int64_t t_last = n ? g_trace_ring[(end - 1) % kTraceN].t_ns : 0;
    for (uint64_t i = end - n; i < end; ++i) {
        const TraceEv& e = g_trace_ring[i % kTraceN];
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "slender verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "slender verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l)
        for (int grp = 0; grp < 2; ++grp) {
            std::string line;
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: SLENDER_VERIFY_TRACE=1 only
}


Verifier::~Verifier() {
#if defined(SLENDER_GPU_METAL)
    slender::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    const OnDevice on_device(device_);
    s08_destroy(this, device_, cs_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (pcie_cs_) cudaStreamSynchronize(pcie_cs_);
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    for (auto& row : exec_samp_)
        for (auto& e : row)
            if (e) cudaGraphExecDestroy(e);
    if (commit_exec_) cudaGraphExecDestroy(commit_exec_);
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    for (auto* m : {&save_bm_, &dcommit_bm_})
        for (auto& kv : *m)
            if (kv.second) cudaGraphExecDestroy(kv.second);
    if (dc_arena_) cudaFree(dc_arena_);
    if (h_commitd_) cudaFreeHost(h_commitd_);
    if (qcnt_) cudaFree(qcnt_);
    if (d_spec_) cudaFree(d_spec_);
    if (tap_file_) std::fclose(tap_file_);
#if !defined(SLENDER_GPU_METAL)   // (on Metal tap_dev_ is the window's unified-memory buffer, not an allocation of this object)
    if (tap_dev_) cudaFree(tap_dev_);
#endif
    if (tap_scratch_) cudaFree(tap_scratch_);
    if (tap_ev_) cudaEventDestroy(tap_ev_);
    if (df_taps_ev_) cudaEventDestroy(df_taps_ev_);
    if (tap_cs_) cudaStreamDestroy(tap_cs_);
    if (h_tap_) cudaFreeHost(h_tap_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    for (float* b : slot_bias_dev_) if (b) cudaFree(b);
    if (slot_hist_d_) cudaFree(slot_hist_d_);
    if (slot_hist_h_) cudaFreeHost(slot_hist_h_);
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (pcie_cs_) cudaStreamDestroy(pcie_cs_);
    if (ple_p2p_stream_) { cudaStreamSynchronize(ple_p2p_stream_); cudaStreamDestroy(ple_p2p_stream_); }
    if (d_ple_p2p_) cudaFree(d_ple_p2p_);
    if (lora_h_) cudaFree(lora_h_);
    if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
    if (side_) cudaStreamDestroy(side_);
    if (side2_) cudaStreamDestroy(side2_);
    for (cudaEvent_t e : {mfork_, mjoin_, pfork_, pjoin_})
        if (e) cudaEventDestroy(e);
    if (commit_done_) cudaEventDestroy(commit_done_);
    if (ev_done_) cudaEventDestroy(ev_done_);
    if (ev_commit_) cudaEventDestroy(ev_commit_);
    if (prof_pin_) cudaFreeHost(prof_pin_);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_pcie_fork_) cudaEventDestroy(ev_pcie_fork_);
    if (ev_pcie_join_) cudaEventDestroy(ev_pcie_join_);
    if (ev_la_fork_) cudaEventDestroy(ev_la_fork_);
    for (cudaEvent_t e : ev_la_done_)
        if (e) cudaEventDestroy(e);
    if (ev_la_plan_done_) cudaEventDestroy(ev_la_plan_done_);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (expert_lookahead_stats() && la_ready_ && la_stats_ != nullptr && device_ >= 0) {
        unsigned long long st[4] = {0, 0, 0, 0};
        if (cudaMemcpy(st, la_stats_, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess) {
            const double prec = st[0] > 0 ? 100.0 * (double) st[1] / (double) st[0] : 0.0;
            const double cov = st[2] > 0 ? 100.0 * (double) st[1] / (double) st[2] : 0.0;
            std::fprintf(stderr,
                         "slender lookahead stats: mode=%d cap=%d min_votes=%d precopied=%llu hits=%llu "
                         "actual_pcie=%llu d2d_admits=%llu precision=%.1f%% coverage=%.1f%%\n",
                         expert_lookahead_mode(), la_cap_, expert_lookahead_min_votes(),
                         st[0], st[1], st[2], st[3], prec, cov);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    for (uint8_t* p : la_stage_)
        if (p) cudaFree(p);
    if (la_meta_) cudaFree(la_meta_);
    if (d_host_ptrs_) cudaFree(d_host_ptrs_);
    if (h_ptr_idx_) cudaFreeHost(h_ptr_idx_);
    if (h_ptr_val_) cudaFreeHost(h_ptr_val_);
    if (slot_off_d_) cudaFree(slot_off_d_);
    if (skip_) cudaFree(skip_);
    for (cudaStream_t s : df_side_)
        if (s) cudaStreamDestroy(s);
    if (df_fork_) cudaEventDestroy(df_fork_);
    for (cudaEvent_t e : df_join_)
        if (e) cudaEventDestroy(e);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
    if (wht_stats_dev_ != nullptr) {
        slender::kernels::QsaWhtStats hs{};
        if (cudaMemcpy(&hs, wht_stats_dev_, sizeof(hs), cudaMemcpyDeviceToHost) == cudaSuccess && hs.queries > 0) {
            const double cand_pct = hs.total_blocks > 0 ? (100.0 * hs.total_cand / hs.total_blocks) : 0.0;
            const double bord_pct = hs.total_blocks > 0 ? (100.0 * hs.total_border / hs.total_blocks) : 0.0;
            const double avg_b = static_cast<double>(hs.total_border) / static_cast<double>(hs.queries);
            std::fprintf(stderr,
                         "slenderengine: WHT-128 decode stats: queries=%llu avg_cand=%.2f%% avg_border=%.2f%% "
                         "(%.1f blks/q) fallbacks=%llu\n",
                         (unsigned long long) hs.queries, cand_pct, bord_pct, avg_b,
                         (unsigned long long) hs.total_fallback);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (arena_) cudaFree(arena_);
    if (p2p_hand_buf_) cudaFree(p2p_hand_buf_);
    if (p2p_hflag_buf_) slender::core::layer_split_p2p::free_device_flag(device_, p2p_hflag_buf_);
    if (hcount_d_) cudaFree(hcount_d_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_w_, h_seq_, h_flag_, h_ymiss_,
                     h_flagA_, h_plan_, h_flagB_, h_plan_err_, h_nf_, herr_h_, hdrop_h_, h_bal_, h_gpu_handled_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
    p06_destroy(this);
    verify_set_p2p_pool(this, nullptr);
}

void Verifier::set_next(Verifier* next, void* next_user) {
    next_ = next;
    next_user_ = next_user;
    if (next_ != nullptr) {
        next_->prev_ = this;
        if (!host_expert_ptrs_h_.empty() && next_->host_expert_ptrs_h_.empty())
            next_->set_host_expert_ptrs(host_expert_ptrs_h_.data(), (int64_t) host_expert_ptrs_h_.size(),
                                        host_ptrs_dynamic_);
        if (lora_ != nullptr && next_->lora_ == nullptr)
            next_->set_lora(lora_);
        attach_p2p_handoff();
    }
}

void Verifier::set_lora(const LoraSet* lora) {
    lora_ = (lora != nullptr && !lora->empty()) ? lora : nullptr;
    if (device_ >= 0 && max_t_ > 0) alloc_lora_scratch();
    if (next_ != nullptr) next_->set_lora(lora);
}

void Verifier::alloc_lora_scratch() {
#if defined(SLENDER_HAVE_LORA)
    const OnDevice on_device(device_);
    if (lora_h_ != nullptr) {
        cudaFree(lora_h_);
        lora_h_ = nullptr;
        lora_h_stride_ = 0;
    }
    if (lora_ == nullptr || lora_->empty() || max_t_ <= 0 || lora_->max_rank() <= 0) return;
    const size_t stride = (size_t) max_t_ * (size_t) lora_->max_rank();
    // 3 concurrent stream slots: [0] cs, [1] side_/df_side_[1]/sh_cs_, [2] side2_/df_side_[0].
    if (cudaMalloc((void**) &lora_h_, 3u * stride * sizeof(float)) == cudaSuccess) {
        lora_h_stride_ = stride;
    } else {
        (void) cudaGetLastError();
        lora_h_ = nullptr;
        lora_h_stride_ = 0;
    }
#endif
}

void Verifier::upload_host_expert_ptrs() {
#if !defined(SLENDER_GPU_METAL)
    if (device_ < 0) return;
    const OnDevice on_device(device_);
    unsigned long long* const prev_ptrs = d_host_ptrs_;
    const bool prev_dynamic = d_host_ptrs_dynamic_;
    bool cs_synced = false;
    auto sync_cs = [&]() {
        if (!cs_synced && cs_) {
            (void) cudaStreamSynchronize(cs_);
            cs_synced = true;
        }
    };
    auto invalidate_host_ptr_graphs = [&]() {
        const bool cur_dynamic = (d_host_ptrs_ != nullptr) ? host_ptrs_dynamic_ : false;
        d_host_ptrs_dynamic_ = cur_dynamic;
        if (d_host_ptrs_ == prev_ptrs && cur_dynamic == prev_dynamic) return;
        sync_cs();
        for (int l = 0; l < 2; ++l) {
            for (int t = 0; t <= slender::kernels::kVerifyLongT; ++t) {
                if (exec_[l][t]) { cudaGraphExecDestroy(exec_[l][t]); exec_[l][t] = nullptr; }
                launched_[l][t] = false;
                if (exec_nr_[l][t]) { cudaGraphExecDestroy(exec_nr_[l][t]); exec_nr_[l][t] = nullptr; }
                launched_nr_[l][t] = false;
                if (exec_samp_[l][t]) { cudaGraphExecDestroy(exec_samp_[l][t]); exec_samp_[l][t] = nullptr; }
                launched_samp_[l][t] = false;
            }
        }
        for (auto& kv : exec_bm_)
            if (kv.second) cudaGraphExecDestroy(kv.second);
        exec_bm_.clear();
    };
    if (host_expert_ptrs_h_.empty()) {
        if (d_host_ptrs_ != nullptr) {
            sync_cs();
            cudaFree(d_host_ptrs_);
            d_host_ptrs_ = nullptr;
        }
        d_host_ptrs_count_ = 0;
        d_host_ptrs_cap_ = 0;
        invalidate_host_ptr_graphs();
        return;
    }
    const int64_t count = (int64_t) host_expert_ptrs_h_.size();
    const size_t bytes = (size_t) count * sizeof(unsigned long long);
    if (d_host_ptrs_ == nullptr || count > d_host_ptrs_cap_) {
        unsigned long long* p = nullptr;
        if (cudaMalloc((void**) &p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (d_host_ptrs_ != nullptr) {
                sync_cs();
                cudaFree(d_host_ptrs_);
                d_host_ptrs_ = nullptr;
            }
            d_host_ptrs_count_ = 0;
            d_host_ptrs_cap_ = 0;
            invalidate_host_ptr_graphs();
            return;
        }
        if (d_host_ptrs_ != nullptr) {
            sync_cs();
            cudaFree(d_host_ptrs_);
        }
        d_host_ptrs_ = p;
        d_host_ptrs_cap_ = count;
    }
    if (cudaMemcpy(d_host_ptrs_, host_expert_ptrs_h_.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        sync_cs();
        cudaFree(d_host_ptrs_);
        d_host_ptrs_ = nullptr;
        d_host_ptrs_count_ = 0;
        d_host_ptrs_cap_ = 0;
        invalidate_host_ptr_graphs();
        return;
    }
    d_host_ptrs_count_ = count;
    invalidate_host_ptr_graphs();
#endif
}

void Verifier::set_host_expert_ptrs(const uint64_t* h_ptrs, int64_t count, bool dynamic) {
    if (h_ptrs == nullptr || count <= 0) {
        host_expert_ptrs_h_.clear();
        host_ptrs_dynamic_ = false;
        upload_host_expert_ptrs();
        if (next_ != nullptr) next_->set_host_expert_ptrs(nullptr, 0, false);
        return;
    }
    host_expert_ptrs_h_.assign(h_ptrs, h_ptrs + count);
    host_ptrs_dynamic_ = dynamic;
    upload_host_expert_ptrs();
    if (next_ != nullptr && next_->host_expert_ptrs_h_.empty())
        next_->set_host_expert_ptrs(h_ptrs, count, dynamic);
}

bool Verifier::patch_host_expert_ptrs(const int32_t* idx, const uint64_t* vals, int64_t n, cudaStream_t cs,
                                      std::string& err) {
#if defined(SLENDER_GPU_METAL)
    (void) idx; (void) vals; (void) n; (void) cs; (void) err;
    return true;
#else
    if (n <= 0 || idx == nullptr || vals == nullptr) return true;
    if (device_ < 0 || d_host_ptrs_ == nullptr || d_host_ptrs_count_ <= 0) return true;
    const OnDevice on_device(device_);
    int64_t valid = 0;
    for (int64_t k = 0; k < n; ++k) {
        const int32_t i = idx[k];
        if (i >= 0 && (int64_t) i < d_host_ptrs_count_) {
            if ((size_t) i < host_expert_ptrs_h_.size()) host_expert_ptrs_h_[(size_t) i] = vals[k];
            ++valid;
        }
    }
    if (valid == 0) return true;
    if (h_ptr_idx_ == nullptr) {
        void *hi = nullptr, *mi = nullptr, *hv = nullptr, *mv = nullptr;
        if (cudaHostAlloc(&hi, (size_t) kHostPtrPatchCap * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&mi, hi, 0) == cudaSuccess &&
            cudaHostAlloc(&hv, (size_t) kHostPtrPatchCap * sizeof(unsigned long long), cudaHostAllocMapped) == cudaSuccess &&
            cudaHostGetDevicePointer(&mv, hv, 0) == cudaSuccess) {
            h_ptr_idx_ = (int32_t*) hi;
            m_ptr_idx_ = (int32_t*) mi;
            h_ptr_val_ = (unsigned long long*) hv;
            m_ptr_val_ = (unsigned long long*) mv;
        } else {
            (void) cudaGetLastError();
            if (hi) cudaFreeHost(hi);
            if (hv) cudaFreeHost(hv);
        }
    }
    cudaError_t r = cudaSuccess;
    if (valid <= kHostPtrPatchCap && h_ptr_idx_ != nullptr && m_ptr_idx_ != nullptr &&
        h_ptr_val_ != nullptr && m_ptr_val_ != nullptr) {
        int64_t out = 0;
        for (int64_t k = 0; k < n; ++k) {
            const int32_t i = idx[k];
            if (i >= 0 && (int64_t) i < d_host_ptrs_count_) {
                h_ptr_idx_[out] = i;
                h_ptr_val_[out] = (unsigned long long) vals[k];
                ++out;
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender::kernels::u64_patch(d_host_ptrs_, m_ptr_idx_, m_ptr_val_, (int) out, cs);
        r = cudaGetLastError();
    } else if (!host_expert_ptrs_h_.empty()) {
        r = cudaMemcpyAsync(d_host_ptrs_, host_expert_ptrs_h_.data(),
                            (size_t) d_host_ptrs_count_ * sizeof(unsigned long long), cudaMemcpyHostToDevice, cs);
    }
    if (r != cudaSuccess) {
        err = std::string("verify: host expert pointer table patch failed: ") + cudaGetErrorString(r);
        return false;
    }
    return true;
#endif
}

void Verifier::set_pcie_frac_hint(double frac) {
    pcie_frac_hint_ = frac;
}

void Verifier::ensure_lookahead_alloc() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (la_alloc_tried_) return;
    la_alloc_tried_ = true;
    la_ready_ = false;
    la_cap_ = 0;
    const size_t max_blob = (size_t) slender::kernels::cpu::expert_layout().max_blob;
    if (max_blob == 0 || (max_blob % 16) != 0) return;
    int req_cap = expert_lookahead_cap();
    if (req_cap < 0) {
        // S04: size lookahead capacity to PCIe link bandwidth (pcie_frac_hint_ >= 0.52 implies >= ~19-22+ GB/s PCIe 4x16)
        // and SM count so prefetched blobs hide inside the ~130-160 us attention/GDN window:
        //   - PCIe 4x8 14.4 GB/s / 36-SM 5060 Ti -> la_cap = 1 (1.7-2.0 MB in ~118-138 us)
        //   - PCIe 4x16 >= 22 GB/s / 60-SM 4070 Ti -> la_cap = 2 (3.5 MB in ~137 us)
        //   - PCIe 4x16/5x16 + >= 80 SMs -> la_cap = 3
        if (pcie_frac_hint_ >= 0.52 && sm_count_ >= 80) req_cap = 3;
        else if (pcie_frac_hint_ >= 0.52 && sm_count_ >= 48) req_cap = 2;
        else req_cap = 1;
    }
    const int try_caps[3] = {req_cap, 2, 1};
    constexpr size_t kMinFreeAfter = 64ull << 20;
    int last_tried = -1;
    for (int tc : try_caps) {
        if (tc <= 0 || tc > req_cap || tc == last_tried) continue;
        last_tried = tc;
        const size_t buf_bytes = (size_t) tc * max_blob;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b < 2 * buf_bytes + kMinFreeAfter) continue;
        } else {
            (void) cudaGetLastError();
        }
        Bump mb;
        auto carve_meta = [&](Bump& b) {
            la_src_[0] = b.take<unsigned long long>((uint64_t) tc);
            la_src_[1] = b.take<unsigned long long>((uint64_t) tc);
            la_bytes_[0] = b.take<uint32_t>((uint64_t) tc);
            la_bytes_[1] = b.take<uint32_t>((uint64_t) tc);
            la_n_[0] = b.take<int32_t>(4);
            la_n_[1] = b.take<int32_t>(4);
            fetch_src_tmp_ = b.take<unsigned long long>((uint64_t) staging_blobs_);
            fetch_dst_tmp_ = b.take<unsigned long long>((uint64_t) staging_blobs_);
            fetch_bytes_tmp_ = b.take<uint32_t>((uint64_t) staging_blobs_);
            fetch_n_tmp_ = b.take<int32_t>(4);
            la_logits_ = b.take<float>(8u * 512u);
            la_stats_ = b.take<unsigned long long>(4);
            d_la_cap_ = b.take<int32_t>(4);
        };
        carve_meta(mb);
        bool ok = cudaMalloc((void**) &la_stage_[0], buf_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &la_stage_[1], buf_bytes) == cudaSuccess &&
                  cudaMalloc(&la_meta_, mb.used) == cudaSuccess &&
                  cudaMemset(la_meta_, 0, mb.used) == cudaSuccess;
        if (ok) {
            size_t free_after = 0, total_after = 0;
            if (cudaMemGetInfo(&free_after, &total_after) == cudaSuccess) {
                if (free_after < kMinFreeAfter) ok = false;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (!ok) {
            (void) cudaGetLastError();
            for (uint8_t*& p : la_stage_) { if (p) { cudaFree(p); p = nullptr; } }
            if (la_meta_) { cudaFree(la_meta_); la_meta_ = nullptr; }
            la_src_[0] = la_src_[1] = nullptr;
            la_bytes_[0] = la_bytes_[1] = nullptr;
            la_n_[0] = la_n_[1] = nullptr;
            fetch_src_tmp_ = nullptr;
            fetch_dst_tmp_ = nullptr;
            fetch_bytes_tmp_ = nullptr;
            fetch_n_tmp_ = nullptr;
            la_logits_ = nullptr;
            la_stats_ = nullptr;
            d_la_cap_ = nullptr;
            la_cap_cached_ = -1;
            continue;
        }
        Bump real_mb;
        real_mb.base = (uint8_t*) la_meta_;
        carve_meta(real_mb);
        la_cap_ = tc;
        if (d_la_cap_ != nullptr) {
            const int init_mm = (pcie_frac_hint_ >= 0.52) ? 1 : 2;
            const int init_kv = (pcie_frac_hint_ >= 0.52) ? 6 : 4;
            const int32_t init_packed = (init_kv << 16) | (init_mm << 8) | la_cap_;
            if (cudaMemcpy(d_la_cap_, &init_packed, sizeof(init_packed), cudaMemcpyHostToDevice) == cudaSuccess) {
                la_cap_cached_ = init_packed;
            } else {
                (void) cudaGetLastError();
            }
        }
        la_ready_ = true;
        std::fprintf(stderr, "slender verify: lookahead pre-copy staging allocated (mode=%d, 2 x %d blobs, %.1f MiB)\n",
                     expert_lookahead_mode(), la_cap_, (double) (2 * buf_bytes) / 1048576.0);
        return;
    }
#endif
}

bool Verifier::has_captured_graphs() const {
    for (const auto& row : exec_)
        for (cudaGraphExec_t e : row)
            if (e != nullptr) return true;
    for (const auto& row : exec_nr_)
        for (cudaGraphExec_t e : row)
            if (e != nullptr) return true;
    for (const auto& row : exec_samp_)
        for (cudaGraphExec_t e : row)
            if (e != nullptr) return true;
    return !exec_bm_.empty() || !save_bm_.empty();
}

void Verifier::attach_p2p_handoff() {
#if SLENDER_HAS_CUDA_P2P
    if (p2p_handoff_disabled()) return;
    if (next_ == nullptr || g_ == nullptr || next_->g_ == nullptr) return;
    if (device_ < 0 || next_->device_ < 0) return;
    if (le_ >= g_->n_layers || next_->lb_ <= 0) return;
    if (p2p_hand_out_ != nullptr || next_->p2p_hand_in_ != nullptr) return;
    if (!p2p_verified(device_, next_->device_)) return;
    if (has_captured_graphs() || next_->has_captured_graphs()) return;
    const int rows = std::max({
        handoff_rows_,
        next_->handoff_rows_,
        (int) slender::kernels::kVerifyNarrowT,
        std::min(max_t_, (int) slender::kernels::kVerifyMaxT),
        std::min(next_->max_t_, (int) slender::kernels::kVerifyMaxT),
    });
    const size_t bytes = (size_t) rows * (size_t) handoff_floats(*g_) * sizeof(float);
    float* buf = nullptr;
    {
        const OnDevice on_dst(next_->device_);
        if (cudaMalloc((void**) &buf, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return;   // automatic fallback to mapped pinned-host hand_out_ / hand_in_
        }
        if (cudaMemset(buf, 0, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaFree(buf);
            return;
        }
    }
    next_->p2p_hand_buf_ = buf;
    next_->p2p_hand_in_ = buf;
    p2p_hand_out_ = buf;
    const bool direct_ok = slender::core::layer_split_p2p::direct_p2p_verified(device_, next_->device_);
    if (direct_ok) {
        // Zero-copy stage input: write R_, bo_, inj2_ directly into Stage i+1's local VRAM buffers
        // (disabled for always_publish_ / --pipeline-windows where MTP reads V1's R_ concurrently).
        const bool can_direct = !always_publish_ && !next_->always_publish_ &&
                                next_->R_ != nullptr && next_->bo_ != nullptr && next_->inj2_ != nullptr &&
                                next_->max_t_ >= max_t_;
        if (can_direct) {
            p2p_dst_R_ = next_->R_;
            p2p_dst_bo_ = next_->bo_;
            p2p_dst_inj2_ = next_->inj2_;
            p2p_direct_stage_input_ = true;
        }
        // Device-VRAM handoff flag on next_->device_ (zero PCIe polling, st.release.sys / ld.acquire.sys).
        if (hflag_out_d_ != nullptr && next_->hflag_in_d_ != nullptr) {
            uint32_t* df = slender::core::layer_split_p2p::alloc_device_flag(next_->device_);
            if (df != nullptr) {
                next_->p2p_hflag_buf_ = df;
                next_->p2p_hflag_in_d_ = df;
                p2p_hflag_out_d_ = df;
            }
        }
    }
    const double lat_us = slender::core::layer_split_p2p::direct_p2p_latency_us(device_, next_->device_);
    char lat_note[32] = "";
    if (lat_us > 0.0) std::snprintf(lat_note, sizeof lat_note, ", %.2f us flag", lat_us);
    std::fprintf(stderr,
                 "slender verify: P2P hand-off GPU%d -> GPU%d (layers %lld -> %lld, %d rows, %.2f MiB on GPU%d%s%s%s)\n",
                 device_, next_->device_, (long long) le_, (long long) next_->lb_, rows,
                 (double) bytes / 1048576.0, next_->device_,
                 p2p_direct_stage_input_ ? ", zero-copy stage input" : ", packed v4",
                 p2p_hflag_out_d_ != nullptr ? ", device-VRAM flag" : "",
                 lat_note);
#endif
}

int Verifier::tap_total() const {
    if (g_ == nullptr) return 0;
    return slender::core::tap_plan::total(tap_req_, (int) g_->n_layers);
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            int slot0 = slender::core::tap_plan::slot0(tap_req_, tap_block_ ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            for (int r = 0; r < rows; ++r) {
                const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                       v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N), (size_t) (nv * N) * 4,
                                                       cudaMemcpyDeviceToHost, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
            }
            if (cudaStreamSynchronize(v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather to the host did not finish"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err) {
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer (core/tap_plan.hpp maps both styles)
            int slot0 = slender::core::tap_plan::slot0(tap_req_, tap_block_ ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output,
                                                      (int) v->lb_, (int) g_->n_layers);
            const int64_t nv = (int64_t) v->tap_layers_.size();
            if (nv == nt_all && rows > 0) {
                const float* src = v->tap_dev_ + (size_t) row0 * (size_t) (nv * N);
                float* dst = landing + (size_t) dst_row0 * (size_t) (nt_all * N);
                const size_t bytes = (size_t) rows * (size_t) (nv * N) * sizeof(float);
                const cudaError_t ce = v->device_ == landing_device
                    ? cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, v->tap_cs_)
                    : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, bytes, v->tap_cs_);
                if (ce != cudaSuccess) { err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
            } else {
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const cudaError_t ce = v->device_ == landing_device
                        ? cudaMemcpyAsync(dst, src, (size_t) (nv * N) * 4, cudaMemcpyDeviceToDevice, v->tap_cs_)
                        : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, (size_t) (nv * N) * 4, v->tap_cs_);
                    if (ce != cudaSuccess) { err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
                }
            }
            if (cudaEventRecord(v->tap_ev_, v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather event"; return false; }
            const OnDevice on_dst(landing_device);
            if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

// SLENDER_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr) return;
    const size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        std::fwrite(hdr, sizeof hdr, 1, tap_file_);
        std::fwrite(h_tap_ + (size_t) t * per, sizeof(float), per, tap_file_);
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if ((!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpy(logit_bias_device_, bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "cannot upload logit_bias"; return false;
        }
    }
    logit_bias_host_ = bias;
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    rr_stats_ = route_resident_cfg().stats_on(device_);   // SLENDER_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    if (route_resident_cfg().margin > 0.0f) rr_random_init((int) g.n_layers, (int) g.n_expert);   // SUB-KLD control, outside capture
    slender::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    slender::kernels::fused_gr_persist_init();   // opt-in SLENDER_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(SLENDER_GPU_METAL)
    if (metal_ == nullptr) metal_ = slender::metal_engine::window_create();
    if (!slender::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_, err)) return false;
    if (!tap_req_.empty()) {   // DFlash2: the Metal window writes the taps itself (metal/src/engine/dflash2.inc); tap_dev() is its unified-memory buffer
        const float* tp = nullptr;
        if (!slender::metal_engine::window_taps(metal_, tap_req_, &tp, err)) return false;
        tap_layers_ = tap_req_;
        tap_dev_ = const_cast<float*>(tp);
        tap_on_ = true;
    }
    return true;
#endif
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 1 || max_t > slender::kernels::kVerifyLongT) {
        err = "verify: the window must hold 1.." + std::to_string(slender::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    const bool zero_slot_cache = (hits.n_slots == 0 && hits.d_res != nullptr && hits.blob > 0);
    if (!zero_slot_cache && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!slender::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || (ss.k != 10 && ss.k != 8) || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const slender::kernels::QsaShapes s = shapes_of(g);
    cap_ = slender::kernels::qsa_selection_width(slender::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) slender::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) slender::kernels::NG_HIST * (uint64_t) g.hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * slender::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped((size_t) slender::kernels::kVerifyLongT * slender::kernels::kNonfiniteBlocks * 4, (void**) &h_nf_,
                     (void**) &m_nf_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(T * K * 4, (void**) &h_w_, (void**) &m_w_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped((size_t) g.n_layers * 2 * sizeof(uint32_t) + 64, (void**) &h_gpu_handled_, (void**) &m_gpu_handled_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed " + slender::core::pin_exhausted_hint(); return false; }
    // DFlash2 taps: set_taps (the drafter) or SLENDER_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("SLENDER_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (SLENDER_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    if (!tap_whole) tap_path = nullptr;
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        const auto style = tap_block_ ? slender::core::tap_plan::Style::BlockInput : slender::core::tap_plan::Style::Output;
        if (tap_path == nullptr) {
            tap_layers_ = slender::core::tap_plan::stage_layers(tap_req_, style, (int) lb_, (int) le_, (int) g.n_layers);
        } else {
            const char* tl = std::getenv("SLENDER_TAP_LAYERS");
            std::string list = tl != nullptr && tl[0] != '\0' ? tl : "5,15,25,35,45";
            for (size_t i = 0; i < list.size();) {
                const size_t j = list.find(',', i);
                const int l = std::atoi(list.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str());
                if (l >= 0 && l < g.n_layers - 1) tap_layers_.push_back(l);
                if (j == std::string::npos) break;
                i = j + 1;
            }
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write SLENDER_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            std::fwrite(hdr, sizeof hdr, 1, tap_file_);
            for (int l : tap_layers_) { const int32_t v = l; std::fwrite(&v, sizeof v, 1, tap_file_); }
            std::fprintf(stderr, "slenderengine: SLENDER_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
        if (df2_overlap_on() && lb_ == 0 && le_ == g.n_layers && !tap_layers_.empty() && df_taps_ev_ == nullptr) {
            if (cudaEventCreateWithFlags(&df_taps_ev_, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                df_taps_ev_ = nullptr;
            }
        }
#endif
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
        bal_->on = true;
    }
    // Dynamic PCIe staging capacity: 16 blobs when max_t > 8, 12 blobs when max_t in 5..8 (DFlash2 --spec 5..8,
    // +7..9 MiB VRAM removing the 8-blob PCIe cap) on cards with VRAM > 6 GiB; 8 on max_t <= 4 / <= 6 GiB cards.
    // SLENDER_STAGING_BLOBS=0 reverts to 8.
    {
        int64_t sb = kStagingBlobsBase;
        if (max_t >= 5) {
            size_t free_b = 0, total_b = 0;
            const bool got_mem = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
            if (!got_mem) (void) cudaGetLastError();
            if (!got_mem || total_b > (size_t(6) << 30))
                sb = (max_t > 8) ? kStagingBlobsWide : kStagingBlobsSpec;
        }
        if (const char* v = std::getenv("SLENDER_STAGING_BLOBS")) {
            const int req = std::atoi(v);
            if (req == 0) sb = kStagingBlobsBase;
            else if (req >= 2 && req <= 64) sb = (int64_t) ((req + 1) & ~1);
        }
        staging_blobs_ = sb;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(staging_blobs_ u64) [| bytes2(staging_blobs_ u32) when mixed_experts]
    {
        const auto& lay_pl = slender::kernels::cpu::expert_layout();
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        bytes2_off_ = lay_pl.mixed_experts ? (dst2_off_ + 2 * staging_blobs_) : 0;
        plan_i32_ = lay_pl.mixed_experts ? (bytes2_off_ + staging_blobs_) : (dst2_off_ + 2 * staging_blobs_);
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + slender::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.bytes2 = bytes2_off_ > 0 ? (uint32_t*) (h_plan_ + bytes2_off_) : nullptr;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) only where a layer's gate/up is
    // Hadamard-folded; its one reader is that layer's f.had_gu branch in the expert-input step below
    bool had_gu_any = false;
    {
        const auto& lay = slender::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l) had_gu_any = had_gu_any || lay.fmt[l].had_gu;
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache before carving the
    // device arena so all-resident runs skip allocating the unused PCIe staging_ slab (saving ~20-40 MiB VRAM).
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        slender::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("SLENDER_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || std::atoi(v_ar) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
            if (all_ok) slender::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
            else slender::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            slender::dispatch::note("init: all-resident graph declined: SLENDER_VERIFY_ALL_RESIDENT=0");
    }
    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * slender::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) slender::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(slender::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(slender::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(slender::kernels::native_q8_1_il_bytes(max_in, std::max(4, qcols)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        phys_slots_ = b.take<int32_t>(T * (uint64_t) cap_);
        if (select_long_on() && slender::kernels::qsa_topk_multi_scratch_ints(T) > 0)   // SLENDER_SELECT_LONG only
            topk_scratch_ = b.take<int32_t>((uint64_t) slender::kernels::qsa_topk_multi_scratch_ints(T));
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
        {
            bool any_wht = qsa_idx_wht();
            for (int64_t qi_w = 0; ss.qsa_states != nullptr && qi_w < (int64_t) nQ; ++qi_w)
                any_wht = any_wht || ss.qsa_states[qi_w].idx_wht;
            if (any_wht) {
                wht_scratch_bytes_ = slender::kernels::qsa_wht_decode_scratch_bytes((int64_t) T, max_blocks_);
                wht_scratch_ = b.take<uint8_t>(wht_scratch_bytes_);
                const char* wse = slender::env_get("IDX_WHT_STATS");
                if (wse != nullptr && std::atoi(wse) != 0) {
                    wht_stats_dev_ = b.take<uint8_t>(sizeof(slender::kernels::QsaWhtStats));
                }
            }
        }
#endif
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        hit_pl_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
        staging_ = all_resident_
                       ? nullptr
                       : b.take<uint8_t>((uint64_t) staging_blobs_ * slender::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            slender::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            slender::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        {
            const auto& lay_m = slender::kernels::cpu::expert_layout();
            d_expert_tier_ = (lay_m.mixed_experts && !lay_m.expert_class.empty())
                                 ? b.take<uint8_t>((uint64_t) lay_m.expert_class.size())
                                 : nullptr;
            d_tier_bytes_ = (lay_m.mixed_experts && g.n_layers > 0)
                                ? b.take<uint32_t>((uint64_t) g.n_layers * (uint64_t) slender::kernels::cpu::kMaxExpertTiers)
                                : nullptr;
            mixed_bucket_scratch_ = lay_m.mixed_experts
                                        ? b.take<uint8_t>(slender::kernels::native_expert_mixed_bucket_bytes(
                                              (int64_t) (T * K), (int64_t) (T * K)))
                                        : nullptr;
        }
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        arg_scratch_ = b.take<uint8_t>(slender::kernels::argmax_rows_scratch_bytes((int) T));
        one_ = b.take<int32_t>(4);
        pcie_done_cnt_ = b.take<uint32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) g.hc_dim()); ple_val_ = b.take<float>(T * N);
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, count.used);
    if (lora_ != nullptr && !lora_->empty()) alloc_lora_scratch();
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    // Queue 12 (Item M5): Zero-host-bounce Layer 1 PLE buffer + high-priority helper stream on stage 0.
    if (ple_stage() && ss.ple.ready() && ss.ple.p2p_pool != nullptr && ss.ple.p2p_pool->valid()) {
        int lo_p = 0, hi_p = 0;
        const cudaError_t pe = cudaDeviceGetStreamPriorityRange(&lo_p, &hi_p);
        const cudaError_t se_p = (pe == cudaSuccess && hi_p < lo_p)
                                     ? cudaStreamCreateWithPriority(&ple_p2p_stream_, cudaStreamNonBlocking, hi_p)
                                     : cudaStreamCreateWithFlags(&ple_p2p_stream_, cudaStreamNonBlocking);
        if (se_p == cudaSuccess &&
            cudaMalloc((void**) &d_ple_p2p_, (size_t) T * (size_t) N * sizeof(float)) == cudaSuccess) {
            cudaMemset(d_ple_p2p_, 0, (size_t) T * (size_t) N * sizeof(float));
            ple_p2p_on_ = true;
        } else {
            (void) cudaGetLastError();
            if (d_ple_p2p_ != nullptr) { cudaFree(d_ple_p2p_); d_ple_p2p_ = nullptr; }
            if (ple_p2p_stream_ != nullptr) { cudaStreamDestroy(ple_p2p_stream_); ple_p2p_stream_ = nullptr; }
            ple_p2p_on_ = false;
        }
    }
#endif
    if (hflag_out_d_ != nullptr && hcount_d_ == nullptr) {   // the overlapped split's hand-off counter
        if (cudaMalloc((void**) &hcount_d_, 64) != cudaSuccess) { err = "verify: hand-off counter allocation failed"; return false; }
        cudaMemset(hcount_d_, 0, 64);
        if (!mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) { err = "verify: hand-off test word allocation failed"; return false; }
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(SLENDER_USE_HIP)
        std::fprintf(stderr, "slender verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", std::getenv("HIP_HOST_COHERENT") ? std::getenv("HIP_HOST_COHERENT") : "-",
                     std::getenv("HSA_ENABLE_SDMA") ? std::getenv("HSA_ENABLE_SDMA") : "-",
                     std::getenv("GPU_MAX_HW_QUEUES") ? std::getenv("GPU_MAX_HW_QUEUES") : "-");
#else
        std::fprintf(stderr, "slender verify trace (#649): on\n");
#endif
    }
    {
        const char* pe = std::getenv("SLENDER_VERIFY_PROFILE");
        prof_on_ = (pe != nullptr && pe[0] != '\0' && std::atoi(pe) != 0);
    }
    if (const char* rs = std::getenv("SLENDER_ROUTE_STATS"); rs != nullptr && rs[0] == '1') {
        const size_t nrs = (size_t) 9 * (size_t) g.n_layers * 8;
        if (cudaMalloc((void**) &rs_dev_, nrs * 8) == cudaSuccess) {
            cudaMemset(rs_dev_, 0, nrs * 8);
            rs_on_ = true;
        } else {
            rs_dev_ = nullptr;
            cudaGetLastError();
        }
    }
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 4;
        if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemsetAsync(prof_, 0, np * 8, cs_); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    {
        const int32_t one = 1;
        if (cudaMemcpy(one_, &one, sizeof one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: the arena could not be set";
            return false;
        }
        const auto& lay_m = slender::kernels::cpu::expert_layout();
        if (lay_m.mixed_experts && d_expert_tier_ != nullptr && !lay_m.expert_class.empty()) {
            if (cudaMemcpy(d_expert_tier_, lay_m.expert_class.data(), lay_m.expert_class.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "verify: the mixed expert tier table could not be uploaded";
                return false;
            }
        }
        if (lay_m.mixed_experts && d_tier_bytes_ != nullptr && g.n_layers > 0) {
            constexpr int kTiers = slender::kernels::cpu::kMaxExpertTiers;
            std::vector<uint32_t> tb_h((size_t) g.n_layers * (size_t) kTiers, 0u);
            for (int64_t l = 0; l < g.n_layers; ++l) {
                for (int ti = 0; ti < kTiers; ++ti) {
                    tb_h[(size_t) l * (size_t) kTiers + (size_t) ti] =
                        (uint32_t) lay_m.tier_format(l, ti).bytes;
                }
            }
            if (cudaMemcpy(d_tier_bytes_, tb_h.data(), tb_h.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "verify: the mixed expert tier-bytes LUT could not be uploaded";
                return false;
            }
        }
    }
    {   // APR (prism.hadamard, hadamard.txt): the sign vectors on this device, before any graph capture
        had_sx_ = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd);
        had_sh_ = slender::kernels::hadamard_device_signs(slender::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff);
    }
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = staging_ != nullptr ? staging_blobs_ : 0;
    (void) TS;
    // SLENDER_GRAPH_PRIO=1 (opt-in): the window's streams carry priorities that their captured kernel
    // nodes keep (the window graph is instantiated with cudaGraphInstantiateFlagUseNodePriority): the GDN gates / QSA
    // indexer branch (side_) at the device's highest, cs_ and side2_ in the middle, the shared expert (sh_cs_) at the
    // lowest (= the default).  The indexer chain's 1-block kernels are then dispatched ahead of the q GEMV's queued
    // blocks, and the shared expert behind the experts.  Unset: every stream at the default priority, as before.
    int gp_lo = 0, gp_hi = 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    const bool gprio = graph_prio_on() && cudaDeviceGetStreamPriorityRange(&gp_lo, &gp_hi) == cudaSuccess && gp_lo != gp_hi;
    if (graph_prio_on() && !gprio) (void) cudaGetLastError();   // (only a failed range query's error: unset clears nothing)
#else
    const bool gprio = false;   // (HIP: the default priority, as make_stream's below)
#endif
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio && slender::env_verbose()) std::fprintf(stderr, "slenderengine verify: SLENDER_GRAPH_PRIO: stream priorities side / pcie %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
    // SLENDER_PIPED_CONCURRENT=1 (opt-in): a prompt can run on the same GPU while the batch windows run, so the windows'
    // streams get the device's highest priority (HIP: the default priority, as the drafter's)
    auto make_stream = [&](cudaStream_t* s, int gp = 0) -> cudaError_t {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
        static const bool hi = [] {   // (SLENDER_PIPED_CONCURRENT_PRIO=0: the default priority)
            const char* v = std::getenv("SLENDER_PIPED_CONCURRENT");
            const char* p = std::getenv("SLENDER_PIPED_CONCURRENT_PRIO");
            return v != nullptr && std::atoi(v) != 0 && (p == nullptr || std::atoi(p) != 0);
        }();
        int lo = 0, top = 0;
        if (hi) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();   // (only the failed priority call's error: the default path clears nothing)
        }
        if (gprio) {   // SLENDER_GRAPH_PRIO: this stream's own priority (gp)
            if (cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, gp) == cudaSuccess) return cudaSuccess;
            cudaGetLastError();
        }
#else
        (void) gp;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    // engine-latency / Pillar A09: create the copy stream at high priority by default (SLENDER_COPY_HIP_PRIO=0
    // opts out), so ROCm assigns it its own hardware queue separate from cs_. This enables both --pcie-mode dma
    // and zero-fork host-signaled SDMA staging overlap (SLENDER_HIP_SDMA_STAGE=1) without queueing behind cs_.
    {
        static const bool cp = [] {
            const char* v = std::getenv("SLENDER_COPY_HIP_PRIO");
            return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
        }();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess && hi < lo)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
        p06_ensure(this)->hip_copy_prio_ok = copy_made;
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid) != cudaSuccess) cs_ = nullptr;
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo) != cudaSuccess) {
        err = "verify: stream create failed";
        return false;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    // Queue 13 L2 cache residency control (sm_80+): pin contiguous GDN state in persisting L2 while keeping normal
    // L2 caching for non-pinned traffic (staging_ PCIe blobs, activations, KV, and multi-token weights).
    // Best-effort hint: never fail init on unsupported driver/device configs; SLENDER_L2_PIN=0 disables.
    if (l2_pin_on() && ext_stream_ == nullptr && ss.gdn_state != nullptr && ss.gdn_alloc > 0) {
        cudaDeviceProp l2p{};
        if (cudaGetDeviceProperties(&l2p, device_) == cudaSuccess &&
            slender::cc_major_of(l2p.major) >= 8 && l2p.persistingL2CacheMaxSize > 0 && l2p.l2CacheSize > 0 &&
            l2p.accessPolicyMaxWindowSize > 0) {
            const size_t state_bytes = (size_t) ss.gdn_alloc * (size_t) ss.gdn_layer_stride_bytes(g);
            size_t pin_bytes = std::min(state_bytes, (size_t) l2p.persistingL2CacheMaxSize);
            pin_bytes = std::min(pin_bytes, (size_t) l2p.l2CacheSize / 2);
            pin_bytes = std::min(pin_bytes, (size_t) l2p.accessPolicyMaxWindowSize);
            pin_bytes &= ~size_t(4095);
            if (pin_bytes >= 4096) {
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes) == cudaSuccess) {
                    cudaStreamAttrValue l2attr{};
                    l2attr.accessPolicyWindow.base_ptr = static_cast<void*>(ss.gdn_state);
                    l2attr.accessPolicyWindow.num_bytes = pin_bytes;
                    l2attr.accessPolicyWindow.hitRatio = 1.0f;
                    l2attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
                    l2attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
                    if (cudaStreamSetAttribute(cs_, cudaStreamAttributeAccessPolicyWindow, &l2attr) == cudaSuccess) {
                        if (slender::env_verbose()) {
                            std::fprintf(stderr,
                                         "slenderengine verify: L2 cache pinning %.1f MiB of %.1f MiB GDN state "
                                         "(L2=%.1f MiB, max_persist=%.1f MiB; SLENDER_L2_PIN=0 disables)\n",
                                         (double) pin_bytes / 1048576.0, (double) state_bytes / 1048576.0,
                                         (double) l2p.l2CacheSize / 1048576.0,
                                         (double) l2p.persistingL2CacheMaxSize / 1048576.0);
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    // Queue 9 (Items 9.1 / 9.2): SM count + arch CC + non-blocking PCIe overlap side-stream and fork/join/lookahead events.
    if (cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, device_) != cudaSuccess || sm_count_ <= 0) {
        (void) cudaGetLastError();
        sm_count_ = 32;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, device_) == cudaSuccess) {
            cc_major_ = slender::cc_major_of(maj);
            cc_minor_ = slender::cc_minor_of(mnr);
        } else {
            (void) cudaGetLastError();
            cc_major_ = 0;
            cc_minor_ = 0;
        }
    }
#endif
    if ((gprio ? make_stream(&pcie_cs_, gp_hi) : cudaStreamCreateWithFlags(&pcie_cs_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pcie_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_pcie_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_la_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_la_done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_la_done_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_la_plan_done_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        if (pcie_cs_) { cudaStreamDestroy(pcie_cs_); pcie_cs_ = nullptr; }
        if (ev_pcie_fork_) { cudaEventDestroy(ev_pcie_fork_); ev_pcie_fork_ = nullptr; }
        if (ev_pcie_join_) { cudaEventDestroy(ev_pcie_join_); ev_pcie_join_ = nullptr; }
        if (ev_la_fork_) { cudaEventDestroy(ev_la_fork_); ev_la_fork_ = nullptr; }
        for (cudaEvent_t& e : ev_la_done_) { if (e) { cudaEventDestroy(e); e = nullptr; } }
        if (ev_la_plan_done_) { cudaEventDestroy(ev_la_plan_done_); ev_la_plan_done_ = nullptr; }
    }
#if !defined(SLENDER_GPU_METAL)
    {
        VerifierP06State* p06 = p06_ensure(this);
        if (p06->d_flagB == nullptr) {
            if (cudaMalloc((void**) &p06->d_flagB, sizeof(uint32_t)) == cudaSuccess) {
                (void) cudaMemset(p06->d_flagB, 0, sizeof(uint32_t));
            } else {
                (void) cudaGetLastError();
                p06->d_flagB = nullptr;
            }
        }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if (p06->cond_cs == nullptr) {
            if ((gprio ? make_stream(&p06->cond_cs, gp_mid)
                       : cudaStreamCreateWithFlags(&p06->cond_cs, cudaStreamNonBlocking)) != cudaSuccess) {
                (void) cudaGetLastError();
                p06->cond_cs = nullptr;
            }
        }
        if (p06->cond_pcie_cs == nullptr) {
            if ((gprio ? make_stream(&p06->cond_pcie_cs, gp_hi)
                       : cudaStreamCreateWithFlags(&p06->cond_pcie_cs, cudaStreamNonBlocking)) != cudaSuccess) {
                (void) cudaGetLastError();
                p06->cond_pcie_cs = nullptr;
            }
        }
#endif
    }
#endif
    {   // SLENDER_DF_BRANCH=1 (opt-in): the mixer's side branches.  Off by default: on Linux (open modules, GSP) a
        // stage's window with the branches stopped inside its graph when an NVML query (nvidia-smi) came between
        // requests (2x RTX 3090 and 2x RTX 2080 Ti, #905); never seen on Windows.  0 / unset: one stream, as before
        const char* v = std::getenv("SLENDER_DF_BRANCH");
        df_branch_ = v != nullptr && std::atoi(v) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    if (g_side_mixer() > 0 &&
        ((gprio ? make_stream(&side_, gp_hi) : cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        (gprio ? make_stream(&side2_, gp_mid) : cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }
    // E-6: a layer whose routed experts are all resident is planned on the device (SLENDER_VERIFY_DEVICE_PLAN=1: on;
    // exact, but neutral on RIBPC 1-2 GPUs: off by default)
    {
        const char* v = std::getenv("SLENDER_VERIFY_DEVICE_PLAN");
        // (not with set_always_publish: the device table may lag the host's while windows are in flight)
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && std::atoi(v) != 0);
    }
    // (halo's SLENDER_VERIFY_RESIDENT=1 is this window's all_resident_ graph above, which 0.1.39 has on by default)
    if (g_qfuse() || g_qfuse_hc()) {   // S26: the HC read's q8_1 group counters, zeroed once (each launch leaves them zero)
        if (cudaMalloc((void**) &qcnt_, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess ||
            cudaMemset(qcnt_, 0, sizeof(unsigned) * (size_t) (g.n_embd / 32)) != cudaSuccess) {
            cudaGetLastError();
            if (qcnt_) cudaFree(qcnt_);
            qcnt_ = nullptr;
        }
    }
    // Queue 9.4 / 9.5: always allocate skip_ (64 B) and upload slot_off_d_ whenever hits.slot_off is present,
    // not only when all_resident_ || device_plan_, so GPU hit planning and zero-doorbell paging can use them.
    if (cudaMalloc((void**) &skip_, 64) != cudaSuccess || cudaMemset(skip_, 0, 64) != cudaSuccess) {
        (void) cudaGetLastError();
        if (skip_) { cudaFree(skip_); skip_ = nullptr; }
        device_plan_ = false;
    }
    if (hits.slot_off != nullptr && hits.n_slots > 0) {
        if (cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) != cudaSuccess ||
            cudaMemcpy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            if (slot_off_d_) { cudaFree(slot_off_d_); slot_off_d_ = nullptr; }
            all_resident_ = false;
            device_plan_ = false;
        }
    }
    if (!host_expert_ptrs_h_.empty()) upload_host_expert_ptrs();
    std::fprintf(stderr, "slender verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    if (next_ != nullptr) attach_p2p_handoff();
    if (prev_ != nullptr) prev_->attach_p2p_handoff();
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take)
    const int G = ((split_ && T >= 2) || T > kVerifyMaxT) && !batch_rec_ ? 2 : 1;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    // External graph event fired once all DFlash2 tap rows in tap_dev_ are finalized, enabling
    // Dflash2Drafter::commit_after() to overlap context ingest with remaining tail layers + LM head.
    // Gated on df2_overlap_on() so SLENDER_DF2_OVERLAP=0 cleanly disables BOTH Part A (draft stream
    // overlap) and Part B (no cudaEventRecordExternal node embedded in solo verify graphs).
    const bool want_taps_ev =
        (df2_overlap_on() && df_taps_event() != nullptr && !batch_rec_ && cs == cs_ && tap_on_ && !tap_layers_.empty());
    int64_t max_tap_l = -1;
    if (want_taps_ev) {
        for (int tl : tap_layers_) {
            if ((int64_t) tl > max_tap_l) max_tap_l = (int64_t) tl;
        }
    }
    static const bool taps_ev_at_head = [] {
        const char* e = slender::env_get("DF2_OVERLAP_POINT");
        return e != nullptr && (e[0] == 'h' || e[0] == 'H');
    }();
    bool taps_ev_recorded = false;
    auto record_taps_ev = [&]() {
        if (want_taps_ev && !taps_ev_recorded) {
            cudaEventRecordWithFlags(df_taps_ev_, cs, cudaEventRecordExternal);
            taps_ev_recorded = true;
        }
    };
#endif
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    // gdn_step_norm_multi_kernel<..., false, true> supports simultaneous state commit (n_keep) and xq write (SLENDER_QFUSE=1).
    const bool self_commit = T == 1 && !always_publish_ && !batch_rec_ && one_token_self_commit();   // see Verifier::commit_enqueue
    static const bool dec_batch = [] { const char* v = std::getenv("SLENDER_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (SLENDER_SIDE_MIXER=1; 0 / unset = in line)
    const int side_mixer_mode = g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1;
    const bool side_proj = side_mixer_mode >= 2;   // fork b063c13: the GDN gate projection, the QSA queries (batch-safe!)
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (to == side_) note_prio_fork(from);   // SLENDER_GRAPH_PRIO: where the high-priority branch leaves cs
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // GDN gates (a/b) depend only on xm and layer weights (batch-safe); QSA indexer select is per-slot in batch mode.
    // When S07 gdn_core_fused or fuse_convab_on() can fuse conv+a/b into one launch on cs, let it win over
    // gdn_sidem so SLENDER_SIDE_MIXER stays scoped to QSA (avoids 30 side_ forks/joins + 30 separate gdn_ab_multi launches).
    const bool gdn_core_want =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        gdn_core_fused_on() && !batch_rec_ && !df_branch_ && G == 1 &&
        slender::kernels::gdn_core_fused_supported((int) HK, (int) HV, (int) N, T);
#else
        false;
#endif
    const bool gdn_sidem = side_mixer && !gdn_core_want && !(fuse_convab_on() && !batch_rec_ && !prof_on_);
    const bool sidem = side_mixer && !batch_rec_;
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 SLENDER_LFUSE=1 / W5-D1 / Wave 3C: where the shared expert's gate / scale fusions apply (both all-resident and
    // partial-VRAM, 1-8 rows, since combine_k_vec4_hits_mapped / combine_k_vec4_hits / combine_k_vec4 / combine all support GATED=true).
    auto lfuse_on = [&](int n) {
        return g_lfuse() && native_moe_combine_enabled() && dec_batch && n >= 1 && n <= 8 &&
               shared_expert_native_bf16_enabled();
    };
    bool sg_gated_[2] = {false, false};     // per group: the combine applies the shared gate
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    struct Sh9State {
        bool active = false;
        bool exl3_sh9 = false;
        bool inline_q8 = false;
        bool forked = false;
        int bpw_g = 0;
        int bpw_u = 0;
        int bpw_d = 0;
        const void* gate = nullptr;
        const void* up = nullptr;
        const void* down = nullptr;
        const void* x_q8_1 = nullptr;
    };
    Sh9State sh9_[2];
#endif
    bool hit_pl_ready_[2] = {false, false}; // W5-D1: per group: hit_pl_ already built by fused router+doorbell+hitplan
    bool hit_bypass_ready_[2] = {false, false}; // Wave 4A: per group: all-hit fast-bypass armed in router+db+hitplan
    if (!batch_rec_) groups_[T] = G;
    P2pExpertPool* const p2p_pool = verify_get_p2p_pool(this);
    const bool p2p_eligible =
        p2p_pool != nullptr && p2p_pool->valid() && p2p_pool->p2p_verified() &&
        !ar_on() && !ar_off_ && !batch_rec_ && !remote_opt_ && !prof_on_ &&
        hits_.d_res != nullptr && hits_.cache_base != nullptr &&
        (int64_t) ((G == 2 ? (T + 1) / 2 : T) * K) <= P2pExpertPool::kMaxCap;
    const bool p2p_ar = p2p_eligible && p2p_pool->all_resident();
    const bool p2p_partial = p2p_eligible && !p2p_pool->all_resident();
    // BW-MEASURE (dispatch counters, include/slender/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    slender::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : ((ar_on() || p2p_ar) ? 0 : 1));
    const auto& lay_win = slender::kernels::cpu::expert_layout();
    const bool slot_off_ready = (hits_.slot_off == nullptr || slot_off_d_ != nullptr);
    const bool dres_coherent = hits_.d_res != nullptr && hits_.cache_base != nullptr && hits_.blob > 0 &&
                               !always_publish_ && adapt_gate_ == nullptr && !foresight_slots_on() &&
                               !adapt_evict_sync_disabled() && slot_off_ready;
    // S04: arch-specific narrow_blocks (6 on sm_120 36-SM 5060 Ti, 8 on sm_89 60-SM 4070 Ti, sm_count/8 elsewhere)
    // and ultra-light la_blocks (2 on sm_120 -> 94.5% SMs free for attn, 4 on sm_89 -> 93.3% SMs free).
    const int narrow_blocks = (cc_major_ == 12 && sm_count_ > 0 && sm_count_ <= 48)
                                  ? 6
                                  : ((cc_major_ == 8 && cc_minor_ == 9 && sm_count_ > 0 && sm_count_ <= 72)
                                         ? 8
                                         : std::clamp(sm_count_ > 0 ? sm_count_ / 8 : 8, 6, 16));
    const int la_blocks = (cc_major_ == 12 && sm_count_ > 0 && sm_count_ <= 48)
                              ? 2
                              : std::clamp(sm_count_ > 0 ? sm_count_ / 12 : 4, 2, 6);
    const int la_mode = expert_lookahead_mode();
    const int la_min_votes = expert_lookahead_min_votes();
    const int la_pcie_hint = pcie_frac_hint_ > 0.0
                                 ? (std::max)(1, (std::min)(256, (int) (pcie_frac_hint_ * 256.0 + 0.5)))
                                 : 128;
    unsigned long long* const la_stats_ptr = (expert_lookahead_stats() || bal_ != nullptr) ? la_stats_ : nullptr;
    const int zd_env = zero_doorbell_mode();
    const bool mixed_lut_ready = !lay_win.mixed_experts ||
                                 (mixed_lookahead_on() && d_expert_tier_ != nullptr && d_tier_bytes_ != nullptr &&
                                  bytes2_off_ > 0);
    const bool zd_eligible = zd_env != 0 && !adapt_fetch_ && !host_ptrs_dynamic_ && mixed_lut_ready && dres_coherent &&
                             d_host_ptrs_ != nullptr && d_host_ptrs_count_ >= g.n_layers * g.n_expert &&
                             staging_ != nullptr && sink_.pcie_mode == 2 && !ar_on() && !p2p_ar && !p2p_partial && !remote_opt_ && !prof_on_ &&
                             !device_plan_ && !batch_rec_ && G == 1 && skip_ != nullptr &&
                             m_gpu_handled_ != nullptr && m_bal_ == nullptr &&
                             (int64_t) T * K <= 256;
    const bool zero_doorbell = zd_eligible &&
                               (zd_env == 1 || (pcie_frac_hint_ >= 0.85 && T <= 4 && slender::core::tail_skip_rank() == 0));
    const bool gpu_hit_overlap = gpu_hit_overlap_on() && dres_coherent && !ar_on() && !p2p_ar && !device_plan_ &&
                                 !zero_doorbell && !remote_opt_ && !prof_on_ && hit_pl_ != nullptr &&
                                 (int64_t) ((G == 2 ? (T + 1) / 2 : T) * K) <= 256 &&
                                 staging_ != nullptr && pcie_overlap_on() && sink_.pcie_mode == 2 &&
                                 pcie_cs_ != nullptr && ev_pcie_fork_ != nullptr && ev_pcie_join_ != nullptr;
    const bool hit_fast_bypass = all_hit_bypass_on() && gpu_hit_overlap && G == 1 &&
                                 skip_ != nullptr && m_gpu_handled_ != nullptr &&
                                 !always_publish_ && !remote_opt_ && !prof_on_ && !p2p_partial;
    // Programmatic dependent launch (pdl.hpp; sm_90+, SLENDER_PDL auto ON for all-resident graphs and partial-VRAM
    // sh9 / inline-Q8_0-shared graphs without sh_cs_ forks on sm_120; SLENDER_PDL=0/1 overrides): removing the 40
    // sh_cs_ forks via sh9 or shared_expert_q8_0_inline unlocks PDL=1 across the entire 40-layer partial-VRAM graph!
    const bool pdl_partial_sh9 = [&]() {
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        if (!gpu_hit_overlap || !lay_win.native) return false;
        int no_fork_layers = 0;
        const bool sh9_on = slender::kernels::native_expert_sh9_enabled();
        const bool exl3_sh9_on = T == 1 && slender::kernels::exl3_sh9_enabled() &&
                                 slender::kernels::exl3_sh9_supported(N, g.n_ff, 0) &&
                                 lfuse_on(T) && g_lfuse_gate();
        const bool sh_inl_on = sh_inline_on() && T <= 8 && N == 2048 && g.n_ff == 512 && lfuse_on(T) && g_lfuse_gate();
        const int64_t n_stage = le_ - lb_;
        for (int64_t l = lb_; l < le_; ++l) {
            if ((size_t) l >= lay_win.fmt.size()) continue;
            const auto& f = lay_win.fmt[(size_t) l];
            if (sh9_on && slender::kernels::native_expert_sh9_supported(f.gu_type, f.d_type, N, g.n_ff)) {
                ++no_fork_layers;
                continue;
            }
            if (sh_inl_on || exl3_sh9_on) {
                const LayerView lv(wt, l);
                const WeightRef *tsg = lv.get("ffn_gate_shexp.weight"), *tsu = lv.get("ffn_up_shexp.weight"),
                                *tsd = lv.get("ffn_down_shexp.weight"), *tsgi = lv.get("ffn_gate_inp_shexp.weight");
                auto sh_shape = [](const WeightRef* w) { return (w->ne0 == 2048 && w->ne1 == 512) || (w->ne0 == 512 && w->ne1 == 2048); };
                if (tsg && tsu && tsd && tsgi && tsg->native_data && tsu->native_data && tsd->native_data &&
                    tsg->native_type == 8 && tsu->native_type == 8 && tsd->native_type == 8 &&
                    sh_shape(tsg) && sh_shape(tsu) && sh_shape(tsd)) {
                    ++no_fork_layers;
                }
            }
        }
        return no_fork_layers * 2 >= (int) n_stage && no_fork_layers > 0;
#else
        return false;
#endif
    }();
    const bool pdl_win_on = G == 1 && pdl_enabled() &&
                            (pdl_env_mode() == 1 || std::getenv("SLENDER_DF_PDL") != nullptr ||
                             (!batch_rec_ && (ar_on() || p2p_ar || pdl_partial_sh9)));
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(pdl_win_on);
    const int ghp_env = gpu_hit_plan_mode();
    const bool gpu_hit_plan = !gpu_hit_overlap &&
                              (ghp_env == 1 || (ghp_env < 0 && pcie_frac_hint_ == 0.0)) &&
                              dres_coherent && !ar_on() && !p2p_ar && !device_plan_ &&
                              !zero_doorbell && !remote_opt_ && !prof_on_ && hit_pl_ != nullptr &&
                              (int64_t) ((G == 2 ? (T + 1) / 2 : T) * K) <= 256;
    const bool pcie_overlap = !gpu_hit_overlap &&
                              staging_ != nullptr && pcie_overlap_on() && sink_.pcie_mode == 2 && !prof_on_ && !ar_on() && !p2p_ar &&
                              (!gpu_hit_plan || la_mode != 0) &&
                              pcie_cs_ != nullptr && ev_pcie_fork_ != nullptr && ev_pcie_join_ != nullptr;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    VerifierP06State* const p06_sdma = p06_get(this);
    const bool hip_sdma_stage = hip_sdma_stage_on() && !gpu_hit_overlap && !pcie_overlap &&
                                !ar_on() && !p2p_ar && !zero_doorbell && !device_plan_ &&
                                !remote_opt_ && !prof_on_ && sink_.pcie_mode == 2 &&
                                staging_ != nullptr && p06_sdma != nullptr &&
                                p06_sdma->d_flagB != nullptr && p06_sdma->hip_copy_prio_ok;
    if (p06_sdma != nullptr && !ar_on() && !p2p_ar) p06_sdma->hip_sdma_active = hip_sdma_stage;
#else
    const bool hip_sdma_stage = false;
#endif
    (void) hip_sdma_stage;
    const bool mixed_la_ready = !lay_win.mixed_experts ||
                                (mixed_lut_ready && la_bytes_[0] != nullptr && la_bytes_[1] != nullptr &&
                                 fetch_bytes_tmp_ != nullptr);
    const bool lookahead_on = la_mode != 0 && mixed_la_ready && (gpu_hit_overlap || pcie_overlap) && dres_coherent &&
                              la_ready_ && la_cap_ > 0 &&
                              d_host_ptrs_ != nullptr && d_host_ptrs_count_ >= g.n_layers * g.n_expert &&
                              (pcie_frac_hint_ > 0.0 || bal_ != nullptr) &&
                              !ar_on() && !p2p_ar && !zero_doorbell && !remote_opt_ && !prof_on_ && !batch_rec_ &&
                              T <= slender::kernels::kVerifyNarrowT && G == 1 &&
                              ev_la_fork_ != nullptr && ev_la_done_[0] != nullptr &&
                              ev_la_done_[1] != nullptr && ev_la_plan_done_ != nullptr &&
                              lay_win.max_blob > 0;
    if (gpu_hit_plan || gpu_hit_overlap) gpu_hit_plan_used_ = true;
    if (zero_doorbell) zero_doorbell_used_ = true;
    if (lookahead_on) {
        lookahead_used_ = true;
        if (bal_ != nullptr) bal_->set_lookahead_cap(la_cap_);
    } else if (bal_ != nullptr && !lookahead_used_) {
        bal_->set_lookahead_cap(0);
    }
    bool la_pending = false;
    int la_buf = 0;
    (void) narrow_blocks; (void) la_blocks; (void) la_mode; (void) la_min_votes; (void) la_pcie_hint;
    (void) la_stats_ptr; (void) lookahead_on; (void) la_pending; (void) la_buf; (void) gpu_hit_overlap;
    (void) hit_fast_bypass; (void) hit_bypass_ready_;
#if !defined(SLENDER_GPU_METAL)
    auto launch_lookahead = [&](int64_t target_l, int nb, int n_cur, int tb_cur, bool need_fork) {
        const WeightRef* wr_tgt = LayerView(wt, target_l).get("ffn_gate_inp.weight");
        int w_dtype = -1;
        if (wr_tgt != nullptr && wr_tgt->data != nullptr && !wr_tgt->quantized()) {
            if (wr_tgt->kind == WeightKind::Bf16InF32) w_dtype = 0;
            else if (wr_tgt->kind == WeightKind::F32) w_dtype = 1;
            else if (wr_tgt->kind == WeightKind::F16InF32 ||
                     (wr_tgt->kind == WeightKind::Verbatim && wr_tgt->bytes == (uint64_t) NE * (uint64_t) N * 2))
                w_dtype = 2;
        }
        const int64_t bb_tgt = (int64_t) lay_win.blob_bytes(target_l);
        if (w_dtype >= 0 && bb_tgt > 0 && (bb_tgt % 16) == 0 && (uint64_t) bb_tgt <= lay_win.max_blob) {
            if (need_fork) {
                note_prio_fork(cs);
                cudaEventRecord(ev_la_fork_, cs);
                cudaStreamWaitEvent(pcie_cs_, ev_la_fork_, 0);
            }
            const bool mixed_l = lay_win.mixed_experts && d_expert_tier_ != nullptr && d_tier_bytes_ != nullptr &&
                                 la_bytes_[nb] != nullptr;
            const uint8_t* tier_tgt = mixed_l ? (d_expert_tier_ + (size_t) target_l * (size_t) g.n_expert) : nullptr;
            const uint32_t* tbytes_tgt =
                mixed_l ? (d_tier_bytes_ + (size_t) target_l * (size_t) slender::kernels::cpu::kMaxExpertTiers) : nullptr;
            uint32_t* la_b_tgt = mixed_l ? la_bytes_[nb] : nullptr;
            lookahead_plan(mixed_ + tb_cur * N, wr_tgt->data, w_dtype,
                           hits_.d_res + target_l * g.n_expert,
                           d_host_ptrs_ + target_l * g.n_expert,
                           n_cur, (int) N, (int) NE, (int) K, la_cap_, la_pcie_hint, la_min_votes,
                           la_logits_, la_src_[nb], la_n_[nb], la_stats_ptr, pcie_cs_,
                           tier_tgt, tbytes_tgt, la_b_tgt, d_la_cap_);
            cudaEventRecord(ev_la_plan_done_, pcie_cs_);
            fetch_blobs_narrow(la_src_[nb], la_n_[nb], la_stage_[nb], bb_tgt, la_cap_, la_blocks, pcie_cs_,
                               nullptr, la_b_tgt);
            note_prio_tail(pcie_cs_, +1);
            cudaEventRecord(ev_la_done_[nb], pcie_cs_);
            la_pending = true;
            la_buf = nb;
        }
    };
#endif
    slender::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) device_plan_);
    slender::dispatch::notef("win q9 pcie_overlap=%ld gpu_hit_plan=%ld lookahead=%ld",
                            (long) pcie_overlap, (long) gpu_hit_plan, (long) lookahead_on);
    slender::dispatch::notef("win q9 zero_doorbell=%ld gpu_hit_overlap=%ld narrow_blocks=%ld",
                            (long) zero_doorbell, (long) gpu_hit_overlap, (long) narrow_blocks);
    slender::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) pdl_win_on, (long) side_mixer_mode, (long) side_proj);
    slender::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_on(), (long) prof_on_);
    slender::dispatch::notef("win ple_p2p=%ld", (long) ple_p2p_on_);
    // SLENDER_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // SLENDER_SIDE_MIXER wins
    auto fork = [&](int i) {
        cudaEventRecord(df_fork_, cs);
        cudaStreamWaitEvent(df_side_[i], df_fork_, 0);
    };
    auto join = [&](int i) {
        cudaEventRecord(df_join_[i], df_side_[i]);
        cudaStreamWaitEvent(cs, df_join_[i], 0);
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // SLENDER_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    copy_i32_from_mapped(tok_, m_tok_, T, cs);
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        fork(1);
        in_s = df_side_[1];
        inputs_pending = true;
    }
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
    if (lb_ > 0) {
        const float* hin = (p2p_hand_in_ != nullptr ? p2p_hand_in_ : hand_in_) + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        const bool direct_in = !batch_rec_ && hrow0 == 0 && prev_ != nullptr && prev_->p2p_direct_stage_input_;
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (p2p_hflag_in_d_ != nullptr && !batch_rec_) {
            slender::core::layer_split_p2p::wait_flag(p2p_hflag_in_d_, 1u, hflag_in_d_, herr_d_, g_split_wait_ns, cs);
        } else if (hflag_in_d_ != nullptr && !batch_rec_) {
            wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        }
        if (direct_in) {
            // Zero-copy stage input: Stage i already wrote R_, bo_, inj2_ directly into this GPU's local VRAM.
        } else if (p2p_hand_in_ != nullptr &&
                   slender::core::layer_split_p2p::direct_p2p_verified(prev_ != nullptr ? prev_->device_ : device_, device_)) {
            slender::core::layer_split_p2p::unpack_packed(R_, bo_, inj2_, hin,
                                                         (int64_t) T * HC * N, (int64_t) T * N, (int64_t) T * HC, cs);
        } else {
            copy_from_mapped(R_, hin, (int64_t) T * HC * N, cs);
            copy_from_mapped(bo_, hin + (size_t) T * HC * N, (int64_t) T * N, cs);
            copy_from_mapped(inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC, cs);
        }
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
#if defined(SLENDER_HAVE_LORA)
        if (lora_ && lora_->token_embd())
            slender::kernels::lora_embd_add_f32(tok_, *lora_->token_embd(), emb_, T, cs);
#endif
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
#if defined(SLENDER_HAVE_LORA)
        if (lora_ && lora_->token_embd())
            slender::kernels::lora_embd_add_f32(tok_, *lora_->token_embd(), emb_, T, cs);
#endif
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately)
    std::vector<int64_t> gdn_idx((size_t) g.n_layers, -1), qsa_idx((size_t) g.n_layers, -1);
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    auto pre = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
#if defined(SLENDER_HAVE_LORA)
        const slender::core::LoraLayer* const ll = lora_ ? lora_->layer((int) l) : nullptr;
#endif
#if !defined(SLENDER_GPU_METAL)
        // Queue 9.2 / Wave 2D Mode 2: ensure previous layer's lookahead_plan finished reading mixed_ before gr_read_group(0) overwrites it.
        if (la_pending && la_mode == 2 && grp == 0) cudaStreamWaitEvent(cs, ev_la_plan_done_, 0);
#endif
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
            wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
            wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
            wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            if (grp == 0) {
                if (ar_on() || p2p_ar || zero_doorbell || device_plan_ || hit_fast_bypass) wait_flag_ge(m_flag_, 1, cs);
                copy_from_mapped(ple_, ple_p2p_on_ ? d_ple_p2p_ : m_ple_, (int64_t) T * N, cs);
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes((int) N));
            static const bool ple_batch_env = [] {
                const char* e = std::getenv("SLENDER_PLE_BATCH");
                return !e || e[0] != '0';
            }();
            PleWeights pw = ss.ple.w;
            pw.n_embd = (int) N;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 &&
                                      (pw.key_bf16 != nullptr || nkey) &&
                                      pw.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (SLENDER_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            static const bool ple_batch = [] { const char* e = std::getenv("SLENDER_PLE_BATCH"); return e && e[0] == '1'; }();
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_batch_kv) {
                try {
                    if (pw.key_bf16 != nullptr) {
                        bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, pw.key_bf16,
                                                  xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    } else {
                        native_quantize_q8_1(ple_ + (size_t) tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_,
                                    xn_ + (size_t) tb * HC * N, (int) N, (int) (HC * N), n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, pw.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * HC * N,
                                                  HC * N, N, HC * N, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * HC * N,
                                    (int) N, (int) (HC * N), n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // SLENDER_DF_PLE (opt-in: SLENDER_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's history snapshots.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            static const bool ple_post_env = [] {
                const char* e = std::getenv("SLENDER_DF_PLE");
                return e != nullptr && std::atoi(e) != 0;
            }();
            const bool ple_post = ple_batch_kv && ple_post_env && !batch_rec_;
            // Batch windows: all slots' PLE post-projection ops + per-slot history advance (+ optional snapshot)
            // in 6 launches total instead of 7 * B (+ B copies).
            const bool ple_batch_slots = ple_batch_kv && batch_rec_ && batch_ple_post_on() &&
                                         (N == 2048 || N == 2560) && HC == 4 && K >= HC && g.hc_lr >= HC &&
                                         n > 1 && n <= slender::kernels::kGdnMaxGroups;
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (SLENDER_NO_MULTI_GR=1: per token)
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_batch_slots) {
                if (!multi_write)
                    for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                float* qn = parts_ + (size_t) tb * K * N;
                float* gated = hit_out_ + (size_t) tb * K * N;
                float* pgate = lo_ + (size_t) tb * g.hc_lr;
                slender::kernels::PleHistBatchArgs ph;
                for (int t = tb; t < te;) {
                    const int first = t;
                    while (t < te && brow_[t] == brow_[first]) ++t;
                    ph.hist[ph.n_groups] = slot_ss(first).ple_hist;
                    ph.row0[ph.n_groups] = first - tb;
                    ph.n_rows[ph.n_groups] = t - first;
                    ++ph.n_groups;
                }
                try {
                    ple_postops_batch_slots(ph, xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, pw,
                                            qn, gated, pgate, n, keep_rows ? nullptr : hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (batch slots): ") + e.what();
                    return false;
                }
            } else if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x hc_dim (K * N >= hc_dim per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x hc_dim
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    native_ple_postops_batch_snap(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                  pw, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * HC * N; pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            pw, po, ss.ple.scratch, cs, (int) N);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs, (int) N);
                    }
                    ple_history_advance(hist, normalized, cs, (int) N);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows && !self_commit) copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            slender::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
                a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
                a.q8_down = (const uint8_t*) wd[half]->hc_q8; a.q8_up = (const uint8_t*) wu[half]->hc_q8;
                a.q8_inject = (const uint8_t*) wi[half]->hc_q8;
                a.s_down = wd[half]->q8_scale; a.s_up = wu[half]->q8_scale;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                a.n_embd = (int) g.n_embd; a.hc_lr = (int) g.hc_lr;
                if (qcnt_ != nullptr) {   // S26 SLENDER_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * (N / 32) * 36;
                    else if (slender::kernels::cpu::expert_layout().native) a.q8_mixed = nat_xq_ + (size_t) t * (N / 32) * 36;
                }
            }
            if (slender::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // SLENDER_HC_PERSIST=1; q8_mixed is never set there
            return fused_gr_read_multi(fa, n, xn_ + (size_t) tb * HC * N, cs, (prof_on_ && grp == 0) ? prof_ : nullptr,
                                (int) (l * kProfPer + (half == 0 ? 27 : 30)));
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (SLENDER_QFUSE)
#if !defined(SLENDER_GPU_METAL)
        // Wave 2D Mode 1 (post-MoE pre-attn): fork layer l lookahead immediately after gr_read_group(0) so PCIe
        // pre-copy overlaps with layer l's entire attention/GDN mixer on cs.
        if (lookahead_on && la_mode == 1 && grp == 0) {
            launch_lookahead(l, (int) (l & 1), n, tb, /*need_fork=*/true);
        }
#endif
        // --draft-tap block-input: the tensor this layer's attention reads, after the hyper-connection mix and per-stream norm (gr_read
        // above, into mixed_) and before any attention kernel - the Qwen4/RadixArk tap.  The default style taps the layer's completed output
        // in post() instead (df2_tap_gr); each style writes the layer's own tap slot only, so neither can overwrite the other.
#if defined(SLENDER_HAVE_DFLASH2)
        if (tap_on_ && tap_block_ && (!batch_rec_ || tap_batch_) && l >= 0 && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            slender::kernels::df2_tap_rows(mixed_ + (size_t) tb * N, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                          nt * N, N, 1, n, cs);
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
            if (!taps_ev_at_head && l == max_tap_l && grp == G - 1) record_taps_ev();
#endif
        }
#endif
        {   // measurement only: SLENDER_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            static const int dummy = [] { const char* e = std::getenv("SLENDER_DUMMY_NODES"); return e != nullptr ? std::atoi(e) : 0; }();
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            join(1);
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
        bool il_ready = false;   // xil_ holds xq_'s interleaved copy (reset whenever xq_ is rewritten)
        // a projection input's q8_1 blocks and their interleaved copy in one launch (native_quantize_q8_1_il, the same
        // bytes): Turing default (+0.5..+1 % decode, two launches fewer per GDN layer and per QSA layer); SLENDER_QIL=0 / 1
        // forces it off / on
        auto quant_in = [&](const float* x, int n_in) {
#if !defined(SLENDER_USE_HIP)
            static const int qil_env = [] { const char* v = std::getenv("SLENDER_QIL"); return v != nullptr ? std::atoi(v) : -1; }();
            const bool qil = qil_env >= 0 ? qil_env != 0 : device_is_sm75();
            if (qil && n >= 2 && n <= 4 && g_mmvq_il()) {
                slender::kernels::native_quantize_q8_1_il(x, xq_, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, xq_, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (g_mmvq_il() && slender::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    slender::kernels::native_q8_1_interleave(xq_, xil_, n_in, n, cs);
                    il_ready = true;
                }
                slender::kernels::native_mmvq_il(w->native_type, w->native_data, xq_, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, xq_, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = reinterpret_cast<float*>(ss.gdn_layer_state_ptr(g, gi - ss.gdn_ord0));
                float* conv = ss.gdn_layer_conv_ptr(g, gi - ss.gdn_ord0);
                const bool gdn_bf16 = ss.gdn_state_is_bf16();
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                if (gdn_sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                // Queue 11B (Item D6-b) & Wave E2 Batch 2C (dense_i8_tc):
                // On sm_80+ CUDA at T >= min_t (default 3), dispatch Q8_0 GDN attn_qkv + attn_gate (z) to a single
                // fused double-buffered cp.async.cg INT8 TC launch (or individual INT8 TC launches when FUSE=0).
                const bool dense_tc_qkv_z =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    !br && !prof_on_ &&
                    wqkv->native_type == 8 && wg->native_type == 8 &&
                    !slender::kernels::native_q8_0_packed_enabled() &&
                    std::getenv("SLENDER_Q8_SM60") == nullptr &&
                    slender::kernels::dense_i8_tc_decode_enabled() &&
                    n >= slender::kernels::dense_i8_tc_min_t() && n <= 64;
#else
                    false;
#endif
                const bool dense_tc_fuse_qkv_z = dense_tc_qkv_z && slender::kernels::dense_i8_tc_fuse_enabled() &&
                                                 ((int) N % 256) == 0;
                const bool fuse_qkv_z =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    !dense_tc_qkv_z &&
                    fuse_gdn_qkv_z_on() && !br && !prof_on_ &&
                    wqkv->native_type == 8 && wg->native_type == 8 &&
                    !slender::kernels::native_q8_0_packed_enabled() &&
                    std::getenv("SLENDER_Q8_SM60") == nullptr &&
                    slender::kernels::native_mmvq_multi_exact() &&
                    slender::kernels::fused_gdn_qkv_z_q8_0_supported((int) N, n);
#elif defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                    fuse_gdn_qkv_z_on() && !br &&
                    wqkv->native_type == 8 && wg->native_type == 8 &&
                    !slender::kernels::native_q8_0_packed_enabled() &&
                    n >= 1 && n <= 8 && slender::kernels::hip_dense_gemv_enabled();
#else
                    false;
#endif
                const bool gdn_side_proj = side_proj && !fuse_qkv_z && !dense_tc_fuse_qkv_z;
                // When not profiling and not using side streams or fused Q8_0 qkv+z, run attn_gate (z) right after
                // attn_qkv while xq_/xil_ is still hot in L2, and let conv(+ab) feed gdn_step_norm_multi hot in L2.
                const bool z_early = !fuse_qkv_z && !dense_tc_fuse_qkv_z && !gdn_side_proj && !br && !prof_on_;
                if (gdn_side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = g_mmvq_il() && slender::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        slender::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (g_il) slender::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (br) {   // SLENDER_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    fork(0);
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    fork(1);
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
                const bool fuse_ab = fuse_convab_on() && !br && !batch_rec_ && !prof_on_ && !gdn_sidem;   // the side mixer computes the gates on its branch
                slender::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) gdn_sidem, (long) gdn_side_proj, (long) br);
                slender::dispatch::notef("gdn layer: conv+ab fused=%ld qkv+z fused=%ld batch_rows=%ld", (long) fuse_ab, (long) fuse_qkv_z, (long) batch_rec_);
                if (dense_tc_fuse_qkv_z) {
                    const slender::kernels::DenseQ8Seg segs[2] = {
                        {wqkv->native_data, qkv + (size_t) tb * C, (int) C},
                        {wg->native_data, z_ + (size_t) tb * ZV, (int) ZV},
                    };
                    if (!slender::kernels::dense_i8_tc_q8_multi(segs, 2, xq_, (int) N, n, cs)) {
                        mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                        mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                    }
                } else if (fuse_qkv_z) {
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                    if (!slender::kernels::hip_dense_gemv_q8_0_dual(wqkv->native_data, wg->native_data, xq_,
                                                                   qkv + (size_t) tb * C, z_ + (size_t) tb * ZV,
                                                                   (int) N, (int) C, (int) ZV, n, cs)) {
                        mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                        mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                    }
#else
                    slender::kernels::fused_gdn_qkv_z_q8_0(wqkv->native_data, wg->native_data, xq_,
                                                          qkv + (size_t) tb * C, z_ + (size_t) tb * ZV,
                                                          (int) N, (int) C, (int) ZV, n, cs);
#endif
                } else if (!gdn_side_proj) {
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);   // with gdn_side_proj: above, first
                    if (z_early) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                }
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->attn_qkv && lora_h_)
                    slender::kernels::lora_add_f32(xm, *ll->attn_qkv, qkv + (size_t) tb * C, n, lora_h_, (int) N, (int) C, cs);
#endif
                stamp(l, 2, grp);
                const bool use_gdn_core_fused =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    gdn_core_want && !br && tb == 0 && !gdn_sidem &&
                    (!self_commit || n == 1);
#else
                    false;
#endif
                if (use_gdn_core_fused) {
                    stamp(l, 3, grp);
                    stamp(l, 4, grp);
                    if (!gdn_side_proj && !fuse_qkv_z && !dense_tc_fuse_qkv_z && !z_early) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                    stamp(l, 5, grp);
                    if (gdn_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the gate projection's branch could not join";
                        return false;
                    }
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->attn_gate && lora_h_)
                        slender::kernels::lora_add_f32(xm, *ll->attn_gate, z_ + (size_t) tb * ZV, n, lora_h_, (int) N, (int) ZV, cs);
#endif
                    slender::kernels::gdn_core_fused(state, conv, qkv, (const float*) wc->data,
                                                    xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data,
                                                    (const float*) wdt->data, (const float*) wsa->data,
                                                    z_, (const float*) wnm->data, EPS, y_,
                                                    g_qfuse() ? (void*) xq_ : nullptr,
                                                    self_commit ? nullptr : hb,
                                                    self_commit ? nullptr : gate,
                                                    self_commit ? nullptr : beta,
                                                    (int) N, (int) C, (int) HK, (int) HV, n,
                                                    self_commit, gdn_bf16, cs);
                    stamp(l, 6, grp);
                } else {
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    slender::kernels::GdnConvL2BatchArgs ca;
                    bool fits = batch_gdn_groups_on();
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* cx = sx.gdn_layer_conv_ptr(g, gi - sx.gdn_ord0);
                        if (fits && ca.n_groups < slender::kernels::kGdnMaxGroups) {
                            ca.conv_state[ca.n_groups] = cx;
                            ca.row0[ca.n_groups] = first;
                            ca.n_rows[ca.n_groups] = t - first;
                            ++ca.n_groups;
                        } else {
                            fits = false;
                        }
                    }
                    if (fits && ca.n_groups > 1) {
                        gdn_conv_l2_batch(ca, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS,
                                          keep_rows, cs);
                    } else if (fits && ca.n_groups == 1) {
                        gdn_conv_l2_multi(ca.conv_state[0], qkv + (size_t) ca.row0[0] * C, (const float*) wc->data,
                                          hb + (size_t) ca.row0[0] * C, (int) C, (int) (2 * HK), EPS, ca.n_rows[0], cs,
                                          0, keep_rows);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            SessionState& sx = slot_ss(first);
                            const float* cx = sx.gdn_layer_conv_ptr(g, gi - sx.gdn_ord0);
                            gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                              hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                              keep_rows);
                        }
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    join(0);
                    join(1);
                } else {
                if (!fuse_ab && !gdn_sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                if (!gdn_side_proj && !fuse_qkv_z && !dense_tc_fuse_qkv_z && !z_early) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                stamp(l, 5, grp);
                if (gdn_side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (gdn_sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->attn_gate && lora_h_)
                    slender::kernels::lora_add_f32(xm, *ll->attn_gate, z_ + (size_t) tb * ZV, n, lora_h_, (int) N, (int) ZV, cs);
#endif
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                if (batch_rec_ && batch_gdn_groups_on() && te - tb <= slender::kernels::kGdnMaxGroups) {
                    slender::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = reinterpret_cast<float*>(sx.gdn_layer_state_ptr(g, gi - sx.gdn_ord0));
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // SLENDER_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                        ++gg.n;
                    }
                    slender::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, keep_rows, cs, gdn_bf16);
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = reinterpret_cast<float*>(sx.gdn_layer_state_ptr(g, gi - sx.gdn_ord0));
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0, nullptr,
                                            sx.gdn_state_is_bf16());
                    }
                } else
                gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                    (int) HV, te, self_commit ? one_ : nullptr, cs, tb, g_qfuse() ? (void*) xq_ : nullptr,
                                    gdn_bf16);
                stamp(l, 6, grp);
                }
                // SLENDER_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
                if (!g_qfuse() || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->ssm_out && lora_h_)
                    slender::kernels::lora_add_f32(y_ + (size_t) tb * ZV, *ll->ssm_out, bo_ + tb * N, n, lora_h_,
                                                  (int) ZV, (int) N, cs);
#endif
            } else {
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                const QsaState& st = ss.qsa_states[qi];
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (native_qsa_enabled()) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); SLENDER_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                const bool fuse_nr = native_qsa_enabled() && native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, cs);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (SLENDER_DEC_BATCH=0: token by token)
                // SLENDER_DF_QB_Q4 (default on since 0.1.45; SLENDER_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                static const bool qb_q4 = [] {
                    const char* e = std::getenv("SLENDER_DF_QB_Q4");
                    return e == nullptr || std::atoi(e) != 0;
                }();
                const bool qb = dec_batch && n > 1 && native_qsa_enabled() && native_rope_enabled() && (!st.kv_q4 || qb_q4);
                // Queue 6.15 (SLENDER_QSA_MTP_SHARE): reuse row 0's QSA selection (+ newly appended causal window
                // positions) across rows 1..n-1 of a contiguous speculative chain of the same sequence/slot.
#if !defined(SLENDER_GPU_METAL)
                const bool mtp_share = !batch_rec_ && n >= 2 && qsa_mtp_share_on();
                bool batch_mtp_share = false;
                if (batch_rec_ && qsa_mtp_share_on()) {
                    for (int t = tb + 1; t < te; ++t) {
                        if (brow_[t] == brow_[t - 1]) { batch_mtp_share = true; break; }
                    }
                }
#else
                const bool mtp_share = false;
                const bool batch_mtp_share = false;
#endif
                if (!q8_attn) quant_in(xm, (int) N);
                // SLENDER_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb;
                if (qbr) {
                    fork(0);
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->attn_q && lora_h_)
                        slender::kernels::lora_add_f32(xm, *ll->attn_q, qfull_ + tb * NH * 2 * HD, n,
                                                      lora_h_ + 2u * lora_h_stride_, (int) N, (int) (NH * 2 * HD), df_side_[0]);
#endif
                    copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD,
                                      df_side_[0]);
                    norm_rope_on(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, df_side_[0]);
                    if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, df_side_[0]);   // <Hq, Hk> = <q, k>
                    fork(1);
                    if (mtp_share) {
                        bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                            (int) N, (int) (IQ * ID), df_side_[1]);
#if defined(SLENDER_HAVE_LORA)
                        if (ll && ll->idx_q && lora_h_)
                            slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->idx_q, qidx_ + tb * IQ * ID, 1,
                                                          lora_h_ + lora_h_stride_, (int) N, (int) (IQ * ID), df_side_[1]);
#endif
                        norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) IQ, (int) ID, pos_ + tb * NH, df_side_[1]);
                    } else {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                  IQ * ID, N, IQ * ID, n, df_side_[1]);
#if defined(SLENDER_HAVE_LORA)
                        if (ll && ll->idx_q && lora_h_)
                            slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->idx_q, qidx_ + tb * IQ * ID, n,
                                                          lora_h_ + lora_h_stride_, (int) N, (int) (IQ * ID), df_side_[1]);
#endif
                        norm_rope_on(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                    }
                }
                // SLENDER_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (SLENDER_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    if (fuse_nr && native_norm_rope_usable(cols, (int) s.n_rot)) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rope_scaling(), pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto idx_key = [&](cudaStream_t ns) {
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->idx_k && lora_h_)
                        slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->idx_k, idx_raw + tb * ID, n,
                                                      ns == cs ? lora_h_ : (lora_h_ + lora_h_stride_), (int) N, (int) ID, ns);
#endif
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (batch_rec_) {   // snapshot each slot's indexer tail before its first proposed row
                        for (int t = tb; t < te && !keep_rows; ++t)
                            if (t == tb || brow_[t] != brow_[t - 1])
                                copy_from_mapped(tail_snap_b_ + ((size_t) brow_[t] * nQall + qi) * TS,
                                                 slot_ss(t).qsa_states[qi].idx_tail, TS, ns);
                    } else
                    if (grp == 0 && !self_commit) copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                                   st.idx_wht_q8, st.idx_wht_meta};
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rope_scaling(), ns);
                    } else if (dec_batch && !g_no_batch_kv && batch_rec_ && n > 1 &&
                               s.idx_dim == 128 && s.idx_block == 4 && s.n_rot == 64 && !st.idx_fp16 && !st.idx_wht) {
                        slender::kernels::QsaIdxAppendBatchArgs ia;
                        bool fits = true;
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            if (ia.n_groups < slender::kernels::kGdnMaxGroups) {
                                const QsaState& sx = slot_ss(first).qsa_states[qi];
                                if (sx.idx_fp16 || sx.idx_wht) { fits = false; continue; }
                                ia.tail[ia.n_groups] = sx.idx_tail;
                                ia.dead[ia.n_groups] = sx.idx_dead;
                                ia.pooled[ia.n_groups] = sx.idx_pooled;
                                ia.block_pos[ia.n_groups] = sx.idx_block_pos;
                                ia.tail_src[ia.n_groups] = nullptr;
                                ia.pos_dev[ia.n_groups] = step_ + (size_t) first * kStepCount + kStepPos;
                                ia.row0[ia.n_groups] = first;
                                ia.n_rows[ia.n_groups] = t - first;
                                ia.max_cells[ia.n_groups] = (int) sx.max_cells;
                                ++ia.n_groups;
                            } else {
                                fits = false;
                            }
                        }
                        if (fits && ia.n_groups > 1) {
                            qsa_idx_append_batch(ia, idx_raw, kStepCount, 0, (const float*) wikn->data, EPS, s,
                                                 rope_scaling(), ns);
                        } else {
                            for (int t = tb; t < te; ++t) {
                                const QsaState& sx = slot_ss(t).qsa_states[qi];
                                const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, sx.idx_fp16,
                                                           sx.idx_wht_q8, sx.idx_wht_meta};
                                native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                          rope_scaling(), ns);
                            }
                        }
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
                            const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos, sx.idx_fp16,
                                                       sx.idx_wht_q8, sx.idx_wht_meta};
                            native_qsa_indexer_append(idx_raw + t * ID, step_ + t * kStepCount + kStepPos, 0,
                                                      (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                      rope_scaling(), ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (mtp_share) {
                        // Only anchor row tb runs the indexer Q projection + norm/RoPE; rows tb+1..te-1 share its selection
                        float* qx = qidx_ + tb * IQ * ID;
                        bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
#if defined(SLENDER_HAVE_LORA)
                        if (ll && ll->idx_q && lora_h_)
                            slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->idx_q, qx, 1,
                                                          ns == cs ? lora_h_ : (lora_h_ + lora_h_stride_), (int) N, (int) (IQ * ID), ns);
#endif
                        norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + tb * NH, ns);
                    } else if (batch_mtp_share) {
                        // Batched MTP: only the anchor row of each contiguous same-slot group runs indexer Q
                        for (int t = tb; t < te; ++t) {
                            if (t > tb && brow_[t] == brow_[t - 1]) continue;
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
#if defined(SLENDER_HAVE_LORA)
                            if (ll && ll->idx_q && lora_h_)
                                slender::kernels::lora_add_f32(mixed_ + t * N, *ll->idx_q, qx, 1,
                                                              ns == cs ? lora_h_ : (lora_h_ + lora_h_stride_), (int) N, (int) (IQ * ID), ns);
#endif
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                    } else if (qb) {
                        bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, IQ * ID,
                                                  N, IQ * ID, n, ns);
#if defined(SLENDER_HAVE_LORA)
                        if (ll && ll->idx_q && lora_h_)
                            slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->idx_q, qidx_ + tb * IQ * ID, n,
                                                          ns == cs ? lora_h_ : (lora_h_ + lora_h_stride_), (int) N, (int) (IQ * ID), ns);
#endif
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
#if defined(SLENDER_HAVE_LORA)
                            if (ll && ll->idx_q && lora_h_)
                                slender::kernels::lora_add_f32(mixed_ + t * N, *ll->idx_q, qx, 1,
                                                              ns == cs ? lora_h_ : (lora_h_ + lora_h_stride_), (int) N, (int) (IQ * ID), ns);
#endif
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                auto idx_select = [&](cudaStream_t ns) {
                    const int64_t n_sel = mtp_share ? 1 : n;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
                    if (st.idx_wht && st.idx_wht_q8 != nullptr && st.idx_wht_meta != nullptr && !st.idx_fp16 &&
                        wht_scratch_ != nullptr &&
                        slender::kernels::qsa_wht_decode_select(
                            slender::kernels::QsaWhtPlane{st.idx_wht_q8, st.idx_wht_meta, st.idx_pooled_rows},
                            st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_sel,
                            max_blocks_, cap_, s, wht_scratch_, wht_scratch_bytes_, sel_ + (size_t) tb * cap_, ns, -1,
                            reinterpret_cast<slender::kernels::QsaWhtStats*>(wht_stats_dev_))) {
                        // L01 0-ULP WHT-128 progressive selection succeeded
                    } else
#endif
                    if (sel_long_) {   // SLENDER_SELECT_LONG: the long-context window graphs (the same ids)
                        qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_sel,
                                              max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1, st.idx_fp16);
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_sel, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                    } else
#if !defined(SLENDER_GPU_METAL)
                    if (qsa_topk_2launch_on() &&
                        qsa_select_decode_2launch(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount,
                                                  n_sel, max_blocks_, cap_, s, scores_ + (size_t) tb * max_blocks_,
                                                  sel_ + (size_t) tb * cap_, ns, st.idx_fp16)) {
                    } else
#endif
                    {
                        qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_sel,
                                         max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1, st.idx_fp16);
                        qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_sel, max_blocks_, cap_,
                                       s, sel_ + (size_t) tb * cap_, ns);
                    }
#if !defined(SLENDER_GPU_METAL)
                    if (mtp_share)
                        qsa_share_selection_tail(sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, ns);
#endif
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && g_mmvq_il() &&
                                  slender::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                bool q_proj_done = false;
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (!q_proj_done) {
                        if (ns == cs) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                        else if (q_il) slender::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                       qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                        else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                         (int) (NH * 2 * HD), n, ns);
                    }
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->attn_q && lora_h_)
                        slender::kernels::lora_add_f32(xm, *ll->attn_q, qfull_ + tb * NH * 2 * HD, n,
                                                      ns == cs ? lora_h_ : (lora_h_ + 2u * lora_h_stride_),
                                                      (int) N, (int) (NH * 2 * HD), ns);
#endif
                    if (qb) {
                        if (fuse_nr) {   // the q/gate split reads q straight out of the q|gate rows (stride 2 * HD)
                            native_qsa_rms_norm_rope(qfull_ + tb * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data,
                                                     qcur_ + tb * NH * HD, (int) (n * NH), (int) HD, (int) s.n_rot, EPS,
                                                     rope_scaling(), pos_ + tb * NH, ns);
                        } else {
                            copy_rows_strided(qcur_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, (int64_t) n * NH, HD, 2 * HD, ns);
                            norm_rope_s(qcur_ + tb * NH * HD, wqn, (int) (n * NH), (int) HD, pos_ + tb * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qcur_ + tb * NH * HD, (int64_t) n * NH, ns);   // <Hq, Hk> = <q, k>
                    } else {
                        for (int t = tb; t < te; ++t) {
                            float* qc = qcur_ + t * NH * HD;
                            if (fuse_nr) {
                                native_qsa_rms_norm_rope(qfull_ + t * NH * 2 * HD, (int) (2 * HD), (const float*) wqn->data, qc,
                                                         (int) NH, (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos_ + t * NH, ns);
                            } else {
                                if (cudaMemcpy2DAsync(qc, (size_t) HD * 4, qfull_ + t * NH * 2 * HD, (size_t) HD * 2 * 4,
                                                      (size_t) HD * 4, (size_t) NH, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                    err = "verify: the q/gate split failed";
                                    return false;
                                }
                                norm_rope_s(qc, wqn, (int) NH, (int) HD, pos_ + t * NH, ns);
                            }
                            if (st.kv_rot) fwht256_inplace_cuda(qc, NH, ns);   // <Hq, Hk> = <q, k>
                        }
                    }
                    return true;
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    bool fused_prologue = false;
#if !defined(SLENDER_GPU_METAL)
                    const bool no_idx_lora =
#if defined(SLENDER_HAVE_LORA)
                        !(ll && (ll->idx_k || ll->idx_q) && lora_h_);
#else
                        true;
#endif
                    const bool wht_idx_active =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
                        (st.idx_wht && st.idx_wht_q8 != nullptr && st.idx_wht_meta != nullptr && !st.idx_fp16 &&
                         wht_scratch_ != nullptr);
#else
                        false;
#endif
                    if (qsa_fused_prologue_on() && !wht_idx_active && !batch_rec_ && no_idx_lora && fuse_nr &&
                        native_norm_rope_usable((int) ID, (int) s.n_rot) &&
                        ((dec_batch && !g_no_batch_kv) || n == 1) && n >= 1 && n <= 8 &&
                        s.idx_dim == 128 && s.idx_n_head == 4 && s.idx_block == 4 && s.n_rot == 64) {
                        const int n_q = mtp_share ? 1 : n;
                        const int32_t* q_pos = (mtp_share || n == 1) ? (pos_ + tb * NH) : (pos_i + tb * IQ);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16};
                        float* snap_dst = (grp == 0 && !self_commit) ? (tail_snap_ + (size_t) qi * TS) : nullptr;
                        if (qsa_idx_qk_proj_bf16(mixed_ + tb * N, N, (const uint16_t*) wiq->data,
                                                 (const uint16_t*) wik->data, qidx_ + tb * IQ * ID, idx_raw + tb * ID,
                                                 N, n_q, n, side_) &&
                            qsa_idx_prep_append(qidx_ + tb * IQ * ID, (const float*) wiqn->data, q_pos, n_q,
                                                idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount, n, 0,
                                                (const float*) wikn->data, EPS, ib, snap_dst, s, st.max_cells,
                                                rope_scaling(), side_)) {
                            fused_prologue = true;
                        }
                    }
#endif
                    if (!fused_prologue) {
                        idx_key(side_);
                        idx_snap(side_);
                        idx_append(side_);
                        idx_query(side_);
                    }
                    idx_select(side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        slender::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the queries' branch could not join"; return false; }
                }
                if (!sidem) idx_key(cs);
                stamp(l, 7, grp);
                bool kv_fused = false;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                if (!prof_on_ && wk->native_type == 8 && wv->native_type == 8 &&
                    !slender::kernels::native_q8_0_packed_enabled() &&
                    std::getenv("SLENDER_Q8_SM60") == nullptr &&
                    slender::kernels::dense_i8_tc_decode_enabled() &&
                    slender::kernels::dense_i8_tc_fuse_enabled() &&
                    n >= slender::kernels::dense_i8_tc_min_t() && n <= 64 && ((int) N % 256) == 0) {
                    if (!side_proj && !qbr && wq->native_type == 8) {
                        const slender::kernels::DenseQ8Seg segs[3] = {
                            {wq->native_data, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD)},
                            {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                            {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        };
                        if (slender::kernels::dense_i8_tc_q8_multi(segs, 3, xq_, (int) N, n, cs)) {
                            kv_fused = true;
                            q_proj_done = true;
                        }
                    } else {
                        const slender::kernels::DenseQ8Seg segs[2] = {
                            {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                            {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        };
                        kv_fused = slender::kernels::dense_i8_tc_q8_multi(segs, 2, xq_, (int) N, n, cs);
                    }
                }
#endif
                if (!kv_fused && !prof_on_ && wk->native_type == 8 && wv->native_type == 8 && n <= 16) {
                    if (!side_proj && !qbr && wq->native_type == 8) {
                        const slender::kernels::Q8SegDesc segs[3] = {
                            {wq->native_data, qfull_ + tb * NH * 2 * HD, (int) (NH * 2 * HD)},
                            {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                            {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        };
                        if (slender::kernels::native_mmvq_q8s_segs(segs, 3, xq_, (int) N, n, cs)) {
                            kv_fused = true;
                            q_proj_done = true;
                        }
                    } else {
                        const slender::kernels::Q8SegDesc segs[2] = {
                            {wk->native_data, kcur_ + tb * NKV * HD, (int) (NKV * HD)},
                            {wv->native_data, vcur_ + tb * NKV * HD, (int) (NKV * HD)},
                        };
                        kv_fused = slender::kernels::native_mmvq_q8s_segs(segs, 2, xq_, (int) N, n, cs);
                    }
                }
                if (!kv_fused && !prof_on_ && n == 1 && wk->native_type == wv->native_type) {
                    kv_fused = slender::kernels::native_mmvq_pair(wk->native_type, wk->native_data, wv->native_data, xq_,
                                                                 kcur_ + tb * NKV * HD, vcur_ + tb * NKV * HD,
                                                                 (int) N, (int) (NKV * HD), n, cs);
                }
                if (!kv_fused) mm(wk, kcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->attn_k && lora_h_)
                    slender::kernels::lora_add_f32(xm, *ll->attn_k, kcur_ + tb * NKV * HD, n, lora_h_, (int) N, (int) (NKV * HD), cs);
#endif
                if (!kv_fused) mm(wv, vcur_ + tb * NKV * HD, (int) N, (int) (NKV * HD));
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->attn_v && lora_h_)
                    slender::kernels::lora_add_f32(xm, *ll->attn_v, vcur_ + tb * NKV * HD, n, lora_h_, (int) N, (int) (NKV * HD), cs);
#endif
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (!sidem) idx_snap(cs);
                // L03: Zero-extra-launch VRAM write-head for streamed QSA layers (SLENDER_KV_WRITEHEAD=1 default ON, =0 A/B).
                // `resolve_fast_kernel` pre-claims upcoming new block(s) `(pos+1)/4` inline with 0 extra launches and 0 PCIe
                // reads, so `kv_append_*` sees `page >= 0` on tokens 1..inf and writes ONLY to VRAM (automatic host UVA
                // fallback on cold token 0 when `page < 0`), while `writehead_flush` mirrors cell(s) coalesced in the
                // indexer/query wait shadow.
#if !defined(SLENDER_GPU_METAL)
                const bool wh_active = !batch_rec_ && st.kv_mode == 1 && st.host.present() &&
                                       n <= slender::kernels::kKvWriteHeadMaxTok &&
                                       slender::kernels::kv_stream_writehead_enabled();
                const bool wh_vram_only = wh_active && !st.kv_q4 && !st.kv_hybrid;
                KvHostPools wh_host_val = st.host;
                wh_host_val.writehead_vram_only = wh_vram_only;
                const KvHostPools* wh_host = &wh_host_val;
#else
                const bool wh_active = false;
                const bool wh_vram_only = false;
                const KvHostPools* wh_host = &st.host;
#endif
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token (a
                // batch's rows each have their own K/V, so that case keeps the loop)
                if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_nvfp4)
                        kv_append_nvfp4_steps(st.k_nvfp4, st.v_nvfp4, st.page_table, step_b, kStepCount, n, kc_b, vc_b,
                                              s, cs, wh_host);
                    else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, wh_host);
                    else
                        for (int t = tb; t < te; ++t)
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_ + t * kStepCount,
                                           kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, wh_host);
                } else if (dec_batch && !g_no_batch_kv && batch_rec_ && n > 1 && n <= slender::kernels::kGdnMaxGroups) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    bool all_hybrid = true, all_nvfp4 = true, all_q4 = true, all_q8 = true, all_f16 = true;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        all_hybrid = all_hybrid && sx.kv_hybrid;
                        all_nvfp4 = all_nvfp4 && !sx.kv_hybrid && sx.kv_nvfp4;
                        all_q4 = all_q4 && !sx.kv_hybrid && !sx.kv_nvfp4 && sx.kv_q4;
                        all_q8 = all_q8 && !sx.kv_hybrid && !sx.kv_nvfp4 && !sx.kv_q4 && sx.kv_int8;
                        all_f16 = all_f16 && !sx.kv_hybrid && !sx.kv_nvfp4 && !sx.kv_q4 && !sx.kv_int8;
                    }
                    if (all_hybrid) {
                        slender::kernels::KvAppendQ8BatchArgs ka;
                        slender::kernels::KvAppendQ4BatchArgs va;
                        ka.n = va.n = n;
                        for (int i = 0; i < n; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            ka.k_q[i] = ka.v_q[i] = sx.k_q;
                            ka.k_scale[i] = ka.v_scale[i] = sx.k_scale;
                            ka.page_table[i] = sx.page_table;
                            if (sx.host.present()) {
                                const KvHostPools hk = kv_hybrid_k_half(sx.host);
                                ka.host_k_q[i] = hk.k_q; ka.host_v_q[i] = hk.v_q;
                                ka.host_k_scale[i] = hk.k_scale; ka.host_v_scale[i] = hk.v_scale;
                            }
                            va.k_q4[i] = va.v_q4[i] = sx.v_q4;
                            va.page_table[i] = sx.page_table;
                            if (sx.host.present()) {
                                const KvHostPools hv = kv_hybrid_v_half(sx.host);
                                va.host_k_q4[i] = hv.k_q4; va.host_v_q4[i] = hv.v_q4;
                            }
                        }
                        kv_append_q8_batch(ka, step_b, kStepCount, kc_b, kc_b, (int) (NKV * HD), s, 1, cs);
                        kv_append_q4_batch(va, step_b, kStepCount, vc_b, vc_b, s, 1, cs);
                    } else if (all_nvfp4) {
                        slender::kernels::KvAppendNvfp4BatchArgs na;
                        na.n = n;
                        for (int i = 0; i < n; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            na.k_nvfp4[i] = sx.k_nvfp4; na.v_nvfp4[i] = sx.v_nvfp4;
                            na.page_table[i] = sx.page_table;
                            na.host_k_nvfp4[i] = sx.host.k_nvfp4; na.host_v_nvfp4[i] = sx.host.v_nvfp4;
                        }
                        kv_append_nvfp4_batch(na, step_b, kStepCount, kc_b, vc_b, s, 2, cs);
                    } else if (all_q4) {
                        slender::kernels::KvAppendQ4BatchArgs qa;
                        qa.n = n;
                        for (int i = 0; i < n; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            qa.k_q4[i] = sx.k_q4; qa.v_q4[i] = sx.v_q4;
                            qa.page_table[i] = sx.page_table;
                            qa.host_k_q4[i] = sx.host.k_q4; qa.host_v_q4[i] = sx.host.v_q4;
                        }
                        kv_append_q4_batch(qa, step_b, kStepCount, kc_b, vc_b, s, 2, cs);
                    } else if (all_q8) {
                        slender::kernels::KvAppendQ8BatchArgs qa;
                        qa.n = n;
                        for (int i = 0; i < n; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            qa.k_q[i] = sx.k_q; qa.v_q[i] = sx.v_q;
                            qa.k_scale[i] = sx.k_scale; qa.v_scale[i] = sx.v_scale;
                            qa.page_table[i] = sx.page_table;
                            qa.host_k_q[i] = sx.host.k_q; qa.host_v_q[i] = sx.host.v_q;
                            qa.host_k_scale[i] = sx.host.k_scale; qa.host_v_scale[i] = sx.host.v_scale;
                        }
                        kv_append_q8_batch(qa, step_b, kStepCount, kc_b, vc_b, (int) (NKV * HD), s, 2, cs);
                    } else if (all_f16) {
                        slender::kernels::KvAppendF16BatchArgs fa;
                        fa.n = n;
                        for (int i = 0; i < n; ++i) {
                            const QsaState& sx = slot_ss(tb + i).qsa_states[qi];
                            fa.k_pool[i] = sx.k_pool; fa.v_pool[i] = sx.v_pool;
                            fa.page_table[i] = sx.page_table;
                            fa.host_k_pool[i] = sx.host.k_pool; fa.host_v_pool[i] = sx.host.v_pool;
                        }
                        kv_append_f16_batch(fa, step_b, kStepCount, kc_b, vc_b, s, cs);
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& stx = slot_ss(t).qsa_states[qi];
                            const int32_t* step_t = step_ + t * kStepCount;
                            if (stx.kv_hybrid) {
                                const KvHostPools hk = kv_hybrid_k_half(stx.host), hv = kv_hybrid_v_half(stx.host);
                                const bool mirror = stx.host.present();
                                kv_append_q8_step(stx.k_q, stx.k_q, stx.k_scale, stx.k_scale, stx.page_table, step_t,
                                                  kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                                kv_append_q4_step(stx.v_q4, stx.v_q4, stx.page_table, step_t, vcur_ + t * NKV * HD,
                                                  vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                            } else if (stx.kv_nvfp4)
                                kv_append_nvfp4_step(stx.k_nvfp4, stx.v_nvfp4, stx.page_table, step_t,
                                                     kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &stx.host);
                            else if (stx.kv_q4)
                                kv_append_q4_step(stx.k_q4, stx.v_q4, stx.page_table, step_t, kcur_ + t * NKV * HD,
                                                  vcur_ + t * NKV * HD, s, cs, &stx.host);
                            else if (stx.kv_int8)
                                kv_append_q8_step(stx.k_q, stx.v_q, stx.k_scale, stx.v_scale, stx.page_table, step_t,
                                                  kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &stx.host);
                            else
                                kv_append_step(stx.k_pool, stx.v_pool, stx.page_table, step_t, kcur_ + t * NKV * HD,
                                               vcur_ + t * NKV * HD, s, cs, &stx.host);
                        }
                    }
                } else
                for (int t = tb; t < te; ++t) {
                    const QsaState& st = slot_ss(t).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    const int32_t* step_t = step_ + t * kStepCount;
                    const KvHostPools* row_host = wh_vram_only ? wh_host : &st.host;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, kcur_ + t * NKV * HD, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, mirror ? &hv : nullptr);
                    } else if (st.kv_nvfp4)
                        kv_append_nvfp4_step(st.k_nvfp4, st.v_nvfp4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                             vcur_ + t * NKV * HD, s, cs, row_host);
                    else if (st.kv_q4)
                        kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kcur_ + t * NKV * HD,
                                          vcur_ + t * NKV * HD, s, cs, &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t,
                                          kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, row_host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kcur_ + t * NKV * HD,
                                       vcur_ + t * NKV * HD, s, cs, row_host);
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    join(1);   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
                }
                stamp(l, 10, grp);
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                if (batch_rec_ && g_qsa_slots)
                    for (int t = tb; t < te; ++t) streamed = streamed || slot_ss(t).qsa_states[qi].kv_mode == 1;
                // SLENDER_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                static const bool attn_rows = [] {
                    const char* v = std::getenv("SLENDER_BATCH_ATTN_ROWS");
                    return v != nullptr && std::atoi(v) != 0;
                }();
                bool rows_ok = batch_rec_ && attn_rows && te - tb <= slender::kernels::kAttnRowsMax;
                bool any_slot_wht = false;
                for (int t = tb; t < te; ++t) {
                    const QsaState& sx = slot_ss(t).qsa_states[qi];
                    if (sx.idx_wht) any_slot_wht = true;
                    if (sx.kv_mode == 1 || sx.idx_wht) rows_ok = false;
                }
                auto batch_mtp_select = [&](cudaStream_t ns, bool resolve_kv) {
                    // Share selection strictly within each contiguous same-slot chain [first, t), never across slots.
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        const int len = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
                        if (sx.idx_wht && sx.idx_wht_q8 != nullptr && sx.idx_wht_meta != nullptr && !sx.idx_fp16 &&
                            wht_scratch_ != nullptr &&
                            slender::kernels::qsa_wht_decode_select(
                                slender::kernels::QsaWhtPlane{sx.idx_wht_q8, sx.idx_wht_meta, sx.idx_pooled_rows},
                                sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, 1,
                                max_blocks_, cap_, s, wht_scratch_, wht_scratch_bytes_, sel_ + (size_t) first * cap_,
                                ns, -1, reinterpret_cast<slender::kernels::QsaWhtStats*>(wht_stats_dev_))) {
                            // L01 0-ULP WHT-128 progressive selection succeeded
                        } else
#endif
                        {
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, 1,
                                             max_blocks_, s, scores_ + (size_t) first * max_blocks_, ns, -1, sx.idx_fp16);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, 1, max_blocks_, cap_,
                                           s, sel_ + (size_t) first * cap_, ns);
                        }
#if !defined(SLENDER_GPU_METAL)
                        if (len >= 2)
                            qsa_share_selection_tail(sel_ + (size_t) first * cap_, step_ + first * kStepCount, len, cap_, ns);
#endif
                        if (resolve_kv)
                            qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, step_ + first * kStepCount, len, cap_, ns, len >= 2);
                    }
                };
                if (rows_ok) {
                    const int n_rows = te - tb;
                    slender::kernels::QsaScoreRows sr;
                    slender::kernels::QsaAttnPoolsRows pr;
                    sr.n = pr.n = n_rows;
                    sr.pooled_fp16 = slot_ss(tb).qsa_states[qi].idx_fp16;
                    for (int t = tb; t < te; ++t) {
                        const QsaState& sx = slot_ss(t).qsa_states[qi];
                        sr.pooled[t - tb] = sx.idx_pooled;
                        sr.dead[t - tb] = sx.idx_dead;
                        pr.p[t - tb] = qsa_attn_pools(sx);
                    }
                    if (batch_mtp_share) {
                        batch_mtp_select(cs, false);
                    } else {
                        qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows, max_blocks_, s,
                                              scores_ + (size_t) tb * max_blocks_, cs);
                        qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows, max_blocks_, cap_,
                                       s, sel_ + (size_t) tb * cap_, cs);
                    }
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                } else
                if (batch_rec_ && g_qsa_slots && !streamed && !any_slot_wht) {
                    if (batch_mtp_share) batch_mtp_select(cs, false);
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = std::min(te - t0, kQsaAttnMaxSlots);
                        const float* pooled[kQsaAttnMaxSlots];
                        const float* dead[kQsaAttnMaxSlots];
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) {
                            const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                            pooled[i] = sx.idx_pooled;
                            dead[i] = sx.idx_dead;
                            px.p[i] = qsa_attn_pools(sx);
                        }
                        if (!batch_mtp_share) {
                            // a launcher that would not run the per-row call's kernel launches nothing: per-row calls.
                            // qsa_block_scores_slots takes at most 8 rows per launch (qsa_select.cu MQ = 8), so chunk by 8
                            // while top-k and qsa_decode_attn_slots run all m <= kQsaAttnMaxSlots (16) rows in one launch.
                            for (int s0 = 0; s0 < m; s0 += 8) {
                                const int sm = std::min(m - s0, 8);
                                const bool fp16_sl = slot_ss(t0 + s0).qsa_states[qi].idx_fp16;
                                if (!qsa_block_scores_slots(pooled + s0, dead + s0, qidx_ + (t0 + s0) * IQ * ID,
                                                            step_ + (t0 + s0) * kStepCount, sm, max_blocks_, s,
                                                            scores_ + (size_t) (t0 + s0) * max_blocks_, cs, fp16_sl))
                                    for (int t = t0 + s0; t < t0 + s0 + sm; ++t)
                                        qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                         step_ + t * kStepCount, 1, max_blocks_, s,
                                                         scores_ + (size_t) t * max_blocks_, cs, -1, fp16_sl);
                            }
                            qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                        }
                        if (t0 == tb && side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else if (batch_rec_) {   // each row selects and attends over its own slot's K/V
                    static const bool qsa_resolve_overlap = [] {
                        const char* v = slender::env_get("QSA_RESOLVE_OVERLAP");
                        return v == nullptr || slender::env_truthy(v);
                    }();
                    if (side_proj && !qsa_resolve_overlap && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    if (batch_mtp_share) {
                        batch_mtp_select(cs, true);
                        if (side_proj && qsa_resolve_overlap && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            while (t < te && brow_[t] == brow_[first]) ++t;
                            const int len = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaAttnPools px = qsa_attn_pools(sx);
                            qsa_decode_attn_batch(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                                  step_ + first * kStepCount, cap_, s,
                                                  attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                                  attn_ + first * NH * HD, len, cs);
                        }
                    } else {
                        for (int t = tb; t < te; ++t) {
                            const QsaState& sx = slot_ss(t).qsa_states[qi];
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
                            if (sx.idx_wht && sx.idx_wht_q8 != nullptr && sx.idx_wht_meta != nullptr && !sx.idx_fp16 &&
                                wht_scratch_ != nullptr &&
                                slender::kernels::qsa_wht_decode_select(
                                    slender::kernels::QsaWhtPlane{sx.idx_wht_q8, sx.idx_wht_meta, sx.idx_pooled_rows},
                                    sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                    max_blocks_, cap_, s, wht_scratch_, wht_scratch_bytes_, sel_ + (size_t) t * cap_,
                                    cs, -1, reinterpret_cast<slender::kernels::QsaWhtStats*>(wht_stats_dev_))) {
                                // L01 0-ULP WHT-128 progressive selection succeeded
                            } else
#endif
                            {
                                qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + t * IQ * ID, step_ + t * kStepCount, 1,
                                                 max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs, -1, sx.idx_fp16);
                                qsa_block_topk(scores_ + (size_t) t * max_blocks_, step_ + t * kStepCount, 1, max_blocks_, cap_, s,
                                               sel_ + (size_t) t * cap_, cs);
                            }
                            qsa_kv_resolve(sx, *g_, sel_ + (size_t) t * cap_, step_ + t * kStepCount, 1, cap_, cs);
                            if (t == tb && side_proj && qsa_resolve_overlap && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                                err = "verify: the queries' branch could not join";
                                return false;
                            }
                            const QsaAttnPools px = qsa_attn_pools(sx);
                            qsa_decode_attn_batch(qcur_ + t * NH * HD, px, sel_ + (size_t) t * cap_, step_ + t * kStepCount,
                                                  cap_, s, attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                  attn_ + t * NH * HD, 1, cs);
                        }
                    }
                } else {
                // Wave 2C: overlap qsa_kv_resolve (CLOCK sweep + PCIe host-RAM KV copies) and qsa_translate_slots
                // on cs with side2_'s wq GEMV + q_norm + q_rope (side2_ writes only qfull_/qcur_, zero KV/page_table
                // dependency; kv_append already completed on cs). SLENDER_QSA_RESOLVE_OVERLAP=0 opts out.
                static const bool qsa_resolve_overlap = [] {
                    const char* v = slender::env_get("QSA_RESOLVE_OVERLAP");
                    return v == nullptr || slender::env_truthy(v);
                }();
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                bool pjoin_done = !side_proj;
                if (!pjoin_done && !qsa_resolve_overlap) {
                    if (cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    pjoin_done = true;
                }
                stamp(l, 11, grp);
                const QsaAttnPools pools = qsa_attn_pools(st);
                bool attn_fused_done = false;
                // SLENDER_QSA_SPLIT_ATTN=1: the split tensor-core attention where it applies (int8 KV, sm_80+)
                static const bool split_attn = [] { const char* v = std::getenv("SLENDER_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
                // KV streaming: skip cleanly when inactive (kv_mode != 1; L05).
                // L03 v3: fuse 1-pass warp-broadcast phys_slots translation, zero-launch write-head pre-claim, and
                // full-duplex trailing-CTA D2H cell flush directly into resolve + copy (-10 launches/tok).
                bool pretranslated = false;
                if (st.kv_mode == 1) {
#if !defined(SLENDER_GPU_METAL)
                    const bool do_trans = qsa_pretranslate_on() && !split_attn;
                    int32_t* pslots_tr = do_trans ? (phys_slots_ + (size_t) tb * cap_) : nullptr;
                    slender::kernels::kv_stream_resolve(st.map, pools, st.host, qsa_kv_format(st),
                                                       sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, s,
                                                       cs, mtp_share, pslots_tr, wh_active, wh_vram_only);
                    pretranslated = do_trans;
#else
                    qsa_kv_resolve(st, *g_, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount, n, cap_, cs, mtp_share);
#endif
                }
                stamp(l, 12, grp);
                if (qbr) join(0);   // the query, for attention
                if (split_attn && !pjoin_done) {
                    if (cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    pjoin_done = true;
                }
                if (!(split_attn && qsa_decode_attn_split(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) n * (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs)))
                {
                slender::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
                const bool resident_id_pt = (st.kv_mode == 0);
                const bool want_fused_gate_q8 = !(st.kv_rot || st.kv_hybrid);
                const bool need_attn32_lora =
#if defined(SLENDER_HAVE_LORA)
                    (ll && ll->attn_output && lora_h_);
#else
                    false;
#endif
                float* fused_f32_out = need_attn32_lora ? (attn32_ + tb * NH * HD) : nullptr;
                int32_t* pslots = nullptr;
#if !defined(SLENDER_GPU_METAL)
                if (qsa_pretranslate_on() && !resident_id_pt) {
                    pslots = phys_slots_ + (size_t) tb * cap_;
                    if (!pretranslated) {
                        qsa_translate_slots(sel_ + (size_t) tb * cap_, pools.page_table, step_ + tb * kStepCount, n, cap_, s,
                                            pslots, cs);
                    }
                }
#endif
                if (!pjoin_done) {
                    if (cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    pjoin_done = true;
                }
                if (want_fused_gate_q8 && mtp_share &&
                    qsa_decode_attn_batch_shared_gated_q8(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) attn_scratch_floats_, qfull_ + tb * NH * 2 * HD,
                                                          fused_f32_out, xq_, n, cs, pslots, resident_id_pt)) {
                    attn_fused_done = true;
                    il_ready = false;
                } else if (want_fused_gate_q8 &&
                           qsa_decode_attn_batch_gated_q8(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          qfull_ + tb * NH * 2 * HD, fused_f32_out, xq_, n, cs, pslots,
                                                          resident_id_pt)) {
                    attn_fused_done = true;
                    il_ready = false;
                } else if (!(mtp_share &&
                             qsa_decode_attn_batch_shared(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_,
                                                          step_ + tb * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                                          (uint64_t) attn_scratch_floats_, attn_ + tb * NH * HD, n, cs,
                                                          pslots))) {
                    qsa_decode_attn_batch(qcur_ + tb * NH * HD, pools, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                          cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                          attn_ + tb * NH * HD, n, cs, pslots);
                }
                }
                stamp(l, 13, grp);
                if (!attn_fused_done) {
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                    if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                  (int) (n * NH), (int) HD, cs);
                    else
                    for (int t = tb; t < te; ++t) {
                        if (native_qsa_enabled())
                            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                  (int) NH, (int) HD, cs);
                        else
                            qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                    }
                    stamp(l, 14, grp);
                    quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                } else {
                    stamp(l, 14, grp);
                }
                }
                if (batch_rec_) {
                    stamp(l, 13, grp);
                    if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                    if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                  (int) (n * NH), (int) HD, cs);
                    else
                    for (int t = tb; t < te; ++t) {
                        if (native_qsa_enabled())
                            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                  (int) NH, (int) HD, cs);
                        else
                            qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                    }
                    stamp(l, 14, grp);
                    quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                }
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
#if defined(SLENDER_HAVE_LORA)
                if (ll && ll->attn_output && lora_h_)
                    slender::kernels::lora_add_f32(attn32_ + tb * NH * HD, *ll->attn_output, bo_ + tb * N, n, lora_h_,
                                                  (int) (NH * HD), (int) N, cs);
#endif
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
        stamp(l, 16, grp);
#if !defined(SLENDER_GPU_METAL)
        // Wave 2D Mode 1: ensure lookahead_plan finished reading mixed_ before gr_read_group(1) overwrites it.
        if (la_pending && la_mode == 1 && grp == 0) cudaStreamWaitEvent(cs, ev_la_plan_done_, 0);
#endif
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (SLENDER_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); SLENDER_SH_FORK_LATE=0 forks at the top as before
        static const bool sh_fork_late_env = [] {
            const char* e = std::getenv("SLENDER_SH_FORK_LATE");
            return !e || e[0] != '0';
        }();
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        bool sh9_want = false;
        bool exl3_sh9_want = false;
        int exl3_bpw_g = 0, exl3_bpw_u = 0, exl3_bpw_d = 0;
        bool sh_inline_want = false;
        {
            const auto& lay_sh9 = slender::kernels::cpu::expert_layout();
            const bool sh9_lora =
#if defined(SLENDER_HAVE_LORA)
                (ll != nullptr && (ll->has_shexp() || ll->has_moe()));
#else
                false;
#endif
            const bool sh_base_ok = (ar_on() || p2p_ar || gpu_hit_overlap || gpu_hit_plan) && n >= 1 && n <= 8 &&
                                    N == 2048 && g.n_ff == 512 && lfuse_on(n) && g_lfuse_gate() &&
                                    !sh9_lora && lay_sh9.native && (size_t) l < lay_sh9.fmt.size();
            if (sh_base_ok) {
                const WeightRef *tsg = v.get("ffn_gate_shexp.weight"), *tsu = v.get("ffn_up_shexp.weight"),
                                *tsd = v.get("ffn_down_shexp.weight"), *tsgi = v.get("ffn_gate_inp_shexp.weight");
                auto sh9_shape = [](const WeightRef* w) { return (w->ne0 == 2048 && w->ne1 == 512) || (w->ne0 == 512 && w->ne1 == 2048); };
                const bool sh_q8_ok = tsg && tsu && tsd && tsgi && tsg->native_data && tsu->native_data && tsd->native_data &&
                                      tsg->native_type == 8 && tsu->native_type == 8 && tsd->native_type == 8 &&
                                      sh9_shape(tsg) && sh9_shape(tsu) && sh9_shape(tsd);
                if (sh_q8_ok) {
                    if (!lay_sh9.has_cold(l) &&
                        lay_sh9.fmt[(size_t) l].n_embd == 2048 && lay_sh9.fmt[(size_t) l].n_ff == 512 &&
                        lay_sh9.fmt[(size_t) l].eff_up_type() == lay_sh9.fmt[(size_t) l].gu_type &&
                        !lay_sh9.fmt[(size_t) l].had_gu && !lay_sh9.fmt[(size_t) l].had_d &&
                        slender::kernels::native_expert_sh9_enabled() &&
                        slender::kernels::native_expert_sh9_supported(lay_sh9.fmt[(size_t) l].gu_type, lay_sh9.fmt[(size_t) l].d_type, N, g.n_ff)) {
#if SLENDER_EXPERT_NIBBLE_BUILT
                        sh9_want = !slender::core::nibble::layer(l).on;
#else
                        sh9_want = true;
#endif
                    }
                    if (!sh9_want && n == 1 &&
                        slender::kernels::exl3_sh9_enabled() &&
                        slender::kernels::exl3_sh9_supported(N, g.n_ff, 0)) {
                        const int nt = lay_sh9.num_tiers(l);
                        bool all_exl3_sh9 = (nt > 0);
                        int bg_u = 0, bu_u = 0, bd_u = 0;
                        for (int ti = 0; ti < nt && all_exl3_sh9; ++ti) {
                            const auto& tf = lay_sh9.tier_format(l, ti);
                            if (!slender::kernels::is_exl3_type(tf.gu_type) ||
                                !slender::kernels::is_exl3_type(tf.eff_up_type()) ||
                                !slender::kernels::is_exl3_type(tf.d_type) ||
                                tf.n_embd != 2048 || tf.n_ff != 512) {
                                all_exl3_sh9 = false;
                                break;
                            }
                            const int bg = slender::kernels::exl3_bpw_x2(tf.gu_type);
                            const int bu = slender::kernels::exl3_bpw_x2(tf.eff_up_type());
                            const int bd = slender::kernels::exl3_bpw_x2(tf.d_type);
                            if (ti == 0) {
                                bg_u = bg; bu_u = bu; bd_u = bd;
                            } else {
                                if (bg != bg_u) bg_u = 0;
                                if (bu != bu_u) bu_u = 0;
                                if (bd != bd_u) bd_u = 0;
                            }
                        }
                        if (all_exl3_sh9) {
                            exl3_sh9_want = true;
                            exl3_bpw_g = bg_u;
                            exl3_bpw_u = bu_u;
                            exl3_bpw_d = bd_u;
                        }
                    }
                    if (!sh9_want && !exl3_sh9_want && sh_inline_on()) {
                        sh_inline_want = true;
                    }
                }
            }
        }
        sh9_[grp] = {};
#endif
        const bool sh_fork =
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            !sh9_want && !exl3_sh9_want && !sh_inline_want &&
#endif
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        sh9_[grp].forked = sh_fork;
#endif
        const bool sh_fork_late = sh_fork && sh_fork_late_env && !ar_on() && !p2p_ar;
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late) {
            note_prio_fork(cs);
            cudaEventRecord(ev_fork_, cs);
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
        }
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (SLENDER_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 SLENDER_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = lfuse_on(n) && g_lfuse_gate() ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        const float route_prior = g_route_prior();
        const bool has_route_override =
            (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) ||
            (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr);
        // Queue 11B (Item D6-a) / Pillar A09: fuse top-K router + all-resident grouped plan into 1 CTA on zero-doorbell graphs.
        const bool fuse_router_plan =
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            fuse_router_plan_on() && ar_on() && dec_batch && n >= 1 && n <= 16 &&
            w_router != nullptr && native_router_enabled() && !has_route_override &&
            hits_.d_res != nullptr && hits_.cache_base != nullptr &&
            native_router_topk_plan_supported((int) NE, (int) K);
#else
            false;
#endif
        // W5-D1 / W6-D / Pillar A09: fuse top-K router + conditional float4 posted-store doorbell publish +
        // resident_hits_plan into 1 CTA under partial-VRAM gpu_hit_overlap / gpu_hit_plan for n <= kVerifyMaxT (0-ULP exact).
        const int fuse_max_n = fuse_wide_on() ? slender::kernels::kVerifyMaxT : 8;
        const bool fuse_router_db =
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
            g_doorbell_store && fuse_router_db_on() && (gpu_hit_overlap || gpu_hit_plan) && dec_batch &&
            n >= 1 && n <= fuse_max_n && w_router != nullptr && native_router_enabled() &&
            !has_route_override && hits_.d_res != nullptr && hits_.cache_base != nullptr && hit_pl_ != nullptr &&
            slender::kernels::hip_router_topk_doorbell_hitplan_supported((int) NE, (int) K, n);
#elif !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            fuse_router_db_on() && (gpu_hit_overlap || gpu_hit_plan) && dec_batch && n >= 1 && n <= fuse_max_n &&
            w_router != nullptr && native_router_enabled() && !has_route_override &&
            hits_.d_res != nullptr && hits_.cache_base != nullptr && hit_pl_ != nullptr &&
            native_router_topk_doorbell_hitplan_supported((int) NE, (int) K, n);
#else
            false;
#endif
        hit_pl_ready_[grp] = false;
        hit_bypass_ready_[grp] = false;
#if defined(SLENDER_HAVE_LORA)
        const bool router_lora_here = (ll && ll->router && lora_h_ != nullptr);
#else
        const bool router_lora_here = false;
#endif
        const bool batched_native_router = (dec_batch && (n > 1 || router_lora_here || w_sgi != nullptr)) && w_router != nullptr &&
                                           native_router_enabled() && native_router_topk_supported((int) NE, (int) K);
        // Wave-2 Pillar S07: 1-launch 128-CTA cooperative router (GEMV + optional sh_g + exact Top-K + plan/doorbell).
        const bool router_w_is_bf16 = (w_router != nullptr && w_router->kind == WeightKind::Bf16InF32);
        const bool router_w_ok = (w_router != nullptr && (router_w_is_bf16 || w_router->kind == WeightKind::F32));
        const bool sgi_w_ok = (w_sgi == nullptr || w_sgi->kind == WeightKind::Bf16InF32);
        const bool use_router_fused =
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            router_fused_on() && dec_batch && router_w_ok && sgi_w_ok && !router_lora_here &&
            !has_route_override && native_router_enabled() &&
            slender::kernels::router_fused_supported((int) N, (int) NE, (int) K, n);
#else
            false;
#endif
        if (fuse_router_plan) {
            try {
                if (use_router_fused) {
                    slender::kernels::router_route_fused(
                        mixed_ + tb * N, w_router->data, router_w_is_bf16,
                        w_sgi != nullptr ? w_sgi->data : nullptr, w_sgi != nullptr ? (sh_g_ + tb) : nullptr,
                        logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                        (int) N, (int) NE, (int) K, n,
                        slender::kernels::RouterFusedMode::kAllResidentPlan,
                        hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                        plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                        m_plan_err_,
                        nullptr, nullptr, nullptr, 0u, nullptr, nullptr, nullptr, cs);
                    sg_ready = (w_sgi != nullptr);
                } else {
                    if (w_sgi != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready) {
                        if (n == 1)
                            bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                (int) N, (int) NE, cs);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                      NE, N, NE, n, cs);
                    }
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->router && lora_h_)
                        slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->router, logits_ + tb * NE, n, lora_h_, (int) N, (int) NE, cs);
#endif
                    native_router_topk_plan(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n,
                                            hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                            plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                            cs, m_plan_err_);
                }
            } catch (const std::exception& e) { err = "verify router+plan: " + std::string(e.what()); return false; }
        } else if (fuse_router_db) {
            try {
                const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
                int32_t* hpl = hit_pl_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                if (use_router_fused) {
                    int32_t* pl_grp = hit_fast_bypass ? (plan_ + (size_t) grp * (size_t) (plan_i32_ + 16)) : nullptr;
                    slender::kernels::router_route_fused(
                        mixed_ + tb * N, w_router->data, router_w_is_bf16,
                        w_sgi != nullptr ? w_sgi->data : nullptr, w_sgi != nullptr ? (sh_g_ + tb) : nullptr,
                        logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                        (int) N, (int) NE, (int) K, n,
                        slender::kernels::RouterFusedMode::kDoorbellHitPlan,
                        hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                        hpl, (long long) max_t_ * K,
                        nullptr,
                        m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring,
                        hit_fast_bypass ? (skip_ + grp) : nullptr,
                        hit_fast_bypass ? m_gpu_handled_ : nullptr,
                        pl_grp, cs);
                    sg_ready = (w_sgi != nullptr);
                    if (hit_fast_bypass) hit_bypass_ready_[grp] = true;
                } else {
                    if (w_sgi != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready) {
                        if (n == 1)
                            bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                (int) N, (int) NE, cs);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                      NE, N, NE, n, cs);
                    }
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->router && lora_h_)
                        slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->router, logits_ + tb * NE, n, lora_h_, (int) N, (int) NE, cs);
#endif
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
                    slender::kernels::hip_router_topk_doorbell_hitplan(
                        logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n,
                        xm, (int64_t) n * N, m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring,
                        hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                        (long long) hits_.blob, hpl, (long long) max_t_ * K, cs);
#elif !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (hit_fast_bypass) {
                        int32_t* pl_grp = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                        native_router_topk_doorbell_hitplan(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n,
                                                            xm, (int64_t) n * N, m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring,
                                                            hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                                            (long long) hits_.blob, hpl, (long long) max_t_ * K, cs,
                                                            skip_ + grp, m_gpu_handled_, pl_grp);
                        hit_bypass_ready_[grp] = true;
                    } else
                    native_router_topk_doorbell_hitplan(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n,
                                                        xm, (int64_t) n * N, m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring,
                                                        hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_,
                                                        (long long) hits_.blob, hpl, (long long) max_t_ * K, cs);
#endif
                }
                hit_pl_ready_[grp] = true;
            } catch (const std::exception& e) { err = "verify router+db+hitplan: " + std::string(e.what()); return false; }
        } else if (batched_native_router || (use_router_fused && n == 1)) {
            try {
                if (use_router_fused) {
                    slender::kernels::router_route_fused(
                        mixed_ + tb * N, w_router->data, router_w_is_bf16,
                        w_sgi != nullptr ? w_sgi->data : nullptr, w_sgi != nullptr ? (sh_g_ + tb) : nullptr,
                        logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                        (int) N, (int) NE, (int) K, n,
                        slender::kernels::RouterFusedMode::kTopkOnly,
                        nullptr, nullptr, nullptr, 0ll, nullptr, 0ll, nullptr,
                        nullptr, nullptr, nullptr, 0u, nullptr, nullptr, nullptr, cs);
                    sg_ready = (w_sgi != nullptr);
                } else {
                    if (w_sgi != nullptr)
                        sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                                 logits_ + tb * NE, NE, N, NE, n,
                                                                 (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                    if (!sg_ready) {
                        if (n == 1)
                            bf16_gemv_fp32_mmvf(mixed_ + tb * N, (const uint16_t*) w_router->data, logits_ + tb * NE,
                                                (int) N, (int) NE, cs);
                        else
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                                      NE, n, cs);
                    }
#if defined(SLENDER_HAVE_LORA)
                    if (ll && ll->router && lora_h_)
                        slender::kernels::lora_add_f32(mixed_ + tb * N, *ll->router, logits_ + tb * NE, n, lora_h_, (int) N, (int) NE, cs);
#endif
                    native_router_topk(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, (int) NE, (int) K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
#if defined(SLENDER_HIP_GFX906)
        } else if (dec_batch) {
            // gfx906: the Coder's 256-expert router (the native router is 512 x 10 only) for the whole window in one
            // multi-column BF16 projection and one top-k, bitwise the per-token calls (route_window_parity); ~3 ms
            // of a ~55 ms verify window on 2x MI50.  SLENDER_ROUTE_PER_TOKEN=1: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
#endif
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        slender::dispatch::notef("router layer: batched native router=%ld, fused=%ld (1=plan, 2=db+hitplan), shared-expert gate=%ld",
                                (long) batched_native_router, (long) (fuse_router_plan ? 1 : fuse_router_db ? 2 : 0), (long) sg_ready);
        slender::dispatch::notef("router layer: route_prior=%ld", (long) (route_prior > 0.0f));
        // SLENDER_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
        // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless SLENDER_ROUTE_PRIOR is set
        // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
        // -4.2% / +11.0%, so it only helps a card that streams most experts).
        if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        if (route_resident_cfg().margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // SLENDER_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                int32_t* const rr_tab = g_rr_random.load(std::memory_order_relaxed);   // SUB-KLD control, else residency
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                                      (rr_tab != nullptr ? rr_tab : hits_.d_res) + l * g.n_expert, n,
                                      route_resident_cfg().margin, rr_layer_lo(l, route_resident_cfg().lo), route_resident_cfg().hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs, g_rr_drop(), rr_layer_wmax(l, rr_wmax()));
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
        if (rs_on_ && G == 1 && n <= 8 && T <= 8)
            slender::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 8, cs);
        if (ar_on()) {
            if (!fuse_router_plan) {
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
            }
        } else if (p2p_ar) {
            p2p_pool->emit_dispatch(l, grp, n, (int) K, N,
                                    xm, ids_ + tb * K,
                                    hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                    hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                    plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K,
                                    m_plan_err_, /*build_gpu0_plan=*/true, cs);
        } else if (zero_doorbell) {
#if !defined(SLENDER_GPU_METAL)
            const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
            const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
            int32_t* zd_pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
            const bool zd_mixed = lay_win.mixed_experts && d_expert_tier_ != nullptr && d_tier_bytes_ != nullptr &&
                                  bytes2_off_ > 0;
            device_paged_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert,
                              d_host_ptrs_ + l * g.n_expert, (int) g.n_expert, hits_.cache_base, slot_off_d_,
                              (long long) hits_.blob, zd_pl, (long long) max_t_ * K, (int) per, skip_ + grp, ring, cs,
                              zd_mixed ? (d_expert_tier_ + (size_t) l * (size_t) g.n_expert) : nullptr,
                              zd_mixed ? (d_tier_bytes_ + (size_t) l * (size_t) slender::kernels::cpu::kMaxExpertTiers)
                                       : nullptr,
                              zd_mixed ? (uint32_t*) (zd_pl + bytes2_off_) : nullptr);
            doorbell_publish_skip(xm, ids_ + tb * K, (int64_t) n * N, (int64_t) n * K,
                                  m_x_ + tb * N, m_ids_ + tb * K, m_seq_, skip_ + grp, m_gpu_handled_, ring, cs);
#endif
            if (sh_fork_late) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
        } else {
            if (!fuse_router_db) {
                if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                    resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                  hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                  plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                                  (uint32_t) ((l - lb_) * G + grp + 1), cs);
                const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
                // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
                // whatever the device's residency table says (pipelined windows)
                if (remote_opt_ || always_publish_) {
#if defined(SLENDER_USE_HIP)
                    if (g_doorbell_store)
                        doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                               m_ids_ + tb * K, m_w_ + tb * K, m_seq_, ring, cs);
                    else
                        doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                         m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
#elif !defined(SLENDER_GPU_METAL)
                    doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                           m_ids_ + tb * K, m_w_ + tb * K, m_seq_, ring, cs);
#else
                    doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                     m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
#endif
                } else {
                    const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
#if defined(SLENDER_USE_HIP)
                    if (g_doorbell_store)
                        doorbell_publish_res_value(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                                   m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring, cs);
                    else
                        doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                             m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
#elif !defined(SLENDER_GPU_METAL)
                    doorbell_publish_res_value(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                               m_x_ + tb * N, m_ids_ + tb * K, m_seq_, ring, cs);
#else
                    doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                         m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
#endif
                }
            }
            if (p2p_partial) {
                p2p_pool->emit_dispatch(l, grp, n, (int) K, N,
                                        xm, ids_ + tb * K,
                                        hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                        hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                        nullptr, 0, nullptr, /*build_gpu0_plan=*/false, cs);
            }
            if (sh_fork_late) {
                note_prio_fork(cs);
                cudaEventRecord(ev_fork_, cs);
                cudaStreamWaitEvent(sh_cs_, ev_fork_, 0);
            }
        }
        stamp(l, 17, grp);
        bool qdedup = false;   // SLENDER_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            const auto& lay_pre = slender::kernels::cpu::expert_layout();
            const bool native_exp = lay_pre.native;
            bool layer_all_exl3 = native_exp && (size_t) l < lay_pre.fmt.size();
            if (layer_all_exl3) {
                const int nt_pre = lay_pre.num_tiers(l);
                for (int ti = 0; ti < nt_pre; ++ti) {
                    if (!slender::kernels::is_exl3_type(lay_pre.tier_format(l, ti).gu_type)) {
                        layer_all_exl3 = false;
                        break;
                    }
                }
            }
            const bool layer_had_gu = native_exp && !layer_all_exl3 && lay_pre.fmt[(size_t) l].had_gu;
            // SLENDER_VERIFY_QDEDUP=1 (without sh_fork, quantizes on cs) OR SLENDER_QFUSE/QFUSE_HC (q8_ffn):
            // gr_read_group(1) writes nat_xq_ strictly BEFORE ev_fork_ is recorded, and cs never mutates nat_xq_ while
            // sh_cs_ reads it unless layer_had_gu (Hadamard-folded gate/up rewrites nat_xq_ below), so shared_expert_multi
            // can reuse nat_xq_ even with sh_fork active when q8_ffn && !layer_had_gu.
            // EXL3 routed experts consume FP32 `xm` directly, so skip qdedup/quantize_q8_1_rows on all-EXL3 layers.
            qdedup = g_qdedup() && !sh_fork && native_exp && !layer_all_exl3;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            const bool sh_use_nat_xq = qdedup || (q8_ffn && native_exp && (!sh_fork || !layer_had_gu));
            if (!shared_expert_native_bf16_enabled()) {
                if (dec_batch) f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);   // contiguous rows
                else for (int t = tb; t < te; ++t) f32_to_bf16_bulk(mixed_ + t * N, sh_bf16_ + t * N, N, sh_stream);
            }
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            if (sh9_want && sg_ready) {
                sh9_[grp] = {true, false, false, false, 0, 0, 0, wsg->native_data, wsu->native_data, wsd->native_data, nullptr};
                sg_gated_[grp] = true;
            } else if (exl3_sh9_want && sg_ready) {
                const void* xq_in = (sh_use_nat_xq && !layer_had_gu)
                                        ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36)
                                        : nullptr;
                sh9_[grp] = {false, true, false, false, exl3_bpw_g, exl3_bpw_u, exl3_bpw_d,
                             wsg->native_data, wsu->native_data, wsd->native_data, xq_in};
                sg_gated_[grp] = true;
            } else if (sh_inline_want && sg_ready) {
                const void* xq_in = (sh_use_nat_xq && !layer_had_gu)
                                        ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36)
                                        : nullptr;
                sh9_[grp] = {false, false, true, false, 0, 0, 0, wsg->native_data, wsu->native_data, wsd->native_data, xq_in};
                sg_gated_[grp] = true;
            } else
#endif
            try {
                const bool lfuse_pair_ok = g_lfuse() && g_lfuse_pair() && dec_batch && n >= 1 && n <= 8 &&
                                           shared_expert_native_bf16_enabled();
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    sh_use_nat_xq ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_pair_ok ? 2 : 0)
#if defined(SLENDER_HAVE_LORA)
                                    , (ll && ll->has_shexp()) ? &ll->shexp : nullptr,
                                    (ll && ll->has_shexp() && lora_h_) ? (lora_h_ + lora_h_stride_) : nullptr
#endif
                );
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork) {
                note_prio_tail(sh_cs_, -1);
                cudaEventRecord(ev_join_, sh_cs_);
            }
        }
        if (slender::kernels::cpu::expert_layout().native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // SLENDER_QFUSE / SLENDER_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            // EXL3 routed experts consume FP32 `xm` directly (no q8_1 quantization needed).
            const auto& lay_q = slender::kernels::cpu::expert_layout();
            const auto& f = lay_q.fmt[(size_t) l];
            bool all_exl3_l = true;
            const int nt_q = lay_q.num_tiers(l);
            for (int ti = 0; ti < nt_q; ++ti) {
                if (!slender::kernels::is_exl3_type(lay_q.tier_format(l, ti).gu_type)) {
                    all_exl3_l = false;
                    break;
                }
            }
            if (!all_exl3_l) {
                if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                    hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                    quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
                } else if (!qdedup && !q8_ffn) {
                    quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
                }
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
    };

    // ---------------------------------------------------------------- post(l, group): experts, combine
    const WeightRef *head_hn = wt.find("output_hc_norm.weight"), *head_hd = wt.find("output_hc_down.weight"),
                    *head_hu = wt.find("output_hc_up.weight");
    const bool head_hc_ok = head_hn != nullptr && head_hd != nullptr && head_hu != nullptr &&
                            ((head_hd->hc_q8 != nullptr && head_hu->hc_q8 != nullptr) ||
                             (head_hn->kind == WeightKind::F32 && head_hd->kind == WeightKind::Bf16InF32 &&
                              head_hu->kind == WeightKind::Bf16InF32));
    const bool fuse_head_gr = fuse_head_gr_on() && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              head_hc_ok && !cvec().covers(g.n_layers - 1);
    auto post = [&](int64_t l, int grp) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const int fuse_max_n = fuse_wide_on() ? slender::kernels::kVerifyMaxT : 8;
        const uint32_t ring = (uint32_t) ((l - lb_) * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        const unsigned long long* p_ptr = (const unsigned long long*) (pl + ptr_off);
        const unsigned long long* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = slender::kernels::cpu::expert_layout();
        const float* const xm_post = mixed_ + tb * N;
#if defined(SLENDER_HAVE_LORA)
        const slender::core::LoraLayer* const ll_post = lora_ ? lora_->layer((int) l) : nullptr;
#endif
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer SLENDER_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
        auto grouped_with = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn,
                                const int32_t* gdst, const int32_t* gtok, int64_t gy, float* dst_buf, bool vram,
                                cudaStream_t gcs = nullptr) {
            cudaStream_t gs_use = gcs != nullptr ? gcs : cs;
            if (lay.native && lay.has_cold(l)) {
                (void) vram;
                const int nt = lay.num_tiers(l);
                bool all_exl3_l = (nt > 0);
                int bpw_g_u = 0, bpw_u_u = 0, bpw_d_u = 0;
                for (int ti = 0; ti < nt && all_exl3_l; ++ti) {
                    const auto& tf = lay.tier_format(l, ti);
                    if (!slender::kernels::is_exl3_type(tf.gu_type) ||
                        !slender::kernels::is_exl3_type(tf.eff_up_type()) ||
                        !slender::kernels::is_exl3_type(tf.d_type)) {
                        all_exl3_l = false;
                        break;
                    }
                    const int bg = slender::kernels::exl3_bpw_x2(tf.gu_type);
                    const int bu = slender::kernels::exl3_bpw_x2(tf.eff_up_type());
                    const int bd = slender::kernels::exl3_bpw_x2(tf.d_type);
                    if (ti == 0) {
                        bpw_g_u = bg; bpw_u_u = bu; bpw_d_u = bd;
                    } else {
                        if (bg != bpw_g_u) bpw_g_u = 0;
                        if (bu != bpw_u_u) bpw_u_u = 0;
                        if (bd != bpw_d_u) bpw_d_u = 0;
                    }
                }
                if (all_exl3_l) {
                    const auto& f0 = lay.tier_format(l, 0);
                    slender::kernels::exl3_expert_grouped_mixed(
                        f0.n_embd, f0.n_ff, 0, bpw_g_u, bpw_u_u, bpw_d_u,
                        gp, gs, gn, gdst, gtok, cap, cap,
                        xm_post, hit_scratch_, dst_buf, gs_use, gy);
#if defined(SLENDER_HAVE_LORA)
                    if (ll_post && ll_post->has_moe() && ll_post->moe.down != nullptr) {
                        slender::kernels::lora_moe_grouped_add(
                            static_cast<const float*>(hit_scratch_), /*x_by_tok=*/false, gtok, gdst,
                            gs, gn, ids_ + tb * K, (int) cap, *ll_post->moe.down, dst_buf,
                            (int) f0.n_embd, gs_use);
                    }
#endif
                    return;
                }
                if (d_expert_tier_ != nullptr && mixed_bucket_scratch_ != nullptr) {
                    NativeExpertLayout tiers[slender::kernels::cpu::kMaxExpertTiers];
                    for (int ti = 0; ti < nt; ++ti) {
                        const auto& tf = lay.tier_format(l, ti);
                        tiers[ti] = native_expert_layout(tf.gu_type, tf.eff_up_type(), tf.d_type, tf.n_embd, tf.n_ff);
                        if (tf.had_d) { tiers[ti].had_block = tf.had_block; tiers[ti].d_signs = had_sh_; }
                    }
                    native_expert_grouped_mixed(
                        tiers, nt, d_expert_tier_ + (size_t) l * (size_t) g.n_expert, ids_ + tb * K,
                        gp, gs, gn, gdst, gtok, cap, cap,
                        nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, mixed_bucket_scratch_, dst_buf, gs_use, gy,
                        xm_post
#if defined(SLENDER_HAVE_LORA)
                        , (ll_post && ll_post->has_moe()) ? &ll_post->moe : nullptr
#endif
                    );
                    return;
                }
            }
            if (lay.native) {
                // the layer's GGUF/EXL3 formats
                const auto& f = lay.fmt[(size_t) l];
#if SLENDER_EXPERT_NIBBLE_BUILT
                NativeExpertLayout L = vram && slender::core::nibble::layer(l).on
                                           ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                           : native_expert_layout(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd, f.n_ff);
#else
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.eff_up_type(), f.d_type, f.n_embd, f.n_ff);
#endif
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, gdst, gtok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, gs_use, gy,
                                      xm_post
#if defined(SLENDER_HAVE_LORA)
                                      , (ll_post && ll_post->has_moe()) ? (ids_ + tb * K) : nullptr,
                                      (ll_post && ll_post->has_moe()) ? &ll_post->moe : nullptr
#endif
                );
            } else {
                moe_grouped_s2_window(gp, gs, gn, gdst, gtok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, gs_use, n);   // (a group holds <= n entries)
            }
        };
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram, cudaStream_t gcs = nullptr) {
            grouped_with(gp, gs, gn, p_dst, p_tok, gy, dst_buf, vram, gcs);
        };
#if SLENDER_EXPERT_NIBBLE_BUILT
        const bool nibble_l = lay.native && slender::core::nibble::layer(l).on;
#else
        const bool nibble_l = false;
#endif
        const int umd_mode = unified_moe_dispatch_mode();
        const bool heavy_demand_pcie =
            (bal_ == nullptr && pcie_frac_hint_ >= 0.45) ||
            (pcie_frac_hint_ >= 0.52 && hits_.n_slots > 0 &&
             hits_.n_slots * 2 < g.n_layers * g.n_expert);
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        // S04: When sh_inline is active and sh9 is NOT active (e.g. EXL3-16.5G), run_sh_inline() (~25 us) runs on cs_
        // BEFORE ev_pcie_join_, hiding 100% of the ~14 us host doorbell m_flagA_ latency while unified_moe eliminates
        // 120 empty PCIe grouped + rebase + resident_hits_plan nodes! When sh9 IS active (UD-Q4_K_M) or under heavy
        // demand PCIe, keeping VRAM hits overlapped on h_ptr avoids exposing m_flagA_/PCIe stall while fused
        // fetch_blobs_narrow/lookahead still eliminates 40-80 rebase_ptrs / lookahead_match nodes via last-block rebase!
        const bool uni_hidden_sh = !sh9_[grp].active && !sh9_[grp].exl3_sh9 && sh9_[grp].inline_q8;
#else
        const bool uni_hidden_sh = false;
#endif
        const bool auto_uni = !heavy_demand_pcie && uni_hidden_sh;
        const bool unified_moe = (umd_mode == 1 || (umd_mode < 0 && auto_uni)) &&
                                 gpu_hit_overlap && !nibble_l &&
                                 !prof_on_ && !remote_opt_ && !device_plan_ && !ar_on();
#if !defined(SLENDER_GPU_METAL)
        const unsigned long long* p_dst2 = (adapt_fetch_ && G == 1)
                                               ? (const unsigned long long*) (pl + dst2_off_)
                                               : nullptr;
        const uint32_t* p_bytes2 = (lay.mixed_experts && bytes2_off_ > 0)
                                       ? (const uint32_t*) (pl + bytes2_off_)
                                       : nullptr;
        uint32_t* const la_fetch_bytes = (p_bytes2 != nullptr && fetch_bytes_tmp_ != nullptr) ? fetch_bytes_tmp_ : nullptr;
        auto launch_pcie_overlap = [&](const unsigned long long* dst2) {
            const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
            uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
            const int64_t bb = (int64_t) lay.blob_bytes(l);
            note_prio_fork(cs);
            cudaEventRecord(ev_pcie_fork_, cs);
            cudaStreamWaitEvent(pcie_cs_, ev_pcie_fork_, 0);
            if (la_pending) {
                cudaStreamWaitEvent(pcie_cs_, ev_la_done_[la_buf], 0);
                lookahead_match(const_cast<unsigned long long*>(p_ptr2), dst2, p_counts + 2, la_src_[la_buf], la_n_[la_buf],
                                la_stage_[la_buf], stage, bb, (int) per, la_cap_,
                                fetch_src_tmp_, fetch_dst_tmp_, fetch_n_tmp_, la_stats_ptr, pcie_cs_,
                                p_bytes2, la_fetch_bytes);
                fetch_blobs_narrow(fetch_src_tmp_, fetch_n_tmp_, stage, bb, (int) per, narrow_blocks, pcie_cs_,
                                   fetch_dst_tmp_, la_fetch_bytes);
                la_pending = false;
            } else {
                fetch_blobs_narrow(p_ptr2, p_counts + 2, stage, bb, (int) per, narrow_blocks, pcie_cs_, dst2, p_bytes2);
                rebase_ptrs(const_cast<unsigned long long*>(p_ptr2), p_counts + 2, stage, bb, pcie_cs_, dst2);
            }
            note_prio_tail(pcie_cs_, +1);
            cudaEventRecord(ev_pcie_join_, pcie_cs_);
            // Queue 9.2 / Wave 2D Mode 2 (post-attn): launch layer l+1 lookahead pre-copy on pcie_cs_ right after ev_pcie_join_,
            // overlapping the PCIe fetch with layer l's grouped(p_ptr2)+combine and layer l+1's mixer!
            if (lookahead_on && la_mode == 2 && l + 1 < le_ && grp == 0) {
                launch_lookahead(l + 1, (int) (l & 1), n, tb, /*need_fork=*/false);
            }
        };
#endif
        bool hits_in_combine = false;
        bool combine_mapped = false;
        bool combine_poll = false;
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        auto run_sh_inline = [&]() -> bool {
            if (!sh9_[grp].inline_q8) return true;
            if (!slender::kernels::shared_expert_q8_0_inline(n, xm_post, sh9_[grp].x_q8_1,
                                                            sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                            sh_xq_, shared_ + tb * N, cs)) {
                err = "verify: inline Q8_0 shared expert launch failed";
                return false;
            }
            return true;
        };
        auto run_exl3_sh9 = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn,
                                const int32_t* gdst, const int32_t* gtok, float* dst_buf) -> bool {
            if (!slender::kernels::exl3_expert_grouped_sh9(
                    N, g.n_ff, 0, sh9_[grp].bpw_g, sh9_[grp].bpw_u, sh9_[grp].bpw_d,
                    gp, gs, gn, gdst, gtok, cap, cap,
                    xm_post, sh9_[grp].x_q8_1, hit_scratch_, dst_buf,
                    sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                    sh_xq_, shared_ + tb * N, n, cs)) {
                err = "verify: fused exl3_sh9 launch declined after skipping shared_expert_multi";
                return false;
            }
            return true;
        };
#endif
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        bool cond_pcie_run_active = false;
        cudaGraphConditionalHandle h_pcie_run_grp = 0;
        auto add_cond_if = [&](cudaStream_t target_s, cudaStream_t helper_s, cudaGraphConditionalHandle h_cond,
                               auto&& emit_body) -> bool {
            cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
            cudaGraph_t pg = nullptr;
            const cudaGraphNode_t* deps = nullptr;
            size_t nd = 0;
#if CUDART_VERSION >= 13000
            const cudaError_t qe = cudaStreamGetCaptureInfo(target_s, &cst, nullptr, &pg, &deps, nullptr, &nd);
#else
            const cudaError_t qe = cudaStreamGetCaptureInfo_v2(target_s, &cst, nullptr, &pg, &deps, &nd);
#endif
            if (qe != cudaSuccess || cst != cudaStreamCaptureStatusActive || pg == nullptr) {
                err = "verify: conditional graph query failed";
                return false;
            }
            cudaGraphNodeParams cnp{};
            cnp.type = cudaGraphNodeTypeConditional;
            cnp.conditional.handle = h_cond;
            cnp.conditional.type = cudaGraphCondTypeIf;
            cnp.conditional.size = 1;
            cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
            const cudaError_t ae = cudaGraphAddNode(&cnode, pg, deps, nullptr, nd, &cnp);
#else
            const cudaError_t ae = cudaGraphAddNode(&cnode, pg, deps, nd, &cnp);
#endif
            if (ae != cudaSuccess || cnode == nullptr || cnp.conditional.phGraph_out == nullptr ||
                cnp.conditional.phGraph_out[0] == nullptr) {
                err = std::string("verify: conditional node create failed: ") + cudaGetErrorString(ae);
                return false;
            }
            cudaGraph_t body_g = cnp.conditional.phGraph_out[0];
            const cudaError_t be = cudaStreamBeginCaptureToGraph(helper_s, body_g, nullptr, nullptr, 0,
                                                                 cudaStreamCaptureModeThreadLocal);
            if (be != cudaSuccess) {
                err = std::string("verify: conditional body begin capture failed: ") + cudaGetErrorString(be);
                return false;
            }
            emit_body(helper_s);
            cudaGraph_t ended_g = nullptr;
            const cudaError_t ee = cudaStreamEndCapture(helper_s, &ended_g);
            if (ee != cudaSuccess) {
                err = std::string("verify: conditional body end capture failed: ") + cudaGetErrorString(ee);
                return false;
            }
#if CUDART_VERSION >= 13000
            const cudaError_t ue = cudaStreamUpdateCaptureDependencies(target_s, &cnode, nullptr, 1,
                                                                       cudaStreamSetCaptureDependencies);
#else
            const cudaError_t ue = cudaStreamUpdateCaptureDependencies(target_s, &cnode, 1,
                                                                       cudaStreamSetCaptureDependencies);
#endif
            if (ue != cudaSuccess) {
                err = std::string("verify: conditional update deps failed: ") + cudaGetErrorString(ue);
                return false;
            }
            return true;
        };
#endif
        if (ar_on() || p2p_ar) {
            slender::dispatch::note(p2p_ar ? "experts layer: P2P multi-GPU all-resident plan (zero doorbell, zero host bounce)"
                                          : "experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            if (sh9_[grp].active) {
                bool sh9_ran = false;
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                    sh9_ran = native_expert_grouped_sh9(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap, cap,
                                                        nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, parts_out,
                                                        sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                        xq_, shared_ + tb * N, n, cs);
                }
                if (!sh9_ran) {
                    err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                    return false;
                }
            } else if (sh9_[grp].exl3_sh9) {
                if (!run_exl3_sh9(p_ptr, p_start, p_counts, p_dst, p_tok, parts_out)) return false;
            } else {
                if (!run_sh_inline()) return false;
                grouped(p_ptr, p_start, p_counts, 0, parts_out, true);
            }
#else
            grouped(p_ptr, p_start, p_counts, 0, parts_out, true);
#endif
            if (p2p_ar) {
                p2p_pool->emit_wait_peers(grp, cs);
            }
            stamp(l, 20, grp);
        } else if (zero_doorbell) {
#if !defined(SLENDER_GPU_METAL)
            slender::dispatch::notef("experts layer: zero-doorbell device-paged plan, pcie_overlap=%ld, lookahead=%ld",
                                    (long) pcie_overlap, (long) lookahead_on);
            wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
            copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            if (pcie_overlap) {
                launch_pcie_overlap(nullptr);
                stamp(l, 19, grp);
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                cudaStreamWaitEvent(cs, ev_pcie_join_, 0);
            } else {
                stamp(l, 19, grp);
                grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                stamp(l, 20, grp);
                // P06: zero_doorbell only activates when sink_.pcie_mode == 2; m_flagA_ already guaranteed P.ptr2 / P.counts[2]
                // are published before fetch_blobs reads mapped host memory, so wait_flag_ge_or(m_flagB_) is redundant.
                const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, nullptr, p_bytes2);
                rebase_ptrs(const_cast<unsigned long long*>(p_ptr2), p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, nullptr);
            }
            stamp(l, 21, grp);
            const int64_t pcie_gy = staging_blobs_ >= 8 ? kPcieGroupRowsWide : kPcieGroupRows;
            grouped(p_ptr2, p_start2, p_counts + 2, pcie_gy, hit_out, false);
            stamp(l, 22, grp);
            wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
            copy_rows_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, skip_ + grp, ring, cs);
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && dec_batch && n >= 1 &&
                              native_moe_combine_enabled() && n <= fuse_max_n &&
                              (((uintptr_t) hit_out & 15u) == 0) &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
#endif
        } else {
            slender::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld",
                                    (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            slender::dispatch::notef("experts layer q9: gpu_hit_plan=%ld gpu_hit_overlap=%ld pcie_overlap=%ld",
                                    (long) gpu_hit_plan, (long) gpu_hit_overlap, (long) pcie_overlap);
#if !defined(SLENDER_GPU_METAL)
            if (gpu_hit_overlap) {
                // Queue 9.6 (SLENDER_GPU_HIT_OVERLAP): true 3-way concurrency per layer/group!
                //   - pcie_cs_ (gp_hi): forks immediately, waits on m_flagA_, copies pl, stages PCIe blobs
                //     (into staging or directly into evicted VRAM slots via p_dst2) + rebases pointers, records ev_pcie_join_.
                //   - cs_ (gp_mid): ZERO m_flagA_ stall — immediately plans & runs resident VRAM hits into hit_out using hit_pl_.
                //   - CPU pool: concurrently computes CPU misses.
                // Disjoint buffers: pl/stage/unrouted p_dst2 victims are touched ONLY by pcie_cs_ before ev_pcie_join_,
                // hit_pl_/routed VRAM slots/hit_out are touched ONLY by cs_ before ev_pcie_join_.
                const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const int64_t bb = (int64_t) lay.blob_bytes(l);
                unsigned long long* const u_ptr = unified_moe ? const_cast<unsigned long long*>(p_ptr) : nullptr;
                int32_t* const u_start = unified_moe ? const_cast<int32_t*>(p_start) : nullptr;
                int32_t* const u_counts = unified_moe ? const_cast<int32_t*>(p_counts) : nullptr;
                const int32_t* const u_start2 = unified_moe ? p_start2 : nullptr;
                unsigned long long* const rb_ptr = unified_moe ? nullptr : const_cast<unsigned long long*>(p_ptr2);
                uint32_t* const rb_cnt = unified_moe ? nullptr : pcie_done_cnt_;
                note_prio_fork(cs);
                cudaEventRecord(ev_pcie_fork_, cs);
                cudaStreamWaitEvent(pcie_cs_, ev_pcie_fork_, 0);
                bool cond_pcie_here = false;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
                cudaGraphConditionalHandle h_pcie_fetch = 0;
                VerifierP06State* p06_st = p06_get(this);
                if (cond_graph_on() && !prof_on_ && !batch_rec_ && p06_st != nullptr &&
                    p06_st->cond_cs != nullptr && p06_st->cond_pcie_cs != nullptr &&
                    (hit_bypass_ready_[grp] || fuse_wait_on())) {
                    cudaStreamCaptureStatus cst = cudaStreamCaptureStatusNone;
                    cudaGraph_t cap_graph_pcie = nullptr;
#if CUDART_VERSION >= 13000
                    const cudaError_t qe = cudaStreamGetCaptureInfo(pcie_cs_, &cst, nullptr, &cap_graph_pcie, nullptr, nullptr, nullptr);
#else
                    const cudaError_t qe = cudaStreamGetCaptureInfo_v2(pcie_cs_, &cst, nullptr, &cap_graph_pcie, nullptr, nullptr);
#endif
                    if (qe == cudaSuccess && cst == cudaStreamCaptureStatusActive && cap_graph_pcie != nullptr) {
                        if (unified_moe) {
                            if (cudaGraphConditionalHandleCreate(&h_pcie_fetch, cap_graph_pcie, 0, cudaGraphCondAssignDefault) == cudaSuccess) {
                                cond_pcie_here = true;
                            } else {
                                (void) cudaGetLastError();
                            }
                        } else if (cudaGraphConditionalHandleCreate(&h_pcie_fetch, cap_graph_pcie, 0, cudaGraphCondAssignDefault) == cudaSuccess &&
                                   cudaGraphConditionalHandleCreate(&h_pcie_run_grp, cap_graph_pcie, 0, cudaGraphCondAssignDefault) == cudaSuccess) {
                            cond_pcie_here = true;
                            cond_pcie_run_active = true;
                        } else {
                            (void) cudaGetLastError();
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (cond_pcie_here) {
                    unsigned long long* t_out = m_bal_ != nullptr ? m_bal_ + ((l - lb_) * 2 + grp) * 4 : nullptr;
                    const uint32_t* skip_ptr = hit_bypass_ready_[grp] ? (skip_ + grp) : nullptr;
                    wait_copy_i32_unless_cond(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_,
                                              skip_ptr, t_out, (unsigned long long) h_pcie_fetch,
                                              unified_moe ? 0ull : (unsigned long long) h_pcie_run_grp, pcie_cs_);
                    if (la_pending) cudaStreamWaitEvent(pcie_cs_, ev_la_done_[la_buf], 0);
                    if (!add_cond_if(pcie_cs_, p06_st->cond_pcie_cs, h_pcie_fetch, [&](cudaStream_t bs) {
                            if (la_pending) {
                                fetch_blobs_lookahead_unified(p_ptr2, p_dst2, p_counts + 2,
                                                              la_src_[la_buf], la_n_[la_buf], la_stage_[la_buf],
                                                              stage, bb, (int) per, la_cap_, narrow_blocks,
                                                              p_bytes2, la_stats_ptr, u_ptr, u_start, u_counts,
                                                              u_start2, d_la_cap_, bs, rb_ptr, rb_cnt);
                            } else {
                                fetch_blobs_narrow(p_ptr2, p_counts + 2, stage, bb, (int) per, narrow_blocks, bs,
                                                   p_dst2, p_bytes2, u_ptr, u_start, u_counts, u_start2,
                                                   rb_ptr, rb_cnt);
                            }
                        }))
                        return false;
                    if (la_pending) la_pending = false;
                } else
#endif
                {
                    if (hit_bypass_ready_[grp]) {
                        unsigned long long* t_out = m_bal_ != nullptr ? m_bal_ + ((l - lb_) * 2 + grp) * 4 : nullptr;
                        wait_copy_i32_unless_cond(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_,
                                                  skip_ + grp, t_out, 0ull, 0ull, pcie_cs_);
                    } else if (fuse_wait_on() && !prof_on_) {
                        unsigned long long* t_out = m_bal_ != nullptr ? m_bal_ + ((l - lb_) * 2 + grp) * 4 : nullptr;
                        wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, pcie_cs_, t_out);
                    } else {
                        if (m_bal_ != nullptr)
                            wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, pcie_cs_);
                        else
                            wait_flag_ge(m_flagA_, ring, pcie_cs_);
                        copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, pcie_cs_);
                    }
                    if (la_pending) {
                        cudaStreamWaitEvent(pcie_cs_, ev_la_done_[la_buf], 0);
                        fetch_blobs_lookahead_unified(p_ptr2, p_dst2, p_counts + 2,
                                                      la_src_[la_buf], la_n_[la_buf], la_stage_[la_buf],
                                                      stage, bb, (int) per, la_cap_, narrow_blocks,
                                                      p_bytes2, la_stats_ptr, u_ptr, u_start, u_counts,
                                                      u_start2, d_la_cap_, pcie_cs_, rb_ptr, rb_cnt);
                        la_pending = false;
                    } else {
                        fetch_blobs_narrow(p_ptr2, p_counts + 2, stage, bb, (int) per, narrow_blocks, pcie_cs_,
                                           p_dst2, p_bytes2, u_ptr, u_start, u_counts, u_start2,
                                           rb_ptr, rb_cnt);
                    }
                }
                note_prio_tail(pcie_cs_, +1);
                cudaEventRecord(ev_pcie_join_, pcie_cs_);
                if (lookahead_on && la_mode == 2 && l + 1 < le_ && grp == 0) {
                    launch_lookahead(l + 1, (int) (l & 1), n, tb, /*need_fork=*/false);
                }

                if (unified_moe) {
                    // S04: Unified Routed+PCIe MoE dispatch — overlap inline Q8_0 shared expert (when active) with
                    // pcie_cs_ plan copy/match, then join ev_pcie_join_ and compute ALL VRAM hits + PCIe-landed
                    // experts in ONE single grouped dispatch (eliminating 40-80 empty PCIe grouped nodes per window).
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (!sh9_[grp].active && !sh9_[grp].exl3_sh9 && sh9_[grp].inline_q8) {
                        if (!run_sh_inline()) return false;
                    }
#endif
                    cudaStreamWaitEvent(cs, ev_pcie_join_, 0);
                    stamp(l, 19, grp);
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (sh9_[grp].active) {
                        bool sh9_ran = false;
                        if (lay.native) {
                            const auto& f = lay.fmt[(size_t) l];
                            NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            sh9_ran = native_expert_grouped_sh9(L, p_ptr, p_start, p_counts, p_dst, p_tok, cap, cap,
                                                                nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out,
                                                                sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                                xq_, shared_ + tb * N, n, cs);
                        }
                        if (!sh9_ran) {
                            err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                            return false;
                        }
                    } else if (sh9_[grp].exl3_sh9) {
                        if (!run_exl3_sh9(p_ptr, p_start, p_counts, p_dst, p_tok, hit_out)) return false;
                    } else {
                        grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                    }
#else
                    grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
#endif
                    stamp(l, 20, grp);
                } else {
                    int32_t* hpl = hit_pl_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                    const int32_t* h_counts = hpl;
                    const int32_t* h_start = hpl + 4;
                    const int32_t* h_dst = h_start + capx + 1;
                    const int32_t* h_tok = h_dst + capx;
                    const unsigned long long* h_ptr = (const unsigned long long*) (hpl + ptr_off);
                    stamp(l, 19, grp);
                    if (!hit_pl_ready_[grp])
                        resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                           hits_.cache_base, slot_off_d_, (long long) hits_.blob, hpl, capx, cs);
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (sh9_[grp].active) {
                        bool sh9_ran = false;
                        if (lay.native) {
                            const auto& f = lay.fmt[(size_t) l];
                            NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            sh9_ran = native_expert_grouped_sh9(L, h_ptr, h_start, h_counts, h_dst, h_tok, cap, cap,
                                                                nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out,
                                                                sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                                xq_, shared_ + tb * N, n, cs);
                        }
                        if (!sh9_ran) {
                            err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                            return false;
                        }
                    } else if (sh9_[grp].exl3_sh9) {
                        if (!run_exl3_sh9(h_ptr, h_start, h_counts, h_dst, h_tok, hit_out)) return false;
                    } else {
                        if (!run_sh_inline()) return false;
                        grouped_with(h_ptr, h_start, h_counts, h_dst, h_tok, 0, hit_out, true);
                    }
#else
                    grouped_with(h_ptr, h_start, h_counts, h_dst, h_tok, 0, hit_out, true);
#endif
                    stamp(l, 20, grp);
                    cudaStreamWaitEvent(cs, ev_pcie_join_, 0);
                }
            } else
#endif
            {
#if !defined(SLENDER_GPU_METAL)
                if (gpu_hit_plan) {
                    // Queue 9.4: plan & execute resident VRAM hits on GPU immediately, BEFORE waiting on m_flagA_!
                    int32_t* hpl = hit_pl_ + (size_t) grp * (size_t) (plan_i32_ + 16);
                    const int32_t* h_counts = hpl;
                    const int32_t* h_start = hpl + 4;
                    const int32_t* h_dst = h_start + capx + 1;
                    const int32_t* h_tok = h_dst + capx;
                    const unsigned long long* h_ptr = (const unsigned long long*) (hpl + ptr_off);
                    if (!hit_pl_ready_[grp])
                        resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                           hits_.cache_base, slot_off_d_, (long long) hits_.blob, hpl, capx, cs);
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (sh9_[grp].active) {
                        bool sh9_ran = false;
                        if (lay.native) {
                            const auto& f = lay.fmt[(size_t) l];
                            NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            sh9_ran = native_expert_grouped_sh9(L, h_ptr, h_start, h_counts, h_dst, h_tok, cap, cap,
                                                                nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, hit_out,
                                                                sh9_[grp].gate, sh9_[grp].up, sh9_[grp].down,
                                                                xq_, shared_ + tb * N, n, cs);
                        }
                        if (!sh9_ran) {
                            err = "verify: 9th-route shared expert launch declined after skipping shared_expert_multi";
                            return false;
                        }
                    } else if (sh9_[grp].exl3_sh9) {
                        if (!run_exl3_sh9(h_ptr, h_start, h_counts, h_dst, h_tok, hit_out)) return false;
                    } else {
                        if (!run_sh_inline()) return false;
                        grouped_with(h_ptr, h_start, h_counts, h_dst, h_tok, 0, hit_out, true);
                    }
#else
                    grouped_with(h_ptr, h_start, h_counts, h_dst, h_tok, 0, hit_out, true);
#endif
                }
#endif
                if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                    wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                    copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
                } else {
                    if (fuse_wait_on() && !prof_on_) {   // 143-amdk: one launch for the wait and the copy (also stamps m_bal_)
                        unsigned long long* t_out = m_bal_ != nullptr ? m_bal_ + ((l - lb_) * 2 + grp) * 4 : nullptr;
                        wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs, t_out);
                    } else {
                    if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                        wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
                    else
                        wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                    copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                    }
                }
#if !defined(SLENDER_GPU_METAL)
                if (pcie_overlap) {
                    // Queue 9.1 (+ 9.2): in pcie_mode == 2, P.ptr2 / P.counts[2] are published before m_flagA_,
                    // so fork pcie_cs_ immediately after pl is copied to overlap PCIe staging with VRAM hits.
                    // m_flagB_ is never needed here (fetch_blobs_narrow reads mapped host memory directly); pcie_balance_window
                    // accepts tb == 0 and still uses the exact (tw - ta) span.
                    launch_pcie_overlap(p_dst2);
                    stamp(l, 19, grp);
                    if (!gpu_hit_plan) grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                    stamp(l, 20, grp);
                    cudaStreamWaitEvent(cs, ev_pcie_join_, 0);
                } else
#endif
                {
                    stamp(l, 19, grp);
                    if (!gpu_hit_plan) grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
                    stamp(l, 20, grp);
                    // P06 / Pillar A09: In pcie_mode != 0 without hip_sdma_stage, P.ptr2 / P.counts[2] are already
                    // published before m_flagA_ (zero DMA on v->copy_), so waiting on m_flagB_ is redundant.
                    // With pcie_mode == 0 (explicit DMA) or HIP zero-fork SDMA staging overlap (hip_sdma_stage),
                    // wait for SDMA completion via L2-cached d_flagB + m_flagB_ fast-path/abort word.
                    if (sink_.pcie_mode == 0 || hip_sdma_stage || !skip_flagb_pcie2_on()) {
#if !defined(SLENDER_GPU_METAL)
                        VerifierP06State* p06_fb = p06_get(this);
                        const uint32_t* d_fb = ((sink_.pcie_mode == 0 || hip_sdma_stage) && p06_fb != nullptr) ? p06_fb->d_flagB : nullptr;
                        if (d_fb != nullptr) {
                            unsigned long long* t_in = (!device_plan_ && m_bal_ != nullptr)
                                                           ? (m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1)
                                                           : nullptr;
                            wait_flag_ge_dual(d_fb, m_flagB_, ring, device_plan_ ? (skip_ + grp) : nullptr, t_in, nullptr, cs);
                        } else
#endif
                        if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
                        else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                            wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
                        else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
                    }
                    if (sink_.pcie_mode == 2 && staging_ != nullptr && !hip_sdma_stage) {      // stage it with a copy kernel, then point at staging
                        const int64_t per = G == 2 ? staging_blobs_ / 2 : staging_blobs_;
                        uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
#if !defined(SLENDER_GPU_METAL)
                        fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs, p_dst2, p_bytes2);
                        rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs, p_dst2);
#else
                        fetch_blobs(p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), (int) per, cs);
                        rebase_ptrs((unsigned long long*) p_ptr2, p_counts + 2, stage, (int64_t) lay.blob_bytes(l), cs);
#endif
                    }
                }
            }
            stamp(l, 21, grp);
            if (!unified_moe) {
                // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
                // pcie_frac 0), so its launch is pcie_gy (8 when staging_blobs_ >= 8, else 4) block rows striding over the groups
                const int64_t pcie_gy = staging_blobs_ >= 8 ? kPcieGroupRowsWide : kPcieGroupRows;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
                if (cond_pcie_run_active) {
                    VerifierP06State* p06_st = p06_get(this);
                    if (!add_cond_if(cs, p06_st->cond_cs, h_pcie_run_grp, [&](cudaStream_t bs) {
                            grouped(p_ptr2, p_start2, p_counts + 2, pcie_gy, hit_out, false, bs);
                        }))
                        return false;
                } else
#endif
                grouped(p_ptr2, p_start2, p_counts + 2, pcie_gy, hit_out, false);
            }
            stamp(l, 22, grp);
            if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                combine_mapped = !p2p_partial && fuse_combine_map_on() && fuse_hits_on() && !prof_on_ && !remote_opt_ && dec_batch &&
                                 n >= 1 && n <= fuse_max_n && native_moe_combine_enabled() &&
                                 native_moe_combine_hits_mapped_supported(m_ymiss_ + (size_t) tb * K * N, hit_out,
                                                                          shared_ + tb * N, bo_ + tb * N, N, K, n);
                combine_poll = combine_mapped && fuse_combine_poll_on();
                const bool fuse_rows = !combine_mapped && !hit_bypass_ready_[grp] && fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch;   // 143-amdk (also stamps m_bal_)
                if (!fuse_rows && !combine_poll) {
                    if (hit_bypass_ready_[grp]) {
                        if (m_bal_ != nullptr) gpu_stamp(m_bal_, (int) (((l - lb_) * 2 + grp) * 4 + 2), cs);
                        wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                    } else if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (combine_mapped) {
                    // W5-D1 / Wave E2 / Wave 4A: skip copy_rows_from_mapped and moe_hit_add (and wait_flag_ge when
                    // combine_poll); combine_k_vec4_hits_mapped polls m_flag_ (stamping m_bal_ or skipping on all-hit
                    // bypass) and reads hits4/m_ymiss_ directly (0-ULP exact).
                } else if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (hit_bypass_ready_[grp]) {
#if !defined(SLENDER_GPU_METAL)
                    copy_rows_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                  p_dst, p_counts + 1, skip_ + grp, ring, cs);
#endif
                } else if (fuse_rows) {   // the wait folded into the copy's blocks
                    unsigned long long* t_in = m_bal_ != nullptr ? m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2 : nullptr;
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs, t_in);
                } else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            if (p2p_partial) {
                p2p_pool->emit_wait_and_overlay(grp, tb, (int) K, N, parts_out, cs);
            }
            if (!combine_mapped) {
                // 143-amdk: the add of the GPU's hit rows is done by the combine that follows (one launch fewer)
                hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && dec_batch && n >= 1 &&
                                  native_moe_combine_enabled() && n <= fuse_max_n &&
                                  (((uintptr_t) hit_out & 15u) == 0) &&
                                  native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
                if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            }
            slender::dispatch::notef("experts layer: cpu rows via %ld (3 = combine_mapped+poll, 2 = combine_mapped, 1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld",
                                    (long) (combine_poll ? 3 : combine_mapped ? 2 : (fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch ? 1 : 0)),
                                    (long) (combine_mapped || hits_in_combine));
        }
        // Same condition as `sh_fork` above, which is per group and out of scope here: wait only when the fork
        // actually ran (a wait on an event never recorded is a no-op, but saying it outright reads better).
        if (
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
            sh9_[grp].forked &&
#endif
            sh_stream_on() && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr) {
            cudaStreamWaitEvent(cs, ev_join_, 0);
        }
#if !defined(SLENDER_USE_HIP) && !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        sh9_[grp] = {};
#endif
        slender::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated, 4 hits+mapped)",
                                (long) (combine_mapped ? 4 : sg_gated_[grp] ? 3 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
        if (combine_mapped) {
            try {
                unsigned long long* const combine_t_in =
                    (combine_poll && m_bal_ != nullptr) ? (m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2) : nullptr;
                const uint32_t* const combine_skip =
                    (combine_poll && hit_bypass_ready_[grp]) ? (skip_ + grp) : nullptr;
                native_moe_combine_multi_hits_mapped(m_ymiss_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1,
                                                     w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs,
                                                     sg_gated_[grp] ? (sh_g_ + tb) : nullptr,
                                                     combine_poll ? m_flag_ : nullptr,
                                                     combine_poll ? ring : 0u,
                                                     combine_t_in, combine_skip);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else if (hits_in_combine) {
            try {
                if (sg_gated_[grp]) {
                    native_moe_combine_multi_hits_added_gated(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1,
                                                              w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N,
                                                              N, K, n, cs);
                } else {
                    native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1,
                                                        w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else if (sg_gated_[grp]) {   // SLENDER_LFUSE: the shared expert's gate was not applied: the combine applies it
            try {
                if (ar_on() || p2p_ar) {
                    native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
                } else {
                    native_moe_combine_multi_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
                }
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        stamp(l, 24, grp);
        if (tap_on_ && !tap_block_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(SLENDER_HAVE_DFLASH2)
            slender::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs);
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
            if (!taps_ev_at_head && l == max_tap_l && grp == G - 1) record_taps_ev();
#endif
        }
        if (l == g.n_layers - 1) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    for (int grp = 0; grp < G; ++grp)
        if (!pre(lb_, grp)) return false;
    for (int64_t l = lb_; l < le_; ++l)
        for (int grp = 0; grp < G; ++grp) {
            if (!post(l, grp)) return false;
            if (l + 1 < le_ && !pre(l + 1, grp)) return false;
        }
#if !defined(SLENDER_GPU_METAL)
    // Stream-join invariant before cudaStreamEndCapture: join any pending lookahead work on pcie_cs_.
    if (la_pending) {
        cudaStreamWaitEvent(cs, ev_la_done_[la_buf], 0);
        la_pending = false;
    }
#endif
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = (p2p_hand_out_ != nullptr ? p2p_hand_out_ : hand_out_) + (size_t) hrow0 * HB;
        const bool direct_out = !batch_rec_ && hrow0 == 0 && p2p_direct_stage_input_;
        if (direct_out && (p2p_hflag_out_d_ != nullptr || hflag_out_d_ == nullptr)) {
            slender::core::layer_split_p2p::publish_direct(
                p2p_dst_R_, R_, (int64_t) T * HC * N,
                p2p_dst_bo_, bo_, (int64_t) T * N,
                p2p_dst_inj2_, inj2_, (int64_t) T * HC,
                hcount_d_, p2p_hflag_out_d_, (p2p_hflag_out_d_ != nullptr && g_test_drop > 0) ? hdrop_d_ : nullptr, cs);
            return true;
        }
        if (p2p_hand_out_ != nullptr &&
            slender::core::layer_split_p2p::direct_p2p_verified(device_, next_ != nullptr ? next_->device_ : device_)) {
            uint32_t* flg = !batch_rec_ ? (p2p_hflag_out_d_ != nullptr ? p2p_hflag_out_d_ : hflag_out_d_) : nullptr;
            slender::core::layer_split_p2p::publish_packed(
                hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC,
                hcount_d_, flg, (flg != nullptr && g_test_drop > 0) ? hdrop_d_ : nullptr, cs);
            return true;
        }
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        copy_from_mapped(hout, R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC, cs);
        return true;
    }

    // ---- the head, T columns, and the argmax of each.  Run up to min(kVerifyMaxT, kFusedGrWideT) columns in one
    // chunk (16 on CUDA/HIP) so c = 9..16 batch windows read the LM head weights ONCE instead of twice; windows past
    // kVerifyMaxT (--lookup-max-t on narrow builds) still chunk cleanly.
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    record_taps_ev();
#endif
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
      constexpr int kHeadChunkT = kVerifyMaxT < kFusedGrWideT ? kVerifyMaxT : kFusedGrWideT;
      // Queue 11B (Item D2-wire): 2-stage 0-ULP exact Q8_0 bit-plane greedy head inside captured non-batch
      // graphs and all-greedy batch graphs (sampled non-batch graphs use exec_samp_ with rec_force_full_logits_,
      // and sampled batch graphs use single-pass full-logits q80_bp_mmvq_inplace).
      const bool bp_head_shape_ok =
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
          (head_ != nullptr && head_->vhead_bitplane() != nullptr)
              ? (N >= 256 && (N & 255) == 0 && T >= 1 && T <= slender::kernels::kVheadBpMaxT)
              : (T >= 1 && T <= slender::kernels::kQ80BpMaxCols && slender::kernels::q80_bp_supported((int) N, T));
#else
          false;
#endif
      const bool use_bp_head =
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
          !rec_force_full_logits_ && !lora_has_output() && verify_bp_head_on() && head_ != nullptr && head_->loaded() && head_->bitplane_ready() &&
          (!batch_rec_ || batch_bp_rec_) && tap_file_ == nullptr && bp_head_shape_ok;
#else
          false;
#endif
      if (!batch_rec_ && !rec_force_full_logits_) bp_head_used_[T] = use_bp_head;
      for (int h0 = 0; h0 < T; h0 += kHeadChunkT) {
        const int HT = std::min(T - h0, kHeadChunkT);   // this chunk's columns: h0 .. h0 + HT
        // S25 (SLENDER_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        slender::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            slender::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = fuse_head_gr;
                if (fuse_head_gr) {
                    a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC; a.inject_out = head_inj_;
                }
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                a.n_embd = (int) g.n_embd; a.hc_lr = (int) g.hc_lr;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                a.n_embd = (int) g.n_embd; a.hc_lr = (int) g.hc_lr;
                if (qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36;
                }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrWideT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                a.n_embd = (int) g.n_embd; a.hc_lr = (int) g.hc_lr;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                if (head_->type() == 30) {
                    // All-UD Contract: 0-ULP FP32-accumulated BF16 LM head (takes FP32 head_mixed_ directly, no Q8_1 quant).
                    float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                    const float* const hm = head_mixed_ + (size_t) h0 * (size_t) N;
                    if (HT <= 8) {
                        slender::kernels::bf16_gemv_fp32_mmvf_multi(hm, N, static_cast<const uint16_t*>(head_->weights()),
                                                                   hl, n_vocab_, N, n_vocab_, HT, cs);
                    } else {
                        slender::kernels::bf16_gemv_fp32_mmvf_cols(hm, static_cast<const uint16_t*>(head_->weights()),
                                                                  hl, N, n_vocab_, HT, cs);
                    }
                } else {
                    if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs);   // (else the fused read wrote this chunk's image at xq_)
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
                    if (use_bp_head) {
                        uint32_t* const nf_ptr = (nan_guard_on() && m_nf_ != nullptr)
                            ? (m_nf_ + (size_t) h0 * (size_t) slender::kernels::kNonfiniteBlocks)
                            : nullptr;
                        const int nf_stride = nf_ptr != nullptr ? slender::kernels::kNonfiniteBlocks : 0;
                        if (!head_->run_argmax_bitplane_q8_1(xq_, HT, m_out_ + h0, nullptr, cs, err, nf_ptr, nf_stride)) return false;
                    } else if (head_->bitplane_inplace()) {
                        float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                        for (int c0 = 0; c0 < HT; c0 += slender::kernels::kQ80BpMaxCols) {
                            const int nc = std::min(HT - c0, slender::kernels::kQ80BpMaxCols);
                            const size_t xq_off = (size_t) c0 * (size_t) (N / 32) * 36;
                            slender::kernels::q80_bp_mmvq_inplace(head_->weights(), xq_ + xq_off,
                                                                 hl + (size_t) c0 * (size_t) n_vocab_,
                                                                 (int) N, (int) n_vocab_, nc, cs);
                        }
                    } else
#endif
                    {
                        float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                        if (g_mmvq_il() && slender::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                            if (HT >= 2) slender::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                            slender::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                            (int) n_vocab_, (int) HT, cs);
                        } else
                            native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
#if defined(SLENDER_HAVE_LORA)
        if (lora_ && lora_->output_weight() && lora_h_ && !use_bp_head) {
            slender::kernels::lora_add_f32(head_mixed_ + (size_t) h0 * N, *lora_->output_weight(),
                                          head_logits_ + (size_t) h0 * (size_t) n_vocab_, HT, lora_h_,
                                          (int) N, (int) n_vocab_, cs);
        }
#endif
      }   // the head's column chunks
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!use_bp_head) {
            if (argmax_rows_wanted()) {   // sm_80 to sm_89 (sm_7x opt-in): the pick over many blocks a row (bitwise the one-block kernel's)
                argmax_rows(head_logits_, T, (int) n_vocab_, arg_scratch_, m_out_, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            }
            // #879: whether each row's logits are all finite, beside the pick (read after the window's own sync)
            if (nan_guard_on()) slender::kernels::logits_nonfinite_rows(head_logits_, T, (int) n_vocab_, m_nf_, cs);
        } else {
            // W6-D: nonfinite check folded directly into q80_bp_argmax_* above (populates m_nf_ per row with
            // stride kNonfiniteBlocks), eliminating the standalone logits_nonfinite_rows launch.
        }
    }
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr) copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    return true;
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up"};
    std::string out;
    char b[96];
    for (int T = 1; T <= slender::kernels::kVerifyLongT; ++T) {
        if (prof_t_win_[T] == 0 || (size_t) T >= prof_t_sum_.size()) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[(size_t) T][k][i] <= 0) continue;
                total += prof_t_sum_[(size_t) T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[(size_t) T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    prof_t_sum_.clear();
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 9 * (size_t) L * 8);
    cudaMemcpy(h.data(), rs_dev_, h.size() * 8, cudaMemcpyDeviceToHost);
    std::string out;
    char b[160];
    for (int T = 1; T <= 8; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[8] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 8; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 8 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
    }
    cudaMemset(rs_dev_, 0, h.size() * 8);
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "slender verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

bool Verifier::want_samp_graph(int T, bool measure) const {
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool pen_active = hist_d_ != nullptr &&
                            (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                             sampling_.penalty_present != 0.0f);
    return !ar_off_ && !batch_rec_ && g_ != nullptr && le_ >= g_->n_layers &&
           head_ != nullptr && head_->loaded() && head_->bitplane_ready() && verify_bp_head_on() &&
           head_sampling_ && (sampled || pen_active || sampling_.logit_bias != nullptr || measure) &&
           T >= 1 && T <= slender::kernels::kQ80BpMaxCols && tap_file_ == nullptr &&
           slender::kernels::q80_bp_supported((int) g_->n_embd, T);
#else
    (void) T;
    (void) measure;
    return false;
#endif
}

bool Verifier::capture(int T, std::string& err, bool force_full_logits) {
    const auto cap_t0 = std::chrono::steady_clock::now();
    cudaGraphExec_t& exec_t = force_full_logits
        ? exec_samp_[sel_long_][T]
        : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
    if (exec_t != nullptr) return true;
    if (commit_pending_) {
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "slender verify: capturing the %d-token window%s (%zu MiB of VRAM free)\n", T,
                         force_full_logits ? " (sampled)" : "", free_b >> 20);
        else
            (void) cudaGetLastError();
    }
    if (expert_lookahead_mode() != 0 && sink_.pcie_mode == 2 && d_host_ptrs_ != nullptr &&
        !ar_on() && !remote_opt_ && !prof_on_ && T <= slender::kernels::kVerifyNarrowT)
        ensure_lookahead_alloc();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    struct FullLogitsGuard {
        bool& flag;
        bool prev;
        FullLogitsGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
        ~FullLogitsGuard() { flag = prev; }
    } full_logits_guard(rec_force_full_logits_, force_full_logits);
    std::string rerr;
    const bool ok = record_window(T, cs_, rerr);
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    if (P2pExpertPool* pp = verify_get_p2p_pool(this);
        pp != nullptr && pp->valid() && pp->p2p_verified() && !ar_on() && !ar_off_ && !batch_rec_ && !remote_opt_ && !prof_on_ &&
        hits_.d_res != nullptr && hits_.cache_base != nullptr) {
        const int G_cap = groups_[T] > 0 ? groups_[T] : 1;
        if ((int64_t) ((G_cap == 2 ? (T + 1) / 2 : T) * g_->n_expert_used) <= P2pExpertPool::kMaxCap) {
            const int tb_cap[2] = {0, (T + 1) / 2};
            const int te_cap[2] = {G_cap == 2 ? (T + 1) / 2 : T, T};
            float* const dst_base = pp->all_resident() ? parts_ : pp->partial_out_buf();
            if (!pp->capture_peer_graphs(T, G_cap, tb_cap, te_cap, lb_, le_, g_->n_expert, g_->n_embd, g_->n_ff,
                                         g_->n_expert_used, dst_base, err)) {
                cudaGraphDestroy(graph);
                return false;
            }
            std::fprintf(stderr, "slender verify: P2pExpertPool active (mode=%s, peers=%d, T=%d, G=%d)\n",
                         pp->all_resident() ? "all-resident-zero-doorbell" : "partial-p2p-offload",
                         pp->num_peers(), T, G_cap);
        }
    }
#if defined(SLENDER_USE_HIP)   // 143-amdk: the same listing on HIP (kernel names by hipKernelNameRefByPtr); SLENDER_VERIFY_NODES=2 also lists the first nodes in graph order
    if (std::getenv("SLENDER_VERIFY_NODES") != nullptr) {
        size_t nn = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            hipGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
            if (std::atoi(std::getenv("SLENDER_VERIFY_NODES")) >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "slender verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("SLENDER_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            cudaGraphNodeGetType(nd, &ty);
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "slender verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne);
#else
        cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne);
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "slender verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    unsigned long long iflags = 0;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (graph_prio_on() && !prof_on_) {   // SLENDER_GRAPH_PRIO: skip under SLENDER_VERIFY_PROFILE (single linear stream on WDDM)
        apply_node_priorities(graph, T);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
    }
#endif
#if defined(SLENDER_USE_HIP)
    if (env_on("SLENDER_LAUNCH_PROBE")) {   // STRIX-TDR: how many nodes (about one AQL packet each) the window graph holds
        size_t nn = 0, nk = 0;
        hipGraphGetNodes(graph, nullptr, &nn);
        std::vector<hipGraphNode_t> nodes(nn);
        hipGraphGetNodes(graph, nodes.data(), &nn);
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty;
            if (hipGraphNodeGetType(nd, &ty) == hipSuccess && ty == hipGraphNodeTypeKernel) ++nk;
        }
        std::fprintf(stderr, "slender tdr-probe: the %d-token window graph has %zu nodes, %zu of them kernels\n", T, nn, nk);
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags, force_full_logits);
    cudaGraphDestroy(graph);
    if (!made) return false;
    (force_full_logits ? graph_last_used_samp_ : (ar_off_ ? graph_last_used_nr_ : graph_last_used_))[sel_long_][T] = ++graph_use_tick_;
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    std::fprintf(stderr, "slender verify: captured the %d-token window%s (upload %s, sync %s) in %.1f ms\n", T,
                 force_full_logits ? " (sampled)" : "",
                 cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != cudaSuccess || us != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "slender verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (SLENDER_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
#if defined(SLENDER_GPU_METAL)   // no batched commit kernels on Metal: the per-layer loop (the Mac engine's gated path)
        static const bool commit_batch = false;
#else
        static const bool commit_batch = [] { const char* e = std::getenv("SLENDER_COMMIT_BATCH"); return !e || e[0] != '0'; }();
#endif
        bool gdn_batched = false;
        if (commit_batch) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    reinterpret_cast<float*>(ss.gdn_layer_state_ptr(g, gdn_index - ss.gdn_ord0)),
                    (int64_t) (ss.gdn_layer_stride_bytes(g) / 4),
                    (int64_t) (slender::core::gdn_recurrent_state_bytes(g, ss.gdn_state_dtype) / 4),
                    qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_, ss.gdn_state_is_bf16());
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                if (nq == 0) il.pooled_fp16 = st.idx_fp16;
                else if (il.pooled_fp16 != st.idx_fp16) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                il.wht_q8[nq] = st.idx_wht_q8; il.wht_meta[nq] = st.idx_wht_meta;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset SLENDER_COMMIT_BATCH=0, SLENDER_GDN_SPLIT, SLENDER_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = reinterpret_cast<float*>(ss.gdn_layer_state_ptr(g, gdn_index - ss.gdn_ord0));
                float* conv = ss.gdn_layer_conv_ptr(g, gdn_index - ss.gdn_ord0);
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT, nullptr, ss.gdn_state_is_bf16());   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                           st.idx_wht_q8, st.idx_wht_meta};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, 0);
    cudaGraphDestroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    if (ss_->qsa_alloc > 0) {
        const QsaState& q0 = ss_->qsa_states[ss_->qsa_primary()];
        if (q0.kv_mode == 3 && q0.shared_kv_pool != nullptr && q0.shared_kv_slot >= 0) {
            (void) q0.shared_kv_pool->reserve_tokens(q0.shared_kv_slot, pos0 + T, cs_);
        }
    }
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t pos_t = (int32_t) (pos0 + t);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = pos_t;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = pos_t;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = pos_t;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
#if !defined(SLENDER_GPU_METAL)
    if (VerifierP06State* p06 = p06_get(this); p06 != nullptr && p06->d_flagB != nullptr) {
        const bool need_dfb =
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
            (sink_.pcie_mode == 0 || p06->hip_sdma_active);
#else
            (sink_.pcie_mode == 0);
#endif
        if (need_dfb) {
            (void) cudaMemsetAsync(p06->d_flagB, 0, sizeof(uint32_t), cs_);
        }
    }
#endif
    if (h_gpu_handled_ != nullptr) std::memset(h_gpu_handled_, 0, (size_t) g_->n_layers * 2 * sizeof(uint32_t));
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise.
    // When device-VRAM P2P flags are active, the receiver's wait kernel self-resets p2p_hflag_in_d_ = 0 and
    // hflag_out_h_ serves only as the rare watchdog abort word (stays 0 unless release_gpu_waits fires).
    if (hflag_out_h_ != nullptr && p2p_hflag_out_d_ == nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    slender_store_fence();
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= 8) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    if (prof_ == nullptr || prof_h_.empty()) return;
    cudaMemcpyAsync(prof_h_.data(), prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    cudaStreamSynchronize(cs_);
    accumulate_profile(prof_h_.data());
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= slender::kernels::kVerifyLongT) {
        if (prof_t_sum_.empty()) prof_t_sum_.assign((size_t) slender::kernels::kVerifyLongT + 1, {});
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[(size_t) last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (SLENDER_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while (adapt_gate_->reached() < layer) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        slender_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (SLENDER_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "slender verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", SLENDER_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    if (p2p_hflag_in_d_ != nullptr) {
        const OnDevice on_device(device_);
        slender::core::layer_split_p2p::reset_device_flag_async(p2p_hflag_in_d_, cs_);
    }
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (SLENDER_SPLIT_WAIT_MS); the window was not used. "
          "SLENDER_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::launch_ple_p2p(const uint32_t* ple_rows, int n_tok, std::string& err) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (!ple_p2p_on_ || ss_ == nullptr || ss_->ple.p2p_pool == nullptr) {
        err = "verify: PLE P2P pool not active";
        return false;
    }
    const OnDevice on_device(device_);
    if (!ss_->ple.p2p_pool->gather_dequant(device_, ple_rows,
                                           (int64_t) n_tok * slender::kernels::PLE_N_HEADS,
                                           d_ple_p2p_, ple_p2p_stream_)) {
        err = "verify: PLE P2P gather_dequant failed";
        return false;
    }
    ple_p2p_pending_ = true;
    return true;
#else
    (void) ple_rows;
    (void) n_tok;
    err = "verify: PLE P2P unsupported on this backend";
    return false;
#endif
}

bool Verifier::wait_ple_p2p(std::string& err) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (!ple_p2p_pending_) return true;
    ple_p2p_pending_ = false;
    const OnDevice on_device(device_);
    const cudaError_t ce = cudaStreamSynchronize(ple_p2p_stream_);
    if (ce != cudaSuccess) {
        err = std::string("verify: PLE P2P sync failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
#else
    (void) err;
    return true;
#endif
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    prelaunched_samp_ = false;
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant the previous stage captured
    const bool use_samp = want_samp_graph(T, spec_measure_);
    cudaGraphExec_t exec_t = use_samp ? exec_samp_[sel_long_][T] : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);   // #871: the variant the previous stage refreshed
    if (T < 1 || T > max_t_ || exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const Clock::time_point t0 = Clock::now();
    stage_inputs(T, tokens, pos0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
    P2pExpertPool* const p2p_pool_pre = verify_get_p2p_pool(this);
    const int G_pre = groups_[T] > 0 ? groups_[T] : 1;
    const bool p2p_active_pre =
        p2p_pool_pre != nullptr && p2p_pool_pre->valid() && p2p_pool_pre->p2p_verified() &&
        !ar_on() && !ar_off_ && !batch_rec_ && !remote_opt_ && !prof_on_ &&
        hits_.d_res != nullptr && hits_.cache_base != nullptr &&
        (int64_t) ((G_pre == 2 ? (T + 1) / 2 : T) * g_->n_expert_used) <= P2pExpertPool::kMaxCap;
    const bool p2p_ar_pre = p2p_active_pre && p2p_pool_pre->all_resident();
    if ((ar_on() || p2p_ar_pre) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) &&
        (ar_on() || p2p_ar_pre || gpu_hit_plan_used_ || zero_doorbell_used_) &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) return false;
    if (p2p_active_pre) {
        if (!p2p_pool_pre->launch_peers(T, G_pre, p2p_ar_pre ? parts_ : p2p_pool_pre->partial_out_buf(), err)) return false;
    }
    slender::dispatch::Stats::get().graph_launch(T, (ar_on() || p2p_ar_pre) ? 0 : 1);
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) {
        if (p2p_active_pre) p2p_pool_pre->release_waits();
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    (use_samp ? graph_last_used_samp_ : (ar_off_ ? graph_last_used_nr_ : graph_last_used_))[sel_long_][T] = ++graph_use_tick_;
    (void) cudaStreamQuery(cs_);
    prelaunched_ = T;
    prelaunched_samp_ = use_samp;
    return true;
}

bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    // Always consume the one-shot taps hook on entry so it never leaks across calls on early error returns.
    std::function<void()> taps_hook = std::move(taps_hook_);
    taps_hook_ = nullptr;
    if (!qsa_kv_host_ensure(pos0 + (int64_t) T)) {
        err = "verify: lazy host KV growth failed";
        return false;
    }
    const bool measure = spec_measure_;
    // Clear this borrow and propagated stage borrows on every exit.
    struct ProposalBorrow {
        Verifier* verifier;
        bool active;
        ~ProposalBorrow() { if (active) verifier->set_spec_q(nullptr, 0); }
    } proposal_borrow{this, measure};
    if (measure && (T < 1 || T > slender::kernels::kVerifyMaxT ||
                    spec_nq_ < 0 || spec_nq_ > T || (spec_nq_ > 0 && spec_q_ == nullptr))) {
        err = "verify: proposal row count/pointer is invalid"; return false;
    }
    if (measure && (!head_sampling_ || sampling_.greedy || sampling_.temperature <= 0.0f)) {
        err = "verify: proposal requires sampled head"; return false;
    }
#if defined(SLENDER_GPU_METAL)
    (void) taps_hook;
    if (measure) { err = "verify: proposal unsupported on Metal"; return false; }
    (void) pool;
    (void) user;
    {   // a sampled, penalised or biased request: the head rows are sampled on the GPU (metal/kernels/sample.metal), Philox(seed, pos0 + t) as the CUDA head
        const bool sampled_m = !sampling_.greedy && sampling_.temperature > 0.0f;
        const bool pen_active_m = hist_d_ != nullptr &&
                                  (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                                   sampling_.penalty_present != 0.0f);
        if (head_sampling_ && (sampled_m || pen_active_m || sampling_.logit_bias != nullptr)) {
            slender::kernels::SamplerParams sp_m = sampling_;
            sp_m.counter = (uint64_t) pos0;
            slender::metal_engine::window_set_sampling(metal_, &sp_m, hist_d_, hist_len_);
        } else {
            slender::metal_engine::window_set_sampling(metal_, nullptr, nullptr, 0);
        }
    }
    return slender::metal_engine::window_run(metal_, T, tokens, pos0, head_sampling_, out, err);
#endif
    using namespace slender::kernels;
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    // a layer split's hand-off buffers hold kVerifyMaxT rows
    if (T > kVerifyMaxT && (next_ != nullptr || lb_ > 0)) { err = "verify: windows past 8 tokens need one stage"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    // the overlapped split launched this stage's window already: keep the graph variant (#871) chosen for it then,
    // or this thread would serve the window as the other variant
    const bool pre = prelaunched_ == T;
    const bool pre_samp = pre && prelaunched_samp_;
    prelaunched_ = 0;
    prelaunched_samp_ = false;
    if (!pre && pre_launch_ && !pre_launch_(cs_, err)) return false;   // (a prelaunched window's was served with the first stage's)
    if (!pre) refresh_ar();
    // SLENDER_SELECT_LONG: the select kernels this window's context pays off with (the same on every stage)
    sel_long_ = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;
    const bool use_samp = pre ? pre_samp : want_samp_graph(T, measure);
    const bool skip_commit_cap = max_t_ == 1 && !always_publish_ && one_token_self_commit();
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    {
        const bool sampled_w = !sampling_.greedy && sampling_.temperature > 0.0f;
        const bool pen_w = hist_d_ != nullptr &&
                           (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                            sampling_.penalty_present != 0.0f);
        const bool test_stall_w = g_test_stall > 0 && windows + 1 == g_test_stall;
        const bool kv_pool_w = ss.qsa_alloc > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 3;
        const bool adapt_busy_w = adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire);
        const bool logits_dump_w = std::getenv("SLENDER_LOGITS_DUMP") != nullptr;
        const bool while_eligible =
            while_t1_env_enabled() && T == 1 && ar_on() && !always_publish_ && one_token_self_commit() &&
            !pre && !staged_ && next_ == nullptr && lb_ == 0 && le_ >= g.n_layers && !remote_opt_ &&
            !prof_on_ && trace_h_ == nullptr && trace_m_ == nullptr && !taps_hook && !tap_on_ &&
            tap_file_ == nullptr && !measure && head_sampling_ && !use_samp &&
            !(sampled_w || pen_w || sampling_.logit_bias != nullptr) && !ple_p2p_on_ &&
            !kv_pool_w && !adapt_busy_w && !test_stall_w && !logits_dump_w;
        VerifierS08State* s08 = while_eligible ? s08_ensure(this) : s08_get(this);
        if (s08 != nullptr && s08->active && (!while_eligible || s08->active_sl != sel_long_)) {
            while_t1_stop_locked(s08, device_, cs_);
        }
        if (while_eligible && s08 != nullptr) {
            if (commit_pending_) {
                commit_pending_ = false;
                const cudaError_t cse = cudaEventSynchronize(commit_done_);
                if (cse != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(cse); return false; }
            }
            std::string werr;
            bool wcap_ok = s08->exec[sel_long_] != nullptr;
            if (!wcap_ok) {
                const bool use_prio_w = graph_prio_on() && !prof_on_;
                wcap_ok = s08_capture_while_t1(
                    s08, device_, cs_, sel_long_, m_out_, nan_guard_on() ? m_nf_ : nullptr, m_plan_err_, use_prio_w,
                    [&](std::string& rerr) -> bool {
                        prio_forks_.clear();
                        prio_tails_.clear();
                        struct FullLogitsGuardW {
                            bool& flag;
                            bool prev;
                            FullLogitsGuardW(bool& f) : flag(f), prev(f) { flag = false; }
                            ~FullLogitsGuardW() { flag = prev; }
                        } fg(rec_force_full_logits_);
                        return record_window(1, cs_, rerr);
                    },
                    [&](cudaGraph_t bg) { apply_node_priorities(bg, 1); },
                    werr);
                if (!wcap_ok) {
                    std::fprintf(stderr, "slender verify: WHILE_T1 capture unavailable (%s); falling back to T=1 graph\n",
                                 werr.c_str());
                }
            }
            if (wcap_ok) {
                const Clock::time_point wt0 = Clock::now();
                const QsaShapes qs = shapes_of(g);
                h_tok_[0] = tokens[0];
                qsa_step_fill(h_step_, pos0, qs);
                const int32_t pos_t = (int32_t) pos0;
                int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
                int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
                for (int64_t h = 0; h < g.n_head; ++h) h_pos_[h] = pos_t;
                for (int64_t h = 0; h < g.n_head_kv; ++h) pk[h] = pos_t;
                for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[h] = pos_t;
                *(volatile uint32_t*) h_seq_ = 0;
                *(volatile uint32_t*) h_flagA_ = 0;
                *(volatile uint32_t*) h_flagB_ = 0;
                if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
                const bool do_ple_w = ss.ple.ready() && ple_stage();
                if (do_ple_w) {
                    int32_t prev_w[2] = {ss.ple_prev[0], ss.ple_prev[1]};
                    uint32_t ple_rows_w[PLE_N_HEADS];
                    ngram_rows(&tokens[0], prev_w, 1, ss.ple.consts, ple_rows_w);
                    if (!ss.ple.table->gather_batch(ple_rows_w, 1, h_ple_, err)) {
                        while_t1_stop_locked(s08, device_, cs_);
                        return false;
                    }
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                slender_store_fence();
                *(volatile uint32_t*) h_flag_ = 1;
                last_t_ = 1;
                if (rs_on_) ++rs_win_[1];
                last_pos0_ = pos0;
                last_tokens_[0] = tokens[0];
                ms_host += ms_since(wt0);

                const uint32_t want_seq = ++s08->out_seq;
                auto launch_chunk = [&]() -> bool {
                    s08->h_go[0] = 0u;
                    s08->h_go[1] = 1u;
                    s08->go_seq = 0u;
                    s08->iter_in_chunk = 0u;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    slender_store_fence();
                    slender::dispatch::Stats::get().graph_launch(1, 0);
                    const cudaError_t le = cudaGraphLaunch(s08->exec[sel_long_], cs_);
                    if (le != cudaSuccess) {
                        err = std::string("verify: WHILE_T1 launch: ") + cudaGetErrorString(le);
                        return false;
                    }
                    (void) cudaStreamQuery(cs_);
                    s08->active = true;
                    s08->active_sl = sel_long_;
                    return true;
                };

                if (!s08->active) {
                    if (!launch_chunk()) return false;
                } else {
                    s08->h_go[1] = 1u;  // CMD_NEXT
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    slender_store_fence();
                    s08->h_go[0] = ++s08->go_seq;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    slender_store_fence();
                }

                const volatile uint32_t* p_seq = &s08->h_out->seq;
                uint32_t spins = 0u;
                while (*p_seq < want_seq) {
                    slender_cpu_pause();
                    if ((++spins & 4095u) == 0u) {
                        const cudaError_t qe = cudaStreamQuery(cs_);
                        if (qe == cudaSuccess) {
                            if (*p_seq >= want_seq) break;
                            // GPU exited cleanly (e.g. 500 ms WDDM watchdog between host calls): re-launch chunk!
                            s08->active = false;
                            s08->iter_in_chunk = 0u;
                            if (!launch_chunk()) return false;
                        } else if (qe != cudaErrorNotReady) {
                            s08->active = false;
                            s08->iter_in_chunk = 0u;
                            err = std::string("verify: WHILE_T1 stream error: ") + cudaGetErrorString(qe);
                            return false;
                        }
                    }
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);

                const int32_t tok_w = ((const volatile int32_t*) &s08->h_out->tok)[0];
                const uint32_t nf_w = ((const volatile uint32_t*) &s08->h_out->nf)[0];
                const uint32_t perr_w = ((const volatile uint32_t*) &s08->h_out->plan_err)[0];
                ++s08->iter_in_chunk;
                if (s08->iter_in_chunk >= s08->max_chunk || nf_w != 0u || perr_w != 0u) {
                    s08->active = false;
                    s08->iter_in_chunk = 0u;
                    const cudaError_t se = cudaStreamSynchronize(cs_);
                    if (se != cudaSuccess) {
                        err = std::string("verify: WHILE_T1 chunk sync: ") + cudaGetErrorString(se);
                        return false;
                    }
                }
                if (perr_w != 0u || (h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0u)) {
                    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0u;
                    err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
                    return false;
                }
                head_logits_materialized_ = !bp_head_used_[1];
                out[0] = tok_w;
                h_out_[0] = tok_w;
                if (do_ple_w && out[0] >= 0) {
                    int32_t nxt_prev_w[2] = {ss.ple_prev[1], tokens[0]};
                    uint32_t nxt_rows_w[PLE_N_HEADS];
                    ngram_rows(&out[0], nxt_prev_w, 1, ss.ple.consts, nxt_rows_w);
                    ss.ple.table->prefetch_rows(nxt_rows_w);
                }
                note_nonfinite(1, nullptr);
                if (nf_row_ >= 0 && s08->active) {
                    while_t1_stop_locked(s08, device_, cs_);
                }
                ++windows;
                return true;
            }
        }
    }
#endif
    if (!capture(T, err, use_samp) || (!skip_commit_cap && !capture_commit(err))) return false;
    const bool chain = chain_overlap();
    if (!pre && chain) {   // capture every downstream overlapped stage up front on this thread before Stage 0 launches
        for (Verifier* cur = this; cur->chain_overlap(); cur = cur->next_) {
            Verifier* nx = cur->next_;
            const OnDevice on_next(nx->device_);
            nx->refresh_ar();                     // #871: the variant its prelaunch and its run() will both use
            nx->sel_long_ = sel_long_;
            const bool nx_samp = nx->want_samp_graph(T, nx->spec_measure_);
            const bool nx_skip_commit = nx->max_t_ == 1 && !nx->always_publish_ && one_token_self_commit();
            if (!nx->capture(T, err, nx_samp) || (!nx_skip_commit && !nx->capture_commit(err))) return false;
        }
    }
    VDBG("captured; staging\n");
    const Clock::time_point t0 = Clock::now();
    if (!pre && !staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool do_ple = ss.ple.ready() && ple_stage();
    uint32_t ple_rows[kVerifyLongT * PLE_N_HEADS];
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            if (!ple_p2p_on_) ss.ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
        if (ple_p2p_on_ && !launch_ple_p2p(ple_rows, T, err)) return false;
    }
#if defined(SLENDER_VERIFY_HGL)
    std::optional<HostGraphLaunch> launch_o;   // (not set when the previous stage launched this window already)
#endif
    const bool test_stall = g_test_stall > 0 && windows + 1 == g_test_stall;   // #267 test hook (off: false)
    bool flag_raised = false;   // the PLE flag went up before the launch (early_ple_flag_mode)
    bool& graph_launched = use_samp ? launched_samp_[sel_long_][T] : (ar_off_ ? launched_nr_[sel_long_][T] : launched_[sel_long_][T]);
    P2pExpertPool* const p2p_pool_run = verify_get_p2p_pool(this);
    const int G_run = groups_[T] > 0 ? groups_[T] : 1;
    const bool p2p_active_run =
        p2p_pool_run != nullptr && p2p_pool_run->valid() && p2p_pool_run->p2p_verified() &&
        !ar_on() && !ar_off_ && !batch_rec_ && !remote_opt_ && !prof_on_ &&
        hits_.d_res != nullptr && hits_.cache_base != nullptr &&
        (int64_t) ((G_run == 2 ? (T + 1) / 2 : T) * g.n_expert_used) <= P2pExpertPool::kMaxCap;
    const bool p2p_ar_run = p2p_active_run && p2p_pool_run->all_resident();
    if (!pre && (ar_on() || p2p_ar_run) && !test_stall && (early_ple_flag_mode() == 1 || (early_ple_flag_mode() == 2 && !graph_launched))) {
        if (do_ple) {
            if (ple_p2p_on_) {
                if (!wait_ple_p2p(err)) return false;
            } else if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            slender_store_fence();
        }
        *(volatile uint32_t*) h_flag_ = 1;
        flag_raised = true;
    }
    static const bool probe_on = env_on("SLENDER_LAUNCH_PROBE");
    static std::atomic<int> probe_count{0};
    const int probe_idx = probe_on && !pre ? probe_count.fetch_add(1) : -1;
    const bool probe_this = probe_idx >= 0 && probe_idx < 12;
    Clock::time_point probe_t0 = Clock::now();
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool pen_active = hist_d_ != nullptr &&
                            (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                             sampling_.penalty_present != 0.0f);
    bool early_sampled = false;
    (use_samp ? graph_last_used_samp_ : (ar_off_ ? graph_last_used_nr_ : graph_last_used_))[sel_long_][T] = ++graph_use_tick_;
    if (!pre) {
        if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
        std::atomic_thread_fence(std::memory_order_seq_cst);
        trace_ev("WINDOW", -1, -1, pos0 * 16 + T);
        ms_host += ms_since(t0);
        VDBG("staged; launching\n");
        if (h_bal_ != nullptr) std::memset(h_bal_, 0, (size_t) bal_p_.size() * 4 * 8);   // this window's stamps only
        if ((ar_on() || p2p_ar_run) && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
        // 0.1.43: with the all-resident graph the host serves no layer, so nothing can hold a layer back: every copy first
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) &&
            (ar_on() || p2p_ar_run || gpu_hit_plan_used_ || zero_doorbell_used_) &&
            !adapt_gate_wait((int32_t) g.n_layers, err)) return false;
        if (p2p_active_run) {
            if (!p2p_pool_run->launch_peers(T, G_run, p2p_ar_run ? parts_ : p2p_pool_run->partial_out_buf(), err)) return false;
        }
#if defined(SLENDER_VERIFY_HGL)
        // A blocking WDDM/instrumented launch cannot also serve the graph's CPU doorbells (default ON on Windows
        // RDNA2/3/3.5/4 via SLENDER_VERIFY_ASYNC_LAUNCH=1; uses persistent HostGraphLauncher worker thread so
        // hipSetDevice runs once and early_sample queues right after hipGraphLaunch on the same worker thread).
        static const bool threaded_launch_env = [] {
            const char* value = std::getenv("SLENDER_VERIFY_ASYNC_LAUNCH");
            return value != nullptr && value[0] == '1';
        }();
        const bool threaded_launch = threaded_launch_env && !taps_hook;
        slender::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        // SLENDER_LAUNCH_PROBE=1 (diagnostic, the first 12 windows): how long the launch call takes, whether the GPU has rung a layer
        // before the call returns, and what a call that has not returned looks like after 50 ms ... 10 s (STRIX-TDR).
        std::atomic<bool> probe_done{false};
        std::thread probe_th;
        if (probe_this) {
            probe_t0 = Clock::now();
            size_t fm = 0, tm = 0;
            (void) cudaMemGetInfo(&fm, &tm);
            std::fprintf(stderr, "slender tdr-probe: window %d T=%d pos=%lld: t=%.0f ms since start, %.0f MiB free, launching%s\n", probe_idx, T,
                         (long long) pos0, ms_since(probe_proc_t0()), (double) fm / 1048576.0, threaded_launch ? " (helper thread)" : "");
            probe_th = std::thread([this, &probe_done, probe_t0, probe_idx, T] {
                static const double marks[] = {50, 250, 500, 1000, 2000, 3000, 5000, 10000, 30000};
                size_t mi = 0;
                while (!probe_done.load(std::memory_order_acquire) && mi < sizeof marks / sizeof marks[0]) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    if (ms_since(probe_t0) < marks[mi]) continue;
                    std::fprintf(stderr,
                                 "slender tdr-probe: window %d T=%d: the launch call has not returned after %.0f ms; GPU rang %u, flags served %u A %u B %u\n",
                                 probe_idx, T, marks[mi], h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u,
                                 h_flagA_ ? *(volatile uint32_t*) h_flagA_ : 0u, h_flagB_ ? *(volatile uint32_t*) h_flagB_ : 0u);
                    ++mi;
                }
            });
        }
#if defined(SLENDER_USE_HIP)
        const bool hip_async_early_sample =
            threaded_launch && le_ >= g.n_layers && head_sampling_ && !measure &&
            (sampled || pen_active || sampling_.logit_bias != nullptr) &&
            !(sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) &&
            (!sampled || sampler_warmed_) && (use_samp || !bp_head_used_[T]);
        std::function<void()> after_launch;
        if (hip_async_early_sample) {
            SamplerParams sp = sampling_;
            sp.counter = (uint64_t) pos0;
            after_launch = [this, T, sp]() {
                sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
                (void) cudaStreamQuery(cs_);
            };
        } else if (threaded_launch) {
            after_launch = [this]() { (void) cudaStreamQuery(cs_); };
        }
#else
        const bool hip_async_early_sample = false;
        std::function<void()> after_launch;
#endif
        HostGraphLauncher& launcher = p06_ensure(this)->graph_launcher;
        launch_o.emplace(launcher,
                         use_samp ? exec_samp_[sel_long_][T] : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]),
                         cs_, device_, threaded_launch,
                         [this] { (void) release_gpu_waits(5000); },
                         std::move(after_launch));
        const cudaError_t le = launch_o->status();
        if (probe_this) {
            probe_done.store(true, std::memory_order_release);
            probe_th.join();
            std::fprintf(stderr, "slender tdr-probe: window %d T=%d: launch call %s in %.2f ms; the GPU had rung %u layer(s) and the host served %u at the return\n",
                         probe_idx, T, threaded_launch ? "handed to the helper" : "returned", ms_since(probe_t0),
                         h_seq_ ? *(volatile uint32_t*) h_seq_ : 0u, h_flag_ ? *(volatile uint32_t*) h_flag_ : 0u);
        }
#else
        const bool hip_async_early_sample = false;
        slender::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
        const cudaError_t le = cudaGraphLaunch(use_samp ? exec_samp_[sel_long_][T] : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]), cs_);
#endif
        trace_ev("LAUNCHED", -1, -1, (int64_t) le);
        graph_launched = true;
        if (le != cudaSuccess) {
            if (p2p_active_run) p2p_pool_run->release_waits();
            err = std::string("verify: launch: ") + cudaGetErrorString(le);
            return false;
        }
        // W6-D / Pillar A09: Queue GPU head sampling (and lazy bit-plane full-logits materialization if needed) onto cs_
        // immediately after cudaGraphLaunch and before cudaStreamQuery(cs_) to eliminate the 2nd full WDDM
        // cudaStreamSynchronize(cs_) per round. Under HIP persistent HostGraphLauncher, sampling is queued on the
        // worker thread via after_launch immediately after hipGraphLaunch returns.
#if defined(SLENDER_VERIFY_HGL)
        const bool can_queue_head = !threaded_launch;
#else
        const bool can_queue_head = true;
#endif
        if (hip_async_early_sample) {
            head_logits_materialized_ = true;
            spec_q_ = nullptr;
            spec_nq_ = 0;
            early_sampled = true;
        }
        const bool early_sample_ok =
            !early_sampled && can_queue_head && le_ >= g.n_layers && head_sampling_ && !measure &&
            (sampled || pen_active || sampling_.logit_bias != nullptr) &&
            !(sampled && spec_q_ != nullptr && spec_nq_ > 0 && T > 1 && T <= kVerifyMaxT) &&
            (!sampled || sampler_warmed_);
        if (early_sample_ok) {
            head_logits_materialized_ = use_samp || !bp_head_used_[T];
            if (!head_logits_materialized_ && !materialize_head_logits(T, false, err)) {
                (void) release_gpu_waits(5000);
                return false;
            }
            SamplerParams sp = sampling_;
            sp.counter = (uint64_t) pos0;
            sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
            spec_q_ = nullptr;
            spec_nq_ = 0;
            early_sampled = true;
        }
#if defined(SLENDER_VERIFY_HGL)
        (void) launch_o->query();
#else
        (void) cudaStreamQuery(cs_);
#endif
        if (taps_hook && can_queue_head) {
            taps_hook();
            taps_hook = nullptr;
        }
        VDBG("launched\n");
    }
    // The overlapped split: the next stage's window is staged and launched on a helper thread while this thread
    // serves this stage's layers; its graph waits on the GPU for this stage's hand-off flag.  The guard joins the
    // helper on every return, and on an early return (an error after the launch) releases the next stage's GPU
    // waits so no spin kernel outlives the window (#267).
    struct NextLaunch {
        Verifier* next = nullptr;
        std::vector<Verifier*> chain_prelaunched;
        std::thread th;
        bool ok = true;
        bool handed = false;
        std::string err;
        bool join(std::string& e) {
            if (th.joinable()) th.join();
            if (!ok) e = err;
            return ok;
        }
        ~NextLaunch() {
            if (th.joinable()) th.join();
            if (!handed) {
                for (Verifier* v : chain_prelaunched) (void) v->release_gpu_waits(5000);
                if (next != nullptr && chain_prelaunched.empty()) (void) next->release_gpu_waits(5000);
            }
        }
    } nl;
    const bool direct_chain_launch = chain && ar_on() && !test_stall;
    if (chain && !direct_chain_launch && next_->prelaunched_ != T) {
        nl.next = next_;
        nl.th = std::thread([&nl, T, tokens, pos0] { nl.ok = nl.next->prelaunch(T, tokens, pos0, nl.err); });
    }
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    const int64_t steps = (le_ - lb_) * G;
    if ((ar_on() || p2p_ar_run) && !test_stall) {
        if (flag_raised) {
            // up before the launch (early_ple_flag_mode)
        } else if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (ple_p2p_on_) {
                if (!wait_ple_p2p(err)) { (void) release_gpu_waits(5000); return false; }
            } else if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            slender_store_fence();
            *flag = 1;
            ms_host += ms_since(tp);
        } else {
            *flag = 1;
        }
        // 100%-VRAM overlapped layer-split (MG17): prelaunch all downstream stages directly on this thread
        // (~5 us/stage, zero std::thread spawn/join overhead) while Stage 0's GPU runs its layers.
        if (direct_chain_launch && next_->prelaunched_ != T) {
            for (Verifier* cur = this; cur->chain_overlap(); cur = cur->next_) {
                Verifier* nx = cur->next_;
                if (nx->prelaunched_ == T) continue;
                if (!nx->prelaunch(T, tokens, pos0, err)) {
                    (void) release_gpu_waits(5000);
                    return false;
                }
                nl.chain_prelaunched.push_back(nx);
            }
        }
    } else {
        bool ple_done = false;
        bool ple_async_pending = false;
        VerifierP06State* p06_ple = nullptr;
        struct AsyncPleGuard {
            VerifierP06State* st = nullptr;
            bool* pending = nullptr;
            ~AsyncPleGuard() {
                if (st != nullptr && pending != nullptr && *pending) {
                    std::string dummy;
                    (void) st->ple_worker.wait(dummy);
                    *pending = false;
                }
            }
        } ple_guard;
        // P06: Move host PLE gather off the critical path before Layer-0 doorbell (*seq == 1):
        //   - default (mode 0): defer gather_batch until k == 0 finish_ple() (after Layer 0 doorbell & pool publish
        //     h_flagA_, zero pre-doorbell stall and zero mutex/thread wakeup overhead for RAM-resident PLE).
        //   - mode 1 (SLENDER_ASYNC_PLE=1): overlap slow NVMe/direct PLE gather on background worker thread.
        //   - mode 2 (SLENDER_ASYNC_PLE=2): legacy synchronous gather_batch before Layer-0 doorbell.
        if (do_ple && !ple_p2p_on_ && lb_ == 0) {
            const int pm = ple_gather_mode();
            if (pm == 1) {
                p06_ple = p06_ensure(this);
                ple_guard.st = p06_ple;
                ple_guard.pending = &ple_async_pending;
                ple_async_pending = true;
                auto* ple_tbl = &(*ss.ple.table);
                float* ple_dst = h_ple_;
                const uint32_t* ple_src = ple_rows;
                p06_ple->ple_worker.submit([ple_tbl, ple_src, T, ple_dst](std::string& e) -> bool {
                    return ple_tbl->gather_batch(ple_src, (size_t) T, ple_dst, e);
                });
            } else if (pm == 2) {
                const Clock::time_point tp = Clock::now();
                if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                    (void) release_gpu_waits(5000);
                    return false;
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                slender_store_fence();
                ms_host += ms_since(tp);
                ple_done = true;
            }
        }
        auto finish_ple = [&]() -> bool {
            if (!do_ple || ple_done) return true;
            const Clock::time_point tp = Clock::now();
            if (ple_async_pending) {
                ple_async_pending = false;
                if (!p06_ple->ple_worker.wait(err)) {
                    (void) release_gpu_waits(5000);
                    return false;
                }
            } else if (ple_p2p_on_) {
                if (!wait_ple_p2p(err)) { (void) release_gpu_waits(5000); return false; }
            } else if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                (void) release_gpu_waits(5000);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            slender_store_fence();
            ms_host += ms_since(tp);
            ple_done = true;
            return true;
        };
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k / G;
        const int grp = (int) (k % G);
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify window: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            slender_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
#if defined(SLENDER_VERIFY_HGL)
                const cudaError_t q = launch_o ? launch_o->query() : cudaStreamQuery(cs_);
#else
                const cudaError_t q = cudaStreamQuery(cs_);
#endif
                if (q != cudaErrorNotReady && *seq < want) {
                    trace_ev("NEVER-RANG", k, l, (int64_t) q);
                    trace_dump(stderr);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                // #267: the caller ends the engine; no spin kernel may outlive it
#if defined(SLENDER_VERIFY_HGL)
                trace_ev("TIMEOUT", k, l, (int64_t) (launch_o ? launch_o->query() : cudaStreamQuery(cs_)));
#else
                trace_ev("TIMEOUT", k, l, (int64_t) cudaStreamQuery(cs_));
#endif
                if (g_trace) {
                    diag(stderr);   // the words and the breadcrumbs before the release ...
                    const bool drained = release_gpu_waits(5000);
                    trace_dump(stderr);   // ... and after it: did the GPU move once its waits were raised?
                    err = "verify: timed out at layer " + std::to_string(l) + released_note(drained);
                    return false;
                }
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        slender_load_fence();   // the layer rang: the GPU's activations are read after it (a no-op on x86)
        const Clock::time_point b = Clock::now();
        if (h_gpu_handled_ != nullptr && ((const volatile uint32_t*) h_gpu_handled_)[k] != 0u) {
            // Queue 9.5 (SLENDER_ZERO_DOORBELL) / Wave 4A (all-hit bypass): GPU handled this layer; skip CPU pool.
            if (h_bal_ != nullptr) bal_ok_[(size_t) ((k / G) * 2 + grp)] = 0;
            if (k == 0 && do_ple && !ple_done && !finish_ple()) return false;
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
            if (!(test_stall && k + 1 == steps) && *flag < want) *flag = want;
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        if (probe_this && k == 0)
            std::fprintf(stderr, "slender tdr-probe: window %d T=%d: the first doorbell (layer %lld) seen %.2f ms after the launch began\n", probe_idx, T,
                         (long long) l, ms_since(probe_t0));
        if (g_trace) trace_ev("RANG", k, l, (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
        VDBG("layer %lld rang\n", (long long) l);
        if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && l >= 0 &&
            (size_t) l < adapt_gate_->has.size() && adapt_gate_->has[(size_t) l] != 0 &&
            !adapt_gate_wait((int32_t) l, err)) return false;
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window: the CPU experts of layer", l);
        static const bool dec_batch_early = [] {
            const char* v = std::getenv("SLENDER_DEC_BATCH");
            return v == nullptr || std::atoi(v) != 0;
        }();
        early_flag_ok_ = dec_batch_early && !device_plan_ && !remote_opt_ &&
                         !(k == 0 && do_ple && !ple_done) && !(test_stall && k + 1 == steps);
        if (remote_opt_) remote_opt_->begin(h_w_ + (size_t) tb * ss.k, tb, n);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        early_flag_ok_ = false;
        if (remote_opt_) remote_opt_->end();
        VDBG("layer %lld served\n", (long long) l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", k, l,
                              (int64_t) ms_since(b));   // aux: ms the CPU experts took
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        if (h_bal_ != nullptr) {   // set_pcie_balance: the step's plan, its CPU and its PCIe experts
            const size_t bi = (size_t) ((k / G) * 2 + grp);
            bal_ok_[bi] = *(volatile uint32_t*) h_flagA_ == want;
            bal_nc_[bi] = bal_ok_[bi] ? sink_.cpu_jobs : 0;
            bal_np_[bi] = bal_ok_[bi] ? sink_.counts[2] : 0;
            sink_.cpu_jobs = 0;
        }
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Measure CPU pool latency BEFORE fallback PLE completion on layer 0 so PLE I/O never contaminates PcieModel!
        const double pool_ms_layer = ms_since(b);
        // Complete async/P2P/fallback PLE gather before raising *flag = 1 for Layer 1.
        if (k == 0 && do_ple && !ple_done && !finish_ple()) return false;
        if (!(test_stall && k + 1 == steps) && *flag < want) *flag = want;
        if (h_bal_ != nullptr) bal_p_[(size_t) ((k / G) * 2 + grp)] = pool_ms_layer;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += pool_ms_layer;
    }
    }
    // (#646 staged the next stage's inputs here; 0.1.39b keeps the layer split's order: each stage stages its own)
    if (chain) {
        // The overlapped split: no host sync between the stages.  The next stage's GPU starts on this stage's flag;
        // this thread goes straight to serving the next stage's layers, and syncs this stage once the chain is done.
        if (!nl.join(err)) return false;
        nl.handed = true;
        ++windows;
        const bool ok = next_->run(T, tokens, pos0, pool, next_user_, out, err);
        const OnDevice back(device_);
#if defined(SLENDER_VERIFY_HGL)
        const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
#endif
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (!ok) return false;
#if defined(SLENDER_VERIFY_HGL)
        if (launch_result != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(launch_result); return false; }
#endif
        if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
        if (handoff_failed(err)) return false;   // a middle stage of three or more: its own hand-in
        if ((ar_on() || p2p_ar_run) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871, as below
            *(volatile uint32_t*) h_plan_err_ = 0;
            err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
            return false;
        }
        commit_pending_ = false;
        if (prof_on_ && G == 1) collect_profile();
        return true;
    }
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // #267: a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall
    // watchdog then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no
    // spin kernel outlives the process - the case that left Windows GPUs "lost" until a power cycle.  The wait
    // itself stays a blocking sync: a cudaStreamQuery poll here cost IQ3_S ~3% decode (a core calling the driver
    // beside the expert workers).
#if defined(SLENDER_VERIFY_HGL)
    const cudaError_t launch_result = launch_o ? launch_o->finish() : cudaSuccess;
    if (launch_result != cudaSuccess) {
        err = std::string("verify: launch: ") + cudaGetErrorString(launch_result);
        return false;
    }
#endif
    trace_ev("SYNC", -1, -1, 0);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    trace_ev("SYNCED", -1, -1, (int64_t) se);
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (handoff_failed(err)) return false;   // a stale hand-off: nothing of this window is used
    if ((ar_on() || p2p_ar_run) && h_plan_err_ != nullptr && *(volatile uint32_t*) h_plan_err_ != 0) {   // #871: refresh_ar saw the table whole
        *(volatile uint32_t*) h_plan_err_ = 0;
        err = "verify: the all-resident plan met an expert that is not in VRAM (the residency table changed during the window)";
        return false;
    }
    commit_pending_ = false;
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    if (copy_used_) {
        cudaStreamSynchronize(copy_);   // no host function of this window may raise flag B in the next one
        copy_used_ = false;
    }
    if (h_bal_ != nullptr && !all_resident_ && !bal_paused_) pcie_balance_window(steps, G);
    if (prof_on_ && G == 1) collect_profile();   // the window's GPU stage stamps
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the POSITION it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return next_ == nullptr || next_->run(T, tokens, pos0, pool, next_user_, out, err);
    }
    if (!early_sampled) head_logits_materialized_ = use_samp || !bp_head_used_[T];
    if (!early_sampled && head_sampling_ && (sampled || pen_active || sampling_.logit_bias != nullptr || measure)) {
        if (!head_logits_materialized_ && !materialize_head_logits(T, false, err)) return false;
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) pos0;
        // SLENDER_SPEC_PROB: the drafter's q lists for this window, judged by rejection sampling (spec_prob.hpp)
        bool judged = false;
        if (sampled && (measure || (spec_q_ != nullptr && spec_nq_ > 0 && T > 1)) && T <= kVerifyMaxT) {
            if (d_spec_ == nullptr &&
                cudaMalloc((void**) &d_spec_, (size_t) kVerifyMaxT * (1 + slender::core::kSpecQStride) * sizeof(int32_t)) !=
                    cudaSuccess) {
                (void) cudaGetLastError();
                d_spec_ = nullptr;
            }
            if (d_spec_ != nullptr) {
                const int nq = measure ? spec_nq_ : (std::min)(spec_nq_, T - 1);
                int32_t* d_q = d_spec_ + kVerifyMaxT;
                if ((T == 1 || cudaMemcpyAsync(d_spec_, tokens + 1, (size_t) (T - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) ==
                        cudaSuccess) &&
                    (nq == 0 || cudaMemcpyAsync(d_q, spec_q_, (size_t) nq * slender::core::kSpecQStride * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs_) == cudaSuccess))
                    judged = measure
                        ? sample_tokens_proposal(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                                 d_spec_, d_q, nq, m_out_, cs_)
                        : sample_tokens_spec(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp,
                                             d_spec_, d_q, nq, m_out_, cs_);
            }
        }
        spec_q_ = nullptr;
        spec_nq_ = 0;
        if (measure && !judged) {
            (void) cudaStreamSynchronize(cs_);
            err = "verify: proposal sampler unavailable or allocation/copy/launch failed";
            return false;
        }
        if (judged) ++spec_windows;
        else sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
        if (sampled) sampler_warmed_ = true;
    }
    if (measure) {
        for (int t = 0; t < T; ++t)
            if (((volatile int32_t*) h_out_)[t] == slender::core::proposal::kProposalSamplerErrorToken) {
                err = "verify: invalid proposal candidate or zero NULL residual";
                return false;
            }
    }
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (T == 1 && do_ple && !ple_p2p_on_ && out[0] >= 0) {
        int32_t nxt_prev[2] = {ss.ple_prev[1], tokens[0]};
        uint32_t nxt_rows[PLE_N_HEADS];
        ngram_rows(&out[0], nxt_prev, 1, ss.ple.consts, nxt_rows);
        ss.ple.table->prefetch_rows(nxt_rows);
    }
    if (tap_file_ != nullptr && !batch_rec_) tap_write(T, tokens, pos0);
    note_nonfinite(T, nullptr);
    // SLENDER_LOGITS_DUMP=<path> (debug tap, off by default): the window's logits as the sampler saw them, written
    // AFTER the window (the stream is synchronised above and the graph capture is over, so a plain copy is legal -
    // the same place SLENDER_DBG_NAN copies from).  One record is
    // {int32 magic, int32 T, int32 n_vocab, int32 record, int64 position}, then T * n_vocab FP32 rows; row 0 is
    // the window's first position (the last prompt token of a prefill), which is what a KL comparison wants.
    if (const char* logits_path = std::getenv("SLENDER_LOGITS_DUMP")) {
        static std::FILE* lf = std::fopen(logits_path, "wb");
        static int32_t lrec = 0;
        if (lf != nullptr) {
            std::string merr;
            if (!head_logits_materialized_) (void) materialize_head_logits(T, true, merr);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            const cudaError_t le = cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (le == cudaSuccess) {
                const int32_t hdr[4] = {0x53474F4C /*"LOGS"*/, T, (int32_t) n_vocab_, lrec++};
                const int64_t hpos = pos0;
                std::fwrite(hdr, sizeof hdr, 1, lf);
                std::fwrite(&hpos, sizeof hpos, 1, lf);
                std::fwrite(h.data(), sizeof(float), h.size(), lf);
                std::fflush(lf);
            } else {
                static bool said = false;
                if (!said) {
                    said = true;
                    std::fprintf(stderr, "slender verify: SLENDER_LOGITS_DUMP copy failed: %s\n", cudaGetErrorString(le));
                    (void) cudaGetLastError();
                }
            }
        }
    }
    if (static const bool dbg = std::getenv("SLENDER_DBG_NAN") != nullptr; dbg) {   // debug: the first non-finite head
        static bool reported = false;
        if (!reported) {
            std::string merr;
            if (!head_logits_materialized_) (void) materialize_head_logits(T, true, merr);
            std::vector<float> h((size_t) T * (size_t) n_vocab_);
            cudaMemcpy(h.data(), head_logits_, h.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < T && !reported; ++t) {
                int64_t bad = 0;
                for (int64_t v = 0; v < n_vocab_; ++v) bad += !std::isfinite(h[(size_t) t * n_vocab_ + v]);
                if (bad) {
                    reported = true;
                    std::fprintf(stderr, "slender dbg: verify window at position %lld, row %d: %lld of %lld logits non-finite "
                                         "(token out %d)\n", (long long) pos0, t, (long long) bad, (long long) n_vocab_, out[t]);
                }
            }
        }
    }
    VDBG("window done\n");
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (lookahead_used_ && la_ready_ && la_stats_ != nullptr) {
        int win_pcie = 0;
        for (int64_t k = 0; k < steps; ++k) {
            const size_t i = (size_t) ((k / G) * 2 + k % G);
            if (bal_ok_[i]) win_pcie += bal_np_[i];
        }
        M.la_pcie_ema = (la_sync_counter_ == 0) ? (double) win_pcie : (0.80 * M.la_pcie_ema + 0.20 * (double) win_pcie);
        if (la_sync_counter_ < 8 || (la_sync_counter_ & 3) == 0) {
            unsigned long long lst[4] = {};
            if (cudaMemcpy(lst, la_stats_, sizeof(lst), cudaMemcpyDeviceToHost) == cudaSuccess) {
                M.update_lookahead(la_cap_, lst[0], lst[1], lst[2]);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (d_la_cap_ != nullptr) {
            // S04 self-protecting dynamic lookahead gate (stored in L2-cached VRAM d_la_cap_ so
            // lookahead_gemv_kernel / lookahead_plan_kernel exit in 0.03 us with zero PCIe read traffic!):
            //   1. Pause lookahead (0 PCIe/GDDR7 reads) when PcieModel rarely dispatches PCIe experts
            //      (< 2.5/window), OR when observed precision after >= 24 precopies falls below the
            //      link's break-even threshold (30% on PCIe 4x8, 15% on PCIe 4x16) so we never flood PCIe!
            //   2. Engage immediately when PCIe is active and precision pays off (or user forced LA_CAP).
            const bool user_forced = (expert_lookahead_cap() > 0);
            const double min_prec = (pcie_frac_hint_ >= 0.52) ? 0.15 : 0.30;
            const bool prec_ok = (M.la_prev_precopied < 24ull) ||
                                 ((double) M.la_prev_hits >= min_prec * (double) M.la_prev_precopied);
            const bool pcie_active = user_forced || (((win_pcie >= 3) || (M.la_pcie_ema >= 2.5)) && prec_ok);
            int32_t dyn_packed = 0;
            if (pcie_active) {
                const int min_miss = (pcie_frac_hint_ >= 0.52 || M.la_pcie_ema >= 12.0) ? 1 : 2;
                const int k_vote = (pcie_frac_hint_ >= 0.52) ? 6 : 4;
                dyn_packed = (k_vote << 16) | (min_miss << 8) | la_cap_;
            }
            if (dyn_packed != la_cap_cached_) {
                if (cudaMemcpy(d_la_cap_, &dyn_packed, sizeof(dyn_packed), cudaMemcpyHostToDevice) == cudaSuccess) {
                    la_cap_cached_ = dyn_packed;
                } else {
                    (void) cudaGetLastError();
                }
            }
            M.set_lookahead_cap(pcie_active ? la_cap_ : 0);
        }
    }
    ++la_sync_counter_;
#endif
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tw < ta || tw - ta > 1000000000ull) continue;   // not stamped in this window
        if (tb != 0 && (tb < ta || tw < tb)) continue;
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.counts[3] = 0;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    sink_.dst2 = G == 1 ? (unsigned long long*) (base + dst2_off_) : nullptr;
    sink_.bytes2 = bytes2_off_ > 0 ? (uint32_t*) (base + bytes2_off_) : nullptr;
    const int64_t per = staging_ != nullptr ? (G == 2 ? staging_blobs_ / 2 : staging_blobs_) : 0;
    sink_.staging = staging_ != nullptr
                        ? (unsigned long long) (staging_ + (size_t) (grp * per) * slender::kernels::cpu::expert_layout().max_blob)
                        : 0ull;
    sink_.staging_cap = per;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    volatile long* f = (volatile long*) flag;
#if defined(_WIN32)
    long cur = *f;
    while ((uint32_t) cur < value) {
        const long prev = _InterlockedCompareExchange(f, (long) value, cur);
        if (prev == cur) break;
        cur = prev;
    }
#else
    uint32_t cur = __atomic_load_n((uint32_t*) flag, __ATOMIC_SEQ_CST);
    while (cur < value && !__atomic_compare_exchange_n((uint32_t*) flag, &cur, value, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
#endif
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    // Pillar A09: Zero-fork host-signaled SDMA staging overlap on HIP (pcie_mode == 2).
    // Fires async H2D SDMA copies on the dedicated high-priority `copy_` stream into staging or
    // directly into evicted VRAM victim slots (dst2), overlapping PCIe transfers with cs_ VRAM hits
    // and CPU misses without any hipGraph cross-stream fork (#816).
    if (n == 0 && v->sink_.pcie_mode == 2) {
        if (VerifierP06State* p06 = p06_get(v); p06 != nullptr && p06->hip_sdma_active) {
            const int fetches = v->sink_.counts[2];
            if (fetches <= 0 || v->sink_.staging == 0 || v->sink_.staging_cap <= 0) {
                raise_flag(v->h_flagB_, want);
                return;
            }
            const int cnt = fetches > (int) v->sink_.staging_cap ? (int) v->sink_.staging_cap : fetches;
            v->copy_used_ = true;
            uint8_t* stage = (uint8_t*) v->sink_.staging;
            for (int i = 0; i < cnt; ++i) {
                const unsigned long long d2 = (v->sink_.dst2 != nullptr) ? v->sink_.dst2[i] : 0ull;
                uint8_t* dst = d2 != 0ull ? reinterpret_cast<uint8_t*>(d2) : (stage + (size_t) i * bytes);
                const size_t sz = (v->sink_.bytes2 != nullptr && v->sink_.bytes2[i] > 0u)
                                      ? (size_t) v->sink_.bytes2[i]
                                      : bytes;
                (void) cudaMemcpyAsync(dst, src[i], sz, cudaMemcpyHostToDevice, v->copy_);
            }
            if (p06->d_flagB != nullptr) {
                slender::kernels::write_u32_max(p06->d_flagB, want, v->copy_);
            } else {
                FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
                fs.flag = v->h_flagB_;
                fs.value = want;
                cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
            }
            (void) cudaStreamQuery(v->copy_);
            return;
        }
    }
#endif
    if (n <= 0 || v->sink_.staging == 0 || v->sink_.staging_cap <= 0) { raise_flag(v->h_flagB_, want); return; }
    if (n > (int) v->sink_.staging_cap) n = (int) v->sink_.staging_cap;
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // SLENDER_DMA_BATCH (midhatn's #807, F12): the group's independent uploads as one cudaMemcpyBatchAsync.  Mode 0 is
    // the loop the engine always ran, errors unchecked (it never stops the engine).  A batch mode whose uploads
    // cannot be submitted stops the engine: flag B must not release the consumers to expert weights that were never
    // copied.
    const int batch_mode = slender::core::dma_batch_mode();
    if (v->sink_.bytes2 != nullptr) {
        for (int i = 0; i < n; ++i)
            cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], (size_t) v->sink_.bytes2[i], cudaMemcpyHostToDevice, v->copy_);
    } else if (batch_mode == 0) {
        for (int i = 0; i < n; ++i) cudaMemcpyAsync(stage + (size_t) i * bytes, src[i], bytes, cudaMemcpyHostToDevice, v->copy_);
    } else {
        const auto copied = slender::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, batch_mode);
        if (copied != cudaSuccess) {
            std::fprintf(stderr, "slender DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
            std::fflush(stderr);
            v->release_gpu_waits(5000);
            std::abort();
        }
    }
#if !defined(SLENDER_GPU_METAL)
    // P06: Device-side atomicMax write to L2-cached VRAM d_flagB on v->copy_, eliminating the cudaLaunchHostFunc
    // GPU->CPU interrupt round-trip (zero CPU callback, zero WDDM DPC, zero PCIe polling).
    if (VerifierP06State* p06 = p06_get(v); p06 != nullptr && p06->d_flagB != nullptr) {
        slender::kernels::write_u32_max(p06->d_flagB, want, v->copy_);
    } else
#endif
    {
        FlagSet& fs = v->flag_sets_[v->cur_layer_ % (sizeof v->flag_sets_ / sizeof v->flag_sets_[0])];
        fs.flag = v->h_flagB_;
        fs.value = want;
        cudaLaunchHostFunc(v->copy_, [](void* p) { FlagSet* s = (FlagSet*) p; raise_flag(s->flag, s->value); }, &fs);
    }
#if defined(_WIN32) && !defined(SLENDER_GPU_METAL)
    // WDDM batches stream submissions until flushed; query forces immediate DMA + flag-write dispatch.
    (void) cudaStreamQuery(v->copy_);
#endif
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    // Pillar A09: Under zero-fork HIP SDMA staging overlap, rebase P.ptr2 on CPU before raising h_flagA_
    // (eliminating both fetch_blobs and rebase_ptrs launches from cs_), and raise h_flagB_ immediately on
    // zero-fetch layers so wait_flag_ge_dual exits on spin 0 with zero SDMA API calls.
    if (VerifierP06State* p06 = p06_get(v); p06 != nullptr && p06->hip_sdma_active) {
        const int fetches = v->sink_.counts[2];
        if (fetches > 0 && v->sink_.staging != 0 && v->sink_.staging_cap > 0) {
            const int cnt = fetches > (int) v->sink_.staging_cap ? (int) v->sink_.staging_cap : fetches;
            const int G = v->last_batch_ ? 1 : (v->groups_[v->last_t_] > 0 ? v->groups_[v->last_t_] : 1);
            const int64_t l = v->lb_ + (int64_t) (v->cur_layer_ / (uint32_t) G);
            const unsigned long long bb = (unsigned long long) slender::kernels::cpu::expert_layout().blob_bytes(l);
            for (int q = 0; q < cnt; ++q) {
                const unsigned long long d2 = (v->sink_.dst2 != nullptr) ? v->sink_.dst2[q] : 0ull;
                v->sink_.ptr2[q] = d2 != 0ull ? d2 : (v->sink_.staging + (unsigned long long) q * bb);
            }
        } else {
            raise_flag(v->h_flagB_, want);
        }
    }
#endif
    slender_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = want;
    // Wave 2C: when all routed entries are VRAM hits or PCIe fetches (zero CPU misses, counts[3] == 1) and
    // GPU handles hit-row zeroing/bypass with PLE ready, raise h_flag_ immediately alongside h_flagA_.
    if (v->early_flag_ok_ && v->sink_.counts[3] != 0) {
        *(volatile uint32_t*) v->h_flag_ = want;
    }
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    verify_while_t1_stop(this);
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(SLENDER_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!slender::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    if (!head_logits_materialized_ && !materialize_head_logits(T, true, err)) return false;
    // run() synchronized cs_ before returning, so the head of this window is complete
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpy(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    for (int t = 0; t < T; ++t) {
        const float* row = h.data() + (size_t) t * (size_t) n_vocab_;
        const int32_t tgt = targets[t];
        if (tgt < 0 || (int64_t) tgt >= n_vocab_) continue;
        int64_t top = 0;
        for (int64_t v = 1; v < n_vocab_; ++v)
            if (row[v] > row[top]) top = v;
        const double maxv = row[top];
        const bool has_extra = extra_id >= 0 && (int64_t) extra_id < n_vocab_;
        double sum = 0.0, sum_without = 0.0;   // the second skips extra_id: no cancellation when it holds ~all mass
        for (int64_t v = 0; v < n_vocab_; ++v) {
            const double e = std::exp((double) row[v] - maxv);
            sum += e;
            if (v != (int64_t) extra_id) sum_without += e;
        }
        const double lse = maxv + std::log(sum);
        const double extra = has_extra ? (double) row[extra_id] - lse : NAN;
        const double without = has_extra && tgt != extra_id && sum_without > 0.0
                                   ? (double) row[tgt] - (maxv + std::log(sum_without)) : NAN;
        std::fprintf(out, "%lld\t%d\t%.9f\t%lld\t%.9f\t%d\t%.9f\t%.9f", (long long) (pos0 + t), (int) tgt,
                     (double) row[tgt] - lse, (long long) top, maxv - lse, (int) (top == (int64_t) tgt), extra,
                     without);
        // SLENDER_LOGPOS_TOPK=K: the K most likely tokens and their log-probabilities too (`id:logprob`), for a
        // top-k comparison with another engine on the same tokens (docs/UNSLOTH_Q4.md)
        static const int topk = [] {
            const char* v = std::getenv("SLENDER_LOGPOS_TOPK");
            return v != nullptr ? std::max(0, std::min(256, std::atoi(v))) : 0;
        }();
        if (topk > 0) {
            std::vector<int32_t> order((size_t) n_vocab_);
            for (int64_t v = 0; v < n_vocab_; ++v) order[(size_t) v] = (int32_t) v;
            std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                              [&](int32_t a, int32_t b) { return row[a] > row[b]; });
            for (int j = 0; j < topk; ++j)
                std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) row[order[(size_t) j]] - lse);
        }
        std::fprintf(out, "\n");
    }
    std::fflush(out);
    return true;
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) {
    const char* ca = std::getenv("SLENDER_COMMIT_ASYNC");
    const bool ca_off = ca != nullptr && ca[0] != '\0' && std::atoi(ca) == 0;
    g_commit_async = on && std::getenv("SLENDER_COMMIT_SYNC") == nullptr && !ca_off;
}

bool Verifier::commit_enqueue(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_pending_) {
        // Defensive: if commit() is ever called back-to-back without an intervening run(), drain before rewriting h_commit_.
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    if (last_t_ == 1 && !always_publish_ && one_token_self_commit()) {
        // a one-token window has advanced the state itself (record_window, including with SLENDER_QFUSE=1): no commit graph.
    } else {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        // SLENDER_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits (stage 0 only on multi-GPU)
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("SLENDER_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        const bool time_this = ct.on && lb_ == 0;
        if (time_this && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (time_this && ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "slender verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        if (time_this && ct.on) cudaEventRecord(ct.b, cs_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
        if (time_this && ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        // Enqueue every stage's commit graph on its own stream without syncing between stages: each stage's next run()
        // executes on the same cs_ (FIFO stream order), and the drafter reads nothing commit writes, so all N GPUs commit
        // in parallel.  Callers needing host-visible completion call wait_commit() (and sync mode calls it below).
        const cudaError_t re = cudaEventRecord(commit_done_, cs_);
        if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
        (void) cudaStreamQuery(cs_);
        commit_pending_ = true;
    }
    if (ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_enqueue(n_keep, err);
}

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(SLENDER_GPU_METAL)
    return slender::metal_engine::window_commit(metal_, n_keep, err);
#endif
    if (!commit_enqueue(n_keep, err)) return false;
    if (!g_commit_async) {
        const Clock::time_point t0 = Clock::now();
        const bool ok = wait_commit(err);
        ms_commit += ms_since(t0);
        return ok;
    }
    return true;
}

bool Verifier::wait_commit(std::string& err) {
#if defined(SLENDER_GPU_METAL)
    (void) err;
    return true;
#endif
    verify_while_t1_stop(this);
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}


// ================================ BATCH WINDOWS (see init_slots) ================================

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
#if defined(SLENDER_GPU_METAL)
    // the Metal window keeps each slot's running state itself (metal/src/engine/window.cpp): none of the CUDA batch buffers
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    if (metal_ == nullptr || !slender::metal_engine::window_init_slots(metal_, slots, err)) {
        if (err.empty()) err = "verify: the Metal window is not up";
        return false;
    }
    std::fprintf(stderr, "slender verify: batch windows of up to %d sequences, run slot by slot in the Metal window\n", (int) slots.size());
    return true;
#endif
    const slender::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * std::max<int64_t>(nQ, 1) * TS * 4) != cudaSuccess) {
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "slender verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    const auto ekey = exec_bkey(rows, S, hbase);
    cudaGraphExec_t& ex = exec_bm_[ekey];
    if (ex != nullptr) return true;
    if (commit_pending_) {
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    sel_long_ = 0;   // batch rows: the one-CTA select
    const bool ok = record_window(S, cs_, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(ex, graph, ekey, "verify: batch instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    if (cudaGraphUpload(ex, cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess)
        (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
    std::string list;
    for (int t = 0; t < S; ++t) list += (t ? "," : "") + std::to_string(rows[t]);
    std::fprintf(stderr, "slender verify: captured the batch window over slots %s\n", list.c_str());
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    cudaGraphExec_t& cex = commit_bm_[bkey(rows, S, hbase)];
    if (cex != nullptr) return true;
    using namespace slender::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        for (int t = 0; t < S; ++t)
            if (t == 0 || rows[t] != rows[t - 1])
                copy_i32_from_mapped(commitb_ + (size_t) rows[t] * CB, m_commitb_ + (size_t) rows[t] * CB, CB, cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                // SLENDER_BATCH_GDN_GROUPS (default ON; =0 disables): one-row groups (no --batch-mtp proposals) commit their recurrence
                // in one launch for all slots; the conv commits stay per slot
                const bool gdn_groups_on = batch_gdn_groups_on();
                bool one_row = S <= slender::kernels::kGdnMaxGroups;
                for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
                slender::kernels::GdnGroups gg;
                slender::kernels::GdnConvCommitBatchArgs cca;
                bool conv_fits = gdn_groups_on;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = reinterpret_cast<float*>(sx.gdn_layer_state_ptr(g, gdn_index - sx.gdn_ord0));
                    float* conv = sx.gdn_layer_conv_ptr(g, gdn_index - sx.gdn_ord0);
                    if (conv_fits && cca.n_groups < slender::kernels::kGdnMaxGroups) {
                        cca.conv_state[cca.n_groups] = conv;
                        cca.n_keep[cca.n_groups] = keep;
                        cca.row0[cca.n_groups] = first;
                        ++cca.n_groups;
                    } else {
                        conv_fits = false;
                    }
                    if (gdn_groups_on && one_row) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0, nullptr, sx.gdn_state_is_bf16());   // a 1-row group keeps the 0.1.39 kernel
                }
                if (conv_fits && cca.n_groups > 1) {
                    gdn_conv_commit_batch(cca, qkv_L_ + (size_t) gdn_index * MT * C, (int) C, cs_);
                } else {
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                        float* conv = sx.gdn_layer_conv_ptr(g, gdn_index - sx.gdn_ord0);
                        gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                        (int) C, keep, cs_);
                    }
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_, slots_[(size_t) rows[0]]->gdn_state_is_bf16());
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                slender::kernels::QsaIdxAppendBatchArgs ia;
                bool idx_fits = !g_no_batch_kv && s.idx_dim == 128 && s.idx_block == 4 && s.n_rot == 64;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    if (idx_fits && ia.n_groups < slender::kernels::kGdnMaxGroups) {
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        if (st.idx_fp16 || st.idx_wht) { idx_fits = false; continue; }
                        ia.tail[ia.n_groups] = st.idx_tail;
                        ia.dead[ia.n_groups] = st.idx_dead;
                        ia.pooled[ia.n_groups] = st.idx_pooled;
                        ia.block_pos[ia.n_groups] = st.idx_block_pos;
                        ia.tail_src[ia.n_groups] = tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS;
                        ia.pos_dev[ia.n_groups] = commitb_ + (size_t) rows[first] * CB + 2;
                        ia.row0[ia.n_groups] = first;
                        ia.n_rows[ia.n_groups] = t - first;
                        ia.max_cells[ia.n_groups] = (int) st.max_cells;
                        ++ia.n_groups;
                    } else {
                        idx_fits = false;
                    }
                }
                if (idx_fits && ia.n_groups > 1) {
                    qsa_idx_append_batch(ia, idx_raw_L_ + (size_t) qsa_index * MT * ID, 1, 0,
                                         (const float*) wikn->data, EPS, s, rope_scaling(), cs_);
                } else {
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                         TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                                   st.idx_wht_q8, st.idx_wht_meta};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                      commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                      0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                    }
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool made = instantiate_evicting(cex, graph, bkey(rows, S, hbase), "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    return made;
}

// ---- SLENDER_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) slender::kernels::NG_HIST * (uint64_t) g.hc_dim();
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (cudaMalloc(&dc_arena_, bytes) != cudaSuccess) {
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "slender verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace slender::kernels;
    const auto key = bkey(rows, S, hbase);
    cudaGraphExec_t& sex = save_bm_[key];
    cudaGraphExec_t& cex = dcommit_bm_[key];
    if (sex != nullptr && cex != nullptr) return true;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * g.hc_dim();
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](cudaGraphExec_t& ex, bool ok, const char* what) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string(what) + cudaGetErrorString(ce);
            return false;
        }
        const bool made = instantiate_evicting(ex, graph, key, what, err);
        cudaGraphDestroy(graph);
        return made;
    };
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            ok = ok && cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            for (int t = 0; t < S; ++t)
                if (t == 0 || rows[t] != rows[t - 1])
                    copy_i32_from_mapped(commitd_ + (size_t) rows[t] * CB, m_commitd_ + (size_t) rows[t] * CB, CB, cs_);
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    slender::kernels::GdnConvCommitBatchArgs cca;
                    bool conv_fits = batch_gdn_groups_on();
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        float* state = reinterpret_cast<float*>(sx.gdn_layer_state_ptr(g, gdn_index - sx.gdn_ord0));
                        float* conv = sx.gdn_layer_conv_ptr(g, gdn_index - sx.gdn_ord0);
                        const int64_t row = gdn_index * R + hbase + first;
                        if (conv_fits && cca.n_groups < slender::kernels::kGdnMaxGroups) {
                            cca.conv_state[cca.n_groups] = conv;
                            cca.n_keep[cca.n_groups] = keep;
                            cca.row0[cca.n_groups] = first;
                            ++cca.n_groups;
                        } else {
                            conv_fits = false;
                        }
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0, nullptr, sx.gdn_state_is_bf16());
                    }
                    if (conv_fits && cca.n_groups > 1) {
                        gdn_conv_commit_batch(cca, dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, (int) C, cs_);
                    } else {
                        for (int t = 0; t < S;) {
                            const int first = t;
                            while (t < S && rows[t] == rows[first]) ++t;
                            SessionState& sx = *slots_[(size_t) rows[first]];
                            const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                            float* conv = sx.gdn_layer_conv_ptr(g, gdn_index - sx.gdn_ord0);
                            const int64_t row = gdn_index * R + hbase + first;
                            gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        }
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    slender::kernels::QsaIdxAppendBatchArgs ia;
                    bool idx_fits = !g_no_batch_kv && s.idx_dim == 128 && s.idx_block == 4 && s.n_rot == 64;
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        if (idx_fits && ia.n_groups < slender::kernels::kGdnMaxGroups) {
                            const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                            if (st.idx_fp16 || st.idx_wht) { idx_fits = false; continue; }
                            ia.tail[ia.n_groups] = st.idx_tail;
                            ia.dead[ia.n_groups] = st.idx_dead;
                            ia.pooled[ia.n_groups] = st.idx_pooled;
                            ia.block_pos[ia.n_groups] = st.idx_block_pos;
                            ia.tail_src[ia.n_groups] = tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS;
                            ia.pos_dev[ia.n_groups] = commitd_ + (size_t) rows[first] * CB + 2;
                            ia.row0[ia.n_groups] = first;
                            ia.n_rows[ia.n_groups] = t - first;
                            ia.max_cells[ia.n_groups] = (int) st.max_cells;
                            ++ia.n_groups;
                        } else {
                            idx_fits = false;
                        }
                    }
                    if (idx_fits && ia.n_groups > 1) {
                        qsa_idx_append_batch(ia, dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, 1, 0,
                                             (const float*) wikn->data, EPS, s, rope_scaling(), cs_);
                    } else {
                        for (int t = 0; t < S;) {
                            const int first = t;
                            while (t < S && rows[t] == rows[first]) ++t;
                            const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                            copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                            const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos, st.idx_fp16,
                                                       st.idx_wht_q8, st.idx_wht_meta};
                            for (int u = first; u < t; ++u)
                                native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                          commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                          (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                          rope_scaling(), cs_);
                        }
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) {
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
    }
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    const auto ekey = exec_bkey(rows, S, hbase);
    cudaError_t le = cudaGraphLaunch(exec_bm_[ekey], cs_);
    if (le == cudaSuccess) le = cudaGraphLaunch(save_bm_[key], cs_);   // the rows the commit replays, kept for it
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    const auto it = dcommit_bm_.find(bkey(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: deferred commit launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::evict_batch_graph(const std::vector<int>& keep, bool& evicted, std::string& err) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    if (old->second) cudaGraphExecDestroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    if (old_key.size() >= 2) {
        std::vector<int> sibling_key = old_key;
        sibling_key.back() = 1 - old_key.back();
        if (exec_bm_.find(sibling_key) == exec_bm_.end()) {
            std::vector<int> base_key(old_key.begin(), old_key.end() - 1);
            auto commit_old = commit_bm_.find(base_key);
            if (commit_old != commit_bm_.end()) {
                if (commit_old->second) cudaGraphExecDestroy(commit_old->second);
                commit_bm_.erase(commit_old);
            }
        }
    }
    evicted = true;
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err, bool keep_samp) {
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
    bool have_main[slender::kernels::kVerifyLongT + 1] = {};
    bool have_samp[slender::kernels::kVerifyLongT + 1] = {};
    const int top = (std::min)(max_t_, (int) slender::kernels::kVerifyLongT);
    for (int t = 1; t <= top; ++t) {
        have_main[t] = (ar_off_ ? exec_nr_[sel_long_][t] : exec_[sel_long_][t]) != nullptr;
        have_samp[t] = exec_samp_[sel_long_][t] != nullptr;
    }
    uint64_t* last_main = (ar_off_ ? graph_last_used_nr_ : graph_last_used_)[sel_long_];
    uint64_t* last_samp = graph_last_used_samp_[sel_long_];
    const int v_main = slender::core::pick_window_victim_lru(
        have_main, last_main, top, keep_samp ? 0 : keep_t, prelaunched_samp_ ? 0 : prelaunched_);
    const int v_samp = slender::core::pick_window_victim_lru(
        have_samp, last_samp, top, keep_samp ? keep_t : 0, prelaunched_samp_ ? prelaunched_ : 0);
    if (v_main == 0 && v_samp == 0) return true;
    bool pick_samp = false;
    int victim = v_main;
    if (v_main == 0) {
        pick_samp = true;
        victim = v_samp;
    } else if (v_samp != 0) {
        const uint64_t u_main = last_main[v_main];
        const uint64_t u_samp = last_samp[v_samp];
        if (u_samp < u_main || (u_samp == u_main && v_samp >= v_main)) {
            pick_samp = true;
            victim = v_samp;
        }
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    cudaGraphExec_t& e = pick_samp ? exec_samp_[sel_long_][victim]
                                   : (ar_off_ ? exec_nr_[sel_long_][victim] : exec_[sel_long_][victim]);
    cudaGraphExecDestroy(e);
    e = nullptr;
    (pick_samp ? launched_samp_ : (ar_off_ ? launched_nr_ : launched_))[sel_long_][victim] = false;   // the next graph of that size is a cold first launch again
    (pick_samp ? last_samp : last_main)[victim] = 0;
    evicted = true;
    return true;
}

// SLENDER_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
void Verifier::note_prio_fork(cudaStream_t from) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(from, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_forks_.push_back(deps[i]);
#else
    (void) from;
#endif
}

void Verifier::note_prio_tail(cudaStream_t on, int prio) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(on, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_tails_.push_back({deps[i], prio});
#else
    (void) on; (void) prio;
#endif
}

// SLENDER_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).  If the
// capture copied none from the streams (design 1's R1: some drivers read back 0 everywhere), each priority stream's
// nodes are found by walking its noted tails back to the noted forks and the attribute is set per node.
void Verifier::apply_node_priorities(cudaGraph_t graph, int T) {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); return; }
    auto histogram = [&](std::map<int, int>& h) {
        size_t nn = 0;
        cudaGraphGetNodes(graph, nullptr, &nn);
        std::vector<cudaGraphNode_t> nodes(nn);
        cudaGraphGetNodes(graph, nodes.data(), &nn);
        h.clear();
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeAttrValue v{};
            if (cudaGraphKernelNodeGetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++h[v.priority];
            else { (void) cudaGetLastError(); ++h[999]; }
        }
    };
    std::map<int, int> h;
    histogram(h);
    bool captured = false;
    for (auto& [p, c] : h) captured = captured || (p != 0 && p != 999 && c > 0);
    int repaired = 0, walked_forks = (int) prio_forks_.size(), walked_tails = (int) prio_tails_.size();
    if (!captured && !prio_tails_.empty()) {   // the fallback: per node from the capture-time notes
        std::set<cudaGraphNode_t> stop(prio_forks_.begin(), prio_forks_.end()), seen;
        for (auto& [tail, pr] : prio_tails_) {
            std::vector<cudaGraphNode_t> stack{tail};
            while (!stack.empty()) {
                cudaGraphNode_t nd = stack.back();
                stack.pop_back();
                if (stop.count(nd) || !seen.insert(nd).second) continue;
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue v{};
                    v.priority = pr > 0 ? hi : lo;
                    if (cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++repaired;
                    else (void) cudaGetLastError();
                }
                size_t nd_n = 0;
                prio_node_deps(nd, nullptr, &nd_n);
                std::vector<cudaGraphNode_t> deps(nd_n);
                if (nd_n > 0 && prio_node_deps(nd, deps.data(), &nd_n) == cudaSuccess)
                    for (size_t i = 0; i < nd_n; ++i) stack.push_back(deps[i]);
                else (void) cudaGetLastError();
            }
        }
        histogram(h);
    }
    std::string s;
    for (auto& [p, c] : h) s += " " + std::to_string(c) + " x prio " + (p == 999 ? std::string("?") : std::to_string(p)) + ";";
    std::fprintf(stderr, "slender verify: the %d-token window's kernel node priorities (range %d..%d):%s %s (%d forks, %d tails noted%s)\n",
                 T, lo, hi, s.c_str(), captured ? "captured from the streams" : "NOT captured from the streams",
                 walked_forks, walked_tails, repaired > 0 ? (", " + std::to_string(repaired) + " nodes set from the notes").c_str() : "");
#else
    (void) graph; (void) T;
#endif
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const std::vector<int>& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags, bool keep_samp) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    // (into a local: what a failed instantiate leaves in the output is not specified, and `ex` is a member that
    // capture() reads as "captured" when it is not null)
    capture_oom_ = false;
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_GPU_METAL)
    // Windows WDDM never returns cudaErrorMemoryAllocation on graph instantiation: instead it silently
    // pages VRAM to system RAM over PCIe. Bound retained single-request window graphs on Windows WDDM
    // and <= 13 GiB CUDA cards (SLENDER_WINDOW_GRAPH_CAP overrides; default 4 keeps T=1..4 hot for --spec 4
    // while evicting rare T=5..8 suffix graphs) and proactively evict before crossing DXGI local headroom.
    if (keep_t > 0 && !no_window_eviction_) {
        static const int win_cap_env = [] {
            const char* v = std::getenv("SLENDER_WINDOW_GRAPH_CAP");
            return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
        }();
        int cap = win_cap_env;
        if (cap < 0) {
            cudaDeviceProp prop{};
            const bool have_prop = cudaGetDeviceProperties(&prop, device_) == cudaSuccess &&
                                   prop.totalGlobalMem > 0;
            if (have_prop && prop.totalGlobalMem <= (13ull << 30)) {
                constexpr size_t kComfortableGraphHeadroom = 320ull << 20;
                const bool comfortable = slender::core::device_free_bytes() >= kComfortableGraphHeadroom;
                if (prop.totalGlobalMem <= (uint64_t) (4.5 * 1073741824.0)) {
                    // Low-VRAM (~4 GiB) cards: keep T=1..5 resident when headroom >= 320 MiB, else cap at 4.
                    cap = comfortable ? 5 : 4;
                } else {
                    // 8-12 GiB cards: allow up to 8 graphs when headroom >= 320 MiB (WDDM 256 MiB DXGI headroom
                    // guard below still evicts LRU graphs if VRAM gets tight), avoiding graph recapture thrashing.
                    cap = comfortable ? 8 : 4;
                }
            } else {
                if (!have_prop) (void) cudaGetLastError();
                cap = 0;
            }
        }
        if (cap > 0) {
            const int top = (std::min)(max_t_, (int) slender::kernels::kVerifyLongT);
            auto live_graphs = [&]() {
                int n = 0;
                for (int t = 1; t <= top; ++t) {
                    if ((ar_off_ ? exec_nr_[sel_long_][t] : exec_[sel_long_][t]) != nullptr) ++n;
                    if (exec_samp_[sel_long_][t] != nullptr) ++n;
                }
                return n;
            };
            int pro_freed = 0;
            for (bool evicted = true; live_graphs() >= cap && evicted;) {
                if (!evict_window_graph(keep_t, evicted, err, keep_samp)) return false;
                if (evicted) ++pro_freed;
            }
            if (pro_freed > 0)
                std::fprintf(stderr, "slender verify: capped retained window graphs at %d: freed %d older graph(s) "
                                     "before capturing T=%d (SLENDER_WINDOW_GRAPH_CAP=0 disables)\n",
                             cap, pro_freed, keep_t);
        }
#if defined(_WIN32)
        // Proactively keep at least 256 MiB of DXGI local VRAM headroom before instantiating a new graph.
        constexpr size_t kWddmGraphHeadroom = 256ull << 20;
        int wddm_freed = 0;
        for (bool evicted = true; slender::core::device_free_bytes() < kWddmGraphHeadroom && evicted;) {
            if (!evict_window_graph(keep_t, evicted, err, keep_samp)) return false;
            if (evicted) ++wddm_freed;
        }
        if (wddm_freed > 0)
            std::fprintf(stderr, "slender verify: Windows WDDM VRAM headroom low before capturing T=%d: freed %d "
                                 "older window graph(s) to avoid paging\n", keep_t, wddm_freed);
#endif
    }
#endif
    cudaGraphExec_t got = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&got, graph, flags);
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "slender verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && keep_t > 0;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err, keep_samp)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0)
        std::fprintf(stderr, "slender verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != cudaSuccess) {
        capture_oom_ = ie == cudaErrorMemoryAllocation;
        if (capture_oom_) (void) cudaGetLastError();
        got = nullptr;
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    ex = got;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err) {
    no_vram = false;
#if defined(SLENDER_GPU_METAL)
    (void) T;
    (void) err;
    return true;
#else
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    if (VerifierS08State* s08_pos = s08_get(this); s08_pos != nullptr && s08_pos->prepare_pos0 >= 0) {
        sel_long_ = select_long_on() && s08_pos->prepare_pos0 + T >= select_long_at() ? 1 : 0;
    }
    const bool use_samp = want_samp_graph(T, false);
    const bool skip_commit_cap = max_t_ == 1 && !always_publish_ && one_token_self_commit();
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (T == 1 && while_t1_env_enabled() && ar_on() && !always_publish_ && one_token_self_commit() &&
        !use_samp && le_ >= g_->n_layers && !remote_opt_ && !prof_on_ && trace_h_ == nullptr &&
        trace_m_ == nullptr && !tap_on_ && tap_file_ == nullptr && head_sampling_ && !ple_p2p_on_ &&
        !(ss_->qsa_alloc > 0 && ss_->qsa_states[ss_->qsa_primary()].kv_mode == 3) &&
        std::getenv("SLENDER_LOGITS_DUMP") == nullptr) {
        VerifierS08State* s08 = s08_ensure(this);
        if (s08 != nullptr && s08->exec[sel_long_] == nullptr) {
            std::string werr;
            const bool use_prio_w = graph_prio_on() && !prof_on_;
            if (s08_capture_while_t1(
                    s08, device_, cs_, sel_long_, m_out_, nan_guard_on() ? m_nf_ : nullptr, m_plan_err_, use_prio_w,
                    [&](std::string& rerr) -> bool {
                        prio_forks_.clear();
                        prio_tails_.clear();
                        struct FullLogitsGuardW {
                            bool& flag;
                            bool prev;
                            FullLogitsGuardW(bool& f) : flag(f), prev(f) { flag = false; }
                            ~FullLogitsGuardW() { flag = prev; }
                        } fg(rec_force_full_logits_);
                        return record_window(1, cs_, rerr);
                    },
                    [&](cudaGraph_t bg) { apply_node_priorities(bg, 1); },
                    werr)) {
                return true;
            }
        } else if (s08 != nullptr && s08->exec[sel_long_] != nullptr) {
            return true;
        }
    }
#endif
    const cudaGraphExec_t cur_ex = use_samp ? exec_samp_[sel_long_][T]
                                            : (ar_off_ ? exec_nr_[sel_long_][T] : exec_[sel_long_][T]);
    if (cur_ex != nullptr && (skip_commit_cap || commit_exec_ != nullptr)) return true;
    capture_oom_ = false;
    if (capture(T, err, use_samp) && (skip_commit_cap || capture_commit(err))) return true;
    no_vram = capture_oom_;
    return false;
#endif
}

bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err) {
    verify_while_t1_stop(this);
    using namespace slender::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyNarrowT rows, or set_handoff_rows' (a stage that hands rows on or takes them); a
    // batch window keeps kVerifyMaxT rows (the row tables below) when max_t is longer (--lookup-max-t)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT)) {
        err = why;
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        SessionState* sx = slots_[(size_t) rows[t]];
        if (pos[t] < 0 || pos[t] + 1 > sx->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
        if (sx->qsa_alloc > 0) {
            const QsaState& q0 = sx->qsa_states[sx->qsa_primary()];
            if (q0.kv_mode == 3 && q0.shared_kv_pool != nullptr && q0.shared_kv_slot >= 0) {
                (void) q0.shared_kv_pool->reserve_tokens(q0.shared_kv_slot, pos[t] + 1, cs_);
            }
        }
    }
    refresh_ar();
    batch_bp_rec_ =
#if !defined(SLENDER_HIP_GFX906) && !defined(SLENDER_GPU_METAL)
        !lora_has_output() && verify_bp_head_on() && verify_bp_head_batch_on() && le_ >= g.n_layers &&
        head_ != nullptr && head_->loaded() && head_->bitplane_ready() &&
        tap_file_ == nullptr && batch_slots_greedy(rows, S) &&
        ((head_->vhead_bitplane() != nullptr)
             ? (g.n_embd >= 256 && (g.n_embd & 255) == 0 && S >= 1 && S <= slender::kernels::kVheadBpMaxT)
             : (S >= 1 && S <= slender::kernels::kQ80BpMaxCols && slender::kernels::q80_bp_supported((int) g.n_embd, S)));
#else
        false;
#endif
    // Bound the captured batch graph pairs (LRU) when set_batch_graph_limit(N) is active (--batch and --batch-mtp):
    // slot combinations / rotation create many layouts; evict the least recently used layouts until below the limit.
    // Without a limit (0) the same eviction frees VRAM on demand for a capture.
    const auto key = exec_bkey(rows, S, hbase);
    while (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_) {
        bool evicted = false;
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (!evicted) break;
    }
    bm_used_[key] = ++bm_tick_;
    // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
    if (!capture_batch(rows, S, hbase, err) || (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
        return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = (int32_t) pos[t];
        int32_t* pk = h_pos_ + (size_t) max_t_ * g.n_head;
        int32_t* pi = pk + (size_t) max_t_ * g.n_head_kv;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = (int32_t) pos[t];
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = (int32_t) pos[t];
    }
    if (ss_->ple.ready() && ple_stage()) {
        // When invoked from run_slot_rows on a stage starting at layer 0 (and not HIP early-flag mode for ar_on),
        // prefetch all S*16 NVMe rows asynchronously and defer gather_batch until after cudaGraphLaunch so NVMe I/O
        // overlaps with Layer 0 GPU + CPU execution (identical to single-stream run()).
        const bool defer = t_defer_ple != nullptr && lb_ == 0 && (!ar_on() || early_ple_flag_mode() == 0);
        uint32_t local_ple_rows[kVerifyMaxT * PLE_N_HEADS];
        uint32_t* ple_rows = defer ? t_defer_ple->rows : local_ple_rows;
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
            if (defer && !ple_p2p_on_) ss_->ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
        if (ple_p2p_on_) {
            if (!launch_ple_p2p(ple_rows, S, err)) return false;
            if (defer) {
                t_defer_ple->deferred = true;
            } else {
                if (!wait_ple_p2p(err)) return false;
            }
        } else if (defer) {
            t_defer_ple->deferred = true;
        } else {
            if (!ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
        }
    }
    // Each slot owns a contiguous group. The default commit keeps all its rows; speculative
    // decoding may change the prefix length after comparing the draft with these picks.
    const int64_t CB = 2 + max_t_;
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
        c[0] = t - first;
        c[1] = t - first - 1;
        for (int64_t j = 0; j < max_t_; ++j)
            c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
#if !defined(SLENDER_GPU_METAL)
    if (VerifierP06State* p06 = p06_get(this); p06 != nullptr && p06->d_flagB != nullptr) {
        const bool need_dfb =
#if defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
            (sink_.pcie_mode == 0 || p06->hip_sdma_active);
#else
            (sink_.pcie_mode == 0);
#endif
        if (need_dfb) {
            (void) cudaMemsetAsync(p06->d_flagB, 0, sizeof(uint32_t), cs_);
        }
    }
#endif
    if (h_gpu_handled_ != nullptr) std::memset(h_gpu_handled_, 0, (size_t) g_->n_layers * 2 * sizeof(uint32_t));
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[slender::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < slender::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err) {
    {
        int64_t max_pos = 0;
        for (int t = 0; t < S; ++t) if (pos[t] + 1 > max_pos) max_pos = pos[t] + 1;
        if (max_pos > 0 && !qsa_kv_host_ensure(max_pos)) {
            err = "verify: lazy host KV growth failed";
            return false;
        }
    }
#if defined(SLENDER_GPU_METAL)
    // each row runs in its slot's state and commits there (a one-token window); nothing is left for commit_slots
    if (S < 1 || S > (int) slender::kernels::kVerifyMaxT) { err = "verify: batch window size out of range"; return false; }
    (void) pool; (void) user;
    if (!slender::metal_engine::window_run_slots(metal_, rows, S, tokens, pos, out, err)) return false;
    last_t_ = S;
    for (int t = 0; t < S; ++t) { last_rows_[t] = rows[t]; last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    last_batch_ = true;
    // a slot with its own sampling, penalties or logit bias (set_slot_sampling / set_slot_history / set_slot_logit_bias): its row is drawn again from the
    // window's logits with Philox(seed, position), as a solo window draws it; a plain greedy slot keeps the window's argmax token
    {
        int hist_stride = 0;
        if (!prepare_slot_history(S, hist_stride, err)) return false;
        for (int t = 0; t < S; ++t) {
            slender::kernels::SamplerParams sp;
            const int32_t* hist = nullptr;
            int hlen = 0;
            if (slot_row_draw(t, hist_stride, sp, hist, hlen) == 0) continue;
            if (hist != nullptr && sp.penalty_last_n < hlen) {
                hist += (size_t) (hlen - sp.penalty_last_n);
                hlen = sp.penalty_last_n;
            }
            if (!slender::metal_engine::window_sample_slot_row(metal_, t, sp, hist, hlen, &out[t], err)) return false;
        }
    }
    return true;
#endif
    using namespace slender::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    DeferPleBatch defer_ple;
    {
        struct ResetDeferPle {
            DeferPleBatch* prev;
            ~ResetDeferPle() { t_defer_ple = prev; }
        } reset_defer{t_defer_ple};
        t_defer_ple = &defer_ple;
        if (!stage_batch(rows, S, 0, tokens, pos, err)) return false;
    }
    const cudaError_t le = cudaGraphLaunch(exec_bm_[exec_bkey(rows, S, 0)], cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (defer_ple.deferred) {
                const Clock::time_point tp = Clock::now();
                const bool ple_ok = ple_p2p_on_
                                        ? wait_ple_p2p(err)
                                        : ss_->ple.table->gather_batch(defer_ple.rows, (size_t) S, h_ple_, err);
                if (!ple_ok) {
                    (void) release_gpu_waits(5000);
                    return false;
                }
                ms_host += ms_since(tp);
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            slender_store_fence();
            *flag = 1;
        }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        commit_pending_ = false;
        if (copy_used_) {
            cudaStreamSynchronize(copy_);
            copy_used_ = false;
        }
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
        head_logits_materialized_ = !batch_bp_rec_;
        if (!sample_rows(S, err)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            slender_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        slender_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        if (h_gpu_handled_ != nullptr && ((const volatile uint32_t*) h_gpu_handled_)[k] != 0u) {
            if (k == 0 && defer_ple.deferred) {
                const Clock::time_point tp = Clock::now();
                const bool ple_ok = ple_p2p_on_
                                        ? wait_ple_p2p(err)
                                        : ss_->ple.table->gather_batch(defer_ple.rows, (size_t) S, h_ple_, err);
                if (!ple_ok) {
                    (void) release_gpu_waits(5000);
                    return false;
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                slender_store_fence();
                ms_host += ms_since(tp);
            }
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
            *flag = want;
            ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
            continue;
        }
        cur_layer_ = want - 1;
        set_plan_slot(0);
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        static const bool dec_batch_early = [] {
            const char* v = std::getenv("SLENDER_DEC_BATCH");
            return v == nullptr || std::atoi(v) != 0;
        }();
        early_flag_ok_ = dec_batch_early && !device_plan_ && !remote_opt_ && !(k == 0 && defer_ple.deferred);
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        early_flag_ok_ = false;
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // Collecting prefetched NVMe PLE rows here at k == 0 overlaps NVMe I/O with Layer 0 GPU + CPU execution.
        if (k == 0 && defer_ple.deferred) {
            const Clock::time_point tp = Clock::now();
            const bool ple_ok = ple_p2p_on_
                                    ? wait_ple_p2p(err)
                                    : ss_->ple.table->gather_batch(defer_ple.rows, (size_t) S, h_ple_, err);
            if (!ple_ok) {
                (void) release_gpu_waits(5000);
                return false;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            slender_store_fence();
            ms_host += ms_since(tp);
        }
        if (*flag < want) *flag = want;
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    commit_pending_ = false;
    if (copy_used_) {
        cudaStreamSynchronize(copy_);
        copy_used_ = false;
    }
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err);
    head_logits_materialized_ = !batch_bp_rec_;
    if (!sample_rows(S, err)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    std::vector<int> keep(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes_enqueue(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!batch_self_commits(last_rows_, S)) {   // (else the window has kept its rows)
        const cudaError_t le = cudaGraphLaunch(commit_bm_[bkey(last_rows_, S, row_base_)], cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
        (void) cudaStreamQuery(cs_);
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes_enqueue(keep, err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
#if defined(SLENDER_GPU_METAL)
    (void) keep;   // (greedy one-row windows, committed by window_run_slots)
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    return true;
#endif
    if (!commit_slot_prefixes_enqueue(keep, err)) return false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!batch_self_commits(v->last_rows_, v->last_t_)) {
            const OnDevice on_device(v->device_);
            const Clock::time_point ts = Clock::now();
            const cudaError_t se = cudaStreamSynchronize(v->cs_);
            v->ms_commit += ms_since(ts);
            if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
            v->commit_pending_ = false;
        }
    }
    return true;
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) (void) cudaFree(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) != cudaSuccess) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (cudaMemcpy(slot_bias_dev_[(size_t) slot], bias.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

// Stage all S penalty-history rows for the last batch window ONCE (O(S) build + single H2D copy into slot_hist_d_
// using a reusable pinned host buffer on CUDA/HIP).  hist_stride is 0 when no row in the window uses penalties;
// otherwise row t lives at slot_hist_d_ + t * hist_stride with the most recent tokens aligned to the tail, so each
// row's kernel reads its exact last min(penalty_last_n, hist_stride) entries.
bool Verifier::prepare_slot_history(int S, int& hist_stride, std::string& err) {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    hist_stride = 0;
    for (int t = 0; t < S; ++t) {
        const auto& sp = slot_sp_[(size_t) last_rows_[t]];
        const bool pen = sp.penalty_last_n > 0 &&
                         (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
        if (pen) hist_stride = std::max(hist_stride, std::min(sp.penalty_last_n, kSlotHistMax));
    }
    if (hist_stride == 0) return true;
    const size_t n_slots = slots_.size();
    slot_tails_ptrs_.assign(n_slots, nullptr);
    slot_tails_lens_.assign(n_slots, 0);
    for (size_t b = 0; b < n_slots && b < slot_tail_.size(); ++b) {
        slot_tails_ptrs_[b] = slot_tail_[b].data();
        slot_tails_lens_[b] = (int64_t) slot_tail_[b].size();
    }
    const size_t need = (size_t) S * (size_t) hist_stride;
    const OnDevice on_hist(device_);
    if (slot_hist_cap_ < need) {
        if (slot_hist_d_ != nullptr) { cudaFree(slot_hist_d_); slot_hist_d_ = nullptr; }
#if !defined(SLENDER_GPU_METAL)
        if (slot_hist_h_ != nullptr) { cudaFreeHost(slot_hist_h_); slot_hist_h_ = nullptr; }
#endif
        slot_hist_cap_ = 0;
        if (cudaMalloc((void**) &slot_hist_d_, need * sizeof(int32_t)) != cudaSuccess) {
            err = "verify batch: the penalty-history allocation failed";
            return false;
        }
#if !defined(SLENDER_GPU_METAL)
        if (cudaHostAlloc((void**) &slot_hist_h_, need * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            slot_hist_h_ = nullptr;
        }
#endif
        slot_hist_cap_ = need;
    }
    int32_t* host_buf = nullptr;
#if !defined(SLENDER_GPU_METAL)
    host_buf = slot_hist_h_;
#endif
    if (host_buf == nullptr) {
        slot_hist_hrows_.resize(need);
        host_buf = slot_hist_hrows_.data();
    }
    slender::kernels::slot_penalty_rows(last_rows_, last_tokens_, S, slot_tails_ptrs_.data(), slot_tails_lens_.data(),
                                       hist_stride, host_buf);
#if defined(SLENDER_GPU_METAL)
    if (cudaMemcpy(slot_hist_d_, host_buf, need * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess)
#else
    if (cudaMemcpyAsync(slot_hist_d_, host_buf, need * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess)
#endif
    {
        err = "verify batch: the penalty-history copy failed";
        return false;
    }
    return true;
}

// One batch row's draw inputs (after prepare_slot_history): 0 = the row keeps the window's argmax token (a plain
// greedy slot), 1 = draw it with `sp` (+ `hist` / `hlen`).
int Verifier::slot_row_draw(int t, int hist_stride, slender::kernels::SamplerParams& sp, const int32_t*& hist, int& hlen) const {
    constexpr int kSlotHistMax = 4096;   // serve's kPenaltyWindowCap
    sp = slot_sp_[(size_t) last_rows_[t]];
    const bool pen = sp.penalty_last_n > 0 && (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    const bool bias = sp.logit_bias != nullptr;
    hist = nullptr;
    hlen = 0;
    if ((sp.greedy || sp.temperature <= 0.0f) && !pen && !bias) return 0;   // a plain greedy slot keeps the window's argmax token untouched
    sp.counter = (uint64_t) last_pos_b_[t];   // Philox(seed, position): the solo window's draw for this position
    if (!pen) { sp.penalty_last_n = 0; return 1; }
    sp.penalty_last_n = std::min(sp.penalty_last_n, kSlotHistMax);
    hist = slot_hist_d_ + (size_t) t * (size_t) hist_stride;
    hlen = hist_stride;
    return 1;
}

bool Verifier::sample_rows(int S, std::string& err) {
#if defined(SLENDER_GPU_METAL)
    (void) S;
    err = "verify batch: sample_rows is the CUDA / HIP path";
    return false;
#else
    auto same_f32 = [](float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; };
    auto can_batch = [&](const slender::kernels::SamplerParams& a, bool a_pen, int t0,
                         const slender::kernels::SamplerParams& b, bool b_pen, int t) {
        if (a_pen != b_pen) return false;
        const bool a_greedy = a.greedy || a.temperature <= 0.0f;
        const bool b_greedy = b.greedy || b.temperature <= 0.0f;
        if (a_greedy != b_greedy) return false;
        if (a.logit_bias != b.logit_bias) return false;
        if (a_pen && (a.penalty_last_n != b.penalty_last_n || !same_f32(a.penalty_repeat, b.penalty_repeat) ||
                      !same_f32(a.penalty_freq, b.penalty_freq) || !same_f32(a.penalty_present, b.penalty_present)))
            return false;
        if (a_greedy) return true;   // greedy path ignores seed, counter, gumbel, top_k, top_p, min_p, min_keep, temperature
        return a.seed == b.seed && a.gumbel == b.gumbel && a.top_k == b.top_k && a.min_keep == b.min_keep &&
               same_f32(a.temperature, b.temperature) && same_f32(a.top_p, b.top_p) && same_f32(a.min_p, b.min_p) &&
               (uint64_t) last_pos_b_[t] == a.counter + (uint64_t) (t - t0);
    };

    int hist_stride = 0;
    if (!prepare_slot_history(S, hist_stride, err)) return false;
    bool any = false;
    for (int t = 0; t < S;) {
        slender::kernels::SamplerParams sp;
        const int32_t* hist = nullptr;
        int hlen = 0;
        if (slot_row_draw(t, hist_stride, sp, hist, hlen) == 0) { ++t; continue; }
        const bool pen = hist != nullptr;
        int n = 1;
        while (t + n < S) {
            slender::kernels::SamplerParams sp2;
            const int32_t* hist2 = nullptr;
            int hlen2 = 0;
            if (slot_row_draw(t + n, hist_stride, sp2, hist2, hlen2) == 0) break;
            if (!can_batch(sp, pen, t, sp2, hist2 != nullptr, t + n)) break;
            ++n;
        }
        if (!head_logits_materialized_ && !materialize_head_logits(S, false, err)) return false;
        slender::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, n, (int) n_vocab_, hist, hlen, sp,
                                       m_out_ + t, cs_);
        any = true;
        t += n;
    }
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
#endif
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    int rows[slender::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < slender::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err)) return false;
    cudaError_t le = cudaGraphLaunch(exec_bm_[exec_bkey(rows, S, base)], cs_);
    if (le == cudaSuccess && !batch_self_commits(rows, S))   // (else the window has kept its rows itself)
        le = cudaGraphLaunch(commit_bm_[bkey(rows, S, base)], cs_);   // right behind it: every row is kept
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        *h_flag_ = 1;
    }
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        slender_load_fence();
        if (h_gpu_handled_ != nullptr && ((const volatile uint32_t*) h_gpu_handled_)[k] != 0u) {
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
            *(volatile uint32_t*) h_flag_ = want;
            ring_now();
            b_k_.fetch_add(1, std::memory_order_release);
            continue;
        }
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot(0);
        static const bool dec_batch_early = [] {
            const char* v = std::getenv("SLENDER_DEC_BATCH");
            return v == nullptr || std::atoi(v) != 0;
        }();
        early_flag_ok_ = dec_batch_early && !device_plan_ && !remote_opt_ && k > 0;
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        early_flag_ok_ = false;
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (*(volatile uint32_t*) h_flag_ < want) *(volatile uint32_t*) h_flag_ = want;
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > std::chrono::seconds(20)) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    commit_pending_ = false;
    const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
    if (qc == cudaErrorNotReady) return 0;
    if (prof_on_) collect_profile();
    if (last_stage()) {
        head_logits_materialized_ = !batch_bp_rec_;
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: SLENDER_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_NAN_GUARD");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

namespace {
// SLENDER_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("SLENDER_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    const volatile uint32_t* f = h_nf_;
    for (int t = 0; t < T && t < slender::kernels::kVerifyMaxT; ++t)
        for (int b = 0; b < slender::kernels::kNonfiniteBlocks; ++b)
            if (f[t * slender::kernels::kNonfiniteBlocks + b] != 0) { nf_mask_ |= 1u << t; break; }
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "slender verify: SLENDER_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::materialize_head_logits(int T, bool sync, std::string& err) const {
    if (head_logits_materialized_) return true;
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL)
    (void) T; (void) sync; (void) err;
    head_logits_materialized_ = true;
    return true;
#else
    if (head_ == nullptr || !head_->loaded() || head_mixed_ == nullptr || head_logits_ == nullptr ||
        g_ == nullptr || T < 1 || T > max_t_) {
        err = "verify: cannot lazily materialize head logits";
        return false;
    }
    const OnDevice on_device(device_);
    const int N = (int) g_->n_embd;
    try {
        for (int h0 = 0; h0 < T; h0 += slender::kernels::kQ80BpMaxCols) {
            const int HT = std::min(T - h0, slender::kernels::kQ80BpMaxCols);
            float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
            if (head_->type() == 30) {
                const float* const hm = head_mixed_ + (size_t) h0 * (size_t) N;
                if (HT <= 8) {
                    slender::kernels::bf16_gemv_fp32_mmvf_multi(hm, N, static_cast<const uint16_t*>(head_->weights()),
                                                               hl, n_vocab_, N, n_vocab_, HT, cs_);
                } else {
                    slender::kernels::bf16_gemv_fp32_mmvf_cols(hm, static_cast<const uint16_t*>(head_->weights()),
                                                              hl, N, n_vocab_, HT, cs_);
                }
            } else {
                slender::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, N, HT, cs_);
                if (head_->bitplane_inplace()) {
                    slender::kernels::q80_bp_mmvq_inplace(head_->weights(), xq_, hl, N, (int) n_vocab_, HT, cs_);
                } else if (g_mmvq_il() && slender::kernels::native_mmvq_il_supported(head_->type(), HT, (int) n_vocab_)) {
                    if (HT >= 2) slender::kernels::native_q8_1_interleave(xq_, xil_, N, HT, cs_);
                    slender::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, N,
                                                    (int) n_vocab_, HT, cs_);
                } else {
                    slender::kernels::native_mmvq(head_->type(), head_->weights(), xq_, hl, N, (int) n_vocab_, HT, cs_);
                }
            }
#if defined(SLENDER_HAVE_LORA)
            if (lora_ && lora_->output_weight() && lora_h_) {
                slender::kernels::lora_add_f32(head_mixed_ + (size_t) h0 * N, *lora_->output_weight(),
                                              hl, HT, lora_h_, N, (int) n_vocab_, cs_);
            }
#endif
        }
        if (sync && cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("verify: materialize head logits sync: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("verify: materialize head logits: ") + e.what();
        return false;
    }
    head_logits_materialized_ = true;
    return true;
#endif
}

bool Verifier::copy_logits(int t, float* host) const {
#if defined(SLENDER_GPU_METAL)
    return slender::metal_engine::window_copy_logits(metal_, t, host);
#endif
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    if (!head_logits_materialized_) {
        const int T = last_t_ > 0 ? last_t_ : (t + 1);
        if (t >= T) return false;
        std::string merr;
        if (!materialize_head_logits(T, true, merr)) return false;
    }
    const OnDevice on_device(device_);
    return cudaMemcpy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}


// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", name, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    // SLENDER_SELECT_LONG: both select variants (see select_long_at): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.  Without it only [0]
    for (int sl = 0; sl < (select_long_on() ? 2 : 1); ++sl) {
        sel_long_ = sl;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        err = "verify: event create failed";
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    pl_ple_rows_.assign((size_t) slender::kernels::kVerifyMaxT * slender::kernels::PLE_N_HEADS, 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace slender::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        int32_t prev[2] = {ple_prev[0], ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, pl_ple_rows_.data() + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
            if (!ple_p2p_on_) ss.ple.table->prefetch_rows(pl_ple_rows_.data() + t * PLE_N_HEADS);
        }
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (T < 1 || T > max_t_ || T > slender::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    const int sl = select_long_on() && pos0 + T >= select_long_at() ? 1 : 0;   // the variant this window's context pays off with
    if (exec_[sl][T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    if (fl_ple_ && ple_p2p_on_ && !launch_ple_p2p(pl_ple_rows_.data(), T, err)) return false;
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    slender::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    const cudaError_t le = cudaGraphLaunch(exec_[sl][T], cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    graph_last_used_[sl][T] = ++graph_use_tick_;
    if (fl_prof_) cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_);
    if (cudaEventRecord(ev_done_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= 20000.0) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (ple_p2p_on_) {
            if (!wait_ple_p2p(err)) { (void) release_gpu_waits(5000); return false; }
        } else if (!ss.ple.table->gather_batch(pl_ple_rows_.data(), (size_t) T, h_ple_, err)) {
            (void) release_gpu_waits(5000);
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        *(volatile uint32_t*) h_flag_ = 1;
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] > 0 ? groups_[T] : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
                (void) cudaStreamQuery(cs_);
            }
            if (now - fl_since_ms_ > 20000.0) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        const Clock::time_point b = Clock::now();
        slender_load_fence();
        ms_wait += now_ms() - fl_since_ms_;
        if (h_gpu_handled_ != nullptr && ((const volatile uint32_t*) h_gpu_handled_)[fl_k_] != 0u) {
            if (fl_k_ == 0 && !gather_ple()) return -1;
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
            *(volatile uint32_t*) h_flag_ = want;
            ++fl_k_;
            fl_since_ms_ = fl_flush_ms_ = now_ms();
            continue;
        }
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        static const bool dec_batch_early = [] {
            const char* v = std::getenv("SLENDER_DEC_BATCH");
            return v == nullptr || std::atoi(v) != 0;
        }();
        early_flag_ok_ = dec_batch_early && !device_plan_ && !remote_opt_ && fl_k_ > 0;
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        early_flag_ok_ = false;
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        slender_store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        if (fl_k_ == 0 && !gather_ple()) return -1;
        if (*(volatile uint32_t*) h_flag_ < want) *(volatile uint32_t*) h_flag_ = want;
        ++fl_k_;
        ms_pool += ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; (void) cudaStreamQuery(cs_); }
        if (now - fl_since_ms_ > 20000.0) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        if (cudaStreamQuery(copy_) == cudaErrorNotReady) return false;
        copy_used_ = false;
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace slender::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    head_logits_materialized_ = !bp_head_used_[T];
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    const bool pen_active = hist_d_ != nullptr &&
                            (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f ||
                             sampling_.penalty_present != 0.0f);
    if (head_sampling_ && (sampled || pen_active || sampling_.logit_bias != nullptr)) {   // run()'s host-side sampling, Philox(seed, pos0 + t)
        if (!head_logits_materialized_ && !materialize_head_logits(T, false, err)) return false;
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: the head sampling failed";
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr) { err = "verify: pipelined commit not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q;
        while ((q = cudaEventQuery(ev_commit_)) == cudaErrorNotReady) slender_cpu_pause();
        if (q != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
    }
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    if (cudaEventRecord(ev_commit_, cs_) != cudaSuccess) { err = "verify: event record failed"; return false; }
    (void) cudaStreamQuery(cs_);
    commit_live_ = true;
    if (ple_stage())
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}

}  // namespace slender::core

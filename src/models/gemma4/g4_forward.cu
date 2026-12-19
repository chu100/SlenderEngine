// src/models/gemma4/g4_forward.cu - Gemma 4 26B-A4B (GGUF `gemma4`): the loader, the weights, the KV cache, the 30-layer
// forward and the runtime backend (MM2b-3, G1a).
//
// The forward is a port of src/gemma4/g4ref.cu, line for line: the same per-head RMS norms, the same NEOX RoPE with the
// global layers' 1e30 divisors, the same unscaled attention, the same tanh-GELU, the same router (softmax over 128,
// top-8, renormalised, times the per-expert down scale), the same three post-norms around the dense MLP's and the
// experts' sums, the layer output scale and the 30-tanh softcap.  That is G1a's whole point: gate E2 compares this
// path's logits with g4ref's and expects byte-identical, so nothing here is "the fast one" - G1b is where the tier, the
// doorbell and the graphs go, and each of those is measured as its own lane.
//
// Placement is g4ref's rule, unchanged, because the addressed expert is part of the arithmetic being compared: the dense
// weights and the KV cache first, then layer by layer the routed experts into VRAM while `reserve` stays free, the rest
// into pinned host memory (device-mapped) under a host cap.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "slender/artifact/gguf_reader.hpp"
#include "slender/models/backends.hpp"
#include "slender/runtime/backend.hpp"
#include "slender/runtime/cli.hpp"
#include "slender/runtime/driver.hpp"

#include "g4_api.hpp"
#include "g4_bp_head.hpp"
#include "g4_common.hpp"
#include "g4_cpu_experts.hpp"
#include "g4_fast.hpp"
#include "g4_kernels.hpp"
#include "g4_mtp.hpp"
#include "g4_prefill.hpp"
#include "g4_profile.hpp"
#include "g4_tier.hpp"

#if defined(SLENDER_G4_HAVE_VISION)
#include "slender/vision/encoder_cuda.hpp"
#include "slender/vision/encoder_region.hpp"
#include "slender/vision/mmproj.hpp"
#include "slender/vision/preprocess.hpp"
#endif

namespace slender::models::gemma4 {

namespace {

using gpu::W;

void ck(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "slenderengine: %s failed: %s (%s:%d)\n", what, cudaGetErrorString(e), __FILE__, line);
        std::exit(1);
    }
}
#define G4CK(x) ck((x), #x, __LINE__)

bool g4_cpu_moe_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_G4_CPU_MOE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

bool g4_bp_head_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_G4_BP_HEAD");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

/// Auto-enable SLENDER_MMQ_KQ=1 on CUDA sm_75+ before G4PrefillWorkspace / slender_kq initializes
/// (matching Qwen4 and Qwen3.6; SLENDER_MMQ_KQ=0 opts out cleanly).
void g4_enable_mmq_kq_default() {
#if !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906)
    if (std::getenv("SLENDER_MMQ_KQ") != nullptr) return;
    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (maj * 10 + min < 75) return;
#if defined(_WIN32)
    _putenv_s("SLENDER_MMQ_KQ", "1");
#else
    setenv("SLENDER_MMQ_KQ", "1", 0);
#endif
    static bool noted = false;
    if (!noted) {
        noted = true;
        std::fprintf(stderr, "slenderengine: auto-enabled SLENDER_MMQ_KQ=1 on CUDA sm_%d%d for K-quant MoE prefill "
                             "(SLENDER_MMQ_KQ=0 opts out)\n", maj, min);
    }
#endif
}

/// One dense projection in the lane the run chose: dp4a on `xq`, coalesced FP32-activation GEMV (`fp32_gemv`), or
/// the exact oracle GEMV (`g4_glue.cu::k_gemv`).
void proj(bool dense_dp4a, bool dense_fp32, const gpu::W& w, const float* x, const void* xq, float* y, float* act,
          size_t act_cap) {
    if (dense_dp4a) gpu::mmvq(w.type, w.d, xq, y, w.n_in, w.n_out, nullptr);
    else if (dense_fp32) gpu::fp32_gemv(w.type, w.d, w.row_bytes, x, y, w.n_in, w.n_out, nullptr);
    else gpu::gemv(w, x, y, nullptr, 1, 0, true, act, act_cap);
}

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!slender::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

/// The file's pages of [p, p + n) out of the working set after their copy (read-only mapping: nothing is written).
void trim(const uint8_t* p, size_t n) {
#if defined(_WIN32)
    const uintptr_t pg = 4096, a = ((uintptr_t) p + pg - 1) & ~(pg - 1), b = ((uintptr_t) p + n) & ~(pg - 1);
    if (b > a) (void) VirtualUnlock((LPVOID) a, (SIZE_T) (b - a));
#elif defined(__linux__)
    const uintptr_t pg = (uintptr_t) sysconf(_SC_PAGESIZE);
    const uintptr_t a = ((uintptr_t) p + pg - 1) & ~(pg - 1), b = ((uintptr_t) p + n) & ~(pg - 1);
    if (b > a) (void) madvise((void*) a, (size_t) (b - a), MADV_DONTNEED);
#else
    (void) p;
    (void) n;
#endif
}

std::string LN(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

float* dalloc(size_t n) {
    float* p = nullptr;
    G4CK(cudaMalloc(&p, n * 4));
    G4CK(cudaMemset(p, 0, n * 4));
    return p;
}

}  // namespace

// --------------------------------------------------------------------------------------------------------------- model

struct G4State;   // defined below (the cache, the buffers and the derived-key scratch)
struct G4Model;
/// Creates/destroys the state; defined after G4State, so the loader can hold a pointer while the type is incomplete.
G4State* new_state(const G4Model& m, const G4Opts& o, std::string& err);
void delete_state(G4State* p);
void set_state_reserve(G4State* p, size_t reserve_bytes);

struct G4Model {
    int n_layers = 0, N = 0, n_head = 0, n_expert = 0, top_k = 0, n_ff = 0, n_ff_exp = 0, n_vocab = 0;
    int window = 0, hd_full = 0, hd_swa = 0, rot_full = 0, rot_swa = 0, n_swa = 0;
    float eps = kRmsEps, base_full = 1e6f, base_swa = 1e4f, softcap = 0.f;
    std::vector<int> n_kv;
    std::vector<uint8_t> swa;
    std::vector<W> wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down, gate_up, down, gate_inp;
    std::vector<const float *> attn_norm, post_attn_norm, q_norm, k_norm, ffn_norm, post_ffw_norm, post_ffw_norm_1,
        post_ffw_norm_2, pre_ffw_norm_2, gate_inp_scale, down_scale, out_scale;
    const float* rope_freqs = nullptr;
    const float* out_norm = nullptr;
    W embd, head;
    std::map<std::string, W> t;
    std::map<std::string, const float*> f32;
    std::shared_ptr<slender::GgufModel> file;
    std::vector<void*> owned;        // device blocks this model allocated (freed with it)
    std::vector<void*> owned_host;   // pinned host blocks this model allocated (freed via cudaFreeHost)
    double gpu_gib = 0, host_gib = 0;
    int gpu_exp_layers = 0;
    /// G1b-2: the per-expert tier, when `--tier` (the default) is on.  Its arena and pinned cold set replace the
    /// whole-layer placement in `gate_up` / `down` above, so only one of the two is ever live.
    std::unique_ptr<class G4Tier> tier;
    /// Tier 2: GPU-doorbell CPU ExpertPool for cold MoE experts (declared AFTER `tier` so destroyed BEFORE `tier`).
    std::unique_ptr<G4CpuExperts> cpu_experts;
    /// Tier 2: 0-ULP FP32-activation 4+2+2 bit-plane target LM head (`0 MiB` extra weight VRAM).
    gpu::G4BpHeadWeights bp_head{};
    /// M6: Gemma 4 Assistant MTP drafter (~428.6 MiB), loaded BEFORE G4Tier::open so the tier accounts for its VRAM.
    std::unique_ptr<G4MtpDrafter> mtp;
    /// V1: Adaptive on-demand 0-MiB-at-rest vision projector staged in pinned host RAM (`mmproj-F16.gguf`).
    bool vision_enabled = false;
    int32_t image_token_id = 258880;   // Gemma 4 `<|image|>`
    int vision_budget = 280;           // default Gemma 4 soft-token budget per image
#if defined(SLENDER_G4_HAVE_VISION)
    std::unique_ptr<slender::vision::CudaEncoder> vision_enc;
#endif
    std::vector<int> gu_type, d_type;
    std::vector<size_t> exp_bytes;

    int hd(int l) const { return swa[(size_t) l] ? hd_swa : hd_full; }
    G4Rope rope(int l) const {
        G4Rope r;
        const bool s = swa[(size_t) l] != 0;
        r.n_rot = s ? rot_swa : rot_full;
        r.base = s ? base_swa : base_full;
        r.factor = s ? nullptr : rope_freqs;
        r.n_factor = s ? 0 : rot_full / 2;
        return r;
    }
    const W& Wt(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "slenderengine: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    const W* Wopt(const std::string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "slenderengine: missing vector %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    bool load(const std::string& path, const G4Opts& o, std::string& err, G4State** out_state);
    ~G4Model() {
#if defined(SLENDER_G4_HAVE_VISION)
        vision_enc.reset();
#endif
        cpu_experts.reset();
        gpu::bp422_weights_free(bp_head);
        for (void* p : owned) cudaFree(p);
        for (void* p : owned_host) cudaFreeHost(p);
    }
};

bool G4Model::load(const std::string& path, const G4Opts& o, std::string& err, G4State** out_state) {
    const auto t0 = std::chrono::steady_clock::now();
    g4_enable_mmq_kq_default();
    std::fprintf(stderr, "slenderengine: opening %s\n", path.c_str());
    file = std::make_shared<slender::GgufModel>(slender::GgufModel::open(path));
    std::fprintf(stderr, "slenderengine: metadata parsed\n");
    const slender::GgufModel& gm = *file;
    const slender::GgufFile& meta = gm.meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "gemma4") {
        err = "this path is for Gemma 4 (gemma4) files only";
        return false;
    }
    const std::string p = "gemma4.";
    auto num = [&](const char* k, double dflt) {
        const slender::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    n_layers = (int) num("block_count", 0);
    N = (int) num("embedding_length", 0);
    n_head = (int) num("attention.head_count", 0);
    n_expert = (int) num("expert_count", 0);
    top_k = (int) num("expert_used_count", 0);
    n_ff = (int) num("feed_forward_length", 0);
    n_ff_exp = (int) num("expert_feed_forward_length", 0);
    window = (int) num("attention.sliding_window", 0);
    hd_full = (int) num("attention.key_length", 0);
    hd_swa = (int) num("attention.key_length_swa", 0);
    rot_full = (int) num("rope.dimension_count", hd_full);
    rot_swa = (int) num("rope.dimension_count_swa", hd_swa);
    base_full = (float) num("rope.freq_base", 1e6);
    base_swa = (float) num("rope.freq_base_swa", 1e4);
    eps = (float) num("attention.layer_norm_rms_epsilon", kRmsEps);
    softcap = (float) num("final_logit_softcapping", 0);
    if (num("embedding_length_per_layer_input", 0) != 0 || num("attention.shared_kv_layers", 0) != 0) {
        err = "per-layer embeddings or shared-KV layers (the E2B / E4B models) are not in this path";
        return false;
    }
    if (const slender::MetaValue* v = meta.get("tokenizer.ggml.tokens")) n_vocab = (int) v->count;
    if (const slender::MetaValue* v = meta.get("tokenizer.ggml.image_token_id"); v && v->is_num()) {
        image_token_id = (int32_t) v->num();
    } else if (const slender::MetaValue* v2 = meta.get("gemma4.image_token_id"); v2 && v2->is_num()) {
        image_token_id = (int32_t) v2->num();
    }
    vision_enabled = o.vision_enabled || !o.mmproj_path.empty();
    vision_budget = o.vision_budget > 0 ? o.vision_budget : 280;

    auto arr = [&](const char* k, int n, std::vector<int>& out) {
        const slender::MetaValue* v = meta.get(p + k);
        if (!v) return false;
        out.assign((size_t) n, 0);
        if (v->type == slender::MetaType::ARRAY) {
            if ((int) v->items.size() < n) return false;
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
        } else
            for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
        return true;
    };
    std::vector<int> pat;
    if (!arr("attention.head_count_kv", n_layers, n_kv) || !arr("attention.sliding_window_pattern", n_layers, pat)) {
        err = "gemma4: attention.head_count_kv / sliding_window_pattern missing";
        return false;
    }
    swa.assign((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        swa[(size_t) l] = pat[(size_t) l] != 0;
        n_swa += swa[(size_t) l] ? 1 : 0;
    }
    if (n_layers <= 0 || N <= 0 || N % 256 || hd_full > kMaxHead || hd_swa > kMaxHead || n_expert <= 0 ||
        n_expert > kMaxExperts || top_k <= 0 || top_k > kMaxTopK || n_vocab <= 0 || window <= 0) {
        err = "a geometry this path does not take";
        return false;
    }

    std::fprintf(stderr, "slenderengine: geometry ok (N %d, layers %d, experts %d)\n", N, n_layers, n_expert);
    // pass 1: everything but the routed experts, on the GPU
    uint64_t bytes = 0;
    auto is_exp = [](const slender::TensorInfo& ti) { return ti.shape.size() == 3; };
    bool has_output_weight = false;
    for (size_t sh = 0; sh < gm.size(); ++sh)
        for (const slender::TensorInfo& ti : gm.shard(sh).tensors())
            if (ti.name == "output.weight") has_output_weight = true;
    const bool want_bp_head = o.fast_dense_fp32 && !o.fast && !o.capture_layers && g4_bp_head_enabled();
    const std::string bp_target_name = has_output_weight ? "output.weight" : "token_embd.weight";
    for (size_t sh = 0; sh < gm.size(); ++sh) {
        const slender::GgufFile& f = gm.shard(sh);
        for (const slender::TensorInfo& ti : f.tensors()) {
            if (is_exp(ti)) continue;
            const uint64_t nb = slender::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            if (ti.shape.size() == 1) {
                if (ti.type != gpu::T_F32) {
                    err = ti.name + ": a 1-D tensor of type " + ti.type_name();
                    return false;
                }
                float* d = nullptr;
                G4CK(cudaMalloc(&d, nb));
                G4CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                f32[ti.name] = d;
                owned.push_back(d);
            } else {
                W w;
                w.type = (int) ti.type;
                w.n_in = (int) ti.shape[0];
                w.n_out = (int) ti.shape[1];
                w.row_bytes = row_bytes_of(w.type, w.n_in);
                uint8_t* d = nullptr;
                G4CK(cudaMalloc(&d, nb));
                if (want_bp_head && ti.name == bp_target_name && w.type == gpu::T_Q8_0 &&
                    gpu::bp422_pack_from_host(src, d, w.n_in, w.n_out, bp_head)) {
                    w.type = gpu::T_Q8_0_BP422;
                    std::fprintf(stderr,
                                 "slenderengine: packed %s in-place into 6+2 FP32 bit-planes (0 MiB extra weight VRAM, "
                                 "%.2f MiB rho2; SLENDER_G4_BP_HEAD=0 opts out)\n",
                                 ti.name.c_str(), (double) w.n_out * 2.0 / 1048576.0);
                } else {
                    G4CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                }
                w.d = d;
                t[ti.name] = w;
                owned.push_back(d);
            }
            trim(src, nb);
            bytes += nb;
        }
    }
    // the per-layer views the forward reads
    auto resize_all = [&](auto& v) { v.resize((size_t) n_layers); };
    resize_all(wq); resize_all(wk); resize_all(wv); resize_all(wo);
    resize_all(ffn_gate); resize_all(ffn_up); resize_all(ffn_down); resize_all(gate_up); resize_all(down);
    resize_all(gate_inp);
    resize_all(attn_norm); resize_all(post_attn_norm); resize_all(q_norm); resize_all(k_norm); resize_all(ffn_norm);
    resize_all(post_ffw_norm); resize_all(post_ffw_norm_1); resize_all(post_ffw_norm_2); resize_all(pre_ffw_norm_2);
    resize_all(gate_inp_scale); resize_all(down_scale); resize_all(out_scale);
    std::vector<const uint8_t*> blob((size_t) n_layers, nullptr);
    std::vector<size_t> stride((size_t) n_layers, 0), gu_pad_v((size_t) n_layers, 0);
    for (int l = 0; l < n_layers; ++l) {
        wq[(size_t) l] = Wt(LN(l, "attn_q.weight"));
        wk[(size_t) l] = Wt(LN(l, "attn_k.weight"));
        const W* v = Wopt(LN(l, "attn_v.weight"));
        wv[(size_t) l] = v ? *v : W{};
        wo[(size_t) l] = Wt(LN(l, "attn_output.weight"));
        ffn_gate[(size_t) l] = Wt(LN(l, "ffn_gate.weight"));
        ffn_up[(size_t) l] = Wt(LN(l, "ffn_up.weight"));
        ffn_down[(size_t) l] = Wt(LN(l, "ffn_down.weight"));
        gate_inp[(size_t) l] = Wt(LN(l, "ffn_gate_inp.weight"));
        attn_norm[(size_t) l] = F(LN(l, "attn_norm.weight"));
        post_attn_norm[(size_t) l] = F(LN(l, "post_attention_norm.weight"));
        q_norm[(size_t) l] = F(LN(l, "attn_q_norm.weight"));
        k_norm[(size_t) l] = F(LN(l, "attn_k_norm.weight"));
        ffn_norm[(size_t) l] = F(LN(l, "ffn_norm.weight"));
        post_ffw_norm[(size_t) l] = F(LN(l, "post_ffw_norm.weight"));
        post_ffw_norm_1[(size_t) l] = F(LN(l, "post_ffw_norm_1.weight"));
        post_ffw_norm_2[(size_t) l] = F(LN(l, "post_ffw_norm_2.weight"));
        pre_ffw_norm_2[(size_t) l] = F(LN(l, "pre_ffw_norm_2.weight"));
        gate_inp_scale[(size_t) l] = F(LN(l, "ffn_gate_inp.scale"));
        down_scale[(size_t) l] = F(LN(l, "ffn_down_exps.scale"));
        out_scale[(size_t) l] = F(LN(l, "layer_output_scale.weight"));
    }
    rope_freqs = F("rope_freqs.weight");
    out_norm = F("output_norm.weight");
    embd = Wt("token_embd.weight");
    head = Wopt("output.weight") ? *Wopt("output.weight") : embd;   // tied

    std::fprintf(stderr, "slenderengine: dense set on the GPU, %.2f GiB\n", (double) bytes / (1 << 30));
    // The state first: the KV cache is sized by the context and is the largest single allocation after the dense set, so
    // placing experts before it would spend the reserve the placement rule is supposed to keep.  (The state's type is
    // complete only below, so this is a function call.)
    G4State* state = new_state(*this, o, err);
    if (!state) return false;
    std::unique_ptr<G4State, void (*)(G4State*)> state_guard(state, &delete_state);

    // M6: Load G4MtpDrafter (~428.6 MiB Q8_0, or ~215 MiB with Q4_0 auto-ON on <=16 GiB) BEFORE cudaMemGetInfo /
    // G4Tier::open so G4Tier accounts for its exact VRAM (saving ~213 MiB = +66 extra VRAM expert slots on 12 GB!).
    if (!o.mtp_path.empty()) {
        G4MtpQ4Mode q4m = G4MtpQ4Mode::Auto;
        if (o.mtp_q4 == "all" || o.mtp_q4 == "1") q4m = G4MtpQ4Mode::All;
        else if (o.mtp_q4 == "proj") q4m = G4MtpQ4Mode::Proj;
        else if (o.mtp_q4 == "head") q4m = G4MtpQ4Mode::Head;
        else if (o.mtp_q4 == "off" || o.mtp_q4 == "none" || o.mtp_q4 == "0") q4m = G4MtpQ4Mode::Off;
        auto drafter = std::make_unique<G4MtpDrafter>();
        if (!drafter->load(o.mtp_path, N, n_vocab, err, q4m)) {
            return false;
        }
        std::fprintf(stderr, "slenderengine: mtp drafter loaded from %s (%.1f MiB VRAM%s, draft_n=%d, pmin=%.2f)\n",
                     o.mtp_path.c_str(), (double) drafter->vram_bytes() / (1 << 20),
                     drafter->q4_active() ? ", Q4_0" : "",
                     std::clamp(o.draft_n, 1, 7), o.draft_pmin);
        mtp = std::move(drafter);
    }

    // pass 2: the routed experts.  Two placements, and only one of them is ever live:
    //
    //  * `--tier` (default, G1b-2): one arena slot per RESIDENT expert and one pinned, device-mapped copy of every COLD
    //    expert - a partition, not a cache.  `h` comes from both budgets (g4_profile.hpp); a decode step then reads
    //    8 picks a layer instead of a whole layer's worth.
    //  * the older whole-layer rule (g1b): a layer's experts into VRAM while `reserve` stays free, else the whole layer
    //    to pinned host memory.  Kept because it is the exact lane's placement and the tier is measured against it.
    std::vector<size_t> gu_pad_v2((size_t) n_layers, 0);
    gu_type.assign((size_t) n_layers, -1);
    d_type.assign((size_t) n_layers, -1);
    exp_bytes.assign((size_t) n_layers, 0);
    {
        // The per-layer geometry first, because the tier's budgets need every layer's expert size before it can size h.
        std::vector<size_t> gu_row((size_t) n_layers, 0), d_row((size_t) n_layers, 0);
        for (int l = 0; l < n_layers; ++l) {
            const slender::TensorInfo* tgu_ti = nullptr;
            const slender::TensorInfo* tdn_ti = nullptr;
            for (size_t sh = 0; sh < gm.size(); ++sh)
                for (const slender::TensorInfo& ti : gm.shard(sh).tensors()) {
                    if (ti.name == LN(l, "ffn_gate_up_exps.weight")) tgu_ti = &ti;
                    if (ti.name == LN(l, "ffn_down_exps.weight")) tdn_ti = &ti;
                }
            if (!tgu_ti || !tdn_ti) {
                err = LN(l, "ffn_gate_up_exps / ffn_down_exps missing");
                return false;
            }
            gu_type[(size_t) l] = (int) tgu_ti->type;
            d_type[(size_t) l] = (int) tdn_ti->type;
            gu_row[(size_t) l] = row_bytes_of((int) tgu_ti->type, N);
            d_row[(size_t) l] = row_bytes_of((int) tdn_ti->type, n_ff_exp);
            const size_t align = 256;
            // The gate_up tensor is the FUSED [gate | up] matrix: 2 * n_ff_exp rows, so one expert's slice is
            // 2 * n_ff_exp rows of `gu_row` bytes - the `n_ff_exp` rows of each half.  (Using n_ff_exp here halves the
            // slot, and `down.d` then lands inside the gate rows.)
            const size_t gu_pad = (gu_row[(size_t) l] * (size_t) (2 * n_ff_exp) + align - 1) / align * align;
            const size_t st = (gu_pad + d_row[(size_t) l] * (size_t) N + align - 1) / align * align;
            gu_pad_v2[(size_t) l] = gu_pad;
            exp_bytes[(size_t) l] = st;
        }
    }
    // Resolve auto --host-cap (base + emergency ceiling) for logging and the non-tier path; the tier path receives
    // `o.host_cap_gib` directly so `g4_plan_tier` distinguishes auto (<= 0.0, relaxable up to ceiling) from explicit.
    double host_cap_gib = o.host_cap_gib;
    double host_cap_ceiling_gib = o.host_cap_gib;
    double host_avail_gib = 0.0;
    bool host_cap_relaxed_nontier = false;
    if (o.host_cap_gib <= 0.0) {
        double host_total_gib = 0.0;
        g4_query_host_memory_gib(host_total_gib, host_avail_gib);
        host_cap_gib = g4_compute_auto_host_cap_gib(host_total_gib, host_avail_gib);
        host_cap_ceiling_gib = g4_compute_auto_host_cap_ceiling_gib(host_total_gib, host_avail_gib);
        if (host_avail_gib > 0.0) {
            std::fprintf(stderr, "slenderengine: auto --host-cap %.2f GiB (ceiling %.2f GiB; %.2f GiB RAM available)\n",
                         host_cap_gib, host_cap_ceiling_gib, host_avail_gib);
        } else {
            std::fprintf(stderr, "slenderengine: auto --host-cap %.2f GiB\n", host_cap_gib);
        }
    }
    // The plan's `h`, from VRAM free right now (dense set + state + cache + MTP are already allocated) and the pinned cap.
    // On Windows WDDM, clamp against DXGI local VRAM headroom and use a lean post-DXGI reserve unless --reserve-mib was
    // explicitly specified (reclaiming ~448 MiB on 12 GB WDDM GPUs without risking WDDM paging).
    size_t tot0 = 0;
    bool dxgi_clamped = false;
    const size_t fr0 = g4_effective_vram_free(&tot0, &dxgi_clamped);
    size_t eff_reserve = o.reserve_bytes;
    if (!o.reserve_explicit) {
#if defined(_WIN32)
        if (dxgi_clamped) {
            eff_reserve = (tot0 <= (size_t) 13 * (1ull << 30)) ? ((size_t) 576 << 20) : ((size_t) 768 << 20);
        }
#else
        if (tot0 > 0 && tot0 <= (size_t) 13 * (1ull << 30)) {
            eff_reserve = (size_t) 640 << 20;
        }
#endif
    }
    set_state_reserve(state, eff_reserve);
    // The staging the tier must leave room for: enough for one layer's cold picks, which is what a step ever stages.
    // `bench_staging_bytes` is the plan's prompt-staging figure; the OPEN's own buffer is sized by g4_tier.
    const size_t staging = o.bench_staging_bytes;
    if (o.tier) {
        // Auto-probe shipped default routing profile when --profile is omitted; "--profile none" forces by-layer.
        std::string resolved_profile = o.profile;
        if (resolved_profile.empty()) {
            resolved_profile = g4_find_default_profile();
            if (!resolved_profile.empty()) {
                std::fprintf(stderr, "slenderengine: auto-loaded default routing profile: %s\n", resolved_profile.c_str());
            } else {
                resolved_profile = "none";
            }
        }
        // The plan sizes h (+ optional ~10% SLRU tail) from both budgets, but the allocator's real charge moves with
        // the exact allocation, so the tier MEASURES the free VRAM after it is up and asks to be re-opened smaller if
        // the reserve floor was missed.  Each attempt is a load-time cost, not a per-token one.
        int want_h = o.tier_h;
        size_t vram_budget = fr0;
        for (int attempt = 0; attempt < 8; ++attempt) {
            auto t = std::make_unique<G4Tier>();
            if (!t->open(n_layers, n_expert, n_ff_exp, gu_type, d_type, exp_bytes, vram_budget, eff_reserve,
                         staging, o.host_cap_gib, want_h, resolved_profile, err, o.slru)) {
                err = "slenderengine: the expert tier did not open: " + err;
                return false;
            }
            if (t->shortfall_mib() == 0) {
                tier = std::move(t);
                break;
            }
            const size_t shrink_b = t->shrink_mib() << 20;
            const size_t per = (std::max)(exp_bytes.empty() ? (size_t) 4 : (size_t) (exp_bytes[0] >> 20), (size_t) 1);
            const int drop = (int) ((t->shrink_mib() + per - 1) / per);
            const int before = t->h();
            const int next = before - drop;
            std::fprintf(stderr,
                         "slenderengine: tier: %zu MiB short of the %zu MiB reserve at h %d; re-opening with -%zu MiB budget "
                         "(~%d fewer experts)\n",
                         t->shortfall_mib(), eff_reserve >> 20, before, t->shrink_mib(), drop);
            if (shrink_b >= vram_budget || vram_budget - shrink_b <= eff_reserve || (want_h > 0 && next <= 0)) {
                err = "slenderengine: the tier could not fit the reserve floor even at h = 1";
                return false;
            }
            vram_budget -= shrink_b;
            if (want_h > 0) want_h = next;
            tier.reset();   // frees the arena and the pinned set before the next attempt
        }
        if (!tier) {
            err = "slenderengine: the tier did not converge on a placement that keeps the reserve";
            return false;
        }
        std::fprintf(stderr, "slenderengine: %s\n", tier->line().c_str());
    }
    for (int l = 0; l < n_layers; ++l) {
        std::vector<std::pair<const slender::TensorInfo*, size_t>> ex;
        for (size_t sh = 0; sh < gm.size(); ++sh)
            for (const slender::TensorInfo& ti : gm.shard(sh).tensors())
                if (is_exp(ti) && ti.name.rfind(LN(l, ""), 0) == 0) ex.emplace_back(&ti, sh);
        size_t fr = 0, tot = 0;
        G4CK(cudaMemGetInfo(&fr, &tot));
        const slender::TensorInfo* tgu_ti = nullptr;
        const slender::TensorInfo* tdn_ti = nullptr;
        size_t sgu = 0, sdn = 0;
        for (const auto& [ti, sh] : ex) {
            if (ti->name == LN(l, "ffn_gate_up_exps.weight")) { tgu_ti = ti; sgu = sh; }
            if (ti->name == LN(l, "ffn_down_exps.weight")) { tdn_ti = ti; sdn = sh; }
        }
        const size_t gu_e = slender::tensor_payload_bytes(*tgu_ti) / (size_t) n_expert;
        const size_t dn_e = slender::tensor_payload_bytes(*tdn_ti) / (size_t) n_expert;
        const size_t gu_pad = gu_pad_v2[(size_t) l];
        const size_t st = exp_bytes[(size_t) l];
        const size_t total = st * (size_t) n_expert + 4096;
        const int tgu = (int) tgu_ti->type, tdn = (int) tdn_ti->type;
        const uint8_t* src_gu = gm.shard(sgu).tensor_data(*tgu_ti);
        const uint8_t* src_dn = gm.shard(sdn).tensor_data(*tdn_ti);
        if (tier) {
            // ---- the tier's placement: every expert to its own home, one copy, its slot's exact bytes.
            //
            // The byte layout is the one `native_expert_layout` describes (gate rows, then up rows, then down rows), which
            // is what the grouped kernel reads: `gu_pad` here must be `n_ff_exp` Q4_K rows' worth (the GATE half only),
            // and `up` starts there.  The blob's allocated stride `st` is that padded pair plus the down rows.
            std::vector<uint8_t> b(st * (size_t) n_expert, 0);
            for (int e = 0; e < n_expert; ++e) {
                // The file stores gate and up FUSED: one row block of 2*n_ff_exp rows is NOT what the file has, it has
                // `ffn_gate_up_exps` as a fused [gate | up] matrix of 2*n_ff_exp rows?  No: it has n_ff_exp rows of gate
                // and n_ff_exp of up, interleaved as gate rows then up rows within one expert.  The grouped kernel's
                // `up_off` is `n_ff_exp * gu_row`, so the file's slice maps straight across.
                std::memcpy(b.data() + (size_t) e * st, src_gu + (size_t) e * gu_e, gu_e);
                std::memcpy(b.data() + (size_t) e * st + gu_pad, src_dn + (size_t) e * dn_e, dn_e);
            }
            trim(src_gu, gu_e * (size_t) n_expert);
            trim(src_dn, dn_e * (size_t) n_expert);
            for (int e = 0; e < n_expert; ++e) {
                const G4TierSlot& s = tier->slot(l, e);
                if (s.dev) {
                    // resident: the arena slot, its own layer's size (layer 29 is 4.14 MiB, the rest 3.55)
                    G4CK(cudaMemcpy((void*) s.dev, b.data() + (size_t) e * st, st, cudaMemcpyHostToDevice));
                    bytes += st;
                } else {
                    // cold: the pinned, device-mapped copy the step DMAs from
                    std::memcpy((void*) s.host, b.data() + (size_t) e * st, st);
                    host_gib += (double) st / (1 << 30);
                }
            }
            // The whole-layer views below are NOT what a tier run uses (a tier always goes through the grouped expert
            // path with each entry's own blob), but they must still point somewhere valid for the non-tier code that
            // reads them.  `slot(l, 0)` may be COLD, whose `dev` is null: use the layer's first RESIDENT slot instead,
            // and fall back to the pinned host mapping when the layer has none.
            const uint8_t* any_dev = nullptr;
            for (int e = 0; e < n_expert && !any_dev; ++e)
                if (tier->slot(l, e).dev) any_dev = tier->slot(l, e).dev;
            if (!any_dev) {
                // no resident expert of this layer: the whole-layer views have no VRAM home.  Point them at the pinned
                // copy's DEVICE mapping - g4_tier keeps the host block mapped, but not its device address, so use the
                // layer's own pinned block start.
                any_dev = tier->pinned_dev(l);
            }
            blob[(size_t) l] = any_dev;
            stride[(size_t) l] = st;
            gu_pad_v[(size_t) l] = gu_pad;
            gate_up[(size_t) l] = W{any_dev, tgu, N, 2 * n_ff_exp, row_bytes_of(tgu, N), st};
            down[(size_t) l] = W{any_dev + gu_pad, tdn, n_ff_exp, N, row_bytes_of(tdn, n_ff_exp), st};
            continue;
        }
        // `reserve` bytes must still be free AFTER this layer's blob lands, so a layer is only taken while the free
        // number minus its allocated blob keeps the floor.
        const size_t fr_eff = g4_effective_vram_free(nullptr, nullptr);
        const bool on_card = o.gpu_exp_layers >= 0 ? l < o.gpu_exp_layers
                                                   : fr_eff > total + eff_reserve && fr_eff - total > eff_reserve;
        const double next_host_gib = host_gib + (double) total / (double) (1 << 30);
        if (!on_card && next_host_gib > host_cap_gib) {
            if (o.host_cap_gib <= 0.0 && next_host_gib <= host_cap_ceiling_gib) {
                if (!host_cap_relaxed_nontier) {
                    host_cap_relaxed_nontier = true;
                    const double unpinned_gib = (std::max)(0.0, host_avail_gib - next_host_gib);
                    std::fprintf(stderr,
                                 "slenderengine: warning: relaxed auto --host-cap from %.2f GiB up to %.2f GiB ceiling "
                                 "(~%.2f GiB of %.2f GiB available RAM stays unpinned; pass --host-cap to override)\n",
                                 host_cap_gib, host_cap_ceiling_gib, unpinned_gib, host_avail_gib);
                }
                host_cap_gib = host_cap_ceiling_gib;
            } else {
                char b[256];
                std::snprintf(b, sizeof b,
                              "layer %d's experts would take the pinned host copy past --host-cap %.1f GiB (%.2f GiB used)",
                              l, host_cap_gib, host_gib);
                err = b;
                return false;
            }
        }
        std::vector<uint8_t> b(total, 0);
        for (int e = 0; e < n_expert; ++e) {
            std::memcpy(b.data() + (size_t) e * st, src_gu + (size_t) e * gu_e, gu_e);
            std::memcpy(b.data() + (size_t) e * st + gu_pad, src_dn + (size_t) e * dn_e, dn_e);
        }
        trim(src_gu, gu_e * (size_t) n_expert);
        trim(src_dn, dn_e * (size_t) n_expert);
        uint8_t* d = nullptr;
        if (on_card) {
            G4CK(cudaMalloc(&d, total));
            G4CK(cudaMemcpy(d, b.data(), total, cudaMemcpyHostToDevice));
            owned.push_back(d);
            bytes += total;
            ++gpu_exp_layers;
        } else {
            uint8_t* hp = nullptr;
            G4CK(cudaHostAlloc((void**) &hp, total, cudaHostAllocMapped));
            std::memcpy(hp, b.data(), total);
            G4CK(cudaHostGetDevicePointer((void**) &d, hp, 0));
            owned_host.push_back(hp);
            host_gib += (double) total / (1 << 30);
        }
        blob[(size_t) l] = d;
        stride[(size_t) l] = st;
        gu_pad_v[(size_t) l] = gu_pad;
        gate_up[(size_t) l] = W{d, tgu, N, 2 * n_ff_exp, row_bytes_of(tgu, N), st};
        down[(size_t) l] = W{d + gu_pad, tdn, n_ff_exp, N, row_bytes_of(tdn, n_ff_exp), st};
    }
    if (tier) {
        gpu_exp_layers = -1;   // a tier is not "layers on the card": the slot count is what bounds it
        if (tier->plan().cold > 0 && o.fast_dense_fp32 && !o.fast && !o.capture_layers && g4_cpu_moe_enabled()) {
            auto ce = std::make_unique<G4CpuExperts>();
            std::string ce_err;
            const int max_t = !o.mtp_path.empty() ? gpu::kMaxVerify : 1;
            if (ce->init(*tier, n_layers, n_expert, top_k, N, n_ff_exp, max_t, gu_type, d_type, gu_pad_v2, exp_bytes,
                         ce_err)) {
                std::fprintf(stderr, "slenderengine: cpu cold experts enabled via GPU doorbell (%s; SLENDER_G4_CPU_MOE=0 opts out)\n",
                             ce->placement_line().c_str());
                cpu_experts = std::move(ce);
                if (tier->slru_slots() > 0) {
                    const char* af_env = std::getenv("SLENDER_G4_ADAPT_FETCH");
                    if (!af_env || af_env[0] == '\0') af_env = std::getenv("SLENDER_G4_ADAPT_FETCH");
                    const bool af_on = !o.deterministic && !(af_env && af_env[0] == '0' && af_env[1] == '\0');
                    if (af_on) {
                        std::fprintf(stderr,
                                     "slenderengine: g4 3-way decode overlap active (ADAPT_FETCH=2: copy_stream SLRU "
                                     "fetches overlapped with GPU hits + CPU GeGLU misses; SLENDER_G4_ADAPT_FETCH=0 or "
                                     "--deterministic opts out)\n");
                    }
                }
            } else {
                std::fprintf(stderr, "slenderengine: cpu cold experts unavailable (%s); using PCIe DMA staging fallback\n",
                             ce_err.c_str());
            }
        }
    }
    // V1: Stage Gemma 4 vision projector (`mmproj-F16.gguf`) once into pinned host RAM (0 MiB VRAM at rest!).
    // `vis->create(...)` is deferred until the first raw image arrives, so text-only turns incur 0.0 MiB VRAM delta
    // and G4Tier retains 100% of static-core and SLRU expert slots.
    if (!o.mmproj_path.empty()) {
#if defined(SLENDER_G4_HAVE_VISION)
        auto enc = std::make_unique<slender::vision::CudaEncoder>();
        if (slender::vision::lazy_vision_enabled()) {
            int vdev = 0;
            (void) cudaGetDevice(&vdev);
            if (!enc->prepare_lazy(o.mmproj_path, "gemma4v", N, true, vdev, err)) {
                err = "slenderengine: mmproj prepare failed (" + o.mmproj_path + "): " + err;
                return false;
            }
            std::fprintf(stderr,
                         "slenderengine: vision projector validated from %s (%.1f MiB deferred staging, 0 MiB VRAM at rest, "
                         "patch=%d, pool=%dx%d, budget=%d)\n",
                         o.mmproj_path.c_str(), (double) enc->weights_bytes() / (1024.0 * 1024.0),
                         enc->hp().patch, enc->hp().merge, enc->hp().merge, vision_budget);
        } else {
            slender::vision::Mmproj mp;
            if (!mp.open(o.mmproj_path, err, "gemma4v")) {
                err = "slenderengine: mmproj open failed (" + o.mmproj_path + "): " + err;
                return false;
            }
            if (mp.hp().proj != N) {
                err = "slenderengine: mmproj projection width (" + std::to_string(mp.hp().proj) +
                      ") differs from Gemma 4 embedding width (" + std::to_string(N) + ")";
                return false;
            }
            if (!enc->stage(mp, true, err)) {
                err = "slenderengine: mmproj stage failed: " + err;
                return false;
            }
            const int vp = mp.hp().patch;
            const int vm = mp.hp().merge;
            mp.release();
            std::fprintf(stderr,
                         "slenderengine: vision projector staged from %s (%.1f MiB %s host RAM, 0 MiB VRAM at rest, patch=%d, "
                         "pool=%dx%d, budget=%d)\n",
                         o.mmproj_path.c_str(), (double) enc->weights_bytes() / (1024.0 * 1024.0),
                         enc->is_pinned() ? "pinned" : "pageable", vp, vm, vm, vision_budget);
        }
        vision_enc = std::move(enc);
        vision_enabled = true;
#else
        err = "slenderengine: --mmproj requires CUDA build with slender_vision";
        return false;
#endif
    }
    gpu_gib = (double) bytes / (1 << 30);
    *out_state = state_guard.release();
    std::fprintf(stderr,
                 "slenderengine: %s: Gemma 4 26B-A4B, %d layers (%d sliding, window %d; %d global), %d experts top %d, width %d, "
                 "%.2f GiB on the GPU (experts of %d layers), %.2f GiB of experts in pinned host memory, %.1f s\n",
                 path.c_str(), n_layers, n_swa, window, n_layers - n_swa, n_expert, top_k, N, gpu_gib, gpu_exp_layers,
                 host_gib, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    return true;
}

// ---------------------------------------------------------------------------------------------------------- the state

struct G4State {
    const G4Model* m = nullptr;
    int ctx = 4096, pos = 0;
    int attn = 3;   // 0 exact, 1 split, 2 mma, 3 M3 Split-K FlashDecoding
    bool keqv_cells = false;   // the global layers: one cell per position (V stored, K derived per read)
    bool dense_dp4a = false;   // o.fast: dp4a for dense GEMVs + head
    bool dense_fp32 = false;   // !o.fast && o.fast_dense_fp32: coalesced FP32-activation GEMV for dense, router, head
    bool dev_router = false;   // the router's top-k on the device
    bool use_graph_opt = true; // M2: capture full decode step into bucketed CUDA Graphs
    bool batch_prefill = true; // M5: chunked batched prefill
    bool capture_layers = false;
    bool last_on_stream = false;
    bool has_gpu_argmax = false;
    size_t reserve_bytes = (size_t) 1024 << 20;
    G4PrefillWorkspace prefill_ws;
    // ---- M6: multi-token verify window + MTP drafter state + lossless suffix booster
    int verify_cap = 1;
    int draft_n = 4;
    float draft_pmin = 0.25f;
    int last_swa = -1;
    int last_full = -1;
    int last_verify_row = 0;
    float* d_tap = nullptr;          // target's post-out_norm hidden state [N] at pos - 1
    int32_t* d_vtoks = nullptr;      // device token ids [verify_cap] for multi-token verify
    int32_t* h_vtoks = nullptr;      // pinned host token ids [verify_cap]
    std::vector<int32_t> history;    // committed token history [0..pos-1] for lossless suffix booster
    long long spec_rounds = 0;
    long long spec_drafted = 0;
    long long spec_accepted = 0;
    // ---- M2/M3: dedicated non-blocking stream, device step args, GPU argmax scratch, FlashDecoding partial scratch,
    //      2-table RoPE lookup tables, and bucketed CUDA Graphs (up to 256K ctx for attn == 3)
    static constexpr int kArgsRing = 16384;
    static constexpr int kNumBuckets = 12;
    static constexpr int kPromoteFillPeriod = 8;    // fast cold-start fill while empty SLRU slots remain
    static constexpr int kPromotePeriod = 32;       // steady-state cadence once SLRU is full (no per-round stall)
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_router_done = nullptr;
    cudaEvent_t ev_dma_done = nullptr;
    cudaEvent_t ev_step_done = nullptr;
    bool step_ev_recorded = false;
    bool deterministic = false;
    int adapt_fetch_mode = 0;            // ADAPT_FETCH=2: 3-way overlapped copy_stream SLRU fetch (0 when --deterministic or opt-out)
    int adapt_window_steps = 0;
    std::vector<G4ColdCand> adapt_cands;
    int32_t* h_ids_pin = nullptr;        // pinned router pick readback (verify_cap * kMaxTopK * 4 B)
    uint64_t* h_eptr_pin = nullptr;      // pinned expert pointer table (verify_cap * kMaxTopK * 8 B)
    double rolling_rho = 1.0;            // M4 rolling hit-rate tracker (Fast Path A >= 0.94 vs Fast Path B < 0.94)
    bool rho_inited = false;
    bool has_rho_sample = false;
    int steps_since_promote = 0;
    G4StepArgs* h_args = nullptr;
    G4StepArgs* d_args = nullptr;
    int args_idx = 0;
    float* d_blk_val = nullptr;
    int32_t* d_blk_idx = nullptr;
    int32_t* d_argmax = nullptr;
    int32_t* h_argmax = nullptr;
    // Lazy-allocated GPU top-K buffers for sampled decode (`Session::topk`, ~1 MiB total)
    uint64_t* tk_a = nullptr;
    uint64_t* tk_b = nullptr;
    uint64_t* tk_h = nullptr;
    int32_t* tk_did = nullptr;
    int32_t* tk_hid = nullptr;
    float* tk_dv = nullptr;
    float* tk_hv = nullptr;
    float* d_attn_part = nullptr;        // M3/M6 Split-K partial scratch: [verify_cap][n_head][64][max_hd + 2]
    gpu::G4RopeTab rope_tab_swa{};       // 2-table RoPE for sliding layers (zero trig/pow)
    gpu::G4RopeTab rope_tab_full{};      // 2-table RoPE for global layers (64 active pairs, zero trig/pow)
    cudaGraphExec_t graph_exec[kNumBuckets] = {};
    cudaGraphExec_t verify_graph_exec[gpu::kMaxVerify][kNumBuckets] = {};
    gpu::G4BpHeadScratch bp_scratch{};
    uint32_t logits_full_mask = 0u;      // bit r set when logits[r*V..] holds full FP32 logits (not half2 BP bounds)
    float* kderived = nullptr; // [n_kv][ctx][max head] ONLY allocated when attn != 3 (legacy exact/split)
    int kderived_stride = 0;
    float *x = nullptr, *x1 = nullptr, *h = nullptr, *y = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
          *att = nullptr, *dg = nullptr, *du = nullptr, *dh = nullptr, *dy = nullptr, *rt = nullptr, *rl = nullptr,
          *he = nullptr, *egu = nullptr, *eh = nullptr, *ey = nullptr, *my = nullptr, *wts = nullptr, *logits = nullptr,
          *act = nullptr;
    // ---- the fast lane's own buffers
    void* xq = nullptr;        // the q8_1 image of the sublayer's input (one quantize a sublayer, shared by its GEMVs)
    void* escr = nullptr;      // native_expert_grouped's gate/up/h scratch
    size_t escr_bytes = 0;
    uint64_t* eptr = nullptr;  // the per-selection expert blob pointers (device)
    int32_t* ent_dst = nullptr;
    int32_t* ent_tok = nullptr;
    int32_t* grp_start = nullptr;
    int32_t* n_groups = nullptr;
    uint64_t eptr_host[64] = {};   // the host staging of the pointer array
    std::FILE* picks = nullptr;    // --dump-picks: one record an expert pick (layer, expert), for the routing profile
    int* ids = nullptr;
    float* layers = nullptr;   // optional per-layer capture (g4_copy_layer_states)
    size_t act_cap = 0;
    std::vector<G4KvLayer> kv;
    size_t kv_bytes = 0;

    // ---- V1: Transient GPU image embedding buffer (~3 MiB per 280-cell image, released immediately after prefill)
    struct PendingImageExpansion {
        int expanded_pos = 0;
        int cells = 0;
    };
    float* d_img_embd = nullptr;
    size_t d_img_embd_bytes = 0;
    std::vector<G4PrefillImageSpan> pending_images;
    std::vector<PendingImageExpansion> pending_expansions;
    long long vis_images_encoded = 0;
    double vis_total_encode_ms = 0.0;
    double vis_last_encode_ms = 0.0;
    double vis_last_peak_mib = 0.0;
    std::string vis_last_mode;

    void clear_images() {
        if (d_img_embd) {
            if (last_on_stream && stream) (void) cudaStreamSynchronize(stream);
            (void) cudaFree(d_img_embd);
            d_img_embd = nullptr;
        }
        d_img_embd_bytes = 0;
        pending_images.clear();
        pending_expansions.clear();
    }
    bool load_images(const std::vector<std::string>& paths, const std::vector<int32_t>& ids,
                     const std::vector<uint64_t>& keys, std::vector<G4ImageRef>& out_refs, std::string& err);

    bool init(const G4Model& model, const G4Opts& o, std::string& err);
    void forward(int tok);
    /// M5: chunked batched prefill of `n` prompt tokens; leaves logits & argmax ready for `toks[n - 1]`.
    void prefill(const int32_t* toks, int n);
    /// M2: full 30-layer fused forward + LM head + softcap + argmax on `stream` reading `d_args`.
    void forward_fused_body(int n_bucket);
    /// M4: 2-stream overlapped PCIe DMA behind Dense FFN for high-miss regimes (`rolling_rho < 0.94`).
    void forward_overlapped_body(int n_bucket);
    /// M6: batched multi-token verify forward (`T = 1..8`, 0-ULP row-invariant with `T = 1`); outputs `preds[0..T-1]`
    /// when `preds != nullptr`.  Sets `last_verify_row = 0` so row-0 reads during verification land on row 0.
    void forward_verify_body(int T, int n_bucket, bool use_d_args);
    void forward_verify(const int32_t* vtoks, int T, int32_t* preds);
    /// M6: lossless speculative decode step (greedy when `sample_row == nullptr`, sampled otherwise).
    int spec_step(int cur_tok, int32_t* out_toks, int max_out, int* out_n_drafted = nullptr,
                  const std::function<void(const int32_t*, int)>& on_drafts = {},
                  const std::function<int(int)>* sample_row = nullptr,
                  const std::atomic<bool>* cancel = nullptr);
    /// Fast GPU top-K extraction for `Session::topk`.
    bool topk(int row, int k, std::vector<std::pair<int, float>>& cands, const int32_t* p_ids, int n_ids,
              std::vector<float>& vals);
    /// The tier's expert pass for one layer: pick the 8 blobs (a resident arena slot, or a cold expert staged into the
    /// staging buffer), DMA what is cold, and run the grouped gate/up + GeGLU + down.  `hq` holds the experts' quantized
    /// input; the result lands in `ey` ([top_k][N]).
    void experts(int l);
    /// --dump-picks: one 2-byte record (layer i8, expert u8) per pick, so a profile can be fitted from a real run.
    void write_picks(int layer, const std::vector<int>& e);
    ~G4State();
};

G4State::~G4State() {
    clear_images();
    prefill_ws.release();
    if (stream) cudaStreamSynchronize(stream);
    if (copy_stream) cudaStreamSynchronize(copy_stream);
    for (int i = 0; i < kNumBuckets; ++i)
        if (graph_exec[i]) cudaGraphExecDestroy(graph_exec[i]);
    for (int t = 0; t < gpu::kMaxVerify; ++t)
        for (int i = 0; i < kNumBuckets; ++i)
            if (verify_graph_exec[t][i]) cudaGraphExecDestroy(verify_graph_exec[t][i]);
    gpu::bp422_scratch_free(bp_scratch);
    if (ev_router_done) cudaEventDestroy(ev_router_done);
    if (ev_dma_done) cudaEventDestroy(ev_dma_done);
    if (ev_step_done) cudaEventDestroy(ev_step_done);
    if (copy_stream) cudaStreamDestroy(copy_stream);
    if (stream) cudaStreamDestroy(stream);
    if (d_tap) cudaFree(d_tap);
    if (d_vtoks) cudaFree(d_vtoks);
    if (h_vtoks) cudaFreeHost(h_vtoks);
    if (d_args) cudaFree(d_args);
    if (d_blk_val) cudaFree(d_blk_val);
    if (d_blk_idx) cudaFree(d_blk_idx);
    if (d_argmax) cudaFree(d_argmax);
    if (tk_a) cudaFree(tk_a);
    if (tk_b) cudaFree(tk_b);
    if (tk_did) cudaFree(tk_did);
    if (tk_dv) cudaFree(tk_dv);
    if (tk_h) cudaFreeHost(tk_h);
    if (tk_hid) cudaFreeHost(tk_hid);
    if (tk_hv) cudaFreeHost(tk_hv);
    if (d_attn_part) cudaFree(d_attn_part);
    gpu::rope_tab_free(rope_tab_swa);
    gpu::rope_tab_free(rope_tab_full);
    if (h_args) cudaFreeHost(h_args);
    if (h_argmax) cudaFreeHost(h_argmax);
    if (h_ids_pin) cudaFreeHost(h_ids_pin);
    if (h_eptr_pin) cudaFreeHost(h_eptr_pin);
    float** ps[] = {&x, &x1, &h, &y, &q, &k, &v, &att, &dg, &du, &dh, &dy, &rt, &rl, &he, &egu, &eh, &ey, &my, &wts,
                    &logits, &act};
    for (auto* p : ps)
        if (*p) cudaFree(*p);
    if (ids) cudaFree(ids);
    if (layers) cudaFree(layers);
    if (kderived) cudaFree(kderived);
    if (xq) cudaFree(xq);
    if (escr) cudaFree(escr);
    if (eptr) cudaFree(eptr);
    if (ent_dst) cudaFree(ent_dst);
    if (ent_tok) cudaFree(ent_tok);
    if (grp_start) cudaFree(grp_start);
    if (n_groups) cudaFree(n_groups);
    if (picks) std::fclose(picks);
    for (G4KvLayer& l : kv) {
        if (l.k) cudaFree(l.k);
        if (l.v) cudaFree(l.v);
    }
}

bool G4State::init(const G4Model& model, const G4Opts& o, std::string& err) {
    m = &model;
    ctx = o.ctx;
    attn = o.attn;
    keqv_cells = o.kv_derive;
    dense_dp4a = o.fast;
    dense_fp32 = !o.fast && o.fast_dense_fp32;
    dev_router = o.dev_router;
    use_graph_opt = o.graph;
    batch_prefill = o.batch_prefill;
    capture_layers = o.capture_layers;
    reserve_bytes = o.reserve_bytes;
    deterministic = o.deterministic;
    {
        const char* af_env = std::getenv("SLENDER_G4_ADAPT_FETCH");
        if (!af_env || af_env[0] == '\0') af_env = std::getenv("SLENDER_G4_ADAPT_FETCH");
        if (deterministic) {
            adapt_fetch_mode = 0;
        } else if (af_env && af_env[0] != '\0') {
            adapt_fetch_mode = std::atoi(af_env);
        } else {
            adapt_fetch_mode = 2;
        }
    }
    verify_cap = !o.mtp_path.empty() ? gpu::kMaxVerify : 1;
    draft_n = std::clamp(o.draft_n, 1, gpu::kMaxVerify - 1);
    draft_pmin = o.draft_pmin;
    last_swa = -1;
    last_full = -1;
    for (int l = 0; l < model.n_layers; ++l) {
        if (model.swa[(size_t) l]) last_swa = l;
        else last_full = l;
    }
    const size_t Tcap = (size_t) verify_cap;
    G4CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    G4CK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
    G4CK(cudaEventCreateWithFlags(&ev_router_done, cudaEventDisableTiming));
    G4CK(cudaEventCreateWithFlags(&ev_dma_done, cudaEventDisableTiming));
    G4CK(cudaEventCreateWithFlags(&ev_step_done, cudaEventDisableTiming));
    G4CK(cudaHostAlloc(&h_ids_pin, Tcap * (size_t) kMaxTopK * sizeof(int32_t), cudaHostAllocDefault));
    G4CK(cudaHostAlloc(&h_eptr_pin, Tcap * (size_t) kMaxTopK * sizeof(uint64_t), cudaHostAllocDefault));
    G4CK(cudaHostAlloc(&h_args, (size_t) kArgsRing * sizeof(G4StepArgs), cudaHostAllocDefault));
    G4CK(cudaMalloc(&d_args, sizeof(G4StepArgs)));
    G4CK(cudaMemset(d_args, 0, sizeof(G4StepArgs)));
    G4CK(cudaMalloc(&d_blk_val, Tcap * 256u * sizeof(float)));
    G4CK(cudaMalloc(&d_blk_idx, Tcap * 256u * sizeof(int32_t)));
    G4CK(cudaMalloc(&d_argmax, Tcap * sizeof(int32_t)));
    G4CK(cudaHostAlloc(&h_argmax, Tcap * sizeof(int32_t), cudaHostAllocDefault));
    for (size_t i = 0; i < Tcap; ++i) h_argmax[i] = 0;
    const int N = model.N, K = model.top_k, FE = model.n_ff_exp;
    if (verify_cap > 1) {
        d_tap = dalloc(N);
        G4CK(cudaMalloc(&d_vtoks, Tcap * sizeof(int32_t)));
        G4CK(cudaMemset(d_vtoks, 0, Tcap * sizeof(int32_t)));
        G4CK(cudaHostAlloc(&h_vtoks, Tcap * sizeof(int32_t), cudaHostAllocDefault));
        for (size_t i = 0; i < Tcap; ++i) h_vtoks[i] = 0;
    }
    // A tier ALWAYS runs its experts through the grouped dp4a path (a tier's arena has per-layer slot sizes, which the
    // whole-layer `gate_up` / `down` views cannot express), so the grouped buffers are allocated whenever either is on.
    // The tier is built by the loader AFTER the state, so the switch is `o.tier` (the request), not `model.tier`.
    const bool grp_bufs = dense_dp4a || o.fast_experts_only || o.tier || model.tier != nullptr;
    const int HDQ = model.n_head * std::max(model.hd_full, model.hd_swa);
    x = dalloc(Tcap * (size_t) N);
    x1 = dalloc(Tcap * (size_t) N);
    h = dalloc(Tcap * (size_t) N);
    y = dalloc(Tcap * (size_t) N);
    q = dalloc(Tcap * (size_t) HDQ);
    k = dalloc(Tcap * (size_t) HDQ);
    v = dalloc(Tcap * (size_t) HDQ);
    att = dalloc(Tcap * (size_t) HDQ);
    dg = dalloc(Tcap * (size_t) model.n_ff);
    du = dalloc(Tcap * (size_t) model.n_ff);
    dh = dalloc(Tcap * (size_t) model.n_ff);
    dy = dalloc(Tcap * (size_t) N);
    rt = dalloc(Tcap * (size_t) N);
    rl = dalloc(Tcap * (size_t) model.n_expert);
    he = dalloc(Tcap * (size_t) N);
    egu = dalloc((size_t) K * 2 * FE);
    eh = dalloc((size_t) K * FE);
    ey = dalloc(Tcap * (size_t) K * (size_t) N);
    my = dalloc(N);
    wts = dalloc(Tcap * (size_t) K);
    logits = dalloc(Tcap * (size_t) model.n_vocab);
    act_cap = (size_t) K * (size_t) N + (size_t) N;
    act = dalloc(act_cap);
    G4CK(cudaMalloc(&ids, Tcap * (size_t) K * sizeof(int)));
    if (o.capture_layers) G4CK(cudaMalloc(&layers, (size_t) model.n_layers * (size_t) N * 4));
    // Pad SWA ring capacity by `verify_cap` when multi-token verify is enabled so writing `T <= 8` draft positions
    // never collides modulo `c.cap` with the oldest positions still inside row 0's attention window or rollback range.
    const int swa_pad = (verify_cap > 1) ? verify_cap : 0;
    for (int l = 0; l < model.n_layers; ++l) {
        G4KvLayer c;
        c.n_kv = model.n_kv[(size_t) l];
        c.hd = model.hd(l);
        c.ring = model.swa[(size_t) l] != 0;
        c.cap = c.ring ? std::min(ctx, model.window + swa_pad) : ctx;
        c.type = o.kv;
        // The footprint comes from kv_row_bytes, the one rule the allocator and any budget line share: q8_0 is a whole
        // number of 34-byte blocks a row, everything else is `hd` elements.
        const size_t nb = (size_t) c.n_kv * (size_t) c.cap * kv_row_bytes(o.kv, c.hd);
        // The 5 global layers are `attention_k_eq_v`: one cell per position, holding the normed k projection (the
        // value).  With --kv-derive the key half is not allocated at all and K is derived per read, which is the
        // single-cell footprint the plan budgets; without it, the derived keys are kept in a per-row scratch instead
        // (never a second cache), so the footprint is the same and only the arithmetic differs - not at all: the
        // derivation is the same float expression either way.
        const bool kv_global = !c.ring;
        G4CK(cudaMalloc(&c.v, nb));
        G4CK(cudaMemset(c.v, 0, nb));
        if (!kv_global) {
            G4CK(cudaMalloc(&c.k, nb));
            G4CK(cudaMemset(c.k, 0, nb));
            kv_bytes += nb * 2;
        } else {
            c.k = nullptr;
            kv_bytes += nb;
        }
        kv.push_back(c);
    }
    // the k_eq_v layers' derived key range: ONLY needed for legacy exact/split (attn != 3).
    // M3 FlashDecoding (attn == 3) derives K = rope(V * k_norm) in registers on the fly, freeing 256 MiB @ 64K / 1 GiB @ 256K!
    int max_kv = 0, max_hd = 0;
    for (int l = 0; l < model.n_layers; ++l)
        if (!model.swa[(size_t) l]) {
            max_kv = std::max(max_kv, model.n_kv[(size_t) l]);
            max_hd = std::max(max_hd, model.hd(l));
        }
    if (attn != 3 && max_kv > 0) {
        kderived_stride = ctx;
        const size_t n = (size_t) max_kv * (size_t) ctx * (size_t) max_hd;
        G4CK(cudaMalloc(&kderived, n * 4));
        G4CK(cudaMemset(kderived, 0, n * 4));
    } else {
        kderived = nullptr;
        kderived_stride = 0;
    }
    // M3/M6: Split-K partial scratch (`Tcap` rows) and 2-table RoPE lookup tables (zero trig/pow on fast path)
    if (attn == 3) {
        const size_t max_d = (size_t) std::max(model.hd_full, model.hd_swa);
        const size_t part_floats = Tcap * (size_t) model.n_head * (size_t) gpu::kMaxFlashSplits * (max_d + 2u);
        G4CK(cudaMalloc(&d_attn_part, part_floats * sizeof(float)));
        G4CK(cudaMemset(d_attn_part, 0, part_floats * sizeof(float)));
    }
    if (attn == 3 || dense_fp32) {
        for (int l = 0; l < model.n_layers; ++l) {
            if (model.swa[(size_t) l] && !rope_tab_swa.lo) {
                rope_tab_swa = gpu::rope_tab_build(model.rope(l), ctx);
            } else if (!model.swa[(size_t) l] && !rope_tab_full.lo) {
                rope_tab_full = gpu::rope_tab_build(model.rope(l), ctx);
            }
        }
    }
    if (grp_bufs) {
        // The q8_1 image and the grouped expert path's own buffers.  `xq` holds the widest sublayer input: the residual
        // (N), the dense FFN's hidden (n_ff) and the ATTENTION OUTPUT (n_head * hd, up to 8,192 on this model - wider
        // than N), or `Tcap` verify rows of width N.  `escr` holds native_expert_grouped's gate/up/h/q8_1 scratch for
        // one layer's picks (sized for `Tcap * K` when MTP verify is enabled).
        const size_t xq_b = std::max(gpu::q8_1_bytes(std::max(std::max(N, model.n_ff), HDQ)),
                                     Tcap * gpu::q8_1_bytes(N));
        G4CK(cudaMalloc(&xq, xq_b));
        G4CK(cudaMemset(xq, 0, xq_b));
        escr_bytes = gpu::experts_scratch_bytes((int) (Tcap * (size_t) K), FE);
        G4CK(cudaMalloc(&escr, escr_bytes));
        G4CK(cudaMemset(escr, 0, escr_bytes));
        G4CK(cudaMalloc(&eptr, Tcap * (size_t) K * sizeof(uint64_t)));
        G4CK(cudaMalloc(&ent_dst, Tcap * (size_t) K * sizeof(int32_t)));
        G4CK(cudaMalloc(&ent_tok, Tcap * (size_t) K * sizeof(int32_t)));
        G4CK(cudaMalloc(&grp_start, (Tcap * (size_t) K + 1u) * sizeof(int32_t)));
        G4CK(cudaMalloc(&n_groups, sizeof(int32_t)));
    }
    if (model.bp_head.active()) {
        gpu::bp422_scratch_alloc(bp_scratch, verify_cap);
    }
    if (batch_prefill && dense_fp32 && attn == 3) {
        std::string warm_err;
        if (!prefill_ws.warm_handles(stream, copy_stream, warm_err)) {
            std::fprintf(stderr, "slenderengine: prefill cuBLAS warm_handles skipped: %s\n", warm_err.c_str());
        }
    }
    size_t fr = 0, tot = 0;
    G4CK(cudaMemGetInfo(&fr, &tot));
    std::fprintf(stderr,
                 "slenderengine: state: context %d, KV %s %.2f GiB; the 5 global layers are k_eq_v (one cell a position: "
                 "%.1f KiB each at this context), %.2f GiB of VRAM free after the state\n",
                 ctx, kv_name(o.kv), (double) kv_bytes / (1 << 30),
                 (double) (max_kv * max_hd * kv_elem_bytes(o.kv)) / 1024.0, (double) fr / (1 << 30));
    return true;
}

/// --dump-picks: two bytes a pick (layer in [0,30), expert in [0,128)), so a profile can be fitted from a real run.
void G4State::write_picks(int layer, const std::vector<int>& e) {
    if (!picks) return;
    for (int x : e) {
        const uint8_t r[2] = {(uint8_t) layer, (uint8_t) x};
        std::fwrite(r, 1, 2, picks);
    }
}

/// The tier's expert pass: the 8 picks' own blobs, the cold ones DMA-staged into a DEDICATED buffer (never the arena's
/// tail: g1b's prompt stage did that and overwrote live slots), then one grouped gate/up + GeGLU + down.
void G4State::experts(int l) {
    const G4Model& mm = *m;
    const int K = mm.top_k;
    // The picks' ids -> host, ONCE a layer: which experts to stage is still a host decision (what to DMA is a host call),
    // but everything else about the placement stays on the card.
    static thread_local std::vector<int> hids;
    hids.resize((size_t) K);
    G4CK(cudaMemcpy(hids.data(), ids, (size_t) K * sizeof(int), cudaMemcpyDeviceToHost));
    if (picks) write_picks(l, hids);
    // The permutation k_group would produce, and the grouping itself: 8 sorted ints, so doing it here is cheaper than a
    // launch plus its readback.
    int perm[16];
    for (int i = 0; i < K; ++i) perm[i] = i;
    for (int i = 0; i < K; ++i)
        for (int j = i + 1; j < K; ++j)
            if (hids[(size_t) perm[j]] < hids[(size_t) perm[i]]) {
                const int t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
    int32_t gs[17], ed[16], et[16];
    int ngroups = 0;
    for (int i = 0; i < K;) {
        const int e = hids[(size_t) perm[i]];
        gs[ngroups] = i;
        ++ngroups;
        while (i < K && hids[(size_t) perm[i]] == e) {
            ed[i] = perm[i];
            et[i] = 0;
            ++i;
        }
    }
    gs[ngroups] = K;
    G4CK(cudaMemcpy(grp_start, gs, (size_t) (ngroups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
    G4CK(cudaMemcpy(ent_dst, ed, (size_t) K * sizeof(int32_t), cudaMemcpyHostToDevice));
    G4CK(cudaMemcpy(ent_tok, et, (size_t) K * sizeof(int32_t), cudaMemcpyHostToDevice));
    G4CK(cudaMemcpy(n_groups, &ngroups, sizeof(int32_t), cudaMemcpyHostToDevice));
    // The experts' input (`he`, the pre-expert norm) -> its q8_1 image in `xq`, the buffer the grouped kernel reads.
    gpu::act_q8(he, xq, mm.N, nullptr);
    // Stage the cold picks FIRST, each into its OWN slab (`e` = the entry, so two entries never share), and build every
    // entry's blob pointer in entry order.  The host does this because the pointer array is the one thing
    // `native_expert_grouped` takes from the host; everything else about the step stays on the card.
    const size_t blob = mm.exp_bytes[(size_t) l];
    for (int e = 0; e < K; ++e) {
        const int sel = perm[e];
        const int id = hids[(size_t) sel];
        const G4TierSlot& sl = mm.tier->slot(l, id);
        if (sl.dev) {
            eptr_host[e] = (uint64_t) sl.dev;
        } else {
            const uint64_t slab = mm.tier->cold_slabs_host()[(size_t) e];
            G4CK(cudaMemcpyAsync((void*) slab, sl.host, blob, cudaMemcpyHostToDevice, (cudaStream_t) nullptr));
            eptr_host[e] = slab;
            mm.tier->note_cold(l, id, blob);
        }
        mm.tier->note(l, id);
    }
    G4CK(cudaMemcpy(eptr, eptr_host, (size_t) K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok, K,
                         mm.n_ff_exp, mm.N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, nullptr);
}

/// M2: full 30-layer fused forward + LM head + softcap + GPU argmax on `stream` reading `d_args` (graph-capturable).
void G4State::forward_fused_body(int n_bucket) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    gpu::embed_row_dev(mm.embd, d_args, std::sqrt((float) N), x, stream);
    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const bool has_v = mm.wv[(size_t) l].d != nullptr;
        // ---- attention
        gpu::rms_fast(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps, stream);
        const gpu::W& wq = mm.wq[(size_t) l];
        const gpu::W& wk = mm.wk[(size_t) l];
        gpu::fp32_gemv(wq.type, wq.d, wq.row_bytes, h, q, wq.n_in, wq.n_out, stream);
        gpu::fp32_gemv(wk.type, wk.d, wk.row_bytes, h, k, wk.n_in, wk.n_out, stream);
        if (has_v) {
            const gpu::W& wv = mm.wv[(size_t) l];
            gpu::fp32_gemv(wv.type, wv.d, wv.row_bytes, h, v, wv.n_in, wv.n_out, stream);
        }
        const gpu::G4RopeTab* rtab = sw ? &rope_tab_swa : &rope_tab_full;
        gpu::q_norm_rope_dev(q, mm.q_norm[(size_t) l], H, D, rope, d_args, mm.eps, stream, rtab);
        gpu::kv_norm_rope_store_dev(k, v, mm.k_norm[(size_t) l], c, rope, d_args, !has_v, mm.eps, stream, rtab);
        if (attn == 3) {
            if (has_v) {
                gpu::attn_flash_swa_dev(c, q, att, d_attn_part, H, D, mm.window, d_args, 0, stream);
            } else {
                gpu::attn_flash_global_keqv_dev(c, q, mm.k_norm[(size_t) l], rope_tab_full, att, d_attn_part, H, D,
                                                d_args, 0, n_bucket, stream);
            }
        } else {
            const float* kd = nullptr;
            int kd_stride = 0;
            if (!has_v) {
                gpu::kv_derive_range_dev(c, mm.k_norm[(size_t) l], rope, kderived, kderived_stride, d_args, n_bucket, stream);
                kd = kderived;
                kd_stride = kderived_stride;
            }
            gpu::attn_exact_dev(c, q, att, H, D, mm.window, sw, kd, kd_stride, d_args, n_bucket, stream);
        }
        const gpu::W& wo = mm.wo[(size_t) l];
        gpu::fp32_gemv(wo.type, wo.d, wo.row_bytes, att, y, wo.n_in, wo.n_out, stream);
        // ---- fused post-attn norm + residual + dense/router/expert pre-norms (6 -> 1 launch)
        gpu::post_attn_and_pre_ffn_fast(x, y, mm.post_attn_norm[(size_t) l], mm.ffn_norm[(size_t) l],
                                        mm.gate_inp_scale[(size_t) l], mm.pre_ffw_norm_2[(size_t) l], x1, h, rt, he, N,
                                        mm.eps, stream);
        const gpu::W& fg = mm.ffn_gate[(size_t) l];
        const gpu::W& fu = mm.ffn_up[(size_t) l];
        const gpu::W& fd = mm.ffn_down[(size_t) l];
        const gpu::W& gi = mm.gate_inp[(size_t) l];
        if (mm.cpu_experts != nullptr) {
            // Tier 2 hybrid: run router & ring CPU doorbell BEFORE Dense FFN so CPU cold experts overlap with
            // Dense FFN + GPU-resident experts_grouped inside the captured CUDA Graph (zero host sync)!
            gpu::fp32_gemv(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, stream);
            gpu::route_plan_and_ring(rl, mm.down_scale[(size_t) l], he, mm.tier->d_slot_ptrs(l),
                                     mm.tier->d_is_cold(l), mm.tier->d_cold_hits(l),
                                     (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), l, mm.n_expert, K, 1, N,
                                     reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok, eptr,
                                     mm.cpu_experts->x_dev(), mm.cpu_experts->ids_dev(), mm.cpu_experts->bell_dev(),
                                     mm.cpu_experts->d_seq(), mm.cpu_experts->d_layer_rang(), stream);
            // Concurrent GPU Dense FFN (fused gate+up+GeGLU) + VRAM-resident grouped experts
            if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                gpu::fp32_gemv_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, stream);
            } else {
                gpu::fp32_gemv(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, stream);
                gpu::fp32_gemv(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, stream);
                gpu::gelu_mul_fast(dg, du, dh, mm.n_ff, stream);
            }
            gpu::fp32_gemv(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, stream);
            gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps, stream);
            gpu::act_q8(he, xq, N, stream);
            gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok, K,
                                 mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, stream);
            // Fused doorbell wait + hybrid combine (GPU ey hits + mapped CPU ey misses)
            gpu::post_moe_combine_hybrid(x1, dy, ey, mm.cpu_experts->out_dev(), reinterpret_cast<int32_t*>(ids),
                                         mm.tier->d_is_cold(l), wts, mm.post_ffw_norm_2[(size_t) l],
                                         mm.post_ffw_norm[(size_t) l], mm.out_scale[(size_t) l],
                                         mm.cpu_experts->bell_dev(), mm.cpu_experts->d_layer_rang(), x, 1, N, K,
                                         mm.eps, stream);
        } else {
            // All-VRAM (or SLENDER_G4_CPU_MOE=0): fused dense FFN + zero-doorbell device router + grouped experts
            if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                gpu::fp32_gemv_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, stream);
            } else {
                gpu::fp32_gemv(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, stream);
                gpu::fp32_gemv(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, stream);
                gpu::gelu_mul_fast(dg, du, dh, mm.n_ff, stream);
            }
            gpu::fp32_gemv(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, stream);
            gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps, stream);
            gpu::fp32_gemv(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, stream);
            gpu::route_and_plan(rl, mm.down_scale[(size_t) l], mm.tier->d_slot_ptrs(l), mm.tier->d_is_cold(l),
                                (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), mm.n_expert, K,
                                reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok, eptr,
                                stream, mm.tier->d_cold_hits(l));
            gpu::act_q8(he, xq, N, stream);
            gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok, K,
                                 mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, stream);
            gpu::post_moe_combine_fast(x1, dy, ey, wts, mm.post_ffw_norm_2[(size_t) l], mm.post_ffw_norm[(size_t) l],
                                       mm.out_scale[(size_t) l], x, N, K, mm.eps, stream);
        }
    }
    gpu::rms_fast(x, mm.out_norm, h, N, 1, mm.eps, stream);
    if (d_tap) G4CK(cudaMemcpyAsync(d_tap, h, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (mm.bp_head.active()) {
        gpu::bp422_argmax_batch(mm.bp_head, h, 1, mm.softcap, logits, d_blk_val, d_blk_idx, d_argmax, bp_scratch,
                                stream);
    } else {
        gpu::fp32_gemv(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, stream);
        gpu::softcap_and_argmax_fast(logits, mm.softcap, mm.n_vocab, d_blk_val, d_blk_idx, d_argmax, stream);
    }
}

/// M4 Fast Path B: 2-stream overlapped PCIe DMA behind Dense FFN for high-miss regimes (`rolling_rho < 0.94`).
/// Runs router first (since `post_attn_and_pre_ffn_fast` already computed `h`, `rt`, and `he`), enqueues Dense FFN +
/// `act_q8` on `stream` immediately so the GPU never bubbles, and DMAs only cold picked experts on `copy_stream` in
/// parallel behind Dense FFN before synchronizing on `ev_dma_done` right before `experts_grouped`.
void G4State::forward_overlapped_body(int n_bucket) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    gpu::embed_row_dev(mm.embd, d_args, std::sqrt((float) N), x, stream);
    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const bool has_v = mm.wv[(size_t) l].d != nullptr;
        // ---- attention
        gpu::rms_fast(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps, stream);
        const gpu::W& wq = mm.wq[(size_t) l];
        const gpu::W& wk = mm.wk[(size_t) l];
        gpu::fp32_gemv(wq.type, wq.d, wq.row_bytes, h, q, wq.n_in, wq.n_out, stream);
        gpu::fp32_gemv(wk.type, wk.d, wk.row_bytes, h, k, wk.n_in, wk.n_out, stream);
        if (has_v) {
            const gpu::W& wv = mm.wv[(size_t) l];
            gpu::fp32_gemv(wv.type, wv.d, wv.row_bytes, h, v, wv.n_in, wv.n_out, stream);
        }
        const gpu::G4RopeTab* rtab = sw ? &rope_tab_swa : &rope_tab_full;
        gpu::q_norm_rope_dev(q, mm.q_norm[(size_t) l], H, D, rope, d_args, mm.eps, stream, rtab);
        gpu::kv_norm_rope_store_dev(k, v, mm.k_norm[(size_t) l], c, rope, d_args, !has_v, mm.eps, stream, rtab);
        if (attn == 3) {
            if (has_v) {
                gpu::attn_flash_swa_dev(c, q, att, d_attn_part, H, D, mm.window, d_args, 0, stream);
            } else {
                gpu::attn_flash_global_keqv_dev(c, q, mm.k_norm[(size_t) l], rope_tab_full, att, d_attn_part, H, D,
                                                d_args, 0, n_bucket, stream);
            }
        } else {
            const float* kd = nullptr;
            int kd_stride = 0;
            if (!has_v) {
                gpu::kv_derive_range_dev(c, mm.k_norm[(size_t) l], rope, kderived, kderived_stride, d_args, n_bucket, stream);
                kd = kderived;
                kd_stride = kderived_stride;
            }
            gpu::attn_exact_dev(c, q, att, H, D, mm.window, sw, kd, kd_stride, d_args, n_bucket, stream);
        }
        const gpu::W& wo = mm.wo[(size_t) l];
        gpu::fp32_gemv(wo.type, wo.d, wo.row_bytes, att, y, wo.n_in, wo.n_out, stream);
        // ---- fused post-attn norm + residual + dense/router/expert pre-norms (computes h, rt, he in 1 kernel)
        gpu::post_attn_and_pre_ffn_fast(x, y, mm.post_attn_norm[(size_t) l], mm.ffn_norm[(size_t) l],
                                        mm.gate_inp_scale[(size_t) l], mm.pre_ffw_norm_2[(size_t) l], x1, h, rt, he, N,
                                        mm.eps, stream);
        // ---- Step 1: Run router FIRST on compute stream
        const gpu::W& gi = mm.gate_inp[(size_t) l];
        gpu::fp32_gemv(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, stream);
        gpu::route_and_plan(rl, mm.down_scale[(size_t) l], mm.tier->d_slot_ptrs(l), mm.tier->d_is_cold(l),
                            (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), mm.n_expert, K,
                            reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok, eptr, stream,
                            mm.tier->d_cold_hits(l));
        // Skip D2H sync completely on any layer where all 128 experts are already in VRAM (core + SLRU).
        const bool layer_has_cold = mm.tier->layer_cold_count(l) > 0;
        if (layer_has_cold) {
            G4CK(cudaMemcpyAsync(h_ids_pin, ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            G4CK(cudaEventRecord(ev_router_done, stream));
        }
        // ---- Step 4 (enqueued immediately so GPU runs Dense FFN with ZERO bubble while CPU launches cold DMA!)
        const gpu::W& fg = mm.ffn_gate[(size_t) l];
        const gpu::W& fu = mm.ffn_up[(size_t) l];
        if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
            gpu::fp32_gemv_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, stream);
        } else {
            gpu::fp32_gemv(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, stream);
            gpu::fp32_gemv(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, stream);
            gpu::gelu_mul_fast(dg, du, dh, mm.n_ff, stream);
        }
        const gpu::W& fd = mm.ffn_down[(size_t) l];
        gpu::fp32_gemv(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, stream);
        gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps, stream);
        gpu::act_q8(he, xq, N, stream);
        // ---- Step 2 & 3: Wait ONLY for 32-byte ids D2H, then DMA cold picks on copy_stream in parallel with Dense FFN
        if (layer_has_cold) {
            G4CK(cudaEventSynchronize(ev_router_done));
            int32_t sorted_ids[kMaxTopK];
            for (int i = 0; i < K; ++i) sorted_ids[i] = h_ids_pin[i];
            for (int i = 1; i < K; ++i) {
                const int32_t key = sorted_ids[i];
                int j = i - 1;
                while (j >= 0 && sorted_ids[j] > key) {
                    sorted_ids[j + 1] = sorted_ids[j];
                    --j;
                }
                sorted_ids[j + 1] = key;
            }
            const size_t blob = mm.exp_bytes[(size_t) l];
            int ng = 0;
            int n_cold_staged = 0;
            for (int i = 0; i < K;) {
                const int32_t id = sorted_ids[i];
                const G4TierSlot& sl = mm.tier->slot(l, id);
                if (sl.dev) {
                    h_eptr_pin[ng] = (uint64_t) sl.dev;
                } else {
                    const uint64_t slab = mm.tier->cold_slabs_host()[(size_t) n_cold_staged];
                    G4CK(cudaMemcpyAsync((void*) slab, sl.host, blob, cudaMemcpyHostToDevice, copy_stream));
                    h_eptr_pin[ng] = slab;
                    ++n_cold_staged;
                }
                ++ng;
                while (i < K && sorted_ids[i] == id) ++i;
            }
            if (n_cold_staged > 0) {
                G4CK(cudaMemcpyAsync(eptr, h_eptr_pin, (size_t) ng * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                     copy_stream));
                G4CK(cudaEventRecord(ev_dma_done, copy_stream));
                // ---- Step 5: Compute stream waits for cold DMA right before experts_grouped
                G4CK(cudaStreamWaitEvent(stream, ev_dma_done, 0));
            }
        }
        gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok, K,
                             mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey, stream);
        gpu::post_moe_combine_fast(x1, dy, ey, wts, mm.post_ffw_norm_2[(size_t) l], mm.post_ffw_norm[(size_t) l],
                                   mm.out_scale[(size_t) l], x, N, K, mm.eps, stream);
    }
    gpu::rms_fast(x, mm.out_norm, h, N, 1, mm.eps, stream);
    if (d_tap) G4CK(cudaMemcpyAsync(d_tap, h, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (mm.bp_head.active()) {
        gpu::bp422_argmax_batch(mm.bp_head, h, 1, mm.softcap, logits, d_blk_val, d_blk_idx, d_argmax, bp_scratch,
                                stream);
    } else {
        gpu::fp32_gemv(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, stream);
        gpu::softcap_and_argmax_fast(logits, mm.softcap, mm.n_vocab, d_blk_val, d_blk_idx, d_argmax, stream);
    }
}

/// One position, all 30 layers, exactly as src/gemma4/g4ref.cu's forward().  One row at a time, so a decode step and a
/// prompt token take the identical path.
void G4State::forward(int tok) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    static constexpr int kBucketsFlash[kNumBuckets] = {
        128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144
    };
    static constexpr int kNumBucketsExact = 8;
    static constexpr int kBucketsExact[kNumBucketsExact] = {128, 256, 512, 1024, 2048, 4096, 8192, 12000};
    const bool can_fused_stream =
        dense_fp32 && mm.tier != nullptr && (attn == 3 || (attn == 0 && pos < 12000)) && !capture_layers && !picks;
    if (can_fused_stream) {
        if (!rho_inited) {
            rolling_rho = mm.tier->resident_frac();
            rho_inited = true;
        }
        if (args_idx == 0 && last_on_stream) {
            // Prevent wrapping over still-in-flight h_args entries on very long prefill (>16K tokens without sync).
            G4CK(cudaStreamSynchronize(stream));
        }
        G4StepArgs* slot = &h_args[args_idx];
        args_idx = (args_idx + 1) & (kArgsRing - 1);
        slot->tok = tok;
        slot->pos = pos;
        slot->pad0 = 0;
        slot->pad1 = 0;
        const bool fast_path_a =
            (mm.cpu_experts != nullptr) || (mm.tier->plan().cold == 0) || (rolling_rho >= 0.94);
        const bool use_adapt_fetch =
            (adapt_fetch_mode > 0) && fast_path_a && (mm.cpu_experts != nullptr) && (mm.tier->slru_slots() > 0) &&
            (mm.tier->plan().cold > 0);
        if (use_adapt_fetch) {
            // Non-blocking 3-way overlap tick when previous step on `stream` has finished (always true after argmax):
            // commit any completed copy_stream SLRU DMA, then launch next hot cold fetches on copy_stream so PCIe DMA
            // overlaps with GPU hits + CPU GeGLU misses during this forward step with zero blocking sync!
            const bool stream_idle = !step_ev_recorded || (cudaEventQuery(ev_step_done) == cudaSuccess);
            if (stream_idle) {
                mm.tier->adapt_poll_commit(stream, /*force_sync=*/false);
                if (!mm.tier->adapt_inflight()) {
                    const long long wc = mm.cpu_experts->drain_cold_cands(adapt_cands);
                    if (adapt_window_steps > 0) {
                        const long long wp = (long long) adapt_window_steps * (long long) mm.n_layers * (long long) K;
                        if (wp > 0) {
                            const double wrho = (std::max)(0.0, 1.0 - (double) wc / (double) wp);
                            rolling_rho = has_rho_sample ? (0.4 * rolling_rho + 0.6 * wrho) : wrho;
                            has_rho_sample = true;
                        }
                        adapt_window_steps = 0;
                    }
                    if (!adapt_cands.empty()) {
                        const bool filling = mm.tier->slru_used() < mm.tier->slru_slots();
                        mm.tier->adapt_start_fetch(stream, copy_stream, adapt_cands, filling ? 4 : 2);
                    }
                }
            }
        }
        if (fast_path_a) {
            if (mm.cpu_experts != nullptr) mm.cpu_experts->wake();
            if (use_graph_opt) {
                const int* buckets = (attn == 3) ? kBucketsFlash : kBucketsExact;
                const int nbuck = (attn == 3) ? kNumBuckets : kNumBucketsExact;
                int bidx = nbuck - 1;
                for (int i = 0; i < nbuck; ++i) {
                    if (buckets[i] >= pos + 1) {
                        bidx = i;
                        break;
                    }
                }
                const int B = std::min(buckets[bidx], ctx);
                if (!graph_exec[bidx]) {
                    G4CK(cudaStreamSynchronize(stream));
                    G4CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                    forward_fused_body(B);
                    cudaGraph_t g = nullptr;
                    G4CK(cudaStreamEndCapture(stream, &g));
                    G4CK(cudaGraphInstantiate(&graph_exec[bidx], g, nullptr, nullptr, 0));
                    G4CK(cudaGraphDestroy(g));
                }
                G4CK(cudaMemcpyAsync(d_args, slot, sizeof(G4StepArgs), cudaMemcpyHostToDevice, stream));
                G4CK(cudaGraphLaunch(graph_exec[bidx], stream));
            } else {
                G4CK(cudaMemcpyAsync(d_args, slot, sizeof(G4StepArgs), cudaMemcpyHostToDevice, stream));
                forward_fused_body(pos + 1);
            }
        } else {
            G4CK(cudaMemcpyAsync(d_args, slot, sizeof(G4StepArgs), cudaMemcpyHostToDevice, stream));
            forward_overlapped_body(pos + 1);
        }
        logits_full_mask = mm.bp_head.active() ? 0u : 1u;
        if (use_adapt_fetch) {
            ++adapt_window_steps;
            G4CK(cudaEventRecord(ev_step_done, stream));
            step_ev_recorded = true;
        } else if (mm.tier->plan().cold > 0) {
            ++steps_since_promote;
            const bool slru_filling = mm.tier->slru_used() < mm.tier->slru_slots();
            const int period = slru_filling ? kPromoteFillPeriod : kPromotePeriod;
            if (steps_since_promote >= period) {
                long long window_cold = 0;
                const int max_promo = slru_filling ? 32 : 4;
                mm.tier->maybe_promote(stream, copy_stream, max_promo, &window_cold);
                const long long window_picks =
                    (long long) steps_since_promote * (long long) mm.n_layers * (long long) K;
                if (window_picks > 0) {
                    const double window_rho = std::max(0.0, 1.0 - (double) window_cold / (double) window_picks);
                    rolling_rho = has_rho_sample ? (0.4 * rolling_rho + 0.6 * window_rho) : window_rho;
                    has_rho_sample = true;
                }
                steps_since_promote = 0;
            }
        }
        last_on_stream = true;
        has_gpu_argmax = true;
        last_verify_row = 0;
        if (verify_cap > 1) history.push_back((int32_t) tok);
        ++pos;
        return;
    }
    if (last_on_stream) {
        G4CK(cudaStreamSynchronize(stream));
        last_on_stream = false;
    }
    has_gpu_argmax = false;
    gpu::embed_row(mm.embd, tok, std::sqrt((float) N), x);
    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, HKV = mm.n_kv[(size_t) l], D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const size_t sz_kv = (size_t) HKV * (size_t) D;
        // ---- attention
        gpu::rms(x, mm.attn_norm[(size_t) l], h, N, 1, mm.eps);
        if (dense_dp4a) gpu::act_q8(h, xq, N, nullptr);
        proj(dense_dp4a, dense_fp32, mm.wq[(size_t) l], h, xq, q, act, act_cap);
        proj(dense_dp4a, dense_fp32, mm.wk[(size_t) l], h, xq, k, act, act_cap);
        if (mm.wv[(size_t) l].d)
            proj(dense_dp4a, dense_fp32, mm.wv[(size_t) l], h, xq, v, act, act_cap);
        else
            G4CK(cudaMemcpy(v, k, sz_kv * 4, cudaMemcpyDeviceToDevice));   // k_eq_v: V = K (before its norm)
        gpu::rms(q, mm.q_norm[(size_t) l], q, D, H, mm.eps);
        if (mm.wv[(size_t) l].d) gpu::rms(k, mm.k_norm[(size_t) l], k, D, HKV, mm.eps);
        gpu::rms(v, nullptr, v, D, HKV, mm.eps);
        gpu::rope_apply(q, H, D, rope, pos);
        if (mm.wv[(size_t) l].d) {
            gpu::rope_apply(k, HKV, D, rope, pos);
            gpu::kv_store(c, pos, k, v);
        } else {
            // k_eq_v: the cell IS the normed k projection (the value); the key of every position this row reads is
            // derived from those cells once, in float, as K = rope(V * k_norm) - the same two floats llama.cpp's graph
            // multiplies (normed, then the k_norm weights), so this agrees with g4ref exactly.
            gpu::kv_store_k_eq_v(c, pos, v, rope);
        }
        if (attn == 3) {
            if (mm.wv[(size_t) l].d) {
                gpu::attn_flash_swa_dev(c, q, att, d_attn_part, H, D, mm.window, nullptr, pos, nullptr);
            } else {
                gpu::attn_flash_global_keqv_dev(c, q, mm.k_norm[(size_t) l], rope_tab_full, att, d_attn_part, H, D,
                                                nullptr, pos, pos + 1, nullptr);
            }
        } else {
            const int p0 = sw ? std::max(0, pos - mm.window + 1) : 0;
            const int n = pos - p0 + 1;
            const float* kd = nullptr;
            int kd_stride = 0, kd_off = 0;
            if (!mm.wv[(size_t) l].d) {
                // the scratch holds the whole row range [0, n), and `kd_off` is where this row's first key starts in it
                gpu::kv_derive_range(c, 0, n, mm.k_norm[(size_t) l], rope, kderived, kderived_stride);
                kd = kderived;
                kd_stride = kderived_stride;
                kd_off = 0;
            }
            if (attn == 0)
                gpu::attn_exact(c, q, att, H, D, p0, n, kd, kd_stride, kd_off);
            else
                gpu::attn_split(c, q, att, pos, n, H, D, kd, kd_stride, kd_off);
        }
        if (dense_dp4a) gpu::act_q8(att, xq, H * D, nullptr);
        proj(dense_dp4a, dense_fp32, mm.wo[(size_t) l], att, xq, y, act, act_cap);
        gpu::rms(y, mm.post_attn_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::add2(x, y, x1, N);
        // ---- dense FFN
        gpu::rms(x1, mm.ffn_norm[(size_t) l], h, N, 1, mm.eps);
        if (dense_dp4a) gpu::act_q8(h, xq, N, nullptr);
        if (dense_fp32 && mm.ffn_gate[(size_t) l].type == mm.ffn_up[(size_t) l].type &&
            mm.ffn_gate[(size_t) l].row_bytes == mm.ffn_up[(size_t) l].row_bytes &&
            mm.ffn_gate[(size_t) l].n_in == mm.ffn_up[(size_t) l].n_in &&
            mm.ffn_gate[(size_t) l].n_out == mm.ffn_up[(size_t) l].n_out) {
            const gpu::W& fg = mm.ffn_gate[(size_t) l];
            const gpu::W& fu = mm.ffn_up[(size_t) l];
            gpu::fp32_gemv_pair(fg.type, fg.d, fu.d, fg.row_bytes, h, dg, du, fg.n_in, fg.n_out, nullptr);
        } else {
            proj(dense_dp4a, dense_fp32, mm.ffn_gate[(size_t) l], h, xq, dg, act, act_cap);
            proj(dense_dp4a, dense_fp32, mm.ffn_up[(size_t) l], h, xq, du, act, act_cap);
        }
        gpu::gelu_mul(dg, du, dh, mm.n_ff);
        if (dense_dp4a) gpu::act_q8(dh, xq, mm.n_ff, nullptr);
        proj(dense_dp4a, dense_fp32, mm.ffn_down[(size_t) l], dh, xq, dy, act, act_cap);
        gpu::rms(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, 1, mm.eps);
        // ---- router: the softmax over 128, top-8 (order part of the result), renormalised, times the down scale
        gpu::rms(x1, nullptr, rt, N, 1, mm.eps);
        gpu::scale_mul(rt, 1.0f / std::sqrt((float) N), mm.gate_inp_scale[(size_t) l], N);
        if (dense_fp32) {
            const gpu::W& gi = mm.gate_inp[(size_t) l];
            gpu::fp32_gemv(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, nullptr);
        } else {
            gpu::gemv(mm.gate_inp[(size_t) l], rt, rl, nullptr, 1, 0, false, act, act_cap);
        }
        if (dev_router) {
            // G1b-2: the same curve on the device, so a step has no 30 host round trips.  g4_test_parity's
            // `--router-parity` runs the two against each other on real logits.
            gpu::router(mm.n_expert, K, rl, mm.down_scale[(size_t) l], reinterpret_cast<int32_t*>(ids), wts);
        } else {
            std::vector<float> r((size_t) mm.n_expert), dsc((size_t) mm.n_expert);
            G4CK(cudaMemcpy(r.data(), rl, r.size() * 4, cudaMemcpyDeviceToHost));
            G4CK(cudaMemcpy(dsc.data(), mm.down_scale[(size_t) l], dsc.size() * 4, cudaMemcpyDeviceToHost));
            const float mx = *std::max_element(r.begin(), r.end());
            double sum = 0;
            for (float& val : r) {
                val = (float) std::exp((double) (val - mx));
                sum += (double) val;
            }
            for (float& val : r) val = (float) ((double) val / sum);
            std::vector<int> idx((size_t) mm.n_expert);
            for (int i = 0; i < (int) idx.size(); ++i) idx[(size_t) i] = i;
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return r[(size_t) a] > r[(size_t) b] || (r[(size_t) a] == r[(size_t) b] && a < b);
            });
            std::vector<float> w((size_t) K);
            float ws = 0;
            for (int i = 0; i < K; ++i) ws += (w[(size_t) i] = r[(size_t) idx[(size_t) i]]);
            for (int i = 0; i < K; ++i) w[(size_t) i] = w[(size_t) i] / ws * dsc[(size_t) idx[(size_t) i]];
            G4CK(cudaMemcpy(ids, idx.data(), (size_t) K * sizeof(int), cudaMemcpyHostToDevice));
            G4CK(cudaMemcpy(wts, w.data(), (size_t) K * 4, cudaMemcpyHostToDevice));
        }
        // ---- routed experts: [gate | up] fused, GeGLU, down, the weighted sum
        gpu::rms(x1, mm.pre_ffw_norm_2[(size_t) l], he, N, 1, mm.eps);
        if (mm.tier) {
            // The tier's placement: the 8 picks' own blobs (a resident arena slot, or a cold expert DMA-staged into the
            // dedicated buffer), then one grouped gate/up + GeGLU + down.  A tier is NOT compatible with the whole-layer
            // `gate_up` / `down` views - those are one layer's 128 experts at one stride, and the arena holds a
            // per-layer-sized set of individual experts - so the tier always goes through this path.
            experts(l);
        } else {
            gpu::gemv(mm.gate_up[(size_t) l], he, egu, ids, K, 0, true, act, act_cap);
            gpu::geglu(egu, (size_t) 2 * mm.n_ff_exp, (size_t) mm.n_ff_exp, eh, mm.n_ff_exp, K);
            gpu::gemv(mm.down[(size_t) l], eh, ey, ids, K, (size_t) mm.n_ff_exp, true, act, act_cap);
        }
        gpu::moe_sum(ey, wts, K, my, N);
        gpu::rms(my, mm.post_ffw_norm_2[(size_t) l], my, N, 1, mm.eps);
        // ---- combine
        gpu::add2(dy, my, y, N);
        gpu::rms(y, mm.post_ffw_norm[(size_t) l], y, N, 1, mm.eps);
        gpu::resid_scale(x1, y, mm.out_scale[(size_t) l], x, N);
        if (layers) G4CK(cudaMemcpy(layers + (size_t) l * N, x, (size_t) N * 4, cudaMemcpyDeviceToDevice));
    }
    gpu::rms(x, mm.out_norm, h, N, 1, mm.eps);
    if (d_tap) G4CK(cudaMemcpy(d_tap, h, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice));
    if (mm.bp_head.active()) {
        gpu::bp422_full_logits_row(mm.bp_head, h, mm.softcap, logits, nullptr);
    } else if (dense_dp4a) {
        gpu::act_q8(h, xq, N, nullptr);
        gpu::mmvq(mm.head.type, mm.head.d, xq, logits, mm.head.n_in, mm.head.n_out, nullptr);
        if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    } else if (dense_fp32) {
        gpu::fp32_gemv(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, nullptr);
        if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    } else {
        gpu::gemv(mm.head, h, logits, nullptr, 1, 0, true, act, act_cap);
        if (mm.softcap > 0) gpu::softcap(logits, mm.softcap, mm.n_vocab);
    }
    G4CK(cudaDeviceSynchronize());
    logits_full_mask = 1u;
    last_verify_row = 0;
    if (verify_cap > 1) history.push_back((int32_t) tok);
    ++pos;   // one position per call, after all 30 layers (g4ref's forward() increments once at the end)
}

void G4State::prefill(const int32_t* toks, int n) {
    if (n <= 0 || !toks) return;
    // Expand any single `<|image|>` placeholder tokens staged by `load_images()` on GENI (matching Qwen4's
    // `allow_expand_single_pad = true`).
    std::vector<int32_t> expanded_toks;
    if (!pending_expansions.empty()) {
        size_t exp_idx = 0;
        while (exp_idx < pending_expansions.size() && pending_expansions[exp_idx].expanded_pos < pos) {
            ++exp_idx;
        }
        if (exp_idx < pending_expansions.size()) {
            const int32_t img_tok = m->image_token_id;
            int64_t extra = 0;
            for (size_t e = exp_idx; e < pending_expansions.size(); ++e) {
                if (pending_expansions[e].cells > 1) extra += (int64_t) (pending_expansions[e].cells - 1);
            }
            expanded_toks.reserve((size_t) n + (size_t) extra);
            for (int i = 0; i < n; ++i) {
                const int cur_pos = pos + (int) expanded_toks.size();
                if (exp_idx < pending_expansions.size() && toks[i] == img_tok &&
                    cur_pos == pending_expansions[exp_idx].expanded_pos) {
                    const int cells = pending_expansions[exp_idx].cells;
                    expanded_toks.insert(expanded_toks.end(), (size_t) cells, img_tok);
                    ++exp_idx;
                } else {
                    expanded_toks.push_back(toks[i]);
                }
            }
            if (pos + (int) expanded_toks.size() > ctx) {
                std::fprintf(stderr, "slenderengine: expanded multimodal prompt (%d tokens at pos %d) exceeds context (%d)\n",
                             (int) expanded_toks.size(), pos, ctx);
                clear_images();
                return;
            }
            toks = expanded_toks.data();
            n = (int) expanded_toks.size();
        }
    }
    bool has_active_images = false;
    for (const G4PrefillImageSpan& sp : pending_images) {
        if (sp.n_rows > 0 && sp.d_embd != nullptr && sp.pos < pos + n && sp.pos + sp.n_rows > pos) {
            has_active_images = true;
            break;
        }
    }
    if (!has_active_images &&
        (!batch_prefill || !dense_fp32 || attn != 3 || n <= 4 || capture_layers || picks ||
         !rope_tab_swa.lo || !rope_tab_full.lo)) {
        for (int i = 0; i < n; ++i) forward((int) toks[i]);
        if (!pending_images.empty()) {
            bool all_done = true;
            for (const G4PrefillImageSpan& sp : pending_images) {
                if (sp.pos + sp.n_rows > pos) {
                    all_done = false;
                    break;
                }
            }
            if (all_done) clear_images();
        }
        return;
    }
    if (has_active_images && (!rope_tab_swa.lo || !rope_tab_full.lo)) {
        for (int l = 0; l < m->n_layers; ++l) {
            if (m->swa[(size_t) l] && !rope_tab_swa.lo) rope_tab_swa = gpu::rope_tab_build(m->rope(l), ctx);
            else if (!m->swa[(size_t) l] && !rope_tab_full.lo) rope_tab_full = gpu::rope_tab_build(m->rope(l), ctx);
        }
    }
    if (last_on_stream) {
        G4CK(cudaStreamSynchronize(stream));
        last_on_stream = false;
    }
    const G4Model& mm = *m;
    G4PrefillModelView mv;
    mv.n_layers = mm.n_layers;
    mv.N = mm.N;
    mv.n_head = mm.n_head;
    mv.n_expert = mm.n_expert;
    mv.top_k = mm.top_k;
    mv.n_ff = mm.n_ff;
    mv.n_ff_exp = mm.n_ff_exp;
    mv.n_vocab = mm.n_vocab;
    mv.window = mm.window;
    mv.hd_full = mm.hd_full;
    mv.hd_swa = mm.hd_swa;
    mv.eps = mm.eps;
    mv.softcap = mm.softcap;
    mv.n_kv = mm.n_kv.data();
    mv.swa = mm.swa.data();
    mv.wq = mm.wq.data();
    mv.wk = mm.wk.data();
    mv.wv = mm.wv.data();
    mv.wo = mm.wo.data();
    mv.ffn_gate = mm.ffn_gate.data();
    mv.ffn_up = mm.ffn_up.data();
    mv.ffn_down = mm.ffn_down.data();
    mv.gate_inp = mm.gate_inp.data();
    mv.attn_norm = mm.attn_norm.data();
    mv.post_attn_norm = mm.post_attn_norm.data();
    mv.q_norm = mm.q_norm.data();
    mv.k_norm = mm.k_norm.data();
    mv.ffn_norm = mm.ffn_norm.data();
    mv.post_ffw_norm = mm.post_ffw_norm.data();
    mv.post_ffw_norm_1 = mm.post_ffw_norm_1.data();
    mv.post_ffw_norm_2 = mm.post_ffw_norm_2.data();
    mv.pre_ffw_norm_2 = mm.pre_ffw_norm_2.data();
    mv.gate_inp_scale = mm.gate_inp_scale.data();
    mv.down_scale = mm.down_scale.data();
    mv.out_scale = mm.out_scale.data();
    mv.out_norm = mm.out_norm;
    mv.embd = mm.embd;
    mv.head = mm.head;
    mv.gu_type = mm.gu_type.data();
    mv.d_type = mm.d_type.data();
    mv.exp_bytes = mm.exp_bytes.data();
    mv.tier = mm.tier.get();
    mv.gate_up = mm.gate_up.data();
    mv.down = mm.down.data();

    void* borrowed_slru = nullptr;
    size_t borrowed_slru_bytes = 0;
    struct SlruReturnGuard {
        G4Tier* tier = nullptr;
        ~SlruReturnGuard() { if (tier) tier->return_slru_arena(); }
    } slru_guard;
    if (mm.tier && mm.tier->borrow_slru_arena(borrowed_slru, borrowed_slru_bytes, stream, copy_stream)) {
        slru_guard.tier = mm.tier.get();
    }

    std::string err;
    const bool ok = prefill_ws.run(mv, kv.data(),
                                   rope_tab_swa.lo, rope_tab_swa.hi, rope_tab_swa.n_pairs,
                                   rope_tab_full.lo, rope_tab_full.hi, rope_tab_full.n_pairs,
                                   toks, n, pos, x, reserve_bytes, stream, copy_stream, err,
                                   has_active_images ? pending_images.data() : nullptr,
                                   has_active_images ? (int) pending_images.size() : 0,
                                   borrowed_slru, borrowed_slru_bytes);
    if (!ok) {
        if (has_active_images) {
            std::fprintf(stderr, "slenderengine: vision prefill failed (%s)\n", err.c_str());
            clear_images();
            return;
        }
        std::fprintf(stderr, "slenderengine: batched prefill fallback to single-token (%s)\n", err.c_str());
        for (int i = 0; i < n; ++i) forward((int) toks[i]);
        return;
    }
    pos += n;
    // Immediately free transient `d_img_embd` once all staged image spans have been consumed into KV cache (0 MiB VRAM at rest).
    if (!pending_images.empty()) {
        bool all_done = true;
        for (const G4PrefillImageSpan& sp : pending_images) {
            if (sp.pos + sp.n_rows > pos) {
                all_done = false;
                break;
            }
        }
        if (all_done) clear_images();
    }
    if (verify_cap > 1) history.insert(history.end(), toks, toks + n);
    const int N = mm.N;
    gpu::rms_fast(x, mm.out_norm, h, N, 1, mm.eps, stream);
    if (d_tap) G4CK(cudaMemcpyAsync(d_tap, h, (size_t) N * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    if (mm.bp_head.active()) {
        gpu::bp422_argmax_batch(mm.bp_head, h, 1, mm.softcap, logits, d_blk_val, d_blk_idx, d_argmax, bp_scratch,
                                stream);
        logits_full_mask = 0u;
    } else {
        gpu::fp32_gemv(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, stream);
        gpu::softcap_and_argmax_fast(logits, mm.softcap, mm.n_vocab, d_blk_val, d_blk_idx, d_argmax, stream);
        logits_full_mask = 1u;
    }
    last_on_stream = true;
    has_gpu_argmax = true;
    last_verify_row = 0;
}

/// Tier 2: Graph-capturable multi-token verify body (`T = 1..8`, reads `d_vtoks` and `d_args->pos` when `use_d_args`).
/// Uses hybrid GPU-hit + CPU-doorbell cold MoE when `mm.cpu_experts != nullptr` (zero host sync across all 30 layers!).
void G4State::forward_verify_body(int T, int n_bucket, bool use_d_args) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    const int n_sel = T * K;
    const G4StepArgs* da = use_d_args ? d_args : nullptr;

    gpu::embed_rows_small(mm.embd, d_vtoks, T, std::sqrt((float) N), x, stream);

    for (int l = 0; l < mm.n_layers; ++l) {
        const bool sw = mm.swa[(size_t) l] != 0;
        const int H = mm.n_head, D = mm.hd(l);
        const G4Rope rope = mm.rope(l);
        const G4KvLayer& c = kv[(size_t) l];
        const bool has_v = mm.wv[(size_t) l].d != nullptr;
        // ---- batched attention
        gpu::rms_fast(x, mm.attn_norm[(size_t) l], h, N, T, mm.eps, stream);
        const gpu::W& wq = mm.wq[(size_t) l];
        const gpu::W& wk = mm.wk[(size_t) l];
        gpu::fp32_gemm_small(wq.type, wq.d, wq.row_bytes, h, q, wq.n_in, wq.n_out, T, stream);
        gpu::fp32_gemm_small(wk.type, wk.d, wk.row_bytes, h, k, wk.n_in, wk.n_out, T, stream);
        if (has_v) {
            const gpu::W& wv = mm.wv[(size_t) l];
            gpu::fp32_gemm_small(wv.type, wv.d, wv.row_bytes, h, v, wv.n_in, wv.n_out, T, stream);
        }
        const gpu::G4RopeTab* rtab = sw ? &rope_tab_swa : &rope_tab_full;
        gpu::q_norm_rope_batch(q, mm.q_norm[(size_t) l], T, H, D, rope, pos, mm.eps, stream, rtab, da);
        gpu::kv_norm_rope_store_batch(k, v, mm.k_norm[(size_t) l], c, rope, pos, T, !has_v, mm.eps, stream, rtab, da);
        if (has_v) {
            gpu::attn_flash_swa_batch(c, q, att, d_attn_part, H, D, mm.window, pos, T, stream, da);
        } else {
            gpu::attn_flash_global_keqv_batch(c, q, mm.k_norm[(size_t) l], rope_tab_full, att, d_attn_part, H, D,
                                              pos, T, stream, da, n_bucket);
        }
        const gpu::W& wo = mm.wo[(size_t) l];
        gpu::fp32_gemm_small(wo.type, wo.d, wo.row_bytes, att, y, wo.n_in, wo.n_out, T, stream);
        // ---- batched fused post-attn norm + residual + dense/router/expert pre-norms (6 -> 1 launch)
        gpu::post_attn_and_pre_ffn_batch(x, y, mm.post_attn_norm[(size_t) l], mm.ffn_norm[(size_t) l],
                                         mm.gate_inp_scale[(size_t) l], mm.pre_ffw_norm_2[(size_t) l], x1, h, rt, he,
                                         T, N, mm.eps, stream);

        const gpu::W& gi = mm.gate_inp[(size_t) l];
        const gpu::W& fg = mm.ffn_gate[(size_t) l];
        const gpu::W& fu = mm.ffn_up[(size_t) l];
        const gpu::W& fd = mm.ffn_down[(size_t) l];

        if (mm.cpu_experts != nullptr) {
            // Tier 2 hybrid: router & CPU doorbell BEFORE Dense FFN so CPU cold experts overlap with GPU Dense FFN +
            // VRAM-resident experts_grouped inside the captured verify CUDA Graph!
            gpu::fp32_gemm_small(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, T, stream);
            gpu::route_plan_and_ring(rl, mm.down_scale[(size_t) l], he, mm.tier->d_slot_ptrs(l),
                                     mm.tier->d_is_cold(l), mm.tier->d_cold_hits(l),
                                     (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), l, mm.n_expert, K, T, N,
                                     reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok, eptr,
                                     mm.cpu_experts->x_dev(), mm.cpu_experts->ids_dev(), mm.cpu_experts->bell_dev(),
                                     mm.cpu_experts->d_seq(), mm.cpu_experts->d_layer_rang(), stream);
            if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                gpu::fp32_gemm_small_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, T, stream);
            } else {
                gpu::fp32_gemm_small(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, T, stream);
                gpu::fp32_gemm_small(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, T, stream);
                gpu::gelu_mul_fast(dg, du, dh, T * mm.n_ff, stream);
            }
            gpu::fp32_gemm_small(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, T, stream);
            gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, T, mm.eps, stream);
            gpu::act_q8_rows(he, T, N, xq, stream);
            gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok,
                                 n_sel, mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey,
                                 stream);
            gpu::post_moe_combine_hybrid(x1, dy, ey, mm.cpu_experts->out_dev(), reinterpret_cast<int32_t*>(ids),
                                         mm.tier->d_is_cold(l), wts, mm.post_ffw_norm_2[(size_t) l],
                                         mm.post_ffw_norm[(size_t) l], mm.out_scale[(size_t) l],
                                         mm.cpu_experts->bell_dev(), mm.cpu_experts->d_layer_rang(), x, T, N, K,
                                         mm.eps, stream);
        } else {
            // All-VRAM (or SLENDER_G4_CPU_MOE=0 Path A): zero host sync across all 30 layers
            if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                gpu::fp32_gemm_small_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, T, stream);
            } else {
                gpu::fp32_gemm_small(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, T, stream);
                gpu::fp32_gemm_small(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, T, stream);
                gpu::gelu_mul_fast(dg, du, dh, T * mm.n_ff, stream);
            }
            gpu::fp32_gemm_small(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, T, stream);
            gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, T, mm.eps, stream);
            gpu::fp32_gemm_small(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, T, stream);
            gpu::route_and_plan_batch(rl, mm.down_scale[(size_t) l], mm.tier->d_slot_ptrs(l), mm.tier->d_is_cold(l),
                                      (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), mm.n_expert, K, T,
                                      reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok,
                                      eptr, stream, mm.tier->d_cold_hits(l));
            gpu::act_q8_rows(he, T, N, xq, stream);
            gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok,
                                 n_sel, mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey,
                                 stream);
            gpu::post_moe_combine_batch(x1, dy, ey, wts, mm.post_ffw_norm_2[(size_t) l], mm.post_ffw_norm[(size_t) l],
                                        mm.out_scale[(size_t) l], x, T, N, K, mm.eps, stream);
        }
    }

    gpu::rms_fast(x, mm.out_norm, h, N, T, mm.eps, stream);
    if (mm.bp_head.active()) {
        gpu::bp422_argmax_batch(mm.bp_head, h, T, mm.softcap, logits, d_blk_val, d_blk_idx, d_argmax, bp_scratch,
                                stream);
    } else {
        gpu::fp32_gemm_small(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, T,
                             stream);
        gpu::softcap_and_argmax_batch(logits, mm.softcap, mm.n_vocab, T, d_blk_val, d_blk_idx, d_argmax, stream);
    }
}

/// M6: Batched multi-token verify forward (`T = 1..8`, 0-ULP row-invariant with `T = 1`).
/// Leaves post-`out_norm` hidden states in `h[0..T-1][N]`, logits (or half2 BP bounds) in `logits[0..T-1][n_vocab]`,
/// and writes greedy predictions into `preds[0..T-1]`.  Does NOT advance `pos` (caller commits `n_acc + 1`).
void G4State::forward_verify(const int32_t* vtoks, int T, int32_t* preds) {
    const G4Model& mm = *m;
    const int N = mm.N, K = mm.top_k;
    const int n_sel = T * K;
    static constexpr int kBucketsFlash[kNumBuckets] = {
        128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144
    };
    for (int t = 0; t < T; ++t) h_vtoks[t] = vtoks[t];

    const bool fast_path_a =
        (mm.cpu_experts != nullptr) || (mm.tier->plan().cold == 0) || (rolling_rho >= (T > 1 ? 0.992 : 0.94));

    if (fast_path_a) {
        if (mm.cpu_experts != nullptr) mm.cpu_experts->wake();
        if (use_graph_opt && T >= 1 && T <= gpu::kMaxVerify) {
            if (args_idx == 0 && last_on_stream) {
                G4CK(cudaStreamSynchronize(stream));
            }
            G4StepArgs* slot = &h_args[args_idx];
            args_idx = (args_idx + 1) & (kArgsRing - 1);
            slot->tok = vtoks[0];
            slot->pos = pos;
            slot->pad0 = 0;
            slot->pad1 = 0;
            int bidx = kNumBuckets - 1;
            for (int i = 0; i < kNumBuckets; ++i) {
                if (kBucketsFlash[i] >= pos + T) {
                    bidx = i;
                    break;
                }
            }
            const int B = (std::min)(kBucketsFlash[bidx], ctx);
            if (!verify_graph_exec[T - 1][bidx]) {
                G4CK(cudaStreamSynchronize(stream));
                G4CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                forward_verify_body(T, B, true);
                cudaGraph_t g = nullptr;
                G4CK(cudaStreamEndCapture(stream, &g));
                G4CK(cudaGraphInstantiate(&verify_graph_exec[T - 1][bidx], g, nullptr, nullptr, 0));
                G4CK(cudaGraphDestroy(g));
            }
            G4CK(cudaMemcpyAsync(d_args, slot, sizeof(G4StepArgs), cudaMemcpyHostToDevice, stream));
            G4CK(cudaMemcpyAsync(d_vtoks, h_vtoks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            G4CK(cudaGraphLaunch(verify_graph_exec[T - 1][bidx], stream));
        } else {
            G4CK(cudaMemcpyAsync(d_vtoks, h_vtoks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_verify_body(T, pos + T, false);
        }
    } else {
        // Fallback Tier 1 Fast Path B (only when SLENDER_G4_CPU_MOE=0 and high miss): 2-stream PCIe DMA behind Dense FFN
        G4CK(cudaMemcpyAsync(d_vtoks, h_vtoks, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        gpu::embed_rows_small(mm.embd, d_vtoks, T, std::sqrt((float) N), x, stream);

        for (int l = 0; l < mm.n_layers; ++l) {
            const bool sw = mm.swa[(size_t) l] != 0;
            const int H = mm.n_head, D = mm.hd(l);
            const G4Rope rope = mm.rope(l);
            const G4KvLayer& c = kv[(size_t) l];
            const bool has_v = mm.wv[(size_t) l].d != nullptr;
            gpu::rms_fast(x, mm.attn_norm[(size_t) l], h, N, T, mm.eps, stream);
            const gpu::W& wq = mm.wq[(size_t) l];
            const gpu::W& wk = mm.wk[(size_t) l];
            gpu::fp32_gemm_small(wq.type, wq.d, wq.row_bytes, h, q, wq.n_in, wq.n_out, T, stream);
            gpu::fp32_gemm_small(wk.type, wk.d, wk.row_bytes, h, k, wk.n_in, wk.n_out, T, stream);
            if (has_v) {
                const gpu::W& wv = mm.wv[(size_t) l];
                gpu::fp32_gemm_small(wv.type, wv.d, wv.row_bytes, h, v, wv.n_in, wv.n_out, T, stream);
            }
            const gpu::G4RopeTab* rtab = sw ? &rope_tab_swa : &rope_tab_full;
            gpu::q_norm_rope_batch(q, mm.q_norm[(size_t) l], T, H, D, rope, pos, mm.eps, stream, rtab);
            gpu::kv_norm_rope_store_batch(k, v, mm.k_norm[(size_t) l], c, rope, pos, T, !has_v, mm.eps, stream, rtab);
            if (has_v) {
                gpu::attn_flash_swa_batch(c, q, att, d_attn_part, H, D, mm.window, pos, T, stream);
            } else {
                gpu::attn_flash_global_keqv_batch(c, q, mm.k_norm[(size_t) l], rope_tab_full, att, d_attn_part, H, D,
                                                  pos, T, stream);
            }
            const gpu::W& wo = mm.wo[(size_t) l];
            gpu::fp32_gemm_small(wo.type, wo.d, wo.row_bytes, att, y, wo.n_in, wo.n_out, T, stream);
            gpu::post_attn_and_pre_ffn_batch(x, y, mm.post_attn_norm[(size_t) l], mm.ffn_norm[(size_t) l],
                                             mm.gate_inp_scale[(size_t) l], mm.pre_ffw_norm_2[(size_t) l], x1, h, rt, he,
                                             T, N, mm.eps, stream);

            const gpu::W& gi = mm.gate_inp[(size_t) l];
            const gpu::W& fg = mm.ffn_gate[(size_t) l];
            const gpu::W& fu = mm.ffn_up[(size_t) l];
            const gpu::W& fd = mm.ffn_down[(size_t) l];
            const bool overlap_cold = mm.tier->layer_cold_count(l) > 0;

            if (overlap_cold) {
                gpu::fp32_gemm_small(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, T, stream);
                gpu::route_and_plan_batch(rl, mm.down_scale[(size_t) l], mm.tier->d_slot_ptrs(l), mm.tier->d_is_cold(l),
                                          (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), mm.n_expert, K, T,
                                          reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok,
                                          eptr, stream, mm.tier->d_cold_hits(l));
                G4CK(cudaMemcpyAsync(h_ids_pin, ids, (size_t) n_sel * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                G4CK(cudaEventRecord(ev_router_done, stream));
                if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                    gpu::fp32_gemm_small_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, T,
                                                    stream);
                } else {
                    gpu::fp32_gemm_small(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, T, stream);
                    gpu::fp32_gemm_small(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, T, stream);
                    gpu::gelu_mul_fast(dg, du, dh, T * mm.n_ff, stream);
                }
                gpu::fp32_gemm_small(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, T, stream);
                gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, T, mm.eps, stream);
                gpu::act_q8_rows(he, T, N, xq, stream);
                G4CK(cudaEventSynchronize(ev_router_done));
                int32_t sorted_ids[gpu::kMaxVerify * kMaxTopK];
                for (int i = 0; i < n_sel; ++i) sorted_ids[i] = h_ids_pin[i];
                for (int i = 1; i < n_sel; ++i) {
                    const int32_t key = sorted_ids[i];
                    int j = i - 1;
                    while (j >= 0 && sorted_ids[j] > key) {
                        sorted_ids[j + 1] = sorted_ids[j];
                        --j;
                    }
                    sorted_ids[j + 1] = key;
                }
                const size_t blob = mm.exp_bytes[(size_t) l];
                const int max_slabs = mm.tier->cold_slab_count();
                int ng = 0;
                int n_cold_staged = 0;
                for (int i = 0; i < n_sel;) {
                    const int32_t id = sorted_ids[i];
                    const G4TierSlot& sl = mm.tier->slot(l, id);
                    if (sl.dev) {
                        h_eptr_pin[ng] = (uint64_t) sl.dev;
                    } else if (n_cold_staged < max_slabs) {
                        const uint64_t slab = mm.tier->cold_slabs_host()[(size_t) n_cold_staged];
                        G4CK(cudaMemcpyAsync((void*) slab, sl.host, blob, cudaMemcpyHostToDevice, copy_stream));
                        h_eptr_pin[ng] = slab;
                        ++n_cold_staged;
                    } else {
                        h_eptr_pin[ng] = (uint64_t) sl.dev_mapped;
                    }
                    ++ng;
                    while (i < n_sel && sorted_ids[i] == id) ++i;
                }
                if (n_cold_staged > 0) {
                    G4CK(cudaMemcpyAsync(eptr, h_eptr_pin, (size_t) ng * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                         copy_stream));
                    G4CK(cudaEventRecord(ev_dma_done, copy_stream));
                    G4CK(cudaStreamWaitEvent(stream, ev_dma_done, 0));
                }
            } else {
                if (fg.type == fu.type && fg.row_bytes == fu.row_bytes && fg.n_in == fu.n_in && fg.n_out == fu.n_out) {
                    gpu::fp32_gemm_small_pair_geglu(fg.type, fg.d, fu.d, fg.row_bytes, h, dh, fg.n_in, fg.n_out, T,
                                                    stream);
                } else {
                    gpu::fp32_gemm_small(fg.type, fg.d, fg.row_bytes, h, dg, fg.n_in, fg.n_out, T, stream);
                    gpu::fp32_gemm_small(fu.type, fu.d, fu.row_bytes, h, du, fu.n_in, fu.n_out, T, stream);
                    gpu::gelu_mul_fast(dg, du, dh, T * mm.n_ff, stream);
                }
                gpu::fp32_gemm_small(fd.type, fd.d, fd.row_bytes, dh, dy, fd.n_in, fd.n_out, T, stream);
                gpu::rms_fast(dy, mm.post_ffw_norm_1[(size_t) l], dy, N, T, mm.eps, stream);
                gpu::fp32_gemm_small(gi.type, gi.d, gi.row_bytes, rt, rl, gi.n_in, gi.n_out, T, stream);
                gpu::route_and_plan_batch(rl, mm.down_scale[(size_t) l], mm.tier->d_slot_ptrs(l), mm.tier->d_is_cold(l),
                                          (uint64_t) mm.exp_bytes[(size_t) l], mm.tier->d_stats(), mm.n_expert, K, T,
                                          reinterpret_cast<int32_t*>(ids), wts, grp_start, n_groups, ent_dst, ent_tok,
                                          eptr, stream, mm.tier->d_cold_hits(l));
                gpu::act_q8_rows(he, T, N, xq, stream);
            }

            gpu::experts_grouped(reinterpret_cast<const void* const*>(eptr), grp_start, n_groups, ent_dst, ent_tok,
                                 n_sel, mm.n_ff_exp, N, mm.gu_type[(size_t) l], mm.d_type[(size_t) l], xq, escr, ey,
                                 stream);
            gpu::post_moe_combine_batch(x1, dy, ey, wts, mm.post_ffw_norm_2[(size_t) l], mm.post_ffw_norm[(size_t) l],
                                        mm.out_scale[(size_t) l], x, T, N, K, mm.eps, stream);
        }

        gpu::rms_fast(x, mm.out_norm, h, N, T, mm.eps, stream);
        if (mm.bp_head.active()) {
            gpu::bp422_argmax_batch(mm.bp_head, h, T, mm.softcap, logits, d_blk_val, d_blk_idx, d_argmax, bp_scratch,
                                    stream);
        } else {
            gpu::fp32_gemm_small(mm.head.type, mm.head.d, mm.head.row_bytes, h, logits, mm.head.n_in, mm.head.n_out, T,
                                 stream);
            gpu::softcap_and_argmax_batch(logits, mm.softcap, mm.n_vocab, T, d_blk_val, d_blk_idx, d_argmax, stream);
        }
    }

    logits_full_mask = mm.bp_head.active() ? 0u : ((1u << T) - 1u);
    last_verify_row = 0;
    last_on_stream = true;
    has_gpu_argmax = true;
    if (preds != nullptr) {
        G4CK(cudaMemcpyAsync(h_argmax, d_argmax, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        G4CK(cudaStreamSynchronize(stream));
        for (int t = 0; t < T; ++t) preds[t] = h_argmax[t];
    }
}

bool G4State::topk(int row, int k, std::vector<std::pair<int, float>>& cands, const int32_t* p_ids, int n_ids,
                   std::vector<float>& vals) {
    const int n = m->n_vocab;
    const int eff_row = (row == 0) ? last_verify_row : row;
    if (eff_row < 0 || eff_row >= verify_cap || k <= 0 || k > gpu::kTopKMax || n_ids < 0 || n_ids > gpu::kTopKMax) {
        return false;
    }
    const int kk = (std::min)(k, n);
    if (!tk_a) {
        const size_t cap = (size_t) ((n + gpu::kTopKChunk - 1) / gpu::kTopKChunk) * (size_t) gpu::kTopKMax;
        G4CK(cudaMalloc(&tk_a, cap * sizeof(uint64_t)));
        G4CK(cudaMalloc(&tk_b, cap * sizeof(uint64_t)));
        G4CK(cudaMalloc(&tk_did, (size_t) gpu::kTopKMax * sizeof(int32_t)));
        G4CK(cudaMalloc(&tk_dv, (size_t) gpu::kTopKMax * sizeof(float)));
        G4CK(cudaHostAlloc((void**) &tk_h, (size_t) gpu::kTopKMax * sizeof(uint64_t), cudaHostAllocDefault));
        G4CK(cudaHostAlloc((void**) &tk_hid, (size_t) gpu::kTopKMax * sizeof(int32_t), cudaHostAllocDefault));
        G4CK(cudaHostAlloc((void**) &tk_hv, (size_t) gpu::kTopKMax * sizeof(float), cudaHostAllocDefault));
    }
    const cudaStream_t s = last_on_stream ? stream : nullptr;
    const float* lrow = logits + (size_t) eff_row * (size_t) n;
    if (n_ids > 0 && p_ids != nullptr) {
        std::memcpy(tk_hid, p_ids, (size_t) n_ids * sizeof(int32_t));
        G4CK(cudaMemcpyAsync(tk_did, tk_hid, (size_t) n_ids * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    }
    const uint64_t* d_out = nullptr;
    if (m->bp_head.active() && ((logits_full_mask & (1u << eff_row)) == 0u)) {
        d_out = gpu::bp422_topk_row(m->bp_head, h + (size_t) eff_row * (size_t) m->N, m->softcap, lrow, kk, tk_a, tk_b,
                                    tk_did, n_ids, tk_dv, bp_scratch, s);
    } else {
        d_out = gpu::topk_row(lrow, n, kk, tk_a, tk_b, tk_did, n_ids, tk_dv, s);
    }
    if (n_ids > 0 && p_ids != nullptr) {
        G4CK(cudaMemcpyAsync(tk_hv, tk_dv, (size_t) n_ids * sizeof(float), cudaMemcpyDeviceToHost, s));
    }
    G4CK(cudaMemcpyAsync(tk_h, d_out, (size_t) kk * sizeof(uint64_t), cudaMemcpyDeviceToHost, s));
    if (s) G4CK(cudaStreamSynchronize(s));
    else G4CK(cudaDeviceSynchronize());

    cands.clear();
    cands.reserve((size_t) kk);
    for (int i = 0; i < kk; ++i) {
        const uint64_t key = tk_h[i];
        const int id = (int) (uint32_t) (key & 0xffffffffull);
        uint32_t o = ~(uint32_t) (key >> 32);
        o = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
        float v = 0.0f;
        std::memcpy(&v, &o, sizeof(float));
        cands.emplace_back(id, v);
    }
    if (n_ids > 0 && p_ids != nullptr) {
        vals.assign(tk_hv, tk_hv + n_ids);
    } else {
        vals.clear();
    }
    return true;
}

int G4State::spec_step(int cur_tok, int32_t* out_toks, int max_out, int* out_n_drafted,
                       const std::function<void(const int32_t*, int)>& on_drafts,
                       const std::function<int(int)>* sample_row,
                       const std::atomic<bool>* cancel) {
    if (out_n_drafted) *out_n_drafted = 0;
    if (max_out <= 0 || !out_toks) return 0;
    const G4Model& mm = *m;
    auto fallback_single = [&]() -> int {
        forward(cur_tok);
        if (sample_row) {
            out_toks[0] = (int32_t) (*sample_row)(0);
        } else if (has_gpu_argmax) {
            G4CK(cudaMemcpyAsync(h_argmax, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            G4CK(cudaStreamSynchronize(stream));
            out_toks[0] = h_argmax[0];
        } else {
            static thread_local std::vector<float> lg;
            lg.resize((size_t) mm.n_vocab);
            G4CK(cudaMemcpy(lg.data(), logits, lg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            int best = 0;
            for (int i = 1; i < (int) lg.size(); ++i)
                if (lg[(size_t) i] > lg[(size_t) best]) best = i;
            out_toks[0] = (int32_t) best;
        }
        return 1;
    };
    const bool eligible = mm.mtp != nullptr && mm.tier != nullptr && verify_cap >= 2 && pos > 0 &&
                          (pos + 2 < ctx) && max_out > 1 && dense_fp32 && attn == 3 && !capture_layers && !picks &&
                          last_swa >= 0 && last_full >= 0 && d_tap != nullptr &&
                          rope_tab_swa.lo != nullptr && rope_tab_full.lo != nullptr;
    if (!eligible) {
        return fallback_single();
    }

    if (!rho_inited) {
        rolling_rho = mm.tier->resident_frac();
        rho_inited = true;
    }

    const int K_max = (std::min)(gpu::kMaxVerify - 1, (std::min)(max_out - 1, ctx - pos - 1));
    const int K = (std::min)(draft_n, K_max);
    if (K <= 0) {
        return fallback_single();
    }

    // ADAPT_FETCH=2: Before MTP draft + batched verify, commit any completed copy_stream SLRU DMAs and launch next
    // high-`nt` / hot cold expert fetches on copy_stream so PCIe DMA overlaps with MTP draft + GPU hits + CPU GeGLU!
    const bool use_adapt_fetch =
        (adapt_fetch_mode > 0) && (mm.cpu_experts != nullptr) && (mm.tier->slru_slots() > 0) &&
        (mm.tier->plan().cold > 0);
    if (use_adapt_fetch) {
        const bool stream_idle = !step_ev_recorded || (cudaEventQuery(ev_step_done) == cudaSuccess);
        if (stream_idle) {
            mm.tier->adapt_poll_commit(stream, /*force_sync=*/false);
            if (!mm.tier->adapt_inflight()) {
                const long long wc = mm.cpu_experts->drain_cold_cands(adapt_cands);
                if (adapt_window_steps > 0) {
                    const long long wp =
                        (long long) adapt_window_steps * (long long) mm.n_layers * (long long) mm.top_k;
                    if (wp > 0) {
                        const double wrho = (std::max)(0.0, 1.0 - (double) wc / (double) wp);
                        rolling_rho = has_rho_sample ? (0.4 * rolling_rho + 0.6 * wrho) : wrho;
                        has_rho_sample = true;
                    }
                    adapt_window_steps = 0;
                }
                if (!adapt_cands.empty()) {
                    const bool filling = mm.tier->slru_used() < mm.tier->slru_slots();
                    mm.tier->adapt_start_fetch(stream, copy_stream, adapt_cands, filling ? 4 : 2);
                }
            }
        }
    }

    // Step 1: Run Gemma 4 Assistant MTP drafter for K tokens at anchor `pos`
    G4MtpDraftOut draft_out{};
    mm.mtp->draft(cur_tok, pos, K, mm.embd, d_tap,
                  kv[(size_t) last_swa], kv[(size_t) last_full], mm.k_norm[(size_t) last_full],
                  rope_tab_swa.lo, rope_tab_swa.hi, rope_tab_swa.n_pairs,
                  rope_tab_full.lo, rope_tab_full.hi, rope_tab_full.n_pairs,
                  mm.softcap, draft_out, stream);

    // Step 2: Confidence early-exit truncation
    int32_t draft_toks[gpu::kMaxVerify];
    int K_use = 0;
    if (draft_out.n_draft > 0 && draft_out.conf[0] >= 0.10f) {
        K_use = 1;
        while (K_use < draft_out.n_draft && K_use < K && draft_out.conf[K_use] >= draft_pmin) {
            ++K_use;
        }
        for (int j = 0; j < K_use; ++j) draft_toks[j] = draft_out.tok[j];
    }

    // Step 3: Zero-cost lossless 4-gram suffix booster (extends window up to K_max <= 7 on repetitive spans)
    if (K_use < K_max && history.size() >= 4) {
        const int32_t k0 = history[history.size() - 3];
        const int32_t k1 = history[history.size() - 2];
        const int32_t k2 = history[history.size() - 1];
        const int32_t k3 = (int32_t) cur_tok;
        const size_t lim = history.size() - 4;
        const size_t search_beg = (lim > 4096) ? (lim - 4096) : 0;
        for (size_t idx = lim; idx > search_beg; --idx) {
            const size_t i = idx - 1;
            if (history[i] == k0 && history[i + 1] == k1 && history[i + 2] == k2 && history[i + 3] == k3) {
                const size_t avail = history.size() - (i + 4);
                if (avail >= 2) {
                    const int max_ext = (std::min)(K_max, (int) avail);
                    bool agrees = true;
                    for (int j = 0; j < K_use && j < max_ext; ++j) {
                        if (history[i + 4 + (size_t) j] != draft_toks[j]) {
                            agrees = false;
                            break;
                        }
                    }
                    if (agrees && max_ext > K_use) {
                        for (int j = K_use; j < max_ext; ++j) {
                            draft_toks[j] = history[i + 4 + (size_t) j];
                        }
                        K_use = max_ext;
                    }
                }
                break;
            }
        }
    }

    // If drafter confidence was too low and no suffix match boosted it, take fast graph-captured 1-token step
    if (K_use == 0) {
        if (on_drafts) on_drafts(draft_toks, 0);
        const int r = fallback_single();
        ++spec_rounds;
        return r;
    }

    if (out_n_drafted) *out_n_drafted = K_use;
    if (on_drafts) on_drafts(draft_toks, K_use);

    // Step 4: Build verify window [cur_tok, draft_toks[0..K_use-1]] and verify in one batched forward pass
    int32_t vtoks[gpu::kMaxVerify];
    vtoks[0] = (int32_t) cur_tok;
    for (int j = 0; j < K_use; ++j) vtoks[1 + j] = draft_toks[j];
    const int T = K_use + 1;

    int32_t preds[gpu::kMaxVerify];
    const int pos_start = pos;
    forward_verify(vtoks, T, sample_row ? nullptr : preds);

    // Step 5: Exact verification (sampled via `sample_row` when provided, else lossless greedy)
    int n_acc = 0;
    if (sample_row) {
        int32_t t = (int32_t) (*sample_row)(0);
        while (n_acc < K_use && t == draft_toks[n_acc]) {
            out_toks[n_acc] = draft_toks[n_acc];
            ++n_acc;
            t = (int32_t) (*sample_row)(n_acc);
        }
        if (cancel && cancel->load() && n_acc > 0) {
            n_acc = 0;
            t = (int32_t) (*sample_row)(0);
        }
        out_toks[n_acc] = t;
    } else {
        while (n_acc < K_use && preds[n_acc] == draft_toks[n_acc]) {
            out_toks[n_acc] = draft_toks[n_acc];
            ++n_acc;
        }
        if (cancel && cancel->load()) n_acc = 0;
        out_toks[n_acc] = preds[n_acc];
    }
    const int n_emit = n_acc + 1;

    // Step 6: Rewind pos to committed boundary, update history & target_tap (`h[n_acc]`), update counters + SLRU
    pos = pos_start + n_emit;
    for (int j = 0; j < n_emit; ++j) history.push_back(vtoks[j]);
    G4CK(cudaMemcpyAsync(d_tap, h + (size_t) n_acc * (size_t) mm.N, (size_t) mm.N * sizeof(float),
                         cudaMemcpyDeviceToDevice, stream));
    last_verify_row = n_acc;
    last_on_stream = true;
    has_gpu_argmax = true;

    ++spec_rounds;
    spec_drafted += (long long) K_use;
    spec_accepted += (long long) n_acc;

    if (use_adapt_fetch) {
        adapt_window_steps += T;
        G4CK(cudaEventRecord(ev_step_done, stream));
        step_ev_recorded = true;
    } else if (mm.tier->plan().cold > 0) {
        steps_since_promote += T;
        const bool slru_filling = mm.tier->slru_used() < mm.tier->slru_slots();
        const int period = slru_filling ? kPromoteFillPeriod : kPromotePeriod;
        if (steps_since_promote >= period) {
            long long window_cold = 0;
            const int max_promo = slru_filling ? 32 : 4;
            mm.tier->maybe_promote(stream, copy_stream, max_promo, &window_cold);
            const long long window_picks =
                (long long) steps_since_promote * (long long) mm.n_layers * (long long) mm.top_k;
            if (window_picks > 0) {
                const double window_rho = std::max(0.0, 1.0 - (double) window_cold / (double) window_picks);
                rolling_rho = has_rho_sample ? (0.4 * rolling_rho + 0.6 * window_rho) : window_rho;
                has_rho_sample = true;
            }
            steps_since_promote = 0;
        }
    }
    return n_emit;
}

namespace {

uint64_t g4_fnv1a(const void* data, size_t len, uint64_t h = 14695981039346656037ull) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

bool g4_read_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        err = "cannot seek " + path;
        return false;
    }
    const long sz = std::ftell(f);
    if (sz <= 0 || sz > (256l << 20)) {
        std::fclose(f);
        err = "invalid or oversized image file: " + path;
        return false;
    }
    std::rewind(f);
    out.resize((size_t) sz);
    const size_t got = std::fread(out.data(), 1, (size_t) sz, f);
    std::fclose(f);
    if (got != (size_t) sz) {
        out.clear();
        err = "short read on " + path;
        return false;
    }
    return true;
}

}  // namespace

bool G4State::load_images(const std::vector<std::string>& paths, const std::vector<int32_t>& ids,
                          const std::vector<uint64_t>& keys, std::vector<G4ImageRef>& out_refs, std::string& err) {
    clear_images();
    out_refs.clear();
    if (paths.empty()) return true;
    const G4Model& mm = *m;
    const int N = mm.N;
    const int32_t img_tok = mm.image_token_id;

    // Locate contiguous runs of `<|image|>` in `ids`.
    struct Run {
        int pos = 0;
        int len = 0;
    };
    std::vector<Run> runs;
    {
        const int n = (int) ids.size();
        for (int i = 0; i < n;) {
            if (ids[(size_t) i] != img_tok) {
                ++i;
                continue;
            }
            int j = i + 1;
            while (j < n && ids[(size_t) j] == img_tok) ++j;
            runs.push_back({i, j - i});
            i = j;
        }
    }
    if (runs.empty()) {
        err = "prompt contains no <|image|> (" + std::to_string(img_tok) + ") token spans";
        return false;
    }

    // Detect pre-encoded `.sve` (`SVE1` magic 0x31455653) vs raw image files.
    uint32_t magic = 0;
    {
        std::FILE* f = std::fopen(paths[0].c_str(), "rb");
        if (!f) {
            err = "cannot open " + paths[0];
            return false;
        }
        (void) std::fread(&magic, sizeof(uint32_t), 1, f);
        std::fclose(f);
    }

    if (magic == 0x31455653u) {
        struct SveRec {
            int n = 0, nx = 0, ny = 0;
            size_t off = 0;
        };
        std::vector<SveRec> recs;
        std::vector<float> h_rows;
        for (const std::string& p : paths) {
            std::FILE* f = std::fopen(p.c_str(), "rb");
            if (!f) {
                err = "cannot open " + p;
                return false;
            }
            while (true) {
                int32_t hdr[5] = {};
                const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
                if (got == 0) break;
                if (got != 5 || (uint32_t) hdr[0] != 0x31455653u || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                    (int64_t) hdr[2] * (int64_t) hdr[3] != (int64_t) hdr[1] || hdr[4] != N) {
                    std::fclose(f);
                    err = "bad embeddings file " + p + " (expected SVE1 records of width " + std::to_string(N) + ")";
                    return false;
                }
                const size_t off = h_rows.size();
                const size_t cnt = (size_t) hdr[1] * (size_t) N;
                h_rows.resize(off + cnt);
                if (std::fread(h_rows.data() + off, sizeof(float), cnt, f) != cnt) {
                    std::fclose(f);
                    err = "short embeddings file: " + p;
                    return false;
                }
                recs.push_back({hdr[1], hdr[2], hdr[3], off});
            }
            std::fclose(f);
        }
        if (recs.size() != runs.size()) {
            err = "SVE1 record count (" + std::to_string(recs.size()) + ") does not match prompt <|image|> span count (" +
                  std::to_string(runs.size()) + ")";
            return false;
        }
        for (size_t k = 0; k < recs.size(); ++k) {
            if (recs[k].n != runs[k].len) {
                err = "SVE1 image " + std::to_string(k) + " has " + std::to_string(recs[k].n) +
                      " rows but prompt span has " + std::to_string(runs[k].len) + " <|image|> tokens";
                return false;
            }
        }
        const size_t embd_bytes = h_rows.size() * sizeof(float);
        if (cudaMalloc((void**) &d_img_embd, embd_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d_img_embd = nullptr;
            err = "out of VRAM allocating transient image embeddings (" + std::to_string(embd_bytes >> 20) + " MiB)";
            return false;
        }
        d_img_embd_bytes = embd_bytes;
        if (cudaMemcpyAsync(d_img_embd, h_rows.data(), embd_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();
            clear_images();
            err = "cudaMemcpyAsync failed uploading SVE1 embeddings";
            return false;
        }
        for (size_t k = 0; k < recs.size(); ++k) {
            const int64_t grid[3] = {recs[k].n, recs[k].nx, recs[k].ny};
            uint64_t h_key = g4_fnv1a(grid, sizeof(grid));
            if (keys.size() == recs.size()) {
                h_key = g4_fnv1a(&keys[k], sizeof(uint64_t), h_key);
            } else {
                h_key = g4_fnv1a(h_rows.data() + recs[k].off, (size_t) recs[k].n * (size_t) N * sizeof(float), h_key);
            }
            pending_images.push_back({runs[k].pos, recs[k].n, d_img_embd + recs[k].off});
            out_refs.push_back({(int64_t) runs[k].pos, (int64_t) recs[k].n, h_key});
        }
        return true;
    }

#if defined(SLENDER_G4_HAVE_VISION)
    if (!mm.vision_enc || !mm.vision_enc->available()) {
        err = "raw image input requires --mmproj <path> or --vision with mmproj-F16.gguf beside the model";
        return false;
    }
    if (!mm.vision_enc->ensure_staged(err)) {
        err = "vision projector staging failed: " + err;
        return false;
    }
    if (paths.size() != runs.size()) {
        err = "image file count (" + std::to_string(paths.size()) + ") does not match prompt <|image|> span count (" +
              std::to_string(runs.size()) + ")";
        return false;
    }

    const slender::vision::Hparams& hp = mm.vision_enc->hp();
    const size_t K = paths.size();
    std::vector<slender::vision::Image> imgs(K);
    std::vector<slender::vision::Gemma4ImagePlan> plans(K);
    std::vector<uint64_t> hashes(K, 0);
    int max_cells = 0;
    int total_rows = 0;

    for (size_t k = 0; k < K; ++k) {
        std::vector<uint8_t> raw;
        if (!g4_read_file_bytes(paths[k], raw, err)) return false;
        std::vector<uint8_t> alpha;
        if (!slender::vision::decode_image(raw.data(), raw.size(), imgs[k], err, slender::vision::kMaxImagePixels,
                                          &alpha)) {
            err = paths[k] + ": " + err;
            return false;
        }
        if (!alpha.empty()) {
            imgs[k] = slender::vision::composite_alpha_white(imgs[k], alpha);
        }
        if (!slender::vision::plan_gemma4_image(imgs[k].w, imgs[k].h, hp.patch, hp.merge, mm.vision_budget, plans[k],
                                               err)) {
            err = paths[k] + ": " + err;
            return false;
        }
        const int cells = plans[k].cells();
        const int64_t grid[3] = {cells, plans[k].cols, plans[k].rows};
        uint64_t h_key = g4_fnv1a(grid, sizeof(grid));
        if (keys.size() == K) {
            h_key = g4_fnv1a(&keys[k], sizeof(uint64_t), h_key);
        } else {
            h_key = g4_fnv1a(raw.data(), raw.size(), h_key);
        }
        hashes[k] = h_key;
        max_cells = (std::max)(max_cells, cells);
        total_rows += cells;
    }

    // Allow either exact pre-expanded `<|image|>` spans (`cells == runs[k].len`) OR a single `<|image|>` placeholder
    // token per image on GENI (expanded cleanly during `G4State::prefill`, matching Qwen4's `allow_expand_single_pad`).
    bool all_single = true;
    bool need_expand = false;
    for (size_t k = 0; k < K; ++k) {
        if (runs[k].len != 1) all_single = false;
        if (plans[k].cells() != runs[k].len) need_expand = true;
    }
    if (need_expand && !all_single) {
        for (size_t k = 0; k < K; ++k) {
            const int cells = plans[k].cells();
            if (cells != runs[k].len) {
                err = paths[k] + ": planned " + std::to_string(cells) + " cells (" + std::to_string(plans[k].cols) +
                      "x" + std::to_string(plans[k].rows) + ", " + std::to_string(plans[k].w) + "x" +
                      std::to_string(plans[k].h) + ") but prompt span has " + std::to_string(runs[k].len) +
                      " <|image|> tokens";
                return false;
            }
        }
    }
    std::vector<int> span_pos(K, 0);
    if (all_single && need_expand) {
        int64_t shift = 0;
        for (size_t k = 0; k < K; ++k) {
            const int cells = plans[k].cells();
            span_pos[k] = runs[k].pos + (int) shift;
            shift += (int64_t) (cells - 1);
        }
        const int64_t expanded_total = (int64_t) ids.size() + shift;
        if (expanded_total > (int64_t) ctx) {
            err = "expanded multimodal prompt (" + std::to_string((long long) expanded_total) +
                  " tokens) exceeds context (" + std::to_string(ctx) + ")";
            return false;
        }
    } else {
        for (size_t k = 0; k < K; ++k) span_pos[k] = runs[k].pos;
    }

    if (last_on_stream) {
        G4CK(cudaStreamSynchronize(stream));
        last_on_stream = false;
    }
    if (!mm.vision_enc->create(err, prefill_ws.cublas_handle(), stream)) {
        err = "slenderengine: vision encoder create failed: " + err;
        return false;
    }

    // 1. Allocate tiny GPU output buffer for direct device-output embeddings (~3.0 MiB per 280-cell image).
    const size_t embd_bytes = (size_t) total_rows * (size_t) N * sizeof(float);
    if (cudaMalloc((void**) &d_img_embd, embd_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        d_img_embd = nullptr;
        err = "out of VRAM allocating transient image embeddings (" + std::to_string(embd_bytes >> 20) + " MiB)";
        return false;
    }
    d_img_embd_bytes = embd_bytes;

    // 2. Borrow transient VRAM strictly inside `free_b - safety_floor` (exact same reserve budget G4PrefillWorkspace
    //    uses, BEFORE G4PrefillWorkspace::run() opens its arena -> 0 static-core slots and 0 SLRU slots evicted!).
    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) {
        (void) cudaGetLastError();
        clear_images();
        err = "cudaMemGetInfo failed before vision encode";
        return false;
    }
    const size_t floor_min = (size_t) (128ull << 20);
    const size_t floor_max = (size_t) (256ull << 20);
    const size_t safety_floor = (std::min)(floor_max, (std::max)(reserve_bytes / 4u, floor_min));
    const size_t avail_b = (free_b > safety_floor) ? (free_b - safety_floor) : 0u;

    slender::vision::EncoderPlan enc_plan =
        mm.vision_enc->select_plan(max_cells, avail_b, (int) K, slender::vision::ExecMode::Auto, 0, 0);
    if (enc_plan.vram_bytes == 0 || enc_plan.vram_bytes > avail_b) {
        // Fallback: if Streaming2Slot fits above a 64 MiB hard floor on tight cards, allow it without evicting experts.
        const size_t min_floor = (size_t) (64ull << 20);
        const size_t tight_avail = (free_b > min_floor) ? (free_b - min_floor) : 0u;
        enc_plan = mm.vision_enc->select_plan(max_cells, tight_avail, (int) K,
                                              slender::vision::ExecMode::Streaming2Slot, 0, 0);
        if (enc_plan.vram_bytes == 0 || enc_plan.vram_bytes > tight_avail) {
            clear_images();
            err = "insufficient free VRAM for transient vision encoder (" +
                  std::to_string((unsigned long long) (free_b >> 20)) + " MiB free, need " +
                  std::to_string((unsigned long long) (enc_plan.vram_bytes >> 20)) + " MiB)";
            return false;
        }
    }

    void* vis_arena = nullptr;
    if (cudaMalloc(&vis_arena, enc_plan.vram_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        clear_images();
        err = "cudaMalloc failed for transient vision encoder arena (" +
              std::to_string((unsigned long long) (enc_plan.vram_bytes >> 20)) + " MiB)";
        return false;
    }

    slender::vision::EncoderRegion reg;
    struct VisCleanup {
        slender::vision::EncoderRegion* r;
        void** arena;
        ~VisCleanup() {
            r->release(true);
            if (*arena) {
                (void) cudaFree(*arena);
                *arena = nullptr;
            }
        }
    } cleanup{&reg, &vis_arena};

    if (!reg.open_borrowed(*mm.vision_enc, vis_arena, enc_plan.vram_bytes, max_cells, (int) K, err, enc_plan.mode)) {
        clear_images();
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    size_t row_off = 0;
    for (size_t k = 0; k < K; ++k) {
        int out_rows = 0;
        float* dst = d_img_embd + row_off * (size_t) N;
        const slender::vision::Size target{plans[k].w, plans[k].h};
        if (!mm.vision_enc->encode_rgb_to_device(imgs[k].rgb.data(), imgs[k].w, imgs[k].h, target, dst, out_rows,
                                                 stream)) {
            err = paths[k] + ": vision encode failed: " + mm.vision_enc->last_error();
            clear_images();
            return false;
        }
        if (out_rows != plans[k].cells()) {
            err = paths[k] + ": vision encoder produced " + std::to_string(out_rows) + " rows, expected " +
                  std::to_string(plans[k].cells());
            clear_images();
            return false;
        }
        pending_images.push_back({span_pos[k], out_rows, dst});
        if (all_single && need_expand) {
            pending_expansions.push_back({span_pos[k], out_rows});
            out_refs.push_back({(int64_t) runs[k].pos, (int64_t) runs[k].len, hashes[k]});
        } else {
            out_refs.push_back({(int64_t) runs[k].pos, (int64_t) out_rows, hashes[k]});
        }
        row_off += (size_t) out_rows;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        (void) cudaGetLastError();
        clear_images();
        err = "cudaStreamSynchronize failed after vision encode";
        return false;
    }
    const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    // 3. Immediately release 100% of vision encoder VRAM BEFORE G4PrefillWorkspace::run() opens its arena!
    reg.release(true);
    cudaFree(vis_arena);
    vis_arena = nullptr;

    const double peak_mib = (double) enc_plan.vram_bytes / (1024.0 * 1024.0);
    const char* mode_str = slender::vision::exec_mode_name(enc_plan.mode);
    vis_images_encoded += (long long) K;
    vis_total_encode_ms += enc_ms;
    vis_last_encode_ms = enc_ms;
    vis_last_peak_mib = peak_mib;
    vis_last_mode = mode_str;
    std::fprintf(stderr,
                 "slenderengine: vision encoded %zu image(s) (%d cells) in %.1f ms [%s, transient %.1f MiB -> 0 MiB, d_img_embd "
                 "%.2f MiB, 0 experts evicted]\n",
                 K, total_rows, enc_ms, mode_str, peak_mib, (double) embd_bytes / (1024.0 * 1024.0));
    return true;
#else
    err = "slenderengine: raw image encoding requires CUDA build with slender_vision";
    return false;
#endif
}

G4State* new_state(const G4Model& m, const G4Opts& o, std::string& err) {
    auto* st = new G4State();
    if (!st->init(m, o, err)) {
        delete st;
        return nullptr;
    }
    return st;
}

void delete_state(G4State* p) { delete p; }
void set_state_reserve(G4State* p, size_t reserve_bytes) {
    if (p) p->reserve_bytes = reserve_bytes;
}
// ----------------------------------------------------------------------------------------------------------- the API

struct G4Engine {
    G4Model model;
    std::unique_ptr<G4State> state;
    G4Opts o;
};

G4Engine* g4_open(const std::string& path, const G4Opts& o, std::string& err) {
    auto* e = new G4Engine();
    e->o = o;
    // The loader sizes the cache before it places the experts (so the reserve survives both), and hands the state over.
    G4State* st = nullptr;
    if (!e->model.load(path, o, err, &st)) {
        delete e;
        return nullptr;
    }
    e->state.reset(st);
    return e;
}

void g4_close(G4Engine* e) { delete e; }
int g4_vocab(const G4Engine* e) { return e->model.n_vocab; }
int g4_n_layers(const G4Engine* e) { return e->model.n_layers; }
int64_t g4_position(const G4Engine* e) { return e->state->pos; }
void g4_reset(G4Engine* e) {
    e->state->pos = 0;
    e->state->steps_since_promote = 0;
    e->state->adapt_window_steps = 0;
    e->state->step_ev_recorded = false;
    e->state->last_verify_row = 0;
    e->state->history.clear();
    e->state->spec_rounds = 0;
    e->state->spec_drafted = 0;
    e->state->spec_accepted = 0;
    if (e->model.cpu_experts) e->model.cpu_experts->reset_cold_cands();
    if (e->model.tier) {
        if (e->model.tier->adapt_inflight()) {
            if (e->state->stream) cudaStreamSynchronize(e->state->stream);
            e->model.tier->adapt_poll_commit(e->state->stream, /*force_sync=*/true);
        }
        e->model.tier->reset_cold_hits(e->state->last_on_stream ? e->state->stream : nullptr);
    }
}
const float* g4_logits(const G4Engine* e) { return e->state->logits; }

void g4_step(G4Engine* e, int tok) { e->state->forward(tok); }
void g4_prefill(G4Engine* e, const int32_t* toks, int n) { e->state->prefill(toks, n); }
bool g4_has_mtp(const G4Engine* e) { return e && e->model.mtp != nullptr; }
int g4_spec_step(G4Engine* e, int cur_tok, int32_t* out_toks, int max_out) {
    return e->state->spec_step(cur_tok, out_toks, max_out);
}
int g4_spec_step_sampled(G4Engine* e, int cur_tok, int32_t* out_toks, int max_out, int* out_n_drafted,
                         const std::function<void(const int32_t*, int)>& on_drafts,
                         const std::function<int(int)>* sample_row,
                         const std::atomic<bool>* cancel) {
    return e->state->spec_step(cur_tok, out_toks, max_out, out_n_drafted, on_drafts, sample_row, cancel);
}
bool g4_topk(const G4Engine* e, int row, int k, std::vector<std::pair<int, float>>& cands,
             const int32_t* ids, int n_ids, std::vector<float>& vals) {
    if (!e || !e->state) return false;
    return e->state->topk(row, k, cands, ids, n_ids, vals);
}
bool g4_spec_stats(const G4Engine* e, long long* rounds, long long* drafted, long long* accepted,
                   double* accept_rate, double* avg_len) {
    if (!e || !e->model.mtp || e->state->spec_rounds <= 0) return false;
    const long long r = e->state->spec_rounds;
    const long long d = e->state->spec_drafted;
    const long long a = e->state->spec_accepted;
    if (rounds) *rounds = r;
    if (drafted) *drafted = d;
    if (accepted) *accepted = a;
    if (accept_rate) *accept_rate = d > 0 ? (double) a / (double) d : 0.0;
    if (avg_len) *avg_len = (double) (a + r) / (double) r;
    return true;
}

bool g4_has_vision(const G4Engine* e) { return e && e->model.vision_enabled; }

bool g4_has_vision_encoder(const G4Engine* e) {
#if defined(SLENDER_G4_HAVE_VISION)
    return e && e->model.vision_enc != nullptr && e->model.vision_enc->available();
#else
    (void) e;
    return false;
#endif
}

void g4_start_vision_stage_async(G4Engine* e) {
#if defined(SLENDER_G4_HAVE_VISION)
    if (e && e->model.vision_enc != nullptr && !e->model.vision_enc->staged()) {
        e->model.vision_enc->start_stage_async();
    }
#else
    (void) e;
#endif
}

int32_t g4_image_token_id(const G4Engine* e) { return e ? e->model.image_token_id : 258880; }

bool g4_plan_image_file(const G4Engine* e, const std::string& path, int& out_cells, int& out_w, int& out_h,
                        std::string& err) {
#if defined(SLENDER_G4_HAVE_VISION)
    if (!e || !e->model.vision_enc || !e->model.vision_enc->available()) {
        err = "slenderengine: vision projector not staged (pass --mmproj <path> or --vision)";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!g4_read_file_bytes(path, raw, err)) return false;
    slender::vision::Image img;
    if (!slender::vision::decode_image(raw.data(), raw.size(), img, err, slender::vision::kMaxImagePixels, nullptr)) {
        err = path + ": " + err;
        return false;
    }
    const slender::vision::Hparams& hp = e->model.vision_enc->hp();
    slender::vision::Gemma4ImagePlan plan;
    if (!slender::vision::plan_gemma4_image(img.w, img.h, hp.patch, hp.merge, e->model.vision_budget, plan, err)) {
        err = path + ": " + err;
        return false;
    }
    out_cells = plan.cells();
    out_w = plan.w;
    out_h = plan.h;
    return true;
#else
    (void) e; (void) path; (void) out_cells; (void) out_w; (void) out_h;
    err = "slenderengine: vision encoder requires CUDA build with slender_vision";
    return false;
#endif
}

bool g4_load_images(G4Engine* e, const std::vector<std::string>& paths, const std::vector<int32_t>& ids,
                    const std::vector<uint64_t>& keys, std::vector<G4ImageRef>& out_refs, std::string& err) {
    if (!e || !e->state) {
        err = "slenderengine: invalid engine handle";
        return false;
    }
    return e->state->load_images(paths, ids, keys, out_refs, err);
}

void g4_clear_images(G4Engine* e) {
    if (e && e->state) e->state->clear_images();
}

bool g4_vision_stats(const G4Engine* e, long long* images_encoded, double* total_encode_ms,
                     double* last_encode_ms, double* last_peak_mib, std::string* last_mode) {
    if (!e || !e->state || e->state->vis_images_encoded <= 0) return false;
    if (images_encoded) *images_encoded = e->state->vis_images_encoded;
    if (total_encode_ms) *total_encode_ms = e->state->vis_total_encode_ms;
    if (last_encode_ms) *last_encode_ms = e->state->vis_last_encode_ms;
    if (last_peak_mib) *last_peak_mib = e->state->vis_last_peak_mib;
    if (last_mode) *last_mode = e->state->vis_last_mode;
    return true;
}

void g4_set_picks_file(G4Engine* e, const char* path) {
    if (!path || !*path) return;
    std::FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "slenderengine: cannot write the picks to %s\n", path);
        return;
    }
    e->state->picks = f;
}

int g4_argmax(const G4Engine* e) {
    if (e->state->has_gpu_argmax) {
        G4CK(cudaMemcpyAsync(e->state->h_argmax, e->state->d_argmax + e->state->last_verify_row, sizeof(int32_t),
                             cudaMemcpyDeviceToHost, e->state->stream));
        G4CK(cudaStreamSynchronize(e->state->stream));
        return (int) *e->state->h_argmax;
    }
    static thread_local std::vector<float> lg;
    lg.resize((size_t) e->model.n_vocab);
    G4CK(cudaMemcpy(lg.data(), e->state->logits, lg.size() * 4, cudaMemcpyDeviceToHost));
    int best = 0;
    for (int i = 1; i < (int) lg.size(); ++i)
        if (lg[(size_t) i] > lg[(size_t) best]) best = i;
    return best;
}

bool g4_copy_logits_row(const G4Engine* e, int row, float* dst, int64_t n) {
    if (n < (int64_t) e->model.n_vocab || row < 0 || row >= e->state->verify_cap) return false;
    float* row_ptr = e->state->logits + (size_t) row * (size_t) e->model.n_vocab;
    const cudaStream_t s = e->state->last_on_stream ? e->state->stream : nullptr;
    if (e->model.bp_head.active() && ((e->state->logits_full_mask & (1u << row)) == 0u)) {
        gpu::bp422_full_logits_row(e->model.bp_head, e->state->h + (size_t) row * (size_t) e->model.N,
                                   e->model.softcap, row_ptr, s);
        e->state->logits_full_mask |= (1u << row);
    }
    if (e->state->last_on_stream) {
        G4CK(cudaMemcpyAsync(dst, row_ptr, (size_t) e->model.n_vocab * 4, cudaMemcpyDeviceToHost, e->state->stream));
        G4CK(cudaStreamSynchronize(e->state->stream));
    } else {
        G4CK(cudaMemcpy(dst, row_ptr, (size_t) e->model.n_vocab * 4, cudaMemcpyDeviceToHost));
    }
    return true;
}

bool g4_copy_logits(const G4Engine* e, float* dst, int64_t n) {
    return g4_copy_logits_row(e, e->state->last_verify_row, dst, n);
}

bool g4_copy_layer_states(const G4Engine* e, float* dst) {
    if (!e || !e->state || !e->state->layers) return false;
    if (e->state->last_on_stream) G4CK(cudaStreamSynchronize(e->state->stream));
    const size_t n = (size_t) e->model.n_layers * (size_t) e->model.N;
    G4CK(cudaMemcpy(dst, e->state->layers, n * 4, cudaMemcpyDeviceToHost));
    return true;
}

int g4_n_embd(const G4Engine* e) { return e->model.N; }

void g4_memory(const G4Engine* e, size_t* free_bytes, size_t* total_bytes, double* pinned_gib) {
    if (free_bytes) G4CK(cudaMemGetInfo(free_bytes, total_bytes));
    if (pinned_gib) *pinned_gib = e->model.host_gib;
}

bool g4_tier_stats(const G4Engine* e, double* rho, long long* picks, long long* cold, double* wire_gib) {
    if (!e->model.tier) return false;
    const G4TierStats s = e->model.tier->combined_stats(e->state->last_on_stream ? e->state->stream : nullptr);
    if (rho) *rho = s.rho();
    if (picks) *picks = s.picks;
    if (cold) *cold = s.cold;
    if (wire_gib) *wire_gib = (double) s.dma_bytes / (double) (1 << 30);
    return true;
}

bool g4_cpu_stats(const G4Engine* e, long long* rings, long long* unique_exp, long long* picks,
                  double* cpu_ms, int* workers) {
    if (!e || !e->model.cpu_experts) return false;
    if (e->state && e->state->last_on_stream) G4CK(cudaStreamSynchronize(e->state->stream));
    const G4CpuExpertStats s = e->model.cpu_experts->stats();
    if (rings) *rings = s.rings;
    if (unique_exp) *unique_exp = s.unique_experts;
    if (picks) *picks = s.total_picks;
    if (cpu_ms) *cpu_ms = s.cpu_ms;
    if (workers) *workers = s.workers;
    return true;
}

bool g4_bp_head_stats(const G4Engine* e, unsigned long long* scored, unsigned long long* survivors) {
    if (!e || !e->model.bp_head.active() || !e->state) return false;
    gpu::bp422_get_stats(e->state->bp_scratch, scored, survivors,
                         e->state->last_on_stream ? e->state->stream : nullptr);
    return true;
}

/// The tier, when one is open: h, the resident / cold counts, both footprints and the ranking it used.
const char* g4_tier_line(const G4Engine* e) {
    static std::string s;
    s = e->model.tier ? e->model.tier->line() : std::string();
    return s.c_str();
}

}  // namespace slender::models::gemma4

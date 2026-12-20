// src/models/muse_glimmer/mg_model.cpp - Muse Glimmer 1.5 Day-0 forward engine & ModelBackend adapter.
#include "mg_model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <utility>
#include <vector>

#include "mg_kernels.hpp"

namespace slender::muse_glimmer {
namespace {

bool split_flag(const char* arg, const char* name, const char*& inline_value) {
    const size_t n = std::strlen(name);
    if (std::strncmp(arg, name, n) != 0) return false;
    if (arg[n] == '\0') {
        inline_value = nullptr;
        return true;
    }
    if (arg[n] == '=') {
        inline_value = arg + n + 1;
        return true;
    }
    return false;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e != cudaSuccess) {
        err = std::string("muse_glimmer CUDA failure in ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

void cuda_free_safe(void*& ptr) {
    if (ptr != nullptr) {
        cudaFree(ptr);
        ptr = nullptr;
    }
}

struct DevLayer {
    bool resident = false;
    uint8_t* q_proj = nullptr;
    uint8_t* k_proj = nullptr;
    uint8_t* v_proj = nullptr;
    uint8_t* gate_proj = nullptr;
    uint8_t* o_proj = nullptr;
    uint8_t* mlp_gate_proj = nullptr;
    uint8_t* mlp_up_proj = nullptr;
    uint8_t* mlp_down_proj = nullptr;

    uint16_t* input_ln = nullptr;
    uint16_t* post_attn_ln = nullptr;
    uint16_t* pre_ffn_ln = nullptr;
    uint16_t* post_ffn_ln = nullptr;

    // KV cache (BF16). SWA layers have cap = min(max_ctx, sliding_window); full layers have cap = max_ctx.
    int kv_cap = 0;
    uint16_t* k_cache = nullptr;
    uint16_t* v_cache = nullptr;

    void free_weights() {
        void* p = nullptr;
        p = q_proj; cuda_free_safe(p); q_proj = nullptr;
        p = k_proj; cuda_free_safe(p); k_proj = nullptr;
        p = v_proj; cuda_free_safe(p); v_proj = nullptr;
        p = gate_proj; cuda_free_safe(p); gate_proj = nullptr;
        p = o_proj; cuda_free_safe(p); o_proj = nullptr;
        p = mlp_gate_proj; cuda_free_safe(p); mlp_gate_proj = nullptr;
        p = mlp_up_proj; cuda_free_safe(p); mlp_up_proj = nullptr;
        p = mlp_down_proj; cuda_free_safe(p); mlp_down_proj = nullptr;
        p = input_ln; cuda_free_safe(p); input_ln = nullptr;
        p = post_attn_ln; cuda_free_safe(p); post_attn_ln = nullptr;
        p = pre_ffn_ln; cuda_free_safe(p); pre_ffn_ln = nullptr;
        p = post_ffn_ln; cuda_free_safe(p); post_ffn_ln = nullptr;
        resident = false;
    }

    void free_kv() {
        void* p = nullptr;
        p = k_cache; cuda_free_safe(p); k_cache = nullptr;
        p = v_cache; cuda_free_safe(p); v_cache = nullptr;
    }
};

template <typename T>
bool alloc_and_copy(const std::vector<T>& host, T*& dev, cudaStream_t stream, const char* label, std::string& err) {
    if (host.empty()) {
        dev = nullptr;
        return true;
    }
    const size_t bytes = host.size() * sizeof(T);
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&dev), bytes), label, err)) return false;
    if (!cuda_ok(cudaMemcpyAsync(dev, host.data(), bytes, cudaMemcpyHostToDevice, stream), label, err)) return false;
    return true;
}

bool upload_layer(const MgLayerWeights& hw, DevLayer& dl, cudaStream_t stream, std::string& err) {
    if (!alloc_and_copy(hw.q_proj.buf, dl.q_proj, stream, "q_proj", err)) return false;
    if (!alloc_and_copy(hw.k_proj.buf, dl.k_proj, stream, "k_proj", err)) return false;
    if (!alloc_and_copy(hw.v_proj.buf, dl.v_proj, stream, "v_proj", err)) return false;
    if (!alloc_and_copy(hw.gate_proj.buf, dl.gate_proj, stream, "gate_proj", err)) return false;
    if (!alloc_and_copy(hw.o_proj.buf, dl.o_proj, stream, "o_proj", err)) return false;
    if (!alloc_and_copy(hw.mlp_gate_proj.buf, dl.mlp_gate_proj, stream, "mlp_gate_proj", err)) return false;
    if (!alloc_and_copy(hw.mlp_up_proj.buf, dl.mlp_up_proj, stream, "mlp_up_proj", err)) return false;
    if (!alloc_and_copy(hw.mlp_down_proj.buf, dl.mlp_down_proj, stream, "mlp_down_proj", err)) return false;
    if (!alloc_and_copy(hw.input_layernorm.bf16, dl.input_ln, stream, "input_ln", err)) return false;
    if (!alloc_and_copy(hw.post_attention_layernorm.bf16, dl.post_attn_ln, stream, "post_attn_ln", err)) return false;
    if (!alloc_and_copy(hw.pre_feedforward_layernorm.bf16, dl.pre_ffn_ln, stream, "pre_ffn_ln", err)) return false;
    if (!alloc_and_copy(hw.post_feedforward_layernorm.bf16, dl.post_ffn_ln, stream, "post_ffn_ln", err)) return false;
    dl.resident = true;
    return true;
}

bool stage_host_layer(const MgLayerWeights& hw, DevLayer& stage, cudaStream_t stream, std::string& err) {
    auto copy_bytes = [&](const auto& vec, auto* dst, const char* label) -> bool {
        if (vec.empty()) return true;
        return cuda_ok(cudaMemcpyAsync(dst, vec.data(), vec.size() * sizeof(vec[0]),
                                       cudaMemcpyHostToDevice, stream), label, err);
    };
    if (!copy_bytes(hw.q_proj.buf, stage.q_proj, "stage q_proj")) return false;
    if (!copy_bytes(hw.k_proj.buf, stage.k_proj, "stage k_proj")) return false;
    if (!copy_bytes(hw.v_proj.buf, stage.v_proj, "stage v_proj")) return false;
    if (!copy_bytes(hw.gate_proj.buf, stage.gate_proj, "stage gate_proj")) return false;
    if (!copy_bytes(hw.o_proj.buf, stage.o_proj, "stage o_proj")) return false;
    if (!copy_bytes(hw.mlp_gate_proj.buf, stage.mlp_gate_proj, "stage mlp_gate_proj")) return false;
    if (!copy_bytes(hw.mlp_up_proj.buf, stage.mlp_up_proj, "stage mlp_up_proj")) return false;
    if (!copy_bytes(hw.mlp_down_proj.buf, stage.mlp_down_proj, "stage mlp_down_proj")) return false;
    if (!copy_bytes(hw.input_layernorm.bf16, stage.input_ln, "stage input_ln")) return false;
    if (!copy_bytes(hw.post_attention_layernorm.bf16, stage.post_attn_ln, "stage post_attn_ln")) return false;
    if (!copy_bytes(hw.pre_feedforward_layernorm.bf16, stage.pre_ffn_ln, "stage pre_ffn_ln")) return false;
    if (!copy_bytes(hw.post_feedforward_layernorm.bf16, stage.post_ffn_ln, "stage post_ffn_ln")) return false;
    return true;
}

}  // namespace

bool mg_parse_args(int argc, char** argv, MgOpenOptions& opts, std::string& err) {
    if (argv == nullptr || argc <= 1) return true;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        if (a == nullptr) continue;
        const char* inline_value = nullptr;
        auto match = [&](const char* name) -> bool { return split_flag(a, name, inline_value); };
        auto take_value = [&](const char* name, const char*& out) -> bool {
            if (inline_value != nullptr) {
                if (inline_value[0] == '\0') {
                    err = std::string("muse_glimmer: ") + name + " requires a value";
                    return false;
                }
                out = inline_value;
                return true;
            }
            if (i + 1 >= argc || argv[i + 1] == nullptr || argv[i + 1][0] == '\0') {
                err = std::string("muse_glimmer: ") + name + " requires a value";
                return false;
            }
            out = argv[++i];
            return true;
        };

        if (match("--host-embed")) {
            opts.host_embed = 1;
            continue;
        }
        if (match("--no-host-embed")) {
            opts.host_embed = 0;
            continue;
        }
        const char* val = nullptr;
        if (match("--model") || match("--native") || match("-m")) {
            if (!take_value(a, val)) return false;
            opts.model_dir = val;
            continue;
        }
        if (match("--ctx") || match("--max-context") || match("-c")) {
            if (!take_value(a, val)) return false;
            char* end = nullptr;
            const long long parsed = std::strtoll(val, &end, 10);
            if (end == val || end == nullptr || *end != '\0' || parsed < 1 || parsed > 1048576LL) {
                err = std::string("muse_glimmer: invalid context length '") + val + "'";
                return false;
            }
            opts.max_context = static_cast<int>(parsed);
            continue;
        }
    }
    return true;
}

struct MuseGlimmerModel::Impl {
    MgWeights host_weights;
    MgPlacementPlan plan;
    cudaStream_t stream = nullptr;
    int max_context = 4096;
    int64_t pos = 0;
    int32_t last_argmax = 0;
    std::vector<float> host_logits;
    std::vector<float> host_embed_row;

    // Optional GPU embed table
    uint8_t* d_embed_packed = nullptr;
    uint16_t* d_embed_scales = nullptr;
    uint16_t* d_embed_offsets = nullptr;

    // Optional GPU lm_head
    uint8_t* d_lm_head = nullptr;
    uint16_t* d_final_norm = nullptr;

    // Device layers + reusable staging slot for streamed host layers
    std::vector<DevLayer> dev_layers;
    DevLayer stage_layer;

    // Scratch buffers (FP32)
    float* d_x = nullptr;           // [H]
    float* d_h = nullptr;           // [H]
    float* d_q = nullptr;           // [Q]
    float* d_k = nullptr;           // [KV]
    float* d_v = nullptr;           // [KV]
    float* d_attn_gate = nullptr;   // [Q]
    float* d_attn_out = nullptr;    // [Q]
    float* d_o = nullptr;           // [H]
    float* d_mlp_gate = nullptr;    // [I]
    float* d_mlp_up = nullptr;      // [I]
    float* d_mlp_mid = nullptr;     // [I]
    float* d_mlp_down = nullptr;    // [H]
    float* d_logits = nullptr;      // [V]
    int32_t* d_argmax = nullptr;    // [1] device argmax (MG-3)

    ~Impl() {
        for (DevLayer& dl : dev_layers) {
            dl.free_weights();
            dl.free_kv();
        }
        stage_layer.free_weights();
        void* p = nullptr;
        p = d_embed_packed; cuda_free_safe(p);
        p = d_embed_scales; cuda_free_safe(p);
        p = d_embed_offsets; cuda_free_safe(p);
        p = d_lm_head; cuda_free_safe(p);
        p = d_final_norm; cuda_free_safe(p);
        p = d_x; cuda_free_safe(p);
        p = d_h; cuda_free_safe(p);
        p = d_q; cuda_free_safe(p);
        p = d_k; cuda_free_safe(p);
        p = d_v; cuda_free_safe(p);
        p = d_attn_gate; cuda_free_safe(p);
        p = d_attn_out; cuda_free_safe(p);
        p = d_o; cuda_free_safe(p);
        p = d_mlp_gate; cuda_free_safe(p);
        p = d_mlp_up; cuda_free_safe(p);
        p = d_mlp_mid; cuda_free_safe(p);
        p = d_mlp_down; cuda_free_safe(p);
        p = d_logits; cuda_free_safe(p);
        p = d_argmax; cuda_free_safe(p);
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
    }
};

MuseGlimmerModel::MuseGlimmerModel() : impl_(std::make_unique<Impl>()) {}
MuseGlimmerModel::~MuseGlimmerModel() = default;

std::unique_ptr<MuseGlimmerModel> MuseGlimmerModel::open(const MgOpenOptions& opts, std::string& err) {
    if (opts.model_dir.empty()) {
        err = "muse_glimmer: model_dir is empty";
        return nullptr;
    }

    const std::filesystem::path dir(opts.model_dir);
    MgConfig cfg;
    if (!load_mg_config((dir / "config.json").string(), cfg, err)) return nullptr;

    MgCheckpoint ckpt;
    if (!ckpt.open_dir(opts.model_dir, err)) return nullptr;

    auto model = std::unique_ptr<MuseGlimmerModel>(new MuseGlimmerModel());
    Impl& impl = *model->impl_;
    impl.max_context = std::max(1, std::min(opts.max_context, cfg.max_position_embeddings));

    if (!ckpt.load_lm_weights(cfg, impl.host_weights, err)) return nullptr;

    if (!cuda_ok(cudaStreamCreate(&impl.stream), "cudaStreamCreate", err)) return nullptr;

    size_t free_vram = 0;
    size_t total_vram = 0;
    if (!cuda_ok(cudaMemGetInfo(&free_vram, &total_vram), "cudaMemGetInfo", err)) return nullptr;

    impl.plan = compute_mg_placement(impl.host_weights, free_vram, impl.max_context,
                                     opts.reserve_bytes, opts.host_embed);

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.q_dim();
    const int KV = cfg.kv_dim();
    const int V = cfg.vocab_size;

    impl.host_logits.assign(static_cast<size_t>(V), 0.0f);
    impl.host_embed_row.assign(static_cast<size_t>(H), 0.0f);

    // Scratch allocations
    auto alloc_f32 = [&](float*& ptr, int n, const char* label) -> bool {
        return cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), static_cast<size_t>(n) * sizeof(float)),
                       label, err);
    };
    if (!alloc_f32(impl.d_x, H, "d_x")) return nullptr;
    if (!alloc_f32(impl.d_h, H, "d_h")) return nullptr;
    if (!alloc_f32(impl.d_q, Q, "d_q")) return nullptr;
    if (!alloc_f32(impl.d_k, KV, "d_k")) return nullptr;
    if (!alloc_f32(impl.d_v, KV, "d_v")) return nullptr;
    if (!alloc_f32(impl.d_attn_gate, Q, "d_attn_gate")) return nullptr;
    if (!alloc_f32(impl.d_attn_out, Q, "d_attn_out")) return nullptr;
    if (!alloc_f32(impl.d_o, H, "d_o")) return nullptr;
    if (!alloc_f32(impl.d_mlp_gate, I, "d_mlp_gate")) return nullptr;
    if (!alloc_f32(impl.d_mlp_up, I, "d_mlp_up")) return nullptr;
    if (!alloc_f32(impl.d_mlp_mid, I, "d_mlp_mid")) return nullptr;
    if (!alloc_f32(impl.d_mlp_down, H, "d_mlp_down")) return nullptr;
    if (!alloc_f32(impl.d_logits, V, "d_logits")) return nullptr;
    if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&impl.d_argmax), sizeof(int32_t)), "d_argmax", err))
        return nullptr;

    // Upload final norm
    if (!alloc_and_copy(impl.host_weights.final_norm.bf16, impl.d_final_norm, impl.stream, "final_norm", err))
        return nullptr;

    // Upload embed_tokens if placed on GPU
    if (impl.plan.embed_on_gpu) {
        if (!alloc_and_copy(impl.host_weights.embed_tokens.packed, impl.d_embed_packed, impl.stream,
                            "embed_packed", err)) return nullptr;
        if (!alloc_and_copy(impl.host_weights.embed_tokens.scales, impl.d_embed_scales, impl.stream,
                            "embed_scales", err)) return nullptr;
        if (!alloc_and_copy(impl.host_weights.embed_tokens.offsets, impl.d_embed_offsets, impl.stream,
                            "embed_offsets", err)) return nullptr;
    }

    // Upload lm_head if placed on GPU (otherwise fallback buffer allocated inside forward/staging)
    if (impl.plan.lm_head_on_gpu) {
        if (!alloc_and_copy(impl.host_weights.lm_head.buf, impl.d_lm_head, impl.stream, "lm_head", err))
            return nullptr;
    } else {
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&impl.d_lm_head),
                                impl.host_weights.lm_head.buf.size()), "lm_head_stage", err))
            return nullptr;
    }

    // Allocate KV caches for all layers & upload resident layers
    impl.dev_layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        DevLayer& dl = impl.dev_layers[static_cast<size_t>(i)];
        const bool is_swa = cfg.is_sliding_layer(i);
        dl.kv_cap = is_swa ? std::min(impl.max_context, cfg.sliding_window) : impl.max_context;
        const size_t kv_bytes = static_cast<size_t>(dl.kv_cap) * static_cast<size_t>(KV) * sizeof(uint16_t);
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&dl.k_cache), kv_bytes), "k_cache", err)) return nullptr;
        if (!cuda_ok(cudaMalloc(reinterpret_cast<void**>(&dl.v_cache), kv_bytes), "v_cache", err)) return nullptr;
        if (!cuda_ok(cudaMemsetAsync(dl.k_cache, 0, kv_bytes, impl.stream), "memset k_cache", err)) return nullptr;
        if (!cuda_ok(cudaMemsetAsync(dl.v_cache, 0, kv_bytes, impl.stream), "memset v_cache", err)) return nullptr;

        if (i < impl.plan.gpu_layers) {
            if (!upload_layer(impl.host_weights.layers[static_cast<size_t>(i)], dl, impl.stream, err)) return nullptr;
        }
    }

    // Allocate one reusable staging slot if any layer stays on host RAM
    if (impl.plan.host_layers > 0) {
        const MgLayerWeights& ref = impl.host_weights.layers[0];
        if (!upload_layer(ref, impl.stage_layer, impl.stream, err)) return nullptr;
    }

    if (!cuda_ok(cudaStreamSynchronize(impl.stream), "open sync", err)) return nullptr;
    return model;
}

bool MuseGlimmerModel::forward(int32_t token_id, int pos, std::string& err) {
    Impl& impl = *impl_;
    const MgConfig& cfg = impl.host_weights.cfg;
    if (pos < 0 || pos >= impl.max_context) {
        err = "muse_glimmer: pos out of context range";
        return false;
    }
    if (token_id < 0 || token_id >= cfg.vocab_size) {
        err = "muse_glimmer: token_id out of vocab range";
        return false;
    }

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.q_dim();
    const int KV = cfg.kv_dim();
    const int V = cfg.vocab_size;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    void* s = impl.stream;

    // 1. Embedding lookup + weightless RMSNorm (MuseGlimmerTextNormedEmbedding, eps=rms_norm_eps)
    if (impl.plan.embed_on_gpu) {
        if (!mg_embed_lookup_q4(impl.d_embed_packed, impl.d_embed_scales, impl.d_embed_offsets,
                                H, token_id, impl.d_x, s, err)) return false;
    } else {
        if (!mg_dequant_embed_row_f32(impl.host_weights.embed_tokens, token_id,
                                      impl.host_embed_row.data(), err)) return false;
        if (!cuda_ok(cudaMemcpyAsync(impl.d_x, impl.host_embed_row.data(),
                                     static_cast<size_t>(H) * sizeof(float),
                                     cudaMemcpyHostToDevice, impl.stream), "embed H2D", err)) return false;
    }
    if (!mg_rmsnorm(impl.d_x, nullptr, H, cfg.rms_norm_eps, impl.d_x, s, err)) return false;

    // 2. Decoder layers 0..N-1
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        const MgLayerWeights& hw = impl.host_weights.layers[static_cast<size_t>(i)];
        DevLayer& kv_dl = impl.dev_layers[static_cast<size_t>(i)];
        const DevLayer* dl = &kv_dl;
        if (!kv_dl.resident) {
            if (!stage_host_layer(hw, impl.stage_layer, impl.stream, err)) return false;
            dl = &impl.stage_layer;
        }

        // Pre-attention centered RMSNorm (1 + w)
        if (!mg_rmsnorm(impl.d_x, dl->input_ln, H, cfg.rms_norm_eps, impl.d_h, s, err, 1.0f)) return false;

        // Q, K, V, Attention-Gate projections (W4A16)
        if (!mg_linear_w4a16(hw.q_proj.desc, hw.q_proj.layout, dl->q_proj, impl.d_h, 1, impl.d_q, s, err))
            return false;
        if (!mg_linear_w4a16(hw.k_proj.desc, hw.k_proj.layout, dl->k_proj, impl.d_h, 1, impl.d_k, s, err))
            return false;
        if (!mg_linear_w4a16(hw.v_proj.desc, hw.v_proj.layout, dl->v_proj, impl.d_h, 1, impl.d_v, s, err))
            return false;
        if (!mg_linear_w4a16(hw.gate_proj.desc, hw.gate_proj.layout, dl->gate_proj, impl.d_h, 1,
                             impl.d_attn_gate, s, err)) return false;

        // Parameter-free qk_norm: Q scaled by qk_scale_factor (3.87), K unscaled (1.0).
        if (!mg_qk_norm_scaled(impl.d_q, cfg.num_attention_heads, cfg.head_dim,
                               cfg.rms_norm_eps, cfg.qk_scale_factor, impl.d_q, s, err)) return false;
        if (!mg_qk_norm_scaled(impl.d_k, cfg.num_key_value_heads, cfg.head_dim,
                               cfg.rms_norm_eps, 1.0f, impl.d_k, s, err)) return false;

        // HF half-split RoPE on SWA layers only; global layers are NoPE.
        if (hw.is_sliding) {
            if (!mg_rope_half_split(impl.d_q, cfg.num_attention_heads, cfg.head_dim,
                                    pos, cfg.rope_theta, s, err)) return false;
            if (!mg_rope_half_split(impl.d_k, cfg.num_key_value_heads, cfg.head_dim,
                                    pos, cfg.rope_theta, s, err)) return false;
        }

        // Store K, V into BF16 cache
        const int slot = pos % kv_dl.kv_cap;
        if (!mg_kv_store_bf16(impl.d_k, impl.d_v, KV, slot, kv_dl.k_cache, kv_dl.v_cache, s, err)) return false;

        // GQA attention (SWA-2048 window or global causal)
        const int start_pos = hw.is_sliding ? std::max(0, pos - cfg.sliding_window + 1) : 0;
        if (!mg_gqa_attn_decode_bf16(impl.d_q, kv_dl.k_cache, kv_dl.v_cache,
                                     cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                     pos, start_pos, kv_dl.kv_cap, attn_scale, impl.d_attn_out, s, err))
            return false;

        // Attention gating: sigmoid(gate) * attn_out
        if (!mg_sigmoid_gate_mul(impl.d_attn_gate, impl.d_attn_out, Q, impl.d_attn_out, s, err)) return false;

        // o_proj + centered post_attention_layernorm (1 + w, post_norm_eps = 1e-8) + residual add
        if (!mg_linear_w4a16(hw.o_proj.desc, hw.o_proj.layout, dl->o_proj, impl.d_attn_out, 1, impl.d_o, s, err))
            return false;
        if (!mg_rmsnorm(impl.d_o, dl->post_attn_ln, H, cfg.post_norm_eps, impl.d_o, s, err, 1.0f)) return false;
        if (!mg_add_inplace(impl.d_x, impl.d_o, H, s, err)) return false;

        // Pre-feedforward centered RMSNorm (1 + w) + SwiGLU MLP + centered post_feedforward_layernorm (1 + w) + residual add
        if (!mg_rmsnorm(impl.d_x, dl->pre_ffn_ln, H, cfg.rms_norm_eps, impl.d_h, s, err, 1.0f)) return false;
        if (!mg_linear_w4a16(hw.mlp_gate_proj.desc, hw.mlp_gate_proj.layout, dl->mlp_gate_proj,
                             impl.d_h, 1, impl.d_mlp_gate, s, err)) return false;
        if (!mg_linear_w4a16(hw.mlp_up_proj.desc, hw.mlp_up_proj.layout, dl->mlp_up_proj,
                             impl.d_h, 1, impl.d_mlp_up, s, err)) return false;
        if (!mg_swiglu(impl.d_mlp_gate, impl.d_mlp_up, I, impl.d_mlp_mid, s, err)) return false;
        if (!mg_linear_w4a16(hw.mlp_down_proj.desc, hw.mlp_down_proj.layout, dl->mlp_down_proj,
                             impl.d_mlp_mid, 1, impl.d_mlp_down, s, err)) return false;
        if (!mg_rmsnorm(impl.d_mlp_down, dl->post_ffn_ln, H, cfg.post_norm_eps, impl.d_mlp_down, s, err, 1.0f))
            return false;
        if (!mg_add_inplace(impl.d_x, impl.d_mlp_down, H, s, err)) return false;
    }

    // 3. Final RMSNorm + lm_head + output_multiplier + final_logit_softcapping
    if (!mg_rmsnorm(impl.d_x, impl.d_final_norm, H, cfg.rms_norm_eps, impl.d_h, s, err)) return false;

    if (!impl.plan.lm_head_on_gpu) {
        if (!cuda_ok(cudaMemcpyAsync(impl.d_lm_head, impl.host_weights.lm_head.buf.data(),
                                     impl.host_weights.lm_head.buf.size(),
                                     cudaMemcpyHostToDevice, impl.stream), "stage lm_head", err))
            return false;
    }
    if (!mg_linear_w4a16(impl.host_weights.lm_head.desc, impl.host_weights.lm_head.layout,
                         impl.d_lm_head, impl.d_h, 1, impl.d_logits, s, err)) return false;
    if (!mg_logit_mul_softcap(impl.d_logits, V, cfg.output_multiplier, cfg.final_logit_softcapping, s, err))
        return false;

    // 4. Deterministic device argmax (MG-3) + copy logits to host
    if (!mg_argmax_f32(impl.d_logits, V, impl.d_argmax, s, err)) return false;
    int32_t best_id = 0;
    if (!cuda_ok(cudaMemcpyAsync(&best_id, impl.d_argmax, sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, impl.stream), "argmax D2H", err)) return false;
    if (!cuda_ok(cudaMemcpyAsync(impl.host_logits.data(), impl.d_logits,
                                 static_cast<size_t>(V) * sizeof(float),
                                 cudaMemcpyDeviceToHost, impl.stream), "logits D2H", err)) return false;
    if (!cuda_ok(cudaStreamSynchronize(impl.stream), "forward sync", err)) return false;
    impl.last_argmax = best_id;
    return true;
}

bool MuseGlimmerModel::prefill(const int32_t* ids, int64_t n, std::string& err) {
    if (!ids && n > 0) {
        err = "muse_glimmer: null ids in prefill";
        return false;
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!forward(ids[i], static_cast<int>(impl_->pos), err)) return false;
        ++impl_->pos;
    }
    return true;
}

bool MuseGlimmerModel::decode(int32_t token_id, std::string& err) {
    if (!forward(token_id, static_cast<int>(impl_->pos), err)) return false;
    ++impl_->pos;
    return true;
}

bool MuseGlimmerModel::reset(std::string& err) {
    impl_->pos = 0;
    impl_->last_argmax = 0;
    std::fill(impl_->host_logits.begin(), impl_->host_logits.end(), 0.0f);
    (void) err;
    return true;
}

int MuseGlimmerModel::vocab() const { return impl_->host_weights.cfg.vocab_size; }
int MuseGlimmerModel::eos_id() const { return impl_->host_weights.cfg.eos_token_id; }
int MuseGlimmerModel::bos_id() const { return impl_->host_weights.cfg.bos_token_id; }
int64_t MuseGlimmerModel::capacity() const { return impl_->max_context; }
int64_t MuseGlimmerModel::position() const { return impl_->pos; }
int32_t MuseGlimmerModel::last_argmax() const { return impl_->last_argmax; }
const float* MuseGlimmerModel::last_logits() const { return impl_->host_logits.data(); }
const MgConfig& MuseGlimmerModel::config() const { return impl_->host_weights.cfg; }
const MgPlacementPlan& MuseGlimmerModel::placement() const { return impl_->plan; }

namespace {

class MgSession final : public slender::runtime::Session {
public:
    explicit MgSession(MuseGlimmerModel& model) : model_(model) {}

    int slot() const override { return 0; }
    int64_t position() const override { return model_.position(); }
    int64_t capacity() const override { return model_.capacity(); }

    bool prefill(const int32_t* ids, int64_t n, slender::runtime::ChunkSink& sink) override {
        if (n <= 0) return true;
        if (!ids) return false;
        constexpr int64_t kCancelChunk = 16;
        std::string err;
        int64_t done = 0;
        while (done < n) {
            const int64_t step = std::min<int64_t>(kCancelChunk, n - done);
            if (!model_.prefill(ids + done, step, err)) return false;
            done += step;
            if (!sink.on_chunk(done)) return false;
        }
        return true;
    }

    bool step(const slender::runtime::Row* rows, int n_rows) override {
        if (!rows || n_rows != 1 || rows[0].n != 1) return false;
        std::string err;
        return model_.decode(rows[0].tok[0], err);
    }

    int32_t pick(int row) const override {
        return (row == 0) ? model_.last_argmax() : -1;
    }

    bool logits(int row, float* dst, int64_t n) const override {
        if (row != 0 || !dst || n <= 0) return false;
        const int64_t copy_n = std::min<int64_t>(n, model_.vocab());
        std::memcpy(dst, model_.last_logits(), static_cast<size_t>(copy_n) * sizeof(float));
        return true;
    }

    void reset() override {
        std::string err;
        model_.reset(err);
    }

private:
    MuseGlimmerModel& model_;
};

class MgBackend final : public slender::runtime::ModelBackend {
public:
    explicit MgBackend(std::unique_ptr<MuseGlimmerModel> model) : model_(std::move(model)) {
        info_ = {"muse_glimmer", "Muse Glimmer 1.5 30B"};
        caps_.max_slots = 1;
        caps_.batching = false;
        caps_.speculative = false;
        caps_.vision = false;
        caps_.checkpoints = false;
        caps_.prompt_cancel = true;
    }

    const slender::runtime::BackendInfo& info() const override { return info_; }
    slender::runtime::BackendCaps caps() const override { return caps_; }
    int64_t vocab() const override { return model_->vocab(); }
    int slots() const override { return 1; }
    void reset_all() override {
        std::string err;
        model_->reset(err);
    }
    std::vector<int32_t> default_eos_ids() const override { return {model_->eos_id(), 200008}; }

    slender::runtime::Session* session(int slot) override {
        if (slot != 0) return nullptr;
        if (!session_) session_ = std::make_unique<MgSession>(*model_);
        return session_.get();
    }

private:
    std::unique_ptr<MuseGlimmerModel> model_;
    std::unique_ptr<MgSession> session_;
    slender::runtime::BackendInfo info_;
    slender::runtime::BackendCaps caps_;
};

}  // namespace

}  // namespace slender::muse_glimmer

namespace slender::models {

std::unique_ptr<slender::runtime::ModelBackend> muse_glimmer_open(const slender::runtime::OpenRequest& req,
                                                                  std::string& err) {
    slender::muse_glimmer::MgOpenOptions opts;
    if (!slender::muse_glimmer::mg_parse_args(req.argc, req.argv, opts, err)) return nullptr;
    if (opts.model_dir.empty()) {
        err = "muse_glimmer: --model <dir> is required";
        return nullptr;
    }
    auto model = slender::muse_glimmer::MuseGlimmerModel::open(opts, err);
    if (!model) return nullptr;
    return std::make_unique<slender::muse_glimmer::MgBackend>(std::move(model));
}

}  // namespace slender::models

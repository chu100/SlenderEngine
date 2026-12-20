// src/models/minicpm5/minicpm5.hpp - MiniCPM5-15B-A2.5B model definition, GGUF loader & host FP32 oracle API.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace slender {
class GgufModel;
}

namespace slender::mcpm5 {

/// Hyperparameters read from GGUF (`minicpm5_moe.*`) with exact MiniCPM5-15B-A2.5B defaults.
struct Mcpm5Hparams {
    int n_layer = 28;
    int n_layer_dense_lead = 1;
    int n_embd = 2048;
    int n_head = 32;
    int n_head_kv = 2;
    int head_dim = 128;
    int n_rot = 128;
    int n_ff_dense = 8192;
    int n_ff_exp = 512;
    int n_exp = 160;
    int n_exp_used = 16;
    int n_exp_shared = 1;
    float expert_weights_scale = 3.66f;
    bool expert_weights_norm = true;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
    int vocab_size = 130560;

    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_head_kv * head_dim; }
    int n_ff_shexp() const { return n_ff_exp * n_exp_shared; }
    bool is_moe(int layer) const { return layer >= n_layer_dense_lead; }
};

/// Non-owning view into a GGUF tensor's mapped payload (lifetime bound to Mcpm5Model::gm).
struct Mcpm5Tensor {
    const uint8_t* data = nullptr;
    uint32_t type = 0;               ///< ggml type id (0=F32, 1=F16, 8=Q8_0, 12=Q4_K, 14=Q6_K, 30=BF16, ...)
    uint64_t bytes = 0;              ///< total payload bytes
    uint64_t row_bytes = 0;          ///< byte stride per ne[0] row
    uint64_t slice_bytes = 0;        ///< byte stride per 2D [ne0, ne1] slice (one expert in a 3D tensor)
    uint64_t ne[4] = {0, 0, 0, 0};   ///< GGUF shape (ne[0] varies fastest)
    int n_dims = 0;

    bool valid() const { return data != nullptr && bytes > 0; }
    const uint8_t* row_data(int64_t r) const { return data + (uint64_t) r * row_bytes; }
    const uint8_t* expert_data(int e) const { return data + (uint64_t) e * slice_bytes; }
};

/// Per-layer weight views for MiniCPM5 MoE (dense lead layers + MoE with shared expert layers).
struct Mcpm5Layer {
    bool is_moe = false;

    // Attention
    Mcpm5Tensor attn_norm;    ///< [n_embd]
    Mcpm5Tensor attn_q;       ///< [n_embd, q_dim]
    Mcpm5Tensor attn_k;       ///< [n_embd, kv_dim]
    Mcpm5Tensor attn_v;       ///< [n_embd, kv_dim]
    Mcpm5Tensor attn_gate;    ///< [n_embd, q_dim]
    Mcpm5Tensor attn_output;  ///< [q_dim, n_embd]

    // FFN pre-norm
    Mcpm5Tensor ffn_norm;     ///< [n_embd]

    // Dense FFN (i < n_layer_dense_lead)
    Mcpm5Tensor ffn_gate;     ///< [n_embd, n_ff_dense]
    Mcpm5Tensor ffn_up;       ///< [n_embd, n_ff_dense]
    Mcpm5Tensor ffn_down;     ///< [n_ff_dense, n_embd]

    // MoE FFN (i >= n_layer_dense_lead)
    Mcpm5Tensor ffn_gate_inp;    ///< [n_embd, n_exp]
    Mcpm5Tensor exp_probs_b;     ///< [n_exp]
    Mcpm5Tensor ffn_gate_exps;   ///< [n_embd, n_ff_exp, n_exp]
    Mcpm5Tensor ffn_up_exps;     ///< [n_embd, n_ff_exp, n_exp]
    Mcpm5Tensor ffn_down_exps;   ///< [n_ff_exp, n_embd, n_exp]

    // Shared expert (i >= n_layer_dense_lead && n_exp_shared > 0)
    Mcpm5Tensor ffn_gate_shexp;  ///< [n_embd, n_ff_shexp]
    Mcpm5Tensor ffn_up_shexp;    ///< [n_embd, n_ff_shexp]
    Mcpm5Tensor ffn_down_shexp;  ///< [n_ff_shexp, n_embd]
};

/// Loaded MiniCPM5 model (mmap-backed tensor views + validated hparams).
struct Mcpm5Model {
    std::shared_ptr<const slender::GgufModel> gm;
    std::string model_path;
    Mcpm5Hparams hp;

    Mcpm5Tensor token_embd;   ///< [n_embd, vocab_size]
    Mcpm5Tensor output_norm;  ///< [n_embd]
    Mcpm5Tensor output;       ///< [n_embd, vocab_size] (tied to token_embd if output.weight is absent)

    std::vector<Mcpm5Layer> layers;
};

/// Stateful FP32 KV cache for the CPU reference oracle (`SLENDER_MCPM5_HOST=1`).
struct Mcpm5HostState {
    int n_layer = 0;
    int kv_dim = 0;
    int max_ctx = 0;
    int pos = 0;

    // Per-layer KV caches: k_cache[l][t * kv_dim + d], v_cache[l][t * kv_dim + d]
    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;

    void init(const Mcpm5Hparams& hp, int max_context);
    void reset();
};

/// Validates `general.architecture == "minicpm5_moe"`, reads hyperparameters, and binds all layer tensors.
bool load_model(std::shared_ptr<const slender::GgufModel> gm, const std::string& path,
                Mcpm5Model& out, std::string& err);

/// Dequantizes `n` elements of any supported GGML type (`0,1,2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,29,30,39,40,42`)
/// into FP32 `out[0..n-1]`. Returns false if `type` is unsupported or `n` is not a multiple of its block size.
bool dequantize_row_host(uint32_t type, const uint8_t* src, float* out, int n);

/// Returns true if `type` is supported by both CPU and GPU MiniCPM5 paths.
bool quant_type_supported(uint32_t type) noexcept;

/// Block geometry `(elems, bytes)` for every quant type supported by MiniCPM5 (including IQ1_S=19: 256/50).
bool block_geometry_host(uint32_t type, int& elems, int& bytes) noexcept;

/// CPU FP32 reference oracle: runs one token at `pos` and writes `hp.vocab_size` logits if `logits_out != nullptr`.
bool host_forward_token(const Mcpm5Model& model, Mcpm5HostState& st, int32_t tok, int pos, float* logits_out);

/// CPU FP32 reference oracle: runs `n_tokens` tokens from `st.pos`, writing the final token's logits if `logits_out != nullptr`.
bool host_prefill(const Mcpm5Model& model, Mcpm5HostState& st, const int32_t* tokens, int n_tokens, float* logits_out);

}  // namespace slender::mcpm5

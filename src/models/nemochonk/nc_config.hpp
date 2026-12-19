// src/models/nemochonk/nc_config.hpp - NemoChonk/MistralLarge5 params.json geometry and layer pattern.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace slender::nemochonk {

/// One decoder block: a mixer sublayer plus an optional FFN sublayer immediately after it.
enum class MixerKind : uint8_t { Gdp, SparseMqa };
enum class FfnKind : uint8_t { None, Dense, Moe };

struct BlockDesc {
    int index = -1;
    int mixer_sublayer = -1;
    int ffn_sublayer = -1;
    MixerKind mixer = MixerKind::Gdp;
    FfnKind ffn = FfnKind::None;
    bool has_indexer = false;

    bool is_moe() const { return ffn == FfnKind::Moe; }
    bool is_dense() const { return ffn == FfnKind::Dense; }
    bool is_mixer_only() const { return ffn == FfnKind::None; }
};

struct NemochonkConfig {
    // The published 95B checkpoint's shape dimensions; the parser accepts smaller synthetic fixtures as long as the
    // structural rules (multiples of 32, 4K-aligned expert records, ...) hold, so the same forward code runs both.
    static constexpr int kNumSublayers = 72;
    static constexpr int kNumBlocks = 40;

    // Geometry (params.json; defaults are the published checkpoint's values).
    int hidden_size = 3072;
    int num_q_heads = 16;
    int num_kv_heads = 1;
    int head_dim = 256;
    int dense_ffn_dim = 12288;
    int num_experts = 512;
    int top_k = 10;
    int expert_hidden_dim = 4096;
    int expert_latent_dim = 768;
    float routed_scale = 3.16f;
    int num_residual_streams = 3;
    float max_forget = 0.1f;
    int gdp_heads = 24;
    int gdp_qk_head_dim = 128;
    int gdp_v_head_dim = 64;
    int gdp_conv_kernel = 4;
    int gdp_householder = 3;
    int dsa_topk = 2048;
    int dsa_indexer_heads = 4;
    int dsa_head_dim = 128;
    float dsa_norm_eps = 1e-6f;
    float clamp_scale = 16.0f;
    int vocab_size = 262144;
    int eos_id = 2;
    float norm_eps = 1e-5f;
    int max_position_embeddings = 1048576;
    int n_layers = 72;   ///< number of sublayers (pattern length)

    std::string pattern;
    std::vector<BlockDesc> blocks;
    std::vector<int> sublayer_to_block;
    int n_gdp_blocks = 0;
    int n_sparse_blocks = 0;
    int n_dense_blocks = 0;
    int n_moe_blocks = 0;
    int n_mixer_only = 0;

    // Derived geometry helpers.
    int kv_block_size() const { return head_dim >= 128 ? 128 : head_dim; }   ///< fp8 KV scale block
    int kv_scale_blocks() const { return head_dim / kv_block_size(); }
};

/// Parses a hybrid_layer_pattern into decoder blocks and the sublayer -> block map. Any structurally valid pattern
/// (each `-`/`E` directly after a mixer that has no FFN yet) is accepted; the full 72-character pattern yields 40
/// blocks, and the tiny synthetic fixtures (e.g. "M-M*EME") yield their own block list.
bool parse_nemochonk_pattern(const std::string& pattern, NemochonkConfig& out, std::string& err);

/// Parses params.json text. Requires `hybrid_layer_pattern` and `gdp`; every other field is read when present and
/// checked only for the structural invariants the forward relies on.
bool parse_nemochonk_params(const std::string& json_text, NemochonkConfig& out, std::string& err);

/// Reads a params.json file from disk and parses it.
bool load_nemochonk_params(const std::string& path, NemochonkConfig& out, std::string& err);

}  // namespace slender::nemochonk

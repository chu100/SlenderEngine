// src/models/nemochonk/nc_config.cpp - params.json parsing and the sublayer -> block map.
#include "nc_config.hpp"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "slender/artifact/json.hpp"

namespace slender::nemochonk {
namespace {

using slender::json::Value;

bool get_int(const Value& obj, const char* key, int& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    int64_t got = 0;
    if (!v->integer(got) || got < -2147483647LL || got > 2147483647LL) {
        err = std::string("params.json: ") + key + " is not an integer";
        return false;
    }
    out = (int) got;
    return true;
}

bool get_float(const Value& obj, const char* key, float& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != slender::json::Kind::Number || !std::isfinite(v->number)) {
        err = std::string("params.json: ") + key + " is not a finite number";
        return false;
    }
    out = (float) v->number;
    return true;
}

bool get_bool(const Value& obj, const char* key, bool& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != slender::json::Kind::Bool) {
        err = std::string("params.json: ") + key + " is not a boolean";
        return false;
    }
    out = v->boolean;
    return true;
}

bool check_str(const Value& obj, const char* key, const char* want, std::string& err, bool required) {
    const Value* v = obj.get(key);
    if (v == nullptr) {
        if (required) {
            err = std::string("params.json: ") + key + " is missing";
            return false;
        }
        return true;
    }
    if (!v->is_str() || v->string != want) {
        err = std::string("params.json: ") + key + " must be \"" + want + "\"";
        return false;
    }
    return true;
}

bool child_object(const Value& root, const char* key, const Value*& out, std::string& err) {
    const Value* v = root.get(key);
    if (v == nullptr) {
        out = nullptr;
        return true;
    }
    if (!v->is_obj()) {
        err = std::string("params.json: ") + key + " is not an object";
        return false;
    }
    out = v;
    return true;
}

}  // namespace

bool parse_nemochonk_pattern(const std::string& pattern, NemochonkConfig& out, std::string& err) {
    if (pattern.empty()) {
        err = "params.json: hybrid_layer_pattern is empty";
        return false;
    }
    out.pattern = pattern;
    out.blocks.clear();
    out.sublayer_to_block.assign(pattern.size(), -1);
    out.n_gdp_blocks = out.n_sparse_blocks = out.n_dense_blocks = out.n_moe_blocks = out.n_mixer_only = 0;

    int block = -1;
    for (size_t i = 0; i < pattern.size(); ++i) {
        const char c = pattern[i];
        if (c == 'M' || c == '*') {
            ++block;
            BlockDesc desc;
            desc.index = block;
            desc.mixer_sublayer = (int) i;
            desc.mixer = (c == 'M') ? MixerKind::Gdp : MixerKind::SparseMqa;
            desc.has_indexer = (c == '*');
            out.blocks.push_back(desc);
        } else if (c == '-' || c == 'E') {
            if (block < 0 || !out.blocks.back().is_mixer_only()) {
                err = "params.json: hybrid_layer_pattern has a feed-forward not following a mixer";
                return false;
            }
            out.blocks.back().ffn_sublayer = (int) i;
            out.blocks.back().ffn = (c == '-') ? FfnKind::Dense : FfnKind::Moe;
        } else {
            err = "params.json: hybrid_layer_pattern has an unknown character";
            return false;
        }
        out.sublayer_to_block[i] = block;
    }

    for (const BlockDesc& b : out.blocks) {
        if (b.mixer == MixerKind::Gdp) ++out.n_gdp_blocks;
        else ++out.n_sparse_blocks;
        if (b.ffn == FfnKind::Dense) ++out.n_dense_blocks;
        else if (b.ffn == FfnKind::Moe) ++out.n_moe_blocks;
        else ++out.n_mixer_only;
    }
    out.n_layers = (int) pattern.size();
    return true;
}

bool parse_nemochonk_params(const std::string& json_text, NemochonkConfig& out, std::string& err) {
    try {
        const Value root = slender::json::parse(json_text.data(), json_text.size(), "params.json");
        if (!root.is_obj()) {
            err = "params.json: top level is not an object";
            return false;
        }
        const Value* pattern = root.get("hybrid_layer_pattern");
        if (pattern == nullptr || !pattern->is_str()) {
            err = "params.json: hybrid_layer_pattern is missing or not a string";
            return false;
        }
        const Value* gdp = root.get("gdp");
        if (gdp == nullptr || !gdp->is_obj()) {
            err = "params.json: gdp is missing or not an object";
            return false;
        }
        const Value* dsa = nullptr;
        const Value* moe = nullptr;
        const Value* residual = nullptr;
        const Value* quantization = nullptr;
        const Value* converted = nullptr;
        if (!child_object(root, "dsa", dsa, err)) return false;
        if (!child_object(root, "moe", moe, err)) return false;
        if (!child_object(root, "residual", residual, err)) return false;
        if (!child_object(root, "quantization", quantization, err)) return false;
        if (!child_object(root, "converted", converted, err)) return false;

        NemochonkConfig cfg;
        if (!parse_nemochonk_pattern(pattern->string, cfg, err)) return false;

        int n_layers = cfg.n_layers;
        if (!get_int(root, "n_layers", n_layers, err)) return false;
        if (n_layers != cfg.n_layers) {
            err = "params.json: n_layers does not match the hybrid_layer_pattern length";
            return false;
        }

        if (!get_int(root, "dim", cfg.hidden_size, err)) return false;
        if (!get_int(root, "head_dim", cfg.head_dim, err)) return false;
        if (!get_int(root, "hidden_dim", cfg.dense_ffn_dim, err)) return false;
        if (!get_int(root, "n_heads", cfg.num_q_heads, err)) return false;
        if (!get_int(root, "n_kv_heads", cfg.num_kv_heads, err)) return false;
        if (!get_float(root, "norm_eps", cfg.norm_eps, err)) return false;
        if (!get_int(root, "vocab_size", cfg.vocab_size, err)) return false;
        if (!get_int(root, "max_position_embeddings", cfg.max_position_embeddings, err)) return false;
        if (!get_float(root, "squared_relu_tanh_clamp_scale", cfg.clamp_scale, err)) return false;
        bool tied = false;
        if (!get_bool(root, "tied_embeddings", tied, err)) return false;
        if (tied) {
            err = "params.json: tied_embeddings=true is not supported (output.weight is a separate tensor)";
            return false;
        }
        bool unemb_fp32 = true;
        if (!get_bool(root, "unemb_logits_in_fp32", unemb_fp32, err)) return false;
        if (!unemb_fp32) {
            err = "params.json: unemb_logits_in_fp32=false is not supported";
            return false;
        }
        if (!check_str(root, "nope", "nope", err, false)) return false;
        if (!check_str(root, "ffn_type", "squared_relu", err, false)) return false;

        // ---- gdp ----
        int gdp_heads = cfg.gdp_heads;
        if (!get_int(*gdp, "n_qk_heads", gdp_heads, err)) return false;
        if (!get_int(*gdp, "n_v_heads", cfg.gdp_heads, err)) return false;
        if (gdp_heads != cfg.gdp_heads) {
            err = "params.json: gdp.n_qk_heads and gdp.n_v_heads must match";
            return false;
        }
        if (!get_int(*gdp, "qk_head_dim", cfg.gdp_qk_head_dim, err)) return false;
        if (!get_int(*gdp, "v_head_dim", cfg.gdp_v_head_dim, err)) return false;
        if (!get_int(*gdp, "conv_kernel_size", cfg.gdp_conv_kernel, err)) return false;
        if (!get_int(*gdp, "num_householder", cfg.gdp_householder, err)) return false;
        if (!check_str(*gdp, "output_gate", "mamba2", err, false)) return false;
        if (const Value* decay = gdp->get("decay")) {
            if (!decay->is_obj()) {
                err = "params.json: gdp.decay is not an object";
                return false;
            }
            if (!check_str(*decay, "activation", "softplus", err, false)) return false;
        }

        // ---- dsa ----
        if (dsa != nullptr) {
            if (!get_int(*dsa, "topk", cfg.dsa_topk, err)) return false;
            if (!get_int(*dsa, "n_heads", cfg.dsa_indexer_heads, err)) return false;
            if (!get_int(*dsa, "head_dim", cfg.dsa_head_dim, err)) return false;
            if (!get_float(*dsa, "norm_eps", cfg.dsa_norm_eps, err)) return false;
            if (const Value* rope = dsa->get("rope_head_dim")) {
                int64_t rope_dim = 0;
                if (!rope->integer(rope_dim) || rope_dim != 0) {
                    err = "params.json: dsa.rope_head_dim must be 0 (NoPE)";
                    return false;
                }
            }
            bool fp8_indexer = true, fp8_kv = true;
            if (!get_bool(*dsa, "fp8_indexer", fp8_indexer, err)) return false;
            if (!get_bool(*dsa, "fp8_kv_cache", fp8_kv, err)) return false;
            if (!fp8_indexer || !fp8_kv) {
                err = "params.json: dsa.fp8_indexer and dsa.fp8_kv_cache must be true";
                return false;
            }
            const Value* sharing = dsa->get("sharing");
            if (sharing != nullptr && sharing->is_str()) {
                std::vector<std::string> entries;
                const std::string& s = sharing->string;
                size_t start = 0;
                while (true) {
                    const size_t comma = s.find(',', start);
                    entries.push_back(s.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
                if (entries.size() != pattern->string.size()) {
                    err = "params.json: dsa.sharing must have one entry per pattern position";
                    return false;
                }
                for (BlockDesc& b : cfg.blocks) {
                    if (b.mixer != MixerKind::SparseMqa) continue;
                    const std::string& mode = entries[(size_t) b.mixer_sublayer];
                    if (mode == "full") {
                        b.has_indexer = true;
                    } else if (mode == "shared" || mode == "off") {
                        b.has_indexer = false;
                    } else {
                        err = "params.json: dsa.sharing has an unknown mode";
                        return false;
                    }
                }
            }
        }

        // ---- moe ----
        if (moe != nullptr) {
            if (!get_int(*moe, "num_experts", cfg.num_experts, err)) return false;
            if (!get_int(*moe, "num_experts_per_tok", cfg.top_k, err)) return false;
            if (!get_float(*moe, "routed_scale", cfg.routed_scale, err)) return false;
            if (!get_int(*moe, "expert_hidden_dim", cfg.expert_hidden_dim, err)) return false;
            if (!get_int(*moe, "expert_latent_dim", cfg.expert_latent_dim, err)) return false;
            int shared_experts = 1;
            if (!get_int(*moe, "num_shared_experts", shared_experts, err)) return false;
            if (shared_experts != 1) {
                err = "params.json: only num_shared_experts=1 is implemented";
                return false;
            }
            bool latent_norm = true, pos1 = true, lb_bias = true;
            if (!get_bool(*moe, "expert_latent_rms_norm", latent_norm, err)) return false;
            if (!get_bool(*moe, "shortcut_moe_pos1", pos1, err)) return false;
            if (!get_bool(*moe, "use_load_balancing_bias", lb_bias, err)) return false;
            if (!latent_norm || !pos1 || !lb_bias) {
                err = "params.json: expert_latent_rms_norm, shortcut_moe_pos1 and use_load_balancing_bias must be true";
                return false;
            }
            if (!check_str(*moe, "experts_fake_quant", "mxfp4", err, false)) return false;
            if (!check_str(*moe, "renorm_strategy", "NORMALIZED_SIGMOID", err, false)) return false;
            if (!check_str(*moe, "router_bias_space", "score", err, false)) return false;
        }

        // ---- residual ----
        if (residual != nullptr) {
            const Value* wide = residual->get("wide_residual");
            if (wide != nullptr) {
                if (!wide->is_obj()) {
                    err = "params.json: residual.wide_residual is not an object";
                    return false;
                }
                if (!get_int(*wide, "num_residuals", cfg.num_residual_streams, err)) return false;
                bool wide_emb = false;
                if (!get_bool(*wide, "wide_embedding", wide_emb, err)) return false;
                if (wide_emb) {
                    err = "params.json: residual.wide_residual.wide_embedding=true is not supported";
                    return false;
                }
                if (const Value* ret = wide->get("retention")) {
                    if (!ret->is_obj()) {
                        err = "params.json: residual.wide_residual.retention is not an object";
                        return false;
                    }
                    if (!get_float(*ret, "max_forget", cfg.max_forget, err)) return false;
                }
            }
        }

        // ---- quantization / converted ----
        if (quantization != nullptr) {
            if (!check_str(*quantization, "qscheme_act", "BLOCK", err, false)) return false;
            if (!check_str(*quantization, "qformat_weight", "fp8_e4m3", err, false)) return false;
            if (!check_str(*quantization, "qscheme_weight", "BLOCK", err, false)) return false;
            if (!check_str(*quantization, "qformat_act", "fp8_e4m3", err, false)) return false;
            int block_out = 1, block_in = 32;
            if (!get_int(*quantization, "block_size_out", block_out, err)) return false;
            if (!get_int(*quantization, "block_size_in", block_in, err)) return false;
            if (block_out != 1 || block_in != 32) {
                err = "params.json: only block_size_out=1, block_size_in=32 is implemented";
                return false;
            }
            bool qdyn = true, ue8m0 = true;
            if (!get_bool(*quantization, "qdynamic_act", qdyn, err)) return false;
            if (!get_bool(*quantization, "use_ue8m0_for_qscales", ue8m0, err)) return false;
            if (!qdyn || !ue8m0) {
                err = "params.json: qdynamic_act and use_ue8m0_for_qscales must be true";
                return false;
            }
        }
        if (converted != nullptr) {
            bool packed = true;
            if (!get_bool(*converted, "PackMxfp4RoutedExperts", packed, err)) return false;
            if (!packed) {
                err = "params.json: converted.PackMxfp4RoutedExperts must be true";
                return false;
            }
        }

        // ---- structural invariants the forward relies on ----
        if (cfg.hidden_size <= 0 || cfg.num_q_heads <= 0 || cfg.head_dim <= 0 || cfg.num_kv_heads != 1 ||
            cfg.vocab_size <= 0 || cfg.max_position_embeddings <= 1 || cfg.norm_eps <= 0.0f) {
            err = "params.json: invalid trunk geometry (need positive dims, n_kv_heads=1, norm_eps>0)";
            return false;
        }
        if (cfg.gdp_heads <= 0 || cfg.gdp_qk_head_dim <= 0 || cfg.gdp_v_head_dim <= 0 || cfg.gdp_conv_kernel < 2 ||
            cfg.gdp_householder < 1) {
            err = "params.json: invalid gdp geometry";
            return false;
        }
        if (cfg.num_residual_streams != 3) {
            err = "params.json: only 3 wide-residual streams are implemented";
            return false;
        }
        if (cfg.hidden_size % 32 != 0 || cfg.dense_ffn_dim % 32 != 0) {
            err = "params.json: dim and hidden_dim must be multiples of 32";
            return false;
        }
        if (cfg.n_sparse_blocks > 0) {
            if (cfg.num_q_heads <= 0 || cfg.head_dim <= 0) {
                err = "params.json: invalid sparse attention geometry";
                return false;
            }
            if (cfg.head_dim > cfg.kv_block_size() && cfg.head_dim % cfg.kv_block_size() != 0) {
                err = "params.json: head_dim must be a multiple of 128 when it exceeds 128";
                return false;
            }
            if (cfg.dsa_indexer_heads <= 0 || cfg.dsa_head_dim <= 0 || cfg.dsa_topk <= 0) {
                err = "params.json: invalid dsa geometry";
                return false;
            }
        }
        if (cfg.n_moe_blocks > 0) {
            if (cfg.num_experts <= 1 || cfg.top_k <= 0 || cfg.top_k > cfg.num_experts || cfg.routed_scale <= 0.0f) {
                err = "params.json: invalid moe routing geometry";
                return false;
            }
            if (cfg.expert_hidden_dim <= 64 || cfg.expert_latent_dim <= 64 || cfg.expert_hidden_dim % 32 != 0 ||
                cfg.expert_latent_dim % 32 != 0) {
                err = "params.json: expert_hidden_dim and expert_latent_dim must be multiples of 32";
                return false;
            }
            const uint64_t w1_codes = (uint64_t) cfg.expert_hidden_dim * (uint64_t) cfg.expert_latent_dim / 2;
            const uint64_t w1_scales = (uint64_t) cfg.expert_hidden_dim * (uint64_t) (cfg.expert_latent_dim / 32);
            const uint64_t w2_codes = (uint64_t) cfg.expert_latent_dim * (uint64_t) cfg.expert_hidden_dim / 2;
            const uint64_t w2_scales = (uint64_t) cfg.expert_latent_dim * (uint64_t) (cfg.expert_hidden_dim / 32);
            const uint64_t record = w1_codes + w1_scales + w2_codes + w2_scales;
            if (record % 4096 != 0) {
                err = "params.json: expert record size is not a multiple of 4096 bytes";
                return false;
            }
            if (record > 0xFFFFFFFFull) {
                err = "params.json: expert record is too large for a DirectFile read";
                return false;
            }
        }
        if (cfg.n_sparse_blocks > 0 && cfg.n_moe_blocks == 0 && cfg.n_gdp_blocks == 0) {
            // structurally fine; nothing else to check
        }
        if (cfg.blocks.empty()) {
            err = "params.json: hybrid_layer_pattern has no blocks";
            return false;
        }
        out = std::move(cfg);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool load_nemochonk_params(const std::string& path, NemochonkConfig& out, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "params.json: cannot open " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return parse_nemochonk_params(text, out, err);
}

}  // namespace slender::nemochonk

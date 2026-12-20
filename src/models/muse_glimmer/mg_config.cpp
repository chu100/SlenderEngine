// src/models/muse_glimmer/mg_config.cpp - Muse Glimmer 1.5 config.json parser.
#include "mg_config.hpp"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <utility>

#include "slender/artifact/json.hpp"

namespace slender::muse_glimmer {
namespace {

using slender::json::Value;

bool get_int(const Value& obj, const char* key, int& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    int64_t got = 0;
    if (!v->integer(got) || got < -2147483647LL || got > 2147483647LL) {
        err = std::string("muse_glimmer config.json: ") + key + " is not a valid integer";
        return false;
    }
    out = static_cast<int>(got);
    return true;
}

bool get_float(const Value& obj, const char* key, float& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != slender::json::Kind::Number || !std::isfinite(v->number)) {
        err = std::string("muse_glimmer config.json: ") + key + " is not a finite number";
        return false;
    }
    out = static_cast<float>(v->number);
    return true;
}

bool get_bool(const Value& obj, const char* key, bool& out, std::string& err) {
    const Value* v = obj.get(key);
    if (v == nullptr) return true;
    if (v->kind != slender::json::Kind::Bool) {
        err = std::string("muse_glimmer config.json: ") + key + " is not a boolean";
        return false;
    }
    out = v->boolean;
    return true;
}

}  // namespace

bool parse_mg_config(const std::string& json_text, MgConfig& out, std::string& err) {
    try {
        const Value root = slender::json::parse(json_text.data(), json_text.size(), "config.json");
        if (!root.is_obj()) {
            err = "muse_glimmer config.json: top level is not an object";
            return false;
        }

        const Value* tc = root.get("text_config");
        if (tc != nullptr) {
            if (!tc->is_obj()) {
                err = "muse_glimmer config.json: text_config is not an object";
                return false;
            }
        } else {
            tc = &root;
        }

        MgConfig cfg;
        if (!get_int(*tc, "num_hidden_layers", cfg.num_hidden_layers, err)) return false;
        if (!get_int(*tc, "hidden_size", cfg.hidden_size, err)) return false;
        if (!get_int(*tc, "intermediate_size", cfg.intermediate_size, err)) return false;
        if (!get_int(*tc, "num_attention_heads", cfg.num_attention_heads, err)) return false;
        if (!get_int(*tc, "num_key_value_heads", cfg.num_key_value_heads, err)) return false;
        if (!get_int(*tc, "head_dim", cfg.head_dim, err)) return false;
        if (!get_int(*tc, "sliding_window", cfg.sliding_window, err)) return false;
        if (!get_int(*tc, "vocab_size", cfg.vocab_size, err)) return false;
        if (!get_int(*tc, "max_position_embeddings", cfg.max_position_embeddings, err)) return false;

        if (!get_float(*tc, "rms_norm_eps", cfg.rms_norm_eps, err)) return false;
        if (!get_float(*tc, "post_norm_eps", cfg.post_norm_eps, err)) return false;
        if (!get_float(*tc, "qk_scale_factor", cfg.qk_scale_factor, err)) return false;
        if (!get_float(*tc, "output_multiplier", cfg.output_multiplier, err)) return false;
        if (!get_float(*tc, "final_logit_softcapping", cfg.final_logit_softcapping, err)) return false;

        if (const Value* rope_params = tc->get("rope_parameters")) {
            if (rope_params->is_obj()) {
                if (!get_float(*rope_params, "rope_theta", cfg.rope_theta, err)) return false;
            }
        } else {
            if (!get_float(*tc, "rope_theta", cfg.rope_theta, err)) return false;
        }

        if (!get_int(*tc, "bos_token_id", cfg.bos_token_id, err)) return false;
        if (!get_int(*tc, "eos_token_id", cfg.eos_token_id, err)) return false;
        if (!get_int(*tc, "pad_token_id", cfg.pad_token_id, err)) return false;
        if (!get_bool(*tc, "tie_word_embeddings", cfg.tie_word_embeddings, err)) return false;
        if (!get_bool(*tc, "attention_bias", cfg.attention_bias, err)) return false;

        cfg.layer_types.clear();
        if (const Value* lt = tc->get("layer_types")) {
            if (lt->kind != slender::json::Kind::Array) {
                err = "muse_glimmer config.json: layer_types is not an array";
                return false;
            }
            if (static_cast<int>(lt->array.size()) != cfg.num_hidden_layers) {
                err = "muse_glimmer config.json: layer_types length does not match num_hidden_layers";
                return false;
            }
            cfg.layer_types.reserve(lt->array.size());
            for (const Value& entry : lt->array) {
                if (!entry.is_str()) {
                    err = "muse_glimmer config.json: layer_types entry is not a string";
                    return false;
                }
                if (entry.string == "sliding_attention") {
                    cfg.layer_types.push_back(MgLayerKind::SlidingAttention);
                } else if (entry.string == "full_attention") {
                    cfg.layer_types.push_back(MgLayerKind::FullAttention);
                } else {
                    err = "muse_glimmer config.json: unknown layer_types entry '" + entry.string + "'";
                    return false;
                }
            }
        } else {
            cfg.layer_types.reserve(static_cast<size_t>(cfg.num_hidden_layers));
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                cfg.layer_types.push_back((i % 4 == 3) ? MgLayerKind::FullAttention : MgLayerKind::SlidingAttention);
            }
        }

        if (cfg.num_hidden_layers <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0 ||
            cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0 || cfg.head_dim <= 0 ||
            cfg.vocab_size <= 0 || cfg.sliding_window <= 0) {
            err = "muse_glimmer config.json: dimensions must be positive";
            return false;
        }
        if ((cfg.num_attention_heads % cfg.num_key_value_heads) != 0) {
            err = "muse_glimmer config.json: num_attention_heads must be divisible by num_key_value_heads";
            return false;
        }
        if ((cfg.hidden_size % 256) != 0 || (cfg.intermediate_size % 256) != 0) {
            err = "muse_glimmer config.json: hidden_size and intermediate_size must be multiples of 256";
            return false;
        }
        if ((cfg.q_dim() % 256) != 0 || (cfg.kv_dim() % 256) != 0) {
            err = "muse_glimmer config.json: q_dim and kv_dim must be multiples of 256";
            return false;
        }
        if ((cfg.head_dim % 2) != 0) {
            err = "muse_glimmer config.json: head_dim must be even for rotate_half RoPE";
            return false;
        }
        if (cfg.tie_word_embeddings) {
            err = "muse_glimmer config.json: tie_word_embeddings=true is not supported (separate lm_head expected)";
            return false;
        }
        if (cfg.attention_bias) {
            err = "muse_glimmer config.json: attention_bias=true is not supported";
            return false;
        }
        if (cfg.rms_norm_eps <= 0.0f || cfg.post_norm_eps <= 0.0f || cfg.rope_theta <= 0.0f) {
            err = "muse_glimmer config.json: rms_norm_eps, post_norm_eps, and rope_theta must be positive";
            return false;
        }

        out = std::move(cfg);
        return true;
    } catch (const std::exception& e) {
        err = std::string("muse_glimmer config.json: ") + e.what();
        return false;
    }
}

bool load_mg_config(const std::string& path, MgConfig& out, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "muse_glimmer config.json: cannot open " + path;
        return false;
    }
    const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    return parse_mg_config(text, out, err);
}

}  // namespace slender::muse_glimmer

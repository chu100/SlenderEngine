// src/models/nemochonk/nc_weights.cpp - checkpoint naming, shard index and CPU reference codecs.
#include "nc_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "slender/artifact/json.hpp"

namespace slender::nemochonk {
namespace {

bool starts_with(const std::string& s, const char* prefix) {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

int round_to_even(double v) {
    const double f = std::floor(v);
    const double frac = v - f;
    if (frac > 0.5) return (int) f + 1;
    if (frac < 0.5) return (int) f;
    return ((int) f & 1) ? (int) f + 1 : (int) f;
}

}  // namespace

bool is_skipped_weight_name(const std::string& name) {
    if (starts_with(name, "mtp_")) return true;
    if (name.find(".image_tokens_fake_quantizer") != std::string::npos) return true;
    if (starts_with(name, "vision_")) return true;
    if (starts_with(name, "patch_merger.")) return true;
    if (starts_with(name, "pre_mm_projector_norm.")) return true;
    if (starts_with(name, "mm_embeddings.vision_encoder.")) return true;
    if (starts_with(name, "mm_embeddings.patch_merger.")) return true;
    if (starts_with(name, "mm_embeddings.pre_mm_projector_norm.")) return true;
    if (starts_with(name, "mm_embeddings.vision_language_projection.")) return true;
    return false;
}

WeightTarget map_weight_name(const NemochonkConfig& cfg, const std::string& name) {
    WeightTarget target;
    if (is_skipped_weight_name(name)) return target;
    if (name == "tok_embeddings.weight" || name == "mm_embeddings.tok_embeddings.weight" || name == "norm.weight" ||
        name == "output.weight" || name == "wide_residual_readout.read_logit") {
        target.scope = WeightScope::Global;
        target.key = (name == "mm_embeddings.tok_embeddings.weight") ? "tok_embeddings.weight" : name;
        return target;
    }
    const std::string prefix = "layers.";
    if (!starts_with(name, prefix.c_str())) return target;
    const size_t dot = name.find('.', prefix.size());
    if (dot == std::string::npos || dot == prefix.size()) return target;
    int sublayer = 0;
    for (size_t i = prefix.size(); i < dot; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') return target;
        sublayer = sublayer * 10 + (c - '0');
        if (sublayer > 1000) return target;
    }
    if (sublayer < 0 || sublayer >= NemochonkConfig::kNumSublayers) return target;
    target.scope = WeightScope::Block;
    target.block = cfg.sublayer_to_block[(size_t) sublayer];
    target.key = name.substr(dot + 1);
    return target;
}

float e2m1_to_float(uint8_t code) {
    static constexpr float kE2M1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    return kE2M1[code & 0x0F];
}

float e8m0_to_float(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : (uint32_t) b << 23;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

void decode_mxfp4_row(const uint8_t* packed, const uint8_t* scales, int64_t k, float* out) {
    for (int64_t block = 0; block < k / 32; ++block) {
        const float scale = e8m0_to_float(scales[block]);
        const uint8_t* p = packed + block * 16;
        const int64_t base = block * 32;
        for (int j = 0; j < 16; ++j) {
            out[base + 2 * j] = e2m1_to_float(p[j] & 0x0F) * scale;
            out[base + 2 * j + 1] = e2m1_to_float((p[j] >> 4) & 0x0F) * scale;
        }
    }
}

bool mxfp8_scale_to_e8m0(float scale, uint8_t& out) {
    if (!(scale > 0.0f) || !std::isfinite(scale)) return false;
    uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    if ((bits & 0x807FFFFFu) != 0) return false;   // sign=0, mantissa=0: a power of two
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp < 1 || exp > 254) return false;
    out = (uint8_t) exp;
    return true;
}

float e4m3fn_to_float(uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp = (code >> 3) & 0x0F;
    const int mant = code & 0x07;
    if (exp == 15 && mant == 7) return std::numeric_limits<float>::quiet_NaN();
    float value = 0.0f;
    if (exp == 0) {
        value = std::ldexp((float) mant, -9);
    } else {
        value = std::ldexp(1.0f + (float) mant / 8.0f, exp - 7);
    }
    return sign ? -value : value;
}

uint8_t float_to_e4m3fn(float value) {
    if (std::isnan(value)) return 0x7F;
    const uint8_t sign = std::signbit(value) ? 0x80u : 0x00u;
    double a = std::fabs((double) value);
    if (a > 448.0) a = 448.0;
    if (a == 0.0) return sign;
    if (a < std::ldexp(1.0, -6)) {
        const int m = round_to_even(a * 512.0);
        if (m >= 8) return (uint8_t) (sign | 0x08u);   // rounded up to the minimum normal
        return (uint8_t) (sign | (uint8_t) m);
    }
    int e = std::ilogb(a);
    const double scaled = std::ldexp(a, 3 - e);
    int m = round_to_even(scaled);
    if (m == 16) {
        m = 8;
        ++e;
    }
    int exp_field = e + 7;
    int mant = m - 8;
    if (exp_field < 0) {
        exp_field = 0;
        mant = 0;
    }
    if (exp_field >= 15 && (exp_field > 15 || mant > 6)) return (uint8_t) (sign | 0x7Eu);  // saturate at 448
    return (uint8_t) (sign | (uint8_t) ((exp_field << 3) | mant));
}

float bf16_to_float(uint16_t bits) {
    const uint32_t u = (uint32_t) bits << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

bool convert_bf16_qscale_to_mxfp8(const uint16_t* bf16_weight, const float* qscale_weight, int64_t rows, int64_t cols,
                                  uint8_t* out_fp8, uint8_t* out_e8m0, std::string& err) {
    if (rows < 0 || cols < 0 || cols % 32 != 0) {
        err = "MXFP8 conversion: matrix shape is not a multiple of 1x32";
        return false;
    }
    if (rows == 0 || cols == 0) return true;
    if (bf16_weight == nullptr || qscale_weight == nullptr || out_fp8 == nullptr || out_e8m0 == nullptr) {
        err = "MXFP8 conversion: null input or output";
        return false;
    }
    const int64_t blocks = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks; ++b) {
            const float scale = qscale_weight[r * blocks + b];
            uint8_t e8m0 = 0;
            if (!mxfp8_scale_to_e8m0(scale, e8m0)) {
                err = "MXFP8 conversion: qscale_weight is not a positive power-of-two normal";
                return false;
            }
            out_e8m0[r * blocks + b] = e8m0;
            const int64_t base = r * cols + b * 32;
            for (int k = 0; k < 32; ++k) {
                const float w = bf16_to_float(bf16_weight[base + k]);
                float scaled = w / scale;
                if (!std::isnan(scaled)) {
                    if (scaled > 448.0f) scaled = 448.0f;
                    if (scaled < -448.0f) scaled = -448.0f;
                }
                out_fp8[base + k] = float_to_e4m3fn(scaled);
            }
        }
    }
    return true;
}

bool NemochonkCheckpoint::open_dir(const std::string& dir, std::string& err) {
    const std::filesystem::path index = std::filesystem::path(dir) / "consolidated.safetensors.index.json";
    return open_index(index.string(), err);
}

bool NemochonkCheckpoint::open_index(const std::string& index_path, std::string& err) {
    try {
        std::ifstream file(index_path, std::ios::binary);
        if (!file) {
            err = "NemoChonk checkpoint: cannot open " + index_path;
            return false;
        }
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const slender::json::Value root = slender::json::parse(text.data(), text.size(), "safetensors index");
        const slender::json::Value* weight_map = root.get("weight_map");
        if (weight_map == nullptr || !weight_map->is_obj()) {
            err = "NemoChonk checkpoint: index weight_map is missing or not an object";
            return false;
        }
        std::map<std::string, std::string> map;
        std::vector<std::string> shard_names;
        for (const slender::json::Member& member : weight_map->object) {
            if (!member.second.is_str() || member.second.string.empty()) {
                err = "NemoChonk checkpoint: index weight_map entry for " + member.first + " is not a shard name";
                return false;
            }
            map[member.first] = member.second.string;
            if (std::find(shard_names.begin(), shard_names.end(), member.second.string) == shard_names.end())
                shard_names.push_back(member.second.string);
        }
        const std::filesystem::path dir = std::filesystem::path(index_path).parent_path();
        std::map<std::string, std::unique_ptr<SafetensorsFile>> shards;
        for (const std::string& shard_name : shard_names) {
            if (!starts_with(shard_name, "consolidated-") || !ends_with(shard_name, ".safetensors")) {
                err = "NemoChonk checkpoint: unexpected shard name " + shard_name;
                return false;
            }
            shards[shard_name] = std::make_unique<SafetensorsFile>((dir / shard_name).string());
        }
        weight_map_ = std::move(map);
        shards_ = std::move(shards);
        return true;
    } catch (const std::exception& e) {
        err = std::string("NemoChonk checkpoint: ") + e.what();
        return false;
    }
}

const uint8_t* NemochonkCheckpoint::tensor_bytes(const std::string& name, const StTensor** out_tensor,
                                                  std::string& err) const {
    const auto mapped = weight_map_.find(name);
    if (mapped == weight_map_.end()) {
        err = "NemoChonk checkpoint: tensor not in index: " + name;
        return nullptr;
    }
    const auto shard = shards_.find(mapped->second);
    if (shard == shards_.end()) {
        err = "NemoChonk checkpoint: shard not open: " + mapped->second;
        return nullptr;
    }
    const StTensor* tensor = shard->second->find(name);
    if (tensor == nullptr) {
        err = "NemoChonk checkpoint: tensor missing from shard " + mapped->second + ": " + name;
        return nullptr;
    }
    if (out_tensor != nullptr) *out_tensor = tensor;
    return shard->second->data(*tensor);
}

}  // namespace slender::nemochonk

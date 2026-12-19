// src/models/nemochonk/nc_weights.hpp - NemoChonk checkpoint naming, shard index and CPU reference codecs.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>

#include "nc_config.hpp"
#include "slender/artifact/safetensors_reader.hpp"

namespace slender::nemochonk {

enum class WeightScope : uint8_t { Skip, Global, Block };

/// The destination of one checkpoint tensor name.
struct WeightTarget {
    WeightScope scope = WeightScope::Skip;
    int block = -1;
    std::string key;   ///< global tensor name, or the within-block suffix after `layers.<sublayer>.`
};

/// Maps `layers.<sublayer>.<rest>` through the 72-sublayer -> 40-block map; global tensors stay global; vision and MTP
/// tensors are skipped.
WeightTarget map_weight_name(const NemochonkConfig& cfg, const std::string& name);

/// True for the checkpoint's vision tower, vision adapter and MTP tensors, which Phase 1 does not load.
bool is_skipped_weight_name(const std::string& name);

// ---- MXFP4 reference decoding (routed experts) ---------------------------------------------------------------

/// E2M1 codebook, 4-bit codes 0..15: {0, .5, 1, 1.5, 2, 3, 4, 6} and the same negative values.
float e2m1_to_float(uint8_t code);

/// E8M0 block scale: byte b is 2^(b-127); b==0 is the 2^-127 subnormal (0x00400000).
float e8m0_to_float(uint8_t b);

/// Decodes `k` values from adjacent-pair MXFP4 (byte j low nibble = element 2j, high nibble = element 2j+1) with one
/// E8M0 scale per 32 values. `k` must be a multiple of 32.
void decode_mxfp4_row(const uint8_t* packed, const uint8_t* scales, int64_t k, float* out);

// ---- MXFP8 load-time conversion --------------------------------------------------------------------------------

/// Positive power-of-two FP32 scale -> E8M0 exponent byte. False when the scale is not a positive normal power of two
/// or its exponent is outside 1..254.
bool mxfp8_scale_to_e8m0(float scale, uint8_t& out);

/// IEEE E4M3FN decode (no Inf, 0x7F/0xFF NaN, max 448).
float e4m3fn_to_float(uint8_t code);

/// FP32 -> E4M3FN with round-to-nearest-even and saturation to +-448.
uint8_t float_to_e4m3fn(float value);

/// BF16 bits -> FP32.
float bf16_to_float(uint16_t bits);

/// Converts a BF16 linear (`[rows, cols]`, `cols % 32 == 0`) and its FP32 `qscale_weight` (`[rows, cols/32]`, one
/// 1x32 block scale) into F8_E4M3FN weights and U8 E8M0 scales.
bool convert_bf16_qscale_to_mxfp8(const uint16_t* bf16_weight, const float* qscale_weight, int64_t rows, int64_t cols,
                                  uint8_t* out_fp8, uint8_t* out_e8m0, std::string& err);

/// The `consolidated.safetensors.index.json` weight map plus the mmapped `consolidated-*.safetensors` shards.
class NemochonkCheckpoint {
public:
    /// Opens `<dir>/consolidated.safetensors.index.json` and every shard its weight_map names.
    bool open_dir(const std::string& dir, std::string& err);
    /// Opens an explicit index file and its shards relative to the index's directory.
    bool open_index(const std::string& index_path, std::string& err);

    const std::map<std::string, std::string>& weight_map() const { return weight_map_; }
    const std::map<std::string, std::unique_ptr<SafetensorsFile>>& shards() const { return shards_; }

    /// Returns the mapped tensor bytes and, optionally, its header record. Throws nothing; sets `err` and returns
    /// nullptr when the name is unknown or malformed.
    const uint8_t* tensor_bytes(const std::string& name, const StTensor** out_tensor, std::string& err) const;

private:
    std::map<std::string, std::string> weight_map_;
    std::map<std::string, std::unique_ptr<SafetensorsFile>> shards_;
};

}  // namespace slender::nemochonk

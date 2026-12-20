// src/models/muse_glimmer/mg_model.hpp - Muse Glimmer 1.5 Day-0 CUDA forward engine & backend factory.
//
// Zero <cuda_runtime.h> or slender_env.hpp in this header.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "mg_config.hpp"
#include "mg_weights.hpp"
#include "slender/runtime/backend.hpp"

namespace slender::muse_glimmer {

struct MgOpenOptions {
    std::string model_dir;              ///< Directory containing config.json + model.safetensors.index.json
    int max_context = 4096;             ///< Maximum sequence length for KV cache sizing (default 4096 Day-0)
    int host_embed = -1;                ///< -1 = auto by free VRAM, 0 = force GPU embed, 1 = force host embed
    size_t reserve_bytes = 1024ull * 1024ull * 1024ull;  ///< Reserve 1 GiB for CUDA context + scratch
};

/// Parses Muse Glimmer CLI options (`--model`/`--native`/`-m`, `--ctx`/`--max-context`/`-c`,
/// `--host-embed`/`--no-host-embed`). Unknown flags are ignored.
bool mg_parse_args(int argc, char** argv, MgOpenOptions& opts, std::string& err);

/// Day-0 single-sequence text-only Muse Glimmer 1.5 engine (BF16 KV, CodeStrips W4A16 projections).
class MuseGlimmerModel {
public:
    ~MuseGlimmerModel();
    MuseGlimmerModel(const MuseGlimmerModel&) = delete;
    MuseGlimmerModel& operator=(const MuseGlimmerModel&) = delete;

    static std::unique_ptr<MuseGlimmerModel> open(const MgOpenOptions& opts, std::string& err);

    /// Runs one token through all 52 layers at KV position `pos`, updates the KV cache,
    /// and populates host `last_logits()` (FP32, length `vocab()`).
    bool forward(int32_t token_id, int pos, std::string& err);

    /// Simple Day-0 prompt loop: feeds `ids[0..n-1]` sequentially starting at `position()`.
    bool prefill(const int32_t* ids, int64_t n, std::string& err);

    /// Runs one decode token at `position()` and advances `position()` by 1.
    bool decode(int32_t token_id, std::string& err);

    /// Resets sequence position to 0 and clears host logits.
    bool reset(std::string& err);

    int vocab() const;
    int eos_id() const;
    int bos_id() const;
    int64_t capacity() const;
    int64_t position() const;
    int32_t last_argmax() const;
    const float* last_logits() const;
    const MgConfig& config() const;
    const MgPlacementPlan& placement() const;

private:
    MuseGlimmerModel();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::muse_glimmer

namespace slender::models {

/// Factory matching `nemochonk_open` for registration in `src/models/backends.cpp`.
std::unique_ptr<slender::runtime::ModelBackend> muse_glimmer_open(const slender::runtime::OpenRequest& req,
                                                                  std::string& err);

}  // namespace slender::models

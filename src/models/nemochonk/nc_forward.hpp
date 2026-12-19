// src/models/nemochonk/nc_forward.hpp - NemoChonk Day-0 CUDA engine: loader + single-token forward + state.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace strata::nemochonk {

struct NcOpenOptions {
    std::string model_dir;    ///< directory with params.json + consolidated safetensors index/shards
    std::string bank_path;    ///< empty: <model_dir>/nc_experts.bank (or STRATA_NC_BANK)
    int max_context = 0;      ///< 0: min(max_position_embeddings, 8192)
};

/// One session's model weights + streaming pager + device state (single sequence, batch 1).
class NcEngine {
public:
    ~NcEngine();
    static std::unique_ptr<NcEngine> open(const NcOpenOptions& opts, std::string& err);

    int vocab() const;
    int eos_id() const;
    int64_t capacity() const;
    int64_t position() const;
    /// Runs one token through the full text trunk, appends it to the KV caches at the current position and leaves
    /// the last-position logits in last_logits() (host FP32, length vocab()).
    bool forward_token(int32_t tok, std::string& err);
    /// Fresh sequence: zero the conv/GDP state, position 0, last logits cleared.
    bool reset(std::string& err);
    int32_t last_argmax() const;
    const float* last_logits() const;
    bool bf16_trunk() const;

    // Pager statistics (for the parity report).
    uint64_t nvme_reads() const;
    uint64_t ram_hits() const;
    uint64_t records_fetched() const;
    size_t ram_slots() const;
    int vram_slots() const;

private:
    NcEngine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nemochonk

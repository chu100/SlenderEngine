// src/models/nemochonk/nc_forward.hpp - NemoChonk Day-0 CUDA engine: loader + single-token forward + state.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace slender::nemochonk {

/// Options for one NcEngine::open() call.  The CLI flags are parsed into this struct by nc_parse_args() (below), so
/// the sentinels distinguish "not given on the command line" from an explicit value: a field that was not given is
/// left at its sentinel and NcEngine::open() then consults the matching SLENDER_NC_* environment variable and, when
/// that is unset too, the OOM-safe auto default.  Explicit flags always win over environment and auto defaults.
struct NcOpenOptions {
    std::string model_dir;        ///< directory with params.json + consolidated safetensors index/shards
    std::string bank_path;        ///< empty: SLENDER_NC_BANK, then <model_dir>/nc_experts.bank (--bank / --ssd)
    std::string bank_path2;       ///< empty: single drive (SLENDER_NC_BANK2 when set); else a full copy of the bank that
                                  ///< serves the odd expert ids (--bank2 / --ssd2)
    int max_context = 0;          ///< 0: min(max_position_embeddings, 8192) (--ctx / --max-context / -c)
    double ram_cache_gib = -1.0;  ///< < 0: unset (SLENDER_NC_RAM_CACHE_GIB, then auto-sized); 0 = pure SSD streaming
    int host_embed = -1;          ///< -1: unset (SLENDER_NC_HOST_EMBED, then auto by free VRAM); 0 = off; 1 = on
    int vram_slots = 0;           ///< 1..14336: explicit VRAM cache slots; <= 0: unset (SLENDER_NC_VRAM_SLOTS, then auto/32)
    double vram_cache_gib = -1.0; ///< < 0: unset; 0: auto from free VRAM - 0.75 GiB reserve; > 0: explicit GiB budget
    int bank_layout = -1;         ///< -1: auto (.meta sidecar -> raw); 0: raw; 1: col4 (CodeStrips Col4Interleaved)
};

/// Parses the NemoChonk backend CLI into `opts` (updating only the fields whose flags are present; last wins on
/// repeats).  Recognised flags:
///   --model <dir> / --native <dir> / -m <dir>     -> model_dir
///   --ctx <N> / --max-context <N> / -c <N>         -> max_context (positive integer; 0 is not accepted)
///   --bank <path> / --ssd <path>                   -> bank_path
///   --bank2 <path> / --ssd2 <path>                 -> bank_path2
///   --ram-cache-gib <N> / --ram <N>                -> ram_cache_gib (non-negative; 0 = pure SSD streaming)
///   --host-embed / --no-host-embed                 -> host_embed (1 / 0)
///   --vram-slots <N>                               -> vram_slots (integer 1..14336)
///   --vram-cache-gib <N>                           -> vram_cache_gib (non-negative; 0 = auto from free VRAM)
///   --bank-layout <raw|col4>                       -> bank_layout (0 = raw, 1 = col4)
/// Long flags also accept the `--flag=value` form.  Unknown flags are ignored (the serve loop forwards many flags
/// that are not NemoChonk options).  Returns false and sets a "nemochonk: ..." error in `err` on a missing value or
/// an invalid value.  CPU-only: makes no CUDA calls, so the unit test can exercise it without a GPU.
bool nc_parse_args(int argc, char** argv, NcOpenOptions& opts, std::string& err);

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
    /// Runs a chunk of tokens through the full text trunk (seam for Phase 4b batched/deduplicated prefill).
    bool forward_chunk(const int32_t* toks, int n, std::string& err);
    /// Fresh sequence: zero the conv/GDP state, position 0, last logits cleared.
    bool reset(std::string& err);
    int32_t last_argmax() const;
    const float* last_logits() const;
    bool bf16_trunk() const;

    // Pager statistics (for the parity report).
    uint64_t nvme_reads() const;
    uint64_t ram_hits() const;
    uint64_t vram_hits() const;
    uint64_t records_fetched() const;
    size_t ram_slots() const;
    int vram_slots() const;

private:
    NcEngine();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace slender::nemochonk

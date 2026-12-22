// src/models/nemochonk/nc_pal12_cache.hpp - Phase 3B.5a startup path: fast CPU PAL12 packing + validated binary
// sidecar cache for the packed coalesced PAL12 GDP arenas.
//
// The sidecar cache stores the exact bytes that `read_upload_gdp_layer` uploads to the per-layer PAL12 device arena,
// so a cache hit rebuilds bitwise-identical device buffers without re-reading the BF16 GDP weights or re-packing
// them.  The cache is keyed by a caller-built opaque key (PAL12 format version + model/layer/matrix shapes +
// checkpoint shard identity) and carries a full-payload 64-bit checksum: a stale key, a truncated file or a single
// flipped payload byte is rejected and the caller silently rebuilds the cache from the checkpoint.
//
// Everything in this header is CPU-only (no CUDA calls); the arena upload happens in nc_forward.cu.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "nc_kernels.hpp"   // NcPal12Host (CUDA-free POD/vector header)

namespace slender::nemochonk {

// ---- small portable parallel helpers (used by the startup load path) ------------------------------------------

/// Worker count for the startup load path: hardware concurrency, capped to 32; 1 when unknown.  Override for
/// measurements with SLENDER_NC_LOAD_THREADS=<n> (clamped to 1..64).
int nc_load_threads();

/// Runs `fn(begin, end, tid)` over contiguous chunks of [0, n) (chunk boundaries are deterministic).  `threads` is
/// clamped to [1, n]; n <= 0 runs nothing.  Exceptions from `fn` are not caught: callers only throw nothing here.
void nc_parallel_chunks(int n, int threads, const std::function<void(int begin, int end, int tid)>& fn);

/// Copies `bytes` from `src` to `dst`; large copies are split across nc_load_threads() workers so page faults on a
/// memory-mapped checkpoint are taken in parallel.  `dst`/`src` must not overlap.
void nc_parallel_copy(void* dst, const void* src, size_t bytes);

// ---- validated 64-bit content hash (FNV-style 4-lane; integrity, not cryptography) -----------------------------
uint64_t nc_hash64(const void* data, size_t bytes, uint64_t seed = 0);

// ---- PAL12 host layout: one layer = up to 7 matrices in one contiguous arena ----------------------------------
// Byte offsets are relative to the start of the layer arena; every sub-buffer is 256-byte aligned.  This is the
// layout `read_upload_gdp_layer` builds and `add_layer`/`layer_arena` persist.
struct NcPal12MatMeta {
    int32_t in = 0;
    int32_t out = 0;
    uint32_t pal32[16] = {};
    uint64_t sm_off = 0;
    uint64_t e4_off = 0;
    uint64_t pal_off = 0;
    uint64_t off_off = 0;
    uint64_t col_off = 0;
    uint64_t exp_off = 0;
    uint64_t esc_col_count = 0;
    uint64_t esc_exp_count = 0;
};

struct NcPal12LayerMeta {
    uint64_t arena_bytes = 0;
    std::vector<NcPal12MatMeta> mats;
};

/// Serialized size of one layer-index record for `n_mats` matrices.
size_t nc_pal12_layer_index_bytes(size_t n_mats);

// ---- sidecar cache format (version 1) -------------------------------------------------------------------------
// File: [128-byte header][key bytes][payload: layer 0 arena | layer 1 arena | ...][index: per-layer metadata]
// Header: magic "NCPAL12C", u32 version, u32 header_bytes, u64 key_bytes, u64 key_hash, u64 payload_bytes,
//         u64 payload_hash, u64 index_offset, u64 index_bytes, u32 layer_count, u32 reserved, u64 reserved[4].
// The writer streams each layer's arena into "<path>.tmp" and atomically renames it into place on finish(), so a
// crashed/aborted build never leaves a half-written cache at `path`.
class NcPal12CacheWriter {
public:
    NcPal12CacheWriter();
    ~NcPal12CacheWriter();
    NcPal12CacheWriter(const NcPal12CacheWriter&) = delete;
    NcPal12CacheWriter& operator=(const NcPal12CacheWriter&) = delete;

    /// Opens `path + ".tmp"` and writes the header/key placeholder.  `expected_layers` is the number of GDP layers
    /// that will be added (must match `layer_count` in the header; add_layer rejects extras).
    bool open(const std::string& path, const std::vector<uint8_t>& key, uint32_t expected_layers, std::string& err);
    /// Appends one layer: `meta` (with mats[i] offsets matching the arena layout) + the arena bytes.
    bool add_layer(const NcPal12LayerMeta& meta, const void* arena, size_t arena_bytes, std::string& err);
    /// Writes the index, patches the header, closes and renames the temp file over `path`.
    bool finish(std::string& err);
    /// Closes and deletes the temp file; safe to call after a failed add_layer or on an engine-open error.
    void abandon();
    bool is_open() const { return file_ != nullptr; }
    uint32_t layers_added() const { return layers_added_; }
    uint64_t payload_hash() const { return payload_hash_; }
    uint64_t payload_bytes() const { return payload_bytes_; }

private:
    std::string path_;
    std::string tmp_path_;
    void* file_ = nullptr;   // std::FILE*
    std::vector<uint8_t> key_;
    uint32_t expected_layers_ = 0;
    uint32_t layers_added_ = 0;
    uint64_t payload_hash_ = 0;
    uint64_t payload_bytes_ = 0;
    std::vector<uint8_t> index_;
};

/// Read side: open() validates magic/version/header/file size/key hash/key bytes/layer count/index consistency;
/// load_payload() reads the whole payload (in parallel) and verifies its checksum before any byte is uploaded.
class NcPal12CacheReader {
public:
    NcPal12CacheReader();
    ~NcPal12CacheReader();
    NcPal12CacheReader(const NcPal12CacheReader&) = delete;
    NcPal12CacheReader& operator=(const NcPal12CacheReader&) = delete;

    bool open(const std::string& path, const std::vector<uint8_t>& key, uint32_t expected_layers, std::string& err);
    uint32_t layers() const { return (uint32_t) layers_.size(); }
    const NcPal12LayerMeta& layer(uint32_t i) const { return layers_[i].meta; }
    /// Reads + checksum-verifies the payload.  On success layer_arena(i) points at layer i's arena bytes.
    bool load_payload(std::string& err);

    /// Optional: called instead of the default full-payload hash check by tests.  Not needed by the engine.
    uint64_t payload_hash() const { return payload_hash_; }
    uint64_t payload_bytes() const { return payload_bytes_; }
    const uint8_t* layer_arena(uint32_t i) const { return payload_.data() + layers_[i].payload_off; }

private:
    struct LayerRead {
        NcPal12LayerMeta meta;
        size_t payload_off = 0;   // byte offset inside payload_
    };
    std::string path_;
    uint32_t layers_total_ = 0;
    uint64_t payload_bytes_ = 0;
    uint64_t payload_hash_ = 0;
    uint64_t payload_off_ = 0;
    std::vector<LayerRead> layers_;
    std::vector<uint8_t> payload_;
};

}  // namespace slender::nemochonk

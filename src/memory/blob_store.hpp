// src/memory/blob_store.hpp - the mapped expert arena (the blob cache): keyed, validated, read-only (MR-5).
//
// Moved verbatim out of src/qwen35/q36_engine.cu's `namespace blobcache`; the engine's own explanation of why the
// arena is a file mapping follows unchanged.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "models/model_types.hpp"

namespace slender::memory::blobcache {

// ------------------------------------------------------------------------------------------------ the blob cache
// The hybrid mode keeps every expert's blob ([gate | up | down], `stride` apart, kMmqTail after each layer) in host
// memory. When the driver will not pin that much (an 8 GB card with 32 GB of RAM: 18.7 GiB for UD-Q4_K_M), the
// fallback was a private malloc: 18.7 GiB of committed memory that only the pagefile can take back, which left
// ~0 MB free on 32 GB. Instead the same bytes are written once to a cache file beside the model and mapped read-only:
// the pages are file-backed, so Windows (or Linux) can move cold experts to the standby list / page cache and read
// them back from the SSD, like llama.cpp's mmap of the GGUF. The engine only ever reads the arena (slot copies, the
// prompt's staging copies, the CPU pool), so the bytes and every output are the same as with the malloc'd copy.
// SLENDER_Q36_BLOB_CACHE=<path> picks the file, =0 keeps the old malloc. Default: <model>.q36blobs.

struct Map {
    const uint8_t* base = nullptr;   // the arena (after the header)
    size_t size = 0;
};

/// The arena for `layers` (each L->stride * ne + kMmqTail), mapped from the cache file named after the model (or
/// SLENDER_Q36_BLOB_CACHE); false + why to keep the malloc.
bool arena(const std::string& model, const std::vector<slender::models::Layer*>& layers, int64_t ne, size_t host,
           Map& out, std::string& why);

}  // namespace slender::memory::blobcache

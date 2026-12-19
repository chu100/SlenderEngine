// src/memory/alloc.hpp - the engine's device allocations (MR-5).
//
// Zeroed device buffers, as moved verbatim out of src/qwen35/q36_engine.cu: `dalloc` for a float buffer,
// `dalloc_t<T>` for any type, `kv_alloc` for a KV cache (see kv.hpp for the element size).
#pragma once

#include <cstddef>

#include "memory/detail.hpp"

namespace slender::memory {

float* dalloc(size_t n);

template <class T> T* dalloc_t(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

/// n KV cells' elements (see kv_cfg), zeroed; kept as float* and cast to the element type by the kernels
float* kv_alloc(size_t n);

}  // namespace slender::memory

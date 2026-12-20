// src/memory/alloc.cu - the device allocations of src/memory/alloc.hpp, moved verbatim out of
// src/qwen35/q36_engine.cu (MR-5).
#include "memory/alloc.hpp"

#include "memory/kv.hpp"

namespace slender::memory {

float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}

float* kv_alloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, kv_bytes(n)));
    CK(cudaMemset(p, 0, kv_bytes(n)));
    return p;
}

}  // namespace slender::memory

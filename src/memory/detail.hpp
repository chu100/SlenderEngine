// src/memory/detail.hpp - the memory module's shared internals: the engine's CUDA check macro and its clock (MR-5).
//
// Moved verbatim out of src/qwen35/q36_engine.cu: `CK` was the engine's check for every CUDA call and every buffer
// allocation, `Clock` / `ms_since` its timing.  They live here because the allocators, the expert streamer and the
// blob cache in this module all report and time the same way the engine does.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "slenderengine: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace slender::memory {

using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

}  // namespace slender::memory

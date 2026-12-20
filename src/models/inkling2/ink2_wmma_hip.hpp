// src/models/inkling2/ink2_wmma_hip.hpp - Inkling 2's prompt kernels for gfx11 matrix cores (HIP builds only).
//
// Off switch: SLENDER_INK2_NO_WMMA=1 keeps the portable paths.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::ink2wmma {

/// True on a gfx11 device with these kernels built, unless SLENDER_INK2_NO_WMMA=1.
bool available();

/// One layer's routed experts over a prompt chunk, NVFP4 weights decoded inside the multiply.
/// Jobs are expert-major: expert e owns jobs [off[e], off[e] + count[e]).
struct MoeLayer {
    const unsigned char* gu;      ///< expert 0's gate/up rows, [2*n_ff][n_embd] NVFP4; experts `gu_stride` bytes apart
    const unsigned char* dn;      ///< expert 0's down rows, [n_embd][n_ff] NVFP4
    size_t gu_stride, dn_stride;
    const float* s_gu;            ///< device, one a expert, or null
    const float* s_dn;            ///< device, one a expert, or null
    const float* x;               ///< device [ncols][n_embd] FP32
    float* out;                   ///< device [ncols][n_embd] FP32, overwritten
    const int* count;             ///< host [n_expert]
    const int* off;               ///< host [n_expert]
    const int* job_tok;           ///< host [ncols*top_k]
    const float* wts;             ///< host [top_k*ncols], rank-major
    const int* ids;               ///< host [top_k*ncols], rank-major
    int ncols, top_k, n_expert, n_embd, n_ff;
};

/// False (nothing launched) when the shapes or the scratch allocation rule it out.
bool moe(const MoeLayer& m, void* stream);

/// A prompt chunk's attention (24 heads of 128, 3 per KV head, relative bias, virtual sink, Q8_0 KV), the arguments
/// of `attention_prompt_q8_tc`: with `window` > 0 the chunk's own keys are read from `k_chunk` / `v_chunk` and older
/// ones from the ring `k_cache` / `v_cache` of `cache_cap` rows; otherwise every key is in the cache.
void attention(const float* q, const float* r, const float* sink, const float* relbias, const void* k_cache,
               const void* v_cache, int cache_cap, const void* k_chunk, const void* v_chunk, int pos0, int rows,
               int window, float* out, void* stream);

}  // namespace slender::ink2wmma

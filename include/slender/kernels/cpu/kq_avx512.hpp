// include/slender/kernels/cpu/kq_avx512.hpp - AVX-512 multi-token dot products for K-quant & Q8_0 expert formats
// (Q4_K/Q5_K/Q6_K against Q8_K activations; Q8_0 against Q8_0), 0-ULP bit-exact against ggml-cpu's AVX2 vec_dot
// (and kq_avx2.cpp) for every token.  See src/kernels/cpu/kq_avx512.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace slender::kernels::cpu {

/// Q4_K (12), Q5_K (13), Q6_K (14), Q8_0 (8). Defined in native_expert.cpp (baseline ISA, #795).
bool kq512_supported(int ggml_type) noexcept;
/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                   int nt, float* const* ff, int r0, int r1);
/// ff[t][r] = gelu_tanh(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); Gemma 4 GeGLU.
void kq512_gu_rows_geglu(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                         const void* const* act, int nt, float* const* ff, int r0, int r1);
/// out[t][r] = w_r . a[t], rows [r0, r1).
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

}  // namespace slender::kernels::cpu

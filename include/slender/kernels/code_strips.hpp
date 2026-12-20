// include/slender/kernels/code_strips.hpp - CUDA-free CodeStrips pack/unpack converters and scalar reference.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "slender/kernels/int_groups.hpp"

namespace slender::kernels {

// Packs raw unsigned/signed integer codes [rows * cols] plus optional raw scale/offset/large_scale arrays
// into a CodeStrips buffer described by `desc` and `layout`.
bool cs_pack_codes_raw(const IntGroups& desc, const StripLayout& layout, const uint8_t* codes_rowmajor,
                       uint8_t* dst, std::string& err);

// Reads back a single integer code at (r, c) from a CodeStrips buffer.
uint32_t cs_read_code(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, int64_t r, int64_t c);

// Converts NemoChonk/HF MXFP4 row-major matrix ([rows, cols/2] interleaved nibbles (2j, 2j+1),
// [rows, cols/32] E8M0 scales) losslessly into CodeStrips.
bool cs_from_mxfp4(const uint8_t* codes, const uint8_t* scales_e8m0, int64_t rows, int64_t cols, CodeOrder order,
                   IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err);

// Converts portable NVFP4 (ModelOpt row-major [rows, cols/2] interleaved nibbles (2j, 2j+1),
// [rows, cols/16] RAW UE4M3 scales without folded 0.5f, optional per-matrix FP32 scale) losslessly into CodeStrips.
// Supports non-multiple-of-16 tail rows (zero-padded in trailing strip rows).
bool cs_from_nvfp4_modelopt(const uint8_t* codes, const uint8_t* scales_ue4m3_raw, float per_matrix_scale,
                            int64_t rows, int64_t cols, CodeOrder order, IntGroups& out_desc,
                            StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err);

// Converts engine-packed NVFP4 ([rows, (cols/64)*36] blocks: 4 raw UE4M3 + 32 split-nibble code bytes)
// losslessly into CodeStrips.
bool cs_from_nvfp4_engine(const uint8_t* blocks, float per_matrix_scale, int64_t rows, int64_t cols, CodeOrder order,
                          IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf,
                          std::string& err);

// Converts Muse Glimmer 1.5 INT4 asym g256:
//   W = scale_f16 * (q + offset_f16), where q in 0..15, nibble order interleaved (2j low, 2j+1 high).
bool cs_from_int4_asym_g256(const uint8_t* codes_packed, const uint16_t* scales_f16, const uint16_t* offsets_f16,
                            int64_t rows, int64_t cols, CodeOrder order, IntGroups& out_desc,
                            StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err);

// Converts a raw GGUF row-major tensor (by GGUF type id) losslessly into CodeStrips.
// Explicitly supports: Q4_0 (2), Q8_0 (8), TQ2_0 (35), MXFP4 (39), Q2_0 (42).
// Distinguishes Q2_0 (42, group 64, 18 B) from TQ2_0 (35, group 256, 66 B).
bool cs_from_ggml(uint32_t ggml_type, const uint8_t* src, int64_t rows, int64_t cols, CodeOrder order,
                  IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err);

// Scalar reference dequantizer: writes [rows * cols] FP32 weights from a CodeStrips buffer.
bool cs_dequant_ref(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, float* out_f32,
                    std::string& err);

// Scalar reference GEMV/GEMM: Y[m, r] = sum_c X[m, c] * W[r, c] for m in 0..M-1.
bool cs_gemm_ref(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, const float* x, int64_t m,
                 float* y, std::string& err);

// Packed-bit helpers for sub-byte scale/offset arrays (U4, U6, S6, Zero, SubMin).
void cs_write_packed_bits(uint8_t* dst, uint64_t index, uint32_t bits, uint32_t value);
uint32_t cs_read_packed_bits(const uint8_t* src, uint64_t index, uint32_t bits);

}  // namespace slender::kernels

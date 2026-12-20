// include/slender/kernels/int_groups.hpp - CUDA-free CodeStrips descriptor and layouts.
//
// Expresses quantized linear-layer weights via orthogonal settings rather than per-format kernel types.
// Intentionally kept separate from legacy `SForm` (`s_gemv.hpp`) and completely free of CUDA/Win32 headers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace slender::kernels {

inline constexpr int64_t kStripRows = 16;
inline constexpr int64_t kChunkCols = 32;
inline constexpr uint64_t kStripAlign = 64;
inline constexpr uint64_t kBundledRecordAlign = 4096;

enum class CodeOrder : uint8_t {
    RowMajor = 0,
    Col4Interleaved = 1,
};

enum class GroupScale : uint8_t {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
    U4 = 3,
    U6 = 4,
    S6 = 5,
    I8 = 6,
    E4m3 = 7,
    E8m0 = 8,
};

enum class LargeScaleKind : uint8_t {
    None = 0,
    Per256 = 1,
    PerMatrix = 2,
};

enum class OffsetKind : uint8_t {
    None = 0,
    Zero = 1,
    Bias = 2,
    SubMin = 3,
    PreScaleF16 = 4,   // W = S * (v + offset_f16) (Muse Glimmer 1.5 INT4 asym g256)
};

enum class CodeTableKind : uint8_t {
    None = 0,
    I8 = 1,
    F32 = 2,
};

struct LargeScale {
    LargeScaleKind kind = LargeScaleKind::None;
    GroupScale type = GroupScale::F16;
};

struct GroupOffset {
    OffsetKind kind = OffsetKind::None;
    uint8_t bits = 0;   // Used by Zero (0 = constant `add`) and SubMin
    int32_t add = 0;    // Added to stored zero in Zero mode
};

struct CodeTable {
    CodeTableKind kind = CodeTableKind::None;
    int8_t i8[16] = {};
    float f32[16] = {};
};

struct IntGroups {
    uint32_t bits = 4;                  // 2, 3, 4, 5, 6, or 8
    bool is_signed = false;
    CodeTable code_table;
    int64_t group = 32;                 // Multiple of 16, up to k
    GroupScale scale_type = GroupScale::F16;
    LargeScale large_scale;
    GroupOffset offset;
    float scale_mul = 1.0f;
    CodeOrder order = CodeOrder::Col4Interleaved;
    bool has_perm = false;
};

// 2x E2M1 exact integer codebook (pair with scale_mul = 0.5f and raw E8M0 / raw UE4M3 scales).
inline constexpr int8_t kFp4E2M1x2Table[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Exact ggml `kvalues_iq4nl` table.
inline constexpr int8_t kIq4NlTable[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1,    13,   25,  38,  53,  69,  89,  113,
};

// Exact E8M0 -> float bit pattern: 0x00 maps to 0x00400000u (2^-127), matching nc_weights.cpp / nc_kernels.cu.
inline float cs_e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : (static_cast<uint32_t>(b) << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Raw NVIDIA/IEEE E4M3FN (UE4M3) -> float WITHOUT folded 0.5f factor (no inf; 0x00/0x7F/0x80/0xFF -> 0.0f).
// Pair with kFp4E2M1x2Table and scale_mul = 0.5f for NVFP4. Do NOT reuse ink2nvfp4::ue4m3() which already has *0.5f.
inline float cs_ue4m3_raw_to_f32(uint8_t x) {
    if (x == 0x00u || x == 0x7Fu || x == 0x80u || x == 0xFFu) return 0.0f;
    const unsigned e = (x >> 3) & 0xFu;
    const unsigned m = x & 0x7u;
    const float raw = (e == 0)
        ? static_cast<float>(m) * 1.953125e-3f
        : (1.0f + static_cast<float>(m) / 8.0f) * std::ldexp(1.0f, static_cast<int>(e) - 7);
    return (x & 0x80u) ? -raw : raw;
}

inline float cs_f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h >> 15) & 1u) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (man == 0) {
            f = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            f = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (man << 13);
    } else {
        f = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float cs_bf16_to_f32(uint16_t h) {
    const uint32_t f = static_cast<uint32_t>(h) << 16;
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint64_t align_up_u64(uint64_t n, uint64_t align) {
    return (align == 0) ? n : ((n + align - 1) / align) * align;
}

inline int64_t strip_count(int64_t rows) { return (rows + kStripRows - 1) / kStripRows; }
inline int64_t chunk_count(int64_t cols) { return (cols + kChunkCols - 1) / kChunkCols; }

inline uint32_t low_plane_bits(uint32_t bits) {
    switch (bits) {
    case 2: return 2;
    case 3: return 2;
    case 4: return 4;
    case 5: return 4;
    case 6: return 4;
    case 8: return 8;
    default: return 0;
    }
}

inline uint32_t high_plane_bits(uint32_t bits) {
    switch (bits) {
    case 3: return 1;
    case 5: return 1;
    case 6: return 2;
    default: return 0;
    }
}

inline uint64_t low_plane_bytes_per_chunk(uint32_t bits) {
    const uint32_t lb = low_plane_bits(bits);
    return (lb == 0) ? 0 : (static_cast<uint64_t>(kStripRows * kChunkCols) * lb) / 8;
}

inline uint64_t high_plane_bytes_per_chunk(uint32_t bits) {
    const uint32_t hb = high_plane_bits(bits);
    return (hb == 0) ? 0 : (static_cast<uint64_t>(kStripRows * kChunkCols) * hb) / 8;
}

inline uint32_t scale_type_bits(GroupScale t) {
    switch (t) {
    case GroupScale::U4: return 4;
    case GroupScale::U6:
    case GroupScale::S6: return 6;
    case GroupScale::I8:
    case GroupScale::E4m3:
    case GroupScale::E8m0: return 8;
    case GroupScale::F16:
    case GroupScale::Bf16: return 16;
    case GroupScale::F32: return 32;
    default: return 0;
    }
}

inline uint64_t packed_bits_bytes(uint64_t elem_count, uint32_t elem_bits) {
    return (elem_count * elem_bits + 7) / 8;
}

inline bool validate_int_groups(const IntGroups& d, int64_t rows, int64_t cols, std::string& err) {
    if (rows <= 0 || cols <= 0) {
        err = "IntGroups: rows and cols must be positive";
        return false;
    }
    if (low_plane_bits(d.bits) == 0) {
        err = "IntGroups: unsupported bit width (must be 2, 3, 4, 5, 6, or 8)";
        return false;
    }
    if (d.code_table.kind != CodeTableKind::None && d.bits != 4) {
        err = "IntGroups: code_table requires 4-bit codes";
        return false;
    }
    if (d.group <= 0 || (d.group % 16) != 0 || d.group > cols || (cols % d.group) != 0) {
        err = "IntGroups: group must be a positive multiple of 16 dividing cols";
        return false;
    }
    if (d.large_scale.kind == LargeScaleKind::Per256 && (cols % 256) != 0) {
        err = "IntGroups: Per256 large_scale requires cols to be a multiple of 256";
        return false;
    }
    if (d.offset.kind == OffsetKind::Zero && d.offset.bits > 8) {
        err = "IntGroups: Zero offset bits must be <= 8";
        return false;
    }
    if (d.offset.kind == OffsetKind::SubMin && (d.offset.bits == 0 || d.offset.bits > 8)) {
        err = "IntGroups: SubMin offset bits must be in 1..8";
        return false;
    }
    if (d.offset.kind == OffsetKind::SubMin && d.large_scale.kind != LargeScaleKind::Per256) {
        err = "IntGroups: SubMin offset requires Per256 large_scale";
        return false;
    }
    if (!std::isfinite(d.scale_mul)) {
        err = "IntGroups: scale_mul must be finite";
        return false;
    }
    return true;
}

// 64-byte aligned CodeStrips buffer layout for one matrix [rows, cols].
struct StripLayout {
    int64_t rows = 0;
    int64_t cols = 0;
    int64_t strips = 0;
    int64_t chunks = 0;
    int64_t groups = 0;
    int64_t super_blocks = 0;

    uint64_t low_codes_off = 0;
    uint64_t low_codes_bytes = 0;
    uint64_t high_codes_off = 0;
    uint64_t high_codes_bytes = 0;
    uint64_t scales_off = 0;
    uint64_t scales_bytes = 0;
    uint64_t offsets_off = 0;
    uint64_t offsets_bytes = 0;
    uint64_t large_scales_off = 0;
    uint64_t large_scales_bytes = 0;
    uint64_t large_mins_off = 0;
    uint64_t large_mins_bytes = 0;
    uint64_t perm_off = 0;
    uint64_t perm_bytes = 0;
    uint64_t total_bytes = 0;
};

inline bool compute_strip_layout(const IntGroups& d, int64_t rows, int64_t cols, StripLayout& out, std::string& err) {
    if (!validate_int_groups(d, rows, cols, err)) return false;
    StripLayout l;
    l.rows = rows;
    l.cols = cols;
    l.strips = strip_count(rows);
    l.chunks = chunk_count(cols);
    l.groups = cols / d.group;
    l.super_blocks = (d.large_scale.kind == LargeScaleKind::Per256) ? (cols / 256) : 0;

    uint64_t cursor = 0;
    l.low_codes_off = cursor;
    l.low_codes_bytes = static_cast<uint64_t>(l.strips * l.chunks) * low_plane_bytes_per_chunk(d.bits);
    cursor = align_up_u64(cursor + l.low_codes_bytes, kStripAlign);

    l.high_codes_bytes = static_cast<uint64_t>(l.strips * l.chunks) * high_plane_bytes_per_chunk(d.bits);
    if (l.high_codes_bytes > 0) {
        l.high_codes_off = cursor;
        cursor = align_up_u64(cursor + l.high_codes_bytes, kStripAlign);
    }

    const uint64_t meta_elems = static_cast<uint64_t>(l.strips * l.groups * kStripRows);
    l.scales_off = cursor;
    l.scales_bytes = packed_bits_bytes(meta_elems, scale_type_bits(d.scale_type));
    cursor = align_up_u64(cursor + l.scales_bytes, kStripAlign);

    switch (d.offset.kind) {
    case OffsetKind::None:
        l.offsets_bytes = 0;
        break;
    case OffsetKind::Zero:
        l.offsets_bytes = (d.offset.bits == 0) ? 0 : packed_bits_bytes(meta_elems, d.offset.bits);
        break;
    case OffsetKind::Bias:
        l.offsets_bytes = packed_bits_bytes(meta_elems, scale_type_bits(d.scale_type));
        break;
    case OffsetKind::SubMin:
        l.offsets_bytes = packed_bits_bytes(meta_elems, d.offset.bits);
        break;
    case OffsetKind::PreScaleF16:
        l.offsets_bytes = meta_elems * sizeof(uint16_t);
        break;
    }
    if (l.offsets_bytes > 0) {
        l.offsets_off = cursor;
        cursor = align_up_u64(cursor + l.offsets_bytes, kStripAlign);
    }

    if (d.large_scale.kind == LargeScaleKind::Per256) {
        const uint64_t sb_elems = static_cast<uint64_t>(l.strips * l.super_blocks * kStripRows);
        l.large_scales_off = cursor;
        l.large_scales_bytes = packed_bits_bytes(sb_elems, scale_type_bits(d.large_scale.type));
        cursor = align_up_u64(cursor + l.large_scales_bytes, kStripAlign);
        if (d.offset.kind == OffsetKind::SubMin) {
            l.large_mins_off = cursor;
            l.large_mins_bytes = packed_bits_bytes(sb_elems, scale_type_bits(d.large_scale.type));
            cursor = align_up_u64(cursor + l.large_mins_bytes, kStripAlign);
        }
    } else if (d.large_scale.kind == LargeScaleKind::PerMatrix) {
        l.large_scales_off = cursor;
        l.large_scales_bytes = packed_bits_bytes(1, scale_type_bits(d.large_scale.type));
        cursor = align_up_u64(cursor + l.large_scales_bytes, kStripAlign);
    }

    if (d.has_perm) {
        l.perm_off = cursor;
        l.perm_bytes = static_cast<uint64_t>(cols) * sizeof(uint32_t);
        cursor = align_up_u64(cursor + l.perm_bytes, kStripAlign);
    }

    l.total_bytes = cursor;
    out = l;
    return true;
}

// Separate 4096-byte aligned bundled record wrapper (matches NemoChonk nc_expert_bank.hpp: 3,342,336 B).
struct BundledRecordLayout {
    uint64_t w1_codes_off = 0;
    uint64_t w1_codes_bytes = 0;
    uint64_t w1_scales_off = 0;
    uint64_t w1_scales_bytes = 0;
    uint64_t w2_codes_off = 0;
    uint64_t w2_codes_bytes = 0;
    uint64_t w2_scales_off = 0;
    uint64_t w2_scales_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t align_bytes = kBundledRecordAlign;
};

inline BundledRecordLayout make_nemochonk_bundled_record_layout() {
    BundledRecordLayout r;
    r.w1_codes_off = 0;
    r.w1_codes_bytes = 4096ull * 384ull;    // 1,572,864
    r.w1_scales_off = r.w1_codes_off + r.w1_codes_bytes;
    r.w1_scales_bytes = 4096ull * 24ull;    // 98,304
    r.w2_codes_off = r.w1_scales_off + r.w1_scales_bytes;
    r.w2_codes_bytes = 768ull * 2048ull;    // 1,572,864
    r.w2_scales_off = r.w2_codes_off + r.w2_codes_bytes;
    r.w2_scales_bytes = 768ull * 128ull;    // 98,304
    r.total_bytes = r.w2_scales_off + r.w2_scales_bytes;   // 3,342,336 = 816 * 4096
    r.align_bytes = kBundledRecordAlign;
    return r;
}

// Descriptor preset builders.
inline IntGroups make_mxfp4_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 4;
    d.is_signed = false;
    d.code_table.kind = CodeTableKind::I8;
    std::memcpy(d.code_table.i8, kFp4E2M1x2Table, sizeof(kFp4E2M1x2Table));
    d.group = 32;
    d.scale_type = GroupScale::E8m0;
    d.large_scale = {LargeScaleKind::None, GroupScale::F16};
    d.offset = {OffsetKind::None, 0, 0};
    d.scale_mul = 0.5f;
    d.order = order;
    return d;
}

inline IntGroups make_nvfp4_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 4;
    d.is_signed = false;
    d.code_table.kind = CodeTableKind::I8;
    std::memcpy(d.code_table.i8, kFp4E2M1x2Table, sizeof(kFp4E2M1x2Table));
    d.group = 16;
    d.scale_type = GroupScale::E4m3;   // Raw UE4M3 (no folded 0.5f)
    d.large_scale = {LargeScaleKind::PerMatrix, GroupScale::F32};
    d.offset = {OffsetKind::None, 0, 0};
    d.scale_mul = 0.5f;
    d.order = order;
    return d;
}

inline IntGroups make_int4_asym_g256_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 4;
    d.is_signed = false;
    d.code_table.kind = CodeTableKind::None;
    d.group = 256;
    d.scale_type = GroupScale::F16;
    d.large_scale = {LargeScaleKind::None, GroupScale::F16};
    d.offset = {OffsetKind::PreScaleF16, 0, 0};
    d.scale_mul = 1.0f;
    d.order = order;
    return d;
}

// PrismML Q2_0 (GGUF ID 42, 64 elems / 18 B). Distinct from TQ2_0 (ID 35, 256 elems / 66 B).
inline IntGroups make_q2_0_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 2;
    d.is_signed = false;
    d.group = 64;
    d.scale_type = GroupScale::F16;
    d.offset = {OffsetKind::Zero, 0, 1};
    d.order = order;
    return d;
}

// Standard TQ2_0 (GGUF ID 35, 256 elems / 66 B).
inline IntGroups make_tq2_0_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 2;
    d.is_signed = false;
    d.group = 256;
    d.scale_type = GroupScale::F16;
    d.offset = {OffsetKind::Zero, 0, 1};
    d.order = order;
    return d;
}

inline IntGroups make_q4_0_desc(CodeOrder order = CodeOrder::Col4Interleaved) {
    IntGroups d;
    d.bits = 4;
    d.is_signed = false;
    d.group = 32;
    d.scale_type = GroupScale::F16;
    d.offset = {OffsetKind::Zero, 0, 8};
    d.order = order;
    return d;
}

}  // namespace slender::kernels

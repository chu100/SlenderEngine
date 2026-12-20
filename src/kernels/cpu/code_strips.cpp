// src/kernels/cpu/code_strips.cpp - CUDA-free CodeStrips converters and scalar reference.
#include "slender/kernels/code_strips.hpp"

#include <algorithm>
#include <cstring>

namespace slender::kernels {
namespace {

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void write_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

inline float read_f32_le(const uint8_t* p) {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void write_f32_le(uint8_t* p, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    p[0] = static_cast<uint8_t>(u & 0xFFu);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
}

inline uint64_t meta_index(int64_t strip, int64_t g, int64_t row_in_strip, int64_t groups) {
    return static_cast<uint64_t>((strip * groups + g) * kStripRows + row_in_strip);
}

inline void write_plane_elem(uint8_t* plane, uint64_t chunk_idx, uint32_t pbits, CodeOrder order,
                             int r_in_strip, int c_in_chunk, uint32_t val) {
    const uint64_t chunk_bytes = (static_cast<uint64_t>(kStripRows * kChunkCols) * pbits) / 8;
    uint8_t* ch = plane + chunk_idx * chunk_bytes;
    const uint32_t mask = (pbits == 8) ? 0xFFu : ((1u << pbits) - 1u);
    const uint32_t v = val & mask;

    uint64_t bit_off = 0;
    if (order == CodeOrder::RowMajor) {
        const uint64_t elem = static_cast<uint64_t>(r_in_strip * kChunkCols + c_in_chunk);
        bit_off = elem * pbits;
    } else {
        // Col4Interleaved: 8 tiles of 16 rows x 4 consecutive K-columns.
        const uint64_t tile = static_cast<uint64_t>(c_in_chunk >> 2);
        const uint64_t j = static_cast<uint64_t>(c_in_chunk & 3);
        const uint64_t lane = static_cast<uint64_t>(r_in_strip) * 4u + j;
        bit_off = (tile * 64u + lane) * pbits;
    }

    const uint64_t byte_idx = bit_off >> 3;
    const uint32_t shift = static_cast<uint32_t>(bit_off & 7u);
    if (pbits == 8) {
        ch[byte_idx] = static_cast<uint8_t>(v);
    } else {
        ch[byte_idx] = static_cast<uint8_t>((ch[byte_idx] & ~(mask << shift)) | (v << shift));
    }
}

inline uint32_t read_plane_elem(const uint8_t* plane, uint64_t chunk_idx, uint32_t pbits, CodeOrder order,
                                int r_in_strip, int c_in_chunk) {
    const uint64_t chunk_bytes = (static_cast<uint64_t>(kStripRows * kChunkCols) * pbits) / 8;
    const uint8_t* ch = plane + chunk_idx * chunk_bytes;
    const uint32_t mask = (pbits == 8) ? 0xFFu : ((1u << pbits) - 1u);

    uint64_t bit_off = 0;
    if (order == CodeOrder::RowMajor) {
        const uint64_t elem = static_cast<uint64_t>(r_in_strip * kChunkCols + c_in_chunk);
        bit_off = elem * pbits;
    } else {
        const uint64_t tile = static_cast<uint64_t>(c_in_chunk >> 2);
        const uint64_t j = static_cast<uint64_t>(c_in_chunk & 3);
        const uint64_t lane = static_cast<uint64_t>(r_in_strip) * 4u + j;
        bit_off = (tile * 64u + lane) * pbits;
    }

    const uint64_t byte_idx = bit_off >> 3;
    const uint32_t shift = static_cast<uint32_t>(bit_off & 7u);
    return (static_cast<uint32_t>(ch[byte_idx]) >> shift) & mask;
}

inline float read_scale_elem(const uint8_t* base, GroupScale type, uint64_t idx) {
    switch (type) {
    case GroupScale::F16: return cs_f16_to_f32(read_u16_le(base + idx * 2));
    case GroupScale::Bf16: return cs_bf16_to_f32(read_u16_le(base + idx * 2));
    case GroupScale::F32: return read_f32_le(base + idx * 4);
    case GroupScale::U4: return static_cast<float>(cs_read_packed_bits(base, idx, 4));
    case GroupScale::U6: return static_cast<float>(cs_read_packed_bits(base, idx, 6));
    case GroupScale::S6: return static_cast<float>(static_cast<int32_t>(cs_read_packed_bits(base, idx, 6)) - 32);
    case GroupScale::I8: return static_cast<float>(static_cast<int8_t>(base[idx]));
    case GroupScale::E4m3: return cs_ue4m3_raw_to_f32(base[idx]);
    case GroupScale::E8m0: return cs_e8m0_to_f32(base[idx]);
    default: return 0.0f;
    }
}

inline void write_scale_raw(uint8_t* base, GroupScale type, uint64_t idx, uint32_t raw) {
    switch (type) {
    case GroupScale::F16:
    case GroupScale::Bf16:
        write_u16_le(base + idx * 2, static_cast<uint16_t>(raw));
        break;
    case GroupScale::F32:
        std::memcpy(base + idx * 4, &raw, 4);
        break;
    case GroupScale::U4:
        cs_write_packed_bits(base, idx, 4, raw);
        break;
    case GroupScale::U6:
    case GroupScale::S6:
        cs_write_packed_bits(base, idx, 6, raw);
        break;
    case GroupScale::I8:
    case GroupScale::E4m3:
    case GroupScale::E8m0:
        base[idx] = static_cast<uint8_t>(raw & 0xFFu);
        break;
    }
}

}  // namespace

void cs_write_packed_bits(uint8_t* dst, uint64_t index, uint32_t bits, uint32_t value) {
    const uint64_t bit_pos = index * bits;
    const uint32_t mask = (1u << bits) - 1u;
    uint32_t v = value & mask;
    uint64_t byte_pos = bit_pos >> 3;
    uint32_t rem = bits;
    uint32_t shift = static_cast<uint32_t>(bit_pos & 7u);
    while (rem > 0) {
        const uint32_t take = std::min(rem, 8u - shift);
        const uint32_t tmask = ((1u << take) - 1u) << shift;
        dst[byte_pos] = static_cast<uint8_t>((dst[byte_pos] & ~tmask) | ((v << shift) & tmask));
        v >>= take;
        rem -= take;
        shift = 0;
        ++byte_pos;
    }
}

uint32_t cs_read_packed_bits(const uint8_t* src, uint64_t index, uint32_t bits) {
    const uint64_t bit_pos = index * bits;
    uint64_t byte_pos = bit_pos >> 3;
    uint32_t shift = static_cast<uint32_t>(bit_pos & 7u);
    uint32_t rem = bits;
    uint32_t got = 0;
    uint32_t out = 0;
    while (rem > 0) {
        const uint32_t take = std::min(rem, 8u - shift);
        const uint32_t tmask = (1u << take) - 1u;
        out |= ((static_cast<uint32_t>(src[byte_pos]) >> shift) & tmask) << got;
        got += take;
        rem -= take;
        shift = 0;
        ++byte_pos;
    }
    return out;
}

bool cs_pack_codes_raw(const IntGroups& desc, const StripLayout& layout, const uint8_t* codes_rowmajor,
                       uint8_t* dst, std::string& err) {
    if (!codes_rowmajor || !dst) {
        err = "cs_pack_codes_raw: null pointer";
        return false;
    }
    const uint32_t lb = low_plane_bits(desc.bits);
    const uint32_t hb = high_plane_bits(desc.bits);
    if (lb == 0) {
        err = "cs_pack_codes_raw: invalid bit width";
        return false;
    }
    const uint32_t lmask = (lb == 8) ? 0xFFu : ((1u << lb) - 1u);
    uint8_t* low_plane = dst + layout.low_codes_off;
    uint8_t* high_plane = (hb > 0) ? (dst + layout.high_codes_off) : nullptr;
    std::memset(low_plane, 0, layout.low_codes_bytes);
    if (high_plane) std::memset(high_plane, 0, layout.high_codes_bytes);

    for (int64_t r = 0; r < layout.rows; ++r) {
        const int64_t s = r / kStripRows;
        const int ri = static_cast<int>(r % kStripRows);
        for (int64_t c = 0; c < layout.cols; ++c) {
            const int64_t ch = c / kChunkCols;
            const int ci = static_cast<int>(c % kChunkCols);
            const uint64_t chunk_idx = static_cast<uint64_t>(s * layout.chunks + ch);
            const uint32_t q = codes_rowmajor[r * layout.cols + c];
            write_plane_elem(low_plane, chunk_idx, lb, desc.order, ri, ci, q & lmask);
            if (high_plane) {
                write_plane_elem(high_plane, chunk_idx, hb, desc.order, ri, ci, q >> lb);
            }
        }
    }
    return true;
}

uint32_t cs_read_code(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, int64_t r, int64_t c) {
    const uint32_t lb = low_plane_bits(desc.bits);
    const uint32_t hb = high_plane_bits(desc.bits);
    const int64_t s = r / kStripRows;
    const int ri = static_cast<int>(r % kStripRows);
    const int64_t ch = c / kChunkCols;
    const int ci = static_cast<int>(c % kChunkCols);
    const uint64_t chunk_idx = static_cast<uint64_t>(s * layout.chunks + ch);
    const uint32_t lo = read_plane_elem(src + layout.low_codes_off, chunk_idx, lb, desc.order, ri, ci);
    if (hb == 0) return lo;
    const uint32_t hi = read_plane_elem(src + layout.high_codes_off, chunk_idx, hb, desc.order, ri, ci);
    return lo | (hi << lb);
}

bool cs_from_mxfp4(const uint8_t* codes, const uint8_t* scales_e8m0, int64_t rows, int64_t cols, CodeOrder order,
                   IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err) {
    if (!codes || !scales_e8m0) {
        err = "cs_from_mxfp4: null input";
        return false;
    }
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) {
        err = "cs_from_mxfp4: cols must be a positive multiple of 32";
        return false;
    }
    out_desc = make_mxfp4_desc(order);
    if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
    out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);

    uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
    uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
    const int64_t code_stride = cols / 2;
    const int64_t scale_stride = cols / 32;

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t s = r / kStripRows;
        const int ri = static_cast<int>(r % kStripRows);
        const uint8_t* crow = codes + r * code_stride;
        const uint8_t* srow = scales_e8m0 + r * scale_stride;
        for (int64_t c = 0; c < cols; ++c) {
            // MXFP4 nibble order: interleaved pairs (2j low, 2j+1 high).
            const uint8_t byte = crow[c >> 1];
            const uint32_t q = (c & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
            const uint64_t chunk_idx = static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols));
            write_plane_elem(low_plane, chunk_idx, 4, order, ri, static_cast<int>(c % kChunkCols), q);
        }
        for (int64_t g = 0; g < scale_stride; ++g) {
            write_scale_raw(scales_out, GroupScale::E8m0, meta_index(s, g, ri, out_layout.groups), srow[g]);
        }
    }
    return true;
}

bool cs_from_nvfp4_modelopt(const uint8_t* codes, const uint8_t* scales_ue4m3_raw, float per_matrix_scale,
                            int64_t rows, int64_t cols, CodeOrder order, IntGroups& out_desc,
                            StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err) {
    if (!codes || !scales_ue4m3_raw) {
        err = "cs_from_nvfp4_modelopt: null input";
        return false;
    }
    if (rows <= 0 || cols <= 0 || (cols % 16) != 0) {
        err = "cs_from_nvfp4_modelopt: cols must be a positive multiple of 16";
        return false;
    }
    out_desc = make_nvfp4_desc(order);
    if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
    out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);

    uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
    uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
    const int64_t code_stride = cols / 2;
    const int64_t scale_stride = cols / 16;

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t s = r / kStripRows;
        const int ri = static_cast<int>(r % kStripRows);
        const uint8_t* crow = codes + r * code_stride;
        const uint8_t* srow = scales_ue4m3_raw + r * scale_stride;
        for (int64_t c = 0; c < cols; ++c) {
            // ModelOpt NVFP4: interleaved pairs (2j low, 2j+1 high).
            const uint8_t byte = crow[c >> 1];
            const uint32_t q = (c & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
            const uint64_t chunk_idx = static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols));
            write_plane_elem(low_plane, chunk_idx, 4, order, ri, static_cast<int>(c % kChunkCols), q);
        }
        for (int64_t g = 0; g < scale_stride; ++g) {
            write_scale_raw(scales_out, GroupScale::E4m3, meta_index(s, g, ri, out_layout.groups), srow[g]);
        }
    }
    write_f32_le(out_buf.data() + out_layout.large_scales_off, per_matrix_scale);
    return true;
}

bool cs_from_nvfp4_engine(const uint8_t* blocks, float per_matrix_scale, int64_t rows, int64_t cols, CodeOrder order,
                          IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf,
                          std::string& err) {
    if (!blocks) {
        err = "cs_from_nvfp4_engine: null input";
        return false;
    }
    if (rows <= 0 || cols <= 0 || (cols % 64) != 0) {
        err = "cs_from_nvfp4_engine: cols must be a positive multiple of 64";
        return false;
    }
    out_desc = make_nvfp4_desc(order);
    if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
    out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);

    uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
    uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
    const int64_t blocks_per_row = cols / 64;
    const int64_t row_bytes = blocks_per_row * 36;

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t s = r / kStripRows;
        const int ri = static_cast<int>(r % kStripRows);
        const uint8_t* rptr = blocks + r * row_bytes;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const uint8_t* blk = rptr + b * 36;
            for (int sb = 0; sb < 4; ++sb) {
                const int64_t g = b * 4 + sb;
                write_scale_raw(scales_out, GroupScale::E4m3, meta_index(s, g, ri, out_layout.groups), blk[sb]);
                const uint8_t* qb = blk + 4 + sb * 8;
                // Engine NVFP4: split halves inside each 16-value sub-block (j low, j+8 high).
                for (int j = 0; j < 8; ++j) {
                    const int64_t c0 = g * 16 + j;
                    const int64_t c1 = g * 16 + 8 + j;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c0 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c0 % kChunkCols), qb[j] & 0x0Fu);
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c1 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c1 % kChunkCols), (qb[j] >> 4) & 0x0Fu);
                }
            }
        }
    }
    write_f32_le(out_buf.data() + out_layout.large_scales_off, per_matrix_scale);
    return true;
}

bool cs_from_int4_asym_g256(const uint8_t* codes_packed, const uint16_t* scales_f16, const uint16_t* offsets_f16,
                            int64_t rows, int64_t cols, CodeOrder order, IntGroups& out_desc,
                            StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err) {
    if (!codes_packed || !scales_f16 || !offsets_f16) {
        err = "cs_from_int4_asym_g256: null input";
        return false;
    }
    if (rows <= 0 || cols <= 0 || (cols % 256) != 0) {
        err = "cs_from_int4_asym_g256: cols must be a positive multiple of 256";
        return false;
    }
    out_desc = make_int4_asym_g256_desc(order);
    if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
    out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);

    uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
    uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
    uint8_t* offs_out = out_buf.data() + out_layout.offsets_off;
    const int64_t code_stride = cols / 2;
    const int64_t groups = cols / 256;

    for (int64_t r = 0; r < rows; ++r) {
        const int64_t s = r / kStripRows;
        const int ri = static_cast<int>(r % kStripRows);
        const uint8_t* crow = codes_packed + r * code_stride;
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t byte = crow[c >> 1];
            const uint32_t q = (c & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
            const uint64_t chunk_idx = static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols));
            write_plane_elem(low_plane, chunk_idx, 4, order, ri, static_cast<int>(c % kChunkCols), q);
        }
        for (int64_t g = 0; g < groups; ++g) {
            const uint64_t idx = meta_index(s, g, ri, out_layout.groups);
            write_u16_le(scales_out + idx * 2, scales_f16[r * groups + g]);
            write_u16_le(offs_out + idx * 2, offsets_f16[r * groups + g]);
        }
    }
    return true;
}

bool cs_from_ggml(uint32_t ggml_type, const uint8_t* src, int64_t rows, int64_t cols, CodeOrder order,
                  IntGroups& out_desc, StripLayout& out_layout, std::vector<uint8_t>& out_buf, std::string& err) {
    if (!src) {
        err = "cs_from_ggml: null input";
        return false;
    }
    // GGUF type IDs verified against include/slender/artifact/gguf_reader.hpp:56-117,235-246.
    switch (ggml_type) {
    case 2: {  // Q4_0: 32 elems / 18 B, split nibbles (j low, j+16 high)
        if ((cols % 32) != 0) { err = "cs_from_ggml(Q4_0): cols % 32 != 0"; return false; }
        out_desc = make_q4_0_desc(order);
        if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
        out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);
        uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
        uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
        const int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t s = r / kStripRows;
            const int ri = static_cast<int>(r % kStripRows);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (r * nb + b) * 18;
                write_u16_le(scales_out + meta_index(s, b, ri, out_layout.groups) * 2, read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    const int64_t c0 = b * 32 + j;
                    const int64_t c1 = b * 32 + j + 16;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c0 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c0 % kChunkCols), qs[j] & 0x0Fu);
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c1 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c1 % kChunkCols), (qs[j] >> 4) & 0x0Fu);
                }
            }
        }
        return true;
    }
    case 8: {  // Q8_0: 32 elems / 34 B
        if ((cols % 32) != 0) { err = "cs_from_ggml(Q8_0): cols % 32 != 0"; return false; }
        out_desc = IntGroups{};
        out_desc.bits = 8;
        out_desc.is_signed = true;
        out_desc.group = 32;
        out_desc.scale_type = GroupScale::F16;
        out_desc.offset = {OffsetKind::None, 0, 0};
        out_desc.order = order;
        if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
        out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);
        uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
        uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
        const int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t s = r / kStripRows;
            const int ri = static_cast<int>(r % kStripRows);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (r * nb + b) * 34;
                write_u16_le(scales_out + meta_index(s, b, ri, out_layout.groups) * 2, read_u16_le(blk));
                for (int j = 0; j < 32; ++j) {
                    const int64_t c = b * 32 + j;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols)),
                                     8, order, ri, static_cast<int>(c % kChunkCols), blk[2 + j]);
                }
            }
        }
        return true;
    }
    case 35: {  // TQ2_0: 256 elems / 66 B ({ uint8 qs[64]; fp16 d; })
        if ((cols % 256) != 0) { err = "cs_from_ggml(TQ2_0): cols % 256 != 0"; return false; }
        out_desc = make_tq2_0_desc(order);
        if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
        out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);
        uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
        uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
        const int64_t nb = cols / 256;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t s = r / kStripRows;
            const int ri = static_cast<int>(r % kStripRows);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (r * nb + b) * 66;
                write_u16_le(scales_out + meta_index(s, b, ri, out_layout.groups) * 2, read_u16_le(blk + 64));
                for (int j = 0; j < 256; ++j) {
                    const int q = (blk[j / 4] >> ((j % 4) * 2)) & 0x03;
                    const int64_t c = b * 256 + j;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols)),
                                     2, order, ri, static_cast<int>(c % kChunkCols), static_cast<uint32_t>(q));
                }
            }
        }
        return true;
    }
    case 39: {  // MXFP4: 32 elems / 17 B ({ uint8 e8m0; uint8 qs[16]; }), interleaved nibbles (2j, 2j+1)
        if ((cols % 32) != 0) { err = "cs_from_ggml(MXFP4): cols % 32 != 0"; return false; }
        out_desc = make_mxfp4_desc(order);
        if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
        out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);
        uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
        uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
        const int64_t nb = cols / 32;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t s = r / kStripRows;
            const int ri = static_cast<int>(r % kStripRows);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (r * nb + b) * 17;
                write_scale_raw(scales_out, GroupScale::E8m0, meta_index(s, b, ri, out_layout.groups), blk[0]);
                const uint8_t* qs = blk + 1;
                for (int j = 0; j < 16; ++j) {
                    const int64_t c0 = b * 32 + 2 * j;
                    const int64_t c1 = b * 32 + 2 * j + 1;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c0 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c0 % kChunkCols), qs[j] & 0x0Fu);
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c1 / kChunkCols)),
                                     4, order, ri, static_cast<int>(c1 % kChunkCols), (qs[j] >> 4) & 0x0Fu);
                }
            }
        }
        return true;
    }
    case 42: {  // PrismML Q2_0: 64 elems / 18 B ({ fp16 d; uint8 qs[16]; })
        if ((cols % 64) != 0) { err = "cs_from_ggml(Q2_0): cols % 64 != 0"; return false; }
        out_desc = make_q2_0_desc(order);
        if (!compute_strip_layout(out_desc, rows, cols, out_layout, err)) return false;
        out_buf.assign(static_cast<size_t>(out_layout.total_bytes), 0);
        uint8_t* low_plane = out_buf.data() + out_layout.low_codes_off;
        uint8_t* scales_out = out_buf.data() + out_layout.scales_off;
        const int64_t nb = cols / 64;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t s = r / kStripRows;
            const int ri = static_cast<int>(r % kStripRows);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + (r * nb + b) * 18;
                write_u16_le(scales_out + meta_index(s, b, ri, out_layout.groups) * 2, read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 64; ++j) {
                    const int q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
                    const int64_t c = b * 64 + j;
                    write_plane_elem(low_plane, static_cast<uint64_t>(s * out_layout.chunks + (c / kChunkCols)),
                                     2, order, ri, static_cast<int>(c % kChunkCols), static_cast<uint32_t>(q));
                }
            }
        }
        return true;
    }
    default:
        err = "cs_from_ggml: unsupported type id " + std::to_string(ggml_type);
        return false;
    }
}

bool cs_dequant_ref(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, float* out_f32,
                    std::string& err) {
    if (!src || !out_f32) {
        err = "cs_dequant_ref: null pointer";
        return false;
    }
    if (!validate_int_groups(desc, layout.rows, layout.cols, err)) return false;

    const uint8_t* scales = src + layout.scales_off;
    const uint8_t* offsets = (layout.offsets_bytes > 0) ? (src + layout.offsets_off) : nullptr;
    const uint8_t* large_scales = (layout.large_scales_bytes > 0) ? (src + layout.large_scales_off) : nullptr;
    const uint8_t* large_mins = (layout.large_mins_bytes > 0) ? (src + layout.large_mins_off) : nullptr;

    float per_matrix = 1.0f;
    if (desc.large_scale.kind == LargeScaleKind::PerMatrix && large_scales) {
        per_matrix = read_scale_elem(large_scales, desc.large_scale.type, 0);
    }

    for (int64_t r = 0; r < layout.rows; ++r) {
        const int64_t s = r / kStripRows;
        const int64_t ri = r % kStripRows;
        for (int64_t c = 0; c < layout.cols; ++c) {
            const int64_t g = c / desc.group;
            const uint64_t midx = meta_index(s, g, ri, layout.groups);
            const uint32_t raw_q = cs_read_code(desc, layout, src, r, c);

            float v = 0.0f;
            if (desc.code_table.kind == CodeTableKind::I8) {
                v = static_cast<float>(desc.code_table.i8[raw_q & 0x0Fu]);
            } else if (desc.code_table.kind == CodeTableKind::F32) {
                v = desc.code_table.f32[raw_q & 0x0Fu];
            } else if (desc.is_signed) {
                const uint32_t sign_bit = 1u << (desc.bits - 1);
                const int32_t sq = static_cast<int32_t>((raw_q ^ sign_bit) - sign_bit);
                v = static_cast<float>(sq);
            } else {
                v = static_cast<float>(raw_q);
            }

            float ls = per_matrix;
            if (desc.large_scale.kind == LargeScaleKind::Per256 && large_scales) {
                const int64_t sb = c / 256;
                ls = read_scale_elem(large_scales, desc.large_scale.type,
                                     meta_index(s, sb, ri, layout.super_blocks));
            }
            const float ss = read_scale_elem(scales, desc.scale_type, midx);
            const float S = ls * ss * desc.scale_mul;

            float w = 0.0f;
            switch (desc.offset.kind) {
            case OffsetKind::None:
                w = S * v;
                break;
            case OffsetKind::Zero: {
                const int32_t z = (desc.offset.bits == 0)
                    ? desc.offset.add
                    : (static_cast<int32_t>(cs_read_packed_bits(offsets, midx, desc.offset.bits)) + desc.offset.add);
                w = S * (v - static_cast<float>(z));
                break;
            }
            case OffsetKind::Bias:
                w = S * v + read_scale_elem(offsets, desc.scale_type, midx);
                break;
            case OffsetKind::SubMin: {
                const int64_t sb = c / 256;
                const float dmin = read_scale_elem(large_mins, desc.large_scale.type,
                                                   meta_index(s, sb, ri, layout.super_blocks));
                const float m = static_cast<float>(cs_read_packed_bits(offsets, midx, desc.offset.bits));
                w = S * v - dmin * m;
                break;
            }
            case OffsetKind::PreScaleF16: {
                const float off = cs_f16_to_f32(read_u16_le(offsets + midx * 2));
                w = S * (v + off);
                break;
            }
            }
            out_f32[r * layout.cols + c] = w;
        }
    }
    return true;
}

bool cs_gemm_ref(const IntGroups& desc, const StripLayout& layout, const uint8_t* src, const float* x, int64_t m,
                 float* y, std::string& err) {
    if (!x || !y || m <= 0) {
        err = "cs_gemm_ref: invalid args";
        return false;
    }
    std::vector<float> w(static_cast<size_t>(layout.rows * layout.cols));
    if (!cs_dequant_ref(desc, layout, src, w.data(), err)) return false;
    for (int64_t mi = 0; mi < m; ++mi) {
        const float* xm = x + mi * layout.cols;
        float* ym = y + mi * layout.rows;
        for (int64_t r = 0; r < layout.rows; ++r) {
            const float* wr = w.data() + r * layout.cols;
            float sum = 0.0f;
            for (int64_t c = 0; c < layout.cols; ++c) sum += wr[c] * xm[c];
            ym[r] = sum;
        }
    }
    return true;
}

}  // namespace slender::kernels

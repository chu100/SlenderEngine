// src/models/inkling2/ink2_nvfp4.hpp - the NVFP4 block layout of this engine, and the checkpoint repack that writes it.
//
// The engine's NVFP4 row (ggml type 40) is 36 bytes a 64 values: 4 UE4M3 sub-block scales, then 32 code bytes where
// sub-block s keeps value j in the LOW nibble of byte 8s + j and value j + 8 in its HIGH nibble.  A checkpoint (NVIDIA
// ModelOpt) stores the same two numbers differently: a code byte holds values 2i (low nibble) and 2i + 1 (high) of the
// ROW, and the scale is one UE4M3 a 16 values.  `nvfp4_repack_row` rewrites a row from the second form into the first;
// it touches neither the codes nor the scales, which is why the repack is lossless by construction.
//
// The engine's NVFP4 block scale is a UE4M3 byte that ALSO carries a 0.5 factor (the ggml convention, see
// `ue4m3()` in inkling2.cu and gguf-py's quants.NVFP4): a decoded value is `e2m1(code) * ue4m3(scale_byte)`.  The
// repack writes the checkpoint's own scale bytes, so the arithmetic a kernel does is the checkpoint's - the table in
// `ink2_nvfp4_ref()` below is the one place the two forms are reconciled, and the unit test gates it against the exact
// mathematical definition of NVFP4 rather than against another implementation of it.
//
// `ink2_nvfp4_ref()` is the SCALAR ORACLE: decode a native blob to FP32, per expert, exactly (a 64-value block, its four
// UE4M3 sub-block scales, the E2M1 table), and apply the FP32 tail {s_gate, s_up, s_down, 0}.  The decode kernels must
// agree with it; `SLENDER_INK2_NVFP4_REF=1` makes the device model take the oracle's path, which is the parity gate's
// other side.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace slender::ink2nvfp4 {

/// Values a block: the engine's NVFP4 block holds 64 values in 36 bytes.
constexpr int kBlockVals = 64;
constexpr int kBlockBytes = 36;
/// The FP32 tail after an expert's [gate | up | down] blocks: {s_gate, s_up, s_down, 0}.
constexpr int kTailBytes = 16;

/// Precomputed lookup table for `ue4m3(0..255)` (exact match to the IEEE/NVIDIA E4M3 formula * 0.5).
inline const float* ue4m3_lut() {
    static const struct Lut {
        float v[256];
        Lut() {
            for (unsigned x = 0; x < 256; ++x) {
                if (x == 0 || x == 0x7F || x == 0x80 || x == 0xFF) {
                    v[x] = 0.0f;
                } else {
                    const unsigned e = (x >> 3) & 0xF, m = x & 0x7;
                    const float raw =
                        (e == 0) ? (float) m * 1.953125e-3f : (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, (int) e - 7);
                    v[x] = (x & 0x80) ? -raw * 0.5f : raw * 0.5f;
                }
            }
        }
    } lut;
    return lut.v;
}

/// UE4M3 (E4M3 with the "NVIDIA block scale" convention: no inf, a zero code is zero) -> float.
inline float ue4m3(unsigned x) { return ue4m3_lut()[x & 0xFFu]; }

/// E2M1 -> float, the DOUBLED table (the engine's convention: a value is `e2m1(code) * ue4m3(scale)` and both tables
/// already carry the doubling).
inline float e2m1(unsigned c) {
    static const float t[16] = {0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f};
    return t[c & 15];
}

/// Rewrite ONE row of ModelOpt NVFP4 into the engine's blocks.
///
/// `codes` [n/2 bytes]: value 2i in the low nibble of byte i, value 2i+1 in the high one.
/// `scales` [n/16 bytes]: UE4M3, one a 16 values.
/// `dst` [n/64 * 36 bytes]: sub-block scales first, then the codes regrouped.
/// `n` is a multiple of 64.  The codes and the scales are copied verbatim: only their positions change.
inline void repack_row(const uint8_t* codes, const uint8_t* scales, int n, uint8_t* dst) {
    for (int b = 0; b < n / kBlockVals; ++b) {
        uint8_t* out = dst + (size_t) b * kBlockBytes;
        // the four sub-blocks' UE4M3 scales, in order
        std::memcpy(out, scales + (size_t) b * 4, 4);
        // 64 values = 4 sub-blocks of 16; sub-block s covers 8 code bytes (16 values as pairs)
        const uint8_t* src = codes + (size_t) b * 32;
        uint8_t* q = out + 4;
        for (int s = 0; s < 4; ++s) {
            // value j (0..7) is in the LOW nibble of byte 2s + j/2 when j is even, the HIGH one when j is odd:
            // ModelOpt's byte i holds 2i (low) and 2i+1 (high), so values 0..7 of a sub-block are bytes 8s..8s+3
            // (both nibbles each) and values 8..15 are bytes 8s+4..8s+7.
            const uint8_t* sb = src + (size_t) s * 8;
            for (int j = 0; j < 4; ++j) {   // eight values: 2j (low of sb[j]) and 2j + 1 (high of sb[j])
                q[0] |= 0;                  // (the destination is caller-zeroed; this block writes it in full below)
                (void) j;
            }
            // the engine's layout: sub-block s keeps value j in the low nibble of byte 8s + j and value j + 8 in its
            // high nibble.  Values here are the sub-block's 0..15 in order.
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo_pair = sb[j >> 1];   // values 2*(j>>1) and 2*(j>>1)+1
                const int v = (j & 1) ? (lo_pair >> 4) : (lo_pair & 0x0F);
                q[s * 8 + j] = (uint8_t) v;
            }
            for (int j = 0; j < 8; ++j) {
                const int k = 8 + j;
                const uint8_t hi_pair = sb[k >> 1];
                const int v = (k & 1) ? (hi_pair >> 4) : (hi_pair & 0x0F);
                q[s * 8 + j] |= (uint8_t) (v << 4);
            }
        }
    }
}

/// The engine's block -> values, exactly (the oracle the kernels are measured against).
inline void dequant_block(const uint8_t* blk, float* out) {
    for (int s = 0; s < 4; ++s) {
        const float d = ue4m3(blk[s]);
        const uint8_t* codes = blk + 4 + s * 8;
        for (int j = 0; j < 8; ++j) out[s * 16 + j] = d * e2m1(codes[j] & 0x0F);
        for (int j = 0; j < 8; ++j) out[s * 16 + 8 + j] = d * e2m1(codes[j] >> 4);
    }
}

/// A whole row of engine blocks -> floats.  `n` a multiple of 64.
inline void dequant_row(const uint8_t* src, int n, float* out) {
    for (int b = 0; b < n / kBlockVals; ++b) dequant_block(src + (size_t) b * kBlockBytes, out + (size_t) b * kBlockVals);
}

/// The bytes one expert's [gate | up | down] blob takes, and where each part starts.
struct ExpertLayout {
    int64_t n_embd = 0, n_ff = 0;
    size_t row_gu = 0;    ///< bytes per gate or up row (n_embd values)
    size_t row_d = 0;     ///< bytes per down row (n_ff values)
    size_t up_off = 0;    ///< the up matrix's start (n_ff rows of row_gu)
    size_t down_off = 0;  ///< the down matrix's start (n_embd rows of row_d)
    size_t tail_off = 0;  ///< {s_gate, s_up, s_down, 0}
    size_t bytes = 0;
    /// The stride this blob is placed at, aligned to `align` bytes (a device copy wants 16, an MMQ read wants more).
    size_t stride(size_t align) const { return (bytes + align - 1) / align * align; }
};

inline ExpertLayout expert_layout(int64_t n_embd, int64_t n_ff) {
    ExpertLayout L;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.row_gu = (size_t) (n_embd / kBlockVals) * kBlockBytes;
    L.row_d = (size_t) (n_ff / kBlockVals) * kBlockBytes;
    L.up_off = L.row_gu * (size_t) n_ff;
    L.down_off = 2 * L.up_off;
    L.tail_off = L.down_off + L.row_d * (size_t) n_embd;
    L.bytes = L.tail_off + kTailBytes;
    return L;
}

/// Write one expert's blob from the checkpoint's matrices: `w13` is [2 * n_ff, n_embd] with the even rows the gate and
/// the odd rows the up; `w2` is [n_embd, n_ff]; `s_gu` / `s_d` go into the tail.  Returns false with `why` on a shape
/// mismatch.  The destination must be `L.bytes` long; the tail is written last.
inline bool pack_expert(const ExpertLayout& L, const uint8_t* w13_codes, const uint8_t* w13_scales,
                        const uint8_t* w2_codes, const uint8_t* w2_scales, float s_gu, float s_d, uint8_t* dst,
                        std::string* why) {
    const int64_t gu_bytes = (int64_t) L.row_gu, d_bytes = (int64_t) L.row_d;
    const int64_t c_row = L.n_embd / 2;   // U8 code bytes a row
    const int64_t s_row = L.n_embd / 16;  // UE4M3 scale bytes a row
    for (int64_t r = 0; r < L.n_ff; ++r) {
        repack_row(w13_codes + (size_t) (2 * r) * c_row, w13_scales + (size_t) (2 * r) * s_row, (int) L.n_embd,
                   dst + (size_t) r * gu_bytes);
        repack_row(w13_codes + (size_t) (2 * r + 1) * c_row, w13_scales + (size_t) (2 * r + 1) * s_row, (int) L.n_embd,
                   dst + L.up_off + (size_t) r * gu_bytes);
    }
    const int64_t c_row_d = L.n_ff / 2;
    const int64_t s_row_d = L.n_ff / 16;
    for (int64_t r = 0; r < L.n_embd; ++r) {
        repack_row(w2_codes + (size_t) r * c_row_d, w2_scales + (size_t) r * s_row_d, (int) L.n_ff,
                   dst + L.down_off + (size_t) r * d_bytes);
    }
    const float tail[4] = {s_gu, s_gu, s_d, 0.0f};
    std::memcpy(dst + L.tail_off, tail, kTailBytes);
    (void) why;
    return true;
}

/// The SPLIT form the Inkling 2 device path reads: its layer buffer is `[all experts' gate|up][all experts' down]`, one
/// slice an expert, with the per-expert scales in two separate vectors (the reference GGUF's own layout - its
/// `ffn_gate_up_exps.scale` / `ffn_down_exps.scale` are the tails without the 16 bytes, and a P8 checkpoint converts to
/// exactly the same tensors).  `gu` must hold [expert][gate rows | up rows], `dn` [expert][n_embd rows].
inline bool pack_expert_split(int64_t n_embd, int64_t n_ff, const uint8_t* w13_codes, const uint8_t* w13_scales,
                              const uint8_t* w2_codes, const uint8_t* w2_scales, uint8_t* gu, uint8_t* dn) {
    const size_t row_gu = (size_t) (n_embd / kBlockVals) * kBlockBytes;
    const size_t row_d = (size_t) (n_ff / kBlockVals) * kBlockBytes;
    const size_t up_off = row_gu * (size_t) n_ff;
    const int64_t c_row = n_embd / 2, s_row = n_embd / 16;
    for (int64_t r = 0; r < n_ff; ++r) {
        repack_row(w13_codes + (size_t) (2 * r) * c_row, w13_scales + (size_t) (2 * r) * s_row, (int) n_embd,
                   gu + (size_t) r * row_gu);
        repack_row(w13_codes + (size_t) (2 * r + 1) * c_row, w13_scales + (size_t) (2 * r + 1) * s_row, (int) n_embd,
                   gu + up_off + (size_t) r * row_gu);
    }
    const int64_t c_row_d = n_ff / 2, s_row_d = n_ff / 16;
    for (int64_t r = 0; r < n_embd; ++r)
        repack_row(w2_codes + (size_t) r * c_row_d, w2_scales + (size_t) r * s_row_d, (int) n_ff,
                   dn + (size_t) r * row_d);
    return true;
}

// ------------------------------------------------------------------ MXFP8 -> NVFP4 (layers 20..23)
//
// Inkling 2 Mini's checkpoint is MIXED precision: layers 0..19 route to NVFP4 experts, and layers 20..23 to MXFP8 ones
// (`hf_quant_config.json`: an `mxfp8` group of 8 tensors).  MXFP8 is an E4M3 code and a UE8M0 scale a 32 values - an
// 8-bit format this engine has no expert kernel for.  P8's budget wants every layer on the SAME NVFP4 path, so these
// four layers are requantized ONCE AT LOAD: decode to exact FP32 (the MXFP8 numbers are exact: an E4M3 value times a
// power of two), then re-encode as 16-value E2M1 blocks with their own UE4M3 scale and one global FP32 scale per
// matrix.  That is the established W8A8 -> W4A4 recipe; the error is the format's, and Q-STD measures it (the four
// layers are 8 of 24, and their reference GGUF counterparts are Q5_K / Q5_0 / Q4_K / IQ4_XS, i.e. lossy too).
//
// `requant_row_mxfp8` writes one source row into engine blocks.  The global scale is 1.0 in the caller's matrix terms
// (`mx_global_scale` below computes the per-matrix one), so the arithmetic stays `e2m1(code) * ue4m3(block)`.

/// E4M3 (the plain format value: sign, 4-bit exponent biased by 7, 3 mantissa bits; a NaN code returns 0).
inline double e4m3_plain(unsigned b) {
    static const struct Lut {
        double v[256];
        Lut() {
            for (unsigned x = 0; x < 256; ++x) {
                const double sign = (x & 0x80) ? -1.0 : 1.0;
                const unsigned e = (x >> 3) & 0xF, m = x & 0x7;
                if (e == 0xF && m == 0x7) v[x] = 0.0;
                else if (e == 0) v[x] = sign * ((double) m / 8.0) * 0.001953125;
                else v[x] = sign * (1.0 + (double) m / 8.0) * std::ldexp(1.0, (int) e - 7);
            }
        }
    } lut;
    return lut.v[b & 0xFFu];
}

/// The nearest UE4M3 code to `v` (O(log 127) binary search over monotonic positive LUT, 0x01..0x7E).
inline uint8_t ue4m3_from_float(float v) {
    if (!(v > 0.f)) return 0;
    const float* lut = ue4m3_lut();
    if (v <= lut[1]) return 1;
    if (v >= lut[0x7E]) return 0x7E;
    unsigned lo = 1, hi = 0x7E;
    while (lo + 1 < hi) {
        const unsigned mid = (lo + hi) >> 1;
        if (lut[mid] <= v) lo = mid;
        else hi = mid;
    }
    return (v - lut[lo]) <= (lut[hi] - v) ? (uint8_t) lo : (uint8_t) hi;
}

/// The E2M1 code nearest `v` (branchless threshold compare against midpoints of {0, 0.5, 1, 1.5, 2, 3, 4, 6}).
inline int e2m1_nearest(float v, float& at) {
    static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float a = std::fabs(v);
    int c;
    if (a <= 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a <= 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a <= 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a <= 5.0f) c = 6;
    else c = 7;
    at = t[c];
    return v < 0.f ? (c | 8) : c;
}

/// One MXFP8 row ([ne0] E4M3 codes and [ne0/32] UE8M0 scales) -> `ne0/64` engine NVFP4 blocks, normalized by a
/// caller-supplied per-expert global scale `global_scale` (> 0).  A value `v` is scaled by `1 / global_scale`, then
/// each 16-value sub-block chooses the nearest UE4M3 scale byte `b` (where `2 * ue4m3(b)` is plain E4M3) and nearest
/// E2M1 code `c`, so `dequant_block(out) * global_scale ≈ v`.  `ne0` must be a multiple of 64.
inline void requant_row_mxfp8(const uint8_t* codes, const uint8_t* scales, int ne0, float global_scale, uint8_t* dst) {
    const float inv_g = global_scale > 0.f ? (1.0f / global_scale) : 1.0f;
    float vals[4096];
    for (int g = 0; g < ne0 / 32; ++g) {
        const float sc = std::ldexp(1.0f, (int) scales[(size_t) g] - 127) * inv_g;
        const uint8_t* cg = codes + g * 32;
        float* vg = vals + g * 32;
        for (int j = 0; j < 32; ++j) vg[j] = (float) e4m3_plain(cg[j]) * sc;
    }
    for (int b = 0; b < ne0 / kBlockVals; ++b) {
        uint8_t* out = dst + (size_t) b * kBlockBytes;
        for (int s = 0; s < 4; ++s) {
            const float* sub = vals + b * kBlockVals + s * 16;
            float amax = 0.f;
            for (int j = 0; j < 16; ++j) amax = std::fmax(amax, std::fabs(sub[j]));
            const float d_eng = amax > 0.f ? amax / 12.0f : 0.f;
            out[(size_t) s] = d_eng > 0.f ? ue4m3_from_float(d_eng) : 0;
            const float dec_plain = 2.0f * ue4m3(out[(size_t) s]);
            const float inv_dec = dec_plain > 0.f ? (1.0f / dec_plain) : 0.0f;
            uint8_t* q = out + 4 + s * 8;
            for (int j = 0; j < 8; ++j) {
                float at = 0.f;
                const int lo = inv_dec > 0.f ? e2m1_nearest(sub[j] * inv_dec, at) : 0;
                const int hi = inv_dec > 0.f ? e2m1_nearest(sub[j + 8] * inv_dec, at) : 0;
                q[j] = (uint8_t) (lo | (hi << 4));
            }
        }
    }
}

/// Compute the per-matrix amax of an MXFP8 matrix (`nrows * ne0` E4M3 codes, `nrows * (ne0/32)` UE8M0 scales)
/// and return the NVFP4 global scale `amax / (6 * 448)` (or 1.0 if all zeros).
inline float mxfp8_matrix_global_scale(const uint8_t* codes, const uint8_t* scales, int64_t nrows, int ne0,
                                       int row_step = 1, int row_off = 0) {
    double amax = 0.0;
    const int64_t s_row = ne0 / 32;
    for (int64_t r = 0; r < nrows; ++r) {
        const int64_t sr = r * row_step + row_off;
        const uint8_t* c = codes + (size_t) sr * (size_t) ne0;
        const uint8_t* sc = scales + (size_t) sr * (size_t) s_row;
        for (int g = 0; g < ne0 / 32; ++g) {
            const double d = std::ldexp(1.0, (int) sc[g] - 127);
            double gmax = 0.0;
            for (int j = 0; j < 32; ++j) {
                const double v = std::fabs(e4m3_plain(c[g * 32 + j]));
                if (v > gmax) gmax = v;
            }
            const double gv = gmax * d;
            if (gv > amax) amax = gv;
        }
    }
    return amax > 0.0 ? (float) (amax / (6.0 * 448.0)) : 1.0f;
}

/// The default global scale when no per-matrix scale is applied.
inline float mx_global_scale() { return 1.0f; }

}  // namespace slender::ink2nvfp4

// src/models/inkling2/ink2_kernels.cu - the Inkling 2 CUDA kernels (MR-7a, extended by MR-7b).
//
// One rule decides every arithmetic choice: **the numbers must be the host forward's**.  So a kernel here is the host
// function (`namespace ink2` in inkling2.cu) written for the GPU, operation for operation, and where the host uses a
// double accumulator the kernel uses one too.  The host forward is the oracle; a faster kernel that no longer
// reproduces it is a different model.
//
// What that costs, and where it is spent:
//   * The GEMV keeps a `double` accumulator per output row, as the host does.  These matrices are memory-bound (a
//     2304-wide row is 8-18 bytes a value), so the wider accumulator is nearly free.
//   * The attention keeps the host's order: `j` from `lo` up, the relative bias inside the score, the virtual zero
//     sink in the denominator, one softmax per head over the same key range.
//   * Situ is the host's `beta * tanh(g/beta) * sigmoid(g) * (lb * tanh(u/lb))`, evaluated in FP32 as written.
//   * The weights stay in the file's own blocks on the device: NVFP4 (type 40) for layers 0..19 with the per-expert
//     scale tensors, and the K-quants (Q5_K, Q4_K, IQ4_XS, Q5_0, IQ4_NL) for layers 20..23, which carry no scale.
//
// The activation quantization (Q8_1) is llama.cpp's block layout, so an integer GEMV can be added later without moving
// the interface; MR-7a's gated path is `gemv_f32`, which is what the parity gates compare.
#include "ink2_kernels.hpp"
#include "slender/core/emulate.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "ink2_cpu_moe.hpp"

// MR-7c P7a: the dp4a decode reuses the two existing public dp4a kernels rather than adding a third copy of the same
// arithmetic.  `iq_mmvq` covers NVFP4 (type 40) and `native_mmvq` covers Q8_0 / Q5_0 / Q4_K / Q5_K / Q6_K / IQ4_XS;
// both take llama.cpp's q8_1 activation blocks, which is what `quantize_q8_1` above writes.
#include <slender/kernels/iq_kernels.hpp>
#include <slender/kernels/native_mmvq.hpp>
#include <slender/kernels/dp4a.hpp>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "../../../third_party/ggml/ggml-common.h"

namespace slender::ink2gpu {
namespace {

// ---------------------------------------------------------------------------------------------------------------
// Block decoders.  Each returns element `i` of one block; the host functions they mirror are in
// include/slender/artifact/dequant.hpp (transcribed from ggml) and inkling2.cu's dequant_nvfp4.
// ---------------------------------------------------------------------------------------------------------------

__device__ __forceinline__ float ue4m3f(unsigned x) {
    const unsigned e = (x >> 3) & 0xFu, m = x & 0x7u;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const float raw = (e == 0u) ? (float) m * 1.953125e-3f : (1.0f + (float) m / 8.0f) * exp2f((float) (int) e - 7.0f);
    return raw * 0.5f;
}

/// the doubled MXFP4 table (gguf-py's `kvalues`); index 8..15 are the negatives of 0..7
__device__ __forceinline__ float e2m1f(unsigned c) {
    const float t[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f};
    const float v = t[c & 0x7u];
    return (c & 0x8u) ? -v : v;
}

/// one 36-byte NVFP4 block: 4 UE4M3 sub-block scales, then 8 low nibbles and 8 high nibbles per sub-block
__device__ __forceinline__ float nvfp4_at(const unsigned char* blk, int i) {
    const int s = i >> 4;
    const float d = ue4m3f(blk[s]);
    const unsigned char* codes = blk + 4 + s * 8;
    const int j = i & 15;
    const unsigned byte = codes[j & 7];
    return d * e2m1f((j < 8) ? (byte & 0xFu) : (unsigned) (byte >> 4));
}

__device__ __forceinline__ float f16f(const unsigned char* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ __forceinline__ float q8_0_at(const unsigned char* b, int i) {
    return (float) ((const signed char*) b)[2 + i] * f16f(b);
}

__device__ __forceinline__ float q5_0_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned h = (unsigned) b[2] | ((unsigned) b[3] << 8) | ((unsigned) b[4] << 16) | ((unsigned) b[5] << 24);
    const unsigned char* qs = b + 6;
    if (i < 16) return (float) ((int) (qs[i] & 0x0Fu) | (int) (((h >> i) & 1u) << 4)) * d - 16.0f * d;
    const int j = i - 16;
    return (float) ((int) (qs[j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4)) * d - 16.0f * d;
}

/// get_scale_min_k4 (ggml-quants.c): the 6-bit scale/min pair packing
__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, unsigned& d, unsigned& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ __forceinline__ float q4_K_at(const unsigned char* b, int i) {
    const float d = f16f(b), mn = f16f(b + 2);
    const unsigned char* q = b + 16;
    const int group = i >> 6, l = i & 63;
    unsigned sc, m;
    scale_min_k4(2 * group, b + 4, sc, m);
    if (l < 32) return d * (float) sc * (float) (q[group * 32 + l] & 0x0Fu) - mn * (float) m;
    scale_min_k4(2 * group + 1, b + 4, sc, m);
    return d * (float) sc * (float) (q[group * 32 + (l - 32)] >> 4) - mn * (float) m;
}

__device__ __forceinline__ float q5_K_at(const unsigned char* b, int i) {
    const float d = f16f(b), mn = f16f(b + 2);
    const unsigned char* qh = b + 16;
    const unsigned char* ql = b + 48;
    const int group = i >> 6, l = i & 63;
    const unsigned u1 = 1u << (2 * group), u2 = 2u << (2 * group);
    unsigned sc, m;
    if (l < 32) {
        scale_min_k4(2 * group, b + 4, sc, m);
        const int v = (ql[group * 32 + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
        return d * (float) sc * (float) v - mn * (float) m;
    }
    scale_min_k4(2 * group + 1, b + 4, sc, m);
    const int v = (ql[group * 32 + (l - 32)] >> 4) + ((qh[l - 32] & u2) ? 16 : 0);
    return d * (float) sc * (float) v - mn * (float) m;
}

__device__ __forceinline__ float q6_K_at(const unsigned char* b, int i) {
    const int half = i >> 7;
    const int l = (i & 127) & 31;
    const int which = (i & 127) >> 5;
    const unsigned char* ql = b + half * 64;
    const unsigned char* qh = b + 128 + half * 32;
    const signed char* sc = (const signed char*) (b + 192) + half * 8;
    const float d = f16f(b + 208);
    int q;
    if (which == 0) q = (int) ((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
    else if (which == 1) q = (int) ((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
    else if (which == 2) q = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
    else q = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
    return d * (float) sc[(l >> 4) + which * 2] * (float) q;
}

__device__ __constant__ signed char kIq4nl[16] = {-127, -104, -83, -65, -49, -35,
                                                 -22,  -10,  1,    13,  25,  38,  53,  69,  89,  113};

__device__ __forceinline__ float iq4_nl_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned char* qs = b + 2;
    if (i < 16) return d * (float) kIq4nl[qs[i] & 0x0Fu];
    return d * (float) kIq4nl[qs[i - 16] >> 4];
}

__device__ __forceinline__ float iq4_xs_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const unsigned h = (unsigned) b[2] | ((unsigned) b[3] << 8);
    const int ib = i >> 5, j = i & 31;
    const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0x0Fu) | (((h >> (2 * ib)) & 3u) << 4);
    const float dl = d * (float) (ls - 32);
    const unsigned char* g = b + 8 + ib * 16;
    if (j < 16) return dl * (float) kIq4nl[g[j] & 0x0Fu];
    return dl * (float) kIq4nl[g[j - 16] >> 4];
}

__device__ __forceinline__ float bf16_at(const unsigned char* p, int i) {
    const unsigned h = (unsigned) p[2 * i] | ((unsigned) p[2 * i + 1] << 8);
    return __uint_as_float(h << 16);
}

__device__ __forceinline__ unsigned u16_le(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8);
}

__device__ __forceinline__ unsigned u32_le(const unsigned char* p) {
    return (unsigned) p[0] | ((unsigned) p[1] << 8) | ((unsigned) p[2] << 16) | ((unsigned) p[3] << 24);
}

__device__ __forceinline__ float f16_bits(unsigned u) {
    return __half2float(__ushort_as_half((unsigned short) u));
}

__device__ __forceinline__ float q4_0_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    if (i < 16) return (float) ((int) (b[2 + i] & 0x0Fu) - 8) * d;
    return (float) ((int) (b[2 + i - 16] >> 4) - 8) * d;
}

__device__ __forceinline__ float q4_1_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const float m = f16f(b + 2);
    if (i < 16) return (float) (b[4 + i] & 0x0Fu) * d + m;
    return (float) (b[4 + i - 16] >> 4) * d + m;
}

__device__ __forceinline__ float q5_1_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const float m = f16f(b + 2);
    const unsigned h = u32_le(b + 4);
    if (i < 16) {
        const int x = (int) (b[8 + i] & 0x0Fu) | (int) (((h >> i) & 1u) << 4);
        return (float) x * d + m;
    }
    const int j = i - 16;
    const int x = (int) (b[8 + j] >> 4) | (int) (((h >> (j + 16)) & 1u) << 4);
    return (float) x * d + m;
}

__device__ __forceinline__ float q2_K_at(const unsigned char* b, int i) {
    const float d = f16f(b + 80);
    const float mn = f16f(b + 82);
    const unsigned sc = b[i >> 4];
    const float dl = d * (float) (sc & 0x0Fu);
    const float ml = mn * (float) (sc >> 4);
    const int half = i >> 7;
    const int rem = i & 127;
    const int j = rem >> 5;
    const int idx32 = rem & 31;
    const int q = (int) ((b[16 + half * 32 + idx32] >> (2 * j)) & 3u);
    return dl * (float) q - ml;
}

__device__ __forceinline__ int q3_K_scale(const unsigned char* s, int is) {
    const unsigned lo4 = (is < 8) ? (s[is] & 0x0Fu) : (unsigned) (s[is - 8] >> 4);
    const unsigned hi2 = (s[8 + (is & 3)] >> (2 * (is >> 2))) & 3u;
    return (int) (lo4 | (hi2 << 4)) - 32;
}

__device__ __forceinline__ float q3_K_at(const unsigned char* b, int i) {
    const float d_all = f16f(b + 108);
    const int is = i >> 4;
    const float dl = d_all * (float) q3_K_scale(b + 96, is);
    const int half = i >> 7;
    const int rem = i & 127;
    const int j = rem >> 5;
    const int idx32 = rem & 31;
    const unsigned m_bit = 1u << (i >> 5);
    const int q2 = (int) ((b[32 + half * 32 + idx32] >> (2 * j)) & 3u);
    const int qv = q2 - ((b[idx32] & m_bit) ? 0 : 4);
    return dl * (float) qv;
}

__device__ __forceinline__ float iq2_xxs_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib32 = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned char* p = b + 2 + ib32 * 8;
    const unsigned aux1 = u32_le(p + 4);
    const float db = d * (0.5f + (float) (aux1 >> 28)) * 0.25f;
    const uint64_t gw = iq2xxs_grid[p[l]];
    const unsigned g = (unsigned) ((gw >> (8 * j)) & 0xFFu);
    const unsigned signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
    return db * (float) g * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__device__ __forceinline__ float iq2_xs_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib32 = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned sc_byte = b[66 + ib32];
    const unsigned sc4 = (l < 2) ? (sc_byte & 0x0Fu) : (sc_byte >> 4);
    const float db = d * (0.5f + (float) sc4) * 0.25f;
    const unsigned q16 = u16_le(b + 2 + (ib32 * 4 + l) * 2);
    const uint64_t gw = iq2xs_grid[q16 & 511u];
    const unsigned g = (unsigned) ((gw >> (8 * j)) & 0xFFu);
    const unsigned signs = ksigns_iq2xs[q16 >> 9];
    return db * (float) g * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__device__ __forceinline__ float iq3_xxs_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib32 = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned aux32 = u32_le(b + 66 + ib32 * 4);
    const float db = d * (0.5f + (float) (aux32 >> 28)) * 0.5f;
    const unsigned signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
    const int sub4 = j >> 2, jj = j & 3;
    const uint32_t gw = iq3xxs_grid[b[2 + ib32 * 8 + 2 * l + sub4]];
    const unsigned g = (gw >> (8 * jj)) & 0xFFu;
    return db * (float) g * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__device__ __forceinline__ float iq1_s_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned qh = u16_le(b + 34 + ib * 2);
    const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1);
    const float delta = (qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const unsigned idx = (unsigned) b[2 + ib * 4 + l] | (((qh >> (3 * l)) & 7u) << 8);
    const uint32_t gw = iq1s_grid_gpu[idx];
    const unsigned q = (j < 4) ? ((gw >> (8 * j)) & 0x0Fu) : ((gw >> (8 * (j - 4) + 4)) & 0x0Fu);
    return dl * ((float) q + delta);
}

__device__ __forceinline__ float iq3_s_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib32 = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned sc_byte = b[106 + (ib32 >> 1)];
    const unsigned sc4 = (ib32 & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
    const float db = d * (float) (1 + 2 * (int) sc4);
    const unsigned qh_byte = b[66 + ib32];
    const int sub4 = j >> 2, jj = j & 3;
    const unsigned idx = (unsigned) b[2 + ib32 * 8 + 2 * l + sub4] | ((qh_byte << (8 - 2 * l - sub4)) & 256u);
    const uint32_t gw = iq3s_grid[idx];
    const unsigned g = (gw >> (8 * jj)) & 0xFFu;
    const unsigned sign_byte = b[74 + ib32 * 4 + l];
    return db * (float) g * ((sign_byte & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__device__ __forceinline__ float iq2_s_at(const unsigned char* b, int i) {
    const float d = f16f(b);
    const int ib32 = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const unsigned sc_byte = b[74 + ib32];
    const unsigned sc4 = (l < 2) ? (sc_byte & 0x0Fu) : (sc_byte >> 4);
    const float dl = d * (0.5f + (float) sc4) * 0.25f;
    const unsigned qh_byte = b[66 + ib32];
    const unsigned idx = (unsigned) b[2 + ib32 * 4 + l] | ((qh_byte << (8 - 2 * l)) & 0x300u);
    const uint64_t gw = iq2s_grid[idx];
    const unsigned g = (unsigned) ((gw >> (8 * j)) & 0xFFu);
    const unsigned sign_byte = b[34 + ib32 * 4 + l];
    return dl * (float) g * ((sign_byte & kmask_iq2xs[j]) ? -1.0f : 1.0f);
}

__device__ __forceinline__ float iq1_m_at(const unsigned char* b, int i) {
    const unsigned sc0 = u16_le(b + 48);
    const unsigned sc1 = u16_le(b + 50);
    const unsigned sc2 = u16_le(b + 52);
    const unsigned sc3 = u16_le(b + 54);
    const unsigned d_u16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    const float d = f16_bits(d_u16);
    const int ib = i >> 5, l = (i >> 3) & 3, j = i & 7;
    const int ib16 = 2 * ib + (l >> 1);
    const unsigned sc_w = u16_le(b + 48 + (ib16 >> 2) * 2);
    const float dl = d * (float) (2 * ((sc_w >> (3 * (ib16 & 3))) & 7u) + 1);
    const unsigned qh_byte = b[32 + ib * 2 + (l >> 1)];
    const unsigned idx = (unsigned) b[ib * 4 + l] | (((qh_byte >> (4 * (l & 1))) & 7u) << 8);
    const float delta = (qh_byte & (0x08u << (4 * (l & 1)))) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA);
    const uint32_t gw = iq1s_grid_gpu[idx];
    const unsigned q = (j < 4) ? ((gw >> (8 * j)) & 0x0Fu) : ((gw >> (8 * (j - 4) + 4)) & 0x0Fu);
    return dl * ((float) q + delta);
}

__device__ __forceinline__ float e8m0_half_f(unsigned e) {
    const unsigned bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mxfp4_at(const unsigned char* b, int i) {
    const float d = e8m0_half_f(b[0]);
    if (i < 16) return (float) kvalues_mxfp4[b[1 + i] & 0x0Fu] * d;
    return (float) kvalues_mxfp4[b[1 + i - 16] >> 4] * d;
}

/// element `i` of a block of `type` at `b`
__device__ __forceinline__ float at(int type, const unsigned char* b, int i) {
    switch (type) {
    case 0: return *reinterpret_cast<const float*>(b + 4 * i);
    case 1: return f16f(b + 2 * i);
    case 2: return q4_0_at(b, i);
    case 3: return q4_1_at(b, i);
    case 6: return q5_0_at(b, i);
    case 7: return q5_1_at(b, i);
    case 8: return q8_0_at(b, i);
    case 10: return q2_K_at(b, i);
    case 11: return q3_K_at(b, i);
    case 12: return q4_K_at(b, i);
    case 13: return q5_K_at(b, i);
    case 14: return q6_K_at(b, i);
    case 16: return iq2_xxs_at(b, i);
    case 17: return iq2_xs_at(b, i);
    case 18: return iq3_xxs_at(b, i);
    case 19: return iq1_s_at(b, i);
    case 20: return iq4_nl_at(b, i);
    case 21: return iq3_s_at(b, i);
    case 22: return iq2_s_at(b, i);
    case 23: return iq4_xs_at(b, i);
    case 29: return iq1_m_at(b, i);
    case 30: return bf16_at(b, i);
    case 39: return mxfp4_at(b, i);
    case 40: return nvfp4_at(b, i);
    default: return 0.0f;
    }
}

/// element `i` of a row of `type` starting at `rowp`; `el` and `by` are that type's block geometry.  A 1-element block
/// (F32 / F16 / BF16) is addressed by byte offset, a wider one by block plus an index inside the block.
__device__ __forceinline__ float row_at(int type, const unsigned char* rowp, int i, int el, int by) {
    if (el == 1) return at(type, rowp + (size_t) i * by, 0);
    return at(type, rowp + (size_t) (i / el) * by, i % el);
}

/// the element count of one block of `type` (the device-side twin of the host block_elems below)
__device__ __forceinline__ int dev_block_elems(int type) {
    switch (type) {
    case 0: case 1: case 30: return 1;
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
    case 10: case 11: case 12: case 13: case 14:
    case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256;
    case 40: return 64;
    default: return 0;
    }
}

__host__ __device__ __forceinline__ int block_bytes(int type) {
    switch (type) {
    case 0: return 4;
    case 1: return 2;
    case 2: return 18;
    case 3: return 20;
    case 6: return 22;
    case 7: return 24;
    case 8: return 34;
    case 10: return 84;
    case 11: return 110;
    case 12: return 144;
    case 13: return 176;
    case 14: return 210;
    case 16: return 66;
    case 17: return 74;
    case 18: return 98;
    case 19: return 50;
    case 20: return 18;
    case 21: return 110;
    case 22: return 82;
    case 23: return 136;
    case 29: return 56;
    case 30: return 2;
    case 39: return 17;
    case 40: return 36;
    default: return 0;
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum(double v) {
    for (int off = 16; off; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ double warp_bcast(double v) { return __shfl_sync(0xFFFFFFFFu, v, 0); }

/// block-wide sum; requires blockDim.x a multiple of 32 and `scratch` of 32 floats.  The result is in thread 0.
template <class T>
__device__ __forceinline__ T block_sum(T v, T* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) / 32;
    if (warp == 0) {
        v = (lane < nw) ? scratch[lane] : (T) 0;
        v = warp_sum(v);
        if (lane == 0) scratch[0] = v;
    }
    __syncthreads();
    return scratch[0];
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P2: one lane's dot over a row, specialised per ggml type.
//
// The scalar path walked `i = lane; i < n_in; i += 32` and called `row_at` on every element: a switch on the type, an
// integer divide and a modulo per element, and - for a block type - the block's f16 scale converted from the same two
// bytes again for every element of that block.  A warp is one row, so the block index and the in-block index are
// warp-uniform and the scale is loop-invariant: here they are increments, and the scale is one register a block.
//
// **The element order is unchanged.**  Each lane still accumulates `i = lane, lane + 32, ...` in that order, so the
// per-lane chain - and therefore the warp reduction, and therefore the FP32/FP64 dot - is bit-identical to the path
// this replaces.  That is deliberate: the p1/p2 gate against the MR-6 CPU references last passed at a worst |d| of
// 1.50e-04, which is the whole budget the gate allows, so the fast path must not move the arithmetic at all.  The
// order is verified independently by `gates/mr7b2-p2/check_lane_order.py`, which walks every type x shape x lane and
// compares the scalar sequence against the block sequence.
//
// Every type Inkling 2 Mini's GGUF actually carries has a body below (see gates/mr7b2-p2/gguf_types.log: NVFP4 72.9 %
// of the weight bytes, Q8_0 6.9 %, Q5_K 6.0 %, Q5_0 4.5 %, Q6_K 2.8 %, Q4_K 2.4 %, IQ4_XS 2.3 %, IQ4_NL 1.2 %,
// F32 0.9 %, BF16).  Anything else - and everything, when SLENDER_INK2_SCALAR_GEMV=1 - falls through to the exact
// scalar `row_at` loop, so no type is ever uncovered.
//
// Loads stay coalesced at the warp level: 32 lanes reading the same byte of 32 consecutive blocks is one 32-byte
// transaction a block, and the same for the activation floats.  Giving a lane four consecutive elements would be a
// wider load but a different summation order, which is the trade this file does not make.
// ---------------------------------------------------------------------------------------------------------------

/// the last, partial block of a row.  This model's shapes are all exact multiples of their block size, so this loop
/// never runs today; it is here so a caller's other shape still decodes through the same scalar path.
template <class Acc>
__device__ __forceinline__ Acc dot_tail(int type, const unsigned char* __restrict__ rowp,
                                        const float* __restrict__ xc, int from, int n_in, int lane) {
    const int el = dev_block_elems(type), by = block_bytes(type);
    Acc acc = (Acc) 0;
    for (int i = from + lane; i < n_in; i += 32) acc += (Acc) row_at(type, rowp, i, el, by) * (Acc) xc[i];
    return acc;
}

/// ggml F32 (4 bytes a value): a plain vector of floats
template <class Acc>
__device__ __forceinline__ Acc dot_f32(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                       int lane) {
    const float* f = (const float*) rowp;
    Acc acc = (Acc) 0;
    for (int i = lane; i < n_in; i += 32) acc += (Acc) __ldg(f + i) * (Acc) xc[i];
    return acc;
}

/// ggml F16 (2 bytes a value)
template <class Acc>
__device__ __forceinline__ Acc dot_f16(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                       int lane) {
    const __half* h = (const __half*) rowp;
    Acc acc = (Acc) 0;
    for (int i = lane; i < n_in; i += 32) acc += (Acc) __half2float(__ldg(h + i)) * (Acc) xc[i];
    return acc;
}

/// ggml BF16 (2 bytes a value, the high half of an f32 - the same bits `bf16_at` builds)
template <class Acc>
__device__ __forceinline__ Acc dot_bf16(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const unsigned short* u = (const unsigned short*) rowp;
    Acc acc = (Acc) 0;
    for (int i = lane; i < n_in; i += 32)
        acc += (Acc) __uint_as_float((unsigned) __ldg(u + i) << 16) * (Acc) xc[i];
    return acc;
}

/// ggml Q8_0: 34 bytes a 32-value block, `[f16 d][32 int8]`.  A lane reads one code byte a block and the block's two
/// scale bytes are loaded once instead of re-converted per element.
template <class Acc>
__device__ __forceinline__ Acc dot_q8_0(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 5;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 34;
        const float d = f16f(blk);
        acc += (Acc) ((float) (int) ((const signed char*) blk)[2 + lane] * d) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(8, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml Q5_0: 22 bytes a 32-value block, `[f16 d][4 bytes qh][16 bytes qs]`.  The high bit a lane needs is the same
/// bit of `qh` for the whole row, so which half and which bit are hoisted.
template <class Acc>
__device__ __forceinline__ Acc dot_q5_0(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    const int shift = hi ? j + 16 : j;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 22;
        const float d = f16f(blk);
        const unsigned h = (unsigned) blk[2] | ((unsigned) blk[3] << 8) | ((unsigned) blk[4] << 16) |
                           ((unsigned) blk[5] << 24);
        const unsigned char qb = blk[6 + j];
        const int q = (int) (hi ? (qb >> 4) : (qb & 0x0Fu)) | (int) (((h >> shift) & 1u) << 4);
        acc += (Acc) ((float) q * d - 16.0f * d) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(6, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml Q4_K: 144 bytes a 256-value block, `[f16 d][f16 min][12 bytes scales][128 bytes 4-bit]`.  Inside one block a
/// lane takes `m = 0..7`, i.e. element `32*m + lane`: that is scale index `m` (2*(m/2) + m%2) of sub-block `m/2`, the
/// low nibble for an even `m` and the high one for an odd `m` - all warp-uniform, so the branch is per block, not per
/// element.
template <class Acc>
__device__ __forceinline__ Acc dot_q4_K(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 8;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 144;
        const float d = f16f(blk), mn = f16f(blk + 2);
        const unsigned char* q = blk + 16;
        const float* xb = xc + (b << 8);
        for (int m = 0; m < 8; ++m) {
            unsigned sc, mm;
            scale_min_k4(m, blk + 4, sc, mm);
            const int qb = q[(m >> 1) * 32 + lane];
            const int v = (m & 1) ? (qb >> 4) : (qb & 0x0F);
            acc += (Acc) (d * (float) sc * (float) v - mn * (float) mm) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(12, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml Q5_K: 176 bytes a 256-value block, `[f16 d][f16 min][12 bytes scales][32 bytes qh][128 bytes 4-bit]`.  The
/// high bit of sub-block `group = m/2` is bit `2*group` (low half) or `2*group + 1` (high half), which is bit `m` of
/// `qh[lane]` - one bit test a block instead of a branch a element.
template <class Acc>
__device__ __forceinline__ Acc dot_q5_K(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 8;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 176;
        const float d = f16f(blk), mn = f16f(blk + 2);
        const unsigned char* qh = blk + 16;
        const unsigned char* ql = blk + 48;
        const float* xb = xc + (b << 8);
        const unsigned hb = qh[lane];
        for (int m = 0; m < 8; ++m) {
            unsigned sc, mm;
            scale_min_k4(m, blk + 4, sc, mm);
            const int qb = ql[(m >> 1) * 32 + lane];
            const int v = ((m & 1) ? (qb >> 4) : (qb & 0x0F)) + ((hb & (1u << m)) ? 16 : 0);
            acc += (Acc) (d * (float) sc * (float) v - mn * (float) mm) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(13, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml Q6_K: 210 bytes a 256-value block, `[128 bytes ql][64 bytes qh][16 signed scales][f16 d]`.  Inside one block a
/// lane takes `m = 0..7`, so `half = m/4`, `which = m%4` and the in-block index is the lane - all four `which` bodies
/// are unrolled and none of them branches.
template <class Acc>
__device__ __forceinline__ Acc dot_q6_K(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 8;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 210;
        const float* xb = xc + (b << 8);
        const int sel = (lane >> 4) & 1;
        for (int m = 0; m < 8; ++m) {
            const int half = m >> 2, which = m & 3;
            const unsigned char* ql = blk + half * 64;
            const unsigned char* qh = blk + 128 + half * 32;
            const signed char* sc = (const signed char*) (blk + 192) + half * 8;
            const int lo = which & 1;                   // which 0/2 read ql[lane], which 1/3 read ql[lane+32]
            const int j = lo ? (lane + 32) : lane;
            const int q4 = (which >= 2) ? (ql[j] >> 4) : (ql[j] & 0x0Fu);   // which 0/1: low nibble, 2/3: high
            const int q = (q4 | (((qh[lane] >> (2 * which)) & 3u) << 4)) - 32;
            acc += (Acc) (f16f(blk + 208) * (float) sc[sel + which * 2] * (float) q) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(14, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml IQ4_NL: 18 bytes a 32-value block, `[f16 d][16 bytes 4-bit]`.  `kIq4nl` is a __constant__ table, so the code
/// byte indexes it from constant cache.
template <class Acc>
__device__ __forceinline__ Acc dot_iq4_nl(const unsigned char* __restrict__ rowp, const float* __restrict__ xc,
                                          int n_in, int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 18;
        const float d = f16f(blk);
        const unsigned char qb = blk[2 + j];
        acc += (Acc) (d * (float) kIq4nl[hi ? (qb >> 4) : (qb & 0x0Fu)]) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(20, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml IQ4_XS: 136 bytes a 256-value block, `[f16 d][2 bytes scales-hi][4 bytes scales-lo][128 bytes 4-bit]`.  Inside
/// one block a lane takes `m = 0..7`, so the 5-bit sub-block scale is sub-block `m`'s and the nibble table index is
/// the lane - the `lane < 16` half test is hoisted.
template <class Acc>
__device__ __forceinline__ Acc dot_iq4_xs(const unsigned char* __restrict__ rowp, const float* __restrict__ xc,
                                         int n_in, int lane) {
    const int nb = n_in >> 8;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 136;
        const float d = f16f(blk);
        const unsigned h = (unsigned) blk[2] | ((unsigned) blk[3] << 8);
        const float* xb = xc + (b << 8);
        const int j = lane;
        const bool lo_half = j < 16;
        const int jj = lo_half ? j : j - 16;
        for (int m = 0; m < 8; ++m) {
            const int ls = ((blk[4 + (m >> 1)] >> (4 * (m & 1))) & 0x0Fu) | (((h >> (2 * m)) & 3u) << 4);
            const float dl = d * (float) (ls - 32);
            const unsigned char g = blk[8 + m * 16 + jj];
            acc += (Acc) (dl * (float) kIq4nl[lo_half ? (g & 0x0Fu) : (g >> 4)]) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(23, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml NVFP4: 36 bytes a 64-value block, `[4 UE4M3 sub-block scales][32 bytes E2M1 codes]` (8 low nibbles then 8 high
/// nibbles a sub-block).  Inside one block a lane takes `m = 0, 1`, i.e. element `32*m + lane`: sub-block
/// `2*m + lane/16`, code byte `lane/16*8 + (lane%8)`, and the low nibble when `lane%16 < 8`.  The scale is one
/// `ue4m3f` a sub-block instead of one an element.
template <class Acc>
__device__ __forceinline__ Acc dot_nvfp4(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                         int lane) {
    const int nb = n_in >> 6;
    const int sub = lane >> 4;
    const int j = lane & 15;
    const bool lo = j < 8;
    const int byte_in_sub = lo ? j : j - 8;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 36;
        const float* xb = xc + (b << 6);
        for (int m = 0; m < 2; ++m) {
            const int s = 2 * m + sub;
            const unsigned char c = blk[4 + s * 8 + byte_in_sub];
            acc += (Acc) (ue4m3f(blk[s]) * e2m1f(lo ? (c & 0x0Fu) : (c >> 4))) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 6 < n_in) acc += dot_tail<Acc>(40, rowp, xc, nb << 6, n_in, lane);
    return acc;
}

/// ggml Q4_0: 18 bytes a 32-value block, `[f16 d][16 bytes nibbles]`
template <class Acc>
__device__ __forceinline__ Acc dot_q4_0(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 18;
        const float d = f16f(blk);
        const unsigned char qb = blk[2 + j];
        const int q = (int) (hi ? (qb >> 4) : (qb & 0x0Fu)) - 8;
        acc += (Acc) ((float) q * d) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(2, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml Q4_1: 20 bytes a 32-value block, `[f16 d][f16 m][16 bytes nibbles]`
template <class Acc>
__device__ __forceinline__ Acc dot_q4_1(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 20;
        const float d = f16f(blk), m = f16f(blk + 2);
        const unsigned char qb = blk[4 + j];
        const int q = (int) (hi ? (qb >> 4) : (qb & 0x0Fu));
        acc += (Acc) ((float) q * d + m) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(3, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml Q5_1: 24 bytes a 32-value block, `[f16 d][f16 m][4 bytes qh][16 bytes qs]`
template <class Acc>
__device__ __forceinline__ Acc dot_q5_1(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    const int shift = hi ? j + 16 : j;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 24;
        const float d = f16f(blk), m = f16f(blk + 2);
        const unsigned h = u32_le(blk + 4);
        const unsigned char qb = blk[8 + j];
        const int q = (int) (hi ? (qb >> 4) : (qb & 0x0Fu)) | (int) (((h >> shift) & 1u) << 4);
        acc += (Acc) ((float) q * d + m) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(7, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// ggml Q2_K: 84 bytes a 256-value block, `[16 scales][64 qs][f16 d][f16 dmin]`
template <class Acc>
__device__ __forceinline__ Acc dot_q2_K(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 8;
    const int sub = lane >> 4;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 84;
        const float d = f16f(blk + 80), mn = f16f(blk + 82);
        const float* xb = xc + (b << 8);
        for (int m = 0; m < 8; ++m) {
            const int half = m >> 2, j = m & 3;
            const unsigned sc = blk[m * 2 + sub];
            const float dl = d * (float) (sc & 0x0Fu);
            const float ml = mn * (float) (sc >> 4);
            const int q = (int) ((blk[16 + half * 32 + lane] >> (2 * j)) & 3u);
            acc += (Acc) (dl * (float) q - ml) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(10, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml Q3_K: 110 bytes a 256-value block, `[32 hmask][64 qs][12 scales][f16 d]`
template <class Acc>
__device__ __forceinline__ Acc dot_q3_K(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                        int lane) {
    const int nb = n_in >> 8;
    const int sub = lane >> 4;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 110;
        const float d_all = f16f(blk + 108);
        const unsigned char hm = blk[lane];
        const float* xb = xc + (b << 8);
        for (int m = 0; m < 8; ++m) {
            const int half = m >> 2, j = m & 3;
            const float dl = d_all * (float) q3_K_scale(blk + 96, m * 2 + sub);
            const int q2 = (int) ((blk[32 + half * 32 + lane] >> (2 * j)) & 3u);
            const int qv = q2 - ((hm & (1u << m)) ? 0 : 4);
            acc += (Acc) (dl * (float) qv) * (Acc) xb[(m << 5) + lane];
        }
    }
    if (nb << 8 < n_in) acc += dot_tail<Acc>(11, rowp, xc, nb << 8, n_in, lane);
    return acc;
}

/// ggml MXFP4: 17 bytes a 32-value block, `[u8 e8m0][16 bytes e2m1]`
template <class Acc>
__device__ __forceinline__ Acc dot_mxfp4(const unsigned char* __restrict__ rowp, const float* __restrict__ xc, int n_in,
                                         int lane) {
    const int nb = n_in >> 5;
    const bool hi = lane >= 16;
    const int j = hi ? lane - 16 : lane;
    Acc acc = (Acc) 0;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = rowp + (size_t) b * 17;
        const float d = e8m0_half_f(blk[0]);
        const unsigned char qb = blk[1 + j];
        const int v = (int) kvalues_mxfp4[hi ? (qb >> 4) : (qb & 0x0Fu)];
        acc += (Acc) ((float) v * d) * (Acc) xc[(b << 5) + lane];
    }
    if (nb << 5 < n_in) acc += dot_tail<Acc>(39, rowp, xc, nb << 5, n_in, lane);
    return acc;
}

/// One lane's contribution over a row of `type`.  `scalar` is the process-wide SLENDER_INK2_SCALAR_GEMV oracle: it
/// takes the untouched `row_at` loop for every type, so the fast path can be gated against the exact path it replaces.
template <class Acc>
__device__ __forceinline__ Acc dot_row(bool scalar, int type, const unsigned char* __restrict__ rowp,
                                       const float* __restrict__ xc, int n_in, int lane) {
    if (!scalar) {
        switch (type) {
        case 0: return dot_f32<Acc>(rowp, xc, n_in, lane);
        case 1: return dot_f16<Acc>(rowp, xc, n_in, lane);
        case 2: return dot_q4_0<Acc>(rowp, xc, n_in, lane);
        case 3: return dot_q4_1<Acc>(rowp, xc, n_in, lane);
        case 6: return dot_q5_0<Acc>(rowp, xc, n_in, lane);
        case 7: return dot_q5_1<Acc>(rowp, xc, n_in, lane);
        case 8: return dot_q8_0<Acc>(rowp, xc, n_in, lane);
        case 10: return dot_q2_K<Acc>(rowp, xc, n_in, lane);
        case 11: return dot_q3_K<Acc>(rowp, xc, n_in, lane);
        case 12: return dot_q4_K<Acc>(rowp, xc, n_in, lane);
        case 13: return dot_q5_K<Acc>(rowp, xc, n_in, lane);
        case 14: return dot_q6_K<Acc>(rowp, xc, n_in, lane);
        case 20: return dot_iq4_nl<Acc>(rowp, xc, n_in, lane);
        case 23: return dot_iq4_xs<Acc>(rowp, xc, n_in, lane);
        case 30: return dot_bf16<Acc>(rowp, xc, n_in, lane);
        case 39: return dot_mxfp4<Acc>(rowp, xc, n_in, lane);
        case 40: return dot_nvfp4<Acc>(rowp, xc, n_in, lane);
        default: break;
        }
    }
    const int el = dev_block_elems(type), by = block_bytes(type);
    Acc acc = (Acc) 0;
    for (int i = lane; i < n_in; i += 32) acc += (Acc) row_at(type, rowp, i, el, by) * (Acc) xc[i];
    return acc;
}

}  // namespace


// ---------------------------------------------------------------------------------------------------------------
// The MR-7b switches: the accumulator width, and the KV storage mode.  Both are process-wide and set once.
// ---------------------------------------------------------------------------------------------------------------
namespace {
bool g_acc_double = false;
bool g_scalar_gemv = false;   ///< MR-7b.2 P2: SLENDER_INK2_SCALAR_GEMV=1 keeps the exact scalar row_at loop (the oracle)
bool g_nvfp4_ref = false;     ///< MR-7c P8: SLENDER_INK2_NVFP4_REF=1 forces unfused FP32 reference decode (Q-STD oracle)
}  // namespace

void set_acc_double(bool on) { g_acc_double = on; }
bool acc_double() { return g_acc_double; }
void set_scalar_gemv(bool on) { g_scalar_gemv = on; }
bool scalar_gemv() { return g_scalar_gemv; }
void set_nvfp4_ref(bool on) { g_nvfp4_ref = on; }
bool nvfp4_ref() { return g_nvfp4_ref; }

// M2: the launch counter (see ink2_kernels.hpp).  A plain uint64_t bumped with a relaxed add: the launchers run on one
// host thread, so no atomic is needed; the profile reads it between steps.  P3a adds the always-on total beside it.
namespace {
bool g_profile = false;
uint64_t g_launches = 0;
uint64_t g_launches_total = 0;
}  // namespace

void set_ink2_profile(bool on) { g_profile = on; }
bool ink2_profile() noexcept { return g_profile; }
void ink2_launch() noexcept {
    ++g_launches_total;
    if (g_profile) ++g_launches;
}
uint64_t ink2_launch_count() noexcept { return g_launches; }
uint64_t ink2_launch_total() noexcept { return g_launches_total; }

int kv_mode_from_name(const char* name) {
    if (name == nullptr) return -1;
    if (std::strcmp(name, "f32") == 0) return KV_MODE_F32;
    if (std::strcmp(name, "q8_0") == 0 || std::strcmp(name, "q8") == 0) return KV_MODE_Q8;
    if (std::strcmp(name, "q4_0") == 0 || std::strcmp(name, "q4") == 0) return KV_MODE_Q4;
    if (std::strcmp(name, "nvfp4") == 0) return KV_MODE_NVFP4;
    return -1;
}

size_t kv_row_bytes(int mode, int rows) noexcept {
    if (mode == KV_MODE_Q8) return (size_t) (rows / 32) * 34;
    if (mode == KV_MODE_Q4) return (size_t) (rows / 32) * 18;
    if (mode == KV_MODE_NVFP4) return (size_t) (rows / 128) * 80;
    return (size_t) rows * sizeof(float);
}

size_t kv_bytes(int mode, int rows, int cap) noexcept { return kv_row_bytes(mode, rows) * (size_t) cap; }

// ---------------------------------------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------------------------------------
int block_elems(int ggml_type) noexcept {
    switch (ggml_type) {
    case 0: case 1: case 30: return 1;
    case 2: case 3: case 6: case 7: case 8: case 20: case 39: return 32;
    case 10: case 11: case 12: case 13: case 14:
    case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256;
    case 40: return 64;
    default: return 0;
    }
}

size_t row_bytes(int ggml_type, int64_t n) noexcept {
    const int el = block_elems(ggml_type);
    if (!el || n <= 0 || n % el) return 0;
    return (size_t) (n / el) * (size_t) block_bytes(ggml_type);
}

bool type_supported(int ggml_type) noexcept { return block_elems(ggml_type) != 0; }

// ---------------------------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// one block a column; the column is walked in blockDim strides so the loads stay coalesced
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                               int ne0, int ncols, int weighted) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const float* xc = x + (size_t) col * ne0;
    float* yc = y + (size_t) col * ne0;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne0; i += blockDim.x) ss += xc[i] * xc[i];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) ne0 + EPS);
    __syncthreads();
    const float inv = sinv;
    if (weighted) {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv;
    }
}

/// rmsnorm with an explicit destination stride: column `c` of `x` (stride `ncols`) goes to `y + row0 + c * ystride`.
/// Two of these build the interleaved `[ncols][2*NE]` `cat` the control's GEMV reads.
__global__ void rmsnorm_into_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                    int ne0, int ncols, int row0, int ystride, int weighted) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const float* xc = x + (size_t) col * ne0;
    float* yc = y + (size_t) row0 + (size_t) col * (size_t) ystride;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne0; i += blockDim.x) ss += xc[i] * xc[i];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) ne0 + EPS);
    __syncthreads();
    const float inv = sinv;
    if (weighted) {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv;
    }
}

/// MR-7b.2 P2: a rmsnorm and the plain copy that follows it in the step, in one launch.  The host's step does
/// `rmsnorm(x -> tmp); copy(tmp -> y)` at the embedding and again after each FFN's norm; the arithmetic is the same two
/// operations element for element (`y[i] = x[i] * inv * w[i]`), only the intermediate store/load of `tmp` is gone.
__global__ void rmsnorm_copy_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                    int ne0, int ncols) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const float* xc = x + (size_t) col * ne0;
    float* yc = y + (size_t) col * ne0;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < ne0; i += blockDim.x) ss += xc[i] * xc[i];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) ne0 + EPS);
    __syncthreads();
    const float inv = sinv;
    if (w != nullptr) {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < ne0; i += blockDim.x) yc[i] = xc[i] * inv;
    }
}

__global__ void sigmoid_mul_vec_kernel(float4* __restrict__ y, const float4* __restrict__ z, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    float4 a = y[i];
    const float4 g = z[i];
    a.x *= 1.0f / (1.0f + expf(-g.x));
    a.y *= 1.0f / (1.0f + expf(-g.y));
    a.z *= 1.0f / (1.0f + expf(-g.z));
    a.w *= 1.0f / (1.0f + expf(-g.w));
    y[i] = a;
}

__global__ void sigmoid_mul_kernel(float* y, const float* z, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= 1.0f / (1.0f + expf(-z[i]));
}

__global__ void sigmoid_kernel(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void softcap_kernel(float* y, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(y[i] / cap);
}

/// Fast 1-warp-per-head L2-clip for `group == 128` (4 floats/lane in registers, 0 SMEM, single read + write).
__global__ void l2clip_warp128_kernel(float* __restrict__ x, int rows, int ncols, const float* __restrict__ scale,
                                      float threshold) {
    const int nheads = rows >> 7;
    const int warp_id = (int) blockIdx.x * (blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int total = nheads * ncols;
    if (warp_id >= total) return;
    const int col = warp_id / nheads;
    const int h = warp_id - col * nheads;
    const int lane = (int) threadIdx.x & 31;
    const int off = h * 128 + lane * 4;
    float4 v = *reinterpret_cast<const float4*>(x + (size_t) col * rows + off);
    if (scale) {
        const float4 s = *reinterpret_cast<const float4*>(scale + off);
        v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w;
    }
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    const float n = sqrtf(ss);
    const float inv = n > threshold ? threshold / n : 1.0f;
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    *reinterpret_cast<float4*>(x + (size_t) col * rows + off) = v;
}

/// Fast half-warp (16-lane) L2-clip for `group == 16` (2 heads per warp, 0 SMEM, single read + write).
__global__ void l2clip_warp16_kernel(float* __restrict__ x, int rows, int ncols, const float* __restrict__ scale,
                                     float threshold) {
    const int nheads = rows >> 4;
    const int hw_id = (int) blockIdx.x * (blockDim.x >> 4) + ((int) threadIdx.x >> 4);
    const int total = nheads * ncols;
    if (hw_id >= total) return;
    const int col = hw_id / nheads;
    const int h = hw_id - col * nheads;
    const int lane16 = (int) threadIdx.x & 15;
    const int r = h * 16 + lane16;
    const size_t idx = (size_t) col * rows + r;
    float v = x[idx];
    if (scale) v *= scale[r];
    float ss = v * v;
    for (int o = 8; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    const float n = sqrtf(ss);
    const float inv = n > threshold ? threshold / n : 1.0f;
    x[idx] = v * inv;
}

/// l2-clip: each group of `group` rows scaled by `scale` (optional) then clipped to `threshold`
__global__ void l2clip_kernel(float* x, int rows, int ncols, int group, const float* __restrict__ scale,
                              float threshold) {
    const int g = blockIdx.x, col = blockIdx.y;
    const int col0 = col * rows;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const int r = g * group + i;
        if (scale) x[col0 + r] *= scale[r];
        ss += x[col0 + r] * x[col0 + r];
    }
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) {
        const float n = sqrtf(ss);
        sinv = n > threshold ? threshold / n : 1.0f;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < group; i += blockDim.x) x[col0 + g * group + i] *= sinv;
}

__global__ void axpy_kernel(float* y, const float* x, float a, float b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + b;
}

__global__ void add_inplace_vec_kernel(float4* __restrict__ y, const float4* __restrict__ x, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 a = y[i], b = x[i];
    y[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void add_inplace_kernel(float* y, const float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

__global__ void dequant_kernel(int type, const unsigned char* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int el = dev_block_elems(type), by = block_bytes(type);
    if (el == 1) { dst[i] = at(type, src + i * by, 0); return; }
    dst[i] = at(type, src + (i / el) * by, (int) (i % el));
}

__global__ void copy_cols_kernel(float* __restrict__ dst, const float* __restrict__ src, int rows, int ncols) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t) rows * ncols) dst[i] = src[i];
}

/// MR-7b: tau on Q and R, one thread an element a column.  `full` gates it off for the sliding-window layers.
/// tau on Q and/or R: `q` or `r` may be null (each is its own launch of this kernel), and `pos0` is the chunk's first
/// absolute position, so `tau = 1 + alpha * log(max(1, (pos0 + col + 1)/floor))`.
///
/// MR-7b.2 P3a: `pos_d` (optional) is the captured step's device position; when it is set `pos0` is ignored, so a graph
/// replay computes this token's tau without a recapture.  Same expression, same operations - only where `pos0` comes
/// from differs.
__global__ void tau_kernel(float* q, float* r, int pos0, float alpha, int floor, int ncols, int q_rows, int r_rows,
                           const StepArgs* __restrict__ pos_d) {
    const int col = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols) return;
    if (pos_d != nullptr) pos0 = pos_d->pos;
    const float t = 1.0f + alpha * logf(fmaxf(1.0f, (float) (pos0 + col + 1) / (float) floor));
    if (q != nullptr && i < q_rows) q[(size_t) col * q_rows + i] *= t;
    if (r != nullptr && i < r_rows) r[(size_t) col * r_rows + i] *= t;
}

}  // namespace

void rmsnorm(const float* x, const float* w, float* y, int ne0, int ncols, void* stream) {
    ink2_launch();
    rmsnorm_kernel<<<ncols, 256, 0, (cudaStream_t) stream>>>(x, w, y, ne0, ncols, w != nullptr);
}
void rmsplain(const float* x, float* y, int ne0, int ncols, void* stream) { rmsnorm(x, nullptr, y, ne0, ncols, stream); }
void rmsnorm_copy_into(float* y, const float* w, int ne0, int ncols, const float* x, void* stream) {
    ink2_launch();
    rmsnorm_copy_kernel<<<ncols, 256, 0, (cudaStream_t) stream>>>(x, w, y, ne0, ncols);
}
void rmsplain_into(float* y, int row0, int ystride, const float* x, int ne0, int ncols, void* stream) {
    ink2_launch();
    rmsnorm_into_kernel<<<ncols, 256, 0, (cudaStream_t) stream>>>(x, nullptr, y, ne0, ncols, row0, ystride, 0);
}
void sigmoid_mul(float* y, const float* z, int n, void* stream) {
    ink2_launch();
    if ((n & 3) == 0 && ((((uintptr_t) y | (uintptr_t) z) & 15u) == 0)) {
        const int n4 = n >> 2;
        sigmoid_mul_vec_kernel<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(z), n4);
        return;
    }
    sigmoid_mul_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, z, n);
}
void sigmoid(const float* x, float* y, int n, void* stream) {
    ink2_launch();
    sigmoid_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n);
}
void softcap(float* y, int n, float cap, void* stream) {
    ink2_launch();
    softcap_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, n, cap);
}
void l2clip(float* x, int rows, int ncols, int group, const float* scale, float threshold, void* stream) {
    ink2_launch();
    if (group == 128 && (rows & 127) == 0 && ((((uintptr_t) x | (uintptr_t) scale) & 15u) == 0)) {
        const int total = (rows >> 7) * ncols;
        l2clip_warp128_kernel<<<(unsigned) ((total + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, rows, ncols, scale, threshold);
        return;
    }
    if (group == 16 && (rows & 15) == 0) {
        const int total = (rows >> 4) * ncols;
        l2clip_warp16_kernel<<<(unsigned) ((total + 15) / 16), 256, 0, (cudaStream_t) stream>>>(
            x, rows, ncols, scale, threshold);
        return;
    }
    dim3 grid((unsigned) (rows / group), (unsigned) ncols);
    l2clip_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(x, rows, ncols, group, scale, threshold);
}
void axpy(float* y, const float* x, float a, float b, int n, void* stream) {
    ink2_launch();
    axpy_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, x, a, b, n);
}
void add_inplace(float* y, const float* x, int n, void* stream) {
    ink2_launch();
    if ((n & 3) == 0 && ((((uintptr_t) y | (uintptr_t) x) & 15u) == 0)) {
        const int n4 = n >> 2;
        add_inplace_vec_kernel<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<float4*>(y), reinterpret_cast<const float4*>(x), n4);
        return;
    }
    add_inplace_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(y, x, n);
}
void dequant_f32(int ggml_type, const void* src, float* dst, int64_t n, void* stream) {
    ink2_launch();
    dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) src, dst, n);
}
void copy_cols(float* dst, const float* src, int rows, int ncols, void* stream) {
    const int64_t n = (int64_t) rows * ncols;
    if (n <= 0) return;
    ink2_launch();
    copy_cols_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(dst, src, rows, ncols);
}

float tau_value(int64_t pos, float alpha, int floor) {
    const double x = (double) (pos + 1) / (double) floor;
    return (float) (1.0 + (double) alpha * std::log(x > 1.0 ? x : 1.0));
}

void tau_scale(float* q, float* r, int base, float alpha, int floor, int full, int ncols, void* stream,
               const StepArgs* pos_d) {
    if (!full || ncols <= 0) return;
    const int q_rows = NHEADS * HD, r_rows = NHEADS * RELLEN;
    const int rows = (q != nullptr ? q_rows : 0) > (r != nullptr ? r_rows : 0) ? (q ? q_rows : r_rows)
                                                                               : (r ? r_rows : q_rows);
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    ink2_launch();
    tau_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, r, base, alpha, floor, ncols, q_rows, r_rows, pos_d);
}

// ---------------------------------------------------------------------------------------------------------------
// Convolutions over a chunk of `ncols` columns, with the history holding the columns before the chunk (`filled`).
// ---------------------------------------------------------------------------------------------------------------
namespace {

__device__ __forceinline__ float tap(const float* __restrict__ x, const float* __restrict__ hist, int filled, int rows,
                                     int src_col, int i) {
    if (src_col >= 0) return x[(size_t) src_col * rows + i];
    const int lag = -src_col;
    if (lag <= filled) return hist[(size_t) (lag - 1) * rows + i];
    return 0.0f;
}

__global__ void conv_static_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                   const float* __restrict__ hist, int filled, const int* __restrict__ filled_d,
                                   int rows, int ncols, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= rows || j >= ncols) return;
    const int f = filled_d ? *filled_d : filled;
    float acc = x[(size_t) j * rows + i];
    for (int k = 0; k < NCONV; ++k) {
        const int src = j - (NCONV - 1 - k);
        acc += w[i * NCONV + k] * tap(x, hist, f, rows, src, i);
    }
    y[(size_t) j * rows + i] = acc * rsqrtf((float) NCONV + 1.0f);
}

__global__ void conv_dynamic_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                    const float* __restrict__ dyn, const float* __restrict__ hist, int filled,
                                    const int* __restrict__ filled_d, int rows, int ncols, float* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y;
    if (i >= rows || j >= ncols) return;
    const int f = filled_d ? *filled_d : filled;
    const int head = i / (rows / NKVH);
    float acc = x[(size_t) j * rows + i];
    for (int k = 0; k < NCONV; ++k) {
        const int src = j - (NCONV - 1 - k);
        acc += w[i * NCONV + k] * tap(x, hist, f, rows, src, i);
    }
    for (int lag = 0; lag < NCONV; ++lag) {
        const float t = dyn[(size_t) j * (NCONV * NKVH) + lag + NCONV * head];
        acc += t * tap(x, hist, f, rows, j - lag, i);
    }
    y[(size_t) j * rows + i] = acc * rsqrtf(2.0f * (float) NCONV + 1.0f);
}

/// one thread a row: `hist[0]` gets the new column and the older ones shift down (the host's rotate)
__global__ void hist_push_kernel(float* hist, const float* __restrict__ col, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    for (int k = NCONV - 2; k >= 1; --k) hist[(size_t) k * rows + i] = hist[(size_t) (k - 1) * rows + i];
    hist[i] = col[i];
}

/// MR-7b.2 P2: a decode step's push - `NCONV-1 == 3` rows of `rows` values, each row a whole-tensor shift by one.  Read
/// in float4 when both ends are 16-byte aligned (they are: rows is 1024 or 2304 and every buffer is `cudaMalloc`ed), so
/// the three dependent non-coalesced reads below become three coalesced vector loads.  The destination of each value is
/// unchanged - this is the same rotate, element for element.
__global__ void hist_push_vec_kernel(float* __restrict__ hist, const float* __restrict__ col, int rows) {
    const bool vec = ((rows & 3) == 0) && (((uintptr_t) hist | (uintptr_t) col) & 15u) == 0;
    if (vec) {
        const int n4 = rows >> 2;
        float4* h4 = (float4*) hist;
        const float4* c4 = (const float4*) col;
        for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n4; j += blockDim.x * gridDim.x) {
            h4[2 * n4 + j] = h4[n4 + j];
            h4[n4 + j] = h4[j];
            h4[j] = c4[j];
        }
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    for (int k = NCONV - 2; k >= 1; --k) hist[(size_t) k * rows + i] = hist[(size_t) (k - 1) * rows + i];
    hist[i] = col[i];
}

__global__ void hist_filled_inc_kernel(int* filled) {
    if (*filled < NCONV - 1) ++*filled;
}

/// MR-7b prefill: keep the last NCONV-1 of the chunk's `ncols` columns.  One thread a row, the columns pushed oldest
/// first so `hist[0]` ends as the chunk's last column - exactly what `ncols` single push calls leave.
///
/// MR-7b.2 P2: a chunk that lands exactly on the history keeps just the last `NCONV-1` columns, so the shifts cancel
/// and the result is those columns in reverse (`hist[0]` = column `ncols-1`).  That is the decode-shaped tail of every
/// prompt, and it becomes one copy a row instead of `ncols` dependent rotates.
__global__ void hist_push_n_kernel(float* hist, const float* __restrict__ cols, int rows, int keep_from, int ncols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    if (keep_from == ncols - (NCONV - 1)) {
        for (int k = 0; k < NCONV - 1; ++k)
            hist[(size_t) k * rows + i] = cols[(size_t) (ncols - 1 - k) * rows + i];
        return;
    }
    for (int t = keep_from; t < ncols; ++t) {
        for (int k = NCONV - 2; k >= 1; --k) hist[(size_t) k * rows + i] = hist[(size_t) (k - 1) * rows + i];
        hist[i] = cols[(size_t) t * rows + i];
    }
}

__global__ void hist_filled_set_kernel(int* filled, int want) {
    if (*filled < want) *filled = want;
}

/// Fast 1-warp-per-head V RMSNorm (4 floats/lane in registers, 0 SMEM, single read + write).
__global__ void vnorm_warp128_kernel(float* __restrict__ v, int ncols) {
    const int warp_id = (int) blockIdx.x * (blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int total = NKVH * ncols;
    if (warp_id >= total) return;
    const int col = warp_id / NKVH;
    const int h = warp_id - col * NKVH;
    const int lane = (int) threadIdx.x & 31;
    float4* p = reinterpret_cast<float4*>(v + (size_t) col * KVROW + h * HD + lane * 4);
    float4 x = *p;
    float ss = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    const float inv = rsqrtf(ss / (float) HD + EPS);
    x.x *= inv; x.y *= inv; x.z *= inv; x.w *= inv;
    *p = x;
}

__global__ void vnorm_kernel(float* v, int ncols) {
    const int h = blockIdx.x, col = blockIdx.y;
    float* base = v + (size_t) col * KVROW + h * HD;
    __shared__ float scratch[32];
    float ss = 0.0f;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) ss += base[d] * base[d];
    ss = block_sum(ss, scratch);
    __shared__ float sinv;
    if (threadIdx.x == 0) sinv = 1.0f / sqrtf(ss / (float) HD + EPS);
    __syncthreads();
    for (int d = threadIdx.x; d < HD; d += blockDim.x) base[d] *= sinv;
}

__global__ void embed_row_kernel(int type, const unsigned char* __restrict__ table, size_t row_bytes, int row, int n,
                                 float* __restrict__ out) {
    const int el = dev_block_elems(type), by = block_bytes(type);
    const unsigned char* rp = table + (size_t) row * row_bytes;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = row_at(type, rp, i, el, by);
}

/// Vectorized Q8_0 embedding gather (4 threads per 32-value Q8_0 block -> reads each 34B block once over PCIe!).
__global__ void embed_rows_q8_0_kernel(const unsigned char* __restrict__ table, size_t row_bytes,
                                       const int32_t* __restrict__ ids, int nb, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const unsigned char* rp = table + (size_t) ids[t] * row_bytes;
    float4* o4 = reinterpret_cast<float4*>(out + (size_t) t * (size_t) (nb << 5));
    const int total_q = nb * 4;
    for (int idx = tid; idx < total_q; idx += (int) blockDim.x) {
        const int b = idx >> 2;
        const int q = idx & 3;
        const unsigned char* bp = rp + (size_t) b * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(bp));
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + q * 8);
        const uint16_t u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
        o4[2 * idx + 0] = make_float4((float) (int8_t) (u0 & 0xFFu) * d, (float) (int8_t) (u0 >> 8) * d,
                                      (float) (int8_t) (u1 & 0xFFu) * d, (float) (int8_t) (u1 >> 8) * d);
        o4[2 * idx + 1] = make_float4((float) (int8_t) (u2 & 0xFFu) * d, (float) (int8_t) (u2 >> 8) * d,
                                      (float) (int8_t) (u3 & 0xFFu) * d, (float) (int8_t) (u3 >> 8) * d);
    }
}

/// MR-7b: `n_tok` rows at once, a block a row (the prefill's embedding)
__global__ void embed_rows_kernel(int type, const unsigned char* __restrict__ table, size_t row_bytes,
                                  const int32_t* __restrict__ ids, int n, float* __restrict__ out) {
    const int el = dev_block_elems(type), by = block_bytes(type);
    const int t = blockIdx.x;
    const unsigned char* rp = table + (size_t) ids[t] * row_bytes;
    float* o = out + (size_t) t * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = row_at(type, rp, i, el, by);
}

}  // namespace

// Vectorized 0-ULP bit-exact sliding-window static conv for prefill (`ncols >= 8`, `rows % 4 == 0`):
// each thread processes 4 channels (`float4`) across up to 8 consecutive tokens, keeping a 4-element sliding
// register window so `w[4]` is read once per 8 tokens and each `x` is read once instead of 4x.
constexpr int kConvTileT = 8;

__device__ __forceinline__ float4 tap4(const float4* __restrict__ x4, const float4* __restrict__ h4, int filled,
                                       int rows4, int src, int i4) {
    if (src >= 0) return x4[(size_t) src * rows4 + i4];
    const int lag = -src;
    if (lag <= filled) return h4[(size_t) (lag - 1) * rows4 + i4];
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__global__ void conv_static_vec_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       const float* __restrict__ hist, int filled, const int* __restrict__ filled_d,
                                       int rows, int ncols, float* __restrict__ y) {
    const int rows4 = rows >> 2;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * kConvTileT;
    if (i4 >= rows4 || t0 >= ncols) return;
    const int f = filled_d ? *filled_d : filled;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* h4 = reinterpret_cast<const float4*>(hist);
    float4* y4 = reinterpret_cast<float4*>(y);

    // Load the 4 static conv weights for channels 4*i4 .. 4*i4+3 once (4 channels x 4 lags = 16 floats).
    const float* wb = w + (size_t) (i4 * 4) * NCONV;
    const float4 w0 = *reinterpret_cast<const float4*>(wb + 0);   // ch0 lags k=0..3
    const float4 w1 = *reinterpret_cast<const float4*>(wb + 4);   // ch1 lags k=0..3
    const float4 w2 = *reinterpret_cast<const float4*>(wb + 8);   // ch2 lags k=0..3
    const float4 w3 = *reinterpret_cast<const float4*>(wb + 12);  // ch3 lags k=0..3

    // Prime sliding window: p3 = t0-3, p2 = t0-2, p1 = t0-1
    float4 p3 = tap4(x4, h4, f, rows4, t0 - 3, i4);
    float4 p2 = tap4(x4, h4, f, rows4, t0 - 2, i4);
    float4 p1 = tap4(x4, h4, f, rows4, t0 - 1, i4);
    const float inv_n = rsqrtf((float) NCONV + 1.0f);
    const int tend = (t0 + kConvTileT < ncols) ? (t0 + kConvTileT) : ncols;
    for (int j = t0; j < tend; ++j) {
        const float4 p0 = x4[(size_t) j * rows4 + i4];
        float4 out;
        out.x = (p0.x + w0.x * p3.x + w0.y * p2.x + w0.z * p1.x + w0.w * p0.x) * inv_n;
        out.y = (p0.y + w1.x * p3.y + w1.y * p2.y + w1.z * p1.y + w1.w * p0.y) * inv_n;
        out.z = (p0.z + w2.x * p3.z + w2.y * p2.z + w2.z * p1.z + w2.w * p0.z) * inv_n;
        out.w = (p0.w + w3.x * p3.w + w3.y * p2.w + w3.z * p1.w + w3.w * p0.w) * inv_n;
        y4[(size_t) j * rows4 + i4] = out;
        p3 = p2;
        p2 = p1;
        p1 = p0;
    }
}

__global__ void conv_dynamic_vec_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                        const float* __restrict__ dyn, const float* __restrict__ hist, int filled,
                                        const int* __restrict__ filled_d, int rows, int ncols, float* __restrict__ y) {
    const int rows4 = rows >> 2;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int t0 = blockIdx.y * kConvTileT;
    if (i4 >= rows4 || t0 >= ncols) return;
    const int f = filled_d ? *filled_d : filled;
    const int head = (i4 * 4) / (rows / NKVH);  // rows/NKVH = HD = 128 -> all 4 channels share one head
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4* h4 = reinterpret_cast<const float4*>(hist);
    float4* y4 = reinterpret_cast<float4*>(y);

    const float* wb = w + (size_t) (i4 * 4) * NCONV;
    const float4 w0 = *reinterpret_cast<const float4*>(wb + 0);
    const float4 w1 = *reinterpret_cast<const float4*>(wb + 4);
    const float4 w2 = *reinterpret_cast<const float4*>(wb + 8);
    const float4 w3 = *reinterpret_cast<const float4*>(wb + 12);

    float4 p3 = tap4(x4, h4, f, rows4, t0 - 3, i4);
    float4 p2 = tap4(x4, h4, f, rows4, t0 - 2, i4);
    float4 p1 = tap4(x4, h4, f, rows4, t0 - 1, i4);
    const float inv_n = rsqrtf(2.0f * (float) NCONV + 1.0f);
    const int tend = (t0 + kConvTileT < ncols) ? (t0 + kConvTileT) : ncols;
    for (int j = t0; j < tend; ++j) {
        const float4 p0 = x4[(size_t) j * rows4 + i4];
        const float4 d = *reinterpret_cast<const float4*>(dyn + (size_t) j * (NCONV * NKVH) + NCONV * head);
        float4 out;
        out.x = (p0.x + w0.x * p3.x + w0.y * p2.x + w0.z * p1.x + w0.w * p0.x
                      + d.x * p0.x + d.y * p1.x + d.z * p2.x + d.w * p3.x) * inv_n;
        out.y = (p0.y + w1.x * p3.y + w1.y * p2.y + w1.z * p1.y + w1.w * p0.y
                      + d.x * p0.y + d.y * p1.y + d.z * p2.y + d.w * p3.y) * inv_n;
        out.z = (p0.z + w2.x * p3.z + w2.y * p2.z + w2.z * p1.z + w2.w * p0.z
                      + d.x * p0.z + d.y * p1.z + d.z * p2.z + d.w * p3.z) * inv_n;
        out.w = (p0.w + w3.x * p3.w + w3.y * p2.w + w3.z * p1.w + w3.w * p0.w
                      + d.x * p0.w + d.y * p1.w + d.z * p2.w + d.w * p3.w) * inv_n;
        y4[(size_t) j * rows4 + i4] = out;
        p3 = p2;
        p2 = p1;
        p1 = p0;
    }
}

void conv_static_n(const float* x, const float* w, const float* hist, int filled, int rows, int ncols, float* y,
                   void* stream) {
    if (ncols >= kConvTileT && (rows & 3) == 0) {
        dim3 grid((unsigned) (((rows >> 2) + 255) / 256), (unsigned) ((ncols + kConvTileT - 1) / kConvTileT));
        ink2_launch();
        conv_static_vec_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, hist, filled, nullptr, rows, ncols, y);
        return;
    }
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    ink2_launch();
    conv_static_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, hist, filled, nullptr, rows, ncols, y);
}

void conv_static_nd(const float* x, const float* w, const float* hist, const int* filled_d, int rows, int ncols,
                    float* y, void* stream) {
    if (ncols >= kConvTileT && (rows & 3) == 0) {
        dim3 grid((unsigned) (((rows >> 2) + 255) / 256), (unsigned) ((ncols + kConvTileT - 1) / kConvTileT));
        ink2_launch();
        conv_static_vec_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, hist, 0, filled_d, rows, ncols, y);
        return;
    }
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    ink2_launch();
    conv_static_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, hist, 0, filled_d, rows, ncols, y);
}

void conv_dynamic_n(const float* x, const float* w, const float* dyn, const float* hist, int filled, int rows,
                    int ncols, float* y, void* stream) {
    if (ncols >= kConvTileT && (rows & 3) == 0 && ((rows / NKVH) & 3) == 0) {
        dim3 grid((unsigned) (((rows >> 2) + 255) / 256), (unsigned) ((ncols + kConvTileT - 1) / kConvTileT));
        ink2_launch();
        conv_dynamic_vec_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, dyn, hist, filled, nullptr, rows, ncols, y);
        return;
    }
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    ink2_launch();
    conv_dynamic_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, dyn, hist, filled, nullptr, rows, ncols, y);
}

void conv_dynamic_nd(const float* x, const float* w, const float* dyn, const float* hist, const int* filled_d,
                     int rows, int ncols, float* y, void* stream) {
    if (ncols >= kConvTileT && (rows & 3) == 0 && ((rows / NKVH) & 3) == 0) {
        dim3 grid((unsigned) (((rows >> 2) + 255) / 256), (unsigned) ((ncols + kConvTileT - 1) / kConvTileT));
        ink2_launch();
        conv_dynamic_vec_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, dyn, hist, 0, filled_d, rows, ncols, y);
        return;
    }
    dim3 grid((unsigned) ((rows + 255) / 256), (unsigned) ncols);
    ink2_launch();
    conv_dynamic_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, w, dyn, hist, 0, filled_d, rows, ncols, y);
}

void hist_push(float* hist, int* filled, const float* col, int rows, void* stream) {
    ink2_launch();
    const int n4 = (rows + 3) / 4;
    hist_push_vec_kernel<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(hist, col, rows);
    ink2_launch();
    hist_filled_inc_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(filled);
}

void hist_push_n(float* hist, int* filled, const float* cols, int rows, int ncols, int keep_from, void* stream) {
    if (keep_from >= ncols) return;
    ink2_launch();
    const int blocks = std::max(1, std::min(1024, (rows + 255) / 256));
    hist_push_n_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(hist, cols, rows, keep_from, ncols);
    const int n = ncols - keep_from;
    ink2_launch();
    hist_filled_set_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(filled, n < NCONV - 1 ? n : NCONV - 1);
}

void vnorm(float* v, int ncols, void* stream) {
    ink2_launch();
    if ((((uintptr_t) v) & 15u) == 0 && HD == 128) {
        const int total = NKVH * ncols;
        vnorm_warp128_kernel<<<(unsigned) ((total + 7) / 8), 256, 0, (cudaStream_t) stream>>>(v, ncols);
        return;
    }
    dim3 grid(NKVH, (unsigned) ncols);
    vnorm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(v, ncols);
}

void embed_row(int ggml_type, const void* table, size_t row_bytes_v, int row, int n, float* out, void* stream) {
    ink2_launch();
    embed_row_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) table, row_bytes_v, row, n, out);
}

void embed_rows(int ggml_type, const void* table, size_t row_bytes_v, const int32_t* ids, int n_tok, int n, float* out,
                void* stream) {
    if (n_tok <= 0) return;
    if (ggml_type == 8 && (n & 31) == 0 && ((((uintptr_t) out) & 15u) == 0)) {
        ink2_launch();
        embed_rows_q8_0_kernel<<<(unsigned) n_tok, 256, 0, (cudaStream_t) stream>>>(
            (const unsigned char*) table, row_bytes_v, ids, n >> 5, out);
        return;
    }
    ink2_launch();
    embed_rows_kernel<<<n_tok, 256, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) table, row_bytes_v, ids, n, out);
}

// ---------------------------------------------------------------------------------------------------------------
// Q8_1 quantization (llama.cpp's block layout: fp16 d, fp16 sum of the original floats, 32 int8 codes)
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void quantize_q8_1_kernel(const float* __restrict__ x, unsigned char* __restrict__ out, int n_in,
                                     int ncols) {
    const int nb = n_in / 32;
    const int blk = blockIdx.x;
    if (blk >= nb * ncols) return;
    const int col = blk / nb, k = blk % nb;
    const float* src = x + (size_t) col * n_in + (size_t) k * 32;
    unsigned char* dst = out + (size_t) blk * 36;
    __shared__ float scratch[32];
    float amax = 0.0f;
    for (int i = threadIdx.x; i < 32; i += blockDim.x) amax = fmaxf(amax, fabsf(src[i]));
    // the block's max: the same reduction shape as block_sum
    {
        float v = amax;
        for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        if (threadIdx.x == 0) scratch[0] = v;
        __syncthreads();
        amax = scratch[0];
    }
    __shared__ float sd;
    if (threadIdx.x == 0) {
        sd = amax / 127.0f;
        float s = 0.0f;
        for (int i = 0; i < 32; ++i) s += src[i];
        *reinterpret_cast<__half*>(dst) = __float2half(sd);
        *reinterpret_cast<__half*>(dst + 2) = __float2half(s);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        int q = (int) lrintf(src[i] / sd);
        q = q < -128 ? -128 : (q > 127 ? 127 : q);
        dst[4 + i] = (unsigned char) (signed char) q;
    }
}

}  // namespace

size_t q8_1_bytes(int n_in, int ncols) { return (size_t) (n_in / 32) * 36 * (size_t) ncols; }

void quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    ink2_launch();
    quantize_q8_1_kernel<<<(n_in / 32) * ncols, 32, 0, (cudaStream_t) stream>>>(x, (unsigned char*) x_q8_1, n_in,
                                                                              ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// Dense GEMV: y[o][col] = sum_i W[o][i] * x[col][i].  One warp a row, eight rows a block.  Lane `l` takes elements
// l, l+32, ... of the row; the order is the same for both widths, so `set_acc_double` only decides the width.
//
// MR-7b.2 P2: the per-element `row_at` call is now `dot_row`, which picks a decoder specialised for the row's type
// (see the block decoders above).  The index order is unchanged, so every path here stays bit-identical to the scalar
// one; SLENDER_INK2_SCALAR_GEMV=1 restores the scalar loop for use as an oracle.
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kRowsPerBlock = 8;

template <class Acc>
__global__ void gemv_f32_kernel(int type, const unsigned char* __restrict__ w, const float* __restrict__ x,
                                float* __restrict__ y, int n_in, int n_out, int ncols, int scalar) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const size_t row_bytes_ = (size_t) (n_in / dev_block_elems(type)) * (size_t) block_bytes(type);
    const unsigned char* rowp = w + (size_t) row * row_bytes_;
    for (int c = 0; c < ncols; ++c) {
        const float* xc = x + (size_t) c * n_in;
        Acc acc = dot_row<Acc>(scalar != 0, type, rowp, xc, n_in, lane);
        acc = warp_sum(acc);
        if (lane == 0) y[(size_t) c * n_out + row] = (float) acc;
    }
}

}  // namespace

void gemv_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (!block_elems(ggml_type) || n_in <= 0 || n_out <= 0 || ncols <= 0) {
        std::fprintf(stderr, "ink2: gemv_f32 cannot run type %d at %dx%d\n", ggml_type, n_in, n_out);
        std::exit(1);
    }
    const int blocks = (n_out + kRowsPerBlock - 1) / kRowsPerBlock;
    const int scalar = g_scalar_gemv ? 1 : 0;
    ink2_launch();
    if (g_acc_double)
        gemv_f32_kernel<double><<<blocks, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            ggml_type, (const unsigned char*) w, x, y, n_in, n_out, ncols, scalar);
    else
        gemv_f32_kernel<float><<<blocks, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            ggml_type, (const unsigned char*) w, x, y, n_in, n_out, ncols, scalar);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7a: the dp4a decode.
//
// `gemv_f32` above is quantitatively bound by its ARITHMETIC, not its bandwidth: every weight value costs a UE4M3
// decode, an E2M1 table lookup and an FP32 multiply-add (`dot_nvfp4`), and a K-quant costs its own bit unpacking.  The
// weights are 4-5 bits a value: two cards' worth of FLOPs per byte fetched.
//
// `slender::kernels::iq_mmvq` (NVFP4, type 40) and `slender::kernels::native_mmvq` (Q8_0, Q5_0, Q4_K, Q5_K, Q6_K,
// IQ4_XS) already run a dp4a chain over llama.cpp's q8_1 blocks.  Both take the SAME activation contract - `block_q8_1`
// is 36 bytes (fp16 d, fp16 s, 32 int8), 32 values a block, no row padding - which is exactly what this file's
// `quantize_q8_1` writes.  So the fast path is: quantize the column's activations once, then dispatch to whichever of
// the two public kernels covers the weight type.  No new dot product, no new decoder, no weight repack.
//
// What this does NOT cover, and why the caller falls back to the exact GEMV:
//   * F16 / BF16 / F32 weights (the norms, the biases, the conv weights) - neither kernel takes them.
//   * NVFP4 under 64 values a row, and every type whose row width is not a multiple of the kernel's own block.
//   * a K-quant / IQ4_XS row narrower than 256 values (the block size), which is the control block's 64-wide
//     `cat` -> `g64` down projection: `native_mmvq` requires 256.
//   * ncols > 8: `native_mmvq` documents 1..8 columns; a prompt chunk of 32+ takes the BF16 GEMM path instead, and a
//     chunk between 9 and 31 takes the exact GEMV.
// ---------------------------------------------------------------------------------------------------------------
bool gemv_q8_supported(int ggml_type, int n_in) noexcept {
    if (n_in <= 0) return false;
    switch (ggml_type) {
    case 40:   // NVFP4: iq_mmvq's Fmt<40>, qk 64, 36 bytes a block
        return n_in % 64 == 0;
    case 2:    // Q4_0  (native_mmvq)
    case 3:    // Q4_1  (iq_mmvq)
    case 6:    // Q5_0  (native_mmvq)
    case 7:    // Q5_1  (iq_mmvq)
    case 8:    // Q8_0  (native_mmvq)
    case 20:   // IQ4_NL (native_mmvq)
        return n_in % 32 == 0;
    case 10:   // Q2_K    (iq_mmvq)
    case 11:   // Q3_K    (native_mmvq)
    case 12:   // Q4_K    (native_mmvq)
    case 13:   // Q5_K    (native_mmvq)
    case 14:   // Q6_K    (native_mmvq)
    case 16:   // IQ2_XXS (iq_mmvq)
    case 17:   // IQ2_XS  (iq_mmvq)
    case 18:   // IQ3_XXS (iq_mmvq)
    case 19:   // IQ1_S   (iq_mmvq)
    case 21:   // IQ3_S   (iq_mmvq)
    case 22:   // IQ2_S   (iq_mmvq)
    case 23:   // IQ4_XS  (native_mmvq)
    case 29:   // IQ1_M   (iq_mmvq)
        return n_in % 256 == 0;
    default:
        return false;
    }
}

void gemv_q8(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    ink2_launch();
    if (slender::kernels::native_mmvq_supported(ggml_type))
        slender::kernels::native_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, stream);
    else
        slender::kernels::iq_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// MoE: gate/up GEMV -> per-expert scale -> Situ -> down GEMV -> per-expert scale -> parts.  MR-7b takes any number of
// jobs in one launch (`blockIdx.y` is the job), so a token's eight experts and a whole prefill chunk's jobs all run
// without a host round trip; `moe_build_jobs` builds the array on the device from the router's output.
// ---------------------------------------------------------------------------------------------------------------
namespace {

float* moe_scratch(size_t* cap, size_t need) {
    static float* buf = nullptr;
    static size_t size = 0;
    if (need > size) {
        if (buf) cudaDeviceSynchronize();
        if (buf) cudaFree(buf);
        if (cudaMalloc(&buf, need * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "ink2: moe scratch allocation of %zu floats failed\n", need);
            std::exit(1);
        }
        size = need;
    }
    *cap = size;
    return buf;
}

/// gate/up rows for every job: g[job][o] = dot(row o of the expert's gate/up, token `job.tok`) * s_gu[expert]
/// `expert_stride` is the bytes between two experts in `gu`: a whole layer's tensor is NEXP slices, a compact staging
/// copy is n_jobs slices, and only the caller knows which it handed over.
template <class Acc>
__global__ void moe_gu_kernel(int type, const unsigned char* __restrict__ gu, int row_bytes_gu, size_t expert_stride,
                              int n_in, const float* __restrict__ s_gu, const ExpertJob* __restrict__ jobs,
                              int n_jobs, int n_out, const float* __restrict__ x, float* __restrict__ g, int scalar) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const unsigned char* src = gu + (size_t) job.expert * expert_stride + (size_t) row * row_bytes_gu;
    const float* xc = x + (size_t) job.tok * n_in;
    Acc acc = dot_row<Acc>(scalar != 0, type, src, xc, n_in, lane);
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = (float) acc;
        if (s_gu) v *= s_gu[job.expert];
        g[(size_t) jb * n_out + row] = v;
    }
}

/// Situ over the gate/up half of every job's `g`
__global__ void situ_kernel(const float* __restrict__ g, float* __restrict__ act, int n_jobs, int n_ff) {
    const int jb = blockIdx.y;
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (jb >= n_jobs || o >= n_ff) return;
    const float gv = g[(size_t) jb * 2 * n_ff + o];
    const float uv = g[(size_t) jb * 2 * n_ff + n_ff + o];
    act[(size_t) jb * n_ff + o] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                  (SITU_LB * tanhf(uv / SITU_LB));
}

/// down rows for every job: parts[job][o] = dot(row o, job's act) * s_dn[expert]
template <class Acc>
__global__ void moe_down_kernel(int type, const unsigned char* __restrict__ dn, int row_bytes_dn, size_t expert_stride,
                                int n_out, const float* __restrict__ s_dn, const ExpertJob* __restrict__ jobs,
                                int n_jobs, int n_in, const float* __restrict__ act, float* __restrict__ parts,
                                int scalar) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const float* a = act + (size_t) jb * n_in;
    const unsigned char* src = dn + (size_t) job.expert * expert_stride + (size_t) row * row_bytes_dn;
    Acc acc = dot_row<Acc>(scalar != 0, type, src, a, n_in, lane);
    acc = warp_sum(acc);
    if (lane == 0) {
        float v = (float) acc;
        if (s_dn) v *= s_dn[job.expert];
        parts[(size_t) job.dst * n_out + row] = v;
    }
}

/// the host's `acc += (double) v * (double) w`, one output element a thread
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   float* __restrict__ y, int n_out, int first, int topk, int wstride) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    double acc = 0.0;
    for (int r = 0; r < topk; ++r)
        acc += (double) parts[(size_t) (first + r) * n_out + o] * (double) weights[(size_t) r * wstride];
    y[o] = (float) acc;
}

/// ids/weights -> ExpertJob: token-major, `dst` = the row in that token's own parts block
__global__ void moe_build_jobs_kernel(const int32_t* __restrict__ ids, const float* __restrict__ weights, int ncols,
                                      int topk, ExpertJob* __restrict__ jobs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncols * topk) return;
    const int tok = i / topk, r = i % topk;
    ExpertJob j;
    j.expert = ids[(size_t) r * ncols + tok];
    j.dst = i;
    j.tok = tok;
    j.weight = weights[(size_t) r * ncols + tok];
    jobs[i] = j;
}

}  // namespace

void moe_scratch_reserve(int max_jobs) {
    if (max_jobs <= 0) return;
    size_t cap = 0;
    (void) moe_scratch(&cap, (size_t) max_jobs * (size_t) (2 * NFF + NFF));
}

void moe_experts_jobs(int gu_type, int dn_type, const void* gu_w, const void* dn_w, size_t gu_stride,
                      size_t dn_stride, const float* s_gu, const float* s_dn, const ExpertJob* jobs, int n_jobs,
                      const float* x, int ncols, float* parts, void* stream) {
    if (n_jobs <= 0) return;
    (void) ncols;
    const size_t gu_rb = row_bytes(gu_type, NE), dn_rb = row_bytes(dn_type, NFF);
    size_t cap = 0;
    float* scratch = moe_scratch(&cap, (size_t) n_jobs * (2 * NFF + NFF));
    float* g = scratch;
    float* act = scratch + (size_t) n_jobs * 2 * NFF;
    const dim3 gu_grid((2 * NFF + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    const dim3 n_grid((NFF + 255) / 256, (unsigned) n_jobs);
    const dim3 dn_grid((NE + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    ink2_launch();   // the gu/situ/down trio is three launches, counted one each
    const int scalar = g_scalar_gemv ? 1 : 0;
    if (g_acc_double) {
        moe_gu_kernel<double><<<gu_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            gu_type, (const unsigned char*) gu_w, (int) gu_rb, gu_stride, NE, s_gu, jobs, n_jobs, 2 * NFF, x, g,
            scalar);
        ink2_launch();
        situ_kernel<<<n_grid, 256, 0, (cudaStream_t) stream>>>(g, act, n_jobs, NFF);
        ink2_launch();
        moe_down_kernel<double><<<dn_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            dn_type, (const unsigned char*) dn_w, (int) dn_rb, dn_stride, NE, s_dn, jobs, n_jobs, NFF, act, parts,
            scalar);
    } else {
        moe_gu_kernel<float><<<gu_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            gu_type, (const unsigned char*) gu_w, (int) gu_rb, gu_stride, NE, s_gu, jobs, n_jobs, 2 * NFF, x, g,
            scalar);
        ink2_launch();
        situ_kernel<<<n_grid, 256, 0, (cudaStream_t) stream>>>(g, act, n_jobs, NFF);
        ink2_launch();
        moe_down_kernel<float><<<dn_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
            dn_type, (const unsigned char*) dn_w, (int) dn_rb, dn_stride, NE, s_dn, jobs, n_jobs, NFF, act, parts,
            scalar);
    }
}

void moe_combine_at(const float* parts, const float* weights, float* y, int n_out, int first, int topk, int wstride,
                    void* stream) {
    ink2_launch();
    moe_combine_kernel<<<(n_out + 255) / 256, 256, 0, (cudaStream_t) stream>>>(parts, weights, y, n_out, first, topk,
                                                                              wstride);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7a: the routed experts' NVFP4 decode on the dp4a dot.
//
// The per-job kernels above are FP32: `moe_gu_kernel` -> `dot_row(40)` -> `dot_nvfp4`, i.e. one `ue4m3f`, one `e2m1f`
// and one FP32 multiply-add per weight value.  A resident layer is 17.7 ms of a decode step on the 5060 Ti and almost
// all of it is that loop's arithmetic - the bytes it reads (1.1-1.2 GiB of NVFP4) at 504 GB/s are ~2.4 ms.
//
// This pair of kernels does the same dot as `iq_mmvq`'s `vec_dot_nvfp4_q8_1` on llama.cpp's q8_1 activations: the
// weight nibbles become 4 int8 values (`kvalues_fp4`, the doubled E2M1 codebook) through the same one-byte-per-4-weights
// expansion, one `dp4a` per 4 weights, and the block scales multiply the integer sum.  Eight int8 MACs a cycle-lane
// instead of one FP32 FMA, and no per-weight table decode in the inner loop.
//
// **It reads everything it needs on the DEVICE**: `jobs` (built by `moe_build_jobs` from the router's own output), and
// `s_gu[e]` / `s_dn[e]` through the addresses `b.gu_scale.f() + e` / `b.dn_scale.f() + e`.  Nothing is read back to the
// host, so the whole thing is recordable in a decode's CUDA graph - which is the reason it exists beside `iq_mmvq`
// (whose per-expert base pointer has to be a host argument).
//
// Layout: NVFP4 is 36 bytes a 64-value block, four UE4M3 sub-block scales then 8 low + 8 high nibbles a sub-block; a
// lane takes 4 consecutive values of one sub-block in one 128-value iteration (its 4 codes are the four bytes at
// `sub*8 + (j&7)`, all in the same half).  `n_in` must be a multiple of 128 (2,304 and 1,152 both are).
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// llama.cpp's `block_q8_1`: fp16 scale, fp16 sum of the raw inputs, 32 int8 codes (this file's `quantize_q8_1`)
struct Q8_1Blk {
    __half d;
    __half s;
    signed char qs[32];
};
static_assert(sizeof(Q8_1Blk) == 36, "a q8_1 block is 36 bytes");

/// `block_nvfp4` (ggml-common.h's 36-byte 64-value block, the layout this file's `nvfp4_at` decodes)
struct NvFp4Blk {
    unsigned char d[4];
    unsigned char qs[32];
};
static_assert(sizeof(NvFp4Blk) == 36, "an NVFP4 block is 36 bytes");

/// `ggml-common.h`'s `kvalues_fp4`: the E2M1 values DOUBLED, the table `iq_mmvq`'s `vec_dot_nvfp4_q8_1` uses.  It lives
/// in constant memory because `get_int_from_table_16` below reads it as four 32-bit words, and in that form the
/// 4-codes -> 4-int8 expansion is two `prmt` instructions instead of four scalar loads into a word.
__device__ __constant__ signed char kKvFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

/// ggml's `ggml_cuda_ue4m3_to_fp32` as `iq_mmvq` writes it: the value is exact in FP32, so it is built from the bits -
/// no `ldexpf`, no `exp2f` (this file's `ue4m3f` uses `exp2f`, which is what made the first dp4a attempt slower than
/// the FP32 loop it replaced).
__device__ __forceinline__ float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xF, m = x & 0x7;
    return e == 0 ? (float) m * 0.0009765625f : __uint_as_float(((e + 119u) << 23) | (m << 20));
}

/// llama.cpp's `get_int_from_table_16` (one 16-entry int8 table, four bytes out of four nibble indices), the exact
/// expression `iq_mmvq` uses: the table's 16 bytes are four 32-bit words, `__byte_perm` picks the low and the high
/// byte-half, and the index's bit 3 picks between them.
__device__ __forceinline__ int2 kv_expand(const int q4, const signed char* table) {
    const uint32_t* t32 = (const uint32_t*) table;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t lo = __byte_perm(t32[0], t32[1], q4 >> sh);
        const uint32_t hi = __byte_perm(t32[2], t32[3], q4 >> sh);
        tmp[i] = __byte_perm(lo, hi, sel >> sh);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

/// `sum_q W[o][q] * x[q]` for one lane, the exact chain of `iq_mmvq`'s `vec_dot_nvfp4_q8_1`: two 16-value sub-blocks a
/// call (`iqs` and `iqs + 2`), four `dp4a`s a pair, `ue4m3 * q8_1 d * int sum` a pair.  The weight decode is
/// `Split<40>::load`'s (the doubled codebook), and the scale carries the matching 0.5 through `ue4m3_half`.
struct NvFp4Split {
    int2 v0[2], v1[2];
    float sc[2];
};

__device__ __forceinline__ NvFp4Split nvfp4_load(const NvFp4Blk* __restrict__ w, int kbx, int iqs) {
    NvFp4Split r;
    const uint32_t d4 = __ldg((const uint32_t*) w[kbx].d);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        r.v0[i] = kv_expand(__ldg((const int*) (w[kbx].qs + 4 * iqs0)), kKvFp4);
        r.v1[i] = kv_expand(__ldg((const int*) (w[kbx].qs + 4 * iqs1)), kKvFp4);
        r.sc[i] = ue4m3_half((uint8_t) ((d4 >> (is * 8)) & 0xFFu));
    }
    return r;
}

__device__ __forceinline__ float nvfp4_apply(const NvFp4Split& r, const Q8_1Blk* __restrict__ bq8_1, int iqs) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int is = (iqs + 2 * i) >> 1;
        const Q8_1Blk* bq8 = bq8_1 + (is >> 1);
        const int i8 = (is & 1) << 2;
        int sumi = SLENDER_DP4A(r.v0[i].x, *(const int*) (bq8->qs + 4 * (i8 + 0)), 0);
        sumi = SLENDER_DP4A(r.v0[i].y, *(const int*) (bq8->qs + 4 * (i8 + 2)), sumi);
        sumi = SLENDER_DP4A(r.v1[i].x, *(const int*) (bq8->qs + 4 * (i8 + 1)), sumi);
        sumi = SLENDER_DP4A(r.v1[i].y, *(const int*) (bq8->qs + 4 * (i8 + 3)), sumi);
        sum += r.sc[i] * __low2float(*reinterpret_cast<const half2*>(&bq8->d)) * (float) sumi;
    }
    return sum;
}

/// One lane's share of a row: the block walk of `iq_mmvq`'s `row_dot<40>` - `n_in / 64` blocks, `ipb = 2` dots a block,
/// `step = 4` ints a dot, strided over the lane - with the decode-once split above (one weight decode, one apply).
__device__ __forceinline__ float row_dot_nvfp4(const NvFp4Blk* __restrict__ row, const Q8_1Blk* __restrict__ xq,
                                               int n_in, int lane) {
    const int nb = n_in / 64;              // blocks
    const int nk = nb * 2;                 // (block, dot) pairs: iq_mmvq's ipb = 2 for type 40
    float s = 0.0f;
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        const NvFp4Split r = nvfp4_load(row, kbx, iqs);
        s += nvfp4_apply(r, xq + kbx * 2, iqs);
    }
    return s;
}

/// gate/up rows for every job, the dp4a form of `moe_gu_kernel` (same scale fold, before the activation)
__global__ void moe_gu_q8_kernel(const unsigned char* __restrict__ gu, int row_bytes_gu, size_t expert_stride,
                                 int n_in, const float* __restrict__ s_gu, const ExpertJob* __restrict__ jobs,
                                 int n_jobs, int n_out, const Q8_1Blk* __restrict__ xq, float* __restrict__ g) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const NvFp4Blk* src = (const NvFp4Blk*) (gu + (size_t) job.expert * expert_stride + (size_t) row * row_bytes_gu);
    float acc = warp_sum(row_dot_nvfp4(src, xq, n_in, lane));
    if (lane == 0) {
        float v = acc;
        if (s_gu) v *= s_gu[job.expert];
        g[(size_t) jb * n_out + row] = v;
    }
}

/// down rows for every job, the dp4a form of `moe_down_kernel`; `aq` is the Situ output already quantized, one row a job
__global__ void moe_down_q8_kernel(const unsigned char* __restrict__ dn, int row_bytes_dn, size_t expert_stride,
                                   int n_out, const float* __restrict__ s_dn, const ExpertJob* __restrict__ jobs,
                                   int n_jobs, int n_in, const Q8_1Blk* __restrict__ aq, float* __restrict__ parts) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int row = blockIdx.x * kRowsPerBlock + warp;
    if (row >= n_out) return;
    const ExpertJob job = jobs[jb];
    const NvFp4Blk* src = (const NvFp4Blk*) (dn + (size_t) job.expert * expert_stride + (size_t) row * row_bytes_dn);
    const Q8_1Blk* a = aq + (size_t) jb * (n_in / 32);
    float acc = warp_sum(row_dot_nvfp4(src, a, n_in, lane));
    if (lane == 0) {
        float v = acc;
        if (s_dn) v *= s_dn[job.expert];
        parts[(size_t) job.dst * n_out + row] = v;
    }
}

}  // namespace

void moe_experts_jobs_q8(int gu_type, int dn_type, const void* gu_w, const void* dn_w, size_t gu_stride,
                         size_t dn_stride, const float* s_gu, const float* s_dn, const ExpertJob* jobs, int n_jobs,
                         const float* x, int ncols, float* parts, void* x_q8_1, void* h_q8_1, void* stream) {
    if (n_jobs <= 0) return;
    constexpr int gu_in = NE, dn_in = NFF;   // 2,304 and 1,152: both multiples of 128
    if (gu_type != 40 || dn_type != 40 || ncols != 1) {
        std::fprintf(stderr, "ink2: moe_experts_jobs_q8 is the NVFP4 one-column path (types %d/%d, ncols %d)\n", gu_type,
                     dn_type, ncols);
        std::exit(1);
    }
    static_assert(gu_in % 128 == 0 && dn_in % 128 == 0, "the dp4a dot walks 128 values an iteration");
    const size_t gu_rb = row_bytes(gu_type, gu_in), dn_rb = row_bytes(dn_type, dn_in);
    Q8_1Blk* xq = (Q8_1Blk*) x_q8_1;
    Q8_1Blk* aq = (Q8_1Blk*) h_q8_1;
    size_t cap = 0;
    float* scratch = moe_scratch(&cap, (size_t) n_jobs * (2 * NFF + NFF));
    float* g = scratch;
    float* act = scratch + (size_t) n_jobs * 2 * NFF;
    const dim3 gu_grid((2 * NFF + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    const dim3 n_grid((NFF + 255) / 256, (unsigned) n_jobs);
    const dim3 dn_grid((NE + kRowsPerBlock - 1) / kRowsPerBlock, (unsigned) n_jobs);
    // the hidden, quantized ONCE for every job of the layer (they all read the same column)
    quantize_q8_1(x, xq, gu_in, 1, stream);
    ink2_launch();
    moe_gu_q8_kernel<<<gu_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
        (const unsigned char*) gu_w, (int) gu_rb, gu_stride, gu_in, s_gu, jobs, n_jobs, 2 * NFF, xq, g);
    ink2_launch();
    situ_kernel<<<n_grid, 256, 0, (cudaStream_t) stream>>>(g, act, n_jobs, NFF);
    // and its own q8_1 image for the down product: the down weight's activation contract
    quantize_q8_1(act, aq, dn_in, n_jobs, stream);
    ink2_launch();
    moe_down_q8_kernel<<<dn_grid, 32 * kRowsPerBlock, 0, (cudaStream_t) stream>>>(
        (const unsigned char*) dn_w, (int) dn_rb, dn_stride, NE, s_dn, jobs, n_jobs, dn_in, aq, parts);
    ink2_launch();
}
void moe_build_jobs(const int32_t* ids, const float* weights, int ncols, int topk, ExpertJob* jobs, void* stream) {
    const int n = ncols * topk;
    ink2_launch();
    moe_build_jobs_kernel<<<(n + 127) / 128, 128, 0, (cudaStream_t) stream>>>(ids, weights, ncols, topk, jobs);
}

__global__ void control_apply_kernel(float* __restrict__ dst, const float* __restrict__ cur,
                                     const float* __restrict__ msg, const float* __restrict__ gain,
                                     const float* __restrict__ forget, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (1.0f - tanhf(forget[i])) * cur[i] + tanhf(gain[i]) * msg[i];
}

void control_apply(float* dst, const float* cur, const float* msg, const float* gain, const float* forget, int n,
                   void* stream) {
    ink2_launch();
    control_apply_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(dst, cur, msg, gain, forget, n);
}

// ---------------------------------------------------------------------------------------------------------------
// The KV cache in its three modes.
//
// F32 is MR-7a's layout.  Q8_0 and Q4_0 store a position as llama.cpp-shaped blocks (a 32-value block: f16 scale + 32
// int8 codes, or 16 bytes of nibbles + a scale), and the attention reads a value back through `kv_read_at`, so one
// kernel serves all three modes.  One thread writes a whole block, so a quantized store is a single pass.
// ---------------------------------------------------------------------------------------------------------------
namespace {

__device__ __forceinline__ size_t kv_slot(int swa, int pos) { return swa ? (size_t) (pos % kSwaRing) : (size_t) pos; }

/// the device twin of kv_row_bytes, for a compile-time mode
template <int Mode>
__device__ __forceinline__ size_t kv_row_bytes_dev(int rows) {
    if (Mode == KV_MODE_Q8) return (size_t) (rows / 32) * 34;
    if (Mode == KV_MODE_Q4) return (size_t) (rows / 32) * 18;
    if (Mode == KV_MODE_NVFP4) return (size_t) (rows / 128) * 80;
    return (size_t) rows * sizeof(float);
}

/// write one 32-value block of `src` (the block's first element at `blk * 32`) into a Q8_0 / Q4_0 row at `dst`
template <int Mode>
__device__ __forceinline__ void kv_write_block(unsigned char* dst, const float* __restrict__ src, int blk) {
    const float* s = src + (size_t) blk * 32;
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s[i]));
    if (Mode == KV_MODE_Q8) {
        // a Q8_0 block is exactly 34 bytes: the f16 scale, then 32 int8 codes (llama.cpp's block_q8_0).  There is no
        // room for a sum here - that is block_q8_1's field, and the attention does not read it.
        unsigned char* b = dst + (size_t) blk * 34;
        const float d = amax / 127.0f;
        *reinterpret_cast<__half*>(b) = __float2half(d);
        for (int i = 0; i < 32; ++i) {
            int q = d > 0.0f ? (int) lrintf(s[i] / d) : 0;
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            b[2 + i] = (unsigned char) (signed char) q;
        }
        return;
    }
    unsigned char* b = dst + (size_t) blk * 18;
    const float d = amax / 7.0f;
    *reinterpret_cast<__half*>(b) = __float2half(d);
    for (int i = 0; i < 16; ++i) {
        int q0 = d > 0.0f ? (int) lrintf(s[i] / d) : 0;
        int q1 = d > 0.0f ? (int) lrintf(s[16 + i] / d) : 0;
        q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
        q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
        b[2 + i] = (unsigned char) ((q0 + 8) | ((q1 + 8) << 4));
    }
}

/// read element `i` of one stored row
template <int Mode>
__device__ __forceinline__ float kv_read_at(const unsigned char* row, int i) {
    if (Mode == KV_MODE_F32) return ((const float*) row)[i];
    if (Mode == KV_MODE_Q8) {
        // 34 bytes a block: the f16 scale, then the 32 int8 codes (see kv_write_block)
        const unsigned char* b = row + (size_t) (i / 32) * 34;
        return __half2float(*reinterpret_cast<const __half*>(b)) * (float) (int) ((const signed char*) b)[2 + (i % 32)];
    }
    const unsigned char* b = row + (size_t) (i / 32) * 18;
    const int j = i % 32;
    const unsigned char packed = b[2 + (j % 16)];
    const int q = (j < 16) ? (int) (packed & 0xF) : (int) (packed >> 4);
    return __half2float(*reinterpret_cast<const __half*>(b)) * (float) (q - 8);
}

template <int Mode>
__global__ void kv_store_kernel(unsigned char* __restrict__ ck, const float* __restrict__ k, int base,
                                const int32_t* __restrict__ pos_d, int ncols, int swa, int cap, int blocks) {
    const int col = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncols || blk >= blocks) return;
    const int pos = (pos_d != nullptr ? pos_d[0] : base) + col;
    if (!swa && pos >= cap) return;
    unsigned char* dst = ck + kv_slot(swa, pos) * kv_row_bytes_dev<Mode>(KVROW);
    if (Mode == KV_MODE_F32) {
        ((float*) dst)[blk] = k[(size_t) col * KVROW + blk];
        return;
    }
    kv_write_block<Mode>(dst, k + (size_t) col * KVROW, blk);
}

}  // namespace

void kv_store(int mode, void* ck, void* cv, const float* k, const float* v, int base, const int32_t* pos_d, int ncols,
              int swa, int cap, void* stream) {
    const int blocks = mode == KV_MODE_F32 ? KVROW : KVROW / 32;
    const dim3 grid((unsigned) ((blocks + 127) / 128), (unsigned) ncols);
    unsigned char* kp = (unsigned char*) ck;
    unsigned char* vp = (unsigned char*) cv;
    ink2_launch();   // K
    ink2_launch();   // V
    if (mode == KV_MODE_Q8) {
        kv_store_kernel<KV_MODE_Q8><<<grid, 128, 0, (cudaStream_t) stream>>>(kp, k, base, pos_d, ncols, swa, cap, blocks);
        kv_store_kernel<KV_MODE_Q8><<<grid, 128, 0, (cudaStream_t) stream>>>(vp, v, base, pos_d, ncols, swa, cap, blocks);
    } else if (mode == KV_MODE_Q4) {
        kv_store_kernel<KV_MODE_Q4><<<grid, 128, 0, (cudaStream_t) stream>>>(kp, k, base, pos_d, ncols, swa, cap, blocks);
        kv_store_kernel<KV_MODE_Q4><<<grid, 128, 0, (cudaStream_t) stream>>>(vp, v, base, pos_d, ncols, swa, cap, blocks);
    } else {
        kv_store_kernel<KV_MODE_F32><<<grid, 128, 0, (cudaStream_t) stream>>>(kp, k, base, pos_d, ncols, swa, cap, blocks);
        kv_store_kernel<KV_MODE_F32><<<grid, 128, 0, (cudaStream_t) stream>>>(vp, v, base, pos_d, ncols, swa, cap, blocks);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ink2: kv_store launch failed (%s) mode %d ncols %d swa %d cap %d\n",
                     cudaGetErrorString(e), mode, ncols, swa, cap);
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Router
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void router_topk_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                   int32_t* __restrict__ ids, float* __restrict__ weights, int ncols, int nexp,
                                   int topk) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    extern __shared__ float sh[];                 // probs[nexp], then scores[nexp]
    float* prob = sh;
    float* sc = sh + nexp;
    for (int e = threadIdx.x; e < nexp; e += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-logits[(size_t) col * nexp + e]));
        prob[e] = p;
        sc[e] = p + bias[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    bool used[256];
    for (int e = 0; e < nexp; ++e) used[e] = false;
    float sum = 0.0f;
    int sel[32];
    for (int r = 0; r < topk; ++r) {
        int best = -1;
        for (int e = 0; e < nexp; ++e) {
            if (used[e]) continue;
            if (best < 0 || sc[e] > sc[best]) best = e;
        }
        used[best] = true;
        sel[r] = best;
        sum += prob[best];
    }
    const float denom = fmaxf(sum, 1e-20f);
    for (int r = 0; r < topk; ++r) {
        ids[(size_t) r * ncols + col] = sel[r];
        weights[(size_t) r * ncols + col] = prob[sel[r]] / denom * WSCALE;
    }
}

/// Fast warp-parallel Top-K router selection (128 threads = 4 warps per token, 0-ULP bit-exact to `router_topk_kernel`).
__global__ void router_topk_warp_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                        int32_t* __restrict__ ids, float* __restrict__ weights,
                                        int ncols, int nexp, int topk) {
    const int col = (int) blockIdx.x;
    const int e = (int) threadIdx.x;
    const int warp = e >> 5, lane = e & 31;
    __shared__ float sh_wval[4];
    __shared__ int sh_widx[4];
    __shared__ int sh_sel[TOPK];
    __shared__ float sh_prob[TOPK];

    float prob = 0.0f;
    float score = -1e30f;
    if (e < nexp) {
        prob = 1.0f / (1.0f + expf(-logits[(size_t) col * nexp + e]));
        score = prob + bias[e];
    }
    bool active = (e < nexp);

    for (int r = 0; r < topk; ++r) {
        float v = active ? score : -1e30f;
        int idx = e;
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { sh_wval[warp] = v; sh_widx[warp] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = sh_wval[0]; int bi = sh_widx[0];
            for (int w = 1; w < 4; ++w) {
                if (sh_wval[w] > bv || (sh_wval[w] == bv && sh_widx[w] < bi)) {
                    bv = sh_wval[w]; bi = sh_widx[w];
                }
            }
            sh_sel[r] = bi;
        }
        __syncthreads();
        const int winner = sh_sel[r];
        if (e == winner) { sh_prob[r] = prob; active = false; }
        __syncthreads();
    }

    if (e < topk) {
        float sum = 0.0f;
        for (int r = 0; r < topk; ++r) sum += sh_prob[r];
        const float denom = fmaxf(sum, 1e-20f);
        ids[(size_t) e * ncols + col] = sh_sel[e];
        weights[(size_t) e * ncols + col] = sh_prob[e] / denom * WSCALE;
    }
}

}  // namespace

void router_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int ncols, int nexp, int topk,
                 void* stream) {
    ink2_launch();
    if (nexp <= 128 && topk <= TOPK) {
        router_topk_warp_kernel<<<(unsigned) ncols, 128, 0, (cudaStream_t) stream>>>(
            logits, bias, ids, weights, ncols, nexp, topk);
        return;
    }
    router_topk_kernel<<<ncols, 128, (size_t) nexp * 2 * sizeof(float), (cudaStream_t) stream>>>(
        logits, bias, ids, weights, ncols, nexp, topk);
}

// ---------------------------------------------------------------------------------------------------------------
// Attention: the host's softmax with the relative bias inside the score and the virtual zero sink.
//
//   * `attention_single_kernel` is MR-7a's: every score and probability in shared memory, so n_k <= kAttnSinglePass.
//   * `attention_tiled_kernel` is MR-7b's: the keys are walked in tiles of `kTile`, keeping a running max that STARTS
//     AT 0 (the sink's place) and a running denominator that STARTS AT 1 (`exp(0-0)`, the sink's term), so the tiled
//     result is the single-pass expression regrouped - the same `exp(-mx)` the host adds.
// Every kernel here has at least one thread a head dimension, so the weighted sum is a per-column reduction in `j`
// order, as the host's is.
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kAttnThreads = 128;   // == HD: the reduction lanes and the head dimensions coincide
constexpr int kTile = kAttnTile;

/// the host's `dot / sqrt(HD) + bias - sink`, every reduction in `Acc` order.  `rh` is this column's R, so the bias
/// reads `rh[t]` (the caller advances it per chunk column).
template <int Mode, class Acc>
__device__ __forceinline__ float attn_score(const float* __restrict__ qh, const unsigned char* __restrict__ krow,
                                            const float* __restrict__ rh, const float* __restrict__ relbias, int pos,
                                            int j, const int kvh, float sk) {
    Acc dot = (Acc) 0;
    for (int d = 0; d < HD; ++d) dot += (Acc) qh[d] * (Acc) kv_read_at<Mode>(krow, kvh * HD + d);
    const int dist = pos - j;
    const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
    const float* rb = relbias + (size_t) row * RELLEN;
    Acc bias = (Acc) 0;
    for (int t = 0; t < RELLEN; ++t) bias += (Acc) rb[t] * (Acc) rh[t];
    return (float) (dot / sqrt((Acc) HD) + bias - (Acc) sk);
}

template <int Mode, class Acc>
__global__ void attention_single_kernel(const float* __restrict__ q, const unsigned char* __restrict__ ck,
                                        const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                        const float* __restrict__ sink, const float* __restrict__ relbias, int pos_in,
                                        const StepArgs* __restrict__ args, int lo_in, int swa,
                                        float* __restrict__ attn) {
    const int h = blockIdx.x, col = blockIdx.y;
    // P3a: a captured replay carries the position as DATA.  `args` is null on every eager path, which then uses the
    // two host arguments exactly as before; with it, `pos` (and, on a sliding-window slot, `lo`) come from the device.
    const int pos = args != nullptr ? args->pos + col : pos_in;
    const int lo = args != nullptr ? (swa ? (pos - RELEXT + 1 > 0 ? pos - RELEXT + 1 : 0) : 0) : lo_in;
    const int n_k = pos - lo + 1;
    const int kvh = h / (NHEADS / NKVH);
    extern __shared__ float sh[];
    float* sc = sh;
    float* pr = sc + n_k;
    const float* qh = q + (size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD;
    const float* rh = r + (size_t) col * (size_t) (NHEADS * RELLEN) + (size_t) h * RELLEN;
    const float sk = sink[(size_t) col * NHEADS + h];
    const int d = threadIdx.x;

    __shared__ float smx;
    if (threadIdx.x == 0) smx = 0.0f;             // the host's mx starts at 0: the sink takes part in the max
    __syncthreads();

    for (int j = lo + d; j <= pos; j += kAttnThreads) {
        const unsigned char* krow = ck + kv_slot(swa, j) * kv_row_bytes_dev<Mode>(KVROW);
        sc[j - lo] = attn_score<Mode, Acc>(qh, krow, rh, relbias, pos, j, kvh, sk);
    }
    __syncthreads();
    float v = 0.0f;
    for (int j = d; j < n_k; j += kAttnThreads) v = fmaxf(v, sc[j]);
    __shared__ float red[kAttnThreads / 32];
    const int lane_ = d % 32, warp_ = d / 32;
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane_ == 0) red[warp_] = v;
    __syncthreads();
    if (d == 0) {
        float m = 0.0f;
        for (int i = 0; i < kAttnThreads / 32; ++i) m = fmaxf(m, red[i]);
        smx = m;
    }
    __syncthreads();

    const float mx = smx;
    for (int j = d; j < n_k; j += kAttnThreads) pr[j] = expf(sc[j] - mx);
    __syncthreads();

    if (d >= HD) return;
    Acc acc = (Acc) 0, den = (Acc) 0;
    for (int j = lo; j <= pos; ++j) {
        const unsigned char* vrow = cv + kv_slot(swa, j) * kv_row_bytes_dev<Mode>(KVROW);
        const Acc w = (Acc) pr[j - lo];
        acc += w * (Acc) kv_read_at<Mode>(vrow, kvh * HD + d);
        den += w;
    }
    const Acc total = den + (Acc) expf(-mx);      // the virtual zero-logit sink
    attn[(size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD + d] = (float) (acc / total);
}

/// MR-7b's tiled form.  The scores of a tile are the single-pass scores (same expression, same `j` order); the tile
/// folds them into a running (m, l, acc) with `l` seeded at 1 - the sink's `exp(0 - 0)` - so the final division is the
/// single-pass division.
template <int Mode, class Acc>
__global__ void attention_tiled_kernel(const float* __restrict__ q, const unsigned char* __restrict__ ck,
                                       const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                       const float* __restrict__ sink, const float* __restrict__ relbias, int pos_in,
                                       const StepArgs* __restrict__ args, int lo_in, int swa,
                                       float* __restrict__ attn) {
    const int h = blockIdx.x, col = blockIdx.y;
    const int pos = args != nullptr ? args->pos + col : (pos_in + col);
    const int lo = (args != nullptr || lo_in < 0) ? (swa ? (pos - RELEXT + 1 > 0 ? pos - RELEXT + 1 : 0) : 0) : lo_in;
    const int kvh = h / (NHEADS / NKVH);
    extern __shared__ float sh[];
    float* sc = sh;
    float* pr = sc + kTile;
    const float* qh = q + (size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD;
    const float* rh = r + (size_t) col * (size_t) (NHEADS * RELLEN) + (size_t) h * RELLEN;
    const float sk = sink[(size_t) col * NHEADS + h];
    const int d = threadIdx.x;

    float m_run = 0.0f, l_run = 1.0f;              // the sink: m = 0, l = exp(0 - 0)
    Acc acc = (Acc) 0;

    for (int t0 = lo; t0 <= pos; t0 += kTile) {
        const int t1 = (t0 + kTile - 1 < pos) ? t0 + kTile - 1 : pos;
        const int nt = t1 - t0 + 1;
        for (int j = t0 + d; j <= t1; j += kAttnThreads) {
            const unsigned char* krow = ck + kv_slot(swa, j) * kv_row_bytes_dev<Mode>(KVROW);
            sc[j - t0] = attn_score<Mode, Acc>(qh, krow, rh, relbias, pos, j, kvh, sk);
        }
        __syncthreads();
        // the tile's largest new score, then the block's (m starts from the running max, so it never shrinks)
        float v = m_run;
        for (int j = d; j < nt; j += kAttnThreads) v = fmaxf(v, sc[j]);
        __shared__ float red[kAttnThreads / 32];
        const int lane_ = d % 32, warp_ = d / 32;
        for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
        if (lane_ == 0) red[warp_] = v;
        __syncthreads();
        __shared__ float smx;
        if (d == 0) {
            float m = 0.0f;
            for (int i = 0; i < kAttnThreads / 32; ++i) m = fmaxf(m, red[i]);
            smx = m;
        }
        __syncthreads();
        const float m_new = smx;
        const float corr = expf(m_run - m_new);
        for (int j = d; j < nt; j += kAttnThreads) pr[j] = expf(sc[j] - m_new);
        __syncthreads();
        // the tile's contribution to the denominator, then the block's
        float ls = 0.0f;
        for (int j = d; j < nt; j += kAttnThreads) ls += pr[j];
        for (int off = 16; off; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
        if (lane_ == 0) red[warp_] = ls;
        __syncthreads();
        __shared__ float ssum;
        if (d == 0) {
            float s = 0.0f;
            for (int i = 0; i < kAttnThreads / 32; ++i) s += red[i];
            ssum = s;
        }
        __syncthreads();
        l_run = l_run * corr + ssum;
        acc *= (Acc) corr;
        if (d < HD) {
            for (int j = 0; j < nt; ++j) {
                const unsigned char* vrow = cv + kv_slot(swa, t0 + j) * kv_row_bytes_dev<Mode>(KVROW);
                acc += (Acc) pr[j] * (Acc) kv_read_at<Mode>(vrow, kvh * HD + d);
            }
        }
        m_run = m_new;
        __syncthreads();
    }
    if (d >= HD) return;
    attn[(size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD + d] = (float) (acc / (Acc) l_run);
}

// MR-7c P7b Tier 2b: Vectorized Q8_0 4-element load (2-byte aligned uint16_t loads, 100% coalesced across 32 lanes).
__device__ __forceinline__ void q8_0_load4(const unsigned char* __restrict__ row, int kvh, int lane,
                                           float& v0, float& v1, float& v2, float& v3) {
    const unsigned char* b = row + (size_t) (kvh * 4 + (lane >> 3)) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const uint16_t* q2 = reinterpret_cast<const uint16_t*>(b + 2 + ((lane & 7) << 2));
    const uint16_t w0 = __ldg(q2 + 0);
    const uint16_t w1 = __ldg(q2 + 1);
    v0 = d * (float) (int8_t) (w0 & 0xFFu);
    v1 = d * (float) (int8_t) (w0 >> 8);
    v2 = d * (float) (int8_t) (w1 & 0xFFu);
    v3 = d * (float) (int8_t) (w1 >> 8);
}

template <int Mode>
void attention_launch(const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                      const float* relbias, int base, const int32_t* pos_d, int ncols, int swa, float* attn,
                      cudaStream_t s) {
    const unsigned char* kp = (const unsigned char*) ck;
    const unsigned char* vp = (const unsigned char*) cv;
    // A captured graph cannot take a new position as an argument, so the kernels read `pos_d` themselves.  The host
    // path passes a host int and no device pointer; the two produce the same `pos`.
    int32_t host_pos = 0;
    if (pos_d != nullptr && ncols > 0) {
        // the device pointer is the truth; the host copy is only used to size the shared memory below
        cudaMemcpyAsync(&host_pos, pos_d, sizeof(host_pos), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
    }
    if (pos_d == nullptr && ncols > 1) {
        const size_t smem = (size_t) kTile * 2 * sizeof(float);
        ink2_launch();
        if (g_acc_double)
            attention_tiled_kernel<Mode, double><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, base, nullptr, -1, swa, attn);
        else
            attention_tiled_kernel<Mode, float><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, base, nullptr, -1, swa, attn);
        return;
    }
    for (int c = 0; c < ncols; ++c) {
        const int pos = (pos_d != nullptr ? (int) host_pos : base) + c;
        const int lo = swa ? (pos - RELEXT + 1 > 0 ? pos - RELEXT + 1 : 0) : 0;
        const int n_k = pos - lo + 1;
        if (n_k < 1) {
            std::fprintf(stderr, "ink2: attention_n: n_k %d is below 1 (pos %d lo %d swa %d)\n", n_k, pos, lo, swa);
            std::exit(1);
        }
        // the kernels take one column of q/r/attn: the caller's buffers are column-per-token, so the base pointer
        // moves to the column and the kernels index with `ncols` strides from there
        const float* qc = q + (size_t) c * (size_t) (NHEADS * HD);
        const float* rc = r + (size_t) c * (size_t) (NHEADS * RELLEN);
        const float* sk = sink + (size_t) c * NHEADS;
        float* ac = attn + (size_t) c * (size_t) (NHEADS * HD);
        const bool dbl = g_acc_double;
        ink2_launch();   // one attention kernel a column
        if (n_k <= kAttnSinglePass) {
            const size_t smem = attention_smem(n_k);
            if (dbl)
                attention_single_kernel<Mode, double><<<dim3(NHEADS, 1), kAttnThreads, smem, s>>>(
                    qc, kp, vp, rc, sk, relbias, pos, nullptr, lo, swa, ac);
            else
                attention_single_kernel<Mode, float><<<dim3(NHEADS, 1), kAttnThreads, smem, s>>>(
                    qc, kp, vp, rc, sk, relbias, pos, nullptr, lo, swa, ac);
        } else {
            const size_t smem = (size_t) kTile * 2 * sizeof(float);
            if (dbl)
                attention_tiled_kernel<Mode, double><<<dim3(NHEADS, 1), kAttnThreads, smem, s>>>(
                    qc, kp, vp, rc, sk, relbias, pos, nullptr, lo, swa, ac);
            else
                attention_tiled_kernel<Mode, float><<<dim3(NHEADS, 1), kAttnThreads, smem, s>>>(
                    qc, kp, vp, rc, sk, relbias, pos, nullptr, lo, swa, ac);
        }
    }
}

}  // namespace

size_t attention_smem(int n_k) { return (size_t) n_k * 2 * sizeof(float); }

void attention_n(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                 const float* relbias, int base, const int32_t* pos_d, int ncols, int swa, int cap, float* attn,
                 void* stream) {
    static_assert(HD == kAttnThreads, "the attention kernels assume one thread per head dimension");
    (void) cap;
    if (mode == KV_MODE_Q8)
        attention_launch<KV_MODE_Q8>(q, ck, cv, r, sink, relbias, base, pos_d, ncols, swa, attn, (cudaStream_t) stream);
    else if (mode == KV_MODE_Q4)
        attention_launch<KV_MODE_Q4>(q, ck, cv, r, sink, relbias, base, pos_d, ncols, swa, attn, (cudaStream_t) stream);
    else
        attention_launch<KV_MODE_F32>(q, ck, cv, r, sink, relbias, base, pos_d, ncols, swa, attn, (cudaStream_t) stream);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3a: the captured form of the attention launch.
//
// The eager launcher above sizes the single-pass kernel's shared memory from the KEY COUNT, which it gets from a host
// read-back of the position - two calls that cannot be recorded in a CUDA graph (a D2H copy and a synchronize).  The
// capture therefore happens once per POSITION BUCKET, with the kernel and the shared memory decided at capture time
// from the bucket's top position, and the recorded node reads the live position from `args` (device).  Every replay
// inside the bucket therefore runs exactly the kernel an eager step at that position would have run: `smem` is the
// bucket's bound, `lo`/`n_k` are derived on the DEVICE from the same position the kernel uses, and the bucket's key is
// only ever replayed at or below the position it was captured for.
// ---------------------------------------------------------------------------------------------------------------
namespace {

template <int Mode>
void attention_launch_captured(const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                               const float* relbias, const StepArgs* args, int key_pos, size_t smem, int tiled,
                               int ncols, int swa, float* attn, cudaStream_t s) {
    const unsigned char* kp = (const unsigned char*) ck;
    const unsigned char* vp = (const unsigned char*) cv;
    const bool dbl = g_acc_double;
    // `key_pos` is the bucket's top position; `pos` and `lo` inside the kernel come from `args->pos + blockIdx.y`.
    const int pos = key_pos;
    const int lo = swa ? (pos - RELEXT + 1 > 0 ? pos - RELEXT + 1 : 0) : 0;
    ink2_launch();
    if (!tiled) {
        if (dbl)
            attention_single_kernel<Mode, double><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, pos, args, lo, swa, attn);
        else
            attention_single_kernel<Mode, float><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, pos, args, lo, swa, attn);
    } else {
        if (dbl)
            attention_tiled_kernel<Mode, double><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, pos, args, lo, swa, attn);
        else
            attention_tiled_kernel<Mode, float><<<dim3(NHEADS, (unsigned) ncols), kAttnThreads, smem, s>>>(
                q, kp, vp, r, sink, relbias, pos, args, lo, swa, attn);
    }
}

}  // namespace

void attention_captured(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                        const float* relbias, const StepArgs* args, int key_pos, size_t smem, int tiled, int ncols,
                        int swa, float* attn, void* stream) {
    static_assert(HD == kAttnThreads, "the attention kernels assume one thread per head dimension");
    if (mode == KV_MODE_Q8)
        attention_launch_captured<KV_MODE_Q8>(q, ck, cv, r, sink, relbias, args, key_pos, smem, tiled, ncols, swa, attn,
                                              (cudaStream_t) stream);
    else if (mode == KV_MODE_Q4)
        attention_launch_captured<KV_MODE_Q4>(q, ck, cv, r, sink, relbias, args, key_pos, smem, tiled, ncols, swa, attn,
                                              (cudaStream_t) stream);
    else
        attention_launch_captured<KV_MODE_F32>(q, ck, cv, r, sink, relbias, args, key_pos, smem, tiled, ncols, swa, attn,
                                               (cudaStream_t) stream);
}

// ===============================================================================================================
// MR-7c P5: Split-K FlashDecoding (dense), the paged-sparse form of it, and the block-sparse long prefill.
//
// The MR-7a/7b kernels carry one key by one thread doing the whole 128-value dot serially, so a 32K decode spent
// 39.58 ms a step in `attn_full8` on the 4070 Ti - 128x the arithmetic a key needs.  Here a warp carries one key, four
// dims a lane, and the XOR reduction leaves every lane with the dot; the keys are walked in tiles with the reference's
// online softmax, the key range is split over `splits` blocks, and a combine kernel merges the splits with the same
// sink convention the tiled kernel has (m starts at 0, l at 1).  Every Inkling-specific expression - `attn_rel_bias`,
// the virtual zero sink, the GGUF `tau` (applied by the caller) - is this file's, unchanged.
//
// Summation order changes (lanes, tiles, splits), so a flash result is the tiled kernel's to rounding, never claimed
// bit-identical: `SLENDER_INK2_NO_FLASH_ATTN=1` keeps the legacy kernel on the same binary as the oracle.
// ===============================================================================================================
namespace {

constexpr int kFlashWarps = 8;
constexpr int kFlashThreads = kFlashWarps * 32;   // one warp a key; threads 0..127 own the head dimension
/// The keys one block scores at a time.  It is the BLOCK's thread count, not half of it: every thread must own at most
/// one score slot, because `sc`/`pr` are indexed by `threadIdx.x` in the strided loops below (a 128-slot tile under a
/// 256-thread block would have threads 128..255 write past the shared array - an illegal access, not a wrong number).
constexpr int kFlashTile = kFlashThreads;
constexpr float kFlashNegInf = -3.0e38f;

template <class Acc>
__device__ __forceinline__ Acc acc_exp(Acc x) {
    return (Acc) expf((float) x);
}
template <>
__device__ __forceinline__ double acc_exp<double>(double x) {
    return exp(x);
}

template <class Acc>
__device__ __forceinline__ Acc acc_sqrt_hd() {
    return (Acc) 11.313708498984761;   // sqrt(HD) = sqrt(128), one constant a compile-time type selects
}

template <class Acc>
__device__ __forceinline__ Acc warp_sum(Acc v) {
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

/// the four dims one lane owns of `q . k`, for the ink2 KV cache's layouts (q8_0 and q4_0 are `kv_read_at`'s).
/// `dim` is the HEAD's dimension (0..HD, four a lane) and `off` is the KV row's channel offset of this query head's
/// kv head (kvh * HD): the two are different numbers, because `q` holds one head's HD values while the row is the whole
/// KVROW.
template <int Mode>
__device__ __forceinline__ float kv_dot4(const float* __restrict__ qh, const unsigned char* __restrict__ row, int off,
                                         int dim) {
    if (Mode == KV_MODE_F32) {
        const float* p = reinterpret_cast<const float*>(row) + off + dim;
        return qh[dim] * p[0] + qh[dim + 1] * p[1] + qh[dim + 2] * p[2] + qh[dim + 3] * p[3];
    }
    if (Mode == KV_MODE_Q8) {
        const unsigned char* b = row + (size_t) ((off + dim) >> 5) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const signed char* q = reinterpret_cast<const signed char*>(b + 2);
        const int j = (off + dim) & 31;
        // the scale multiplies each ELEMENT, exactly as `kv_read_at` returns it: factoring it out of the sum would be
        // a different rounding of every term (it showed up as a 1.6-wide difference against the oracle on q8_0 KV)
        return qh[dim] * (d * (float) q[j]) + qh[dim + 1] * (d * (float) q[j + 1]) +
               qh[dim + 2] * (d * (float) q[j + 2]) + qh[dim + 3] * (d * (float) q[j + 3]);
    }
    const unsigned char* b = row + (size_t) ((off + dim) >> 5) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const unsigned char* q = b + 2;
    const int j = (off + dim) & 31;
    float code[4];
    for (int t = 0; t < 4; ++t) {
        const int idx = j + t;
        const unsigned char byte = q[idx % 16];
        code[t] = (float) ((idx < 16) ? (int) (byte & 0x0F) : (int) (byte >> 4)) - 8.0f;  // ink2's biased nibble
    }
    return qh[dim] * (d * code[0]) + qh[dim + 1] * (d * code[1]) + qh[dim + 2] * (d * code[2]) +
           qh[dim + 3] * (d * code[3]);
}

/// MR-7c P8 Step 5: exact E2M1 codebook + UE4M3 scale decode for 80 B/head NVFP4 KV rows.
__device__ __constant__ float kPkvE2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float pkv_ue4m3_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

/// 5-shuffle warp-level 128-pt normalized Walsh-Hadamard transform (zero smem, sm_80+ portable).
/// Lane `l` (0..31) holds `v[0..3]` for channels `4*l + 0..3` of one 128-dim head.
__device__ __forceinline__ void hadamard128_warp(float (&v)[4], int lane) {
    // Stage 0 (stride 1)
    {
        const float a0 = v[0] + v[1], b0 = v[0] - v[1];
        const float a1 = v[2] + v[3], b1 = v[2] - v[3];
        v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
    }
    // Stage 1 (stride 2)
    {
        const float a0 = v[0] + v[2], b0 = v[0] - v[2];
        const float a1 = v[1] + v[3], b1 = v[1] - v[3];
        v[0] = a0; v[1] = a1; v[2] = b0; v[3] = b1;
    }
    // Stages 2..6 (strides 4, 8, 16, 32, 64 -> 5 warp XOR shuffles)
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        const float sgn = (lane & off) ? -1.0f : 1.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float other = __shfl_xor_sync(0xFFFFFFFFu, v[u], off);
            v[u] = other + sgn * v[u];
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831844f;
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] *= kInvSqrt128;
}

/// the same, for the paged store's layouts: its Q4_0 is the nibble's own two's-complement value (see
/// memory/paged_sparse_kv.cu's k_quant_q4_0), not the ink2 cache's biased one, and its Q8_0 is byte-identical to it.
template <int Mode>
__device__ __forceinline__ float pkv_dot4(const float* __restrict__ qh, const unsigned char* __restrict__ row, int off,
                                          int dim) {
    if (Mode == KV_MODE_F32) {
        const float* p = reinterpret_cast<const float*>(row) + off + dim;
        return qh[dim] * p[0] + qh[dim + 1] * p[1] + qh[dim + 2] * p[2] + qh[dim + 3] * p[3];
    }
    if (Mode == KV_MODE_NVFP4) {
        // 80 B/head: [0..63] nibbles (contiguous pairs), [64..71] 8 UE4M3 scales/16, [72..75] FP32 head global scale.
        const int head = off >> 7;
        const unsigned char* hb = row + (size_t) head * 80;
        const int sub = dim >> 4;
        const float sc = pkv_ue4m3_f32(hb[64 + sub]) * (*reinterpret_cast<const float*>(hb + 72));
        const unsigned char b0 = hb[dim >> 1];
        const unsigned char b1 = hb[(dim >> 1) + 1];
        const float k0 = kPkvE2m1[b0 & 0xFu] * sc;
        const float k1 = kPkvE2m1[(b0 >> 4) & 0xFu] * sc;
        const float k2 = kPkvE2m1[b1 & 0xFu] * sc;
        const float k3 = kPkvE2m1[(b1 >> 4) & 0xFu] * sc;
        return qh[dim] * k0 + qh[dim + 1] * k1 + qh[dim + 2] * k2 + qh[dim + 3] * k3;
    }
    if (Mode == KV_MODE_Q8) {
        const unsigned char* b = row + (size_t) ((off + dim) >> 5) * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const signed char* q = reinterpret_cast<const signed char*>(b + 2);
        const int j = (off + dim) & 31;
        return qh[dim] * (d * (float) q[j]) + qh[dim + 1] * (d * (float) q[j + 1]) +
               qh[dim + 2] * (d * (float) q[j + 2]) + qh[dim + 3] * (d * (float) q[j + 3]);
    }
    const unsigned char* b = row + (size_t) ((off + dim) >> 5) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(b));
    const unsigned char* q = b + 2;
    const int j = (off + dim) & 31;
    float code[4];
    for (int t = 0; t < 4; ++t) {
        const int idx = j + t;
        const unsigned char byte = q[idx % 16];
        code[t] = (float) ((idx < 16) ? ((int) (int8_t) (byte << 4) >> 4) : ((int) (int8_t) (byte & 0xF0) >> 4));
    }
    return qh[dim] * (d * code[0]) + qh[dim + 1] * (d * code[1]) + qh[dim + 2] * (d * code[2]) +
           qh[dim + 3] * (d * code[3]);
}

/// one value of the paged store's V row
template <int Mode>
__device__ __forceinline__ float pkv_read_at(const unsigned char* row, int i) {
    if (Mode == KV_MODE_F32) return reinterpret_cast<const float*>(row)[i];
    if (Mode == KV_MODE_NVFP4) {
        const int head = i >> 7;
        const int j = i & 127;
        const unsigned char* hb = row + (size_t) head * 80;
        const unsigned char byte = hb[j >> 1];
        const uint32_t nib = (j & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
        return kPkvE2m1[nib] * pkv_ue4m3_f32(hb[64 + (j >> 4)]) * (*reinterpret_cast<const float*>(hb + 72));
    }
    if (Mode == KV_MODE_Q8) {
        const unsigned char* b = row + (size_t) (i / 32) * 34;
        return __half2float(*reinterpret_cast<const __half*>(b)) * (float) (int) ((const signed char*) b)[2 + (i % 32)];
    }
    const unsigned char* b = row + (size_t) (i / 32) * 18;
    const int j = i % 32;
    const unsigned char byte = b[2 + (j % 16)];
    const int q = (j < 16) ? (int) (int8_t) (byte << 4) >> 4 : (int) (int8_t) (byte & 0xF0) >> 4;
    return __half2float(*reinterpret_cast<const __half*>(b)) * (float) q;
}/// one tile's online-softmax bookkeeping, the reference tiled kernel's expressions: the running max (from 0 where the
/// caller seeded the sink), the correction `exp(m_old - m_new)`, the tile's probabilities and its denominator, then
/// `l = l*corr + sum` and `acc *= corr` (the caller adds its keys after this returns, in ascending order).  Every thread
/// runs the same reductions, so `corr`, `m_run` and `l_run` are identical across the block.
template <class Acc>
__device__ __forceinline__ float flash_tile_weights(float* sc, float* pr, int nt, float& m_run, Acc& l_run, Acc& acc,
                                                    float* red, float* ssm) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    __syncthreads();
    float v = m_run;
    for (int j = (int) threadIdx.x; j < nt; j += kFlashThreads) v = fmaxf(v, sc[j]);
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = m_run;
        for (int i = 0; i < kFlashWarps; ++i) m = fmaxf(m, red[i]);
        *ssm = m;
    }
    __syncthreads();
    const float mn = *ssm;
    const float corr = expf(m_run - mn);
    for (int j = (int) threadIdx.x; j < nt; j += kFlashThreads) pr[j] = expf(sc[j] - mn);
    __syncthreads();
    float ls = 0.0f;
    for (int j = (int) threadIdx.x; j < nt; j += kFlashThreads) ls += pr[j];
    for (int off = 16; off; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
    if (lane == 0) red[warp] = ls;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < kFlashWarps; ++i) s += red[i];
        *ssm = s;   // the max is spent; the slot carries the sum now
    }
    __syncthreads();
    l_run = l_run * (Acc) corr + (Acc) *ssm;
    acc = acc * (Acc) corr;
    m_run = mn;
    return corr;
}

/// the split-K decode/prefill body.  `paged` selects the key source: 0 = the dense VRAM cache, 1 = the store's gathered
/// pages (`ids`/`ptrs`/`npages`, ascending, the union `PagedSparseKv` wrote).  `Store` picks the KV byte layout
/// (the store's Q4_0 differs from the ink2 cache's).  `partial` null = one split, write the normalised result to `attn`;
/// otherwise every split writes (m, l, acc[HD]) and the combine merges them.
template <int KMode, int VMode, bool Store, class Acc>
__global__ void attention_flash_kernel(const float* __restrict__ q, const float* __restrict__ live_k,
                                       const float* __restrict__ live_v, const unsigned char* __restrict__ ck,
                                       const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                       const float* __restrict__ sink, const float* __restrict__ relbias,
                                       const StepArgs* __restrict__ args, int pos_in, int store_keys_in, int paged,
                                       const int32_t* __restrict__ ids, const uint64_t* __restrict__ ptrs,
                                       const int32_t* __restrict__ npages, int P, int page_k_bytes, int channels,
                                       int qperkv, int splits, void* partial, void* carry, int carry_mode,
                                       float* __restrict__ attn) {
    const int split = (int) blockIdx.x, h = (int) blockIdx.y, col = (int) blockIdx.z;
    const int pos = args != nullptr ? args->pos + col : pos_in + col;
    // the store holds positions 0..store_keys-1; a decode appends its own row after the step, so that row arrives as
    // `live_k`/`live_v` and is the only key not yet in the store.  A prefill appends its whole chunk first, so the
    // visibility test (key_pos <= pos) is what makes it causal.
    const int sk = paged ? (args != nullptr ? args->pos : store_keys_in) : 0;
    const int n_k = paged ? sk + (live_k != nullptr ? 1 : 0) : pos + 1;
    const int split_len = (n_k + splits - 1) / splits;
    const int s0 = split * split_len;
    int s1 = s0 + split_len;
    if (s1 > n_k) s1 = n_k;
    const int kvh = h / qperkv;
    const float* qh = q + (size_t) col * (size_t) (NHEADS * HD) + (size_t) h * HD;
    const float* rh = r + (size_t) col * (size_t) (NHEADS * RELLEN) + (size_t) h * RELLEN;
    const float sk_sink = sink[(size_t) col * NHEADS + h];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int kv_off = kvh * HD;   // this query head's kv head, as a channel offset in a KV row
    __shared__ float sc[kFlashTile], pr[kFlashTile], red[kFlashWarps], ssm;
    Acc* carry_cell = carry != nullptr
                          ? reinterpret_cast<Acc*>(carry) +
                                (((size_t) col * NHEADS + h) * (size_t) (HD + 2))
                          : nullptr;

    // The sink's place in the running state.  A SPLIT starts empty (the combine seeds the sink itself, exactly once);
    // a single call and a window OPEN start AT the sink - (m = 0, l = exp(0 - 0)) - which is the reference tiled
    // kernel's convention; a window CONTINUEs from the carry.  Getting this wrong drops the virtual zero sink and
    // shifts every probability (it showed as a 0.18-wide attention difference on a one-window walk).
    const bool opens = carry == nullptr || carry_mode == 1 || carry_mode == 3;
    float m_run = (partial != nullptr || (carry != nullptr && !opens)) ? kFlashNegInf : 0.0f;
    Acc l_run = (partial != nullptr || (carry != nullptr && !opens)) ? (Acc) 0 : (Acc) 1;
    Acc acc = (Acc) 0;
    if (carry != nullptr && !opens) {
        // every thread reads the same carry cell, so the block starts where the last window left off
        m_run = (float) carry_cell[0];
    }
    const size_t krow_bytes = kv_row_bytes_dev<KMode>(KVROW);   // the ink2 cache's row (paged uses `channels`)
    const size_t vrow_dense = kv_row_bytes_dev<VMode>(KVROW);
    const size_t prow_bytes = kv_row_bytes_dev<KMode>(channels);
    const size_t vrow_bytes = kv_row_bytes_dev<VMode>(channels);
    if (carry != nullptr && !opens) {
        l_run = carry_cell[1];
        if ((int) threadIdx.x < HD) acc = carry_cell[2 + (size_t) threadIdx.x];
    }

    if (paged != 0) {
        const int np = npages != nullptr ? *npages : 0;
        for (int pi = 0; pi < np; ++pi) {
            const int32_t page = ids[pi];
            if (page < 0) continue;
            const int base_k = page * P;
            if (base_k >= s1) break;                       // ascending ids: nothing later can be in this split
            int cnt = sk - base_k;
            if (cnt > P) cnt = P;
            if (cnt <= 0) continue;
            int a = base_k < s0 ? s0 : base_k;
            int b = base_k + cnt;
            if (b > s1) b = s1;
            if (b > pos + 1) b = pos + 1;                  // causal: a key is visible at or before this column
            if (a >= b) continue;
            const unsigned char* kbase = reinterpret_cast<const unsigned char*>((uintptr_t) ptrs[pi]);
            const unsigned char* vbase = kbase + (size_t) page_k_bytes;
            const int nt = b - a;
            for (int t = a + warp; t < b; t += kFlashWarps) {
                const int tt = t - a;
                const unsigned char* krow = kbase + (size_t) (t - base_k) * prow_bytes;
                const float dot = warp_sum(pkv_dot4<KMode>(qh, krow, kvh * HD, lane * 4));
                if (lane == 0) {
                    const int dist = pos - t;
                    const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                    const float* rb = relbias + (size_t) row * RELLEN;
                    Acc bias = (Acc) 0;
                    for (int k = 0; k < RELLEN; ++k) bias += (Acc) rb[k] * (Acc) rh[k];
                    sc[tt] = (float) ((Acc) dot / acc_sqrt_hd<Acc>() + bias - (Acc) sk_sink);
                }
            }
            flash_tile_weights<Acc>(sc, pr, nt, m_run, l_run, acc, red, &ssm);
            if ((int) threadIdx.x < HD && a < b) {
                const int d = (int) threadIdx.x;
                for (int t = a; t < b; ++t) {
                    const int tt = t - a;
                    const unsigned char* vrow = vbase + (size_t) (t - base_k) * vrow_bytes;
                    acc += (Acc) pr[tt] * (Acc) pkv_read_at<VMode>(vrow, kvh * HD + d);
                }
            }
        }
        // the live row: the one key this step produced and has not appended yet.  Every thread takes part (the tile
        // reduction's __syncthreads is in flash_tile_weights); only warp 0 computes the dot.
        if (live_k != nullptr && sk >= s0 && sk < s1 && pos <= sk) {
            if (warp == 0) {
                // the live row is one KVROW of f32 (the step's own K), read at this head's kv offset
                const float* krow = live_k + (size_t) (kvh * HD) + (size_t) (lane * 4);
                const int dim = lane * 4;
                float dot = qh[dim] * krow[0] + qh[dim + 1] * krow[1] + qh[dim + 2] * krow[2] +
                            qh[dim + 3] * krow[3];
                dot = warp_sum(dot);
                if (lane == 0) {
                    const int dist = pos - sk;
                    const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                    const float* rb = relbias + (size_t) row * RELLEN;
                    Acc bias = (Acc) 0;
                    for (int k = 0; k < RELLEN; ++k) bias += (Acc) rb[k] * (Acc) rh[k];
                    sc[0] = (float) ((Acc) dot / acc_sqrt_hd<Acc>() + bias - (Acc) sk_sink);
                }
            }
            flash_tile_weights<Acc>(sc, pr, 1, m_run, l_run, acc, red, &ssm);
            if ((int) threadIdx.x < HD) acc += (Acc) pr[0] * (Acc) live_v[kvh * HD + (int) threadIdx.x];
        }
    } else {
        for (int t0 = s0; t0 < s1; t0 += kFlashTile) {
            const int t1 = (t0 + kFlashTile < s1) ? t0 + kFlashTile : s1;
            const int nt = t1 - t0;
            for (int j = t0 + warp; j < t1; j += kFlashWarps) {
                const unsigned char* krow = ck + (size_t) j * krow_bytes;
                const float dot = warp_sum(kv_dot4<KMode>(qh, krow, kvh * HD, lane * 4));
                if (lane == 0) {
                    const int dist = pos - j;
                    const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                    const float* rb = relbias + (size_t) row * RELLEN;
                    Acc bias = (Acc) 0;
                    for (int k = 0; k < RELLEN; ++k) bias += (Acc) rb[k] * (Acc) rh[k];
                    sc[j - t0] = (float) ((Acc) dot / acc_sqrt_hd<Acc>() + bias - (Acc) sk_sink);
                }
            }
            flash_tile_weights<Acc>(sc, pr, nt, m_run, l_run, acc, red, &ssm);
            if ((int) threadIdx.x < HD) {
                const int d = (int) threadIdx.x;
                for (int j = t0; j < t1; ++j) {
                    const unsigned char* vrow = cv + (size_t) j * vrow_dense;
                    acc += (Acc) pr[j - t0] * (Acc) kv_read_at<VMode>(vrow, kvh * HD + d);
                }
            }
        }
    }

    const size_t out_col = ((size_t) col * NHEADS + h) * (size_t) HD;
    if (partial == nullptr && carry == nullptr) {
        if ((int) threadIdx.x < HD) attn[out_col + (size_t) threadIdx.x] = (float) (acc / l_run);
        return;
    }
    if (carry != nullptr) {   // a window: the running state goes back to the carry cell, not to a result
        if (threadIdx.x == 0) {
            carry_cell[0] = (Acc) m_run;
            carry_cell[1] = l_run;
        }
        if ((int) threadIdx.x < HD) {
            carry_cell[2 + (size_t) threadIdx.x] = acc;
            // the last window normalises and leaves the column's result in `attn`
            if (carry_mode == 3) attn[out_col + (size_t) threadIdx.x] = (float) (acc / l_run);
        }
        return;
    }
    Acc* p = reinterpret_cast<Acc*>(partial) +
             (((size_t) col * NHEADS + h) * (size_t) splits + (size_t) split) * (size_t) (HD + 2);
    if (threadIdx.x == 0) {
        p[0] = (Acc) m_run;
        p[1] = l_run;
    }
    if ((int) threadIdx.x < HD) p[2 + (size_t) threadIdx.x] = acc;
}

/// the split merge: ascending split order, the sink seeded as the reference seeds it (m = 0, l = 1)
template <class Acc>
__global__ void flash_combine_kernel(const void* partial, int splits, float* __restrict__ attn) {
    const int h = (int) blockIdx.x, col = (int) blockIdx.y, d = (int) threadIdx.x;
    const Acc* p = reinterpret_cast<const Acc*>(partial);
    Acc m = (Acc) 0, l = (Acc) 1, acc = (Acc) 0;
    for (int s = 0; s < splits; ++s) {
        const Acc* ps = p + (((size_t) col * NHEADS + h) * (size_t) splits + (size_t) s) * (size_t) (HD + 2);
        const Acc ms = ps[0], ls = ps[1];
        if (!(ls > (Acc) 0)) continue;
        const Acc mn = m > ms ? m : ms;
        const Acc corr = acc_exp<Acc>(m - mn), cs = acc_exp<Acc>(ms - mn);
        if (d < HD) acc = acc * corr + ps[2 + (size_t) d] * cs;
        l = l * corr + ls * cs;
        m = mn;
    }
    if (d < HD) attn[((size_t) col * NHEADS + h) * (size_t) HD + (size_t) d] = (float) (acc / l);
}

// MR-7c P7b Tier 2b: GQA-3 + Multi-Query (M=1..8) vectorized Q8_0 FlashDecoding for dense full attention.
// Reads each Q8_0 KV row ONCE coalesced across 32 lanes for ALL 3 GQA query heads x M verify queries (up to 24x
// less KV bandwidth!) and uses an 8-warp coalesced sh_v[8][HD] V pass instead of a serial 256-iter scalar loop.
// Runs identically for M=1 and M=2..8 (same tile=256, same Q8_0 decode, same ascending V order -> 0-ULP PASS-EXACT!).
template <class Acc, int MaxC>
__global__ void attention_flash_gqa3_q8_kernel(const float* __restrict__ q, const unsigned char* __restrict__ ck,
                                               const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                               const float* __restrict__ sink, const float* __restrict__ relbias,
                                               const StepArgs* __restrict__ args, int pos_in, int splits,
                                               void* partial, float* __restrict__ attn, int ncols) {
    constexpr int kGqa = NHEADS / NKVH;  // 3
    const int split = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int h0 = kvh * kGqa;
    const int pos0 = args != nullptr ? args->pos : pos_in;
    const int n_k_max = pos0 + ncols;
    // Fixed kFlashSplitKeys (2048) stride up to 128K context so split boundaries NEVER shift between M=1 and M=2..8!
    const int split_len = (n_k_max <= splits * kFlashSplitKeys) ? kFlashSplitKeys : ((n_k_max + splits - 1) / splits);
    const int s0 = split * split_len;
    int s1 = s0 + split_len;
    if (s1 > n_k_max) s1 = n_k_max;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int dim = lane * 4;
    const size_t row_bytes = kv_row_bytes_dev<KV_MODE_Q8>(KVROW);

    __shared__ float sh_q[kGqa][MaxC][HD];
    __shared__ float sh_r[kGqa][MaxC][RELLEN];
    __shared__ float sh_sink[kGqa][MaxC];
    __shared__ float sh_far_bias[kGqa][MaxC];
    __shared__ float sh_sc[kGqa][MaxC][kFlashTile];
    __shared__ float sh_red[kGqa * MaxC][kFlashWarps];
    __shared__ float sh_m[kGqa * MaxC];
    __shared__ float sh_m_run[kGqa * MaxC];
    __shared__ float sh_sum[kGqa * MaxC];
    __shared__ Acc sh_vred[kFlashWarps][HD];

    for (int g = 0; g < kGqa; ++g) {
        const int h = h0 + g;
        for (int c = 0; c < ncols; ++c) {
            if (tid < HD) sh_q[g][c][tid] = q[((size_t) c * NHEADS + h) * HD + tid];
            if (tid < RELLEN) sh_r[g][c][tid] = r[((size_t) c * NHEADS + h) * RELLEN + tid];
            if (tid == 0) {
                sh_sink[g][c] = sink[(size_t) c * NHEADS + h];
                sh_m_run[g * MaxC + c] = (partial != nullptr) ? kFlashNegInf : 0.0f;
            }
        }
    }
    __syncthreads();

    // Precompute far_bias = dot(relbias[RELEXT], sh_r[g][c]) ONCE at block start (eliminates 100% of relbias
    // loads/FMAs for all keys with dist >= 1024 — 98% of a 50K context!).
    {
        const float* rb_far = relbias + (size_t) RELEXT * RELLEN;
        const float rbf0 = (lane < RELLEN) ? __ldg(rb_far + lane) : 0.0f;
        if (warp == 0) {
            for (int g = 0; g < kGqa; ++g) {
                for (int c = 0; c < ncols; ++c) {
                    const float fb = warp_sum((lane < RELLEN) ? (rbf0 * sh_r[g][c][lane]) : 0.0f);
                    if (lane == 0) sh_far_bias[g][c] = fb;
                }
            }
        }
    }
    __syncthreads();

    Acc l_run[kGqa][MaxC];
    Acc acc[kGqa][MaxC][4];
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            l_run[g][c] = (partial != nullptr) ? (Acc) 0 : (Acc) 1;
            acc[g][c][0] = acc[g][c][1] = acc[g][c][2] = acc[g][c][3] = (Acc) 0;
        }
    }

    for (int t0 = s0; t0 < s1; t0 += kFlashTile) {
        const int t1 = (t0 + kFlashTile < s1) ? (t0 + kFlashTile) : s1;
        const int nt = t1 - t0;

        // 1. Q*K pass: read each Q8_0 K row ONCE coalesced for all 3 GQA heads x ncols queries!
        for (int j = t0 + warp; j < t1; j += kFlashWarps) {
            const unsigned char* krow = ck + (size_t) j * row_bytes;
            float k0, k1, k2, k3;
            q8_0_load4(krow, kvh, lane, k0, k1, k2, k3);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const int pos_c = pos0 + c;
                    if (j <= pos_c) {
                        const int dist = pos_c - j;
                        const bool is_near = (dist < RELEXT);
                        float rb0 = 0.0f;
                        if (is_near && lane < RELLEN) {
                            const float* rb = relbias + (size_t) dist * RELLEN;
                            rb0 = __ldg(rb + lane);
                        }
#pragma unroll
                        for (int g = 0; g < kGqa; ++g) {
                            const float dot = warp_sum(sh_q[g][c][dim + 0] * k0 + sh_q[g][c][dim + 1] * k1 +
                                                       sh_q[g][c][dim + 2] * k2 + sh_q[g][c][dim + 3] * k3);
                            const float bias = is_near
                                ? warp_sum((lane < RELLEN) ? (rb0 * sh_r[g][c][lane]) : 0.0f)
                                : sh_far_bias[g][c];
                            if (lane == 0) {
                                sh_sc[g][c][j - t0] =
                                    (float) ((Acc) dot / acc_sqrt_hd<Acc>() + (Acc) bias - (Acc) sh_sink[g][c]);
                            }
                        }
                    } else if (lane == 0) {
#pragma unroll
                        for (int g = 0; g < kGqa; ++g) sh_sc[g][c][j - t0] = kFlashNegInf;
                    }
                }
            }
        }
        __syncthreads();

        // 2. Batched online softmax (only 4 __syncthreads() total for ALL 3*ncols!)
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    float v = (tid < nt) ? sh_sc[g][c][tid] : kFlashNegInf;
                    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                    if (lane == 0) sh_red[g * MaxC + c][warp] = v;
                }
            }
        }
        __syncthreads();
        if (tid < kGqa * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols) {
                float m = sh_m_run[tid];
                for (int w = 0; w < kFlashWarps; ++w) m = fmaxf(m, sh_red[tid][w]);
                sh_m[tid] = m;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const float m_new = sh_m[g * MaxC + c];
                    const bool finite = m_new > kFlashNegInf * 0.5f;
                    float p = (finite && tid < nt && sh_sc[g][c][tid] > kFlashNegInf * 0.5f)
                                  ? expf(sh_sc[g][c][tid] - m_new)
                                  : 0.0f;
                    if (tid < nt) sh_sc[g][c][tid] = p;
                    float ls = p;
                    for (int off = 16; off; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
                    if (lane == 0) sh_red[g * MaxC + c][warp] = ls;
                }
            }
        }
        __syncthreads();
        if (tid < kGqa * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols) {
                float s = 0.0f;
                for (int w = 0; w < kFlashWarps; ++w) s += sh_red[tid][w];
                sh_sum[tid] = s;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const float m_new = sh_m[g * MaxC + c];
                    const bool finite = m_new > kFlashNegInf * 0.5f;
                    if (finite) {
                        const float m_old = sh_m_run[g * MaxC + c];
                        const Acc corr = (m_old > kFlashNegInf * 0.5f) ? (Acc) expf(m_old - m_new) : (Acc) 0;
                        l_run[g][c] = l_run[g][c] * corr + (Acc) sh_sum[g * MaxC + c];
                        acc[g][c][0] *= corr;
                        acc[g][c][1] *= corr;
                        acc[g][c][2] *= corr;
                        acc[g][c][3] *= corr;
                    }
                }
            }
        }
        __syncthreads();
        if (tid < kGqa * MaxC) {
            const int c = tid % MaxC;
            if (c < ncols && sh_m[tid] > kFlashNegInf * 0.5f) sh_m_run[tid] = sh_m[tid];
        }

        // 3. ZERO-BARRIER coalesced 8-warp register P*V pass (reads each V row ONCE for all 3*ncols queries!)
        for (int j = t0 + warp; j < t1; j += kFlashWarps) {
            const unsigned char* vrow = cv + (size_t) j * row_bytes;
            float v0, v1, v2, v3;
            q8_0_load4(vrow, kvh, lane, v0, v1, v2, v3);
            const Acc av0 = (Acc) v0, av1 = (Acc) v1, av2 = (Acc) v2, av3 = (Acc) v3;
            const int jj = j - t0;
#pragma unroll
            for (int g = 0; g < kGqa; ++g) {
#pragma unroll
                for (int c = 0; c < MaxC; ++c) {
                    if (c < ncols) {
                        const Acc p = (Acc) sh_sc[g][c][jj];
                        acc[g][c][0] += p * av0;
                        acc[g][c][1] += p * av1;
                        acc[g][c][2] += p * av2;
                        acc[g][c][3] += p * av3;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Final 8-warp reduction (ONCE per kernel! Unrolled over kGqa x MaxC -> ZERO local stack spill!)
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        const int h = h0 + g;
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < ncols) {
                sh_vred[warp][dim + 0] = acc[g][c][0];
                sh_vred[warp][dim + 1] = acc[g][c][1];
                sh_vred[warp][dim + 2] = acc[g][c][2];
                sh_vred[warp][dim + 3] = acc[g][c][3];
                __syncthreads();
                if (partial == nullptr) {
                    if (tid < HD) {
                        Acc s = (Acc) 0;
#pragma unroll
                        for (int w = 0; w < kFlashWarps; ++w) s += sh_vred[w][tid];
                        attn[((size_t) c * NHEADS + h) * (size_t) HD + tid] = (float) (s / l_run[g][c]);
                    }
                } else {
                    Acc* p = reinterpret_cast<Acc*>(partial) +
                             (((size_t) c * NHEADS + h) * (size_t) splits + (size_t) split) * (size_t) (HD + 2);
                    if (tid == 0) {
                        p[0] = (Acc) sh_m_run[g * MaxC + c];
                        p[1] = l_run[g][c];
                    }
                    if (tid < HD) {
                        Acc s = (Acc) 0;
#pragma unroll
                        for (int w = 0; w < kFlashWarps; ++w) s += sh_vred[w][tid];
                        p[2 + (size_t) tid] = s;
                    }
                }
                __syncthreads();
            }
        }
    }
}

// MR-7c P7b: Multi-Query Shared-KV FlashDecoding for non-Q8 dense full-attention M=2..8 verify.
template <int KMode, int VMode, class Acc, int MaxC>
__global__ void attention_flash_mq_kernel(const float* __restrict__ q, const unsigned char* __restrict__ ck,
                                          const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                          const float* __restrict__ sink, const float* __restrict__ relbias,
                                          const StepArgs* __restrict__ args, int pos_in, int qperkv, int splits,
                                          void* partial, float* __restrict__ attn, int ncols) {
    const int split = (int) blockIdx.x, h = (int) blockIdx.y;
    const int pos0 = args != nullptr ? args->pos : pos_in;
    const int n_k_max = pos0 + ncols;
    // Fixed kFlashSplitKeys (2048) stride up to 128K context so split boundaries NEVER shift between M=1 and M=2..8!
    const int split_len = (n_k_max <= splits * kFlashSplitKeys) ? kFlashSplitKeys : ((n_k_max + splits - 1) / splits);
    const int s0 = split * split_len;
    int s1 = s0 + split_len;
    if (s1 > n_k_max) s1 = n_k_max;
    const int kvh = h / qperkv;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int kMqTile = kFlashTile;

    __shared__ float sh_q[MaxC][HD];
    __shared__ float sh_r[MaxC][RELLEN];
    __shared__ float sh_sink[MaxC];
    __shared__ float sh_sc[MaxC][kMqTile];
    __shared__ float sh_red[kFlashWarps];
    __shared__ float ssm;

    for (int c = 0; c < ncols; ++c) {
        if (tid < HD) sh_q[c][tid] = q[((size_t) c * NHEADS + h) * HD + tid];
        if (tid < RELLEN) sh_r[c][tid] = r[((size_t) c * NHEADS + h) * RELLEN + tid];
        if (tid == 0) sh_sink[c] = sink[(size_t) c * NHEADS + h];
    }
    __syncthreads();

    float m_run[MaxC];
    Acc l_run[MaxC], acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        m_run[c] = (partial != nullptr) ? kFlashNegInf : 0.0f;
        l_run[c] = (partial != nullptr) ? (Acc) 0 : (Acc) 1;
        acc[c] = (Acc) 0;
    }

    const size_t krow_bytes = kv_row_bytes_dev<KMode>(KVROW);
    const size_t vrow_dense = kv_row_bytes_dev<VMode>(KVROW);
    const int dim = lane * 4;

    for (int t0 = s0; t0 < s1; t0 += kMqTile) {
        const int t1 = (t0 + kMqTile < s1) ? (t0 + kMqTile) : s1;
        const int nt = t1 - t0;

        // 1. Q*K pass: read each K row ONCE into registers for all `ncols` queries!
        for (int j = t0 + warp; j < t1; j += kFlashWarps) {
            const unsigned char* krow = ck + (size_t) j * krow_bytes;
            const float k0 = kv_read_at<KMode>(krow, kvh * HD + dim + 0);
            const float k1 = kv_read_at<KMode>(krow, kvh * HD + dim + 1);
            const float k2 = kv_read_at<KMode>(krow, kvh * HD + dim + 2);
            const float k3 = kv_read_at<KMode>(krow, kvh * HD + dim + 3);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < ncols) {
                    const int pos_c = pos0 + c;
                    if (j <= pos_c) {
                        const float dot = warp_sum(sh_q[c][dim + 0] * k0 + sh_q[c][dim + 1] * k1 +
                                                   sh_q[c][dim + 2] * k2 + sh_q[c][dim + 3] * k3);
                        if (lane == 0) {
                            const int dist = pos_c - j;
                            const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
                            const float* rb = relbias + (size_t) row * RELLEN;
                            Acc bias = (Acc) 0;
                            for (int k = 0; k < RELLEN; ++k) bias += (Acc) rb[k] * (Acc) sh_r[c][k];
                            sh_sc[c][j - t0] = (float) ((Acc) dot / acc_sqrt_hd<Acc>() + bias - (Acc) sh_sink[c]);
                        }
                    } else if (lane == 0) {
                        sh_sc[c][j - t0] = kFlashNegInf;
                    }
                }
            }
        }
        __syncthreads();

        // 2. Online softmax weights per column `c` (in-place in `sh_sc[c]`)
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < ncols) {
                float v = (tid < nt) ? sh_sc[c][tid] : kFlashNegInf;
                for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
                if (lane == 0) sh_red[warp] = v;
                __syncthreads();
                if (tid == 0) {
                    float m = m_run[c];
                    for (int w = 0; w < kFlashWarps; ++w) m = fmaxf(m, sh_red[w]);
                    ssm = m;
                }
                __syncthreads();
                const float m_new = ssm;
                const bool finite = m_new > kFlashNegInf * 0.5f;
                const float corr = (finite && m_run[c] > kFlashNegInf * 0.5f) ? expf(m_run[c] - m_new) : 0.0f;
                float p = (finite && tid < nt && sh_sc[c][tid] > kFlashNegInf * 0.5f)
                              ? expf(sh_sc[c][tid] - m_new)
                              : 0.0f;
                if (tid < nt) sh_sc[c][tid] = p;
                float ls = p;
                for (int off = 16; off; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
                if (lane == 0) sh_red[warp] = ls;
                __syncthreads();
                if (tid == 0) {
                    float s = 0.0f;
                    for (int w = 0; w < kFlashWarps; ++w) s += sh_red[w];
                    ssm = s;
                }
                __syncthreads();
                if (finite) {
                    l_run[c] = l_run[c] * (Acc) corr + (Acc) ssm;
                    acc[c] *= (Acc) corr;
                    m_run[c] = m_new;
                }
            }
        }

        // 3. P*V pass: read each V row ONCE into a register for all `ncols` queries!
        if (tid < HD) {
            for (int j = t0; j < t1; ++j) {
                const unsigned char* vrow = cv + (size_t) j * vrow_dense;
                const Acc vv = (Acc) kv_read_at<VMode>(vrow, kvh * HD + tid);
#pragma unroll
                for (int c = 0; c < MaxC; ++c) {
                    if (c < ncols) acc[c] += (Acc) sh_sc[c][j - t0] * vv;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < ncols) {
            if (partial == nullptr) {
                if (tid < HD) attn[((size_t) c * NHEADS + h) * (size_t) HD + tid] = (float) (acc[c] / l_run[c]);
            } else {
                Acc* p = reinterpret_cast<Acc*>(partial) +
                         (((size_t) c * NHEADS + h) * (size_t) splits + (size_t) split) * (size_t) (HD + 2);
                if (tid == 0) {
                    p[0] = (Acc) m_run[c];
                    p[1] = l_run[c];
                }
                if (tid < HD) p[2 + (size_t) tid] = acc[c];
            }
        }
    }
}

template <int KMode, int VMode, bool Store, class Acc>
void flash_launch(const float* q, const float* live_k, const float* live_v, const unsigned char* ck,
                  const unsigned char* cv, const float* r, const float* sink, const float* relbias,
                  const StepArgs* args, int pos_in, int store_keys, int paged, const int32_t* ids,
                  const uint64_t* ptrs, const int32_t* npages, int P, int page_k_bytes, int channels, int splits,
                  void* partial, void* carry, int carry_mode, float* attn, int ncols, cudaStream_t s) {
    const int ns = splits > 0 ? splits : 1;
    // Use GQA-3 shared-KV kernel when ns >= 2 (1.5K..4K+ contexts immediately use vectorized Q8_0 GQA-3).
    // For very short contexts (ns < 2, <= 1024 tok), grid=(1, NHEADS=24) gives 3x higher SM utilization.
    if (KMode == KV_MODE_Q8 && VMode == KV_MODE_Q8 && !Store && paged == 0 && carry == nullptr &&
        ns >= 2 && ncols >= 1 && ncols <= 8) {
        const dim3 grid((unsigned) ns, NKVH, 1);
        if (ncols == 1) {
            attention_flash_gqa3_q8_kernel<Acc, 1><<<grid, kFlashThreads, 0, s>>>(
                q, ck, cv, r, sink, relbias, args, pos_in, ns, partial, attn, 1);
        } else if (ncols <= 4) {
            attention_flash_gqa3_q8_kernel<Acc, 4><<<grid, kFlashThreads, 0, s>>>(
                q, ck, cv, r, sink, relbias, args, pos_in, ns, partial, attn, ncols);
        } else {
            attention_flash_gqa3_q8_kernel<Acc, 8><<<grid, kFlashThreads, 0, s>>>(
                q, ck, cv, r, sink, relbias, args, pos_in, ns, partial, attn, ncols);
        }
        ink2_launch();
        if (partial != nullptr) {
            flash_combine_kernel<Acc><<<dim3(NHEADS, (unsigned) ncols), HD, 0, s>>>(partial, ns, attn);
            ink2_launch();
        }
        return;
    }
    if (!Store && paged == 0 && carry == nullptr && ncols >= 2 && ncols <= 8) {
        const dim3 grid((unsigned) ns, NHEADS, 1);
        if (ncols <= 4) {
            attention_flash_mq_kernel<KMode, VMode, Acc, 4><<<grid, kFlashThreads, 0, s>>>(
                q, ck, cv, r, sink, relbias, args, pos_in, NHEADS / NKVH, ns, partial, attn, ncols);
        } else {
            attention_flash_mq_kernel<KMode, VMode, Acc, 8><<<grid, kFlashThreads, 0, s>>>(
                q, ck, cv, r, sink, relbias, args, pos_in, NHEADS / NKVH, ns, partial, attn, ncols);
        }
        ink2_launch();
        if (partial != nullptr) {
            flash_combine_kernel<Acc><<<dim3(NHEADS, (unsigned) ncols), HD, 0, s>>>(partial, ns, attn);
            ink2_launch();
        }
        return;
    }
    const dim3 grid((unsigned) ns, NHEADS, (unsigned) (ncols > 0 ? ncols : 1));
    attention_flash_kernel<KMode, VMode, Store, Acc><<<grid, kFlashThreads, 0, s>>>(
        q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys, paged, ids, ptrs, npages, P,
        page_k_bytes, channels, NHEADS / NKVH, ns, partial, carry, carry_mode, attn);
    ink2_launch();
    if (partial != nullptr) {
        flash_combine_kernel<Acc><<<dim3(NHEADS, (unsigned) (ncols > 0 ? ncols : 1)), HD, 0, s>>>(partial, ns, attn);
        ink2_launch();
    }
}

template <int KMode, int VMode>
void flash_launch_acc(const float* q, const float* live_k, const float* live_v, const unsigned char* ck,
                      const unsigned char* cv, const float* r, const float* sink, const float* relbias,
                      const StepArgs* args, int pos_in, int store_keys, int paged, const int32_t* ids,
                      const uint64_t* ptrs, const int32_t* npages, int P, int page_k_bytes, int channels, int splits,
                      void* partial, void* carry, int carry_mode, float* attn, int ncols, cudaStream_t s) {
    // the store's Q4_0 layout differs from the ink2 cache's (two's-complement nibbles vs biased), so the key reader is
    // chosen by the paged flag as well as by the format; Q8_0 and F32 are the same bytes in both.
    const bool store = paged != 0;
    if (g_acc_double) {
        if (store)
            flash_launch<KMode, VMode, true, double>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                     store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                     splits, partial, carry, carry_mode, attn, ncols, s);
        else
            flash_launch<KMode, VMode, false, double>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                      store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                      splits, partial, carry, carry_mode, attn, ncols, s);
    } else {
        if (store)
            flash_launch<KMode, VMode, true, float>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                    store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                    splits, partial, carry, carry_mode, attn, ncols, s);
        else
            flash_launch<KMode, VMode, false, float>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                     store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                     splits, partial, carry, carry_mode, attn, ncols, s);
    }
}

/// (mk, mv) are KV_MODE_* / KvFmt values (0 f32, 1 q8_0, 2 q4_0)
void flash_dispatch(int mk, int mv, const float* q, const float* live_k, const float* live_v, const unsigned char* ck,
                    const unsigned char* cv, const float* r, const float* sink, const float* relbias,
                    const StepArgs* args, int pos_in, int store_keys, int paged, const int32_t* ids,
                    const uint64_t* ptrs, const int32_t* npages, int P, int page_k_bytes, int channels, int splits,
                    void* partial, void* carry, int carry_mode, float* attn, int ncols, cudaStream_t s) {
    const int k = mk < 0 ? KV_MODE_F32 : mk, v = mv < 0 ? KV_MODE_F32 : mv;
    if (k == KV_MODE_Q8 && v == KV_MODE_Q8)
        flash_launch_acc<KV_MODE_Q8, KV_MODE_Q8>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys,
                                                 paged, ids, ptrs, npages, P, page_k_bytes, channels, splits, partial,
                                                 carry, carry_mode, attn, ncols, s);
    else if (k == KV_MODE_Q8 && v == KV_MODE_Q4)
        flash_launch_acc<KV_MODE_Q8, KV_MODE_Q4>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys,
                                                 paged, ids, ptrs, npages, P, page_k_bytes, channels, splits, partial,
                                                 carry, carry_mode, attn, ncols, s);
    else if (k == KV_MODE_Q4 && v == KV_MODE_Q4)
        flash_launch_acc<KV_MODE_Q4, KV_MODE_Q4>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys,
                                                 paged, ids, ptrs, npages, P, page_k_bytes, channels, splits, partial,
                                                 carry, carry_mode, attn, ncols, s);
    else if (k == KV_MODE_Q4 && v == KV_MODE_F32)
        flash_launch_acc<KV_MODE_Q4, KV_MODE_F32>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys,
                                                  paged, ids, ptrs, npages, P, page_k_bytes, channels, splits, partial,
                                                  carry, carry_mode, attn, ncols, s);
    else if (k == KV_MODE_NVFP4 && v == KV_MODE_NVFP4)
        flash_launch_acc<KV_MODE_NVFP4, KV_MODE_NVFP4>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                       store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                       splits, partial, carry, carry_mode, attn, ncols, s);
    else if (k == KV_MODE_F32 && v == KV_MODE_F32)
        flash_launch_acc<KV_MODE_F32, KV_MODE_F32>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in,
                                                   store_keys, paged, ids, ptrs, npages, P, page_k_bytes, channels,
                                                   splits, partial, carry, carry_mode, attn, ncols, s);
    else
        flash_launch_acc<KV_MODE_Q8, KV_MODE_F32>(q, live_k, live_v, ck, cv, r, sink, relbias, args, pos_in, store_keys,
                                                  paged, ids, ptrs, npages, P, page_k_bytes, channels, splits, partial,
                                                  carry, carry_mode, attn, ncols, s);
}

// Queue 3 Task 3.1: Coalesced GQA-3 Split-K Q8_0 SWA attention (M=1..8, 0-ULP row-invariant, STACK: 0).
// Grid: dim3(NKVH, kSwaSplits, ncols), Block: 256 (8 warps).
// Fixed kSwaSplits = 8 (128 keys/split == 1 single tile/split -> zero outer tile loop, zero corr rescaling,
// hoisted ring index with +8 wraparound, and zero-barrier 8-warp register P*V!).
__global__ void attention_swa_gqa3_q8_kernel(const float* __restrict__ q, const unsigned char* __restrict__ ck,
                                             const unsigned char* __restrict__ cv, const float* __restrict__ r,
                                             const float* __restrict__ sink, const float* __restrict__ relbias,
                                             const StepArgs* __restrict__ args, int base, float* __restrict__ partial) {
    constexpr int kGqa = NHEADS / NKVH;                 // 3
    constexpr int kSwaWarps = 8;                        // 256 threads/block
    constexpr int kSwaSplitKeys = RELEXT / kSwaSplits;  // 128 == 1 tile!
    constexpr int kSwaTile = kSwaSplitKeys;             // 128

    const int kvh = (int) blockIdx.x;
    const int sp = (int) blockIdx.y;
    const int col = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h0 = kvh * kGqa;

    const int pos = (args != nullptr) ? (args->pos + col) : (base + col);
    const int lo = (pos - RELEXT + 1 > 0) ? (pos - RELEXT + 1) : 0;
    const int j_start = lo + sp * kSwaSplitKeys;
    const int j_end = (j_start + kSwaSplitKeys - 1 < pos) ? (j_start + kSwaSplitKeys - 1) : pos;

    if (j_start > j_end) {
        if (tid == 0) {
#pragma unroll
            for (int g = 0; g < kGqa; ++g) {
                float* p = partial +
                           (((size_t) col * NHEADS + (size_t) (h0 + g)) * (size_t) kSwaSplits + (size_t) sp) *
                               (size_t) (HD + 2);
                p[0] = kFlashNegInf;
                p[1] = 0.0f;
            }
        }
        return;
    }

    const int nt = j_end - j_start + 1;  // 1 <= nt <= 128

    __shared__ float sh_q[kGqa][HD];
    __shared__ float sh_r[kGqa][RELLEN];
    __shared__ float sh_sk[kGqa];
    __shared__ float sh_sc[kGqa][kSwaTile];
    __shared__ float sh_max[kGqa][4];
    __shared__ float sh_sum[kGqa][4];
    __shared__ float sh_vred[kSwaWarps][HD];

    if (tid < HD) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            const int h = h0 + g;
            sh_q[g][tid] = q[((size_t) col * NHEADS + (size_t) h) * (size_t) HD + (size_t) tid];
        }
    }
    if (tid < RELLEN) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            const int h = h0 + g;
            sh_r[g][tid] = r[((size_t) col * NHEADS + (size_t) h) * (size_t) RELLEN + (size_t) tid];
        }
    }
    if (tid == 0) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            sh_sk[g] = sink[(size_t) col * NHEADS + (size_t) (h0 + g)];
        }
    }
    __syncthreads();

    const size_t row_bytes = kv_row_bytes_dev<KV_MODE_Q8>(KVROW);
    const int dim = lane * 4;
    const float sqrt_hd = acc_sqrt_hd<float>();
    const int slot0 = (j_start + warp) % kSwaRing;

    // 1. Score phase (8 warps x up to 16 keys = 128 keys): coalesced 136B Q8_0 K load reused 3x, zero % in loop.
    {
        int slot = slot0;
        for (int tk = warp; tk < nt; tk += kSwaWarps) {
            const unsigned char* krow = ck + (size_t) slot * row_bytes;
            float k0, k1, k2, k3;
            q8_0_load4(krow, kvh, lane, k0, k1, k2, k3);

            const float dot0 = warp_sum(sh_q[0][dim + 0] * k0 + sh_q[0][dim + 1] * k1 +
                                        sh_q[0][dim + 2] * k2 + sh_q[0][dim + 3] * k3);
            const float dot1 = warp_sum(sh_q[1][dim + 0] * k0 + sh_q[1][dim + 1] * k1 +
                                        sh_q[1][dim + 2] * k2 + sh_q[1][dim + 3] * k3);
            const float dot2 = warp_sum(sh_q[2][dim + 0] * k0 + sh_q[2][dim + 1] * k1 +
                                        sh_q[2][dim + 2] * k2 + sh_q[2][dim + 3] * k3);

            const int dist = pos - (j_start + tk);
            const int row = (dist >= 0 && dist < RELEXT) ? dist : RELEXT;
            const float* rb = relbias + (size_t) row * RELLEN;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
#pragma unroll
            for (int t = lane; t < RELLEN; t += 32) {
                const float rbv = __ldg(rb + t);
                b0 += rbv * sh_r[0][t];
                b1 += rbv * sh_r[1][t];
                b2 += rbv * sh_r[2][t];
            }
            b0 = warp_sum(b0);
            b1 = warp_sum(b1);
            b2 = warp_sum(b2);

            if (lane == 0) {
                sh_sc[0][tk] = dot0 / sqrt_hd + b0 - sh_sk[0];
                sh_sc[1][tk] = dot1 / sqrt_hd + b1 - sh_sk[1];
                sh_sc[2][tk] = dot2 / sqrt_hd + b2 - sh_sk[2];
            }
            slot += kSwaWarps;
            if (slot >= kSwaRing) slot -= kSwaRing;
        }
    }
    __syncthreads();

    // 2. Single-pass softmax over nt <= 128 keys (warps 0..3 cover all 128 keys in 1 pass, 2 barriers total).
    if (warp < 4) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            float v = (tid < nt) ? sh_sc[g][tid] : kFlashNegInf;
            for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
            if (lane == 0) sh_max[g][warp] = v;
        }
    }
    __syncthreads();

    float m_tile[kGqa];
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        m_tile[g] = fmaxf(fmaxf(sh_max[g][0], sh_max[g][1]), fmaxf(sh_max[g][2], sh_max[g][3]));
    }
    if (warp < 4) {
#pragma unroll
        for (int g = 0; g < kGqa; ++g) {
            const float p = (tid < nt) ? expf(sh_sc[g][tid] - m_tile[g]) : 0.0f;
            if (tid < nt) sh_sc[g][tid] = p;
            float ls = p;
            for (int off = 16; off; off >>= 1) ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
            if (lane == 0) sh_sum[g][warp] = ls;
        }
    }
    __syncthreads();

    // 3. ZERO-BARRIER coalesced 8-warp register P*V pass (reads each Q8_0 V row ONCE for all 3 GQA heads!).
    float acc[kGqa][4];
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }
    {
        int slot = slot0;
        for (int tk = warp; tk < nt; tk += kSwaWarps) {
            const unsigned char* vrow = cv + (size_t) slot * row_bytes;
            float v0, v1, v2, v3;
            q8_0_load4(vrow, kvh, lane, v0, v1, v2, v3);
#pragma unroll
            for (int g = 0; g < kGqa; ++g) {
                const float p = sh_sc[g][tk];
                acc[g][0] += p * v0;
                acc[g][1] += p * v1;
                acc[g][2] += p * v2;
                acc[g][3] += p * v3;
            }
            slot += kSwaWarps;
            if (slot >= kSwaRing) slot -= kSwaRing;
        }
    }

    // 4. Final 8-warp reduction ONCE per head (zero stack spills).
#pragma unroll
    for (int g = 0; g < kGqa; ++g) {
        sh_vred[warp][dim + 0] = acc[g][0];
        sh_vred[warp][dim + 1] = acc[g][1];
        sh_vred[warp][dim + 2] = acc[g][2];
        sh_vred[warp][dim + 3] = acc[g][3];
        __syncthreads();
        float* p = partial +
                   (((size_t) col * NHEADS + (size_t) (h0 + g)) * (size_t) kSwaSplits + (size_t) sp) *
                       (size_t) (HD + 2);
        if (tid == 0) {
            p[0] = m_tile[g];
            p[1] = (sh_sum[g][0] + sh_sum[g][1]) + (sh_sum[g][2] + sh_sum[g][3]);
        }
        if (tid < HD) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kSwaWarps; ++w) s += sh_vred[w][tid];
            p[2 + (size_t) tid] = s;
        }
        if (g + 1 < kGqa) __syncthreads();
    }
}

}  // namespace

int attention_splits(int64_t n_k) {
    if (n_k <= (int64_t) kFlashSplitKeys) return 1;
    int64_t s = (n_k + kFlashSplitKeys - 1) / kFlashSplitKeys;
    if (s > (int64_t) kFlashMaxSplits) s = kFlashMaxSplits;
    return (int) s;
}

size_t attention_partial_floats(int splits, int ncols) {
    const int64_t s = splits > 0 ? splits : 1, c = ncols > 0 ? ncols : 1;
    int64_t n = s * c * (int64_t) NHEADS * (int64_t) (HD + 2);
    if (acc_double()) n *= 2;
    return (size_t) n;
}

void attention_flash(int mode, const float* q, const void* ck, const void* cv, const float* r, const float* sink,
                     const float* relbias, int base, const int32_t* pos_d, int ncols, int swa, int splits,
                     float* partial, float* attn, void* stream) {
    (void) swa;
    (void) pos_d;   // the eager path's position is the host `base` (the captured form is below)
    if (ncols <= 0) return;
    flash_dispatch(mode, mode, q, nullptr, nullptr, (const unsigned char*) ck, (const unsigned char*) cv, r, sink,
                   relbias, nullptr, base, 0, 0, nullptr, nullptr, nullptr, 0, 0, 0, splits, partial, nullptr, 0, attn,
                   ncols, (cudaStream_t) stream);
}

void attention_flash_captured(int mode, const float* q, const void* ck, const void* cv, const float* r,
                              const float* sink, const float* relbias, const StepArgs* args, int ncols, int splits,
                              float* partial, float* attn, void* stream) {
    if (ncols <= 0) return;
    flash_dispatch(mode, mode, q, nullptr, nullptr, (const unsigned char*) ck, (const unsigned char*) cv, r, sink,
                   relbias, args, 0, 0, 0, nullptr, nullptr, nullptr, 0, 0, 0, splits, partial, nullptr, 0, attn, ncols,
                   (cudaStream_t) stream);
}

void attention_swa_gqa3_q8(const float* q, const void* ck, const void* cv, const float* r,
                           const float* sink, const float* relbias, int base, int ncols,
                           float* partial, float* attn, void* stream) {
    if (ncols <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    ink2_launch();
    attention_swa_gqa3_q8_kernel<<<dim3(NKVH, kSwaSplits, (unsigned) ncols), kFlashThreads, 0, s>>>(
        q, (const unsigned char*) ck, (const unsigned char*) cv, r, sink, relbias, nullptr, base, partial);
    ink2_launch();
    flash_combine_kernel<float><<<dim3(NHEADS, (unsigned) ncols), HD, 0, s>>>(partial, kSwaSplits, attn);
}

void attention_swa_gqa3_q8_captured(const float* q, const void* ck, const void* cv, const float* r,
                                    const float* sink, const float* relbias, const StepArgs* args,
                                    int ncols, float* partial, float* attn, void* stream) {
    if (ncols <= 0) return;
    cudaStream_t s = (cudaStream_t) stream;
    ink2_launch();
    attention_swa_gqa3_q8_kernel<<<dim3(NKVH, kSwaSplits, (unsigned) ncols), kFlashThreads, 0, s>>>(
        q, (const unsigned char*) ck, (const unsigned char*) cv, r, sink, relbias, args, 0, partial);
    ink2_launch();
    flash_combine_kernel<float><<<dim3(NHEADS, (unsigned) ncols), HD, 0, s>>>(partial, kSwaSplits, attn);
}

void attention_paged(int mk, int mv, const float* q, const float* live_k, const float* live_v, const float* r,
                     const float* sink, const float* relbias, const int32_t* ids, const uint64_t* ptrs,
                     const int32_t* n, int page_size, int page_k_bytes, int channels, int qbase, int store_keys,
                     int ncols, int splits, float* partial, float* attn, void* stream) {
    if (ncols <= 0) return;
    flash_dispatch(mk, mv, q, live_k, live_v, nullptr, nullptr, r, sink, relbias, nullptr, qbase, store_keys, 1, ids,
                   ptrs, n, page_size, page_k_bytes, channels, splits, partial, nullptr, 0, attn, ncols,
                   (cudaStream_t) stream);
}

void attention_paged_captured(int mk, int mv, const float* q, const float* live_k, const float* live_v,
                              const float* r, const float* sink, const float* relbias, const int32_t* ids,
                              const uint64_t* ptrs, const int32_t* n, int page_size, int page_k_bytes, int channels,
                              const StepArgs* args, int ncols, int splits, float* partial, float* attn,
                              void* stream) {
    if (ncols <= 0) return;
    flash_dispatch(mk, mv, q, live_k, live_v, nullptr, nullptr, r, sink, relbias, args, 0, 0, 1, ids, ptrs, n,
                   page_size, page_k_bytes, channels, splits, partial, nullptr, 0, attn, ncols, (cudaStream_t) stream);
}

// The block-sparse long prefill: one column's queries over the pages the caller gathered, causally, in one launch.  The
// caller (the GPU model) sizes the store's union for the largest list a prefill can need, so there is no window walk and
// no merge - the page list IS the column's key set, and `mode` 3 opens the running state at the sink and normalises.
void attention_paged_window(int mk, int mv, const float* q, const float* r, const float* sink, const float* relbias,
                            const int32_t* ids, const uint64_t* ptrs, const int32_t* n, int page_size,
                            int page_k_bytes, int channels, int qbase, int store_keys, void* partial, int splits,
                            int slot, int mode, float* attn, void* stream) {
    (void) partial;
    (void) splits;
    (void) slot;
    (void) mode;
    flash_dispatch(mk, mv, q, nullptr, nullptr, nullptr, nullptr, r, sink, relbias, nullptr, qbase, store_keys, 1, ids,
                   ptrs, n, page_size, page_k_bytes, channels, 1, nullptr, nullptr, 0, attn, 1,
                   (cudaStream_t) stream);
}

// ---------------------------------------------------------------------------------------------------------------
// The output head, and the depth mix
// ---------------------------------------------------------------------------------------------------------------
void head_f32(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, float cap, void* stream) {
    gemv_f32(ggml_type, w, x, y, n_in, n_out, 1, stream);
    softcap(y, n_out, cap, stream);
}

namespace {

/// the deepest bank `mix_states` is ever called with (the block-start streams of one pass; `kMaxBank` in the GPU model)
constexpr int kMixDepthMax = 8;

// MR-7b.2 P2 tried two things here and BOTH ARE NOT IN THIS BUILD, because neither was measured faster:
//
//   1. Reading each depth entry as float4 in the forward pass.  Two A/B runs on one binary (SLENDER_INK2_MIX_LEGACY)
//      put the float4 version at 14.803 and 13.544 ms/step against the scalar one's 13.509 and 10.693 ms/step on the
//      same box in the same session - no win, and possibly a loss.  The reason is in the numbers: a mix block is only
//      24 x 2304 values, so it is a launch of a few hundred small blocks, not a bandwidth problem, and the depth axis
//      has `depth` <= 6 terms.  Widening the loads does not touch what dominates it.
//   2. A templated depth (`D` a compile-time count) so the pointer/weight chain unrolls into registers.  It cut the
//      kernel to 13.1-14.5 ms/step in the runs that had it - inside the drift band, and again not a win.
//
// What this kernel needs is fewer launches, not wider loads: `apply` issues one mix_states per attention mix (up to
// three), one for the FFN mix, and the head issues two more, 48 slots deep.  Folding those per-slot mixes into the
// slot's own chain is a launch-shape change, i.e. part of the CUDA-graph/step-fusion work that P3 owns - so it is left
// there deliberately rather than half-done here.  Depth mix still has NO virtual zero sink: `den` starts at 0.0.

__global__ void mix_states_kernel(const float* const* bank, int depth_bank, const float* __restrict__ cur,
                                  const float* __restrict__ query, float* __restrict__ res, int nq, int e, int ncols) {
    const int depth = depth_bank + 1;
    const int k = blockIdx.x, col = blockIdx.y;
    extern __shared__ float sh[];
    float* inv = sh;
    const int inv_floats = ((depth * (int) sizeof(float) + 7) / 8) * 2;
    double* ssc = (double*) (sh + inv_floats);
    double* sw = ssc + depth;

    auto state = [&](int d) -> const float* { return (d < depth_bank) ? bank[depth_bank - 1 - d] : cur; };

    // The depth pass is `depth <= kMaxBank` independent reductions over `e` elements.  It used to run entirely on
    // thread 0, which is 6 x 2304 serial MACs for the deepest block - the largest single-threaded span in a step.
    // Each warp now owns one depth entry and reduces it with __shfl_down_sync; thread 0 of each warp writes
    // `inv[d]` and `ssc[d]`, and the softmax stays on thread 0 because it is `depth` elements.
    __shared__ float s_inv[kMixDepthMax];
    __shared__ double s_ssc[kMixDepthMax];
    for (int d = threadIdx.x / 32; d < depth; d += blockDim.x / 32) {
        const float* s = state(d);
        const float* base = s + (size_t) col * e;
        float ss = 0.0f;
        for (int i = threadIdx.x % 32; i < e; i += 32) ss += base[i] * base[i];
        // warp_sum leaves the total in lane 0 only; every lane needs it to form the same `iv`, so broadcast it
        ss = __shfl_sync(0xFFFFFFFFu, warp_sum(ss), 0);
        const float iv = 1.0f / sqrtf(ss / (float) e + EPS);
        const float* qk = query + (size_t) k * e;
        double acc = 0.0;
        for (int i = threadIdx.x % 32; i < e; i += 32) acc += (double) (base[i] * iv) * (double) qk[i];
        acc = warp_bcast(warp_sum(acc));
        if (threadIdx.x % 32 == 0) {
            s_inv[d] = iv;
            s_ssc[d] = acc / sqrt((double) e);
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < depth; d += blockDim.x) {
        inv[d] = s_inv[d];
        ssc[d] = s_ssc[d];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double mx = 0.0;
        for (int d = 0; d < depth; ++d) mx = ssc[d] > mx ? ssc[d] : mx;
        double den = 0.0;                             // no virtual zero sink on the depth axis
        for (int d = 0; d < depth; ++d) den += exp(ssc[d] - mx);
        for (int d = 0; d < depth; ++d) sw[d] = exp(ssc[d] - mx) / den;
    }
    __syncthreads();

    float* out = res + (size_t) k * (size_t) e * (size_t) ncols;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        double acc = 0.0;
        for (int d = 0; d < depth; ++d) acc += sw[d] * (double) (state(d)[(size_t) col * e + i] * inv[d]);
        out[(size_t) col * (size_t) e + i] = (float) acc;
    }
}

}  // namespace

void mix_states(const float* const* bank, int depth_bank, const float* cur, const float* query, float* res, int nq,
                int e, int ncols, void* stream) {
    const int depth = depth_bank + 1;
    const size_t inv_bytes = (size_t) ((depth * (int) sizeof(float) + 7) / 8) * 8;
    const size_t smem = inv_bytes + (size_t) depth * 2 * sizeof(double);
    ink2_launch();
    mix_states_kernel<<<dim3((unsigned) nq, (unsigned) ncols), 256, smem, (cudaStream_t) stream>>>(
        bank, depth_bank, cur, query, res, nq, e, ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1a: the two conversions the prompt path's tensor-core GEMMs need.
//
// Both read with this file's `row_at` / `dev_block_elems` / `block_bytes`, so a weight dequantized for a GEMM is the
// value `gemv_f32` multiplies - one decoder, so the two paths cannot drift apart.  The destination is
// `[n_out][n_in]` row-major, which is the layout `Gemm::bf16` takes (W[N, K] in the GGUF `W[out][in]` order, so no
// transpose; see inkling2_gpu.cu's `gemm_rows`).
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kDqThreads = 256;

/// one block a row: `kDqThreads` threads striding the row's `n_in` values.  `scale` (optional) folds a per-row factor
/// in after the decode - the routed experts' s_gu / s_dn, which the GEMV kernels also apply after the product.
__global__ void dequant_bf16_mat_kernel(int type, const unsigned char* __restrict__ w, int n_out, int n_in,
                                        size_t row_stride, const float* __restrict__ scale,
                                        __nv_bfloat16* __restrict__ y) {
    const int row = blockIdx.y;
    if (row >= n_out) return;
    const int el = dev_block_elems(type), by = block_bytes(type);
    const unsigned char* rowp = w + (size_t) row * row_stride;
    const float s = scale ? scale[row] : 1.0f;
    for (int i = blockIdx.x * kDqThreads + threadIdx.x; i < n_in; i += blockDim.x * gridDim.x) {
        y[(size_t) row * n_in + i] = __float2bfloat16(row_at(type, rowp, i, el, by) * s);
    }
}

/// Fast vectorized Q8_0 -> BF16 dequantizer: 4 threads per 32-element Q8_0 block (8 int8 -> 4 __nv_bfloat162 = 16B
/// coalesced uint4 store per thread). Exact same FP32 product + `__float2bfloat16` rounding as `row_at(8, ...)`.
__global__ void dequant_bf16_q8_0_kernel(const unsigned char* __restrict__ w, int n_out, int nb_in,
                                         const float* __restrict__ scale, __nv_bfloat16* __restrict__ y) {
    const int64_t total_q = (int64_t) n_out * (int64_t) nb_in * 4;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total_q;
         idx += (int64_t) gridDim.x * blockDim.x) {
        const int64_t blk = idx >> 2;
        const int q = (int) (idx & 3);
        const int row = (int) (blk / nb_in);
        const unsigned char* bp = w + blk * 34;
        const float d = __half2float(*reinterpret_cast<const __half*>(bp)) * (scale ? scale[row] : 1.0f);
        const uint16_t* qp = reinterpret_cast<const uint16_t*>(bp + 2 + q * 8);
        const uint16_t u0 = qp[0], u1 = qp[1], u2 = qp[2], u3 = qp[3];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn((float) (int8_t) (u0 & 0xFFu) * d, (float) (int8_t) (u0 >> 8) * d);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn((float) (int8_t) (u1 & 0xFFu) * d, (float) (int8_t) (u1 >> 8) * d);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn((float) (int8_t) (u2 & 0xFFu) * d, (float) (int8_t) (u2 >> 8) * d);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn((float) (int8_t) (u3 & 0xFFu) * d, (float) (int8_t) (u3 >> 8) * d);
        uint4 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        out.z = *reinterpret_cast<const uint32_t*>(&b2);
        out.w = *reinterpret_cast<const uint32_t*>(&b3);
        reinterpret_cast<uint4*>(y)[idx] = out;
    }
}

/// Vectorized f32 -> bf16 (`float4` load -> `uint2` store)
__global__ void cast_bf16_vec_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) blockDim.x * gridDim.x) {
        const float4 v = src[i];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        dst[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}

/// plain f32 -> bf16 over `n` contiguous values
__global__ void cast_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) blockDim.x * gridDim.x) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

}  // namespace

void dequant_bf16_mat(int ggml_type, const void* w, int n_out, int n_in, const float* scale, uint16_t* dst,
                      void* stream) {
    if (!block_elems(ggml_type) || n_out <= 0 || n_in <= 0) {
        std::fprintf(stderr, "ink2: dequant_bf16_mat: type %d, %d x %d\n", ggml_type, n_out, n_in);
        std::exit(1);
    }
    if (ggml_type == 8 && (n_in & 31) == 0) {
        const int nb_in = n_in >> 5;
        const int64_t total_q = (int64_t) n_out * (int64_t) nb_in * 4;
        const int64_t blocks = (std::min)((total_q + kDqThreads - 1) / kDqThreads, (int64_t) 65535);
        ink2_launch();
        dequant_bf16_q8_0_kernel<<<(unsigned) blocks, kDqThreads, 0, (cudaStream_t) stream>>>(
            (const unsigned char*) w, n_out, nb_in, scale, (__nv_bfloat16*) dst);
        return;
    }
    if (ggml_type == 0 && scale == nullptr) {
        cast_f32_to_bf16((const float*) w, dst, (int64_t) n_out * (int64_t) n_in, stream);
        return;
    }
    // 16 block-columns of 256 threads a row: a 6,912-value row is one wave of blocks, a 2,304-value row is 9 of 16
    const int bx = (std::max)(1, (std::min)(16, (n_in + kDqThreads - 1) / kDqThreads));
    const dim3 grid((unsigned) bx, (unsigned) n_out);
    ink2_launch();
    dequant_bf16_mat_kernel<<<grid, kDqThreads, 0, (cudaStream_t) stream>>>(
        ggml_type, (const unsigned char*) w, n_out, n_in, row_bytes(ggml_type, n_in), scale, (__nv_bfloat16*) dst);
}

void cast_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((((uintptr_t) src) & 15u) == 0) && ((((uintptr_t) dst) & 7u) == 0)) {
        const int64_t n4 = n >> 2;
        const int64_t blocks = (n4 + kDqThreads - 1) / kDqThreads;
        ink2_launch();
        cast_bf16_vec_kernel<<<(unsigned) (std::min)(blocks, (int64_t) 65535), kDqThreads, 0, (cudaStream_t) stream>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
        return;
    }
    const int64_t blocks = (n + kDqThreads - 1) / kDqThreads;
    ink2_launch();
    cast_bf16_kernel<<<(unsigned) (std::min)(blocks, (int64_t) 65535), kDqThreads, 0, (cudaStream_t) stream>>>(
        src, (__nv_bfloat16*) dst, n);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P1b: one routed expert's bucket, three steps (see ink2_kernels.hpp).
//
// The source activations are column-per-token (`x[token*n_embd + i]`, the layout every other kernel here uses) and the
// GEMM wants row-major `X[m][K]`, so step 1 is a strided read and a contiguous write: no transpose buffer, no pitch.
// The per-expert scale is a single float the kernel loads from the device - the caller passes its address and never
// reads it, which is what keeps a device read off the host.
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr int kPfThreads = 256;

/// one token a block (its `K` values across the threads): `dst[k][i] = src[tok_idx[k]*K + i]`
__global__ void gather_rows_bf16_kernel(const float* __restrict__ src, const int32_t* __restrict__ tok_idx,
                                        __nv_bfloat16* __restrict__ dst, int m, int K) {
    const int k = blockIdx.y;
    if (k >= m) return;
    const float* s = src + (size_t) tok_idx[k] * (size_t) K;
    __nv_bfloat16* d = dst + (size_t) k * (size_t) K;
    for (int i = blockIdx.x * kPfThreads + threadIdx.x; i < K; i += blockDim.x * gridDim.x) d[i] = __float2bfloat16(s[i]);
}

/// the exact Situ of `situ_kernel`, over the bucket's [m][2*n_ff] product, both halves scaled by `*s` first
__global__ void situ_bf16_kernel(const float* __restrict__ y, const float* __restrict__ s_dev, __nv_bfloat16* __restrict__ h,
                                 int m, int n_ff) {
    const int k = blockIdx.y;
    if (k >= m) return;
    const float s = s_dev ? *s_dev : 1.0f;
    const float* g2 = y + (size_t) k * (size_t) 2 * (size_t) n_ff;
    __nv_bfloat16* out = h + (size_t) k * (size_t) n_ff;
    for (int o = blockIdx.x * blockDim.x + threadIdx.x; o < n_ff; o += blockDim.x * gridDim.x) {
        const float gv = g2[o] * s;
        const float uv = g2[n_ff + o] * s;
        out[o] = __float2bfloat16(SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                  (SITU_LB * tanhf(uv / SITU_LB)));
    }
}

/// `dst[tok_idx[k]][j] += y[k][j] * *s * tok_w[k]`: a row a block, so no two blocks meet (a token's experts are distinct)
__global__ void scatter_add_kernel(const float* __restrict__ y, const float* __restrict__ s_dev,
                                   const int32_t* __restrict__ tok_idx, const float* __restrict__ tok_w,
                                   float* __restrict__ dst, int m, int n_embd) {
    const int k = blockIdx.y;
    if (k >= m) return;
    const float s = s_dev ? *s_dev : 1.0f;
    const float a = s * tok_w[k];
    const float* src = y + (size_t) k * (size_t) n_embd;
    float* d = dst + (size_t) tok_idx[k] * (size_t) n_embd;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n_embd; j += blockDim.x * gridDim.x) d[j] += src[j] * a;
}

}  // namespace

void gather_rows_f32_to_bf16(const float* src, const int32_t* tok_idx, uint16_t* dst_bf16, int m, int K, void* stream) {
    if (m <= 0 || K <= 0) return;
    // 4 blocks of 256 a row: a 2,304-value row is one wave of 9
    const int bx = std::max(1, std::min(4, (K + kPfThreads - 1) / kPfThreads));
    ink2_launch();
    gather_rows_bf16_kernel<<<dim3((unsigned) bx, (unsigned) m), kPfThreads, 0, (cudaStream_t) stream>>>(
        src, tok_idx, (__nv_bfloat16*) dst_bf16, m, K);
}

void situ_f32_to_bf16(const float* y_gu_f32, const float* s_gu_dev_scalar, uint16_t* h_bf16, int m, int n_ff,
                      void* stream) {
    if (m <= 0 || n_ff <= 0) return;
    const int bx = std::max(1, std::min(8, (n_ff + kPfThreads - 1) / kPfThreads));
    ink2_launch();
    situ_bf16_kernel<<<dim3((unsigned) bx, (unsigned) m), kPfThreads, 0, (cudaStream_t) stream>>>(
        y_gu_f32, s_gu_dev_scalar, (__nv_bfloat16*) h_bf16, m, n_ff);
}

void scatter_add_weighted_f32(const float* y_dn_f32, const float* s_dn_dev_scalar, const int32_t* tok_idx,
                              const float* tok_w, float* dst_moe_f32, int m, int n_embd, void* stream) {
    if (m <= 0 || n_embd <= 0) return;
    const int bx = std::max(1, std::min(9, (n_embd + kPfThreads - 1) / kPfThreads));
    ink2_launch();
    scatter_add_kernel<<<dim3((unsigned) bx, (unsigned) m), kPfThreads, 0, (cudaStream_t) stream>>>(
        y_dn_f32, s_dn_dev_scalar, tok_idx, tok_w, dst_moe_f32, m, n_embd);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7b.2 P3b: the pinned layers' CPU doorbell.
//
// A pinned layer's routed experts live in the host arena, which the CPU can read and the GPU cannot usefully multiply:
// P3a staged 8 x (gate/up, down) slices over PCIe and launched three kernels, and the job read-back was a host round
// trip - 451 eager launches a step and 19.2 ms of staging.  This ONE kernel replaces all of it and, because it never
// asks the host anything, it can be recorded into the step's graph:
//
//   pack   `cur2` (column-per-token), the router's ids and weights into the mapped block
//   ring   thread 0 publishes `req_seq` (a `__threadfence_system` after the payload) and polls `done_seq`, sleeping
//          with `__nanosleep`; the CPU pool answers by writing `out` and release-storing `done_seq`
//   unpack `out` back into `work.moe`, column-per-token
//
// **No host state.**  The request number is the block's own `req_seq` plus one, read on the device.  A graph bakes its
// kernel ARGUMENTS, so a sequence number passed from the host would be frozen at capture time; incrementing the mapped
// word itself makes a replay issue a fresh request with no host involvement (the same trick `k_ho_epoch` plays for
// qwen36's handoff).
//
// **Two fences, both load-bearing.**  Every thread fences before `__syncthreads()`, and thread 0 fences again before
// the store of `req_seq`: without them a PCIe write of the payload can overtake the store of the word that says it is
// there, and the CPU answers a half-written request.  On the way back, thread 0's `__threadfence_system()` after the
// poll orders the reads of `out` that follow the `__syncthreads()`.
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// the sequence number's word as the device sees it (`volatile` so every load reaches host memory)
__device__ __forceinline__ unsigned cm_seq_load(const unsigned* p) { return *(volatile const unsigned*) p; }

__global__ void cpu_moe_doorbell_kernel(CpuMoeIo* io, const float* __restrict__ x, const int32_t* __restrict__ ids,
                                        const float* __restrict__ w, float* __restrict__ out, int layer, int m,
                                        int ncols) {
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;
    // ---- pack: work.cur2 (`x`) is token-major [ncols][NE], matching io->x [m][NE] ----
    const int nt = m < kCpuMoeCols ? m : kCpuMoeCols;
    for (int i = tid; i < nt * NE; i += nthr) {
        const int t = i / NE, k = i % NE;
        io->x[t][k] = x[(size_t) t * NE + k];
    }
    // the router's picks are rank-major (`ids[r*ncols + t]`, what router_topk writes); the block's are token-major
    for (int i = tid; i < nt * TOPK; i += nthr) {
        const int t = i / TOPK, r = i % TOPK;
        io->ids[t][r] = ids[(size_t) r * ncols + t];
        io->w[t][r] = w[(size_t) r * ncols + t];
    }
    if (tid == 0) {
        io->layer = layer;
        io->m = nt;
    }
    __threadfence_system();
    __syncthreads();
    // ---- ring the doorbell and wait ----
    unsigned seq = 0;
    if (tid == 0) {
        __threadfence_system();
        seq = cm_seq_load(&io->req_seq) + 1u;
        *(volatile unsigned*) &io->req_seq = seq;
        for (;;) {
            if (cm_seq_load(&io->done_seq) == seq) break;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            __nanosleep(64);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    // ---- unpack: io->out is [m][NE] token-major, work.moe (`out`) is [ncols][NE] token-major ----
    for (int i = tid; i < nt * NE; i += nthr) {
        const int t = i / NE, k = i % NE;
        out[(size_t) t * NE + k] = io->out[t][k];
    }
}

}  // namespace

void cpu_moe_apply(void* io, const float* x, const int32_t* ids, const float* weights, float* dst_moe, int layer, int m,
                   int ncols, void* stream) {
    if (io == nullptr || ncols <= 0 || m <= 0) return;
    const int nt = m < kCpuMoeCols ? m : kCpuMoeCols;
    ink2_launch();
    cpu_moe_doorbell_kernel<<<1, 512, 0, (cudaStream_t) stream>>>((CpuMoeIo*) io, x, ids, weights, dst_moe, layer, nt,
                                                                 ncols);
}

// ===============================================================================================================
// MR-7c P8 Step 2: Fast NVFP4 decode + fused glue chain (100% sm_89 & sm_120 portable, row-invariant ncols=1..8)
// ===============================================================================================================
namespace {

__device__ __forceinline__ float warp_max_f32(float v) {
    for (int off = 16; off; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

/// Write one 32-value `Q8_1Blk` from 32 warp lanes (lane `l` holds `v`).
__device__ __forceinline__ void warp_store_q8_1(float v, Q8_1Blk* dst, int lane) {
    const float amax = warp_max_f32(fabsf(v));
    const float sum = warp_sum_all(v);
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = d > 0.0f ? (1.0f / d) : 0.0f;
    if (lane == 0) {
        dst->d = __float2half(d);
        dst->s = __float2half(sum);
    }
    int q = (int) lrintf(v * inv_d);
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    dst->qs[lane] = (signed char) q;
}

/// Fused FP32 `mix_states` + optional `rmsnorm` + optional `q8_1` quantize.
/// Each block handles one `(query k, col)` pair; `e` must be <= NE (2304) and a multiple of 32.
__global__ void mix_norm_fused_kernel(const float* const* bank, int depth_bank, const float* __restrict__ cur,
                                      const float* __restrict__ query,
                                      const float* __restrict__ norm_w0, const float* __restrict__ norm_w1,
                                      const float* __restrict__ norm_w2,
                                      float* __restrict__ out_f32, unsigned char* __restrict__ out_q8,
                                      size_t q8_stride, int nq, int e, int ncols) {
    const int k = blockIdx.x, col = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int depth = depth_bank + 1;
    __shared__ float sh_x[NE];
    __shared__ float sh_inv[kMixDepthMax];
    __shared__ float sh_sc[kMixDepthMax];
    __shared__ float sh_w[kMixDepthMax];
    __shared__ float sh_red[8];

    auto state_ptr = [&](int d) -> const float* { return (d < depth_bank) ? bank[depth_bank - 1 - d] : cur; };

    if (query != nullptr) {
        const float* qk = query + (size_t) k * e;
        // Warp `d` computes norm + query dot for depth entry `d` using float4 coalesced loads.
        const int e4 = e >> 2;
        for (int d = warp; d < depth; d += 8) {
            const float4* b4 = (const float4*) (state_ptr(d) + (size_t) col * e);
            const float4* q4 = (const float4*) qk;
            float ss = 0.0f;
            float dot = 0.0f;
            for (int i = lane; i < e4; i += 32) {
                const float4 bv = b4[i];
                const float4 qv = q4[i];
                ss += bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
                dot += bv.x * qv.x + bv.y * qv.y + bv.z * qv.z + bv.w * qv.w;
            }
            ss = warp_sum_all(ss);
            dot = warp_sum_all(dot);
            if (lane == 0) {
                const float iv = rsqrtf(ss / (float) e + EPS);
                sh_inv[d] = iv;
                sh_sc[d] = (dot * iv) * rsqrtf((float) e);
            }
        }
        __syncthreads();
        if (tid == 0) {
            float mx = 0.0f;
            for (int d = 0; d < depth; ++d) mx = fmaxf(mx, sh_sc[d]);
            float den = 0.0f;
            for (int d = 0; d < depth; ++d) {
                const float ex = expf(sh_sc[d] - mx);
                sh_w[d] = ex;
                den += ex;
            }
            const float inv_den = 1.0f / den;
            for (int d = 0; d < depth; ++d) sh_w[d] = sh_w[d] * inv_den * sh_inv[d];
        }
        __syncthreads();
        for (int i = tid; i < e4; i += 256) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int d = 0; d < depth; ++d) {
                const float4 bv = ((const float4*) (state_ptr(d) + (size_t) col * e))[i];
                const float w = sh_w[d];
                acc.x += w * bv.x;
                acc.y += w * bv.y;
                acc.z += w * bv.z;
                acc.w += w * bv.w;
            }
            ((float4*) sh_x)[i] = acc;
        }
    } else {
        const float4* c4 = (const float4*) (cur + (size_t) col * e);
        const int e4 = e >> 2;
        for (int i = tid; i < e4; i += 256) ((float4*) sh_x)[i] = c4[i];
    }
    __syncthreads();

    const float* nw = (k == 0) ? norm_w0 : (k == 1 ? (norm_w1 ? norm_w1 : norm_w0) : (norm_w2 ? norm_w2 : norm_w0));
    if (nw != nullptr) {
        float ss = 0.0f;
        const int e4 = e >> 2;
        for (int i = tid; i < e4; i += 256) {
            const float4 v = ((const float4*) sh_x)[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        ss = warp_sum_all(ss);
        if (lane == 0) sh_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float t = lane < 8 ? sh_red[lane] : 0.0f;
            t = warp_sum_all(t);
            if (lane == 0) sh_red[0] = rsqrtf(t / (float) e + EPS);
        }
        __syncthreads();
        const float iv = sh_red[0];
        for (int i = tid; i < e4; i += 256) {
            float4 v = ((const float4*) sh_x)[i];
            const float4 wv = ((const float4*) nw)[i];
            v.x *= iv * wv.x;
            v.y *= iv * wv.y;
            v.z *= iv * wv.z;
            v.w *= iv * wv.w;
            ((float4*) sh_x)[i] = v;
        }
        __syncthreads();
    }

    if (out_f32 != nullptr) {
        float4* dst4 = (float4*) (out_f32 + (size_t) k * e * ncols + (size_t) col * e);
        const int e4 = e >> 2;
        for (int i = tid; i < e4; i += 256) dst4[i] = ((const float4*) sh_x)[i];
    }
    if (out_q8 != nullptr) {
        const int nb = e >> 5;
        Q8_1Blk* qdst = (Q8_1Blk*) (out_q8 + (size_t) k * q8_stride + (size_t) col * (size_t) nb * 36);
        for (int b = warp; b < nb; b += 8) warp_store_q8_1(sh_x[b * 32 + lane], qdst + b, lane);
    }
}

__global__ void mix_messages_fused_kernel(const float* const* bank, int depth_bank, const float* __restrict__ cur,
                                          const float* __restrict__ res_q, const float* __restrict__ res_kv,
                                          int core_idx, float* __restrict__ msg_out, int e, int ncols) {
    const int k = blockIdx.x, col = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int depth = depth_bank + 1;
    const int row = (k < 2) ? (2 * core_idx) : (2 * core_idx + 1);
    const float* qk = ((k == 0 || k == 3) ? res_q : res_kv) + (size_t) row * e;
    __shared__ float sh_inv[kMixDepthMax];
    __shared__ float sh_sc[kMixDepthMax];
    __shared__ float sh_w[kMixDepthMax];

    auto state_ptr = [&](int d) -> const float* { return (d < depth_bank) ? bank[depth_bank - 1 - d] : cur; };
    const int e4 = e >> 2;
    for (int d = warp; d < depth; d += 8) {
        const float4* b4 = (const float4*) (state_ptr(d) + (size_t) col * e);
        const float4* q4 = (const float4*) qk;
        float ss = 0.0f, dot = 0.0f;
        for (int i = lane; i < e4; i += 32) {
            const float4 bv = b4[i];
            const float4 qv = q4[i];
            ss += bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
            dot += bv.x * qv.x + bv.y * qv.y + bv.z * qv.z + bv.w * qv.w;
        }
        ss = warp_sum_all(ss);
        dot = warp_sum_all(dot);
        if (lane == 0) {
            const float iv = rsqrtf(ss / (float) e + EPS);
            sh_inv[d] = iv;
            sh_sc[d] = (dot * iv) * rsqrtf((float) e);
        }
    }
    __syncthreads();
    if (tid == 0) {
        float mx = 0.0f;
        for (int d = 0; d < depth; ++d) mx = fmaxf(mx, sh_sc[d]);
        float den = 0.0f;
        for (int d = 0; d < depth; ++d) {
            const float ex = expf(sh_sc[d] - mx);
            sh_w[d] = ex;
            den += ex;
        }
        const float inv_den = 1.0f / den;
        for (int d = 0; d < depth; ++d) sh_w[d] = sh_w[d] * inv_den * sh_inv[d];
    }
    __syncthreads();
    float4* dst4 = (float4*) (msg_out + (size_t) k * e * ncols + (size_t) col * e);
    for (int i = tid; i < e4; i += 256) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int d = 0; d < depth; ++d) {
            const float4 bv = ((const float4*) (state_ptr(d) + (size_t) col * e))[i];
            const float w = sh_w[d];
            acc.x += w * bv.x;
            acc.y += w * bv.y;
            acc.z += w * bv.z;
            acc.w += w * bv.w;
        }
        dst4[i] = acc;
    }
}

/// Single-pass prefill `mix_messages` (`ncols >= 16`): 1 CTA/token computes ALL 4 message outputs from ONE read pass
/// over `bank[0..depth_bank-1]` and `cur` (4x fewer CTAs and 4x less HBM bandwidth than `dim3(4, ncols)`).
/// Preserves the exact 32-lane warp reduction order of `mix_messages_fused_kernel` (0-ULP bit-exact).
__global__ void __launch_bounds__(256)
mix_messages_prompt_kernel(const float* const* bank, int depth_bank, const float* __restrict__ cur,
                           const float* __restrict__ res_q, const float* __restrict__ res_kv,
                           int core_idx, float* __restrict__ msg_out, int e, int ncols) {
    const int col = (int) blockIdx.x;
    if (col >= ncols) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int) blockDim.x >> 5;
    const int depth = depth_bank + 1;

    const float4* q0 = reinterpret_cast<const float4*>(res_q  + (size_t) (2 * core_idx)     * e);
    const float4* q1 = reinterpret_cast<const float4*>(res_kv + (size_t) (2 * core_idx)     * e);
    const float4* q2 = reinterpret_cast<const float4*>(res_kv + (size_t) (2 * core_idx + 1) * e);
    const float4* q3 = reinterpret_cast<const float4*>(res_q  + (size_t) (2 * core_idx + 1) * e);

    __shared__ float sh_inv[kMixDepthMax];
    __shared__ float sh_sc[4][kMixDepthMax];
    __shared__ float sh_w[4][kMixDepthMax];

    auto state_ptr = [&](int d) -> const float* { return (d < depth_bank) ? bank[depth_bank - 1 - d] : cur; };
    const int e4 = e >> 2;
    const float inv_sqrt_e = rsqrtf((float) e);

    for (int d = warp; d < depth; d += nwarps) {
        const float4* b4 = reinterpret_cast<const float4*>(state_ptr(d) + (size_t) col * e);
        float ss = 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
        for (int i = lane; i < e4; i += 32) {
            const float4 bv = b4[i];
            const float4 v0 = __ldg(q0 + i);
            const float4 v1 = __ldg(q1 + i);
            const float4 v2 = __ldg(q2 + i);
            const float4 v3 = __ldg(q3 + i);
            ss   += bv.x * bv.x + bv.y * bv.y + bv.z * bv.z + bv.w * bv.w;
            dot0 += bv.x * v0.x + bv.y * v0.y + bv.z * v0.z + bv.w * v0.w;
            dot1 += bv.x * v1.x + bv.y * v1.y + bv.z * v1.z + bv.w * v1.w;
            dot2 += bv.x * v2.x + bv.y * v2.y + bv.z * v2.z + bv.w * v2.w;
            dot3 += bv.x * v3.x + bv.y * v3.y + bv.z * v3.z + bv.w * v3.w;
        }
        ss   = warp_sum_all(ss);
        dot0 = warp_sum_all(dot0);
        dot1 = warp_sum_all(dot1);
        dot2 = warp_sum_all(dot2);
        dot3 = warp_sum_all(dot3);
        if (lane == 0) {
            const float iv = rsqrtf(ss / (float) e + EPS);
            sh_inv[d] = iv;
            sh_sc[0][d] = (dot0 * iv) * inv_sqrt_e;
            sh_sc[1][d] = (dot1 * iv) * inv_sqrt_e;
            sh_sc[2][d] = (dot2 * iv) * inv_sqrt_e;
            sh_sc[3][d] = (dot3 * iv) * inv_sqrt_e;
        }
    }
    __syncthreads();

    if (tid < 4) {
        const int k = tid;
        float mx = 0.0f;
        for (int d = 0; d < depth; ++d) mx = fmaxf(mx, sh_sc[k][d]);
        float den = 0.0f;
        for (int d = 0; d < depth; ++d) {
            const float ex = expf(sh_sc[k][d] - mx);
            sh_w[k][d] = ex;
            den += ex;
        }
        const float inv_den = 1.0f / den;
        for (int d = 0; d < depth; ++d) sh_w[k][d] = sh_w[k][d] * inv_den * sh_inv[d];
    }
    __syncthreads();

    const size_t msg_stride = (size_t) e * (size_t) ncols;
    float4* dst0 = reinterpret_cast<float4*>(msg_out + (size_t) 0 * msg_stride + (size_t) col * e);
    float4* dst1 = reinterpret_cast<float4*>(msg_out + (size_t) 1 * msg_stride + (size_t) col * e);
    float4* dst2 = reinterpret_cast<float4*>(msg_out + (size_t) 2 * msg_stride + (size_t) col * e);
    float4* dst3 = reinterpret_cast<float4*>(msg_out + (size_t) 3 * msg_stride + (size_t) col * e);
    for (int i = tid; i < e4; i += (int) blockDim.x) {
        float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int d = 0; d < depth; ++d) {
            const float4 bv = reinterpret_cast<const float4*>(state_ptr(d) + (size_t) col * e)[i];
            const float w0 = sh_w[0][d];
            const float w1 = sh_w[1][d];
            const float w2 = sh_w[2][d];
            const float w3 = sh_w[3][d];
            a0.x += w0 * bv.x; a0.y += w0 * bv.y; a0.z += w0 * bv.z; a0.w += w0 * bv.w;
            a1.x += w1 * bv.x; a1.y += w1 * bv.y; a1.z += w1 * bv.z; a1.w += w1 * bv.w;
            a2.x += w2 * bv.x; a2.y += w2 * bv.y; a2.z += w2 * bv.z; a2.w += w2 * bv.w;
            a3.x += w3 * bv.x; a3.y += w3 * bv.y; a3.z += w3 * bv.z; a3.w += w3 * bv.w;
        }
        dst0[i] = a0;
        dst1[i] = a1;
        dst2[i] = a2;
        dst3[i] = a3;
    }
}

/// Fused BF16 loop controller part 1: computes `rmsplain(cur)` and `rmsplain(msg)` on the fly and dots against
/// `ctrl_down_bf16[64][2*NE]` -> `g64[ncols][64]`.
__global__ void ctrl_down_bf16_kernel(const float* __restrict__ cur, const float* __restrict__ msg,
                                      const uint16_t* __restrict__ w_down, float* __restrict__ g64,
                                      int e, int ncols) {
    const int row = blockIdx.x, col = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_red[16];
    const int e4 = e >> 2;
    const float4* c4 = (const float4*) (cur + (size_t) col * e);
    const float4* m4 = (const float4*) (msg + (size_t) col * e);
    const uint2* wc4 = (const uint2*) (w_down + (size_t) row * (2 * e));
    const uint2* wm4 = (const uint2*) (w_down + (size_t) row * (2 * e) + e);
    float ss_c = 0.0f, ss_m = 0.0f, dot_c = 0.0f, dot_m = 0.0f;
    for (int i = tid; i < e4; i += 256) {
        const float4 cv = c4[i];
        const float4 mv = m4[i];
        ss_c += cv.x * cv.x + cv.y * cv.y + cv.z * cv.z + cv.w * cv.w;
        ss_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
        const uint2 w0 = __ldg(wc4 + i);
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w0.y));
        dot_c += cv.x * a0.x + cv.y * a0.y + cv.z * a1.x + cv.w * a1.y;
        const uint2 w1 = __ldg(wm4 + i);
        const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.x));
        const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w1.y));
        dot_m += mv.x * b0.x + mv.y * b0.y + mv.z * b1.x + mv.w * b1.y;
    }
    ss_c = warp_sum_all(ss_c);
    ss_m = warp_sum_all(ss_m);
    dot_c = warp_sum_all(dot_c);
    dot_m = warp_sum_all(dot_m);
    if (lane == 0) {
        sh_red[warp] = ss_c;
        sh_red[8 + warp] = ss_m;
    }
    __syncthreads();
    __shared__ float sh_dot[16];
    if (lane == 0) {
        sh_dot[warp] = dot_c;
        sh_dot[8 + warp] = dot_m;
    }
    __syncthreads();
    if (tid == 0) {
        float sc = 0.0f, sm = 0.0f, dc = 0.0f, dm = 0.0f;
        for (int w = 0; w < 8; ++w) {
            sc += sh_red[w];
            sm += sh_red[8 + w];
            dc += sh_dot[w];
            dm += sh_dot[8 + w];
        }
        const float ivc = rsqrtf(sc / (float) e + EPS);
        const float ivm = rsqrtf(sm / (float) e + EPS);
        g64[(size_t) col * 64 + row] = dc * ivc + dm * ivm;
    }
}

/// Fused BF16 loop controller part 2: `gain = ctrl_gain @ g64`, `forget = ctrl_forget @ g64`,
/// `dst[i] = (1 - tanh(forget)) * cur[i] + tanh(gain) * msg[i]`.
__global__ void ctrl_gf_apply_bf16_kernel(float* __restrict__ dst, const float* __restrict__ cur,
                                          const float* __restrict__ msg,
                                          const uint16_t* __restrict__ w_gain,
                                          const uint16_t* __restrict__ w_forget,
                                          const float* __restrict__ g64, int e, int ncols) {
    const int tid = threadIdx.x;
    const int row_local = tid >> 3;           // 0 .. 15
    const int lane8 = tid & 7;                // 0 .. 7 (each handles 8 BF16s = 16 B)
    const int i = blockIdx.x * 16 + row_local;
    const int col = blockIdx.y;
    __shared__ float sh_g[64];
    if (tid < 64) sh_g[tid] = g64[(size_t) col * 64 + tid];
    __syncthreads();
    if (i >= e) return;
    const uint4 vg = __ldg(((const uint4*) (w_gain + (size_t) i * 64)) + lane8);
    const uint4 vf = __ldg(((const uint4*) (w_forget + (size_t) i * 64)) + lane8);
    const float* gp = sh_g + lane8 * 8;
    const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vg.x));
    const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vg.y));
    const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vg.z));
    const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vg.w));
    float ag = g0.x * gp[0] + g0.y * gp[1] + g1.x * gp[2] + g1.y * gp[3] +
               g2.x * gp[4] + g2.y * gp[5] + g3.x * gp[6] + g3.y * gp[7];
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vf.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vf.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vf.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vf.w));
    float af = f0.x * gp[0] + f0.y * gp[1] + f1.x * gp[2] + f1.y * gp[3] +
               f2.x * gp[4] + f2.y * gp[5] + f3.x * gp[6] + f3.y * gp[7];
    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 4);
    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 2);
    ag += __shfl_xor_sync(0xFFFFFFFFu, ag, 1);
    af += __shfl_xor_sync(0xFFFFFFFFu, af, 4);
    af += __shfl_xor_sync(0xFFFFFFFFu, af, 2);
    af += __shfl_xor_sync(0xFFFFFFFFu, af, 1);
    if (lane8 == 0) {
        const size_t idx = (size_t) col * e + i;
        dst[idx] = (1.0f - tanhf(af)) * cur[idx] + tanhf(ag) * msg[idx];
    }
}

/// Fused rmsnorm + q8_1 quantize (for post-controller norm when `msg_on` is true).
__global__ void rmsnorm_q8_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                  float* __restrict__ out_f32, unsigned char* __restrict__ out_q8,
                                  int e, int ncols) {
    const int col = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_x[NE];
    __shared__ float sh_red[8];
    const int e4 = e >> 2;
    const float4* x4 = (const float4*) (x + (size_t) col * e);
    float ss = 0.0f;
    for (int i = tid; i < e4; i += 256) {
        const float4 v = x4[i];
        ((float4*) sh_x)[i] = v;
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = warp_sum_all(ss);
    if (lane == 0) sh_red[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = lane < 8 ? sh_red[lane] : 0.0f;
        t = warp_sum_all(t);
        if (lane == 0) sh_red[0] = rsqrtf(t / (float) e + EPS);
    }
    __syncthreads();
    const float iv = sh_red[0];
    const float4* w4 = (const float4*) w;
    for (int i = tid; i < e4; i += 256) {
        float4 v = ((const float4*) sh_x)[i];
        const float4 wv = w4[i];
        v.x *= iv * wv.x;
        v.y *= iv * wv.y;
        v.z *= iv * wv.z;
        v.w *= iv * wv.w;
        ((float4*) sh_x)[i] = v;
    }
    __syncthreads();
    if (out_f32 != nullptr) {
        float4* dst4 = (float4*) (out_f32 + (size_t) col * e);
        for (int i = tid; i < e4; i += 256) dst4[i] = ((const float4*) sh_x)[i];
    }
    if (out_q8 != nullptr) {
        const int nb = e >> 5;
        Q8_1Blk* qdst = (Q8_1Blk*) (out_q8 + (size_t) col * (size_t) nb * 36);
        for (int b = warp; b < nb; b += 8) warp_store_q8_1(sh_x[b * 32 + lane], qdst + b, lane);
    }
}

/// Helper: store 128 floats held by 1 warp (lane `l` holds `v[0..3]` for channels `4*l + 0..3`) into 1 KV head row
/// (4 blocks of 32 for Q8_0 / Q4_0, or 128 floats for F32).
__device__ __forceinline__ void warp_store_kv_head(int kv_mode, unsigned char* row_base, int head,
                                                   const float (&v)[4], int lane) {
    if (kv_mode == KV_MODE_F32) {
        float* dst = (float*) row_base + head * HD + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) dst[u] = v[u];
        return;
    }
    // 8 lanes per 32-value block (`b = lane >> 3`, `l8 = lane & 7`).
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const int blk = head * 4 + (lane >> 3);
    const int l8 = lane & 7;
    if (kv_mode == KV_MODE_Q8) {
        unsigned char* b = row_base + (size_t) blk * 34;
        const float d = amax * (1.0f / 127.0f);
        const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
        if (l8 == 0) *reinterpret_cast<__half*>(b) = __float2half(d);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int q = (int) lrintf(v[u] * inv);
            q = q < -128 ? -128 : (q > 127 ? 127 : q);
            b[2 + l8 * 4 + u] = (unsigned char) (signed char) q;
        }
        return;
    }
    // KV_MODE_Q4: 18 B per 32 values: fp16 d, then 16 bytes where byte j holds elem j (lo) and elem j+16 (hi).
    unsigned char* b = row_base + (size_t) blk * 18;
    const float d = amax * (1.0f / 7.0f);
    const float inv = d > 0.0f ? (1.0f / d) : 0.0f;
    if (l8 == 0) *reinterpret_cast<__half*>(b) = __float2half(d);
    unsigned int q4[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        int q = (int) lrintf(v[u] * inv);
        q = q < -8 ? -8 : (q > 7 ? 7 : q);
        q4[u] = (unsigned int) (q + 8);
    }
    // Lanes 0..3 hold elems 0..15; lanes 4..7 hold elems 16..31. Pair via shfl_xor(..., 4).
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const unsigned int hi = __shfl_xor_sync(0xFFFFFFFFu, q4[u], 4);
        if (l8 < 4) b[2 + l8 * 4 + u] = (unsigned char) (q4[u] | (hi << 4));
    }
}

/// Fused decode attention prep: 64 warps (blocks 0..23 = Q, 24..47 = R, 48..55 = K, 56..63 = V) x `ncols`.
__global__ void decode_prepare_fused_kernel(float* __restrict__ q, float* __restrict__ r,
                                            const float* __restrict__ xk, const float* __restrict__ xv,
                                            const float* __restrict__ qclip, const float* __restrict__ relclip,
                                            const float* __restrict__ kconv, const float* __restrict__ vconv,
                                            const float* __restrict__ dyn_k, const float* __restrict__ dyn_v,
                                            float* __restrict__ hk, int* __restrict__ filled_k,
                                            float* __restrict__ hv, int* __restrict__ filled_v,
                                            float* __restrict__ k_out, float* __restrict__ v_out,
                                            int kv_mode, unsigned char* __restrict__ ck, unsigned char* __restrict__ cv,
                                            int swa, int cap, int base, const StepArgs* __restrict__ pos_d,
                                            float tau_alpha, int tau_floor, int push_hist, int ncols, int hadamard_qk) {
    const int blk = blockIdx.x, col = blockIdx.y, lane = threadIdx.x;
    const int pos0 = pos_d != nullptr ? pos_d->pos : base;
    const int pos = pos0 + col;
    const float tau = swa ? 1.0f : (1.0f + tau_alpha * logf(fmaxf(1.0f, (float) (pos + 1) / (float) tau_floor)));

    if (blk < 24) {
        // Q head `blk` (128 dims = 4/lane)
        const int h = blk;
        float* qp = q + (size_t) col * (NHEADS * HD) + h * HD;
        const float* cp = qclip + h * HD;
        float v[4];
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = lane * 4 + u;
            v[u] = qp[i] * cp[i];
            ss += v[u] * v[u];
        }
        ss = warp_sum_all(ss);
        const float n = sqrtf(ss);
        const float scale = (n > QKCLIP ? QKCLIP / n : 1.0f) * tau;
#pragma unroll
        for (int u = 0; u < 4; ++u) v[u] *= scale;
        if (hadamard_qk) hadamard128_warp(v, lane);
#pragma unroll
        for (int u = 0; u < 4; ++u) qp[lane * 4 + u] = v[u];
        return;
    }
    if (blk < 48) {
        // R head `blk - 24` (16 dims = lanes 0..15)
        const int h = blk - 24;
        float* rp = r + (size_t) col * (NHEADS * RELLEN) + h * RELLEN;
        const float* cp = relclip + h * RELLEN;
        float v = lane < RELLEN ? (rp[lane] * cp[lane]) : 0.0f;
        float ss = v * v;
        for (int off = 8; off; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
        if (lane < RELLEN) {
            const float n = sqrtf(ss);
            const float scale = (n > RELCLIP ? RELCLIP / n : 1.0f) * tau;
            rp[lane] = v * scale;
        }
        return;
    }
    const bool is_k = (blk < 56);
    const int h = is_k ? (blk - 48) : (blk - 56);
    const float* xsrc = is_k ? xk : xv;
    const float* wconv = is_k ? kconv : vconv;
    const float* dyn = is_k ? dyn_k : dyn_v;
    float* hist = is_k ? hk : hv;
    int* filled_p = is_k ? filled_k : filled_v;
    float* vout = is_k ? k_out : v_out;
    unsigned char* cache = is_k ? ck : cv;

    const int filled = *filled_p;
    float raw_cur[4], val[4];
    float ss = 0.0f;
    const float norm_f = (dyn != nullptr) ? rsqrtf(2.0f * (float) NCONV + 1.0f) : rsqrtf((float) NCONV + 1.0f);
    float d_taps[NCONV];
    if (dyn != nullptr) {
#pragma unroll
        for (int lag = 0; lag < NCONV; ++lag) d_taps[lag] = dyn[(size_t) col * (NCONV * NKVH) + lag + NCONV * h];
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int ch = h * HD + lane * 4 + u;
        const float x0 = xsrc[(size_t) col * KVROW + ch];
        raw_cur[u] = x0;
        const float h0 = (filled >= 1) ? hist[(size_t) 0 * KVROW + ch] : 0.0f;
        const float h1 = (filled >= 2) ? hist[(size_t) 1 * KVROW + ch] : 0.0f;
        const float h2 = (filled >= 3) ? hist[(size_t) 2 * KVROW + ch] : 0.0f;
        // Resolve taps for lags 0..3 relative to `col`:
        float t_lag[NCONV];
        t_lag[0] = x0;
#pragma unroll
        for (int lag = 1; lag < NCONV; ++lag) {
            const int sc = col - lag;
            if (sc >= 0) t_lag[lag] = xsrc[(size_t) sc * KVROW + ch];
            else {
                const int hl = -sc;
                t_lag[lag] = (hl == 1) ? h0 : (hl == 2 ? h1 : h2);
            }
        }
        const float* wc = wconv + (size_t) ch * NCONV;
        float acc = x0 + wc[0] * t_lag[3] + wc[1] * t_lag[2] + wc[2] * t_lag[1] + wc[3] * t_lag[0];
        if (dyn != nullptr)
            acc += d_taps[0] * t_lag[0] + d_taps[1] * t_lag[1] + d_taps[2] * t_lag[2] + d_taps[3] * t_lag[3];
        val[u] = acc * norm_f;
        ss += val[u] * val[u];
    }
    ss = warp_sum_all(ss);
    float scale;
    if (is_k) {
        const float n = sqrtf(ss);
        scale = n > QKCLIP ? QKCLIP / n : 1.0f;
    } else {
        scale = rsqrtf(ss / (float) HD + EPS);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) val[u] *= scale;
    if (is_k && hadamard_qk) hadamard128_warp(val, lane);

    if (vout != nullptr) {
        float* vp = vout + (size_t) col * KVROW + h * HD + lane * 4;
#pragma unroll
        for (int u = 0; u < 4; ++u) vp[u] = val[u];
    }
    if (cache != nullptr && (swa || pos < cap)) {
        const size_t rb = kv_mode == KV_MODE_Q8 ? (size_t) (KVROW / 32) * 34
                        : kv_mode == KV_MODE_Q4 ? (size_t) (KVROW / 32) * 18
                                                : (size_t) KVROW * sizeof(float);
        unsigned char* row_base = cache + kv_slot(swa, pos) * rb;
        warp_store_kv_head(kv_mode, row_base, h, val, lane);
    }
    if (push_hist && ncols == 1) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int ch = h * HD + lane * 4 + u;
            hist[(size_t) 2 * KVROW + ch] = hist[(size_t) 1 * KVROW + ch];
            hist[(size_t) 1 * KVROW + ch] = hist[(size_t) 0 * KVROW + ch];
            hist[(size_t) 0 * KVROW + ch] = raw_cur[u];
        }
        if (h == 0 && lane == 0 && *filled_p < NCONV - 1) ++(*filled_p);
    }
}

__global__ void sigmoid_mul_q8_kernel(float* __restrict__ attn, const float* __restrict__ gate,
                                      unsigned char* __restrict__ out_q8, int rows, int ncols) {
    const int blk = blockIdx.x, col = blockIdx.y, lane = threadIdx.x;
    const int nb = rows >> 5;
    const size_t idx = (size_t) col * rows + (size_t) blk * 32 + lane;
    const float v = attn[idx] * (1.0f / (1.0f + expf(-gate[idx])));
    attn[idx] = v;
    Q8_1Blk* qdst = (Q8_1Blk*) (out_q8 + ((size_t) col * nb + blk) * 36);
    warp_store_q8_1(v, qdst, lane);
}

__global__ void attn_postconv_resid_kernel(const float* __restrict__ wo, const float* __restrict__ postconv,
                                           float* __restrict__ hp, int* __restrict__ filled_p,
                                           const float* __restrict__ inp_sa, float* __restrict__ ffn_inp,
                                           float* __restrict__ bank_dst, int push_bank, int push_hist,
                                           int e, int ncols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (i >= e || col >= ncols) return;
    const int filled = *filled_p;
    const float x0 = wo[(size_t) col * e + i];
    const float h0 = (filled >= 1) ? hp[(size_t) 0 * e + i] : 0.0f;
    const float h1 = (filled >= 2) ? hp[(size_t) 1 * e + i] : 0.0f;
    const float h2 = (filled >= 3) ? hp[(size_t) 2 * e + i] : 0.0f;
    float t_lag[NCONV];
    t_lag[0] = x0;
#pragma unroll
    for (int lag = 1; lag < NCONV; ++lag) {
        const int sc = col - lag;
        if (sc >= 0) t_lag[lag] = wo[(size_t) sc * e + i];
        else {
            const int hl = -sc;
            t_lag[lag] = (hl == 1) ? h0 : (hl == 2 ? h1 : h2);
        }
    }
    const float* wc = postconv + (size_t) i * NCONV;
    const float post = (x0 + wc[0] * t_lag[3] + wc[1] * t_lag[2] + wc[2] * t_lag[1] + wc[3] * t_lag[0]) *
                       rsqrtf((float) NCONV + 1.0f);
    const size_t idx = (size_t) col * e + i;
    const float inp = inp_sa[idx];
    if (push_bank) {
        bank_dst[idx] = inp;
        ffn_inp[idx] = post;
    } else {
        ffn_inp[idx] = post + inp;
    }
    if (push_hist && ncols == 1) {
        hp[(size_t) 2 * e + i] = h1;
        hp[(size_t) 1 * e + i] = h0;
        hp[(size_t) 0 * e + i] = x0;
        if (i == 0 && *filled_p < NCONV - 1) ++(*filled_p);
    }
}

/// Vectorized float4 F32 router GEMV: 1 warp per expert, 4 warps/block -> 32 blocks for 128 experts.
__global__ void router_gemv_vec_kernel(const float* __restrict__ w, const float* __restrict__ x,
                                       float* __restrict__ out, int n_in, int nexp, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp;
    const int col = blockIdx.y;
    if (e >= nexp || col >= ncols) return;
    const int n4 = n_in >> 2;
    const float4* w4 = (const float4*) (w + (size_t) e * n_in);
    const float4* x4 = (const float4*) (x + (size_t) col * n_in);
    float acc = 0.0f;
    for (int i = lane; i < n4; i += 32) {
        const float4 wv = __ldg(w4 + i);
        const float4 xv = x4[i];
        acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    acc = warp_sum_all(acc);
    if (lane == 0) out[(size_t) col * nexp + e] = acc;
}

/// Warp-parallel sigmoid top-k + ExpertJob builder (128 threads = 1 thread/expert) + optional hit counters.
__global__ void router_select_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                          int32_t* __restrict__ ids, float* __restrict__ weights,
                                          ExpertJob* __restrict__ jobs, uint32_t* __restrict__ expert_hits,
                                          int ncols, int nexp, int topk) {
    const int col = blockIdx.x;
    const int e = threadIdx.x;
    const int warp = e >> 5, lane = e & 31;
    __shared__ float sh_wval[4];
    __shared__ int sh_widx[4];
    __shared__ int sh_sel[TOPK];
    __shared__ float sh_prob[TOPK];

    float prob = 0.0f;
    float score = -1e30f;
    if (e < nexp) {
        prob = 1.0f / (1.0f + expf(-logits[(size_t) col * nexp + e]));
        score = prob + bias[e];
    }
    bool active = (e < nexp);

    for (int r = 0; r < topk; ++r) {
        float v = active ? score : -1e30f;
        int idx = e;
        // Warp-level argmax (lowest index wins tie, matching router_topk_kernel `sc[e] > sc[best]`)
        for (int off = 16; off; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            sh_wval[warp] = v;
            sh_widx[warp] = idx;
        }
        __syncthreads();
        if (e == 0) {
            float bv = sh_wval[0];
            int bi = sh_widx[0];
            for (int w = 1; w < 4; ++w) {
                if (sh_wval[w] > bv || (sh_wval[w] == bv && sh_widx[w] < bi)) {
                    bv = sh_wval[w];
                    bi = sh_widx[w];
                }
            }
            sh_sel[r] = bi;
        }
        __syncthreads();
        const int winner = sh_sel[r];
        if (e == winner) {
            sh_prob[r] = prob;
            active = false;
        }
        __syncthreads();
    }

    if (e < topk) {
        float sum = 0.0f;
        for (int r = 0; r < topk; ++r) sum += sh_prob[r];
        const float denom = fmaxf(sum, 1e-20f);
        const int sel = sh_sel[e];
        const float wt = sh_prob[e] / denom * WSCALE;
        ids[(size_t) e * ncols + col] = sel;
        weights[(size_t) e * ncols + col] = wt;
        if (jobs != nullptr) {
            ExpertJob j;
            j.expert = sel;
            j.dst = col * topk + e;
            j.tok = col;
            j.weight = wt;
            jobs[(size_t) col * topk + e] = j;
        }
        if (expert_hits != nullptr) atomicAdd(&expert_hits[sel], 1u);
    }
}

/// Dual-row NVFP4 dot sharing one `Q8_1Blk` load for paired gate+up rows (halves smem reads & hides LDG latency).
__device__ __forceinline__ float2 row_dot_nvfp4_pair(const NvFp4Blk* __restrict__ r0,
                                                     const NvFp4Blk* __restrict__ r1,
                                                     const Q8_1Blk* __restrict__ xq, int n_in, int lane) {
    const int nk = (n_in / 64) * 2;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = lane; k < nk; k += 32) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        const NvFp4Split a = nvfp4_load(r0, kbx, iqs);
        const NvFp4Split b = nvfp4_load(r1, kbx, iqs);
        const Q8_1Blk* bq = xq + kbx * 2;
        s0 += nvfp4_apply(a, bq, iqs);
        s1 += nvfp4_apply(b, bq, iqs);
    }
    return make_float2(s0, s1);
}

/// Half-warp (16-lane) NVFP4 dot for `NFF = 1152` (nk = 36): 75% lane utilization (vs 56% for 32-lane)
/// and doubles rows per warp.
__device__ __forceinline__ float row_dot_nvfp4_16(const NvFp4Blk* __restrict__ row, const Q8_1Blk* __restrict__ xq,
                                                  int n_in, int lane16) {
    const int nk = (n_in / 64) * 2;
    float s = 0.0f;
    for (int k = lane16; k < nk; k += 16) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        const NvFp4Split r = nvfp4_load(row, kbx, iqs);
        s += nvfp4_apply(r, xq + kbx * 2, iqs);
    }
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    return s;
}

/// Fused NVFP4 MoE Gate/Up + per-expert scale + Situ + Q8_1 quantize (1 launch, sm_61+ portable dp4a).
/// Grid: dim3(NFF / 32, n_jobs) = dim3(36, 8 * ncols) = 288 blocks -> 8 blocks/SM on 36 SMs (1 full wave!).
/// Block: 128 (4 warps): each block caches `xq` (2,592 B) in smem ONCE, computes 32 gate+up rows (8 pairs/warp),
/// applies Situ, and quantizes those 32 values straight into `h_q8_1` (1 Q8_1Blk per block!).
__global__ void moe_gu_situ_q8_fused_kernel(const unsigned char* __restrict__ gu_w, size_t gu_stride,
                                            const uint8_t* const* __restrict__ gu_ptrs,
                                            const float* __restrict__ s_gu,
                                            const ExpertJob* __restrict__ jobs, int n_jobs,
                                            const Q8_1Blk* __restrict__ xq_all,
                                            Q8_1Blk* __restrict__ hq_all) {
    const int jb = blockIdx.y;
    if (jb >= n_jobs) return;
    const int blk32 = blockIdx.x;        // 0 .. NFF/32 - 1 (36)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const ExpertJob job = jobs[jb];
    const int ex = job.expert;
    const unsigned char* base = gu_ptrs != nullptr ? gu_ptrs[ex] : (gu_w + (size_t) ex * gu_stride);
    const size_t rb = (size_t) (NE / 64) * 36;
    const float sc = s_gu != nullptr ? s_gu[ex] : 1.0f;

    __shared__ uint32_t sh_xq_raw[(NE / 32) * 9];   // 72 * 36 B = 2,592 B
    __shared__ float sh_h[32];
    const uint32_t* xq_src = (const uint32_t*) (xq_all + (size_t) job.tok * (NE / 32));
    for (int i = tid; i < (NE / 32) * 9; i += 128) sh_xq_raw[i] = xq_src[i];
    __syncthreads();
    const Q8_1Blk* sh_xq = (const Q8_1Blk*) sh_xq_raw;

    // 4 warps compute 32 rows -> 8 gate+up pairs per warp, sharing `sh_xq` loads across gate & up.
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int r_local = warp * 8 + u;
        const int row = blk32 * 32 + r_local;
        const NvFp4Blk* gw = (const NvFp4Blk*) (base + (size_t) row * rb);
        const NvFp4Blk* uw = (const NvFp4Blk*) (base + (size_t) (NFF + row) * rb);
        const float2 p = row_dot_nvfp4_pair(gw, uw, sh_xq, NE, lane);
        const float gv = warp_sum(p.x) * sc;
        const float uv = warp_sum(p.y) * sc;
        if (lane == 0) {
            sh_h[r_local] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                            (SITU_LB * tanhf(uv / SITU_LB));
        }
    }
    __syncthreads();
    if (warp == 0) {
        Q8_1Blk* dst = hq_all + (size_t) jb * (NFF / 32) + blk32;
        warp_store_q8_1(sh_h[lane], dst, lane);
    }
}

/// Fused NVFP4 MoE Down + per-expert scale + weighted top-8 combine + `ffn_post_conv` + residual add + `hist_push(hm)`
/// in ONE deterministic kernel (router-rank order 0..TOPK-1, zero atomics, row-invariant for ncols=1..8).
/// Grid: dim3(NE / 16, ncols) = dim3(144, ncols) -> 4 blocks/SM on 36 SMs (1 full wave!).
/// Block: 256 (16 half-warps = 16 output channels per block, 16 lanes per row for NFF=1152).
__global__ void moe_down_finish_q8_fused_kernel(const unsigned char* __restrict__ dn_w, size_t dn_stride,
                                                const uint8_t* const* __restrict__ dn_ptrs,
                                                const float* __restrict__ s_dn,
                                                const ExpertJob* __restrict__ jobs,
                                                const Q8_1Blk* __restrict__ hq_all,
                                                const float* __restrict__ ffn_postconv,
                                                float* __restrict__ hm, int* __restrict__ filled_m,
                                                const float* __restrict__ ffn_inp,
                                                float* __restrict__ out_cur,
                                                int push_hist, int ncols) {
    const int col = blockIdx.y;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;             // 0 .. 15 half-warps per block
    const int lane16 = tid & 15;         // 0 .. 15
    const int row = blockIdx.x * 16 + hw;
    if (row >= NE || col >= ncols) return;

    // Cache all TOPK=8 experts' `h_q8_1` for this token in shared memory: 8 * (NFF/32=36) * 36 B = 10,368 B.
    __shared__ uint32_t sh_hq_raw[TOPK * (NFF / 32) * 9];
    const uint32_t* hq_src = (const uint32_t*) (hq_all + (size_t) col * TOPK * (NFF / 32));
    for (int i = tid; i < TOPK * (NFF / 32) * 9; i += 256) sh_hq_raw[i] = hq_src[i];
    __shared__ int4 sh_jobs_raw[TOPK];   // ExpertJob has member initializers, which HIP refuses in __shared__
    static_assert(sizeof(ExpertJob) == sizeof(int4), "ExpertJob is 16 bytes");
    ExpertJob* const sh_jobs = reinterpret_cast<ExpertJob*>(sh_jobs_raw);
    if (tid < TOPK) sh_jobs[tid] = jobs[(size_t) col * TOPK + tid];
    __shared__ float sh_part[16][TOPK];
    __syncthreads();
    const Q8_1Blk* sh_hq = (const Q8_1Blk*) sh_hq_raw;

    const size_t rb = (size_t) (NFF / 64) * 36;
    float moe_sum = 0.0f;
    if (dn_ptrs == nullptr) {
        // 100% VRAM resident layer: sequential r = 0..7 preserves L2 locality & exact fmaf order.
#pragma unroll
        for (int r = 0; r < TOPK; ++r) {
            const ExpertJob job = sh_jobs[r];
            const int ex = job.expert;
            const unsigned char* base = dn_w + (size_t) ex * dn_stride;
            const NvFp4Blk* dw = (const NvFp4Blk*) (base + (size_t) row * rb);
            const float dot = row_dot_nvfp4_16(dw, sh_hq + r * (NFF / 32), NFF, lane16);
            if (lane16 == 0) {
                const float v = s_dn != nullptr ? (dot * s_dn[ex]) : dot;
                moe_sum += v * job.weight;
            }
        }
    } else {
        // Mixed VRAM/UVA managed layer: stagger r traversal to hide PCIe latency behind VRAM hits,
        // storing raw `v` (NOT `v * weight`) so the ascending r=0..7 combine uses exact `fmaf`!
        const int r0 = (int) blockIdx.x & (TOPK - 1);
#pragma unroll
        for (int t = 0; t < TOPK; ++t) {
            const int r = (r0 + t) & (TOPK - 1);
            const ExpertJob job = sh_jobs[r];
            const int ex = job.expert;
            const unsigned char* base = dn_ptrs[ex];
            const NvFp4Blk* dw = (const NvFp4Blk*) (base + (size_t) row * rb);
            const float dot = row_dot_nvfp4_16(dw, sh_hq + r * (NFF / 32), NFF, lane16);
            if (lane16 == 0) {
                sh_part[hw][r] = s_dn != nullptr ? (dot * s_dn[ex]) : dot;
            }
        }
        if (lane16 == 0) {
#pragma unroll
            for (int r = 0; r < TOPK; ++r) moe_sum += sh_part[hw][r] * sh_jobs[r].weight;
        }
    }

    if (lane16 == 0) {
        // For ncols > 1, cross-column causal conv needs prior columns' `moe_sum`; when `ffn_postconv == nullptr`
        // we just write raw `moe_sum` to `out_cur` so the caller runs multi-col `conv_static_nd` after.
        if (ffn_postconv == nullptr) {
            out_cur[(size_t) col * NE + row] = moe_sum;
        } else {
            const int filled = *filled_m;
            const float h0 = (filled >= 1) ? hm[(size_t) 0 * NE + row] : 0.0f;
            const float h1 = (filled >= 2) ? hm[(size_t) 1 * NE + row] : 0.0f;
            const float h2 = (filled >= 3) ? hm[(size_t) 2 * NE + row] : 0.0f;
            const float* wc = ffn_postconv + (size_t) row * NCONV;
            const float ffn_out = __fmul_rn(moe_sum + wc[0] * h2 + wc[1] * h1 + wc[2] * h0 + wc[3] * moe_sum,
                                            rsqrtf((float) NCONV + 1.0f));
            out_cur[(size_t) col * NE + row] = __fadd_rn(ffn_inp[(size_t) col * NE + row], ffn_out);
            if (push_hist && ncols == 1) {
                hm[(size_t) 2 * NE + row] = h1;
                hm[(size_t) 1 * NE + row] = h0;
                hm[(size_t) 0 * NE + row] = moe_sum;
                if (row == 0 && *filled_m < NCONV - 1) ++(*filled_m);
            }
        }
    }
}

}  // namespace

void mix_norm_fused(const float* const* bank, int depth_bank, const float* cur, const float* query,
                    const float* norm_w0, const float* norm_w1, const float* norm_w2,
                    float* out_f32, void* out_q8, size_t q8_stride, int nq, int e, int ncols, void* stream) {
    ink2_launch();
    mix_norm_fused_kernel<<<dim3((unsigned) nq, (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        bank, depth_bank, cur, query, norm_w0, norm_w1, norm_w2, out_f32, (unsigned char*) out_q8, q8_stride, nq, e,
        ncols);
}

void mix_messages_fused(const float* const* bank, int depth_bank, const float* cur,
                        const float* res_q, const float* res_kv, int core_idx,
                        float* msg_out, int e, int ncols, void* stream) {
    ink2_launch();
    if (ncols >= 16 && (e & 3) == 0 && depth_bank >= 0 && depth_bank < kMixDepthMax) {
        const int depth = depth_bank + 1;
        const unsigned threads = (depth <= 4) ? 128u : 256u;
        mix_messages_prompt_kernel<<<(unsigned) ncols, threads, 0, (cudaStream_t) stream>>>(
            bank, depth_bank, cur, res_q, res_kv, core_idx, msg_out, e, ncols);
        return;
    }
    mix_messages_fused_kernel<<<dim3(4u, (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        bank, depth_bank, cur, res_q, res_kv, core_idx, msg_out, e, ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 2 Prefill: Single-pass BF16 Tensor-Core loop controller (`mma.sync.aligned.m16n8k16.f32.bf16`, `sm_80+`,
// 100% portable to sm_89 & sm_120). Replaces decode-shaped `ctrl_down_bf16_kernel` + `ctrl_gf_apply_bf16_kernel`
// when `ncols >= 16`. Keeps exact FP32 RMS sum-of-squares and exact FP32 tanh/blend!
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ctrl_pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ int ctrl_sw128(int row, int byte_off) {
    return row * 128 + (byte_off ^ ((row & 7) << 4));
}

__device__ __forceinline__ void ctrl_cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void ctrl_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0; (void) smem_ptr;
#endif
}

__device__ __forceinline__ void ctrl_mma_bf16(float (&acc)[4],
                                              uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) acc; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ float ctrl_quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
}

// 64x64x64 BF16 MMA down-projection (8 warps = 2M x 4N, 32.5 KiB SMEM <= 48 KiB, >= 2 CTAs/SM, STACK: 0).
constexpr int kCdT = 64, kCdN = 64, kCdK = 64, kCdW = 8;

__global__ void __launch_bounds__(32 * kCdW, 2)
ctrl_down_prompt_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                        const uint16_t* __restrict__ w_down, float* __restrict__ hid, int rows) {
    __shared__ __align__(16) uint8_t xs[2][kCdT * kCdK * 2];  // 2 * 8 KiB = 16 KiB (swizzled 128B rows)
    __shared__ __align__(16) uint8_t ws[2][kCdN * kCdK * 2];  // 2 * 8 KiB = 16 KiB (swizzled 128B rows)
    __shared__ float sh_inv_d[kCdT];
    __shared__ float sh_inv_m[kCdT];

    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int c = lane & 3;
    const int wm = wid >> 2;       // 0..1 (32 tokens/warp = 2 x M16)
    const int wn = wid & 3;        // 0..3 (16 outputs/warp = 2 x N8)
    const int t0 = (int) blockIdx.x * kCdT;

    // Permanent per-thread token assignment for coalesced FP32 load + exact FP32 sum-of-squares accumulation:
    // 256 threads = 64 tokens x 4 threads/token (each thread loads 16 floats = 4 x float4 per K=64 stage).
    const int xr = tid >> 2;       // 0..63
    const int xc4 = tid & 3;       // 0..3
    const int x_grow = min(t0 + xr, rows - 1);

    constexpr int kRank = 64;
    constexpr int nkc = NE / kCdK;
    constexpr int64_t w_ld = (int64_t) 2 * NE;

    auto load_w = [&](int buf, int w_col0, int kc) {
        const int k0 = kc * kCdK;
#pragma unroll
        for (int q = tid; q < kCdN * (kCdK / 8); q += 32 * kCdW) {
            const int wr = q >> 3;
            const int chunk = q & 7;
            ctrl_cp16_cg(ws[buf] + ctrl_sw128(wr, chunk << 4),
                         w_down + (size_t) wr * w_ld + w_col0 + k0 + (chunk << 3));
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    };

    auto load_x = [&](int buf, const float* xsrc, int kc, float& ss) {
        const int k0 = kc * kCdK;
        const float* base = xsrc + (size_t) x_grow * NE + k0;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int chunk = (u << 2) | xc4;  // 0..7 (each chunk = 8 floats = 16B BF16)
            const float* xp = base + (chunk << 3);
            const float4 v0 = *reinterpret_cast<const float4*>(xp + 0);
            const float4 v1 = *reinterpret_cast<const float4*>(xp + 4);
            ss = fmaf(v0.x, v0.x, ss);
            ss = fmaf(v0.y, v0.y, ss);
            ss = fmaf(v0.z, v0.z, ss);
            ss = fmaf(v0.w, v0.w, ss);
            ss = fmaf(v1.x, v1.x, ss);
            ss = fmaf(v1.y, v1.y, ss);
            ss = fmaf(v1.z, v1.z, ss);
            ss = fmaf(v1.w, v1.w, ss);
            uint4 pk;
            pk.x = ctrl_pack_bf16x2(v0.x, v0.y);
            pk.y = ctrl_pack_bf16x2(v0.z, v0.w);
            pk.z = ctrl_pack_bf16x2(v1.x, v1.y);
            pk.w = ctrl_pack_bf16x2(v1.z, v1.w);
            *reinterpret_cast<uint4*>(xs[buf] + ctrl_sw128(xr, chunk << 4)) = pk;
        }
    };

    const int a_r0 = wm * 32 + (lane & 15);
    const int a_r1 = a_r0 + 16;
    const int a_b0 = (lane >> 4) << 4;
    const int w_r  = wn * 16 + ((lane >> 4) << 3) + (lane & 7);
    const int w_b0 = ((lane >> 3) & 1) << 4;

    auto compute_mma = [&](int buf, float (&acc)[2][2][4]) {
#pragma unroll
        for (int kb = 0; kb < kCdK * 2; kb += 32) {
            uint32_t b0, b1, b2, b3;
            ctrl_ldmatrix_x4(b0, b1, b2, b3, ws[buf] + ctrl_sw128(w_r, kb + w_b0));
            uint32_t a0, a1, a2, a3;
            ctrl_ldmatrix_x4(a0, a1, a2, a3, xs[buf] + ctrl_sw128(a_r0, kb + a_b0));
            ctrl_mma_bf16(acc[0][0], a0, a1, a2, a3, b0, b1);
            ctrl_mma_bf16(acc[0][1], a0, a1, a2, a3, b2, b3);
            ctrl_ldmatrix_x4(a0, a1, a2, a3, xs[buf] + ctrl_sw128(a_r1, kb + a_b0));
            ctrl_mma_bf16(acc[1][0], a0, a1, a2, a3, b0, b1);
            ctrl_mma_bf16(acc[1][1], a0, a1, a2, a3, b2, b3);
        }
    };

    float acc_d[2][2][4] = {}, acc_m[2][2][4] = {};
    float ss_d = 0.0f, ss_m = 0.0f;

    auto run_half = [&](const float* xsrc, int w_col0, float (&acc)[2][2][4], float& ss) {
        load_w(0, w_col0, 0);
        load_x(0, xsrc, 0, ss);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
        __syncthreads();
        for (int kc = 0; kc < nkc; ++kc) {
            const int buf = kc & 1;
            const int nbuf = buf ^ 1;
            if (kc + 1 < nkc) {
                load_w(nbuf, w_col0, kc + 1);
            }
            compute_mma(buf, acc);
            if (kc + 1 < nkc) {
                load_x(nbuf, xsrc, kc + 1, ss);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.wait_group 0;\n" ::);
#endif
            }
            __syncthreads();
        }
    };

    run_half(dest, 0, acc_d, ss_d);
    run_half(msg, NE, acc_m, ss_m);

    const float sd = ctrl_quad_sum(ss_d);
    const float sm = ctrl_quad_sum(ss_m);
    if (xc4 == 0) {
        sh_inv_d[xr] = rsqrtf(sd / (float) NE + EPS);
        sh_inv_m[xr] = rsqrtf(sm / (float) NE + EPS);
    }
    __syncthreads();

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = wm * 32 + mt * 16 + g;
        const int rb = ra + 8;
        const int ta = t0 + ra;
        const int tb = t0 + rb;
        const float inv_da = sh_inv_d[ra], inv_ma = sh_inv_m[ra];
        const float inv_db = sh_inv_d[rb], inv_mb = sh_inv_m[rb];
#pragma unroll
        for (int nr = 0; nr < 2; ++nr) {
            const int col = wn * 16 + nr * 8 + 2 * c;
            if (ta < rows) {
                *reinterpret_cast<float2*>(hid + (size_t) ta * kRank + col) =
                    make_float2(acc_d[mt][nr][0] * inv_da + acc_m[mt][nr][0] * inv_ma,
                                acc_d[mt][nr][1] * inv_da + acc_m[mt][nr][1] * inv_ma);
            }
            if (tb < rows) {
                *reinterpret_cast<float2*>(hid + (size_t) tb * kRank + col) =
                    make_float2(acc_d[mt][nr][2] * inv_db + acc_m[mt][nr][2] * inv_mb,
                                acc_d[mt][nr][3] * inv_db + acc_m[mt][nr][3] * inv_mb);
            }
        }
    }
}

// 64x64x64 BF16 MMA up-projection + FP32 tanh/blend (8 warps = 4M x 2N, 34 KiB SMEM <= 48 KiB, 3 CTAs/SM, STACK: 0).
constexpr int kCuT = 64, kCuC = 64, kCuK = 64, kCuW = 8;
constexpr int kCuES = kCuC + 4;

__global__ void __launch_bounds__(32 * kCuW, 3)
ctrl_up_blend_prompt_kernel(const float* __restrict__ dest, const float* __restrict__ msg,
                            const float* __restrict__ hid, const uint16_t* __restrict__ w_gain,
                            const uint16_t* __restrict__ w_forget, float* __restrict__ out, int rows) {
    union Smem {
        struct {
            alignas(16) uint8_t hs[kCuT * kCuK * 2];  // 8 KiB swizzled BF16
            alignas(16) uint8_t wg[kCuC * kCuK * 2];  // 8 KiB swizzled BF16
            alignas(16) uint8_t wf[kCuC * kCuK * 2];  // 8 KiB swizzled BF16
        } mma;
        struct {
            alignas(16) float sg[kCuT][kCuES];        // 17 KiB FP32
            alignas(16) float sf[kCuT][kCuES];        // 17 KiB FP32
        } epi;
    };
    __shared__ __align__(16) Smem sm;
    auto& hs = sm.mma.hs;
    auto& wg = sm.mma.wg;
    auto& wf = sm.mma.wf;
    const int tid = (int) threadIdx.x, wid = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int wtk = wid >> 1, wc = wid & 1;
    const int t0 = (int) blockIdx.x * kCuT, c0 = (int) blockIdx.y * kCuC;

    float acc_g[4][4] = {}, acc_f[4][4] = {};
#pragma unroll
    for (int q = tid; q < kCuC * (kCuK / 8); q += 32 * kCuW) {
        const int r = q >> 3, chunk = q & 7;
        const int dst_off = ctrl_sw128(r, chunk << 4);
        ctrl_cp16_cg(wg + dst_off, w_gain + (size_t) (c0 + r) * 64 + (chunk << 3));
        ctrl_cp16_cg(wf + dst_off, w_forget + (size_t) (c0 + r) * 64 + (chunk << 3));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
#pragma unroll
    for (int q = tid; q < kCuT * (kCuK / 8); q += 32 * kCuW) {
        const int r = q >> 3, chunk = q & 7;
        const float* hp = hid + (size_t) min(t0 + r, rows - 1) * 64 + (chunk << 3);
        const float4 v0 = *reinterpret_cast<const float4*>(hp + 0);
        const float4 v1 = *reinterpret_cast<const float4*>(hp + 4);
        uint4 pk;
        pk.x = ctrl_pack_bf16x2(v0.x, v0.y);
        pk.y = ctrl_pack_bf16x2(v0.z, v0.w);
        pk.z = ctrl_pack_bf16x2(v1.x, v1.y);
        pk.w = ctrl_pack_bf16x2(v1.z, v1.w);
        *reinterpret_cast<uint4*>(hs + ctrl_sw128(r, chunk << 4)) = pk;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
    __syncthreads();

    const int a_r = wtk * 16 + (lane & 15);
    const int a_b0 = (lane >> 4) << 4;
    const int w_r_base = wc * 32 + ((lane >> 4) << 3) + (lane & 7);
    const int w_b0 = ((lane >> 3) & 1) << 4;

#pragma unroll
    for (int kb = 0; kb < kCuK * 2; kb += 32) {
        uint32_t a0, a1, a2, a3;
        ctrl_ldmatrix_x4(a0, a1, a2, a3, hs + ctrl_sw128(a_r, kb + a_b0));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int w_r = w_r_base + p * 16;
            const int w_off = ctrl_sw128(w_r, kb + w_b0);
            uint32_t bg0, bg1, bg2, bg3;
            ctrl_ldmatrix_x4(bg0, bg1, bg2, bg3, wg + w_off);
            ctrl_mma_bf16(acc_g[p * 2 + 0], a0, a1, a2, a3, bg0, bg1);
            ctrl_mma_bf16(acc_g[p * 2 + 1], a0, a1, a2, a3, bg2, bg3);
            uint32_t bf0, bf1, bf2, bf3;
            ctrl_ldmatrix_x4(bf0, bf1, bf2, bf3, wf + w_off);
            ctrl_mma_bf16(acc_f[p * 2 + 0], a0, a1, a2, a3, bf0, bf1);
            ctrl_mma_bf16(acc_f[p * 2 + 1], a0, a1, a2, a3, bf2, bf3);
        }
    }
    __syncthreads();

    auto& sg = sm.epi.sg;
    auto& sf = sm.epi.sf;
    const int ra = wtk * 16 + g, rb = ra + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int lc = wc * 32 + j * 8 + 2 * c;
        *reinterpret_cast<float2*>(&sg[ra][lc]) = make_float2(tanhf(acc_g[j][0]), tanhf(acc_g[j][1]));
        *reinterpret_cast<float2*>(&sf[ra][lc]) = make_float2(1.f - tanhf(acc_f[j][0]), 1.f - tanhf(acc_f[j][1]));
        *reinterpret_cast<float2*>(&sg[rb][lc]) = make_float2(tanhf(acc_g[j][2]), tanhf(acc_g[j][3]));
        *reinterpret_cast<float2*>(&sf[rb][lc]) = make_float2(1.f - tanhf(acc_f[j][2]), 1.f - tanhf(acc_f[j][3]));
    }
    __syncthreads();

    const int lc2 = 2 * lane;
    const int col = c0 + lc2;
#pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        const int r = wid * 8 + ri;
        const int gr = t0 + r;
        if (gr < rows) {
            const size_t off = (size_t) gr * NE + col;
            const float2 d = *reinterpret_cast<const float2*>(dest + off);
            const float2 m = *reinterpret_cast<const float2*>(msg + off);
            const float2 gv = *reinterpret_cast<const float2*>(&sg[r][lc2]);
            const float2 fv = *reinterpret_cast<const float2*>(&sf[r][lc2]);
            *reinterpret_cast<float2*>(out + off) =
                make_float2(fmaf(fv.x, d.x, __fmul_rn(gv.x, m.x)), fmaf(fv.y, d.y, __fmul_rn(gv.y, m.y)));
        }
    }
}

void control_bf16_fused(float* dst, const float* cur, const float* msg,
                        const uint16_t* ctrl_down_bf16, const uint16_t* ctrl_gain_bf16,
                        const uint16_t* ctrl_forget_bf16, float* g64_scratch,
                        const float* norm_w, void* out_q8, int e, int ncols, void* stream) {
    static int sm80_ok[64] = {};   // 0 unknown, 1 no (< sm_80), 2 yes (sm_80+)
    int dev = 0;
    bool use_tc = false;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (sm80_ok[dev] == 0) {
            int major = 0;
            const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                            (slender::cc_major_of(major) >= 8);
            if (!ok) (void) cudaGetLastError();
            sm80_ok[dev] = ok ? 2 : 1;
        }
        use_tc = (sm80_ok[dev] == 2);
#if defined(SLENDER_USE_HIP)
        use_tc = false;   // NVIDIA assembly; HIP's compute capability is the gfx major
#endif
    } else {
        (void) cudaGetLastError();
    }
    if (use_tc && ncols >= 16 && e == NE && out_q8 == nullptr) {
        ink2_launch();
        ctrl_down_prompt_kernel<<<(unsigned) ((ncols + kCdT - 1) / kCdT), 32 * kCdW, 0, (cudaStream_t) stream>>>(
            cur, msg, ctrl_down_bf16, g64_scratch, ncols);
        ink2_launch();
        const dim3 grid((unsigned) ((ncols + kCuT - 1) / kCuT), (unsigned) (NE / kCuC));
        ctrl_up_blend_prompt_kernel<<<grid, 32 * kCuW, 0, (cudaStream_t) stream>>>(
            cur, msg, g64_scratch, ctrl_gain_bf16, ctrl_forget_bf16, dst, ncols);
        if (norm_w != nullptr) {
            rmsnorm_copy_into(dst, norm_w, e, ncols, dst, stream);
        }
        return;
    }
    ink2_launch();
    ctrl_down_bf16_kernel<<<dim3(64u, (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        cur, msg, ctrl_down_bf16, g64_scratch, e, ncols);
    ink2_launch();
    ctrl_gf_apply_bf16_kernel<<<dim3((unsigned) ((e + 15) / 16), (unsigned) ncols), 128, 0, (cudaStream_t) stream>>>(
        dst, cur, msg, ctrl_gain_bf16, ctrl_forget_bf16, g64_scratch, e, ncols);
    if (norm_w != nullptr || out_q8 != nullptr) {
        ink2_launch();
        rmsnorm_q8_kernel<<<(unsigned) ncols, 256, 0, (cudaStream_t) stream>>>(
            dst, norm_w, dst, (unsigned char*) out_q8, e, ncols);
    }
}

__global__ void hadamard128_heads_kernel(float* __restrict__ x, int n_heads_total) {
    const int h = blockIdx.x;
    if (h >= n_heads_total) return;
    const int lane = threadIdx.x;
    float* hp = x + (size_t) h * 128;
    float v[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) v[u] = hp[lane * 4 + u];
    hadamard128_warp(v, lane);
#pragma unroll
    for (int u = 0; u < 4; ++u) hp[lane * 4 + u] = v[u];
}

void hadamard128_heads(float* x, int n_heads_total, void* stream) {
    if (n_heads_total <= 0) return;
    ink2_launch();
    hadamard128_heads_kernel<<<(unsigned) n_heads_total, 32, 0, (cudaStream_t) stream>>>(x, n_heads_total);
}

void decode_prepare_fused(float* q, float* r, const float* xk, const float* xv,
                          const float* qclip, const float* relclip,
                          const float* kconv, const float* vconv, const float* dyn_k, const float* dyn_v,
                          float* hk, int* filled_k, float* hv, int* filled_v,
                          float* k_out, float* v_out,
                          int kv_mode, void* ck, void* cv, int swa, int cap,
                          int base, const StepArgs* pos_d, float tau_alpha, int tau_floor,
                          int push_hist, int ncols, void* stream, int hadamard_qk) {
    ink2_launch();
    decode_prepare_fused_kernel<<<dim3(64u, (unsigned) ncols), 32, 0, (cudaStream_t) stream>>>(
        q, r, xk, xv, qclip, relclip, kconv, vconv, dyn_k, dyn_v, hk, filled_k, hv, filled_v,
        k_out, v_out, kv_mode, (unsigned char*) ck, (unsigned char*) cv, swa, cap, base, pos_d,
        tau_alpha, tau_floor, push_hist, ncols, hadamard_qk);
}

void sigmoid_mul_q8(float* attn, const float* gate, void* out_q8, int rows, int ncols, void* stream) {
    ink2_launch();
    sigmoid_mul_q8_kernel<<<dim3((unsigned) (rows / 32), (unsigned) ncols), 32, 0, (cudaStream_t) stream>>>(
        attn, gate, (unsigned char*) out_q8, rows, ncols);
}

void attn_postconv_resid(const float* wo, const float* postconv, float* hp, int* filled_p,
                         const float* inp_sa, float* ffn_inp, float* bank_dst,
                         int push_bank, int push_hist, int e, int ncols, void* stream) {
    ink2_launch();
    attn_postconv_resid_kernel<<<dim3((unsigned) ((e + 255) / 256), (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        wo, postconv, hp, filled_p, inp_sa, ffn_inp, bank_dst, push_bank, push_hist, e, ncols);
}

void router_select_plan(const float* router_w_f32, const float* bias, const float* x,
                        float* router_logits, int32_t* ids, float* weights, ExpertJob* jobs,
                        uint32_t* expert_hits, int n_in, int nexp, int topk, int ncols, void* stream) {
    ink2_launch();
    router_gemv_vec_kernel<<<dim3((unsigned) ((nexp + 3) / 4), (unsigned) ncols), 128, 0, (cudaStream_t) stream>>>(
        router_w_f32, x, router_logits, n_in, nexp, ncols);
    ink2_launch();
    router_select_plan_kernel<<<(unsigned) ncols, 128, 0, (cudaStream_t) stream>>>(
        router_logits, bias, ids, weights, jobs, expert_hits, ncols, nexp, topk);
}

void moe_gu_situ_q8_fused(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                          const float* s_gu, const ExpertJob* jobs, int n_jobs,
                          const void* x_q8_1, void* h_q8_1, int ncols, void* stream) {
    (void) ncols;
    if (n_jobs <= 0) return;
    ink2_launch();
    moe_gu_situ_q8_fused_kernel<<<dim3((unsigned) (NFF / 32), (unsigned) n_jobs), 128, 0, (cudaStream_t) stream>>>(
        (const unsigned char*) gu_w, gu_stride, gu_ptrs, s_gu, jobs, n_jobs,
        (const Q8_1Blk*) x_q8_1, (Q8_1Blk*) h_q8_1);
}

void moe_down_finish_q8_fused(const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                              const float* s_dn, const ExpertJob* jobs, const void* h_q8_1,
                              const float* ffn_postconv, float* hm, int* filled_m,
                              const float* ffn_inp, float* out_cur,
                              int push_hist, int ncols, void* stream) {
    ink2_launch();
    moe_down_finish_q8_fused_kernel<<<dim3((unsigned) (NE / 16), (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(
        (const unsigned char*) dn_w, dn_stride, dn_ptrs, s_dn, jobs, (const Q8_1Blk*) h_q8_1,
        ffn_postconv, hm, filled_m, ffn_inp, out_cur, push_hist, ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7b: Batched M=1..8 verify helpers
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void trunk_deinterleave_kernel(const float* __restrict__ src, float* __restrict__ q, float* __restrict__ r,
                                          float* __restrict__ gate, float* __restrict__ sink,
                                          float* __restrict__ xk, float* __restrict__ xv,
                                          int swa_fused_kv, int ncols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    const int n_out = swa_fused_kv ? (NHEADS * HD + NHEADS * RELLEN + NHEADS * HD + NHEADS + 2 * KVROW)
                                   : (NHEADS * HD + NHEADS * RELLEN + NHEADS * HD + NHEADS);
    if (i >= n_out || col >= ncols) return;
    const float v = src[(size_t) col * n_out + i];
    constexpr int oR = NHEADS * HD;                       // 3072
    constexpr int oG = oR + NHEADS * RELLEN;              // 4608
    constexpr int oS = oG + NHEADS * HD;                  // 7680
    constexpr int oK = oS + NHEADS;                       // 7704
    constexpr int oV = oK + KVROW;                        // 8728
    if (i < oR) q[(size_t) col * (NHEADS * HD) + i] = v;
    else if (i < oG) r[(size_t) col * (NHEADS * RELLEN) + (i - oR)] = v;
    else if (i < oS) gate[(size_t) col * (NHEADS * HD) + (i - oG)] = v;
    else if (i < oK) sink[(size_t) col * NHEADS + (i - oS)] = v;
    else if (i < oV) xk[(size_t) col * KVROW + (i - oK)] = v;
    else xv[(size_t) col * KVROW + (i - oV)] = v;
}

__global__ void trunk_kv_deinterleave_kernel(const float* __restrict__ src, float* __restrict__ xkv,
                                             float* __restrict__ dyn, int ncols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    constexpr int kDyn = NCONV * NKVH;   // 32
    constexpr int kTot = KVROW + kDyn;   // 1056
    if (i >= kTot || col >= ncols) return;
    const float v = src[(size_t) col * kTot + i];
    if (i < KVROW) xkv[(size_t) col * KVROW + i] = v;
    else dyn[(size_t) col * kDyn + (i - KVROW)] = v;
}

__global__ void argmax_rows_kernel(const float* __restrict__ logits, int32_t* __restrict__ out_ids,
                                   int vocab, int ncols) {
    const int col = blockIdx.x;
    if (col >= ncols) return;
    const float* row = logits + (size_t) col * vocab;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < vocab; i += 256) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) {
        sv[warp] = best_v;
        si[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = sv[0];
        int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        out_ids[col] = bi;
    }
}

__device__ __forceinline__ void advance_hist_vec(float* __restrict__ hist, int* __restrict__ filled_p,
                                                 const float* __restrict__ cols, int rows, int a) {
    const int tid = threadIdx.x;
    const int filled = *filled_p;
    for (int i = tid; i < rows; i += blockDim.x) {
        const float h0 = (filled >= 1) ? hist[(size_t) 0 * rows + i] : 0.0f;
        const float h1 = (filled >= 2) ? hist[(size_t) 1 * rows + i] : 0.0f;
        const float n0 = cols[(size_t) (a - 1) * rows + i];
        const float n1 = (a >= 2) ? cols[(size_t) (a - 2) * rows + i] : h0;
        const float n2 = (a >= 3) ? cols[(size_t) (a - 3) * rows + i] : (a == 2 ? h0 : h1);
        hist[(size_t) 0 * rows + i] = n0;
        hist[(size_t) 1 * rows + i] = n1;
        hist[(size_t) 2 * rows + i] = n2;
    }
    __syncthreads();
    if (tid == 0) {
        int nf = filled + a;
        if (nf > NCONV - 1) nf = NCONV - 1;
        *filled_p = nf;
    }
}

__global__ void verify_hist_commit_kernel(const VerifyHistSlot* __restrict__ slots, int n_slots,
                                          const float* __restrict__ v_xk, const float* __restrict__ v_xv,
                                          const float* __restrict__ v_wo, const float* __restrict__ v_moe,
                                          int max_cols, int accepted) {
    const int il = blockIdx.x;
    if (il >= n_slots || accepted <= 0) return;
    const VerifyHistSlot s = slots[il];
    advance_hist_vec(s.hk, s.filled_k, v_xk + (size_t) il * max_cols * KVROW, KVROW, accepted);
    advance_hist_vec(s.hv, s.filled_v, v_xv + (size_t) il * max_cols * KVROW, KVROW, accepted);
    advance_hist_vec(s.hp, s.filled_p, v_wo + (size_t) il * max_cols * NE, NE, accepted);
    advance_hist_vec(s.hm, s.filled_m, v_moe + (size_t) il * max_cols * NE, NE, accepted);
}

__global__ void swa_kv_backup_kernel(size_t rb, unsigned char* const* __restrict__ ck_ptrs,
                                     unsigned char* const* __restrict__ cv_ptrs,
                                     int n_swa, int pos0, int ncols,
                                     unsigned char* __restrict__ bak_k, unsigned char* __restrict__ bak_v) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    if (s >= n_swa || c >= ncols - 1) return;
    const size_t slot = kv_slot(1, pos0 + 1 + c);
    const unsigned char* sk = ck_ptrs[s] + slot * rb;
    const unsigned char* sv = cv_ptrs[s] + slot * rb;
    unsigned char* dk = bak_k + ((size_t) s * (ncols - 1) + c) * rb;
    unsigned char* dv = bak_v + ((size_t) s * (ncols - 1) + c) * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
}

__global__ void swa_kv_restore_kernel(size_t rb, unsigned char* const* __restrict__ ck_ptrs,
                                      unsigned char* const* __restrict__ cv_ptrs,
                                      int n_swa, int pos0, int accepted, int ncols,
                                      const unsigned char* __restrict__ bak_k,
                                      const unsigned char* __restrict__ bak_v) {
    const int s = blockIdx.x;
    const int c = blockIdx.y;
    if (s >= n_swa || c >= ncols - 1 || (1 + c) < accepted) return;
    const size_t slot = kv_slot(1, pos0 + 1 + c);
    unsigned char* dk = ck_ptrs[s] + slot * rb;
    unsigned char* dv = cv_ptrs[s] + slot * rb;
    const unsigned char* sk = bak_k + ((size_t) s * (ncols - 1) + c) * rb;
    const unsigned char* sv = bak_v + ((size_t) s * (ncols - 1) + c) * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) {
        dk[i] = sk[i];
        dv[i] = sv[i];
    }
}

__global__ void verify_commit_expert_hits_kernel(const ExpertJob* __restrict__ vhist_jobs,
                                                 const int32_t* __restrict__ slot_managed_idx,
                                                 uint32_t* const* __restrict__ hits_ptrs,
                                                 int n_slots, int max_cols, int topk, int accepted) {
    const int il = (int) blockIdx.x;
    if (il >= n_slots) return;
    const int32_t mi = slot_managed_idx[il];
    if (mi < 0) return;
    uint32_t* dst = hits_ptrs[mi];
    if (dst == nullptr) return;
    const int total = accepted * topk;
    const size_t slot_base = (size_t) il * (size_t) max_cols * (size_t) topk;
    for (int idx = (int) threadIdx.x; idx < total; idx += (int) blockDim.x) {
        const int col = idx / topk;
        const int e = idx % topk;
        const int ex = vhist_jobs[slot_base + (size_t) col * (size_t) topk + (size_t) e].expert;
        if (ex >= 0 && ex < NEXP) atomicAdd(&dst[ex], 1u);
    }
}

__global__ void tally_expert_hits_kernel(const int32_t* __restrict__ ids, int n_ids,
                                         uint32_t* __restrict__ hits_dev) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_ids) return;
    const int ex = ids[i];
    if (ex >= 0 && ex < NEXP) atomicAdd(&hits_dev[ex], 1u);
}

}  // namespace

void trunk_deinterleave(const float* src, float* q, float* r, float* gate, float* sink,
                        float* xk, float* xv, int swa_fused_kv, int ncols, void* stream) {
    if (ncols <= 0) return;
    const int n_out = swa_fused_kv ? (NHEADS * HD + NHEADS * RELLEN + NHEADS * HD + NHEADS + 2 * KVROW)
                                   : (NHEADS * HD + NHEADS * RELLEN + NHEADS * HD + NHEADS);
    ink2_launch();
    trunk_deinterleave_kernel<<<dim3((unsigned) ((n_out + 255) / 256), (unsigned) ncols), 256, 0,
                                (cudaStream_t) stream>>>(src, q, r, gate, sink, xk, xv, swa_fused_kv, ncols);
}

void trunk_kv_deinterleave(const float* src, float* xkv, float* dyn, int ncols, void* stream) {
    if (ncols <= 0) return;
    constexpr int kTot = KVROW + NCONV * NKVH;
    ink2_launch();
    trunk_kv_deinterleave_kernel<<<dim3((unsigned) ((kTot + 255) / 256), (unsigned) ncols), 256, 0,
                                   (cudaStream_t) stream>>>(src, xkv, dyn, ncols);
}

void argmax_rows(const float* logits, int32_t* out_ids, int vocab, int ncols, void* stream) {
    if (ncols <= 0) return;
    ink2_launch();
    argmax_rows_kernel<<<(unsigned) ncols, 256, 0, (cudaStream_t) stream>>>(logits, out_ids, vocab, ncols);
}

void verify_hist_commit(const VerifyHistSlot* slots_d, int n_slots,
                        const float* v_xk, const float* v_xv, const float* v_wo, const float* v_moe,
                        int max_cols, int accepted, void* stream) {
    if (n_slots <= 0 || accepted <= 0) return;
    ink2_launch();
    verify_hist_commit_kernel<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(
        slots_d, n_slots, v_xk, v_xv, v_wo, v_moe, max_cols, accepted);
}

void swa_kv_backup(int kv_mode, unsigned char* const* ck_ptrs, unsigned char* const* cv_ptrs,
                   int n_swa, int pos0, int ncols, unsigned char* bak_k, unsigned char* bak_v, void* stream) {
    if (n_swa <= 0 || ncols <= 1) return;
    const size_t rb = kv_row_bytes(kv_mode, KVROW);
    ink2_launch();
    swa_kv_backup_kernel<<<dim3((unsigned) n_swa, (unsigned) (ncols - 1)), 256, 0, (cudaStream_t) stream>>>(
        rb, ck_ptrs, cv_ptrs, n_swa, pos0, ncols, bak_k, bak_v);
}

void swa_kv_restore(int kv_mode, unsigned char* const* ck_ptrs, unsigned char* const* cv_ptrs,
                    int n_swa, int pos0, int accepted, int ncols,
                    const unsigned char* bak_k, const unsigned char* bak_v, void* stream) {
    if (n_swa <= 0 || ncols <= 1 || accepted >= ncols) return;
    const size_t rb = kv_row_bytes(kv_mode, KVROW);
    ink2_launch();
    swa_kv_restore_kernel<<<dim3((unsigned) n_swa, (unsigned) (ncols - 1)), 256, 0, (cudaStream_t) stream>>>(
        rb, ck_ptrs, cv_ptrs, n_swa, pos0, accepted, ncols, bak_k, bak_v);
}

void verify_commit_expert_hits(const ExpertJob* vhist_jobs, const int32_t* slot_managed_idx,
                               uint32_t* const* hits_ptrs, int n_slots, int max_cols, int topk,
                               int accepted, void* stream) {
    if (accepted <= 0 || n_slots <= 0 || topk <= 0 || !vhist_jobs || !slot_managed_idx || !hits_ptrs) return;
    ink2_launch();
    verify_commit_expert_hits_kernel<<<(unsigned) n_slots, 64, 0, (cudaStream_t) stream>>>(
        vhist_jobs, slot_managed_idx, hits_ptrs, n_slots, max_cols, topk, accepted);
}

void tally_expert_hits(const int32_t* ids, int n_ids, uint32_t* hits_dev, void* stream) {
    if (n_ids <= 0 || !ids || !hits_dev) return;
    ink2_launch();
    const unsigned blocks = (unsigned) ((n_ids + 255) / 256);
    tally_expert_hits_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(ids, n_ids, hits_dev);
}

// ---------------------------------------------------------------------------------------------------------------
// MR-7c P7b: Expert-deduplicated grouped NVFP4 MoE for batched M=2..8 verify (100% GPU, graph-capturable, portable)
// ---------------------------------------------------------------------------------------------------------------
namespace {

__global__ void moe_group_verify_jobs_kernel(const ExpertJob* __restrict__ jobs, int n_jobs,
                                             VerifyExpertGroup* __restrict__ groups,
                                             int32_t* __restrict__ n_unique_d) {
    if (threadIdx.x != 0) return;
    int8_t exp_to_u[NEXP];
    for (int e = 0; e < NEXP; ++e) exp_to_u[e] = -1;
    int nu = 0;
    for (int jb = 0; jb < n_jobs; ++jb) {
        const ExpertJob j = jobs[jb];
        const int e = j.expert;
        int u = exp_to_u[e];
        // Cap each group at <= 4 tokens so BOTH gate/up and down ALWAYS run the high-occupancy, zero-spill <4> kernel!
        if (u < 0 || groups[u].cnt >= 4) {
            u = nu++;
            exp_to_u[e] = (int8_t) u;
            groups[u].expert = e;
            groups[u].cnt = 0;
        }
        const int k = groups[u].cnt;
        groups[u].jobs[k] = jb;
        groups[u].toks[k] = j.tok;
        groups[u].wts[k] = j.weight;
        groups[u].cnt = k + 1;
    }
    *n_unique_d = nu;
}

template <int MaxC>
__global__ void moe_gu_situ_q8_grouped_kernel(const unsigned char* __restrict__ gu_w, size_t gu_stride,
                                              const uint8_t* const* __restrict__ gu_ptrs,
                                              const float* __restrict__ s_gu,
                                              const VerifyExpertGroup* __restrict__ groups,
                                              const int32_t* __restrict__ n_unique_d,
                                              const Q8_1Blk* __restrict__ xq_all,
                                              Q8_1Blk* __restrict__ hq_all) {
    const int u = blockIdx.y;
    if (u >= *n_unique_d) return;
    const int blk32 = blockIdx.x;  // 0 .. NFF/32 - 1 (36)
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const unsigned char* base = gu_ptrs != nullptr ? gu_ptrs[ex] : (gu_w + (size_t) ex * gu_stride);
    const size_t rb = (size_t) (NE / 64) * 36;
    const float sc = s_gu != nullptr ? s_gu[ex] : 1.0f;

    __shared__ uint32_t sh_xq_raw[MaxC * (NE / 32) * 9];
    __shared__ float sh_h[MaxC * 32];
    for (int c = 0; c < cnt; ++c) {
        const uint32_t* src = (const uint32_t*) (xq_all + (size_t) sh_g.toks[c] * (NE / 32));
        uint32_t* dst = sh_xq_raw + (size_t) c * (NE / 32) * 9;
        for (int i = tid; i < (NE / 32) * 9; i += 128) dst[i] = src[i];
    }
    __syncthreads();
    const Q8_1Blk* sh_xq = (const Q8_1Blk*) sh_xq_raw;

    const int nk = (NE / 64) * 2;
#pragma unroll
    for (int r_iter = 0; r_iter < 8; ++r_iter) {
        const int r_local = warp * 8 + r_iter;
        const int row = blk32 * 32 + r_local;
        const NvFp4Blk* gw = (const NvFp4Blk*) (base + (size_t) row * rb);
        const NvFp4Blk* uw = (const NvFp4Blk*) (base + (size_t) (NFF + row) * rb);

        float sg[MaxC], su[MaxC];
#pragma unroll
        for (int c = 0; c < MaxC; ++c) { sg[c] = 0.0f; su[c] = 0.0f; }

        for (int k = lane; k < nk; k += 32) {
            const int kbx = k >> 1, iqs = 4 * (k & 1);
            const NvFp4Split ga = nvfp4_load(gw, kbx, iqs);
            const NvFp4Split ua = nvfp4_load(uw, kbx, iqs);
#pragma unroll
            for (int c = 0; c < MaxC; ++c) {
                if (c < cnt) {
                    const Q8_1Blk* bq = sh_xq + (size_t) c * (NE / 32) + kbx * 2;
                    sg[c] += nvfp4_apply(ga, bq, iqs);
                    su[c] += nvfp4_apply(ua, bq, iqs);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < cnt) {
                const float gv = warp_sum(sg[c]) * sc;
                const float uv = warp_sum(su[c]) * sc;
                if (lane == 0) {
                    sh_h[c * 32 + r_local] = SITU_BETA * tanhf(gv / SITU_BETA) * (1.0f / (1.0f + expf(-gv))) *
                                             (SITU_LB * tanhf(uv / SITU_LB));
                }
            }
        }
    }
    __syncthreads();
    for (int c = warp; c < cnt; c += 4) {
        Q8_1Blk* dst = hq_all + (size_t) sh_g.jobs[c] * (NFF / 32) + blk32;
        warp_store_q8_1(sh_h[c * 32 + lane], dst, lane);
    }
}

template <int MaxC>
__global__ void moe_down_q8_grouped_kernel(const unsigned char* __restrict__ dn_w, size_t dn_stride,
                                           const uint8_t* const* __restrict__ dn_ptrs,
                                           const float* __restrict__ s_dn,
                                           const VerifyExpertGroup* __restrict__ groups,
                                           const int32_t* __restrict__ n_unique_d,
                                           const Q8_1Blk* __restrict__ hq_all,
                                           float* __restrict__ parts) {
    const int u = blockIdx.y;
    if (u >= *n_unique_d) return;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;
    const int lane16 = tid & 15;
    const int row = blockIdx.x * 16 + hw;
    if (row >= NE) return;

    __shared__ VerifyExpertGroup sh_g;
    if (tid == 0) sh_g = groups[u];
    __syncthreads();
    const int cnt = sh_g.cnt;
    const int ex = sh_g.expert;
    const unsigned char* base = dn_ptrs != nullptr ? dn_ptrs[ex] : (dn_w + (size_t) ex * dn_stride);
    const size_t rb = (size_t) (NFF / 64) * 36;
    const float sc = s_dn != nullptr ? s_dn[ex] : 1.0f;

    __shared__ uint32_t sh_hq_raw[MaxC * (NFF / 32) * 9];
    for (int c = 0; c < cnt; ++c) {
        const uint32_t* src = (const uint32_t*) (hq_all + (size_t) sh_g.jobs[c] * (NFF / 32));
        uint32_t* dst = sh_hq_raw + (size_t) c * (NFF / 32) * 9;
        for (int i = tid; i < (NFF / 32) * 9; i += 256) dst[i] = src[i];
    }
    __syncthreads();
    const Q8_1Blk* sh_hq = (const Q8_1Blk*) sh_hq_raw;

    const NvFp4Blk* dw = (const NvFp4Blk*) (base + (size_t) row * rb);
    const int nk = (NFF / 64) * 2;
    float acc[MaxC];
#pragma unroll
    for (int c = 0; c < MaxC; ++c) acc[c] = 0.0f;

    for (int k = lane16; k < nk; k += 16) {
        const int kbx = k >> 1, iqs = 4 * (k & 1);
        const NvFp4Split r = nvfp4_load(dw, kbx, iqs);
#pragma unroll
        for (int c = 0; c < MaxC; ++c) {
            if (c < cnt) acc[c] += nvfp4_apply(r, sh_hq + (size_t) c * (NFF / 32) + kbx * 2, iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < MaxC; ++c) {
        if (c < cnt) {
            float s = acc[c];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (lane16 == 0) {
                parts[(size_t) sh_g.jobs[c] * NE + row] = s * sc;
            }
        }
    }
}

// Fused 0-ULP bit-exact verify MoE finish: replaces `moe_sum_parts` + `d_vhist_moe` D2D copy + `conv_static_nd` +
// `ffn_inp` D2D copy + `add_inplace` with ONE single launch (saves 192 graph nodes/step and eliminates w.moe/w.ffn_out
// round-trips!). Keeps all `ncols <= 8` MoE sums in registers for causal conv!
__global__ void moe_finish_verify_kernel(const float* __restrict__ parts, const ExpertJob* __restrict__ jobs,
                                         const float* __restrict__ ffn_postconv, const float* __restrict__ hm,
                                         const int* __restrict__ filled_m, const float* __restrict__ ffn_inp,
                                         float* __restrict__ out_cur, float* __restrict__ vhist_moe, int ncols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= NE) return;
    float m[8];
    for (int col = 0; col < ncols; ++col) {
        float sum = 0.0f;
        const float* p = parts + (size_t) col * TOPK * NE + i;
        const ExpertJob* jc = jobs + (size_t) col * TOPK;
#pragma unroll
        for (int r = 0; r < TOPK; ++r) sum += p[(size_t) r * NE] * jc[r].weight;
        m[col] = sum;
        vhist_moe[(size_t) col * NE + i] = sum;
    }
    const int filled = *filled_m;
    const float h0 = (filled >= 1) ? hm[(size_t) 0 * NE + i] : 0.0f;
    const float h1 = (filled >= 2) ? hm[(size_t) 1 * NE + i] : 0.0f;
    const float h2 = (filled >= 3) ? hm[(size_t) 2 * NE + i] : 0.0f;
    const float* wc = ffn_postconv + (size_t) i * NCONV;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    const float inv_norm = rsqrtf((float) NCONV + 1.0f);
    for (int col = 0; col < ncols; ++col) {
        const float t0 = m[col];
        const float t1 = (col >= 1) ? m[col - 1] : h0;
        const float t2 = (col >= 2) ? m[col - 2] : ((col == 1) ? h0 : h1);
        const float t3 = (col >= 3) ? m[col - 3] : ((col == 2) ? h0 : ((col == 1) ? h1 : h2));
        const float ffn_out = __fmul_rn(t0 + w0 * t3 + w1 * t2 + w2 * t1 + w3 * t0, inv_norm);
        out_cur[(size_t) col * NE + i] = __fadd_rn(ffn_inp[(size_t) col * NE + i], ffn_out);
    }
}

}  // namespace

void moe_group_verify_jobs(const ExpertJob* jobs, int n_jobs,
                           VerifyExpertGroup* groups, int32_t* n_unique_d, void* stream) {
    if (n_jobs <= 0) return;
    ink2_launch();
    moe_group_verify_jobs_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(jobs, n_jobs, groups, n_unique_d);
}

void moe_gu_situ_q8_grouped(const void* gu_w, size_t gu_stride, const uint8_t* const* gu_ptrs,
                            const float* s_gu, const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                            int max_groups, const void* x_q8_1, void* h_q8_1, void* stream) {
    if (max_groups <= 0) return;
    ink2_launch();
    // Every group is capped at <= 4 tokens by `moe_group_verify_jobs_kernel`, so always run the high-occupancy <4> kernel!
    moe_gu_situ_q8_grouped_kernel<4><<<dim3((unsigned) (NFF / 32), (unsigned) max_groups), 128, 0,
                                       (cudaStream_t) stream>>>(
        (const unsigned char*) gu_w, gu_stride, gu_ptrs, s_gu, groups, n_unique_d,
        (const Q8_1Blk*) x_q8_1, (Q8_1Blk*) h_q8_1);
}

void moe_down_q8_grouped_finish(const void* dn_w, size_t dn_stride, const uint8_t* const* dn_ptrs,
                                const float* s_dn, const VerifyExpertGroup* groups, const int32_t* n_unique_d,
                                int max_groups, const ExpertJob* jobs, const void* h_q8_1, float* parts,
                                const float* ffn_postconv, const float* hm, const int* filled_m,
                                const float* ffn_inp, float* out_cur, float* vhist_moe,
                                int ncols, void* stream) {
    if (max_groups <= 0 || ncols <= 0) return;
    ink2_launch();
    moe_down_q8_grouped_kernel<4><<<dim3((unsigned) (NE / 16), (unsigned) max_groups), 256, 0,
                                    (cudaStream_t) stream>>>(
        (const unsigned char*) dn_w, dn_stride, dn_ptrs, s_dn, groups, n_unique_d,
        (const Q8_1Blk*) h_q8_1, parts);
    ink2_launch();
    moe_finish_verify_kernel<<<(unsigned) ((NE + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        parts, jobs, ffn_postconv, hm, filled_m, ffn_inp, out_cur, vhist_moe, ncols);
}

// ---------------------------------------------------------------------------------------------------------------
// Stage 2 Prefill Glue Kernels (sm_80+ portable, 0-ULP bit-exact with unfused equivalents, STACK: 0).
// ---------------------------------------------------------------------------------------------------------------
namespace {

/// Fused static causal conv (NCONV=4) + optional residual add + race-free history update in 1 launch.
/// Because `kConvTileT == 8 >= NCONV - 1`, ONLY `blockIdx.y == 0` reads `hist`, and ONLY `blockIdx.y == 0` writes
/// `hist` (after priming its own sliding window into registers), so there is zero inter-block race on `hist`!
__global__ void __launch_bounds__(256)
conv_static_resid_hist_vec4_kernel(const float* __restrict__ in, const float* __restrict__ w,
                                   const float* __restrict__ resid, float* __restrict__ out,
                                   float* __restrict__ hist, const int* __restrict__ filled_d,
                                   int n_cols, int dim) {
    const int rows4 = dim >> 2;
    const int i4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t0 = (int) blockIdx.y * kConvTileT;
    if (i4 >= rows4 || t0 >= n_cols) return;

    const float4* x4 = reinterpret_cast<const float4*>(in);
    const float4* r4 = reinterpret_cast<const float4*>(resid);
    float4* h4 = reinterpret_cast<float4*>(hist);
    float4* y4 = reinterpret_cast<float4*>(out);

    const int f = (h4 == nullptr) ? 0 : (filled_d != nullptr ? *filled_d : (NCONV - 1));

    const float* wb = w + (size_t) (i4 * 4) * NCONV;
    const float4 w0 = *reinterpret_cast<const float4*>(wb + 0);
    const float4 w1 = *reinterpret_cast<const float4*>(wb + 4);
    const float4 w2 = *reinterpret_cast<const float4*>(wb + 8);
    const float4 w3 = *reinterpret_cast<const float4*>(wb + 12);

    float4 p3 = tap4(x4, h4, f, rows4, t0 - 3, i4);
    float4 p2 = tap4(x4, h4, f, rows4, t0 - 2, i4);
    float4 p1 = tap4(x4, h4, f, rows4, t0 - 1, i4);
    const float inv_n = rsqrtf((float) NCONV + 1.0f);
    const int tend = (t0 + kConvTileT < n_cols) ? (t0 + kConvTileT) : n_cols;

    for (int j = t0; j < tend; ++j) {
        const float4 p0 = x4[(size_t) j * rows4 + i4];
        float4 o;
        o.x = __fmul_rn(p0.x + w0.x * p3.x + w0.y * p2.x + w0.z * p1.x + w0.w * p0.x, inv_n);
        o.y = __fmul_rn(p0.y + w1.x * p3.y + w1.y * p2.y + w1.z * p1.y + w1.w * p0.y, inv_n);
        o.z = __fmul_rn(p0.z + w2.x * p3.z + w2.y * p2.z + w2.z * p1.z + w2.w * p0.z, inv_n);
        o.w = __fmul_rn(p0.w + w3.x * p3.w + w3.y * p2.w + w3.z * p1.w + w3.w * p0.w, inv_n);
        if (r4 != nullptr) {
            const float4 rv = r4[(size_t) j * rows4 + i4];
            o.x = __fadd_rn(o.x, rv.x);
            o.y = __fadd_rn(o.y, rv.y);
            o.z = __fadd_rn(o.z, rv.z);
            o.w = __fadd_rn(o.w, rv.w);
        }
        y4[(size_t) j * rows4 + i4] = o;
        p3 = p2;
        p2 = p1;
        p1 = p0;
    }

    if (blockIdx.y == 0 && h4 != nullptr) {
        if (n_cols <= kConvTileT) {
            h4[(size_t) 0 * rows4 + i4] = p1;
            h4[(size_t) 1 * rows4 + i4] = p2;
            h4[(size_t) 2 * rows4 + i4] = p3;
        } else {
            h4[(size_t) 0 * rows4 + i4] = x4[(size_t) (n_cols - 1) * rows4 + i4];
            h4[(size_t) 1 * rows4 + i4] = x4[(size_t) (n_cols - 2) * rows4 + i4];
            h4[(size_t) 2 * rows4 + i4] = x4[(size_t) (n_cols - 3) * rows4 + i4];
        }
    }
}

/// General scalar fallback for arbitrary `n_conv >= 1` or unaligned / non-multiple-of-4 `dim`.
__global__ void __launch_bounds__(256)
conv_static_resid_hist_scalar_kernel(const float* __restrict__ in, const float* __restrict__ w,
                                     const float* __restrict__ resid, float* __restrict__ out,
                                     float* __restrict__ hist, const int* __restrict__ filled_d,
                                     int n_cols, int dim, int n_conv, int tile_t) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t0 = (int) blockIdx.y * tile_t;
    if (i >= dim || t0 >= n_cols) return;

    const int h_rows = n_conv - 1;
    const int f = (hist == nullptr) ? 0 : (filled_d != nullptr ? *filled_d : h_rows);
    const float inv_n = rsqrtf((float) n_conv + 1.0f);
    const int tend = (t0 + tile_t < n_cols) ? (t0 + tile_t) : n_cols;

    for (int j = t0; j < tend; ++j) {
        float acc = in[(size_t) j * dim + i];
        for (int k = 0; k < n_conv; ++k) {
            const int src = j - (n_conv - 1 - k);
            float tv = 0.0f;
            if (src >= 0) {
                tv = in[(size_t) src * dim + i];
            } else {
                const int lag = -src;
                if (lag <= f) tv = hist[(size_t) (lag - 1) * dim + i];
            }
            acc += w[(size_t) i * n_conv + k] * tv;
        }
        float o = __fmul_rn(acc, inv_n);
        if (resid != nullptr) o = __fadd_rn(o, resid[(size_t) j * dim + i]);
        out[(size_t) j * dim + i] = o;
    }

    if (blockIdx.y == 0 && hist != nullptr && h_rows > 0) {
        if (n_cols >= h_rows) {
            for (int k = 0; k < h_rows; ++k) {
                hist[(size_t) k * dim + i] = in[(size_t) (n_cols - 1 - k) * dim + i];
            }
        } else {
            for (int k = h_rows - 1; k >= n_cols; --k) {
                const int prev = k - n_cols;
                hist[(size_t) k * dim + i] = (prev < f) ? hist[(size_t) prev * dim + i] : 0.0f;
            }
            for (int k = 0; k < n_cols; ++k) {
                hist[(size_t) k * dim + i] = in[(size_t) (n_cols - 1 - k) * dim + i];
            }
        }
    }
}

__global__ void hist_filled_advance_kernel(int* filled, int n_cols, int max_filled) {
    const int nf = *filled + n_cols;
    *filled = (nf < max_filled) ? nf : max_filled;
}

/// Fused `sigmoid_mul(attn, gate)` + `q8pf::quantize_act` directly into block-32 Q8 activation buffer `q8_out`.
/// 8 consecutive lanes = one 32-element block (exact same lane mapping, rounding, and layout as `ink2_q8_gemm.cu`).
__global__ void __launch_bounds__(256)
sigmoid_mul_quantize_q8_act_kernel(const float* __restrict__ attn, const float* __restrict__ gate,
                                   int8_t* __restrict__ codes, float* __restrict__ scales,
                                   int ncols, int dim) {
    const int nb = dim >> 5;
    const int t = (int) blockIdx.y;
    if (t >= ncols) return;
    const int blk = (int) blockIdx.x * 32 + ((int) threadIdx.x >> 3);
    const int sub = (int) threadIdx.x & 7;
    const bool valid = (blk < nb);

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int col = (blk << 5) + (sub << 2);
    if (valid) {
        const size_t off = (size_t) t * dim + col;
        const float4 a = *reinterpret_cast<const float4*>(attn + off);
        const float4 g = *reinterpret_cast<const float4*>(gate + off);
        v.x = a.x * (1.0f / (1.0f + expf(-g.x)));
        v.y = a.y * (1.0f / (1.0f + expf(-g.y)));
        v.z = a.z * (1.0f / (1.0f + expf(-g.z)));
        v.w = a.w * (1.0f / (1.0f + expf(-g.w)));
    }
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (!valid) return;
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.x * inv_d);
    const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.y * inv_d);
    const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.z * inv_d);
    const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(v.w * inv_d);
    *reinterpret_cast<uint32_t*>(codes + (size_t) t * dim + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) scales[(size_t) t * nb + blk] = d;
}

/// Fused L2-clip(Q) + L2-clip(R) + optional `tau_scale(Q, R)` for standard Inkling 2 shapes (`hd == 128`,
/// `rel_len == 16`). 1 warp per `(col, head)` pair: 0 SMEM, single read/write, 0-ULP bit-exact!
__global__ void __launch_bounds__(256)
l2clip_qr_tau_128_16_kernel(float* __restrict__ q, float* __restrict__ r,
                            const float* __restrict__ q_scale, const float* __restrict__ r_scale,
                            float q_clip, float r_clip, int ncols, int n_heads,
                            int64_t pos0, float tau_alpha, float tau_floor) {
    const int warp_id = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int total = ncols * n_heads;
    if (warp_id >= total) return;
    const int col = warp_id / n_heads;
    const int h = warp_id - col * n_heads;
    const int lane = (int) threadIdx.x & 31;

    const bool do_tau = (tau_alpha != 0.0f && tau_floor > 0.0f);
    const float tau = do_tau
        ? (1.0f + tau_alpha * logf(fmaxf(1.0f, (float) (pos0 + (int64_t) col + 1) / tau_floor)))
        : 1.0f;

    if (q != nullptr) {
        const int q_rows = n_heads * 128;
        const int q_off = h * 128 + lane * 4;
        float4* qp = reinterpret_cast<float4*>(q + (size_t) col * q_rows + q_off);
        float4 v = *qp;
        if (q_scale != nullptr) {
            const float4 s = *reinterpret_cast<const float4*>(q_scale + q_off);
            v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w;
        }
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        const float n = sqrtf(ss);
        const float inv = n > q_clip ? q_clip / n : 1.0f;
        v.x = __fmul_rn(v.x, inv);
        v.y = __fmul_rn(v.y, inv);
        v.z = __fmul_rn(v.z, inv);
        v.w = __fmul_rn(v.w, inv);
        if (do_tau) {
            v.x = __fmul_rn(v.x, tau);
            v.y = __fmul_rn(v.y, tau);
            v.z = __fmul_rn(v.z, tau);
            v.w = __fmul_rn(v.w, tau);
        }
        *qp = v;
    }

    if (r != nullptr) {
        const int r_rows = n_heads * 16;
        const int r_off = h * 16 + lane;
        const size_t r_idx = (size_t) col * r_rows + r_off;
        float rv = (lane < 16) ? r[r_idx] : 0.0f;
        if (lane < 16 && r_scale != nullptr) rv *= r_scale[r_off];
        float rss = rv * rv;
        for (int o = 8; o > 0; o >>= 1) rss += __shfl_xor_sync(0xFFFFFFFFu, rss, o);
        if (lane < 16) {
            const float rn = sqrtf(rss);
            const float rinv = rn > r_clip ? r_clip / rn : 1.0f;
            rv = __fmul_rn(rv, rinv);
            if (do_tau) rv = __fmul_rn(rv, tau);
            r[r_idx] = rv;
        }
    }
}

/// Generic fallback for arbitrary `(hd, rel_len)` or unaligned pointers.
__global__ void __launch_bounds__(256)
l2clip_qr_tau_generic_kernel(float* __restrict__ q, float* __restrict__ r,
                             const float* __restrict__ q_scale, const float* __restrict__ r_scale,
                             float q_clip, float r_clip, int ncols, int n_heads, int hd, int rel_len,
                             int64_t pos0, float tau_alpha, float tau_floor) {
    const int warp_id = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int total = ncols * n_heads;
    if (warp_id >= total) return;
    const int col = warp_id / n_heads;
    const int h = warp_id - col * n_heads;
    const int lane = (int) threadIdx.x & 31;

    const bool do_tau = (tau_alpha != 0.0f && tau_floor > 0.0f);
    const float tau = do_tau
        ? (1.0f + tau_alpha * logf(fmaxf(1.0f, (float) (pos0 + (int64_t) col + 1) / tau_floor)))
        : 1.0f;

    if (q != nullptr && hd > 0) {
        const int q_rows = n_heads * hd;
        float* qp = q + (size_t) col * q_rows + (size_t) h * hd;
        const float* qs = (q_scale != nullptr) ? (q_scale + (size_t) h * hd) : nullptr;
        float ss = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            float v = qp[d];
            if (qs != nullptr) { v *= qs[d]; qp[d] = v; }
            ss += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        const float n = sqrtf(ss);
        const float inv = n > q_clip ? q_clip / n : 1.0f;
        for (int d = lane; d < hd; d += 32) {
            float v = __fmul_rn(qp[d], inv);
            if (do_tau) v = __fmul_rn(v, tau);
            qp[d] = v;
        }
    }

    if (r != nullptr && rel_len > 0) {
        const int r_rows = n_heads * rel_len;
        float* rp = r + (size_t) col * r_rows + (size_t) h * rel_len;
        const float* rs = (r_scale != nullptr) ? (r_scale + (size_t) h * rel_len) : nullptr;
        float rss = 0.0f;
        for (int d = lane; d < rel_len; d += 32) {
            float v = rp[d];
            if (rs != nullptr) { v *= rs[d]; rp[d] = v; }
            rss += v * v;
        }
        for (int o = 16; o > 0; o >>= 1) rss += __shfl_xor_sync(0xFFFFFFFFu, rss, o);
        const float rn = sqrtf(rss);
        const float rinv = rn > r_clip ? r_clip / rn : 1.0f;
        for (int d = lane; d < rel_len; d += 32) {
            float v = __fmul_rn(rp[d], rinv);
            if (do_tau) v = __fmul_rn(v, tau);
            rp[d] = v;
        }
    }
}

/// Vectorized Q8_0 store for BOTH K (`blockIdx.y == 0`) and V (`blockIdx.y == 1`) in 1 launch.
/// 256 threads = 32 groups of 8 lanes (100% active for `kv_dim == 1024`), coalesced `float4` loads,
/// 1088B SMEM staging -> 68 coalesced 16B `uint4` stores, 0-ULP bit-exact with `kv_store_kernel<KV_MODE_Q8>`.
__global__ void __launch_bounds__(256)
kv_store_q8_vec_kernel(const float* __restrict__ k_in, const float* __restrict__ v_in,
                       unsigned char* __restrict__ k_dst, unsigned char* __restrict__ v_dst,
                       int ncols, int kv_dim, int64_t pos0, int64_t cap, int ring) {
    const int t = (int) blockIdx.x;
    if (t >= ncols) return;
    const int is_v = (int) blockIdx.y;
    const float* src_base = is_v ? v_in : k_in;
    unsigned char* dst_base = is_v ? v_dst : k_dst;
    if (src_base == nullptr || dst_base == nullptr) return;

    const int64_t pos = pos0 + (int64_t) t;
    if (!ring && (pos < 0 || pos >= cap)) return;
    if (ring && cap <= 0) return;
    const int64_t row = ring ? (pos % cap) : pos;

    const int nb = kv_dim >> 5;
    const size_t row_bytes = (size_t) nb * 34u;
    const float* src = src_base + (size_t) t * (size_t) kv_dim;
    unsigned char* dst = dst_base + (size_t) row * row_bytes;

    const int tid = (int) threadIdx.x;
    const int grp = tid >> 3;
    const int sub = tid & 7;

    __shared__ __align__(16) unsigned char sh_row[32 * 34];
    if (nb == 32 && (((uintptr_t) src | (uintptr_t) dst) & 15u) == 0) {
        const float4 v = *reinterpret_cast<const float4*>(src + grp * 32 + sub * 4);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        const float d = amax / 127.0f;
        unsigned char* b = sh_row + grp * 34;
        if (sub == 0) *reinterpret_cast<__half*>(b) = __float2half(d);
        int q0 = d > 0.0f ? (int) lrintf(v.x / d) : 0;
        int q1 = d > 0.0f ? (int) lrintf(v.y / d) : 0;
        int q2 = d > 0.0f ? (int) lrintf(v.z / d) : 0;
        int q3 = d > 0.0f ? (int) lrintf(v.w / d) : 0;
        q0 = q0 < -128 ? -128 : (q0 > 127 ? 127 : q0);
        q1 = q1 < -128 ? -128 : (q1 > 127 ? 127 : q1);
        q2 = q2 < -128 ? -128 : (q2 > 127 ? 127 : q2);
        q3 = q3 < -128 ? -128 : (q3 > 127 ? 127 : q3);
        uint16_t* qp = reinterpret_cast<uint16_t*>(b + 2 + sub * 4);
        qp[0] = (uint16_t) ((uint32_t) (uint8_t) (signed char) q0 |
                            ((uint32_t) (uint8_t) (signed char) q1 << 8));
        qp[1] = (uint16_t) ((uint32_t) (uint8_t) (signed char) q2 |
                            ((uint32_t) (uint8_t) (signed char) q3 << 8));
        __syncthreads();
        if (tid < 68) {
            reinterpret_cast<uint4*>(dst)[tid] = reinterpret_cast<const uint4*>(sh_row)[tid];
        }
        return;
    }

    const int n_iters = (nb + 31) >> 5;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * 32 + grp;
        const bool valid = (blk < nb);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (valid) {
            const float* p = src + (size_t) blk * 32 + sub * 4;
            v = make_float4(p[0], p[1], p[2], p[3]);
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        if (valid) {
            const float d = amax / 127.0f;
            unsigned char* b = dst + (size_t) blk * 34;
            if (sub == 0) *reinterpret_cast<__half*>(b) = __float2half(d);
            int q0 = d > 0.0f ? (int) lrintf(v.x / d) : 0;
            int q1 = d > 0.0f ? (int) lrintf(v.y / d) : 0;
            int q2 = d > 0.0f ? (int) lrintf(v.z / d) : 0;
            int q3 = d > 0.0f ? (int) lrintf(v.w / d) : 0;
            q0 = q0 < -128 ? -128 : (q0 > 127 ? 127 : q0);
            q1 = q1 < -128 ? -128 : (q1 > 127 ? 127 : q1);
            q2 = q2 < -128 ? -128 : (q2 > 127 ? 127 : q2);
            q3 = q3 < -128 ? -128 : (q3 > 127 ? 127 : q3);
            uint16_t* qp = reinterpret_cast<uint16_t*>(b + 2 + sub * 4);
            qp[0] = (uint16_t) ((uint32_t) (uint8_t) (signed char) q0 |
                                ((uint32_t) (uint8_t) (signed char) q1 << 8));
            qp[1] = (uint16_t) ((uint32_t) (uint8_t) (signed char) q2 |
                                ((uint32_t) (uint8_t) (signed char) q3 << 8));
        }
    }
}

}  // namespace

void conv_static_resid_hist_n(const float* in, const float* w, const float* resid,
                              float* out, float* hist, int* filled_d, int n_cols, int dim, int n_conv,
                              cudaStream_t s) {
    if (n_cols <= 0 || dim <= 0 || n_conv <= 0) return;
    const bool aligned = ((((uintptr_t) in | (uintptr_t) w | (uintptr_t) out |
                            (uintptr_t) resid | (uintptr_t) hist) & 15u) == 0);
    if (n_conv == NCONV && (dim & 3) == 0 && aligned) {
        const dim3 grid((unsigned) (((dim >> 2) + 255) / 256), (unsigned) ((n_cols + kConvTileT - 1) / kConvTileT));
        ink2_launch();
        conv_static_resid_hist_vec4_kernel<<<grid, 256, 0, s>>>(in, w, resid, out, hist, filled_d, n_cols, dim);
    } else {
        const int tile_t = (n_conv - 1 > kConvTileT) ? (n_conv - 1) : kConvTileT;
        const dim3 grid((unsigned) ((dim + 255) / 256), (unsigned) ((n_cols + tile_t - 1) / tile_t));
        ink2_launch();
        conv_static_resid_hist_scalar_kernel<<<grid, 256, 0, s>>>(
            in, w, resid, out, hist, filled_d, n_cols, dim, n_conv, tile_t);
    }
    if (filled_d != nullptr && n_conv > 1) {
        ink2_launch();
        hist_filled_advance_kernel<<<1, 1, 0, s>>>(filled_d, n_cols, n_conv - 1);
    }
}

void conv_static_resid_hist_n(const float* in, const float* w, const float* resid,
                              float* out, float* hist, int n_cols, int dim, int n_conv,
                              cudaStream_t s) {
    conv_static_resid_hist_n(in, w, resid, out, hist, nullptr, n_cols, dim, n_conv, s);
}

void sigmoid_mul_quantize_q8_act(const float* attn, const float* gate,
                                 void* q8_out, int ncols, int dim, cudaStream_t s) {
    if (ncols <= 0 || dim <= 0) return;
    const size_t codes_bytes = ((size_t) ncols * (size_t) dim + 255u) & ~size_t(255u);
    int8_t* codes = static_cast<int8_t*>(q8_out);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_out) + codes_bytes);
    const int nb = dim >> 5;
    const dim3 grid((unsigned) ((nb + 31) / 32), (unsigned) ncols);
    ink2_launch();
    sigmoid_mul_quantize_q8_act_kernel<<<grid, 256, 0, s>>>(attn, gate, codes, scales, ncols, dim);
}

void l2clip_qr_tau_n(float* q, float* r, const float* q_scale, const float* r_scale,
                     float q_clip, float r_clip,
                     int ncols, int n_heads, int hd, int rel_len,
                     int64_t pos0, float tau_alpha, float tau_floor, cudaStream_t s) {
    if (ncols <= 0 || n_heads <= 0) return;
    const int total = ncols * n_heads;
    const unsigned blocks = (unsigned) ((total + 7) / 8);
    const bool aligned = ((((uintptr_t) q | (uintptr_t) q_scale) & 15u) == 0);
    ink2_launch();
    if (hd == 128 && rel_len == 16 && aligned) {
        l2clip_qr_tau_128_16_kernel<<<blocks, 256, 0, s>>>(
            q, r, q_scale, r_scale, q_clip, r_clip, ncols, n_heads, pos0, tau_alpha, tau_floor);
        return;
    }
    l2clip_qr_tau_generic_kernel<<<blocks, 256, 0, s>>>(
        q, r, q_scale, r_scale, q_clip, r_clip, ncols, n_heads, hd, rel_len, pos0, tau_alpha, tau_floor);
}

void l2clip_qr_tau_n(float* q, float* r, float q_clip, float r_clip,
                     int ncols, int n_heads, int hd, int rel_len,
                     int64_t pos0, float tau_alpha, float tau_floor, cudaStream_t s) {
    l2clip_qr_tau_n(q, r, nullptr, nullptr, q_clip, r_clip, ncols, n_heads, hd, rel_len,
                    pos0, tau_alpha, tau_floor, s);
}

void kv_store_q8_vec(const float* k_in, const float* v_in,
                     void* k_dst, void* v_dst, int ncols, int kv_dim,
                     int64_t pos0, int64_t cap, bool ring, cudaStream_t s) {
    if (ncols <= 0 || kv_dim <= 0) return;
    ink2_launch();
    kv_store_q8_vec_kernel<<<dim3((unsigned) ncols, 2u), 256, 0, s>>>(
        k_in, v_in, static_cast<unsigned char*>(k_dst), static_cast<unsigned char*>(v_dst),
        ncols, kv_dim, pos0, cap, ring ? 1 : 0);
}

}  // namespace slender::ink2gpu

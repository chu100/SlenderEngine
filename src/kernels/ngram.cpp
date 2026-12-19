// src/kernels/ngram.cpp - P2.S4: the PLE n-gram hash and the IQ4_NL table read.
//
// See include/slender/kernels/ngram.hpp for the semantics, the rival readings, and the note on MADV_RANDOM.
#include "slender/kernels/ngram.hpp"
#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/dequant.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/ngram/ple_reader.hpp"
#include "slender/platform/memory.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>
#include <stdexcept>

#if defined(_WIN32)
// `PrefetchVirtualMemory` (memoryapi.h, Windows 8+) is the whole point of the change in `gather` below.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

namespace slender::kernels {

namespace {
/// The A/B arm.  Host-token-path only, so it needs no atomics; see the note on `ple_prefetch_enable`.
bool g_ple_prefetch = true;
}  // namespace

void ple_prefetch_enable(bool on) { g_ple_prefetch = on; }
bool ple_prefetch_enabled() { return g_ple_prefetch; }

PleConsts ple_artifact_consts() {
    // docs/gguf-dump-shard1.txt, verbatim.  Written once here rather than derived, because `head_offsets` is
    // ALSO in the metadata as its own array - and deriving one from the other would hide a mismatch between
    // them instead of surfacing it.  The parity test checks the two agree.
    PleConsts c{};
    c.mult[0] = 23703573157769ull;
    c.mult[1] = 20109073645365ull;
    c.mult[2] = 8052911324071ull;
    const uint64_t vocab[PLE_N_HEADS] = {
        20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
        20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171};
    const uint64_t offset[PLE_N_HEADS] = {
        0,        20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
        160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275};
    for (int i = 0; i < PLE_N_HEADS; ++i) {
        c.vocab[i] = vocab[i];
        c.offset[i] = offset[i];
    }
    c.eos_token_id = PLE_EOS_TOKEN_ID;
    c.head_dim = PLE_HEAD_DIM;
    c.n_embd = NG_N_EMBD;
    return c;
}

namespace {
bool is_int_meta(const MetaValue& v) {
    return v.is_num() && v.type != MetaType::F32 && v.type != MetaType::F64 && v.type != MetaType::BOOL;
}

bool read_u64_array(const GgufFile& meta, const char* key, uint64_t* dst, size_t want, std::string& err) {
    const MetaValue* v = meta.get(key);
    if (v == nullptr) {
        err = std::string("missing ") + key;
        return false;
    }
    if (v->type != MetaType::ARRAY || v->count != want || v->items.size() != want) {
        err = std::string(key) + " must be an array of " + std::to_string(want) + " integers";
        return false;
    }
    for (size_t i = 0; i < want; ++i) {
        if (!is_int_meta(v->items[i])) {
            err = std::string(key) + "[" + std::to_string(i) + "] is not an integer";
            return false;
        }
        dst[i] = v->items[i].u;
    }
    return true;
}
}  // namespace

bool ple_consts_from_gguf(const GgufFile& meta, PleConsts& out, std::string& err,
                          const TensorInfo* table_tensor) {
    out = ple_artifact_consts();
    const MetaValue* vm = meta.get("qwen4exp.ple.layer_multipliers");
    const MetaValue* vv = meta.get("qwen4exp.ple.head_vocab_sizes");
    const MetaValue* vo = meta.get("qwen4exp.ple.head_offsets");
    const bool any_hash = vm != nullptr || vv != nullptr || vo != nullptr;
    if (any_hash) {
        if (const MetaValue* ng = meta.get("qwen4exp.ple.ngram_size")) {
            if (!is_int_meta(*ng) || ng->u != (uint64_t) NGRAM_SIZE) {
                err = "qwen4exp.ple.ngram_size must be " + std::to_string(NGRAM_SIZE);
                return false;
            }
        }
        if (const MetaValue* hpn = meta.get("qwen4exp.ple.heads_per_ngram")) {
            if (!is_int_meta(*hpn) || hpn->u != (uint64_t) HEADS_PER_NGRAM) {
                err = "qwen4exp.ple.heads_per_ngram must be " + std::to_string(HEADS_PER_NGRAM);
                return false;
            }
        }
        if (const MetaValue* ck = meta.get("qwen4exp.ple.conv_kernel")) {
            if (!is_int_meta(*ck) || ck->u != (uint64_t) PLE_CONV_KERNEL) {
                err = "qwen4exp.ple.conv_kernel must be " + std::to_string(PLE_CONV_KERNEL);
                return false;
            }
        }
        if (!read_u64_array(meta, "qwen4exp.ple.layer_multipliers", out.mult, NGRAM_SIZE, err) ||
            !read_u64_array(meta, "qwen4exp.ple.head_vocab_sizes", out.vocab, PLE_N_HEADS, err) ||
            !read_u64_array(meta, "qwen4exp.ple.head_offsets", out.offset, PLE_N_HEADS, err)) {
            return false;
        }
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (out.vocab[h] == 0) {
                err = "qwen4exp.ple.head_vocab_sizes[" + std::to_string(h) + "] must be positive";
                return false;
            }
        }
    }

    if (const MetaValue* ve = meta.get("qwen4exp.ple.eos_token_id"); ve != nullptr && is_int_meta(*ve)) {
        out.eos_token_id = (int32_t) ve->u;
    } else if (const MetaValue* te = meta.get("tokenizer.ggml.eos_token_id"); te != nullptr && is_int_meta(*te)) {
        out.eos_token_id = (int32_t) te->u;
    } else {
        out.eos_token_id = PLE_EOS_TOKEN_ID;
    }

    int meta_n_embd = 0;
    if (const MetaValue* vn = meta.get("qwen4exp.embedding_length")) {
        if (!is_int_meta(*vn) || (int64_t) vn->u <= 0) {
            err = "qwen4exp.embedding_length must be a positive integer";
            return false;
        }
        meta_n_embd = (int) vn->u;
    }
    int meta_hd = 0;
    const MetaValue* vhd = meta.get("qwen4exp.embedding_length_per_layer_input");
    if (vhd == nullptr) vhd = meta.get("qwen4exp.embedding_length_per_layer");
    if (vhd != nullptr) {
        if (!is_int_meta(*vhd) || (int64_t) vhd->u <= 0) {
            err = "qwen4exp.embedding_length_per_layer_input must be a positive integer";
            return false;
        }
        meta_hd = (int) vhd->u;
    }
    int tensor_hd = 0;
    if (table_tensor != nullptr && table_tensor->shape.size() == 2 && table_tensor->shape[0] > 0) {
        const MetaValue* fmt_key = meta.get("slender.ple.format");
        const bool nvfp4x16 = std::strcmp(table_tensor->type_name(), "I8") == 0 &&
                              fmt_key != nullptr && fmt_key->s == "nvfp4x16";
        if (nvfp4x16) {
            if ((table_tensor->shape[0] * 16ull) % 9ull == 0)
                tensor_hd = (int) ((table_tensor->shape[0] * 16ull) / 9ull);
        } else {
            tensor_hd = (int) table_tensor->shape[0];
        }
    }

    int hd = PLE_HEAD_DIM;
    if (meta_hd > 0) hd = meta_hd;
    else if (tensor_hd > 0) hd = tensor_hd;
    else if (meta_n_embd > 0 && meta_n_embd % PLE_N_HEADS == 0) hd = meta_n_embd / PLE_N_HEADS;

    if (meta_hd > 0 && tensor_hd > 0 && meta_hd != tensor_hd) {
        err = "qwen4exp.embedding_length_per_layer_input (" + std::to_string(meta_hd) +
              ") disagrees with per_layer_token_embd.weight shape[0] (" + std::to_string(tensor_hd) + ")";
        return false;
    }
    if (meta_n_embd > 0 && meta_n_embd != hd * PLE_N_HEADS) {
        err = "qwen4exp.embedding_length (" + std::to_string(meta_n_embd) +
              ") disagrees with 16 * ple_head_dim (" + std::to_string(hd * PLE_N_HEADS) + ")";
        return false;
    }
    if (hd <= 0 || hd > PLE_HEAD_DIM || (hd % 32) != 0) {
        err = "unsupported PLE head_dim " + std::to_string(hd) + " (expected multiple of 32 in 32.." +
              std::to_string(PLE_HEAD_DIM) + ")";
        return false;
    }
    out.head_dim = hd;
    out.n_embd = hd * PLE_N_HEADS;
    return true;
}

bool ple_consts_from_gguf(const GgufModel& gm, PleConsts& out, std::string& err) {
    return ple_consts_from_gguf(gm.meta(), out, err, gm.find("per_layer_token_embd.weight"));
}

uint64_t ngram_mixed(const int64_t* ctx, const uint64_t* mult, int n) {
    // The first term is an ASSIGNMENT and the rest are XORed into it, which is how the source writes it
    // (`uint64_t mixed = ctx[0]*m[0]; for j=1.. mixed ^= ctx[j]*m[j];`).  Every product wraps mod 2^64,
    // which is what the `(uint64_t)` casts in the source make explicit.
    uint64_t mixed = (uint64_t) ctx[0] * mult[0];
    for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mult[j];
    return mixed;
}

void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out) {
    const int n_prev = NGRAM_SIZE - 1;
    const int32_t eos = c.eos_token_id;
    for (int i = 0; i < n_tokens; ++i) {
        int64_t ctx[NGRAM_SIZE];
        ctx[0] = tokens[i];
        bool cut = false;
        for (int s = 1; s < NGRAM_SIZE; ++s) {
            // `prev` is OLDEST FIRST, so predecessor `s` positions back is entry (n_prev - s): s=1 reads the
            // NEWEST.  Reading index (s-1) instead walks the window backwards, which still produces indices
            // in range and so cannot be caught by a range check - only by an oracle.
            const int32_t t = cut ? TOKEN_NULL : prev[i * n_prev + (n_prev - s)];
            // The cut is evaluated BEFORE the value is stored, so the position whose predecessor was EOS is
            // itself EOS.  Storing first and then cutting would leave position s holding the real token while
            // position s+1 became EOS - one token of history too much.
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= NGRAM_SIZE; ++n) {
            const uint64_t mixed = ngram_mixed(ctx, c.mult, n);
            const int base = (n - 2) * HEADS_PER_NGRAM;
            for (int g = 0; g < HEADS_PER_NGRAM; ++g) {
                const int h = base + g;
                out[i * PLE_N_HEADS + h] = (uint32_t) (mixed % c.vocab[h] + c.offset[h]);
            }
        }
    }
}

namespace {
const int8_t kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
}

int iq4nl_code(int code) { return kIq4Nl[code & 15]; }

void iq4nl_dequant_row(const uint8_t* row, float* out, int head_dim) {
    for (int b = 0; b < head_dim / 32; ++b) {
        const uint8_t* blk = row + (size_t) b * 18;
        uint16_t dbits;
        std::memcpy(&dbits, blk, 2);
        const float d = f32_from_f16(dbits);
        const uint8_t* qs = blk + 2;
        // SPLIT HALVES: qs[j] holds elements j and j+16, not 2j and 2j+1.
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (float) kIq4Nl[qs[j] & 0x0F];
            out[b * 32 + j + 16] = d * (float) kIq4Nl[qs[j] >> 4];
        }
    }
}

namespace {
struct Fp8Table {
    float v[256];
    Fp8Table() {
        for (int x = 0; x < 256; ++x) {
            const int s = x >> 7, e = (x >> 3) & 15, m = x & 7;
            float f;
            if (e == 15 && m == 7) f = 0.0f;                     // NaN in e4m3fn; never in a real table, read as 0
            else if (e == 0) f = std::ldexp((float) m / 8.0f, -6);
            else f = std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = s ? -f : f;
        }
    }
};
const Fp8Table kFp8;
}  // namespace

void fp8_e4m3_dequant_row(const uint8_t* row, float scale, float* out, int head_dim) {
    for (int j = 0; j < head_dim; ++j) out[j] = kFp8.v[row[j]] * scale;
}

void bf16_dequant_row(const uint8_t* row, float* out, int head_dim) {
    // bfloat16 IS the top 16 bits of a float32, so widening is exact for every value, normal or not - no rounding,
    // no clamp, no scale. Bytes are assembled little-endian explicitly rather than reinterpreted, so this is the
    // same on a big-endian host.
    for (int j = 0; j < head_dim; ++j) {
        const uint32_t bits = (uint32_t) row[2 * j] | ((uint32_t) row[2 * j + 1] << 8);
        const uint32_t wide = bits << 16;
        float v;
        std::memcpy(&v, &wide, sizeof v);
        out[j] = v;
    }
}

// NVIDIA's FP4-Local table: a row of `head_dim` values is `head_dim/2` bytes of E2M1 codes (element 2i in the low
// nibble, 2i+1 in the high one) followed by `head_dim/16` E4M3 block scales (one per 16 values, sign bit always 0);
// one F32 scales the whole table. value = e2m1(code) * e4m3(block scale) * table scale.
void nvfp4_row_dequant(const uint8_t* row, float scale, float* out, int head_dim) {
    static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int scale_off = head_dim / 2;
    for (int j = 0; j < head_dim; ++j) {
        const uint8_t byte = row[j >> 1];
        const uint8_t code = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 15);
        const float v = kE2M1[code & 7];
        const float s = kFp8.v[row[scale_off + (j >> 4)]];
        out[j] = ((code & 8) ? -v : v) * s * scale;
    }
}

constexpr PleFormat kPleFormatQ4_1 = static_cast<PleFormat>(8);
constexpr PleFormat kPleFormatQ2_0 = static_cast<PleFormat>(9);
constexpr PleFormat kPleFormatF16 = static_cast<PleFormat>(10);
constexpr PleFormat kPleFormatF32 = static_cast<PleFormat>(11);
constexpr PleFormat kPleFormatMXFP4 = static_cast<PleFormat>(12);

uint32_t row_bytes_for(PleFormat fmt, int head_dim) {
    if (head_dim <= 0) return 0;
    switch (static_cast<int>(fmt)) {
    case static_cast<int>(PleFormat::IQ4_NL):
    case static_cast<int>(PleFormat::Q4_0):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 18) : 0u;
    case static_cast<int>(kPleFormatQ4_1):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 20) : 0u;
    case static_cast<int>(PleFormat::Q5_0):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 22) : 0u;
    case static_cast<int>(PleFormat::Q5_1):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 24) : 0u;
    case static_cast<int>(PleFormat::Q8_0):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 34) : 0u;
    case static_cast<int>(kPleFormatQ2_0):
        return (head_dim % 64) == 0 ? (uint32_t) ((head_dim / 64) * 18) : 0u;
    case static_cast<int>(kPleFormatMXFP4):
        return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 17) : 0u;
    case static_cast<int>(PleFormat::F8_E4M3):
        return (uint32_t) head_dim;
    case static_cast<int>(PleFormat::BF16):
    case static_cast<int>(kPleFormatF16):
        return (uint32_t) (head_dim * 2);
    case static_cast<int>(kPleFormatF32):
        return (uint32_t) (head_dim * 4);
    case static_cast<int>(PleFormat::NVFP4):
        return (head_dim % 16) == 0 ? (uint32_t) (head_dim / 2 + head_dim / 16) : 0u;
    default:
        return 0u;
    }
}

// ---------------------------------------------------------------------------------------------------
// THE FORMAT TABLE (see PleFormatInfo). One entry per table type; the block formats decode `head_dim/32` blocks of 32.
namespace {
void dequantize_q4_1_block(const uint8_t* block, float* out) {
    const float d = slender::fp16_to_fp32(slender::read_u16(block));
    const float m = slender::fp16_to_fp32(slender::read_u16(block + 2));
    const uint8_t* qs = block + 4;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) (qs[j] & 0x0F) * d + m;
        out[j + 16] = (float) (qs[j] >> 4) * d + m;
    }
}
// Matches ggml_e8m0_to_fp32_half (ggml-impl.h): 0.5 * 2^(x - 127), paired with doubled E2M1 table kvalues_mxfp4.
float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;
    } else {
        bits = (uint32_t) (x - 1) << 23;
    }
    float result;
    std::memcpy(&result, &bits, sizeof result);
    return result;
}
// MXFP4 (type 39): 32 elements / 17 bytes per block ({ uint8_t e; uint8_t qs[16]; }).
// Matches dequantize_row_mxfp4 (ggml-quants.c): split-half nibble order, low nibble -> j, high nibble -> j + 16.
void dequantize_mxfp4_block(const uint8_t* block, float* out) {
    static const int8_t kMxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const float d = e8m0_to_fp32_half(block[0]);
    const uint8_t* qs = block + 1;
    for (int j = 0; j < 16; ++j) {
        out[j] = (float) kMxfp4[qs[j] & 0x0F] * d;
        out[j + 16] = (float) kMxfp4[qs[j] >> 4] * d;
    }
}
void f16_dequant_row(const uint8_t* row, float* out, int head_dim) {
    for (int j = 0; j < head_dim; ++j) {
        const uint16_t bits = (uint16_t) ((uint16_t) row[2 * j] | ((uint16_t) row[2 * j + 1] << 8));
        out[j] = f32_from_f16(bits);
    }
}
void f32_dequant_row(const uint8_t* row, float* out, int head_dim) {
    std::memcpy(out, row, (size_t) head_dim * sizeof(float));
}
void dequant_q2_0_n(const uint8_t* row, float /*scale*/, int head_dim, float* out) {
    for (int b = 0; b < head_dim / 64; ++b) slender::dequantize_q2_0(row + (size_t) b * 18, out + b * 64);
}
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks_n(const uint8_t* row, float /*scale*/, int head_dim, float* out) {
    for (int b = 0; b < head_dim / 32; ++b) Block(row + (size_t) b * BlockBytes, out + b * 32);
}
template <void (*Block)(const uint8_t*, float*), int BlockBytes>
void dequant_blocks(const uint8_t* row, float scale, float* out160) {
    dequant_blocks_n<Block, BlockBytes>(row, scale, PLE_HEAD_DIM, out160);
}
void dequant_iq4_nl_n(const uint8_t* row, float, int head_dim, float* out) { iq4nl_dequant_row(row, out, head_dim); }
void dequant_fp8_n(const uint8_t* row, float scale, int head_dim, float* out) { fp8_e4m3_dequant_row(row, scale, out, head_dim); }
void dequant_bf16_n(const uint8_t* row, float, int head_dim, float* out) { bf16_dequant_row(row, out, head_dim); }
void dequant_f16_n(const uint8_t* row, float, int head_dim, float* out) { f16_dequant_row(row, out, head_dim); }
void dequant_f32_n(const uint8_t* row, float, int head_dim, float* out) { f32_dequant_row(row, out, head_dim); }
void dequant_nvfp4_n(const uint8_t* row, float scale, int head_dim, float* out) { nvfp4_row_dequant(row, scale, out, head_dim); }
void dequant_iq4_nl(const uint8_t* row, float, float* out160) { iq4nl_dequant_row(row, out160, PLE_HEAD_DIM); }
void dequant_fp8(const uint8_t* row, float scale, float* out160) { fp8_e4m3_dequant_row(row, scale, out160, PLE_HEAD_DIM); }
void dequant_bf16(const uint8_t* row, float, float* out160) { bf16_dequant_row(row, out160, PLE_HEAD_DIM); }
void dequant_f16(const uint8_t* row, float, float* out160) { f16_dequant_row(row, out160, PLE_HEAD_DIM); }
void dequant_f32(const uint8_t* row, float, float* out160) { f32_dequant_row(row, out160, PLE_HEAD_DIM); }
void dequant_nvfp4(const uint8_t* row, float scale, float* out160) { nvfp4_row_dequant(row, scale, out160, PLE_HEAD_DIM); }

const PleFormatInfo kPleFormats[] = {
    {PleFormat::IQ4_NL, "IQ4_NL", "IQ4_NL", PLE_ROW_BYTES, false, dequant_iq4_nl, dequant_iq4_nl_n},
    {PleFormat::Q5_0, "Q5_0", "Q5_0", (PLE_HEAD_DIM / 32) * 22, false, dequant_blocks<slender::dequantize_q5_0, 22>, dequant_blocks_n<slender::dequantize_q5_0, 22>},
    {PleFormat::F8_E4M3, "F8_E4M3", "I8", PLE_ROW_BYTES_FP8, true, dequant_fp8, dequant_fp8_n},
    // Ordinary GGUFs ship the table in other types: Unsloth's UD-Q6_K_XL, Swift-1.5 Q4_K_L, and Qwen4-35B-A3B as Q8_0, a Q5_K_M finetune as Q5_1
    {PleFormat::Q5_1, "Q5_1", "Q5_1", PLE_ROW_BYTES_Q5_1, false, dequant_blocks<slender::dequantize_q5_1, 24>, dequant_blocks_n<slender::dequantize_q5_1, 24>},
    {PleFormat::Q8_0, "Q8_0", "Q8_0", PLE_ROW_BYTES_Q8_0, false, dequant_blocks<slender::dequantize_q8_0, 34>, dequant_blocks_n<slender::dequantize_q8_0, 34>},
    // Q4_0 (plain llama-quantize Q4_0 files, #599): 90-byte rows @160 / 72-byte @128 (18-byte blocks), a linear 4-bit grid
    {PleFormat::Q4_0, "Q4_0", "Q4_0", PLE_ROW_BYTES, false, dequant_blocks<slender::dequantize_q4_0, 18>, dequant_blocks_n<slender::dequantize_q4_0, 18>},
    // BF16 (#586): the checkpoint's own table at full precision, 320-byte rows @160 / 256-byte @128; self-describing
    {PleFormat::BF16, "BF16", "BF16", PLE_ROW_BYTES_BF16, false, dequant_bf16, dequant_bf16_n},
    // NVFP4 x16 (NVIDIA's Qwen3.8-Flash-Next-FP4-Local, tools/nvfp4_local_pack.py ple): 90-byte rows @160 / 72-byte @128
    {PleFormat::NVFP4, "NVFP4", "I8", PLE_ROW_BYTES_NVFP4, true, dequant_nvfp4, dequant_nvfp4_n},
    // Q4_1 (type 3): 100-byte rows @160 / 80-byte @128 (20-byte blocks: fp16 d, fp16 m, 16 nibble bytes)
    {kPleFormatQ4_1, "Q4_1", "Q4_1", (PLE_HEAD_DIM / 32) * 20, false, dequant_blocks<dequantize_q4_1_block, 20>, dequant_blocks_n<dequantize_q4_1_block, 20>},
};
constexpr int kPleFormatCount = (int) (sizeof kPleFormats / sizeof kPleFormats[0]);
// Extra formats kept outside kPleFormats[] (matching Q2_0) so ple_formats()/ple_format_count() retain their
// existing table invariants (enum-order indices 0..8 and row_bytes <= PLE_ROW_BYTES_MAX in ple_reader_test).
// Q2_0 (type 42): 64-element blocks (18 B/block), valid for 64-aligned head_dim (e.g. Qwen4-35B-A3B head_dim=128 -> 36 B/row).
const PleFormatInfo kPleFormatQ2_0Info = {
    kPleFormatQ2_0, "Q2_0", "Q2_0", 0u, false, nullptr, dequant_q2_0_n};
// F16 (type 1): 2 B/elem (320 B/row @160, 256 B/row @128).
const PleFormatInfo kPleFormatF16Info = {
    kPleFormatF16, "F16", "F16", (uint32_t) (PLE_HEAD_DIM * 2), false, dequant_f16, dequant_f16_n};
// F32 (type 0): 4 B/elem (640 B/row @160, 512 B/row @128).
const PleFormatInfo kPleFormatF32Info = {
    kPleFormatF32, "F32", "F32", (uint32_t) (PLE_HEAD_DIM * 4), false, dequant_f32, dequant_f32_n};
// MXFP4 (type 39): 32 elements / 17 B per block (85 B/row @160, 68 B/row @128).
const PleFormatInfo kPleFormatMXFP4Info = {
    kPleFormatMXFP4, "MXFP4", "MXFP4", (uint32_t) ((PLE_HEAD_DIM / 32) * 17), false,
    dequant_blocks<dequantize_mxfp4_block, 17>, dequant_blocks_n<dequantize_mxfp4_block, 17>};
constexpr uint32_t kPleRowBytesBufMax = (uint32_t) (PLE_HEAD_DIM * 4);   // 640 B: widest supported row (F32 @ PLE_HEAD_DIM)
}  // namespace

const PleFormatInfo* ple_formats() { return kPleFormats; }
int ple_format_count() { return kPleFormatCount; }
const PleFormatInfo& ple_format_info(PleFormat f) {
    if (f == kPleFormatQ2_0) return kPleFormatQ2_0Info;
    if (f == kPleFormatF16) return kPleFormatF16Info;
    if (f == kPleFormatF32) return kPleFormatF32Info;
    if (f == kPleFormatMXFP4) return kPleFormatMXFP4Info;
    return kPleFormats[(int) f];
}
const PleFormatInfo* ple_format_for_type(const char* gguf_type_name) {
    for (const PleFormatInfo& f : kPleFormats)
        if (std::strcmp(f.gguf_type, gguf_type_name) == 0) return &f;
    if (std::strcmp(gguf_type_name, "Q2_0") == 0) return &kPleFormatQ2_0Info;
    if (std::strcmp(gguf_type_name, "F16") == 0) return &kPleFormatF16Info;
    if (std::strcmp(gguf_type_name, "F32") == 0) return &kPleFormatF32Info;
    if (std::strcmp(gguf_type_name, "MXFP4") == 0) return &kPleFormatMXFP4Info;
    return nullptr;
}
std::string ple_format_list() {
    std::string out;
    for (int i = 0; i < kPleFormatCount; ++i) {
        const PleFormatInfo& f = kPleFormats[i];
        if (i > 0) out += ", ";
        out += std::strcmp(f.gguf_type, "I8") == 0 ? (f.id == PleFormat::NVFP4 ? "NVFP4 (I8)" : "FP8 (I8)") : f.name;
    }
    out += ", Q2_0, F16, F32 or MXFP4";
    return out;
}

static_assert(PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES && PLE_ROW_BYTES_MAX >= PLE_ROW_BYTES_FP8, "row buffers too small");
static_assert(kPleRowBytesBufMax >= (uint32_t) PLE_ROW_BYTES_MAX, "internal row buffers too small");

namespace {

#if !defined(_WIN32)
constexpr uint64_t kPleShmHeaderBytes = 4096;
constexpr char kPleShmMagic[16] = "SLENDER-PLE-V1\0\0";
constexpr uint32_t kPleShmVersion = 1;
constexpr uint32_t kPleShmStateEmpty = 0;
constexpr uint32_t kPleShmStateReady = 1;

struct PleShmHeader {
    char magic[16];
    uint32_t version;
    uint32_t header_bytes;
    uint32_t state;
    uint32_t format_id;
    uint32_t head_dim;
    uint32_t row_bytes;
    uint64_t n_rows;
    uint64_t table_bytes;
    uint64_t fingerprint;
    uint32_t scale_bits;
    uint32_t reserved0;
    uint64_t reserved[4];
};
static_assert(sizeof(PleShmHeader) <= kPleShmHeaderBytes, "PleShmHeader must fit in one 4 KiB page");

uint64_t fnv1a_mix(uint64_t h, const void* ptr, size_t len) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t) p[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint64_t ple_table_fingerprint(const uint8_t* data, uint64_t table_bytes, uint64_t n_rows, uint32_t rb,
                               int head_dim, PleFormat fmt, uint32_t scale_bits, uint64_t file_size,
                               uint64_t table_offset) {
    uint64_t h = 14695981039346656037ull;
    const uint32_t fmt_u = (uint32_t) fmt;
    const uint32_t hd_u = (uint32_t) head_dim;
    h = fnv1a_mix(h, &n_rows, sizeof n_rows);
    h = fnv1a_mix(h, &rb, sizeof rb);
    h = fnv1a_mix(h, &hd_u, sizeof hd_u);
    h = fnv1a_mix(h, &fmt_u, sizeof fmt_u);
    h = fnv1a_mix(h, &scale_bits, sizeof scale_bits);
    h = fnv1a_mix(h, &file_size, sizeof file_size);
    h = fnv1a_mix(h, &table_offset, sizeof table_offset);
    if (data != nullptr && table_bytes > 0) {
        constexpr uint64_t kSample = 4096;
        const uint64_t n0 = std::min<uint64_t>(table_bytes, kSample);
        h = fnv1a_mix(h, data, (size_t) n0);
        if (table_bytes > kSample) {
            const uint64_t mid = (table_bytes - kSample) / 2;
            h = fnv1a_mix(h, data + mid, (size_t) kSample);
            h = fnv1a_mix(h, data + (table_bytes - kSample), (size_t) kSample);
        }
    }
    return h == 0 ? 1ull : h;
}
#endif

bool eq_ci(const std::string& s, const char* lit) {
    size_t i = 0;
    while (i < s.size() && lit[i] != '\0') {
        char a = s[i];
        char b = lit[i];
        if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (char) (b - 'A' + 'a');
        if (a != b) return false;
        ++i;
    }
    return i == s.size() && lit[i] == '\0';
}

std::string trim_ws(const char* raw) {
    if (raw == nullptr) return {};
    std::string s(raw);
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string normalize_shm_path(const std::string& p) {
    if (p.empty()) return {};
    if (p[0] == '/') return p;
    return std::string("/dev/shm/") + p;
}

bool parse_ple_shm_env(std::string& path_out) {
    const std::string v = trim_ws(std::getenv("SLENDER_PLE_SHM"));
    if (v.empty() || eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) {
        path_out.clear();
        return false;
    }
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes") || eq_ci(v, "auto")) {
        path_out.clear();
        return true;
    }
    path_out = normalize_shm_path(v);
    return true;
}

#if !defined(_WIN32)
void ple_try_madvise_hugepage(void* addr, size_t len) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (addr == nullptr || len == 0 || std::getenv("SLENDER_NO_LARGEPAGES") != nullptr) return;
    const char* force_thp = std::getenv("SLENDER_PLE_THP");
    const bool force_on = force_thp != nullptr && force_thp[0] == '1';
    if (!force_on) {
        if (std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r")) {
            char line[128] = {0};
            if (std::fgets(line, sizeof line, f) != nullptr) {
                const char* open = std::strchr(line, '[');
                const char* close = open ? std::strchr(open, ']') : nullptr;
                if (open && close) {
                    const size_t n = (size_t) (close - (open + 1));
                    if (n == 5 && std::memcmp(open + 1, "never", 5) == 0) {
                        std::fclose(f);
                        return;
                    }
                }
            }
            std::fclose(f);
        }
    }
    (void) ::madvise(addr, len, MADV_HUGEPAGE);
#else
    (void) addr;
    (void) len;
#endif
}

std::string default_ple_shm_path(uint64_t fingerprint) {
    char buf[128];
    std::snprintf(buf, sizeof buf, "/dev/shm/slender-ple-%u-%016llx.bin",
                  (unsigned) getuid(), (unsigned long long) fingerprint);
    return buf;
}

bool open_or_populate_ple_shm(const std::string& shm_path, const uint8_t* src_data, uint64_t need,
                              uint64_t n_rows, uint32_t rb, int head_dim, PleFormat fmt,
                              uint32_t scale_bits, uint64_t fingerprint, const char* fmt_name,
                              void*& out_map, uint64_t& out_map_bytes) {
    out_map = nullptr;
    out_map_bytes = 0;
    if (need > std::numeric_limits<uint64_t>::max() - kPleShmHeaderBytes) {
        std::fprintf(stderr, "slenderengine: warning: PLE /dev/shm (%s) size overflows header; falling back to mmap\n",
                     shm_path.c_str());
        return false;
    }
    const uint64_t file_bytes = kPleShmHeaderBytes + need;
    const int fd = ::open(shm_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) {
        std::fprintf(stderr, "slenderengine: warning: cannot open PLE /dev/shm file %s (%s); falling back to mmap\n",
                     shm_path.c_str(), std::strerror(errno));
        return false;
    }
    while (::flock(fd, LOCK_EX) != 0) {
        if (errno == EINTR) continue;
        const int e = errno;
        ::close(fd);
        std::fprintf(stderr, "slenderengine: warning: flock failed on PLE /dev/shm file %s (%s); falling back to mmap\n",
                     shm_path.c_str(), std::strerror(e));
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        const int e = errno;
        (void) ::flock(fd, LOCK_UN);
        ::close(fd);
        std::fprintf(stderr, "slenderengine: warning: fstat failed on PLE /dev/shm file %s (%s); falling back to mmap\n",
                     shm_path.c_str(), std::strerror(e));
        return false;
    }

    const bool created_empty = (st.st_size == 0);
    bool already_ready = false;
    if (st.st_size >= (off_t) sizeof(PleShmHeader) && (uint64_t) st.st_size == file_bytes) {
        PleShmHeader hdr{};
        if (::pread(fd, &hdr, sizeof hdr, 0) == (ssize_t) sizeof hdr) {
            already_ready =
                std::memcmp(hdr.magic, kPleShmMagic, sizeof hdr.magic) == 0 &&
                hdr.version == kPleShmVersion &&
                hdr.header_bytes == kPleShmHeaderBytes &&
                hdr.state == kPleShmStateReady &&
                hdr.format_id == (uint32_t) fmt &&
                hdr.head_dim == (uint32_t) head_dim &&
                hdr.row_bytes == rb &&
                hdr.n_rows == n_rows &&
                hdr.table_bytes == need &&
                hdr.fingerprint == fingerprint &&
                hdr.scale_bits == scale_bits;
        }
    }

    if (!already_ready) {
        // Check available tmpfs/filesystem room before allocating so a tight /dev/shm never crashes with SIGBUS.
        struct statvfs sv{};
        if (::fstatvfs(fd, &sv) == 0 && sv.f_frsize > 0) {
            const uint64_t avail = (uint64_t) sv.f_bavail * (uint64_t) sv.f_frsize;
            const uint64_t have_blocks = st.st_blocks > 0 ? (uint64_t) st.st_blocks * 512ull : 0ull;
            const uint64_t extra_need = file_bytes > have_blocks ? file_bytes - have_blocks : 0ull;
            if (extra_need > avail) {
                std::fprintf(stderr,
                             "slenderengine: warning: PLE /dev/shm (%s) needs %.2f GiB but only %.2f GiB is free; "
                             "falling back to mmap\n",
                             shm_path.c_str(), (double) extra_need / (1ull << 30), (double) avail / (1ull << 30));
                if (created_empty) (void) ::unlink(shm_path.c_str());
                (void) ::flock(fd, LOCK_UN);
                ::close(fd);
                return false;
            }
        }
        if (::ftruncate(fd, (off_t) file_bytes) != 0) {
            const int e = errno;
            std::fprintf(stderr, "slenderengine: warning: ftruncate failed on PLE /dev/shm %s (%.2f GiB, %s); falling back to mmap\n",
                         shm_path.c_str(), (double) file_bytes / (1ull << 30), std::strerror(e));
            if (created_empty) (void) ::unlink(shm_path.c_str());
            (void) ::flock(fd, LOCK_UN);
            ::close(fd);
            return false;
        }
#if defined(__linux__)
        const int fe = ::posix_fallocate(fd, 0, (off_t) file_bytes);
        if (fe != 0 && fe != EOPNOTSUPP && fe != EINVAL) {
            std::fprintf(stderr,
                         "slenderengine: warning: PLE /dev/shm %s lacks space for %.2f GiB (%s); falling back to mmap\n",
                         shm_path.c_str(), (double) file_bytes / (1ull << 30), std::strerror(fe));
            if (created_empty) {
                (void) ::ftruncate(fd, 0);
                (void) ::unlink(shm_path.c_str());
            }
            (void) ::flock(fd, LOCK_UN);
            ::close(fd);
            return false;
        }
#endif
        void* rw_map = ::mmap(nullptr, (size_t) file_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (rw_map == MAP_FAILED) {
            const int e = errno;
            std::fprintf(stderr, "slenderengine: warning: mmap(RW) failed on PLE /dev/shm %s (%s); falling back to mmap\n",
                         shm_path.c_str(), std::strerror(e));
            if (created_empty) (void) ::unlink(shm_path.c_str());
            (void) ::flock(fd, LOCK_UN);
            ::close(fd);
            return false;
        }

        // Write header with state=Empty while populating so any crash leaves an invalid marker.
        std::memset(rw_map, 0, (size_t) kPleShmHeaderBytes);
        PleShmHeader hdr{};
        std::memcpy(hdr.magic, kPleShmMagic, sizeof hdr.magic);
        hdr.version = kPleShmVersion;
        hdr.header_bytes = (uint32_t) kPleShmHeaderBytes;
        hdr.state = kPleShmStateEmpty;
        hdr.format_id = (uint32_t) fmt;
        hdr.head_dim = (uint32_t) head_dim;
        hdr.row_bytes = rb;
        hdr.n_rows = n_rows;
        hdr.table_bytes = need;
        hdr.fingerprint = fingerprint;
        hdr.scale_bits = scale_bits;
        std::memcpy(rw_map, &hdr, sizeof hdr);

        // One-time leader copy from source GGUF mapping into /dev/shm (parallelized for large tables).
        if (need > 0 && src_data != nullptr) {
            uint8_t* dst = static_cast<uint8_t*>(rw_map) + kPleShmHeaderBytes;
            constexpr uint64_t kChunk = 64ull << 20;
            if (need <= kChunk) {
                std::memcpy(dst, src_data, (size_t) need);
            } else {
                const uint64_t chunks = (need + kChunk - 1) / kChunk;
                const unsigned n_threads =
                    std::max(1u, std::min<unsigned>(8u, std::min<unsigned>((unsigned) chunks, std::thread::hardware_concurrency())));
                std::atomic<uint64_t> next{0};
                auto worker = [&] {
                    for (uint64_t c; (c = next.fetch_add(1)) < chunks;) {
                        const uint64_t off = c * kChunk;
                        const size_t len = (size_t) std::min<uint64_t>(kChunk, need - off);
                        std::memcpy(dst + off, src_data + off, len);
                    }
                };
                std::vector<std::thread> pool;
                pool.reserve(n_threads);
                for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
                for (auto& t : pool) t.join();
            }
        }

        std::atomic_thread_fence(std::memory_order_release);
        hdr.state = kPleShmStateReady;
        std::memcpy(rw_map, &hdr, sizeof hdr);
        ::munmap(rw_map, (size_t) file_bytes);
        std::fprintf(stderr, "slenderengine: PLE table populated into shared /dev/shm %s (%.2f GiB, %s)\n",
                     shm_path.c_str(), (double) need / (1ull << 30), fmt_name);
    } else {
        std::fprintf(stderr, "slenderengine: PLE table attached to shared /dev/shm %s (%.2f GiB, %s, zero RAM duplication)\n",
                     shm_path.c_str(), (double) need / (1ull << 30), fmt_name);
    }

    (void) ::flock(fd, LOCK_UN);
    void* ro_map = ::mmap(nullptr, (size_t) file_bytes, PROT_READ, MAP_SHARED, fd, 0);
    const int map_err = errno;
    ::close(fd);
    if (ro_map == MAP_FAILED) {
        std::fprintf(stderr, "slenderengine: warning: mmap(RO) failed on PLE /dev/shm %s (%s); falling back to mmap\n",
                     shm_path.c_str(), std::strerror(map_err));
        return false;
    }
    (void) ::madvise(ro_map, (size_t) file_bytes, MADV_RANDOM);
    ple_try_madvise_hugepage(ro_map, (size_t) file_bytes);
    out_map = ro_map;
    out_map_bytes = file_bytes;
    return true;
}
#endif

    // Sort relative 4 KiB page indices in ascending LBA order, deduplicate, and coalesce adjacent pages up to 32 KiB
    // before issuing OS read-ahead hints so large mmap PLE prefill chunks submit sequential NVMe I/O.
    void hint_sorted_pages(const uint8_t* data, uint64_t n_rows, size_t rb, const uint32_t* rows, size_t n,
                           std::vector<uint32_t>& pages, std::vector<uint32_t>& tmp) {
        if (data == nullptr || !g_ple_prefetch || n == 0 || rb == 0) return;
        const uintptr_t base = (uintptr_t) data;
        const uintptr_t base_p = base >> 12;
        pages.clear();
        if (pages.capacity() < n + (n >> 3)) pages.reserve(n + (n >> 3));
        for (size_t i = 0; i < n; ++i) {
            const uint32_t r = rows[i];
            if (r >= n_rows) continue;
            const uintptr_t a0 = base + (uintptr_t) r * (uintptr_t) rb;
            const uintptr_t a1 = a0 + (uintptr_t) rb - 1;
            const uint32_t p0 = (uint32_t) ((a0 >> 12) - base_p);
            const uint32_t p1 = (uint32_t) ((a1 >> 12) - base_p);
            for (uint32_t p = p0; p <= p1; ++p) pages.push_back(p);
        }
        if (pages.empty()) return;
        if (pages.size() < 1024) {
            std::sort(pages.begin(), pages.end());
        } else {
            uint32_t max_p = 0;
            for (const uint32_t p : pages) {
                if (p > max_p) max_p = p;
            }
            tmp.resize(pages.size());
            uint32_t* src = pages.data();
            uint32_t* dst = tmp.data();
            const size_t cnt = pages.size();
            for (unsigned shift = 0; shift < 32; shift += 8) {
                if ((max_p >> shift) == 0) break;
                size_t hist[256] = {};
                for (size_t i = 0; i < cnt; ++i) ++hist[(src[i] >> shift) & 0xFFu];
                size_t sum = 0;
                for (size_t b = 0; b < 256; ++b) {
                    const size_t c = hist[b];
                    hist[b] = sum;
                    sum += c;
                }
                for (size_t i = 0; i < cnt; ++i) {
                    const uint32_t v = src[i];
                    dst[hist[(v >> shift) & 0xFFu]++] = v;
                }
                std::swap(src, dst);
            }
            if (src != pages.data()) pages.swap(tmp);
        }
        constexpr uint32_t kMaxCoalescePages = 8u;   // 32 KiB max contiguous hint span
        const size_t np = pages.size();
        size_t i = 0;
#if defined(_WIN32)
        constexpr size_t kBatch = 4096;
        std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
        ranges.reserve((std::min)(np, kBatch));
        while (i < np) {
            const uint32_t start = pages[i];
            uint32_t end = start;
            ++i;
            while (i < np) {
                const uint32_t cur = pages[i];
                if (cur == end) { ++i; continue; }
                if (cur == end + 1u && (cur - start + 1u) <= kMaxCoalescePages) {
                    end = cur;
                    ++i;
                } else {
                    break;
                }
            }
            WIN32_MEMORY_RANGE_ENTRY entry{};
            entry.VirtualAddress = (PVOID) ((base_p + (uintptr_t) start) << 12);
            entry.NumberOfBytes = (SIZE_T) ((size_t) (end - start + 1u) << 12);
            ranges.push_back(entry);
            if (ranges.size() == kBatch) {
                (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
                ranges.clear();
            }
        }
        if (!ranges.empty()) {
            (void) PrefetchVirtualMemory(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
        }
#else
        while (i < np) {
            const uint32_t start = pages[i];
            uint32_t end = start;
            ++i;
            while (i < np) {
                const uint32_t cur = pages[i];
                if (cur == end) { ++i; continue; }
                if (cur == end + 1u && (cur - start + 1u) <= kMaxCoalescePages) {
                    end = cur;
                    ++i;
                } else {
                    break;
                }
            }
            const uintptr_t addr = (base_p + (uintptr_t) start) << 12;
            const size_t len = (size_t) (end - start + 1u) << 12;
            (void) madvise((void*) addr, len, MADV_WILLNEED);
        }
#endif
    }

    inline void ple_prefetch_t0(const char* p) {
#if defined(__x86_64__) || defined(_M_X64)
        _mm_prefetch(p, _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(p, 0, 1);
#else
        (void) p;
#endif
    }

    /// Unpin a PLE gather worker thread if it inherited a single-core affinity mask (e.g. CPU 0 from
    /// `--host-core first` when `--aux-cpus` is off). Spreads workers across all other online CPUs while
    /// excluding the host core and its SMT siblings so parallel PLE gathers never contend with CPU 0.
    inline void ple_unpin_worker_thread() {
#if defined(__linux__)
        cpu_set_t cur;
        CPU_ZERO(&cur);
        if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;
        if (CPU_COUNT(&cur) > 1) return;
        int pinned_cpu = -1;
        for (int c = 0; c < CPU_SETSIZE; ++c) {
            if (CPU_ISSET(c, &cur)) { pinned_cpu = c; break; }
        }
        long n_cpus = sysconf(_SC_NPROCESSORS_ONLN);
        if (n_cpus <= 1) return;
        if (n_cpus > CPU_SETSIZE) n_cpus = CPU_SETSIZE;
        cpu_set_t excluded;
        CPU_ZERO(&excluded);
        if (pinned_cpu >= 0) {
            CPU_SET(pinned_cpu, &excluded);
            char path[128];
            std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", pinned_cpu);
            if (std::FILE* f = std::fopen(path, "r")) {
                char buf[256] = {0};
                if (std::fgets(buf, sizeof buf, f) != nullptr) {
                    const char* p = buf;
                    while (*p != '\0') {
                        while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r') ++p;
                        if (*p < '0' || *p > '9') break;
                        char* e1 = nullptr;
                        long lo = std::strtol(p, &e1, 10);
                        long hi = lo;
                        p = e1;
                        if (*p == '-') {
                            char* e2 = nullptr;
                            hi = std::strtol(p + 1, &e2, 10);
                            p = e2;
                        }
                        for (long c = lo; c <= hi; ++c) {
                            if (c >= 0 && c < (int) n_cpus) CPU_SET((int) c, &excluded);
                        }
                    }
                }
                std::fclose(f);
            }
        }
        cpu_set_t wide;
        CPU_ZERO(&wide);
        int added = 0;
        for (int c = 0; c < (int) n_cpus; ++c) {
            if (CPU_ISSET(c, &excluded)) continue;
            CPU_SET(c, &wide);
            ++added;
        }
        if (added == 0) {
            for (int c = 0; c < (int) n_cpus; ++c) {
                if (c == pinned_cpu) continue;
                CPU_SET(c, &wide);
                ++added;
            }
        }
        if (added > 0) (void) sched_setaffinity(0, sizeof(wide), &wide);
#endif
    }

#if defined(__linux__)
    uint64_t ple_linux_mem_available_bytes() {
        std::FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char line[256];
        uint64_t kb = 0;
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                unsigned long long v = 0;
                if (std::sscanf(line + 13, "%llu", &v) == 1) kb = (uint64_t) v;
                break;
            }
        }
        std::fclose(f);
        return kb * 1024ull;
    }

    bool ple_linux_thp_is_never() {
        std::FILE* f = std::fopen("/sys/kernel/mm/transparent_hugepage/enabled", "r");
        if (!f) return false;
        char line[128] = {0};
        bool never = false;
        if (std::fgets(line, sizeof line, f) != nullptr) {
            const char* open = std::strchr(line, '[');
            const char* close = open ? std::strchr(open, ']') : nullptr;
            if (open && close && (size_t) (close - (open + 1)) == 5 &&
                std::memcmp(open + 1, "never", 5) == 0) {
                never = true;
            }
        }
        std::fclose(f);
        return never;
    }

    uint64_t ple_linux_vma_anon_huge_kb(const void* base) {
        if (!base) return 0;
        std::FILE* f = std::fopen("/proc/self/smaps", "r");
        if (!f) return 0;
        char prefix[32];
        std::snprintf(prefix, sizeof prefix, "%llx-", (unsigned long long) (uintptr_t) base);
        const size_t plen = std::strlen(prefix);
        char line[512];
        bool in_vma = false;
        uint64_t kb = 0;
        while (std::fgets(line, sizeof line, f) != nullptr) {
            if (!in_vma) {
                if (std::strncmp(line, prefix, plen) == 0) in_vma = true;
            } else {
                if (std::strncmp(line, "AnonHugePages:", 14) == 0) {
                    unsigned long long v = 0;
                    if (std::sscanf(line + 14, "%llu", &v) == 1) kb = (uint64_t) v;
                    break;
                }
                if (std::strchr(line, '-') != nullptr && std::strchr(line, ':') == nullptr) break;
            }
        }
        std::fclose(f);
        return kb;
    }
#endif

    /// Parallel copy from `src_data` into hugepage-backed `dst` in 64 MiB chunks (2 MiB aligned).
    void ple_parallel_copy(uint8_t* dst, const uint8_t* src_data, uint64_t need) {
        if (need == 0 || dst == nullptr || src_data == nullptr) return;
        constexpr uint64_t kChunk = 64ull << 20;
        if (need <= kChunk) {
            std::memcpy(dst, src_data, (size_t) need);
            return;
        }
        const uint64_t chunks = (need + kChunk - 1) / kChunk;
        const unsigned n_threads =
            std::max(1u, std::min<unsigned>(8u, std::min<unsigned>((unsigned) chunks, std::thread::hardware_concurrency())));
        std::atomic<uint64_t> next{0};
        auto worker = [&] {
            ple_unpin_worker_thread();
            for (uint64_t c; (c = next.fetch_add(1)) < chunks;) {
                const uint64_t off = c * kChunk;
                const size_t len = (size_t) std::min<uint64_t>(kChunk, need - off);
                std::memcpy(dst + off, src_data + off, len);
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& t : pool) t.join();
    }

    /// Pillar F06: Back `--ple-io ram` with true 2 MiB hugepages so random 72B/136B PLE row reads avoid 4 KiB
    /// dTLB thrashing (MADV_HUGEPAGE on file-backed .gguf mmap is a silent Linux no-op).
    /// Linux: 2 MiB-aligned MAP_PRIVATE | MAP_ANONYMOUS + MADV_HUGEPAGE (THP).
    /// Windows: VirtualAlloc(..., MEM_LARGE_PAGES) with SeLockMemoryPrivilege attempt and graceful standard fallback.
    bool try_alloc_ple_hugepages(const uint8_t* src_data, uint64_t need, const char* fmt_name,
                                 void*& out_base, uint64_t& out_map_bytes) {
        out_base = nullptr;
        out_map_bytes = 0;
        if (src_data == nullptr || need == 0) return false;
        if (std::getenv("SLENDER_NO_LARGEPAGES") != nullptr) return false;
        const char* env = std::getenv("SLENDER_PLE_HUGEPAGE");
        const bool disabled = env != nullptr && env[0] == '0';
        if (disabled) return false;
        const bool forced = env != nullptr && (std::strcmp(env, "force") == 0 || std::strcmp(env, "2") == 0);
        constexpr uint64_t kHuge2M = 2ull << 20;
        if (!forced && need < kHuge2M) return false;
        const uint64_t headroom = (std::min<uint64_t>)(4ull << 30, need / 2ull);
#if defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!forced && GlobalMemoryStatusEx(&ms) && ms.ullAvailPhys < need + headroom) return false;
        {
            HANDLE tok = nullptr;
            if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) {
                TOKEN_PRIVILEGES tp{};
                tp.PrivilegeCount = 1;
                if (LookupPrivilegeValueW(nullptr, L"SeLockMemoryPrivilege", &tp.Privileges[0].Luid)) {
                    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                    (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
                }
                CloseHandle(tok);
            }
        }
        const SIZE_T large = GetLargePageMinimum();
        if (large == 0) return false;
        if (need > std::numeric_limits<SIZE_T>::max() - (uint64_t) large) return false;
        const SIZE_T lbytes = (SIZE_T) (((need + (uint64_t) large - 1ull) / (uint64_t) large) * (uint64_t) large);
        void* p = VirtualAlloc(nullptr, lbytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES, PAGE_READWRITE);
        if (p == nullptr) return false;
        ple_parallel_copy(static_cast<uint8_t*>(p), src_data, need);
        DWORD old_prot = 0;
        (void) VirtualProtect(p, lbytes, PAGE_READONLY, &old_prot);
        std::fprintf(stderr, "slenderengine: PLE table backed by %llu KiB MEM_LARGE_PAGES (%.2f GiB, %s)\n",
                     (unsigned long long) ((uint64_t) large >> 10), (double) need / (1ull << 30), fmt_name);
        out_base = p;
        out_map_bytes = (uint64_t) lbytes;
        return true;
#elif defined(__linux__) && defined(MADV_HUGEPAGE)
        const char* force_thp = std::getenv("SLENDER_PLE_THP");
        const bool thp_forced = forced || (force_thp != nullptr && force_thp[0] == '1');
        if (!thp_forced && ple_linux_thp_is_never()) return false;
        const uint64_t avail = ple_linux_mem_available_bytes();
        if (!forced && avail > 0 && avail < need + headroom) return false;
        if (need > std::numeric_limits<size_t>::max() - (2u * kHuge2M)) return false;
        const size_t aligned_need = (size_t) ((need + kHuge2M - 1ull) & ~(kHuge2M - 1ull));
        const size_t raw_len = aligned_need + (size_t) kHuge2M;
        void* raw = ::mmap(nullptr, raw_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) return false;
        const uintptr_t raw_addr = (uintptr_t) raw;
        const uintptr_t aligned_addr = (raw_addr + (uintptr_t) kHuge2M - 1u) & ~(uintptr_t) (kHuge2M - 1u);
        if (aligned_addr > raw_addr) {
            (void) ::munmap(raw, (size_t) (aligned_addr - raw_addr));
        }
        const uintptr_t raw_end = raw_addr + raw_len;
        const uintptr_t aligned_end = aligned_addr + aligned_need;
        if (raw_end > aligned_end) {
            (void) ::munmap((void*) aligned_end, (size_t) (raw_end - aligned_end));
        }
        void* const base = (void*) aligned_addr;
        (void) ::madvise(base, aligned_need, MADV_HUGEPAGE);
        ple_parallel_copy(static_cast<uint8_t*>(base), src_data, need);
        (void) ::mprotect(base, aligned_need, PROT_READ);
        const uint64_t ahp_kb = ple_linux_vma_anon_huge_kb(base);
        std::fprintf(stderr, "slenderengine: PLE table backed by 2 MiB anonymous THP (%.2f GiB, %.0f MiB AnonHugePages, %s)\n",
                     (double) need / (1ull << 30), (double) ahp_kb / 1024.0, fmt_name);
        out_base = base;
        out_map_bytes = (uint64_t) aligned_need;
        return true;
#else
        (void) fmt_name;
        (void) headroom;
        return false;
#endif
    }

    /// Lightweight persistent worker pool for chunk-wide mmap PLE decode/copy (lazy-initialized once per PleTable,
    /// sleeps at 0% CPU on cv_start when idle, cleanly joined on close()/destruction — zero per-chunk thread spawns).
    struct PleGatherPool {
        using Fn = void (*)(void* ctx, unsigned tid, unsigned n_thr);

        std::mutex mu;
        std::condition_variable cv_start;
        std::condition_variable cv_done;
        std::vector<std::thread> threads;
        uint64_t gen = 0;
        unsigned active_workers = 0;
        unsigned total_thr = 1;
        unsigned remaining = 0;
        Fn fn = nullptr;
        void* ctx = nullptr;
        bool stop = false;

        ~PleGatherPool() { shutdown(); }

        void ensure(unsigned max_workers) {
            if (max_workers == 0 || !threads.empty()) return;
            stop = false;
            threads.reserve(max_workers);
            for (unsigned i = 0; i < max_workers; ++i) {
                const unsigned tid = i + 1u;
                try {
                    threads.emplace_back([this, tid] { worker_loop(tid); });
                } catch (...) {
                    break;
                }
            }
        }

        void shutdown() {
            if (threads.empty()) return;
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
                ++gen;
            }
            cv_start.notify_all();
            for (std::thread& th : threads) {
                if (th.joinable()) th.join();
            }
            threads.clear();
            gen = 0;
            stop = false;
            active_workers = 0;
            total_thr = 1;
            remaining = 0;
            fn = nullptr;
            ctx = nullptr;
        }

        void worker_loop(unsigned tid) {
            ple_unpin_worker_thread();
            uint64_t my_gen = 0;
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv_start.wait(lk, [&] { return stop || gen != my_gen; });
                if (stop) return;
                my_gen = gen;
                if (tid <= active_workers) {
                    const Fn run_fn = fn;
                    const unsigned n_thr = total_thr;
                    void* const run_ctx = ctx;
                    lk.unlock();
                    run_fn(run_ctx, tid, n_thr);
                    lk.lock();
                    if (--remaining == 0) cv_done.notify_one();
                }
            }
        }

        void run(unsigned use_thr, unsigned max_thr, Fn run_fn, void* run_ctx) {
            if (use_thr <= 1u || max_thr <= 1u) {
                run_fn(run_ctx, 0u, 1u);
                return;
            }
            if (use_thr > max_thr) use_thr = max_thr;
            ensure(max_thr - 1u);
            if (threads.empty()) {
                run_fn(run_ctx, 0u, 1u);
                return;
            }
            const unsigned want_bg = std::min<unsigned>(use_thr - 1u, (unsigned) threads.size());
            const unsigned n_thr = want_bg + 1u;
            {
                std::lock_guard<std::mutex> lk(mu);
                fn = run_fn;
                ctx = run_ctx;
                active_workers = want_bg;
                total_thr = n_thr;
                remaining = want_bg;
                ++gen;
            }
            cv_start.notify_all();
            run_fn(run_ctx, 0u, n_thr);
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&] { return remaining == 0; });
            fn = nullptr;
            ctx = nullptr;
            active_workers = 0;
        }
    };

}  // namespace

struct PleTable::Impl {
    GgufFile* file = nullptr;
    const uint8_t* data = nullptr;
    uint64_t n_rows = 0;
    const PleFormatInfo* fmt = &ple_format_info(PleFormat::IQ4_NL);   // the table's format (#296: Q5_0 is one of them)
    mutable uint64_t bytes_read = 0;
    // Direct mode (plan v0.3 P2): the mapping above is released after the header parse and every row comes
    // from an unbuffered SSD read into `raw`.
    PleIo mode = PleIo::Mmap;
    slender::ngram::PleReader reader;
    slender::ngram::PleReader::Ticket ticket;
    bool pending = false;
    bool locked = false;
    // the table is shared by the prompt path and the decode windows; they can use it at once (one on a worker thread)
    std::recursive_mutex mu;
    uint32_t rows[PLE_N_HEADS] = {};
    uint8_t raw[PLE_N_HEADS * kPleRowBytesBufMax] = {};
    static constexpr size_t kMaxPrefetch = 16;
    size_t n_prefetch = 0;
    slender::ngram::PleReader::Ticket prefetch_tickets[kMaxPrefetch] = {};
    uint32_t prefetch_keys[kMaxPrefetch][PLE_N_HEADS] = {};
    uint8_t prefetch_raw[kMaxPrefetch][PLE_N_HEADS * kPleRowBytesBufMax] = {};
    uint32_t last_hint_rows[PLE_N_HEADS] = {};
    bool last_hint_valid = false;
    float scale = 1.0f;               // the FP8/NVFP4 table's one scale
    int head_dim = PLE_HEAD_DIM;      // runtime per-head width (160 Flash-Next, 128 Qwen4-35B-A3B)
    uint32_t rb = PLE_ROW_BYTES;      // bytes per row
    void decode(const uint8_t* row, float* out) const { fmt->dequant_n(row, scale, head_dim, out); }
    // SLENDER_PLE_CHECK=1 (a diagnostic for #3602, off by default): the file and the table's offset, to re-read a row whose decoded
    // values are not plausible and compare the bytes the direct reader delivered with the file's own
    std::string path;
    uint64_t table_offset = 0;
    void* shm_base = nullptr;
    uint64_t shm_map_bytes = 0;
    std::string shm_path;
    void* huge_base = nullptr;
    uint64_t huge_map_bytes = 0;
    bool huge_backed = false;
    PleGatherPool gather_pool;
    std::vector<uint32_t> hint_pages;
    std::vector<uint32_t> hint_tmp;
    mutable int check_reports = 0;
    static bool check_on() {
        static const bool on = [] { const char* v = std::getenv("SLENDER_PLE_CHECK"); return v != nullptr && std::atoi(v) != 0; }();
        return on;
    }
    /// One decoded row (`out`, from `raw`): when a value is not finite or beyond 1e5 (a real PLE value is orders smaller; the
    /// largest an IQ4_NL row can decode to is 8.3e6), say which row, where, and whether the delivered bytes are the file's.
    void check_row(const char* where, uint32_t row, const uint8_t* raw, const float* out) const {
        if (check_reports >= 8 || row >= n_rows) return;
        int bad = -1;
        for (int j = 0; j < head_dim; ++j)
            if (!std::isfinite(out[j]) || std::fabs(out[j]) > 1e5f) { bad = j; break; }
        if (bad < 0) return;
        ++check_reports;
        const uint64_t at = table_offset + (uint64_t) row * rb;
        std::vector<uint8_t> file(rb, 0);
        bool read = false;
        {
            std::ifstream f(path, std::ios::binary);
            if (f) {
                f.seekg((std::streamoff) at);
                f.read((char*) file.data(), (std::streamsize) rb);
                read = (uint32_t) f.gcount() == rb;
            }
        }
        std::fprintf(stderr, "slender ple check: %s: row %u (file offset %llu, page offset %llu): value %d of %d decodes to %g", where,
                     row, (unsigned long long) at, (unsigned long long) (at % 4096), bad, head_dim, (double) out[bad]);
        if (!read) {
            std::fprintf(stderr, "; the file could not be re-read\n");
            return;
        }
        uint32_t first = rb;
        for (uint32_t b = 0; b < rb; ++b)
            if (raw[b] != file[b]) { first = b; break; }
        if (first == rb) {
            std::fprintf(stderr, "; the delivered bytes ARE the file's bytes (the table itself holds this value)\n");
        } else {
            std::fprintf(stderr, "; THE DELIVERED BYTES DIFFER FROM THE FILE from byte %u (delivered 0x%02x, file 0x%02x); first 8 delivered:", first,
                         raw[first], file[first]);
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", raw[b]);
            std::fprintf(stderr, "; first 8 of the file:");
            for (int b = 0; b < 8 && (uint32_t) b < rb; ++b) std::fprintf(stderr, " %02x", file[b]);
            std::fprintf(stderr, "\n");
        }
    }
};

PleTable::PleTable() : impl_(new Impl) {}
PleTable::~PleTable() { close(); delete impl_; }

bool PleTable::open_shared(const std::string& gguf_path, const std::string& shm_path, std::string& err,
                           bool lock, int expected_n_embd) {
    PleIoOptions io;
    io.mode = PleIo::Shm;
    io.shm_path = shm_path;
    io.lock = lock;
    return open(gguf_path, err, io, expected_n_embd);
}

bool PleTable::open(const std::string& gguf_path, std::string& err) {
    return open(gguf_path, err, PleIoOptions{}, 0);
}

bool PleTable::open(const std::string& gguf_path, std::string& err, const PleIoOptions& io, int expected_n_embd) {
    close();
    try {
        impl_->file = new GgufFile(gguf_path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    const TensorInfo* t = impl_->file->find("per_layer_token_embd.weight");
    if (t == nullptr) {
        err = "per_layer_token_embd.weight is not in " + gguf_path;
        close();
        return false;
    }
    // [head_dim, n_rows]: ne0 = head_dim (160 for Flash-Next, 128 for Qwen4-35B-A3B) is the FAST axis, so the ROW
    // index is shape[1] and a row is contiguous. The NVFP4 table is I8 bytes with ne0 = row_bytes_for(NVFP4, head_dim),
    // marked slender.ple.format = nvfp4x16.
    const MetaValue* fmt_key = impl_->file->get("slender.ple.format");
    const bool nvfp4x16 = std::strcmp(t->type_name(), "I8") == 0 && fmt_key != nullptr && fmt_key->s == "nvfp4x16";
    const PleFormatInfo* fmt = nvfp4x16 ? &ple_format_info(PleFormat::NVFP4) : ple_format_for_type(t->type_name());
    if (fmt == nullptr) {
        err = std::string("per_layer_token_embd.weight is ") + t->type_name() + ", not " + ple_format_list();
        close();
        return false;
    }
    if (t->shape.size() != 2 || t->shape[0] == 0) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    int head_dim = 0;
    if (nvfp4x16) {
        if ((t->shape[0] * 16ull) % 9ull == 0) head_dim = (int) ((t->shape[0] * 16ull) / 9ull);
    } else {
        head_dim = (int) t->shape[0];
    }
    if (expected_n_embd > 0) {
        if ((expected_n_embd % PLE_N_HEADS) != 0 || head_dim != expected_n_embd / PLE_N_HEADS) {
            err = "per_layer_token_embd.weight has head_dim=" + std::to_string(head_dim) +
                  ", expected " + std::to_string(expected_n_embd / PLE_N_HEADS) +
                  " (n_embd=" + std::to_string(expected_n_embd) + ")";
            close();
            return false;
        }
    }
    const uint32_t rb = row_bytes_for(fmt->id, head_dim);
    if (head_dim <= 0 || head_dim > PLE_HEAD_DIM || (head_dim % 32) != 0 || rb == 0 || rb > kPleRowBytesBufMax ||
        t->shape[0] != (nvfp4x16 ? (uint64_t) rb : (uint64_t) head_dim)) {
        err = "per_layer_token_embd.weight has an unexpected shape";
        close();
        return false;
    }
    if (fmt->needs_scale) {
        const MetaValue* f = impl_->file->get("slender.ple.format");
        const MetaValue* s = impl_->file->get("slender.ple.scale");
        const char* want = nvfp4x16 ? "nvfp4x16" : "f8_e4m3";
        bool got_scale = false;
        if (f != nullptr && f->s == want && s != nullptr && s->num() > 0.0) {
            impl_->scale = (float) s->num();
            got_scale = true;
        } else if (!nvfp4x16 && s == nullptr && (f == nullptr || f->s == "f8_e4m3")) {
            // Upstream llama.cpp FP8 PLE fallback: scalar F32 tensor "per_layer_token_embd.scale" (ne[0] == 1).
            const TensorInfo* st = impl_->file->find("per_layer_token_embd.scale");
            bool scalar_f32 = (st != nullptr && st->type == 0 && !st->shape.empty() && st->shape[0] == 1);
            if (scalar_f32) {
                for (size_t d = 1; d < st->shape.size(); ++d)
                    if (st->shape[d] != 1) scalar_f32 = false;
            }
            if (scalar_f32 && impl_->file->data_start() <= impl_->file->file_size()) {
                const uint64_t avail = impl_->file->file_size() - impl_->file->data_start();
                if (st->offset <= avail && sizeof(float) <= avail - st->offset) {
                    const uint8_t* ptr = impl_->file->tensor_data(*st);
                    if (ptr != nullptr) {
                        float tv = 0.0f;
                        std::memcpy(&tv, ptr, sizeof tv);
                        if (std::isfinite(tv) && tv > 0.0f) {
                            impl_->scale = tv;
                            got_scale = true;
                        }
                    }
                }
            }
        }
        if (!got_scale) {
            err = std::string("per_layer_token_embd.weight is I8 without slender.ple.format = ") + want +
                  " and a positive slender.ple.scale" +
                  (nvfp4x16 ? "" : " (or scalar F32 per_layer_token_embd.scale tensor)");
            close();
            return false;
        }
    }
    impl_->fmt = fmt;
    impl_->head_dim = head_dim;
    impl_->rb = rb;
    // PleReader's row_bytes has been a runtime parameter since the FP8 table (160 B rows) needed it; Q5_0's
    // 110 B rows go through the exact same generic path (ple_reader_test --selftest covers both 90 and 110 B
    // rows: straddling, caching, in-flight tickets, keep-alive). This refusal was stale.
    impl_->n_rows = t->shape[1];

    // THE CHECK THAT MAKES THE OFFSET FALSIFIABLE.  The manifest's `shard2_tensor.offset` is 0, but that is
    // the offset within the GGUF's DATA SECTION: the file's first 192 bytes are a header, and reading at 0
    // would decode the header plus 192 bytes of shifted rows - still plausible IQ4_NL, and wrong for every
    // row.  `GgufFile` parses the header, so `tensor_data` is already correct; this asserts the tensor
    // exactly fills the file from there, which is what makes the whole arrangement checkable rather than
    // assumed.  A wrong data offset would leave a different remainder.
    // A shard may hold other tensors too (Swift 1.5's shard 1 holds layers 0-12 and the table): the table must
    // then fit inside the file at its own offset; alone in its shard (the original's shard 2) it fills it exactly.
    // The size arithmetic is checked before it is used (#865): a header that claims enough rows to wrap the 64-bit
    // product, or a data section that starts past the end of the file, must be refused, not compared after wrapping.
    if (impl_->n_rows > std::numeric_limits<uint64_t>::max() / impl_->rb ||
        impl_->file->data_start() > impl_->file->file_size()) {
        err = "PLE table size overflow or invalid data offset in " + gguf_path;
        close();
        return false;
    }
    const uint64_t need = impl_->n_rows * (uint64_t) impl_->rb;
    const uint64_t have = impl_->file->file_size() - impl_->file->data_start();
    const bool alone = impl_->file->tensors().size() == 1;
    if (t->offset > have || need > have - t->offset || (alone && (t->offset != 0 || need != have))) {
        char buf[256];
        std::snprintf(buf, sizeof buf,
                      "PLE table size mismatch: %llu rows x %d B = %llu at offset %llu, but the file holds %llu from "
                      "data_start %llu",
                      (unsigned long long) impl_->n_rows, (int) impl_->rb, (unsigned long long) need,
                      (unsigned long long) t->offset, (unsigned long long) have,
                      (unsigned long long) impl_->file->data_start());
        err = buf;
        if (alone && have > need)   // #657: extra bytes after the table: a damaged or wrong file, not a format question
            err += "; the file is longer than its table - delete it and its .done mark and run setup again";
        close();
        return false;
    }
    impl_->data = impl_->file->tensor_data(*t);        // only a table that fits the file is mapped
    std::string env_shm_path;
    const bool env_shm_on = parse_ple_shm_env(env_shm_path);
    const bool want_shm = (io.mode == PleIo::Shm) || !io.shm_path.empty() || env_shm_on;
    PleIo effective_mode = want_shm ? PleIo::Shm : io.mode;
    if (effective_mode == PleIo::Shm) {
#if defined(_WIN32)
        std::fprintf(stderr, "slenderengine: warning: PLE /dev/shm sharing is only supported on Linux/POSIX; falling back to mmap\n");
        effective_mode = PleIo::Mmap;
#else
        uint32_t scale_bits = 0;
        std::memcpy(&scale_bits, &impl_->scale, sizeof scale_bits);
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t fp = ple_table_fingerprint(impl_->data, need, impl_->n_rows, impl_->rb, impl_->head_dim,
                                                  impl_->fmt->id, scale_bits, impl_->file->file_size(), table_offset);
        std::string target_shm = !io.shm_path.empty() ? normalize_shm_path(io.shm_path) : env_shm_path;
        if (target_shm.empty()) target_shm = default_ple_shm_path(fp);
        void* shm_map = nullptr;
        uint64_t shm_bytes = 0;
        if (open_or_populate_ple_shm(target_shm, impl_->data, need, impl_->n_rows, impl_->rb, impl_->head_dim,
                                     impl_->fmt->id, scale_bits, fp, impl_->fmt->name, shm_map, shm_bytes)) {
            impl_->path = gguf_path;
            impl_->table_offset = table_offset;
            delete impl_->file;
            impl_->file = nullptr;
            impl_->shm_base = shm_map;
            impl_->shm_map_bytes = shm_bytes;
            impl_->shm_path = std::move(target_shm);
            impl_->data = static_cast<const uint8_t*>(shm_map) + kPleShmHeaderBytes;
        } else {
            effective_mode = PleIo::Mmap;
        }
#endif
    }
    if (effective_mode == PleIo::Direct) {
        // The parse above is the validated source of the offset; the mapping itself is not kept, so no page of
        // the table can enter this process's working set or the file cache through it.
        const uint64_t table_offset = impl_->file->data_start() + t->offset;
        const uint64_t n_rows = impl_->n_rows;
        impl_->path = gguf_path;
        impl_->table_offset = table_offset;
        delete impl_->file;
        impl_->file = nullptr;
        impl_->data = nullptr;
        if (!impl_->reader.open(gguf_path, table_offset, n_rows, io.max_inflight, io.cache_rows, err, io.io_thread,
                                impl_->rb)) {
            close();
            return false;
        }
        impl_->reader.set_keepalive(io.keepalive_ms, io.keepalive_window_s);
        impl_->n_rows = n_rows;
    }
    if ((effective_mode == PleIo::Mmap || effective_mode == PleIo::Shm) && io.lock && impl_->data != nullptr) {
        if (effective_mode == PleIo::Mmap) {
            const uint64_t table_offset = impl_->file->data_start() + t->offset;
            void* huge_base = nullptr;
            uint64_t huge_bytes = 0;
            if (try_alloc_ple_hugepages(impl_->data, need, impl_->fmt->name, huge_base, huge_bytes)) {
                impl_->path = gguf_path;
                impl_->table_offset = table_offset;
                delete impl_->file;
                impl_->file = nullptr;
                impl_->huge_base = huge_base;
                impl_->huge_map_bytes = huge_bytes;
                impl_->huge_backed = true;
                impl_->data = static_cast<const uint8_t*>(huge_base);
            }
        }
#if defined(_WIN32)
        if (impl_->huge_backed) {
            // MEM_LARGE_PAGES allocations are inherently non-pageable / locked in physical RAM by Windows.
            impl_->locked = true;
        } else {
        // Windows has no mlock: the platform helper raises the process's minimum working set and
        // VirtualLocks the mapped table instead (ordinary accounts hold the privilege). A failure
        // falls back to touching the pages, i.e. plain mmap behaviour, with a warning - same as POSIX.
        // A table that is more than half of the RAM leaves the rest of the process little (the locked pages cannot be
        // paged out): say so, and go on (recommend, never force).
        MEMORYSTATUSEX ms;
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && need > ms.ullTotalPhys / 2)
            std::fprintf(stderr, "slenderengine: warning: --ple-io ram locks %.1f GiB, more than half of this PC's %.1f GiB of RAM\n",
                         (double) need / (1ull << 30), (double) ms.ullTotalPhys / (1ull << 30));
        const slender::platform::LockResult lr =
            slender::platform::lock_resident((void*) impl_->data, need);
        if (lr.ok && lr.locked_bytes >= need) {
            impl_->locked = true;
        } else {
            // a partial lock is not a lock: the unlocked rest would fault on the token path, so give it back
            if (lr.locked_bytes > 0) slender::platform::unlock_resident((void*) impl_->data, lr.locked_bytes);
            std::fprintf(stderr, "slenderengine: PLE table lock failed (%s): touching its pages instead\n",
                         lr.note.c_str());
            volatile uint8_t sink = 0;
            for (uint64_t off = 0; off < need; off += 4096) sink = sink + impl_->data[off];
            (void) sink;
        }
        }
#else
        const uint64_t page = 4096;
        const uintptr_t a0 = (uintptr_t) impl_->data & ~(uintptr_t) (page - 1);
        const uintptr_t a1 = impl_->huge_backed ? (a0 + (uintptr_t) impl_->huge_map_bytes)
                                                : ((uintptr_t) impl_->data + (uintptr_t) need);
        if (!impl_->huge_backed) {
            ple_try_madvise_hugepage((void*) a0, a1 - a0);
            madvise((void*) a0, a1 - a0, MADV_WILLNEED);
            // Fault the table in with several threads first: mlock (and a single toucher) brings it in one page at a time
            // from one thread, ~0.5 GB/s from a cold file - 106 s for a 54 GB Q8_0 table.  The pages are then resident
            // and mlock only pins them.
            constexpr uintptr_t kPiece = 64ull << 20;
            const uintptr_t pieces = (a1 - a0 + kPiece - 1) / kPiece;
            const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
            std::atomic<uintptr_t> next{0};
            auto touch = [&] {
                ple_unpin_worker_thread();
                volatile uint8_t sink = 0;
                for (uintptr_t i; (i = next.fetch_add(1)) < pieces;)
                    for (uintptr_t p = a0 + i * kPiece, e = std::min(a1, p + kPiece); p < e; p += page)
                        sink = sink + *(const volatile uint8_t*) p;
                (void) sink;
            };
            std::vector<std::thread> pool;
            for (unsigned t = 0; t < threads; ++t) pool.emplace_back(touch);
            for (auto& t : pool) t.join();
        }
        // #4671: a systemd service without LimitMEMLOCK may lock 8 MiB (soft and hard), a login shell far more.  Raise the soft limit
        // to what the hard limit allows first (no privilege needed); if the table still does not fit, say what to set.
        struct rlimit rl {};
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (uint64_t) rl.rlim_cur < a1 - a0 &&
            rl.rlim_max > rl.rlim_cur) {
            const rlim_t room = (rlim_t) (a1 - a0) + ((rlim_t) 1 << 30);
            const rlim_t want = rl.rlim_max == RLIM_INFINITY ? room : std::min<rlim_t>(rl.rlim_max, room);
            struct rlimit up = rl;
            up.rlim_cur = want;
            if (setrlimit(RLIMIT_MEMLOCK, &up) == 0)
                std::fprintf(stderr, "slenderengine: the memory this program may lock was %llu MiB; raised to %llu MiB for the PLE table\n",
                             (unsigned long long) (rl.rlim_cur >> 20), (unsigned long long) (want >> 20));
        }
        if (mlock((const void*) a0, a1 - a0) == 0) {
            impl_->locked = true;
        } else {
            const int why = errno;
            struct rlimit now {};
            if (getrlimit(RLIMIT_MEMLOCK, &now) == 0 && now.rlim_cur != RLIM_INFINITY && (uint64_t) now.rlim_cur < a1 - a0)
                std::fprintf(stderr, "slenderengine: the PLE table (%.1f GiB) was not locked in RAM: this program may lock only %.1f GiB "
                                     "(RLIMIT_MEMLOCK). It still works, with the table's pages faulted in but reclaimable; the lock was measured "
                                     "up to 6%% faster in decode (#4671). In a systemd service set LimitMEMLOCK=infinity, elsewhere run `ulimit -l unlimited`\n",
                             (double) (a1 - a0) / (1ull << 30), (double) now.rlim_cur / (1ull << 30));
            else
                std::fprintf(stderr, "slenderengine: PLE table mlock failed (%s; raise `ulimit -l`): its pages stay faulted in "
                                     "but may be reclaimed\n", std::strerror(why));
        }
#endif
    }
    impl_->mode = effective_mode;
    return true;
}

void PleTable::wait_prefetches() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->n_prefetch == 0) return;
    std::string dummy;
    for (size_t i = 0; i < impl_->n_prefetch; ++i) (void) impl_->reader.collect(impl_->prefetch_tickets[i], dummy);
    impl_->n_prefetch = 0;
}

void PleTable::prefetch_rows(const uint32_t* rows16) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        for (size_t i = 0; i < impl_->n_prefetch; ++i)
            if (std::memcmp(impl_->prefetch_keys[i], rows16, sizeof(uint32_t) * PLE_N_HEADS) == 0) return;
        if (impl_->n_prefetch >= Impl::kMaxPrefetch) wait_prefetches();
        const size_t slot = impl_->n_prefetch++;
        std::memcpy(impl_->prefetch_keys[slot], rows16, sizeof(uint32_t) * PLE_N_HEADS);
        impl_->prefetch_tickets[slot] = impl_->reader.issue(impl_->prefetch_keys[slot], PLE_N_HEADS, impl_->prefetch_raw[slot]);
        return;
    }
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
        std::memcpy(impl_->last_hint_rows, rows16, sizeof(uint32_t) * PLE_N_HEADS);
        impl_->last_hint_valid = true;
    }
}

void PleTable::close() {
    wait_prefetches();
    impl_->reader.close();
    impl_->gather_pool.shutdown();
    impl_->hint_pages.clear();
    impl_->hint_tmp.clear();
    impl_->pending = false;
    impl_->locked = false;   // the unmap below releases the lock
    impl_->last_hint_valid = false;
    impl_->mode = PleIo::Mmap;
#if !defined(_WIN32)
    if (impl_->shm_base != nullptr) {
        ::munmap(impl_->shm_base, (size_t) impl_->shm_map_bytes);
        impl_->shm_base = nullptr;
        impl_->shm_map_bytes = 0;
    }
    if (impl_->huge_base != nullptr) {
        ::munmap(impl_->huge_base, (size_t) impl_->huge_map_bytes);
        impl_->huge_base = nullptr;
        impl_->huge_map_bytes = 0;
    }
#else
    if (impl_->huge_base != nullptr) {
        (void) VirtualFree(impl_->huge_base, 0, MEM_RELEASE);
        impl_->huge_base = nullptr;
        impl_->huge_map_bytes = 0;
    }
#endif
    impl_->huge_backed = false;
    impl_->shm_path.clear();
    delete impl_->file;
    impl_->file = nullptr;
    impl_->data = nullptr;
    impl_->n_rows = 0;
    impl_->head_dim = PLE_HEAD_DIM;
    impl_->rb = PLE_ROW_BYTES;
    impl_->fmt = &ple_format_info(PleFormat::IQ4_NL);
    impl_->scale = 1.0f;
    impl_->bytes_read = 0;
}

bool PleTable::is_open() const { return impl_->data != nullptr || impl_->reader.is_open(); }
bool PleTable::locked() const { return impl_->locked; }
bool PleTable::hugepage_backed() const { return impl_->huge_backed; }
bool PleTable::unlock() {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->locked || impl_->data == nullptr) return false;
#if defined(_WIN32)
    if (impl_->huge_backed) return false;   // MEM_LARGE_PAGES allocations stay locked until VirtualFree
#endif
    const uint64_t unlock_bytes = impl_->huge_backed ? impl_->huge_map_bytes : (impl_->n_rows * (uint64_t) impl_->rb);
    slender::platform::unlock_resident((void*) impl_->data, unlock_bytes);
    impl_->locked = false;
    return true;
}
const char* PleTable::format() const { return impl_->fmt->name; }
PleFormat PleTable::format_id() const { return impl_->fmt->id; }
float PleTable::scale() const { return impl_->scale; }
const uint8_t* PleTable::raw_data() const { return impl_->data; }
const std::string& PleTable::shm_path() const { return impl_->shm_path; }
PleIo PleTable::mode() const { return impl_->mode; }
uint64_t PleTable::rows() const { return impl_->n_rows; }
int PleTable::head_dim() const { return impl_->head_dim; }
int PleTable::n_embd() const { return impl_->head_dim * PLE_N_HEADS; }
uint32_t PleTable::row_bytes() const { return impl_->rb; }
uint64_t PleTable::table_bytes() const { return impl_->n_rows * (uint64_t) impl_->rb; }
uint64_t PleTable::bytes_read() const { return impl_->bytes_read; }

void PleTable::read_row(uint32_t row, float* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->mode == PleIo::Direct && impl_->reader.is_open()) {
        uint8_t raw[kPleRowBytesBufMax];
        std::string err;
        const auto t = impl_->reader.issue(&row, 1, raw);
        if (!impl_->reader.collect(t, err)) {
            std::memset(out, 0, (size_t) impl_->head_dim * sizeof(float));
            return;
        }
        impl_->decode(raw, out);
        if (Impl::check_on()) impl_->check_row("read_row", row, raw, out);
        impl_->bytes_read += impl_->rb;
        return;
    }
    if (impl_->data == nullptr || row >= impl_->n_rows) {
        std::memset(out, 0, (size_t) impl_->head_dim * sizeof(float));
        return;
    }
    impl_->decode(impl_->data + (size_t) row * impl_->rb, out);
    impl_->bytes_read += impl_->rb;
}

bool PleTable::issue(const uint32_t* rows16) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    wait_prefetches();
    std::memcpy(impl_->rows, rows16, sizeof impl_->rows);
    if (impl_->mode == PleIo::Direct) {
        if (impl_->pending) return false;              // one token in flight per table
        impl_->ticket = impl_->reader.issue(impl_->rows, PLE_N_HEADS, impl_->raw);
        impl_->pending = true;
        return true;
    }
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
    impl_->pending = true;
    return true;
}

bool PleTable::collect(float* out, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (!impl_->pending) { err = "PleTable::collect without issue"; return false; }
    impl_->pending = false;
    const size_t hd = (size_t) impl_->head_dim;
    if (impl_->mode == PleIo::Direct) {
        if (!impl_->reader.collect(impl_->ticket, err)) return false;
        for (int h = 0; h < PLE_N_HEADS; ++h)
            impl_->decode(impl_->raw + (size_t) h * impl_->rb, out + (size_t) h * hd);
        if (Impl::check_on())
            for (int h = 0; h < PLE_N_HEADS; ++h)
                impl_->check_row("collect", impl_->rows[h], impl_->raw + (size_t) h * impl_->rb, out + (size_t) h * hd);
        impl_->bytes_read += (uint64_t) PLE_N_HEADS * impl_->rb;
        return true;
    }
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(impl_->rows[h], out + (size_t) h * hd);
    return true;
}

bool PleTable::gather_batch(const uint32_t* rows, size_t n_tokens, float* out, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->pending) { err = "PleTable::gather_batch while a token is in flight"; return false; }
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const size_t hd = (size_t) impl_->head_dim;
    if (impl_->mode == PleIo::Direct) {
        if (impl_->n_prefetch > 0) {
            // Wait for all pending prefetches, reuse every matching row_id directly from prefetch_raw,
            // and issue PleReader ONLY for the missing subset of rows (critical for --lookup-chain).
            const size_t np = impl_->n_prefetch;
            bool slot_ok[Impl::kMaxPrefetch] = {};
            bool all_ok = true;
            std::string pf_err;
            for (size_t s = 0; s < np; ++s) {
                std::string ignored;
                slot_ok[s] = impl_->reader.collect(impl_->prefetch_tickets[s], all_ok ? pf_err : ignored);
                if (!slot_ok[s]) all_ok = false;   // retain the first error, but drain every output buffer
            }
            impl_->n_prefetch = 0;
            if (n == 0) {
                if (!all_ok) { err = pf_err; return false; }
                return true;
            }
            if (np == 1 && n_tokens == 1 && slot_ok[0] &&
                std::memcmp(impl_->prefetch_keys[0], rows, sizeof(uint32_t) * PLE_N_HEADS) == 0) {
                for (size_t h = 0; h < (size_t) PLE_N_HEADS; ++h) {
                    const uint8_t* src = impl_->prefetch_raw[0] + h * impl_->rb;
                    impl_->decode(src, out + h * hd);
                    if (Impl::check_on())
                        impl_->check_row("gather_batch (prefetched)", rows[h], src, out + h * hd);
                }
                impl_->bytes_read += (uint64_t) n * impl_->rb;
                return true;
            }
            constexpr size_t kTab = 1024;
            static_assert((kTab & (kTab - 1)) == 0 && kTab >= 4 * Impl::kMaxPrefetch * PLE_N_HEADS, "prefetch hash table too small");
            uint32_t tab_key[kTab];
            int16_t tab_val[kTab];
            std::fill_n(tab_val, kTab, (int16_t) -1);
            size_t n_avail = 0;
            for (size_t s = 0; s < np; ++s) {
                if (!slot_ok[s]) continue;
                for (int h = 0; h < PLE_N_HEADS; ++h) {
                    const uint32_t row = impl_->prefetch_keys[s][h];
                    size_t pos = ((size_t) row * 2654435761u) & (kTab - 1);
                    while (tab_val[pos] >= 0 && tab_key[pos] != row) pos = (pos + 1) & (kTab - 1);
                    if (tab_val[pos] < 0) {
                        tab_key[pos] = row;
                        tab_val[pos] = (int16_t) (s * (size_t) PLE_N_HEADS + (size_t) h);
                        ++n_avail;
                    }
                }
            }
            std::vector<uint32_t> miss_rows;
            std::vector<size_t> miss_idx;
            if (n_avail > 0) {
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t row = rows[i];
                    size_t pos = ((size_t) row * 2654435761u) & (kTab - 1);
                    int16_t found = -1;
                    while (tab_val[pos] >= 0) {
                        if (tab_key[pos] == row) { found = tab_val[pos]; break; }
                        pos = (pos + 1) & (kTab - 1);
                    }
                    if (found >= 0) {
                        const size_t s = (size_t) found / (size_t) PLE_N_HEADS;
                        const size_t h = (size_t) found % (size_t) PLE_N_HEADS;
                        const uint8_t* src = impl_->prefetch_raw[s] + h * impl_->rb;
                        impl_->decode(src, out + i * hd);
                        if (Impl::check_on())
                            impl_->check_row("gather_batch (prefetched)", row, src, out + i * hd);
                    } else {
                        miss_rows.push_back(row);
                        miss_idx.push_back(i);
                    }
                }
            } else {
                miss_rows.assign(rows, rows + n);
                miss_idx.resize(n);
                for (size_t i = 0; i < n; ++i) miss_idx[i] = i;
            }
            if (!miss_rows.empty()) {
                std::vector<uint8_t> raw(miss_rows.size() * impl_->rb);
                const auto ticket = impl_->reader.issue(miss_rows.data(), miss_rows.size(), raw.data());
                if (!impl_->reader.collect(ticket, err)) return false;
                for (size_t m = 0; m < miss_rows.size(); ++m) {
                    const size_t i = miss_idx[m];
                    const uint8_t* src = raw.data() + m * impl_->rb;
                    impl_->decode(src, out + i * hd);
                    if (Impl::check_on()) impl_->check_row("gather_batch", miss_rows[m], src, out + i * hd);
                }
            }
            impl_->bytes_read += (uint64_t) n * impl_->rb;
            return true;
        }
        if (n == 0) return true;
        std::vector<uint8_t> raw(n * impl_->rb);
        const auto ticket = impl_->reader.issue(rows, n, raw.data());
        if (!impl_->reader.collect(ticket, err)) return false;
        for (size_t i = 0; i < n; ++i) {
            impl_->decode(raw.data() + i * impl_->rb, out + i * hd);
            if (Impl::check_on()) impl_->check_row("gather_batch", rows[i], raw.data() + i * impl_->rb, out + i * hd);
        }
        impl_->bytes_read += (uint64_t) n * impl_->rb;
        return true;
    }
    wait_prefetches();
    const bool skip_hint = impl_->locked ||
                           (n_tokens == 1 && impl_->last_hint_valid &&
                            std::memcmp(impl_->last_hint_rows, rows, sizeof(uint32_t) * PLE_N_HEADS) == 0);
    impl_->last_hint_valid = false;
    const uint8_t* const data = impl_->data;
    const uint64_t n_rows = impl_->n_rows;
    const size_t rb = (size_t) impl_->rb;
    if (n == 0) return true;
    if (data == nullptr) {
        std::memset(out, 0, n * hd * sizeof(float));
        return true;
    }
    // #1984 #1971: a mapped table that is not in the file cache served this loop as serial demand faults.
    // For large prefill chunks (n >= 256) on unlocked mmap, sort & deduplicate unique 4 KiB page indices across
    // the entire chunk in ascending LBA order and coalesce contiguous runs up to 32 KiB into single hints, then
    // decode in parallel spawning worker threads once across the whole chunk.
    if (!skip_hint && g_ple_prefetch) {
        if (n >= 256) {
            hint_sorted_pages(data, n_rows, rb, rows, n, impl_->hint_pages, impl_->hint_tmp);
        } else {
#if defined(_WIN32)
            WIN32_MEMORY_RANGE_ENTRY ranges[256];
            ULONG_PTR k = 0;
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= n_rows) continue;
                ranges[k].VirtualAddress = (PVOID) (data + (size_t) rows[i] * rb);
                ranges[k].NumberOfBytes = rb;
                ++k;
            }
            if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
#else
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= n_rows) continue;
                const uintptr_t r0 = (uintptr_t) (data + (size_t) rows[i] * rb);
                const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
                (void) madvise((void*) p0, (size_t) (r0 + rb - p0), MADV_WILLNEED);
            }
#endif
        }
    }
    auto decode_range = [&](size_t lo, size_t hi) -> uint64_t {
        constexpr size_t kPfAhead = 8;
        uint64_t read_cnt = 0;
        for (size_t i = lo; i < hi; ++i) {
            if (i + kPfAhead < hi) {
                const uint32_t pr = rows[i + kPfAhead];
                if (pr < n_rows) {
                    const char* psrc = reinterpret_cast<const char*>(data + (size_t) pr * rb);
                    ple_prefetch_t0(psrc);
                    if (rb > 64u) ple_prefetch_t0(psrc + rb - 1u);
                    if (rb > 128u) ple_prefetch_t0(psrc + 64u);
                }
            }
            const uint32_t r = rows[i];
            if (r >= n_rows) {
                std::memset(out + i * hd, 0, hd * sizeof(float));
            } else {
                impl_->decode(data + (size_t) r * rb, out + i * hd);
                ++read_cnt;
            }
        }
        return read_cnt;
    };
    if (n < 256) {
        const uint64_t read_cnt = decode_range(0, n);
        impl_->bytes_read += read_cnt * (uint64_t) rb;
        return true;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned max_thr = std::clamp(hw > 0 ? hw / 2u : 1u, 1u, 15u);
    const unsigned use_thr = std::min<unsigned>(max_thr, (unsigned) ((n + 1023u) / 1024u));
    if (use_thr <= 1u) {
        const uint64_t read_cnt = decode_range(0, n);
        impl_->bytes_read += read_cnt * (uint64_t) rb;
        return true;
    }
    uint64_t counts[16] = {};
    struct DecodeCtx {
        const PleTable::Impl* impl;
        const uint8_t* data;
        uint64_t n_rows;
        size_t rb;
        size_t hd;
        const uint32_t* rows;
        size_t n;
        float* out;
        uint64_t* counts;
    } dctx{impl_, data, n_rows, rb, hd, rows, n, out, counts};
    impl_->gather_pool.run(
        use_thr, max_thr,
        [](void* p, unsigned tid, unsigned n_thr) {
            constexpr size_t kPfAhead = 8;
            const auto& c = *static_cast<const DecodeCtx*>(p);
            const size_t w0 = (c.n * tid) / n_thr;
            const size_t w1 = (c.n * (tid + 1u)) / n_thr;
            uint64_t read_cnt = 0;
            for (size_t i = w0; i < w1; ++i) {
                if (i + kPfAhead < w1) {
                    const uint32_t pr = c.rows[i + kPfAhead];
                    if (pr < c.n_rows) {
                        const char* psrc = reinterpret_cast<const char*>(c.data + (size_t) pr * c.rb);
                        ple_prefetch_t0(psrc);
                        if (c.rb > 64u) ple_prefetch_t0(psrc + c.rb - 1u);
                        if (c.rb > 128u) ple_prefetch_t0(psrc + 64u);
                    }
                }
                const uint32_t r = c.rows[i];
                if (r >= c.n_rows) {
                    std::memset(c.out + i * c.hd, 0, c.hd * sizeof(float));
                } else {
                    c.impl->decode(c.data + (size_t) r * c.rb, c.out + i * c.hd);
                    ++read_cnt;
                }
            }
            c.counts[tid] = read_cnt;
        },
        &dctx);
    uint64_t total_read = 0;
    for (unsigned tid = 0; tid < 16u; ++tid) total_read += counts[tid];
    impl_->bytes_read += total_read * (uint64_t) rb;
    return true;
}

bool PleTable::gather_raw_iq4nl(const uint32_t* rows, size_t n_tokens, uint8_t* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    const uint32_t want_rb = row_bytes_for(PleFormat::IQ4_NL, impl_->head_dim);
    if (impl_->data == nullptr || impl_->fmt->id != PleFormat::IQ4_NL || want_rb == 0 || impl_->rb != want_rb) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const size_t rb = (size_t) impl_->rb;
    const int n_blk = impl_->head_dim / 32;
    for (size_t i = 0; i < n; ++i) {
        uint8_t* o = out + i * rb;
        if (rows[i] >= impl_->n_rows) {
            // a row past the table reads as +0.0f (read_row): scale 0 and code 8 (value +1) in every nibble decode to +0.0f
            // on the device, where all-zero bytes would decode to -0.0f (scale 0 times code 0's value -127)
            for (int b = 0; b < n_blk; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        } else std::memcpy(o, impl_->data + (size_t) rows[i] * rb, rb);
    }
    impl_->bytes_read += (uint64_t) n * rb;
    return true;
}

bool PleTable::gather_raw_batch(const uint32_t* rows, size_t n_tokens, uint8_t* out, std::string& err) {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);
    if (impl_->pending) { err = "PleTable::gather_raw_batch while a token is in flight"; return false; }
    const PleFormat fid = impl_->fmt->id;
    if (fid != PleFormat::IQ4_NL && fid != PleFormat::Q8_0 && fid != PleFormat::Q5_0) return false;
    const uint32_t want_rb = row_bytes_for(fid, impl_->head_dim);
    if (want_rb == 0 || impl_->rb != want_rb) return false;
    const size_t n = n_tokens * (size_t) PLE_N_HEADS;
    const size_t rb = (size_t) impl_->rb;
    const int n_blk = impl_->head_dim / 32;
    auto fill_oob = [&](uint8_t* o) {
        if (fid == PleFormat::IQ4_NL) {
            for (int b = 0; b < n_blk; ++b) {
                uint8_t* blk = o + (size_t) b * 18;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0x88, 16);
            }
        } else if (fid == PleFormat::Q5_0) {
            for (int b = 0; b < n_blk; ++b) {
                uint8_t* blk = o + (size_t) b * 22;
                std::memset(blk, 0, 2);
                std::memset(blk + 2, 0xFF, 4);   // hi1=1, low4=0 -> val=16-16=0 -> +0.0f
                std::memset(blk + 6, 0, 16);
            }
        } else {
            std::memset(o, 0, rb);
        }
    };
    if (impl_->mode == PleIo::Direct) {
        wait_prefetches();
        if (n == 0) return true;
        const auto ticket = impl_->reader.issue(rows, n, out);
        if (!impl_->reader.collect(ticket, err)) return false;
        if (fid != PleFormat::Q8_0) {
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= impl_->n_rows) fill_oob(out + i * rb);
            }
        }
        impl_->bytes_read += (uint64_t) n * rb;
        return true;
    }
    if (impl_->data == nullptr) return false;
    wait_prefetches();
    const uint8_t* data = impl_->data;
    const uint64_t n_rows = impl_->n_rows;
    auto copy_range = [&](size_t lo, size_t hi) {
        constexpr size_t kPfAhead = 8;
        for (size_t i = lo; i < hi; ++i) {
            if (i + kPfAhead < hi) {
                const uint32_t pr = rows[i + kPfAhead];
                if (pr < n_rows) {
                    const char* psrc = reinterpret_cast<const char*>(data + (size_t) pr * rb);
                    ple_prefetch_t0(psrc);
                    if (rb > 64u) ple_prefetch_t0(psrc + rb - 1u);
                    if (rb > 128u) ple_prefetch_t0(psrc + 64u);
                }
            }
            uint8_t* o = out + i * rb;
            const uint32_t r = rows[i];
            if (r >= n_rows) {
                fill_oob(o);
            } else {
                const uint8_t* src = data + (size_t) r * rb;
                if (rb == 72u) {
                    std::memcpy(o, src, 72u);
                } else if (rb == 90u) {
                    std::memcpy(o, src, 90u);
                } else if (rb == 88u) {
                    std::memcpy(o, src, 88u);
                } else if (rb == 136u) {
                    std::memcpy(o, src, 136u);
                } else {
                    std::memcpy(o, src, rb);
                }
            }
        }
    };
    using CopyRangeFn = std::remove_reference_t<decltype(copy_range)>;
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned max_thr = std::clamp(hw > 0 ? hw / 2u : 1u, 1u, 15u);
    auto run_parallel = [&](size_t lo, size_t hi) {
        const size_t cnt = hi - lo;
        const unsigned use_thr = std::min<unsigned>(max_thr, (unsigned) ((cnt + 1023u) / 1024u));
        if (use_thr <= 1u) {
            copy_range(lo, hi);
            return;
        }
        struct CopyCtx {
            CopyRangeFn* fn;
            size_t lo;
            size_t cnt;
        } cctx{&copy_range, lo, cnt};
        impl_->gather_pool.run(
            use_thr, max_thr,
            [](void* p, unsigned tid, unsigned n_thr) {
                const auto& c = *static_cast<const CopyCtx*>(p);
                const size_t w0 = c.lo + (c.cnt * tid) / n_thr;
                const size_t w1 = c.lo + (c.cnt * (tid + 1u)) / n_thr;
                (*c.fn)(w0, w1);
            },
            &cctx);
    };
    if (impl_->locked) {
        run_parallel(0, n);
        impl_->bytes_read += (uint64_t) n * rb;
        return true;
    }
    // Cold mapped PLE pages: for large prefill chunks (n >= 256), deduplicate & sort unique 4 KiB page indices
    // across the entire chunk in ascending LBA order and coalesce contiguous runs up to 32 KiB into single OS
    // read-ahead hints, then fan out copies across the persistent worker pool spanning the whole chunk.
    if (g_ple_prefetch && n > 0) {
        if (n >= 256) {
            hint_sorted_pages(data, n_rows, rb, rows, n, impl_->hint_pages, impl_->hint_tmp);
        } else {
#if defined(_WIN32)
            WIN32_MEMORY_RANGE_ENTRY ranges[256];
            ULONG_PTR k = 0;
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= n_rows) continue;
                ranges[k].VirtualAddress = (PVOID) (data + (size_t) rows[i] * rb);
                ranges[k].NumberOfBytes = rb;
                ++k;
            }
            if (k > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), k, ranges, 0);
#else
            for (size_t i = 0; i < n; ++i) {
                if (rows[i] >= n_rows) continue;
                const uintptr_t r0 = (uintptr_t) (data + (size_t) rows[i] * rb);
                const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
                (void) madvise((void*) p0, (size_t) (r0 + rb - p0), MADV_WILLNEED);
            }
#endif
        }
    }
    run_parallel(0, n);
    impl_->bytes_read += (uint64_t) n * rb;
    return true;
}

void PleTable::set_injected_delay_us(double us) { impl_->reader.set_injected_delay_us(us); }

std::string PleTable::io_report() const {
    if (impl_->mode != PleIo::Direct || !impl_->reader.is_open()) return {};
    const slender::ngram::ReaderStats s = impl_->reader.snapshot();
    char buf[400];
    int n = std::snprintf(buf, sizeof buf,
                  "ple io: %llu rows, %.1f%% row-cache hits, %llu SSD reads (%.1f MB), read p50 %.0f us p99 %.0f us, "
                  "blocked %.3f ms total (submit %.3f ms), cache %llu/%llu rows",
                  (unsigned long long) s.requests, s.requests ? 100.0 * (double) s.cache_hits / (double) s.requests : 0.0,
                  (unsigned long long) s.reads, (double) s.bytes / 1e6, s.percentile(0.5), s.percentile(0.99),
                  s.wait_us / 1000.0, s.submit_us / 1000.0, (unsigned long long) impl_->reader.cache_size(),
                  (unsigned long long) impl_->reader.cache_capacity());
    if (s.keepalive_reads > 0 && n > 0 && n < (int) sizeof buf)
        std::snprintf(buf + n, sizeof buf - (size_t) n, ", SSD kept awake by %llu reads (slowest %.1f ms)",
                      (unsigned long long) s.keepalive_reads, s.keepalive_us_max / 1000.0);
    return buf;
}

void PleTable::gather(const uint32_t* rows16, float* out) const {
    std::lock_guard<std::recursive_mutex> lk(impl_->mu);   // issue + collect as one
    if (impl_->mode == PleIo::Direct) {
        // `gather` stays const for its existing callers; the reader's state is the table's I/O state.
        PleTable* self = const_cast<PleTable*>(this);
        std::string err;
        if (!self->issue(rows16) || !self->collect(out, err)) {
            std::fprintf(stderr, "PleTable::gather: %s\n", err.empty() ? "a token is already in flight" : err.c_str());
            std::memset(out, 0, (size_t) (PLE_N_HEADS * impl_->head_dim) * sizeof(float));
        }
        return;
    }
    // ================================ SIXTEEN SERIAL PAGE FAULTS, MEASURED ================================
    //
    // **THIS COST 2.10-2.61 ms PER TOKEN AND HAD NEVER BEEN IN THE PLAN'S BUDGET AT ALL.**  The round-309
    // `token host phases` line put it second behind the layer loop among avoidable terms, and the arithmetic
    // says why: the table is 320,001,536 rows of `PLE_ROW_BYTES` = 90 B in a 26.8 GB mapping, so the sixteen
    // rows a token needs are 1,440 B - **0.5 MB/s**.  That is not bandwidth, it is latency: sixteen reads into
    // sixteen different 4 KB pages scattered across 26.8 GB, taken ONE AT A TIME, and on this machine the PLE
    // shard is 26.8 GB against 63 GB of RAM that the 31.6 GB expert arena is also competing for, so they are
    // not in the OS cache.  Sixteen serial NVMe reads at ~150 us is 2.4 ms, which is the measurement.
    //
    // `PrefetchVirtualMemory` issues all sixteen in ONE call and lets them complete in parallel.  It is a hint
    // and cannot change the answer - a range it does not fetch is simply faulted in by the read that follows -
    // so the only risk is that it does nothing.
    if (impl_->data != nullptr && g_ple_prefetch && !impl_->locked) {
#if defined(_WIN32)
        WIN32_MEMORY_RANGE_ENTRY ranges[PLE_N_HEADS];
        ULONG_PTR n = 0;
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            ranges[n].VirtualAddress = (PVOID) (impl_->data + (size_t) rows16[h] * impl_->rb);
            ranges[n].NumberOfBytes = impl_->rb;
            ++n;
        }
        if (n > 0) (void) PrefetchVirtualMemory(GetCurrentProcess(), n, ranges, 0);
#else
        for (int h = 0; h < PLE_N_HEADS; ++h) {
            // Out-of-range rows are handled by `read_row` as zeros and have no address to prefetch.
            if (rows16[h] >= impl_->n_rows) continue;
            const uintptr_t r0 = (uintptr_t) (impl_->data + (size_t) rows16[h] * impl_->rb);
            const uintptr_t p0 = r0 & ~(uintptr_t) 4095;
            (void) madvise((void*) p0, (size_t) (r0 + impl_->rb - p0), MADV_WILLNEED);
        }
#endif
    }
    // HEAD-SLOWEST, which is what `ggml_get_rows` does and what the source's own comment says: head h's 160
    // values occupy [h*160, (h+1)*160).  A head-fastest layout would put element (d, h) at d*16 + h and needs
    // a real transpose - a reshape of the same flat buffer compares equal and would make the check vacuous.
    for (int h = 0; h < PLE_N_HEADS; ++h) read_row(rows16[h], out + (size_t) h * impl_->head_dim);
}

}  // namespace slender::kernels

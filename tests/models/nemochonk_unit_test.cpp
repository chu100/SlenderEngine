// tests/models/nemochonk_unit_test.cpp - NemoChonk/MistralLarge5 unit checks.
//
// Most checks are CPU-only (config, weight map, MXFP4/MXFP8 codecs, expert bank, CLI parsing, DirectFile errors).
// The dual-SSD pager checks open the pager on a tiny synthetic bank, which needs a CUDA device for cudaMalloc /
// cudaHostRegister / cudaMemcpy; they use only a couple of hundred KB of VRAM and pinned host RAM.
#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_expert_bank.hpp"
#include "models/nemochonk/nc_forward.hpp"
#include "models/nemochonk/nc_kernels.hpp"
#include "models/nemochonk/nc_pager.hpp"
#include "models/nemochonk/nc_weights.hpp"
#include "slender/artifact/native_probe.hpp"
#include "slender/models/nemochonk.hpp"
#include "slender/platform/direct_file.hpp"
#include "slender/runtime/registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace {

using slender::nemochonk::BlockDesc;
using slender::nemochonk::FfnKind;
using slender::nemochonk::MixerKind;
using slender::nemochonk::NcExpertLayout;
using slender::nemochonk::NcExpertPager;
using slender::nemochonk::NcOpenOptions;
using slender::nemochonk::NemochonkConfig;
using slender::nemochonk::WeightScope;
using slender::nemochonk::WeightTarget;

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

bool near(float a, float b, float tol = 1e-6f) {
    return std::fabs(a - b) <= tol * std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
}

std::filesystem::path find_work_dir(const char* argv0) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::absolute(argv0, ec).parent_path();
    for (int i = 0; i < 8 && !p.empty(); ++i) {
        if (std::filesystem::exists(p / "params.json", ec) &&
            std::filesystem::exists(p / "consolidated.safetensors.index.json", ec))
            return p;
        const std::filesystem::path parent = p.parent_path();
        if (parent == p) break;
        p = parent;
    }
    return {};
}

void write_text(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    check((bool) out, "test fixture file opens");
    out << text;
    check((bool) out, "test fixture file writes");
}

uint16_t bf16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (uint16_t) (bits >> 16);
}

bool near_d(double a, double b) { return std::fabs(a - b) <= 1e-9; }

bool write_bytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
    return (bool) out;
}

// Finds a "key value" field in an error message, accepting a space, '=' or ':' between key and value and requiring
// the value to be a complete token (not a prefix of a longer number).  Used to assert the exact offset/length/
// alignment values without pinning the surrounding punctuation.
bool has_error_field(const std::string& err, const char* key, const std::string& value) {
    const std::string k(key);
    const size_t pos = err.find(k);
    if (pos == std::string::npos) return false;
    size_t at = pos + k.size();
    while (at < err.size() && (err[at] == ' ' || err[at] == '=' || err[at] == ':')) ++at;
    if (err.compare(at, value.size(), value) != 0) return false;
    const size_t after = at + value.size();
    return after >= err.size() || err[after] < '0' || err[after] > '9';
}

// Runs nc_parse_args on a full argv (element 0 is the program name), clearing `err` first.
bool parse_cli(const std::vector<std::string>& args, NcOpenOptions& opts, std::string& err) {
    std::vector<char*> ptrs;
    ptrs.reserve(args.size());
    for (const std::string& s : args) ptrs.push_back(const_cast<char*>(s.c_str()));
    err.clear();
    return slender::nemochonk::nc_parse_args((int) ptrs.size(), ptrs.data(), opts, err);
}

void test_config(const std::filesystem::path& work) {
    const std::string minimal =
        "{\"hybrid_layer_pattern\":\"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-\",\"gdp\":{}}";
    NemochonkConfig cfg;
    std::string err;
    check(slender::nemochonk::parse_nemochonk_params(minimal, cfg, err), "minimal params.json parses");
    check(cfg.blocks.size() == 40, "minimal pattern yields 40 blocks");
    check(cfg.n_gdp_blocks == 32 && cfg.n_sparse_blocks == 8 && cfg.n_dense_blocks == 4 && cfg.n_moe_blocks == 28 &&
              cfg.n_mixer_only == 8,
          "minimal pattern counts");

    NemochonkConfig real;
    const std::filesystem::path params = work / "params.json";
    check(slender::nemochonk::load_nemochonk_params(params.string(), real, err), "real params.json parses");
    check(real.blocks.size() == 40, "real pattern yields 40 blocks");
    check(real.n_gdp_blocks == 32 && real.n_sparse_blocks == 8 && real.n_dense_blocks == 4 && real.n_moe_blocks == 28 &&
              real.n_mixer_only == 8,
          "real pattern counts");
    check(real.hidden_size == 3072 && real.num_q_heads == 16 && real.num_kv_heads == 1 && real.head_dim == 256 &&
              real.dense_ffn_dim == 12288 && real.num_experts == 512 && real.top_k == 10 &&
              real.expert_latent_dim == 768 && real.expert_hidden_dim == 4096 && near(real.routed_scale, 3.16f) &&
              real.num_residual_streams == 3 && near(real.max_forget, 0.1f) && real.gdp_heads == 24 &&
              real.gdp_qk_head_dim == 128 && real.gdp_v_head_dim == 64 && real.gdp_conv_kernel == 4 &&
              real.gdp_householder == 3 && real.dsa_topk == 2048 && real.dsa_indexer_heads == 4 &&
              real.dsa_head_dim == 128 && near(real.dsa_norm_eps, 1e-6f) && near(real.clamp_scale, 16.0f) &&
              real.vocab_size == 262144 && real.eos_id == 2,
          "verified geometry constants");
    check(real.pattern == cfg.pattern, "real and minimal patterns match");

    static const int kSparseBlocks[] = {3, 7, 12, 17, 22, 27, 32, 36};
    static const int kDenseBlocks[] = {0, 1, 38, 39};
    static const int kMixerOnlyBlocks[] = {2, 6, 11, 16, 21, 26, 31, 35};
    int sparse = 0, dense = 0, mixer_only = 0, moe = 0, indexer = 0;
    for (const BlockDesc& b : real.blocks) {
        if (b.mixer == MixerKind::SparseMqa) {
            check(sparse < 8 && b.index == kSparseBlocks[sparse], "sparse block position");
            check(b.has_indexer, "sparse block has its indexer");
            ++indexer;
            ++sparse;
        }
        if (b.ffn == FfnKind::Dense) {
            check(dense < 4 && b.index == kDenseBlocks[dense], "dense block position");
            ++dense;
        }
        if (b.ffn == FfnKind::Moe) ++moe;
        if (b.is_mixer_only()) {
            check(mixer_only < 8 && b.index == kMixerOnlyBlocks[mixer_only], "mixer-only block position");
            ++mixer_only;
        }
    }
    check(sparse == 8 && dense == 4 && moe == 28 && mixer_only == 8 && indexer == 8, "exact block categories");
    check(real.sublayer_to_block[0] == 0 && real.sublayer_to_block[1] == 0 && real.sublayer_to_block[4] == 2 &&
              real.sublayer_to_block[5] == 3 && real.sublayer_to_block[6] == 3 && real.sublayer_to_block[7] == 4 &&
              real.sublayer_to_block[8] == 4 && real.sublayer_to_block[69] == 38 && real.sublayer_to_block[71] == 39,
          "sublayer -> block map examples");
    // The map is complete: 72 sublayers, each in 0..39, monotonically assigned.
    int last = 0;
    for (int i = 0; i < 72; ++i) {
        const int b = real.sublayer_to_block[(size_t) i];
        check(b >= last && b < 40, "each sublayer maps to its owning block");
        last = b;
    }
}

void test_weight_map(const NemochonkConfig& cfg) {
    WeightTarget t = slender::nemochonk::map_weight_name(cfg, "layers.1.ffn.ffn.w1.weight");
    check(t.scope == WeightScope::Block && t.block == 0 && t.key == "ffn.ffn.w1.weight",
          "dense FFN maps to block 0");
    t = slender::nemochonk::map_weight_name(cfg, "layers.1.ffn.ffn.w2.qscale_weight");
    check(t.scope == WeightScope::Block && t.block == 0 && t.key == "ffn.ffn.w2.qscale_weight",
          "dense qscale maps to block 0");
    t = slender::nemochonk::map_weight_name(cfg, "layers.7.experts.0.w1.weight");
    check(t.scope == WeightScope::Block && t.block == 4 && t.key == "experts.0.w1.weight",
          "MoE expert tensor maps to block 4");
    t = slender::nemochonk::map_weight_name(cfg, "layers.5.attention.indexer.wq_b.weight");
    check(t.scope == WeightScope::Block && t.block == 3 && t.key == "attention.indexer.wq_b.weight",
          "sparse indexer tensor maps to block 3");
    t = slender::nemochonk::map_weight_name(cfg, "layers.5.attention.wo.qscale_weight");
    check(t.scope == WeightScope::Block && t.block == 3 && t.key == "attention.wo.qscale_weight",
          "sparse attention qscale maps to block 3");
    t = slender::nemochonk::map_weight_name(cfg, "layers.12.attention.wq.weight");
    check(t.scope == WeightScope::Block && t.block == 7, "sparse block 7 maps from sublayer 12");
    t = slender::nemochonk::map_weight_name(cfg, "layers.64.experts.0.w2.weight_scale");
    check(t.scope == WeightScope::Block && t.block == 36, "block 36 MoE maps from sublayer 64");

    const char* skipped[] = {"vision_encoder.ln_pre.weight",
                             "patch_merger.merging_layer.weight",
                             "pre_mm_projector_norm.weight",
                             "vision_language_adapter.weight",
                             "mtp_layers.0.attention.wq.weight",
                             "mtp_linear.weight",
                             "mtp_norm.weight"};
    for (const char* name : skipped) {
        check(slender::nemochonk::map_weight_name(cfg, name).scope == WeightScope::Skip, "vision/MTP tensor is skipped");
        check(slender::nemochonk::is_skipped_weight_name(name), "skip predicate agrees");
    }
    const char* globals[] = {"tok_embeddings.weight", "norm.weight", "output.weight",
                             "wide_residual_readout.read_logit"};
    for (const char* name : globals) {
        t = slender::nemochonk::map_weight_name(cfg, name);
        check(t.scope == WeightScope::Global && t.block == -1 && t.key == name, "global tensor stays global");
    }
    check(slender::nemochonk::map_weight_name(cfg, "mystery.weight").scope == WeightScope::Skip,
          "an unknown tensor name is skipped");
}

void test_mxfp4() {
    static const float kExpected[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    uint8_t packed[16];
    for (int j = 0; j < 8; ++j) packed[j] = (uint8_t) ((2 * j) | ((2 * j + 1) << 4));
    uint8_t scales[1] = {127};
    float out[32];
    slender::nemochonk::decode_mxfp4_row(packed, scales, 32, out);
    for (int i = 0; i < 16; ++i) {
        check(out[i] == kExpected[i], "all 16 E2M1 codes decode");
        check(out[i] == slender::nemochonk::e2m1_to_float((uint8_t) i), "single E2M1 decoder agrees");
    }
    check(std::signbit(out[8]), "negative zero code stays negative zero");

    uint8_t adjacent[16] = {0};
    adjacent[0] = 0x74;   // low nibble 4 -> 2.0, high nibble 7 -> 6.0
    slender::nemochonk::decode_mxfp4_row(adjacent, scales, 32, out);
    check(out[0] == 2.0f && out[1] == 6.0f, "low nibble is even K, high nibble is odd K");

    uint8_t negative[16] = {0};
    negative[0] = 0x98;   // low code 8 (-0), high code 9 (-0.5)
    slender::nemochonk::decode_mxfp4_row(negative, scales, 32, out);
    check(std::signbit(out[0]) && out[1] == -0.5f, "negative adjacent-pair codes");

    check(near(slender::nemochonk::e8m0_to_float(127), 1.0f), "E8M0 127 = 1");
    check(near(slender::nemochonk::e8m0_to_float(128), 2.0f), "E8M0 128 = 2");
    check(near(slender::nemochonk::e8m0_to_float(126), 0.5f), "E8M0 126 = 0.5");
    check(near(slender::nemochonk::e8m0_to_float(0), std::ldexp(1.0f, -127)), "E8M0 0 = 2^-127");
    check(near(slender::nemochonk::e8m0_to_float(254), std::ldexp(1.0f, 127)), "E8M0 254 = 2^127");
    check(std::isinf(slender::nemochonk::e8m0_to_float(255)), "E8M0 255 bit pattern is Inf");

    uint8_t two_blocks[32];
    std::memset(two_blocks, 0x11, sizeof(two_blocks));
    uint8_t two_scales[2] = {127, 128};
    float out64[64];
    slender::nemochonk::decode_mxfp4_row(two_blocks, two_scales, 64, out64);
    check(near(out64[0], 0.5f) && near(out64[31], 0.5f) && near(out64[32], 1.0f) && near(out64[63], 1.0f),
          "one E8M0 scale per 32-value block");
}

void test_mxfp8() {
    uint8_t e8 = 0;
    check(slender::nemochonk::mxfp8_scale_to_e8m0(1.0f, e8) && e8 == 127, "scale 1.0 -> E8M0 127");
    check(slender::nemochonk::mxfp8_scale_to_e8m0(2.0f, e8) && e8 == 128, "scale 2.0 -> E8M0 128");
    check(slender::nemochonk::mxfp8_scale_to_e8m0(0.5f, e8) && e8 == 126, "scale 0.5 -> E8M0 126");
    check(slender::nemochonk::mxfp8_scale_to_e8m0(4.0f, e8) && e8 == 129, "scale 4.0 -> E8M0 129");
    check(!slender::nemochonk::mxfp8_scale_to_e8m0(1.5f, e8), "non-power-of-two scale is refused");
    check(!slender::nemochonk::mxfp8_scale_to_e8m0(0.0f, e8) && !slender::nemochonk::mxfp8_scale_to_e8m0(-1.0f, e8) &&
              !slender::nemochonk::mxfp8_scale_to_e8m0(std::numeric_limits<float>::infinity(), e8),
          "zero/negative/infinite scales are refused");

    check(near(slender::nemochonk::e4m3fn_to_float(0x38), 1.0f), "E4M3FN 0x38 = 1.0");
    check(near(slender::nemochonk::e4m3fn_to_float(0x3C), 1.5f), "E4M3FN 0x3C = 1.5");
    check(near(slender::nemochonk::e4m3fn_to_float(0x7E), 448.0f), "E4M3FN 0x7E = 448");
    check(near(slender::nemochonk::e4m3fn_to_float(0xFE), -448.0f), "E4M3FN 0xFE = -448");
    check(near(slender::nemochonk::e4m3fn_to_float(0x01), std::ldexp(1.0f, -9)), "E4M3FN subnormal 0x01");
    check(near(slender::nemochonk::e4m3fn_to_float(0x08), std::ldexp(1.0f, -6)), "E4M3FN minimum normal 0x08");
    check(std::isnan(slender::nemochonk::e4m3fn_to_float(0x7F)), "E4M3FN 0x7F is NaN");

    check(slender::nemochonk::float_to_e4m3fn(1.0f) == 0x38, "FP32 1.0 -> E4M3FN 0x38");
    check(slender::nemochonk::float_to_e4m3fn(-1.0f) == 0xB8, "FP32 -1.0 -> E4M3FN 0xB8");
    check(slender::nemochonk::float_to_e4m3fn(1.5f) == 0x3C, "FP32 1.5 -> E4M3FN 0x3C");
    check(slender::nemochonk::float_to_e4m3fn(448.0f) == 0x7E, "FP32 448 -> E4M3FN max");
    check(slender::nemochonk::float_to_e4m3fn(500.0f) == 0x7E, "FP32 above 448 saturates");
    check(slender::nemochonk::float_to_e4m3fn(-500.0f) == 0xFE, "FP32 below -448 saturates");
    check(slender::nemochonk::float_to_e4m3fn(std::ldexp(1.0f, -9)) == 0x01, "minimum E4M3FN subnormal");
    check(slender::nemochonk::float_to_e4m3fn(1.0625f) == 0x38, "tie 1.0625 rounds to even 1.0");
    check(slender::nemochonk::float_to_e4m3fn(1.1875f) == 0x3A, "tie 1.1875 rounds to even 1.25");
    check(slender::nemochonk::float_to_e4m3fn(std::ldexp(1.0f, -10)) == 0x00, "tie to zero rounds to even zero");
    check(slender::nemochonk::float_to_e4m3fn(std::ldexp(2.5f, -9)) == 0x02, "subnormal tie rounds to even");

    // A 2x64 linear: two 1x32 scale blocks per row.
    const int rows = 2, cols = 64, blocks = cols / 32;
    std::vector<uint16_t> w((size_t) rows * cols, 0);
    std::vector<float> qscale((size_t) rows * blocks, 1.0f);
    qscale[0] = 1.0f;       // row 0, block 0
    qscale[1] = 0.5f;       // row 0, block 1
    qscale[2] = 2.0f;       // row 1, block 0
    qscale[3] = 1.0f;       // row 1, block 1

    auto set = [&](int r, int c, float v) { w[(size_t) r * cols + c] = bf16_bits(v); };
    set(0, 0, 0.0f);
    set(0, 1, 1.0f);
    set(0, 2, 1.5f);
    set(0, 3, 448.0f);
    set(0, 4, -448.0f);
    set(0, 5, std::ldexp(1.0f, -9));
    set(0, 6, 1.0625f);
    set(0, 7, 1.1875f);
    set(0, 8, 500.0f);
    set(0, 32, 1.0f);
    set(0, 33, 0.75f);
    set(0, 34, 0.125f);
    set(0, 35, -0.25f);
    set(1, 0, 4.0f);
    set(1, 1, -1.0f);
    set(1, 32, 1.0f);

    std::vector<uint8_t> out_fp8((size_t) rows * cols, 0);
    std::vector<uint8_t> out_e8((size_t) rows * blocks, 0);
    std::string err;
    check(slender::nemochonk::convert_bf16_qscale_to_mxfp8(w.data(), qscale.data(), rows, cols, out_fp8.data(),
                                                           out_e8.data(), err),
          "BF16+qscale converts to MXFP8");
    check(out_e8[0] == 127 && out_e8[1] == 126 && out_e8[2] == 128 && out_e8[3] == 127,
          "1x32 block E8M0 scales");
    check(out_fp8[0] == 0x00 && out_fp8[1] == 0x38 && out_fp8[2] == 0x3C && out_fp8[3] == 0x7E &&
              out_fp8[4] == 0xFE && out_fp8[5] == 0x01 && out_fp8[6] == 0x38 && out_fp8[7] == 0x3A &&
              out_fp8[8] == 0x7E,
          "row 0 block 0 F8_E4M3FN codes");
    check(out_fp8[32] == 0x40 && out_fp8[33] == 0x3C && out_fp8[34] == 0x28 && out_fp8[35] == 0xB0,
          "row 0 block 1 divides by its 0.5 scale");
    check(out_fp8[64] == 0x40 && out_fp8[65] == 0xB0 && out_fp8[96] == 0x38, "row 1 codes use its own scales");

    std::vector<float> bad_scale(qscale);
    bad_scale[0] = 1.5f;
    check(!slender::nemochonk::convert_bf16_qscale_to_mxfp8(w.data(), bad_scale.data(), rows, cols, out_fp8.data(),
                                                           out_e8.data(), err),
          "a non-power-of-two qscale fails the conversion");
}

void test_expert_bank(const std::filesystem::path& work) {
    static_assert(slender::nemochonk::kExpertRecordBytes == 3342336ull, "record size");
    static_assert(slender::nemochonk::kExpertRecordBytes == 816ull * 4096ull, "816 pages per record");
    static_assert(slender::nemochonk::kExpertW1CodesBytes == 1572864ull, "w1 codes bytes");
    static_assert(slender::nemochonk::kExpertW1ScalesBytes == 98304ull, "w1 scales bytes");
    static_assert(slender::nemochonk::kExpertW2CodesBytes == 1572864ull, "w2 codes bytes");
    static_assert(slender::nemochonk::kExpertW2ScalesBytes == 98304ull, "w2 scales bytes");
    static_assert(slender::nemochonk::kMoEBlockBytes == 1711276032ull, "per-block bank bytes");
    static_assert(slender::nemochonk::kPackedBankBytes == 47915728896ull, "28-block bank bytes");
    static_assert(slender::nemochonk::kExpertRecordBytes % 4096ull == 0 &&
                      slender::nemochonk::kMoEBlockBytes % 4096ull == 0,
                  "bank records are 4K-aligned");
    const auto parts = slender::nemochonk::expert_record_parts();
    check(parts.w1_codes == 0 && parts.w1_scales == 1572864 && parts.w2_codes == 1671168 &&
              parts.w2_scales == 3244032 && parts.total == 3342336,
          "expert record field offsets");
    check(slender::nemochonk::expert_record_offset(0, 0) == 0, "first expert offset is zero");
    check(slender::nemochonk::expert_record_offset(0, 1) == 3342336, "expert record stride");
    check(slender::nemochonk::expert_record_offset(1, 0) == 512ull * 3342336ull, "MoE block stride");
    check(slender::nemochonk::expert_record_offset(27, 511) + 3342336ull == slender::nemochonk::kPackedBankBytes,
          "last expert ends at the bank end");
    bool threw = false;
    try {
        (void) slender::nemochonk::expert_record_offset(28, 0);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw, "out-of-range MoE ordinal is rejected");
    std::string err;
    check(slender::nemochonk::validate_expert_bank_size(slender::nemochonk::kPackedBankBytes, 28, err),
          "full 28-block bank size validates");
    check(slender::nemochonk::validate_expert_bank_size(slender::nemochonk::kMoEBlockBytes, 1, err),
          "one-block bank size validates");
    check(!slender::nemochonk::validate_expert_bank_size(slender::nemochonk::kPackedBankBytes - 4096, 28, err),
          "a short bank is rejected");

    const std::filesystem::path bank_path = work / "nc_unit_bank_tmp.bin";
    std::error_code ec;
    std::filesystem::remove(bank_path, ec);
    {
        std::ofstream out(bank_path, std::ios::binary | std::ios::trunc);
        check((bool) out, "tiny bank file opens");
        std::vector<char> first(4096, (char) 0x25);
        std::vector<char> last(4096, (char) 0x5A);
        out.write(first.data(), (std::streamsize) first.size());
        out.seekp((std::streamoff) (slender::nemochonk::kExpertRecordBytes - 4096));
        out.write(last.data(), (std::streamsize) last.size());
        check((bool) out, "tiny bank file writes");
    }
    slender::nemochonk::ExpertBank bank;
    check(bank.open_records(bank_path.string(), 1, err), "ExpertBank opens a one-record fixture");
    check(bank.is_open() && bank.size() == slender::nemochonk::kExpertRecordBytes && bank.records() == 1,
          "ExpertBank reports its fixture size");
    uint8_t* buf = (uint8_t*) slender::platform::DirectFile::alloc_aligned((size_t) slender::nemochonk::kExpertRecordBytes);
    check(buf != nullptr, "aligned read buffer allocated");
    std::memset(buf, 0, (size_t) slender::nemochonk::kExpertRecordBytes);
    check(bank.read_record(0, buf, err), "DirectFile round-trip reads the expert record");
    bool first_ok = true, last_ok = true, middle_zero = true;
    for (size_t i = 0; i < 4096; ++i) {
        if (buf[i] != 0x25) first_ok = false;
        if (buf[slender::nemochonk::kExpertRecordBytes - 4096 + i] != 0x5A) last_ok = false;
    }
    for (size_t i = 4096; i < slender::nemochonk::kExpertRecordBytes - 4096; ++i)
        if (buf[i] != 0) middle_zero = false;
    check(first_ok && last_ok && middle_zero, "DirectFile read returns the exact 4K-aligned record bytes");
    check(!bank.read_record(1, buf, err), "an out-of-range record is rejected");
    check(bank.read_at(0, 4096, buf, err), "an aligned DirectFile sub-range read works");
    check(!bank.read_at(0, 100, buf, err), "a non-4K range is rejected");
    slender::platform::DirectFile::free_aligned(buf);
    bank.close();
    std::filesystem::remove(bank_path, ec);
}

// (a) CLI parsing: new flags, aliases, last-wins, ignored unknown flags, invalid values.  CPU-only.
void test_parse_args() {
    // OpenRequest{0, nullptr}: null argv / no arguments must be accepted and leave every sentinel untouched
    // (nemochonk_open then fails with "nemochonk: --model <checkpoint directory> is required").
    {
        NcOpenOptions opts;
        std::string err;
        check(slender::nemochonk::nc_parse_args(0, nullptr, opts, err),
              "nc_parse_args accepts argc 0 with a null argv (OpenRequest{0, nullptr})");
        check(err.empty() && opts.model_dir.empty() && opts.bank_path.empty() && opts.bank_path2.empty() &&
                  opts.max_context == 0 && opts.ram_cache_gib < 0.0 && opts.host_embed == -1 && opts.vram_slots == 0,
              "nc_parse_args(0, nullptr) reports no error and changes no option");
    }
    // Empty argv (the OpenRequest{0, nullptr} shape) leaves every option at its unset sentinel.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk"}, opts, err), "nc_parse_args accepts an argument list with only the program name");
        check(opts.model_dir.empty() && opts.bank_path.empty() && opts.bank_path2.empty() && opts.max_context == 0 &&
                  opts.ram_cache_gib < 0.0 && opts.host_embed == -1 && opts.vram_slots == 0,
              "nc_parse_args leaves every option at its unset sentinel when no flag is given");
    }
    // Unknown flags (the serve loop forwards many) are ignored and change nothing.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--serve", "--tokens", "3,17", "--kv", "q8_0", "--unknown", "value", "-x"}, opts, err),
              "nc_parse_args ignores unknown flags (the serve loop forwards many)");
        check(opts.model_dir.empty() && opts.bank_path.empty() && opts.bank_path2.empty() && opts.max_context == 0 &&
                  opts.ram_cache_gib < 0.0 && opts.host_embed == -1 && opts.vram_slots == 0,
              "unknown flags do not change any NemoChonk option");
    }
    // Full long-flag set.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--model", "C:\\models\\nc", "--ctx", "4096", "--ssd", "D:\\banks\\first.bank",
                         "--ssd2", "E:\\banks\\second.bank", "--ram-cache-gib", "4.5", "--host-embed", "--vram-slots",
                         "16"},
                        opts, err),
              "nc_parse_args accepts the full NemoChonk flag set (long names)");
        check(opts.model_dir == "C:\\models\\nc" && opts.max_context == 4096 &&
                  opts.bank_path == "D:\\banks\\first.bank" && opts.bank_path2 == "E:\\banks\\second.bank" &&
                  near_d(opts.ram_cache_gib, 4.5) && opts.host_embed == 1 && opts.vram_slots == 16,
              "nc_parse_args maps each long flag to its option field");
    }
    // Aliases.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--native", "M", "--max-context", "2048", "--bank", "B1", "--bank2", "B2", "--ram",
                         "0", "--no-host-embed", "--vram-slots", "1"},
                        opts, err),
              "nc_parse_args accepts the NemoChonk aliases");
        check(opts.model_dir == "M" && opts.max_context == 2048 && opts.bank_path == "B1" && opts.bank_path2 == "B2" &&
                  opts.ram_cache_gib == 0.0 && opts.host_embed == 0 && opts.vram_slots == 1,
              "nc_parse_args aliases map to the same fields (--native/--max-context/--bank/--bank2/--ram/"
              "--no-host-embed)");
    }
    // Explicit 0 GiB RAM budget: pure SSD streaming, never confused with the "unset" sentinel.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--ram-cache-gib", "0"}, opts, err) && opts.ram_cache_gib == 0.0,
              "--ram-cache-gib 0 is accepted as an explicit 0 GiB budget (pure SSD streaming)");
        opts = NcOpenOptions{};
        check(parse_cli({"nemochonk", "--ram", "0"}, opts, err) && opts.ram_cache_gib == 0.0,
              "--ram 0 is accepted as an explicit 0 GiB budget");
        opts = NcOpenOptions{};
        check(parse_cli({"nemochonk", "--ram-cache-gib", "0.0"}, opts, err) && opts.ram_cache_gib == 0.0,
              "--ram-cache-gib 0.0 is accepted as an explicit 0 GiB budget");
    }
    // Last-wins on repeats, in both orders.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "-m", "first", "--model", "second", "--native", "third", "--ctx", "111",
                         "--max-context", "222", "-c", "333", "--ssd", "A", "--bank", "B", "--ssd2", "C", "--bank2", "D",
                         "--ram-cache-gib", "8", "--ram", "2", "--host-embed", "--no-host-embed", "--vram-slots", "8",
                         "--vram-slots", "64"},
                        opts, err),
              "nc_parse_args accepts repeated flags");
        check(opts.model_dir == "third" && opts.max_context == 333 && opts.bank_path == "B" && opts.bank_path2 == "D" &&
                  near_d(opts.ram_cache_gib, 2.0) && opts.host_embed == 0 && opts.vram_slots == 64,
              "nc_parse_args is last-wins for every repeated flag");
    }
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--no-host-embed", "--host-embed", "--bank2", "X", "--ssd2", "Y", "--ram", "7",
                         "--ram-cache-gib", "1", "-c", "10", "--ctx", "20"},
                        opts, err),
              "nc_parse_args accepts the reverse repeat order");
        check(opts.host_embed == 1 && opts.bank_path2 == "Y" && near_d(opts.ram_cache_gib, 1.0) &&
                  opts.max_context == 20,
              "nc_parse_args is last-wins in the reverse order too");
    }
    // Paths are opaque strings: spaces, backslashes, relative paths and leading dashes are not rewritten.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--model", "with space", "--ssd", "D:\\My Banks\\nc experts.bank", "--ssd2",
                         "relative/dir/bank2.bin"},
                        opts, err),
              "nc_parse_args accepts paths with spaces and relative paths");
        check(opts.model_dir == "with space" && opts.bank_path == "D:\\My Banks\\nc experts.bank" &&
                  opts.bank_path2 == "relative/dir/bank2.bin",
              "path values are passed through verbatim (no quoting, trimming or rewriting)");
    }
    // --flag=value form for long flags; the last occurrence of the same option still wins.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--model=inline/m", "--bank=inline.bank", "--ssd2=inline2.bank", "--ram=3",
                         "--vram-slots=12", "--ctx=100", "--ssd=inline_last.bank"},
                        opts, err),
              "nc_parse_args accepts the --flag=value form for long flags");
        check(opts.model_dir == "inline/m" && opts.bank_path == "inline_last.bank" && opts.bank_path2 == "inline2.bank" &&
                  near_d(opts.ram_cache_gib, 3.0) && opts.vram_slots == 12 && opts.max_context == 100,
              "inline --flag=value forms map to the same fields (and --ssd= overrides an earlier --bank=)");
    }
    // Boundary values that are valid.
    {
        NcOpenOptions opts;
        std::string err;
        check(parse_cli({"nemochonk", "--vram-slots", "14336", "--ram-cache-gib", "0.0", "--ctx", "1"}, opts, err),
              "nc_parse_args accepts boundary values (--vram-slots 14336, RAM 0.0, --ctx 1)");
        check(opts.vram_slots == 14336 && opts.ram_cache_gib == 0.0 && opts.max_context == 1,
              "boundary values map exactly");
        check(parse_cli({"nemochonk", "--vram-cache-gib", "0.0", "--bank-layout", "col4"}, opts, err),
              "nc_parse_args accepts --vram-cache-gib 0.0 and --bank-layout col4");
        check(opts.vram_cache_gib == 0.0 && opts.bank_layout == 1,
              "vram_cache_gib and bank_layout map exactly");
    }
    // Invalid values: each must fail with a "nemochonk: ..." error naming the flag that was used.
    auto parse_fails = [](std::initializer_list<const char*> extra, const char* what, const char* must_contain) {
        NcOpenOptions opts;
        std::string err;
        std::vector<std::string> args;
        args.emplace_back("nemochonk");
        for (const char* s : extra) args.emplace_back(s);
        const bool ok = parse_cli(args, opts, err);
        check(!ok, what);
        check(err.rfind("nemochonk: ", 0) == 0, "nc_parse_args error starts with 'nemochonk: '");
        check(err.find(must_contain) != std::string::npos, "nc_parse_args error names the offending flag");
    };
    parse_fails({"--ssd"}, "missing --ssd path is rejected", "--ssd");
    parse_fails({"--bank"}, "missing --bank path is rejected", "--bank");
    parse_fails({"--ssd2"}, "missing --ssd2 path is rejected", "--ssd2");
    parse_fails({"--bank2"}, "missing --bank2 path is rejected", "--bank2");
    parse_fails({"--ssd", "--host-embed"}, "a --flag after --ssd is not accepted as its path", "--ssd");
    parse_fails({"--ssd2", "--ram", "1"}, "a --flag after --ssd2 is not accepted as its path", "--ssd2");
    parse_fails({"--ssd="}, "empty inline --ssd= value is rejected", "--ssd");
    parse_fails({"--bank2="}, "empty inline --bank2= value is rejected", "--bank2");
    parse_fails({"--model"}, "missing --model path is rejected", "--model");
    parse_fails({"--ctx"}, "missing --ctx value is rejected", "--ctx");
    parse_fails({"--ctx", "0"}, "non-positive --ctx is rejected", "--ctx");
    parse_fails({"--ctx", "-1"}, "negative --ctx is rejected", "--ctx");
    parse_fails({"--ctx", "abc"}, "non-numeric --ctx is rejected", "--ctx");
    parse_fails({"--ram-cache-gib"}, "missing --ram-cache-gib value is rejected", "--ram-cache-gib");
    parse_fails({"--ram"}, "missing --ram value is rejected", "--ram");
    parse_fails({"--ram", "-1"}, "negative --ram is rejected", "--ram");
    parse_fails({"--ram", "-0.5"}, "negative fractional --ram is rejected", "--ram");
    parse_fails({"--ram", "abc"}, "non-numeric --ram is rejected", "--ram");
    parse_fails({"--ram", "8GiB"}, "suffixed --ram is rejected as non-numeric", "--ram");
    parse_fails({"--ram-cache-gib", "nan"}, "NaN --ram-cache-gib is rejected", "--ram-cache-gib");
    parse_fails({"--ram", "inf"}, "infinite --ram is rejected", "--ram");
    parse_fails({"--ram", "--host-embed"}, "a --flag after --ram is not accepted as its value", "--ram");
    parse_fails({"--ram="}, "empty inline --ram= value is rejected", "--ram");
    parse_fails({"--vram-slots"}, "missing --vram-slots value is rejected", "--vram-slots");
    parse_fails({"--vram-slots", "0"}, "zero --vram-slots is rejected", "--vram-slots");
    parse_fails({"--vram-slots", "-1"}, "negative --vram-slots is rejected", "--vram-slots");
    parse_fails({"--vram-slots", "abc"}, "non-numeric --vram-slots is rejected", "--vram-slots");
    parse_fails({"--vram-slots", "1.5"}, "fractional --vram-slots is rejected", "--vram-slots");
    parse_fails({"--vram-slots", "14337"}, "over-large --vram-slots is rejected", "--vram-slots");
    parse_fails({"--bank-layout", "bogus"}, "invalid --bank-layout is rejected", "--bank-layout");
    parse_fails({"--vram-cache-gib", "-1"}, "negative --vram-cache-gib is rejected", "--vram-cache-gib");
    parse_fails({"--vram-slots", "999999999999999999999"}, "overflowing --vram-slots is rejected", "--vram-slots");
    parse_fails({"--host-embed=1"}, "--host-embed does not take an inline value", "--host-embed");
    parse_fails({"--no-host-embed=0"}, "--no-host-embed does not take an inline value", "--no-host-embed");
}

// (b) Dual-SSD expert pager on a tiny synthetic bank: 2 experts, 1 MoE block, 139264-byte records -> 2 records /
// 278528 bytes.  Tiny VRAM (2 staging slots = 272 KB) and tiny pinned RAM.  Also checks the error contract for a
// missing/wrong-size second and first bank.
void test_dual_ssd_pager(const std::filesystem::path& work) {
    NemochonkConfig cfg;
    cfg.num_experts = 2;
    cfg.expert_hidden_dim = 256;
    cfg.expert_latent_dim = 512;
    const NcExpertLayout layout = slender::nemochonk::make_expert_layout(cfg);
    check(layout.num_experts == 2 && layout.hidden == 256 && layout.latent == 512, "synthetic dual-SSD layout fields");
    check(layout.record_bytes == 139264, "synthetic dual-SSD layout has 139264-byte records");
    check(layout.record_bytes % 4096 == 0 && layout.w1_codes_bytes == 65536 && layout.w1_scales_bytes == 4096 &&
              layout.w2_codes_bytes == 65536 && layout.w2_scales_bytes == 4096,
          "synthetic dual-SSD record parts");
    const int num_blocks = 1;
    const int total_records = num_blocks * layout.num_experts;
    const uint64_t expected = (uint64_t) total_records * layout.record_bytes;
    check(expected == 278528, "synthetic dual-SSD bank is two 139264-byte records");
    const size_t rec = (size_t) layout.record_bytes;

    // Bank content: record r is filled with one byte, so any wrong-drive or wrong-record read is visible in the bytes.
    auto make_bank = [&](uint8_t base) {
        std::vector<uint8_t> data((size_t) expected);
        for (int r = 0; r < total_records; ++r) std::memset(data.data() + (size_t) r * rec, (int) (uint8_t) (base + r), rec);
        return data;
    };
    const std::vector<uint8_t> bank1_data = make_bank(0x10);   // record r -> byte 0x10 + r
    const std::vector<uint8_t> bank2_data = make_bank(0x80);   // record r -> byte 0x80 + r
    auto bytes_equal = [&](const std::vector<uint8_t>& got, const std::vector<uint8_t>& bank, int moe_block, int expert) {
        const size_t off = (size_t) (moe_block * layout.num_experts + expert) * rec;
        return got.size() == rec && std::memcmp(got.data(), bank.data() + off, rec) == 0;
    };
    // Fetches one expert record and copies the device staging bytes back to host.
    auto fetch_bytes = [&](NcExpertPager& pager, int moe_block, int expert, std::vector<uint8_t>& out) {
        const uint8_t* dev = nullptr;
        std::string e;
        if (!pager.fetch(moe_block, expert, &dev, e)) {
            std::fprintf(stderr, "fetch(%d,%d) failed: %s\n", moe_block, expert, e.c_str());
            return false;
        }
        out.assign(rec, 0);
        const cudaError_t ce = cudaMemcpy(out.data(), dev, rec, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "cudaMemcpy device->host failed: %s\n", cudaGetErrorString(ce));
            return false;
        }
        return true;
    };

    const std::filesystem::path bank1 = work / "nc_unit_dual_bank1.bin";
    const std::filesystem::path bank2 = work / "nc_unit_dual_bank2.bin";
    const std::filesystem::path bank1_missing = work / "nc_unit_dual_bank1_missing.bin";
    const std::filesystem::path bank2_missing = work / "nc_unit_dual_bank2_missing.bin";
    const std::filesystem::path bank1_short = work / "nc_unit_dual_bank1_short.bin";
    const std::filesystem::path bank2_short = work / "nc_unit_dual_bank2_short.bin";
    std::error_code ec;
    for (const auto& p : {bank1, bank2, bank1_missing, bank2_missing, bank1_short, bank2_short})
        std::filesystem::remove(p, ec);
    check(write_bytes(bank1, bank1_data), "dual-SSD fixture: first bank written");

    // 1) Identical banks + 0-byte RAM cache (pure SSD streaming): every fetch + cudaMemcpy returns the exact record.
    {
        check(write_bytes(bank2, bank1_data), "dual-SSD fixture: second bank (identical copy) written");
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), bank2.string(), layout, num_blocks, 0, 2, e),
              "pager opens two identical banks with a 0-byte RAM cache (pure SSD streaming)");
        check(pager.is_open() && pager.ram_slots() == 0 && pager.vram_slots() == 2,
              "dual-SSD streaming pager reports no RAM slots and two VRAM slots");
        bool all_ok = true;
        for (int b = 0; b < num_blocks; ++b) {
            for (int ex = 0; ex < layout.num_experts; ++ex) {
                std::vector<uint8_t> got;
                if (!fetch_bytes(pager, b, ex, got)) all_ok = false;
                else if (!bytes_equal(got, bank1_data, b, ex)) all_ok = false;
            }
        }
        check(all_ok, "dual-SSD identical banks: fetch + cudaMemcpy returns the exact record bytes for every expert");
        check(pager.nvme_reads() == (uint64_t) total_records && pager.records_fetched() == (uint64_t) total_records &&
                  pager.ram_hits() == 0,
              "dual-SSD streaming: one NVMe read per expert, no RAM hits");
        pager.close();
    }

    // 2) Distinct bank2 content: even expert ids must read drive 0 (bank1), odd expert ids drive 1 (bank2).
    {
        check(write_bytes(bank2, bank2_data), "dual-SSD fixture: distinct second-bank content written");
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), bank2.string(), layout, num_blocks, 0, 2, e),
              "pager opens two banks with distinct content (pure SSD streaming)");
        std::vector<uint8_t> even, odd;
        check(fetch_bytes(pager, 0, 0, even) && fetch_bytes(pager, 0, 1, odd),
              "dual-SSD distinct banks: fetch even expert 0 and odd expert 1");
        check(bytes_equal(even, bank1_data, 0, 0), "dual-SSD: even expert id 0 reads drive 0 (first bank)");
        check(bytes_equal(odd, bank2_data, 0, 1), "dual-SSD: odd expert id 1 reads drive 1 (second bank)");
        check(pager.nvme_reads() == 2 && pager.records_fetched() == 2 && pager.ram_hits() == 0,
              "dual-SSD distinct banks: two reads for two fetches");
        pager.close();
    }

    // 3) Same routing on the RAM-cache miss path: a cache covering both records; the repeat fetch is a RAM hit.
    {
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), bank2.string(), layout, num_blocks, (size_t) expected, 2, e),
              "pager opens two distinct banks with a RAM cache sized to both records");
        check(pager.ram_slots() == (size_t) total_records, "RAM cache holds both synthetic records");
        std::vector<uint8_t> even, odd, even_again;
        check(fetch_bytes(pager, 0, 0, even) && fetch_bytes(pager, 0, 1, odd) && fetch_bytes(pager, 0, 0, even_again),
              "dual-SSD RAM-cache fetches succeed");
        check(bytes_equal(even, bank1_data, 0, 0) && bytes_equal(odd, bank2_data, 0, 1) && even_again == even,
              "dual-SSD RAM cache: even expert from drive 0, odd from drive 1, repeat is a bitwise-identical RAM hit");
        check(pager.nvme_reads() == 2 && pager.vram_hits() == 1 && pager.ram_hits() == 0 &&
                  pager.records_fetched() == 3,
              "dual-SSD VRAM cache: 2 NVMe reads + 1 VRAM hit for 3 fetches");
        pager.close();
    }

    // 3b) Same routing with vram_slots=1 so the repeat fetch misses VRAM and hits the RAM cache.
    {
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), bank2.string(), layout, num_blocks, (size_t) expected, 1, e),
              "pager opens two distinct banks with 1 VRAM slot and RAM cache sized to both records");
        std::vector<uint8_t> even, odd, even_again;
        check(fetch_bytes(pager, 0, 0, even) && fetch_bytes(pager, 0, 1, odd) && fetch_bytes(pager, 0, 0, even_again),
              "dual-SSD RAM-cache (vram_slots=1) fetches succeed");
        check(bytes_equal(even, bank1_data, 0, 0) && bytes_equal(odd, bank2_data, 0, 1) && even_again == even,
              "dual-SSD RAM cache: repeat after VRAM eviction is a bitwise-identical RAM hit");
        check(pager.nvme_reads() == 2 && pager.vram_hits() == 0 && pager.ram_hits() == 1 &&
                  pager.records_fetched() == 3,
              "dual-SSD RAM cache: 2 NVMe reads + 1 RAM hit for 3 fetches");
        pager.close();
    }

    // 4) Single-drive mode still works: empty bank2 and the legacy overload without a bank2 argument.
    {
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), std::string(), layout, num_blocks, 0, 2, e),
              "single-drive pager opens with an empty second-bank path");
        std::vector<uint8_t> even, odd;
        check(fetch_bytes(pager, 0, 0, even) && fetch_bytes(pager, 0, 1, odd), "single-drive fetches succeed");
        check(bytes_equal(even, bank1_data, 0, 0) && bytes_equal(odd, bank1_data, 0, 1),
              "single-drive: even and odd expert ids both read the first bank");
        pager.close();
    }
    {
        NcExpertPager pager;
        std::string e;
        check(pager.open(bank1.string(), layout, num_blocks, 0, 2, e), "single-drive overload opens the first bank");
        std::vector<uint8_t> odd;
        check(fetch_bytes(pager, 0, 1, odd) && bytes_equal(odd, bank1_data, 0, 1),
              "single-drive overload reads the odd expert from the first bank");
        pager.close();
    }

    // 5) Missing second bank: open must fail loudly (never silently ignore it), naming --ssd2 / SLENDER_NC_BANK2, the
    // exact path2 and the expected bytes, while preserving the DirectFile reason.
    {
        std::filesystem::remove(bank2_missing, ec);
        NcExpertPager pager;
        std::string e;
        check(!pager.open(bank1.string(), bank2_missing.string(), layout, num_blocks, 0, 2, e),
              "missing second bank fails open (never silently ignored)");
        const std::string p2 = bank2_missing.string();
        check(e.find(p2) != std::string::npos, "missing bank2 error names the exact path2");
        check(e.find("--ssd2") != std::string::npos && e.find("SLENDER_NC_BANK2") != std::string::npos,
              "missing bank2 error names --ssd2 / SLENDER_NC_BANK2");
        check(e.find(std::to_string(expected)) != std::string::npos, "missing bank2 error names the expected bytes");
        check(e.find("DirectFile: cannot open ") != std::string::npos,
              "missing bank2 error preserves the DirectFile 'cannot open' reason");
#if defined(_WIN32)
        check(e.find("Win32 error ") != std::string::npos, "missing bank2 error preserves the Win32 reason");
#else
        check(e.find("errno ") != std::string::npos, "missing bank2 error preserves the errno reason");
#endif
        check(!pager.is_open(), "pager stays closed after a missing second bank");
        pager.close();
    }

    // 6) Wrong-size second bank: one record where two are required (139264 vs 278528 bytes).
    {
        check(write_bytes(bank2_short, std::vector<uint8_t>(rec, (uint8_t) 0x10)),
              "wrong-size second-bank fixture written");
        NcExpertPager pager;
        std::string e;
        check(!pager.open(bank1.string(), bank2_short.string(), layout, num_blocks, 0, 2, e),
              "wrong-size second bank fails open");
        const std::string p2 = bank2_short.string();
        check(e.find(p2) != std::string::npos, "wrong-size bank2 error names the exact path2");
        check(e.find("--ssd2") != std::string::npos && e.find("SLENDER_NC_BANK2") != std::string::npos,
              "wrong-size bank2 error names --ssd2 / SLENDER_NC_BANK2");
        check(e.find("size mismatch") != std::string::npos, "wrong-size bank2 error says size mismatch");
        check(e.find("expected " + std::to_string(expected)) != std::string::npos,
              "wrong-size bank2 error names the expected bytes");
        check(e.find("got " + std::to_string(rec)) != std::string::npos, "wrong-size bank2 error names the actual bytes");
        check(!pager.is_open(), "pager stays closed after a wrong-size second bank");
        pager.close();
    }

    // 7) Missing / wrong-size primary bank through pager.open: the two error prefixes NcEngine::open keys the
    // nc_pack_bank hint on ("NEMOCHONK pager: primary bank open failed" and the original "NEMOCHONK pager: bank size
    // mismatch for"), the exact path, the expected bytes, and the DirectFile reason (the full hint is exercised by the
    // Lead through nc_test_parity).
    {
        std::filesystem::remove(bank1_missing, ec);
        NcExpertPager pager;
        std::string e;
        check(!pager.open(bank1_missing.string(), std::string(), layout, num_blocks, 0, 2, e),
              "missing primary bank fails open");
        check(e.rfind("NEMOCHONK pager: primary bank open failed: ", 0) == 0,
              "missing primary bank error carries the prefix NcEngine::open keys the hint on");
        check(e.find(bank1_missing.string()) != std::string::npos, "missing primary bank error names the exact path");
        check(e.find("DirectFile: cannot open ") != std::string::npos,
              "missing primary bank error preserves the DirectFile reason");
        pager.close();
    }
    {
        check(write_bytes(bank1_short, std::vector<uint8_t>(rec, (uint8_t) 0x10)),
              "wrong-size first-bank fixture written");
        NcExpertPager pager;
        std::string e;
        check(!pager.open(bank1_short.string(), std::string(), layout, num_blocks, 0, 2, e),
              "wrong-size primary bank fails open");
        check(e.rfind("NEMOCHONK pager: bank size mismatch for ", 0) == 0,
              "wrong-size primary bank error carries the prefix NcEngine::open keys the hint on");
        check(e.find(bank1_short.string()) != std::string::npos, "wrong-size primary bank error names the exact path");
        check(e.find("expected " + std::to_string(expected) + " bytes") != std::string::npos &&
                  e.find("got " + std::to_string(rec)) != std::string::npos,
              "wrong-size primary bank error names expected and actual bytes");
        pager.close();
    }

    for (const auto& p : {bank1, bank2, bank1_missing, bank2_missing, bank1_short, bank2_short})
        std::filesystem::remove(p, ec);
}

// (c)/(d) DirectFile error contract, as produced by src/platform/direct_file.cpp (owned by platform-serve):
//   missing file  Windows: "DirectFile: cannot open <path>: <human> (Win32 error <code>)"
//                 Linux:   "DirectFile: cannot open <path>: <strerror> (errno <n>)"
//   unaligned     "DirectFile: unaligned request (offset <off>, length <len>, buffer <hex>, alignment <align>; ...)"
void test_direct_file_errors(const std::filesystem::path& work) {
    using slender::platform::DirectFile;
    std::error_code ec;

    // (c) Missing file: exact path, "cannot open", an OS reason marker, and more than just path + prefix.
    const std::filesystem::path missing = work / "nc_unit_direct_missing.bin";
    std::filesystem::remove(missing, ec);
    {
        DirectFile file;
        std::string err;
        check(!file.open(missing.string(), err), "DirectFile open of a missing path fails");
        const std::string path = missing.string();
        check(err.find(path) != std::string::npos, "missing-file error contains the exact path");
        check(err.find("cannot open") != std::string::npos, "missing-file error says cannot open");
#if defined(_WIN32)
        check(err.find("Win32 error ") != std::string::npos, "missing-file error carries a Win32 error code");
#else
        check(err.find("errno ") != std::string::npos, "missing-file error carries an errno value");
#endif
        check(err.size() > path.size() + std::strlen("DirectFile: cannot open "),
              "missing-file error includes an OS reason beyond the path");
        check(!file.is_open(), "DirectFile stays closed after a failed open");
    }

    // (d) Unaligned submit: rejected before any I/O with the exact offset, length and alignment values.
    const std::filesystem::path tmp = work / "nc_unit_direct_unaligned.bin";
    std::filesystem::remove(tmp, ec);
    check(write_bytes(tmp, std::vector<uint8_t>(8192, (uint8_t) 0x5A)), "unaligned-submit fixture file written");
    {
        DirectFile file;
        std::string err;
        check(file.open(tmp.string(), err), "unaligned-submit fixture opens with DirectFile");
        check(file.is_open() && file.size() == 8192, "DirectFile reports the fixture size");
        const uint32_t align = DirectFile::alignment();
        check(align == 4096, "DirectFile alignment is 4096");
        void* buf = DirectFile::alloc_aligned(8192);
        check(buf != nullptr, "aligned buffer allocated for submit tests");

        // Offset not a multiple of alignment; length and buffer address are aligned.
        err.clear();
        check(!file.submit(512, buf, 4096, 0, err), "unaligned offset is rejected");
        check(err.find("unaligned request") != std::string::npos, "unaligned offset error says unaligned request");
        check(has_error_field(err, "offset", "512"), "unaligned offset error contains the exact offset");
        check(has_error_field(err, "length", "4096"), "unaligned offset error contains the exact length");
        check(has_error_field(err, "alignment", "4096"), "unaligned offset error contains the exact alignment");
        check(err.find("buffer 0x") != std::string::npos, "unaligned offset error prints the buffer address in hex");

        // Length not a multiple of alignment; offset and buffer address are aligned.
        err.clear();
        check(!file.submit(0, buf, 1000, 0, err), "unaligned length is rejected");
        check(err.find("unaligned request") != std::string::npos, "unaligned length error says unaligned request");
        check(has_error_field(err, "offset", "0") && has_error_field(err, "length", "1000") &&
                  has_error_field(err, "alignment", "4096"),
              "unaligned length error contains exact offset/length/alignment values");

        // A zero-length submit also hits the unaligned-request contract.
        err.clear();
        check(!file.submit(0, buf, 0, 0, err), "zero-length submit is rejected");
        check(has_error_field(err, "offset", "0") && has_error_field(err, "length", "0") &&
                  has_error_field(err, "alignment", "4096"),
              "zero-length submit error contains exact offset/length/alignment values");

        // Buffer address not a multiple of alignment; offset and length are aligned.
        err.clear();
        check(!file.submit(0, static_cast<uint8_t*>(buf) + 1, 4096, 0, err), "unaligned buffer address is rejected");
        check(err.find("unaligned request") != std::string::npos, "unaligned buffer error says unaligned request");
        check(has_error_field(err, "offset", "0") && has_error_field(err, "length", "4096") &&
                  has_error_field(err, "alignment", "4096"),
              "unaligned buffer error contains exact offset/length/alignment values");

        DirectFile::free_aligned(buf);
    }
    std::filesystem::remove(tmp, ec);
}

void test_probe(const std::filesystem::path& work) {
    const std::filesystem::path nemochonk_dir = work / "nc_unit_probe_nemochonk";
    const std::filesystem::path empty_dir = work / "nc_unit_probe_empty";
    const std::filesystem::path other_dir = work / "nc_unit_probe_other";
    for (const auto& dir : {nemochonk_dir, empty_dir, other_dir}) std::filesystem::remove_all(dir);
    std::filesystem::create_directories(nemochonk_dir);
    std::filesystem::create_directories(empty_dir);
    std::filesystem::create_directories(other_dir);
    const std::string minimal =
        "{\"hybrid_layer_pattern\":\"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-\",\"gdp\":{}}";
    write_text(nemochonk_dir / "params.json", minimal);
    write_text(other_dir / "params.json", "{\"dim\": 1}");
    check(slender::artifact::is_directory_path(nemochonk_dir.string()), "directory probe sees a directory");
    check(!slender::artifact::is_directory_path((nemochonk_dir / "params.json").string()), "file is not a directory");
    check(slender::artifact::probe_native_arch(nemochonk_dir.string()) == "nemochonk",
          "params.json with hybrid_layer_pattern+gdp probes as nemochonk");
    check(slender::artifact::probe_native_arch(empty_dir.string()).empty(), "empty directory probes empty");
    check(slender::artifact::probe_native_arch(other_dir.string()).empty(), "non-Mistral params.json probes empty");
    check(slender::artifact::probe_native_arch((nemochonk_dir / "params.json").string()).empty(),
          "a file path probes empty");
    check(slender::artifact::probe_native_arch((work / "does_not_exist_nc").string()).empty(),
          "a missing path probes empty");
    for (const auto& dir : {nemochonk_dir, empty_dir, other_dir}) std::filesystem::remove_all(dir);
}

void test_registry_and_stub() {
    using namespace slender::runtime;
    clear_backends();
    register_backend({{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"}, &slender::models::nemochonk_open});
    const BackendEntry* entry = find_backend("nemochonk");
    check(entry != nullptr, "find_backend(\"nemochonk\") finds the registered family");
    check(find_backend("") == nullptr, "an empty architecture still never matches");
    std::string err;
    // Phase 2a: the factory now needs --model <checkpoint directory>; without one it refuses cleanly instead of
    // fabricating a stub backend.
    std::unique_ptr<ModelBackend> backend = entry->open(OpenRequest{0, nullptr}, err);
    check(backend == nullptr, "nemochonk_open without --model returns nullptr");
    check(!err.empty(), "nemochonk_open without --model reports an error");
    clear_backends();
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    const std::filesystem::path work = find_work_dir(argv[0]);
    check(!work.empty(), "found nemochonk-work (params.json + index.json) from the test executable");
    NemochonkConfig cfg;
    std::string err;
    check(slender::nemochonk::load_nemochonk_params((work / "params.json").string(), cfg, err), "load params for mapping");
    test_config(work);
    test_weight_map(cfg);
    test_mxfp4();
    test_mxfp8();
    test_expert_bank(work);
    test_parse_args();
    test_dual_ssd_pager(work);
    test_direct_file_errors(work);
    test_probe(work);
    test_registry_and_stub();
    {
        int tested = 0, mismatches = 0;
        std::string terr;
        check(slender::nemochonk::nc_test_e4m3_sm8_trick(tested, mismatches, terr),
              "nc_test_e4m3_sm8_trick ran cleanly");
        check(tested == 254 && mismatches == 0,
              "e4m3x4_to_half2_sm8 matches all 254 finite E4M3 codes (0 mismatches)");
    }
    std::printf("nemochonk unit: %d checks passed\n", checks);
    return 0;
}

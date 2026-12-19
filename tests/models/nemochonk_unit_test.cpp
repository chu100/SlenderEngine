// tests/models/nemochonk_unit_test.cpp - Phase 1 CPU-only checks for the NemoChonk/MistralLarge5 skeleton.
#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_expert_bank.hpp"
#include "models/nemochonk/nc_weights.hpp"
#include "strata/artifact/native_probe.hpp"
#include "strata/models/nemochonk.hpp"
#include "strata/platform/direct_file.hpp"
#include "strata/runtime/registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::BlockDesc;
using strata::nemochonk::FfnKind;
using strata::nemochonk::MixerKind;
using strata::nemochonk::NemochonkConfig;
using strata::nemochonk::WeightScope;
using strata::nemochonk::WeightTarget;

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

void test_config(const std::filesystem::path& work) {
    const std::string minimal =
        "{\"hybrid_layer_pattern\":\"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-\",\"gdp\":{}}";
    NemochonkConfig cfg;
    std::string err;
    check(strata::nemochonk::parse_nemochonk_params(minimal, cfg, err), "minimal params.json parses");
    check(cfg.blocks.size() == 40, "minimal pattern yields 40 blocks");
    check(cfg.n_gdp_blocks == 32 && cfg.n_sparse_blocks == 8 && cfg.n_dense_blocks == 4 && cfg.n_moe_blocks == 28 &&
              cfg.n_mixer_only == 8,
          "minimal pattern counts");

    NemochonkConfig real;
    const std::filesystem::path params = work / "params.json";
    check(strata::nemochonk::load_nemochonk_params(params.string(), real, err), "real params.json parses");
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
    WeightTarget t = strata::nemochonk::map_weight_name(cfg, "layers.1.ffn.ffn.w1.weight");
    check(t.scope == WeightScope::Block && t.block == 0 && t.key == "ffn.ffn.w1.weight",
          "dense FFN maps to block 0");
    t = strata::nemochonk::map_weight_name(cfg, "layers.1.ffn.ffn.w2.qscale_weight");
    check(t.scope == WeightScope::Block && t.block == 0 && t.key == "ffn.ffn.w2.qscale_weight",
          "dense qscale maps to block 0");
    t = strata::nemochonk::map_weight_name(cfg, "layers.7.experts.0.w1.weight");
    check(t.scope == WeightScope::Block && t.block == 4 && t.key == "experts.0.w1.weight",
          "MoE expert tensor maps to block 4");
    t = strata::nemochonk::map_weight_name(cfg, "layers.5.attention.indexer.wq_b.weight");
    check(t.scope == WeightScope::Block && t.block == 3 && t.key == "attention.indexer.wq_b.weight",
          "sparse indexer tensor maps to block 3");
    t = strata::nemochonk::map_weight_name(cfg, "layers.5.attention.wo.qscale_weight");
    check(t.scope == WeightScope::Block && t.block == 3 && t.key == "attention.wo.qscale_weight",
          "sparse attention qscale maps to block 3");
    t = strata::nemochonk::map_weight_name(cfg, "layers.12.attention.wq.weight");
    check(t.scope == WeightScope::Block && t.block == 7, "sparse block 7 maps from sublayer 12");
    t = strata::nemochonk::map_weight_name(cfg, "layers.64.experts.0.w2.weight_scale");
    check(t.scope == WeightScope::Block && t.block == 36, "block 36 MoE maps from sublayer 64");

    const char* skipped[] = {"vision_encoder.ln_pre.weight",
                             "patch_merger.merging_layer.weight",
                             "pre_mm_projector_norm.weight",
                             "vision_language_adapter.weight",
                             "mtp_layers.0.attention.wq.weight",
                             "mtp_linear.weight",
                             "mtp_norm.weight"};
    for (const char* name : skipped) {
        check(strata::nemochonk::map_weight_name(cfg, name).scope == WeightScope::Skip, "vision/MTP tensor is skipped");
        check(strata::nemochonk::is_skipped_weight_name(name), "skip predicate agrees");
    }
    const char* globals[] = {"tok_embeddings.weight", "norm.weight", "output.weight",
                             "wide_residual_readout.read_logit"};
    for (const char* name : globals) {
        t = strata::nemochonk::map_weight_name(cfg, name);
        check(t.scope == WeightScope::Global && t.block == -1 && t.key == name, "global tensor stays global");
    }
    check(strata::nemochonk::map_weight_name(cfg, "mystery.weight").scope == WeightScope::Skip,
          "an unknown tensor name is skipped");
}

void test_mxfp4() {
    static const float kExpected[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    uint8_t packed[16];
    for (int j = 0; j < 8; ++j) packed[j] = (uint8_t) ((2 * j) | ((2 * j + 1) << 4));
    uint8_t scales[1] = {127};
    float out[32];
    strata::nemochonk::decode_mxfp4_row(packed, scales, 32, out);
    for (int i = 0; i < 16; ++i) {
        check(out[i] == kExpected[i], "all 16 E2M1 codes decode");
        check(out[i] == strata::nemochonk::e2m1_to_float((uint8_t) i), "single E2M1 decoder agrees");
    }
    check(std::signbit(out[8]), "negative zero code stays negative zero");

    uint8_t adjacent[16] = {0};
    adjacent[0] = 0x74;   // low nibble 4 -> 2.0, high nibble 7 -> 6.0
    strata::nemochonk::decode_mxfp4_row(adjacent, scales, 32, out);
    check(out[0] == 2.0f && out[1] == 6.0f, "low nibble is even K, high nibble is odd K");

    uint8_t negative[16] = {0};
    negative[0] = 0x98;   // low code 8 (-0), high code 9 (-0.5)
    strata::nemochonk::decode_mxfp4_row(negative, scales, 32, out);
    check(std::signbit(out[0]) && out[1] == -0.5f, "negative adjacent-pair codes");

    check(near(strata::nemochonk::e8m0_to_float(127), 1.0f), "E8M0 127 = 1");
    check(near(strata::nemochonk::e8m0_to_float(128), 2.0f), "E8M0 128 = 2");
    check(near(strata::nemochonk::e8m0_to_float(126), 0.5f), "E8M0 126 = 0.5");
    check(near(strata::nemochonk::e8m0_to_float(0), std::ldexp(1.0f, -127)), "E8M0 0 = 2^-127");
    check(near(strata::nemochonk::e8m0_to_float(254), std::ldexp(1.0f, 127)), "E8M0 254 = 2^127");
    check(std::isinf(strata::nemochonk::e8m0_to_float(255)), "E8M0 255 bit pattern is Inf");

    uint8_t two_blocks[32];
    std::memset(two_blocks, 0x11, sizeof(two_blocks));
    uint8_t two_scales[2] = {127, 128};
    float out64[64];
    strata::nemochonk::decode_mxfp4_row(two_blocks, two_scales, 64, out64);
    check(near(out64[0], 0.5f) && near(out64[31], 0.5f) && near(out64[32], 1.0f) && near(out64[63], 1.0f),
          "one E8M0 scale per 32-value block");
}

void test_mxfp8() {
    uint8_t e8 = 0;
    check(strata::nemochonk::mxfp8_scale_to_e8m0(1.0f, e8) && e8 == 127, "scale 1.0 -> E8M0 127");
    check(strata::nemochonk::mxfp8_scale_to_e8m0(2.0f, e8) && e8 == 128, "scale 2.0 -> E8M0 128");
    check(strata::nemochonk::mxfp8_scale_to_e8m0(0.5f, e8) && e8 == 126, "scale 0.5 -> E8M0 126");
    check(strata::nemochonk::mxfp8_scale_to_e8m0(4.0f, e8) && e8 == 129, "scale 4.0 -> E8M0 129");
    check(!strata::nemochonk::mxfp8_scale_to_e8m0(1.5f, e8), "non-power-of-two scale is refused");
    check(!strata::nemochonk::mxfp8_scale_to_e8m0(0.0f, e8) && !strata::nemochonk::mxfp8_scale_to_e8m0(-1.0f, e8) &&
              !strata::nemochonk::mxfp8_scale_to_e8m0(std::numeric_limits<float>::infinity(), e8),
          "zero/negative/infinite scales are refused");

    check(near(strata::nemochonk::e4m3fn_to_float(0x38), 1.0f), "E4M3FN 0x38 = 1.0");
    check(near(strata::nemochonk::e4m3fn_to_float(0x3C), 1.5f), "E4M3FN 0x3C = 1.5");
    check(near(strata::nemochonk::e4m3fn_to_float(0x7E), 448.0f), "E4M3FN 0x7E = 448");
    check(near(strata::nemochonk::e4m3fn_to_float(0xFE), -448.0f), "E4M3FN 0xFE = -448");
    check(near(strata::nemochonk::e4m3fn_to_float(0x01), std::ldexp(1.0f, -9)), "E4M3FN subnormal 0x01");
    check(near(strata::nemochonk::e4m3fn_to_float(0x08), std::ldexp(1.0f, -6)), "E4M3FN minimum normal 0x08");
    check(std::isnan(strata::nemochonk::e4m3fn_to_float(0x7F)), "E4M3FN 0x7F is NaN");

    check(strata::nemochonk::float_to_e4m3fn(1.0f) == 0x38, "FP32 1.0 -> E4M3FN 0x38");
    check(strata::nemochonk::float_to_e4m3fn(-1.0f) == 0xB8, "FP32 -1.0 -> E4M3FN 0xB8");
    check(strata::nemochonk::float_to_e4m3fn(1.5f) == 0x3C, "FP32 1.5 -> E4M3FN 0x3C");
    check(strata::nemochonk::float_to_e4m3fn(448.0f) == 0x7E, "FP32 448 -> E4M3FN max");
    check(strata::nemochonk::float_to_e4m3fn(500.0f) == 0x7E, "FP32 above 448 saturates");
    check(strata::nemochonk::float_to_e4m3fn(-500.0f) == 0xFE, "FP32 below -448 saturates");
    check(strata::nemochonk::float_to_e4m3fn(std::ldexp(1.0f, -9)) == 0x01, "minimum E4M3FN subnormal");
    check(strata::nemochonk::float_to_e4m3fn(1.0625f) == 0x38, "tie 1.0625 rounds to even 1.0");
    check(strata::nemochonk::float_to_e4m3fn(1.1875f) == 0x3A, "tie 1.1875 rounds to even 1.25");
    check(strata::nemochonk::float_to_e4m3fn(std::ldexp(1.0f, -10)) == 0x00, "tie to zero rounds to even zero");
    check(strata::nemochonk::float_to_e4m3fn(std::ldexp(2.5f, -9)) == 0x02, "subnormal tie rounds to even");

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
    check(strata::nemochonk::convert_bf16_qscale_to_mxfp8(w.data(), qscale.data(), rows, cols, out_fp8.data(),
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
    check(!strata::nemochonk::convert_bf16_qscale_to_mxfp8(w.data(), bad_scale.data(), rows, cols, out_fp8.data(),
                                                           out_e8.data(), err),
          "a non-power-of-two qscale fails the conversion");
}

void test_expert_bank(const std::filesystem::path& work) {
    static_assert(strata::nemochonk::kExpertRecordBytes == 3342336ull, "record size");
    static_assert(strata::nemochonk::kExpertRecordBytes == 816ull * 4096ull, "816 pages per record");
    static_assert(strata::nemochonk::kExpertW1CodesBytes == 1572864ull, "w1 codes bytes");
    static_assert(strata::nemochonk::kExpertW1ScalesBytes == 98304ull, "w1 scales bytes");
    static_assert(strata::nemochonk::kExpertW2CodesBytes == 1572864ull, "w2 codes bytes");
    static_assert(strata::nemochonk::kExpertW2ScalesBytes == 98304ull, "w2 scales bytes");
    static_assert(strata::nemochonk::kMoEBlockBytes == 1711276032ull, "per-block bank bytes");
    static_assert(strata::nemochonk::kPackedBankBytes == 47915728896ull, "28-block bank bytes");
    static_assert(strata::nemochonk::kExpertRecordBytes % 4096ull == 0 &&
                      strata::nemochonk::kMoEBlockBytes % 4096ull == 0,
                  "bank records are 4K-aligned");
    const auto parts = strata::nemochonk::expert_record_parts();
    check(parts.w1_codes == 0 && parts.w1_scales == 1572864 && parts.w2_codes == 1671168 &&
              parts.w2_scales == 3244032 && parts.total == 3342336,
          "expert record field offsets");
    check(strata::nemochonk::expert_record_offset(0, 0) == 0, "first expert offset is zero");
    check(strata::nemochonk::expert_record_offset(0, 1) == 3342336, "expert record stride");
    check(strata::nemochonk::expert_record_offset(1, 0) == 512ull * 3342336ull, "MoE block stride");
    check(strata::nemochonk::expert_record_offset(27, 511) + 3342336ull == strata::nemochonk::kPackedBankBytes,
          "last expert ends at the bank end");
    bool threw = false;
    try {
        (void) strata::nemochonk::expert_record_offset(28, 0);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    check(threw, "out-of-range MoE ordinal is rejected");
    std::string err;
    check(strata::nemochonk::validate_expert_bank_size(strata::nemochonk::kPackedBankBytes, 28, err),
          "full 28-block bank size validates");
    check(strata::nemochonk::validate_expert_bank_size(strata::nemochonk::kMoEBlockBytes, 1, err),
          "one-block bank size validates");
    check(!strata::nemochonk::validate_expert_bank_size(strata::nemochonk::kPackedBankBytes - 4096, 28, err),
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
        out.seekp((std::streamoff) (strata::nemochonk::kExpertRecordBytes - 4096));
        out.write(last.data(), (std::streamsize) last.size());
        check((bool) out, "tiny bank file writes");
    }
    strata::nemochonk::ExpertBank bank;
    check(bank.open_records(bank_path.string(), 1, err), "ExpertBank opens a one-record fixture");
    check(bank.is_open() && bank.size() == strata::nemochonk::kExpertRecordBytes && bank.records() == 1,
          "ExpertBank reports its fixture size");
    uint8_t* buf = (uint8_t*) strata::platform::DirectFile::alloc_aligned((size_t) strata::nemochonk::kExpertRecordBytes);
    check(buf != nullptr, "aligned read buffer allocated");
    std::memset(buf, 0, (size_t) strata::nemochonk::kExpertRecordBytes);
    check(bank.read_record(0, buf, err), "DirectFile round-trip reads the expert record");
    bool first_ok = true, last_ok = true, middle_zero = true;
    for (size_t i = 0; i < 4096; ++i) {
        if (buf[i] != 0x25) first_ok = false;
        if (buf[strata::nemochonk::kExpertRecordBytes - 4096 + i] != 0x5A) last_ok = false;
    }
    for (size_t i = 4096; i < strata::nemochonk::kExpertRecordBytes - 4096; ++i)
        if (buf[i] != 0) middle_zero = false;
    check(first_ok && last_ok && middle_zero, "DirectFile read returns the exact 4K-aligned record bytes");
    check(!bank.read_record(1, buf, err), "an out-of-range record is rejected");
    check(bank.read_at(0, 4096, buf, err), "an aligned DirectFile sub-range read works");
    check(!bank.read_at(0, 100, buf, err), "a non-4K range is rejected");
    strata::platform::DirectFile::free_aligned(buf);
    bank.close();
    std::filesystem::remove(bank_path, ec);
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
    check(strata::artifact::is_directory_path(nemochonk_dir.string()), "directory probe sees a directory");
    check(!strata::artifact::is_directory_path((nemochonk_dir / "params.json").string()), "file is not a directory");
    check(strata::artifact::probe_native_arch(nemochonk_dir.string()) == "nemochonk",
          "params.json with hybrid_layer_pattern+gdp probes as nemochonk");
    check(strata::artifact::probe_native_arch(empty_dir.string()).empty(), "empty directory probes empty");
    check(strata::artifact::probe_native_arch(other_dir.string()).empty(), "non-Mistral params.json probes empty");
    check(strata::artifact::probe_native_arch((nemochonk_dir / "params.json").string()).empty(),
          "a file path probes empty");
    check(strata::artifact::probe_native_arch((work / "does_not_exist_nc").string()).empty(),
          "a missing path probes empty");
    for (const auto& dir : {nemochonk_dir, empty_dir, other_dir}) std::filesystem::remove_all(dir);
}

void test_registry_and_stub() {
    using namespace strata::runtime;
    clear_backends();
    register_backend({{"nemochonk", "NemoChonk-Nano-95B-A7B-Preview"}, &strata::models::nemochonk_open});
    const BackendEntry* entry = find_backend("nemochonk");
    check(entry != nullptr, "find_backend(\"nemochonk\") finds the registered family");
    check(find_backend("") == nullptr, "an empty architecture still never matches");
    std::string err;
    std::unique_ptr<ModelBackend> backend = entry->open(OpenRequest{0, nullptr}, err);
    check(backend != nullptr, "nemochonk_open returns the Phase 1 stub");
    check(std::strcmp(backend->info().arch, "nemochonk") == 0, "the stub reports its architecture");
    const BackendCaps caps = backend->caps();
    check(caps.max_slots == 1 && !caps.batching && !caps.speculative && !caps.vision, "stub capabilities");
    check(backend->vocab() == 262144 && backend->slots() == 1, "stub vocabulary and slot count");
    const std::vector<int32_t> eos = backend->default_eos_ids();
    check(eos.size() == 1 && eos[0] == 2, "default EOS is {2}");
    Session* session = backend->session(0);
    check(session != nullptr && backend->session(1) == nullptr, "the stub owns exactly one session");
    struct Sink final : ChunkSink {
        bool on_chunk(int64_t) override { return true; }
    } sink;
    const int32_t prompt[1] = {1};
    check(!session->prefill(prompt, 1, sink), "stub prefill reports Phase 2 not implemented");
    const Row row{0, {1, 0}, 1};
    check(!session->step(&row, 1), "stub step reports Phase 2 not implemented");
    session->reset();
    check(session->position() == 0, "stub session position stays at zero");
    clear_backends();
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    const std::filesystem::path work = find_work_dir(argv[0]);
    check(!work.empty(), "found nemochonk-work (params.json + index.json) from the test executable");
    NemochonkConfig cfg;
    std::string err;
    check(strata::nemochonk::load_nemochonk_params((work / "params.json").string(), cfg, err), "load params for mapping");
    test_config(work);
    test_weight_map(cfg);
    test_mxfp4();
    test_mxfp8();
    test_expert_bank(work);
    test_probe(work);
    test_registry_and_stub();
    std::printf("nemochonk unit: %d checks passed\n", checks);
    return 0;
}

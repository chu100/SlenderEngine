// tests/models/nemochonk_unit_test.cpp - NemoChonk/MistralLarge5 unit checks.
//
// Most checks are CPU-only (config, weight map, MXFP4/MXFP8 codecs, expert bank, CLI parsing, DirectFile errors).
// The dual-SSD pager checks open the pager on a tiny synthetic bank, which needs a CUDA device for cudaMalloc /
// cudaHostRegister / cudaMemcpy; they use only a couple of hundred KB of VRAM and pinned host RAM.
#include "models/nemochonk/nc_config.hpp"
#include "models/nemochonk/nc_cpu_expert.hpp"
#include "models/nemochonk/nc_expert_bank.hpp"
#include "models/nemochonk/nc_forward.hpp"
#include "models/nemochonk/nc_kernels.hpp"
#include "models/nemochonk/nc_pager.hpp"
#include "models/nemochonk/nc_pal12_cache.hpp"
#include "models/nemochonk/nc_prefill_seed.hpp"
#include "models/nemochonk/nc_weights.hpp"
#include "slender/artifact/native_probe.hpp"
#include "slender/kernels/code_strips.hpp"
#include "slender/models/nemochonk.hpp"
#include "slender/platform/direct_file.hpp"
#include "slender/runtime/registry.hpp"

#include <algorithm>
#include <chrono>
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
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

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

// Phase 3A.7: normal-range FP16 __hfma2 block-dot path vs the legacy FP32 path, on the real MXFP4 Col4 grouped
// M=1 kernels (w1 -> clamped_relu2 -> w2 -> routed sum), for a small synthetic expert pair:
//   w1: hidden=64 rows x latent=32 cols  -> 4 strips, 1 chunk  (exercises the odd-chunk tail path)
//   w2: latent=32 rows x hidden=64 cols  -> 2 strips, 2 chunks (exercises the chunk-pair path)
// Run "mixed": every E2M1 code appears in both nibble positions of w1, latent values are exact FP16 quarters, so
//   the w1 dot sums (0.75..3.0) are exact in both paths and the FP16 half2 block dot must reproduce the FP32
//   path's clamped_relu2 activation (act 0.56..8.82, unsaturated).  w2 then uses non-negative codes so the
//   (FP16-rounded r^2) input error cannot be amplified by cancellation: expert_out / routed_sum must agree to
//   5e-3 relative (measured 8.2e-5 in a float16 model of the kernel).
// Run "saturated": w1 rows are all +6 (odd rows) / all -6 (even rows) with latent=2, so the w1 sums are +-192/384
//   and clamped_relu2 saturates to 256 / 0 exactly; w2 then has all 16 codes in its high nibbles (which multiply
//   the non-zero w2 inputs {0, 256}, exact in FP16) and its dot does not cancel, so expert_out (9216..36864) and
//   routed_sum must match the FP32 path exactly.
// Both launchers are checked: nc_moe_grouped_m1 (batch, paged path) and nc_moe_grouped_m1_indexed (full-VRAM).
void test_sm80_fp16_blockdot() {
    using namespace slender::nemochonk;
    std::string err;
    int tested = 0, mismatches = 0;
    check(nc_test_mxfp4_fp16_unpack(tested, mismatches, err) && tested == 16 && mismatches == 0,
          "normal-range E2M1->FP16 unpack is exact for all 16 E2M1 codes");

    const int LD = 32, EH = 64;
    const size_t max_rec = 8192;
    uint8_t* d_bank = nullptr;
    float* d_lat = nullptr;
    int32_t* d_ids = nullptr;
    float* d_wts = nullptr;
    float* d_act = nullptr;
    float* d_out = nullptr;
    int32_t* d_done = nullptr;
    float* d_rsum = nullptr;
    check(cudaMalloc(&d_bank, max_rec) == cudaSuccess && cudaMalloc(&d_lat, LD * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_ids, sizeof(int32_t)) == cudaSuccess && cudaMalloc(&d_wts, sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_act, EH * sizeof(float)) == cudaSuccess && cudaMalloc(&d_out, LD * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&d_done, 16 * sizeof(int32_t)) == cudaSuccess && cudaMalloc(&d_rsum, LD * sizeof(float)) == cudaSuccess,
          "test_sm80_fp16_blockdot: device buffers");

    struct Out {
        std::vector<float> act, out, rsum;
    };
    auto run = [&](int mode, bool indexed, const std::vector<float>& lat, int64_t rec_b,
                   const slender::kernels::StripLayout& l1, const slender::kernels::StripLayout& l2, int64_t w2_base) -> Out {
        nc_sm80_fp16_dot_set(mode);
        check(cudaMemset(d_done, 0, 16 * sizeof(int32_t)) == cudaSuccess, "test_sm80_fp16_blockdot: zero done_cnt");
        check(cudaMemcpy(d_lat, lat.data(), LD * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "test_sm80_fp16_blockdot: copy latent");
        if (indexed) {
            check(nc_moe_grouped_m1_indexed(
                      d_bank, rec_b, /*moe_block=*/0, /*num_experts=*/1, d_ids, d_wts, /*top_k=*/1, LD, EH,
                      (int64_t) l1.low_codes_off, (int64_t) l1.scales_off, (int64_t) l1.chunks, (int64_t) l1.groups,
                      (int64_t) l1.strips,
                      w2_base, (int64_t) l2.low_codes_off, (int64_t) l2.scales_off, (int64_t) l2.chunks,
                      (int64_t) l2.groups, (int64_t) l2.strips,
                      d_lat, d_act, d_out, d_done, d_rsum, err) && err.empty(),
                  "test_sm80_fp16_blockdot: nc_moe_grouped_m1_indexed runs");
        } else {
            NcMoeM1Batch batch;
            batch.rec[0] = d_bank;
            batch.wt[0] = 1.0f;
            batch.top_k = 1;
            batch.latent_dim = LD;
            batch.hidden_dim = EH;
            batch.w1_low_off = (int64_t) l1.low_codes_off;
            batch.w1_sc_off = (int64_t) l1.scales_off;
            batch.w1_chunks = (int64_t) l1.chunks;
            batch.w1_groups = (int64_t) l1.groups;
            batch.w1_strips = (int64_t) l1.strips;
            batch.w2_base_off = w2_base;
            batch.w2_low_off = (int64_t) l2.low_codes_off;
            batch.w2_sc_off = (int64_t) l2.scales_off;
            batch.w2_chunks = (int64_t) l2.chunks;
            batch.w2_groups = (int64_t) l2.groups;
            batch.w2_strips = (int64_t) l2.strips;
            check(nc_moe_grouped_m1(batch, d_lat, d_act, d_out, d_done, d_rsum, err) && err.empty(),
                  "test_sm80_fp16_blockdot: nc_moe_grouped_m1 runs");
        }
        check(cudaDeviceSynchronize() == cudaSuccess, "test_sm80_fp16_blockdot: stream clean");
        Out o;
        o.act.resize(EH);
        o.out.resize(LD);
        o.rsum.resize(LD);
        check(cudaMemcpy(o.act.data(), d_act, EH * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(o.out.data(), d_out, LD * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
                  cudaMemcpy(o.rsum.data(), d_rsum, LD * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess,
              "test_sm80_fp16_blockdot: copy results");
        return o;
    };

    auto run_config = [&](const char* tag, const std::vector<uint8_t>& w1_codes, const std::vector<uint8_t>& w1_sc,
                          const std::vector<uint8_t>& w2_codes, const std::vector<uint8_t>& w2_sc,
                          const std::vector<float>& lat, const std::vector<float>* expect_act, float w2_tol) {
        slender::kernels::IntGroups d1, d2;
        slender::kernels::StripLayout l1, l2;
        std::vector<uint8_t> b1, b2;
        check(nc_mxfp4_pack_codestrips(w1_codes.data(), w1_sc.data(), EH, LD, d1, l1, b1, err) &&
                  nc_mxfp4_pack_codestrips(w2_codes.data(), w2_sc.data(), LD, EH, d2, l2, b2, err),
              "test_sm80_fp16_blockdot: col4 pack");
        std::vector<uint8_t> rec(b1);
        rec.insert(rec.end(), b2.begin(), b2.end());
        check(rec.size() <= max_rec, "test_sm80_fp16_blockdot: record fits");
        check(cudaMemcpy(d_bank, rec.data(), rec.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "test_sm80_fp16_blockdot: copy bank");
        int32_t one = 0;
        float onef = 1.0f;
        check(cudaMemcpy(d_ids, &one, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(d_wts, &onef, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess,
              "test_sm80_fp16_blockdot: copy ids/wts");
        for (bool indexed : {false, true}) {
            const Out a = run(0, indexed, lat, (int64_t) rec.size(), l1, l2, (int64_t) b1.size());
            const Out b = run(1, indexed, lat, (int64_t) rec.size(), l1, l2, (int64_t) b1.size());
            bool ok_act = true, ok_out = true, ok_rsum = true;
            for (int i = 0; i < EH; ++i) {
                ok_act = ok_act && near(a.act[i], b.act[i], 1e-6f) && std::isfinite(b.act[i]);
                if (expect_act != nullptr) ok_act = ok_act && a.act[i] == (*expect_act)[i] && b.act[i] == (*expect_act)[i];
            }
            for (int i = 0; i < LD; ++i) {
                ok_out = ok_out && near(a.out[i], b.out[i], w2_tol) && std::isfinite(b.out[i]);
                ok_rsum = ok_rsum && near(a.rsum[i], b.rsum[i], w2_tol) && std::isfinite(b.rsum[i]);
                ok_rsum = ok_rsum && near(a.rsum[i], a.out[i], 1e-6f);  // top_k=1, wt=1 -> routed sum == expert_out
            }
            check(ok_act, tag);
            check(ok_out, tag);
            check(ok_rsum, tag);
        }
    };

    // ---- mixed run: w1 all 16 codes, latent exact halves; w2 non-negative codes so rounding is not amplified ----
    {
        std::vector<uint8_t> w1_codes((size_t) EH * (LD / 2)), w1_sc((size_t) EH * (LD / 32));
        for (size_t i = 0; i < w1_codes.size(); ++i)
            w1_codes[i] = (uint8_t) (((i * 5 + 1) & 0x0F) | (((i * 11 + 7) & 0x0F) << 4));
        for (size_t i = 0; i < w1_sc.size(); ++i) w1_sc[i] = (uint8_t) (126 + (i % 3));
        std::vector<uint8_t> w2_codes((size_t) LD * (EH / 2)), w2_sc((size_t) LD * (EH / 32));
        const uint8_t kPos[4] = {0, 2, 4, 6};  // E2M1 +0, +1, +2, +4 -> no cancellation in the w2 dot
        for (size_t i = 0; i < w2_codes.size(); ++i)
            w2_codes[i] = (uint8_t) (kPos[(i * 3 + 1) & 3] | (kPos[(i * 7 + 2) & 3] << 4));
        for (size_t i = 0; i < w2_sc.size(); ++i) w2_sc[i] = (uint8_t) (126 + (i % 4));
        // {0.25, 0.5, 0.75, 1.0, 1.25}: exact FP16 values; w1 sums land in [0.75, 3.0] -> relu2 output is
        // non-trivial and unsaturated (act in [0.56, 8.82]); every intermediate sum stays exactly representable.
        std::vector<float> lat(LD);
        for (int j = 0; j < LD; ++j) lat[j] = 0.25f * (float) (1 + (j % 5));
        run_config("fp16 block-dot vs FP32 (mixed w1 codes): w1 clamped_relu2 and w2 (r^2 rounded to FP16) agree",
                   w1_codes, w1_sc, w2_codes, w2_sc, lat, nullptr, 5e-3f);
    }
    // ---- saturated run: w1 rows all +6/-6 with latent=2 -> act exactly 256/0; w2 all 16 codes -> both exact ----
    {
        std::vector<uint8_t> w1_codes((size_t) EH * (LD / 2)), w1_sc((size_t) EH * (LD / 32));
        std::vector<float> lat(LD, 2.0f);
        std::vector<float> expect((size_t) EH);
        for (int r = 0; r < EH; ++r) {
            for (int k = 0; k < LD / 2; ++k) w1_codes[(size_t) r * (LD / 2) + k] = (r & 1) ? 0x77 : 0xFF;  // +6/-6
            for (int k = 0; k < LD / 32; ++k) w1_sc[(size_t) r * (LD / 32) + k] = (uint8_t) (126 + ((r + k) & 1));
            expect[r] = (r & 1) ? 256.0f : 0.0f;
        }
        // w2 high nibbles (the only ones that multiply the non-zero w2 inputs x = 256, since act is non-zero on
        // odd hidden dims): all 16 codes appear, non-uniform so the 64-element dot does not cancel.  Low nibbles
        // cycle all 16 codes too.  Both w2 inputs {0, 256} and the dot are exact in FP16, so the paths must agree
        // exactly (and the outputs are non-zero: 9216..36864).
        std::vector<uint8_t> w2_codes((size_t) LD * (EH / 2)), w2_sc((size_t) LD * (EH / 32));
        for (size_t i = 0; i < w2_codes.size(); ++i) {
            const uint32_t hi = (i < 24) ? (uint32_t) ((i * 7) & 0x0F) : 6u;
            w2_codes[i] = (uint8_t) (((i * 5 + 1) & 0x0F) | (hi << 4));
        }
        for (size_t i = 0; i < w2_sc.size(); ++i) w2_sc[i] = (uint8_t) (126 + (i % 4));
        run_config("fp16 block-dot vs FP32 (saturated w1, all 16 w2 codes): w2 expert_out/routed_sum exact",
                   w1_codes, w1_sc, w2_codes, w2_sc, lat, &expect, 1e-6f);
    }

    nc_sm80_fp16_dot_set(-1);  // restore env/arch auto
    cudaFree(d_bank);
    cudaFree(d_lat);
    cudaFree(d_ids);
    cudaFree(d_wts);
    cudaFree(d_act);
    cudaFree(d_out);
    cudaFree(d_done);
    cudaFree(d_rsum);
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

// Phase 3A.7: the one-launch fused MoE router must reproduce the old four-kernel router sequence exactly
// (bitwise ids, weights, latent and raw gate logits):
//   old = nc_wide_read_rmsnorm + nc_linear(gate) + nc_moe_router_topk + nc_linear(down)
//   new = nc_moe_router_fused (same h_sc/score/key/weight arithmetic, mapped ids/weights + seq stamp,
//         self-resetting gate ticket).
// Covers: E=512/H=256/LD=768 production geometry with exact key ties (identical gate rows + equal biases),
// negative biases and mapped pinned outputs; E=8/top_k=2 synth-like; and a NaN-key case that must take the
// exact serial slow path.
void test_fused_router() {
    using namespace slender::nemochonk;
    std::string err;
    uint32_t seed = 0x9e3779b9u;
    auto rnd = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 8) & 0xFFFFFFu;
    };
    auto rf = [&rnd](float scale) { return ((float) (int) (rnd() % 20001u) - 10000.0f) * (scale * 1e-4f); };
    const float kScale = 3.16f;
    int case_idx = 0;
    auto run_case = [&](int H, int E, int LD, int TK, const char* tag, bool nan_case) {
        std::vector<uint16_t> h_gate((size_t) E * H), h_down((size_t) LD * H), h_norm((size_t) H);
        std::vector<float> h_bias((size_t) E), h_s0((size_t) H), h_s1((size_t) H), h_s2((size_t) H);
        for (auto& x : h_gate) x = bf16_bits(rf(0.5f));
        for (auto& x : h_down) x = bf16_bits(rf(0.5f));
        for (auto& x : h_norm) x = bf16_bits(0.5f + (float) (rnd() % 1000u) * 1e-3f);
        for (auto& x : h_bias) x = rf(1.0f) - 0.25f;  // negative and positive biases
        for (auto& x : h_s0) x = rf(1.5f);
        for (auto& x : h_s1) x = rf(1.5f);
        for (auto& x : h_s2) x = rf(1.5f);
        // Exact key ties: identical gate rows + identical biases -> the lowest expert index must win.
        auto copy_row = [&](int dst, int src) {
            for (int k = 0; k < H; ++k) h_gate[(size_t) dst * H + k] = h_gate[(size_t) src * H + k];
            h_bias[(size_t) dst] = h_bias[(size_t) src];
        };
        if (E >= 8) copy_row(5, 2);
        if (E >= 32) copy_row(17, 5);
        if (E > 400) {
            copy_row(200, 100);
            copy_row(300, 100);
            copy_row(400, 100);
        }
        // Push the tied groups' equal biases above every other expert's key (others have bias <= 0.75 and
        // score <= 1) so the exact ties are guaranteed to be selected and the lowest-index order is tested.
        if (E >= 8) {
            h_bias[2] = 2.0f;
            h_bias[5] = 2.0f;
        }
        if (E >= 32) h_bias[17] = 2.0f;
        if (E > 400) {
            h_bias[100] = 1.9f;
            h_bias[200] = 1.9f;
            h_bias[300] = 1.9f;
            h_bias[400] = 1.9f;
        }
        if (nan_case) {
            h_bias[0] = std::numeric_limits<float>::quiet_NaN();
            if (E > 7) h_bias[7] = std::numeric_limits<float>::quiet_NaN();
            if (E > 9) h_bias[9] = std::numeric_limits<float>::quiet_NaN();
        }
        uint16_t *d_gate = nullptr, *d_down = nullptr, *d_norm = nullptr;
        float *d_s0 = nullptr, *d_s1 = nullptr, *d_s2 = nullptr, *d_bias = nullptr, *d_hs = nullptr;
        float *d_logits_old = nullptr, *d_logits_new = nullptr, *d_lat_old = nullptr, *d_lat_new = nullptr;
        float *d_w_old = nullptr, *d_w_new = nullptr;
        int32_t *d_ids_old = nullptr, *d_ids_new = nullptr;
        uint32_t* d_gd = nullptr;
        int32_t* h_mids = nullptr;
        float* h_mwts = nullptr;
        uint32_t* h_mseq = nullptr;
        int32_t* d_mids = nullptr;
        float* d_mwts = nullptr;
        uint32_t* d_mseq = nullptr;
        auto ck = [&](cudaError_t e, const char* what) { check(e == cudaSuccess, what); };
        ck(cudaMalloc(&d_gate, h_gate.size() * sizeof(uint16_t)), tag);
        ck(cudaMalloc(&d_down, h_down.size() * sizeof(uint16_t)), tag);
        ck(cudaMalloc(&d_norm, h_norm.size() * sizeof(uint16_t)), tag);
        ck(cudaMalloc(&d_s0, h_s0.size() * sizeof(float)), tag);
        ck(cudaMalloc(&d_s1, h_s1.size() * sizeof(float)), tag);
        ck(cudaMalloc(&d_s2, h_s2.size() * sizeof(float)), tag);
        ck(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), tag);
        ck(cudaMalloc(&d_hs, h_s0.size() * sizeof(float)), tag);
        ck(cudaMalloc(&d_logits_old, (size_t) E * sizeof(float)), tag);
        ck(cudaMalloc(&d_logits_new, (size_t) E * sizeof(float)), tag);
        ck(cudaMalloc(&d_lat_old, (size_t) LD * sizeof(float)), tag);
        ck(cudaMalloc(&d_lat_new, (size_t) LD * sizeof(float)), tag);
        ck(cudaMalloc(&d_ids_old, (size_t) TK * sizeof(int32_t)), tag);
        ck(cudaMalloc(&d_ids_new, (size_t) TK * sizeof(int32_t)), tag);
        ck(cudaMalloc(&d_w_old, (size_t) TK * sizeof(float)), tag);
        ck(cudaMalloc(&d_w_new, (size_t) TK * sizeof(float)), tag);
        ck(cudaMalloc(&d_gd, sizeof(uint32_t)), tag);
        ck(cudaMemset(d_gd, 0, sizeof(uint32_t)), tag);
        ck(cudaHostAlloc((void**) &h_mids, (size_t) TK * sizeof(int32_t), cudaHostAllocMapped), tag);
        ck(cudaHostAlloc((void**) &h_mwts, (size_t) TK * sizeof(float), cudaHostAllocMapped), tag);
        ck(cudaHostAlloc((void**) &h_mseq, sizeof(uint32_t), cudaHostAllocMapped), tag);
        ck(cudaHostGetDevicePointer((void**) &d_mids, h_mids, 0), tag);
        ck(cudaHostGetDevicePointer((void**) &d_mwts, h_mwts, 0), tag);
        ck(cudaHostGetDevicePointer((void**) &d_mseq, h_mseq, 0), tag);
        std::memset(h_mseq, 0, sizeof(uint32_t));
        ck(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_down, h_down.data(), h_down.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_norm, h_norm.data(), h_norm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_s0, h_s0.data(), h_s0.size() * sizeof(float), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_s1, h_s1.data(), h_s1.size() * sizeof(float), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_s2, h_s2.data(), h_s2.size() * sizeof(float), cudaMemcpyHostToDevice), tag);
        ck(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice), tag);

        const float f0 = 0.5f, f1 = 0.3f, f2 = 0.2f, eps = 1e-5f;
        // --- old four-kernel sequence ---
        check(nc_wide_read_rmsnorm(d_s0, d_s1, d_s2, f0, f1, f2, d_norm, H, eps, d_hs, err, nullptr), tag);
        check(nc_linear(d_hs, d_gate, H, E, d_logits_old, err, nullptr), tag);
        check(nc_moe_router_topk(d_logits_old, d_bias, E, TK, kScale, d_ids_old, d_w_old, err, nullptr), tag);
        check(nc_linear(d_hs, d_down, H, LD, d_lat_old, err, nullptr), tag);
        ck(cudaStreamSynchronize(nullptr), tag);

        std::vector<float> c_logits_old((size_t) E), c_logits_new((size_t) E);
        std::vector<float> c_lat_old((size_t) LD), c_lat_new((size_t) LD);
        std::vector<float> c_w_old((size_t) TK), c_w_new((size_t) TK), c_mwts((size_t) TK);
        std::vector<int32_t> c_ids_old((size_t) TK), c_ids_new((size_t) TK), c_mids((size_t) TK);
        auto read_back = [&](const char* what) {
            ck(cudaMemcpy(c_logits_old.data(), d_logits_old, (size_t) E * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_logits_new.data(), d_logits_new, (size_t) E * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_lat_old.data(), d_lat_old, (size_t) LD * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_lat_new.data(), d_lat_new, (size_t) LD * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_w_old.data(), d_w_old, (size_t) TK * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_w_new.data(), d_w_new, (size_t) TK * sizeof(float), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_ids_old.data(), d_ids_old, (size_t) TK * sizeof(int32_t), cudaMemcpyDeviceToHost), what);
            ck(cudaMemcpy(c_ids_new.data(), d_ids_new, (size_t) TK * sizeof(int32_t), cudaMemcpyDeviceToHost), what);
        };

        // --- fused single launch: mapped path (mapped ids/weights + seq stamp) ---
        check(nc_moe_router_fused_ok(H, E, LD, TK), tag);
        const uint32_t seq_val = 0xC0FFEEu + (uint32_t) (++case_idx);
        check(nc_moe_router_fused(d_s0, d_s1, d_s2, f0, f1, f2, d_norm, H, eps, d_gate, d_down, E, LD, d_bias, TK,
                                  kScale, d_logits_new, d_lat_new, d_ids_new, d_w_new, d_mids, d_mwts, d_mseq,
                                  seq_val, d_gd, err, nullptr),
              tag);
        ck(cudaStreamSynchronize(nullptr), tag);
        read_back(tag);
        check(c_logits_old == c_logits_new, tag);          // gate GEMV bitwise identical
        check(c_lat_old == c_lat_new, tag);                // down GEMV bitwise identical
        check(c_ids_old == c_ids_new, tag);                // rank order + lowest-index tie-break
        check(std::memcmp(c_w_old.data(), c_w_new.data(), (size_t) TK * sizeof(float)) == 0, tag);
        for (int k = 0; k < TK; ++k) {
            c_mids[(size_t) k] = h_mids[k];
            c_mwts[(size_t) k] = h_mwts[k];
        }
        check(c_mids == c_ids_old, tag);                   // mapped pinned ids + seq-stamped publish
        check(std::memcmp(c_mwts.data(), c_w_old.data(), (size_t) TK * sizeof(float)) == 0, tag);
        check(*h_mseq == seq_val, tag);

        // ticket counter self-reset + repeatable second launch (graph-replay equivalent, no host writes)
        uint32_t gd = 1u;
        ck(cudaMemcpy(&gd, d_gd, sizeof(uint32_t), cudaMemcpyDeviceToHost), tag);
        check(gd == 0u, tag);
        std::memset(h_mseq, 0, sizeof(uint32_t));
        const uint32_t seq_val2 = 0xC0FFEEu + (uint32_t) (++case_idx);
        check(nc_moe_router_fused(d_s0, d_s1, d_s2, f0, f1, f2, d_norm, H, eps, d_gate, d_down, E, LD, d_bias, TK,
                                  kScale, d_logits_new, d_lat_new, d_ids_new, d_w_new, d_mids, d_mwts, d_mseq,
                                  seq_val2, d_gd, err, nullptr),
              tag);
        ck(cudaStreamSynchronize(nullptr), tag);
        read_back(tag);
        check(c_ids_old == c_ids_new, tag);
        check(std::memcmp(c_w_old.data(), c_w_new.data(), (size_t) TK * sizeof(float)) == 0, tag);
        check(*h_mseq == seq_val2, tag);

        cudaFree(d_gate);
        cudaFree(d_down);
        cudaFree(d_norm);
        cudaFree(d_s0);
        cudaFree(d_s1);
        cudaFree(d_s2);
        cudaFree(d_bias);
        cudaFree(d_hs);
        cudaFree(d_logits_old);
        cudaFree(d_logits_new);
        cudaFree(d_lat_old);
        cudaFree(d_lat_new);
        cudaFree(d_w_old);
        cudaFree(d_w_new);
        cudaFree(d_ids_old);
        cudaFree(d_ids_new);
        cudaFree(d_gd);
        cudaFreeHost(h_mids);
        cudaFreeHost(h_mwts);
        cudaFreeHost(h_mseq);
        ck(cudaDeviceSynchronize(), tag);
    };
    // production geometry (E=512, top_k=10, H=256, LD=768) with exact ties + mapped publish
    run_case(256, 512, 768, 10, "fused router 512/10: logits/ids/weights/latent/mapped exact vs old 4-kernel path", false);
    // synth-like geometry (E=8, top_k=2, H=128, LD=512)
    run_case(128, 8, 512, 2, "fused router 8/2 (synth): exact vs old 4-kernel path", false);
    // NaN keys: must take the exact serial slow path (NaN at the first unused index wins, other NaNs ignored)
    run_case(64, 16, 32, 4, "fused router NaN slow path: exact vs old serial top-k", true);
}

// ====================================================================================================================
// NC-4: CPU expert pool (lossless AVX-VNNI vpdpwssd) and router lookahead.  CPU-only.
//
// Synthetic Col4Interleaved MXFP4 experts are built through slender::kernels::cs_from_mxfp4 at the 95B geometry
// (W1 [EH=4096, LH=768], W2 [LH=768, EH=4096]).  All references read the ORIGINAL row-major E2M1/E8M0 arrays, so the
// CodeStrips packing is validated too.  Three independent references:
//   * FP32 block-FMA ("W4A16"): y[r] = sum_chunks fmaf(chunk_acc, 0.5*E8M0, y[r]),
//     chunk_acc = sum_{c=0..31} fmaf(table[code], x[col], chunk_acc); h = relu2(W1) with raw floats; then W2.
//   * exact scalar: per-32 int64 dot of the E2M1 table x int16 activation q, then fmaf((float)dot*xsc, 0.5*E8M0, acc),
//     the same activation quantiser and relu2; on the int16 grid (x = q*2^-10, amax 32767) the kernel must be
//     bit-identical to this reference (0.0).
//   * lookahead: scores[e] = sigmoid(dot(gate[e], h)) + bias[e] in double, top-K descending, lower id wins ties.
// ====================================================================================================================

constexpr int kCpuEh = 4096;  // expert hidden dim (W1 rows, W2 cols)
constexpr int kCpuLh = 768;   // expert latent dim (W1 cols, W2 rows)

// Exact 2x E2M1 codebook: true weight = table[code] * 0.5 * 2^(E8M0 - 127).
constexpr int8_t kCpuE2m1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

float cpu_e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : ((uint32_t) b << 23);
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool cpu_has_avx_vnni_cpuid() {
#if defined(_MSC_VER)
    int r[4] = {0, 0, 0, 0};
    __cpuidex(r, 0, 0);
    if (r[0] < 7) return false;
    __cpuidex(r, 7, 1);
    return (r[0] & (1 << 4)) != 0;  // CPUID.(EAX=07H, ECX=01H):EAX[4] = AVX-VNNI (VEX)
#else
    return false;
#endif
}

// BF16 bits -> FP32 (exact widening), GPU bf16_round, model relu2 (nc_kernels.cu k_clamped_relu2 / M1 path):
//   clamped = 16*tanh(v/16); if (bf16_clamp) clamped = bf16_round(clamped); r = max(clamped, 0); out = r*r.
float cpu_bf16_round(float x) {
    uint32_t b = 0;
    std::memcpy(&b, &x, sizeof(b));
    b = b + 0x7FFFu + ((b >> 16) & 1u);
    b &= 0xFFFF0000u;
    float out = 0.0f;
    std::memcpy(&out, &b, sizeof(out));
    return out;
}

float cpu_relu2_ref(float v, bool bf16_clamp) {
    // v * (1/16) is exact for normal v (a power-of-two multiply), so this is the same argument as v / 16; written
    // the way the pool kernel writes it so tanhf sees identical bits.
    float clamped = 16.0f * std::tanhf(v * (1.0f / 16.0f));
    if (bf16_clamp) clamped = cpu_bf16_round(clamped);
    const float r = (clamped > 0.0f) ? clamped : 0.0f;
    return r * r;
}

// A multiply that cannot be contracted into the following add (the pool rounds value*weight into per-job scratch,
// then adds the scratch values in job order).
float cpu_mul_rn(float a, float b) {
    volatile float t = a * b;
    return t;
}

// Per-32-block symmetric int16 activation quantiser: xsc = amax/32767, q = lrint(x/xsc) clamped to +-32767.
void cpu_quant16_ref(const float* x, int64_t n, int16_t* q, float* sc) {
    const int64_t nch = n / 32;
    for (int64_t ch = 0; ch < nch; ++ch) {
        const float* s = x + ch * 32;
        int16_t* d = q + ch * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(s[i]);
            if (a > amax) amax = a;
        }
        const float scv = (amax > 0.0f) ? (amax / 32767.0f) : 0.0f;
        const float inv = (scv > 0.0f) ? (1.0f / scv) : 0.0f;
        sc[ch] = scv;
        for (int i = 0; i < 32; ++i) {
            long v = std::lrintf(s[i] * inv);
            if (v > 32767) v = 32767;
            else if (v < -32767) v = -32767;
            d[i] = (int16_t) v;
        }
    }
}

// One int16-grid activation vector: q random in [-32767, 32767] with q[0]=+32767, q[1]=-32767 per 32-block (so the
// block amax is exactly 32767 * 2^-10 and the quantiser must reproduce q and xsc == 2^-10).
void cpu_fill_grid(std::vector<int16_t>& q, std::mt19937& rng) {
    std::uniform_int_distribution<int> d(-32767, 32767);
    for (size_t ch = 0; ch < q.size() / 32; ++ch) {
        for (int i = 0; i < 32; ++i) q[ch * 32 + (size_t) i] = (int16_t) d(rng);
        q[ch * 32 + 0] = 32767;
        q[ch * 32 + 1] = -32767;
    }
}

double cpu_max_abs_diff(const float* a, const float* b, size_t n) {
    double d = 0.0;
    for (size_t i = 0; i < n; ++i) d = std::max(d, (double) std::fabs((double) a[i] - (double) b[i]));
    return d;
}

double cpu_max_abs(const float* a, size_t n) {
    double d = 0.0;
    for (size_t i = 0; i < n; ++i) d = std::max(d, (double) std::fabs((double) a[i]));
    return d;
}

// Row-major source arrays + the packed [W1 col4 buffer][W2 col4 buffer] record.
struct CpuSynthRecord {
    int64_t eh = 0, lh = 0;
    std::vector<uint8_t> w1_codes, w1_scales, w2_codes, w2_scales;
    std::vector<uint8_t> rec;
    slender::kernels::StripLayout w1_layout, w2_layout;
};

void cpu_build_synth_record(CpuSynthRecord& r, int64_t eh, int64_t lh, int e8m0_lo, int e8m0_hi, uint32_t seed) {
    r.eh = eh;
    r.lh = lh;
    std::mt19937 rng(seed);
    auto fill_codes = [&](std::vector<uint8_t>& v, int64_t rows, int64_t cols) {
        v.resize((size_t) (rows * (cols / 2)));
        std::uniform_int_distribution<int> d(0, 255);  // two random E2M1 codes per byte
        for (auto& b : v) b = (uint8_t) d(rng);
    };
    auto fill_scales = [&](std::vector<uint8_t>& v, int64_t rows, int64_t cols) {
        v.resize((size_t) (rows * (cols / 32)));
        std::uniform_int_distribution<int> d(e8m0_lo, e8m0_hi);
        for (auto& s : v) s = (uint8_t) d(rng);
    };
    fill_codes(r.w1_codes, eh, lh);
    fill_scales(r.w1_scales, eh, lh);
    fill_codes(r.w2_codes, lh, eh);
    fill_scales(r.w2_scales, lh, eh);

    slender::kernels::IntGroups d1, d2;
    std::vector<uint8_t> b1, b2;
    std::string err;
    check(slender::kernels::cs_from_mxfp4(r.w1_codes.data(), r.w1_scales.data(), eh, lh,
                                          slender::kernels::CodeOrder::Col4Interleaved, d1, r.w1_layout, b1, err),
          "NC-4 test: synthetic W1 [4096,768] packs into Col4Interleaved CodeStrips");
    check(slender::kernels::cs_from_mxfp4(r.w2_codes.data(), r.w2_scales.data(), lh, eh,
                                          slender::kernels::CodeOrder::Col4Interleaved, d2, r.w2_layout, b2, err),
          "NC-4 test: synthetic W2 [768,4096] packs into Col4Interleaved CodeStrips");
    check(r.w1_layout.rows == eh && r.w1_layout.cols == lh && r.w1_layout.strips == 256 && r.w1_layout.chunks == 24 &&
              r.w2_layout.rows == lh && r.w2_layout.cols == eh && r.w2_layout.strips == 48 && r.w2_layout.chunks == 128,
          "NC-4 test: 95B expert geometry is W1 strips=256 chunks=24, W2 strips=48 chunks=128");
    check(r.w1_layout.total_bytes == 1671168ull && r.w2_layout.total_bytes == 1671168ull,
          "NC-4 test: both col4 buffers are 1,671,168 bytes (record = 3,342,336 B)");
    r.rec.resize((size_t) (r.w1_layout.total_bytes + r.w2_layout.total_bytes));
    std::memcpy(r.rec.data(), b1.data(), b1.size());
    std::memcpy(r.rec.data() + r.w1_layout.total_bytes, b2.data(), b2.size());
}

// FP32 block-FMA reference ("W4A16"): per chunk, chunk_acc = sum_{c=0..31} fmaf(table[code], x[col], chunk_acc) in
// column order, then acc = fmaf(chunk_acc, 0.5*E8M0, acc).  This is the arithmetic the GPU W4A16 path uses.
void cpu_gemv_raw_ref(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int64_t rows, int64_t cols,
                      const float* x, float* y) {
    const int64_t code_stride = cols / 2, scale_stride = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* crow = codes.data() + r * code_stride;
        const uint8_t* srow = scales.data() + r * scale_stride;
        float acc = 0.0f;
        for (int64_t ch = 0; ch < cols / 32; ++ch) {
            float chunk = 0.0f;
            for (int c = 0; c < 32; ++c) {
                const int64_t col = ch * 32 + c;
                const uint8_t byte = crow[col >> 1];
                const uint8_t code = (col & 1) ? (uint8_t) ((byte >> 4) & 0x0Fu) : (uint8_t) (byte & 0x0Fu);
                chunk = std::fmaf((float) kCpuE2m1[code], x[col], chunk);
            }
            acc = std::fmaf(chunk, cpu_e8m0_to_f32(srow[ch]) * 0.5f, acc);
        }
        y[r] = acc;
    }
}

// Exact scalar reference for the int16 activation path: per-32 int64 dot of the E2M1 table x int16 q, then
// acc = fmaf((float)dot * xsc, 0.5*E8M0, acc) in FP32 (the same per-chunk FMA order as the kernel).  The int64 dot
// is the integer sum; on the int16 grid the kernel's int32 vpdpwssd sum and this int64 sum are identical.
void cpu_gemv_exact_ref(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int64_t rows, int64_t cols,
                        const int16_t* q, const float* xsc, float* y) {
    const int64_t code_stride = cols / 2, scale_stride = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* crow = codes.data() + r * code_stride;
        const uint8_t* srow = scales.data() + r * scale_stride;
        float acc = 0.0f;
        for (int64_t ch = 0; ch < cols / 32; ++ch) {
            int64_t dot = 0;
            for (int c = 0; c < 32; ++c) {
                const int64_t col = ch * 32 + c;
                const uint8_t byte = crow[col >> 1];
                const uint8_t code = (col & 1) ? (uint8_t) ((byte >> 4) & 0x0Fu) : (uint8_t) (byte & 0x0Fu);
                dot += (int64_t) kCpuE2m1[code] * (int64_t) q[col];
            }
            const float t = cpu_mul_rn((float) dot, xsc[ch]);
            const float wsc = cpu_e8m0_to_f32(srow[ch]) * 0.5f;
            acc = std::fmaf(t, wsc, acc);
        }
        y[r] = acc;
    }
}

// Two-term int16 activation quantiser reference, mirroring NcCpuExpertPool's quant16x2_range exactly:
//   s1 = amax/32767, q1 = lrint(x/s1); rem = x - (float)q1*s1; s2 = max|rem|/32767, q2 = lrint(rem/s2).
void cpu_quant16x2_ref(const float* x, int64_t n, int16_t* q1, int16_t* q2, float* s1, float* s2) {
    const int64_t nch = n / 32;
    for (int64_t ch = 0; ch < nch; ++ch) {
        const float* xs = x + ch * 32;
        int16_t* d1 = q1 + ch * 32;
        int16_t* d2 = q2 + ch * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(xs[i]);
            if (a > amax) amax = a;
        }
        const float sc1 = (amax > 0.0f) ? (amax / 32767.0f) : 0.0f;
        const float inv1 = (sc1 > 0.0f) ? (1.0f / sc1) : 0.0f;
        s1[ch] = sc1;
        float rem[32] = {};
        for (int i = 0; i < 32; ++i) {
            long v = std::lrintf(xs[i] * inv1);
            if (v > 32767) v = 32767;
            else if (v < -32767) v = -32767;
            d1[i] = (int16_t) v;
            const float prod = cpu_mul_rn((float) v, sc1);
            rem[i] = xs[i] - prod;
        }
        float amax2 = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(rem[i]);
            if (a > amax2) amax2 = a;
        }
        const float sc2 = (amax2 > 0.0f) ? (amax2 / 32767.0f) : 0.0f;
        const float inv2 = (sc2 > 0.0f) ? (1.0f / sc2) : 0.0f;
        s2[ch] = sc2;
        for (int i = 0; i < 32; ++i) {
            long v = std::lrintf(rem[i] * inv2);
            if (v > 32767) v = 32767;
            else if (v < -32767) v = -32767;
            d2[i] = (int16_t) v;
        }
    }
}

// Two-term exact scalar reference: per-32 int64 dot for both int16 terms, then the kernel's per-chunk FP32 FMA order
// (c = float(dot1)*s1 + float(dot2)*s2 computed with separate rounded multiplies, acc = fmaf(c, 0.5*E8M0, acc)).
void cpu_gemv_exact2_ref(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int64_t rows,
                         int64_t cols, const int16_t* q1, const int16_t* q2, const float* s1, const float* s2,
                         float* y) {
    const int64_t code_stride = cols / 2, scale_stride = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* crow = codes.data() + r * code_stride;
        const uint8_t* srow = scales.data() + r * scale_stride;
        float acc = 0.0f;
        for (int64_t ch = 0; ch < cols / 32; ++ch) {
            int64_t dot1 = 0, dot2 = 0;
            for (int c = 0; c < 32; ++c) {
                const int64_t col = ch * 32 + c;
                const uint8_t byte = crow[col >> 1];
                const uint8_t code = (col & 1) ? (uint8_t) ((byte >> 4) & 0x0Fu) : (uint8_t) (byte & 0x0Fu);
                const int64_t tw = (int64_t) kCpuE2m1[code];
                dot1 += tw * (int64_t) q1[col];
                dot2 += tw * (int64_t) q2[col];
            }
            const float t1 = cpu_mul_rn((float) dot1, s1[ch]);
            const float t2 = cpu_mul_rn((float) dot2, s2[ch]);
            const float csum = t1 + t2;
            const float wsc = cpu_e8m0_to_f32(srow[ch]) * 0.5f;
            acc = std::fmaf(csum, wsc, acc);
        }
        y[r] = acc;
    }
}

// Full-chain references: W1 -> model relu2 -> W2, route weight 1.0.
void cpu_chain_raw_ref(const CpuSynthRecord& r, const float* x, bool bf16_clamp, float* out) {
    std::vector<float> h((size_t) r.eh);
    cpu_gemv_raw_ref(r.w1_codes, r.w1_scales, r.eh, r.lh, x, h.data());
    for (int64_t i = 0; i < r.eh; ++i) h[(size_t) i] = cpu_relu2_ref(h[(size_t) i], bf16_clamp);
    cpu_gemv_raw_ref(r.w2_codes, r.w2_scales, r.lh, r.eh, h.data(), out);
}

void cpu_chain_exact_ref(const CpuSynthRecord& r, const float* x, bool bf16_clamp, float* out) {
    std::vector<int16_t> q1((size_t) r.lh), q2((size_t) r.lh);
    std::vector<float> s1((size_t) (r.lh / 32)), s2((size_t) (r.lh / 32));
    cpu_quant16x2_ref(x, r.lh, q1.data(), q2.data(), s1.data(), s2.data());
    std::vector<float> h((size_t) r.eh);
    cpu_gemv_exact2_ref(r.w1_codes, r.w1_scales, r.eh, r.lh, q1.data(), q2.data(), s1.data(), s2.data(), h.data());
    for (int64_t i = 0; i < r.eh; ++i) h[(size_t) i] = cpu_relu2_ref(h[(size_t) i], bf16_clamp);
    std::vector<int16_t> hq1((size_t) r.eh), hq2((size_t) r.eh);
    std::vector<float> hs1((size_t) (r.eh / 32)), hs2((size_t) (r.eh / 32));
    cpu_quant16x2_ref(h.data(), r.eh, hq1.data(), hq2.data(), hs1.data(), hs2.data());
    cpu_gemv_exact2_ref(r.w2_codes, r.w2_scales, r.lh, r.eh, hq1.data(), hq2.data(), hs1.data(), hs2.data(), out);
}

void test_cpu_expert() {
    using slender::nemochonk::NcCpuExpertJob;
    using slender::nemochonk::NcCpuExpertPool;
    using slender::nemochonk::nc_cpu_expert_gemv_col4;

    // Records A/B/C: E8M0 scales uniform in [118,121] (real bank records sit at 119..122: W1 mean 116.9 with a low
    // tail, W2 mean 120.4).  Record D: E8M0 [116,119], one step lower, used for the tight full-chain random-x
    // check (the per-32 int16 quantisation of the W2 input h makes the full-chain error scale steeply with the
    // weight magnitude; see the bounds below).
    const int e8m0_lo = 118, e8m0_hi = 121;
    CpuSynthRecord ra, rb, rc, rd;
    cpu_build_synth_record(ra, kCpuEh, kCpuLh, e8m0_lo, e8m0_hi, 0x4E433441u);
    cpu_build_synth_record(rb, kCpuEh, kCpuLh, e8m0_lo, e8m0_hi, 0x4E433442u);
    cpu_build_synth_record(rc, kCpuEh, kCpuLh, e8m0_lo, e8m0_hi, 0x4E433443u);
    cpu_build_synth_record(rd, kCpuEh, kCpuLh, 116, 119, 0x4E433444u);

    NcCpuExpertPool pool;
    std::printf("\n--- NC-4 CPU expert pool: num_threads=%d avx_vnni=%d (CPUID 7.1 EAX[4]=%d) ---\n", pool.num_threads(),
                pool.avx_vnni() ? 1 : 0, cpu_has_avx_vnni_cpuid() ? 1 : 0);
    check(pool.num_threads() >= 1, "NC-4 pool has at least one worker thread");
    check(!pool.avx_vnni() || cpu_has_avx_vnni_cpuid(),
          "NC-4 pool only reports AVX-VNNI when CPUID leaf 7 subleaf 1 EAX bit 4 is set");
    const bool have_vnni = pool.avx_vnni();

    std::mt19937 rng(0xC0FFEEu);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x_lh((size_t) kCpuLh), x_eh((size_t) kCpuEh);
    for (auto& v : x_lh) v = uni(rng);
    for (auto& v : x_eh) v = uni(rng);

    // ---- per-matrix checks through the test/bench hook: one matrix alone with the pool's own int16 quantisation +
    //      per-chunk FP32 FMA (W1 with random FP32 x; W2 with random FP32 h; W1 on an int16 grid). ----
    auto run_matrix = [&](const char* what, const uint8_t* buf, const slender::kernels::StripLayout& layout,
                          const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, const float* x,
                          const std::vector<int16_t>* grid_q, const float* grid_sc, double* out_diff) {
        const int64_t rows = layout.rows;
        std::vector<float> ref((size_t) rows), y((size_t) rows), y_avx2((size_t) rows);
        const bool grid = (grid_q != nullptr);
        if (grid) cpu_gemv_exact_ref(codes, scales, rows, layout.cols, grid_q->data(), grid_sc, ref.data());
        else cpu_gemv_raw_ref(codes, scales, rows, layout.cols, x, ref.data());
        const double mag = cpu_max_abs(ref.data(), (size_t) rows);
        if (have_vnni) {
            check(nc_cpu_expert_gemv_col4(buf, layout, x, true, y.data()),
                  "NC-4 per-matrix hook: AVX-VNNI run succeeds");
            check(nc_cpu_expert_gemv_col4(buf, layout, x, false, y_avx2.data()),
                  "NC-4 per-matrix hook: AVX2 fallback run succeeds");
            check(std::memcmp(y.data(), y_avx2.data(), (size_t) rows * sizeof(float)) == 0,
                  "NC-4 per-matrix: AVX2 madd_epi16 fallback is bit-identical to vpdpwssd");
        } else {
            check(nc_cpu_expert_gemv_col4(buf, layout, x, false, y.data()),
                  "NC-4 per-matrix hook: AVX2 fallback run succeeds");
        }
        const double diff = cpu_max_abs_diff(y.data(), ref.data(), (size_t) rows);
        std::printf("NC-4 %-8s %-10s: max|ref|=%.4f max|kernel-ref|=%.3e\n", what, grid ? "int16-grid" : "random-f32",
                    mag, diff);
        *out_diff = diff;
    };

    double d = 0.0;
    run_matrix("W1 alone", ra.rec.data(), ra.w1_layout, ra.w1_codes, ra.w1_scales, x_lh.data(), nullptr, nullptr, &d);
    check(d <= 5e-5, "NC-4 W1 alone [4096,768] with random FP32 x: max abs diff <= 5e-5 (P1a vpdpwssd vs W4A16)");
    run_matrix("W2 alone", ra.rec.data() + ra.w1_layout.total_bytes, ra.w2_layout, ra.w2_codes, ra.w2_scales,
               x_eh.data(), nullptr, nullptr, &d);
    check(d <= 5e-5, "NC-4 W2 alone [768,4096] with random FP32 h: max abs diff <= 5e-5 (P1a vpdpwssd vs W4A16)");

    // int16 grid for the W1-alone check: x = q*2^-10, q random in +-32767 with q[0]=+32767, q[1]=-32767 per block.
    std::vector<int16_t> qg((size_t) kCpuLh);
    cpu_fill_grid(qg, rng);
    std::vector<float> xg((size_t) kCpuLh);
    for (size_t i = 0; i < xg.size(); ++i) xg[i] = (float) qg[i] * (1.0f / 1024.0f);
    std::vector<int16_t> qg_ref((size_t) kCpuLh);
    std::vector<float> scg_ref((size_t) (kCpuLh / 32));
    cpu_quant16_ref(xg.data(), kCpuLh, qg_ref.data(), scg_ref.data());
    int qmis = 0, scmis = 0;
    for (int64_t i = 0; i < kCpuLh; ++i)
        if (qg_ref[(size_t) i] != qg[(size_t) i]) ++qmis;
    for (int64_t ch = 0; ch < kCpuLh / 32; ++ch)
        if (scg_ref[(size_t) ch] != (1.0f / 1024.0f)) ++scmis;
    check(qmis == 0 && scmis == 0,
          "NC-4 int16 grid: the per-32 quantiser reproduces q exactly and xsc == 2^-10 (0 mismatches)");
    run_matrix("W1 alone", ra.rec.data(), ra.w1_layout, ra.w1_codes, ra.w1_scales, xg.data(), &qg, scg_ref.data(), &d);
    check(d == 0.0, "NC-4 W1 alone on the int16 grid: bit-identical (0.0) to the exact scalar reference");

    // ---- full-chain checks: W1 -> model relu2 -> W2, weight 1.0, through run_expert_col4_vpdpwssd. ----
    // The kernel uses the TWO-TERM int16 activation (q1*s1 + q2*s2); the second term makes the representation error
    // ~1e-9 relative, so the full chain is compared directly against the raw FP32 ("W4A16") chain and must stay
    // inside the same <= 5e-5 budget as the per-matrix P1a checks.  The single-term exact scalar chain is printed
    // only as a diagnostic (it includes the larger single-int16 activation error and is not the kernel's reference).
    std::vector<float> out_ref((size_t) kCpuLh), out((size_t) kCpuLh), out_true((size_t) kCpuLh);
    cpu_chain_raw_ref(ra, x_lh.data(), true, out_ref.data());
    pool.run_expert_col4_vpdpwssd(ra.rec.data(), ra.w1_layout, ra.w2_layout, x_lh.data(), true, out.data());
    out_true = out;
    d = cpu_max_abs_diff(out.data(), out_ref.data(), (size_t) kCpuLh);
    std::printf("NC-4 full chain random-f32  bf16_clamp=1 vs raw FP32 chain: max|ref|=%.4f max|kernel-ref|=%.3e "
                "(target <=5e-5)\n",
                cpu_max_abs(out_ref.data(), (size_t) kCpuLh), d);
    check(d <= 5e-5,
          "NC-4 full chain [4096->768] with random FP32 x and E8M0 118..121: max abs diff vs raw FP32 chain <= 5e-5");
    {
        cpu_chain_exact_ref(ra, x_lh.data(), true, out_ref.data());
        const double de = cpu_max_abs_diff(out.data(), out_ref.data(), (size_t) kCpuLh);
        std::printf("NC-4 full chain random-f32  bf16_clamp=1 vs two-term exact scalar chain (informational, "
                    "isolates per-32 int16 activation error): %.3e\n", de);
    }

    // bf16_clamp=false: raw FP32 chain without the bf16 rounding step; the flag must actually change the output.
    cpu_chain_raw_ref(ra, x_lh.data(), false, out_ref.data());
    pool.run_expert_col4_vpdpwssd(ra.rec.data(), ra.w1_layout, ra.w2_layout, x_lh.data(), false, out.data());
    d = cpu_max_abs_diff(out.data(), out_ref.data(), (size_t) kCpuLh);
    std::printf("NC-4 full chain random-f32  bf16_clamp=0 vs raw FP32 chain: max|kernel-ref|=%.3e (target <=5e-5)\n", d);
    check(d <= 5e-5, "NC-4 full chain with bf16_clamp=false: max abs diff vs raw FP32 chain <= 5e-5");
    check(std::memcmp(out.data(), out_true.data(), (size_t) kCpuLh * sizeof(float)) != 0,
          "NC-4 bf16_clamp flag changes the output (bf16_round of the clamped relu2 value is applied when true)");

    // Tight full-chain random-x check on the lower-scale record D.
    cpu_chain_raw_ref(rd, x_lh.data(), true, out_ref.data());
    pool.run_expert_col4_vpdpwssd(rd.rec.data(), rd.w1_layout, rd.w2_layout, x_lh.data(), true, out.data());
    d = cpu_max_abs_diff(out.data(), out_ref.data(), (size_t) kCpuLh);
    std::printf("NC-4 full chain random-f32  bf16_clamp=1 vs raw FP32 chain (E8M0 116..119): max|ref|=%.4f "
                "max|kernel-ref|=%.3e (target <=5e-5)\n",
                cpu_max_abs(out_ref.data(), (size_t) kCpuLh), d);
    check(d <= 5e-5, "NC-4 full chain with random FP32 x and E8M0 116..119: max abs diff <= 5e-5");

    // Full chain on the int16 grid: the W1 input is exactly q*2^-10 (quantiser exact), W2's input h is quantised to
    // int16 exactly like the kernel; the scalar exact reference includes that same per-32 quantisation, so the
    // integer kernel must match it bit-for-bit (0.0), including relu2's bf16 rounding and the W2 chunk FMA order.
    cpu_chain_exact_ref(ra, xg.data(), true, out_ref.data());
    pool.run_expert_col4_vpdpwssd(ra.rec.data(), ra.w1_layout, ra.w2_layout, xg.data(), true, out.data());
    d = cpu_max_abs_diff(out.data(), out_ref.data(), (size_t) kCpuLh);
    std::printf("NC-4 full chain int16-grid  bf16_clamp=1: max|ref|=%.4f max|kernel-exact ref|=%.3e (target ==0)\n",
                cpu_max_abs(out_ref.data(), (size_t) kCpuLh), d);
    check(d == 0.0, "NC-4 full chain on the int16 grid: bit-identical (0.0) to the exact scalar reference");

    // ---- multi-job: run_layer sums the per-job weighted outputs in job order; compare with the job-order sum of
    //      single-expert runs (weight 1.0), for num_jobs = 1..3. ----
    std::vector<float> single[3];
    const uint8_t* recs[3] = {ra.rec.data(), rb.rec.data(), rc.rec.data()};
    for (int j = 0; j < 3; ++j) {
        single[j].assign((size_t) kCpuLh, 0.0f);
        pool.run_expert_col4_vpdpwssd(recs[j], ra.w1_layout, ra.w2_layout, x_lh.data(), true, single[j].data());
    }
    // 1 job, weight 1.0: identical to the single-expert run.
    {
        NcCpuExpertJob job;
        job.rec = recs[0];
        job.route_weight = 1.0f;
        std::vector<float> sum_out((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(&job, 1, ra.w1_layout, ra.w2_layout, x_lh.data(), true, sum_out.data());
        check(std::memcmp(sum_out.data(), single[0].data(), (size_t) kCpuLh * sizeof(float)) == 0,
              "NC-4 multi-job: num_jobs=1, weight 1.0 is bit-identical to run_expert_col4_vpdpwssd");
    }
    // 2 and 3 jobs with non-trivial weights; and 3 jobs with weight 1.0 (plain job-order sum).
    const float w_mixed[3] = {0.5f, 1.25f, 2.0f};
    for (int pass = 0; pass < 2; ++pass) {
        const bool plain = (pass == 1);
        const int nj_lo = plain ? 3 : 2;
        for (int nj = nj_lo; nj <= 3; ++nj) {
            NcCpuExpertJob jobs[3];
            for (int j = 0; j < nj; ++j) {
                jobs[j].rec = recs[j];
                jobs[j].route_weight = plain ? 1.0f : w_mixed[j];
            }
            std::vector<float> sum_out((size_t) kCpuLh, 0.0f), sum_ref((size_t) kCpuLh, 0.0f);
            pool.run_layer_col4_vpdpwssd(jobs, nj, ra.w1_layout, ra.w2_layout, x_lh.data(), true, sum_out.data());
            for (int r = 0; r < kCpuLh; ++r) {
                float s = 0.0f;
                for (int j = 0; j < nj; ++j) {
                    const float t = plain ? single[j][(size_t) r]
                                          : cpu_mul_rn(single[j][(size_t) r], w_mixed[j]);
                    s = s + t;
                }
                sum_ref[(size_t) r] = s;
            }
            const double dm = cpu_max_abs_diff(sum_out.data(), sum_ref.data(), (size_t) kCpuLh);
            std::printf("NC-4 multi-job num_jobs=%d weight=%s: max|layer - job-order sum of single runs|=%.3e\n", nj,
                        plain ? "1.0" : "0.5/1.25/2.0", dm);
            check(dm <= 1e-6,
                  "NC-4 multi-job: layer sum equals the job-order sum of single-expert runs (<= 1e-6)");
        }
    }
    // job order matters for the float sum: reversing the job order must still match the job-order reference.
    {
        NcCpuExpertJob jobs[2];
        jobs[0].rec = recs[1];
        jobs[0].route_weight = 1.25f;
        jobs[1].rec = recs[0];
        jobs[1].route_weight = 0.5f;
        std::vector<float> sum_out((size_t) kCpuLh, 0.0f), sum_ref((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(jobs, 2, ra.w1_layout, ra.w2_layout, x_lh.data(), true, sum_out.data());
        for (int r = 0; r < kCpuLh; ++r) {
            float s = 0.0f;
            s = s + cpu_mul_rn(single[1][(size_t) r], 1.25f);
            s = s + cpu_mul_rn(single[0][(size_t) r], 0.5f);
            sum_ref[(size_t) r] = s;
        }
        const double dm = cpu_max_abs_diff(sum_out.data(), sum_ref.data(), (size_t) kCpuLh);
        std::printf("NC-4 multi-job reversed order [B*1.25, A*0.5]: max|layer - job-order sum|=%.3e\n", dm);
        check(dm <= 1e-6, "NC-4 multi-job: reversed job order matches the job-order reference (<= 1e-6)");
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Phase 3B.5c: wave/subset parity, spin/park, primary-first thread selection, P9 counters + residual helper
// ----------------------------------------------------------------------------------------------------------------
void test_cpu_pool_wave_park_topology() {
    using slender::nemochonk::NcCpuExpertJob;
    using slender::nemochonk::NcCpuExpertPool;
    using slender::nemochonk::NcCpuPoolProf;
    using slender::nemochonk::nc_cpu_detect_p_core_groups;
    using slender::nemochonk::nc_cpu_order_primary_first;
    using slender::nemochonk::nc_cpu_pool_cpus;
    using slender::nemochonk::nc_p9_bucket_residual_pct;
    using slender::nemochonk::nc_p9_bucket_residual_us;

    // ---- primary-first topology policy ----
    {
        const std::vector<int> expect = {0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15};
        const std::vector<std::vector<int>> pairs = {{0, 1}, {2, 3}, {4, 5}, {6, 7},
                                                     {8, 9}, {10, 11}, {12, 13}, {14, 15}};
        check(nc_cpu_order_primary_first(pairs) == expect,
              "NC-4 topology: primary-first order of 8 SMT-pair cores is evens then odds (8T = one thread per core)");
        check(nc_cpu_order_primary_first({{0, 1}, {2}, {3, 4}}) == std::vector<int>({0, 2, 3, 1, 4}),
              "NC-4 topology: primary-first order handles mixed SMT/uniform core groups");
        const std::vector<std::vector<int>> groups = nc_cpu_detect_p_core_groups();
        const std::vector<int> order = nc_cpu_order_primary_first(groups);
        check(!groups.empty() && !order.empty(), "NC-4 topology: P-core groups detected on this machine");
        bool firsts = order.size() >= groups.size();
        for (size_t k = 0; firsts && k < groups.size(); ++k) firsts = (order[k] == groups[k].front());
        check(firsts, "NC-4 topology: first P-core-group-count CPUs are the primaries (one per physical core)");
        // 8T policy: the first 8 CPUs must be one per physical core (distinct core groups) on this machine.
        const std::vector<int> p8 = nc_cpu_pool_cpus(8);
        const size_t want8 = std::min<size_t>(8, order.size());
        check(p8.size() == want8 && std::equal(p8.begin(), p8.end(), order.begin()),
              "NC-4 topology: pool cpu list = primary-first order truncated to the thread count");
        std::vector<int> group_of(64, -1);
        for (size_t g = 0; g < groups.size(); ++g)
            for (int id : groups[g])
                if (id >= 0 && id < 64) group_of[(size_t) id] = (int) g;
        bool distinct = true;
        for (size_t i = 0; i < p8.size() && distinct; ++i) {
            if (group_of[(size_t) p8[i]] < 0) {
                distinct = false;
                break;
            }
            for (size_t j = 0; j < i; ++j)
                if (group_of[(size_t) p8[j]] == group_of[(size_t) p8[i]]) distinct = false;
        }
        check(distinct, "NC-4 topology: an 8-thread pool takes 8 distinct physical P-cores (not 4 cores x HT)");
        const std::vector<int> auto_cpus = nc_cpu_pool_cpus(0);
        const size_t want_auto = std::min(groups.size(), order.size());
        check(auto_cpus.size() == want_auto && std::equal(auto_cpus.begin(), auto_cpus.end(), order.begin()),
              "NC-4 topology: num_threads=0 (auto) takes one CPU per physical P-core, primary-first");
        check(nc_cpu_pool_cpus(9999).size() == order.size(),
              "NC-4 topology: explicit thread count clamps to the available P-core logical CPUs");
        if (order.size() >= 16)
            check(nc_cpu_pool_cpus(16) == order,
                  "NC-4 topology: explicit 16 selects all P-core logical CPUs (8 cores x HT)");
    }

    // ---- records + inputs ----
    CpuSynthRecord ra, rb, rc, rd;
    cpu_build_synth_record(ra, kCpuEh, kCpuLh, 118, 121, 0x4E433441u);
    cpu_build_synth_record(rb, kCpuEh, kCpuLh, 118, 121, 0x4E433442u);
    cpu_build_synth_record(rc, kCpuEh, kCpuLh, 118, 121, 0x4E433443u);
    cpu_build_synth_record(rd, kCpuEh, kCpuLh, 118, 121, 0x4E433444u);
    std::mt19937 rng(0xB5C0FFEEu);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<float> x((size_t) kCpuLh);
    for (auto& v : x) v = uni(rng);
    const uint8_t* recs[4] = {ra.rec.data(), rb.rec.data(), rc.rec.data(), rd.rec.data()};
    const float wts[4] = {0.5f, 1.25f, 2.0f, 0.75f};
    NcCpuExpertJob jobs[4];
    for (int j = 0; j < 4; ++j) {
        jobs[j].rec = recs[j];
        jobs[j].route_weight = wts[j];
    }

    // ---- full layer (reference) on a default-options profiled pool ----
    NcCpuExpertPool::Options base;
    base.num_threads = 0;
    base.spin_us = 3000;
    base.small_batch_threads = 0;
    base.small_batch_max = 3;
    base.prof = true;
    std::vector<float> full((size_t) kCpuLh, 0.0f);
    {
        NcCpuExpertPool pool(base);
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, full.data());
        const NcCpuPoolProf pr = pool.prof();
        check(pr.waves == 1, "NC-4 pool P9: one dispatch = one wave counted");
        check(pr.pure_ns > 0 && pr.quant_ns > 0 && pr.sum_ns > 0,
              "NC-4 pool P9: pure/quant/sum counters advance");
        check(pr.last_active == pool.num_threads(), "NC-4 pool P9: small-batch off uses the full pool");
        check(pr.last_active >= 1 && pr.last_active <= pool.num_threads(),
              "NC-4 pool P9: dispatched active workers in [1, nt]");

        // wave parity: split into two non-contiguous subsets, same job slots / per-job arithmetic / ordered sum
        const int ready_idx[2] = {0, 2};
        const int cold_idx[2] = {1, 3};
        std::vector<float> wave((size_t) kCpuLh, 0.0f);
        pool.run_jobs_col4_vpdpwssd(jobs, 4, ready_idx, 2, ra.w1_layout, ra.w2_layout, x.data(), true, true);
        pool.run_jobs_col4_vpdpwssd(jobs, 4, cold_idx, 2, ra.w1_layout, ra.w2_layout, x.data(), true, false);
        pool.sum_jobs_col4(4, kCpuLh, wave.data());
        check(std::memcmp(wave.data(), full.data(), (size_t) kCpuLh * sizeof(float)) == 0,
              "NC-4 wave split: ready {0,2} + cold {1,3} waves + ordered sum are bit-identical to the full layer");
        // second partition: cold-first (single job) + 3-job wave, both quantising; same ordered sum
        const int a_idx[3] = {3, 0, 1};
        const int b_idx[1] = {2};
        std::vector<float> wave2((size_t) kCpuLh, 0.0f);
        pool.run_jobs_col4_vpdpwssd(jobs, 4, b_idx, 1, ra.w1_layout, ra.w2_layout, x.data(), true, true);
        pool.run_jobs_col4_vpdpwssd(jobs, 4, a_idx, 3, ra.w1_layout, ra.w2_layout, x.data(), true, true);
        pool.sum_jobs_col4(4, kCpuLh, wave2.data());
        check(std::memcmp(wave2.data(), full.data(), (size_t) kCpuLh * sizeof(float)) == 0,
              "NC-4 wave split: cold wave first + 3-job wave (both quantizing) is bit-identical to the full layer");
        const NcCpuPoolProf pr2 = pool.prof();
        check(pr2.waves == 5, "NC-4 pool P9: wave API counts every run_jobs dispatch (1 + 2 + 2)");
    }

    // ---- small-batch active thread policy (per-dispatch on the TOTAL job count) ----
    {
        NcCpuExpertPool::Options sb = base;
        sb.num_threads = 16;  // full P-core logical CPUs (HT) so the 8-thread small-batch rule is observable
        sb.small_batch_threads = 8;
        sb.small_batch_max = 3;
        NcCpuExpertPool pool(sb);
        const int nt = pool.num_threads();
        NcCpuExpertJob two[2] = {jobs[0], jobs[3]};
        std::vector<float> out2((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(two, 2, ra.w1_layout, ra.w2_layout, x.data(), true, out2.data());
        const int expect_sb = std::min(8, nt);
        check(pool.prof().last_active == expect_sb,
              "NC-4 small-batch: 2 CPU jobs use SLENDER_NC_CPU_SMALL_BATCH_THREADS (clamped to the pool)");
        std::vector<float> out4((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, out4.data());
        check(pool.prof().last_active == nt, "NC-4 small-batch: >SMALL_BATCH_MAX jobs use the full pool");
        check(std::memcmp(out4.data(), full.data(), (size_t) kCpuLh * sizeof(float)) == 0,
              "NC-4 small-batch: subset policy (small-batch threads for 2 jobs, full for 4) is bit-identical to full");
        if (nt > 8) check(expect_sb == 8, "NC-4 small-batch: 8 configured small-batch threads are honoured on a 16T pool");
    }

    // ---- bounded spin / OS park: spin 0 vs spin 3000, dispatch after the workers have parked; clean shutdown ----
    auto same_as_full = [&](const std::vector<float>& v) {
        return std::memcmp(v.data(), full.data(), (size_t) kCpuLh * sizeof(float)) == 0;
    };
    {
        NcCpuExpertPool::Options o0 = base;
        o0.num_threads = 8;
        o0.spin_us = 0;
        NcCpuExpertPool pool(o0);
        std::vector<float> a((size_t) kCpuLh, 0.0f), b((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, a.data());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));  // spin 0: workers park in WaitOnAddress
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, b.data());
        check(std::memcmp(a.data(), b.data(), (size_t) kCpuLh * sizeof(float)) == 0 && same_as_full(b),
              "NC-4 spin/park: spin_us=0 warm and post-park dispatches are bit-identical to the full-layer output");
        check(pool.prof().waves == 2, "NC-4 spin/park: spin_us=0 pool dispatched twice (no lost wake / no hang)");
        // pool destructor runs here: parked workers must wake and join cleanly.
    }
    {
        NcCpuExpertPool::Options o3 = base;
        o3.num_threads = 8;
        o3.spin_us = 3000;
        NcCpuExpertPool pool(o3);
        std::vector<float> a((size_t) kCpuLh, 0.0f), b((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, a.data());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));  // > 3 ms spin: workers park in WaitOnAddress
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, b.data());
        check(std::memcmp(a.data(), b.data(), (size_t) kCpuLh * sizeof(float)) == 0 && same_as_full(b),
              "NC-4 spin/park: spin_us=3000 warm and post-timeout dispatches are bit-identical to the full-layer output");
    }
    {
        // default-constructed pool: primary-first P-core count, no main pin unless requested, default spin 3000.
        NcCpuExpertPool pool;
        check(pool.num_threads() >= 1, "NC-4 pool default: at least one thread");
        check(pool.num_threads() == (int) nc_cpu_pool_cpus(0).size(),
              "NC-4 pool default: thread count = primary-first P-core count");
        check(!pool.main_pinned(), "NC-4 pool default: main thread is NOT pinned unless pin_main() is requested");
        pool.pin_main();
        check(pool.main_pinned(), "NC-4 pool pin_main(): main thread pinned on request");
        pool.unpin_main();
        check(!pool.main_pinned(), "NC-4 pool unpin_main(): main thread affinity restored");
        std::vector<float> a((size_t) kCpuLh, 0.0f), b((size_t) kCpuLh, 0.0f);
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, a.data());
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        pool.run_layer_col4_vpdpwssd(jobs, 4, ra.w1_layout, ra.w2_layout, x.data(), true, b.data());
        check(std::memcmp(a.data(), b.data(), (size_t) kCpuLh * sizeof(float)) == 0 && same_as_full(b),
              "NC-4 pool default spin=3000: post-park dispatch is bit-identical to the full-layer output");
    }

    // ---- P9 bucket accounting identity (residual helper) ----
    {
        const double phase = 1000.0, wait_h = 100.0, wake = 50.0, pure = 300.0, nvme = 400.0, misc = 150.0;
        check(nc_p9_bucket_residual_us(phase, wait_h, wake, pure, nvme, misc) == 0.0 &&
                  nc_p9_bucket_residual_pct(phase, wait_h, wake, pure, nvme, misc) == 0.0,
              "NC-4 P9 residual helper: wait_h + wake + pure + nvme + misc sums exactly to phase (0 residual)");
        check(nc_p9_bucket_residual_us(phase, wait_h, wake, pure, nvme, misc - 10.0) == 10.0,
              "NC-4 P9 residual helper: an unbalanced bucket shows +10 us residual");
        check(std::fabs(nc_p9_bucket_residual_pct(phase, wait_h, wake, pure, nvme, misc - 10.0) - 1.0) < 1e-12,
              "NC-4 P9 residual helper: residual percent is relative to phase");
    }
}

void test_lookahead() {
    using slender::nemochonk::nc_lookahead_topk_bf16;

    // Reference: scores[e] = sigmoid(dot(gate[e], h)) + bias[e] in double (gate is BF16 [E, H]); top-K descending,
    // lower expert id wins ties (strict '>' selection, as the GPU fused router does).
    auto run_case = [&](const char* what, int E, int H, int K, const std::vector<uint16_t>& gate,
                        const std::vector<float>& bias, const std::vector<float>& h, const std::vector<int32_t>* expect) {
        std::vector<int32_t> got((size_t) K, -1), ref((size_t) K, -1);
        nc_lookahead_topk_bf16(gate.data(), bias.data(), h.data(), E, H, K, got.data());
        std::vector<double> sc((size_t) E);
        for (int e = 0; e < E; ++e) {
            double dot = 0.0;
            for (int i = 0; i < H; ++i) {
                const uint32_t bits = (uint32_t) gate[(size_t) e * H + i] << 16;
                float g = 0.0f;
                std::memcpy(&g, &bits, sizeof(g));
                dot += (double) g * (double) h[(size_t) i];
            }
            sc[(size_t) e] = 1.0 / (1.0 + std::exp(-dot)) + (double) bias[(size_t) e];
        }
        std::vector<char> used((size_t) E, 0);
        for (int j = 0; j < K; ++j) {
            int best = -1;
            double bestv = 0.0;
            for (int e = 0; e < E; ++e) {
                if (used[(size_t) e]) continue;
                if (best < 0 || sc[(size_t) e] > bestv) {
                    best = e;
                    bestv = sc[(size_t) e];
                }
            }
            if (best < 0) break;
            used[(size_t) best] = 1;
            ref[(size_t) j] = best;
        }
        check(got == ref, what);
        if (expect != nullptr) check(got == *expect, "NC-4 lookahead: ties break to the lower expert id");
    };

    std::mt19937 rng(0x10C0C0u);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::uniform_real_distribution<float> ubias(-0.2f, 0.2f);
    auto make_gate = [&](int E, int H, bool zeros) {
        std::vector<uint16_t> g((size_t) E * H);
        for (auto& v : g) v = zeros ? (uint16_t) 0x0000u : bf16_bits(uni(rng));
        return g;
    };
    auto make_vec = [&](int n, float lo, float hi) {
        std::vector<float> v((size_t) n);
        std::uniform_real_distribution<float> d(lo, hi);
        for (auto& x : v) x = d(rng);
        return v;
    };

    // Production shape: E=512, H=3072, K=10.
    {
        const int E = 512, H = 3072, K = 10;
        const std::vector<uint16_t> gate = make_gate(E, H, false);
        const std::vector<float> bias = make_vec(E, -0.2f, 0.2f);
        const std::vector<float> h = make_vec(H, -1.0f, 1.0f);
        std::vector<int32_t> got((size_t) K, -1);
        nc_lookahead_topk_bf16(gate.data(), bias.data(), h.data(), E, H, K, got.data());
        std::printf("NC-4 lookahead 512x3072 top-10 ids:");
        for (int j = 0; j < K; ++j) std::printf(" %d", got[(size_t) j]);
        std::printf("\n");
        run_case("NC-4 lookahead 512x3072 top-10 matches the scalar reference (ids, descending score)",
                 E, H, K, gate, bias, h, nullptr);
        // The pooled multi-threaded predictor (used by nc_forward) must return the exact same ids.
        std::vector<int32_t> got_pool((size_t) K, -1);
        slender::nemochonk::NcCpuExpertPool pool;
        pool.lookahead_topk_bf16(gate.data(), bias.data(), h.data(), E, H, K, got_pool.data());
        check(got_pool == got, "NC-4 lookahead pool predictor matches the single-threaded top-10 ids");
    }
    // Hidden not a multiple of 8: exercises the scalar tail of the AVX2 dot.
    {
        const int E = 16, H = 13, K = 4;
        const std::vector<uint16_t> gate = make_gate(E, H, false);
        const std::vector<float> bias = make_vec(E, -0.2f, 0.2f);
        const std::vector<float> h = make_vec(H, -1.0f, 1.0f);
        run_case("NC-4 lookahead H=13 (AVX2 tail) matches the scalar reference", E, H, K, gate, bias, h, nullptr);
    }
    // K=1.
    {
        const int E = 64, H = 128, K = 1;
        const std::vector<uint16_t> gate = make_gate(E, H, false);
        const std::vector<float> bias = make_vec(E, -0.2f, 0.2f);
        const std::vector<float> h = make_vec(H, -1.0f, 1.0f);
        run_case("NC-4 lookahead K=1 picks the single best expert", E, H, K, gate, bias, h, nullptr);
    }
    // Ties: all gate rows are zero -> dot = 0 -> sigmoid = 0.5; bias 0.5 on experts 2 and 5, 0.1 elsewhere ->
    // scores 1.0 for 2 and 5, 0.6 for the rest.  Top-5 must be 2, 5 (tie -> lower id first), then 0, 1, 3.
    {
        const int E = 8, H = 64, K = 5;
        const std::vector<uint16_t> gate = make_gate(E, H, true);
        std::vector<float> bias((size_t) E, 0.1f);
        bias[2] = 0.5f;
        bias[5] = 0.5f;
        const std::vector<float> h = make_vec(H, -1.0f, 1.0f);
        const std::vector<int32_t> expect = {2, 5, 0, 1, 3};
        run_case("NC-4 lookahead equal scores: lower expert id wins each tie", E, H, K, gate, bias, h, &expect);
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Phase 3B.5b: GPU d=+1 lookahead top-k parity vs the CPU reference + confidence gating + async VRAM promotion
// ----------------------------------------------------------------------------------------------------------------

void test_lookahead_gpu_and_gate() {
    using slender::nemochonk::nc_lookahead_gate_select;
    using slender::nemochonk::nc_lookahead_topk_bf16;
    using slender::nemochonk::nc_lookahead_topk_gpu;

    // Reference: CPU h_sc rebuild (exact old host predictor) + CPU top-K; scores recomputed in double for the -1
    // comparison.  The GPU kernel must agree on the ids and on every score/rank-(K+1) confidence within float noise.
    auto run_case = [&](const char* what, int E, int H, int K, int kind) {
        // kind: 0 = sparse monotonic production-like; 1 = all-zero gate tie test; 2 = dense small gate + spaced bias.
        std::mt19937 rng(0x5EEDu + (unsigned) E * 31u + (unsigned) H * 7u + (unsigned) K);
        std::uniform_real_distribution<float> u(-0.1f, 0.1f);
        const float f0 = 1.0f, f1 = 0.0f, f2 = 0.0f, eps = 1e-5f;
        std::vector<float> s0((size_t) H), s1((size_t) H, 0.0f), s2((size_t) H, 0.0f), bias((size_t) E, 0.0f);
        std::vector<uint16_t> norm((size_t) H, (uint16_t) 0x3F80u), gate((size_t) E * (size_t) H, 0u);
        std::vector<int32_t> expect;
        if (kind == 1) {
            std::fill(s0.begin(), s0.end(), 1.0f);
            bias.assign((size_t) E, 0.1f);
            if (E > 2) bias[2] = 0.5f;
            if (E > 5) bias[5] = 0.5f;
            expect = {2, 5, 0, 1, 3};
        } else if (kind == 2) {
            for (int i = 0; i < H; ++i) {
                s0[(size_t) i] = 1.0f + 0.2f * u(rng);
                s1[(size_t) i] = 0.2f * u(rng);
                s2[(size_t) i] = 0.2f * u(rng);
            }
            for (int e = 0; e < E; ++e) {
                bias[(size_t) e] = -2.0f * (float) e;
                for (int i = 0; i < H; ++i) gate[(size_t) e * (size_t) H + (size_t) i] = bf16_bits(u(rng));
            }
            for (int k = 0; k < K; ++k) expect.push_back(k);
        } else {
            // Sparse gate: expert e reads h_sc[e] only, with h_sc slowly increasing in e; tiny bias perturbations.
            for (int i = 0; i < H; ++i) {
                s0[(size_t) i] = 10.0f + 0.1f * (float) i + 0.001f * u(rng);
                s1[(size_t) i] = 0.5f * u(rng);
                s2[(size_t) i] = 0.5f * u(rng);
            }
            for (int e = 0; e < E; ++e) {
                bias[(size_t) e] = 0.0002f * std::sin((float) e * 1.7f);
                gate[(size_t) e * (size_t) H + (size_t) (e % H)] = bf16_bits(1.0f);
            }
        }
        std::vector<float> h((size_t) H);
        float part = 0.0f;
        for (int i = 0; i < H; ++i) {
            const float v = f0 * s0[(size_t) i] + f1 * s1[(size_t) i] + f2 * s2[(size_t) i];
            h[(size_t) i] = v;
            part += v * v;
        }
        const float inv = 1.0f / std::sqrt(part / (float) H + eps);
        for (int i = 0; i < H; ++i) {
            uint32_t bits = (uint32_t) norm[(size_t) i] << 16;
            float w = 0.0f;
            std::memcpy(&w, &bits, 4);
            h[(size_t) i] = h[(size_t) i] * inv * w;
        }
        std::vector<int32_t> ref_ids((size_t) K, -1);
        nc_lookahead_topk_bf16(gate.data(), bias.data(), h.data(), E, H, K, ref_ids.data());
        std::vector<int32_t> ref_plus((size_t) K + 1, -1);
        nc_lookahead_topk_bf16(gate.data(), bias.data(), h.data(), E, H, std::min(K + 1, E), ref_plus.data());
        auto ref_score = [&](int e) {
            double dot = 0.0;
            for (int i = 0; i < H; ++i) {
                const uint32_t bits = (uint32_t) gate[(size_t) e * (size_t) H + (size_t) i] << 16;
                float g = 0.0f;
                std::memcpy(&g, &bits, 4);
                dot += (double) g * (double) h[(size_t) i];
            }
            return (float) (1.0 / (1.0 + std::exp(-dot)) + (double) bias[(size_t) e]);
        };
        uint16_t* d_norm = nullptr;
        uint16_t* d_gate = nullptr;
        float *d_s0 = nullptr, *d_s1 = nullptr, *d_s2 = nullptr, *d_bias = nullptr;
        float* d_scores_scratch = nullptr;
        uint32_t* d_ticket = nullptr;
        int32_t* d_ids = nullptr;
        float* d_scores = nullptr;
        auto ck = [&](cudaError_t e, const char* w) { check(e == cudaSuccess, w); };
        ck(cudaMalloc(&d_norm, norm.size() * sizeof(uint16_t)), what);
        ck(cudaMalloc(&d_gate, gate.size() * sizeof(uint16_t)), what);
        ck(cudaMalloc(&d_s0, s0.size() * sizeof(float)), what);
        ck(cudaMalloc(&d_s1, s1.size() * sizeof(float)), what);
        ck(cudaMalloc(&d_s2, s2.size() * sizeof(float)), what);
        ck(cudaMalloc(&d_bias, bias.size() * sizeof(float)), what);
        ck(cudaMalloc(&d_scores_scratch, (size_t) E * sizeof(float)), what);
        ck(cudaMalloc(&d_ticket, sizeof(uint32_t)), what);
        ck(cudaMemset(d_ticket, 0, sizeof(uint32_t)), what);
        ck(cudaMalloc(&d_ids, (size_t) K * sizeof(int32_t)), what);
        ck(cudaMalloc(&d_scores, (size_t) (K + 1) * sizeof(float)), what);
        ck(cudaMemcpy(d_norm, norm.data(), norm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_gate, gate.data(), gate.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_s0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_s1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_s2, s2.data(), s2.size() * sizeof(float), cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice), what);
        std::string e;
        check(nc_lookahead_topk_gpu(d_s0, d_s1, d_s2, f0, f1, f2, d_norm, H, eps, d_gate, d_bias, E, K, d_ids, d_scores,
                                    d_scores_scratch, d_ticket, e, nullptr),
              what);
        ck(cudaStreamSynchronize(nullptr), what);
        std::vector<int32_t> got_ids((size_t) K, -1);
        std::vector<float> got_scores((size_t) (K + 1), 0.0f);
        ck(cudaMemcpy(got_ids.data(), d_ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost), what);
        ck(cudaMemcpy(got_scores.data(), d_scores, (size_t) (K + 1) * sizeof(float), cudaMemcpyDeviceToHost), what);
        check(got_ids == ref_ids, what);
        if (!expect.empty()) {
            std::vector<int32_t> exp_ids(expect.begin(), expect.begin() + std::min((int) expect.size(), K));
            check(got_ids == exp_ids, what);
        }
        bool scores_ok = true;
        for (int i = 0; i < K; ++i) {
            if (!near(got_scores[(size_t) i], ref_score(got_ids[(size_t) i]), 2e-4f)) scores_ok = false;
        }
        check(scores_ok, what);
        if (E > K) check(near(got_scores[(size_t) K], ref_score(ref_plus[(size_t) K]), 2e-4f), what);
        // ticket self-reset: a second launch on the same ticket buffer returns the identical ids.
        check(nc_lookahead_topk_gpu(d_s0, d_s1, d_s2, f0, f1, f2, d_norm, H, eps, d_gate, d_bias, E, K, d_ids, d_scores,
                                    d_scores_scratch, d_ticket, e, nullptr),
              what);
        ck(cudaStreamSynchronize(nullptr), what);
        std::vector<int32_t> got_ids2((size_t) K, -1);
        ck(cudaMemcpy(got_ids2.data(), d_ids, (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost), what);
        check(got_ids2 == got_ids, what);
        cudaFree(d_norm);
        cudaFree(d_gate);
        cudaFree(d_s0);
        cudaFree(d_s1);
        cudaFree(d_s2);
        cudaFree(d_bias);
        cudaFree(d_scores_scratch);
        cudaFree(d_ticket);
        cudaFree(d_ids);
        cudaFree(d_scores);
    };
    // Production geometry (E=512, H=3072, K=10): sparse monotonic gate, ids + all scores + rank-(K+1) confidence.
    run_case("3B.5b GPU lookahead 512x3072 K=10 ids/scores/rankK+1 match the CPU reference", 512, 3072, 10, 0);
    // Small sparse geometry (H=64, E=16, K=4): exercises a small hidden size and 2 blocks.
    run_case("3B.5b GPU lookahead 16x64 K=4 matches the CPU reference", 16, 64, 4, 0);
    // All-zero gate: exact ties -> lower expert id wins (2,5 then 0,1,3), scores 1.0 / 0.6 exactly.
    run_case("3B.5b GPU lookahead tie case: lower expert id wins each tie", 8, 64, 5, 1);
    // Dense small gate with widely spaced biases: exercises the warp GEMV reduction against the CPU dot.
    run_case("3B.5b GPU lookahead dense 16x64 gate matches the CPU reference", 16, 64, 4, 2);

    // Ineligible shape (H not a multiple of 8) is rejected with an error, never launched.
    {
        float* d = nullptr;
        check(cudaMalloc(&d, 128 * sizeof(float)) == cudaSuccess, "lookahead ineligible-shape fixture alloc");
        std::string e;
        check(!nc_lookahead_topk_gpu(d, d, d, 0.5f, 0.5f, 0.5f, nullptr, 13, 1e-5f, nullptr, nullptr, 16, 4, nullptr,
                                     nullptr, nullptr, nullptr, e, nullptr),
              "3B.5b GPU lookahead rejects an ineligible shape (H=13)");
        check(!e.empty(), "3B.5b GPU lookahead ineligible shape fills an error message");
        cudaFree(d);
    }

    // Confidence gating (pure host): absolute min-score floor and top-1 relative margin; order is preserved.
    {
        const int32_t ids[5] = {10, 20, 30, 40, 50};
        const float sc[5] = {0.95f, 0.90f, 0.80f, 0.70f, 0.60f};
        int32_t out[5] = {0, 0, 0, 0, 0};
        check(nc_lookahead_gate_select(ids, sc, 5, 0.0f, 0.0f, out, 5) == 5 && out[4] == 50,
              "3B.5b lookahead gate: zero thresholds keep all K predictions in order");
        check(nc_lookahead_gate_select(ids, sc, 5, 0.85f, 0.0f, out, 5) == 2 && out[0] == 10 && out[1] == 20,
              "3B.5b lookahead gate: absolute min_score keeps only scores >= threshold");
        check(nc_lookahead_gate_select(ids, sc, 5, 0.0f, 0.16f, out, 5) == 3 && out[2] == 30,
              "3B.5b lookahead gate: margin keeps only predictions within margin of top-1");
        check(nc_lookahead_gate_select(ids, sc, 5, 0.75f, 0.09f, out, 5) == 2 && out[0] == 10 && out[1] == 20,
              "3B.5b lookahead gate: min_score and margin combine");
        check(nc_lookahead_gate_select(ids, sc, 5, 0.0f, 0.0f, out, 2) == 2,
              "3B.5b lookahead gate: output capacity caps the kept count");
        check(nc_lookahead_gate_select(ids, sc, 5, 0.99f, 0.0f, out, 5) == 0,
              "3B.5b lookahead gate: a threshold above every prediction skips the whole batch");
        check(nc_lookahead_gate_select(nullptr, sc, 5, 0.0f, 0.0f, out, 5) == 0,
              "3B.5b lookahead gate: null inputs return zero");
    }
}

void test_vram_promotion(const std::filesystem::path& work) {
    NemochonkConfig cfg;
    cfg.num_experts = 5;
    cfg.expert_hidden_dim = 256;
    cfg.expert_latent_dim = 512;
    const NcExpertLayout layout = slender::nemochonk::make_expert_layout(cfg);
    const size_t rec = (size_t) layout.record_bytes;
    check(layout.record_bytes == 139264, "3B.5b promotion fixture: 139264-byte records");
    const int nblocks = 1, E = 5, total = nblocks * E;
    std::vector<uint8_t> bank((size_t) total * rec);
    for (int r = 0; r < total; ++r) std::memset(bank.data() + (size_t) r * rec, (int) (uint8_t) (0x40 + r), rec);
    const std::filesystem::path bank_path = work / "nc_unit_promo_bank.bin";
    std::error_code ec;
    std::filesystem::remove(bank_path, ec);
    check(write_bytes(bank_path, bank), "3B.5b promotion fixture: bank written");

    NcExpertPager pager;
    std::string e;
    // Exclusive mode keeps one spare RAM buffer for D2H demotions: 5 * record_bytes of RAM -> 4 pinned RAM slots.
    check(pager.open(bank_path.string(), std::string(), layout, nblocks, (size_t) (total + 1) * rec, /*vram_slots=*/2,
                     e),
          "3B.5b promotion pager opens (4 RAM slots + spare, 2 VRAM slots)");
    check(pager.ram_slots() == (size_t) (total - 1), "3B.5b promotion fixture: four pinned RAM slots + spare");
    for (int ex = 0; ex < 4; ++ex) {
        const uint8_t* hrec = nullptr;
        check(pager.fetch_host(0, ex, &hrec, e, nullptr), "3B.5b promotion fixture: fetch_host into pinned RAM");
        check(hrec != nullptr && std::memcmp(hrec, bank.data() + (size_t) ex * rec, rec) == 0,
              "3B.5b promotion fixture: RAM record matches the bank bytes");
    }
    check(pager.ram_hits() == 4 && pager.nvme_reads() == 4 && pager.vram_hits() == 0,
          "3B.5b promotion fixture: four RAM loads, no VRAM hits");

    // 1) Rate limit: four candidates at the hit threshold and budget 2 -> exactly two async promotions, two deferred.
    int budget = 2;
    int promoted = -1;
    const int sel4[4] = {0, 1, 2, 3};
    pager.begin_layer();
    check(pager.note_decode_layer(0, sel4, 4, /*min_hits=*/1, &budget, &promoted, e),
          "3B.5b promotion: note_decode_layer (rate limit)");
    check(promoted == 2 && budget == 0 && pager.pending_promotions() == 2 && pager.vram_hits() == 0,
          "3B.5b async promotion: budget caps promotions at 2 of 4 candidates (no sync, no vram hit yet)");
    const uint8_t* dv = nullptr;
    check(!pager.is_vram_resident(0, 0) && !pager.fetch_vram_hit(0, 0, &dv, e),
          "3B.5b async promotion: a pending promotion is invisible before its copy event completes");
    check(!pager.is_vram_resident(0, 2) && !pager.is_vram_resident(0, 3),
          "3B.5b async promotion: candidates beyond the budget stay in RAM");
    // Once the copy stream has finished, a non-blocking poll makes the two promoted experts VRAM-visible.
    check(cudaDeviceSynchronize() == cudaSuccess, "3B.5b promotion: device sync before polling");
    check(pager.poll_decode_promotions(/*wait_all=*/false, e), "3B.5b promotion: poll_decode_promotions");
    check(pager.pending_promotions() == 0 && pager.is_vram_resident(0, 0) && pager.is_vram_resident(0, 1),
          "3B.5b async promotion: completed copy events make the promoted experts VRAM-visible");
    {
        const uint8_t* d0 = nullptr;
        check(pager.fetch_vram_hit(0, 0, &d0, e), "3B.5b async promotion: promoted expert 0 is a VRAM hit");
        std::vector<uint8_t> got(rec);
        check(cudaMemcpy(got.data(), d0, rec, cudaMemcpyDeviceToHost) == cudaSuccess,
              "3B.5b promotion: promoted VRAM bytes readable");
        check(std::memcmp(got.data(), bank.data(), rec) == 0,
              "3B.5b async promotion: promoted VRAM record bytes equal the RAM/bank record");
    }
    // 2) Slot pinning: both VRAM slots hold the active layer's selected experts {0,1}; candidate 2 reaching the hit
    //    threshold must not evict either of them.
    budget = 1;
    promoted = -1;
    pager.begin_layer();
    check(pager.note_decode_layer(0, sel4, 4, /*min_hits=*/2, &budget, &promoted, e),
          "3B.5b promotion: note_decode_layer (pinned active layer)");
    check(promoted == 0 && budget == 1 && pager.pending_promotions() == 0,
          "3B.5b async promotion: never evicts an active-layer selected expert even with 2/2 VRAM slots pinned");
    check(pager.is_vram_resident(0, 0) && pager.is_vram_resident(0, 1) && !pager.is_vram_resident(0, 2),
          "3B.5b async promotion: pinned active experts remain resident; the candidate stays in RAM");
    // 3) A later layer that selects only {2} leaves the other slots unpinned: expert 2 is promoted by evicting one of
    //    them (never the newly selected expert; 2 is RAM-resident so it does not need eviction).
    budget = 1;
    promoted = -1;
    pager.begin_layer();
    const int sel2[1] = {2};
    check(pager.note_decode_layer(0, sel2, 1, /*min_hits=*/2, &budget, &promoted, e),
          "3B.5b promotion: note_decode_layer (unpinned victim)");
    check(promoted == 1 && budget == 0 && pager.pending_promotions() == 1,
          "3B.5b async promotion: promotes when an unpinned victim slot exists");
    check(cudaDeviceSynchronize() == cudaSuccess && pager.poll_decode_promotions(false, e),
          "3B.5b promotion: poll after device sync");
    check(pager.is_vram_resident(0, 2) && pager.pending_promotions() == 0,
          "3B.5b async promotion: expert 2 becomes VRAM-visible");
    {
        const bool r0 = pager.is_vram_resident(0, 0), r1 = pager.is_vram_resident(0, 1);
        check(r0 != r1, "3B.5b async promotion: exactly one unpinned LRU slot is evicted for the promoted expert");
        const uint8_t* d2 = nullptr;
        check(pager.fetch_vram_hit(0, 2, &d2, e), "3B.5b async promotion: promoted expert 2 is a VRAM hit");
        std::vector<uint8_t> got(rec);
        check(cudaMemcpy(got.data(), d2, rec, cudaMemcpyDeviceToHost) == cudaSuccess,
              "3B.5b promotion: promoted expert 2 bytes readable");
        check(std::memcmp(got.data(), bank.data() + 2 * rec, rec) == 0,
              "3B.5b async promotion: promoted expert 2 bytes equal bank record 2");
    }
    // 4) reset_decode_promotions drains an in-flight promotion, makes it visible and clears the hit counts.
    budget = 3;
    promoted = -1;
    pager.begin_layer();
    const int sel3[1] = {3};
    check(pager.note_decode_layer(0, sel3, 1, /*min_hits=*/2, &budget, &promoted, e),
          "3B.5b promotion: note_decode_layer (second hit of expert 3)");
    check(promoted == 1 && pager.pending_promotions() == 1, "3B.5b async promotion: expert 3 promoted on hit 2");
    check(pager.reset_decode_promotions(e), "3B.5b promotion: reset_decode_promotions drains pending copies");
    check(pager.pending_promotions() == 0 && pager.is_vram_resident(0, 3),
          "3B.5b promotion: reset makes the drained promotion visible");
    budget = 3;
    promoted = -1;
    pager.begin_layer();
    check(pager.note_decode_layer(0, sel3, 1, /*min_hits=*/2, &budget, &promoted, e),
          "3B.5b promotion: note after reset");
    check(promoted == 0 && budget == 3,
          "3B.5b promotion: reset_decode_promotions cleared the per-request decode hit counts");
    pager.close();
}



// Exact copy of the pre-3B.5a reference FP32 -> E4M3FN conversion (double/ilogb/ldexp); the fast path must match it
// for every input.
int ref_round_to_even(double v) {
    const double f = std::floor(v);
    const double frac = v - f;
    if (frac > 0.5) return (int) f + 1;
    if (frac < 0.5) return (int) f;
    return ((int) f & 1) ? (int) f + 1 : (int) f;
}

uint8_t ref_float_to_e4m3fn(float value) {
    if (std::isnan(value)) return 0x7F;
    const uint8_t sign = std::signbit(value) ? 0x80u : 0x00u;
    double a = std::fabs((double) value);
    if (a > 448.0) a = 448.0;
    if (a == 0.0) return sign;
    if (a < std::ldexp(1.0, -6)) {
        const int m = ref_round_to_even(a * 512.0);
        if (m >= 8) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | (uint8_t) m);
    }
    int e = std::ilogb(a);
    const double scaled = std::ldexp(a, 3 - e);
    int m = ref_round_to_even(scaled);
    if (m == 16) {
        m = 8;
        ++e;
    }
    int exp_field = e + 7;
    int mant = m - 8;
    if (exp_field < 0) {
        exp_field = 0;
        mant = 0;
    }
    if (exp_field >= 15 && (exp_field > 15 || mant > 6)) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | (uint8_t) ((exp_field << 3) | mant));
}

void test_e4m3_fast() {
    // Exhaustive over all 65536 BF16 bit patterns x the E8M0 block scales the model uses (the MLP/GDP range plus
    // subnormal/overflow corners), then random FP32 bit patterns.
    const int e8s[] = {0, 1, 100, 118, 120, 124, 127, 130, 135, 150, 200, 253, 254};
    int mism = 0;
    for (uint32_t b = 0; b < 65536u; ++b) {
        const uint16_t bf = (uint16_t) b;
        const float w = slender::nemochonk::bf16_to_float(bf);
        for (int e8 : e8s) {
            // e8m0 byte -> scale = 2^(max(e8,1)-127) (0 is the 2^-127 subnormal scale, as e8m0_to_float defines it).
            const float inv = std::ldexp(1.0f, 127 - (e8 == 0 ? 1 : e8));
            const float scale = std::ldexp(1.0f, (e8 == 0 ? 1 : e8) - 127);
            const uint8_t got = slender::nemochonk::float_to_e4m3fn(w * inv);
            const uint8_t want = ref_float_to_e4m3fn(w / scale);
            if (got != want) ++mism;
        }
    }
    check(mism == 0, "fast E4M3FN matches the reference for every BF16 weight x E8M0 scale");
    uint64_t rng = 0x123456789ABCDEFULL;
    int rmism = 0;
    for (int i = 0; i < 300000; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t bits = (uint32_t) (rng >> 32);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        if (slender::nemochonk::float_to_e4m3fn(f) != ref_float_to_e4m3fn(f)) ++rmism;
    }
    check(rmism == 0, "fast E4M3FN matches the reference on 300k random FP32 bit patterns (incl. NaN/Inf/subnormal)");
    const float edges[] = {0.0f, -0.0f, 1.0f, -1.0f, 1.0625f, 1.1875f, 448.0f, -448.0f, 448.5f, 500.0f, -500.0f,
                           std::ldexp(1.0f, -9), std::ldexp(1.0f, -10), std::ldexp(2.5f, -9),
                           std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                           std::numeric_limits<float>::quiet_NaN(), 0x1.fffffep127f};
    bool edge_ok = true;
    for (float f : edges) edge_ok = edge_ok && (slender::nemochonk::float_to_e4m3fn(f) == ref_float_to_e4m3fn(f));
    check(edge_ok, "fast E4M3FN matches the reference on edge values");
}

// Builds the coalesced PAL12 arena exactly as read_upload_gdp_layer does (256-byte aligned sub-buffers).
void make_pal12_arena(const std::vector<slender::nemochonk::NcPal12Host>& hp,
                      std::vector<slender::nemochonk::NcPal12MatMeta>& mats, std::vector<uint8_t>& arena) {
    constexpr size_t kAlign = 256;
    auto up = [](size_t v) { return (v + kAlign - 1) & ~(kAlign - 1); };
    struct S {
        size_t sm = 0, e4 = 0, pal = 0, off = 0, col = 0, exp = 0;
    };
    std::vector<S> sl(hp.size());
    size_t cursor = 0;
    for (size_t i = 0; i < hp.size(); ++i) {
        const auto& h = hp[i];
        S& s = sl[i];
        cursor = up(cursor);
        s.sm = cursor;
        cursor = up(cursor + h.sm.size());
        s.e4 = cursor;
        cursor = up(cursor + h.e4.size());
        s.pal = cursor;
        cursor = up(cursor + 16 * sizeof(uint32_t));
        s.off = cursor;
        cursor = up(cursor + h.esc_off.size() * sizeof(uint32_t));
        s.col = cursor;
        cursor = up(cursor + h.esc_col.size() * sizeof(uint32_t));
        s.exp = cursor;
        cursor = up(cursor + h.esc_exp.size());
    }
    arena.assign(cursor, 0);
    mats.resize(hp.size());
    for (size_t i = 0; i < hp.size(); ++i) {
        const auto& h = hp[i];
        const S& s = sl[i];
        auto put = [&](size_t off, const void* src, size_t bytes) {
            if (bytes != 0) std::memcpy(arena.data() + off, src, bytes);
        };
        put(s.sm, h.sm.data(), h.sm.size());
        put(s.e4, h.e4.data(), h.e4.size());
        put(s.pal, h.pal32, 16 * sizeof(uint32_t));
        put(s.off, h.esc_off.data(), h.esc_off.size() * sizeof(uint32_t));
        put(s.col, h.esc_col.data(), h.esc_col.size() * sizeof(uint32_t));
        put(s.exp, h.esc_exp.data(), h.esc_exp.size());
        auto& m = mats[i];
        m.in = h.in;
        m.out = h.out;
        std::memcpy(m.pal32, h.pal32, sizeof(m.pal32));
        m.sm_off = s.sm;
        m.e4_off = s.e4;
        m.pal_off = s.pal;
        m.off_off = s.off;
        m.col_off = s.col;
        m.exp_off = s.exp;
        m.esc_col_count = h.esc_col.size();
        m.esc_exp_count = h.esc_exp.size();
    }
}

void test_pal12_cache(const std::filesystem::path& work) {
    using namespace slender::nemochonk;
    // 1) Pack round-trip: random BF16 bits (many exponents -> guaranteed code-15 escapes) + repeated-exponent rows.
    uint64_t rng = 0xC0FFEE123456789ULL;
    auto next = [&]() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (uint32_t) (rng >> 32);
    };
    const int in = 64, out = 48;
    std::vector<uint16_t> w((size_t) in * (size_t) out);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint16_t) (next() & 0xFFFFu);
    // row 1: all exponent 120 (top palette), row 2: all 16 distinct exponents (15 in palette, 1 escaped)
    for (int c = 0; c < in; ++c) {
        w[(size_t) 1 * in + c] = (uint16_t) ((120u << 7) | (uint32_t) (c & 0x7F));
        w[(size_t) 2 * in + c] = (uint16_t) (((uint32_t) (100 + (c % 16)) << 7) | (uint32_t) (c & 0x7F));
    }
    NcPal12Host hp;
    std::string err;
    check(nc_pal12_pack(w.data(), in, out, hp, err), "PAL12 pack succeeds on a 48x64 mixed-exponent matrix");
    check(hp.in == in && hp.out == out && hp.sm.size() == w.size() && hp.e4.size() == w.size() / 2,
          "PAL12 pack shapes match the input matrix");
    bool recon_ok = true;
    bool esc_sorted = true;
    for (int r = 0; r < out && recon_ok; ++r) {
        uint32_t prev = 0;
        bool first = true;
        uint32_t e = hp.esc_off[(size_t) r];
        const uint32_t e_end = hp.esc_off[(size_t) r + 1];
        for (int c = 0; c < in; ++c) {
            const size_t idx = (size_t) r * (size_t) in + (size_t) c;
            const uint8_t smb = hp.sm[idx];
            const uint8_t code = (uint8_t) ((hp.e4[idx >> 1] >> ((idx & 1u) * 4u)) & 0x0Fu);
            uint8_t exp8 = 0;
            if (code < 15u) {
                exp8 = (uint8_t) (hp.pal32[code] >> 23);
            } else {
                if (e >= e_end) {
                    recon_ok = false;
                    break;
                }
                if (!first && hp.esc_col[e] <= prev) esc_sorted = false;
                prev = hp.esc_col[e];
                first = false;
                if (hp.esc_col[e] != (uint32_t) c) {
                    recon_ok = false;
                    break;
                }
                exp8 = hp.esc_exp[e];
                ++e;
            }
            const uint16_t b = (uint16_t) ((((uint16_t) (smb & 0x80u)) << 8) | ((uint16_t) exp8 << 7) | (smb & 0x7Fu));
            if (b != w[idx]) {
                recon_ok = false;
                break;
            }
        }
        if (e != e_end) recon_ok = false;
    }
    check(recon_ok, "PAL12 host representation reconstructs every BF16 weight bit-exactly (incl. escapes)");
    check(esc_sorted && hp.esc_off.size() == (size_t) out + 1 && hp.esc_off[0] == 0 &&
              hp.esc_off[(size_t) out] == hp.esc_col.size() && hp.esc_col.size() == hp.esc_exp.size(),
          "PAL12 escape list is sorted by column and esc_off is consistent");
    check(hp.esc_col.size() > 0, "PAL12 mixed-exponent matrix actually exercised code-15 escapes");
    {
        NcPal12Host hp2;
        check(nc_pal12_pack(w.data(), in, out, hp2, err) && hp2.sm == hp.sm && hp2.e4 == hp.e4 &&
                  hp2.esc_col == hp.esc_col && hp2.esc_exp == hp.esc_exp &&
                  std::memcmp(hp2.pal32, hp.pal32, sizeof(hp.pal32)) == 0,
              "PAL12 pack is deterministic across repeated calls");
    }
    // 2) Sidecar cache round-trip: two layers, multi-matrix each.
    const int in2 = 32, out2 = 16;
    std::vector<uint16_t> w2((size_t) in2 * (size_t) out2);
    for (size_t i = 0; i < w2.size(); ++i) w2[i] = (uint16_t) (next() & 0xFFFFu);
    NcPal12Host hp_b;
    check(nc_pal12_pack(w2.data(), in2, out2, hp_b, err), "PAL12 pack succeeds on the second matrix");
    std::vector<NcPal12LayerMeta> metas(2);
    std::vector<std::vector<uint8_t>> arenas(2);
    {
        std::vector<NcPal12MatMeta> m0;
        make_pal12_arena({hp, hp_b}, m0, arenas[0]);
        metas[0].arena_bytes = arenas[0].size();
        metas[0].mats = m0;
        std::vector<NcPal12MatMeta> m1;
        make_pal12_arena({hp_b}, m1, arenas[1]);
        metas[1].arena_bytes = arenas[1].size();
        metas[1].mats = m1;
    }
    const std::filesystem::path cache_path = work / "nc_unit_pal12_cache.bin";
    const std::filesystem::path bad_path = work / "nc_unit_pal12_cache_bad.bin";
    std::error_code ec;
    std::filesystem::remove(cache_path, ec);
    std::filesystem::remove(bad_path, ec);
    const std::vector<uint8_t> key = {'N', 'C', 'P', 'A', 'L', '1', '2', 'K', 7, 0, 0, 0};
    {
        NcPal12CacheWriter wr;
        check(wr.open(cache_path.string(), key, 2, err), "PAL12 cache writer opens");
        check(wr.add_layer(metas[0], arenas[0].data(), arenas[0].size(), err), "PAL12 cache writer adds layer 0");
        check(wr.add_layer(metas[1], arenas[1].data(), arenas[1].size(), err), "PAL12 cache writer adds layer 1");
        check(wr.finish(err), "PAL12 cache writer finishes and renames the sidecar");
    }
    check(std::filesystem::exists(cache_path) && !std::filesystem::exists(cache_path.string() + ".tmp"),
          "PAL12 sidecar exists and no temp file is left behind");
    uint64_t payload_hash = 0;
    uint64_t payload_bytes = 0;
    {
        NcPal12CacheReader rd;
        check(rd.open(cache_path.string(), key, 2, err), "PAL12 cache reader accepts a fresh sidecar");
        check(rd.layers() == 2, "PAL12 cache reader reports 2 layers");
        const bool payload_ok = rd.load_payload(err);
        if (!payload_ok) std::fprintf(stderr, "  PAL12 cache load_payload: %s\n", err.c_str());
        check(payload_ok, "PAL12 cache payload checksum verifies");
        payload_hash = rd.payload_hash();
        payload_bytes = rd.payload_bytes();
        bool same = rd.layers() == 2;
        for (uint32_t i = 0; i < 2 && same; ++i) {
            const NcPal12LayerMeta& lm = rd.layer(i);
            same = same && lm.arena_bytes == metas[i].arena_bytes && lm.mats.size() == metas[i].mats.size() &&
                   std::memcmp(rd.layer_arena(i), arenas[i].data(), arenas[i].size()) == 0;
            for (size_t j = 0; j < lm.mats.size() && same; ++j) {
                same = same && lm.mats[j].in == metas[i].mats[j].in && lm.mats[j].out == metas[i].mats[j].out &&
                       lm.mats[j].sm_off == metas[i].mats[j].sm_off &&
                       lm.mats[j].e4_off == metas[i].mats[j].e4_off &&
                       lm.mats[j].pal_off == metas[i].mats[j].pal_off &&
                       lm.mats[j].off_off == metas[i].mats[j].off_off &&
                       lm.mats[j].col_off == metas[i].mats[j].col_off &&
                       lm.mats[j].exp_off == metas[i].mats[j].exp_off &&
                       lm.mats[j].esc_col_count == metas[i].mats[j].esc_col_count;
            }
        }
        check(same, "PAL12 sidecar round-trip returns bitwise-identical arena bytes and metadata");
    }
    // A second writer run must atomically replace the existing sidecar.
    {
        NcPal12CacheWriter wr;
        check(wr.open(cache_path.string(), key, 1, err) && wr.add_layer(metas[0], arenas[0].data(), arenas[0].size(), err) &&
                  wr.finish(err),
              "PAL12 cache writer overwrites an existing sidecar");
        NcPal12CacheReader rd;
        check(rd.open(cache_path.string(), key, 1, err) && rd.load_payload(err) && rd.layers() == 1,
              "overwritten PAL12 sidecar reads back with 1 layer");
    }
    // Rebuild the 2-layer file for the negative tests.
    {
        NcPal12CacheWriter wr;
        check(wr.open(cache_path.string(), key, 2, err) && wr.add_layer(metas[0], arenas[0].data(), arenas[0].size(), err) &&
                  wr.add_layer(metas[1], arenas[1].data(), arenas[1].size(), err) && wr.finish(err),
              "PAL12 cache writer rebuilds the 2-layer sidecar");
    }
    auto read_file = [](const std::filesystem::path& p, std::vector<uint8_t>& out) {
        std::ifstream f(p, std::ios::binary);
        out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        return !out.empty();
    };
    auto write_file = [](const std::filesystem::path& p, const std::vector<uint8_t>& bytes) {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(bytes.data()), (std::streamsize) bytes.size());
        return (bool) f;
    };
    std::vector<uint8_t> bytes;
    check(read_file(cache_path, bytes), "PAL12 sidecar file is readable");
    // Wrong key / wrong layer count -> rejected at open.
    {
        NcPal12CacheReader rd;
        std::vector<uint8_t> bad_key = key;
        bad_key[8] ^= 0xFFu;
        check(!rd.open(cache_path.string(), bad_key, 2, err), "PAL12 cache rejects a stale key");
        check(!rd.open(cache_path.string(), key, 3, err), "PAL12 cache rejects a layer-count mismatch");
        NcPal12CacheReader rd2;
        check(!rd2.open(bad_path.string(), key, 2, err), "PAL12 cache reports a missing sidecar");
    }
    // Corrupt one payload byte -> open succeeds (header/index fine) but load_payload rejects the checksum.
    {
        std::vector<uint8_t> bad = bytes;
        const size_t payload_off = 128 + key.size();
        check(payload_off + 5 < bad.size(), "PAL12 sidecar has payload bytes to corrupt");
        bad[payload_off + 5] ^= 0x01u;
        check(write_file(bad_path, bad), "wrote corrupt PAL12 sidecar fixture");
        NcPal12CacheReader rd;
        const bool opened = rd.open(bad_path.string(), key, 2, err);
        check(opened && !rd.load_payload(err), "PAL12 cache rejects a corrupted payload checksum");
    }
    // Truncated file / bad magic -> rejected at open.
    {
        std::vector<uint8_t> bad = bytes;
        bad[3] = 'X';
        check(write_file(bad_path, bad), "wrote bad-magic PAL12 sidecar fixture");
        NcPal12CacheReader rd;
        check(!rd.open(bad_path.string(), key, 2, err), "PAL12 cache rejects a bad magic");
        std::vector<uint8_t> cut(bytes.begin(), bytes.begin() + (std::ptrdiff_t) (bytes.size() / 2));
        check(write_file(bad_path, cut), "wrote truncated PAL12 sidecar fixture");
        NcPal12CacheReader rd2;
        check(!rd2.open(bad_path.string(), key, 2, err), "PAL12 cache rejects a truncated sidecar");
    }
    // The layer index carries the layer arena size; a payload-byte flip is the only corruption load_payload checks,
    // so also verify that the measured payload hash covers every byte of both layers.
    check(payload_bytes == arenas[0].size() + arenas[1].size() && payload_hash != 0,
          "PAL12 cache payload hash covers both layer arenas");
    std::filesystem::remove(cache_path, ec);
    std::filesystem::remove(bad_path, ec);
}

// Phase 3B.5b: device-position sparse-attention path used inside local CUDA graphs must be bitwise identical to the
// host-position decode path for the same active keys: KV/indexer stores, iota, sparse attention (bypass non-split,
// bypass split, and 2048-key non-bypass), indexer scores and the deterministic radix top-k.
void test_sparse_dev_parity() {
    using namespace slender::nemochonk;
    const int n_heads = 16, head_dim = 256, kv_block = 128, nblocks = 2;
    const int max_pos = 2304, idx_dim = 128, idx_heads = 4, dsa_topk = 2048;
    const float scale = 1.0f / std::sqrt((float) head_dim);
    auto ck = [&](cudaError_t e, const char* what) { check(e == cudaSuccess, what); };
    auto same = [](const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; };
    std::mt19937 rng(0x5A17u);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    uint8_t *k_cache = nullptr, *v_cache = nullptr, *idx_cache = nullptr, *qbytes = nullptr, *sel = nullptr;
    float *k_scales = nullptr, *v_scales = nullptr, *idx_scales = nullptr, *wprime = nullptr, *scores = nullptr;
    float *q = nullptr, *out_h = nullptr, *out_d = nullptr, *split = nullptr;
    float *d_kvec = nullptr, *d_vvec = nullptr, *d_kraw = nullptr;
    int32_t *d_pos = nullptr, *iota = nullptr, *ids_h = nullptr, *ids_d = nullptr;
    uint16_t *ln_w = nullptr, *ln_b = nullptr;
    ck(cudaMalloc(&k_cache, (size_t) max_pos * head_dim), "sparse dev parity alloc");
    ck(cudaMalloc(&v_cache, (size_t) max_pos * head_dim), "sparse dev parity alloc");
    ck(cudaMalloc(&idx_cache, (size_t) max_pos * idx_dim), "sparse dev parity alloc");
    ck(cudaMalloc(&k_scales, (size_t) max_pos * nblocks * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&v_scales, (size_t) max_pos * nblocks * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&idx_scales, (size_t) max_pos * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&qbytes, (size_t) idx_heads * idx_dim), "sparse dev parity alloc");
    ck(cudaMalloc(&wprime, (size_t) idx_heads * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&scores, (size_t) max_pos * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&q, (size_t) n_heads * head_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&out_h, (size_t) n_heads * head_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&out_d, (size_t) n_heads * head_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&split, (size_t) 16 * 128 * 260 * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&d_kvec, (size_t) head_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&d_vvec, (size_t) head_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&d_kraw, (size_t) idx_dim * sizeof(float)), "sparse dev parity alloc");
    ck(cudaMalloc(&d_pos, sizeof(int32_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&iota, (size_t) max_pos * sizeof(int32_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&ids_h, (size_t) dsa_topk * sizeof(int32_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&ids_d, (size_t) dsa_topk * sizeof(int32_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&sel, (size_t) dsa_topk * sizeof(int32_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&ln_w, (size_t) idx_dim * sizeof(uint16_t)), "sparse dev parity alloc");
    ck(cudaMalloc(&ln_b, (size_t) idx_dim * sizeof(uint16_t)), "sparse dev parity alloc");
    std::string e;

    // ---- KV cache: fill every row with the host-position store, snapshot, then re-store sample rows with the
    //      device-position store using the SAME inputs and require the cache bytes to stay bitwise identical.
    const int samples[] = {0, 1, 63, 64, 127, 128, 129, 301, 2047, 2048, 2303};
    const int n_samples = (int) (sizeof(samples) / sizeof(samples[0]));
    std::vector<std::vector<float>> sam_k((size_t) n_samples), sam_v((size_t) n_samples);
    std::vector<float> kvec((size_t) head_dim), vvec((size_t) head_dim);
    for (int pos = 0; pos < max_pos; ++pos) {
        for (int d = 0; d < head_dim; ++d) { kvec[(size_t) d] = uf(rng); vvec[(size_t) d] = uf(rng); }
        for (int si = 0; si < n_samples; ++si) {
            if (samples[si] == pos) { sam_k[(size_t) si] = kvec; sam_v[(size_t) si] = vvec; }
        }
        ck(cudaMemcpy(d_kvec, kvec.data(), (size_t) head_dim * sizeof(float), cudaMemcpyHostToDevice), "sparse dev parity");
        ck(cudaMemcpy(d_vvec, vvec.data(), (size_t) head_dim * sizeof(float), cudaMemcpyHostToDevice), "sparse dev parity");
        check(nc_kv_quant_store(d_kvec, d_vvec, head_dim, kv_block, pos, k_cache, k_scales, v_cache, v_scales, e),
              "sparse dev parity: host KV store");
    }
    ck(cudaDeviceSynchronize(), "sparse dev parity sync");
    std::vector<uint8_t> k_snap((size_t) max_pos * head_dim), v_snap((size_t) max_pos * head_dim);
    std::vector<float> ks_snap((size_t) max_pos * nblocks), vs_snap((size_t) max_pos * nblocks);
    ck(cudaMemcpy(k_snap.data(), k_cache, k_snap.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
    ck(cudaMemcpy(v_snap.data(), v_cache, v_snap.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
    ck(cudaMemcpy(ks_snap.data(), k_scales, ks_snap.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
    ck(cudaMemcpy(vs_snap.data(), v_scales, vs_snap.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
    for (int si = 0; si < n_samples; ++si) {
        const int pos = samples[si];
        ck(cudaMemcpy(d_kvec, sam_k[(size_t) si].data(), (size_t) head_dim * sizeof(float), cudaMemcpyHostToDevice),
           "sparse dev parity");
        ck(cudaMemcpy(d_vvec, sam_v[(size_t) si].data(), (size_t) head_dim * sizeof(float), cudaMemcpyHostToDevice),
           "sparse dev parity");
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "sparse dev parity");
        check(nc_kv_quant_store_dev(d_kvec, d_vvec, head_dim, kv_block, d_pos, k_cache, k_scales, v_cache, v_scales, e),
              "sparse dev parity: device KV store");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        std::vector<uint8_t> kb((size_t) head_dim), vb((size_t) head_dim);
        std::vector<float> ks((size_t) nblocks), vs((size_t) nblocks);
        ck(cudaMemcpy(kb.data(), k_cache + (size_t) pos * head_dim, kb.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
        ck(cudaMemcpy(vb.data(), v_cache + (size_t) pos * head_dim, vb.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
        ck(cudaMemcpy(ks.data(), k_scales + (size_t) pos * nblocks, ks.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "sparse dev parity");
        ck(cudaMemcpy(vs.data(), v_scales + (size_t) pos * nblocks, vs.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "sparse dev parity");
        check(same(kb.data(), k_snap.data() + (size_t) pos * head_dim, kb.size()) &&
                  same(vb.data(), v_snap.data() + (size_t) pos * head_dim, vb.size()) &&
                  same(ks.data(), ks_snap.data() + (size_t) pos * nblocks, ks.size() * sizeof(float)) &&
                  same(vs.data(), vs_snap.data() + (size_t) pos * nblocks, vs.size() * sizeof(float)),
              "3B.5b sparse dev parity: device-position KV store is bitwise identical to the host-position store");
    }

    // ---- Indexer key cache: same snapshot / re-store test on sample rows.
    std::vector<uint16_t> lnw_h((size_t) idx_dim), lnb_h((size_t) idx_dim);
    for (int d = 0; d < idx_dim; ++d) { lnw_h[(size_t) d] = bf16_bits(0.5f + 0.25f * uf(rng)); lnb_h[(size_t) d] = bf16_bits(0.1f * uf(rng)); }
    ck(cudaMemcpy(ln_w, lnw_h.data(), lnw_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "sparse dev parity");
    ck(cudaMemcpy(ln_b, lnb_h.data(), lnb_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "sparse dev parity");
    std::vector<float> kraw((size_t) idx_dim);
    std::vector<std::vector<float>> sam_kraw((size_t) n_samples);
    for (int pos = 0; pos < max_pos; ++pos) {
        for (int d = 0; d < idx_dim; ++d) kraw[(size_t) d] = uf(rng);
        for (int si = 0; si < n_samples; ++si) {
            if (samples[si] == pos) sam_kraw[(size_t) si] = kraw;
        }
        ck(cudaMemcpy(d_kraw, kraw.data(), (size_t) idx_dim * sizeof(float), cudaMemcpyHostToDevice), "sparse dev parity");
        check(nc_indexer_k_store(d_kraw, ln_w, ln_b, idx_dim, 1e-6f, pos, idx_cache, idx_scales, e),
              "sparse dev parity: host indexer K store");
    }
    ck(cudaDeviceSynchronize(), "sparse dev parity sync");
    std::vector<uint8_t> ic_snap((size_t) max_pos * idx_dim);
    std::vector<float> is_snap((size_t) max_pos);
    ck(cudaMemcpy(ic_snap.data(), idx_cache, ic_snap.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
    ck(cudaMemcpy(is_snap.data(), idx_scales, is_snap.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
    for (int si = 0; si < n_samples; ++si) {
        const int pos = samples[si];
        ck(cudaMemcpy(d_kraw, sam_kraw[(size_t) si].data(), (size_t) idx_dim * sizeof(float), cudaMemcpyHostToDevice),
           "sparse dev parity");
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "sparse dev parity");
        check(nc_indexer_k_store_dev(d_kraw, ln_w, ln_b, idx_dim, 1e-6f, d_pos, idx_cache, idx_scales, e),
              "sparse dev parity: device indexer K store");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        std::vector<uint8_t> ib((size_t) idx_dim);
        float isb = 0.0f;
        ck(cudaMemcpy(ib.data(), idx_cache + (size_t) pos * idx_dim, ib.size(), cudaMemcpyDeviceToHost), "sparse dev parity");
        ck(cudaMemcpy(&isb, idx_scales + pos, sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
        check(same(ib.data(), ic_snap.data() + (size_t) pos * idx_dim, ib.size()) &&
                  same(&isb, is_snap.data() + pos, sizeof(float)),
              "3B.5b sparse dev parity: device-position indexer K store is bitwise identical to the host-position store");
    }

    // ---- Random query buffer, indexer q bytes / weights.
    std::vector<float> qh((size_t) n_heads * head_dim);
    for (float& v : qh) v = uf(rng);
    ck(cudaMemcpy(q, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice), "sparse dev parity");
    std::vector<uint8_t> qb_h((size_t) idx_heads * idx_dim);
    for (uint8_t& b : qb_h) b = (uint8_t) (rng() % 127u);
    std::vector<float> wp_h((size_t) idx_heads);
    for (float& v : wp_h) v = 0.5f + 0.5f * uf(rng);
    ck(cudaMemcpy(qbytes, qb_h.data(), qb_h.size(), cudaMemcpyHostToDevice), "sparse dev parity");
    ck(cudaMemcpy(wprime, wp_h.data(), wp_h.size() * sizeof(float), cudaMemcpyHostToDevice), "sparse dev parity");

    // ---- Bypass positions (selected = iota 0..POS, like the indexer-bypass path): non-split (POS=50, active keys
    //      < 128) and split (POS=300, active keys 301, split_k=10).  The local graph passes max_sel=dsa_topk and the
    //      split count derived from min(dsa_topk, POS+1); both must match the host-position dispatch exactly.
    auto bypass_case = [&](int pos, const char* what) {
        std::string le;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), what);
        const int sel_count = pos + 1;
        const int split_k = nc_m1_sp_split_k(sel_count);
        check(nc_iota_i32(iota, sel_count, le), what);
        check(nc_sparse_attn(q, k_cache, k_scales, v_cache, v_scales, iota, sel_count, n_heads, head_dim, kv_block,
                             scale, out_h, le, nullptr, sel_count >= 128 ? split : nullptr,
                             sel_count >= 128 ? split_k : 1),
              what);
        check(nc_iota_i32_dev(iota, d_pos, dsa_topk, le), what);
        check(nc_sparse_attn_dev(q, k_cache, k_scales, v_cache, v_scales, iota, d_pos, dsa_topk, n_heads, head_dim,
                                 kv_block, scale, out_d, le, nullptr, split, split_k, sel_count),
              what);
        ck(cudaDeviceSynchronize(), what);
        std::vector<float> oh((size_t) n_heads * head_dim), od((size_t) n_heads * head_dim);
        ck(cudaMemcpy(oh.data(), out_h, oh.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        ck(cudaMemcpy(od.data(), out_d, od.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        check(same(oh.data(), od.data(), oh.size() * sizeof(float)), what);
    };
    bypass_case(50, "3B.5b sparse dev parity: bypass non-split (POS=50) matches the host-position path bitwise");
    bypass_case(300, "3B.5b sparse dev parity: bypass split (POS=300) matches the host-position path bitwise");

    // ---- Non-bypass position POS=2299 (> dsa_topk): indexer scores, radix top-k (2048 keys), split sparse attention.
    {
        const int pos = 2299;
        std::string le;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "sparse dev parity");
        check(nc_indexer_scores(qbytes, wprime, idx_heads, idx_dim, idx_cache, idx_scales, pos + 1, scores, le),
              "sparse dev parity: host indexer scores");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        std::vector<float> sh((size_t) (pos + 1)), sd((size_t) (pos + 1));
        ck(cudaMemcpy(sh.data(), scores, sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
        check(nc_indexer_scores_dev(qbytes, wprime, idx_heads, idx_dim, idx_cache, idx_scales, d_pos, 4096, scores, le),
              "sparse dev parity: device indexer scores");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        ck(cudaMemcpy(sd.data(), scores, sd.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
        check(same(sh.data(), sd.data(), sh.size() * sizeof(float)),
              "3B.5b sparse dev parity: device-position indexer scores match the host-position scores bitwise");
        check(nc_dsa_topk_gpu(scores, pos + 1, dsa_topk, ids_h, le), "sparse dev parity: host top-k");
        check(nc_dsa_topk_gpu_dev(scores, d_pos, dsa_topk, 4096, ids_d, le), "sparse dev parity: device top-k");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        std::vector<int32_t> ih((size_t) dsa_topk), idd((size_t) dsa_topk);
        ck(cudaMemcpy(ih.data(), ids_h, ih.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "sparse dev parity");
        ck(cudaMemcpy(idd.data(), ids_d, idd.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "sparse dev parity");
        check(same(ih.data(), idd.data(), ih.size() * sizeof(int32_t)),
              "3B.5b sparse dev parity: device-position radix top-k ids match the host-position ids bitwise");
        check(nc_sparse_attn(q, k_cache, k_scales, v_cache, v_scales, ids_h, dsa_topk, n_heads, head_dim, kv_block,
                             scale, out_h, le, nullptr, split, 64),
              "sparse dev parity: host split sparse attention");
        check(nc_sparse_attn_dev(q, k_cache, k_scales, v_cache, v_scales, ids_d, d_pos, dsa_topk, n_heads, head_dim,
                                 kv_block, scale, out_d, le, nullptr, split, 64, dsa_topk),
              "sparse dev parity: device split sparse attention");
        ck(cudaDeviceSynchronize(), "sparse dev parity sync");
        std::vector<float> oh((size_t) n_heads * head_dim), od((size_t) n_heads * head_dim);
        ck(cudaMemcpy(oh.data(), out_h, oh.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
        ck(cudaMemcpy(od.data(), out_d, od.size() * sizeof(float), cudaMemcpyDeviceToHost), "sparse dev parity");
        check(same(oh.data(), od.data(), oh.size() * sizeof(float)),
              "3B.5b sparse dev parity: non-bypass split sparse attention (POS=2299, 2048 keys) matches the host path bitwise");
    }

    cudaFree(k_cache); cudaFree(v_cache); cudaFree(idx_cache); cudaFree(qbytes); cudaFree(sel);
    cudaFree(k_scales); cudaFree(v_scales); cudaFree(idx_scales); cudaFree(wprime); cudaFree(scores);
    cudaFree(q); cudaFree(out_h); cudaFree(out_d); cudaFree(split);
    cudaFree(d_kvec); cudaFree(d_vvec); cudaFree(d_kraw); cudaFree(d_pos); cudaFree(iota);
    cudaFree(ids_h); cudaFree(ids_d); cudaFree(ln_w); cudaFree(ln_b);
}

// ---- Phase 3B.5c: host references for the vectorized indexer scorer and streamlined radix top-k ---------------
// E4M3FN -> FP32 (exact for every finite code; same table the device software e4m3_to_f32 computes).
float ref_e4m3_value(uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp = (code >> 3) & 0x0F;
    const int mant = code & 0x07;
    if (exp == 15 && mant == 7) return std::numeric_limits<float>::quiet_NaN();
    float v;
    if (exp == 0) v = std::ldexp((float) mant, -9);
    else v = std::ldexp(1.0f + (float) mant / 8.0f, exp - 7);
    return sign ? -v : v;
}

// Pre-3B.5c warp scorer reduction: lane i (0..31) fmaf chain over d=4i+128k (4 dims per step), then the
// shfl_down(off=16,8,4,2,1) tree (out-of-range lanes re-add their own value, which never reaches lane 0), then
// `if (dot > 0) sum = fmaf(wprime[h], dot, sum)` per head and `scores = kscales * sum`.
void ref_indexer_scores_old_order(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim,
                                  const uint8_t* kcache, const float* kscales, int n, float* out) {
    for (int s = 0; s < n; ++s) {
        const uint8_t* krow = kcache + (size_t) s * (size_t) idx_dim;
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const uint8_t* qrow = qbytes + (size_t) h * (size_t) idx_dim;
            float v[32];
            for (int i = 0; i < 32; ++i) {
                float dot = 0.0f;
                for (int d = i * 4; d < idx_dim; d += 128) {
                    for (int t = 0; t < 4; ++t) {
                        const float qf = ref_e4m3_value(qrow[d + t]);
                        const float kf = ref_e4m3_value(krow[d + t]);
                        dot = std::fmaf(qf, kf, dot);
                    }
                }
                v[i] = dot;
            }
            for (int off = 16; off > 0; off >>= 1) {
                float w[32];
                for (int i = 0; i < 32; ++i) w[i] = v[i] + ((i + off < 32) ? v[i + off] : v[i]);
                for (int i = 0; i < 32; ++i) v[i] = w[i];
            }
            const float dot = v[0];
            if (dot > 0.0f) sum = std::fmaf(wprime[h], dot, sum);
        }
        out[s] = kscales[s] * sum;
    }
}

// Scalar fallback (k_indexer_scores) order: per head d=0..idx_dim-1; groups of 4 via fmaf, then scalar tail.
void ref_indexer_scores_scalar_order(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim,
                                     const uint8_t* kcache, const float* kscales, int n, float* out) {
    for (int s = 0; s < n; ++s) {
        const uint8_t* krow = kcache + (size_t) s * (size_t) idx_dim;
        float sum = 0.0f;
        for (int h = 0; h < heads; ++h) {
            const uint8_t* qrow = qbytes + (size_t) h * (size_t) idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; ++d)
                dot = std::fmaf(ref_e4m3_value(qrow[d]), ref_e4m3_value(krow[d]), dot);
            if (dot > 0.0f) sum = std::fmaf(wprime[h], dot, sum);
        }
        out[s] = kscales[s] * sum;
    }
}

uint32_t ref_desc_key(float f) {
    if (std::isnan(f)) return 0u;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

// Exact top-k contract: kk = min(k, n) largest keys; emit every key > thresh in ascending index order, then every
// key == thresh in ascending index order, capped at kk.  (Note: when n <= k the kk-th key is still treated as the
// threshold tie group, so the minimum-key index comes last; the old radix kernel did the same.)
std::vector<int32_t> ref_topk_ids(const float* scores, int n, int k) {
    const int kk = (k < n) ? k : n;
    std::vector<uint32_t> keys((size_t) n);
    for (int i = 0; i < n; ++i) keys[(size_t) i] = ref_desc_key(scores[i]);
    std::vector<uint32_t> sorted = keys;
    std::nth_element(sorted.begin(), sorted.begin() + (kk - 1), sorted.end(), [](uint32_t a, uint32_t b) { return a > b; });
    const uint32_t thresh = sorted[(size_t) (kk - 1)];
    std::vector<int32_t> out;
    out.reserve((size_t) kk);
    for (int i = 0; i < n && (int) out.size() < kk; ++i)
        if (keys[(size_t) i] > thresh) out.push_back((int32_t) i);
    for (int i = 0; i < n && (int) out.size() < kk; ++i)
        if (keys[(size_t) i] == thresh) out.push_back((int32_t) i);
    return out;
}

// Phase 3B.5c: 32K/150K vectorized scorer and streamlined radix top-k bitwise checks + microbench (host-pos and
// dev-pos), long-length mcta top-k vs the same reference, forced ties at the threshold, -0.0/+0.0, NaN, n<k / n==k,
// and the synth (idx_dim=16) / non-multiple-of-16 fallback geometries.
void test_sparse_indexer_vec_long() {
    using namespace slender::nemochonk;
    std::string e;
    auto ck = [&](cudaError_t ce, const char* what) { check(ce == cudaSuccess, what); };
    auto same = [](const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; };
    std::mt19937 rng(0x3B5C2026u);
    auto u01 = [&]() { return (float) (rng() & 0xFFFFFFu) / (float) 0x1000000u; };
    auto rand_e4m3 = [&]() -> uint8_t { return (uint8_t) (((rng() & 1u) << 7) | (rng() % 127u)); };

    // ---- A) geometry sweep: host-pos and dev-pos scores vs the old reduction-order reference.
    struct Geo {
        int heads, idx_dim, n;
        bool scalar_order;
    };
    const Geo geos[] = {
        {4, 128, 37, false},  {4, 128, 129, false}, {2, 16, 37, false}, {4, 256, 53, false},
        {8, 64, 71, false},   {3, 144, 29, false},  {16, 128, 17, false}, {2, 20, 33, true},
        {1, 8, 19, true},
    };
    for (const Geo& g : geos) {
        const int n = g.n;
        std::vector<uint8_t> kc((size_t) n * (size_t) g.idx_dim), qb((size_t) g.heads * (size_t) g.idx_dim);
        for (uint8_t& b : kc) b = rand_e4m3();
        for (uint8_t& b : qb) b = rand_e4m3();
        std::vector<float> wp((size_t) g.heads), ks((size_t) n);
        for (float& w : wp) w = -0.2f + 1.4f * u01();  // mixed sign
        for (int s = 0; s < n; ++s) ks[(size_t) s] = std::ldexp(1.0f, (int) (rng() % 7u) - 3);
        std::vector<float> ref((size_t) n);
        if (g.scalar_order)
            ref_indexer_scores_scalar_order(qb.data(), wp.data(), g.heads, g.idx_dim, kc.data(), ks.data(), n, ref.data());
        else
            ref_indexer_scores_old_order(qb.data(), wp.data(), g.heads, g.idx_dim, kc.data(), ks.data(), n, ref.data());
        uint8_t *d_kc = nullptr, *d_qb = nullptr;
        float *d_wp = nullptr, *d_ks = nullptr, *d_sh = nullptr, *d_sd = nullptr;
        int32_t* d_pos = nullptr;
        ck(cudaMalloc(&d_kc, kc.size()), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_qb, qb.size()), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_wp, wp.size() * sizeof(float)), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_ks, ks.size() * sizeof(float)), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_sh, (size_t) n * sizeof(float)), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_sd, (size_t) n * sizeof(float)), "3B.5c indexer alloc");
        ck(cudaMalloc(&d_pos, sizeof(int32_t)), "3B.5c indexer alloc");
        ck(cudaMemcpy(d_kc, kc.data(), kc.size(), cudaMemcpyHostToDevice), "3B.5c indexer copy");
        ck(cudaMemcpy(d_qb, qb.data(), qb.size(), cudaMemcpyHostToDevice), "3B.5c indexer copy");
        ck(cudaMemcpy(d_wp, wp.data(), wp.size() * sizeof(float), cudaMemcpyHostToDevice), "3B.5c indexer copy");
        ck(cudaMemcpy(d_ks, ks.data(), ks.size() * sizeof(float), cudaMemcpyHostToDevice), "3B.5c indexer copy");
        const int32_t pos = n - 1;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c indexer copy");
        check(nc_indexer_scores(d_qb, d_wp, g.heads, g.idx_dim, d_kc, d_ks, n, d_sh, e),
              "3B.5c indexer: host-pos launch");
        check(nc_indexer_scores_dev(d_qb, d_wp, g.heads, g.idx_dim, d_kc, d_ks, d_pos, n, d_sd, e),
              "3B.5c indexer: dev-pos launch");
        ck(cudaDeviceSynchronize(), "3B.5c indexer sync");
        std::vector<float> sh((size_t) n), sd((size_t) n);
        ck(cudaMemcpy(sh.data(), d_sh, sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c indexer copy");
        ck(cudaMemcpy(sd.data(), d_sd, sd.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c indexer copy");
        char what[200];
        std::snprintf(what, sizeof(what),
                      "3B.5c indexer scores (heads=%d idx_dim=%d n=%d): host-pos matches the old reduction order bitwise",
                      g.heads, g.idx_dim, n);
        check(same(sh.data(), ref.data(), ref.size() * sizeof(float)), what);
        std::snprintf(what, sizeof(what),
                      "3B.5c indexer scores (heads=%d idx_dim=%d n=%d): dev-pos matches the old reduction order bitwise",
                      g.heads, g.idx_dim, n);
        check(same(sd.data(), ref.data(), ref.size() * sizeof(float)), what);
        cudaFree(d_kc); cudaFree(d_qb); cudaFree(d_wp); cudaFree(d_ks); cudaFree(d_sh); cudaFree(d_sd);
        cudaFree(d_pos);
    }
    check(true, "3B.5c indexer: geometry sweep (incl. idx_dim=16 synth, idx_dim=256, idx_dim=144 partial lane, "
                "idx_dim=64, 16 heads, and idx_dim=8/20 scalar fallback) completed");

    // ---- B) Long-length tests: 32K (32769, bucket max_n=36864) and 150K (150001, bucket max_n=163840).
    const int long_max = 163840;  // 150K local-graph bucket (sp_gmax at ctx 155648)
    const int n32 = 32769, n150 = 150001, kk = 2048, heads = 4, idx_dim = 128;
    std::vector<uint8_t> kc_h((size_t) n150 * idx_dim), qb_h((size_t) heads * idx_dim);
    for (uint8_t& b : kc_h) b = rand_e4m3();
    for (uint8_t& b : qb_h) b = rand_e4m3();
    std::vector<float> wp_h((size_t) heads), ks_h((size_t) long_max);
    for (float& w : wp_h) w = -0.2f + 1.4f * u01();
    for (int s = 0; s < long_max; ++s) ks_h[(size_t) s] = std::ldexp(1.0f, (int) (rng() % 7u) - 3);
    std::vector<float> ref32((size_t) n32), ref150((size_t) n150);
    ref_indexer_scores_old_order(qb_h.data(), wp_h.data(), heads, idx_dim, kc_h.data(), ks_h.data(), n32, ref32.data());
    ref_indexer_scores_old_order(qb_h.data(), wp_h.data(), heads, idx_dim, kc_h.data(), ks_h.data(), n150, ref150.data());

    uint8_t *d_kc = nullptr, *d_qb = nullptr;
    float *d_wp = nullptr, *d_ks = nullptr, *d_sh = nullptr, *d_sd = nullptr;
    int32_t *d_pos = nullptr, *d_ids_h = nullptr, *d_ids_d = nullptr, *d_ids_m = nullptr;
    ck(cudaMalloc(&d_kc, (size_t) long_max * idx_dim), "3B.5c long alloc");
    ck(cudaMalloc(&d_qb, qb_h.size()), "3B.5c long alloc");
    ck(cudaMalloc(&d_wp, wp_h.size() * sizeof(float)), "3B.5c long alloc");
    ck(cudaMalloc(&d_ks, ks_h.size() * sizeof(float)), "3B.5c long alloc");
    ck(cudaMalloc(&d_sh, (size_t) long_max * sizeof(float)), "3B.5c long alloc");
    ck(cudaMalloc(&d_sd, (size_t) long_max * sizeof(float)), "3B.5c long alloc");
    ck(cudaMalloc(&d_pos, sizeof(int32_t)), "3B.5c long alloc");
    ck(cudaMalloc(&d_ids_h, (size_t) kk * sizeof(int32_t)), "3B.5c long alloc");
    ck(cudaMalloc(&d_ids_d, (size_t) kk * sizeof(int32_t)), "3B.5c long alloc");
    ck(cudaMalloc(&d_ids_m, (size_t) kk * sizeof(int32_t)), "3B.5c long alloc");
    ck(cudaMemcpy(d_kc, kc_h.data(), kc_h.size(), cudaMemcpyHostToDevice), "3B.5c long copy");
    ck(cudaMemcpy(d_qb, qb_h.data(), qb_h.size(), cudaMemcpyHostToDevice), "3B.5c long copy");
    ck(cudaMemcpy(d_wp, wp_h.data(), wp_h.size() * sizeof(float), cudaMemcpyHostToDevice), "3B.5c long copy");
    ck(cudaMemcpy(d_ks, ks_h.data(), ks_h.size() * sizeof(float), cudaMemcpyHostToDevice), "3B.5c long copy");

    // 32K: dev-pos uses the 36864 bucket with d_pos=32768; the tail [n32, 36864) must stay untouched.
    {
        const int bucket = 36864;
        const int32_t pos = n32 - 1;
        std::vector<float> sentinel((size_t) bucket, 12345.0f);
        ck(cudaMemcpy(d_sd, sentinel.data(), (size_t) bucket * sizeof(float), cudaMemcpyHostToDevice), "3B.5c 32k init");
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c 32k pos");
        check(nc_indexer_scores(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, n32, d_sh, e), "3B.5c 32K host scores launch");
        check(nc_indexer_scores_dev(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, d_pos, bucket, d_sd, e),
              "3B.5c 32K dev scores launch");
        ck(cudaDeviceSynchronize(), "3B.5c 32K sync");
        std::vector<float> sh((size_t) n32), sd((size_t) bucket);
        ck(cudaMemcpy(sh.data(), d_sh, sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c 32K copy");
        ck(cudaMemcpy(sd.data(), d_sd, sd.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c 32K copy");
        check(same(sh.data(), ref32.data(), ref32.size() * sizeof(float)),
              "3B.5c 32K (n=32769) host-pos vectorized scores match the old reduction order bitwise");
        check(same(sd.data(), ref32.data(), ref32.size() * sizeof(float)),
              "3B.5c 32K (n=32769) dev-pos vectorized scores match the old reduction order bitwise");
        check(same(sd.data() + n32, sentinel.data() + n32, (size_t) (bucket - n32) * sizeof(float)),
              "3B.5c 32K dev-pos scores leave positions >= n untouched (bucket-sized grid)");
        // top-k: host-pos, dev-pos, and the reference.
        const std::vector<int32_t> rid = ref_topk_ids(ref32.data(), n32, kk);
        std::vector<int32_t> ih((size_t) kk), idd((size_t) kk);
        check(nc_dsa_topk_gpu(d_sh, n32, kk, d_ids_h, e), "3B.5c 32K host top-k launch");
        check(nc_dsa_topk_gpu_dev(d_sd, d_pos, kk, bucket, d_ids_d, e), "3B.5c 32K dev top-k launch");
        ck(cudaDeviceSynchronize(), "3B.5c 32K topk sync");
        ck(cudaMemcpy(ih.data(), d_ids_h, ih.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c 32K topk copy");
        ck(cudaMemcpy(idd.data(), d_ids_d, idd.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c 32K topk copy");
        check(ih == rid, "3B.5c 32K top-2048 host-pos ids match the exact threshold/ascending-index reference");
        check(idd == rid, "3B.5c 32K top-2048 dev-pos ids match the exact threshold/ascending-index reference");
        check(ih == idd, "3B.5c 32K top-2048 host-pos and dev-pos ids are identical");
    }

    // 150K: dev-pos uses the 163840 bucket with d_pos=150000; host-pos, dev-pos and the existing mcta path must
    // all equal the reference (and each other).
    {
        const int bucket = long_max;
        const int32_t pos = n150 - 1;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c 150k pos");
        check(nc_indexer_scores(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, n150, d_sh, e), "3B.5c 150K host scores launch");
        check(nc_indexer_scores_dev(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, d_pos, bucket, d_sd, e),
              "3B.5c 150K dev scores launch");
        ck(cudaDeviceSynchronize(), "3B.5c 150K sync");
        std::vector<float> sh((size_t) n150), sd((size_t) n150);
        ck(cudaMemcpy(sh.data(), d_sh, sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c 150K copy");
        ck(cudaMemcpy(sd.data(), d_sd, sd.size() * sizeof(float), cudaMemcpyDeviceToHost), "3B.5c 150K copy");
        check(same(sh.data(), ref150.data(), ref150.size() * sizeof(float)),
              "3B.5c 150K (n=150001) host-pos vectorized scores match the old reduction order bitwise");
        check(same(sd.data(), ref150.data(), ref150.size() * sizeof(float)),
              "3B.5c 150K (n=150001) dev-pos vectorized scores match the old reduction order bitwise");
        const std::vector<int32_t> rid = ref_topk_ids(ref150.data(), n150, kk);
        std::vector<int32_t> ih((size_t) kk), idd((size_t) kk), im((size_t) kk);
        check(nc_dsa_topk_gpu(d_sh, n150, kk, d_ids_h, e), "3B.5c 150K host top-k launch");
        check(nc_dsa_topk_gpu_dev(d_sd, d_pos, kk, bucket, d_ids_d, e), "3B.5c 150K dev top-k launch");
        check(nc_dsa_topk_gpu_batched(d_sh, n150, /*tq=*/1, /*base_pos=*/n150 - 1, kk, d_ids_m, e),
              "3B.5c 150K mcta top-k launch");
        ck(cudaDeviceSynchronize(), "3B.5c 150K topk sync");
        ck(cudaMemcpy(ih.data(), d_ids_h, ih.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c 150K topk copy");
        ck(cudaMemcpy(idd.data(), d_ids_d, idd.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c 150K topk copy");
        ck(cudaMemcpy(im.data(), d_ids_m, im.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c 150K topk copy");
        check(ih == rid, "3B.5c 150K top-2048 host-pos ids match the exact threshold/ascending-index reference");
        check(idd == rid, "3B.5c 150K top-2048 dev-pos ids match the exact threshold/ascending-index reference");
        check(im == rid, "3B.5c 150K top-2048 mcta (tq=1) ids match the exact threshold/ascending-index reference");
        check(ih == idd && ih == im, "3B.5c 150K top-2048 ids identical across host-pos, dev-pos and mcta");

        // Microbench: per-call means on a non-blocking stream (like the engine's decode stream) so the measured
        // time is GPU work + real launch gaps.  Prints only; no pass/fail on timing.
        cudaStream_t bs = nullptr;
        ck(cudaStreamCreateWithFlags(&bs, cudaStreamNonBlocking), "3B.5c bench stream");
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        ck(cudaEventCreate(&ev0), "3B.5c bench event");
        ck(cudaEventCreate(&ev1), "3B.5c bench event");
        auto time_us = [&](auto&& fn, int reps) -> double {
            ck(cudaStreamSynchronize(bs), "3B.5c bench pre-sync");
            cudaEventRecord(ev0, bs);
            for (int i = 0; i < reps; ++i) fn();
            cudaEventRecord(ev1, bs);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            return (double) ms * 1000.0 / (double) reps;
        };
        const int32_t pos32 = n32 - 1;
        ck(cudaMemcpyAsync(d_pos, &pos32, sizeof(int32_t), cudaMemcpyHostToDevice, bs), "3B.5c bench pos");
        ck(cudaStreamSynchronize(bs), "3B.5c bench sync");
        const double s32h = time_us([&] { (void) nc_indexer_scores(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, n32, d_sh, e, bs); }, 200);
        const double s32d = time_us([&] { (void) nc_indexer_scores_dev(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, d_pos, 36864, d_sd, e, bs); }, 200);
        const double t32h = time_us([&] { (void) nc_dsa_topk_gpu(d_sh, n32, kk, d_ids_h, e, bs); }, 200);
        const double t32d = time_us([&] { (void) nc_dsa_topk_gpu_dev(d_sd, d_pos, kk, 36864, d_ids_d, e, bs); }, 200);
        const int32_t pos150 = n150 - 1;
        ck(cudaMemcpyAsync(d_pos, &pos150, sizeof(int32_t), cudaMemcpyHostToDevice, bs), "3B.5c bench pos");
        ck(cudaStreamSynchronize(bs), "3B.5c bench sync");
        const double s150h = time_us([&] { (void) nc_indexer_scores(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, n150, d_sh, e, bs); }, 100);
        const double s150d = time_us([&] { (void) nc_indexer_scores_dev(d_qb, d_wp, heads, idx_dim, d_kc, d_ks, d_pos, bucket, d_sd, e, bs); }, 100);
        const double t150h = time_us([&] { (void) nc_dsa_topk_gpu(d_sh, n150, kk, d_ids_h, e, bs); }, 100);
        const double t150d = time_us([&] { (void) nc_dsa_topk_gpu_dev(d_sd, d_pos, kk, bucket, d_ids_d, e, bs); }, 100);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        ck(cudaDeviceSynchronize(), "3B.5c bench sync");
        ck(cudaStreamDestroy(bs), "3B.5c bench stream destroy");
        std::fprintf(stderr,
                     "[3B.5c bench] per call on non-blocking stream: 32K scores host=%.2fus dev=%.2fus topk host=%.2fus "
                     "dev=%.2fus | 150K scores host=%.2fus dev=%.2fus topk(host route)=%.2fus topk(dev route)=%.2fus\n",
                     s32h, s32d, t32h, t32d, s150h, s150d, t150h, t150d);
        ck(cudaMemcpy(d_pos, &pos150, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c bench restore pos");
    }

    // ---- C) tie/boundary top-k cases (small n + one long forced-tie case at 150K).
    {
        struct TopkCase {
            const char* name;
            std::vector<float> v;
            int k;
        };
        std::vector<TopkCase> cases;
        {
            // n < k: duplicates, NaNs, +0.0/-0.0 (kk = min(k, n) = n; the minimum-key tie group still goes last).
            std::vector<float> v(100);
            for (int i = 0; i < 100; ++i) v[(size_t) i] = -1.0f + 2.0f * u01();
            for (int i = 0; i < 100; i += 7) v[(size_t) i] = 2.0f;
            for (int i = 3; i < 100; i += 19) v[(size_t) i] = std::numeric_limits<float>::quiet_NaN();
            for (int i = 5; i < 100; i += 13) v[(size_t) i] = 0.0f;
            for (int i = 9; i < 100; i += 17) v[(size_t) i] = -0.0f;
            cases.push_back({"n<k (n=100,k=2048) with ties/NaN/zeros", std::move(v), 2048});
        }
        {
            // n == k+ties: three-way tie at the minimum (the kk-th key is that tie group).
            std::vector<float> v(2051);
            for (int i = 0; i < 2051; ++i) v[(size_t) i] = 100.0f - 0.01f * (float) i + 0.001f * u01();
            v[2048] = -50.0f; v[2049] = -50.0f; v[2050] = -50.0f;
            cases.push_back({"n==k with a three-way tie at the minimum", std::move(v), 2051});
        }
        {
            // n == k exactly with all-distinct keys: the unique minimum key is still the threshold tie group.
            std::vector<float> v(2048);
            for (int i = 0; i < 2048; ++i) v[(size_t) i] = (float) (2048 - i) * 0.5f;
            cases.push_back({"n==k all distinct", std::move(v), 2048});
        }
        {
            // Forced ties at the threshold: 90 x 5.0 then 200 x 3.0; top-100 takes all 90 and the first 10 of the ties.
            std::vector<float> v(5000);
            for (int i = 0; i < 5000; ++i) v[(size_t) i] = -1.0f + 0.5f * u01();
            for (int i = 300; i < 390; ++i) v[(size_t) i] = 5.0f;
            for (int i = 400; i < 600; ++i) v[(size_t) i] = 3.0f;
            v[77] = std::numeric_limits<float>::infinity();
            v[88] = -std::numeric_limits<float>::infinity();
            v[99] = std::numeric_limits<float>::quiet_NaN();
            cases.push_back({"forced ties at threshold", std::move(v), 100});
        }
        {
            // -0.0 / +0.0 ordering and NaN exclusion: +0.0 sorts above -0.0; NaN never selected.
            std::vector<float> v = {0.0f, -0.0f, 1.0f, -1.0f, 0.0f, 0.0f, -0.0f, std::numeric_limits<float>::quiet_NaN(),
                                    -0.0f, 2.0f};
            cases.push_back({"signed zeros + NaN", std::move(v), 5});
        }
        {
            // More NaNs (1500) than free slots: the 100 selected ids must all be finite, plus a tie block at the top.
            std::vector<float> v(3000);
            for (int i = 0; i < 3000; ++i) v[(size_t) i] = -2.0f + 4.0f * u01();
            for (int i = 0; i < 3000; i += 2) v[(size_t) i] = std::numeric_limits<float>::quiet_NaN();
            for (int i = 1; i < 300; i += 4) v[(size_t) i] = 7.0f;
            cases.push_back({"many NaNs + top tie block", std::move(v), 100});
        }
        int case_idx = 0;
        for (const TopkCase& tc : cases) {
            const int n = (int) tc.v.size();
            const int k = tc.k;
            const int nid = std::min(k, n);
            const std::vector<int32_t> rid = ref_topk_ids(tc.v.data(), n, k);
            float* d_sc = nullptr;
            int32_t *d_ids = nullptr, *d_ids2 = nullptr, *d_p = nullptr;
            ck(cudaMalloc(&d_sc, (size_t) n * sizeof(float)), "3B.5c tie alloc");
            ck(cudaMalloc(&d_ids, (size_t) nid * sizeof(int32_t)), "3B.5c tie alloc");
            ck(cudaMalloc(&d_ids2, (size_t) nid * sizeof(int32_t)), "3B.5c tie alloc");
            ck(cudaMalloc(&d_p, sizeof(int32_t)), "3B.5c tie alloc");
            ck(cudaMemcpy(d_sc, tc.v.data(), (size_t) n * sizeof(float), cudaMemcpyHostToDevice), "3B.5c tie copy");
            const int32_t pos = n - 1;
            ck(cudaMemcpy(d_p, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c tie copy");
            std::vector<int32_t> ih((size_t) nid), idd((size_t) nid);
            check(nc_dsa_topk_gpu(d_sc, n, k, d_ids, e), "3B.5c tie: host top-k launch");
            check(nc_dsa_topk_gpu_dev(d_sc, d_p, k, n, d_ids2, e), "3B.5c tie: dev top-k launch");
            ck(cudaDeviceSynchronize(), "3B.5c tie sync");
            ck(cudaMemcpy(ih.data(), d_ids, ih.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c tie copy");
            ck(cudaMemcpy(idd.data(), d_ids2, idd.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c tie copy");
            char what[220];
            std::snprintf(what, sizeof(what), "3B.5c top-k tie case %d (%s): host-pos ids match the reference", case_idx,
                          tc.name);
            check(ih == rid, what);
            std::snprintf(what, sizeof(what), "3B.5c top-k tie case %d (%s): dev-pos ids match the reference", case_idx,
                          tc.name);
            check(idd == rid, what);
            ++case_idx;
            cudaFree(d_sc); cudaFree(d_ids); cudaFree(d_ids2); cudaFree(d_p);
        }

        // Long forced-tie case at 150K: 1500 values equal the threshold target, rest below; top-2048 spans the tie
        // block (700 strictly above, then 1348 of the equal group in ascending index order).
        std::vector<float> lv((size_t) n150);
        for (int i = 0; i < n150; ++i) lv[(size_t) i] = -1.0f + 0.5f * u01();
        for (int i = 0; i < 700; ++i) lv[(size_t) (i * 7)] = 6.0f;
        for (int i = 0; i < 1500; ++i) lv[(size_t) (i * 11 + 3)] = 4.0f;
        const std::vector<int32_t> rid = ref_topk_ids(lv.data(), n150, kk);
        ck(cudaMemcpy(d_sh, lv.data(), (size_t) n150 * sizeof(float), cudaMemcpyHostToDevice), "3B.5c long tie copy");
        const int32_t pos = n150 - 1;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "3B.5c long tie pos");
        std::vector<int32_t> ih((size_t) kk), idd((size_t) kk), im((size_t) kk);
        check(nc_dsa_topk_gpu(d_sh, n150, kk, d_ids_h, e), "3B.5c long tie: host top-k launch");
        check(nc_dsa_topk_gpu_dev(d_sh, d_pos, kk, n150, d_ids_d, e), "3B.5c long tie: dev top-k launch");
        check(nc_dsa_topk_gpu_batched(d_sh, n150, 1, n150 - 1, kk, d_ids_m, e), "3B.5c long tie: mcta top-k launch");
        ck(cudaDeviceSynchronize(), "3B.5c long tie sync");
        ck(cudaMemcpy(ih.data(), d_ids_h, ih.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c long tie copy");
        ck(cudaMemcpy(idd.data(), d_ids_d, idd.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c long tie copy");
        ck(cudaMemcpy(im.data(), d_ids_m, im.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "3B.5c long tie copy");
        check(ih == rid, "3B.5c 150K forced-tie top-2048 host-pos ids match the reference (ties at threshold)");
        check(idd == rid, "3B.5c 150K forced-tie top-2048 dev-pos ids match the reference (ties at threshold)");
        check(im == rid, "3B.5c 150K forced-tie top-2048 mcta ids match the reference (ties at threshold)");
    }

    cudaFree(d_kc); cudaFree(d_qb); cudaFree(d_wp); cudaFree(d_ks); cudaFree(d_sh); cudaFree(d_sd);
    cudaFree(d_pos); cudaFree(d_ids_h); cudaFree(d_ids_d); cudaFree(d_ids_m);
}

// Phase 3B.5c: decode-promotion layer gate policy (early/mid MoE layers only; never the last 4).
void test_vram_promote_gate_policy() {
    using namespace slender::nemochonk;
    bool ok28 = true;
    for (int o = 0; o < 28; ++o)
        if (nc_vram_promote_layer_allowed(o, 28) != (o < 24)) ok28 = false;
    check(ok28, "3B.5c promotion gate: 28-block model allows ord 0..23 only (no promotion in the last 4 MoE layers)");
    check(nc_vram_promote_layer_allowed(23, 28) && !nc_vram_promote_layer_allowed(24, 28) &&
              !nc_vram_promote_layer_allowed(27, 28),
          "3B.5c promotion gate: boundary is n_moe_blocks-4");
    check(!nc_vram_promote_layer_allowed(-1, 28) && !nc_vram_promote_layer_allowed(0, 0) &&
              !nc_vram_promote_layer_allowed(0, 3) && !nc_vram_promote_layer_allowed(0, 4),
          "3B.5c promotion gate: invalid ordinal or <= 4 MoE blocks -> never promote");
    bool ok8 = true;
    for (int o = 0; o < 8; ++o)
        if (nc_vram_promote_layer_allowed(o, 8) != (o < 4)) ok8 = false;
    check(ok8, "3B.5c promotion gate: generic 8-block model allows ord 0..3 only");
    check(nc_vram_promote_layer_allowed(0, 5) && !nc_vram_promote_layer_allowed(1, 5) &&
              !nc_vram_promote_layer_allowed(4, 5),
          "3B.5c promotion gate: 5-block model allows ord 0 only");
}

void test_prefill_seed_plan() {
    using namespace slender::nemochonk;
    // Quota derivation: 28 MoE layers, 512 experts, 10 GiB RAM cache (3211 logical slots).
    int reserve = 0, retain = 0;
    nc_prefill_seed_quota(28, 512, 3211, &reserve, &retain);
    check(reserve == 642 && retain == 91, "seed quota: 3211 RAM slots -> reserve 642, retain 91/layer");
    nc_prefill_seed_quota(28, 512, 642, &reserve, &retain);
    check(reserve == 512 && retain == 4, "seed quota: 642 RAM slots -> reserve 512, retain 4/layer");
    nc_prefill_seed_quota(28, 512, 0, &reserve, &retain);
    check(reserve == 0 && retain == 0, "seed quota: no RAM cache -> no retention");

    // Synthetic 4-layer x 8-expert counts with deliberate ties.
    const int L = 4, E = 8;
    std::vector<uint32_t> counts((size_t) L * (size_t) E, 0);
    auto set = [&](int l, int e, uint32_t v) { counts[(size_t) l * E + (size_t) e] = v; };
    for (int e = 0; e < E; ++e) set(0, e, (uint32_t) (100 - 10 * e));        // 100..30
    set(1, 0, 95); set(1, 1, 85); set(1, 2, 75); set(1, 3, 65);              // 4 used
    set(2, 0, 10); set(2, 1, 10); set(2, 2, 10);                             // 3 used, tied
    for (int e = 0; e < E; ++e) set(3, e, 100);                              // all tied at 100
    // vram_slots=6, ram_slots=40 -> reserve 8, retain 8, floor 1, per-layer cap 8.
    const NcPrefillSeedPlan p = nc_build_prefill_seed_plan(counts.data(), L, E, 6, 40);
    check(p.retain_per_layer == 8 && p.vram_floor_per_layer == 1, "seed plan: quota fields for the synthetic case");
    check(p.total_counts == 1670, "seed plan: total counts sum");
    check(p.vram_blocks.size() == 6 && p.vram_experts.size() == 6, "seed plan: exactly vram_slots keys selected");
    // Floor 1 per layer = {(0,0),(1,0),(2,0),(3,0)}; global fill by count desc / layer asc / expert asc = (3,1),(3,2).
    // The plan lists the floor picks in global count order first ((0,0) count 100, (3,0) count 100, (1,0) count 95,
    // (2,0) count 10), then the fill keys.
    const int expect_b[6] = {0, 3, 1, 2, 3, 3};
    const int expect_e[6] = {0, 0, 0, 0, 1, 2};
    bool vram_ok = true;
    for (int i = 0; i < 6; ++i)
        vram_ok = vram_ok && p.vram_blocks[(size_t) i] == expect_b[i] && p.vram_experts[(size_t) i] == expect_e[i];
    check(vram_ok, "seed plan: per-layer floor + deterministic global frequency fill order");
    check(p.vram_predicted_hits == 505, "seed plan: predicted VRAM hits over the seed set");
    check(p.ram_blocks.size() == 23 && p.ram_experts.size() == 23,
          "seed plan: RAM retention = min(retain, used) per layer (8+4+3+8)");
    // Every VRAM seed must be part of the RAM-retained set (pure H2D seed, no SSD read).
    bool subset = true;
    for (size_t i = 0; i < p.vram_blocks.size() && subset; ++i) {
        bool found = false;
        for (size_t j = 0; j < p.ram_blocks.size() && !found; ++j)
            found = p.ram_blocks[j] == p.vram_blocks[i] && p.ram_experts[j] == p.vram_experts[i];
        subset = found;
    }
    check(subset, "seed plan: VRAM seed set is a subset of the RAM retention set");
    // No duplicate keys anywhere.
    auto uniq = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
        std::vector<std::pair<int32_t, int32_t>> v;
        for (size_t i = 0; i < a.size(); ++i) v.emplace_back(a[i], b[i]);
        std::sort(v.begin(), v.end());
        return std::adjacent_find(v.begin(), v.end()) == v.end();
    };
    check(uniq(p.vram_blocks, p.vram_experts) && uniq(p.ram_blocks, p.ram_experts), "seed plan: no duplicate keys");
    // The global fill never picks a key outside the per-layer retention cap.
    bool capped = p.vram_blocks.size() == 6;
    for (size_t i = 0; i < p.vram_blocks.size() && capped; ++i) {
        int idx = -1;
        for (size_t j = 0; j < p.ram_blocks.size(); ++j)
            if (p.ram_blocks[j] == p.vram_blocks[i] && p.ram_experts[j] == p.vram_experts[i]) idx = (int) j;
        capped = idx >= 0;
    }
    check(capped, "seed plan: every VRAM key is capped by the per-layer retention quota");
    // Empty counts -> empty plan; a single hot layer still gets only its floor + fill.
    std::vector<uint32_t> zero((size_t) L * E, 0);
    const NcPrefillSeedPlan pz = nc_build_prefill_seed_plan(zero.data(), L, E, 6, 40);
    check(pz.vram_blocks.empty() && pz.ram_blocks.empty() && pz.total_counts == 0,
          "seed plan: zero counts produce an empty plan");
    // Real geometry: every layer gets at least the floor, total = vram_slots, all keys used.
    {
        const int RL = 28, RE = 512;
        std::vector<uint32_t> rc((size_t) RL * RE, 0);
        uint64_t rng = 0xFEEDFACE1234ULL;
        for (int l = 0; l < RL; ++l) {
            for (int e = 0; e < RE; ++e) {
                rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                if ((rng >> 33) % 5 == 0) continue;   // ~80% of experts used
                rc[(size_t) l * RE + e] = (uint32_t) (1 + ((rng >> 20) % 200));
            }
        }
        const NcPrefillSeedPlan rp = nc_build_prefill_seed_plan(rc.data(), RL, RE, 1237, 3211);
        check(rp.vram_blocks.size() == 1237, "seed plan (28x512): fills exactly 1237 VRAM slots");
        check(rp.retain_per_layer == 91 && rp.ram_blocks.size() == 28u * 91u,
              "seed plan (28x512): RAM retention is 91 per layer across all 28 layers");
        int min_per_layer = 1237;
        std::vector<int> per_layer((size_t) RL, 0);
        for (size_t i = 0; i < rp.vram_blocks.size(); ++i) ++per_layer[(size_t) rp.vram_blocks[i]];
        for (int l = 0; l < RL; ++l) min_per_layer = std::min(min_per_layer, per_layer[(size_t) l]);
        check(min_per_layer >= rp.vram_floor_per_layer && rp.vram_floor_per_layer == 22,
              "seed plan (28x512): every layer gets at least its 22-slot floor (no late-layer starvation)");
        bool all_used = true;
        for (size_t i = 0; i < rp.vram_blocks.size(); ++i)
            all_used = all_used && rc[(size_t) rp.vram_blocks[i] * RE + (size_t) rp.vram_experts[i]] > 0;
        check(all_used, "seed plan (28x512): only experts with prompt traffic are seeded");
        bool rsub = true;
        for (size_t i = 0; i < rp.vram_blocks.size() && rsub; ++i) {
            // rank of this expert within its layer under count desc / id asc must be < retain
            const int l = rp.vram_blocks[i];
            const int e = rp.vram_experts[i];
            const uint32_t c = rc[(size_t) l * RE + (size_t) e];
            int rank = 0;
            for (int x = 0; x < RE; ++x) {
                const uint32_t cx = rc[(size_t) l * RE + (size_t) x];
                if (x == e) continue;
                if (cx > c || (cx == c && x < e)) ++rank;
            }
            rsub = rank < rp.retain_per_layer;
        }
        check(rsub, "seed plan (28x512): each VRAM key is within its layer's top-91 RAM retention set");
    }
}

// ---- Phase 3B.5c Task 3: pinned-RAM FP8 KV policy / layout / auto-slot helpers (CPU only) ----------------------
void test_ram_kv_policy_and_layout() {
    using namespace slender::nemochonk;
    // Policy: env unset/empty -> auto ON iff effective ctx > 36,864; =1 forces ON; =0 forces OFF; invalid -> auto.
    {
        const NcRamKvPolicy p8192 = nc_ram_kv_policy(nullptr, 8192);
        check(!p8192.enabled && !p8192.auto_on && !p8192.forced && !p8192.explicit_off && !p8192.invalid_env,
              "RAMKV policy: unset @8192 -> auto OFF");
        check(!nc_ram_kv_policy("", 36864).enabled && !nc_ram_kv_policy(nullptr, 36864).enabled,
              "RAMKV policy: unset/empty @36864 -> auto OFF (32K run uses --ctx 36864)");
        const NcRamKvPolicy p36865 = nc_ram_kv_policy(nullptr, 36865);
        check(p36865.enabled && p36865.auto_on && !p36865.forced, "RAMKV policy: unset @36865 -> auto ON");
        check(nc_ram_kv_policy(nullptr, 153600).enabled && nc_ram_kv_policy(nullptr, 155648).enabled,
              "RAMKV policy: unset @153600/@155648 -> auto ON");
        const NcRamKvPolicy f1 = nc_ram_kv_policy("1", 8192);
        check(f1.enabled && f1.forced && !f1.auto_on, "RAMKV policy: =1 forces ON at short ctx");
        check(nc_ram_kv_policy("1", 36864).enabled, "RAMKV policy: =1 forces ON at 36864");
        const NcRamKvPolicy f0long = nc_ram_kv_policy("0", 155648);
        check(!f0long.enabled && f0long.explicit_off && f0long.auto_on, "RAMKV policy: =0 forces OFF at long ctx");
        const NcRamKvPolicy f0short = nc_ram_kv_policy("0", 8192);
        check(!f0short.enabled && f0short.explicit_off, "RAMKV policy: =0 forces OFF at short ctx");
        const NcRamKvPolicy invLong = nc_ram_kv_policy("yes", 155648);
        check(invLong.invalid_env && !invLong.forced && !invLong.explicit_off && invLong.enabled,
              "RAMKV policy: invalid value at long ctx warns and falls back to auto ON");
        const NcRamKvPolicy invShort = nc_ram_kv_policy("2", 8192);
        check(invShort.invalid_env && !invShort.enabled, "RAMKV policy: invalid value at short ctx -> auto OFF");
        const NcRamKvPolicy gated = nc_ram_kv_policy("1", 155648, /*geometry_ok=*/false);
        check(!gated.enabled && gated.forced, "RAMKV policy: geometry/dump gate forces OFF even when =1");
    }
    // Geometry: exact bytes at 155,648 and 153,600 (8 sparse layers, 256-d KV, 2 FP32 scales/row).
    {
        const NcRamKvGeometry g = nc_ram_kv_geometry(155648, 8, 256, 128, 128, 2048);
        check(g.nblocks == 2 && g.kv_per_tok_per_layer == 528 && g.kv_per_tok == 4224,
              "RAMKV geometry: 528 B/row/layer and 4,224 B/tok for 8 sparse layers");
        check(g.idx_per_tok == 1056 && g.idx_total_bytes == 155648LL * 1056,
              "RAMKV geometry: indexer K 1,056 B/tok (156.75 MiB @155,648), stays VRAM");
        check(g.layer_bytes == 155648LL * 528 && g.pinned_kv_bytes == 155648LL * 4224 &&
                  g.pinned_kv_bytes == 657457152LL && g.mirror_bytes == g.pinned_kv_bytes,
              "RAMKV geometry: pinned/mirror 627.00 MiB @155,648 (657,457,152 B)");
        check(g.st_off_k == 0 && g.st_off_v == 524288 && g.st_off_ksc == 1048576 && g.st_off_vsc == 1064960 &&
                  g.stage_bytes == 1081344,
              "RAMKV geometry: 4-region staging 1,081,344 B at 0/524288/1048576/1064960");
        check((g.st_off_k % 256) == 0 && (g.st_off_v % 256) == 0 && (g.st_off_ksc % 256) == 0 &&
                  (g.st_off_vsc % 256) == 0 && (g.stage_bytes % 256) == 0 && (g.off_k % 256) == 0 &&
                  (g.off_v % 256) == 0 && (g.off_ksc % 256) == 0 && (g.off_vsc % 256) == 0 &&
                  (g.layer_bytes % 256) == 0,
              "RAMKV geometry: every region offset 256-B aligned");
        check(g.sel_bytes == 8192 && g.pinned_total_bytes == g.pinned_kv_bytes + g.stage_bytes + 8192 &&
                  g.pinned_total_bytes == 658546688LL,
              "RAMKV geometry: 8 KiB selected; extra pinned = KV + staging + selected (658,546,688 B)");
        const NcRamKvGeometry g153 = nc_ram_kv_geometry(153600, 8, 256, 128, 128, 2048);
        check(g153.pinned_kv_bytes == 153600LL * 4224 && g153.pinned_kv_bytes == 648806400LL &&
                  g153.pinned_kv_bytes == 618LL * 1024 * 1024 + 768 * 1024,
              "RAMKV geometry: 618.75 MiB @153,600 (648,806,400 B)");
        check(g153.idx_total_bytes == 153600LL * 1056, "RAMKV geometry: indexer K 154.69 MiB @153,600");
        // Generic geometry: aligned padding for a non-multiple-of-32 cap; staging rows = dsa_topk.
        const NcRamKvGeometry gs = nc_ram_kv_geometry(2300, 2, 128, 64, 128, 64);
        check(gs.off_v == 2300 * 128 && gs.off_ksc == 2 * 2300 * 128 && gs.st_off_v == 64 * 128 &&
                  gs.st_off_ksc == 2 * 64 * 128 && gs.stage_bytes == 2 * 64 * 128 + 2 * 64 * 2 * 4 &&
                  (gs.layer_bytes % 256) == 0 && gs.layer_bytes >= 2300 * (2 * 128 + 2 * 2 * 4),
              "RAMKV geometry: generic layout offsets + 256-B layer padding");
    }
    // Budget adjustment: +scratch/iota always; short ctx additionally subtracts the removed native main KV.
    {
        const NcRamKvGeometry g = nc_ram_kv_geometry(155648, 8, 256, 128, 128, 2048);
        const NcRamKvGeometry g4 = nc_ram_kv_geometry(8192, 8, 256, 128, 128, 2048);
        const NcRamKvGeometry g32 = nc_ram_kv_geometry(36864, 8, 256, 128, 128, 2048);
        const int64_t extra = 1081344 + 8192;  // 4-region scratch + static iota
        check(nc_ram_kv_slot_budget_adjust_bytes(g, false, 155648) == 0,
              "RAMKV slots: no budget adjustment when RAM-KV is off");
        check(nc_ram_kv_slot_budget_adjust_bytes(g, true, 155648) == extra &&
                  nc_ram_kv_slot_budget_adjust_bytes(g, true, 36865) == extra,
              "RAMKV slots: long ctx adds back scratch+iota only (1,089,536 B); no mirror add-back (in-slot mirror)");
        const int64_t short_adj = extra - (int64_t) g4.pinned_kv_bytes;
        check(nc_ram_kv_slot_budget_adjust_bytes(g4, true, 8192) == short_adj &&
                  nc_ram_kv_slot_budget_adjust_bytes(g4, true, 36864) == short_adj,
              "RAMKV slots: short ctx subtracts native main KV (4,224 B/tok) and adds scratch+iota -> RAM_KV=0 slots");
        check(nc_ram_kv_mirror_reserved_slots(g, 3342336) == 197 && nc_ram_kv_mirror_reserved_slots(g4, 3342336) == 11 &&
                  nc_ram_kv_mirror_reserved_slots(g32, 3342336) == 47,
              "RAMKV slots: mirror reserved tail slots = ceil(mirror/record) (197 @155,648; 47 @32K; 11 @4K)");
        check(nc_ram_kv_mirror_reserved_slots(g, 3342336) * 3342336LL >= g.mirror_bytes &&
                  nc_ram_kv_mirror_reserved_slots(g4, 3342336) * 3342336LL >= g4.mirror_bytes,
              "RAMKV slots: reserved slot bytes cover the mirror");
        // Auto-slot arithmetic with the mirror inside the slot block (record = 3,342,336 B, reserve = 0.75 GiB).
        const uint64_t rec = 3342336ull;
        const uint64_t reserve = 768ull * 1024 * 1024;
        // 1,056-slot native baseline @155,648: free_before = reserve + 1056*rec + native KV.  With RAM-KV the native
        // main KV is absent and scratch+iota are present: free = reserve + 1056*rec + 627 MiB - extra.  Budget =
        // free - reserve + extra -> 1056*rec + 627 MiB -> 1,252 full slots; reserve 197 for the mirror -> 1,055
        // usable expert slots during prefill; the released reservation restores 1,252 slots for decode.
        const uint64_t free_ramkv_long = reserve + 1056ull * rec + (uint64_t) g.pinned_kv_bytes - (uint64_t) extra;
        const uint64_t budget_long = free_ramkv_long - reserve + (uint64_t) nc_ram_kv_slot_budget_adjust_bytes(g, true, 155648);
        check(budget_long / rec == 1252, "RAMKV slots: long ctx budget -> 1,252 full slots");
        check((int) (budget_long / rec) - nc_ram_kv_mirror_reserved_slots(g, (int64_t) rec) == 1055,
              "RAMKV slots: 1,252 full - 197 reserved = 1,055 usable expert slots during prefill");
        const uint64_t free_ramkv_4k = reserve + 1292ull * rec + (uint64_t) g4.pinned_kv_bytes - (uint64_t) extra;
        const uint64_t budget_4k = free_ramkv_4k - reserve + (uint64_t) nc_ram_kv_slot_budget_adjust_bytes(g4, true, 8192);
        check(budget_4k / rec == 1292, "RAMKV slots: 4K forced RAM_KV budget equals RAM_KV=0 -> 1,292 slots");
        const uint64_t free_ramkv_32k = reserve + 1237ull * rec + (uint64_t) g32.pinned_kv_bytes - (uint64_t) extra;
        const uint64_t budget_32k = free_ramkv_32k - reserve + (uint64_t) nc_ram_kv_slot_budget_adjust_bytes(g32, true, 36864);
        check(budget_32k / rec == 1237, "RAMKV slots: 32K forced RAM_KV budget equals RAM_KV=0 -> 1,237 slots");
    }
    // Auto-slot formula: floor((free - reserve + addback) / record), clamped; same as the old rule when addback=0.
    {
        const uint64_t rec = 3342336ull;                                       // col4 95B record
        const uint64_t reserve = 768ull * 1024 * 1024;                         // 0.75 GiB
        const uint64_t free_b = reserve + 1056ull * rec;                       // baseline 1056-slot free VRAM @155,648
        check(nc_ram_kv_auto_slots(free_b, reserve, 0, rec, 14336) == 1056,
              "RAMKV slots: baseline @155,648 (no addback) -> 1056 slots");
        const uint64_t addback = 657457152ull;  // 627.00 MiB mirror
        check(nc_ram_kv_auto_slots(free_b, reserve, addback, rec, 14336) == 1056 + 196,
              "RAMKV slots: long-context mirror add-back -> +196 slots (1252 vs 1056; ~1,246 target)");
        check(nc_ram_kv_auto_slots(free_b, reserve, 0, rec, 14336) ==
                  nc_ram_kv_auto_slots(free_b, reserve, 0, rec, 14336),
              "RAMKV slots: deterministic");
        check(nc_ram_kv_auto_slots(0, reserve, 0, rec, 14336) == 32 &&
                  nc_ram_kv_auto_slots(100ull * 1024 * 1024, reserve, 0, rec, 14336) == 32,
              "RAMKV slots: empty/zero budget falls back to 32");
        check(nc_ram_kv_auto_slots(reserve + 20000ull * rec, reserve, 0, rec, 14336) == 14336,
              "RAMKV slots: clamped to max_slots");
        check(nc_ram_kv_auto_slots(free_b, reserve, addback, rec, 1000) == 1000,
              "RAMKV slots: add-back still clamped to max_slots");
        check(nc_ram_kv_auto_slots(free_b, reserve, 0, 0, 14336) == 32,
              "RAMKV slots: zero record size -> 32 fallback");
    }
}

// ---- Phase 3B.5c Task 3: 4-region gather helper + E-core gather pool (CPU) ---------------------------------------
void test_ram_kv_gather_and_pool() {
    using namespace slender::nemochonk;
    const int cap = 2304, hd = 256, nb = 2, sel = 2048;
    const NcRamKvGeometry geo = nc_ram_kv_geometry(cap, 1, hd, 128, 128, sel);
    check(geo.pinned_kv_bytes == (int64_t) cap * 528 && geo.stage_bytes == 1081344,
          "RAMKV gather: synthetic layer bytes + 4-region staging size");
    std::mt19937 rng(0x3B5C3u);
    std::vector<uint8_t> k((size_t) cap * hd), v((size_t) cap * hd);
    std::vector<float> ksc((size_t) cap * nb), vsc((size_t) cap * nb);
    for (uint8_t& b : k) b = (uint8_t) (rng() & 0xFFu);
    for (uint8_t& b : v) b = (uint8_t) (rng() & 0xFFu);
    for (float& f : ksc) f = (float) (rng() & 0xFFu) / 16.0f;
    for (float& f : vsc) f = (float) (rng() & 0xFFu) / 16.0f;
    auto stage_direct = [&](const std::vector<int32_t>& ids, int n, std::vector<uint8_t>& out) {
        out.assign((size_t) geo.stage_bytes, 0xAA);
        for (int i = 0; i < n; ++i) {
            const int32_t s = ids[(size_t) i];
            std::memcpy(out.data() + (size_t) geo.st_off_k + (size_t) i * hd, k.data() + (size_t) s * hd, hd);
            std::memcpy(out.data() + (size_t) geo.st_off_v + (size_t) i * hd, v.data() + (size_t) s * hd, hd);
            std::memcpy(out.data() + (size_t) geo.st_off_ksc + (size_t) i * nb * 4,
                        reinterpret_cast<const uint8_t*>(ksc.data()) + (size_t) s * nb * 4, nb * 4);
            std::memcpy(out.data() + (size_t) geo.st_off_vsc + (size_t) i * nb * 4,
                        reinterpret_cast<const uint8_t*>(vsc.data()) + (size_t) s * nb * 4, nb * 4);
        }
    };
    for (int n : {51, 301, 2048}) {
        std::vector<int32_t> ids((size_t) n);
        for (int i = 0; i < n; ++i) ids[(size_t) i] = i;
        std::vector<uint8_t> st((size_t) geo.stage_bytes, 0xAA), ref;
        nc_ram_kv_gather_rows(k.data(), v.data(), ksc.data(), vsc.data(), ids.data(), n, geo, st.data());
        stage_direct(ids, n, ref);
        char what[128];
        std::snprintf(what, sizeof(what), "RAMKV gather: identity ids n=%d match direct 4-region row copies", n);
        check(std::memcmp(st.data(), ref.data(), st.size()) == 0, what);
        std::snprintf(what, sizeof(what), "RAMKV gather: K/V/Ksc/Vsc land in the 4 fixed regions (n=%d)", n);
        check(std::memcmp(st.data() + geo.st_off_k, ref.data() + geo.st_off_k, (size_t) n * hd) == 0 &&
                  std::memcmp(st.data() + geo.st_off_v, ref.data() + geo.st_off_v, (size_t) n * hd) == 0 &&
                  std::memcmp(st.data() + geo.st_off_ksc, ref.data() + geo.st_off_ksc, (size_t) n * nb * 4) == 0 &&
                  std::memcmp(st.data() + geo.st_off_vsc, ref.data() + geo.st_off_vsc, (size_t) n * nb * 4) == 0,
              what);
    }
    // top-k style ascending random ids (2048 distinct rows out of 2304).
    std::vector<int32_t> ids_topk((size_t) cap);
    for (int i = 0; i < cap; ++i) ids_topk[(size_t) i] = i;
    std::shuffle(ids_topk.begin(), ids_topk.end(), rng);
    ids_topk.resize((size_t) sel);
    std::sort(ids_topk.begin(), ids_topk.end());
    {
        std::vector<uint8_t> st((size_t) geo.stage_bytes, 0xAA), ref;
        nc_ram_kv_gather_rows(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), sel, geo, st.data());
        stage_direct(ids_topk, sel, ref);
        check(std::memcmp(st.data(), ref.data(), st.size()) == 0,
              "RAMKV gather: ascending top-k ids match direct 4-region row copies");
    }
    // Contiguous worker ranges [i0,i1) compose to the direct copy (E-core pool slicing semantics).
    {
        std::vector<uint8_t> st((size_t) geo.stage_bytes, 0xAA), ref;
        nc_ram_kv_gather_rows_range(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), 0, 400, geo,
                                    st.data());
        nc_ram_kv_gather_rows_range(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), 400, 1300, geo,
                                    st.data());
        nc_ram_kv_gather_rows_range(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), 1300, sel, geo,
                                    st.data());
        stage_direct(ids_topk, sel, ref);
        check(std::memcmp(st.data(), ref.data(), st.size()) == 0,
              "RAMKV gather: contiguous worker ranges compose to the direct copy");
    }
    // E-core detection + gather pool.
    {
        const std::vector<int> ec = nc_cpu_detect_e_cores();
        NcRamKvGatherPool pool;
        check(pool.num_threads() >= 1 && pool.num_threads() <= 8, "RAMKV gather pool: 1..8 worker threads");
        if (!ec.empty()) {
            check(pool.pinned() && (int) pool.cpus().size() == pool.num_threads(),
                  "RAMKV gather pool: pinned to E-cores when detected");
            bool subset = true;
            for (int c : pool.cpus()) subset = subset && std::find(ec.begin(), ec.end(), c) != ec.end();
            check(subset, "RAMKV gather pool: worker CPUs are E-cores (never P-cores)");
            check(std::find(ec.begin(), ec.end(), 0) == ec.end() && std::find(ec.begin(), ec.end(), 1) == ec.end(),
                  "RAMKV E-cores: i7-14700KF P-cores 0/1 are not E-cores");
        } else {
            check(!pool.pinned(), "RAMKV gather pool: no E-cores -> unpinned fallback");
        }
        std::vector<uint8_t> st((size_t) geo.stage_bytes, 0xAA), ref;
        pool.gather(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), sel, geo, st.data());
        stage_direct(ids_topk, sel, ref);
        check(std::memcmp(st.data(), ref.data(), st.size()) == 0,
              "RAMKV gather pool: E-core gather matches direct 4-region row copies (2048 rows)");
        // A second gather with a different row count reuses the parked workers and reproduces direct copies.
        std::vector<int32_t> ids301(301);
        for (int i = 0; i < 301; ++i) ids301[(size_t) i] = i;
        std::vector<uint8_t> st2((size_t) geo.stage_bytes, 0xAA), ref2;
        pool.gather(k.data(), v.data(), ksc.data(), vsc.data(), ids301.data(), 301, geo, st2.data());
        stage_direct(ids301, 301, ref2);
        check(std::memcmp(st2.data(), ref2.data(), st2.size()) == 0,
              "RAMKV gather pool: second gather (301 rows) matches direct copies after worker reuse");
        // Microbench (informational): hot back-to-back and cold (after 20 ms idle -> workers parked) gather latency.
        {
            const int reps = 50;
            std::vector<uint8_t> stb((size_t) geo.stage_bytes, 0);
            auto now = [] { return std::chrono::steady_clock::now(); };
            auto ms_since = [&](std::chrono::steady_clock::time_point t) {
                return std::chrono::duration<double, std::milli>(now() - t).count();
            };
            double hot = 0.0;
            for (int r = 0; r < reps; ++r) {
                const auto t0 = now();
                pool.gather(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), sel, geo, stb.data());
                hot += ms_since(t0);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            const auto tc = now();
            pool.gather(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), sel, geo, stb.data());
            const double cold = ms_since(tc);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            const auto tw = now();
            pool.gather(k.data(), v.data(), ksc.data(), vsc.data(), ids_topk.data(), sel, geo, stb.data());
            const double warm5 = ms_since(tw);
            std::fprintf(stderr,
                         "[RAMKV gather] 2048 rows (1,081,344 B): hot=%.3f ms/call (mean of %d), after 5 ms idle=%.3f ms, "
                         "cold after 20 ms idle=%.3f ms\n",
                         hot / reps, reps, warm5, cold);
        }
    }
}

// ---- Phase 3B.5c Task 3: KV/indexer stores to mapped pinned host memory + mapped selected publish (GPU) ----------
void test_ram_kv_stores_and_publish() {
    using namespace slender::nemochonk;
    const int head_dim = 256, kv_block = 128, nblocks = 2, cap = 64, idx_dim = 128, idx_heads = 4;
    auto ck = [&](cudaError_t e, const char* what) { check(e == cudaSuccess, what); };
    auto same = [](const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; };
    std::mt19937 rng(0x3B5C4u);
    std::uniform_real_distribution<float> uf(-2.0f, 2.0f);
    const size_t kv_b = (size_t) cap * head_dim, sc_b = (size_t) cap * nblocks * sizeof(float);
    const size_t idx_b = (size_t) cap * idx_dim, isc_b = (size_t) cap * sizeof(float);
    uint8_t *vk = nullptr, *vv = nullptr, *vike = nullptr, *vi = nullptr;
    float *vks = nullptr, *vvs = nullptr, *vis = nullptr;
    uint8_t *hk_host = nullptr, *hv_host = nullptr, *hike_host = nullptr, *hi_host = nullptr;
    float *hks_host = nullptr, *hvs_host = nullptr, *his_host = nullptr;
    uint8_t *dk = nullptr, *dv = nullptr, *dike = nullptr, *di = nullptr;
    float *dks = nullptr, *dvs = nullptr, *dis = nullptr;
    auto mapped = [&](size_t bytes, void** host, void** dev, const char* what) {
        ck(cudaHostAlloc(host, bytes, cudaHostAllocMapped), what);
        ck(cudaHostGetDevicePointer(dev, *host, 0), what);
        std::memset(*host, 0, bytes);
    };
    ck(cudaMalloc(&vk, kv_b), "RAMKV store: vram alloc");
    ck(cudaMalloc(&vv, kv_b), "RAMKV store: vram alloc");
    ck(cudaMalloc(&vks, sc_b), "RAMKV store: vram alloc");
    ck(cudaMalloc(&vvs, sc_b), "RAMKV store: vram alloc");
    ck(cudaMalloc(&vike, idx_b), "RAMKV store: vram alloc");
    ck(cudaMalloc(&vis, isc_b), "RAMKV store: vram alloc");
    mapped(kv_b, reinterpret_cast<void**>(&hk_host), reinterpret_cast<void**>(&dk), "RAMKV store: mapped KV alloc");
    mapped(kv_b, reinterpret_cast<void**>(&hv_host), reinterpret_cast<void**>(&dv), "RAMKV store: mapped KV alloc");
    mapped(sc_b, reinterpret_cast<void**>(&hks_host), reinterpret_cast<void**>(&dks), "RAMKV store: mapped scale alloc");
    mapped(sc_b, reinterpret_cast<void**>(&hvs_host), reinterpret_cast<void**>(&dvs), "RAMKV store: mapped scale alloc");
    mapped(idx_b, reinterpret_cast<void**>(&hike_host), reinterpret_cast<void**>(&dike), "RAMKV store: mapped idx alloc");
    mapped(isc_b, reinterpret_cast<void**>(&his_host), reinterpret_cast<void**>(&dis), "RAMKV store: mapped idx scale alloc");
    float *kvec = nullptr, *vvec = nullptr, *kraw = nullptr;
    uint16_t *ln_w = nullptr, *ln_b = nullptr;
    int32_t *d_pos = nullptr, *iota = nullptr, *ids = nullptr, *hsel = nullptr, *dsel = nullptr;
    float *scores = nullptr;
    ck(cudaMalloc(&kvec, (size_t) head_dim * sizeof(float)), "RAMKV store: alloc");
    ck(cudaMalloc(&vvec, (size_t) head_dim * sizeof(float)), "RAMKV store: alloc");
    ck(cudaMalloc(&kraw, (size_t) idx_dim * sizeof(float)), "RAMKV store: alloc");
    ck(cudaMalloc(&ln_w, (size_t) idx_dim * sizeof(uint16_t)), "RAMKV store: alloc");
    ck(cudaMalloc(&ln_b, (size_t) idx_dim * sizeof(uint16_t)), "RAMKV store: alloc");
    ck(cudaMalloc(&d_pos, sizeof(int32_t)), "RAMKV store: alloc");
    ck(cudaMalloc(&iota, (size_t) 512 * sizeof(int32_t)), "RAMKV store: alloc");
    ck(cudaMalloc(&ids, (size_t) 64 * sizeof(int32_t)), "RAMKV store: alloc");
    ck(cudaMalloc(&scores, (size_t) 300 * sizeof(float)), "RAMKV store: alloc");
    mapped((size_t) 64 * sizeof(int32_t), reinterpret_cast<void**>(&hsel), reinterpret_cast<void**>(&dsel),
           "RAMKV store: mapped selected alloc");
    std::vector<uint16_t> lnw_h((size_t) idx_dim), lnb_h((size_t) idx_dim);
    for (int d = 0; d < idx_dim; ++d) {
        lnw_h[(size_t) d] = bf16_bits(0.5f + 0.25f * uf(rng));
        lnb_h[(size_t) d] = bf16_bits(0.1f * uf(rng));
    }
    ck(cudaMemcpy(ln_w, lnw_h.data(), lnw_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "RAMKV store: h2d");
    ck(cudaMemcpy(ln_b, lnb_h.data(), lnb_h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "RAMKV store: h2d");
    std::vector<float> kv((size_t) head_dim), vv2((size_t) head_dim), kraw_h((size_t) idx_dim);
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "RAMKV store: event");
    const int positions[] = {0, 5, 31, 63};
    for (int pos : positions) {
        for (int d = 0; d < head_dim; ++d) { kv[(size_t) d] = uf(rng); vv2[(size_t) d] = uf(rng); }
        for (int d = 0; d < idx_dim; ++d) kraw_h[(size_t) d] = uf(rng);
        ck(cudaMemcpy(kvec, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV store: h2d");
        ck(cudaMemcpy(vvec, vv2.data(), vv2.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV store: h2d");
        ck(cudaMemcpy(kraw, kraw_h.data(), kraw_h.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV store: h2d");
        std::string le;
        // Host-position stores: VRAM reference and mapped pinned RAM-KV twin with the same inputs.
        check(nc_kv_quant_store(kvec, vvec, head_dim, kv_block, pos, vk, vks, vv, vvs, le),
              "RAMKV store: VRAM host-pos KV store");
        check(nc_kv_quant_store_ram(kvec, vvec, head_dim, kv_block, pos, dk, dks, dv, dvs, le),
              "RAMKV store: mapped host-pos KV store (fenced)");
        check(nc_indexer_k_store(kraw, ln_w, ln_b, idx_dim, 1e-6f, pos, vike, vis, le),
              "RAMKV store: VRAM host-pos indexer K store");
        check(nc_indexer_k_store(kraw, ln_w, ln_b, idx_dim, 1e-6f, pos, dike, dis, le),
              "RAMKV store: mapped host-pos indexer K store");
        ck(cudaEventRecord(ev), "RAMKV store: event record");
        ck(cudaEventSynchronize(ev), "RAMKV store: event sync");
        // Host visibility (no extra cudaDeviceSynchronize): read the mapped pinned bytes directly after the event.
        std::vector<uint8_t> hk((size_t) head_dim), hv((size_t) head_dim), hik((size_t) idx_dim);
        std::vector<float> hks((size_t) nblocks), hvs((size_t) nblocks);
        float his = 0.0f;
        std::memcpy(hk.data(), hk_host + (size_t) pos * head_dim, hk.size());
        std::memcpy(hv.data(), hv_host + (size_t) pos * head_dim, hv.size());
        std::memcpy(hik.data(), hike_host + (size_t) pos * idx_dim, hik.size());
        std::memcpy(hks.data(), hks_host + (size_t) pos * nblocks, hks.size() * sizeof(float));
        std::memcpy(hvs.data(), hvs_host + (size_t) pos * nblocks, hvs.size() * sizeof(float));
        std::memcpy(&his, his_host + (size_t) pos, sizeof(float));
        // VRAM readback of the same rows.
        std::vector<uint8_t> rk((size_t) head_dim), rv((size_t) head_dim), rik((size_t) idx_dim);
        std::vector<float> rks((size_t) nblocks), rvs((size_t) nblocks);
        float ris = 0.0f;
        ck(cudaMemcpy(rk.data(), vk + (size_t) pos * head_dim, rk.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(rv.data(), vv + (size_t) pos * head_dim, rv.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(rks.data(), vks + (size_t) pos * nblocks, rks.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "RAMKV store: d2h");
        ck(cudaMemcpy(rvs.data(), vvs + (size_t) pos * nblocks, rvs.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "RAMKV store: d2h");
        ck(cudaMemcpy(rik.data(), vike + (size_t) pos * idx_dim, rik.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(&ris, vis + (size_t) pos, sizeof(float), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        check(same(hk.data(), rk.data(), hk.size()) && same(hv.data(), rv.data(), hv.size()) &&
                  same(hks.data(), rks.data(), hks.size() * sizeof(float)) &&
                  same(hvs.data(), rvs.data(), hvs.size() * sizeof(float)),
              "RAMKV store: mapped pinned KV/scales host-visible and bitwise identical to VRAM (host-pos)");
        check(same(hik.data(), rik.data(), hik.size()) && same(&his, &ris, sizeof(float)),
              "RAMKV store: mapped pinned indexer K/scale host-visible and bitwise identical to VRAM (host-pos)");
        // Device-position stores (raw inputs unchanged): VRAM and mapped pins, then compare host/mapped vs VRAM.
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "RAMKV store: pos h2d");
        check(nc_kv_quant_store_dev(kvec, vvec, head_dim, kv_block, d_pos, vk, vks, vv, vvs, le),
              "RAMKV store: VRAM dev-pos KV store");
        check(nc_kv_quant_store_dev_ram(kvec, vvec, head_dim, kv_block, d_pos, dk, dks, dv, dvs, le),
              "RAMKV store: mapped dev-pos KV store (fenced)");
        check(nc_indexer_k_store_dev(kraw, ln_w, ln_b, idx_dim, 1e-6f, d_pos, vike, vis, le),
              "RAMKV store: VRAM dev-pos indexer K store");
        check(nc_indexer_k_store_dev(kraw, ln_w, ln_b, idx_dim, 1e-6f, d_pos, dike, dis, le),
              "RAMKV store: mapped dev-pos indexer K store");
        ck(cudaEventRecord(ev), "RAMKV store: event record");
        ck(cudaEventSynchronize(ev), "RAMKV store: event sync");
        std::memcpy(hk.data(), hk_host + (size_t) pos * head_dim, hk.size());
        std::memcpy(hv.data(), hv_host + (size_t) pos * head_dim, hv.size());
        std::memcpy(hik.data(), hike_host + (size_t) pos * idx_dim, hik.size());
        std::memcpy(hks.data(), hks_host + (size_t) pos * nblocks, hks.size() * sizeof(float));
        std::memcpy(hvs.data(), hvs_host + (size_t) pos * nblocks, hvs.size() * sizeof(float));
        std::memcpy(&his, his_host + (size_t) pos, sizeof(float));
        ck(cudaMemcpy(rk.data(), vk + (size_t) pos * head_dim, rk.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(rv.data(), vv + (size_t) pos * head_dim, rv.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(rks.data(), vks + (size_t) pos * nblocks, rks.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "RAMKV store: d2h");
        ck(cudaMemcpy(rvs.data(), vvs + (size_t) pos * nblocks, rvs.size() * sizeof(float), cudaMemcpyDeviceToHost),
           "RAMKV store: d2h");
        ck(cudaMemcpy(rik.data(), vike + (size_t) pos * idx_dim, rik.size(), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        ck(cudaMemcpy(&ris, vis + (size_t) pos, sizeof(float), cudaMemcpyDeviceToHost), "RAMKV store: d2h");
        check(same(hk.data(), rk.data(), hk.size()) && same(hv.data(), rv.data(), hv.size()) &&
                  same(hks.data(), rks.data(), hks.size() * sizeof(float)) &&
                  same(hvs.data(), rvs.data(), hvs.size() * sizeof(float)),
              "RAMKV store: mapped pinned KV/scales host-visible and bitwise identical to VRAM (dev-pos)");
        check(same(hik.data(), rik.data(), hik.size()) && same(&his, &ris, sizeof(float)),
              "RAMKV store: mapped pinned indexer K/scale host-visible and bitwise identical to VRAM (dev-pos)");
    }
    // ---- Mapped selected publish: top-k ids (host-pos and dev-pos) -> mapped non-WC pinned, visible on the host and
    //      equal to the device selected array.
    {
        std::vector<float> sc(300);
        for (float& f : sc) f = uf(rng);
        ck(cudaMemcpy(scores, sc.data(), sc.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV publish: scores h2d");
        std::string le;
        const int k = 64;
        check(nc_dsa_topk_gpu(scores, 300, k, ids, le), "RAMKV publish: host-pos top-k");
        check(nc_ram_kv_publish_selected(ids, k, dsel, le), "RAMKV publish: mapped publish (host-pos top-k)");
        ck(cudaEventRecord(ev), "RAMKV publish: event record");
        ck(cudaEventSynchronize(ev), "RAMKV publish: event sync");
        std::vector<int32_t> dev_ids((size_t) k), host_ids((size_t) k);
        ck(cudaMemcpy(dev_ids.data(), ids, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost), "RAMKV publish: d2h");
        std::memcpy(host_ids.data(), hsel, (size_t) k * sizeof(int32_t));
        check(same(host_ids.data(), dev_ids.data(), (size_t) k * sizeof(int32_t)),
              "RAMKV publish: mapped selected host-visible and equal to device selected (host-pos top-k)");
        // Device-position top-k over the same scores.
        const int pos = 299;
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), "RAMKV publish: pos h2d");
        check(nc_dsa_topk_gpu_dev(scores, d_pos, k, 512, ids, le), "RAMKV publish: dev-pos top-k");
        check(nc_ram_kv_publish_selected(ids, k, dsel, le), "RAMKV publish: mapped publish (dev-pos top-k)");
        ck(cudaEventRecord(ev), "RAMKV publish: event record");
        ck(cudaEventSynchronize(ev), "RAMKV publish: event sync");
        ck(cudaMemcpy(dev_ids.data(), ids, (size_t) k * sizeof(int32_t), cudaMemcpyDeviceToHost), "RAMKV publish: d2h");
        std::memcpy(host_ids.data(), hsel, (size_t) k * sizeof(int32_t));
        check(same(host_ids.data(), dev_ids.data(), (size_t) k * sizeof(int32_t)),
              "RAMKV publish: mapped selected host-visible and equal to device selected (dev-pos top-k)");
    }
    cudaEventDestroy(ev);
    cudaFree(vk); cudaFree(vv); cudaFree(vks); cudaFree(vvs); cudaFree(vike); cudaFree(vis);
    cudaFree(kvec); cudaFree(vvec); cudaFree(kraw); cudaFree(ln_w); cudaFree(ln_b); cudaFree(d_pos);
    cudaFree(iota); cudaFree(ids); cudaFree(scores);
    cudaFreeHost(hk_host); cudaFreeHost(hv_host); cudaFreeHost(hks_host); cudaFreeHost(hvs_host);
    cudaFreeHost(hike_host); cudaFreeHost(his_host); cudaFreeHost(hsel);
}

// ---- Phase 3B.5c Task 3: compact-scratch sparse attention bitwise vs full cache (host-pos and dev-pos) ----------
// Uses the iota selected + 4-region scratch mapping: gather the selected rows from pinned RAM KV into staging, one
// bulk H2D into the VRAM scratch, then call the existing full-cache kernels with selected = iota (s = i -> row i).
void test_sparse_compact_scratch_parity() {
    using namespace slender::nemochonk;
    const int n_heads = 16, head_dim = 256, kv_block = 128, dsa_topk = 2048, max_pos = 2304;
    const float scale = 1.0f / std::sqrt((float) head_dim);
    auto ck = [&](cudaError_t e, const char* what) { check(e == cudaSuccess, what); };
    auto same = [](const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; };
    std::mt19937 rng(0x3B5C5u);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    const NcRamKvGeometry geo = nc_ram_kv_geometry(max_pos, 1, head_dim, kv_block, 128, dsa_topk);
    check(geo.stage_bytes == 1081344 && geo.st_off_v == 524288 && geo.st_off_ksc == 1048576 &&
              geo.st_off_vsc == 1064960,
          "RAMKV compact attn: 4-region geometry");
    uint8_t *k_cache = nullptr, *v_cache = nullptr, *scratch = nullptr;
    float *k_scales = nullptr, *v_scales = nullptr, *q = nullptr;
    float *out_full = nullptr, *out_comp = nullptr, *out_full_d = nullptr, *out_comp_d = nullptr, *split = nullptr;
    float *d_kvec = nullptr, *d_vvec = nullptr;
    int32_t *iota = nullptr, *ids_dev = nullptr, *d_pos = nullptr;
    ck(cudaMalloc(&k_cache, (size_t) max_pos * head_dim), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&v_cache, (size_t) max_pos * head_dim), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&k_scales, (size_t) max_pos * 2 * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&v_scales, (size_t) max_pos * 2 * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&scratch, (size_t) geo.stage_bytes), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&q, (size_t) n_heads * head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&out_full, (size_t) n_heads * head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&out_comp, (size_t) n_heads * head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&out_full_d, (size_t) n_heads * head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&out_comp_d, (size_t) n_heads * head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&split, (size_t) 16 * 128 * 260 * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&d_kvec, (size_t) head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&d_vvec, (size_t) head_dim * sizeof(float)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&iota, (size_t) dsa_topk * sizeof(int32_t)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&ids_dev, (size_t) dsa_topk * sizeof(int32_t)), "RAMKV compact attn: alloc");
    ck(cudaMalloc(&d_pos, sizeof(int32_t)), "RAMKV compact attn: alloc");
    std::string e;
    // Fill the full VRAM cache (the "mirror") with random rows.
    std::vector<float> kv((size_t) head_dim), vv((size_t) head_dim);
    for (int pos = 0; pos < max_pos; ++pos) {
        for (int d = 0; d < head_dim; ++d) { kv[(size_t) d] = uf(rng); vv[(size_t) d] = uf(rng); }
        ck(cudaMemcpy(d_kvec, kv.data(), kv.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV compact attn: h2d");
        ck(cudaMemcpy(d_vvec, vv.data(), vv.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV compact attn: h2d");
        check(nc_kv_quant_store(d_kvec, d_vvec, head_dim, kv_block, pos, k_cache, k_scales, v_cache, v_scales, e),
              "RAMKV compact attn: fill full KV cache");
    }
    ck(cudaDeviceSynchronize(), "RAMKV compact attn: sync");
    // Host copies of the full cache = pinned RAM KV contents (gather source).
    std::vector<uint8_t> k_host((size_t) max_pos * head_dim), v_host((size_t) max_pos * head_dim);
    std::vector<float> ks_host((size_t) max_pos * 2), vs_host((size_t) max_pos * 2);
    ck(cudaMemcpy(k_host.data(), k_cache, k_host.size(), cudaMemcpyDeviceToHost), "RAMKV compact attn: d2h");
    ck(cudaMemcpy(v_host.data(), v_cache, v_host.size(), cudaMemcpyDeviceToHost), "RAMKV compact attn: d2h");
    ck(cudaMemcpy(ks_host.data(), k_scales, ks_host.size() * sizeof(float), cudaMemcpyDeviceToHost),
       "RAMKV compact attn: d2h");
    ck(cudaMemcpy(vs_host.data(), v_scales, vs_host.size() * sizeof(float), cudaMemcpyDeviceToHost),
       "RAMKV compact attn: d2h");
    // Random q.
    std::vector<float> qh((size_t) n_heads * head_dim);
    for (float& f : qh) f = uf(rng);
    ck(cudaMemcpy(q, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice), "RAMKV compact attn: q h2d");
    // Static VRAM iota for the compact path; ascending top-k style ids for the non-bypass full-cache reference.
    check(nc_iota_i32(iota, dsa_topk, e), "RAMKV compact attn: static iota");
    std::vector<int32_t> pool(2300);
    for (int i = 0; i < 2300; ++i) pool[(size_t) i] = i;
    std::shuffle(pool.begin(), pool.end(), rng);
    pool.resize((size_t) dsa_topk);
    std::sort(pool.begin(), pool.end());
    std::vector<uint8_t> stage((size_t) geo.stage_bytes, 0);
    auto run_case = [&](int pos, bool non_bypass, const char* what) {
        std::string le;
        const int sel_count = non_bypass ? dsa_topk : (pos + 1);
        std::vector<int32_t> ids_host((size_t) sel_count);
        for (int i = 0; i < sel_count; ++i) ids_host[(size_t) i] = non_bypass ? pool[(size_t) i] : (int32_t) i;
        ck(cudaMemcpy(ids_dev, ids_host.data(), (size_t) sel_count * sizeof(int32_t), cudaMemcpyHostToDevice), what);
        // pinned RAM KV -> 4-region staging (pure helper) -> one bulk H2D into the VRAM scratch.
        nc_ram_kv_gather_rows(k_host.data(), v_host.data(), ks_host.data(), vs_host.data(), ids_host.data(), sel_count,
                              geo, stage.data());
        ck(cudaMemcpy(scratch, stage.data(), (size_t) geo.stage_bytes, cudaMemcpyHostToDevice), what);
        ck(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice), what);
        const int split_k = nc_m1_sp_split_k(sel_count);
        const uint8_t* sc = scratch;
        const uint8_t* skc = sc + geo.st_off_k;
        const uint8_t* svc = sc + geo.st_off_v;
        const float* sksc = reinterpret_cast<const float*>(sc + geo.st_off_ksc);
        const float* svsc = reinterpret_cast<const float*>(sc + geo.st_off_vsc);
        // Host-position full cache (selected = ids) vs compact scratch (selected = iota).
        check(nc_sparse_attn(q, k_cache, k_scales, v_cache, v_scales, ids_dev, sel_count, n_heads, head_dim, kv_block,
                             scale, out_full, le, nullptr, split, split_k),
              what);
        check(nc_sparse_attn(q, skc, sksc, svc, svsc, iota, sel_count, n_heads, head_dim, kv_block, scale, out_comp, le,
                             nullptr, split, split_k),
              what);
        // Device-position full cache vs compact scratch.
        check(nc_sparse_attn_dev(q, k_cache, k_scales, v_cache, v_scales, ids_dev, d_pos, dsa_topk, n_heads, head_dim,
                                 kv_block, scale, out_full_d, le, nullptr, split, split_k, sel_count),
              what);
        check(nc_sparse_attn_dev(q, skc, sksc, svc, svsc, iota, d_pos, dsa_topk, n_heads, head_dim, kv_block, scale,
                                 out_comp_d, le, nullptr, split, split_k, sel_count),
              what);
        ck(cudaDeviceSynchronize(), what);
        std::vector<float> oh((size_t) n_heads * head_dim), oc((size_t) n_heads * head_dim),
            odh((size_t) n_heads * head_dim), odc((size_t) n_heads * head_dim);
        ck(cudaMemcpy(oh.data(), out_full, oh.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        ck(cudaMemcpy(oc.data(), out_comp, oc.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        ck(cudaMemcpy(odh.data(), out_full_d, odh.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        ck(cudaMemcpy(odc.data(), out_comp_d, odc.size() * sizeof(float), cudaMemcpyDeviceToHost), what);
        char msg[256];
        std::snprintf(msg, sizeof(msg), "RAMKV compact attn: %s host-pos compact scratch == full cache bitwise", what);
        check(same(oh.data(), oc.data(), oh.size() * sizeof(float)), msg);
        std::snprintf(msg, sizeof(msg), "RAMKV compact attn: %s dev-pos compact scratch == full cache bitwise", what);
        check(same(odh.data(), odc.data(), odh.size() * sizeof(float)), msg);
        std::snprintf(msg, sizeof(msg), "RAMKV compact attn: %s full cache host-pos == dev-pos bitwise", what);
        check(same(oh.data(), odh.data(), oh.size() * sizeof(float)), msg);
    };
    run_case(50, false, "bypass non-split POS=50");
    run_case(300, false, "bypass split POS=300");
    run_case(2299, true, "non-bypass split POS=2299");
    cudaFree(k_cache); cudaFree(v_cache); cudaFree(k_scales); cudaFree(v_scales); cudaFree(scratch);
    cudaFree(q); cudaFree(out_full); cudaFree(out_comp); cudaFree(out_full_d); cudaFree(out_comp_d);
    cudaFree(split); cudaFree(d_kvec); cudaFree(d_vvec); cudaFree(iota); cudaFree(ids_dev); cudaFree(d_pos);
}

}  // namespace

int main(int argc, char** argv) {
    (void) argc;
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // unbuffered: a hang shows the last check reached in a raw log
    const std::filesystem::path work = find_work_dir(argv[0]);
    check(!work.empty(), "found nemochonk-work (params.json + index.json) from the test executable");
    NemochonkConfig cfg;
    std::string err;
    check(slender::nemochonk::load_nemochonk_params((work / "params.json").string(), cfg, err), "load params for mapping");
    test_config(work);
    test_weight_map(cfg);
    test_mxfp4();
    test_mxfp8();
    test_e4m3_fast();
    test_pal12_cache(work);
    test_prefill_seed_plan();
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
    test_sm80_fp16_blockdot();
    test_fused_router();
    test_cpu_expert();
    test_cpu_pool_wave_park_topology();
    test_lookahead();
    test_lookahead_gpu_and_gate();
    test_vram_promotion(work);
    test_vram_promote_gate_policy();
    test_sparse_dev_parity();
    test_sparse_indexer_vec_long();
    std::fprintf(stdout, "[t3] ram_kv policy/layout\n");
    test_ram_kv_policy_and_layout();
    std::fprintf(stdout, "[t3] ram_kv gather/pool\n");
    test_ram_kv_gather_and_pool();
    std::fprintf(stdout, "[t3] ram_kv stores/publish\n");
    test_ram_kv_stores_and_publish();
    std::fprintf(stdout, "[t3] sparse compact scratch parity\n");
    test_sparse_compact_scratch_parity();
    std::fprintf(stdout, "[t3] done\n");
    std::printf("nemochonk unit: %d checks passed\n", checks);
    return 0;
}

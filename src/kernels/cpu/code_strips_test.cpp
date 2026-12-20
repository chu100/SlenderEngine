// src/kernels/cpu/code_strips_test.cpp - Phase 1 CPU gate for CodeStrips.
#include "slender/artifact/dequant.hpp"
#include "slender/kernels/code_strips.hpp"
#include "slender/kernels/int_groups.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace slender::kernels;

namespace {

int g_fails = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void check_exact_f32(const std::vector<float>& got, const std::vector<float>& ref, const char* name) {
    if (got.size() != ref.size()) {
        std::fprintf(stderr, "FAIL [%s]: size mismatch %zu vs %zu\n", name, got.size(), ref.size());
        ++g_fails;
        return;
    }
    float max_d = 0.0f;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        if (d > max_d) max_d = d;
        if (d != 0.0f) ++bad;
    }
    std::printf("[%s] max|d| = %.9g (mismatches=%zu / %zu)\n", name, max_d, bad, got.size());
    if (max_d != 0.0f || bad != 0) ++g_fails;
}

uint16_t f32_to_f16_simple(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

void test_mxfp4_parity() {
    std::mt19937 rng(42);
    const int64_t rows = 23;   // Non-multiple-of-16 tail
    const int64_t cols = 128;
    std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
    std::vector<uint8_t> scales(static_cast<size_t>(rows * cols / 32));
    for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& s : scales) s = static_cast<uint8_t>(rng() % 20 + 118);
    // Explicitly exercise E8M0 b == 0 -> 2^-127 corner case!
    scales[0] = 0;
    scales[scales.size() - 1] = 0;

    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::vector<float> ref(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < cols / 32; ++b) {
            const float sc = cs_e8m0_to_f32(scales[static_cast<size_t>(r * (cols / 32) + b)]);
            const uint8_t* p = codes.data() + static_cast<size_t>(r * (cols / 2) + b * 16);
            for (int j = 0; j < 16; ++j) {
                ref[static_cast<size_t>(r * cols + b * 32 + 2 * j)] = kE2M1[p[j] & 0x0F] * sc;
                ref[static_cast<size_t>(r * cols + b * 32 + 2 * j + 1)] = kE2M1[(p[j] >> 4) & 0x0F] * sc;
            }
        }
    }

    for (CodeOrder order : {CodeOrder::RowMajor, CodeOrder::Col4Interleaved}) {
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        std::string err;
        check_true(cs_from_mxfp4(codes.data(), scales.data(), rows, cols, order, d, l, buf, err), err.c_str());
        std::vector<float> got(static_cast<size_t>(rows * cols));
        check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
        check_exact_f32(got, ref, order == CodeOrder::RowMajor ? "MXFP4 RowMajor" : "MXFP4 Col4");
    }
    // Check E8M0 0x00 exact bit pattern 0x00400000u.
    const float e0 = cs_e8m0_to_f32(0);
    uint32_t e0_bits = 0;
    std::memcpy(&e0_bits, &e0, 4);
    check_true(e0_bits == 0x00400000u, "E8M0 0x00 bit pattern == 0x00400000u");
}

void test_int4_asym_g256() {
    std::mt19937 rng(123);
    const int64_t rows = 19;
    const int64_t cols = 512;
    const int64_t groups = cols / 256;
    std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
    std::vector<uint16_t> scales(static_cast<size_t>(rows * groups));
    std::vector<uint16_t> offsets(static_cast<size_t>(rows * groups));
    for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (int64_t i = 0; i < rows * groups; ++i) {
        scales[static_cast<size_t>(i)] = f32_to_f16_simple(0.01f + 0.003f * static_cast<float>(rng() % 50));
        offsets[static_cast<size_t>(i)] = f32_to_f16_simple(-8.0f + 0.25f * static_cast<float>(rng() % 64));
    }

    std::vector<float> ref(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t byte = codes[static_cast<size_t>(r * (cols / 2) + (c >> 1))];
            const int q = (c & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            const int64_t g = c / 256;
            const float s = cs_f16_to_f32(scales[static_cast<size_t>(r * groups + g)]);
            const float o = cs_f16_to_f32(offsets[static_cast<size_t>(r * groups + g)]);
            ref[static_cast<size_t>(r * cols + c)] = s * (static_cast<float>(q) + o);
        }
    }

    IntGroups d;
    StripLayout l;
    std::vector<uint8_t> buf;
    std::string err;
    check_true(cs_from_int4_asym_g256(codes.data(), scales.data(), offsets.data(), rows, cols,
                                       CodeOrder::Col4Interleaved, d, l, buf, err), err.c_str());
    check_true(d.offset.kind == OffsetKind::PreScaleF16, "INT4 asym g256 uses OffsetKind::PreScaleF16");
    std::vector<float> got(static_cast<size_t>(rows * cols));
    check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
    check_exact_f32(got, ref, "INT4_asym_g256 PreScaleF16");
}

void test_nvfp4_parity() {
    std::mt19937 rng(777);
    const int64_t rows = 19;   // Non-multiple-of-16 tail rows!
    const int64_t cols = 128;
    const float per_mat = 0.375f;
    std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
    std::vector<uint8_t> scales(static_cast<size_t>(rows * cols / 16));
    for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& s : scales) s = static_cast<uint8_t>(rng() % 100 + 1);
    scales[0] = 0x00;
    scales[1] = 0x7F;
    scales[2] = 0x80;
    scales[3] = 0xFF;

    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    std::vector<float> ref(static_cast<size_t>(rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const uint8_t byte = codes[static_cast<size_t>(r * (cols / 2) + (c >> 1))];
            const uint8_t q = (c & 1) ? ((byte >> 4) & 0x0F) : (byte & 0x0F);
            const float sc = cs_ue4m3_raw_to_f32(scales[static_cast<size_t>(r * (cols / 16) + c / 16)]);
            ref[static_cast<size_t>(r * cols + c)] = (per_mat * sc * 0.5f) * (2.0f * kE2M1[q]);
        }
    }

    IntGroups d;
    StripLayout l;
    std::vector<uint8_t> buf;
    std::string err;
    check_true(cs_from_nvfp4_modelopt(codes.data(), scales.data(), per_mat, rows, cols,
                                      CodeOrder::Col4Interleaved, d, l, buf, err), err.c_str());
    std::vector<float> got(static_cast<size_t>(rows * cols));
    check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
    check_exact_f32(got, ref, "NVFP4 ModelOpt tail-19");

    // Verify no 0.5f double-scaling vs direct exact formula.
    for (int i = 0; i < 16; ++i) {
        check_true(kFp4E2M1x2Table[i] * 0.5f == kE2M1[i], "E2M1x2 * 0.5f == E2M1");
    }
}

void test_odd_width_two_plane_roundtrip() {
    std::mt19937 rng(99);
    const int64_t rows = 17;
    const int64_t cols = 64;
    for (uint32_t bits : {3u, 5u, 6u}) {
        IntGroups d;
        d.bits = bits;
        d.is_signed = false;
        d.group = 32;
        d.scale_type = GroupScale::F16;
        d.offset = {OffsetKind::None, 0, 0};
        d.order = CodeOrder::Col4Interleaved;
        StripLayout l;
        std::string err;
        check_true(compute_strip_layout(d, rows, cols, l, err), err.c_str());
        const uint64_t expected_chunk = (bits == 3) ? 192u : (bits == 5) ? 320u : 384u;
        check_true(low_plane_bytes_per_chunk(bits) + high_plane_bytes_per_chunk(bits) == expected_chunk,
                   "odd-width 2-plane chunk size");

        std::vector<uint8_t> codes(static_cast<size_t>(rows * cols));
        const uint32_t mask = (1u << bits) - 1u;
        for (auto& v : codes) v = static_cast<uint8_t>(rng() & mask);
        std::vector<uint8_t> buf(static_cast<size_t>(l.total_bytes), 0);
        check_true(cs_pack_codes_raw(d, l, codes.data(), buf.data(), err), err.c_str());

        bool ok = true;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                if (cs_read_code(d, l, buf.data(), r, c) != codes[static_cast<size_t>(r * cols + c)]) {
                    ok = false;
                }
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "Odd-width %u-bit 2-plane", bits);
        std::printf("[%s] %s\n", label, ok ? "PASS" : "FAIL");
        check_true(ok, label);
    }
}

void test_q2_0_vs_tq2_0_and_q4_0() {
    std::mt19937 rng(2026);
    const int64_t rows = 18;
    const int64_t cols = 256;
    const uint16_t scale_h = f32_to_f16_simple(0.25f);

    // PrismML Q2_0 (ID 42, 64 elems / 18 B)
    {
        const int64_t nb = cols / 64;
        std::vector<uint8_t> raw(static_cast<size_t>(rows * nb * 18), 0);
        std::vector<float> ref(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* blk = raw.data() + static_cast<size_t>((r * nb + b) * 18);
                blk[0] = static_cast<uint8_t>(scale_h & 0xFF);
                blk[1] = static_cast<uint8_t>(scale_h >> 8);
                for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(rng() & 0xFF);
                slender::dequantize_q2_0(blk, ref.data() + static_cast<size_t>(r * cols + b * 64));
            }
        }
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        std::string err;
        check_true(cs_from_ggml(42, raw.data(), rows, cols, CodeOrder::Col4Interleaved, d, l, buf, err), err.c_str());
        check_true(d.group == 64, "Q2_0 (ID 42) has group == 64");
        std::vector<float> got(static_cast<size_t>(rows * cols));
        check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
        check_exact_f32(got, ref, "Q2_0 (ID 42, g64)");
    }

    // Standard TQ2_0 (ID 35, 256 elems / 66 B)
    {
        const int64_t nb = cols / 256;
        std::vector<uint8_t> raw(static_cast<size_t>(rows * nb * 66), 0);
        std::vector<float> ref(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* blk = raw.data() + static_cast<size_t>((r * nb + b) * 66);
                for (int j = 0; j < 64; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xFF);
                blk[64] = static_cast<uint8_t>(scale_h & 0xFF);
                blk[65] = static_cast<uint8_t>(scale_h >> 8);
                const float sc = cs_f16_to_f32(scale_h);
                for (int j = 0; j < 256; ++j) {
                    const int q = (blk[j / 4] >> ((j % 4) * 2)) & 0x03;
                    ref[static_cast<size_t>(r * cols + b * 256 + j)] = static_cast<float>(q - 1) * sc;
                }
            }
        }
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        std::string err;
        check_true(cs_from_ggml(35, raw.data(), rows, cols, CodeOrder::Col4Interleaved, d, l, buf, err), err.c_str());
        check_true(d.group == 256, "TQ2_0 (ID 35) has group == 256");
        std::vector<float> got(static_cast<size_t>(rows * cols));
        check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
        check_exact_f32(got, ref, "TQ2_0 (ID 35, g256)");
    }

    // GGUF Q4_0 (ID 2, split nibbles j / j+16)
    {
        const int64_t nb = cols / 32;
        std::vector<uint8_t> raw(static_cast<size_t>(rows * nb * 18), 0);
        std::vector<float> ref(static_cast<size_t>(rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                uint8_t* blk = raw.data() + static_cast<size_t>((r * nb + b) * 18);
                blk[0] = static_cast<uint8_t>(scale_h & 0xFF);
                blk[1] = static_cast<uint8_t>(scale_h >> 8);
                for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(rng() & 0xFF);
                slender::dequantize_q4_0(blk, ref.data() + static_cast<size_t>(r * cols + b * 32));
            }
        }
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        std::string err;
        check_true(cs_from_ggml(2, raw.data(), rows, cols, CodeOrder::Col4Interleaved, d, l, buf, err), err.c_str());
        std::vector<float> got(static_cast<size_t>(rows * cols));
        check_true(cs_dequant_ref(d, l, buf.data(), got.data(), err), err.c_str());
        check_exact_f32(got, ref, "Q4_0 (ID 2, split nibbles)");
    }
}

void test_bundled_record_layout() {
    const BundledRecordLayout b = make_nemochonk_bundled_record_layout();
    check_true(b.w1_codes_off == 0, "w1_codes_off == 0");
    check_true(b.w1_codes_bytes == 1572864ull, "w1_codes_bytes == 1,572,864");
    check_true(b.w1_scales_off == 1572864ull, "w1_scales_off == 1,572,864");
    check_true(b.w1_scales_bytes == 98304ull, "w1_scales_bytes == 98,304");
    check_true(b.w2_codes_off == 1671168ull, "w2_codes_off == 1,671,168");
    check_true(b.w2_codes_bytes == 1572864ull, "w2_codes_bytes == 1,572,864");
    check_true(b.w2_scales_off == 3244032ull, "w2_scales_off == 3,244,032");
    check_true(b.w2_scales_bytes == 98304ull, "w2_scales_bytes == 98,304");
    check_true(b.total_bytes == 3342336ull, "total_bytes == 3,342,336");
    check_true((b.total_bytes % 4096ull) == 0, "total_bytes 4K-aligned");
    std::printf("[BundledRecordLayout] total=%llu B (4K-aligned=%s)\n",
                static_cast<unsigned long long>(b.total_bytes),
                (b.total_bytes % 4096ull == 0) ? "yes" : "no");
}

}  // namespace

int main() {
    test_mxfp4_parity();
    test_int4_asym_g256();
    test_nvfp4_parity();
    test_odd_width_two_plane_roundtrip();
    test_q2_0_vs_tq2_0_and_q4_0();
    test_bundled_record_layout();
    if (g_fails != 0) {
        std::fprintf(stderr, "code_strips_test FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("code_strips_test PASSED\n");
    return 0;
}

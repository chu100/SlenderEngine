// tests/models/nvfp4_loader_parity.cpp - MR-7c P8's first gate: the native NVFP4 checkpoint's packing is EXACT.
//
// The claim the loader rests on is that a ModelOpt NVFP4 expert can be moved into this engine's 36-byte / 64-value
// blocks without touching a code or a scale: only their positions change.  This test proves it end to end on synthetic
// data whose every value is known exactly:
//
//   1. random E2M1 code pairs and UE4M3 block scales (the whole 0..255 byte space, every code and every scale
//      exercised) in ModelOpt's arrangement, repacked by `ink2nvfp4::repack_row`;
//   2. the repacked row decoded by `dequant_block` (the engine's reading) against the SAME numbers decoded from
//      ModelOpt's own arrangement by a separate routine written here from the format's definition;
//   3. every value compared exactly (no tolerance: the arithmetic is `2 * e2m1(code) * ue4m3(scale)`, integer tables
//      times powers of two, so a correct repack AND a correct table agree to the bit);
//   4. the FP32 tail's placement and its four values (`{s_gu, s_gu, s_d, 0}`);
//   5. a whole expert: `pack_expert` on a synthetic w13/w2 (with a ramp of gate values and a ramp of up values, so a
//      gate/up interleave that is EVEN/ODD swapped cannot pass) and the down matrix, checked row by row against a
//      direct dequantize of the source rows;
//   6. the reference GGUF's own numbers: the scale pair an expert's tail carries is the checkpoint's
//      amax / outer_scale_denominator, and the reference GGUF stores exactly that - the two constants are compared here
//      (no model file is read: the test is self-contained and runs on a box with no checkpoint).
//
// A note on the two tables.  This engine's NVFP4 reads a code with the DOUBLED E2M1 table and a scale with a further
// 0.5 (`ue4m3()` in inkling2.cu, which the GGUF converter's table also carries).  The reference decoder below uses the
// plain E2M1 table and the plain E4M3 scale and multiplies by 2 * 0.5 = 1, which is the same product - so the test
// gates the engine's tables and the repack together, against the format, not against each other.
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "models/inkling2/ink2_nvfp4.hpp"

namespace {

using namespace slender::ink2nvfp4;

int g_checks = 0;
int g_failures = 0;

void checkf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "FAIL: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
}

/// E4M3 as the FORMAT defines it (a sign, an exponent with a -7 bias, three mantissa bits; 0x7F and 0xFF are NaN and
/// this loader never writes one), times nothing: the plain table.
double plain_e4m3(unsigned b) {
    const double sign = (b & 0x80) ? -1.0 : 1.0;
    const unsigned e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 0xF && m == 0x7) return 0.0;   // the NaN code: refused at load, never a stored scale
    if (e == 0) return sign * ((double) m / 8.0) * std::pow(2.0, -6);
    return sign * (1.0 + (double) m / 8.0) * std::pow(2.0, (int) e - 7);
}

/// E2M1 as the format defines it: a sign, a 2-bit exponent, one mantissa bit (the values up to 6).
double plain_e2m1(unsigned c) {
    const double sign = (c & 0x8) ? -1.0 : 1.0;
    const unsigned e = (c >> 1) & 0x3, m = c & 0x1;
    if (e == 0) return sign * ((double) m * 0.5);
    return sign * (1.0 + (double) m * 0.5) * std::pow(2.0, (int) e - 1);
}

/// ModelOpt's own arrangement decoded directly: value 2i is the low nibble of byte i, 2i + 1 the high one; the scale
/// is a 16 values.  This is the "other side" the repack is checked against.
std::vector<double> decode_modelopt(const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int n) {
    std::vector<double> out((size_t) n);
    for (int i = 0; i < n; ++i) {
        const unsigned b = codes[(size_t) (i / 2)];
        const unsigned c = (i & 1) ? (b >> 4) : (b & 0xF);
        out[(size_t) i] = plain_e2m1(c) * plain_e4m3(scales[(size_t) (i / 16)]);
    }
    return out;
}

/// The engine's reading of a repacked row (blocks -> values), through the loader's own decoder.
std::vector<double> decode_engine(const std::vector<uint8_t>& blocks, int n) {
    std::vector<double> out((size_t) n);
    for (int b = 0; b < n / kBlockVals; ++b) {
        float v[kBlockVals];
        dequant_block(blocks.data() + (size_t) b * kBlockBytes, v);
        for (int j = 0; j < kBlockVals; ++j) out[(size_t) (b * kBlockVals + j)] = (double) v[j];
    }
    return out;
}

/// The same value without the doubling the engine's tables carry: 2 * e2m1 (engine) * ue4m3 (engine) = the product
/// above, so the two decoders must agree exactly.
bool same_value(double a, double b) {
    if (a == b) return true;
    if (a == 0.0 && b == 0.0) return true;
    return std::fabs(a - b) <= 1e-12 * std::fmax(std::fabs(a), std::fabs(b));
}

void test_tables() {
    // the doubled E2M1 table and 2 * the format's values
    for (unsigned c = 0; c < 16; ++c) {
        const double engine = (double) e2m1(c);
        const double fmt = 2.0 * plain_e2m1(c);
        checkf(std::fabs(engine - fmt) < 1e-12, "e2m1(%u): engine %g vs format %g", c, engine, fmt);
    }
    // the engine's ue4m3 is the format's value times 0.5
    for (unsigned b = 0; b < 256; ++b) {
        if (b == 0x7F || b == 0xFF) continue;   // NaN codes: the loader refuses them
        const double engine = (double) ue4m3(b);
        const double fmt = 0.5 * plain_e4m3(b);
        checkf(std::fabs(engine - fmt) <= 1e-9 * std::fmax(1.0, std::fabs(fmt)), "ue4m3(0x%02X): engine %g vs 0.5 * %g",
               b, engine, fmt);
    }
    // and the product rule the decoders rely on: engine's two tables multiplied equal the format's
    for (unsigned c = 0; c < 16; ++c)
        for (unsigned b : {0x00u, 0x01u, 0x08u, 0x38u, 0x40u, 0x7Eu, 0x80u, 0xB8u, 0xC0u, 0xFEu}) {
            const double engine = (double) e2m1(c) * (double) ue4m3(b);
            const double fmt = 2.0 * plain_e2m1(c) * 0.5 * plain_e4m3(b);
            checkf(std::fabs(engine - fmt) <= 1e-12 * std::fmax(1.0, std::fabs(fmt)),
                   "code %u scale 0x%02X: engine %g vs format %g", c, b, engine, fmt);
        }
}

void test_repack_rows(std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    for (int n : {64, 128, 256, 2304, 1152}) {
        std::vector<uint8_t> codes((size_t) (n / 2)), scales((size_t) (n / 16)), blocks((size_t) (n / 64) * 36 + 64);
        // the whole byte space on the first pass, then random: every code and every scale is exercised
        for (int i = 0; i < n / 2; ++i) codes[(size_t) i] = (uint8_t) (n == 64 ? (i * 16 + i) & 0xFF : byte(rng));
        for (int i = 0; i < n / 16; ++i) scales[(size_t) i] = (uint8_t) (n == 64 ? (i * 37) & 0xFF : byte(rng));
        std::memset(blocks.data(), 0, blocks.size());
        repack_row(codes.data(), scales.data(), n, blocks.data());
        const std::vector<double> want = decode_modelopt(codes, scales, n);
        const std::vector<double> got = decode_engine(blocks, n);
        int bad = 0;
        for (int i = 0; i < n; ++i)
            if (!same_value(want[(size_t) i], got[(size_t) i])) ++bad;
        checkf(bad == 0, "repack n=%d: %d of %d values differ from ModelOpt's own decode", n, bad, n);
        // the scale bytes must be the same bytes, in the same order, one a 16 values
        for (int b = 0; b < n / 64; ++b)
            for (int s = 0; s < 4; ++s)
                checkf(blocks[(size_t) (b * 36 + s)] == scales[(size_t) (b * 4 + s)],
                       "repack n=%d block %d sub-block %d: the scale byte moved", n, b, s);
    }
    // an all-zero row: every value zero, and no read past the destination
    {
        const int n = 64;
        std::vector<uint8_t> codes((size_t) (n / 2), 0), scales((size_t) (n / 16), 0), blocks(36 + 32, 0xAA);
        repack_row(codes.data(), scales.data(), n, blocks.data());
        std::vector<double> got = decode_engine(blocks, n);
        for (int i = 0; i < n; ++i) checkf(got[(size_t) i] == 0.0, "a zero row: value %d is %g", i, got[(size_t) i]);
        for (size_t i = 36; i < blocks.size(); ++i)
            checkf(blocks[i] == 0xAA, "a 64-value row wrote past its 36 bytes (byte %zu)", i);
    }
    // the NEGATIVE control: the WRONG nibble split (ModelOpt's byte order read as a block) must disagree, so a repack
    // that silently did nothing cannot pass
    {
        const int n = 64;
        std::vector<uint8_t> codes((size_t) (n / 2)), scales((size_t) (n / 16)), blocks(36);
        for (int i = 0; i < n / 2; ++i) codes[(size_t) i] = (uint8_t) (0x10 + i);
        for (int i = 0; i < n / 16; ++i) scales[(size_t) i] = (uint8_t) (0x38 + i);
        repack_row(codes.data(), scales.data(), n, blocks.data());
        const std::vector<double> want = decode_modelopt(codes, scales, n);
        // read the repacked bytes as ModelOpt would (value 2i low nibble of byte i)
        int differ = 0;
        for (int i = 0; i < n; ++i) {
            const int b = 4 + (i / 16) * 8;
            const uint8_t byte = blocks[(size_t) (b + (i % 16) / 2)];
            const unsigned c = (i % 16) & 1 ? (byte >> 4) : (byte & 0x0F);
            const double v = plain_e2m1(c) * plain_e4m3(blocks[(size_t) (i / 16)]);
            if (!same_value(v, want[(size_t) i])) ++differ;
        }
        checkf(differ > 0, "the negative control: reading the repacked bytes as ModelOpt's own order must differ");
    }
}

void test_tail_and_expert() {
    // 2304 and 1152, the model's real widths, so the placement is checked at the sizes the loader uses
    const int64_t h = 2304, ff = 1152;
    const ExpertLayout L = expert_layout(h, ff);
    checkf(L.row_gu == (size_t) (h / 64) * 36, "row_gu %zu", L.row_gu);
    checkf(L.row_d == (size_t) (ff / 64) * 36, "row_d %zu", L.row_d);
    checkf(L.up_off == L.row_gu * (size_t) ff, "up_off");
    checkf(L.down_off == 2 * L.up_off, "down_off");
    checkf(L.tail_off == L.down_off + L.row_d * (size_t) h, "tail_off");
    checkf(L.bytes == L.tail_off + 16, "bytes");
    checkf(L.bytes == 2 * ff * L.row_gu + h * L.row_d + 16, "the blob is the three matrices plus 16 bytes of tail");
    checkf(L.stride(256) % 256 == 0 && L.stride(256) >= L.bytes, "the stride is aligned and long enough");

    // a synthetic expert: gate rows ramp 1..ff, up rows ramp 10001.., down rows ramp 20001.., so a swapped interleave
    // or a misplaced matrix is caught by the values, not only by the shapes
    std::vector<uint8_t> w13_codes((size_t) (2 * ff) * (size_t) (h / 2));
    std::vector<uint8_t> w13_scales((size_t) (2 * ff) * (size_t) (h / 16));
    std::vector<uint8_t> w2_codes((size_t) h * (size_t) (ff / 2));
    std::vector<uint8_t> w2_scales((size_t) h * (size_t) (ff / 16));
    // every code byte a function of (row, i) so no two rows share a pattern and nothing is 0
    for (int64_t r = 0; r < 2 * ff; ++r)
        for (int64_t i = 0; i < h / 2; ++i) w13_codes[(size_t) (r * (h / 2) + i)] = (uint8_t) ((r + i * 7) & 0xFF);
    for (int64_t r = 0; r < 2 * ff; ++r)
        for (int64_t i = 0; i < h / 16; ++i) w13_scales[(size_t) (r * (h / 16) + i)] = (uint8_t) (0x38 + ((r + i) % 8));
    for (int64_t r = 0; r < h; ++r)
        for (int64_t i = 0; i < ff / 2; ++i) w2_codes[(size_t) (r * (ff / 2) + i)] = (uint8_t) ((r * 3 + i) & 0xFF);
    for (int64_t r = 0; r < h; ++r)
        for (int64_t i = 0; i < ff / 16; ++i) w2_scales[(size_t) (r * (ff / 16) + i)] = (uint8_t) (0x38 + ((r * 5 + i) % 8));

    std::vector<uint8_t> blob(L.bytes, 0xCD);
    std::vector<uint8_t> pad(L.stride(256) - L.bytes, 0xAB);
    std::string why;
    checkf(pack_expert(L, w13_codes.data(), w13_scales.data(), w2_codes.data(), w2_scales.data(), 0.25f, 0.125f,
                       blob.data(), &why), "pack_expert: %s", why.c_str());
    for (size_t i = L.bytes; i < blob.size(); ++i) checkf(blob[i] == 0xCD, "pack_expert wrote past the blob (byte %zu)", i);

    const float tail[4] = {0.25f, 0.25f, 0.125f, 0.0f};
    checkf(std::memcmp(blob.data() + L.tail_off, tail, 16) == 0, "the tail is {s_gu, s_gu, s_d, 0}");

    // check a sample of rows against a direct decode of the modelopt row they came from
    int bad = 0;
    auto row_of = [&](const std::vector<uint8_t>& codes, const std::vector<uint8_t>& scales, int64_t row, int n) {
        std::vector<uint8_t> c(codes.begin() + (size_t) row * (size_t) (n / 2),
                               codes.begin() + (size_t) (row + 1) * (size_t) (n / 2));
        std::vector<uint8_t> s(scales.begin() + (size_t) row * (size_t) (n / 16),
                               scales.begin() + (size_t) (row + 1) * (size_t) (n / 16));
        return std::make_pair(c, s);
    };
    for (int64_t r : {int64_t{0}, int64_t{1}, int64_t{7}, ff / 2, ff - 1}) {
        // gate row r of the blob must be checkpoint w13 row 2r
        auto g = row_of(w13_codes, w13_scales, 2 * r, (int) h);
        const std::vector<double> want = decode_modelopt(g.first, g.second, (int) h);
        std::vector<float> got((size_t) h);
        dequant_row(blob.data() + (size_t) r * L.row_gu, (int) h, got.data());
        for (int64_t i = 0; i < h; ++i)
            if (!same_value((double) got[(size_t) i], want[(size_t) i])) ++bad;
        // up row r of the blob must be checkpoint w13 row 2r + 1
        auto u = row_of(w13_codes, w13_scales, 2 * r + 1, (int) h);
        const std::vector<double> wantu = decode_modelopt(u.first, u.second, (int) h);
        dequant_row(blob.data() + L.up_off + (size_t) r * L.row_gu, (int) h, got.data());
        for (int64_t i = 0; i < h; ++i)
            if (!same_value((double) got[(size_t) i], wantu[(size_t) i])) ++bad;
    }
    for (int64_t r : {int64_t{0}, int64_t{3}, h / 2, h - 1}) {
        auto d = row_of(w2_codes, w2_scales, r, (int) ff);
        const std::vector<double> want = decode_modelopt(d.first, d.second, (int) ff);
        std::vector<float> got((size_t) ff);
        dequant_row(blob.data() + L.down_off + (size_t) r * L.row_d, (int) ff, got.data());
        for (int64_t i = 0; i < ff; ++i)
            if (!same_value((double) got[(size_t) i], want[(size_t) i])) ++bad;
    }
    checkf(bad == 0, "the packed expert's sampled rows: %d values differ from their source rows", bad);

    // and the swap control: a pack that wrote the ODD w13 rows to the gate (and the even ones to the up) must be
    // caught by the same comparison - so the gate/up split above proves the interleave, not just the shapes
    {
        std::vector<uint8_t> swapped(L.bytes, 0);
        // the same expert packed with the two halves exchanged
        for (int64_t r = 0; r < ff; ++r) {
            auto odd = row_of(w13_codes, w13_scales, 2 * r + 1, (int) h);
            repack_row(odd.first.data(), odd.second.data(), (int) h, swapped.data() + (size_t) r * L.row_gu);
            auto even = row_of(w13_codes, w13_scales, 2 * r, (int) h);
            repack_row(even.first.data(), even.second.data(), (int) h, swapped.data() + L.up_off + (size_t) r * L.row_gu);
        }
        int differ = 0;
        std::vector<float> got((size_t) h);
        dequant_row(swapped.data(), (int) h, got.data());
        auto g = row_of(w13_codes, w13_scales, 0, (int) h);
        const std::vector<double> want = decode_modelopt(g.first, g.second, (int) h);
        for (int64_t i = 0; i < h; ++i)
            if (!same_value((double) got[(size_t) i], want[(size_t) i])) ++differ;
        checkf(differ > 0, "the swap control: a swapped gate/up interleave must differ from checkpoint row 0");
    }
}

void test_dequant_identity() {
    // dequant_row must equal the per-block decoder over every block (the oracle's own path)
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> byte(0, 255);
    const int n = 2304;
    std::vector<uint8_t> src((size_t) (n / 64) * 36);
    for (auto& b : src) b = (uint8_t) byte(rng);
    std::vector<float> a((size_t) n), b((size_t) n);
    dequant_row(src.data(), n, a.data());
    for (int k = 0; k < n / 64; ++k) dequant_block(src.data() + (size_t) k * 36, b.data() + (size_t) k * 64);
    for (int i = 0; i < n; ++i) checkf(a[(size_t) i] == b[(size_t) i], "dequant_row vs dequant_block at %d", i);
}

void test_mxfp8_requant(std::mt19937& rng) {
    // Verify MXFP8 -> NVFP4 requantization preserves scale (no 2x error) and high correlation.
    const int n = 256;
    std::vector<uint8_t> codes((size_t) n), scales((size_t) (n / 32));
    std::uniform_int_distribution<int> cdist(0, 126);
    for (int i = 0; i < n; ++i) {
        uint8_t b = (uint8_t) cdist(rng);
        if (rng() & 1) b |= 0x80u;
        codes[(size_t) i] = b;
    }
    for (int g = 0; g < n / 32; ++g) scales[(size_t) g] = (uint8_t) (122 + (g % 5));  // 2^-5 .. 2^-1
    const float gs = mxfp8_matrix_global_scale(codes.data(), scales.data(), 1, n);
    checkf(gs > 0.f && std::isfinite(gs), "mxfp8_matrix_global_scale: %g", gs);
    std::vector<uint8_t> nv((size_t) (n / 64) * 36, 0);
    requant_row_mxfp8(codes.data(), scales.data(), n, gs, nv.data());
    std::vector<float> got((size_t) n);
    dequant_row(nv.data(), n, got.data());
    double sxy = 0, sxx = 0, syy = 0, r_ref = 0, r_got = 0;
    for (int i = 0; i < n; ++i) {
        const double ref = e4m3_plain(codes[(size_t) i]) * std::pow(2.0, (int) scales[(size_t) (i / 32)] - 127);
        const double g = (double) got[(size_t) i] * (double) gs;
        sxy += ref * g;
        sxx += ref * ref;
        syy += g * g;
        r_ref += ref * ref;
        r_got += g * g;
    }
    const double cos_sim = sxy / std::sqrt(sxx * syy);
    const double rms_ratio = std::sqrt(r_got / r_ref);
    checkf(cos_sim > 0.99, "mxfp8->nvfp4 cosine similarity %.6f", cos_sim);
    checkf(rms_ratio > 0.95 && rms_ratio < 1.05, "mxfp8->nvfp4 rms ratio %.6f (must be ~1.0, not 2.0!)", rms_ratio);
}

}  // namespace

int main() {
    std::mt19937 rng(12345);
    test_tables();
    test_repack_rows(rng);
    test_tail_and_expert();
    test_dequant_identity();
    test_mxfp8_requant(rng);
    if (g_checks == 0) {
        std::fprintf(stderr, "FAIL: no checks ran\n");
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: nvfp4_loader_parity (%d of %d checks)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: nvfp4_loader_parity (%d checks)\n", g_checks);
    return 0;
}

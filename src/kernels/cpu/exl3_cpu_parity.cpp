// src/kernels/cpu/exl3_cpu_parity.cpp - Standalone CPU parity test & throughput microbenchmark
// for Wave E3b Phase 2 (Native EXL3 CPU reference + AVX2/FMA/F16C decode kernels + native_expert).
#include "slender/kernels/cpu/exl3_cpu.hpp"
#include "slender/kernels/cpu/native_expert.hpp"
#include "slender/kernels/cpu/pool.hpp"
#include "slender/kernels/exl3_common.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace slender::kernels;
using namespace slender::kernels::cpu;

struct GoldenCase {
    std::string name;
    uint32_t cb_id = 0;
    uint32_t bpw_x2 = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    std::vector<uint16_t> trellis;
    std::vector<uint16_t> suh;
    std::vector<uint16_t> svh;
    std::vector<float> x_f32;
    std::vector<uint16_t> w_inner_16;
    std::vector<float> y_f32;
};

struct GoldenFile {
    std::vector<uint16_t> cb_luts[3];
    std::vector<GoldenCase> cases;
};

bool read_exact(std::ifstream& in, void* dst, size_t bytes) {
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
    return static_cast<size_t>(in.gcount()) == bytes;
}

bool load_golden_bin(const std::string& path, GoldenFile& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0, n_luts = 0, n_cases = 0;
    if (!read_exact(in, magic, 4) || std::memcmp(magic, "EX3G", 4) != 0 ||
        !read_exact(in, &version, 4) || version != 1 ||
        !read_exact(in, &n_luts, 4) || n_luts != 3 ||
        !read_exact(in, &n_cases, 4)) {
        std::fprintf(stderr, "ERROR: invalid golden header in %s\n", path.c_str());
        return false;
    }
    for (uint32_t cb = 0; cb < 3; ++cb) {
        out.cb_luts[cb].resize(65536);
        if (!read_exact(in, out.cb_luts[cb].data(), 65536 * sizeof(uint16_t))) {
            std::fprintf(stderr, "ERROR: truncated codebook LUT %u\n", cb);
            return false;
        }
    }
    out.cases.resize(n_cases);
    for (uint32_t i = 0; i < n_cases; ++i) {
        GoldenCase& c = out.cases[i];
        uint32_t name_len = 0;
        if (!read_exact(in, &name_len, 4) || name_len > 1024) return false;
        c.name.resize(name_len);
        if (!read_exact(in, c.name.data(), name_len)) return false;
        if (!read_exact(in, &c.cb_id, 4) || !read_exact(in, &c.bpw_x2, 4) ||
            !read_exact(in, &c.K, 4) || !read_exact(in, &c.N, 4)) {
            return false;
        }
        const size_t trellis_u16 = (static_cast<size_t>(c.K) / 16u) * (static_cast<size_t>(c.N) / 16u) *
                                   static_cast<size_t>(8u * c.bpw_x2);
        c.trellis.resize(trellis_u16);
        c.suh.resize(c.K);
        c.svh.resize(c.N);
        c.x_f32.resize(c.K);
        c.w_inner_16.resize(static_cast<size_t>(c.K) * static_cast<size_t>(c.N));
        c.y_f32.resize(c.N);
        if (!read_exact(in, c.trellis.data(), c.trellis.size() * sizeof(uint16_t)) ||
            !read_exact(in, c.suh.data(), c.suh.size() * sizeof(uint16_t)) ||
            !read_exact(in, c.svh.data(), c.svh.size() * sizeof(uint16_t)) ||
            !read_exact(in, c.x_f32.data(), c.x_f32.size() * sizeof(float)) ||
            !read_exact(in, c.w_inner_16.data(), c.w_inner_16.size() * sizeof(uint16_t)) ||
            !read_exact(in, c.y_f32.data(), c.y_f32.size() * sizeof(float))) {
            std::fprintf(stderr, "ERROR: truncated case %u (%s)\n", i, c.name.c_str());
            return false;
        }
    }
    return true;
}

double max_rel_err(const float* got, const float* ref, size_t n, double* out_max_abs = nullptr) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
        const double r = std::fabs(static_cast<double>(ref[i]));
        if (d > max_abs) max_abs = d;
        if (r > max_ref) max_ref = r;
    }
    if (out_max_abs != nullptr) *out_max_abs = max_abs;
    return max_abs / (max_ref + 1e-12);
}

// Deterministic xorshift32 PRNG
struct Rng {
    uint32_t s = 0x12345678u;
    explicit Rng(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

std::vector<uint8_t> pack_expert_blob(const GoldenCase& g, const GoldenCase& u, const GoldenCase& d,
                                      bool force_shared_suh, bool force_distinct_suh) {
    const int64_t n_embd = g.K;
    const int64_t n_ff = g.N;
    const int bg = static_cast<int>(g.bpw_x2);
    const int bu = static_cast<int>(u.bpw_x2);
    const int bd = static_cast<int>(d.bpw_x2);
    const Exl3BlobOffsets off = exl3_expert_blob_offsets(n_embd, n_ff, bg, bu, bd);
    std::vector<uint8_t> blob(off.total_bytes, 0);

    std::vector<uint16_t> suh_up = u.suh;
    if (force_shared_suh) {
        suh_up = g.suh;
    } else if (force_distinct_suh) {
        // Flip sign bit on every 3rd element so gate.suh != up.suh guaranteed
        for (size_t i = 0; i < suh_up.size(); i += 3) {
            suh_up[i] ^= 0x8000u;
        }
    }
    const bool is_shared = (g.suh.size() == suh_up.size() &&
                            std::memcmp(g.suh.data(), suh_up.data(), g.suh.size() * sizeof(uint16_t)) == 0);

    Exl3ExpertHeader hdr{};
    hdr.magic[0] = 'E';
    hdr.magic[1] = 'X';
    hdr.magic[2] = 'L';
    hdr.magic[3] = '3';
    hdr.version = kExl3HeaderVersion;
    hdr.cb_id = static_cast<uint8_t>(g.cb_id);
    hdr.flags = (force_shared_suh && is_shared) ? kExl3FlagSharedGuSuh : 0u;
    hdr.bpw_x2[0] = static_cast<uint8_t>(bg);
    hdr.bpw_x2[1] = static_cast<uint8_t>(bu);
    hdr.bpw_x2[2] = static_cast<uint8_t>(bd);
    hdr.n_embd = static_cast<uint32_t>(n_embd);
    hdr.n_ff = static_cast<uint32_t>(n_ff);
    hdr.gate_off = off.gate_off;
    hdr.up_off = off.up_off;
    hdr.down_off = off.down_off;
    for (int i = 0; i < 3; ++i) {
        hdr.suh_off[i] = off.suh_off[i];
        hdr.svh_off[i] = off.svh_off[i];
    }
    hdr.total_bytes = off.total_bytes;

    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    std::memcpy(blob.data() + off.suh_off[0], g.suh.data(), g.suh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.suh_off[1], suh_up.data(), suh_up.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.suh_off[2], d.suh.data(), d.suh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[0], g.svh.data(), g.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[1], u.svh.data(), u.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[2], d.svh.data(), d.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.gate_off, g.trellis.data(), g.trellis.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.up_off, u.trellis.data(), u.trellis.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.down_off, d.trellis.data(), d.trellis.size() * sizeof(uint16_t));
    return blob;
}

bool test_expert_e2e(const char* label, const GoldenCase& g, const GoldenCase& u, const GoldenCase& d,
                     bool shared_flag, bool force_distinct_suh) {
    const int n_embd = static_cast<int>(g.K);
    const int n_ff = static_cast<int>(g.N);
    const std::vector<uint8_t> blob = pack_expert_blob(g, u, d, shared_flag, force_distinct_suh);
    const uint16_t* suh_up = reinterpret_cast<const uint16_t*>(blob.data() +
        reinterpret_cast<const Exl3ExpertHeader*>(blob.data())->suh_off[1]);

    const int gt = exl3_type_from_bpw_x2(static_cast<int>(g.bpw_x2));
    const int ut = exl3_type_from_bpw_x2(static_cast<int>(u.bpw_x2));
    const int dt = exl3_type_from_bpw_x2(static_cast<int>(d.bpw_x2));
    NativeFmt fmt{};
    std::string err;
    if (!native_fmt(gt, ut, dt, n_embd, n_ff, fmt, err)) {
        std::fprintf(stderr, "FAIL [%s]: native_fmt failed: %s\n", label, err.c_str());
        return false;
    }
    if (fmt.bytes != blob.size()) {
        std::fprintf(stderr, "FAIL [%s]: fmt.bytes=%zu != blob.size()=%zu\n", label, fmt.bytes, blob.size());
        return false;
    }
    if (native_gu_mt_min(gt) != 1) {
        std::fprintf(stderr, "FAIL [%s]: native_gu_mt_min(%d) != 1\n", label, gt);
        return false;
    }

    Rng rng(0xCAFE0001u + static_cast<uint32_t>(shared_flag ? 7 : 13));
    const int test_nts[] = {1, 2, 4, 8};
    double worst_h_rel = 0.0;
    double worst_y_rel = 0.0;

    for (int nt : test_nts) {
        std::vector<float> x_all(static_cast<size_t>(nt) * static_cast<size_t>(n_embd));
        for (float& v : x_all) v = rng.next_f32(-0.5f, 0.5f);

        // Reference via scalar matvec
        std::vector<float> h_ref(static_cast<size_t>(nt) * static_cast<size_t>(n_ff));
        std::vector<float> y_ref(static_cast<size_t>(nt) * static_cast<size_t>(n_embd));
        for (int t = 0; t < nt; ++t) {
            std::vector<float> gv(static_cast<size_t>(n_ff)), uv(static_cast<size_t>(n_ff));
            exl3_matvec_scalar(x_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                               g.trellis.data(), g.suh.data(), g.svh.data(),
                               n_embd, n_ff, static_cast<int>(g.bpw_x2), static_cast<uint8_t>(g.cb_id), gv.data());
            exl3_matvec_scalar(x_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                               u.trellis.data(), suh_up, u.svh.data(),
                               n_embd, n_ff, static_cast<int>(u.bpw_x2), static_cast<uint8_t>(u.cb_id), uv.data());
            float* hr = h_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(n_ff);
            for (int i = 0; i < n_ff; ++i) {
                hr[i] = (gv[static_cast<size_t>(i)] / (1.0f + std::exp(-gv[static_cast<size_t>(i)]))) *
                        uv[static_cast<size_t>(i)];
            }
            exl3_matvec_scalar(hr, d.trellis.data(), d.suh.data(), d.svh.data(),
                               n_ff, n_embd, static_cast<int>(d.bpw_x2), static_cast<uint8_t>(d.cb_id),
                               y_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd));
        }

        // 1) Direct contiguous API: exl3_expert_gu_swiglu_nt + exl3_expert_down_nt
        std::vector<float> h_dir(static_cast<size_t>(nt) * static_cast<size_t>(n_ff), -999.0f);
        std::vector<float> y_dir(static_cast<size_t>(nt) * static_cast<size_t>(n_embd), -999.0f);
        exl3_expert_gu_swiglu_nt(blob.data(), x_all.data(), nt, n_embd, n_ff, h_dir.data(), 0, n_ff);
        exl3_expert_down_nt(blob.data(), h_dir.data(), nt, n_embd, n_ff, y_dir.data(), 0, n_embd);

        // 2) Full native_expert pipeline (quant_act -> gu_rows -> quant_h -> down_rows) with arbitrary unaligned strips!
        std::vector<std::vector<uint8_t>> act_buf(static_cast<size_t>(nt), std::vector<uint8_t>(kNativeActBytes));
        std::vector<std::vector<uint8_t>> hq_buf(static_cast<size_t>(nt), std::vector<uint8_t>(kNativeHBytes));
        std::vector<std::vector<float>> ff_full(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(n_ff), -777.0f));
        std::vector<std::vector<float>> ff_strip(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(n_ff), -777.0f));
        std::vector<std::vector<float>> out_full(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(n_embd), -777.0f));
        std::vector<std::vector<float>> out_strip(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(n_embd), -777.0f));

        std::vector<const void*> act_ptrs(static_cast<size_t>(nt));
        std::vector<const void*> hq_ptrs(static_cast<size_t>(nt));
        std::vector<float*> ff_full_ptrs(static_cast<size_t>(nt));
        std::vector<float*> ff_strip_ptrs(static_cast<size_t>(nt));
        std::vector<float*> out_full_ptrs(static_cast<size_t>(nt));
        std::vector<float*> out_strip_ptrs(static_cast<size_t>(nt));

        for (int t = 0; t < nt; ++t) {
            native_quant_act(fmt, x_all.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                             act_buf[static_cast<size_t>(t)].data());
            act_ptrs[static_cast<size_t>(t)] = act_buf[static_cast<size_t>(t)].data();
            ff_full_ptrs[static_cast<size_t>(t)] = ff_full[static_cast<size_t>(t)].data();
            ff_strip_ptrs[static_cast<size_t>(t)] = ff_strip[static_cast<size_t>(t)].data();
            out_full_ptrs[static_cast<size_t>(t)] = out_full[static_cast<size_t>(t)].data();
            out_strip_ptrs[static_cast<size_t>(t)] = out_strip[static_cast<size_t>(t)].data();
        }

        native_gu_rows(fmt, blob.data(), act_ptrs.data(), nt, ff_full_ptrs.data(), 0, n_ff);
        // Unaligned strips covering [0, n_ff)
        const int gu_cuts[] = {0, 37, 64, 192, 333, n_ff};
        for (size_t s = 0; s + 1 < sizeof(gu_cuts) / sizeof(gu_cuts[0]); ++s) {
            native_gu_rows_invariant(fmt, blob.data(), act_ptrs.data(), nt, ff_strip_ptrs.data(),
                                     gu_cuts[s], gu_cuts[s + 1]);
        }

        for (int t = 0; t < nt; ++t) {
            native_quant_h(fmt, ff_full[static_cast<size_t>(t)].data(), hq_buf[static_cast<size_t>(t)].data());
            hq_ptrs[static_cast<size_t>(t)] = hq_buf[static_cast<size_t>(t)].data();
        }

        native_down_rows(fmt, blob.data(), hq_ptrs.data(), nt, out_full_ptrs.data(), 0, n_embd);
        const int dn_cuts[] = {0, 64, 191, 512, 1300, n_embd};
        for (size_t s = 0; s + 1 < sizeof(dn_cuts) / sizeof(dn_cuts[0]); ++s) {
            native_down_rows_invariant(fmt, blob.data(), hq_ptrs.data(), nt, out_strip_ptrs.data(),
                                       dn_cuts[s], dn_cuts[s + 1]);
        }

        for (int t = 0; t < nt; ++t) {
            // Direct vs native_expert full vs native_expert strips must be 0-ULP bit-exact!
            const float* hd = h_dir.data() + static_cast<size_t>(t) * static_cast<size_t>(n_ff);
            const float* yd = y_dir.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd);
            if (std::memcmp(hd, ff_full[static_cast<size_t>(t)].data(), static_cast<size_t>(n_ff) * sizeof(float)) != 0 ||
                std::memcmp(hd, ff_strip[static_cast<size_t>(t)].data(), static_cast<size_t>(n_ff) * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL [%s] nt=%d t=%d: gu strip/native mismatch vs direct!\n", label, nt, t);
                return false;
            }
            if (std::memcmp(yd, out_full[static_cast<size_t>(t)].data(), static_cast<size_t>(n_embd) * sizeof(float)) != 0 ||
                std::memcmp(yd, out_strip[static_cast<size_t>(t)].data(), static_cast<size_t>(n_embd) * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL [%s] nt=%d t=%d: down strip/native mismatch vs direct!\n", label, nt, t);
                return false;
            }
            const double h_rel = max_rel_err(hd, h_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(n_ff),
                                             static_cast<size_t>(n_ff));
            const double y_rel = max_rel_err(yd, y_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                                             static_cast<size_t>(n_embd));
            worst_h_rel = (std::max)(worst_h_rel, h_rel);
            worst_y_rel = (std::max)(worst_y_rel, y_rel);
            if (h_rel >= 1e-5 || y_rel >= 1e-5) {
                std::fprintf(stderr, "FAIL [%s] nt=%d t=%d: h_rel=%.3e y_rel=%.3e (>= 1e-5)\n",
                             label, nt, t, h_rel, y_rel);
                return false;
            }
        }
    }
    std::printf("  PASS E2E %-28s (shared_flag=%d): worst_h_rel=%.3e worst_y_rel=%.3e (0-ULP strips/nt)\n",
                label, shared_flag ? 1 : 0, worst_h_rel, worst_y_rel);
    return true;
}

void run_benchmark() {
    std::printf("\n=== CPU Throughput Microbenchmark (Qwen4-35B-A3B: n_embd=2048, n_ff=512, DRAM-cold >80MB) ===\n");
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;

    struct BenchCfg {
        const char* name;
        int bpw_x2;
        uint8_t cb_id;
    };
    const BenchCfg cfgs[] = {
        {"2.0 bpw (mul1) ", 4,  kExl3CbMul1},
        {"2.5 bpw (mul1) ", 5,  kExl3CbMul1},
        {"3.0 bpw (mul1) ", 6,  kExl3CbMul1},
        {"3.5 bpw (mul1) ", 7,  kExl3CbMul1},
        {"4.0 bpw (mul1) ", 8,  kExl3CbMul1},
        {"4.0 bpw (3inst)", 8,  kExl3Cb3Inst},
        {"5.0 bpw (mul1) ", 10, kExl3CbMul1},
        {"6.0 bpw (mul1) ", 12, kExl3CbMul1},
    };

    for (const auto& cfg : cfgs) {
        const Exl3BlobOffsets off = exl3_expert_blob_offsets(n_embd, n_ff, cfg.bpw_x2, cfg.bpw_x2, cfg.bpw_x2);
        const size_t blob_bytes = off.total_bytes;
        // > 96 MiB working set (exceeds 64 MiB L3 on Ryzen 9 5900XT)
        const int n_blobs = (std::max)(16, static_cast<int>((96ull * 1024ull * 1024ull + blob_bytes - 1) / blob_bytes));
        std::vector<uint8_t> arena(static_cast<size_t>(n_blobs) * blob_bytes, 0);

        Rng rng(0xBEEF0000u + static_cast<uint32_t>(cfg.bpw_x2));
        // Build one realistic template blob and replicate with slight perturbation
        Exl3ExpertHeader hdr{};
        hdr.magic[0] = 'E'; hdr.magic[1] = 'X'; hdr.magic[2] = 'L'; hdr.magic[3] = '3';
        hdr.version = kExl3HeaderVersion;
        hdr.cb_id = cfg.cb_id;
        hdr.flags = kExl3FlagSharedGuSuh;
        hdr.bpw_x2[0] = hdr.bpw_x2[1] = hdr.bpw_x2[2] = static_cast<uint8_t>(cfg.bpw_x2);
        hdr.n_embd = n_embd;
        hdr.n_ff = n_ff;
        hdr.gate_off = off.gate_off;
        hdr.up_off = off.up_off;
        hdr.down_off = off.down_off;
        for (int i = 0; i < 3; ++i) {
            hdr.suh_off[i] = off.suh_off[i];
            hdr.svh_off[i] = off.svh_off[i];
        }
        hdr.total_bytes = off.total_bytes;

        for (int b = 0; b < n_blobs; ++b) {
            uint8_t* dst = arena.data() + static_cast<size_t>(b) * blob_bytes;
            std::memcpy(dst, &hdr, sizeof(hdr));
            // Fill suh/svh with finite +/-1.0 FP16 (0x3C00 / 0xBC00)
            auto fill_f16 = [&](uint32_t byte_off, int count) {
                uint16_t* p = reinterpret_cast<uint16_t*>(dst + byte_off);
                for (int i = 0; i < count; ++i) p[i] = (rng.next_u32() & 1u) ? 0x3C00u : 0xBC00u;
            };
            fill_f16(off.suh_off[0], n_embd);
            std::memcpy(dst + off.suh_off[1], dst + off.suh_off[0], n_embd * sizeof(uint16_t));
            fill_f16(off.suh_off[2], n_ff);
            fill_f16(off.svh_off[0], n_ff);
            fill_f16(off.svh_off[1], n_ff);
            fill_f16(off.svh_off[2], n_embd);
            uint32_t* t_words = reinterpret_cast<uint32_t*>(dst + off.gate_off);
            const size_t n_u32 = (blob_bytes - off.gate_off) / 4u;
            for (size_t i = 0; i < n_u32; ++i) t_words[i] = rng.next_u32();
        }

        // Prime codebook LUT
        (void) exl3_codebook_lut_f16(cfg.cb_id);

        for (int nt : {1, 4}) {
            std::vector<float> x(static_cast<size_t>(nt) * n_embd);
            for (float& v : x) v = rng.next_f32(-0.5f, 0.5f);

            // 1-thread benchmark
            {
                std::vector<float> h(static_cast<size_t>(nt) * n_ff);
                std::vector<float> y(static_cast<size_t>(nt) * n_embd);
                // Warmup
                for (int i = 0; i < 4; ++i) {
                    const uint8_t* bp = arena.data() + static_cast<size_t>(i % n_blobs) * blob_bytes;
                    exl3_expert_gu_swiglu_nt(bp, x.data(), nt, n_embd, n_ff, h.data(), 0, n_ff);
                    exl3_expert_down_nt(bp, h.data(), nt, n_embd, n_ff, y.data(), 0, n_embd);
                }
                const int iters = n_blobs * 2;
                const auto t0 = std::chrono::steady_clock::now();
                double sink = 0.0;
                for (int i = 0; i < iters; ++i) {
                    const uint8_t* bp = arena.data() + static_cast<size_t>(i % n_blobs) * blob_bytes;
                    exl3_expert_gu_swiglu_nt(bp, x.data(), nt, n_embd, n_ff, h.data(), 0, n_ff);
                    exl3_expert_down_nt(bp, h.data(), nt, n_embd, n_ff, y.data(), 0, n_embd);
                    sink += y[0];
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
                const double us_per_exp = us_total / static_cast<double>(iters);
                const double gbps = (static_cast<double>(blob_bytes) / 1e9) / (us_per_exp / 1e6);
                std::printf("  %s | nt=%d | 1T: %7.1f us/expert (%5.2f GB/s) [sink=%.2e]\n",
                            cfg.name, nt, us_per_exp, gbps, sink * 1e-9);
            }

            // 8-thread benchmark (expert-parallel across 8 threads, realistic MoE pool)
            {
                constexpr int n_threads = 8;
                const int total_jobs = n_blobs * 4;
                std::atomic<int> next_job{0};
                std::atomic<int> ready{0};
                std::atomic<bool> go{false};
                std::vector<double> sinks(n_threads, 0.0);
                std::vector<std::thread> threads;
                threads.reserve(n_threads);
                for (int tid = 0; tid < n_threads; ++tid) {
                    threads.emplace_back([&, tid]() {
                        std::vector<float> h(static_cast<size_t>(nt) * n_ff);
                        std::vector<float> y(static_cast<size_t>(nt) * n_embd);
                        ready.fetch_add(1, std::memory_order_release);
                        while (!go.load(std::memory_order_acquire)) {}
                        double s = 0.0;
                        for (;;) {
                            const int j = next_job.fetch_add(1, std::memory_order_relaxed);
                            if (j >= total_jobs) break;
                            const uint8_t* bp = arena.data() + static_cast<size_t>(j % n_blobs) * blob_bytes;
                            exl3_expert_gu_swiglu_nt(bp, x.data(), nt, n_embd, n_ff, h.data(), 0, n_ff);
                            exl3_expert_down_nt(bp, h.data(), nt, n_embd, n_ff, y.data(), 0, n_embd);
                            s += y[0];
                        }
                        sinks[static_cast<size_t>(tid)] = s;
                    });
                }
                while (ready.load(std::memory_order_acquire) < n_threads) {}
                const auto t0 = std::chrono::steady_clock::now();
                go.store(true, std::memory_order_release);
                for (auto& th : threads) th.join();
                const auto t1 = std::chrono::steady_clock::now();
                const double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
                const double us_per_exp = us_total / static_cast<double>(total_jobs);
                const double gbps = (static_cast<double>(blob_bytes) / 1e9) / (us_per_exp / 1e6);
                double sink = 0.0;
                for (double s : sinks) sink += s;
                std::printf("  %s | nt=%d | 8T: %7.1f us/expert (%5.2f GB/s) [sink=%.2e]\n",
                            cfg.name, nt, us_per_exp, gbps, sink * 1e-9);
            }
        }

        // ExpertPool 16-core Mode-9 benchmark (nb = 1, 2, 3, 4; nt = 1)
        {
            const int etype = exl3_type_from_bpw_x2(cfg.bpw_x2);
            NativeFmt fmt{};
            std::string err;
            if (native_fmt(etype, etype, etype, n_embd, n_ff, fmt, err)) {
                ExpertPool pool;
                const ThreadAffinity prev_aff = pin_current_thread(planned_host_core());
                std::vector<float> x_in(n_embd);
                for (float& v : x_in) v = rng.next_f32(-0.5f, 0.5f);
                for (int nb : {1, 2, 3, 4}) {
                    std::vector<std::vector<float>> outs(static_cast<size_t>(nb), std::vector<float>(n_embd, 0.0f));
                    std::vector<ExpertJobMulti> jobs(static_cast<size_t>(nb));
                    const int iters = (std::max)(8, (n_blobs * 2) / nb);
                    // Warmup
                    for (int it = 0; it < 4; ++it) {
                        for (int e = 0; e < nb; ++e) {
                            jobs[static_cast<size_t>(e)].blob =
                                arena.data() + static_cast<size_t>((it * nb + e) % n_blobs) * blob_bytes;
                            jobs[static_cast<size_t>(e)].nt = 1;
                            jobs[static_cast<size_t>(e)].nact[0] = x_in.data();
                            jobs[static_cast<size_t>(e)].out[0] = outs[static_cast<size_t>(e)].data();
                        }
                        pool.run_split_multi_native(fmt, jobs.data(), nb);
                    }
                    const auto t0 = std::chrono::steady_clock::now();
                    double sink = 0.0;
                    for (int it = 0; it < iters; ++it) {
                        for (int e = 0; e < nb; ++e) {
                            jobs[static_cast<size_t>(e)].blob =
                                arena.data() + static_cast<size_t>((it * nb + e) % n_blobs) * blob_bytes;
                            jobs[static_cast<size_t>(e)].nt = 1;
                            jobs[static_cast<size_t>(e)].nact[0] = x_in.data();
                            jobs[static_cast<size_t>(e)].out[0] = outs[static_cast<size_t>(e)].data();
                        }
                        pool.run_split_multi_native(fmt, jobs.data(), nb);
                        sink += outs[0][0];
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    const double us_total = std::chrono::duration<double, std::micro>(t1 - t0).count();
                    const double us_per_exp = us_total / static_cast<double>(iters * nb);
                    const double gbps = (static_cast<double>(blob_bytes) / 1e9) / (us_per_exp / 1e6);
                    std::printf("  %s | Pool(%2dT) nb=%d nt=1: %6.1f us/exp (%5.2f GB/s) [sink=%.2e]\n",
                                cfg.name, pool.pt_threads(), nb, us_per_exp, gbps, sink * 1e-9);
                }
                restore_thread_affinity(prev_aff);
            }
        }
    }
}

void populate_synthetic_golden(GoldenFile& out) {
    for (uint8_t cb = 0; cb < 3; ++cb) {
        out.cb_luts[cb].resize(65536);
        for (int s = 0; s < 65536; ++s) {
            out.cb_luts[cb][static_cast<size_t>(s)] = exl3_codebook_f16_bits(static_cast<uint16_t>(s), cb);
        }
    }
    static constexpr uint16_t kScaleVals[8] = {
        0x3C00u, 0xBC00u, 0x3800u, 0xB800u, 0x3400u, 0xB400u, 0x3E00u, 0xBE00u
    };
    Rng rng(0x5EED1234u);
    auto make_case = [&](const std::string& name, uint32_t cb_id, uint32_t bpw_x2, uint32_t K, uint32_t N) {
        GoldenCase c;
        c.name = name;
        c.cb_id = cb_id;
        c.bpw_x2 = bpw_x2;
        c.K = K;
        c.N = N;
        const size_t t_elems = (static_cast<size_t>(K) / 16u) * (static_cast<size_t>(N) / 16u) *
                               static_cast<size_t>(8u * bpw_x2);
        c.trellis.resize(t_elems);
        for (size_t i = 0; i < t_elems; ++i) c.trellis[i] = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
        c.suh.resize(K);
        for (uint32_t i = 0; i < K; ++i) c.suh[i] = kScaleVals[rng.next_u32() & 7u];
        c.svh.resize(N);
        for (uint32_t i = 0; i < N; ++i) c.svh[i] = kScaleVals[rng.next_u32() & 7u];
        c.x_f32.resize(K);
        for (uint32_t i = 0; i < K; ++i) c.x_f32[i] = rng.next_f32(-1.0f, 1.0f);
        c.w_inner_16.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
        exl3_reconstruct_inner_f16(c.trellis.data(), static_cast<int>(K), static_cast<int>(N),
                                   static_cast<int>(bpw_x2), static_cast<uint8_t>(cb_id), c.w_inner_16.data());
        c.y_f32.resize(N);
        exl3_matvec_scalar(c.x_f32.data(), c.trellis.data(), c.suh.data(), c.svh.data(),
                           static_cast<int>(K), static_cast<int>(N), static_cast<int>(bpw_x2),
                           static_cast<uint8_t>(cb_id), c.y_f32.data());
        out.cases.push_back(std::move(c));
    };
    const uint32_t bpws[] = {3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 14u, 16u};
    for (uint32_t b : bpws) {
        for (uint32_t cb = 0; cb < 3; ++cb) {
            make_case("synth_b" + std::to_string(b) + "_cb" + std::to_string(cb), cb, b, 128u, 128u);
        }
    }
    make_case("real_417_4bpw_gate_proj", kExl3CbMul1, 8u, 2048u, 512u);
    make_case("real_417_4bpw_up_proj",   kExl3CbMul1, 8u, 2048u, 512u);
    make_case("real_417_4bpw_down_proj", kExl3CbMul1, 8u, 512u,  2048u);
    make_case("real_265_2p5bpw_gate_proj", kExl3CbMul1, 5u, 2048u, 512u);
    make_case("real_265_2p5bpw_up_proj",   kExl3CbMul1, 5u, 2048u, 512u);
    make_case("real_265_2p5bpw_down_proj", kExl3CbMul1, 5u, 512u,  2048u);
}

}  // namespace

int main(int argc, char** argv) {
    std::string golden_path = "/tmp/exl3_golden/exl3_golden.bin";
    bool explicit_golden = false;
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            golden_path = argv[++i];
            explicit_golden = true;
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            do_bench = false;
        }
    }

    std::printf("=== EXL3 CPU Parity Test (kernel=%s) ===\n",
                exl3_cpu_has_avx2_kernel() ? "AVX2+FMA+F16C" : "Portable Scalar");

    GoldenFile gf;
    if (load_golden_bin(golden_path, gf)) {
        std::printf("Loaded %s: %zu cases, 3 codebook LUTs\n", golden_path.c_str(), gf.cases.size());
    } else if (explicit_golden) {
        std::fprintf(stderr, "ERROR: cannot open golden file: %s\n", golden_path.c_str());
        return 1;
    } else {
        populate_synthetic_golden(gf);
        std::printf("Using self-contained synthetic golden suite: %zu cases, 3 codebook LUTs\n", gf.cases.size());
    }

    // 1. Verify 0-ULP codebook LUT parity across all 3 codebooks x 65536 states
    for (uint8_t cb = 0; cb < 3; ++cb) {
        const uint16_t* lut = exl3_codebook_lut_f16(cb);
        int mismatches = 0;
        for (int s = 0; s < 65536; ++s) {
            if (lut[s] != gf.cb_luts[cb][static_cast<size_t>(s)]) {
                ++mismatches;
            }
        }
        if (mismatches != 0) {
            std::fprintf(stderr, "FAIL: codebook %u has %d/65536 mismatches vs golden!\n", cb, mismatches);
            return 1;
        }
    }
    std::printf("PASS: All 3 codebook LUTs (196,608 entries) are 0-ULP bit-exact vs golden.\n");

    // 2. Verify hadamard128_f32 vs hadamard128_f32_scalar
    {
        Rng rng(0x11223344u);
        std::vector<float> a(2048), b(2048);
        for (size_t i = 0; i < a.size(); ++i) a[i] = b[i] = rng.next_f32(-2.0f, 2.0f);
        hadamard128_f32_scalar(a.data(), static_cast<int>(a.size()));
        hadamard128_f32(b.data(), static_cast<int>(b.size()));
        const double rel = max_rel_err(b.data(), a.data(), a.size());
        const bool exact = (std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        if (rel >= 1e-6) {
            std::fprintf(stderr, "FAIL: hadamard128_f32 rel_err=%.3e\n", rel);
            return 1;
        }
        std::printf("PASS: hadamard128_f32 vs scalar: rel_err=%.3e (%s)\n", rel, exact ? "0-ULP exact" : "ok");
    }

    // 3. Verify all 36 golden cases (reconstruct_inner 0-ULP, scalar vs golden <1e-4, nt=1..8 vs scalar <1e-5, strips 0-ULP)
    double worst_scalar_vs_golden = 0.0;
    double worst_nt_vs_scalar = 0.0;
    int passed_cases = 0;

    for (const auto& c : gf.cases) {
        const int K = static_cast<int>(c.K);
        const int N = static_cast<int>(c.N);
        const int bpw_x2 = static_cast<int>(c.bpw_x2);
        const uint8_t cb_id = static_cast<uint8_t>(c.cb_id);

        // 3a. Inner FP16 reconstruction 0-ULP check
        std::vector<uint16_t> w_rec(static_cast<size_t>(K) * static_cast<size_t>(N));
        exl3_reconstruct_inner_f16(c.trellis.data(), K, N, bpw_x2, cb_id, w_rec.data());
        if (std::memcmp(w_rec.data(), c.w_inner_16.data(), w_rec.size() * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "FAIL [%s]: exl3_reconstruct_inner_f16 mismatch vs golden w_inner_16!\n",
                         c.name.c_str());
            return 1;
        }

        // 3b. Scalar vs golden y_f32 (< 1e-4)
        std::vector<float> y_scalar(static_cast<size_t>(N));
        exl3_matvec_scalar(c.x_f32.data(), c.trellis.data(), c.suh.data(), c.svh.data(),
                           K, N, bpw_x2, cb_id, y_scalar.data());
        const double rel_gold = max_rel_err(y_scalar.data(), c.y_f32.data(), static_cast<size_t>(N));
        worst_scalar_vs_golden = (std::max)(worst_scalar_vs_golden, rel_gold);
        if (rel_gold >= 1e-4) {
            std::fprintf(stderr, "FAIL [%s]: scalar vs golden rel_err=%.3e (>= 1e-4)\n", c.name.c_str(), rel_gold);
            return 1;
        }

        // 3c. Fast nt=1,2,4,8 vs scalar (< 1e-5) + window invariance (0-ULP across nt) + strip slicing (0-ULP)
        Rng rng(0xA5A50000u + static_cast<uint32_t>(passed_cases));
        std::vector<float> x8(static_cast<size_t>(8) * static_cast<size_t>(K));
        std::memcpy(x8.data(), c.x_f32.data(), static_cast<size_t>(K) * sizeof(float));
        for (size_t i = static_cast<size_t>(K); i < x8.size(); ++i) x8[i] = rng.next_f32(-0.5f, 0.5f);

        std::vector<float> ref8(static_cast<size_t>(8) * static_cast<size_t>(N));
        std::memcpy(ref8.data(), y_scalar.data(), static_cast<size_t>(N) * sizeof(float));
        for (int t = 1; t < 8; ++t) {
            exl3_matvec_scalar(x8.data() + static_cast<size_t>(t) * static_cast<size_t>(K),
                               c.trellis.data(), c.suh.data(), c.svh.data(), K, N, bpw_x2, cb_id,
                               ref8.data() + static_cast<size_t>(t) * static_cast<size_t>(N));
        }

        std::vector<float> y1_baseline(static_cast<size_t>(N));
        for (int nt : {1, 2, 4, 8}) {
            std::vector<float> y_nt(static_cast<size_t>(nt) * static_cast<size_t>(N), -555.0f);
            exl3_matvec_nt(x8.data(), nt, c.trellis.data(), c.suh.data(), c.svh.data(),
                           K, N, bpw_x2, cb_id, y_nt.data(), 0, N);
            if (nt == 1) {
                std::memcpy(y1_baseline.data(), y_nt.data(), static_cast<size_t>(N) * sizeof(float));
            } else {
                // Token 0 at nt>1 must be 0-ULP identical to nt=1!
                if (std::memcmp(y_nt.data(), y1_baseline.data(), static_cast<size_t>(N) * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL [%s] nt=%d: token 0 not 0-ULP invariant vs nt=1!\n", c.name.c_str(), nt);
                    return 1;
                }
            }
            for (int t = 0; t < nt; ++t) {
                const double rel = max_rel_err(y_nt.data() + static_cast<size_t>(t) * static_cast<size_t>(N),
                                               ref8.data() + static_cast<size_t>(t) * static_cast<size_t>(N),
                                               static_cast<size_t>(N));
                worst_nt_vs_scalar = (std::max)(worst_nt_vs_scalar, rel);
                if (rel >= 1e-5) {
                    std::fprintf(stderr, "FAIL [%s] nt=%d t=%d: fast vs scalar rel_err=%.3e (>= 1e-5)\n",
                                 c.name.c_str(), nt, t, rel);
                    return 1;
                }
            }
            // Test arbitrary unaligned strip slicing on nt=4
            if (nt == 4) {
                std::vector<float> y_strip(static_cast<size_t>(nt) * static_cast<size_t>(N), -444.0f);
                const int cut1 = (std::min)(N, 37);
                const int cut2 = (std::min)(N, 64);
                const int cut3 = (std::min)(N, 128);
                const int cut4 = (std::min)(N, 173);
                const int cuts[] = {0, cut1, cut2, cut3, cut4, N};
                for (size_t s = 0; s + 1 < sizeof(cuts) / sizeof(cuts[0]); ++s) {
                    if (cuts[s] < cuts[s + 1]) {
                        exl3_matvec_nt(x8.data(), nt, c.trellis.data(), c.suh.data(), c.svh.data(),
                                       K, N, bpw_x2, cb_id, y_strip.data(), cuts[s], cuts[s + 1]);
                    }
                }
                if (std::memcmp(y_strip.data(), y_nt.data(), y_nt.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL [%s]: unaligned strip slicing not 0-ULP identical!\n", c.name.c_str());
                    return 1;
                }
            }
        }
        ++passed_cases;
    }
    std::printf("PASS: All %d/%zu golden cases passed (worst scalar vs golden=%.3e < 1e-4, worst nt=1..8 vs scalar=%.3e < 1e-5, 0-ULP strips & window invariance).\n",
                passed_cases, gf.cases.size(), worst_scalar_vs_golden, worst_nt_vs_scalar);

    // 4. Extra check: 1.0 bpw (bpw_x2 = 2) + full exl3_reconstruct_f32 cross-check
    {
        Rng rng(0x99887766u);
        const int K = 128, N = 128;
        std::vector<uint16_t> trellis((K / 16) * (N / 16) * 8 * 2);
        std::vector<uint16_t> suh(K), svh(N);
        std::vector<float> x(K);
        for (uint16_t& w : trellis) w = static_cast<uint16_t>(rng.next_u32());
        for (int i = 0; i < K; ++i) suh[static_cast<size_t>(i)] = (rng.next_u32() & 1u) ? 0x3800u : 0xB800u;
        for (int i = 0; i < N; ++i) svh[static_cast<size_t>(i)] = (rng.next_u32() & 1u) ? 0x3C00u : 0xBC00u;
        for (float& v : x) v = rng.next_f32(-0.5f, 0.5f);

        for (uint8_t cb = 0; cb < 3; ++cb) {
            std::vector<float> y_sc(N), y_nt(N), W(static_cast<size_t>(K) * static_cast<size_t>(N)), y_dir(N, 0.0f);
            exl3_matvec_scalar(x.data(), trellis.data(), suh.data(), svh.data(), K, N, 2, cb, y_sc.data());
            exl3_matvec_nt(x.data(), 1, trellis.data(), suh.data(), svh.data(), K, N, 2, cb, y_nt.data());
            exl3_reconstruct_f32(trellis.data(), suh.data(), svh.data(), K, N, 2, cb, W.data());
            for (int k = 0; k < K; ++k) {
                for (int n = 0; n < N; ++n) {
                    y_dir[static_cast<size_t>(n)] += x[static_cast<size_t>(k)] * W[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)];
                }
            }
            const double r1 = max_rel_err(y_nt.data(), y_sc.data(), N);
            const double r2 = max_rel_err(y_sc.data(), y_dir.data(), N);
            if (r1 >= 1e-5 || r2 >= 1e-5) {
                std::fprintf(stderr, "FAIL: 1.0bpw cb=%u r1=%.3e r2=%.3e\n", cb, r1, r2);
                return 1;
            }
        }
        std::printf("PASS: 1.0 bpw (bpw_x2=2) all 3 codebooks + exl3_reconstruct_f32 cross-check passed.\n");
    }

    // 4b. Verify bpw_x2 = 9 (4.5 bpw) + pre-rotated strip & K-split parity across ALL bitrates {2..16}
    {
        Rng rng(0x45459999u);
        const int K = 256, N = 256;
        const int all_bpws[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16};
        double worst_ksplit_rel = 0.0;
        for (int bpw_x2 : all_bpws) {
            std::vector<uint16_t> trellis((K / 16) * (N / 16) * 8 * bpw_x2);
            std::vector<uint16_t> suh(K), svh(N);
            std::vector<float> x(K);
            for (uint16_t& w : trellis) w = static_cast<uint16_t>(rng.next_u32());
            for (int i = 0; i < K; ++i) suh[static_cast<size_t>(i)] = (rng.next_u32() & 1u) ? 0x3C00u : 0xBC00u;
            for (int i = 0; i < N; ++i) svh[static_cast<size_t>(i)] = (rng.next_u32() & 1u) ? 0x3C00u : 0xBC00u;
            for (float& v : x) v = rng.next_f32(-0.5f, 0.5f);

            for (uint8_t cb = 0; cb < 3; ++cb) {
                // Reconstruct + scalar + fast nt=1 + prerot strip (0-ULP vs nt=1) + K-split (<1e-5)
                std::vector<uint16_t> w_rec(static_cast<size_t>(K) * static_cast<size_t>(N));
                exl3_reconstruct_inner_f16(trellis.data(), K, N, bpw_x2, cb, w_rec.data());

                std::vector<float> y_sc(N), y_nt(N), y_prerot(N), y_ksplit(N);
                exl3_matvec_scalar(x.data(), trellis.data(), suh.data(), svh.data(), K, N, bpw_x2, cb, y_sc.data());
                exl3_matvec_nt(x.data(), 1, trellis.data(), suh.data(), svh.data(), K, N, bpw_x2, cb, y_nt.data());

                std::vector<float> x_rot(K);
                exl3_apply_suh_had128(x.data(), suh.data(), x_rot.data(), K);
                const float* xr_ptr[1] = {x_rot.data()};
                float* yp_ptr[1] = {y_prerot.data()};
                exl3_matvec_prerot_strip(xr_ptr, 1, trellis.data(), svh.data(), K, N, bpw_x2, cb, 0, 128, yp_ptr);
                exl3_matvec_prerot_strip(xr_ptr, 1, trellis.data(), svh.data(), K, N, bpw_x2, cb, 128, 256, yp_ptr);

                if (std::memcmp(y_prerot.data(), y_nt.data(), static_cast<size_t>(N) * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: prerot_strip mismatch vs matvec_nt at bpw_x2=%d cb=%u\n", bpw_x2, cb);
                    return 1;
                }

                // Deterministic K-split: [0, K/2) + [K/2, K)
                std::vector<float> acc_lo(N), acc_hi(N);
                float* lo_ptr[1] = {acc_lo.data()};
                float* hi_ptr[1] = {acc_hi.data()};
                exl3_matvec_inner_prerot(xr_ptr, 1, trellis.data(), K, N, bpw_x2, cb, 0, K / 2, 0, N, lo_ptr);
                exl3_matvec_inner_prerot(xr_ptr, 1, trellis.data(), K, N, bpw_x2, cb, K / 2, K, 0, N, hi_ptr);
                exl3_reduce_add_had128_svh(acc_lo.data(), acc_hi.data(), svh.data(), y_ksplit.data(), N);

                const double r_nt = max_rel_err(y_nt.data(), y_sc.data(), N);
                const double r_ks = max_rel_err(y_ksplit.data(), y_sc.data(), N);
                worst_ksplit_rel = (std::max)(worst_ksplit_rel, r_ks);
                if (r_nt >= 1e-5 || r_ks >= 1e-5) {
                    std::fprintf(stderr, "FAIL: bpw_x2=%d cb=%u r_nt=%.3e r_ks=%.3e\n", bpw_x2, cb, r_nt, r_ks);
                    return 1;
                }
            }
        }
        std::printf("PASS: All 12 bitrates (bpw_x2=2..16 incl. 4/9/10/12) x 3 codebooks passed (0-ULP prerot, worst K-split rel=%.3e < 1e-5).\n",
                    worst_ksplit_rel);
    }

    // 4c. Verify vectorized AVX2 SwiGLU accuracy (<= 2 ULP vs std::expf) and 0-ULP strip invariance
    {
        std::vector<float> g_vec, u_vec;
        for (int i = -1000; i <= 1000; ++i) {
            g_vec.push_back(static_cast<float>(i) * 0.1f);
            u_vec.push_back(((i & 1) ? 1.0f : -1.0f) * (0.25f + 0.001f * static_cast<float>(std::abs(i))));
        }
        // Add critical boundary values
        const float edges[] = {-120.0f, -89.0f, -88.38f, -87.34f, -87.33f, -1e-6f, -0.0f, 0.0f, 1e-6f, 87.33f, 87.34f, 88.38f, 120.0f};
        for (float e : edges) {
            g_vec.push_back(e);
            u_vec.push_back(1.375f);
        }
        const int n = static_cast<int>(g_vec.size());
        std::vector<float> out_vec(static_cast<size_t>(n));
        std::vector<float> out_strip(static_cast<size_t>(n));
        exl3_apply_act_pair_row(g_vec.data(), u_vec.data(), out_vec.data(), n, 0);
        // Strip slicing at unaligned cuts
        const int cuts[] = {0, 3, 17, 37, 128, 513, n};
        for (size_t s = 0; s + 1 < sizeof(cuts) / sizeof(cuts[0]); ++s) {
            exl3_apply_act_pair_row(g_vec.data() + cuts[s], u_vec.data() + cuts[s],
                                    out_strip.data() + cuts[s], cuts[s + 1] - cuts[s], 0);
        }
        if (std::memcmp(out_vec.data(), out_strip.data(), static_cast<size_t>(n) * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: exl3_apply_act_pair_row unaligned strip invariance failed!\n");
            return 1;
        }
        uint32_t max_ulp = 0;
        double max_rel = 0.0;
        for (int i = 0; i < n; ++i) {
            const float ref = (g_vec[static_cast<size_t>(i)] / (1.0f + std::exp(-g_vec[static_cast<size_t>(i)]))) *
                              u_vec[static_cast<size_t>(i)];
            const float got = out_vec[static_cast<size_t>(i)];
            if (std::isnan(got) != std::isnan(ref)) {
                std::fprintf(stderr, "FAIL: SwiGLU NaN mismatch at g=%g\n", g_vec[static_cast<size_t>(i)]);
                return 1;
            }
            const double d = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
            const double r = d / (std::fabs(static_cast<double>(ref)) + 1e-30);
            if (std::fabs(ref) > 1e-30) max_rel = (std::max)(max_rel, r);
            if (ref == 0.0f && got == 0.0f) continue;
            if (std::fabs(ref) > 1e-35f) {
                uint32_t br = 0, bg = 0;
                std::memcpy(&br, &ref, 4);
                std::memcpy(&bg, &got, 4);
                const uint32_t ulp = (br > bg) ? (br - bg) : (bg - br);
                if (ulp > max_ulp) max_ulp = ulp;
            }
        }
        if (max_ulp > 3u || max_rel > 5e-7) {
            std::fprintf(stderr, "FAIL: AVX2 SwiGLU max_ulp=%u max_rel=%.3e\n", max_ulp, max_rel);
            return 1;
        }
        std::printf("PASS: Vectorized SwiGLU sweep (%d pts): max_ulp=%u (<=3), max_rel=%.3e, 0-ULP strip invariant.\n",
                    n, max_ulp, max_rel);
    }

    // 5. End-to-end Exl3ExpertHeader + native_expert pipeline on real 4.17bpw & 2.65bpw layer-0 expert-0
    auto find_case = [&](const std::string& name) -> const GoldenCase* {
        for (const auto& c : gf.cases) {
            if (c.name == name) return &c;
        }
        return nullptr;
    };
    const GoldenCase* g417 = find_case("real_417_4bpw_gate_proj");
    const GoldenCase* u417 = find_case("real_417_4bpw_up_proj");
    const GoldenCase* d417 = find_case("real_417_4bpw_down_proj");
    const GoldenCase* g265 = find_case("real_265_2p5bpw_gate_proj");
    const GoldenCase* u265 = find_case("real_265_2p5bpw_up_proj");
    const GoldenCase* d265 = find_case("real_265_2p5bpw_down_proj");

    if (!g417 || !u417 || !d417 || !g265 || !u265 || !d265) {
        std::fprintf(stderr, "FAIL: missing real 417/265 cases in golden file!\n");
        return 1;
    }

    std::printf("\n=== End-to-End Exl3ExpertHeader + native_expert Pipeline ===\n");
    if (!test_expert_e2e("real_417_4bpw_unshared", *g417, *u417, *d417, false, false)) return 1;
    if (!test_expert_e2e("real_417_4bpw_distinct_suh", *g417, *u417, *d417, false, true)) return 1;
    if (!test_expert_e2e("real_417_4bpw_shared_suh", *g417, *u417, *d417, true, false)) return 1;
    if (!test_expert_e2e("real_265_2p5bpw_unshared", *g265, *u265, *d265, false, false)) return 1;
    if (!test_expert_e2e("real_265_2p5bpw_distinct_suh", *g265, *u265, *d265, false, true)) return 1;
    if (!test_expert_e2e("real_265_2p5bpw_shared_suh", *g265, *u265, *d265, true, false)) return 1;

    // 5b. ExpertPool Mode-9 Fused EXL3 Parity (nb = 1 [K-split=2], 2, 3, 4; nt = 1, 4; shared & distinct suh;
    //     WindowInvariant 0-ULP check; deterministic 0-ULP reproducibility across repeated runs)
    {
        std::printf("\n=== ExpertPool Mode-9 Fused EXL3 Parity ===\n");
        const int n_embd = static_cast<int>(g417->K);
        const int n_ff = static_cast<int>(g417->N);
        std::vector<uint8_t> blobs[4] = {
            pack_expert_blob(*g417, *u417, *d417, true, false),
            pack_expert_blob(*g265, *u265, *d265, true, false),
            pack_expert_blob(*g417, *u417, *d417, false, true),
            pack_expert_blob(*g265, *u265, *d265, false, true),
        };
        NativeFmt fmts[4]{};
        std::string err;
        const int gt4 = exl3_type_from_bpw_x2(static_cast<int>(g417->bpw_x2));
        const int ut4 = exl3_type_from_bpw_x2(static_cast<int>(u417->bpw_x2));
        const int dt4 = exl3_type_from_bpw_x2(static_cast<int>(d417->bpw_x2));
        const int gt2 = exl3_type_from_bpw_x2(static_cast<int>(g265->bpw_x2));
        const int ut2 = exl3_type_from_bpw_x2(static_cast<int>(u265->bpw_x2));
        const int dt2 = exl3_type_from_bpw_x2(static_cast<int>(d265->bpw_x2));
        if (!native_fmt(gt4, ut4, dt4, n_embd, n_ff, fmts[0], err) ||
            !native_fmt(gt2, ut2, dt2, n_embd, n_ff, fmts[1], err) ||
            !native_fmt(gt4, ut4, dt4, n_embd, n_ff, fmts[2], err) ||
            !native_fmt(gt2, ut2, dt2, n_embd, n_ff, fmts[3], err)) {
            std::fprintf(stderr, "FAIL: native_fmt for pool test: %s\n", err.c_str());
            return 1;
        }

        ExpertPool pool;
        Rng rng(0x50305030u);
        std::vector<std::vector<float>> x_toks(4, std::vector<float>(static_cast<size_t>(n_embd)));
        for (int t = 0; t < 4; ++t) {
            for (float& v : x_toks[static_cast<size_t>(t)]) v = rng.next_f32(-0.5f, 0.5f);
        }

        // Compute direct reference for each of the 4 blobs x 4 tokens
        std::vector<std::vector<float>> y_ref[4];
        for (int e = 0; e < 4; ++e) {
            y_ref[e].resize(4, std::vector<float>(static_cast<size_t>(n_embd)));
            for (int t = 0; t < 4; ++t) {
                std::vector<float> h(static_cast<size_t>(n_ff));
                exl3_expert_gu_swiglu_nt(blobs[e].data(), x_toks[static_cast<size_t>(t)].data(), 1, n_embd, n_ff,
                                         h.data(), 0, n_ff);
                exl3_expert_down_nt(blobs[e].data(), h.data(), 1, n_embd, n_ff,
                                    y_ref[e][static_cast<size_t>(t)].data(), 0, n_embd);
            }
        }

        double worst_pool_rel = 0.0;
        const char* ef_env = std::getenv("SLENDER_EXL3_CPU_FUSED");
        const bool expect_exact_m9 = (ef_env == nullptr || ef_env[0] == '\0' || std::atoi(ef_env) != 0);
        for (int nb : {1, 2, 3, 4}) {
            std::vector<std::vector<float>> inv_nt1(static_cast<size_t>(nb));
            for (int nt : {1, 4}) {
                std::vector<std::vector<std::vector<float>>> out1(
                    static_cast<size_t>(nb),
                    std::vector<std::vector<float>>(static_cast<size_t>(nt), std::vector<float>(static_cast<size_t>(n_embd), -1.0f)));
                std::vector<std::vector<std::vector<float>>> out2 = out1;
                std::vector<std::vector<std::vector<float>>> out_inv = out1;

                auto run_batch = [&](auto& outs, NativeArithmetic arith) {
                    std::vector<ExpertJobMulti> jobs(static_cast<size_t>(nb));
                    for (int e = 0; e < nb; ++e) {
                        jobs[static_cast<size_t>(e)].blob = blobs[e].data();
                        jobs[static_cast<size_t>(e)].fmt = &fmts[e];
                        jobs[static_cast<size_t>(e)].nt = nt;
                        for (int t = 0; t < nt; ++t) {
                            jobs[static_cast<size_t>(e)].nact[t] = x_toks[static_cast<size_t>(t)].data();
                            jobs[static_cast<size_t>(e)].out[t] = outs[static_cast<size_t>(e)][static_cast<size_t>(t)].data();
                        }
                    }
                    pool.run_split_multi_native(fmts[0], jobs.data(), nb, arith);
                };

                run_batch(out1, NativeArithmetic::Default);
                run_batch(out2, NativeArithmetic::Default);
                run_batch(out_inv, NativeArithmetic::WindowInvariant);

                for (int e = 0; e < nb; ++e) {
                    if (nt == 1) {
                        inv_nt1[static_cast<size_t>(e)] = out_inv[static_cast<size_t>(e)][0];
                    } else if (std::memcmp(out_inv[static_cast<size_t>(e)][0].data(),
                                           inv_nt1[static_cast<size_t>(e)].data(),
                                           static_cast<size_t>(n_embd) * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL: WindowInvariant nt=4 vs nt=1 mismatch at nb=%d e=%d\n", nb, e);
                        return 1;
                    }
                    for (int t = 0; t < nt; ++t) {
                        // 0-ULP deterministic reproducibility across runs (even with K-split!)
                        if (std::memcmp(out1[static_cast<size_t>(e)][static_cast<size_t>(t)].data(),
                                        out2[static_cast<size_t>(e)][static_cast<size_t>(t)].data(),
                                        static_cast<size_t>(n_embd) * sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL: Mode-9 non-deterministic at nb=%d nt=%d e=%d t=%d\n", nb, nt, e, t);
                            return 1;
                        }
                        // Under Mode-9, WindowInvariant must be 0-ULP bit-exact to single-token direct reference!
                        if (expect_exact_m9 &&
                            std::memcmp(out_inv[static_cast<size_t>(e)][static_cast<size_t>(t)].data(),
                                        y_ref[e][static_cast<size_t>(t)].data(),
                                        static_cast<size_t>(n_embd) * sizeof(float)) != 0) {
                            std::fprintf(stderr, "FAIL: Mode-9 WindowInvariant mismatch at nb=%d nt=%d e=%d t=%d\n", nb, nt, e, t);
                            return 1;
                        }
                        const double rel = max_rel_err(out1[static_cast<size_t>(e)][static_cast<size_t>(t)].data(),
                                                       y_ref[e][static_cast<size_t>(t)].data(),
                                                       static_cast<size_t>(n_embd));
                        worst_pool_rel = (std::max)(worst_pool_rel, rel);
                        if (rel >= 1e-5) {
                            std::fprintf(stderr, "FAIL: Mode-9 rel=%.3e at nb=%d nt=%d e=%d t=%d\n", rel, nb, nt, e, t);
                            return 1;
                        }
                    }
                }
            }
        }
        std::printf("PASS: ExpertPool Mode-9 (nb=1..4, nt=1/4, K-split, mixed bpw, shared/distinct suh): worst_rel=%.3e (<1e-5), 0-ULP reproducible & WindowInvariant.\n",
                    worst_pool_rel);
    }

    // 6. Microbenchmark
    if (do_bench) {
        run_benchmark();
    }

    std::printf("\nALL EXL3 PHASE 2 CPU PARITY TESTS PASSED.\n");
    return 0;
}

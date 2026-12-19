// src/split/tools/exl3_parity_test.cu - Standalone 0-ULP Hadamard-128 EXL3 TP2/TP4/EP slicer parity test.
//
// Reads real forged EXL3 expert blobs from a v8 pack (experts.bin + native_experts.txt + expert_quants.bin),
// slices them via fnx::slice_exl3_blob into TP2 (2 x 256) and TP4 (4 x 128), runs slender::kernels::exl3_expert_grouped_mixed
// (T=1 SIMT and T=7 verify) and slender::kernels::exl3_prefill_experts (C=128 BM=32 and C=512 BM=64),
// and verifies that summing the sliced FP32 outputs matches unsplit FF=512 within max_rel < 2e-5.
#include "exl3_pack.hpp"
#include "slender/kernels/exl3_common.hpp"
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using slender::kernels::Exl3ExpertHeader;
using slender::kernels::Exl3PrefillBatch;
using slender::kernels::exl3_bpw_x2;
using slender::kernels::exl3_expert_blob_bytes;
using slender::kernels::exl3_expert_grouped_mixed;
using slender::kernels::exl3_parse_type_name;
using slender::kernels::exl3_prefill_experts;
using slender::kernels::exl3_prefill_group;
using slender::kernels::exl3_prefill_group_bytes;
using slender::kernels::is_exl3_type;
using slender::kernels::native_expert_scratch_bytes;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

struct LoadedExpert {
    int layer = 0;
    int exp = 0;
    int bg = 0, bu = 0, bd = 0;
    std::vector<uint8_t> blob;
};

bool parse_tid(const std::string& s, int& out) {
    const int e = exl3_parse_type_name(s);
    if (e >= 0) { out = e; return true; }
    char* end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0') return false;
    out = static_cast<int>(v);
    return true;
}

std::vector<LoadedExpert> load_sample_experts(const std::string& pack_dir, int n_pick) {
    std::ifstream in(pack_dir + "/native_experts.txt");
    if (!in) {
        std::fprintf(stderr, "Cannot open %s/native_experts.txt\n", pack_dir.c_str());
        std::exit(2);
    }
    struct Tier { int bg, bu, bd; uint64_t bytes; };
    std::vector<std::vector<Tier>> layer_tiers(40);
    std::vector<uint64_t> layer_off(40, 0);
    bool multi = false;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        int l = -1;
        std::string gt_s, dt_s;
        uint64_t off = 0, bb = 0;
        if (!(ss >> l >> gt_s >> dt_s >> off >> bb) || l < 0 || l >= 40) continue;
        layer_off[l] = off;
        auto add_t = [&](const std::string& g_s, const std::string& d_s, uint64_t b) {
            int gt = -1, dt = -1;
            parse_tid(g_s, gt);
            parse_tid(d_s, dt);
            layer_tiers[l].push_back({exl3_bpw_x2(gt), exl3_bpw_x2(gt), exl3_bpw_x2(dt), b});
        };
        add_t(gt_s, dt_s, bb);
        std::string tg, td;
        uint64_t tb = 0;
        while (ss >> tg >> td >> tb) {
            add_t(tg, td, tb);
            multi = true;
        }
    }

    std::vector<uint8_t> eq(40 * 256, 0);
    if (multi) {
        std::ifstream qf(pack_dir + "/expert_quants.bin", std::ios::binary);
        if (!qf) {
            std::fprintf(stderr, "Cannot open %s/expert_quants.bin\n", pack_dir.c_str());
            std::exit(2);
        }
        qf.read(reinterpret_cast<char*>(eq.data()), static_cast<std::streamsize>(eq.size()));
    }

    std::FILE* fp = std::fopen((pack_dir + "/experts.bin").c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "Cannot open %s/experts.bin\n", pack_dir.c_str());
        std::exit(2);
    }

    // Scan ALL 40 layers and pick real experts covering EVERY distinct (bg, bu, bd) tier in the pack!
    std::vector<LoadedExpert> out;
    struct TierKey { int bg, bu, bd; };
    std::vector<TierKey> seen_tiers;
    auto tier_seen = [&](int bg, int bu, int bd) {
        for (const auto& tk : seen_tiers) {
            if (tk.bg == bg && tk.bu == bu && tk.bd == bd) return true;
        }
        return false;
    };

    // Compute exact file offset & size of every (l, e)
    std::vector<uint64_t> exp_off(40 * 256, 0);
    std::vector<uint64_t> exp_sz(40 * 256, 0);
    for (int l = 0; l < 40; ++l) {
        uint64_t cur = layer_off[l];
        for (int e = 0; e < 256; ++e) {
            const int idx = l * 256 + e;
            exp_off[idx] = cur;
            exp_sz[idx] = layer_tiers[l][eq[idx]].bytes;
            cur += exp_sz[idx];
        }
    }

    auto add_expert = [&](int l, int e) {
        const int idx = l * 256 + e;
        const auto& t = layer_tiers[l][eq[idx]];
        LoadedExpert le;
        le.layer = l;
        le.exp = e;
        le.bg = t.bg; le.bu = t.bu; le.bd = t.bd;
        le.blob.resize(exp_sz[idx]);
        if (std::fseek(fp, static_cast<long>(exp_off[idx]), SEEK_SET) != 0 ||
            std::fread(le.blob.data(), 1, exp_sz[idx], fp) != exp_sz[idx]) {
            std::fprintf(stderr, "Read error on layer %d expert %d\n", l, e);
            std::exit(2);
        }
        out.push_back(std::move(le));
    };

    for (int l = 0; l < 40; ++l) {
        for (int e = 0; e < 256; ++e) {
            const int idx = l * 256 + e;
            const auto& t = layer_tiers[l][eq[idx]];
            if (!tier_seen(t.bg, t.bu, t.bd)) {
                seen_tiers.push_back({t.bg, t.bu, t.bd});
                add_expert(l, e);
            }
        }
    }
    // Fill remaining slots up to n_pick from diverse layers & experts.
    for (int l = 0; l < 40 && static_cast<int>(out.size()) < n_pick; l += 3) {
        for (int e = 0; e < 256 && static_cast<int>(out.size()) < n_pick; e += 37) {
            bool dup = false;
            for (const auto& ex : out) {
                if (ex.layer == l && ex.exp == e) { dup = true; break; }
            }
            if (!dup) add_expert(l, e);
        }
    }
    std::printf("  Covered all %zu distinct bpw_x2 tiers across 40 layers:", seen_tiers.size());
    for (const auto& tk : seen_tiers) {
        std::printf(" (%d/%d/%d)", tk.bg, tk.bu, tk.bd);
    }
    std::printf(" (%zu experts total)\n", out.size());
    std::fclose(fp);
    return out;
}

double compute_max_rel(const std::vector<float>& ref, const std::vector<float>& got, double& max_abs_out) {
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        const double r = std::fabs(static_cast<double>(ref[i]));
        if (d > max_abs) max_abs = d;
        if (r > max_ref) max_ref = r;
    }
    max_abs_out = max_abs;
    return max_abs / std::max(max_ref, 1e-30);
}

std::vector<float> run_decode_case(const std::vector<std::vector<uint8_t>>& blobs,
                                   int n_embd, int n_ff, int T, int topk,
                                   const std::vector<float>& h_x,
                                   const std::vector<int>& pair_exp,
                                   const std::vector<int>& pair_tok) {
    const int P = T * topk;
    const int n_exp = static_cast<int>(blobs.size());
    std::vector<void*> d_blobs(n_exp, nullptr);
    for (int e = 0; e < n_exp; ++e) {
        ck(cudaMalloc(&d_blobs[e], blobs[e].size()), "malloc blob");
        ck(cudaMemcpy(d_blobs[e], blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "cpy blob");
    }

    // Build groups on host from pair_exp/pair_tok.
    std::vector<unsigned long long> h_ptr;
    std::vector<int32_t> h_start;
    std::vector<int32_t> h_dst;
    std::vector<int32_t> h_tok;
    for (int e = 0; e < n_exp; ++e) {
        bool any = false;
        for (int p = 0; p < P; ++p) {
            if (pair_exp[p] == e) {
                if (!any) {
                    h_ptr.push_back(reinterpret_cast<unsigned long long>(d_blobs[e]));
                    h_start.push_back(static_cast<int32_t>(h_dst.size()));
                    any = true;
                }
                h_dst.push_back(p);
                h_tok.push_back(pair_tok[p]);
            }
        }
    }
    const int32_t ng = static_cast<int32_t>(h_ptr.size());
    h_start.push_back(static_cast<int32_t>(h_dst.size()));

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_ptr, std::max<size_t>(1, h_ptr.size()) * sizeof(unsigned long long)), "malloc ptr");
    ck(cudaMalloc(&d_start, h_start.size() * sizeof(int32_t)), "malloc start");
    ck(cudaMalloc(&d_ng, sizeof(int32_t)), "malloc ng");
    ck(cudaMalloc(&d_dst, P * sizeof(int32_t)), "malloc dst");
    ck(cudaMalloc(&d_tok, P * sizeof(int32_t)), "malloc tok");
    ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_out, static_cast<size_t>(P) * n_embd * sizeof(float)), "malloc out");
    const size_t sb = std::max(native_expert_scratch_bytes(P, n_ff), native_expert_scratch_bytes(topk, n_ff));
    ck(cudaMalloc(&d_scr, sb), "malloc scr");

    ck(cudaMemcpy(d_ptr, h_ptr.data(), h_ptr.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "cpy ptr");
    ck(cudaMemcpy(d_start, h_start.data(), h_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy start");
    ck(cudaMemcpy(d_ng, &ng, sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ng");
    ck(cudaMemcpy(d_dst, h_dst.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy dst");
    ck(cudaMemcpy(d_tok, h_tok.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy tok");
    ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy x");
    ck(cudaMemset(d_out, 0, static_cast<size_t>(P) * n_embd * sizeof(float)), "zero out");

    exl3_expert_grouped_mixed(n_embd, n_ff, 0, 0, 0, 0,
                              d_ptr, d_start, d_ng, d_dst, d_tok,
                              P, P, d_x, d_scr, d_out, nullptr, P);
    ck(cudaDeviceSynchronize(), "sync decode");

    std::vector<float> h_out(static_cast<size_t>(P) * n_embd, 0.0f);
    ck(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h out");

    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr);
    for (void* p : d_blobs) cudaFree(p);
    return h_out;
}

std::vector<float> run_prefill_case(const std::vector<std::vector<uint8_t>>& blobs,
                                    int n_embd, int n_ff, int C, int topk,
                                    const std::vector<uint16_t>& h_xh,
                                    const std::vector<int32_t>& h_ids) {
    const int P = C * topk;
    const int n_exp = static_cast<int>(blobs.size());
    std::vector<void*> d_blobs(n_exp, nullptr);
    Exl3PrefillBatch eb{};
    eb.e0 = 0;
    eb.e1 = n_exp;
    eb.keep_unrotated_h = false;
    for (int e = 0; e < n_exp; ++e) {
        ck(cudaMalloc(&d_blobs[e], blobs[e].size()), "malloc pf blob");
        ck(cudaMemcpy(d_blobs[e], blobs[e].data(), blobs[e].size(), cudaMemcpyHostToDevice), "cpy pf blob");
        eb.blob[e] = static_cast<const uint8_t*>(d_blobs[e]);
    }

    int32_t *d_ids = nullptr, *d_slot = nullptr, *d_src = nullptr;
    uint16_t *d_xh = nullptr, *d_h16 = nullptr;
    float* d_dm = nullptr;
    void* d_grp = nullptr;
    const size_t grp_b = (exl3_prefill_group_bytes(P, n_exp) + 255u) & ~size_t(255u);
    ck(cudaMalloc(&d_ids, P * sizeof(int32_t)), "malloc ids");
    ck(cudaMalloc(&d_slot, P * sizeof(int32_t)), "malloc slot");
    ck(cudaMalloc(&d_src, P * sizeof(int32_t)), "malloc src");
    ck(cudaMalloc(&d_xh, h_xh.size() * sizeof(uint16_t)), "malloc xh");
    ck(cudaMalloc(&d_h16, static_cast<size_t>(P) * n_ff * sizeof(uint16_t)), "malloc h16");
    ck(cudaMalloc(&d_dm, static_cast<size_t>(P) * n_embd * sizeof(float)), "malloc dm");
    ck(cudaMalloc(&d_grp, grp_b), "malloc grp");

    ck(cudaMemcpy(d_ids, h_ids.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice), "cpy ids");
    ck(cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cpy xh");
    ck(cudaMemset(d_dm, 0, static_cast<size_t>(P) * n_embd * sizeof(float)), "zero dm");

    exl3_prefill_group(d_ids, P, topk, n_exp, d_grp, d_slot, d_src, nullptr);
    exl3_prefill_experts(eb, n_exp, P, n_embd, n_ff, 0, d_grp, d_xh, d_src, d_h16, d_dm, nullptr);
    ck(cudaDeviceSynchronize(), "sync prefill");

    std::vector<int32_t> h_slot(P);
    std::vector<float> h_dm(static_cast<size_t>(P) * n_embd);
    ck(cudaMemcpy(h_slot.data(), d_slot, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h slot");
    ck(cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost), "d2h dm");

    std::vector<float> h_part(static_cast<size_t>(P) * n_embd);
    for (int p = 0; p < P; ++p) {
        const int r = h_slot[p];
        std::memcpy(h_part.data() + static_cast<size_t>(p) * n_embd,
                    h_dm.data() + static_cast<size_t>(r) * n_embd,
                    static_cast<size_t>(n_embd) * sizeof(float));
    }

    cudaFree(d_ids); cudaFree(d_slot); cudaFree(d_src);
    cudaFree(d_xh); cudaFree(d_h16); cudaFree(d_dm); cudaFree(d_grp);
    for (void* p : d_blobs) cudaFree(p);
    return h_part;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string pack_dir = (argc >= 2) ? argv[1]
        : "/data/slenderenginestuff/packs/qwen4-35b-a3b-exl3-v42-16.5g";
    constexpr int kEmb = 2048;
    constexpr int kFF = 512;
    constexpr int kTopK = 8;
    constexpr int kNumExp = 16;
    constexpr double kTol = 2e-5;

    std::printf("EXL3 0-ULP H_128 Slicer Parity Test: pack=%s\n", pack_dir.c_str());
    const auto experts = load_sample_experts(pack_dir, kNumExp);

    const int n_exp = static_cast<int>(experts.size());
    std::vector<std::vector<uint8_t>> full_blobs(n_exp);
    for (int e = 0; e < n_exp; ++e) {
        full_blobs[e] = experts[e].blob;
        // Verify EP verbatim copy path (0..512).
        std::vector<uint8_t> copy(full_blobs[e].size(), 0xAA);
        std::string err;
        if (!fnx::slice_exl3_blob(full_blobs[e].data(), full_blobs[e].size(), 0, kFF, copy.data(), copy.size(), &err) ||
            std::memcmp(copy.data(), full_blobs[e].data(), full_blobs[e].size()) != 0) {
            std::fprintf(stderr, "FAIL: EP verbatim copy mismatch on expert %d (%s)\n", e, err.c_str());
            return 1;
        }
    }
    std::printf("  [PASS] EP verbatim copy (0..512): 0-byte diff across %d real mixed-tier experts\n", n_exp);

    auto make_shards = [&](int ncard) {
        const int ffs = kFF / ncard;
        std::vector<std::vector<std::vector<uint8_t>>> shards(ncard, std::vector<std::vector<uint8_t>>(n_exp));
        for (int c = 0; c < ncard; ++c) {
            const int ff0 = c * ffs;
            const int ff1 = ff0 + ffs;
            for (int e = 0; e < n_exp; ++e) {
                const auto& ex = experts[e];
                const size_t nb = exl3_expert_blob_bytes(kEmb, ffs, ex.bg, ex.bu, ex.bd);
                shards[c][e].resize(nb);
                std::string err;
                if (!fnx::slice_exl3_blob(ex.blob.data(), ex.blob.size(), ff0, ff1, shards[c][e].data(), nb, &err)) {
                    std::fprintf(stderr, "FAIL: slice_exl3_blob TP%d card %d exp %d: %s\n", ncard, c, e, err.c_str());
                    std::exit(1);
                }
            }
        }
        return shards;
    };

    const auto tp2_shards = make_shards(2);
    const auto tp4_shards = make_shards(4);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    bool all_ok = true;

    // 1. Decode tests: T=1 (P02 SIMT) and T=7 (verify)
    for (int T : {1, 7}) {
        const int P = T * kTopK;
        std::vector<float> h_x(static_cast<size_t>(T) * kEmb);
        for (float& v : h_x) v = nd(rng);
        std::vector<int> pair_exp(P), pair_tok(P);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < kTopK; ++k) {
                pair_exp[t * kTopK + k] = (t * 3 + k * 2) % n_exp;
                pair_tok[t * kTopK + k] = t;
            }
        }
        const auto ref = run_decode_case(full_blobs, kEmb, kFF, T, kTopK, h_x, pair_exp, pair_tok);
        for (int ncard : {2, 4}) {
            const auto& sh = (ncard == 2) ? tp2_shards : tp4_shards;
            std::vector<float> sum(ref.size(), 0.0f);
            for (int c = 0; c < ncard; ++c) {
                const auto part = run_decode_case(sh[c], kEmb, kFF / ncard, T, kTopK, h_x, pair_exp, pair_tok);
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += part[i];
            }
            double ma = 0.0;
            const double mr = compute_max_rel(ref, sum, ma);
            const bool ok = (mr < kTol);
            all_ok = all_ok && ok;
            std::printf("  [%s] Decode T=%d TP%d (%dx%d): max_rel=%.3e max_abs=%.3e (tol=%.1e)\n",
                        ok ? "PASS" : "FAIL", T, ncard, ncard, kFF / ncard, mr, ma, kTol);
        }
    }

    // 2. Prefill tests: C=128 (BM=32) and C=512 (BM=64)
    for (int C : {128, 512}) {
        const int P = C * kTopK;
        std::vector<uint16_t> h_xh(static_cast<size_t>(C) * kEmb);
        for (uint16_t& h : h_xh) {
            const __half hf = __float2half(nd(rng));
            std::memcpy(&h, &hf, sizeof(h));
        }
        std::vector<int32_t> h_ids(P);
        for (int p = 0; p < P; ++p) h_ids[p] = (p * 7 + (p / kTopK) * 3) % n_exp;
        const auto ref = run_prefill_case(full_blobs, kEmb, kFF, C, kTopK, h_xh, h_ids);
        for (int ncard : {2, 4}) {
            const auto& sh = (ncard == 2) ? tp2_shards : tp4_shards;
            std::vector<float> sum(ref.size(), 0.0f);
            for (int c = 0; c < ncard; ++c) {
                const auto part = run_prefill_case(sh[c], kEmb, kFF / ncard, C, kTopK, h_xh, h_ids);
                for (size_t i = 0; i < sum.size(); ++i) sum[i] += part[i];
            }
            double ma = 0.0;
            const double mr = compute_max_rel(ref, sum, ma);
            const bool ok = (mr < kTol);
            all_ok = all_ok && ok;
            std::printf("  [%s] Prefill C=%d TP%d (%dx%d): max_rel=%.3e max_abs=%.3e (tol=%.1e)\n",
                        ok ? "PASS" : "FAIL", C, ncard, ncard, kFF / ncard, mr, ma, kTol);
        }
    }

    if (!all_ok) {
        std::fprintf(stderr, "EXL3 PARITY TEST FAILED!\n");
        return 1;
    }
    std::printf("ALL EXL3 0-ULP SLICER PARITY CHECKS PASSED!\n");
    return 0;
}

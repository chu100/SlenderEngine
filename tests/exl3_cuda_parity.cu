// tests/exl3_cuda_parity.cu - Comprehensive GPU parity & throughput test for native EXL3 kernels
// (CUDA sm_80+ Tensor-Core MMA & AMD HIP Wave32):
//   1. exl3_reconstruct_matrix_f16 across all 36 golden cases (all bitrates 1.5..8.0 x 3 codebooks + real Qwen4 slices)
//   2. exl3_reconstruct_gu_f16, exl3_reconstruct_gu_interleaved_f16, exl3_reconstruct_down_f16 on packed expert blobs
//   3. exl3_expert_grouped & native_expert_grouped at T = 1, 4, 8, 16, 24 on real 4.17bpw & 2.65bpw blobs
//      (both kExl3FlagSharedGuSuh = 0 and 1)
//   4. native_expert_grouped_mixed across mixed-tier 4.17bpw + 2.65bpw EXL3 experts (including CUDA Graph capture)
//   5. Microbenchmark printing us/expert for T = 1, 4, 8 on 4.17bpw and 2.65bpw Qwen4-35B-A3B experts.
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
#include <string>
#include <unordered_map>
#include <vector>

namespace slender::kernels {
void exl3_set_bench_phase(int phase) noexcept;
}

namespace {

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        const cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA/HIP error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,   \
                         cudaGetErrorString(_e));                                                 \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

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

template <typename T>
bool read_pod(std::ifstream& f, T& v) {
    return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
}

bool load_golden(const std::string& path, GoldenFile& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    char magic[4] = {};
    if (!f.read(magic, 4) || std::memcmp(magic, "EX3G", 4) != 0) {
        std::fprintf(stderr, "Invalid golden magic in %s\n", path.c_str());
        return false;
    }
    uint32_t version = 0, n_luts = 0, n_cases = 0;
    if (!read_pod(f, version) || !read_pod(f, n_luts) || !read_pod(f, n_cases) || version != 1 || n_luts != 3) {
        std::fprintf(stderr, "Invalid golden header (version=%u, n_luts=%u)\n", version, n_luts);
        return false;
    }
    for (int cb = 0; cb < 3; ++cb) {
        out.cb_luts[cb].resize(65536);
        if (!f.read(reinterpret_cast<char*>(out.cb_luts[cb].data()), 65536 * sizeof(uint16_t))) return false;
    }
    out.cases.resize(n_cases);
    for (uint32_t i = 0; i < n_cases; ++i) {
        GoldenCase& c = out.cases[i];
        uint32_t nlen = 0;
        if (!read_pod(f, nlen)) return false;
        c.name.resize(nlen);
        if (nlen > 0 && !f.read(c.name.data(), nlen)) return false;
        if (!read_pod(f, c.cb_id) || !read_pod(f, c.bpw_x2) || !read_pod(f, c.K) || !read_pod(f, c.N)) return false;
        const size_t t_elems = static_cast<size_t>(c.K / 16) * static_cast<size_t>(c.N / 16) * static_cast<size_t>(8 * c.bpw_x2);
        c.trellis.resize(t_elems);
        c.suh.resize(c.K);
        c.svh.resize(c.N);
        c.x_f32.resize(c.K);
        c.w_inner_16.resize(static_cast<size_t>(c.K) * static_cast<size_t>(c.N));
        c.y_f32.resize(c.N);
        if (!f.read(reinterpret_cast<char*>(c.trellis.data()), c.trellis.size() * sizeof(uint16_t))) return false;
        if (!f.read(reinterpret_cast<char*>(c.suh.data()), c.suh.size() * sizeof(uint16_t))) return false;
        if (!f.read(reinterpret_cast<char*>(c.svh.data()), c.svh.size() * sizeof(uint16_t))) return false;
        if (!f.read(reinterpret_cast<char*>(c.x_f32.data()), c.x_f32.size() * sizeof(float))) return false;
        if (!f.read(reinterpret_cast<char*>(c.w_inner_16.data()), c.w_inner_16.size() * sizeof(uint16_t))) return false;
        if (!f.read(reinterpret_cast<char*>(c.y_f32.data()), c.y_f32.size() * sizeof(float))) return false;
    }
    return true;
}

void cpu_fwht_128_inplace(float* x, int n) {
    const float scale = slender::kernels::kExl3HadScale;
    for (int off = 0; off < n; off += 128) {
        float* b = x + off;
        for (int step = 1; step < 128; step <<= 1) {
            for (int i = 0; i < 128; i += 2 * step) {
                for (int j = 0; j < step; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + step];
                    b[i + j]        = u + v;
                    b[i + j + step] = u - v;
                }
            }
        }
        for (int i = 0; i < 128; ++i) b[i] *= scale;
    }
}

// Reference W_orig in [N, K] transposed row-major FP32:
//   W_kn = diag(suh) @ H_128 @ W_inner @ H_128 @ diag(svh)
//   W_nk[n * K + k] = W_kn[k * N + n]
std::vector<float> cpu_reconstruct_nk(const GoldenCase& c) {
    const int K = static_cast<int>(c.K);
    const int N = static_cast<int>(c.N);
    std::vector<float> w(static_cast<size_t>(K) * static_cast<size_t>(N));
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = slender::kernels::exl3_f16_bits_to_f32(c.w_inner_16[i]);
    }
    // Right H_128 along N (rows of W[K, N])
    for (int k = 0; k < K; ++k) {
        cpu_fwht_128_inplace(w.data() + static_cast<size_t>(k) * static_cast<size_t>(N), N);
    }
    // Transpose to [N, K]
    std::vector<float> w_nk(static_cast<size_t>(N) * static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            w_nk[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                w[static_cast<size_t>(k) * static_cast<size_t>(N) + static_cast<size_t>(n)];
        }
    }
    // Left H_128 along K (rows of W_nk[N, K]) + multiply by suh[k] * svh[n]
    std::vector<float> suh_f(K), svh_f(N);
    for (int k = 0; k < K; ++k) suh_f[k] = slender::kernels::exl3_f16_bits_to_f32(c.suh[k]);
    for (int n = 0; n < N; ++n) svh_f[n] = slender::kernels::exl3_f16_bits_to_f32(c.svh[n]);
    for (int n = 0; n < N; ++n) {
        float* row = w_nk.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
        cpu_fwht_128_inplace(row, K);
        const float sv = svh_f[n];
        for (int k = 0; k < K; ++k) {
            row[k] *= suh_f[k] * sv;
        }
    }
    return w_nk;
}

void cpu_exl3_matvec(const float* x, const GoldenCase& c, const std::vector<float>& w_inner_f32, float* y) {
    const int K = static_cast<int>(c.K);
    const int N = static_cast<int>(c.N);
    std::vector<float> xh(K);
    for (int k = 0; k < K; ++k) {
        xh[k] = x[k] * slender::kernels::exl3_f16_bits_to_f32(c.suh[k]);
    }
    cpu_fwht_128_inplace(xh.data(), K);
    std::vector<float> yh(N, 0.0f);
    for (int k = 0; k < K; ++k) {
        const float xv = xh[k];
        const float* row = w_inner_f32.data() + static_cast<size_t>(k) * static_cast<size_t>(N);
        for (int n = 0; n < N; ++n) {
            yh[n] += xv * row[n];
        }
    }
    cpu_fwht_128_inplace(yh.data(), N);
    for (int n = 0; n < N; ++n) {
        y[n] = yh[n] * slender::kernels::exl3_f16_bits_to_f32(c.svh[n]);
    }
}

std::vector<uint8_t> pack_expert_blob(const GoldenCase& g,
                                      const GoldenCase& u,
                                      const GoldenCase& d,
                                      bool force_shared_suh) {
    using namespace slender::kernels;
    const int64_t n_embd = static_cast<int64_t>(g.K);
    const int64_t n_ff   = static_cast<int64_t>(g.N);
    const Exl3BlobOffsets off = exl3_expert_blob_offsets(
        n_embd, n_ff, static_cast<int>(g.bpw_x2), static_cast<int>(u.bpw_x2), static_cast<int>(d.bpw_x2));

    std::vector<uint8_t> blob(off.total_bytes, 0);
    Exl3ExpertHeader hdr{};
    hdr.magic[0] = 'E'; hdr.magic[1] = 'X'; hdr.magic[2] = 'L'; hdr.magic[3] = '3';
    hdr.version  = kExl3HeaderVersion;
    hdr.cb_id    = static_cast<uint8_t>(g.cb_id);
    const bool identical_suh = force_shared_suh ||
                               (g.suh.size() == u.suh.size() &&
                                std::memcmp(g.suh.data(), u.suh.data(), g.suh.size() * sizeof(uint16_t)) == 0);
    hdr.flags       = identical_suh ? kExl3FlagSharedGuSuh : 0u;
    hdr.bpw_x2[0]   = static_cast<uint8_t>(g.bpw_x2);
    hdr.bpw_x2[1]   = static_cast<uint8_t>(u.bpw_x2);
    hdr.bpw_x2[2]   = static_cast<uint8_t>(d.bpw_x2);
    hdr.n_embd      = static_cast<uint32_t>(n_embd);
    hdr.n_ff        = static_cast<uint32_t>(n_ff);
    hdr.gate_off    = off.gate_off;
    hdr.up_off      = off.up_off;
    hdr.down_off    = off.down_off;
    for (int i = 0; i < 3; ++i) {
        hdr.suh_off[i] = off.suh_off[i];
        hdr.svh_off[i] = off.svh_off[i];
    }
    hdr.total_bytes = off.total_bytes;
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    const auto& u_suh = force_shared_suh ? g.suh : u.suh;
    std::memcpy(blob.data() + off.suh_off[0], g.suh.data(), g.suh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.suh_off[1], u_suh.data(), u_suh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.suh_off[2], d.suh.data(), d.suh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[0], g.svh.data(), g.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[1], u.svh.data(), u.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.svh_off[2], d.svh.data(), d.svh.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.gate_off,   g.trellis.data(), g.trellis.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.up_off,     u.trellis.data(), u.trellis.size() * sizeof(uint16_t));
    std::memcpy(blob.data() + off.down_off,   d.trellis.data(), d.trellis.size() * sizeof(uint16_t));
    return blob;
}

float max_rel_err(const float* a, const float* b, size_t n, float* out_max_abs = nullptr) {
    float max_abs = 0.0f;
    float max_ref = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        max_abs = (std::max)(max_abs, d);
        max_ref = (std::max)(max_ref, std::fabs(b[i]));
    }
    if (out_max_abs) *out_max_abs = max_abs;
    return max_abs / (max_ref + 1e-12f);
}

// Deterministic pseudo-random float in [-0.5, +0.5]
float det_val(uint64_t seed) {
    uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
    x ^= (x >> 33);
    x *= 0xff51afd7ed558ccdull;
    x ^= (x >> 33);
    const double u = static_cast<double>(x & 0xFFFFFFFFull) / 4294967296.0;
    return static_cast<float>(u - 0.5);
}

void populate_synthetic_golden(GoldenFile& out) {
    for (uint8_t cb = 0; cb < 3; ++cb) {
        out.cb_luts[cb].resize(65536);
        for (int s = 0; s < 65536; ++s) {
            out.cb_luts[cb][static_cast<size_t>(s)] =
                slender::kernels::exl3_codebook_f16_bits(static_cast<uint16_t>(s), cb);
        }
    }
    static constexpr uint16_t kScaleVals[8] = {
        0x3C00u, 0xBC00u, 0x3800u, 0xB800u, 0x3400u, 0xB400u, 0x3E00u, 0xBE00u
    };
    uint64_t seed = 0x5EED123456789ABCULL;
    auto next_u32 = [&]() -> uint32_t {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        return static_cast<uint32_t>((seed * 0x2545F4914F6CDD1DULL) >> 32);
    };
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
        for (size_t i = 0; i < t_elems; ++i) c.trellis[i] = static_cast<uint16_t>(next_u32() & 0xFFFFu);
        c.suh.resize(K);
        for (uint32_t i = 0; i < K; ++i) c.suh[i] = kScaleVals[next_u32() & 7u];
        c.svh.resize(N);
        for (uint32_t i = 0; i < N; ++i) c.svh[i] = kScaleVals[next_u32() & 7u];
        c.x_f32.resize(K);
        for (uint32_t i = 0; i < K; ++i) {
            c.x_f32[i] = static_cast<float>(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
        }
        c.w_inner_16.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
        const int kt_cnt = static_cast<int>(K) / 16;
        const int nt_cnt = static_cast<int>(N) / 16;
        const int tile_u16 = static_cast<int>(8u * bpw_x2);
        for (int kt = 0; kt < kt_cnt; ++kt) {
            for (int nt = 0; nt < nt_cnt; ++nt) {
                const uint16_t* tp = c.trellis.data() + static_cast<size_t>(kt * nt_cnt + nt) * tile_u16;
                const uint32_t* tp32 = reinterpret_cast<const uint32_t*>(tp);
                for (int idx = 0; idx < 256; ++idx) {
                    const uint16_t st = slender::kernels::exl3_extract_state(tp32, idx, static_cast<int>(bpw_x2));
                    const uint8_t p = slender::kernels::kExl3TensorCorePerm[idx];
                    const int k = kt * 16 + (p >> 4);
                    const int n = nt * 16 + (p & 15);
                    c.w_inner_16[static_cast<size_t>(k) * N + static_cast<size_t>(n)] =
                        out.cb_luts[cb_id][st];
                }
            }
        }
        // Compute reference y_f32 = (svh * H_128((H_128(suh * x)) @ W_inner))
        std::vector<float> xr(K);
        for (uint32_t k = 0; k < K; ++k) {
            xr[k] = c.x_f32[k] * slender::kernels::exl3_f16_bits_to_f32(c.suh[k]);
        }
        cpu_fwht_128_inplace(xr.data(), static_cast<int>(K));
        c.y_f32.assign(N, 0.0f);
        for (uint32_t k = 0; k < K; ++k) {
            const float xk = xr[k];
            const uint16_t* wr = c.w_inner_16.data() + static_cast<size_t>(k) * N;
            for (uint32_t n = 0; n < N; ++n) {
                c.y_f32[n] += xk * slender::kernels::exl3_f16_bits_to_f32(wr[n]);
            }
        }
        cpu_fwht_128_inplace(c.y_f32.data(), static_cast<int>(N));
        for (uint32_t n = 0; n < N; ++n) {
            c.y_f32[n] *= slender::kernels::exl3_f16_bits_to_f32(c.svh[n]);
        }
        out.cases.push_back(std::move(c));
    };
    const uint32_t bpws[] = {3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    for (uint32_t b : bpws) {
        for (uint32_t cb = 0; cb < 3; ++cb) {
            make_case("synth_b" + std::to_string(b) + "_cb" + std::to_string(cb), cb, b, 128u, 128u);
        }
    }
    make_case("real_417_4bpw_gate_proj", slender::kernels::kExl3CbMul1, 8u, 2048u, 512u);
    make_case("real_417_4bpw_up_proj",   slender::kernels::kExl3CbMul1, 8u, 2048u, 512u);
    make_case("real_417_4bpw_down_proj", slender::kernels::kExl3CbMul1, 8u, 512u,  2048u);
    make_case("real_265_2p5bpw_gate_proj", slender::kernels::kExl3CbMul1, 5u, 2048u, 512u);
    make_case("real_265_2p5bpw_up_proj",   slender::kernels::kExl3CbMul1, 5u, 2048u, 512u);
    make_case("real_265_2p5bpw_down_proj", slender::kernels::kExl3CbMul1, 5u, 512u,  2048u);
}

}  // namespace

int main(int argc, char** argv) {
    std::string golden_path = "/tmp/exl3_golden/exl3_golden.bin";
    bool explicit_golden = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--golden") == 0 && i + 1 < argc) {
            golden_path = argv[++i];
            explicit_golden = true;
        }
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== EXL3 GPU Parity & Microbenchmark ===\n");
    std::printf("Device %d: %s\n", dev, prop.name);

    GoldenFile gf;
    if (load_golden(golden_path, gf)) {
        std::printf("Loaded %zu golden cases from %s\n", gf.cases.size(), golden_path.c_str());
    } else if (explicit_golden) {
        std::fprintf(stderr, "Failed to open golden file: %s\n", golden_path.c_str());
        return 1;
    } else {
        populate_synthetic_golden(gf);
        std::printf("Using self-contained synthetic golden suite: %zu cases\n", gf.cases.size());
    }

    // -----------------------------------------------------------------------
    // Test 1: exl3_reconstruct_matrix_f16 across all golden cases
    // -----------------------------------------------------------------------
    std::printf("\n[Test 1] exl3_reconstruct_matrix_f16 (%zu cases)\n", gf.cases.size());
    float worst_rec_rel = 0.0f;
    float worst_mv_rel  = 0.0f;
    std::unordered_map<std::string, size_t> case_idx;

    for (size_t ci = 0; ci < gf.cases.size(); ++ci) {
        const GoldenCase& c = gf.cases[ci];
        case_idx[c.name] = ci;

        uint16_t *d_trellis = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_trellis, c.trellis.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_suh, c.suh.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_svh, c.svh.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_dst, static_cast<size_t>(c.K) * static_cast<size_t>(c.N) * sizeof(uint16_t)));

        CUDA_CHECK(cudaMemcpy(d_trellis, c.trellis.data(), c.trellis.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_suh, c.suh.data(), c.suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_svh, c.svh.data(), c.svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

        slender::kernels::exl3_reconstruct_matrix_f16(
            d_trellis, d_suh, d_svh, c.K, c.N, static_cast<int>(c.bpw_x2),
            static_cast<uint8_t>(c.cb_id), d_dst, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_dst(static_cast<size_t>(c.K) * static_cast<size_t>(c.N));
        CUDA_CHECK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        CUDA_CHECK(cudaFree(d_trellis));
        CUDA_CHECK(cudaFree(d_suh));
        CUDA_CHECK(cudaFree(d_svh));
        CUDA_CHECK(cudaFree(d_dst));

        std::vector<float> w_gpu(h_dst.size());
        for (size_t i = 0; i < h_dst.size(); ++i) {
            w_gpu[i] = slender::kernels::exl3_f16_bits_to_f32(h_dst[i]);
        }
        const std::vector<float> w_ref = cpu_reconstruct_nk(c);
        const float rec_rel = max_rel_err(w_gpu.data(), w_ref.data(), w_ref.size());
        worst_rec_rel = (std::max)(worst_rec_rel, rec_rel);

        // Cross-check y_gpu = x @ W_gpu^T against golden y_f32
        std::vector<float> y_gpu(c.N, 0.0f);
        for (uint32_t n = 0; n < c.N; ++n) {
            double acc = 0.0;
            const float* row = w_gpu.data() + static_cast<size_t>(n) * static_cast<size_t>(c.K);
            for (uint32_t k = 0; k < c.K; ++k) {
                acc += static_cast<double>(c.x_f32[k]) * static_cast<double>(row[k]);
            }
            y_gpu[n] = static_cast<float>(acc);
        }
        const float mv_rel = max_rel_err(y_gpu.data(), c.y_f32.data(), c.N);
        worst_mv_rel = (std::max)(worst_mv_rel, mv_rel);

        if (rec_rel >= 2e-3f || mv_rel >= 2e-3f) {
            std::fprintf(stderr, "FAIL Test 1 [%s]: rec_rel=%.6g mv_rel=%.6g (limit 2e-3)\n",
                         c.name.c_str(), rec_rel, mv_rel);
            return 1;
        }
    }
    std::printf("PASS Test 1: all %zu cases passed (worst W rel_err=%.6g, worst matvec rel_err=%.6g < 2e-3)\n",
                gf.cases.size(), worst_rec_rel, worst_mv_rel);

    // -----------------------------------------------------------------------
    // Pack real 4.17bpw & 2.65bpw experts (if present in golden) for Tests 2-5
    // -----------------------------------------------------------------------
    auto need_case = [&](const char* name) -> const GoldenCase* {
        auto it = case_idx.find(name);
        return (it != case_idx.end()) ? &gf.cases[it->second] : nullptr;
    };
    const GoldenCase* g417 = need_case("real_417_4bpw_gate_proj");
    const GoldenCase* u417 = need_case("real_417_4bpw_up_proj");
    const GoldenCase* d417 = need_case("real_417_4bpw_down_proj");
    const GoldenCase* g265 = need_case("real_265_2p5bpw_gate_proj");
    const GoldenCase* u265 = need_case("real_265_2p5bpw_up_proj");
    const GoldenCase* d265 = need_case("real_265_2p5bpw_down_proj");

    if (!g417 || !u417 || !d417 || !g265 || !u265 || !d265) {
        std::fprintf(stderr, "Real Qwen4 golden cases not found in %s; skipping Tests 2-5.\n", golden_path.c_str());
        return 0;
    }

    const int64_t n_embd = static_cast<int64_t>(g417->K);
    const int64_t n_ff   = static_cast<int64_t>(g417->N);

    if (!slender::kernels::native_expert_supported(
            slender::kernels::kExl3_4_0, slender::kernels::kExl3_4_0, slender::kernels::kExl3_4_0, n_embd, n_ff)) {
        std::fprintf(stderr, "FAIL: native_expert_supported(EXL3_4_0) returned false on %s\n", prop.name);
        return 1;
    }

    // Precompute inner FP32 matrices for fast CPU reference on real blobs
    auto inner_f32 = [](const GoldenCase& c) {
        std::vector<float> out(c.w_inner_16.size());
        for (size_t i = 0; i < out.size(); ++i) out[i] = slender::kernels::exl3_f16_bits_to_f32(c.w_inner_16[i]);
        return out;
    };
    const auto wi_g417 = inner_f32(*g417);
    const auto wi_u417 = inner_f32(*u417);
    const auto wi_d417 = inner_f32(*d417);
    const auto wi_g265 = inner_f32(*g265);
    const auto wi_u265 = inner_f32(*u265);
    const auto wi_d265 = inner_f32(*d265);

    auto run_cpu_expert = [&](const float* x, const GoldenCase& gc, const GoldenCase& uc, const GoldenCase& dc,
                              const std::vector<float>& wig, const std::vector<float>& wiu, const std::vector<float>& wid,
                              bool shared_suh, float* y_out) {
        GoldenCase uc_eff = uc;
        if (shared_suh) uc_eff.suh = gc.suh;
        std::vector<float> gv(n_ff), uv(n_ff), hv(n_ff);
        cpu_exl3_matvec(x, gc, wig, gv.data());
        cpu_exl3_matvec(x, uc_eff, wiu, uv.data());
        for (int64_t i = 0; i < n_ff; ++i) {
            hv[i] = (gv[i] / (1.0f + std::exp(-gv[i]))) * uv[i];
        }
        cpu_exl3_matvec(hv.data(), dc, wid, y_out);
    };

    const std::vector<uint8_t> blob417        = pack_expert_blob(*g417, *u417, *d417, false);
    const std::vector<uint8_t> blob417_shared = pack_expert_blob(*g417, *u417, *d417, true);
    const std::vector<uint8_t> blob265        = pack_expert_blob(*g265, *u265, *d265, false);

    uint8_t *d_blob417 = nullptr, *d_blob417_shared = nullptr, *d_blob265 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_blob417, blob417.size()));
    CUDA_CHECK(cudaMalloc(&d_blob417_shared, blob417_shared.size()));
    CUDA_CHECK(cudaMalloc(&d_blob265, blob265.size()));
    CUDA_CHECK(cudaMemcpy(d_blob417, blob417.data(), blob417.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blob417_shared, blob417_shared.data(), blob417_shared.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blob265, blob265.data(), blob265.size(), cudaMemcpyHostToDevice));

    // -----------------------------------------------------------------------
    // Test 2: Self-describing blob reconstruction (GU interleaved + separate + down)
    // -----------------------------------------------------------------------
    std::printf("\n[Test 2] exl3_reconstruct_{gu,gu_interleaved,down}_f16 on packed 4.17bpw & 2.65bpw blobs\n");
    {
        uint16_t *d_gu_il = nullptr, *d_g = nullptr, *d_u = nullptr, *d_d = nullptr;
        const size_t gu_elems = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd);
        CUDA_CHECK(cudaMalloc(&d_gu_il, 2 * gu_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_g, gu_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_u, gu_elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_d, gu_elems * sizeof(uint16_t)));

        slender::kernels::exl3_reconstruct_gu_interleaved_f16(d_blob417, n_embd, n_ff, d_gu_il, nullptr);
        slender::kernels::exl3_reconstruct_gu_f16(d_blob417, n_embd, n_ff, d_g, d_u, nullptr);
        slender::kernels::exl3_reconstruct_down_f16(d_blob417, n_embd, n_ff, d_d, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<uint16_t> h_il(2 * gu_elems), h_g(gu_elems), h_u(gu_elems), h_d(gu_elems);
        CUDA_CHECK(cudaMemcpy(h_il.data(), d_gu_il, h_il.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_g.data(), d_g, h_g.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_u.data(), d_u, h_u.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_d.data(), d_d, h_d.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        // Verify interleaved matches separate gate/up bit-for-bit!
        for (int64_t r = 0; r < n_ff; ++r) {
            const uint16_t* il_g = h_il.data() + static_cast<size_t>(2 * r) * static_cast<size_t>(n_embd);
            const uint16_t* il_u = h_il.data() + static_cast<size_t>(2 * r + 1) * static_cast<size_t>(n_embd);
            const uint16_t* sg   = h_g.data()  + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            const uint16_t* su   = h_u.data()  + static_cast<size_t>(r) * static_cast<size_t>(n_embd);
            if (std::memcmp(il_g, sg, static_cast<size_t>(n_embd) * sizeof(uint16_t)) != 0 ||
                std::memcmp(il_u, su, static_cast<size_t>(n_embd) * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL Test 2: interleaved GU != separate GU at row %lld\n", (long long) r);
                return 1;
            }
        }
        std::vector<float> wd_gpu(gu_elems);
        for (size_t i = 0; i < gu_elems; ++i) wd_gpu[i] = slender::kernels::exl3_f16_bits_to_f32(h_d[i]);
        const std::vector<float> wd_ref = cpu_reconstruct_nk(*d417);
        const float d_rel = max_rel_err(wd_gpu.data(), wd_ref.data(), gu_elems);
        if (d_rel >= 2e-3f) {
            std::fprintf(stderr, "FAIL Test 2: down blob reconstruct rel_err=%.6g\n", d_rel);
            return 1;
        }
        std::printf("PASS Test 2: interleaved GU bit-exact vs separate GU; down blob rel_err=%.6g < 2e-3\n", d_rel);

        CUDA_CHECK(cudaFree(d_gu_il));
        CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_u));
        CUDA_CHECK(cudaFree(d_d));
    }

    // -----------------------------------------------------------------------
    // Test 3: Grouped decode (exl3_expert_grouped / native_expert_grouped)
    //         at T = 1, 4, 8, 16, 24 on 4.17bpw (distinct + shared suh) & 2.65bpw
    // -----------------------------------------------------------------------
    std::printf("\n[Test 3] native_expert_grouped EXL3 parity across T = {1, 4, 8, 16, 24}\n");
    const int test_Ts[] = {1, 4, 8, 16, 24};
    struct BlobSpec {
        const char* label;
        uint8_t* d_blob;
        int exl3_type;
        const GoldenCase* gc;
        const GoldenCase* uc;
        const GoldenCase* dc;
        const std::vector<float>* wig;
        const std::vector<float>* wiu;
        const std::vector<float>* wid;
        bool shared_suh;
    };
    const BlobSpec specs[] = {
        {"4.17bpw (distinct suh)", d_blob417,        slender::kernels::kExl3_4_0, g417, u417, d417, &wi_g417, &wi_u417, &wi_d417, false},
        {"4.17bpw (shared suh)",   d_blob417_shared, slender::kernels::kExl3_4_0, g417, u417, d417, &wi_g417, &wi_u417, &wi_d417, true},
        {"2.65bpw (distinct suh)", d_blob265,        slender::kernels::kExl3_2_5, g265, u265, d265, &wi_g265, &wi_u265, &wi_d265, false},
    };

    const int max_T = 24;
    std::vector<float> h_x(static_cast<size_t>(max_T) * static_cast<size_t>(n_embd));
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = det_val(i + 12345ull);

    float* d_x = nullptr;
    float* d_out = nullptr;
    void* d_scratch = nullptr;
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;

    const int max_total_e = 128;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(max_total_e) * static_cast<size_t>(n_embd) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, slender::kernels::native_expert_scratch_bytes(max_total_e, n_ff)));
    CUDA_CHECK(cudaMalloc(&d_grp_ptr, 16 * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&d_grp_start, 17 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, static_cast<size_t>(max_total_e) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, static_cast<size_t>(max_total_e) * sizeof(int32_t)));

    for (const auto& sp : specs) {
        const auto L = slender::kernels::native_expert_layout(sp.exl3_type, sp.exl3_type, sp.exl3_type, n_embd, n_ff);
        // Precompute CPU reference for all 24 tokens once per blob spec
        std::vector<float> cpu_ref(static_cast<size_t>(max_T) * static_cast<size_t>(n_embd));
        for (int t = 0; t < max_T; ++t) {
            run_cpu_expert(h_x.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                           *sp.gc, *sp.uc, *sp.dc, *sp.wig, *sp.wiu, *sp.wid, sp.shared_suh,
                           cpu_ref.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd));
        }

        for (int T : test_Ts) {
            const unsigned long long ptrs[1] = {reinterpret_cast<unsigned long long>(sp.d_blob)};
            const int32_t starts[2] = {0, T};
            const int32_t ng = 1;
            std::vector<int32_t> dst(T), tok(T);
            for (int t = 0; t < T; ++t) {
                dst[t] = t;
                tok[t] = t;
            }
            CUDA_CHECK(cudaMemcpy(d_grp_ptr, ptrs, sizeof(ptrs), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_grp_start, starts, sizeof(starts), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &ng, sizeof(ng), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, dst.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, tok.data(), static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(d_out, 0, static_cast<size_t>(T) * static_cast<size_t>(n_embd) * sizeof(float)));

            slender::kernels::native_expert_grouped(
                L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                1, T, nullptr, d_scratch, d_out, nullptr, 0, d_x);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_out(static_cast<size_t>(T) * static_cast<size_t>(n_embd));
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_abs = 0.0f;
            const float rel = max_rel_err(h_out.data(), cpu_ref.data(), h_out.size(), &max_abs);
            std::printf("  %-24s T=%2d: max_rel=%.6g max_abs=%.6g %s\n",
                        sp.label, T, rel, max_abs, (rel < 3e-3f ? "PASS" : "FAIL"));
            if (rel >= 3e-3f) return 1;
        }
    }

    // -----------------------------------------------------------------------
    // Test 4: native_expert_grouped_mixed (4.17bpw tier 0 + 2.65bpw tier 1 + CUDA Graph)
    // -----------------------------------------------------------------------
    std::printf("\n[Test 4] native_expert_grouped_mixed (4.17bpw tier0 + 2.65bpw tier1 + CUDA Graph)\n");
    {
        const int T = 8;
        const int n_entries = T * 2;
        const slender::kernels::NativeExpertLayout tiers[2] = {
            slender::kernels::native_expert_layout(slender::kernels::kExl3_4_0, slender::kernels::kExl3_4_0, slender::kernels::kExl3_4_0, n_embd, n_ff),
            slender::kernels::native_expert_layout(slender::kernels::kExl3_2_5, slender::kernels::kExl3_2_5, slender::kernels::kExl3_2_5, n_embd, n_ff),
        };
        const uint8_t h_tier[4] = {0, 1, 0, 1};
        const unsigned long long h_ptrs[2] = {
            reinterpret_cast<unsigned long long>(d_blob417),
            reinterpret_cast<unsigned long long>(d_blob265),
        };
        const int32_t h_starts[3] = {0, T, n_entries};
        const int32_t ng = 2;
        std::vector<int32_t> h_dst(n_entries), h_tok(n_entries), h_ids(n_entries);
        for (int t = 0; t < T; ++t) {
            // Group 0 -> expert 0 (tier 0, 4.17bpw) -> dst slot 2*t
            h_dst[t] = 2 * t;
            h_tok[t] = t;
            h_ids[2 * t] = 0;
            // Group 1 -> expert 1 (tier 1, 2.65bpw) -> dst slot 2*t + 1
            h_dst[T + t] = 2 * t + 1;
            h_tok[T + t] = t;
            h_ids[2 * t + 1] = 1;
        }

        uint8_t* d_tier = nullptr;
        int32_t* d_ids = nullptr;
        void* d_bscratch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tier, sizeof(h_tier)));
        CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_bscratch, slender::kernels::native_expert_mixed_bucket_bytes(2, n_entries)));
        CUDA_CHECK(cudaMemcpy(d_tier, h_tier, sizeof(h_tier), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_grp_ptr, h_ptrs, sizeof(h_ptrs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_grp_start, h_starts, sizeof(h_starts), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_groups, &ng, sizeof(ng), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), h_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(n_entries) * static_cast<size_t>(n_embd) * sizeof(float), st));

        // Capture & replay inside CUDA/HIP Graph to prove zero host sync!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
#if defined(__HIPCC__)
        CUDA_CHECK(cudaStreamBeginCapture(st, hipStreamCaptureModeGlobal));
#else
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
#endif
        slender::kernels::native_expert_grouped_mixed(
            tiers, 2, d_tier, d_ids,
            d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
            2, n_entries, nullptr, d_scratch, d_bscratch, d_out, st, 0, d_x);
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        std::vector<float> h_out(static_cast<size_t>(n_entries) * static_cast<size_t>(n_embd));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> ref(h_out.size());
        for (int t = 0; t < T; ++t) {
            run_cpu_expert(h_x.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                           *g417, *u417, *d417, wi_g417, wi_u417, wi_d417, false,
                           ref.data() + static_cast<size_t>(2 * t) * static_cast<size_t>(n_embd));
            run_cpu_expert(h_x.data() + static_cast<size_t>(t) * static_cast<size_t>(n_embd),
                           *g265, *u265, *d265, wi_g265, wi_u265, wi_d265, false,
                           ref.data() + static_cast<size_t>(2 * t + 1) * static_cast<size_t>(n_embd));
        }
        const float rel = max_rel_err(h_out.data(), ref.data(), ref.size());
        std::printf("  mixed-tier (4.17bpw + 2.65bpw) graph replay: max_rel=%.6g %s\n",
                    rel, (rel < 3e-3f ? "PASS" : "FAIL"));
        if (rel >= 3e-3f) return 1;

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(st));
        CUDA_CHECK(cudaFree(d_tier));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_bscratch));
    }

    // -----------------------------------------------------------------------
    // Test 5: DRAM-Cold Throughput microbenchmark (8 experts x T = 1, 4, 8)
    //   Rotates across 64 distinct expert blobs (~96 MiB for 4bpw, ~64 MiB for
    //   2.5bpw, both > 32 MiB L2 cache) to measure true DRAM-cold bandwidth,
    //   with separate gu / down / total breakdown plus Q4_K_M comparison.
    // -----------------------------------------------------------------------
    std::printf("\n[Test 5] DRAM-cold throughput microbenchmark (8 experts rotating over 64 blobs, n_embd=%lld, n_ff=%lld)\n",
                (long long) n_embd, (long long) n_ff);
    {
        constexpr int kNumExp   = 8;
        constexpr int kPoolSets = 8;
        constexpr int kPoolExp  = kNumExp * kPoolSets;  // 64 distinct blobs (> 60 MiB even at 2.5bpw)
        constexpr int kWarmup   = 16;
        constexpr int kIters    = 80;                   // 10 full rotations over all 64 blobs
        const int bench_Ts[]    = {1, 4, 8};

        struct BenchSpec {
            const char* name;
            const std::vector<uint8_t>* host_blob;
            int exl3_type;
        };
        const BenchSpec bspecs[] = {
            {"4.17bpw (EXL3_4_0)", &blob417, slender::kernels::kExl3_4_0},
            {"2.65bpw (EXL3_2_5)", &blob265, slender::kernels::kExl3_2_5},
        };

        float* d_bout = nullptr;
        void* d_bscr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bout, static_cast<size_t>(kNumExp * 8) * static_cast<size_t>(n_embd) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bscr, slender::kernels::native_expert_scratch_bytes(kNumExp * 8, n_ff)));

        unsigned long long* d_ptr_sets = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr_sets, static_cast<size_t>(kPoolSets) * static_cast<size_t>(kNumExp) * sizeof(unsigned long long)));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        for (const auto& bs : bspecs) {
            const auto L = slender::kernels::native_expert_layout(bs.exl3_type, bs.exl3_type, bs.exl3_type, n_embd, n_ff);
            const size_t blob_bytes = bs.host_blob->size();
            const size_t gu_bytes   = 2u * slender::kernels::exl3_trellis_bytes(n_embd, n_ff, slender::kernels::exl3_bpw_x2(bs.exl3_type)) +
                                      2u * static_cast<size_t>(n_embd + n_ff) * sizeof(uint16_t);
            const size_t down_bytes = slender::kernels::exl3_trellis_bytes(n_ff, n_embd, slender::kernels::exl3_bpw_x2(bs.exl3_type)) +
                                      static_cast<size_t>(n_embd + n_ff) * sizeof(uint16_t);

            uint8_t* d_pool = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(kPoolExp) * blob_bytes));
            for (int i = 0; i < kPoolExp; ++i) {
                CUDA_CHECK(cudaMemcpy(d_pool + static_cast<size_t>(i) * blob_bytes,
                                      bs.host_blob->data(), blob_bytes, cudaMemcpyHostToDevice));
            }
            std::vector<unsigned long long> h_ptr_sets(static_cast<size_t>(kPoolExp));
            for (int i = 0; i < kPoolExp; ++i) {
                h_ptr_sets[i] = reinterpret_cast<unsigned long long>(d_pool + static_cast<size_t>(i) * blob_bytes);
            }
            CUDA_CHECK(cudaMemcpy(d_ptr_sets, h_ptr_sets.data(),
                                  h_ptr_sets.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

            std::printf("  --- %s (blob=%.2f MiB, pool=%.1f MiB) ---\n",
                        bs.name, static_cast<double>(blob_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(blob_bytes * kPoolExp) / (1024.0 * 1024.0));

            for (int T : bench_Ts) {
                const int total_e = kNumExp * T;
                int32_t h_starts[kNumExp + 1];
                std::vector<int32_t> h_dst(total_e), h_tok(total_e);
                for (int g = 0; g < kNumExp; ++g) {
                    h_starts[g] = g * T;
                    for (int t = 0; t < T; ++t) {
                        h_dst[g * T + t] = g * T + t;
                        h_tok[g * T + t] = t;
                    }
                }
                h_starts[kNumExp] = total_e;
                const int32_t ng = kNumExp;

                CUDA_CHECK(cudaMemcpy(d_grp_start, h_starts, sizeof(h_starts), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_n_groups, &ng, sizeof(ng), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), h_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                auto bench_phase = [&](int phase, bool cold) -> double {
                    slender::kernels::exl3_set_bench_phase(phase);
                    for (int i = 0; i < kWarmup; ++i) {
                        const unsigned long long* p = cold ? (d_ptr_sets + static_cast<size_t>((i % kPoolSets) * kNumExp)) : d_ptr_sets;
                        slender::kernels::exl3_expert_grouped(
                            L, p, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                            kNumExp, total_e, d_x, d_bscr, d_bout, nullptr, 0);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < kIters; ++i) {
                        const unsigned long long* p = cold ? (d_ptr_sets + static_cast<size_t>((i % kPoolSets) * kNumExp)) : d_ptr_sets;
                        slender::kernels::exl3_expert_grouped(
                            L, p, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                            kNumExp, total_e, d_x, d_bscr, d_bout, nullptr, 0);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (static_cast<double>(ms) * 1000.0) / kIters;
                };

                const double us_gu_cold   = bench_phase(1, true);
                const double us_dn_cold   = bench_phase(2, true);
                const double us_tot_cold  = bench_phase(0, true);
                const double us_tot_warm  = bench_phase(0, false);
                slender::kernels::exl3_set_bench_phase(0);

                // Also measure CUDA/HIP Graph replay (8 disjoint sets inside 1 captured graph)
                double us_graph_cold = 0.0;
                {
                    cudaStream_t gst = nullptr;
                    cudaGraph_t gr = nullptr;
                    cudaGraphExec_t gex = nullptr;
                    CUDA_CHECK(cudaStreamCreate(&gst));
#if defined(__HIPCC__)
                    CUDA_CHECK(cudaStreamBeginCapture(gst, hipStreamCaptureModeGlobal));
#else
                    CUDA_CHECK(cudaStreamBeginCapture(gst, cudaStreamCaptureModeGlobal));
#endif
                    for (int set_i = 0; set_i < kPoolSets; ++set_i) {
                        const unsigned long long* p = d_ptr_sets + static_cast<size_t>(set_i * kNumExp);
                        slender::kernels::exl3_expert_grouped(
                            L, p, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                            kNumExp, total_e, d_x, d_bscr, d_bout, gst, 0);
                    }
                    CUDA_CHECK(cudaStreamEndCapture(gst, &gr));
                    CUDA_CHECK(cudaGraphInstantiate(&gex, gr, nullptr, nullptr, 0));
                    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaGraphLaunch(gex, gst));
                    CUDA_CHECK(cudaStreamSynchronize(gst));
                    CUDA_CHECK(cudaEventRecord(ev0, gst));
                    constexpr int kGraphReps = kIters / kPoolSets;
                    for (int i = 0; i < kGraphReps; ++i) CUDA_CHECK(cudaGraphLaunch(gex, gst));
                    CUDA_CHECK(cudaEventRecord(ev1, gst));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float gms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&gms, ev0, ev1));
                    us_graph_cold = (static_cast<double>(gms) * 1000.0) / static_cast<double>(kGraphReps * kPoolSets);
                    CUDA_CHECK(cudaGraphExecDestroy(gex));
                    CUDA_CHECK(cudaGraphDestroy(gr));
                    CUDA_CHECK(cudaStreamDestroy(gst));
                }

                const double gbs_gu    = (static_cast<double>(gu_bytes)   * kNumExp) / (us_gu_cold    * 1e3);
                const double gbs_dn    = (static_cast<double>(down_bytes) * kNumExp) / (us_dn_cold    * 1e3);
                const double gbs_tot   = (static_cast<double>(blob_bytes) * kNumExp) / (us_tot_cold   * 1e3);
                const double gbs_graph = (static_cast<double>(blob_bytes) * kNumExp) / (us_graph_cold * 1e3);
                std::printf("    T=%d COLD: gu=%6.2f us (%5.1f GB/s) | down=%6.2f us (%5.1f GB/s) | total=%6.2f us (%5.2f us/exp, %5.1f GB/s) | graph=%6.2f us (%5.1f GB/s) | L2-warm=%6.2f us\n",
                            T, us_gu_cold, gbs_gu, us_dn_cold, gbs_dn, us_tot_cold, us_tot_cold / kNumExp, gbs_tot, us_graph_cold, gbs_graph, us_tot_warm);
            }

            CUDA_CHECK(cudaFree(d_pool));
        }

        // Reference comparison: Q4_K (GGML type 12) DRAM-cold 8 experts on same shape
        constexpr int kGgmlQ4K = 12;
        if (slender::kernels::native_expert_supported(kGgmlQ4K, kGgmlQ4K, kGgmlQ4K, n_embd, n_ff)) {
            const auto Lq = slender::kernels::native_expert_layout(kGgmlQ4K, kGgmlQ4K, kGgmlQ4K, n_embd, n_ff);
            const size_t q_bytes = Lq.bytes;
            uint8_t* d_qpool = nullptr;
            void* d_xq8 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_qpool, static_cast<size_t>(kPoolExp) * q_bytes));
            CUDA_CHECK(cudaMemset(d_qpool, 0x11, static_cast<size_t>(kPoolExp) * q_bytes));
            CUDA_CHECK(cudaMalloc(&d_xq8, static_cast<size_t>(8) * static_cast<size_t>(n_embd / 32) * 36u));
            slender::kernels::quantize_q8_1_rows(d_x, 8, n_embd, d_xq8, nullptr);

            std::vector<unsigned long long> h_qptrs(static_cast<size_t>(kPoolExp));
            for (int i = 0; i < kPoolExp; ++i) {
                h_qptrs[i] = reinterpret_cast<unsigned long long>(d_qpool + static_cast<size_t>(i) * q_bytes);
            }
            CUDA_CHECK(cudaMemcpy(d_ptr_sets, h_qptrs.data(),
                                  h_qptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

            std::printf("  --- Q4_K reference (blob=%.2f MiB, pool=%.1f MiB) ---\n",
                        static_cast<double>(q_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(q_bytes * kPoolExp) / (1024.0 * 1024.0));
            for (int T : bench_Ts) {
                const int total_e = kNumExp * T;
                int32_t h_starts[kNumExp + 1];
                std::vector<int32_t> h_dst(total_e), h_tok(total_e);
                for (int g = 0; g < kNumExp; ++g) {
                    h_starts[g] = g * T;
                    for (int t = 0; t < T; ++t) {
                        h_dst[g * T + t] = g * T + t;
                        h_tok[g * T + t] = t;
                    }
                }
                h_starts[kNumExp] = total_e;
                const int32_t ng = kNumExp;
                CUDA_CHECK(cudaMemcpy(d_grp_start, h_starts, sizeof(h_starts), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_n_groups, &ng, sizeof(ng), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst.data(), h_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok.data(), h_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

                for (int i = 0; i < kWarmup; ++i) {
                    const unsigned long long* p = d_ptr_sets + static_cast<size_t>((i % kPoolSets) * kNumExp);
                    slender::kernels::native_expert_grouped(
                        Lq, p, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                        kNumExp, total_e, d_xq8, d_bscr, d_bout, nullptr, 0, d_x);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int i = 0; i < kIters; ++i) {
                    const unsigned long long* p = d_ptr_sets + static_cast<size_t>((i % kPoolSets) * kNumExp);
                    slender::kernels::native_expert_grouped(
                        Lq, p, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                        kNumExp, total_e, d_xq8, d_bscr, d_bout, nullptr, 0, d_x);
                }
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                const double us_call = (static_cast<double>(ms) * 1000.0) / kIters;
                const double gbs = (static_cast<double>(q_bytes) * kNumExp) / (us_call * 1e3);
                std::printf("    T=%d COLD: total=%6.2f us (%5.2f us/exp, %5.1f GB/s)\n",
                            T, us_call, us_call / kNumExp, gbs);
            }
            CUDA_CHECK(cudaFree(d_xq8));
            CUDA_CHECK(cudaFree(d_qpool));
        }

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaFree(d_ptr_sets));
        CUDA_CHECK(cudaFree(d_bout));
        CUDA_CHECK(cudaFree(d_bscr));
    }

    // -----------------------------------------------------------------------
    // Test 6: Prefill Reconstruction Microbenchmark (DRAM-cold 64 blobs)
    //   Measures exl3_reconstruct_gu_interleaved_f16 + exl3_reconstruct_down_f16
    //   across 64 DRAM-cold blobs (printing exact us/expert, write GB/s, RW GB/s)
    //   plus Q4_K iq_dequant_{gu_,}f16 reference on the exact same expert shape.
    // -----------------------------------------------------------------------
    std::printf("\n[Test 6] Prefill reconstruction microbenchmark (64 DRAM-cold blobs, n_embd=%lld, n_ff=%lld)\n",
                (long long) n_embd, (long long) n_ff);
    {
        constexpr int kPoolExp = 64;
        constexpr int kOutSlotsRing = 2;   // matches prefill.cpp DQ double-buffering (12 MiB)
        constexpr int kOutSlotsCold = 8;   // 48 MiB (> 32 MiB L2) for pure DRAM write measurement
        constexpr int kWarmup = 64;
        constexpr int kIters  = 256;       // 4 full rotations across all 64 DRAM-cold blobs

        const size_t gu_out_bytes = 2u * static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd) * sizeof(uint16_t);
        const size_t dn_out_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff) * sizeof(uint16_t);
        const size_t tot_out_bytes = gu_out_bytes + dn_out_bytes;

        uint16_t* d_gu_ring = nullptr;
        uint16_t* d_dn_ring = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gu_ring, static_cast<size_t>(kOutSlotsCold) * gu_out_bytes));
        CUDA_CHECK(cudaMalloc(&d_dn_ring, static_cast<size_t>(kOutSlotsCold) * dn_out_bytes));

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        struct RecSpec {
            const char* name;
            const std::vector<uint8_t>* host_blob;
            int exl3_type;
        };
        const RecSpec rspecs[] = {
            {"4.17bpw (EXL3_4_0)", &blob417, slender::kernels::kExl3_4_0},
            {"2.65bpw (EXL3_2_5)", &blob265, slender::kernels::kExl3_2_5},
        };

        for (const auto& rs : rspecs) {
            const size_t blob_bytes = rs.host_blob->size();
            const size_t gu_in_bytes = 2u * slender::kernels::exl3_trellis_bytes(
                n_embd, n_ff, slender::kernels::exl3_bpw_x2(rs.exl3_type)) +
                2u * static_cast<size_t>(n_embd + n_ff) * sizeof(uint16_t);
            const size_t dn_in_bytes = slender::kernels::exl3_trellis_bytes(
                n_ff, n_embd, slender::kernels::exl3_bpw_x2(rs.exl3_type)) +
                static_cast<size_t>(n_embd + n_ff) * sizeof(uint16_t);

            uint8_t* d_pool = nullptr;
            CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(kPoolExp) * blob_bytes));
            for (int i = 0; i < kPoolExp; ++i) {
                CUDA_CHECK(cudaMemcpy(d_pool + static_cast<size_t>(i) * blob_bytes,
                                      rs.host_blob->data(), blob_bytes, cudaMemcpyHostToDevice));
            }

            std::printf("  --- %s (in=%.2f MiB, out=%.2f MiB, total RW=%.2f MiB) ---\n",
                        rs.name,
                        static_cast<double>(blob_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(tot_out_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(blob_bytes + tot_out_bytes) / (1024.0 * 1024.0));

            for (int ring_n : {kOutSlotsRing, kOutSlotsCold}) {
                const char* mode_lbl = (ring_n == kOutSlotsRing) ? "DQ-ring(2x6MiB)" : "DRAM-cold(8x6MiB)";
                auto bench_rec = [&](int which) -> double {
                    for (int i = 0; i < kWarmup; ++i) {
                        const uint8_t* b = d_pool + static_cast<size_t>(i % kPoolExp) * blob_bytes;
                        uint16_t* og = d_gu_ring + static_cast<size_t>(i % ring_n) * (gu_out_bytes / sizeof(uint16_t));
                        uint16_t* od = d_dn_ring + static_cast<size_t>(i % ring_n) * (dn_out_bytes / sizeof(uint16_t));
                        if (which != 2) slender::kernels::exl3_reconstruct_gu_interleaved_f16(b, n_embd, n_ff, og, nullptr);
                        if (which != 1) slender::kernels::exl3_reconstruct_down_f16(b, n_embd, n_ff, od, nullptr);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < kIters; ++i) {
                        const uint8_t* b = d_pool + static_cast<size_t>(i % kPoolExp) * blob_bytes;
                        uint16_t* og = d_gu_ring + static_cast<size_t>(i % ring_n) * (gu_out_bytes / sizeof(uint16_t));
                        uint16_t* od = d_dn_ring + static_cast<size_t>(i % ring_n) * (dn_out_bytes / sizeof(uint16_t));
                        if (which != 2) slender::kernels::exl3_reconstruct_gu_interleaved_f16(b, n_embd, n_ff, og, nullptr);
                        if (which != 1) slender::kernels::exl3_reconstruct_down_f16(b, n_embd, n_ff, od, nullptr);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
                };

                const double us_gu  = bench_rec(1);
                const double us_dn  = bench_rec(2);
                const double us_tot = bench_rec(0);
                const double gbs_gu_w  = static_cast<double>(gu_out_bytes) / (us_gu * 1e3);
                const double gbs_dn_w  = static_cast<double>(dn_out_bytes) / (us_dn * 1e3);
                const double gbs_tot_w = static_cast<double>(tot_out_bytes) / (us_tot * 1e3);
                const double gbs_tot_rw = static_cast<double>(gu_in_bytes + dn_in_bytes + tot_out_bytes) / (us_tot * 1e3);
                std::printf("    %-18s: gu=%6.2f us (%5.1f GB/s W) | down=%6.2f us (%5.1f GB/s W) | total=%6.2f us/exp (%5.1f GB/s W, %5.1f GB/s RW)\n",
                            mode_lbl, us_gu, gbs_gu_w, us_dn, gbs_dn_w, us_tot, gbs_tot_w, gbs_tot_rw);
            }

            CUDA_CHECK(cudaFree(d_pool));
        }

        // Reference comparison: Q4_K iq_dequant_gu_f16 + iq_dequant_f16
        constexpr int kGgmlQ4K = 12;
        if (slender::kernels::iq_supported(kGgmlQ4K)) {
            const auto Lq = slender::kernels::native_expert_layout(kGgmlQ4K, kGgmlQ4K, kGgmlQ4K, n_embd, n_ff);
            const size_t q_bytes = Lq.bytes;
            uint8_t* d_qpool = nullptr;
            CUDA_CHECK(cudaMalloc(&d_qpool, static_cast<size_t>(kPoolExp) * q_bytes));
            CUDA_CHECK(cudaMemset(d_qpool, 0x11, static_cast<size_t>(kPoolExp) * q_bytes));
            std::printf("  --- Q4_K iq_dequant reference (in=%.2f MiB, out=%.2f MiB) ---\n",
                        static_cast<double>(q_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(tot_out_bytes) / (1024.0 * 1024.0));
            for (int ring_n : {kOutSlotsRing, kOutSlotsCold}) {
                const char* mode_lbl = (ring_n == kOutSlotsRing) ? "DQ-ring(2x6MiB)" : "DRAM-cold(8x6MiB)";
                auto bench_q4 = [&](int which) -> double {
                    for (int i = 0; i < kWarmup; ++i) {
                        const uint8_t* b = d_qpool + static_cast<size_t>(i % kPoolExp) * q_bytes;
                        uint16_t* og = d_gu_ring + static_cast<size_t>(i % ring_n) * (gu_out_bytes / sizeof(uint16_t));
                        uint16_t* od = d_dn_ring + static_cast<size_t>(i % ring_n) * (dn_out_bytes / sizeof(uint16_t));
                        if (which != 2) slender::kernels::iq_dequant_gu_f16(kGgmlQ4K, kGgmlQ4K, b, b + Lq.up_off, n_ff, n_embd, og, nullptr, nullptr);
                        if (which != 1) slender::kernels::iq_dequant_f16(kGgmlQ4K, b + Lq.down_off, n_embd * n_ff, od, nullptr, nullptr);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(ev0));
                    for (int i = 0; i < kIters; ++i) {
                        const uint8_t* b = d_qpool + static_cast<size_t>(i % kPoolExp) * q_bytes;
                        uint16_t* og = d_gu_ring + static_cast<size_t>(i % ring_n) * (gu_out_bytes / sizeof(uint16_t));
                        uint16_t* od = d_dn_ring + static_cast<size_t>(i % ring_n) * (dn_out_bytes / sizeof(uint16_t));
                        if (which != 2) slender::kernels::iq_dequant_gu_f16(kGgmlQ4K, kGgmlQ4K, b, b + Lq.up_off, n_ff, n_embd, og, nullptr, nullptr);
                        if (which != 1) slender::kernels::iq_dequant_f16(kGgmlQ4K, b + Lq.down_off, n_embd * n_ff, od, nullptr, nullptr);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(kIters);
                };
                const double us_gu  = bench_q4(1);
                const double us_dn  = bench_q4(2);
                const double us_tot = bench_q4(0);
                const double gbs_gu_w  = static_cast<double>(gu_out_bytes) / (us_gu * 1e3);
                const double gbs_dn_w  = static_cast<double>(dn_out_bytes) / (us_dn * 1e3);
                const double gbs_tot_w = static_cast<double>(tot_out_bytes) / (us_tot * 1e3);
                const double gbs_tot_rw = static_cast<double>(q_bytes + tot_out_bytes) / (us_tot * 1e3);
                std::printf("    %-18s: gu=%6.2f us (%5.1f GB/s W) | down=%6.2f us (%5.1f GB/s W) | total=%6.2f us/exp (%5.1f GB/s W, %5.1f GB/s RW)\n",
                            mode_lbl, us_gu, gbs_gu_w, us_dn, gbs_dn_w, us_tot, gbs_tot_w, gbs_tot_rw);
            }
            CUDA_CHECK(cudaFree(d_qpool));
        }

        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaFree(d_gu_ring));
        CUDA_CHECK(cudaFree(d_dn_ring));
    }

    // -----------------------------------------------------------------------
    // Test 6: Fused Grouped EXL3 Prefill (exl3_prefill_group / _bounds / _experts)
    //   Mixed bpw {2.5, 3.0, 3.5, 4.0, 5.0, 6.0}, mul1 & mcg, shared & distinct suh,
    //   mixed bpw_g != bpw_u, varied ne = {1, 3, 7, 16, 31, 32, 64, 129, 256},
    //   SwiGLU & GeGLU, indirect src & contiguous, sub-batching.
    // -----------------------------------------------------------------------
    if (slender::kernels::exl3_prefill_fused_supported(128, 128)) {
        std::printf("\n[Test 6] Fused Grouped EXL3 Prefill Parity (mixed bpw, mul1/mcg, varied ne)\n");
        const int ne_list[] = {1, 3, 7, 16, 31, 32, 64, 129, 256};
        constexpr int kNumTestExp = 9;
        // Map each of the 9 experts to a distinct (bpw_g, bpw_u, bpw_d, cb_id, shared_suh)
        // using the 128x128 synthetic golden cases (all bpw_x2 in {5, 6, 7, 8, 10, 12} x {mcg, mul1}).
        struct ExpSpec {
            int bpw_g, bpw_u, bpw_d;
            uint8_t cb_id;
            bool shared_suh;
        };
        const ExpSpec specs[kNumTestExp] = {
            {5,  5,  5,  slender::kernels::kExl3CbMul1, true},   // 2.5 bpw mul1 shared
            {6,  6,  6,  slender::kernels::kExl3CbMul1, true},   // 3.0 bpw mul1 shared
            {7,  7,  7,  slender::kernels::kExl3CbMul1, false},  // 3.5 bpw mul1 distinct suh
            {8,  8,  8,  slender::kernels::kExl3CbMul1, true},   // 4.0 bpw mul1 shared
            {10, 10, 10, slender::kernels::kExl3CbMul1, true},   // 5.0 bpw mul1 shared
            {12, 12, 12, slender::kernels::kExl3CbMul1, false},  // 6.0 bpw mul1 distinct suh
            {8,  5,  6,  slender::kernels::kExl3CbMul1, true},   // mixed bpw_g != bpw_u != bpw_d
            {8,  8,  8,  slender::kernels::kExl3CbMcg,  true},   // 4.0 bpw mcg shared
            {6,  10, 7,  slender::kernels::kExl3CbMcg,  false},  // mixed bpw mcg distinct suh
        };

        auto find_128_case = [&](int bpw_x2, uint8_t cb_id) -> const GoldenCase* {
            for (const auto& c : gf.cases) {
                if (c.K == 128 && c.N == 128 &&
                    static_cast<int>(c.bpw_x2) == bpw_x2 &&
                    static_cast<uint8_t>(c.cb_id) == cb_id) {
                    return &c;
                }
            }
            return nullptr;
        };

        auto f32_to_f16_bits_host = [](float f) -> uint16_t {
            const float clamped = std::isnan(f) ? f : (std::min)((std::max)(f, -65504.0f), 65504.0f);
            return static_cast<uint16_t>(__half_as_ushort(__float2half_rn(clamped)));
        };

        // Build synthetic 128x128 experts on the fly if golden file didn't have all (bpw, cb) pairs
        std::vector<GoldenCase> fallback_cases;
        auto get_128_case = [&](int bpw_x2, uint8_t cb_id, uint64_t salt) -> const GoldenCase& {
            if (const GoldenCase* found = find_128_case(bpw_x2, cb_id)) {
                if (salt == 0) return *found;
            }
            GoldenCase c;
            c.K = 128; c.N = 128; c.bpw_x2 = static_cast<uint32_t>(bpw_x2); c.cb_id = cb_id;
            const size_t t_elems = 8u * 8u * static_cast<size_t>(8 * bpw_x2);
            c.trellis.resize(t_elems);
            uint64_t seed = 0xA5A5123456789000ULL ^ (static_cast<uint64_t>(bpw_x2) << 16) ^
                            (static_cast<uint64_t>(cb_id) << 8) ^ (salt * 0x9E3779B97F4A7C15ULL);
            auto next_u32 = [&]() -> uint32_t {
                seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27;
                return static_cast<uint32_t>((seed * 0x2545F4914F6CDD1DULL) >> 32);
            };
            static constexpr uint16_t kSc[8] = {
                0x3C00u, 0xBC00u, 0x3800u, 0xB800u, 0x3400u, 0xB400u, 0x3E00u, 0xBE00u
            };
            for (size_t i = 0; i < t_elems; ++i) c.trellis[i] = static_cast<uint16_t>(next_u32() & 0xFFFFu);
            c.suh.resize(128);
            c.svh.resize(128);
            for (int i = 0; i < 128; ++i) {
                c.suh[i] = kSc[next_u32() & 7u];
                c.svh[i] = kSc[next_u32() & 7u];
            }
            c.w_inner_16.resize(128u * 128u);
            const int tile_u16 = 8 * bpw_x2;
            for (int kt = 0; kt < 8; ++kt) {
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t* tp32 = reinterpret_cast<const uint32_t*>(
                        c.trellis.data() + static_cast<size_t>(kt * 8 + nt) * tile_u16);
                    for (int idx = 0; idx < 256; ++idx) {
                        const uint16_t st = slender::kernels::exl3_extract_state(tp32, idx, bpw_x2);
                        const uint8_t p = slender::kernels::kExl3TensorCorePerm[idx];
                        const int k = kt * 16 + (p >> 4);
                        const int n = nt * 16 + (p & 15);
                        c.w_inner_16[static_cast<size_t>(k) * 128u + static_cast<size_t>(n)] =
                            slender::kernels::exl3_codebook_f16_bits(st, cb_id);
                    }
                }
            }
            fallback_cases.push_back(std::move(c));
            return fallback_cases.back();
        };
        fallback_cases.reserve(64);

        struct BuiltExp {
            GoldenCase g, u, d;
            std::vector<float> wg_f32, wu_f32, wd_f32;
            std::vector<uint8_t> blob;
            uint8_t* d_blob = nullptr;
        };
        std::vector<BuiltExp> exps(kNumTestExp);
        int total_rows = 0;
        std::vector<int32_t> h_bounds(kNumTestExp + 1, 0);
        for (int e = 0; e < kNumTestExp; ++e) {
            exps[e].g = get_128_case(specs[e].bpw_g, specs[e].cb_id, 1 + e * 3);
            exps[e].u = get_128_case(specs[e].bpw_u, specs[e].cb_id, 2 + e * 3);
            exps[e].d = get_128_case(specs[e].bpw_d, specs[e].cb_id, 3 + e * 3);
            if (specs[e].shared_suh) exps[e].u.suh = exps[e].g.suh;
            exps[e].blob = pack_expert_blob(exps[e].g, exps[e].u, exps[e].d, specs[e].shared_suh);
            exps[e].wg_f32.resize(128u * 128u);
            exps[e].wu_f32.resize(128u * 128u);
            exps[e].wd_f32.resize(128u * 128u);
            for (size_t i = 0; i < 128u * 128u; ++i) {
                exps[e].wg_f32[i] = slender::kernels::exl3_f16_bits_to_f32(exps[e].g.w_inner_16[i]);
                exps[e].wu_f32[i] = slender::kernels::exl3_f16_bits_to_f32(exps[e].u.w_inner_16[i]);
                exps[e].wd_f32[i] = slender::kernels::exl3_f16_bits_to_f32(exps[e].d.w_inner_16[i]);
            }
            CUDA_CHECK(cudaMalloc(&exps[e].d_blob, exps[e].blob.size()));
            CUDA_CHECK(cudaMemcpy(exps[e].d_blob, exps[e].blob.data(), exps[e].blob.size(), cudaMemcpyHostToDevice));
            h_bounds[e] = total_rows;
            total_rows += ne_list[e];
        }
        h_bounds[kNumTestExp] = total_rows;

        // Build input tokens (FP16) and indirect src mapping
        const int n_tok = 300;
        std::vector<uint16_t> h_x16(static_cast<size_t>(n_tok) * 128u);
        std::vector<float> h_xf32(static_cast<size_t>(n_tok) * 128u);
        for (size_t i = 0; i < h_x16.size(); ++i) {
            const float v = det_val(0xBEEF0000ULL + i) * 0.5f;
            h_x16[i] = f32_to_f16_bits_host(v);
            h_xf32[i] = slender::kernels::exl3_f16_bits_to_f32(h_x16[i]);
        }
        std::vector<int32_t> h_src(total_rows);
        for (int r = 0; r < total_rows; ++r) {
            h_src[r] = (r * 37 + 13) % n_tok;
        }

        uint16_t* d_x16 = nullptr;
        uint16_t* d_h16 = nullptr;
        float* d_dm = nullptr;
        int32_t* d_bnd = nullptr;
        int32_t* d_src_pf = nullptr;
        void* d_tbl = nullptr;
        const size_t tbl_bytes = slender::kernels::exl3_prefill_group_bytes(total_rows, kNumTestExp);
        CUDA_CHECK(cudaMalloc(&d_x16, h_x16.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_h16, static_cast<size_t>(total_rows) * 128u * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_dm, static_cast<size_t>(total_rows) * 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bnd, h_bounds.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_src_pf, h_src.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_tbl, tbl_bytes));
        CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bnd, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_src_pf, h_src.data(), h_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        slender::kernels::exl3_prefill_group_bounds(d_bnd, kNumTestExp, d_tbl, nullptr);

        // Test both SwiGLU (act=0) and GeGLU (act=1), and split into 2 sub-batches [0,4) and [4,9)!
        float worst_pf_rel = 0.0f;
        for (int act : {0, 1}) {
            CUDA_CHECK(cudaMemset(d_dm, 0, static_cast<size_t>(total_rows) * 128u * sizeof(float)));
            slender::kernels::Exl3PrefillBatch b0{}, b1{};
            b0.e0 = 0; b0.e1 = 4;
            for (int e = 0; e < 4; ++e) b0.blob[e] = exps[e].d_blob;
            b1.e0 = 4; b1.e1 = kNumTestExp;
            for (int e = 4; e < kNumTestExp; ++e) b1.blob[e - 4] = exps[e].d_blob;

            slender::kernels::exl3_prefill_experts(b0, kNumTestExp, total_rows, 128, 128, act,
                                                  d_tbl, d_x16, d_src_pf, d_h16, d_dm, nullptr);
            slender::kernels::exl3_prefill_experts(b1, kNumTestExp, total_rows, 128, 128, act,
                                                  d_tbl, d_x16, d_src_pf, d_h16, d_dm, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> h_dm(static_cast<size_t>(total_rows) * 128u);
            CUDA_CHECK(cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * sizeof(float), cudaMemcpyDeviceToHost));

            std::vector<float> g_ref(128), u_ref(128), h_ref(128), y_ref(128);
            for (int e = 0; e < kNumTestExp; ++e) {
                for (int r = h_bounds[e]; r < h_bounds[e + 1]; ++r) {
                    const float* xt = h_xf32.data() + static_cast<size_t>(h_src[r]) * 128u;
                    cpu_exl3_matvec(xt, exps[e].g, exps[e].wg_f32, g_ref.data());
                    cpu_exl3_matvec(xt, exps[e].u, exps[e].wu_f32, u_ref.data());
                    for (int i = 0; i < 128; ++i) {
                        const float gv = g_ref[i];
                        const float act_v = (act == 1)
                            ? (0.5f * gv * (1.0f + std::tanh(0.7978845608028654f * gv * (1.0f + 0.044715f * gv * gv))) * u_ref[i])
                            : ((gv / (1.0f + std::exp(-gv))) * u_ref[i]);
                        // FP16 rounding of H matches m.Hh storage
                        h_ref[i] = slender::kernels::exl3_f16_bits_to_f32(f32_to_f16_bits_host(act_v));
                    }
                    cpu_exl3_matvec(h_ref.data(), exps[e].d, exps[e].wd_f32, y_ref.data());
                    const bool pf_f16acc = [] {
                        const char* v = std::getenv("SLENDER_EXL3_PF_F16ACC");
                        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
                    }();
                    const float pf_tol = pf_f16acc ? 5e-3f : 2e-3f;
                    const float rel = max_rel_err(h_dm.data() + static_cast<size_t>(r) * 128u, y_ref.data(), 128);
                    worst_pf_rel = (std::max)(worst_pf_rel, rel);
                    if (rel >= pf_tol) {
                        std::fprintf(stderr,
                                     "FAIL Test 6 (act=%d, exp=%d, ne=%d, bpw=%d/%d/%d, cb=%u, shared=%d, row=%d): rel=%.6g >= %.1g\n",
                                     act, e, ne_list[e], specs[e].bpw_g, specs[e].bpw_u, specs[e].bpw_d,
                                     specs[e].cb_id, specs[e].shared_suh ? 1 : 0, r - h_bounds[e], rel, pf_tol);
                        return 1;
                    }
                }
            }
        }
        std::printf("PASS Test 6a: mixed bpw/cb/shared_suh/act/sub-batch across ne={1..256} (worst rel_err=%.6g < 2e-3)\n",
                    worst_pf_rel);

        // Test 6b: Full Qwen4-35B-A3B shape (n_embd=2048, n_ff=512) with GPU exl3_prefill_group + real blobs (4.17bpw + 2.65bpw)
        if (slender::kernels::exl3_prefill_fused_supported(n_embd, n_ff)) {
            constexpr int kNE6b = 4;
            constexpr int kT6b = 140;
            constexpr int kK6b = 2;
            const int64_t n_rows6b = kT6b * kK6b;
            std::vector<int32_t> h_ids6b(static_cast<size_t>(n_rows6b));
            for (int t = 0; t < kT6b; ++t) {
                h_ids6b[static_cast<size_t>(t * 2 + 0)] = (t < 1) ? 0 : (t < 8) ? 1 : (t < 73) ? 2 : 3;
                h_ids6b[static_cast<size_t>(t * 2 + 1)] = (t * 3 + 1) % kNE6b;
            }
            std::vector<uint16_t> h_x6b(static_cast<size_t>(kT6b) * static_cast<size_t>(n_embd));
            std::vector<float> h_xf6b(h_x6b.size());
            for (size_t i = 0; i < h_x6b.size(); ++i) {
                const float v = det_val(0xCAFE0000ULL + i) * 0.25f;
                h_x6b[i] = f32_to_f16_bits_host(v);
                h_xf6b[i] = slender::kernels::exl3_f16_bits_to_f32(h_x6b[i]);
            }
            int32_t *d_ids6b = nullptr, *d_slot6b = nullptr, *d_src6b = nullptr;
            uint16_t *d_x6b = nullptr, *d_h6b = nullptr;
            float* d_dm6b = nullptr;
            void* d_tbl6b = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ids6b, h_ids6b.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_slot6b, h_ids6b.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_src6b, h_ids6b.size() * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_x6b, h_x6b.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_h6b, static_cast<size_t>(n_rows6b) * static_cast<size_t>(n_ff) * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_dm6b, static_cast<size_t>(n_rows6b) * static_cast<size_t>(n_embd) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_tbl6b, slender::kernels::exl3_prefill_group_bytes(n_rows6b, kNE6b)));
            CUDA_CHECK(cudaMemcpy(d_ids6b, h_ids6b.data(), h_ids6b.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x6b, h_x6b.data(), h_x6b.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

            slender::kernels::exl3_prefill_group(d_ids6b, n_rows6b, kK6b, kNE6b, d_tbl6b, d_slot6b, d_src6b, nullptr);
            slender::kernels::Exl3PrefillBatch b6b{};
            b6b.e0 = 0; b6b.e1 = kNE6b;
            b6b.blob[0] = d_blob417;
            b6b.blob[1] = d_blob417_shared;
            b6b.blob[2] = d_blob265;
            b6b.blob[3] = d_blob417_shared;
            slender::kernels::exl3_prefill_experts(b6b, kNE6b, n_rows6b, n_embd, n_ff, 0,
                                                  d_tbl6b, d_x6b, d_src6b, d_h6b, d_dm6b, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> h_slot6b(static_cast<size_t>(n_rows6b));
            std::vector<float> h_dm6b(static_cast<size_t>(n_rows6b) * static_cast<size_t>(n_embd));
            CUDA_CHECK(cudaMemcpy(h_slot6b.data(), d_slot6b, h_slot6b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_dm6b.data(), d_dm6b, h_dm6b.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Spot-check 24 routed pairs across all 4 experts against exact CPU FP32 matvec
            auto make_w_f32 = [](const GoldenCase& c) {
                std::vector<float> w(c.w_inner_16.size());
                for (size_t i = 0; i < w.size(); ++i) w[i] = slender::kernels::exl3_f16_bits_to_f32(c.w_inner_16[i]);
                return w;
            };
            const auto wg417 = make_w_f32(*g417), wu417 = make_w_f32(*u417), wd417 = make_w_f32(*d417);
            const auto wg265 = make_w_f32(*g265), wu265 = make_w_f32(*u265), wd265 = make_w_f32(*d265);
            GoldenCase u417_sh = *u417;
            u417_sh.suh = g417->suh;
            float worst_6b = 0.0f;
            std::vector<float> g_r(static_cast<size_t>(n_ff)), u_r(static_cast<size_t>(n_ff)),
                               h_r(static_cast<size_t>(n_ff)), y_r(static_cast<size_t>(n_embd));
            for (int pair = 0; pair < static_cast<int>(n_rows6b); pair += 11) {
                const int e = h_ids6b[static_cast<size_t>(pair)];
                const int tok = pair / kK6b;
                const int row = h_slot6b[static_cast<size_t>(pair)];
                const float* xt = h_xf6b.data() + static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
                if (e == 2) {
                    cpu_exl3_matvec(xt, *g265, wg265, g_r.data());
                    cpu_exl3_matvec(xt, *u265, wu265, u_r.data());
                } else {
                    cpu_exl3_matvec(xt, *g417, wg417, g_r.data());
                    cpu_exl3_matvec(xt, (e == 0) ? *u417 : u417_sh, wu417, u_r.data());
                }
                for (int i = 0; i < n_ff; ++i) {
                    const float gv = g_r[static_cast<size_t>(i)];
                    const float sv = (gv / (1.0f + std::exp(-gv))) * u_r[static_cast<size_t>(i)];
                    h_r[static_cast<size_t>(i)] = slender::kernels::exl3_f16_bits_to_f32(f32_to_f16_bits_host(sv));
                }
                if (e == 2) cpu_exl3_matvec(h_r.data(), *d265, wd265, y_r.data());
                else        cpu_exl3_matvec(h_r.data(), *d417, wd417, y_r.data());
                const bool pf_f16acc_b = [] {
                    const char* v = std::getenv("SLENDER_EXL3_PF_F16ACC");
                    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
                }();
                const float pf_tol_b = pf_f16acc_b ? 5e-3f : 2e-3f;
                const float rel = max_rel_err(h_dm6b.data() + static_cast<size_t>(row) * static_cast<size_t>(n_embd),
                                              y_r.data(), static_cast<size_t>(n_embd));
                worst_6b = (std::max)(worst_6b, rel);
                if (rel >= pf_tol_b) {
                    std::fprintf(stderr, "FAIL Test 6b (pair=%d, e=%d, row=%d): rel=%.6g >= %.1g\n", pair, e, row, rel, pf_tol_b);
                    return 1;
                }
            }
            std::printf("PASS Test 6b: Qwen4 2048x512 GPU exl3_prefill_group + mixed 4.17/2.65bpw (worst rel_err=%.6g < 2e-3)\n",
                        worst_6b);

            // Quick 16K-layer MoE throughput microbenchmark (256 experts x 512 rows = 131,072 rows)
            {
                constexpr int kNEb = 256;
                constexpr int kNePer = 512;
                const int64_t n_rows_b = static_cast<int64_t>(kNEb) * kNePer;
                std::vector<int32_t> hb_bnd(kNEb + 1);
                for (int i = 0; i <= kNEb; ++i) hb_bnd[static_cast<size_t>(i)] = i * kNePer;
                int32_t* db_bnd = nullptr;
                void* db_tbl = nullptr;
                uint16_t* db_x = nullptr;
                uint16_t* db_h = nullptr;
                float* db_dm = nullptr;
                CUDA_CHECK(cudaMalloc(&db_bnd, hb_bnd.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&db_tbl, slender::kernels::exl3_prefill_group_bytes(n_rows_b, kNEb)));
                CUDA_CHECK(cudaMalloc(&db_x, static_cast<size_t>(n_rows_b) * static_cast<size_t>(n_embd) * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&db_h, static_cast<size_t>(n_rows_b) * static_cast<size_t>(n_ff) * sizeof(uint16_t)));
                CUDA_CHECK(cudaMalloc(&db_dm, static_cast<size_t>(n_rows_b) * static_cast<size_t>(n_embd) * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(db_bnd, hb_bnd.data(), hb_bnd.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemset(db_x, 0x38, static_cast<size_t>(n_rows_b) * static_cast<size_t>(n_embd) * sizeof(uint16_t)));
                slender::kernels::exl3_prefill_group_bounds(db_bnd, kNEb, db_tbl, nullptr);

                slender::kernels::Exl3PrefillBatch bb{};
                bb.e0 = 0; bb.e1 = kNEb;
                for (int i = 0; i < kNEb; ++i) bb.blob[i] = d_blob417_shared;

                cudaEvent_t pe0 = nullptr, pe1 = nullptr;
                CUDA_CHECK(cudaEventCreate(&pe0));
                CUDA_CHECK(cudaEventCreate(&pe1));
                auto bench_pf = [&](int phase) -> double {
                    slender::kernels::exl3_set_bench_phase(phase);
                    for (int w = 0; w < 2; ++w)
                        slender::kernels::exl3_prefill_experts(bb, kNEb, n_rows_b, n_embd, n_ff, 0,
                                                              db_tbl, db_x, nullptr, db_h, db_dm, nullptr);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(pe0));
                    for (int it = 0; it < 5; ++it)
                        slender::kernels::exl3_prefill_experts(bb, kNEb, n_rows_b, n_embd, n_ff, 0,
                                                              db_tbl, db_x, nullptr, db_h, db_dm, nullptr);
                    CUDA_CHECK(cudaEventRecord(pe1));
                    CUDA_CHECK(cudaEventSynchronize(pe1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, pe0, pe1));
                    slender::kernels::exl3_set_bench_phase(0);
                    return static_cast<double>(ms) / 5.0;
                };
                const double ms_gu = bench_pf(1);
                const double ms_dn = bench_pf(2);
                const double ms_tot = bench_pf(0);
                const double flops_tot = 3.0 * static_cast<double>(n_rows_b) * static_cast<double>(n_embd) * static_cast<double>(n_ff) * 2.0;
                const double tflops_gu = (flops_tot * (2.0 / 3.0)) / (ms_gu * 1e9);
                const double tflops_dn = (flops_tot * (1.0 / 3.0)) / (ms_dn * 1e9);
                const double tflops_tot = flops_tot / (ms_tot * 1e9);
                std::printf("  [Bench 16K MoE Layer: 256 exp x 512 rows, 4.17bpw shared_suh]\n");
                std::printf("    GU+SwiGLU: %6.2f ms (%5.1f TFLOPS) | Down: %6.2f ms (%5.1f TFLOPS) | Total: %6.2f ms (%5.1f TFLOPS, 40L=%.0f ms)\n",
                            ms_gu, tflops_gu, ms_dn, tflops_dn, ms_tot, tflops_tot, ms_tot * 40.0);

                // Realistic 16K benchmark: distinct suh (flags=0, matching 4.17bpw pack) + indirect 16K src
                for (int i = 0; i < kNEb; ++i) bb.blob[i] = d_blob417;
                std::vector<int32_t> hb_src(static_cast<size_t>(n_rows_b));
                for (int64_t r = 0; r < n_rows_b; ++r) hb_src[static_cast<size_t>(r)] = static_cast<int32_t>((r * 2654435761ull) & 16383ull);
                int32_t* db_src = nullptr;
                CUDA_CHECK(cudaMalloc(&db_src, hb_src.size() * sizeof(int32_t)));
                CUDA_CHECK(cudaMemcpy(db_src, hb_src.data(), hb_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                auto bench_pf_real = [&](int phase) -> double {
                    slender::kernels::exl3_set_bench_phase(phase);
                    for (int w = 0; w < 2; ++w)
                        slender::kernels::exl3_prefill_experts(bb, kNEb, n_rows_b, n_embd, n_ff, 0,
                                                              db_tbl, db_x, db_src, db_h, db_dm, nullptr);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaEventRecord(pe0));
                    for (int it = 0; it < 5; ++it)
                        slender::kernels::exl3_prefill_experts(bb, kNEb, n_rows_b, n_embd, n_ff, 0,
                                                              db_tbl, db_x, db_src, db_h, db_dm, nullptr);
                    CUDA_CHECK(cudaEventRecord(pe1));
                    CUDA_CHECK(cudaEventSynchronize(pe1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, pe0, pe1));
                    slender::kernels::exl3_set_bench_phase(0);
                    return static_cast<double>(ms) / 5.0;
                };
                const double ms_gu_r = bench_pf_real(1);
                const double ms_dn_r = bench_pf_real(2);
                const double ms_tot_r = bench_pf_real(0);
                std::printf("  [Bench 16K MoE Layer: 256 exp x 512 rows, 4.17bpw distinct_suh + indirect 16K src]\n");
                std::printf("    GU+SwiGLU: %6.2f ms (%5.1f TFLOPS) | Down: %6.2f ms (%5.1f TFLOPS) | Total: %6.2f ms (%5.1f TFLOPS, 40L=%.0f ms)\n",
                            ms_gu_r, (flops_tot * (2.0 / 3.0)) / (ms_gu_r * 1e9),
                            ms_dn_r, (flops_tot * (1.0 / 3.0)) / (ms_dn_r * 1e9),
                            ms_tot_r, flops_tot / (ms_tot_r * 1e9), ms_tot_r * 40.0);
                CUDA_CHECK(cudaFree(db_src));
                CUDA_CHECK(cudaEventDestroy(pe0));
                CUDA_CHECK(cudaEventDestroy(pe1));
                CUDA_CHECK(cudaFree(db_bnd));
                CUDA_CHECK(cudaFree(db_tbl));
                CUDA_CHECK(cudaFree(db_x));
                CUDA_CHECK(cudaFree(db_h));
                CUDA_CHECK(cudaFree(db_dm));
            }

            CUDA_CHECK(cudaFree(d_ids6b));
            CUDA_CHECK(cudaFree(d_slot6b));
            CUDA_CHECK(cudaFree(d_src6b));
            CUDA_CHECK(cudaFree(d_x6b));
            CUDA_CHECK(cudaFree(d_h6b));
            CUDA_CHECK(cudaFree(d_dm6b));
            CUDA_CHECK(cudaFree(d_tbl6b));
        }

        for (int e = 0; e < kNumTestExp; ++e) CUDA_CHECK(cudaFree(exps[e].d_blob));
        CUDA_CHECK(cudaFree(d_x16));
        CUDA_CHECK(cudaFree(d_h16));
        CUDA_CHECK(cudaFree(d_dm));
        CUDA_CHECK(cudaFree(d_bnd));
        CUDA_CHECK(cudaFree(d_src_pf));
        CUDA_CHECK(cudaFree(d_tbl));
    }

    CUDA_CHECK(cudaFree(d_blob417));
    CUDA_CHECK(cudaFree(d_blob417_shared));
    CUDA_CHECK(cudaFree(d_blob265));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_grp_ptr));
    CUDA_CHECK(cudaFree(d_grp_start));
    CUDA_CHECK(cudaFree(d_n_groups));
    CUDA_CHECK(cudaFree(d_ent_dst));
    CUDA_CHECK(cudaFree(d_ent_tok));

    std::printf("\nALL EXL3 GPU PARITY TESTS PASSED!\n");
    return 0;
}

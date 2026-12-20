// src/kernels/lora_parity_test.cpp - standalone GPU parity test for LoRA kernels & GGUF LoraSet loader.
//
// Verifies against exact FP32 CPU reference (using F16-quantized weights matching device inputs):
//   1. lora_add_f32            (r = {1, 2, 8, 32}, T = {1, 4, 8, 64}, single & stacked multi-adapter, strided)
//   2. lora_embd_add_f32       (r = {1, 2, 8, 32}, T = {1, 4, 8, 64}, single & stacked multi-adapter)
//   3. lora_moe_grouped_add    (x_by_tok=true gate/up + x_by_tok=false down, r = {1, 2, 8, 32}, T = {1, 4, 8})
//   4. lora_prefill_add_f16    (r = {1, 2, 8, 32}, T = {1, 4, 8, 64}, single uniform & stacked non-uniform)
//   5. lora_prefill_add_bf16   (r = {1, 2, 8, 32}, T = {1, 4, 8, 64}, single & stacked)
//   6. lora_moe_prefill_add    (FP32 & F16 inputs, src_idx & interleaved out_col_stride=2, r={1,2,8,32}, T={1,4,8,64})
//   7. LoraSet::load           (synthetic GGUF v3 single + stacked multi-adapter round-trip: dense + embd + 3D MoE)

#include "slender/core/lora.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/lora.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace core = slender::core;
namespace k = slender::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void ckb(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cuBLAS error in %s: %d\n", what, static_cast<int>(st));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, (std::max)(n, size_t(1)) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) {
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

void check(bool ok, const char* what, double worst = -1.0) {
    if (worst >= 0.0) {
        std::printf("  %-62s max_abs=%.3e  %s\n", what, worst, ok ? "ok" : "FAIL");
    } else {
        std::printf("  %-62s %s\n", what, ok ? "ok" : "FAIL");
    }
    if (!ok) ++g_fail;
}

std::vector<uint16_t> make_f16_vec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = k::f16_from_f32(nd(rng));
    return out;
}

std::vector<float> make_f32_vec(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = nd(rng);
    return out;
}

// Helper to build a synthetic GGUF v3 LoRA file on disk.
struct SynthTensor {
    std::string name;
    std::vector<uint64_t> shape;
    uint32_t type = 1;  // 0=F32, 1=F16, 30=BF16
    std::vector<uint8_t> bytes;
};

void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const size_t p = buf.size();
    buf.resize(p + 4);
    std::memcpy(buf.data() + p, &v, 4);
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const size_t p = buf.size();
    buf.resize(p + 8);
    std::memcpy(buf.data() + p, &v, 8);
}
void write_f32(std::vector<uint8_t>& buf, float v) {
    const size_t p = buf.size();
    buf.resize(p + 4);
    std::memcpy(buf.data() + p, &v, 4);
}
void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, static_cast<uint64_t>(s.size()));
    const size_t p = buf.size();
    buf.resize(p + s.size());
    if (!s.empty()) std::memcpy(buf.data() + p, s.data(), s.size());
}

bool write_synth_lora_gguf(const std::string& path, const std::string& arch, float alpha,
                           const std::vector<SynthTensor>& tensors) {
    std::vector<uint8_t> buf;
    write_u32(buf, 0x46554747u);   // GGUF magic
    write_u32(buf, 3u);            // version 3
    write_u64(buf, static_cast<uint64_t>(tensors.size()));
    write_u64(buf, 4u);            // 4 KV entries

    // general.type = "adapter" (MetaType::STRING = 8)
    write_str(buf, "general.type");
    write_u32(buf, 8u);
    write_str(buf, "adapter");
    // adapter.type = "lora"
    write_str(buf, "adapter.type");
    write_u32(buf, 8u);
    write_str(buf, "lora");
    // general.architecture = arch
    write_str(buf, "general.architecture");
    write_u32(buf, 8u);
    write_str(buf, arch);
    // adapter.lora.alpha = alpha (MetaType::F32 = 6)
    write_str(buf, "adapter.lora.alpha");
    write_u32(buf, 6u);
    write_f32(buf, alpha);

    // Tensor directory (32-byte aligned offsets)
    uint64_t off = 0;
    std::vector<uint64_t> offsets(tensors.size(), 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        write_str(buf, t.name);
        write_u32(buf, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t d : t.shape) write_u64(buf, d);
        write_u32(buf, t.type);
        offsets[i] = off;
        write_u64(buf, off);
        off = (off + static_cast<uint64_t>(t.bytes.size()) + 31ull) & ~31ull;
    }
    const size_t data_start = (buf.size() + 31u) & ~size_t(31u);
    buf.resize(data_start + static_cast<size_t>(off), 0u);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (!tensors[i].bytes.empty()) {
            std::memcpy(buf.data() + data_start + static_cast<size_t>(offsets[i]),
                        tensors[i].bytes.data(), tensors[i].bytes.size());
        }
    }
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return out.good();
}

void test_dense_f32(std::mt19937& rng) {
    std::printf("1. lora_add_f32\n");
    const int in_dim = 256;
    const int out_dim = 320;
    const int ldx = 264;   // strided
    const int ldy = 336;   // strided
    const int ranks[] = {1, 2, 8, 32};
    const int toks[] = {1, 4, 8, 64};

    for (int stacked = 0; stacked <= 1; ++stacked) {
        for (int r : ranks) {
            std::vector<uint16_t> hA = make_f16_vec(rng, static_cast<size_t>(r) * in_dim, 0.05f);
            std::vector<uint16_t> hBT = make_f16_vec(rng, static_cast<size_t>(r) * out_dim, 0.05f);
            std::vector<float> hS(static_cast<size_t>(r));
            for (int k_i = 0; k_i < r; ++k_i) {
                hS[static_cast<size_t>(k_i)] = stacked ? (0.5f + 0.25f * static_cast<float>(k_i % 3)) : 1.5f;
            }
            uint16_t* dA = dalloc<uint16_t>(hA.size());
            uint16_t* dBT = dalloc<uint16_t>(hBT.size());
            float* dS = dalloc<float>(hS.size());
            up(dA, hA);
            up(dBT, hBT);
            up(dS, hS);

            core::LoraTensor lt;
            lt.in_dim = in_dim;
            lt.out_dim = out_dim;
            lt.rank = r;
            lt.d_a = dA;
            lt.d_b_t = dBT;
            lt.d_scales = dS;
            lt.single_scale = hS[0];
            lt.uniform_scale = (stacked == 0);

            for (int T : toks) {
                std::vector<float> hX = make_f32_vec(rng, static_cast<size_t>(T) * ldx, 0.5f);
                std::vector<float> hY0 = make_f32_vec(rng, static_cast<size_t>(T) * ldy, 0.5f);
                float* dX = dalloc<float>(hX.size());
                float* dY = dalloc<float>(hY0.size());
                float* dH = dalloc<float>(static_cast<size_t>(T) * r);
                up(dX, hX);
                up(dY, hY0);

                k::lora_add_f32(dX, lt, dY, T, dH, ldx, ldy, nullptr);
                ck(cudaDeviceSynchronize(), "lora_add_f32");
                const auto got = down(dY, hY0.size());

                double worst = 0.0;
                for (int t = 0; t < T; ++t) {
                    std::vector<double> hv(static_cast<size_t>(r), 0.0);
                    for (int ri = 0; ri < r; ++ri) {
                        double dot = 0.0;
                        for (int i = 0; i < in_dim; ++i) {
                            dot += static_cast<double>(hX[static_cast<size_t>(t) * ldx + i]) *
                                   static_cast<double>(k::f32_from_f16(hA[static_cast<size_t>(ri) * in_dim + i]));
                        }
                        hv[static_cast<size_t>(ri)] = dot * static_cast<double>(hS[static_cast<size_t>(ri)]);
                    }
                    for (int o = 0; o < out_dim; ++o) {
                        double acc = static_cast<double>(hY0[static_cast<size_t>(t) * ldy + o]);
                        for (int ri = 0; ri < r; ++ri) {
                            acc += hv[static_cast<size_t>(ri)] *
                                   static_cast<double>(k::f32_from_f16(hBT[static_cast<size_t>(ri) * out_dim + o]));
                        }
                        worst = (std::max)(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * ldy + o]) - acc));
                    }
                    // Padding elements past out_dim must stay untouched.
                    for (int o = out_dim; o < ldy; ++o) {
                        worst = (std::max)(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * ldy + o] -
                                                                                hY0[static_cast<size_t>(t) * ldy + o])));
                    }
                }
                char label[128];
                std::snprintf(label, sizeof label, "lora_add_f32 %s r=%d T=%d", stacked ? "stacked" : "single", r, T);
                check(worst < 1e-4, label, worst);

                ck(cudaFree(dX), "free");
                ck(cudaFree(dY), "free");
                ck(cudaFree(dH), "free");
            }
            ck(cudaFree(dA), "free");
            ck(cudaFree(dBT), "free");
            ck(cudaFree(dS), "free");
        }
    }
}

void test_embd_f32(std::mt19937& rng) {
    std::printf("2. lora_embd_add_f32\n");
    const int vocab = 512;
    const int n_embd = 320;
    const int ranks[] = {1, 2, 8, 32};
    const int toks[] = {1, 4, 8, 64};

    for (int r : ranks) {
        std::vector<uint16_t> hA = make_f16_vec(rng, static_cast<size_t>(vocab) * r, 0.1f);
        std::vector<uint16_t> hBT = make_f16_vec(rng, static_cast<size_t>(r) * n_embd, 0.1f);
        std::vector<float> hS(static_cast<size_t>(r));
        for (int ri = 0; ri < r; ++ri) hS[static_cast<size_t>(ri)] = 0.75f + 0.25f * static_cast<float>(ri % 2);
        uint16_t* dA = dalloc<uint16_t>(hA.size());
        uint16_t* dBT = dalloc<uint16_t>(hBT.size());
        float* dS = dalloc<float>(hS.size());
        up(dA, hA);
        up(dBT, hBT);
        up(dS, hS);

        core::LoraTensor lt;
        lt.in_dim = vocab;
        lt.out_dim = n_embd;
        lt.rank = r;
        lt.d_a = dA;
        lt.d_b_t = dBT;
        lt.d_scales = dS;
        lt.single_scale = hS[0];
        lt.uniform_scale = (r == 1);

        for (int T : toks) {
            std::vector<int32_t> hTok(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) hTok[static_cast<size_t>(t)] = static_cast<int32_t>(rng() % static_cast<uint32_t>(vocab));
            std::vector<float> hEmb0 = make_f32_vec(rng, static_cast<size_t>(T) * n_embd, 0.5f);
            int32_t* dTok = dalloc<int32_t>(hTok.size());
            float* dEmb = dalloc<float>(hEmb0.size());
            up(dTok, hTok);
            up(dEmb, hEmb0);

            k::lora_embd_add_f32(dTok, lt, dEmb, T, nullptr);
            ck(cudaDeviceSynchronize(), "lora_embd_add_f32");
            const auto got = down(dEmb, hEmb0.size());

            double worst = 0.0;
            for (int t = 0; t < T; ++t) {
                const int tid = hTok[static_cast<size_t>(t)];
                for (int d = 0; d < n_embd; ++d) {
                    double acc = static_cast<double>(hEmb0[static_cast<size_t>(t) * n_embd + d]);
                    for (int ri = 0; ri < r; ++ri) {
                        const double a = static_cast<double>(k::f32_from_f16(hA[static_cast<size_t>(tid) * r + ri])) *
                                         static_cast<double>(hS[static_cast<size_t>(ri)]);
                        const double b = static_cast<double>(k::f32_from_f16(hBT[static_cast<size_t>(ri) * n_embd + d]));
                        acc += a * b;
                    }
                    worst = (std::max)(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * n_embd + d]) - acc));
                }
            }
            char label[128];
            std::snprintf(label, sizeof label, "lora_embd_add_f32 r=%d T=%d", r, T);
            check(worst < 1e-4, label, worst);

            ck(cudaFree(dTok), "free");
            ck(cudaFree(dEmb), "free");
        }
        ck(cudaFree(dA), "free");
        ck(cudaFree(dBT), "free");
        ck(cudaFree(dS), "free");
    }
}

void test_moe_grouped(std::mt19937& rng) {
    std::printf("3. lora_moe_grouped_add (gate/up + down)\n");
    const int n_expert = 16;
    const int K = 4;
    const int ranks[] = {1, 2, 8, 32};
    const int toks[] = {1, 4, 8};

    for (int mode = 0; mode < 2; ++mode) {
        const bool x_by_tok = (mode == 0);
        const int in_dim = x_by_tok ? 256 : 128;
        const int out_dim = x_by_tok ? 128 : 256;

        for (int r : ranks) {
            std::vector<uint16_t> hA = make_f16_vec(rng, static_cast<size_t>(n_expert) * r * in_dim, 0.05f);
            std::vector<uint16_t> hBT = make_f16_vec(rng, static_cast<size_t>(n_expert) * r * out_dim, 0.05f);
            std::vector<float> hS(static_cast<size_t>(r));
            for (int ri = 0; ri < r; ++ri) hS[static_cast<size_t>(ri)] = 0.5f + 0.3f * static_cast<float>(ri % 3);
            uint16_t* dA = dalloc<uint16_t>(hA.size());
            uint16_t* dBT = dalloc<uint16_t>(hBT.size());
            float* dS = dalloc<float>(hS.size());
            up(dA, hA);
            up(dBT, hBT);
            up(dS, hS);

            core::LoraMoeTensor lt;
            lt.in_dim = in_dim;
            lt.out_dim = out_dim;
            lt.rank = r;
            lt.n_expert = n_expert;
            lt.d_a = dA;
            lt.d_b_t = dBT;
            lt.d_scales = dS;

            for (int T : toks) {
                const int n_ent = T * K;
                // Generate routed expert IDs per (token, k) and group by expert id (matching verify.cpp)
                std::vector<int32_t> ent_ids(static_cast<size_t>(n_ent));
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j < K; ++j) {
                        ent_ids[static_cast<size_t>(t * K + j)] = static_cast<int32_t>((t * 3 + j * 5) % n_expert);
                    }
                }
                std::vector<int32_t> grp_start, ent_tok, ent_dst;
                grp_start.push_back(0);
                for (int e = 0; e < n_expert; ++e) {
                    const int s0 = static_cast<int>(ent_dst.size());
                    for (int t = 0; t < T; ++t) {
                        for (int j = 0; j < K; ++j) {
                            const int dst = t * K + j;
                            if (ent_ids[static_cast<size_t>(dst)] == e) {
                                ent_tok.push_back(t);
                                ent_dst.push_back(dst);
                            }
                        }
                    }
                    if (static_cast<int>(ent_dst.size()) > s0) {
                        grp_start.push_back(static_cast<int>(ent_dst.size()));
                    }
                }
                const int ng = static_cast<int>(grp_start.size()) - 1;
                const int cap_groups = ng + 4;   // test inactive trailing CTAs too
                const std::vector<int32_t> h_ng = {ng};

                const int x_rows_n = x_by_tok ? T : n_ent;
                std::vector<float> hX = make_f32_vec(rng, static_cast<size_t>(x_rows_n) * in_dim, 0.5f);
                std::vector<float> hY0 = make_f32_vec(rng, static_cast<size_t>(n_ent) * out_dim, 0.5f);

                float* dX = dalloc<float>(hX.size());
                float* dY = dalloc<float>(hY0.size());
                int32_t* dTok = dalloc<int32_t>(ent_tok.size());
                int32_t* dDst = dalloc<int32_t>(ent_dst.size());
                int32_t* dGs = dalloc<int32_t>(grp_start.size());
                int32_t* dNg = dalloc<int32_t>(1);
                int32_t* dIds = dalloc<int32_t>(ent_ids.size());
                up(dX, hX);
                up(dY, hY0);
                up(dTok, ent_tok);
                up(dDst, ent_dst);
                up(dGs, grp_start);
                up(dNg, h_ng);
                up(dIds, ent_ids);

                k::lora_moe_grouped_add(dX, x_by_tok, dTok, dDst, dGs, dNg, dIds, cap_groups, lt, dY, out_dim, nullptr);
                ck(cudaDeviceSynchronize(), "lora_moe_grouped_add");
                const auto got = down(dY, hY0.size());

                std::vector<double> ref(hY0.size());
                for (size_t i = 0; i < hY0.size(); ++i) ref[i] = static_cast<double>(hY0[i]);
                for (int g = 0; g < ng; ++g) {
                    const int s0 = grp_start[static_cast<size_t>(g)];
                    const int s1 = grp_start[static_cast<size_t>(g + 1)];
                    const int e = ent_ids[static_cast<size_t>(ent_dst[static_cast<size_t>(s0)])];
                    for (int idx = s0; idx < s1; ++idx) {
                        const int xr = x_by_tok ? ent_tok[static_cast<size_t>(idx)] : idx;
                        const int yr = x_by_tok ? idx : ent_dst[static_cast<size_t>(idx)];
                        std::vector<double> hv(static_cast<size_t>(r), 0.0);
                        for (int ri = 0; ri < r; ++ri) {
                            double dot = 0.0;
                            const size_t aoff = (static_cast<size_t>(e) * r + ri) * in_dim;
                            for (int i = 0; i < in_dim; ++i) {
                                dot += static_cast<double>(hX[static_cast<size_t>(xr) * in_dim + i]) *
                                       static_cast<double>(k::f32_from_f16(hA[aoff + i]));
                            }
                            hv[static_cast<size_t>(ri)] = dot * static_cast<double>(hS[static_cast<size_t>(ri)]);
                        }
                        for (int o = 0; o < out_dim; ++o) {
                            double acc = 0.0;
                            for (int ri = 0; ri < r; ++ri) {
                                const size_t boff = (static_cast<size_t>(e) * r + ri) * out_dim;
                                acc += hv[static_cast<size_t>(ri)] *
                                       static_cast<double>(k::f32_from_f16(hBT[boff + o]));
                            }
                            ref[static_cast<size_t>(yr) * out_dim + o] += acc;
                        }
                    }
                }

                double worst = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    worst = (std::max)(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
                }
                char label[128];
                std::snprintf(label, sizeof label, "lora_moe_grouped_add %s r=%d T=%d",
                              x_by_tok ? "gate/up" : "down", r, T);
                check(worst < 1e-4, label, worst);

                ck(cudaFree(dX), "free");
                ck(cudaFree(dY), "free");
                ck(cudaFree(dTok), "free");
                ck(cudaFree(dDst), "free");
                ck(cudaFree(dGs), "free");
                ck(cudaFree(dNg), "free");
                ck(cudaFree(dIds), "free");
            }
            ck(cudaFree(dA), "free");
            ck(cudaFree(dBT), "free");
            ck(cudaFree(dS), "free");
        }
    }
}

void test_prefill_dense(std::mt19937& rng, cublasHandle_t blas) {
    std::printf("4. lora_prefill_add_f16 & lora_prefill_add_bf16\n");
    const int in_dim = 256;
    const int out_dim = 320;
    const int ldx = 264;
    const int ldy = 336;
    const int ranks[] = {1, 2, 8, 32};
    const int toks[] = {1, 4, 8, 64};

    for (int is_bf16 = 0; is_bf16 <= 1; ++is_bf16) {
        for (int stacked = 0; stacked <= 1; ++stacked) {
            for (int r : ranks) {
                std::vector<uint16_t> hA = make_f16_vec(rng, static_cast<size_t>(r) * in_dim, 0.03f);
                std::vector<uint16_t> hBT = make_f16_vec(rng, static_cast<size_t>(r) * out_dim, 0.03f);
                std::vector<float> hS(static_cast<size_t>(r));
                for (int ri = 0; ri < r; ++ri) {
                    hS[static_cast<size_t>(ri)] = stacked ? (0.4f + 0.3f * static_cast<float>(ri % 3)) : 0.75f;
                }
                uint16_t* dA = dalloc<uint16_t>(hA.size());
                uint16_t* dBT = dalloc<uint16_t>(hBT.size());
                float* dS = dalloc<float>(hS.size());
                up(dA, hA);
                up(dBT, hBT);
                up(dS, hS);

                core::LoraTensor lt;
                lt.in_dim = in_dim;
                lt.out_dim = out_dim;
                lt.rank = r;
                lt.d_a = dA;
                lt.d_b_t = dBT;
                lt.d_scales = dS;
                lt.single_scale = hS[0];
                lt.uniform_scale = (stacked == 0);

                for (int T : toks) {
                    std::vector<uint16_t> hX16(static_cast<size_t>(T) * ldx);
                    std::normal_distribution<float> nd(0.0f, 0.25f);
                    for (size_t i = 0; i < hX16.size(); ++i) {
                        hX16[i] = is_bf16 ? k::bf16_from_f32(nd(rng)) : k::f16_from_f32(nd(rng));
                    }
                    std::vector<float> hY0 = make_f32_vec(rng, static_cast<size_t>(T) * ldy, 0.25f);

                    uint16_t* dX = dalloc<uint16_t>(hX16.size());
                    float* dY = dalloc<float>(hY0.size());
                    uint16_t* dH = dalloc<uint16_t>(static_cast<size_t>(T) * r);
                    up(dX, hX16);
                    up(dY, hY0);

                    if (is_bf16) {
                        k::lora_prefill_add_bf16(dX, lt, dY, T, dH, ldx, ldy, blas, nullptr);
                    } else {
                        k::lora_prefill_add_f16(dX, lt, dY, T, dH, ldx, ldy, blas, nullptr);
                    }
                    ck(cudaDeviceSynchronize(), "lora_prefill_add");
                    const auto got = down(dY, hY0.size());

                    double worst = 0.0;
                    for (int t = 0; t < T; ++t) {
                        std::vector<double> hv(static_cast<size_t>(r), 0.0);
                        for (int ri = 0; ri < r; ++ri) {
                            double dot = 0.0;
                            for (int i = 0; i < in_dim; ++i) {
                                const uint16_t raw = hX16[static_cast<size_t>(t) * ldx + i];
                                const double xv = is_bf16 ? static_cast<double>(k::f32_from_bf16(raw))
                                                          : static_cast<double>(k::f32_from_f16(raw));
                                dot += xv * static_cast<double>(k::f32_from_f16(hA[static_cast<size_t>(ri) * in_dim + i]));
                            }
                            hv[static_cast<size_t>(ri)] = dot * static_cast<double>(hS[static_cast<size_t>(ri)]);
                        }
                        for (int o = 0; o < out_dim; ++o) {
                            double acc = static_cast<double>(hY0[static_cast<size_t>(t) * ldy + o]);
                            for (int ri = 0; ri < r; ++ri) {
                                acc += hv[static_cast<size_t>(ri)] *
                                       static_cast<double>(k::f32_from_f16(hBT[static_cast<size_t>(ri) * out_dim + o]));
                            }
                            worst = (std::max)(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * ldy + o]) - acc));
                        }
                    }
                    char label[128];
                    std::snprintf(label, sizeof label, "lora_prefill_add_%s %s r=%d T=%d",
                                  is_bf16 ? "bf16" : "f16", stacked ? "stacked" : "single", r, T);
                    check(worst < 1e-4, label, worst);

                    ck(cudaFree(dX), "free");
                    ck(cudaFree(dY), "free");
                    ck(cudaFree(dH), "free");
                }
                ck(cudaFree(dA), "free");
                ck(cudaFree(dBT), "free");
                ck(cudaFree(dS), "free");
            }
        }
    }
}

void test_moe_prefill(std::mt19937& rng) {
    std::printf("5. lora_moe_prefill_add (FP32 & F16, src_idx + interleaved)\n");
    const int n_expert = 12;
    const int in_dim = 192;
    const int out_dim = 128;
    const int ranks[] = {1, 2, 8, 32};
    const int toks[] = {1, 4, 8, 64};

    for (int x_f16 = 0; x_f16 <= 1; ++x_f16) {
        const int col_stride = x_f16 ? 2 : 1;   // test interleaved GU on F16, contiguous on FP32
        const int ldy = out_dim * col_stride;
        for (int r : ranks) {
            std::vector<uint16_t> hA = make_f16_vec(rng, static_cast<size_t>(n_expert) * r * in_dim, 0.04f);
            std::vector<uint16_t> hBT = make_f16_vec(rng, static_cast<size_t>(n_expert) * r * out_dim, 0.04f);
            std::vector<float> hS(static_cast<size_t>(r));
            for (int ri = 0; ri < r; ++ri) hS[static_cast<size_t>(ri)] = 0.5f + 0.25f * static_cast<float>(ri % 2);
            uint16_t* dA = dalloc<uint16_t>(hA.size());
            uint16_t* dBT = dalloc<uint16_t>(hBT.size());
            float* dS = dalloc<float>(hS.size());
            up(dA, hA);
            up(dBT, hBT);
            up(dS, hS);

            core::LoraMoeTensor lt;
            lt.in_dim = in_dim;
            lt.out_dim = out_dim;
            lt.rank = r;
            lt.n_expert = n_expert;
            lt.d_a = dA;
            lt.d_b_t = dBT;
            lt.d_scales = dS;

            for (int T : toks) {
                const int n_groups = (std::min)(T, 6);
                std::vector<int32_t> hEids(static_cast<size_t>(n_groups));
                std::vector<int32_t> hBounds(static_cast<size_t>(n_groups) + 1, 0);
                for (int g = 0; g < n_groups; ++g) {
                    hEids[static_cast<size_t>(g)] = (g * 5 + 1) % n_expert;
                    hBounds[static_cast<size_t>(g + 1)] = (T * (g + 1)) / n_groups;
                }
                std::vector<int32_t> hSrc(static_cast<size_t>(T));
                for (int i = 0; i < T; ++i) hSrc[static_cast<size_t>(i)] = (T - 1) - i;

                std::vector<float> hXf = make_f32_vec(rng, static_cast<size_t>(T) * in_dim, 0.4f);
                std::vector<uint16_t> hXh(hXf.size());
                for (size_t i = 0; i < hXf.size(); ++i) hXh[i] = k::f16_from_f32(hXf[i]);
                std::vector<float> hY0 = make_f32_vec(rng, static_cast<size_t>(T) * ldy, 0.4f);

                void* dX = nullptr;
                if (x_f16) {
                    uint16_t* dx16 = dalloc<uint16_t>(hXh.size());
                    up(dx16, hXh);
                    dX = dx16;
                } else {
                    float* dx32 = dalloc<float>(hXf.size());
                    up(dx32, hXf);
                    dX = dx32;
                }
                float* dY = dalloc<float>(hY0.size());
                int32_t* dEids = dalloc<int32_t>(hEids.size());
                int32_t* dBounds = dalloc<int32_t>(hBounds.size());
                int32_t* dSrc = dalloc<int32_t>(hSrc.size());
                up(dY, hY0);
                up(dEids, hEids);
                up(dBounds, hBounds);
                up(dSrc, hSrc);

                // For col_stride=2, test offset +1 (the "up" interleaved slot!)
                const int col_off = (col_stride == 2) ? 1 : 0;
                k::lora_moe_prefill_add(dX, x_f16 != 0, dEids, dBounds, n_groups, lt,
                                        dY + col_off, in_dim, ldy, nullptr,
                                        x_f16 ? nullptr : dSrc, col_stride, 0, 0);
                ck(cudaDeviceSynchronize(), "lora_moe_prefill_add");
                const auto got = down(dY, hY0.size());

                std::vector<double> ref(hY0.size());
                for (size_t i = 0; i < hY0.size(); ++i) ref[i] = static_cast<double>(hY0[i]);
                for (int g = 0; g < n_groups; ++g) {
                    const int e = hEids[static_cast<size_t>(g)];
                    for (int row = hBounds[static_cast<size_t>(g)]; row < hBounds[static_cast<size_t>(g + 1)]; ++row) {
                        const int xr = x_f16 ? row : hSrc[static_cast<size_t>(row)];
                        std::vector<double> hv(static_cast<size_t>(r), 0.0);
                        for (int ri = 0; ri < r; ++ri) {
                            double dot = 0.0;
                            const size_t aoff = (static_cast<size_t>(e) * r + ri) * in_dim;
                            for (int i = 0; i < in_dim; ++i) {
                                const double xv = x_f16 ? static_cast<double>(k::f32_from_f16(hXh[static_cast<size_t>(xr) * in_dim + i]))
                                                        : static_cast<double>(hXf[static_cast<size_t>(xr) * in_dim + i]);
                                dot += xv * static_cast<double>(k::f32_from_f16(hA[aoff + i]));
                            }
                            hv[static_cast<size_t>(ri)] = dot * static_cast<double>(hS[static_cast<size_t>(ri)]);
                        }
                        for (int o = 0; o < out_dim; ++o) {
                            double acc = 0.0;
                            for (int ri = 0; ri < r; ++ri) {
                                const size_t boff = (static_cast<size_t>(e) * r + ri) * out_dim;
                                acc += hv[static_cast<size_t>(ri)] *
                                       static_cast<double>(k::f32_from_f16(hBT[boff + o]));
                            }
                            ref[static_cast<size_t>(row) * ldy + col_off + static_cast<size_t>(o) * col_stride] += acc;
                        }
                    }
                }

                double worst = 0.0;
                for (size_t i = 0; i < got.size(); ++i) {
                    worst = (std::max)(worst, std::fabs(static_cast<double>(got[i]) - ref[i]));
                }
                char label[128];
                std::snprintf(label, sizeof label, "lora_moe_prefill_add %s r=%d T=%d",
                              x_f16 ? "f16/interleaved" : "f32/src_idx", r, T);
                check(worst < 1e-4, label, worst);

                ck(cudaFree(dX), "free");
                ck(cudaFree(dY), "free");
                ck(cudaFree(dEids), "free");
                ck(cudaFree(dBounds), "free");
                ck(cudaFree(dSrc), "free");
            }
            ck(cudaFree(dA), "free");
            ck(cudaFree(dBT), "free");
            ck(cudaFree(dS), "free");
        }
    }
}

void test_gguf_loader_roundtrip(std::mt19937& rng) {
    std::printf("6. LoraSet::load synthetic GGUF v3 stacked round-trip\n");
    const std::string p1 = "lora_parity_tmp_1.gguf";
    const std::string p2 = "lora_parity_tmp_2.gguf";

    const int in_d = 64, out_d = 96, r1 = 2, r2 = 4;
    const int vocab = 32, ne = 4;
    const float alpha1 = 4.0f, scale1 = 0.5f;   // eff = 0.5 * 4/2 = 1.0
    const float alpha2 = 8.0f, scale2 = 0.75f;  // eff = 0.75 * 8/4 = 1.5

    // Dense blk.0.attn_qkv.weight (F16 in file1, BF16 in file2)
    auto a1 = make_f16_vec(rng, static_cast<size_t>(r1) * in_d, 0.1f);
    auto b1 = make_f16_vec(rng, static_cast<size_t>(out_d) * r1, 0.1f);   // GGUF [r1, out_d] -> memory [out_d][r1]
    auto a2_f = make_f32_vec(rng, static_cast<size_t>(r2) * in_d, 0.1f);
    auto b2_f = make_f32_vec(rng, static_cast<size_t>(out_d) * r2, 0.1f);
    std::vector<uint16_t> a2_bf(a2_f.size()), b2_bf(b2_f.size());
    for (size_t i = 0; i < a2_f.size(); ++i) a2_bf[i] = k::bf16_from_f32(a2_f[i]);
    for (size_t i = 0; i < b2_f.size(); ++i) b2_bf[i] = k::bf16_from_f32(b2_f[i]);

    // Flipped token_embd.weight in file1: lora_a [r1, vocab] (memory [vocab][r1]), lora_b [r1, in_d] (memory [in_d][r1])
    auto ea1 = make_f16_vec(rng, static_cast<size_t>(vocab) * r1, 0.1f);
    auto eb1 = make_f16_vec(rng, static_cast<size_t>(in_d) * r1, 0.1f);

    // 3D MoE blk.0.ffn_gate_exps.weight in file1 (F16)
    auto ma1 = make_f16_vec(rng, static_cast<size_t>(ne) * r1 * in_d, 0.1f);
    auto mb1 = make_f16_vec(rng, static_cast<size_t>(ne) * out_d * r1, 0.1f);

    auto to_bytes_u16 = [](const std::vector<uint16_t>& v) {
        std::vector<uint8_t> b(v.size() * 2);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };

    std::vector<SynthTensor> t1 = {
        {"blk.0.attn_qkv.weight.lora_a", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r1)}, 1u, to_bytes_u16(a1)},
        {"blk.0.attn_qkv.weight.lora_b", {static_cast<uint64_t>(r1), static_cast<uint64_t>(out_d)}, 1u, to_bytes_u16(b1)},
        {"token_embd.weight.lora_a", {static_cast<uint64_t>(r1), static_cast<uint64_t>(vocab)}, 1u, to_bytes_u16(ea1)},
        {"token_embd.weight.lora_b", {static_cast<uint64_t>(r1), static_cast<uint64_t>(in_d)}, 1u, to_bytes_u16(eb1)},
        {"blk.0.ffn_gate_exps.weight.lora_a", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r1), static_cast<uint64_t>(ne)}, 1u, to_bytes_u16(ma1)},
        {"blk.0.ffn_gate_exps.weight.lora_b", {static_cast<uint64_t>(r1), static_cast<uint64_t>(out_d), static_cast<uint64_t>(ne)}, 1u, to_bytes_u16(mb1)},
    };
    std::vector<SynthTensor> t2 = {
        {"blk.0.attn_qkv.weight.lora_a", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(r2)}, 30u, to_bytes_u16(a2_bf)},
        {"blk.0.attn_qkv.weight.lora_b", {static_cast<uint64_t>(r2), static_cast<uint64_t>(out_d)}, 30u, to_bytes_u16(b2_bf)},
    };

    const bool w_ok = write_synth_lora_gguf(p1, "qwen4exp", alpha1, t1) &&
                      write_synth_lora_gguf(p2, "qwen4exp", alpha2, t2);
    check(w_ok, "write synthetic GGUF v3 LoRA files");

    core::LoraSet ls;
    std::string err;
    const bool load_ok = ls.load({{p1, scale1}, {p2, scale2}}, "qwen4exp", 4, err);
    if (!load_ok) std::fprintf(stderr, "LoraSet::load error: %s\n", err.c_str());
    check(load_ok, "LoraSet::load stacked 2 files");
    check(!ls.empty() && ls.has_any_moe() && ls.max_rank() == (r1 + r2) && ls.digest() != 0 && ls.vram_bytes() > 0,
          "LoraSet metadata/digest/vram_bytes");
    check(ls.layer(0) != nullptr && ls.layer(1) == nullptr && ls.layer(0)->attn_qkv != nullptr &&
          ls.layer(0)->moe.gate != nullptr && ls.token_embd() != nullptr,
          "LoraSet layer/token_embd/moe pointers");

    // Verify stacked blk.0.attn_qkv.weight GPU output against exact CPU reference!
    if (load_ok && ls.layer(0) && ls.layer(0)->attn_qkv) {
        const core::LoraTensor& lt = *ls.layer(0)->attn_qkv;
        check(!lt.uniform_scale && lt.rank == r1 + r2, "stacked adapter non-uniform scale detected");
        const int T = 4;
        auto hX = make_f32_vec(rng, static_cast<size_t>(T) * in_d, 0.5f);
        std::vector<float> hY(static_cast<size_t>(T) * out_d, 0.0f);
        float* dX = dalloc<float>(hX.size());
        float* dY = dalloc<float>(hY.size());
        float* dH = dalloc<float>(static_cast<size_t>(T) * lt.rank);
        up(dX, hX);
        up(dY, hY);
        k::lora_add_f32(dX, lt, dY, T, dH, in_d, out_d, nullptr);
        ck(cudaDeviceSynchronize(), "loaded lora_add_f32");
        const auto got = down(dY, hY.size());

        const double eff1 = static_cast<double>(scale1 * (alpha1 / r1));
        const double eff2 = static_cast<double>(scale2 * (alpha2 / r2));
        double worst = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int o = 0; o < out_d; ++o) {
                double ref = 0.0;
                for (int ri = 0; ri < r1; ++ri) {
                    double dot = 0.0;
                    for (int i = 0; i < in_d; ++i)
                        dot += hX[static_cast<size_t>(t) * in_d + i] * k::f32_from_f16(a1[static_cast<size_t>(ri) * in_d + i]);
                    ref += (dot * eff1) * k::f32_from_f16(b1[static_cast<size_t>(o) * r1 + ri]);
                }
                for (int ri = 0; ri < r2; ++ri) {
                    double dot = 0.0;
                    for (int i = 0; i < in_d; ++i) {
                        const float av = k::f32_from_f16(k::f16_from_f32(k::f32_from_bf16(a2_bf[static_cast<size_t>(ri) * in_d + i])));
                        dot += hX[static_cast<size_t>(t) * in_d + i] * av;
                    }
                    const float bv = k::f32_from_f16(k::f16_from_f32(k::f32_from_bf16(b2_bf[static_cast<size_t>(o) * r2 + ri])));
                    ref += (dot * eff2) * bv;
                }
                worst = (std::max)(worst, std::fabs(static_cast<double>(got[static_cast<size_t>(t) * out_d + o]) - ref));
            }
        }
        check(worst < 1e-4, "LoraSet::load stacked dense parity", worst);
        ck(cudaFree(dX), "free");
        ck(cudaFree(dY), "free");
        ck(cudaFree(dH), "free");
    }

    // Verify architecture mismatch rejection
    core::LoraSet bad;
    std::string bad_err;
    const bool rejected = !bad.load({{p1, 1.0f}}, "wrong_arch", 4, bad_err);
    check(rejected && !bad_err.empty(), "LoraSet::load rejects architecture mismatch");

    std::remove(p1.c_str());
    std::remove(p2.c_str());
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("lora_parity_test: no GPU available, skipping\n");
        return 77;
    }

    cublasHandle_t blas = nullptr;
    ckb(cublasCreate(&blas), "cublasCreate");

    std::mt19937 rng(20261207u);
    test_dense_f32(rng);
    test_embd_f32(rng);
    test_moe_grouped(rng);
    test_prefill_dense(rng, blas);
    test_moe_prefill(rng);
    test_gguf_loader_roundtrip(rng);

    ckb(cublasDestroy(blas), "cublasDestroy");
    std::printf(g_fail ? "lora_parity_test: %d FAILED\n" : "lora_parity_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

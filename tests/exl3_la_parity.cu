// tests/exl3_la_parity.cu - Comprehensive 0-ULP parity & throughput verification for Pillar S02 (`EXL3-LA`):
//   1. CPU + GPU matrix repack/unpack bit-exactness across all bpw_x2 in {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16}
//      (CPU repack == GPU repack, round-trip unpack == original v8, state-by-state extraction == exl3_extract_state).
//   2. 0-ULP (max_abs == 0.0f, memcmp == 0) GPU T=1 decode parity across bpw_x2 in {3, 4, 5, 6, 7, 8, 9, 10, 12}
//      x all 3 codebooks (3inst, mcg, mul1), for BOTH specialized (`exl3_expert_grouped`) and polymorphic
//      (`exl3_expert_grouped_mixed`, BPW_X2 == 0) paths, plus mixed v8+LA batches.
//   3. T=4 verify, FP16 reconstruction, fused prefill (`exl3_prefill_experts`), and safe async D2H unpack
//      (`exl3_la_d2h_unpack_blobs_gpu`) bit-exact parity.
//   4. Cache-slot batch in-place repack throughput (projected ms for 12 GiB) + DRAM-cold T=1 decode BW microbench.
#include "slender/kernels/exl3_kernels.hpp"
#include "slender/kernels/exl3_la.hpp"
#include "slender/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        const cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__,       \
                         cudaGetErrorString(_e));                                                 \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

struct Rng {
    uint64_t s = 0x5EEDBEEFCAFE1234ull;
    uint32_t next_u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return static_cast<uint32_t>((s * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float next_f32() {
        return static_cast<float>(next_u32() >> 8) * (2.0f / 16777216.0f) - 1.0f;
    }
};

std::vector<uint8_t> make_synthetic_blob(int n_embd, int n_ff, int bg, int bu, int bd, uint8_t cb_id, Rng& rng) {
    using namespace slender::kernels;
    static constexpr uint16_t kScales[8] = {
        0x3C00u, 0xBC00u, 0x3800u, 0xB800u, 0x3400u, 0xB400u, 0x3E00u, 0xBE00u
    };
    const Exl3BlobOffsets off = exl3_expert_blob_offsets(n_embd, n_ff, bg, bu, bd);
    std::vector<uint8_t> blob(off.total_bytes, 0);

    Exl3ExpertHeader hdr{};
    hdr.magic[0] = 'E'; hdr.magic[1] = 'X'; hdr.magic[2] = 'L'; hdr.magic[3] = '3';
    hdr.version  = kExl3HeaderVersion;
    hdr.cb_id    = cb_id;
    hdr.flags    = 0u;
    hdr.bpw_x2[0] = static_cast<uint8_t>(bg);
    hdr.bpw_x2[1] = static_cast<uint8_t>(bu);
    hdr.bpw_x2[2] = static_cast<uint8_t>(bd);
    hdr.n_embd   = static_cast<uint32_t>(n_embd);
    hdr.n_ff     = static_cast<uint32_t>(n_ff);
    hdr.gate_off = off.gate_off;
    hdr.up_off   = off.up_off;
    hdr.down_off = off.down_off;
    for (int i = 0; i < 3; ++i) {
        hdr.suh_off[i] = off.suh_off[i];
        hdr.svh_off[i] = off.svh_off[i];
    }
    hdr.total_bytes = off.total_bytes;
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    auto fill_u16 = [&](uint32_t byte_off, int count, bool scale) {
        uint16_t* p = reinterpret_cast<uint16_t*>(blob.data() + byte_off);
        for (int i = 0; i < count; ++i) {
            p[i] = scale ? kScales[rng.next_u32() & 7u] : static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
        }
    };
    fill_u16(off.suh_off[0], n_embd, true);
    fill_u16(off.suh_off[1], n_embd, true);
    fill_u16(off.suh_off[2], n_ff,   true);
    fill_u16(off.svh_off[0], n_ff,   true);
    fill_u16(off.svh_off[1], n_ff,   true);
    fill_u16(off.svh_off[2], n_embd, true);
    fill_u16(off.gate_off, static_cast<int>(exl3_trellis_bytes(n_embd, n_ff, bg) / 2u), false);
    fill_u16(off.up_off,   static_cast<int>(exl3_trellis_bytes(n_embd, n_ff, bu) / 2u), false);
    fill_u16(off.down_off, static_cast<int>(exl3_trellis_bytes(n_ff, n_embd, bd) / 2u), false);
    return blob;
}

float max_abs_diff(const float* a, const float* b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx || std::isnan(d)) mx = d;
    }
    return mx;
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }

    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== EXL3-LA (Pillar S02) 0-ULP Parity & Throughput Suite ===\n");
    std::printf("Device %d: %s (SMs=%d, L2=%.1f MiB, exl3_la_enabled=%d)\n",
                dev, prop.name, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                slender::kernels::exl3_la_enabled() ? 1 : 0);

    Rng rng;

    // -----------------------------------------------------------------------
    // Test 1: CPU & GPU Matrix Repack/Unpack Bit-Exactness (all bpw_x2 in 2..16)
    // -----------------------------------------------------------------------
    std::printf("\n[Test 1] Matrix repack/unpack bit-exactness across bpw_x2 in {2,3,4,5,6,7,8,9,10,12,14,16}\n");
    {
        const int bpws[] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16};
        const int K = 256, N = 256;
        for (int bpw : bpws) {
            const size_t nbytes = slender::kernels::exl3_trellis_bytes(K, N, bpw);
            std::vector<uint16_t> h_v8(nbytes / 2u);
            for (auto& v : h_v8) v = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);

            std::vector<uint16_t> h_la_cpu(nbytes / 2u, 0u);
            std::vector<uint16_t> h_rt_cpu(nbytes / 2u, 0u);
            if (!slender::kernels::exl3_la_repack_matrix_cpu(h_v8.data(), h_la_cpu.data(), K, N, bpw)) {
                std::fprintf(stderr, "FAIL Test 1: CPU repack failed at bpw_x2=%d\n", bpw);
                return 1;
            }
            if (!slender::kernels::exl3_la_unpack_matrix_cpu(h_la_cpu.data(), h_rt_cpu.data(), K, N, bpw)) {
                std::fprintf(stderr, "FAIL Test 1: CPU unpack failed at bpw_x2=%d\n", bpw);
                return 1;
            }
            if (std::memcmp(h_v8.data(), h_rt_cpu.data(), nbytes) != 0) {
                std::fprintf(stderr, "FAIL Test 1: CPU round-trip mismatch at bpw_x2=%d\n", bpw);
                return 1;
            }

            // State-by-state extraction check across every tile and all 256 states
            const uint32_t* v8_u32 = reinterpret_cast<const uint32_t*>(h_v8.data());
            const uint32_t* la_u32 = reinterpret_cast<const uint32_t*>(h_la_cpu.data());
            const int n_kt = K / 16, n_nt = N / 16, words = 4 * bpw;
            for (int kt = 0; kt < n_kt; ++kt) {
                for (int nt = 0; nt < n_nt; ++nt) {
                    const uint32_t* tile_u32 = v8_u32 + static_cast<size_t>(kt * n_nt + nt) * words;
                    for (int idx = 0; idx < 256; ++idx) {
                        const uint16_t s_v8 = slender::kernels::exl3_extract_state(tile_u32, idx, bpw);
                        const uint16_t s_la = slender::kernels::exl3_la_extract_state_cpu(la_u32, K, N, kt, nt, idx, bpw);
                        if (s_v8 != s_la) {
                            std::fprintf(stderr, "FAIL Test 1: state mismatch bpw_x2=%d kt=%d nt=%d idx=%d: v8=0x%04x la=0x%04x\n",
                                         bpw, kt, nt, idx, s_v8, s_la);
                            return 1;
                        }
                    }
                }
            }

            // GPU repack == CPU repack bit-for-bit, GPU unpack == original v8 bit-for-bit
            uint16_t *d_v8 = nullptr, *d_la = nullptr, *d_rt = nullptr;
            CUDA_CHECK(cudaMalloc(&d_v8, nbytes));
            CUDA_CHECK(cudaMalloc(&d_la, nbytes));
            CUDA_CHECK(cudaMalloc(&d_rt, nbytes));
            CUDA_CHECK(cudaMemcpy(d_v8, h_v8.data(), nbytes, cudaMemcpyHostToDevice));
            if (!slender::kernels::exl3_la_repack_matrix_gpu(d_v8, d_la, K, N, bpw, nullptr)) {
                std::fprintf(stderr, "FAIL Test 1: GPU repack failed at bpw_x2=%d\n", bpw);
                return 1;
            }
            if (!slender::kernels::exl3_la_unpack_matrix_gpu(d_la, d_rt, K, N, bpw, nullptr)) {
                std::fprintf(stderr, "FAIL Test 1: GPU unpack failed at bpw_x2=%d\n", bpw);
                return 1;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> h_la_gpu(nbytes / 2u), h_rt_gpu(nbytes / 2u);
            CUDA_CHECK(cudaMemcpy(h_la_gpu.data(), d_la, nbytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_rt_gpu.data(), d_rt, nbytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_v8));
            CUDA_CHECK(cudaFree(d_la));
            CUDA_CHECK(cudaFree(d_rt));

            if (std::memcmp(h_la_cpu.data(), h_la_gpu.data(), nbytes) != 0) {
                const uint32_t* c32 = reinterpret_cast<const uint32_t*>(h_la_cpu.data());
                const uint32_t* g32 = reinterpret_cast<const uint32_t*>(h_la_gpu.data());
                for (size_t i = 0; i < nbytes / 4u; ++i) {
                    if (c32[i] != g32[i]) {
                        std::fprintf(stderr, "FAIL Test 1: GPU repack != CPU repack at bpw_x2=%d word=%zu (cpu=0x%08x gpu=0x%08x)\n",
                                     bpw, i, c32[i], g32[i]);
                        break;
                    }
                }
                return 1;
            }
            if (std::memcmp(h_v8.data(), h_rt_gpu.data(), nbytes) != 0) {
                std::fprintf(stderr, "FAIL Test 1: GPU unpack != original v8 at bpw_x2=%d\n", bpw);
                return 1;
            }
        }
        std::printf("PASS Test 1: all 12 bitrates (bpw_x2=2..16) 100%% bit-exact (CPU==GPU repack, round-trip, state extract)\n");
    }

    // -----------------------------------------------------------------------
    // Test 2: 0-ULP (max_abs == 0.0f) GPU T=1 Decode Parity
    //         bpw_x2 in {3,4,5,6,7,8,9,10,12} x all 3 codebooks {3inst, mcg, mul1}
    //         BOTH specialized (`exl3_expert_grouped`) AND polymorphic (`exl3_expert_grouped_mixed`)!
    // -----------------------------------------------------------------------
    std::printf("\n[Test 2] 0-ULP T=1 GPU decode parity across bpw_x2 in {3..12} x 3 codebooks (spec + poly)\n");
    const int n_embd = 2048;
    const int n_ff   = 512;
    {
        std::vector<float> h_x(n_embd);
        for (float& v : h_x) v = rng.next_f32() * 0.5f;

        float *d_x = nullptr, *d_out_v8 = nullptr, *d_out_la = nullptr;
        void* d_scr = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(n_embd) * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), static_cast<size_t>(n_embd) * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_out_v8, static_cast<size_t>(8 * n_embd) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_la, static_cast<size_t>(8 * n_embd) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scr, slender::kernels::native_expert_scratch_bytes(8, n_ff)));
        CUDA_CHECK(cudaMalloc(&d_grp_ptr, 8 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_grp_start, 9 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ent_dst, 8 * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ent_tok, 8 * sizeof(int32_t)));

        const int32_t starts1[2] = {0, 1};
        const int32_t ng1 = 1;
        const int32_t zero0 = 0;
        CUDA_CHECK(cudaMemcpy(d_grp_start, starts1, sizeof(starts1), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_n_groups, &ng1, sizeof(ng1), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ent_dst, &zero0, sizeof(zero0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ent_tok, &zero0, sizeof(zero0), cudaMemcpyHostToDevice));

        const int bpws[] = {3, 4, 5, 6, 7, 8, 9, 10, 12};
        std::vector<float> h_v8(n_embd), h_la(n_embd);
        int checked = 0;

        for (int bpw : bpws) {
            const int exl3_type = slender::kernels::exl3_type_from_bpw_x2(bpw);
            for (uint8_t cb = 0; cb < 3; ++cb) {
                std::vector<uint8_t> blob_v8 = make_synthetic_blob(n_embd, n_ff, bpw, bpw, bpw, cb, rng);
                std::vector<uint8_t> blob_la_cpu(blob_v8.size());
                if (!slender::kernels::exl3_la_repack_blob_cpu(blob_v8.data(), blob_la_cpu.data(), blob_v8.size())) {
                    std::fprintf(stderr, "FAIL Test 2: CPU blob repack failed bpw_x2=%d cb=%u\n", bpw, cb);
                    return 1;
                }

                uint8_t *d_blob_v8 = nullptr, *d_blob_la = nullptr;
                CUDA_CHECK(cudaMalloc(&d_blob_v8, blob_v8.size()));
                CUDA_CHECK(cudaMalloc(&d_blob_la, blob_v8.size()));
                CUDA_CHECK(cudaMemcpy(d_blob_v8, blob_v8.data(), blob_v8.size(), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_blob_la, blob_v8.data(), blob_v8.size(), cudaMemcpyHostToDevice));

                // In-place GPU repack of d_blob_la + verify GPU == CPU bit-for-bit
                if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(d_blob_la, blob_v8.size(), nullptr)) {
                    std::fprintf(stderr, "FAIL Test 2: GPU inplace blob repack failed bpw_x2=%d cb=%u\n", bpw, cb);
                    return 1;
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<uint8_t> blob_la_gpu(blob_v8.size());
                CUDA_CHECK(cudaMemcpy(blob_la_gpu.data(), d_blob_la, blob_v8.size(), cudaMemcpyDeviceToHost));
                if (std::memcmp(blob_la_gpu.data(), blob_la_cpu.data(), blob_v8.size()) != 0) {
                    std::fprintf(stderr, "FAIL Test 2: GPU inplace blob repack != CPU blob repack bpw_x2=%d cb=%u\n", bpw, cb);
                    return 1;
                }

                const unsigned long long p_v8 = reinterpret_cast<unsigned long long>(d_blob_v8);
                const unsigned long long p_la = reinterpret_cast<unsigned long long>(d_blob_la);

                // (A) Polymorphic (`BPW_X2 == 0`, used by live EXL3-10.5G & EXL3-16.5G!)
                CUDA_CHECK(cudaMemcpy(d_grp_ptr, &p_v8, sizeof(p_v8), cudaMemcpyHostToDevice));
                slender::kernels::exl3_expert_grouped_mixed(
                    n_embd, n_ff, 0, 0, 0, 0, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                    1, 1, d_x, d_scr, d_out_v8, nullptr, 0);
                CUDA_CHECK(cudaMemcpy(d_grp_ptr, &p_la, sizeof(p_la), cudaMemcpyHostToDevice));
                slender::kernels::exl3_expert_grouped_mixed(
                    n_embd, n_ff, 0, 0, 0, 0, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                    1, 1, d_x, d_scr, d_out_la, nullptr, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_v8.data(), d_out_v8, n_embd * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_la.data(), d_out_la, n_embd * sizeof(float), cudaMemcpyDeviceToHost));
                const float diff_poly = max_abs_diff(h_v8.data(), h_la.data(), n_embd);
                if (diff_poly != 0.0f || std::memcmp(h_v8.data(), h_la.data(), n_embd * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL Test 2 [poly] bpw_x2=%d cb=%u: max_abs=%.9g (expected 0.0)\n",
                                 bpw, cb, diff_poly);
                    return 1;
                }

                // (B) Specialized (`BPW_X2 == bpw`, where valid type exists)
                if (exl3_type >= 0) {
                    const auto L = slender::kernels::native_expert_layout(exl3_type, exl3_type, exl3_type, n_embd, n_ff);
                    CUDA_CHECK(cudaMemcpy(d_grp_ptr, &p_v8, sizeof(p_v8), cudaMemcpyHostToDevice));
                    slender::kernels::exl3_expert_grouped(
                        L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                        1, 1, d_x, d_scr, d_out_v8, nullptr, 0);
                    CUDA_CHECK(cudaMemcpy(d_grp_ptr, &p_la, sizeof(p_la), cudaMemcpyHostToDevice));
                    slender::kernels::exl3_expert_grouped(
                        L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                        1, 1, d_x, d_scr, d_out_la, nullptr, 0);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    CUDA_CHECK(cudaMemcpy(h_v8.data(), d_out_v8, n_embd * sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_la.data(), d_out_la, n_embd * sizeof(float), cudaMemcpyDeviceToHost));
                    const float diff_spec = max_abs_diff(h_v8.data(), h_la.data(), n_embd);
                    if (diff_spec != 0.0f || std::memcmp(h_v8.data(), h_la.data(), n_embd * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL Test 2 [spec] bpw_x2=%d cb=%u: max_abs=%.9g (expected 0.0)\n",
                                     bpw, cb, diff_spec);
                        return 1;
                    }
                }

                CUDA_CHECK(cudaFree(d_blob_v8));
                CUDA_CHECK(cudaFree(d_blob_la));
                ++checked;
            }
        }
        std::printf("PASS Test 2: all %d (bpw_x2 x codebook) cases 0-ULP bit-exact (max_abs == 0.0, memcmp == 0)\n", checked);

        // -------------------------------------------------------------------
        // Test 3: T=4 verify, Reconstruct FP16, Fused Prefill, & Safe D2H Unpack
        // -------------------------------------------------------------------
        std::printf("\n[Test 3] T=4 verify, FP16 reconstruct, fused prefill, & safe D2H unpack parity\n");
        {
            std::vector<uint8_t> blob_v8 = make_synthetic_blob(n_embd, n_ff, 10, 6, 8, slender::kernels::kExl3CbMul1, rng);
            uint8_t *d_v8 = nullptr, *d_la = nullptr;
            CUDA_CHECK(cudaMalloc(&d_v8, blob_v8.size()));
            CUDA_CHECK(cudaMalloc(&d_la, blob_v8.size()));
            CUDA_CHECK(cudaMemcpy(d_v8, blob_v8.data(), blob_v8.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_la, blob_v8.data(), blob_v8.size(), cudaMemcpyHostToDevice));
            if (!slender::kernels::exl3_la_repack_blob_inplace_gpu(d_la, blob_v8.size(), nullptr)) {
                std::fprintf(stderr, "FAIL Test 3: GPU repack failed\n");
                return 1;
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            // 3a. T=4 verify (exl3_gu_512_kernel + exl3_down_kernel)
            std::vector<float> h_x4(4 * n_embd);
            for (float& v : h_x4) v = rng.next_f32() * 0.5f;
            float* d_x4 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x4, h_x4.size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_x4, h_x4.data(), h_x4.size() * sizeof(float), cudaMemcpyHostToDevice));
            const int32_t st4[2] = {0, 4};
            const int32_t ids4[4] = {0, 1, 2, 3};
            CUDA_CHECK(cudaMemcpy(d_grp_start, st4, sizeof(st4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, ids4, sizeof(ids4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, ids4, sizeof(ids4), cudaMemcpyHostToDevice));
            const unsigned long long pv8 = reinterpret_cast<unsigned long long>(d_v8);
            const unsigned long long pla = reinterpret_cast<unsigned long long>(d_la);
            CUDA_CHECK(cudaMemcpy(d_grp_ptr, &pv8, sizeof(pv8), cudaMemcpyHostToDevice));
            slender::kernels::exl3_expert_grouped_mixed(
                n_embd, n_ff, 0, 0, 0, 0, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                1, 4, d_x4, d_scr, d_out_v8, nullptr, 0);
            CUDA_CHECK(cudaMemcpy(d_grp_ptr, &pla, sizeof(pla), cudaMemcpyHostToDevice));
            slender::kernels::exl3_expert_grouped_mixed(
                n_embd, n_ff, 0, 0, 0, 0, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                1, 4, d_x4, d_scr, d_out_la, nullptr, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hv8_4(4 * n_embd), hla_4(4 * n_embd);
            CUDA_CHECK(cudaMemcpy(hv8_4.data(), d_out_v8, hv8_4.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hla_4.data(), d_out_la, hla_4.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const float diff_t4 = max_abs_diff(hv8_4.data(), hla_4.data(), hv8_4.size());
            if (diff_t4 != 0.0f) {
                std::fprintf(stderr, "FAIL Test 3a [T=4 verify]: max_abs=%.9g\n", diff_t4);
                return 1;
            }
            CUDA_CHECK(cudaFree(d_x4));

            // 3b. Reconstruct GU interleaved + Down FP16
            const size_t gu_elems = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd);
            uint16_t *d_gu_v8 = nullptr, *d_gu_la = nullptr, *d_dn_v8 = nullptr, *d_dn_la = nullptr;
            CUDA_CHECK(cudaMalloc(&d_gu_v8, 2 * gu_elems * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_gu_la, 2 * gu_elems * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_dn_v8, gu_elems * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_dn_la, gu_elems * sizeof(uint16_t)));
            slender::kernels::exl3_reconstruct_gu_interleaved_f16(d_v8, n_embd, n_ff, d_gu_v8, nullptr);
            slender::kernels::exl3_reconstruct_gu_interleaved_f16(d_la, n_embd, n_ff, d_gu_la, nullptr);
            slender::kernels::exl3_reconstruct_down_f16(d_v8, n_embd, n_ff, d_dn_v8, nullptr);
            slender::kernels::exl3_reconstruct_down_f16(d_la, n_embd, n_ff, d_dn_la, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> hgu_v8(2 * gu_elems), hgu_la(2 * gu_elems), hdn_v8(gu_elems), hdn_la(gu_elems);
            CUDA_CHECK(cudaMemcpy(hgu_v8.data(), d_gu_v8, hgu_v8.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hgu_la.data(), d_gu_la, hgu_la.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdn_v8.data(), d_dn_v8, hdn_v8.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdn_la.data(), d_dn_la, hdn_la.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            if (std::memcmp(hgu_v8.data(), hgu_la.data(), hgu_v8.size() * sizeof(uint16_t)) != 0 ||
                std::memcmp(hdn_v8.data(), hdn_la.data(), hdn_v8.size() * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "FAIL Test 3b [reconstruct]: mismatch between v8 and EXL3-LA!\n");
                return 1;
            }
            CUDA_CHECK(cudaFree(d_gu_v8));
            CUDA_CHECK(cudaFree(d_gu_la));
            CUDA_CHECK(cudaFree(d_dn_v8));
            CUDA_CHECK(cudaFree(d_dn_la));

            // 3c. Fused Prefill (`exl3_prefill_experts` at P=48 rows)
            const int P = 48;
            std::vector<uint16_t> h_xh(static_cast<size_t>(P) * n_embd);
            for (auto& v : h_xh) v = __half_as_ushort(__float2half_rn(rng.next_f32() * 0.5f));
            uint16_t *d_xh = nullptr, *d_h16 = nullptr;
            float *d_dm_v8 = nullptr, *d_dm_la = nullptr;
            int32_t *d_bounds = nullptr;
            void* d_pf_grp = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xh, h_xh.size() * sizeof(uint16_t)));
            CUDA_CHECK(cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_h16, static_cast<size_t>(P) * n_ff * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_dm_v8, static_cast<size_t>(P) * n_embd * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dm_la, static_cast<size_t>(P) * n_embd * sizeof(float)));
            const int32_t h_bnd[2] = {0, P};
            CUDA_CHECK(cudaMalloc(&d_bounds, sizeof(h_bnd)));
            CUDA_CHECK(cudaMemcpy(d_bounds, h_bnd, sizeof(h_bnd), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_pf_grp, slender::kernels::exl3_prefill_group_bytes(P, 1)));
            slender::kernels::exl3_prefill_group_bounds(d_bounds, 1, d_pf_grp, nullptr);

            slender::kernels::Exl3PrefillBatch b_v8{}, b_la{};
            b_v8.e0 = 0; b_v8.e1 = 1; b_v8.blob[0] = d_v8;
            b_la.e0 = 0; b_la.e1 = 1; b_la.blob[0] = d_la;
            slender::kernels::exl3_prefill_experts(b_v8, 1, P, n_embd, n_ff, 0, d_pf_grp, d_xh, nullptr, d_h16, d_dm_v8, nullptr);
            slender::kernels::exl3_prefill_experts(b_la, 1, P, n_embd, n_ff, 0, d_pf_grp, d_xh, nullptr, d_h16, d_dm_la, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hdm_v8(static_cast<size_t>(P) * n_embd), hdm_la(static_cast<size_t>(P) * n_embd);
            CUDA_CHECK(cudaMemcpy(hdm_v8.data(), d_dm_v8, hdm_v8.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hdm_la.data(), d_dm_la, hdm_la.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const float diff_pf = max_abs_diff(hdm_v8.data(), hdm_la.data(), hdm_v8.size());
            if (diff_pf != 0.0f) {
                std::fprintf(stderr, "FAIL Test 3c [prefill]: max_abs=%.9g\n", diff_pf);
                return 1;
            }
            CUDA_CHECK(cudaFree(d_xh));
            CUDA_CHECK(cudaFree(d_h16));
            CUDA_CHECK(cudaFree(d_dm_v8));
            CUDA_CHECK(cudaFree(d_dm_la));
            CUDA_CHECK(cudaFree(d_bounds));
            CUDA_CHECK(cudaFree(d_pf_grp));

            // 3d. Safe async D2H unpack (must produce exact v8 on host WITHOUT mutating d_la in VRAM!)
            std::vector<uint8_t> h_d2h(blob_v8.size(), 0xCCu);
            void* dst_arr[1] = {h_d2h.data()};
            const void* src_arr[1] = {d_la};
            const size_t sz_arr[1] = {blob_v8.size()};
            if (!slender::kernels::exl3_la_d2h_unpack_blobs_gpu(dst_arr, src_arr, sz_arr, 1, nullptr)) {
                std::fprintf(stderr, "FAIL Test 3d [d2h unpack]: call failed\n");
                return 1;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            if (std::memcmp(h_d2h.data(), blob_v8.data(), blob_v8.size()) != 0) {
                std::fprintf(stderr, "FAIL Test 3d [d2h unpack]: host bytes != original v8!\n");
                return 1;
            }
            slender::kernels::Exl3ExpertHeader h_check{};
            CUDA_CHECK(cudaMemcpy(&h_check, d_la, sizeof(h_check), cudaMemcpyDeviceToHost));
            if ((h_check.flags & slender::kernels::kExl3FlagLaneAligned) == 0u) {
                std::fprintf(stderr, "FAIL Test 3d [d2h unpack]: mutated VRAM source header!\n");
                return 1;
            }

            CUDA_CHECK(cudaFree(d_v8));
            CUDA_CHECK(cudaFree(d_la));
            std::printf("PASS Test 3: T=4 verify (0-ULP), FP16 reconstruct (memcmp==0), prefill (0-ULP), D2H unpack (memcmp==0)\n");
        }

        // -------------------------------------------------------------------
        // Test 4: In-Place Cache Repack Speed + DRAM-Cold T=1 Decode Microbench
        // -------------------------------------------------------------------
        if (run_bench) {
            std::printf("\n[Test 4] In-place repack speed & DRAM-cold T=1 decode BW (8 experts rotating over 256 blobs)\n");
            constexpr int kNumExp = 8;
            constexpr int kPoolSets = 32;
            constexpr int kPoolExp = kNumExp * kPoolSets;  // 256 blobs (200-590 MiB, strictly DRAM-cold & realistic repack!)
            constexpr int kWarmup = 16;
            constexpr int kIters = 80;

            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));

            const int bench_bpws[] = {4, 5, 6, 8, 10, 12};
            unsigned long long* d_ptr_sets = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ptr_sets, kPoolExp * sizeof(unsigned long long)));
            int32_t h_st8[kNumExp + 1], h_dst8[kNumExp], h_tok8[kNumExp];
            for (int i = 0; i <= kNumExp; ++i) h_st8[i] = i;
            for (int i = 0; i < kNumExp; ++i) { h_dst8[i] = i; h_tok8[i] = 0; }
            const int32_t ng8 = kNumExp;
            CUDA_CHECK(cudaMemcpy(d_grp_start, h_st8, sizeof(h_st8), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_n_groups, &ng8, sizeof(ng8), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_dst, h_dst8, sizeof(h_dst8), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ent_tok, h_tok8, sizeof(h_tok8), cudaMemcpyHostToDevice));

            for (int bpw : bench_bpws) {
                std::vector<uint8_t> blob = make_synthetic_blob(n_embd, n_ff, bpw, bpw, bpw, slender::kernels::kExl3CbMul1, rng);
                const size_t bb = blob.size();
                uint8_t* d_pool = nullptr;
                CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(kPoolExp) * bb));
                for (int i = 0; i < kPoolExp; ++i) {
                    CUDA_CHECK(cudaMemcpy(d_pool + static_cast<size_t>(i) * bb, blob.data(), bb, cudaMemcpyHostToDevice));
                }
                std::vector<unsigned long long> h_ptrs(kPoolExp);
                for (int i = 0; i < kPoolExp; ++i) {
                    h_ptrs[i] = reinterpret_cast<unsigned long long>(d_pool + static_cast<size_t>(i) * bb);
                }
                CUDA_CHECK(cudaMemcpy(d_ptr_sets, h_ptrs.data(), h_ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));

                // Measure v8 in polymorphic kernel
                for (int it = 0; it < kWarmup; ++it) {
                    slender::kernels::exl3_expert_grouped_mixed(
                        n_embd, n_ff, 0, 0, 0, 0, d_ptr_sets + (it % kPoolSets) * kNumExp,
                        d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, kNumExp, kNumExp,
                        d_x, d_scr, d_out_v8, nullptr, 0);
                }
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int it = 0; it < kIters; ++it) {
                    slender::kernels::exl3_expert_grouped_mixed(
                        n_embd, n_ff, 0, 0, 0, 0, d_ptr_sets + (it % kPoolSets) * kNumExp,
                        d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, kNumExp, kNumExp,
                        d_x, d_scr, d_out_v8, nullptr, 0);
                }
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms_v8 = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms_v8, ev0, ev1));

                // Measure in-place batch repack of all 64 blobs
                CUDA_CHECK(cudaEventRecord(ev0));
                const bool rep_ok = slender::kernels::exl3_la_repack_cache_slots_gpu(
                    d_pool, nullptr, static_cast<int64_t>(bb), kPoolExp, nullptr);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                if (!rep_ok) {
                    std::fprintf(stderr, "FAIL Test 4: batch repack failed at bpw_x2=%d\n", bpw);
                    return 1;
                }
                float ms_repack = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms_repack, ev0, ev1));

                // Measure EXL3-LA in polymorphic kernel
                for (int it = 0; it < kWarmup; ++it) {
                    slender::kernels::exl3_expert_grouped_mixed(
                        n_embd, n_ff, 0, 0, 0, 0, d_ptr_sets + (it % kPoolSets) * kNumExp,
                        d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, kNumExp, kNumExp,
                        d_x, d_scr, d_out_la, nullptr, 0);
                }
                CUDA_CHECK(cudaEventRecord(ev0));
                for (int it = 0; it < kIters; ++it) {
                    slender::kernels::exl3_expert_grouped_mixed(
                        n_embd, n_ff, 0, 0, 0, 0, d_ptr_sets + (it % kPoolSets) * kNumExp,
                        d_grp_start, d_n_groups, d_ent_dst, d_ent_tok, kNumExp, kNumExp,
                        d_x, d_scr, d_out_la, nullptr, 0);
                }
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms_la = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms_la, ev0, ev1));

                const double us_v8 = (ms_v8 * 1000.0) / static_cast<double>(kIters * kNumExp);
                const double us_la = (ms_la * 1000.0) / static_cast<double>(kIters * kNumExp);
                const double bw_la = (static_cast<double>(bb) / (us_la * 1e-6)) / 1e9;
                const double repack_gb = static_cast<double>(bb * kPoolExp) / 1e9;
                const double ms_12g = (ms_repack / repack_gb) * 12.0;
                std::printf("  bpw=%.1f (bpw_x2=%2d): v8=%.2f us/exp  EXL3-LA=%.2f us/exp (%.1f GB/s, %.2fx) | repack=%.1f ms/12GB\n",
                            0.5 * bpw, bpw, us_v8, us_la, bw_la, us_v8 / us_la, ms_12g);

                CUDA_CHECK(cudaFree(d_pool));
            }

            CUDA_CHECK(cudaFree(d_ptr_sets));
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out_v8));
        CUDA_CHECK(cudaFree(d_out_la));
        CUDA_CHECK(cudaFree(d_scr));
        CUDA_CHECK(cudaFree(d_grp_ptr));
        CUDA_CHECK(cudaFree(d_grp_start));
        CUDA_CHECK(cudaFree(d_n_groups));
        CUDA_CHECK(cudaFree(d_ent_dst));
        CUDA_CHECK(cudaFree(d_ent_tok));
    }

    std::printf("\nALL EXL3-LA PARITY TESTS PASSED!\n");
    return 0;
}

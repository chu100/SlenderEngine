// src/kernels/code_strips_cuda_parity.cpp - Phase 2 CUDA parity & RTX 4070 Ti microbenchmark.
#include "slender/kernels/code_strips.hpp"
#include "slender/kernels/code_strips_cuda.hpp"
#include "slender/kernels/int_groups.hpp"

#include <cuda_runtime.h>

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

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error [%s]: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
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

float max_rel_or_abs(const std::vector<float>& got, const std::vector<float>& ref) {
    float mx = 0.0f;
    for (size_t i = 0; i < got.size(); ++i) {
        const float d = std::fabs(got[i] - ref[i]);
        const float denom = std::fmax(1.0f, std::fabs(ref[i]));
        const float r = d / denom;
        if (r > mx) mx = r;
    }
    return mx;
}

void run_parity_case(const char* name, const IntGroups& d, const StripLayout& l,
                     const std::vector<uint8_t>& buf, int64_t m, float tol_w4a16, float tol_i8a,
                     cudaStream_t stream) {
    std::mt19937 rng(static_cast<unsigned>(100 + m * 17));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> hx(static_cast<size_t>(m * l.cols));
    for (auto& v : hx) v = dist(rng);

    std::vector<float> y_ref(static_cast<size_t>(m * l.rows));
    std::string err;
    if (!cs_gemm_ref(d, l, buf.data(), hx.data(), m, y_ref.data(), err)) {
        std::fprintf(stderr, "FAIL ref [%s]: %s\n", name, err.c_str());
        ++g_fails;
        return;
    }

    uint8_t* d_buf = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xs = nullptr;
    ck(cudaMalloc(&d_buf, buf.size()), "malloc buf");
    ck(cudaMalloc(&d_x, hx.size() * sizeof(float)), "malloc x");
    ck(cudaMalloc(&d_y, y_ref.size() * sizeof(float)), "malloc y");
    ck(cudaMalloc(&d_xq, static_cast<size_t>(m * l.cols) * sizeof(int8_t)), "malloc xq");
    ck(cudaMalloc(&d_xs, static_cast<size_t>(m * (l.cols / 32)) * sizeof(float)), "malloc xs");
    ck(cudaMemcpyAsync(d_buf, buf.data(), buf.size(), cudaMemcpyHostToDevice, stream), "h2d buf");
    ck(cudaMemcpyAsync(d_x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d x");

    std::vector<float> y_got(y_ref.size());
    if (!cs_cuda_gemm_4bit_w4a16(d, l, d_buf, d_x, m, d_y, stream, err)) {
        std::fprintf(stderr, "FAIL w4a16 [%s M=%lld]: %s\n", name, (long long)m, err.c_str());
        ++g_fails;
    } else {
        ck(cudaMemcpyAsync(y_got.data(), d_y, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h y");
        ck(cudaStreamSynchronize(stream), "sync w4a16");
        const float e = max_rel_or_abs(y_got, y_ref);
        std::printf("[%s W4A16 M=%lld] max_err = %.3e (tol=%.1e) %s\n",
                    name, (long long)m, e, tol_w4a16, (e <= tol_w4a16) ? "PASS" : "FAIL");
        if (e > tol_w4a16) ++g_fails;
    }

    if (!cs_cuda_quantize_act_i8(d_x, d_xq, d_xs, m, l.cols, stream, err) ||
        !cs_cuda_gemm_4bit_int8a(d, l, d_buf, d_xq, d_xs, m, d_y, stream, err)) {
        std::fprintf(stderr, "FAIL int8a [%s M=%lld]: %s\n", name, (long long)m, err.c_str());
        ++g_fails;
    } else {
        ck(cudaMemcpyAsync(y_got.data(), d_y, y_got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h y8");
        std::vector<int8_t> hxq(static_cast<size_t>(m * l.cols));
        std::vector<float> hxs(static_cast<size_t>(m * (l.cols / 32)));
        ck(cudaMemcpyAsync(hxq.data(), d_xq, hxq.size() * sizeof(int8_t), cudaMemcpyDeviceToHost, stream), "d2h xq");
        ck(cudaMemcpyAsync(hxs.data(), d_xs, hxs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "d2h xs");
        ck(cudaStreamSynchronize(stream), "sync int8a");

        // Exact kernel parity against CPU ref fed the same dequantized INT8 activation.
        std::vector<float> hxq_f32(static_cast<size_t>(m * l.cols));
        const int64_t nb = l.cols / 32;
        for (int64_t mi = 0; mi < m; ++mi) {
            for (int64_t c = 0; c < l.cols; ++c) {
                hxq_f32[static_cast<size_t>(mi * l.cols + c)] =
                    static_cast<float>(hxq[static_cast<size_t>(mi * l.cols + c)]) *
                    hxs[static_cast<size_t>(mi * nb + (c >> 5))];
            }
        }
        std::vector<float> y_i8_ref(y_ref.size());
        cs_gemm_ref(d, l, buf.data(), hxq_f32.data(), m, y_i8_ref.data(), err);
        const float e_kernel = max_rel_or_abs(y_got, y_i8_ref);
        const float e_e2e = max_rel_or_abs(y_got, y_ref);
        std::printf("[%s INT8a M=%lld] kernel_err = %.3e (tol=%.1e) | vs_fp32 = %.3e %s\n",
                    name, (long long)m, e_kernel, tol_i8a, e_e2e, (e_kernel <= tol_i8a) ? "PASS" : "FAIL");
        if (e_kernel > tol_i8a) ++g_fails;
    }

    cudaFree(d_buf);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_xq);
    cudaFree(d_xs);
}

void run_parity_suite(cudaStream_t stream) {
    std::mt19937 rng(42);
    const int64_t rows = 27;   // non-multiple-of-16 tail
    const int64_t cols = 512;
    std::string err;

    // 1. MXFP4
    {
        std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
        std::vector<uint8_t> scales(static_cast<size_t>(rows * cols / 32));
        for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& s : scales) s = static_cast<uint8_t>(rng() % 12 + 122);
        scales[0] = 0;  // E8M0 0x00 -> 2^-127
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        cs_from_mxfp4(codes.data(), scales.data(), rows, cols, CodeOrder::Col4Interleaved, d, l, buf, err);
        for (int64_t m : {1, 2, 4, 8}) run_parity_case("MXFP4", d, l, buf, m, 1e-4f, 1e-4f, stream);
    }

    // 2. INT4 asym g256 (PreScaleF16)
    {
        const int64_t groups = cols / 256;
        std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
        std::vector<uint16_t> scales(static_cast<size_t>(rows * groups));
        std::vector<uint16_t> offsets(static_cast<size_t>(rows * groups));
        for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (int64_t i = 0; i < rows * groups; ++i) {
            scales[static_cast<size_t>(i)] = f32_to_f16_simple(0.02f + 0.002f * static_cast<float>(rng() % 20));
            offsets[static_cast<size_t>(i)] = f32_to_f16_simple(-8.0f + 0.5f * static_cast<float>(rng() % 32));
        }
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        cs_from_int4_asym_g256(codes.data(), scales.data(), offsets.data(), rows, cols,
                               CodeOrder::Col4Interleaved, d, l, buf, err);
        for (int64_t m : {1, 2, 4, 8}) run_parity_case("INT4_asym_g256", d, l, buf, m, 1e-4f, 1e-4f, stream);
    }

    // 3. NVFP4 (raw UE4M3 + PerMatrix)
    {
        std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
        std::vector<uint8_t> scales(static_cast<size_t>(rows * cols / 16));
        for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
        for (auto& s : scales) s = static_cast<uint8_t>(rng() % 40 + 40);
        IntGroups d;
        StripLayout l;
        std::vector<uint8_t> buf;
        cs_from_nvfp4_modelopt(codes.data(), scales.data(), 0.25f, rows, cols,
                               CodeOrder::Col4Interleaved, d, l, buf, err);
        for (int64_t m : {1, 2, 4, 8}) run_parity_case("NVFP4", d, l, buf, m, 1e-4f, 1e-4f, stream);
    }
}

void run_bench(cudaStream_t stream) {
    // Large matrix (rows=32768, cols=4096 -> 68 MiB codes+scales > 48 MiB L2 on RTX 4070 Ti)
    // to measure true streaming VRAM bandwidth.
    const int64_t rows = 32768;
    const int64_t cols = 4096;
    std::mt19937 rng(7);
    std::vector<uint8_t> codes(static_cast<size_t>(rows * cols / 2));
    std::vector<uint8_t> scales(static_cast<size_t>(rows * cols / 32));
    for (auto& b : codes) b = static_cast<uint8_t>(rng() & 0xFFu);
    for (auto& s : scales) s = static_cast<uint8_t>(rng() % 12 + 122);

    IntGroups d;
    StripLayout l;
    std::vector<uint8_t> buf;
    std::string err;
    cs_from_mxfp4(codes.data(), scales.data(), rows, cols, CodeOrder::Col4Interleaved, d, l, buf, err);

    uint8_t* d_buf = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    int8_t* d_xq = nullptr;
    float* d_xs = nullptr;
    ck(cudaMalloc(&d_buf, buf.size()), "bench buf");
    ck(cudaMalloc(&d_x, static_cast<size_t>(8 * cols) * sizeof(float)), "bench x");
    ck(cudaMalloc(&d_y, static_cast<size_t>(8 * rows) * sizeof(float)), "bench y");
    ck(cudaMalloc(&d_xq, static_cast<size_t>(8 * cols) * sizeof(int8_t)), "bench xq");
    ck(cudaMalloc(&d_xs, static_cast<size_t>(8 * (cols / 32)) * sizeof(float)), "bench xs");
    ck(cudaMemcpyAsync(d_buf, buf.data(), buf.size(), cudaMemcpyHostToDevice, stream), "bench h2d");
    ck(cudaMemsetAsync(d_x, 0, static_cast<size_t>(8 * cols) * sizeof(float), stream), "bench x0");
    ck(cudaMemsetAsync(d_xq, 1, static_cast<size_t>(8 * cols) * sizeof(int8_t), stream), "bench xq1");
    ck(cudaMemsetAsync(d_xs, 0, static_cast<size_t>(8 * (cols / 32)) * sizeof(float), stream), "bench xs0");
    ck(cudaStreamSynchronize(stream), "bench sync");

    const double bytes = static_cast<double>(l.low_codes_bytes + l.scales_bytes);
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");

    const int iters = 40;
    std::printf("\n=== RTX 4070 Ti Streaming Bench (MXFP4 %lldx%lld, weight=%.2f MiB) ===\n",
                (long long)rows, (long long)cols, bytes / (1024.0 * 1024.0));
    for (int64_t m : {1, 2, 4, 8}) {
        // W4A16
        for (int i = 0; i < 5; ++i) cs_cuda_gemm_4bit_w4a16(d, l, d_buf, d_x, m, d_y, stream, err);
        ck(cudaEventRecord(t0, stream), "t0");
        for (int i = 0; i < iters; ++i) cs_cuda_gemm_4bit_w4a16(d, l, d_buf, d_x, m, d_y, stream, err);
        ck(cudaEventRecord(t1, stream), "t1");
        ck(cudaEventSynchronize(t1), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
        const double avg_ms = ms / iters;
        const double gbps = (bytes / 1e9) / (avg_ms / 1e3);
        std::printf("W4A16 M=%lld: %.4f ms/call, %.2f GB/s (%.1f%% of 454 GB/s)\n",
                    (long long)m, avg_ms, gbps, 100.0 * gbps / 454.0);

        // INT8a
        for (int i = 0; i < 5; ++i) cs_cuda_gemm_4bit_int8a(d, l, d_buf, d_xq, d_xs, m, d_y, stream, err);
        ck(cudaEventRecord(t0, stream), "t0");
        for (int i = 0; i < iters; ++i) cs_cuda_gemm_4bit_int8a(d, l, d_buf, d_xq, d_xs, m, d_y, stream, err);
        ck(cudaEventRecord(t1, stream), "t1");
        ck(cudaEventSynchronize(t1), "sync");
        ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
        const double avg_ms8 = ms / iters;
        const double gbps8 = (bytes / 1e9) / (avg_ms8 / 1e3);
        std::printf("INT8a M=%lld: %.4f ms/call, %.2f GB/s (%.1f%% of 454 GB/s)\n",
                    (long long)m, avg_ms8, gbps8, 100.0 * gbps8 / 454.0);
    }

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_buf);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_xq);
    cudaFree(d_xs);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }
    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "create stream");
    run_parity_suite(stream);
    if (do_bench) run_bench(stream);
    cudaStreamDestroy(stream);
    if (g_fails != 0) {
        std::fprintf(stderr, "code_strips_cuda_parity FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("code_strips_cuda_parity PASSED\n");
    return 0;
}

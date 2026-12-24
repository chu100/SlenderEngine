// tests/hip/dense_gemm_hip_parity.cpp - Standalone GPU parity & TFLOP/s micro-benchmark for native
// HIP wave32 FP16/BF16 -> FP32 dense prefill GEMM (v_dot2_f32_f16 + BF16 FMA + skinny N=1..8 DPP)
// vs hipBLAS/rocBLAS reference across real Qwen4-35B-A3B prefill shapes.

#include "slender/kernels/hip_dense_gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

// hipBLAS 3.0 (ROCm 7) removed hipblasDatatype_t: aType/bType/cType now take hipDataType and the GEMM compute type
// takes hipblasComputeType_t.  Keep the ROCm 6 headers working too, where hipblasGemmEx still takes hipblasDatatype_t
// for both.  hipblasVersionMajor comes from hipblas-version.h, which hipblas.h includes.
#if defined(hipblasVersionMajor) && hipblasVersionMajor >= 3
using blas_datatype_t = hipDataType;
#define SLENDER_BLAS_R_16F HIP_R_16F
#define SLENDER_BLAS_R_16B HIP_R_16BF
#define SLENDER_BLAS_R_32F HIP_R_32F
#define SLENDER_BLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#else
using blas_datatype_t = hipblasDatatype_t;
#define SLENDER_BLAS_R_16F HIPBLAS_R_16F
#define SLENDER_BLAS_R_16B HIPBLAS_R_16B
#define SLENDER_BLAS_R_32F HIPBLAS_R_32F
#define SLENDER_BLAS_COMPUTE_32F HIPBLAS_R_32F
#endif

#define CHECK_HIP(call)                                                                                              \
    do {                                                                                                             \
        const hipError_t err = (call);                                                                               \
        if (err != hipSuccess) {                                                                                     \
            std::fprintf(stderr, "%s failed: %s\n", #call, hipGetErrorString(err));                                  \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

#define CHECK_BLAS(call)                                                                                             \
    do {                                                                                                             \
        const hipblasStatus_t st = (call);                                                                           \
        if (st != HIPBLAS_STATUS_SUCCESS) {                                                                          \
            std::fprintf(stderr, "%s failed: status %d\n", #call, static_cast<int>(st));                             \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& rng, float scale) {
    return (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

uint16_t f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct Shape {
    const char* name;
    bool bf16;
    int T;
    int N;
    int K;
    int ldx_pad;
    int ldy_pad;
    float beta;
};

int run_shape(const Shape& sh, hipblasHandle_t blas, hipStream_t stream) {
    const int64_t ldx = sh.K + sh.ldx_pad;
    const int64_t ldy = sh.N + sh.ldy_pad;
    uint32_t rng = 0xCAFEBABEu ^ static_cast<uint32_t>(sh.T * 31 + sh.N * 17 + sh.K + (sh.bf16 ? 7 : 0));

    std::vector<uint16_t> hX(static_cast<size_t>(sh.T) * ldx, 0);
    std::vector<uint16_t> hW(static_cast<size_t>(sh.N) * sh.K, 0);
    std::vector<float> hY0(static_cast<size_t>(sh.T) * ldy, 0.0f);

    const float x_scale = 0.5f;
    const float w_scale = 0.25f / std::sqrt(static_cast<float>(sh.K) / 256.0f);
    for (int t = 0; t < sh.T; ++t) {
        for (int k = 0; k < sh.K; ++k) {
            const float v = rand_sym(rng, x_scale);
            hX[static_cast<size_t>(t) * ldx + k] = sh.bf16 ? f32_to_bf16(v) : f32_to_f16(v);
        }
    }
    for (size_t i = 0; i < hW.size(); ++i) {
        const float v = rand_sym(rng, w_scale);
        hW[i] = sh.bf16 ? f32_to_bf16(v) : f32_to_f16(v);
    }
    if (sh.beta != 0.0f) {
        for (size_t i = 0; i < hY0.size(); ++i) hY0[i] = rand_sym(rng, 1.0f);
    }

    uint16_t *dX = nullptr, *dW = nullptr;
    float *dY_ref = nullptr, *dY_hip = nullptr;
    CHECK_HIP(hipMalloc(&dX, hX.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&dW, hW.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&dY_ref, hY0.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dY_hip, hY0.size() * sizeof(float)));

    CHECK_HIP(hipMemcpy(dX, hX.data(), hX.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dW, hW.data(), hW.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dY_ref, hY0.data(), hY0.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dY_hip, hY0.data(), hY0.size() * sizeof(float), hipMemcpyHostToDevice));

    const float alpha = 1.0f;
    const float beta = sh.beta;
    const blas_datatype_t dt = sh.bf16 ? SLENDER_BLAS_R_16B : SLENDER_BLAS_R_16F;
    CHECK_BLAS(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, sh.N, sh.T, sh.K, &alpha,
                             dW, dt, sh.K, dX, dt, static_cast<int>(ldx), &beta,
                             dY_ref, SLENDER_BLAS_R_32F, static_cast<int>(ldy),
                             SLENDER_BLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

    const bool ok = sh.bf16
                        ? slender::kernels::hip_dense_gemm_bf16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream)
                        : slender::kernels::hip_dense_gemm_f16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream);
    if (!ok) {
        std::fprintf(stderr, "hip_dense_gemm returned false for %s\n", sh.name);
        return 1;
    }
    CHECK_HIP(hipStreamSynchronize(stream));

    std::vector<float> y_ref(hY0.size()), y_hip(hY0.size());
    CHECK_HIP(hipMemcpy(y_ref.data(), dY_ref, y_ref.size() * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(y_hip.data(), dY_hip, y_hip.size() * sizeof(float), hipMemcpyDeviceToHost));

    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (int t = 0; t < sh.T; ++t) {
        for (int n = 0; n < sh.N; ++n) {
            const size_t idx = static_cast<size_t>(t) * ldy + n;
            const double d = static_cast<double>(y_hip[idx]) - static_cast<double>(y_ref[idx]);
            num += d * d;
            den += static_cast<double>(y_ref[idx]) * static_cast<double>(y_ref[idx]);
            if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        }
    }
    const double rel = std::sqrt(num / (std::max)(den, 1e-12));

    // Timing comparison (warmup + timed iterations)
    hipEvent_t e0, e1;
    CHECK_HIP(hipEventCreate(&e0));
    CHECK_HIP(hipEventCreate(&e1));
    // Warm up GPU clocks before timing
    for (int w = 0; w < 3; ++w) {
        if (sh.bf16) {
            slender::kernels::hip_dense_gemm_bf16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream);
        } else {
            slender::kernels::hip_dense_gemm_f16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream);
        }
    }
    CHECK_HIP(hipStreamSynchronize(stream));
    constexpr int kIters = 10;

    CHECK_HIP(hipEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        CHECK_BLAS(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, sh.N, sh.T, sh.K, &alpha,
                                 dW, dt, sh.K, dX, dt, static_cast<int>(ldx), &beta,
                                 dY_ref, SLENDER_BLAS_R_32F, static_cast<int>(ldy),
                                 SLENDER_BLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float blas_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&blas_ms, e0, e1));
    blas_ms /= kIters;

    CHECK_HIP(hipEventRecord(e0, stream));
    for (int it = 0; it < kIters; ++it) {
        if (sh.bf16) {
            slender::kernels::hip_dense_gemm_bf16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream);
        } else {
            slender::kernels::hip_dense_gemm_f16(dX, dW, dY_hip, sh.T, sh.N, sh.K, ldx, ldy, beta, stream);
        }
    }
    CHECK_HIP(hipEventRecord(e1, stream));
    CHECK_HIP(hipEventSynchronize(e1));
    float hip_ms = 0.0f;
    CHECK_HIP(hipEventElapsedTime(&hip_ms, e0, e1));
    hip_ms /= kIters;

    const double flops = 2.0 * static_cast<double>(sh.T) * sh.N * sh.K;
    const double blas_tf = flops / (blas_ms * 1e9);
    const double hip_tf = flops / (hip_ms * 1e9);

    std::printf(
        "%-18s %4s T=%4d N=%4d K=%4d beta=%.0f: rel=%.2e max=%.2e | rocBLAS %.3f ms (%.2f TF/s) vs native %.3f ms (%.2f TF/s) -> %.2fx\n",
        sh.name, sh.bf16 ? "BF16" : "F16", sh.T, sh.N, sh.K, sh.beta, rel, max_abs,
        blas_ms, blas_tf, hip_ms, hip_tf, blas_ms / (std::max)(hip_ms, 1e-4f));

    CHECK_HIP(hipEventDestroy(e0));
    CHECK_HIP(hipEventDestroy(e1));
    CHECK_HIP(hipFree(dX));
    CHECK_HIP(hipFree(dW));
    CHECK_HIP(hipFree(dY_ref));
    CHECK_HIP(hipFree(dY_hip));

    if (rel >= 1e-4) {
        std::fprintf(stderr, "FAIL: %s rel_err %.3e >= 1e-4\n", sh.name, rel);
        return 1;
    }
    return 0;
}

}  // namespace

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
        std::fprintf(stderr, "No HIP device available, skipping\n");
        return 77;
    }
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("Device 0: %s (%s), %d CUs\n", prop.name, prop.gcnArchName, prop.multiProcessorCount);
    if (!slender::kernels::hip_dense_gemm_enabled()) {
        std::fprintf(stderr, "hip_dense_gemm_enabled() is false on this device, skipping\n");
        return 77;
    }

    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));
    hipblasHandle_t blas = nullptr;
    CHECK_BLAS(hipblasCreate(&blas));
    CHECK_BLAS(hipblasSetStream(blas, stream));

    const Shape shapes[] = {
        {"gdn_qkv", false, 2048, 6144, 2048, 0, 0, 0.0f},
        {"gdn_z", false, 2048, 4096, 2048, 0, 0, 0.0f},
        {"gdn_out", false, 2048, 2048, 4096, 0, 0, 0.0f},
        {"qsa_qfull", false, 2048, 8192, 2048, 0, 0, 0.0f},
        {"shared_gu", false, 2048, 512, 2048, 0, 0, 0.0f},
        {"short_prompt", false, 37, 6144, 2048, 0, 64, 1.0f},
        {"hc_down", true, 2048, 256, 8192, 0, 0, 0.0f},
        {"hc_up", true, 2048, 8192, 256, 0, 0, 0.0f},
        {"hc_inject", true, 2048, 4, 8192, 0, 0, 0.0f},
        {"router_bf16", true, 2048, 256, 2048, 0, 0, 0.0f},
        {"hc_down_pad", true, 129, 256, 8192, 64, 16, 1.0f},
    };
    for (const auto& sh : shapes) {
        const int rc = run_shape(sh, blas, stream);
        if (rc != 0) {
            (void) hipblasDestroy(blas);
            (void) hipStreamDestroy(stream);
            return rc;
        }
    }

    CHECK_BLAS(hipblasDestroy(blas));
    CHECK_HIP(hipStreamDestroy(stream));
    std::printf("HIP dense prefill GEMM parity OK!\n");
    return 0;
}

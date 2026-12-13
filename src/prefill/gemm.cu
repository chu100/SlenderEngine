// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/core/emulate.hpp"
#include "strata/platform/slender_env.hpp"
#include "strata/prefill/gemm.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/hip_dense_gemm.hpp"
#endif
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/fp8_block_gemm.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q8_tc_gemm.hpp"
#if !defined(__HIPCC__)
#include "pf_imma_dense.cuh"
#endif
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <set>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
namespace {
#if defined(__HIPCC__)
// STRATA_F16_RANGE (gemm_set_f16_range): the largest |value| and the count beyond 65504 / non-finite, for the BF16
// weights converted to FP16 (slot 0, bf16_to_f16_rows) and the FP16 GEMM outputs widened (slot 1, widen_rows_f16 -
// an output rocBLAS wrote as FP16 is Inf there, not saturated).  As the activation counter in kernels.cu.
__device__ int g_f16_range_on_g = 0;
__device__ unsigned g_f16_range_max_g[2] = {0, 0};
__device__ unsigned long long g_f16_range_over_g[2] = {0, 0};
__device__ __forceinline__ void f16_range_note_g(int k, float f) {
    const float a = fabsf(f);
    const unsigned bits = __float_as_uint(a);
    if (bits > g_f16_range_max_g[k]) atomicMax(&g_f16_range_max_g[k], bits);
    if (a > 65504.0f || isnan(f)) atomicAdd(&g_f16_range_over_g[k], 1ull);
}
// Y's rows, written by an FP16-out GEMM as FP16 at the start of each FP32 row (ldc = 2 ldy halves), widened in place.
// Float c overwrites halves 2c and 2c+1, so a row is walked from its end in blocks: a block's halves are read into
// registers, the block syncs, then writes its floats - which only cover halves of blocks already read.
// STRATA_DBG_NAN: the FP16 outputs that are not finite (an FP32-accumulated sum past 65504 becomes inf in FP16).
__device__ unsigned long long g_f16_nonfinite = 0;
__global__ void widen_rows_f16(float* __restrict__ Y, int64_t n, int64_t ldy, int count_nonfinite) {
    float* y = Y + (int64_t) blockIdx.x * ldy;
    const __half* h = reinterpret_cast<const __half*>(y);
    const int64_t nb = (n + blockDim.x - 1) / blockDim.x;
    for (int64_t b = nb - 1; b >= 0; --b) {
        const int64_t c = b * blockDim.x + threadIdx.x;
        const float v = c < n ? __half2float(h[c]) : 0.0f;
        if (count_nonfinite && c < n && !isfinite(v)) atomicAdd(&g_f16_nonfinite, 1ull);
        if (c < n && g_f16_range_on_g) f16_range_note_g(1, v);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
// BF16 weight rows -> FP16, saturated (bench/results/2026-10-04-rdna2-fp16-prompt: none leaves FP16's range)
__global__ void bf16_to_f16_rows(const uint16_t* __restrict__ s, __half* __restrict__ d, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) s[i] << 16);
        if (g_f16_range_on_g) f16_range_note_g(0, f);
        d[i] = __float2half(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f));   // as hf_sat: a NaN stays NaN
    }
}
#endif
}  // namespace

void gemm_set_f16_range(bool on) {
#if defined(__HIPCC__)
    const int v = on ? 1 : 0;
    if (cudaMemcpyToSymbol(g_f16_range_on_g, &v, sizeof v) != cudaSuccess) {
        std::fprintf(stderr, "prefill gemm: setting the FP16 range check failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
#else
    (void) on;
#endif
}
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset) {
#if defined(__HIPCC__)
    unsigned bits[2] = {0, 0}; unsigned long long o[2] = {0, 0};
    if (cudaMemcpyFromSymbol(bits, g_f16_range_max_g, sizeof bits) != cudaSuccess ||
        cudaMemcpyFromSymbol(o, g_f16_range_over_g, sizeof o) != cudaSuccess) { cudaGetLastError(); return false; }
    for (int k = 0; k < 2; ++k) { union { unsigned u; float f; } c; c.u = bits[k]; max_abs[k] = c.f; over[k] = o[k]; }
    if (reset) {
        const unsigned z[2] = {0, 0}; const unsigned long long zz[2] = {0, 0};
        cudaMemcpyToSymbol(g_f16_range_max_g, z, sizeof z); cudaMemcpyToSymbol(g_f16_range_over_g, zz, sizeof zz);
    }
    return true;
#else
    (void) max_abs; (void) over; (void) reset;
    return false;
#endif
}

namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        std::exit(1);
    }
}

// #247/#325: on Windows (seen on gfx1201), hipBLAS can return success with the correct BF16/FP16 product for some
// shapes (hc up once T >= 96, the router) and still leave hipErrorInvalidValue set, which the next kernel's error
// check turns into an exit. The multiply has finished, so that one stale error is cleared after a GEMM that succeeded;
// any other error still stops the engine. Windows only: on Linux a stale hipErrorInvalidValue is a real error from
// an earlier call and keeps being reported. A no-op everywhere else (CUDA compiles none of it).
#if defined(__HIPCC__) && defined(_WIN32)
void absorb_hipblas_sticky(const char* what) {
    const hipError_t sticky = hipGetLastError();
    if (sticky == hipSuccess || sticky == hipErrorInvalidValue) return;
    std::fprintf(stderr, "prefill gemm: %s left %s\n", what, hipGetErrorString(sticky));
    std::exit(1);
}
#define STRATA_ABSORB_HIPBLAS_STICKY(what) absorb_hipblas_sticky(what)
#else
#define STRATA_ABSORB_HIPBLAS_STICKY(what) ((void) 0)
#endif

// A setup call whose failure the engine survives (the handle keeps its defaults), as before #240 - but said.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d (continuing)\n", what, (int) s);
}

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    strata::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    strata::prefill::hipblaslt::TuningTable table;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<strata::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    ~HipLtState() {
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy, int ldb = 0) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, ldb > k ? ldb : k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

// The engine package's own tuning folder (<engine folder>/tuning), for a start that did not come through the launcher (a hand-made
// config, a CLI run): without a table the prompt GEMMs fall back to plain hipBLAS and a Strix Halo reads prompts at half speed
// (340 against 690 tok/s, IQ3_S 4K).  The launcher sets STRATA_HIPBLASLT_TUNING itself; this is the same table found by the engine.
std::string own_tuning_dir() {
#if defined(_WIN32)
    char p[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, p, (DWORD) sizeof(p));
    std::string s(p, n);
    const size_t k = s.find_last_of("\\/");
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#else
    char p[4096] = {};
    const ssize_t n = readlink("/proc/self/exe", p, sizeof(p) - 1);
    std::string s(p, n > 0 ? (size_t) n : 0);
    const size_t k = s.find_last_of('/');
    return k == std::string::npos ? std::string() : s.substr(0, k + 1) + "tuning/";
#endif
}

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    std::string path_own;
    const char* path = std::getenv("STRATA_HIPBLASLT_TUNING");
    bool from_package = false;
    if (!path || !*path) {
        const char* sw = std::getenv("STRATA_HIPBLASLT_TABLE");     // the launcher's switch: off / 0 / false = never the packaged table
        if (sw != nullptr && (std::strcmp(sw, "off") == 0 || std::strcmp(sw, "0") == 0 || std::strcmp(sw, "false") == 0)) return nullptr;
        from_package = true;                                          // the file is found below, once the card and the version are known
    }

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    state->workspace_bytes = workspace_bytes;
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    if (from_package) {
        const std::string dir = own_tuning_dir();
        if (dir.empty()) return nullptr;
        path_own = dir + arch + "-hipblaslt-" + std::to_string(version) + ".txt";
        std::FILE* f = std::fopen(path_own.c_str(), "rb");
        if (f == nullptr) return nullptr;       // no table for this card and hipBLASLt version beside the engine: plain hipBLAS as before
        std::fclose(f);
        path = path_own.c_str();
    }
    std::string error;
    if (!state->table.load(path, arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n",
                 state->table.rows().size(), arch.c_str(), version);
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, strata::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("STRATA_HIPBLASLT_VERBOSE") != nullptr;
    const auto* row = state.table.closest(type, n, k, ldy, t);
    if (!row) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d\n",
                         type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, t, n, k, ldy)) {
        return state.cache.emplace(key, resolved).first->second;
    }

    std::vector<int> solution_ids{row->solution_id};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
    if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
        candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
        hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                         row->solution_id, t, n, k, ldy);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    const float alpha = 1.0f;
    size_t required_workspace = 0;
    auto algo = candidates.front().algo;
    if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c, desc.c,
                                             algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
        if (verbose) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                         row->solution_id, t, n, k, ldy, beta);
        }
        return state.cache.emplace(key, resolved).first->second;
    }

    resolved.supported = true;
    resolved.algo = algo;
    resolved.workspace_bytes = required_workspace;
    if (verbose) {
        std::fprintf(stderr,
                     "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                     row->solution_id, type == strata::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n,
                     k, ldy, beta, required_workspace);
    }
    return state.cache.emplace(key, resolved).first->second;
}

// the hipBLASLt solution index the tuning table gives this call (-1: none / unsupported)
int hipblaslt_solution_for(void* opaque_state, strata::prefill::hipblaslt::InputType type, int64_t t, int64_t n, int64_t k,
                           int64_t ldy, float beta) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX || ldy < n) return -1;
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported || resolved.workspace_bytes > state->workspace_bytes) return -1;
    auto algo = resolved.algo;
    return hipblaslt_ext::getIndexFromAlgo(algo);
}

bool try_hipblaslt(void* opaque_state, strata::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream, int64_t ldx = 0) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("STRATA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == strata::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy, (int) ldx)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d\n", (int) status);
    if (beta != 0.0f) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        std::exit(1);
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}
#endif

#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
// The rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING: a table file, or a directory holding
// <arch>-rocblas-<version>.txt for this card and rocBLAS build; src/prefill/rocblas_tuning.hpp).  rocBLAS's own
// pick for some shapes is up to 6x slower than the best kernel it holds for them (gfx1030: tools/hip/tune_rocblas.cpp).
struct RocBlasState {
    rocblas_handle handle = nullptr;
    strata::prefill::rocblas_tuning::Table table;
    struct Pick { bool tuned = false; int solution = 0; int refusals = 0; };
    std::map<std::tuple<int, int, int, int>, Pick> cache;   // (T, N, K, ldy) -> the solution to run, or the default
    uint64_t tuned_launches = 0;
    uint64_t fallbacks = 0;

    ~RocBlasState() {
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: rocBLAS tuning summary tuned_launches=%llu fallbacks=%llu\n",
                         (unsigned long long) tuned_launches, (unsigned long long) fallbacks);
        }
        if (handle) rocblas_destroy_handle(handle);
    }
};

std::unique_ptr<RocBlasState> create_rocblas_state(void* stream) {
    const char* path = std::getenv("STRATA_ROCBLAS_TUNING");
    if (!path || !*path) return nullptr;
    auto state = std::make_unique<RocBlasState>();
    if (rocblas_create_handle(&state->handle) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS handle creation failed; its default kernels run\n");
        return nullptr;
    }
    rocblas_set_stream(state->handle, (hipStream_t) stream);
    char version[128] = {0};
    if (rocblas_get_version_string(version, sizeof version) != rocblas_status_success) {
        std::fprintf(stderr, "prefill gemm: rocBLAS version query failed; its default kernels run\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; rocBLAS's default kernels run\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    if (const auto suffix = arch.find(':'); suffix != std::string::npos) arch.resize(suffix);
    std::filesystem::path file(path);
    std::error_code ec;
    if (std::filesystem::is_directory(file, ec)) {
        // the table of this card and this rocBLAS build (its version string, trailing dots dropped)
        std::string tag(version);
        while (!tag.empty() && tag.back() == '.') tag.pop_back();
        file /= arch + "-rocblas-" + tag + ".txt";
    }
    // The community-made tables (strata/core/amd_community.hpp) load only with STRATA_AMD_COMMUNITY_TUNING on (the default).
    if (!strata::amd_community::rocblas_table_allowed(arch, version)) {
        std::fprintf(stderr, "prefill gemm: the rocBLAS table for %s / %s is community-made and STRATA_AMD_COMMUNITY_TUNING=0; "
                             "rocBLAS's default kernels run\n", arch.c_str(), version);
        return nullptr;
    }
    std::string error;
    if (!state->table.load(file.string(), arch, version, error)) {
        std::fprintf(stderr, "prefill gemm: %s (%s); rocBLAS's default kernels run\n", error.c_str(),
                     file.string().c_str());
        return nullptr;
    }
    // rocBLAS loads its kernel library on the first product through a handle; a solution-index call before that
    // fails (rocblas_status_internal_error) although the index is valid.  One tiny default product opens it.
    {
        uint16_t* tiny = nullptr;
        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
            const float one = 1.0f, zero = 0.0f;
            (void) rocblas_gemm_ex(state->handle, rocblas_operation_transpose, rocblas_operation_none, 64, 64, 64, &one,
                                   tiny, rocblas_datatype_f16_r, 64, tiny + 64 * 64, rocblas_datatype_f16_r, 64, &zero,
                                   tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 128, tiny + 2 * 64 * 64,
                                   rocblas_datatype_f16_r, 128, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            (void) hipStreamSynchronize((hipStream_t) stream);
            (void) hipFree(tiny);
        }
    }
    size_t tuned_rows = 0;
    for (const auto& row : state->table.rows()) tuned_rows += row.tuned ? 1 : 0;
    std::fprintf(stderr, "prefill gemm: rocBLAS tuning enabled (%zu rows, %zu with a solution, %s, rocBLAS %s)\n",
                 state->table.rows().size(), tuned_rows, arch.c_str(), version);
    return state;
}

// Gemm::f16_inplace's product through the table's solution for its shape.  False when the shape has no row, or the
// launch was refused (then the default kernel runs, and for that shape from now on).
bool try_rocblas_f16o(void* opaque_state, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N,
                      int64_t K, int64_t ldy) {
    auto* state = static_cast<RocBlasState*>(opaque_state);
    if (!state || T <= 0 || N <= 0 || K <= 0 || T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) return false;
    const auto key = std::make_tuple((int) T, (int) N, (int) K, (int) ldy);
    auto it = state->cache.find(key);
    if (it == state->cache.end()) {
        RocBlasState::Pick pick;
        if (const auto* row = state->table.closest((int) N, (int) K, (int) ldy, (int) T); row && row->tuned) {
            pick.tuned = true;
            pick.solution = row->solution;
            // A row applies to the token counts nearest its bucket, where its solution was not measured.  rocBLAS runs a
            // solution index as given (flags 0) even on a shape that kernel cannot handle - on gfx1032 that faulted the
            // GPU once (the q36 attention tuner, 2026-11-09).  So ask first, once per shape:
            // rocblas_gemm_flags_check_solution_index runs nothing and answers success only where the kernel can run it.
            const float qa = 1.0f, qb = 0.0f;
            const rocblas_status q = rocblas_gemm_ex(
                state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &qa, W,
                rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &qb, Y, rocblas_datatype_f16_r,
                (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
                rocblas_gemm_algo_solution_index, pick.solution, rocblas_gemm_flags_check_solution_index);
            if (q != rocblas_status_success) {
                pick.tuned = false;
                if (std::getenv("STRATA_ROCBLAS_VERBOSE"))
                    std::fprintf(stderr, "prefill gemm: rocBLAS solution %d cannot run T=%lld N=%lld K=%lld ldy=%lld "
                                         "(status %d); the default kernel\n", pick.solution, (long long) T, (long long) N,
                                 (long long) K, (long long) ldy, (int) q);
            }
        }
        if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
            if (pick.tuned)
                std::fprintf(stderr, "prefill gemm: rocBLAS solution %d for T=%lld N=%lld K=%lld ldy=%lld\n",
                             pick.solution, (long long) T, (long long) N, (long long) K, (long long) ldy);
            else
                std::fprintf(stderr, "prefill gemm: rocBLAS default kernel; no row for T=%lld N=%lld K=%lld ldy=%lld\n",
                             (long long) T, (long long) N, (long long) K, (long long) ldy);
        }
        it = state->cache.emplace(key, pick).first;
    }
    if (!it->second.tuned) return false;
    const float one = 1.0f, zero = 0.0f;
    const rocblas_status status = rocblas_gemm_ex(
        state->handle, rocblas_operation_transpose, rocblas_operation_none, (int) N, (int) T, (int) K, &one, W,
        rocblas_datatype_f16_r, (int) K, X, rocblas_datatype_f16_r, (int) K, &zero, Y, rocblas_datatype_f16_r,
        (int) (2 * ldy), Y, rocblas_datatype_f16_r, (int) (2 * ldy), rocblas_datatype_f32_r,
        rocblas_gemm_algo_solution_index, it->second.solution, 0);
    if (status == rocblas_status_success) {
        ++state->tuned_launches;
        return true;
    }
    // A refusal writes nothing (the default kernel runs now).  The first one can be rocBLAS still setting up for the
    // kernel (its device workspace: seen as invalid_value once, success after); a solution refused three times is
    // dropped for this shape.
    ++state->fallbacks;
    if (++it->second.refusals >= 3) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld "
                             "three times; the default kernel runs for this shape\n", it->second.solution, (int) status,
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        it->second.tuned = false;
    } else if (std::getenv("STRATA_ROCBLAS_VERBOSE")) {
        std::fprintf(stderr, "prefill gemm: rocBLAS solution %d refused (status %d) for T=%lld N=%lld K=%lld ldy=%lld; "
                             "the default kernel this time\n", it->second.solution, (int) status, (long long) T,
                     (long long) N, (long long) K, (long long) ldy);
    }
    return false;
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ========================================================================================================
// Pillar A12: Direct Lossless Compressed-Weight Dense Prefill GEMM on HIP (RDNA2/3/3.5/4)
//   - Eliminates dequant_f16 -> HBM -> hip_dense_gemm roundtrip completely!
//   - Supports Q8_0 (AoS + SoA Q8S), Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q2_K, Q3_K, MXFP4.
//   - RDNA2 (gfx103x): 128x128x32 (256t, exact 32.0 KiB double-buffered LDS -> 2 WGs/CU, 0 bank conflicts,
//     8x8/thread, 1024 v_dot2_f32_f16 per stage hiding 100% of global load latency!) + 64x64x32 for narrow N/T.
//   - RDNA3/3.5/4 (gfx11xx/gfx120x): 64x128x32 native FP16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32).
//   - Fused multi-segment (1..3) launches sharing X in 32 MiB Infinity Cache for qkv+z, q+k+v, sh_gate+sh_up!
//   - Direct BF16-act x Q8_0 (exact BF16->FP16 for [7.6e-6, 65504] + v_dot2_f32_f16 / WMMA) for hc_down & hc_up!
// ========================================================================================================
namespace hip_direct_dense {

#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define STRATA_HIP_DD_W11 1
#else
#define STRATA_HIP_DD_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define STRATA_HIP_DD_W12 1
#else
#define STRATA_HIP_DD_W12 0
#endif

#define STRATA_HIP_DD_WMMA (STRATA_HIP_DD_W11 || STRATA_HIP_DD_W12)

typedef _Float16 f16x2_t __attribute__((ext_vector_type(2)));

constexpr int kDdThreads = 256;

__device__ __forceinline__ float dd_fdot2(uint32_t a_bits, uint32_t b_bits, float c) {
    f16x2_t a, b;
    __builtin_memcpy(&a, &a_bits, sizeof(a));
    __builtin_memcpy(&b, &b_bits, sizeof(b));
#if (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_fdot2)
    return __builtin_amdgcn_fdot2(a, b, c, false);
#else
    return fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]),
                fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), c));
#endif
}

__device__ __forceinline__ uint32_t dd_pack_f16x2(float a, float b) {
    const __half2 h2 = __floats2half2_rn(a, b);
    uint32_t bits;
    __builtin_memcpy(&bits, &h2, sizeof(bits));
    return bits;
}

__device__ __forceinline__ uint32_t dd_bf16x2_to_f16x2(uint32_t bf2) {
    float f0 = __uint_as_float((bf2 & 0xFFFFu) << 16);
    float f1 = __uint_as_float(bf2 & 0xFFFF0000u);
    if (!isnan(f0)) f0 = fminf(fmaxf(f0, -65504.0f), 65504.0f);
    if (!isnan(f1)) f1 = fminf(fmaxf(f1, -65504.0f), 65504.0f);
    return dd_pack_f16x2(f0, f1);
}

__device__ __forceinline__ uint32_t dd_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t dd_ld32_b2(const uint8_t* p) {
    return dd_ld16(p) | (dd_ld16(p + 2) << 16);
}

__device__ __forceinline__ uint32_t dd_ld32a(const uint8_t* p) {
    return ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) ? *reinterpret_cast<const uint32_t*>(p) : dd_ld32_b2(p);
}

__device__ __forceinline__ uint32_t dd_ld32_b1(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ float dd_half_at(uint32_t w) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(w)));
}

__device__ __forceinline__ float dd_e8m0_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t dd_i8x2_mul_f16(int8_t q0, int8_t q1, f16x2_t dv) {
    const f16x2_t qv = {static_cast<_Float16>(q0), static_cast<_Float16>(q1)};
    const f16x2_t pv = qv * dv;
    uint32_t out;
    __builtin_memcpy(&out, &pv, sizeof(out));
    return out;
}

__device__ __forceinline__ uint32_t dd_table16_one(uint32_t x, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t1, t0, p);
    const uint32_t b = __builtin_amdgcn_perm(t3, t2, p);
    return __builtin_amdgcn_perm(b, a, 0x03020100u | ((x & 0x08080808u) >> 1));
}

template <int TY>
struct RawHalfW {
    uint32_t w[4];
    uint32_t h[4];
    uint32_t m0;
    uint32_t m1;
};

template <>
struct RawHalfW<8> {
    uint32_t w[4];
    uint32_t d16;
};

template <>
struct RawHalfW<10> {
    uint32_t w[4];
    uint32_t dm;
    uint32_t sc;
};

template <>
struct RawHalfW<12> {
    uint32_t w[4];
    uint32_t dm;
    uint32_t sc_mn;
};

template <>
struct RawHalfW<20> {
    uint32_t w[4];
    uint32_t d16;
};

template <>
struct RawHalfW<23> {
    uint32_t w[4];
    uint32_t d_ls;
};

template <>
struct RawHalfW<39> {
    uint32_t w[4];
    uint32_t e8;
};

template <int TY>
__device__ __forceinline__ RawHalfW<TY> dd_prefetch_half_w(const uint8_t* __restrict__ row_ptr,
                                                           const uint16_t* __restrict__ soa_d_row,
                                                           int sb, int half_idx, bool valid) {
    RawHalfW<TY> r{};
    if (!valid) return r;
    if constexpr (TY == 8) {
        if (soa_d_row != nullptr) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                row_ptr + static_cast<size_t>(sb) * 32u + static_cast<size_t>(half_idx) * 16u));
            r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
            r.d16 = static_cast<uint32_t>(__ldg(soa_d_row + sb));
        } else {
            const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 34u;
            r.d16 = dd_ld16(bp);
            const uint8_t* qp = bp + 2 + half_idx * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
        }
    } else if constexpr (TY == 10) {
        // Q2_K (84 B / 256): scales[16], qs[64], d(2), dmin(2)
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int jj = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 84u;
        const uint8_t* qp = bp + 16 + 32 * n + half_idx * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
        r.dm = dd_ld32a(bp + 80);
        r.sc = static_cast<uint32_t>(bp[8 * n + 2 * jj + half_idx]) | (static_cast<uint32_t>(jj) << 8);
    } else if constexpr (TY == 11) {
        // Q3_K (110 B / 256): hmask[32], qs[64], scales[12], d(2)
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int jj = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 110u;
        const uint8_t* qp = bp + 32 + 32 * n + half_idx * 16;
        const uint8_t* hp = bp + half_idx * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.h[k] = dd_ld32a(hp + 4 * k);
        const int is = 8 * n + 2 * jj + half_idx;
        const uint32_t lo4 = (static_cast<uint32_t>(bp[96 + (is & 7)]) >> ((is >= 8) ? 4 : 0)) & 0x0Fu;
        const uint32_t hi2 = (static_cast<uint32_t>(bp[104 + (is & 3)]) >> (2 * (is >> 2))) & 0x03u;
        r.m0 = dd_ld16(bp + 108) | ((lo4 | (hi2 << 4)) << 16);
        r.m1 = static_cast<uint32_t>(ib);
    } else if constexpr (TY == 12) {
        // Q4_K (144 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 144u;
        const uint8_t* qp = bp + 16 + 32 * (ib >> 1) + half_idx * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
        r.dm = dd_ld32a(bp);
        const uint8_t* sc_ptr = bp + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = sc_ptr[ib] & 63u;
            mn = sc_ptr[ib + 4] & 63u;
        } else {
            sc = (sc_ptr[ib + 4] & 0x0Fu) | ((sc_ptr[ib - 4] >> 6) << 4);
            mn = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
        }
        r.sc_mn = sc | (mn << 8) | (static_cast<uint32_t>(ib) << 16);
    } else if constexpr (TY == 13) {
        // Q5_K (176 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 176u;
        const uint8_t* qp = bp + 48 + 32 * (ib >> 1) + half_idx * 16;
        const uint8_t* hp = bp + 16 + half_idx * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.h[k] = dd_ld32a(hp + 4 * k);
        r.m0 = dd_ld32a(bp);
        const uint8_t* sc_ptr = bp + 4;
        uint32_t sc = 0, mn = 0;
        if (ib < 4) {
            sc = sc_ptr[ib] & 63u;
            mn = sc_ptr[ib + 4] & 63u;
        } else {
            sc = (sc_ptr[ib + 4] & 0x0Fu) | ((sc_ptr[ib - 4] >> 6) << 4);
            mn = (sc_ptr[ib + 4] >> 4) | ((sc_ptr[ib] >> 6) << 4);
        }
        r.m1 = sc | (mn << 8) | (static_cast<uint32_t>(ib) << 16);
    } else if constexpr (TY == 14) {
        // Q6_K (210 B / 256)
        const int ib = sb & 7;
        const int n = ib >> 2;
        const int r_idx = ib & 3;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 210u;
        const uint8_t* ql_ptr = bp + 64 * n + 32 * (r_idx & 1) + half_idx * 16;
        const uint8_t* qh_ptr = bp + 128 + 32 * n + half_idx * 16;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(ql_ptr + 4 * k);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.h[k] = dd_ld32a(qh_ptr + 4 * k);
        const uint32_t sc8 = static_cast<uint32_t>(bp[192 + 8 * n + 2 * r_idx + half_idx]);
        r.m0 = dd_ld16(bp + 208) | (sc8 << 16);
        r.m1 = static_cast<uint32_t>(r_idx);
    } else if constexpr (TY == 20) {
        // IQ4_NL (18 B / 32)
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 18u;
        r.d16 = dd_ld16(bp);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(bp + 2 + 4 * k);
    } else if constexpr (TY == 23) {
        // IQ4_XS (136 B / 256)
        const int ib = sb & 7;
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb >> 3) * 136u;
        const uint32_t ls = ((bp[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0x0Fu) |
                            (((dd_ld16(bp + 2) >> (2 * ib)) & 0x03u) << 4);
        r.d_ls = dd_ld16(bp) | (ls << 16);
        const uint8_t* qp = bp + 8 + 16 * ib;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32a(qp + 4 * k);
    } else if constexpr (TY == 39) {
        // MXFP4 (17 B / 32)
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * 17u;
        r.e8 = static_cast<uint32_t>(bp[0]);
#pragma unroll
        for (int k = 0; k < 4; ++k) r.w[k] = dd_ld32_b1(bp + 1 + 4 * k);
    }
    return r;
}

template <int TY, typename EmitFn>
__device__ __forceinline__ void dd_decode_half_w(const RawHalfW<TY>& r, int half_idx, bool valid, EmitFn&& emit) {
    if (!valid) {
#pragma unroll
        for (int i = 0; i < 8; ++i) emit(i, 0u);
        return;
    }
    if constexpr (TY == 8) {
        const __half dh = __ushort_as_half(static_cast<unsigned short>(r.d16));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2_t dv = {d_f16, d_f16};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t w = r.w[k];
            emit(2 * k + 0, dd_i8x2_mul_f16(static_cast<int8_t>(w & 0xFFu), static_cast<int8_t>((w >> 8) & 0xFFu), dv));
            emit(2 * k + 1, dd_i8x2_mul_f16(static_cast<int8_t>((w >> 16) & 0xFFu), static_cast<int8_t>((w >> 24) & 0xFFu), dv));
        }
    } else if constexpr (TY == 10) {
        const float d = dd_half_at(r.dm);
        const float dmin = dd_half_at(r.dm >> 16);
        const uint32_t sc = r.sc & 0xFFu;
        const int shift = 2 * static_cast<int>((r.sc >> 8) & 3u);
        const float dl = d * static_cast<float>(sc & 0x0Fu);
        const float ml = -(dmin * static_cast<float>((sc >> 4) & 0x0Fu));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = (r.w[k] >> shift) & 0x03030303u;
            emit(2 * k + 0, dd_pack_f16x2(fmaf(dl, static_cast<float>(v & 0xFFu), ml),
                                          fmaf(dl, static_cast<float>((v >> 8) & 0xFFu), ml)));
            emit(2 * k + 1, dd_pack_f16x2(fmaf(dl, static_cast<float>((v >> 16) & 0xFFu), ml),
                                          fmaf(dl, static_cast<float>((v >> 24) & 0xFFu), ml)));
        }
    } else if constexpr (TY == 11) {
        const int ib = static_cast<int>(r.m1);
        const int n = ib >> 2;
        const int jj = ib & 3;
        const int shift = 2 * jj;
        const uint32_t m_bit = 1u << (4 * n + jj);
        const float dl = dd_half_at(r.m0) * static_cast<float>(static_cast<int>((r.m0 >> 16) & 0x3Fu) - 32);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t qw = r.w[k];
            const uint32_t hw = r.h[k];
            const int q0 = static_cast<int>(((qw >> (0 + shift)) & 3u)) - (((hw >> 0) & m_bit) ? 0 : 4);
            const int q1 = static_cast<int>(((qw >> (8 + shift)) & 3u)) - (((hw >> 8) & m_bit) ? 0 : 4);
            const int q2 = static_cast<int>(((qw >> (16 + shift)) & 3u)) - (((hw >> 16) & m_bit) ? 0 : 4);
            const int q3 = static_cast<int>(((qw >> (24 + shift)) & 3u)) - (((hw >> 24) & m_bit) ? 0 : 4);
            emit(2 * k + 0, dd_pack_f16x2(dl * static_cast<float>(q0), dl * static_cast<float>(q1)));
            emit(2 * k + 1, dd_pack_f16x2(dl * static_cast<float>(q2), dl * static_cast<float>(q3)));
        }
    } else if constexpr (TY == 12) {
        const uint32_t sc = r.sc_mn & 0xFFu;
        const uint32_t mn = (r.sc_mn >> 8) & 0xFFu;
        const int ib = static_cast<int>((r.sc_mn >> 16) & 7u);
        const float s0 = dd_half_at(r.dm) * static_cast<float>(sc);
        const float s1 = -(dd_half_at(r.dm >> 16) * static_cast<float>(mn));
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = (r.w[k] >> sh) & 0x0F0F0F0Fu;
            emit(2 * k + 0, dd_pack_f16x2(fmaf(s0, static_cast<float>(v & 0xFFu), s1),
                                          fmaf(s0, static_cast<float>((v >> 8) & 0xFFu), s1)));
            emit(2 * k + 1, dd_pack_f16x2(fmaf(s0, static_cast<float>((v >> 16) & 0xFFu), s1),
                                          fmaf(s0, static_cast<float>((v >> 24) & 0xFFu), s1)));
        }
    } else if constexpr (TY == 13) {
        const uint32_t sc = r.m1 & 0xFFu;
        const uint32_t mn = (r.m1 >> 8) & 0xFFu;
        const int ib = static_cast<int>((r.m1 >> 16) & 7u);
        const float s0 = dd_half_at(r.m0) * static_cast<float>(sc);
        const float s1 = -(dd_half_at(r.m0 >> 16) * static_cast<float>(mn));
        const int sh = 4 * (ib & 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = ((r.w[k] >> sh) & 0x0F0F0F0Fu) | (((r.h[k] >> ib) & 0x01010101u) << 4);
            emit(2 * k + 0, dd_pack_f16x2(fmaf(s0, static_cast<float>(v & 0xFFu), s1),
                                          fmaf(s0, static_cast<float>((v >> 8) & 0xFFu), s1)));
            emit(2 * k + 1, dd_pack_f16x2(fmaf(s0, static_cast<float>((v >> 16) & 0xFFu), s1),
                                          fmaf(s0, static_cast<float>((v >> 24) & 0xFFu), s1)));
        }
    } else if constexpr (TY == 14) {
        const int r_idx = static_cast<int>(r.m1);
        const int sl = 4 * (r_idx >> 1);
        const int sh = 2 * r_idx;
        const float sc = dd_half_at(r.m0) * static_cast<float>(static_cast<int8_t>((r.m0 >> 16) & 0xFFu));
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t a = ((r.w[k] >> sl) & 0x0F0F0F0Fu) | (((r.h[k] >> sh) & 0x03030303u) << 4);
            emit(2 * k + 0, dd_pack_f16x2(sc * static_cast<float>(static_cast<int>(a & 0xFFu) - 32),
                                          sc * static_cast<float>(static_cast<int>((a >> 8) & 0xFFu) - 32)));
            emit(2 * k + 1, dd_pack_f16x2(sc * static_cast<float>(static_cast<int>((a >> 16) & 0xFFu) - 32),
                                          sc * static_cast<float>(static_cast<int>((a >> 24) & 0xFFu) - 32)));
        }
    } else if constexpr (TY == 20) {
        constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const __half dh = __ushort_as_half(static_cast<unsigned short>(r.d16));
        _Float16 d_f16;
        __builtin_memcpy(&d_f16, &dh, sizeof(d_f16));
        const f16x2_t dv = {d_f16, d_f16};
        const int nib_sh = half_idx * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = dd_table16_one(r.w[k] >> nib_sh, t0, t1, t2, t3);
            emit(2 * k + 0, dd_i8x2_mul_f16(static_cast<int8_t>(q & 0xFFu), static_cast<int8_t>((q >> 8) & 0xFFu), dv));
            emit(2 * k + 1, dd_i8x2_mul_f16(static_cast<int8_t>((q >> 16) & 0xFFu), static_cast<int8_t>((q >> 24) & 0xFFu), dv));
        }
    } else if constexpr (TY == 23) {
        constexpr uint32_t t0 = 0xBFAD9881u, t1 = 0xF6EADDCFu, t2 = 0x26190D01u, t3 = 0x71594535u;
        const float d = dd_half_at(r.d_ls) * static_cast<float>(static_cast<int>((r.d_ls >> 16) & 0x3Fu) - 32);
        const int nib_sh = half_idx * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = dd_table16_one(r.w[k] >> nib_sh, t0, t1, t2, t3);
            emit(2 * k + 0, dd_pack_f16x2(d * static_cast<float>(static_cast<int8_t>(q & 0xFFu)),
                                          d * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu))));
            emit(2 * k + 1, dd_pack_f16x2(d * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)),
                                          d * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu))));
        }
    } else if constexpr (TY == 39) {
        constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
        const float d = dd_e8m0_half(static_cast<uint8_t>(r.e8));
        const int nib_sh = half_idx * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t q = dd_table16_one(r.w[k] >> nib_sh, t0, t1, t2, t3);
            emit(2 * k + 0, dd_pack_f16x2(d * static_cast<float>(static_cast<int8_t>(q & 0xFFu)),
                                          d * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xFFu))));
            emit(2 * k + 1, dd_pack_f16x2(d * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xFFu)),
                                          d * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xFFu))));
        }
    }
}

struct MultiArgs {
    const uint8_t* w_ptr[3];
    const uint16_t* w_d[3];   // non-null only for SoA Q8S
    float* y_ptr[3];
    size_t row_bytes[3];
    int n_rows[3];
    int64_t ldy[3];
    int nb_end[3];            // exclusive N-block end for each segment
    int num_segs;
    int total_nb;
    int total_mb;
};

__device__ __forceinline__ void dd_resolve_tile(const MultiArgs& a, int tile_bm, int tile_bn,
                                                int& seg, int& bm, int& local_bn) {
    // Swizzle in M-groups of 8 tiles (1024 tokens = 4 MiB X at K=2048) so X stays 100% hot in 32 MiB Infinity Cache
    // across all N-blocks of fused qkv+z / q+k+v / sh_gate+sh_up!
    constexpr int kMGroup = 8;
    const int linear = static_cast<int>(blockIdx.x);
    const int full_m = (a.total_mb / kMGroup) * kMGroup;
    const int group_tiles = kMGroup * a.total_nb;
    int m_blk, n_blk;
    if (linear < full_m * a.total_nb) {
        const int g = linear / group_tiles;
        const int rem = linear - g * group_tiles;
        n_blk = rem / kMGroup;
        m_blk = g * kMGroup + (rem - n_blk * kMGroup);
    } else {
        const int rem = linear - full_m * a.total_nb;
        const int tail_m = a.total_mb - full_m;
        n_blk = rem / tail_m;
        m_blk = full_m + (rem - n_blk * tail_m);
    }
    bm = m_blk * tile_bm;
    seg = 0;
    int nb0 = 0;
    if (a.num_segs > 1 && n_blk >= a.nb_end[0]) {
        seg = 1;
        nb0 = a.nb_end[0];
        if (a.num_segs > 2 && n_blk >= a.nb_end[1]) {
            seg = 2;
            nb0 = a.nb_end[1];
        }
    }
    local_bn = (n_blk - nb0) * tile_bn;
}

// ========================================================================================================
// RDNA2 Hero Kernel: 128x128x32 Direct Compressed-Weight GEMM
//   - 256 threads (8 wave32s = 2M x 4N), 8x8 FP32 acc/thread
//   - Exact 32,768 B (32.0 KiB) double-buffered LDS -> 2 WGs/CU, ZERO bank conflicts on BOTH reads & writes!
//   - Full global load prefetch overlapped behind 1,024 v_dot2_f32_f16 instructions per stage!
// ========================================================================================================
template <int TY, bool X_IS_BF16>
__global__ void __launch_bounds__(kDdThreads, 2)
hip_direct_dense_128x128_kernel(const uint16_t* __restrict__ X, MultiArgs args, int T, int K,
                                int64_t ldx, float beta) {
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kBK2 = 16;

    __shared__ __align__(16) uint32_t sA[2][kBK2][kBM];
    __shared__ __align__(16) uint32_t sB[2][kBK2][kBN];

    int seg, bm, bn;
    dd_resolve_tile(args, kBM, kBN, seg, bm, bn);

    const uint8_t* W = args.w_ptr[seg];
    const uint16_t* Wd = args.w_d[seg];
    float* Y = args.y_ptr[seg];
    const size_t row_bytes = args.row_bytes[seg];
    const int N = args.n_rows[seg];
    const int64_t ldy = args.ldy[seg];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // 8 warps = 2 along M (64 rows/warp) x 4 along N (32 cols/warp)
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int lm = lane >> 2;
    const int ln = lane & 3;

    const int m_off0 = wm * 64 + lm * 4;
    const int m_off1 = m_off0 + 32;
    const int n_off0 = wn * 32 + ln * 4;
    const int n_off1 = n_off0 + 16;

    // Zero-bank-conflict cooperative loader: 256 threads = 128 rows x 2 halves (16 elements = 8 f16x2 each).
    // All 32 lanes in each wave share load_half and span 32 consecutive rows -> 32 distinct LDS banks!
    const int load_r = tid & 127;
    const int load_half = tid >> 7;
    const int load_k_off = load_half * 16;
    const int load_k2_base = load_half * 8;

    const int gx_row = bm + load_r;
    const int gw_row = bn + load_r;
    const bool valid_x = (gx_row < T);
    const bool valid_w = (gw_row < N);

    const uint16_t* x_row_ptr = valid_x ? (X + static_cast<size_t>(gx_row) * ldx + load_k_off) : nullptr;
    const uint8_t* w_row_ptr = valid_w ? (W + static_cast<size_t>(gw_row) * row_bytes) : nullptr;
    const uint16_t* wd_row_ptr = (valid_w && Wd != nullptr) ? (Wd + static_cast<size_t>(gw_row) * (K >> 5)) : nullptr;

    auto prefetch_x = [&](int sb, uint4& x0, uint4& x1) {
        if (valid_x) {
            const uint16_t* xp = x_row_ptr + static_cast<size_t>(sb) * 32u;
            x0 = __ldg(reinterpret_cast<const uint4*>(xp));
            x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        } else {
            x0 = make_uint4(0u, 0u, 0u, 0u);
            x1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto store_x = [&](int buf, uint4 x0, uint4 x1) {
        if constexpr (X_IS_BF16) {
            sA[buf][load_k2_base + 0][load_r] = dd_bf16x2_to_f16x2(x0.x);
            sA[buf][load_k2_base + 1][load_r] = dd_bf16x2_to_f16x2(x0.y);
            sA[buf][load_k2_base + 2][load_r] = dd_bf16x2_to_f16x2(x0.z);
            sA[buf][load_k2_base + 3][load_r] = dd_bf16x2_to_f16x2(x0.w);
            sA[buf][load_k2_base + 4][load_r] = dd_bf16x2_to_f16x2(x1.x);
            sA[buf][load_k2_base + 5][load_r] = dd_bf16x2_to_f16x2(x1.y);
            sA[buf][load_k2_base + 6][load_r] = dd_bf16x2_to_f16x2(x1.z);
            sA[buf][load_k2_base + 7][load_r] = dd_bf16x2_to_f16x2(x1.w);
        } else {
            sA[buf][load_k2_base + 0][load_r] = x0.x;
            sA[buf][load_k2_base + 1][load_r] = x0.y;
            sA[buf][load_k2_base + 2][load_r] = x0.z;
            sA[buf][load_k2_base + 3][load_r] = x0.w;
            sA[buf][load_k2_base + 4][load_r] = x1.x;
            sA[buf][load_k2_base + 5][load_r] = x1.y;
            sA[buf][load_k2_base + 6][load_r] = x1.z;
            sA[buf][load_k2_base + 7][load_r] = x1.w;
        }
    };

    const int nsb = K >> 5;
    if (nsb > 0) {
        uint4 x0, x1;
        prefetch_x(0, x0, x1);
        const RawHalfW<TY> rw0 = dd_prefetch_half_w<TY>(w_row_ptr, wd_row_ptr, 0, load_half, valid_w);
        store_x(0, x0, x1);
        dd_decode_half_w<TY>(rw0, load_half, valid_w, [&](int idx, uint32_t v) {
            sB[0][load_k2_base + idx][load_r] = v;
        });
    }
    __syncthreads();

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    int buf = 0;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const bool has_next = (sb + 1 < nsb);
        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nx1 = make_uint4(0u, 0u, 0u, 0u);
        RawHalfW<TY> nrw{};
        if (has_next) {
            prefetch_x(sb + 1, nx0, nx1);
            nrw = dd_prefetch_half_w<TY>(w_row_ptr, wd_row_ptr, sb + 1, load_half, valid_w);
        }

#pragma unroll 1
        for (int kk = 0; kk < kBK2; ++kk) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off0]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off1]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off0]);
            const uint4 b1 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off1]);
            const uint32_t av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const uint32_t bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = dd_fdot2(av[i], bv[j], acc[i][j]);
                }
            }
        }

        if (has_next) {
            buf ^= 1;
            store_x(buf, nx0, nx1);
            dd_decode_half_w<TY>(nrw, load_half, valid_w, [&](int idx, uint32_t v) {
                sB[buf][load_k2_base + idx][load_r] = v;
            });
            __syncthreads();
        }
    }

    const int m_base[2] = {bm + m_off0, bm + m_off1};
    const int n_base[2] = {bn + n_off0, bn + n_off1};
#pragma unroll
    for (int im = 0; im < 2; ++im) {
#pragma unroll
        for (int ii = 0; ii < 4; ++ii) {
            const int row = m_base[im] + ii;
            if (row >= T) continue;
            float* yrow = Y + static_cast<size_t>(row) * ldy;
            const int i = im * 4 + ii;
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const int col0 = n_base[in];
                const int j0 = in * 4;
                if (col0 + 3 < N) {
                    if (beta == 0.0f) {
                        yrow[col0 + 0] = acc[i][j0 + 0];
                        yrow[col0 + 1] = acc[i][j0 + 1];
                        yrow[col0 + 2] = acc[i][j0 + 2];
                        yrow[col0 + 3] = acc[i][j0 + 3];
                    } else {
                        yrow[col0 + 0] = fmaf(beta, yrow[col0 + 0], acc[i][j0 + 0]);
                        yrow[col0 + 1] = fmaf(beta, yrow[col0 + 1], acc[i][j0 + 1]);
                        yrow[col0 + 2] = fmaf(beta, yrow[col0 + 2], acc[i][j0 + 2]);
                        yrow[col0 + 3] = fmaf(beta, yrow[col0 + 3], acc[i][j0 + 3]);
                    }
                } else {
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int col = col0 + jj;
                        if (col < N) {
                            yrow[col] = (beta == 0.0f) ? acc[i][j0 + jj] : fmaf(beta, yrow[col], acc[i][j0 + jj]);
                        }
                    }
                }
            }
        }
    }
}

// ========================================================================================================
// RDNA2 Narrow/Small-T Kernel: 64x64x32 Direct Compressed-Weight GEMM
//   - 256 threads (8 wave32s = 2M x 4N), 4x4 FP32 acc/thread, 16 KiB double-buffered LDS (0 bank conflicts!)
// ========================================================================================================
template <int TY, bool X_IS_BF16>
__global__ void __launch_bounds__(kDdThreads, 2)
hip_direct_dense_64x64_kernel(const uint16_t* __restrict__ X, MultiArgs args, int T, int K,
                              int64_t ldx, float beta) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK2 = 16;

    __shared__ __align__(16) uint32_t sA[2][kBK2][kBM];
    __shared__ __align__(16) uint32_t sB[2][kBK2][kBN];

    int seg, bm, bn;
    dd_resolve_tile(args, kBM, kBN, seg, bm, bn);

    const uint8_t* W = args.w_ptr[seg];
    const uint16_t* Wd = args.w_d[seg];
    float* Y = args.y_ptr[seg];
    const size_t row_bytes = args.row_bytes[seg];
    const int N = args.n_rows[seg];
    const int64_t ldy = args.ldy[seg];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int lm = lane >> 2;
    const int ln = lane & 3;

    const int m_off = wm * 32 + lm * 4;
    const int n_off = wn * 16 + ln * 4;

    // X loader: 256 threads = 64 rows x 4 chunks of 8 elements (1 uint4/thread -> 0 bank conflicts!)
    const int xr = tid & 63;
    const int xq = tid >> 6;
    const int gx_row = bm + xr;
    const bool valid_x = (gx_row < T);
    const uint16_t* x_row_ptr = valid_x ? (X + static_cast<size_t>(gx_row) * ldx + xq * 8) : nullptr;

    // W loader: first 128 threads = 64 rows x 2 halves of 16 elements (0 bank conflicts!)
    const bool w_loader = (tid < 128);
    const int wr = tid & 63;
    const int wh = (tid >> 6) & 1;
    const int gw_row = bn + wr;
    const bool valid_w = w_loader && (gw_row < N);
    const uint8_t* w_row_ptr = valid_w ? (W + static_cast<size_t>(gw_row) * row_bytes) : nullptr;
    const uint16_t* wd_row_ptr = (valid_w && Wd != nullptr) ? (Wd + static_cast<size_t>(gw_row) * (K >> 5)) : nullptr;

    auto prefetch_x = [&](int sb) -> uint4 {
        return valid_x ? __ldg(reinterpret_cast<const uint4*>(x_row_ptr + static_cast<size_t>(sb) * 32u))
                       : make_uint4(0u, 0u, 0u, 0u);
    };
    auto store_x = [&](int buf, uint4 xv) {
        const int k2b = xq * 4;
        if constexpr (X_IS_BF16) {
            sA[buf][k2b + 0][xr] = dd_bf16x2_to_f16x2(xv.x);
            sA[buf][k2b + 1][xr] = dd_bf16x2_to_f16x2(xv.y);
            sA[buf][k2b + 2][xr] = dd_bf16x2_to_f16x2(xv.z);
            sA[buf][k2b + 3][xr] = dd_bf16x2_to_f16x2(xv.w);
        } else {
            sA[buf][k2b + 0][xr] = xv.x;
            sA[buf][k2b + 1][xr] = xv.y;
            sA[buf][k2b + 2][xr] = xv.z;
            sA[buf][k2b + 3][xr] = xv.w;
        }
    };

    const int nsb = K >> 5;
    if (nsb > 0) {
        const uint4 x0 = prefetch_x(0);
        const RawHalfW<TY> rw0 = dd_prefetch_half_w<TY>(w_row_ptr, wd_row_ptr, 0, wh, valid_w);
        store_x(0, x0);
        if (w_loader) {
            dd_decode_half_w<TY>(rw0, wh, valid_w, [&](int idx, uint32_t v) {
                sB[0][wh * 8 + idx][wr] = v;
            });
        }
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    int buf = 0;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const bool has_next = (sb + 1 < nsb);
        uint4 nx = make_uint4(0u, 0u, 0u, 0u);
        RawHalfW<TY> nrw{};
        if (has_next) {
            nx = prefetch_x(sb + 1);
            nrw = dd_prefetch_half_w<TY>(w_row_ptr, wd_row_ptr, sb + 1, wh, valid_w);
        }

#pragma unroll 1
        for (int kk = 0; kk < kBK2; ++kk) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][kk][m_off]);
            const uint4 b0 = *reinterpret_cast<const uint4*>(&sB[buf][kk][n_off]);
            const uint32_t av[4] = {a0.x, a0.y, a0.z, a0.w};
            const uint32_t bv[4] = {b0.x, b0.y, b0.z, b0.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = dd_fdot2(av[i], bv[j], acc[i][j]);
        }

        if (has_next) {
            buf ^= 1;
            store_x(buf, nx);
            if (w_loader) {
                dd_decode_half_w<TY>(nrw, wh, valid_w, [&](int idx, uint32_t v) {
                    sB[buf][wh * 8 + idx][wr] = v;
                });
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = bm + m_off + i;
        if (row >= T) continue;
        float* yrow = Y + static_cast<size_t>(row) * ldy;
        const int col0 = bn + n_off;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = col0 + j;
            if (col < N) {
                yrow[col] = (beta == 0.0f) ? acc[i][j] : fmaf(beta, yrow[col], acc[i][j]);
            }
        }
    }
}

// ========================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) Native FP16 WMMA Direct Compressed-Weight GEMM (64x128x32)
// ========================================================================================================
#if STRATA_HIP_DD_WMMA
#if STRATA_HIP_DD_W11
constexpr int kDdWmmaKL = 16;
#define DD_W_KOFF(hi) 0
#define DD_W_ROW(i, hi) (2 * (i) + (hi))
#else
constexpr int kDdWmmaKL = 8;
#define DD_W_KOFF(hi) ((hi) * 8)
#define DD_W_ROW(i, hi) ((hi) * 8 + (i))
#endif

typedef _Float16 dd_wh_t __attribute__((ext_vector_type(kDdWmmaKL)));
typedef float dd_wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ dd_wf8_t dd_wmma_f16(const uint16_t* a_ptr, const uint16_t* b_ptr, dd_wf8_t c) {
    dd_wh_t af, bf;
    __builtin_memcpy(&af, a_ptr, sizeof(af));
    __builtin_memcpy(&bf, b_ptr, sizeof(bf));
#if STRATA_HIP_DD_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
#endif
}

template <int TY, bool X_IS_BF16>
__global__ void __launch_bounds__(kDdThreads, 2)
hip_direct_dense_wmma_kernel(const uint16_t* __restrict__ X, MultiArgs args, int T, int K,
                             int64_t ldx, float beta) {
    constexpr int kBM = 64;
    constexpr int kBN = 128;
    constexpr int kBK = 32;
    constexpr int kStr = kBK + 8;

    __shared__ __align__(16) uint16_t sA[2][kBM][kStr];
    __shared__ __align__(16) uint16_t sB[2][kBN][kStr];

    int seg, bm, bn;
    dd_resolve_tile(args, kBM, kBN, seg, bm, bn);

    const uint8_t* W = args.w_ptr[seg];
    const uint16_t* Wd = args.w_d[seg];
    float* Y = args.y_ptr[seg];
    const size_t row_bytes = args.row_bytes[seg];
    const int N = args.n_rows[seg];
    const int64_t ldy = args.ldy[seg];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int ar = tid >> 2;
    const int ak = (tid & 3) * 8;
    const bool valid_x = (bm + ar < T);
    const uint16_t* x_ptr = valid_x ? (X + static_cast<size_t>(bm + ar) * ldx + ak) : nullptr;

    const int wr = tid & 127;
    const int wh = tid >> 7;
    const bool valid_w = (bn + wr < N);
    const uint8_t* w_ptr = valid_w ? (W + static_cast<size_t>(bn + wr) * row_bytes) : nullptr;
    const uint16_t* wd_ptr = (valid_w && Wd != nullptr) ? (Wd + static_cast<size_t>(bn + wr) * (K >> 5)) : nullptr;

    auto store_x = [&](int buf, uint4 av) {
        if constexpr (X_IS_BF16) {
            const uint4 cv = make_uint4(dd_bf16x2_to_f16x2(av.x), dd_bf16x2_to_f16x2(av.y),
                                        dd_bf16x2_to_f16x2(av.z), dd_bf16x2_to_f16x2(av.w));
            *reinterpret_cast<uint4*>(&sA[buf][ar][ak]) = cv;
        } else {
            *reinterpret_cast<uint4*>(&sA[buf][ar][ak]) = av;
        }
    };

    const int nsb = K >> 5;
    if (nsb > 0) {
        const uint4 av0 = valid_x ? __ldg(reinterpret_cast<const uint4*>(x_ptr)) : make_uint4(0u, 0u, 0u, 0u);
        const RawHalfW<TY> rw0 = dd_prefetch_half_w<TY>(w_ptr, wd_ptr, 0, wh, valid_w);
        store_x(0, av0);
        uint32_t* sb_dst = reinterpret_cast<uint32_t*>(&sB[0][wr][wh * 16]);
        dd_decode_half_w<TY>(rw0, wh, valid_w, [&](int idx, uint32_t v) { sb_dst[idx] = v; });
    }
    __syncthreads();

    dd_wf8_t acc[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) acc[mt][nt] = dd_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int buf = 0;
#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const bool has_next = (sb + 1 < nsb);
        uint4 nav = make_uint4(0u, 0u, 0u, 0u);
        RawHalfW<TY> nrw{};
        if (has_next) {
            nav = valid_x ? __ldg(reinterpret_cast<const uint4*>(x_ptr + static_cast<size_t>(sb + 1) * 32u))
                          : make_uint4(0u, 0u, 0u, 0u);
            nrw = dd_prefetch_half_w<TY>(w_ptr, wd_ptr, sb + 1, wh, valid_w);
        }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16 + DD_W_KOFF(hi);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint16_t* ap = &sA[buf][wm * 32 + mt * 16 + l16][koff];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint16_t* bp = &sB[buf][wn * 32 + nt * 16 + l16][koff];
                    acc[mt][nt] = dd_wmma_f16(ap, bp, acc[mt][nt]);
                }
            }
        }

        if (has_next) {
            buf ^= 1;
            store_x(buf, nav);
            uint32_t* sb_dst = reinterpret_cast<uint32_t*>(&sB[buf][wr][wh * 16]);
            dd_decode_half_w<TY>(nrw, wh, valid_w, [&](int idx, uint32_t v) { sb_dst[idx] = v; });
            __syncthreads();
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = bn + wn * 32 + nt * 16 + l16;
            if (col >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = bm + wm * 32 + mt * 16 + DD_W_ROW(i, hi);
                if (row < T) {
                    float* dst = Y + static_cast<size_t>(row) * ldy + col;
                    *dst = (beta == 0.0f) ? acc[mt][nt][i] : fmaf(beta, *dst, acc[mt][nt][i]);
                }
            }
        }
    }
}
#endif

struct DdDevInfo {
    int mode = 0;  // 0 unknown, 1 RDNA2 fdot2, 2 RDNA3/4 WMMA, -1 unsupported
    int cus = 28;
};

static DdDevInfo dev_info() {
    static std::atomic<int> mode_cache[64] = {};
    static std::atomic<int> cu_cache[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void) hipGetLastError();
        return {-1, 28};
    }
    int m = mode_cache[dev].load(std::memory_order_relaxed);
    if (m != 0) return {m, cu_cache[dev].load(std::memory_order_relaxed)};
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        (void) hipGetLastError();
        return {-1, 28};
    }
    int mode = -1;
    if (prop.warpSize == 32) {
        if (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0) {
            mode = 1;
        } else if (strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ||
                   strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName)) {
#if STRATA_HIP_DD_WMMA
            mode = 2;
#else
            mode = 1;
#endif
        }
    }
    const int cus = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 28;
    cu_cache[dev].store(cus, std::memory_order_relaxed);
    mode_cache[dev].store(mode, std::memory_order_relaxed);
    return {mode, cus};
}

static int mode_env() {
    static const int m = [] {
        const char* v = std::getenv("SLENDER_HIP_DIRECT_DENSE");
        if (v == nullptr || v[0] == '\0') return 1;
        return std::atoi(v);
    }();
    return m;
}

static bool type_ok(int ty) {
    return ty == 8 || ty == 10 || ty == 11 || ty == 12 || ty == 13 || ty == 14 || ty == 20 || ty == 23 || ty == 39;
}

static bool type_blk256(int ty) {
    return ty == 10 || ty == 11 || ty == 12 || ty == 13 || ty == 14 || ty == 23;
}

static size_t row_bytes_of(int ty, int64_t K) {
    switch (ty) {
        case 8:  return static_cast<size_t>(K >> 5) * 34u;
        case 10: return static_cast<size_t>(K >> 8) * 84u;
        case 11: return static_cast<size_t>(K >> 8) * 110u;
        case 12: return static_cast<size_t>(K >> 8) * 144u;
        case 13: return static_cast<size_t>(K >> 8) * 176u;
        case 14: return static_cast<size_t>(K >> 8) * 210u;
        case 20: return static_cast<size_t>(K >> 5) * 18u;
        case 23: return static_cast<size_t>(K >> 8) * 136u;
        case 39: return static_cast<size_t>(K >> 5) * 17u;
        default: return 0u;
    }
}

template <int TY, bool X_IS_BF16>
static bool dispatch_typed(const uint16_t* X, const MultiArgs& args_in, int T, int K, int64_t ldx,
                           float beta, const DdDevInfo& info, hipStream_t st) {
#if STRATA_HIP_DD_WMMA
    if (info.mode == 2 && T >= 16) {
        MultiArgs a = args_in;
        int nb_acc = 0;
        for (int s = 0; s < a.num_segs; ++s) {
            nb_acc += (a.n_rows[s] + 127) / 128;
            a.nb_end[s] = nb_acc;
        }
        a.total_nb = nb_acc;
        a.total_mb = (T + 63) / 64;
        const unsigned grid = static_cast<unsigned>(a.total_nb * a.total_mb);
        hip_direct_dense_wmma_kernel<TY, X_IS_BF16><<<grid, kDdThreads, 0, st>>>(X, a, T, K, ldx, beta);
        return hipGetLastError() == hipSuccess;
    }
#endif
    int total_nb128 = 0;
    int max_n = 0;
    for (int s = 0; s < args_in.num_segs; ++s) {
        total_nb128 += (args_in.n_rows[s] + 127) / 128;
        if (args_in.n_rows[s] > max_n) max_n = args_in.n_rows[s];
    }
    const int total_mb128 = (T + 127) / 128;
    const bool use_128 = (static_cast<int64_t>(total_nb128) * total_mb128 >= static_cast<int64_t>(info.cus) * 2) &&
                         T >= 96 && max_n >= 96;
    MultiArgs a = args_in;
    if (use_128) {
        int nb_acc = 0;
        for (int s = 0; s < a.num_segs; ++s) {
            nb_acc += (a.n_rows[s] + 127) / 128;
            a.nb_end[s] = nb_acc;
        }
        a.total_nb = nb_acc;
        a.total_mb = total_mb128;
        const unsigned grid = static_cast<unsigned>(a.total_nb * a.total_mb);
        hip_direct_dense_128x128_kernel<TY, X_IS_BF16><<<grid, kDdThreads, 0, st>>>(X, a, T, K, ldx, beta);
    } else {
        int nb_acc = 0;
        for (int s = 0; s < a.num_segs; ++s) {
            nb_acc += (a.n_rows[s] + 63) / 64;
            a.nb_end[s] = nb_acc;
        }
        a.total_nb = nb_acc;
        a.total_mb = (T + 63) / 64;
        const unsigned grid = static_cast<unsigned>(a.total_nb * a.total_mb);
        hip_direct_dense_64x64_kernel<TY, X_IS_BF16><<<grid, kDdThreads, 0, st>>>(X, a, T, K, ldx, beta);
    }
    return hipGetLastError() == hipSuccess;
}

template <bool X_IS_BF16>
static bool try_launch_multi(const uint16_t* X, int ggml_type, const NativeMultiSeg* segs, int num_segs,
                             int64_t T, int64_t K, int64_t ldx, float beta, void* stream) {
    const int env_m = mode_env();
    if (env_m == 0 || num_segs < 1 || num_segs > 3 || !type_ok(ggml_type)) return false;
    if (T <= 0 || K <= 0 || T > INT_MAX || K > INT_MAX) return false;
    if ((K & 31) != 0 || (type_blk256(ggml_type) && (K & 255) != 0)) return false;
    const int64_t ldx_eff = (ldx > 0) ? ldx : K;
    if ((ldx_eff & 7) != 0 || (reinterpret_cast<uintptr_t>(X) & 15u) != 0) return false;
    const DdDevInfo info = dev_info();
    if (info.mode <= 0) return false;
    // Physics-optimal T break-even on RDNA2 (without WMMA): when T is huge and K > 512, dequantizing W ONCE
    // (~0.18 ms) + running pure FP16/BF16 hip_dense_gemm beats re-dequantizing W across 32+ M-tiles; for small/medium T,
    // skinny K <= 512 (e.g. hc_up: -363 ms / 1.57x!), and RDNA3/4 WMMA, direct compressed GEMM wins decisively!
    if (info.mode == 1 && env_m == 1 && K > 512) {
        const int64_t t_max = (ggml_type == 8 || ggml_type == 20 || ggml_type == 39) ? 1024 : 512;
        if (T > t_max) return false;
    }

    const size_t rb = row_bytes_of(ggml_type, K);
    MultiArgs a{};
    a.num_segs = num_segs;
    for (int s = 0; s < num_segs; ++s) {
        if (segs[s].ggml_type != ggml_type || segs[s].W_blocks == nullptr || segs[s].Y == nullptr ||
            segs[s].N <= 0 || segs[s].N > INT_MAX) return false;
        const int64_t ldy_eff = (segs[s].ldy > 0) ? segs[s].ldy : segs[s].N;
        if (ldy_eff < segs[s].N) return false;
        if (ggml_type == 8) {
            strata::kernels::Q8SoaView soa{};
            if (strata::kernels::native_q8_0_soa_lookup(segs[s].W_blocks, soa) &&
                soa.n_in == static_cast<int>(K) && soa.n_out == static_cast<int>(segs[s].N)) {
                a.w_ptr[s] = reinterpret_cast<const uint8_t*>(soa.qs);
                a.w_d[s] = soa.d;
                a.row_bytes[s] = static_cast<size_t>(K);
            } else {
                if ((reinterpret_cast<uintptr_t>(segs[s].W_blocks) & 1u) != 0) return false;
                a.w_ptr[s] = static_cast<const uint8_t*>(segs[s].W_blocks);
                a.w_d[s] = nullptr;
                a.row_bytes[s] = rb;
            }
        } else {
            if (ggml_type != 39 && (reinterpret_cast<uintptr_t>(segs[s].W_blocks) & 1u) != 0) return false;
            a.w_ptr[s] = static_cast<const uint8_t*>(segs[s].W_blocks);
            a.w_d[s] = nullptr;
            a.row_bytes[s] = rb;
        }
        a.y_ptr[s] = segs[s].Y;
        a.n_rows[s] = static_cast<int>(segs[s].N);
        a.ldy[s] = ldy_eff;
    }

    const hipStream_t st = static_cast<hipStream_t>(stream);
    if constexpr (X_IS_BF16) {
        if (ggml_type == 8) return dispatch_typed<8, true>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
        return false;
    } else {
        switch (ggml_type) {
            case 8:  return dispatch_typed<8,  false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 10: return dispatch_typed<10, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 11: return dispatch_typed<11, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 12: return dispatch_typed<12, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 13: return dispatch_typed<13, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 14: return dispatch_typed<14, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 20: return dispatch_typed<20, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 23: return dispatch_typed<23, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            case 39: return dispatch_typed<39, false>(X, a, static_cast<int>(T), static_cast<int>(K), ldx_eff, beta, info, st);
            default: return false;
        }
    }
}

}  // namespace hip_direct_dense
#endif

}  // namespace

bool prompt_f16() {
#if defined(__HIPCC__)
    constexpr int kMaxDev = 64;
    static std::atomic<int8_t> cached[kMaxDev] = {};   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDev) { (void) hipGetLastError(); return false; }
    if (const int8_t c = cached[dev].load(std::memory_order_relaxed)) return c == 2;
    // Opt-in (#835): only STRATA_HIP_PROMPT_F16=1 turns it on.  It changes the prompt path's numbers (an FP16 rounding of
    // each 16-bit GEMM's output), so no card gets it unasked.  On gfx103x it is ~2x faster, so we say so once.
    const char* e = std::getenv("STRATA_HIP_PROMPT_F16");
    const bool on = e != nullptr && e[0] == '1';
    hipDeviceProp_t p{};
    if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); p.gcnArchName[0] = 0; }
    if (on) std::fprintf(stderr, "slenderengine prefill: HIP device %d%s%s - STRATA_HIP_PROMPT_F16=1: the prompt's 16-bit GEMMs run FP16 in and out "
                                 "(rocBLAS is tuned only for that on gfx103x; not bit-identical to the default)%s",
                         dev, p.gcnArchName[0] ? " " : "", p.gcnArchName, "\n");
    else if (e == nullptr && std::strncmp(p.gcnArchName, "gfx103", 6) == 0
#if !defined(STRATA_HIP_GFX906)
             && !strata::kernels::hip_dense_gemm_enabled()
#endif
    )
        std::fprintf(stderr, "slenderengine prefill: HIP device %d %s - tip: STRATA_HIP_PROMPT_F16=1 reads long prompts about 2x faster here "
                             "(FP16 prompt GEMMs, rocBLAS is tuned only for FP16 on gfx103x; the numbers differ slightly, see docs/AMD_HIP.md)%s",
                     dev, p.gcnArchName, "\n");
    cached[dev].store(on ? 2 : 1, std::memory_order_relaxed);
    return on;
#else
    return false;
#endif
}

// A padded X (ldx > K) no kernel took: its rows copied to a contiguous FP16 buffer of stride K.  Grown, never shrunk
// (one buffer per Gemm; a padded X only arrives from STRATA_PF_PAD's producers).  One 2-D copy: the same values, and
// the ordinary paths below then read them exactly as if the producer had written them unpadded.
const uint16_t* Gemm::unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx) {
    if (X == nullptr || T <= 0 || K <= 0 || ldx <= K) return nullptr;
    const int64_t need = T * K;
    if (need > unpadded_x_elems_) {
        if (unpadded_x_ != nullptr) { cudaFree(unpadded_x_); unpadded_x_ = nullptr; unpadded_x_elems_ = 0; }
        void* p = nullptr;
        if (cudaMalloc(&p, (size_t) need * sizeof(uint16_t)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        unpadded_x_ = (uint16_t*) p;
        unpadded_x_elems_ = need;
    }
    if (cudaMemcpy2DAsync(unpadded_x_, (size_t) K * sizeof(uint16_t), X, (size_t) ldx * sizeof(uint16_t),
                          (size_t) K * sizeof(uint16_t), (size_t) T, cudaMemcpyDeviceToDevice,
                          (cudaStream_t) stream_) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return unpadded_x_;
}

bool gemm_dequant_side() {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_DEQUANT_SIDE"); return v && v[0] == '1'; }();
    return on;
#endif
}

Gemm::~Gemm() {
    for (W16Entry& e : w16_) if (e.d) (void) cudaFree(e.d);
    for (void* e : side_ready_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    for (void* e : side_free_)
        if (e) (void) cudaEventDestroy((cudaEvent_t) e);
    if (side_stream_) (void) cudaStreamDestroy((cudaStream_t) side_stream_);
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    delete static_cast<strata::prefill::mmq::Context*>(mmq_ctx_);
    if (mmq_buf_) cudaFree(mmq_buf_);
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    delete static_cast<RocBlasState*>(rocblas_state_);
#endif
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (tc_w_) cudaFree(tc_w_);
    if (tc_x_) cudaFree(tc_x_);
    if (unpadded_x_) cudaFree(unpadded_x_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    invalidate_act_cache();
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    return true;
}

void* Gemm::cublas_handle() const {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(__APPLE__)
    return nullptr;
#else
    return handle_;
#endif
}

bool Gemm::warm_cublas(int device) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(__APPLE__)
    (void) device;
    return false;
#else
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (prev != device && cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cublasHandle_t h = nullptr;
    const cublasStatus_t s = cublasCreate(&h);
    if (s == CUBLAS_STATUS_SUCCESS && h != nullptr) (void) cublasDestroy(h);
    (void) cudaGetLastError();
    if (prev != device) (void) cudaSetDevice(prev);
    return s == CUBLAS_STATUS_SUCCESS;
#endif
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    invalidate_act_cache();
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
}

bool Gemm::set_dequant_side(uint16_t* scratch2, std::string& err) {
    side_scratch_ = scratch2;
    side_cur_ = 0;
    invalidate_act_cache();
    if (scratch2 == nullptr) return true;
    if (side_stream_ == nullptr) {   // once: the stream and the four events outlive every rebind
        cudaStream_t s = nullptr;
        if (const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); e != cudaSuccess) {
            err = std::string("prefill gemm: dequant side stream: ") + cudaGetErrorString(e);
            side_scratch_ = nullptr;
            return false;
        }
        side_stream_ = s;
        for (int i = 0; i < 2; ++i) {
            cudaEvent_t r = nullptr, f = nullptr;
            const bool made = cudaEventCreateWithFlags(&r, cudaEventDisableTiming) == cudaSuccess &&
                              cudaEventCreateWithFlags(&f, cudaEventDisableTiming) == cudaSuccess;
            side_ready_[i] = r;   // kept even on a failure: the destructor frees what was made
            side_free_[i] = f;
            if (!made) {
                err = "prefill gemm: dequant side events";
                side_scratch_ = nullptr;
                return false;
            }
        }
    }
    // both scratches are free once what the compute stream holds now is done (a rebind follows a stream sync, so
    // this is belt and braces; a wait on an event never recorded would pass anyway)
    for (int i = 0; i < 2; ++i)
        (void) cudaEventRecord((cudaEvent_t) side_free_[i], (cudaStream_t) stream_);
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // #240: every failure names the call and the real status, so "no VRAM" can be told from a broken install
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
    rocblas_state_ = create_rocblas_state(stream).release();
#endif
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    invalidate_act_cache();
#if !defined(__HIPCC__) && !defined(STRATA_EXPERIMENTAL_SM60)
    // Warm up cuBLAS's BF16 kernel heuristic/module table at init time (mirrors rocBLAS's startup warmup above)
    // so the first prompt's Layer-0 GDN alpha/beta BF16 GEMM never eats ~80-95 ms of one-time cuBLAS lazy init.
    if (scratch_ != nullptr && scratch_elems_ >= 3 * 64 * 64) {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(major) >= 8) {
            const float one = 1.0f, zero = 0.0f;
            (void) cudaMemsetAsync(scratch_, 0, (size_t) (3 * 64 * 64) * 2, (cudaStream_t) stream_);
            (void) cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, 64, 64, 64, &one, scratch_, CUDA_R_16BF, 64,
                                scratch_ + 64 * 64, CUDA_R_16BF, 64, &zero,
                                reinterpret_cast<float*>(scratch_ + 2 * 64 * 64), CUDA_R_32F, 64,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    return true;
}

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = 10 * strata::cc_major_of(major) + strata::cc_minor_of(minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return v != nullptr && v[0] != '\0' ? std::atoi(v) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc <= 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want) {   // `have`, `want`: 2-byte elements
    if (have >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections and the 2560-row output projections (6144 and 4096
// columns), each from a T where the FP32 route (its conversions included) is the faster one or within ~7% of the FP16
// call (the gate projection below ~1300 tokens, the 4096-column output projection near 4096) and well above the T
// where the two stop agreeing bitwise.  Every other shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    if (K == 2048 && (N == 8192 || N == 12288)) return 256;
    if (K == 2048 && N == 4096) return 512;
    if (N == 2048 && (K == 4096 || K == 8192)) return 4096;
    return 0;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "slenderengine: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "slenderengine: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: STRATA_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("STRATA_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
// `have`, `want`: FP32 elements (the buffers are the instance's 2-byte tc_ buffers, sized in 2-byte elements)
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want * 2) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (K <= 0 || !rdna2_sgemm_on(N)) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
    if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * rows * K) (void) hipStreamSynchronize((hipStream_t) stream_);
    if (!rdna2_grow(tc_w_, tc_w_elems_, N * K) || !rdna2_grow(tc_x_, tc_x_elems_, rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}
#endif

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return bf16_path() == 1;
#endif
}
__global__ void f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
#if !defined(__HIPCC__)
namespace {
// Bandwidth-bound skinny BF16 projection Y[T, N] = beta * Y[T, N] + X[T, K] . W[N, K]^T for N <= 4, K % 8 == 0.
// Replaces cuBLAS's slow SIMT fallback when N is not a Tensor-Core multiple of 8 (e.g. hc_inject N=4, sh_gate N=1).
// 1 CTA = 1 token row, 256 threads (8 warps), 16-byte vectorized uint4 loads, L2-resident W, deterministic 8-warp reduction.
template <int N_T>
__global__ void __launch_bounds__(256)
bf16_skinny_gemv_nt_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                           int64_t K, int64_t ldx, int64_t ldy, float beta) {
    const int64_t t = (int64_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X + t * ldx);
    const uint4* w4 = reinterpret_cast<const uint4*>(W);

    float acc[N_T];
#pragma unroll
    for (int n = 0; n < N_T; ++n) acc[n] = 0.0f;

    for (int64_t i = tid; i < k8; i += 256) {
        const uint4 xv = x4[i];
        const float x0 = __uint_as_float((xv.x & 0xFFFFu) << 16);
        const float x1 = __uint_as_float(xv.x & 0xFFFF0000u);
        const float x2 = __uint_as_float((xv.y & 0xFFFFu) << 16);
        const float x3 = __uint_as_float(xv.y & 0xFFFF0000u);
        const float x4f = __uint_as_float((xv.z & 0xFFFFu) << 16);
        const float x5 = __uint_as_float(xv.z & 0xFFFF0000u);
        const float x6 = __uint_as_float((xv.w & 0xFFFFu) << 16);
        const float x7 = __uint_as_float(xv.w & 0xFFFF0000u);
#pragma unroll
        for (int n = 0; n < N_T; ++n) {
            const uint4 wv = __ldg(w4 + (int64_t) n * k8 + i);
            acc[n] = fmaf(x0, __uint_as_float((wv.x & 0xFFFFu) << 16), acc[n]);
            acc[n] = fmaf(x1, __uint_as_float(wv.x & 0xFFFF0000u), acc[n]);
            acc[n] = fmaf(x2, __uint_as_float((wv.y & 0xFFFFu) << 16), acc[n]);
            acc[n] = fmaf(x3, __uint_as_float(wv.y & 0xFFFF0000u), acc[n]);
            acc[n] = fmaf(x4f, __uint_as_float((wv.z & 0xFFFFu) << 16), acc[n]);
            acc[n] = fmaf(x5, __uint_as_float(wv.z & 0xFFFF0000u), acc[n]);
            acc[n] = fmaf(x6, __uint_as_float((wv.w & 0xFFFFu) << 16), acc[n]);
            acc[n] = fmaf(x7, __uint_as_float(wv.w & 0xFFFF0000u), acc[n]);
        }
    }

    __shared__ float smem[N_T][8];
#pragma unroll
    for (int n = 0; n < N_T; ++n) {
        float v = acc[n];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) smem[n][warp] = v;
    }
    __syncthreads();

    if (tid < N_T) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[tid][w];
        float* y_ptr = Y + t * ldy + tid;
        *y_ptr = (beta == 0.0f) ? sum : fmaf(beta, *y_ptr, sum);
    }
}

inline void launch_bf16_skinny_gemv_nt(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                                       int64_t ldx, int64_t ldy, float beta, void* stream) {
    switch (N) {
        case 1:
            bf16_skinny_gemv_nt_kernel<1><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, W, Y, K, ldx, ldy, beta);
            break;
        case 2:
            bf16_skinny_gemv_nt_kernel<2><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, W, Y, K, ldx, ldy, beta);
            break;
        case 3:
            bf16_skinny_gemv_nt_kernel<3><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, W, Y, K, ldx, ldy, beta);
            break;
        case 4:
            bf16_skinny_gemv_nt_kernel<4><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(X, W, Y, K, ldx, ldy, beta);
            break;
        default:
            break;
    }
}

// Fused multi-segment small BF16 Tensor-Core GEMM (sm_80+): packs 1..3 weight matrices sharing X[T, K]
// (e.g. GDN ssm_alpha + ssm_beta: 32+32 = 64 cols -> 1 tile reading X once!) into a single 64x64x64 cp.async
// 3-stage mma.m16n8k16.row.col.f32.bf16.bf16.f32 launch with deterministic K-order independent of T.
constexpr int TH_BM = 64, TH_BN = 64, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
constexpr int64_t kThinMaxTotalN = 256;

__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    (void) smem; (void) gmem; (void) valid; __trap();
#endif
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void th_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1; __trap();
#endif
}

struct ThinMultiSegs {
    const uint16_t* W[3];
    float* Y[3];
    int n_off[4];
    int64_t ldy[3];
    int n;
};

__global__ void __launch_bounds__(128)
bf16_thin_multi_kernel(const uint16_t* __restrict__ X, ThinMultiSegs sg, int T, int K, float beta) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = (int) blockIdx.x * TH_BN;
    const int total_N = sg.n > 2 ? sg.n_off[3] : (sg.n > 1 ? sg.n_off[2] : sg.n_off[1]);
    const int KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const int g_row = n0 + row;
            const bool ok = g_row < total_N;
            const bool is2 = (sg.n > 2 && g_row >= sg.n_off[2]);
            const bool is1 = (!is2 && sg.n > 1 && g_row >= sg.n_off[1]);
            const uint16_t* w_base = is2 ? sg.W[2] : (is1 ? sg.W[1] : sg.W[0]);
            const int local_row = g_row - (is2 ? sg.n_off[2] : (is1 ? sg.n_off[1] : 0));
            const uint16_t* w_src = ok ? (w_base + (int64_t) local_row * K + kt * TH_BK + ch * 8) : sg.W[0];
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), w_src, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int wm = warp >> 1, wn = warp & 1;   // 32 tokens x 32 output rows per warp
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2));
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma_bf16(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g_col = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (g_col >= total_N) continue;
                    const bool is2 = (sg.n > 2 && g_col >= sg.n_off[2]);
                    const bool is1 = (!is2 && sg.n > 1 && g_col >= sg.n_off[1]);
                    float* y_base = is2 ? sg.Y[2] : (is1 ? sg.Y[1] : sg.Y[0]);
                    const int64_t ldy = is2 ? sg.ldy[2] : (is1 ? sg.ldy[1] : sg.ldy[0]);
                    const int local_col = g_col - (is2 ? sg.n_off[2] : (is1 ? sg.n_off[1] : 0));
                    float* y = y_base + t * ldy + local_col;
                    *y = beta != 0.0f ? (*y + acc[mt][nt][rh * 2 + e]) : acc[mt][nt][rh * 2 + e];
                }
        }
#else
    (void) X; (void) sg; (void) T; (void) K; (void) beta; __trap();
#endif
}

bool bf16_thin_multi_supported() {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_PF_BF16_MULTI");
        if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_PF_BF16_MULTI");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (!env_on) return false;
    static int ok[64] = {};   // 0 = unchecked, 1 = ok, -1 = no
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int maj = 0;
        cudaFuncAttributes fa{};
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(maj) >= 8 &&
            cudaFuncGetAttributes(&fa, bf16_thin_multi_kernel) == cudaSuccess &&
            fa.binaryVersion >= 80 &&
            cudaFuncSetAttribute(bf16_thin_multi_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, TH_SMEM) == cudaSuccess) {
            ok[dev] = 1;
        } else {
            cudaGetLastError();
            ok[dev] = -1;
        }
    }
    return ok[dev] == 1;
}
}  // namespace
#endif
void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef STRATA_USE_HIP
    // opt-in STRATA_PF_BF16_SMALL=1 / SLENDER_PF_BF16_SMALL=1 (gfx11): the prompt's narrow BF16 products (router, gates:
    // N 1..512, K >= 64) on the matrix cores, through the hyper-connection down kernel with no inject half.  The library
    // kernels take about 1.2 ms each for these on a Strix Halo.  FP32 accumulation in another k order: rounding-level.
    static const bool small_on = [] { const char* v = slender::env_get("PF_BF16_SMALL"); return v && v[0] == '1'; }();
    if (small_on && !f16_io_ && !x_f16 && beta == 0.0f && ldy == N && N <= 512 && K >= 64 &&
        strata_pf_hcdown_bf16(X, ldx ? ldx : K, W, W, N, 0, Y, Y, T, K, stream_)) {
        return;
    }
    // #313 (opt-in STRATA_WMMA_GEMM=1; STRATA_WMMA_BF16=0 excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before
    // hipBLASLt; it returns false for shapes it does not take (and off gfx11) and this falls through
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        invalidate_act_cache();
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // Native RDNA wave32 BF16 -> FP32 dense prefill GEMM + skinny N=1..8 DPP GEMV (opt-out: SLENDER_HIP_NATIVE_GEMM=0).
#if !defined(STRATA_HIP_GFX906)
    if (strata::kernels::hip_dense_gemm_bf16(X, W, Y, T, N, K, ldx, ldy, beta, stream_)) return;
#endif
    // a padded X (STRATA_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;
#endif
#if !defined(__HIPCC__)
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            if (grow(tc_w_, tc_w_elems_, mult * w_rows * K) && grow(tc_x_, tc_x_elems_, mult * x_rows * K)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
#if !defined(__HIPCC__)
    static const bool skinny_bf16_on = [] {
        const char* v = std::getenv("STRATA_PF_SKINNY_BF16");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const int64_t ldx_eff = ldx ? ldx : K;
    if (skinny_bf16_on && N >= 1 && N <= 4 && K > 0 && (K % 8) == 0 && (ldx_eff % 8) == 0 &&
        T <= INT_MAX && ((uintptr_t) X & 15u) == 0 && ((uintptr_t) W & 15u) == 0) {
        launch_bf16_skinny_gemv_nt(X, W, Y, T, N, K, ldx_eff, ldy, beta, stream_);
        return;
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
}

void Gemm::bf16_multi(const uint16_t* X, const BF16MultiSeg* segs, int num_segs, int64_t T, int64_t K, float beta) {
    if (T <= 0 || num_segs <= 0 || segs == nullptr) return;
#if !defined(__HIPCC__)
    bool can_fuse = num_segs >= 1 && num_segs <= 3 && K > 0 && (K % TH_BK) == 0 && T <= INT_MAX &&
                    (beta == 0.0f || beta == 1.0f) && ((uintptr_t) X & 15u) == 0 && bf16_path() == 0 &&
                    bf16_thin_multi_supported();
    int64_t total_N = 0;
    for (int i = 0; can_fuse && i < num_segs; ++i) {
        if (segs[i].W == nullptr || segs[i].Y == nullptr || segs[i].N <= 0 || ((uintptr_t) segs[i].W & 15u) != 0) {
            can_fuse = false;
            break;
        }
        total_N += segs[i].N;
    }
    if (can_fuse && total_N > 0 && total_N <= kThinMaxTotalN) {
        ThinMultiSegs sg{};
        sg.n = num_segs;
        sg.n_off[0] = 0;
        for (int i = 0; i < num_segs; ++i) {
            sg.W[i] = segs[i].W;
            sg.Y[i] = segs[i].Y;
            sg.n_off[i + 1] = sg.n_off[i] + (int) segs[i].N;
            sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
        }
        const dim3 grid((unsigned) ((total_N + TH_BN - 1) / TH_BN), (unsigned) ((T + TH_BM - 1) / TH_BM));
        bf16_thin_multi_kernel<<<grid, 128, TH_SMEM, (cudaStream_t) stream_>>>(X, sg, (int) T, (int) K, beta);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "prefill gemm: bf16_multi: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
#endif
    for (int i = 0; i < num_segs; ++i) {
        bf16(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy, beta);
    }
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt (falls through when false)
    static const bool wmma_on = [] { const char* v = std::getenv("STRATA_WMMA_GEMM"); return v && v[0] != 0 && v[0] != '0'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;   // S23: opt-in
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0; min_t > 0 && T >= min_t && dense_f32_on()) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T + n_sl - 1) / n_sl;
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * x_rows * K) cudaStreamSynchronize((cudaStream_t) stream_);
        if (grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    // Native RDNA wave32 FP16 -> FP32 dense prefill GEMM using v_dot2_f32_f16 / WMMA (opt-out: SLENDER_HIP_NATIVE_GEMM=0).
#if !defined(STRATA_HIP_GFX906)
    if (strata::kernels::hip_dense_gemm_f16(X, W, Y, T, N, K, 0, ldy, beta, stream_)) return;
#endif
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx f16");
#endif
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx f16");
}

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up((size_t) kRows * 4);
    if (!mmq_buf_) {
        if (cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), kRows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    invalidate_act_cache();
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        (void) hipStreamSynchronize((hipStream_t) stream_);
        if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "slenderengine prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)%s",
                         bad, (long long) T, (long long) N, (long long) K, "\n");
            (void) hipMemcpyToSymbol(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count);
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

void Gemm::layer_cache_release() {
    if (lc_arena_ != nullptr) {
        cudaStreamSynchronize((cudaStream_t) stream_);
        cudaFree(lc_arena_);
    }
    lc_arena_ = nullptr;
    lc_.clear();
    lc_cur_ = 0;
}

#if !defined(__HIPCC__)
namespace {
// Vectorized BF16 -> block-32 Q8 activation quantizer matching q8tc::gemm_q8_0's exact plane layout
// (`int8_t[T][K]` at offset 0, `float[T][K/32]` at align256(T*K)). Supports 4-aligned row stride `ldx >= K`.
__global__ void __launch_bounds__(256)
quantize_q8_act_bf16_kernel(const uint16_t* __restrict__ x_bf16, int8_t* __restrict__ codes,
                            float* __restrict__ scales, int T, int K, int ldx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nb = K >> 5;
    const int t = (int) blockIdx.x;
    const int blk = (int) blockIdx.y * 32 + ((int) threadIdx.x >> 3);
    const int sub = (int) threadIdx.x & 7;
    if (t >= T) return;

    const bool active = (blk < nb);
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    const int col = (blk << 5) + (sub << 2);
    if (active) {
        const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + (size_t) t * ldx + col);
        f0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
        f1 = __uint_as_float(raw.x & 0xFFFF0000u);
        f2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
        f3 = __uint_as_float(raw.y & 0xFFFF0000u);
    }
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

    if (active) {
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f0 * inv_d);
        const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f1 * inv_d);
        const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f2 * inv_d);
        const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f3 * inv_d);
        *reinterpret_cast<uint32_t*>(codes + (size_t) t * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) scales[(size_t) t * nb + blk] = d;
    }
#else
    (void) x_bf16; (void) codes; (void) scales; (void) T; (void) K; (void) ldx;
#endif
}

inline void launch_quantize_act_bf16(const uint16_t* x_bf16, void* act_buf, int T, int K, int ldx, void* stream) {
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = ((size_t) T * (size_t) K + 255u) & ~size_t(255u);
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    const int nb = K >> 5;
    const dim3 grid((unsigned) T, (unsigned) ((nb + 31) / 32));
    quantize_q8_act_bf16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x_bf16, codes, scales, T, K, ldx);
}

// Fused block-32 BF16 -> Q8 activation quantizer + skinny BF16 projection Y_inj[T, N_INJ] = X . W_inj^T.
// Uses the exact 8-lanes-per-32-element coalesced layout and amax reduction tree of `quantize_q8_act_bf16_kernel`
// (bit-identical `codes` and `scales`), while simultaneously dotting against L2-resident `w_inj` in one HBM pass.
template <int N_INJ>
__global__ void __launch_bounds__(256)
quantize_q8_act_bf16_inject_kernel(const uint16_t* __restrict__ x_bf16, int8_t* __restrict__ codes,
                                   float* __restrict__ scales, const uint16_t* __restrict__ w_inj,
                                   float* __restrict__ y_inj, int T, int K, int ldx, int ldy_inj) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nb = K >> 5;
    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int blk_off = tid >> 3;
    const int sub = tid & 7;
    if (t >= T) return;

    float acc[N_INJ];
#pragma unroll
    for (int n = 0; n < N_INJ; ++n) acc[n] = 0.0f;

    for (int blk_base = 0; blk_base < nb; blk_base += 32) {
        const int blk = blk_base + blk_off;
        const bool active = (blk < nb);
        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
        const int col = (blk << 5) + (sub << 2);
        if (active) {
            const uint2 raw = *reinterpret_cast<const uint2*>(x_bf16 + (size_t) t * ldx + col);
            f0 = __uint_as_float((raw.x & 0xFFFFu) << 16);
            f1 = __uint_as_float(raw.x & 0xFFFF0000u);
            f2 = __uint_as_float((raw.y & 0xFFFFu) << 16);
            f3 = __uint_as_float(raw.y & 0xFFFF0000u);
        }
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

        if (active) {
            const float d = amax * (1.0f / 127.0f);
            const float inv_d = amax > 0.0f ? (127.0f / amax) : 0.0f;
            const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f0 * inv_d);
            const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f1 * inv_d);
            const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f2 * inv_d);
            const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) __float2int_rn(f3 * inv_d);
            *reinterpret_cast<uint32_t*>(codes + (size_t) t * K + col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            if (sub == 0) scales[(size_t) t * nb + blk] = d;
#pragma unroll
            for (int n = 0; n < N_INJ; ++n) {
                const uint2 wraw = __ldg(reinterpret_cast<const uint2*>(w_inj + (size_t) n * K + col));
                acc[n] = fmaf(f0, __uint_as_float((wraw.x & 0xFFFFu) << 16), acc[n]);
                acc[n] = fmaf(f1, __uint_as_float(wraw.x & 0xFFFF0000u), acc[n]);
                acc[n] = fmaf(f2, __uint_as_float((wraw.y & 0xFFFFu) << 16), acc[n]);
                acc[n] = fmaf(f3, __uint_as_float(wraw.y & 0xFFFF0000u), acc[n]);
            }
        }
    }

    __shared__ float smem[N_INJ][8];
#pragma unroll
    for (int n = 0; n < N_INJ; ++n) {
        float v = acc[n];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        }
        if (lane == 0) smem[n][warp] = v;
    }
    __syncthreads();

    if (tid < N_INJ) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += smem[tid][w];
        y_inj[(size_t) t * ldy_inj + tid] = sum;
    }
#else
    (void) x_bf16; (void) codes; (void) scales; (void) w_inj; (void) y_inj;
    (void) T; (void) K; (void) ldx; (void) ldy_inj;
#endif
}

inline void launch_quantize_act_bf16_inject(const uint16_t* x_bf16, void* act_buf, const uint16_t* w_inj, float* y_inj,
                                            int T, int N_inj, int K, int ldx, int ldy_inj, void* stream) {
    if (T <= 0 || K <= 0) return;
    const size_t codes_bytes = ((size_t) T * (size_t) K + 255u) & ~size_t(255u);
    int8_t* codes = static_cast<int8_t*>(act_buf);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_buf) + codes_bytes);
    switch (N_inj) {
        case 1:
            quantize_q8_act_bf16_inject_kernel<1><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                x_bf16, codes, scales, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 2:
            quantize_q8_act_bf16_inject_kernel<2><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                x_bf16, codes, scales, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 3:
            quantize_q8_act_bf16_inject_kernel<3><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                x_bf16, codes, scales, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        case 4:
            quantize_q8_act_bf16_inject_kernel<4><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
                x_bf16, codes, scales, w_inj, y_inj, T, K, ldx, ldy_inj);
            break;
        default:
            break;
    }
}
}  // namespace
#endif

int pf_imma_2pass_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    static const int env_mode = [] {
        const char* v = std::getenv("STRATA_PF_IMMA_2PASS");
        if (v != nullptr && v[0] != '\0') {
            if (std::strcmp(v, "0") == 0) return 0;
            if (std::strcmp(v, "auto") != 0 && std::atoi(v) != 0) return 2;
        }
        // Auto-promote to full 100%-lossless 2-pass IMMA whenever user disables silent-lossy 1-pass Q8_1!
        const char* q8_off = std::getenv("STRATA_PF_Q8_TC");
        const char* kq_off = std::getenv("STRATA_MMQ_KQ");
        if ((q8_off != nullptr && q8_off[0] == '0') || (kq_off != nullptr && kq_off[0] == '0')) return 2;
        return 1;   // Hybrid auto default
    }();
    return (env_mode > 0 && imma_dense::device_supports_imma()) ? env_mode : 0;
#endif
}

bool pf_imma_2pass_enabled() { return pf_imma_2pass_mode() > 0; }
bool pf_imma_2pass_force_all() { return pf_imma_2pass_mode() >= 2; }

bool Gemm::bf16_q8_0(const uint16_t* X_bf16, const void* W_q8_0, float* Y, int64_t T, int64_t N, int64_t K,
                     int64_t ldy, int64_t ldx) {
#if defined(__HIPCC__)
#if !defined(STRATA_HIP_GFX906)
    if (T <= 0 || N <= 0) return true;
    const NativeMultiSeg seg{8, W_q8_0, Y, N, ldy > 0 ? ldy : N};
    // When f16_io_ is true (gfx103x set_act_f16), X_bf16 already holds FP16 activations!
    const bool launched = f16_io_
        ? hip_direct_dense::try_launch_multi<false>(X_bf16, 8, &seg, 1, T, K, ldx, 0.0f, stream_)
        : hip_direct_dense::try_launch_multi<true>(X_bf16, 8, &seg, 1, T, K, ldx, 0.0f, stream_);
    if (launched) return true;
#endif
    (void) X_bf16; (void) W_q8_0; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) ldx;
    return false;
#else
    if (T <= 0 || N <= 0) return true;
    const int64_t ldy_eff = ldy > 0 ? ldy : N;
    const int64_t ldx_eff = ldx > 0 ? ldx : K;
    if (K < 64 || (K % 32) != 0 || ldx_eff < K || (ldx_eff % 4) != 0 ||
        T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy_eff > INT_MAX || ldx_eff > INT_MAX ||
        ((uintptr_t) W_q8_0 & 15u) != 0 || ((uintptr_t) X_bf16 & 7u) != 0 ||
        scratch_ == nullptr || scratch_elems_ <= 0) {
        return false;
    }
    const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
    const bool q8tc_covers = (K >= 256 && (K % 256) == 0 &&
                              scratch_bytes >= strata::kernels::q8tc::act_bytes(1, (int) K) &&
                              strata::kernels::q8tc::available());
    // F04: 16-bit-exact 2-pass IMMA (full lossless when forced, or auto for non-256-aligned K like hc_up K=320!).
    if ((pf_imma_2pass_force_all() || (pf_imma_2pass_enabled() && !q8tc_covers)) &&
        scratch_bytes >= imma_dense::act_bytes(1, (int) K, false)) {
        invalidate_act_cache();
        strata::kernels::Q8SoaView soa{};
        const bool is_soa = strata::kernels::native_q8_0_soa_lookup(W_q8_0, soa) &&
                            soa.n_in == (int) K && soa.n_out == (int) N;
        auto run_chunk = [&](int64_t t0, int64_t chunk) {
            const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, false);
            imma_dense::launch_quant_2pass<2, false>(X_bf16 + t0 * ldx_eff, act, (int) chunk, (int) K,
                                                     (int) ldx_eff, (cudaStream_t) stream_);
            imma_dense::Q8MultiArgs p{};
            p.w_ptr[0] = is_soa ? static_cast<const void*>(soa.qs) : W_q8_0;
            p.w_d[0] = is_soa ? soa.d : nullptr;
            p.out[0] = Y + t0 * ldy_eff;
            p.rows[0] = (int) N;
            p.ldo[0] = (int) ldy_eff;
            p.nt_end[0] = ((int) N + 63) / 64;
            p.a_hi = act.a_hi;
            p.a_lo = act.a_lo;
            p.a_d = act.a_d;
            p.C = (int) chunk;
            p.cols = (int) K;
            p.num_segs = 1;
            if (is_soa) imma_dense::launch_q8_imma_multi<true>(p, (cudaStream_t) stream_);
            else imma_dense::launch_q8_imma_multi<false>(p, (cudaStream_t) stream_);
        };
        const size_t need_all = imma_dense::act_bytes((int) T, (int) K, false);
        if (need_all <= scratch_bytes) {
            run_chunk(0, T);
        } else {
            const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float);
            int64_t max_t = (int64_t) (scratch_bytes / per_tok);
            if (max_t > T) max_t = T;
            while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, false) > scratch_bytes) --max_t;
            if (max_t >= 128) max_t = (max_t / 128) * 128;
            else if (max_t >= 64) max_t = (max_t / 64) * 64;
            if (max_t < 1) max_t = 1;
            for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                run_chunk(t0, (T - t0 < max_t) ? (T - t0) : max_t);
            }
        }
        if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return true;
    }
    if (K < 256 || (K % 256) != 0 ||
        scratch_bytes < strata::kernels::q8tc::act_bytes(1, (int) K) ||
        !strata::kernels::q8tc::available()) {
        return false;
    }
    invalidate_act_cache();
    const size_t need_all = strata::kernels::q8tc::act_bytes((int) T, (int) K);
    if (need_all <= scratch_bytes) {
        launch_quantize_act_bf16(X_bf16, scratch_, (int) T, (int) K, (int) ldx_eff, stream_);
        strata::kernels::q8tc::gemm_q8_0(W_q8_0, scratch_, Y, (int) T, (int) N, (int) K, (int) ldy_eff, stream_);
    } else {
        const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float);
        int64_t max_t = (int64_t) (scratch_bytes / per_tok);
        if (max_t > T) max_t = T;
        while (max_t > 1 && strata::kernels::q8tc::act_bytes((int) max_t, (int) K) > scratch_bytes) --max_t;
        if (max_t >= 128) max_t = (max_t / 128) * 128;
        else if (max_t >= 64) max_t = (max_t / 64) * 64;
        if (max_t < 1) max_t = 1;
        for (int64_t t0 = 0; t0 < T; t0 += max_t) {
            const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
            launch_quantize_act_bf16(X_bf16 + t0 * ldx_eff, scratch_, (int) chunk, (int) K, (int) ldx_eff, stream_);
            strata::kernels::q8tc::gemm_q8_0(W_q8_0, scratch_, Y + t0 * ldy_eff,
                                             (int) chunk, (int) N, (int) K, (int) ldy_eff, stream_);
        }
    }
    if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
    return true;
#endif
}

bool Gemm::bf16_q8_0_with_inject(const uint16_t* X_bf16, const void* W_q8_0, float* Y, const uint16_t* W_inj_bf16,
                                 float* Y_inj, int64_t T, int64_t N, int64_t N_inj, int64_t K, int64_t ldy,
                                 int64_t ldy_inj, int64_t ldx) {
#if defined(__HIPCC__)
#if !defined(STRATA_HIP_GFX906)
    if (T <= 0) return true;
    if (N > 0 && W_q8_0 != nullptr && Y != nullptr && W_inj_bf16 != nullptr && Y_inj != nullptr && N_inj >= 1 && N_inj <= 8) {
        const NativeMultiSeg seg{8, W_q8_0, Y, N, ldy > 0 ? ldy : N};
        const bool launched = f16_io_
            ? hip_direct_dense::try_launch_multi<false>(X_bf16, 8, &seg, 1, T, K, ldx, 0.0f, stream_)
            : hip_direct_dense::try_launch_multi<true>(X_bf16, 8, &seg, 1, T, K, ldx, 0.0f, stream_);
        if (launched) {
            const int64_t ldy_inj_eff = ldy_inj > 0 ? ldy_inj : N_inj;
            if (f16_io_ || !strata::kernels::hip_dense_gemm_bf16(X_bf16, W_inj_bf16, Y_inj, T, N_inj, K, ldx, ldy_inj_eff, 0.0f, stream_)) {
                bf16(X_bf16, W_inj_bf16, Y_inj, T, N_inj, K, ldy_inj_eff, 0.0f, ldx, false);
            }
            return true;
        }
    }
#endif
    (void) X_bf16; (void) W_q8_0; (void) Y; (void) W_inj_bf16; (void) Y_inj;
    (void) T; (void) N; (void) N_inj; (void) K; (void) ldy; (void) ldy_inj; (void) ldx;
    return false;
#else
    static const bool fused_inject_on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_INJECT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    if (!fused_inject_on) return false;
    if (T <= 0) return true;
    const int64_t ldy_eff = ldy > 0 ? ldy : N;
    const int64_t ldy_inj_eff = ldy_inj > 0 ? ldy_inj : N_inj;
    const int64_t ldx_eff = ldx > 0 ? ldx : K;
    if (N <= 0 || W_inj_bf16 == nullptr || Y_inj == nullptr || N_inj < 1 || N_inj > 4 ||
        K < 64 || (K % 32) != 0 || ldx_eff < K || (ldx_eff % 4) != 0 ||
        T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy_eff > INT_MAX || ldy_inj_eff > INT_MAX || ldx_eff > INT_MAX ||
        ((uintptr_t) W_q8_0 & 15u) != 0 || ((uintptr_t) X_bf16 & 7u) != 0 || ((uintptr_t) W_inj_bf16 & 7u) != 0 ||
        scratch_ == nullptr || scratch_elems_ <= 0) {
        return false;
    }
    const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
    const bool q8tc_covers = (K >= 256 && (K % 256) == 0 &&
                              scratch_bytes >= strata::kernels::q8tc::act_bytes(1, (int) K) &&
                              strata::kernels::q8tc::available());
    // F04: 16-bit-exact 2-pass IMMA + fused 1-pass BF16 inject dot product.
    if ((pf_imma_2pass_force_all() || (pf_imma_2pass_enabled() && !q8tc_covers)) &&
        scratch_bytes >= imma_dense::act_bytes(1, (int) K, false)) {
        invalidate_act_cache();
        strata::kernels::Q8SoaView soa{};
        const bool is_soa = strata::kernels::native_q8_0_soa_lookup(W_q8_0, soa) &&
                            soa.n_in == (int) K && soa.n_out == (int) N;
        auto run_chunk = [&](int64_t t0, int64_t chunk) {
            const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, false);
            imma_dense::launch_quant_2pass_bf16_inject(X_bf16 + t0 * ldx_eff, act, W_inj_bf16,
                                                       Y_inj + t0 * ldy_inj_eff, (int) chunk, (int) N_inj, (int) K,
                                                       (int) ldx_eff, (int) ldy_inj_eff, (cudaStream_t) stream_);
            imma_dense::Q8MultiArgs p{};
            p.w_ptr[0] = is_soa ? static_cast<const void*>(soa.qs) : W_q8_0;
            p.w_d[0] = is_soa ? soa.d : nullptr;
            p.out[0] = Y + t0 * ldy_eff;
            p.rows[0] = (int) N;
            p.ldo[0] = (int) ldy_eff;
            p.nt_end[0] = ((int) N + 63) / 64;
            p.a_hi = act.a_hi;
            p.a_lo = act.a_lo;
            p.a_d = act.a_d;
            p.C = (int) chunk;
            p.cols = (int) K;
            p.num_segs = 1;
            if (is_soa) imma_dense::launch_q8_imma_multi<true>(p, (cudaStream_t) stream_);
            else imma_dense::launch_q8_imma_multi<false>(p, (cudaStream_t) stream_);
        };
        const size_t need_all = imma_dense::act_bytes((int) T, (int) K, false);
        if (need_all <= scratch_bytes) {
            run_chunk(0, T);
        } else {
            const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float);
            int64_t max_t = (int64_t) (scratch_bytes / per_tok);
            if (max_t > T) max_t = T;
            while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, false) > scratch_bytes) --max_t;
            if (max_t >= 128) max_t = (max_t / 128) * 128;
            else if (max_t >= 64) max_t = (max_t / 64) * 64;
            if (max_t < 1) max_t = 1;
            for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                run_chunk(t0, (T - t0 < max_t) ? (T - t0) : max_t);
            }
        }
        if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return true;
    }
    if (K < 256 || (K % 256) != 0 ||
        scratch_bytes < strata::kernels::q8tc::act_bytes(1, (int) K) ||
        !strata::kernels::q8tc::available()) {
        return false;
    }
    invalidate_act_cache();
    const size_t need_all = strata::kernels::q8tc::act_bytes((int) T, (int) K);
    if (need_all <= scratch_bytes) {
        launch_quantize_act_bf16_inject(X_bf16, scratch_, W_inj_bf16, Y_inj, (int) T, (int) N_inj, (int) K,
                                        (int) ldx_eff, (int) ldy_inj_eff, stream_);
        strata::kernels::q8tc::gemm_q8_0(W_q8_0, scratch_, Y, (int) T, (int) N, (int) K, (int) ldy_eff, stream_);
    } else {
        const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float);
        int64_t max_t = (int64_t) (scratch_bytes / per_tok);
        if (max_t > T) max_t = T;
        while (max_t > 1 && strata::kernels::q8tc::act_bytes((int) max_t, (int) K) > scratch_bytes) --max_t;
        if (max_t >= 128) max_t = (max_t / 128) * 128;
        else if (max_t >= 64) max_t = (max_t / 64) * 64;
        if (max_t < 1) max_t = 1;
        for (int64_t t0 = 0; t0 < T; t0 += max_t) {
            const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
            launch_quantize_act_bf16_inject(X_bf16 + t0 * ldx_eff, scratch_, W_inj_bf16, Y_inj + t0 * ldy_inj_eff,
                                            (int) chunk, (int) N_inj, (int) K, (int) ldx_eff, (int) ldy_inj_eff,
                                            stream_);
            strata::kernels::q8tc::gemm_q8_0(W_q8_0, scratch_, Y + t0 * ldy_eff,
                                             (int) chunk, (int) N, (int) K, (int) ldy_eff, stream_);
        }
    }
    if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
    return true;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    if (ggml_type == strata::kernels::fp8blk::kGgmlTypeFp8Block) {
        if (T <= 0 || N <= 0 || K <= 0) return;
        if (ldx > 0 && ldx != K) {
            const uint16_t* Xu = unpad_x(X, T, K, ldx);
            if (Xu != nullptr) {
                native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
                return;
            }
            std::fprintf(stderr, "prefill gemm: fp8_block padded X (ldx %lld, K %lld) could not be copied unpadded\n",
                         (long long) ldx, (long long) K);
            std::exit(1);
        }
#if defined(__HIPCC__)
        std::fprintf(stderr, "prefill gemm: Block-FP8 (F8_E4M3) GEMM is CUDA-only in this build\n");
        std::exit(1);
#else
        const auto* desc = static_cast<const strata::kernels::fp8blk::BlockFp8Weight*>(W_blocks);
        if (desc == nullptr || desc->w_fp8 == nullptr || desc->scale_inv == nullptr || desc->block_n <= 0 ||
            desc->block_k <= 0 || N > INT_MAX || K > INT_MAX) {
            std::fprintf(stderr, "prefill gemm: invalid BlockFp8Weight descriptor (N=%lld K=%lld)\n", (long long) N,
                         (long long) K);
            std::exit(1);
        }
        const int64_t ldy_eff = ldy > 0 ? ldy : N;
        // Direct 0-spill decode GEMV for small T <= 8 (reads 1 B/weight, zero scratch & zero persistent VRAM).
        if (T <= 8 && ldy_eff <= INT_MAX && strata::kernels::fp8blk::available()) {
            strata::kernels::fp8blk::gemv_fp8_block_f16(desc->w_fp8, desc->scale_inv, X, Y, (int) T, (int) N, (int) K,
                                                        (int) ldy_eff, beta, desc->block_n, desc->block_k, stream_);
            return;
        }
        // Prefill path: dequantize Block-FP8 into reusable scratch_ + cuBLAS FP16 Tensor-Core GEMM (zero persistent VRAM).
        invalidate_act_cache();
        if (scratch_ == nullptr || scratch_elems_ <= 0) {
            std::fprintf(stderr, "prefill gemm: fp8_block requires non-empty dequant scratch\n");
            std::exit(1);
        }
        invalidate_act_cache();
    if (N * K > scratch_elems_) {
            const int64_t rows = scratch_elems_ / K;
            if (rows <= 0) {
                std::fprintf(stderr, "prefill gemm: scratch too small for fp8_block K=%lld\n", (long long) K);
                std::exit(1);
            }
            for (int64_t r0 = 0; r0 < N; r0 += rows) {
                const int64_t n = (N - r0 < rows) ? (N - r0) : rows;
                strata::kernels::fp8blk::dequant_fp8_block_rows_to_f16(
                    desc->w_fp8, desc->scale_inv, scratch_, (int) r0, (int) n, (int) N, (int) K, desc->block_n,
                    desc->block_k, stream_);
                f16(X, scratch_, Y + r0, T, n, K, ldy_eff, beta);
            }
            if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            return;
        }
        if (side_scratch_) {
            uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
            (void) cudaStreamWaitEvent((cudaStream_t) side_stream_, (cudaEvent_t) side_free_[side_cur_], 0);
            strata::kernels::fp8blk::dequant_fp8_block_to_f16(desc->w_fp8, desc->scale_inv, s, (int) N, (int) K,
                                                              desc->block_n, desc->block_k, side_stream_);
            (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) side_stream_);
            (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
            f16(X, s, Y, T, N, K, ldy_eff, beta);
            (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
            side_cur_ ^= 1;
            return;
        }
        strata::kernels::fp8blk::dequant_fp8_block_to_f16(desc->w_fp8, desc->scale_inv, scratch_, (int) N, (int) K,
                                                          desc->block_n, desc->block_k, stream_);
        f16(X, scratch_, Y, T, N, K, ldy_eff, beta);
        return;
#endif
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // Pillar A12: Direct lossless compressed-weight GEMM (eliminates dequant_f16 -> HBM -> hip_dense_gemm roundtrip).
    // Supports padded ldx directly without unpad_x copy!
    {
        const NativeMultiSeg seg{ggml_type, W_blocks, Y, N, ldy > 0 ? ldy : N};
        if (hip_direct_dense::try_launch_multi<false>(X, ggml_type, &seg, 1, T, K, ldx, beta, stream_)) {
            return;
        }
    }
#endif
#ifdef STRATA_USE_HIP
    // S23 (opt-in STRATA_PF_PAD=1, with STRATA_PF_GEMM=1 on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    static const bool pad_on = [] { const char* v = std::getenv("STRATA_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
    // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        invalidate_act_cache();
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef STRATA_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        invalidate_act_cache();
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy)) return;
#endif
#ifdef STRATA_USE_HIP
    if (lc_bytes_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_LAYER_MIB");
        lc_bytes_ = v != nullptr ? (int64_t) std::atoll(v) * (1ll << 20) : 0;
    }
    if (lc_bytes_ > 0 && N * K * 2 <= lc_bytes_) {
        const int64_t bytes = N * K * 2;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : lc_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr) {
            if (lc_arena_ == nullptr) {
                size_t fb = 0, tb = 0;
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > (size_t) lc_bytes_ + (64ull << 20) &&
                    cudaMalloc((void**) &lc_arena_, (size_t) lc_bytes_) == cudaSuccess) {
                    if (!lc_logged_) {
                        lc_logged_ = true;
                        std::fprintf(stderr, "slenderengine prefill: STRATA_PF_W16_LAYER_MIB: a %lld MiB arena of FP16 weights (one dequant per weight per layer)\n",
                                     (long long) (lc_bytes_ >> 20));
                    }
                } else {
                    (void) cudaGetLastError();
                    lc_arena_ = nullptr;
                }
            }
            if (lc_arena_ != nullptr) {
                int64_t at = (lc_cur_ + 255) & ~(int64_t) 255;
                if (at + bytes > lc_bytes_) {   // full: start over (stream order: the GEMMs that read the old regions run first)
                    lc_.clear();
                    at = 0;
                }
                cw = lc_arena_ + at / 2;
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                lc_.push_back({W_blocks, ggml_type, N, K, cw});
                lc_cur_ = at + bytes;
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    // F04: Universal sm_80+ 16-bit-exact 2-pass INT8 IMMA dense GEMM.
    // Hybrid default (`auto`): keeps fast 1-pass IMMA for q8tc-covered shapes, auto-engages 2-pass IMMA for IQ4_XS
    // and non-q8tc shapes; `STRATA_PF_IMMA_2PASS=1` (or `STRATA_PF_Q8_TC=0` / `STRATA_MMQ_KQ=0`) runs 2-pass everywhere.
    static const bool act_cache_env = [] {
        const char* v = std::getenv("STRATA_PF_ACT_CACHE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const bool q8_tc_on = [] {
        const char* v = std::getenv("STRATA_PF_Q8_TC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const bool kq_tc_on = [] {
        const char* v = std::getenv("STRATA_PF_KQ_TC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool use_act_cache = act_cache_env && act_cache_enabled_;
    const bool q8tc_will_take =
        !pf_imma_2pass_force_all() && beta == 0.0f && (ldx == 0 || ldx == K) &&
        T >= 32 && N >= 64 && (N % 64) == 0 && K >= 256 && (K % 256) == 0 &&
        T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        ((uintptr_t) W_blocks & 15u) == 0 && ((uintptr_t) X & 7u) == 0 &&
        scratch_ != nullptr && scratch_elems_ > 0 && strata::kernels::q8tc::available() &&
        ((q8_tc_on && ggml_type == 8) || (kq_tc_on && (ggml_type == 12 || ggml_type == 13 || ggml_type == 14)));
    if ((pf_imma_2pass_force_all() || (pf_imma_2pass_enabled() && !q8tc_will_take)) &&
        beta == 0.0f && (ldx == 0 || ldx == K) &&
        T >= 1 && N >= 1 && K >= 64 && T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        ((uintptr_t) X & 7u) == 0 && scratch_ != nullptr && scratch_elems_ > 0) {
        const int64_t ldy_eff = ldy > 0 ? ldy : N;
        const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
        if (ggml_type == 8 && (K % 32) == 0 && ((uintptr_t) W_blocks & 1u) == 0 && ldy_eff <= INT_MAX &&
            scratch_bytes >= imma_dense::act_bytes(1, (int) K, false)) {
            strata::kernels::Q8SoaView soa{};
            const bool is_soa = strata::kernels::native_q8_0_soa_lookup(W_blocks, soa) &&
                                soa.n_in == (int) K && soa.n_out == (int) N;
            const size_t need_all = imma_dense::act_bytes((int) T, (int) K, false);
            if (need_all <= scratch_bytes) {
                const bool hit = use_act_cache && act_cache_valid_ && act_cache_is_2pass_ &&
                                 act_cache_x_ == X && act_cache_t_ == T && act_cache_k_ == K &&
                                 act_cache_stream_ == stream_;
                const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) T, (int) K, false);
                if (!hit) {
                    imma_dense::launch_quant_2pass<1, false>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                    if (use_act_cache) {
                        act_cache_valid_ = true;
                        act_cache_is_2pass_ = true;
                        act_cache_has_sum_ = false;
                        act_cache_x_ = X;
                        act_cache_t_ = T;
                        act_cache_k_ = K;
                        act_cache_stream_ = stream_;
                    } else {
                        invalidate_act_cache();
                    }
                }
                imma_dense::Q8MultiArgs p{};
                p.w_ptr[0] = is_soa ? static_cast<const void*>(soa.qs) : W_blocks;
                p.w_d[0] = is_soa ? soa.d : nullptr;
                p.out[0] = Y;
                p.rows[0] = (int) N;
                p.ldo[0] = (int) ldy_eff;
                p.nt_end[0] = ((int) N + 63) / 64;
                p.a_hi = act.a_hi;
                p.a_lo = act.a_lo;
                p.a_d = act.a_d;
                p.C = (int) T;
                p.cols = (int) K;
                p.num_segs = 1;
                if (is_soa) imma_dense::launch_q8_imma_multi<true>(p, (cudaStream_t) stream_);
                else imma_dense::launch_q8_imma_multi<false>(p, (cudaStream_t) stream_);
            } else {
                invalidate_act_cache();
                const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float);
                int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                if (max_t > T) max_t = T;
                while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, false) > scratch_bytes) --max_t;
                if (max_t >= 128) max_t = (max_t / 128) * 128;
                else if (max_t >= 64) max_t = (max_t / 64) * 64;
                if (max_t < 1) max_t = 1;
                for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                    const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
                    const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, false);
                    imma_dense::launch_quant_2pass<1, false>(X + t0 * K, act, (int) chunk, (int) K, (int) K,
                                                             (cudaStream_t) stream_);
                    imma_dense::Q8MultiArgs p{};
                    p.w_ptr[0] = is_soa ? static_cast<const void*>(soa.qs) : W_blocks;
                    p.w_d[0] = is_soa ? soa.d : nullptr;
                    p.out[0] = Y + t0 * ldy_eff;
                    p.rows[0] = (int) N;
                    p.ldo[0] = (int) ldy_eff;
                    p.nt_end[0] = ((int) N + 63) / 64;
                    p.a_hi = act.a_hi;
                    p.a_lo = act.a_lo;
                    p.a_d = act.a_d;
                    p.C = (int) chunk;
                    p.cols = (int) K;
                    p.num_segs = 1;
                    if (is_soa) imma_dense::launch_q8_imma_multi<true>(p, (cudaStream_t) stream_);
                    else imma_dense::launch_q8_imma_multi<false>(p, (cudaStream_t) stream_);
                }
            }
            if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            return;
        }
        const bool kq_align_ok = (ggml_type == 14) ? (((uintptr_t) W_blocks & 1u) == 0)
                               : (ggml_type == 23) ? (((uintptr_t) W_blocks & 7u) == 0)
                                                   : (((uintptr_t) W_blocks & 15u) == 0);
        if (imma_dense::kq_type_supported(ggml_type) && K >= 256 && (K % 256) == 0 && kq_align_ok &&
            ldy_eff <= INT_MAX) {
            const bool need_sum = (ggml_type == 12 || ggml_type == 13);
            if (scratch_bytes >= imma_dense::act_bytes(1, (int) K, need_sum)) {
                const size_t need_all = imma_dense::act_bytes((int) T, (int) K, need_sum);
                if (need_all <= scratch_bytes) {
                    const bool hit = use_act_cache && act_cache_valid_ && act_cache_is_2pass_ &&
                                     act_cache_x_ == X && act_cache_t_ == T && act_cache_k_ == K &&
                                     act_cache_stream_ == stream_ && (!need_sum || act_cache_has_sum_);
                    const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) T, (int) K, need_sum);
                    if (!hit) {
                        if (need_sum)
                            imma_dense::launch_quant_2pass<1, true>(X, act, (int) T, (int) K, (int) K,
                                                                    (cudaStream_t) stream_);
                        else
                            imma_dense::launch_quant_2pass<1, false>(X, act, (int) T, (int) K, (int) K,
                                                                     (cudaStream_t) stream_);
                        if (use_act_cache) {
                            act_cache_valid_ = true;
                            act_cache_is_2pass_ = true;
                            act_cache_has_sum_ = need_sum;
                            act_cache_x_ = X;
                            act_cache_t_ = T;
                            act_cache_k_ = K;
                            act_cache_stream_ = stream_;
                        } else {
                            invalidate_act_cache();
                        }
                    }
                    imma_dense::KqMultiArgs p{};
                    p.w_ptr[0] = W_blocks;
                    p.out[0] = Y;
                    p.rows[0] = (int) N;
                    p.ldo[0] = (int) ldy_eff;
                    p.nt_end[0] = ((int) N + 63) / 64;
                    p.a_hi = act.a_hi;
                    p.a_lo = act.a_lo;
                    p.a_d = act.a_d;
                    p.a_s = act.a_s;
                    p.C = (int) T;
                    p.cols = (int) K;
                    p.num_segs = 1;
                    imma_dense::launch_kq_imma_multi(ggml_type, p, (cudaStream_t) stream_);
                } else {
                    invalidate_act_cache();
                    const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float) +
                                           (need_sum ? (size_t) (K >> 5) * sizeof(int32_t) : 0u);
                    int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                    if (max_t > T) max_t = T;
                    while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, need_sum) > scratch_bytes) --max_t;
                    if (max_t >= 128) max_t = (max_t / 128) * 128;
                    else if (max_t >= 64) max_t = (max_t / 64) * 64;
                    if (max_t < 1) max_t = 1;
                    for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                        const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
                        const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, need_sum);
                        if (need_sum)
                            imma_dense::launch_quant_2pass<1, true>(X + t0 * K, act, (int) chunk, (int) K, (int) K,
                                                                    (cudaStream_t) stream_);
                        else
                            imma_dense::launch_quant_2pass<1, false>(X + t0 * K, act, (int) chunk, (int) K, (int) K,
                                                                     (cudaStream_t) stream_);
                        imma_dense::KqMultiArgs p{};
                        p.w_ptr[0] = W_blocks;
                        p.out[0] = Y + t0 * ldy_eff;
                        p.rows[0] = (int) N;
                        p.ldo[0] = (int) ldy_eff;
                        p.nt_end[0] = ((int) N + 63) / 64;
                        p.a_hi = act.a_hi;
                        p.a_lo = act.a_lo;
                        p.a_d = act.a_d;
                        p.a_s = act.a_s;
                        p.C = (int) chunk;
                        p.cols = (int) K;
                        p.num_segs = 1;
                        imma_dense::launch_kq_imma_multi(ggml_type, p, (cudaStream_t) stream_);
                    }
                }
                if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                return;
            }
        }
    }
    // Fast 1-pass Q8_1 INT8 TC GEMM (hybrid auto default for q8tc-covered types/shapes; off when forced 2-pass).
    if (!pf_imma_2pass_force_all() && q8_tc_on && ggml_type == 8 && beta == 0.0f && (ldx == 0 || ldx == K) &&
        T >= 1 && N >= 1 && K >= 256 && (K % 256) == 0 &&
        T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        ((uintptr_t) W_blocks & 15u) == 0 && ((uintptr_t) X & 7u) == 0 &&
        scratch_ != nullptr && scratch_elems_ > 0 &&
        (size_t) scratch_elems_ * 2 >= strata::kernels::q8tc::act_bytes(1, (int) K) &&
        strata::kernels::q8tc::available()) {
        const int64_t ldy_eff = ldy > 0 ? ldy : N;
        if (ldy_eff <= INT_MAX) {
            const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
            const size_t need_all = strata::kernels::q8tc::act_bytes((int) T, (int) K);
            if (need_all <= scratch_bytes) {
                const bool hit = use_act_cache && act_cache_valid_ && !act_cache_is_2pass_ && act_cache_x_ == X && act_cache_t_ == T &&
                                 act_cache_k_ == K && act_cache_stream_ == stream_;
                if (!hit) {
                    strata::kernels::q8tc::quantize_act_f16(X, scratch_, (int) T, (int) K, stream_);
                    if (use_act_cache) {
                        act_cache_valid_ = true;
                        act_cache_is_2pass_ = false;
                        act_cache_has_sum_ = false;
                        act_cache_x_ = X;
                        act_cache_t_ = T;
                        act_cache_k_ = K;
                        act_cache_stream_ = stream_;
                    } else {
                        invalidate_act_cache();
                    }
                }
                strata::kernels::q8tc::gemm_q8_0(W_blocks, scratch_, Y, (int) T, (int) N, (int) K, (int) ldy_eff, stream_);
            } else {
                invalidate_act_cache();
                const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float);
                int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                if (max_t > T) max_t = T;
                while (max_t > 1 && strata::kernels::q8tc::act_bytes((int) max_t, (int) K) > scratch_bytes) --max_t;
                if (max_t >= 128) max_t = (max_t / 128) * 128;
                else if (max_t >= 64) max_t = (max_t / 64) * 64;
                if (max_t < 1) max_t = 1;
                for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                    const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
                    strata::kernels::q8tc::quantize_act_f16(X + t0 * K, scratch_, (int) chunk, (int) K, stream_);
                    strata::kernels::q8tc::gemm_q8_0(W_blocks, scratch_, Y + t0 * ldy_eff,
                                                     (int) chunk, (int) N, (int) K, (int) ldy_eff, stream_);
                }
            }
            if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            return;
        }
    }
    if (!pf_imma_2pass_force_all() && kq_tc_on && (ggml_type == 12 || ggml_type == 13 || ggml_type == 14) &&
        beta == 0.0f && (ldx == 0 || ldx == K) &&
        T >= 32 && N >= 64 && (N % 64) == 0 && K >= 256 && (K % 256) == 0 &&
        T <= INT_MAX && N <= INT_MAX && K <= INT_MAX &&
        ((uintptr_t) W_blocks & 15u) == 0 && ((uintptr_t) X & 7u) == 0 &&
        scratch_ != nullptr && scratch_elems_ > 0 &&
        strata::kernels::q8tc::available()) {
        const int64_t ldy_eff = ldy > 0 ? ldy : N;
        const bool need_sum = (ggml_type == 12 || ggml_type == 13);
        const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
        const size_t min_act = need_sum ? strata::kernels::q8tc::act_bytes_kq(1, (int) K)
                                        : strata::kernels::q8tc::act_bytes(1, (int) K);
        if (ldy_eff <= INT_MAX && scratch_bytes >= min_act) {
            const size_t need_all = need_sum ? strata::kernels::q8tc::act_bytes_kq((int) T, (int) K)
                                             : strata::kernels::q8tc::act_bytes((int) T, (int) K);
            if (need_all <= scratch_bytes) {
                const bool hit = use_act_cache && act_cache_valid_ && !act_cache_is_2pass_ && act_cache_x_ == X && act_cache_t_ == T &&
                                 act_cache_k_ == K && act_cache_stream_ == stream_ && (!need_sum || act_cache_has_sum_);
                if (!hit) {
                    if (need_sum) strata::kernels::q8tc::quantize_act_f16_kq(X, scratch_, (int) T, (int) K, stream_);
                    else strata::kernels::q8tc::quantize_act_f16(X, scratch_, (int) T, (int) K, stream_);
                    if (use_act_cache) {
                        act_cache_valid_ = true;
                        act_cache_is_2pass_ = false;
                        act_cache_has_sum_ = need_sum;
                        act_cache_x_ = X;
                        act_cache_t_ = T;
                        act_cache_k_ = K;
                        act_cache_stream_ = stream_;
                    } else {
                        invalidate_act_cache();
                    }
                }
                strata::kernels::q8tc::gemm_kq(ggml_type, W_blocks, scratch_, Y, (int) T, (int) N, (int) K,
                                               (int) ldy_eff, stream_);
            } else {
                invalidate_act_cache();
                const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float) * (need_sum ? 2u : 1u);
                int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                if (max_t > T) max_t = T;
                auto req_bytes = [&](int64_t tt) {
                    return need_sum ? strata::kernels::q8tc::act_bytes_kq((int) tt, (int) K)
                                    : strata::kernels::q8tc::act_bytes((int) tt, (int) K);
                };
                while (max_t > 1 && req_bytes(max_t) > scratch_bytes) --max_t;
                if (max_t >= 128) max_t = (max_t / 128) * 128;
                else if (max_t >= 64) max_t = (max_t / 64) * 64;
                if (max_t < 1) max_t = 1;
                for (int64_t t0 = 0; t0 < T; t0 += max_t) {
                    const int64_t chunk = (T - t0 < max_t) ? (T - t0) : max_t;
                    if (need_sum)
                        strata::kernels::q8tc::quantize_act_f16_kq(X + t0 * K, scratch_, (int) chunk, (int) K, stream_);
                    else
                        strata::kernels::q8tc::quantize_act_f16(X + t0 * K, scratch_, (int) chunk, (int) K, stream_);
                    strata::kernels::q8tc::gemm_kq(ggml_type, W_blocks, scratch_, Y + t0 * ldy_eff,
                                                   (int) chunk, (int) N, (int) K, (int) ldy_eff, stream_);
                }
            }
            if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            return;
        }
    }
#endif
#ifndef STRATA_USE_HIP
    // The FP16 weight kept on the device after its first dequant.  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
            w16_reserve_ = kW16AutoReserve;
        }
    }
    if (w16_budget_ > 0 && !side_scratch_) {
        const int64_t bytes = N * K * 2;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb > (size_t) bytes + (size_t) w16_reserve_ &&
                cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "slenderengine prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (w16_reserve_ >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
#endif
    invalidate_act_cache();
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        (void) cudaStreamWaitEvent((cudaStream_t) side_stream_, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, side_stream_);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) side_stream_);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16(X, s, Y, T, N, K, ldy, beta);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

void Gemm::native_multi(const uint16_t* X, const NativeMultiSeg* segs, int num_segs, int64_t T, int64_t K,
                        int64_t ldx) {
    if (segs == nullptr || num_segs <= 0 || T <= 0 || K <= 0) return;
    if (num_segs == 1) {
        native(X, segs[0].ggml_type, segs[0].W_blocks, segs[0].Y, T, segs[0].N, K, segs[0].ldy, 0.0f, ldx);
        return;
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    // Pillar A12: Fused direct lossless multi-segment GEMM (qkv+z, q+k+v, sh_gate+sh_up) sharing X in 32 MiB IC.
    if (num_segs <= 3) {
        const int t0 = segs[0].ggml_type;
        bool all_same = true;
        for (int s = 1; s < num_segs; ++s) {
            if (segs[s].ggml_type != t0) { all_same = false; break; }
        }
        if (all_same) {
            if (hip_direct_dense::try_launch_multi<false>(X, t0, segs, num_segs, T, K, ldx, 0.0f, stream_)) return;
        } else if (num_segs == 3 && segs[1].ggml_type == segs[2].ggml_type) {
            // Common mixed QSA pattern: Q (e.g. Q4_K) + K/V (both Q6_K) -> fuse K+V in one launch!
            native(X, segs[0].ggml_type, segs[0].W_blocks, segs[0].Y, T, segs[0].N, K, segs[0].ldy, 0.0f, ldx);
            if (hip_direct_dense::try_launch_multi<false>(X, segs[1].ggml_type, segs + 1, 2, T, K, ldx, 0.0f, stream_)) return;
            native(X, segs[1].ggml_type, segs[1].W_blocks, segs[1].Y, T, segs[1].N, K, segs[1].ldy, 0.0f, ldx);
            native(X, segs[2].ggml_type, segs[2].W_blocks, segs[2].Y, T, segs[2].N, K, segs[2].ldy, 0.0f, ldx);
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    static const bool multi_on = [] {
        const char* v = std::getenv("STRATA_Q8TC_MULTI");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const bool act_cache_env = [] {
        const char* v = std::getenv("STRATA_PF_ACT_CACHE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const bool q8_tc_on = [] {
        const char* v = std::getenv("STRATA_PF_Q8_TC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const bool kq_tc_on = [] {
        const char* v = std::getenv("STRATA_PF_KQ_TC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool use_act_cache = act_cache_env && act_cache_enabled_;

    // F04: Universal sm_80+ 16-bit-exact 2-pass IMMA fused multi-segment launch sharing (a_hi, a_lo, a_d, a_s).
    const bool imma2_multi_try =
        pf_imma_2pass_force_all() ||
        (pf_imma_2pass_enabled() &&
         (segs[0].ggml_type == 23 || T < 32 || K < 256 || (K % 256) != 0 || !strata::kernels::q8tc::available()));
    if (imma2_multi_try && multi_on && num_segs <= 3 && (ldx == 0 || ldx == K) &&
        K >= 64 && T <= INT_MAX && K <= INT_MAX && ((uintptr_t) X & 7u) == 0 &&
        scratch_ != nullptr && scratch_elems_ > 0) {
        const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
        const int t0 = segs[0].ggml_type;
        bool same_type = true;
        bool any_need_sum = false;
        bool all_imma_types = true;
        for (int s = 0; s < num_segs; ++s) {
            const int st = segs[s].ggml_type;
            if (st != t0) same_type = false;
            if (st == 12 || st == 13) any_need_sum = true;
            if (st != 8 && !imma_dense::kq_type_supported(st)) all_imma_types = false;
        }
        if (same_type && t0 == 8 && (K % 32) == 0 && scratch_bytes >= imma_dense::act_bytes(1, (int) K, false)) {
            bool all_ok = true;
            int soa_cnt = 0;
            strata::kernels::Q8SoaView soas[3]{};
            int64_t ldy_effs[3]{};
            for (int s = 0; s < num_segs; ++s) {
                const int64_t ldy_eff = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
                if (segs[s].N < 1 || segs[s].N > INT_MAX || ldy_eff > INT_MAX ||
                    segs[s].W_blocks == nullptr || segs[s].Y == nullptr ||
                    ((uintptr_t) segs[s].W_blocks & 1u) != 0) {
                    all_ok = false;
                    break;
                }
                ldy_effs[s] = ldy_eff;
                if (strata::kernels::native_q8_0_soa_lookup(segs[s].W_blocks, soas[s]) &&
                    soas[s].n_in == (int) K && soas[s].n_out == (int) segs[s].N) {
                    ++soa_cnt;
                }
            }
            if (all_ok && (soa_cnt == num_segs || soa_cnt == 0)) {
                const bool is_soa = (soa_cnt == num_segs);
                auto launch_q8m = [&](const imma_dense::Act2Pass& act, int64_t tok0, int64_t chunk) {
                    imma_dense::Q8MultiArgs p{};
                    int nt_acc = 0;
                    for (int s = 0; s < num_segs; ++s) {
                        p.w_ptr[s] = is_soa ? static_cast<const void*>(soas[s].qs) : segs[s].W_blocks;
                        p.w_d[s] = is_soa ? soas[s].d : nullptr;
                        p.out[s] = segs[s].Y + tok0 * ldy_effs[s];
                        p.rows[s] = (int) segs[s].N;
                        p.ldo[s] = (int) ldy_effs[s];
                        nt_acc += ((int) segs[s].N + 63) / 64;
                        p.nt_end[s] = nt_acc;
                    }
                    p.a_hi = act.a_hi; p.a_lo = act.a_lo; p.a_d = act.a_d;
                    p.C = (int) chunk; p.cols = (int) K; p.num_segs = num_segs;
                    if (is_soa) imma_dense::launch_q8_imma_multi<true>(p, (cudaStream_t) stream_);
                    else imma_dense::launch_q8_imma_multi<false>(p, (cudaStream_t) stream_);
                };
                const size_t need_all = imma_dense::act_bytes((int) T, (int) K, false);
                if (need_all <= scratch_bytes) {
                    const bool hit = use_act_cache && act_cache_valid_ && act_cache_is_2pass_ &&
                                     act_cache_x_ == X && act_cache_t_ == T && act_cache_k_ == K &&
                                     act_cache_stream_ == stream_;
                    const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) T, (int) K, false);
                    if (!hit) {
                        imma_dense::launch_quant_2pass<1, false>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                        if (use_act_cache) {
                            act_cache_valid_ = true; act_cache_is_2pass_ = true; act_cache_has_sum_ = false;
                            act_cache_x_ = X; act_cache_t_ = T; act_cache_k_ = K; act_cache_stream_ = stream_;
                        } else {
                            invalidate_act_cache();
                        }
                    }
                    launch_q8m(act, 0, T);
                } else {
                    invalidate_act_cache();
                    const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float);
                    int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                    if (max_t > T) max_t = T;
                    while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, false) > scratch_bytes) --max_t;
                    if (max_t >= 128) max_t = (max_t / 128) * 128;
                    else if (max_t >= 64) max_t = (max_t / 64) * 64;
                    if (max_t < 1) max_t = 1;
                    for (int64_t tok0 = 0; tok0 < T; tok0 += max_t) {
                        const int64_t chunk = (T - tok0 < max_t) ? (T - tok0) : max_t;
                        const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, false);
                        imma_dense::launch_quant_2pass<1, false>(X + tok0 * K, act, (int) chunk, (int) K, (int) K,
                                                                 (cudaStream_t) stream_);
                        launch_q8m(act, tok0, chunk);
                    }
                }
                if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                return;
            }
        } else if (same_type && imma_dense::kq_type_supported(t0) && K >= 256 && (K % 256) == 0) {
            const bool need_sum = (t0 == 12 || t0 == 13);
            if (scratch_bytes >= imma_dense::act_bytes(1, (int) K, need_sum)) {
                bool all_ok = true;
                int64_t ldy_effs[3]{};
                const uintptr_t align_mask = (t0 == 14) ? 1u : (t0 == 23) ? 7u : 15u;
                for (int s = 0; s < num_segs; ++s) {
                    const int64_t ldy_eff = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
                    if (segs[s].N < 1 || segs[s].N > INT_MAX || ldy_eff > INT_MAX ||
                        segs[s].W_blocks == nullptr || segs[s].Y == nullptr ||
                        ((uintptr_t) segs[s].W_blocks & align_mask) != 0) {
                        all_ok = false;
                        break;
                    }
                    ldy_effs[s] = ldy_eff;
                }
                if (all_ok) {
                    auto launch_kqm = [&](const imma_dense::Act2Pass& act, int64_t tok0, int64_t chunk) {
                        imma_dense::KqMultiArgs p{};
                        int nt_acc = 0;
                        for (int s = 0; s < num_segs; ++s) {
                            p.w_ptr[s] = segs[s].W_blocks;
                            p.out[s] = segs[s].Y + tok0 * ldy_effs[s];
                            p.rows[s] = (int) segs[s].N;
                            p.ldo[s] = (int) ldy_effs[s];
                            nt_acc += ((int) segs[s].N + 63) / 64;
                            p.nt_end[s] = nt_acc;
                        }
                        p.a_hi = act.a_hi; p.a_lo = act.a_lo; p.a_d = act.a_d; p.a_s = act.a_s;
                        p.C = (int) chunk; p.cols = (int) K; p.num_segs = num_segs;
                        imma_dense::launch_kq_imma_multi(t0, p, (cudaStream_t) stream_);
                    };
                    const size_t need_all = imma_dense::act_bytes((int) T, (int) K, need_sum);
                    if (need_all <= scratch_bytes) {
                        const bool hit = use_act_cache && act_cache_valid_ && act_cache_is_2pass_ &&
                                         act_cache_x_ == X && act_cache_t_ == T && act_cache_k_ == K &&
                                         act_cache_stream_ == stream_ && (!need_sum || act_cache_has_sum_);
                        const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) T, (int) K, need_sum);
                        if (!hit) {
                            if (need_sum)
                                imma_dense::launch_quant_2pass<1, true>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                            else
                                imma_dense::launch_quant_2pass<1, false>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                            if (use_act_cache) {
                                act_cache_valid_ = true; act_cache_is_2pass_ = true; act_cache_has_sum_ = need_sum;
                                act_cache_x_ = X; act_cache_t_ = T; act_cache_k_ = K; act_cache_stream_ = stream_;
                            } else {
                                invalidate_act_cache();
                            }
                        }
                        launch_kqm(act, 0, T);
                    } else {
                        invalidate_act_cache();
                        const size_t per_tok = 2u * (size_t) K + (size_t) ((K + 255) >> 8) * sizeof(float) +
                                               (need_sum ? (size_t) (K >> 5) * sizeof(int32_t) : 0u);
                        int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                        if (max_t > T) max_t = T;
                        while (max_t > 1 && imma_dense::act_bytes((int) max_t, (int) K, need_sum) > scratch_bytes) --max_t;
                        if (max_t >= 128) max_t = (max_t / 128) * 128;
                        else if (max_t >= 64) max_t = (max_t / 64) * 64;
                        if (max_t < 1) max_t = 1;
                        for (int64_t tok0 = 0; tok0 < T; tok0 += max_t) {
                            const int64_t chunk = (T - tok0 < max_t) ? (T - tok0) : max_t;
                            const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) chunk, (int) K, need_sum);
                            if (need_sum)
                                imma_dense::launch_quant_2pass<1, true>(X + tok0 * K, act, (int) chunk, (int) K, (int) K, (cudaStream_t) stream_);
                            else
                                imma_dense::launch_quant_2pass<1, false>(X + tok0 * K, act, (int) chunk, (int) K, (int) K, (cudaStream_t) stream_);
                            launch_kqm(act, tok0, chunk);
                        }
                    }
                    if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    return;
                }
            }
        } else if (use_act_cache && all_imma_types && (K % 256) == 0) {
            // Mixed 2-pass IMMA types (e.g. Q8_0 + Q6_K + Q4_K, or mixed SoA/AOS Q8_0): prime 2-pass cache once.
            const size_t need_all = imma_dense::act_bytes((int) T, (int) K, any_need_sum);
            if (need_all <= scratch_bytes) {
                const bool hit = act_cache_valid_ && act_cache_is_2pass_ && act_cache_x_ == X && act_cache_t_ == T &&
                                 act_cache_k_ == K && act_cache_stream_ == stream_ && (!any_need_sum || act_cache_has_sum_);
                if (!hit) {
                    const imma_dense::Act2Pass act = imma_dense::act_view(scratch_, (int) T, (int) K, any_need_sum);
                    if (any_need_sum)
                        imma_dense::launch_quant_2pass<1, true>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                    else
                        imma_dense::launch_quant_2pass<1, false>(X, act, (int) T, (int) K, (int) K, (cudaStream_t) stream_);
                    act_cache_valid_ = true;
                    act_cache_is_2pass_ = true;
                    act_cache_has_sum_ = any_need_sum;
                    act_cache_x_ = X;
                    act_cache_t_ = T;
                    act_cache_k_ = K;
                    act_cache_stream_ = stream_;
                }
            }
        }
    }

    if (!pf_imma_2pass_force_all() && multi_on && num_segs <= 3 && (ldx == 0 || ldx == K) &&
        K >= 256 && (K % 256) == 0 && T <= INT_MAX && K <= INT_MAX &&
        ((uintptr_t) X & 7u) == 0 && scratch_ != nullptr && scratch_elems_ > 0 &&
        strata::kernels::q8tc::available()) {
        const int t0 = segs[0].ggml_type;
        bool same_type = true;
        bool has_q8_or_q6 = false;
        bool has_q4_or_q5 = false;
        for (int s = 0; s < num_segs; ++s) {
            const int st = segs[s].ggml_type;
            if (st != t0) same_type = false;
            if (st == 8 || st == 14) has_q8_or_q6 = true;
            if (st == 12 || st == 13) has_q4_or_q5 = true;
        }

        const size_t scratch_bytes = (size_t) scratch_elems_ * 2;
        if (same_type && t0 == 8 && q8_tc_on &&
            scratch_bytes >= strata::kernels::q8tc::act_bytes(1, (int) K)) {
            bool all_ok = true;
            strata::kernels::q8tc::MultiSeg qsegs[3]{};
            int64_t ldy_effs[3]{};
            for (int s = 0; s < num_segs; ++s) {
                const int64_t ldy_eff = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
                if (segs[s].N < 1 || segs[s].N > INT_MAX || ldy_eff > INT_MAX ||
                    segs[s].W_blocks == nullptr || segs[s].Y == nullptr ||
                    ((uintptr_t) segs[s].W_blocks & 15u) != 0) {
                    all_ok = false;
                    break;
                }
                ldy_effs[s] = ldy_eff;
                qsegs[s] = {segs[s].W_blocks, segs[s].Y, (int) segs[s].N, (int) ldy_eff};
            }
            if (all_ok) {
                const size_t need_all = strata::kernels::q8tc::act_bytes((int) T, (int) K);
                if (need_all <= scratch_bytes) {
                    const bool hit = use_act_cache && act_cache_valid_ && act_cache_x_ == X && act_cache_t_ == T &&
                                     act_cache_k_ == K && act_cache_stream_ == stream_;
                    if (!hit) {
                        strata::kernels::q8tc::quantize_act_f16(X, scratch_, (int) T, (int) K, stream_);
                        if (use_act_cache) {
                            act_cache_valid_ = true;
                            act_cache_has_sum_ = false;
                            act_cache_x_ = X;
                            act_cache_t_ = T;
                            act_cache_k_ = K;
                            act_cache_stream_ = stream_;
                        } else {
                            invalidate_act_cache();
                        }
                    }
                    strata::kernels::q8tc::gemm_q8_0_multi(qsegs, num_segs, scratch_, (int) T, (int) K, stream_);
                } else {
                    invalidate_act_cache();
                    const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float);
                    int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                    if (max_t > T) max_t = T;
                    while (max_t > 1 && strata::kernels::q8tc::act_bytes((int) max_t, (int) K) > scratch_bytes) --max_t;
                    if (max_t >= 128) max_t = (max_t / 128) * 128;
                    else if (max_t >= 64) max_t = (max_t / 64) * 64;
                    if (max_t < 1) max_t = 1;
                    for (int64_t tok0 = 0; tok0 < T; tok0 += max_t) {
                        const int64_t chunk = (T - tok0 < max_t) ? (T - tok0) : max_t;
                        strata::kernels::q8tc::quantize_act_f16(X + tok0 * K, scratch_, (int) chunk, (int) K, stream_);
                        strata::kernels::q8tc::MultiSeg csegs[3]{};
                        for (int s = 0; s < num_segs; ++s) {
                            csegs[s] = {segs[s].W_blocks, segs[s].Y + tok0 * ldy_effs[s],
                                        (int) segs[s].N, (int) ldy_effs[s]};
                        }
                        strata::kernels::q8tc::gemm_q8_0_multi(csegs, num_segs, scratch_, (int) chunk, (int) K, stream_);
                    }
                }
                if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                return;
            }
        } else if (same_type && (t0 == 12 || t0 == 13 || t0 == 14) && kq_tc_on && T >= 32) {
            const bool need_sum = (t0 == 12 || t0 == 13);
            const size_t min_act = need_sum ? strata::kernels::q8tc::act_bytes_kq(1, (int) K)
                                            : strata::kernels::q8tc::act_bytes(1, (int) K);
            if (scratch_bytes >= min_act) {
                bool all_ok = true;
                strata::kernels::q8tc::MultiSeg qsegs[3]{};
                int64_t ldy_effs[3]{};
                for (int s = 0; s < num_segs; ++s) {
                    const int64_t ldy_eff = segs[s].ldy > 0 ? segs[s].ldy : segs[s].N;
                    if (segs[s].N < 64 || (segs[s].N % 64) != 0 || segs[s].N > INT_MAX || ldy_eff > INT_MAX ||
                        segs[s].W_blocks == nullptr || segs[s].Y == nullptr ||
                        ((uintptr_t) segs[s].W_blocks & 15u) != 0) {
                        all_ok = false;
                        break;
                    }
                    ldy_effs[s] = ldy_eff;
                    qsegs[s] = {segs[s].W_blocks, segs[s].Y, (int) segs[s].N, (int) ldy_eff};
                }
                if (all_ok) {
                    const size_t need_all = need_sum ? strata::kernels::q8tc::act_bytes_kq((int) T, (int) K)
                                                     : strata::kernels::q8tc::act_bytes((int) T, (int) K);
                    if (need_all <= scratch_bytes) {
                        const bool hit = use_act_cache && act_cache_valid_ && act_cache_x_ == X && act_cache_t_ == T &&
                                         act_cache_k_ == K && act_cache_stream_ == stream_ &&
                                         (!need_sum || act_cache_has_sum_);
                        if (!hit) {
                            if (need_sum) strata::kernels::q8tc::quantize_act_f16_kq(X, scratch_, (int) T, (int) K, stream_);
                            else strata::kernels::q8tc::quantize_act_f16(X, scratch_, (int) T, (int) K, stream_);
                            if (use_act_cache) {
                                act_cache_valid_ = true;
                                act_cache_has_sum_ = need_sum;
                                act_cache_x_ = X;
                                act_cache_t_ = T;
                                act_cache_k_ = K;
                                act_cache_stream_ = stream_;
                            } else {
                                invalidate_act_cache();
                            }
                        }
                        strata::kernels::q8tc::gemm_kq_multi(t0, qsegs, num_segs, scratch_, (int) T, (int) K, stream_);
                    } else {
                        invalidate_act_cache();
                        const size_t per_tok = (size_t) K + (size_t) (K / 32) * sizeof(float) * (need_sum ? 2u : 1u);
                        int64_t max_t = (int64_t) (scratch_bytes / per_tok);
                        if (max_t > T) max_t = T;
                        auto req_bytes = [&](int64_t tt) {
                            return need_sum ? strata::kernels::q8tc::act_bytes_kq((int) tt, (int) K)
                                            : strata::kernels::q8tc::act_bytes((int) tt, (int) K);
                        };
                        while (max_t > 1 && req_bytes(max_t) > scratch_bytes) --max_t;
                        if (max_t >= 128) max_t = (max_t / 128) * 128;
                        else if (max_t >= 64) max_t = (max_t / 64) * 64;
                        if (max_t < 1) max_t = 1;
                        for (int64_t tok0 = 0; tok0 < T; tok0 += max_t) {
                            const int64_t chunk = (T - tok0 < max_t) ? (T - tok0) : max_t;
                            if (need_sum)
                                strata::kernels::q8tc::quantize_act_f16_kq(X + tok0 * K, scratch_, (int) chunk, (int) K, stream_);
                            else
                                strata::kernels::q8tc::quantize_act_f16(X + tok0 * K, scratch_, (int) chunk, (int) K, stream_);
                            strata::kernels::q8tc::MultiSeg csegs[3]{};
                            for (int s = 0; s < num_segs; ++s) {
                                csegs[s] = {segs[s].W_blocks, segs[s].Y + tok0 * ldy_effs[s],
                                            (int) segs[s].N, (int) ldy_effs[s]};
                            }
                            strata::kernels::q8tc::gemm_kq_multi(t0, csegs, num_segs, scratch_, (int) chunk, (int) K, stream_);
                        }
                    }
                    if (side_scratch_ != nullptr) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                    return;
                }
            }
        } else if (!same_type && use_act_cache && has_q4_or_q5 && has_q8_or_q6 && kq_tc_on && T >= 32) {
            // Mixed q8tc types (e.g. Q6_K K/V + Q4_K Q): prime the activation cache with sums once so every
            // subsequent sequential `native()` call hits the cache without re-quantizing X.
            const size_t need_kq = strata::kernels::q8tc::act_bytes_kq((int) T, (int) K);
            if (need_kq <= scratch_bytes) {
                const bool hit = act_cache_valid_ && act_cache_has_sum_ && act_cache_x_ == X && act_cache_t_ == T &&
                                 act_cache_k_ == K && act_cache_stream_ == stream_;
                if (!hit) {
                    strata::kernels::q8tc::quantize_act_f16_kq(X, scratch_, (int) T, (int) K, stream_);
                    act_cache_valid_ = true;
                    act_cache_has_sum_ = true;
                    act_cache_x_ = X;
                    act_cache_t_ = T;
                    act_cache_k_ = K;
                    act_cache_stream_ = stream_;
                }
            }
        }
    }
#endif
    for (int s = 0; s < num_segs; ++s) {
        native(X, segs[s].ggml_type, segs[s].W_blocks, segs[s].Y, T, segs[s].N, K, segs[s].ldy, 0.0f, ldx);
    }
}

void gemm_fp8_block(Gemm& g, const uint16_t* X, const uint8_t* W_fp8, const float* scale_inv, float* Y, int64_t T,
                    int64_t N, int64_t K, int block_n, int block_k, int64_t ldy, float beta) {
    strata::kernels::fp8blk::BlockFp8Weight desc;
    desc.w_fp8 = W_fp8;
    desc.scale_inv = scale_inv;
    desc.block_n = block_n;
    desc.block_k = block_k;
    g.native(X, strata::kernels::fp8blk::kGgmlTypeFp8Block, &desc, Y, T, N, K, ldy, beta, 0);
}

}  // namespace strata::prefill

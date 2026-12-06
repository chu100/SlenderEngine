// src/vision/encoder_cuda.cu - see include/strata/vision/encoder_cuda.hpp.
#include "strata/vision/encoder_cuda.hpp"

#include "strata/core/emulate.hpp"
#include "strata/core/on_device.hpp"
#include "vision_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::vision {

const char* exec_mode_name(ExecMode mode) {
    switch (mode) {
        case ExecMode::Auto: return "auto";
        case ExecMode::Streaming2Slot: return "streaming-2slot";
        case ExecMode::FullResidentBorrowed: return "full-resident-borrowed";
        case ExecMode::ResidentAbundant: return "resident-abundant";
        default: return "unknown";
    }
}

namespace {

__global__ void probe_kernel(int*) {}

constexpr int kHeads = 16;
constexpr size_t kAlign = 256;
constexpr size_t kBlasWorkspace = 32u << 20;

inline size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            f = sign | ((uint32_t) (e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = ((uint32_t) b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);   // quiet NaN
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

void copy_tensor_to_f32(float* dst, const TensorRef& t) {
    const int64_t n = t.elems();
    if (t.type == 0) {
        std::memcpy(dst, t.data, (size_t) n * sizeof(float));
    } else if (t.type == 1) {
        const uint16_t* s = (const uint16_t*) t.data;
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(s[i]);
    } else if (t.type == 30) {
        const uint16_t* s = (const uint16_t*) t.data;
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(s[i]);
    }
}

void copy_tensor_to_bf16(uint16_t* dst, const TensorRef& t) {
    const int64_t n = t.elems();
    if (t.type == 30) {
        std::memcpy(dst, t.data, (size_t) n * sizeof(uint16_t));
    } else if (t.type == 1) {
        const uint16_t* s = (const uint16_t*) t.data;
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rn(fp16_to_f32(s[i]));
    } else if (t.type == 0) {
        const float* s = (const float*) t.data;
        for (int64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rn(s[i]);
    }
}

}  // namespace

bool probe_device(std::string& err) {
    probe_kernel<<<1, 1>>>(nullptr);
    const cudaError_t launched = cudaGetLastError();
    const cudaError_t e = (launched == cudaSuccess) ? cudaDeviceSynchronize() : launched;
    if (e != cudaSuccess) {
        err = cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void* current_context() {
    if (cudaFree(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &fn, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuCtxGetCurrent", &fn, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || fn == nullptr || q != cudaDriverEntryPointSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* ctx = nullptr;
    return reinterpret_cast<int (*)(void**)>(fn)(&ctx) == 0 ? ctx : nullptr;
}

#define CK(x)                                                                                             \
    do {                                                                                                  \
        cudaError_t e_ = (x);                                                                             \
        if (e_ != cudaSuccess) {                                                                          \
            fail(std::string(#x) + ": " + cudaGetErrorString(e_));                                        \
            return false;                                                                                 \
        }                                                                                                 \
    } while (0)

#define CB(x)                                                                                             \
    do {                                                                                                  \
        cublasStatus_t s_ = (x);                                                                          \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                                \
            fail(std::string(#x) + " failed: " + std::to_string((int) s_));                               \
            return false;                                                                                 \
        }                                                                                                 \
    } while (0)

struct CudaEncoder::Impl {
    struct LayerOff {
        size_t ln1w = 0, ln1b = 0, ln2w = 0, ln2b = 0;
        size_t bqkv = 0, bo = 0, bup = 0, bdown = 0;
        size_t apost = 0, fpost = 0, qn = 0, kn = 0;
        size_t wqkv = 0, wo = 0, wup = 0, wdown = 0;
    };
    struct Layer {
        float *ln1w = nullptr, *ln1b = nullptr, *ln2w = nullptr, *ln2b = nullptr;
        float *bqkv = nullptr, *bo = nullptr, *bup = nullptr, *bdown = nullptr;
        float *apost = nullptr, *fpost = nullptr, *qn = nullptr, *kn = nullptr;
        __nv_bfloat16 *wqkv = nullptr, *wo = nullptr, *wup = nullptr, *wdown = nullptr;
    };

    // Model hyper-parameters
    ProjectorKind kind = ProjectorKind::Unknown;
    Hparams hp{};
    int layers = 0, proj = 0, nmax = 0, max_tok = 0;
    float eps = 1e-6f;
    int E = 1152, F = 4304, D = 72, DP = 80, patch = 16, PV = 768, K = 2;
    int tables = 0;
    float theta = 0.f;
    bool std_half_norm = true;
    bool fused_epilogue = true;

    // CUDA handles
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaStream_t prev_blas_stream = nullptr;
    bool saved_blas_stream = false;
    cublasHandle_t blas = nullptr;
    bool owns_stream = false;
    bool owns_blas = false;
    cudaEvent_t copied[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    cudaEvent_t ev_input_done = nullptr;
    cudaEvent_t ev_out_done = nullptr;
    int device = -1;
    int image_device = -1;
    std::string err;

    // Staged host weight image (0 MiB VRAM at rest!)
    uint8_t* image = nullptr;
    bool image_pinned = false;
    size_t wbytes = 0;
    size_t o_layers = 0;
    size_t layer_sz = 0;
    size_t o_wpatch = 0, o_wpatch2 = 0, o_wpatch16 = 0, o_bpatch = 0, o_pos = 0;
    size_t o_postw = 0, o_postb = 0, o_bm0 = 0, o_bm2 = 0, o_wm0 = 0, o_wm2 = 0;
    size_t o_stdb = 0, o_stds = 0;
    std::vector<LayerOff> LO;

    // Attached device arena
    void* own_arena = nullptr;
    uint8_t* arena = nullptr;
    size_t arena_size = 0;
    ExecMode mode = ExecMode::Streaming2Slot;
    std::vector<Layer> L;
    float *wpatch = nullptr, *wpatch2 = nullptr, *bpatch = nullptr, *pos = nullptr;
    float *postw = nullptr, *postb = nullptr, *bm0 = nullptr, *bm2 = nullptr;
    float *stdb = nullptr, *stds = nullptr;
    __nv_bfloat16 *wm0 = nullptr, *wm2 = nullptr, *wpatch16 = nullptr;

    // Work buffers inside `arena`
    float *d_patches = nullptr, *x = nullptr, *g = nullptr, *rope = nullptr, *d_out = nullptr;
    __nv_bfloat16* act = nullptr;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;
    __half *fp16_x = nullptr, *fp16_w = nullptr;
    size_t fp16_x_cap = 0, fp16_w_cap = 0;
    size_t fp16_w_max_elems = 0;
    bool use_fp16_gemm = false;
    uint8_t* blas_ws = nullptr;
    size_t idle_resize_bytes = 0;   // contiguous [x .. rope) scratch available before patchify

    struct StreamSyncOnFail {
        cudaStream_t s = nullptr;
        cudaStream_t cs = nullptr;
        bool ok = false;
        ~StreamSyncOnFail() {
            if (!ok) {
                if (cs) (void) cudaStreamSynchronize(cs);
                if (s) (void) cudaStreamSynchronize(s);
                (void) cudaGetLastError();
            }
        }
    };

    void fail(const std::string& s) { err = s; }

    ~Impl() {
        const strata::core::OnDevice od(device);
        detach();
        if (own_arena) {
            cudaFree(own_arena);
            own_arena = nullptr;
        }
        release_image();
        if (blas && owns_blas) cublasDestroy(blas);
        if (stream && owns_stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        for (cudaEvent_t ev : {copied[0], copied[1], done[0], done[1], ev_input_done, ev_out_done}) {
            if (ev) cudaEventDestroy(ev);
        }
    }

    void release_image() {
        if (!image) return;
        if (image_pinned) {
            const strata::core::OnDevice od(image_device >= 0 ? image_device : device);
            cudaFreeHost(image);
        } else {
            std::free(image);
        }
        image = nullptr;
        image_pinned = false;
        image_device = -1;
    }

    bool alloc_host_image(size_t bytes, bool prefer_pinned, std::string& e) {
        release_image();
        if (prefer_pinned) {
            int img_dev = -1;
            if (cudaGetDevice(&img_dev) == cudaSuccess) image_device = img_dev;
            else {
                (void) cudaGetLastError();
                image_device = -1;
            }
            if (cudaHostAlloc((void**) &image, bytes, cudaHostAllocDefault) == cudaSuccess) {
                image_pinned = true;
                return true;
            }
            // Automatic fallback to pageable RAM when pinned quota / RAM is constrained.
            (void) cudaGetLastError();
            image = nullptr;
            image_device = -1;
        }
        image = (uint8_t*) std::malloc(bytes);
        image_pinned = false;
        image_device = -1;
        if (!image) {
            e = "out of host memory staging vision weights";
            return false;
        }
        return true;
    }

    size_t streaming_wbytes() const {
        if (!image || layers <= 0) return 0;
        const size_t slots = (size_t) (std::min)(layers, 2);
        return o_layers + slots * layer_sz;
    }

    size_t dev_weights(ExecMode m) const {
        if (m == ExecMode::Streaming2Slot) return streaming_wbytes();
        return wbytes;
    }

    struct Work {
        size_t patches = 0, x = 0, g = 0, act = 0, rope = 0, q = 0, k = 0, v = 0, out = 0, blas = 0;
        size_t fp16_x = 0, fp16_w = 0;
        size_t total() const { return patches + x + g + act + rope + q + k + v + out + blas + fp16_x + fp16_w; }
    };

    Work work(size_t N) const {
        if (kind == ProjectorKind::Gemma4V) {
            const size_t gcols = (std::max)((size_t) (3 * E), (size_t) (2 * F));
            const size_t acols = (std::max)((size_t) E, (std::max)((size_t) F, (size_t) PV));
            const size_t act_b = align_up(N * acols * 2);
            return {align_up(N * (size_t) PV),
                    align_up(N * (size_t) E * 4),
                    align_up(N * gcols * 4),
                    act_b,
                    align_up(N * 36 * 2 * 4),
                    align_up((size_t) kHeads * N * (size_t) DP * 2),
                    align_up((size_t) kHeads * N * (size_t) DP * 2),
                    align_up((size_t) kHeads * N * (size_t) DP * 2),
                    align_up((N / ((size_t) K * (size_t) K)) * (size_t) proj * 4),
                    kBlasWorkspace,
                    use_fp16_gemm ? act_b : 0,
                    use_fp16_gemm ? align_up(fp16_w_max_elems * 2) : 0};
        }
        // Qwen3VL / Qwen4: d_patches accommodates both uint8 RGB (N * 768) and legacy float32 patches (N * 768 * 4).
        const size_t gcols = (std::max)((size_t) (3 * E), (size_t) F);
        const size_t acols = (std::max)((size_t) E, (std::max)((size_t) F, (size_t) PV));
        const size_t act_b = align_up(N * acols * 2);
        return {align_up(N * (size_t) PV * 4),
                align_up(N * (size_t) E * 4),
                align_up(N * gcols * 4),
                act_b,
                align_up(N * 36 * 2 * 4),
                align_up((size_t) kHeads * N * (size_t) DP * 2),
                align_up((size_t) kHeads * N * (size_t) DP * 2),
                align_up((size_t) kHeads * N * (size_t) DP * 2),
                align_up((N / 4) * (size_t) proj * 4),
                kBlasWorkspace,
                use_fp16_gemm ? act_b : 0,
                use_fp16_gemm ? align_up(fp16_w_max_elems * 2) : 0};
    }

    size_t work_bytes(int tokens) const {
        if (!image || tokens <= 0 || tokens > INT_MAX / (K * K)) return 0;
        return work((size_t) tokens * (size_t) K * (size_t) K).total();
    }

    size_t arena_bytes(int tokens, ExecMode m) const {
        if (!image || tokens <= 0 || tokens > INT_MAX / (K * K)) return 0;
        const ExecMode eff = (m == ExecMode::Auto) ? ExecMode::Streaming2Slot : m;
        return dev_weights(eff) + work((size_t) tokens * (size_t) K * (size_t) K).total();
    }

    EncoderPlan select_plan(int tokens, size_t available_vram, int batch_images, ExecMode requested,
                            size_t abundant_free_vram, size_t abundant_headroom) const {
        EncoderPlan plan{};
        if (!image || tokens <= 0 || tokens > INT_MAX / (K * K)) return plan;
        const size_t wb = work_bytes(tokens);
        const size_t stream_w = streaming_wbytes();
        const size_t full_w = wbytes;
        const size_t full_total = full_w + wb;

        ExecMode chosen = ExecMode::Streaming2Slot;
        if (requested != ExecMode::Auto) {
            chosen = requested;
        } else if (abundant_free_vram >= full_total && (abundant_free_vram - full_total) >= abundant_headroom) {
            chosen = ExecMode::ResidentAbundant;
        } else if (batch_images >= 3 && available_vram >= full_total) {
            chosen = ExecMode::FullResidentBorrowed;
        } else {
            chosen = ExecMode::Streaming2Slot;
        }

        plan.mode = chosen;
        plan.work_vram_bytes = wb;
        plan.weights_vram_bytes = (chosen == ExecMode::Streaming2Slot) ? stream_w : full_w;
        plan.vram_bytes = plan.weights_vram_bytes + plan.work_vram_bytes;
        return plan;
    }

    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int Kdim) {
        const float one = 1.f, zero = 0.f;
        const size_t x_elems = (size_t) M * (size_t) Kdim;
        const size_t w_elems = (size_t) N * (size_t) Kdim;
        if (use_fp16_gemm && fp16_x != nullptr && fp16_w != nullptr && x_elems <= fp16_x_cap && w_elems <= fp16_w_cap) {
            launch_bf16_to_fp16(X, fp16_x, x_elems, stream);
            launch_bf16_to_fp16(W, fp16_w, w_elems, stream);
            CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, Kdim, &one, fp16_w, CUDA_R_16F, Kdim, fp16_x,
                            CUDA_R_16F, Kdim, &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            return true;
        }
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, Kdim, &one, W, CUDA_R_16BF, Kdim, X, CUDA_R_16BF, Kdim,
                        &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int Kdim) {
        const float one = 1.f, zero = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, Kdim, &one, W, CUDA_R_32F, Kdim, X, CUDA_R_32F, Kdim,
                        &zero, Y, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    bool create(std::string& e, void* external_cublas, void* external_stream) {
        if (stream && blas && copy_stream) return true;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "cannot query the encoder's CUDA device";
            return false;
        }

        auto cleanup = [&]() {
            if (blas && owns_blas) cublasDestroy(blas);
            blas = nullptr;
            owns_blas = false;
            if (stream && owns_stream) cudaStreamDestroy(stream);
            stream = nullptr;
            owns_stream = false;
            if (copy_stream) cudaStreamDestroy(copy_stream);
            copy_stream = nullptr;
            for (cudaEvent_t* ev : {&copied[0], &copied[1], &done[0], &done[1], &ev_input_done, &ev_out_done}) {
                if (*ev) {
                    cudaEventDestroy(*ev);
                    *ev = nullptr;
                }
            }
            (void) cudaGetLastError();
        };

        if (external_stream != nullptr) {
            stream = (cudaStream_t) external_stream;
            owns_stream = false;
        } else {
            if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
                cleanup();
                e = "cannot create vision compute stream";
                return false;
            }
            owns_stream = true;
        }

        if (external_cublas != nullptr) {
            blas = (cublasHandle_t) external_cublas;
            owns_blas = false;
        } else {
            if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
                cleanup();
                e = "cannot create vision cuBLAS handle";
                return false;
            }
            owns_blas = true;
            if (cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
                cleanup();
                e = "cannot bind cuBLAS stream";
                return false;
            }
        }

        if (cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_input_done, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_out_done, cudaEventDisableTiming) != cudaSuccess) {
            cleanup();
            e = "cannot create vision copy stream or events";
            return false;
        }
        device = dev;
        return true;
    }

    bool stage(const Mmproj& m, bool prefer_pinned, std::string& e) {
        const Hparams& h = m.hp();
        kind = m.kind();
        hp = h;
        if (kind == ProjectorKind::Unknown) {
            e = "unsupported vision projector";
            return false;
        }
        E = 1152;
        F = 4304;
        D = 72;
        DP = 80;
        patch = 16;
        PV = 3 * 16 * 16;
        K = (kind == ProjectorKind::Gemma4V) ? h.merge : 2;
        if (h.embd != E || h.heads != kHeads || h.ffn != F || h.patch != patch || h.merge != K || h.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        if (kind == ProjectorKind::Gemma4V) {
            if (K < 2 || h.rope_theta <= 0.f) {
                e = "invalid Gemma 4 vision hyper-parameters";
                return false;
            }
            fp16_w_max_elems = (std::max)((size_t) (2 * F) * (size_t) E, (size_t) h.proj * (size_t) E);
        } else {
            fp16_w_max_elems = (std::max)((size_t) (4 * E) * (size_t) (4 * E), (size_t) h.proj * (size_t) (4 * E));
        }
        {
            const char* env = std::getenv("STRATA_VISION_FP16");
            if (env != nullptr && env[0] != '\0') {
                use_fp16_gemm = (std::atoi(env) != 0);
            } else {
                int dev = device >= 0 ? device : 0, major = 8;
                if (device < 0) (void) cudaGetDevice(&dev);
                if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
                    use_fp16_gemm = (strata::cc_major_of(major) < 8);
                } else {
                    (void) cudaGetLastError();
                    use_fp16_gemm = false;
                }
            }
        }
        if (kind == ProjectorKind::Gemma4V) {
            return stage_gemma4(m, prefer_pinned, e);
        }
        return stage_qwen(m, prefer_pinned, e);
    }

    bool stage_qwen(const Mmproj& m, bool prefer_pinned, std::string& e) {
        const Hparams& h = m.hp();
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        std_half_norm = (std::fabs(h.mean[0] - 0.5f) < 1e-6f && std::fabs(h.mean[1] - 0.5f) < 1e-6f &&
                         std::fabs(h.mean[2] - 0.5f) < 1e-6f && std::fabs(h.std[0] - 0.5f) < 1e-6f &&
                         std::fabs(h.std[1] - 0.5f) < 1e-6f && std::fabs(h.std[2] - 0.5f) < 1e-6f);

        size_t cur = 0;
        auto take = [&](size_t bytes) {
            const size_t o = cur;
            cur += align_up(bytes);
            return o;
        };
        // Static (non-layer) weights first, followed by `layers` contiguous identical `layer_sz` blocks.
        o_wpatch16 = take((size_t) E * (size_t) PV * 2);
        o_wpatch = take((size_t) E * (size_t) PV * 4);
        o_wpatch2 = take((size_t) E * (size_t) (2 * PV) * 4);
        o_bpatch = take((size_t) E * 4);
        o_pos = take((size_t) E * 2304 * 4);
        o_postw = take((size_t) E * 4);
        o_postb = take((size_t) E * 4);
        o_bm0 = take((size_t) (4 * E) * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) (4 * E) * (size_t) (4 * E) * 2);
        o_wm2 = take((size_t) (4 * E) * (size_t) proj * 2);

        o_layers = cur;
        LO.assign((size_t) layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take((size_t) E * 4);
            y.ln1b = take((size_t) E * 4);
            y.ln2w = take((size_t) E * 4);
            y.ln2b = take((size_t) E * 4);
            y.bqkv = take((size_t) (3 * E) * 4);
            y.bo = take((size_t) E * 4);
            y.bup = take((size_t) F * 4);
            y.bdown = take((size_t) E * 4);
            y.wqkv = take((size_t) (3 * E) * (size_t) E * 2);
            y.wo = take((size_t) E * (size_t) E * 2);
            y.wup = take((size_t) F * (size_t) E * 2);
            y.wdown = take((size_t) E * (size_t) F * 2);
        }
        layer_sz = (cur - o_layers) / (size_t) layers;
        wbytes = cur;

        if (!alloc_host_image(wbytes, prefer_pinned, e)) return false;
        std::memset(image, 0, wbytes);

        std::string er;
        bool ok = true;
        auto f32 = [&](size_t off, const std::string& name, int64_t count) {
            if (!ok) return;
            const TensorRef* t = m.need_float(name, count, er);
            if (!t) {
                ok = false;
                return;
            }
            copy_tensor_to_f32((float*) (image + off), *t);
        };
        auto b16 = [&](size_t off, const std::string& name, int64_t count) {
            if (!ok) return;
            const TensorRef* t = m.need_float(name, count, er);
            if (!t) {
                ok = false;
                return;
            }
            copy_tensor_to_bf16((uint16_t*) (image + off), *t);
        };

        const TensorRef* w0 = m.need_float("v.patch_embd.weight", (int64_t) E * PV, er);
        const TensorRef* w1 = ok ? m.need_float("v.patch_embd.weight.1", (int64_t) E * PV, er) : nullptr;
        if (w0 && w1) {
            std::vector<float> tmp0((size_t) E * (size_t) PV);
            std::vector<float> tmp1((size_t) E * (size_t) PV);
            copy_tensor_to_f32(tmp0.data(), *w0);
            copy_tensor_to_f32(tmp1.data(), *w1);
            float* wp = (float*) (image + o_wpatch);
            uint16_t* wp16 = (uint16_t*) (image + o_wpatch16);
            for (size_t i = 0; i < (size_t) E * (size_t) PV; ++i) {
                const float s = tmp0[i] + tmp1[i];
                wp[i] = s;
                wp16[i] = f32_to_bf16_rn(s);
            }
            float* wp2 = (float*) (image + o_wpatch2);
            for (size_t row = 0; row < (size_t) E; ++row) {
                for (size_t c = 0; c < 3; ++c) {
                    std::memcpy(wp2 + row * 1536 + c * 512, tmp0.data() + row * 768 + c * 256, 256 * sizeof(float));
                    std::memcpy(wp2 + row * 1536 + c * 512 + 256, tmp1.data() + row * 768 + c * 256,
                                256 * sizeof(float));
                }
            }
        } else {
            ok = false;
        }

        f32(o_bpatch, "v.patch_embd.bias", E);
        f32(o_pos, "v.position_embd.weight", (int64_t) E * 2304);
        f32(o_postw, "v.post_ln.weight", E);
        f32(o_postb, "v.post_ln.bias", E);
        f32(o_bm0, "mm.0.bias", (int64_t) 4 * E);
        f32(o_bm2, "mm.2.bias", proj);
        b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
        b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);

        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[(size_t) l];
            f32(y.ln1w, p + "ln1.weight", E);
            f32(y.ln1b, p + "ln1.bias", E);
            f32(y.ln2w, p + "ln2.weight", E);
            f32(y.ln2b, p + "ln2.bias", E);
            f32(y.bqkv, p + "attn_qkv.bias", (int64_t) 3 * E);
            f32(y.bo, p + "attn_out.bias", E);
            f32(y.bup, p + "ffn_up.bias", F);
            f32(y.bdown, p + "ffn_down.bias", E);
            b16(y.wqkv, p + "attn_qkv.weight", (int64_t) 3 * E * E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wup, p + "ffn_up.weight", (int64_t) F * E);
            b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) {
            e = er;
            release_image();
            return false;
        }
        return true;
    }

    bool stage_gemma4(const Mmproj& m, bool prefer_pinned, std::string& e) {
        const Hparams& h = m.hp();
        const TensorRef* pt = m.find("v.position_embd.weight");
        tables = (pt && pt->ne.size() == 3 && pt->ne[0] == E && pt->ne[2] == 2) ? (int) pt->ne[1] : 0;
        if (tables < 1) {
            e = "Gemma 4 v.position_embd.weight does not have shape [E, tables, 2]";
            return false;
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        theta = h.rope_theta;

        size_t cur = 0;
        auto take = [&](size_t bytes) {
            const size_t o = cur;
            cur += align_up(bytes);
            return o;
        };
        o_wpatch16 = take((size_t) E * (size_t) PV * 2);
        o_pos = take((size_t) 2 * (size_t) tables * (size_t) E * 4);
        o_stdb = take((size_t) E * 4);
        o_stds = take((size_t) E * 4);
        o_wm2 = take((size_t) E * (size_t) proj * 2);

        o_layers = cur;
        LO.assign((size_t) layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take((size_t) E * 4);
            y.apost = take((size_t) E * 4);
            y.ln2w = take((size_t) E * 4);
            y.fpost = take((size_t) E * 4);
            y.qn = take((size_t) D * 4);
            y.kn = take((size_t) D * 4);
            y.wqkv = take((size_t) (3 * E) * (size_t) E * 2);
            y.wo = take((size_t) E * (size_t) E * 2);
            y.wup = take((size_t) (2 * F) * (size_t) E * 2);
            y.wdown = take((size_t) E * (size_t) F * 2);
        }
        layer_sz = (cur - o_layers) / (size_t) layers;
        wbytes = cur;

        if (!alloc_host_image(wbytes, prefer_pinned, e)) return false;
        std::memset(image, 0, wbytes);

        std::string er;
        bool ok = true;
        auto f32 = [&](size_t off, const std::string& name, int64_t count) {
            if (!ok) return;
            const TensorRef* t = m.need_float(name, count, er);
            if (!t) {
                ok = false;
                return;
            }
            copy_tensor_to_f32((float*) (image + off), *t);
        };
        auto b16 = [&](size_t off, const std::string& name, int64_t count) {
            if (!ok) return;
            const TensorRef* t = m.need_float(name, count, er);
            if (!t) {
                ok = false;
                return;
            }
            copy_tensor_to_bf16((uint16_t*) (image + off), *t);
        };

        b16(o_wpatch16, "v.patch_embd.weight", (int64_t) E * PV);
        f32(o_pos, "v.position_embd.weight", (int64_t) 2 * tables * E);
        f32(o_stdb, "v.std_bias", E);
        f32(o_stds, "v.std_scale", E);
        b16(o_wm2, "mm.input_projection.weight", (int64_t) E * proj);

        for (int l = 0; ok && l < layers; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[(size_t) l];
            f32(y.ln1w, p + "ln1.weight", E);
            f32(y.apost, p + "attn_post_norm.weight", E);
            f32(y.ln2w, p + "ln2.weight", E);
            f32(y.fpost, p + "ffn_post_norm.weight", E);
            f32(y.qn, p + "attn_q_norm.weight", D);
            f32(y.kn, p + "attn_k_norm.weight", D);
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                b16(y.wqkv + (size_t) i * (size_t) E * (size_t) E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
            }
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wup, p + "ffn_gate.weight", (int64_t) F * E);
            b16(y.wup + (size_t) F * (size_t) E * 2, p + "ffn_up.weight", (int64_t) F * E);
            b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) {
            e = er;
            release_image();
            return false;
        }
        return true;
    }

    bool attach(void* base, size_t bytes, int max_tokens_req, std::string& e, ExecMode req_mode) {
        if (!image) {
            e = "the vision encoder weights are not staged";
            return false;
        }
        if (max_tokens_req <= 0 || max_tokens_req > INT_MAX / (K * K)) {
            e = "invalid max_tokens";
            return false;
        }
        if (!create(e, nullptr, nullptr)) return false;

        const ExecMode eff_mode = (req_mode == ExecMode::Auto) ? ExecMode::Streaming2Slot : req_mode;
        const bool streaming = (eff_mode == ExecMode::Streaming2Slot);
        const int new_nmax = max_tokens_req * K * K;
        const Work w = work((size_t) new_nmax);
        const size_t dw = dev_weights(eff_mode);
        if (bytes < dw + w.total()) {
            e = "the vision encoder device region is too small (" +
                std::to_string((unsigned long long) (bytes >> 20)) + " MiB < " +
                std::to_string((unsigned long long) ((dw + w.total()) >> 20)) + " MiB)";
            return false;
        }

        const strata::core::OnDevice od(device);
        struct AttachGuard {
            Impl* self;
            bool ok = false;
            ~AttachGuard() {
                if (!ok) {
                    if (self->copy_stream) (void) cudaStreamSynchronize(self->copy_stream);
                    if (self->stream) (void) cudaStreamSynchronize(self->stream);
                    (void) cudaGetLastError();
                    if (self->blas && !self->owns_blas) {
                        (void) cublasSetWorkspace(self->blas, nullptr, 0);
                        if (self->saved_blas_stream) {
                            (void) cublasSetStream(self->blas, self->prev_blas_stream);
                            self->saved_blas_stream = false;
                        }
                    }
                    self->arena = nullptr;
                    self->arena_size = 0;
                    self->nmax = 0;
                    self->max_tok = 0;
                }
            }
        } guard{this};

        arena = (uint8_t*) base;
        arena_size = bytes;
        nmax = new_nmax;
        max_tok = max_tokens_req;
        mode = eff_mode;

        auto at = [&](size_t off) -> uint8_t* { return arena + off; };
        wpatch = (float*) at(o_wpatch);
        wpatch2 = (float*) at(o_wpatch2);
        wpatch16 = (__nv_bfloat16*) at(o_wpatch16);
        bpatch = (float*) at(o_bpatch);
        pos = (float*) at(o_pos);
        postw = (float*) at(o_postw);
        postb = (float*) at(o_postb);
        bm0 = (float*) at(o_bm0);
        bm2 = (float*) at(o_bm2);
        wm0 = (__nv_bfloat16*) at(o_wm0);
        wm2 = (__nv_bfloat16*) at(o_wm2);
        stdb = (float*) at(o_stdb);
        stds = (float*) at(o_stds);

        const int num_slots = streaming ? (std::min)(layers, 2) : layers;
        L.resize((size_t) num_slots);
        for (int l = 0; l < num_slots; ++l) {
            LayerOff o = LO[(size_t) (streaming ? 0 : l)];
            if (streaming && l > 0) {
                const size_t delta = (size_t) l * layer_sz;
                for (size_t* f : {&o.ln1w, &o.ln1b, &o.ln2w, &o.ln2b, &o.bqkv, &o.bo, &o.bup, &o.bdown, &o.apost,
                                  &o.fpost, &o.qn, &o.kn, &o.wqkv, &o.wo, &o.wup, &o.wdown}) {
                    if (*f >= o_layers) *f += delta;
                }
            }
            Layer& y = L[(size_t) l];
            y.ln1w = (float*) at(o.ln1w);
            y.ln1b = (float*) at(o.ln1b);
            y.ln2w = (float*) at(o.ln2w);
            y.ln2b = (float*) at(o.ln2b);
            y.bqkv = (float*) at(o.bqkv);
            y.bo = (float*) at(o.bo);
            y.bup = (float*) at(o.bup);
            y.bdown = (float*) at(o.bdown);
            y.apost = (float*) at(o.apost);
            y.fpost = (float*) at(o.fpost);
            y.qn = (float*) at(o.qn);
            y.kn = (float*) at(o.kn);
            y.wqkv = (__nv_bfloat16*) at(o.wqkv);
            y.wo = (__nv_bfloat16*) at(o.wo);
            y.wup = (__nv_bfloat16*) at(o.wup);
            y.wdown = (__nv_bfloat16*) at(o.wdown);
        }

        size_t cur = dw;
        auto next = [&](size_t sz) -> uint8_t* {
            uint8_t* p = at(cur);
            cur += sz;
            return p;
        };
        d_patches = (float*) next(w.patches);
        x = (float*) next(w.x);
        g = (float*) next(w.g);
        act = (__nv_bfloat16*) next(w.act);
        idle_resize_bytes = w.x + w.g + w.act;
        rope = (float*) next(w.rope);
        qh = (__half*) next(w.q);
        kh = (__half*) next(w.k);
        vh = (__half*) next(w.v);
        d_out = (float*) next(w.out);
        blas_ws = next(w.blas);
        fp16_x = w.fp16_x ? (__half*) next(w.fp16_x) : nullptr;
        fp16_w = w.fp16_w ? (__half*) next(w.fp16_w) : nullptr;
        fp16_x_cap = w.fp16_x / sizeof(__half);
        fp16_w_cap = w.fp16_w / sizeof(__half);

        if (!owns_blas) {
            prev_blas_stream = nullptr;
            saved_blas_stream = (cublasGetStream(blas, &prev_blas_stream) == CUBLAS_STATUS_SUCCESS);
            CB(cublasSetStream(blas, stream));
        }
        CB(cublasSetWorkspace(blas, blas_ws, w.blas));

        const size_t upload_bytes = streaming ? o_layers : wbytes;
        CK(cudaMemcpyAsync(arena, image, upload_bytes, cudaMemcpyHostToDevice, stream));
        if (DP != D) {
            CK(cudaMemsetAsync(qh, 0, (size_t) kHeads * (size_t) nmax * (size_t) DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(kh, 0, (size_t) kHeads * (size_t) nmax * (size_t) DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(vh, 0, (size_t) kHeads * (size_t) nmax * (size_t) DP * sizeof(__half), stream));
        }
        CK(cudaStreamSynchronize(stream));
        guard.ok = true;
        return true;
    }

    void detach() {
        if (!arena) return;
        const strata::core::OnDevice od(device);
        if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        if (stream) (void) cudaStreamSynchronize(stream);
        if (blas) {
            (void) cublasSetWorkspace(blas, nullptr, 0);
            if (!owns_blas && saved_blas_stream) {
                (void) cublasSetStream(blas, prev_blas_stream);
                saved_blas_stream = false;
            }
        }
        arena = nullptr;
        arena_size = 0;
        nmax = 0;
        max_tok = 0;
        idle_resize_bytes = 0;
        fp16_x = nullptr;
        fp16_w = nullptr;
        fp16_x_cap = 0;
        fp16_w_cap = 0;
        L.clear();
    }

    bool init(const Mmproj& m, int max_tokens_req, std::string& e, ExecMode req_mode, void* external_cublas) {
        if (own_arena) {
            const strata::core::OnDevice od(device);
            detach();
            cudaFree(own_arena);
            own_arena = nullptr;
        }
        const ExecMode eff_mode = (req_mode == ExecMode::Auto) ? ExecMode::Streaming2Slot : req_mode;
        const bool prefer_pin = (eff_mode == ExecMode::Streaming2Slot);
        if (!stage(m, prefer_pin, e)) return false;
        if (!create(e, external_cublas, nullptr)) {
            release_image();
            return false;
        }
        const strata::core::OnDevice od(device);
        const size_t bytes = arena_bytes(max_tokens_req, eff_mode);
        if (bytes == 0) {
            release_image();
            e = "invalid max_tokens";
            return false;
        }
        void* base = nullptr;
        if (cudaMalloc(&base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release_image();
            e = "out of device memory for vision encoder";
            return false;
        }
        if (!attach(base, bytes, max_tokens_req, e, eff_mode)) {
            cudaFree(base);
            release_image();
            if (e.empty()) e = err;
            return false;
        }
        own_arena = base;
        return true;
    }

    // Uploads host RGB (src_w x src_h) and resizes on GPU to (dst_w x dst_h) into `d_dst_rgb` (alias of d_patches).
    // Uses idle [x .. rope) scratch when it fits (0 cudaMalloc); falls back to transient cudaMalloc only for huge
    // source photos on tiny token budgets.
    bool upload_and_resize_rgb(const uint8_t* h_rgb, int sw, int sh, int dw, int dh, uint8_t* d_dst_rgb,
                               void*& transient_alloc) {
        transient_alloc = nullptr;
        const size_t src_bytes = (size_t) sw * (size_t) sh * 3;
        if (sw == dw && sh == dh) {
            CK(cudaMemcpyAsync(d_dst_rgb, h_rgb, src_bytes, cudaMemcpyHostToDevice, stream));
            return true;
        }
        const size_t src_aligned = align_up(src_bytes);
        const size_t sc_bytes = resize_rgb_scratch_bytes(sw, sh, dw, dh);
        const size_t need = src_aligned + sc_bytes;
        uint8_t* base = nullptr;
        if (need <= idle_resize_bytes) {
            base = (uint8_t*) x;
        } else {
            if (cudaMalloc(&transient_alloc, need) != cudaSuccess) {
                (void) cudaGetLastError();
                fail("out of device memory for GPU image resize");
                return false;
            }
            base = (uint8_t*) transient_alloc;
        }
        uint8_t* d_src = base;
        void* d_sc = base + src_aligned;
        CK(cudaMemcpyAsync(d_src, h_rgb, src_bytes, cudaMemcpyHostToDevice, stream));
        launch_resize_rgb_bicubic(d_src, sw, sh, d_dst_rgb, dw, dh, d_sc, sc_bytes, stream);
        return true;
    }

    bool host_tap(const TapFn& tap, const std::string& name, const void* dev, size_t count, bool bf) {
        if (!tap) return true;
        CK(cudaStreamSynchronize(stream));
        std::vector<float> h(count);
        if (!bf) {
            CK(cudaMemcpy(h.data(), dev, count * sizeof(float), cudaMemcpyDeviceToHost));
        } else {
            std::vector<__nv_bfloat16> b(count);
            CK(cudaMemcpy(b.data(), dev, count * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < count; ++i) h[i] = __bfloat162float(b[i]);
        }
        tap(name, h.data(), count);
        return true;
    }

    bool issue_layer(int l) {
        const int sl = l & 1;
        CK(cudaStreamWaitEvent(copy_stream, done[sl], 0));
        CK(cudaMemcpyAsync(L[(size_t) sl].ln1w, image + o_layers + (size_t) l * layer_sz, layer_sz,
                           cudaMemcpyHostToDevice, copy_stream));
        CK(cudaEventRecord(copied[sl], copy_stream));
        return true;
    }

    bool finish_output(float* d_target, float* h_target, size_t out_floats, void* out_stream, void* transient_alloc) {
        if (h_target != nullptr) {
            CK(cudaMemcpyAsync(h_target, d_target, out_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            if (transient_alloc) cudaFree(transient_alloc);
            CK(cudaGetLastError());
            return true;
        }
        if (transient_alloc != nullptr || out_stream == nullptr) {
            CK(cudaStreamSynchronize(stream));
            if (transient_alloc) cudaFree(transient_alloc);
            CK(cudaGetLastError());
            return true;
        }
        // Async device-output path: wait only for input H2D consumption so host input can be safely freed,
        // and chain `out_stream` onto `ev_out_done` with zero full-encode host stall!
        CK(cudaEventRecord(ev_out_done, stream));
        if ((cudaStream_t) out_stream != stream) {
            CK(cudaStreamWaitEvent((cudaStream_t) out_stream, ev_out_done, 0));
        }
        CK(cudaEventSynchronize(ev_input_done));
        CK(cudaGetLastError());
        return true;
    }

    // Core Qwen4 ViT forward starting after `x` holds the patch projection [n][E].
    bool run_qwen_body(int n, int gx, int gy, float* d_dst_out, float* h_dst_out, void* out_stream,
                       void* transient_alloc, const TapFn& tap) {
        const int m = n / 4;
        const bool streaming = (mode == ExecMode::Streaming2Slot);
        const bool use_fused = fused_epilogue && !tap;

        if (!owns_blas) {
            CB(cublasSetStream(blas, stream));
            CB(cublasSetWorkspace(blas, blas_ws, kBlasWorkspace));
        }

        launch_embed_finish(x, bpatch, pos, n, gx, gy, stream);
        launch_rope_table(rope, n, gx, stream);
        if (!host_tap(tap, "embed", x, (size_t) n * (size_t) E, false)) return false;

        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            const int sl = l & 1;
            const int next_sl = (l + 1) & 1;
            const Layer& y = streaming ? L[(size_t) sl] : L[(size_t) l];

            if (streaming && (l == 0 || !use_fused)) {
                CK(cudaStreamWaitEvent(stream, copied[sl], 0));
            }
            if (l == 0 || !use_fused) {
                launch_layernorm(x, y.ln1w, y.ln1b, act, n, E, eps, stream);
            }
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;

            if (use_fused) {
                launch_bias_residual_layernorm(x, g, y.bo, y.ln2w, y.ln2b, act, n, eps, stream);
            } else {
                launch_bias_residual(x, g, y.bo, n, E, stream);
                if (!host_tap(tap, "ffn_inp." + std::to_string(l), x, (size_t) n * (size_t) E, false)) return false;
                launch_layernorm(x, y.ln2w, y.ln2b, act, n, E, eps, stream);
            }

            if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
            launch_bias_gelu(g, y.bup, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;

            if (use_fused) {
                if (l + 1 < layers) {
                    if (streaming) CK(cudaStreamWaitEvent(stream, copied[next_sl], 0));
                    const Layer& yn = streaming ? L[(size_t) next_sl] : L[(size_t) (l + 1)];
                    launch_bias_residual_layernorm(x, g, y.bdown, yn.ln1w, yn.ln1b, act, n, eps, stream);
                    if (streaming) {
                        CK(cudaEventRecord(done[sl], stream));
                        if (l + 2 < layers && !issue_layer(l + 2)) return false;
                    }
                } else {
                    launch_bias_residual_layernorm(x, g, y.bdown, postw, postb, act, n, eps, stream);
                    if (streaming) CK(cudaEventRecord(done[sl], stream));
                }
            } else {
                launch_bias_residual(x, g, y.bdown, n, E, stream);
                if (streaming) {
                    CK(cudaEventRecord(done[sl], stream));
                    if (l + 2 < layers && !issue_layer(l + 2)) return false;
                }
                if (!host_tap(tap, "layer_out." + std::to_string(l), x, (size_t) n * (size_t) E, false)) return false;
            }
        }

        if (!use_fused) {
            launch_layernorm(x, postw, postb, act, n, E, eps, stream);
            if (!host_tap(tap, "post_ln", act, (size_t) n * (size_t) E, true)) return false;
        }
        if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
        launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
        if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
        float* final_dev = d_dst_out ? d_dst_out : d_out;
        launch_bias_copy(g, bm2, final_dev, m, proj, stream);
        if (!finish_output(final_dev, h_dst_out, (size_t) m * (size_t) proj, out_stream, transient_alloc)) return false;
        if (tap && h_dst_out) tap("out", h_dst_out, (size_t) m * (size_t) proj);
        return true;
    }

    // Core Gemma 4 ViT forward starting from GPU RGB buffer already resized to (w x h) in `d_patches`.
    bool run_gemma4_rgb(const uint8_t* h_rgb, int sw, int sh, Size target, float* d_dst_out, float* h_dst_out,
                        int& out_rows, void* out_stream, const TapFn& tap) {
        const int cell = patch * K;
        if (!arena || nmax <= 0 || sw <= 0 || sh <= 0 || target.w <= 0 || target.h <= 0 || (target.w % cell) != 0 ||
            (target.h % cell) != 0) {
            fail("image dimensions outside sized Gemma 4 range");
            return false;
        }
        const int gx = target.w / patch, gy = target.h / patch;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (n64 <= 0 || n64 > nmax || gx > tables || gy > tables) {
            fail("image patch count exceeds attached Gemma 4 capacity");
            return false;
        }
        const int n = (int) n64;
        const int m = n / (K * K);
        out_rows = m;

        const strata::core::OnDevice od(device);
        StreamSyncOnFail guard{stream, copy_stream};
        void* transient_alloc = nullptr;

        if (!owns_blas) {
            CB(cublasSetStream(blas, stream));
            CB(cublasSetWorkspace(blas, blas_ws, kBlasWorkspace));
        }

        const bool streaming = (mode == ExecMode::Streaming2Slot);
        const bool use_fused = fused_epilogue && !tap;

        // Overlap Layer 0 and Layer 1 H2D prefetch with GPU resize + patchify + patch GEMM + embed + RoPE!
        if (streaming) {
            const int pre = (std::min)(layers, 2);
            for (int l = 0; l < pre; ++l) {
                if (!issue_layer(l)) return false;
            }
        }

        uint8_t* d_rgb = (uint8_t*) d_patches;
        if (!upload_and_resize_rgb(h_rgb, sw, sh, target.w, target.h, d_rgb, transient_alloc)) return false;
        CK(cudaEventRecord(ev_input_done, stream));

        launch_pool_patch_rows(d_rgb, target.w, gx, K, act, n, stream);
        if (!gemm_bf16(act, wpatch16, x, n, E, PV)) {
            if (transient_alloc) {
                (void) cudaStreamSynchronize(stream);
                cudaFree(transient_alloc);
            }
            return false;
        }
        launch_pool_embed(x, pos, n, gx, K, tables, stream);
        if (!host_tap(tap, "embed", x, (size_t) n * (size_t) E, false)) {
            if (transient_alloc) cudaFree(transient_alloc);
            return false;
        }
        launch_rope_pool(rope, n, gx, K, theta, stream);

        const float scale_log2 = 1.4426950408889634f;   // Gemma 4 uses unscaled QK^T scores
        for (int l = 0; l < layers; ++l) {
            const int sl = l & 1;
            const int next_sl = (l + 1) & 1;
            const Layer& y = streaming ? L[(size_t) sl] : L[(size_t) l];

            if (streaming && (l == 0 || !use_fused)) {
                CK(cudaStreamWaitEvent(stream, copied[sl], 0));
            }
            if (l == 0 || !use_fused) {
                launch_rmsnorm(x, y.ln1w, act, n, eps, stream);
            }
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) {
                if (transient_alloc) {
                    (void) cudaStreamSynchronize(stream);
                    cudaFree(transient_alloc);
                }
                return false;
            }
            launch_qkv_normed(g, y.qn, y.kn, rope, qh, kh, vh, n, eps, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) {
                if (transient_alloc) {
                    (void) cudaStreamSynchronize(stream);
                    cudaFree(transient_alloc);
                }
                return false;
            }
            if (use_fused) {
                launch_norm_residual_rmsnorm(x, g, y.apost, y.ln2w, act, n, eps, stream);
            } else {
                launch_norm_residual(x, g, y.apost, n, eps, stream);
                launch_rmsnorm(x, y.ln2w, act, n, eps, stream);
            }
            if (!gemm_bf16(act, y.wup, g, n, 2 * F, E)) {
                if (transient_alloc) {
                    (void) cudaStreamSynchronize(stream);
                    cudaFree(transient_alloc);
                }
                return false;
            }
            launch_gelu_gate(g, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) {
                if (transient_alloc) {
                    (void) cudaStreamSynchronize(stream);
                    cudaFree(transient_alloc);
                }
                return false;
            }
            if (use_fused && l + 1 < layers) {
                if (streaming) CK(cudaStreamWaitEvent(stream, copied[next_sl], 0));
                const Layer& yn = streaming ? L[(size_t) next_sl] : L[(size_t) (l + 1)];
                launch_norm_residual_rmsnorm(x, g, y.fpost, yn.ln1w, act, n, eps, stream);
                if (streaming) {
                    CK(cudaEventRecord(done[sl], stream));
                    if (l + 2 < layers && !issue_layer(l + 2)) {
                        if (transient_alloc) {
                            (void) cudaStreamSynchronize(stream);
                            cudaFree(transient_alloc);
                        }
                        return false;
                    }
                }
            } else {
                launch_norm_residual(x, g, y.fpost, n, eps, stream);
                if (streaming) {
                    CK(cudaEventRecord(done[sl], stream));
                    if (l + 2 < layers && !issue_layer(l + 2)) {
                        if (transient_alloc) {
                            (void) cudaStreamSynchronize(stream);
                            cudaFree(transient_alloc);
                        }
                        return false;
                    }
                }
                if (!host_tap(tap, "layer_out." + std::to_string(l), x, (size_t) n * (size_t) E, false)) {
                    if (transient_alloc) cudaFree(transient_alloc);
                    return false;
                }
            }
        }

        launch_pool_finish(x, stdb, stds, act, m, K, eps, stream);
        if (!host_tap(tap, "pooled", act, (size_t) m * (size_t) E, true)) {
            if (transient_alloc) cudaFree(transient_alloc);
            return false;
        }
        float* final_dev = d_dst_out ? d_dst_out : d_out;
        if (!gemm_bf16(act, wm2, final_dev, m, proj, E)) {
            if (transient_alloc) {
                (void) cudaStreamSynchronize(stream);
                cudaFree(transient_alloc);
            }
            return false;
        }
        if (!finish_output(final_dev, h_dst_out, (size_t) m * (size_t) proj, out_stream, transient_alloc)) return false;
        guard.ok = true;
        if (tap && h_dst_out) tap("out", h_dst_out, (size_t) m * (size_t) proj);
        return true;
    }

    bool run_qwen_rgb(const uint8_t* h_rgb, int sw, int sh, Size target, float* d_dst_out, float* h_dst_out,
                      int& out_rows, void* out_stream, const TapFn& tap) {
        if (!arena || nmax <= 0 || sw <= 0 || sh <= 0 || target.w <= 0 || target.h <= 0 || (target.w % 32) != 0 ||
            (target.h % 32) != 0) {
            fail("image dimensions outside sized Qwen4 range");
            return false;
        }
        const int gx = target.w / 16, gy = target.h / 16;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (n64 <= 0 || n64 > nmax) {
            fail("image patch count exceeds attached Qwen4 capacity");
            return false;
        }
        const int n = (int) n64;
        out_rows = n / 4;

        const strata::core::OnDevice od(device);
        StreamSyncOnFail guard{stream, copy_stream};
        void* transient_alloc = nullptr;

        if (!owns_blas) {
            CB(cublasSetStream(blas, stream));
            CB(cublasSetWorkspace(blas, blas_ws, kBlasWorkspace));
        }

        const bool streaming = (mode == ExecMode::Streaming2Slot);
        if (streaming) {
            const int pre = (std::min)(layers, 2);
            for (int l = 0; l < pre; ++l) {
                if (!issue_layer(l)) return false;
            }
        }

        uint8_t* d_rgb = (uint8_t*) d_patches;
        if (!upload_and_resize_rgb(h_rgb, sw, sh, target.w, target.h, d_rgb, transient_alloc)) return false;
        CK(cudaEventRecord(ev_input_done, stream));

        // GPU RGB-u8 -> normalized BF16 patchify + BF16 TC patch projection!
        launch_qwen_patch_rows(d_rgb, target.w, gx, hp.mean[0], hp.mean[1], hp.mean[2], hp.std[0], hp.std[1],
                               hp.std[2], std_half_norm, act, n, stream);
        if (!gemm_bf16(act, wpatch16, x, n, E, PV)) {
            if (transient_alloc) {
                (void) cudaStreamSynchronize(stream);
                cudaFree(transient_alloc);
            }
            return false;
        }

        const bool ok = run_qwen_body(n, gx, gy, d_dst_out, h_dst_out, out_stream, transient_alloc, tap);
        if (!ok && transient_alloc) {
            (void) cudaStreamSynchronize(stream);
            cudaFree(transient_alloc);
        }
        guard.ok = ok;
        return ok;
    }

    bool run_qwen_patches(const std::vector<float>& patches, Size canvas, float* d_dst_out, float* h_dst_out,
                          int& out_rows, void* out_stream, const TapFn& tap) {
        if (kind != ProjectorKind::Qwen3VL) {
            fail("encode_patches is only supported for Qwen3-VL / Qwen4 projectors");
            return false;
        }
        if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0 || (canvas.w % 32) != 0 || (canvas.h % 32) != 0) {
            fail("image outside the sized range");
            return false;
        }
        const int gx = canvas.w / 16, gy = canvas.h / 16;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (n64 <= 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int n = (int) n64;
        out_rows = n / 4;
        const bool pair = ((int64_t) patches.size() == (int64_t) n * 1536);
        if (!pair && (int64_t) patches.size() != (int64_t) n * 768) {
            fail("patch row buffer size mismatch");
            return false;
        }

        const strata::core::OnDevice od(device);
        StreamSyncOnFail guard{stream, copy_stream};

        if (!owns_blas) {
            CB(cublasSetStream(blas, stream));
            CB(cublasSetWorkspace(blas, blas_ws, kBlasWorkspace));
        }

        const bool streaming = (mode == ExecMode::Streaming2Slot);
        if (streaming) {
            const int pre = (std::min)(layers, 2);
            for (int l = 0; l < pre; ++l) {
                if (!issue_layer(l)) return false;
            }
        }

        float* in = pair ? g : d_patches;
        CK(cudaMemcpyAsync(in, patches.data(), patches.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaEventRecord(ev_input_done, stream));
        if (!gemm_f32(in, pair ? wpatch2 : wpatch, x, n, E, pair ? 1536 : 768)) return false;

        const bool ok = run_qwen_body(n, gx, gy, d_dst_out, h_dst_out, out_stream, nullptr, tap);
        guard.ok = ok;
        return ok;
    }

    bool resize_rgb_gpu(const uint8_t* h_src, int sw, int sh, uint8_t* h_dst, int dw, int dh, std::string& e) {
        if (!h_src || !h_dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
            e = "invalid resize dimensions";
            return false;
        }
        if (sw == dw && sh == dh) {
            std::memcpy(h_dst, h_src, (size_t) dw * (size_t) dh * 3);
            return true;
        }
        if (!create(e, nullptr, nullptr)) return false;
        const strata::core::OnDevice od(device);
        const size_t src_bytes = (size_t) sw * (size_t) sh * 3;
        const size_t dst_bytes = (size_t) dw * (size_t) dh * 3;
        const size_t sc_bytes = resize_rgb_scratch_bytes(sw, sh, dw, dh);
        const size_t total = align_up(src_bytes) + align_up(dst_bytes) + sc_bytes;

        void* buf = nullptr;
        if (cudaMalloc(&buf, total) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "out of device memory for resize_rgb_gpu";
            return false;
        }
        uint8_t* d_src = (uint8_t*) buf;
        uint8_t* d_dst = d_src + align_up(src_bytes);
        void* d_sc = d_dst + align_up(dst_bytes);

        cudaError_t ce = cudaMemcpyAsync(d_src, h_src, src_bytes, cudaMemcpyHostToDevice, stream);
        if (ce == cudaSuccess) {
            launch_resize_rgb_bicubic(d_src, sw, sh, d_dst, dw, dh, d_sc, sc_bytes, stream);
            ce = cudaMemcpyAsync(h_dst, d_dst, dst_bytes, cudaMemcpyDeviceToHost, stream);
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(stream);
        if (ce == cudaSuccess) ce = cudaGetLastError();
        cudaFree(buf);
        if (ce != cudaSuccess) {
            e = std::string("resize_rgb_gpu CUDA error: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }
};

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() = default;

bool CudaEncoder::stage(const Mmproj& mp, bool prefer_pinned, std::string& err) {
    return impl_->stage(mp, prefer_pinned, err);
}

bool CudaEncoder::create(std::string& err, void* external_cublas_handle, void* external_stream) {
    return impl_->create(err, external_cublas_handle, external_stream);
}

bool CudaEncoder::init(const Mmproj& mp, int max_tokens, std::string& err, ExecMode mode,
                       void* external_cublas_handle) {
    if (impl_->init(mp, max_tokens, err, mode, external_cublas_handle)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

bool CudaEncoder::staged() const { return impl_->image != nullptr; }
bool CudaEncoder::attached() const { return impl_->arena != nullptr; }
bool CudaEncoder::is_pinned() const { return impl_->image_pinned; }
ProjectorKind CudaEncoder::kind() const { return impl_->kind; }
const Hparams& CudaEncoder::hp() const { return impl_->hp; }
ExecMode CudaEncoder::attached_mode() const { return impl_->mode; }
size_t CudaEncoder::weights_bytes() const { return impl_->wbytes; }
size_t CudaEncoder::streaming_weights_bytes() const { return impl_->streaming_wbytes(); }
size_t CudaEncoder::layer_bytes() const { return impl_->layer_sz; }
size_t CudaEncoder::work_bytes(int max_tokens) const { return impl_->work_bytes(max_tokens); }
size_t CudaEncoder::arena_bytes(int max_tokens, ExecMode mode) const { return impl_->arena_bytes(max_tokens, mode); }
size_t CudaEncoder::device_bytes() const { return impl_->arena_size; }
int CudaEncoder::max_tokens() const { return impl_->max_tok; }

EncoderPlan CudaEncoder::select_plan(int max_tokens, size_t available_vram, int batch_images, ExecMode requested,
                                     size_t abundant_free_vram, size_t abundant_headroom) const {
    return impl_->select_plan(max_tokens, available_vram, batch_images, requested, abundant_free_vram,
                              abundant_headroom);
}

bool CudaEncoder::attach(void* arena, size_t bytes, int max_tokens, std::string& err, ExecMode mode) {
    if (impl_->attach(arena, bytes, max_tokens, err, mode)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

void CudaEncoder::detach() { impl_->detach(); }

bool CudaEncoder::encode_rgb_to_device(const uint8_t* h_rgb, int src_w, int src_h, Size target, float* d_out,
                                       int& out_rows, void* out_stream, const TapFn& tap) {
    if (!d_out) {
        impl_->fail("encode_rgb_to_device requires a non-null device output pointer");
        return false;
    }
    if (impl_->kind == ProjectorKind::Gemma4V) {
        return impl_->run_gemma4_rgb(h_rgb, src_w, src_h, target, d_out, nullptr, out_rows, out_stream, tap);
    }
    if (impl_->kind == ProjectorKind::Qwen3VL) {
        return impl_->run_qwen_rgb(h_rgb, src_w, src_h, target, d_out, nullptr, out_rows, out_stream, tap);
    }
    impl_->fail("vision encoder is not staged");
    return false;
}

bool CudaEncoder::encode_patches_to_device(const std::vector<float>& patches, Size canvas, float* d_out, int& out_rows,
                                           void* out_stream, const TapFn& tap) {
    if (!d_out) {
        impl_->fail("encode_patches_to_device requires a non-null device output pointer");
        return false;
    }
    return impl_->run_qwen_patches(patches, canvas, d_out, nullptr, out_rows, out_stream, tap);
}

bool CudaEncoder::encode_rgb(const uint8_t* h_rgb, int src_w, int src_h, Size target, std::vector<float>& out,
                             int& out_rows, const TapFn& tap) {
    if (impl_->kind == ProjectorKind::Gemma4V) {
        const int cell = impl_->patch * impl_->K;
        if (target.w <= 0 || target.h <= 0 || (target.w % cell) != 0 || (target.h % cell) != 0) {
            impl_->fail("invalid Gemma 4 target canvas");
            return false;
        }
        const int m = (target.w / cell) * (target.h / cell);
        out.resize((size_t) m * (size_t) impl_->proj);
        return impl_->run_gemma4_rgb(h_rgb, src_w, src_h, target, nullptr, out.data(), out_rows, nullptr, tap);
    }
    if (impl_->kind == ProjectorKind::Qwen3VL) {
        if (target.w <= 0 || target.h <= 0 || (target.w % 32) != 0 || (target.h % 32) != 0) {
            impl_->fail("invalid Qwen4 target canvas");
            return false;
        }
        const int m = (target.w / 32) * (target.h / 32);
        out.resize((size_t) m * (size_t) impl_->proj);
        return impl_->run_qwen_rgb(h_rgb, src_w, src_h, target, nullptr, out.data(), out_rows, nullptr, tap);
    }
    impl_->fail("vision encoder is not staged");
    return false;
}

bool CudaEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    if (canvas.w <= 0 || canvas.h <= 0 || (canvas.w % 32) != 0 || (canvas.h % 32) != 0) {
        impl_->fail("image outside the sized range");
        return false;
    }
    const int m = (canvas.w / 32) * (canvas.h / 32);
    out.resize((size_t) m * (size_t) impl_->proj);
    int out_rows = 0;
    return impl_->run_qwen_patches(patches, canvas, nullptr, out.data(), out_rows, nullptr, tap);
}

bool CudaEncoder::encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap) {
    if (impl_->kind != ProjectorKind::Gemma4V) {
        impl_->fail("encode_padded requires a Gemma 4 pooled projector");
        return false;
    }
    if (img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t) img.w * (size_t) img.h * 3) {
        impl_->fail("invalid input image buffer");
        return false;
    }
    int out_rows = 0;
    return encode_rgb(img.rgb.data(), img.w, img.h, Size{img.w, img.h}, out, out_rows, tap);
}

bool CudaEncoder::encode_image(const Image& img, const std::vector<uint8_t>& alpha, int max_tokens_budget,
                               std::vector<float>& out, Size& encoded_canvas, int& out_rows, const TapFn& tap) {
    if (!staged()) {
        impl_->fail("vision encoder is not staged");
        return false;
    }
    if (img.w <= 0 || img.h <= 0 || img.rgb.size() != (size_t) img.w * (size_t) img.h * 3) {
        impl_->fail("invalid input image");
        return false;
    }
    Image composited;
    const Image* src = &img;
    if (!alpha.empty()) {
        composited = composite_alpha_white(img, alpha);
        src = &composited;
    }
    if (impl_->kind == ProjectorKind::Gemma4V) {
        Gemma4ImagePlan plan{};
        std::string err;
        if (!plan_gemma4_image(src->w, src->h, impl_->patch, impl_->K, max_tokens_budget, plan, err)) {
            impl_->fail(err);
            return false;
        }
        encoded_canvas = Size{plan.w, plan.h};
        return encode_rgb(src->rgb.data(), src->w, src->h, encoded_canvas, out, out_rows, tap);
    }
    Geometry g;
    g.patch = impl_->patch;
    g.merge = impl_->K;
    g.min_tokens = 64;
    g.max_tokens = max_tokens_budget;
    encoded_canvas = fit_size(src->w, src->h, g);
    if (encoded_canvas.w <= 0 || encoded_canvas.h <= 0) {
        impl_->fail("fit_size failed for image");
        return false;
    }
    return encode_rgb(src->rgb.data(), src->w, src->h, encoded_canvas, out, out_rows, tap);
}

bool CudaEncoder::resize_rgb_gpu(const uint8_t* h_src_rgb, int sw, int sh, uint8_t* h_dst_rgb, int dw, int dh,
                                 std::string& err) {
    return impl_->resize_rgb_gpu(h_src_rgb, sw, sh, h_dst_rgb, dw, dh, err);
}

void CudaEncoder::set_fused_epilogue(bool enable) { impl_->fused_epilogue = enable; }
bool CudaEncoder::fused_epilogue() const { return impl_->fused_epilogue; }
std::string CudaEncoder::last_error() const { return impl_->err; }

}  // namespace strata::vision

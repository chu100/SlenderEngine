// src/gemma4/g4ref.cu - MM2a step 1: the reference path for Gemma 4 26B-A4B (GGUF architecture gemma4), exactness
// first.  One token at a time (the prompt too), fp32 activations, every weight read in its GGUF form by this file's
// own plain kernels.  The dense weights, the KV cache and as many layers' experts as VRAM holds are on the GPU; the
// other layers' experts are in pinned host memory, read by the same kernels through their device-mapped address
// (--host-cap bounds that host copy, so a run never pushes other programs into the page file).  Checked against
// llama.cpp (tools/gemma4/g4_llama_dump.cpp: per-layer hidden states, greedy tokens, teacher-forced logits).
//
// The forward pass, as llama.cpp's src/models/gemma4.cpp builds it:
//   x = token_embd[tok] * sqrt(2816)
//   per layer l < 30 (sliding: window 1024, head 256, 8 KV heads, NEOX RoPE base 1e4 over 256 dims;
//                     global l % 6 == 5: head 512, 2 KV heads, no attn_v (V = K), RoPE base 1e6 over 512 dims with
//                     rope_freqs as frequency divisors):
//       h = rms(x) * attn_norm;  q = rms_head(Wq h) * q_norm, k = rms_head(Wk h) * k_norm, v = rms_head(Wv h) (no
//       weight); RoPE on q, k;  a = Wo softmax(q k^T) v  (scale 1);  x1 = x + rms(a) * post_attention_norm
//       dense: d = rms(Wd (gelu(Wg u) * Wu u)) * post_ffw_norm_1, u = rms(x1) * ffn_norm
//       experts: logits = W_r (rms(x1) / sqrt(2816) * gate_inp.scale); p = softmax over 128, top-8, renormalised;
//                e = rms(sum_s p_s * scale_down[e_s] * Wdown_e (gelu(gate_e) * up_e)) * post_ffw_norm_2, with
//                [gate | up] = Wgate_up_e (rms(x1) * pre_ffw_norm_2)
//       x = (x1 + rms(d + e) * post_ffw_norm) * layer_output_scale
//   logits = 30 tanh(W_embd (rms(x) * output_norm) / 30)          (the head is tied to token_embd)
//
// Usage: slender-g4ref --model gemma-4-26B-A4B-it-UD-Q4_K_M.gguf --tokens 2,105,... [--n 32] [--ctx 4096]
//                     [--dump-layers F] [--dump-logits F] [--force IDS] [--dump-full-logits F] [--act q8|f32]
//                     [--gpu-exp-layers N] [--host-cap GIB] [--reserve-mib M] [--experts plain|native]
//   --experts native (MM2b): the routed experts as native blobs [gate | up | down] through the engine's
//   native_expert_grouped with the GeGLU activation (NativeExpertLayout::act 1); the rest stays the plain path.
#include "slender/artifact/gguf_reader.hpp"
#include "slender/kernels/iq_kernels.hpp"
#include "slender/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace {

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "g4ref: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

enum : int { T_F32 = 0, T_F16 = 1, T_Q5_1 = 7, T_Q8_0 = 8, T_Q4_K = 12, T_Q6_K = 14, T_BF16 = 30 };

__device__ __forceinline__ float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) {
        const float v = ldexpf((float) m, -24);
        return s ? -v : v;
    }
    const uint32_t f = e == 31 ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112) << 23) | (m << 13));
    return __uint_as_float(f);
}
__device__ __forceinline__ uint16_t ld16(const uint8_t* p) { return (uint16_t) (p[0] | (p[1] << 8)); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

/// The 32 values of chunk `c` of one row (ggml-quants.c's dequantize_row_* formulas).
template <int T> __device__ void deq32(const uint8_t* row, int c, float* out) {
    if constexpr (T == T_F32) {
        const float* r = (const float*) row + 32 * c;
        for (int l = 0; l < 32; ++l) out[l] = r[l];
    } else if constexpr (T == T_F16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = h2f(ld16(r + 2 * l));
    } else if constexpr (T == T_BF16) {
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = __uint_as_float((uint32_t) ld16(r + 2 * l) << 16);
    } else if constexpr (T == T_Q8_0) {
        const uint8_t* b = row + 34 * c;
        const float d = h2f(ld16(b));
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
    } else if constexpr (T == T_Q5_1) {
        const uint8_t* b = row + 24 * c;
        const float d = h2f(ld16(b)), m = h2f(ld16(b + 2));
        const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) | ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
        const uint8_t* qs = b + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (((qh >> j) << 4) & 0x10);
            const int x1 = (qs[j] >> 4) | ((qh >> (j + 12)) & 0x10);
            out[j] = (float) x0 * d + m;
            out[j + 16] = (float) x1 * d + m;
        }
    } else if constexpr (T == T_Q4_K) {
        const uint8_t* b = row + 144 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qs = b + 16 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) out[l] = d1 * (float) ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
    } else if constexpr (T == T_Q6_K) {
        const uint8_t* b = row + 210 * (c >> 3);
        const int j = c & 7, n = j >> 2, r = j & 3;
        const uint8_t* ql = b + 64 * n;
        const uint8_t* qh = b + 128 + 32 * n;
        const int8_t* sc = (const int8_t*) (b + 192) + 8 * n;
        const float d = h2f(ld16(b + 208));
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            int q;
            if (r == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            else if (r == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            else if (r == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            out[l] = d * (float) sc[is + 2 * r] * (float) (q - 32);
        }
    }
}

constexpr int kThreads = 128;

__device__ float block_sum(float v, float* sh) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}

/// y[sel][o] = W_e[o] . x[sel] for row o (grid.x), selection sel (grid.y): expert ids[sel] (or 0 without ids).
template <int T>
__global__ void k_gemv(const uint8_t* W, size_t row_bytes, size_t expert_bytes, const int* ids, int n_in, const float* x,
                       size_t x_stride, float* y, int n_out) {
    __shared__ float sh[kThreads];
    const int o = blockIdx.x, sel = blockIdx.y;
    const int e = ids ? ids[sel] : 0;
    const uint8_t* row = W + (size_t) e * expert_bytes + (size_t) o * row_bytes;
    const float* xs = x + (size_t) sel * x_stride;
    float acc = 0.f, v[32];
    for (int c = threadIdx.x; c < n_in / 32; c += blockDim.x) {
        deq32<T>(row, c, v);
        const float* xc = xs + 32 * c;
        for (int l = 0; l < 32; ++l) acc += v[l] * xc[l];
    }
    acc = block_sum(acc, sh);
    if (threadIdx.x == 0) y[(size_t) sel * n_out + o] = acc;
}

template <int T> __global__ void k_row(const uint8_t* W, size_t row_bytes, int row, int n, float scale, float* out) {
    const uint8_t* r = W + (size_t) row * row_bytes;
    float v[32];
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n / 32; c += gridDim.x * blockDim.x) {
        deq32<T>(r, c, v);
        for (int l = 0; l < 32; ++l) out[32 * c + l] = v[l] * scale;
    }
}

/// y = x / sqrt(mean(x^2) + eps) * w (w may be null), per group of n (grid = groups); y may be x.
__global__ void k_rms(const float* x, const float* w, float* y, int n, float eps) {
    __shared__ float sh[kThreads];
    const float* xg = x + (size_t) blockIdx.x * n;
    float* yg = y + (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xg[i] * xg[i];
    s = block_sum(s, sh);
    const float r = 1.0f / sqrtf(s / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) yg[i] = xg[i] * r * (w ? w[i] : 1.0f);
}

/// NEOX RoPE in place over the first n_rot dims of each head (grid = heads, D apart), ggml's rope_yarn with no
/// extension: theta_i = pos * base^(-2i / n_rot) / ff[i].
__global__ void k_rope(float* v, int D, int n_rot, int pos, float base, const float* ff) {
    float* hv = v + (size_t) blockIdx.x * D;
    const int half = n_rot / 2;
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float theta = (float) pos * powf(theta_scale, (float) i) / (ff ? ff[i] : 1.0f);
        const float cs = cosf(theta), sn = sinf(theta);
        const float a = hv[i], b = hv[i + half];
        hv[i] = a * cs - b * sn;
        hv[i + half] = a * sn + b * cs;
    }
}

/// k and v (HKV heads of D) into the cache cell `slot` (cache layout [head][cap][D]).
__global__ void k_store(const float* k, const float* v, float* kc, float* vc, int D, int cap, int slot) {
    const int h = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        kc[((size_t) h * cap + slot) * D + i] = k[(size_t) h * D + i];
        vc[((size_t) h * cap + slot) * D + i] = v[(size_t) h * D + i];
    }
}

/// softmax(q k^T * scale) v for one query head per block over positions [p0, p0 + n) (cell = position % cap).
__global__ void k_attn(const float* q, const float* kc, const float* vc, float* out, int H, int HKV, int D, int p0,
                       int n, int cap, float scale) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (H / HKV);
    const float* qh = q + (size_t) h * D;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const float* kp = kc + ((size_t) kvh * cap + (p0 + j) % cap) * D;
        float s = 0.f;
        for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
        sc[j] = s * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, sc[j]);
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    mx = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sc[j] = expf(sc[j] - mx);
        sum += sc[j];
    }
    sum = block_sum(sum, sh);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; ++j) acc += sc[j] * vc[((size_t) kvh * cap + (p0 + j) % cap) * D + i];
        out[(size_t) h * D + i] = acc / sum;
    }
}

/// ggml's CUDA GELU (the tanh form)
__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}
/// h[s][i] = gelu(g[s][i]) * u[s][i]; g at gu + s * gstride, u at g + uoff (the fused [gate | up] rows)
__global__ void k_geglu(const float* gu, size_t gstride, size_t uoff, float* h, int n, int sets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * sets) return;
    const int s = i / n, j = i % n;
    const float* g = gu + (size_t) s * gstride;
    h[i] = gelu(g[j]) * g[uoff + j];
}
__global__ void k_gelu_mul(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = gelu(g[i]) * u[i];
}
__global__ void k_scale_mul(float* x, float s, const float* w, int n) {   // x = x * s * w
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = x[i] * s * w[i];
}
__global__ void k_add2(const float* a, const float* b, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}
/// y = sum_s w[s] * ys[s] (w already carries the per-expert down scale)
__global__ void k_moe_sum(const float* ys, const float* w, int k, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.f;
    for (int s = 0; s < k; ++s) acc += w[s] * ys[(size_t) s * n + i];
    y[i] = acc;
}
/// x = (x1 + r) * scale[0]
__global__ void k_resid_scale(const float* x1, const float* r, const float* scale, float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = (x1[i] + r[i]) * scale[0];
}
__global__ void k_softcap(float* x, float cap, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

/// llama.cpp's GPU matmuls on quantized weights read the activations as q8_1 (per 32 values d = amax / 127,
/// q = round(x / d)); --act q8 (the default) rounds the same way.
__global__ void k_act_q8(const float* x, size_t stride, int n, float* out) {
    const int sel = blockIdx.y, blk = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, l = threadIdx.x % 32;
    if (blk * 32 >= n) return;
    const float v = x[(size_t) sel * stride + blk * 32 + l];
    __shared__ float am[kThreads];
    am[threadIdx.x] = fabsf(v);
    __syncthreads();
    const int base = threadIdx.x - l;
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, am[base + i]);
    const float d = amax / 127.0f;
    const float q = amax == 0.0f ? 0.0f : roundf(v / d);
    out[(size_t) sel * n + blk * 32 + l] = q * d;
}

// ------------------------------------------------------------------------------------------------ the model
struct Tensor {
    const uint8_t* d = nullptr;   // device (or the device-mapped address of pinned host memory)
    int type = -1;
    std::vector<int64_t> shape;
    size_t row_bytes = 0;
    bool host = false;
};

size_t row_bytes_of(int type, int64_t n) {
    int be = 0, bb = 0;
    if (!slender::block_geometry((uint32_t) type, be, bb)) return 0;
    return (size_t) (n / be) * (size_t) bb;
}

bool g_act_q8 = true;
bool g_native = false;
cudaStream_t g_st = nullptr;   // blocking: ordered with the null-stream launches here
void* g_q8 = nullptr;          // the experts' q8_1 input
void* g_escr = nullptr;        // native_expert_grouped scratch
unsigned long long* g_grp_ptr = nullptr;
int32_t *g_grp_start = nullptr, *g_n_groups = nullptr, *g_ent_dst = nullptr, *g_ent_tok = nullptr;
float* g_act_buf = nullptr;
constexpr size_t kActBuf = 1 << 16;

template <int T>
void gemv_t(const Tensor& w, size_t eb, const int* ids, int n_sel, const float* x, size_t x_stride, float* y) {
    const int n_in = (int) w.shape[0], n_out = (int) w.shape[1];
    k_gemv<T><<<dim3(n_out, n_sel), kThreads>>>(w.d, w.row_bytes, eb, ids, n_in, x, x_stride, y, n_out);
}

void gemv(const Tensor& w, const float* x, float* y, const int* ids = nullptr, int n_sel = 1, size_t x_stride = 0) {
    const size_t eb = w.shape.size() == 3 ? w.row_bytes * (size_t) w.shape[1] : 0;
    const bool quant = w.type != T_F32 && w.type != T_F16 && w.type != T_BF16;
    if (quant && g_act_q8) {
        const int n = (int) w.shape[0], sel = x_stride ? n_sel : 1;
        if ((size_t) n * sel > kActBuf) {
            std::fprintf(stderr, "g4ref: activation scratch too small\n");
            std::exit(1);
        }
        k_act_q8<<<dim3((n / 32 + kThreads / 32 - 1) / (kThreads / 32), sel), kThreads>>>(x, x_stride, n, g_act_buf);
        x = g_act_buf;
        x_stride = x_stride ? (size_t) n : 0;
    }
    switch (w.type) {
    case T_F32: gemv_t<T_F32>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_F16: gemv_t<T_F16>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_BF16: gemv_t<T_BF16>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_Q5_1: gemv_t<T_Q5_1>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_Q8_0: gemv_t<T_Q8_0>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_Q4_K: gemv_t<T_Q4_K>(w, eb, ids, n_sel, x, x_stride, y); break;
    case T_Q6_K: gemv_t<T_Q6_K>(w, eb, ids, n_sel, x, x_stride, y); break;
    default:
        std::fprintf(stderr, "g4ref: no kernel for ggml type %d (%s)\n", w.type, slender::ggml_type_name((uint32_t) w.type));
        std::exit(1);
    }
    CK(cudaGetLastError());
}

struct Model {
    int n_layers = 0, N = 0, n_head = 0, n_expert = 0, top_k = 0, n_ff = 0, n_ff_exp = 0, n_vocab = 0;
    int window = 0, hd_full = 0, hd_swa = 0, rot_full = 0, rot_swa = 0;
    float eps = 1e-6f, base_full = 1e6f, base_swa = 1e4f, softcap = 0.f;
    std::vector<int> n_kv;      // per layer
    std::vector<bool> swa;      // per layer
    std::map<std::string, Tensor> t;
    std::map<std::string, float*> f32;
    double gpu_gib = 0, host_gib = 0;
    // --experts native: per layer the blobs (device, or the device-mapped address of pinned host memory)
    std::vector<slender::kernels::NativeExpertLayout> nl;
    std::vector<const uint8_t*> blobs;
    std::vector<size_t> stride;
    int gpu_exp_layers = 0;

    const Tensor& W(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            std::fprintf(stderr, "g4ref: missing tensor %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    const Tensor* Wopt(const std::string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    const float* F(const std::string& n) const {
        auto it = f32.find(n);
        if (it == f32.end()) {
            std::fprintf(stderr, "g4ref: missing vector %s\n", n.c_str());
            std::exit(1);
        }
        return it->second;
    }
    int hd(int l) const { return swa[(size_t) l] ? hd_swa : hd_full; }
};

std::string L(int64_t l, const char* s) { return "blk." + std::to_string(l) + "." + s; }

/// The file's pages of [p, p + n) out of the working set after their copy (read-only mapping: nothing is written).
void trim(const uint8_t* p, size_t n) {
#if defined(_WIN32)
    const uintptr_t pg = 4096, a = ((uintptr_t) p + pg - 1) & ~(pg - 1), b = ((uintptr_t) p + n) & ~(pg - 1);
    if (b > a) (void) VirtualUnlock((LPVOID) a, (SIZE_T) (b - a));
#else
    (void) p;
    (void) n;
#endif
}

bool meta_arr(const slender::GgufFile& f, const std::string& k, int n, std::vector<int>& out) {
    const slender::MetaValue* v = f.get(k);
    if (!v) return false;
    out.assign((size_t) n, 0);
    if (v->type == slender::MetaType::ARRAY) {
        if ((int) v->items.size() < n) return false;
        for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->items[(size_t) i].u;
    } else
        for (int i = 0; i < n; ++i) out[(size_t) i] = (int) v->u;
    return true;
}

struct State {
    int ctx = 4096, pos = 0;
    float *x, *x1, *h, *q, *k, *v, *att, *y, *dg, *du, *dh, *dy, *rt, *rl, *he, *egu, *eh, *ey, *my, *wts, *logits;
    int* ids;
    std::vector<float*> kc, vc;
    std::vector<int> cap;
};

float* dalloc(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}

bool load(const std::string& path, Model& m, State& s, int force_gpu_layers, double host_cap_gib, size_t reserve,
          std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const slender::GgufModel gm = slender::GgufModel::open(path);
    const slender::GgufFile& meta = gm.meta();
    const slender::MetaValue* arch = meta.get("general.architecture");
    if (!arch || arch->s != "gemma4") {
        err = "this reference path is for Gemma 4 (gemma4) files only";
        return false;
    }
    const std::string p = "gemma4.";
    auto num = [&](const char* k, double dflt) {
        const slender::MetaValue* v = meta.get(p + k);
        return v && v->is_num() ? v->num() : dflt;
    };
    m.n_layers = (int) num("block_count", 0);
    m.N = (int) num("embedding_length", 0);
    m.n_head = (int) num("attention.head_count", 0);
    m.n_expert = (int) num("expert_count", 0);
    m.top_k = (int) num("expert_used_count", 0);
    m.n_ff = (int) num("feed_forward_length", 0);
    m.n_ff_exp = (int) num("expert_feed_forward_length", 0);
    m.window = (int) num("attention.sliding_window", 0);
    m.hd_full = (int) num("attention.key_length", 0);
    m.hd_swa = (int) num("attention.key_length_swa", 0);
    m.rot_full = (int) num("rope.dimension_count", m.hd_full);
    m.rot_swa = (int) num("rope.dimension_count_swa", m.hd_swa);
    m.base_full = (float) num("rope.freq_base", 1e6);
    m.base_swa = (float) num("rope.freq_base_swa", 1e4);
    m.eps = (float) num("attention.layer_norm_rms_epsilon", 1e-6);
    m.softcap = (float) num("final_logit_softcapping", 0);
    if (num("embedding_length_per_layer_input", 0) != 0 || num("attention.shared_kv_layers", 0) != 0) {
        err = "per-layer embeddings / shared-KV layers (the E2B / E4B models) are not in this path";
        return false;
    }
    if (const slender::MetaValue* v = meta.get("tokenizer.ggml.tokens")) m.n_vocab = (int) v->count;
    std::vector<int> pat;
    if (!meta_arr(meta, p + "attention.head_count_kv", m.n_layers, m.n_kv) ||
        !meta_arr(meta, p + "attention.sliding_window_pattern", m.n_layers, pat)) {
        err = "missing attention.head_count_kv / sliding_window_pattern";
        return false;
    }
    m.swa.assign((size_t) m.n_layers, false);
    for (int l = 0; l < m.n_layers; ++l) m.swa[(size_t) l] = pat[(size_t) l] != 0;
    if (m.n_layers <= 0 || m.N % 256 || m.hd_full > 512 || m.hd_swa > 512 || m.top_k > 16 || m.n_vocab <= 0) {
        err = "a geometry this path does not take";
        return false;
    }

    // pass 1: everything but the routed experts, on the GPU
    uint64_t bytes = 0;
    auto is_exp = [](const slender::TensorInfo& ti) { return ti.shape.size() == 3; };
    for (size_t sh = 0; sh < gm.size(); ++sh) {
        const slender::GgufFile& f = gm.shard(sh);
        for (const slender::TensorInfo& ti : f.tensors()) {
            if (is_exp(ti)) continue;
            const uint64_t nb = slender::tensor_payload_bytes(ti);
            const uint8_t* src = f.tensor_data(ti);
            if (ti.shape.size() == 1) {
                if (ti.type != T_F32) {
                    err = ti.name + ": a 1-D tensor of type " + ti.type_name();
                    return false;
                }
                float* d = nullptr;
                CK(cudaMalloc(&d, nb));
                CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                m.f32[ti.name] = d;
            } else {
                Tensor w;
                w.type = (int) ti.type;
                for (uint64_t d : ti.shape) w.shape.push_back((int64_t) d);
                w.row_bytes = row_bytes_of(w.type, w.shape[0]);
                uint8_t* d = nullptr;
                CK(cudaMalloc(&d, nb));
                CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
                w.d = d;
                m.t[ti.name] = w;
            }
            trim(src, nb);
            bytes += nb;
        }
    }

    // the state (KV cache: sliding layers keep `window` cells, a ring; global layers `ctx`), before the experts
    const int N = m.N, K = m.top_k, HDQ = m.n_head * std::max(m.hd_full, m.hd_swa);
    s.x = dalloc(N); s.x1 = dalloc(N); s.h = dalloc(N); s.y = dalloc(N);
    s.q = dalloc(HDQ); s.k = dalloc(HDQ); s.v = dalloc(HDQ); s.att = dalloc(HDQ);
    s.dg = dalloc(m.n_ff); s.du = dalloc(m.n_ff); s.dh = dalloc(m.n_ff); s.dy = dalloc(N);
    s.rt = dalloc(N); s.rl = dalloc(m.n_expert); s.he = dalloc(N);
    s.egu = dalloc((size_t) K * 2 * m.n_ff_exp); s.eh = dalloc((size_t) K * m.n_ff_exp); s.ey = dalloc((size_t) K * N);
    s.my = dalloc(N); s.wts = dalloc(K); s.logits = dalloc(m.n_vocab);
    CK(cudaMalloc(&s.ids, 16 * sizeof(int)));
    g_act_buf = dalloc(kActBuf);
    if (g_native) {
        CK(cudaStreamCreate(&g_st));
        CK(cudaMalloc(&g_q8, slender::kernels::native_q8_1_bytes(m.N, 1)));
        CK(cudaMalloc(&g_escr, slender::kernels::native_expert_scratch_bytes(16, m.n_ff_exp)));
        CK(cudaMalloc(&g_grp_ptr, 16 * sizeof(unsigned long long)));
        CK(cudaMalloc(&g_grp_start, 17 * sizeof(int32_t)));
        CK(cudaMalloc(&g_n_groups, sizeof(int32_t)));
        CK(cudaMalloc(&g_ent_dst, 16 * sizeof(int32_t)));
        CK(cudaMalloc(&g_ent_tok, 16 * sizeof(int32_t)));
        std::vector<int32_t> gs(17), dst(16), tok(16, 0);
        for (int i = 0; i < 17; ++i) gs[(size_t) i] = i;
        for (int i = 0; i < 16; ++i) dst[(size_t) i] = i;
        const int32_t ng = m.top_k;
        CK(cudaMemcpy(g_grp_start, gs.data(), 17 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g_ent_dst, dst.data(), 16 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g_ent_tok, tok.data(), 16 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g_n_groups, &ng, 4, cudaMemcpyHostToDevice));
    }
    for (int l = 0; l < m.n_layers; ++l) {
        const int cap = m.swa[(size_t) l] ? std::min(s.ctx, m.window) : s.ctx;
        s.cap.push_back(cap);
        s.kc.push_back(dalloc((size_t) m.n_kv[(size_t) l] * cap * m.hd(l)));
        s.vc.push_back(dalloc((size_t) m.n_kv[(size_t) l] * cap * m.hd(l)));
    }

    // pass 2: the routed experts, layer by layer: VRAM while `reserve` bytes stay free (or the first
    // --gpu-exp-layers layers), then pinned host memory up to --host-cap
    for (int l = 0; l < m.n_layers; ++l) {
        std::vector<std::pair<const slender::TensorInfo*, size_t>> ex;
        uint64_t lb = 0;
        for (size_t sh = 0; sh < gm.size(); ++sh)
            for (const slender::TensorInfo& ti : gm.shard(sh).tensors())
                if (is_exp(ti) && ti.name.rfind(L(l, ""), 0) == 0) {
                    ex.emplace_back(&ti, sh);
                    lb += slender::tensor_payload_bytes(ti);
                }
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const bool gpu = force_gpu_layers >= 0 ? l < force_gpu_layers : fr > lb + reserve;
        if (!gpu && m.host_gib + (double) lb / (1 << 30) > host_cap_gib) {
            char b[256];
            std::snprintf(b, sizeof b, "layer %d's experts would take the pinned host copy past --host-cap %.1f GiB", l,
                          host_cap_gib);
            err = b;
            return false;
        }
        if (g_native) {
            const slender::TensorInfo *tgu = nullptr, *tdn = nullptr;
            size_t sgu = 0, sdn = 0;
            for (const auto& [ti, sh] : ex) {
                if (ti->name == L(l, "ffn_gate_up_exps.weight")) { tgu = ti; sgu = sh; }
                if (ti->name == L(l, "ffn_down_exps.weight")) { tdn = ti; sdn = sh; }
            }
            if (!tgu || !tdn) {
                err = L(l, "ffn_gate_up_exps / ffn_down_exps missing");
                return false;
            }
            namespace K = slender::kernels;
            if (!K::native_expert_supported((int) tgu->type, (int) tdn->type, m.N, m.n_ff_exp)) {
                err = L(l, "experts: ") + tgu->type_name() + " / " + tdn->type_name() + " not in the native kernels";
                return false;
            }
            K::NativeExpertLayout el = K::native_expert_layout((int) tgu->type, (int) tdn->type, m.N, m.n_ff_exp);
            el.act = 1;
            int be = 0, bg = 0, bd = 0;
            slender::block_geometry(tgu->type, be, bg);
            slender::block_geometry(tdn->type, be, bd);
            size_t al = 16;
            for (size_t b : {(size_t) bg, (size_t) bd}) {
                size_t x = al, y = b;
                while (y) { const size_t t = x % y; x = y; y = t; }
                al = al / x * b;
            }
            const size_t st = (el.bytes + al - 1) / al * al, total = st * (size_t) m.n_expert + 4096;
            const size_t gub = el.down_off, dnb = el.bytes - el.down_off;
            const uint8_t* src_gu = gm.shard(sgu).tensor_data(*tgu);
            const uint8_t* src_dn = gm.shard(sdn).tensor_data(*tdn);
            std::vector<uint8_t> blob(total, 0);
            for (int e = 0; e < m.n_expert; ++e) {
                std::memcpy(blob.data() + (size_t) e * st, src_gu + (size_t) e * gub, gub);
                std::memcpy(blob.data() + (size_t) e * st + el.down_off, src_dn + (size_t) e * dnb, dnb);
            }
            trim(src_gu, gub * (size_t) m.n_expert);
            trim(src_dn, dnb * (size_t) m.n_expert);
            uint8_t* d = nullptr;
            if (gpu) {
                CK(cudaMalloc(&d, total));
                CK(cudaMemcpy(d, blob.data(), total, cudaMemcpyHostToDevice));
            } else {
                uint8_t* hp = nullptr;
                CK(cudaHostAlloc((void**) &hp, total, cudaHostAllocMapped));
                std::memcpy(hp, blob.data(), total);
                CK(cudaHostGetDevicePointer((void**) &d, hp, 0));
            }
            m.nl.push_back(el);
            m.blobs.push_back(d);
            m.stride.push_back(st);
            if (gpu) {
                ++m.gpu_exp_layers;
                bytes += total;
            } else
                m.host_gib += (double) total / (1 << 30);
            continue;
        }
        for (const auto& [ti, sh] : ex) {
            const uint64_t nb = slender::tensor_payload_bytes(*ti);
            const uint8_t* src = gm.shard(sh).tensor_data(*ti);
            Tensor w;
            w.type = (int) ti->type;
            for (uint64_t d : ti->shape) w.shape.push_back((int64_t) d);
            w.row_bytes = row_bytes_of(w.type, w.shape[0]);
            w.host = !gpu;
            uint8_t* d = nullptr;
            if (gpu) {
                CK(cudaMalloc(&d, nb));
                CK(cudaMemcpy(d, src, nb, cudaMemcpyHostToDevice));
            } else {
                uint8_t* hp = nullptr;
                CK(cudaHostAlloc((void**) &hp, nb, cudaHostAllocMapped));
                std::memcpy(hp, src, nb);
                CK(cudaHostGetDevicePointer((void**) &d, hp, 0));
            }
            trim(src, nb);
            w.d = d;
            m.t[ti->name] = w;
        }
        if (gpu) {
            ++m.gpu_exp_layers;
            bytes += lb;
        } else
            m.host_gib += (double) lb / (1 << 30);
    }
    m.gpu_gib = (double) bytes / (1 << 30);
    std::fprintf(stderr, "g4ref: %s: %d layers, %.2f GiB of weights on the GPU (experts of %d layers), %.2f GiB of "
                 "experts in pinned host memory, %.1f s\n", path.c_str(), m.n_layers, m.gpu_gib, m.gpu_exp_layers,
                 m.host_gib, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void embed(const Model& m, State& s, int tok) {
    const Tensor& e = m.W("token_embd.weight");
    const float sc = sqrtf((float) m.N);
    switch (e.type) {
    case T_Q8_0: k_row<T_Q8_0><<<4, 128>>>(e.d, e.row_bytes, tok, m.N, sc, s.x); break;
    case T_Q6_K: k_row<T_Q6_K><<<4, 128>>>(e.d, e.row_bytes, tok, m.N, sc, s.x); break;
    case T_Q4_K: k_row<T_Q4_K><<<4, 128>>>(e.d, e.row_bytes, tok, m.N, sc, s.x); break;
    case T_BF16: k_row<T_BF16><<<4, 128>>>(e.d, e.row_bytes, tok, m.N, sc, s.x); break;
    case T_F16: k_row<T_F16><<<4, 128>>>(e.d, e.row_bytes, tok, m.N, sc, s.x); break;
    default:
        std::fprintf(stderr, "g4ref: token_embd type %d has no row reader\n", e.type);
        std::exit(1);
    }
    CK(cudaGetLastError());
}

void forward(const Model& m, State& s, int tok, float* layers) {
    const int N = m.N, K = m.top_k, B = 256, FE = m.n_ff_exp;
    auto blocks = [&](int n) { return (n + B - 1) / B; };
    embed(m, s, tok);
    for (int l = 0; l < m.n_layers; ++l) {
        const bool sw = m.swa[(size_t) l];
        const int H = m.n_head, HKV = m.n_kv[(size_t) l], D = m.hd(l), nrot = sw ? m.rot_swa : m.rot_full;
        const float base = sw ? m.base_swa : m.base_full;
        const float* ff = sw ? nullptr : m.F("rope_freqs.weight");
        // attention
        k_rms<<<1, kThreads>>>(s.x, m.F(L(l, "attn_norm.weight")), s.h, N, m.eps);
        gemv(m.W(L(l, "attn_q.weight")), s.h, s.q);
        gemv(m.W(L(l, "attn_k.weight")), s.h, s.k);
        if (const Tensor* wv = m.Wopt(L(l, "attn_v.weight"))) gemv(*wv, s.h, s.v);
        else CK(cudaMemcpy(s.v, s.k, (size_t) HKV * D * 4, cudaMemcpyDeviceToDevice));   // V = K (before its norm)
        k_rms<<<H, kThreads>>>(s.q, m.F(L(l, "attn_q_norm.weight")), s.q, D, m.eps);
        k_rms<<<HKV, kThreads>>>(s.k, m.F(L(l, "attn_k_norm.weight")), s.k, D, m.eps);
        k_rms<<<HKV, kThreads>>>(s.v, nullptr, s.v, D, m.eps);
        k_rope<<<H, kThreads>>>(s.q, D, nrot, s.pos, base, ff);
        k_rope<<<HKV, kThreads>>>(s.k, D, nrot, s.pos, base, ff);
        const int cap = s.cap[(size_t) l];
        k_store<<<HKV, kThreads>>>(s.k, s.v, s.kc[(size_t) l], s.vc[(size_t) l], D, cap, s.pos % cap);
        const int p0 = sw ? std::max(0, s.pos - m.window + 1) : 0, n = s.pos - p0 + 1;
        k_attn<<<H, kThreads, (size_t) n * sizeof(float)>>>(s.q, s.kc[(size_t) l], s.vc[(size_t) l], s.att, H, HKV, D, p0,
                                                             n, cap, 1.0f);
        gemv(m.W(L(l, "attn_output.weight")), s.att, s.y);
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_attention_norm.weight")), s.y, N, m.eps);
        k_add2<<<blocks(N), B>>>(s.x, s.y, s.x1, N);
        // dense FFN
        k_rms<<<1, kThreads>>>(s.x1, m.F(L(l, "ffn_norm.weight")), s.h, N, m.eps);
        gemv(m.W(L(l, "ffn_gate.weight")), s.h, s.dg);
        gemv(m.W(L(l, "ffn_up.weight")), s.h, s.du);
        k_gelu_mul<<<blocks(m.n_ff), B>>>(s.dg, s.du, s.dh, m.n_ff);
        gemv(m.W(L(l, "ffn_down.weight")), s.dh, s.dy);
        k_rms<<<1, kThreads>>>(s.dy, m.F(L(l, "post_ffw_norm_1.weight")), s.dy, N, m.eps);
        // router (host side: exact and simple)
        k_rms<<<1, kThreads>>>(s.x1, nullptr, s.rt, N, m.eps);
        k_scale_mul<<<blocks(N), B>>>(s.rt, 1.0f / sqrtf((float) N), m.F(L(l, "ffn_gate_inp.scale")), N);
        gemv(m.W(L(l, "ffn_gate_inp.weight")), s.rt, s.rl);
        std::vector<float> r((size_t) m.n_expert), dsc((size_t) m.n_expert);
        CK(cudaMemcpy(r.data(), s.rl, r.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dsc.data(), m.F(L(l, "ffn_down_exps.scale")), dsc.size() * 4, cudaMemcpyDeviceToHost));
        const float mx = *std::max_element(r.begin(), r.end());
        double sum = 0;
        for (float& v : r) sum += (v = std::exp(v - mx));
        for (float& v : r) v = (float) (v / sum);
        std::vector<int> idx((size_t) m.n_expert);
        for (int i = 0; i < (int) idx.size(); ++i) idx[(size_t) i] = i;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](int a, int b) { return r[(size_t) a] > r[(size_t) b] || (r[(size_t) a] == r[(size_t) b] && a < b); });
        std::vector<float> w((size_t) K);
        float ws = 0;
        for (int i = 0; i < K; ++i) ws += (w[(size_t) i] = r[(size_t) idx[(size_t) i]]);
        for (int i = 0; i < K; ++i) w[(size_t) i] = w[(size_t) i] / ws * dsc[(size_t) idx[(size_t) i]];
        CK(cudaMemcpy(s.ids, idx.data(), K * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(s.wts, w.data(), K * 4, cudaMemcpyHostToDevice));
        // routed experts
        k_rms<<<1, kThreads>>>(s.x1, m.F(L(l, "pre_ffw_norm_2.weight")), s.he, N, m.eps);
        if (g_native) {
            namespace KN = slender::kernels;
            std::vector<unsigned long long> gp((size_t) K);
            for (int i = 0; i < K; ++i)
                gp[(size_t) i] = (unsigned long long) (m.blobs[(size_t) l] + (size_t) idx[(size_t) i] * m.stride[(size_t) l]);
            CK(cudaMemcpy(g_grp_ptr, gp.data(), (size_t) K * 8, cudaMemcpyHostToDevice));
            KN::native_quantize_q8_1(s.he, g_q8, N, 1, g_st);
            KN::native_expert_grouped(m.nl[(size_t) l], g_grp_ptr, g_grp_start, g_n_groups, g_ent_dst, g_ent_tok, K, K,
                                      g_q8, g_escr, s.ey, g_st);
            CK(cudaGetLastError());
        } else {
            gemv(m.W(L(l, "ffn_gate_up_exps.weight")), s.he, s.egu, s.ids, K, 0);
            k_geglu<<<blocks(K * FE), B>>>(s.egu, (size_t) 2 * FE, (size_t) FE, s.eh, FE, K);
            gemv(m.W(L(l, "ffn_down_exps.weight")), s.eh, s.ey, s.ids, K, (size_t) FE);
        }
        k_moe_sum<<<blocks(N), B>>>(s.ey, s.wts, K, s.my, N);
        k_rms<<<1, kThreads>>>(s.my, m.F(L(l, "post_ffw_norm_2.weight")), s.my, N, m.eps);
        // combine
        k_add2<<<blocks(N), B>>>(s.dy, s.my, s.y, N);
        k_rms<<<1, kThreads>>>(s.y, m.F(L(l, "post_ffw_norm.weight")), s.y, N, m.eps);
        k_resid_scale<<<blocks(N), B>>>(s.x1, s.y, m.F(L(l, "layer_output_scale.weight")), s.x, N);
        CK(cudaGetLastError());
        if (layers) CK(cudaMemcpy(layers + (size_t) l * N, s.x, (size_t) N * 4, cudaMemcpyDeviceToHost));
    }
    k_rms<<<1, kThreads>>>(s.x, m.F("output_norm.weight"), s.h, N, m.eps);
    const Tensor* head = m.Wopt("output.weight");
    gemv(head ? *head : m.W("token_embd.weight"), s.h, s.logits);
    if (m.softcap > 0) k_softcap<<<blocks(m.n_vocab), B>>>(s.logits, m.softcap, m.n_vocab);
    CK(cudaDeviceSynchronize());
    ++s.pos;
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r')) ++i;
        if (i >= s.size()) break;
        v.push_back(std::atoi(s.c_str() + i));
        while (i < s.size() && s[i] != ',' && s[i] != ' ' && s[i] != '\n') ++i;
    }
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, tokens, dump_layers, dump_logits, force, dump_full;
    // reserve 1 GiB: at 512 MiB (15 expert layers in VRAM, 11.9 of 12 GB used with the desktop's share) the driver
    // moved GPU memory to system RAM and decode fell from 11 to 0.3 tok/s (MM2a p5, 2026-11-17)
    int n_gen = 32, ctx = 4096, gpu_layers = -1, reserve_mib = 1024;
    double host_cap = 7.5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "g4ref: %s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--tokens-file") {
            FILE* f = std::fopen(next().c_str(), "rb");
            if (!f) { std::fprintf(stderr, "g4ref: cannot read the tokens file\n"); return 2; }
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) tokens.append(buf, n);
            std::fclose(f);
        } else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--dump-layers") dump_layers = next();
        else if (a == "--dump-logits") dump_logits = next();
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--gpu-exp-layers") gpu_layers = std::atoi(next().c_str());
        else if (a == "--host-cap") host_cap = std::atof(next().c_str());
        else if (a == "--reserve-mib") reserve_mib = std::atoi(next().c_str());
        else if (a == "--experts") {
            const std::string v = next();
            if (v != "plain" && v != "native") { std::fprintf(stderr, "g4ref: --experts plain or native\n"); return 2; }
            g_native = v == "native";
        }
        else if (a == "--act") {
            const std::string v = next();
            if (v != "q8" && v != "f32") { std::fprintf(stderr, "g4ref: --act q8 or f32\n"); return 2; }
            g_act_q8 = v == "q8";
        } else {
            std::fprintf(stderr, "usage: slender-g4ref --model GGUF --tokens ID,ID,... | --tokens-file F [--n 32] [--ctx 4096] "
                                 "[--dump-layers F] [--dump-logits F] [--force IDS] [--dump-full-logits F] [--act q8|f32] "
                                 "[--gpu-exp-layers N] [--host-cap GIB] [--reserve-mib M]\n");
            return 2;
        }
    }
    const std::vector<int> prompt = parse_ids(tokens);
    const std::vector<int> forced = parse_ids(force);
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    if (model.empty() || prompt.empty()) {
        std::fprintf(stderr, "g4ref: --model and --tokens are required\n");
        return 2;
    }
    Model m;
    State s;
    s.ctx = ctx;
    std::string err;
    try {
        if (!load(model, m, s, gpu_layers, host_cap, (size_t) reserve_mib << 20, err)) {
            std::fprintf(stderr, "g4ref: %s\n", err.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "g4ref: %s\n", e.what());
        return 1;
    }
    const int N = m.N, NL = m.n_layers, V = m.n_vocab;
    FILE* fl = dump_layers.empty() ? nullptr : std::fopen(dump_layers.c_str(), "wb");
    FILE* fg = dump_logits.empty() ? nullptr : std::fopen(dump_logits.c_str(), "wb");
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> layers((size_t) NL * N), logits((size_t) V);
    const auto t0 = std::chrono::steady_clock::now();
    int next = -1;
    std::vector<int> gen;
    const int total = (int) prompt.size() + n_gen - 1;
    if (total > ctx) {
        std::fprintf(stderr, "g4ref: %d positions do not fit --ctx %d\n", total, ctx);
        return 2;
    }
    for (int i = 0; i < total; ++i) {
        const int tok = i < (int) prompt.size() ? prompt[(size_t) i] : next;
        forward(m, s, tok, fl ? layers.data() : nullptr);
        if (fl) std::fwrite(layers.data(), 4, layers.size(), fl);
        if (i + 1 >= (int) prompt.size()) {
            CK(cudaMemcpy(logits.data(), s.logits, (size_t) V * 4, cudaMemcpyDeviceToHost));
            int a = 0, b = -1;
            for (int j = 1; j < V; ++j)
                if (logits[(size_t) j] > logits[(size_t) a]) a = j;
            for (int j = 0; j < V; ++j)
                if (j != a && (b < 0 || logits[(size_t) j] > logits[(size_t) b])) b = j;
            next = gen.size() < forced.size() ? forced[gen.size()] : a;
            gen.push_back(a);
            if (ff) std::fwrite(logits.data(), 4, logits.size(), ff);
            if (fg) {
                const float rec[4] = {(float) a, logits[(size_t) a], (float) b, logits[(size_t) b]};
                std::fwrite(rec, 4, 4, fg);
            }
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (fl) std::fclose(fl);
    if (fg) std::fclose(fg);
    if (ff) std::fclose(ff);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "g4ref: %zu prompt + %zu generated positions in %.2f s (%.2f tok/s, one token at a time)\n",
                 prompt.size(), gen.size(), sec, (double) total / sec);
    return 0;
}

// src/models/gemma4/g4_glue.cu - Gemma 4 26B-A4B: the arithmetic that is not attention (MM2b-3, G1a).
//
// Every kernel here is a port of the one src/gemma4/g4ref.cu used for the same job, with the same thread mapping and
// the same summation order, because G1a's E2 gate is "the logits are g4ref's to the last bit".  That is why the
// dequantizer walks 32 values at a time exactly as ggml-quants.c does, why the GEMV keeps one 128-thread block per
// output row with a shared-memory tree sum, and why the activation rounding to q8_1 (llama.cpp's quantized matmul
// input) is a kernel of its own with the same `amax / 127` rule.
//
// Ported: the token embedding row gather, RMS norm, the quantized GEMV (F32/F16/BF16/Q5_1/Q8_0/Q4_K/Q6_K, with the
// optional expert selection), the tanh-GELU pack, the fused gate/up GeGLU, the router scaling, the residual add, the
// MoE weighted sum, the layer-output scale and the logit softcap.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "g4_kernels.hpp"

namespace slender::models::gemma4::gpu {

#define G4CK(x)                                                                                                        \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "slenderengine: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr int kThreads = 128;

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
    if constexpr (T == 0) {   // F32
        const float* r = (const float*) row + 32 * c;
        for (int l = 0; l < 32; ++l) out[l] = r[l];
    } else if constexpr (T == 1) {   // F16
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = h2f(ld16(r + 2 * l));
    } else if constexpr (T == 30) {   // BF16
        const uint8_t* r = row + 64 * c;
        for (int l = 0; l < 32; ++l) out[l] = __uint_as_float((uint32_t) ld16(r + 2 * l) << 16);
    } else if constexpr (T == 8) {   // Q8_0
        const uint8_t* b = row + 34 * c;
        const float d = h2f(ld16(b));
        const int8_t* q = (const int8_t*) (b + 2);
        for (int l = 0; l < 32; ++l) out[l] = d * (float) q[l];
    } else if constexpr (T == 7) {   // Q5_1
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
    } else if constexpr (T == 12) {   // Q4_K
        const uint8_t* b = row + 144 * (c >> 3);
        const int j = c & 7;
        const float d = h2f(ld16(b)), dmin = h2f(ld16(b + 2));
        int sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const float d1 = d * (float) sc, m1 = dmin * (float) m;
        const uint8_t* qs = b + 16 + 32 * (j >> 1);
        for (int l = 0; l < 32; ++l) out[l] = d1 * (float) ((j & 1) ? (qs[l] >> 4) : (qs[l] & 0xF)) - m1;
    } else if constexpr (T == 14) {   // Q6_K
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

__global__ void k_gelu_mul(const float* g, const float* u, float* h, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) h[i] = gelu_tanh(g[i]) * u[i];
}

/// h[s][i] = gelu(g[s][i]) * u[s][i]; g at gu + s*gstride, u at g + uoff (the fused [gate | up] rows).
__global__ void k_geglu(const float* gu, size_t gstride, size_t uoff, float* h, int n, int sets) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * sets) return;
    const int s = i / n, j = i % n;
    const float* g = gu + (size_t) s * gstride;
    h[i] = gelu_tanh(g[j]) * g[uoff + j];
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

__global__ void k_row_bp422(const uint8_t* __restrict__ w, int n_in, int n_out, int tok, float scale,
                            float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_in) return;
    const int nb = n_in >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) tok * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[i] = __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

}  // namespace

void rms(const float* x, const float* w, float* y, int n, int groups, float eps) {
    k_rms<<<groups, kThreads>>>(x, w, y, n, eps);
    G4CK(cudaGetLastError());
}

void embed_row(const W& w, int tok, float scale, float* out) {
    switch (w.type) {
    case 8: k_row<8><<<4, 128>>>(w.d, w.row_bytes, tok, w.n_in, scale, out); break;
    case 14: k_row<14><<<4, 128>>>(w.d, w.row_bytes, tok, w.n_in, scale, out); break;
    case 12: k_row<12><<<4, 128>>>(w.d, w.row_bytes, tok, w.n_in, scale, out); break;
    case 30: k_row<30><<<4, 128>>>(w.d, w.row_bytes, tok, w.n_in, scale, out); break;
    case 1: k_row<1><<<4, 128>>>(w.d, w.row_bytes, tok, w.n_in, scale, out); break;
    case T_Q8_0_BP422: k_row_bp422<<<(unsigned) ((w.n_in + 255) / 256), 256>>>(w.d, w.n_in, w.n_out, tok, scale, out); break;
    default: std::fprintf(stderr, "slenderengine: token_embd type %d has no row reader\n", w.type); std::exit(1);
    }
    G4CK(cudaGetLastError());
}

void gemv(const W& w, const float* x, float* y, const int* ids, int n_sel, size_t x_stride, bool act_q8, float* act_buf,
          size_t act_cap) {
    const size_t eb = w.expert_bytes;
    const bool quant = w.type != 0 && w.type != 1 && w.type != 30;
    if (quant && act_q8) {
        const int n = w.n_in, sel = x_stride ? n_sel : 1;
        if ((size_t) n * (size_t) sel > act_cap) {
            std::fprintf(stderr, "slenderengine: activation scratch too small (%zu x %d > %zu)\n", (size_t) n, sel, act_cap);
            std::exit(1);
        }
        k_act_q8<<<dim3((n / 32 + kThreads / 32 - 1) / (kThreads / 32), sel), kThreads>>>(x, x_stride, n, act_buf);
        x = act_buf;
        x_stride = x_stride ? (size_t) n : 0;
    }
    const dim3 grid((unsigned) w.n_out, (unsigned) n_sel);
    switch (w.type) {
    case 0: k_gemv<0><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 1: k_gemv<1><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 30: k_gemv<30><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 7: k_gemv<7><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 8: k_gemv<8><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 12: k_gemv<12><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    case 14: k_gemv<14><<<grid, kThreads>>>(w.d, w.row_bytes, eb, ids, w.n_in, x, x_stride, y, w.n_out); break;
    default:
        std::fprintf(stderr, "slenderengine: no GEMV for ggml type %d\n", w.type);
        std::exit(1);
    }
    G4CK(cudaGetLastError());
}

void gelu_mul(const float* g, const float* u, float* h, int n) {
    k_gelu_mul<<<(n + 255) / 256, 256>>>(g, u, h, n);
    G4CK(cudaGetLastError());
}

void geglu(const float* gu, size_t gstride, size_t uoff, float* h, int n, int sets) {
    k_geglu<<<(n * sets + 255) / 256, 256>>>(gu, gstride, uoff, h, n, sets);
    G4CK(cudaGetLastError());
}

void scale_mul(float* x, float s, const float* w, int n) {
    k_scale_mul<<<(n + 255) / 256, 256>>>(x, s, w, n);
    G4CK(cudaGetLastError());
}

void add2(const float* a, const float* b, float* y, int n) {
    k_add2<<<(n + 255) / 256, 256>>>(a, b, y, n);
    G4CK(cudaGetLastError());
}

void moe_sum(const float* ys, const float* w, int k, float* y, int n) {
    k_moe_sum<<<(n + 255) / 256, 256>>>(ys, w, k, y, n);
    G4CK(cudaGetLastError());
}

void resid_scale(const float* x1, const float* r, const float* scale, float* x, int n) {
    k_resid_scale<<<(n + 255) / 256, 256>>>(x1, r, scale, x, n);
    G4CK(cudaGetLastError());
}

void softcap(float* x, float cap, int n) {
    k_softcap<<<(n + 255) / 256, 256>>>(x, cap, n);
    G4CK(cudaGetLastError());
}

__global__ void k_row_bp422(const uint8_t* __restrict__ w, int n_in, int n_out, int tok, float scale,
                            float* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n_in) return;
    const int nb = n_in >> 5;
    const int blk = i >> 5;
    const int l = i & 31;
    const int sub = l >> 2;
    const int j = l & 3;
    const size_t total_blk = (size_t) n_out * (size_t) nb;
    const size_t rb = (size_t) tok * (size_t) nb + (size_t) blk;
    const uint8_t* p0 = w + rb * 26u;
    const uint16_t d_u16 = *reinterpret_cast<const uint16_t*>(p0);
    const uint16_t hi = *reinterpret_cast<const uint16_t*>(p0 + 2 + sub * 2);
    const uint8_t mid = p0[18 + sub];
    const uint8_t lo = (w + total_blk * 26u)[rb * 8u + (size_t) sub];
    const uint8_t q_u8 = (uint8_t) ((((hi >> (4 * j)) & 0xFu) << 4) | (((mid >> (2 * j)) & 0x3u) << 2) |
                                    ((lo >> (2 * j)) & 0x3u));
    out[i] = __half2float(__ushort_as_half(d_u16)) * (float) (int8_t) q_u8 * scale;
}

}  // namespace slender::models::gemma4::gpu

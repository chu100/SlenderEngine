// src/models/nemochonk/nc_kernels.cu - plain, deterministic Day-0 CUDA kernels for the NemoChonk forward.
//
// Every kernel is a straightforward one-output-per-thread (or one-block-per-row) loop in FP32 with the exact
// bit-level quant/dequant helpers shared with the PyTorch reference: none of these are fused or tuned; parity first.
#include "nc_kernels.hpp"

#include <cmath>
#include <cstdint>
#include <string>

#include <cuda_runtime.h>

#include "slender/kernels/code_strips.hpp"
#include "slender/kernels/code_strips_cuda.hpp"

namespace slender::nemochonk {
namespace {

inline cudaStream_t to_stream(void* s) { return static_cast<cudaStream_t>(s); }

bool check_cuda(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("NEMOCHONK CUDA ") + what + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__device__ __constant__ float kE2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                          -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

__device__ __forceinline__ float e2m1_to_f32(uint8_t code) { return kE2M1[code & 0x0Fu]; }

__device__ __forceinline__ float e8m0_to_f32(uint8_t b) {
    const uint32_t bits = (b == 0) ? 0x00400000u : ((uint32_t) b << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t code) {
    const int sign = (code >> 7) & 1;
    const int exp = (code >> 3) & 0x0F;
    const int mant = code & 0x07;
    if (exp == 15 && mant == 7) return nanf("");
    float v;
    if (exp == 0) {
        v = ldexpf((float) mant, -9);
    } else {
        v = ldexpf(1.0f + (float) mant / 8.0f, exp - 7);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ int round_even_d(double v) {
    const double f = floor(v);
    const double frac = v - f;
    if (frac > 0.5) return (int) f + 1;
    if (frac < 0.5) return (int) f;
    return ((int) f & 1) ? (int) f + 1 : (int) f;
}

// Mirror of the host float_to_e4m3fn in nc_weights.cpp (RN-even, saturate +-448, NaN -> 0x7F).
__device__ __forceinline__ uint8_t f32_to_e4m3(float value) {
    if (isnan(value)) return 0x7F;
    const uint8_t sign = signbit(value) ? 0x80u : 0x00u;
    double a = fabs((double) value);
    if (a > 448.0) a = 448.0;
    if (a == 0.0) return sign;
    if (a < ldexp(1.0, -6)) {
        const int m = round_even_d(a * 512.0);
        if (m >= 8) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | (uint8_t) m);
    }
    int e = 0;
    frexp(a, &e);
    --e;   // e = ilogb(a)
    const double scaled = ldexp(a, 3 - e);
    int m = round_even_d(scaled);
    if (m == 16) {
        m = 8;
        ++e;
    }
    int exp_field = e + 7;
    int mant = m - 8;
    if (exp_field < 0) {
        exp_field = 0;
        mant = 0;
    }
    if (exp_field >= 15 && (exp_field > 15 || mant > 6)) return (uint8_t) (sign | 0x7Eu);
    return (uint8_t) (sign | (uint8_t) ((exp_field << 3) | mant));
}

// ceil_pow2(max(amax, floor) / 448) as an E8M0 exponent byte (vLLM's `exponent + round_up`).
__device__ __forceinline__ uint8_t e8m0_from_amax(float amax, float floor_value) {
    const float a = fmaxf(amax, floor_value);
    const float v = a / 448.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = exp + (mant != 0u ? 1u : 0u);
    if (e > 254u) e = 254u;
    return (uint8_t) e;
}

// Power-of-two dequant scale for KV/indexer rows: ((bits(amax/448) + 0x7FFFFF) & 0x7F800000), 0 -> 0.0.
__device__ __forceinline__ float pow2_ceil_scale(float amax) {
    if (amax <= 0.0f) return 0.0f;
    const float v = amax / 448.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t sb = (bits + 0x7FFFFFu) & 0x7F800000u;
    if (sb == 0u) return 0.0f;
    return __uint_as_float(sb);
}

// BF16 bits (uint16_t) -> FP32, exact bit-shift (identical to the host bf16_to_float widening).
__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ float bf16_round(float x) {
    uint32_t b = __float_as_uint(x);
    b = b + 0x7FFFu + ((b >> 16) & 1u);
    b &= 0xFFFF0000u;
    return __uint_as_float(b);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float siluf_(float x) { return x * sigmoidf_(x); }

// ---- elementwise / simple kernels ----------------------------------------------------------------------------

__global__ void k_copy(const float* src, int n, float* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void k_zero(float* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 0.0f;
}

__global__ void k_scale_add(float* dst, const float* src, float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += alpha * src[i];
}

__global__ void k_embed(const uint16_t* table, int hidden, int tok, float* out) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = bf16_bits_to_f32(table[(size_t) tok * hidden + i]);
}

__global__ void k_silu(const float* x, int n, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf_(x[i]);
}

__global__ void k_clamped_relu2(const float* x, int n, int bf16_clamp, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float clamped = 16.0f * tanhf(x[i] / 16.0f);
    if (bf16_clamp) clamped = bf16_round(clamped);
    const float r = fmaxf(clamped, 0.0f);
    out[i] = r * r;
}

__global__ void k_wide_read(const float* s0, const float* s1, const float* s2, int n, float f0, float f1, float f2,
                            float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f0 * s0[i] + f1 * s1[i] + f2 * s2[i];
}

__global__ void k_wide_write(float* s0, float* s1, float* s2, const float* update, int n, float ret0, float ret1,
                             float ret2, float w0, float w1, float w2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = update[i];
    s0[i] = ret0 * s0[i] + w0 * u;
    s1[i] = ret1 * s1[i] + w1 * u;
    s2[i] = ret2 * s2[i] + w2 * u;
}

__global__ void k_rmsnorm(const float* x, const uint16_t* weight, int n, float eps, float* out) {
    __shared__ float s[256];
    float part = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {

        const float v = x[i];
        part += v * v;
    }
    s[threadIdx.x] = part;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float mean = s[0] / (float) n;
    const float inv = rsqrtf(mean + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = x[i] * inv * bf16_bits_to_f32(weight[i]);
}

__global__ void k_layernorm(const float* x, const uint16_t* weight, const uint16_t* bias, int n, float eps,
                            float* out) {
    __shared__ float s[256];
    float part = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) part += x[i];
    s[threadIdx.x] = part;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float mean = s[0] / (float) n;
    float pvar = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float d = x[i] - mean;
        pvar += d * d;
    }
    __syncthreads();
    s[threadIdx.x] = pvar;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float var = s[0] / (float) n;
    const float rstd = rsqrtf(var + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        out[i] = (x[i] - mean) * rstd * bf16_bits_to_f32(weight[i]) + bf16_bits_to_f32(bias[i]);
}

__global__ void k_linear(const float* x, const uint16_t* W, int in, int out, float* y) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const uint16_t* row = W + (size_t) o * in;
    float sum = 0.0f;
    for (int k = 0; k < in; ++k) sum += x[k] * bf16_bits_to_f32(row[k]);
    y[o] = sum;
}

__global__ void k_mxfp8_quant_act(const float* x, int n, uint8_t* qbytes, uint8_t* scales) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    const int nb = n / 32;
    if (b >= nb) return;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        const float a = fabsf(x[b * 32 + j]);
        amax = fmaxf(amax, a);
    }
    const uint8_t e = e8m0_from_amax(amax, 0.0f);
    scales[b] = e;
    const float scale = e8m0_to_f32(e);
    for (int j = 0; j < 32; ++j) {
        float q = x[b * 32 + j] / scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        qbytes[b * 32 + j] = f32_to_e4m3(q);
    }
}

__global__ void k_linear_mxfp8(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in,
                               int out, float* y) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const int nb = in / 32;
    float sum = 0.0f;
    for (int kb = 0; kb < nb; ++kb) {
        const float ws = e8m0_to_f32(Ws[(size_t) o * nb + kb]);
        const float as = e8m0_to_f32(xs[kb]);
        const uint8_t* wrow = Wq + (size_t) o * in + (size_t) kb * 32;
        const uint8_t* xrow = xq + (size_t) kb * 32;
        for (int j = 0; j < 32; ++j) {
            const float wv = e4m3_to_f32(wrow[j]) * ws;
            const float xv = e4m3_to_f32(xrow[j]) * as;
            sum += wv * xv;
        }
    }
    y[o] = sum;
}

__global__ void k_causal_conv_silu(const float* x, const uint16_t* w, float* state, int conv_dim, int K,
                                   float* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const uint16_t* wc = w + (size_t) c * K;
    float* sc = state + (size_t) c * (K - 1);
    float y = bf16_bits_to_f32(wc[K - 1]) * x[c];
    for (int j = 0; j < K - 1; ++j) y += bf16_bits_to_f32(wc[j]) * sc[j];
    for (int j = 0; j < K - 2; ++j) sc[j] = sc[j + 1];
    sc[K - 2] = x[c];
    out[c] = siluf_(y);
}

__global__ void k_l2norm_rows(const float* x, int rows, int dim, float eps, float scale, float* out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* xr = x + (size_t) r * dim;
    float s = 0.0f;
    for (int d = 0; d < dim; ++d) s += xr[d] * xr[d];
    const float inv = rsqrtf(s + eps) * scale;
    float* orow = out + (size_t) r * dim;
    for (int d = 0; d < dim; ++d) orow[d] = xr[d] * inv;
}

__global__ void k_gdp_gates(const float* decay, const float* beta_logits, const uint16_t* dt_bias,
                            const uint16_t* A_log, int heads, int H, float* g, float* beta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < heads) {
        const float z = decay[i] + bf16_bits_to_f32(dt_bias[i]);
        const float sp = z > 20.0f ? z : log1pf(expf(z));
        g[i] = -expf(bf16_bits_to_f32(A_log[i])) * sp;
    } else if (i < heads + heads * H) {
        beta[i - heads] = sigmoidf_(beta_logits[i - heads]);
    }
}

__global__ void k_gdp_recurrence(const float* qn, const float* kn, const float* v, const float* g, const float* beta,
                                 float* state, int heads, int H, int qk, int vdim, float* out) {
    const int h = blockIdx.x;
    const int vd = threadIdx.x;
    if (h >= heads || vd >= vdim) return;
    float* row = state + ((size_t) h * vdim + vd) * qk;
    const float decay = expf(g[h]);
    for (int k = 0; k < qk; ++k) row[k] *= decay;
    for (int j = 0; j < H; ++j) {
        const float* kptr = kn + ((size_t) h * H + j) * qk;
        float dot = 0.0f;
        for (int k = 0; k < qk; ++k) dot += row[k] * kptr[k];
        const float bv = (v[((size_t) h * H + j) * vdim + vd] - dot) * beta[h * H + j];
        for (int k = 0; k < qk; ++k) row[k] += bv * kptr[k];
    }
    const float* qptr = qn + (size_t) h * qk;
    float o = 0.0f;
    for (int k = 0; k < qk; ++k) o += row[k] * qptr[k];
    out[h * vdim + vd] = o;
}

__global__ void k_rmsnorm_gated(const float* y, const float* gate, const uint16_t* weight, int heads, int vdim,
                                float eps, float* out) {
    extern __shared__ float smem[];
    const int h = blockIdx.x;
    const int vd = threadIdx.x;
    if (h >= heads || vd >= vdim) return;
    const float x = y[h * vdim + vd] * siluf_(gate[h * vdim + vd]);
    smem[vd] = x * x;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (vd < off) smem[vd] += smem[vd + off];
        __syncthreads();
    }
    const float mean = smem[0] / (float) vdim;
    out[h * vdim + vd] = x * rsqrtf(mean + eps) * bf16_bits_to_f32(weight[h * vdim + vd]);
}

__global__ void k_kv_quant_store(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos,
                                 uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales, int nblocks) {
    const int idx = blockIdx.x;
    const int is_v = idx >= nblocks ? 1 : 0;
    const int b = is_v ? idx - nblocks : idx;
    if (b >= nblocks) return;
    const float* src = (is_v ? vvec : kvec) + b * kv_block;
    float amax = 0.0f;
    for (int j = 0; j < kv_block; ++j) amax = fmaxf(amax, fabsf(src[j]));
    const float scale = pow2_ceil_scale(amax);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint8_t* cache = is_v ? v_cache : k_cache;
    float* scales = is_v ? v_scales : k_scales;
    scales[(size_t) pos * nblocks + b] = scale;
    uint8_t* row = cache + (size_t) pos * head_dim + b * kv_block;
    for (int j = 0; j < kv_block; ++j) {
        float q = src[j] * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        row[j] = f32_to_e4m3(q);
    }
}

__global__ void k_indexer_k_store(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim,
                                  float ln_eps, int pos, uint8_t* cache, float* scales) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    float mean = 0.0f;
    for (int d = 0; d < idx_dim; ++d) mean += kraw[d];
    mean /= (float) idx_dim;
    float var = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        const float q = kraw[d] - mean;
        var += q * q;
    }
    var /= (float) idx_dim;
    const float rstd = rsqrtf(var + ln_eps);
    float amax = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        const float nv =
            bf16_round((kraw[d] - mean) * rstd * bf16_bits_to_f32(ln_w[d]) + bf16_bits_to_f32(ln_b[d]));
        amax = fmaxf(amax, fabsf(nv));
    }
    const float scale = pow2_ceil_scale(amax);
    scales[pos] = scale;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint8_t* row = cache + (size_t) pos * idx_dim;
    for (int d = 0; d < idx_dim; ++d) {
        const float nv =
            bf16_round((kraw[d] - mean) * rstd * bf16_bits_to_f32(ln_w[d]) + bf16_bits_to_f32(ln_b[d]));
        float q = nv * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        row[d] = f32_to_e4m3(q);
    }
}

__global__ void k_indexer_q_quant(const float* qraw, const float* weights, float wscale, int heads, int idx_dim,
                                  uint8_t* qbytes, float* wprime) {
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= heads) return;
    const float* qr = qraw + (size_t) h * idx_dim;
    float amax = 0.0f;
    for (int d = 0; d < idx_dim; ++d) amax = fmaxf(amax, fabsf(qr[d]));
    const float scale = pow2_ceil_scale(amax);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    wprime[h] = weights[h] * scale * wscale;
    uint8_t* qb = qbytes + (size_t) h * idx_dim;
    for (int d = 0; d < idx_dim; ++d) {
        float q = qr[d] * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        qb[d] = f32_to_e4m3(q);
    }
}

__global__ void k_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim,
                                 const uint8_t* kcache, const float* kscales, int n_positions, float* scores) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_positions) return;
    const uint8_t* krow = kcache + (size_t) s * idx_dim;
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const uint8_t* qrow = qbytes + (size_t) h * idx_dim;
        float dot = 0.0f;
        for (int d = 0; d < idx_dim; ++d) dot += e4m3_to_f32(qrow[d]) * e4m3_to_f32(krow[d]);
        if (dot > 0.0f) sum += wprime[h] * dot;
    }
    scores[s] = kscales[s] * sum;
}

__device__ float block_reduce_sum(float v, float* red) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    return red[0];
}

__device__ float block_reduce_max(float v, float* red) {
    const int tid = threadIdx.x;
    red[tid] = v;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    return red[0];
}

__global__ void k_sparse_attn(const float* q, const uint8_t* kcache, const float* kscales, const uint8_t* vcache,
                              const float* vscales, const int32_t* selected, int sel_count, int n_heads, int head_dim,
                              int kv_block, float scale, int nblocks, float* out) {
    extern __shared__ float smem[];
    float* sc = smem;          // sel_count
    float* red = smem + sel_count;   // blockDim.x
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    if (h >= n_heads) return;
    const float* qh = q + (size_t) h * head_dim;
    for (int i = tid; i < sel_count; i += nthreads) {
        const int s = selected[i];
        const uint8_t* krow = kcache + (size_t) s * head_dim;
        const float* ksc = kscales + (size_t) s * nblocks;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) {
            dot += qh[d] * (e4m3_to_f32(krow[d]) * ksc[d / kv_block]);
        }
        sc[i] = dot * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int i = tid; i < sel_count; i += nthreads) mx = fmaxf(mx, sc[i]);
    mx = block_reduce_max(mx, red);
    __syncthreads();
    float lsum = 0.0f;
    for (int i = tid; i < sel_count; i += nthreads) {
        const float e = expf(sc[i] - mx);
        sc[i] = e;
        lsum += e;
    }
    lsum = block_reduce_sum(lsum, red);
    __syncthreads();
    for (int d = tid; d < head_dim; d += nthreads) {
        float acc = 0.0f;
        for (int i = 0; i < sel_count; ++i) {
            const int s = selected[i];
            const uint8_t* vrow = vcache + (size_t) s * head_dim;
            const float* vsc = vscales + (size_t) s * nblocks;
            const float vd = e4m3_to_f32(vrow[d]) * vsc[d / kv_block];
            acc += (sc[i] / lsum) * vd;
        }
        out[h * head_dim + d] = acc;
    }
}

__global__ void k_mxfp4_linear(const float* x, const uint8_t* codes, const uint8_t* scales, int in, int out,
                               float alpha, float* y) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const int half = in / 2;
    const int nb = in / 32;
    const uint8_t* crow = codes + (size_t) o * half;
    const uint8_t* srow = scales + (size_t) o * nb;
    float sum = 0.0f;
    for (int k = 0; k < in; ++k) {
        const uint8_t byte = crow[k >> 1];
        const uint8_t nib = (k & 1) ? (uint8_t) ((byte >> 4) & 0x0Fu) : (uint8_t) (byte & 0x0Fu);
        const float w = e2m1_to_f32(nib) * e8m0_to_f32(srow[k >> 5]);
        sum += w * x[k];
    }
    y[o] = alpha * sum;
}

__global__ void k_scale_inplace(float* dst, float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] *= alpha;
}

}  // namespace

bool nc_copy(const float* src, int n, float* dst, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_copy<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(src, n, dst);
    return check_cuda("copy", err);
}
bool nc_zero(float* dst, int n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_zero<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(dst, n);
    return check_cuda("zero", err);
}
bool nc_scale_add(float* dst, const float* src, float alpha, int n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_scale_add<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(dst, src, alpha, n);
    return check_cuda("scale_add", err);
}
bool nc_embed(const uint16_t* table, int hidden, int tok, float* out, std::string& err, void* stream) {
    k_embed<<<1, 256, 0, to_stream(stream)>>>(table, hidden, tok, out);
    return check_cuda("embed", err);
}
bool nc_rmsnorm(const float* x, const uint16_t* weight, int n, float eps, float* out, std::string& err, void* stream) {
    k_rmsnorm<<<1, 256, 0, to_stream(stream)>>>(x, weight, n, eps, out);
    return check_cuda("rmsnorm", err);
}
bool nc_layernorm(const float* x, const uint16_t* weight, const uint16_t* bias, int n, float eps, float* out,
                  std::string& err, void* stream) {
    k_layernorm<<<1, 256, 0, to_stream(stream)>>>(x, weight, bias, n, eps, out);
    return check_cuda("layernorm", err);
}
bool nc_silu(const float* x, int n, float* out, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_silu<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(x, n, out);
    return check_cuda("silu", err);
}
bool nc_clamped_relu2(const float* x, int n, bool bf16_clamp, float* out, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_clamped_relu2<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(x, n, bf16_clamp ? 1 : 0, out);
    return check_cuda("clamped_relu2", err);
}
bool nc_wide_read(const float* s0, const float* s1, const float* s2, int n, float f0, float f1, float f2,
                  float* out, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_wide_read<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(s0, s1, s2, n, f0, f1, f2, out);
    return check_cuda("wide_read", err);
}
bool nc_wide_write(float* s0, float* s1, float* s2, const float* update, int n, float ret0, float ret1, float ret2,
                   float w0, float w1, float w2, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_wide_write<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(s0, s1, s2, update, n, ret0, ret1, ret2, w0, w1, w2);
    return check_cuda("wide_write", err);
}
bool nc_linear(const float* x, const uint16_t* W, int in, int out, float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    k_linear<<<(out + 127) / 128, 128, 0, to_stream(stream)>>>(x, W, in, out, y);
    return check_cuda("linear", err);
}
bool nc_mxfp8_quant_act(const float* x, int n, uint8_t* qbytes, uint8_t* scales, std::string& err, void* stream) {
    const int nb = n / 32;
    if (nb <= 0) return true;
    k_mxfp8_quant_act<<<(nb + 127) / 128, 128, 0, to_stream(stream)>>>(x, n, qbytes, scales);
    return check_cuda("mxfp8_quant_act", err);
}
bool nc_linear_mxfp8(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                     float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    k_linear_mxfp8<<<(out + 127) / 128, 128, 0, to_stream(stream)>>>(xq, xs, Wq, Ws, in, out, y);
    return check_cuda("linear_mxfp8", err);
}
bool nc_causal_conv_silu(const float* x, const uint16_t* w, float* state, int conv_dim, int K, float* out,
                         std::string& err, void* stream) {
    if (conv_dim <= 0) return true;
    k_causal_conv_silu<<<(conv_dim + 127) / 128, 128, 0, to_stream(stream)>>>(x, w, state, conv_dim, K, out);
    return check_cuda("causal_conv_silu", err);
}
bool nc_l2norm_rows(const float* x, int rows, int dim, float eps, float scale, float* out, std::string& err,
                    void* stream) {
    if (rows <= 0) return true;
    k_l2norm_rows<<<(rows + 255) / 256, 256, 0, to_stream(stream)>>>(x, rows, dim, eps, scale, out);
    return check_cuda("l2norm_rows", err);
}
bool nc_gdp_gates(const float* decay, const float* beta_logits, const uint16_t* dt_bias, const uint16_t* A_log,
                  int heads, int H, float* g, float* beta, std::string& err, void* stream) {
    const int total = heads + heads * H;
    k_gdp_gates<<<(total + 127) / 128, 128, 0, to_stream(stream)>>>(decay, beta_logits, dt_bias, A_log, heads, H, g,
                                                                    beta);
    return check_cuda("gdp_gates", err);
}
bool nc_gdp_recurrence(const float* qn, const float* kn, const float* v, const float* g, const float* beta,
                       float* state, int heads, int H, int qk, int vdim, float* out, std::string& err, void* stream) {
    k_gdp_recurrence<<<heads, vdim, 0, to_stream(stream)>>>(qn, kn, v, g, beta, state, heads, H, qk, vdim, out);
    return check_cuda("gdp_recurrence", err);
}
bool nc_rmsnorm_gated(const float* y, const float* gate, const uint16_t* weight, int heads, int vdim, float eps,
                      float* out, std::string& err, void* stream) {
    k_rmsnorm_gated<<<heads, vdim, (size_t) vdim * sizeof(float), to_stream(stream)>>>(y, gate, weight, heads, vdim,
                                                                                        eps, out);
    return check_cuda("rmsnorm_gated", err);
}
bool nc_kv_quant_store(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos, uint8_t* k_cache,
                       float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err, void* stream) {
    const int nblocks = head_dim / kv_block;
    k_kv_quant_store<<<2 * nblocks, 1, 0, to_stream(stream)>>>(kvec, vvec, head_dim, kv_block, pos, k_cache, k_scales,
                                                               v_cache, v_scales, nblocks);
    return check_cuda("kv_quant_store", err);
}
bool nc_indexer_k_store(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim, float ln_eps,
                        int pos, uint8_t* cache, float* scales, std::string& err, void* stream) {
    k_indexer_k_store<<<1, 1, 0, to_stream(stream)>>>(kraw, ln_w, ln_b, idx_dim, ln_eps, pos, cache, scales);
    return check_cuda("indexer_k_store", err);
}
bool nc_indexer_q_quant(const float* qraw, const float* weights, float wscale, int heads, int idx_dim,
                        uint8_t* qbytes, float* wprime, std::string& err, void* stream) {
    k_indexer_q_quant<<<(heads + 31) / 32, 32, 0, to_stream(stream)>>>(qraw, weights, wscale, heads, idx_dim, qbytes,
                                                                       wprime);
    return check_cuda("indexer_q_quant", err);
}
bool nc_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim, const uint8_t* kcache,
                       const float* kscales, int n_positions, float* scores, std::string& err, void* stream) {
    k_indexer_scores<<<(n_positions + 127) / 128, 128, 0, to_stream(stream)>>>(qbytes, wprime, heads, idx_dim, kcache,
                                                                               kscales, n_positions, scores);
    return check_cuda("indexer_scores", err);
}
bool nc_sparse_attn(const float* q, const uint8_t* kcache, const float* kscales, const uint8_t* vcache,
                    const float* vscales, const int32_t* selected, int sel_count, int n_heads, int head_dim,
                    int kv_block, float scale, float* out, std::string& err, void* stream) {
    const int nblocks = head_dim / kv_block;
    const size_t bytes = ((size_t) sel_count + 256) * sizeof(float);
    k_sparse_attn<<<n_heads, 256, bytes, to_stream(stream)>>>(q, kcache, kscales, vcache, vscales, selected, sel_count,
                                                              n_heads, head_dim, kv_block, scale, nblocks, out);
    return check_cuda("sparse_attn", err);
}
__global__ void k_moe_router_topk(const float* __restrict__ logits, const float* __restrict__ biases,
                                  int num_experts, int top_k, float routed_scale,
                                  int32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
    // Dynamic shared memory: [num_experts] scores, [num_experts] keys, [num_experts] used flags (as int32_t).
    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_keys = smem + num_experts;
    int32_t* s_used = reinterpret_cast<int32_t*>(s_keys + num_experts);

    const int tid = threadIdx.x;
    for (int i = tid; i < num_experts; i += blockDim.x) {
        const float sc = 1.0f / (1.0f + expf(-logits[i]));
        s_scores[i] = sc;
        s_keys[i] = sc + biases[i];
        s_used[i] = 0;
    }
    __syncthreads();

    // Deterministic serial top-k on thread 0 matching CPU select_topk strict '>' tie-breaking (lowest index wins).
    if (tid == 0) {
        float wsum = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            int best = -1;
            float bestv = 0.0f;
            for (int i = 0; i < num_experts; ++i) {
                if (s_used[i]) continue;
                const float v = s_keys[i];
                if (best < 0 || v > bestv) {
                    best = i;
                    bestv = v;
                }
            }
            s_used[best] = 1;
            out_ids[j] = (int32_t) best;
            wsum += s_scores[best];
        }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int j = 0; j < top_k; ++j) {
            out_weights[j] = s_scores[out_ids[j]] * inv;
        }
    }
}

bool nc_moe_router_topk(const float* logits, const float* biases, int num_experts, int top_k, float routed_scale,
                        int32_t* out_ids, float* out_weights, std::string& err, void* stream) {
    if (num_experts <= 0 || top_k <= 0) return true;
    const size_t smem_bytes = (size_t) num_experts * (2 * sizeof(float) + sizeof(int32_t));
    const int threads = (num_experts >= 256) ? 256 : 128;
    k_moe_router_topk<<<1, threads, smem_bytes, to_stream(stream)>>>(
        logits, biases, num_experts, top_k, routed_scale, out_ids, out_weights);
    return check_cuda("moe_router_topk", err);
}

__global__ void k_iota_i32(int32_t* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (int32_t) i;
}

bool nc_iota_i32(int32_t* dst, int n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_iota_i32<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(dst, n);
    return check_cuda("iota_i32", err);
}

bool nc_mxfp4_linear(const float* x, const uint8_t* codes, const uint8_t* scales, int in, int out, float alpha,
                     float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    k_mxfp4_linear<<<(out + 127) / 128, 128, 0, to_stream(stream)>>>(x, codes, scales, in, out, alpha, y);
    return check_cuda("mxfp4_linear", err);
}

bool nc_mxfp4_pack_codestrips(const uint8_t* codes, const uint8_t* scales_e8m0, int rows, int cols,
                              slender::kernels::IntGroups& out_desc, slender::kernels::StripLayout& out_layout,
                              std::vector<uint8_t>& out_buf, std::string& err) {
    return slender::kernels::cs_from_mxfp4(codes, scales_e8m0, rows, cols,
                                           slender::kernels::CodeOrder::Col4Interleaved, out_desc, out_layout, out_buf,
                                           err);
}

bool nc_mxfp4_linear_codestrips(const slender::kernels::IntGroups& desc, const slender::kernels::StripLayout& layout,
                                const uint8_t* d_buf, const float* d_x, int out, float alpha, float* d_y,
                                std::string& err, void* stream) {
    if (out <= 0) return true;
    if (!slender::kernels::cs_cuda_gemm_4bit_w4a16(desc, layout, d_buf, d_x, /*m=*/1, d_y, stream, err)) {
        return false;
    }
    if (alpha != 1.0f) {
        k_scale_inplace<<<(out + 255) / 256, 256, 0, to_stream(stream)>>>(d_y, alpha, out);
        return check_cuda("mxfp4_codestrips_scale", err);
    }
    return true;
}

}  // namespace slender::nemochonk

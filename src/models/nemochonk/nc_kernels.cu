// src/models/nemochonk/nc_kernels.cu - plain, deterministic Day-0 CUDA kernels for the NemoChonk forward.
//
// Every kernel is a straightforward one-output-per-thread (or one-block-per-row) loop in FP32 with the exact
// bit-level quant/dequant helpers shared with the PyTorch reference: none of these are fused or tuned; parity first.
#include "nc_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    if (isnan(value)) return 0x7F;
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3));
#else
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
#endif
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t w4, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w4 >> 16), __NV_E4M3);
    const float2 p01 = __half22float2(__half2(h01));
    const float2 p23 = __half22float2(__half2(h23));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
#else
    f0 = e4m3_to_f32(static_cast<uint8_t>(w4 & 0xFFu));
    f1 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 8) & 0xFFu));
    f2 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 16) & 0xFFu));
    f3 = e4m3_to_f32(static_cast<uint8_t>((w4 >> 24) & 0xFFu));
#endif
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

// Coalesced 4-warp/CTA (1 warp per output row) uint4 (8x BF16/lane) GEMV reading FP32 x directly.
__global__ void __launch_bounds__(128)
k_bf16_gemv_warp_vec8(const float* __restrict__ x, const uint16_t* __restrict__ W, int in, int out,
                      float* __restrict__ y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp_id;
    if (o >= out) return;
    const uint16_t* row = W + (size_t) o * (size_t) in;
    float acc = 0.0f;
    for (int k = lane * 8; k < in; k += 256) {
        const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(row + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + k + 4));
        acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
        acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
        acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
        acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
        acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
        acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
        acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
        acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[o] = acc;
}

// 1-CTA-per-row (256 threads = 8 warps) split BF16 GEMV for narrow-output projections (e.g. w_decay=24, w_beta=72).
__global__ void __launch_bounds__(256)
k_bf16_gemv_split256(const float* __restrict__ x, const uint16_t* __restrict__ W, int in, int out,
                     float* __restrict__ y) {
    __shared__ float s_red[8];
    const int o = blockIdx.x;
    if (o >= out) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const uint16_t* row = W + (size_t) o * (size_t) in;
    float acc = 0.0f;
    for (int k = tid * 8; k < in; k += 2048) {
        const uint4 w8 = __ldg(reinterpret_cast<const uint4*>(row + k));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + k + 4));
        acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
        acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
        acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
        acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
        acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
        acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
        acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
        acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) y[o] = v;
    }
}

__global__ void __launch_bounds__(256)
k_mxfp8_quant_act_warp(const float* __restrict__ x, int nb, uint8_t* __restrict__ qbytes,
                       uint8_t* __restrict__ scales) {
    const int warp_global = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    if (warp_global >= nb) return;
    const int lane = threadIdx.x & 31;
    const float xv = x[warp_global * 32 + lane];
    float amax = fabsf(xv);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint8_t e = e8m0_from_amax(amax, 0.0f);
    if (lane == 0) scales[warp_global] = e;
    const float scale = e8m0_to_f32(e);
    float q = xv / scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    qbytes[warp_global * 32 + lane] = f32_to_e4m3(q);
}

// Coalesced 4-warp/CTA (1 warp per output row) uint32_t (4x E4M3/lane = 128B/warp) MXFP8 GEMV.
__global__ void __launch_bounds__(128)
k_linear_mxfp8_warp(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Ws,
                    int in, int out, float* __restrict__ y) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp_id;
    if (o >= out) return;
    const int nb = in >> 5;
    const uint8_t* wrow = Wq + (size_t) o * (size_t) in;
    const uint8_t* wsrow = Ws + (size_t) o * (size_t) nb;
    const int in_aligned = (in + 127) & ~127;
    float acc = 0.0f;
    for (int k = lane * 4; k < in_aligned; k += 128) {
        if (k < in) {
            const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
            const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(xq + k));
            const int kb = k >> 5;
            const float s = e8m0_to_f32(__ldg(wsrow + kb)) * e8m0_to_f32(__ldg(xs + kb));
            float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
            unpack_e4m3x4(w4, wf0, wf1, wf2, wf3);
            unpack_e4m3x4(x4, xf0, xf1, xf2, xf3);
            const float dot4 = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, wf3 * xf3)));
            acc = fmaf(dot4, s, acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[o] = acc;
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

__global__ void k_indexer_scores(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime,
                                 int heads, int idx_dim, const uint8_t* __restrict__ kcache,
                                 const float* __restrict__ kscales, int n_positions, float* __restrict__ scores) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_positions) return;
    const uint8_t* krow = kcache + (size_t) s * idx_dim;
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const uint8_t* qrow = qbytes + (size_t) h * idx_dim;
        float dot = 0.0f;
        int d = 0;
        for (; d + 3 < idx_dim; d += 4) {
            const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(qrow + d));
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(krow + d));
            float qf0, qf1, qf2, qf3, kf0, kf1, kf2, kf3;
            unpack_e4m3x4(q4, qf0, qf1, qf2, qf3);
            unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
            dot = fmaf(qf0, kf0, dot);
            dot = fmaf(qf1, kf1, dot);
            dot = fmaf(qf2, kf2, dot);
            dot = fmaf(qf3, kf3, dot);
        }
        for (; d < idx_dim; ++d) dot += e4m3_to_f32(qrow[d]) * e4m3_to_f32(krow[d]);
        if (dot > 0.0f) sum += wprime[h] * dot;
    }
    scores[s] = __ldg(kscales + s) * sum;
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

__global__ void k_sparse_attn(const float* __restrict__ q, const uint8_t* __restrict__ kcache,
                              const float* __restrict__ kscales, const uint8_t* __restrict__ vcache,
                              const float* __restrict__ vscales, const int32_t* __restrict__ selected,
                              int sel_count, int n_heads, int head_dim, int kv_block, float scale, int nblocks,
                              float* __restrict__ out) {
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
        for (int d = 0; d + 3 < head_dim; d += 4) {
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(krow + d));
            float kf0, kf1, kf2, kf3;
            unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
            const float ks = __ldg(ksc + d / kv_block);
            const float4 q4 = __ldg(reinterpret_cast<const float4*>(qh + d));
            dot = fmaf(q4.x * ks, kf0, dot);
            dot = fmaf(q4.y * ks, kf1, dot);
            dot = fmaf(q4.z * ks, kf2, dot);
            dot = fmaf(q4.w * ks, kf3, dot);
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
    const float inv_lsum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    for (int d = tid; d < head_dim; d += nthreads) {
        float acc = 0.0f;
        const int blk = d / kv_block;
        for (int i = 0; i < sel_count; ++i) {
            const int s = selected[i];
            const uint8_t* vrow = vcache + (size_t) s * head_dim;
            const float* vsc = vscales + (size_t) s * nblocks;
            const float vd = e4m3_to_f32(__ldg(vrow + d)) * __ldg(vsc + blk);
            acc = fmaf(sc[i] * inv_lsum, vd, acc);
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
__global__ void k_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void __launch_bounds__(256)
k_mxfp8_quant_act_to_bf16(const float* __restrict__ x, int64_t total_blocks, __nv_bfloat16* __restrict__ x_bf16) {
    const int64_t warp_global = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warp_global >= total_blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t idx = warp_global * 32 + lane;
    const float xv = x[idx];
    float amax = fabsf(xv);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint8_t e = e8m0_from_amax(amax, 0.0f);
    const float scale = e8m0_to_f32(e);
    float q = xv / scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    const uint8_t qb = f32_to_e4m3(q);
    x_bf16[idx] = __float2bfloat16_rn(e4m3_to_f32(qb) * scale);
}

// Lossless MXFP8 (E4M3 * E8M0 -> 3 mantissa bits) -> BF16 (7 mantissa bits) coalesced 4B/thread dequant.
__global__ void __launch_bounds__(256)
k_dequant_mxfp8_to_bf16(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Ws,
                        int in, int64_t total_vec4, __nv_bfloat16* __restrict__ W_bf16) {
    const int64_t idx4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= total_vec4) return;
    const int64_t elem = idx4 * 4;
    const int nb = in >> 5;
    const int r = (int) (elem / in);
    const int c = (int) (elem - (int64_t) r * in);
    const float ws = e8m0_to_f32(__ldg(Ws + (size_t) r * (size_t) nb + (c >> 5)));
    const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(Wq + elem));
    float f0, f1, f2, f3;
    unpack_e4m3x4(w4, f0, f1, f2, f3);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(W_bf16 + elem);
    dst2[0] = __floats2bfloat162_rn(f0 * ws, f1 * ws);
    dst2[1] = __floats2bfloat162_rn(f2 * ws, f3 * ws);
}

// Lossless CodeStrips Col4Interleaved MXFP4 (E2M1 * E8M0 -> 1 mantissa bit) -> row-major BF16 [rows, cols].
__global__ void __launch_bounds__(256)
k_dequant_col4_mxfp4_to_bf16(const uint8_t* __restrict__ low_codes, const uint8_t* __restrict__ scales,
                             int64_t rows, int64_t cols, int64_t chunks, int64_t groups,
                             __nv_bfloat16* __restrict__ W_bf16) {
    __shared__ float smem_e2m1[16];
    const int tid = threadIdx.x;
    if (tid < 16) smem_e2m1[tid] = kE2M1[tid];
    __syncthreads();

    const int64_t s = blockIdx.x;
    const int ri = tid & 15;
    const int tile = (tid >> 4) & 7;
    const int ch_lane = tid >> 7;  // 0..1
    const int64_t row = s * 16 + ri;
    if (row >= rows) return;

    const uint16_t* chunk_u16 = reinterpret_cast<const uint16_t*>(low_codes + s * chunks * 256);
    const uint8_t* sc_base = scales + s * groups * 16 + ri;
    __nv_bfloat16* out_row = W_bf16 + row * cols;

    for (int64_t ch = ch_lane; ch < chunks; ch += 2) {
        const uint16_t packed = __ldg(chunk_u16 + ch * 128 + (tid & 127));
        const float sc = e8m0_to_f32(__ldg(sc_base + ch * 16));
        const float w0 = smem_e2m1[packed & 0x0Fu] * sc;
        const float w1 = smem_e2m1[(packed >> 4) & 0x0Fu] * sc;
        const float w2 = smem_e2m1[(packed >> 8) & 0x0Fu] * sc;
        const float w3 = smem_e2m1[(packed >> 12) & 0x0Fu] * sc;
        const int64_t c0 = ch * 32 + tile * 4;
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_row + c0);
        dst2[0] = __floats2bfloat162_rn(w0, w1);
        dst2[1] = __floats2bfloat162_rn(w2, w3);
    }
}

namespace {
struct NcCublasState {
    std::mutex mu;
    bool initialized = false;
    bool enabled = true;
    cublasHandle_t handle = nullptr;
    __nv_bfloat16* x_bf16 = nullptr;
    size_t x_bf16_cap = 0;
    __nv_bfloat16* w_bf16 = nullptr;
    size_t w_bf16_cap = 0;

    ~NcCublasState() {
        release();
    }

    void release() {
        if (x_bf16 != nullptr) {
            const cudaError_t e = cudaFree(x_bf16);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
            x_bf16 = nullptr;
            x_bf16_cap = 0;
        }
        if (w_bf16 != nullptr) {
            const cudaError_t e = cudaFree(w_bf16);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
            w_bf16 = nullptr;
            w_bf16_cap = 0;
        }
        if (handle != nullptr) {
            (void) cublasDestroy(handle);
            handle = nullptr;
        }
        initialized = false;
    }

    bool init(void* stream) {
        if (!initialized) {
            initialized = true;
            const char* env = std::getenv("SLENDER_NC_CUBLAS");
            enabled = !(env != nullptr && env[0] == '0');
            if (!enabled) return false;
            if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
                handle = nullptr;
                enabled = false;
                return false;
            }
        }
        if (!enabled || handle == nullptr) return false;
        return cublasSetStream(handle, to_stream(stream)) == CUBLAS_STATUS_SUCCESS;
    }

    bool ensure_x(size_t need) {
        if (need <= x_bf16_cap) return true;
        if (x_bf16 != nullptr) cudaFree(x_bf16);
        x_bf16 = nullptr;
        x_bf16_cap = 0;
        const size_t alloc_n = (need < 65536) ? 65536 : need;
        if (cudaMalloc(&x_bf16, alloc_n * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
        x_bf16_cap = alloc_n;
        return true;
    }

    bool ensure_w(size_t need) {
        if (need <= w_bf16_cap) return true;
        if (w_bf16 != nullptr) cudaFree(w_bf16);
        w_bf16 = nullptr;
        w_bf16_cap = 0;
        const size_t alloc_n = (need < (size_t) (4096 * 3072)) ? (size_t) (4096 * 3072) : need;
        if (cudaMalloc(&w_bf16, alloc_n * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
        w_bf16_cap = alloc_n;
        return true;
    }
};

NcCublasState& nc_cublas_state() {
    static NcCublasState s;
    return s;
}

bool nc_cublas_gemm_prepared(NcCublasState& st, const void* W_bf16, int in, int out, int m, float* y, int ldy,
                             std::string& err) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out, m, in,
        &alpha,
        W_bf16, CUDA_R_16BF, in,
        st.x_bf16, CUDA_R_16BF, in,
        &beta,
        y, CUDA_R_32F, ldy,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: cublasGemmEx failed with status " + std::to_string((int) cs);
        return false;
    }
    return true;
}

bool nc_cublas_linear_bf16(const float* x, const uint16_t* W, int in, int out, int m, float* y, int ldy,
                           std::string& err, void* stream) {
    NcCublasState& st = nc_cublas_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.init(stream)) return false;
    const size_t x_n = (size_t) m * (size_t) in;
    if (!st.ensure_x(x_n)) {
        err = "NEMOCHONK: cuBLAS x_bf16 scratch allocation failed";
        return false;
    }
    k_f32_to_bf16<<<(int) ((x_n + 255) / 256), 256, 0, to_stream(stream)>>>(x, st.x_bf16, (int64_t) x_n);
    if (!check_cuda("f32_to_bf16", err)) return false;
    return nc_cublas_gemm_prepared(st, W, in, out, m, y, ldy, err);
}
}  // namespace

bool nc_linear(const float* x, const uint16_t* W, int in, int out, float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    if ((in & 7) == 0) {
        if (out <= 128 && in >= 512) {
            k_bf16_gemv_split256<<<out, 256, 0, to_stream(stream)>>>(x, W, in, out, y);
        } else {
            k_bf16_gemv_warp_vec8<<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(x, W, in, out, y);
        }
        return check_cuda("bf16_gemv", err);
    }
    k_linear<<<(out + 127) / 128, 128, 0, to_stream(stream)>>>(x, W, in, out, y);
    return check_cuda("linear", err);
}
bool nc_mxfp8_quant_act(const float* x, int n, uint8_t* qbytes, uint8_t* scales, std::string& err, void* stream) {
    const int nb = n / 32;
    if (nb <= 0) return true;
    k_mxfp8_quant_act_warp<<<(nb + 7) / 8, 256, 0, to_stream(stream)>>>(x, nb, qbytes, scales);
    return check_cuda("mxfp8_quant_act", err);
}
bool nc_linear_mxfp8(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                     float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    k_linear_mxfp8_warp<<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(xq, xs, Wq, Ws, in, out, y);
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
// Phase S2: Coalesced 4-warp/CTA (1 warp per position) SM89 FP8 indexer scorer.
// Reads idx_dim FP8 bytes via uint32_t/lane + hardware __nv_cvt_fp8x2_to_halfraw2, staging Q in SMEM.
__global__ void __launch_bounds__(128)
k_indexer_scores_warp(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime,
                      int heads, int idx_dim, const uint8_t* __restrict__ kcache,
                      const float* __restrict__ kscales, int n_positions, float* __restrict__ scores) {
    extern __shared__ float smem_f[];
    float* s_wprime = smem_f;                   // [heads]
    float* s_q = smem_f + heads;                // [heads * idx_dim] (decoded once per CTA)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    for (int h = tid; h < heads; h += blockDim.x) s_wprime[h] = wprime[h];
    const int q_total = heads * idx_dim;
    for (int i = tid; i < q_total; i += blockDim.x) s_q[i] = e4m3_to_f32(qbytes[i]);
    __syncthreads();

    const int s = blockIdx.x * 4 + warp_id;
    if (s >= n_positions) return;
    const uint8_t* krow = kcache + (size_t) s * (size_t) idx_dim;
    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* qrow = s_q + (size_t) h * (size_t) idx_dim;
        float dot = 0.0f;
        for (int d = lane * 4; d < idx_dim; d += 128) {
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(krow + d));
            float kf0, kf1, kf2, kf3;
            unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
            dot = fmaf(qrow[d + 0], kf0, dot);
            dot = fmaf(qrow[d + 1], kf1, dot);
            dot = fmaf(qrow[d + 2], kf2, dot);
            dot = fmaf(qrow[d + 3], kf3, dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xFFFFFFFFu, dot, off);
        dot = __shfl_sync(0xFFFFFFFFu, dot, 0);
        if (dot > 0.0f) sum += s_wprime[h] * dot;
    }
    if (lane == 0) scores[s] = __ldg(kscales + s) * sum;
}

// Order-preserving float -> uint32 mapping for descending radix top-k.
// NaN maps to 0u (strictly below -Inf = 0x007FFFFFu) so NaN never displaces finite/Inf scores.
__device__ __forceinline__ uint32_t f32_to_desc_key(float f) {
    if (isnan(f)) return 0u;
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

// Phase S2: Exact 100% GPU-resident top-k selector via 4-pass 8-bit MSB radix threshold (zero host sync).
// Deterministic ascending-index compaction for both strictly-greater and equal-threshold tie slots.
__global__ void __launch_bounds__(256)
k_dsa_topk_radix(const float* __restrict__ scores, int n, int k, int32_t* __restrict__ out_ids) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_write_gt;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = k;
        s_write_gt = 0;
    }
    __syncthreads();

    // 4 passes x 8 bits from MSB (24) down to LSB (0), descending order (bin 255 -> 0).
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = tid; i < n; i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            if ((key & pmask) == prefix) {
                const uint32_t bucket = (key >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_remaining;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = (int) s_hist[b];
                if (rem <= cnt) {
                    chosen = (uint32_t) b;
                    break;
                }
                rem -= cnt;
            }
            s_remaining = rem;
            s_prefix = prefix | (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int chunk_lo = (int) (((int64_t) tid * n) / 256);
    const int chunk_hi = (int) (((int64_t) (tid + 1) * n) / 256);

    // Pass 1: strictly greater elements, written in deterministic ascending index order.
    uint32_t local_gt = 0u;
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if (f32_to_desc_key(__ldg(scores + i)) > thresh) ++local_gt;
    }
    s_cnt[tid] = local_gt;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int t = 0; t < 256; ++t) {
            s_off[t] = acc;
            acc += s_cnt[t];
        }
        s_write_gt = (int32_t) acc;
    }
    __syncthreads();
    int pos_gt = (int) s_off[tid];
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if (f32_to_desc_key(__ldg(scores + i)) > thresh) {
            if (pos_gt < k) out_ids[pos_gt++] = (int32_t) i;
        }
    }
    __syncthreads();

    // Pass 2: fill remaining slots with equal-threshold ties in deterministic ascending index order.
    const int gt_count = s_write_gt;
    if (gt_count < k) {
        uint32_t local_eq = 0u;
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if (f32_to_desc_key(__ldg(scores + i)) == thresh) ++local_eq;
        }
        s_cnt[tid] = local_eq;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = (uint32_t) gt_count;
            for (int t = 0; t < 256; ++t) {
                s_off[t] = acc;
                acc += s_cnt[t];
            }
        }
        __syncthreads();
        int pos_eq = (int) s_off[tid];
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if (f32_to_desc_key(__ldg(scores + i)) == thresh) {
                if (pos_eq < k) out_ids[pos_eq++] = (int32_t) i;
            }
        }
    }
}

bool nc_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim, const uint8_t* kcache,
                       const float* kscales, int n_positions, float* scores, std::string& err, void* stream) {
    if (n_positions <= 0) return true;
    if ((idx_dim & 3) == 0 && idx_dim <= 256 && heads <= 16) {
        const size_t smem = (size_t) (heads + heads * idx_dim) * sizeof(float);
        k_indexer_scores_warp<<<(n_positions + 3) / 4, 128, smem, to_stream(stream)>>>(
            qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores);
        return check_cuda("indexer_scores_warp", err);
    }
    k_indexer_scores<<<(n_positions + 127) / 128, 128, 0, to_stream(stream)>>>(qbytes, wprime, heads, idx_dim, kcache,
                                                                               kscales, n_positions, scores);
    return check_cuda("indexer_scores", err);
}

bool nc_dsa_topk_gpu(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream) {
    if (k <= 0 || n <= 0) return true;
    const int kk = (k < n) ? k : n;
    k_dsa_topk_radix<<<1, 256, 0, to_stream(stream)>>>(scores, n, kk, out_ids);
    return check_cuda("dsa_topk_gpu", err);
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
        const int kk = (top_k < num_experts) ? top_k : num_experts;
        int picked = 0;
        float wsum = 0.0f;
        for (int j = 0; j < kk; ++j) {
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
            if (best < 0) break;
            s_used[best] = 1;
            out_ids[picked] = (int32_t) best;
            wsum += s_scores[best];
            ++picked;
        }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int j = 0; j < picked; ++j) {
            out_weights[j] = s_scores[out_ids[j]] * inv;
        }
        for (int j = picked; j < top_k; ++j) {
            out_ids[j] = 0;
            out_weights[j] = 0.0f;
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

// ============================================================================
// Phase 4b B1-B4: Batched chunked-prefill kernels (M tokens row-major [M, dim])
// ============================================================================

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_bits_to_f32(src[i]);
}

bool nc_bf16_to_f32(const uint16_t* src, float* dst, int64_t n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_bf16_to_f32<<<(int) ((n + 255) / 256), 256, 0, to_stream(stream)>>>(src, dst, n);
    return check_cuda("bf16_to_f32", err);
}

__global__ void k_wide_read_batched(const float* __restrict__ s0, const float* __restrict__ s1,
                                    const float* __restrict__ s2, int h, int m,
                                    float f0, float f1, float f2, float* __restrict__ out) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) m * h;
    if (idx < total) {
        out[idx] = f0 * s0[idx] + f1 * s1[idx] + f2 * s2[idx];
    }
}

bool nc_wide_read_batched(const float* s0, const float* s1, const float* s2, int h, int m,
                          float f0, float f1, float f2, float* out, std::string& err, void* stream) {
    const int64_t total = (int64_t) m * h;
    if (total <= 0) return true;
    k_wide_read_batched<<<(int) ((total + 255) / 256), 256, 0, to_stream(stream)>>>(s0, s1, s2, h, m, f0, f1, f2, out);
    return check_cuda("wide_read_batched", err);
}

__global__ void k_wide_write_batched(float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2,
                                     const float* __restrict__ update, int h, int m,
                                     float ret0, float ret1, float ret2, float w0, float w1, float w2) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) m * h;
    if (idx < total) {
        const float u = update[idx];
        s0[idx] = ret0 * s0[idx] + w0 * u;
        s1[idx] = ret1 * s1[idx] + w1 * u;
        s2[idx] = ret2 * s2[idx] + w2 * u;
    }
}

bool nc_wide_write_batched(float* s0, float* s1, float* s2, const float* update, int h, int m,
                           float ret0, float ret1, float ret2, float w0, float w1, float w2,
                           std::string& err, void* stream) {
    const int64_t total = (int64_t) m * h;
    if (total <= 0) return true;
    k_wide_write_batched<<<(int) ((total + 255) / 256), 256, 0, to_stream(stream)>>>(
        s0, s1, s2, update, h, m, ret0, ret1, ret2, w0, w1, w2);
    return check_cuda("wide_write_batched", err);
}

__global__ void k_rmsnorm_batched(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                  int h, float eps, float* __restrict__ out) {
    __shared__ float smem[32];
    const int t = blockIdx.x;
    const float* xt = x + (int64_t) t * h;
    float* ot = out + (int64_t) t * h;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float sum = 0.0f;
    for (int i = tid; i < h; i += blockDim.x) sum += xt[i] * xt[i];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) smem[0] = rsqrtf(v / (float) h + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < h; i += blockDim.x) ot[i] = xt[i] * inv * bf16_bits_to_f32(w[i]);
}

bool nc_rmsnorm_batched(const float* x, const uint16_t* weight, int h, int m, float eps, float* out,
                        std::string& err, void* stream) {
    if (m <= 0 || h <= 0) return true;
    k_rmsnorm_batched<<<m, 256, 0, to_stream(stream)>>>(x, weight, h, eps, out);
    return check_cuda("rmsnorm_batched", err);
}

// BF16 weight-reusing batched linear: loads each weight element once per tile of TM=16 tokens.
__global__ void k_linear_batched(const float* __restrict__ x, const uint16_t* __restrict__ W,
                                 int in, int out, int m, float* __restrict__ y) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const int m_base = blockIdx.y * 16;
    const int m_take = (m - m_base < 16) ? (m - m_base) : 16;
    const uint16_t* row = W + (int64_t) o * in;
    float acc[16];
    #pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float wv = bf16_bits_to_f32(__ldg(row + i));
        for (int t = 0; t < m_take; ++t) {
            acc[t] += wv * x[(int64_t) (m_base + t) * in + i];
        }
    }
    for (int t = 0; t < m_take; ++t) {
        y[(int64_t) (m_base + t) * out + o] = acc[t];
    }
}

bool nc_linear_batched_strided(const float* x, const uint16_t* W, int in, int out, int m, float* y, int ldy,
                               std::string& err, void* stream) {
    if (m <= 0 || out <= 0) return true;
    if (m >= 2) {
        if (nc_cublas_linear_bf16(x, W, in, out, m, y, ldy, err, stream)) return true;
        err.clear();
    }
    for (int t = 0; t < m; ++t) {
        if (!nc_linear(x + (int64_t) t * in, W, in, out, y + (int64_t) t * ldy, err, stream)) return false;
    }
    return true;
}

bool nc_linear_batched(const float* x, const uint16_t* W, int in, int out, int m, float* y,
                       std::string& err, void* stream) {
    if (m <= 0 || out <= 0) return true;
    if (m == 1) return nc_linear(x, W, in, out, y, err, stream);
    if (nc_cublas_linear_bf16(x, W, in, out, m, y, out, err, stream)) return true;
    err.clear();
    const dim3 grid((out + 127) / 128, (m + 15) / 16);
    k_linear_batched<<<grid, 128, 0, to_stream(stream)>>>(x, W, in, out, m, y);
    return check_cuda("linear_batched", err);
}

bool nc_linear_mxfp8_batched(const float* x, const uint8_t* Wq, const uint8_t* Ws, int in, int out, int m, float* y,
                             std::string& err, void* stream) {
    if (m <= 0 || out <= 0) return true;
    if (m >= 2) {
        NcCublasState& st = nc_cublas_state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.init(stream)) {
            const size_t x_n = (size_t) m * (size_t) in;
            const size_t w_n = (size_t) out * (size_t) in;
            if (st.ensure_x(x_n) && st.ensure_w(w_n)) {
                const int64_t total_blocks = (int64_t) m * (in >> 5);
                k_mxfp8_quant_act_to_bf16<<<(int) ((total_blocks + 7) / 8), 256, 0, to_stream(stream)>>>(
                    x, total_blocks, st.x_bf16);
                if (!check_cuda("mxfp8_quant_act_to_bf16", err)) return false;
                const int64_t total_vec4 = (int64_t) w_n / 4;
                k_dequant_mxfp8_to_bf16<<<(int) ((total_vec4 + 255) / 256), 256, 0, to_stream(stream)>>>(
                    Wq, Ws, in, total_vec4, st.w_bf16);
                if (!check_cuda("dequant_mxfp8_to_bf16", err)) return false;
                if (nc_cublas_gemm_prepared(st, st.w_bf16, in, out, m, y, out, err)) return true;
                err.clear();
            }
        }
    }
    return false;
}

__global__ void k_moe_router_topk_batched(const float* __restrict__ logits, const float* __restrict__ biases,
                                          int num_experts, int top_k, float routed_scale,
                                          int32_t* __restrict__ out_ids, float* __restrict__ out_weights) {
    extern __shared__ float smem[];
    float* s_scores = smem;
    float* s_keys = smem + num_experts;
    int32_t* s_used = reinterpret_cast<int32_t*>(s_keys + num_experts);

    const int tok = blockIdx.x;
    const float* lt = logits + (int64_t) tok * num_experts;
    int32_t* oid = out_ids + (int64_t) tok * top_k;
    float* ow = out_weights + (int64_t) tok * top_k;

    const int tid = threadIdx.x;
    for (int i = tid; i < num_experts; i += blockDim.x) {
        const float sc = 1.0f / (1.0f + expf(-lt[i]));
        s_scores[i] = sc;
        s_keys[i] = sc + biases[i];
        s_used[i] = 0;
    }
    __syncthreads();
    if (tid == 0) {
        const int kk = (top_k < num_experts) ? top_k : num_experts;
        int picked = 0;
        float wsum = 0.0f;
        for (int j = 0; j < kk; ++j) {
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
            if (best < 0) break;
            s_used[best] = 1;
            oid[picked] = (int32_t) best;
            wsum += s_scores[best];
            ++picked;
        }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int j = 0; j < picked; ++j) {
            ow[j] = s_scores[oid[j]] * inv;
        }
        for (int j = picked; j < top_k; ++j) {
            oid[j] = 0;
            ow[j] = 0.0f;
        }
    }
}

bool nc_moe_router_topk_batched(const float* logits, const float* biases, int num_experts, int top_k,
                                float routed_scale, int m, int32_t* out_ids, float* out_weights,
                                std::string& err, void* stream) {
    if (m <= 0 || num_experts <= 0 || top_k <= 0) return true;
    const size_t smem_bytes = (size_t) num_experts * (2 * sizeof(float) + sizeof(int32_t));
    const int threads = (num_experts >= 256) ? 256 : 128;
    k_moe_router_topk_batched<<<m, threads, smem_bytes, to_stream(stream)>>>(
        logits, biases, num_experts, top_k, routed_scale, out_ids, out_weights);
    return check_cuda("moe_router_topk_batched", err);
}

__global__ void k_gather_rows(const float* __restrict__ src, const int32_t* __restrict__ ids,
                              int dim, int count, float* __restrict__ dst) {
    const int r = (int) blockIdx.y;
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (r >= count || d >= dim) return;
    const int32_t tok = __ldg(ids + r);
    dst[(int64_t) r * dim + d] = __ldg(src + (int64_t) tok * dim + d);
}

bool nc_gather_rows(const float* src, const int32_t* ids, int dim, int count, float* dst,
                    std::string& err, void* stream) {
    if (dim <= 0 || count <= 0) return true;
    dim3 grid((unsigned) ((dim + 255) / 256), (unsigned) count);
    k_gather_rows<<<grid, 256, 0, to_stream(stream)>>>(src, ids, dim, count, dst);
    return check_cuda("gather_rows", err);
}

// Within a single expert bucket, top-k guarantees all ids[r] are distinct tokens (disjoint rows of dst),
// so parallelizing across r has ZERO races, ZERO atomics, and is 100% bitwise identical to serial accumulation.
__global__ void k_scatter_add_rows(float* __restrict__ dst, const float* __restrict__ src,
                                   const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                   int dim, int count) {
    const int r = (int) blockIdx.y;
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (r >= count || d >= dim) return;
    const int32_t tok = __ldg(ids + r);
    const float w = __ldg(weights + r);
    dst[(int64_t) tok * dim + d] += w * __ldg(src + (int64_t) r * dim + d);
}

bool nc_scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights,
                         int dim, int count, std::string& err, void* stream) {
    if (dim <= 0 || count <= 0) return true;
    dim3 grid((unsigned) ((dim + 255) / 256), (unsigned) count);
    k_scatter_add_rows<<<grid, 256, 0, to_stream(stream)>>>(dst, src, ids, weights, dim, count);
    return check_cuda("scatter_add_rows", err);
}

bool nc_mxfp4_linear_codestrips_batched(const slender::kernels::IntGroups& desc,
                                        const slender::kernels::StripLayout& layout,
                                        const uint8_t* d_buf, const float* d_x, int m, int out, float* d_y,
                                        std::string& err, void* stream) {
    (void) out;
    if (m <= 0) return true;
    if (m <= 8) {
        return slender::kernels::cs_cuda_gemm_4bit_w4a16(desc, layout, d_buf, d_x, m, d_y, stream, err);
    }
    {
        NcCublasState& st = nc_cublas_state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (st.init(stream)) {
            const size_t x_n = (size_t) m * (size_t) layout.cols;
            const size_t w_n = (size_t) layout.rows * (size_t) layout.cols;
            if (st.ensure_x(x_n) && st.ensure_w(w_n)) {
                k_f32_to_bf16<<<(int) ((x_n + 255) / 256), 256, 0, to_stream(stream)>>>(
                    d_x, st.x_bf16, (int64_t) x_n);
                if (!check_cuda("f32_to_bf16", err)) return false;
                k_dequant_col4_mxfp4_to_bf16<<<(unsigned) layout.strips, 256, 0, to_stream(stream)>>>(
                    d_buf + layout.low_codes_off, d_buf + layout.scales_off,
                    layout.rows, layout.cols, layout.chunks, layout.groups, st.w_bf16);
                if (!check_cuda("dequant_col4_mxfp4_to_bf16", err)) return false;
                if (nc_cublas_gemm_prepared(st, st.w_bf16, (int) layout.cols, (int) layout.rows, m, d_y,
                                            (int) layout.rows, err)) {
                    return true;
                }
                err.clear();
            }
        }
    }
    return slender::kernels::cs_cuda_gemm_mxfp4_tiled_w4a16(desc, layout, d_buf, d_x, m, d_y, stream, err);
}

// ============================================================================
// NC-1: Lossless 12-bit BF16 exponent-palette (pal12_opt) + sparse CSR escapes
// ============================================================================

namespace {

__device__ __forceinline__ bool any_nibble_15(uint32_t v) {
    const uint32_t inv = ~v;
    const uint32_t t = (((inv & 0x77777777u) + 0x77777777u) | inv) & 0x88888888u;
    return t != 0x88888888u;
}

__device__ __forceinline__ uint32_t lookup_esc_exp32(const uint32_t* __restrict__ esc_off,
                                                     const uint32_t* __restrict__ esc_col,
                                                     const uint8_t* __restrict__ esc_exp,
                                                     int row,
                                                     uint32_t col) {
    const uint32_t lo = esc_off[row];
    const uint32_t hi = esc_off[row + 1];
    for (uint32_t idx = lo; idx < hi; ++idx) {
        if (esc_col[idx] == col) return static_cast<uint32_t>(esc_exp[idx]) << 23;
    }
    return 0u;
}

__device__ __forceinline__ float pal12_dot8(uint2 smv, uint32_t ew,
                                            const uint32_t* __restrict__ s_pal32,
                                            const uint32_t* __restrict__ esc_off,
                                            const uint32_t* __restrict__ esc_col,
                                            const uint8_t* __restrict__ esc_exp,
                                            int row, int k_base,
                                            float4 x0, float4 x1, float acc) {
    const float xf[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    if (!any_nibble_15(ew)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.x >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | s_pal32[c];
            acc = fmaf(__uint_as_float(bits), xf[j], acc);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.y >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> ((j + 4) * 4)) & 0x0Fu;
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | s_pal32[c];
            acc = fmaf(__uint_as_float(bits), xf[4 + j], acc);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.x >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
            const uint32_t exp_bits = (c < 15u)
                                          ? s_pal32[c]
                                          : lookup_esc_exp32(esc_off, esc_col, esc_exp, row, (uint32_t) (k_base + j));
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | exp_bits;
            acc = fmaf(__uint_as_float(bits), xf[j], acc);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.y >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> ((j + 4) * 4)) & 0x0Fu;
            const uint32_t exp_bits = (c < 15u)
                                          ? s_pal32[c]
                                          : lookup_esc_exp32(esc_off, esc_col, esc_exp, row,
                                                             (uint32_t) (k_base + 4 + j));
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | exp_bits;
            acc = fmaf(__uint_as_float(bits), xf[4 + j], acc);
        }
    }
    return acc;
}

// Bitwise-exact match to k_bf16_gemv_warp_vec8 (same k = lane*8, stride 256, fmaf order, warp shuffle).
__global__ void __launch_bounds__(128)
k_bf16_gemv_pal12_opt(const uint8_t* __restrict__ sm,
                      const uint8_t* __restrict__ e4,
                      const uint32_t* __restrict__ pal32,
                      const uint32_t* __restrict__ esc_off,
                      const uint32_t* __restrict__ esc_col,
                      const uint8_t* __restrict__ esc_exp,
                      const float* __restrict__ x,
                      float* __restrict__ y,
                      int in_dim,
                      int out_dim) {
    __shared__ uint32_t s_pal32[16];
    if (threadIdx.x < 16) s_pal32[threadIdx.x] = pal32[threadIdx.x];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= out_dim) return;

    const int64_t row_off = (int64_t) row * in_dim;
    const uint8_t* sm_row = sm + row_off;
    const uint8_t* e4_row = e4 + (row_off >> 1);

    float acc = 0.0f;
    for (int k = lane * 8; k < in_dim; k += 256) {
        const uint2 smv = __ldg(reinterpret_cast<const uint2*>(sm_row + k));
        const uint32_t ew = __ldg(reinterpret_cast<const uint32_t*>(e4_row + (k >> 1)));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + k + 4));
        acc = pal12_dot8(smv, ew, s_pal32, esc_off, esc_col, esc_exp, row, k, x0, x1, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Bitwise-exact match to k_bf16_gemv_split256 (same k = tid*8, stride 2048, fmaf order, s_red[8] reduction).
__global__ void __launch_bounds__(256)
k_bf16_gemv_pal12_split256(const uint8_t* __restrict__ sm,
                           const uint8_t* __restrict__ e4,
                           const uint32_t* __restrict__ pal32,
                           const uint32_t* __restrict__ esc_off,
                           const uint32_t* __restrict__ esc_col,
                           const uint8_t* __restrict__ esc_exp,
                           const float* __restrict__ x,
                           float* __restrict__ y,
                           int in_dim,
                           int out_dim) {
    __shared__ uint32_t s_pal32[16];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;
    if (tid < 16) s_pal32[tid] = pal32[tid];
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= out_dim) return;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int64_t row_off = (int64_t) row * in_dim;
    const uint8_t* sm_row = sm + row_off;
    const uint8_t* e4_row = e4 + (row_off >> 1);

    float acc = 0.0f;
    for (int k = tid * 8; k < in_dim; k += 2048) {
        const uint2 smv = __ldg(reinterpret_cast<const uint2*>(sm_row + k));
        const uint32_t ew = __ldg(reinterpret_cast<const uint32_t*>(e4_row + (k >> 1)));
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x + k));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x + k + 4));
        acc = pal12_dot8(smv, ew, s_pal32, esc_off, esc_col, esc_exp, row, k, x0, x1, acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) y[row] = v;
    }
}

// Vectorized row-major pal12 -> BF16 unpack (8 weights/thread, zero 64-bit integer div, SWAR escape-free fast path).
__global__ void __launch_bounds__(128)
k_pal12_unpack_to_bf16(const uint8_t* __restrict__ sm,
                       const uint8_t* __restrict__ e4,
                       const uint32_t* __restrict__ pal32,
                       const uint32_t* __restrict__ esc_off,
                       const uint32_t* __restrict__ esc_col,
                       const uint8_t* __restrict__ esc_exp,
                       uint16_t* __restrict__ out_bf16,
                       int in_dim,
                       int out_dim) {
    __shared__ uint8_t s_pal8[16];
    if (threadIdx.x < 16) s_pal8[threadIdx.x] = (uint8_t) (pal32[threadIdx.x] >> 23);
    __syncthreads();

    const int row = blockIdx.y;
    if (row >= out_dim) return;
    const int vec8 = in_dim >> 3;
    const int64_t row_off = (int64_t) row * in_dim;
    const uint2* sm8 = reinterpret_cast<const uint2*>(sm + row_off);
    const uint32_t* e4_4 = reinterpret_cast<const uint32_t*>(e4 + (row_off >> 1));
    uint4* dst16 = reinterpret_cast<uint4*>(out_bf16 + row_off);

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec8; i += gridDim.x * blockDim.x) {
        const uint2 smv = __ldg(sm8 + i);
        const uint32_t ew = __ldg(e4_4 + i);
        uint16_t out8[8];
        if (!any_nibble_15(ew)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t smb = (smv.x >> (j * 8)) & 0xFFu;
                const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
                out8[j] = (uint16_t) ((((smb & 0x80u)) << 8) | (((uint32_t) s_pal8[c]) << 7) | (smb & 0x7Fu));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t smb = (smv.y >> (j * 8)) & 0xFFu;
                const uint32_t c = (ew >> ((j + 4) * 4)) & 0x0Fu;
                out8[4 + j] = (uint16_t) ((((smb & 0x80u)) << 8) | (((uint32_t) s_pal8[c]) << 7) | (smb & 0x7Fu));
            }
        } else {
            const uint32_t col_base = (uint32_t) (i << 3);
            const uint32_t lo = esc_off[row];
            const uint32_t hi = esc_off[row + 1];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sw = (j < 4) ? smv.x : smv.y;
                const uint32_t smb = (sw >> ((j & 3) * 8)) & 0xFFu;
                const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
                uint8_t exp8 = 0;
                if (c < 15u) {
                    exp8 = s_pal8[c];
                } else {
                    const uint32_t col = col_base + (uint32_t) j;
                    for (uint32_t k = lo; k < hi; ++k) {
                        if (esc_col[k] == col) {
                            exp8 = esc_exp[k];
                            break;
                        }
                    }
                }
                out8[j] = (uint16_t) ((((smb & 0x80u)) << 8) | (((uint32_t) exp8) << 7) | (smb & 0x7Fu));
            }
        }
        uint4 pack;
        pack.x = ((uint32_t) out8[0]) | (((uint32_t) out8[1]) << 16);
        pack.y = ((uint32_t) out8[2]) | (((uint32_t) out8[3]) << 16);
        pack.z = ((uint32_t) out8[4]) | (((uint32_t) out8[5]) << 16);
        pack.w = ((uint32_t) out8[6]) | (((uint32_t) out8[7]) << 16);
        dst16[i] = pack;
    }
}

}  // namespace

bool nc_pal12_pack(const uint16_t* w_bf16, int in, int out, NcPal12Host& dst, std::string& err) {
    if (w_bf16 == nullptr || in <= 0 || out <= 0 || (in % 16) != 0) {
        err = "NEMOCHONK pal12_pack: invalid shape (in must be a positive multiple of 16)";
        return false;
    }
    const size_t n = (size_t) in * (size_t) out;
    // 1. Histogram all 256 exponents.
    int64_t hist[256] = {};
    for (size_t i = 0; i < n; ++i) {
        ++hist[(w_bf16[i] >> 7) & 0xFFu];
    }
    // 2. Pick top-15 exponents.
    int order[256];
    for (int e = 0; e < 256; ++e) order[e] = e;
    std::partial_sort(order, order + 15, order + 256,
                      [&](int a, int b) { return hist[a] != hist[b] ? hist[a] > hist[b] : a < b; });
    uint8_t exp_to_code[256];
    std::memset(exp_to_code, 15, sizeof(exp_to_code));
    std::memset(dst.pal32, 0, sizeof(dst.pal32));
    for (int c = 0; c < 15; ++c) {
        const uint8_t e = (uint8_t) order[c];
        exp_to_code[e] = (uint8_t) c;
        dst.pal32[c] = ((uint32_t) e) << 23;
    }
    // 3. Encode sm, e4, and sparse CSR escapes.
    dst.in = in;
    dst.out = out;
    dst.sm.resize(n);
    dst.e4.assign(n >> 1, 0u);
    dst.esc_off.assign((size_t) out + 1, 0u);
    dst.esc_col.clear();
    dst.esc_exp.clear();
    for (int r = 0; r < out; ++r) {
        dst.esc_off[(size_t) r] = (uint32_t) dst.esc_col.size();
        const size_t row_off = (size_t) r * (size_t) in;
        for (int c = 0; c < in; ++c) {
            const uint16_t b = w_bf16[row_off + (size_t) c];
            const uint8_t exp8 = (uint8_t) ((b >> 7) & 0xFFu);
            const uint8_t smb = (uint8_t) (((b >> 8) & 0x80u) | (b & 0x7Fu));
            dst.sm[row_off + (size_t) c] = smb;
            const uint8_t code = exp_to_code[exp8];
            if ((c & 1) == 0) {
                dst.e4[(row_off + (size_t) c) >> 1] = code;
            } else {
                dst.e4[(row_off + (size_t) c) >> 1] |= (uint8_t) (code << 4);
            }
            if (code == 15u) {
                dst.esc_col.push_back((uint32_t) c);
                dst.esc_exp.push_back(exp8);
            }
        }
    }
    dst.esc_off[(size_t) out] = (uint32_t) dst.esc_col.size();
    return true;
}

bool nc_linear_pal12(const float* x, const NcPal12Dev& W, float* y, std::string& err, void* stream) {
    if (!W.valid() || W.in <= 0 || W.out <= 0 || (W.in % 16) != 0) {
        err = "NEMOCHONK linear_pal12: invalid matrix";
        return false;
    }
    if (W.out <= 128 && W.in >= 512) {
        k_bf16_gemv_pal12_split256<<<W.out, 256, 0, to_stream(stream)>>>(
            W.sm, W.e4, W.pal32, W.esc_off, W.esc_col, W.esc_exp, x, y, W.in, W.out);
    } else {
        const int blocks = (W.out + 3) / 4;
        k_bf16_gemv_pal12_opt<<<blocks, 128, 0, to_stream(stream)>>>(
            W.sm, W.e4, W.pal32, W.esc_off, W.esc_col, W.esc_exp, x, y, W.in, W.out);
    }
    return check_cuda("linear_pal12", err);
}

bool nc_pal12_unpack_to_bf16(const NcPal12Dev& W, uint16_t* out_bf16, std::string& err, void* stream) {
    if (!W.valid() || out_bf16 == nullptr || W.in <= 0 || W.out <= 0 || (W.in % 16) != 0) {
        err = "NEMOCHONK pal12_unpack_to_bf16: invalid matrix";
        return false;
    }
    const int vec8 = W.in >> 3;
    const int gx = std::max(1, (vec8 + 127) / 128);
    dim3 grid((unsigned) gx, (unsigned) W.out);
    k_pal12_unpack_to_bf16<<<grid, 128, 0, to_stream(stream)>>>(
        W.sm, W.e4, W.pal32, W.esc_off, W.esc_col, W.esc_exp, out_bf16, W.in, W.out);
    return check_cuda("pal12_unpack_to_bf16", err);
}

// ============================================================================
// NC-2b: Batched GDP sequence prefill (eliminates 6*C serial kernel launches)
// ============================================================================

namespace {

__global__ void k_causal_conv_silu_batched(const float* __restrict__ x, int ld_x,
                                           const uint16_t* __restrict__ w, float* __restrict__ state,
                                           int conv_dim, int K, int m, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    const uint16_t* wc = w + (size_t) c * K;
    float* sc = state + (size_t) c * (K - 1);
    float hist[8];
    const int km1 = K - 1;
    const float w_last = bf16_bits_to_f32(wc[km1]);
    float wk[8];
    for (int j = 0; j < km1; ++j) {
        hist[j] = sc[j];
        wk[j] = bf16_bits_to_f32(wc[j]);
    }
    for (int t = 0; t < m; ++t) {
        const float xt = x[(int64_t) t * ld_x + c];
        float y = w_last * xt;
        for (int j = 0; j < km1; ++j) y += wk[j] * hist[j];
        for (int j = 0; j < km1 - 1; ++j) hist[j] = hist[j + 1];
        if (km1 > 0) hist[km1 - 1] = xt;
        out[(int64_t) t * conv_dim + c] = siluf_(y);
    }
    for (int j = 0; j < km1; ++j) sc[j] = hist[j];
}

__global__ void k_gdp_l2norm_gates_batched(const float* __restrict__ gconv,
                                           const float* __restrict__ gdecay_in,
                                           const float* __restrict__ gbeta_in,
                                           const uint16_t* __restrict__ dt_bias,
                                           const uint16_t* __restrict__ A_log,
                                           int heads, int H, int qk, int vdim, int conv_dim, int m,
                                           float qscale, float eps,
                                           float* __restrict__ gqn_out, float* __restrict__ gkn_out,
                                           float* __restrict__ gg_out, float* __restrict__ gbeta_out) {
    const int t = blockIdx.x;
    if (t >= m) return;
    const int tid = threadIdx.x;
    const int q_dim = heads * qk;
    const int k_rows = heads * H;
    const int total_norm_rows = heads + k_rows;
    const float* conv_t = gconv + (int64_t) t * conv_dim;
    for (int r = tid; r < total_norm_rows; r += blockDim.x) {
        const bool is_q = (r < heads);
        const float* xr = is_q ? (conv_t + (size_t) r * qk) : (conv_t + q_dim + (size_t) (r - heads) * qk);
        float s = 0.0f;
        for (int d = 0; d < qk; ++d) s += xr[d] * xr[d];
        const float inv = rsqrtf(s + eps) * (is_q ? qscale : 1.0f);
        float* orow = is_q ? (gqn_out + (int64_t) t * q_dim + (size_t) r * qk)
                           : (gkn_out + (int64_t) t * (k_rows * qk) + (size_t) (r - heads) * qk);
        for (int d = 0; d < qk; ++d) orow[d] = xr[d] * inv;
    }
    for (int i = tid; i < heads; i += blockDim.x) {
        const float z = gdecay_in[(int64_t) t * heads + i] + bf16_bits_to_f32(dt_bias[i]);
        const float sp = z > 20.0f ? z : log1pf(expf(z));
        gg_out[(int64_t) t * heads + i] = -expf(bf16_bits_to_f32(A_log[i])) * sp;
    }
    for (int i = tid; i < k_rows; i += blockDim.x) {
        gbeta_out[(int64_t) t * k_rows + i] = sigmoidf_(gbeta_in[(int64_t) t * k_rows + i]);
    }
}

// One warp per (head, vdim) column keeps state[0..qk-1] 100% in registers across all m tokens!
__global__ void k_gdp_recurrence_batched_warp(const float* __restrict__ qn,
                                              const float* __restrict__ kn,
                                              const float* __restrict__ v_base, int ld_v,
                                              const float* __restrict__ g,
                                              const float* __restrict__ beta,
                                              float* __restrict__ state,
                                              int heads, int H, int qk, int vdim, int m,
                                              float* __restrict__ out) {
    const int warp_global = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int total_cols = heads * vdim;
    if (warp_global >= total_cols) return;
    const int h = warp_global / vdim;
    const int vd = warp_global - h * vdim;
    const int q_stride = heads * qk;
    const int k_stride = heads * H * qk;
    const int b_stride = heads * H;

    float* srow = state + ((size_t) h * vdim + vd) * qk;
    constexpr int kMaxRegs = 8;  // supports up to qk = 256 (qk=128 uses 4 floats/lane)
    float r[kMaxRegs];
    const int n_regs = (qk + 31) >> 5;
    for (int i = 0; i < n_regs; ++i) {
        const int k = i * 32 + lane;
        r[i] = (k < qk) ? srow[k] : 0.0f;
    }

    for (int t = 0; t < m; ++t) {
        const float decay = expf(g[(int64_t) t * heads + h]);
        for (int i = 0; i < n_regs; ++i) r[i] *= decay;
        for (int j = 0; j < H; ++j) {
            const float* kptr = kn + (int64_t) t * k_stride + ((size_t) h * H + j) * qk;
            float dot = 0.0f;
            float kv[kMaxRegs];
            for (int i = 0; i < n_regs; ++i) {
                const int k = i * 32 + lane;
                kv[i] = (k < qk) ? __ldg(kptr + k) : 0.0f;
                dot = fmaf(r[i], kv[i], dot);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            const float v_val = __ldg(v_base + (int64_t) t * ld_v + ((size_t) h * H + j) * vdim + vd);
            const float bv = (v_val - dot) * __ldg(beta + (int64_t) t * b_stride + h * H + j);
            for (int i = 0; i < n_regs; ++i) r[i] = fmaf(bv, kv[i], r[i]);
        }
        const float* qptr = qn + (int64_t) t * q_stride + (size_t) h * qk;
        float o = 0.0f;
        for (int i = 0; i < n_regs; ++i) {
            const int k = i * 32 + lane;
            const float qv = (k < qk) ? __ldg(qptr + k) : 0.0f;
            o = fmaf(r[i], qv, o);
        }
        for (int off = 16; off > 0; off >>= 1) o += __shfl_down_sync(0xFFFFFFFFu, o, off);
        if (lane == 0) out[(int64_t) t * (heads * vdim) + h * vdim + vd] = o;
    }

    for (int i = 0; i < n_regs; ++i) {
        const int k = i * 32 + lane;
        if (k < qk) srow[k] = r[i];
    }
}

__global__ void k_rmsnorm_gated_batched(const float* __restrict__ y, const float* __restrict__ gate,
                                        const uint16_t* __restrict__ weight, int heads, int vdim,
                                        float eps, float* __restrict__ out) {
    extern __shared__ float smem[];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int vd = threadIdx.x;
    if (h >= heads || vd >= vdim) return;
    const int64_t off = (int64_t) t * (heads * vdim) + h * vdim + vd;
    const float x = y[off] * siluf_(gate[off]);
    smem[vd] = x * x;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (vd < s) smem[vd] += smem[vd + s];
        __syncthreads();
    }
    const float mean = smem[0] / (float) vdim;
    out[off] = x * rsqrtf(mean + eps) * bf16_bits_to_f32(weight[h * vdim + vd]);
}

}  // namespace

bool nc_causal_conv_silu_batched(const float* x, int ld_x, const uint16_t* w, float* state, int conv_dim, int K,
                                 int m, float* out, std::string& err, void* stream) {
    if (m <= 0 || conv_dim <= 0) return true;
    if (K < 1 || K > 9) {
        for (int t = 0; t < m; ++t) {
            if (!nc_causal_conv_silu(x + (int64_t) t * ld_x, w, state, conv_dim, K,
                                     out + (int64_t) t * conv_dim, err, stream))
                return false;
        }
        return true;
    }
    k_causal_conv_silu_batched<<<(conv_dim + 127) / 128, 128, 0, to_stream(stream)>>>(
        x, ld_x, w, state, conv_dim, K, m, out);
    return check_cuda("causal_conv_silu_batched", err);
}

bool nc_gdp_l2norm_gates_batched(const float* gconv, const float* gdecay_in, const float* gbeta_in,
                                 const uint16_t* dt_bias, const uint16_t* A_log,
                                 int heads, int H, int qk, int vdim, int conv_dim, int m,
                                 float qscale, float eps,
                                 float* gqn_out, float* gkn_out, float* gg_out, float* gbeta_out,
                                 std::string& err, void* stream) {
    (void) vdim;
    if (m <= 0) return true;
    k_gdp_l2norm_gates_batched<<<m, 128, 0, to_stream(stream)>>>(
        gconv, gdecay_in, gbeta_in, dt_bias, A_log, heads, H, qk, vdim, conv_dim, m, qscale, eps,
        gqn_out, gkn_out, gg_out, gbeta_out);
    return check_cuda("gdp_l2norm_gates_batched", err);
}

// Phase 1b+: 8-warp shared-head vectorized float4 GDP recurrence for qk=128.
// All 8 warps in a block share the exact same head `h`, loading K/Q/g/beta ONCE into shared memory
// and keeping state[0..127] in 1 float4 register per lane (4x fewer loads, 8x fewer global K/Q reads).
__global__ void k_gdp_recurrence_batched_sh128(const float* __restrict__ qn,
                                               const float* __restrict__ kn,
                                               const float* __restrict__ v_base, int ld_v,
                                               const float* __restrict__ g,
                                               const float* __restrict__ beta,
                                               float* __restrict__ state,
                                               int heads, int H, int qk, int vdim, int m,
                                               float* __restrict__ out) {
    constexpr int kWarps = 8;
    const int h = (int) blockIdx.x;
    const int vd_base = (int) blockIdx.y * kWarps;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int vd = vd_base + warp;
    const bool valid_vd = (h < heads && vd < vdim);
    const int q_stride = heads * 128;
    const int k_stride = heads * H * 128;
    const int b_stride = heads * H;

    // Shared cache for 1 token's Q, K[H], decay, beta[H] (H <= 4): ~2.1 KiB.
    __shared__ float4 s_k[4][32];
    __shared__ float4 s_q[32];
    __shared__ float s_beta[4];
    __shared__ float s_decay;

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* srow4 = nullptr;
    if (valid_vd) {
        srow4 = reinterpret_cast<float4*>(state + ((size_t) h * vdim + vd) * 128);
        r = srow4[lane];
    }

    for (int t = 0; t < m; ++t) {
        // Cooperatively load token t's Q, K[0..H-1], g, beta into shared memory ONCE for all 8 warps.
        if (threadIdx.x == 0) {
            s_decay = expf(__ldg(g + (int64_t) t * heads + h));
        }
        if ((int) threadIdx.x < H) {
            s_beta[threadIdx.x] = __ldg(beta + (int64_t) t * b_stride + h * H + threadIdx.x);
        }
        if (warp == 0) {
            s_q[lane] = __ldg(reinterpret_cast<const float4*>(qn + (int64_t) t * q_stride + (size_t) h * 128) + lane);
        } else if (warp <= H) {
            const int j = warp - 1;
            const float* kptr = kn + (int64_t) t * k_stride + ((size_t) h * H + j) * 128;
            s_k[j][lane] = __ldg(reinterpret_cast<const float4*>(kptr) + lane);
        }
        __syncthreads();

        if (valid_vd) {
            const float dec = s_decay;
            r.x *= dec;
            r.y *= dec;
            r.z *= dec;
            r.w *= dec;
            for (int j = 0; j < H; ++j) {
                const float4 kv = s_k[j][lane];
                float dot = r.x * kv.x + r.y * kv.y + r.z * kv.z + r.w * kv.w;
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                const float v_val = __ldg(v_base + (int64_t) t * ld_v + ((size_t) h * H + j) * vdim + vd);
                const float bv = (v_val - dot) * s_beta[j];
                r.x = fmaf(bv, kv.x, r.x);
                r.y = fmaf(bv, kv.y, r.y);
                r.z = fmaf(bv, kv.z, r.z);
                r.w = fmaf(bv, kv.w, r.w);
            }
            const float4 qv = s_q[lane];
            float o = r.x * qv.x + r.y * qv.y + r.z * qv.z + r.w * qv.w;
            for (int off = 16; off > 0; off >>= 1) o += __shfl_down_sync(0xFFFFFFFFu, o, off);
            if (lane == 0) out[(int64_t) t * (heads * vdim) + h * vdim + vd] = o;
        }
        __syncthreads();
    }

    if (valid_vd) {
        srow4[lane] = r;
    }
}

bool nc_gdp_recurrence_batched(const float* qn, const float* kn, const float* v_base, int ld_v,
                               const float* g, const float* beta,
                               float* state, int heads, int H, int qk, int vdim, int m,
                               float* out, std::string& err, void* stream) {
    if (m <= 0 || heads <= 0 || vdim <= 0) return true;
    if (qk > 256) {
        err = "NEMOCHONK gdp_recurrence_batched: qk > 256 unsupported";
        return false;
    }
    if (qk == 128 && H >= 1 && H <= 4 && (vdim % 8) == 0) {
        dim3 grid((unsigned) heads, (unsigned) (vdim / 8));
        k_gdp_recurrence_batched_sh128<<<grid, 256, 0, to_stream(stream)>>>(
            qn, kn, v_base, ld_v, g, beta, state, heads, H, qk, vdim, m, out);
        return check_cuda("gdp_recurrence_batched_sh128", err);
    }
    const int total_cols = heads * vdim;
    const int warps_per_block = 4;
    const int blocks = (total_cols + warps_per_block - 1) / warps_per_block;
    k_gdp_recurrence_batched_warp<<<blocks, warps_per_block * 32, 0, to_stream(stream)>>>(
        qn, kn, v_base, ld_v, g, beta, state, heads, H, qk, vdim, m, out);
    return check_cuda("gdp_recurrence_batched", err);
}

bool nc_rmsnorm_gated_batched(const float* y, const float* gate, const uint16_t* weight,
                              int heads, int vdim, int m, float eps, float* out,
                              std::string& err, void* stream) {
    if (m <= 0 || heads <= 0 || vdim <= 0) return true;
    int threads = 1;
    while (threads < vdim) threads <<= 1;
    dim3 grid((unsigned) heads, (unsigned) m);
    k_rmsnorm_gated_batched<<<grid, threads, (size_t) threads * sizeof(float), to_stream(stream)>>>(
        y, gate, weight, heads, vdim, eps, out);
    return check_cuda("rmsnorm_gated_batched", err);
}

// ============================================================================
// NC-2b: Tiled batched DSA indexer scoring + multi-CTA parallel radix top-k
// ============================================================================

namespace {

template <int kTileQ>
__global__ void k_indexer_scores_batched(const uint8_t* __restrict__ qbytes_tile,
                                         const float* __restrict__ wprime_tile,
                                         int heads, int idx_dim,
                                         const uint8_t* __restrict__ kcache,
                                         const float* __restrict__ kscales,
                                         int tq, int base_pos, int ld_scores,
                                         float* __restrict__ scores_tile) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int max_pos = base_pos + tq;
    if (s >= max_pos) return;
    const uint8_t* krow = kcache + (size_t) s * idx_dim;
    const float ks = __ldg(kscales + s);

    float sums[kTileQ];
    #pragma unroll
    for (int t = 0; t < kTileQ; ++t) sums[t] = 0.0f;

    const int q_stride_b = heads * idx_dim;
    for (int h = 0; h < heads; ++h) {
        float dots[kTileQ];
        #pragma unroll
        for (int t = 0; t < kTileQ; ++t) dots[t] = 0.0f;

        int d = 0;
        for (; d + 3 < idx_dim; d += 4) {
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(krow + d));
            float kf0, kf1, kf2, kf3;
            unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
            #pragma unroll
            for (int t = 0; t < kTileQ; ++t) {
                if (t < tq && s <= base_pos + t) {
                    const uint8_t* qrow = qbytes_tile + (size_t) t * q_stride_b + (size_t) h * idx_dim + d;
                    const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(qrow));
                    float qf0, qf1, qf2, qf3;
                    unpack_e4m3x4(q4, qf0, qf1, qf2, qf3);
                    dots[t] = fmaf(qf0, kf0, dots[t]);
                    dots[t] = fmaf(qf1, kf1, dots[t]);
                    dots[t] = fmaf(qf2, kf2, dots[t]);
                    dots[t] = fmaf(qf3, kf3, dots[t]);
                }
            }
        }
        for (; d < idx_dim; ++d) {
            const float kv = e4m3_to_f32(krow[d]);
            #pragma unroll
            for (int t = 0; t < kTileQ; ++t) {
                if (t < tq && s <= base_pos + t) {
                    const uint8_t* qrow = qbytes_tile + (size_t) t * q_stride_b + (size_t) h * idx_dim + d;
                    dots[t] += e4m3_to_f32(*qrow) * kv;
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < kTileQ; ++t) {
            if (t < tq && dots[t] > 0.0f) {
                sums[t] += __ldg(wprime_tile + (size_t) t * heads + h) * dots[t];
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < kTileQ; ++t) {
        if (t < tq && s <= base_pos + t) {
            scores_tile[(int64_t) t * ld_scores + s] = ks * sums[t];
        }
    }
}

__global__ void __launch_bounds__(256)
k_dsa_topk_radix_batched(const float* __restrict__ scores_tile, int ld_scores,
                         int base_pos, int k, int32_t* __restrict__ out_ids_tile) {
    const int t = blockIdx.x;
    const int n = base_pos + t + 1;
    const float* scores = scores_tile + (int64_t) t * ld_scores;
    int32_t* out_ids = out_ids_tile + (int64_t) t * k;
    const int kk = (k < n) ? k : n;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_write_gt;

    const int tid = threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = kk;
        s_write_gt = 0;
    }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int i = tid; i < n; i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            if ((key & pmask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_remaining;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const int cnt = (int) s_hist[b];
                if (rem <= cnt) {
                    chosen = (uint32_t) b;
                    break;
                }
                rem -= cnt;
            }
            s_remaining = rem;
            s_prefix = prefix | (chosen << shift);
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const int chunk_lo = (int) (((int64_t) tid * n) / 256);
    const int chunk_hi = (int) (((int64_t) (tid + 1) * n) / 256);

    uint32_t local_gt = 0u;
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if (f32_to_desc_key(__ldg(scores + i)) > thresh) ++local_gt;
    }
    s_cnt[tid] = local_gt;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = acc;
            acc += s_cnt[i];
        }
        s_write_gt = (int32_t) acc;
    }
    __syncthreads();
    int pos_gt = (int) s_off[tid];
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if (f32_to_desc_key(__ldg(scores + i)) > thresh) {
            if (pos_gt < kk) out_ids[pos_gt++] = (int32_t) i;
        }
    }
    __syncthreads();

    const int gt_count = s_write_gt;
    if (gt_count < kk) {
        uint32_t local_eq = 0u;
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if (f32_to_desc_key(__ldg(scores + i)) == thresh) ++local_eq;
        }
        s_cnt[tid] = local_eq;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = (uint32_t) gt_count;
            for (int i = 0; i < 256; ++i) {
                s_off[i] = acc;
                acc += s_cnt[i];
            }
        }
        __syncthreads();
        int pos_eq = (int) s_off[tid];
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if (f32_to_desc_key(__ldg(scores + i)) == thresh) {
                if (pos_eq < kk) out_ids[pos_eq++] = (int32_t) i;
            }
        }
    }
}

}  // namespace

bool nc_indexer_scores_batched(const uint8_t* qbytes_tile, const float* wprime_tile,
                               int heads, int idx_dim,
                               const uint8_t* kcache, const float* kscales,
                               int tq, int base_pos, int ld_scores, float* scores_tile,
                               std::string& err, void* stream) {
    if (tq <= 0) return true;
    const int max_pos = base_pos + tq;
    const int blocks = (max_pos + 127) / 128;
    if (tq <= 16) {
        k_indexer_scores_batched<16><<<blocks, 128, 0, to_stream(stream)>>>(
            qbytes_tile, wprime_tile, heads, idx_dim, kcache, kscales, tq, base_pos, ld_scores, scores_tile);
    } else {
        for (int t = 0; t < tq; ++t) {
            if (!nc_indexer_scores(qbytes_tile + (size_t) t * heads * idx_dim,
                                   wprime_tile + (size_t) t * heads,
                                   heads, idx_dim, kcache, kscales, base_pos + t + 1,
                                   scores_tile + (int64_t) t * ld_scores, err, stream))
                return false;
        }
        return true;
    }
    return check_cuda("indexer_scores_batched", err);
}

bool nc_dsa_topk_gpu_batched(const float* scores_tile, int ld_scores, int tq, int base_pos, int k,
                             int32_t* out_ids_tile, std::string& err, void* stream) {
    if (tq <= 0 || k <= 0) return true;
    k_dsa_topk_radix_batched<<<tq, 256, 0, to_stream(stream)>>>(
        scores_tile, ld_scores, base_pos, k, out_ids_tile);
    return check_cuda("dsa_topk_gpu_batched", err);
}

// ============================================================================
// NC-3: Fused wide residual read + RMSNorm (kills read_tmp DRAM round-trip)
// ============================================================================

namespace {

// Bitwise-exact match to k_wide_read + k_rmsnorm (same f0*s0+f1*s1+f2*s2, part += v*v, 256-elem shared tree).
__global__ void __launch_bounds__(256)
k_wide_read_rmsnorm(const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
                    float f0, float f1, float f2, const uint16_t* __restrict__ w,
                    int n, float eps, float* __restrict__ out) {
    __shared__ float s[256];
    float part = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = f0 * s0[i] + f1 * s1[i] + f2 * s2[i];
        out[i] = v;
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
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = out[i] * inv * bf16_bits_to_f32(w[i]);
    }
}

}  // namespace

bool nc_wide_read_rmsnorm(const float* s0, const float* s1, const float* s2,
                          float f0, float f1, float f2, const uint16_t* weight,
                          int n, float eps, float* out, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_wide_read_rmsnorm<<<1, 256, 0, to_stream(stream)>>>(s0, s1, s2, f0, f1, f2, weight, n, eps, out);
    return check_cuda("wide_read_rmsnorm", err);
}

// ============================================================================
// Phase 1b: Fully batched Sparse MQA + DSA Tensor Core indexer + sparse attn
// ============================================================================

namespace {

__global__ void __launch_bounds__(256)
k_layernorm_batched(const float* __restrict__ x, const uint16_t* __restrict__ weight,
                    const uint16_t* __restrict__ bias, int h, float eps, float* __restrict__ out) {
    __shared__ float s[256];
    const int t = blockIdx.x;
    const float* xt = x + (int64_t) t * h;
    float* ot = out + (int64_t) t * h;
    float part = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) part += xt[i];
    s[threadIdx.x] = part;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float mean = s[0] / (float) h;
    float pvar = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float d = xt[i] - mean;
        pvar += d * d;
    }
    __syncthreads();
    s[threadIdx.x] = pvar;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if ((int) threadIdx.x < off) s[threadIdx.x] += s[threadIdx.x + off];
        __syncthreads();
    }
    const float rstd = rsqrtf(s[0] / (float) h + eps);
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        ot[i] = (xt[i] - mean) * rstd * bf16_bits_to_f32(__ldg(weight + i)) + bf16_bits_to_f32(__ldg(bias + i));
    }
}

__global__ void k_indexer_q_quant_batched(const float* __restrict__ qraw, const float* __restrict__ weights,
                                          float wscale, int heads, int idx_dim, int m,
                                          uint8_t* __restrict__ qbytes, float* __restrict__ wprime) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = m * heads;
    if (idx >= total) return;
    const float* qr = qraw + (size_t) idx * idx_dim;
    float amax = 0.0f;
    for (int d = 0; d < idx_dim; ++d) amax = fmaxf(amax, fabsf(qr[d]));
    const float scale = pow2_ceil_scale(amax);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    wprime[idx] = weights[idx] * scale * wscale;
    uint8_t* qb = qbytes + (size_t) idx * idx_dim;
    for (int d = 0; d < idx_dim; ++d) {
        float q = qr[d] * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        qb[d] = f32_to_e4m3(q);
    }
}

__global__ void k_indexer_k_store_batched(const float* __restrict__ kraw, const uint16_t* __restrict__ ln_w,
                                          const uint16_t* __restrict__ ln_b, int idx_dim, float ln_eps,
                                          int base_pos, int m,
                                          uint8_t* __restrict__ cache, float* __restrict__ scales) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= m) return;
    const int pos = base_pos + t;
    const float* kr = kraw + (size_t) t * idx_dim;
    float mean = 0.0f;
    for (int d = 0; d < idx_dim; ++d) mean += kr[d];
    mean /= (float) idx_dim;
    float var = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        const float dv = kr[d] - mean;
        var += dv * dv;
    }
    const float rstd = rsqrtf(var / (float) idx_dim + ln_eps);
    float amax = 0.0f;
    for (int d = 0; d < idx_dim; ++d) {
        const float nv =
            bf16_round((kr[d] - mean) * rstd * bf16_bits_to_f32(__ldg(ln_w + d)) + bf16_bits_to_f32(__ldg(ln_b + d)));
        amax = fmaxf(amax, fabsf(nv));
    }
    const float scale = pow2_ceil_scale(amax);
    scales[pos] = scale;
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint8_t* row = cache + (size_t) pos * idx_dim;
    for (int d = 0; d < idx_dim; ++d) {
        const float nv =
            bf16_round((kr[d] - mean) * rstd * bf16_bits_to_f32(__ldg(ln_w + d)) + bf16_bits_to_f32(__ldg(ln_b + d)));
        float q = nv * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        row[d] = f32_to_e4m3(q);
    }
}

__global__ void k_kv_quant_store_batched(const float* __restrict__ kvec, const float* __restrict__ vvec,
                                         int head_dim, int kv_block, int base_pos, int m, int nblocks,
                                         uint8_t* __restrict__ k_cache, float* __restrict__ k_scales,
                                         uint8_t* __restrict__ v_cache, float* __restrict__ v_scales) {
    const int idx = blockIdx.x;  // 0..nblocks*2-1
    const int t = blockIdx.y;    // 0..m-1
    if (t >= m) return;
    const int pos = base_pos + t;
    const bool is_v = (idx >= nblocks);
    const int b = is_v ? (idx - nblocks) : idx;
    const float* src = (is_v ? vvec : kvec) + (size_t) t * head_dim + (size_t) b * kv_block;
    uint8_t* dst = (is_v ? v_cache : k_cache) + (size_t) pos * head_dim + (size_t) b * kv_block;
    float* sc_dst = (is_v ? v_scales : k_scales) + (size_t) pos * nblocks + b;
    float amax = 0.0f;
    for (int d = threadIdx.x; d < kv_block; d += blockDim.x) amax = fmaxf(amax, fabsf(src[d]));
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    __shared__ float s_amax[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_amax[warp] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) mx = fmaxf(mx, s_amax[w]);
        s_amax[0] = pow2_ceil_scale(mx);
        *sc_dst = s_amax[0];
    }
    __syncthreads();
    const float scale = s_amax[0];
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (int d = threadIdx.x; d < kv_block; d += blockDim.x) {
        float q = src[d] * inv_scale;
        if (q > 448.0f) q = 448.0f;
        if (q < -448.0f) q = -448.0f;
        dst[d] = f32_to_e4m3(q);
    }
}

__global__ void k_e4m3_to_bf16_u16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const __nv_bfloat16 h = __float2bfloat16_rn(e4m3_to_f32(__ldg(src + i)));
        dst[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

__global__ void k_indexer_relu_reduce_batched(const float* __restrict__ dots,
                                              const float* __restrict__ wprime_tile,
                                              const float* __restrict__ kscales,
                                              int heads, int max_pos, int tq, int base_pos, int ld_scores,
                                              float* __restrict__ scores_tile) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= tq || s >= max_pos) return;
    if (s > base_pos + t) return;
    float sum = 0.0f;
    const int h_base = t * heads;
    for (int h = 0; h < heads; ++h) {
        const float d = __ldg(dots + (size_t) (h_base + h) * (size_t) max_pos + (size_t) s);
        if (d > 0.0f) sum += __ldg(wprime_tile + h_base + h) * d;
    }
    scores_tile[(int64_t) t * ld_scores + s] = __ldg(kscales + s) * sum;
}

__global__ void k_sparse_attn_batched(const float* __restrict__ q_tile,
                                      const uint8_t* __restrict__ kcache,
                                      const float* __restrict__ kscales,
                                      const uint8_t* __restrict__ vcache,
                                      const float* __restrict__ vscales,
                                      const int32_t* __restrict__ selected_tile, int ld_sel,
                                      int tq, int base_pos, int max_sel,
                                      int n_heads, int head_dim, int kv_block, float scale, int nblocks,
                                      float* __restrict__ out_tile) {
    extern __shared__ float smem[];
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads || t >= tq) return;
    const int pos = base_pos + t;
    const int sel_count = (pos + 1 < max_sel) ? (pos + 1) : max_sel;
    const bool use_iota = (pos + 1) <= max_sel;
    const int32_t* sel_row = selected_tile + (int64_t) t * ld_sel;

    float* sc = smem;               // max_sel
    float* red = smem + max_sel;    // blockDim.x
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const float* qh = q_tile + ((size_t) t * n_heads + h) * head_dim;

    for (int i = tid; i < sel_count; i += nthreads) {
        const int s = use_iota ? i : __ldg(sel_row + i);
        const uint8_t* krow = kcache + (size_t) s * head_dim;
        const float* ksc = kscales + (size_t) s * nblocks;
        float dot = 0.0f;
        for (int d = 0; d + 3 < head_dim; d += 4) {
            const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(krow + d));
            float kf0, kf1, kf2, kf3;
            unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
            const float ks = __ldg(ksc + d / kv_block);
            const float4 q4 = __ldg(reinterpret_cast<const float4*>(qh + d));
            dot = fmaf(q4.x * ks, kf0, dot);
            dot = fmaf(q4.y * ks, kf1, dot);
            dot = fmaf(q4.z * ks, kf2, dot);
            dot = fmaf(q4.w * ks, kf3, dot);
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
    const float inv_lsum = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    float* oh = out_tile + ((size_t) t * n_heads + h) * head_dim;
    for (int d = tid; d < head_dim; d += nthreads) {
        float acc = 0.0f;
        const int blk = d / kv_block;
        for (int i = 0; i < sel_count; ++i) {
            const int s = use_iota ? i : __ldg(sel_row + i);
            const uint8_t* vrow = vcache + (size_t) s * head_dim;
            const float* vsc = vscales + (size_t) s * nblocks;
            const float vd = e4m3_to_f32(__ldg(vrow + d)) * __ldg(vsc + blk);
            acc = fmaf(sc[i] * inv_lsum, vd, acc);
        }
        oh[d] = acc;
    }
}

}  // namespace

bool nc_layernorm_batched(const float* x, const uint16_t* weight, const uint16_t* bias,
                          int h, int m, float eps, float* out, std::string& err, void* stream) {
    if (m <= 0 || h <= 0) return true;
    k_layernorm_batched<<<m, 256, 0, to_stream(stream)>>>(x, weight, bias, h, eps, out);
    return check_cuda("layernorm_batched", err);
}

bool nc_indexer_q_quant_batched(const float* qraw, const float* weights, float wscale,
                                int heads, int idx_dim, int m,
                                uint8_t* qbytes, float* wprime, std::string& err, void* stream) {
    const int total = m * heads;
    if (total <= 0) return true;
    k_indexer_q_quant_batched<<<(total + 63) / 64, 64, 0, to_stream(stream)>>>(
        qraw, weights, wscale, heads, idx_dim, m, qbytes, wprime);
    return check_cuda("indexer_q_quant_batched", err);
}

bool nc_indexer_k_store_batched(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b,
                                int idx_dim, float ln_eps, int base_pos, int m,
                                uint8_t* cache, float* scales, std::string& err, void* stream) {
    if (m <= 0) return true;
    k_indexer_k_store_batched<<<(m + 63) / 64, 64, 0, to_stream(stream)>>>(
        kraw, ln_w, ln_b, idx_dim, ln_eps, base_pos, m, cache, scales);
    return check_cuda("indexer_k_store_batched", err);
}

bool nc_kv_quant_store_batched(const float* kvec, const float* vvec, int head_dim, int kv_block,
                               int base_pos, int m, uint8_t* k_cache, float* k_scales,
                               uint8_t* v_cache, float* v_scales, std::string& err, void* stream) {
    if (m <= 0) return true;
    const int nblocks = head_dim / kv_block;
    dim3 grid((unsigned) (nblocks * 2), (unsigned) m);
    k_kv_quant_store_batched<<<grid, 128, 0, to_stream(stream)>>>(
        kvec, vvec, head_dim, kv_block, base_pos, m, nblocks, k_cache, k_scales, v_cache, v_scales);
    return check_cuda("kv_quant_store_batched", err);
}

bool nc_e4m3_to_bf16_u16(const uint8_t* src, uint16_t* dst, int64_t n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_e4m3_to_bf16_u16<<<(int) ((n + 255) / 256), 256, 0, to_stream(stream)>>>(src, dst, n);
    return check_cuda("e4m3_to_bf16_u16", err);
}

bool nc_indexer_scores_tc_batched(const uint8_t* qbytes_tile, const float* wprime_tile,
                                  int heads, int idx_dim,
                                  const uint16_t* k_bf16_cache, const float* kscales,
                                  int tq, int base_pos, int ld_scores, float* scores_tile,
                                  uint16_t* q_bf16_scratch, float* dots_scratch,
                                  std::string& err, void* stream) {
    if (tq <= 0) return true;
    const int max_pos = base_pos + tq;
    const int q_rows = tq * heads;
    if (!nc_e4m3_to_bf16_u16(qbytes_tile, q_bf16_scratch, (int64_t) q_rows * idx_dim, err, stream)) return false;
    {
        NcCublasState& st = nc_cublas_state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.init(stream)) {
            err = "NEMOCHONK indexer_scores_tc_batched: cuBLAS init failed";
            return false;
        }
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cublasStatus_t stat = cublasGemmEx(
            st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            max_pos, q_rows, idx_dim,
            &alpha,
            k_bf16_cache, CUDA_R_16BF, idx_dim,
            q_bf16_scratch, CUDA_R_16BF, idx_dim,
            &beta,
            dots_scratch, CUDA_R_32F, max_pos,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (stat != CUBLAS_STATUS_SUCCESS) {
            err = "NEMOCHONK indexer_scores_tc_batched: cublasGemmEx failed";
            return false;
        }
    }
    dim3 grid((unsigned) ((max_pos + 127) / 128), (unsigned) tq);
    k_indexer_relu_reduce_batched<<<grid, 128, 0, to_stream(stream)>>>(
        dots_scratch, wprime_tile, kscales, heads, max_pos, tq, base_pos, ld_scores, scores_tile);
    return check_cuda("indexer_relu_reduce_batched", err);
}

// Phase 1b+: MQA-shared Flash-Online-Softmax sparse attention for n_heads=16, head_dim=256.
// Reads each selected K and V row ONCE across all 16 Q heads (16x less global VRAM traffic),
// with 100% coalesced uint2 E4M3 loads and zero redundant global V reads.
__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256(const float* __restrict__ q_tile,
                         const uint8_t* __restrict__ kcache,
                         const float* __restrict__ kscales,
                         const uint8_t* __restrict__ vcache,
                         const float* __restrict__ vscales,
                         const int32_t* __restrict__ selected_tile, int ld_sel,
                         int tq, int base_pos, int max_sel,
                         int kv_block, float scale, int nblocks,
                         float* __restrict__ out_tile) {
    const int t = (int) blockIdx.x;
    if (t >= tq) return;
    const int tid = (int) threadIdx.x;  // 0..255
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;          // 0..31
    const int pos = base_pos + t;
    const int sel_count = (pos + 1 < max_sel) ? (pos + 1) : max_sel;
    const bool use_iota = (pos + 1) <= max_sel;
    const int32_t* sel_row = selected_tile + (int64_t) t * ld_sel;

    __shared__ float q_smem[16][256];
    __shared__ uint8_t v_raw_smem[8][256];
    __shared__ float v_sc_smem[8][4];
    __shared__ float scores[16][8];
    __shared__ float p_smem[16][8];
    __shared__ float alpha_smem[16];
    __shared__ float m_smem[16];
    __shared__ float l_smem[16];

    const float* qt = q_tile + (size_t) t * (16u * 256u);
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        q_smem[h][tid] = __ldg(qt + h * 256 + tid);
    }
    if (tid < 16) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    float o[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) o[h] = 0.0f;
    __syncthreads();

    const int d0 = lane * 8;
    const int blk_lane = d0 / kv_block;
    const int blk_tid = tid / kv_block;

    for (int i0 = 0; i0 < sel_count; i0 += 8) {
        const int cnt = (i0 + 8 <= sel_count) ? 8 : (sel_count - i0);
        const int iw = i0 + warp;
        if (iw < sel_count) {
            const int s = use_iota ? iw : __ldg(sel_row + iw);
            const uint8_t* krow = kcache + (size_t) s * 256u;
            const float ks = __ldg(kscales + (size_t) s * nblocks + blk_lane);
            const uint2 k8 = __ldg(reinterpret_cast<const uint2*>(krow + d0));
            float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
            unpack_e4m3x4(k8.x, kf0, kf1, kf2, kf3);
            unpack_e4m3x4(k8.y, kf4, kf5, kf6, kf7);
            kf0 *= ks; kf1 *= ks; kf2 *= ks; kf3 *= ks;
            kf4 *= ks; kf5 *= ks; kf6 *= ks; kf7 *= ks;

            // Load V row coalesced once into shared memory for the tid=d accumulation pass.
            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(vcache + (size_t) s * 256u + d0));
            *reinterpret_cast<uint2*>(&v_raw_smem[warp][d0]) = v8;
            if (lane < nblocks) {
                v_sc_smem[warp][lane] = __ldg(vscales + (size_t) s * nblocks + lane);
            }

            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float* qh = &q_smem[h][d0];
                float dot = kf0 * qh[0] + kf1 * qh[1] + kf2 * qh[2] + kf3 * qh[3] +
                            kf4 * qh[4] + kf5 * qh[5] + kf6 * qh[6] + kf7 * qh[7];
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                if (lane == 0) scores[h][warp] = dot * scale;
            }
        }
        __syncthreads();

        if (tid < 16) {
            const int h = tid;
            const float mh = m_smem[h];
            float mnew = mh;
            for (int w = 0; w < cnt; ++w) mnew = fmaxf(mnew, scores[h][w]);
            const float al = (mh == -INFINITY) ? 0.0f : expf(mh - mnew);
            float lnew = l_smem[h] * al;
            for (int w = 0; w < cnt; ++w) {
                const float p = expf(scores[h][w] - mnew);
                p_smem[h][w] = p;
                lnew += p;
            }
            m_smem[h] = mnew;
            l_smem[h] = lnew;
            alpha_smem[h] = al;
        }
        __syncthreads();

        float vv[8];
        for (int w = 0; w < cnt; ++w) {
            vv[w] = e4m3_to_f32(v_raw_smem[w][tid]) * v_sc_smem[w][blk_tid];
        }
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            float acc = o[h] * alpha_smem[h];
            for (int w = 0; w < cnt; ++w) {
                acc = fmaf(p_smem[h][w], vv[w], acc);
            }
            o[h] = acc;
        }
        __syncthreads();
    }

    float* ot = out_tile + (size_t) t * (16u * 256u);
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        const float ls = l_smem[h];
        const float inv = (ls > 0.0f) ? (1.0f / ls) : 0.0f;
        ot[h * 256 + tid] = o[h] * inv;
    }
}

// Split-K MQA-shared Flash-Online-Softmax: grid=(tq, split_k) saturates all 60 SMs even at tq=16!
// split_scratch layout: [o: tq*split_k*16*256][m: tq*split_k*16][l: tq*split_k*16].
__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256_split(const float* __restrict__ q_tile,
                               const uint8_t* __restrict__ kcache,
                               const float* __restrict__ kscales,
                               const uint8_t* __restrict__ vcache,
                               const float* __restrict__ vscales,
                               const int32_t* __restrict__ selected_tile, int ld_sel,
                               int tq, int base_pos, int max_sel,
                               int kv_block, float scale, int nblocks, int split_k,
                               float* __restrict__ split_o,
                               float* __restrict__ split_m,
                               float* __restrict__ split_l) {
    const int t = (int) blockIdx.x;
    const int sk = (int) blockIdx.y;
    if (t >= tq || sk >= split_k) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pos = base_pos + t;
    const int sel_count = (pos + 1 < max_sel) ? (pos + 1) : max_sel;
    const bool use_iota = (pos + 1) <= max_sel;
    const int32_t* sel_row = selected_tile + (int64_t) t * ld_sel;

    const int chunk = (sel_count + split_k - 1) / split_k;
    const int i_begin = sk * chunk;
    const int i_end = (i_begin + chunk < sel_count) ? (i_begin + chunk) : sel_count;
    if (i_begin >= i_end) {
        if (tid < 16) {
            const size_t ml_idx = ((size_t) t * split_k + sk) * 16u + tid;
            split_m[ml_idx] = -INFINITY;
            split_l[ml_idx] = 0.0f;
        }
        return;
    }

    __shared__ float q_smem[16][256];
    __shared__ uint8_t v_raw_smem[8][256];
    __shared__ float v_sc_smem[8][4];
    __shared__ float scores[16][8];
    __shared__ float p_smem[16][8];
    __shared__ float alpha_smem[16];
    __shared__ float m_smem[16];
    __shared__ float l_smem[16];

    const float* qt = q_tile + (size_t) t * (16u * 256u);
    #pragma unroll
    for (int h = 0; h < 16; ++h) q_smem[h][tid] = __ldg(qt + h * 256 + tid);
    if (tid < 16) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    float o[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) o[h] = 0.0f;
    __syncthreads();

    const int d0 = lane * 8;
    const int blk_lane = d0 / kv_block;
    const int blk_tid = tid / kv_block;

    for (int i0 = i_begin; i0 < i_end; i0 += 8) {
        const int cnt = (i0 + 8 <= i_end) ? 8 : (i_end - i0);
        const int iw = i0 + warp;
        if (iw < i_end) {
            const int s = use_iota ? iw : __ldg(sel_row + iw);
            const uint8_t* krow = kcache + (size_t) s * 256u;
            const float ks = __ldg(kscales + (size_t) s * nblocks + blk_lane);
            const uint2 k8 = __ldg(reinterpret_cast<const uint2*>(krow + d0));
            float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
            unpack_e4m3x4(k8.x, kf0, kf1, kf2, kf3);
            unpack_e4m3x4(k8.y, kf4, kf5, kf6, kf7);
            kf0 *= ks; kf1 *= ks; kf2 *= ks; kf3 *= ks;
            kf4 *= ks; kf5 *= ks; kf6 *= ks; kf7 *= ks;

            const uint2 v8 = __ldg(reinterpret_cast<const uint2*>(vcache + (size_t) s * 256u + d0));
            *reinterpret_cast<uint2*>(&v_raw_smem[warp][d0]) = v8;
            if (lane < nblocks) {
                v_sc_smem[warp][lane] = __ldg(vscales + (size_t) s * nblocks + lane);
            }

            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                const float* qh = &q_smem[h][d0];
                float dot = kf0 * qh[0] + kf1 * qh[1] + kf2 * qh[2] + kf3 * qh[3] +
                            kf4 * qh[4] + kf5 * qh[5] + kf6 * qh[6] + kf7 * qh[7];
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                if (lane == 0) scores[h][warp] = dot * scale;
            }
        }
        __syncthreads();

        if (tid < 16) {
            const int h = tid;
            const float mh = m_smem[h];
            float mnew = mh;
            for (int w = 0; w < cnt; ++w) mnew = fmaxf(mnew, scores[h][w]);
            const float al = (mh == -INFINITY) ? 0.0f : expf(mh - mnew);
            float lnew = l_smem[h] * al;
            for (int w = 0; w < cnt; ++w) {
                const float p = expf(scores[h][w] - mnew);
                p_smem[h][w] = p;
                lnew += p;
            }
            m_smem[h] = mnew;
            l_smem[h] = lnew;
            alpha_smem[h] = al;
        }
        __syncthreads();

        float vv[8];
        for (int w = 0; w < cnt; ++w) {
            vv[w] = e4m3_to_f32(v_raw_smem[w][tid]) * v_sc_smem[w][blk_tid];
        }
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            float acc = o[h] * alpha_smem[h];
            for (int w = 0; w < cnt; ++w) acc = fmaf(p_smem[h][w], vv[w], acc);
            o[h] = acc;
        }
        __syncthreads();
    }

    const size_t base_ml = ((size_t) t * split_k + sk) * 16u;
    if (tid < 16) {
        split_m[base_ml + tid] = m_smem[tid];
        split_l[base_ml + tid] = l_smem[tid];
    }
    float* dst_o = split_o + base_ml * 256u;
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        dst_o[h * 256 + tid] = o[h];
    }
}

__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256_reduce(const float* __restrict__ split_o,
                                const float* __restrict__ split_m,
                                const float* __restrict__ split_l,
                                int tq, int split_k, float* __restrict__ out_tile) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= tq || h >= 16) return;

    float m_tot = -INFINITY;
    for (int sk = 0; sk < split_k; ++sk) {
        m_tot = fmaxf(m_tot, split_m[((size_t) t * split_k + sk) * 16u + h]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const size_t ml_idx = ((size_t) t * split_k + sk) * 16u + h;
        const float ms = split_m[ml_idx];
        const float ls = split_l[ml_idx];
        if (ls > 0.0f) {
            const float wt = expf(ms - m_tot);
            l_tot += ls * wt;
            o_tot = fmaf(wt, split_o[ml_idx * 256u + tid], o_tot);
        }
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    out_tile[((size_t) t * 16u + h) * 256u + tid] = o_tot * inv;
}

bool nc_sparse_attn_batched(const float* q_tile, const uint8_t* kcache, const float* kscales,
                            const uint8_t* vcache, const float* vscales,
                            const int32_t* selected_tile, int ld_sel,
                            int tq, int base_pos, int max_sel,
                            int n_heads, int head_dim, int kv_block, float scale,
                            float* out_tile, std::string& err, void* stream,
                            float* split_scratch, int split_k) {
    if (tq <= 0 || n_heads <= 0) return true;
    const int nblocks = head_dim / kv_block;
    if (n_heads == 16 && head_dim == 256 && nblocks <= 4) {
        if (split_scratch != nullptr && split_k > 1 && base_pos + tq > 256) {
            const size_t o_elems = (size_t) tq * (size_t) split_k * 16u * 256u;
            const size_t ml_elems = (size_t) tq * (size_t) split_k * 16u;
            float* so = split_scratch;
            float* sm = so + o_elems;
            float* sl = sm + ml_elems;
            dim3 g1((unsigned) tq, (unsigned) split_k);
            k_sparse_attn_mqa_16x256_split<<<g1, 256, 0, to_stream(stream)>>>(
                q_tile, kcache, kscales, vcache, vscales,
                selected_tile, ld_sel, tq, base_pos, max_sel,
                kv_block, scale, nblocks, split_k, so, sm, sl);
            if (!check_cuda("sparse_attn_mqa_16x256_split", err)) return false;
            dim3 g2((unsigned) tq, 16u);
            k_sparse_attn_mqa_16x256_reduce<<<g2, 256, 0, to_stream(stream)>>>(
                so, sm, sl, tq, split_k, out_tile);
            return check_cuda("sparse_attn_mqa_16x256_reduce", err);
        }
        k_sparse_attn_mqa_16x256<<<(unsigned) tq, 256, 0, to_stream(stream)>>>(
            q_tile, kcache, kscales, vcache, vscales,
            selected_tile, ld_sel, tq, base_pos, max_sel,
            kv_block, scale, nblocks, out_tile);
        return check_cuda("sparse_attn_mqa_16x256", err);
    }
    const size_t smem = (size_t) (max_sel + 128) * sizeof(float);
    dim3 grid((unsigned) n_heads, (unsigned) tq);
    k_sparse_attn_batched<<<grid, 128, smem, to_stream(stream)>>>(
        q_tile, kcache, kscales, vcache, vscales,
        selected_tile, ld_sel, tq, base_pos, max_sel,
        n_heads, head_dim, kv_block, scale, nblocks, out_tile);
    return check_cuda("sparse_attn_batched", err);
}

}  // namespace slender::nemochonk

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

// Phase 3A.6: Exact branchless E4M3FN -> FP16 (scaled by 2^-8) for sm_80/Ampere (no native FP8 cvt).
// Works for all 254 finite E4M3FN bit patterns (including +0/-0 and all 14 subnormals).
// Fold * 256.0f (2^8) into the block scale once per 32-element block (or into softmax_scale / V scale).
__device__ __forceinline__ void e4m3x4_to_half2_sm8(uint32_t w4, __half2& h01, __half2& h23) {
    uint32_t p01, p23;
    asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(p01) : "r"(w4));
    asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(p23) : "r"(w4));
    const uint32_t u01 = ((p01 & 0x00800080u) << 8) | ((p01 & 0x007F007Fu) << 7);
    const uint32_t u23 = ((p23 & 0x00800080u) << 8) | ((p23 & 0x007F007Fu) << 7);
    h01 = *reinterpret_cast<const __half2*>(&u01);
    h23 = *reinterpret_cast<const __half2*>(&u23);
}

__device__ __forceinline__ void unpack_e4m3x4_sm8_s8(uint32_t w4, float& f0, float& f1, float& f2, float& f3) {
    __half2 h01, h23;
    e4m3x4_to_half2_sm8(w4, h01, h23);
    const float2 p01 = __half22float2(h01);
    const float2 p23 = __half22float2(h23);
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
}

__device__ __forceinline__ float nc_e8m0_pair_to_f32_mul16(uint8_t ew, uint8_t ex) {
    const int e = (int) ew + (int) ex - 111;
    if (ew > 0u && ex > 0u && e > 0 && e < 255) {
        return __uint_as_float((uint32_t) e << 23);
    }
    return e8m0_to_f32(ew) * e8m0_to_f32(ex) * 65536.0f;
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
    unpack_e4m3x4_sm8_s8(w4, f0, f1, f2, f3);
    f0 *= 256.0f;
    f1 *= 256.0f;
    f2 *= 256.0f;
    f3 *= 256.0f;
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

// NC-4: join the CPU-expert partial sum (non-WC mapped pinned host memory, 3 KB) into routed_sum.  The source is
// read directly over PCIe (Mode A1); a single CTA covers latent_dim (768 = 3 blocks of 256).  Plain loads: mapped
// host memory is not cached in L1/L2 on this path and the host stores complete before the kernel is launched.
__global__ void k_cpu_partial_join(const float* mapped, float* __restrict__ routed_sum, int n, int had_gpu) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // volatile: mapped host memory must not be served from a stale GPU cache line between tokens.
        const volatile float* src = mapped;
        const float v = src[i];
        routed_sum[i] = had_gpu ? (routed_sum[i] + v) : v;
    }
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

__device__ __forceinline__ uint4 nc_ld_cs_v4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 nc_ld_cs_v2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

// Bit-exact E2M1 pair -> __half2 / float2 scaled by 2^-14 (0 SMEM, 0 shfl, 0 branches).
__device__ __forceinline__ __half2 nc_e2m1x2_to_half2_s14(uint32_t pair) {
    const uint32_t h0 = ((pair & 0x7u) << 9) | ((pair & 0x8u) << 12);
    const uint32_t h1 = (((pair >> 4) & 0x7u) << 9) | (((pair >> 4) & 0x8u) << 12);
    const uint32_t h2 = h0 | (h1 << 16);
    return *reinterpret_cast<const __half2*>(&h2);
}

__device__ __forceinline__ float2 nc_e2m1x2_to_f32_s14(uint32_t pair) {
    return __half22float2(nc_e2m1x2_to_half2_s14(pair));
}

__device__ __forceinline__ float nc_e8m0_to_f32_mul14(uint8_t eb) {
    // For eb == 0, e8m0(0) = 2^-127, so * 2^14 = 2^-113 = (0 + 14) << 23 (exact!).
    if (eb <= 240) return __uint_as_float(((uint32_t) eb + 14u) << 23);
    return e8m0_to_f32(eb) * 16384.0f;
}

// Coalesced 4-warp/CTA (1 warp per output row) ld.global.cs.v4.u32 (8x BF16/lane, 2x unroll) GEMV.
// USE_SMEM=true allocates 16 KiB s_x for huge-out projections (e.g. lmhead, out >= 16384);
// USE_SMEM=false keeps 0 B SMEM for maximum SM occupancy on small m.gate/m.down/wo/m.up matrices.
template <bool USE_SMEM>
__global__ void __launch_bounds__(128)
k_bf16_gemv_warp_vec8(const float* __restrict__ x, const uint16_t* __restrict__ W, int in, int out,
                      float* __restrict__ y) {
    const int tid = (int) threadIdx.x;
    const float* xsrc = x;
    if constexpr (USE_SMEM) {
        __shared__ float s_x[4096];
        const int v4 = in >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(x);
        float4* dst4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < v4; i += 128) dst4[i] = __ldg(src4 + i);
        __syncthreads();
        xsrc = s_x;
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * 4 + warp_id;
    if (o >= out) return;
    const uint16_t* row = W + (size_t) o * (size_t) in;
    float acc = 0.0f;
    int k = lane * 8;
    for (; k + 256 < in; k += 512) {
        const uint4 w0 = nc_ld_cs_v4(row + k);
        const uint4 w1 = nc_ld_cs_v4(row + k + 256);
        const float4 x00 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k)
                                    : __ldg(reinterpret_cast<const float4*>(xsrc + k));
        const float4 x01 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k + 4)
                                    : __ldg(reinterpret_cast<const float4*>(xsrc + k + 4));
        const float4 x10 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k + 256)
                                    : __ldg(reinterpret_cast<const float4*>(xsrc + k + 256));
        const float4 x11 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k + 260)
                                    : __ldg(reinterpret_cast<const float4*>(xsrc + k + 260));
        acc = fmaf(__uint_as_float((w0.x & 0xFFFFu) << 16), x00.x, acc);
        acc = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), x00.y, acc);
        acc = fmaf(__uint_as_float((w0.y & 0xFFFFu) << 16), x00.z, acc);
        acc = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), x00.w, acc);
        acc = fmaf(__uint_as_float((w0.z & 0xFFFFu) << 16), x01.x, acc);
        acc = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), x01.y, acc);
        acc = fmaf(__uint_as_float((w0.w & 0xFFFFu) << 16), x01.z, acc);
        acc = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), x01.w, acc);
        acc = fmaf(__uint_as_float((w1.x & 0xFFFFu) << 16), x10.x, acc);
        acc = fmaf(__uint_as_float(w1.x & 0xFFFF0000u), x10.y, acc);
        acc = fmaf(__uint_as_float((w1.y & 0xFFFFu) << 16), x10.z, acc);
        acc = fmaf(__uint_as_float(w1.y & 0xFFFF0000u), x10.w, acc);
        acc = fmaf(__uint_as_float((w1.z & 0xFFFFu) << 16), x11.x, acc);
        acc = fmaf(__uint_as_float(w1.z & 0xFFFF0000u), x11.y, acc);
        acc = fmaf(__uint_as_float((w1.w & 0xFFFFu) << 16), x11.z, acc);
        acc = fmaf(__uint_as_float(w1.w & 0xFFFF0000u), x11.w, acc);
    }
    for (; k < in; k += 256) {
        const uint4 w8 = nc_ld_cs_v4(row + k);
        const float4 x0 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k)
                                   : __ldg(reinterpret_cast<const float4*>(xsrc + k));
        const float4 x1 = USE_SMEM ? *reinterpret_cast<const float4*>(xsrc + k + 4)
                                   : __ldg(reinterpret_cast<const float4*>(xsrc + k + 4));
        acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
        acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
        acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
        acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
        acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
        acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
        acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
        acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
    }
    #pragma unroll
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

// Phase 3A.7: Runtime switch for the normal-range FP16 __hfma2 "block dot" kernels (the sm_80 fast path).
//   SLENDER_NC_SM80_FP16=1  force the FP16 block-dot kernels on any arch (local sm_89 parity/bench verification)
//   SLENDER_NC_SM80_FP16=0  force the legacy FP32 kernels
//   unset                   FP16 block-dot only on real sm_80 (compute capability 8.0/8.6/8.7 < 8.9); sm_89+ keeps
//                           the native / FP32 path untouched.
// The FP16 kernels are compiled for every arch (no __CUDA_ARCH__ guard) so they can be exercised on sm_89.
int g_nc_sm80_fp16_mode = -2;  // -2 unresolved, 0 legacy FP32, 1 normal-range FP16 __hfma2 dot

int nc_sm80_fp16_mode() {
    if (g_nc_sm80_fp16_mode != -2) return g_nc_sm80_fp16_mode;
    const char* env = std::getenv("SLENDER_NC_SM80_FP16");
    if (env != nullptr && env[0] != '\0') {
        g_nc_sm80_fp16_mode = (env[0] == '1' || env[0] == 'y' || env[0] == 'Y' || env[0] == 't' || env[0] == 'T') ? 1 : 0;
        return g_nc_sm80_fp16_mode;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        g_nc_sm80_fp16_mode = 0;
        return g_nc_sm80_fp16_mode;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        g_nc_sm80_fp16_mode = 0;
        return g_nc_sm80_fp16_mode;
    }
    g_nc_sm80_fp16_mode = (prop.major == 8 && prop.minor < 9) ? 1 : 0;
    return g_nc_sm80_fp16_mode;
}

// Bit-cast a packed 32-bit (half2) value; the reinterpret keeps it a pure register alias (building h.x/h.y with
// __ushort_as_half made nvcc emit 1 SHF + 1 PRMT per call to re-pack the halves: 64 wasted instructions per
// 32-element MXFP4 block, 25% of the FP16 inner loop in the first build).
__device__ __forceinline__ __half2 nc_u32_to_half2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

// Phase 3A.5/3A.6: Coalesced 4-warp/CTA ld.global.cs.v4.u32 (16B/lane = 512B/warp) + shared xq/xs MXFP8 GEMV.
// USE_SM8_TRICK=true is the Phase 3A.7 normal-range FP16 __hfma2 dot: branchless prmt.b32 E4M3->FP16(2^-8)
// (same proven helper as e4m3x4_to_half2_sm8), 16 products accumulated in half2 per lane, one FP32 convert per
// lane, then the 2^16-folded E8M0 pair scale.  Lanes 2j/2j+1 cover 32-element block j; the final shfl-down
// reduction combines them in FP32 after both applied the same pair scale.
template <bool USE_SM8_TRICK>
__global__ void __launch_bounds__(128)
k_linear_mxfp8_warp(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Ws,
                    int in, int out, float* __restrict__ y) {
    __shared__ uint8_t s_xq[4096];
    __shared__ uint8_t s_xs[128];
    const int tid = (int) threadIdx.x;
    const bool use_smem = (in <= 4096 && (in & 31) == 0);
    if (use_smem) {
        const int v16 = in >> 4;
        const uint4* src16 = reinterpret_cast<const uint4*>(xq);
        uint4* dst16 = reinterpret_cast<uint4*>(s_xq);
        for (int i = tid; i < v16; i += 128) dst16[i] = __ldg(src16 + i);
        const int nbs = in >> 5;
        if (tid < nbs) s_xs[tid] = __ldg(xs + tid);
        __syncthreads();
    }
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int o = blockIdx.x * 4 + warp_id;
    if (o >= out) return;
    const int nb = in >> 5;
    const uint8_t* wrow = Wq + (size_t) o * (size_t) in;
    const uint8_t* wsrow = Ws + (size_t) o * (size_t) nb;
    const uint8_t* xqsrc = use_smem ? s_xq : xq;
    const uint8_t* xssrc = use_smem ? s_xs : xs;
    float acc = 0.0f;
    if ((in & 15) == 0) {
        for (int k = lane * 16; k < in; k += 512) {
            const uint4 w16 = nc_ld_cs_v4(wrow + k);
            const uint4 x16 = *reinterpret_cast<const uint4*>(xqsrc + k);
            const int kb = k >> 5;
            const uint8_t ew = __ldg(wsrow + kb);
            const uint8_t ex = xssrc[kb];
            if constexpr (USE_SM8_TRICK) {
                // Phase 3A.7: normal-range FP16 __hfma2 block dot.  E4M3*2^-8 sits in [-1.75, 1.75]; two half2
                // accumulators keep ~8 products per FP16 lane (normal range, no overflow); one FP32 convert per
                // lane, then the 2^16-folded E8M0 pair scale.  Lanes 2j/2j+1 cover the same 32-element block and
                // apply the same pair scale, then the final FP32 shfl-down reduction combines them.
                __half2 ha = __float2half2_rn(0.0f);
                __half2 hb = __float2half2_rn(0.0f);
                __half2 wh0, wh1, xh0, xh1;
                e4m3x4_to_half2_sm8(w16.x, wh0, wh1); e4m3x4_to_half2_sm8(x16.x, xh0, xh1);
                ha = __hfma2(wh0, xh0, ha); ha = __hfma2(wh1, xh1, ha);
                e4m3x4_to_half2_sm8(w16.y, wh0, wh1); e4m3x4_to_half2_sm8(x16.y, xh0, xh1);
                hb = __hfma2(wh0, xh0, hb); hb = __hfma2(wh1, xh1, hb);
                e4m3x4_to_half2_sm8(w16.z, wh0, wh1); e4m3x4_to_half2_sm8(x16.z, xh0, xh1);
                ha = __hfma2(wh0, xh0, ha); ha = __hfma2(wh1, xh1, ha);
                e4m3x4_to_half2_sm8(w16.w, wh0, wh1); e4m3x4_to_half2_sm8(x16.w, xh0, xh1);
                hb = __hfma2(wh0, xh0, hb); hb = __hfma2(wh1, xh1, hb);
                const float s = nc_e8m0_pair_to_f32_mul16(ew, ex);
                const float2 da = __half22float2(ha);
                const float2 db = __half22float2(hb);
                acc = fmaf(da.x + da.y + db.x + db.y, s, acc);
            } else {
                float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
                float dot = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
                const float s = e8m0_to_f32(ew) * e8m0_to_f32(ex);
                unpack_e4m3x4(w16.x, wf0, wf1, wf2, wf3); unpack_e4m3x4(x16.x, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4(w16.y, wf0, wf1, wf2, wf3); unpack_e4m3x4(x16.y, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4(w16.z, wf0, wf1, wf2, wf3); unpack_e4m3x4(x16.z, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4(w16.w, wf0, wf1, wf2, wf3); unpack_e4m3x4(x16.w, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                acc = fmaf(dot, s, acc);
#else
                const float s = nc_e8m0_pair_to_f32_mul16(ew, ex);
                unpack_e4m3x4_sm8_s8(w16.x, wf0, wf1, wf2, wf3); unpack_e4m3x4_sm8_s8(x16.x, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4_sm8_s8(w16.y, wf0, wf1, wf2, wf3); unpack_e4m3x4_sm8_s8(x16.y, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4_sm8_s8(w16.z, wf0, wf1, wf2, wf3); unpack_e4m3x4_sm8_s8(x16.z, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                unpack_e4m3x4_sm8_s8(w16.w, wf0, wf1, wf2, wf3); unpack_e4m3x4_sm8_s8(x16.w, xf0, xf1, xf2, xf3);
                dot = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, fmaf(wf3, xf3, dot))));
                acc = fmaf(dot, s, acc);
#endif
            }
        }
    } else {
        const int in_aligned = (in + 127) & ~127;
        for (int k = lane * 4; k < in_aligned; k += 128) {
            if (k < in) {
                const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + k));
                const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(xq + k));
                const int kb = k >> 5;
                const uint8_t ew = __ldg(wsrow + kb);
                const uint8_t ex = __ldg(xs + kb);
                float wf0, wf1, wf2, wf3, xf0, xf1, xf2, xf3;
                if constexpr (USE_SM8_TRICK) {
                    const float s = nc_e8m0_pair_to_f32_mul16(ew, ex);
                    unpack_e4m3x4_sm8_s8(w4, wf0, wf1, wf2, wf3);
                    unpack_e4m3x4_sm8_s8(x4, xf0, xf1, xf2, xf3);
                    const float dot4 = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, wf3 * xf3)));
                    acc = fmaf(dot4, s, acc);
                } else {
                    const float s = e8m0_to_f32(ew) * e8m0_to_f32(ex);
                    unpack_e4m3x4(w4, wf0, wf1, wf2, wf3);
                    unpack_e4m3x4(x4, xf0, xf1, xf2, xf3);
                    const float dot4 = fmaf(wf0, xf0, fmaf(wf1, xf1, fmaf(wf2, xf2, wf3 * xf3)));
                    acc = fmaf(dot4, s, acc);
                }
            }
        }
    }
    #pragma unroll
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

// NC-3: Coalesced warp-per-(h, vd) register-resident GDP recurrence for qk==128 (1 read + 1 write of state vs 8x).
__global__ void __launch_bounds__(128)
k_gdp_recurrence_qk128_w4(const float* __restrict__ qn, const float* __restrict__ kn,
                          const float* __restrict__ v, const float* __restrict__ g,
                          const float* __restrict__ beta, float* __restrict__ state,
                          int heads, int H, int vdim, float* __restrict__ out) {
    const int warp_g = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = (int) threadIdx.x & 31;
    if (warp_g >= heads * vdim) return;
    const int h = warp_g / vdim;
    const int vd = warp_g - h * vdim;

    float4* sptr = reinterpret_cast<float4*>(state + ((size_t) h * vdim + vd) * 128) + lane;
    float4 sr = *sptr;
    const float decay = expf(__ldg(g + h));
    sr.x *= decay; sr.y *= decay; sr.z *= decay; sr.w *= decay;

    for (int j = 0; j < H; ++j) {
        const float4 kv = __ldg(reinterpret_cast<const float4*>(kn + ((size_t) h * H + j) * 128) + lane);
        float dot = fmaf(sr.x, kv.x, fmaf(sr.y, kv.y, fmaf(sr.z, kv.z, sr.w * kv.w)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        const float bv = (__ldg(v + ((size_t) h * H + j) * vdim + vd) - dot) * __ldg(beta + h * H + j);
        sr.x = fmaf(bv, kv.x, sr.x);
        sr.y = fmaf(bv, kv.y, sr.y);
        sr.z = fmaf(bv, kv.z, sr.z);
        sr.w = fmaf(bv, kv.w, sr.w);
    }

    const float4 qv = __ldg(reinterpret_cast<const float4*>(qn + (size_t) h * 128) + lane);
    float o = fmaf(sr.x, qv.x, fmaf(sr.y, qv.y, fmaf(sr.z, qv.z, sr.w * qv.w)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) o += __shfl_down_sync(0xFFFFFFFFu, o, off);
    if (lane == 0) out[h * vdim + vd] = o;
    *sptr = sr;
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

// Phase 3B.5c Task 3: the same KV quant/store targeting mapped pinned host KV (RAM-KV decode path).  The stores go
// through UVA into host memory; `__threadfence_system()` flushes them so the host gather sees the row after the
// stream event that covers this kernel.  Arithmetic is identical to k_kv_quant_store (bitwise same bytes/scales).
__global__ void k_kv_quant_store_ram(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos,
                                     uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales,
                                     int nblocks) {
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
    __threadfence_system();
}

// Phase 3B.5c Task 3: publish the selected top-k ids (device `selected`, ascending) into mapped non-WC pinned memory
// so the E-core gather can read them on the host.  One fence per thread flushes the mapped store before the stream
// event the host waits on.  8 KiB at 2048 x int32.
__global__ void k_ram_kv_publish_selected(const int32_t* __restrict__ selected, int n, int32_t* __restrict__ out) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i < n) out[i] = selected[i];
    __threadfence_system();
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

// Phase 3A.7: generic device-position sparse attention for full-graph decode with non-16x256 geometry
// (e.g. the local synth model: 2 heads x 32 dim). Body is the k_sparse_attn algorithm verbatim except
// sel_count = min(max_sel, *d_pos + 1); one 256-thread block per head, shared sc[sel_count] + red[256].
// Caller sizes smem for (max_sel + 256) floats. head_dim must be a multiple of 4 (same as k_sparse_attn).
// Because the dot order, softmax tree and output loop match k_sparse_attn, the result is bit-identical to
// the non-dev path for the same active ids (selected[0..active-1]).
__global__ void k_sparse_attn_dev_generic(const float* __restrict__ q, const uint8_t* __restrict__ kcache,
                                          const float* __restrict__ kscales, const uint8_t* __restrict__ vcache,
                                          const float* __restrict__ vscales, const int32_t* __restrict__ selected,
                                          const int32_t* __restrict__ d_pos, int max_sel, int n_heads,
                                          int head_dim, int kv_block, float scale, int nblocks,
                                          float* __restrict__ out) {
    const int sel_count = min(max_sel, *d_pos + 1);
    extern __shared__ float smem[];
    float* sc = smem;               // sel_count
    float* red = smem + sel_count;  // 256
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    if (h >= n_heads || sel_count <= 0) return;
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

// Phase 3A.7: raw-layout MXFP4 linear for one selected expert, keyed by DEVICE expert id (raw-bank
// all-VRAM decode / full-graph capture; no host id read, no pager). Same per-output scalar loop and
// expression as k_mxfp4_linear so the result is bit-identical to the host-id raw scalar path:
//   codes/scales at blk_base + d_ids[k]*rec_bytes + {codes_off, scales_off};
//   use_wt==0 -> alpha; use_wt==1 -> d_wts[k] (the w2 route weight) applied as alpha*sum.
__global__ void k_mxfp4_linear_raw_idx(const float* x, const uint8_t* blk_base, int64_t rec_bytes,
                                       int64_t codes_off, int64_t scales_off,
                                       const int32_t* d_ids, const float* d_wts, int k, int in, int out,
                                       float alpha, int use_wt, float* y) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out) return;
    const int32_t key = __ldg(d_ids + k);
    const uint8_t* rec = blk_base + (int64_t) key * rec_bytes;
    const uint8_t* codes = rec + codes_off;
    const uint8_t* scales = rec + scales_off;
    const float a = use_wt ? __ldg(d_wts + k) : alpha;
    const int half = in / 2;
    const int nb = in / 32;
    const uint8_t* crow = codes + (size_t) o * half;
    const uint8_t* srow = scales + (size_t) o * nb;
    float sum = 0.0f;
    for (int kk = 0; kk < in; ++kk) {
        const uint8_t byte = crow[kk >> 1];
        const uint8_t nib = (kk & 1) ? (uint8_t) ((byte >> 4) & 0x0Fu) : (uint8_t) (byte & 0x0Fu);
        const float w = e2m1_to_f32(nib) * e8m0_to_f32(srow[kk >> 5]);
        sum += w * x[kk];
    }
    y[o] = a * sum;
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
bool nc_cpu_partial_join(const float* mapped, float* routed_sum, int n, bool had_gpu, std::string& err,
                         void* stream) {
    if (n <= 0) return true;
    k_cpu_partial_join<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(mapped, routed_sum, n, had_gpu ? 1 : 0);
    return check_cuda("cpu_partial_join", err);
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
        } else if (out >= 16384 && in <= 4096) {
            k_bf16_gemv_warp_vec8<true><<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(x, W, in, out, y);
        } else {
            k_bf16_gemv_warp_vec8<false><<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(x, W, in, out, y);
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
    // Phase 3A.7: normal-range FP16 __hfma2 block-dot kernel on sm_80 (or when SLENDER_NC_SM80_FP16=1 forces it);
    // sm_89+ keeps its native FP8 path by default.
    if (nc_sm80_fp16_mode() != 0) {
        k_linear_mxfp8_warp<true><<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(xq, xs, Wq, Ws, in, out, y);
        return check_cuda("linear_mxfp8_fp16_dot", err);
    }
    k_linear_mxfp8_warp<false><<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(xq, xs, Wq, Ws, in, out, y);
    return check_cuda("linear_mxfp8", err);
}
bool nc_linear_mxfp8_sm8_trick(const uint8_t* xq, const uint8_t* xs, const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                               float* y, std::string& err, void* stream) {
    if (out <= 0) return true;
    k_linear_mxfp8_warp<true><<<(out + 3) / 4, 128, 0, to_stream(stream)>>>(xq, xs, Wq, Ws, in, out, y);
    return check_cuda("linear_mxfp8_sm8_trick", err);
}
// Phase 3A.7: runtime switch for the normal-range FP16 __hfma2 block-dot kernels (see nc_sm80_fp16_mode).
bool nc_sm80_fp16_dot_enabled() { return nc_sm80_fp16_mode() != 0; }
// Explicit override for unit tests / bench: 0 = legacy FP32, 1 = force FP16 block-dot, <0 = back to env/arch auto.
// Returns the previous resolved mode (for save/restore).
int nc_sm80_fp16_dot_set(int mode) {
    const int prev = nc_sm80_fp16_mode();
    g_nc_sm80_fp16_mode = (mode < 0) ? -2 : (mode != 0 ? 1 : 0);
    return prev;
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
    if (qk == 128 && heads > 0 && vdim > 0) {
        const int total_warps = heads * vdim;
        const int blocks = (total_warps + 3) / 4;
        k_gdp_recurrence_qk128_w4<<<blocks, 128, 0, to_stream(stream)>>>(
            qn, kn, v, g, beta, state, heads, H, vdim, out);
        return check_cuda("gdp_recurrence_qk128", err);
    }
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
bool nc_kv_quant_store_ram(const float* kvec, const float* vvec, int head_dim, int kv_block, int pos, uint8_t* k_cache,
                           float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err, void* stream) {
    const int nblocks = head_dim / kv_block;
    k_kv_quant_store_ram<<<2 * nblocks, 1, 0, to_stream(stream)>>>(
        kvec, vvec, head_dim, kv_block, pos, k_cache, k_scales, v_cache, v_scales, nblocks);
    return check_cuda("kv_quant_store_ram", err);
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
// Phase 3B.5c: vectorized M=1 indexer scorer, bitwise-identical to the old warp reduction.
//
// Old layout: one warp per position s; lane i (0..31) accumulated x[i] = fmaf chain over d = 4i..4i+3, then
// d = 4i+128..4i+131, ... (idx_dim>128), and the warp reduced with __shfl_down_sync(off=16,8,4,2,1) + FADD to
// lane 0:  y_i = x_i + x_{i+16};  z_i = y_i + y_{i+8};  a_i = z_i + z_{i+4};  b_i = a_i + a_{i+2};
//          dot = b_0 + b_1 = (w0+w2)+(w1+w3), w_j = a_j.
// Then `if (dot > 0) sum = fmaf(wprime[h], dot, sum)` per head in head order, `scores[s] = kscales[s] * sum`.
//
// New layout: 4 rows per warp, 8 lanes per row (l = lane&7, row = lane>>3).  Lane l holds the four old-lane
// chains i = l, l+8, l+16, l+24 as registers r0..r3, so the top two tree levels are register-local:
//   y_l = r0+r2,  y_{l+8} = r1+r3,  z_l = y_l + y_{l+8};  w = z + shfl_down(z,4,8)  (old off=4, valid l=0..3);
//   b = w + shfl_down(w,2,8) (old off=2);  dot = b + shfl_down(b,1,8) (old off=1, valid l=0).
// At l=0 this is exactly (w0+w2)+(w1+w3) in the old parenthesisation, with 3 shuffles and 6 adds per head
// (the old warp tree needed 12 shuffles / 14 adds under a contiguous-chunk mapping).
// Old lane i's chain uses d = 4i + 128k, so new lane l reg j (i = l+8j) has its 4-dim chunk at
// d = 4l + 32j + 128k: a warp's 8 lanes read a 32-byte segment per (row, j) (4 x 128B requests per row group),
// and the Q float4 reads s_q[h*idx_dim + 4l + 32j + 128k] are shared-bank-conflict-free (lanes l=0..7 cover
// words 4l -> all 32 banks).  K bytes are loaded and unpacked once per row for all heads (old re-read K per head).
// Unsupported geometries (idx_dim not a multiple of 16, idx_dim > 256, heads > 16) keep the scalar kernel;
// idx_dim < 128 and 128 < idx_dim < 256 mask the chunks that fall beyond idx_dim (NCHUNK=1/2, ALL_VALID=false).
template <int NCHUNK, bool ALL_VALID>
__device__ __forceinline__ void indexer_scores_vec_body(const uint8_t* __restrict__ qbytes,
                                                        const float* __restrict__ wprime, int heads,
                                                        int idx_dim, const uint8_t* __restrict__ kcache,
                                                        const float* __restrict__ kscales, int n_positions,
                                                        float* __restrict__ scores, int s_base, float* smem_f) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int l = lane & 7;       // lane within the 8-lane row group
    const int r = lane >> 3;      // row within the warp (0..3)
    const int warp = tid >> 5;
    const int wp_pad = (heads + 3) & ~3;  // keep s_q 16-byte aligned for float4 shared loads
    float* s_wprime = smem_f;
    float* s_q = smem_f + wp_pad;
    for (int h = tid; h < heads; h += (int) blockDim.x) s_wprime[h] = wprime[h];
    const int q_total = heads * idx_dim;
    for (int i = tid; i < q_total; i += (int) blockDim.x) s_q[i] = e4m3_to_f32(qbytes[i]);
    __syncthreads();

    const int s = s_base + (warp << 2) + r;
    const int s_ld = (s < n_positions) ? s : (n_positions - 1);
    const uint8_t* krow = kcache + (size_t) s_ld * (size_t) idx_dim;
    const int NQ = idx_dim >> 2;  // 4-dim chunks; idx_dim is a multiple of 16 -> NQ multiple of 4
    // K: lane l, reg j = old lane i = l+8j; chunk k at d = 4*(i + 32k).
    float kf[NCHUNK][4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = l + 8 * j;
#pragma unroll
        for (int k = 0; k < NCHUNK; ++k) {
            if (ALL_VALID || (i + 32 * k) < NQ) {
                const uint32_t kv = __ldg(reinterpret_cast<const uint32_t*>(krow + 4 * (i + 32 * k)));
                unpack_e4m3x4(kv, kf[k][j][0], kf[k][j][1], kf[k][j][2], kf[k][j][3]);
            } else {
                kf[k][j][0] = 0.0f; kf[k][j][1] = 0.0f; kf[k][j][2] = 0.0f; kf[k][j][3] = 0.0f;
            }
        }
    }

    float sum = 0.0f;
    for (int h = 0; h < heads; ++h) {
        const float* qrow = s_q + (size_t) h * (size_t) idx_dim;
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = l + 8 * j;
#pragma unroll
            for (int k = 0; k < NCHUNK; ++k) {
                if (ALL_VALID || (i + 32 * k) < NQ) {
                    const int d0 = 4 * (i + 32 * k);
                    const float4 q = *reinterpret_cast<const float4*>(qrow + d0);
                    d[j] = fmaf(q.x, kf[k][j][0], d[j]);
                    d[j] = fmaf(q.y, kf[k][j][1], d[j]);
                    d[j] = fmaf(q.z, kf[k][j][2], d[j]);
                    d[j] = fmaf(q.w, kf[k][j][3], d[j]);
                }
            }
        }
        // Old tree: y_l = r0+r2, y_{l+8} = r1+r3, z_l = y_l+y_{l+8}, w = z_l+z_{l+4}, b = w_l+w_{l+2},
        // dot = b_l+b_{l+1}.  At l=0: dot = (w0+w2)+(w1+w3); then the old predicated FFMA into sum.
        const float y0 = d[0] + d[2];
        const float y1 = d[1] + d[3];
        const float z = y0 + y1;
        const float w = z + __shfl_down_sync(0xFFFFFFFFu, z, 4, 8);
        const float b = w + __shfl_down_sync(0xFFFFFFFFu, w, 2, 8);
        const float dot = b + __shfl_down_sync(0xFFFFFFFFu, b, 1, 8);
        if (l == 0 && dot > 0.0f) sum = fmaf(s_wprime[h], dot, sum);
    }
    if (l == 0 && s < n_positions) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        scores[s] = __ldg(kscales + s) * sum;
#else
        scores[s] = (__ldg(kscales + s) * 256.0f) * sum;
#endif
    }
}

// One CTA = 4 warps x 4 rows = 16 consecutive positions; grid = ceil(n_positions / 16).
//   idx_dim == 128 : NCHUNK=1, all chunks valid (95B hot path)
//   idx_dim <  128 : NCHUNK=1, tail chunks masked (e.g. synth idx_dim=16, idx_dim=64)
//   idx_dim == 256 : NCHUNK=2, all chunks valid
//   128 < idx_dim < 256 : NCHUNK=2, tail chunks masked (e.g. idx_dim=144)
__global__ void __launch_bounds__(128)
k_indexer_scores_warp(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                      int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                      int n_positions, float* __restrict__ scores) {
    extern __shared__ float smem_f[];
    indexer_scores_vec_body<1, true>(qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores,
                                     (int) blockIdx.x * 16, smem_f);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_lt(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                         int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                         int n_positions, float* __restrict__ scores) {
    extern __shared__ float smem_f[];
    indexer_scores_vec_body<1, false>(qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores,
                                      (int) blockIdx.x * 16, smem_f);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_x2(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                         int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                         int n_positions, float* __restrict__ scores) {
    extern __shared__ float smem_f[];
    indexer_scores_vec_body<2, true>(qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores,
                                     (int) blockIdx.x * 16, smem_f);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_x2p(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                          int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                          int n_positions, float* __restrict__ scores) {
    extern __shared__ float smem_f[];
    indexer_scores_vec_body<2, false>(qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores,
                                      (int) blockIdx.x * 16, smem_f);
}

// Order-preserving float -> uint32 mapping for descending radix top-k.
// NaN maps to 0u (strictly below -Inf = 0x007FFFFFu) so NaN never displaces finite/Inf scores.
__device__ __forceinline__ uint32_t f32_to_desc_key(float f) {
    if (isnan(f)) return 0u;
    const uint32_t bits = __float_as_uint(f);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

// Phase 3B.5c: streamlined exact top-k.  The contract is unchanged from the old kernel: exact 32-bit
// descending key threshold (4 x 8-bit MSB radix, NaN -> 0u, -0.0 below +0.0) and output = every key > thresh
// in ascending index order followed by every key == thresh in ascending index order, capped at k.
//
// The old single-CTA loop was latency-bound: one key per thread per loop iteration (a load, then a shared atomic,
// then the next load), 4 uncoalesced per-thread-chunk passes for the compaction, and a 256-bin serial scan per radix
// pass.  This version keeps the same threshold/compaction semantics but: (1) histograms are warp-aggregated
// (__match_any_sync + one atomicAdd per distinct bucket per 32 keys); (2) each warp keeps U=8 independent 32-key
// blocks in flight per iteration (memory-level parallelism) in both the histogram and the compaction passes;
// (3) gt and eq counts are fused into one pass and written in one pass with warp ballots (ascending-index prefix per
// 32-key block); (4) the descending bin pick is a parallel 256-thread block scan instead of a serial thread-0 loop.
// For n > 65536 the M=1 launchers route to the exact multi-CTA k_topk_*_mcta template instead (see below).
constexpr int kNcM1TopkMctaMinN = 65536;

bool nc_topk_mcta_m1_launch(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream);
bool launch_topk_single(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream);

__device__ __forceinline__ void warp_hist_add(uint32_t* s_hist, uint32_t bucket) {
    const uint32_t same = __match_any_sync(0xFFFFFFFFu, bucket);
    if (bucket < 256u) {
        const int lane = (int) (threadIdx.x & 31u);
        if (lane == __ffs((int) same) - 1) atomicAdd(&s_hist[bucket], (uint32_t) __popc(same));
    }
}

template <bool DEV>
__device__ __forceinline__ void dsa_topk_radix_body(const float* __restrict__ scores, int n_host, int k_host,
                                                    const int32_t* __restrict__ d_pos,
                                                    int32_t* __restrict__ out_ids) {
    const int tid = (int) threadIdx.x;
    int n, k;
    if (DEV) {
        n = *d_pos + 1;              // graph-safe: active key count read on the device
        k = (k_host < n) ? k_host : n;
    } else {
        n = n_host;
        k = k_host;                  // already min(k, n) at the launcher
    }
    if (n <= 0 || k <= 0) return;
    constexpr int kWarps = 16;       // 512 threads
    constexpr int U = 8;             // 32-key blocks in flight per warp

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_gt[kWarps];
    __shared__ uint32_t s_eq[kWarps];
    __shared__ uint32_t s_off_gt[kWarps];
    __shared__ uint32_t s_off_eq[kWarps];
    __shared__ uint32_t s_wsum[kWarps];
    __shared__ uint32_t s_woff[kWarps];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_gt_total;

    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = k;
        s_gt_total = 0;
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;

    // 4 passes x 8 bits from MSB (24) down to LSB (0), descending order (bin 255 -> 0).
    for (int shift = 24; shift >= 0; shift -= 8) {
        const uint32_t prefix = s_prefix;
        const int rem = s_remaining;  // local copy: only the winning thread updates s_remaining at the end
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
        for (int base = 0; base < n; base += 512 * U) {
            uint32_t bucket[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int i = base + 512 * u + tid;
                uint32_t key = 0u;
                if (i < n) key = f32_to_desc_key(__ldg(scores + i));
                bucket[u] = (i < n && (key & pmask) == prefix) ? ((key >> shift) & 0xFFu) : 0xFFFFFFFFu;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) warp_hist_add(s_hist, bucket[u]);
        }
        __syncthreads();
        // Parallel descending pick: thread t < 256 owns bin 255-t; an inclusive block scan finds the first
        // prefix >= rem (prev < rem <= prev + count), i.e. the descending bin holding the rem-th key.
        const uint32_t val = (tid < 256) ? s_hist[255 - tid] : 0u;
        uint32_t x = val;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t y = __shfl_up_sync(0xFFFFFFFFu, x, off);
            if (lane >= off) x += y;
        }
        if (lane == 31) s_wsum[warp] = x;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int w = 0; w < kWarps; ++w) {
                s_woff[w] = acc;
                acc += s_wsum[w];
            }
        }
        __syncthreads();
        const uint32_t incl = x + s_woff[warp];
        const uint32_t prev = incl - val;
        if (tid < 256 && (int) incl >= rem && (int) prev < rem) {
            s_prefix = prefix | ((uint32_t) (255 - tid) << shift);
            s_remaining = rem - (int) prev;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;

    // Warp-contiguous ascending ranges: warp w owns [w*n/16, (w+1)*n/16).
    const int lo = (int) (((int64_t) warp * n) / kWarps);
    const int hi = (int) (((int64_t) (warp + 1) * n) / kWarps);

    // Fused pass A: per-warp gt/eq counts in U-block batches of coalesced 32-key blocks.
    uint32_t lgt = 0u, leq = 0u;
    for (int b = lo; b < hi; b += 32 * U) {
        uint32_t key[U];
        bool in[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = b + 32 * u + lane;
            in[u] = i < hi;
            key[u] = in[u] ? f32_to_desc_key(__ldg(scores + i)) : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            lgt += (in[u] && key[u] > thresh) ? 1u : 0u;
            leq += (in[u] && key[u] == thresh) ? 1u : 0u;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lgt += __shfl_down_sync(0xFFFFFFFFu, lgt, off);
        leq += __shfl_down_sync(0xFFFFFFFFu, leq, off);
    }
    if (lane == 0) {
        s_gt[warp] = lgt;
        s_eq[warp] = leq;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t ag = 0u, ae = 0u;
        for (int w = 0; w < kWarps; ++w) {
            s_off_gt[w] = ag;
            ag += s_gt[w];
        }
        ae = ag;  // ties start after every strictly-greater element
        s_gt_total = (int32_t) ag;
        for (int w = 0; w < kWarps; ++w) {
            s_off_eq[w] = ae;
            ae += s_eq[w];
        }
    }
    __syncthreads();
    const bool need_eq = (int) s_gt_total < k;

    // Fused pass B: write gt and eq ids in ascending index order using warp ballots.
    uint32_t run_gt = s_off_gt[warp];
    uint32_t run_eq = s_off_eq[warp];
    const uint32_t lower = (1u << lane) - 1u;
    for (int b = lo; b < hi; b += 32 * U) {
        uint32_t key[U];
        bool in[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = b + 32 * u + lane;
            in[u] = i < hi;
            key[u] = in[u] ? f32_to_desc_key(__ldg(scores + i)) : 0u;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = b + 32 * u + lane;
            const bool gt = in[u] && key[u] > thresh;
            const bool eq = in[u] && key[u] == thresh;
            const uint32_t mgt = __ballot_sync(0xFFFFFFFFu, gt);
            const uint32_t meq = __ballot_sync(0xFFFFFFFFu, eq);
            if (gt) {
                const uint32_t pos = run_gt + (uint32_t) __popc(mgt & lower);
                if ((int) pos < k) out_ids[pos] = (int32_t) i;
            }
            if (need_eq && eq) {
                const uint32_t pos = run_eq + (uint32_t) __popc(meq & lower);
                if ((int) pos < k) out_ids[pos] = (int32_t) i;
            }
            run_gt += (uint32_t) __popc(mgt);
            if (need_eq) run_eq += (uint32_t) __popc(meq);
        }
    }
}

__global__ void __launch_bounds__(512)
k_dsa_topk_radix(const float* __restrict__ scores, int n, int k, int32_t* __restrict__ out_ids) {
    dsa_topk_radix_body<false>(scores, n, k, nullptr, out_ids);
}

bool launch_topk_single(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream) {
    if (k <= 0 || n <= 0) return true;
    const int kk = (k < n) ? k : n;
    k_dsa_topk_radix<<<1, 512, 0, to_stream(stream)>>>(scores, n, kk, out_ids);
    return check_cuda("dsa_topk_gpu", err);
}

bool nc_indexer_scores(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim, const uint8_t* kcache,
                       const float* kscales, int n_positions, float* scores, std::string& err, void* stream) {
    if (n_positions <= 0) return true;
    // Phase 3B.5c: the vectorized 8-lanes/row kernel needs idx_dim to be a multiple of 16 (16-byte K chunks and
    // 16-byte-aligned rows).  Other geometries keep the scalar kernel; idx_dim <= 128 uses one chunk per lane and
    // 128 < idx_dim <= 256 two chunks.
    if ((idx_dim & 15) == 0 && idx_dim > 0 && idx_dim <= 256 && heads <= 16) {
        const int wp_pad = (heads + 3) & ~3;
        const size_t smem = (size_t) (wp_pad + heads * idx_dim) * sizeof(float);
        const int grid = (n_positions + 15) / 16;
        if (idx_dim <= 128) {
            if (idx_dim == 128)
                k_indexer_scores_warp<<<grid, 128, smem, to_stream(stream)>>>(
                    qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores);
            else
                k_indexer_scores_warp_lt<<<grid, 128, smem, to_stream(stream)>>>(
                    qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores);
            return check_cuda("indexer_scores_warp", err);
        }
        if (idx_dim == 256)
            k_indexer_scores_warp_x2<<<grid, 128, smem, to_stream(stream)>>>(
                qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores);
        else
            k_indexer_scores_warp_x2p<<<grid, 128, smem, to_stream(stream)>>>(
                qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions, scores);
        return check_cuda("indexer_scores_warp_x2", err);
    }
    k_indexer_scores<<<(n_positions + 127) / 128, 128, 0, to_stream(stream)>>>(qbytes, wprime, heads, idx_dim, kcache,
                                                                               kscales, n_positions, scores);
    return check_cuda("indexer_scores", err);
}

bool nc_dsa_topk_gpu(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream) {
    if (k <= 0 || n <= 0) return true;
    // Phase 3B.5c: at long context (n > 65536) the exact multi-CTA mcta template (32 splits, same 4-pass threshold
    // and per-CTA ascending gt/eq offsets) is far faster than one CTA scanning 150K keys; the unit bench and
    // bitwise parity cover both paths.  Short/medium context keeps the single-CTA kernel (1 launch, no split CTAs).
    if (n > kNcM1TopkMctaMinN) return nc_topk_mcta_m1_launch(scores, n, k, out_ids, err, stream);
    return launch_topk_single(scores, n, k, out_ids, err, stream);
}
// NC-3: MQA-shared Split-K M=1 sparse attention (loads each KV row ONCE across all 16 Q heads, 4B coalesced).
__global__ void __launch_bounds__(64)
k_sparse_attn_mqa16_d256_split(const float* __restrict__ q,
                               const uint8_t* __restrict__ kcache,
                               const float* __restrict__ kscales,
                               const uint8_t* __restrict__ vcache,
                               const float* __restrict__ vscales,
                               const int32_t* __restrict__ selected,
                               int sel_count, int kv_block, float scale, int nblocks,
                               int split_k, float* __restrict__ split_out) {
    __shared__ float s_dot[16][2];
    const int tid = (int) threadIdx.x;  // 0..63
    const int sp = (int) blockIdx.x;
    const int d0 = tid * 4;
    const int blk = d0 / kv_block;
    const int chunk = (sel_count + split_k - 1) / split_k;
    const int i0 = sp * chunk;
    const int i1 = min(sel_count, i0 + chunk);
    if (i0 >= i1) {
        // Phase 3A.7: empty tail split. Write only the (m, l) sentinel so the reduce step skips this
        // split (l <= 0) without loading q or writing the 16 KB payload.
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                float* dst = split_out + ((size_t) h * split_k + sp) * 260;
                dst[256] = -INFINITY;
                dst[257] = 0.0f;
            }
        }
        return;
    }

    float4 qv[16];
    float4 acc[16];
    float m_max[16];
    float l_sum[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        qv[h] = __ldg(reinterpret_cast<const float4*>(q + h * 256 + d0));
        acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[h] = -INFINITY;
        l_sum[h] = 0.0f;
    }
    const int lane = tid & 31;
    const int half_id = tid >> 5;  // 0 or 1

    for (int i = i0; i < i1; ++i) {
        const int s = __ldg(selected + i);
        const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kcache + (size_t) s * 256 + d0));
        const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vcache + (size_t) s * 256 + d0));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const float ks = __ldg(kscales + (size_t) s * nblocks + blk);
        const float vs = __ldg(vscales + (size_t) s * nblocks + blk);
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
        unpack_e4m3x4(v4, vf0, vf1, vf2, vf3);
#else
        const float ks = __ldg(kscales + (size_t) s * nblocks + blk) * 256.0f;
        const float vs = __ldg(vscales + (size_t) s * nblocks + blk) * 256.0f;
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        unpack_e4m3x4_sm8_s8(k4, kf0, kf1, kf2, kf3);
        unpack_e4m3x4_sm8_s8(v4, vf0, vf1, vf2, vf3);
#endif
        kf0 *= ks; kf1 *= ks; kf2 *= ks; kf3 *= ks;
        vf0 *= vs; vf1 *= vs; vf2 *= vs; vf3 *= vs;

        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            float dot = fmaf(qv[h].x, kf0,
                        fmaf(qv[h].y, kf1,
                        fmaf(qv[h].z, kf2,
                             qv[h].w * kf3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) s_dot[h][half_id] = dot;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float sc = (s_dot[h][0] + s_dot[h][1]) * scale;
            const float mn = fmaxf(m_max[h], sc);
            const float alpha = (m_max[h] == -INFINITY) ? 0.0f : expf(m_max[h] - mn);
            const float p = expf(sc - mn);
            l_sum[h] = l_sum[h] * alpha + p;
            m_max[h] = mn;
            acc[h].x = fmaf(p, vf0, acc[h].x * alpha);
            acc[h].y = fmaf(p, vf1, acc[h].y * alpha);
            acc[h].z = fmaf(p, vf2, acc[h].z * alpha);
            acc[h].w = fmaf(p, vf3, acc[h].w * alpha);
        }
        __syncthreads();
    }

    // Store per-(head, split): [260] floats (16-byte aligned for float4!)
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        float* dst = split_out + ((size_t) h * split_k + sp) * 260;
        *reinterpret_cast<float4*>(dst + d0) = acc[h];
        if (tid == 0) {
            dst[256] = m_max[h];
            dst[257] = l_sum[h];
        }
    }
}

__global__ void __launch_bounds__(64)
k_sparse_attn_mqa16_d256_reduce(const float* __restrict__ split_out, int split_k, float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;  // 0..63
    const int d0 = tid * 4;
    float m_max = -INFINITY;
    for (int sp = 0; sp < split_k; ++sp) {
        const float* src = split_out + ((size_t) h * split_k + sp) * 260;
        const float l = src[257];
        if (l > 0.0f) m_max = fmaxf(m_max, src[256]);
    }
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float l_tot = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        const float* src = split_out + ((size_t) h * split_k + sp) * 260;
        const float l = src[257];
        if (l <= 0.0f) continue;
        const float w = expf(src[256] - m_max);
        l_tot += l * w;
        const float4 v = *reinterpret_cast<const float4*>(src + d0);
        acc.x = fmaf(w, v.x, acc.x);
        acc.y = fmaf(w, v.y, acc.y);
        acc.z = fmaf(w, v.z, acc.z);
        acc.w = fmaf(w, v.w, acc.w);
    }
    const float inv = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    *reinterpret_cast<float4*>(out + h * 256 + d0) = acc;
}

bool nc_sparse_attn(const float* q, const uint8_t* kcache, const float* kscales, const uint8_t* vcache,
                    const float* vscales, const int32_t* selected, int sel_count, int n_heads, int head_dim,
                    int kv_block, float scale, float* out, std::string& err, void* stream,
                    float* split_scratch, int split_k) {
    const int nblocks = head_dim / kv_block;
    if (split_scratch != nullptr && split_k > 1 && n_heads == 16 && head_dim == 256 &&
        (kv_block % 4) == 0 && sel_count >= 128) {
        k_sparse_attn_mqa16_d256_split<<<split_k, 64, 0, to_stream(stream)>>>(
            q, kcache, kscales, vcache, vscales, selected, sel_count, kv_block, scale, nblocks,
            split_k, split_scratch);
        if (!check_cuda("sparse_attn_mqa_split", err)) return false;
        k_sparse_attn_mqa16_d256_reduce<<<16, 64, 0, to_stream(stream)>>>(split_scratch, split_k, out);
        return check_cuda("sparse_attn_mqa_reduce", err);
    }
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

bool nc_mxfp4_linear_raw_idx(const float* x, const uint8_t* blk_base, int64_t rec_bytes, int64_t codes_off,
                             int64_t scales_off, const int32_t* d_ids, const float* d_wts, int k, int in, int out,
                             float alpha, bool use_wt, float* y, std::string& err, void* stream) {
    if (out <= 0 || in <= 0) return true;
    if (blk_base == nullptr || d_ids == nullptr) {
        err = "NEMOCHONK: mxfp4_linear_raw_idx null argument";
        return false;
    }
    k_mxfp4_linear_raw_idx<<<(out + 127) / 128, 128, 0, to_stream(stream)>>>(
        x, blk_base, rec_bytes, codes_off, scales_off, d_ids, d_wts, k, in, out, alpha, use_wt ? 1 : 0, y);
    return check_cuda("mxfp4_linear_raw_idx", err);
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
    if (m >= 2 && (in & 31) == 0 && (out & 15) == 0 && nc_native_mxfp8_prefill_enabled()) {
        struct ActScratch {
            std::mutex mu;
            uint8_t* q = nullptr;
            uint8_t* s = nullptr;
            size_t q_cap = 0;
            size_t s_cap = 0;
            ~ActScratch() {
                if (q != nullptr) cudaFree(q);
                if (s != nullptr) cudaFree(s);
            }
            bool ensure(size_t q_need, size_t s_need) {
                if (q_need > q_cap) {
                    if (q != nullptr) {
                        cudaFree(q);
                        q = nullptr;
                        q_cap = 0;
                    }
                    void* p = nullptr;
                    if (cudaMalloc(&p, q_need) != cudaSuccess) return false;
                    q = static_cast<uint8_t*>(p);
                    q_cap = q_need;
                }
                if (s_need > s_cap) {
                    if (s != nullptr) {
                        cudaFree(s);
                        s = nullptr;
                        s_cap = 0;
                    }
                    void* p = nullptr;
                    if (cudaMalloc(&p, s_need) != cudaSuccess) return false;
                    s = static_cast<uint8_t*>(p);
                    s_cap = s_need;
                }
                return true;
            }
        };
        static ActScratch scratch;
        std::lock_guard<std::mutex> lock(scratch.mu);
        const size_t q_need = (size_t) m * (size_t) in;
        const size_t s_need = (size_t) m * (size_t) (in >> 5);
        if (scratch.ensure(q_need, s_need)) {
            if (nc_mxfp8_quant_act_ue8m0(x, m, in, false, scratch.q, scratch.s, err, stream) &&
                nc_mxfp8_mxfp8_gemm_sm89(scratch.q, scratch.s, Wq, Ws, m, out, in, y, out, err, stream)) {
                return true;
            }
            err.clear();
        }
    }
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

// The per-row escape list (esc_col[esc_off[row]..esc_off[row+1])) is appended by nc_pal12_pack in
// increasing column order, so it is sorted by column. Real checkpoint GDP rows carry up to ~350
// escapes (wq/wv outliers; wo rows of 40-150 are common in 29/32 GDP layers), so the old linear scan
// per escaped weight was O(escapes) and made the slowest warp of a GEMV the kernel tail (it dominated
// live gdp_proj on 4070 Ti and A100). Binary search makes it O(log escapes); column indices are
// unique within a row.
__device__ __forceinline__ uint32_t esc_lower_bound(const uint32_t* __restrict__ esc_col,
                                                    uint32_t lo, uint32_t hi, uint32_t col) {
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        if (esc_col[mid] < col) lo = mid + 1;
        else hi = mid;
    }
    return lo;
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
        // Escape path: smv/ew cover the 8 consecutive columns k_base..k_base+7. Since the row's
        // escape list is sorted, ONE binary search for the first escaped column >= k_base finds
        // every escaped column of this group, and those entries are consecutive in the list. So the
        // walk below (advance e for each code-15 weight, in column order) reads the same exponent
        // bytes the old per-weight scan returned; any_nibble_15(ew) guarantees at least one hit.
        uint32_t e = esc_lower_bound(esc_col, esc_off[row], esc_off[row + 1], (uint32_t) k_base);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.x >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
            uint32_t exp_bits = 0u;
            if (c < 15u) {
                exp_bits = s_pal32[c];
            } else {
                exp_bits = static_cast<uint32_t>(esc_exp[e]) << 23;
                ++e;
            }
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | exp_bits;
            acc = fmaf(__uint_as_float(bits), xf[j], acc);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t smb = (smv.y >> (j * 8)) & 0xFFu;
            const uint32_t c = (ew >> ((j + 4) * 4)) & 0x0Fu;
            uint32_t exp_bits = 0u;
            if (c < 15u) {
                exp_bits = s_pal32[c];
            } else {
                exp_bits = static_cast<uint32_t>(esc_exp[e]) << 23;
                ++e;
            }
            const uint32_t bits = ((smb & 0x80u) << 24) | ((smb & 0x7Fu) << 16) | exp_bits;
            acc = fmaf(__uint_as_float(bits), xf[4 + j], acc);
        }
    }
    return acc;
}

// Phase 3A.5: 128-bit streaming pal12_opt (ld.global.cs.v4.u32 sm + v2.u32 e4 = 16 wts/lane, shared x).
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
    __shared__ float s_x[4096];
    const int tid = (int) threadIdx.x;
    if (tid < 16) s_pal32[tid] = pal32[tid];
    const bool use_smem = (in_dim <= 4096 && (in_dim & 3) == 0);
    if (use_smem) {
        const int v4 = in_dim >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(x);
        float4* dst4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < v4; i += 128) dst4[i] = __ldg(src4 + i);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= out_dim) return;

    const int64_t row_off = (int64_t) row * in_dim;
    const uint8_t* sm_row = sm + row_off;
    const uint8_t* e4_row = e4 + (row_off >> 1);
    const float* xsrc = use_smem ? s_x : x;

    float acc = 0.0f;
    int k = lane * 16;
    for (; k + 527 < in_dim; k += 1024) {
        const uint4 sm16_0 = nc_ld_cs_v4(sm_row + k);
        const uint2 ew8_0 = nc_ld_cs_v2(e4_row + (k >> 1));
        const uint4 sm16_1 = nc_ld_cs_v4(sm_row + k + 512);
        const uint2 ew8_1 = nc_ld_cs_v2(e4_row + ((k + 512) >> 1));
        const float4 x00 = *reinterpret_cast<const float4*>(xsrc + k);
        const float4 x01 = *reinterpret_cast<const float4*>(xsrc + k + 4);
        const float4 x02 = *reinterpret_cast<const float4*>(xsrc + k + 8);
        const float4 x03 = *reinterpret_cast<const float4*>(xsrc + k + 12);
        acc = pal12_dot8(make_uint2(sm16_0.x, sm16_0.y), ew8_0.x, s_pal32, esc_off, esc_col, esc_exp, row, k, x00, x01, acc);
        acc = pal12_dot8(make_uint2(sm16_0.z, sm16_0.w), ew8_0.y, s_pal32, esc_off, esc_col, esc_exp, row, k + 8, x02, x03, acc);
        const float4 x10 = *reinterpret_cast<const float4*>(xsrc + k + 512);
        const float4 x11 = *reinterpret_cast<const float4*>(xsrc + k + 516);
        const float4 x12 = *reinterpret_cast<const float4*>(xsrc + k + 520);
        const float4 x13 = *reinterpret_cast<const float4*>(xsrc + k + 524);
        acc = pal12_dot8(make_uint2(sm16_1.x, sm16_1.y), ew8_1.x, s_pal32, esc_off, esc_col, esc_exp, row, k + 512, x10, x11, acc);
        acc = pal12_dot8(make_uint2(sm16_1.z, sm16_1.w), ew8_1.y, s_pal32, esc_off, esc_col, esc_exp, row, k + 520, x12, x13, acc);
    }
    for (; k + 15 < in_dim; k += 512) {
        const uint4 sm16 = nc_ld_cs_v4(sm_row + k);
        const uint2 ew8 = nc_ld_cs_v2(e4_row + (k >> 1));
        const float4 x0 = *reinterpret_cast<const float4*>(xsrc + k);
        const float4 x1 = *reinterpret_cast<const float4*>(xsrc + k + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xsrc + k + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xsrc + k + 12);
        acc = pal12_dot8(make_uint2(sm16.x, sm16.y), ew8.x, s_pal32, esc_off, esc_col, esc_exp, row, k, x0, x1, acc);
        acc = pal12_dot8(make_uint2(sm16.z, sm16.w), ew8.y, s_pal32, esc_off, esc_col, esc_exp, row, k + 8, x2, x3, acc);
    }
    for (int kt = k; kt < in_dim; kt += 8) {
        if (kt + 7 < in_dim) {
            const uint2 smv = nc_ld_cs_v2(sm_row + kt);
            const uint32_t ew = __ldg(reinterpret_cast<const uint32_t*>(e4_row + (kt >> 1)));
            const float4 x0 = *reinterpret_cast<const float4*>(xsrc + kt);
            const float4 x1 = *reinterpret_cast<const float4*>(xsrc + kt + 4);
            acc = pal12_dot8(smv, ew, s_pal32, esc_off, esc_col, esc_exp, row, kt, x0, x1, acc);
        }
        break;
    }
    #pragma unroll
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
            // Same sorted-list lookup as pal12_dot8: this thread's 8 weights are the consecutive
            // columns i*8..i*8+7, so ONE binary search for the first escaped column >= i*8 finds all
            // of them (the row's escape list is sorted; see esc_lower_bound), instead of a linear scan
            // per escaped weight that made high-escape rows the unpack tail.
            const uint32_t col_base = (uint32_t) (i << 3);
            uint32_t e = esc_lower_bound(esc_col, esc_off[row], esc_off[row + 1], col_base);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t sw = (j < 4) ? smv.x : smv.y;
                const uint32_t smb = (sw >> ((j & 3) * 8)) & 0xFFu;
                const uint32_t c = (ew >> (j * 4)) & 0x0Fu;
                uint8_t exp8 = 0;
                if (c < 15u) {
                    exp8 = s_pal8[c];
                } else {
                    exp8 = esc_exp[e];
                    ++e;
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

// Phase 3B.5a: `nc_pal12_pack` now lives in nc_pal12_cache.cpp as a row-parallel CPU encoder (bitwise identical
// output; declared in nc_kernels.hpp so existing callers are unchanged).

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

// Wave 1d-4: Fully parallel 2D depthwise causal conv (K=4, float4-coalesced, zero serial t loop!).
// Read-only on state; state is updated by a tiny 2 us follow-up kernel to eliminate any read/write race.
__global__ void __launch_bounds__(256)
k_causal_conv_silu_k4_par(const float* __restrict__ x, int ld_x,
                          const uint16_t* __restrict__ w, const float* __restrict__ state,
                          int conv_dim, int m, float* __restrict__ out) {
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int t0 = (int) blockIdx.y * 8;
    if (c >= conv_dim || t0 >= m) return;
    const uint16_t* wc = w + (size_t) c * 4u;
    const float w0 = bf16_bits_to_f32(__ldg(wc + 0));
    const float w1 = bf16_bits_to_f32(__ldg(wc + 1));
    const float w2 = bf16_bits_to_f32(__ldg(wc + 2));
    const float w3 = bf16_bits_to_f32(__ldg(wc + 3));
    const float* sc = state + (size_t) c * 3u;
    const int tend = (t0 + 8 <= m) ? (t0 + 8) : m;

    auto get_x = [&](int ti) -> float {
        if (ti < 0) return __ldg(sc + (ti + 3));
        return __ldg(x + (int64_t) ti * ld_x + c);
    };
    float x0 = get_x(t0 - 3);
    float x1 = get_x(t0 - 2);
    float x2 = get_x(t0 - 1);
    for (int t = t0; t < tend; ++t) {
        const float x3 = __ldg(x + (int64_t) t * ld_x + c);
        const float y = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, w0 * x0)));
        out[(int64_t) t * conv_dim + c] = siluf_(y);
        x0 = x1; x1 = x2; x2 = x3;
    }
}

__global__ void __launch_bounds__(256)
k_causal_conv_state_update(const float* __restrict__ x, int ld_x, int conv_dim, int K, int m,
                           float* __restrict__ state) {
    const int c = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (c >= conv_dim) return;
    const int km1 = K - 1;
    float* sc = state + (size_t) c * (size_t) km1;
    for (int j = 0; j < km1; ++j) {
        const int src_t = m - km1 + j;
        if (src_t >= 0) {
            sc[j] = __ldg(x + (int64_t) src_t * ld_x + c);
        } else {
            sc[j] = sc[j + m];
        }
    }
}

// Wave 1d-4: 1-warp-per-row float4 L2-norm + gates (qk=128 -> 32 lanes x float4, 1 read of gconv!).
__global__ void __launch_bounds__(128)
k_gdp_l2norm_gates_batched_f4_128(const float* __restrict__ gconv,
                                  const float* __restrict__ gdecay_in,
                                  const float* __restrict__ gbeta_in,
                                  const uint16_t* __restrict__ dt_bias,
                                  const uint16_t* __restrict__ A_log,
                                  int heads, int H, int conv_dim, int m,
                                  float qscale, float eps,
                                  float* __restrict__ gqn_out, float* __restrict__ gkn_out,
                                  float* __restrict__ gg_out, float* __restrict__ gbeta_out) {
    const int t = (int) blockIdx.x;
    if (t >= m) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_dim = heads * 128;
    const int k_rows = heads * H;
    const int total_norm_rows = heads + k_rows;
    const int r = (int) blockIdx.y * 4 + warp;
    if (r < total_norm_rows) {
        const bool is_q = (r < heads);
        const float* conv_t = gconv + (int64_t) t * conv_dim;
        const float* xr = is_q ? (conv_t + (size_t) r * 128u)
                               : (conv_t + q_dim + (size_t) (r - heads) * 128u);
        const float4 v = __ldg(reinterpret_cast<const float4*>(xr) + lane);
        float s = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        const float inv = rsqrtf(s + eps) * (is_q ? qscale : 1.0f);
        float* orow = is_q ? (gqn_out + (int64_t) t * q_dim + (size_t) r * 128u)
                           : (gkn_out + (int64_t) t * (k_rows * 128u) + (size_t) (r - heads) * 128u);
        reinterpret_cast<float4*>(orow)[lane] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
    }
    if (blockIdx.y == 0) {
        for (int i = tid; i < heads; i += 128) {
            const float z = __ldg(gdecay_in + (int64_t) t * heads + i) + bf16_bits_to_f32(__ldg(dt_bias + i));
            const float sp = z > 20.0f ? z : log1pf(expf(z));
            gg_out[(int64_t) t * heads + i] = -expf(bf16_bits_to_f32(__ldg(A_log + i))) * sp;
        }
        for (int i = tid; i < k_rows; i += 128) {
            gbeta_out[(int64_t) t * k_rows + i] = sigmoidf_(__ldg(gbeta_in + (int64_t) t * k_rows + i));
        }
    }
}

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
    if (K == 4 && m >= 4) {
        dim3 g((unsigned) ((conv_dim + 255) / 256), (unsigned) ((m + 7) / 8));
        k_causal_conv_silu_k4_par<<<g, 256, 0, to_stream(stream)>>>(x, ld_x, w, state, conv_dim, m, out);
        if (!check_cuda("causal_conv_silu_k4_par", err)) return false;
        k_causal_conv_state_update<<<(unsigned) ((conv_dim + 255) / 256), 256, 0, to_stream(stream)>>>(
            x, ld_x, conv_dim, K, m, state);
        return check_cuda("causal_conv_state_update", err);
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
    if (qk == 128) {
        const int total_norm_rows = heads + heads * H;
        dim3 g((unsigned) m, (unsigned) ((total_norm_rows + 3) / 4));
        k_gdp_l2norm_gates_batched_f4_128<<<g, 128, 0, to_stream(stream)>>>(
            gconv, gdecay_in, gbeta_in, dt_bias, A_log, heads, H, conv_dim, m, qscale, eps,
            gqn_out, gkn_out, gg_out, gbeta_out);
        return check_cuda("gdp_l2norm_gates_batched_f4_128", err);
    }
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

// Phase 1c: Chunkwise WY Tensor-Core Gated DeltaProduct (BT=32, H=3, L=96, qk=128, vdim=64).
// Exact mathematical equivalence to sequential k_gdp_recurrence_batched_sh128 with 16x fewer sequential steps.
namespace {
constexpr int kWyBT = 32;
constexpr int kWyH = 3;
constexpr int kWyL = kWyBT * kWyH;  // 96
constexpr int kWyK = 128;
constexpr int kWyV = 64;

struct GdpWyScratch {
    std::mutex mu;
    int cap_b = 0;  // heads * n_chunks
    int cap_h = 0;
    __nv_bfloat16* k_bf16 = nullptr;   // [B, 96, 128]
    __nv_bfloat16* q_bf16 = nullptr;   // [B, 32, 128]
    float* u_f32 = nullptr;            // [B, 96, 64] (holds V_raw then solved U)
    float* w_f32 = nullptr;            // [B, 96, 128]
    __nv_bfloat16* w_bf16 = nullptr;   // [B, 96, 128]
    float* kk_f32 = nullptr;           // [B, 96, 96]
    float* qk_f32 = nullptr;           // [B, 32, 96]
    __nv_bfloat16* qk_bf16 = nullptr;  // [B, 32, 96]
    float* g_cum = nullptr;            // [B, 32]
    float* beta_s = nullptr;           // [B, 96]
    __nv_bfloat16* s_bf16 = nullptr;   // [heads, 64, 128]
    float* d_f32 = nullptr;            // [heads, 96, 64]
    __nv_bfloat16* d_bf16 = nullptr;   // [heads, 96, 64]
    __nv_bfloat16* ds_bf16 = nullptr;  // [heads, 96, 64]
    float* o_tmp = nullptr;            // [heads, 32, 64]

    ~GdpWyScratch() { release(); }
    void release() {
        auto fp = [](auto*& p) {
            if (p != nullptr) { cudaFree(p); p = nullptr; }
        };
        fp(k_bf16); fp(q_bf16); fp(u_f32); fp(w_f32); fp(w_bf16);
        fp(kk_f32); fp(qk_f32); fp(qk_bf16); fp(g_cum); fp(beta_s);
        fp(s_bf16); fp(d_f32); fp(d_bf16); fp(ds_bf16); fp(o_tmp);
        cap_b = 0; cap_h = 0;
    }
    bool ensure(int B, int heads) {
        if (B <= cap_b && heads <= cap_h && k_bf16 != nullptr) return true;
        release();
        const int nb = (B > 384) ? B : 384;
        const int nh = (heads > 24) ? heads : 24;
        if (cudaMalloc(&k_bf16, (size_t) nb * kWyL * kWyK * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&q_bf16, (size_t) nb * kWyBT * kWyK * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&u_f32, (size_t) nb * kWyL * kWyV * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&w_f32, (size_t) nb * kWyL * kWyK * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&w_bf16, (size_t) nb * kWyL * kWyK * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&kk_f32, (size_t) nb * kWyL * kWyL * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&qk_f32, (size_t) nb * kWyBT * kWyL * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&qk_bf16, (size_t) nb * kWyBT * kWyL * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&g_cum, (size_t) nb * kWyBT * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&beta_s, (size_t) nb * kWyL * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&s_bf16, (size_t) nh * kWyV * kWyK * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&d_f32, (size_t) nh * kWyL * kWyV * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_bf16, (size_t) nh * kWyL * kWyV * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&ds_bf16, (size_t) nh * kWyL * kWyV * sizeof(__nv_bfloat16)) != cudaSuccess ||
            cudaMalloc(&o_tmp, (size_t) nh * kWyBT * kWyV * sizeof(float)) != cudaSuccess) {
            release();
            return false;
        }
        cap_b = nb; cap_h = nh;
        return true;
    }
};

GdpWyScratch& gdp_wy_scratch() {
    static GdpWyScratch ws;
    return ws;
}

// Pack [m, heads, ...] inputs into chunk-major [b = c*heads + h, ...] layouts + cumsum G.
__global__ void __launch_bounds__(256)
k_gdp_wy_pack(const float* __restrict__ qn, const float* __restrict__ kn,
              const float* __restrict__ v_base, int ld_v,
              const float* __restrict__ g, const float* __restrict__ beta,
              int heads, int m, int n_chunks,
              __nv_bfloat16* __restrict__ k_bf16, __nv_bfloat16* __restrict__ q_bf16,
              float* __restrict__ u_f32, float* __restrict__ w_f32,
              float* __restrict__ g_cum, float* __restrict__ beta_s) {
    const int h = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    if (h >= heads || c >= n_chunks) return;
    const int b = c * heads + h;
    const int t0 = c * kWyBT;
    const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
    const int tid = (int) threadIdx.x;

    __shared__ float s_gc[kWyBT];
    __shared__ float s_bt[kWyL];
    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < kWyBT; ++t) {
            if (t < len) acc += __ldg(g + (int64_t) (t0 + t) * heads + h);
            s_gc[t] = acc;
            g_cum[(size_t) b * kWyBT + t] = acc;
        }
    }
    if (tid < kWyL) {
        const int t = tid / kWyH;
        const int j = tid - t * kWyH;
        const float bv = (t < len) ? __ldg(beta + (int64_t) (t0 + t) * (heads * kWyH) + h * kWyH + j) : 0.0f;
        s_bt[tid] = bv;
        beta_s[(size_t) b * kWyL + tid] = bv;
    }
    __syncthreads();

    const int q_stride = heads * kWyK;
    const int k_stride = heads * kWyH * kWyK;
    // Pack Q: [32, 128] = 4096 elems.
    __nv_bfloat16* q_dst = k_bf16; (void) q_dst;
    __nv_bfloat16* qb = q_bf16 + (size_t) b * (kWyBT * kWyK);
    for (int idx = tid; idx < kWyBT * kWyK; idx += 256) {
        const int t = idx >> 7;
        const int d = idx & 127;
        const float qv = (t < len) ? __ldg(qn + (int64_t) (t0 + t) * q_stride + h * kWyK + d) : 0.0f;
        qb[idx] = __float2bfloat16_rn(qv);
    }
    // Pack K (bf16) and initial W_raw = beta * exp(G) * K (f32): [96, 128] = 12288 elems.
    __nv_bfloat16* kb = k_bf16 + (size_t) b * (kWyL * kWyK);
    float* wb = w_f32 + (size_t) b * (kWyL * kWyK);
    for (int idx = tid; idx < kWyL * kWyK; idx += 256) {
        const int s = idx >> 7;
        const int d = idx & 127;
        const int t = s / kWyH;
        const int j = s - t * kWyH;
        const float kv = (t < len) ? __ldg(kn + (int64_t) (t0 + t) * k_stride + (h * kWyH + j) * kWyK + d) : 0.0f;
        kb[idx] = __float2bfloat16_rn(kv);
        wb[idx] = (t < len) ? (kv * s_bt[s] * expf(s_gc[t])) : 0.0f;
    }
    // Pack initial U_raw = beta * V (f32): [96, 64] = 6144 elems.
    float* ub = u_f32 + (size_t) b * (kWyL * kWyV);
    for (int idx = tid; idx < kWyL * kWyV; idx += 256) {
        const int s = idx >> 6;
        const int d = idx & 63;
        const int t = s / kWyH;
        const int j = s - t * kWyH;
        const float vv = (t < len) ? __ldg(v_base + (int64_t) (t0 + t) * ld_v + (h * kWyH + j) * kWyV + d) : 0.0f;
        ub[idx] = (t < len) ? (vv * s_bt[s]) : 0.0f;
    }
}

// Forward substitution for (I + A) W = W_raw and (I + A) U = U_raw, plus mask & decay QK.
// Parallel across ALL B = heads * n_chunks blocks; 192 threads own columns [W(128) | U(64)].
__global__ void __launch_bounds__(256)
k_gdp_wy_solve(int n_chunks, int heads, int m,
               const float* __restrict__ kk_f32, const float* __restrict__ g_cum,
               const float* __restrict__ beta_s,
               float* __restrict__ w_f32, __nv_bfloat16* __restrict__ w_bf16,
               float* __restrict__ u_f32,
               const float* __restrict__ qk_f32, __nv_bfloat16* __restrict__ qk_bf16) {
    const int h = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    if (h >= heads || c >= n_chunks) return;
    const int b = c * heads + h;
    const int t0 = c * kWyBT;
    const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
    const int L = len * kWyH;
    const int tid = (int) threadIdx.x;

    __shared__ float s_gc[kWyBT];
    __shared__ float s_bt[kWyL];
    __shared__ float s_a[kWyL];
    if (tid < kWyBT) s_gc[tid] = g_cum[(size_t) b * kWyBT + tid];
    if (tid < kWyL) s_bt[tid] = beta_s[(size_t) b * kWyL + tid];
    __syncthreads();

    const float* kkb = kk_f32 + (size_t) b * (kWyL * kWyL);
    float* wb = w_f32 + (size_t) b * (kWyL * kWyK);
    float* ub = u_f32 + (size_t) b * (kWyL * kWyV);
    __nv_bfloat16* wbb = w_bf16 + (size_t) b * (kWyL * kWyK);

    // Column assignment: tid 0..127 -> W col tid, tid 128..191 -> U col tid-128.
    const bool is_w = (tid < kWyK);
    const bool is_u = (tid >= kWyK && tid < kWyK + kWyV);
    const int col = is_w ? tid : (tid - kWyK);
    float* mat = is_w ? wb : ub;
    const int ldm = is_w ? kWyK : kWyV;

    for (int s = 0; s < L; ++s) {
        if (tid < s) {
            const float gs = s_gc[s / kWyH];
            const float gr = s_gc[tid / kWyH];
            s_a[tid] = s_bt[s] * expf(gs - gr) * __ldg(kkb + s * kWyL + tid);
        }
        __syncthreads();
        if (s > 0 && (is_w || is_u)) {
            float val = mat[s * ldm + col];
            for (int r = 0; r < s; ++r) {
                val = fmaf(-s_a[r], mat[r * ldm + col], val);
            }
            mat[s * ldm + col] = val;
        }
        __syncthreads();
    }
    // Convert solved W -> BF16 (zero-pad tail rows if len < kWyBT).
    for (int idx = tid; idx < kWyL * kWyK; idx += 256) {
        const int s = idx >> 7;
        wbb[idx] = __float2bfloat16_rn((s < L) ? wb[idx] : 0.0f);
    }
    // Mask & decay QK: [32, 96]. Keep only r <= t*H + (H-1) and scale by exp(G_t - G_r).
    const float* qkb = qk_f32 + (size_t) b * (kWyBT * kWyL);
    __nv_bfloat16* qkbb = qk_bf16 + (size_t) b * (kWyBT * kWyL);
    for (int idx = tid; idx < kWyBT * kWyL; idx += 256) {
        const int t = idx / kWyL;
        const int r = idx - t * kWyL;
        const int s_end = t * kWyH + (kWyH - 1);
        float v = 0.0f;
        if (t < len && r <= s_end) {
            v = __ldg(qkb + idx) * expf(s_gc[t] - s_gc[r / kWyH]);
        }
        qkbb[idx] = __float2bfloat16_rn(v);
    }
}

__global__ void __launch_bounds__(256)
k_gdp_wy_prep_s_and_u(int heads, int c, const float* __restrict__ state,
                      const float* __restrict__ u_f32,
                      __nv_bfloat16* __restrict__ s_bf16, float* __restrict__ d_f32) {
    const int h = (int) blockIdx.x;
    const int b = c * heads + h;
    const int tid = (int) threadIdx.x;
    const float* sh = state + (size_t) h * (kWyV * kWyK);
    __nv_bfloat16* sb = s_bf16 + (size_t) h * (kWyV * kWyK);
    for (int idx = tid; idx < kWyV * kWyK; idx += 256) {
        sb[idx] = __float2bfloat16_rn(sh[idx]);
    }
    const float* ub = u_f32 + (size_t) b * (kWyL * kWyV);
    float* db = d_f32 + (size_t) h * (kWyL * kWyV);
    for (int idx = tid; idx < kWyL * kWyV; idx += 256) {
        db[idx] = ub[idx];
    }
}

__global__ void __launch_bounds__(256)
k_gdp_wy_prep_d_and_scale_so(int heads, int c, int m,
                             const float* __restrict__ g_cum,
                             const float* __restrict__ d_f32,
                             __nv_bfloat16* __restrict__ d_bf16,
                             __nv_bfloat16* __restrict__ ds_bf16,
                             float* __restrict__ state,
                             float* __restrict__ o_tmp) {
    const int h = (int) blockIdx.x;
    const int b = c * heads + h;
    const int t0 = c * kWyBT;
    const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
    const int L = len * kWyH;
    const int tid = (int) threadIdx.x;

    __shared__ float s_gc[kWyBT];
    __shared__ float s_gend;
    if (tid < kWyBT) s_gc[tid] = g_cum[(size_t) b * kWyBT + tid];
    __syncthreads();
    if (tid == 0) s_gend = (len > 0) ? s_gc[len - 1] : 0.0f;
    __syncthreads();
    const float g_end = s_gend;
    const float dec_end = expf(g_end);

    // Scale state[h] by exp(G_end) for the upcoming S += ds^T @ K GEMM.
    float* sh = state + (size_t) h * (kWyV * kWyK);
    for (int idx = tid; idx < kWyV * kWyK; idx += 256) {
        sh[idx] *= dec_end;
    }
    // Scale o_tmp[h, t, :] (currently Q @ S^T) by exp(G_t) before adding QK @ Delta.
    float* ob = o_tmp + (size_t) h * (kWyBT * kWyV);
    for (int idx = tid; idx < kWyBT * kWyV; idx += 256) {
        const int t = idx >> 6;
        ob[idx] *= (t < len) ? expf(s_gc[t]) : 0.0f;
    }
    // Convert Delta -> d_bf16 and Delta * exp(G_end - G_s) -> ds_bf16.
    const float* db = d_f32 + (size_t) h * (kWyL * kWyV);
    __nv_bfloat16* dbb = d_bf16 + (size_t) h * (kWyL * kWyV);
    __nv_bfloat16* dsb = ds_bf16 + (size_t) h * (kWyL * kWyV);
    for (int idx = tid; idx < kWyL * kWyV; idx += 256) {
        const int s = idx >> 6;
        if (s < L) {
            const float v = db[idx];
            dbb[idx] = __float2bfloat16_rn(v);
            dsb[idx] = __float2bfloat16_rn(v * expf(g_end - s_gc[s / kWyH]));
        } else {
            dbb[idx] = __float2bfloat16_rn(0.0f);
            dsb[idx] = __float2bfloat16_rn(0.0f);
        }
    }
}

__global__ void __launch_bounds__(256)
k_gdp_wy_store_out(int heads, int c, int m, const float* __restrict__ o_tmp, float* __restrict__ out) {
    const int h = (int) blockIdx.x;
    const int t0 = c * kWyBT;
    const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
    const float* ob = o_tmp + (size_t) h * (kWyBT * kWyV);
    for (int idx = (int) threadIdx.x; idx < len * kWyV; idx += 256) {
        const int t = idx >> 6;
        const int d = idx & 63;
        out[(int64_t) (t0 + t) * (heads * kWyV) + h * kWyV + d] = ob[idx];
    }
}

bool nc_gdp_recurrence_wy_bt32(const float* qn, const float* kn, const float* v_base, int ld_v,
                               const float* g, const float* beta,
                               float* state, int heads, int m, float* out,
                               std::string& err, void* stream) {
    const int n_chunks = (m + kWyBT - 1) / kWyBT;
    const int B = n_chunks * heads;
    GdpWyScratch& ws = gdp_wy_scratch();
    std::lock_guard<std::mutex> wlock(ws.mu);
    if (!ws.ensure(B, heads)) return false;
    NcCublasState& st = nc_cublas_state();
    std::lock_guard<std::mutex> clock(st.mu);
    if (!st.init(stream)) return false;

    cudaStream_t s = to_stream(stream);
    dim3 g_hc((unsigned) heads, (unsigned) n_chunks);
    k_gdp_wy_pack<<<g_hc, 256, 0, s>>>(
        qn, kn, v_base, ld_v, g, beta, heads, m, n_chunks,
        ws.k_bf16, ws.q_bf16, ws.u_f32, ws.w_f32, ws.g_cum, ws.beta_s);
    if (!check_cuda("gdp_wy_pack", err)) return false;

    const float alpha = 1.0f, neg_alpha = -1.0f, beta0 = 0.0f, beta1 = 1.0f;
    // KK[B, 96, 96] = K[B, 96, 128] @ K[B, 96, 128]^T
    cublasStatus_t cs = cublasGemmStridedBatchedEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        kWyL, kWyL, kWyK, &alpha,
        ws.k_bf16, CUDA_R_16BF, kWyK, (long long) kWyL * kWyK,
        ws.k_bf16, CUDA_R_16BF, kWyK, (long long) kWyL * kWyK,
        &beta0,
        ws.kk_f32, CUDA_R_32F, kWyL, (long long) kWyL * kWyL,
        B, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) return false;
    // QK[B, 32, 96] = Q[B, 32, 128] @ K[B, 96, 128]^T
    cs = cublasGemmStridedBatchedEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        kWyL, kWyBT, kWyK, &alpha,
        ws.k_bf16, CUDA_R_16BF, kWyK, (long long) kWyL * kWyK,
        ws.q_bf16, CUDA_R_16BF, kWyK, (long long) kWyBT * kWyK,
        &beta0,
        ws.qk_f32, CUDA_R_32F, kWyL, (long long) kWyBT * kWyL,
        B, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) return false;

    // Solve (I + A) W = W_raw, (I + A) U = U_raw; decay/mask QK.
    k_gdp_wy_solve<<<g_hc, 256, 0, s>>>(
        n_chunks, heads, m, ws.kk_f32, ws.g_cum, ws.beta_s,
        ws.w_f32, ws.w_bf16, ws.u_f32, ws.qk_f32, ws.qk_bf16);
    if (!check_cuda("gdp_wy_solve", err)) return false;

    // Sequential loop over ONLY n_chunks <= 16 chunks (24 heads in parallel!).
    for (int c = 0; c < n_chunks; ++c) {
        const size_t b0 = (size_t) c * (size_t) heads;
        const __nv_bfloat16* wc = ws.w_bf16 + b0 * (kWyL * kWyK);
        const __nv_bfloat16* qc = ws.q_bf16 + b0 * (kWyBT * kWyK);
        const __nv_bfloat16* kc = ws.k_bf16 + b0 * (kWyL * kWyK);
        const __nv_bfloat16* qkc = ws.qk_bf16 + b0 * (kWyBT * kWyL);

        k_gdp_wy_prep_s_and_u<<<(unsigned) heads, 256, 0, s>>>(heads, c, state, ws.u_f32, ws.s_bf16, ws.d_f32);
        // Delta = U_c - W_c @ S^T
        cs = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            kWyV, kWyL, kWyK, &neg_alpha,
            ws.s_bf16, CUDA_R_16BF, kWyK, (long long) kWyV * kWyK,
            wc, CUDA_R_16BF, kWyK, (long long) kWyL * kWyK,
            &beta1,
            ws.d_f32, CUDA_R_32F, kWyV, (long long) kWyL * kWyV,
            heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cs != CUBLAS_STATUS_SUCCESS) return false;
        // O_tmp = Q_c @ S^T
        cs = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
            kWyV, kWyBT, kWyK, &alpha,
            ws.s_bf16, CUDA_R_16BF, kWyK, (long long) kWyV * kWyK,
            qc, CUDA_R_16BF, kWyK, (long long) kWyBT * kWyK,
            &beta0,
            ws.o_tmp, CUDA_R_32F, kWyV, (long long) kWyBT * kWyV,
            heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cs != CUBLAS_STATUS_SUCCESS) return false;

        k_gdp_wy_prep_d_and_scale_so<<<(unsigned) heads, 256, 0, s>>>(
            heads, c, m, ws.g_cum, ws.d_f32, ws.d_bf16, ws.ds_bf16, state, ws.o_tmp);
        // O_tmp = exp(G) * (Q_c @ S^T) + QK_c @ Delta
        cs = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_N, CUBLAS_OP_N,
            kWyV, kWyBT, kWyL, &alpha,
            ws.d_bf16, CUDA_R_16BF, kWyV, (long long) kWyL * kWyV,
            qkc, CUDA_R_16BF, kWyL, (long long) kWyBT * kWyL,
            &beta1,
            ws.o_tmp, CUDA_R_32F, kWyV, (long long) kWyBT * kWyV,
            heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cs != CUBLAS_STATUS_SUCCESS) return false;
        k_gdp_wy_store_out<<<(unsigned) heads, 256, 0, s>>>(heads, c, m, ws.o_tmp, out);
        // S = exp(G_end) * S + Delta_scaled^T @ K_c
        cs = cublasGemmStridedBatchedEx(
            st.handle, CUBLAS_OP_N, CUBLAS_OP_T,
            kWyK, kWyV, kWyL, &alpha,
            kc, CUDA_R_16BF, kWyK, (long long) kWyL * kWyK,
            ws.ds_bf16, CUDA_R_16BF, kWyV, (long long) kWyL * kWyV,
            &beta1,
            state, CUDA_R_32F, kWyK, (long long) kWyV * kWyK,
            heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cs != CUBLAS_STATUS_SUCCESS) return false;
    }
    return check_cuda("gdp_wy_bt32", err);
}
}  // namespace

// Phase 1c+: 4-token pipelined 8-warp shared-head float4 GDP recurrence (qk=128).
// Cuts __syncthreads() by 4x and hides global K/Q/g/beta loads across 4 tokens per barrier pair.
__global__ void __launch_bounds__(256)
k_gdp_recurrence_batched_sh128_p4(const float* __restrict__ qn,
                                  const float* __restrict__ kn,
                                  const float* __restrict__ v_base, int ld_v,
                                  const float* __restrict__ g,
                                  const float* __restrict__ beta,
                                  float* __restrict__ state,
                                  int heads, int H, int qk, int vdim, int m,
                                  float* __restrict__ out) {
    constexpr int kWarps = 8;
    constexpr int kPipe = 4;
    const int h = (int) blockIdx.x;
    const int vd_base = (int) blockIdx.y * kWarps;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int vd = vd_base + warp;
    const bool valid_vd = (h < heads && vd < vdim);
    const int q_stride = heads * 128;
    const int k_stride = heads * H * 128;
    const int b_stride = heads * H;

    // 4 tokens cached in smem: (4 * (1+3) * 32 * 16B) = 8 KiB.
    __shared__ float4 s_k[kPipe][4][32];
    __shared__ float4 s_q[kPipe][32];
    __shared__ float s_beta[kPipe][4];
    __shared__ float s_decay[kPipe];

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* srow4 = nullptr;
    if (valid_vd) {
        srow4 = reinterpret_cast<float4*>(state + ((size_t) h * vdim + vd) * 128);
        r = srow4[lane];
    }

    for (int t0 = 0; t0 < m; t0 += kPipe) {
        const int take = (t0 + kPipe <= m) ? kPipe : (m - t0);
        // Cooperatively prefetch up to 4 tokens in ONE barrier pair!
        if (threadIdx.x < (unsigned) take) {
            s_decay[threadIdx.x] = expf(__ldg(g + (int64_t) (t0 + threadIdx.x) * heads + h));
        }
        if (threadIdx.x < (unsigned) (take * H)) {
            const int pt = (int) threadIdx.x / H;
            const int pj = (int) threadIdx.x - pt * H;
            s_beta[pt][pj] = __ldg(beta + (int64_t) (t0 + pt) * b_stride + h * H + pj);
        }
        #pragma unroll
        for (int pt = 0; pt < kPipe; ++pt) {
            if (pt < take) {
                const int t = t0 + pt;
                if (warp == 0) {
                    s_q[pt][lane] = __ldg(reinterpret_cast<const float4*>(
                        qn + (int64_t) t * q_stride + (size_t) h * 128) + lane);
                } else if (warp <= H) {
                    const int j = warp - 1;
                    s_k[pt][j][lane] = __ldg(reinterpret_cast<const float4*>(
                        kn + (int64_t) t * k_stride + ((size_t) h * H + j) * 128) + lane);
                }
            }
        }
        __syncthreads();

        if (valid_vd) {
            for (int pt = 0; pt < take; ++pt) {
                const int t = t0 + pt;
                const float dec = s_decay[pt];
                r.x *= dec; r.y *= dec; r.z *= dec; r.w *= dec;
                for (int j = 0; j < H; ++j) {
                    const float4 kv = s_k[pt][j][lane];
                    float dot = r.x * kv.x + r.y * kv.y + r.z * kv.z + r.w * kv.w;
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                    const float v_val = __ldg(v_base + (int64_t) t * ld_v + ((size_t) h * H + j) * vdim + vd);
                    const float bv = (v_val - dot) * s_beta[pt][j];
                    r.x = fmaf(bv, kv.x, r.x);
                    r.y = fmaf(bv, kv.y, r.y);
                    r.z = fmaf(bv, kv.z, r.z);
                    r.w = fmaf(bv, kv.w, r.w);
                }
                const float4 qv = s_q[pt][lane];
                float o = r.x * qv.x + r.y * qv.y + r.z * qv.z + r.w * qv.w;
                o += __shfl_down_sync(0xFFFFFFFFu, o, 16);
                o += __shfl_down_sync(0xFFFFFFFFu, o, 8);
                o += __shfl_down_sync(0xFFFFFFFFu, o, 4);
                o += __shfl_down_sync(0xFFFFFFFFu, o, 2);
                o += __shfl_down_sync(0xFFFFFFFFu, o, 1);
                if (lane == 0) out[(int64_t) t * (heads * vdim) + h * vdim + vd] = o;
            }
        }
        __syncthreads();
    }

    if (valid_vd) {
        srow4[lane] = r;
    }
}

// Wave 1d-2: Single-kernel fused chunkwise WY Gated DeltaProduct recurrence (BT=16, H=3, qk=128, V_TILE=16).
// Keeps S[v_tile=16][k=128] 100% in registers across all chunks of the tile; zero host-launch storm!
namespace {

constexpr int kFwBT = 16;
constexpr int kFwH = 3;
constexpr int kFwL = kFwBT * kFwH;  // 48
constexpr int kFwK = 128;
constexpr int kFwVt = 16;

struct FusedWySmem {
    __nv_bfloat16 s_k[kFwL][kFwK];   // 12,288 B
    __nv_bfloat16 s_q[kFwBT][kFwK];  //  4,096 B
    float s_w[kFwL][kFwK];           // 24,576 B
    float s_kk[kFwL][kFwL];          //  9,216 B
    float s_u[kFwL][kFwVt];          //  3,072 B
    float s_qk[kFwBT][kFwL];         //  3,072 B
    float s_gc[kFwBT];               //     64 B
    float s_bt[kFwL];                //    192 B
    float s_a[kFwL];                 //    192 B
    float s_red[4][kFwVt];           //    256 B
    float s_gend;                    //      4 B
};

__device__ __forceinline__ void mma_bf16_m16n8k16_f32(float& d0, float& d1, float& d2, float& d3,
                                                       uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                       uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3));
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_from_smem(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__global__ void __launch_bounds__(128)
k_gdp_wy_fused_bt16_h3(const float* __restrict__ qn,
                       const float* __restrict__ kn,
                       const float* __restrict__ v_base, int ld_v,
                       const float* __restrict__ g,
                       const float* __restrict__ beta,
                       float* __restrict__ state,
                       int heads, int vdim, int m,
                       float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    extern __shared__ uint8_t smem_raw[];
    FusedWySmem& sm = *reinterpret_cast<FusedWySmem*>(smem_raw);

    const int h = (int) blockIdx.x;
    const int v0 = (int) blockIdx.y * kFwVt;
    const int tid = (int) threadIdx.x;  // 0..127 (also serves as k-index!)
    const int wid = tid >> 5;           // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;          // 0..7
    const int t4 = lane & 3;            // 0..3

    // Load persistent state S[h, v0..v0+15, tid] into 16 registers per thread.
    float s_reg[kFwVt];
    float* s_base = state + (size_t) h * (size_t) vdim * kFwK + (size_t) v0 * kFwK + tid;
#pragma unroll
    for (int v = 0; v < kFwVt; ++v) {
        s_reg[v] = s_base[(size_t) v * kFwK];
    }

    const int q_stride = heads * kFwK;
    const int k_stride = heads * kFwH * kFwK;
    const int b_stride = heads * kFwH;
    const int o_stride = heads * vdim;

    for (int t0 = 0; t0 < m; t0 += kFwBT) {
        const int len = (t0 + kFwBT <= m) ? kFwBT : (m - t0);
        const int L = len * kFwH;

        // 1. Load g_cum & beta.
        if (tid == 0) {
            float acc = 0.0f;
            for (int t = 0; t < kFwBT; ++t) {
                if (t < len) acc += g[(int64_t) (t0 + t) * heads + h];
                sm.s_gc[t] = acc;
            }
            sm.s_gend = (len > 0) ? sm.s_gc[len - 1] : 0.0f;
        }
        if (tid < kFwL) {
            const int tt = tid / kFwH;
            const int jj = tid - tt * kFwH;
            sm.s_bt[tid] = (tt < len) ? beta[(int64_t) (t0 + tt) * b_stride + h * kFwH + jj] : 0.0f;
        }
        __syncthreads();

        // 2. Load K (BF16), Q (BF16), W_raw = beta * exp(G) * K (FP32), U_raw = beta * V (FP32).
        for (int t = 0; t < kFwBT; ++t) {
            const float qv = (t < len) ? qn[(int64_t) (t0 + t) * q_stride + h * kFwK + tid] : 0.0f;
            sm.s_q[t][tid] = __float2bfloat16_rn(qv);
        }
        for (int s = 0; s < kFwL; ++s) {
            const int tt = s / kFwH;
            const int jj = s - tt * kFwH;
            if (tt < len) {
                const float kv = kn[(int64_t) (t0 + tt) * k_stride + (h * kFwH + jj) * kFwK + tid];
                sm.s_k[s][tid] = __float2bfloat16_rn(kv);
                sm.s_w[s][tid] = sm.s_bt[s] * expf(sm.s_gc[tt]) * kv;
            } else {
                sm.s_k[s][tid] = __float2bfloat16_rn(0.0f);
                sm.s_w[s][tid] = 0.0f;
            }
        }
        for (int idx = tid; idx < kFwL * kFwVt; idx += 128) {
            const int s = idx >> 4;
            const int vv = idx & 15;
            const int tt = s / kFwH;
            const int jj = s - tt * kFwH;
            if (tt < len) {
                const float vval = v_base[(int64_t) (t0 + tt) * ld_v + (h * kFwH + jj) * vdim + v0 + vv];
                sm.s_u[s][vv] = sm.s_bt[s] * vval;
            } else {
                sm.s_u[s][vv] = 0.0f;
            }
        }
        __syncthreads();

        // 3. Tensor-Core KK[48, 48] = K @ K^T (3x6 = 18 tiles across 4 warps).
        for (int tile = wid; tile < 18; tile += 4) {
            const int tm = (tile / 6) * 16;
            const int tn = (tile % 6) * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < kFwK; k0 += 16) {
                const uint32_t a0 = pack_bf16x2_from_smem(&sm.s_k[tm + gid][k0 + t4 * 2]);
                const uint32_t a1 = pack_bf16x2_from_smem(&sm.s_k[tm + gid + 8][k0 + t4 * 2]);
                const uint32_t a2 = pack_bf16x2_from_smem(&sm.s_k[tm + gid][k0 + t4 * 2 + 8]);
                const uint32_t a3 = pack_bf16x2_from_smem(&sm.s_k[tm + gid + 8][k0 + t4 * 2 + 8]);
                const uint32_t b0 = pack_bf16x2_from_smem(&sm.s_k[tn + gid][k0 + t4 * 2]);
                const uint32_t b1 = pack_bf16x2_from_smem(&sm.s_k[tn + gid][k0 + t4 * 2 + 8]);
                mma_bf16_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            sm.s_kk[tm + gid][tn + t4 * 2 + 0] = d0;
            sm.s_kk[tm + gid][tn + t4 * 2 + 1] = d1;
            sm.s_kk[tm + gid + 8][tn + t4 * 2 + 0] = d2;
            sm.s_kk[tm + gid + 8][tn + t4 * 2 + 1] = d3;
        }
        // 4. Tensor-Core QK[16, 48] = Q @ K^T (6 tiles across 4 warps).
        for (int tile = wid; tile < 6; tile += 4) {
            const int tn = tile * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int k0 = 0; k0 < kFwK; k0 += 16) {
                const uint32_t a0 = pack_bf16x2_from_smem(&sm.s_q[gid][k0 + t4 * 2]);
                const uint32_t a1 = pack_bf16x2_from_smem(&sm.s_q[gid + 8][k0 + t4 * 2]);
                const uint32_t a2 = pack_bf16x2_from_smem(&sm.s_q[gid][k0 + t4 * 2 + 8]);
                const uint32_t a3 = pack_bf16x2_from_smem(&sm.s_q[gid + 8][k0 + t4 * 2 + 8]);
                const uint32_t b0 = pack_bf16x2_from_smem(&sm.s_k[tn + gid][k0 + t4 * 2]);
                const uint32_t b1 = pack_bf16x2_from_smem(&sm.s_k[tn + gid][k0 + t4 * 2 + 8]);
                mma_bf16_m16n8k16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            sm.s_qk[gid][tn + t4 * 2 + 0] = d0;
            sm.s_qk[gid][tn + t4 * 2 + 1] = d1;
            sm.s_qk[gid + 8][tn + t4 * 2 + 0] = d2;
            sm.s_qk[gid + 8][tn + t4 * 2 + 1] = d3;
        }
        __syncthreads();

        // 5. Exact forward substitution: (I + A) W = W_raw, (I + A) U = U_raw.
        for (int s = 0; s < L; ++s) {
            if (tid < s) {
                const float gs = sm.s_gc[s / kFwH];
                const float gr = sm.s_gc[tid / kFwH];
                sm.s_a[tid] = sm.s_bt[s] * expf(gs - gr) * sm.s_kk[s][tid];
            }
            __syncthreads();
            if (s > 0) {
                float wval = sm.s_w[s][tid];
                for (int r = 0; r < s; ++r) {
                    wval = fmaf(-sm.s_a[r], sm.s_w[r][tid], wval);
                }
                sm.s_w[s][tid] = wval;
                if (tid < kFwVt) {
                    float uval = sm.s_u[s][tid];
                    for (int r = 0; r < s; ++r) {
                        uval = fmaf(-sm.s_a[r], sm.s_u[r][tid], uval);
                    }
                    sm.s_u[s][tid] = uval;
                }
            }
            __syncthreads();
        }

        // 6. Delta[s][v] = U[s][v] - sum_k W[s][k] * s_reg[v] (parallel across 4 warps).
        for (int s = 0; s < L; ++s) {
            const float wk = sm.s_w[s][tid];
#pragma unroll
            for (int v = 0; v < kFwVt; ++v) {
                float dot = wk * s_reg[v];
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (lane == 0) sm.s_red[wid][v] = dot;
            }
            __syncthreads();
            if (tid < kFwVt) {
                const float tot = sm.s_red[0][tid] + sm.s_red[1][tid] + sm.s_red[2][tid] + sm.s_red[3][tid];
                sm.s_u[s][tid] -= tot;  // sm.s_u now holds Delta!
            }
            __syncthreads();
        }

        // 7. Output O[t][v] = exp(G_t) * (Q[t] @ S[v]) + sum_{r<=t*3+2} QK[t][r]*exp(G_t-G_r)*Delta[r][v].
        for (int t = 0; t < len; ++t) {
            const float qt = __bfloat162float(sm.s_q[t][tid]);
#pragma unroll
            for (int v = 0; v < kFwVt; ++v) {
                float dot = qt * s_reg[v];
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 16);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (lane == 0) sm.s_red[wid][v] = dot;
            }
            __syncthreads();
            if (tid < kFwVt) {
                const float gt = sm.s_gc[t];
                float o_val = expf(gt) * (sm.s_red[0][tid] + sm.s_red[1][tid] + sm.s_red[2][tid] + sm.s_red[3][tid]);
                const int s_end = t * kFwH + (kFwH - 1);
                for (int r = 0; r <= s_end; ++r) {
                    o_val = fmaf(sm.s_qk[t][r] * expf(gt - sm.s_gc[r / kFwH]), sm.s_u[r][tid], o_val);
                }
                out[(int64_t) (t0 + t) * o_stride + h * vdim + v0 + tid] = o_val;
            }
            __syncthreads();
        }

        // 8. State update in registers: S = exp(G_end) * S + Delta_scaled^T @ K.
        const float g_end = sm.s_gend;
        const float dec_end = expf(g_end);
#pragma unroll
        for (int v = 0; v < kFwVt; ++v) s_reg[v] *= dec_end;
        for (int s = 0; s < L; ++s) {
            const float kv = __bfloat162float(sm.s_k[s][tid]);
            const float ds_scale = expf(g_end - sm.s_gc[s / kFwH]);
#pragma unroll
            for (int v = 0; v < kFwVt; ++v) {
                s_reg[v] = fmaf(sm.s_u[s][v] * ds_scale, kv, s_reg[v]);
            }
        }
        __syncthreads();
    }

    // Write persistent state back to global memory once per tile.
#pragma unroll
    for (int v = 0; v < kFwVt; ++v) {
        s_base[(size_t) v * kFwK] = s_reg[v];
    }
#endif
}

}  // namespace

// ============================================================================
// Wave 1d-4: True 2-stage parallel-chunk WY GDP recurrence (BT=32, H=3).
//   Stage 1 (parallel across ALL heads * n_chunks): pack + MMA KK/QK + WY solve.
//   Stage 2 (1 persistent launch, grid=(heads, vdim/16), S resident in FP32 regs):
//            MMA Delta = U - W S^T, O = exp(G)*(Q S^T) + QK Delta, S = dec*S + Ds^T K.
//   TOTAL = 2 launches per m=512 tile (down from 100 in wy_bt32), 0 cuBLAS calls!
// ============================================================================
namespace {
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(256)
k_gdp_wy_stage1_bt32_h3(const float* __restrict__ qn, const float* __restrict__ kn,
                        const float* __restrict__ v_base, int ld_v,
                        const float* __restrict__ g, const float* __restrict__ beta,
                        int heads, int m, int n_chunks,
                        __nv_bfloat16* __restrict__ k_bf16, __nv_bfloat16* __restrict__ q_bf16,
                        float* __restrict__ w_f32, __nv_bfloat16* __restrict__ w_bf16,
                        float* __restrict__ u_f32,
                        float* __restrict__ kk_f32,
                        __nv_bfloat16* __restrict__ qk_bf16,
                        float* __restrict__ g_cum) {
    const int h = (int) blockIdx.x;
    const int c = (int) blockIdx.y;
    if (h >= heads || c >= n_chunks) return;
    const int b = c * heads + h;
    const int t0 = c * kWyBT;
    const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
    const int L = len * kWyH;
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tl = lane & 3;

    // Static SMEM = 24576 + 8192 + 128 + 384 + 384 = 33,664 B (< 48 KiB!).
    __shared__ __align__(16) __nv_bfloat16 sK[kWyL][kWyK];
    __shared__ __align__(16) __nv_bfloat16 sQ[kWyBT][kWyK];
    __shared__ float s_gc[kWyBT];
    __shared__ float s_bt[kWyL];
    __shared__ float s_a[kWyL];

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < kWyBT; ++t) {
            if (t < len) acc += __ldg(g + (int64_t) (t0 + t) * heads + h);
            s_gc[t] = acc;
            g_cum[(size_t) b * kWyBT + t] = acc;
        }
    }
    if (tid < kWyL) {
        const int t = tid / kWyH;
        const int j = tid - t * kWyH;
        s_bt[tid] = (t < len) ? __ldg(beta + (int64_t) (t0 + t) * (heads * kWyH) + h * kWyH + j) : 0.0f;
    }
    __syncthreads();

    const int q_stride = heads * kWyK;
    const int k_stride = heads * kWyH * kWyK;
    __nv_bfloat16* qb = q_bf16 + (size_t) b * (kWyBT * kWyK);
    for (int idx = tid; idx < kWyBT * kWyK; idx += 256) {
        const int t = idx >> 7;
        const int d = idx & 127;
        const float qv = (t < len) ? __ldg(qn + (int64_t) (t0 + t) * q_stride + h * kWyK + d) : 0.0f;
        const __nv_bfloat16 qbf = __float2bfloat16_rn(qv);
        sQ[t][d] = qbf;
        qb[idx] = qbf;
    }
    __nv_bfloat16* kb = k_bf16 + (size_t) b * (kWyL * kWyK);
    float* wb = w_f32 + (size_t) b * (kWyL * kWyK);
    for (int idx = tid; idx < kWyL * kWyK; idx += 256) {
        const int s = idx >> 7;
        const int d = idx & 127;
        const int t = s / kWyH;
        const int j = s - t * kWyH;
        const float kv = (t < len) ? __ldg(kn + (int64_t) (t0 + t) * k_stride + (h * kWyH + j) * kWyK + d) : 0.0f;
        const __nv_bfloat16 kbf = __float2bfloat16_rn(kv);
        sK[s][d] = kbf;
        kb[idx] = kbf;
        wb[idx] = (t < len) ? (kv * s_bt[s] * expf(s_gc[t])) : 0.0f;
    }
    float* ub = u_f32 + (size_t) b * (kWyL * kWyV);
    for (int idx = tid; idx < kWyL * kWyV; idx += 256) {
        const int s = idx >> 6;
        const int d = idx & 63;
        const int t = s / kWyH;
        const int j = s - t * kWyH;
        const float vv = (t < len) ? __ldg(v_base + (int64_t) (t0 + t) * ld_v + (h * kWyH + j) * kWyV + d) : 0.0f;
        ub[idx] = (t < len) ? (vv * s_bt[s]) : 0.0f;
    }
    __syncthreads();

    // 1. MMA KK[96, 96] = sK @ sK^T into kk_f32[b] (only strictly lower-triangular tiles mt >= nt_blk).
    float* kkb = kk_f32 + (size_t) b * (kWyL * kWyL);
    // 6 M-tiles of 16 x 12 N-tiles of 8; 8 warps process 6 M-tiles via warp-parallel n-tiles.
    for (int tile_idx = wid; tile_idx < 72; tile_idx += 8) {
        const int mt = tile_idx / 12;   // 0..5 (rows mt*16..+15)
        const int nt = tile_idx % 12;   // 0..11 (cols nt*8..+7)
        if (nt * 8 > mt * 16 + 15) continue;  // strictly upper-triangular skip!
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const int c_row = nt * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < kWyK; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sK[r0][ks + 2 * tl]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sK[r1][ks + 2 * tl]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sK[r0][ks + 2 * tl + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sK[r1][ks + 2 * tl + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[c_row][ks + 2 * tl]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[c_row][ks + 2 * tl + 8]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int cc = nt * 8 + 2 * tl;
        kkb[r0 * kWyL + cc + 0] = d0;
        kkb[r0 * kWyL + cc + 1] = d1;
        kkb[r1 * kWyL + cc + 0] = d2;
        kkb[r1 * kWyL + cc + 1] = d3;
    }

    // 2. MMA QK[32, 96] = sQ @ sK^T directly -> masked & decayed qk_bf16[b].
    __nv_bfloat16* qkbb = qk_bf16 + (size_t) b * (kWyBT * kWyL);
    for (int tile_idx = wid; tile_idx < 24; tile_idx += 8) {
        const int mt = tile_idx / 12;   // 0..1
        const int nt = tile_idx % 12;   // 0..11
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        const int c_row = nt * 8 + gid;
        #pragma unroll
        for (int ks = 0; ks < kWyK; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[r0][ks + 2 * tl]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[r1][ks + 2 * tl]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[r0][ks + 2 * tl + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[r1][ks + 2 * tl + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[c_row][ks + 2 * tl]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[c_row][ks + 2 * tl + 8]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int cc0 = nt * 8 + 2 * tl;
        const int cc1 = cc0 + 1;
        const int end0 = r0 * kWyH + (kWyH - 1);
        const int end1 = r1 * kWyH + (kWyH - 1);
        const float g0 = s_gc[r0];
        const float g1 = s_gc[r1];
        qkbb[r0 * kWyL + cc0] = __float2bfloat16_rn((r0 < len && cc0 <= end0) ? d0 * expf(g0 - s_gc[cc0 / kWyH]) : 0.0f);
        qkbb[r0 * kWyL + cc1] = __float2bfloat16_rn((r0 < len && cc1 <= end0) ? d1 * expf(g0 - s_gc[cc1 / kWyH]) : 0.0f);
        qkbb[r1 * kWyL + cc0] = __float2bfloat16_rn((r1 < len && cc0 <= end1) ? d2 * expf(g1 - s_gc[cc0 / kWyH]) : 0.0f);
        qkbb[r1 * kWyL + cc1] = __float2bfloat16_rn((r1 < len && cc1 <= end1) ? d3 * expf(g1 - s_gc[cc1 / kWyH]) : 0.0f);
    }
    __syncthreads();

    // 3. Forward substitution (I + A) W = W_raw, (I + A) U = U_raw (192 threads own [W(128) | U(64)]).
    const bool is_w = (tid < kWyK);
    const bool is_u = (tid >= kWyK && tid < kWyK + kWyV);
    const int col = is_w ? tid : (tid - kWyK);
    float* mat = is_w ? wb : ub;
    const int ldm = is_w ? kWyK : kWyV;
    for (int s = 0; s < L; ++s) {
        if (tid < s) {
            const float gs = s_gc[s / kWyH];
            const float gr = s_gc[tid / kWyH];
            s_a[tid] = s_bt[s] * expf(gs - gr) * kkb[s * kWyL + tid];
        }
        __syncthreads();
        if (s > 0 && (is_w || is_u)) {
            float val = mat[s * ldm + col];
            for (int r = 0; r < s; ++r) {
                val = fmaf(-s_a[r], mat[r * ldm + col], val);
            }
            mat[s * ldm + col] = val;
        }
        __syncthreads();
    }
    __nv_bfloat16* wbb = w_bf16 + (size_t) b * (kWyL * kWyK);
    for (int idx = tid; idx < kWyL * kWyK; idx += 256) {
        const int s = idx >> 7;
        wbb[idx] = __float2bfloat16_rn((s < L) ? wb[idx] : 0.0f);
    }
}

__global__ void __launch_bounds__(128)
k_gdp_wy_stage2_scan_bt32_h3(int heads, int m, int n_chunks,
                             const __nv_bfloat16* __restrict__ w_bf16,
                             const __nv_bfloat16* __restrict__ k_bf16,
                             const __nv_bfloat16* __restrict__ q_bf16,
                             const __nv_bfloat16* __restrict__ qk_bf16,
                             const float* __restrict__ u_f32,
                             const float* __restrict__ g_cum,
                             float* __restrict__ state,
                             float* __restrict__ out) {
    constexpr int V_TILE = 16;
    const int h = (int) blockIdx.x;
    const int vt = (int) blockIdx.y;
    const int v0 = vt * V_TILE;
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tl = lane & 3;    // 0..3

    // Total static SMEM = 24576 + 6144 + 6144 + 3072 + 3072 + 4096 + 128 = 47,232 B (< 48 KiB!).
    __shared__ __align__(16) __nv_bfloat16 s_wk[kWyL][kWyK];  // reused: W_c -> Q_c -> K_c
    __shared__ __align__(16) __nv_bfloat16 s_qk[kWyBT][kWyL];
    __shared__ float s_u[kWyL][V_TILE];
    __shared__ __align__(16) __nv_bfloat16 s_d_t[V_TILE][kWyL];
    __shared__ __align__(16) __nv_bfloat16 s_ds_t[V_TILE][kWyL];
    __shared__ __align__(16) __nv_bfloat16 s_s[V_TILE][kWyK];
    __shared__ float s_gc[kWyBT];

    // Persistent FP32 state S[16, 128] in registers: warp wid owns K cols [wid*32 .. wid*32+31] (4 N-tiles of 8).
    float s_acc[4][4];
    float* s_base = state + ((size_t) h * kWyV + v0) * kWyK;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int kc = wid * 32 + nt * 8 + 2 * tl;
        s_acc[nt][0] = s_base[gid * kWyK + kc + 0];
        s_acc[nt][1] = s_base[gid * kWyK + kc + 1];
        s_acc[nt][2] = s_base[(gid + 8) * kWyK + kc + 0];
        s_acc[nt][3] = s_base[(gid + 8) * kWyK + kc + 1];
    }

    const int o_stride = heads * kWyV;
    for (int c = 0; c < n_chunks; ++c) {
        const int b = c * heads + h;
        const int t0 = c * kWyBT;
        const int len = (t0 + kWyBT <= m) ? kWyBT : (m - t0);
        const int L = len * kWyH;

        // Publish current register state S -> s_s[16, 128] (BF16).
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc = wid * 32 + nt * 8 + 2 * tl;
            *reinterpret_cast<__nv_bfloat162*>(&s_s[gid][kc]) = __floats2bfloat162_rn(s_acc[nt][0], s_acc[nt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_s[gid + 8][kc]) = __floats2bfloat162_rn(s_acc[nt][2], s_acc[nt][3]);
        }
        // Load W_c, QK_c, U_c, g_cum.
        const uint4* wsrc = reinterpret_cast<const uint4*>(w_bf16 + (size_t) b * (kWyL * kWyK));
        uint4* wdst = reinterpret_cast<uint4*>(&s_wk[0][0]);
        for (int i = tid; i < (kWyL * kWyK) / 8; i += 128) wdst[i] = __ldg(wsrc + i);

        const uint4* qksrc = reinterpret_cast<const uint4*>(qk_bf16 + (size_t) b * (kWyBT * kWyL));
        uint4* qkdst = reinterpret_cast<uint4*>(&s_qk[0][0]);
        for (int i = tid; i < (kWyBT * kWyL) / 8; i += 128) qkdst[i] = __ldg(qksrc + i);

        const float* usrc = u_f32 + (size_t) b * (kWyL * kWyV);
        for (int i = tid; i < kWyL * V_TILE; i += 128) {
            const int s = i >> 4;
            const int v = i & 15;
            s_u[s][v] = (s < L) ? __ldg(usrc + s * kWyV + v0 + v) : 0.0f;
        }
        if (tid < kWyBT) s_gc[tid] = __ldg(g_cum + (size_t) b * kWyBT + tid);
        __syncthreads();

        // 1. Delta[96, 16] = U_c - W_c @ S^T (6 M-tiles x 2 N-tiles across 4 warps).
        for (int mt = wid; mt < 6; mt += 4) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const int r0 = mt * 16 + gid;
                const int r1 = r0 + 8;
                const int v_row = nt * 8 + gid;
                #pragma unroll
                for (int ks = 0; ks < kWyK; ks += 16) {
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_wk[r0][ks + 2 * tl]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_wk[r1][ks + 2 * tl]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_wk[r0][ks + 2 * tl + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_wk[r1][ks + 2 * tl + 8]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_s[v_row][ks + 2 * tl]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_s[v_row][ks + 2 * tl + 8]);
                    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const int vc = nt * 8 + 2 * tl;
                s_u[r0][vc + 0] -= d0;
                s_u[r0][vc + 1] -= d1;
                s_u[r1][vc + 0] -= d2;
                s_u[r1][vc + 1] -= d3;
            }
        }
        __syncthreads();

        // Build transposed Delta & Delta_scaled BF16 buffers in parallel, and load Q_c into s_wk[0..31].
        const float g_end = (len > 0) ? s_gc[len - 1] : 0.0f;
        const float dec_end = expf(g_end);
        for (int i = tid; i < kWyL * V_TILE; i += 128) {
            const int s = i >> 4;
            const int v = i & 15;
            const float dv = (s < L) ? s_u[s][v] : 0.0f;
            s_d_t[v][s] = __float2bfloat16_rn(dv);
            s_ds_t[v][s] = __float2bfloat16_rn((s < L) ? (dv * expf(g_end - s_gc[s / kWyH])) : 0.0f);
        }
        const uint4* qsrc = reinterpret_cast<const uint4*>(q_bf16 + (size_t) b * (kWyBT * kWyK));
        for (int i = tid; i < (kWyBT * kWyK) / 8; i += 128) wdst[i] = __ldg(qsrc + i);
        __syncthreads();

        // 2. O[32, 16] = exp(G) * (Q_c @ S^T) + QK_c @ Delta (4 warps map 1-to-1 to (mt=0..1, nt=0..1)).
        {
            const int mt = wid >> 1;
            const int nt = wid & 1;
            const int r0 = mt * 16 + gid;
            const int r1 = r0 + 8;
            const int v_row = nt * 8 + gid;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < kWyK; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_wk[r0][ks + 2 * tl]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_wk[r1][ks + 2 * tl]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_wk[r0][ks + 2 * tl + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_wk[r1][ks + 2 * tl + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_s[v_row][ks + 2 * tl]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_s[v_row][ks + 2 * tl + 8]);
                mma_m16n8k16_bf16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const float e0 = (r0 < len) ? expf(s_gc[r0]) : 0.0f;
            const float e1 = (r1 < len) ? expf(s_gc[r1]) : 0.0f;
            o0 *= e0; o1 *= e0; o2 *= e1; o3 *= e1;
            #pragma unroll
            for (int ks = 0; ks < kWyL; ks += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_qk[r0][ks + 2 * tl]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_qk[r1][ks + 2 * tl]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_qk[r0][ks + 2 * tl + 8]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_qk[r1][ks + 2 * tl + 8]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_d_t[v_row][ks + 2 * tl]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_d_t[v_row][ks + 2 * tl + 8]);
                mma_m16n8k16_bf16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            const int vc = v0 + nt * 8 + 2 * tl;
            if (r0 < len) {
                out[(int64_t) (t0 + r0) * o_stride + h * kWyV + vc + 0] = o0;
                out[(int64_t) (t0 + r0) * o_stride + h * kWyV + vc + 1] = o1;
            }
            if (r1 < len) {
                out[(int64_t) (t0 + r1) * o_stride + h * kWyV + vc + 0] = o2;
                out[(int64_t) (t0 + r1) * o_stride + h * kWyV + vc + 1] = o3;
            }
        }
        __syncthreads();

        // Load K_c into s_wk[96, 128].
        const uint4* ksrc = reinterpret_cast<const uint4*>(k_bf16 + (size_t) b * (kWyL * kWyK));
        for (int i = tid; i < (kWyL * kWyK) / 8; i += 128) wdst[i] = __ldg(ksrc + i);
        __syncthreads();

        // 3. State update in FP32 registers: S = exp(G_end) * S + Delta_s^T @ K_c.
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_acc[nt][0] *= dec_end; s_acc[nt][1] *= dec_end;
            s_acc[nt][2] *= dec_end; s_acc[nt][3] *= dec_end;
        }
        #pragma unroll
        for (int ks = 0; ks < kWyL; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_ds_t[gid][ks + 2 * tl]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_ds_t[gid + 8][ks + 2 * tl]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_ds_t[gid][ks + 2 * tl + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_ds_t[gid + 8][ks + 2 * tl + 8]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kc = wid * 32 + nt * 8 + gid;
                const __nv_bfloat162 kb0 = __halves2bfloat162(s_wk[ks + 2 * tl][kc], s_wk[ks + 2 * tl + 1][kc]);
                const __nv_bfloat162 kb1 = __halves2bfloat162(s_wk[ks + 2 * tl + 8][kc], s_wk[ks + 2 * tl + 9][kc]);
                mma_m16n8k16_bf16_f32(s_acc[nt][0], s_acc[nt][1], s_acc[nt][2], s_acc[nt][3],
                                      a0, a1, a2, a3,
                                      *reinterpret_cast<const uint32_t*>(&kb0),
                                      *reinterpret_cast<const uint32_t*>(&kb1));
            }
        }
        __syncthreads();
    }

    // Write final register state S back to global memory once per tile.
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int kc = wid * 32 + nt * 8 + 2 * tl;
        s_base[gid * kWyK + kc + 0] = s_acc[nt][0];
        s_base[gid * kWyK + kc + 1] = s_acc[nt][1];
        s_base[(gid + 8) * kWyK + kc + 0] = s_acc[nt][2];
        s_base[(gid + 8) * kWyK + kc + 1] = s_acc[nt][3];
    }
}

bool nc_gdp_recurrence_wy_2stage_bt32(const float* qn, const float* kn, const float* v_base, int ld_v,
                                      const float* g, const float* beta,
                                      float* state, int heads, int m, float* out,
                                      std::string& err, void* stream) {
    const int n_chunks = (m + kWyBT - 1) / kWyBT;
    const int B = n_chunks * heads;
    GdpWyScratch& ws = gdp_wy_scratch();
    std::lock_guard<std::mutex> wlock(ws.mu);
    if (!ws.ensure(B, heads)) return false;
    cudaStream_t s = to_stream(stream);
    dim3 g1((unsigned) heads, (unsigned) n_chunks);
    k_gdp_wy_stage1_bt32_h3<<<g1, 256, 0, s>>>(
        qn, kn, v_base, ld_v, g, beta, heads, m, n_chunks,
        ws.k_bf16, ws.q_bf16, ws.w_f32, ws.w_bf16, ws.u_f32,
        ws.kk_f32, ws.qk_bf16, ws.g_cum);
    if (!check_cuda("gdp_wy_stage1_bt32", err)) return false;
    dim3 g2((unsigned) heads, (unsigned) (kWyV / 16));
    k_gdp_wy_stage2_scan_bt32_h3<<<g2, 128, 0, s>>>(
        heads, m, n_chunks, ws.w_bf16, ws.k_bf16, ws.q_bf16, ws.qk_bf16,
        ws.u_f32, ws.g_cum, state, out);
    return check_cuda("gdp_wy_stage2_scan_bt32", err);
}
}  // namespace

bool nc_gdp_recurrence_batched(const float* qn, const float* kn, const float* v_base, int ld_v,
                               const float* g, const float* beta,
                               float* state, int heads, int H, int qk, int vdim, int m,
                               float* out, std::string& err, void* stream) {
    if (m <= 0 || heads <= 0 || vdim <= 0) return true;
    if (qk > 256) {
        err = "NEMOCHONK gdp_recurrence_batched: qk > 256 unsupported";
        return false;
    }
    const char* wy_env = std::getenv("SLENDER_NC_GDP_WY_FUSED");
    const bool use_wy_fused = (wy_env != nullptr && wy_env[0] == '1' && wy_env[1] == '\0');
    if (use_wy_fused && qk == 128 && H == 3 && (vdim % 16) == 0 && m >= 16) {
        static bool smem_attr_set = false;
        if (!smem_attr_set) {
            cudaFuncSetAttribute(k_gdp_wy_fused_bt16_h3, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(FusedWySmem));
            smem_attr_set = true;
        }
        dim3 grid((unsigned) heads, (unsigned) (vdim / 16));
        k_gdp_wy_fused_bt16_h3<<<grid, 128, sizeof(FusedWySmem), to_stream(stream)>>>(
            qn, kn, v_base, ld_v, g, beta, state, heads, vdim, m, out);
        return check_cuda("gdp_wy_fused_bt16_h3", err);
    }
    const char* wy32_env = std::getenv("SLENDER_NC_GDP_WY_BT32");
    if (wy32_env != nullptr && wy32_env[0] == '1' && wy32_env[1] == '\0' &&
        qk == 128 && H == 3 && vdim == 64 && m >= 32) {
        return nc_gdp_recurrence_wy_bt32(qn, kn, v_base, ld_v, g, beta, state, heads, m, out, err, stream);
    }
    const char* wy2_env = std::getenv("SLENDER_NC_GDP_WY_2STAGE");
    const bool use_wy2 = (wy2_env != nullptr && wy2_env[0] == '1' && wy2_env[1] == '\0');
    if (use_wy2 && qk == 128 && H == 3 && vdim == 64 && m >= 32) {
        return nc_gdp_recurrence_wy_2stage_bt32(qn, kn, v_base, ld_v, g, beta, state, heads, m, out, err, stream);
    }
    if (qk == 128 && H >= 1 && H <= 4 && (vdim % 8) == 0) {
        dim3 grid((unsigned) heads, (unsigned) (vdim / 8));
        k_gdp_recurrence_batched_sh128_p4<<<grid, 256, 0, to_stream(stream)>>>(
            qn, kn, v_base, ld_v, g, beta, state, heads, H, qk, vdim, m, out);
        return check_cuda("gdp_recurrence_batched_sh128_p4", err);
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

// Phase 1c: Multi-CTA parallel deterministic radix top-k (saturates all 60 SMs even at tq=2..16).
namespace {
struct TopkMctaScratch {
    std::mutex mu;
    int cap_tq = 0;
    int cap_s = 0;
    uint32_t* hist = nullptr;      // [cap_tq, 256]
    uint32_t* prefix = nullptr;    // [cap_tq]
    int32_t* rem = nullptr;        // [cap_tq]
    uint32_t* cta_gt = nullptr;    // [cap_tq, cap_s]
    uint32_t* cta_eq = nullptr;    // [cap_tq, cap_s]
    uint32_t* off_gt = nullptr;    // [cap_tq, cap_s]
    uint32_t* off_eq = nullptr;    // [cap_tq, cap_s]
    int32_t* gt_total = nullptr;   // [cap_tq]

    ~TopkMctaScratch() { release(); }
    void release() {
        auto freep = [](auto*& p) {
            if (p != nullptr) { cudaFree(p); p = nullptr; }
        };
        freep(hist); freep(prefix); freep(rem);
        freep(cta_gt); freep(cta_eq); freep(off_gt); freep(off_eq); freep(gt_total);
        cap_tq = 0; cap_s = 0;
    }
    bool ensure(int tq, int s) {
        if (tq <= cap_tq && s <= cap_s && hist != nullptr) return true;
        release();
        const int ntq = (tq > 16) ? tq : 16;
        const int ns = (s > 32) ? s : 32;
        if (cudaMalloc(&hist, (size_t) ntq * 256u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&prefix, (size_t) ntq * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&rem, (size_t) ntq * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&cta_gt, (size_t) ntq * (size_t) ns * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&cta_eq, (size_t) ntq * (size_t) ns * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&off_gt, (size_t) ntq * (size_t) ns * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&off_eq, (size_t) ntq * (size_t) ns * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&gt_total, (size_t) ntq * sizeof(int32_t)) != cudaSuccess) {
            release();
            return false;
        }
        cap_tq = ntq; cap_s = ns;
        return true;
    }
};

TopkMctaScratch& topk_mcta_scratch() {
    static TopkMctaScratch sc;
    return sc;
}

__global__ void __launch_bounds__(256)
k_topk_init_mcta(int k, int base_pos, uint32_t* __restrict__ hist, uint32_t* __restrict__ prefix,
                 int32_t* __restrict__ rem) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    hist[(size_t) t * 256u + tid] = 0u;
    if (tid == 0) {
        const int n = base_pos + t + 1;
        prefix[t] = 0u;
        rem[t] = (k < n) ? k : n;
    }
}

__global__ void __launch_bounds__(256)
k_topk_hist_mcta(const float* __restrict__ scores_tile, int ld_scores, int base_pos, int n_splits,
                 int shift, const uint32_t* __restrict__ prefix_arr, uint32_t* __restrict__ hist) {
    __shared__ uint32_t s_hist[256];
    const int tid = threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();

    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int n = base_pos + t + 1;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const float* scores = scores_tile + (int64_t) t * ld_scores;
    const uint32_t prefix = prefix_arr[t];
    const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));

    // Align loop to float4 for coalesced 128-bit reads.
    const int vec_lo = (lo + 3) & ~3;
    const int vec_hi = hi & ~3;
    if (shift == 24) {
        for (int i = lo + tid; i < ((vec_lo < hi) ? vec_lo : hi); i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            atomicAdd(&s_hist[key >> 24], 1u);
        }
        const int nvec = (vec_hi > vec_lo) ? ((vec_hi - vec_lo) >> 2) : 0;
        const float4* s4 = reinterpret_cast<const float4*>(scores + vec_lo);
        for (int vi = tid; vi < nvec; vi += 256) {
            const float4 v = __ldg(s4 + vi);
            atomicAdd(&s_hist[f32_to_desc_key(v.x) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.y) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.z) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.w) >> 24], 1u);
        }
        if (vec_hi > lo) {
            for (int i = ((vec_hi > lo) ? vec_hi : lo) + tid; i < hi; i += 256) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                atomicAdd(&s_hist[key >> 24], 1u);
            }
        }
    } else {
        for (int i = lo + tid; i < ((vec_lo < hi) ? vec_lo : hi); i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
        const int nvec = (vec_hi > vec_lo) ? ((vec_hi - vec_lo) >> 2) : 0;
        const float4* s4 = reinterpret_cast<const float4*>(scores + vec_lo);
        for (int vi = tid; vi < nvec; vi += 256) {
            const float4 v = __ldg(s4 + vi);
            const uint32_t k0 = f32_to_desc_key(v.x);
            const uint32_t k1 = f32_to_desc_key(v.y);
            const uint32_t k2 = f32_to_desc_key(v.z);
            const uint32_t k3 = f32_to_desc_key(v.w);
            if ((k0 & pmask) == prefix) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
            if ((k1 & pmask) == prefix) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
            if ((k2 & pmask) == prefix) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
            if ((k3 & pmask) == prefix) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
        }
        if (vec_hi > lo) {
            for (int i = ((vec_hi > lo) ? vec_hi : lo) + tid; i < hi; i += 256) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();
    const uint32_t c = s_hist[tid];
    if (c > 0u) atomicAdd(&hist[(size_t) t * 256u + tid], c);
}

__global__ void __launch_bounds__(256)
k_topk_pick_mcta(int shift, uint32_t* __restrict__ hist, uint32_t* __restrict__ prefix_arr,
                 int32_t* __restrict__ rem_arr) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_h[256];
    s_h[tid] = hist[(size_t) t * 256u + tid];
    hist[(size_t) t * 256u + tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        int rem = rem_arr[t];
        uint32_t chosen = 0u;
        for (int b = 255; b >= 0; --b) {
            const int cnt = (int) s_h[b];
            if (rem <= cnt) {
                chosen = (uint32_t) b;
                break;
            }
            rem -= cnt;
        }
        rem_arr[t] = rem;
        prefix_arr[t] |= (chosen << shift);
    }
}

__global__ void __launch_bounds__(256)
k_topk_count_mcta(const float* __restrict__ scores_tile, int ld_scores, int base_pos, int n_splits,
                  const uint32_t* __restrict__ prefix_arr,
                  uint32_t* __restrict__ cta_gt, uint32_t* __restrict__ cta_eq) {
    __shared__ uint32_t s_gt[256];
    __shared__ uint32_t s_eq[256];
    const int tid = threadIdx.x;
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int n = base_pos + t + 1;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const float* scores = scores_tile + (int64_t) t * ld_scores;
    const uint32_t thresh = prefix_arr[t];

    uint32_t lgt = 0u, leq = 0u;
    for (int i = lo + tid; i < hi; i += 256) {
        const uint32_t k = f32_to_desc_key(__ldg(scores + i));
        if (k > thresh) ++lgt;
        else if (k == thresh) ++leq;
    }
    s_gt[tid] = lgt;
    s_eq[tid] = leq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_gt[tid] += s_gt[tid + off];
            s_eq[tid] += s_eq[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        cta_gt[(size_t) t * (size_t) n_splits + s] = s_gt[0];
        cta_eq[(size_t) t * (size_t) n_splits + s] = s_eq[0];
    }
}

__global__ void __launch_bounds__(32)
k_topk_scan_mcta(int n_splits, const uint32_t* __restrict__ cta_gt, const uint32_t* __restrict__ cta_eq,
                 uint32_t* __restrict__ off_gt, uint32_t* __restrict__ off_eq, int32_t* __restrict__ gt_total) {
    if (threadIdx.x != 0) return;
    const int t = blockIdx.x;
    const size_t base = (size_t) t * (size_t) n_splits;
    uint32_t ag = 0u, ae = 0u;
    for (int s = 0; s < n_splits; ++s) {
        off_gt[base + s] = ag;
        ag += cta_gt[base + s];
    }
    gt_total[t] = (int32_t) ag;
    ae = ag;
    for (int s = 0; s < n_splits; ++s) {
        off_eq[base + s] = ae;
        ae += cta_eq[base + s];
    }
}

__global__ void __launch_bounds__(256)
k_topk_write_mcta(const float* __restrict__ scores_tile, int ld_scores, int base_pos, int k, int n_splits,
                  const uint32_t* __restrict__ prefix_arr,
                  const uint32_t* __restrict__ off_gt, const uint32_t* __restrict__ off_eq,
                  const int32_t* __restrict__ gt_total, int32_t* __restrict__ out_ids_tile) {
    __shared__ uint32_t s_cnt_gt[256];
    __shared__ uint32_t s_cnt_eq[256];
    __shared__ uint32_t s_off_gt[256];
    __shared__ uint32_t s_off_eq[256];
    const int tid = threadIdx.x;
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int n = base_pos + t + 1;
    const int kk = (k < n) ? k : n;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const int chunk_lo = lo + (int) (((int64_t) tid * (hi - lo)) / 256);
    const int chunk_hi = lo + (int) (((int64_t) (tid + 1) * (hi - lo)) / 256);
    const float* scores = scores_tile + (int64_t) t * ld_scores;
    int32_t* out_ids = out_ids_tile + (int64_t) t * k;
    const uint32_t thresh = prefix_arr[t];
    const int need_eq = (gt_total[t] < kk);

    uint32_t lgt = 0u, leq = 0u;
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        const uint32_t key = f32_to_desc_key(__ldg(scores + i));
        if (key > thresh) ++lgt;
        else if (need_eq && key == thresh) ++leq;
    }
    s_cnt_gt[tid] = lgt;
    s_cnt_eq[tid] = leq;
    __syncthreads();
    if (tid == 0) {
        uint32_t ag = off_gt[(size_t) t * (size_t) n_splits + s];
        uint32_t ae = off_eq[(size_t) t * (size_t) n_splits + s];
        for (int i = 0; i < 256; ++i) {
            s_off_gt[i] = ag; ag += s_cnt_gt[i];
            s_off_eq[i] = ae; ae += s_cnt_eq[i];
        }
    }
    __syncthreads();
    int pg = (int) s_off_gt[tid];
    int pe = (int) s_off_eq[tid];
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        const uint32_t key = f32_to_desc_key(__ldg(scores + i));
        if (key > thresh) {
            if (pg < kk) out_ids[pg++] = (int32_t) i;
        } else if (need_eq && key == thresh) {
            if (pe < kk) out_ids[pe++] = (int32_t) i;
        }
    }
}
// Phase 3B.5c: device-position (d_pos-reading) twins of the mcta kernels used by the M=1 local-graph path at
// long context.  They are the same exact 4-pass 32-bit threshold + per-CTA ascending gt/eq offset algorithm; the
// only difference is that the active key count n = min(max_n, *d_pos+1) (and kk = min(max_k, n)) is read on the
// device, so a captured local graph covers every position in the bucket.  For tq=1 the existing pick/scan kernels
// already operate on row t=0 and are reused unchanged.
__global__ void __launch_bounds__(256)
k_topk_init_mcta_dev(int max_k, int max_n, const int32_t* __restrict__ d_pos, uint32_t* __restrict__ hist,
                     uint32_t* __restrict__ prefix, int32_t* __restrict__ rem) {
    const int tid = (int) threadIdx.x;
    hist[tid] = 0u;
    if (tid == 0) {
        int n = min(max_n, *d_pos + 1);
        if (n < 0) n = 0;
        prefix[0] = 0u;
        rem[0] = (max_k < n) ? max_k : n;
    }
}

__global__ void __launch_bounds__(256)
k_topk_hist_mcta_dev(const float* __restrict__ scores, const int32_t* __restrict__ d_pos, int max_n, int n_splits,
                     int shift, const uint32_t* __restrict__ prefix_arr, uint32_t* __restrict__ hist) {
    __shared__ uint32_t s_hist[256];
    const int tid = (int) threadIdx.x;
    s_hist[tid] = 0u;
    __syncthreads();
    const int s = (int) blockIdx.x;
    int n = min(max_n, *d_pos + 1);
    if (n < 0) n = 0;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const uint32_t prefix = prefix_arr[0];
    const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));
    const int vec_lo = (lo + 3) & ~3;
    const int vec_hi = hi & ~3;
    if (shift == 24) {
        for (int i = lo + tid; i < ((vec_lo < hi) ? vec_lo : hi); i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            atomicAdd(&s_hist[key >> 24], 1u);
        }
        const int nvec = (vec_hi > vec_lo) ? ((vec_hi - vec_lo) >> 2) : 0;
        const float4* s4 = reinterpret_cast<const float4*>(scores + vec_lo);
        for (int vi = tid; vi < nvec; vi += 256) {
            const float4 v = __ldg(s4 + vi);
            atomicAdd(&s_hist[f32_to_desc_key(v.x) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.y) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.z) >> 24], 1u);
            atomicAdd(&s_hist[f32_to_desc_key(v.w) >> 24], 1u);
        }
        if (vec_hi > lo) {
            for (int i = ((vec_hi > lo) ? vec_hi : lo) + tid; i < hi; i += 256) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                atomicAdd(&s_hist[key >> 24], 1u);
            }
        }
    } else {
        for (int i = lo + tid; i < ((vec_lo < hi) ? vec_lo : hi); i += 256) {
            const uint32_t key = f32_to_desc_key(__ldg(scores + i));
            if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
        }
        const int nvec = (vec_hi > vec_lo) ? ((vec_hi - vec_lo) >> 2) : 0;
        const float4* s4 = reinterpret_cast<const float4*>(scores + vec_lo);
        for (int vi = tid; vi < nvec; vi += 256) {
            const float4 v = __ldg(s4 + vi);
            const uint32_t k0 = f32_to_desc_key(v.x);
            const uint32_t k1 = f32_to_desc_key(v.y);
            const uint32_t k2 = f32_to_desc_key(v.z);
            const uint32_t k3 = f32_to_desc_key(v.w);
            if ((k0 & pmask) == prefix) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
            if ((k1 & pmask) == prefix) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
            if ((k2 & pmask) == prefix) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
            if ((k3 & pmask) == prefix) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
        }
        if (vec_hi > lo) {
            for (int i = ((vec_hi > lo) ? vec_hi : lo) + tid; i < hi; i += 256) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
    }
    __syncthreads();
    const uint32_t c = s_hist[tid];
    if (c > 0u) atomicAdd(&hist[tid], c);
}

__global__ void __launch_bounds__(256)
k_topk_count_mcta_dev(const float* __restrict__ scores, const int32_t* __restrict__ d_pos, int max_n,
                      int n_splits, const uint32_t* __restrict__ prefix_arr, uint32_t* __restrict__ cta_gt,
                      uint32_t* __restrict__ cta_eq) {
    __shared__ uint32_t s_gt[256];
    __shared__ uint32_t s_eq[256];
    const int tid = (int) threadIdx.x;
    const int s = (int) blockIdx.x;
    int n = min(max_n, *d_pos + 1);
    if (n < 0) n = 0;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const uint32_t thresh = prefix_arr[0];
    uint32_t lgt = 0u, leq = 0u;
    for (int i = lo + tid; i < hi; i += 256) {
        const uint32_t k = f32_to_desc_key(__ldg(scores + i));
        if (k > thresh) ++lgt;
        else if (k == thresh) ++leq;
    }
    s_gt[tid] = lgt;
    s_eq[tid] = leq;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            s_gt[tid] += s_gt[tid + off];
            s_eq[tid] += s_eq[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        cta_gt[s] = s_gt[0];
        cta_eq[s] = s_eq[0];
    }
}

__global__ void __launch_bounds__(256)
k_topk_write_mcta_dev(const float* __restrict__ scores, const int32_t* __restrict__ d_pos, int max_n, int max_k,
                      int n_splits, const uint32_t* __restrict__ prefix_arr,
                      const uint32_t* __restrict__ off_gt, const uint32_t* __restrict__ off_eq,
                      const int32_t* __restrict__ gt_total, int32_t* __restrict__ out_ids) {
    __shared__ uint32_t s_cnt_gt[256];
    __shared__ uint32_t s_cnt_eq[256];
    __shared__ uint32_t s_off_gt[256];
    __shared__ uint32_t s_off_eq[256];
    const int tid = (int) threadIdx.x;
    const int s = (int) blockIdx.x;
    int n = min(max_n, *d_pos + 1);
    if (n < 0) n = 0;
    const int kk = (max_k < n) ? max_k : n;
    const int lo = (int) (((int64_t) s * n) / n_splits);
    const int hi = (int) (((int64_t) (s + 1) * n) / n_splits);
    const int chunk_lo = lo + (int) (((int64_t) tid * (hi - lo)) / 256);
    const int chunk_hi = lo + (int) (((int64_t) (tid + 1) * (hi - lo)) / 256);
    const uint32_t thresh = prefix_arr[0];
    const int need_eq = (gt_total[0] < kk);
    uint32_t lgt = 0u, leq = 0u;
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        const uint32_t key = f32_to_desc_key(__ldg(scores + i));
        if (key > thresh) ++lgt;
        else if (need_eq && key == thresh) ++leq;
    }
    s_cnt_gt[tid] = lgt;
    s_cnt_eq[tid] = leq;
    __syncthreads();
    if (tid == 0) {
        uint32_t ag = off_gt[s];
        uint32_t ae = off_eq[s];
        for (int i = 0; i < 256; ++i) {
            s_off_gt[i] = ag; ag += s_cnt_gt[i];
            s_off_eq[i] = ae; ae += s_cnt_eq[i];
        }
    }
    __syncthreads();
    int pg = (int) s_off_gt[tid];
    int pe = (int) s_off_eq[tid];
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        const uint32_t key = f32_to_desc_key(__ldg(scores + i));
        if (key > thresh) {
            if (pg < kk) out_ids[pg++] = (int32_t) i;
        } else if (need_eq && key == thresh) {
            if (pe < kk) out_ids[pe++] = (int32_t) i;
        }
    }
}
}  // namespace

// Phase 3B.5c: M=1 long-context top-k launchers (exact mcta template, 32 splits, 12 launches).  Used when
// n > kNcM1TopkMctaMinN (65536) on both the host-position and dev-position paths.
bool nc_topk_mcta_m1_launch(const float* scores, int n, int k, int32_t* out_ids, std::string& err, void* stream) {
    const int n_splits = 32;
    TopkMctaScratch& sc = topk_mcta_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);
    if (!sc.ensure(1, n_splits)) {
        err = "NEMOCHONK: top-k mcta scratch allocation failed";
        return false;
    }
    cudaStream_t s = to_stream(stream);
    k_topk_init_mcta<<<1, 256, 0, s>>>(k, n - 1, sc.hist, sc.prefix, sc.rem);
    dim3 g_m(n_splits, 1);
    for (int shift = 24; shift >= 0; shift -= 8) {
        k_topk_hist_mcta<<<g_m, 256, 0, s>>>(scores, n, n - 1, n_splits, shift, sc.prefix, sc.hist);
        k_topk_pick_mcta<<<1, 256, 0, s>>>(shift, sc.hist, sc.prefix, sc.rem);
    }
    k_topk_count_mcta<<<g_m, 256, 0, s>>>(scores, n, n - 1, n_splits, sc.prefix, sc.cta_gt, sc.cta_eq);
    k_topk_scan_mcta<<<1, 32, 0, s>>>(n_splits, sc.cta_gt, sc.cta_eq, sc.off_gt, sc.off_eq, sc.gt_total);
    k_topk_write_mcta<<<g_m, 256, 0, s>>>(scores, n, n - 1, k, n_splits, sc.prefix, sc.off_gt, sc.off_eq,
                                         sc.gt_total, out_ids);
    return check_cuda("dsa_topk_gpu_mcta_m1", err);
}

bool nc_topk_mcta_m1_dev_launch(const float* scores, const int32_t* d_pos, int max_k, int max_n, int32_t* out_ids,
                                std::string& err, void* stream) {
    const int n_splits = 32;
    TopkMctaScratch& sc = topk_mcta_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);
    if (!sc.ensure(1, n_splits)) {
        err = "NEMOCHONK: top-k mcta scratch allocation failed";
        return false;
    }
    cudaStream_t s = to_stream(stream);
    k_topk_init_mcta_dev<<<1, 256, 0, s>>>(max_k, max_n, d_pos, sc.hist, sc.prefix, sc.rem);
    dim3 g_m(n_splits, 1);
    for (int shift = 24; shift >= 0; shift -= 8) {
        k_topk_hist_mcta_dev<<<g_m, 256, 0, s>>>(scores, d_pos, max_n, n_splits, shift, sc.prefix, sc.hist);
        k_topk_pick_mcta<<<1, 256, 0, s>>>(shift, sc.hist, sc.prefix, sc.rem);
    }
    k_topk_count_mcta_dev<<<g_m, 256, 0, s>>>(scores, d_pos, max_n, n_splits, sc.prefix, sc.cta_gt, sc.cta_eq);
    k_topk_scan_mcta<<<1, 32, 0, s>>>(n_splits, sc.cta_gt, sc.cta_eq, sc.off_gt, sc.off_eq, sc.gt_total);
    k_topk_write_mcta_dev<<<g_m, 256, 0, s>>>(scores, d_pos, max_n, max_k, n_splits, sc.prefix, sc.off_gt,
                                             sc.off_eq, sc.gt_total, out_ids);
    return check_cuda("dsa_topk_gpu_mcta_m1_dev", err);
}

// Pre-allocates the shared mcta scratch (1 row x 32 splits) at engine open so the long-context dev-pos top-k
// sequence can be captured into a local CUDA graph without a cudaMalloc inside the capture.
bool nc_dsa_topk_mcta_prepare(std::string& err) {
    TopkMctaScratch& sc = topk_mcta_scratch();
    std::lock_guard<std::mutex> lock(sc.mu);
    if (!sc.ensure(1, 32)) {
        err = "NEMOCHONK: top-k mcta scratch allocation failed (prepare)";
        return false;
    }
    return true;
}

// Wave 1d-3: Single-kernel 2-pass 8-bit MSB radix top-k on sortable uint16 top-16 keys
// (NaN -> 0u) with automatic lower-16 refinement only if tie bucket straddles kk.
// Coalesced float4 reads + single-pass atomic gt compaction + deterministic ascending eq ties.
namespace {
__global__ void __launch_bounds__(512)
k_dsa_topk_radix_2pass_batched(const float* __restrict__ scores_tile, int ld_scores,
                               int base_pos, int k, int32_t* __restrict__ out_ids_tile) {
    const int t = blockIdx.x;
    const int n = base_pos + t + 1;
    const float* scores = scores_tile + (int64_t) t * ld_scores;
    int32_t* out_ids = out_ids_tile + (int64_t) t * k;
    const int kk = (k < n) ? k : n;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cnt[512];
    __shared__ uint32_t s_off[512];
    __shared__ uint32_t s_prefix;
    __shared__ int32_t s_remaining;
    __shared__ int32_t s_gt_pos;
    __shared__ int32_t s_need_refine;

    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        s_prefix = 0u;
        s_remaining = kk;
        s_gt_pos = 0;
        s_need_refine = 0;
    }
    __syncthreads();

    const uintptr_t addr = reinterpret_cast<uintptr_t>(scores);
    const int head = (addr & 15u) ? (int) ((16u - (addr & 15u)) >> 2) : 0;
    const int vec_lo = (head < n) ? head : n;
    const int vec_hi = (n > vec_lo) ? (vec_lo + ((n - vec_lo) & ~3)) : vec_lo;
    const int nvec = (vec_hi - vec_lo) >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(scores + vec_lo);

    // 2-pass 8-bit MSB radix on top-16 bits (shift=24, 16); refine (shift=8, 0) only if tie bucket > rem.
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (shift == 8 && !s_need_refine) break;
        if (tid < 256) s_hist[tid] = 0u;
        __syncthreads();
        const uint32_t prefix = s_prefix;
        const uint32_t pmask = (shift == 24) ? 0u : (0xFFFFFFFFu << (shift + 8));

        if (shift == 24) {
            for (int i = tid; i < vec_lo; i += 512) {
                atomicAdd(&s_hist[f32_to_desc_key(__ldg(scores + i)) >> 24], 1u);
            }
            for (int vi = tid; vi < nvec; vi += 512) {
                const float4 v = __ldg(s4 + vi);
                atomicAdd(&s_hist[f32_to_desc_key(v.x) >> 24], 1u);
                atomicAdd(&s_hist[f32_to_desc_key(v.y) >> 24], 1u);
                atomicAdd(&s_hist[f32_to_desc_key(v.z) >> 24], 1u);
                atomicAdd(&s_hist[f32_to_desc_key(v.w) >> 24], 1u);
            }
            for (int i = vec_hi + tid; i < n; i += 512) {
                atomicAdd(&s_hist[f32_to_desc_key(__ldg(scores + i)) >> 24], 1u);
            }
        } else {
            for (int i = tid; i < vec_lo; i += 512) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
            for (int vi = tid; vi < nvec; vi += 512) {
                const float4 v = __ldg(s4 + vi);
                const uint32_t k0 = f32_to_desc_key(v.x);
                const uint32_t k1 = f32_to_desc_key(v.y);
                const uint32_t k2 = f32_to_desc_key(v.z);
                const uint32_t k3 = f32_to_desc_key(v.w);
                if ((k0 & pmask) == prefix) atomicAdd(&s_hist[(k0 >> shift) & 0xFFu], 1u);
                if ((k1 & pmask) == prefix) atomicAdd(&s_hist[(k1 >> shift) & 0xFFu], 1u);
                if ((k2 & pmask) == prefix) atomicAdd(&s_hist[(k2 >> shift) & 0xFFu], 1u);
                if ((k3 & pmask) == prefix) atomicAdd(&s_hist[(k3 >> shift) & 0xFFu], 1u);
            }
            for (int i = vec_hi + tid; i < n; i += 512) {
                const uint32_t key = f32_to_desc_key(__ldg(scores + i));
                if ((key & pmask) == prefix) atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rem = s_remaining;
            uint32_t chosen = 0u;
            int chosen_cnt = 0;
            for (int b = 255; b >= 0; --b) {
                const int cnt = (int) s_hist[b];
                if (rem <= cnt) {
                    chosen = (uint32_t) b;
                    chosen_cnt = cnt;
                    break;
                }
                rem -= cnt;
            }
            s_remaining = rem;
            s_prefix = prefix | (chosen << shift);
            if (shift == 16 && chosen_cnt > rem) s_need_refine = 1;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    const uint32_t k_mask = s_need_refine ? 0xFFFFFFFFu : 0xFFFF0000u;

    // Phase 3B.5a determinism fix: the selected set was already deterministic, but the previous single-pass
    // atomicAdd emit assigned the output positions in arbitrary thread order.  Sparse attention sums over the
    // selected keys in output order, so the FP32 accumulation order (and hence the last-token logits) varied run
    // to run at long context (32K first argmax 27888 vs 65177).  Compact strictly-greater indices in deterministic
    // ascending index order, then equal-threshold ties in ascending index order, like k_dsa_topk_radix.
    const int chunk_lo = (int) (((int64_t) tid * n) / 512);
    const int chunk_hi = (int) (((int64_t) (tid + 1) * n) / 512);
    uint32_t local_gt = 0u;
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if ((f32_to_desc_key(__ldg(scores + i)) & k_mask) > thresh) ++local_gt;
    }
    s_cnt[tid] = local_gt;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        for (int t = 0; t < 512; ++t) {
            s_off[t] = acc;
            acc += s_cnt[t];
        }
        s_gt_pos = (int32_t) acc;
    }
    __syncthreads();
    int pos_gt = (int) s_off[tid];
    for (int i = chunk_lo; i < chunk_hi; ++i) {
        if ((f32_to_desc_key(__ldg(scores + i)) & k_mask) > thresh) {
            if (pos_gt < kk) out_ids[pos_gt++] = (int32_t) i;
        }
    }
    __syncthreads();

    // Deterministic ascending-index compaction for equal-threshold ties if any remain.
    const int gt_count = s_gt_pos;
    if (gt_count < kk) {
        uint32_t local_eq = 0u;
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if ((f32_to_desc_key(__ldg(scores + i)) & k_mask) == thresh) ++local_eq;
        }
        s_cnt[tid] = local_eq;
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = (uint32_t) gt_count;
            for (int i = 0; i < 512; ++i) {
                s_off[i] = acc;
                acc += s_cnt[i];
            }
        }
        __syncthreads();
        int pos_eq = (int) s_off[tid];
        for (int i = chunk_lo; i < chunk_hi; ++i) {
            if ((f32_to_desc_key(__ldg(scores + i)) & k_mask) == thresh) {
                if (pos_eq < kk) out_ids[pos_eq++] = (int32_t) i;
            }
        }
    }
}
}  // namespace

bool nc_dsa_topk_gpu_batched(const float* scores_tile, int ld_scores, int tq, int base_pos, int k,
                             int32_t* out_ids_tile, std::string& err, void* stream) {
    if (tq <= 0 || k <= 0) return true;
    const int max_n = base_pos + tq;
    // Keep mcta only for extreme tiny-tq long-context cases (tq <= 2 && max_n > 65536).
    if (tq <= 2 && max_n > 65536) {
        const int n_splits = std::max(1, std::min(32, (128 + tq - 1) / tq));
        TopkMctaScratch& sc = topk_mcta_scratch();
        std::lock_guard<std::mutex> lock(sc.mu);
        if (n_splits > 1 && sc.ensure(tq, n_splits)) {
            cudaStream_t s = to_stream(stream);
            k_topk_init_mcta<<<tq, 256, 0, s>>>(k, base_pos, sc.hist, sc.prefix, sc.rem);
            dim3 g_m(n_splits, tq);
            for (int shift = 24; shift >= 0; shift -= 8) {
                k_topk_hist_mcta<<<g_m, 256, 0, s>>>(scores_tile, ld_scores, base_pos, n_splits, shift,
                                                     sc.prefix, sc.hist);
                k_topk_pick_mcta<<<tq, 256, 0, s>>>(shift, sc.hist, sc.prefix, sc.rem);
            }
            k_topk_count_mcta<<<g_m, 256, 0, s>>>(scores_tile, ld_scores, base_pos, n_splits, sc.prefix,
                                                  sc.cta_gt, sc.cta_eq);
            k_topk_scan_mcta<<<tq, 32, 0, s>>>(n_splits, sc.cta_gt, sc.cta_eq, sc.off_gt, sc.off_eq, sc.gt_total);
            k_topk_write_mcta<<<g_m, 256, 0, s>>>(scores_tile, ld_scores, base_pos, k, n_splits, sc.prefix,
                                                  sc.off_gt, sc.off_eq, sc.gt_total, out_ids_tile);
            return check_cuda("dsa_topk_gpu_mcta", err);
        }
    }
    k_dsa_topk_radix_2pass_batched<<<tq, 512, 0, to_stream(stream)>>>(
        scores_tile, ld_scores, base_pos, k, out_ids_tile);
    return check_cuda("dsa_topk_gpu_2pass_batched", err);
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

// Wave 1d-3: Direct E4M3 mma.sync.m16n8k32 indexer scoring for heads=4, idx_dim=128 (sm_89+).
// Eliminates E4M3->BF16 K/Q caches, 64 MiB dots_scratch DRAM traffic, and relu_reduce launch.
namespace {
bool sm89_capable() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cached = 0;
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        cached = 0;
        return false;
    }
    cached = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9)) ? 1 : 0;
    return cached != 0;
}

__device__ __forceinline__ uint32_t smem_ptr_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16_pred(void* smem_dst, const void* gmem_src, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t s = smem_ptr_u32(smem_dst);
    const int src_size = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem_src), "r"(src_size));
#else
    if (valid) {
        *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
    } else {
        *reinterpret_cast<uint4*>(smem_dst) = make_uint4(0, 0, 0, 0);
    }
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int kN>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kN));
#endif
}

__global__ void __launch_bounds__(256)
k_indexer_scores_e4m3_h4_d128_sm89(const uint8_t* __restrict__ qbytes_tile,
                                   const float* __restrict__ wprime_tile,
                                   const uint8_t* __restrict__ kcache,
                                   const float* __restrict__ kscales,
                                   int tq, int base_pos, int ld_scores,
                                   float* __restrict__ scores_tile) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int HEADS = 4;
    constexpr int DIM = 128;
    constexpr int TQ_MAX = 16;
    constexpr int Q_ROWS = TQ_MAX * HEADS;  // 64
    constexpr int BN_K = 64;

    __shared__ __align__(16) uint8_t sQ[Q_ROWS][DIM];
    __shared__ __align__(16) uint8_t sK[BN_K][DIM];
    __shared__ float sKs[BN_K];
    __shared__ float sWp[TQ_MAX][HEADS];

    const int tid = (int) threadIdx.x;
    const int k_base = (int) blockIdx.x * BN_K;
    const int max_pos = base_pos + tq;
    if (k_base >= max_pos) return;

    // Load Q (64 x 128 = 8 KiB) via cp.async (2 x 16B per thread).
    const int q_valid_rows = tq * HEADS;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx16 = tid + i * 256;
        const int r = idx16 >> 3;           // 0..63
        const int c = (idx16 & 7) << 4;     // 0, 16, ..., 112
        cp_async_16_pred(&sQ[r][c],
                         qbytes_tile + (size_t) ((r < q_valid_rows) ? r : 0) * DIM + c,
                         r < q_valid_rows);
    }
    // Load K (64 x 128 = 8 KiB) via cp.async (2 x 16B per thread).
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx16 = tid + i * 256;
        const int r = idx16 >> 3;
        const int c = (idx16 & 7) << 4;
        const int gs = k_base + r;
        cp_async_16_pred(&sK[r][c],
                         kcache + (size_t) ((gs < max_pos) ? gs : 0) * DIM + c,
                         gs < max_pos);
    }
    cp_async_commit();

    if (tid < BN_K) {
        const int gs = k_base + tid;
        sKs[tid] = (gs < max_pos) ? __ldg(kscales + gs) : 0.0f;
    } else if (tid < BN_K + TQ_MAX * HEADS) {
        const int qi = tid - BN_K;
        const int qt = qi >> 2;
        const int qh = qi & 3;
        sWp[qt][qh] = (qt < tq) ? __ldg(wprime_tile + (size_t) qt * HEADS + qh) : 0.0f;
    }
    cp_async_wait<0>();
    __syncthreads();

    const int wid = tid >> 5;   // 0..7 (each warp owns 8 K positions)
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int tl = lane & 3;    // 0..3

    const int k_row = wid * 8 + gid;
    const int s_c0 = k_base + wid * 8 + tl * 2;
    const int s_c1 = s_c0 + 1;
    const float ks0 = sKs[wid * 8 + tl * 2];
    const float ks1 = sKs[wid * 8 + tl * 2 + 1];

    // Preload B fragments for all 4 k-steps (k = 0, 32, 64, 96).
    uint32_t b0[4], b1[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kc = ks * 32;
        b0[ks] = *reinterpret_cast<const uint32_t*>(&sK[k_row][kc + tl * 4]);
        b1[ks] = *reinterpret_cast<const uint32_t*>(&sK[k_row][kc + 16 + tl * 4]);
    }

    const int n_mt = (tq + 3) >> 2;
    const int t_sub = gid >> 2;     // 0 or 1
    const int h_sub = gid & 3;      // 0..3

    for (int mt = 0; mt < n_mt; ++mt) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int r0 = mt * 16 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kc = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sQ[r0][kc + tl * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sQ[r1][kc + tl * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sQ[r0][kc + 16 + tl * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sQ[r1][kc + 16 + tl * 4]);
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[ks]), "r"(b1[ks]));
        }
        const int t_lo = mt * 4 + t_sub;
        const int t_hi = t_lo + 2;
        const float wp_lo = sWp[t_lo][h_sub];
        const float wp_hi = sWp[t_hi][h_sub];

        float v0 = fmaxf(d0, 0.0f) * wp_lo;
        float v1 = fmaxf(d1, 0.0f) * wp_lo;
        float v2 = fmaxf(d2, 0.0f) * wp_hi;
        float v3 = fmaxf(d3, 0.0f) * wp_hi;

        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
        v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
        v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 4);
        v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 8);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 4);
        v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 8);

        if (h_sub == 0) {
            if (t_lo < tq) {
                float* row = scores_tile + (int64_t) t_lo * ld_scores;
                if (s_c0 <= base_pos + t_lo) row[s_c0] = v0 * ks0;
                if (s_c1 <= base_pos + t_lo) row[s_c1] = v1 * ks1;
            }
            if (t_hi < tq) {
                float* row = scores_tile + (int64_t) t_hi * ld_scores;
                if (s_c0 <= base_pos + t_hi) row[s_c0] = v2 * ks0;
                if (s_c1 <= base_pos + t_hi) row[s_c1] = v3 * ks1;
            }
        }
    }
#endif
}
}  // namespace

bool nc_indexer_scores_e4m3_sm89(const uint8_t* qbytes_tile, const float* wprime_tile,
                                 int heads, int idx_dim,
                                 const uint8_t* kcache, const float* kscales,
                                 int tq, int base_pos, int ld_scores, float* scores_tile,
                                 std::string& err, void* stream) {
    if (tq <= 0) return true;
    if (!sm89_capable() || heads != 4 || idx_dim != 128 || tq > 16) {
        err = "NEMOCHONK: nc_indexer_scores_e4m3_sm89 requires sm_89+, heads=4, idx_dim=128, tq<=16";
        return false;
    }
    const int max_pos = base_pos + tq;
    const int blocks = (max_pos + 63) / 64;
    k_indexer_scores_e4m3_h4_d128_sm89<<<blocks, 256, 0, to_stream(stream)>>>(
        qbytes_tile, wprime_tile, kcache, kscales, tq, base_pos, ld_scores, scores_tile);
    return check_cuda("indexer_scores_e4m3_sm89", err);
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

// Phase 1c: SM89 BF16 Tensor Core MQA Sparse Attention (mma.sync.aligned.m16n8k16).
// All 16 Q heads map 1:1 to M=16. BN=16 KV rows per iter, 8 warps cooperating on K/N.
// Q*K^T: 4 warps split K=256 (64 each) x 2 N-tiles (rows 0..7, 8..15).
// P*V:   8 warps split D=256 (32 each = 4 N-tiles of 8), accumulating O in 16 FP32 regs/thread!
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256_tc_split(const float* __restrict__ q_tile,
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
    const int g = lane >> 2;      // 0..7
    const int tl = lane & 3;      // 0..3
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

    __shared__ __nv_bfloat16 q_bf16[16][256];
    __shared__ __nv_bfloat16 k_bf16[16][256];
    __shared__ __nv_bfloat16 v_t[256][16];
    __shared__ float qk_part[4][16][16];
    __shared__ float scores_smem[16][16];
    __shared__ __nv_bfloat16 p_bf16[16][16];
    __shared__ float alpha_smem[16];
    __shared__ float m_smem[16];
    __shared__ float l_smem[16];
    __shared__ int32_t s_idx[16];

    const float* qt = q_tile + (size_t) t * (16u * 256u);
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        q_bf16[h][tid] = __float2bfloat16_rn(__ldg(qt + h * 256 + tid));
    }
    if (tid < 16) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }
    __syncthreads();

    // Load geometry: 256 threads = 16 rows x 16 threads/row (16 bytes E4M3 per thread).
    const int ld_r = tid >> 4;        // 0..15
    const int ld_c = (tid & 15) * 16; // 0, 16, ..., 240
    const int ld_blk = ld_c / kv_block;

    // Q*K^T geometry: warp = n_tile*4 + k_grp.
    const int qk_nt = warp >> 2;      // 0..1
    const int qk_kg = warp & 3;       // 0..3
    const int qk_kbase = qk_kg * 64;

    // P*V geometry: each warp owns 32 output dims (4 N-tiles of 8).
    const int pv_dbase = warp * 32;

    for (int i0 = i_begin; i0 < i_end; i0 += 16) {
        const int cnt = (i0 + 16 <= i_end) ? 16 : (i_end - i0);
        if (tid < 16) {
            const int iw = i0 + tid;
            s_idx[tid] = (iw < i_end) ? (use_iota ? iw : __ldg(sel_row + iw)) : -1;
        }
        __syncthreads();

        const int s = s_idx[ld_r];
        if (s >= 0) {
            const float ks = __ldg(kscales + (size_t) s * nblocks + ld_blk);
            const float vs = __ldg(vscales + (size_t) s * nblocks + ld_blk);
            const uint4 k16 = __ldg(reinterpret_cast<const uint4*>(kcache + (size_t) s * 256u + ld_c));
            const uint4 v16 = __ldg(reinterpret_cast<const uint4*>(vcache + (size_t) s * 256u + ld_c));
            const uint32_t kw[4] = {k16.x, k16.y, k16.z, k16.w};
            const uint32_t vw[4] = {v16.x, v16.y, v16.z, v16.w};
            __nv_bfloat162* kdst = reinterpret_cast<__nv_bfloat162*>(&k_bf16[ld_r][ld_c]);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
                unpack_e4m3x4(kw[w], kf0, kf1, kf2, kf3);
                unpack_e4m3x4(vw[w], vf0, vf1, vf2, vf3);
                kdst[w * 2 + 0] = __floats2bfloat162_rn(kf0 * ks, kf1 * ks);
                kdst[w * 2 + 1] = __floats2bfloat162_rn(kf2 * ks, kf3 * ks);
                const int d = ld_c + w * 4;
                v_t[d + 0][ld_r] = __float2bfloat16_rn(vf0 * vs);
                v_t[d + 1][ld_r] = __float2bfloat16_rn(vf1 * vs);
                v_t[d + 2][ld_r] = __float2bfloat16_rn(vf2 * vs);
                v_t[d + 3][ld_r] = __float2bfloat16_rn(vf3 * vs);
            }
        }
        __syncthreads();

        // 1. Q * K^T via Tensor Core mma.sync.m16n8k16 (4 k-steps per warp).
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int kv_row = qk_nt * 8 + g;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int kc = qk_kbase + kk;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_bf16[g][kc + 2 * tl]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_bf16[g + 8][kc + 2 * tl]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_bf16[g][kc + 2 * tl + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_bf16[g + 8][kc + 2 * tl + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_bf16[kv_row][kc + 2 * tl]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_bf16[kv_row][kc + 2 * tl + 8]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        const int sc_col = qk_nt * 8 + 2 * tl;
        qk_part[qk_kg][g][sc_col + 0] = d0;
        qk_part[qk_kg][g][sc_col + 1] = d1;
        qk_part[qk_kg][g + 8][sc_col + 0] = d2;
        qk_part[qk_kg][g + 8][sc_col + 1] = d3;
        __syncthreads();

        // 2. Reduce 4 k-groups + online softmax for 16 heads over cnt <= 16 KV rows.
        if (tid < 16) {
            const int h = tid;
            const float mh = m_smem[h];
            float mnew = mh;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < cnt) {
                    const float sv = (qk_part[0][h][r] + qk_part[1][h][r] +
                                      qk_part[2][h][r] + qk_part[3][h][r]) * scale;
                    scores_smem[h][r] = sv;
                    mnew = fmaxf(mnew, sv);
                }
            }
            const float al = (mh == -INFINITY) ? 0.0f : expf(mh - mnew);
            float lnew = l_smem[h] * al;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < cnt) {
                    const float p = expf(scores_smem[h][r] - mnew);
                    p_bf16[h][r] = __float2bfloat16_rn(p);
                    lnew += p;
                } else {
                    p_bf16[h][r] = __float2bfloat16_rn(0.0f);
                }
            }
            m_smem[h] = mnew;
            l_smem[h] = lnew;
            alpha_smem[h] = al;
        }
        __syncthreads();

        // 3. Rescale O + accumulate P * V via Tensor Core mma.sync.m16n8k16 (4 N-tiles per warp).
        const float al0 = alpha_smem[g];
        const float al1 = alpha_smem[g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p_bf16[g][2 * tl]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p_bf16[g + 8][2 * tl]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&p_bf16[g][2 * tl + 8]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&p_bf16[g + 8][2 * tl + 8]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= al0; o[nt][1] *= al0;
            o[nt][2] *= al1; o[nt][3] *= al1;
            const int d_col = pv_dbase + nt * 8 + g;
            const uint32_t vb0 = *reinterpret_cast<const uint32_t*>(&v_t[d_col][2 * tl]);
            const uint32_t vb1 = *reinterpret_cast<const uint32_t*>(&v_t[d_col][2 * tl + 8]);
            mma_m16n8k16_bf16_f32(o[nt][0], o[nt][1], o[nt][2], o[nt][3], pa0, pa1, pa2, pa3, vb0, vb1);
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
    for (int nt = 0; nt < 4; ++nt) {
        const int dc = pv_dbase + nt * 8 + 2 * tl;
        dst_o[g * 256 + dc + 0] = o[nt][0];
        dst_o[g * 256 + dc + 1] = o[nt][1];
        dst_o[(g + 8) * 256 + dc + 0] = o[nt][2];
        dst_o[(g + 8) * 256 + dc + 1] = o[nt][3];
    }
}

// Wave 1d-3: BN=32 cp.async double-buffered raw E4M3 sparse MQA attention (sm_80+, 2 CTAs/SM).
// Eliminates k_bf16 and v_t SMEM buffers & bank conflicts; overlaps next KV tile HBM with MMA.
__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256_tc_bn32_split(const float* __restrict__ q_tile,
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
    const int g = lane >> 2;
    const int tl = lane & 3;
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

    // Total static SMEM = 8192 + 16384 + 16384 + 1024 + 1024 + 4096 + 512 + 256 + 192 = 47,872 B (< 48 KiB!).
    __shared__ __align__(16) __nv_bfloat16 q_bf16[16][256];
    __shared__ __align__(16) uint8_t sK_u8[2][32][256];
    __shared__ __align__(16) uint8_t sV_u8[2][32][256];
    __shared__ float sKs[2][32][4];
    __shared__ float sVs[2][32][4];
    __shared__ float qk_part[4][16][16];
    __shared__ __nv_bfloat16 p_bf16[16][16];
    __shared__ int32_t s_idx[2][32];
    __shared__ float alpha_smem[16];
    __shared__ float m_smem[16];
    __shared__ float l_smem[16];

    const float* qt = q_tile + (size_t) t * (16u * 256u);
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        q_bf16[h][tid] = __float2bfloat16_rn(__ldg(qt + h * 256 + tid));
    }
    if (tid < 16) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int ld_r0 = tid >> 4;         // 0..15
    const int ld_c = (tid & 15) * 16;   // 0, 16, ..., 240
    const int ld_blk = ld_c / kv_block;
    const int qk_nt = warp >> 2;        // 0..1 (half of 16)
    const int qk_kg = warp & 3;         // 0..3
    const int qk_kbase = qk_kg * 64;
    const int pv_dbase = warp * 32;

    auto issue_kv_stage = [&](int st, int i0) {
        if (tid < 32) {
            const int iw = i0 + tid;
            s_idx[st][tid] = (iw < i_end) ? (use_iota ? iw : __ldg(sel_row + iw)) : -1;
        }
        __syncthreads();
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r = ld_r0 + hr * 16;
            const int s = s_idx[st][r];
            cp_async_16_pred(&sK_u8[st][r][ld_c], kcache + (size_t) ((s >= 0) ? s : 0) * 256u + ld_c, s >= 0);
            cp_async_16_pred(&sV_u8[st][r][ld_c], vcache + (size_t) ((s >= 0) ? s : 0) * 256u + ld_c, s >= 0);
        }
        if (tid < 128) {
            const int r = tid >> 2;
            const int b = tid & 3;
            const int s = s_idx[st][r];
            if (s >= 0 && b < nblocks) {
                sKs[st][r][b] = __ldg(kscales + (size_t) s * nblocks + b);
                sVs[st][r][b] = __ldg(vscales + (size_t) s * nblocks + b);
            } else {
                sKs[st][r][b] = 0.0f;
                sVs[st][r][b] = 0.0f;
            }
        }
    };

    const int n_tiles = (i_end - i_begin + 31) >> 5;
    issue_kv_stage(0, i_begin);
    cp_async_commit();

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int st = ti & 1;
        const int i0 = i_begin + ti * 32;
        const int cnt_total = (i0 + 32 <= i_end) ? 32 : (i_end - i0);
        if (ti + 1 < n_tiles) {
            issue_kv_stage(st ^ 1, i0 + 32);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // Process 2 sub-tiles of 16 KV rows inside the prefetched BN=32 tile.
        const int n_sub = (cnt_total > 16) ? 2 : 1;
        for (int sub = 0; sub < n_sub; ++sub) {
            const int r_base = sub * 16;
            const int cnt = (cnt_total - r_base > 16) ? 16 : (cnt_total - r_base);

            // 1. Q * K^T (unpack raw E4M3 K from SMEM in registers -> BF16 MMA).
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int kv_row = r_base + qk_nt * 8 + g;
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                const int kc = qk_kbase + kk;
                const int c0 = kc + 2 * tl;
                const int c1 = c0 + 8;
                const float ks0 = sKs[st][kv_row][c0 / kv_block];
                const float ks1 = sKs[st][kv_row][c1 / kv_block];
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_bf16[g][c0]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_bf16[g + 8][c0]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_bf16[g][c1]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_bf16[g + 8][c1]);
                const uint16_t k01 = *reinterpret_cast<const uint16_t*>(&sK_u8[st][kv_row][c0]);
                const uint16_t k23 = *reinterpret_cast<const uint16_t*>(&sK_u8[st][kv_row][c1]);
                const __nv_bfloat162 kb0 = __floats2bfloat162_rn(
                    e4m3_to_f32((uint8_t) (k01 & 0xFFu)) * ks0,
                    e4m3_to_f32((uint8_t) (k01 >> 8)) * ks0);
                const __nv_bfloat162 kb1 = __floats2bfloat162_rn(
                    e4m3_to_f32((uint8_t) (k23 & 0xFFu)) * ks1,
                    e4m3_to_f32((uint8_t) (k23 >> 8)) * ks1);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3,
                                       *reinterpret_cast<const uint32_t*>(&kb0),
                                       *reinterpret_cast<const uint32_t*>(&kb1));
            }
            const int sc_col = qk_nt * 8 + 2 * tl;
            qk_part[qk_kg][g][sc_col + 0] = d0;
            qk_part[qk_kg][g][sc_col + 1] = d1;
            qk_part[qk_kg][g + 8][sc_col + 0] = d2;
            qk_part[qk_kg][g + 8][sc_col + 1] = d3;
            __syncthreads();

            // 2. Online softmax for 16 heads (reuse qk_part[0] for scores).
            if (tid < 16) {
                const int h = tid;
                const float mh = m_smem[h];
                float mnew = mh;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r < cnt) {
                        const float sv = (qk_part[0][h][r] + qk_part[1][h][r] +
                                          qk_part[2][h][r] + qk_part[3][h][r]) * scale;
                        qk_part[0][h][r] = sv;
                        mnew = fmaxf(mnew, sv);
                    }
                }
                const float al = (mh == -INFINITY) ? 0.0f : expf(mh - mnew);
                float lnew = l_smem[h] * al;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if (r < cnt) {
                        const float p = expf(qk_part[0][h][r] - mnew);
                        p_bf16[h][r] = __float2bfloat16_rn(p);
                        lnew += p;
                    } else {
                        p_bf16[h][r] = __float2bfloat16_rn(0.0f);
                    }
                }
                m_smem[h] = mnew;
                l_smem[h] = lnew;
                alpha_smem[h] = al;
            }
            __syncthreads();

            // 3. Rescale O + P * V directly from raw E4M3 sV_u8 (bank-conflict-free).
            const float al0 = alpha_smem[g];
            const float al1 = alpha_smem[g + 8];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p_bf16[g][2 * tl]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p_bf16[g + 8][2 * tl]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&p_bf16[g][2 * tl + 8]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&p_bf16[g + 8][2 * tl + 8]);
            const int vr0 = r_base + 2 * tl;
            const int vr1 = vr0 + 1;
            const int vr2 = vr0 + 8;
            const int vr3 = vr2 + 1;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                o[nt][0] *= al0; o[nt][1] *= al0;
                o[nt][2] *= al1; o[nt][3] *= al1;
                const int d_col = pv_dbase + nt * 8 + g;
                const int db = d_col / kv_block;
                const __nv_bfloat162 vb0 = __floats2bfloat162_rn(
                    e4m3_to_f32(sV_u8[st][vr0][d_col]) * sVs[st][vr0][db],
                    e4m3_to_f32(sV_u8[st][vr1][d_col]) * sVs[st][vr1][db]);
                const __nv_bfloat162 vb1 = __floats2bfloat162_rn(
                    e4m3_to_f32(sV_u8[st][vr2][d_col]) * sVs[st][vr2][db],
                    e4m3_to_f32(sV_u8[st][vr3][d_col]) * sVs[st][vr3][db]);
                mma_m16n8k16_bf16_f32(o[nt][0], o[nt][1], o[nt][2], o[nt][3], pa0, pa1, pa2, pa3,
                                       *reinterpret_cast<const uint32_t*>(&vb0),
                                       *reinterpret_cast<const uint32_t*>(&vb1));
            }
            __syncthreads();
        }
    }

    const size_t base_ml = ((size_t) t * split_k + sk) * 16u;
    if (tid < 16) {
        split_m[base_ml + tid] = m_smem[tid];
        split_l[base_ml + tid] = l_smem[tid];
    }
    float* dst_o = split_o + base_ml * 256u;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc = pv_dbase + nt * 8 + 2 * tl;
        dst_o[g * 256 + dc + 0] = o[nt][0];
        dst_o[g * 256 + dc + 1] = o[nt][1];
        dst_o[(g + 8) * 256 + dc + 0] = o[nt][2];
        dst_o[(g + 8) * 256 + dc + 1] = o[nt][3];
    }
}

// Wave 1d-4: Direct E4M3 mma.sync.m16n8k32 sparse MQA attention (sm_89+, BN=32, kv_block=64, 2 CTAs/SM).
// Eliminates ALL inner-loop e4m3_to_f32 unpacks in both Q*K^T and P*V.
__global__ void __launch_bounds__(256)
k_sparse_attn_mqa_16x256_fp8_bn32_split(const float* __restrict__ q_tile,
                                        const uint8_t* __restrict__ kcache,
                                        const float* __restrict__ kscales,
                                        const uint8_t* __restrict__ vcache,
                                        const float* __restrict__ vscales,
                                        const int32_t* __restrict__ selected_tile, int ld_sel,
                                        int tq, int base_pos, int max_sel,
                                        float scale, int split_k,
                                        float* __restrict__ split_o,
                                        float* __restrict__ split_m,
                                        float* __restrict__ split_l) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int KV_BLK = 64;
    constexpr int NBLK = 4;
    const int t = (int) blockIdx.x;
    const int sk = (int) blockIdx.y;
    if (t >= tq || sk >= split_k) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tl = lane & 3;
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

    // Total static SMEM = 4096 + 256 + 16384 + 16384 + 1024 + 1024 + 4096 + 2048 + 256 + 256 + 192 = 46,016 B (< 48 KiB!).
    __shared__ __align__(16) uint8_t q_e4m3[16][256];
    __shared__ float q_sc[16][NBLK];
    __shared__ __align__(16) uint8_t sK_u8[2][32][256];
    __shared__ __align__(16) uint8_t sV_u8[2][32][256];
    __shared__ float sKs[2][32][NBLK];
    __shared__ float sVs[2][32][NBLK];
    __shared__ float qk_part[2][16][32];
    __shared__ __align__(16) uint8_t p_e4m3[NBLK][16][32];
    __shared__ float p_sc[NBLK][16];
    __shared__ int32_t s_idx[2][32];
    __shared__ float alpha_smem[16];
    __shared__ float m_smem[16];
    __shared__ float l_smem[16];

    // Quantize Q[16, 256] once per CTA (1 block of 64 dims per warp-pair -> 64 (h, b) blocks across 64 lanes?
    // 256 threads = 64 groups of 4 threads? Even simpler: 2 warps per (h, b) = 16 heads * 4 blocks = 64 blocks!
    // Assign tid >> 2 (0..63) -> (h = grp >> 2, blk = grp & 3), each of 4 threads handles 16 dims!)
    {
        const int grp = tid >> 2;
        const int sub = tid & 3;
        const int qh = grp >> 2;
        const int qb = grp & 3;
        const float* qr = q_tile + (size_t) t * (16u * 256u) + (size_t) qh * 256u + qb * KV_BLK + sub * 16;
        float qv[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            qv[i] = __ldg(qr + i);
            amax = fmaxf(amax, fabsf(qv[i]));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const float qs = (amax > 0.0f) ? (amax / 224.0f) : 1.0f;
        const float inv = 1.0f / qs;
        if (sub == 0) q_sc[qh][qb] = qs;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            q_e4m3[qh][qb * KV_BLK + sub * 16 + i] =
                static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv[i] * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
    if (tid < 16) {
        m_smem[tid] = -INFINITY;
        l_smem[tid] = 0.0f;
    }
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o[nt][0] = 0.0f; o[nt][1] = 0.0f; o[nt][2] = 0.0f; o[nt][3] = 0.0f;
    }

    const int ld_r0 = tid >> 4;
    const int ld_c = (tid & 15) * 16;
    auto issue_kv_stage = [&](int st, int i0) {
        if (tid < 32) {
            const int iw = i0 + tid;
            s_idx[st][tid] = (iw < i_end) ? (use_iota ? iw : __ldg(sel_row + iw)) : -1;
        }
        __syncthreads();
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r = ld_r0 + hr * 16;
            const int s = s_idx[st][r];
            cp_async_16_pred(&sK_u8[st][r][ld_c], kcache + (size_t) ((s >= 0) ? s : 0) * 256u + ld_c, s >= 0);
            cp_async_16_pred(&sV_u8[st][r][ld_c], vcache + (size_t) ((s >= 0) ? s : 0) * 256u + ld_c, s >= 0);
        }
        if (tid < 128) {
            const int r = tid >> 2;
            const int b = tid & 3;
            const int s = s_idx[st][r];
            if (s >= 0) {
                sKs[st][r][b] = __ldg(kscales + (size_t) s * NBLK + b);
                sVs[st][r][b] = __ldg(vscales + (size_t) s * NBLK + b);
            } else {
                sKs[st][r][b] = 0.0f;
                sVs[st][r][b] = 0.0f;
            }
        }
    };

    const int n_tiles = (i_end - i_begin + 31) >> 5;
    issue_kv_stage(0, i_begin);
    cp_async_commit();

    const int qk_nt = warp >> 1;    // 0..3 (8 KV rows each -> 32 KV rows in parallel!)
    const int qk_kg = warp & 1;     // 0..1 (2 blocks of 64 = 128 dims each)
    const int pv_db = warp >> 1;    // 0..3 (matches NBLK=4 output blocks of 64 dims!)
    const int pv_half = warp & 1;   // 0..1 (32 dims each = 4 N-tiles of 8)

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int st = ti & 1;
        const int i0 = i_begin + ti * 32;
        const int cnt = (i0 + 32 <= i_end) ? 32 : (i_end - i0);
        if (ti + 1 < n_tiles) {
            issue_kv_stage(st ^ 1, i0 + 32);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // 1. Direct E4M3 Q * K^T (16 x 32, K = 2 blocks of 64 per warp).
        {
            const int kv_row = qk_nt * 8 + g;
            const int sc_c0 = qk_nt * 8 + 2 * tl;
            const int sc_c1 = sc_c0 + 1;
            float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            #pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int blk = qk_kg * 2 + bi;
                const int kbase = blk * KV_BLK;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int kc = kbase + ks * 32;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][kc + tl * 4]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g + 8][kc + tl * 4]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g][kc + 16 + tl * 4]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_e4m3[g + 8][kc + 16 + tl * 4]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK_u8[st][kv_row][kc + tl * 4]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK_u8[st][kv_row][kc + 16 + tl * 4]);
                    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
                const float ks0 = sKs[st][sc_c0][blk];
                const float ks1 = sKs[st][sc_c1][blk];
                const float qs0 = q_sc[g][blk];
                const float qs1 = q_sc[g + 8][blk];
                sum0 = fmaf(d0, qs0 * ks0, sum0);
                sum1 = fmaf(d1, qs0 * ks1, sum1);
                sum2 = fmaf(d2, qs1 * ks0, sum2);
                sum3 = fmaf(d3, qs1 * ks1, sum3);
            }
            qk_part[qk_kg][g][sc_c0] = sum0;
            qk_part[qk_kg][g][sc_c1] = sum1;
            qk_part[qk_kg][g + 8][sc_c0] = sum2;
            qk_part[qk_kg][g + 8][sc_c1] = sum3;
        }
        __syncthreads();

        // 2. Online softmax for 16 heads over cnt <= 32 rows (write p_f32 into qk_part[0]).
        if (tid < 16) {
            const int h = tid;
            const float mh = m_smem[h];
            float mnew = mh;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (r < cnt) {
                    const float sv = (qk_part[0][h][r] + qk_part[1][h][r]) * scale;
                    qk_part[0][h][r] = sv;
                    mnew = fmaxf(mnew, sv);
                }
            }
            const float al = (mh == -INFINITY) ? 0.0f : expf(mh - mnew);
            float lnew = l_smem[h] * al;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                if (r < cnt) {
                    const float p = expf(qk_part[0][h][r] - mnew);
                    qk_part[0][h][r] = p;
                    lnew += p;
                } else {
                    qk_part[0][h][r] = 0.0f;
                }
            }
            m_smem[h] = mnew;
            l_smem[h] = lnew;
            alpha_smem[h] = al;
        }
        __syncthreads();

        // 3. Fold vscales[r][db] into P_db_e4m3[db][h][r] (64 (h, db) rows -> 1 warp per 8 rows, 1 lane per r!).
        if (warp < 2) {
            // 64 threads handle 64 (db, h) pairs? Use 64 warps? No: 1 warp = 32 lanes (1 lane per r=0..31)!
            // 8 warps? All 8 warps loop 8 times over (db, h)!
        }
        for (int pair = warp; pair < NBLK * 16; pair += 8) {
            const int db = pair >> 4;
            const int h = pair & 15;
            const float pv = (lane < cnt) ? (qk_part[0][h][lane] * sVs[st][lane][db]) : 0.0f;
            float amax = fabsf(pv);
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 16));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            const float ps = (amax > 0.0f) ? (amax / 224.0f) : 1.0f;
            if (lane == 0) p_sc[db][h] = ps;
            p_e4m3[db][h][lane] = (lane < cnt)
                ? static_cast<uint8_t>(__nv_cvt_float_to_fp8(pv / ps, __NV_SATFINITE, __NV_E4M3))
                : 0u;
        }
        __syncthreads();

        // 4. Rescale O + direct E4M3 P * V (K = 32 -> EXACTLY 1 mma.sync.m16n8k32!).
        const float al0 = alpha_smem[g];
        const float al1 = alpha_smem[g + 8];
        const float ps0 = p_sc[pv_db][g];
        const float ps1 = p_sc[pv_db][g + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p_e4m3[pv_db][g][tl * 4]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p_e4m3[pv_db][g + 8][tl * 4]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&p_e4m3[pv_db][g][16 + tl * 4]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&p_e4m3[pv_db][g + 8][16 + tl * 4]);
        const int r0 = tl * 4;
        const int r1 = 16 + tl * 4;
        const int pv_dbase = warp * 32;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= al0; o[nt][1] *= al0;
            o[nt][2] *= al1; o[nt][3] *= al1;
            const int d_col = pv_dbase + nt * 8 + g;
            const uint32_t b0 = (uint32_t) sV_u8[st][r0 + 0][d_col] |
                                ((uint32_t) sV_u8[st][r0 + 1][d_col] << 8) |
                                ((uint32_t) sV_u8[st][r0 + 2][d_col] << 16) |
                                ((uint32_t) sV_u8[st][r0 + 3][d_col] << 24);
            const uint32_t b1 = (uint32_t) sV_u8[st][r1 + 0][d_col] |
                                ((uint32_t) sV_u8[st][r1 + 1][d_col] << 8) |
                                ((uint32_t) sV_u8[st][r1 + 2][d_col] << 16) |
                                ((uint32_t) sV_u8[st][r1 + 3][d_col] << 24);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
            o[nt][0] = fmaf(d0, ps0, o[nt][0]);
            o[nt][1] = fmaf(d1, ps0, o[nt][1]);
            o[nt][2] = fmaf(d2, ps1, o[nt][2]);
            o[nt][3] = fmaf(d3, ps1, o[nt][3]);
        }
        __syncthreads();
    }

    const size_t base_ml = ((size_t) t * split_k + sk) * 16u;
    if (tid < 16) {
        split_m[base_ml + tid] = m_smem[tid];
        split_l[base_ml + tid] = l_smem[tid];
    }
    const int pv_dbase = warp * 32;
    float* dst_o = split_o + base_ml * 256u;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int dc = pv_dbase + nt * 8 + 2 * tl;
        dst_o[g * 256 + dc + 0] = o[nt][0];
        dst_o[g * 256 + dc + 1] = o[nt][1];
        dst_o[(g + 8) * 256 + dc + 0] = o[nt][2];
        dst_o[(g + 8) * 256 + dc + 1] = o[nt][3];
    }
#endif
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
            if (kv_block >= 16 && (kv_block % 16) == 0) {
                static int attn_fp8_cached = -1;
                if (attn_fp8_cached < 0) {
                    const char* ev = std::getenv("SLENDER_NC_ATTN_FP8");
                    attn_fp8_cached = (ev != nullptr && ev[0] == '1' && ev[1] == '\0') ? 1 : 0;
                }
                if (attn_fp8_cached && sm89_capable() && kv_block == 64 && nblocks == 4 &&
                    nc_native_mxfp8_prefill_enabled()) {
                    k_sparse_attn_mqa_16x256_fp8_bn32_split<<<g1, 256, 0, to_stream(stream)>>>(
                        q_tile, kcache, kscales, vcache, vscales,
                        selected_tile, ld_sel, tq, base_pos, max_sel,
                        scale, split_k, so, sm, sl);
                    if (!check_cuda("sparse_attn_mqa_16x256_fp8_bn32_split", err)) return false;
                } else if (sm89_capable()) {
                    k_sparse_attn_mqa_16x256_tc_bn32_split<<<g1, 256, 0, to_stream(stream)>>>(
                        q_tile, kcache, kscales, vcache, vscales,
                        selected_tile, ld_sel, tq, base_pos, max_sel,
                        kv_block, scale, nblocks, split_k, so, sm, sl);
                    if (!check_cuda("sparse_attn_mqa_16x256_tc_bn32_split", err)) return false;
                } else {
                    k_sparse_attn_mqa_16x256_tc_split<<<g1, 256, 0, to_stream(stream)>>>(
                        q_tile, kcache, kscales, vcache, vscales,
                        selected_tile, ld_sel, tq, base_pos, max_sel,
                        kv_block, scale, nblocks, split_k, so, sm, sl);
                    if (!check_cuda("sparse_attn_mqa_16x256_tc_split", err)) return false;
                }
            } else {
                k_sparse_attn_mqa_16x256_split<<<g1, 256, 0, to_stream(stream)>>>(
                    q_tile, kcache, kscales, vcache, vscales,
                    selected_tile, ld_sel, tq, base_pos, max_sel,
                    kv_block, scale, nblocks, split_k, so, sm, sl);
                if (!check_cuda("sparse_attn_mqa_16x256_split", err)) return false;
            }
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

// ============================================================================
// Phase 1c: Lossless BF16-path helpers (dequant-once + fused BF16 clamped_relu2)
// ============================================================================

namespace {

__global__ void __launch_bounds__(256)
k_clamped_relu2_bf16_inplace(__nv_bfloat16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = __bfloat162float(x[i]);
    if (v <= 0.0f) {
        x[i] = __float2bfloat16_rn(0.0f);
        return;
    }
    const float clamped = bf16_round(16.0f * tanhf(v * (1.0f / 16.0f)));
    const float r = fmaxf(clamped, 0.0f);
    x[i] = __float2bfloat16_rn(r * r);
}

// Shared-memory coalesced MXFP4 Col4Interleaved -> row-major BF16 [rows, cols].
// Reads codes/scales coalesced in strip order, stages 16x32 chunk tiles in shared memory,
// and writes contiguous row segments to global memory (fixes 16-row strided store traffic).
__global__ void __launch_bounds__(256)
k_dequant_col4_mxfp4_to_bf16_fast(const uint8_t* __restrict__ low_codes, const uint8_t* __restrict__ scales,
                                  int64_t rows, int64_t cols, int64_t chunks, int64_t groups,
                                  __nv_bfloat16* __restrict__ W_bf16) {
    __shared__ float smem_e2m1[16];
    __shared__ __nv_bfloat16 smem_tile[2][16][32];
    const int tid = threadIdx.x;
    if (tid < 16) smem_e2m1[tid] = kE2M1[tid];
    __syncthreads();

    const int64_t s = blockIdx.x;
    const int half = tid >> 7;        // 0..1 (handles two chunks per iter)
    const int htid = tid & 127;       // 0..127
    const int ri = htid & 15;         // 0..15
    const int tile = htid >> 4;       // 0..7 (4 cols each)
    const int64_t row_base = s * 16;

    const uint16_t* chunk_u16 = reinterpret_cast<const uint16_t*>(low_codes + s * chunks * 256);
    const uint8_t* sc_base = scales + s * groups * 16 + ri;

    // For contiguous 32-element row writes: 16 rows x 32 elems = 512 BF16 = 128 threads x uint2 (4 BF16).
    const int wr_row = htid >> 3;     // 0..15
    const int wr_seg = htid & 7;      // 0..7 (4 BF16 = 8 bytes each)

    for (int64_t ch0 = 0; ch0 < chunks; ch0 += 2) {
        const int64_t ch = ch0 + half;
        if (ch < chunks && row_base + ri < rows) {
            const uint16_t packed = __ldg(chunk_u16 + ch * 128 + htid);
            const float sc = e8m0_to_f32(__ldg(sc_base + ch * 16));
            const float w0 = smem_e2m1[packed & 0x0Fu] * sc;
            const float w1 = smem_e2m1[(packed >> 4) & 0x0Fu] * sc;
            const float w2 = smem_e2m1[(packed >> 8) & 0x0Fu] * sc;
            const float w3 = smem_e2m1[(packed >> 12) & 0x0Fu] * sc;
            const int c_in = tile * 4;
            __nv_bfloat162* s2 = reinterpret_cast<__nv_bfloat162*>(&smem_tile[half][ri][c_in]);
            s2[0] = __floats2bfloat162_rn(w0, w1);
            s2[1] = __floats2bfloat162_rn(w2, w3);
        }
        __syncthreads();
        if (ch < chunks && row_base + wr_row < rows) {
            const uint2 v = *reinterpret_cast<const uint2*>(&smem_tile[half][wr_row][wr_seg * 4]);
            *reinterpret_cast<uint2*>(W_bf16 + (row_base + wr_row) * cols + ch * 32 + wr_seg * 4) = v;
        }
        __syncthreads();
    }
}

}  // namespace

bool nc_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_f32_to_bf16<<<(int) ((n + 255) / 256), 256, 0, to_stream(stream)>>>(
        src, reinterpret_cast<__nv_bfloat16*>(dst), n);
    return check_cuda("f32_to_bf16", err);
}

bool nc_linear_bf16x_bf16w(const uint16_t* x_bf16, const uint16_t* W_bf16, int in, int out, int m,
                           float* y, int ldy, std::string& err, void* stream) {
    if (m <= 0 || out <= 0) return true;
    NcCublasState& st = nc_cublas_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.init(stream)) {
        err = "NEMOCHONK: cuBLAS init failed";
        return false;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        out, m, in,
        &alpha,
        W_bf16, CUDA_R_16BF, in,
        x_bf16, CUDA_R_16BF, in,
        &beta,
        y, CUDA_R_32F, ldy,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: cublasGemmEx (bf16x_bf16w) failed with status " + std::to_string((int) cs);
        return false;
    }
    return true;
}

bool nc_mxfp8_dequant_to_bf16(const uint8_t* Wq, const uint8_t* Ws, int in, int out,
                              uint16_t* out_bf16, std::string& err, void* stream) {
    if (in <= 0 || out <= 0) return true;
    const int64_t total_vec4 = ((int64_t) out * (int64_t) in) / 4;
    k_dequant_mxfp8_to_bf16<<<(int) ((total_vec4 + 255) / 256), 256, 0, to_stream(stream)>>>(
        Wq, Ws, in, total_vec4, reinterpret_cast<__nv_bfloat16*>(out_bf16));
    return check_cuda("mxfp8_dequant_to_bf16", err);
}

bool nc_mxfp4_dequant_col4_to_bf16(const slender::kernels::StripLayout& layout, const uint8_t* d_buf,
                                   uint16_t* out_bf16, std::string& err, void* stream) {
    k_dequant_col4_mxfp4_to_bf16_fast<<<(unsigned) layout.strips, 256, 0, to_stream(stream)>>>(
        d_buf + layout.low_codes_off, d_buf + layout.scales_off,
        layout.rows, layout.cols, layout.chunks, layout.groups,
        reinterpret_cast<__nv_bfloat16*>(out_bf16));
    return check_cuda("mxfp4_dequant_col4_to_bf16_fast", err);
}

__global__ void __launch_bounds__(256)
k_gather_rows_f32_to_bf16(const float* __restrict__ src, const int32_t* __restrict__ ids,
                          int dim, int count, __nv_bfloat16* __restrict__ dst) {
    const int r = (int) blockIdx.y;
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (r >= count || d >= dim) return;
    const int32_t tok = __ldg(ids + r);
    dst[(int64_t) r * dim + d] = __float2bfloat16_rn(__ldg(src + (int64_t) tok * dim + d));
}

bool nc_mxfp4_expert_mlp_gathered_bf16(const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                                       const float* c_latent, const int32_t* d_bids,
                                       int m, int lh, int eh, float* d_y,
                                       std::string& err, void* stream) {
    if (m <= 0) return true;
    NcCublasState& st = nc_cublas_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.init(stream)) {
        err = "NEMOCHONK: cuBLAS init failed";
        return false;
    }
    const size_t x_n = (size_t) m * (size_t) lh;
    const size_t mid_n = (size_t) m * (size_t) eh;
    if (!st.ensure_x(x_n) || !st.ensure_w(mid_n)) {
        err = "NEMOCHONK: expert MLP gathered BF16 scratch alloc failed";
        return false;
    }
    __nv_bfloat16* x_bf = st.x_bf16;
    __nv_bfloat16* mid_bf = st.w_bf16;
    dim3 g_gath((unsigned) ((lh + 255) / 256), (unsigned) m);
    k_gather_rows_f32_to_bf16<<<g_gath, 256, 0, to_stream(stream)>>>(c_latent, d_bids, lh, m, x_bf);
    if (!check_cuda("gather_rows_f32_to_bf16", err)) return false;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        eh, m, lh,
        &alpha,
        w1_bf16, CUDA_R_16BF, lh,
        x_bf, CUDA_R_16BF, lh,
        &beta,
        mid_bf, CUDA_R_16BF, eh,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: expert w1 cublasGemmEx (gathered bf16) failed: " + std::to_string((int) cs);
        return false;
    }
    k_clamped_relu2_bf16_inplace<<<(int) ((mid_n + 255) / 256), 256, 0, to_stream(stream)>>>(
        mid_bf, (int64_t) mid_n);
    if (!check_cuda("clamped_relu2_bf16_inplace", err)) return false;

    cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        lh, m, eh,
        &alpha,
        w2_bf16, CUDA_R_16BF, eh,
        mid_bf, CUDA_R_16BF, eh,
        &beta,
        d_y, CUDA_R_32F, lh,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: expert w2 cublasGemmEx (gathered bf16) failed: " + std::to_string((int) cs);
        return false;
    }
    return true;
}

bool nc_mxfp4_expert_mlp_bf16(const uint16_t* w1_bf16, const uint16_t* w2_bf16,
                              const float* d_x, int m, int lh, int eh, float* d_y,
                              std::string& err, void* stream) {
    if (m <= 0) return true;
    NcCublasState& st = nc_cublas_state();
    std::lock_guard<std::mutex> lock(st.mu);
    if (!st.init(stream)) {
        err = "NEMOCHONK: cuBLAS init failed";
        return false;
    }
    const size_t x_n = (size_t) m * (size_t) lh;
    const size_t mid_n = (size_t) m * (size_t) eh;
    if (!st.ensure_x(x_n) || !st.ensure_w(mid_n)) {
        err = "NEMOCHONK: expert MLP BF16 scratch alloc failed";
        return false;
    }
    __nv_bfloat16* x_bf = st.x_bf16;
    __nv_bfloat16* mid_bf = st.w_bf16;
    k_f32_to_bf16<<<(int) ((x_n + 255) / 256), 256, 0, to_stream(stream)>>>(d_x, x_bf, (int64_t) x_n);
    if (!check_cuda("expert_x_f32_to_bf16", err)) return false;

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        eh, m, lh,
        &alpha,
        w1_bf16, CUDA_R_16BF, lh,
        x_bf, CUDA_R_16BF, lh,
        &beta,
        mid_bf, CUDA_R_16BF, eh,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: expert w1 cublasGemmEx (bf16 out) failed: " + std::to_string((int) cs);
        return false;
    }
    k_clamped_relu2_bf16_inplace<<<(int) ((mid_n + 255) / 256), 256, 0, to_stream(stream)>>>(
        mid_bf, (int64_t) mid_n);
    if (!check_cuda("clamped_relu2_bf16_inplace", err)) return false;

    cs = cublasGemmEx(
        st.handle, CUBLAS_OP_T, CUBLAS_OP_N,
        lh, m, eh,
        &alpha,
        w2_bf16, CUDA_R_16BF, eh,
        mid_bf, CUDA_R_16BF, eh,
        &beta,
        d_y, CUDA_R_32F, lh,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        err = "NEMOCHONK: expert w2 cublasGemmEx failed: " + std::to_string((int) cs);
        return false;
    }
    return true;
}

// =================================================================================================
// Wave 1d-1: >= sm_89 native block-scaled per-32 UE8M0 mma.sync.aligned.m16n8k32 kernels
//   - MXFP4 (Col4Interleaved) x MXFP8: .f16.e4m3.e4m3.f16 with overflow-proof amax/224.0f quant
//   - MXFP8 (row-major E4M3)  x MXFP8: .f32.e4m3.e4m3.f32
//   - Both promote each K=32 tile result immediately into acc_f32 using exact UE8M0 exp add.
// =================================================================================================

namespace {

__device__ __forceinline__ uint32_t unpack_e2m1x4_to_e4m3x4(uint32_t p) {
    // Bit-exact E2M1 (4 nibbles in p[15:0]) -> E4M3FN (4 bytes in return uint32_t).
    // Positive LUT: 0->0x00, 1->0x30(0.5), 2->0x38(1.0), 3->0x3C(1.5),
    //               4->0x40(2.0), 5->0x44(3.0), 6->0x48(4.0), 7->0x4C(6.0).
    constexpr uint32_t LUT_LO = 0x3C383000u;
    constexpr uint32_t LUT_HI = 0x4C484440u;
    const uint32_t mag = __byte_perm(LUT_LO, LUT_HI, p & 0x7777u);
    const uint32_t sgn = ((p & 0x0008u) << 4) | ((p & 0x0080u) << 8) |
                         ((p & 0x0800u) << 12) | ((p & 0x8000u) << 16);
    return mag | sgn;
}

__device__ __forceinline__ float ue8m0_to_f32_fast(uint8_t e) {
    return (e == 0) ? 0.0f : __uint_as_float((uint32_t) e << 23);
}

__device__ __forceinline__ void compute_ue8m0_scale(float amax, bool safe_fp16, uint8_t& e_out, float& inv_s_out) {
    if (!(amax > 0.0f)) {
        e_out = 0;
        inv_s_out = 0.0f;
        return;
    }
    const float ratio = amax * (safe_fp16 ? (1.0f / 224.0f) : (1.0f / 448.0f));
    const uint32_t bits = __float_as_uint(ratio);
    int exp = (int) ((bits >> 23) & 0xFFu);
    if (bits & 0x007FFFFFu) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 254) exp = 254;
    e_out = static_cast<uint8_t>(exp);
    inv_s_out = __uint_as_float((uint32_t) (254 - exp) << 23);
}

__device__ __forceinline__ uint8_t quant_e4m3_fast(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
    return f32_to_e4m3(v);
#endif
}

__device__ __forceinline__ float clamped_relu2_bf16_val(float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float t;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(v * (1.0f / 16.0f)));
    const float clamped = bf16_round(16.0f * t);
#else
    const float clamped = bf16_round(16.0f * tanhf(v * (1.0f / 16.0f)));
#endif
    const float r = fmaxf(clamped, 0.0f);
    return bf16_round(r * r);
}

template <bool kGather>
__global__ void __launch_bounds__(256)
k_mxfp8_quant_act_ue8m0(const float* __restrict__ x, const int32_t* __restrict__ ids,
                        int m, int k, bool safe_fp16,
                        uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out) {
    const int nb = k >> 5;
    const int64_t total_blks = (int64_t) m * (int64_t) nb;
    const int64_t blk_global = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (blk_global >= total_blks) return;
    const int lane = threadIdx.x & 31;
    const int row = (int) (blk_global / nb);
    const int kb = (int) (blk_global - (int64_t) row * nb);
    const int src_row = kGather ? __ldg(ids + row) : row;
    const float v = __ldg(x + (int64_t) src_row * k + kb * 32 + lane);
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    uint8_t eA = 0;
    float inv_s = 0.0f;
    compute_ue8m0_scale(amax, safe_fp16, eA, inv_s);
    q_out[blk_global * 32 + lane] = (eA == 0) ? 0u : quant_e4m3_fast(v * inv_s);
    if (lane == 0) s_out[blk_global] = eA;
}

// SM89 native block-scaled MXFP4 (Col4Interleaved) x MXFP8 GEMM:
//   BM=128, BN=64, BK=64 (2x K=32 UE8M0 sub-blocks per barrier), 8 warps (256 threads), 4x2 warp grid (WM=32, WN=32).
//   2-stage cp.async double-buffered sA_q + sB_c; register E2M1 -> E4M3 unpack via prmt.b32 hidden behind MMA.
//   Overflow-proof .f16.e4m3.e4m3.f16 MMA promoted immediately to acc_f32 via exact eA_f * eB_f.
template <bool kFusedRelu2Quant>
__global__ void __launch_bounds__(256)
k_mxfp4_mxfp8_gemm_sm89(const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s,
                        const uint8_t* __restrict__ B_low, const uint8_t* __restrict__ B_s,
                        int64_t b_chunks, int64_t b_groups,
                        int M, int N, int K,
                        float* __restrict__ C_f32, int ldc,
                        uint8_t* __restrict__ C_q, uint8_t* __restrict__ C_s) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK_SUB = 32;
    constexpr int K_SUBS = 2;  // BK = 64
    constexpr int STAGES = 2;

    __shared__ __align__(16) uint8_t sA_q[STAGES][K_SUBS][BM][BK_SUB];
    __shared__ __align__(16) uint8_t sA_s[STAGES][K_SUBS][BM];
    __shared__ __align__(16) uint8_t sB_c[STAGES][K_SUBS][4][256];
    __shared__ __align__(16) uint8_t sB_s[STAGES][K_SUBS][4][16];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int t = lane & 3;     // 0..3

    const int wm = (wid >> 1) * 32;
    const int wn = wid & 1;
    const int m_base = (int) blockIdx.y * BM;
    const int n_base = (int) blockIdx.x * BN;
    const int strip_base = n_base >> 4;
    const int nb_k = K >> 5;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const int a_row = tid >> 1;      // 0..127
    const int a_c16 = tid & 1;       // 0..1
    const int a_swz = a_c16 ^ ((a_row >> 2) & 1);
    const int g_m = m_base + a_row;
    const bool a_ok = (g_m < M);
    const uint8_t* a_row_ptr = A_q + (int64_t) (a_ok ? g_m : 0) * K + a_c16 * 16;

    const int b_st_ld = tid >> 4;    // 0..3 (for tid < 64)
    const int b_off_ld = (tid & 15) * 16;
    const int g_st_ld = strip_base + b_st_ld;
    const bool b_ok_ld = ((g_st_ld * 16) < N);
    const uint8_t* b_row_ptr = B_low + (int64_t) (b_ok_ld ? g_st_ld : 0) * b_chunks * 256 + b_off_ld;

    auto issue_stage = [&](int st, int kb0) {
#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            const int kb = kb0 + sub;
            if (kb < nb_k) {
                cp_async_16_pred(&sA_q[st][sub][a_row][a_swz * 16], a_row_ptr + kb * BK_SUB, a_ok);
                if (tid < 64) {
                    cp_async_16_pred(&sB_c[st][sub][b_st_ld][b_off_ld], b_row_ptr + (int64_t) kb * 256, b_ok_ld);
                }
                if (tid < 128) {
                    sA_s[st][sub][tid] = ((m_base + tid) < M) ? A_s[(int64_t) (m_base + tid) * nb_k + kb] : 0u;
                } else if (tid < 192) {
                    const int i = tid - 128;
                    const int bs = i >> 4;
                    const int ri = i & 15;
                    const int gst = strip_base + bs;
                    sB_s[st][sub][bs][ri] = ((gst * 16 + ri) < N)
                                                ? B_s[(int64_t) gst * b_groups * 16 + (int64_t) kb * 16 + ri]
                                                : 0u;
                }
            } else {
                if (tid < 128) sA_s[st][sub][tid] = 0u;
                else if (tid < 192) {
                    const int i = tid - 128;
                    sB_s[st][sub][i >> 4][i & 15] = 0u;
                }
            }
        }
    };

    const int n_tk = (nb_k + K_SUBS - 1) / K_SUBS;
    issue_stage(0, 0);
    cp_async_commit();

    const int s0l = (0 ^ ((gid >> 2) & 1)) << 4;
    const int s1l = (1 ^ ((gid >> 2) & 1)) << 4;
    const int s0h = (0 ^ (((gid + 8) >> 2) & 1)) << 4;
    const int s1h = (1 ^ (((gid + 8) >> 2) & 1)) << 4;

    for (int kt = 0; kt < n_tk; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < n_tk) {
            issue_stage(st ^ 1, (kt + 1) * K_SUBS);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            uint32_t af[2][4];
            float eAf[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][s0l | (t << 2)]);
                af[mi][1] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][s0h | (t << 2)]);
                af[mi][2] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][s1l | (t << 2)]);
                af[mi][3] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][s1h | (t << 2)]);
                eAf[mi][0] = ue8m0_to_f32_fast(sA_s[st][sub][r0]);
                eAf[mi][1] = ue8m0_to_f32_fast(sA_s[st][sub][r1]);
            }

            uint32_t b0[4], b1[4];
            float eBf0[4], eBf1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int bs = wn * 2 + (ni >> 1);
                const int hs = (ni & 1) * 8;
                const uint16_t* cu = reinterpret_cast<const uint16_t*>(sB_c[st][sub][bs]);
                b0[ni] = unpack_e2m1x4_to_e4m3x4(cu[t * 16 + hs + gid]);
                b1[ni] = unpack_e2m1x4_to_e4m3x4(cu[(t + 4) * 16 + hs + gid]);
                eBf0[ni] = ue8m0_to_f32_fast(sB_s[st][sub][bs][hs + t * 2]);
                eBf1[ni] = ue8m0_to_f32_fast(sB_s[st][sub][bs][hs + t * 2 + 1]);
            }

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t d01, d23;
                    const uint32_t z = 0u;
                    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                        : "=r"(d01), "=r"(d23)
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                          "r"(b0[ni]), "r"(b1[ni]), "r"(z), "r"(z));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d01));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d23));
                    acc[mi][ni][0] = fmaf(f01.x, eAf[mi][0] * eBf0[ni], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(f01.y, eAf[mi][0] * eBf1[ni], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(f23.x, eAf[mi][1] * eBf0[ni], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(f23.y, eAf[mi][1] * eBf1[ni], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue
    const int wm_row0 = wm;
    const int n_warp_base = n_base + wn * 32;
    if constexpr (kFusedRelu2Quant) {
        const int nb_n = N >> 5;
        const int col_blk = n_warp_base >> 5;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_base + wm_row0 + mi * 16 + gid;
            const int r1 = r0 + 8;
            // Top half (row r0) and bottom half (row r1): each holds 32 contiguous cols across t=0..3, ni=0..3.
            float v0[8], v1[8];
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                v0[ni * 2 + 0] = clamped_relu2_bf16_val(acc[mi][ni][0]);
                v0[ni * 2 + 1] = clamped_relu2_bf16_val(acc[mi][ni][1]);
                v1[ni * 2 + 0] = clamped_relu2_bf16_val(acc[mi][ni][2]);
                v1[ni * 2 + 1] = clamped_relu2_bf16_val(acc[mi][ni][3]);
                a0 = fmaxf(a0, fmaxf(fabsf(v0[ni * 2 + 0]), fabsf(v0[ni * 2 + 1])));
                a1 = fmaxf(a1, fmaxf(fabsf(v1[ni * 2 + 0]), fabsf(v1[ni * 2 + 1])));
            }
            a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
            a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
            a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
            a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
            uint8_t e0, e1;
            float is0, is1;
            compute_ue8m0_scale(a0, true, e0, is0);
            compute_ue8m0_scale(a1, true, e1, is1);
            if (r0 < M) {
                if (t == 0) C_s[(int64_t) r0 * nb_n + col_blk] = e0;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = n_warp_base + ni * 8 + t * 2;
                    if (c0 + 1 < N) {
                        const uint8_t q0 = (e0 == 0) ? 0u : quant_e4m3_fast(v0[ni * 2 + 0] * is0);
                        const uint8_t q1 = (e0 == 0) ? 0u : quant_e4m3_fast(v0[ni * 2 + 1] * is0);
                        *reinterpret_cast<uint16_t*>(C_q + (int64_t) r0 * N + c0) =
                            (uint16_t) q0 | ((uint16_t) q1 << 8);
                    }
                }
            }
            if (r1 < M) {
                if (t == 0) C_s[(int64_t) r1 * nb_n + col_blk] = e1;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = n_warp_base + ni * 8 + t * 2;
                    if (c0 + 1 < N) {
                        const uint8_t q0 = (e1 == 0) ? 0u : quant_e4m3_fast(v1[ni * 2 + 0] * is1);
                        const uint8_t q1 = (e1 == 0) ? 0u : quant_e4m3_fast(v1[ni * 2 + 1] * is1);
                        *reinterpret_cast<uint16_t*>(C_q + (int64_t) r1 * N + c0) =
                            (uint16_t) q0 | ((uint16_t) q1 << 8);
                    }
                }
            }
        }
    } else {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_base + wm_row0 + mi * 16 + gid;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n_warp_base + ni * 8 + t * 2;
                if (c0 + 1 < N) {
                    if (r0 < M) {
                        *reinterpret_cast<float2*>(C_f32 + (int64_t) r0 * ldc + c0) =
                            make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<float2*>(C_f32 + (int64_t) r1 * ldc + c0) =
                            make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                    }
                } else if (c0 < N) {
                    if (r0 < M) C_f32[(int64_t) r0 * ldc + c0] = acc[mi][ni][0];
                    if (r1 < M) C_f32[(int64_t) r1 * ldc + c0] = acc[mi][ni][2];
                }
            }
        }
    }
#endif
}

// SM89 native block-scaled MXFP8 x MXFP8 GEMM:
//   BM=128, BN=64, BK=64 (2x K=32 UE8M0 sub-blocks per barrier), 8 warps (256 threads), 4x2 warp grid (WM=32, WN=32).
//   2-stage cp.async double-buffered SMEM; branchless exact eA_f * eB_f scale promotion into acc_f32.
__global__ void __launch_bounds__(256)
k_mxfp8_mxfp8_gemm_sm89(const uint8_t* __restrict__ A_q, const uint8_t* __restrict__ A_s,
                        const uint8_t* __restrict__ B_q, const uint8_t* __restrict__ B_s,
                        int M, int N, int K, float* __restrict__ C_f32, int ldc) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK_SUB = 32;
    constexpr int K_SUBS = 2;
    constexpr int STAGES = 2;

    __shared__ __align__(16) uint8_t sA_q[STAGES][K_SUBS][BM][BK_SUB];
    __shared__ __align__(16) uint8_t sB_q[STAGES][K_SUBS][BN][BK_SUB];
    __shared__ __align__(16) uint8_t sA_s[STAGES][K_SUBS][BM];
    __shared__ __align__(16) uint8_t sB_s[STAGES][K_SUBS][BN];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;

    const int warp_m = warp_id >> 1;  // 0..3
    const int warp_n = warp_id & 1;   // 0..1
    const int m_base = (int) blockIdx.y * BM;
    const int n_base = (int) blockIdx.x * BN;
    const int nb_k = K >> 5;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const int a_row = tid >> 1;  // 0..127
    const int a_c16 = tid & 1;   // 0..1
    const int a_swz = a_c16 ^ ((a_row >> 2) & 1);
    const int g_m = m_base + a_row;
    const bool a_ok = (g_m < M);
    const int64_t a_row_off = (int64_t) (a_ok ? g_m : 0) * K + a_c16 * 16;

    const int b_row = tid >> 1;  // 0..63 (for tid < 128)
    const int b_c16 = tid & 1;
    const int b_swz = b_c16 ^ ((b_row >> 2) & 1);
    const int g_n = n_base + b_row;
    const bool b_ok = (g_n < N);
    const int64_t b_row_off = (int64_t) (b_ok ? g_n : 0) * K + b_c16 * 16;

    auto issue_stage = [&](int st, int kb0) {
#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            const int kb = kb0 + sub;
            if (kb < nb_k) {
                cp_async_16_pred(&sA_q[st][sub][a_row][a_swz * 16], A_q + a_row_off + kb * BK_SUB, a_ok);
                if (tid < 128) {
                    cp_async_16_pred(&sB_q[st][sub][b_row][b_swz * 16], B_q + b_row_off + kb * BK_SUB, b_ok);
                    sA_s[st][sub][tid] = ((m_base + tid) < M) ? __ldg(A_s + (int64_t) (m_base + tid) * nb_k + kb) : 0u;
                } else if (tid < 192) {
                    const int b_i = tid - 128;
                    sB_s[st][sub][b_i] = ((n_base + b_i) < N) ? __ldg(B_s + (int64_t) (n_base + b_i) * nb_k + kb) : 0u;
                }
            } else {
                if (tid < 128) sA_s[st][sub][tid] = 0u;
                else if (tid < 192) sB_s[st][sub][tid - 128] = 0u;
            }
        }
    };

    const int n_tiles_k = (nb_k + K_SUBS - 1) / K_SUBS;
    issue_stage(0, 0);
    cp_async_commit();

    const int wm_row0 = warp_m * 32;
    const int wn_row0 = warp_n * 32;
    const int swz_half0_lo = (0 ^ ((gid >> 2) & 1)) << 4;
    const int swz_half1_lo = (1 ^ ((gid >> 2) & 1)) << 4;
    const int swz_half0_hi = (0 ^ (((gid + 8) >> 2) & 1)) << 4;
    const int swz_half1_hi = (1 ^ (((gid + 8) >> 2) & 1)) << 4;

    for (int kt = 0; kt < n_tiles_k; ++kt) {
        const int st = kt & 1;
        const int next_kt = kt + 1;
        if (next_kt < n_tiles_k) {
            issue_stage(st ^ 1, next_kt * K_SUBS);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            uint32_t a_frag[2][4];
            float eAf[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm_row0 + mi * 16 + gid;
                const int r1 = r0 + 8;
                a_frag[mi][0] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][swz_half0_lo | (t << 2)]);
                a_frag[mi][1] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][swz_half0_hi | (t << 2)]);
                a_frag[mi][2] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][swz_half1_lo | (t << 2)]);
                a_frag[mi][3] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][swz_half1_hi | (t << 2)]);
                eAf[mi][0] = ue8m0_to_f32_fast(sA_s[st][sub][r0]);
                eAf[mi][1] = ue8m0_to_f32_fast(sA_s[st][sub][r1]);
            }

            uint32_t b0[4], b1[4];
            float eBf0[4], eBf1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int br = wn_row0 + ni * 8 + gid;
                b0[ni] = *reinterpret_cast<const uint32_t*>(&sB_q[st][sub][br][swz_half0_lo | (t << 2)]);
                b1[ni] = *reinterpret_cast<const uint32_t*>(&sB_q[st][sub][br][swz_half1_lo | (t << 2)]);
                eBf0[ni] = ue8m0_to_f32_fast(sB_s[st][sub][wn_row0 + ni * 8 + t * 2]);
                eBf1[ni] = ue8m0_to_f32_fast(sB_s[st][sub][wn_row0 + ni * 8 + t * 2 + 1]);
            }

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b0[ni]), "r"(b1[ni]), "f"(d0), "f"(d1), "f"(d2), "f"(d3));
                    acc[mi][ni][0] = fmaf(d0, eAf[mi][0] * eBf0[ni], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(d1, eAf[mi][0] * eBf1[ni], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(d2, eAf[mi][1] * eBf0[ni], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(d3, eAf[mi][1] * eBf1[ni], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int n_warp_base = n_base + wn_row0;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int r0 = m_base + wm_row0 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = n_warp_base + ni * 8 + t * 2;
            if (c0 + 1 < N) {
                if (r0 < M) {
                    *reinterpret_cast<float2*>(C_f32 + (int64_t) r0 * ldc + c0) =
                        make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<float2*>(C_f32 + (int64_t) r1 * ldc + c0) =
                        make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            } else if (c0 < N) {
                if (r0 < M) C_f32[(int64_t) r0 * ldc + c0] = acc[mi][ni][0];
                if (r1 < M) C_f32[(int64_t) r1 * ldc + c0] = acc[mi][ni][2];
            }
        }
    }
#endif
}

}  // namespace

bool nc_native_mxfp8_prefill_enabled() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("SLENDER_NC_NATIVE_MXFP8_PREFILL");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') {
        cached = 0;
        return false;
    }
    cached = sm89_capable() ? 1 : 0;
    return cached != 0;
}

bool nc_mxfp8_quant_act_ue8m0(const float* x, int m, int k, bool safe_fp16,
                              uint8_t* q_out, uint8_t* s_out, std::string& err, void* stream) {
    if (m <= 0 || k <= 0) return true;
    if ((k & 31) != 0) {
        err = "NEMOCHONK: nc_mxfp8_quant_act_ue8m0 requires k % 32 == 0";
        return false;
    }
    const int64_t total_blks = (int64_t) m * (k >> 5);
    const int grid = (int) ((total_blks + 7) / 8);
    k_mxfp8_quant_act_ue8m0<false><<<grid, 256, 0, to_stream(stream)>>>(
        x, nullptr, m, k, safe_fp16, q_out, s_out);
    return check_cuda("mxfp8_quant_act_ue8m0", err);
}

bool nc_gather_mxfp8_quant_act_ue8m0(const float* src, const int32_t* ids, int m, int k, bool safe_fp16,
                                     uint8_t* q_out, uint8_t* s_out, std::string& err, void* stream) {
    if (m <= 0 || k <= 0) return true;
    if ((k & 31) != 0) {
        err = "NEMOCHONK: nc_gather_mxfp8_quant_act_ue8m0 requires k % 32 == 0";
        return false;
    }
    const int64_t total_blks = (int64_t) m * (k >> 5);
    const int grid = (int) ((total_blks + 7) / 8);
    k_mxfp8_quant_act_ue8m0<true><<<grid, 256, 0, to_stream(stream)>>>(
        src, ids, m, k, safe_fp16, q_out, s_out);
    return check_cuda("gather_mxfp8_quant_act_ue8m0", err);
}

bool nc_mxfp4_mxfp8_gemm_sm89(const uint8_t* a_q, const uint8_t* a_s,
                              const slender::kernels::StripLayout& b_layout, const uint8_t* b_buf,
                              int m, int n, int k, float* c_out, int ldc,
                              std::string& err, void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return true;
    if (!sm89_capable() || (k & 31) != 0 || (n & 15) != 0) {
        err = "NEMOCHONK: nc_mxfp4_mxfp8_gemm_sm89 requires sm_89+, k%32==0, n%16==0";
        return false;
    }
    dim3 grid((unsigned) ((n + 63) / 64), (unsigned) ((m + 127) / 128));
    k_mxfp4_mxfp8_gemm_sm89<false><<<grid, 256, 0, to_stream(stream)>>>(
        a_q, a_s, b_buf + b_layout.low_codes_off, b_buf + b_layout.scales_off,
        b_layout.chunks, b_layout.groups, m, n, k, c_out, ldc, nullptr, nullptr);
    return check_cuda("mxfp4_mxfp8_gemm_sm89", err);
}

bool nc_mxfp4_mxfp8_gemm_relu2_quant_sm89(const uint8_t* a_q, const uint8_t* a_s,
                                          const slender::kernels::StripLayout& b_layout, const uint8_t* b_buf,
                                          int m, int n, int k, uint8_t* c_q_out, uint8_t* c_s_out,
                                          std::string& err, void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return true;
    if (!sm89_capable() || (k & 31) != 0 || (n & 31) != 0) {
        err = "NEMOCHONK: nc_mxfp4_mxfp8_gemm_relu2_quant_sm89 requires sm_89+, k%32==0, n%32==0";
        return false;
    }
    dim3 grid((unsigned) ((n + 63) / 64), (unsigned) ((m + 127) / 128));
    k_mxfp4_mxfp8_gemm_sm89<true><<<grid, 256, 0, to_stream(stream)>>>(
        a_q, a_s, b_buf + b_layout.low_codes_off, b_buf + b_layout.scales_off,
        b_layout.chunks, b_layout.groups, m, n, k, nullptr, 0, c_q_out, c_s_out);
    return check_cuda("mxfp4_mxfp8_gemm_relu2_quant_sm89", err);
}

bool nc_mxfp8_mxfp8_gemm_sm89(const uint8_t* a_q, const uint8_t* a_s,
                              const uint8_t* b_q, const uint8_t* b_s,
                              int m, int n, int k, float* c_out, int ldc,
                              std::string& err, void* stream) {
    if (m <= 0 || n <= 0 || k <= 0) return true;
    if (!sm89_capable() || (k & 31) != 0 || (n & 15) != 0) {
        err = "NEMOCHONK: nc_mxfp8_mxfp8_gemm_sm89 requires sm_89+, k%32==0, n%16==0";
        return false;
    }
    dim3 grid((unsigned) ((n + 63) / 64), (unsigned) ((m + 127) / 128));
    k_mxfp8_mxfp8_gemm_sm89<<<grid, 256, 0, to_stream(stream)>>>(
        a_q, a_s, b_q, b_s, m, n, k, c_out, ldc);
    return check_cuda("mxfp8_mxfp8_gemm_sm89", err);
}

bool nc_mxfp4_expert_mlp_gathered_sm89(const slender::kernels::StripLayout& w1_layout, const uint8_t* w1_buf,
                                       const slender::kernels::StripLayout& w2_layout, const uint8_t* w2_buf,
                                       const float* c_latent, const int32_t* d_bids,
                                       int m, int lh, int eh,
                                       uint8_t* x_q_scratch, uint8_t* x_s_scratch,
                                       uint8_t* mid_q_scratch, uint8_t* mid_s_scratch,
                                       float* d_y, std::string& err, void* stream) {
    if (m <= 0) return true;
    return nc_gather_mxfp8_quant_act_ue8m0(c_latent, d_bids, m, lh, true,
                                           x_q_scratch, x_s_scratch, err, stream) &&
           nc_mxfp4_mxfp8_gemm_relu2_quant_sm89(x_q_scratch, x_s_scratch, w1_layout, w1_buf,
                                                m, eh, lh, mid_q_scratch, mid_s_scratch, err, stream) &&
           nc_mxfp4_mxfp8_gemm_sm89(mid_q_scratch, mid_s_scratch, w2_layout, w2_buf,
                                    m, lh, eh, d_y, lh, err, stream);
}

// =================================================================================================
// Wave 1d-2: Device-side grouped MXFP4 x MXFP8 MoE dispatch (collapses 44K launches -> ~840)
//            and fused routed+shared wide residual write.
// =================================================================================================
namespace {

template <bool kFusedRelu2Quant>
__global__ void __launch_bounds__(256)
k_mxfp4_mxfp8_gemm_grouped_sm89(
    const uint8_t* __restrict__ A_q_base, const uint8_t* __restrict__ A_s_base,
    const uint8_t* const* __restrict__ d_w_low, const uint8_t* const* __restrict__ d_w_sc,
    const int32_t* __restrict__ d_row_off, const int32_t* __restrict__ d_row_cnt,
    const int32_t* __restrict__ d_tile_off, int32_t num_experts,
    const int32_t* __restrict__ d_src_ids, const float* __restrict__ d_src_wts,
    int64_t b_chunks, int64_t b_groups,
    int N, int K,
    float* __restrict__ C_routed_sum, int ldc,
    uint8_t* __restrict__ C_q_base, uint8_t* __restrict__ C_s_base,
    const int32_t* __restrict__ d_tile_order = nullptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK_SUB = 32;
    constexpr int K_SUBS = 2;
    constexpr int STAGES = 2;

    __shared__ int s_eid;
    __shared__ __align__(16) uint8_t sA_q[STAGES][K_SUBS][BM][BK_SUB];
    __shared__ __align__(16) uint8_t sA_s[STAGES][K_SUBS][BM];
    __shared__ __align__(16) uint8_t sB_c[STAGES][K_SUBS][4][256];
    __shared__ __align__(16) uint8_t sB_s[STAGES][K_SUBS][4][16];

    const int tid = threadIdx.x;
    const int tile_id = d_tile_order ? d_tile_order[blockIdx.y] : (int) blockIdx.y;
    if (tid == 0) {
        int lo = 0, hi = num_experts - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (d_tile_off[mid] <= tile_id) lo = mid;
            else hi = mid - 1;
        }
        s_eid = lo;
    }
    __syncthreads();

    const int e_idx = s_eid;
    const int row_off = d_row_off[e_idx];
    const int M = d_row_cnt[e_idx];
    const int m_base = (tile_id - d_tile_off[e_idx]) * BM;
    const int n_base = (int) blockIdx.x * BN;
    const int strip_base = n_base >> 4;
    const int nb_k = K >> 5;

    const uint8_t* A_q = A_q_base + (int64_t) row_off * K;
    const uint8_t* A_s = A_s_base + (int64_t) row_off * nb_k;
    const uint8_t* B_low = d_w_low[e_idx];
    const uint8_t* B_s = d_w_sc[e_idx];

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int t = lane & 3;
    const int wm = (wid >> 1) * 32;
    const int wn = wid & 1;

    float acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0.0f;

    const int a_row = tid >> 1;
    const int a_c16 = tid & 1;
    const int a_swz = a_c16 ^ ((a_row >> 2) & 1);
    const int g_m = m_base + a_row;
    const bool a_ok = (g_m < M);
    const uint8_t* a_row_ptr = A_q + (int64_t) (a_ok ? g_m : 0) * K + a_c16 * 16;

    const int b_st_ld = tid >> 4;
    const int b_off_ld = (tid & 15) * 16;
    const int g_st_ld = strip_base + b_st_ld;
    const bool b_ok_ld = ((g_st_ld * 16) < N);
    const uint8_t* b_row_ptr = B_low + (int64_t) (b_ok_ld ? g_st_ld : 0) * b_chunks * 256 + b_off_ld;

    auto issue_stage = [&](int st, int kb0) {
#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            const int kb = kb0 + sub;
            if (kb < nb_k) {
                cp_async_16_pred(&sA_q[st][sub][a_row][a_swz * 16], a_row_ptr + kb * BK_SUB, a_ok);
                if (tid < 64) {
                    cp_async_16_pred(&sB_c[st][sub][b_st_ld][b_off_ld], b_row_ptr + (int64_t) kb * 256, b_ok_ld);
                }
                if (tid < 128) {
                    sA_s[st][sub][tid] = ((m_base + tid) < M) ? A_s[(int64_t) (m_base + tid) * nb_k + kb] : 0u;
                } else if (tid < 192) {
                    const int i = tid - 128;
                    const int bs = i >> 4;
                    const int ri = i & 15;
                    const int gst = strip_base + bs;
                    sB_s[st][sub][bs][ri] = ((gst * 16 + ri) < N)
                                                ? B_s[(int64_t) gst * b_groups * 16 + (int64_t) kb * 16 + ri]
                                                : 0u;
                }
            } else {
                if (tid < 128) sA_s[st][sub][tid] = 0u;
                else if (tid < 192) {
                    const int i = tid - 128;
                    sB_s[st][sub][i >> 4][i & 15] = 0u;
                }
            }
        }
    };

    const int n_tk = (nb_k + K_SUBS - 1) / K_SUBS;
    issue_stage(0, 0);
    cp_async_commit();

    const int s0l = (0 ^ ((gid >> 2) & 1)) << 4;
    const int s1l = (1 ^ ((gid >> 2) & 1)) << 4;
    const int s0h = (0 ^ (((gid + 8) >> 2) & 1)) << 4;
    const int s1h = (1 ^ (((gid + 8) >> 2) & 1)) << 4;

    for (int kt = 0; kt < n_tk; ++kt) {
        const int st = kt & 1;
        if (kt + 1 < n_tk) {
            issue_stage(st ^ 1, (kt + 1) * K_SUBS);
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int sub = 0; sub < K_SUBS; ++sub) {
            uint32_t af[2][4];
            float eAf[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r0 = wm + mi * 16 + gid;
                const int r1 = r0 + 8;
                af[mi][0] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][s0l | (t << 2)]);
                af[mi][1] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][s0h | (t << 2)]);
                af[mi][2] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r0][s1l | (t << 2)]);
                af[mi][3] = *reinterpret_cast<const uint32_t*>(&sA_q[st][sub][r1][s1h | (t << 2)]);
                eAf[mi][0] = ue8m0_to_f32_fast(sA_s[st][sub][r0]);
                eAf[mi][1] = ue8m0_to_f32_fast(sA_s[st][sub][r1]);
            }

            uint32_t b0[4], b1[4];
            float eBf0[4], eBf1[4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int bs = wn * 2 + (ni >> 1);
                const int hs = (ni & 1) * 8;
                const uint16_t* cu = reinterpret_cast<const uint16_t*>(sB_c[st][sub][bs]);
                b0[ni] = unpack_e2m1x4_to_e4m3x4(cu[t * 16 + hs + gid]);
                b1[ni] = unpack_e2m1x4_to_e4m3x4(cu[(t + 4) * 16 + hs + gid]);
                eBf0[ni] = ue8m0_to_f32_fast(sB_s[st][sub][bs][hs + t * 2]);
                eBf1[ni] = ue8m0_to_f32_fast(sB_s[st][sub][bs][hs + t * 2 + 1]);
            }

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    uint32_t d01, d23;
                    const uint32_t z = 0u;
                    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
                        : "=r"(d01), "=r"(d23)
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                          "r"(b0[ni]), "r"(b1[ni]), "r"(z), "r"(z));
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&d01));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&d23));
                    acc[mi][ni][0] = fmaf(f01.x, eAf[mi][0] * eBf0[ni], acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(f01.y, eAf[mi][0] * eBf1[ni], acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(f23.x, eAf[mi][1] * eBf0[ni], acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(f23.y, eAf[mi][1] * eBf1[ni], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
    }

    const int n_warp_base = n_base + wn * 32;
    if constexpr (kFusedRelu2Quant) {
        const int nb_n = N >> 5;
        const int col_blk = n_warp_base >> 5;
        uint8_t* C_q = C_q_base + (int64_t) row_off * N;
        uint8_t* C_s = C_s_base + (int64_t) row_off * nb_n;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_base + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
            float v0[8], v1[8];
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                v0[ni * 2 + 0] = clamped_relu2_bf16_val(acc[mi][ni][0]);
                v0[ni * 2 + 1] = clamped_relu2_bf16_val(acc[mi][ni][1]);
                v1[ni * 2 + 0] = clamped_relu2_bf16_val(acc[mi][ni][2]);
                v1[ni * 2 + 1] = clamped_relu2_bf16_val(acc[mi][ni][3]);
                a0 = fmaxf(a0, fmaxf(fabsf(v0[ni * 2 + 0]), fabsf(v0[ni * 2 + 1])));
                a1 = fmaxf(a1, fmaxf(fabsf(v1[ni * 2 + 0]), fabsf(v1[ni * 2 + 1])));
            }
            a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 1));
            a0 = fmaxf(a0, __shfl_xor_sync(0xFFFFFFFFu, a0, 2));
            a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 1));
            a1 = fmaxf(a1, __shfl_xor_sync(0xFFFFFFFFu, a1, 2));
            uint8_t e0, e1;
            float is0, is1;
            compute_ue8m0_scale(a0, true, e0, is0);
            compute_ue8m0_scale(a1, true, e1, is1);
            if (r0 < M) {
                if (t == 0) C_s[(int64_t) r0 * nb_n + col_blk] = e0;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = n_warp_base + ni * 8 + t * 2;
                    if (c0 + 1 < N) {
                        const uint8_t q0 = (e0 == 0) ? 0u : quant_e4m3_fast(v0[ni * 2 + 0] * is0);
                        const uint8_t q1 = (e0 == 0) ? 0u : quant_e4m3_fast(v0[ni * 2 + 1] * is0);
                        *reinterpret_cast<uint16_t*>(C_q + (int64_t) r0 * N + c0) =
                            (uint16_t) q0 | ((uint16_t) q1 << 8);
                    }
                }
            }
            if (r1 < M) {
                if (t == 0) C_s[(int64_t) r1 * nb_n + col_blk] = e1;
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int c0 = n_warp_base + ni * 8 + t * 2;
                    if (c0 + 1 < N) {
                        const uint8_t q0 = (e1 == 0) ? 0u : quant_e4m3_fast(v1[ni * 2 + 0] * is1);
                        const uint8_t q1 = (e1 == 0) ? 0u : quant_e4m3_fast(v1[ni * 2 + 1] * is1);
                        *reinterpret_cast<uint16_t*>(C_q + (int64_t) r1 * N + c0) =
                            (uint16_t) q0 | ((uint16_t) q1 << 8);
                    }
                }
            }
        }
    } else {
        // Fused atomic scatter-add directly into c_routed_sum[tok, d] (zero y_f32 buffer / scatter launch).
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int r0 = m_base + wm + mi * 16 + gid;
            const int r1 = r0 + 8;
            const int tok0 = (r0 < M) ? __ldg(d_src_ids + row_off + r0) : 0;
            const float wt0 = (r0 < M) ? __ldg(d_src_wts + row_off + r0) : 0.0f;
            const int tok1 = (r1 < M) ? __ldg(d_src_ids + row_off + r1) : 0;
            const float wt1 = (r1 < M) ? __ldg(d_src_wts + row_off + r1) : 0.0f;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int c0 = n_warp_base + ni * 8 + t * 2;
                if (c0 + 1 < N) {
                    if (r0 < M) {
                        atomicAdd(C_routed_sum + (int64_t) tok0 * ldc + c0, acc[mi][ni][0] * wt0);
                        atomicAdd(C_routed_sum + (int64_t) tok0 * ldc + c0 + 1, acc[mi][ni][1] * wt0);
                    }
                    if (r1 < M) {
                        atomicAdd(C_routed_sum + (int64_t) tok1 * ldc + c0, acc[mi][ni][2] * wt1);
                        atomicAdd(C_routed_sum + (int64_t) tok1 * ldc + c0 + 1, acc[mi][ni][3] * wt1);
                    }
                } else if (c0 < N) {
                    if (r0 < M) atomicAdd(C_routed_sum + (int64_t) tok0 * ldc + c0, acc[mi][ni][0] * wt0);
                    if (r1 < M) atomicAdd(C_routed_sum + (int64_t) tok1 * ldc + c0, acc[mi][ni][2] * wt1);
                }
            }
        }
    }
#endif
}

__global__ void __launch_bounds__(256)
k_add_wide_write_batched(float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2,
                         const float* __restrict__ a, const float* __restrict__ b,
                         int64_t n, float ret0, float ret1, float ret2,
                         float w0, float w1, float w2) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = a[i] + b[i];
    s0[i] = fmaf(ret0, s0[i], w0 * u);
    s1[i] = fmaf(ret1, s1[i], w1 * u);
    s2[i] = fmaf(ret2, s2[i], w2 * u);
}

}  // namespace

bool nc_moe_grouped_mlp_sm89(const NcMoeGroupMeta& meta,
                             const float* c_latent, float* c_routed_sum,
                             int lh, int eh,
                             uint8_t* x_q, uint8_t* x_s,
                             uint8_t* mid_q, uint8_t* mid_s,
                             std::string& err, void* stream) {
    if (meta.num_experts <= 0 || meta.total_rows <= 0 || meta.total_m_tiles <= 0) return true;
    if (!sm89_capable() || (lh & 31) != 0 || (eh & 31) != 0) {
        err = "NEMOCHONK: nc_moe_grouped_mlp_sm89 requires sm_89+, lh%32==0, eh%32==0";
        return false;
    }
    if (!nc_gather_mxfp8_quant_act_ue8m0(c_latent, meta.d_src_ids, meta.total_rows, lh, true,
                                         x_q, x_s, err, stream)) {
        return false;
    }
    dim3 g1((unsigned) ((eh + 63) / 64), (unsigned) meta.total_m_tiles);
    k_mxfp4_mxfp8_gemm_grouped_sm89<true><<<g1, 256, 0, to_stream(stream)>>>(
        x_q, x_s, meta.d_w1_low, meta.d_w1_sc,
        meta.d_row_off, meta.d_row_cnt, meta.d_tile_off, meta.num_experts,
        nullptr, nullptr, meta.w1_chunks, meta.w1_groups,
        eh, lh, nullptr, 0, mid_q, mid_s);
    if (!check_cuda("moe_grouped_w1_sm89", err)) return false;

    if (meta.d_tile_order != nullptr && meta.num_bins > 1) {
        const unsigned gx = (unsigned) ((lh + 63) / 64);
        for (int b = 0; b < meta.num_bins; ++b) {
            if (meta.bin_cnt[b] <= 0) continue;
            dim3 g2(gx, (unsigned) meta.bin_cnt[b]);
            k_mxfp4_mxfp8_gemm_grouped_sm89<false><<<g2, 256, 0, to_stream(stream)>>>(
                mid_q, mid_s, meta.d_w2_low, meta.d_w2_sc,
                meta.d_row_off, meta.d_row_cnt, meta.d_tile_off, meta.num_experts,
                meta.d_src_ids, meta.d_src_wts, meta.w2_chunks, meta.w2_groups,
                lh, eh, c_routed_sum, lh, nullptr, nullptr,
                meta.d_tile_order + meta.bin_off[b]);
            if (!check_cuda("moe_grouped_w2_l2tiled_sm89", err)) return false;
        }
        return true;
    }
    dim3 g2((unsigned) ((lh + 63) / 64), (unsigned) meta.total_m_tiles);
    k_mxfp4_mxfp8_gemm_grouped_sm89<false><<<g2, 256, 0, to_stream(stream)>>>(
        mid_q, mid_s, meta.d_w2_low, meta.d_w2_sc,
        meta.d_row_off, meta.d_row_cnt, meta.d_tile_off, meta.num_experts,
        meta.d_src_ids, meta.d_src_wts, meta.w2_chunks, meta.w2_groups,
        lh, eh, c_routed_sum, lh, nullptr, nullptr);
    return check_cuda("moe_grouped_w2_sm89", err);
}

bool nc_add_wide_write_batched(float* s0, float* s1, float* s2,
                               const float* a, const float* b, int h, int m,
                               float ret0, float ret1, float ret2,
                               float w0, float w1, float w2,
                               std::string& err, void* stream) {
    const int64_t n = (int64_t) h * (int64_t) m;
    if (n <= 0) return true;
    k_add_wide_write_batched<<<(int) ((n + 255) / 256), 256, 0, to_stream(stream)>>>(
        s0, s1, s2, a, b, n, ret0, ret1, ret2, w0, w1, w2);
    return check_cuda("add_wide_write_batched", err);
}

// ============================================================================
// NC-3: M=1 Decode GPU Optimizations (Track A, 100% lossless)
// ============================================================================

namespace {

__global__ void k_moe_router_topk_mapped(const float* __restrict__ logits, const float* __restrict__ biases,
                                         int num_experts, int top_k, float routed_scale,
                                         int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                                         int32_t* __restrict__ mapped_ids, float* __restrict__ mapped_weights,
                                         uint32_t* __restrict__ mapped_seq, uint32_t seq_val) {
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
            const float w = s_scores[out_ids[j]] * inv;
            out_weights[j] = w;
            if (mapped_ids) mapped_ids[j] = out_ids[j];
            if (mapped_weights) mapped_weights[j] = w;
        }
        for (int j = picked; j < top_k; ++j) {
            out_ids[j] = 0;
            out_weights[j] = 0.0f;
            if (mapped_ids) mapped_ids[j] = 0;
            if (mapped_weights) mapped_weights[j] = 0.0f;
        }
        if (mapped_seq != nullptr) {
            __threadfence_system();
            *mapped_seq = seq_val;
        }
    }
}

__global__ void __launch_bounds__(256)
k_clamped_relu2_mxfp8_quant_warp(const float* __restrict__ x, int nb, int bf16_clamp,
                                 uint8_t* __restrict__ qbytes, uint8_t* __restrict__ scales) {
    const int warp_global = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    if (warp_global >= nb) return;
    const int lane = (int) threadIdx.x & 31;
    const float raw = x[warp_global * 32 + lane];
    float clamped = 16.0f * tanhf(raw / 16.0f);
    if (bf16_clamp) clamped = bf16_round(clamped);
    const float r = fmaxf(clamped, 0.0f);
    const float xv = r * r;
    float amax = fabsf(xv);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const uint8_t e = e8m0_from_amax(amax, 0.0f);
    if (lane == 0) scales[warp_global] = e;
    const float scale = e8m0_to_f32(e);
    float q = xv / scale;
    if (q > 448.0f) q = 448.0f;
    if (q < -448.0f) q = -448.0f;
    qbytes[warp_global * 32 + lane] = f32_to_e4m3(q);
}

// Fused L2-norm(q) + L2-norm(k) + GDP decay/beta gates (1 warp per q/k row, final warp handles gates).
__global__ void __launch_bounds__(128)
k_gdp_l2norm_gates(const float* __restrict__ qc, const float* __restrict__ kc,
                   const float* __restrict__ decay, const float* __restrict__ beta_logits,
                   const uint16_t* __restrict__ dt_bias, const uint16_t* __restrict__ A_log,
                   int heads, int H, int qk, float qscale, float eps,
                   float* __restrict__ gqn_out, float* __restrict__ gkn_out,
                   float* __restrict__ gg_out, float* __restrict__ gbeta_out) {
    const int warp_g = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int k_rows = heads * H;
    const int total_norm = heads + k_rows;
    if (warp_g < total_norm) {
        const bool is_q = (warp_g < heads);
        const int r = is_q ? warp_g : (warp_g - heads);
        const float* xr = (is_q ? qc : kc) + (size_t) r * qk;
        float* orow = (is_q ? gqn_out : gkn_out) + (size_t) r * qk;
        const float sc = is_q ? qscale : 1.0f;
        float s = 0.0f;
        for (int d = lane; d < qk; d += 32) {
            const float v = xr[d];
            s = fmaf(v, v, s);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const float inv = rsqrtf(s + eps) * sc;
        for (int d = lane; d < qk; d += 32) {
            orow[d] = xr[d] * inv;
        }
    } else if (warp_g == total_norm) {
        const int n_gates = heads + k_rows;
        for (int i = lane; i < n_gates; i += 32) {
            if (i < heads) {
                const float z = decay[i] + bf16_bits_to_f32(dt_bias[i]);
                const float sp = z > 20.0f ? z : log1pf(expf(z));
                gg_out[i] = -expf(bf16_bits_to_f32(A_log[i])) * sp;
            } else {
                gbeta_out[i - heads] = sigmoidf_(beta_logits[i - heads]);
            }
        }
    }
}

struct Pal12BlkOff {
    int o1;
    int o2;
    int o3;
    int o4;
    int o5;
};

// Fused 6-way M=1 pal12_opt GEMV sharing input vector x in SMEM (4 rows/CTA, 128 threads).
// Phase 3A.7: the block -> projection map is passed as five scalar offsets (bo.o1..bo.o5). The old
// `int off[7]` was dynamically indexed by m, so nvcc materialised it as a 28-byte local array
// (7 st.local, 1 ld.local): STACK:32 + 4 STL + 1 LDL per thread on every CTA. The weight loop below is
// the same 2x-unrolled software-pipelined load pattern as k_bf16_gemv_pal12_opt, and per-lane k order /
// FMA order / shuffle reduction are identical to the previous fused kernel, so every y[row] is
// bit-identical to it (same result as the standalone pal12_opt kernel per projection).
__global__ void __launch_bounds__(128)
k_bf16_gemv_pal12_fused6(const float* __restrict__ x,
                         NcPal12Proj6 p,
                         Pal12BlkOff bo) {
    __shared__ uint32_t s_pal32[16];
    __shared__ float s_x[4096];
    const int tid = (int) threadIdx.x;
    const int in_dim = p.in_dim;
    const bool use_smem_x = (in_dim <= 4096 && (in_dim & 3) == 0);
    if (use_smem_x) {
        const int v4 = in_dim >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(x);
        float4* dst4 = reinterpret_cast<float4*>(s_x);
        for (int i = tid; i < v4; i += 128) dst4[i] = __ldg(src4 + i);
    }
    const int bx = (int) blockIdx.x;
    int m;
    int local_blk;
    if (bx < bo.o1) {
        m = 0;
        local_blk = bx;
    } else if (bx < bo.o2) {
        m = 1;
        local_blk = bx - bo.o1;
    } else if (bx < bo.o3) {
        m = 2;
        local_blk = bx - bo.o2;
    } else if (bx < bo.o4) {
        m = 3;
        local_blk = bx - bo.o3;
    } else if (bx < bo.o5) {
        m = 4;
        local_blk = bx - bo.o4;
    } else {
        m = 5;
        local_blk = bx - bo.o5;
    }
    if (tid < 16) s_pal32[tid] = p.w[m].pal32[tid];
    __syncthreads();

    const NcPal12Dev W = p.w[m];
    float* y = p.y[m];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = local_blk * 4 + warp_id;
    if (row >= W.out) return;

    const int64_t row_off = (int64_t) row * in_dim;
    const uint8_t* sm_row = W.sm + row_off;
    const uint8_t* e4_row = W.e4 + (row_off >> 1);
    const float* xsrc = use_smem_x ? s_x : x;

    float acc = 0.0f;
    int k = lane * 16;
    for (; k + 527 < in_dim; k += 1024) {
        const uint4 sm16_0 = nc_ld_cs_v4(sm_row + k);
        const uint2 ew8_0 = nc_ld_cs_v2(e4_row + (k >> 1));
        const uint4 sm16_1 = nc_ld_cs_v4(sm_row + k + 512);
        const uint2 ew8_1 = nc_ld_cs_v2(e4_row + ((k + 512) >> 1));
        const float4 x00 = *reinterpret_cast<const float4*>(xsrc + k);
        const float4 x01 = *reinterpret_cast<const float4*>(xsrc + k + 4);
        const float4 x02 = *reinterpret_cast<const float4*>(xsrc + k + 8);
        const float4 x03 = *reinterpret_cast<const float4*>(xsrc + k + 12);
        acc = pal12_dot8(make_uint2(sm16_0.x, sm16_0.y), ew8_0.x, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k, x00, x01, acc);
        acc = pal12_dot8(make_uint2(sm16_0.z, sm16_0.w), ew8_0.y, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k + 8, x02, x03, acc);
        const float4 x10 = *reinterpret_cast<const float4*>(xsrc + k + 512);
        const float4 x11 = *reinterpret_cast<const float4*>(xsrc + k + 516);
        const float4 x12 = *reinterpret_cast<const float4*>(xsrc + k + 520);
        const float4 x13 = *reinterpret_cast<const float4*>(xsrc + k + 524);
        acc = pal12_dot8(make_uint2(sm16_1.x, sm16_1.y), ew8_1.x, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k + 512, x10, x11, acc);
        acc = pal12_dot8(make_uint2(sm16_1.z, sm16_1.w), ew8_1.y, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k + 520, x12, x13, acc);
    }
    for (; k + 15 < in_dim; k += 512) {
        const uint4 sm16 = nc_ld_cs_v4(sm_row + k);
        const uint2 ew8 = nc_ld_cs_v2(e4_row + (k >> 1));
        const float4 x0 = *reinterpret_cast<const float4*>(xsrc + k);
        const float4 x1 = *reinterpret_cast<const float4*>(xsrc + k + 4);
        const float4 x2 = *reinterpret_cast<const float4*>(xsrc + k + 8);
        const float4 x3 = *reinterpret_cast<const float4*>(xsrc + k + 12);
        acc = pal12_dot8(make_uint2(sm16.x, sm16.y), ew8.x, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k, x0, x1, acc);
        acc = pal12_dot8(make_uint2(sm16.z, sm16.w), ew8.y, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, k + 8, x2, x3, acc);
    }
    for (int kt = k; kt < in_dim; kt += 8) {
        if (kt + 7 < in_dim) {
            const uint2 smv = nc_ld_cs_v2(sm_row + kt);
            const uint32_t ew = __ldg(reinterpret_cast<const uint32_t*>(e4_row + (kt >> 1)));
            const float4 x0 = *reinterpret_cast<const float4*>(xsrc + kt);
            const float4 x1 = *reinterpret_cast<const float4*>(xsrc + kt + 4);
            acc = pal12_dot8(smv, ew, s_pal32, W.esc_off, W.esc_col, W.esc_exp, row, kt, x0, x1, acc);
        }
        break;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) y[row] = acc;
}

// Phase 3A.7: normal-range FP16 __hfma2 block-dot helpers for the MXFP4 Col4 grouped M=1 kernel (sm_80 path).
// Streaming 16-bit / 8-bit loads for the per-row Col4 layout: row r of a chunk is 8 x 16-bit quads at 32-byte
// stride; quad t holds elements 4t..4t+3 (low nibble = first element).
__device__ __forceinline__ uint32_t nc_ld_cs_u16(const void* p) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return (uint32_t) v;
}

__device__ __forceinline__ uint8_t nc_ld_cs_u8(const void* p) {
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t) v;
}

// E2M1 pair -> normal-range FP16 half2 [0, 0.5, 1, 1.5, 2, 3, 4, 6] with sign, exact for all 16 codes.
// Same branchless prmt.b32 table as qsa_decode_attn.cu's e2m1x2_to_f16x2_fast: the low byte of every normal
// FP16 value is 0x00, so the high-byte table {00,38,3C,3E,40,42,44,46} is selected by the 3-bit magnitude k,
// and the two sign bits are OR'd into bits 15/31.  No FP16 subnormal is ever produced (k=1 -> 0.5 is normal),
// so the whole 32-element MXFP4 block dot runs in normal-range FP16 __hfma2.
// Sign mask in 2 ops: u8 * 0x01001000 = (u8 << 12) + (u8 << 24) with no carry between the halves; bit 15 is
// then u8 bit 3 (code 0 sign) and bit 31 is u8 bit 7 (code 1 sign), so `& 0x80008000` extracts both.
// (verified equal to ((u8 & 8) << 12) | ((u8 & 0x80) << 24) for all 256 byte values)
__device__ __forceinline__ __half2 nc_e2m1x2_to_half2_norm(uint32_t u8) {
    const uint32_t sel = ((u8 & 0x07u) << 4) | ((u8 & 0x70u) << 8);
    uint32_t h = __byte_perm(0x3E3C3800u, 0x46444240u, sel);
    h |= (u8 * 0x01001000u) & 0x80008000u;
    return nc_u32_to_half2(h);
}

// One 32-element MXFP4 block dot in normal-range FP16 __hfma2.
//   wp      -> the 8 x 16-bit E2M1 quads of one strip row inside one 256-byte chunk (quad t at wp + 32*t)
//   eb      -> E8M0 block scale for this 32-element block
//   xa..xd  -> the 32 input values of the block as 16 half2, already rounded to FP16 by the caller (64 B)
// Two half2 accumulators (4 FP16 lanes, 8 products each) keep the half2 round-off small.  The block dot is
// converted to FP32 once and only then multiplied by the E8M0 scale (no FP16 pre-scaling, so there is no
// subnormal/underflow edge case on small activations).
__device__ __forceinline__ float nc_mxfp4_block_dot_fp16(const uint8_t* wp, uint8_t eb, const uint4& xa,
                                                         const uint4& xb, const uint4& xc, const uint4& xd) {
    const uint32_t xw[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                             xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
    __half2 hacc[2] = {__float2half2_rn(0.0f), __float2half2_rn(0.0f)};
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const uint32_t p = nc_ld_cs_u16(wp + t * 32);
        const __half2 w01 = nc_e2m1x2_to_half2_norm(p & 0xFFu);
        const __half2 w23 = nc_e2m1x2_to_half2_norm((p >> 8) & 0xFFu);
        const int ai = t & 1;
        hacc[ai] = __hfma2(w01, nc_u32_to_half2(xw[2 * t]), hacc[ai]);
        hacc[ai] = __hfma2(w23, nc_u32_to_half2(xw[2 * t + 1]), hacc[ai]);
    }
    const float2 d0 = __half22float2(hacc[0]);
    const float2 d1 = __half22float2(hacc[1]);
    return e8m0_to_f32(eb) * (d0.x + d0.y + d1.x + d1.y);
}

// Phase 3A.5: 128-bit streaming Col4Interleaved MXFP4 core (512 B/warp coalesced, 8 rows/thread, FP16 bit-trick).
// Phase 3A.7: FP16_DOT=true is the sm_80 normal-range FP16 __hfma2 block-dot path: each lane owns ONE strip row
// and walks 32-element blocks (8 x 16-bit E2M1 quads at 32-byte stride); the block dot is accumulated in half2,
// converted to FP32 once per block and multiplied by the E8M0 scale there.  x for the chunk pair is staged as
// half2 in shared memory (all 16 rows of a chunk share it).  FP16_DOT=false is the legacy FP32 kernel verbatim
// (default on sm_89; also selected on sm_80 by SLENDER_NC_SM80_FP16=0).
template <bool DO_RELU2, bool FP16_DOT>
__device__ __forceinline__ void mxfp4_col4_v4_body(
    const uint8_t* __restrict__ rec, int k_idx, int top_k, float wt,
    int64_t base_off, int64_t sc_off, int64_t chunks, int64_t groups,
    int rows, int cols,
    const float* __restrict__ x_in,
    float* __restrict__ expert_act_buf,
    float* __restrict__ expert_out_buf,
    int32_t* __restrict__ done_cnt,
    float* __restrict__ routed_sum) {
    __shared__ float smem_acc[4][16];
    __shared__ __align__(16) uint32_t s_xh[4][32];  // FP16_DOT: 2 chunks x 16 half2 per warp
    __shared__ int s_is_last;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t s = (int64_t) blockIdx.x;

    const uint8_t* low = rec + base_off + s * chunks * 256;
    const uint8_t* sc_base = rec + base_off + sc_off + s * groups * 16;
    const float* x_k = DO_RELU2 ? x_in : (x_in + (size_t) k_idx * cols);

    if constexpr (FP16_DOT) {
        // Phase 3A.7 sm_80 path.  Lane map: srow = lane & 15 is the strip row, c_half = lane >> 4 picks chunk
        // ch / ch+1 of the warp's chunk pair; warp w covers pairs {w*2 + 8*i, w*2 + 1 + 8*i} so every chunk is
        // covered once and x (64 floats per pair) is loaded coalesced once and staged as half2 in shared memory.
        const int srow = lane & 15;
        const int c_half = lane >> 4;
        float acc = 0.0f;
        for (int64_t ch = (int64_t) warp * 2; ch + 1 < chunks; ch += 8) {
            const float2 xv = __ldg(reinterpret_cast<const float2*>(x_k + ch * 32 + lane * 2));
            const __half2 xh2 = __floats2half2_rn(xv.x, xv.y);
            s_xh[warp][lane] = *reinterpret_cast<const uint32_t*>(&xh2);
            __syncwarp();
            const int64_t c = ch + c_half;
            const uint4* xp = reinterpret_cast<const uint4*>(&s_xh[warp][c_half * 16]);
            acc += nc_mxfp4_block_dot_fp16(low + c * 256 + srow * 2, nc_ld_cs_u8(sc_base + c * 16 + srow),
                                           xp[0], xp[1], xp[2], xp[3]);
            __syncwarp();
        }
        // Odd chunk count: the single leftover chunk (ch == chunks-1) is handled by the c_half==0 lanes.
        int64_t ch_tail = (int64_t) warp * 2;
        while (ch_tail + 1 < chunks) ch_tail += 8;
        if (ch_tail < chunks) {
            if (lane < 16) {
                const float2 xv = __ldg(reinterpret_cast<const float2*>(x_k + ch_tail * 32 + lane * 2));
                const __half2 xh2 = __floats2half2_rn(xv.x, xv.y);
                s_xh[warp][lane] = *reinterpret_cast<const uint32_t*>(&xh2);
            }
            __syncwarp();
            if (c_half == 0) {
                const uint4* xp = reinterpret_cast<const uint4*>(&s_xh[warp][0]);
                acc += nc_mxfp4_block_dot_fp16(low + ch_tail * 256 + srow * 2,
                                               nc_ld_cs_u8(sc_base + ch_tail * 16 + srow),
                                               xp[0], xp[1], xp[2], xp[3]);
            }
            __syncwarp();
        }
        // Combine the two chunk-parity half-sums of the same row (lanes l and l+16) in FP32, then hand the 16
        // strip-row sums to the shared epilogue (same smem_acc layout as the legacy path).
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
        if (c_half == 0) smem_acc[warp][srow] = acc;
    } else {
        const int c_sub = lane >> 4;
        const int tile = (lane >> 1) & 7;
        const int ri_half = lane & 1;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t ch = warp * 2 + c_sub;
    for (; ch + 8 < chunks; ch += 16) {
        const uint4 v0 = nc_ld_cs_v4(low + ch * 256 + tile * 32 + ri_half * 16);
        const uint4 v1 = nc_ld_cs_v4(low + (ch + 8) * 256 + tile * 32 + ri_half * 16);
        const uint2 s0 = nc_ld_cs_v2(sc_base + ch * 16 + ri_half * 8);
        const uint2 s1 = nc_ld_cs_v2(sc_base + (ch + 8) * 16 + ri_half * 8);
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_k + ch * 32 + tile * 4));
        const float4 x1 = __ldg(reinterpret_cast<const float4*>(x_k + (ch + 8) * 32 + tile * 4));
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t w1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t sb0[2] = {s0.x, s0.y};
        const uint32_t sb1[2] = {s1.x, s1.y};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t p0 = (r & 1) ? (w0[r >> 1] >> 16) : (w0[r >> 1] & 0xFFFFu);
            const uint32_t p1 = (r & 1) ? (w1[r >> 1] >> 16) : (w1[r >> 1] & 0xFFFFu);
            const float2 a0 = nc_e2m1x2_to_f32_s14(p0 & 0xFFu);
            const float2 b0 = nc_e2m1x2_to_f32_s14(p0 >> 8);
            const float2 a1 = nc_e2m1x2_to_f32_s14(p1 & 0xFFu);
            const float2 b1 = nc_e2m1x2_to_f32_s14(p1 >> 8);
            const float sc0 = nc_e8m0_to_f32_mul14((uint8_t) ((sb0[r >> 2] >> ((r & 3) * 8)) & 0xFFu));
            const float sc1 = nc_e8m0_to_f32_mul14((uint8_t) ((sb1[r >> 2] >> ((r & 3) * 8)) & 0xFFu));
            const float d0 = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(b0.x, x0.z, b0.y * x0.w)));
            const float d1 = fmaf(a1.x, x1.x, fmaf(a1.y, x1.y, fmaf(b1.x, x1.z, b1.y * x1.w)));
            acc[r] = fmaf(sc0, d0, fmaf(sc1, d1, acc[r]));
        }
    }
    for (; ch < chunks; ch += 8) {
        const uint4 v0 = nc_ld_cs_v4(low + ch * 256 + tile * 32 + ri_half * 16);
        const uint2 s0 = nc_ld_cs_v2(sc_base + ch * 16 + ri_half * 8);
        const float4 x0 = __ldg(reinterpret_cast<const float4*>(x_k + ch * 32 + tile * 4));
        const uint32_t w0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t sb0[2] = {s0.x, s0.y};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t p0 = (r & 1) ? (w0[r >> 1] >> 16) : (w0[r >> 1] & 0xFFFFu);
            const float2 a0 = nc_e2m1x2_to_f32_s14(p0 & 0xFFu);
            const float2 b0 = nc_e2m1x2_to_f32_s14(p0 >> 8);
            const float sc0 = nc_e8m0_to_f32_mul14((uint8_t) ((sb0[r >> 2] >> ((r & 3) * 8)) & 0xFFu));
            const float d0 = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(b0.x, x0.z, b0.y * x0.w)));
            acc[r] = fmaf(sc0, d0, acc[r]);
        }
    }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off >= 2; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
            if (lane < 2) smem_acc[warp][lane * 8 + r] = v;
        }
    }
    __syncthreads();
    const int row = (int) s * 16 + tid;
    if constexpr (DO_RELU2) {
        if (tid < 16 && row < rows) {
            float sum = smem_acc[0][tid] + smem_acc[1][tid] + smem_acc[2][tid] + smem_acc[3][tid];
            float clamped = 16.0f * tanhf(sum / 16.0f);
            clamped = bf16_round(clamped);
            const float r = fmaxf(clamped, 0.0f);
            expert_act_buf[(size_t) k_idx * rows + row] = r * r;
        }
    } else {
        if (tid < 16 && row < rows) {
            float sum = smem_acc[0][tid] + smem_acc[1][tid] + smem_acc[2][tid] + smem_acc[3][tid];
            expert_out_buf[(size_t) k_idx * rows + row] = sum * wt;
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(&done_cnt[s], 1);
            const bool last = (prev == top_k - 1);
            s_is_last = last ? 1 : 0;
            if (last) atomicExch(&done_cnt[s], 0);
        }
        __syncthreads();
        if (s_is_last && tid < 16 && row < rows) {
            float tot = 0.0f;
            for (int ki = 0; ki < top_k; ++ki) {
                tot += __ldcg(&expert_out_buf[(size_t) ki * rows + row]);
            }
            routed_sum[row] = tot;
        }
    }
}

template <bool FP16_DOT>
__global__ void __launch_bounds__(128)
k_mxfp4_grouped_m1_w1_relu2(NcMoeM1Batch b,
                            const float* __restrict__ latent,
                            float* __restrict__ expert_act_buf) {
    const int k_idx = (int) blockIdx.y;
    mxfp4_col4_v4_body<true, FP16_DOT>(b.rec[k_idx], k_idx, b.top_k, 1.0f,
                             b.w1_low_off, b.w1_sc_off, b.w1_chunks, b.w1_groups,
                             b.hidden_dim, b.latent_dim,
                             latent, expert_act_buf, nullptr, nullptr, nullptr);
}

template <bool FP16_DOT>
__global__ void __launch_bounds__(128)
k_mxfp4_grouped_m1_w2_reduce(NcMoeM1Batch b,
                             const float* __restrict__ expert_act_buf,
                             float* __restrict__ expert_out_buf,
                             int32_t* __restrict__ done_cnt,
                             float* __restrict__ routed_sum) {
    const int k_idx = (int) blockIdx.y;
    mxfp4_col4_v4_body<false, FP16_DOT>(b.rec[k_idx] + b.w2_base_off, k_idx, b.top_k, b.wt[k_idx],
                              b.w2_low_off, b.w2_sc_off, b.w2_chunks, b.w2_groups,
                              b.latent_dim, b.hidden_dim,
                              expert_act_buf, nullptr, expert_out_buf, done_cnt, routed_sum);
}

template <bool FP16_DOT>
__global__ void __launch_bounds__(128)
k_mxfp4_grouped_m1_indexed_w1_relu2(const uint8_t* __restrict__ vram_base, int64_t rec_bytes,
                                    int moe_block, int num_experts,
                                    const int32_t* __restrict__ d_ids, int top_k,
                                    int64_t w1_low_off, int64_t w1_sc_off, int64_t w1_chunks, int64_t w1_groups,
                                    int hidden_dim, int latent_dim,
                                    const float* __restrict__ latent,
                                    float* __restrict__ expert_act_buf) {
    const int k_idx = (int) blockIdx.y;
    const int64_t key = (int64_t) moe_block * num_experts + (int64_t) __ldg(d_ids + k_idx);
    mxfp4_col4_v4_body<true, FP16_DOT>(vram_base + key * rec_bytes, k_idx, top_k, 1.0f,
                             w1_low_off, w1_sc_off, w1_chunks, w1_groups,
                             hidden_dim, latent_dim,
                             latent, expert_act_buf, nullptr, nullptr, nullptr);
}

template <bool FP16_DOT>
__global__ void __launch_bounds__(128)
k_mxfp4_grouped_m1_indexed_w2_reduce(const uint8_t* __restrict__ vram_base, int64_t rec_bytes,
                                     int moe_block, int num_experts,
                                     const int32_t* __restrict__ d_ids, const float* __restrict__ d_wts, int top_k,
                                     int64_t w2_base_off, int64_t w2_low_off, int64_t w2_sc_off,
                                     int64_t w2_chunks, int64_t w2_groups,
                                     int latent_dim, int hidden_dim,
                                     const float* __restrict__ expert_act_buf,
                                     float* __restrict__ expert_out_buf,
                                     int32_t* __restrict__ done_cnt,
                                     float* __restrict__ routed_sum) {
    const int k_idx = (int) blockIdx.y;
    const int64_t key = (int64_t) moe_block * num_experts + (int64_t) __ldg(d_ids + k_idx);
    const float wt = __ldg(d_wts + k_idx);
    mxfp4_col4_v4_body<false, FP16_DOT>(vram_base + key * rec_bytes + w2_base_off, k_idx, top_k, wt,
                              w2_low_off, w2_sc_off, w2_chunks, w2_groups,
                              latent_dim, hidden_dim,
                              expert_act_buf, nullptr, expert_out_buf, done_cnt, routed_sum);
}

// ============================================================================
// Phase 3B.5b: GPU d=+1 lookahead — ONE launch per MoE layer, replacing the host-side 36 KB stream D2H + CPU BF16
// GEMV + serial top-k that stalled the CUDA submit thread in Phase 3B.5a.
//   Phase 1: h_sc = RMSNorm_w(f0*S0 + f1*S1 + f2*S2) in shared memory (same expression/order as k_moe_router_fused,
//            so gate dots see the same h_sc bits the real router would).
//   Phase 2: one warp per expert row (8 warps/CTA), same lane mapping / 2x unroll / FMA order / shfl-down reduction
//            as the fused router gate GEMV; score = sigmoid(dot) + bias in double, rounded once (same arithmetic form
//            as the CPU reference nc_lookahead_topk_bf16).
//   Phase 3: ticket over the E expert rows; the warp finishing the last row runs the deterministic top-(K+1) scan on
//            lane 0 with the CPU reference's insertion rule (ascending expert id, strict '>', lower id wins ties).
//            Writes out_ids[0..K-1], out_scores[0..K-1] and the rank-(K+1) score at out_scores[K], then a system fence
//            so the mapped-pinned outputs are host-visible; ticket self-resets for graph replay.
// ============================================================================
__global__ void __launch_bounds__(256, 3)
k_lookahead_topk_gpu(const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
                     float f0, float f1, float f2, const uint16_t* __restrict__ norm_w, int H, float eps,
                     const uint16_t* __restrict__ gate_w, const float* __restrict__ biases, int num_experts,
                     int top_k, int32_t* __restrict__ out_ids, float* __restrict__ out_scores,
                     float* __restrict__ score_scratch, uint32_t* __restrict__ ticket) {
    extern __shared__ float la_smem[];
    __shared__ float s_red[256];
    float* s_x = la_smem;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // ---- Phase 1: wide-read RMSNorm -> s_x (bit-identical to k_moe_router_fused / k_wide_read_rmsnorm) ----
    {
        float part = 0.0f;
        #pragma unroll 4
        for (int i = tid; i < H; i += 256) {
            const float v = f0 * s0[i] + f1 * s1[i] + f2 * s2[i];
            s_x[i] = v;
            part += v * v;
        }
        s_red[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        const float mean = s_red[0] / (float) H;
        const float inv = rsqrtf(mean + eps);
        #pragma unroll 4
        for (int i = tid; i < H; i += 256) s_x[i] = s_x[i] * inv * bf16_bits_to_f32(norm_w[i]);
        __syncthreads();
    }
    // ---- Phase 2: one warp per expert row ----
    const int row = (int) blockIdx.x * 8 + warp;
    const bool active = row < num_experts;
    if (active) {
        const uint16_t* wrow = gate_w + (size_t) row * (size_t) H;
        float acc = 0.0f;
        int k = lane * 8;
        for (; k + 256 < H; k += 512) {
            const uint4 w0 = nc_ld_cs_v4(wrow + k);
            const uint4 w1 = nc_ld_cs_v4(wrow + k + 256);
            const float4 x00 = *reinterpret_cast<const float4*>(s_x + k);
            const float4 x01 = *reinterpret_cast<const float4*>(s_x + k + 4);
            const float4 x10 = *reinterpret_cast<const float4*>(s_x + k + 256);
            const float4 x11 = *reinterpret_cast<const float4*>(s_x + k + 260);
            acc = fmaf(__uint_as_float((w0.x & 0xFFFFu) << 16), x00.x, acc);
            acc = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), x00.y, acc);
            acc = fmaf(__uint_as_float((w0.y & 0xFFFFu) << 16), x00.z, acc);
            acc = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), x00.w, acc);
            acc = fmaf(__uint_as_float((w0.z & 0xFFFFu) << 16), x01.x, acc);
            acc = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), x01.y, acc);
            acc = fmaf(__uint_as_float((w0.w & 0xFFFFu) << 16), x01.z, acc);
            acc = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), x01.w, acc);
            acc = fmaf(__uint_as_float((w1.x & 0xFFFFu) << 16), x10.x, acc);
            acc = fmaf(__uint_as_float(w1.x & 0xFFFF0000u), x10.y, acc);
            acc = fmaf(__uint_as_float((w1.y & 0xFFFFu) << 16), x10.z, acc);
            acc = fmaf(__uint_as_float(w1.y & 0xFFFF0000u), x10.w, acc);
            acc = fmaf(__uint_as_float((w1.z & 0xFFFFu) << 16), x11.x, acc);
            acc = fmaf(__uint_as_float(w1.z & 0xFFFF0000u), x11.y, acc);
            acc = fmaf(__uint_as_float((w1.w & 0xFFFFu) << 16), x11.z, acc);
            acc = fmaf(__uint_as_float(w1.w & 0xFFFF0000u), x11.w, acc);
        }
        for (; k < H; k += 256) {
            const uint4 w8 = nc_ld_cs_v4(wrow + k);
            const float4 x0 = *reinterpret_cast<const float4*>(s_x + k);
            const float4 x1 = *reinterpret_cast<const float4*>(s_x + k + 4);
            acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
            acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
            acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
            acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            // Same arithmetic form as the CPU reference: sigmoid + bias in double, rounded once to float.
            const float sc = (float) (1.0 / (1.0 + exp(-(double) acc)) + (double) biases[row]);
            score_scratch[row] = sc;
        }
    }
    // ---- Phase 3: last expert row runs the deterministic top-(K+1) selection ----
    if (!active) return;
    uint32_t old = 0u;
    if (lane == 0) {
        __threadfence();
        old = atomicAdd(ticket, 1u);
    }
    old = __shfl_sync(0xFFFFFFFFu, old, 0);
    if (old != (uint32_t) (num_experts - 1)) return;
    if (lane == 0) {
        *ticket = 0u;
        __threadfence();
        const int K = top_k;
        const int kp = (num_experts > K) ? (K + 1) : num_experts;
        float best[65];
        int bid[65];
        int n = 0;
        for (int e = 0; e < num_experts; ++e) {
            const float s = __ldcg(score_scratch + e);
            if (n == kp && !(s > best[kp - 1])) continue;
            int pos = (n < kp) ? n : kp - 1;
            if (n < kp) ++n;
            while (pos > 0 && s > best[pos - 1]) {
                best[pos] = best[pos - 1];
                bid[pos] = bid[pos - 1];
                --pos;
            }
            best[pos] = s;
            bid[pos] = e;
        }
        for (int i = 0; i < K; ++i) {
            if (i < n) {
                out_ids[i] = bid[i];
                out_scores[i] = best[i];
            } else {
                out_ids[i] = 0;
                out_scores[i] = 0.0f;
            }
        }
        out_scores[K] = (n > K) ? best[K] : 0.0f;
        __threadfence_system();
    }
}

// ============================================================================
// Phase 3A.7: Fused MoE router — ONE launch per layer (replaces four: wide_read_rmsnorm, gate, top-k, down).
//   Phase 1: wide-read RMSNorm S0/S1/S2 -> h_sc in shared memory.  Bit-identical to k_wide_read_rmsnorm
//            (same i=tid;i+=256 loop, same f0*s0+f1*s1+f2*s2 contraction, same 256-thread s[] tree, same
//            out*inv*w expression).  Every CTA computes its own copy from L2 instead of one CTA hiding all
//            of the DRAM latency behind a 12-round serial load loop.
//   Phase 2: one warp per output row, 8 warps/CTA: gate rows [0,E) -> router_logits, down rows [E,E+LD) ->
//            latent.  The GEMV body is the exact lane mapping, 2x unroll, FMA order and shfl-down reduction
//            of k_bf16_gemv_warp_vec8<false>; x comes from shared s_x (same float values) => gate logits and
//            latent are bit-identical to the two nc_linear launches.  Grid = ceil((E+LD)/8) = 160 CTAs for
//            E=512, LD=768 => one wave on 60 SMs at 3 CTAs/SM (launch_bounds), no wave-quantization tail.
//   Phase 3: the warp that finishes the last gate row (atomic ticket over the E gate rows; release fence
//            after the row store, acquire fence before reading logits) runs the top-k in one warp: lane L
//            owns the contiguous expert chunk [L*chunk, (L+1)*chunk), keys live in shared (transposed, no
//            bank conflicts), each pick is a local scan + shfl-down max tree with leftmost tie-break
//            `(ck>bk)||(ck==bk&&ci<bi)` (strict '>' for NaN: a NaN never beats a finite key).  Rank order ==
//            pick order; weights are score*inv with wsum accumulated in pick order and
//            score = 1/(1+expf(-logit)) recomputed with the identical expression; mapped outputs use the same
//            __threadfence_system() + seq store.  The warp finishes while the down rows are still streaming,
//            so the top-k is hidden behind the down GEMV.
//   The ticket counter self-resets in the last gate warp before the top-k (zeroed once at engine open), so
//   the launch is CUDA-graph-capture/replay safe: no host sync, no allocation, fixed arguments.
// ============================================================================
__global__ void __launch_bounds__(256, 3)
k_moe_router_fused(const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
                   float f0, float f1, float f2, const uint16_t* __restrict__ norm_w, int H, float eps,
                   const uint16_t* __restrict__ gate_w, const uint16_t* __restrict__ down_w,
                   int num_experts, int latent_dim,
                   const float* __restrict__ biases, int top_k, float routed_scale,
                   float* __restrict__ logits, float* __restrict__ latent_out,
                   int32_t* __restrict__ out_ids, float* __restrict__ out_weights,
                   int32_t* __restrict__ mapped_ids, float* __restrict__ mapped_weights,
                   uint32_t* __restrict__ mapped_seq, uint32_t seq_val,
                   uint32_t* __restrict__ gate_done, uint32_t* __restrict__ seq_counter) {
    extern __shared__ float4 smem_v4[];
    __shared__ float s_red[256];
    __shared__ __align__(16) int32_t s_sel[64];
    __shared__ __align__(16) float s_sc[64];
    float* smem = reinterpret_cast<float*>(smem_v4);
    float* s_x = smem;                        // H floats: h_sc
    float* s_keys = smem + H;                 // E floats: key[i] for expert i (index-natural)
    float* s_scores = s_keys + num_experts;   // E floats: sigmoid(logit[i]); reused as used[] in the NaN path
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    // ---- Phase 1: wide-read RMSNorm -> s_x (bit-exact to k_wide_read_rmsnorm) ----
    {
        float part = 0.0f;
        // #pragma unroll 4 only interleaves independent loads; the serial `part += v*v` order (i ascending)
        // and every FP operation are unchanged, so s_x stays bit-identical to k_wide_read_rmsnorm.
        #pragma unroll 4
        for (int i = tid; i < H; i += 256) {
            const float v = f0 * s0[i] + f1 * s1[i] + f2 * s2[i];
            s_x[i] = v;
            part += v * v;
        }
        s_red[tid] = part;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) s_red[tid] += s_red[tid + off];
            __syncthreads();
        }
        const float mean = s_red[0] / (float) H;
        const float inv = rsqrtf(mean + eps);
        #pragma unroll 4
        for (int i = tid; i < H; i += 256) {
            s_x[i] = s_x[i] * inv * bf16_bits_to_f32(norm_w[i]);
        }
        __syncthreads();
    }

    // ---- Phase 2: one warp per output row ----
    const int row = (int) blockIdx.x * 8 + warp;
    const int E = num_experts;
    const int LD = latent_dim;
    const bool is_gate = (row < E);
    const bool is_down = (row >= E) && (row < E + LD);
    if (is_gate || is_down) {
        const uint16_t* W = is_gate ? gate_w : down_w;
        const int o = is_gate ? row : (row - E);
        const uint16_t* wrow = W + (size_t) o * (size_t) H;
        float acc = 0.0f;
        int k = lane * 8;
        for (; k + 256 < H; k += 512) {
            const uint4 w0 = nc_ld_cs_v4(wrow + k);
            const uint4 w1 = nc_ld_cs_v4(wrow + k + 256);
            const float4 x00 = *reinterpret_cast<const float4*>(s_x + k);
            const float4 x01 = *reinterpret_cast<const float4*>(s_x + k + 4);
            const float4 x10 = *reinterpret_cast<const float4*>(s_x + k + 256);
            const float4 x11 = *reinterpret_cast<const float4*>(s_x + k + 260);
            acc = fmaf(__uint_as_float((w0.x & 0xFFFFu) << 16), x00.x, acc);
            acc = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), x00.y, acc);
            acc = fmaf(__uint_as_float((w0.y & 0xFFFFu) << 16), x00.z, acc);
            acc = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), x00.w, acc);
            acc = fmaf(__uint_as_float((w0.z & 0xFFFFu) << 16), x01.x, acc);
            acc = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), x01.y, acc);
            acc = fmaf(__uint_as_float((w0.w & 0xFFFFu) << 16), x01.z, acc);
            acc = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), x01.w, acc);
            acc = fmaf(__uint_as_float((w1.x & 0xFFFFu) << 16), x10.x, acc);
            acc = fmaf(__uint_as_float(w1.x & 0xFFFF0000u), x10.y, acc);
            acc = fmaf(__uint_as_float((w1.y & 0xFFFFu) << 16), x10.z, acc);
            acc = fmaf(__uint_as_float(w1.y & 0xFFFF0000u), x10.w, acc);
            acc = fmaf(__uint_as_float((w1.z & 0xFFFFu) << 16), x11.x, acc);
            acc = fmaf(__uint_as_float(w1.z & 0xFFFF0000u), x11.y, acc);
            acc = fmaf(__uint_as_float((w1.w & 0xFFFFu) << 16), x11.z, acc);
            acc = fmaf(__uint_as_float(w1.w & 0xFFFF0000u), x11.w, acc);
        }
        for (; k < H; k += 256) {
            const uint4 w8 = nc_ld_cs_v4(wrow + k);
            const float4 x0 = *reinterpret_cast<const float4*>(s_x + k);
            const float4 x1 = *reinterpret_cast<const float4*>(s_x + k + 4);
            acc = fmaf(__uint_as_float((w8.x & 0xFFFFu) << 16), x0.x, acc);
            acc = fmaf(__uint_as_float(w8.x & 0xFFFF0000u), x0.y, acc);
            acc = fmaf(__uint_as_float((w8.y & 0xFFFFu) << 16), x0.z, acc);
            acc = fmaf(__uint_as_float(w8.y & 0xFFFF0000u), x0.w, acc);
            acc = fmaf(__uint_as_float((w8.z & 0xFFFFu) << 16), x1.x, acc);
            acc = fmaf(__uint_as_float(w8.z & 0xFFFF0000u), x1.y, acc);
            acc = fmaf(__uint_as_float((w8.w & 0xFFFFu) << 16), x1.z, acc);
            acc = fmaf(__uint_as_float(w8.w & 0xFFFF0000u), x1.w, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if (lane == 0) {
            if (is_gate) logits[o] = acc;
            else latent_out[o] = acc;
        }
    }

    // ---- Phase 3: the warp that completes the last gate row runs the top-k ----
    if (!is_gate) return;
    uint32_t old = 0u;
    if (lane == 0) {
        __threadfence();  // publish this row's logit at device scope before ticketing
        old = atomicAdd(gate_done, 1u);
    }
    old = __shfl_sync(0xFFFFFFFFu, old, 0);
    if (old != (uint32_t) (E - 1)) return;
    if (lane == 0) *gate_done = 0u;  // all E tickets taken; reset for the next launch
    __threadfence();                 // acquire: order the logit reads after the ticket

    // Top-k over E keys in one warp.  Lane L owns the strided experts i = L + 32*t; with that ownership
    // s_keys[i] / s_scores[i] are index-natural, so the logit/bias loads are coalesced and the NaN slow
    // path can replay the old thread-0 scan over s_keys[0..E-1] verbatim.
    const int chunk = (E + 31) >> 5;
    bool any_nan = false;
    #pragma unroll 4
    for (int j = 0; j < chunk; ++j) {
        const int i = lane + 32 * j;
        if (i < E) {
            const float lg = __ldcg(logits + i);
            const float sc = 1.0f / (1.0f + expf(-lg));
            const float key = sc + biases[i];
            s_scores[i] = sc;
            s_keys[i] = key;
            if (isnan(key)) any_nan = true;
        }
    }
    __syncwarp();
    const bool has_nan = __any_sync(0xFFFFFFFFu, any_nan) != 0;
    int picked = 0;
    if (!has_nan) {
        // ---- Fast path (all keys finite; production): strict '>' local scan + leftmost tie-break reduce.
        // Per pick: 10x fewer instructions than the general comparator (no NaN tests, no ballot/f_idx), and
        // two shfls + one compare/select per reduction round.
        uint32_t used = 0u;
        for (int j = 0; j < top_k; ++j) {
            int bi = -1;
            float bk = 0.0f;
            #pragma unroll 4
            for (int t = 0; t < chunk; ++t) {
                const int i = lane + 32 * t;
                if (i < E && (used & (1u << t)) == 0u) {
                    const float kv = s_keys[i];
                    if (bi < 0 || kv > bk) { bk = kv; bi = i; }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ok = __shfl_down_sync(0xFFFFFFFFu, bk, off);
                const int oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (oi >= 0 && (bi < 0 || ok > bk || (ok == bk && oi < bi))) { bk = ok; bi = oi; }
            }
            bi = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (bi < 0) break;
            if (lane == 0) s_sel[j] = bi;
            if (lane == (bi & 31)) used |= (1u << (bi >> 5));
            ++picked;
        }
    } else {
        // ---- Slow exact path (a key is NaN): the old thread-0 serial loop, strict '>' and lowest index
        // wins; only lane 0 scans.  s_scores is dead here and reused as the E-byte used[] array.
        if (lane == 0) {
            uint8_t* usedb = reinterpret_cast<uint8_t*>(s_scores);
            for (int i = 0; i < E; ++i) usedb[i] = 0;
            for (int j = 0; j < top_k; ++j) {
                int best = -1;
                float bestv = 0.0f;
                for (int i = 0; i < E; ++i) {
                    if (usedb[i]) continue;
                    const float v = s_keys[i];
                    if (best < 0 || v > bestv) { best = i; bestv = v; }
                }
                if (best < 0) break;
                usedb[best] = 1;
                s_sel[j] = best;
                ++picked;
            }
        }
    }
    picked = __shfl_sync(0xFFFFFFFFu, picked, 0);
    if (lane == 0) {
        // Weights: score * (routed_scale / sum of picked scores in pick order).  Fast path reads the scores
        // stored in the score pass (same full-path arithmetic as the old kernel); the NaN path recomputes
        // them from the logits with the identical expression because it reused the region as used[].
        float wsum = 0.0f;
        for (int j = 0; j < picked; ++j) {
            const int id = s_sel[j];
            const float sc = has_nan ? (1.0f / (1.0f + expf(-__ldcg(logits + id)))) : s_scores[id];
            s_sc[j] = sc;
            wsum += sc;
        }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int j = 0; j < picked; ++j) {
            const int id = s_sel[j];
            const float w = s_sc[j] * inv;
            out_ids[j] = id;
            out_weights[j] = w;
            if (mapped_ids != nullptr) mapped_ids[j] = id;
            if (mapped_weights != nullptr) mapped_weights[j] = w;
        }
        for (int j = picked; j < top_k; ++j) {
            out_ids[j] = 0;
            out_weights[j] = 0.0f;
            if (mapped_ids != nullptr) mapped_ids[j] = 0;
            if (mapped_weights != nullptr) mapped_weights[j] = 0.0f;
        }
        if (mapped_seq != nullptr) {
            __threadfence_system();
            // 3B.5b: with a device counter the published value is generated on the GPU, so a captured graph replay
            // publishes a fresh sequence number without any host-written kernel argument.
            if (seq_counter != nullptr) *mapped_seq = ++(*seq_counter);
            else *mapped_seq = seq_val;
        }
    }
}

}  // namespace

bool nc_moe_router_topk_mapped(const float* logits, const float* biases, int num_experts, int top_k, float routed_scale,
                               int32_t* out_ids, float* out_weights,
                               int32_t* mapped_ids, float* mapped_weights, uint32_t* mapped_seq, uint32_t seq_val,
                               std::string& err, void* stream) {
    if (num_experts <= 0 || top_k <= 0) return true;
    const size_t smem_bytes = (size_t) num_experts * (2 * sizeof(float) + sizeof(int32_t));
    const int threads = (num_experts >= 256) ? 256 : 128;
    k_moe_router_topk_mapped<<<1, threads, smem_bytes, to_stream(stream)>>>(
        logits, biases, num_experts, top_k, routed_scale, out_ids, out_weights,
        mapped_ids, mapped_weights, mapped_seq, seq_val);
    return check_cuda("moe_router_topk_mapped", err);
}

bool nc_moe_router_fused_ok(int hidden_dim, int num_experts, int latent_dim, int top_k) {
    if (hidden_dim <= 0 || (hidden_dim & 7) != 0) return false;
    if (num_experts < 1 || num_experts > 1024) return false;
    if (latent_dim < 1 || top_k < 1 || top_k > 64) return false;
    const int chunk = (num_experts + 31) >> 5;
    // Dynamic shared: H (h_sc) + E (keys) + 32*chunk (scores; transposed top-k scratch was replaced by
    // index-natural E-float regions) floats; cap at 5120 floats = 20 KB so 2-3 CTAs/SM stay resident.
    return (long long) hidden_dim + (long long) num_experts + 32LL * (long long) chunk <= 5120LL;
}

bool nc_moe_router_fused(const float* s0, const float* s1, const float* s2,
                         float f0, float f1, float f2, const uint16_t* norm_w, int hidden_dim, float eps,
                         const uint16_t* gate_w, const uint16_t* down_w, int num_experts, int latent_dim,
                         const float* biases, int top_k, float routed_scale,
                         float* logits, float* latent_out,
                         int32_t* out_ids, float* out_weights,
                         int32_t* mapped_ids, float* mapped_weights, uint32_t* mapped_seq, uint32_t seq_val,
                         uint32_t* gate_done, std::string& err, void* stream, uint32_t* seq_counter) {
    if (num_experts <= 0 || top_k <= 0) return true;
    if (!nc_moe_router_fused_ok(hidden_dim, num_experts, latent_dim, top_k)) {
        err = "NEMOCHONK: fused router: shape not eligible";
        return false;
    }
    if (s0 == nullptr || s1 == nullptr || s2 == nullptr || norm_w == nullptr || gate_w == nullptr ||
        down_w == nullptr || biases == nullptr || logits == nullptr || latent_out == nullptr ||
        out_ids == nullptr || out_weights == nullptr || gate_done == nullptr) {
        err = "NEMOCHONK: fused router: null argument";
        return false;
    }
    const int rows = num_experts + latent_dim;
    const int blocks = (rows + 7) >> 3;  // 8 warps/CTA, 1 warp per output row
    const int chunk = (num_experts + 31) >> 5;
    // s_x[H] + s_keys[E] + s_scores[32*chunk] floats (see k_moe_router_fused).
    const size_t smem_bytes = (size_t) (hidden_dim + num_experts + 32 * chunk) * sizeof(float);
    k_moe_router_fused<<<blocks, 256, smem_bytes, to_stream(stream)>>>(
        s0, s1, s2, f0, f1, f2, norm_w, hidden_dim, eps,
        gate_w, down_w, num_experts, latent_dim,
        biases, top_k, routed_scale, logits, latent_out,
        out_ids, out_weights, mapped_ids, mapped_weights, mapped_seq, seq_val, gate_done, seq_counter);
    return check_cuda("moe_router_fused", err);
}

bool nc_lookahead_topk_gpu(const float* s0, const float* s1, const float* s2,
                           float f0, float f1, float f2, const uint16_t* norm_w, int hidden_dim, float eps,
                           const uint16_t* gate_w, const float* biases, int num_experts, int top_k,
                           int32_t* out_ids, float* out_scores, float* score_scratch, uint32_t* ticket,
                           std::string& err, void* stream) {
    if (num_experts <= 0 || top_k <= 0) return true;
    if (!nc_moe_router_fused_ok(hidden_dim, num_experts, 1, top_k)) {
        err = "NEMOCHONK: lookahead: shape not eligible";
        return false;
    }
    if (s0 == nullptr || s1 == nullptr || s2 == nullptr || norm_w == nullptr || gate_w == nullptr ||
        biases == nullptr || out_ids == nullptr || out_scores == nullptr || score_scratch == nullptr ||
        ticket == nullptr) {
        err = "NEMOCHONK: lookahead: null argument";
        return false;
    }
    const int blocks = (num_experts + 7) >> 3;  // 8 warps/CTA, 1 warp per expert row
    const size_t smem_bytes = (size_t) hidden_dim * sizeof(float);
    k_lookahead_topk_gpu<<<blocks, 256, smem_bytes, to_stream(stream)>>>(
        s0, s1, s2, f0, f1, f2, norm_w, hidden_dim, eps, gate_w, biases, num_experts, top_k,
        out_ids, out_scores, score_scratch, ticket);
    return check_cuda("lookahead_topk_gpu", err);
}

int nc_lookahead_gate_select(const int32_t* ids, const float* scores, int k, float min_score, float margin,
                             int32_t* out_ids, int max_out) {
    if (ids == nullptr || scores == nullptr || out_ids == nullptr || k <= 0 || max_out <= 0) return 0;
    const float top1 = scores[0];
    int n = 0;
    for (int i = 0; i < k && n < max_out; ++i) {
        if (min_score > 0.0f && !(scores[i] >= min_score)) continue;
        if (margin > 0.0f && (top1 - scores[i]) > margin) continue;
        out_ids[n++] = ids[i];
    }
    return n;
}

bool nc_clamped_relu2_mxfp8_quant(const float* x, int n, bool bf16_clamp, uint8_t* qbytes, uint8_t* scales,
                                  std::string& err, void* stream) {
    if (n <= 0) return true;
    if ((n & 31) != 0) {
        err = "NEMOCHONK clamped_relu2_mxfp8_quant: n must be a multiple of 32";
        return false;
    }
    const int nb = n >> 5;
    const int blocks = (nb + 7) / 8;
    k_clamped_relu2_mxfp8_quant_warp<<<blocks, 256, 0, to_stream(stream)>>>(
        x, nb, bf16_clamp ? 1 : 0, qbytes, scales);
    return check_cuda("clamped_relu2_mxfp8_quant", err);
}

bool nc_gdp_l2norm_gates(const float* qc, const float* kc, const float* decay, const float* beta_logits,
                         const uint16_t* dt_bias, const uint16_t* A_log,
                         int heads, int H, int qk, float qscale, float eps,
                         float* gqn_out, float* gkn_out, float* gg_out, float* gbeta_out,
                         std::string& err, void* stream) {
    const int total_warps = heads + heads * H + 1;
    const int blocks = (total_warps + 3) / 4;
    k_gdp_l2norm_gates<<<blocks, 128, 0, to_stream(stream)>>>(
        qc, kc, decay, beta_logits, dt_bias, A_log, heads, H, qk, qscale, eps,
        gqn_out, gkn_out, gg_out, gbeta_out);
    return check_cuda("gdp_l2norm_gates", err);
}

bool nc_linear_pal12_fused6(const float* x, const NcPal12Proj6& p, std::string& err, void* stream) {
    int off[7] = {0, 0, 0, 0, 0, 0, 0};
    for (int m = 0; m < 6; ++m) {
        if (!p.w[m].valid() || p.y[m] == nullptr || p.w[m].out <= 0 || (p.in_dim % 16) != 0) {
            err = "NEMOCHONK linear_pal12_fused6: invalid projection";
            return false;
        }
        off[m + 1] = off[m] + (p.w[m].out + 3) / 4;
    }
    if (off[6] <= 0) return true;
    Pal12BlkOff bo{};
    bo.o1 = off[1];
    bo.o2 = off[2];
    bo.o3 = off[3];
    bo.o4 = off[4];
    bo.o5 = off[5];
    k_bf16_gemv_pal12_fused6<<<off[6], 128, 0, to_stream(stream)>>>(x, p, bo);
    return check_cuda("linear_pal12_fused6", err);
}

bool nc_moe_grouped_m1(const NcMoeM1Batch& b, const float* latent,
                       float* expert_act_buf, float* expert_out_buf, int32_t* done_cnt,
                       float* routed_sum, std::string& err, void* stream) {
    if (b.top_k <= 0) return true;
    if (b.top_k > kNcMoeM1MaxK || (b.latent_dim & 3) != 0 || (b.hidden_dim & 3) != 0) {
        err = "NEMOCHONK moe_grouped_m1: invalid shape or top_k";
        return false;
    }
    // Phase 3A.7: normal-range FP16 __hfma2 block-dot kernels on sm_80 (or when SLENDER_NC_SM80_FP16=1 forces
    // them); sm_89+ keeps the legacy FP32 kernel by default.
    const bool fp16_dot = nc_sm80_fp16_mode() != 0;
    dim3 g1((unsigned) b.w1_strips, (unsigned) b.top_k);
    if (fp16_dot) {
        k_mxfp4_grouped_m1_w1_relu2<true><<<g1, 128, 0, to_stream(stream)>>>(b, latent, expert_act_buf);
    } else {
        k_mxfp4_grouped_m1_w1_relu2<false><<<g1, 128, 0, to_stream(stream)>>>(b, latent, expert_act_buf);
    }
    if (!check_cuda("moe_grouped_m1_w1_relu2", err)) return false;
    dim3 g2((unsigned) b.w2_strips, (unsigned) b.top_k);
    if (fp16_dot) {
        k_mxfp4_grouped_m1_w2_reduce<true><<<g2, 128, 0, to_stream(stream)>>>(
            b, expert_act_buf, expert_out_buf, done_cnt, routed_sum);
    } else {
        k_mxfp4_grouped_m1_w2_reduce<false><<<g2, 128, 0, to_stream(stream)>>>(
            b, expert_act_buf, expert_out_buf, done_cnt, routed_sum);
    }
    return check_cuda("moe_grouped_m1_w2_reduce", err);
}

bool nc_moe_grouped_m1_indexed(const uint8_t* vram_base, int64_t rec_bytes,
                               int moe_block, int num_experts,
                               const int32_t* d_ids, const float* d_wts, int top_k,
                               int latent_dim, int hidden_dim,
                               int64_t w1_low_off, int64_t w1_sc_off, int64_t w1_chunks, int64_t w1_groups, int64_t w1_strips,
                               int64_t w2_base_off, int64_t w2_low_off, int64_t w2_sc_off, int64_t w2_chunks, int64_t w2_groups, int64_t w2_strips,
                               const float* latent, float* expert_act_buf, float* expert_out_buf,
                               int32_t* done_cnt, float* routed_sum,
                               std::string& err, void* stream) {
    if (top_k <= 0) return true;
    if (vram_base == nullptr || top_k > kNcMoeM1MaxK || (latent_dim & 3) != 0 || (hidden_dim & 3) != 0) {
        err = "NEMOCHONK moe_grouped_m1_indexed: invalid args";
        return false;
    }
    // Phase 3A.7: normal-range FP16 __hfma2 block-dot kernels on sm_80 (or when SLENDER_NC_SM80_FP16=1 forces
    // them); sm_89+ keeps the legacy FP32 kernel by default.
    const bool fp16_dot = nc_sm80_fp16_mode() != 0;
    dim3 g1((unsigned) w1_strips, (unsigned) top_k);
    if (fp16_dot) {
        k_mxfp4_grouped_m1_indexed_w1_relu2<true><<<g1, 128, 0, to_stream(stream)>>>(
            vram_base, rec_bytes, moe_block, num_experts, d_ids, top_k,
            w1_low_off, w1_sc_off, w1_chunks, w1_groups, hidden_dim, latent_dim,
            latent, expert_act_buf);
    } else {
        k_mxfp4_grouped_m1_indexed_w1_relu2<false><<<g1, 128, 0, to_stream(stream)>>>(
            vram_base, rec_bytes, moe_block, num_experts, d_ids, top_k,
            w1_low_off, w1_sc_off, w1_chunks, w1_groups, hidden_dim, latent_dim,
            latent, expert_act_buf);
    }
    if (!check_cuda("moe_grouped_m1_indexed_w1", err)) return false;
    dim3 g2((unsigned) w2_strips, (unsigned) top_k);
    if (fp16_dot) {
        k_mxfp4_grouped_m1_indexed_w2_reduce<true><<<g2, 128, 0, to_stream(stream)>>>(
            vram_base, rec_bytes, moe_block, num_experts, d_ids, d_wts, top_k,
            w2_base_off, w2_low_off, w2_sc_off, w2_chunks, w2_groups, latent_dim, hidden_dim,
            expert_act_buf, expert_out_buf, done_cnt, routed_sum);
    } else {
        k_mxfp4_grouped_m1_indexed_w2_reduce<false><<<g2, 128, 0, to_stream(stream)>>>(
            vram_base, rec_bytes, moe_block, num_experts, d_ids, d_wts, top_k,
            w2_base_off, w2_low_off, w2_sc_off, w2_chunks, w2_groups, latent_dim, hidden_dim,
            expert_act_buf, expert_out_buf, done_cnt, routed_sum);
    }
    return check_cuda("moe_grouped_m1_indexed_w2", err);
}

// ------------------------------------------------------------------------------------------------
// Phase 3A.6: Runtime SM count, sm_80 E4M3->FP16 bit-trick self-test, and device-pointer helpers
// ------------------------------------------------------------------------------------------------

int nc_sm_count() {
    static int cached = 0;
    if (cached > 0) return cached;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 60;
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        return 60;
    }
    cached = sms;
    return cached;
}

// Phase 3A.7: adaptive Split-K count for k_sparse_attn_mqa16_d256_split(_dev).
// The split kernel is latency-bound per key (SASS: 80 SHFL.BFLY + 32 MUFU.EX2 per key per thread, 2 warps/CTA,
// 16 serial head chains), so kernel time ~= chunk * T_key with chunk = ceil(active_keys / split_k); the
// reduce + scratch cost grows only linearly with split_k. Target chunk <= 32 keys: split_k =
// clamp(ceil(active_keys / 32), 1, 64), derived purely from the active key count min(seq_len, dsa_topk) --
// no SM-count floor. 2048 keys -> 64 splits (chunk 32), 1024 -> 32, 512 -> 16, 256 -> 8, 128 -> 4.
// Cap 64 bounds split scratch + reduce traffic.
int nc_m1_sp_split_k(int active_keys) {
    // Tuning override shared by forward_body and bench_gpu_ceilings: SLENDER_NC_M1_SP_SPLIT_K=1..128
    // forces the split count; unset/0 uses the adaptive formula (which caps at 64). Lets a card be
    // measured without a rebuild; forward_body sizes the split scratch for 128 splits.
    static int override_k = -2;
    if (override_k == -2) {
        override_k = 0;
        if (const char* e = std::getenv("SLENDER_NC_M1_SP_SPLIT_K")) {
            const int v = std::atoi(e);
            if (v >= 1 && v <= 128) override_k = v;
        }
    }
    if (override_k > 0) return override_k;
    if (active_keys <= 0) return 1;
    int k = (active_keys + 31) / 32;
    if (k < 1) k = 1;
    if (k > 64) k = 64;
    return k;
}

namespace {

__global__ void k_test_e4m3_sm8_trick(float* out_trick, float* out_ref) {
    const int i = threadIdx.x;  // 0..63 -> 4 bytes each = 256 codes
    const uint32_t b0 = (uint32_t) (i * 4 + 0);
    const uint32_t b1 = (uint32_t) (i * 4 + 1);
    const uint32_t b2 = (uint32_t) (i * 4 + 2);
    const uint32_t b3 = (uint32_t) (i * 4 + 3);
    const uint32_t w4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    float t0, t1, t2, t3;
    unpack_e4m3x4_sm8_s8(w4, t0, t1, t2, t3);
    out_trick[i * 4 + 0] = t0 * 256.0f;
    out_trick[i * 4 + 1] = t1 * 256.0f;
    out_trick[i * 4 + 2] = t2 * 256.0f;
    out_trick[i * 4 + 3] = t3 * 256.0f;

    out_ref[i * 4 + 0] = e4m3_to_f32((uint8_t) b0);
    out_ref[i * 4 + 1] = e4m3_to_f32((uint8_t) b1);
    out_ref[i * 4 + 2] = e4m3_to_f32((uint8_t) b2);
    out_ref[i * 4 + 3] = e4m3_to_f32((uint8_t) b3);
}

// Phase 3A.7: normal-range E2M1 -> FP16 half2 unpack self-test.  Thread i (0..255) decodes byte i, whose two
// nibbles are E2M1 codes (i & 15) and ((i >> 4) & 15); the reference is the kE2M1 table (all 16 codes).
__global__ void k_test_mxfp4_fp16_unpack(float* out_h, float* out_ref) {
    const int i = (int) threadIdx.x;
    const __half2 h = nc_e2m1x2_to_half2_norm((uint32_t) i);
    const float2 f = __half22float2(h);
    out_h[i * 2 + 0] = f.x;
    out_h[i * 2 + 1] = f.y;
    out_ref[i * 2 + 0] = kE2M1[i & 0x0F];
    out_ref[i * 2 + 1] = kE2M1[(i >> 4) & 0x0F];
}

__global__ void k_embed_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* out) {
    const int tok = *d_tok;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x)
        out[i] = bf16_bits_to_f32(table[(size_t) tok * hidden + i]);
}

__global__ void k_iota_i32_dev(int32_t* dst, const int32_t* d_pos, int max_n) {
    const int n = min(max_n, *d_pos + 1);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = i;
}

__global__ void k_kv_quant_store_dev(const float* kvec, const float* vvec, int head_dim, int kv_block,
                                     const int32_t* d_pos, uint8_t* k_cache, float* k_scales,
                                     uint8_t* v_cache, float* v_scales, int nblocks) {
    const int pos = *d_pos;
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

// Phase 3B.5c Task 3: device-position RAM-KV twin (writes the current row into mapped pinned host KV) with
// `__threadfence_system()` so the host gather sees it after the stream event.  Same arithmetic/bytes as the VRAM twin.
__global__ void k_kv_quant_store_dev_ram(const float* kvec, const float* vvec, int head_dim, int kv_block,
                                         const int32_t* d_pos, uint8_t* k_cache, float* k_scales, uint8_t* v_cache,
                                         float* v_scales, int nblocks) {
    const int pos = *d_pos;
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
    __threadfence_system();
}

__global__ void k_indexer_k_store_dev(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim,
                                      float ln_eps, const int32_t* d_pos, uint8_t* cache, float* scales) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int pos = *d_pos;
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

// Device-position twin of the vectorized scorer: n_positions = min(max_n, *d_pos+1) is read on the device, so a
// captured local graph covers every position inside the bucket.  Blocks past n_positions return early (uniform
// per CTA) exactly like the old dev warp kernel; rows that straddle n_positions are clamped for the K load and
// suppressed for the store so every lane of a warp still reaches the shfl_down tree.
template <int NCHUNK, bool ALL_VALID>
__device__ __forceinline__ void indexer_scores_vec_dev_body(const uint8_t* __restrict__ qbytes,
                                                            const float* __restrict__ wprime, int heads,
                                                            int idx_dim, const uint8_t* __restrict__ kcache,
                                                            const float* __restrict__ kscales,
                                                            const int32_t* __restrict__ d_pos, int max_n,
                                                            float* __restrict__ scores) {
    const int n_positions = min(max_n, *d_pos + 1);
    if (n_positions <= 0) return;
    if ((int) blockIdx.x * 16 >= n_positions) return;
    extern __shared__ float smem_f[];
    indexer_scores_vec_body<NCHUNK, ALL_VALID>(qbytes, wprime, heads, idx_dim, kcache, kscales, n_positions,
                                               scores, (int) blockIdx.x * 16, smem_f);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_dev(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                          int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                          const int32_t* __restrict__ d_pos, int max_n, float* __restrict__ scores) {
    indexer_scores_vec_dev_body<1, true>(qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_dev_lt(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                             int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                             const int32_t* __restrict__ d_pos, int max_n, float* __restrict__ scores) {
    indexer_scores_vec_dev_body<1, false>(qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_dev_x2(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                             int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                             const int32_t* __restrict__ d_pos, int max_n, float* __restrict__ scores) {
    indexer_scores_vec_dev_body<2, true>(qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
}

__global__ void __launch_bounds__(128)
k_indexer_scores_warp_dev_x2p(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime, int heads,
                              int idx_dim, const uint8_t* __restrict__ kcache, const float* __restrict__ kscales,
                              const int32_t* __restrict__ d_pos, int max_n, float* __restrict__ scores) {
    indexer_scores_vec_dev_body<2, false>(qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
}

// Scalar device-position fallback for geometries outside the vectorized kernel (idx_dim % 16 != 0, > 256, heads > 16):
// identical body/order to the host scalar k_indexer_scores so the dev and host paths stay bitwise equal.
__global__ void k_indexer_scores_scalar_dev(const uint8_t* __restrict__ qbytes, const float* __restrict__ wprime,
                                            int heads, int idx_dim, const uint8_t* __restrict__ kcache,
                                            const float* __restrict__ kscales, const int32_t* __restrict__ d_pos,
                                            int max_n, float* __restrict__ scores) {
    const int n_positions = min(max_n, *d_pos + 1);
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

__global__ void __launch_bounds__(512)
k_dsa_topk_radix_dev(const float* __restrict__ scores, const int32_t* __restrict__ d_pos, int max_k,
                     int32_t* __restrict__ out_ids) {
    dsa_topk_radix_body<true>(scores, 0, max_k, d_pos, out_ids);
}

__global__ void __launch_bounds__(64)
k_sparse_attn_mqa16_d256_split_dev(const float* __restrict__ q,
                                   const uint8_t* __restrict__ kcache,
                                   const float* __restrict__ kscales,
                                   const uint8_t* __restrict__ vcache,
                                   const float* __restrict__ vscales,
                                   const int32_t* __restrict__ selected,
                                   const int32_t* __restrict__ d_pos, int max_sel,
                                   int kv_block, float scale, int nblocks,
                                   int split_k, float* __restrict__ split_out) {
    const int sel_count = min(max_sel, *d_pos + 1);
    __shared__ float s_dot[16][2];
    const int tid = (int) threadIdx.x;
    const int sp = (int) blockIdx.x;
    const int d0 = tid * 4;
    const int blk = d0 / kv_block;
    const int chunk = (sel_count + split_k - 1) / split_k;
    const int i0 = sp * chunk;
    const int i1 = min(sel_count, i0 + chunk);
    if (i0 >= i1) {
        // Phase 3A.7: empty tail split (common at low positions with the fixed 64-split full-graph
        // capture). Write only the (m, l) sentinel so the reduce step skips this split (l <= 0).
        if (tid == 0) {
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                float* dst = split_out + ((size_t) h * split_k + sp) * 260;
                dst[256] = -INFINITY;
                dst[257] = 0.0f;
            }
        }
        return;
    }
    float4 qv[16];
    float4 acc[16];
    float m_max[16];
    float l_sum[16];
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        qv[h] = __ldg(reinterpret_cast<const float4*>(q + h * 256 + d0));
        acc[h] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m_max[h] = -INFINITY;
        l_sum[h] = 0.0f;
    }
    const int lane = tid & 31;
    const int half_id = tid >> 5;
    for (int i = i0; i < i1; ++i) {
        const int s = __ldg(selected + i);
        const uint32_t k4 = __ldg(reinterpret_cast<const uint32_t*>(kcache + (size_t) s * 256 + d0));
        const uint32_t v4 = __ldg(reinterpret_cast<const uint32_t*>(vcache + (size_t) s * 256 + d0));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
        const float ks = __ldg(kscales + (size_t) s * nblocks + blk);
        const float vs = __ldg(vscales + (size_t) s * nblocks + blk);
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        unpack_e4m3x4(k4, kf0, kf1, kf2, kf3);
        unpack_e4m3x4(v4, vf0, vf1, vf2, vf3);
#else
        const float ks = __ldg(kscales + (size_t) s * nblocks + blk) * 256.0f;
        const float vs = __ldg(vscales + (size_t) s * nblocks + blk) * 256.0f;
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        unpack_e4m3x4_sm8_s8(k4, kf0, kf1, kf2, kf3);
        unpack_e4m3x4_sm8_s8(v4, vf0, vf1, vf2, vf3);
#endif
        kf0 *= ks; kf1 *= ks; kf2 *= ks; kf3 *= ks;
        vf0 *= vs; vf1 *= vs; vf2 *= vs; vf3 *= vs;
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            float dot = fmaf(qv[h].x, kf0, fmaf(qv[h].y, kf1, fmaf(qv[h].z, kf2, qv[h].w * kf3)));
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            if (lane == 0) s_dot[h][half_id] = dot;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 16; ++h) {
            const float sc = (s_dot[h][0] + s_dot[h][1]) * scale;
            const float mn = fmaxf(m_max[h], sc);
            const float alpha = (m_max[h] == -INFINITY) ? 0.0f : expf(m_max[h] - mn);
            const float p = expf(sc - mn);
            l_sum[h] = l_sum[h] * alpha + p;
            m_max[h] = mn;
            acc[h].x = fmaf(p, vf0, acc[h].x * alpha);
            acc[h].y = fmaf(p, vf1, acc[h].y * alpha);
            acc[h].z = fmaf(p, vf2, acc[h].z * alpha);
            acc[h].w = fmaf(p, vf3, acc[h].w * alpha);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        float* dst = split_out + ((size_t) h * split_k + sp) * 260;
        *reinterpret_cast<float4*>(dst + d0) = acc[h];
        if (tid == 0) { dst[256] = m_max[h]; dst[257] = l_sum[h]; }
    }
}

__global__ void __launch_bounds__(256)
k_argmax_f32(const float* __restrict__ logits, int n, int32_t* __restrict__ d_argmax) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int tid = (int) threadIdx.x;
    float best = -INFINITY;
    int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = __ldg(logits + i);
        if (v > best || (v == best && i < bi)) {
            best = v;
            bi = i;
        }
    }
    s_val[tid] = best;
    s_idx[tid] = bi;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float ov = s_val[tid + off];
            const int32_t oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) *d_argmax = s_idx[0];
}

// ---- Phase 3A.7: fused decode-path elementwise helpers (bitwise-exact to the two-kernel sequences) ----

__global__ void k_embed_wide(const uint16_t* table, int hidden, int tok, float* h0, float* s0, float* s1,
                             float* s2) {
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = bf16_bits_to_f32(table[(size_t) tok * hidden + i]);
        h0[i] = v;
        s0[i] = v;
        s1[i] = v;
        s2[i] = v;
    }
}

__global__ void k_embed_wide_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* h0, float* s0,
                                 float* s1, float* s2) {
    const int tok = *d_tok;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        const float v = bf16_bits_to_f32(table[(size_t) tok * hidden + i]);
        h0[i] = v;
        s0[i] = v;
        s1[i] = v;
        s2[i] = v;
    }
}

// Fused k_wide_write + k_wide_read_rmsnorm (1 CTA, 256 threads). FP32 contraction order pinned with
// intrinsics to the sequence compiled in the standalone kernels:
//   s0 = fma(u, w0, ret0*s0); s1 = fma(u, w1, ret1*s1); s2 = fma(u, w2, ret2*s2);
//   v  = fma(f2, s2, fma(f0, s0, f1*s1)); out[i] = v; part = fma(v, v, part);
//   out[i] = (v * inv) * bf16(w[i]).
// The 256-thread shared-memory reduction tree and per-thread element order are identical to
// k_wide_read_rmsnorm, so the result is bit-identical to wide_write followed by wide_read_rmsnorm.
__global__ void __launch_bounds__(256)
k_wide_write_rmsnorm(float* __restrict__ s0, float* __restrict__ s1, float* __restrict__ s2,
                     const float* __restrict__ update, int n, float ret0, float ret1, float ret2,
                     float w0, float w1, float w2, float f0, float f1, float f2,
                     const uint16_t* __restrict__ w, float eps, float* __restrict__ out) {
    __shared__ float s[256];
    float part = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float u = update[i];
        const float ns0 = __fmaf_rn(u, w0, __fmul_rn(ret0, s0[i]));
        const float ns1 = __fmaf_rn(u, w1, __fmul_rn(ret1, s1[i]));
        const float ns2 = __fmaf_rn(u, w2, __fmul_rn(ret2, s2[i]));
        s0[i] = ns0;
        s1[i] = ns1;
        s2[i] = ns2;
        const float v = __fmaf_rn(f2, ns2, __fmaf_rn(f0, ns0, __fmul_rn(f1, ns1)));
        out[i] = v;
        part = __fmaf_rn(v, v, part);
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
        out[i] = __fmul_rn(__fmul_rn(out[i], inv), bf16_bits_to_f32(w[i]));
    }
}

// Fused copy + scale_add: dst[i] = fma(alpha, src1[i], src0[i]) == nc_copy(src0->dst) then
// nc_scale_add(dst, src1, alpha) (k_scale_add compiles to FFMA(alpha, src, dst)).
__global__ void k_copy_scale_add(float* __restrict__ dst, const float* __restrict__ src0,
                                 const float* __restrict__ src1, float alpha, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __fmaf_rn(alpha, src1[i], src0[i]);
}

}  // namespace

bool nc_test_e4m3_sm8_trick(int& tested, int& mismatches, std::string& err) {
    tested = 0;
    mismatches = 0;
    float* d_trick = nullptr;
    float* d_ref = nullptr;
    if (cudaMalloc(&d_trick, 256 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ref, 256 * sizeof(float)) != cudaSuccess) {
        if (d_trick) cudaFree(d_trick);
        if (d_ref) cudaFree(d_ref);
        err = "NEMOCHONK: cudaMalloc failed in nc_test_e4m3_sm8_trick";
        return false;
    }
    k_test_e4m3_sm8_trick<<<1, 64>>>(d_trick, d_ref);
    if (!check_cuda("test_e4m3_sm8_trick", err)) {
        cudaFree(d_trick);
        cudaFree(d_ref);
        return false;
    }
    float h_trick[256], h_ref[256];
    const cudaError_t c1 = cudaMemcpy(h_trick, d_trick, sizeof(h_trick), cudaMemcpyDeviceToHost);
    const cudaError_t c2 = cudaMemcpy(h_ref, d_ref, sizeof(h_ref), cudaMemcpyDeviceToHost);
    cudaFree(d_trick);
    cudaFree(d_ref);
    if (c1 != cudaSuccess || c2 != cudaSuccess) {
        err = "NEMOCHONK: cudaMemcpy failed in nc_test_e4m3_sm8_trick";
        return false;
    }
    for (int code = 0; code < 256; ++code) {
        if (code == 0x7F || code == 0xFF) continue;  // skip NaNs; verify all 254 finite codes
        ++tested;
        uint32_t bt = 0, br = 0;
        std::memcpy(&bt, &h_trick[code], 4);
        std::memcpy(&br, &h_ref[code], 4);
        if (bt != br) ++mismatches;
    }
    return true;
}

// Phase 3A.7: normal-range E2M1 -> FP16 half2 unpack self-test.  Every byte value is decoded (16 codes in each
// nibble position -> 16 codes x 32 occurrences) and compared bit-exactly against the kE2M1 table (incl. -0.0).
bool nc_test_mxfp4_fp16_unpack(int& tested, int& mismatches, std::string& err) {
    tested = 0;
    mismatches = 0;
    const int n = 256;
    float* d_h = nullptr;
    float* d_ref = nullptr;
    if (cudaMalloc(&d_h, (size_t) n * 2 * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_ref, (size_t) n * 2 * sizeof(float)) != cudaSuccess) {
        if (d_h) cudaFree(d_h);
        if (d_ref) cudaFree(d_ref);
        err = "NEMOCHONK: cudaMalloc failed in nc_test_mxfp4_fp16_unpack";
        return false;
    }
    k_test_mxfp4_fp16_unpack<<<1, 256>>>(d_h, d_ref);
    if (!check_cuda("test_mxfp4_fp16_unpack", err)) {
        cudaFree(d_h);
        cudaFree(d_ref);
        return false;
    }
    float h_h[512], h_ref[512];
    const cudaError_t c1 = cudaMemcpy(h_h, d_h, sizeof(h_h), cudaMemcpyDeviceToHost);
    const cudaError_t c2 = cudaMemcpy(h_ref, d_ref, sizeof(h_ref), cudaMemcpyDeviceToHost);
    cudaFree(d_h);
    cudaFree(d_ref);
    if (c1 != cudaSuccess || c2 != cudaSuccess) {
        err = "NEMOCHONK: cudaMemcpy failed in nc_test_mxfp4_fp16_unpack";
        return false;
    }
    tested = 16;
    for (int i = 0; i < n * 2; ++i) {
        uint32_t bh = 0, br = 0;
        std::memcpy(&bh, &h_h[i], 4);
        std::memcpy(&br, &h_ref[i], 4);
        if (bh != br) ++mismatches;
    }
    return true;
}

bool nc_embed_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* out, std::string& err, void* stream) {
    if (hidden <= 0) return true;
    k_embed_dev<<<1, 256, 0, to_stream(stream)>>>(table, hidden, d_tok, out);
    return check_cuda("embed_dev", err);
}

bool nc_iota_i32_dev(int32_t* dst, const int32_t* d_pos, int max_n, std::string& err, void* stream) {
    if (max_n <= 0) return true;
    k_iota_i32_dev<<<(max_n + 255) / 256, 256, 0, to_stream(stream)>>>(dst, d_pos, max_n);
    return check_cuda("iota_i32_dev", err);
}

bool nc_kv_quant_store_dev(const float* kvec, const float* vvec, int head_dim, int kv_block, const int32_t* d_pos,
                           uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales,
                           std::string& err, void* stream) {
    const int nblocks = head_dim / kv_block;
    k_kv_quant_store_dev<<<2 * nblocks, 1, 0, to_stream(stream)>>>(
        kvec, vvec, head_dim, kv_block, d_pos, k_cache, k_scales, v_cache, v_scales, nblocks);
    return check_cuda("kv_quant_store_dev", err);
}

bool nc_kv_quant_store_dev_ram(const float* kvec, const float* vvec, int head_dim, int kv_block, const int32_t* d_pos,
                               uint8_t* k_cache, float* k_scales, uint8_t* v_cache, float* v_scales, std::string& err,
                               void* stream) {
    const int nblocks = head_dim / kv_block;
    k_kv_quant_store_dev_ram<<<2 * nblocks, 1, 0, to_stream(stream)>>>(
        kvec, vvec, head_dim, kv_block, d_pos, k_cache, k_scales, v_cache, v_scales, nblocks);
    return check_cuda("kv_quant_store_dev_ram", err);
}

bool nc_ram_kv_publish_selected(const int32_t* selected, int n, int32_t* mapped_out, std::string& err, void* stream) {
    if (n <= 0 || selected == nullptr || mapped_out == nullptr) return true;
    k_ram_kv_publish_selected<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(selected, n, mapped_out);
    return check_cuda("ram_kv_publish_selected", err);
}

bool nc_indexer_k_store_dev(const float* kraw, const uint16_t* ln_w, const uint16_t* ln_b, int idx_dim, float ln_eps,
                            const int32_t* d_pos, uint8_t* cache, float* scales, std::string& err, void* stream) {
    k_indexer_k_store_dev<<<1, 1, 0, to_stream(stream)>>>(kraw, ln_w, ln_b, idx_dim, ln_eps, d_pos, cache, scales);
    return check_cuda("indexer_k_store_dev", err);
}

bool nc_indexer_scores_dev(const uint8_t* qbytes, const float* wprime, int heads, int idx_dim,
                           const uint8_t* kcache, const float* kscales, const int32_t* d_pos, int max_n,
                           float* scores, std::string& err, void* stream) {
    if (max_n <= 0) return true;
    // Same geometry guard and fallback as the host launcher so host-pos and dev-pos stay bitwise identical.
    if ((idx_dim & 15) == 0 && idx_dim > 0 && idx_dim <= 256 && heads <= 16) {
        const int wp_pad = (heads + 3) & ~3;
        const size_t smem = (size_t) (wp_pad + heads * idx_dim) * sizeof(float);
        const int grid = (max_n + 15) / 16;
        if (idx_dim <= 128) {
            if (idx_dim == 128)
                k_indexer_scores_warp_dev<<<grid, 128, smem, to_stream(stream)>>>(
                    qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
            else
                k_indexer_scores_warp_dev_lt<<<grid, 128, smem, to_stream(stream)>>>(
                    qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
            return check_cuda("indexer_scores_warp_dev", err);
        }
        if (idx_dim == 256)
            k_indexer_scores_warp_dev_x2<<<grid, 128, smem, to_stream(stream)>>>(
                qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
        else
            k_indexer_scores_warp_dev_x2p<<<grid, 128, smem, to_stream(stream)>>>(
                qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
        return check_cuda("indexer_scores_warp_dev_x2", err);
    }
    k_indexer_scores_scalar_dev<<<(max_n + 127) / 128, 128, 0, to_stream(stream)>>>(
        qbytes, wprime, heads, idx_dim, kcache, kscales, d_pos, max_n, scores);
    return check_cuda("indexer_scores_scalar_dev", err);
}

bool nc_dsa_topk_gpu_dev(const float* scores, const int32_t* d_pos, int max_k, int max_n, int32_t* out_ids,
                         std::string& err, void* stream) {
    if (max_k <= 0) return true;
    // Phase 3B.5c: same threshold as the host-position launcher; the decision is made on the bucket bound
    // (max_n), which is fixed per captured local graph, so the same node sequence replays at every position in
    // the bucket.  max_n > 65536 selects the exact 32-split mcta sequence; otherwise one single-CTA kernel.
    if (max_n > kNcM1TopkMctaMinN) return nc_topk_mcta_m1_dev_launch(scores, d_pos, max_k, max_n, out_ids, err, stream);
    k_dsa_topk_radix_dev<<<1, 512, 0, to_stream(stream)>>>(scores, d_pos, max_k, out_ids);
    return check_cuda("dsa_topk_gpu_dev", err);
}

bool nc_sparse_attn_dev(const float* q, const uint8_t* kcache, const float* kscales,
                        const uint8_t* vcache, const float* vscales, const int32_t* selected,
                        const int32_t* d_pos, int max_sel, int n_heads, int head_dim,
                        int kv_block, float scale, float* out, std::string& err, void* stream,
                        float* split_scratch, int split_k, int sel_count_hint) {
    const int nblocks = head_dim / kv_block;
    // 3B.5b: when the caller knows the active key count (`sel_count_hint` = min(dsa_topk, pos+1) at capture time),
    // mirror nc_sparse_attn's exact dispatch: split only for 16x256, kv_block%4==0 and active keys >= 128, with the
    // split count chosen from the same key count.  The generic device-position kernel is bit-identical to the
    // non-dev non-split kernel, and the split kernel/reduce match the non-dev split path for the same sel_count and
    // split_k, so a local graph replay is bitwise identical to the host-position decode path.
    const bool split_ok = sel_count_hint < 0 ? true : (sel_count_hint >= 128);
    if (n_heads == 16 && head_dim == 256 && split_scratch != nullptr && split_k > 1 && split_ok &&
        (kv_block % 4) == 0) {
        k_sparse_attn_mqa16_d256_split_dev<<<split_k, 64, 0, to_stream(stream)>>>(
            q, kcache, kscales, vcache, vscales, selected, d_pos, max_sel, kv_block, scale, nblocks,
            split_k, split_scratch);
        if (!check_cuda("sparse_attn_dev_split", err)) return false;
        k_sparse_attn_mqa16_d256_reduce<<<16, 64, 0, to_stream(stream)>>>(split_scratch, split_k, out);
        return check_cuda("sparse_attn_dev_reduce", err);
    }
    // Generic device-position sparse attention (arbitrary n_heads/head_dim, e.g. synth 2x32), or the low-position
    // non-split path (active keys < 128) that matches nc_sparse_attn's non-split kernel decision.
    if (max_sel <= 0 || n_heads <= 0 || head_dim <= 0) return true;
    const size_t smem = ((size_t) max_sel + 256) * sizeof(float);
    k_sparse_attn_dev_generic<<<n_heads, 256, smem, to_stream(stream)>>>(
        q, kcache, kscales, vcache, vscales, selected, d_pos, max_sel, n_heads, head_dim, kv_block, scale, nblocks,
        out);
    return check_cuda("sparse_attn_dev_generic", err);
}

bool nc_argmax_f32(const float* logits, int n, int32_t* d_argmax, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_argmax_f32<<<1, 256, 0, to_stream(stream)>>>(logits, n, d_argmax);
    return check_cuda("argmax_f32", err);
}

// ---- Phase 3A.7: fused decode-path elementwise helpers ----

bool nc_embed_wide(const uint16_t* table, int hidden, int tok, float* h0, float* s0, float* s1, float* s2,
                   std::string& err, void* stream) {
    if (hidden <= 0) return true;
    k_embed_wide<<<1, 256, 0, to_stream(stream)>>>(table, hidden, tok, h0, s0, s1, s2);
    return check_cuda("embed_wide", err);
}

bool nc_embed_wide_dev(const uint16_t* table, int hidden, const int32_t* d_tok, float* h0, float* s0, float* s1,
                       float* s2, std::string& err, void* stream) {
    if (hidden <= 0) return true;
    k_embed_wide_dev<<<1, 256, 0, to_stream(stream)>>>(table, hidden, d_tok, h0, s0, s1, s2);
    return check_cuda("embed_wide_dev", err);
}

bool nc_wide_write_rmsnorm(float* s0, float* s1, float* s2, const float* update, int n,
                           float ret0, float ret1, float ret2, float w0, float w1, float w2,
                           float f0, float f1, float f2, const uint16_t* weight, float eps,
                           float* out, std::string& err, void* stream) {
    if (n <= 0) return true;
    k_wide_write_rmsnorm<<<1, 256, 0, to_stream(stream)>>>(s0, s1, s2, update, n, ret0, ret1, ret2, w0, w1, w2,
                                                           f0, f1, f2, weight, eps, out);
    return check_cuda("wide_write_rmsnorm", err);
}

bool nc_copy_scale_add(float* dst, const float* src0, const float* src1, float alpha, int n, std::string& err,
                       void* stream) {
    if (n <= 0) return true;
    k_copy_scale_add<<<(n + 255) / 256, 256, 0, to_stream(stream)>>>(dst, src0, src1, alpha, n);
    return check_cuda("copy_scale_add", err);
}

}  // namespace slender::nemochonk

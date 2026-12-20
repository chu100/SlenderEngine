// src/vision/vision_kernels.cu - see src/vision/vision_kernels.cuh.
#include "vision_kernels.cuh"

#include "slender/core/emulate.hpp"
#include "slender/core/tc_sm75.hpp"

#include <cmath>
#include <cstdint>

namespace slender::vision {

namespace {

constexpr int E = 1152, H = 16, D = 72, DP = 80;
constexpr int BQ = 64, BK = 64;
constexpr size_t kAlign = 256;

inline size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }
inline unsigned grid_blocks(size_t total, int per) { return (unsigned) ((total + (size_t) per - 1) / (size_t) per); }

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// ---- FlashAttention (m16n8k16 on sm_80+, m16n8k8 x2 on sm_75, portable SIMT fallback for non-TC / < sm_75) ----------

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1;
    __trap();
#endif
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                   const __half* __restrict__ V, __nv_bfloat16* __restrict__ O, int n,
                                                   int q_begin, int q_end, float scale_log2) {
    constexpr int DS = HDP + 8;   // conflict-free shared-memory row stride (halves)
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = H * HD;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * (size_t) n * HDP;
    const __half* Kh = K + (size_t) h * (size_t) n * HDP;
    const __half* Vh = V + (size_t) h * (size_t) n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            *reinterpret_cast<uint4*>(&sK[r * DS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * DS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2 + 8]);
                mma16816(s[nt], qa[kk], b0, b1);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]);
                else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0;
            o[dt][1] *= al0;
            o[dt][2] *= al1;
            o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0 = 0, b1 = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(addr));
#else
                __trap();
#endif
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) {
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (ra - q_begin) * OW + col]) =
                __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        }
        if (rb < q_end) {
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) (rb - q_begin) * OW + col]) =
                __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
        }
    }
}

// Portable SIMT FlashAttention fallback (0 MMA / 0 ldmatrix, ~10 KiB SMEM) for GTX 16xx non-TC Turing or < sm_75.
template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_simt_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                        const __half* __restrict__ V, __nv_bfloat16* __restrict__ O,
                                                        int n, int q_begin, int q_end, float scale_log2) {
    constexpr int kTile = 32;
    constexpr int kStride = HDP + 8;
    constexpr int kRegs = (HD + 31) / 32;   // 2 for HD=64, 3 for HD=72
    constexpr int OW = H * HD;
    __shared__ __align__(16) __half sK[kTile * kStride];
    __shared__ __align__(16) __half sV[kTile * kStride];

    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_idx = q_begin + (int) blockIdx.x * 4 + warp;
    const bool q_ok = (q_idx < q_end);

    const __half* Qh = Q + (size_t) h * (size_t) n * HDP;
    const __half* Kh = K + (size_t) h * (size_t) n * HDP;
    const __half* Vh = V + (size_t) h * (size_t) n * HDP;

    float qv[kRegs], ov[kRegs];
#pragma unroll
    for (int i = 0; i < kRegs; ++i) {
        const int d = lane + i * 32;
        qv[i] = (q_ok && d < HD) ? __half2float(Qh[(size_t) q_idx * HDP + d]) : 0.0f;
        ov[i] = 0.0f;
    }
    float m = -INFINITY;
    float l = 0.0f;

    constexpr int CH = HDP / 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int k0 = 0; k0 < n; k0 += kTile) {
        for (int i = tid; i < kTile * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = (k0 + r) < n;
            *reinterpret_cast<uint4*>(&sK[r * kStride + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * kStride + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
        }
        __syncthreads();

        if (q_ok) {
            const int nt = (n - k0 < kTile) ? (n - k0) : kTile;
            float scores[kTile];
            float mx = -INFINITY;
            for (int j = 0; j < nt; ++j) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    const int d = lane + i * 32;
                    if (d < HD) dot = fmaf(qv[i], __half2float(sK[j * kStride + d]), dot);
                }
                dot = warp_sum(dot) * scale_log2;
                scores[j] = dot;
                mx = fmaxf(mx, dot);
            }
            const float mn = fmaxf(m, mx);
            const float corr = (m == -INFINITY) ? 0.0f : exp2f(m - mn);
            l *= corr;
#pragma unroll
            for (int i = 0; i < kRegs; ++i) ov[i] *= corr;
            m = mn;

            for (int j = 0; j < nt; ++j) {
                const float p = exp2f(scores[j] - mn);
                l += p;
#pragma unroll
                for (int i = 0; i < kRegs; ++i) {
                    const int d = lane + i * 32;
                    if (d < HD) ov[i] = fmaf(p, __half2float(sV[j * kStride + d]), ov[i]);
                }
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
        __nv_bfloat16* out_row = O + (size_t) (q_idx - q_begin) * OW + h * HD;
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
            const int d = lane + i * 32;
            if (d < HD) out_row[d] = __float2bfloat16_rn(ov[i] * inv);
        }
    }
}

bool vision_device_has_tc() {
#if defined(SLENDER_USE_HIP)
    return false;   // NVIDIA assembly; HIP reports the gfx major as the compute capability
#endif
    static int cached[64] = {};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        bool ok = false;
        if (!slender::core::tc_disabled_by_env()) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
                const int cc = slender::cc_major_of(prop.major) * 10 + slender::cc_minor_of(prop.minor);
                ok = (cc >= 80) || (cc == 75 && !slender::core::is_turing_non_tc_name(prop.name));
            } else {
                (void) cudaGetLastError();
            }
        }
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
}

__global__ void to_bf16_k(const float* x, __nv_bfloat16* y, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2bfloat16_rn(x[i]);
}

__global__ void bf16_to_fp16_k(const __nv_bfloat16* __restrict__ x, __half* __restrict__ y, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float f = __bfloat162float(x[i]);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        y[i] = __float2half_rn(f);
    }
}

// ---- GPU 2-Pass Separable Bicubic Resize (Pillow-exact 22-bit fixed-point taps) -------------------------------------

__device__ __forceinline__ double cubic_d(double x) {
    constexpr double a = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

__device__ __forceinline__ uint8_t clip8_d(int32_t v) {
    return (uint8_t) (v < 0 ? 0 : (v > 255 ? 255 : v));
}

__global__ void make_bicubic_taps_k(int in_n, int out_n, int ksize, int* __restrict__ starts,
                                    int* __restrict__ counts, int32_t* __restrict__ weights) {
    const int o = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (o >= out_n) return;
    constexpr int kBits = 22;
    const double scale = (double) in_n / (double) out_n;
    const double fscale = scale > 1.0 ? scale : 1.0;
    const double support = 2.0 * fscale;
    const double center = ((double) o + 0.5) * scale;
    int lo = (int) (center - support + 0.5);
    int hi = (int) (center + support + 0.5);
    if (lo < 0) lo = 0;
    if (hi > in_n) hi = in_n;
    hi -= lo;
    const double ss = 1.0 / fscale;
    double sum = 0.0;
    for (int i = 0; i < hi; ++i) {
        sum += cubic_d(((double) (i + lo) - center + 0.5) * ss);
    }
    int32_t* wrow = weights + (size_t) o * (size_t) ksize;
    for (int i = 0; i < hi; ++i) {
        const double c = cubic_d(((double) (i + lo) - center + 0.5) * ss);
        const double v = (sum != 0.0) ? (c / sum) : c;
        const double s = v * (double) (1 << kBits);
        wrow[i] = (int32_t) (s + (v < 0.0 ? -0.5 : 0.5));
    }
    starts[o] = lo;
    counts[o] = hi;
}

__global__ void resample_x_k(const uint8_t* __restrict__ src, int iw, int ih, uint8_t* __restrict__ dst, int ow,
                             int ksize, const int* __restrict__ starts, const int* __restrict__ counts,
                             const int32_t* __restrict__ weights) {
    constexpr int kBits = 22;
    const int x = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int) (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= ow || y >= ih) return;
    const int st = starts[x];
    const int cnt = counts[x];
    const int32_t* k = weights + (size_t) x * (size_t) ksize;
    const uint8_t* p = src + ((size_t) y * (size_t) iw + (size_t) st) * 3;
    int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
    for (int i = 0; i < cnt; ++i, p += 3) {
        const int32_t ki = k[i];
        s0 += (int32_t) p[0] * ki;
        s1 += (int32_t) p[1] * ki;
        s2 += (int32_t) p[2] * ki;
    }
    uint8_t* d = dst + ((size_t) y * (size_t) ow + (size_t) x) * 3;
    d[0] = clip8_d(s0 >> kBits);
    d[1] = clip8_d(s1 >> kBits);
    d[2] = clip8_d(s2 >> kBits);
}

__global__ void resample_y_k(const uint8_t* __restrict__ src, int iw, uint8_t* __restrict__ dst, int oh, int ksize,
                             const int* __restrict__ starts, const int* __restrict__ counts,
                             const int32_t* __restrict__ weights) {
    constexpr int kBits = 22;
    const int x = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    const int y = (int) (blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= iw || y >= oh) return;
    const int st = starts[y];
    const int cnt = counts[y];
    const int32_t* k = weights + (size_t) y * (size_t) ksize;
    const size_t stride = (size_t) iw * 3;
    const uint8_t* p = src + (size_t) st * stride + (size_t) x * 3;
    int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
    for (int i = 0; i < cnt; ++i, p += stride) {
        const int32_t ki = k[i];
        s0 += (int32_t) p[0] * ki;
        s1 += (int32_t) p[1] * ki;
        s2 += (int32_t) p[2] * ki;
    }
    uint8_t* d = dst + (size_t) y * stride + (size_t) x * 3;
    d[0] = clip8_d(s0 >> kBits);
    d[1] = clip8_d(s1 >> kBits);
    d[2] = clip8_d(s2 >> kBits);
}

// ---- Qwen3-VL / Qwen4 Kernels ---------------------------------------------------------------------------------------

__device__ __forceinline__ void axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float) out_n / S;
    if (out_n > 1) sf = (float) (out_n - 1) / (S - 1);
    const float v = (float) i / sf;
    int a = (int) floorf(v), b = a + 1;
    a = max(0, min(a, S - 1));
    b = max(0, min(b, S - 1));
    d = fmaxf(0.0f, fminf(v - (float) a, 1.0f));
    i0 = a;
    i1 = b;
}

__device__ __forceinline__ void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

// GPU RGB-u8 -> normalized BF16 patchify for Qwen4 (2x2 merge order, P=16, 768 values/patch).
__global__ void qwen_patch_rows_k(const uint8_t* __restrict__ rgb, int w, int gx, float m0, float m1, float m2,
                                  float s0, float s1, float s2, bool std_half, __nv_bfloat16* __restrict__ rows) {
    constexpr int P = 16, PP = P * P;
    const int t = (int) blockIdx.x;
    int py, px;
    patch_pos(t, gx, py, px);
    __nv_bfloat16* dst = rows + (size_t) t * 3 * PP;
    const float mean[3] = {m0, m1, m2};
    const float stdv[3] = {s0, s1, s2};
    for (int j = (int) threadIdx.x; j < 3 * PP; j += (int) blockDim.x) {
        const int c = j >> 8;
        const int rem = j & 255;
        const int X = px * P + (rem & 15);
        const int Y = py * P + (rem >> 4);
        const float v = (float) rgb[((size_t) Y * (size_t) w + (size_t) X) * 3 + (size_t) c];
        const float val = std_half ? __fdiv_rn(__fsub_rn(v, 127.5f), 127.5f)
                                   : __fdiv_rn(__fsub_rn(__fdiv_rn(v, 255.0f), mean[c]), stdv[c]);
        dst[j] = __float2bfloat16_rn(val);
    }
}

__global__ void embed_finish_k(float* x, const float* bias, const float* pos, int gx, int gy) {
    const int t = (int) blockIdx.x, S = 48;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    axis_taps(gx, px, x0, x1, dx);
    axis_taps(gy, py, y0, y1, dy);
    for (int c = (int) threadIdx.x; c < E; c += (int) blockDim.x) {
        const float a = pos[((size_t) y0 * S + x0) * E + c];
        const float b = pos[((size_t) y0 * S + x1) * E + c];
        const float cc = pos[((size_t) y1 * S + x0) * E + c];
        const float d = pos[((size_t) y1 * S + x1) * E + c];
        const float pe = a * (1.f - dx) * (1.f - dy) + b * dx * (1.f - dy) + cc * (1.f - dx) * dy + d * dx * dy;
        x[(size_t) t * E + c] += bias[c] + pe;
    }
}

__global__ void rope_table_k(float* tab, int n, int gx) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n) return;
    int py, px;
    patch_pos(t, gx, py, px);
    const float ts = powf(10000.0f, -2.0f / 36.0f);
    float th = (float) py;
    for (int j = 0; j < 36; ++j) {
        if (j == 18) th = (float) px;
        float s, c;
        sincosf(th, &s, &c);
        tab[((size_t) t * 36 + j) * 2] = c;
        tab[((size_t) t * 36 + j) * 2 + 1] = s;
        th *= ts;
    }
}

template <int W>
__global__ void layernorm_k(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                            __nv_bfloat16* __restrict__ y, int n, float eps) {
    constexpr int V = W / 32;
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= n) return;
    const float* xr = x + (size_t) row * W;
    float v[V];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        v[i] = xr[i * 32 + lane];
        s += v[i];
    }
    const float mean = warp_sum(s) / (float) W;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float d = v[i] - mean;
        q += d * d;
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / (float) W + eps);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * W + c] = __float2bfloat16_rn((v[i] - mean) * inv * w[c] + b[c]);
    }
}

// Fused bias_residual + layernorm -> bf16 (E = 1152):
// Halves HBM traffic on x between attention/FFN and next LayerNorm; 0-ULP identical to unfused pair!
__global__ void bias_residual_layernorm_k(float* __restrict__ x, const float* __restrict__ g,
                                          const float* __restrict__ res_bias, const float* __restrict__ lnw,
                                          const float* __restrict__ lnb, __nv_bfloat16* __restrict__ y, int n,
                                          float eps) {
    constexpr int V = E / 32;
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= n) return;
    float* xr = x + (size_t) row * E;
    const float* gr = g + (size_t) row * E;
    float v[V];
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int c = i * 32 + lane;
        const float val = xr[c] + (gr[c] + res_bias[c]);
        xr[c] = val;
        v[i] = val;
        s += val;
    }
    const float mean = warp_sum(s) / (float) E;
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float d = v[i] - mean;
        q += d * d;
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / (float) E + eps);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * E + c] = __float2bfloat16_rn((v[i] - mean) * inv * lnw[c] + lnb[c]);
    }
}

__global__ void qkv_epilogue_k(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v,
                               int n) {
    const int t = (int) blockIdx.x;
    const float* r = g + (size_t) t * 3 * E;
    for (int i = (int) threadIdx.x; i < 2 * H * 36; i += (int) blockDim.x) {
        const int part = i / (H * 36), rem = i % (H * 36), hd = rem / 36, j = rem % 36;
        const int base = part * E + hd * D;
        const float a = r[base + j] + bias[base + j];
        const float b = r[base + j + 36] + bias[base + j + 36];
        const float c = rope[((size_t) t * 36 + j) * 2];
        const float s = rope[((size_t) t * 36 + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t) hd * (size_t) n + (size_t) t) * DP;
        dst[j] = __float2half_rn(a * c - b * s);
        dst[j + 36] = __float2half_rn(a * s + b * c);
    }
    for (int i = (int) threadIdx.x; i < H * D; i += (int) blockDim.x) {
        const int hd = i / D, d = i % D;
        v[((size_t) hd * (size_t) n + (size_t) t) * DP + d] = __float2half_rn(r[2 * E + i] + bias[2 * E + i]);
    }
}

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + bias[i % (size_t) cols];
}

__global__ void bias_gelu_k(const float* g, const float* bias, __nv_bfloat16* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16_rn(gelu_tanh(g[i] + bias[i % (size_t) cols]));
}

__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % (size_t) cols];
}

// ---- Gemma 4 Pooled Tower Kernels -----------------------------------------------------------------------------------

constexpr int PPAIRS = 36, PHALF = 18;

__device__ __forceinline__ void pool_pos(int t, int gx, int k, int& py, int& px) {
    const int kk = k * k, c = t / kk, r = t - c * kk, per = gx / k;
    py = (c / per) * k + r / k;
    px = (c % per) * k + r % k;
}

__global__ void pool_patch_rows_k(const uint8_t* __restrict__ rgb, int w, int gx, int k,
                                  __nv_bfloat16* __restrict__ rows) {
    constexpr int P = 16, PP = P * P;
    const int t = (int) blockIdx.x;
    int py, px;
    pool_pos(t, gx, k, py, px);
    __nv_bfloat16* dst = rows + (size_t) t * 3 * PP;
    for (int j = (int) threadIdx.x; j < 3 * PP; j += (int) blockDim.x) {
        const int c = j / PP, rem = j % PP, X = px * P + rem % P, Y = py * P + rem / P;
        const float v = (float) rgb[((size_t) Y * (size_t) w + (size_t) X) * 3 + (size_t) c];
        dst[j] = __float2bfloat16_rn(__fmul_rn(2.0f, __fsub_rn(__fmul_rn(v, 1.0f / 255.0f), 0.5f)));
    }
}

__global__ void pool_embed_k(float* x, const float* tables, int gx, int k, int size) {
    const int t = (int) blockIdx.x;
    int py, px;
    pool_pos(t, gx, k, py, px);
    const float* cx = tables + (size_t) px * E;
    const float* cy = tables + ((size_t) size + (size_t) py) * E;
    for (int c = (int) threadIdx.x; c < E; c += (int) blockDim.x) x[(size_t) t * E + c] += cx[c] + cy[c];
}

__global__ void rope_pool_k(float* tab, int n, int gx, int k, float theta) {
    const int t = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= n) return;
    int py, px;
    pool_pos(t, gx, k, py, px);
    for (int j = 0; j < PPAIRS; ++j) {
        const int f = j % PHALF;
        const float inv = 1.0f / powf(theta, (float) (2 * f) / (float) PPAIRS);
        const float th = (float) (j < PHALF ? px : py) * inv;
        float sn, cs;
        sincosf(th, &sn, &cs);
        tab[((size_t) t * PPAIRS + j) * 2] = cs;
        tab[((size_t) t * PPAIRS + j) * 2 + 1] = sn;
    }
}

__global__ void rmsnorm_k(const float* __restrict__ x, const float* __restrict__ w, __nv_bfloat16* __restrict__ y,
                          int n, float eps) {
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= n) return;
    const float* xr = x + (size_t) row * E;
    float v[36];
    float q = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        v[i] = xr[i * 32 + lane];
        q += v[i] * v[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / (float) E + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * E + c] = __float2bfloat16_rn(v[i] * inv * w[c]);
    }
}

__global__ void qkv_normed_k(const float* g, const float* qn, const float* kn, const float* rope, __half* q, __half* k,
                             __half* v, int n, float eps) {
    __shared__ float hv[8][D];
    const int t = (int) blockIdx.x, warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const float* r = g + (size_t) t * 3 * E;
    const float* tr = rope + (size_t) t * PPAIRS * 2;
    for (int item = warp; item < 3 * H; item += (int) (blockDim.x >> 5)) {
        const int part = item / H, hd = item % H;
        const float* src = r + part * E + hd * D;
        float ss = 0.f;
        for (int d = lane; d < D; d += 32) ss += src[d] * src[d];
        const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) D + eps);
        const float* w = part == 0 ? qn : kn;
        __half* dst = (part == 0 ? q : (part == 1 ? k : v)) + ((size_t) hd * (size_t) n + (size_t) t) * DP;
        if (part == 2) {
            for (int d = lane; d < D; d += 32) dst[d] = __float2half_rn(src[d] * inv);
            continue;
        }
        for (int d = lane; d < D; d += 32) hv[warp][d] = src[d] * inv * w[d];
        __syncwarp();
        for (int d = lane; d < D; d += 32) {
            const int half = d / PPAIRS, i = d % PPAIRS, j = half * PHALF + i % PHALF;
            const float c = tr[2 * j], s = tr[2 * j + 1];
            const float a = hv[warp][d], b = hv[warp][i < PHALF ? d + PHALF : d - PHALF];
            dst[d] = __float2half_rn(i < PHALF ? a * c - b * s : a * c + b * s);
        }
        __syncwarp();
    }
}

__global__ void norm_residual_k(float* __restrict__ x, const float* __restrict__ g, const float* __restrict__ w, int n,
                                float eps) {
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= n) return;
    const float* gr = g + (size_t) row * E;
    float v[36], q = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        v[i] = gr[i * 32 + lane];
        q += v[i] * v[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / (float) E + eps);
    float* xr = x + (size_t) row * E;
#pragma unroll
    for (int i = 0; i < 36; ++i) xr[i * 32 + lane] += v[i] * inv * w[i * 32 + lane];
}

// Fused norm_residual + rmsnorm -> bf16 (E = 1152) for Gemma 4:
// Eliminates redundant HBM read of x between post-norm residual and next sublayer RMSNorm; 0-ULP exact!
__global__ void norm_residual_rmsnorm_k(float* __restrict__ x, const float* __restrict__ g,
                                        const float* __restrict__ post_w, const float* __restrict__ next_ln_w,
                                        __nv_bfloat16* __restrict__ y, int n, float eps) {
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= n) return;
    const float* gr = g + (size_t) row * E;
    float gv[36];
    float qg = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        gv[i] = gr[i * 32 + lane];
        qg += gv[i] * gv[i];
    }
    const float inv_g = 1.0f / sqrtf(warp_sum(qg) / (float) E + eps);
    float* xr = x + (size_t) row * E;
    float xv[36];
    float qx = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        const float val = xr[c] + gv[i] * inv_g * post_w[c];
        xr[c] = val;
        xv[i] = val;
        qx += val * val;
    }
    const float inv_x = 1.0f / sqrtf(warp_sum(qx) / (float) E + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * E + c] = __float2bfloat16_rn(xv[i] * inv_x * next_ln_w[c]);
    }
}

__global__ void gelu_gate_k(const float* g, __nv_bfloat16* y, size_t total, int f) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t t = i / (size_t) f;
    const int c = (int) (i - t * (size_t) f);
    const float* r = g + t * (size_t) (2 * f);
    y[i] = __float2bfloat16_rn(gelu_tanh(r[c]) * r[f + c]);
}

__global__ void pool_finish_k(const float* x, const float* bias, const float* scale, __nv_bfloat16* y, int m, int k,
                              float eps) {
    const int row = (int) (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
    const int lane = (int) (threadIdx.x & 31);
    if (row >= m) return;
    const int kk = k * k;
    const float* xr = x + (size_t) row * (size_t) kk * E;
    const float root = sqrtf((float) E);
    float v[36], q = 0.f;
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        float s = 0.f;
        for (int p = 0; p < kk; ++p) s += xr[(size_t) p * E + c];
        v[i] = (s / (float) kk * root - bias[c]) * scale[c];
        q += v[i] * v[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(q) / (float) E + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) y[(size_t) row * E + i * 32 + lane] = __float2bfloat16_rn(v[i] * inv);
}

}  // namespace

// ---- Launchers ------------------------------------------------------------------------------------------------------

void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int q_begin,
                      int q_end, int head_dim, float scale_log2, cudaStream_t s) {
    if (q_end <= q_begin || n <= 0) return;
    if (vision_device_has_tc()) {
        const dim3 grid(grid_blocks((size_t) (q_end - q_begin), BQ), H);
        if (head_dim == 64) attention_k<64, 64><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
        else attention_k<D, DP><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
    } else {
        const dim3 grid(grid_blocks((size_t) (q_end - q_begin), 4), H);
        if (head_dim == 64) attention_simt_k<64, 64><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
        else attention_simt_k<D, DP><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
    }
}

void launch_to_bf16(const float* x, __nv_bfloat16* y, size_t count, cudaStream_t s) {
    if (count > 0) to_bf16_k<<<grid_blocks(count, 256), 256, 0, s>>>(x, y, count);
}

void launch_bf16_to_fp16(const __nv_bfloat16* x, __half* y, size_t count, cudaStream_t s) {
    if (count > 0) bf16_to_fp16_k<<<grid_blocks(count, 256), 256, 0, s>>>(x, y, count);
}

int bicubic_ksize(int in_n, int out_n) {
    if (in_n <= 0 || out_n <= 0) return 1;
    const double scale = (double) in_n / (double) out_n;
    const double fscale = scale > 1.0 ? scale : 1.0;
    return (int) std::ceil(2.0 * fscale) * 2 + 1;
}

size_t resize_rgb_scratch_bytes(int sw, int sh, int dw, int dh) {
    const bool hx = (dw != sw), hy = (dh != sh);
    size_t bytes = 0;
    if (hx) {
        const int kx = bicubic_ksize(sw, dw);
        bytes += align_up((size_t) dw * sizeof(int)) * 2;
        bytes += align_up((size_t) dw * (size_t) kx * sizeof(int32_t));
    }
    if (hy) {
        const int ky = bicubic_ksize(sh, dh);
        bytes += align_up((size_t) dh * sizeof(int)) * 2;
        bytes += align_up((size_t) dh * (size_t) ky * sizeof(int32_t));
    }
    if (hx && hy) {
        bytes += align_up((size_t) dw * (size_t) sh * 3);
    }
    return bytes;
}

void launch_resize_rgb_bicubic(const uint8_t* d_src, int sw, int sh, uint8_t* d_dst, int dw, int dh, void* d_scratch,
                               size_t scratch_bytes, cudaStream_t s) {
    const bool hx = (dw != sw), hy = (dh != sh);
    if (!hx && !hy) {
        if (d_dst != d_src) {
            cudaMemcpyAsync(d_dst, d_src, (size_t) dw * (size_t) dh * 3, cudaMemcpyDeviceToDevice, s);
        }
        return;
    }
    (void) scratch_bytes;
    uint8_t* cur = (uint8_t*) d_scratch;
    auto bump = [&](size_t sz) -> uint8_t* {
        uint8_t* p = cur;
        cur += align_up(sz);
        return p;
    };

    int *st_x = nullptr, *cnt_x = nullptr;
    int32_t* w_x = nullptr;
    int kx = 0;
    if (hx) {
        kx = bicubic_ksize(sw, dw);
        st_x = (int*) bump((size_t) dw * sizeof(int));
        cnt_x = (int*) bump((size_t) dw * sizeof(int));
        w_x = (int32_t*) bump((size_t) dw * (size_t) kx * sizeof(int32_t));
        make_bicubic_taps_k<<<grid_blocks((size_t) dw, 128), 128, 0, s>>>(sw, dw, kx, st_x, cnt_x, w_x);
    }

    int *st_y = nullptr, *cnt_y = nullptr;
    int32_t* w_y = nullptr;
    int ky = 0;
    if (hy) {
        ky = bicubic_ksize(sh, dh);
        st_y = (int*) bump((size_t) dh * sizeof(int));
        cnt_y = (int*) bump((size_t) dh * sizeof(int));
        w_y = (int32_t*) bump((size_t) dh * (size_t) ky * sizeof(int32_t));
        make_bicubic_taps_k<<<grid_blocks((size_t) dh, 128), 128, 0, s>>>(sh, dh, ky, st_y, cnt_y, w_y);
    }

    if (hx && hy) {
        uint8_t* d_mid = bump((size_t) dw * (size_t) sh * 3);
        const dim3 bx(16, 16);
        const dim3 gx(grid_blocks((size_t) dw, 16), grid_blocks((size_t) sh, 16));
        resample_x_k<<<gx, bx, 0, s>>>(d_src, sw, sh, d_mid, dw, kx, st_x, cnt_x, w_x);
        const dim3 by(32, 8);
        const dim3 gy(grid_blocks((size_t) dw, 32), grid_blocks((size_t) dh, 8));
        resample_y_k<<<gy, by, 0, s>>>(d_mid, dw, d_dst, dh, ky, st_y, cnt_y, w_y);
    } else if (hx) {
        const dim3 bx(16, 16);
        const dim3 gx(grid_blocks((size_t) dw, 16), grid_blocks((size_t) sh, 16));
        resample_x_k<<<gx, bx, 0, s>>>(d_src, sw, sh, d_dst, dw, kx, st_x, cnt_x, w_x);
    } else {
        const dim3 by(32, 8);
        const dim3 gy(grid_blocks((size_t) dw, 32), grid_blocks((size_t) dh, 8));
        resample_y_k<<<gy, by, 0, s>>>(d_src, sw, d_dst, dh, ky, st_y, cnt_y, w_y);
    }
}

void launch_qwen_patch_rows(const uint8_t* rgb, int w, int gx, float m0, float m1, float m2, float s0, float s1,
                            float s2, bool std_half, __nv_bfloat16* rows, int n, cudaStream_t s) {
    if (n > 0) qwen_patch_rows_k<<<n, 256, 0, s>>>(rgb, w, gx, m0, m1, m2, s0, s1, s2, std_half, rows);
}

void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s) {
    if (n > 0) embed_finish_k<<<n, 128, 0, s>>>(x, bias, pos_table, gx, gy);
}

void launch_rope_table(float* tab, int n, int gx, cudaStream_t s) {
    if (n > 0) rope_table_k<<<grid_blocks((size_t) n, 128), 128, 0, s>>>(tab, n, gx);
}

void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, int cols, float eps,
                      cudaStream_t s) {
    if (n <= 0) return;
    if (cols == 1024) layernorm_k<1024><<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, w, b, y, n, eps);
    else layernorm_k<E><<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, w, b, y, n, eps);
}

void launch_bias_residual_layernorm(float* x, const float* g, const float* res_bias, const float* lnw,
                                    const float* lnb, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    if (n > 0) {
        bias_residual_layernorm_k<<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, g, res_bias, lnw, lnb, y, n, eps);
    }
}

void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         cudaStream_t s) {
    if (n > 0) qkv_epilogue_k<<<n, 256, 0, s>>>(g, bias, rope, q, k, v, n);
}

void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, cudaStream_t s) {
    if (n > 0 && cols > 0) {
        const size_t tot = (size_t) n * (size_t) cols;
        bias_residual_k<<<grid_blocks(tot, 256), 256, 0, s>>>(x, g, bias, tot, cols);
    }
}

void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s) {
    if (n > 0 && cols > 0) {
        const size_t tot = (size_t) n * (size_t) cols;
        bias_gelu_k<<<grid_blocks(tot, 256), 256, 0, s>>>(g, bias, y, tot, cols);
    }
}

void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, cudaStream_t s) {
    if (n > 0 && cols > 0) {
        const size_t tot = (size_t) n * (size_t) cols;
        bias_copy_k<<<grid_blocks(tot, 256), 256, 0, s>>>(g, bias, y, tot, cols);
    }
}

void launch_pool_patch_rows(const uint8_t* rgb, int w, int gx, int k, __nv_bfloat16* rows, int n, cudaStream_t s) {
    if (n > 0) pool_patch_rows_k<<<n, 256, 0, s>>>(rgb, w, gx, k, rows);
}

void launch_pool_embed(float* x, const float* tables, int n, int gx, int k, int size, cudaStream_t s) {
    if (n > 0) pool_embed_k<<<n, 128, 0, s>>>(x, tables, gx, k, size);
}

void launch_rope_pool(float* tab, int n, int gx, int k, float theta, cudaStream_t s) {
    if (n > 0) rope_pool_k<<<grid_blocks((size_t) n, 128), 128, 0, s>>>(tab, n, gx, k, theta);
}

void launch_rmsnorm(const float* x, const float* w, __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    if (n > 0) rmsnorm_k<<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, w, y, n, eps);
}

void launch_qkv_normed(const float* g, const float* q_norm, const float* k_norm, const float* rope, __half* q,
                       __half* k, __half* v, int n, float eps, cudaStream_t s) {
    if (n > 0) qkv_normed_k<<<n, 256, 0, s>>>(g, q_norm, k_norm, rope, q, k, v, n, eps);
}

void launch_norm_residual(float* x, const float* g, const float* w, int n, float eps, cudaStream_t s) {
    if (n > 0) norm_residual_k<<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, g, w, n, eps);
}

void launch_norm_residual_rmsnorm(float* x, const float* g, const float* post_w, const float* next_ln_w,
                                  __nv_bfloat16* y, int n, float eps, cudaStream_t s) {
    if (n > 0) {
        norm_residual_rmsnorm_k<<<grid_blocks((size_t) n, 4), 128, 0, s>>>(x, g, post_w, next_ln_w, y, n, eps);
    }
}

void launch_gelu_gate(const float* g, __nv_bfloat16* y, int n, int f, cudaStream_t s) {
    if (n > 0 && f > 0) {
        const size_t tot = (size_t) n * (size_t) f;
        gelu_gate_k<<<grid_blocks(tot, 256), 256, 0, s>>>(g, y, tot, f);
    }
}

void launch_pool_finish(const float* x, const float* bias, const float* scale, __nv_bfloat16* y, int m, int k,
                        float eps, cudaStream_t s) {
    if (m > 0) pool_finish_k<<<grid_blocks((size_t) m, 4), 128, 0, s>>>(x, bias, scale, y, m, k, eps);
}

}  // namespace slender::vision

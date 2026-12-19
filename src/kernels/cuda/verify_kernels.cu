// src/kernels/cuda/verify_kernels.cu - see include/slender/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "slender/kernels/verify_kernels.hpp"
#include "slender/kernels/gdn_bf16_ops.cuh"
#include "slender/core/bw_dense_defaults.hpp"
#include "slender/core/geometry.hpp"
#include "slender/core/emulate.hpp"
#include "slender/core/defaults_026.hpp"
#include "slender/core/sm120_series.hpp"
#define SLENDER_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "slender/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "slender/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "slender/kernels/dp4a.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include <cuda_fp8.h>
#endif
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/mrope.hpp"
#include "slender/kernels/native_gr_norm.hpp"
#include "slender/kernels/ngram.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/ple.hpp"
#include "slender/kernels/qsa.hpp"
#include "slender/kernels/rope_scaling.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

namespace slender::kernels {
namespace {

constexpr int S = 128;          // GDN state size
static_assert(S == slender::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* SLENDER_PDL_RESTRICT qkv,
                                                              const float* __restrict__ w, float* SLENDER_PDL_RESTRICT h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[c * 3] = v1;
        hist[c * 3 + 1] = v2;
        hist[c * 3 + 2] = x;
    }
    float sum = v0 * w[c * 4] + v1 * w[c * 4 + 1] + v2 * w[c * 4 + 2] + x * w[c * 4 + 3];
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

static_assert(sizeof(GdnConvL2BatchArgs) <= 1024, "GdnConvL2BatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(GdnConvCommitBatchArgs) <= 1024, "GdnConvCommitBatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(KvAppendQ8BatchArgs) <= 2048, "KvAppendQ8BatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(KvAppendQ4BatchArgs) <= 1024, "KvAppendQ4BatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(KvAppendF16BatchArgs) <= 1024, "KvAppendF16BatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(QsaIdxAppendBatchArgs) <= 2048, "QsaIdxAppendBatchArgs must stay well under sm_89 4 KB param limit");
static_assert(sizeof(PleHistBatchArgs) <= 1024, "PleHistBatchArgs must stay well under sm_89 4 KB param limit");

__global__ void __launch_bounds__(S) gdn_conv_l2_batch_kernel(GdnConvL2BatchArgs args,
                                                              const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, bool commit) {
    const int gi = (int) blockIdx.z;
    const int local_t = (int) blockIdx.y;
    if (gi >= args.n_groups || local_t >= args.n_rows[gi]) return;
    const size_t off = (size_t) args.row0[gi] * (size_t) C;
    gdn_conv_l2_body((int) blockIdx.x, local_t, args.conv_state[gi], qkv + off, w, h + off, C, qk_heads, eps, 0, commit);
}

__global__ void gdn_conv_commit_batch_kernel(GdnConvCommitBatchArgs args, const float* __restrict__ qkv0, int C) {
    const int gi = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (gi >= args.n_groups || c >= C) return;
    const int n = *args.n_keep[gi];
    if (n <= 0) return;
    float* hist = args.conv_state[gi];
    const float* qkv = qkv0 + (size_t) args.row0[gi] * (size_t) C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

// ---- Batch QSA KV append (bit-identical to kv_q8.cu, kv_q4.cu, qsa.cu; same compile flags)

__global__ void kv_append_q8_batch_kernel(KvAppendQ8BatchArgs args, const int32_t* __restrict__ step, int step_stride,
                                          const float* __restrict__ kcur, const float* __restrict__ vcur,
                                          int cur_stride, int kv_heads, int head_dim, int page_size, int planes) {
    const int j = (int) (blockIdx.z / (unsigned) planes);
    if (j >= args.n) return;
    const bool is_v = planes > 1 && ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (size_t) j * step_stride + kStepPos);
    const int h = (int) blockIdx.x, g = (int) blockIdx.y, t = (int) threadIdx.x;
    const int groups = head_dim / KV_Q8_GROUP;
    const float x = (is_v ? vcur : kcur)[(size_t) j * cur_stride + h * head_dim + g * KV_Q8_GROUP + t];
    float a = fabsf(x);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float warp_max[2];
    if ((t & 31) == 0) warp_max[t >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(warp_max[0], warp_max[1]);
    const uint16_t sbits = f16_from_f32(amax / 127.0f);
    const float sf = f32_from_f16(sbits);
    int q = 0;
    if (sf > 0.0f) {
        q = __float2int_rn(x / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    const long long page = (long long) args.page_table[j][pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? args.v_q[j] : args.k_q[j])[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? args.v_scale[j] : args.k_scale[j])[row * groups + g] = sbits;
    }
    if (args.host_k_q[j] != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        (is_v ? args.host_v_q[j] : args.host_k_q[j])[row * head_dim + g * KV_Q8_GROUP + t] = (int8_t) q;
        if (t == 0) (is_v ? args.host_v_scale[j] : args.host_k_scale[j])[row * groups + g] = sbits;
    }
}

__device__ __forceinline__ uint16_t vk_q4_group(float x, uint8_t& byte) {
    float amax = fabsf(x), mval = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, amax, o);
        const float v = __shfl_xor_sync(0xffffffffu, mval, o);
        if (a > amax || (a == amax && v > mval)) { amax = a; mval = v; }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q = __float2int_rz(x * id + 8.5f);
    const uint8_t qc = (uint8_t) (q < 0 ? 0 : (q > 15 ? 15 : q));
    const uint8_t qhi = __shfl_down_sync(0xffffffffu, qc, 16);
    byte = (uint8_t) (qc | (qhi << 4));
    return f16_from_f32(d);
}

__device__ __forceinline__ void vk_q4_store(uint8_t* pool, long long row, int b, int lane, uint16_t d, uint8_t byte) {
    block_q4_0* blk = reinterpret_cast<block_q4_0*>(pool + row * (long long) sizeof(block_q4_0) * 8) + b;
    if (lane == 0) blk->d = d;
    if (lane < 16) blk->qs[lane] = byte;
}

__global__ void kv_append_q4_batch_kernel(KvAppendQ4BatchArgs args, const int32_t* __restrict__ step, int step_stride,
                                          int planes, const float* __restrict__ kcur, const float* __restrict__ vcur,
                                          int kv_heads, int head_dim, int page_size) {
    const int j = (int) (blockIdx.z / (unsigned) planes);
    if (j >= args.n) return;
    const bool is_v = planes > 1 && ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (long long) j * step_stride + kStepPos);
    const int h = (int) blockIdx.x, b = (int) blockIdx.y, t = (int) threadIdx.x;
    const long long step_off = (long long) j * kv_heads * head_dim;
    const float x = (is_v ? vcur : kcur)[step_off + h * head_dim + b * QK4_0 + t];
    uint8_t byte;
    const uint16_t d = vk_q4_group(x, byte);
    const long long page = (long long) args.page_table[j][pos / page_size];
    if (page >= 0) vk_q4_store(is_v ? args.v_q4[j] : args.k_q4[j], (page * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
    if (args.host_k_q4[j] != nullptr)
        vk_q4_store(is_v ? args.host_v_q4[j] : args.host_k_q4[j], ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size), b, t, d, byte);
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define SLENDER_VK_HAS_SM120A_FP4 1
#else
#define SLENDER_VK_HAS_SM120A_FP4 0
#endif

__device__ __forceinline__ uint8_t vk_f32_to_ue4m3(float x) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7Eu;
    const __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
    const uint8_t r = (uint8_t) (s & 0x7Fu);
    return r == 0x7Fu ? 0x7Eu : r;
#else
    return nvfp4_f32_to_ue4m3_sw(x);
#endif
}

__device__ __forceinline__ void vk_nvfp4_store_pair(uint8_t* pool, long long row, int half_dim, int row_bytes, int t,
                                                    uint8_t byte, uint8_t sb) {
    if (t >= half_dim) return;
    uint8_t* dst = pool + row * (long long) row_bytes;
    dst[t] = byte;
    if ((t & 7) == 0) dst[half_dim + (t >> 3)] = sb;
}

__global__ void kv_append_nvfp4_batch_kernel(KvAppendNvfp4BatchArgs args, const int32_t* __restrict__ step,
                                             int step_stride, int planes, const float* __restrict__ kcur,
                                             const float* __restrict__ vcur, int kv_heads, int head_dim, int page_size) {
    const int j = (int) (blockIdx.z / (unsigned) planes);
    if (j >= args.n) return;
    const bool is_v = planes > 1 && ((blockIdx.z % (unsigned) planes) == 1u);
    const long long pos = (long long) __ldg(step + (long long) j * step_stride + kStepPos);
    const int h = (int) blockIdx.x, t = (int) threadIdx.x;
    const int half_dim = head_dim >> 1;
    const int row_bytes = (head_dim / QK_NVFP4) * 9;
    const float* src = (is_v ? vcur : kcur) + ((long long) j * kv_heads + h) * head_dim;
    float x0 = 0.0f, x1 = 0.0f;
    if (t < half_dim) {
        x0 = src[2 * t];
        x1 = src[2 * t + 1];
    }
    float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t sb = vk_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sc = nvfp4_ue4m3_to_f32(sb);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
#if SLENDER_VK_HAS_SM120A_FP4
    unsigned short c;
    asm("{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %2, %1; cvt.u16.u8 %0, q; }"
        : "=h"(c) : "f"(x0 * inv), "f"(x1 * inv));
    const uint8_t byte = (uint8_t) (c & 0xFFu);
#else
    const uint8_t byte = (uint8_t) (nvfp4_f32_to_e2m1_scalar(x0 * inv) | (nvfp4_f32_to_e2m1_scalar(x1 * inv) << 4));
#endif
    const long long page = (long long) args.page_table[j][pos / page_size];
    if (page >= 0)
        vk_nvfp4_store_pair(is_v ? args.v_nvfp4[j] : args.k_nvfp4[j],
                            (page * kv_heads + h) * page_size + (pos % page_size), half_dim, row_bytes, t, byte, sb);
    if (args.host_k_nvfp4[j] != nullptr)
        vk_nvfp4_store_pair(is_v ? args.host_v_nvfp4[j] : args.host_k_nvfp4[j],
                            ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size),
                            half_dim, row_bytes, t, byte, sb);
}

__global__ void kv_append_f16_batch_kernel(KvAppendF16BatchArgs args, const int32_t* __restrict__ step, int step_stride,
                                           const float* __restrict__ kcur, const float* __restrict__ vcur,
                                           int kv_heads, int head_dim, int page_size) {
    const int j = (int) blockIdx.y;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= args.n || i >= kv_heads * head_dim) return;
    const long long pos = (long long) __ldg(step + (size_t) j * step_stride + kStepPos);
    const int h = i / head_dim, d = i - h * head_dim;
    const size_t cur_off = (size_t) j * (size_t) kv_heads * (size_t) head_dim + (size_t) i;
    const uint16_t kb = f16_from_f32(kcur[cur_off]);
    const uint16_t vb = f16_from_f32(vcur[cur_off]);
    const long long page = (long long) args.page_table[j][pos / page_size];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        args.k_pool[j][row * head_dim + d] = kb;
        args.v_pool[j][row * head_dim + d] = vb;
    }
    if (args.host_k_pool[j] != nullptr) {
        const long long row = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
        args.host_k_pool[j][row * head_dim + d] = kb;
        args.host_v_pool[j][row * head_dim + d] = vb;
    }
}

// ---- Batch QSA indexer append (bit-identical to native_qsa_indexer.cu; matches CUDA --use_fast_math intrinsics)

constexpr int kIdxD = 128, kIdxR = 4, kIdxRot = 64, kIdxThreads = 256;
static_assert(kIdxD == slender::core::kCompiledGeometry.idx_key_dim &&
              kIdxR == slender::core::kCompiledGeometry.idx_block &&
              kIdxRot == slender::core::kCompiledGeometry.n_rot,
              "verify_kernels QSA indexer batch is compiled for core/geometry.hpp");

__device__ __forceinline__ float vk_warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
}

template <bool TAB>
__global__ void qsa_idx_append_batch_kernel(QsaIdxAppendBatchArgs args, const float* __restrict__ raw0,
                                            int pos_stride, int pos_base, const float* __restrict__ gamma,
                                            float epsilon, float theta_scale, float freq_scale, float corr_low,
                                            float corr_high, float ext_factor, float mscale,
                                            const int32_t* __restrict__ mtab, RopeTab rt) {
    const int gi = (int) blockIdx.x;
    if (gi >= args.n_groups) return;
    float* __restrict__ tail = args.tail[gi];
    float* __restrict__ dead = args.dead[gi];
    float* __restrict__ pooled = args.pooled[gi];
    int32_t* __restrict__ block_pos = args.block_pos[gi];
    if (args.tail_src[gi] != nullptr) {
        const float* src = args.tail_src[gi];
        for (int j = (int) threadIdx.x; j < (kIdxR - 1) * kIdxD; j += (int) blockDim.x) tail[j] = src[j];
        __syncthreads();
    }
    const float* __restrict__ raw = raw0 + (size_t) args.row0[gi] * kIdxD;
    const int32_t* __restrict__ pos_dev = args.pos_dev[gi];
    const int n_steps = args.n_rows[gi];
    const int max_cells = args.max_cells[gi];
    __shared__ float values[kIdxD];
    __shared__ float partials[32];
    const int d = (int) threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = pos_dev[(size_t) step_idx * pos_stride];
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + (size_t) step_idx * kIdxD;
            const int slot = pos % kIdxR;
            float incoming = 0.0f;
            if (d < kIdxD) {
                incoming = __half2float(__float2half_rn(raw_step[d]));
                if (slot < kIdxR - 1) tail[slot * kIdxD + d] = incoming;
            }
            if (pos == 0 || slot == kIdxR - 1) {
                float mean = 0.0f;
                if (d < kIdxD) {
                    float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                    for (int j = 1; j < kIdxR; ++j)
                        sum = __fadd_rn(sum, pos == 0 || j == kIdxR - 1 ? incoming : tail[j * kIdxD + d]);
                    mean = __fmaf_rn(0.25f, sum, 0.0f);
                }
                float square_sum = 0.0f;
                if (d < kIdxD) square_sum += mean * mean;
                square_sum = vk_warp_sum(square_sum);
                const int lane = d % 32;
                if (lane == 0) partials[d / 32] = square_sum;
                __syncthreads();
                square_sum = lane < kIdxThreads / 32 ? partials[lane] : 0.0f;
                square_sum = vk_warp_sum(square_sum);
                const float scale = rsqrtf(square_sum / kIdxD + epsilon);
                if (d < kIdxD) values[d] = scale * mean * gamma[d];
                __syncthreads();
                if (d < kIdxD) {
                    const int b = pos / kIdxR;
                    const int rope_pos = pos == 0 ? 0 : pos_base + kIdxR * b;
                    float y = values[d];
                    if (d < kIdxRot) {
                        const int pair = d % (kIdxRot / 2);
                        float c, s;
                        if (!(TAB && rope_tab_cs(rt, pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair), pair, c, s))) {
                            const int mp = pos == 0 ? 0 : mrope_pos(mtab, rope_pos, pair);
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
                            // Match native_qsa_indexer.cu (--use_fast_math) bit-for-bit on CUDA.
                            const float theta_extrap = (float) mp * __powf(theta_scale, (float) pair);
                            float theta = freq_scale * theta_extrap;
                            float mscale_v = mscale;
                            if (ext_factor != 0.0f) {
                                const float denom = corr_high - corr_low > 0.001f ? corr_high - corr_low : 0.001f;
                                const float yr = __fdividef((float) pair - corr_low, denom);
                                const float clamped = yr < 0.0f ? 0.0f : (yr > 1.0f ? 1.0f : yr);
                                const float ramp_mix = (1.0f - clamped) * ext_factor;
                                theta = theta * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
                                mscale_v *= 1.0f + 0.1f * __logf(__fdividef(1.0f, freq_scale));
                            }
                            c = __cosf(theta) * mscale_v;
                            s = __sinf(theta) * mscale_v;
#else
                            const float theta_extrap = (float) mp * powf(theta_scale, (float) pair);
                            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
#endif
                        }
                        const float a = values[pair], z = values[pair + kIdxRot / 2];
                        y = d < kIdxRot / 2 ? a * c - z * s : a * s + z * c;
                    }
                    pooled[(size_t) b * kIdxD + d] = y;
                    if (pos == 0) dead[d] = y;
                    else pooled[(size_t) (b + 1) * kIdxD + d] = dead[d];
                    if (d == 0 && pos != 0) *block_pos = rope_pos;
                }
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}

// ---- Batch Layer 1 PLE postops + history advance across all slots (bit-identical to native_ple_postops.cu + ple.cu)

template <int N>
__global__ void ple_gate_batch_kernel(const float* __restrict__ key, const float* __restrict__ query,
                                      float* __restrict__ gate, float scale) {
    static_assert(N <= 8 * 512, "ple_gate_batch_kernel expects N <= 4096");
    float sums[8] = {};
    const size_t row = (size_t) blockIdx.x * N;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = (int) threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[row + d], query[row + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = vk_warp_sum(sum);
    const int lane = (int) threadIdx.x % 32;
    if (!lane) partials[threadIdx.x / 32] = sum;
    __syncthreads();
    sum = lane < 16 ? partials[lane] : 0.0f;
    sum = vk_warp_sum(sum);
    if (threadIdx.x == 0) {
        const float s = __fmaf_rn(scale, sum, 0.0f);
        const float clamped_s = fmaxf(fabsf(s), 1e-6f);
        const float sign = float((s > 0.0f) - (s < 0.0f));
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        // Match native_ple_postops.cu (--use_fast_math) bit-for-bit on CUDA.
        float mag;
        asm("sqrt.approx.f32 %0, %1;" : "=f"(mag) : "f"(clamped_s));
        gate[blockIdx.x] = __fdividef(1.0f, 1.0f + __expf(-__fmul_rn(sign, mag)));
#else
        const float mag = sqrtf(clamped_s);
        gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
#endif
    }
}

template <int N, int H>
__global__ void ple_broadcast_batch_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                                           float* __restrict__ gated, int T) {
    constexpr int D = N * H;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) T * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}

template <int N, int H>
__global__ void ple_conv_residual_hist_batch_kernel(PleHistBatchArgs args, const float* __restrict__ normalized,
                                                    const uint16_t* __restrict__ weights,
                                                    float* __restrict__ hidden, const float* __restrict__ gated,
                                                    float* __restrict__ snap) {
    constexpr int D = N * H;
    constexpr int HIST = NG_HIST;
    const int gi = (int) blockIdx.y;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (gi >= args.n_groups || c >= D) return;
    const int row0 = args.row0[gi];
    const int n_rows = args.n_rows[gi];
    float* __restrict__ hist = args.hist[gi];
    float h0[HIST];
#pragma unroll
    for (int r = 0; r < HIST; ++r) h0[r] = hist[(size_t) c * HIST + r];
    float wk[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wk[k] = __half2float(__ushort_as_half(weights[(size_t) c * 4 + k]));
    for (int lt = 0; lt < n_rows; ++lt) {
        const size_t row_off = (size_t) (row0 + lt) * D + c;
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = lt - HIST + 3 * k;
            const float x = p >= 0 ? normalized[(size_t) (row0 + p) * D + c] : h0[HIST + p];
            const float term = __fmul_rn(x, wk[k]);
            sum = k == 0 ? term : __fadd_rn(sum, term);
        }
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
        const float activation = __fdividef(sum, 1.0f + __expf(-sum));
#else
        const float activation = sum / (1.0f + expf(-sum));
#endif
        hidden[row_off] = __fadd_rn(hidden[row_off], __fadd_rn(gated[row_off], activation));
        if (snap != nullptr) {
            float* out = snap + (size_t) (row0 + lt) * HIST * D + (size_t) c * HIST;
#pragma unroll
            for (int r = 0; r < HIST; ++r) {
                const int p = r + lt + 1 - HIST;
                out[r] = p >= 0 ? normalized[(size_t) (row0 + p) * D + c] : h0[r + lt + 1];
            }
        }
    }
#pragma unroll
    for (int r = 0; r < HIST; ++r) {
        const int p = r + n_rows - HIST;
        hist[(size_t) c * HIST + r] = p >= 0 ? normalized[(size_t) (row0 + p) * D + c] : h0[r + n_rows];
    }
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

template <int PASSES, int MAX_T, bool EXACT_T>
__device__ __forceinline__ void gdn_ab_unrolled_passes(const uint4* __restrict__ w4, const float* SLENDER_PDL_RESTRICT x,
                                                       int n, int T, int lane, float (&acc)[MAX_T]) {
#pragma unroll
    for (int jj = 0; jj < PASSES; ++jj) {
        const int j = lane + 32 * jj;
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* SLENDER_PDL_RESTRICT x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* SLENDER_PDL_RESTRICT gate,
                                                          float* SLENDER_PDL_RESTRICT beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    if (fast != 0 && n == 2560) {
        // BW-DENSE (SLENDER_SMALL_UNR bit 1): 10 passes (32 * 10 * 8 = 2560) with a constant trip count, bitwise the loop below.
        gdn_ab_unrolled_passes<10, MAX_T, EXACT_T>(w4, x, n, T, lane, acc);
    } else if (fast != 0 && n == 2048) {
        // Qwen4-35B-A3B: 8 passes (32 * 8 * 8 = 2048) with a constant trip count, bitwise the loop below.
        gdn_ab_unrolled_passes<8, MAX_T, EXACT_T>(w4, x, n, T, lane, acc);
    } else
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

// 143-amdk (SLENDER_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  They read different inputs (the qkv
// projection and the layer input) and write different outputs, so they only share a node: blocks [0, conv) run the conv body,
// the following blocks (token row 0 only) the a/b body, each exactly as its own kernel.
template <int MAX_T, bool EXACT_T>
__global__ void __launch_bounds__(S) gdn_conv_ab_kernel(int conv_blocks, float* hist_, const float* qkv_,
                                                        const float* __restrict__ w, float* h_, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* x_,
                                                        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* gate_, float* beta_, int n, int h_v, int T,
                                                        int fast = 0) {
    pdl_wait();
    float* SLENDER_PDL_RESTRICT hist = hist_;
    const float* SLENDER_PDL_RESTRICT qkv = qkv_;
    float* SLENDER_PDL_RESTRICT h = h_;
    const float* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT gate = gate_;
    float* SLENDER_PDL_RESTRICT beta = beta_;
    const int ab_blocks = (2 * h_v + 1) / 2;   // the a/b blocks first: their dot chain is the longer one, so it starts with the first wave
    if ((int) blockIdx.x >= ab_blocks) {
        gdn_conv_l2_body((int) blockIdx.x - ab_blocks, (int) blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    } else if (blockIdx.y == 0 && threadIdx.x < 64) {
        gdn_ab_body<MAX_T, EXACT_T>((int) blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
    }
    pdl_trigger();
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (SLENDER_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
template <typename StateT>
__device__ __forceinline__ void gdn_step_commit_body(StateT* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <typename StateT, bool DBG>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_kernel(StateT* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("slender DBG: gdn_step_commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n", n, n_max);
        return;
    }
    gdn_step_commit_body<StateT>(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did.
// `state_stride` is in 4-byte float units so both F32 and BF16 layouts (4-byte aligned) share the stride unit.
template <typename StateT>
__global__ void __launch_bounds__(32 * RG) gdn_step_commit_layers_kernel(float* __restrict__ state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = blockIdx.z;
    gdn_step_commit_body<StateT>(reinterpret_cast<StateT*>(state + z * state_stride), hbuf + z * h_stride, C,
                                 gate + z * gb_stride, beta + z * gb_stride, h_k, h_v, n);
}

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void gdn_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    float* hist = hist0 + (long long) blockIdx.y * hist_stride;
    const float* qkv = qkv0 + (long long) blockIdx.y * qkv_stride;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

template <typename StateT>
__device__ __forceinline__ void gdn_step_commit_body(StateT* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
    __shared__ float sk[S];
    __shared__ float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = head % h_k;
    const int qk = S * h_k;
    float s[RPG];
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base[r * row_stride]);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        sk[tid] = ht[qk + qh * S + tid];
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        __syncthreads();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
}

// GDN RecoverSSM zero-barrier outer-product commit kernel (single or multi-layer, F32 or BF16 state).
// Grid: (h_v, 4 row-blocks of 32 rows, n_layers), Block: 128 threads (16 col-lanes x 8 row-groups of 4 rows).
// Reads committed pre-window state S_0 once via coalesced 256-byte row transactions, folds all n = *n_acc_dev
// outer products in FP32 registers with ZERO intra-loop __syncthreads(), and stores S_n once.
template <typename StateT, bool DECAY_IS_LOG>
__global__ void __launch_bounds__(128) gdn_recover_commit_kernel(
    void* __restrict__ state_base, long long state_stride_bytes,
    const float* __restrict__ corr_base, long long corr_stride,
    const float* __restrict__ k_base, long long k_layer_stride, int k_row_stride, int k_offset,
    const float* __restrict__ decay_base, long long decay_stride,
    int h_k, int h_v, int n_max, const int32_t* __restrict__ n_acc_dev) {
    const int n_raw = *n_acc_dev;
    if (n_raw <= 0) return;
    const int cap = n_max < kVerifyLongT ? n_max : kVerifyLongT;
    const int n = n_raw > cap ? cap : n_raw;

    __shared__ float sk[kVerifyLongT][32];
    __shared__ float sc[kVerifyLongT][S];
    __shared__ float s_dec[kVerifyLongT];
    __shared__ float s_gtotal;

    const int head = (int) blockIdx.x;
    const int r0 = (int) blockIdx.y * 32;
    const long long layer = (long long) blockIdx.z;
    const int tid = (int) threadIdx.x;
    const int lane_c = tid & 15;   // 0..15 -> 8 cols each = all 128 cols (256B coalesced in BF16)
    const int row_g = tid >> 4;    // 0..7  -> 4 rows each = 32 rows/block
    const int col0 = lane_c * 8;
    const int qh = head % h_k;

    StateT* state = reinterpret_cast<StateT*>(static_cast<uint8_t*>(state_base) + layer * state_stride_bytes);
    const float* corr = corr_base + layer * corr_stride;
    const float* k_norm = k_base + layer * k_layer_stride;
    const float* decay = decay_base + layer * decay_stride;

    if (tid == 0) {
        if constexpr (DECAY_IS_LOG) {
            float cum = 0.0f;
            for (int t = n - 1; t >= 0; --t) {
                s_dec[t] = __expf(cum);
                cum += decay[(size_t) t * h_v + head];
            }
            s_gtotal = __expf(cum);
        } else {
            float prod = 1.0f;
            for (int t = n - 1; t >= 0; --t) {
                s_dec[t] = prod;
                prod *= decay[(size_t) t * h_v + head];
            }
            s_gtotal = prod;
        }
    }
    for (int p = tid; p < n * 32; p += 128) {
        const int t = p >> 5, rr = p & 31;
        sk[t][rr] = k_norm[(size_t) t * k_row_stride + k_offset + (size_t) qh * S + r0 + rr];
    }
    for (int p = tid; p < n * S; p += 128) {
        const int t = p >> 7, cc = p & 127;
        sc[t][cc] = corr[((size_t) t * h_v + head) * S + cc];
    }

    const size_t row_stride = (size_t) h_v * S;
    StateT* base = state + ((size_t) (r0 + row_g * 4) * h_v + head) * S + col0;
    prefetch_l2_gdn(base);
    prefetch_l2_gdn(base + row_stride);
    __syncthreads();

    float s[4][8];
    const float g_total = s_gtotal;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r + 2 < 4) prefetch_l2_gdn(base + (size_t) (r + 2) * row_stride);
        gdn_state_load8<StateT>(base + (size_t) r * row_stride, s[r]);
#pragma unroll
        for (int j = 0; j < 8; ++j) s[r][j] *= g_total;
    }

    // Zero-barrier outer-product fold in FP32 registers.
    for (int t = 0; t < n; ++t) {
        const float dt = s_dec[t];
        const float4 c0 = *reinterpret_cast<const float4*>(&sc[t][col0]);
        const float4 c1 = *reinterpret_cast<const float4*>(&sc[t][col0 + 4]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float kr = sk[t][row_g * 4 + r] * dt;
            s[r][0] = fmaf(kr, c0.x, s[r][0]); s[r][1] = fmaf(kr, c0.y, s[r][1]);
            s[r][2] = fmaf(kr, c0.z, s[r][2]); s[r][3] = fmaf(kr, c0.w, s[r][3]);
            s[r][4] = fmaf(kr, c1.x, s[r][4]); s[r][5] = fmaf(kr, c1.y, s[r][5]);
            s[r][6] = fmaf(kr, c1.z, s[r][6]); s[r][7] = fmaf(kr, c1.w, s[r][7]);
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        gdn_state_store8<StateT>(base + (size_t) r * row_stride, s[r]);
    }
}

// S26 (SLENDER_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#pragma clang fp contract(off)
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit (#3948: and its division)
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

template <typename StateT, bool ALL_OUT, bool Q, bool SAVE_CORR = false>
__global__ void __launch_bounds__(S * RG) gdn_step_norm_multi_kernel(float* __restrict__ state_raw,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {},
                                                                     float* __restrict__ corr_out = nullptr) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state_raw = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        if constexpr (SAVE_CORR) {
            if (corr_out != nullptr) corr_out += (size_t) f * S * h_v;
        }
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
    StateT* state = reinterpret_cast<StateT*>(state_raw);
    __shared__ float sk[2][S], sq[2][S];
    __shared__ float red_kv[RG][S];
    __shared__ float red_o[RG][S];
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = head % h_k;
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0) {
        if (rg == 0) sk[0][col] = hbuf[qk + qh * S + col];
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin)) sq[0][col] = hbuf[qh * S + col];
    }
    const float gam = (rg == 0) ? gamma[col] : 0.0f;
    float s[RPG];
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#if defined(__HIPCC__)
    {
        uint32_t off = 0u;
        const uint32_t row_stride_u = static_cast<uint32_t>(row_stride);
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if ((r & 7) == 0) asm volatile("" : "+v"(off));
            s[r] = ALL_OUT ? gdn_state_ldg<StateT>(base + off) : gdn_state_load<StateT>(base + off);
            off += row_stride_u;
        }
    }
#else
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? gdn_state_ldg<StateT>(&base[r * row_stride]) : gdn_state_load<StateT>(&base[r * row_stride]);
#endif
    for (int t = 0; t < n; ++t) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const float* ht = hbuf + (size_t) t * C;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        __syncthreads();
        if (t + 1 < n) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) sk[nxt][col] = ht_next[qk + qh * S + col];
            else if (rg == 1 && need_next) sq[nxt][col] = ht_next[qh * S + col];
        }
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        __syncthreads();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if constexpr (SAVE_CORR) {
            if (rg == 0 && corr_out != nullptr) corr_out[(size_t) t * value_dim + head * S + col] = delta;
        }
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[(size_t) t * value_dim + head * S + col];
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
#if defined(__HIPCC__)
        uint32_t off = 0u;
        const uint32_t row_stride_u = static_cast<uint32_t>(row_stride);
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if ((r & 7) == 0) asm volatile("" : "+v"(off));
            gdn_state_store<StateT>(base + off, s[r]);
            off += row_stride_u;
        }
#else
#pragma unroll
        for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
#endif
    }
}

// S25 (SLENDER_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template<typename StateT, bool OUT, bool SAVE_CORR = false>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_step_split_kernel(StateT* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin,
                                                                      float* __restrict__ corr_out = nullptr) {
    __shared__ float sk[S], sq[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const int n = n_keep ? *n_keep : T;
    float s[RPG];
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base[r * row_stride]);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        __syncthreads();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        __syncthreads();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        if constexpr (SAVE_CORR) {
            if (rg == 0 && corr_out != nullptr) corr_out[(size_t) t * value_dim + head * S + col] = delta;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if (!OUT) continue;
        __syncthreads();
        red[rg][lc] = o;
        __syncthreads();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
    }
}


// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<typename StateT, int MAXT>
__global__ void __launch_bounds__(GS_COLS * RG) gdn_state_replay_kernel(StateT* __restrict__ state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep) {
    __shared__ float sk[S];
    __shared__ float red[RG][GS_COLS];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int n = n_keep ? *n_keep : T;
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f;
    if (n > 0) kn = hbuf[qk + qh * S + tid];
    float s[RPG];
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base[r * row_stride]);
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        __syncthreads();
        sk[tid] = kn;
        __syncthreads();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        __syncthreads();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        }
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
    }
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: 128 threads (4 warps of 32 cols)
// preserving the exact 4-warp __shfl_xor_sync butterfly + wsum[0..3] reduction order of gdn_step_norm_multi_kernel.
template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, float* __restrict__ y, int h_v, int T,
                                                         const int32_t* __restrict__ n_keep, int t_out_begin,
                                                         GdnQ81* __restrict__ xq) {
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    // Prevent LLVM from contracting `oc * oc + shfl(oc * oc, 16)` into FMA (1-ULP diff vs gdn_step_norm_kernel).
    float sq_part = __fmul_rn(oc, oc);
#if defined(__HIPCC__)
    asm volatile("" : "+v"(sq_part));
#endif
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part = __fadd_rn(sq_part, __shfl_xor_sync(0xffffffffu, sq_part, o2));
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    if constexpr (Q) {
        const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        y[(size_t) t * value_dim + head * S + col] = yv;
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    } else {
        y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

#if !defined(SLENDER_HIP_GFX906)
#if defined(__HIPCC__) && defined(SLENDER_HIP_DPP_WAVE32) && SLENDER_HIP_DPP_WAVE32
// Exact 0-ULP ((v0 + v1) + v2) + v3 across rg = lane >> 3 in {0,1,2,3}, lc = lane & 7,
// using 1-cycle DPP row_xmask:8 + v_permlanex16_b32 (0 ds_bpermute_b32, 0 LDS!).
__device__ __forceinline__ float gdn_split8_sum4_exact(float v, int rg) {
    int vi = __float_as_int(v);
    asm volatile("" : "+v"(vi));
    int vp8 = __builtin_amdgcn_mov_dpp(vi, 0x168, 0xf, 0xf, true);                                // lane ^ 8
    asm volatile("" : "+v"(vp8));
    // fi=true (fetch-invalid): always read lanes 16..31 even if LLVM sinks permlanex16 into a lane-predicated block.
    const int vp16 = __builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, true, false);   // lane ^ 16
    const int vp24 = __builtin_amdgcn_permlanex16(vp8, vp8, 0x76543210u, 0xfedcba98u, true, false); // lane ^ 24
    const float f_p8  = __int_as_float(vp8);
    const float f_p16 = __int_as_float(vp16);
    const float f_p24 = __int_as_float(vp24);
    const float s01 = (rg < 2) ? (v + f_p8) : (f_p16 + f_p24);
    const float a = (rg < 2) ? f_p16 : v;
    const float b = (rg < 2) ? f_p24 : f_p8;
    const float v2 = (rg & 1) ? b : a;
    const float v3 = (rg & 1) ? a : b;
    return (s01 + v2) + v3;
}
__device__ __forceinline__ float gdn_split8_sum4_rg0_exact(float v) {
    int vi = __float_as_int(v);
    asm volatile("" : "+v"(vi));
    int vp8 = __builtin_amdgcn_mov_dpp(vi, 0x168, 0xf, 0xf, true);
    asm volatile("" : "+v"(vp8));
    // fi=true (fetch-invalid) is CRITICAL here: LLVM sinks permlanex16 into `if (rg == 0)` where EXEC=0xFF,
    // so lanes 16..23 are inactive in EXEC; with fi=false hardware skips the fetch and returns old vdst!
    const int vp16 = __builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, true, false);
    const int vp24 = __builtin_amdgcn_permlanex16(vp8, vp8, 0x76543210u, 0xfedcba98u, true, false);
    return ((v + __int_as_float(vp8)) + __int_as_float(vp16)) + __int_as_float(vp24);
}
#endif

// 1-warp BV=8 GDN recurrence (SLENDER_GDN_BV8): GS_COLS8 = 8, RG = 4 -> 32 threads (1 warp/CTA),
// grid (h_v, S/8) = 512 CTAs across all SMs/CUs (vs 32 or 128), 0 __syncthreads() in the token loop, 1024 B SMEM,
// exact sequential (r0 + r1 + r2 + r3) shuffle/DPP reduction -> 0-ULP bitwise equal to gdn_step_norm_multi_kernel
// and gdn_step_split_kernel for both FP32 and BF16 (uint16_t) state storage.
constexpr int GS_COLS8 = 8;
template<typename StateT, bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_kernel(StateT* state_, const float* hbuf_, int C,
                                                             const float* gate_, const float* beta_, float* y_,
                                                             int h_k, int h_v, int T, const int32_t* n_keep_,
                                                             int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * GS_COLS8;
    const int lane = (int) threadIdx.x;   // 0..31 (single warp)
    const int lc = lane & 7;              // 0..7: local column
    const int rg = lane >> 3;             // 0..3: row group
    const int col = c0 + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        // Verify windows never mutate `state`: prefetch the state tensor before pdl_wait() to hide DRAM latency behind conv/SiLU.
        const StateT* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base_ro[r * row_stride]);
    }

    pdl_wait();
    StateT* SLENDER_PDL_RESTRICT state = state_;
    const float* SLENDER_PDL_RESTRICT hbuf = hbuf_;
    const float* SLENDER_PDL_RESTRICT gate = gate_;
    const float* SLENDER_PDL_RESTRICT beta = beta_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const int32_t* SLENDER_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#if defined(__HIPCC__)
        // Avoid CSE keeping 32x 64-bit state pointers live across the recurrence loop (+64 VGPRs on RDNA).
        const StateT* src = base;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = gdn_state_load<StateT>(src);
            src += row_stride;
        }
#else
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base[r * row_stride]);
#endif
    }

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        if constexpr (OUT) {
            *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        }
        __syncwarp();

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
#if defined(__HIPCC__) && defined(SLENDER_HIP_DPP_WAVE32) && SLENDER_HIP_DPP_WAVE32
        const float kv_col = gdn_split8_sum4_exact(kv, rg);
#else
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;
#endif

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            if constexpr (OUT) o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
#if defined(__HIPCC__) && defined(SLENDER_HIP_DPP_WAVE32) && SLENDER_HIP_DPP_WAVE32
            const float o_sum = gdn_split8_sum4_rg0_exact(o);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = o_sum * inv_sqrt_s;
#else
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
#endif
        }
        if (t + 1 < n) __syncwarp();   // WAR: every lane has read sk/sq before the next token's stores overwrite them
    }
    pdl_trigger();
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if defined(__HIPCC__)
            StateT* dst = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
            asm volatile("" : "+v"(dst));
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                gdn_state_store<StateT>(dst, s[r]);
                dst += row_stride;
            }
#else
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
#endif
        }
    }
}
#endif

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
// Pillar A08: Fused 1-kernel 256-thread (8 Wave32, 2 row-groups x 64 rows) RDNA2/3/4 T=1 GDN recurrence + RMSNorm + Q8_1.
// - 1 launch (zero global `o` round-trip, zero extra gdn_out_norm_kernel launch).
// - 256 threads/CTA (8 Wave32s) -> 2 CTAs/CU on 28-CU RX 6600M -> ALL 32 heads run with ZERO tail wave!
// - 100% coalesced 64B (BF16) / 128B (FP32) cache-line state loads/stores (32 consecutive cols per Wave32).
// - 64 rows/thread -> low VGPRs (~90), 0 B scratch spills across all FP32/BF16 variants, 0 ds_bpermute_b32.
// - Exact 4-bucket (rg=0..3) FP32 accumulation order -> 0-ULP bitwise identical to gdn_step_norm_multi_kernel.
template <typename StateT, bool RO_STATE, bool Q>
__global__ void __launch_bounds__(S * 2) gdn_step_norm_t1_hip_kernel(
    float* __restrict__ state_raw, const float* __restrict__ hbuf,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int h_k, int h_v, const int32_t* __restrict__ n_keep,
    GdnQ81* __restrict__ xq) {
    if constexpr (!RO_STATE) {
        if (n_keep == nullptr || *n_keep <= 0) return;
    }
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[3][S];
    __shared__ float red_o[2][S];
    __shared__ float wsum[S / 32];
    const int head = (int) blockIdx.x;
    const int col = (int) threadIdx.x;   // 0..127 (4 Wave32s per row-group)
    const int rg2 = (int) threadIdx.y;   // 0 (rows 0..63) or 1 (rows 64..127)
    const int qh = head % h_k;
    const int qk = S * h_k;
    const size_t row_stride = (size_t) h_v * S;

    if (rg2 == 0) sk[col] = hbuf[qk + qh * S + col];
    else sq[col] = hbuf[qh * S + col];
    const float gam = (rg2 == 0) ? gamma[col] : 0.0f;
    const float v_val = hbuf[2 * qk + head * S + col];
    const float g = __expf(gate[head]);
    const float b = beta[head];
    const float zz = (rg2 == 0) ? z[(size_t) head * S + col] : 0.0f;
    __syncthreads();

    StateT* const state = reinterpret_cast<StateT*>(state_raw);
    StateT* const base = state + ((size_t) (rg2 * 64) * h_v + head) * S + col;

    float sf[64];
    float kv_a = 0.0f, kv_b = 0.0f;
    const uint32_t row_stride_u = static_cast<uint32_t>(row_stride);
    {
        uint32_t off = 0u;
        const int r0 = rg2 * 64;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if ((r & 7) == 0) asm volatile("" : "+v"(off));
            const float sv = RO_STATE ? gdn_state_ldg<StateT>(base + off) : gdn_state_load<StateT>(base + off);
            off += row_stride_u;
            sf[r] = sv;
            kv_a = fmaf(sv, sk[r0 + r], kv_a);
        }
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if ((r & 7) == 0) asm volatile("" : "+v"(off));
            const float sv = RO_STATE ? gdn_state_ldg<StateT>(base + off) : gdn_state_load<StateT>(base + off);
            off += row_stride_u;
            sf[RPG + r] = sv;
            kv_b = fmaf(sv, sk[r0 + RPG + r], kv_b);
        }
    }

    if (rg2 == 0) {
        red_kv[0][col] = kv_a + kv_b;
    } else {
        red_kv[1][col] = kv_a;
        red_kv[2][col] = kv_b;
    }
    __syncthreads();

    const float kv_col = (red_kv[0][col] + red_kv[1][col]) + red_kv[2][col];
    const float delta = (v_val - g * kv_col) * b;

    float o_a = 0.0f, o_b = 0.0f;
    {
        uint32_t off = 0u;
        const int r0 = rg2 * 64;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if constexpr (!RO_STATE) {
                if ((r & 7) == 0) asm volatile("" : "+v"(off));
            }
            const float s_new = fmaf(g, sf[r], sk[r0 + r] * delta);
            o_a = fmaf(s_new, sq[r0 + r], o_a);
            if constexpr (!RO_STATE) {
                gdn_state_store<StateT>(base + off, s_new);
                off += row_stride_u;
            }
        }
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            if constexpr (!RO_STATE) {
                if ((r & 7) == 0) asm volatile("" : "+v"(off));
            }
            const float s_new = fmaf(g, sf[RPG + r], sk[r0 + RPG + r] * delta);
            o_b = fmaf(s_new, sq[r0 + RPG + r], o_b);
            if constexpr (!RO_STATE) {
                gdn_state_store<StateT>(base + off, s_new);
                off += row_stride_u;
            }
        }
    }

    if (rg2 == 1) {
        red_o[0][col] = o_a;
        red_o[1][col] = o_b;
    }
    __syncthreads();

    float oc = 0.0f, sq_part = 0.0f;
    if (rg2 == 0) {
        oc = (((o_a + o_b) + red_o[0][col]) + red_o[1][col]) * rsqrtf((float) S);
        sq_part = __fmul_rn(oc, oc);
        asm volatile("" : "+v"(sq_part));
        for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part = __fadd_rn(sq_part, __shfl_xor_sync(0xffffffffu, sq_part, o2));
        if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    }
    __syncthreads();
    if (rg2 == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
        y[(size_t) head * S + col] = yv;
        if constexpr (Q) gdn_q8_1_store(xq, (size_t) head * S + col, yv);
    }
}

static bool gdn_hip_rdna_w32_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> rdna_ok[64]{};
    int ok = rdna_ok[dev].load(std::memory_order_acquire);
    if (ok == 0) {
        cudaDeviceProp p{};
        const bool is_rdna_w32 =
            cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.warpSize == 32 &&
            (slender::kernels::gfx_arch_is_gfx103(p.gcnArchName) ||
             slender::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName) ||
             slender::kernels::gfx_arch_is_gfx12(p.gcnArchName));
        if (!is_rdna_w32) (void) cudaGetLastError();
        ok = is_rdna_w32 ? 1 : -1;
        rdna_ok[dev].store(ok, std::memory_order_release);
    }
    return ok > 0;
}

static bool gdn_hip_fused_t1_on() {
    static const int env_mode = [] {
        const char* v = std::getenv("SLENDER_GDN_HIP_FUSED_T1");
        if (v == nullptr || v[0] == '\0') return -1;
        return v[0] == '0' ? 0 : 1;
    }();
    if (env_mode == 0) return false;
    if (!gdn_hip_rdna_w32_device()) return false;
    if (env_mode > 0) return true;
    return !slender::qwen_defaults_026();
}

// Explicit opt-in SLENDER_GDN_BV8=N for 2-launch 0-barrier Wave32 DPP BV=8 GDN recurrence on RDNA2/3/4
// (default 0 on RDNA2 where 1-launch 128-thread fused gdn_step_norm_t1_hip_kernel avoids +30 norm launches
// and achieves 100% 64B BF16 cache-line coalescing vs 25% on 8-col BV8).
static int gdn_hip_bv8_min_t_for_device() {
    static const int env_mode = [] {
        const char* v = std::getenv("SLENDER_GDN_BV8");
        if (v == nullptr || v[0] == '\0') return 0;
        if (v[0] == '0') return 0;
        const int n = std::atoi(v);
        return n >= 1 ? n : 1;
    }();
    if (env_mode <= 0 || !gdn_hip_rdna_w32_device()) return 0;
    return env_mode;
}
#endif

#if !defined(__HIPCC__)

__device__ __forceinline__ void gdn_cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}
__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template<int N>
__device__ __forceinline__ void gdn_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Double-buffered cp.async.cg pipelined GDN recurrence (SLENDER_GDN_W64_PIPE, WARPS in {1, 2, 4}, CH=4 tokens/stage).
// Unlocked for 8-row+ verify windows (and T>=2 with mode=8). Each warp handles 8 columns x 4 row-groups with exact
// r0+r1+r2+r3 intra-warp shuffle -> 0-ULP bitwise identical to gdn_step_norm_multi_kernel & gdn_step_split_kernel
// across both FP32 and BF16 (uint16_t) state storage.
template<typename StateT, int WARPS, int CH, bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 8 : 4) gdn_step_w64_pipe_kernel(
    StateT* state_, const float* hbuf_, int C, const float* gate_, const float* beta_, float* y_,
    int h_k, int h_v, int T, const int32_t* n_keep_, int t_out_begin) {
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must divide S/8=16");
    static_assert(CH == 4, "CH=4 matches 8 KiB SMEM double-buffered tile");
    __shared__ __align__(16) float sk[2][CH][S];
    __shared__ __align__(16) float sq[OUT ? 2 : 1][OUT ? CH : 1][OUT ? S : 1];

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = ((int) blockIdx.y * WARPS + warp) * GS_COLS8 + lc;
    const int qh = head % h_k;
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        const StateT* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base_ro[r * row_stride]);
    }

    pdl_wait();
    StateT* SLENDER_PDL_RESTRICT state = state_;
    const float* SLENDER_PDL_RESTRICT hbuf = hbuf_;
    const float* SLENDER_PDL_RESTRICT gate = gate_;
    const float* SLENDER_PDL_RESTRICT beta = beta_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const int32_t* SLENDER_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    StateT* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = gdn_state_load<StateT>(&base[r * row_stride]);
    }

    auto stage_chunk = [&](int buf, int t0) {
        constexpr int STEP = WARPS * 32;
#pragma unroll
        for (int idx = tid; idx < CH * 32; idx += STEP) {
            const int dt = idx >> 5;
            const int v4 = idx & 31;
            const int tt = t0 + dt;
            if (tt < n) {
                const float* ht = hbuf + (size_t) tt * C;
                gdn_cp_async_16b(&sk[buf][dt][v4 * 4], ht + qk + qh * S + v4 * 4);
                if constexpr (OUT) gdn_cp_async_16b(&sq[buf][dt][v4 * 4], ht + qh * S + v4 * 4);
            }
        }
        gdn_cp_async_commit();
    };

    const float inv_sqrt_s = rsqrtf((float) S);
    if (n > 0) {
        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < n; t0 += CH) {
            const int nxt = cur ^ 1;
            const bool has_next = (t0 + CH) < n;
            if (has_next) {
                stage_chunk(nxt, t0 + CH);
                gdn_cp_async_wait<1>();
            } else {
                gdn_cp_async_wait<0>();
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();

            const int c_len = (n - t0 < CH) ? (n - t0) : CH;
            float gv[CH], bv[CH], vv[CH];
#pragma unroll
            for (int dt = 0; dt < CH; ++dt) {
                if (dt < c_len) {
                    const int tt = t0 + dt;
                    gv[dt] = gate[(size_t) tt * h_v + head];
                    bv[dt] = beta[(size_t) tt * h_v + head];
                    vv[dt] = hbuf[(size_t) tt * C + 2 * qk + head * S + col];
                }
            }

            for (int dt = 0; dt < c_len; ++dt) {
                const int tt = t0 + dt;
                const float g = __expf(gv[dt]);
                const float* k_ptr = &sk[cur][dt][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r4 = 0; r4 < RPG / 4; ++r4) {
                    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                    kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
                    kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
                    kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
                    kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
                }
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (vv[dt] - g * kv_col) * bv[dt];
                if constexpr (OUT) {
                    const float* q_ptr = &sq[cur][dt][rg * RPG];
                    float o = 0.0f;
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                        o = fmaf(s[r4 * 4 + 3], qv4.w, o);
                    }
                    const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                    const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                    const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                    const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                    if (rg == 0 && tt >= t_out_begin)
                        y[(size_t) tt * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                } else {
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                    }
                }
            }
            if constexpr (WARPS > 1) __syncthreads();
            else __syncwarp();
            cur = nxt;
        }
    }
    pdl_trigger();
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if defined(__HIPCC__)
            StateT* dst = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
            asm volatile("" : "+v"(dst));
#pragma unroll
            for (int r = 0; r < RPG; ++r) {
                gdn_state_store<StateT>(dst, s[r]);
                dst += row_stride;
            }
#else
#pragma unroll
            for (int r = 0; r < RPG; ++r) gdn_state_store<StateT>(&base[r * row_stride], s[r]);
#endif
        }
    }
}

// 128-thread (4-warp, 0 dead warps) PDL-aware output norm: 0-ULP bit-exact match to gdn_out_norm_kernel.
template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_pdl_128_kernel(
    const float* z_, const float* gamma_, float eps, float* y_, int h_v, int T,
    const int32_t* n_keep_, int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    const float* SLENDER_PDL_RESTRICT z = z_;
    float* SLENDER_PDL_RESTRICT y = y_;
    const int32_t* SLENDER_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* SLENDER_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}

static bool gdn_sm80_binary_ok() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa0{}, fa1{};
        const bool ok =
            cudaFuncGetAttributes(&fa0, gdn_step_w64_pipe_kernel<float, 1, 4, true, true>) == cudaSuccess &&
            fa0.binaryVersion >= 80 && fa0.ptxVersion >= 80 &&
            cudaFuncGetAttributes(&fa1, gdn_step_split8_kernel<float, true, true>) == cudaSuccess &&
            fa1.binaryVersion >= 80 && fa1.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int gdn_w64_pipe_mode_for_device() {
    static const int env_mode = [] {
        const char* v = std::getenv("SLENDER_GDN_W64_PIPE");
        if (v == nullptr || v[0] == '\0') return -1;
        if (v[0] == '0') return 0;
        const int m = std::atoi(v);
        return (m == 1 || m == 2 || m == 4 || m == 8) ? m : 1;
    }();
    if (env_mode == 0 || !gdn_sm80_binary_ok()) return 0;
    if (env_mode > 0) return env_mode;
    return slender::qwen_defaults_026() ? 0 : 1;
}

static int gdn_dev_sms() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    static std::atomic<int> sms_cache[64];
    int sms = sms_cache[dev].load(std::memory_order_acquire);
    if (sms == 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            (void) cudaGetLastError();
            sms = -1;
        }
        sms_cache[dev].store(sms, std::memory_order_release);
    }
    return sms > 0 ? sms : 0;
}

static int gdn_bv8_min_t_for_device() {
    static const int env_mode = [] {
        const char* v = std::getenv("SLENDER_GDN_BV8");
        if (v == nullptr || v[0] == '\0') return -1;
        if (v[0] == '0') return 0;
        const int n = std::atoi(v);
        return n >= 1 ? n : 1;
    }();
    if (env_mode == 0 || !gdn_sm80_binary_ok()) return 0;
    if (env_mode > 0) return env_mode;
    if (slender::qwen_defaults_026()) return 0;
    // 32-CTA fused gdn_step_norm_multi fills 89% of 36-SM 5060 Ti in 1 launch (measured -0.43 ms vs 2-launch split8),
    // whereas >=48-SM cards (60-SM 4070 Ti: 47% idle SMs at 32 CTAs) benefit from 512-CTA split8 at T==1.
    return gdn_dev_sms() >= 48 ? 1 : 2;
}
#endif

__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = x[(size_t) t * n + i % n];
}

__global__ void hc_mean_streams_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[(size_t) c * n + i];
    out[i] = s / (float) hc;
}

__global__ void route_marginal_stats_kernel(const int32_t* __restrict__ ids, int n, int k, unsigned long long* acc) {
    const int r = threadIdx.x;
    if (r >= n) return;
    int fresh = 0;
    for (int j = 0; j < k; ++j) {
        const int32_t e = ids[r * k + j];
        bool seen = false;
        for (int j2 = 0; j2 < j && !seen; ++j2) seen = ids[r * k + j2] == e;
        for (int r2 = 0; r2 < r && !seen; ++r2)
            for (int j2 = 0; j2 < k && !seen; ++j2) seen = ids[r2 * k + j2] == e;
        if (!seen) ++fresh;
    }
    atomicAdd(acc + r, (unsigned long long) fresh);
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__global__ void __launch_bounds__(256) fetch_blobs_kernel(
    const unsigned long long* src, const int32_t* __restrict__ n,
    uint4* __restrict__ dst, long long per, const unsigned long long* __restrict__ dst2,
    unsigned long long* __restrict__ unify_ptr, int32_t* __restrict__ unify_start,
    int32_t* __restrict__ unify_counts, const int32_t* __restrict__ unify_start2,
    unsigned long long* rebase_ptr, uint32_t* done_cnt) {
    const int nb = *n;
    if (nb <= 0 || per <= 0) return;
    if (blockIdx.x == 0 && unify_ptr != nullptr && unify_counts != nullptr) {
        const int k = (int) threadIdx.x;
        const int n_hit = unify_counts[0];
        const unsigned long long base = (unsigned long long) (uintptr_t) dst;
        const unsigned long long bbytes = (unsigned long long) per << 4;
        if (k < nb) {
            const unsigned long long fp = (dst2 != nullptr && dst2[k] != 0ull)
                                              ? dst2[k]
                                              : (base + (unsigned long long) k * bbytes);
            unify_ptr[n_hit + k] = fp;
            unify_start[n_hit + 1 + k] = unify_start2[k + 1];
        }
        __syncthreads();
        if (k == 0) unify_counts[0] = n_hit + nb;
    }
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long) gridDim.x * blockDim.x;
    long long k, off, k_step, off_step;
    if (stride <= per) {
        k = 0;
        off = tid;
        k_step = 0;
        off_step = stride;
    } else {
        k = tid / per;
        off = tid - k * per;
        k_step = stride / per;
        off_step = stride - k_step * per;
    }
    long long kd = -1;
    const uint4* s = nullptr;
    uint4* d = nullptr;
    while (k < nb) {
        if (k != kd) {   // the blob's source & target, read once per blob a thread visits
            kd = k;
            s = (const uint4*) (uintptr_t) src[k];
            d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) (uintptr_t) dst2[k] : dst + k * per;
        }
        d[off] = s[off];
        k += k_step;
        off += off_step;
        if (off >= per) {
            off -= per;
            ++k;
        }
    }
    if (rebase_ptr != nullptr && done_cnt != nullptr) {
        __syncthreads();
        __shared__ int s_last;
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned int prev = atomicAdd(done_cnt, 1u);
            s_last = (prev == (unsigned int) gridDim.x - 1u) ? 1 : 0;
            if (s_last) atomicExch(done_cnt, 0u);
        }
        __syncthreads();
        if (s_last) {
            const unsigned long long base = (unsigned long long) (uintptr_t) dst;
            const unsigned long long bbytes = (unsigned long long) per << 4;
            for (int rk = (int) threadIdx.x; rk < nb; rk += (int) blockDim.x) {
                rebase_ptr[rk] = (dst2 != nullptr && dst2[rk] != 0ull)
                                     ? dst2[rk]
                                     : (base + (unsigned long long) rk * bbytes);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fetch_blobs_sized_kernel(
    const unsigned long long* src, const int32_t* __restrict__ n,
    uint4* __restrict__ dst, long long stride_u4,
    const unsigned long long* __restrict__ dst2,
    const uint32_t* __restrict__ bytes_per,
    unsigned long long* __restrict__ unify_ptr, int32_t* __restrict__ unify_start,
    int32_t* __restrict__ unify_counts, const int32_t* __restrict__ unify_start2,
    unsigned long long* rebase_ptr, uint32_t* done_cnt) {
    const int nb = *n;
    if (nb <= 0 || stride_u4 <= 0) return;
    if (blockIdx.x == 0 && unify_ptr != nullptr && unify_counts != nullptr) {
        const int k = (int) threadIdx.x;
        const int n_hit = unify_counts[0];
        const unsigned long long base = (unsigned long long) (uintptr_t) dst;
        const unsigned long long bbytes = (unsigned long long) stride_u4 << 4;
        if (k < nb) {
            const unsigned long long fp = (dst2 != nullptr && dst2[k] != 0ull)
                                              ? dst2[k]
                                              : (base + (unsigned long long) k * bbytes);
            unify_ptr[n_hit + k] = fp;
            unify_start[n_hit + 1 + k] = unify_start2[k + 1];
        }
        __syncthreads();
        if (k == 0) unify_counts[0] = n_hit + nb;
    }
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long) gridDim.x * blockDim.x;
    for (int k = 0; k < nb; ++k) {
        const uint32_t raw_b = bytes_per[k];
        const long long nbytes = raw_b > 0u ? (long long) raw_b : (stride_u4 << 4);
        const long long per_k = nbytes >> 4;
        const uint4* s = (const uint4*) (uintptr_t) src[k];
        uint4* d = dst2 != nullptr && dst2[k] != 0 ? (uint4*) (uintptr_t) dst2[k] : dst + (long long) k * stride_u4;
        for (long long off = tid; off < per_k; off += stride) d[off] = s[off];
        const long long tail_off = per_k << 4;
        if (tail_off < nbytes) {
            const uint8_t* sb = (const uint8_t*) s;
            uint8_t* db = (uint8_t*) d;
            for (long long b = tail_off + tid; b < nbytes; b += stride) db[b] = sb[b];
        }
    }
    if (rebase_ptr != nullptr && done_cnt != nullptr) {
        __syncthreads();
        __shared__ int s_last;
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned int prev = atomicAdd(done_cnt, 1u);
            s_last = (prev == (unsigned int) gridDim.x - 1u) ? 1 : 0;
            if (s_last) atomicExch(done_cnt, 0u);
        }
        __syncthreads();
        if (s_last) {
            const unsigned long long base = (unsigned long long) (uintptr_t) dst;
            const unsigned long long bbytes = (unsigned long long) stride_u4 << 4;
            for (int rk = (int) threadIdx.x; rk < nb; rk += (int) blockDim.x) {
                rebase_ptr[rk] = (dst2 != nullptr && dst2[rk] != 0ull)
                                     ? dst2[rk]
                                     : (base + (unsigned long long) rk * bbytes);
            }
        }
    }
}

__global__ void __launch_bounds__(256) fetch_blobs_lookahead_unified_kernel(
    const unsigned long long* p_ptr2, const unsigned long long* __restrict__ p_dst2,
    const int32_t* __restrict__ p_n2, const unsigned long long* __restrict__ la_src,
    const int32_t* __restrict__ la_n, unsigned long long la_stage_base, uint4* __restrict__ stage_dst,
    long long stride_u4, int staging_cap, int la_cap,
    const uint32_t* __restrict__ p_bytes2, unsigned long long* __restrict__ la_stats,
    unsigned long long* __restrict__ unify_ptr, int32_t* __restrict__ unify_start,
    int32_t* __restrict__ unify_counts, const int32_t* __restrict__ unify_start2,
    const int32_t* __restrict__ la_cap_dev,
    unsigned long long* rebase_ptr, uint32_t* done_cnt) {
    const int n2_raw = *p_n2;
    if (n2_raw <= 0 || stride_u4 <= 0) return;
    constexpr int kMaxJobs = 64;
    __shared__ unsigned long long s_src[kMaxJobs];
    __shared__ unsigned long long s_dst[kMaxJobs];
    __shared__ unsigned long long s_final[kMaxJobs];
    __shared__ uint32_t s_bytes[kMaxJobs];
    __shared__ int s_m;
    __shared__ int s_n2;

    if (threadIdx.x == 0) {
        int n2 = n2_raw;
        if (n2 > staging_cap) n2 = staging_cap;
        if (n2 > kMaxJobs) n2 = kMaxJobs;
        int ln = *la_n;
        if (ln < 0) ln = 0;
        if (ln > la_cap) ln = la_cap;
        const unsigned long long blob_bytes = (unsigned long long) stride_u4 << 4;
        const unsigned long long stage_base = (unsigned long long) (uintptr_t) stage_dst;
        const bool is_b0 = (blockIdx.x == 0);
        const int n_hit = (is_b0 && unify_counts != nullptr) ? unify_counts[0] : 0;
        int m = 0;
        unsigned long long hits = 0ull;
        unsigned long long d2d_admits = 0ull;
        for (int i = 0; i < n2; ++i) {
            const unsigned long long want = p_ptr2[i];
            const unsigned long long admit_dst = (p_dst2 != nullptr) ? p_dst2[i] : 0ull;
            const uint32_t exact_b = (p_bytes2 != nullptr && p_bytes2[i] > 0u)
                                         ? p_bytes2[i]
                                         : (uint32_t) blob_bytes;
            int hit = -1;
            if (want != 0ull) {
                for (int s = 0; s < ln; ++s) {
                    if (la_src[s] == want) { hit = s; break; }
                }
            }
            unsigned long long final_ptr = 0ull;
            if (hit >= 0) {
                const unsigned long long la_ptr =
                    la_stage_base + (unsigned long long) hit * blob_bytes;
                ++hits;
                if (admit_dst == 0ull) {
                    final_ptr = la_ptr;
                } else {
                    s_src[m] = la_ptr;
                    s_dst[m] = admit_dst;
                    s_bytes[m] = exact_b;
                    final_ptr = admit_dst;
                    ++m;
                    ++d2d_admits;
                }
            } else {
                const unsigned long long dst_addr =
                    (admit_dst != 0ull) ? admit_dst : (stage_base + (unsigned long long) m * blob_bytes);
                s_src[m] = want;
                s_dst[m] = dst_addr;
                s_bytes[m] = exact_b;
                final_ptr = dst_addr;
                ++m;
            }
            s_final[i] = final_ptr;
            if (is_b0 && unify_ptr != nullptr) {
                unify_ptr[n_hit + i] = final_ptr;
                unify_start[n_hit + 1 + i] = unify_start2[i + 1];
            }
        }
        if (is_b0 && unify_counts != nullptr) {
            unify_counts[0] = n_hit + n2;
        }
        if (is_b0 && la_stats != nullptr && (la_cap_dev == nullptr || *la_cap_dev > 0)) {
            if (hits > 0ull) atomicAdd(&la_stats[1], hits);
            atomicAdd(&la_stats[2], (unsigned long long) n2);
            if (d2d_admits > 0ull) atomicAdd(&la_stats[3], d2d_admits);
        }
        s_m = m;
        s_n2 = n2;
    }
    __syncthreads();
    const int nb = s_m;
    const long long tid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long) gridDim.x * blockDim.x;
    for (int k = 0; k < nb; ++k) {
        const long long nbytes = (long long) s_bytes[k];
        const long long per_k = nbytes >> 4;
        const uint4* s = (const uint4*) (uintptr_t) s_src[k];
        uint4* d = (uint4*) (uintptr_t) s_dst[k];
        for (long long off = tid; off < per_k; off += stride) d[off] = s[off];
        const long long tail_off = per_k << 4;
        if (tail_off < nbytes) {
            const uint8_t* sb = (const uint8_t*) s;
            uint8_t* db = (uint8_t*) d;
            for (long long b = tail_off + tid; b < nbytes; b += stride) db[b] = sb[b];
        }
    }
    if (rebase_ptr != nullptr && done_cnt != nullptr) {
        __syncthreads();
        __shared__ int s_last;
        if (threadIdx.x == 0) {
            __threadfence();
            const unsigned int prev = atomicAdd(done_cnt, 1u);
            s_last = (prev == (unsigned int) gridDim.x - 1u) ? 1 : 0;
            if (s_last) atomicExch(done_cnt, 0u);
        }
        __syncthreads();
        if (s_last) {
            for (int rk = (int) threadIdx.x; rk < s_n2; rk += (int) blockDim.x) {
                rebase_ptr[rk] = s_final[rk];
            }
        }
    }
}

__global__ void res_patch_kernel(int32_t* __restrict__ table, const volatile int32_t* pairs, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[pairs[2 * k]] = pairs[2 * k + 1];
}

__global__ void u64_patch_kernel(unsigned long long* __restrict__ table, const volatile int32_t* idx,
                                 const volatile unsigned long long* vals, int n) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) table[idx[k]] = vals[k];
}

__global__ void __launch_bounds__(128) rebase_ptrs_kernel(
    unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes,
    const unsigned long long* dst2,
    unsigned long long* unify_ptr, int32_t* unify_start,
    int32_t* unify_counts, const int32_t* unify_start2) {
    const int n2 = *n;
    const int k = (int) threadIdx.x;
    const int n_hit = (unify_counts != nullptr) ? unify_counts[0] : 0;
    if (k < n2) {
        const unsigned long long fp =
            (dst2 != nullptr && dst2[k] != 0ull)
                ? dst2[k]
                : base + (unsigned long long) k * (unsigned long long) bytes;
        ptr[k] = fp;
        if (unify_ptr != nullptr) {
            unify_ptr[n_hit + k] = fp;
            unify_start[n_hit + 1 + k] = unify_start2[k + 1];
        }
    }
    __syncthreads();
    if (k == 0 && unify_counts != nullptr && n2 > 0) {
        unify_counts[0] = n_hit + n2;
    }
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * hc) return;
    R[(size_t) t * n * hc + i] = h[(size_t) t * n * hc + i] + e[(size_t) t * n + i % n];
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

// E = the widest element the row size divides into (16, 4 or 1 bytes): a Q6_K head row of 2560 values is 2100 bytes
template<typename E>
__global__ void gather_rows_kernel(const E* __restrict__ src, long long row_e, const int32_t* __restrict__ ids,
                                   long long n, E* __restrict__ dst) {
    const long long total = n * row_e;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / row_e, o = i - r * row_e;
        dst[i] = src[(long long) ids[r] * row_e + o];
    }
}

__global__ void map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = threadIdx.x;
    if (i < n) ids[i] = table[ids[i]];
}

__global__ void row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ float part[32];
    const int t = blockIdx.x;
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[ids[t]];
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = threadIdx.x; i < n_vocab; i += blockDim.x) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = 1.0f / tot;
    }
}

template <bool HAS_COND>
__global__ void mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs,
                                  float* out_p, const int32_t* __restrict__ dvocab_map,
                                  unsigned long long cond_handle, const float* min_p_dev) {
    const int row = *row_dev;
    if (R_dst != nullptr && R_src != nullptr && stride > 0) {
        const float* src = R_src + (size_t) row * (size_t) stride;
        if ((stride & 3) == 0 && ((uintptr_t) R_dst & 15u) == 0 && ((uintptr_t) src & 15u) == 0) {
            const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);
            float4* __restrict__ dst4 = reinterpret_cast<float4*>(R_dst);
            const int64_t stride4 = stride >> 2;
            for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride4;
                 i += (int64_t) gridDim.x * blockDim.x)
                dst4[i] = src4[i];
        } else {
            for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < stride;
                 i += (int64_t) gridDim.x * blockDim.x)
                R_dst[i] = src[i];
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int32_t tok = ids[row];
        if (dvocab_map != nullptr) tok = dvocab_map[tok];
        if (tok_dst != nullptr) *tok_dst = tok;
        float p = 1.0f;
        if (probs != nullptr) {
            p = probs[row];
            if (out_p != nullptr) ((volatile float*) out_p)[j] = p;
        }
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if constexpr (HAS_COND) {
            unsigned int go = 1u;
            if (min_p_dev != nullptr) {
                const volatile float* mp = (const volatile float*) min_p_dev;
                const float m0 = mp[0];
                if (m0 < 0.0f && j >= 0 && j < 7) {
                    // Multi-step + cumulative rule mode (SLENDER_SPEC_COST=1 / chain_rule_):
                    //   mp[1 + j] = per-step probability floor at step j
                    //   mp[8 + j] = cumulative product floor prod_{i<=j} p_i at step j
                    const float sthr = mp[1 + j];
                    const float cthr = mp[8 + j];
                    float cum = p;
                    if (cthr > 0.0f && out_p != nullptr) {
                        for (int i = 0; i < j; ++i) cum *= ((const volatile float*) out_p)[i];
                    }
                    go = ((sthr <= 0.0f || p >= sthr) && (cthr <= 0.0f || cum >= cthr)) ? 1u : 0u;
                } else {
                    go = (m0 <= 0.0f || p >= m0) ? 1u : 0u;
                }
            }
            cudaGraphSetConditional((cudaGraphConditionalHandle) cond_handle, go);
        }
#else
        (void) cond_handle;
        (void) min_p_dev;
#endif
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}

}  // namespace

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                 void* stream, const unsigned long long* dst2, const uint32_t* bytes_per) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs: blob size must be a multiple of 16\n"); std::exit(1); }
#if defined(__HIPCC__)
    constexpr int kFetchBlocks = 32;
#else
    constexpr int kFetchBlocks = 64;
#endif
    if (bytes_per != nullptr) {
        fetch_blobs_sized_kernel<<<kFetchBlocks, 256, 0, (cudaStream_t) stream>>>(
            src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2, bytes_per,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        fetch_blobs_kernel<<<kFetchBlocks, 256, 0, (cudaStream_t) stream>>>(
            src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
    check("fetch_blobs");
}

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    fetch_blobs(src, n, dst, blob_bytes, cap, stream, nullptr, nullptr);
}

void fetch_blobs_narrow(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap,
                        int grid_blocks, void* stream, const unsigned long long* dst2, const uint32_t* bytes_per,
                        unsigned long long* unify_ptr, int32_t* unify_start,
                        int32_t* unify_counts, const int32_t* unify_start2,
                        unsigned long long* rebase_ptr, uint32_t* done_cnt) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs_narrow: blob size must be a multiple of 16\n"); std::exit(1); }
    const int blocks = grid_blocks > 0 ? grid_blocks : 16;
    if (bytes_per != nullptr) {
        fetch_blobs_sized_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2, bytes_per,
            unify_ptr, unify_start, unify_counts, unify_start2, rebase_ptr, done_cnt);
    } else {
        fetch_blobs_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
            src, n, (uint4*) dst, (long long) (blob_bytes / 16), dst2,
            unify_ptr, unify_start, unify_counts, unify_start2, rebase_ptr, done_cnt);
    }
    check("fetch_blobs_narrow");
}

void fetch_blobs_lookahead_unified(const unsigned long long* p_ptr2, const unsigned long long* p_dst2,
                                   const int32_t* p_n2, const unsigned long long* la_src, const int32_t* la_n,
                                   const uint8_t* la_stage, uint8_t* stage, int64_t blob_bytes,
                                   int staging_cap, int la_cap, int grid_blocks,
                                   const uint32_t* p_bytes2, unsigned long long* la_stats,
                                   unsigned long long* unify_ptr, int32_t* unify_start,
                                   int32_t* unify_counts, const int32_t* unify_start2,
                                   const int32_t* la_cap_dev, void* stream,
                                   unsigned long long* rebase_ptr, uint32_t* done_cnt) {
    if (staging_cap <= 0) return;
    if (blob_bytes % 16 != 0) { std::fprintf(stderr, "fetch_blobs_lookahead_unified: blob size must be a multiple of 16\n"); std::exit(1); }
    const int blocks = grid_blocks > 0 ? grid_blocks : 8;
    fetch_blobs_lookahead_unified_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        p_ptr2, p_dst2, p_n2, la_src, la_n, (unsigned long long) (uintptr_t) la_stage, (uint4*) stage,
        (long long) (blob_bytes / 16), staging_cap, la_cap, p_bytes2, la_stats,
        unify_ptr, unify_start, unify_counts, unify_start2, la_cap_dev, rebase_ptr, done_cnt);
    check("fetch_blobs_lookahead_unified");
}

void res_patch(int32_t* table, const int32_t* pairs, int n, void* stream) {
    if (n <= 0) return;
    res_patch_kernel<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, (cudaStream_t) stream>>>(table, pairs, n);
    check("res_patch");
}

void u64_patch(unsigned long long* table, const int32_t* idx, const unsigned long long* vals, int n, void* stream) {
    if (n <= 0) return;
    u64_patch_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(table, idx, vals, n);
    check("u64_patch");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream,
                 const unsigned long long* dst2,
                 unsigned long long* unify_ptr, int32_t* unify_start,
                 int32_t* unify_counts, const int32_t* unify_start2) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(
        ptr, n, (unsigned long long) base, (long long) blob_bytes, dst2,
        unify_ptr, unify_start, unify_counts, unify_start2);
    check("rebase_ptrs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs(ptr, n, base, blob_bytes, stream, nullptr, nullptr, nullptr, nullptr, nullptr);
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { std::fprintf(stderr, "ident_hits: n out of range\n"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, float* c, int64_t c_n) {
    const int64_t row = *row_dev;
    if (row == 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = i0; i < a_n; i += st) a[i] = a[row * a_n + i];
    for (int64_t i = i0; i < b_n; i += st) b[i] = b[row * b_n + i];
    for (int64_t i = i0; i < c_n; i += st) c[i] = c[row * c_n + i];
}
}  // namespace

void copy_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n, float* c, int64_t c_n,
                       void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(row_dev, a, a_n, b, b_n, c, c_n);
    check("copy_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p,
                const int32_t* dvocab_map, unsigned long long cond_handle, const float* min_p_dev) {
    const unsigned threads = (R_dst != nullptr && R_src != nullptr && R_stride > 0) ? 256u : 1u;
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (cond_handle != 0ull && min_p_dev != nullptr) {
        mtp_select_kernel<true><<<1, threads, 0, (cudaStream_t) stream>>>(
            R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j, probs, out_p, dvocab_map, cond_handle, min_p_dev);
        check("mtp_select");
        return;
    }
#endif
    mtp_select_kernel<false><<<1, threads, 0, (cudaStream_t) stream>>>(
        R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j, probs, out_p, dvocab_map, 0ull, nullptr);
    check("mtp_select");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j, stream, probs, out_p, nullptr, 0ull, nullptr);
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void gather_rows(const uint8_t* src, int64_t row_bytes, const int32_t* ids, int64_t n, uint8_t* dst, void* stream) {
    cudaStream_t s = (cudaStream_t) stream;
    if (row_bytes % 16 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint4*) src, row_bytes / 16, ids, n, (uint4*) dst);
    else if (row_bytes % 4 == 0)
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>((const uint32_t*) src, row_bytes / 4, ids, n, (uint32_t*) dst);
    else
        gather_rows_kernel<<<48 * 8, 256, 0, s>>>(src, row_bytes, ids, n, dst);
    check("gather_rows");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    map_ids_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    row_top_prob_kernel<<<n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}

#if !defined(SLENDER_HIP_GFX906)   // wave32 kernels (CUDA and RDNA HIP; wave64 gfx906 keeps the one-block kernels)
namespace {

#if defined(__HIPCC__)
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // RDNA HIP (#3264): single-warp blocks, no block barrier
#else
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // 32 single-warp CTAs: 4x SM occupancy, 0 __syncthreads, 0-ULP bitwise equal to row_top_prob
#endif

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        arg_take(ov, oi, bv, bi);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            arg_take(ov, oi, bv, bi);
        }
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
__global__ void argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, ArgRow* __restrict__ rows,
                                   int32_t* out) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
        const float s = l[v];
        if (s > bv) { bv = s; bi = v; }
    }
    arg_block(bv, bi, n);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
    }
    arg_block(bv, bi, n);
    if (threadIdx.x == 0) {
        out[row] = bi < n ? bi : 0;   // no value above -inf: 0, as the one-block kernel
        *counter = 0;
    }
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
__global__ void row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[ids[row]];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = 0.0f;
#if defined(__HIPCC__)
#pragma unroll 8
#endif
    for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    if (blockDim.x > 32) __syncthreads();
    if (threadIdx.x != 0) return;
    __threadfence();
    if (atomicAdd(&rows[row].counter, 1u) != (unsigned) (gridDim.x - 1)) return;
    __threadfence();
    float tot = 0.0f;
    for (int w = 0; w < 32; ++w) tot += ((volatile const float*) parts)[w];
    probs[row] = 1.0f / tot;
    rows[row].counter = 0;
}

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, (ArgRow*) scratch, out);
    check("argmax_rows");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0) return;
    row_top_prob_split_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, (cudaStream_t) stream>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch);
    check("row_top_prob_split");
}
#else
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
#endif

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

bool multi_block_head_ops() {
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_MULTI_BLOCK_ARGMAX");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4: the only HIP target #3264 was run on), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && slender::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1;
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(SLENDER_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_ARGMAX_ROWS");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && slender::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1 && multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with SLENDER_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // SLENDER_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("SLENDER_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
#endif
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

namespace {
// window_ids with a floor read from (mapped) memory when the kernel RUNS: the captured graph keeps the pointer, the
// value changes between sessions.  A floor of 0 gives window_ids' selection exactly (slender::kernels::window_start).
__global__ void window_ids_floor_kernel(int32_t* steps, int window, int32_t* ids, long long stride,
                                        const volatile int32_t* floor_cell) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = slender::kernels::window_start(n_kv, window, *floor_cell);
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids_floor(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, const int32_t* floor_cell,
                      void* stream) {
    window_ids_floor_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride,
                                                                                    floor_cell);
    check("window_ids_floor");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    dense_steps_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_batch(const GdnConvL2BatchArgs& args, const float* qkv, const float* conv_w, float* h,
                       int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (args.n_groups < 1 || args.n_groups > kGdnMaxGroups || !qkv || !conv_w || !h || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_batch: invalid arguments\n");
        std::exit(1);
    }
    int max_rows = 1;
    for (int gi = 0; gi < args.n_groups; ++gi) {
        if (!args.conv_state[gi] || args.n_rows[gi] < 1 || args.n_rows[gi] > kVerifyMaxT ||
            (commit && args.n_rows[gi] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_batch: invalid group %d\n", gi);
            std::exit(1);
        }
        if (args.n_rows[gi] > max_rows) max_rows = args.n_rows[gi];
    }
    const dim3 grid((unsigned) (channels / S), (unsigned) max_rows, (unsigned) args.n_groups);
    gdn_conv_l2_batch_kernel<<<grid, S, 0, (cudaStream_t) stream>>>(args, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_batch");
}

void gdn_conv_commit_batch(const GdnConvCommitBatchArgs& args, const float* qkv, int channels, void* stream) {
    if (args.n_groups < 1 || args.n_groups > kGdnMaxGroups || !qkv || channels <= 0) {
        std::fprintf(stderr, "gdn_conv_commit_batch: invalid arguments\n");
        std::exit(1);
    }
    for (int gi = 0; gi < args.n_groups; ++gi) {
        if (!args.conv_state[gi] || !args.n_keep[gi]) {
            std::fprintf(stderr, "gdn_conv_commit_batch: invalid group %d\n", gi);
            std::exit(1);
        }
    }
    const dim3 grid((unsigned) ((channels + 255) / 256), (unsigned) args.n_groups);
    gdn_conv_commit_batch_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(args, qkv, channels);
    check("gdn_conv_commit_batch");
}

void kv_append_q8_batch(const KvAppendQ8BatchArgs& args, const int32_t* step, int step_stride,
                        const float* kcur, const float* vcur, int cur_stride, const QsaShapes& s,
                        int planes, void* stream) {
    if (args.n < 1 || args.n > kGdnMaxGroups || (planes != 1 && planes != 2) ||
        s.head_dim % KV_Q8_GROUP != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_append_q8_batch: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / KV_Q8_GROUP), (unsigned) (args.n * planes));
    kv_append_q8_batch_kernel<<<grid, KV_Q8_GROUP, 0, (cudaStream_t) stream>>>(
        args, step, step_stride, kcur, vcur, cur_stride, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, planes);
    check("kv_append_q8_batch");
}

void kv_append_q4_batch(const KvAppendQ4BatchArgs& args, const int32_t* step, int step_stride,
                        const float* kcur, const float* vcur, const QsaShapes& s, int planes, void* stream) {
    if (args.n < 1 || args.n > kGdnMaxGroups || (planes != 1 && planes != 2) ||
        s.head_dim != 256 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_append_q4_batch: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / QK4_0), (unsigned) (args.n * planes));
    kv_append_q4_batch_kernel<<<grid, 32, 0, (cudaStream_t) stream>>>(
        args, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_q4_batch");
}

void kv_append_nvfp4_batch(const KvAppendNvfp4BatchArgs& args, const int32_t* step, int step_stride,
                           const float* kcur, const float* vcur, const QsaShapes& s, int planes, void* stream) {
    if (args.n < 1 || args.n > kGdnMaxGroups || (planes != 1 && planes != 2) ||
        s.head_dim <= 0 || (s.head_dim % 32) != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_append_nvfp4_batch: invalid arguments\n");
        std::exit(1);
    }
    const int threads = (s.head_dim / 2 < 32) ? 32 : (int) (s.head_dim / 2);
    const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (args.n * planes));
    kv_append_nvfp4_batch_kernel<<<grid, (unsigned) threads, 0, (cudaStream_t) stream>>>(
        args, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_nvfp4_batch");
}

void kv_append_f16_batch(const KvAppendF16BatchArgs& args, const int32_t* step, int step_stride,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    if (args.n < 1 || args.n > kGdnMaxGroups || s.n_head_kv <= 0 || s.head_dim <= 0 || s.page_size <= 0) {
        std::fprintf(stderr, "kv_append_f16_batch: invalid arguments\n");
        std::exit(1);
    }
    const unsigned bx = (unsigned) ((s.n_head_kv * s.head_dim + 127) / 128);
    kv_append_f16_batch_kernel<<<dim3(bx, (unsigned) args.n), 128, 0, (cudaStream_t) stream>>>(
        args, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_f16_batch");
}

void qsa_idx_append_batch(const QsaIdxAppendBatchArgs& args, const float* raw, int pos_stride,
                          int32_t pos_base, const float* gamma, float epsilon, const QsaShapes& s,
                          const RopeScaling& scaling, void* stream) {
    if (args.n_groups < 1 || args.n_groups > kGdnMaxGroups || !raw || !gamma || !stream ||
        s.idx_dim != kIdxD || s.idx_block != kIdxR || s.n_rot != kIdxRot ||
        pos_base < 0 || pos_base % kIdxR != 0 || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr) {
        std::fprintf(stderr, "qsa_idx_append_batch: invalid arguments\n");
        std::exit(1);
    }
    for (int gi = 0; gi < args.n_groups; ++gi) {
        if (!args.tail[gi] || !args.dead[gi] || !args.pooled[gi] || !args.block_pos[gi] || !args.pos_dev[gi] ||
            args.n_rows[gi] < 1 || args.max_cells[gi] < 1 || (int64_t) pos_base + args.max_cells[gi] > INT32_MAX) {
            std::fprintf(stderr, "qsa_idx_append_batch: invalid group %d\n", gi);
            std::exit(1);
        }
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / kIdxRot);
    const RopeKernelArgs k = scaling.kernel_args(kIdxRot);
    const RopeTab rt = rope_table_for(scaling);
    const cudaStream_t st = (cudaStream_t) stream;
    if (rt.cos != nullptr)
        qsa_idx_append_batch_kernel<true><<<(unsigned) args.n_groups, kIdxThreads, 0, st>>>(
            args, raw, pos_stride, pos_base, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    else
        qsa_idx_append_batch_kernel<false><<<(unsigned) args.n_groups, kIdxThreads, 0, st>>>(
            args, raw, pos_stride, pos_base, gamma, epsilon, theta_scale, k.freq_scale,
            k.corr_low, k.corr_high, k.ext_factor, k.attn_factor, mrope_table(), rt);
    check("qsa_idx_append_batch");
}

namespace {
template <int N, int H>
void ple_postops_batch_slots_impl(const PleHistBatchArgs& args, float* key, float* hidden, const float* value,
                                  const PleWeights& w, float* query_norm, float* gated, float* gate,
                                  int n_tok, float* snap, void* stream) {
    constexpr int D = N * H;
    static_assert(D % 256 == 0, "D must be a multiple of 256");
    cudaStream_t st = (cudaStream_t) stream;
    const unsigned rows = (unsigned) n_tok * H;
    const unsigned blocks = (unsigned) (((size_t) n_tok * D + 255) / 256);
    native_gr_rms_norm_weighted_multi(key, w.norm_key, key, N, H, n_tok, NG_RMS_EPS, stream);
    native_gr_rms_norm_weighted_multi(hidden, w.norm_query, query_norm, N, H, n_tok, NG_RMS_EPS, stream);
    ple_gate_batch_kernel<N><<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt((float) N));
    ple_broadcast_batch_kernel<N, H><<<blocks, 256, 0, st>>>(value, gate, gated, n_tok);
    check("ple_postops_batch_slots (gate+broadcast)");
    native_gr_rms_norm_weighted_multi(gated, w.norm_conv, query_norm, N, H, n_tok, NG_RMS_EPS, stream);
    ple_conv_residual_hist_batch_kernel<N, H><<<dim3((unsigned) (D / 256), (unsigned) args.n_groups), 256, 0, st>>>(
        args, query_norm, w.conv1d_f16, hidden, gated, snap);
    check("ple_postops_batch_slots (conv+hist)");
}
}  // namespace

void ple_postops_batch_slots(const PleHistBatchArgs& args, float* key, float* hidden, const float* value,
                             const PleWeights& w, float* query_norm, float* gated, float* gate,
                             int n_tok, float* snap, void* stream) {
    if (args.n_groups < 1 || args.n_groups > kGdnMaxGroups || n_tok < 1 || n_tok > kVerifyMaxT ||
        !key || !hidden || !value || !query_norm || !gated || !gate || !stream) {
        std::fprintf(stderr, "ple_postops_batch_slots: invalid arguments\n");
        std::exit(1);
    }
    for (int gi = 0; gi < args.n_groups; ++gi) {
        if (!args.hist[gi] || args.n_rows[gi] < 1 || args.row0[gi] < 0 || args.row0[gi] + args.n_rows[gi] > n_tok) {
            std::fprintf(stderr, "ple_postops_batch_slots: invalid group %d\n", gi);
            std::exit(1);
        }
    }
    const int n_embd = w.n_embd > 0 ? w.n_embd : NG_N_EMBD;
    if (n_embd == 2048)
        ple_postops_batch_slots_impl<2048, 4>(args, key, hidden, value, w, query_norm, gated, gate, n_tok, snap, stream);
    else if (n_embd == 2560)
        ple_postops_batch_slots_impl<2560, 4>(args, key, hidden, value, w, query_norm, gated, gate, n_tok, snap, stream);
    else {
        std::fprintf(stderr, "ple_postops_batch_slots: unsupported n_embd=%d\n", n_embd);
        std::exit(1);
    }
}

// BW-DENSE SLENDER_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for 12.0 and 8.9 cards, else off; the variable wins)
static int gdn_ab_fast();

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    const int fast = gdn_ab_fast();
#if !defined(__HIPCC__)
    switch (n_tok) {
        case 1: launch_pdl(gdn_conv_ab_kernel<1, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 2: launch_pdl(gdn_conv_ab_kernel<2, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 3: launch_pdl(gdn_conv_ab_kernel<3, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 4: launch_pdl(gdn_conv_ab_kernel<4, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 5: launch_pdl(gdn_conv_ab_kernel<5, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 6: launch_pdl(gdn_conv_ab_kernel<6, true>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 7: case 8: launch_pdl(gdn_conv_ab_kernel<kVerifyNarrowT, false>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        default: launch_pdl(gdn_conv_ab_kernel<kVerifyMaxT, false>, grid, dim3(S), 0, st, conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
    }
#else
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 7: case 8: gdn_conv_ab_kernel<kVerifyNarrowT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        default: gdn_conv_ab_kernel<kVerifyMaxT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
    }
#endif
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream,
                       bool state_bf16) {
    // Under SLENDER_GDN_SPLIT=1, prefer per-layer gdn_state_replay_kernel<StateT, 8> for n_max <= kVerifyMaxT
    // (batched gdn_step_commit_layers_kernel launches 5,760-6,912 CTAs with no prefetching, starving concurrent
    // DFlash2 drafting and running slower per layer on 12 GB cards). Keep batched commit for n_max > kVerifyMaxT
    // (where gdn_step_norm_multi cannot run under split) or when explicitly forced via SLENDER_GDN_COMMIT_SPLIT=1;
    // keep SLENDER_GDN_COMMIT_SPLIT=0 and SLENDER_DBG_GDN=1 as opt-outs.
    static const bool force_batched = [] {
        const char* cs = std::getenv("SLENDER_GDN_COMMIT_SPLIT");
        return cs && cs[0] == '1';
    }();
    static const bool per_layer = [] {
        const char* cs = std::getenv("SLENDER_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("SLENDER_DBG_GDN");
        return (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
    }();
    static const bool split_env = [] {
        const char* sp = std::getenv("SLENDER_GDN_SPLIT");
        return sp && sp[0] == '1';
    }();
    const bool split_per_layer = !force_batched && split_env && n_max <= kVerifyMaxT;
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || split_per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT ||
        n_keep == nullptr || h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    if (state_bf16) {
        gdn_step_commit_layers_kernel<uint16_t><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride,
            h_k, h_v, n_keep);
    } else {
        gdn_step_commit_layers_kernel<float><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride,
            h_k, h_v, n_keep);
    }
    check("gdn_commit_layers");
    return true;
}

void verify_gdn_recover_commit(void* state, const float* corr, const float* k_norm, int k_stride, int k_offset,
                               const float* decay, int h_k, int h_v, int n_max, const int32_t* n_acc_dev,
                               void* stream, bool state_bf16, bool decay_is_log) {
    if (!state || !corr || !k_norm || !decay || !n_acc_dev || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 ||
        n_max < 1 || n_max > kVerifyLongT || k_stride < k_offset + h_k * S || k_offset < 0) {
        std::fprintf(stderr, "verify_gdn_recover_commit: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid((unsigned) h_v, 4u, 1u);
    if (state_bf16) {
        if (decay_is_log)
            gdn_recover_commit_kernel<uint16_t, true><<<grid, 128, 0, st>>>(
                state, 0, corr, 0, k_norm, 0, k_stride, k_offset, decay, 0, h_k, h_v, n_max, n_acc_dev);
        else
            gdn_recover_commit_kernel<uint16_t, false><<<grid, 128, 0, st>>>(
                state, 0, corr, 0, k_norm, 0, k_stride, k_offset, decay, 0, h_k, h_v, n_max, n_acc_dev);
    } else {
        if (decay_is_log)
            gdn_recover_commit_kernel<float, true><<<grid, 128, 0, st>>>(
                state, 0, corr, 0, k_norm, 0, k_stride, k_offset, decay, 0, h_k, h_v, n_max, n_acc_dev);
        else
            gdn_recover_commit_kernel<float, false><<<grid, 128, 0, st>>>(
                state, 0, corr, 0, k_norm, 0, k_stride, k_offset, decay, 0, h_k, h_v, n_max, n_acc_dev);
    }
    check("verify_gdn_recover_commit");
}

void verify_gdn_recover_commit_layers(void* state, int64_t state_stride_bytes, int64_t conv_off_bytes,
                                      const float* qkv, int64_t qkv_stride,
                                      const float* corr, int64_t corr_stride,
                                      const float* k_norm, int64_t k_layer_stride, int k_row_stride, int k_offset,
                                      const float* decay, int64_t decay_stride,
                                      int conv_channels, int h_k, int h_v, int n_max, int n_layers,
                                      const int32_t* n_acc_dev, void* stream,
                                      bool state_bf16, bool decay_is_log) {
    if (!state || !qkv || !corr || !k_norm || !decay || !n_acc_dev || n_layers <= 0 || n_layers > 65535 ||
        h_k <= 0 || h_v <= 0 || h_v % h_k != 0 || n_max < 1 || n_max > kVerifyLongT ||
        conv_channels <= 0 || (state_stride_bytes & 3) != 0 || (conv_off_bytes & 3) != 0 ||
        k_row_stride < k_offset + h_k * S || k_offset < 0) {
        std::fprintf(stderr, "verify_gdn_recover_commit_layers: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    float* conv0 = reinterpret_cast<float*>(static_cast<uint8_t*>(state) + conv_off_bytes);
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        conv0, (long long) (state_stride_bytes / 4), qkv, (long long) qkv_stride, conv_channels, n_acc_dev);
    const dim3 grid((unsigned) h_v, 4u, (unsigned) n_layers);
    if (state_bf16) {
        if (decay_is_log)
            gdn_recover_commit_kernel<uint16_t, true><<<grid, 128, 0, st>>>(
                state, (long long) state_stride_bytes, corr, (long long) corr_stride,
                k_norm, (long long) k_layer_stride, k_row_stride, k_offset,
                decay, (long long) decay_stride, h_k, h_v, n_max, n_acc_dev);
        else
            gdn_recover_commit_kernel<uint16_t, false><<<grid, 128, 0, st>>>(
                state, (long long) state_stride_bytes, corr, (long long) corr_stride,
                k_norm, (long long) k_layer_stride, k_row_stride, k_offset,
                decay, (long long) decay_stride, h_k, h_v, n_max, n_acc_dev);
    } else {
        if (decay_is_log)
            gdn_recover_commit_kernel<float, true><<<grid, 128, 0, st>>>(
                state, (long long) state_stride_bytes, corr, (long long) corr_stride,
                k_norm, (long long) k_layer_stride, k_row_stride, k_offset,
                decay, (long long) decay_stride, h_k, h_v, n_max, n_acc_dev);
        else
            gdn_recover_commit_kernel<float, false><<<grid, 128, 0, st>>>(
                state, (long long) state_stride_bytes, corr, (long long) corr_stride,
                k_norm, (long long) k_layer_stride, k_row_stride, k_offset,
                decay, (long long) decay_stride, h_k, h_v, n_max, n_acc_dev);
    }
    check("verify_gdn_recover_commit_layers");
}

// BW-DENSE SLENDER_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for 12.0 and 8.9 cards, else off; the variable wins)
static int gdn_ab_fast() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("SLENDER_SMALL_UNR");
    if (e != nullptr) return (std::atoi(e) >> 1) & 1;
#if defined(__HIPCC__)
    return 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? ((slender::small_unr_default(ma, mi) >> 1) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 7: case 8: gdn_ab_multi_kernel<kVerifyNarrowT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        default: gdn_ab_multi_kernel<kVerifyMaxT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
    }
    check("gdn_ab_multi");
}

namespace {
template <typename StateT>
void gdn_step_norm_groups_t(const GdnGroups& groups, const float* h, int conv_channels, const float* gate,
                            const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                            int h_v, bool commit, void* stream, float* corr_out) {
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    cudaStream_t cs = (cudaStream_t) stream;
    if (commit) {
        gdn_step_norm_multi_kernel<StateT, false, false, false><<<g1, b1, 0, cs>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups, nullptr);
    } else if (corr_out != nullptr) {
        gdn_step_norm_multi_kernel<StateT, true, false, true><<<g1, b1, 0, cs>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups, corr_out);
    } else {
        gdn_step_norm_multi_kernel<StateT, true, false, false><<<g1, b1, 0, cs>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups, nullptr);
    }
}

template <typename StateT>
void gdn_step_norm_multi_t(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                           const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                           const int32_t* n_keep, void* stream, int t_out_begin, GdnQ81* xq, float* corr_out) {
    static const bool split = [] { const char* v = std::getenv("SLENDER_GDN_SPLIT"); return v && v[0] == '1'; }();
    cudaStream_t cs = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (corr_out == nullptr && (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0)) {
        // SLENDER_GDN_W64_PIPE / SLENDER_GDN_W64_PIPE: 0-ULP bit-exact double-buffered cp.async.cg GDN recurrence
        // + 128-thread PDL output norm (unlocked for 8-row+ verify windows on sm_80+ CUDA; =8 applies to T>=2).
        const int w64_pipe_mode = gdn_w64_pipe_mode_for_device();
        const int pipe_min_t = (w64_pipe_mode == 8) ? 2 : 8;
        if (w64_pipe_mode > 0 && n_tok >= pipe_min_t && n_tok <= kVerifyMaxT) {
            const bool want_out = (t_out_begin < n_tok);
            const bool ro_state = (n_keep == nullptr);
            auto launch_pipe = [&](auto warps_tag) {
                constexpr int W = decltype(warps_tag)::value;
                const dim3 gridw((unsigned) h_v, S / (GS_COLS8 * W));
                const dim3 blockw(W * 32);
                StateT* st_ptr = reinterpret_cast<StateT*>(state);
                if (want_out && ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<StateT, W, 4, true, true>, gridw, blockw, 0, cs,
                               st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
                else if (want_out && !ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<StateT, W, 4, true, false>, gridw, blockw, 0, cs,
                               st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                else if (!want_out && ro_state)
                    return;   // no outputs and read-only state: no-op
                else
                    launch_pdl(gdn_step_w64_pipe_kernel<StateT, W, 4, false, false>, gridw, blockw, 0, cs,
                               st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            };
            if (w64_pipe_mode == 2) launch_pipe(std::integral_constant<int, 2>{});
            else if (w64_pipe_mode == 4) launch_pipe(std::integral_constant<int, 4>{});
            else launch_pipe(std::integral_constant<int, 1>{});
            if (want_out) {
                const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
                if (xq) launch_pdl(gdn_out_norm_pdl_128_kernel<true>, ng, dim3(S), 0, cs,
                                   z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
                else launch_pdl(gdn_out_norm_pdl_128_kernel<false>, ng, dim3(S), 0, cs,
                                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            }
            check("gdn_step_norm_multi (w64_pipe)");
            return;
        }
        // SLENDER_GDN_BV8 / SLENDER_GDN_BV8: 0-barrier 512-CTA 1-warp BV=8 GDN recurrence + 128-thread PDL norm
        // (default ON for T=1..15 on sm_80+ CUDA; 0-ULP bitwise identical to gdn_step_norm_multi_kernel).
        const int bv8_min_t = gdn_bv8_min_t_for_device();
        const int bv8_max_t = (bv8_min_t < 16) ? 15 : kVerifyMaxT;
        if (bv8_min_t > 0 && t_out_begin < n_tok && n_tok <= bv8_max_t && (n_tok - t_out_begin >= bv8_min_t)) {
            const dim3 grid8((unsigned) h_v, S / GS_COLS8);
            StateT* st_ptr = reinterpret_cast<StateT*>(state);
            if (n_keep == nullptr) {
                launch_pdl(gdn_step_split8_kernel<StateT, true, true>, grid8, dim3(32), 0, cs,
                           st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            } else {
                launch_pdl(gdn_step_split8_kernel<StateT, true, false>, grid8, dim3(32), 0, cs,
                           st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            }
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) launch_pdl(gdn_out_norm_pdl_128_kernel<true>, ng, dim3(S), 0, cs,
                               z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else launch_pdl(gdn_out_norm_pdl_128_kernel<false>, ng, dim3(S), 0, cs,
                            z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            check("gdn_step_norm_multi (bv8)");
            return;
        }
    }
#elif defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    // Pillar A08: 0-barrier 512-CTA 1-Wave32 BV=8 DPP GDN recurrence (explicit SLENDER_GDN_BV8=N opt-in).
    if (corr_out == nullptr && (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0)) {
        const int bv8_min_t = gdn_hip_bv8_min_t_for_device();
        const int bv8_max_t = (bv8_min_t < 16) ? 15 : kVerifyMaxT;
        if (bv8_min_t > 0 && n_tok <= bv8_max_t) {
            const dim3 grid8((unsigned) h_v, S / GS_COLS8);
            StateT* st_ptr = reinterpret_cast<StateT*>(state);
            if (t_out_begin < n_tok && (n_tok - t_out_begin >= bv8_min_t)) {
                if (n_keep == nullptr) {
                    gdn_step_split8_kernel<StateT, true, true><<<grid8, dim3(32), 0, cs>>>(
                        st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
                } else {
                    gdn_step_split8_kernel<StateT, true, false><<<grid8, dim3(32), 0, cs>>>(
                        st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                }
                const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
                if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, 1), 0, cs>>>(
                            z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
                else gdn_out_norm_kernel<false><<<ng, dim3(S, 1), 0, cs>>>(
                         z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
                check("gdn_step_norm_multi (hip bv8)");
                return;
            } else if (t_out_begin >= n_tok && n_keep != nullptr) {
                gdn_step_split8_kernel<StateT, false, false><<<grid8, dim3(32), 0, cs>>>(
                    st_ptr, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                check("gdn_step_norm_multi (hip bv8 commit)");
                return;
            }
        }
    }
    // Pillar A08: Default-ON 1-kernel fused 256-thread (8 Wave32) RDNA2/3/4 T=1 GDN recurrence + RMSNorm + Q8_1.
    // 1 launch, 0 tail wave on 28-CU RX 6600M, 100% 64B coalesced state, 0 spills, 0-ULP bitwise exact!
    if (n_tok == 1 && t_out_begin == 0 && corr_out == nullptr && gdn_hip_fused_t1_on()) {
        const dim3 g1((unsigned) h_v), b1(S, 2);
        if (n_keep == nullptr) {
            if (xq) gdn_step_norm_t1_hip_kernel<StateT, true, true><<<g1, b1, 0, cs>>>(
                        state, h, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr, xq);
            else gdn_step_norm_t1_hip_kernel<StateT, true, false><<<g1, b1, 0, cs>>>(
                     state, h, gate, beta, z, gamma, eps, y, h_k, h_v, nullptr, nullptr);
        } else {
            if (xq) gdn_step_norm_t1_hip_kernel<StateT, false, true><<<g1, b1, 0, cs>>>(
                        state, h, gate, beta, z, gamma, eps, y, h_k, h_v, n_keep, xq);
            else gdn_step_norm_t1_hip_kernel<StateT, false, false><<<g1, b1, 0, cs>>>(
                     state, h, gate, beta, z, gamma, eps, y, h_k, h_v, n_keep, nullptr);
        }
        check("gdn_step_norm_multi (hip fused t1)");
        return;
    }
#endif
    // On HIP (28-CU RX 6600M: 32 CTAs = 28+4 tail) and >=48-SM CUDA cards, split at T=1 wins;
    // on <48-SM CUDA (36-SM 5060 Ti), 1-launch 32-CTA fused gdn_step_norm_multi beats 2-launch split by -0.43 ms.
#if defined(__HIPCC__)
    const bool split_t1_ok = true;
#else
    const bool split_t1_ok = (gdn_dev_sms() >= 48);
#endif
    if (split && (split_t1_ok || t_out_begin >= n_tok || n_tok - t_out_begin >= 2)) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        constexpr int kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;
        if (t_out_begin >= n_tok && n_tok <= kReplayWideT) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                gdn_state_replay_kernel<StateT, kReplayWideT><<<grid, block, 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
                gdn_state_replay_kernel<StateT, kVerifyNarrowT><<<grid, block, 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else if (t_out_begin >= n_tok) {
            if (n_keep != nullptr) {
                gdn_step_commit_kernel<StateT, false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            } else {
                gdn_step_split_kernel<StateT, false, false><<<grid, block, 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr,
                    t_out_begin, nullptr);
            }
        } else {
            if (corr_out != nullptr)
                gdn_step_split_kernel<StateT, true, true><<<grid, block, 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep,
                    t_out_begin, corr_out);
            else
                gdn_step_split_kernel<StateT, true, false><<<grid, block, 0, cs>>>(
                    reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep,
                    t_out_begin, nullptr);
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, 1), 0, cs>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_kernel<false><<<ng, dim3(S, 1), 0, cs>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("SLENDER_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("SLENDER_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg) gdn_step_commit_kernel<StateT, true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, cs>>>(
            reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<StateT, false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, cs>>>(
            reinterpret_cast<StateT*>(state), h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    const bool save_corr = corr_out != nullptr;
    if (xq && t_out_begin < n_tok) {
        if (all_out) {
            if (save_corr) gdn_step_norm_multi_kernel<StateT, true, true, true><<<g1, b1, 0, cs>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq, GdnGroups{}, corr_out);
            else gdn_step_norm_multi_kernel<StateT, true, true, false><<<g1, b1, 0, cs>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        } else {
            if (save_corr) gdn_step_norm_multi_kernel<StateT, false, true, true><<<g1, b1, 0, cs>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq, GdnGroups{}, corr_out);
            else gdn_step_norm_multi_kernel<StateT, false, true, false><<<g1, b1, 0, cs>>>(
                state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
        }
    } else if (all_out) {
        if (save_corr) gdn_step_norm_multi_kernel<StateT, true, false, true><<<g1, b1, 0, cs>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr, GdnGroups{}, corr_out);
        else gdn_step_norm_multi_kernel<StateT, true, false, false><<<g1, b1, 0, cs>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        if (save_corr) gdn_step_norm_multi_kernel<StateT, false, false, true><<<g1, b1, 0, cs>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr, GdnGroups{}, corr_out);
        else gdn_step_norm_multi_kernel<StateT, false, false, false><<<g1, b1, 0, cs>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}
}  // namespace

void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_bf16, float* corr_out) {
    if (groups.n < 1 || groups.n > kGdnMaxGroups || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    if (state_bf16)
        gdn_step_norm_groups_t<uint16_t>(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, corr_out);
    else
        gdn_step_norm_groups_t<float>(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, corr_out);
    check("gdn_step_norm_groups");
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out,
                         bool state_bf16, float* corr_out) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (SLENDER_QFUSE)
    static const bool split = [] { const char* v = std::getenv("SLENDER_GDN_SPLIT"); return v && v[0] == '1'; }();
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    if (state_bf16)
        gdn_step_norm_multi_t<uint16_t>(state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                                        n_keep, stream, t_out_begin, xq, corr_out);
    else
        gdn_step_norm_multi_t<float>(state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok,
                                     n_keep, stream, t_out_begin, xq, corr_out);
}

namespace {
__global__ void wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t value) {
    while (*flag < value) slender_spin_pause();
    __threadfence_system();
}

// the GPU's clock in ns (the same sources as gpu_stamp_kernel)
__device__ __forceinline__ unsigned long long slender_now_ns() {
    unsigned long long t;
#if defined(SLENDER_HIP_GFX906)
    t = wall_clock64() * 40ull;
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

// the overlapped split's hand-off wait, bounded: spin until *flag >= value, or give up after timeout_ns (0: never),
// marking *err = 1 (mapped) so the host fails the window instead of using a stale hand-off.  The window's later
// kernels still run (on whatever the hand-off buffer holds) so the graph completes and no stream is left hanging.
__global__ void wait_handoff_kernel(const volatile uint32_t* flag, uint32_t value, uint32_t* err,
                                    unsigned long long timeout_ns) {
    const unsigned long long t0 = timeout_ns ? slender_now_ns() : 0ull;
    while (*flag < value) {
        slender_spin_pause();
        if (timeout_ns && slender_now_ns() - t0 > timeout_ns) {
            *(volatile uint32_t*) err = 1u;
            __threadfence_system();
            return;
        }
    }
    __threadfence_system();
}

__global__ void handoff_publish_kernel(float* dst, const float* __restrict__ a, int64_t na, const float* __restrict__ b,
                                       int64_t nb, const float* __restrict__ c, int64_t nc, uint32_t* counter,
                                       uint32_t* flag, const volatile uint32_t* drop) {
    const int64_t n = na + nb + nc;
    volatile float* const out = dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = i < na ? a[i] : i < na + nb ? b[i - na] : c[i - na - nb];
    __threadfence_system();   // this thread's stores reach host memory before the block counts itself done
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {   // every block's payload is out: raise the next stage's flag
            *(volatile uint32_t*) counter = 0u;
            __threadfence_system();
            if (drop == nullptr || *drop == 0u) {   // test hook (SLENDER_TEST_HANDOFF_DROP): a lost publish
                *(volatile uint32_t*) flag = 1u;
                __threadfence_system();
            }
        }
    }
}

// wait_flag_ge, with the GPU's clock as it arrives (t_in) and as it leaves (t_out), either may be null
__global__ void wait_flag_ge_stamped_kernel(const volatile uint32_t* flag, uint32_t value, volatile unsigned long long* t_in,
                                            volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = slender_now_ns();
    while (*flag < value) slender_spin_pause();
    __threadfence_system();
    if (t_out != nullptr) *t_out = slender_now_ns();
}
}  // namespace

void wait_handoff(const uint32_t* flag, uint32_t value, uint32_t* err, unsigned long long timeout_ns, void* stream) {
    wait_handoff_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, err, timeout_ns);
    check("wait_handoff");
}

void handoff_publish(float* dst, const float* a, int64_t na, const float* b, int64_t nb, const float* c, int64_t nc,
                     uint32_t* counter, uint32_t* flag, void* stream, const uint32_t* drop) {
    const int64_t n = na + nb + nc;
    if (n <= 0 || dst == nullptr || counter == nullptr || flag == nullptr) {
        std::fprintf(stderr, "handoff_publish: invalid arguments\n");
        std::exit(1);
    }
    const int64_t nb256 = (n + 255) / 256;
    const int blocks = (int) (nb256 < 64 ? nb256 : 64);
    handoff_publish_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, a, na, b, nb, c, nc, counter, flag, drop);
    check("handoff_publish");
}

namespace {
// one thread per window entry: up to kVerifyNarrowT tokens x 10 routed experts (80), so 128 (#646 had 64: a window of
// 7+ tokens lost its last entries).  A window of 9..16 rows (up to 160 entries) runs the same kernel on 256 threads;
// one block size per window class, so a narrow window launches exactly the 128-thread kernel it always did.
constexpr int kResidentPlanNarrow = 128;
constexpr int kResidentPlanMax = kVerifyMaxT > 32 ? 1024 : (kVerifyMaxT > 16 ? 512 : (kVerifyMaxT > kVerifyNarrowT ? 256 : kResidentPlanNarrow));
static_assert(kVerifyNarrowT * 10 <= kResidentPlanNarrow, "resident_plan: one thread per entry");
static_assert(kVerifyMaxT * 10 <= kResidentPlanMax, "resident_plan: one thread per entry");
// the parallel scan keeps one partial sum per warp in s_wsum[NT / 32] and packs (entries << 16 | groups) in an int
static_assert(kResidentPlanMax <= 1024 && kResidentPlanMax % 32 == 0, "resident_plan: at most 32 warps");
static_assert(kResidentPlanMax < 32768, "resident_plan: the packed entry count must stay below 2^15");
template <int NT>
__global__ void __launch_bounds__(NT) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    __shared__ int s_bad;
    const int tid = threadIdx.x;
    if (tid == 0) s_bad = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        if (slot < 0) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (s_bad) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // #871: the all-resident graph has no host plan to fall back on
            pl[0] = 0; pl[1] = 0; pl[2] = 0;   // an empty plan: no expert runs on a stale pointer
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (tid < n && first_j == tid && slot >= 0);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) {
        s_wsum[warp] = pref;
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    if (tid == 0) {
        int groups;
        if constexpr (NW == 4) groups = (s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]) & 0xffff;   // (the 128-thread kernel as it was)
        else {
            groups = 0;
#pragma unroll
            for (int w = 0; w < NW; ++w) groups += s_wsum[w];
            groups &= 0xffff;
        }
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

#if !defined(__HIPCC__)
// ---- Fused 256 x 8 router + all-resident expert plan and 1-warp resident_plan fast-path (CUDA sm_70+).
__device__ __forceinline__ int32_t topk_256x8_warp(const float* __restrict__ logits,
                                                    int32_t* __restrict__ ids,
                                                    float* __restrict__ weights) {
    const int lane = threadIdx.x;
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
    return sel_eid;
}

__global__ void __launch_bounds__(32) route_and_plan_256x8_t1_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = topk_256x8_warp(logits, ids, weights);
    const int32_t slot = (lane < 8 && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < 8 && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (lane < 8) {
        ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[8] = 8;
        start2[0] = 8;
        counts[0] = 8;
        counts[1] = 8;
        counts[2] = 0;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[32];
    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();
    if (tk != 0) return;

    const int n = n_tok * 8;
    const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < 256) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane >> 3;
    }
    if (lane == 31) {
        const int n_grp = pref & 0xffff;
        start[n_grp] = n;
        start2[0] = n;
        counts[0] = n_grp;
        counts[1] = n;
        counts[2] = 0;
    }
}
#else   // sm_60 / sm_61: no __match_any_sync; never launched there (route_and_plan_256x8_supported() is false)
__global__ void __launch_bounds__(128) route_and_plan_256x8_m4_kernel(
    const float* __restrict__, int32_t* __restrict__, float* __restrict__, int,
    const int32_t* __restrict__, const uint8_t*,
    const unsigned long long*, long long,
    int32_t* __restrict__, long long, volatile uint32_t*) {}
#endif

__global__ void __launch_bounds__(256) route_and_plan_256x8_m8_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, volatile uint32_t* plan_err) {
    __shared__ int32_t s_ids[64];
    __shared__ int32_t s_first[256];
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_grp_start[64];
    __shared__ int32_t s_w0_tot;
    __shared__ int32_t s_err;

    const int lane = threadIdx.x;
    const int tk = threadIdx.y;
    const int tid = tk * 32 + lane;
    const int nthreads = n_tok * 32;
    for (int i = tid; i < 256; i += nthreads) s_first[i] = 64;
    if (tid < 64) s_cnt[tid] = 0;
    if (tid == 0) s_err = 0;

    const int32_t sel_eid = topk_256x8_warp(logits + (size_t) tk * 256, ids + (size_t) tk * 8, weights + (size_t) tk * 8);
    if (lane < 8) s_ids[tk * 8 + lane] = sel_eid;
    __syncthreads();

    const int n = n_tok * 8;
    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = s_ids[tid];
        slot = (eid >= 0 && eid < 256) ? res[eid] : -1;
        if (slot < 0) s_err = 1;
        else atomicMin(&s_first[eid], tid);
    }
    __syncthreads();
    if (s_err != 0) {
        if (tid == 0) {
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }

    int32_t f = -1;
    int32_t rank_in_grp = 0;
    if (tid < n) {
        f = s_first[eid];
        rank_in_grp = atomicAdd(&s_cnt[f], 1);
    }
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    int my_pack = 0;
    int pref = 0;
    if (tid < 64) {
        const bool is_first = (tid < n) && (f == tid);
        my_pack = is_first ? ((s_cnt[tid] << 16) | 1) : 0;
        pref = my_pack;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, pref, d);
            if (lane >= d) pref += up;
        }
        if (tid == 31) s_w0_tot = pref;
    }
    __syncthreads();

    if (tid < 64) {
        if (tk == 1) pref += s_w0_tot;
        const int excl = pref - my_pack;
        if (tid < n && f == tid) {
            const int grp_idx = excl & 0xffff;
            const int ent_start = excl >> 16;
            s_grp_start[tid] = ent_start;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid == 63) {
            const int n_grp = pref & 0xffff;
            start[n_grp] = n;
            start2[0] = n;
            counts[0] = n_grp;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __syncthreads();

    if (tid < n) {
        const int out_idx = s_grp_start[f] + rank_in_grp;
        dst[out_idx] = tid;
        tok[out_idx] = tid >> 3;
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700   // __match_any_sync
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__ ids, int n, int k,
                                                                const int32_t* __restrict__ res, int n_expert,
                                                                const uint8_t* cache_base,
                                                                const unsigned long long* slot_off, long long blob,
                                                                int32_t* __restrict__ pl, long long capx,
                                                                uint32_t* skip, uint32_t ring,
                                                                volatile uint32_t* plan_err) {
    const int lane = threadIdx.x;
    const int32_t eid = (lane < n) ? ids[lane] : (-2 - lane);
    const int32_t slot = (lane < n && eid >= 0 && eid < n_expert) ? res[eid] : -1;
    if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
        if (lane == 0) {
            if (skip != nullptr) *skip = 0;
            else {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
            }
        }
        return;
    }
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & active;

    // Fast path for T == 1 (n == k) when all k top experts of the token are distinct (always true for router top-k):
    if (n == k && __all_sync(0xffffffffu, lane >= n || match == (1u << lane))) {
        if (lane < n) {
            ptr[lane] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[lane] = lane;
            dst[lane] = lane;
            tok[lane] = 0;
        }
        if (lane == 0) {
            start[n] = n;
            start2[0] = n;
            counts[0] = n;
            counts[1] = n;
            counts[2] = 0;
            if (skip != nullptr) { __threadfence(); *skip = ring; }
        }
        return;
    }

    // T == 2..4 (n <= 32): single-cycle sm_70+ __match_any_sync grouping, zero shared memory, zero barriers!
    const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
    const bool is_first = (lane < n) && (first_j == lane);
    const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (lane < n) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int groups = __shfl_sync(0xffffffffu, pref, 31) & 0xffff;
    if (lane == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) { __threadfence(); *skip = ring; }
    }
}
#else   // sm_60 / sm_61: see route_and_plan_256x8_m4_kernel
__global__ void __launch_bounds__(32) resident_plan_warp_kernel(const int32_t* __restrict__, int, int,
                                                                const int32_t* __restrict__, int,
                                                                const uint8_t*,
                                                                const unsigned long long*, long long,
                                                                int32_t* __restrict__, long long,
                                                                uint32_t*, uint32_t,
                                                                volatile uint32_t*) {}
#endif
#endif   // !__HIPCC__
// The same plan in one block of 128 threads (n <= 128): thread i owns entry i. Groups are the distinct experts in
// order of first occurrence; group g's entries are its occurrences in increasing i - exactly the loop above
// (S26: the one-thread loop took ~44 us per call on gfx1151, 48 per window).
__global__ void resident_plan_par_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                         int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                         long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                         uint32_t ring) {
    __shared__ int32_t s_id[128];
    __shared__ int s_first[128], s_size[128];
    __shared__ int s_bad;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    __syncthreads();
    int32_t e = -1;
    if (i < n) {
        e = ids[i];
        s_id[i] = e;
        if (e < 0 || e >= n_expert || res[e] < 0) s_bad = 1;
    }
    __syncthreads();
    if (s_bad) { if (i == 0) *skip = 0; return; }
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < n; ++j) {
            const bool same = s_id[j] == e;
            if (same && j < first) first = j;
            if (same && j < i) ++rank;
            size += same;
        }
    }
    if (i < n) { s_first[i] = first; s_size[i] = size; }
    __syncthreads();
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    if (i < n) {
        // group of entry i = the number of first occurrences before `first`; its start = their sizes' sum
        int group = 0, gstart = 0;
        for (int j = 0; j < first; ++j)
            if (s_first[j] == j) { ++group; gstart += s_size[j]; }
        if (i == first) {
            const int32_t slot = res[e];
            ptr[group] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[group] = gstart;
        }
        dst[gstart + rank] = i;
        tok[gstart + rank] = i / k;
        if (i == 0) {
            int groups = 0;
            for (int j = 0; j < n; ++j) groups += s_first[j] == j;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
    }
    __threadfence();
    __syncthreads();
    if (i == 0) *skip = ring;
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip) {
    if (*skip == value) return;
    while (*flag < value) slender_spin_pause();
    __threadfence_system();
}
__global__ void copy_i32_unless_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n,
                                       const uint32_t* skip, uint32_t value) {
    if (*skip == value) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

bool route_and_plan_256x8_supported() {
#if defined(__HIPCC__)
    return false;
#else
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        per_dev[dev] = major >= 7 ? 2 : 1;   // __match_any_sync: Volta (sm_70) and newer
    }
    return per_dev[dev] == 2;
#endif
}

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err) {
#if !defined(__HIPCC__)
    if (n_entries <= 32 && route_and_plan_256x8_supported()) {   // 1-warp fast path: zero shared memory, zero barriers (sm_70+)
        resident_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, plan, capx, skip, ring, plan_err);
        check("resident_plan");
        return;
    }
#endif
    if (n_entries > kResidentPlanNarrow) {   // a 9..16-row window (kResidentPlanMax == 256 only in a wide build)
        if (kResidentPlanMax > kResidentPlanNarrow && n_entries <= kResidentPlanMax)
            resident_plan_kernel<kResidentPlanMax><<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                              blob, plan, capx, skip, ring, plan_err);
        else {
            std::fprintf(stderr, "resident_plan: %d entries, at most %d\n", n_entries, kResidentPlanMax);
            std::exit(1);
        }
    } else {
        resident_plan_kernel<kResidentPlanNarrow><<<1, kResidentPlanNarrow, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                              blob, plan, capx, skip, ring, plan_err);
    }
    check("resident_plan");
}

void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
#if !defined(__HIPCC__)
    if (n_tok < 1 || n_tok > 8) {
        std::fprintf(stderr, "route_and_plan_256x8: n_tok %d out of range (1..8)\n", n_tok);
        std::exit(1);
    }
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    } else {
        route_and_plan_256x8_m8_kernel<<<1, dim3(32, n_tok), 0, (cudaStream_t) stream>>>(
            logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, plan_err);
    }
    check("route_and_plan_256x8");
#else
    (void) logits; (void) ids; (void) weights; (void) n_tok; (void) res_layer; (void) cache_base;
    (void) slot_off; (void) blob; (void) plan; (void) capx; (void) stream; (void) plan_err;
#endif
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip);
    check("wait_flag_ge_or");
}
void copy_i32_from_mapped_unless(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                                 void* stream) {
    if (n <= 0) return;
    copy_i32_unless_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value);
    check("copy_i32_from_mapped_unless");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {

#if !defined(__HIPCC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
// 1-warp partial-hit planner for n <= 32 (T <= 4 at k = 8): zero shared memory, zero barriers, exact match to resident_hits_plan_kernel.
__global__ void __launch_bounds__(32) resident_hits_plan_warp_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx) {
    const int lane = threadIdx.x;
    int32_t eid = -2 - lane;   // unique negative sentinel so misses and inactive lanes never match hits or each other
    int32_t slot = -1;
    if (lane < n) {
        const int32_t raw_e = ids[lane];
        if (raw_e >= 0 && raw_e < n_expert) {
            slot = res[raw_e];
            if (slot >= 0) eid = raw_e;
        }
    }
    const bool is_hit = (lane < n && slot >= 0);
    const unsigned hit_mask = __ballot_sync(0xffffffffu, is_hit);
    const unsigned match = __match_any_sync(0xffffffffu, eid) & hit_mask;
    const int first_j = is_hit ? (__ffs(match) - 1) : lane;
    const bool is_first = is_hit && (first_j == lane);
    const int rank_in_group = is_hit ? __popc(match & ((1u << lane) - 1u)) : 0;
    const int my_cnt = is_first ? __popc(match) : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    const int excl = pref - my_pack;
    const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);

    if (is_first) {
        const int grp_idx = excl & 0xffff;
        const int ent_start = excl >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (is_hit) {
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = lane;
        tok[out_idx] = lane / k;
    }
    const int total_pack = __shfl_sync(0xffffffffu, pref, 31);
    if (lane == 0) {
        const int groups = total_pack & 0xffff;
        const int entries = total_pack >> 16;
        start[groups] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}
#else
__global__ void __launch_bounds__(32) resident_hits_plan_warp_kernel(
    const int32_t* __restrict__, int, int, const int32_t* __restrict__, int,
    const uint8_t*, const unsigned long long*, long long, int32_t* __restrict__, long long) {}
#endif
#endif   // !__HIPCC__

// Queue 9.4 (SLENDER_GPU_HIT_PLAN): 1-block partial-hit planner. Emits ONLY resident hits (slot >= 0),
// deduped by expert ID in deterministic first-occurrence routing order, without aborting on misses.
__global__ void __launch_bounds__(256) resident_hits_plan_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx) {
    constexpr int NT = 256;
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = (int) threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        const int32_t raw_e = ids[tid];
        if (raw_e >= 0 && raw_e < n_expert) {
            slot = res[raw_e];
            if (slot >= 0) eid = raw_e;
        }
    }
    s_ids[tid] = eid;
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    const bool is_hit = (tid < n && slot >= 0);
    if (is_hit) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first = (is_hit && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < warp) tot += s_wsum[w];
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    }
    if (is_hit) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < fj_warp) fj_tot += s_wsum[w];
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    __syncthreads();
    if (tid == 0) {
        int total_pack = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) total_pack += s_wsum[w];
        const int groups = total_pack & 0xffff;
        const int entries = total_pack >> 16;
        start[groups] = entries;
        counts[0] = groups;
        counts[1] = entries;
        counts[2] = 0;
    }
}

// Queue 9.2 + Wave 2D (SLENDER_EXPERT_LOOKAHEAD): Phase 1 multi-CTA router GEMV over ALL n_expert rows ->
// la_logits[t * n_expert + e] for n_tok <= 8, n_expert <= 512 (full-GPU memory BW, ~5 us, 0 register spills).
__global__ void __launch_bounds__(256, 2) lookahead_gemv_kernel(
    const float* __restrict__ x, const void* __restrict__ w_router_next, int w_dtype,
    int n_tok, int n_embd, int n_expert, float* __restrict__ la_logits,
    const int32_t* __restrict__ la_cap_dev) {
    if (la_cap_dev != nullptr && *la_cap_dev <= 0) return;
    constexpr int kMaxT = 8;
    constexpr int kWarps = 8;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (n_tok <= 0 || n_tok > kMaxT || n_embd <= 0 || n_expert <= 0) return;

    const uint16_t* w16 = static_cast<const uint16_t*>(w_router_next);
    const float* w32 = static_cast<const float*>(w_router_next);
    const int e_start = (int) blockIdx.x * kWarps + warp;
    const int e_stride = (int) gridDim.x * kWarps;

    for (int e = e_start; e < n_expert; e += e_stride) {
        float acc[kMaxT] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (w_dtype == 0) {
            if ((n_embd & 7) == 0) {
                const uint4* w4 = reinterpret_cast<const uint4*>(w16 + (size_t) e * (size_t) n_embd);
                const int n8 = n_embd >> 3;
                for (int j = lane; j < n8; j += 32) {
                    const uint4 wv = __ldg(w4 + j);
                    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
                    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
                    const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
                    const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float* xt = x + (size_t) t * (size_t) n_embd + (size_t) (j << 3);
                            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                            float a = acc[t];
                            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const uint16_t* wr = w16 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = __uint_as_float(((uint32_t) __ldg(wr + j)) << 16);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        } else if (w_dtype == 1) {
            if ((n_embd & 3) == 0) {
                const float4* w4 = reinterpret_cast<const float4*>(w32 + (size_t) e * (size_t) n_embd);
                const int n4 = n_embd >> 2;
                for (int j = lane; j < n4; j += 32) {
                    const float4 wv = __ldg(w4 + j);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                                x + (size_t) t * (size_t) n_embd + (size_t) (j << 2)));
                            float a = acc[t];
                            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const float* wr = w32 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = __ldg(wr + j);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        } else {
            if ((n_embd & 7) == 0) {
                const uint4* w4 = reinterpret_cast<const uint4*>(w16 + (size_t) e * (size_t) n_embd);
                const int n8 = n_embd >> 3;
                for (int j = lane; j < n8; j += 32) {
                    const uint4 wv = __ldg(w4 + j);
                    const float w0 = f32_from_f16((uint16_t) (wv.x & 0xffffu)), w1 = f32_from_f16((uint16_t) (wv.x >> 16));
                    const float w2 = f32_from_f16((uint16_t) (wv.y & 0xffffu)), w3 = f32_from_f16((uint16_t) (wv.y >> 16));
                    const float w4f = f32_from_f16((uint16_t) (wv.z & 0xffffu)), w5 = f32_from_f16((uint16_t) (wv.z >> 16));
                    const float w6 = f32_from_f16((uint16_t) (wv.w & 0xffffu)), w7 = f32_from_f16((uint16_t) (wv.w >> 16));
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float* xt = x + (size_t) t * (size_t) n_embd + (size_t) (j << 3);
                            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                            float a = acc[t];
                            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const uint16_t* wr = w16 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = f32_from_f16(__ldg(wr + j));
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_tok) {
                float a = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) la_logits[t * n_expert + e] = a;
            }
        }
    }
}

// Queue 9.2 + Wave 2D + S04: Phase 2 & 3 1-CTA 256-thread exact per-token Top-K_eff voting + dynamic la_cap_dev
// gate (0=off instant 0.2 us exit; else (k_vote<<16)|(min_miss<<8)|cap) + per-tier exact blob bytes (~18 KiB SMEM, STACK:0).
__global__ void __launch_bounds__(256) lookahead_plan_kernel(
    const float* __restrict__ la_logits, const int32_t* __restrict__ res_next,
    const unsigned long long* __restrict__ host_ptrs_next,
    int n_tok, int n_expert, int k_eff, int cap, int pcie_num_hint, int min_votes,
    unsigned long long* __restrict__ la_src, int32_t* __restrict__ la_n,
    unsigned long long* __restrict__ la_stats,
    const uint8_t* __restrict__ expert_tier_next, const uint32_t* __restrict__ tier_bytes_next,
    uint32_t* __restrict__ la_bytes, const int32_t* __restrict__ la_cap_dev) {
    constexpr int kMaxT = 8;
    constexpr int kMaxNE = 512;
    __shared__ float s_logits[kMaxT * kMaxNE];
    __shared__ uint32_t s_score[kMaxNE];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    int eff_cap_in = cap;
    int eff_min_miss = 1;
    int k_vote = 0;
    if (la_cap_dev != nullptr) {
        const int packed = *la_cap_dev;
        if (packed <= 0) {
            if (tid == 0) *la_n = 0;
            return;
        }
        const int dyn_cap = packed & 0xff;
        const int dyn_mm = (packed >> 8) & 0xff;
        const int dyn_kv = (packed >> 16) & 0xff;
        if (dyn_cap < eff_cap_in) eff_cap_in = dyn_cap;
        if (dyn_mm > 1) eff_min_miss = dyn_mm;
        if (dyn_kv > 0) k_vote = dyn_kv;
    }
    if (n_tok <= 0 || n_tok > kMaxT || eff_cap_in <= 0 || n_expert <= 0 || n_expert > kMaxNE ||
        k_eff <= 0 || pcie_num_hint <= 0) {
        if (tid == 0) *la_n = 0;
        return;
    }
    int ke = k_eff < n_expert ? k_eff : n_expert;
    if (k_vote > 0 && k_vote < ke) ke = k_vote;
    const int mv = min_votes > 1 ? min_votes : 1;

    const int total = n_tok * n_expert;
    for (int i = tid; i < total; i += 256) s_logits[i] = la_logits[i];
    for (int e = tid; e < n_expert; e += 256) s_score[e] = 0u;
    __syncthreads();

    // Phase 2: Parallel per-token Top-k_eff warp-max passes (warp t handles token t).
    if (warp < n_tok) {
        float* row = s_logits + warp * n_expert;
        for (int r = 0; r < ke; ++r) {
            float best_v = -3.4e38f;
            int best_e = -1;
            for (int e = lane; e < n_expert; e += 32) {
                const float val = row[e];
                if (val > -3.0e38f && (best_e < 0 || val > best_v || (val == best_v && e < best_e))) {
                    best_v = val;
                    best_e = e;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
                const int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
                if (oe >= 0 && (best_e < 0 || ov > best_v || (ov == best_v && oe < best_e))) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == 0 && best_e >= 0) {
                row[best_e] = -3.4e38f;
                if (res_next[best_e] < 0 && host_ptrs_next[best_e] != 0ull) {
                    atomicAdd(&s_score[best_e], (1u << 16) + (uint32_t) (ke - r));
                }
            }
#if !defined(__HIPCC__)
            __syncwarp();
#endif
        }
    }
    __syncthreads();

    // Phase 3: Apply min-miss gate & emit top eff_cap host pointers + exact per-tier byte counts.
    if (tid == 0) {
        int n_pred_miss = 0;
        for (int e = 0; e < n_expert; ++e) {
            if ((s_score[e] >> 16) >= (uint32_t) mv) ++n_pred_miss;
        }
        if (n_pred_miss < eff_min_miss) {
            *la_n = 0;
            return;
        }
        int pcie_est = (n_pred_miss * pcie_num_hint + 128) >> 8;
        if (pcie_est < 1) pcie_est = 1;
        int eff_cap = eff_cap_in < pcie_est ? eff_cap_in : pcie_est;
        if (eff_cap > n_pred_miss) eff_cap = n_pred_miss;
        int out_n = 0;
        for (int c = 0; c < eff_cap; ++c) {
            int best_e = -1;
            uint32_t best_sc = 0u;
            for (int e = 0; e < n_expert; ++e) {
                const uint32_t sc = s_score[e];
                if ((sc >> 16) < (uint32_t) mv) continue;
                if (best_e < 0 || sc > best_sc || (sc == best_sc && e < best_e)) {
                    best_e = e;
                    best_sc = sc;
                }
            }
            if (best_e < 0) break;
            s_score[best_e] = 0u;
            if (la_bytes != nullptr) {
                const uint32_t nb_e = (expert_tier_next != nullptr && tier_bytes_next != nullptr)
                                          ? tier_bytes_next[expert_tier_next[best_e] & 3u]
                                          : 0u;
                la_bytes[out_n] = nb_e;
            }
            la_src[out_n++] = host_ptrs_next[best_e];
        }
        *la_n = out_n;
        if (la_stats != nullptr && out_n > 0) {
            atomicAdd(&la_stats[0], (unsigned long long) out_n);
        }
    }
}

// Fallback lookahead predictor for n_expert > 512 (stores per-warp top-8 in SMEM for 0 spills).
__global__ void __launch_bounds__(256, 1) lookahead_plan_large_kernel(
    const float* __restrict__ x, const void* __restrict__ w_router_next, int w_dtype,
    const int32_t* __restrict__ res_next, const unsigned long long* __restrict__ host_ptrs_next,
    int n_tok, int n_embd, int n_expert, int cap,
    unsigned long long* __restrict__ la_src, int32_t* __restrict__ la_n,
    unsigned long long* __restrict__ la_stats,
    const uint8_t* __restrict__ expert_tier_next, const uint32_t* __restrict__ tier_bytes_next,
    uint32_t* __restrict__ la_bytes) {
    constexpr int kMaxT = 8;
    constexpr int kLocalK = 8;
    constexpr int kWarps = 8;
    __shared__ float s_sc[kWarps * kLocalK];
    __shared__ int32_t s_id[kWarps * kLocalK];

    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (n_tok <= 0 || n_tok > kMaxT || cap <= 0 || n_embd <= 0 || n_expert <= 0) {
        if (tid == 0) *la_n = 0;
        return;
    }
    const int k_cap = cap < kLocalK ? cap : kLocalK;
    for (int i = tid; i < kWarps * kLocalK; i += 256) {
        s_sc[i] = -1e30f;
        s_id[i] = -1;
    }
    __syncthreads();

    const uint16_t* w16 = static_cast<const uint16_t*>(w_router_next);
    const float* w32 = static_cast<const float*>(w_router_next);

    for (int e = warp; e < n_expert; e += kWarps) {
        if (res_next[e] >= 0) continue;
        if (host_ptrs_next[e] == 0ull) continue;
        float acc[kMaxT] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (w_dtype == 0) {
            if ((n_embd & 7) == 0) {
                const uint4* w4 = reinterpret_cast<const uint4*>(w16 + (size_t) e * (size_t) n_embd);
                const int n8 = n_embd >> 3;
                for (int j = lane; j < n8; j += 32) {
                    const uint4 wv = __ldg(w4 + j);
                    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
                    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
                    const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
                    const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float* xt = x + (size_t) t * (size_t) n_embd + (size_t) (j << 3);
                            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                            float a = acc[t];
                            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const uint16_t* wr = w16 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = __uint_as_float(((uint32_t) __ldg(wr + j)) << 16);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        } else if (w_dtype == 1) {
            if ((n_embd & 3) == 0) {
                const float4* w4 = reinterpret_cast<const float4*>(w32 + (size_t) e * (size_t) n_embd);
                const int n4 = n_embd >> 2;
                for (int j = lane; j < n4; j += 32) {
                    const float4 wv = __ldg(w4 + j);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float4 xv = __ldg(reinterpret_cast<const float4*>(
                                x + (size_t) t * (size_t) n_embd + (size_t) (j << 2)));
                            float a = acc[t];
                            a = fmaf(wv.x, xv.x, a); a = fmaf(wv.y, xv.y, a);
                            a = fmaf(wv.z, xv.z, a); a = fmaf(wv.w, xv.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const float* wr = w32 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = __ldg(wr + j);
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        } else {
            if ((n_embd & 7) == 0) {
                const uint4* w4 = reinterpret_cast<const uint4*>(w16 + (size_t) e * (size_t) n_embd);
                const int n8 = n_embd >> 3;
                for (int j = lane; j < n8; j += 32) {
                    const uint4 wv = __ldg(w4 + j);
                    const float w0 = f32_from_f16((uint16_t) (wv.x & 0xffffu)), w1 = f32_from_f16((uint16_t) (wv.x >> 16));
                    const float w2 = f32_from_f16((uint16_t) (wv.y & 0xffffu)), w3 = f32_from_f16((uint16_t) (wv.y >> 16));
                    const float w4f = f32_from_f16((uint16_t) (wv.z & 0xffffu)), w5 = f32_from_f16((uint16_t) (wv.z >> 16));
                    const float w6 = f32_from_f16((uint16_t) (wv.w & 0xffffu)), w7 = f32_from_f16((uint16_t) (wv.w >> 16));
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok) {
                            const float* xt = x + (size_t) t * (size_t) n_embd + (size_t) (j << 3);
                            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
                            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
                            float a = acc[t];
                            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                            acc[t] = a;
                        }
                    }
                }
            } else {
                const uint16_t* wr = w16 + (size_t) e * (size_t) n_embd;
                for (int j = lane; j < n_embd; j += 32) {
                    const float wv = f32_from_f16(__ldg(wr + j));
#pragma unroll
                    for (int t = 0; t < kMaxT; ++t) {
                        if (t < n_tok)
                            acc[t] = fmaf(wv, __ldg(x + (size_t) t * (size_t) n_embd + j), acc[t]);
                    }
                }
            }
        }
        float sc = -1e30f;
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < n_tok) {
                float a = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
                if (t == 0 || a > sc) sc = a;
            }
        }
        if (lane == 0) {
            float* wsc = s_sc + warp * kLocalK;
            int32_t* wid = s_id + warp * kLocalK;
            if (wid[kLocalK - 1] < 0 || sc > wsc[kLocalK - 1]) {
                int pos = kLocalK - 1;
                while (pos > 0 && (wid[pos - 1] < 0 || sc > wsc[pos - 1])) {
                    wsc[pos] = wsc[pos - 1];
                    wid[pos] = wid[pos - 1];
                    --pos;
                }
                wsc[pos] = sc;
                wid[pos] = e;
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int out_n = 0;
        for (int c = 0; c < k_cap; ++c) {
            int best_idx = -1;
            float bsc = -1e30f;
            int32_t bid = -1;
            for (int i = 0; i < kWarps * kLocalK; ++i) {
                const int32_t id = s_id[i];
                if (id < 0) continue;
                const float sc = s_sc[i];
                if (best_idx < 0 || sc > bsc || (sc == bsc && id < bid)) {
                    best_idx = i;
                    bsc = sc;
                    bid = id;
                }
            }
            if (best_idx < 0) break;
            s_id[best_idx] = -1;
            if (la_bytes != nullptr) {
                const uint32_t nb_e = (expert_tier_next != nullptr && tier_bytes_next != nullptr)
                                          ? tier_bytes_next[expert_tier_next[bid] & 3u]
                                          : 0u;
                la_bytes[out_n] = nb_e;
            }
            la_src[out_n++] = host_ptrs_next[bid];
        }
        *la_n = out_n;
        if (la_stats != nullptr && out_n > 0) {
            atomicAdd(&la_stats[0], (unsigned long long) out_n);
        }
    }
}

// Queue 9.2 + Wave 2D (SLENDER_EXPERT_LOOKAHEAD): match layer's PCIe UVA pointers against pre-copied lookahead blobs.
// Exact 64-bit UVA pointer match -> zero PCIe copy (direct la_stage when admit_dst == 0, or fast VRAM D2D copy to
// admit_dst when ADAPT_FETCH admits into a cache slot); miss -> compact into fetch_src_tmp / fetch_dst_tmp.
__global__ void __launch_bounds__(32) lookahead_match_kernel(
    unsigned long long* __restrict__ p_ptr2, const unsigned long long* __restrict__ p_dst2,
    const int32_t* __restrict__ p_n2, const unsigned long long* __restrict__ la_src,
    const int32_t* __restrict__ la_n, unsigned long long la_stage_base, unsigned long long stage_base,
    long long blob_bytes, int staging_cap, int la_cap,
    unsigned long long* __restrict__ fetch_src_tmp, unsigned long long* __restrict__ fetch_dst_tmp,
    int32_t* __restrict__ fetch_n_tmp, unsigned long long* __restrict__ la_stats,
    const uint32_t* __restrict__ p_bytes2, uint32_t* __restrict__ fetch_bytes_tmp,
    unsigned long long* __restrict__ unify_ptr, int32_t* __restrict__ unify_start,
    int32_t* __restrict__ unify_counts, const int32_t* __restrict__ unify_start2) {
    if (threadIdx.x != 0) return;
    int n2 = *p_n2;
    if (n2 < 0) n2 = 0;
    if (n2 > staging_cap) n2 = staging_cap;
    int ln = *la_n;
    if (ln < 0) ln = 0;
    if (ln > la_cap) ln = la_cap;
    int m = 0;
    unsigned long long hits = 0ull;
    unsigned long long d2d_admits = 0ull;
    const int n_hit = (unify_counts != nullptr) ? unify_counts[0] : 0;
    for (int i = 0; i < n2; ++i) {
        const unsigned long long want = p_ptr2[i];
        const unsigned long long admit_dst = (p_dst2 != nullptr) ? p_dst2[i] : 0ull;
        int hit = -1;
        if (want != 0ull) {
            for (int s = 0; s < ln; ++s) {
                if (la_src[s] == want) { hit = s; break; }
            }
        }
        unsigned long long final_ptr = 0ull;
        if (hit >= 0) {
            const unsigned long long la_ptr =
                la_stage_base + (unsigned long long) hit * (unsigned long long) blob_bytes;
            ++hits;
            if (admit_dst == 0ull) {
                final_ptr = la_ptr;
            } else {
                fetch_src_tmp[m] = la_ptr;
                fetch_dst_tmp[m] = admit_dst;
                if (fetch_bytes_tmp != nullptr && p_bytes2 != nullptr) fetch_bytes_tmp[m] = p_bytes2[i];
                final_ptr = admit_dst;
                ++m;
                ++d2d_admits;
            }
        } else {
            fetch_src_tmp[m] = want;
            fetch_dst_tmp[m] = admit_dst;
            if (fetch_bytes_tmp != nullptr && p_bytes2 != nullptr) fetch_bytes_tmp[m] = p_bytes2[i];
            final_ptr = (admit_dst != 0ull)
                            ? admit_dst
                            : (stage_base + (unsigned long long) m * (unsigned long long) blob_bytes);
            ++m;
        }
        p_ptr2[i] = final_ptr;
        if (unify_ptr != nullptr) {
            unify_ptr[n_hit + i] = final_ptr;
            unify_start[n_hit + 1 + i] = unify_start2[i + 1];
        }
    }
    if (unify_counts != nullptr && n2 > 0) {
        unify_counts[0] = n_hit + n2;
    }
    *fetch_n_tmp = m;
    if (la_stats != nullptr) {
        if (hits > 0ull) atomicAdd(&la_stats[1], hits);
        if (n2 > 0) atomicAdd(&la_stats[2], (unsigned long long) n2);
        if (d2d_admits > 0ull) atomicAdd(&la_stats[3], d2d_admits);
    }
}

// Queue 9.5 (SLENDER_ZERO_DOORBELL): 1-block all-GPU device-paged planner.
// Splits routed entries into resident VRAM hits (ptr/start/counts[0]) and pinned PCIe misses (ptr2/start2/counts[2]).
// Sets *skip = ring iff EVERY miss is pinned (host_ptrs_layer[e] != 0) and unique misses <= staging_cap; else *skip = 0.
__global__ void __launch_bounds__(256) device_paged_plan_kernel(
    const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
    const unsigned long long* __restrict__ host_ptrs, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    int32_t* __restrict__ pl, long long capx, int staging_cap, uint32_t* skip, uint32_t ring,
    const uint8_t* __restrict__ expert_tier, const uint32_t* __restrict__ tier_bytes,
    uint32_t* __restrict__ bytes2) {
    constexpr int NT = 256;
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_hit_excl[NT];
    __shared__ int32_t s_hit_wsum[NW];
    __shared__ int32_t s_miss_excl[NT];
    __shared__ int32_t s_miss_wsum[NW];
    __shared__ int s_fallback;
    const int tid = (int) threadIdx.x;
    if (tid == 0) s_fallback = 0;
    __syncthreads();

    int32_t eid = -1;
    int32_t slot = -1;
    unsigned long long hptr = 0ull;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        if (eid >= 0 && eid < n_expert) {
            slot = res[eid];
            if (slot < 0) {
                hptr = host_ptrs[eid];
                if (hptr == 0ull) atomicOr(&s_fallback, 1);
            }
        } else {
            atomicOr(&s_fallback, 1);
        }
    }
    __syncthreads();
    if (s_fallback != 0) {
        if (tid == 0) *skip = 0u;
        return;
    }

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n) {
        for (int j = 0; j < n; ++j) {
            if (s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }
    const bool is_first_hit = (tid < n && first_j == tid && slot >= 0);
    const bool is_first_miss = (tid < n && first_j == tid && slot < 0);
    const int hit_pack = is_first_hit ? ((count_same << 16) | 1) : 0;
    const int miss_pack = is_first_miss ? ((count_same << 16) | 1) : 0;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int hpref = hit_pack;
    int mpref = miss_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int hup = __shfl_up_sync(0xffffffffu, hpref, d);
        const int mup = __shfl_up_sync(0xffffffffu, mpref, d);
        if (lane >= d) { hpref += hup; mpref += mup; }
    }
    s_hit_excl[tid] = hpref - hit_pack;
    s_miss_excl[tid] = mpref - miss_pack;
    if (lane == 31) {
        s_hit_wsum[warp] = hpref;
        s_miss_wsum[warp] = mpref;
    }
    __syncthreads();

    int total_hit_pack = 0, total_miss_pack = 0;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        total_hit_pack += s_hit_wsum[w];
        total_miss_pack += s_miss_wsum[w];
    }
    const int hit_groups = total_hit_pack & 0xffff;
    const int hit_entries = total_hit_pack >> 16;
    const int miss_groups = total_miss_pack & 0xffff;
    if (miss_groups > staging_cap) {
        if (tid == 0) *skip = 0u;
        return;
    }

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    unsigned long long* ptr2 = ptr + capx;
    int32_t* start2 = pl + ptr_off + 4 * capx;

    if (is_first_hit) {
        int tot = s_hit_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < warp) tot += s_hit_wsum[w];
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[grp_idx] = ent_start;
    } else if (is_first_miss) {
        int tot = s_miss_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w)
            if (w < warp) tot += s_miss_wsum[w];
        const int grp_idx = tot & 0xffff;
        const int ent_start = hit_entries + (tot >> 16);
        ptr2[grp_idx] = hptr;
        start2[grp_idx] = ent_start;
        if (bytes2 != nullptr && expert_tier != nullptr && tier_bytes != nullptr) {
            bytes2[grp_idx] = tier_bytes[expert_tier[eid] & 3u];
        }
    }
    if (tid < n) {
        const int fj_warp = first_j >> 5;
        int out_idx;
        if (slot >= 0) {
            int fj_tot = s_hit_excl[first_j];
#pragma unroll
            for (int w = 0; w < NW; ++w)
                if (w < fj_warp) fj_tot += s_hit_wsum[w];
            out_idx = (fj_tot >> 16) + rank_in_group;
        } else {
            int fj_tot = s_miss_excl[first_j];
#pragma unroll
            for (int w = 0; w < NW; ++w)
                if (w < fj_warp) fj_tot += s_miss_wsum[w];
            out_idx = hit_entries + (fj_tot >> 16) + rank_in_group;
        }
        dst[out_idx] = tid;
        tok[out_idx] = tid / k;
    }
    __syncthreads();
    if (tid == 0) {
        start[hit_groups] = hit_entries;
        start2[miss_groups] = n;
        counts[0] = hit_groups;
        counts[1] = n;
        counts[2] = miss_groups;
        __threadfence();
        *skip = ring;
    }
}

// Queue 9.5 (SLENDER_ZERO_DOORBELL): doorbell publish paired with device_paged_plan.
// When *skip == ring, avoids copying x/ids over PCIe, signals gpu_handled[ring-1] = 1, and raises *seq = ring.
__global__ void doorbell_publish_skip_kernel(
    const float* __restrict__ x, const int32_t* __restrict__ ids, int n, int k,
    float* x_out, int32_t* ids_out, uint32_t* seq, const volatile uint32_t* skip,
    uint32_t* gpu_handled, uint32_t ring) {
    const bool skipped = (*skip == ring);
    if (!skipped) {
        for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) x_out[i] = x[i];
        if ((int) threadIdx.x < k) ids_out[threadIdx.x] = ids[threadIdx.x];
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        ((volatile uint32_t*) gpu_handled)[ring - 1] = skipped ? 1u : 0u;
        __threadfence_system();
        *(volatile uint32_t*) seq = ring;
        __threadfence_system();
    }
}

// Queue 9.5: zeroes all rows when *skip == value; otherwise zeroes GPU-planned rows in hit_rows[0..*n_hits)
// and copies only CPU rows from mapped src (safe for both zero-doorbell fast path and host fallback).
__global__ void copy_rows_or_zero_from_mapped_kernel(
    float4* __restrict__ dst, const volatile float4* src, int64_t row4,
    const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
    const volatile uint32_t* skip, uint32_t value) {
    const int row = (int) blockIdx.x;
    __shared__ int zero_row;
    if (threadIdx.x == 0) {
        if (*skip == value) {
            zero_row = 1;
        } else {
            int h = 0;
            const int c = *count;
            for (int i = 0; i < c; ++i) h |= (hit_rows[i] == row);
            zero_row = h;
        }
    }
    __syncthreads();
    float4* d = dst + (int64_t) row * row4;
    if (zero_row) {
        for (int64_t i = (int64_t) threadIdx.x; i < row4; i += (int64_t) blockDim.x)
            d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = (int64_t) threadIdx.x; i < row4; i += (int64_t) blockDim.x)
            d[i] = const_cast<const float4*>(sr)[i];
    }
}

}  // namespace

void resident_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                        const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                        int32_t* hit_plan, long long capx, void* stream) {
    if (n_entries <= 0 || n_entries > 256) {
        std::fprintf(stderr, "resident_hits_plan: %d entries out of range (1..256)\n", n_entries);
        std::exit(1);
    }
#if !defined(__HIPCC__)
    if (n_entries <= 32 && route_and_plan_256x8_supported()) {
        resident_hits_plan_warp_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
            ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, hit_plan, capx);
        check("resident_hits_plan");
        return;
    }
#endif
    resident_hits_plan_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        ids, n_entries, k, res_layer, n_expert, cache_base, slot_off, blob, hit_plan, capx);
    check("resident_hits_plan");
}

void lookahead_plan(const float* x, const void* w_router_next, int w_dtype, const int32_t* res_next,
                    const unsigned long long* host_ptrs_next, int n_tok, int n_embd, int n_expert,
                    int k_eff, int cap, int pcie_num_hint, int min_votes,
                    float* la_logits, unsigned long long* la_src, int32_t* la_n,
                    unsigned long long* la_stats, void* stream,
                    const uint8_t* expert_tier_next, const uint32_t* tier_bytes_next,
                    uint32_t* la_bytes, const int32_t* la_cap_dev) {
    if (n_expert <= 512 && la_logits != nullptr) {
        const int blocks = (n_expert + 7) / 8;
        const int g = blocks > 64 ? 64 : (blocks < 1 ? 1 : blocks);
        lookahead_gemv_kernel<<<g, 256, 0, (cudaStream_t) stream>>>(
            x, w_router_next, w_dtype, n_tok, n_embd, n_expert, la_logits, la_cap_dev);
        lookahead_plan_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
            la_logits, res_next, host_ptrs_next, n_tok, n_expert,
            k_eff, cap, pcie_num_hint, min_votes, la_src, la_n, la_stats,
            expert_tier_next, tier_bytes_next, la_bytes, la_cap_dev);
    } else {
        lookahead_plan_large_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
            x, w_router_next, w_dtype, res_next, host_ptrs_next, n_tok, n_embd, n_expert,
            cap, la_src, la_n, la_stats, expert_tier_next, tier_bytes_next, la_bytes);
    }
    check("lookahead_plan");
}

void lookahead_match(unsigned long long* p_ptr2, const unsigned long long* p_dst2, const int32_t* p_n2,
                     const unsigned long long* la_src, const int32_t* la_n, const uint8_t* la_stage,
                     uint8_t* stage, int64_t blob_bytes, int staging_cap, int la_cap,
                     unsigned long long* fetch_src_tmp, unsigned long long* fetch_dst_tmp,
                     int32_t* fetch_n_tmp, unsigned long long* la_stats, void* stream,
                     const uint32_t* p_bytes2, uint32_t* fetch_bytes_tmp,
                     unsigned long long* unify_ptr, int32_t* unify_start,
                     int32_t* unify_counts, const int32_t* unify_start2) {
    lookahead_match_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        p_ptr2, p_dst2, p_n2, la_src, la_n, (unsigned long long) la_stage, (unsigned long long) stage,
        (long long) blob_bytes, staging_cap, la_cap, fetch_src_tmp, fetch_dst_tmp, fetch_n_tmp, la_stats,
        p_bytes2, fetch_bytes_tmp, unify_ptr, unify_start, unify_counts, unify_start2);
    check("lookahead_match");
}

void device_paged_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer,
                       const unsigned long long* host_ptrs_layer, int n_expert, const uint8_t* cache_base,
                       const unsigned long long* slot_off, long long blob, int32_t* plan, long long capx,
                       int staging_cap, uint32_t* skip, uint32_t ring, void* stream,
                       const uint8_t* expert_tier, const uint32_t* tier_bytes, uint32_t* bytes2) {
    if (n_entries <= 0 || n_entries > 256) {
        std::fprintf(stderr, "device_paged_plan: %d entries out of range (1..256)\n", n_entries);
        std::exit(1);
    }
    device_paged_plan_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        ids, n_entries, k, res_layer, host_ptrs_layer, n_expert, cache_base, slot_off, blob,
        plan, capx, staging_cap, skip, ring, expert_tier, tier_bytes, bytes2);
    check("device_paged_plan");
}

void doorbell_publish_skip(const float* x, const int32_t* ids, int64_t n, int64_t k, float* x_out, int32_t* ids_out,
                           uint32_t* d_seq, const uint32_t* skip, uint32_t* gpu_handled, uint32_t ring, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish_skip: k too large\n"); std::exit(1); }
    doorbell_publish_skip_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, (int) n, (int) k, x_out, ids_out, d_seq, skip, gpu_handled, ring);
    check("doorbell_publish_skip");
}

void copy_rows_or_zero_from_mapped(float* dst, const float* src, int64_t rows, int64_t width,
                                   const int32_t* hit_rows, const int32_t* n_hits,
                                   const uint32_t* skip, uint32_t value, void* stream) {
    if (rows <= 0 || width <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_or_zero_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    copy_rows_or_zero_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width / 4, hit_rows, n_hits, skip, value);
    check("copy_rows_or_zero_from_mapped");
}

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n, volatile unsigned long long* t_out) {
    if (threadIdx.x == 0) {
        while (*flag < value) slender_spin_pause();
        __threadfence_system();
        if (t_out != nullptr) *t_out = slender_now_ns();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__global__ void write_u32_max_kernel(uint32_t* d_flag, uint32_t value) {
    __threadfence_system();
    atomicMax(d_flag, value);
    __threadfence();
}

__global__ void wait_flag_ge_dual_kernel(const volatile uint32_t* d_flag, const volatile uint32_t* m_flag,
                                         uint32_t value, const volatile uint32_t* skip,
                                         volatile unsigned long long* t_in,
                                         volatile unsigned long long* t_out) {
    if (t_in != nullptr) *t_in = slender_now_ns();
    if (skip != nullptr && *skip == value) {
        if (t_out != nullptr) *t_out = slender_now_ns();
        return;
    }
    uint32_t spins = 0;
    while (*d_flag < value) {
        if ((spins++ & 15u) == 0u && *m_flag >= value) break;
        slender_spin_pause();
    }
    __threadfence_system();
    if (t_out != nullptr) *t_out = slender_now_ns();
}

__global__ void wait_copy_i32_unless_cond_kernel(const volatile uint32_t* flag, uint32_t value,
                                                 int32_t* __restrict__ dst, const volatile int32_t* src,
                                                 int n, const volatile uint32_t* skip,
                                                 volatile unsigned long long* t_out,
                                                 unsigned long long cond_fetch,
                                                 unsigned long long cond_run) {
    __shared__ int s_skipped;
    __shared__ int s_has_pcie;
    if (threadIdx.x == 0) {
        const bool sk = (skip != nullptr && *skip == value);
        s_skipped = sk ? 1 : 0;
        s_has_pcie = 0;
        if (!sk) {
            while (*flag < value) slender_spin_pause();
            __threadfence_system();
        }
        if (t_out != nullptr) *t_out = slender_now_ns();
    }
    __syncthreads();
    if (!s_skipped) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int32_t val = src[i];
            dst[i] = val;
            if (i == 2) s_has_pcie = (val > 0 ? 1 : 0);
        }
        __syncthreads();
    }
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (threadIdx.x == 0) {
        const unsigned int hp = (!s_skipped && s_has_pcie != 0) ? 1u : 0u;
        if (cond_fetch != 0ull) cudaGraphSetConditional((cudaGraphConditionalHandle) cond_fetch, hp);
        if (cond_run != 0ull) cudaGraphSetConditional((cudaGraphConditionalHandle) cond_run, hp);
    }
#else
    (void) cond_fetch;
    (void) cond_run;
#endif
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream, unsigned long long* t_out) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n, t_out);
    check("wait_copy_i32_from_mapped");
}

void write_u32_max(uint32_t* d_flag, uint32_t value, void* stream) {
    write_u32_max_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, value);
    check("write_u32_max");
}

void wait_flag_ge_dual(const uint32_t* d_flag, const uint32_t* m_flag, uint32_t value, const uint32_t* skip,
                       unsigned long long* t_in, unsigned long long* t_out, void* stream) {
    wait_flag_ge_dual_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, m_flag, value, skip, t_in, t_out);
    check("wait_flag_ge_dual");
}

void wait_copy_i32_unless_cond(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               const uint32_t* skip, unsigned long long* t_out,
                               unsigned long long cond_fetch, unsigned long long cond_run, void* stream) {
    wait_copy_i32_unless_cond_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(
        flag, value, dst, src, (int) n, skip, t_out, cond_fetch, cond_run);
    check("wait_copy_i32_unless_cond");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tok), 256, 0,
                                  (cudaStream_t) stream>>>(codes, scales, offsets, tokens, n, code_bits, code_bias,
                                                           group_elems, row_codes, row_groups, out);
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void hc_mean_streams(const float* R, float* out, int64_t n_embd, int hc, void* stream) {
    hc_mean_streams_kernel<<<(unsigned) ((n_embd + 255) / 256), 256, 0, (cudaStream_t) stream>>>(R, out, n_embd, hc);
    check("hc_mean_streams");
}

void route_marginal_stats(const int32_t* ids, int n, int k, unsigned long long* acc, void* stream) {
    route_marginal_stats_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, n, k, acc);
    check("route_marginal_stats");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler.  Pdl: launched inside a PDL
// stretch, the stamp lets the next kernel launch at once and takes its time when the one before it has finished.
namespace {
template <bool Pdl>
__global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    if constexpr (Pdl) {
        pdl_trigger();
        pdl_wait();
    }
    unsigned long long t;
#if defined(SLENDER_HIP_GFX906)
    t = wall_clock64() * 40ull;   // gfx906: the wall clock runs at 25 MHz (hipDeviceAttributeWallClockRate) -> ns
#elif defined(__HIPCC__)
    t = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    buf[i] = t;
}
}  // namespace
namespace {
__global__ void noop_kernel() {}
}  // namespace
void gpu_noop(void* stream) { noop_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(); }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    if (pdl_scope()) launch_pdl(gpu_stamp_kernel<true>, dim3(1), dim3(1), 0, (cudaStream_t) stream, buf, i);
    else gpu_stamp_kernel<false><<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
__global__ void copy_rows_strided_kernel(float4* __restrict__ dst, const float4* __restrict__ src, long long rows,
                                         int w4, int src_w4) {
    const long long total = rows * w4;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long r = i / w4, c = i - r * w4;
        dst[i] = src[r * src_w4 + c];
    }
}
}  // namespace
void copy_rows_strided(float* dst, const float* src, int64_t rows, int64_t w, int64_t src_w, void* stream) {
    if (rows <= 0 || w <= 0) return;
    if ((w & 3) || (src_w & 3) || src_w < w || ((uintptr_t) dst & 15) || ((uintptr_t) src & 15)) {
        std::fprintf(stderr, "copy_rows_strided: widths must be multiples of 4 floats (src_w >= w), pointers 16-byte "
                             "aligned\n");
        std::exit(1);
    }
    const long long total = (long long) rows * (w / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 256 ? (total + 255) / 256 : 256);
    copy_rows_strided_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, rows,
                                                                         (int) (w / 4), (int) (src_w / 4));
    check("copy_rows_strided");
}

// ---- programmatic dependent launch (pdl.hpp)
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}

bool pdl_supported() {
#if defined(__HIPCC__) || !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    return false;   // HIP; or a CUDA runtime without the capture-dependency query pdl_launch_ok needs
#else
    // per device (a layer split runs on several): 1 = runs, 2 = does not.  sm_90+ (the card's, or SLENDER_EMULATE_CC's),
    // and code built for it: on a build with only older code the driver JIT-compiles PTX without griddepcontrol.
    static std::atomic<int> state[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int s = state[dev].load(std::memory_order_relaxed);
    if (s == 0) {
        // SLENDER_DF_PDL: 1 / 2 = on for every window graph, 0 = off; unset = on for a compute capability 12.0 card (SLENDER_SM120_PERF=0 turns
        // that off), where the verifier asks for it for the all-resident graph only (BW-MEASURE, E21: +0.3..+0.5% decode there, bit-identical;
        // -1.6% .. -4.5% in the doorbell graph of a partly resident cache)
        static const int env_mode = [] { const char* v = std::getenv("SLENDER_DF_PDL"); return v == nullptr ? -1 : (std::atoi(v) != 0 ? 1 : 0); }();
        int major = 0, minor = 0;
        cudaFuncAttributes fa{};
        const bool on_attr = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const bool env_on = env_mode == 1 || (env_mode < 0 && on_attr && slender::sm120_default(major, minor));
        const bool on = env_on && on_attr &&
                        slender::cc_major_of(major) >= 9 &&
                        cudaFuncGetAttributes(&fa, gpu_stamp_kernel<true>) == cudaSuccess && fa.ptxVersion >= 90 &&
                        fa.binaryVersion >= 90;
        cudaGetLastError();
        s = on ? 1 : 2;
        state[dev].store(s, std::memory_order_relaxed);
    }
    return s == 1;
#endif
}

#if !defined(__HIPCC__)
bool pdl_launch_ok(const void* kernel, cudaStream_t stream) {
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12030
    (void) kernel; (void) stream;
    return false;
#else
    // the kernel's own code is sm_90+ (each kernel checked once per device: its PTX, or a JIT from older PTX, decides)
    {
        static std::mutex mu;
        static std::vector<std::pair<std::pair<const void*, int>, bool>> seen;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        std::lock_guard<std::mutex> lock(mu);
        bool found = false, ok = false;
        for (const auto& e : seen)
            if (e.first.first == kernel && e.first.second == dev) { found = true; ok = e.second; break; }
        if (!found) {
            cudaFuncAttributes fa{};
            ok = cudaFuncGetAttributes(&fa, kernel) == cudaSuccess && fa.ptxVersion >= 90 && fa.binaryVersion >= 90;
            cudaGetLastError();
            seen.push_back({{kernel, dev}, ok});
        }
        if (!ok) return false;
    }
    // every node the next captured node will depend on is a kernel (CUDA allows a programmatic edge only between two
    // kernel nodes): never after a memcpy, memset, host or event node.  A join of branches gives several kernels, a
    // programmatic edge from each; SLENDER_DF_PDL=2 allows a single predecessor only.
    static const int mode = [] { const char* v = std::getenv("SLENDER_DF_PDL"); return v ? std::atoi(v) : 1; }();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edges = nullptr;
    size_t n = 0;
#if CUDART_VERSION >= 13000
    const cudaError_t e = cudaStreamGetCaptureInfo(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#else
    const cudaError_t e = cudaStreamGetCaptureInfo_v3(stream, &status, nullptr, nullptr, &deps, &edges, &n);
#endif
    if (e != cudaSuccess) { cudaGetLastError(); return false; }
    if (status != cudaStreamCaptureStatusActive || n == 0 || deps == nullptr) return false;
    if (mode == 2 && n != 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (edges != nullptr && (edges[i].type != cudaGraphDependencyTypeDefault || edges[i].from_port != 0 ||
                                 edges[i].to_port != 0))
            return false;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(deps[i], &type) != cudaSuccess) { cudaGetLastError(); return false; }
        if (type != cudaGraphNodeTypeKernel) return false;
    }
    return true;
#endif
}
#endif

// ================================ Mapped 2-bit Q8_0 MTP Draft Head Screener ================================
// Packs a pruned draft vocabulary subset (+ dynamic OOV tail) directly from the main Q8_0 LM head into a
// 2.5-bit/weight 2-bit proxy (~25 MiB for 41K rows @ N=2048 vs 46.7 MB Q4_0 / 85 MiB Q8_0), then runs:
//   Stage 1: 2-bit streaming scan over all n_rows, emitting top-4 candidates/tile + per-tile softmax (max, sum).
//   Stage 2: 64-bit radix select of top k_cand candidates, exact Q8_0 rescore directly from the main head
//            (supporting BOTH standard GGML Q8_0 and 4+2+2 in-place bit-plane layout), and exact+tail softmax prob.
namespace {

constexpr int kMtpScrTopPer = 4;
constexpr int kMtpScrMinCand = 32;
constexpr int kMtpScrMaxCand = 512;

struct MtpScrQ80B {
    __half d;
    int8_t qs[32];
};

struct MtpScrQ81B {
    half2 ds;
    int8_t qs[32];
};

static_assert(sizeof(MtpScrQ80B) == 34 && sizeof(MtpScrQ81B) == 36, "GGML Q8_0 / Q8_1 block sizes");

__host__ __device__ inline int64_t mtp_scr_tiles(int64_t n_rows) { return (n_rows + 31) / 32; }
__host__ __device__ constexpr int mtp_scr_nw4(int n_in) { return n_in / 64; }

inline size_t mtp_scr_payload_bytes(int64_t n_rows, int n_in) {
    return (size_t) mtp_scr_tiles(n_rows) * (size_t) mtp_scr_nw4(n_in) * 32u * 16u;
}

inline size_t mtp_scr_total_bytes(int64_t n_rows, int n_in) {
    return (size_t) mtp_scr_tiles(n_rows) * (size_t) mtp_scr_nw4(n_in) * 32u * 20u;
}

inline size_t mtp_scr_cand_bytes(int64_t n_rows) {
    return ((size_t) mtp_scr_tiles(n_rows) * (size_t) kMtpScrTopPer * sizeof(float2) + 255u) & ~size_t(255u);
}

inline uint16_t* mtp_scr_scales(void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(screen) + mtp_scr_payload_bytes(n_rows, n_in));
}

inline const uint32_t* mtp_scr_scales_u32(const void* screen, int64_t n_rows, int n_in) {
    return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(screen) + mtp_scr_payload_bytes(n_rows, n_in));
}

__device__ __forceinline__ float mtp_scr_warp_sum(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}

__device__ __forceinline__ float mtp_scr_warp_max(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
    return x;
}

#if defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T mtp_scr_ld_stream(const T* p) { return *p; }
template <typename T>
__device__ __forceinline__ T mtp_scr_ld_global(const T* p) { return *p; }
#else
template <typename T>
__device__ __forceinline__ T mtp_scr_ld_stream(const T* p) { return __ldcs(p); }
template <typename T>
__device__ __forceinline__ T mtp_scr_ld_global(const T* p) { return __ldcg(p); }
#endif

__device__ __forceinline__ int mtp_scr_q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

__device__ __forceinline__ int mtp_scr_q2_level(float w, float sh) {
    return min(3, max(0, (int) floorf(w / sh + 2.0f)));
}

// Bit-exact 4+2+2 in-place bit-plane recombine (matches q80_bitplane_head.cu:recombine_q8x4_422).
__device__ __forceinline__ int mtp_scr_recombine_422(uint16_t hp, uint8_t mp, uint8_t lp) {
    const uint32_t h = ((uint32_t) (hp & 0x000Fu) << 4) |
                       ((uint32_t) (hp & 0x00F0u) << 8) |
                       ((uint32_t) (hp & 0x0F00u) << 12) |
                       ((uint32_t) (hp & 0xF000u) << 16);
    const uint32_t m = ((uint32_t) (mp & 0x03u) << 2) |
                       ((uint32_t) (mp & 0x0Cu) << 8) |
                       ((uint32_t) (mp & 0x30u) << 14) |
                       ((uint32_t) (mp & 0xC0u) << 20);
    const uint32_t l = (uint32_t) (lp & 0x03u) |
                       ((uint32_t) (lp & 0x0Cu) << 6) |
                       ((uint32_t) (lp & 0x30u) << 12) |
                       ((uint32_t) (lp & 0xC0u) << 18);
    return (int) (h | m | l);
}

template <int NB>
__device__ __forceinline__ float mtp_scr_bp_load_d(const uint8_t* __restrict__ bp, int64_t n_vocab, int wr, int b) {
    const int n_full = (int) (n_vocab >> 4);
    const int tile = wr >> 4;
    const int rit = wr & 15;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(bp + (size_t) n_vocab * NB * 16u);
    uint16_t db;
    if (tile < n_full) {
        const size_t tb = (size_t) tile * NB + b;
        db = d_base[tb * 16u + (size_t) rit];
    } else {
        const uint16_t* tail_d = d_base + (size_t) n_full * NB * 16u;
        db = tail_d[(size_t) rit * NB + b];
    }
    return __half2float(__ushort_as_half(db));
}

template <int NB>
__device__ __forceinline__ int mtp_scr_bp_load_word(const uint8_t* __restrict__ bp, int64_t n_vocab, int wr, int b,
                                                    int widx) {
    const int n_full = (int) (n_vocab >> 4);
    const int tile = wr >> 4;
    const int rit = wr & 15;
    const int tig = widx & 3;
    const int hi_half = widx >> 2;
    const uint8_t* mid2_base = bp + (size_t) n_vocab * NB * 18u;
    const uint8_t* lo2_base = bp + (size_t) n_vocab * NB * 26u;
    if (tile < n_full) {
        const size_t tb = (size_t) tile * NB + b;
        const int g = rit & 7;
        const int is_r1 = (rit >> 3) & 1;
        const int lane_bp = (g << 2) | tig;
        const uint2 hp_u2 = reinterpret_cast<const uint2*>(bp)[tb * 32u + (size_t) lane_bp];
        const uint32_t hw = hi_half ? hp_u2.y : hp_u2.x;
        const uint16_t hp = (uint16_t) (is_r1 ? (hw >> 16) : (hw & 0xffffu));
        const int shift = 8 * (2 * hi_half + is_r1);
        const uint32_t mw = reinterpret_cast<const uint32_t*>(mid2_base)[tb * 32u + (size_t) lane_bp];
        const uint32_t lw = reinterpret_cast<const uint32_t*>(lo2_base)[tb * 32u + (size_t) lane_bp];
        return mtp_scr_recombine_422(hp, (uint8_t) ((mw >> shift) & 0xffu), (uint8_t) ((lw >> shift) & 0xffu));
    }
    const size_t idx = (size_t) rit * NB + b;
    const uint32_t* tail_hi4 = reinterpret_cast<const uint32_t*>(bp + (size_t) n_full * NB * 256u);
    const uint16_t* tail_mid2 = reinterpret_cast<const uint16_t*>(mid2_base + (size_t) n_full * NB * 128u);
    const uint16_t* tail_lo2 = reinterpret_cast<const uint16_t*>(lo2_base + (size_t) n_full * NB * 128u);
    const uint32_t hw = tail_hi4[idx * 4u + (size_t) tig];
    const uint16_t mw = tail_mid2[idx * 4u + (size_t) tig];
    const uint16_t lw = tail_lo2[idx * 4u + (size_t) tig];
    const uint16_t hp = (uint16_t) (hi_half ? (hw >> 16) : (hw & 0xffffu));
    const uint8_t mp = (uint8_t) (hi_half ? (mw >> 8) : (mw & 0xffu));
    const uint8_t lp = (uint8_t) (hi_half ? (lw >> 8) : (lw & 0xffu));
    return mtp_scr_recombine_422(hp, mp, lp);
}

// Pack rows [row0, row0 + n_pack) into the 2-bit proxy, reading wr = idx_map[row] directly from the main Q8_0 head.
template <int N_IN, bool BP_INPLACE>
__global__ void __launch_bounds__(128) mtp_scr_pack_kernel(const uint8_t* __restrict__ head_bytes,
                                                           const int32_t* __restrict__ idx_map,
                                                           int64_t row0, int64_t n_pack, int64_t n_vocab,
                                                           uint4* __restrict__ wq, uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    constexpr int kNw4 = mtp_scr_nw4(N_IN);
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t blk_id = (int64_t) blockIdx.x * 4 + warp_in_blk;
    if (blk_id >= n_pack * NB) return;

    const int64_t row = row0 + blk_id / NB;
    const int g = (int) (blk_id % NB);
    const int tile = (int) (row >> 5);
    const int rlane = (int) (row & 31);
    const int w4 = g >> 1;
    const int h = g & 1;
    uint32_t* wd = reinterpret_cast<uint32_t*>(wq) + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 4 + 2 * h;
    uint16_t* sd = sc + (((size_t) tile * kNw4 + w4) * 32 + rlane) * 2 + h;

    const int32_t wr = idx_map != nullptr ? idx_map[row] : (int32_t) row;
    if (wr < 0 || (int64_t) wr >= n_vocab) {
        if (lane == 0) {
            wd[0] = 0u;
            wd[1] = 0u;
            *sd = __half_as_ushort(__float2half(0.0f));
        }
        return;
    }

    float w;
    if constexpr (BP_INPLACE) {
        const float d = mtp_scr_bp_load_d<NB>(head_bytes, n_vocab, wr, g);
        const int q4 = mtp_scr_bp_load_word<NB>(head_bytes, n_vocab, wr, g, lane >> 2);
        const int8_t qi = (int8_t) ((q4 >> (8 * (lane & 3))) & 0xff);
        w = d * (float) qi;
    } else {
        const MtpScrQ80B* b = reinterpret_cast<const MtpScrQ80B*>(head_bytes) + (size_t) wr * NB + g;
        w = __half2float(b->d) * (float) b->qs[lane];
    }

    const float amax_raw = mtp_scr_warp_max(fabsf(w));
    if (amax_raw == 0.0f) {
        if (lane == 0) {
            wd[0] = 0u;
            wd[1] = 0u;
            *sd = __half_as_ushort(__float2half(0.0f));
        }
        return;
    }

    const float amax = fmaxf(amax_raw, 1e-9f);
    float best_s = amax / 1.5f;
    float best_e = INFINITY;
#pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = (amax / 1.5f) * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        const float r = ((float) mtp_scr_q2_level(w, sh) - 1.5f) * sh - w;
        const float e = mtp_scr_warp_sum(r * r);
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }

    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    const int lv = mtp_scr_q2_level(w, sh);
    const float recon = ((float) lv - 1.5f) * sh;
    const float ww = mtp_scr_warp_sum(w * w);
    const float wr_dot = mtp_scr_warp_sum(w * recon);
    if (wr_dot > 0.0f) hs = __float2half(sh * sqrtf(ww / wr_dot));

    const int l1 = lane & 15;
    const int ii = l1 >> 2;
    const int bb = l1 & 3;
    uint32_t word = (uint32_t) lv << (8 * bb + 2 * ii);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) word |= __shfl_xor_sync(0xffffffffu, word, o);
    const uint32_t word1 = __shfl_sync(0xffffffffu, word, 16);
    if (lane == 0) {
        wd[0] = word;
        wd[1] = word1;
        *sd = __half_as_ushort(hs);
    }
}

// Stage 1: single-column 2-bit proxy scan over all n_rows, emitting top-4 candidates/tile + optional tile softmax (max, sum).
template <int N_IN>
__global__ void __launch_bounds__(128) mtp_scr_score_kernel(const uint4* __restrict__ wq,
                                                            const uint32_t* __restrict__ sc,
                                                            const MtpScrQ81B* x_, int n_rows,
                                                            const int32_t* __restrict__ idx_map,
                                                            float2* cand_, float2* part_) {
    constexpr int kNw4 = mtp_scr_nw4(N_IN);
    constexpr int NW = kNw4 / 4;
    constexpr int NB = N_IN / 32;
    static_assert(N_IN % 256 == 0 && NB <= 128, "N_IN must be a multiple of 256 with NB <= 128");

    const MtpScrQ81B* SLENDER_PDL_RESTRICT x = x_;
    float2* SLENDER_PDL_RESTRICT cand = cand_;
    float2* SLENDER_PDL_RESTRICT part = part_;

    __shared__ __align__(16) int xi[N_IN / 4];
    __shared__ float xs[NB];
    __shared__ float xdd[NB];
    __shared__ float red[4][32];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = (int) blockIdx.x;
    const size_t base = ((size_t) tile * kNw4 + (size_t) warp * NW) * 32 + lane;

    uint4 w_first = mtp_scr_ld_stream(wq + base);
    uint32_t s_first = mtp_scr_ld_stream(sc + base);
    pdl_wait();

    for (int e = tid; e < N_IN / 4; e += 128) {
        xi[e] = reinterpret_cast<const int*>(x[e >> 3].qs)[e & 7];
    }
    if (tid < NB) {
        const int* q = reinterpret_cast<const int*>(x[tid].qs);
        int sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) sum = SLENDER_DP4A(0x01010101, q[k], sum);
        const float d8 = __low2float(x[tid].ds);
        xdd[tid] = d8;
        xs[tid] = d8 * (float) sum;
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const uint4 wj = (j == 0) ? w_first : mtp_scr_ld_stream(wq + base + (size_t) j * 32);
        const uint32_t sj = (j == 0) ? s_first : mtp_scr_ld_stream(sc + base + (size_t) j * 32);
        const int w4 = warp * NW + j;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int g = 2 * w4 + h;
            const uint32_t v0 = (h == 0) ? wj.x : wj.z;
            const uint32_t v1 = (h == 0) ? wj.y : wj.w;
            const float sg = __half2float(__ushort_as_half((unsigned short) (h ? (sj >> 16) : (sj & 0xffffu))));
            const int4 x0 = *reinterpret_cast<const int4*>(&xi[g * 8]);
            const int4 x1 = *reinterpret_cast<const int4*>(&xi[g * 8 + 4]);
            int P = SLENDER_DP4A((int) (v0 & 0x03030303u), x0.x, 0);
            P = SLENDER_DP4A((int) ((v0 >> 2) & 0x03030303u), x0.y, P);
            P = SLENDER_DP4A((int) ((v0 >> 4) & 0x03030303u), x0.z, P);
            P = SLENDER_DP4A((int) ((v0 >> 6) & 0x03030303u), x0.w, P);
            P = SLENDER_DP4A((int) (v1 & 0x03030303u), x1.x, P);
            P = SLENDER_DP4A((int) ((v1 >> 2) & 0x03030303u), x1.y, P);
            P = SLENDER_DP4A((int) ((v1 >> 4) & 0x03030303u), x1.z, P);
            P = SLENDER_DP4A((int) ((v1 >> 6) & 0x03030303u), x1.w, P);
            acc = fmaf(sg, xdd[g] * (float) P - 1.5f * xs[g], acc);
        }
    }

    red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        const int row = tile * 32 + lane;
        const float ninf = __int_as_float(0xff800000);
        float v = red[0][lane] + red[1][lane] + red[2][lane] + red[3][lane];
        if (row >= n_rows || (idx_map != nullptr && idx_map[row] < 0)) v = ninf;

        if (part != nullptr) {
            const float tmax = mtp_scr_warp_max(v);
            const float tsum = mtp_scr_warp_sum(v > ninf ? __expf(v - tmax) : 0.0f);
            if (lane == 0) part[tile] = make_float2(tmax, tsum);
        }

        float2* out = cand + (size_t) tile * kMtpScrTopPer;
#pragma unroll
        for (int k = 0; k < kMtpScrTopPer; ++k) {
            float bv = v;
            int bi = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) out[k] = make_float2(bv, __int_as_float(tile * 32 + bi));
            if (lane == bi) v = ninf;
        }
    }
    pdl_trigger();
}

template <int NB, bool BP_INPLACE>
__device__ __forceinline__ float mtp_scr_row_dot(const uint8_t* __restrict__ head_bytes, int64_t n_vocab, int wr,
                                                 const int4* __restrict__ xe, int lane) {
    constexpr int NP = (NB + 31) / 32;
    const int kqs = 2 * (lane & 3);
    const int ldiv = lane >> 2;
    const int lmod = lane & 3;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    auto block_dot = [&](int b, float& acc) {
        if (b >= NB) return;
        const int4 e = xe[b * 4 + lmod];
        int w0, w1;
        float d;
        if constexpr (BP_INPLACE) {
            d = mtp_scr_bp_load_d<NB>(head_bytes, n_vocab, wr, b);
            w0 = mtp_scr_bp_load_word<NB>(head_bytes, n_vocab, wr, b, kqs);
            w1 = mtp_scr_bp_load_word<NB>(head_bytes, n_vocab, wr, b, kqs + 1);
        } else {
            const MtpScrQ80B* blk = reinterpret_cast<const MtpScrQ80B*>(head_bytes) + (size_t) wr * NB + b;
            d = __half2float(blk->d);
            w0 = mtp_scr_q80_word(blk->qs, kqs);
            w1 = mtp_scr_q80_word(blk->qs, kqs + 1);
        }
        int sumi = SLENDER_DP4A(w0, e.x, 0);
        sumi = SLENDER_DP4A(w1, e.y, sumi);
        acc += d * __int_as_float(e.z) * (float) sumi;
    };
#pragma unroll
    for (int p = 0; p < NP; ++p) {
        block_dot(ldiv + 32 * p, s0);
        block_dot(8 + ldiv + 32 * p, s1);
        block_dot(16 + ldiv + 32 * p, s2);
        block_dot(24 + ldiv + 32 * p, s3);
    }
    return mtp_scr_warp_sum(((s0 + s1) + s2) + s3);
}

__device__ __forceinline__ unsigned long long mtp_scr_cand_key(float2 c) {
    const unsigned u = __float_as_uint(c.x);
    const unsigned o = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) o << 32) | (unsigned) (0xffffffffu - (unsigned) __float_as_int(c.y));
}

struct MtpScrFinalShared {
    int list[kMtpScrMaxCand];
    float ex[kMtpScrMaxCand];
    float approx[kMtpScrMaxCand];
    int hist[256];
    float sm_m[16];
    float sm_z[16];
    float sm_ex[16];
    float sm_ap[16];
    unsigned long long want;
    float best_v;
    int best_r;
    int cnt;
    int need;
};

// Stage 2: radix-select exact top k_cand rows, rescore exact Q8_0 directly from main head (standard or 4+2+2 inplace),
// pick top-1 token, and optionally compute exact-rescored + 2-bit-tail softmax probability.
template <int N_IN, bool BP_INPLACE>
__global__ void __launch_bounds__(512) mtp_scr_top1_kernel(const uint8_t* __restrict__ head_bytes,
                                                           const MtpScrQ81B* x_, int n_rows, int64_t n_tiles,
                                                           int64_t n_vocab, const float2* cand_,
                                                           const float2* part_, int k_cand,
                                                           const int32_t* __restrict__ idx_map, int map_out,
                                                           int32_t* out_tok_, float* out_prob_) {
    constexpr int NB = N_IN / 32;
    const MtpScrQ81B* SLENDER_PDL_RESTRICT x = x_;
    const float2* SLENDER_PDL_RESTRICT cand = cand_;
    const float2* SLENDER_PDL_RESTRICT part = part_;
    int32_t* SLENDER_PDL_RESTRICT out_tok = out_tok_;
    float* SLENDER_PDL_RESTRICT out_prob = out_prob_;

    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ MtpScrFinalShared f;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float ninf = __int_as_float(0xff800000);

    pdl_wait();

    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += 512) {
        const MtpScrQ81B* blk = x + (i >> 2);
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i & 3);
        const half2 ds_val = blk->ds;
        xe[i] = make_int4(q8[0], q8[1], __float_as_int(__low2float(ds_val)), 0);
    }
    __syncthreads();

    const int nc = (int) (n_tiles * kMtpScrTopPer);
    const int last_rows = n_rows - (int) ((n_tiles - 1) * 32);
    const int valid_total = (int) ((n_tiles - 1) * kMtpScrTopPer) + (last_rows < kMtpScrTopPer ? last_rows : kMtpScrTopPer);

    if (valid_total <= k_cand) {
        for (int i = tid; i < nc; i += 512) {
            const float2 c = mtp_scr_ld_global(&cand[i]);
            if (c.x > ninf) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) {
                    f.list[p] = __float_as_int(c.y);
                    f.approx[p] = c.x;
                }
            }
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            f.want = 0ull;
            f.need = k_cand;
        }
        unsigned long long mask = 0ull;
        for (int shift = 56; shift >= 0; shift -= 8) {
            if (tid < 256) f.hist[tid] = 0;
            __syncthreads();
            const unsigned long long want = f.want;
            for (int i = tid; i < nc; i += 512) {
                const float2 c = mtp_scr_ld_global(&cand[i]);
                if (!(c.x > ninf)) continue;
                const unsigned long long key = mtp_scr_cand_key(c);
                if ((key & mask) == want) atomicAdd(&f.hist[(int) ((key >> shift) & 255u)], 1);
            }
            __syncthreads();
            if (warp == 0) {
                int sum = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) sum += f.hist[255 - 8 * lane - j];
                int incl = sum;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, incl, o);
                    if (lane >= o) incl += v;
                }
                const int need = f.need;
                const int excl = incl - sum;
                if (excl < need && incl >= need) {
                    int a = excl;
                    int j = 0;
                    for (; j < 7; ++j) {
                        const int cj = f.hist[255 - 8 * lane - j];
                        if (a + cj >= need) break;
                        a += cj;
                    }
                    f.want = want | ((unsigned long long) (255 - 8 * lane - j) << shift);
                    f.need = need - a;
                }
            }
            mask |= 255ull << shift;
            __syncthreads();
        }
        const unsigned long long kth = f.want;
        if (tid == 0) f.cnt = 0;
        __syncthreads();
        for (int i = tid; i < nc; i += 512) {
            const float2 c = mtp_scr_ld_global(&cand[i]);
            if (c.x > ninf && mtp_scr_cand_key(c) >= kth) {
                const int p = atomicAdd(&f.cnt, 1);
                if (p < k_cand) {
                    f.list[p] = __float_as_int(c.y);
                    f.approx[p] = c.x;
                }
            }
        }
        __syncthreads();
    }

    const int n = f.cnt < k_cand ? f.cnt : k_cand;
    if (n <= 0) {
        if (tid == 0) {
            out_tok[0] = (map_out && idx_map != nullptr) ? idx_map[0] : 0;
            if (out_prob != nullptr) out_prob[0] = 0.0f;
        }
        return;
    }

    for (int c = warp; c < n; c += 16) {
        const int r = f.list[c];
        const int wr = idx_map != nullptr ? idx_map[r] : r;
        float y = ninf;
        if (wr >= 0 && (int64_t) wr < n_vocab) {
            y = mtp_scr_row_dot<NB, BP_INPLACE>(head_bytes, n_vocab, wr, xe, lane);
        }
        if (lane == 0) f.ex[c] = y;
    }
    __syncthreads();

    // Find exact argmax across the n <= 512 rescored candidates (ties to lower row index).
    if (warp == 0) {
        float bv = ninf;
        int br = 0x7fffffff;
        for (int c = lane; c < n; c += 32) {
            const float v = f.ex[c];
            const int r = f.list[c];
            if (v > bv || (v == bv && r < br)) {
                bv = v;
                br = r;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int orow = __shfl_xor_sync(0xffffffffu, br, o);
            if (ov > bv || (ov == bv && orow < br)) {
                bv = ov;
                br = orow;
            }
        }
        if (lane == 0) {
            if (br == 0x7fffffff) br = f.list[0];
            f.best_v = bv;
            f.best_r = br;
            out_tok[0] = (map_out && idx_map != nullptr) ? idx_map[br] : br;
        }
    }
    if (out_prob == nullptr) return;
    __syncthreads();

    // Exact-rescored + 2-bit-tail softmax probability:
    //   1) Online log-sum-exp over all tile approximate summaries part[0..n_tiles-1] -> (m_all, z_all)
    //   2) Subtract the n rescored candidates' approximate mass and add their exact Q8_0 mass.
    float tm = ninf;
    float tz = 0.0f;
    if (part != nullptr) {
        for (int i = tid; i < (int) n_tiles; i += 512) {
            const float2 pt = part[i];
            if (pt.y > 0.0f) {
                if (tz == 0.0f) {
                    tm = pt.x;
                    tz = pt.y;
                } else if (pt.x > tm) {
                    tz = tz * __expf(tm - pt.x) + pt.y;
                    tm = pt.x;
                } else {
                    tz += pt.y * __expf(pt.x - tm);
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, tm, o);
        const float oz = __shfl_xor_sync(0xffffffffu, tz, o);
        if (oz > 0.0f) {
            if (tz == 0.0f) {
                tm = om;
                tz = oz;
            } else if (om > tm) {
                tz = tz * __expf(tm - om) + oz;
                tm = om;
            } else {
                tz += oz * __expf(om - tm);
            }
        }
    }
    if (lane == 0) {
        f.sm_m[warp] = tm;
        f.sm_z[warp] = tz;
    }
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 16) ? f.sm_m[lane] : ninf;
        float wz = (lane < 16) ? f.sm_z[lane] : 0.0f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, wm, o);
            const float oz = __shfl_xor_sync(0xffffffffu, wz, o);
            if (oz > 0.0f) {
                if (wz == 0.0f) {
                    wm = om;
                    wz = oz;
                } else if (om > wm) {
                    wz = wz * __expf(wm - om) + oz;
                    wm = om;
                } else {
                    wz += oz * __expf(om - wm);
                }
            }
        }
        if (lane == 0) {
            f.sm_m[0] = wm;
            f.sm_z[0] = wz;
        }
    }
    __syncthreads();

    const float best_v = f.best_v;
    const float m_all = f.sm_m[0];
    const float z_all = f.sm_z[0];
    const float ex_term = (tid < n && f.ex[tid] > ninf) ? __expf(f.ex[tid] - best_v) : 0.0f;
    const float ap_term = (tid < n && z_all > 0.0f && f.approx[tid] > ninf) ? __expf(f.approx[tid] - m_all) : 0.0f;
    const float w_ex = mtp_scr_warp_sum(ex_term);
    const float w_ap = mtp_scr_warp_sum(ap_term);
    if (lane == 0) {
        f.sm_ex[warp] = w_ex;
        f.sm_ap[warp] = w_ap;
    }
    __syncthreads();

    if (tid == 0) {
        float z_ex = 0.0f;
        float z_ap = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) {
            z_ex += f.sm_ex[w];
            z_ap += f.sm_ap[w];
        }
        float z_tail = 0.0f;
        const float tail_at_mall = fmaxf(0.0f, z_all - z_ap);
        if (tail_at_mall > 0.0f) {
            const float diff = m_all - best_v;
            if (diff > 80.0f) {
                out_prob[0] = 0.0f;
                return;
            }
            if (diff > -80.0f) z_tail = tail_at_mall * __expf(diff);
        }
        out_prob[0] = 1.0f / fmaxf(1.0f, z_ex + z_tail);
    }
}

}  // namespace

bool mtp_screen_supported(int n_in) noexcept { return n_in == 2048 || n_in == 2560; }

size_t mtp_screen_bytes(int n_in, int64_t n_rows) {
    if (!mtp_screen_supported(n_in) || n_rows <= 0) return 0;
    return mtp_scr_total_bytes(n_rows, n_in);
}

size_t mtp_screen_scratch_bytes(int64_t n_rows) {
    if (n_rows <= 0) return 0;
    const size_t cand_b = mtp_scr_cand_bytes(n_rows);
    const size_t part_b = ((size_t) mtp_scr_tiles(n_rows) * sizeof(float2) + 255u) & ~size_t(255u);
    return cand_b + part_b;
}

void mtp_screen_pack_mapped(const void* head_weights, const int32_t* idx_map, int64_t row0, int64_t n_pack,
                            int64_t n_rows_total, int n_in, int64_t n_vocab, bool bp_inplace, void* screen,
                            void* stream) {
    if (!mtp_screen_supported(n_in) || n_pack <= 0 || n_rows_total <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (row0 == 0 && n_pack == n_rows_total) {
        cudaMemsetAsync(screen, 0, mtp_scr_total_bytes(n_rows_total, n_in), s);
    }
    const int64_t total_blocks = n_pack * (n_in / 32);
    const unsigned grid = (unsigned) ((total_blocks + 3) / 4);
    const uint8_t* hb = static_cast<const uint8_t*>(head_weights);
    uint4* wq = static_cast<uint4*>(screen);
    uint16_t* sc = mtp_scr_scales(screen, n_rows_total, n_in);
    if (n_in == 2048) {
        if (bp_inplace)
            mtp_scr_pack_kernel<2048, true><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
        else
            mtp_scr_pack_kernel<2048, false><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
    } else {
        if (bp_inplace)
            mtp_scr_pack_kernel<2560, true><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
        else
            mtp_scr_pack_kernel<2560, false><<<grid, 128, 0, s>>>(hb, idx_map, row0, n_pack, n_vocab, wq, sc);
    }
    check("mtp_screen_pack_mapped");
}

void mtp_screen_top1_mapped(const void* screen, const void* head_weights, const void* x_q8_1, int n_in,
                            int64_t n_rows, int64_t n_vocab, int k_cand, const int32_t* idx_map,
                            bool bp_inplace, bool map_out, void* scratch, int32_t* out_tok, float* out_prob,
                            void* stream) {
    if (!mtp_screen_supported(n_in) || n_rows <= 0) return;
    const int kc = (std::min)(kMtpScrMaxCand, (std::max)(kMtpScrMinCand, k_cand));
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t tiles = mtp_scr_tiles(n_rows);
    const uint4* wq = static_cast<const uint4*>(screen);
    const uint32_t* sc = mtp_scr_scales_u32(screen, n_rows, n_in);
    const MtpScrQ81B* x = static_cast<const MtpScrQ81B*>(x_q8_1);
    const uint8_t* hb = static_cast<const uint8_t*>(head_weights);
    float2* cand = static_cast<float2*>(scratch);
    float2* part = out_prob != nullptr
                       ? reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + mtp_scr_cand_bytes(n_rows))
                       : nullptr;
    const int mo = map_out ? 1 : 0;

    if (n_in == 2048) {
        launch_pdl(mtp_scr_score_kernel<2048>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, x, (int) n_rows,
                   idx_map, cand, part);
        if (bp_inplace) {
            launch_pdl(mtp_scr_top1_kernel<2048, true>, dim3(1u), dim3(512), 0, s, hb, x, (int) n_rows, tiles,
                       n_vocab, (const float2*) cand, (const float2*) part, kc, idx_map, mo, out_tok, out_prob);
        } else {
            launch_pdl(mtp_scr_top1_kernel<2048, false>, dim3(1u), dim3(512), 0, s, hb, x, (int) n_rows, tiles,
                       n_vocab, (const float2*) cand, (const float2*) part, kc, idx_map, mo, out_tok, out_prob);
        }
    } else {
        launch_pdl(mtp_scr_score_kernel<2560>, dim3((unsigned) tiles), dim3(128), 0, s, wq, sc, x, (int) n_rows,
                   idx_map, cand, part);
        if (bp_inplace) {
            launch_pdl(mtp_scr_top1_kernel<2560, true>, dim3(1u), dim3(512), 0, s, hb, x, (int) n_rows, tiles,
                       n_vocab, (const float2*) cand, (const float2*) part, kc, idx_map, mo, out_tok, out_prob);
        } else {
            launch_pdl(mtp_scr_top1_kernel<2560, false>, dim3(1u), dim3(512), 0, s, hb, x, (int) n_rows, tiles,
                       n_vocab, (const float2*) cand, (const float2*) part, kc, idx_map, mo, out_tok, out_prob);
        }
    }
    check("mtp_screen_top1_mapped");
}

// ============================================================================================================
// Wave-2 Pillar S07: Fused 1-Kernel 256-CTA GDN Core (L2::evict_last) + Fused 1-Kernel 128-CTA Router
// ============================================================================================================
namespace {

#if !defined(__HIPCC__)

__device__ uint32_t g_s07_gdn_head_cnt[64];
__device__ uint32_t g_s07_gdn_qk_cnt[32];
__device__ uint32_t g_s07_router_cnt;

__device__ __forceinline__ float s07_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, 32);
    return v;
}

__device__ __forceinline__ float s07_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, 32));
    return v;
}

__device__ __forceinline__ uint64_t s07_l2_evict_last_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t s07_l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint32_t s07_ld_u32_ef(const uint32_t* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v) : "l"(ptr), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float2 s07_ld_f2_ef(const float2* ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 v;
    asm("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
        : "=f"(v.x), "=f"(v.y) : "l"(ptr), "l"(policy));
    return v;
#else
    (void) policy;
    return __ldg(ptr);
#endif
}

template <typename StateT>
__device__ __forceinline__ float4 s07_gdn_state_load4_el(const StateT* ptr, uint64_t l2_el) {
    if constexpr (sizeof(StateT) == 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float4 v;
        asm("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr), "l"(l2_el));
        return v;
#else
        (void) l2_el;
        return *reinterpret_cast<const float4*>(ptr);
#endif
    } else {
        uint2 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("ld.global.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(l2_el));
#else
        (void) l2_el;
        v = *reinterpret_cast<const uint2*>(ptr);
#endif
        const float2 f0 = gdn_bf162_to_f32x2(v.x);
        const float2 f1 = gdn_bf162_to_f32x2(v.y);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

template <typename StateT>
__device__ __forceinline__ void s07_gdn_state_store4_el(StateT* ptr, float4 v, uint64_t l2_el) {
    if constexpr (sizeof(StateT) == 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(l2_el));
#else
        (void) l2_el;
        *reinterpret_cast<float4*>(ptr) = v;
#endif
    } else {
        const uint32_t p0 = gdn_f32x2_to_bf162(v.x, v.y);
        const uint32_t p1 = gdn_f32x2_to_bf162(v.z, v.w);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
            :: "l"(ptr), "r"(p0), "r"(p1), "l"(l2_el));
#else
        (void) l2_el;
        *reinterpret_cast<uint2*>(ptr) = make_uint2(p0, p1);
#endif
    }
}

template <typename StateT>
__device__ __forceinline__ float s07_gdn_state_load_el(const StateT* ptr, uint64_t l2_el) {
    if constexpr (sizeof(StateT) == 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        float v;
        asm("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(ptr), "l"(l2_el));
        return v;
#else
        (void) l2_el;
        return *ptr;
#endif
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        unsigned short u;
        asm("ld.global.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(u) : "l"(ptr), "l"(l2_el));
        return gdn_bf16_to_f32((uint16_t) u);
#else
        (void) l2_el;
        return gdn_bf16_to_f32(*ptr);
#endif
    }
}

template <typename StateT>
__device__ __forceinline__ void s07_gdn_state_store_el(StateT* ptr, float v, uint64_t l2_el) {
    if constexpr (sizeof(StateT) == 4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("st.global.L2::cache_hint.f32 [%0], %1, %2;" :: "l"(ptr), "f"(v), "l"(l2_el));
#else
        (void) l2_el;
        *ptr = v;
#endif
    } else {
        const unsigned short u = (unsigned short) gdn_f32_to_bf16(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("st.global.L2::cache_hint.u16 [%0], %1, %2;" :: "l"(ptr), "h"(u), "l"(l2_el));
#else
        (void) l2_el;
        *ptr = (uint16_t) u;
#endif
    }
}

// Exact 1-warp BF16 dot matching `gdn_ab_body` 0-ULP bitwise (same lane walk, same FMA order, same XOR reduction).
__device__ __forceinline__ float s07_gdn_ab_1warp_dot(const uint4* __restrict__ w4, const float* SLENDER_PDL_RESTRICT x,
                                                      int n_embd, int lane) {
    float acc = 0.0f;
    if (n_embd == 2048) {
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const int j = lane + 32 * p;
            const uint4 wv = __ldg(w4 + j);
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + j * 8 + 4));
            acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
    } else if (n_embd == 2560) {
#pragma unroll
        for (int p = 0; p < 10; ++p) {
            const int j = lane + 32 * p;
            const uint4 wv = __ldg(w4 + j);
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + j * 8 + 4));
            acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
    } else {
        const int n8 = n_embd >> 3;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(w4 + j);
            const float4 xa = __ldg(reinterpret_cast<const float4*>(x + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(x + j * 8 + 4));
            acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc);
            acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
            acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc);
            acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
            acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc);
            acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
            acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc);
            acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
        }
    }
    return s07_warp_sum(acc);
}

constexpr int kS07GdnQ = 8;
constexpr int kS07GdnQC = S / kS07GdnQ;   // 16
constexpr int kS07GdnThreads = 128;
static_assert(kS07GdnQ * kS07GdnQC == S && kS07GdnQC == 16 && kS07GdnThreads == 128, "S07 GDN geometry");

// S07: Fused 1-kernel 0-ULP bit-exact GDN decode core for T == 1 (`GDN_Q` in {1, 2, 4, 8} -> 32/64/128/256 CTAs).
// - Fuses conv1d + SiLU + L2 norm + exact 1-warp alpha/beta + exact 4-row-group s[32] recurrence (L2::evict_last!)
//   + gated RMS norm + optional Q8_1 quantize in 1 kernel (`STACK:0 LOCAL:0` across sm_80/89/120).
// - 0-ULP bitwise identical to `gdn_conv_ab_multi` + `gdn_step_norm_multi` for BOTH BF16 and FP32 GDN state!
// - Fires `pdl_trigger()` BEFORE writing updated `state` back to L2/DRAM so `out_proj` overlaps state writeback!
template <typename StateT, bool COMMIT, bool Q, int GDN_Q>
__global__ void __launch_bounds__(4 * (S / GDN_Q), GDN_Q == 2 ? 1 : GDN_Q) k_gdn_core_fused_t1(
    StateT* state_, float* conv_hist_, const float* qkv_, const float* __restrict__ conv_w,
    const float* x_, const uint16_t* __restrict__ w_alpha, const uint16_t* __restrict__ w_beta,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* z_, const float* __restrict__ gamma, float eps,
    float* y_, GdnQ81* xq_,
    float* h_out_, float* gate_out_, float* beta_out_,
    int n_embd, int C, int h_k, int h_v) {
    static_assert(GDN_Q == 1 || GDN_Q == 2 || GDN_Q == 4 || GDN_Q == 8, "GDN_Q must be 1, 2, 4, or 8");
    constexpr int QC = S / GDN_Q;          // 128, 64, 32, 16 cols/CTA
    constexpr int THREADS = 4 * QC;        // 512, 256, 128, 64 threads/CTA

    const int head = (int) blockIdx.x / GDN_Q;
    const int qq = (int) blockIdx.x % GDN_Q;
    const int qh = head % h_k;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qk = S * h_k;

    const int rg = tid / QC;               // 0..3 (32 key rows/thread)
    const int lc = tid % QC;               // 0..QC-1 (column within CTA)
    const int col = qq * QC + lc;          // 0..127
    const size_t row_stride = (size_t) h_v * S;

    const uint64_t l2_el = s07_l2_evict_last_policy();
    StateT* st_base_pre = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
    float s[RPG];
    if constexpr (!COMMIT) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = s07_gdn_state_load_el<StateT>(st_base_pre + (size_t) r * row_stride, l2_el);
    } else {
        prefetch_l2_gdn(st_base_pre + (size_t) 0 * row_stride);
        prefetch_l2_gdn(st_base_pre + (size_t) 8 * row_stride);
        prefetch_l2_gdn(st_base_pre + (size_t) 16 * row_stride);
        prefetch_l2_gdn(st_base_pre + (size_t) 24 * row_stride);
    }

    pdl_wait();

    StateT* SLENDER_PDL_RESTRICT state = state_;
    float* SLENDER_PDL_RESTRICT conv_hist = conv_hist_;
    const float* SLENDER_PDL_RESTRICT qkv = qkv_;
    const float* SLENDER_PDL_RESTRICT x = x_;
    const float* SLENDER_PDL_RESTRICT z = z_;
    float* SLENDER_PDL_RESTRICT y = y_;
    GdnQ81* SLENDER_PDL_RESTRICT xq = xq_;
    float* SLENDER_PDL_RESTRICT h_out = h_out_;
    float* SLENDER_PDL_RESTRICT gate_out = gate_out_;
    float* SLENDER_PDL_RESTRICT beta_out = beta_out_;

    __shared__ __align__(16) float qs[S];
    __shared__ __align__(16) float ks[S];
    __shared__ __align__(16) float vs[QC];
    __shared__ __align__(16) float red[4][QC];
    __shared__ float part_q[4];
    __shared__ float part_k[4];
    __shared__ float wsum_s[4];
    __shared__ float gates[2];
    __shared__ bool last_qk;
    __shared__ bool last_head;

    // ---- Stage 1: Parallel 0-ULP conv1d + SiLU + L2 norm + exact 1-warp alpha/beta (matches gdn_conv_ab_kernel bitwise!)
    float qy_a = 0.0f, q1_a = 0.0f, q2_a = 0.0f, xin_qa = 0.0f;
    float ky_a = 0.0f, k1_a = 0.0f, k2_a = 0.0f, xin_ka = 0.0f;
    float qy_b = 0.0f, q1_b = 0.0f, q2_b = 0.0f, xin_qb = 0.0f;
    float ky_b = 0.0f, k1_b = 0.0f, k2_b = 0.0f, xin_kb = 0.0f;

    if constexpr (THREADS == 512) {
        // All 5 pieces (q, k, v, alpha, beta) run 100% simultaneously across 14 warps!
        if (tid < 128) {
            const int c_q = qh * S + tid;
            const float q0 = conv_hist[c_q * 3 + 0];
            q1_a = conv_hist[c_q * 3 + 1];
            q2_a = conv_hist[c_q * 3 + 2];
            xin_qa = qkv[c_q];
            const float sum_q = q0 * conv_w[c_q * 4 + 0] + q1_a * conv_w[c_q * 4 + 1] + q2_a * conv_w[c_q * 4 + 2] + xin_qa * conv_w[c_q * 4 + 3];
            qy_a = sum_q / (1.0f + __expf(-sum_q));
            const float sq = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_q[warp] = sq;
        } else if (tid < 256) {
            const int i = tid - 128;
            const int c_k = qk + qh * S + i;
            const float k0 = conv_hist[c_k * 3 + 0];
            q1_a = conv_hist[c_k * 3 + 1];
            q2_a = conv_hist[c_k * 3 + 2];
            xin_qa = qkv[c_k];
            const float sum_k = k0 * conv_w[c_k * 4 + 0] + q1_a * conv_w[c_k * 4 + 1] + q2_a * conv_w[c_k * 4 + 2] + xin_qa * conv_w[c_k * 4 + 3];
            qy_a = sum_k / (1.0f + __expf(-sum_k));
            const float sq = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_k[warp - 4] = sq;
        } else if (tid < 384) {
            const int i = tid - 256;
            const int c_v = 2 * qk + head * S + i;
            const float v0 = conv_hist[c_v * 3 + 0];
            const float v1 = conv_hist[c_v * 3 + 1];
            const float v2 = conv_hist[c_v * 3 + 2];
            const float xin_v = qkv[c_v];
            if constexpr (COMMIT) {
                conv_hist[c_v * 3 + 0] = v1;
                conv_hist[c_v * 3 + 1] = v2;
                conv_hist[c_v * 3 + 2] = xin_v;
            }
            const float sum_v = v0 * conv_w[c_v * 4 + 0] + v1 * conv_w[c_v * 4 + 1] + v2 * conv_w[c_v * 4 + 2] + xin_v * conv_w[c_v * 4 + 3];
            const float vy = sum_v / (1.0f + __expf(-sum_v));
            vs[i] = vy;
            if constexpr (!COMMIT) {
                if (h_out != nullptr) h_out[c_v] = vy;
            }
        } else if (warp == 12) {
            const float a = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_alpha + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float v = a + dt[head];
                const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
                const float log_g = sp * ssm_a[head];
                gates[0] = __expf(log_g);
                if constexpr (!COMMIT) {
                    if (gate_out != nullptr) gate_out[head] = log_g;
                }
            }
        } else if (warp == 13) {
            const float b = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_beta + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float bv = 1.0f / (1.0f + __expf(-b));
                gates[1] = bv;
                if constexpr (!COMMIT) {
                    if (beta_out != nullptr) beta_out[head] = bv;
                }
            }
        }
    } else if constexpr (THREADS == 256) {
        if (warp == 0) {
            const float a = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_alpha + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float v = a + dt[head];
                const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
                const float log_g = sp * ssm_a[head];
                gates[0] = __expf(log_g);
                if constexpr (!COMMIT) {
                    if (gate_out != nullptr && qq == 0) gate_out[head] = log_g;
                }
            }
        } else if (warp == 1) {
            const float b = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_beta + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float bv = 1.0f / (1.0f + __expf(-b));
                gates[1] = bv;
                if constexpr (!COMMIT) {
                    if (beta_out != nullptr && qq == 0) beta_out[head] = bv;
                }
            }
        } else if (tid >= 64 && tid < 128) {
            const int i = tid - 64;
            const int c_v = 2 * qk + head * S + qq * QC + i;
            const float v0 = conv_hist[c_v * 3 + 0];
            const float v1 = conv_hist[c_v * 3 + 1];
            const float v2 = conv_hist[c_v * 3 + 2];
            const float xin_v = qkv[c_v];
            if constexpr (COMMIT) {
                conv_hist[c_v * 3 + 0] = v1;
                conv_hist[c_v * 3 + 1] = v2;
                conv_hist[c_v * 3 + 2] = xin_v;
            }
            const float sum_v = v0 * conv_w[c_v * 4 + 0] + v1 * conv_w[c_v * 4 + 1] + v2 * conv_w[c_v * 4 + 2] + xin_v * conv_w[c_v * 4 + 3];
            const float vy = sum_v / (1.0f + __expf(-sum_v));
            vs[i] = vy;
            if constexpr (!COMMIT) {
                if (h_out != nullptr) h_out[c_v] = vy;
            }
        }
        if (tid < 128) {
            const int c_q = qh * S + tid;
            const float q0 = conv_hist[c_q * 3 + 0];
            q1_a = conv_hist[c_q * 3 + 1];
            q2_a = conv_hist[c_q * 3 + 2];
            xin_qa = qkv[c_q];
            const float sum_q = q0 * conv_w[c_q * 4 + 0] + q1_a * conv_w[c_q * 4 + 1] + q2_a * conv_w[c_q * 4 + 2] + xin_qa * conv_w[c_q * 4 + 3];
            qy_a = sum_q / (1.0f + __expf(-sum_q));
            const float sq = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_q[warp] = sq;
        } else {
            const int i = tid - 128;
            const int c_k = qk + qh * S + i;
            const float k0 = conv_hist[c_k * 3 + 0];
            q1_a = conv_hist[c_k * 3 + 1];
            q2_a = conv_hist[c_k * 3 + 2];
            xin_qa = qkv[c_k];
            const float sum_k = k0 * conv_w[c_k * 4 + 0] + q1_a * conv_w[c_k * 4 + 1] + q2_a * conv_w[c_k * 4 + 2] + xin_qa * conv_w[c_k * 4 + 3];
            qy_a = sum_k / (1.0f + __expf(-sum_k));
            const float sq = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_k[warp - 4] = sq;
        }
    } else if constexpr (THREADS == 128) {
        {
            const int c_q = qh * S + tid;
            const float q0 = conv_hist[c_q * 3 + 0];
            q1_a = conv_hist[c_q * 3 + 1];
            q2_a = conv_hist[c_q * 3 + 2];
            xin_qa = qkv[c_q];
            const float sum_q = q0 * conv_w[c_q * 4 + 0] + q1_a * conv_w[c_q * 4 + 1] + q2_a * conv_w[c_q * 4 + 2] + xin_qa * conv_w[c_q * 4 + 3];
            qy_a = sum_q / (1.0f + __expf(-sum_q));
            const float sq = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_q[warp] = sq;
        }
        {
            const int c_k = qk + qh * S + tid;
            const float k0 = conv_hist[c_k * 3 + 0];
            k1_a = conv_hist[c_k * 3 + 1];
            k2_a = conv_hist[c_k * 3 + 2];
            xin_ka = qkv[c_k];
            const float sum_k = k0 * conv_w[c_k * 4 + 0] + k1_a * conv_w[c_k * 4 + 1] + k2_a * conv_w[c_k * 4 + 2] + xin_ka * conv_w[c_k * 4 + 3];
            ky_a = sum_k / (1.0f + __expf(-sum_k));
            const float sq = s07_warp_sum(ky_a * ky_a);
            if (lane == 0) part_k[warp] = sq;
        }
        if (warp == 0) {
            const float a = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_alpha + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float v = a + dt[head];
                const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
                const float log_g = sp * ssm_a[head];
                gates[0] = __expf(log_g);
                if constexpr (!COMMIT) {
                    if (gate_out != nullptr && qq == 0) gate_out[head] = log_g;
                }
            }
        } else if (warp == 1) {
            const float b = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_beta + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float bv = 1.0f / (1.0f + __expf(-b));
                gates[1] = bv;
                if constexpr (!COMMIT) {
                    if (beta_out != nullptr && qq == 0) beta_out[head] = bv;
                }
            }
        } else if (warp == 2) {
            const int i = lane;
            const int c_v = 2 * qk + head * S + qq * QC + i;
            const float v0 = conv_hist[c_v * 3 + 0];
            const float v1 = conv_hist[c_v * 3 + 1];
            const float v2 = conv_hist[c_v * 3 + 2];
            const float xin_v = qkv[c_v];
            if constexpr (COMMIT) {
                conv_hist[c_v * 3 + 0] = v1;
                conv_hist[c_v * 3 + 1] = v2;
                conv_hist[c_v * 3 + 2] = xin_v;
            }
            const float sum_v = v0 * conv_w[c_v * 4 + 0] + v1 * conv_w[c_v * 4 + 1] + v2 * conv_w[c_v * 4 + 2] + xin_v * conv_w[c_v * 4 + 3];
            const float vy = sum_v / (1.0f + __expf(-sum_v));
            vs[i] = vy;
            if constexpr (!COMMIT) {
                if (h_out != nullptr) h_out[c_v] = vy;
            }
        }
    } else {
        // THREADS == 64 (GDN_Q == 8, 256 CTAs): 2 exact warp-aligned passes for q & k
        {
            const int c_qa = qh * S + tid;
            const float q0 = conv_hist[c_qa * 3 + 0];
            q1_a = conv_hist[c_qa * 3 + 1]; q2_a = conv_hist[c_qa * 3 + 2]; xin_qa = qkv[c_qa];
            const float sum_qa = q0 * conv_w[c_qa * 4 + 0] + q1_a * conv_w[c_qa * 4 + 1] + q2_a * conv_w[c_qa * 4 + 2] + xin_qa * conv_w[c_qa * 4 + 3];
            qy_a = sum_qa / (1.0f + __expf(-sum_qa));
            const float sqa = s07_warp_sum(qy_a * qy_a);
            if (lane == 0) part_q[warp] = sqa;

            const int c_qb = qh * S + tid + 64;
            const float q0b = conv_hist[c_qb * 3 + 0];
            q1_b = conv_hist[c_qb * 3 + 1]; q2_b = conv_hist[c_qb * 3 + 2]; xin_qb = qkv[c_qb];
            const float sum_qb = q0b * conv_w[c_qb * 4 + 0] + q1_b * conv_w[c_qb * 4 + 1] + q2_b * conv_w[c_qb * 4 + 2] + xin_qb * conv_w[c_qb * 4 + 3];
            qy_b = sum_qb / (1.0f + __expf(-sum_qb));
            const float sqb = s07_warp_sum(qy_b * qy_b);
            if (lane == 0) part_q[warp + 2] = sqb;
        }
        {
            const int c_ka = qk + qh * S + tid;
            const float k0 = conv_hist[c_ka * 3 + 0];
            k1_a = conv_hist[c_ka * 3 + 1]; k2_a = conv_hist[c_ka * 3 + 2]; xin_ka = qkv[c_ka];
            const float sum_ka = k0 * conv_w[c_ka * 4 + 0] + k1_a * conv_w[c_ka * 4 + 1] + k2_a * conv_w[c_ka * 4 + 2] + xin_ka * conv_w[c_ka * 4 + 3];
            ky_a = sum_ka / (1.0f + __expf(-sum_ka));
            const float ska = s07_warp_sum(ky_a * ky_a);
            if (lane == 0) part_k[warp] = ska;

            const int c_kb = qk + qh * S + tid + 64;
            const float k0b = conv_hist[c_kb * 3 + 0];
            k1_b = conv_hist[c_kb * 3 + 1]; k2_b = conv_hist[c_kb * 3 + 2]; xin_kb = qkv[c_kb];
            const float sum_kb = k0b * conv_w[c_kb * 4 + 0] + k1_b * conv_w[c_kb * 4 + 1] + k2_b * conv_w[c_kb * 4 + 2] + xin_kb * conv_w[c_kb * 4 + 3];
            ky_b = sum_kb / (1.0f + __expf(-sum_kb));
            const float skb = s07_warp_sum(ky_b * ky_b);
            if (lane == 0) part_k[warp + 2] = skb;
        }
        if (warp == 0) {
            const float a = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_alpha + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float v = a + dt[head];
                const float sp = (v > 20.0f) ? v : log1pf(__expf(v));
                const float log_g = sp * ssm_a[head];
                gates[0] = __expf(log_g);
                if constexpr (!COMMIT) {
                    if (gate_out != nullptr && qq == 0) gate_out[head] = log_g;
                }
            }
        } else {
            const float b = s07_gdn_ab_1warp_dot(reinterpret_cast<const uint4*>(w_beta + (size_t) head * n_embd), x, n_embd, lane);
            if (lane == 0) {
                const float bv = 1.0f / (1.0f + __expf(-b));
                gates[1] = bv;
                if constexpr (!COMMIT) {
                    if (beta_out != nullptr && qq == 0) beta_out[head] = bv;
                }
            }
        }
        if (tid < QC) {
            const int c_v = 2 * qk + head * S + qq * QC + tid;
            const float v0 = conv_hist[c_v * 3 + 0];
            const float v1 = conv_hist[c_v * 3 + 1];
            const float v2 = conv_hist[c_v * 3 + 2];
            const float xin_v = qkv[c_v];
            if constexpr (COMMIT) {
                conv_hist[c_v * 3 + 0] = v1;
                conv_hist[c_v * 3 + 1] = v2;
                conv_hist[c_v * 3 + 2] = xin_v;
            }
            const float sum_v = v0 * conv_w[c_v * 4 + 0] + v1 * conv_w[c_v * 4 + 1] + v2 * conv_w[c_v * 4 + 2] + xin_v * conv_w[c_v * 4 + 3];
            const float vy = sum_v / (1.0f + __expf(-sum_v));
            vs[tid] = vy;
            if constexpr (!COMMIT) {
                if (h_out != nullptr) h_out[c_v] = vy;
            }
        }
    }
    __syncthreads();

    if constexpr (COMMIT) {
        if (tid == 0) {
            const uint32_t n_share = (uint32_t) ((h_v / h_k) * GDN_Q);
            last_qk = (atomicAdd(&g_s07_gdn_qk_cnt[qh], 1u) == n_share - 1u);
        }
        __syncthreads();
    }

    // ---- Stage 2: Finish L2 norm + race-free q/k hist commit (from registers!) + L2::evict_last state load
    const float rq = rsqrtf((part_q[0] + part_q[1] + part_q[2] + part_q[3]) + eps);
    const float rk = rsqrtf((part_k[0] + part_k[1] + part_k[2] + part_k[3]) + eps);
    if constexpr (THREADS >= 256) {
        if (tid < 128) {
            const float qn = qy_a * rq;
            qs[tid] = qn;
            if constexpr (!COMMIT) {
                if (h_out != nullptr && head < h_k && qq == 0) h_out[qh * S + tid] = qn;
            } else if (last_qk) {
                const int c_q = qh * S + tid;
                conv_hist[c_q * 3 + 0] = q1_a; conv_hist[c_q * 3 + 1] = q2_a; conv_hist[c_q * 3 + 2] = xin_qa;
                if (tid == 0) g_s07_gdn_qk_cnt[qh] = 0u;
            }
        } else if (tid < 256) {
            const int i = tid - 128;
            const float kn = qy_a * rk;
            ks[i] = kn;
            if constexpr (!COMMIT) {
                if (h_out != nullptr && head < h_k && qq == 0) h_out[qk + qh * S + i] = kn;
            } else if (last_qk) {
                const int c_k = qk + qh * S + i;
                conv_hist[c_k * 3 + 0] = q1_a; conv_hist[c_k * 3 + 1] = q2_a; conv_hist[c_k * 3 + 2] = xin_qa;
            }
        }
    } else if constexpr (THREADS == 128) {
        const float qn = qy_a * rq;
        const float kn = ky_a * rk;
        qs[tid] = qn;
        ks[tid] = kn;
        if constexpr (!COMMIT) {
            if (h_out != nullptr && head < h_k && qq == 0) {
                h_out[qh * S + tid] = qn;
                h_out[qk + qh * S + tid] = kn;
            }
        } else if (last_qk) {
            const int c_q = qh * S + tid;
            const int c_k = qk + qh * S + tid;
            conv_hist[c_q * 3 + 0] = q1_a; conv_hist[c_q * 3 + 1] = q2_a; conv_hist[c_q * 3 + 2] = xin_qa;
            conv_hist[c_k * 3 + 0] = k1_a; conv_hist[c_k * 3 + 1] = k2_a; conv_hist[c_k * 3 + 2] = xin_ka;
            if (tid == 0) g_s07_gdn_qk_cnt[qh] = 0u;
        }
    } else {
        const float qna = qy_a * rq, qnb = qy_b * rq;
        const float kna = ky_a * rk, knb = ky_b * rk;
        qs[tid] = qna; qs[tid + 64] = qnb;
        ks[tid] = kna; ks[tid + 64] = knb;
        if constexpr (!COMMIT) {
            if (h_out != nullptr && head < h_k && qq == 0) {
                h_out[qh * S + tid] = qna; h_out[qh * S + tid + 64] = qnb;
                h_out[qk + qh * S + tid] = kna; h_out[qk + qh * S + tid + 64] = knb;
            }
        } else if (last_qk) {
            const int c_qa = qh * S + tid, c_qb = c_qa + 64;
            const int c_ka = qk + qh * S + tid, c_kb = c_ka + 64;
            conv_hist[c_qa * 3 + 0] = q1_a; conv_hist[c_qa * 3 + 1] = q2_a; conv_hist[c_qa * 3 + 2] = xin_qa;
            conv_hist[c_qb * 3 + 0] = q1_b; conv_hist[c_qb * 3 + 1] = q2_b; conv_hist[c_qb * 3 + 2] = xin_qb;
            conv_hist[c_ka * 3 + 0] = k1_a; conv_hist[c_ka * 3 + 1] = k2_a; conv_hist[c_ka * 3 + 2] = xin_ka;
            conv_hist[c_kb * 3 + 0] = k1_b; conv_hist[c_kb * 3 + 1] = k2_b; conv_hist[c_kb * 3 + 2] = xin_kb;
            if (tid == 0) g_s07_gdn_qk_cnt[qh] = 0u;
        }
    }

    StateT* st_base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (COMMIT) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = s07_gdn_state_load_el<StateT>(st_base + (size_t) r * row_stride, l2_el);
    }
    __syncthreads();

    // ---- Stage 3: Exact 0-ULP 4-row-group delta rule (matches gdn_step_norm_multi_kernel & gdn_step_split8_kernel bitwise!)
    const float gv = gates[0];
    const float bv = gates[1];
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], ks[rg * RPG + r], kv);
    red[rg][lc] = kv;
    __syncthreads();
    const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
    const float delta = (vs[lc] - gv * kv_col) * bv;

    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(gv, s[r], ks[rg * RPG + r] * delta);
        o = fmaf(s[r], qs[rg * RPG + r], o);
    }
    __syncthreads();
    red[rg][lc] = o;
    __syncthreads();

    // ---- Stage 4: Exact gated RMSNorm + Q8_1 quantize -> pdl_trigger() -> L2::evict_last state writeback!
    const float inv_sqrt_s = rsqrtf((float) S);
    if constexpr (GDN_Q == 1) {
        float oc = 0.0f;
        if (rg == 0) {
            oc = (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * inv_sqrt_s;
            float sq_part = oc * oc;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, off);
            if ((lc & 31) == 0) wsum_s[lc >> 5] = sq_part;
        }
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum_s[0] + wsum_s[1] + wsum_s[2] + wsum_s[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = z[head * S + lc];
            const float yv = oc * scale * gamma[lc] * (1.0f / (1.0f + __expf(-zz)));
            y[head * S + lc] = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) head * S + lc, yv);
        }
    } else {
        if (rg == 0) {
            const float oc = (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * inv_sqrt_s;
            y[head * S + col] = oc;
            __threadfence();
        }
        __syncthreads();
        if (tid == 0) last_head = (atomicAdd(&g_s07_gdn_head_cnt[head], 1u) == (unsigned) (GDN_Q - 1));
        __syncthreads();
        if (last_head) {
            __threadfence();
            if constexpr (THREADS >= 128) {
                float oc = 0.0f;
                if (tid < 128) {
                    oc = __ldcg(&y[head * S + tid]);
                    const float sq_part = s07_warp_sum(oc * oc);
                    if (lane == 0) wsum_s[warp] = sq_part;
                }
                __syncthreads();
                if (tid < 128) {
                    const float ss = wsum_s[0] + wsum_s[1] + wsum_s[2] + wsum_s[3];
                    const float scale = rsqrtf(ss / (float) S + eps);
                    const float zz = z[head * S + tid];
                    const float yv = oc * scale * gamma[tid] * (1.0f / (1.0f + __expf(-zz)));
                    y[head * S + tid] = yv;
                    if constexpr (Q) gdn_q8_1_store(xq, (size_t) head * S + tid, yv);
                }
            } else {
                const float oca = __ldcg(&y[head * S + tid]);
                const float ocb = __ldcg(&y[head * S + tid + 64]);
                const float sqa = s07_warp_sum(oca * oca);
                const float sqb = s07_warp_sum(ocb * ocb);
                if (lane == 0) { wsum_s[warp] = sqa; wsum_s[warp + 2] = sqb; }
                __syncthreads();
                const float ss = wsum_s[0] + wsum_s[1] + wsum_s[2] + wsum_s[3];
                const float scale = rsqrtf(ss / (float) S + eps);
                const float yva = oca * scale * gamma[tid] * (1.0f / (1.0f + __expf(-z[head * S + tid])));
                const float yvb = ocb * scale * gamma[tid + 64] * (1.0f / (1.0f + __expf(-z[head * S + tid + 64])));
                y[head * S + tid] = yva;
                y[head * S + tid + 64] = yvb;
                if constexpr (Q) {
                    gdn_q8_1_store(xq, (size_t) head * S + tid, yva);
                    gdn_q8_1_store(xq, (size_t) head * S + tid + 64, yvb);
                }
            }
            __syncthreads();
            if (tid == 0) g_s07_gdn_head_cnt[head] = 0u;
            __threadfence();
        }
    }

    pdl_trigger();
    if constexpr (COMMIT) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s07_gdn_state_store_el<StateT>(st_base + (size_t) r * row_stride, s[r], l2_el);
    }
    (void) C;
}

// S07: Multi-token (n_tok = 2..8, speculative verify / read-only state) 256-CTA fused GDN core (STACK:0 LOCAL:0).
template <typename StateT, int MAX_T, bool Q>
__global__ void __launch_bounds__(kS07GdnThreads, 4) k_gdn_core_fused_multi(
    const StateT* state_, const float* conv_hist_, const float* qkv_, const float* __restrict__ conv_w,
    const float* x_, const uint16_t* __restrict__ w_alpha, const uint16_t* __restrict__ w_beta,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    const float* z_, const float* __restrict__ gamma, float eps,
    float* y_, GdnQ81* xq_,
    float* h_out_, float* gate_out_, float* beta_out_,
    int n_embd, int C, int h_k, int h_v, int n_tok) {
    const int head = (int) blockIdx.x / kS07GdnQ;
    const int qq = (int) blockIdx.x % kS07GdnQ;
    const int qh = head % h_k;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int qk = S * h_k;
    const int value_dim = S * h_v;

    const int rg = tid >> 2;
    const int cg = tid & 3;
    const int r_w = lane >> 2;
    const int col0 = qq * kS07GdnQC + cg * 4;
    const size_t row_stride = (size_t) h_v * S;

    const uint64_t l2_el = s07_l2_evict_last_policy();
    const StateT* st_base_pre = state_ + ((size_t) (4 * rg) * h_v + head) * S + col0;
#pragma unroll
    for (int r = 0; r < 4; ++r) prefetch_l2_gdn(st_base_pre + (size_t) r * row_stride);

    pdl_wait();

    const StateT* SLENDER_PDL_RESTRICT state = state_;
    const float* SLENDER_PDL_RESTRICT conv_hist = conv_hist_;
    const float* SLENDER_PDL_RESTRICT qkv = qkv_;
    const float* SLENDER_PDL_RESTRICT x = x_;
    const float* SLENDER_PDL_RESTRICT z = z_;
    float* SLENDER_PDL_RESTRICT y = y_;
    GdnQ81* SLENDER_PDL_RESTRICT xq = xq_;
    float* SLENDER_PDL_RESTRICT h_out = h_out_;
    float* SLENDER_PDL_RESTRICT gate_out = gate_out_;
    float* SLENDER_PDL_RESTRICT beta_out = beta_out_;

    __shared__ __align__(16) float qs[MAX_T][S];
    __shared__ __align__(16) float ks[MAX_T][S];
    __shared__ __align__(16) float vs[MAX_T][kS07GdnQC];
    __shared__ __align__(16) float kvd_w[2][4][kS07GdnQC];
    __shared__ __align__(16) float at_w[4][MAX_T][kS07GdnQC];
    __shared__ float wsum_s[4];
    __shared__ float gates[MAX_T][2];
    __shared__ bool last_head;

    // ---- Exact 1-warp Alpha / Beta for t = 0..n_tok-1 (matches gdn_ab_body bitwise!)
    if (warp < 2) {
        const bool is_beta = (warp == 1);
        const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? w_beta : w_alpha) + (size_t) head * n_embd);
#pragma unroll 1
        for (int t = 0; t < n_tok; ++t) {
            const float dot = s07_gdn_ab_1warp_dot(w4, x + (size_t) t * n_embd, n_embd, lane);
            if (lane == 0) {
                if (!is_beta) {
                    const float xf = dot + dt[head];
                    const float sp = (xf > 20.0f) ? xf : log1pf(__expf(xf));
                    const float log_g = sp * ssm_a[head];
                    gates[t][0] = __expf(log_g);
                    if (gate_out != nullptr && qq == 0) gate_out[(size_t) t * h_v + head] = log_g;
                } else {
                    const float bv = 1.0f / (1.0f + __expf(-dot));
                    gates[t][1] = bv;
                    if (beta_out != nullptr && qq == 0) beta_out[(size_t) t * h_v + head] = bv;
                }
            }
        }
    }
    __syncthreads();

    // ---- 3-tap shift-register conv1d + SiLU (zero win[3+T] stack spill)
    for (int e = tid; e < 2 * S + kS07GdnQC; e += kS07GdnThreads) {
        const int part = e < S ? 0 : (e < 2 * S ? 1 : 2);
        const int i = part == 0 ? e : (part == 1 ? e - S : e - 2 * S);
        const int c = part == 0 ? (qh * S + i) : (part == 1 ? (qk + qh * S + i) : (2 * qk + head * S + qq * kS07GdnQC + i));
        float p0 = conv_hist[c * 3 + 0];
        float p1 = conv_hist[c * 3 + 1];
        float p2 = conv_hist[c * 3 + 2];
        const float4 cw = *reinterpret_cast<const float4*>(conv_w + (size_t) c * 4);
#pragma unroll 1
        for (int t = 0; t < n_tok; ++t) {
            const float xin = qkv[(size_t) t * C + c];
            const float sum = cw.x * p0 + cw.y * p1 + cw.z * p2 + cw.w * xin;
            const float vy = sum / (1.0f + __expf(-sum));
            if (part == 0) qs[t][i] = vy;
            else if (part == 1) ks[t][i] = vy;
            else {
                vs[t][i] = vy;
                if (h_out != nullptr) h_out[(size_t) t * C + c] = vy;
            }
            p0 = p1; p1 = p2; p2 = xin;
        }
    }
    __syncthreads();

    // ---- Warp-float4 L2 norm for q and k + optional h_out write
#pragma unroll 1
    for (int w = warp; w < 2 * n_tok; w += 4) {
        const int is_k = w & 1;
        const int t = w >> 1;
        float* vec = is_k ? ks[t] : qs[t];
        const float4 v = *reinterpret_cast<const float4*>(vec + lane * 4);
        const float sq = s07_warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
        const float rn = rsqrtf(sq + eps);
        const float4 vn = make_float4(v.x * rn, v.y * rn, v.z * rn, v.w * rn);
        *reinterpret_cast<float4*>(vec + lane * 4) = vn;
        if (h_out != nullptr && head < h_k && qq == 0) {
            *reinterpret_cast<float4*>(h_out + (size_t) t * C + (is_k ? qk : 0) + qh * S + lane * 4) = vn;
        }
    }
    __syncthreads();

    // ---- Coalesced L2::evict_last state load + delta rule over t = 0..n_tok-1 (read-only state)
    const StateT* st_base = state + ((size_t) (4 * rg) * h_v + head) * S + col0;
    float s[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float4 v = s07_gdn_state_load4_el<StateT>(st_base + (size_t) r * row_stride, l2_el);
        s[r][0] = v.x; s[r][1] = v.y; s[r][2] = v.z; s[r][3] = v.w;
    }
    const float inv_sqrt_s = rsqrtf((float) S);
#pragma unroll 1
    for (int t = 0; t < n_tok; ++t) {
        const float gv = gates[t][0];
        const float bv = gates[t][1];
        const float4 kv = *reinterpret_cast<const float4*>(&ks[t][4 * rg]);
        float kvd0 = fmaf(s[0][0], kv.x, fmaf(s[1][0], kv.y, fmaf(s[2][0], kv.z, s[3][0] * kv.w)));
        float kvd1 = fmaf(s[0][1], kv.x, fmaf(s[1][1], kv.y, fmaf(s[2][1], kv.z, s[3][1] * kv.w)));
        float kvd2 = fmaf(s[0][2], kv.x, fmaf(s[1][2], kv.y, fmaf(s[2][2], kv.z, s[3][2] * kv.w)));
        float kvd3 = fmaf(s[0][3], kv.x, fmaf(s[1][3], kv.y, fmaf(s[2][3], kv.z, s[3][3] * kv.w)));
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            kvd0 += __shfl_xor_sync(0xffffffffu, kvd0, o);
            kvd1 += __shfl_xor_sync(0xffffffffu, kvd1, o);
            kvd2 += __shfl_xor_sync(0xffffffffu, kvd2, o);
            kvd3 += __shfl_xor_sync(0xffffffffu, kvd3, o);
        }
        const int kb = t & 1;
        if (r_w == 0) *reinterpret_cast<float4*>(&kvd_w[kb][warp][cg * 4]) = make_float4(kvd0, kvd1, kvd2, kvd3);
        __syncthreads();
        const float4 w0 = *reinterpret_cast<const float4*>(&kvd_w[kb][0][cg * 4]);
        const float4 w1 = *reinterpret_cast<const float4*>(&kvd_w[kb][1][cg * 4]);
        const float4 w2 = *reinterpret_cast<const float4*>(&kvd_w[kb][2][cg * 4]);
        const float4 w3 = *reinterpret_cast<const float4*>(&kvd_w[kb][3][cg * 4]);
        const float4 vv = *reinterpret_cast<const float4*>(&vs[t][cg * 4]);
        const float d0 = (vv.x - gv * ((w0.x + w1.x) + (w2.x + w3.x))) * bv;
        const float d1 = (vv.y - gv * ((w0.y + w1.y) + (w2.y + w3.y))) * bv;
        const float d2 = (vv.z - gv * ((w0.z + w1.z) + (w2.z + w3.z))) * bv;
        const float d3 = (vv.w - gv * ((w0.w + w1.w) + (w2.w + w3.w))) * bv;

        const float4 qv = *reinterpret_cast<const float4*>(&qs[t][4 * rg]);
        const float kf[4] = {kv.x, kv.y, kv.z, kv.w};
        const float qf[4] = {qv.x, qv.y, qv.z, qv.w};
        float at0 = 0.0f, at1 = 0.0f, at2 = 0.0f, at3 = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            s[r][0] = fmaf(gv, s[r][0], kf[r] * d0); at0 = fmaf(s[r][0], qf[r], at0);
            s[r][1] = fmaf(gv, s[r][1], kf[r] * d1); at1 = fmaf(s[r][1], qf[r], at1);
            s[r][2] = fmaf(gv, s[r][2], kf[r] * d2); at2 = fmaf(s[r][2], qf[r], at2);
            s[r][3] = fmaf(gv, s[r][3], kf[r] * d3); at3 = fmaf(s[r][3], qf[r], at3);
        }
#pragma unroll
        for (int o = 4; o < 32; o <<= 1) {
            at0 += __shfl_xor_sync(0xffffffffu, at0, o);
            at1 += __shfl_xor_sync(0xffffffffu, at1, o);
            at2 += __shfl_xor_sync(0xffffffffu, at2, o);
            at3 += __shfl_xor_sync(0xffffffffu, at3, o);
        }
        if (r_w == 0) {
            *reinterpret_cast<float4*>(&at_w[warp][t][cg * 4]) =
                make_float4(at0 * inv_sqrt_s, at1 * inv_sqrt_s, at2 * inv_sqrt_s, at3 * inv_sqrt_s);
        }
    }
    __syncthreads();

    if (rg < n_tok) {
        const float4 a0 = *reinterpret_cast<const float4*>(&at_w[0][rg][cg * 4]);
        const float4 a1 = *reinterpret_cast<const float4*>(&at_w[1][rg][cg * 4]);
        const float4 a2 = *reinterpret_cast<const float4*>(&at_w[2][rg][cg * 4]);
        const float4 a3 = *reinterpret_cast<const float4*>(&at_w[3][rg][cg * 4]);
        const float4 ov = make_float4((a0.x + a1.x) + (a2.x + a3.x), (a0.y + a1.y) + (a2.y + a3.y),
                                      (a0.z + a1.z) + (a2.z + a3.z), (a0.w + a1.w) + (a2.w + a3.w));
        *reinterpret_cast<float4*>(y + (size_t) rg * value_dim + head * S + col0) = ov;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) last_head = (atomicAdd(&g_s07_gdn_head_cnt[head], 1u) == (unsigned) (kS07GdnQ - 1));
    __syncthreads();
    if (!last_head) {
        pdl_trigger();
        return;
    }
    __threadfence();

#pragma unroll 1
    for (int t = 0; t < n_tok; ++t) {
        const float oc = __ldcg(&y[(size_t) t * value_dim + head * S + tid]);
        const float sq_part = s07_warp_sum(oc * oc);
        if (lane == 0) wsum_s[warp] = sq_part;
        __syncthreads();
        const float ss = wsum_s[0] + wsum_s[1] + wsum_s[2] + wsum_s[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + tid];
        const float yv = oc * scale * gamma[tid] * (1.0f / (1.0f + __expf(-zz)));
        y[(size_t) t * value_dim + head * S + tid] = yv;
        if constexpr (Q) {
            gdn_q8_1_store(xq, (size_t) t * value_dim + head * S + tid, yv);
        }
        __syncthreads();
    }
    if (tid == 0) g_s07_gdn_head_cnt[head] = 0u;
    __threadfence();
    pdl_trigger();
}

// ---- S07 Part 2: Fused 1-Kernel 128-CTA Cooperative Router (`k_router_route_fused`, STACK:0 LOCAL:0) ----

template <int NE, int K, RouterFusedMode MODE>
__device__ __forceinline__ void s07_router_epilogue(
    const float* SLENDER_PDL_RESTRICT logits, int32_t* SLENDER_PDL_RESTRICT ids, float* SLENDER_PDL_RESTRICT weights,
    int n_tok, const float* SLENDER_PDL_RESTRICT x, int n_x,
    const int32_t* __restrict__ res, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
    int32_t* SLENDER_PDL_RESTRICT pl, long long capx, volatile uint32_t* plan_err,
    float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
    uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl) {
    constexpr int V = NE / 32;
    constexpr int PLAN_MAX = 80;
    constexpr int PLAN_WARPS = 3;
    constexpr int THREADS = 256;

    __shared__ int32_t s_ids[PLAN_MAX];
    __shared__ int32_t s_hit_eid[PLAN_MAX];
    __shared__ int32_t s_excl[PLAN_MAX];
    __shared__ int32_t s_wsum[PLAN_WARPS];
    __shared__ int s_flag;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_flag = 0;

    // Exact 0-ULP softmax-before-top-K + normalized top-K weights (1 warp per token, zero local-array spill!)
    if (warp < n_tok) {
        const float* row_logits = logits + (size_t) warp * NE;
        int32_t* row_ids = ids + (size_t) warp * K;
        float* row_weights = weights + (size_t) warp * K;
        float values[V];
#pragma unroll
        for (int i = 0; i < V; ++i) values[i] = __ldcg(row_logits + lane + i * 32);
        float maximum = -INFINITY;
#pragma unroll
        for (int i = 0; i < V; ++i) maximum = fmaxf(maximum, values[i]);
        maximum = s07_warp_max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] = __expf(values[i] - maximum);
            sum += values[i];
        }
        const float reciprocal = __fdividef(1.0f, s07_warp_sum(sum));
#pragma unroll
        for (int i = 0; i < V; ++i) {
            values[i] *= reciprocal;
            if (__isnanf(values[i])) values[i] = -3.402823466e+38f;
        }
        float selected = 0.0f, selected_sum = 0.0f;
#pragma unroll 1
        for (int rank = 0; rank < K; ++rank) {
            float best = values[0];
            int expert = lane;
#pragma unroll
            for (int i = 1; i < V; ++i) {
                if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
            }
#pragma unroll
            for (int mask = 16; mask; mask >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
                const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            if ((expert & 31) == lane) {
#pragma unroll
                for (int i = 0; i < V; ++i) {
                    if (lane + i * 32 == expert) values[i] = -INFINITY;
                }
                row_ids[rank] = expert;
                if constexpr (MODE != RouterFusedMode::kTopkOnly) s_ids[warp * K + rank] = expert;
                selected_sum += best;
            }
            if (rank == lane) selected = best;
        }
        selected_sum = fmaxf(s07_warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = __fdividef(1.0f, selected_sum);
        if (lane < K) row_weights[lane] = selected * inverse_selected_sum;
    }

    if constexpr (MODE == RouterFusedMode::kTopkOnly) {
        return;
    }
    __syncthreads();

    const int n = n_tok * K;

    if constexpr (MODE == RouterFusedMode::kAllResidentPlan) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        if (n <= 32) {
            if (warp != 0) return;
            const int32_t eid = (lane < n) ? s_ids[lane] : (-2 - lane);
            const int32_t slot = (lane < n && eid >= 0 && eid < NE) ? res[eid] : -1;
            if (__any_sync(0xffffffffu, lane < n && slot < 0)) {
                if (lane == 0) {
                    pl[0] = 0; pl[1] = 0; pl[2] = 0;
                    if (plan_err != nullptr) { *plan_err = 1u; __threadfence_system(); }
                }
                return;
            }
            int32_t* counts = pl;
            int32_t* start = pl + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
            int32_t* start2 = pl + ptr_off + 4 * capx;

            const unsigned active = (n == 32) ? 0xffffffffu : ((1u << n) - 1u);
            const unsigned match = __match_any_sync(0xffffffffu, eid) & active;
            const int first_j = (lane < n) ? (__ffs(match) - 1) : lane;
            const bool is_first = (lane < n) && (first_j == lane);
            const int rank_in_group = (lane < n) ? __popc(match & ((1u << lane) - 1u)) : 0;
            const int my_cnt = is_first ? __popc(match) : 0;
            const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
            int pref = my_pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            const int excl = pref - my_pack;
            const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
            if (is_first) {
                const int grp_idx = excl & 0xffff;
                const int ent_start = excl >> 16;
                ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                start[grp_idx] = ent_start;
            }
            if (lane < n) {
                const int out_idx = (fj_tot >> 16) + rank_in_group;
                dst[out_idx] = lane;
                tok[out_idx] = lane / K;
            }
            if (lane == 31) {
                const int n_grp = pref & 0xffff;
                start[n_grp] = n;
                start2[0] = n;
                counts[0] = n_grp;
                counts[1] = n;
                counts[2] = 0;
            }
            return;
        }
#endif
        int32_t eid = -1;
        int32_t slot = -1;
        if (tid < n) {
            eid = s_ids[tid];
            slot = (eid >= 0 && eid < NE) ? res[eid] : -1;
            if (slot < 0) atomicOr(&s_flag, 1);
        }
        __syncthreads();
        if (s_flag != 0) {
            if (tid == 0) {
                pl[0] = 0; pl[1] = 0; pl[2] = 0;
                if (plan_err != nullptr) { *plan_err = 1u; __threadfence_system(); }
            }
            return;
        }
        int first_j = tid, rank_in_group = 0, count_same = 0;
        if (tid < n) {
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const bool is_first = (tid < n && first_j == tid && slot >= 0);
        if (warp < PLAN_WARPS) {
            const int my_cnt = is_first ? count_same : 0;
            const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
            int pref = my_pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            if (tid < PLAN_MAX) s_excl[tid] = pref - my_pack;
            if (lane == 31) s_wsum[warp] = pref;
        }
        __syncthreads();
        if (warp >= PLAN_WARPS) return;

        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
        int32_t* start2 = pl + ptr_off + 4 * capx;

        if (is_first) {
            int tot = s_excl[tid];
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w)
                if (w < warp) tot += s_wsum[w];
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (tid < n) {
            const int fj_warp = first_j >> 5;
            int fj_tot = s_excl[first_j];
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w)
                if (w < fj_warp) fj_tot += s_wsum[w];
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / K;
        }
        if (tid == 0) {
            int groups = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w) groups += s_wsum[w];
            groups &= 0xffff;
            start[groups] = n;
            start2[0] = n;
            counts[0] = groups;
            counts[1] = n;
            counts[2] = 0;
        }
        return;
    }

    if constexpr (MODE == RouterFusedMode::kDoorbellHitPlan) {
        const bool bypass_on = (skip != nullptr && gpu_handled != nullptr);
        int32_t eid = -2 - tid;
        int32_t slot = -1;
        if (warp < PLAN_WARPS) {
            int is_miss = 0;
            if (tid < n) {
                const int32_t raw_e = s_ids[tid];
                if (!bypass_on) ids_out[tid] = raw_e;
                if (raw_e >= 0 && raw_e < NE) {
                    slot = res[raw_e];
                    if (slot >= 0) eid = raw_e;
                    else is_miss = 1;
                } else {
                    is_miss = 1;
                }
            }
            if (tid < PLAN_MAX) s_hit_eid[tid] = eid;
            const unsigned miss_mask = __ballot_sync(0xffffffffu, is_miss != 0);
            if (lane == 0 && miss_mask != 0u) atomicOr(&s_flag, 1);
        }
        __syncthreads();

        if (s_flag != 0) {
            if ((n_x & 3) == 0 && (((uintptr_t) x | (uintptr_t) x_out) & 15u) == 0) {
                const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
                float4* x_out4 = reinterpret_cast<float4*>(x_out);
                const int n4 = n_x >> 2;
                for (int i = tid; i < n4; i += THREADS) x_out4[i] = x4[i];
            } else {
                for (int i = tid; i < n_x; i += THREADS) x_out[i] = x[i];
            }
            if (bypass_on && tid < n) ids_out[tid] = s_ids[tid];
            if (tid == 0) {
                if (gpu_handled != nullptr) ((volatile uint32_t*) gpu_handled)[ring - 1] = 0u;
                if (skip != nullptr) *skip = 0u;
            }
            __threadfence_system();
        } else if (bypass_on) {
            if (host_pl != nullptr) {
                int32_t* p_dst = host_pl + 4 + (capx + 1);
                if (tid < n) p_dst[tid] = tid;
                if (tid == 0) {
                    host_pl[0] = 0;
                    host_pl[1] = n;
                    host_pl[2] = 0;
                }
            }
            if (tid == 0) {
                *skip = ring;
                ((volatile uint32_t*) gpu_handled)[ring - 1] = 1u;
            }
            __threadfence_system();
        } else if (tid < n) {
            __threadfence_system();
        }
        __syncthreads();

        if (tid == 0) {
            *(volatile uint32_t*) d_seq = ring;
            __threadfence_system();
        }

        int32_t* counts = pl;
        int32_t* start = pl + 4;
        int32_t* dst = start + capx + 1;
        int32_t* tok = dst + capx;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
        if (n <= 32) {
            if (warp != 0) return;
            const bool is_hit = (lane < n && slot >= 0);
            const unsigned hit_mask = __ballot_sync(0xffffffffu, is_hit);
            const unsigned match = __match_any_sync(0xffffffffu, eid) & hit_mask;
            const int first_j = is_hit ? (__ffs(match) - 1) : lane;
            const bool is_first = is_hit && (first_j == lane);
            const int rank_in_group = is_hit ? __popc(match & ((1u << lane) - 1u)) : 0;
            const int my_cnt = is_first ? __popc(match) : 0;
            const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
            int pref = my_pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            const int excl = pref - my_pack;
            const int fj_tot = __shfl_sync(0xffffffffu, excl, first_j);
            if (is_first) {
                const int grp_idx = excl & 0xffff;
                const int ent_start = excl >> 16;
                ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
                start[grp_idx] = ent_start;
            }
            if (is_hit) {
                const int out_idx = (fj_tot >> 16) + rank_in_group;
                dst[out_idx] = lane;
                tok[out_idx] = lane / K;
            }
            const int total_pack = __shfl_sync(0xffffffffu, pref, 31);
            if (lane == 0) {
                const int groups = total_pack & 0xffff;
                const int entries = total_pack >> 16;
                start[groups] = entries;
                counts[0] = groups;
                counts[1] = entries;
                counts[2] = 0;
            }
            return;
        }
#endif
        const bool is_hit = (tid < n && slot >= 0);
        int first_j = tid, rank_in_group = 0, count_same = 0;
        if (is_hit) {
            for (int j = 0; j < n; ++j) {
                if (s_hit_eid[j] == eid) {
                    if (j < first_j) first_j = j;
                    if (j < tid) ++rank_in_group;
                    ++count_same;
                }
            }
        }
        const bool is_first = is_hit && (first_j == tid);
        if (warp < PLAN_WARPS) {
            const int my_cnt = is_first ? count_same : 0;
            const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
            int pref = my_pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            if (tid < PLAN_MAX) s_excl[tid] = pref - my_pack;
            if (lane == 31) s_wsum[warp] = pref;
        }
        __syncthreads();
        if (warp >= PLAN_WARPS) return;

        if (is_first) {
            int w_off = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w)
                if (w < warp) w_off += s_wsum[w];
            const int tot = s_excl[tid] + w_off;
            const int grp_idx = tot & 0xffff;
            const int ent_start = tot >> 16;
            ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
            start[grp_idx] = ent_start;
        }
        if (is_hit) {
            const int fj_warp = first_j >> 5;
            int fj_off = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w)
                if (w < fj_warp) fj_off += s_wsum[w];
            const int fj_tot = s_excl[first_j] + fj_off;
            const int out_idx = (fj_tot >> 16) + rank_in_group;
            dst[out_idx] = tid;
            tok[out_idx] = tid / K;
        }
        if (tid == 0) {
            int total_pack = 0;
#pragma unroll
            for (int w = 0; w < PLAN_WARPS; ++w) total_pack += s_wsum[w];
            const int groups = total_pack & 0xffff;
            const int entries = total_pack >> 16;
            start[groups] = entries;
            counts[0] = groups;
            counts[1] = entries;
            counts[2] = 0;
        }
    }
}

// T == 1 specialized 64-CTA (NE / 4, RPB=4) cooperative router:
// 4 rows/CTA (+ shared-expert gate row in CTA 0), cuts L2 activation reads & atomic contention 2x vs 128-CTA,
// prefetches weights BEFORE pdl_wait() with L2::evict_first, warp-0 4-row reduction + single float4 logits store,
// 0-ULP bit-exact GEMV + Top-K + resident plan / conditional doorbell hit-plan!
template <int NE, int K, RouterFusedMode MODE, bool BF16W>
__global__ void __launch_bounds__(256, 2) k_router_route_fused_t1(
    const float* x_, const void* __restrict__ w_router,
    const uint16_t* __restrict__ w_sgi, float* sh_g_out_,
    float* logits_, int32_t* ids_, float* weights_,
    int n_in,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err,
    float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
    uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl) {
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row0 = (int) blockIdx.x * 4;
    const uint64_t l2_ef = s07_l2_evict_first_policy();
    const bool do_sgi = (blockIdx.x == 0 && w_sgi != nullptr && sh_g_out_ != nullptr);

    __shared__ float partials[5][8];
    __shared__ bool is_last;

    if constexpr (BF16W) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_router) + (size_t) row0 * n_in;
        if (n_in == 2048) {
            const uint32_t* w0_2 = reinterpret_cast<const uint32_t*>(wb);
            const uint32_t* w1_2 = reinterpret_cast<const uint32_t*>(wb + 2048);
            const uint32_t* w2_2 = reinterpret_cast<const uint32_t*>(wb + 4096);
            const uint32_t* w3_2 = reinterpret_cast<const uint32_t*>(wb + 6144);
            uint32_t wv0[4], wv1[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                wv0[qq] = s07_ld_u32_ef(w0_2 + t + qq * 256, l2_ef);
                wv1[qq] = s07_ld_u32_ef(w1_2 + t + qq * 256, l2_ef);
            }
            pdl_wait();
            const float2* inputs2 = reinterpret_cast<const float2*>(x_);
            float2 xv[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) xv[qq] = __ldg(inputs2 + t + qq * 256);
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                acc0 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv0[qq]), xv[qq].x, acc0);
                acc0 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv0[qq] >> 16)), xv[qq].y, acc0);
                acc1 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv1[qq]), xv[qq].x, acc1);
                acc1 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv1[qq] >> 16)), xv[qq].y, acc1);
            }
            uint32_t wv2[4], wv3[4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                wv2[qq] = s07_ld_u32_ef(w2_2 + t + qq * 256, l2_ef);
                wv3[qq] = s07_ld_u32_ef(w3_2 + t + qq * 256, l2_ef);
            }
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                acc2 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv2[qq]), xv[qq].x, acc2);
                acc2 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv2[qq] >> 16)), xv[qq].y, acc2);
                acc3 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv3[qq]), xv[qq].x, acc3);
                acc3 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv3[qq] >> 16)), xv[qq].y, acc3);
            }
            acc0 = s07_warp_sum(acc0);
            acc1 = s07_warp_sum(acc1);
            acc2 = s07_warp_sum(acc2);
            acc3 = s07_warp_sum(acc3);
            if (lane == 0) {
                partials[0][warp] = acc0;
                partials[1][warp] = acc1;
                partials[2][warp] = acc2;
                partials[3][warp] = acc3;
            }
            if (do_sgi) {
                const uint32_t* ws_2 = reinterpret_cast<const uint32_t*>(w_sgi);
                float accs = 0.0f;
#pragma unroll
                for (int qq = 0; qq < 4; ++qq) {
                    const uint32_t ws = s07_ld_u32_ef(ws_2 + t + qq * 256, l2_ef);
                    accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) ws), xv[qq].x, accs);
                    accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (ws >> 16)), xv[qq].y, accs);
                }
                accs = s07_warp_sum(accs);
                if (lane == 0) partials[4][warp] = accs;
            }
        } else {
            pdl_wait();
            const uint32_t* w0_2 = reinterpret_cast<const uint32_t*>(wb);
            const uint32_t* w1_2 = reinterpret_cast<const uint32_t*>(wb + n_in);
            const uint32_t* w2_2 = reinterpret_cast<const uint32_t*>(wb + 2 * n_in);
            const uint32_t* w3_2 = reinterpret_cast<const uint32_t*>(wb + 3 * n_in);
            const float2* inputs2 = reinterpret_cast<const float2*>(x_);
            const uint32_t* ws_2 = do_sgi ? reinterpret_cast<const uint32_t*>(w_sgi) : nullptr;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, accs = 0.0f;
            const int n_pairs = n_in >> 1;
            for (int pair = t; pair < n_pairs; pair += 256) {
                const uint32_t wv0 = s07_ld_u32_ef(w0_2 + pair, l2_ef);
                const uint32_t wv1 = s07_ld_u32_ef(w1_2 + pair, l2_ef);
                const uint32_t wv2 = s07_ld_u32_ef(w2_2 + pair, l2_ef);
                const uint32_t wv3 = s07_ld_u32_ef(w3_2 + pair, l2_ef);
                const float2 xv = __ldg(inputs2 + pair);
                acc0 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv0), xv.x, acc0);
                acc0 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv0 >> 16)), xv.y, acc0);
                acc1 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv1), xv.x, acc1);
                acc1 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv1 >> 16)), xv.y, acc1);
                acc2 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv2), xv.x, acc2);
                acc2 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv2 >> 16)), xv.y, acc2);
                acc3 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) wv3), xv.x, acc3);
                acc3 = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (wv3 >> 16)), xv.y, acc3);
                if (do_sgi) {
                    const uint32_t ws = s07_ld_u32_ef(ws_2 + pair, l2_ef);
                    accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) ws), xv.x, accs);
                    accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (ws >> 16)), xv.y, accs);
                }
            }
            acc0 = s07_warp_sum(acc0);
            acc1 = s07_warp_sum(acc1);
            acc2 = s07_warp_sum(acc2);
            acc3 = s07_warp_sum(acc3);
            if (lane == 0) {
                partials[0][warp] = acc0;
                partials[1][warp] = acc1;
                partials[2][warp] = acc2;
                partials[3][warp] = acc3;
            }
            if (do_sgi) {
                accs = s07_warp_sum(accs);
                if (lane == 0) partials[4][warp] = accs;
            }
        }
    } else {
        pdl_wait();
        const float* wb = reinterpret_cast<const float*>(w_router) + (size_t) row0 * n_in;
        const float2* w0_2 = reinterpret_cast<const float2*>(wb);
        const float2* w1_2 = reinterpret_cast<const float2*>(wb + n_in);
        const float2* w2_2 = reinterpret_cast<const float2*>(wb + 2 * n_in);
        const float2* w3_2 = reinterpret_cast<const float2*>(wb + 3 * n_in);
        const float2* inputs2 = reinterpret_cast<const float2*>(x_);
        const uint32_t* ws_2 = do_sgi ? reinterpret_cast<const uint32_t*>(w_sgi) : nullptr;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, accs = 0.0f;
        const int n_pairs = n_in >> 1;
        for (int pair = t; pair < n_pairs; pair += 256) {
            const float2 wv0 = s07_ld_f2_ef(w0_2 + pair, l2_ef);
            const float2 wv1 = s07_ld_f2_ef(w1_2 + pair, l2_ef);
            const float2 wv2 = s07_ld_f2_ef(w2_2 + pair, l2_ef);
            const float2 wv3 = s07_ld_f2_ef(w3_2 + pair, l2_ef);
            const float2 xv = __ldg(inputs2 + pair);
            acc0 = __fmaf_rn(wv0.x, xv.x, acc0); acc0 = __fmaf_rn(wv0.y, xv.y, acc0);
            acc1 = __fmaf_rn(wv1.x, xv.x, acc1); acc1 = __fmaf_rn(wv1.y, xv.y, acc1);
            acc2 = __fmaf_rn(wv2.x, xv.x, acc2); acc2 = __fmaf_rn(wv2.y, xv.y, acc2);
            acc3 = __fmaf_rn(wv3.x, xv.x, acc3); acc3 = __fmaf_rn(wv3.y, xv.y, acc3);
            if (do_sgi) {
                const uint32_t ws = s07_ld_u32_ef(ws_2 + pair, l2_ef);
                accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) ws), xv.x, accs);
                accs = __fmaf_rn(gdn_bf16_to_f32((uint16_t) (ws >> 16)), xv.y, accs);
            }
        }
        acc0 = s07_warp_sum(acc0);
        acc1 = s07_warp_sum(acc1);
        acc2 = s07_warp_sum(acc2);
        acc3 = s07_warp_sum(acc3);
        if (lane == 0) {
            partials[0][warp] = acc0;
            partials[1][warp] = acc1;
            partials[2][warp] = acc2;
            partials[3][warp] = acc3;
        }
        if (do_sgi) {
            accs = s07_warp_sum(accs);
            if (lane == 0) partials[4][warp] = accs;
        }
    }

    __syncthreads();
    float* SLENDER_PDL_RESTRICT logits = logits_;
    // Warp 0 reduces all 4 rows simultaneously (8 lanes/row, 0-ULP identical to s07_warp_sum) + 1 float4 store!
    if (warp == 0) {
        float v = partials[lane >> 3][lane & 7];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        const float v0 = __shfl_sync(0xffffffffu, v, 0);
        const float v1 = __shfl_sync(0xffffffffu, v, 8);
        const float v2 = __shfl_sync(0xffffffffu, v, 16);
        const float v3 = __shfl_sync(0xffffffffu, v, 24);
        if (lane == 0) {
            *reinterpret_cast<float4*>(logits + row0) = make_float4(v0, v1, v2, v3);
            __threadfence();
            is_last = (atomicAdd(&g_s07_router_cnt, 1u) == (unsigned) (gridDim.x - 1u));
        }
    } else if (warp == 1 && do_sgi) {
        const float ss = s07_warp_sum(lane < 8 ? partials[4][lane] : 0.0f);
        if (lane == 0) sh_g_out_[0] = ss;
    }
    __syncthreads();
    if (!is_last) {
        pdl_trigger();
        return;
    }
    __threadfence();

    s07_router_epilogue<NE, K, MODE>(logits, ids_, weights_, 1, x_, n_in,
                                     res, cache_base, slot_off, blob,
                                     pl_, capx, plan_err,
                                     x_out, ids_out, d_seq, ring,
                                     skip, gpu_handled, host_pl);
    __syncthreads();
    if (t == 0) g_s07_router_cnt = 0u;
    __threadfence();
    pdl_trigger();
}

// Multi-token (n_tok = 2..8) 128-CTA cooperative router (reads weights once across all tokens, STACK:0 LOCAL:0).
template <int NE, int K, RouterFusedMode MODE, bool BF16W, int MAX_T>
__global__ void __launch_bounds__(256, 2) k_router_route_fused_multi(
    const float* x_, const void* __restrict__ w_router,
    const uint16_t* __restrict__ w_sgi, float* sh_g_out_,
    float* logits_, int32_t* ids_, float* weights_,
    int n_in, int n_tok,
    const int32_t* __restrict__ res, const uint8_t* cache_base,
    const unsigned long long* slot_off, long long blob,
    int32_t* pl_, long long capx, volatile uint32_t* plan_err,
    float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
    uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl) {
    const int t = (int) threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int row0 = (int) blockIdx.x * 2;
    const int row1 = row0 + 1;
    const uint64_t l2_ef = s07_l2_evict_first_policy();
    const bool do_sgi = (blockIdx.x == 0 && w_sgi != nullptr && sh_g_out_ != nullptr);

    __shared__ float partials[2][MAX_T][8];
    __shared__ bool is_last;

    pdl_wait();
    const float* SLENDER_PDL_RESTRICT x = x_;
    float* SLENDER_PDL_RESTRICT logits = logits_;

    float acc0[MAX_T], acc1[MAX_T];
#pragma unroll
    for (int tk = 0; tk < MAX_T; ++tk) { acc0[tk] = 0.0f; acc1[tk] = 0.0f; }

    const int n_pairs = n_in >> 1;
    if constexpr (BF16W) {
        const uint32_t* w0_2 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(w_router) + (size_t) row0 * n_in);
        const uint32_t* w1_2 = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(w_router) + (size_t) row1 * n_in);
        for (int pair = t; pair < n_pairs; pair += 256) {
            const uint32_t wv0 = s07_ld_u32_ef(w0_2 + pair, l2_ef);
            const uint32_t wv1 = s07_ld_u32_ef(w1_2 + pair, l2_ef);
            const float a0 = gdn_bf16_to_f32((uint16_t) wv0), b0 = gdn_bf16_to_f32((uint16_t) (wv0 >> 16));
            const float a1 = gdn_bf16_to_f32((uint16_t) wv1), b1 = gdn_bf16_to_f32((uint16_t) (wv1 >> 16));
#pragma unroll
            for (int tk = 0; tk < MAX_T; ++tk) {
                if (tk < n_tok) {
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(x + (size_t) tk * n_in) + pair);
                    acc0[tk] = __fmaf_rn(a0, xv.x, acc0[tk]);
                    acc0[tk] = __fmaf_rn(b0, xv.y, acc0[tk]);
                    acc1[tk] = __fmaf_rn(a1, xv.x, acc1[tk]);
                    acc1[tk] = __fmaf_rn(b1, xv.y, acc1[tk]);
                }
            }
        }
    } else {
        const float2* w0_2 = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(w_router) + (size_t) row0 * n_in);
        const float2* w1_2 = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(w_router) + (size_t) row1 * n_in);
        for (int pair = t; pair < n_pairs; pair += 256) {
            const float2 wv0 = s07_ld_f2_ef(w0_2 + pair, l2_ef);
            const float2 wv1 = s07_ld_f2_ef(w1_2 + pair, l2_ef);
#pragma unroll
            for (int tk = 0; tk < MAX_T; ++tk) {
                if (tk < n_tok) {
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(x + (size_t) tk * n_in) + pair);
                    acc0[tk] = __fmaf_rn(wv0.x, xv.x, acc0[tk]);
                    acc0[tk] = __fmaf_rn(wv0.y, xv.y, acc0[tk]);
                    acc1[tk] = __fmaf_rn(wv1.x, xv.x, acc1[tk]);
                    acc1[tk] = __fmaf_rn(wv1.y, xv.y, acc1[tk]);
                }
            }
        }
    }

#pragma unroll
    for (int tk = 0; tk < MAX_T; ++tk) {
        if (tk < n_tok) {
            const float s0 = s07_warp_sum(acc0[tk]);
            const float s1 = s07_warp_sum(acc1[tk]);
            if (lane == 0) { partials[0][tk][warp] = s0; partials[1][tk][warp] = s1; }
        }
    }
    __syncthreads();
    if (warp < n_tok) {
        const float s0 = s07_warp_sum(lane < 8 ? partials[0][warp][lane] : 0.0f);
        const float s1 = s07_warp_sum(lane < 8 ? partials[1][warp][lane] : 0.0f);
        if (lane == 0) {
            logits[(size_t) warp * NE + row0] = s0;
            logits[(size_t) warp * NE + row1] = s1;
        }
    }

    if (do_sgi) {
        __syncthreads();
        const uint32_t* ws_2 = reinterpret_cast<const uint32_t*>(w_sgi);
        float accs[MAX_T];
#pragma unroll
        for (int tk = 0; tk < MAX_T; ++tk) accs[tk] = 0.0f;
        for (int pair = t; pair < n_pairs; pair += 256) {
            const uint32_t ws = s07_ld_u32_ef(ws_2 + pair, l2_ef);
            const float sa = gdn_bf16_to_f32((uint16_t) ws), sb = gdn_bf16_to_f32((uint16_t) (ws >> 16));
#pragma unroll
            for (int tk = 0; tk < MAX_T; ++tk) {
                if (tk < n_tok) {
                    const float2 xv = __ldg(reinterpret_cast<const float2*>(x + (size_t) tk * n_in) + pair);
                    accs[tk] = __fmaf_rn(sa, xv.x, accs[tk]);
                    accs[tk] = __fmaf_rn(sb, xv.y, accs[tk]);
                }
            }
        }
#pragma unroll
        for (int tk = 0; tk < MAX_T; ++tk) {
            if (tk < n_tok) {
                const float ss = s07_warp_sum(accs[tk]);
                if (lane == 0) partials[0][tk][warp] = ss;
            }
        }
        __syncthreads();
        if (warp < n_tok) {
            const float ss = s07_warp_sum(lane < 8 ? partials[0][warp][lane] : 0.0f);
            if (lane == 0) sh_g_out_[warp] = ss;
        }
    }

    __threadfence();
    __syncthreads();
    if (t == 0) is_last = (atomicAdd(&g_s07_router_cnt, 1u) == (unsigned) (gridDim.x - 1u));
    __syncthreads();
    if (!is_last) {
        pdl_trigger();
        return;
    }
    __threadfence();

    s07_router_epilogue<NE, K, MODE>(logits, ids_, weights_, n_tok, x, n_tok * n_in,
                                     res, cache_base, slot_off, blob,
                                     pl_, capx, plan_err,
                                     x_out, ids_out, d_seq, ring,
                                     skip, gpu_handled, host_pl);
    __syncthreads();
    if (t == 0) g_s07_router_cnt = 0u;
    __threadfence();
    pdl_trigger();
}

static bool s07_sm80_ready() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> cache[64]{};
    int v = cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int maj = 0;
        cudaFuncAttributes fa{};
        const bool ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            slender::cc_major_of(maj) >= 8 &&
            cudaFuncGetAttributes(&fa, k_gdn_core_fused_t1<uint16_t, true, true, 1>) == cudaSuccess &&
            fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        cache[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}

static int s07_gdn_core_q_select() {
    const char* v = std::getenv("SLENDER_GDN_CORE_Q");
    if (v != nullptr && v[0] != '\0') {
        const int q = std::atoi(v);
        if (q == 1 || q == 2 || q == 4 || q == 8) return q;
    }
    // 32-CTA (GDN_Q=1) on <48 SMs (e.g. 36-SM RTX 5060 Ti: zero cross-CTA atomics, zero redundancy, 1 launch!);
    // 64-CTA (GDN_Q=2) on >=48 SMs (e.g. 60-SM RTX 4070 Ti: 100% SM fill, 128B full-line coalescing!).
    return gdn_dev_sms() >= 48 ? 2 : 1;
}

template <int NE, int K, RouterFusedMode MODE, bool BF16W>
void s07_launch_router(const float* x, const void* w_router, const uint16_t* w_sgi, float* sh_g_out,
                       float* logits, int32_t* ids, float* weights,
                       int n_in, int n_tok,
                       const int32_t* res_layer, const uint8_t* cache_base,
                       const unsigned long long* slot_off, long long blob,
                       int32_t* pl, long long capx, volatile uint32_t* plan_err,
                       float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
                       uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl,
                       cudaStream_t cs) {
    const dim3 block(256u);
    if (n_tok == 1) {
        const dim3 grid1((unsigned) (NE / 4));
        launch_pdl(k_router_route_fused_t1<NE, K, MODE, BF16W>, grid1, block, 0, cs,
                   x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in,
                   res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
                   x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl);
    } else if (n_tok <= 4) {
        const dim3 gridm((unsigned) (NE / 2));
        launch_pdl(k_router_route_fused_multi<NE, K, MODE, BF16W, 4>, gridm, block, 0, cs,
                   x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in, n_tok,
                   res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
                   x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl);
    } else {
        const dim3 gridm((unsigned) (NE / 2));
        launch_pdl(k_router_route_fused_multi<NE, K, MODE, BF16W, 8>, gridm, block, 0, cs,
                   x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in, n_tok,
                   res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
                   x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl);
    }
}

template <int NE, int K, bool BF16W>
void s07_launch_router_mode(RouterFusedMode mode,
                            const float* x, const void* w_router, const uint16_t* w_sgi, float* sh_g_out,
                            float* logits, int32_t* ids, float* weights,
                            int n_in, int n_tok,
                            const int32_t* res_layer, const uint8_t* cache_base,
                            const unsigned long long* slot_off, long long blob,
                            int32_t* pl, long long capx, volatile uint32_t* plan_err,
                            float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
                            uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl,
                            cudaStream_t cs) {
    if (mode == RouterFusedMode::kAllResidentPlan) {
        s07_launch_router<NE, K, RouterFusedMode::kAllResidentPlan, BF16W>(
            x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in, n_tok,
            res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
            x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl, cs);
    } else if (mode == RouterFusedMode::kDoorbellHitPlan) {
        s07_launch_router<NE, K, RouterFusedMode::kDoorbellHitPlan, BF16W>(
            x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in, n_tok,
            res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
            x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl, cs);
    } else {
        s07_launch_router<NE, K, RouterFusedMode::kTopkOnly, BF16W>(
            x, w_router, w_sgi, sh_g_out, logits, ids, weights, n_in, n_tok,
            res_layer, cache_base, slot_off, blob, pl, capx, plan_err,
            x_out, ids_out, d_seq, ring, skip, gpu_handled, host_pl, cs);
    }
}

#endif  // !__HIPCC__

}  // namespace

bool gdn_core_fused_supported(int h_k, int h_v, int n_embd, int n_tok) {
#if defined(__HIPCC__)
    (void) h_k; (void) h_v; (void) n_embd; (void) n_tok;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_GDN_CORE_FUSED");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (h_k <= 0 || h_k > 32 || h_v <= 0 || h_v > 64 || (h_v % h_k) != 0) return false;
    if (n_embd <= 0 || (n_embd & 7) != 0) return false;
    if (n_tok < 1 || n_tok > 8) return false;
    return s07_sm80_ready();
#endif
}

void gdn_core_fused(void* state, float* conv_hist, const float* qkv, const float* conv_w,
                    const float* x, const uint16_t* w_alpha, const uint16_t* w_beta,
                    const float* dt, const float* ssm_a, const float* z, const float* gamma,
                    float eps, float* y, void* xq_out,
                    float* h_out, float* gate_out, float* beta_out,
                    int n_embd, int conv_channels, int h_k, int h_v, int n_tok,
                    bool commit, bool state_bf16, void* stream) {
#if defined(__HIPCC__)
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) x; (void) w_alpha; (void) w_beta;
    (void) dt; (void) ssm_a; (void) z; (void) gamma; (void) eps; (void) y; (void) xq_out;
    (void) h_out; (void) gate_out; (void) beta_out; (void) n_embd; (void) conv_channels;
    (void) h_k; (void) h_v; (void) n_tok; (void) commit; (void) state_bf16; (void) stream;
    std::fprintf(stderr, "gdn_core_fused: unsupported on HIP\n");
    std::exit(1);
#else
    if (!state || !conv_hist || !qkv || !conv_w || !x || !w_alpha || !w_beta || !dt || !ssm_a ||
        !z || !gamma || !y || h_k <= 0 || h_k > 32 || h_v <= 0 || h_v > 64 || (h_v % h_k) != 0 ||
        n_embd <= 0 || (n_embd & 7) != 0 || n_tok < 1 || n_tok > 8 || (commit && n_tok != 1)) {
        std::fprintf(stderr, "gdn_core_fused: invalid arguments (h_k=%d h_v=%d n_embd=%d n_tok=%d commit=%d)\n",
                     h_k, h_v, n_embd, n_tok, (int) commit);
        std::exit(1);
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);
    auto dispatch_typed = [&](auto state_tag) {
        using ST = typename decltype(state_tag)::type;
        ST* const stp = reinterpret_cast<ST*>(state);
        if (n_tok == 1) {
            const int gdn_q = s07_gdn_core_q_select();
            auto launch_q = [&](auto q_tag) {
                constexpr int Q_VAL = decltype(q_tag)::value;
                const dim3 grid1((unsigned) (h_v * Q_VAL));
                const dim3 block1((unsigned) (4 * (S / Q_VAL)));
                if (commit) {
                    if (xq != nullptr) {
                        launch_pdl(k_gdn_core_fused_t1<ST, true, true, Q_VAL>, grid1, block1, 0, cs,
                                   stp, conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a, z, gamma,
                                   eps, y, xq, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v);
                    } else {
                        launch_pdl(k_gdn_core_fused_t1<ST, true, false, Q_VAL>, grid1, block1, 0, cs,
                                   stp, conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a, z, gamma,
                                   eps, y, (GdnQ81*) nullptr, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v);
                    }
                } else {
                    if (xq != nullptr) {
                        launch_pdl(k_gdn_core_fused_t1<ST, false, true, Q_VAL>, grid1, block1, 0, cs,
                                   stp, conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a, z, gamma,
                                   eps, y, xq, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v);
                    } else {
                        launch_pdl(k_gdn_core_fused_t1<ST, false, false, Q_VAL>, grid1, block1, 0, cs,
                                   stp, conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a, z, gamma,
                                   eps, y, (GdnQ81*) nullptr, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v);
                    }
                }
            };
            if (gdn_q == 1) launch_q(std::integral_constant<int, 1>{});
            else if (gdn_q == 2) launch_q(std::integral_constant<int, 2>{});
            else if (gdn_q == 4) launch_q(std::integral_constant<int, 4>{});
            else launch_q(std::integral_constant<int, 8>{});
        } else if (n_tok <= 4) {
            const dim3 gridm((unsigned) (h_v * kS07GdnQ));
            const dim3 blockm((unsigned) kS07GdnThreads);
            if (xq != nullptr) {
                launch_pdl(k_gdn_core_fused_multi<ST, 4, true>, gridm, blockm, 0, cs,
                           (const ST*) stp, (const float*) conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a,
                           z, gamma, eps, y, xq, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v, n_tok);
            } else {
                launch_pdl(k_gdn_core_fused_multi<ST, 4, false>, gridm, blockm, 0, cs,
                           (const ST*) stp, (const float*) conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a,
                           z, gamma, eps, y, (GdnQ81*) nullptr, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v, n_tok);
            }
        } else {
            const dim3 gridm((unsigned) (h_v * kS07GdnQ));
            const dim3 blockm((unsigned) kS07GdnThreads);
            if (xq != nullptr) {
                launch_pdl(k_gdn_core_fused_multi<ST, 8, true>, gridm, blockm, 0, cs,
                           (const ST*) stp, (const float*) conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a,
                           z, gamma, eps, y, xq, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v, n_tok);
            } else {
                launch_pdl(k_gdn_core_fused_multi<ST, 8, false>, gridm, blockm, 0, cs,
                           (const ST*) stp, (const float*) conv_hist, qkv, conv_w, x, w_alpha, w_beta, dt, ssm_a,
                           z, gamma, eps, y, (GdnQ81*) nullptr, h_out, gate_out, beta_out, n_embd, conv_channels, h_k, h_v, n_tok);
            }
        }
    };
    struct TagU16 { using type = uint16_t; };
    struct TagF32 { using type = float; };
    if (state_bf16) dispatch_typed(TagU16{});
    else dispatch_typed(TagF32{});
    check("gdn_core_fused");
#endif
}

bool router_fused_supported(int n_in, int n_expert, int k, int n_tok) {
#if defined(__HIPCC__)
    (void) n_in; (void) n_expert; (void) k; (void) n_tok;
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("SLENDER_ROUTER_FUSED");
        if (v == nullptr || v[0] == '\0') return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    if (n_in <= 0 || (n_in & 1) != 0) return false;
    if (n_tok < 1 || n_tok > 8) return false;
    if (!((n_expert == 256 && k == 8) || (n_expert == 512 && k == 10) || (n_expert == 128 && k == 8))) return false;
    return s07_sm80_ready();
#endif
}

void router_route_fused(const float* x, const void* w_router, bool w_is_bf16,
                        const void* w_sgi, float* sh_g_out,
                        float* logits, int32_t* ids, float* weights,
                        int n_in, int n_expert, int k, int n_tok,
                        RouterFusedMode mode,
                        const int32_t* res_layer, const uint8_t* cache_base,
                        const unsigned long long* slot_off, long long blob,
                        int32_t* plan_or_hit_pl, long long capx,
                        uint32_t* plan_err,
                        float* x_out, int32_t* ids_out, uint32_t* d_seq, uint32_t ring,
                        uint32_t* skip, uint32_t* gpu_handled, int32_t* host_pl,
                        void* stream) {
#if defined(__HIPCC__)
    (void) x; (void) w_router; (void) w_is_bf16; (void) w_sgi; (void) sh_g_out;
    (void) logits; (void) ids; (void) weights; (void) n_in; (void) n_expert; (void) k; (void) n_tok;
    (void) mode; (void) res_layer; (void) cache_base; (void) slot_off; (void) blob;
    (void) plan_or_hit_pl; (void) capx; (void) plan_err;
    (void) x_out; (void) ids_out; (void) d_seq; (void) ring;
    (void) skip; (void) gpu_handled; (void) host_pl; (void) stream;
    std::fprintf(stderr, "router_route_fused: unsupported on HIP\n");
    std::exit(1);
#else
    if (!x || !w_router || !logits || !ids || !weights || n_in <= 0 || (n_in & 1) != 0 ||
        n_tok < 1 || n_tok > 8 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0) {
        std::fprintf(stderr, "router_route_fused: invalid arguments\n");
        std::exit(1);
    }
    if (mode != RouterFusedMode::kTopkOnly &&
        (!res_layer || !cache_base || !plan_or_hit_pl || capx < (long long) n_tok * k)) {
        std::fprintf(stderr, "router_route_fused: invalid plan arguments\n");
        std::exit(1);
    }
    if (mode == RouterFusedMode::kDoorbellHitPlan && (!x_out || !ids_out || !d_seq)) {
        std::fprintf(stderr, "router_route_fused: invalid doorbell arguments\n");
        std::exit(1);
    }
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint16_t* sgi_bf16 = static_cast<const uint16_t*>(w_sgi);
    volatile uint32_t* perr = static_cast<volatile uint32_t*>(plan_err);
    if (n_expert == 256 && k == 8) {
        if (w_is_bf16) {
            s07_launch_router_mode<256, 8, true>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                 n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                 plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                 skip, gpu_handled, host_pl, cs);
        } else {
            s07_launch_router_mode<256, 8, false>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                  n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                  plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                  skip, gpu_handled, host_pl, cs);
        }
    } else if (n_expert == 512 && k == 10) {
        if (w_is_bf16) {
            s07_launch_router_mode<512, 10, true>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                  n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                  plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                  skip, gpu_handled, host_pl, cs);
        } else {
            s07_launch_router_mode<512, 10, false>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                   n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                   plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                   skip, gpu_handled, host_pl, cs);
        }
    } else if (n_expert == 128 && k == 8) {
        if (w_is_bf16) {
            s07_launch_router_mode<128, 8, true>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                 n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                 plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                 skip, gpu_handled, host_pl, cs);
        } else {
            s07_launch_router_mode<128, 8, false>(mode, x, w_router, sgi_bf16, sh_g_out, logits, ids, weights,
                                                  n_in, n_tok, res_layer, cache_base, slot_off, blob,
                                                  plan_or_hit_pl, capx, perr, x_out, ids_out, d_seq, ring,
                                                  skip, gpu_handled, host_pl, cs);
        }
    } else {
        std::fprintf(stderr, "router_route_fused: unsupported shape (%d, %d)\n", n_expert, k);
        std::exit(1);
    }
    check("router_route_fused");
#endif
}

}  // namespace slender::kernels

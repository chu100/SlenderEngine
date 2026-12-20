// src/kernels/cuda/kv_nvfp4.cu - Native NVFP4 (E2M1 + UE4M3 micro-scales) KV append & gather kernels.
// Universal CUDA (sm_70..sm_120/sm_120a) + HIP (wave32/wave64) compatible; zero register spills.
#include "slender/kernels/kv_nvfp4.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/kv_stream.hpp"
#include "slender/kernels/pdl.hpp"

#include <cuda_fp16.h>
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
#include <cuda_fp8.h>
#endif
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define SLENDER_HAS_SM120A_FP4 1
#else
#define SLENDER_HAS_SM120A_FP4 0
#endif

namespace slender::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_nvfp4: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void need_div32(const QsaShapes& s, const char* what) {
    if (s.head_dim <= 0 || (s.head_dim % 32) != 0) {
        std::fprintf(stderr, "%s: head_dim (%lld) must be positive and divisible by 32\n",
                     what, (long long) s.head_dim);
        std::exit(1);
    }
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float x) {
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

__device__ __forceinline__ uint8_t quant_pair_e2m1(float x0, float x1, float inv) {
#if SLENDER_HAS_SM120A_FP4
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(x0 * inv), "f"(x1 * inv));
    return (uint8_t) (c & 0xFFu);
#else
    const uint32_t lo = nvfp4_f32_to_e2m1_scalar(x0 * inv);
    const uint32_t hi = nvfp4_f32_to_e2m1_scalar(x1 * inv);
    return (uint8_t) (lo | (hi << 4));
#endif
}

// Quantize one head-row of `head_dim` floats (divisible by 32) into NVFP4 layout:
//   `qs[head_dim / 2]` (byte k = lo: elem 2k, hi: elem 2k+1) followed by `d[head_dim / 16]` (UE4M3).
// Thread `t` in `[0, head_dim / 2)` owns adjacent pair `(2*t, 2*t + 1)`; groups of 8 threads form one
// 16-element micro-block (`b = t >> 3`, `k = t & 7`).
__device__ __forceinline__ void nvfp4_quant_pair(const float* __restrict__ src, int half_dim, int t,
                                                 uint8_t& out_byte, uint8_t& out_sb) {
    float x0 = 0.0f, x1 = 0.0f;
    if (t < half_dim) {
        x0 = src[2 * t];
        x1 = src[2 * t + 1];
    }
    float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t sb = f32_to_ue4m3_dev(amax * (1.0f / 6.0f));
    const float sc = nvfp4_ue4m3_to_f32(sb);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    out_byte = quant_pair_e2m1(x0, x1, inv);
    out_sb = sb;
}

__device__ __forceinline__ void nvfp4_store_pair(uint8_t* pool, long long row, int half_dim, int row_bytes, int t,
                                                 uint8_t byte, uint8_t sb) {
    if (t >= half_dim) return;
    uint8_t* dst = pool + row * (long long) row_bytes;
    dst[t] = byte;
    if ((t & 7) == 0) dst[half_dim + (t >> 3)] = sb;
}

// One block = one KV head of K (plane 0) or V (plane 1) for token step_idx; max(32, head_dim / 2) threads.
__global__ void __launch_bounds__(512) kv_append_nvfp4_kernel(
    uint8_t* k_nvfp4_, uint8_t* v_nvfp4_, const int32_t* table_, const int32_t* step_,
    int step_stride, int planes, const float* __restrict__ kcur, const float* __restrict__ vcur,
    int kv_heads, int head_dim, int page_size, uint8_t* host_k_, uint8_t* host_v_, bool vram_only) {
    pdl_wait();
    uint8_t* SLENDER_PDL_RESTRICT k_nvfp4 = k_nvfp4_;
    uint8_t* SLENDER_PDL_RESTRICT v_nvfp4 = v_nvfp4_;
    const int32_t* SLENDER_PDL_RESTRICT table = table_;
    const int32_t* SLENDER_PDL_RESTRICT step = step_;
    const int step_idx = (int) (blockIdx.z / (unsigned) planes);
    const bool is_v = (blockIdx.z % (unsigned) planes) == 1u;
    const long long pos = (long long) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    const int h = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int half_dim = head_dim >> 1;
    const int row_bytes = (head_dim / QK_NVFP4) * 9;
    const long long src_off = ((long long) step_idx * kv_heads + h) * head_dim;
    const float* src = (is_v ? vcur : kcur) + src_off;
    uint8_t byte, sb;
    nvfp4_quant_pair(src, half_dim, t, byte, sb);
    const long long blk = (page_size == 4) ? (pos >> 2) : (pos / page_size);
    const long long off = (page_size == 4) ? (pos & 3) : (pos % page_size);
    const long long page = (long long) table[blk];
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + off;
        nvfp4_store_pair(is_v ? v_nvfp4 : k_nvfp4, row, half_dim, row_bytes, t, byte, sb);
    }
    if (host_k_ != nullptr && (!vram_only || page < 0)) {
        const long long row_id = (blk * kv_heads + h) * page_size + off;
        nvfp4_store_pair(is_v ? host_v_ : host_k_, row_id, half_dim, row_bytes, t, byte, sb);
    }
    pdl_trigger();
}

// Prompt batch: grid (T, kv_heads, 2), plane 0 = K, plane 1 = V; writes VRAM + optional host + optional stage.
__global__ void kv_append_nvfp4_batch_kernel(uint8_t* __restrict__ k_nvfp4, uint8_t* __restrict__ v_nvfp4,
                                             const int32_t* __restrict__ table, int64_t pos0,
                                             const float* __restrict__ K, const float* __restrict__ V,
                                             int kv_heads, int head_dim, int page_size,
                                             KvHostPools host, KvHostPools stage) {
    const long long ti = (long long) blockIdx.x;
    const long long pos = pos0 + ti;
    const int h = (int) blockIdx.y;
    const bool is_v = blockIdx.z != 0u;
    const int t = (int) threadIdx.x;
    const int half_dim = head_dim >> 1;
    const int row_bytes = (head_dim / QK_NVFP4) * 9;
    const float* src = (is_v ? V : K) + (ti * kv_heads + h) * head_dim;
    uint8_t byte, sb;
    nvfp4_quant_pair(src, half_dim, t, byte, sb);
    const long long page = (long long) table[pos / page_size];
    const long long row_id = ((pos / page_size) * kv_heads + h) * page_size + (pos % page_size);
    if (page >= 0) {
        const long long row = (page * kv_heads + h) * page_size + (pos % page_size);
        nvfp4_store_pair(is_v ? v_nvfp4 : k_nvfp4, row, half_dim, row_bytes, t, byte, sb);
    }
    if (host.k_nvfp4 != nullptr)
        nvfp4_store_pair(is_v ? host.v_nvfp4 : host.k_nvfp4, row_id, half_dim, row_bytes, t, byte, sb);
    if (stage.k_nvfp4 != nullptr)
        nvfp4_store_pair(is_v ? stage.v_nvfp4 : stage.k_nvfp4, row_id, half_dim, row_bytes, t, byte, sb);
}

// Gather step[kStepWidth] cells into FP16 scratch [id][kv_head][head_dim].
// Each warp (32 threads) decodes 32 consecutive elements = 2 micro-blocks of 16.
__global__ void kv_gather_nvfp4_kernel(const uint8_t* __restrict__ k_nvfp4, const uint8_t* __restrict__ v_nvfp4,
                                       const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                       const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                       uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int chunks_per_head = head_dim / 32;
    const int half_dim = head_dim >> 1;
    const int row_bytes = (head_dim / QK_NVFP4) * 9;
    const long long total_chunks = n_ids * kv_heads * chunks_per_head;

    const long long chunk_idx = (long long) blockIdx.x * blockDim.y + threadIdx.y;
    if (chunk_idx >= total_chunks) return;

    const int t = (int) threadIdx.x;
    const long long id = chunk_idx / (kv_heads * chunks_per_head);
    const int rem = (int) (chunk_idx % (kv_heads * chunks_per_head));
    const int h = rem / chunks_per_head;
    const int c = rem % chunks_per_head;

    const int cell = ids[id];
    const long long page = (long long) table[cell / page_size];
    const long long row = (page * kv_heads + h) * page_size + (cell % page_size);

    const uint8_t* k_row = k_nvfp4 + row * (long long) row_bytes;
    const uint8_t* v_row = v_nvfp4 + row * (long long) row_bytes;
    const int mb = c * 2 + (t >> 4);
    const int byte_idx = c * 16 + (t >> 1);
    const uint8_t kb = k_row[byte_idx];
    const uint8_t vb = v_row[byte_idx];
    const uint32_t kn = (t & 1) ? (uint32_t) (kb >> 4) : (uint32_t) (kb & 0x0Fu);
    const uint32_t vn = (t & 1) ? (uint32_t) (vb >> 4) : (uint32_t) (vb & 0x0Fu);
    const float kd = 0.5f * nvfp4_ue4m3_to_f32(k_row[half_dim + mb]);
    const float vd = 0.5f * nvfp4_ue4m3_to_f32(v_row[half_dim + mb]);

    const long long dst_offset = ((id * kv_heads + h) * head_dim) + (c * 32 + t);
    k_scratch[dst_offset] = f16_from_f32((float) nvfp4_e2m1_x2_i8(kn) * kd);
    v_scratch[dst_offset] = f16_from_f32((float) nvfp4_e2m1_x2_i8(vn) * vd);
}

}  // namespace

void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host) {
    if (n_steps <= 0) return;
    need_div32(s, "kv_append_nvfp4_steps");
    const int planes = (v_nvfp4 == nullptr || (v_nvfp4 == k_nvfp4 && vcur == kcur)) ? 1 : 2;
    const int threads = (s.head_dim / 2 < 32) ? 32 : (int) (s.head_dim / 2);
    const dim3 grid((unsigned) s.n_head_kv, 1u, (unsigned) (n_steps * planes));
    uint8_t* hk = host ? host->k_nvfp4 : nullptr;
    uint8_t* hv = host ? host->v_nvfp4 : nullptr;
    const bool vram_only = host != nullptr && host->writehead_vram_only;
    launch_pdl(kv_append_nvfp4_kernel, grid, dim3((unsigned) threads), 0, (cudaStream_t) stream,
               k_nvfp4, v_nvfp4, page_table, step, step_stride, planes, kcur, vcur, (int) s.n_head_kv,
               (int) s.head_dim, (int) s.page_size, hk, hv, vram_only);
    check("kv_append_nvfp4_steps launch");
}

void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host) {
    kv_append_nvfp4_steps(k_nvfp4, v_nvfp4, page_table, step, 0, 1, kcur, vcur, s, stream, host);
}

void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host, const KvHostPools* stage) {
    if (T <= 0) return;
    need_div32(s, "kv_append_nvfp4");
    const int threads = (s.head_dim / 2 < 32) ? 32 : (int) (s.head_dim / 2);
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, 2u);
    kv_append_nvfp4_batch_kernel<<<grid, (unsigned) threads, 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        host ? *host : KvHostPools{}, stage ? *stage : KvHostPools{});
    check("kv_append_nvfp4 batch launch");
}

void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* ids,
                          const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                          uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    need_div32(s, "kv_gather_nvfp4_step");
    const int chunks_per_head = (int) (s.head_dim / 32);
    const int64_t total_chunks = max_ids * s.n_head_kv * chunks_per_head;
    const int rows_per_block = 4;
    const unsigned num_blocks = (unsigned) ((total_chunks + rows_per_block - 1) / rows_per_block);
    kv_gather_nvfp4_kernel<<<dim3(num_blocks), dim3(32, rows_per_block), 0, (cudaStream_t) stream>>>(
        k_nvfp4, v_nvfp4, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size,
        k_scratch, v_scratch);
    check("kv_gather_nvfp4_step launch");
}

}  // namespace slender::kernels

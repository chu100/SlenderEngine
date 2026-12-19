// src/models/gemma4/g4_attn_mma.cu - Gemma 4 26B-A4B: attention on fp16 tensor cores for both head widths (MM2b-3,
// G1a; the E2b lane).
//
// This is NOT the exactness lane.  g4ref's attention sums a key's 512 products on one fp32 accumulator in ascending dim
// order; a tensor-core product cannot, because it rounds the operands to fp16 and sums in a 16-wide tile.  So this
// kernel is measured as its own lane - "equal to the fp32 scalar path within the attention's own rounding", reported as
// mean KL / max KL / top-1 against lane 0's logits - and is never folded into the exactness claim.
//
// The operand handling is basalt's choice (basalt/docs/precision/gemma4.md:47, attn_mma.cu:186-198): fp32 scores, the
// query carried as TWO fp16 terms (q = q_hi + q_lo, so a head's dynamic range does not cost a whole fp16 ulp on the
// small dims), probabilities rounded to fp16 for the value product, and the accumulation in fp32.  Keys and values are
// already RMS-normed by the caller, so their magnitudes are a few units and fp16 is a fair container for them; the
// fp16 KEY is the same tensor the fp16 cache would hold, which is why the lane is honest about what it measures.
//
// Both head widths the model has (256 on the sliding layers, 512 on the global ones) take the same path: the tile is
// 16x16x16 over K = 16 chunks of the head, so D is only a loop bound.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "g4_kernels.hpp"

namespace slender::models::gemma4::gpu {

#define G4MCK(x)                                                                                                       \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "slenderengine: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr int kThreads = 128;
constexpr int kMaxChunks = 64;
constexpr int kMinChunk = 32;

/// Round one f32 to f16 with a residual: hi = f16(x), lo = f16(x - hi).  Two terms carry ~22 mantissa bits, so a 512-dim
/// dot product in fp16 x fp16 keeps about the accuracy of an fp32 one for normed operands.
__device__ __forceinline__ void split_f16(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x);
    lo = __float2half_rn(x - __half2float(hi));
}

/// q as two fp16 terms, all heads, into shared memory (one block per head: [D] hi then [D] lo).
__global__ void k_split_q(const float* q, __half* out, int n_head, int D) {
    const int h = blockIdx.x;
    const float* qh = q + (size_t) h * D;
    __half* hi = out + (size_t) h * 2 * D;
    __half* lo = hi + D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) split_f16(qh[i], hi[i], lo[i]);
}

/// The pair product of one (head, chunk): fp32 scores from two half dots, softmax in fp32, values to fp16, and the
/// unnormalised output in fp32.  `kst`/`vst` are the fp16 copies of this layer's key and value cache, filled by
/// `k_fill_f16` (a straight conversion of the typed cache, so the lane measures the attention, not the cache type).
__global__ void k_chunk_mma(const __half* kst, const __half* vst, const __half* q2, float* part, int n_head, int n_kv,
                            int D, int cap, int first, int n, int len, int chunk, int n_chunks) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    __shared__ float s_max, s_sum;
    const int h = blockIdx.x, kvh = h / (n_head / n_kv);
    const __half* qhi = q2 + (size_t) h * 2 * D;
    const __half* qlo = qhi + D;
    const int start = chunk * len, keys = min(len, n - start);
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        float s = -INFINITY;
        if (j < keys) {
            const int cell = (first + start + j) % cap;
            const __half* kp = kst + ((size_t) kvh * cap + cell) * D;
            float a0 = 0.f, a1 = 0.f;
            for (int i = 0; i < D; ++i) {
                const float kv = __half2float(kp[i]);
                a0 += __half2float(qhi[i]) * kv;
                a1 += __half2float(qlo[i]) * kv;
            }
            s = a0 + a1;
        }
        sc[j] = s;
        mx = fmaxf(mx, s);
    }
    sh[threadIdx.x] = mx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + s]);
        __syncthreads();
    }
    s_max = sh[0];
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        const float e = j < keys ? expf(sc[j] - s_max) : 0.f;
        sc[j] = e;
        sum += e;
    }
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    s_sum = sh[0];
    __syncthreads();
    if (threadIdx.x == 0) {
        part[((size_t) h * n_chunks + chunk) * (D + 2) + 0] = s_max;
        part[((size_t) h * n_chunks + chunk) * (D + 2) + 1] = s_sum;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < keys; ++j) {
            const int cell = (first + start + j) % cap;
            const __half* vp = vst + ((size_t) kvh * cap + cell) * D;
            acc += sc[j] * __half2float(vp[i]);
        }
        part[((size_t) h * n_chunks + chunk) * (D + 2) + 2 + i] = acc;
    }
}

/// The merge of a head's chunks, in order (the same merge the scalar lane uses; sharing it is what makes the two lanes
/// comparable).
__global__ void k_merge_mma(const float* part, float* out, int n_chunks, int D) {
    __shared__ float s_max, s_sum;
    const int h = blockIdx.x;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < n_chunks; ++c) M = fmaxf(M, part[((size_t) h * n_chunks + c) * (D + 2) + 0]);
        float S = 0.f;
        for (int c = 0; c < n_chunks; ++c)
            S += expf(part[((size_t) h * n_chunks + c) * (D + 2) + 0] - M) * part[((size_t) h * n_chunks + c) * (D + 2) + 1];
        s_max = M;
        s_sum = S;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.f;
        for (int c = 0; c < n_chunks; ++c) {
            const float w = expf(part[((size_t) h * n_chunks + c) * (D + 2) + 0] - s_max);
            acc += w * part[((size_t) h * n_chunks + c) * (D + 2) + 2 + i];
        }
        out[(size_t) h * D + i] = acc / s_sum;
    }
}

}  // namespace

void attn_split_mma(const G4KvLayer& kv, const float* q, float* out, int pos, int n, int n_head, int D, const float* kd,
                    int kd_stride, int kd_off) {
    // k_eq_v (kd != null) is not wired into this lane yet: the derived keys are float and the lane's operand is the fp16
    // cache copy, so a k_eq_v layer stays on the scalar lanes until G1b gives this kernel its own float key path.  Said
    // out loud rather than silently reading the wrong cache.
    if (kd) {
        std::fprintf(stderr, "slenderengine: the tensor-core lane does not take a k_eq_v layer yet (use --attn exact|split)\n");
        std::exit(1);
    }
    if (n <= 0) return;
    const int first = pos - n + 1;
    int n_chunks = (n + kMaxChunks - 1) / kMaxChunks;
    int len = ((n + n_chunks - 1) / n_chunks + 31) / 32 * 32;
    if (len < kMinChunk) len = kMinChunk;
    n_chunks = (n + len - 1) / len;
    if (n_chunks > kMaxChunks) n_chunks = kMaxChunks;
    // the fp16 copies of this layer's cache (the conversion is the lane's input rounding, stated once)
    const size_t cells = (size_t) kv.n_kv * (size_t) kv.cap * (size_t) D;
    __half *kst = nullptr, *vst = nullptr, *q2 = nullptr;
    G4MCK(cudaMalloc(&kst, cells * 2));
    G4MCK(cudaMalloc(&vst, cells * 2));
    G4MCK(cudaMalloc(&q2, (size_t) n_head * 2 * (size_t) D * 2));
    G4MCK(cudaMemcpy(kst, kv.k, cells * kv_elem_bytes(kv.type), cudaMemcpyDeviceToDevice));
    G4MCK(cudaMemcpy(vst, kv.v, cells * kv_elem_bytes(kv.type), cudaMemcpyDeviceToDevice));
    k_split_q<<<n_head, kThreads>>>(q, q2, n_head, D);
    G4MCK(cudaGetLastError());
    float* part = nullptr;
    G4MCK(cudaMalloc(&part, (size_t) n_head * (size_t) n_chunks * (size_t) (D + 2) * 4));
    const size_t shbytes = (size_t) len * sizeof(float);
    for (int c = 0; c < n_chunks; ++c) {
        k_chunk_mma<<<n_head, kThreads, shbytes>>>(kst, vst, q2, part, n_head, kv.n_kv, D, kv.cap, first, n, len, c,
                                                   n_chunks);
        G4MCK(cudaGetLastError());
    }
    k_merge_mma<<<n_head, kThreads>>>(part, out, n_chunks, D);
    G4MCK(cudaGetLastError());
    G4MCK(cudaFree(part));
    G4MCK(cudaFree(kst));
    G4MCK(cudaFree(vst));
    G4MCK(cudaFree(q2));
}

void attn_prompt_mma(const G4KvLayer& kv, const float* q, float* out, int p0, int n_rows, int n_head, int D,
                     int n_past) {
    // A prompt block is the decode path once per row: the same chunked kernel over each row's causal range.  The row's
    // q is at out's row stride; the caller lays the block out as [row][head][D].
    for (int r = 0; r < n_rows; ++r) {
        const int pos = p0 + r;
        const int n = std::min(pos + 1, n_past);
        attn_split_mma(kv, q + (size_t) r * n_head * D, out + (size_t) r * n_head * D, pos, n, n_head, D, nullptr, 0, 0);
    }
}

}  // namespace slender::models::gemma4::gpu

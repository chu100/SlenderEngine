// src/models/gemma4/g4_attn.cu - Gemma 4 26B-A4B: RoPE, the KV cache write, `attention_k_eq_v`'s derived key and the two
// attention lanes (MM2b-3, G1a).
//
// Lane 0 - `attn_exact`: g4ref.cu's k_attn, thread for thread.  One thread computes one key's dot product in ascending
// dim order on ONE accumulator, the softmax is over the whole key range in one block, and the value sum walks the keys in
// ascending order.  Nothing is reassociated, so gate E2 can demand byte-identical logits: the kernel is the reference,
// not an approximation of it.
//
// Lane 1 - `attn_split`: the row-invariant decode attention.  Each query head's own key range is split into that head's
// own chunks (ascending key order), each chunk gives (max, sum, unnormalised output), and the merge walks the chunks in
// order.  A row's bits do not depend on the rows beside it, which is the property G1c's verify windows need.  It is a
// DIFFERENT rounding from lane 0 (that is unavoidable: a different summation tree is a different sum), so its agreement
// with lane 0 is measured and reported as its own lane (E2b) and never folded into the exactness claim.
//
// `attention_k_eq_v`: the 5 global layers have no attn_v tensor.  llama.cpp's graph copies the k projection before its
// norm and norms it without weights into the value, then norms it with `attn_k_norm` and rotates it into the key.  Since
// V = x*r and K = (x*r)*w (r the same float), K = V * k_norm exactly - so the cache stores V and the key is derived as
// rope(V * k_norm) in the same float expression.  In fp32 that is bit-identical to computing K from the projection; the
// test asserts it.  One cell per position, half the bytes a K+V cache of the same shape would take.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "g4_kernels.hpp"

namespace slender::models::gemma4::gpu {

#define G4ACK(x)                                                                                                       \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "slenderengine: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__, __LINE__);       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {

constexpr int kThreads = 128;

/// The first n_rot dims of one head row, in place: NEOX pairs, ggml's float arithmetic (g4ref k_rope).
__global__ void k_rope(float* v, int D, int n_rot, int pos, float base, const float* ff) {
    float* hv = v + (size_t) blockIdx.x * D;
    const int half = n_rot / 2;
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float f = (ff && i < half) ? ff[i] : 1.0f;
        const float theta = (float) pos * powf(theta_scale, (float) i) / f;
        const float cs = cosf(theta), sn = sinf(theta);
        const float a = hv[i], b = hv[i + half];
        hv[i] = a * cs - b * sn;
        hv[i + half] = a * sn + b * cs;
    }
}

/// k and v (one head of D) into the cache cell (grid = head).  v is null when only the value cell is being written.
///
/// G1b: q8_0 is BLOCKED (one fp16 scale per 32 values), so its cell address is not `cell * D`; it is one warp per block,
/// lanes 0..31 read the 32 floats of that block, the warp max sets the scale (ggml's quantize rule: d = amax/127, q =
/// round(x/d)) and each lane stores its own byte.  f32/f16/fp8 take the plain per-value path, unchanged from G1a.
template <KvType T>
__global__ void k_store(const float* k, const float* v, void* kc, void* vc, int D, int cap, int slot) {
    const int h = blockIdx.x;
    const size_t row = ((size_t) h * cap + slot);
    if constexpr (T == KvType::Q8_0) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, nwarp = (int) blockDim.x / 32;
        for (int blk = warp; blk < D / kQ8Block; blk += nwarp) {
            for (int half = 0; half < 2; ++half) {
                const float* src = half == 0 ? k : v;
                void* dst = half == 0 ? kc : vc;
                if (!src || !dst) continue;
                const float x = src[(size_t) h * D + blk * kQ8Block + lane];
                float amax = fabsf(x);
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float inv = amax == 0.0f ? 0.0f : 127.0f / amax;
                const int8_t q = (int8_t) lrintf(x * inv);
                uint8_t* p = (uint8_t*) dst + (row * (size_t) (D / kQ8Block) + (size_t) blk) * kQ8BlockBytes;
                ((int8_t*) (p + 2))[lane] = q;   // disjoint bytes, offsets 2..33
                if (lane == 0) *(uint16_t*) p = (uint16_t) __half_as_ushort(__float2half_rn(amax / 127.0f));
            }
        }
        return;
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            const size_t at = row * (size_t) D + i;
            if (kc) kv_set(T, kc, at, k[(size_t) h * D + i]);
            if (vc && v) kv_set(T, vc, at, v[(size_t) h * D + i]);
        }
    }
}


/// |k_eq_v|: the derived key of every position in [first, first + n), [n_kv][n][D] - K = rope(V * k_norm), the same
/// float expression llama.cpp's graph runs on the projection (`x*r` into V, then `*w` into K).  One block per (head, key).
///
/// G1b: the divisor.  `kv.v` is decoded through `kv_get`, so a quantised cache has ALREADY rounded V when K is derived
/// from it - and that is exactly what the model does, so it is not a bug.  What WAS a bug is that this applied only to
/// the 5 global (k_eq_v) layers while the 25 sliding layers stored K and V independently: their K never picked up the
/// value's rounding, so the two halves of the cache disagreed about how precise the model was.  Now both do the same
/// thing: a cell is a rounded copy of the float the projection produced, and a derived key is what that cell gives.
__global__ void k_derive_range(const G4KvLayer kv, int first, int n, const float* k_norm, float base, int n_rot,
                               const float* ff, float* kdst, int kd_stride) {
    const int h = blockIdx.x, j = blockIdx.y;
    const int cell = (first + j) % kv.cap;
    float* kd = kdst + ((size_t) h * kd_stride + j) * kv.hd;
    const size_t at = ((size_t) h * kv.cap + cell) * kv.hd;
    for (int i = threadIdx.x; i < kv.hd; i += blockDim.x) kd[i] = kv_get(kv.type, kv.v, at + i) * k_norm[i];
    __syncthreads();
    const int half = n_rot / 2;
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    const int pos = first + j;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float f = (ff && i < half) ? ff[i] : 1.0f;
        const float theta = (float) pos * powf(theta_scale, (float) i) / f;
        const float cs = cosf(theta), sn = sinf(theta);
        const float a = kd[i], b = kd[i + half];
        kd[i] = a * cs - b * sn;
        kd[i + half] = a * sn + b * cs;
    }
}

// ---- lane 0: the exact attention, g4ref's k_attn ---------------------------------------------------------------

/// softmax(q k^T) v for one query head per block over the keys at cells (first + j) % cap, j in [0, n).  The kernel is
/// g4ref's, unchanged: one thread per key, one accumulator, ascending dims; the value sum walks keys in order.
///
/// `kd` is null for a layer whose key cache is stored, and (when set) it is the derived key of this row's key range,
/// [n_kv][n][D], for a k_eq_v layer that keeps only its value cell: reading keys from `kd` instead of the cache is what
/// lets those 5 layers store 2 x 512 values a position instead of 4 x 512, with the derivation done once, in float, by
/// the same expression llama.cpp's graph uses (`V = x*r` then `K = V*w`).
template <KvType T>
__global__ void k_attn_exact(const G4KvLayer kv, const float* q, float* out, int n_head, int D, int first, int n,
                             const float* kd, int kd_stride, int kd_off) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    const int h = blockIdx.x, kvh = h / (n_head / kv.n_kv);
    const float* qh = q + (size_t) h * D;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        float s = 0.f;
        if (kd) {
            const float* kp = kd + ((size_t) kvh * kd_stride + kd_off + j) * D;
            for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
        } else {
            const int cell = (first + j) % kv.cap;
            const size_t at = ((size_t) kvh * kv.cap + cell) * D;
            for (int i = 0; i < D; ++i) s += qh[i] * kv_get(T, kv.k, at + i);
        }
        sc[j] = s;   // scale 1.0 (Gemma 4's attention is unscaled)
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
    sh[threadIdx.x] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    sum = sh[0];
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; ++j) {
            const int cell = (first + j) % kv.cap;
            acc += sc[j] * kv_get(T, kv.v, ((size_t) kvh * kv.cap + cell) * D + i);
        }
        out[(size_t) h * D + i] = acc / sum;
    }
}

// ---- lane 1: the row-invariant split decode --------------------------------------------------------------------

constexpr int kMaxChunks = 64;
constexpr int kMinChunk = 32;

/// One (head, chunk): fp32 scores in ascending key order, max, sum and the unnormalised output.
template <KvType T>
__global__ void k_chunk(const G4KvLayer kv, const float* q, float* part, int n_head, int D, int first, int n, int len,
                        int chunk, int n_chunks, const float* kd, int kd_stride, int kd_off) {
    extern __shared__ float sc[];
    __shared__ float sh[kThreads];
    __shared__ float s_max, s_sum;
    const int h = blockIdx.x, kvh = h / (n_head / kv.n_kv);
    const float* qh = q + (size_t) h * D;
    const int start = chunk * len, keys = min(len, n - start);
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < len; j += blockDim.x) {
        float s = -INFINITY;
        if (j < keys) {
            s = 0.f;
            if (kd) {
                const float* kp = kd + ((size_t) kvh * kd_stride + kd_off + start + j) * D;
                for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
            } else {
                const int cell = (first + start + j) % kv.cap;
                const size_t at = ((size_t) kvh * kv.cap + cell) * D;
                for (int i = 0; i < D; ++i) s += qh[i] * kv_get(T, kv.k, at + i);
            }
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
            const int cell = (first + start + j) % kv.cap;
            acc += sc[j] * kv_get(T, kv.v, ((size_t) kvh * kv.cap + cell) * D + i);
        }
        part[((size_t) h * n_chunks + chunk) * (D + 2) + 2 + i] = acc;
    }
}

__global__ void k_merge(const float* part, float* out, int n_chunks, int D) {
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

// ---- M2: device-arg kernels for CUDA Graph capture (read pos/n from d_args on device) ------------------------------

__global__ void k_derive_range_dev(const G4KvLayer kv, const float* __restrict__ k_norm, float base, int n_rot,
                                   const float* __restrict__ ff, int n_factor, float* __restrict__ kdst, int kd_stride,
                                   const G4StepArgs* __restrict__ d_args) {
    const int n = d_args->pos + 1;
    const int j = (int) blockIdx.y;
    if (j >= n) return;
    const int h = (int) blockIdx.x;
    const int cell = j % kv.cap;
    float* kd = kdst + ((size_t) h * kd_stride + j) * kv.hd;
    const size_t at = ((size_t) h * kv.cap + cell) * kv.hd;
    for (int i = (int) threadIdx.x; i < kv.hd; i += (int) blockDim.x) kd[i] = kv_get(kv.type, kv.v, at + i) * k_norm[i];
    __syncthreads();
    const int half = n_rot / 2;
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    for (int i = (int) threadIdx.x; i < half; i += (int) blockDim.x) {
        const float f = (ff && i < n_factor) ? ff[i] : 1.0f;
        if (f > 1e20f) continue;   // exact identity for the 192 masked global pairs
        const float theta = (float) j * powf(theta_scale, (float) i) / f;
        const float cs = cosf(theta), sn = sinf(theta);
        const float a = kd[i], b = kd[i + half];
        kd[i] = a * cs - b * sn;
        kd[i + half] = a * sn + b * cs;
    }
}

template <KvType T>
__global__ void k_attn_exact_dev(const G4KvLayer kv, const float* __restrict__ q, float* __restrict__ out, int n_head,
                                 int D, int window, bool swa, const float* __restrict__ kd, int kd_stride,
                                 const G4StepArgs* __restrict__ d_args) {
    extern __shared__ float sc[];
    __shared__ float sh_max[4];
    __shared__ float sh_sum[4];
    const int pos = d_args->pos;
    const int first = swa ? max(0, pos - window + 1) : 0;
    const int n = pos - first + 1;
    const int h = (int) blockIdx.x;
    const int kvh = h / (n_head / kv.n_kv);
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qh = q + (size_t) h * D;
    for (int j = tid; j < n; j += (int) blockDim.x) {
        float s = 0.f;
        if (kd) {
            const float* kp = kd + ((size_t) kvh * kd_stride + j) * D;
            for (int i = 0; i < D; ++i) s += qh[i] * kp[i];
        } else {
            const int cell = (first + j) % kv.cap;
            const size_t at = ((size_t) kvh * kv.cap + cell) * D;
            for (int i = 0; i < D; ++i) s += qh[i] * kv_get(T, kv.k, at + i);
        }
        sc[j] = s;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = tid; j < n; j += (int) blockDim.x) mx = fmaxf(mx, sc[j]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) sh_max[warp] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    float sum = 0.f;
    for (int j = tid; j < n; j += (int) blockDim.x) {
        const float e = expf(sc[j] - mx);
        sc[j] = e;
        sum += e;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sh_sum[warp] = sum;
    __syncthreads();
    sum = (sh_sum[0] + sh_sum[1]) + (sh_sum[2] + sh_sum[3]);
    for (int i = tid; i < D; i += (int) blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < n; ++j) {
            const int cell = (first + j) % kv.cap;
            acc += sc[j] * kv_get(T, kv.v, ((size_t) kvh * kv.cap + cell) * D + i);
        }
        out[(size_t) h * D + i] = acc / sum;
    }
}

}  // namespace

void rope_apply(float* v, int heads, int D, const G4Rope& rope, int pos) {
    k_rope<<<heads, kThreads>>>(v, D, rope.n_rot, pos, rope.base, rope.factor);
    G4ACK(cudaGetLastError());
}

void kv_store(const G4KvLayer& kv, int pos, const float* k, const float* v) {
    const int slot = kv.ring ? (pos % kv.cap) : pos;
    switch (kv.type) {
    case KvType::F32: k_store<KvType::F32><<<kv.n_kv, kThreads>>>(k, v, kv.k, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::F16: k_store<KvType::F16><<<kv.n_kv, kThreads>>>(k, v, kv.k, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::Fp8: k_store<KvType::Fp8><<<kv.n_kv, kThreads>>>(k, v, kv.k, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::Q8_0: k_store<KvType::Q8_0><<<kv.n_kv, kThreads>>>(k, v, kv.k, kv.v, kv.hd, kv.cap, slot); break;
    }
    G4ACK(cudaGetLastError());
}

void kv_store_k_eq_v(const G4KvLayer& kv, int pos, const float* kproj, const G4Rope& rope) {
    // The stored cell is the normed k projection (the value).  The key half is not kept: it is derived per read as
    // rope(V * k_norm), which is the same float expression llama.cpp's graph computes (`x*r` then `*w`).
    (void) rope;
    const int slot = kv.ring ? (pos % kv.cap) : pos;
    switch (kv.type) {
    case KvType::F32: k_store<KvType::F32><<<kv.n_kv, kThreads>>>(kproj, kproj, nullptr, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::F16: k_store<KvType::F16><<<kv.n_kv, kThreads>>>(kproj, kproj, nullptr, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::Fp8: k_store<KvType::Fp8><<<kv.n_kv, kThreads>>>(kproj, kproj, nullptr, kv.v, kv.hd, kv.cap, slot); break;
    case KvType::Q8_0: k_store<KvType::Q8_0><<<kv.n_kv, kThreads>>>(kproj, kproj, nullptr, kv.v, kv.hd, kv.cap, slot); break;
    }
    G4ACK(cudaGetLastError());
}

void kv_derive_range(const G4KvLayer& kv, int first, int n, const float* k_norm, const G4Rope& rope, float* kdst,
                     int kd_stride) {
    if (n <= 0) return;
    // grid.x = the KV head, grid.y = the key in the row's range: the kernel derives one (head, position) per block
    k_derive_range<<<dim3((unsigned) kv.n_kv, (unsigned) n), kThreads>>>(kv, first, n, k_norm, rope.base, rope.n_rot,
                                                                        rope.factor, kdst, kd_stride);
    G4ACK(cudaGetLastError());
}

void attn_exact(const G4KvLayer& kv, const float* q, float* out, int n_head, int D, int first, int n, const float* kd,
                int kd_stride, int kd_off) {
    if (n <= 0) return;
    const size_t shbytes = (size_t) n * sizeof(float);
    switch (kv.type) {
    case KvType::F32: k_attn_exact<KvType::F32><<<n_head, kThreads, shbytes>>>(kv, q, out, n_head, D, first, n, kd, kd_stride, kd_off); break;
    case KvType::F16: k_attn_exact<KvType::F16><<<n_head, kThreads, shbytes>>>(kv, q, out, n_head, D, first, n, kd, kd_stride, kd_off); break;
    case KvType::Fp8: k_attn_exact<KvType::Fp8><<<n_head, kThreads, shbytes>>>(kv, q, out, n_head, D, first, n, kd, kd_stride, kd_off); break;
    case KvType::Q8_0: k_attn_exact<KvType::Q8_0><<<n_head, kThreads, shbytes>>>(kv, q, out, n_head, D, first, n, kd, kd_stride, kd_off); break;
    }
    G4ACK(cudaGetLastError());
}

void attn_split(const G4KvLayer& kv, const float* q, float* out, int pos, int n, int n_head, int D, const float* kd,
                int kd_stride, int kd_off) {
    if (n <= 0) return;
    const int first = pos - n + 1;
    int n_chunks = (n + kMaxChunks - 1) / kMaxChunks;
    int len = ((n + n_chunks - 1) / n_chunks + 31) / 32 * 32;
    if (len < kMinChunk) len = kMinChunk;
    n_chunks = (n + len - 1) / len;
    if (n_chunks > kMaxChunks) n_chunks = kMaxChunks;
    float* part = nullptr;
    G4ACK(cudaMalloc(&part, (size_t) n_head * (size_t) n_chunks * (size_t) (D + 2) * 4));
    const size_t shbytes = (size_t) len * sizeof(float);
    for (int c = 0; c < n_chunks; ++c) {
        switch (kv.type) {
        case KvType::F32: k_chunk<KvType::F32><<<n_head, kThreads, shbytes>>>(kv, q, part, n_head, D, first, n, len, c, n_chunks, kd, kd_stride, kd_off); break;
        case KvType::F16: k_chunk<KvType::F16><<<n_head, kThreads, shbytes>>>(kv, q, part, n_head, D, first, n, len, c, n_chunks, kd, kd_stride, kd_off); break;
        case KvType::Fp8: k_chunk<KvType::Fp8><<<n_head, kThreads, shbytes>>>(kv, q, part, n_head, D, first, n, len, c, n_chunks, kd, kd_stride, kd_off); break;
        case KvType::Q8_0: k_chunk<KvType::Q8_0><<<n_head, kThreads, shbytes>>>(kv, q, part, n_head, D, first, n, len, c, n_chunks, kd, kd_stride, kd_off); break;
        }
        G4ACK(cudaGetLastError());
    }
    k_merge<<<n_head, kThreads>>>(part, out, n_chunks, D);
    G4ACK(cudaGetLastError());
    G4ACK(cudaFree(part));
}

void kv_derive_range_dev(const G4KvLayer& kv, const float* k_norm, const G4Rope& rope, float* kdst, int kd_stride,
                         const G4StepArgs* d_args, int n_bucket, void* stream) {
    if (n_bucket <= 0) return;
    k_derive_range_dev<<<dim3((unsigned) kv.n_kv, (unsigned) n_bucket), kThreads, 0, (cudaStream_t) stream>>>(
        kv, k_norm, rope.base, rope.n_rot, rope.factor, rope.n_factor, kdst, kd_stride, d_args);
    G4ACK(cudaGetLastError());
}

void attn_exact_dev(const G4KvLayer& kv, const float* q, float* out, int n_head, int D, int window, bool swa,
                    const float* kd, int kd_stride, const G4StepArgs* d_args, int n_bucket, void* stream) {
    const int eff_bucket = swa ? std::min(n_bucket, window) : n_bucket;
    if (eff_bucket <= 0) return;
    const size_t shbytes = (size_t) eff_bucket * sizeof(float);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (kv.type) {
    case KvType::F32:
        k_attn_exact_dev<KvType::F32><<<n_head, kThreads, shbytes, s>>>(kv, q, out, n_head, D, window, swa, kd, kd_stride, d_args);
        break;
    case KvType::F16:
        k_attn_exact_dev<KvType::F16><<<n_head, kThreads, shbytes, s>>>(kv, q, out, n_head, D, window, swa, kd, kd_stride, d_args);
        break;
    case KvType::Fp8:
        k_attn_exact_dev<KvType::Fp8><<<n_head, kThreads, shbytes, s>>>(kv, q, out, n_head, D, window, swa, kd, kd_stride, d_args);
        break;
    case KvType::Q8_0:
        k_attn_exact_dev<KvType::Q8_0><<<n_head, kThreads, shbytes, s>>>(kv, q, out, n_head, D, window, swa, kd, kd_stride, d_args);
        break;
    }
    G4ACK(cudaGetLastError());
}

}  // namespace slender::models::gemma4::gpu

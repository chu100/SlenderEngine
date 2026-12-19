// src/memory/paged_sparse_kv.cu - the model-agnostic paged-sparse KV store of src/memory/paged_sparse_kv.hpp
// (MR-7c P4, C1).
//
// The store is two tiers and one index: a pinned, UVA-mapped host page pool holds the whole cache, VRAM holds the
// sink, the local tail and an LRU hot cache, and the Quest index (INT8 [k_min, k_max] per channel, one FP32 scale a
// page) lets one small kernel pick the pages that matter.  Nothing in this file knows a model: every pointer is
// derived from PagedKvCfg, and the formats come from the dispatch table below, so a KVARN6 row is the only addition a
// 6-bit format needs.
//
// The host pool is the store's canonical copy and it is device-mapped (cudaHostAllocMapped), so the block quantizer
// writes a page straight into it and a cold gather reads it straight back out in one kernel.  There is no staging
// buffer and no pageable spill on either the append or the miss path.
#include "memory/paged_sparse_kv.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "memory/detail.hpp"

namespace slender::memory {
namespace {

// ------------------------------------------------------------------------------------------------ layouts
constexpr int64_t kAlign = 32;

int64_t align_up(int64_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

// the device-side statistic slots the gather/touch kernels own (the host counters cover the rest)
enum StatSlot : int {
    kStHits = 0,
    kStMisses = 1,
    kStHotClaims = 2,
    kStScratchMisses = 3,
    kStEvictions = 4,
    kStThinkEvictions = 5,
    kStBytes = 7,
    kStCount = 8,
};

// ------------------------------------------------------------------------------------------------ quantizers
// The F32 row is the same shape as the two quantizers - one thread a 32-value block - so one launch geometry serves the
// whole table.  (Element-wise strides here would be a silent truncation: the launcher sizes a grid from `n / block`.)
__global__ void k_copy_f32_in(const float* src, uint8_t* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    float* out = reinterpret_cast<float*>(dst + b * 128);
    for (int i = 0; i < 32; ++i) out[i] = src[b * 32 + i];
}
__global__ void k_copy_f32_out(const uint8_t* src, float* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    const float* in = reinterpret_cast<const float*>(src + b * 128);
    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = in[i];
}

// one thread a block of 32 values: d = max|x| / 127, code = clamp(rint(x / d), -127, 127), then the FP16 scale
__global__ void k_quant_q8_0(const float* src, uint8_t* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    const float* x = src + b * 32;
    float m = 0.0f;
    for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
    const float d = m / 127.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 34;
    *reinterpret_cast<__half*>(out) = __float2half_rn(d);
    int8_t* q = reinterpret_cast<int8_t*>(out + 2);
    for (int i = 0; i < 32; ++i) {
        int v = (int) rintf(x[i] * inv);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        q[i] = (int8_t) v;
    }
}
__global__ void k_dequant_q8_0(const uint8_t* src, float* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    const uint8_t* in = src + b * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(in));
    const int8_t* q = reinterpret_cast<const int8_t*>(in + 2);
    for (int i = 0; i < 32; ++i) dst[b * 32 + i] = (float) q[i] * d;
}

// Q4_0, symmetric: d = max|x| / 7, code = clamp(rint(x / d), -7, 7), two codes a byte.  A 4-bit row of the same
// dispatch table as the others: the store assumes nothing about llama.cpp's -8..7 asymmetry, so the code is the
// nibble's own two's-complement value (-8..7) and the decoder sign-extends it.
//
// The pair packing is llama.cpp's block_q4_0 and it is load-bearing: code j of the block lives in byte (j % 16), the
// low nibble for j < 16 and the high one for j >= 16.  MEASURED, the attention reads V through this layout
// (`ink2_kernels.cu`'s `pkv_read_at`/`pkv_dot4`), so packing neighbours (2i, 2i+1) here - which is what this kernel
// first did - made every 4-bit V arm read back the wrong value: 1K KL 8.10 for `q8_q4` and 8.89 for `q4_q4` against
// the f32 store, on byte-identical, deterministic runs (mean of 4 records, 5060Ti-Linux-sm120), where the same
// formats at q8's precision measured 2.1e-3 and the dense q4_0 cache 7.4e-3.  `k_dequant_q4_0` below was already
// reading this layout, which is why the store's own dequantize/gather tests could not see the disagreement.
__global__ void k_quant_q4_0(const float* src, uint8_t* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    const float* x = src + b * 32;
    float m = 0.0f;
    for (int i = 0; i < 32; ++i) m = fmaxf(m, fabsf(x[i]));
    const float d = m / 7.0f;
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    uint8_t* out = dst + b * 18;
    *reinterpret_cast<__half*>(out) = __float2half_rn(d);
    uint8_t* q = out + 2;
    for (int i = 0; i < 16; ++i) {
        int a = (int) rintf(x[i] * inv), c = (int) rintf(x[16 + i] * inv);
        a = a < -7 ? -7 : (a > 7 ? 7 : a);
        c = c < -7 ? -7 : (c > 7 ? 7 : c);
        q[i] = (uint8_t) ((a & 0x0f) | ((c & 0x0f) << 4));
    }
}
__global__ void k_dequant_q4_0(const uint8_t* src, float* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 32 >= n) return;
    const uint8_t* in = src + b * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(in));
    const uint8_t* q = in + 2;
    for (int i = 0; i < 16; ++i) {
        const int lo = (int) (int8_t) (q[i] << 4) >> 4;          // sign-extend the low nibble
        const int hi = (int) (int8_t) (q[i] & 0xf0) >> 4;        // and the high one
        // llama.cpp's block_q4_0 order, which k_quant_q4_0 packs and the attention reads: byte i carries code i in
        // its low nibble and code 16 + i in its high one (NOT the neighbours 2i, 2i+1 - see k_quant_q4_0's note).
        dst[b * 32 + i] = (float) lo * d;
        dst[b * 32 + 16 + i] = (float) hi * d;
    }
}

// MR-7c P8 Step 5: NVFP4 per-head (128 values -> 80 bytes: 64 B E2M1 nibbles + 8 B UE4M3 scales/16 + 4 B FP32 global
// scale + 4 B pad, 16-byte aligned).  100% sm_80+ portable (no sm_120a PTX).
__device__ __constant__ float kKvE2m1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

__device__ __forceinline__ float kv_ue4m3_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu;
    const uint32_t m = x & 0x7u;
    if (e == 0) return (float) m * 0.001953125f;
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ uint8_t kv_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    if (x >= 448.0f) return 0x7E;
    const uint32_t bits = __float_as_uint(x);
    const int exp_unbiased = (int) ((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -10) return 0;
    if (exp_unbiased < -6) {
        int q = (int) rintf(x * 512.0f);
        if (q <= 0) return 0;
        if (q >= 8) return 0x08;
        return (uint8_t) q;
    }
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e = (uint32_t) (exp_unbiased + 7);
    const uint32_t rem = mant & 0xFFFFFu;
    uint32_t m3 = mant >> 20;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) { m3 = 0u; ++e; }
    }
    if (e >= 15u && m3 >= 7u) return 0x7Eu;
    return (uint8_t) ((e << 3) | m3);
}

__device__ __forceinline__ uint32_t kv_f32_to_e2m1(float v) {
    const uint32_t sgn = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint32_t c;
    if (a <= 0.25f)      c = 0u;
    else if (a < 0.75f)  c = 1u;
    else if (a <= 1.25f) c = 2u;
    else if (a < 1.75f)  c = 3u;
    else if (a <= 2.5f)  c = 4u;
    else if (a < 3.5f)   c = 5u;
    else if (a <= 5.0f)  c = 6u;
    else                 c = 7u;
    return sgn | c;
}

__global__ void k_quant_nvfp4(const float* src, uint8_t* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 128 >= n) return;
    const float* x = src + b * 128;
    uint8_t* out = dst + b * 80;
    float head_max = 0.0f;
    for (int i = 0; i < 128; ++i) head_max = fmaxf(head_max, fabsf(x[i]));
    const float gs = head_max * (1.0f / (6.0f * 448.0f));
    const float inv_gs = gs > 0.0f ? (1.0f / gs) : 0.0f;
    *reinterpret_cast<float*>(out + 72) = gs;
    *reinterpret_cast<uint32_t*>(out + 76) = 0u;
    for (int sub = 0; sub < 8; ++sub) {
        const float* xs = x + sub * 16;
        float smax = 0.0f;
        for (int i = 0; i < 16; ++i) smax = fmaxf(smax, fabsf(xs[i]));
        const uint8_t dc = kv_f32_to_ue4m3(smax * inv_gs * (1.0f / 6.0f));
        out[64 + sub] = dc;
        const float eff = kv_ue4m3_to_f32(dc) * gs;
        const float inv = eff > 0.0f ? (1.0f / eff) : 0.0f;
        uint8_t* q = out + sub * 8;
        for (int j = 0; j < 8; ++j) {
            const uint32_t lo = kv_f32_to_e2m1(xs[2 * j + 0] * inv);
            const uint32_t hi = kv_f32_to_e2m1(xs[2 * j + 1] * inv);
            q[j] = (uint8_t) (lo | (hi << 4));
        }
    }
}

__global__ void k_dequant_nvfp4(const uint8_t* src, float* dst, int64_t n) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b * 128 >= n) return;
    const uint8_t* in = src + b * 80;
    float* out = dst + b * 128;
    const float gs = *reinterpret_cast<const float*>(in + 72);
    for (int sub = 0; sub < 8; ++sub) {
        const float eff = kv_ue4m3_to_f32(in[64 + sub]) * gs;
        const uint8_t* q = in + sub * 8;
        float* os = out + sub * 16;
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = q[j];
            os[2 * j + 0] = kKvE2m1[byte & 0xFu] * eff;
            os[2 * j + 1] = kKvE2m1[(byte >> 4) & 0xFu] * eff;
        }
    }
}

const KvQuantizer kTable[] = {
    {KvFmt::F32, "f32", 32, 128, k_copy_f32_in, k_copy_f32_out},
    {KvFmt::Q8_0, "q8_0", 32, 34, k_quant_q8_0, k_dequant_q8_0},
    {KvFmt::Q4_0, "q4_0", 32, 18, k_quant_q4_0, k_dequant_q4_0},
    {KvFmt::KVARN6, "kvarn6", 0, 0, nullptr, nullptr},  // reserved: the row lands with the format
    {KvFmt::NVFP4, "nvfp4", 128, 80, k_quant_nvfp4, k_dequant_nvfp4},
};
constexpr int kTableRows = (int) (sizeof(kTable) / sizeof(kTable[0]));

void quantize_at(const KvQuantizer* q, const float* src, uint8_t* dst, int64_t n, cudaStream_t s) {
    const int64_t nblk = n / q->block;
    if (nblk <= 0) return;
    const unsigned threads = 128;
    const unsigned blocks = (unsigned) ((nblk + threads - 1) / threads);
    q->k_quantize<<<blocks, threads, 0, s>>>(src, dst, n);
}
void dequantize_at(const KvQuantizer* q, const uint8_t* src, float* dst, int64_t n, cudaStream_t s) {
    const int64_t nblk = n / q->block;
    if (nblk <= 0) return;
    const unsigned threads = 128;
    const unsigned blocks = (unsigned) ((nblk + threads - 1) / threads);
    q->k_dequantize<<<blocks, threads, 0, s>>>(src, dst, n);
}

// ------------------------------------------------------------------------------------------------ index kernels
// One block: the largest |key| in this append's chunk - what the page's scale must at least cover.
__global__ void k_chunk_max(const float* x, int64_t n, float* out) {
    __shared__ float s[256];
    float m = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, fabsf(x[i]));
    s[threadIdx.x] = m;
    __syncthreads();
    for (int st = (int) blockDim.x / 2; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + st]);
        __syncthreads();
    }
    if (threadIdx.x == 0) *out = s[0];
}

// The page's scale only grows: a chunk further out than anything before it rescales the codes already folded, so the
// box stays a bound of the *exact* keys the page stores.
__global__ void k_scale_grow(float* scale, float* scale_old, const float* chunk_max) {
    const float want = *chunk_max / 127.0f;
    *scale_old = *scale;
    if (want > *scale) *scale = want;
}
__global__ void k_box_rescale(int8_t* lo, int8_t* hi, int64_t channels, const float* scale, const float* scale_old) {
    const float o = *scale_old, n = *scale;
    if (!(n > 0.0f) || !(o > 0.0f) || fabsf(o - n) <= 1e-12f) return;
    const float r = o / n;
    for (int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; c < channels;
         c += (int64_t) blockDim.x * gridDim.x) {
        int a = (int) floorf((float) lo[c] * r), b = (int) ceilf((float) hi[c] * r);
        a = a < -128 ? -128 : (a > 127 ? 127 : a);
        b = b < -128 ? -128 : (b > 127 ? 127 : b);
        lo[c] = (int8_t) a;
        hi[c] = (int8_t) b;
    }
}

// Fold this chunk's keys into the page's box, channel c over the chunk's tokens.  Rounding the min down and the max up
// (with one code of slack) is what keeps the box a true bound after the INT8 rounding of the box itself.
__global__ void k_box_extend(int8_t* lo, int8_t* hi, const float* k, int n_tokens, int64_t channels,
                             const float* scale) {
    const int64_t c = blockIdx.x;
    if (c >= channels) return;
    const float s = *scale;
    const float inv = s > 0.0f ? 127.0f / s : 0.0f;
    __shared__ float smn[128], smx[128];
    float mn = 1e30f, mx = -1e30f;
    for (int t = (int) threadIdx.x; t < n_tokens; t += blockDim.x) {
        const float v = k[(int64_t) t * channels + c];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    smn[threadIdx.x] = mn;
    smx[threadIdx.x] = mx;
    __syncthreads();
    for (int st = (int) blockDim.x / 2; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) {
            smn[threadIdx.x] = fminf(smn[threadIdx.x], smn[threadIdx.x + st]);
            smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + st]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float vmin = smn[0] == 1e30f ? 0.0f : smn[0];  // a chunk that never ran is a bound of 0
        const float vmax = smx[0] == -1e30f ? 0.0f : smx[0];
        int a = (int) floorf(inv * vmin) - 1, b = (int) ceilf(inv * vmax) + 1;
        a = a < -128 ? -128 : (a > 127 ? 127 : a);
        b = b < -128 ? -128 : (b > 127 ? 127 : b);
        if (a < (int) lo[c]) lo[c] = (int8_t) a;
        if (b > (int) hi[c]) hi[c] = (int8_t) b;
    }
}

// ------------------------------------------------------------------------------------------------ hot cache
__device__ __forceinline__ void dev_backoff() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_PLATFORM_NVIDIA__)
    __builtin_amdgcn_s_sleep(2);
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

/// The hot cache of one layer.  `slot_of[page]` is the slot a page owns (-1 cold), so a hit never scans.  The claim is
/// serial per layer; the eviction rule is the point of the class split: a thinking-loop page is always a victim before
/// a protected (workspace/evidence) one, and a gathering thinking page never evicts a protected page at all.
struct Hot {
    int32_t* owner;    // [slots] page id, -1 empty
    uint32_t* tick;    // [slots] LRU clock
    uint8_t* think;    // [slots] 1 = thinking-loop page (evict first)
    int32_t* lock;     // [1]
    int32_t* slot_of;  // [pages] page -> slot, -1 cold
    int slots;
};

/// How far a claim may go.  A gather may only take a slot that is empty: the union's pages are all needed by this very
/// step, and a slot a later entry of the same gather re-claimed would hand the earlier entry another page's bytes.  A
/// touch/prefetch is an explicit request, so it evicts - by the priority rule, never the other way round.
enum ClaimMode : int {
    kClaimEmptyOnly = 0,  // an empty slot only, else the caller's own scratch slot
    kClaimPriority = 1,   // an empty slot, else a thinking-loop page, else the least recently used
};

__device__ __forceinline__ int hot_take(Hot h, int32_t page, int incoming_think, uint32_t now, int mode,
                                        int32_t* out_victim, int* out_victim_think) {
    while (atomicCAS(h.lock, 0, 1) != 0) dev_backoff();
    int slot = -1, victim = -1;
    int victim_think = 0;
    for (int i = 0; i < h.slots; ++i) {
        if (h.owner[i] < 0) {
            slot = i;
            break;
        }
    }
    if (slot < 0 && mode != kClaimEmptyOnly) {
        // the thinking-loop class is spent before any protected page: that is the eviction priority
        uint32_t best = 0xffffffffu;
        for (int i = 0; i < h.slots; ++i) {
            if (h.think[i] && h.tick[i] <= best) {
                best = h.tick[i];
                victim = i;
                victim_think = 1;
            }
        }
        if (victim < 0) {  // no thinking page left: the oldest protected page goes
            for (int i = 0; i < h.slots; ++i) {
                if (h.tick[i] <= best) {
                    best = h.tick[i];
                    victim = i;
                }
            }
            victim_think = 0;
        }
        slot = victim;
    }
    if (slot >= 0) {
        const int32_t old = h.owner[slot];
        if (old >= 0) h.slot_of[old] = -1;
        if (out_victim) *out_victim = old;
        if (out_victim_think) *out_victim_think = (old >= 0) ? victim_think : 0;
        h.owner[slot] = page;
        h.slot_of[page] = slot;
        h.think[slot] = (uint8_t) (incoming_think ? 1 : 0);
        h.tick[slot] = now;
    }
    __threadfence();
    atomicExch(h.lock, 0);
    return slot;
}

__device__ __forceinline__ void copy_page(uint8_t* dst, const uint8_t* src, int64_t n) {
    const int64_t stride = (int64_t) blockDim.x * 8;
    for (int64_t off = (int64_t) threadIdx.x * 8; off < n; off += stride) {
        const int64_t take = (n - off) < 8 ? (n - off) : 8;
        ::memcpy(dst + off, src + off, (size_t) take);
    }
}

/// Everything a landing needs to know about one layer; passed by value to the gather/touch kernels.
struct DLayer {
    const uint8_t* host;  // device view of the layer's pinned page pool
    uint8_t* hot;         // [hot_slots][page_bytes]
    uint8_t* scratch;     // [scratch_slots][page_bytes]
    uint64_t* res;        // [pages] VRAM byte address of the page, 0 cold
    uint8_t* page_think;  // [pages] the page's last access was a thinking-loop one
    int64_t* page_mass;   // [pages] times gathered/touched
    int32_t* d_think;     // [1] the store's thinking flag
    uint64_t* clock;      // [1] the LRU clock
    int64_t* stats;       // [kStCount]
    int64_t page_bytes;
    Hot hot_ctrl;
};

struct ShLand {
    uint64_t dst;
    int copy;
};

/// Put `page` in VRAM: a resident page is a hit, a cold one takes a hot slot (copying the page in) or the caller's
/// scratch slot (not published as residency - it is valid only until the next gather on that layer).  `mode` is what
/// the caller is allowed to evict for.
__device__ __forceinline__ void land_page(const DLayer& L, int32_t page, int32_t scratch_slot, int mode, ShLand* sh,
                                          uint64_t* out_ptr) {
    if (threadIdx.x == 0) {
        const int incoming_think = (L.d_think && L.d_think[0]) ? 1 : 0;
        const uint32_t now = (uint32_t) atomicAdd((unsigned long long*) L.clock, 1ull);
        atomicAdd((unsigned long long*) &L.page_mass[page], 1ull);
        L.page_think[page] = (uint8_t) incoming_think;
        sh->copy = 0;
        const uint64_t cur = L.res[page];
        if (cur) {
            atomicAdd((unsigned long long*) &L.stats[kStHits], 1ull);
            const int32_t slot = L.hot_ctrl.slot_of[page];
            if (slot >= 0) {  // a hot hit is an LRU hit; a protected page is never demoted by a reuse
                L.hot_ctrl.tick[slot] = now;
                if (!incoming_think) L.hot_ctrl.think[slot] = 0;
            }
            sh->dst = cur;
            if (out_ptr) *out_ptr = cur;
            return;
        }
        int32_t victim = -1;
        int victim_think = 0;
        const int slot = hot_take(L.hot_ctrl, page, incoming_think, now, mode, &victim, &victim_think);
        if (slot >= 0) {
            if (victim >= 0) {
                atomicAdd((unsigned long long*) &L.stats[kStEvictions], 1ull);
                if (victim_think) atomicAdd((unsigned long long*) &L.stats[kStThinkEvictions], 1ull);
                L.res[victim] = 0;
            }
            atomicAdd((unsigned long long*) &L.stats[kStHotClaims], 1ull);
            sh->dst = (uint64_t) (L.hot + (int64_t) slot * L.page_bytes);
            L.res[page] = sh->dst;
        } else {
            atomicAdd((unsigned long long*) &L.stats[kStScratchMisses], 1ull);
            sh->dst = (uint64_t) (L.scratch + (int64_t) scratch_slot * L.page_bytes);
        }
        atomicAdd((unsigned long long*) &L.stats[kStMisses], 1ull);
        atomicAdd((unsigned long long*) &L.stats[kStBytes], (unsigned long long) L.page_bytes);
        if (out_ptr) *out_ptr = sh->dst;
        sh->copy = 1;
    }
    __syncthreads();
    if (sh->copy) {
        copy_page((uint8_t*) sh->dst, L.host + (int64_t) page * L.page_bytes, L.page_bytes);
        if (threadIdx.x == 0) __threadfence();
    }
    __syncthreads();
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the dispatch table
const KvQuantizer* kv_quantizer(KvFmt fmt) {
    const int i = (int) fmt;
    return (i >= 0 && i < kTableRows) ? &kTable[i] : nullptr;
}
int kv_fmt_rows() { return kTableRows; }
const char* kv_fmt_name(KvFmt fmt) {
    const KvQuantizer* q = kv_quantizer(fmt);
    return q ? q->name : "?";
}
int kv_fmt_block(KvFmt fmt) {
    const KvQuantizer* q = kv_quantizer(fmt);
    return q ? q->block : 0;
}
int kv_fmt_block_bytes(KvFmt fmt) {
    const KvQuantizer* q = kv_quantizer(fmt);
    return q ? q->bytes : 0;
}
bool kv_fmt_ready(KvFmt fmt) {
    const KvQuantizer* q = kv_quantizer(fmt);
    return q && q->block > 0 && q->bytes > 0 && q->k_quantize && q->k_dequantize;
}
void kv_quantize(KvFmt fmt, const float* d_src, uint8_t* d_dst, int64_t n, cudaStream_t s) {
    const KvQuantizer* q = kv_quantizer(fmt);
    if (!q || !kv_fmt_ready(fmt)) throw std::invalid_argument("paged_sparse_kv: format not available");
    if (n <= 0 || (n % q->block) != 0)
        throw std::invalid_argument("paged_sparse_kv: quantize needs a whole number of blocks");
    quantize_at(q, d_src, d_dst, n, s);
}
void kv_dequantize(KvFmt fmt, const uint8_t* d_src, float* d_dst, int64_t n, cudaStream_t s) {
    const KvQuantizer* q = kv_quantizer(fmt);
    if (!q || !kv_fmt_ready(fmt)) throw std::invalid_argument("paged_sparse_kv: format not available");
    if (n <= 0 || (n % q->block) != 0)
        throw std::invalid_argument("paged_sparse_kv: dequantize needs a whole number of blocks");
    dequantize_at(q, d_src, d_dst, n, s);
}

// ------------------------------------------------------------------------------------------------ the geometry
int64_t paged_kv_channels(const PagedKvCfg& c) { return (int64_t) c.n_kv_heads * c.head_dim; }
int64_t paged_kv_page_values(const PagedKvCfg& c) { return paged_kv_channels(c) * c.page_size; }

int64_t paged_kv_page_k_bytes(const PagedKvCfg& c) {
    const int64_t v = paged_kv_page_values(c);
    const int b = kv_fmt_block(c.kv_fmt_k), bb = kv_fmt_block_bytes(c.kv_fmt_k);
    if (b <= 0 || (v % b) != 0) return 0;
    return align_up(v / b * bb);
}
int64_t paged_kv_page_v_bytes(const PagedKvCfg& c) {
    const int64_t v = paged_kv_page_values(c);
    const int b = kv_fmt_block(c.kv_fmt_v), bb = kv_fmt_block_bytes(c.kv_fmt_v);
    if (b <= 0 || (v % b) != 0) return 0;
    return align_up(v / b * bb);
}
int64_t paged_kv_page_bytes(const PagedKvCfg& c) { return paged_kv_page_k_bytes(c) + paged_kv_page_v_bytes(c); }
int paged_kv_pages(const PagedKvCfg& c) { return c.page_size > 0 ? c.max_tokens / c.page_size : 0; }
int paged_kv_sink_pages(const PagedKvCfg& c) {
    const int p = paged_kv_pages(c);
    const int n = c.sink_tokens / (c.page_size > 0 ? c.page_size : 1);
    return n < p ? n : p;
}
int paged_kv_tail_pages(const PagedKvCfg& c) {
    const int p = paged_kv_pages(c);
    const int n = c.local_tail_tokens / (c.page_size > 0 ? c.page_size : 1);
    return n < p ? n : p;
}
int paged_kv_hot_slots(const PagedKvCfg& c) {
    const int64_t pb = paged_kv_page_bytes(c);
    if (pb <= 0) return 0;
    const int64_t n = (int64_t) c.hot_cache_bytes / pb;
    const int p = paged_kv_pages(c);
    return (int) (n < p ? n : p);
}
int paged_kv_max_union(const PagedKvCfg& c) {
    const int rows = c.union_rows > 0 ? (c.union_rows < PAGED_KV_MAX_ROWS ? c.union_rows : PAGED_KV_MAX_ROWS)
                                      : PAGED_KV_MAX_ROWS;
    const int64_t n = (int64_t) c.top_k_pages * rows;
    const int p = paged_kv_pages(c);
    return (int) (n < p ? n : p);
}
int paged_kv_scratch_slots(const PagedKvCfg& c) { return paged_kv_max_union(c); }

int64_t paged_kv_host_pool_bytes(const PagedKvCfg& c) {
    return (int64_t) c.n_full_layers * paged_kv_pages(c) * paged_kv_page_bytes(c);
}
int64_t paged_kv_vram_bytes(const PagedKvCfg& c) {
    const int64_t pb = paged_kv_page_bytes(c);
    const int64_t pages = paged_kv_pages(c);
    const int64_t slots = paged_kv_sink_pages(c) + paged_kv_tail_pages(c) + paged_kv_hot_slots(c) +
                          paged_kv_scratch_slots(c);
    // a page: 2 x channels INT8 box codes, the FP32 scale, the fill count, the residency word, the hot slot, the
    // thinking flag and the access mass (2 x channels + 40 bytes, 32-byte aligned)
    const int64_t index = pages * align_up(2 * paged_kv_channels(c) + 40);
    const int64_t hot_tables = (int64_t) paged_kv_hot_slots(c) * (4 + 4 + 1);
    int64_t n = (int64_t) c.n_full_layers * (slots * pb + index + hot_tables + 4 + 4);
    n += (int64_t) PAGED_KV_MAX_ROWS * pages * (int64_t) sizeof(float);   // scores
    n += (int64_t) PAGED_KV_MAX_ROWS * paged_kv_max_union(c) * 4;         // row selections
    n += (int64_t) paged_kv_max_union(c) * (4 + 8) + 4 + 4;               // union ids, pointers, two counts
    n += (int64_t) PAGED_KV_MAX_ROWS * paged_kv_max_union(c);             // the mask
    n += (int64_t) PAGED_KV_MAX_BLOCK * paged_kv_max_union(c) * (4 + 4);  // prefill union + aggregates
    n += (int64_t) sizeof(PagedSelectArgs) + 4 + 8 + 8 + 4 + (int64_t) kStCount * 8;
    return n;
}

// ------------------------------------------------------------------------------------------------ PagedSelect
void paged_select_init(PagedSelect& out, const PagedKvCfg& cfg, int max_rows, cudaStream_t s) {
    paged_select_free(out);
    out.max_rows = std::min(max_rows > 0 ? max_rows : 1, PAGED_KV_MAX_ROWS);
    out.max_selected = paged_kv_max_union(cfg);
    if (out.max_selected <= 0) return;
    CK(cudaMalloc(&out.d_selected, (size_t) out.max_selected * 4));
    CK(cudaMalloc(&out.d_mask, (size_t) out.max_rows * out.max_selected));
    CK(cudaMalloc(&out.d_ptrs, (size_t) out.max_selected * 8));
    CK(cudaMalloc(&out.d_n, 4));
    CK(cudaMemsetAsync(out.d_selected, 0xff, (size_t) out.max_selected * 4, s));
    CK(cudaMemsetAsync(out.d_mask, 0, (size_t) out.max_rows * out.max_selected, s));
    CK(cudaMemsetAsync(out.d_ptrs, 0, (size_t) out.max_selected * 8, s));
    CK(cudaMemsetAsync(out.d_n, 0, 4, s));
}
void paged_select_free(PagedSelect& out) {
    if (out.d_selected) cudaFree(out.d_selected);
    if (out.d_mask) cudaFree(out.d_mask);
    if (out.d_ptrs) cudaFree(out.d_ptrs);
    if (out.d_n) cudaFree(out.d_n);
    out = PagedSelect{};
}

// ------------------------------------------------------------------------------------------------ selection shapes
namespace {

/// The score of a page no row can see: below any real score, and a plain constant because std::numeric_limits is a
/// host-only constexpr on this toolkit.  It is never stored as a selection (k_topk skips it).
__device__ constexpr float kNoScore = -3.0e38f;

/// The device-resident selection state.  Its first PagedSelectArgs bytes are exactly PagedSelectArgs, so a caller that
/// keeps one PagedSelectArgs at a fixed device address writes only those and never touches the rest.  The rest is bound
/// once per output buffer, and every value in it is constant for a given (store, PagedSelect) pair - which is what
/// lets the whole selection path be captured in a CUDA graph with no host read and no reallocation.
struct DSelect {
    const float* q;  // ---- the caller's four values (PagedSelectArgs)
    int seq_len;
    int m;
    int top_k;
    int include_tiers;   // MR-7c P5: sink + local tail are always in the union (mandatory context)
    // ---- bound layout
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    int page_size;
    int pages;
    int channels;
    int max_union;
    int mask_rows;
    int mask_stride;
    int sink_pages;     // MR-7c P5: the resident tiers an `include_tiers` selection always keeps
    int tail_pages;
    float* d_scores;     // [PAGED_KV_MAX_ROWS][pages]
    int32_t* d_row_sel;  // [rows][max_union]
    int32_t* d_union;    // [max_union]
    uint8_t* d_mask;     // [mask_rows][mask_stride]
    uint64_t* d_ptrs;    // [max_union]
    int32_t* d_n;        // [1]
};

static_assert(offsetof(DSelect, n_q_heads) == sizeof(PagedSelectArgs),
              "PagedSelectArgs must be the exact prefix of DSelect");

__device__ __forceinline__ int d_pages_used(const DSelect* d) {
    if (d->seq_len <= 0) return 0;
    const int n = (d->seq_len + d->page_size - 1) / d->page_size;
    return n < d->pages ? n : d->pages;
}
__device__ __forceinline__ int d_row_k(const DSelect* d) {
    int k = d->top_k < d->pages ? d->top_k : d->pages;
    if (k > d->max_union) k = d->max_union;
    return k < 0 ? 0 : k;
}

/// One block a row.  Quest's estimator, in the form that actually separates pages: the page's *centroid* dot the query,
/// summed over channels from the INT8 box's midpoint and scaled by the page's token count.  Using the box's extreme
/// corners instead (max(q*lo, q*hi) a channel) is a valid upper bound of one key, but for a background page it is
/// dominated by the box's width rather than by its alignment - measured on this suite it ranked isotropic background
/// above the planted needles by 2x.  The midpoint is the page-mean term Quest ranks on, and the box remains the true
/// bound of the page's keys (`index_codes` exposes it for pruning).
__global__ void k_score(const DSelect* d, const int8_t* lo, const int8_t* hi, const float* scale,
                        const int32_t* filled) {
    const int row = blockIdx.x;
    if (row >= d->m) return;
    __shared__ float s[256];
    const float* qrow = d->q + (int64_t) row * d->n_q_heads * d->head_dim;
    const int used = d_pages_used(d);
    for (int p = 0; p < d->pages; ++p) {
        float acc = kNoScore;
        if (p < used && filled[p] > 0) {
            const float sp = scale[p] * 0.5f;   // the box's half-width is the code's unit; the midpoint is (lo+hi)/2
            const float np = (float) filled[p];  // a page's score is the sum over its tokens, so a partial page counts less
            const int64_t base = (int64_t) p * d->channels;
            float a = 0.0f;
            for (int64_t c = threadIdx.x; c < d->channels; c += blockDim.x) {
                const int64_t kv_head = c / d->head_dim;
                const int64_t dim = c % d->head_dim;
                const int64_t qh = kv_head * d->n_q_heads / d->n_kv_heads;
                const float qc = qrow[qh * d->head_dim + dim];
                const float center = (float) ((int) lo[base + c] + (int) hi[base + c]) * sp;
                a += qc * center;
            }
            s[threadIdx.x] = a;
            __syncthreads();
            for (int st = (int) blockDim.x / 2; st > 0; st >>= 1) {
                if ((int) threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
                __syncthreads();
            }
            acc = s[0] * np;
            __syncthreads();
        }
        if (threadIdx.x == 0) d->d_scores[(int64_t) row * d->pages + p] = acc;
    }
}

/// One thread a row: its top-k, descending score, ties by lower page id, so selection is deterministic.
__global__ void k_topk(const DSelect* d) {
    const int row = blockIdx.x;
    if (row >= d->m) return;
    const int k = d_row_k(d);
    int32_t* sel = d->d_row_sel + (int64_t) row * d->max_union;
    const float* sc = d->d_scores + (int64_t) row * d->pages;
    int n = 0;
    for (int p = 0; p < d->pages; ++p) {
        const float v = sc[p];
        if (v == kNoScore) continue;
        int at = n;
        while (at > 0 && sc[sel[at - 1]] < v) --at;  // page ids ascend, so a tie keeps the earlier one
        if (at >= k) continue;
        for (int j = (n < k ? n : k - 1); j > at; --j) sel[j] = sel[j - 1];
        sel[at] = p;
        if (n < k) ++n;
    }
    for (int j = n; j < k; ++j) sel[j] = -1;
}

/// One thread: the rows' union ascending (rows * k entries at most) and each row's mask over it.  The mask is built by
/// exact membership of that row's own top-k, so a row's set under M > 1 is the same set it gets alone at M = 1.
///
/// `include_tiers` (MR-7c P5) adds the store's always-resident pages - the sink and the current local tail - before any
/// ranked page, whatever their score, and marks them for every active row.  They are mandatory context, not candidates:
/// a caller that attends only to the union must see the whole local window or its attention is not the model's.  The
/// union stays within `max_union` (the tiers are inserted first, so a capped union drops the lowest-ranked pages).
__global__ void k_union(const DSelect* d) {
    if (blockIdx.x || threadIdx.x) return;
    const int k = d_row_k(d);
    int n = 0;
    int32_t* u = d->d_union;
    const int used = d_pages_used(d);
    const int tail_start = used > d->tail_pages ? used - d->tail_pages : 0;
    auto insert = [&](int32_t p) {
        int at = 0;
        while (at < n && u[at] < p) ++at;
        if (at < n && u[at] == p) return;
        if (n >= d->max_union) return;
        for (int t = n; t > at; --t) u[t] = u[t - 1];
        u[at] = p;
        ++n;
    };
    if (d->include_tiers) {
        for (int p = 0; p < d->sink_pages && p < used; ++p) insert(p);
        for (int p = tail_start; p < used; ++p) insert(p);
    }
    for (int r = 0; r < d->m; ++r) {
        const int32_t* sel = d->d_row_sel + (int64_t) r * d->max_union;
        for (int j = 0; j < k; ++j) {
            const int32_t p = sel[j];
            if (p < 0) continue;
            insert(p);
        }
    }
    if (d->d_mask) {
        for (int r = 0; r < d->mask_rows; ++r) {
            const int32_t* sel = d->d_row_sel + (int64_t) r * d->max_union;
            const int active = r < d->m;
            for (int j = 0; j < d->mask_stride; ++j) {
                uint8_t m = 0;
                if (active && j < n) {
                    for (int t = 0; t < k; ++t) m |= (uint8_t) (sel[t] == u[j]);
                    if (d->include_tiers) {
                        const int32_t p = u[j];
                        if (p < d->sink_pages || (p >= tail_start && p < used)) m = 1;
                    }
                }
                d->d_mask[(int64_t) r * d->mask_stride + j] = m;
            }
        }
    }
    d->d_n[0] = n;
}

/// One block a union entry: hit (already VRAM) or one UVA copy from the pinned host pool into a hot slot or this entry's
/// scratch slot.  A gather never evicts a resident page - every union entry is needed by this step, and a slot another
/// entry already claimed would hand out another page's bytes.  So the cold pages of one window are gathered once, into
/// whatever hot slots were free, and the overflow goes to the scratch slots.
__global__ void k_gather(const DSelect* d, DLayer L) {
    const int j = blockIdx.x;
    if (j >= d->d_n[0]) return;
    const int32_t page = d->d_union[j];
    if (page < 0) return;
    __shared__ ShLand sh;
    land_page(L, page, j, kClaimEmptyOnly, &sh, d->d_ptrs + j);
}

/// One block a page id: the touch/prefetch form of the same landing.  An explicit prefetch is the caller's decision, so
/// it may take a full cache by LRU - but a thinking-loop page is still the preferred victim, and among protected pages
/// the oldest goes first.
__global__ void k_touch(const int32_t* ids, int n, DLayer L) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const int32_t page = ids[i];
    if (page < 0) return;
    __shared__ ShLand sh;
    land_page(L, page, 0, kClaimPriority, &sh, nullptr);
}

/// One thread a slot: every page of a caller's own list is selected by every active row (the shared-window case).
__global__ void k_mask_all(const DSelect* d) {
    const int n = d->d_n[0];
    const int64_t total = (int64_t) d->mask_rows * d->mask_stride;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) blockDim.x * gridDim.x) {
        const int r = (int) (i / d->mask_stride), j = (int) (i % d->mask_stride);
        d->d_mask[i] = (uint8_t) ((r < d->m && j < n) ? 1 : 0);
    }
}

/// One thread a slot: `ids[i] = first + i`, the contiguous page range a prefill below its sparse threshold attends to.
__global__ void k_page_range(int32_t* ids, int first, int n) {
    const int i = (int) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ids[i] = first + i;
}

/// One thread: the block's row top-k union, ranked by the rows' aggregate score, the top-k of it written out.
__global__ void k_block_rank(const DSelect* d, int32_t* uni, float* agg, int32_t* out) {
    if (blockIdx.x || threadIdx.x) return;
    const int k = d_row_k(d);
    int n = 0;
    for (int r = 0; r < d->m; ++r) {
        const int32_t* sel = d->d_row_sel + (int64_t) r * d->max_union;
        for (int j = 0; j < k; ++j) {
            const int32_t p = sel[j];
            if (p < 0) continue;
            int at = 0;
            while (at < n && uni[at] < p) ++at;
            if (at < n && uni[at] == p) continue;
            for (int t = n; t > at; --t) uni[t] = uni[t - 1];
            uni[at] = p;
            ++n;
        }
    }
    for (int j = 0; j < n; ++j) {  // aggregate over the rows whose score for the page is finite
        float a = 0.0f;
        for (int r = 0; r < d->m; ++r) {
            const float v = d->d_scores[(int64_t) r * d->pages + uni[j]];
            if (v > kNoScore) a += v;
        }
        agg[j] = a;
    }
    const int want = n < k ? n : k;
    for (int i = 0; i < want; ++i) {  // selection sort: descending aggregate, a tie keeps the lower page id
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (agg[j] > agg[best]) best = j;
        }
        if (best != i) {
            const int32_t p = uni[i];
            uni[i] = uni[best];
            uni[best] = p;
            const float a = agg[i];
            agg[i] = agg[best];
            agg[best] = a;
        }
        out[i] = uni[i];
    }
    d->d_n[0] = want;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the store
struct PagedSparseKv::Impl {
    PagedKvCfg c;
    cudaStream_t s = nullptr;

    int pages = 0, channels = 0, page_size = 0;
    int sink_pages = 0, tail_pages = 0, hot_slots = 0, scrub_slots = 0, max_union = 0, block_k = 0;
    int64_t k_bytes = 0, v_bytes = 0, page_bytes = 0, pool_stride = 0;

    // host: the canonical store (pinned, UVA-mapped), the fill mirror, the tail window's owners and the counters
    uint8_t* host_pool = nullptr;
    uint8_t* host_dev = nullptr;
    std::vector<int32_t> h_filled;      // [layers][pages] tokens appended
    std::vector<int32_t> h_tail_owner;  // [layers][tail_pages] page id, -1 empty
    int64_t h_tokens = 0;               // furthest token written, this lap
    int64_t h_gathers = 0, h_laps = 0, h_tail_wraps = 0;

    // device: the VRAM tiers, the index, the residency map and the hot cache
    uint8_t* d_sink = nullptr;
    uint8_t* d_tail = nullptr;
    uint8_t* d_hot = nullptr;
    uint8_t* d_scrub = nullptr;
    int8_t* d_lo = nullptr;
    int8_t* d_hi = nullptr;
    float* d_scale = nullptr;
    float* d_scale_old = nullptr;
    int32_t* d_filled = nullptr;
    uint64_t* d_res = nullptr;  // [layers][pages] the page's VRAM address, 0 cold

    int32_t* d_hot_owner = nullptr;
    uint32_t* d_hot_tick = nullptr;
    uint8_t* d_hot_think = nullptr;
    int32_t* d_hot_lock = nullptr;
    int32_t* d_slot_of = nullptr;
    uint8_t* d_page_think = nullptr;
    int64_t* d_page_mass = nullptr;
    int32_t* d_think = nullptr;
    uint64_t* d_clock = nullptr;
    int64_t* d_stats = nullptr;
    float* d_chunk_max = nullptr;

    float* d_scores = nullptr;
    int32_t* d_row_sel = nullptr;
    int32_t* d_union = nullptr;
    uint8_t* d_mask = nullptr;
    uint64_t* d_ptrs = nullptr;
    int32_t* d_n = nullptr;
    int32_t* d_one = nullptr;
    int32_t* d_block_union = nullptr;
    float* d_block_agg = nullptr;

    DSelect* d_select = nullptr;  // the bound layout + the caller's four values (the graph's fixed address)
    bool bound = false;
    const void* bound_out = nullptr;
    int scores_rows = 0, sel_capacity = 0;

    bool mapped = true;
    Stats st;

    uint8_t* layer_host(int layer) const { return host_pool + (int64_t) layer * pool_stride; }
    uint8_t* layer_host_dev(int layer) const { return host_dev + (int64_t) layer * pool_stride; }

    void ensure_scores(int rows) {
        if (scores_rows >= rows && d_scores) return;
        if (d_scores) cudaFree(d_scores);
        scores_rows = rows > PAGED_KV_MAX_ROWS ? rows : PAGED_KV_MAX_ROWS;
        CK(cudaMalloc((void**) &d_scores, (size_t) scores_rows * pages * sizeof(float)));
        bound = false;
    }
    void ensure_sel(int rows, int cols) {
        const int want = rows * (cols > 0 ? cols : 1);
        if (sel_capacity >= want && d_row_sel) return;
        if (d_row_sel) cudaFree(d_row_sel);
        sel_capacity = want;
        CK(cudaMalloc((void**) &d_row_sel, (size_t) sel_capacity * 4));
        bound = false;
    }

    DLayer layer(int l) {
        DLayer L{};
        L.host = layer_host_dev(l);
        L.hot = hot_slots ? d_hot + (int64_t) l * hot_slots * page_bytes : nullptr;
        L.scratch = scrub_slots ? d_scrub + (int64_t) l * scrub_slots * page_bytes : nullptr;
        L.res = d_res + (int64_t) l * pages;
        L.page_think = d_page_think + (int64_t) l * pages;
        L.page_mass = d_page_mass + (int64_t) l * pages;
        L.d_think = d_think;
        L.clock = d_clock;
        L.stats = d_stats;
        L.page_bytes = page_bytes;
        L.hot_ctrl.owner = hot_slots ? d_hot_owner + (int64_t) l * hot_slots : nullptr;
        L.hot_ctrl.tick = hot_slots ? d_hot_tick + (int64_t) l * hot_slots : nullptr;
        L.hot_ctrl.think = hot_slots ? d_hot_think + (int64_t) l * hot_slots : nullptr;
        L.hot_ctrl.lock = d_hot_lock + l;
        L.hot_ctrl.slot_of = d_slot_of + (int64_t) l * pages;
        L.hot_ctrl.slots = hot_slots;
        return L;
    }

    void bind(const PagedSelect& out, cudaStream_t st) {
        DSelect d{};
        d.n_q_heads = c.n_q_heads;
        d.n_kv_heads = c.n_kv_heads;
        d.head_dim = c.head_dim;
        d.page_size = c.page_size;
        d.pages = pages;
        d.channels = channels;
        d.max_union = out.max_selected;
        d.mask_rows = out.max_rows;
        d.mask_stride = out.max_selected;
        d.sink_pages = sink_pages;
        d.tail_pages = tail_pages;
        d.d_scores = d_scores;
        d.d_row_sel = d_row_sel;
        d.d_union = out.d_selected;
        d.d_mask = out.d_mask;
        d.d_ptrs = out.d_ptrs;
        d.d_n = out.d_n;
        const size_t head = offsetof(DSelect, n_q_heads);
        CK(cudaMemcpyAsync((char*) d_select + head, (const char*) &d + head, sizeof(DSelect) - head,
                           cudaMemcpyHostToDevice, st));
        bound = true;
        bound_out = &out;
    }

    void clear_state(cudaStream_t st) {
        const int64_t idx = (int64_t) c.n_full_layers * pages;
        CK(cudaMemsetAsync(d_lo, 0, (size_t) (idx * channels), st));
        CK(cudaMemsetAsync(d_hi, 0, (size_t) (idx * channels), st));
        CK(cudaMemsetAsync(d_scale, 0, (size_t) (idx * 4), st));
        CK(cudaMemsetAsync(d_scale_old, 0, (size_t) (idx * 4), st));
        CK(cudaMemsetAsync(d_filled, 0, (size_t) (idx * 4), st));
        CK(cudaMemsetAsync(d_res, 0, (size_t) (idx * 8), st));
        CK(cudaMemsetAsync(d_page_think, 0, (size_t) idx, st));
        CK(cudaMemsetAsync(d_page_mass, 0, (size_t) (idx * 8), st));
        CK(cudaMemsetAsync(d_slot_of, 0xff, (size_t) (idx * 4), st));
        if (hot_slots) {
            const int64_t hl = (int64_t) c.n_full_layers * hot_slots;
            CK(cudaMemsetAsync(d_hot_owner, 0xff, (size_t) (hl * 4), st));
            CK(cudaMemsetAsync(d_hot_tick, 0, (size_t) (hl * 4), st));
            CK(cudaMemsetAsync(d_hot_think, 0, (size_t) hl, st));
        }
        h_filled.assign((size_t) idx, 0);
        h_tail_owner.assign((size_t) ((int64_t) c.n_full_layers * tail_pages), -1);
        h_tokens = 0;
    }
};

PagedSparseKv::PagedSparseKv(const PagedKvCfg& cfg, cudaStream_t s) : impl_(new Impl) {
    Impl& m = *impl_;
    m.c = cfg;
    m.s = s;
    if (cfg.n_full_layers <= 0 || cfg.n_kv_heads <= 0 || cfg.n_q_heads <= 0 || cfg.head_dim <= 0 ||
        cfg.page_size <= 0 || cfg.max_tokens < cfg.page_size)
        throw std::invalid_argument("paged_sparse_kv: degenerate geometry");
    if (cfg.n_q_heads < cfg.n_kv_heads || (cfg.n_q_heads % cfg.n_kv_heads) != 0)
        throw std::invalid_argument("paged_sparse_kv: n_q_heads must be a multiple of n_kv_heads");
    if (cfg.sink_tokens < 0 || cfg.local_tail_tokens < 0) throw std::invalid_argument("paged_sparse_kv: negative tier");
    if (cfg.top_k_pages < 1) throw std::invalid_argument("paged_sparse_kv: top_k_pages must be at least 1");
    if (!kv_fmt_ready(cfg.kv_fmt_k) || !kv_fmt_ready(cfg.kv_fmt_v))
        throw std::invalid_argument(std::string("paged_sparse_kv: format not available: ") +
                                    kv_fmt_name(cfg.kv_fmt_k) + "/" + kv_fmt_name(cfg.kv_fmt_v) +
                                    " (kvarn6 is the reserved row)");

    m.channels = (int) paged_kv_channels(cfg);
    m.pages = paged_kv_pages(cfg);
    m.page_size = cfg.page_size;
    if (m.pages < 1) throw std::invalid_argument("paged_sparse_kv: no pages");
    m.k_bytes = paged_kv_page_k_bytes(cfg);
    m.v_bytes = paged_kv_page_v_bytes(cfg);
    if (m.k_bytes <= 0 || m.v_bytes <= 0 || (m.channels % 32) != 0)
        throw std::invalid_argument("paged_sparse_kv: page values must be whole 32-value blocks");
    m.page_bytes = m.k_bytes + m.v_bytes;
    m.pool_stride = (int64_t) m.pages * m.page_bytes;
    m.sink_pages = paged_kv_sink_pages(cfg);
    m.tail_pages = paged_kv_tail_pages(cfg);
    m.hot_slots = paged_kv_hot_slots(cfg);
    m.max_union = paged_kv_max_union(cfg);
    m.scrub_slots = paged_kv_scratch_slots(cfg);
    m.block_k = std::min(cfg.top_k_pages, m.pages);

    int dev = 0;
    CK(cudaGetDevice(&dev));
    int can_map = 0;
    CK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev));
    m.mapped = can_map != 0;

    const int64_t pool = paged_kv_host_pool_bytes(cfg);
    if (m.mapped) {
        CK(cudaHostAlloc((void**) &m.host_pool, (size_t) pool, cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer((void**) &m.host_dev, m.host_pool, 0));
    } else {
        CK(cudaHostAlloc((void**) &m.host_pool, (size_t) pool, cudaHostAllocDefault));
        m.host_dev = m.host_pool;
    }
    std::memset(m.host_pool, 0, (size_t) pool);

    const int L = cfg.n_full_layers;
    const int64_t slots_sink = (int64_t) m.sink_pages * m.page_bytes;
    const int64_t slots_tail = (int64_t) m.tail_pages * m.page_bytes;
    const int64_t slots_hot = (int64_t) m.hot_slots * m.page_bytes;
    const int64_t slots_scrub = (int64_t) m.scrub_slots * m.page_bytes;
    if (slots_sink) CK(cudaMalloc(&m.d_sink, (size_t) (L * slots_sink)));
    if (slots_tail) CK(cudaMalloc(&m.d_tail, (size_t) (L * slots_tail)));
    if (slots_hot) CK(cudaMalloc(&m.d_hot, (size_t) (L * slots_hot)));
    if (slots_scrub) CK(cudaMalloc(&m.d_scrub, (size_t) (L * slots_scrub)));
    if (m.d_sink) CK(cudaMemsetAsync(m.d_sink, 0, (size_t) (L * slots_sink), s));
    if (m.d_tail) CK(cudaMemsetAsync(m.d_tail, 0, (size_t) (L * slots_tail), s));
    if (m.d_hot) CK(cudaMemsetAsync(m.d_hot, 0, (size_t) (L * slots_hot), s));
    if (m.d_scrub) CK(cudaMemsetAsync(m.d_scrub, 0, (size_t) (L * slots_scrub), s));

    const int64_t idx = (int64_t) L * m.pages;
    CK(cudaMalloc((void**) &m.d_lo, (size_t) (idx * m.channels)));
    CK(cudaMalloc((void**) &m.d_hi, (size_t) (idx * m.channels)));
    CK(cudaMalloc((void**) &m.d_scale, (size_t) (idx * 4)));
    CK(cudaMalloc((void**) &m.d_scale_old, (size_t) (idx * 4)));
    CK(cudaMalloc((void**) &m.d_filled, (size_t) (idx * 4)));
    CK(cudaMalloc((void**) &m.d_res, (size_t) (idx * 8)));
    CK(cudaMemsetAsync(m.d_lo, 0, (size_t) (idx * m.channels), s));
    CK(cudaMemsetAsync(m.d_hi, 0, (size_t) (idx * m.channels), s));
    CK(cudaMemsetAsync(m.d_scale, 0, (size_t) (idx * 4), s));
    CK(cudaMemsetAsync(m.d_scale_old, 0, (size_t) (idx * 4), s));
    CK(cudaMemsetAsync(m.d_filled, 0, (size_t) (idx * 4), s));
    CK(cudaMemsetAsync(m.d_res, 0, (size_t) (idx * 8), s));

    CK(cudaMalloc((void**) &m.d_page_think, (size_t) idx));
    CK(cudaMalloc((void**) &m.d_page_mass, (size_t) (idx * 8)));
    CK(cudaMalloc((void**) &m.d_slot_of, (size_t) (idx * 4)));
    CK(cudaMemsetAsync(m.d_page_think, 0, (size_t) idx, s));
    CK(cudaMemsetAsync(m.d_page_mass, 0, (size_t) (idx * 8), s));
    CK(cudaMemsetAsync(m.d_slot_of, 0xff, (size_t) (idx * 4), s));

    if (m.hot_slots) {
        const int64_t hl = (int64_t) L * m.hot_slots;
        CK(cudaMalloc((void**) &m.d_hot_owner, (size_t) (hl * 4)));
        CK(cudaMalloc((void**) &m.d_hot_tick, (size_t) (hl * 4)));
        CK(cudaMalloc((void**) &m.d_hot_think, (size_t) hl));
        CK(cudaMalloc((void**) &m.d_hot_lock, (size_t) (L * 4)));
        CK(cudaMemsetAsync(m.d_hot_owner, 0xff, (size_t) (hl * 4), s));
        CK(cudaMemsetAsync(m.d_hot_tick, 0, (size_t) (hl * 4), s));
        CK(cudaMemsetAsync(m.d_hot_think, 0, (size_t) hl, s));
        CK(cudaMemsetAsync(m.d_hot_lock, 0, (size_t) (L * 4), s));
    } else {
        CK(cudaMalloc((void**) &m.d_hot_lock, (size_t) (L * 4)));
        CK(cudaMemsetAsync(m.d_hot_lock, 0, (size_t) (L * 4), s));
    }

    CK(cudaMalloc((void**) &m.d_think, 4));
    CK(cudaMalloc((void**) &m.d_clock, 8));
    CK(cudaMalloc((void**) &m.d_stats, (size_t) (kStCount * 8)));
    CK(cudaMalloc((void**) &m.d_chunk_max, 4));
    CK(cudaMemsetAsync(m.d_think, 0, 4, s));
    CK(cudaMemsetAsync(m.d_clock, 0, 8, s));
    CK(cudaMemsetAsync(m.d_stats, 0, (size_t) (kStCount * 8), s));
    CK(cudaMemsetAsync(m.d_chunk_max, 0, 4, s));

    CK(cudaMalloc(&m.d_union, (size_t) (m.max_union * 4)));
    CK(cudaMalloc(&m.d_ptrs, (size_t) (m.max_union * 8)));
    CK(cudaMalloc((void**) &m.d_mask, (size_t) (PAGED_KV_MAX_ROWS * m.max_union)));
    CK(cudaMalloc((void**) &m.d_n, 4));
    CK(cudaMalloc((void**) &m.d_one, 4));
    CK(cudaMalloc((void**) &m.d_block_union, (size_t) (PAGED_KV_MAX_BLOCK * m.block_k) * 4));
    CK(cudaMalloc((void**) &m.d_block_agg, (size_t) (PAGED_KV_MAX_BLOCK * m.block_k) * 4));
    CK(cudaMalloc((void**) &m.d_select, sizeof(DSelect)));
    CK(cudaMemsetAsync(m.d_select, 0, sizeof(DSelect), s));
    m.ensure_scores(PAGED_KV_MAX_ROWS);
    m.ensure_sel(PAGED_KV_MAX_ROWS, m.max_union);
    m.h_filled.assign((size_t) idx, 0);
    m.h_tail_owner.assign((size_t) ((int64_t) L * m.tail_pages), -1);
    CK(cudaStreamSynchronize(s));
}

PagedSparseKv::~PagedSparseKv() {
    Impl& m = *impl_;
    if (m.s) cudaStreamSynchronize(m.s);
    if (m.host_pool) cudaFreeHost(m.host_pool);
    for (void* p : {(void*) m.d_sink, (void*) m.d_tail, (void*) m.d_hot, (void*) m.d_scrub, (void*) m.d_lo,
                    (void*) m.d_hi, (void*) m.d_scale, (void*) m.d_scale_old, (void*) m.d_filled, (void*) m.d_res,
                    (void*) m.d_page_think, (void*) m.d_page_mass, (void*) m.d_slot_of, (void*) m.d_hot_owner,
                    (void*) m.d_hot_tick, (void*) m.d_hot_think, (void*) m.d_hot_lock, (void*) m.d_think,
                    (void*) m.d_clock, (void*) m.d_stats, (void*) m.d_chunk_max, (void*) m.d_scores,
                    (void*) m.d_row_sel, (void*) m.d_union, (void*) m.d_ptrs, (void*) m.d_mask, (void*) m.d_n,
                    (void*) m.d_one, (void*) m.d_block_union, (void*) m.d_block_agg, (void*) m.d_select}) {
        if (p) cudaFree(p);
    }
}

const PagedKvCfg& PagedSparseKv::cfg() const { return impl_->c; }
int PagedSparseKv::pages_per_layer() const { return impl_->pages; }
int PagedSparseKv::sink_pages() const { return impl_->sink_pages; }
int PagedSparseKv::tail_pages() const { return impl_->tail_pages; }
int PagedSparseKv::hot_slots() const { return impl_->hot_slots; }
int PagedSparseKv::scratch_slots() const { return impl_->scrub_slots; }
int PagedSparseKv::max_union() const { return impl_->max_union; }
void* PagedSparseKv::host_pool() { return impl_->host_pool; }
const uint8_t* PagedSparseKv::host_page(int layer, int page) const {
    return impl_->layer_host(layer) + (int64_t) page * impl_->page_bytes;
}
int PagedSparseKv::page_filled(int layer, int page) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.c.n_full_layers || page < 0 || page >= m.pages) return 0;
    return m.h_filled[(size_t) ((int64_t) layer * m.pages + page)];
}
int PagedSparseKv::tokens_written() const { return (int) impl_->h_tokens; }

void PagedSparseKv::reset(cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    m.clear_state(st);
    m.st = Stats{};
    m.h_gathers = m.h_laps = m.h_tail_wraps = 0;
    CK(cudaMemsetAsync(m.d_stats, 0, (size_t) (kStCount * 8), st));
    CK(cudaMemsetAsync(m.d_clock, 0, 8, st));
    CK(cudaStreamSynchronize(st));
}

void PagedSparseKv::sync(cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    CK(cudaStreamSynchronize(st));
    int64_t dev[kStCount] = {};
    CK(cudaMemcpy(dev, m.d_stats, sizeof(dev), cudaMemcpyDeviceToHost));
    Stats out;
    out.hits = dev[kStHits];
    out.misses = dev[kStMisses];
    out.hot_claims = dev[kStHotClaims];
    out.scratch_misses = dev[kStScratchMisses];
    out.evictions = dev[kStEvictions];
    out.thinking_evictions = dev[kStThinkEvictions];
    out.bytes_gathered = dev[kStBytes];
    out.gathers = m.h_gathers;
    out.laps = m.h_laps;
    out.tail_wraps = m.h_tail_wraps;
    m.st = out;
}
PagedSparseKv::Stats PagedSparseKv::stats() {
    sync();
    return impl_->st;
}
int64_t PagedSparseKv::tick() {
    // the LRU clock every landing advances: a monotonically growing access counter, useful for ordering two accesses
    uint64_t v = 0;
    CK(cudaMemcpy(&v, impl_->d_clock, 8, cudaMemcpyDeviceToHost));
    return (int64_t) v;
}
bool PagedSparseKv::thinking() {
    int v = 0;
    CK(cudaMemcpy(&v, impl_->d_think, 4, cudaMemcpyDeviceToHost));
    return v != 0;
}

void PagedSparseKv::set_thinking(bool on, cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    const int32_t v = on ? 1 : 0;
    CK(cudaMemcpyAsync(m.d_think, &v, 4, cudaMemcpyHostToDevice, st));
}

uint64_t PagedSparseKv::resident_ptr(int layer, int page) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.c.n_full_layers || page < 0 || page >= m.pages) return 0;
    uint64_t p = 0;
    CK(cudaMemcpy(&p, m.d_res + (int64_t) layer * m.pages + page, 8, cudaMemcpyDeviceToHost));
    return p;
}
bool PagedSparseKv::resident(int layer, int page) { return resident_ptr(layer, page) != 0; }
int PagedSparseKv::hot_owner(int layer, int slot) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.hot_slots || layer < 0 || layer >= m.c.n_full_layers) return -1;
    int32_t v = -1;
    CK(cudaMemcpy(&v, m.d_hot_owner + (int64_t) layer * m.hot_slots + slot, 4, cudaMemcpyDeviceToHost));
    return v;
}
bool PagedSparseKv::hot_slot_thinking(int layer, int slot) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.hot_slots || layer < 0 || layer >= m.c.n_full_layers) return false;
    uint8_t v = 0;
    CK(cudaMemcpy(&v, m.d_hot_think + (int64_t) layer * m.hot_slots + slot, 1, cudaMemcpyDeviceToHost));
    return v != 0;
}
int64_t PagedSparseKv::hot_slot_tick(int layer, int slot) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.hot_slots || layer < 0 || layer >= m.c.n_full_layers) return -1;
    uint32_t v = 0;
    CK(cudaMemcpy(&v, m.d_hot_tick + (int64_t) layer * m.hot_slots + slot, 4, cudaMemcpyDeviceToHost));
    return (int64_t) v;
}
bool PagedSparseKv::page_thinking(int layer, int page) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.c.n_full_layers || page < 0 || page >= m.pages) return false;
    uint8_t v = 0;
    CK(cudaMemcpy(&v, m.d_page_think + (int64_t) layer * m.pages + page, 1, cudaMemcpyDeviceToHost));
    return v != 0;
}
int64_t PagedSparseKv::page_mass(int layer, int page) {
    Impl& m = *impl_;
    if (layer < 0 || layer >= m.c.n_full_layers || page < 0 || page >= m.pages) return 0;
    int64_t v = 0;
    CK(cudaMemcpy(&v, m.d_page_mass + (int64_t) layer * m.pages + page, 8, cudaMemcpyDeviceToHost));
    return v;
}

// ------------------------------------------------------------------------------------------------ append
void PagedSparseKv::append_page(int layer_idx, int page_id, const float* d_k, const float* d_v, int n_tokens,
                                cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers)
        throw std::invalid_argument("paged_sparse_kv: layer out of range");
    if (n_tokens < 0 || n_tokens > m.page_size)
        throw std::invalid_argument("paged_sparse_kv: n_tokens past the page size");
    if (page_id < 0) throw std::invalid_argument("paged_sparse_kv: negative page id");
    if (n_tokens > 0 && (!d_k || !d_v)) throw std::invalid_argument("paged_sparse_kv: null k/v");

    if (page_id >= m.pages) {  // the ring wrapped: the tail slots and the hot cache are another sequence's now
        ++m.h_laps;
        m.clear_state(st);
        page_id %= m.pages;
    }
    if (n_tokens == 0) return;

    const int64_t page_off = (int64_t) layer_idx * m.pages + page_id;
    const int fill = m.h_filled[(size_t) page_off];
    if (fill + n_tokens > m.page_size)
        throw std::invalid_argument("paged_sparse_kv: append past the page's capacity");

    const KvQuantizer* qk = kv_quantizer(m.c.kv_fmt_k);
    const KvQuantizer* qv = kv_quantizer(m.c.kv_fmt_v);
    // Two views of the same pinned page: the kernels write through the *device* alias (cudaHostGetDevicePointer, the
    // only address a kernel may store to), and the host side reads/copies through the host pointer.  Under UVA the two
    // usually coincide, but nothing guarantees it, so the store never mixes them up.
    uint8_t* host = m.layer_host(layer_idx) + (int64_t) page_id * m.page_bytes;
    uint8_t* host_dev = m.layer_host_dev(layer_idx) + (int64_t) page_id * m.page_bytes;
    int8_t* lo = m.d_lo + page_off * m.channels;
    int8_t* hi = m.d_hi + page_off * m.channels;
    float* scale = m.d_scale + page_off;
    float* scale_old = m.d_scale_old + page_off;
    const int64_t nvalues = (int64_t) n_tokens * m.channels;
    const int64_t value_off = (int64_t) fill * m.channels;  // a whole number of blocks: channels % 32 == 0

    // One pass a side: the block quantizer writes straight into the pinned page (device-mapped, so the page never
    // exists in pageable memory), and the box is folded from the exact source values at the page's (grown) scale.
    for (int which = 0; which < 2; ++which) {
        const float* src = which == 0 ? d_k : d_v;
        const KvQuantizer* q = which == 0 ? qk : qv;
        uint8_t* dst = host_dev + (which == 0 ? 0 : m.k_bytes) + (value_off / q->block) * q->bytes;
        k_chunk_max<<<1, 256, 0, st>>>(src, nvalues, m.d_chunk_max);
        k_scale_grow<<<1, 1, 0, st>>>(scale, scale_old, m.d_chunk_max);
        k_box_rescale<<<4, 128, 0, st>>>(lo, hi, m.channels, scale, scale_old);
        // only the K side feeds the box: the index bounds q . k, and a V page is never scored
        if (which == 0)
            k_box_extend<<<(unsigned) m.channels, 128, 0, st>>>(lo, hi, src, n_tokens, m.channels, scale);
        quantize_at(q, src, dst, nvalues, st);
    }

    const int32_t filled_now = fill + n_tokens;
    m.h_filled[(size_t) page_off] = filled_now;
    CK(cudaMemcpyAsync(m.d_filled + page_off, &filled_now, 4, cudaMemcpyHostToDevice, st));

    const int64_t tokens = (int64_t) page_id * m.page_size + filled_now;
    if (tokens > m.h_tokens) m.h_tokens = tokens;
    const int64_t pages_used = (m.h_tokens + m.page_size - 1) / m.page_size;
    int64_t tail_start = pages_used > m.tail_pages ? pages_used - m.tail_pages : 0;
    if (tail_start < m.sink_pages) tail_start = m.sink_pages;

    // promotion: a page is VRAM-resident while it is a sink page or inside the tail window
    uint8_t* slot = nullptr;
    if (page_id < m.sink_pages) {
        slot = m.d_sink + ((int64_t) layer_idx * m.sink_pages + page_id) * m.page_bytes;
    } else if (m.tail_pages > 0 && page_id >= tail_start && page_id < pages_used) {
        const int ts = page_id % m.tail_pages;
        slot = m.d_tail + ((int64_t) layer_idx * m.tail_pages + ts) * m.page_bytes;
        const int32_t prev = m.h_tail_owner[(size_t) ((int64_t) layer_idx * m.tail_pages + ts)];
        if (prev >= 0 && prev != page_id) {  // that slot's owner moved on: its residency is over
            const int64_t off = (int64_t) layer_idx * m.pages + prev;
            CK(cudaMemsetAsync(m.d_res + off, 0, 8, st));
            ++m.h_tail_wraps;
        }
        m.h_tail_owner[(size_t) ((int64_t) layer_idx * m.tail_pages + ts)] = page_id;
    }
    if (slot) {
        CK(cudaMemcpyAsync(slot, host, (size_t) m.page_bytes, cudaMemcpyHostToDevice, st));
        const uint64_t p = (uint64_t) slot;
        CK(cudaMemcpyAsync(m.d_res + page_off, &p, 8, cudaMemcpyHostToDevice, st));
    }

    // demotion: a tail page that left the window (the tiers do not overlap, so a sink page cannot be one)
    if (m.tail_pages > 0) {
        for (int ts = 0; ts < m.tail_pages; ++ts) {
            const size_t at = (size_t) ((int64_t) layer_idx * m.tail_pages + ts);
            const int32_t id = m.h_tail_owner[at];
            if (id < 0) continue;
            if (id >= tail_start && id < pages_used) continue;
            const int64_t off = (int64_t) layer_idx * m.pages + id;
            CK(cudaMemsetAsync(m.d_res + off, 0, 8, st));
            ++m.h_tail_wraps;
            m.h_tail_owner[at] = -1;
        }
    }
}

// ------------------------------------------------------------------------------------------------ touch
void PagedSparseKv::touch_pages(int layer_idx, const int32_t* d_page_ids, int n, cudaStream_t s) {
    Impl& m = *impl_;
    if (n <= 0) return;
    if (!d_page_ids) throw std::invalid_argument("paged_sparse_kv: page ids are null");
    cudaStream_t st = s ? s : m.s;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    k_touch<<<n, 256, 0, st>>>(d_page_ids, n, m.layer(layer_idx));
}
void PagedSparseKv::touch_page(int layer_idx, int page_id, cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (page_id < 0 || page_id >= m.pages) throw std::invalid_argument("paged_sparse_kv: page out of range");
    const int32_t id = page_id;
    CK(cudaMemcpyAsync(m.d_one, &id, 4, cudaMemcpyHostToDevice, st));
    k_touch<<<1, 256, 0, st>>>(m.d_one, 1, m.layer(layer_idx));
    CK(cudaStreamSynchronize(st));
}

// ------------------------------------------------------------------------------------------------ selection
void PagedSparseKv::select_and_gather(int layer_idx, const float* d_q, int seq_len, int M, PagedSelect& out,
                                      cudaStream_t s) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (M < 1 || M > PAGED_KV_MAX_ROWS) throw std::invalid_argument("paged_sparse_kv: M is 1..8");
    if (!d_q) throw std::invalid_argument("paged_sparse_kv: q is null");
    if (out.max_selected <= 0 || !out.d_selected) throw std::invalid_argument("paged_sparse_kv: PagedSelect unset");
    if (!m.mapped) throw std::runtime_error("paged_sparse_kv: this device cannot map host memory (UVA)");
    cudaStream_t st = s ? s : m.s;
    if (seq_len < 0) seq_len = 0;
    if (seq_len > m.pages * m.page_size) seq_len = m.pages * m.page_size;

    m.ensure_scores(PAGED_KV_MAX_ROWS);
    m.ensure_sel(PAGED_KV_MAX_ROWS, out.max_selected);
    if (!m.bound || m.bound_out != &out) m.bind(out, st);

    PagedSelectArgs a{};
    a.q = d_q;
    a.seq_len = seq_len;
    a.m = M;
    a.top_k = std::min(m.c.top_k_pages, m.pages);
    CK(cudaMemcpyAsync(m.d_select, &a, sizeof(a), cudaMemcpyHostToDevice, st));

    const size_t cap = (size_t) out.max_selected;
    CK(cudaMemsetAsync(out.d_selected, 0xff, (size_t) cap * 4, st));
    CK(cudaMemsetAsync(out.d_ptrs, 0, (size_t) cap * 8, st));
    CK(cudaMemsetAsync(out.d_mask, 0, (size_t) out.max_rows * cap, st));
    CK(cudaMemsetAsync(out.d_n, 0, 4, st));

    const DSelect* dd = m.d_select;
    const int8_t* lo = m.d_lo + (int64_t) layer_idx * m.pages * m.channels;
    const int8_t* hi = m.d_hi + (int64_t) layer_idx * m.pages * m.channels;
    const float* scale = m.d_scale + (int64_t) layer_idx * m.pages;
    const int32_t* filled = m.d_filled + (int64_t) layer_idx * m.pages;
    k_score<<<PAGED_KV_MAX_ROWS, 256, 0, st>>>(dd, lo, hi, scale, filled);
    k_topk<<<PAGED_KV_MAX_ROWS, 1, 0, st>>>(dd);
    k_union<<<1, 1, 0, st>>>(dd);
    k_gather<<<(unsigned) out.max_selected, 256, 0, st>>>(dd, m.layer(layer_idx));
    ++m.h_gathers;
}

void PagedSparseKv::select_and_gather_dev(int layer_idx, const PagedSelectArgs* d_args, PagedSelect& out,
                                          cudaStream_t s) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (!d_args) throw std::invalid_argument("paged_sparse_kv: args are null");
    if (out.max_selected <= 0 || !out.d_selected) throw std::invalid_argument("paged_sparse_kv: PagedSelect unset");
    if (!m.mapped) throw std::runtime_error("paged_sparse_kv: this device cannot map host memory (UVA)");
    cudaStream_t st = s ? s : m.s;

    m.ensure_scores(PAGED_KV_MAX_ROWS);
    m.ensure_sel(PAGED_KV_MAX_ROWS, out.max_selected);
    // Graph safety: the layout is bound once per output buffer (warm up outside the capture).  The caller's args are
    // already at a fixed device address, so this path performs no host read and allocates nothing.
    if (!m.bound || m.bound_out != &out) m.bind(out, st);
    CK(cudaMemcpyAsync((char*) m.d_select + offsetof(DSelect, q), d_args, sizeof(PagedSelectArgs),
                       cudaMemcpyDeviceToDevice, st));

    const size_t cap = (size_t) out.max_selected;
    CK(cudaMemsetAsync(out.d_selected, 0xff, (size_t) cap * 4, st));
    CK(cudaMemsetAsync(out.d_ptrs, 0, (size_t) cap * 8, st));
    CK(cudaMemsetAsync(out.d_mask, 0, (size_t) out.max_rows * cap, st));
    CK(cudaMemsetAsync(out.d_n, 0, 4, st));

    const DSelect* dd = m.d_select;
    const int8_t* lo = m.d_lo + (int64_t) layer_idx * m.pages * m.channels;
    const int8_t* hi = m.d_hi + (int64_t) layer_idx * m.pages * m.channels;
    const float* scale = m.d_scale + (int64_t) layer_idx * m.pages;
    const int32_t* filled = m.d_filled + (int64_t) layer_idx * m.pages;
    k_score<<<PAGED_KV_MAX_ROWS, 256, 0, st>>>(dd, lo, hi, scale, filled);
    k_topk<<<PAGED_KV_MAX_ROWS, 1, 0, st>>>(dd);
    k_union<<<1, 1, 0, st>>>(dd);
    k_gather<<<(unsigned) out.max_selected, 256, 0, st>>>(dd, m.layer(layer_idx));
    ++m.h_gathers;
}

// ------------------------------------------------------------------------------------------------ caller page list
int PagedSparseKv::gather_pages(int layer_idx, const int32_t* d_page_ids, int n, PagedSelect& out, cudaStream_t s) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (n < 0) throw std::invalid_argument("paged_sparse_kv: negative page count");
    if (n > 0 && !d_page_ids) throw std::invalid_argument("paged_sparse_kv: page ids are null");
    if (out.max_selected <= 0 || !out.d_selected) throw std::invalid_argument("paged_sparse_kv: PagedSelect unset");
    if (!m.mapped) throw std::runtime_error("paged_sparse_kv: this device cannot map host memory (UVA)");
    cudaStream_t st = s ? s : m.s;
    if (!m.bound || m.bound_out != &out) m.bind(out, st);
    if (n > out.max_selected) n = out.max_selected;
    if (n > 0 && n <= 4096) {   // a block-sparse union is a few hundred pages; sort it so the key order is dense
        std::vector<int32_t> h((size_t) n);
        CK(cudaMemcpyAsync(h.data(), d_page_ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        std::sort(h.begin(), h.end());
        if (n > out.max_selected) n = out.max_selected;
        CK(cudaMemcpyAsync(m.d_union, h.data(), (size_t) n * 4, cudaMemcpyHostToDevice, st));
        d_page_ids = m.d_union;
    }

    const size_t cap = (size_t) out.max_selected;
    CK(cudaMemsetAsync(out.d_selected, 0xff, (size_t) cap * 4, st));
    CK(cudaMemsetAsync(out.d_ptrs, 0, (size_t) cap * 8, st));
    CK(cudaMemsetAsync(out.d_mask, 0, (size_t) out.max_rows * cap, st));
    CK(cudaMemsetAsync(out.d_n, 0, 4, st));
    // the caller's list is its own selection: copy it in (the union kernel is not involved - a page list needs no
    // ranking) and gather each entry; a repeated id gathers the same page again, which is a hit on the second pass.
    if (n > 0) CK(cudaMemcpyAsync(out.d_selected, d_page_ids, (size_t) n * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(out.d_n, &n, 4, cudaMemcpyHostToDevice, st));
    const int64_t cells = (int64_t) out.max_rows * cap;
    k_mask_all<<<(unsigned) std::max<int64_t>(1, std::min<int64_t>((cells + 255) / 256, 1024)), 256, 0, st>>>(m.d_select);
    k_gather<<<(unsigned) (cap > 0 ? cap : 1), 256, 0, st>>>(m.d_select, m.layer(layer_idx));
    int32_t got = 0;
    CK(cudaMemcpyAsync(&got, out.d_n, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    ++m.h_gathers;
    return (int) got;
}

int PagedSparseKv::gather_page_range(int layer_idx, int first, int count, PagedSelect& out, cudaStream_t s) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (first < 0) first = 0;
    if (out.max_selected <= 0 || !out.d_selected) throw std::invalid_argument("paged_sparse_kv: PagedSelect unset");
    if (!m.mapped) throw std::runtime_error("paged_sparse_kv: this device cannot map host memory (UVA)");
    cudaStream_t st = s ? s : m.s;
    if (!m.bound || m.bound_out != &out) m.bind(out, st);
    if (count > out.max_selected) count = out.max_selected;
    if (count > m.pages - first) count = m.pages - first;
    if (count <= 0) return 0;
    const size_t cap = (size_t) out.max_selected;
    CK(cudaMemsetAsync(out.d_ptrs, 0, (size_t) cap * 8, st));
    CK(cudaMemsetAsync(out.d_mask, 0, (size_t) out.max_rows * cap, st));
    k_page_range<<<(unsigned) ((count + 255) / 256), 256, 0, st>>>(out.d_selected, first, count);
    CK(cudaMemcpyAsync(out.d_n, &count, 4, cudaMemcpyHostToDevice, st));
    const int64_t cells = (int64_t) out.max_rows * cap;
    k_mask_all<<<(unsigned) std::max<int64_t>(1, std::min<int64_t>((cells + 255) / 256, 1024)), 256, 0, st>>>(m.d_select);
    k_gather<<<(unsigned) cap, 256, 0, st>>>(m.d_select, m.layer(layer_idx));
    ++m.h_gathers;
    return count;
}

// ------------------------------------------------------------------------------------------------ block prefill hook

int PagedSparseKv::select_pages_for_block(int layer_idx, const float* d_q_block, int n_tokens, int seq_len, int top_k,
                                          int32_t* d_out_ids, cudaStream_t s) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (n_tokens <= 0) return 0;
    if (n_tokens > PAGED_KV_MAX_BLOCK)
        throw std::invalid_argument("paged_sparse_kv: a block of at most PAGED_KV_MAX_BLOCK rows");
    if (!d_q_block) throw std::invalid_argument("paged_sparse_kv: q block is null");
    if (!d_out_ids) throw std::invalid_argument("paged_sparse_kv: output ids are null");
    cudaStream_t st = s ? s : m.s;
    if (seq_len < 0) seq_len = 0;
    if (seq_len > m.pages * m.page_size) seq_len = m.pages * m.page_size;
    int k = std::min(std::min(top_k, m.block_k), m.pages);
    if (k < 1) k = 1;

    m.ensure_scores(n_tokens);
    m.ensure_sel(n_tokens, k);

    DSelect d{};
    d.q = d_q_block;
    d.seq_len = seq_len;
    d.m = n_tokens;
    d.top_k = k;
    d.n_q_heads = m.c.n_q_heads;
    d.n_kv_heads = m.c.n_kv_heads;
    d.head_dim = m.c.head_dim;
    d.page_size = m.c.page_size;
    d.pages = m.pages;
    d.channels = m.channels;
    d.max_union = k;
    d.mask_rows = 0;
    d.mask_stride = 0;
    d.d_scores = m.d_scores;
    d.d_row_sel = m.d_row_sel;
    d.d_union = m.d_union;
    d.d_mask = nullptr;
    d.d_ptrs = nullptr;
    d.d_n = m.d_n;
    CK(cudaMemcpyAsync(m.d_select, &d, sizeof(d), cudaMemcpyHostToDevice, st));

    const DSelect* dd = m.d_select;
    const int8_t* lo = m.d_lo + (int64_t) layer_idx * m.pages * m.channels;
    const int8_t* hi = m.d_hi + (int64_t) layer_idx * m.pages * m.channels;
    const float* scale = m.d_scale + (int64_t) layer_idx * m.pages;
    const int32_t* filled = m.d_filled + (int64_t) layer_idx * m.pages;
    k_score<<<(unsigned) n_tokens, 256, 0, st>>>(dd, lo, hi, scale, filled);
    k_topk<<<(unsigned) n_tokens, 1, 0, st>>>(dd);
    k_block_rank<<<1, 1, 0, st>>>(dd, m.d_block_union, m.d_block_agg, d_out_ids);
    int32_t n = 0;
    CK(cudaMemcpyAsync(&n, m.d_n, 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    m.bound = false;  // the next select_and_gather rebinds (the layout now names a different row buffer)
    return (int) n;
}

void PagedSparseKv::index_codes(int layer_idx, int page_id, int8_t* lo, int8_t* hi, float* scale,
                                int64_t max_channels) {
    Impl& m = *impl_;
    if (layer_idx < 0 || layer_idx >= m.c.n_full_layers) throw std::invalid_argument("paged_sparse_kv: layer");
    if (page_id < 0 || page_id >= m.pages) throw std::invalid_argument("paged_sparse_kv: page out of range");
    const int64_t n = std::min<int64_t>(max_channels, m.channels);
    const int64_t off = ((int64_t) layer_idx * m.pages + page_id) * m.channels;
    if (n > 0) {
        if (lo) CK(cudaMemcpy(lo, m.d_lo + off, (size_t) n, cudaMemcpyDeviceToHost));
        if (hi) CK(cudaMemcpy(hi, m.d_hi + off, (size_t) n, cudaMemcpyDeviceToHost));
    }
    if (scale) CK(cudaMemcpy(scale, m.d_scale + ((int64_t) layer_idx * m.pages + page_id), 4, cudaMemcpyDeviceToHost));
}

void PagedSparseKv::dequant_page(uint64_t page_ptr, float* d_k, float* d_v, int64_t n_values, cudaStream_t s) {
    Impl& m = *impl_;
    cudaStream_t st = s ? s : m.s;
    const KvQuantizer* qk = kv_quantizer(m.c.kv_fmt_k);
    const KvQuantizer* qv = kv_quantizer(m.c.kv_fmt_v);
    if (n_values <= 0 || n_values > paged_kv_page_values(m.c))
        throw std::invalid_argument("paged_sparse_kv: bad value count for a page");
    dequantize_at(qk, (const uint8_t*) page_ptr, d_k, n_values, st);
    dequantize_at(qv, (const uint8_t*) (page_ptr + (uint64_t) m.k_bytes), d_v, n_values, st);
}

}  // namespace slender::memory

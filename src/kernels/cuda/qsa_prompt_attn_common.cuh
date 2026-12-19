// src/kernels/cuda/qsa_prompt_attn_common.cuh - shared constants, helpers & internal dispatch for qsa_prompt_attn TUs.
#pragma once
// src/kernels/cuda/qsa_prompt_attn.cu - see include/slender/kernels/qsa_prompt_attn.hpp.
#include "slender/core/emulate.hpp"
#include "slender/core/sm120_series.hpp"
#include "slender/core/defaults_026.hpp"
#include "slender/core/sm75_series.hpp"
#include "slender/core/tc_sm75.hpp"
#include "slender/core/geometry.hpp"
#include "slender/core/gfx12_platform_defaults.hpp"
#include <cstdlib>
#include <cstring>
#include "slender/kernels/qsa_prompt_attn.hpp"
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/hip_qsa_attn.hpp"
#elif !defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
#include "slender/kernels/qsa_prompt_attn_nvfp4.hpp"
#endif
#include "slender/kernels/gfx_arch.hpp"
#include "slender/kernels/kv_q8.hpp"
#include "slender/kernels/kv_q4.hpp"
#include "slender/kernels/kv_nvfp4.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

#include <atomic>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace slender::kernels {
namespace {

constexpr int HD = 256;           // head_dim
static_assert(HD == slender::core::kCompiledGeometry.head_dim &&
              HD == slender::core::kQwen435BGeometry.head_dim,
              "qsa_prompt_attn is compiled for head_dim == 256");
static_assert(slender::core::kCompiledGeometry.n_head / slender::core::kCompiledGeometry.n_head_kv == 12 &&
              slender::core::kQwen435BGeometry.n_head / slender::core::kQwen435BGeometry.n_head_kv == 8,
              "qsa_prompt_attn instantiates G = 12 (Flash-Next) and G = 8 (Qwen4-35B-A3B)");

inline int prompt_attn_group_size(const QsaShapes& s) {
    if (s.n_head_kv <= 0 || s.n_head % s.n_head_kv != 0) return 0;
    const int64_t g = s.n_head / s.n_head_kv;
    return (g == 12 || g == 8) ? (int) g : 0;
}
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define SLENDER_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define SLENDER_PA_SM80 1
#else
#define SLENDER_PA_SM80 0
#endif

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !SLENDER_PA_SM80 && (defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !SLENDER_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
// KV_MODE 5 (NVFP4 K and V, `--kv nvfp4`): 2 * E2M1 in {-12..12} is 0-ULP exact in int8_t with scale 0.5 * ue4m3(d[b])
// per 16-element micro-block (NG = 16, KPG = 1, GPW = 4, JPG = 2); unrotated (unlocks fused gated prefill).
template <int KV_MODE, bool PF = false>
struct Smem {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4 || KV_MODE == 5, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4 || KV_MODE == 5) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 5 ? HD / QK_NVFP4 : (KV_MODE == 4 ? HD / QK4_0 : 4);
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<KV_MODE == 1 && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

__device__ __forceinline__ uint16_t gate_f16(float a, float g) {
    return __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-g)))));
}

#if !defined(__HIPCC__)
__device__ __forceinline__ uint32_t pa_smem_addr(const void* p) {
#if SLENDER_PA_SM80
    return (uint32_t) __cvta_generic_to_shared(p);
#else
    (void) p;
    return 0u;
#endif
}

__device__ __forceinline__ void pa_cp_async16_pred(void* smem, const void* gmem, bool valid) {
#if SLENDER_PA_SM80
    const uint32_t sa = (uint32_t) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
#else
    (void) smem; (void) gmem; (void) valid;
#endif
}

__device__ __forceinline__ void pa_cp_async_commit() {
#if SLENDER_PA_SM80
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void pa_cp_async_wait() {
#if SLENDER_PA_SM80
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void pa_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if SLENDER_PA_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void) addr;
    r0 = r1 = r2 = r3 = 0u;
    __trap();
#endif
}

__device__ __forceinline__ void pa_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if SLENDER_PA_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    (void) addr;
    r0 = r1 = r2 = r3 = 0u;
    __trap();
#endif
}

__device__ __forceinline__ int pa_lower_bound_ids(const int32_t* __restrict__ ids, int n, int target) {
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (__ldg(ids + mid) < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// Per-device L2 cache size & reusable L2-stripe accumulator scratch (<= 8.06 MiB for Q_SUPER=1024, G=8).
inline int pa_device_l2_bytes(int dev) {
    static int cached[64] = {};
    if (dev < 0 || dev >= 64) return 32 << 20;
    if (cached[dev] == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            cudaGetLastError();
            l2 = 32 << 20;
        }
        cached[dev] = l2;
    }
    return cached[dev];
}

// Compute L2-swizzled KV-stripe width in cells so 1 KV head's K+V stripe stays inside ~62.5% of L2
// (20 MiB on 5060 Ti 32 MiB L2 -> 20,480 FP16 cells / 72,704 NVFP4 cells;
//  32 MiB on 4070 Ti 48 MiB L2 -> 32,768 FP16 cells / 114,688 NVFP4 cells).
inline int pa_l2_stripe_cells(int dev, int bytes_per_cell) {
    const int64_t l2 = (int64_t) pa_device_l2_bytes(dev);
    int64_t target_bytes = (l2 * 5LL) / 8LL;
    if (l2 >= (44LL << 20) && target_bytes < (32LL << 20)) target_bytes = 32LL << 20;
    if (target_bytes < (16LL << 20)) target_bytes = 16LL << 20;
    if (target_bytes > (32LL << 20)) target_bytes = 32LL << 20;
    int cells = (int) (target_bytes / (int64_t) bytes_per_cell);
    cells &= ~255;
    if (cells < 8192) cells = 8192;
    return cells;
}

struct PaStripeScratch {
    float* acc = nullptr;    // [Q_SUPER * 8 * 256] = 8.0 MiB
    float2* ml = nullptr;    // [Q_SUPER * 8]       = 64 KiB
    int q_cap = 0;
};

inline bool pa_get_stripe_scratch(int dev, int need_q, PaStripeScratch& out) {
    static PaStripeScratch pool[64];
    if (dev < 0 || dev >= 64) return false;
    PaStripeScratch& s = pool[dev];
    if (s.q_cap >= need_q && s.acc != nullptr && s.ml != nullptr) {
        out = s;
        return true;
    }
    const int alloc_q = need_q > 1024 ? need_q : 1024;
    const size_t acc_bytes = (size_t) alloc_q * 8u * (size_t) HD * sizeof(float);
    const size_t ml_bytes = (size_t) alloc_q * 8u * sizeof(float2);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < acc_bytes + ml_bytes + (48ull << 20)) {
        cudaGetLastError();
        return false;
    }
    float* new_acc = nullptr;
    float2* new_ml = nullptr;
    if (cudaMalloc(&new_acc, acc_bytes) != cudaSuccess || cudaMalloc(&new_ml, ml_bytes) != cudaSuccess) {
        cudaGetLastError();
        if (new_acc) cudaFree(new_acc);
        if (new_ml) cudaFree(new_ml);
        return false;
    }
    if (s.acc) cudaFree(s.acc);
    if (s.ml) cudaFree(s.ml);
    s.acc = new_acc;
    s.ml = new_ml;
    s.q_cap = alloc_q;
    out = s;
    return true;
}
#endif

}  // namespace

namespace qsa_pa_detail {
#if !defined(__HIPCC__)
bool launch_fp16_dispatch(int g, int kv_mode, bool pf, bool gate, const float* q, const QsaAttnPools& pools,
                          const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                          float* attn, int64_t n_q, cudaStream_t st,
                          const float* qf, uint16_t* o16, int64_t ld16);
bool launch_v70_dispatch(int g, int kv_mode, const float* q, const QsaAttnPools& pools,
                         const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                         float* attn, int64_t n_q, cudaStream_t st);
bool launch_i8_dispatch(int g, bool gate, bool use_imma, const float* q, const QsaAttnPools& pools,
                        const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                        float* attn, int64_t n_q, cudaStream_t st,
                        const float* qf, uint16_t* o16, int64_t ld16);
bool decode_attn_split_dispatch(int g, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                uint64_t scratch_floats, float* attn, int64_t n_q, int dev, int sms,
                                cudaStream_t st);
#endif
}  // namespace qsa_pa_detail
}  // namespace slender::kernels

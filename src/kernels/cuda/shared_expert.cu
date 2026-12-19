// src/kernels/cuda/shared_expert.cu - P2.S2: the shared expert.
//
// `ref/moe.py::shared_expert`, transcribed:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU GOES ON GATE, not on up
//     h = h @ down_shexp.T                                (nt, n_embd)
//     g = sigmoid(x @ gate_inp_shexp)                     (nt,) ONE SCALAR PER TOKEN
//     return h * g[:, None]
//
// TWO THINGS HERE WERE BELIEVED WRONG FOR MANY ROUNDS and `docs/semantics.md` records both.  SILU GOES ON THE
// GATE TENSOR: the opposite reading is plausible, produces the right shapes, and is wrong.  And
// `ffn_gate_inp_shexp` is `(n_embd,)` whose output is "one value per token" - a SCALAR gate obtained by dotting
// that vector with the hidden state, NOT a per-expert gate and NOT a per-dimension elementwise one.  Both were
// live readings of the same shapes until the source comment settled them.
//
// The result is ADDED to the routed output - not router-weighted, not renormalised against it.
//
// The legacy canonical projections use their explicit Q8_0/Q8_K activation images. The optional native
// BF16 path affects only the scalar gate: it reads the original F32 input and uses pinned CUDA MMVF plus
// an FP32 sigmoid. Native projection overrides independently select CUDA Q8_1 MMVQ and FP32 SwiGLU.
#include "slender/kernels/shared_expert.hpp"
#include "slender/kernels/fuse_decode.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/bf16_bits.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/s2_gemv_q8.hpp"
#include "slender/kernels/s_gemv.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include "exl3_sh9.cuh"
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
#include "slender/kernels/q8_1_finite.hpp"
#endif
#if defined(SLENDER_HAVE_LORA)
#include "slender/kernels/lora.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace slender::kernels {
namespace {

constexpr int THREADS = 128;
bool native_bf16 = false;

// `f32_to_f16` used to live here as a private copy.  Round 198 found it - and the identical one in
// `quantize_act.cu` - returning a NaN for every FINITE value that overflows fp16 (1e30, 65536, 1e45) instead
// of saturating to inf, because `exp >= 31` conflates an f32 inf/NaN with an out-of-range finite exponent.
// This file's fixture is all O(1), so it could not see it.  The conversion now lives in one place, with the
// regimes spelled out.

// silu(x) = x / (1 + exp(-x)), written as `ref/moe.py` writes it, in DOUBLE then cast - the reference works in
// float64 and a float32 exp differs in the last bits.  The multiplication by `up` is the reference's order.
__global__ void swiglu_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                              float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double x = (double) gate[i];
    out[i] = (float) (x / (1.0 + exp(-x))) * up[i];
}

__global__ void native_swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Pinned CUDA unary.cuh op_silu, then unary_gated_op_kernel's multiply.
    // Explicit intrinsics reproduce its --use_fast_math operations without
    // changing compilation of the default legacy arithmetic in this file.
    out[i] = __fdividef(gate[i], 1.0f + __expf(-gate[i])) * up[i];
}


__global__ void to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f16_from_f32(in[i]);
}

// The per-token scalar gate: sigmoid(dot(x, w)) with w = `ffn_gate_inp_shexp` (n_embd,).
//
// **ONE THREAD WAS THE LARGEST SINGLE KERNEL IN THE MODEL, AND THE COMMENT DEFENDING IT SAID WHY IT SHOULD
// NOT BE.**  It read: "n_embd is 2560, so this is a short serial loop and the parallelism is elsewhere."
// 2560 iterations is not short when each one is a DOUBLE multiply-add.  This card's double rate is **1/64** of
// its float rate, so the loop is a 2560-long dependency chain through a 1/64-rate unit - tens of microseconds
// from the chain alone, before counting 2560 sequential global loads issued by one thread with no coalescing.
//
// MEASURED, and this is what the number looks like from outside: `shared_expert` is **0.2374 ms of a
// 0.8883 ms block - 26.7% of the whole block, 11.4 ms per token** - for three projections that read 5.5 MB and
// whose memory floor is 0.009 ms.  It is seven kernels, and six of them are GEMVs or elementwise passes over
// 640-2560 elements.  This is the one that cannot be explained by bandwidth.
//
// THE DOUBLE ACCUMULATOR IS KEPT.  `ref/gr.py` reduces in float64 and `block_sum` in `gr.cu` exists for the
// same reason - the summation order of a tree is not the reference's, so the defence is enough precision that
// the order stops mattering.  What changes is the CHAIN: ten terms per thread instead of 2560, then a
// tree-reduce.  Through a sigmoid, a 1e-16 relative difference in the dot is not a difference.
//
// **BOTH OPERANDS ARE BF16, AND THAT IS THE REFERENCE'S CONTRACT, NOT A STORAGE DETAIL.**  `gate_inp_shexp` is a
// BF16 weight, so ggml converts the activation to its `vec_dot_type` - BF16 - exactly as it does for the router
// (`docs/activation-contract.md`).  This kernel used to take `const float* w` while the LOADER had already
// re-rounded the tensor to 2 B/elem, so it read 2560 floats out of a 5120-byte buffer: 5120 B past the end of
// the tensor, inside the 4.5 GiB arena, where nothing faults.  The dot came out astronomically large, sigmoid
// saturated to 1.0, and `scale_kernel` multiplied the shared expert's output by it - which is why the FIRST
// symptom was 2560 non-finite outputs rather than a wrong scalar.
//
// A wrong scalar here is the quiet failure mode: sigmoid bounds the damage to [0,1], so a gate that should be
// 0.5 and reads 1.0 scales the shared expert by 2x and produces perfectly finite, perfectly plausible logits.
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__global__ void scalar_gate_kernel(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ w_bf16,
                                   float* __restrict__ out, int n_embd) {
    __shared__ double scratch[8];   // 8 warps: the launch is <<<1, 256>>>
    double acc = 0.0;
    for (int i = threadIdx.x; i < n_embd; i += blockDim.x)
        acc += (double) f32_from_bf16(x_bf16[i]) * (double) f32_from_bf16(w_bf16[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    acc = warp_sum_d(acc);
    if (lane == 0) scratch[warp] = acc;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    if (warp == 0) {
        acc = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
        acc = warp_sum_d(acc);
        if (threadIdx.x == 0) out[0] = (float) (1.0 / (1.0 + exp(-acc)));
    }
}

__global__ void scale_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] *= g[0];
}

__global__ void native_scalar_sigmoid_kernel(float* gate) {
    // Match the single-token CUDA sigmoid's FP32 fast-math operations without changing legacy kernels'
    // compilation flags. The dot product was already reduced by the pinned native MMVF implementation.
    gate[0] = __fdividef(1.0f, 1.0f + __expf(-gate[0]));
}
__global__ void native_scalar_sigmoid_multi_kernel(float* gate) {   // thread t = token t, same expression
    gate[threadIdx.x] = __fdividef(1.0f, 1.0f + __expf(-gate[threadIdx.x]));
}

/// The MoE block's final combination.  See the header for the two readings it exists to pin.
__global__ void moe_combine_kernel(const float* __restrict__ parts, const float* __restrict__ weights,
                                   const float* __restrict__ shared, float* __restrict__ y, int n_embd,
                                   int k, int has_shared) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_embd) return;
    // Accumulate in DOUBLE, in the reference's own order (`for i in range(k): out[t] += w[t,i] * g[0]`).
    // f32 would be defensible for ten terms, but the reference is float64 and this is one line.
    double acc = 0.0;
    for (int e = 0; e < k; ++e) acc += (double) weights[e] * (double) parts[(size_t) e * n_embd + j];
    // The SHARED output is added PLAIN - not router-weighted, not renormalised against the routed sum.
    if (has_shared) acc += (double) shared[j];
    y[j] = (float) acc;
}

}  // namespace

void shared_expert_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool shared_expert_native_bf16_enabled() { return native_bf16; }

namespace {
__global__ void scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[(size_t) t * n + i] *= g[t];
}

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

__global__ void sigmoid_scale_rows_vec4_kernel(float4* __restrict__ out4, const float* __restrict__ g, int n4) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-__ldg(g + t)));
        float4 v = out4[(size_t) t * n4 + i];
        v.x *= gt;
        v.y *= gt;
        v.z *= gt;
        v.w *= gt;
        out4[(size_t) t * n4 + i] = v;
    }
}

void launch_sigmoid_scale_rows(float* out, const float* g, int n_embd, int n_tok, cudaStream_t cs) {
    if ((n_embd & 3) == 0 && ((uintptr_t) out & 15u) == 0) {
        const int n4 = n_embd >> 2;
        sigmoid_scale_rows_vec4_kernel<<<dim3((unsigned) ((n4 + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(out), g, n4);
    } else {
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, n_embd);
    }
}

bool fused_swiglu_q81_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_FUSED_SWIGLU_Q81");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
namespace detail_hip_sh_inline {

struct HipShQ80Block {
    half d;
    int8_t qs[32];
};
static_assert(sizeof(HipShQ80Block) == 34, "HipShQ80Block must be 34 bytes");

struct HipShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(HipShQ81Block) == 36, "HipShQ81Block must be 36 bytes");

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define SLENDER_HIP_SH_DPP 1
#else
#define SLENDER_HIP_SH_DPP 0
#endif

__device__ __forceinline__ int sh_hip_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
       defined(__gfx1035__) || defined(__gfx1036__)) && \
    __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

template <int O>
__device__ __forceinline__ float sh_dpp_xor_f32(float v) {
#if SLENDER_HIP_SH_DPP
    const int bits = __float_as_int(v);
    int out = 0;
    if constexpr (O == 1) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    } else if constexpr (O == 2) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    } else if constexpr (O == 4) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    } else if constexpr (O == 8) {
        out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    } else if constexpr (O == 16) {
        out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    }
    return __int_as_float(out);
#else
    return __shfl_xor(v, O, 32);
#endif
}

__device__ __forceinline__ uint32_t sh_dpp_quad0_u32(uint32_t bits) {
#if SLENDER_HIP_SH_DPP
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x000, 0xf, 0xf, true));
#else
    const int lane = static_cast<int>(threadIdx.x) & 31;
    return static_cast<uint32_t>(__shfl(static_cast<int>(bits), lane & ~3, 32));
#endif
}

__device__ __forceinline__ uint32_t sh_dpp_row_shl1_u32(uint32_t bits) {
#if SLENDER_HIP_SH_DPP
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(bits), 0x101, 0xf, 0xf, true));
#else
    return static_cast<uint32_t>(__shfl_down(static_cast<int>(bits), 1, 32));
#endif
}

__device__ __forceinline__ float sh_wave32_sum(float v) {
    v += sh_dpp_xor_f32<16>(v);
    v += sh_dpp_xor_f32<8>(v);
    v += sh_dpp_xor_f32<4>(v);
    v += sh_dpp_xor_f32<2>(v);
    v += sh_dpp_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ void sh_q8_1_quant_store(float xi, HipShQ81Block* __restrict__ dst, int lane) {
    float amax = fabsf(xi);
    float sum = xi;
    amax = fmaxf(amax, sh_dpp_xor_f32<16>(amax));
    sum += sh_dpp_xor_f32<16>(sum);
    amax = fmaxf(amax, sh_dpp_xor_f32<8>(amax));
    sum += sh_dpp_xor_f32<8>(sum);
    amax = fmaxf(amax, sh_dpp_xor_f32<4>(amax));
    sum += sh_dpp_xor_f32<4>(sum);
    amax = fmaxf(amax, sh_dpp_xor_f32<2>(amax));
    sum += sh_dpp_xor_f32<2>(sum);
    amax = fmaxf(amax, sh_dpp_xor_f32<1>(amax));
    sum += sh_dpp_xor_f32<1>(sum);
    const float d = q8_1_finite(amax / 127.0f);
    dst->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) dst->ds = q8_1_ds(d, sum);
}

struct ShQ8Raw8 {
    uint32_t a, b, d_src;
};

__device__ __forceinline__ ShQ8Raw8 sh_fetch_q8_8blocks(const uint32_t* __restrict__ p32, int lane) {
    const int pair = lane >> 3;
    const int in_pair = lane & 7;
    const int base = pair * 17;
    const int off = base + (in_pair << 1) + (in_pair >> 2);
    ShQ8Raw8 r;
    r.a = __ldg(p32 + off);
    r.b = __ldg(p32 + off + 1);
    r.d_src = (in_pair == 4) ? __ldg(p32 + base + 8) : r.a;
    return r;
}

__device__ __forceinline__ void sh_decode_q8_8blocks(ShQ8Raw8 r, int lane, int& w0, int& w1, float& wd) {
    const int in_pair = lane & 7;
    uint32_t next_u0 = sh_dpp_row_shl1_u32(r.d_src);
    uint32_t d_word = sh_dpp_quad0_u32(r.d_src);
    asm volatile("" : "+v"(next_u0), "+v"(d_word));
    if (in_pair < 4) {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word & 0xFFFFu)));
        w0 = static_cast<int>((r.a >> 16) | (r.b << 16));
        w1 = static_cast<int>((r.b >> 16) | (next_u0 << 16));
    } else {
        wd = __half2float(__ushort_as_half(static_cast<uint16_t>(d_word >> 16)));
        w0 = static_cast<int>(r.a);
        w1 = static_cast<int>(r.b);
    }
}

__device__ __forceinline__ void sh_load_q8_tail(const uint8_t* __restrict__ row, int blk, int sub,
                                                int& w0, int& w1, float& wd) {
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(blk) * 34u);
    wd = __half2float(__ushort_as_half(__ldg(bp)));
    const int qoff = 1 + (sub << 2);
    const uint32_t a0 = static_cast<uint32_t>(__ldg(bp + qoff + 0));
    const uint32_t a1 = static_cast<uint32_t>(__ldg(bp + qoff + 1));
    const uint32_t a2 = static_cast<uint32_t>(__ldg(bp + qoff + 2));
    const uint32_t a3 = static_cast<uint32_t>(__ldg(bp + qoff + 3));
    w0 = static_cast<int>(a0 | (a1 << 16));
    w1 = static_cast<int>(a2 | (a3 << 16));
}

// Launch 1: Fused (optional x_f32 -> q8_1) + Gate + Up + SwiGLU + h_q8_1 on HIP RDNA wave32 DPP.
// 512 threads (16 wave32s) per 32-output-row tile: 2 passes x (1 gate + 1 up row per warp simultaneously),
// sharing LDS activation reads across gate & up with 2-stage software pipelining (0 spills, 0 ds_bpermute!).
template <int LNT>
__global__ void __launch_bounds__(512, 2)
hip_sh_q8_0_gu_swiglu_q8_1_kernel(const float* __restrict__ x_f32,
                                  const HipShQ81Block* __restrict__ x_q8_1,
                                  const uint8_t* __restrict__ w_gate,
                                  const uint8_t* __restrict__ w_up,
                                  HipShQ81Block* __restrict__ sh_hq,
                                  int n_embd, int n_ff, int n_tok) {
#pragma clang fp contract(off)
    constexpr int NT = 512;
    constexpr int kWarps = 16;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bl = lane >> 2;          // 0..7
    const int sub = lane & 3;          // 0..3
    const int iqs = sub << 1;          // 0, 2, 4, 6
    const int xb = n_embd >> 5;
    const int hb = n_ff >> 5;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const size_t row_bytes = static_cast<size_t>(xb) * 34u;
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(w_gate) | reinterpret_cast<uintptr_t>(w_up) | row_bytes) & 3u) == 0u);
    const int main_end = aligned4 ? (xb & ~7) : 0;

    __shared__ float res[LNT][64];
    extern __shared__ uint32_t sx_u32[];
    HipShQ81Block* sx = reinterpret_cast<HipShQ81Block*>(sx_u32);

    for (int c0 = 0; c0 < n_tok; c0 += LNT) {
        const int rem = n_tok - c0;
        const int cn = rem < LNT ? rem : LNT;
        if (c0 > 0) __syncthreads();

        if (x_q8_1 != nullptr) {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(x_q8_1 + static_cast<size_t>(c0) * xb);
            const int total_u32 = cn * xb * 9;
            for (int i = tid; i < total_u32; i += NT) sx_u32[i] = src[i];
        } else {
            const int total_blks = cn * xb;
            for (int blk = warp; blk < total_blks; blk += kWarps) {
                const float xi = x_f32[static_cast<size_t>(c0) * static_cast<size_t>(n_embd) +
                                       static_cast<size_t>(blk) * 32u + lane];
                sh_q8_1_quant_store(xi, sx + blk, lane);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const int col = p * kWarps + warp;  // 0..31
            const int r = r0 + col;
            const uint8_t* rg = w_gate + static_cast<size_t>(r) * row_bytes;
            const uint8_t* ru = w_up + static_cast<size_t>(r) * row_bytes;

            auto run_pass = [&](auto ntc_tag) {
                constexpr int NTC = decltype(ntc_tag)::value;
                float sg[NTC], su[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { sg[j] = 0.0f; su[j] = 0.0f; }

                if (main_end > 0) {
                    for (int b0 = 0; b0 < main_end; b0 += 8) {
                        const size_t off = static_cast<size_t>(b0) * 34u;
                        const ShQ8Raw8 cur_g = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rg + off), lane);
                        const ShQ8Raw8 cur_u = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(ru + off), lane);
                        const int blk = b0 + bl;
                        int wg0, wg1;
                        float wdg;
                        sh_decode_q8_8blocks(cur_g, lane, wg0, wg1, wdg);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const HipShQ81Block* bq8 = sx + j * xb + blk;
                            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                            const int ig = sh_hip_dp4a(wg1, q8[iqs + 1], sh_hip_dp4a(wg0, q8[iqs + 0], 0));
                            sg[j] += wdg * __low2float(bq8->ds) * static_cast<float>(ig);
                        }
                        int wu0, wu1;
                        float wdu;
                        sh_decode_q8_8blocks(cur_u, lane, wu0, wu1, wdu);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const HipShQ81Block* bq8 = sx + j * xb + blk;
                            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                            const int iu = sh_hip_dp4a(wu1, q8[iqs + 1], sh_hip_dp4a(wu0, q8[iqs + 0], 0));
                            su[j] += wdu * __low2float(bq8->ds) * static_cast<float>(iu);
                        }
                    }
                }
                if (main_end < xb && main_end + bl < xb) {
                    const int blk = main_end + bl;
                    int wg0, wg1, wu0, wu1;
                    float wdg, wdu;
                    sh_load_q8_tail(rg, blk, sub, wg0, wg1, wdg);
                    sh_load_q8_tail(ru, blk, sub, wu0, wu1, wdu);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const HipShQ81Block* bq8 = sx + j * xb + blk;
                        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                        const int x0 = q8[iqs + 0];
                        const int x1 = q8[iqs + 1];
                        const float d8 = __low2float(bq8->ds);
                        const int ig = sh_hip_dp4a(wg1, x1, sh_hip_dp4a(wg0, x0, 0));
                        const int iu = sh_hip_dp4a(wu1, x1, sh_hip_dp4a(wu0, x0, 0));
                        sg[j] += wdg * d8 * static_cast<float>(ig);
                        su[j] += wdu * d8 * static_cast<float>(iu);
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float gv = sh_wave32_sum(sg[j]);
                    const float uv = sh_wave32_sum(su[j]);
                    if (lane == 0) {
                        res[j][col] = gv;
                        res[j][32 + col] = uv;
                    }
                }
            };

            if constexpr (LNT == 1) {
                run_pass(std::integral_constant<int, 1>{});
            } else {
                switch (cn) {
                    case 1: run_pass(std::integral_constant<int, 1>{}); break;
                    case 2: run_pass(std::integral_constant<int, 2>{}); break;
                    case 3: run_pass(std::integral_constant<int, 3>{}); break;
                    default: run_pass(std::integral_constant<int, 4>{}); break;
                }
            }
        }
        __syncthreads();

        if (warp < cn) {
            const float gg = res[warp][lane];
            const float uu = res[warp][32 + lane];
            const float xi = __fdividef(gg, 1.0f + __expf(-gg)) * uu;
            sh_q8_1_quant_store(xi, sh_hq + static_cast<size_t>(c0 + warp) * hb + blockIdx.x, lane);
        }
    }
}

// Launch 2: High-MLP Wave32 DPP Q8_0 Down projection (2 rows/wave, 16 rows/CTA -> 128 CTAs at N=2048).
// Saturates all 14 RX 6600M CUs (and 28-64 CUs on RDNA3/4) with 4x in-flight 32-bit Q8_0 bursts per wave!
template <int LNT>
__global__ void __launch_bounds__(256, 4)
hip_sh_q8_0_down_kernel(const uint8_t* __restrict__ w_down,
                        const HipShQ81Block* __restrict__ sh_hq,
                        float* __restrict__ sh_out,
                        int n_ff, int n_embd, int n_tok) {
#pragma clang fp contract(off)
    constexpr int NT = 256;
    constexpr int kWarps = 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bl = lane >> 2;        // 0..7
    const int sub = lane & 3;        // 0..3
    const int iqs = sub << 1;        // 0, 2, 4, 6
    const int hb = n_ff >> 5;
    const size_t row_bytes = static_cast<size_t>(hb) * 34u;
    const bool aligned4 = (((reinterpret_cast<uintptr_t>(w_down) | row_bytes) & 3u) == 0u);
    const int main_end = aligned4 ? (hb & ~7) : 0;

    const int r0 = static_cast<int>(blockIdx.x) * (2 * kWarps) + warp;
    const int r1 = r0 + kWarps;
    const bool valid0 = (r0 < n_embd);
    const bool valid1 = (r1 < n_embd);
    const uint8_t* rw0 = w_down + static_cast<size_t>(valid0 ? r0 : 0) * row_bytes;
    const uint8_t* rw1 = w_down + static_cast<size_t>(valid1 ? r1 : 0) * row_bytes;

    extern __shared__ uint32_t sh_u32[];
    const HipShQ81Block* s_hq = reinterpret_cast<const HipShQ81Block*>(sh_u32);

    for (int c0 = 0; c0 < n_tok; c0 += LNT) {
        const int rem = n_tok - c0;
        const int cn = rem < LNT ? rem : LNT;
        if (c0 > 0) __syncthreads();
        {
            const uint32_t* src = reinterpret_cast<const uint32_t*>(sh_hq + static_cast<size_t>(c0) * hb);
            const int total_u32 = cn * hb * 9;
            for (int i = tid; i < total_u32; i += NT) sh_u32[i] = src[i];
        }
        __syncthreads();

        if (!valid0) continue;

        auto run_down = [&](auto ntc_tag) {
            constexpr int NTC = decltype(ntc_tag)::value;
            float s0[NTC], s1[NTC];
#pragma unroll
            for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }

            if (main_end == 16 && hb == 16) {
                // Fast path for Qwen4 / Qwen3.6 (n_ff == 512, hb == 16): issue all 4 bursts up front,
                // decode sequentially so peak VGPRs <= 64 (full 4 CTAs/CU occupancy)!
                const ShQ8Raw8 c0a = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw0), lane);
                const ShQ8Raw8 c0b = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw0 + 8u * 34u), lane);
                ShQ8Raw8 c1a{}, c1b{};
                if (valid1) {
                    c1a = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw1), lane);
                    c1b = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw1 + 8u * 34u), lane);
                }
                int w0, w1;
                float wd;
                sh_decode_q8_8blocks(c0a, lane, w0, w1, wd);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const HipShQ81Block* bq8 = s_hq + j * 16 + bl;
                    const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                    s0[j] = wd * __low2float(bq8->ds) * static_cast<float>(sh_hip_dp4a(w1, q8[iqs + 1], sh_hip_dp4a(w0, q8[iqs + 0], 0)));
                }
                sh_decode_q8_8blocks(c0b, lane, w0, w1, wd);
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const HipShQ81Block* bq8 = s_hq + j * 16 + bl + 8;
                    const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                    s0[j] += wd * __low2float(bq8->ds) * static_cast<float>(sh_hip_dp4a(w1, q8[iqs + 1], sh_hip_dp4a(w0, q8[iqs + 0], 0)));
                }
                if (valid1) {
                    sh_decode_q8_8blocks(c1a, lane, w0, w1, wd);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const HipShQ81Block* bq8 = s_hq + j * 16 + bl;
                        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                        s1[j] = wd * __low2float(bq8->ds) * static_cast<float>(sh_hip_dp4a(w1, q8[iqs + 1], sh_hip_dp4a(w0, q8[iqs + 0], 0)));
                    }
                    sh_decode_q8_8blocks(c1b, lane, w0, w1, wd);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const HipShQ81Block* bq8 = s_hq + j * 16 + bl + 8;
                        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                        s1[j] += wd * __low2float(bq8->ds) * static_cast<float>(sh_hip_dp4a(w1, q8[iqs + 1], sh_hip_dp4a(w0, q8[iqs + 0], 0)));
                    }
                }
            } else {
                for (int b0 = 0; b0 < main_end; b0 += 8) {
                    const size_t off = static_cast<size_t>(b0) * 34u;
                    const ShQ8Raw8 c0 = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw0 + off), lane);
                    ShQ8Raw8 c1{};
                    if (valid1) c1 = sh_fetch_q8_8blocks(reinterpret_cast<const uint32_t*>(rw1 + off), lane);
                    int w0a, w1a;
                    float da;
                    sh_decode_q8_8blocks(c0, lane, w0a, w1a, da);
                    const int blk = b0 + bl;
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const HipShQ81Block* bq8 = s_hq + j * hb + blk;
                        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                        const int ia = sh_hip_dp4a(w1a, q8[iqs + 1], sh_hip_dp4a(w0a, q8[iqs + 0], 0));
                        s0[j] += da * __low2float(bq8->ds) * static_cast<float>(ia);
                    }
                    if (valid1) {
                        sh_decode_q8_8blocks(c1, lane, w0a, w1a, da);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const HipShQ81Block* bq8 = s_hq + j * hb + blk;
                            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                            const int ib = sh_hip_dp4a(w1a, q8[iqs + 1], sh_hip_dp4a(w0a, q8[iqs + 0], 0));
                            s1[j] += da * __low2float(bq8->ds) * static_cast<float>(ib);
                        }
                    }
                }
                if (main_end < hb && main_end + bl < hb) {
                    const int blk = main_end + bl;
                    int w0a, w1a;
                    float da;
                    sh_load_q8_tail(rw0, blk, sub, w0a, w1a, da);
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const HipShQ81Block* bq8 = s_hq + j * hb + blk;
                        const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                        const int ia = sh_hip_dp4a(w1a, q8[iqs + 1], sh_hip_dp4a(w0a, q8[iqs + 0], 0));
                        s0[j] += da * __low2float(bq8->ds) * static_cast<float>(ia);
                    }
                    if (valid1) {
                        sh_load_q8_tail(rw1, blk, sub, w0a, w1a, da);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const HipShQ81Block* bq8 = s_hq + j * hb + blk;
                            const int* q8 = reinterpret_cast<const int*>(bq8->qs);
                            const int ib = sh_hip_dp4a(w1a, q8[iqs + 1], sh_hip_dp4a(w0a, q8[iqs + 0], 0));
                            s1[j] += da * __low2float(bq8->ds) * static_cast<float>(ib);
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < NTC; ++j) {
                const float v0 = sh_wave32_sum(s0[j]);
                if (lane == 0) sh_out[static_cast<size_t>(c0 + j) * static_cast<size_t>(n_embd) + r0] = v0;
                if (valid1) {
                    const float v1 = sh_wave32_sum(s1[j]);
                    if (lane == 0) sh_out[static_cast<size_t>(c0 + j) * static_cast<size_t>(n_embd) + r1] = v1;
                }
            }
        };

        if constexpr (LNT == 1) {
            run_down(std::integral_constant<int, 1>{});
        } else {
            switch (cn) {
                case 1: run_down(std::integral_constant<int, 1>{}); break;
                case 2: run_down(std::integral_constant<int, 2>{}); break;
                case 3: run_down(std::integral_constant<int, 3>{}); break;
                default: run_down(std::integral_constant<int, 4>{}); break;
            }
        }
    }
}

inline bool hip_sh_inline_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_HIP_SH_INLINE");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool hip_sh_inline_device_ok() {
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) return false;
        per_dev[dev] = (prop.warpSize == 32) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

inline bool launch_hip_shared_expert_q8_0_inline(int n_tok, const float* x_f32, const void* x_q8_1,
                                                 const void* w_gate, const void* w_up, const void* w_down,
                                                 void* sh_hq, float* sh_out, int n_embd, int n_ff, void* stream) {
    if (!hip_sh_inline_env_on() || !hip_sh_inline_device_ok()) return false;
    if (n_tok < 1 || n_tok > kVerifyMaxT || !w_gate || !w_up || !w_down || !sh_hq || !sh_out || !stream) return false;
    if (x_q8_1 == nullptr && x_f32 == nullptr) return false;
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 32) != 0 || (n_ff % 32) != 0 || n_embd > 4096 || n_ff > 4096) return false;
    // Guard against in-place SoA Q8S repacking (shared experts stay AoS Q8_0, but check defensively).
    Q8SoaView chk{};
    if (native_q8_0_soa_lookup(w_gate, chk) || native_q8_0_soa_lookup(w_up, chk) ||
        native_q8_0_soa_lookup(w_down, chk)) {
        return false;
    }

    const int cn_cap = (n_tok == 1) ? 1 : ((n_tok < 4) ? n_tok : 4);
    const size_t smem_gu = static_cast<size_t>(cn_cap) * static_cast<size_t>(n_embd >> 5) * sizeof(HipShQ81Block);
    const size_t smem_dn = static_cast<size_t>(cn_cap) * static_cast<size_t>(n_ff >> 5) * sizeof(HipShQ81Block);
    if (smem_gu + 1024u > 49152u || smem_dn > 49152u) return false;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto* xq = static_cast<const HipShQ81Block*>(x_q8_1);
    const auto* wg = static_cast<const uint8_t*>(w_gate);
    const auto* wu = static_cast<const uint8_t*>(w_up);
    const auto* wd = static_cast<const uint8_t*>(w_down);
    auto* hq = static_cast<HipShQ81Block*>(sh_hq);
    const dim3 grid_gu(static_cast<unsigned>(n_ff / 32));
    const dim3 grid_dn(static_cast<unsigned>((n_embd + 15) / 16));

    if (n_tok == 1) {
        hip_sh_q8_0_gu_swiglu_q8_1_kernel<1><<<grid_gu, 512, smem_gu, cs>>>(
            x_f32, xq, wg, wu, hq, n_embd, n_ff, 1);
        hip_sh_q8_0_down_kernel<1><<<grid_dn, 256, smem_dn, cs>>>(
            wd, hq, sh_out, n_ff, n_embd, 1);
    } else {
        hip_sh_q8_0_gu_swiglu_q8_1_kernel<4><<<grid_gu, 512, smem_gu, cs>>>(
            x_f32, xq, wg, wu, hq, n_embd, n_ff, n_tok);
        hip_sh_q8_0_down_kernel<4><<<grid_dn, 256, smem_dn, cs>>>(
            wd, hq, sh_out, n_ff, n_embd, n_tok);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace detail_hip_sh_inline
#endif  // defined(__HIPCC__) || defined(SLENDER_USE_HIP)
}  // namespace

void shared_expert_multi(int n_tok, const float* x, const uint16_t* x_bf16, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, const void* x_q8_1_ready, int lfuse
#if defined(SLENDER_HAVE_LORA)
                         , const slender::core::SharedExpertLora* lora, float* lora_h
#endif
) {
    const bool gate_deferred = (lfuse & 1) != 0, pair = (lfuse & 2) != 0;
    if (n_tok < 1 || n_tok > kVerifyMaxT || !nw.q8_1 || !nw.gate_data || !nw.up_data || !nw.down_data || !stream)
        throw std::invalid_argument("shared_expert_multi: needs 1..8 tokens (16 in a wide build), native weights, scratch and a stream");
    cudaStream_t cs = (cudaStream_t) stream;
    // the activation's q8_1: the caller's (SLENDER_VERIFY_QDEDUP, x_q8_1_ready) or the descriptor's, else quantized here
    const void* x_q8_1 = x_q8_1_ready ? x_q8_1_ready : nw.x_q8_1;
#if defined(SLENDER_HAVE_LORA)
    const bool has_any_lora = (lora != nullptr && (lora->gate != nullptr || lora->up != nullptr || lora->down != nullptr));
#else
    const bool has_any_lora = false;
#endif
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    bool hip_sh_done = false;
    if (!has_any_lora && nw.gate_type == 8 && nw.up_type == 8 && nw.down_type == 8 && fused_swiglu_q81_enabled()) {
        hip_sh_done = detail_hip_sh_inline::launch_hip_shared_expert_q8_0_inline(
            n_tok, x, x_q8_1, nw.gate_data, nw.up_data, nw.down_data, nw.q8_1, out,
            static_cast<int>(n_embd), static_cast<int>(n_ff), stream);
    }
    if (!hip_sh_done)
#endif
    {
    if (!x_q8_1) {
        native_quantize_q8_1(x, nw.q8_1, (int) n_embd, n_tok, stream);
        x_q8_1 = nw.q8_1;
    }
    // S26 SLENDER_LFUSE (gate_deferred): gate and up in one launch where the pair applies (bitwise the two calls).
    // W5-C: native_mmvq_pair also fuses single-token Q8_0/Q4_0 gate+up into one coalesced warp-per-row launch, and
    // native_mmvq/native_mmvq_il hit the coalesced 0-dead-warp Q8_0 & Q4_0 kernels across gate/up and down (512->2048).
    if (!((pair || n_tok == 1) && nw.gate_type == nw.up_type &&
          native_mmvq_pair(nw.gate_type, nw.gate_data, nw.up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff, n_tok, stream))) {
        if (n_tok == 1 && native_mmvq_il_supported(nw.gate_type, 1, (int) n_ff))
            native_mmvq_il(nw.gate_type, nw.gate_data, x_q8_1, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        else
            native_mmvq(nw.gate_type, nw.gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, n_tok, stream);
        if (n_tok == 1 && native_mmvq_il_supported(nw.up_type, 1, (int) n_ff))
            native_mmvq_il(nw.up_type, nw.up_data, x_q8_1, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        else
            native_mmvq(nw.up_type, nw.up_data, x_q8_1, up, (int) n_embd, (int) n_ff, n_tok, stream);
    }
#if defined(SLENDER_HAVE_LORA)
    const bool has_down_lora = (lora != nullptr && lora->down != nullptr);
    if (lora != nullptr) {
        if (lora->gate != nullptr)
            lora_add_f32(x, *lora->gate, gate, n_tok, lora_h, (int) n_embd, (int) n_ff, stream);
        if (lora->up != nullptr)
            lora_add_f32(x, *lora->up, up, n_tok, lora_h, (int) n_embd, (int) n_ff, stream);
    }
#else
    const bool has_down_lora = false;
#endif
    const int n = (int) (n_ff * n_tok);
    if (!has_down_lora && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, nw.q8_1, (int) n_ff, n_tok, stream);
    } else {
        native_swiglu_kernel<<<(unsigned) ((n + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate, up, gate, n);
        native_quantize_q8_1(gate, nw.q8_1, (int) n_ff, n_tok, stream);
    }
    if (n_tok == 1 && native_mmvq_il_supported(nw.down_type, 1, (int) n_embd))
        native_mmvq_il(nw.down_type, nw.down_data, nw.q8_1, nw.q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    else
        native_mmvq(nw.down_type, nw.down_data, nw.q8_1, out, (int) n_ff, (int) n_embd, n_tok, stream);
#if defined(SLENDER_HAVE_LORA)
    if (has_down_lora) {
        lora_add_f32(gate, *lora->down, out, n_tok, lora_h, (int) n_ff, (int) n_embd, stream);
    }
#endif
    }
    if (gate_deferred) {   // the caller computed g (raw) with the router and scales `out` in the combine
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
        return;
    }
    static const bool batch = [] { const char* v = std::getenv("SLENDER_DEC_BATCH"); return v == nullptr || std::atoi(v) != 0; }();
    if (native_bf16 && batch && n_tok > 1) {   // one gemv for all rows (outputs identical), fused sigmoid+scale
        bf16_gemv_fp32_mmvf_multi(x, n_embd, gate_inp_bf16, g, 1, n_embd, 1, n_tok, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, n_tok, cs);
    } else if (native_bf16 && n_tok == 1) {
        bf16_gemv_fp32_mmvf(x, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, cs);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            if (native_bf16) {
                bf16_gemv_fp32_mmvf(x + (size_t) t * n_embd, gate_inp_bf16, g + t, n_embd, 1, stream);
                native_scalar_sigmoid_kernel<<<1, 1, 0, cs>>>(g + t);
            } else {
                scalar_gate_kernel<<<1, 256, 0, cs>>>(x_bf16 + (size_t) t * n_embd, gate_inp_bf16, g + t, (int) n_embd);
            }
        }
        scale_rows_kernel<<<dim3((unsigned) ((n_embd + THREADS - 1) / THREADS), (unsigned) n_tok), THREADS, 0, cs>>>(
            out, g, (int) n_embd);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("shared_expert_multi: ") + cudaGetErrorString(e));
}

uint64_t shared_expert_scratch_bytes(int64_t n_ff) {
    // gate (n_ff f32) | up (n_ff f32) | q8_0 (n_ff/32*34) | q8k (n_ff/256*292) | g (1 f32), 16-byte aligned
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    return a * 2 + q0 + qk + 32;
}

void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32,
                   const NativeSharedWeights* native, float* raw_gate_out
#if defined(SLENDER_HAVE_LORA)
                   , const slender::core::SharedExpertLora* lora, float* lora_h
#endif
) {
    if (n_embd <= 0 || n_ff <= 0) return;
    const bool use_native = native_bf16;
    const bool native_gate = native && native->gate_data && native_mmvq_supported(native->gate_type);
    const bool native_up = native && native->up_data && native_mmvq_supported(native->up_type);
    const bool native_down = native && native->down_data && native_mmvq_supported(native->down_type);
    const bool native_projection = native_gate || native_up || native_down;
#if defined(SLENDER_HAVE_LORA)
    const bool has_gu_lora = (lora != nullptr && (lora->gate != nullptr || lora->up != nullptr));
    const bool has_down_lora = (lora != nullptr && lora->down != nullptr);
    if (has_gu_lora && !x_f32)
        throw std::invalid_argument("shared_expert LoRA gate/up requires unrounded x_f32");
#else
    const bool has_gu_lora = false;
    const bool has_down_lora = false;
#endif
    if ((use_native || native_gate || native_up) && !x_f32)
        throw std::invalid_argument("shared_expert native input projection requires unrounded x_f32");
    if (native_projection) {
        if (!native->q8_1 || !stream || n_embd > INT_MAX || n_ff > INT_MAX)
            throw std::invalid_argument("shared_expert native projections require scratch, stream and int32 dimensions");
        // Validate every active shape before any kernel is enqueued.
        if (native_gate) native_mmvq_weight_bytes(native->gate_type, (int) n_embd, (int) n_ff);
        if (native_up) native_mmvq_weight_bytes(native->up_type, (int) n_embd, (int) n_ff);
        if (native_down) native_mmvq_weight_bytes(native->down_type, (int) n_ff, (int) n_embd);
    }
    if (scratch == nullptr) {
        std::fprintf(stderr, "shared_expert: scratch is null; the caller owns it "
                             "(see shared_expert_scratch_bytes)\n");
        std::exit(1);
    }
    // CARVED FROM THE CALLER'S SCRATCH.  This used to be four `cudaMalloc`s and four `cudaFree`s per call, which
    // is illegal during stream capture AND a token-path allocation - P2.T10 forbids both.
    uint8_t* p = (uint8_t*) scratch;
    const uint64_t a = ((uint64_t) n_ff * 4 + 15) & ~15ull;
    const uint64_t q0 = ((uint64_t) (n_ff / 32) * 34 + 15) & ~15ull;
    const uint64_t qk = ((uint64_t) (n_ff / 256) * 292 + 15) & ~15ull;
    float* gate = (float*) p;
    float* up = (float*) (p + a);
    uint8_t* h_q8_0 = (uint8_t*) (p + a * 2);
    uint8_t* h_q8k = (uint8_t*) (p + a * 2 + q0);
    float* g = (float*) (p + a * 2 + q0 + qk);

    // WHICH ACTIVATION THIS PROJECTION WANTS, READ FROM ITS OWN FORM.  See `SForm::act_kind`: the three
    // families cannot be told apart by the other fields, so the kind is carried rather than derived.
    auto gemv = [&](const SForm& f, const uint8_t* codes, const float* scales, const float* off,
                    const uint8_t* act80, const uint8_t* actq8k, float* y, int64_t nin, int64_t nout) {
        if (f.code_bits == 2) {
            s2_gemv_q8(act80, codes, scales, y, nin, nout, tpr, stream);
        } else if (f.act_kind == 1) {
            s_gemv_q8k_split(actq8k, codes, scales, off, y, nin, nout, f, stream);
        } else {
            s_gemv_q8_0_split(act80, codes, scales, off, y, nin, nout, f, stream);
        }
    };

    const unsigned g_ff = (unsigned) ((n_ff + THREADS - 1) / THREADS);
    const unsigned g_embd = (unsigned) ((n_embd + THREADS - 1) / THREADS);

#if defined(SLENDER_EXPERIMENTAL_SM60)
        if (slender::kernels::fuse_decode()) {
    // V100 (experimental sm_70 build): gate and up projections, then silu(gate) * up - ONE kernel when both
    // projections are S-family (`s_gemv_pair_silu`: one read of x, SwiGLU in the epilogue, `up` never
    // materialised).  The pair kernel is bit-exact vs the three-kernel sequence (shared row math, shared
    // SwiGLU expression).  The ready-made engine's path below is untouched.
    bool paired = false;
    if (!has_gu_lora && !native_gate && !native_up) {
        paired = s_gemv_pair_silu(x_q8_0, x_q8k, gate_form, gate_codes, gate_scales, gate_off,
                                  up_form, up_codes, up_scales, up_off, gate, n_embd, n_ff, 32,
                                  native_projection ? 2 : 0, stream);
    }
    if (paired) {
        // `gate` already holds the products
    } else {
        const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
        if ((native_gate || native_up) && !x_q8_1) {
            native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
            x_q8_1 = native->q8_1;
        }
        if (native_gate)
            native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
        if (native_up)
            native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        else
            gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
#if defined(SLENDER_HAVE_LORA)
        if (has_gu_lora) {
            if (lora->gate != nullptr)
                lora_add_f32(x_f32, *lora->gate, gate, 1, lora_h, (int) n_embd, (int) n_ff, stream);
            if (lora->up != nullptr)
                lora_add_f32(x_f32, *lora->up, up, 1, lora_h, (int) n_embd, (int) n_ff, stream);
        }
#endif
    }

    // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
    // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
    // justification beyond "the kernel takes fp16".
    //
    // When the pair kernel ran, `gate` already holds the products and only the quantizer is left.  Otherwise
    // silu(gate) * up AND the quantization are ONE kernel (was: swiglu pass, then quantize); the products
    // land in `gate` exactly as `swiglu_kernel` left them and the blocks are the same bytes the standalone
    // quantizers produced.  The legacy silu is the double-precision `ref/moe.py` form (`swilu_kind` 0).
    if (paired) {
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_projection) {
        native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
        }
    } else if (native_down) {
        // no fused entry for the Q8_1 contract; the swilu pass and the q8_1 quantizer stay separate
        swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
    } else if (down_form.act_kind == 1) {
        if (n_ff % 256 != 0) {
            std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                 "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
            std::exit(1);
        }
        swilu_quantize_q8_K(gate, up, gate, n_ff, 0, h_q8k, stream);
    } else {
        swilu_quantize_q8_0(gate, up, gate, n_ff, 0, h_q8_0, stream);
    }
    if (native_down) {
        native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
    }
#if defined(SLENDER_HAVE_LORA)
    if (has_down_lora) {
        lora_add_f32(gate, *lora->down, out, 1, lora_h, (int) n_ff, (int) n_embd, stream);
    }
#endif
        } else
#endif
        {
    // gate and up projections, then silu(gate) * up in place in `gate`
    const void* x_q8_1 = (native && native->x_q8_1) ? native->x_q8_1 : nullptr;
#if defined(__HIPCC__) || defined(SLENDER_USE_HIP)
    bool hip_sh_done = false;
    if (!has_gu_lora && !has_down_lora && native_gate && native_up && native_down &&
        native->gate_type == 8 && native->up_type == 8 && native->down_type == 8 && fused_swiglu_q81_enabled()) {
        hip_sh_done = detail_hip_sh_inline::launch_hip_shared_expert_q8_0_inline(
            1, x_f32, x_q8_1, native->gate_data, native->up_data, native->down_data, native->q8_1, out,
            static_cast<int>(n_embd), static_cast<int>(n_ff), stream);
    }
    if (!hip_sh_done)
#endif
    {
    if ((native_gate || native_up) && !x_q8_1) {
        native_quantize_q8_1(x_f32, native->q8_1, (int) n_embd, 1, stream);
        x_q8_1 = native->q8_1;
    }
    if (!(native_gate && native_up && native->gate_type == native->up_type &&
          native_mmvq_pair(native->gate_type, native->gate_data, native->up_data, x_q8_1, gate, up, (int) n_embd, (int) n_ff, 1, stream))) {
        if (native_gate) {
            if (native_mmvq_il_supported(native->gate_type, 1, (int) n_ff))
                native_mmvq_il(native->gate_type, native->gate_data, x_q8_1, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
            else
                native_mmvq(native->gate_type, native->gate_data, x_q8_1, gate, (int) n_embd, (int) n_ff, 1, stream);
        } else {
            gemv(gate_form, gate_codes, gate_scales, gate_off, x_q8_0, x_q8k, gate, n_embd, n_ff);
        }
        if (native_up) {
            if (native_mmvq_il_supported(native->up_type, 1, (int) n_ff))
                native_mmvq_il(native->up_type, native->up_data, x_q8_1, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
            else
                native_mmvq(native->up_type, native->up_data, x_q8_1, up, (int) n_embd, (int) n_ff, 1, stream);
        } else {
            gemv(up_form, up_codes, up_scales, up_off, x_q8_0, x_q8k, up, n_embd, n_ff);
        }
    }
#if defined(SLENDER_HAVE_LORA)
    if (has_gu_lora) {
        if (lora->gate != nullptr)
            lora_add_f32(x_f32, *lora->gate, gate, 1, lora_h, (int) n_embd, (int) n_ff, stream);
        if (lora->up != nullptr)
            lora_add_f32(x_f32, *lora->up, up, 1, lora_h, (int) n_embd, (int) n_ff, stream);
    }
#endif
    if (!has_down_lora && native_projection && native_down && fused_swiglu_q81_enabled()) {
        native_swiglu_quantize_q8_1(gate, up, native->q8_1, (int) n_ff, 1, stream);
        if (native_mmvq_il_supported(native->down_type, 1, (int) n_embd))
            native_mmvq_il(native->down_type, native->down_data, native->q8_1, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        else
            native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
    } else {
        if (native_projection)
            native_swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);
        else
            swiglu_kernel<<<g_ff, THREADS, 0, (cudaStream_t) stream>>>(gate, up, gate, (int) n_ff);

        // down: (n_ff) -> (n_embd), and THE INTERMEDIATE IS QUANTIZED TO THE DOWN WEIGHT'S OWN CONTRACT - which is
        // what `ggml_mul_mat` does for every matmul in the model.  It used to be rounded to fp16 with no
        // justification beyond "the kernel takes fp16".
        if (native_down) {
            native_quantize_q8_1(gate, native->q8_1, (int) n_ff, 1, stream);
            if (native_mmvq_il_supported(native->down_type, 1, (int) n_embd))
                native_mmvq_il(native->down_type, native->down_data, native->q8_1, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
            else
                native_mmvq(native->down_type, native->down_data, native->q8_1, out, (int) n_ff, (int) n_embd, 1, stream);
        } else if (down_form.act_kind == 1) {
            if (n_ff % 256 != 0) {
                std::fprintf(stderr, "shared_expert: the down weight wants Q8_K but n_ff %lld is not a multiple "
                                     "of 256; Q8_K is structurally impossible here\n", (long long) n_ff);
                std::exit(1);
            }
            quantize_q8_K(gate, h_q8k, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else if (down_form.code_bits == 2) {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        } else {
            quantize_q8_0(gate, h_q8_0, n_ff, stream);
            gemv(down_form, down_codes, down_scales, down_off, h_q8_0, h_q8k, out, n_ff, n_embd);
        }
#if defined(SLENDER_HAVE_LORA)
        if (has_down_lora) {
            lora_add_f32(gate, *lora->down, out, 1, lora_h, (int) n_ff, (int) n_embd, stream);
        }
#endif
    }
    }
        }

    // the per-token scalar gate, then the multiply.  Note the gate is computed from `x`, the ORIGINAL hidden
    // state, not from anything the expert produced. The historical branch uses BF16-rounded inputs; the
    // native branch uses the pinned CUDA FP32 activation contract.
    // `<<<1, 256>>>`: one block, because the output is ONE scalar and a second block would only add a global
    // round trip.  256 threads is the reduction's width, not the problem's size.
    if (raw_gate_out != nullptr) {
        // Delayed HC combine mode (Queue 6 Item 6.16): compute the scalar gate into `raw_gate_out`
        // and leave `out` unscaled so `fused_gr_write_combine` fuses `routed + sigmoid(gate) * out`
        // in registers during the HC residual write-back.
        if (use_native) {
            bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, raw_gate_out, n_embd, 1, stream);
        } else {
            scalar_gate_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x_bf16, gate_inp_bf16, raw_gate_out, (int) n_embd);
        }
    } else if (use_native) {
        bf16_gemv_fp32_mmvf(x_f32, gate_inp_bf16, g, n_embd, 1, stream);
        launch_sigmoid_scale_rows(out, g, (int) n_embd, 1, (cudaStream_t) stream);
    } else {
        scalar_gate_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(x_bf16, gate_inp_bf16, g, (int) n_embd);
        scale_kernel<<<g_embd, THREADS, 0, (cudaStream_t) stream>>>(out, g, (int) n_embd);
    }

    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "shared_expert: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream) {
    if (n_embd <= 0 || k <= 0) return;
    // k > 64 is refused rather than truncated: silently summing the first 64 of a longer list would be a
    // wrong answer that looks like a right one, and no geometry in this artifact comes close to it.
    if (k > 64) {
        std::fprintf(stderr, "moe_combine: k = %lld exceeds 64\n", (long long) k);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((n_embd + THREADS - 1) / THREADS);
    moe_combine_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(parts, weights, shared, y, (int) n_embd,
                                                                   (int) k, shared != nullptr);
    if (stream == nullptr) {
        const cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "moe_combine: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
    }
}

// ================================ Aux-Stream Overlap for Shared Expert & in_proj_ba (6.16) ================================

bool aux_stream_overlap_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_AUX_STREAM_OVERLAP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

bool aux_stream_fork(void* main_stream, void* aux_stream, void* fork_event) {
    if (!aux_stream_overlap_enabled() || !main_stream || !aux_stream || !fork_event || main_stream == aux_stream) {
        return false;
    }
    cudaStream_t ms = static_cast<cudaStream_t>(main_stream);
    cudaStream_t as = static_cast<cudaStream_t>(aux_stream);
    cudaEvent_t fev = static_cast<cudaEvent_t>(fork_event);
    const cudaError_t e1 = cudaEventRecord(fev, ms);
    if (e1 != cudaSuccess) {
        throw std::runtime_error(std::string("aux_stream_fork: cudaEventRecord: ") + cudaGetErrorString(e1));
    }
    const cudaError_t e2 = cudaStreamWaitEvent(as, fev, 0);
    if (e2 != cudaSuccess) {
        throw std::runtime_error(std::string("aux_stream_fork: cudaStreamWaitEvent: ") + cudaGetErrorString(e2));
    }
    return true;
}

void aux_stream_record_done(void* aux_stream, void* join_event) {
    if (!aux_stream || !join_event) return;
    const cudaError_t e = cudaEventRecord(static_cast<cudaEvent_t>(join_event), static_cast<cudaStream_t>(aux_stream));
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("aux_stream_record_done: cudaEventRecord: ") + cudaGetErrorString(e));
    }
}

void aux_stream_join(void* main_stream, void* join_event) {
    if (!main_stream || !join_event) return;
    const cudaError_t e = cudaStreamWaitEvent(static_cast<cudaStream_t>(main_stream),
                                              static_cast<cudaEvent_t>(join_event), 0);
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("aux_stream_join: cudaStreamWaitEvent: ") + cudaGetErrorString(e));
    }
}

AuxStreamOverlap& AuxStreamOverlap::operator=(AuxStreamOverlap&& o) noexcept {
    if (this != &o) {
        reset();
        aux_stream_ = o.aux_stream_;
        fork_event_ = o.fork_event_;
        join_event_ = o.join_event_;
        owns_ = o.owns_;
        pending_ = o.pending_;
        done_recorded_ = o.done_recorded_;
        o.aux_stream_ = nullptr;
        o.fork_event_ = nullptr;
        o.join_event_ = nullptr;
        o.owns_ = false;
        o.pending_ = false;
        o.done_recorded_ = false;
    }
    return *this;
}

bool AuxStreamOverlap::init(int priority, std::string* err) {
    reset();
    cudaStream_t st = nullptr;
    cudaError_t e = cudaSuccess;
    if (priority != 0) {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess) {
            int p = priority;
            if (p < greatest) p = greatest;
            if (p > least) p = least;
            e = cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, p);
        } else {
            cudaGetLastError();
            e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        }
    } else {
        e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    }
    if (e != cudaSuccess) {
        if (err) *err = std::string("AuxStreamOverlap::init: stream create: ") + cudaGetErrorString(e);
        return false;
    }
    cudaEvent_t fev = nullptr, jev = nullptr;
    e = cudaEventCreateWithFlags(&fev, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        cudaStreamDestroy(st);
        if (err) *err = std::string("AuxStreamOverlap::init: fork event create: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaEventCreateWithFlags(&jev, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        cudaEventDestroy(fev);
        cudaStreamDestroy(st);
        if (err) *err = std::string("AuxStreamOverlap::init: join event create: ") + cudaGetErrorString(e);
        return false;
    }
    aux_stream_ = st;
    fork_event_ = fev;
    join_event_ = jev;
    owns_ = true;
    pending_ = false;
    done_recorded_ = false;
    return true;
}

AuxStreamOverlap AuxStreamOverlap::wrap(void* aux_stream, void* fork_event, void* join_event) {
    AuxStreamOverlap ov;
    ov.aux_stream_ = aux_stream;
    ov.fork_event_ = fork_event;
    ov.join_event_ = join_event;
    ov.owns_ = false;
    ov.pending_ = false;
    ov.done_recorded_ = false;
    return ov;
}

void AuxStreamOverlap::reset() {
    if (owns_) {
        if (join_event_) cudaEventDestroy(static_cast<cudaEvent_t>(join_event_));
        if (fork_event_) cudaEventDestroy(static_cast<cudaEvent_t>(fork_event_));
        if (aux_stream_) cudaStreamDestroy(static_cast<cudaStream_t>(aux_stream_));
    }
    aux_stream_ = nullptr;
    fork_event_ = nullptr;
    join_event_ = nullptr;
    owns_ = false;
    pending_ = false;
    done_recorded_ = false;
}

bool AuxStreamOverlap::available() const {
    return aux_stream_overlap_enabled() && aux_stream_ != nullptr && fork_event_ != nullptr && join_event_ != nullptr;
}

bool AuxStreamOverlap::begin_fork(void* main_stream) {
    if (!available() || !main_stream || main_stream == aux_stream_) return false;
    if (pending_) {
        throw std::logic_error("AuxStreamOverlap::begin_fork: previous aux fork was not joined");
    }
    if (!aux_stream_fork(main_stream, aux_stream_, fork_event_)) return false;
    pending_ = true;
    done_recorded_ = false;
    return true;
}

void AuxStreamOverlap::mark_aux_done() {
    if (!pending_ || done_recorded_) return;
    aux_stream_record_done(aux_stream_, join_event_);
    done_recorded_ = true;
}

void AuxStreamOverlap::join(void* main_stream) {
    if (!pending_) return;
    if (!done_recorded_) {
        aux_stream_record_done(aux_stream_, join_event_);
        done_recorded_ = true;
    }
    aux_stream_join(main_stream, join_event_);
    pending_ = false;
    done_recorded_ = false;
}

bool shared_expert_launch_aux(const uint8_t* x_q8_0, const uint8_t* x_q8k, const uint16_t* x_bf16,
                              const SForm& gate_form, const uint8_t* gate_codes, const float* gate_scales,
                              const float* gate_off, const SForm& up_form, const uint8_t* up_codes,
                              const float* up_scales, const float* up_off, const SForm& down_form,
                              const uint8_t* down_codes, const float* down_scales, const float* down_off,
                              const uint16_t* gate_inp_bf16, float* scratch, float* out, int64_t n_embd,
                              int64_t n_ff, int tpr, void* main_stream, AuxStreamOverlap& aux,
                              const float* x_f32, const NativeSharedWeights* native, float* raw_gate_out
#if defined(SLENDER_HAVE_LORA)
                              , const slender::core::SharedExpertLora* lora, float* lora_h
#endif
) {
    const bool forked = aux.begin_fork(main_stream);
    void* target = forked ? aux.aux_stream() : main_stream;
    try {
        shared_expert(x_q8_0, x_q8k, x_bf16, gate_form, gate_codes, gate_scales, gate_off, up_form, up_codes,
                      up_scales, up_off, down_form, down_codes, down_scales, down_off, gate_inp_bf16, scratch,
                      out, n_embd, n_ff, tpr, target, x_f32, native, raw_gate_out
#if defined(SLENDER_HAVE_LORA)
                      , lora, lora_h
#endif
        );
    } catch (...) {
        if (forked) aux.join(main_stream);   // never leave an unjoined fork in a CUDA graph capture
        throw;
    }
    if (forked) aux.mark_aux_done();
    return forked;
}

bool shared_expert_multi_launch_aux(int n_tok, const float* x, const uint16_t* x_bf16,
                                    const NativeSharedWeights& nw, const uint16_t* gate_inp_bf16,
                                    float* gate, float* up, float* g, float* out, int64_t n_embd,
                                    int64_t n_ff, void* main_stream, AuxStreamOverlap& aux,
                                    const void* x_q8_1_ready, int lfuse
#if defined(SLENDER_HAVE_LORA)
                                    , const slender::core::SharedExpertLora* lora, float* lora_h
#endif
) {
    const bool forked = aux.begin_fork(main_stream);
    void* target = forked ? aux.aux_stream() : main_stream;
    try {
        shared_expert_multi(n_tok, x, x_bf16, nw, gate_inp_bf16, gate, up, g, out, n_embd, n_ff, target,
                            x_q8_1_ready, lfuse
#if defined(SLENDER_HAVE_LORA)
                            , lora, lora_h
#endif
        );
    } catch (...) {
        if (forked) aux.join(main_stream);   // never leave an unjoined fork in a CUDA graph capture
        throw;
    }
    if (forked) aux.mark_aux_done();
    return forked;
}

bool in_proj_ba_launch_aux(const float* x, const uint16_t* w_alpha_bf16, const uint16_t* w_beta_bf16,
                           float* alpha_out, float* beta_out, int64_t n_embd, int64_t n_heads, int n_tok,
                           void* main_stream, AuxStreamOverlap& aux) {
    if (n_tok <= 0 || n_embd <= 0 || n_heads <= 0) return false;
    if (!x || !w_alpha_bf16 || !w_beta_bf16 || !alpha_out || !beta_out) {
        throw std::invalid_argument("in_proj_ba_launch_aux: null input/weight/output pointer");
    }
    const bool forked = aux.begin_fork(main_stream);
    void* target = forked ? aux.aux_stream() : main_stream;
    try {
        if (n_tok == 1) {
            bf16_gemv_fp32_mmvf(x, w_alpha_bf16, alpha_out, n_embd, n_heads, target);
            bf16_gemv_fp32_mmvf(x, w_beta_bf16, beta_out, n_embd, n_heads, target);
        } else {
            bf16_gemv_fp32_mmvf_multi(x, n_embd, w_alpha_bf16, alpha_out, n_heads, n_embd, n_heads, n_tok, target);
            bf16_gemv_fp32_mmvf_multi(x, n_embd, w_beta_bf16, beta_out, n_heads, n_embd, n_heads, n_tok, target);
        }
    } catch (...) {
        if (forked) aux.join(main_stream);   // never leave an unjoined fork in a CUDA graph capture
        throw;
    }
    if (forked) aux.mark_aux_done();
    return forked;
}

bool in_proj_ba_launch_aux(void* main_stream, AuxStreamOverlap& aux,
                           const std::function<void(void* stream)>& launch_fn) {
    if (!launch_fn) return false;
    const bool forked = aux.begin_fork(main_stream);
    void* target = forked ? aux.aux_stream() : main_stream;
    try {
        launch_fn(target);
    } catch (...) {
        if (forked) aux.join(main_stream);   // never leave an unjoined fork in a CUDA graph capture
        throw;
    }
    if (forked) aux.mark_aux_done();
    return forked;
}

bool shared_expert_q8_0_inline_supported() {
#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess)
            return false;
        per_dev[dev] = (major > 7 || (major == 7 && minor >= 5)) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#else
    return detail_hip_sh_inline::hip_sh_inline_env_on() && detail_hip_sh_inline::hip_sh_inline_device_ok();
#endif
}

bool shared_expert_q8_0_inline(int n_tok, const float* x_f32, const void* x_q8_1,
                               const void* w_gate, const void* w_up, const void* w_down,
                               void* sh_hq, float* sh_out, void* stream) {
#if !defined(__HIPCC__) && !defined(SLENDER_USE_HIP)
    if (!shared_expert_q8_0_inline_supported()) return false;
    return detail_sh_inline::launch_shared_expert_q8_0_inline(n_tok, x_f32, x_q8_1, w_gate, w_up, w_down,
                                                              sh_hq, sh_out, stream);
#else
    return detail_hip_sh_inline::launch_hip_shared_expert_q8_0_inline(n_tok, x_f32, x_q8_1, w_gate, w_up, w_down,
                                                                      sh_hq, sh_out, 2048, 512, stream);
#endif
}

}  // namespace slender::kernels

// src/kernels/cuda/exl3_kernels.cu - Native ExLlamaV3 (EXL3) GPU kernels:
//   - CUDA sm_80+ (sm_86 / sm_89 / sm_120): Tensor-Core mma.sync.m16n8k16 fused FWHT + trellis decode
//     exploiting kExl3TensorCorePerm for zero-shuffle B-fragment unpack, STACK:0 LOCAL:0 across all archs.
//   - AMD RDNA2 (gfx1032) HIP: Wave32 v_dot2_f32_f16 fused FWHT + trellis decode consuming the exact same
//     kExl3TensorCorePerm layout in-register with zero weight shuffles.
//   - Fused 2D H_128 FP16 reconstruction kernel (warp-FWHT, only 2 __syncthreads per 128x128 block).
#include "strata/kernels/exl3_kernels.hpp"
#include "strata/kernels/exl3_la.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/platform/slender_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {
namespace {

void exl3_check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Portable Device Primitives (CUDA sm_80+ & AMD HIP Wave32)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)
template <int MASK>
__device__ __forceinline__ float exl3_hip_shfl_xor_f32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    const int vi = __float_as_int(v);
    int out = 0;
    if constexpr (MASK == 1) {
        out = __builtin_amdgcn_mov_dpp(vi, 0x0b1, 0xf, 0xf, true);   // quad_perm:[1,0,3,2]
    } else if constexpr (MASK == 2) {
        out = __builtin_amdgcn_mov_dpp(vi, 0x04e, 0xf, 0xf, true);   // quad_perm:[2,3,0,1]
    } else if constexpr (MASK == 4) {
        out = __builtin_amdgcn_mov_dpp(vi, 0x164, 0xf, 0xf, true);   // row_xmask:4
    } else if constexpr (MASK == 8) {
        out = __builtin_amdgcn_mov_dpp(vi, 0x168, 0xf, 0xf, true);   // row_xmask:8
    } else if constexpr (MASK == 16) {
        out = __builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        out = __shfl_xor(vi, MASK, 32);
    }
    return __int_as_float(out);
#else
    return __shfl_xor(v, MASK, 32);
#endif
}
#endif

template <int MASK>
__device__ __forceinline__ float exl3_shfl_xor_t(float v) {
#if defined(__HIPCC__)
    return exl3_hip_shfl_xor_f32<MASK>(v);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, MASK);
#endif
}

[[maybe_unused]] __device__ __forceinline__ float exl3_shfl_xor(float v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

[[maybe_unused]] __device__ __forceinline__ void exl3_syncwarp() {
#if defined(__HIPCC__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ uint32_t exl3_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
#if defined(__HIPCC__)
    return __builtin_amdgcn_alignbit(hi, lo, s);
#else
    return __funnelshift_r(lo, hi, s);
#endif
}

__device__ __forceinline__ float exl3_f16_load(const uint16_t* p) {
    return __half2float(__ushort_as_half(*p));
}

__device__ __forceinline__ uint16_t exl3_f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ __half2 exl3_u32_to_h2(uint32_t bits) {
    __half2 h;
    memcpy(&h, &bits, sizeof(h));
    return h;
}

__device__ __forceinline__ uint32_t exl3_h2_to_u32(__half2 h) {
    uint32_t bits = 0u;
    memcpy(&bits, &h, sizeof(bits));
    return bits;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t exl3_pack_h2_rn(float a, float b) {
    return exl3_h2_to_u32(__float22half2_rn(make_float2(a, b)));
}

[[maybe_unused]] __device__ __forceinline__ float2 exl3_unpack_h2(uint32_t bits) {
    return __half22float2(exl3_u32_to_h2(bits));
}

// Zero-overhead 1-word (bpw_x2 <= 8) vs 2-word (bpw_x2 in {9, 10, 12}) register tile container.
template <int BPW_X2>
struct Exl3RegTileWord {
    uint32_t a;
};
template <>
struct Exl3RegTileWord<9> {
    uint32_t a;
    uint32_t b;
};
template <>
struct Exl3RegTileWord<10> {
    uint32_t a;
    uint32_t b;
};
template <>
struct Exl3RegTileWord<12> {
    uint32_t a;
    uint32_t b;
};

__device__ __forceinline__ float exl3_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

__device__ __forceinline__ float exl3_apply_act(float g, float u, int act) {
    if (act == 1) {
        return exl3_gelu_tanh(g) * u;
    }
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    return __fdividef(g, 1.0f + __expf(-g)) * u;
#else
    return (g / (1.0f + __expf(-g))) * u;
#endif
}

// ---------------------------------------------------------------------------
// Exact 0-ULP Bit-Window Extraction (Zero Division / Zero Modulo)
// ---------------------------------------------------------------------------
// Matches `exl3_extract_state` in exl3_common.hpp bit for bit across all bpw_x2 in [2..16].
// When BPW_X2 > 0, `words = 4 * BPW_X2` is a compile-time constant.
template <int BPW_X2>
__device__ __forceinline__ uint16_t exl3_extract_state_dev(const uint32_t* tile_u32, int idx, int rt_bpw_x2) {
    const int bpw_x2 = (BPW_X2 > 0) ? BPW_X2 : rt_bpw_x2;
    const int words  = 4 * bpw_x2;
    const int rel_b1 = (idx >> 1) * bpw_x2 + ((idx & 1) ? bpw_x2 : (bpw_x2 >> 1));
    const int rel_b0 = rel_b1 - 16;
    const int i0     = (rel_b0 < 0) ? (words - 1) : (rel_b0 >> 5);
    const int i1     = (rel_b1 - 1) >> 5;
    const uint32_t s0 = static_cast<uint32_t>((-rel_b1) & 31);
    return static_cast<uint16_t>(exl3_shf_r(tile_u32[i1], tile_u32[i0], s0) & 0xFFFFu);
}

__device__ __forceinline__ uint32_t exl3_mul1_hval_u16(uint32_t x) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    uint32_t res;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(res) : "r"(x), "r"(0x01010101u), "r"(0x6400u));
    return res;
#elif defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
                             defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__) || \
                             defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                             defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
                             defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_udot4(x, 0x01010101u, 0x6400u, false);
#else
    return 0x6400u + (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
#endif
}

// ---------------------------------------------------------------------------
// Exact 0-ULP FP16 Pair Codebook Decode (3inst / mcg / mul1)
// ---------------------------------------------------------------------------
// Returns packed uint32_t = (f16_bits(s1) << 16) | f16_bits(s0).
// Avoids any __half -> uint8/int cast (100% immune to CUDA 12.9/13.x ptxas F2I.U8.F16 miscompile).
// CB_ID >= 0 specializes the codebook at compile time; CB_ID < 0 dispatches on rt_cb_id.
template <int CB_ID>
__device__ __forceinline__ uint32_t exl3_decode_cb_pair_t(uint32_t s0, uint32_t s1, uint8_t rt_cb_id) {
    const uint8_t cb_id = (CB_ID >= 0) ? static_cast<uint8_t>(CB_ID) : rt_cb_id;
    if (cb_id == kExl3CbMul1) {
        const uint32_t x0 = s0 * kExl3Mul1Mult;
        const uint32_t x1 = s1 * kExl3Mul1Mult;
        const uint32_t d0 = exl3_mul1_hval_u16(x0);
        const uint32_t d1 = exl3_mul1_hval_u16(x1);
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
        const uint32_t hv_u32 = __byte_perm(d0, d1, 0x5410u);
        constexpr uint32_t kInvPack  = (static_cast<uint32_t>(kExl3Mul1KInvF16) << 16)  | kExl3Mul1KInvF16;
        constexpr uint32_t kBiasPack = (static_cast<uint32_t>(kExl3Mul1KBiasF16) << 16) | kExl3Mul1KBiasF16;
        __half2 hv, k_inv, k_bias;
        memcpy(&hv, &hv_u32, sizeof(hv));
        memcpy(&k_inv, &kInvPack, sizeof(k_inv));
        memcpy(&k_bias, &kBiasPack, sizeof(k_bias));
#elif defined(__HIPCC__)
        const uint32_t hv_u32 = __builtin_amdgcn_perm(d1, d0, 0x05040100u);
        constexpr uint32_t kInvPack  = (static_cast<uint32_t>(kExl3Mul1KInvF16) << 16)  | kExl3Mul1KInvF16;
        constexpr uint32_t kBiasPack = (static_cast<uint32_t>(kExl3Mul1KBiasF16) << 16) | kExl3Mul1KBiasF16;
        __half2 hv, k_inv, k_bias;
        memcpy(&hv, &hv_u32, sizeof(hv));
        memcpy(&k_inv, &kInvPack, sizeof(k_inv));
        memcpy(&k_bias, &kBiasPack, sizeof(k_bias));
#else
        const __half2 hv = __halves2half2(
            __ushort_as_half(static_cast<uint16_t>(d0)),
            __ushort_as_half(static_cast<uint16_t>(d1)));
        const __half2 k_inv  = __halves2half2(__ushort_as_half(kExl3Mul1KInvF16),  __ushort_as_half(kExl3Mul1KInvF16));
        const __half2 k_bias = __halves2half2(__ushort_as_half(kExl3Mul1KBiasF16), __ushort_as_half(kExl3Mul1KBiasF16));
#endif
        const __half2 out = __hfma2(hv, k_inv, k_bias);
        uint32_t bits = 0;
        memcpy(&bits, &out, sizeof(bits));
        return bits;
    }
    uint32_t x0 = (cb_id == kExl3CbMcg)
                      ? (s0 * kExl3McgMult)
                      : (s0 * kExl3Inst3Mult + kExl3Inst3Add);
    uint32_t x1 = (cb_id == kExl3CbMcg)
                      ? (s1 * kExl3McgMult)
                      : (s1 * kExl3Inst3Mult + kExl3Inst3Add);
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    const uint32_t lo_u32 = __byte_perm(x0, x1, 0x5410u);
    const uint32_t hi_u32 = __byte_perm(x0, x1, 0x7632u);
    __half2 lo, hi;
    memcpy(&lo, &lo_u32, sizeof(lo));
    memcpy(&hi, &hi_u32, sizeof(hi));
#elif defined(__HIPCC__)
    const uint32_t lo_u32 = __builtin_amdgcn_perm(x1, x0, 0x05040100u);
    const uint32_t hi_u32 = __builtin_amdgcn_perm(x1, x0, 0x07060302u);
    __half2 lo, hi;
    memcpy(&lo, &lo_u32, sizeof(lo));
    memcpy(&hi, &hi_u32, sizeof(hi));
#else
    const __half2 lo = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0 & 0xFFFFu)),
                                      __ushort_as_half(static_cast<uint16_t>(x1 & 0xFFFFu)));
    const __half2 hi = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0 >> 16)),
                                      __ushort_as_half(static_cast<uint16_t>(x1 >> 16)));
#endif
    const __half2 out = __hadd2(lo, hi);
    uint32_t bits = 0;
    memcpy(&bits, &out, sizeof(bits));
    return bits;
}

[[maybe_unused]] __device__ __forceinline__ uint32_t exl3_decode_cb_pair(uint16_t s0, uint16_t s1, uint8_t cb_id) {
    return exl3_decode_cb_pair_t<-1>(static_cast<uint32_t>(s0), static_cast<uint32_t>(s1), cb_id);
}

__device__ __forceinline__ uint32_t exl3_shfl_tile_word(uint32_t w0, uint32_t w1, int idx, int words) {
#if defined(__HIPCC__)
    const uint32_t v0 = __shfl(w0, idx & 31, 32);
    if (words <= 32) return v0;
    const uint32_t v1 = __shfl(w1, idx & 31, 32);
    return (idx < 32) ? v0 : v1;
#else
    const uint32_t v0 = __shfl_sync(0xFFFFFFFFu, w0, idx & 31);
    if (words <= 32) return v0;
    const uint32_t v1 = __shfl_sync(0xFFFFFFFFu, w1, idx & 31);
    return (idx < 32) ? v0 : v1;
#endif
}

__device__ __forceinline__ uint32_t exl3_extract_state_reg_generic(
    uint32_t w0, uint32_t w1, int idx, int bpw_x2, int words) {
    const int rel_b1 = (idx >> 1) * bpw_x2 + ((idx & 1) ? bpw_x2 : (bpw_x2 >> 1));
    const int rel_b0 = rel_b1 - 16;
    const int i0     = (rel_b0 < 0) ? (words - 1) : (rel_b0 >> 5);
    const int i1     = (rel_b1 - 1) >> 5;
    const uint32_t s0 = static_cast<uint32_t>((-rel_b1) & 31);
    const uint32_t wi1 = exl3_shfl_tile_word(w0, w1, i1, words);
    const uint32_t wi0 = exl3_shfl_tile_word(w0, w1, i0, words);
    return exl3_shf_r(wi1, wi0, s0) & 0xFFFFu;
}

// Unified 3-word register warp-shuffle decoder for ALL bpw_x2 in [2..12] (1.0..6.0 bpw):
// replaces 16..32 per-state shuffles with 3 consecutive word shuffles + 2 funnel shifts (0-ULP bit-exact).
__device__ __forceinline__ void exl3_decode_lane_tile_3word(
    uint32_t cur_a, uint32_t cur_b, int lane, int bpw_x2, int words, uint8_t cb_id,
    uint32_t& b_l0, uint32_t& b_l1, uint32_t& b_r0, uint32_t& b_r1) {
    if (bpw_x2 <= 12) {
        const int b_end = 4 * bpw_x2 * (lane + 1);
        const int i2    = (b_end - 1) >> 5;
        const int i1    = (i2 == 0) ? (words - 1) : (i2 - 1);
        const int i0    = (i1 == 0) ? (words - 1) : (i1 - 1);
        const uint32_t w2 = exl3_shfl_tile_word(cur_a, cur_b, i2, words);
        const uint32_t w1 = exl3_shfl_tile_word(cur_a, cur_b, i1, words);
        const uint32_t w0 = exl3_shfl_tile_word(cur_a, cur_b, i0, words);
        const uint32_t sh = static_cast<uint32_t>((-b_end) & 31);
        const uint32_t lo32 = exl3_shf_r(w2, w1, sh);
        const uint32_t hi32 = exl3_shf_r(w1, w0, sh);
        const uint64_t u64  = (static_cast<uint64_t>(hi32) << 32) | static_cast<uint64_t>(lo32);
        const int h = (bpw_x2 + 1) >> 1;
        const int b2 = bpw_x2 << 1;
        const int b3 = b2 + bpw_x2;
        const uint32_t s0 = static_cast<uint32_t>(u64 >> (b3 + h)) & 0xFFFFu;
        const uint32_t s1 = static_cast<uint32_t>(u64 >> b3) & 0xFFFFu;
        const uint32_t s2 = static_cast<uint32_t>(u64 >> (b2 + h)) & 0xFFFFu;
        const uint32_t s3 = static_cast<uint32_t>(u64 >> b2) & 0xFFFFu;
        const uint32_t s4 = static_cast<uint32_t>(u64 >> (bpw_x2 + h)) & 0xFFFFu;
        const uint32_t s5 = static_cast<uint32_t>(u64 >> bpw_x2) & 0xFFFFu;
        const uint32_t s6 = static_cast<uint32_t>(u64 >> h) & 0xFFFFu;
        const uint32_t s7 = lo32 & 0xFFFFu;
        b_l0 = exl3_decode_cb_pair_t<-1>(s0, s1, cb_id);
        b_l1 = exl3_decode_cb_pair_t<-1>(s2, s3, cb_id);
        b_r0 = exl3_decode_cb_pair_t<-1>(s4, s5, cb_id);
        b_r1 = exl3_decode_cb_pair_t<-1>(s6, s7, cb_id);
        return;
    }
    const int base = lane << 3;
    const uint32_t s0 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 0, bpw_x2, words);
    const uint32_t s1 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 1, bpw_x2, words);
    b_l0 = exl3_decode_cb_pair_t<-1>(s0, s1, cb_id);
    const uint32_t s2 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 2, bpw_x2, words);
    const uint32_t s3 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 3, bpw_x2, words);
    b_l1 = exl3_decode_cb_pair_t<-1>(s2, s3, cb_id);
    const uint32_t s4 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 4, bpw_x2, words);
    const uint32_t s5 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 5, bpw_x2, words);
    b_r0 = exl3_decode_cb_pair_t<-1>(s4, s5, cb_id);
    const uint32_t s6 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 6, bpw_x2, words);
    const uint32_t s7 = exl3_extract_state_reg_generic(cur_a, cur_b, base + 7, bpw_x2, words);
    b_r1 = exl3_decode_cb_pair_t<-1>(s6, s7, cb_id);
}

// ---------------------------------------------------------------------------
// Register-Only 32-Thread Warp 128-Point Normalized Sylvester FWHT
// ---------------------------------------------------------------------------
// Thread `lane` in [0, 31] holds elements at indices {lane, lane+32, lane+64, lane+96}.
// Zero SMEM, zero __syncthreads(), 1-cycle DPP/permlanex16 on RDNA2/3/4 HIP!
template <int STRIDE>
__device__ __forceinline__ void exl3_warp_fwht_stage(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float o0 = exl3_shfl_xor_t<STRIDE>(v0);
    const float o1 = exl3_shfl_xor_t<STRIDE>(v1);
    const float o2 = exl3_shfl_xor_t<STRIDE>(v2);
    const float o3 = exl3_shfl_xor_t<STRIDE>(v3);
    if (lane & STRIDE) {
        v0 = o0 - v0;
        v1 = o1 - v1;
        v2 = o2 - v2;
        v3 = o3 - v3;
    } else {
        v0 = v0 + o0;
        v1 = v1 + o1;
        v2 = v2 + o2;
        v3 = v3 + o3;
    }
}

__device__ __forceinline__ void exl3_warp_fwht_128(float& v0, float& v1, float& v2, float& v3, int lane) {
    exl3_warp_fwht_stage<1>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<2>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<4>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<8>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<16>(v0, v1, v2, v3, lane);
    // Stage 5 (stride 32)
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    // Stage 6 (stride 64) + 1/sqrt(128) normalization
    v0 = (a0 + a2) * kExl3HadScale;
    v1 = (a1 + a3) * kExl3HadScale;
    v2 = (a0 - a2) * kExl3HadScale;
    v3 = (a1 - a3) * kExl3HadScale;
}

// Coalesced warp load of one 16x16 trellis tile (`4 * bpw_x2` uint32 words) into warp-private SMEM.
template <int BPW_X2>
__device__ __forceinline__ void exl3_load_tile_warp(const uint32_t* __restrict__ tile_gmem,
                                                    uint32_t* __restrict__ tile_smem,
                                                    int lane,
                                                    int rt_bpw_x2) {
    const int words = 4 * ((BPW_X2 > 0) ? BPW_X2 : rt_bpw_x2);
    if (lane < words) {
        tile_smem[lane] = tile_gmem[lane];
    }
    if constexpr (BPW_X2 == 0 || BPW_X2 > 8) {
        if (lane + 32 < words) {
            tile_smem[lane + 32] = tile_gmem[lane + 32];
        }
    }
    exl3_syncwarp();
}

// Decode lane's 8 weights in kExl3TensorCorePerm order into 4 packed half2 words:
//   b_l0 = {(r0, c0), (r0+1, c0)},  b_l1 = {(r0+8, c0), (r0+9, c0)}
//   b_r0 = {(r0, c1), (r0+1, c1)},  b_r1 = {(r0+8, c1), (r0+9, c1)}
template <int BPW_X2>
__device__ __forceinline__ void exl3_decode_lane_tile(const uint32_t* __restrict__ tile_smem,
                                                      int lane,
                                                      int rt_bpw_x2,
                                                      uint8_t cb_id,
                                                      uint32_t& b_l0,
                                                      uint32_t& b_l1,
                                                      uint32_t& b_r0,
                                                      uint32_t& b_r1) {
    const int base = lane << 3;
    const uint16_t s0 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 0, rt_bpw_x2);
    const uint16_t s1 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 1, rt_bpw_x2);
    const uint16_t s2 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 2, rt_bpw_x2);
    const uint16_t s3 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 3, rt_bpw_x2);
    const uint16_t s4 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 4, rt_bpw_x2);
    const uint16_t s5 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 5, rt_bpw_x2);
    const uint16_t s6 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 6, rt_bpw_x2);
    const uint16_t s7 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 7, rt_bpw_x2);
    b_l0 = exl3_decode_cb_pair(s0, s1, cb_id);
    b_l1 = exl3_decode_cb_pair(s2, s3, cb_id);
    b_r0 = exl3_decode_cb_pair(s4, s5, cb_id);
    b_r1 = exl3_decode_cb_pair(s6, s7, cb_id);
}

#if !defined(__HIPCC__)
// ---------------------------------------------------------------------------
// CUDA sm_80+ Tensor-Core MMA Path (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void exl3_mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3;
    (void) a0; (void) a1; (void) a2; (void) a3;
    (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ void exl3_mma_m16n8k16_f32_f16_t1(
    float& d0, float& d1,
    uint32_t a0, uint32_t a2,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float junk2, junk3;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %5}, "
        "{%7, %8}, "
        "{%0, %1, %9, %9};\n"
        : "+f"(d0), "+f"(d1), "=f"(junk2), "=f"(junk3)
        : "r"(a0), "r"(0u), "r"(a2),
          "r"(b0), "r"(b1), "f"(0.0f));
    (void) junk2;
    (void) junk3;
#else
    (void) d0; (void) d1; (void) a0; (void) a2; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint32_t exl3_ldg_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ void exl3_ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_addr));
#else
    (void) smem_addr;
    a0 = a1 = a2 = a3 = 0u;
#endif
}

// Register-only coalesced warp tile load + zero-SMEM bit extraction for BPW_X2 in {3, 4, 5, 6, 7, 8, 9, 10, 12}.
template <int BPW_X2>
constexpr bool kExl3RegTile = (BPW_X2 == 3 || BPW_X2 == 4 || BPW_X2 == 5 ||
                               BPW_X2 == 6 || BPW_X2 == 7 || BPW_X2 == 8 ||
                               BPW_X2 == 9 || BPW_X2 == 10 || BPW_X2 == 12);

template <int BPW_X2>
__device__ __forceinline__ Exl3RegTileWord<BPW_X2> exl3_load_tile_reg_lane(
    const uint32_t* __restrict__ tile_lane_ptr, int lane) {
    if constexpr (BPW_X2 == 12) {
        return {__ldg(tile_lane_ptr), (lane < 16) ? __ldg(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 10) {
        return {__ldg(tile_lane_ptr), (lane < 8) ? __ldg(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 9) {
        return {__ldg(tile_lane_ptr), (lane < 4) ? __ldg(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 8) {
        (void) lane;
        return {__ldg(tile_lane_ptr)};
    } else if constexpr (BPW_X2 == 7) {
        return {(lane < 28) ? __ldg(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 6) {
        return {(lane < 24) ? __ldg(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 5) {
        return {(lane < 20) ? __ldg(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 4) {
        return {(lane < 16) ? __ldg(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 3) {
        return {(lane < 12) ? __ldg(tile_lane_ptr) : 0u};
    } else {
        (void) tile_lane_ptr;
        (void) lane;
        return {0u};
    }
}

template <int BPW_X2>
__device__ __forceinline__ Exl3RegTileWord<BPW_X2> exl3_load_tile_reg_lane_cs(
    const uint32_t* __restrict__ tile_lane_ptr, int lane) {
    if constexpr (BPW_X2 == 12) {
        return {exl3_ldg_cs_u32(tile_lane_ptr), (lane < 16) ? exl3_ldg_cs_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 10) {
        return {exl3_ldg_cs_u32(tile_lane_ptr), (lane < 8) ? exl3_ldg_cs_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 9) {
        return {exl3_ldg_cs_u32(tile_lane_ptr), (lane < 4) ? exl3_ldg_cs_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 8) {
        (void) lane;
        return {exl3_ldg_cs_u32(tile_lane_ptr)};
    } else if constexpr (BPW_X2 == 7) {
        return {(lane < 28) ? exl3_ldg_cs_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 6) {
        return {(lane < 24) ? exl3_ldg_cs_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 5) {
        return {(lane < 20) ? exl3_ldg_cs_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 4) {
        return {(lane < 16) ? exl3_ldg_cs_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 3) {
        return {(lane < 12) ? exl3_ldg_cs_u32(tile_lane_ptr) : 0u};
    } else {
        (void) tile_lane_ptr;
        (void) lane;
        return {0u};
    }
}

template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_decode_lane_tile_reg(Exl3RegTileWord<BPW_X2> w_tile,
                                                          int lane,
                                                          uint8_t rt_cb_id,
                                                          uint32_t& b_l0,
                                                          uint32_t& b_l1,
                                                          uint32_t& b_r0,
                                                          uint32_t& b_r1) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (BPW_X2 == 12 || BPW_X2 == 10 || BPW_X2 == 9) {
        constexpr int kWords = 4 * BPW_X2;
        const int b_end = 4 * BPW_X2 * (lane + 1);
        const int i2 = (b_end - 1) >> 5;
        const int i1 = (i2 == 0) ? (kWords - 1) : (i2 - 1);
        const int i0 = (i1 == 0) ? (kWords - 1) : (i1 - 1);
        const uint32_t sh = static_cast<uint32_t>((-b_end) & 31);
        auto get_w = [&](int idx) -> uint32_t {
            const uint32_t va = __shfl_sync(0xFFFFFFFFu, w_tile.a, idx & 31);
            const uint32_t vb = __shfl_sync(0xFFFFFFFFu, w_tile.b, idx & 31);
            return (idx < 32) ? va : vb;
        };
        const uint32_t w2 = get_w(i2);
        const uint32_t w1 = get_w(i1);
        const uint32_t w0 = get_w(i0);
        const uint32_t u_lo = __funnelshift_r(w2, w1, sh);
        const uint32_t u_hi = __funnelshift_r(w1, w0, sh);
        if constexpr (BPW_X2 == 12) {
            const uint32_t u18 = __funnelshift_r(u_lo, u_hi, 18u);
            s0 = (u_hi >> 10) & 0xFFFFu;
            s1 = (u_hi >> 4) & 0xFFFFu;
            s2 = (u18 >> 12) & 0xFFFFu;
            s3 = (u18 >> 6) & 0xFFFFu;
            s4 = u18 & 0xFFFFu;
            s5 = (u_lo >> 12) & 0xFFFFu;
            s6 = (u_lo >> 6) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        } else if constexpr (BPW_X2 == 10) {
            const uint32_t u20 = __funnelshift_r(u_lo, u_hi, 20u);
            s0 = (u_hi >> 3) & 0xFFFFu;
            s1 = (u20 >> 10) & 0xFFFFu;
            s2 = (u20 >> 5) & 0xFFFFu;
            s3 = u20 & 0xFFFFu;
            s4 = (u_lo >> 15) & 0xFFFFu;
            s5 = (u_lo >> 10) & 0xFFFFu;
            s6 = (u_lo >> 5) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        } else {
            // BPW_X2 == 9
            const uint32_t u18 = __funnelshift_r(u_lo, u_hi, 18u);
            s0 = u_hi & 0xFFFFu;
            s1 = (u18 >> 9) & 0xFFFFu;
            s2 = (u18 >> 5) & 0xFFFFu;
            s3 = u18 & 0xFFFFu;
            s4 = (u_lo >> 14) & 0xFFFFu;
            s5 = (u_lo >> 9) & 0xFFFFu;
            s6 = (u_lo >> 5) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        }
    } else if constexpr (BPW_X2 == 8) {
        const uint32_t w = w_tile.a;
        const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w, (lane - 1) & 31);
        const uint32_t t0 = __funnelshift_r(w, w_prev, 20u);
        const uint32_t w4 = w >> 4;
        s0 = __byte_perm(t0, 0u, 0x4421u);
        s1 = (t0 >> 4) & 0xFFFFu;
        s2 = t0 & 0xFFFFu;
        s3 = w >> 16;
        s4 = __byte_perm(w4, 0u, 0x4421u);
        s5 = __byte_perm(w, 0u, 0x4421u);
        s6 = w4 & 0xFFFFu;
        s7 = w & 0xFFFFu;
    } else if constexpr (BPW_X2 == 7) {
        const uint32_t w = w_tile.a;
        const int i2 = (28 * lane + 27) >> 5;
        const int i1 = (i2 == 0) ? 27 : (i2 - 1);
        const int i0 = (i1 == 0) ? 27 : (i1 - 1);
        const uint32_t sh = static_cast<uint32_t>((-(28 * lane + 28)) & 31);
        const uint32_t w2 = __shfl_sync(0xFFFFFFFFu, w, i2);
        const uint32_t w1 = __shfl_sync(0xFFFFFFFFu, w, i1);
        const uint32_t w0 = __shfl_sync(0xFFFFFFFFu, w, i0);
        const uint32_t u_lo = __funnelshift_r(w2, w1, sh);
        const uint32_t u_hi = __funnelshift_r(w1, w0, sh);
        const uint32_t u18  = __funnelshift_r(u_lo, u_hi, 18u);
        s0 = (u18 >> 7) & 0xFFFFu;
        s1 = (u18 >> 3) & 0xFFFFu;
        s2 = u18 & 0xFFFFu;
        s3 = (u_lo >> 14) & 0xFFFFu;
        s4 = (u_lo >> 11) & 0xFFFFu;
        s5 = (u_lo >> 7) & 0xFFFFu;
        s6 = (u_lo >> 4) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 6) {
        const uint32_t w = w_tile.a;
        const int b_start = 24 * lane - 13;
        const int i_lo = (b_start < 0) ? 23 : (b_start >> 5);
        const int i_hi = (24 * lane + 23) >> 5;
        const uint32_t sh = static_cast<uint32_t>((-(24 * lane + 24)) & 31);
        const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, i_lo);
        const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, i_hi);
        const uint32_t u_lo = __funnelshift_r(w_hi, w_lo, sh);
        const uint32_t u_hi = w_lo >> sh;
        const uint32_t u12  = __funnelshift_r(u_lo, u_hi, 12u);
        s0 = (u12 >> 9) & 0xFFFFu;
        s1 = (u12 >> 6) & 0xFFFFu;
        s2 = (u12 >> 3) & 0xFFFFu;
        s3 = u12 & 0xFFFFu;
        s4 = (u_lo >> 9) & 0xFFFFu;
        s5 = (u_lo >> 6) & 0xFFFFu;
        s6 = (u_lo >> 3) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 5) {
        const uint32_t w = w_tile.a;
        const int b_start = 20 * lane - 14;
        const int i_lo = (b_start < 0) ? 19 : (b_start >> 5);
        const int i_hi = (20 * lane + 19) >> 5;
        const uint32_t base_shift = static_cast<uint32_t>((-(20 * lane + 20)) & 31);
        const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, i_lo);
        const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, i_hi);
        const uint32_t u_lo = __funnelshift_r(w_hi, w_lo, base_shift);
        const uint32_t u_hi = w_lo >> base_shift;
        const uint32_t u5   = u_lo >> 5;
        const uint32_t u10  = __funnelshift_r(u_lo, u_hi, 10u);
        s0 = __byte_perm(u10, 0u, 0x4421u);
        s1 = (u_lo >> 15) & 0xFFFFu;
        s2 = __byte_perm(u5, 0u, 0x4421u);
        s3 = u10 & 0xFFFFu;
        s4 = __byte_perm(u_lo, 0u, 0x4421u);
        s5 = u5 & 0xFFFFu;
        s6 = (u_lo >> 3) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 4) {
        const uint32_t w = w_tile.a;
        const int b_start = 16 * lane - 14;
        const int i_lo = (b_start < 0) ? 15 : (b_start >> 5);
        const int i_hi = (16 * lane + 15) >> 5;
        const uint32_t base_shift = static_cast<uint32_t>((-(16 * lane + 16)) & 31);
        const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, i_lo);
        const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, i_hi);
        const uint32_t u_lo = __funnelshift_r(w_hi, w_lo, base_shift);
        const uint32_t u2   = u_lo >> 2;
        const uint32_t u4   = u_lo >> 4;
        const uint32_t u6   = u_lo >> 6;
        s0 = __byte_perm(u6, 0u, 0x4421u);
        s1 = __byte_perm(u4, 0u, 0x4421u);
        s2 = __byte_perm(u2, 0u, 0x4421u);
        s3 = __byte_perm(u_lo, 0u, 0x4421u);
        s4 = u6 & 0xFFFFu;
        s5 = u4 & 0xFFFFu;
        s6 = u2 & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else {
        // BPW_X2 == 3
        const uint32_t w = w_tile.a;
        const int b_start = 12 * lane - 15;
        const int i_lo = (b_start < 0) ? 11 : (b_start >> 5);
        const int i_hi = (12 * lane + 11) >> 5;
        const uint32_t sh = static_cast<uint32_t>((-(12 * lane + 12)) & 31);
        const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, w, i_lo);
        const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, w, i_hi);
        const uint32_t u = __funnelshift_r(w_hi, w_lo, sh);
        s0 = (u >> 11) & 0xFFFFu;
        s1 = (u >> 9) & 0xFFFFu;
        s2 = __byte_perm(u, 0u, 0x4421u);
        s3 = (u >> 6) & 0xFFFFu;
        s4 = (u >> 5) & 0xFFFFu;
        s5 = (u >> 3) & 0xFFFFu;
        s6 = (u >> 2) & 0xFFFFu;
        s7 = u & 0xFFFFu;
    }
    b_l0 = exl3_decode_cb_pair_t<CB_ID>(s0, s1, rt_cb_id);
    b_l1 = exl3_decode_cb_pair_t<CB_ID>(s2, s3, rt_cb_id);
    b_r0 = exl3_decode_cb_pair_t<CB_ID>(s4, s5, rt_cb_id);
    b_r1 = exl3_decode_cb_pair_t<CB_ID>(s6, s7, rt_cb_id);
}

// Generic SMEM-backed tile decode with optional compile-time CB_ID specialization.
template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_decode_lane_tile_smem(const uint32_t* __restrict__ tile_smem,
                                                           int lane,
                                                           int rt_bpw_x2,
                                                           uint8_t rt_cb_id,
                                                           uint32_t& b_l0,
                                                           uint32_t& b_l1,
                                                           uint32_t& b_r0,
                                                           uint32_t& b_r1) {
    const int base = lane << 3;
    const uint32_t s0 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 0, rt_bpw_x2);
    const uint32_t s1 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 1, rt_bpw_x2);
    const uint32_t s2 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 2, rt_bpw_x2);
    const uint32_t s3 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 3, rt_bpw_x2);
    const uint32_t s4 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 4, rt_bpw_x2);
    const uint32_t s5 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 5, rt_bpw_x2);
    const uint32_t s6 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 6, rt_bpw_x2);
    const uint32_t s7 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 7, rt_bpw_x2);
    b_l0 = exl3_decode_cb_pair_t<CB_ID>(s0, s1, rt_cb_id);
    b_l1 = exl3_decode_cb_pair_t<CB_ID>(s2, s3, rt_cb_id);
    b_r0 = exl3_decode_cb_pair_t<CB_ID>(s4, s5, rt_cb_id);
    b_r1 = exl3_decode_cb_pair_t<CB_ID>(s6, s7, rt_cb_id);
}

// Single-chunk (128-K, 8 k-tiles) inner MMA step for 1 warp owning 1 N-tile (16 cols).
// Uses ldmatrix.x4 + continuous 2-tile register software pipelining across kc boundaries!
template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_mma_kchunk_1tile(
    uint32_t smem_a_base,
    const uint32_t*& tp,
    size_t tile_step,
    Exl3RegTileWord<BPW_X2>& w0,
    Exl3RegTileWord<BPW_X2>& w1,
    bool has_next_kc,
    uint32_t* __restrict__ tile_smem,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    float& dl0, float& dl1, float& dl2, float& dl3,
    float& dr0, float& dr1, float& dr2, float& dr3) {

    if constexpr (kExl3RegTile<BPW_X2>) {
#pragma unroll
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const Exl3RegTileWord<BPW_X2> w_cur = w0;
            w0 = w1;
            if (kt_loc < 6 || has_next_kc) {
                w1 = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
                tp += tile_step;
            }
            uint32_t a0, a1, a2, a3;
            exl3_ldmatrix_x4(a0, a1, a2, a3, smem_a_base + static_cast<uint32_t>(kt_loc << 5));

            uint32_t bl0, bl1, br0, br1;
            exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w_cur, lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, br0, br1);
        }
    } else {
        (void) w0; (void) w1; (void) has_next_kc;
#pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            uint32_t a0, a1, a2, a3;
            exl3_ldmatrix_x4(a0, a1, a2, a3, smem_a_base + static_cast<uint32_t>(kt_loc << 5));

            exl3_load_tile_warp<BPW_X2>(tp, tile_smem, lane, rt_bpw_x2);
            tp += tile_step;
            uint32_t bl0, bl1, br0, br1;
            exl3_decode_lane_tile_smem<BPW_X2, CB_ID>(tile_smem, lane, rt_bpw_x2, rt_cb_id, bl0, bl1, br0, br1);
            exl3_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, br0, br1);
        }
    }
}

// Polymorphic zero-SMEM register-pipelined 128-K MMA step (BPW_X2 == 0):
// Hoists (cb_id, rt_bpw_x2) dispatch OUTSIDE the 8-tile K-loop so each expert runs a #pragma unroll
// register-specialized inner loop for bpw_x2 in {3, 4, 5, 6, 7, 8, 9, 10, 12} with zero per-tile branches!
__device__ __forceinline__ void exl3_mma_kchunk_1tile_poly(
    uint32_t smem_a_base,
    const uint32_t*& tp,
    size_t tile_step,
    uint32_t& w0_a,
    uint32_t& w0_b,
    uint32_t& w1_a,
    uint32_t& w1_b,
    bool has_next_kc,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    float& dl0, float& dl1, float& dl2, float& dl3,
    float& dr0, float& dr1, float& dr2, float& dr3) {
    if (rt_cb_id == kExl3CbMul1) {
        const uint32_t* tp_lane = tp + lane;
        auto run_1w = [&](auto bpw_tag) {
            constexpr int B = decltype(bpw_tag)::value;
            Exl3RegTileWord<B> rw0{w0_a}, rw1{w1_a};
            exl3_mma_kchunk_1tile<B, kExl3CbMul1>(smem_a_base, tp_lane, tile_step, rw0, rw1, has_next_kc, nullptr, B, kExl3CbMul1, lane, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            w0_a = rw0.a;
            w1_a = rw1.a;
            tp = tp_lane - lane;
        };
        auto run_2w = [&](auto bpw_tag) {
            constexpr int B = decltype(bpw_tag)::value;
            Exl3RegTileWord<B> rw0{w0_a, w0_b}, rw1{w1_a, w1_b};
            exl3_mma_kchunk_1tile<B, kExl3CbMul1>(smem_a_base, tp_lane, tile_step, rw0, rw1, has_next_kc, nullptr, B, kExl3CbMul1, lane, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            w0_a = rw0.a; w0_b = rw0.b;
            w1_a = rw1.a; w1_b = rw1.b;
            tp = tp_lane - lane;
        };
        switch (rt_bpw_x2) {
            case 3:  run_1w(std::integral_constant<int, 3>{});  return;
            case 4:  run_1w(std::integral_constant<int, 4>{});  return;
            case 5:  run_1w(std::integral_constant<int, 5>{});  return;
            case 6:  run_1w(std::integral_constant<int, 6>{});  return;
            case 7:  run_1w(std::integral_constant<int, 7>{});  return;
            case 8:  run_1w(std::integral_constant<int, 8>{});  return;
            case 9:  run_2w(std::integral_constant<int, 9>{});  return;
            case 10: run_2w(std::integral_constant<int, 10>{}); return;
            case 12: run_2w(std::integral_constant<int, 12>{}); return;
            default: break;
        }
    }
    const int words = 4 * rt_bpw_x2;
    const bool lo_lane = (lane < words);
    const bool hi_lane = (words > 32) && (lane + 32 < words);
#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        const uint32_t cur_a = w0_a;
        const uint32_t cur_b = w0_b;
        w0_a = w1_a;
        w0_b = w1_b;
        if (kt_loc < 6 || has_next_kc) {
            w1_a = lo_lane ? __ldg(tp + lane) : 0u;
            w1_b = hi_lane ? __ldg(tp + lane + 32) : 0u;
            tp += tile_step;
        }
        uint32_t a0, a1, a2, a3;
        exl3_ldmatrix_x4(a0, a1, a2, a3, smem_a_base + static_cast<uint32_t>(kt_loc << 5));

        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_3word(cur_a, cur_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
        exl3_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, br0, br1);
    }
}

// Decode Kernel 1 (CUDA sm_80+): Split-Gate/Up + Intra-CTA 2-Way Split-K + In-CTA H_128 + svh
// Grid: (n_ff / 128, gy, 2) [or z=1 twice for mixed bpw_g != bpw_u], Block: 512 threads (16 warps).
// Warps 0..7 = K-half 0 (8 N-tiles), Warps 8..15 = K-half 1 (8 N-tiles).
// Zero cudaMemsetAsync, zero atomicAdd, zero separate epilogue kernel!
// Only 8 float accumulators per thread -> <= 64 regs (2 CTAs/SM = 32 warps/SM), STACK:0 LOCAL:0!
template <int BPW_X2>
__global__ void __launch_bounds__(512, (kExl3RegTile<BPW_X2> || BPW_X2 == 0) ? 2 : 1)
exl3_gu_512_kernel(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups,
                   const int32_t* __restrict__ ent_tok,
                   const float* __restrict__ x_f32,
                   int n_embd,
                   int n_ff,
                   int proj_fixed,
                   float* __restrict__ gate_out,
                   float* __restrict__ up_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kNoTileSmem = kExl3RegTile<BPW_X2> || (BPW_X2 == 0);
    constexpr int kSrotStride = 136;  // 128 + 8 half padding (16-byte aligned rows, bank-conflict free)
    constexpr int kEpStride   = 132;  // 128 + 4 float padding (bank-conflict free scatter)
    union SmemUnion {
        struct {
            uint16_t xrot[2][16][kSrotStride];  // 8,704 B
            uint32_t tile[kNoTileSmem ? 1 : 16][kNoTileSmem ? 1 : 64];
        } kphase;
        float ep[16][kEpStride];                // 8,448 B
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..15
    const int kh      = warp >> 3;      // 0..1 (intra-CTA K-half)
    const int nt_loc  = warp & 7;       // 0..7 (N-tile within 128-wide block)
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int ng      = *n_groups;

    const int proj    = (proj_fixed < 0) ? static_cast<int>(blockIdx.z) : proj_fixed;
    const int n_kc_h  = (n_kc + 1) >> 1;
    const int kc0     = (kh == 0) ? 0 : n_kc_h;
    const int kc1     = (kh == 0) ? n_kc_h : n_kc;

    const int nt   = (n_blk << 3) + nt_loc;
    const int r_lo = groupID;
    const int r_hi = groupID + 8;
    const int c0   = (nt_loc << 4) + (tid_g << 1);
    float* out_base = (proj == 0) ? gate_out : up_out;
    const uint32_t smem_a_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.kphase.xrot[kh][lane & 15][(lane >> 4) << 3]));

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw       = (BPW_X2 > 0) ? BPW_X2 : static_cast<int>(hdr->bpw_x2[proj]);
        const int words     = 4 * bpw;

        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));
        const uint16_t* suh     = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]);
        const uint16_t* svh     = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
        const size_t tile_step  = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += 16) {
            const int chunk_tok = (e1 - e_base < 16) ? (e1 - e_base) : 16;

            // Zero unused rows [chunk_tok..15] of BOTH xrot[0] and xrot[1] once per chunk (1 STS.128/thread!)
            if (chunk_tok < 16) {
                const int half_id = tid >> 8;        // 0..1
                const int sub_tid = tid & 255;       // 0..255
                const int row     = sub_tid >> 4;    // 0..15
                const int vec     = sub_tid & 15;    // 0..15
                if (row >= chunk_tok) {
                    reinterpret_cast<uint4*>(&sm.kphase.xrot[half_id][row][0])[vec] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
            float dr0 = 0.0f, dr1 = 0.0f, dr2 = 0.0f, dr3 = 0.0f;

            const uint32_t* tp = mat_u32 +
                (static_cast<size_t>(kc0 << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
                static_cast<size_t>(words) + (kExl3RegTile<BPW_X2> ? lane : 0);

            Exl3RegTileWord<BPW_X2> w0{}, w1{};
            uint32_t w0_a = 0u, w0_b = 0u, w1_a = 0u, w1_b = 0u;
            if (!is_la) {
                if constexpr (kExl3RegTile<BPW_X2>) {
                    (void) w0_a; (void) w0_b; (void) w1_a; (void) w1_b;
                    if (kc0 < kc1) {
                        w0 = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
                        tp += tile_step;
                        w1 = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
                        tp += tile_step;
                    }
                } else if constexpr (BPW_X2 == 0) {
                    if (kc0 < kc1) {
                        const bool lo_lane = (lane < words);
                        const bool hi_lane = (words > 32) && (lane + 32 < words);
                        w0_a = lo_lane ? __ldg(tp + lane) : 0u;
                        w0_b = hi_lane ? __ldg(tp + lane + 32) : 0u;
                        tp += tile_step;
                        w1_a = lo_lane ? __ldg(tp + lane) : 0u;
                        w1_b = hi_lane ? __ldg(tp + lane + 32) : 0u;
                        tp += tile_step;
                    }
                } else {
                    (void) w0_a; (void) w0_b; (void) w1_a; (void) w1_b;
                }
            }

            for (int ki = 0; ki < n_kc_h; ++ki) {
                if (ki > 0) __syncthreads();
                const int kc = kc0 + ki;
                const bool active_kc = (kc < kc1);

                if (active_kc && nt_loc < chunk_tok) {
                    const int k_off = kc << 7;
                    const float s0 = exl3_f16_load(suh + k_off + lane);
                    const float s1 = exl3_f16_load(suh + k_off + lane + 32);
                    const float s2 = exl3_f16_load(suh + k_off + lane + 64);
                    const float s3 = exl3_f16_load(suh + k_off + lane + 96);

                    for (int t = nt_loc; t < chunk_tok; t += 8) {
                        const float* xt = x_f32 + static_cast<size_t>(ent_tok[e_base + t]) * static_cast<size_t>(n_embd) + k_off;
                        float v0 = xt[lane] * s0;
                        float v1 = xt[lane + 32] * s1;
                        float v2 = xt[lane + 64] * s2;
                        float v3 = xt[lane + 96] * s3;
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        sm.kphase.xrot[kh][t][lane]      = exl3_f32_to_f16_bits(v0);
                        sm.kphase.xrot[kh][t][lane + 32] = exl3_f32_to_f16_bits(v1);
                        sm.kphase.xrot[kh][t][lane + 64] = exl3_f32_to_f16_bits(v2);
                        sm.kphase.xrot[kh][t][lane + 96] = exl3_f32_to_f16_bits(v3);
                    }
                }
                __syncthreads();

                if (active_kc) {
                    if (is_la) {
                        const uint32_t* unit_u32 = mat_u32 + exl3_la_unit_u32_offset(n_blk, kc, nt_loc, n_kc, bpw);
#pragma unroll 1
                        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                            uint32_t a0, a1, a2, a3;
                            exl3_ldmatrix_x4(a0, a1, a2, a3, smem_a_base + static_cast<uint32_t>(kt_loc << 5));
                            uint32_t bl0, bl1, br0, br1;
                            detail_la::la_load_decode_tile_generic(unit_u32, kt_loc, lane, bpw, cb_id, bl0, bl1, br0, br1);
                            exl3_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, bl0, bl1);
                            exl3_mma_m16n8k16_f32_f16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, br0, br1);
                        }
                    } else {
                        const bool has_next_kc = (kc + 1 < kc1);
                        if constexpr (kExl3RegTile<BPW_X2>) {
                            if (cb_id == kExl3CbMul1) {
                                exl3_mma_kchunk_1tile<BPW_X2, kExl3CbMul1>(
                                    smem_a_base, tp, tile_step, w0, w1, has_next_kc, nullptr, bpw, cb_id, lane,
                                    dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                            } else {
                                exl3_mma_kchunk_1tile<BPW_X2, -1>(
                                    smem_a_base, tp, tile_step, w0, w1, has_next_kc, nullptr, bpw, cb_id, lane,
                                    dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                            }
                        } else if constexpr (BPW_X2 == 0) {
                            exl3_mma_kchunk_1tile_poly(
                                smem_a_base, tp, tile_step, w0_a, w0_b, w1_a, w1_b, has_next_kc, bpw, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        } else {
                            exl3_mma_kchunk_1tile<BPW_X2, -1>(
                                smem_a_base, tp, tile_step, w0, w1, has_next_kc, sm.kphase.tile[warp], bpw, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        }
                    }
                }
            }

            // Reduce K-half 0 + K-half 1 in sm.ep, then all 16 warps run H_128 + svh in 1 single pass!
            __syncthreads();
            if (kh == 0) {
                if (r_lo < chunk_tok) {
                    sm.ep[r_lo][c0 + 0] = dl0; sm.ep[r_lo][c0 + 1] = dl1;
                    sm.ep[r_lo][c0 + 8] = dr0; sm.ep[r_lo][c0 + 9] = dr1;
                }
                if (r_hi < chunk_tok) {
                    sm.ep[r_hi][c0 + 0] = dl2; sm.ep[r_hi][c0 + 1] = dl3;
                    sm.ep[r_hi][c0 + 8] = dr2; sm.ep[r_hi][c0 + 9] = dr3;
                }
            }
            __syncthreads();
            if (kh == 1) {
                if (r_lo < chunk_tok) {
                    sm.ep[r_lo][c0 + 0] += dl0; sm.ep[r_lo][c0 + 1] += dl1;
                    sm.ep[r_lo][c0 + 8] += dr0; sm.ep[r_lo][c0 + 9] += dr1;
                }
                if (r_hi < chunk_tok) {
                    sm.ep[r_hi][c0 + 0] += dl2; sm.ep[r_hi][c0 + 1] += dl3;
                    sm.ep[r_hi][c0 + 8] += dr2; sm.ep[r_hi][c0 + 9] += dr3;
                }
            }
            __syncthreads();

            if (warp < chunk_tok) {
                const float sv0 = exl3_f16_load(svh + lane);
                const float sv1 = exl3_f16_load(svh + lane + 32);
                const float sv2 = exl3_f16_load(svh + lane + 64);
                const float sv3 = exl3_f16_load(svh + lane + 96);

                float v0 = sm.ep[warp][lane];
                float v1 = sm.ep[warp][lane + 32];
                float v2 = sm.ep[warp][lane + 64];
                float v3 = sm.ep[warp][lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);

                float* dst = out_base + static_cast<size_t>(e_base + warp) * static_cast<size_t>(n_ff) + n_base;
                dst[lane]      = v0 * sv0;
                dst[lane + 32] = v1 * sv1;
                dst[lane + 64] = v2 * sv2;
                dst[lane + 96] = v3 * sv3;
            }
            __syncthreads();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok;
    (void) x_f32; (void) n_embd; (void) n_ff; (void) proj_fixed;
    (void) gate_out; (void) up_out;
#endif
}

// Decode Kernel 2 (CUDA sm_80+): Fused SwiGLU/GeGLU + Down Projection
// Reads L2-hot `gate_in` & `up_in` directly and fuses `act(gate, up) * suh_d` into the input FWHT!
// Grid: (n_embd / 128, gy), Block: 256 threads (8 warps, 1 N-tile/warp), SMEM: 8.4 KiB (union).
// Only 8 float accumulators per thread -> high occupancy & STACK:0 LOCAL:0!
template <int BPW_D_X2>
__global__ void __launch_bounds__(256, kExl3RegTile<BPW_D_X2> ? 4 : 3)
exl3_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                 const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups,
                 const int32_t* __restrict__ ent_dst,
                 const float* __restrict__ gate_in,
                 const float* __restrict__ up_in,
                 int n_embd,
                 int n_ff,
                 int act,
                 float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool kNoTileSmem = kExl3RegTile<BPW_D_X2> || (BPW_D_X2 == 0);
    constexpr int kSrotStride = 136;
    constexpr int kEpStride   = 132;
    union SmemUnion {
        struct {
            uint16_t xrot[16][kSrotStride];  // 4,352 B
            uint32_t tile[kNoTileSmem ? 1 : 8][kNoTileSmem ? 1 : 64];
        } kphase;
        float ep[16][kEpStride];             // 8,448 B
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;
    const int ng      = *n_groups;

    const int nt   = (n_blk << 3) + warp;
    const int r_lo = groupID;
    const int r_hi = groupID + 8;
    const uint32_t smem_a_base = static_cast<uint32_t>(
        __cvta_generic_to_shared(&sm.kphase.xrot[lane & 15][(lane >> 4) << 3]));

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
        const int words_d   = 4 * bpw_d;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const uint16_t* suh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
        const uint16_t* svh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
        const size_t tile_step   = static_cast<size_t>(n_tiles) * static_cast<size_t>(words_d);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += 16) {
            const int chunk_tok = (e1 - e_base < 16) ? (e1 - e_base) : 16;

            if (chunk_tok < 16) {
                const int row = tid >> 4;
                const int vec = tid & 15;
                if (row >= chunk_tok) {
                    reinterpret_cast<uint4*>(&sm.kphase.xrot[row][0])[vec] = make_uint4(0u, 0u, 0u, 0u);
                }
            }

            float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
            float dr0 = 0.0f, dr1 = 0.0f, dr2 = 0.0f, dr3 = 0.0f;

            const uint32_t* tp = down_u32 +
                static_cast<size_t>(nt) * static_cast<size_t>(words_d) + (kExl3RegTile<BPW_D_X2> ? lane : 0);

            Exl3RegTileWord<BPW_D_X2> w0{}, w1{};
            uint32_t w0_a = 0u, w0_b = 0u, w1_a = 0u, w1_b = 0u;
            if (!is_la) {
                if constexpr (kExl3RegTile<BPW_D_X2>) {
                    (void) w0_a; (void) w0_b; (void) w1_a; (void) w1_b;
                    w0 = exl3_load_tile_reg_lane<BPW_D_X2>(tp, lane);
                    tp += tile_step;
                    w1 = exl3_load_tile_reg_lane<BPW_D_X2>(tp, lane);
                    tp += tile_step;
                } else if constexpr (BPW_D_X2 == 0) {
                    const bool lo_lane = (lane < words_d);
                    const bool hi_lane = (words_d > 32) && (lane + 32 < words_d);
                    w0_a = lo_lane ? __ldg(tp + lane) : 0u;
                    w0_b = hi_lane ? __ldg(tp + lane + 32) : 0u;
                    tp += tile_step;
                    w1_a = lo_lane ? __ldg(tp + lane) : 0u;
                    w1_b = hi_lane ? __ldg(tp + lane + 32) : 0u;
                    tp += tile_step;
                } else {
                    (void) w0_a; (void) w0_b; (void) w1_a; (void) w1_b;
                }
            }

            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                const int k_off = kc << 7;

                if (warp < chunk_tok) {
                    const float sd0 = exl3_f16_load(suh_d + k_off + lane);
                    const float sd1 = exl3_f16_load(suh_d + k_off + lane + 32);
                    const float sd2 = exl3_f16_load(suh_d + k_off + lane + 64);
                    const float sd3 = exl3_f16_load(suh_d + k_off + lane + 96);

                    for (int t = warp; t < chunk_tok; t += 8) {
                        const size_t h_off = static_cast<size_t>(e_base + t) * static_cast<size_t>(n_ff) + static_cast<size_t>(k_off);
                        const float* gt = gate_in + h_off;
                        const float* ut = up_in   + h_off;
                        float v0 = exl3_apply_act(gt[lane],      ut[lane],      act) * sd0;
                        float v1 = exl3_apply_act(gt[lane + 32], ut[lane + 32], act) * sd1;
                        float v2 = exl3_apply_act(gt[lane + 64], ut[lane + 64], act) * sd2;
                        float v3 = exl3_apply_act(gt[lane + 96], ut[lane + 96], act) * sd3;
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        sm.kphase.xrot[t][lane]      = exl3_f32_to_f16_bits(v0);
                        sm.kphase.xrot[t][lane + 32] = exl3_f32_to_f16_bits(v1);
                        sm.kphase.xrot[t][lane + 64] = exl3_f32_to_f16_bits(v2);
                        sm.kphase.xrot[t][lane + 96] = exl3_f32_to_f16_bits(v3);
                    }
                }
                __syncthreads();

                if (is_la) {
                    const uint32_t* unit_u32 = down_u32 + exl3_la_unit_u32_offset(n_blk, kc, warp, n_kc, bpw_d);
#pragma unroll 1
                    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                        uint32_t a0, a1, a2, a3;
                        exl3_ldmatrix_x4(a0, a1, a2, a3, smem_a_base + static_cast<uint32_t>(kt_loc << 5));
                        uint32_t bl0, bl1, br0, br1;
                        detail_la::la_load_decode_tile_generic(unit_u32, kt_loc, lane, bpw_d, cb_id, bl0, bl1, br0, br1);
                        exl3_mma_m16n8k16_f32_f16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, bl0, bl1);
                        exl3_mma_m16n8k16_f32_f16(dr0, dr1, dr2, dr3, a0, a1, a2, a3, br0, br1);
                    }
                } else {
                    const bool has_next_kc = (kc + 1 < n_kc);
                    if constexpr (kExl3RegTile<BPW_D_X2>) {
                        if (cb_id == kExl3CbMul1) {
                            exl3_mma_kchunk_1tile<BPW_D_X2, kExl3CbMul1>(
                                smem_a_base, tp, tile_step, w0, w1, has_next_kc, nullptr, bpw_d, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        } else {
                            exl3_mma_kchunk_1tile<BPW_D_X2, -1>(
                                smem_a_base, tp, tile_step, w0, w1, has_next_kc, nullptr, bpw_d, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        }
                    } else if constexpr (BPW_D_X2 == 0) {
                        exl3_mma_kchunk_1tile_poly(
                            smem_a_base, tp, tile_step, w0_a, w0_b, w1_a, w1_b, has_next_kc, bpw_d, cb_id, lane,
                            dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    } else {
                        exl3_mma_kchunk_1tile<BPW_D_X2, -1>(
                            smem_a_base, tp, tile_step, w0, w1, has_next_kc, sm.kphase.tile[warp], bpw_d, cb_id, lane,
                            dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    }
                }
            }

            __syncthreads();
            const int c0 = (warp << 4) + (tid_g << 1);
            if (r_lo < chunk_tok) {
                sm.ep[r_lo][c0 + 0] = dl0; sm.ep[r_lo][c0 + 1] = dl1;
                sm.ep[r_lo][c0 + 8] = dr0; sm.ep[r_lo][c0 + 9] = dr1;
            }
            if (r_hi < chunk_tok) {
                sm.ep[r_hi][c0 + 0] = dl2; sm.ep[r_hi][c0 + 1] = dl3;
                sm.ep[r_hi][c0 + 8] = dr2; sm.ep[r_hi][c0 + 9] = dr3;
            }
            __syncthreads();

            if (warp < chunk_tok) {
                const float vd_s0 = exl3_f16_load(svh_d + lane);
                const float vd_s1 = exl3_f16_load(svh_d + lane + 32);
                const float vd_s2 = exl3_f16_load(svh_d + lane + 64);
                const float vd_s3 = exl3_f16_load(svh_d + lane + 96);

                for (int t = warp; t < chunk_tok; t += 8) {
                    float v0 = sm.ep[t][lane];
                    float v1 = sm.ep[t][lane + 32];
                    float v2 = sm.ep[t][lane + 64];
                    float v3 = sm.ep[t][lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);

                    float* dst = out + static_cast<size_t>(ent_dst[e_base + t]) * static_cast<size_t>(n_embd) + n_base;
                    dst[lane]      = v0 * vd_s0;
                    dst[lane + 32] = v1 * vd_s1;
                    dst[lane + 64] = v2 * vd_s2;
                    dst[lane + 96] = v3 * vd_s3;
                }
            }
            __syncthreads();
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst;
    (void) gate_in; (void) up_in; (void) n_embd; (void) n_ff; (void) act; (void) out;
#endif
}

// ---------------------------------------------------------------------------
// Dedicated CUDA T=1 Decode Kernels (Super-Chunk 1-Barrier FWHT + 4-Tile Ring
// Buffer + ld.global.cs + Row-0 LDS.32 MMA + Optional External Split-K + PDL)
// ---------------------------------------------------------------------------
template <int BPW_X2, int CB_ID, bool IS_POLY = false>
__device__ __forceinline__ void exl3_t1_mma_kloop_reg(
    const uint32_t* __restrict__ xrot_u32,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& dl0, float& dl1,
    float& dr0, float& dr1) {
    // n_kt is always a positive multiple of 8 (each 128-K chunk = 8 tiles).
    int ld = lane;
    if constexpr (IS_POLY) {
        asm volatile("" : "+r"(ld));
    }
    const uint32_t* tp_lane = tp + lane;
    Exl3RegTileWord<BPW_X2> w0 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w1 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w2 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w3 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;

    const int kt_main = n_kt - 4;
#pragma unroll 1
    for (int kt = 0; kt < kt_main; kt += 4) {
        uint32_t bl0, bl1, br0, br1;
        {
            exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
            w0 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 0) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 0) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
        {
            exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
            w1 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 1) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 1) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
        {
            exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
            w2 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 2) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 2) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
        {
            exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
            w3 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 3) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 3) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
    }
    uint32_t bl0, bl1, br0, br1;
    {
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 0) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 0) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
    {
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 1) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 1) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
    {
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 2) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 2) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
    {
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 3) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 3) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
}

__device__ __forceinline__ void exl3_t1_mma_kloop_generic(
    const uint32_t* __restrict__ xrot_u32,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& dl0, float& dl1,
    float& dr0, float& dr1) {
    const int words = 4 * rt_bpw_x2;
    const bool lo_lane = (lane < words);
    const bool hi_lane = (words > 32) && (lane + 32 < words);
    uint32_t w0_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
    uint32_t w0_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
    tp += tile_step;
    uint32_t w1_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
    uint32_t w1_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
    tp += tile_step;
    const int kt_main = n_kt - 2;
#pragma unroll 1
    for (int kt = 0; kt < kt_main; kt += 2) {
        uint32_t bl0, bl1, br0, br1;
        {
            exl3_decode_lane_tile_3word(w0_a, w0_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
            w0_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
            w0_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
            tp += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 0) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 0) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
        {
            exl3_decode_lane_tile_3word(w1_a, w1_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
            w1_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
            w1_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
            tp += tile_step;
            const uint32_t a0 = xrot_u32[((kt + 1) << 3) + tid_g];
            const uint32_t a2 = xrot_u32[((kt + 1) << 3) + tid_g + 4];
            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
        }
    }
    uint32_t bl0, bl1, br0, br1;
    {
        exl3_decode_lane_tile_3word(w0_a, w0_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 0) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 0) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
    {
        exl3_decode_lane_tile_3word(w1_a, w1_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
        const uint32_t a0 = xrot_u32[((kt_main + 1) << 3) + tid_g];
        const uint32_t a2 = xrot_u32[((kt_main + 1) << 3) + tid_g + 4];
        exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
    }
}

template <int BPW_X2>
__device__ __forceinline__ void exl3_t1_mma_kloop_dispatch(
    const uint32_t* __restrict__ xrot_u32,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& dl0, float& dl1,
    float& dr0, float& dr1) {
    if constexpr (kExl3RegTile<BPW_X2>) {
        if (rt_cb_id == kExl3CbMul1) {
            exl3_t1_mma_kloop_reg<BPW_X2, kExl3CbMul1>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
        } else {
            exl3_t1_mma_kloop_reg<BPW_X2, -1>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
        }
    } else if constexpr (BPW_X2 == 0) {
        if (rt_cb_id == kExl3CbMul1) {
            switch (rt_bpw_x2) {
                case 3: exl3_t1_mma_kloop_reg<3, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 4: exl3_t1_mma_kloop_reg<4, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 5: exl3_t1_mma_kloop_reg<5, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 6: exl3_t1_mma_kloop_reg<6, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 7: exl3_t1_mma_kloop_reg<7, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 8: exl3_t1_mma_kloop_reg<8, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 9: exl3_t1_mma_kloop_reg<9, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 10: exl3_t1_mma_kloop_reg<10, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                case 12: exl3_t1_mma_kloop_reg<12, kExl3CbMul1, true>(xrot_u32, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1); return;
                default: break;
            }
        }
        exl3_t1_mma_kloop_generic(xrot_u32, tp, tile_step, n_kt, rt_bpw_x2, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
    } else {
        exl3_t1_mma_kloop_generic(xrot_u32, tp, tile_step, n_kt, BPW_X2, rt_cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
    }
}

// Dedicated CUDA T=1 GU Kernel:
//   - INTRA_SPLITK == true  (split_k == 1): 512t (16 warps, intra-CTA 2-way split-K), 1-barrier super-chunk FWHT
//     over xrot[2048] (4 KiB SMEM), 4-tile register ring buffer + ld.global.cs + row-0 LDS.32 MMA + H_128 * svh.
//   - INTRA_SPLITK == false (split_k > 1):  256t (8 warps), external split-K over grid.z = 2 * split_k, writes
//     raw pre-H_128 partials into disjoint scratch slices (zero atomics, 100% deterministic; Down reduces + H_128).
template <int BPW_X2, bool INTRA_SPLITK>
__global__ void __launch_bounds__(INTRA_SPLITK ? 512 : 256, INTRA_SPLITK ? 2 : 4)
exl3_gu_t1_kernel(const unsigned long long* grp_ptr_,
                  const int32_t* grp_start_,
                  const int32_t* n_groups_,
                  const int32_t* ent_tok_,
                  const float* x_f32_,
                  int n_embd,
                  int n_ff,
                  int proj_fixed,
                  int split_k,
                  size_t stride_f_floats,
                  float* gate_out_,
                  float* up_out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_tok   = ent_tok_;
    const float*              STRATA_PDL_RESTRICT x_f32     = x_f32_;
    float*                    STRATA_PDL_RESTRICT gate_out  = gate_out_;
    float*                    STRATA_PDL_RESTRICT up_out    = up_out_;

    constexpr int kSuper = 16;  // 2048 FP16 = 4,096 B SMEM (covers full n_embd=2048 in 1 shot!)
    union SmemT1Gu {
        uint16_t xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1Gu sm;

    constexpr int kNumWarps = INTRA_SPLITK ? 16 : 8;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int kh      = INTRA_SPLITK ? (warp >> 3) : 0;
    const int nt_loc  = warp & 7;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int nt      = (n_blk << 3) + nt_loc;
    const int c0      = (nt_loc << 4) + (tid_g << 1);

    const int proj     = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) / split_k) : proj_fixed;
    const int split_id = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) % split_k) : static_cast<int>(blockIdx.z);
    const int n_kc_sp  = (split_k > 1) ? (n_kc / split_k) : n_kc;
    const int kc_begin = split_id * n_kc_sp;
    const int kc_end   = kc_begin + n_kc_sp;
    float* out_base    = ((proj == 0) ? gate_out : up_out) + static_cast<size_t>(split_id) * stride_f_floats;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw       = (BPW_X2 > 0) ? BPW_X2 : static_cast<int>(hdr->bpw_x2[proj]);
        const int words     = 4 * bpw;

        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));
        const uint16_t* suh     = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]);
        const uint16_t* svh     = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
        const size_t tile_step  = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float dl0 = 0.0f, dl1 = 0.0f, dr0 = 0.0f, dr1 = 0.0f;
            const float* xt_base = x_f32 + static_cast<size_t>(ent_tok[e]) * static_cast<size_t>(n_embd);

            for (int kc_base = kc_begin; kc_base < kc_end; kc_base += kSuper) {
                if (kc_base > kc_begin) __syncthreads();
                const int n_kc_cur = (kc_end - kc_base < kSuper) ? (kc_end - kc_base) : kSuper;

                for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += kNumWarps) {
                    const int k_off = (kc_base + kc_loc) << 7;
                    const float* xt = xt_base + k_off;
                    float v0 = xt[lane]      * exl3_f16_load(suh + k_off + lane);
                    float v1 = xt[lane + 32] * exl3_f16_load(suh + k_off + lane + 32);
                    float v2 = xt[lane + 64] * exl3_f16_load(suh + k_off + lane + 64);
                    float v3 = xt[lane + 96] * exl3_f16_load(suh + k_off + lane + 96);
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    const int loc_off = kc_loc << 7;
                    sm.xrot[loc_off + lane]      = exl3_f32_to_f16_bits(v0);
                    sm.xrot[loc_off + lane + 32] = exl3_f32_to_f16_bits(v1);
                    sm.xrot[loc_off + lane + 64] = exl3_f32_to_f16_bits(v2);
                    sm.xrot[loc_off + lane + 96] = exl3_f32_to_f16_bits(v3);
                }
                __syncthreads();

                int kc_loc0 = 0;
                int n_kc_my = n_kc_cur;
                if constexpr (INTRA_SPLITK) {
                    const int kc_mid = (n_kc_cur + 1) >> 1;
                    kc_loc0 = (kh == 0) ? 0 : kc_mid;
                    n_kc_my = (kh == 0) ? kc_mid : (n_kc_cur - kc_mid);
                }
                if (n_kc_my > 0) {
                    const uint32_t* xrot_u32 = reinterpret_cast<const uint32_t*>(sm.xrot) + (kc_loc0 << 6);
                    if (is_la) {
                        const uint32_t* unit_p = mat_u32 + exl3_la_unit_u32_offset(n_blk, kc_base + kc_loc0, nt_loc, n_kc, bpw);
                        const size_t st_step = exl3_la_supertile_u32_words(bpw);
#pragma unroll 1
                        for (int kci = 0; kci < n_kc_my; ++kci) {
#pragma unroll 1
                            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                                uint32_t bl0, bl1, br0, br1;
                                detail_la::la_load_decode_tile_generic(unit_p, kt_loc, lane, bpw, cb_id, bl0, bl1, br0, br1);
                                const int kt = (kci << 3) + kt_loc;
                                const uint32_t a0 = xrot_u32[(kt << 3) + tid_g];
                                const uint32_t a2 = xrot_u32[(kt << 3) + tid_g + 4];
                                exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
                                exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
                            }
                            unit_p += st_step;
                        }
                    } else {
                        const uint32_t* tp = mat_u32 +
                            (static_cast<size_t>((kc_base + kc_loc0) << 3) * static_cast<size_t>(n_tiles) +
                             static_cast<size_t>(nt)) * static_cast<size_t>(words);
                        exl3_t1_mma_kloop_dispatch<BPW_X2>(
                            xrot_u32, tp, tile_step, n_kc_my << 3, bpw, cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
                    }
                }
            }

            float* dst = out_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff) + n_base;
            if constexpr (INTRA_SPLITK) {
                __syncthreads();
                if (kh == 0 && groupID == 0) {
                    sm.ep[c0 + 0] = dl0; sm.ep[c0 + 1] = dl1;
                    sm.ep[c0 + 8] = dr0; sm.ep[c0 + 9] = dr1;
                }
                __syncthreads();
                if (kh == 1 && groupID == 0) {
                    sm.ep[c0 + 0] += dl0; sm.ep[c0 + 1] += dl1;
                    sm.ep[c0 + 8] += dr0; sm.ep[c0 + 9] += dr1;
                }
                __syncthreads();
                if (warp == 0) {
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            } else if (split_k > 1) {
                if (groupID == 0) {
                    dst[c0 + 0] = dl0; dst[c0 + 1] = dl1;
                    dst[c0 + 8] = dr0; dst[c0 + 9] = dr1;
                }
            } else {
                __syncthreads();
                if (groupID == 0) {
                    sm.ep[c0 + 0] = dl0; sm.ep[c0 + 1] = dl1;
                    sm.ep[c0 + 8] = dr0; sm.ep[c0 + 9] = dr1;
                }
                __syncthreads();
                if (warp == 0) {
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_;
    (void) x_f32_; (void) n_embd; (void) n_ff; (void) proj_fixed;
    (void) split_k; (void) stride_f_floats; (void) gate_out_; (void) up_out_;
#endif
}

// Dedicated CUDA T=1 Down Kernel:
//   256 threads (8 warps, 4 CTAs/SM), 1-barrier super-chunk FWHT over hrot[1024] (2 KiB SMEM;
//   4 warps compute all 4 chunks of n_ff=512 in parallel!), 4-tile register ring buffer + ld.global.cs
//   + row-0 LDS.32 MMA + PDL. Supports both split_k == 1 and deterministic fixed-order split_k > 1!
template <int BPW_D_X2>
__global__ void __launch_bounds__(256, 4)
exl3_down_t1_kernel(const unsigned long long* grp_ptr_,
                    const int32_t* grp_start_,
                    const int32_t* n_groups_,
                    const int32_t* ent_dst_,
                    const float* gate_in_,
                    const float* up_in_,
                    int n_embd,
                    int n_ff,
                    int act,
                    int split_k,
                    size_t stride_f_floats,
                    float* out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_dst   = ent_dst_;
    const float*              STRATA_PDL_RESTRICT gate_in   = gate_in_;
    const float*              STRATA_PDL_RESTRICT up_in     = up_in_;
    float*                    STRATA_PDL_RESTRICT out       = out_;

    constexpr int kSuper = 8;  // 1024 FP16 = 2,048 B SMEM (covers full n_ff=512 and 1024 in 1 shot!)
    union SmemT1Down {
        uint16_t xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1Down sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;
    const int nt      = (n_blk << 3) + warp;
    const int c0      = (warp << 4) + (tid_g << 1);

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
        const int words_d   = 4 * bpw_d;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const uint16_t* suh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
        const uint16_t* svh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
        const uint16_t* svh_g    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]);
        const uint16_t* svh_u    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]);
        const size_t tile_step   = static_cast<size_t>(n_tiles) * static_cast<size_t>(words_d);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float dl0 = 0.0f, dl1 = 0.0f, dr0 = 0.0f, dr1 = 0.0f;

            for (int kc_base = 0; kc_base < n_kc; kc_base += kSuper) {
                if (kc_base > 0) __syncthreads();
                const int n_kc_cur = (n_kc - kc_base < kSuper) ? (n_kc - kc_base) : kSuper;

                for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += 8) {
                    const int k_off = (kc_base + kc_loc) << 7;
                    const size_t h_off = static_cast<size_t>(e) * static_cast<size_t>(n_ff) + static_cast<size_t>(k_off);
                    float g0, g1, g2, g3, u0, u1, u2, u3;
                    if (split_k == 1) {
                        const float* gt = gate_in + h_off;
                        const float* ut = up_in   + h_off;
                        g0 = gt[lane];      g1 = gt[lane + 32]; g2 = gt[lane + 64]; g3 = gt[lane + 96];
                        u0 = ut[lane];      u1 = ut[lane + 32]; u2 = ut[lane + 64]; u3 = ut[lane + 96];
                    } else {
                        g0 = g1 = g2 = g3 = 0.0f;
                        u0 = u1 = u2 = u3 = 0.0f;
                        for (int s = 0; s < split_k; ++s) {
                            const size_t soff = static_cast<size_t>(s) * stride_f_floats + h_off;
                            const float* gs = gate_in + soff;
                            const float* us = up_in   + soff;
                            g0 += gs[lane];      g1 += gs[lane + 32]; g2 += gs[lane + 64]; g3 += gs[lane + 96];
                            u0 += us[lane];      u1 += us[lane + 32]; u2 += us[lane + 64]; u3 += us[lane + 96];
                        }
                        exl3_warp_fwht_128(g0, g1, g2, g3, lane);
                        g0 *= exl3_f16_load(svh_g + k_off + lane);
                        g1 *= exl3_f16_load(svh_g + k_off + lane + 32);
                        g2 *= exl3_f16_load(svh_g + k_off + lane + 64);
                        g3 *= exl3_f16_load(svh_g + k_off + lane + 96);
                        exl3_warp_fwht_128(u0, u1, u2, u3, lane);
                        u0 *= exl3_f16_load(svh_u + k_off + lane);
                        u1 *= exl3_f16_load(svh_u + k_off + lane + 32);
                        u2 *= exl3_f16_load(svh_u + k_off + lane + 64);
                        u3 *= exl3_f16_load(svh_u + k_off + lane + 96);
                    }
                    float v0 = exl3_apply_act(g0, u0, act) * exl3_f16_load(suh_d + k_off + lane);
                    float v1 = exl3_apply_act(g1, u1, act) * exl3_f16_load(suh_d + k_off + lane + 32);
                    float v2 = exl3_apply_act(g2, u2, act) * exl3_f16_load(suh_d + k_off + lane + 64);
                    float v3 = exl3_apply_act(g3, u3, act) * exl3_f16_load(suh_d + k_off + lane + 96);
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    const int loc_off = kc_loc << 7;
                    sm.xrot[loc_off + lane]      = exl3_f32_to_f16_bits(v0);
                    sm.xrot[loc_off + lane + 32] = exl3_f32_to_f16_bits(v1);
                    sm.xrot[loc_off + lane + 64] = exl3_f32_to_f16_bits(v2);
                    sm.xrot[loc_off + lane + 96] = exl3_f32_to_f16_bits(v3);
                }
                __syncthreads();

                const uint32_t* xrot_u32 = reinterpret_cast<const uint32_t*>(sm.xrot);
                if (is_la) {
                    const uint32_t* unit_p = down_u32 + exl3_la_unit_u32_offset(n_blk, kc_base, warp, n_kc, bpw_d);
                    const size_t st_step = exl3_la_supertile_u32_words(bpw_d);
#pragma unroll 1
                    for (int kci = 0; kci < n_kc_cur; ++kci) {
#pragma unroll 1
                        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                            uint32_t bl0, bl1, br0, br1;
                            detail_la::la_load_decode_tile_generic(unit_p, kt_loc, lane, bpw_d, cb_id, bl0, bl1, br0, br1);
                            const int kt = (kci << 3) + kt_loc;
                            const uint32_t a0 = xrot_u32[(kt << 3) + tid_g];
                            const uint32_t a2 = xrot_u32[(kt << 3) + tid_g + 4];
                            exl3_mma_m16n8k16_f32_f16_t1(dl0, dl1, a0, a2, bl0, bl1);
                            exl3_mma_m16n8k16_f32_f16_t1(dr0, dr1, a0, a2, br0, br1);
                        }
                        unit_p += st_step;
                    }
                } else {
                    const uint32_t* tp = down_u32 +
                        (static_cast<size_t>(kc_base << 3) * static_cast<size_t>(n_tiles) +
                         static_cast<size_t>(nt)) * static_cast<size_t>(words_d);
                    exl3_t1_mma_kloop_dispatch<BPW_D_X2>(
                        xrot_u32, tp, tile_step, n_kc_cur << 3, bpw_d, cb_id, lane, tid_g, dl0, dl1, dr0, dr1);
                }
            }

            __syncthreads();
            if (groupID == 0) {
                sm.ep[c0 + 0] = dl0; sm.ep[c0 + 1] = dl1;
                sm.ep[c0 + 8] = dr0; sm.ep[c0 + 9] = dr1;
            }
            __syncthreads();
            if (warp == 0) {
                float v0 = sm.ep[lane];
                float v1 = sm.ep[lane + 32];
                float v2 = sm.ep[lane + 64];
                float v3 = sm.ep[lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                float* dst = out + static_cast<size_t>(ent_dst[e]) * static_cast<size_t>(n_embd) + n_base;
                dst[lane]      = v0 * exl3_f16_load(svh_d + lane);
                dst[lane + 32] = v1 * exl3_f16_load(svh_d + lane + 32);
                dst[lane + 64] = v2 * exl3_f16_load(svh_d + lane + 64);
                dst[lane + 96] = v3 * exl3_f16_load(svh_d + lane + 96);
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_;
    (void) gate_in_; (void) up_in_; (void) n_embd; (void) n_ff;
    (void) act; (void) split_k; (void) stride_f_floats; (void) out_;
#endif
}

// ---------------------------------------------------------------------------
// Dedicated CUDA T=1 Direct SIMT FP32-Acc Decode Kernels (Default ON; STRATA_EXL3_T1_SIMT=0 opts out)
//   - Replaces half-rate mma.m16n8k16 (64 cyc/tile/subp wasting 15/16 rows) with full-rate SIMT FP32 FMA
//     (__half22float2 + fmaf: 16 cyc/tile/subp = 4x math ceiling, 1,480+ GB/s on sm_89/sm_120!)
//   - Keeps xrot / hrot in exact FP32 in SMEM (strictly MORE accurate than FP16-rounded xrot!)
//   - 4-tile register ring buffer + ld.global.cs.u32 + compile-time {3..10, 12} register decoders
//   - Fixed-tree deterministic SHFL.BFLY reduction across (lane & 3), <= 48 regs, 4 CTAs/SM, STACK:0 LOCAL:0
// ---------------------------------------------------------------------------
__device__ __forceinline__ void exl3_t1_simt_dot_tile(
    const float2* __restrict__ xrot_f2,
    int kt,
    int tid_g,
    uint32_t bl0, uint32_t bl1,
    uint32_t br0, uint32_t br1,
    float& acc_l, float& acc_r) {
    {
        const float2 xl  = xrot_f2[(kt << 3) + tid_g];
        const float2 fl0 = __half22float2(exl3_u32_to_h2(bl0));
        acc_l = fmaf(xl.x, fl0.x, acc_l);
        acc_l = fmaf(xl.y, fl0.y, acc_l);
        const float2 fr0 = __half22float2(exl3_u32_to_h2(br0));
        acc_r = fmaf(xl.x, fr0.x, acc_r);
        acc_r = fmaf(xl.y, fr0.y, acc_r);
    }
    {
        const float2 xh  = xrot_f2[(kt << 3) + tid_g + 4];
        const float2 fl1 = __half22float2(exl3_u32_to_h2(bl1));
        acc_l = fmaf(xh.x, fl1.x, acc_l);
        acc_l = fmaf(xh.y, fl1.y, acc_l);
        const float2 fr1 = __half22float2(exl3_u32_to_h2(br1));
        acc_r = fmaf(xh.x, fr1.x, acc_r);
        acc_r = fmaf(xh.y, fr1.y, acc_r);
    }
}

template <int BPW_X2, int CB_ID, bool IS_POLY = false>
__device__ __forceinline__ void exl3_t1_simt_kloop_reg(
    const float2* __restrict__ xrot_f2,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l, float& acc_r) {
    // n_kt is always a positive multiple of 8 (each 128-K chunk = 8 tiles).
    int ld = lane;
    if constexpr (IS_POLY) {
        asm volatile("" : "+r"(ld));
    }
    const uint32_t* tp_lane = tp + lane;
    Exl3RegTileWord<BPW_X2> w0 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w1 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w2 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w3 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;

    const int kt_main = n_kt - 4;
#pragma unroll 1
    for (int kt = 0; kt < kt_main; kt += 4) {
        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
        w0 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 0, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
        w1 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
        w2 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 2, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
        w3 = exl3_load_tile_reg_lane_cs<BPW_X2>(tp_lane, ld); tp_lane += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 3, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
    }
    uint32_t bl0, bl1, br0, br1;
    exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 0, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

    exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

    exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 2, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

    exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 3, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
}

__device__ __forceinline__ void exl3_t1_simt_kloop_generic(
    const float2* __restrict__ xrot_f2,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l, float& acc_r) {
    const int words = 4 * rt_bpw_x2;
    const bool lo_lane = (lane < words);
    const bool hi_lane = (words > 32) && (lane + 32 < words);
    uint32_t w0_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
    uint32_t w0_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
    tp += tile_step;
    uint32_t w1_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
    uint32_t w1_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
    tp += tile_step;
    const int kt_main = n_kt - 2;
#pragma unroll 1
    for (int kt = 0; kt < kt_main; kt += 2) {
        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_3word(w0_a, w0_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
        w0_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
        w0_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
        tp += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 0, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);

        exl3_decode_lane_tile_3word(w1_a, w1_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
        w1_a = lo_lane ? exl3_ldg_cs_u32(tp + lane) : 0u;
        w1_b = hi_lane ? exl3_ldg_cs_u32(tp + lane + 32) : 0u;
        tp += tile_step;
        exl3_t1_simt_dot_tile(xrot_f2, kt + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
    }
    uint32_t bl0, bl1, br0, br1;
    exl3_decode_lane_tile_3word(w0_a, w0_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 0, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
    exl3_decode_lane_tile_3word(w1_a, w1_b, lane, rt_bpw_x2, words, rt_cb_id, bl0, bl1, br0, br1);
    exl3_t1_simt_dot_tile(xrot_f2, kt_main + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
}

template <int BPW_X2>
__device__ __forceinline__ void exl3_t1_simt_kloop_dispatch(
    const float2* __restrict__ xrot_f2,
    const uint32_t* tp,
    size_t tile_step,
    int n_kt,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l, float& acc_r) {
    if constexpr (kExl3RegTile<BPW_X2>) {
        if (rt_cb_id == kExl3CbMul1) {
            exl3_t1_simt_kloop_reg<BPW_X2, kExl3CbMul1>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r);
        } else {
            exl3_t1_simt_kloop_reg<BPW_X2, -1>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r);
        }
    } else if constexpr (BPW_X2 == 0) {
        if (rt_cb_id == kExl3CbMul1) {
            switch (rt_bpw_x2) {
                case 3:  exl3_t1_simt_kloop_reg<3,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 4:  exl3_t1_simt_kloop_reg<4,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 5:  exl3_t1_simt_kloop_reg<5,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 6:  exl3_t1_simt_kloop_reg<6,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 7:  exl3_t1_simt_kloop_reg<7,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 8:  exl3_t1_simt_kloop_reg<8,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 9:  exl3_t1_simt_kloop_reg<9,  kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 10: exl3_t1_simt_kloop_reg<10, kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 12: exl3_t1_simt_kloop_reg<12, kExl3CbMul1, true>(xrot_f2, tp, tile_step, n_kt, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                default: break;
            }
        }
        exl3_t1_simt_kloop_generic(xrot_f2, tp, tile_step, n_kt, rt_bpw_x2, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else {
        exl3_t1_simt_kloop_generic(xrot_f2, tp, tile_step, n_kt, BPW_X2, rt_cb_id, lane, tid_g, acc_l, acc_r);
    }
}

template <int BPW_X2, bool INTRA_SPLITK>
__global__ void __launch_bounds__(INTRA_SPLITK ? 512 : 256, INTRA_SPLITK ? 2 : 4)
exl3_gu_t1_simt_kernel(const unsigned long long* grp_ptr_,
                       const int32_t* grp_start_,
                       const int32_t* n_groups_,
                       const int32_t* ent_tok_,
                       const float* x_f32_,
                       int n_embd,
                       int n_ff,
                       int proj_fixed,
                       int split_k,
                       size_t stride_f_floats,
                       float* gate_out_,
                       float* up_out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_tok   = ent_tok_;
    const float*              STRATA_PDL_RESTRICT x_f32     = x_f32_;
    float*                    STRATA_PDL_RESTRICT gate_out  = gate_out_;
    float*                    STRATA_PDL_RESTRICT up_out    = up_out_;

    constexpr int kSuper = 16;  // 2048 FP32 = 8,192 B SMEM (covers full n_embd=2048 in 1 shot, exact FP32!)
    union SmemT1GuSimt {
        float xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1GuSimt sm;

    constexpr int kNumWarps = INTRA_SPLITK ? 16 : 8;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int kh      = INTRA_SPLITK ? (warp >> 3) : 0;
    const int nt_loc  = warp & 7;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int nt      = (n_blk << 3) + nt_loc;
    const int cb      = (nt_loc << 4) + groupID;

    const int proj     = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) / split_k) : proj_fixed;
    const int split_id = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) % split_k) : static_cast<int>(blockIdx.z);
    const int n_kc_sp  = (split_k > 1) ? (n_kc / split_k) : n_kc;
    const int kc_begin = split_id * n_kc_sp;
    const int kc_end   = kc_begin + n_kc_sp;
    float* out_base    = ((proj == 0) ? gate_out : up_out) + static_cast<size_t>(split_id) * stride_f_floats;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const int bpw       = (BPW_X2 > 0) ? BPW_X2 : static_cast<int>(hdr->bpw_x2[proj]);
        const int words     = 4 * bpw;

        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));
        const size_t tile_step  = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float acc_l = 0.0f, acc_r = 0.0f;
            const float* xt_base = x_f32 + static_cast<size_t>(ent_tok[e]) * static_cast<size_t>(n_embd);

            for (int kc_base = kc_begin; kc_base < kc_end; kc_base += kSuper) {
                if (kc_base > kc_begin) __syncthreads();
                const int n_kc_cur = (kc_end - kc_base < kSuper) ? (kc_end - kc_base) : kSuper;

                {
                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]);
                    for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += kNumWarps) {
                        const int k_off = (kc_base + kc_loc) << 7;
                        const float* xt = xt_base + k_off;
                        float v0 = xt[lane]      * exl3_f16_load(suh + k_off + lane);
                        float v1 = xt[lane + 32] * exl3_f16_load(suh + k_off + lane + 32);
                        float v2 = xt[lane + 64] * exl3_f16_load(suh + k_off + lane + 64);
                        float v3 = xt[lane + 96] * exl3_f16_load(suh + k_off + lane + 96);
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        const int loc_off = kc_loc << 7;
                        sm.xrot[loc_off + lane]      = v0;
                        sm.xrot[loc_off + lane + 32] = v1;
                        sm.xrot[loc_off + lane + 64] = v2;
                        sm.xrot[loc_off + lane + 96] = v3;
                    }
                }
                __syncthreads();

                int kc_loc0 = 0;
                int n_kc_my = n_kc_cur;
                if constexpr (INTRA_SPLITK) {
                    const int kc_mid = (n_kc_cur + 1) >> 1;
                    kc_loc0 = (kh == 0) ? 0 : kc_mid;
                    n_kc_my = (kh == 0) ? kc_mid : (n_kc_cur - kc_mid);
                }
                if (n_kc_my > 0) {
                    const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.xrot) + (kc_loc0 << 6);
                    const uint32_t* tp = mat_u32 +
                        (static_cast<size_t>((kc_base + kc_loc0) << 3) * static_cast<size_t>(n_tiles) +
                         static_cast<size_t>(nt)) * static_cast<size_t>(words);
                    exl3_t1_simt_kloop_dispatch<BPW_X2>(
                        xrot_f2, tp, tile_step, n_kc_my << 3, bpw, cb_id, lane, tid_g, acc_l, acc_r);
                }
            }

            // Fixed-tree deterministic SHFL.BFLY reduction across (lane & 3)
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

            float* dst = out_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff) + n_base;
            if constexpr (INTRA_SPLITK) {
                __syncthreads();
                if (kh == 0 && tid_g == 0) {
                    sm.ep[cb]     = acc_l;
                    sm.ep[cb + 8] = acc_r;
                }
                __syncthreads();
                if (kh == 1 && tid_g == 0) {
                    sm.ep[cb]     += acc_l;
                    sm.ep[cb + 8] += acc_r;
                }
                __syncthreads();
                if (warp == 0) {
                    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            } else if (split_k > 1) {
                if (tid_g == 0) {
                    dst[cb]     = acc_l;
                    dst[cb + 8] = acc_r;
                }
            } else {
                __syncthreads();
                if (tid_g == 0) {
                    sm.ep[cb]     = acc_l;
                    sm.ep[cb + 8] = acc_r;
                }
                __syncthreads();
                if (warp == 0) {
                    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_;
    (void) x_f32_; (void) n_embd; (void) n_ff; (void) proj_fixed;
    (void) split_k; (void) stride_f_floats; (void) gate_out_; (void) up_out_;
#endif
}

template <int BPW_D_X2>
__global__ void __launch_bounds__(256, 4)
exl3_down_t1_simt_kernel(const unsigned long long* grp_ptr_,
                         const int32_t* grp_start_,
                         const int32_t* n_groups_,
                         const int32_t* ent_dst_,
                         const float* gate_in_,
                         const float* up_in_,
                         int n_embd,
                         int n_ff,
                         int act,
                         int split_k,
                         size_t stride_f_floats,
                         float* out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_dst   = ent_dst_;
    const float*              STRATA_PDL_RESTRICT gate_in   = gate_in_;
    const float*              STRATA_PDL_RESTRICT up_in     = up_in_;
    float*                    STRATA_PDL_RESTRICT out       = out_;

    constexpr int kSuper = 8;  // 1024 FP32 = 4,096 B SMEM (covers full n_ff=512 and 1024 in 1 shot, exact FP32!)
    union SmemT1DownSimt {
        float xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1DownSimt sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;
    const int nt      = (n_blk << 3) + warp;
    const int cb      = (warp << 4) + groupID;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
        const int words_d   = 4 * bpw_d;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const size_t tile_step   = static_cast<size_t>(n_tiles) * static_cast<size_t>(words_d);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float acc_l = 0.0f, acc_r = 0.0f;

            for (int kc_base = 0; kc_base < n_kc; kc_base += kSuper) {
                if (kc_base > 0) __syncthreads();
                const int n_kc_cur = (n_kc - kc_base < kSuper) ? (n_kc - kc_base) : kSuper;

                {
                    const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
                    for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += 8) {
                        const int k_off = (kc_base + kc_loc) << 7;
                        const size_t h_off = static_cast<size_t>(e) * static_cast<size_t>(n_ff) + static_cast<size_t>(k_off);
                        float g0, g1, g2, g3, u0, u1, u2, u3;
                        if (split_k == 1) {
                            const float* gt = gate_in + h_off;
                            const float* ut = up_in   + h_off;
                            g0 = gt[lane];      g1 = gt[lane + 32]; g2 = gt[lane + 64]; g3 = gt[lane + 96];
                            u0 = ut[lane];      u1 = ut[lane + 32]; u2 = ut[lane + 64]; u3 = ut[lane + 96];
                        } else {
                            g0 = g1 = g2 = g3 = 0.0f;
                            u0 = u1 = u2 = u3 = 0.0f;
                            for (int s = 0; s < split_k; ++s) {
                                const size_t soff = static_cast<size_t>(s) * stride_f_floats + h_off;
                                const float* gs = gate_in + soff;
                                const float* us = up_in   + soff;
                                g0 += gs[lane];      g1 += gs[lane + 32]; g2 += gs[lane + 64]; g3 += gs[lane + 96];
                                u0 += us[lane];      u1 += us[lane + 32]; u2 += us[lane + 64]; u3 += us[lane + 96];
                            }
                            const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]);
                            const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]);
                            exl3_warp_fwht_128(g0, g1, g2, g3, lane);
                            g0 *= exl3_f16_load(svh_g + k_off + lane);
                            g1 *= exl3_f16_load(svh_g + k_off + lane + 32);
                            g2 *= exl3_f16_load(svh_g + k_off + lane + 64);
                            g3 *= exl3_f16_load(svh_g + k_off + lane + 96);
                            exl3_warp_fwht_128(u0, u1, u2, u3, lane);
                            u0 *= exl3_f16_load(svh_u + k_off + lane);
                            u1 *= exl3_f16_load(svh_u + k_off + lane + 32);
                            u2 *= exl3_f16_load(svh_u + k_off + lane + 64);
                            u3 *= exl3_f16_load(svh_u + k_off + lane + 96);
                        }
                        float v0 = exl3_apply_act(g0, u0, act) * exl3_f16_load(suh_d + k_off + lane);
                        float v1 = exl3_apply_act(g1, u1, act) * exl3_f16_load(suh_d + k_off + lane + 32);
                        float v2 = exl3_apply_act(g2, u2, act) * exl3_f16_load(suh_d + k_off + lane + 64);
                        float v3 = exl3_apply_act(g3, u3, act) * exl3_f16_load(suh_d + k_off + lane + 96);
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        const int loc_off = kc_loc << 7;
                        sm.xrot[loc_off + lane]      = v0;
                        sm.xrot[loc_off + lane + 32] = v1;
                        sm.xrot[loc_off + lane + 64] = v2;
                        sm.xrot[loc_off + lane + 96] = v3;
                    }
                }
                __syncthreads();

                const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.xrot);
                const uint32_t* tp = down_u32 +
                    (static_cast<size_t>(kc_base << 3) * static_cast<size_t>(n_tiles) +
                     static_cast<size_t>(nt)) * static_cast<size_t>(words_d);
                exl3_t1_simt_kloop_dispatch<BPW_D_X2>(
                    xrot_f2, tp, tile_step, n_kc_cur << 3, bpw_d, cb_id, lane, tid_g, acc_l, acc_r);
            }

            // Fixed-tree deterministic SHFL.BFLY reduction across (lane & 3)
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

            __syncthreads();
            if (tid_g == 0) {
                sm.ep[cb]     = acc_l;
                sm.ep[cb + 8] = acc_r;
            }
            __syncthreads();
            if (warp == 0) {
                const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
                float v0 = sm.ep[lane];
                float v1 = sm.ep[lane + 32];
                float v2 = sm.ep[lane + 64];
                float v3 = sm.ep[lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                float* dst = out + static_cast<size_t>(ent_dst[e]) * static_cast<size_t>(n_embd) + n_base;
                dst[lane]      = v0 * exl3_f16_load(svh_d + lane);
                dst[lane + 32] = v1 * exl3_f16_load(svh_d + lane + 32);
                dst[lane + 64] = v2 * exl3_f16_load(svh_d + lane + 64);
                dst[lane + 96] = v3 * exl3_f16_load(svh_d + lane + 96);
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_;
    (void) gate_in_; (void) up_in_; (void) n_embd; (void) n_ff;
    (void) act; (void) split_k; (void) stride_f_floats; (void) out_;
#endif
}

// ---------------------------------------------------------------------------
// Pillar S02: 0-Extra-Byte Lane-Aligned Super-Tile (`EXL3-LA`) T=1 SIMT Decode Core
//   - 100% coalesced 32/32-lane LDG.E.128 (`ld.global.cs.v4.u32`) + compact register-shift loops
//   - 1 SHFL/tile (0.5 SHFL/tile at bpw_x2 == 4), 0 SEL, 0 dynamic shifts, ~45-49 insns/tile at 5/6 bpw
//   - STACK:0 LOCAL:0 across BOTH specialized AND polymorphic (`BPW_X2 == 0`) kernels!
//   - 0-ULP bitwise identical to `exl3_gu_t1_simt_kernel` / `exl3_down_t1_simt_kernel` across all codebooks.
// ---------------------------------------------------------------------------
template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b3(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev1 = (lane - 1) & 31;
    const int prev2 = (lane - 2) & 31;
    constexpr size_t kStep = 256u * 3u;
    uint2 v0 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_p) + lane);
    uint32_t w2 = detail_la::la_ldg_cs_u32(unit_p + 64 + lane);
    unit_p += kStep;
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        uint2 n0{};
        uint32_t n2 = 0u;
        if (kc + 1 < n_kc) {
            n0 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_p) + lane);
            n2 = detail_la::la_ldg_cs_u32(unit_p + 64 + lane);
            unit_p += kStep;
        }
        uint32_t r0 = v0.x, r1 = v0.y, r2 = w2;
        const int kt0 = kc << 3;
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b3_tile<CB_ID>(r0, prev1, prev2, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __funnelshift_r(r0, r1, 12u);
            r1 = __funnelshift_r(r1, r2, 12u);
            r2 >>= 12;
        }
        v0 = n0;
        w2 = n2;
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b4(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 4u;
    uint4 cur = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
    unit_p += kStep;
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        uint4 nxt{};
        if (kc + 1 < n_kc) {
            nxt = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
            unit_p += kStep;
        }
        uint32_t w0 = cur.x, w1 = cur.y, w2 = cur.z, w3 = cur.w;
        const int kt0 = kc << 3;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = w0;
            w0 = w1; w1 = w2; w2 = w3;
            const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w, prev_lane);
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b4_from_u32<CB_ID>(__byte_perm(w, w_prev, 0x5410u), rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + (q << 1), tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            detail_la::la_decode_b4_from_u32<CB_ID>(__byte_perm(w, w_prev, 0x7632u), rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + (q << 1) + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
        }
        cur = nxt;
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b5(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 5u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint32_t w4 = detail_la::la_ldg_cs_u32(unit_p + 128 + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b5_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                r0 = __funnelshift_r(r0, r1, 20u);
                r1 = __funnelshift_r(r1, r2, 20u);
                r2 >>= 20;
            }
        }
        uint32_t r0 = __byte_perm(v0.z, v0.w, 0x5432u);
        uint32_t r1 = __byte_perm(v0.w, w4, 0x5432u);
        uint32_t r2 = w4 >> 16;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b5_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __funnelshift_r(r0, r1, 20u);
            r1 = __funnelshift_r(r1, r2, 20u);
            r2 >>= 20;
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b6(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 6u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint2 v1 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_p + 128) + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b6_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                r0 = __byte_perm(r0, r1, 0x6543u);
                r1 = __byte_perm(r1, r2, 0x6543u);
                r2 >>= 24;
            }
        }
        uint32_t r0 = v0.w, r1 = v1.x, r2 = v1.y;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b6_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __byte_perm(r0, r1, 0x6543u);
            r1 = __byte_perm(r1, r2, 0x6543u);
            r2 >>= 24;
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b7(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 7u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint2 v1 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_p + 128) + lane);
        const uint32_t w6 = detail_la::la_ldg_cs_u32(unit_p + 192 + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b7_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                r0 = __funnelshift_r(r0, r1, 28u);
                r1 = __funnelshift_r(r1, r2, 28u);
                r2 = __funnelshift_r(r2, r3, 28u);
                r3 >>= 28;
            }
        }
        uint32_t r0 = __byte_perm(v0.w, v1.x, 0x5432u);
        uint32_t r1 = __byte_perm(v1.x, v1.y, 0x5432u);
        uint32_t r2 = __byte_perm(v1.y, w6, 0x5432u);
        uint32_t r3 = w6 >> 16;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b7_tile<CB_ID>(r0, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __funnelshift_r(r0, r1, 28u);
            r1 = __funnelshift_r(r1, r2, 28u);
            r2 = __funnelshift_r(r2, r3, 28u);
            r3 >>= 28;
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b8(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 8u;
    uint4 cur = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        uint4 hi = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p + 128) + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t w0 = cur.x, w1 = cur.y, w2 = cur.z, w3 = cur.w;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const uint32_t w = w0;
                w0 = w1; w1 = w2; w2 = w3;
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b8_tile<CB_ID>(w, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            }
        }
        if (kc + 1 < n_kc) {
            cur = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
        {
            uint32_t w0 = hi.x, w1 = hi.y, w2 = hi.z, w3 = hi.w;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const uint32_t w = w0;
                w0 = w1; w1 = w2; w2 = w3;
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b8_tile<CB_ID>(w, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            }
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b9(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 9u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint4 v1 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p + 128) + lane);
        const uint32_t w8 = detail_la::la_ldg_cs_u32(unit_p + 256 + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w, r4 = v1.x;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b9_tile<CB_ID>(r0, r1, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                r0 = __funnelshift_r(r1, r2, 4u);
                r1 = __funnelshift_r(r2, r3, 4u);
                r2 = __funnelshift_r(r3, r4, 4u);
                r3 = r4 >> 4;
                r4 = 0u;
            }
        }
        uint32_t r0 = __byte_perm(v1.x, v1.y, 0x5432u);
        uint32_t r1 = __byte_perm(v1.y, v1.z, 0x5432u);
        uint32_t r2 = __byte_perm(v1.z, v1.w, 0x5432u);
        uint32_t r3 = __byte_perm(v1.w, w8, 0x5432u);
        uint32_t r4 = w8 >> 16;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b9_tile<CB_ID>(r0, r1, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __funnelshift_r(r1, r2, 4u);
            r1 = __funnelshift_r(r2, r3, 4u);
            r2 = __funnelshift_r(r3, r4, 4u);
            r3 = r4 >> 4;
            r4 = 0u;
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b10(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 10u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint4 v1 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p + 128) + lane);
        const uint2 v2 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_p + 256) + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w, r4 = v1.x;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b10_tile<CB_ID>(r0, r1, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                r0 = __byte_perm(r1, r2, 0x4321u);
                r1 = __byte_perm(r2, r3, 0x4321u);
                r2 = __byte_perm(r3, r4, 0x4321u);
                r3 = r4 >> 8;
            }
        }
        uint32_t r0 = v1.y, r1 = v1.z, r2 = v1.w, r3 = v2.x, r4 = v2.y;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b10_tile<CB_ID>(r0, r1, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + q, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            r0 = __byte_perm(r1, r2, 0x4321u);
            r1 = __byte_perm(r2, r3, 0x4321u);
            r2 = __byte_perm(r3, r4, 0x4321u);
            r3 = r4 >> 8;
        }
    }
}

template <int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_b12(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const int prev_lane = (lane - 1) & 31;
    constexpr size_t kStep = 256u * 12u;
    uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const uint4 v1 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p + 128) + lane);
        const uint4 v2 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p + 256) + lane);
        unit_p += kStep;
        const int kt0 = kc << 3;
        {
            uint32_t w0 = v0.x, w1 = v0.y, w2 = v0.z, w3 = v0.w, w4 = v1.x, w5 = v1.y;
#pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const uint32_t a = w0, b = w1, c = w2;
                w0 = w3; w1 = w4; w2 = w5;
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b12_tile<CB_ID>(a, b, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + (p << 1), tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
                const uint32_t lo1 = __byte_perm(b, c, 0x5432u);
                detail_la::la_decode_b12_tile<CB_ID>(lo1, c >> 16, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
                exl3_t1_simt_dot_tile(xrot_f2, kt0 + (p << 1) + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            }
        }
        uint32_t w0 = v1.z, w1 = v1.w, w2 = v2.x, w3 = v2.y, w4 = v2.z, w5 = v2.w;
        if (kc + 1 < n_kc) {
            v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_p) + lane);
        }
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            const uint32_t a = w0, b = w1, c = w2;
            w0 = w3; w1 = w4; w2 = w5;
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b12_tile<CB_ID>(a, b, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + (p << 1), tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
            const uint32_t lo1 = __byte_perm(b, c, 0x5432u);
            detail_la::la_decode_b12_tile<CB_ID>(lo1, c >> 16, prev_lane, rt_cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + 4 + (p << 1) + 1, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
        }
    }
}

__device__ __forceinline__ void exl3_t1_la_kloop_generic(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    int bpw_x2,
    uint8_t cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    const size_t st_step = exl3_la_supertile_u32_words(bpw_x2);
#pragma unroll 1
    for (int kc = 0; kc < n_kc; ++kc) {
        const int kt0 = kc << 3;
#pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_load_decode_tile_generic(unit_p, kt_loc, lane, bpw_x2, cb_id, bl0, bl1, br0, br1);
            exl3_t1_simt_dot_tile(xrot_f2, kt0 + kt_loc, tid_g, bl0, bl1, br0, br1, acc_l, acc_r);
        }
        unit_p += st_step;
    }
}

template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_t1_la_kloop_spec(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    if constexpr (BPW_X2 == 3) {
        exl3_t1_la_kloop_b3<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 4) {
        exl3_t1_la_kloop_b4<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 5) {
        exl3_t1_la_kloop_b5<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 6) {
        exl3_t1_la_kloop_b6<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 7) {
        exl3_t1_la_kloop_b7<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 8) {
        exl3_t1_la_kloop_b8<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 9) {
        exl3_t1_la_kloop_b9<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 10) {
        exl3_t1_la_kloop_b10<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else if constexpr (BPW_X2 == 12) {
        exl3_t1_la_kloop_b12<CB_ID>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else {
        exl3_t1_la_kloop_generic(xrot_f2, unit_p, n_kc, BPW_X2, rt_cb_id, lane, tid_g, acc_l, acc_r);
    }
}

template <int BPW_X2>
__device__ __forceinline__ void exl3_t1_la_kloop_dispatch(
    const float2* __restrict__ xrot_f2,
    const uint32_t* unit_p,
    int n_kc,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int tid_g,
    float& acc_l,
    float& acc_r) {
    if constexpr (kExl3RegTile<BPW_X2>) {
        if (rt_cb_id == kExl3CbMul1) {
            exl3_t1_la_kloop_spec<BPW_X2, kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
        } else {
            exl3_t1_la_kloop_spec<BPW_X2, -1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r);
        }
    } else if constexpr (BPW_X2 == 0) {
        if (rt_cb_id == kExl3CbMul1) {
            switch (rt_bpw_x2) {
                case 3:  exl3_t1_la_kloop_b3<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 4:  exl3_t1_la_kloop_b4<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 5:  exl3_t1_la_kloop_b5<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 6:  exl3_t1_la_kloop_b6<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 7:  exl3_t1_la_kloop_b7<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 8:  exl3_t1_la_kloop_b8<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 9:  exl3_t1_la_kloop_b9<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 10: exl3_t1_la_kloop_b10<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                case 12: exl3_t1_la_kloop_b12<kExl3CbMul1>(xrot_f2, unit_p, n_kc, rt_cb_id, lane, tid_g, acc_l, acc_r); return;
                default: break;
            }
        }
        exl3_t1_la_kloop_generic(xrot_f2, unit_p, n_kc, rt_bpw_x2, rt_cb_id, lane, tid_g, acc_l, acc_r);
    } else {
        exl3_t1_la_kloop_generic(xrot_f2, unit_p, n_kc, BPW_X2, rt_cb_id, lane, tid_g, acc_l, acc_r);
    }
}

template <int BPW_X2, bool INTRA_SPLITK>
__global__ void __launch_bounds__(INTRA_SPLITK ? 512 : 256, INTRA_SPLITK ? 2 : 4)
exl3_gu_t1_la_kernel(const unsigned long long* grp_ptr_,
                     const int32_t* grp_start_,
                     const int32_t* n_groups_,
                     const int32_t* ent_tok_,
                     const float* x_f32_,
                     int n_embd,
                     int n_ff,
                     int proj_fixed,
                     int split_k,
                     size_t stride_f_floats,
                     float* gate_out_,
                     float* up_out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_tok   = ent_tok_;
    const float*              STRATA_PDL_RESTRICT x_f32     = x_f32_;
    float*                    STRATA_PDL_RESTRICT gate_out  = gate_out_;
    float*                    STRATA_PDL_RESTRICT up_out    = up_out_;

    constexpr int kSuper = 16;  // 2048 FP32 = 8,192 B SMEM
    union SmemT1GuLa {
        float xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1GuLa sm;

    constexpr int kNumWarps = INTRA_SPLITK ? 16 : 8;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int kh      = INTRA_SPLITK ? (warp >> 3) : 0;
    const int nt_loc  = warp & 7;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_kc    = n_embd >> 7;
    const int cb      = (nt_loc << 4) + groupID;

    const int proj     = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) / split_k) : proj_fixed;
    const int split_id = (proj_fixed < 0) ? (static_cast<int>(blockIdx.z) % split_k) : static_cast<int>(blockIdx.z);
    const int n_kc_sp  = (split_k > 1) ? (n_kc / split_k) : n_kc;
    const int kc_begin = split_id * n_kc_sp;
    const int kc_end   = kc_begin + n_kc_sp;
    float* out_base    = ((proj == 0) ? gate_out : up_out) + static_cast<size_t>(split_id) * stride_f_floats;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw       = (BPW_X2 > 0) ? BPW_X2 : static_cast<int>(hdr->bpw_x2[proj]);

        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float acc_l = 0.0f, acc_r = 0.0f;
            const float* xt_base = x_f32 + static_cast<size_t>(ent_tok[e]) * static_cast<size_t>(n_embd);

            for (int kc_base = kc_begin; kc_base < kc_end; kc_base += kSuper) {
                if (kc_base > kc_begin) __syncthreads();
                const int n_kc_cur = (kc_end - kc_base < kSuper) ? (kc_end - kc_base) : kSuper;

                {
                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]);
                    for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += kNumWarps) {
                        const int k_off = (kc_base + kc_loc) << 7;
                        const float* xt = xt_base + k_off;
                        float v0 = xt[lane]      * exl3_f16_load(suh + k_off + lane);
                        float v1 = xt[lane + 32] * exl3_f16_load(suh + k_off + lane + 32);
                        float v2 = xt[lane + 64] * exl3_f16_load(suh + k_off + lane + 64);
                        float v3 = xt[lane + 96] * exl3_f16_load(suh + k_off + lane + 96);
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        const int loc_off = kc_loc << 7;
                        sm.xrot[loc_off + lane]      = v0;
                        sm.xrot[loc_off + lane + 32] = v1;
                        sm.xrot[loc_off + lane + 64] = v2;
                        sm.xrot[loc_off + lane + 96] = v3;
                    }
                }
                __syncthreads();

                int kc_loc0 = 0;
                int n_kc_my = n_kc_cur;
                if constexpr (INTRA_SPLITK) {
                    const int kc_mid = (n_kc_cur + 1) >> 1;
                    kc_loc0 = (kh == 0) ? 0 : kc_mid;
                    n_kc_my = (kh == 0) ? kc_mid : (n_kc_cur - kc_mid);
                }
                if (n_kc_my > 0) {
                    const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.xrot) + (kc_loc0 << 6);
                    if (is_la) {
                        const uint32_t* unit_p = mat_u32 +
                            exl3_la_unit_u32_offset(n_blk, kc_base + kc_loc0, nt_loc, n_kc, bpw);
                        exl3_t1_la_kloop_dispatch<BPW_X2>(
                            xrot_f2, unit_p, n_kc_my, bpw, cb_id, lane, tid_g, acc_l, acc_r);
                    } else {
                        const int n_tiles = n_ff >> 4;
                        const int nt = (n_blk << 3) + nt_loc;
                        const int words = 4 * bpw;
                        const size_t tile_step = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
                        const uint32_t* tp = mat_u32 +
                            (static_cast<size_t>((kc_base + kc_loc0) << 3) * static_cast<size_t>(n_tiles) +
                             static_cast<size_t>(nt)) * static_cast<size_t>(words);
                        exl3_t1_simt_kloop_generic(
                            xrot_f2, tp, tile_step, n_kc_my << 3, bpw, cb_id, lane, tid_g, acc_l, acc_r);
                    }
                }
            }

            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

            float* dst = out_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff) + n_base;
            if constexpr (INTRA_SPLITK) {
                __syncthreads();
                if (kh == 0 && tid_g == 0) {
                    sm.ep[cb]     = acc_l;
                    sm.ep[cb + 8] = acc_r;
                }
                __syncthreads();
                if (kh == 1 && tid_g == 0) {
                    sm.ep[cb]     += acc_l;
                    sm.ep[cb + 8] += acc_r;
                }
                __syncthreads();
                if (warp == 0) {
                    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            } else if (split_k > 1) {
                if (tid_g == 0) {
                    dst[cb]     = acc_l;
                    dst[cb + 8] = acc_r;
                }
            } else {
                __syncthreads();
                if (tid_g == 0) {
                    sm.ep[cb]     = acc_l;
                    sm.ep[cb + 8] = acc_r;
                }
                __syncthreads();
                if (warp == 0) {
                    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
                    float v0 = sm.ep[lane];
                    float v1 = sm.ep[lane + 32];
                    float v2 = sm.ep[lane + 64];
                    float v3 = sm.ep[lane + 96];
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    dst[lane]      = v0 * exl3_f16_load(svh + lane);
                    dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
                    dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
                    dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
                }
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_;
    (void) x_f32_; (void) n_embd; (void) n_ff; (void) proj_fixed;
    (void) split_k; (void) stride_f_floats; (void) gate_out_; (void) up_out_;
#endif
}

template <int BPW_D_X2>
__global__ void __launch_bounds__(256, 4)
exl3_down_t1_la_kernel(const unsigned long long* grp_ptr_,
                       const int32_t* grp_start_,
                       const int32_t* n_groups_,
                       const int32_t* ent_dst_,
                       const float* gate_in_,
                       const float* up_in_,
                       int n_embd,
                       int n_ff,
                       int act,
                       int split_k,
                       size_t stride_f_floats,
                       float* out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();
    const int ng = *n_groups_;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_dst   = ent_dst_;
    const float*              STRATA_PDL_RESTRICT gate_in   = gate_in_;
    const float*              STRATA_PDL_RESTRICT up_in     = up_in_;
    float*                    STRATA_PDL_RESTRICT out       = out_;

    constexpr int kSuper = 8;  // 1024 FP32 = 4,096 B SMEM
    union SmemT1DownLa {
        float xrot[kSuper * 128];
        float ep[128];
    };
    __shared__ __align__(16) SmemT1DownLa sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_kc    = n_ff >> 7;
    const int cb      = (warp << 4) + groupID;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const bool is_la    = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e = e0; e < e1; ++e) {
            if (e > e0 || g > static_cast<int>(blockIdx.y)) __syncthreads();
            float acc_l = 0.0f, acc_r = 0.0f;

            for (int kc_base = 0; kc_base < n_kc; kc_base += kSuper) {
                if (kc_base > 0) __syncthreads();
                const int n_kc_cur = (n_kc - kc_base < kSuper) ? (n_kc - kc_base) : kSuper;

                {
                    const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
                    for (int kc_loc = warp; kc_loc < n_kc_cur; kc_loc += 8) {
                        const int k_off = (kc_base + kc_loc) << 7;
                        const size_t h_off = static_cast<size_t>(e) * static_cast<size_t>(n_ff) + static_cast<size_t>(k_off);
                        float g0, g1, g2, g3, u0, u1, u2, u3;
                        if (split_k == 1) {
                            const float* gt = gate_in + h_off;
                            const float* ut = up_in   + h_off;
                            g0 = gt[lane];      g1 = gt[lane + 32]; g2 = gt[lane + 64]; g3 = gt[lane + 96];
                            u0 = ut[lane];      u1 = ut[lane + 32]; u2 = ut[lane + 64]; u3 = ut[lane + 96];
                        } else {
                            g0 = g1 = g2 = g3 = 0.0f;
                            u0 = u1 = u2 = u3 = 0.0f;
                            for (int s = 0; s < split_k; ++s) {
                                const size_t soff = static_cast<size_t>(s) * stride_f_floats + h_off;
                                const float* gs = gate_in + soff;
                                const float* us = up_in   + soff;
                                g0 += gs[lane];      g1 += gs[lane + 32]; g2 += gs[lane + 64]; g3 += gs[lane + 96];
                                u0 += us[lane];      u1 += us[lane + 32]; u2 += us[lane + 64]; u3 += us[lane + 96];
                            }
                            const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]);
                            const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]);
                            exl3_warp_fwht_128(g0, g1, g2, g3, lane);
                            g0 *= exl3_f16_load(svh_g + k_off + lane);
                            g1 *= exl3_f16_load(svh_g + k_off + lane + 32);
                            g2 *= exl3_f16_load(svh_g + k_off + lane + 64);
                            g3 *= exl3_f16_load(svh_g + k_off + lane + 96);
                            exl3_warp_fwht_128(u0, u1, u2, u3, lane);
                            u0 *= exl3_f16_load(svh_u + k_off + lane);
                            u1 *= exl3_f16_load(svh_u + k_off + lane + 32);
                            u2 *= exl3_f16_load(svh_u + k_off + lane + 64);
                            u3 *= exl3_f16_load(svh_u + k_off + lane + 96);
                        }
                        float v0 = exl3_apply_act(g0, u0, act) * exl3_f16_load(suh_d + k_off + lane);
                        float v1 = exl3_apply_act(g1, u1, act) * exl3_f16_load(suh_d + k_off + lane + 32);
                        float v2 = exl3_apply_act(g2, u2, act) * exl3_f16_load(suh_d + k_off + lane + 64);
                        float v3 = exl3_apply_act(g3, u3, act) * exl3_f16_load(suh_d + k_off + lane + 96);
                        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                        const int loc_off = kc_loc << 7;
                        sm.xrot[loc_off + lane]      = v0;
                        sm.xrot[loc_off + lane + 32] = v1;
                        sm.xrot[loc_off + lane + 64] = v2;
                        sm.xrot[loc_off + lane + 96] = v3;
                    }
                }
                __syncthreads();

                const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.xrot);
                if (is_la) {
                    const uint32_t* unit_p = down_u32 +
                        exl3_la_unit_u32_offset(n_blk, kc_base, warp, n_kc, bpw_d);
                    exl3_t1_la_kloop_dispatch<BPW_D_X2>(
                        xrot_f2, unit_p, n_kc_cur, bpw_d, cb_id, lane, tid_g, acc_l, acc_r);
                } else {
                    const int n_tiles = n_embd >> 4;
                    const int nt = (n_blk << 3) + warp;
                    const int words_d = 4 * bpw_d;
                    const size_t tile_step = static_cast<size_t>(n_tiles) * static_cast<size_t>(words_d);
                    const uint32_t* tp = down_u32 +
                        (static_cast<size_t>(kc_base << 3) * static_cast<size_t>(n_tiles) +
                         static_cast<size_t>(nt)) * static_cast<size_t>(words_d);
                    exl3_t1_simt_kloop_generic(
                        xrot_f2, tp, tile_step, n_kc_cur << 3, bpw_d, cb_id, lane, tid_g, acc_l, acc_r);
                }
            }

            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
            acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
            acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

            __syncthreads();
            if (tid_g == 0) {
                sm.ep[cb]     = acc_l;
                sm.ep[cb + 8] = acc_r;
            }
            __syncthreads();
            if (warp == 0) {
                const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
                float v0 = sm.ep[lane];
                float v1 = sm.ep[lane + 32];
                float v2 = sm.ep[lane + 64];
                float v3 = sm.ep[lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                float* dst = out + static_cast<size_t>(ent_dst[e]) * static_cast<size_t>(n_embd) + n_base;
                dst[lane]      = v0 * exl3_f16_load(svh_d + lane);
                dst[lane + 32] = v1 * exl3_f16_load(svh_d + lane + 32);
                dst[lane + 64] = v2 * exl3_f16_load(svh_d + lane + 64);
                dst[lane + 96] = v3 * exl3_f16_load(svh_d + lane + 96);
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_;
    (void) gate_in_; (void) up_in_; (void) n_embd; (void) n_ff;
    (void) act; (void) split_k; (void) stride_f_floats; (void) out_;
#endif
}


// ---------------------------------------------------------------------------
// Pillar S06: 2-Launch STACK:0 Fused `exl3_sh9` (Q8_0 Shared Expert + 8 EXL3-LA Routed Experts)
//   - Launch 1 (`exl3_sh9_gu_kernel`, 512t, 2 CTAs/SM, 8.5 KiB SMEM):
//       1:1 fast-shared backfill grid = 16 Q8_0 shared CTAs [0..15] + 8*cap_groups EXL3-LA GU CTAs [16..].
//       Each routed CTA runs full 2-way intra-CTA split-K (kh=0 on kc 0..7, kh=1 on kc 8..15 -> 1,024 warps
//       in flight, 0-ULP bitwise identical to exl3_gu_t1_la_kernel<INTRA_SPLITK=true>). Fast shared CTAs
//       finish in ~10 us and immediately backfill any tail routed CTAs with zero wave tail.
//   - Launch 2 (`exl3_sh9_down_kernel`, 256t, 4 CTAs/SM, 2.5 KiB SMEM, PDL-chained on sm_90+):
//       1:1 fast-shared backfill grid = 64 Q8_0 shared Down CTAs [0..63] + 16*cap_groups EXL3-LA Down CTAs [64..].
//       Disjoint branch return (`if (bid < sh_ctas) { ... return; }`) keeps Q8_0 and EXL3 register live ranges
//       100% disjoint -> REG <= 64, STACK:0 LOCAL:0 across all specializations!
// ---------------------------------------------------------------------------
struct alignas(2) Exl3ShQ80Block {
    uint16_t d;
    int8_t qs[32];
};
struct alignas(4) Exl3ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Exl3ShQ80Block) == 34, "Exl3ShQ80Block size");
static_assert(sizeof(Exl3ShQ81Block) == 36, "Exl3ShQ81Block size");

struct Exl3ShQ80ChunkRaw { uint32_t wa, wb, w_tail; };

__device__ __forceinline__ uint32_t exl3_sh_ldg_ef_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("{ .reg .b64 _pol; createpolicy.fractional.L2::evict_first.b64 _pol, 1.0; "
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], _pol; }"
        : "=r"(r) : "l"(p));
    return r;
#else
    return *p;
#endif
}

__device__ __forceinline__ Exl3ShQ80ChunkRaw exl3_sh_q80_load_chunk(const Exl3ShQ80Block* __restrict__ chunk_ptr, int lane) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const int b = lane >> 2;
    const int p = lane & 3;
    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    Exl3ShQ80ChunkRaw r;
    r.wa = exl3_sh_ldg_ef_u32(p32 + qs_w);
    r.wb = exl3_sh_ldg_ef_u32(p32 + qs_w + 1);
    r.w_tail = ((lane & 7) == 3) ? exl3_sh_ldg_ef_u32(p32 + qs_w + 2) : 0u;
    return r;
}

__device__ __forceinline__ void exl3_sh_q80_decode_chunk(
    const Exl3ShQ80ChunkRaw& raw, int lane, int& v0, int& v1, float& d0) {
    const int b = lane >> 2;
    const int p = lane & 3;
    const uint32_t wa_next = __shfl_down_sync(0xFFFFFFFFu, raw.wa, 1);
    const uint32_t wc = (p == 3) ? raw.w_tail : wa_next;
    const uint32_t d_src = (p == 0) ? raw.wa : raw.w_tail;
    const uint32_t wd = __shfl_sync(0xFFFFFFFFu, d_src, 4 * b - (b & 1));
    const uint16_t d_bits = (b & 1) ? static_cast<uint16_t>(wd >> 16) : static_cast<uint16_t>(wd & 0xFFFFu);
    d0 = __half2float(__ushort_as_half(d_bits));
    if ((b & 1) == 0) {
        v0 = static_cast<int>(__funnelshift_r(raw.wa, raw.wb, 16u));
        v1 = static_cast<int>(__funnelshift_r(raw.wb, wc, 16u));
    } else {
        v0 = static_cast<int>(raw.wa);
        v1 = static_cast<int>(raw.wb);
    }
}

__device__ __forceinline__ float exl3_sh_q80_apply(int q0, int q1, float dw, const Exl3ShQ81Block* __restrict__ bx, int iqs) {
    const int* xq = reinterpret_cast<const int*>(bx->qs);
    int sumi = 0;
    sumi = __dp4a(q0, xq[iqs], sumi);
    sumi = __dp4a(q1, xq[iqs + 1], sumi);
    const float dx = __low2float(bx->ds);
    return dw * dx * static_cast<float>(sumi);
}

__device__ __forceinline__ float exl3_sh_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float exl3_sh_fast_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ int8_t exl3_sh_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(exl3_sh_fast_div(xi, d));
    return static_cast<int8_t>(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

template <int BPW_GU_X2>
__global__ void __launch_bounds__(512, 2)
exl3_sh9_gu_kernel(const unsigned long long* grp_ptr_,
                   const int32_t* grp_start_,
                   const int32_t* n_groups_,
                   const int32_t* ent_tok_,
                   const float* x_f32_,
                   const Exl3ShQ81Block* x_q8_1_,
                   float* gate_out_,
                   float* up_out_,
                   const Exl3ShQ80Block* __restrict__ sh_gate,
                   const Exl3ShQ80Block* __restrict__ sh_up,
                   Exl3ShQ81Block* sh_hq_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();

    union SmemExl3Sh9Gu {
        struct {
            Exl3ShQ81Block sx[64];
            float res[64];
        } sh;
        struct {
            float xrot[2048];
            float ep[128];
        } rt;
    };
    __shared__ __align__(16) SmemExl3Sh9Gu sm;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid  = static_cast<int>(blockIdx.x);

    if (bid < 16) {
        // Disjoint Q8_0 shared expert branch (tiles 0..15): 0-ULP bit-exact to shared_expert_q8_0_gu_swiglu_q8_1_kernel<1>.
        const float* STRATA_PDL_RESTRICT x_f32 = x_f32_;
        const Exl3ShQ81Block* STRATA_PDL_RESTRICT x_q8_1 = x_q8_1_;
        Exl3ShQ81Block* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
        constexpr int xb = 64;
        constexpr int kWarps = 16;
        if (x_q8_1 != nullptr) {
            const int* src = reinterpret_cast<const int*>(x_q8_1);
            int* dst = reinterpret_cast<int*>(sm.sh.sx);
            for (int i = tid; i < xb * 9; i += 512) dst[i] = src[i];
        } else {
            for (int blk = warp; blk < xb; blk += kWarps) {
                const float xi = x_f32[blk * 32 + lane];
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
                    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
                }
                const float d = q8_1_finite(exl3_sh_fast_div(amax, 127.0f));
                sm.sh.sx[blk].qs[lane] = exl3_sh_q8_1_quant_fast(xi, d, amax);
                if (lane == 0) sm.sh.sx[blk].ds = q8_1_ds(d, sum);
            }
        }
        __syncthreads();

        const int r0 = bid * 32;
        const int kbx_base = lane >> 2;
        const int iqs = 2 * (lane & 3);
        for (int p = 0; p < 2; ++p) {
            const int i0 = p * 32 + warp;
            const int i1 = i0 + 16;
            const Exl3ShQ80Block* w0 = (i0 < 32 ? sh_gate : sh_up) + static_cast<size_t>(r0 + (i0 & 31)) * xb;
            const Exl3ShQ80Block* w1 = (i1 < 32 ? sh_gate : sh_up) + static_cast<size_t>(r0 + (i1 & 31)) * xb;
            float s0 = 0.0f, s1 = 0.0f;
            Exl3ShQ80ChunkRaw cur0a = exl3_sh_q80_load_chunk(w0, lane);
            Exl3ShQ80ChunkRaw cur1a = exl3_sh_q80_load_chunk(w1, lane);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const Exl3ShQ80ChunkRaw cur0b = exl3_sh_q80_load_chunk(w0 + 8 * w + 32, lane);
                const Exl3ShQ80ChunkRaw cur1b = exl3_sh_q80_load_chunk(w1 + 8 * w + 32, lane);
                const int kbx0 = 8 * w + kbx_base;
                const int kbx1 = kbx0 + 32;
                int q0a, q1a; float d0a;
                exl3_sh_q80_decode_chunk(cur0a, lane, q0a, q1a, d0a);
                float t0 = __fadd_rn(0.0f, exl3_sh_q80_apply(q0a, q1a, d0a, sm.sh.sx + kbx0, iqs));
                int q0b, q1b; float d0b;
                exl3_sh_q80_decode_chunk(cur1a, lane, q0b, q1b, d0b);
                float t1 = __fadd_rn(0.0f, exl3_sh_q80_apply(q0b, q1b, d0b, sm.sh.sx + kbx0, iqs));
                if (w + 1 < 4) {
                    cur0a = exl3_sh_q80_load_chunk(w0 + 8 * (w + 1), lane);
                    cur1a = exl3_sh_q80_load_chunk(w1 + 8 * (w + 1), lane);
                }
                exl3_sh_q80_decode_chunk(cur0b, lane, q0a, q1a, d0a);
                t0 += exl3_sh_q80_apply(q0a, q1a, d0a, sm.sh.sx + kbx1, iqs);
                s0 = (w == 0) ? t0 : __fadd_rn(s0, t0);
                exl3_sh_q80_decode_chunk(cur1b, lane, q0b, q1b, d0b);
                t1 += exl3_sh_q80_apply(q0b, q1b, d0b, sm.sh.sx + kbx1, iqs);
                s1 = (w == 0) ? t1 : __fadd_rn(s1, t1);
            }
            const float a = exl3_sh_warp_sum(s0);
            const float b = exl3_sh_warp_sum(s1);
            if (lane == 0) { sm.sh.res[i0] = a; sm.sh.res[i1] = b; }
        }
        __syncthreads();
        if (warp == 0) {
            const float gg = sm.sh.res[lane];
            const float uu = sm.sh.res[32 + lane];
            const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
                sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
            }
            const float d = q8_1_finite(exl3_sh_fast_div(amax, 127.0f));
            sh_hq[bid].qs[lane] = exl3_sh_q8_1_quant_fast(xi, d, amax);
            if (lane == 0) sh_hq[bid].ds = q8_1_ds(d, sum);
        }
        return;
    }

    // Disjoint routed EXL3-LA branch (bid >= 16): 1:1 with (g, proj, n_blk), full 2-way intra-CTA split-K!
    // 0-ULP bitwise identical to exl3_gu_t1_la_kernel<BPW_GU_X2, true>.
    const int rt    = bid - 16;
    const int g     = rt >> 3;
    const int ng    = *n_groups_;
    if (g >= ng) return;

    const int proj  = (rt >> 2) & 1;
    const int n_blk = rt & 3;
    const int kh     = warp >> 3;
    const int nt_loc = warp & 7;
    const int tid_g  = lane & 3;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_tok   = ent_tok_;
    const float*              STRATA_PDL_RESTRICT x_f32     = x_f32_;

    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
    const uint8_t cb_id   = hdr->cb_id;
    const bool is_la      = (hdr->flags & kExl3FlagLaneAligned) != 0u;
    const int bpw         = (BPW_GU_X2 > 0) ? BPW_GU_X2 : static_cast<int>(hdr->bpw_x2[proj]);
    const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(
        blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));
    float* out_base = (proj == 0) ? gate_out_ : up_out_;

    for (int e = e0; e < e1; ++e) {
        if (e > e0) __syncthreads();
        {
            const float* xt = x_f32 + static_cast<size_t>(ent_tok[e]) * 2048u + (warp << 7);
            const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]) + (warp << 7);
            float v0 = xt[lane]      * exl3_f16_load(suh + lane);
            float v1 = xt[lane + 32] * exl3_f16_load(suh + lane + 32);
            float v2 = xt[lane + 64] * exl3_f16_load(suh + lane + 64);
            float v3 = xt[lane + 96] * exl3_f16_load(suh + lane + 96);
            exl3_warp_fwht_128(v0, v1, v2, v3, lane);
            const int loc_off = warp << 7;
            sm.rt.xrot[loc_off + lane]      = v0;
            sm.rt.xrot[loc_off + lane + 32] = v1;
            sm.rt.xrot[loc_off + lane + 64] = v2;
            sm.rt.xrot[loc_off + lane + 96] = v3;
        }
        __syncthreads();

        float acc_l = 0.0f, acc_r = 0.0f;
        const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.rt.xrot) + (kh << 9);
        if (is_la) {
            const uint32_t* unit_p = mat_u32 + exl3_la_unit_u32_offset(n_blk, kh << 3, nt_loc, 16, bpw);
            exl3_t1_la_kloop_dispatch<BPW_GU_X2>(
                xrot_f2, unit_p, 8, bpw, cb_id, lane, tid_g, acc_l, acc_r);
        } else {
            const int words = 4 * bpw;
            const size_t tile_step = 32u * static_cast<size_t>(words);
            const uint32_t* tp = mat_u32 +
                (static_cast<size_t>(kh << 6) * 32u + static_cast<size_t>((n_blk << 3) + nt_loc)) *
                static_cast<size_t>(words);
            exl3_t1_simt_kloop_generic(
                xrot_f2, tp, tile_step, 64, bpw, cb_id, lane, tid_g, acc_l, acc_r);
        }

        acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
        acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
        acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
        acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

        const int cb = (nt_loc << 4) + (lane >> 2);
        if (kh == 0 && tid_g == 0) {
            sm.rt.ep[cb]     = acc_l;
            sm.rt.ep[cb + 8] = acc_r;
        }
        __syncthreads();
        if (kh == 1 && tid_g == 0) {
            sm.rt.ep[cb]     += acc_l;
            sm.rt.ep[cb + 8] += acc_r;
        }
        __syncthreads();
        if (warp == 0) {
            const int n_base = n_blk << 7;
            const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
            float v0 = sm.rt.ep[lane];
            float v1 = sm.rt.ep[lane + 32];
            float v2 = sm.rt.ep[lane + 64];
            float v3 = sm.rt.ep[lane + 96];
            exl3_warp_fwht_128(v0, v1, v2, v3, lane);
            float* dst = out_base + static_cast<size_t>(e) * 512u + n_base;
            dst[lane]      = v0 * exl3_f16_load(svh + lane);
            dst[lane + 32] = v1 * exl3_f16_load(svh + lane + 32);
            dst[lane + 64] = v2 * exl3_f16_load(svh + lane + 64);
            dst[lane + 96] = v3 * exl3_f16_load(svh + lane + 96);
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_;
    (void) x_f32_; (void) x_q8_1_; (void) gate_out_; (void) up_out_;
    (void) sh_gate; (void) sh_up; (void) sh_hq_;
#endif
}

template <int BPW_D_X2>
__global__ void __launch_bounds__(256, 4)
exl3_sh9_down_kernel(const unsigned long long* grp_ptr_,
                     const int32_t* grp_start_,
                     const int32_t* n_groups_,
                     const int32_t* ent_dst_,
                     const float* gate_in_,
                     const float* up_in_,
                     float* out_,
                     const Exl3ShQ80Block* __restrict__ sh_down,
                     const Exl3ShQ81Block* sh_hq_,
                     float* sh_out_) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    pdl_wait();
    pdl_trigger();

    union SmemExl3Sh9Dn {
        Exl3ShQ81Block s_hq[16];
        struct {
            float xrot[512];
            float ep[128];
        } rt;
    };
    __shared__ __align__(16) SmemExl3Sh9Dn sm;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid  = static_cast<int>(blockIdx.x);

    if (bid < 64) {
        // Disjoint Q8_0 shared expert Down branch (tiles 0..63): 0-ULP bit-exact to shared_expert_q8_0_down_kernel<1>.
        const Exl3ShQ81Block* STRATA_PDL_RESTRICT sh_hq = sh_hq_;
        float* STRATA_PDL_RESTRICT sh_out = sh_out_;
        {
            const int* src = reinterpret_cast<const int*>(sh_hq);
            int* dst = reinterpret_cast<int*>(sm.s_hq);
            if (tid < 16 * 9) dst[tid] = src[tid];
        }
        __syncthreads();

        const int kbx0 = lane >> 2;
        const int kbx1 = kbx0 + 8;
        const int iqs  = 2 * (lane & 3);
        for (int p = 0; p < 2; ++p) {
            const int r0 = bid * 32 + p * 16 + warp;
            const int r1 = r0 + 8;
            const Exl3ShQ80Block* w0 = sh_down + static_cast<size_t>(r0) * 16u;
            const Exl3ShQ80Block* w1 = sh_down + static_cast<size_t>(r1) * 16u;
            const Exl3ShQ80ChunkRaw c0a = exl3_sh_q80_load_chunk(w0, lane);
            const Exl3ShQ80ChunkRaw c0b = exl3_sh_q80_load_chunk(w0 + 8, lane);
            const Exl3ShQ80ChunkRaw c1a = exl3_sh_q80_load_chunk(w1, lane);
            const Exl3ShQ80ChunkRaw c1b = exl3_sh_q80_load_chunk(w1 + 8, lane);
            int q0, q1; float d0;
            exl3_sh_q80_decode_chunk(c0a, lane, q0, q1, d0);
            float s0 = __fadd_rn(0.0f, exl3_sh_q80_apply(q0, q1, d0, sm.s_hq + kbx0, iqs));
            exl3_sh_q80_decode_chunk(c1a, lane, q0, q1, d0);
            float s1 = __fadd_rn(0.0f, exl3_sh_q80_apply(q0, q1, d0, sm.s_hq + kbx0, iqs));
            exl3_sh_q80_decode_chunk(c0b, lane, q0, q1, d0);
            s0 = __fadd_rn(s0, __fadd_rn(0.0f, exl3_sh_q80_apply(q0, q1, d0, sm.s_hq + kbx1, iqs)));
            exl3_sh_q80_decode_chunk(c1b, lane, q0, q1, d0);
            s1 = __fadd_rn(s1, __fadd_rn(0.0f, exl3_sh_q80_apply(q0, q1, d0, sm.s_hq + kbx1, iqs)));
            const float a = exl3_sh_warp_sum(s0);
            const float b = exl3_sh_warp_sum(s1);
            if (lane == 0) {
                sh_out[r0] = a;
                sh_out[r1] = b;
            }
        }
        return;
    }

    // Disjoint routed EXL3-LA Down branch (bid >= 64): 1:1 with (g, n_blk), 0-ULP identical to exl3_down_t1_la_kernel.
    const int rt    = bid - 64;
    const int g     = rt >> 4;
    const int ng    = *n_groups_;
    if (g >= ng) return;

    const int n_blk = rt & 15;
    const int tid_g = lane & 3;

    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr   = grp_ptr_;
    const int32_t*            STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t*            STRATA_PDL_RESTRICT ent_dst   = ent_dst_;
    const float*              STRATA_PDL_RESTRICT gate_in   = gate_in_;
    const float*              STRATA_PDL_RESTRICT up_in     = up_in_;
    float*                    STRATA_PDL_RESTRICT out       = out_;

    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    if (e0 >= e1) return;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
    const uint8_t cb_id      = hdr->cb_id;
    const bool is_la         = (hdr->flags & kExl3FlagLaneAligned) != 0u;
    const int bpw_d          = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
    const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);

    for (int e = e0; e < e1; ++e) {
        if (e > e0) __syncthreads();
        if (warp < 4) {
            const int k_off = warp << 7;
            const size_t h_off = static_cast<size_t>(e) * 512u + static_cast<size_t>(k_off);
            const float* gt = gate_in + h_off;
            const float* ut = up_in   + h_off;
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + k_off;
            float v0 = exl3_apply_act(gt[lane],      ut[lane],      0) * exl3_f16_load(suh_d + lane);
            float v1 = exl3_apply_act(gt[lane + 32], ut[lane + 32], 0) * exl3_f16_load(suh_d + lane + 32);
            float v2 = exl3_apply_act(gt[lane + 64], ut[lane + 64], 0) * exl3_f16_load(suh_d + lane + 64);
            float v3 = exl3_apply_act(gt[lane + 96], ut[lane + 96], 0) * exl3_f16_load(suh_d + lane + 96);
            exl3_warp_fwht_128(v0, v1, v2, v3, lane);
            sm.rt.xrot[k_off + lane]      = v0;
            sm.rt.xrot[k_off + lane + 32] = v1;
            sm.rt.xrot[k_off + lane + 64] = v2;
            sm.rt.xrot[k_off + lane + 96] = v3;
        }
        __syncthreads();

        float acc_l = 0.0f, acc_r = 0.0f;
        const float2* xrot_f2 = reinterpret_cast<const float2*>(sm.rt.xrot);
        if (is_la) {
            const uint32_t* unit_p = down_u32 + exl3_la_unit_u32_offset(n_blk, 0, warp, 4, bpw_d);
            exl3_t1_la_kloop_dispatch<BPW_D_X2>(
                xrot_f2, unit_p, 4, bpw_d, cb_id, lane, tid_g, acc_l, acc_r);
        } else {
            const int words_d = 4 * bpw_d;
            const size_t tile_step = 128u * static_cast<size_t>(words_d);
            const uint32_t* tp = down_u32 + static_cast<size_t>((n_blk << 3) + warp) * static_cast<size_t>(words_d);
            exl3_t1_simt_kloop_generic(
                xrot_f2, tp, tile_step, 32, bpw_d, cb_id, lane, tid_g, acc_l, acc_r);
        }

        acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 1);
        acc_l += __shfl_xor_sync(0xFFFFFFFFu, acc_l, 2);
        acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 1);
        acc_r += __shfl_xor_sync(0xFFFFFFFFu, acc_r, 2);

        if (tid_g == 0) {
            const int cb = (warp << 4) + (lane >> 2);
            sm.rt.ep[cb]     = acc_l;
            sm.rt.ep[cb + 8] = acc_r;
        }
        __syncthreads();
        if (warp == 0) {
            const int n_base = n_blk << 7;
            const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
            float v0 = sm.rt.ep[lane];
            float v1 = sm.rt.ep[lane + 32];
            float v2 = sm.rt.ep[lane + 64];
            float v3 = sm.rt.ep[lane + 96];
            exl3_warp_fwht_128(v0, v1, v2, v3, lane);
            float* dst = out + static_cast<size_t>(ent_dst[e]) * 2048u + n_base;
            dst[lane]      = v0 * exl3_f16_load(svh_d + lane);
            dst[lane + 32] = v1 * exl3_f16_load(svh_d + lane + 32);
            dst[lane + 64] = v2 * exl3_f16_load(svh_d + lane + 64);
            dst[lane + 96] = v3 * exl3_f16_load(svh_d + lane + 96);
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_;
    (void) gate_in_; (void) up_in_; (void) out_; (void) sh_down; (void) sh_hq_; (void) sh_out_;
#endif
}

#else  // defined(__HIPCC__)
// ---------------------------------------------------------------------------
// AMD RDNA2 (gfx1030/gfx1032) Native HIP Wave32 Path
//   - Zero-SMEM register-only coalesced global_load_dword + 4-tile/2-tile ring pipeline
//   - 1-cycle native RDNA2 DPP/permlanex16 shuffles, v_alignbit_b32, v_perm_b32,
//     v_dot4_u32_u8 (MUL1), v_pk_fma_f16, and v_dot2_f32_f16
//   - Split Gate/Up (grid.z = 2, 256t = 8 Wave32s, parallel super-chunk FWHT, zero tail wave)
//     + fused SwiGLU/GeGLU in 256t Down kernel (zero memset, zero atomics, STACK:0)
// ---------------------------------------------------------------------------
typedef _Float16 exl3_f16x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float exl3_fdot2(uint32_t a_u32, uint32_t b_u32, float acc) {
    exl3_f16x2_t a, b;
    memcpy(&a, &a_u32, sizeof(a));
    memcpy(&b, &b_u32, sizeof(b));
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx906__)  || defined(__gfx908__)  || \
    defined(__gfx90a__)  || defined(__gfx942__)
    return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
    return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]),
                fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc));
#endif
}

__device__ __forceinline__ float exl3_reduce4(float v) {
    v += exl3_hip_shfl_xor_f32<1>(v);
    v += exl3_hip_shfl_xor_f32<2>(v);
    return v;
}

__device__ __forceinline__ uint32_t exl3_hip_gload_u32(const uint32_t* p) {
    return *reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(
        reinterpret_cast<uintptr_t>(p));
}

__device__ __forceinline__ uint32_t exl3_hip_shfl_prev_lane(uint32_t w, int lane) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1035__) || defined(__gfx1036__) || defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    int wi = static_cast<int>(w);
    asm volatile("" : "+v"(wi));
    const int shr1  = __builtin_amdgcn_mov_dpp(wi, 0x111, 0xf, 0xf, false);
    const int cross = __builtin_amdgcn_permlanex16(wi, wi, 0x0000000Fu, 0x0000000Fu, false, false);
    return static_cast<uint32_t>(((lane & 15) == 0) ? cross : shr1);
#else
    return __shfl(w, (lane - 1) & 31, 32);
#endif
}

template <int BPW_X2>
constexpr bool kExl3HipRegTile = (BPW_X2 == 3 || BPW_X2 == 4 || BPW_X2 == 5 ||
                                  BPW_X2 == 6 || BPW_X2 == 7 || BPW_X2 == 8 ||
                                  BPW_X2 == 9 || BPW_X2 == 10 || BPW_X2 == 12);

template <int BPW_X2>
__device__ __forceinline__ Exl3RegTileWord<BPW_X2> exl3_hip_load_tile_reg_lane(
    const uint32_t* __restrict__ tile_lane_ptr, int lane) {
    if constexpr (BPW_X2 == 12) {
        return {exl3_hip_gload_u32(tile_lane_ptr), (lane < 16) ? exl3_hip_gload_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 10) {
        return {exl3_hip_gload_u32(tile_lane_ptr), (lane < 8) ? exl3_hip_gload_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 9) {
        return {exl3_hip_gload_u32(tile_lane_ptr), (lane < 4) ? exl3_hip_gload_u32(tile_lane_ptr + 32) : 0u};
    } else if constexpr (BPW_X2 == 8) {
        (void) lane;
        return {exl3_hip_gload_u32(tile_lane_ptr)};
    } else if constexpr (BPW_X2 == 7) {
        return {(lane < 28) ? exl3_hip_gload_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 6) {
        return {(lane < 24) ? exl3_hip_gload_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 5) {
        return {(lane < 20) ? exl3_hip_gload_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 4) {
        return {(lane < 16) ? exl3_hip_gload_u32(tile_lane_ptr) : 0u};
    } else if constexpr (BPW_X2 == 3) {
        return {(lane < 12) ? exl3_hip_gload_u32(tile_lane_ptr) : 0u};
    } else {
        (void) tile_lane_ptr;
        (void) lane;
        return {0u};
    }
}

template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_hip_decode_lane_tile_reg(Exl3RegTileWord<BPW_X2> w_tile,
                                                              int lane,
                                                              uint8_t rt_cb_id,
                                                              uint32_t& b_l0,
                                                              uint32_t& b_l1,
                                                              uint32_t& b_r0,
                                                              uint32_t& b_r1) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (BPW_X2 == 12 || BPW_X2 == 10 || BPW_X2 == 9) {
        constexpr int kWords = 4 * BPW_X2;
        const int b_end = 4 * BPW_X2 * (lane + 1);
        const int i2 = (b_end - 1) >> 5;
        const int i1 = (i2 == 0) ? (kWords - 1) : (i2 - 1);
        const int i0 = (i1 == 0) ? (kWords - 1) : (i1 - 1);
        const uint32_t sh = static_cast<uint32_t>((-b_end) & 31);
        auto get_w = [&](int idx) -> uint32_t {
            const uint32_t va = __shfl(w_tile.a, idx & 31, 32);
            const uint32_t vb = __shfl(w_tile.b, idx & 31, 32);
            return (idx < 32) ? va : vb;
        };
        const uint32_t w2 = get_w(i2);
        const uint32_t w1 = get_w(i1);
        const uint32_t w0 = get_w(i0);
        const uint32_t u_lo = exl3_shf_r(w2, w1, sh);
        const uint32_t u_hi = exl3_shf_r(w1, w0, sh);
        if constexpr (BPW_X2 == 12) {
            const uint32_t u18 = exl3_shf_r(u_lo, u_hi, 18u);
            s0 = (u_hi >> 10) & 0xFFFFu;
            s1 = (u_hi >> 4) & 0xFFFFu;
            s2 = (u18 >> 12) & 0xFFFFu;
            s3 = (u18 >> 6) & 0xFFFFu;
            s4 = u18 & 0xFFFFu;
            s5 = (u_lo >> 12) & 0xFFFFu;
            s6 = (u_lo >> 6) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        } else if constexpr (BPW_X2 == 10) {
            const uint32_t u20 = exl3_shf_r(u_lo, u_hi, 20u);
            s0 = (u_hi >> 3) & 0xFFFFu;
            s1 = (u20 >> 10) & 0xFFFFu;
            s2 = (u20 >> 5) & 0xFFFFu;
            s3 = u20 & 0xFFFFu;
            s4 = (u_lo >> 15) & 0xFFFFu;
            s5 = (u_lo >> 10) & 0xFFFFu;
            s6 = (u_lo >> 5) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        } else {
            // BPW_X2 == 9
            const uint32_t u18 = exl3_shf_r(u_lo, u_hi, 18u);
            s0 = u_hi & 0xFFFFu;
            s1 = (u18 >> 9) & 0xFFFFu;
            s2 = (u18 >> 5) & 0xFFFFu;
            s3 = u18 & 0xFFFFu;
            s4 = (u_lo >> 14) & 0xFFFFu;
            s5 = (u_lo >> 9) & 0xFFFFu;
            s6 = (u_lo >> 5) & 0xFFFFu;
            s7 = u_lo & 0xFFFFu;
        }
    } else if constexpr (BPW_X2 == 8) {
        const uint32_t w = w_tile.a;
        const uint32_t w_prev = exl3_hip_shfl_prev_lane(w, lane);
        const uint32_t t0 = __builtin_amdgcn_alignbit(w_prev, w, 20u);
        const uint32_t w4 = w >> 4;
        s0 = __builtin_amdgcn_perm(0u, t0, 0x04040201u);
        s1 = (t0 >> 4) & 0xFFFFu;
        s2 = t0 & 0xFFFFu;
        s3 = w >> 16;
        s4 = __builtin_amdgcn_perm(0u, w4, 0x04040201u);
        s5 = __builtin_amdgcn_perm(0u, w,  0x04040201u);
        s6 = w4 & 0xFFFFu;
        s7 = w & 0xFFFFu;
    } else if constexpr (BPW_X2 == 7) {
        const uint32_t w = w_tile.a;
        const int i2 = (28 * lane + 27) >> 5;
        const int i1 = (i2 == 0) ? 27 : (i2 - 1);
        const int i0 = (i1 == 0) ? 27 : (i1 - 1);
        const uint32_t sh = static_cast<uint32_t>((-(28 * lane + 28)) & 31);
        const uint32_t w2 = __shfl(w, i2, 32);
        const uint32_t w1 = __shfl(w, i1, 32);
        const uint32_t w0 = __shfl(w, i0, 32);
        const uint32_t u_lo = exl3_shf_r(w2, w1, sh);
        const uint32_t u_hi = exl3_shf_r(w1, w0, sh);
        const uint32_t u18  = exl3_shf_r(u_lo, u_hi, 18u);
        s0 = (u18 >> 7) & 0xFFFFu;
        s1 = (u18 >> 3) & 0xFFFFu;
        s2 = u18 & 0xFFFFu;
        s3 = (u_lo >> 14) & 0xFFFFu;
        s4 = (u_lo >> 11) & 0xFFFFu;
        s5 = (u_lo >> 7) & 0xFFFFu;
        s6 = (u_lo >> 4) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 6) {
        const uint32_t w = w_tile.a;
        const int b_start = 24 * lane - 13;
        const int i_lo = (b_start < 0) ? 23 : (b_start >> 5);
        const int i_hi = (24 * lane + 23) >> 5;
        const uint32_t sh = static_cast<uint32_t>((-(24 * lane + 24)) & 31);
        const uint32_t w_lo = __shfl(w, i_lo, 32);
        const uint32_t w_hi = __shfl(w, i_hi, 32);
        const uint32_t u_lo = exl3_shf_r(w_hi, w_lo, sh);
        const uint32_t u_hi = w_lo >> sh;
        const uint32_t u12  = exl3_shf_r(u_lo, u_hi, 12u);
        s0 = (u12 >> 9) & 0xFFFFu;
        s1 = (u12 >> 6) & 0xFFFFu;
        s2 = (u12 >> 3) & 0xFFFFu;
        s3 = u12 & 0xFFFFu;
        s4 = (u_lo >> 9) & 0xFFFFu;
        s5 = (u_lo >> 6) & 0xFFFFu;
        s6 = (u_lo >> 3) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 5) {
        const uint32_t w = w_tile.a;
        const int b_start = 20 * lane - 14;
        const int i_lo = (b_start < 0) ? 19 : (b_start >> 5);
        const int i_hi = (20 * lane + 19) >> 5;
        const uint32_t base_shift = static_cast<uint32_t>((-(20 * lane + 20)) & 31);
        const uint32_t w_lo = __shfl(w, i_lo, 32);
        const uint32_t w_hi = __shfl(w, i_hi, 32);
        const uint32_t u_lo = __builtin_amdgcn_alignbit(w_lo, w_hi, base_shift);
        const uint32_t u_hi = w_lo >> base_shift;
        const uint32_t u5   = u_lo >> 5;
        const uint32_t u10  = __builtin_amdgcn_alignbit(u_hi, u_lo, 10u);
        s0 = __builtin_amdgcn_perm(0u, u10,  0x04040201u);
        s1 = (u_lo >> 15) & 0xFFFFu;
        s2 = __builtin_amdgcn_perm(0u, u5,   0x04040201u);
        s3 = u10 & 0xFFFFu;
        s4 = __builtin_amdgcn_perm(0u, u_lo, 0x04040201u);
        s5 = u5 & 0xFFFFu;
        s6 = (u_lo >> 3) & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else if constexpr (BPW_X2 == 4) {
        const uint32_t w = w_tile.a;
        const int b_start = 16 * lane - 14;
        const int i_lo = (b_start < 0) ? 15 : (b_start >> 5);
        const int i_hi = (16 * lane + 15) >> 5;
        const uint32_t base_shift = static_cast<uint32_t>((-(16 * lane + 16)) & 31);
        const uint32_t w_lo = __shfl(w, i_lo, 32);
        const uint32_t w_hi = __shfl(w, i_hi, 32);
        const uint32_t u_lo = __builtin_amdgcn_alignbit(w_lo, w_hi, base_shift);
        const uint32_t u2   = u_lo >> 2;
        const uint32_t u4   = u_lo >> 4;
        const uint32_t u6   = u_lo >> 6;
        s0 = __builtin_amdgcn_perm(0u, u6,   0x04040201u);
        s1 = __builtin_amdgcn_perm(0u, u4,   0x04040201u);
        s2 = __builtin_amdgcn_perm(0u, u2,   0x04040201u);
        s3 = __builtin_amdgcn_perm(0u, u_lo, 0x04040201u);
        s4 = u6 & 0xFFFFu;
        s5 = u4 & 0xFFFFu;
        s6 = u2 & 0xFFFFu;
        s7 = u_lo & 0xFFFFu;
    } else {
        // BPW_X2 == 3
        const uint32_t w = w_tile.a;
        const int b_start = 12 * lane - 15;
        const int i_lo = (b_start < 0) ? 11 : (b_start >> 5);
        const int i_hi = (12 * lane + 11) >> 5;
        const uint32_t sh = static_cast<uint32_t>((-(12 * lane + 12)) & 31);
        const uint32_t w_lo = __shfl(w, i_lo, 32);
        const uint32_t w_hi = __shfl(w, i_hi, 32);
        const uint32_t u = exl3_shf_r(w_hi, w_lo, sh);
        s0 = (u >> 11) & 0xFFFFu;
        s1 = (u >> 9) & 0xFFFFu;
        s2 = __builtin_amdgcn_perm(0u, u, 0x04040201u);
        s3 = (u >> 6) & 0xFFFFu;
        s4 = (u >> 5) & 0xFFFFu;
        s5 = (u >> 3) & 0xFFFFu;
        s6 = (u >> 2) & 0xFFFFu;
        s7 = u & 0xFFFFu;
    }
    b_l0 = exl3_decode_cb_pair_t<CB_ID>(s0, s1, rt_cb_id);
    b_l1 = exl3_decode_cb_pair_t<CB_ID>(s2, s3, rt_cb_id);
    b_r0 = exl3_decode_cb_pair_t<CB_ID>(s4, s5, rt_cb_id);
    b_r1 = exl3_decode_cb_pair_t<CB_ID>(s6, s7, rt_cb_id);
}

template <int BPW_X2, int CB_ID>
[[maybe_unused]] __device__ __forceinline__ void exl3_hip_decode_lane_tile_smem(const uint32_t* __restrict__ tile_smem,
                                                               int lane,
                                                               int rt_bpw_x2,
                                                               uint8_t rt_cb_id,
                                                               uint32_t& b_l0,
                                                               uint32_t& b_l1,
                                                               uint32_t& b_r0,
                                                               uint32_t& b_r1) {
    const int base = lane << 3;
    const uint32_t s0 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 0, rt_bpw_x2);
    const uint32_t s1 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 1, rt_bpw_x2);
    const uint32_t s2 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 2, rt_bpw_x2);
    const uint32_t s3 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 3, rt_bpw_x2);
    const uint32_t s4 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 4, rt_bpw_x2);
    const uint32_t s5 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 5, rt_bpw_x2);
    const uint32_t s6 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 6, rt_bpw_x2);
    const uint32_t s7 = exl3_extract_state_dev<BPW_X2>(tile_smem, base + 7, rt_bpw_x2);
    b_l0 = exl3_decode_cb_pair_t<CB_ID>(s0, s1, rt_cb_id);
    b_l1 = exl3_decode_cb_pair_t<CB_ID>(s2, s3, rt_cb_id);
    b_r0 = exl3_decode_cb_pair_t<CB_ID>(s4, s5, rt_cb_id);
    b_r1 = exl3_decode_cb_pair_t<CB_ID>(s6, s7, rt_cb_id);
}

// Super-chunk inner fdot2 loop for 1 Wave32 owning 1 N-tile (16 cols) over `n_kt_super` K-tiles.
// Uses a 4-tile ring-buffer software pipeline (w0, w1, w2, w3 — ZERO register moves, ZERO vmcnt(0)
// stalls, always 3-4 global_load_dword cache lines in flight per wave!) + explicit scalar
// accumulators (private_segment_fixed_size == 0, <= 64 VGPRs for full 16 waves/SIMD32 on RDNA2!).
template <int BPW_X2, int CB_ID, int CHUNK_T, int K_SUPER, bool IS_POLY = false>
__device__ __forceinline__ void exl3_hip_superchunk_t(
    const uint16_t (&xrot)[CHUNK_T][K_SUPER * 128],
    const uint32_t*& tp,
    size_t tile_step,
    int n_kt_super,
    uint32_t* __restrict__ tile_smem,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int r0,
    float& c0_0, float& c0_1, float& c0_2, float& c0_3,
    float& c0_4, float& c0_5, float& c0_6, float& c0_7,
    float& c1_0, float& c1_1, float& c1_2, float& c1_3,
    float& c1_4, float& c1_5, float& c1_6, float& c1_7) {
    int ld = lane;
    if constexpr (IS_POLY) {
        asm volatile("" : "+v"(ld));
    }
    auto acc_tile = [&](int kt_loc, uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1) {
        const int k_lo = (kt_loc << 4) + r0;
        const int k_hi = k_lo + 8;
        uint32_t xl = *reinterpret_cast<const uint32_t*>(&xrot[0][k_lo]);
        uint32_t xh = *reinterpret_cast<const uint32_t*>(&xrot[0][k_hi]);
        c0_0 = exl3_fdot2(xl, bl0, c0_0); c0_0 = exl3_fdot2(xh, bl1, c0_0);
        c1_0 = exl3_fdot2(xl, br0, c1_0); c1_0 = exl3_fdot2(xh, br1, c1_0);
        if constexpr (CHUNK_T >= 4) {
            xl = *reinterpret_cast<const uint32_t*>(&xrot[1][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[1][k_hi]);
            c0_1 = exl3_fdot2(xl, bl0, c0_1); c0_1 = exl3_fdot2(xh, bl1, c0_1);
            c1_1 = exl3_fdot2(xl, br0, c1_1); c1_1 = exl3_fdot2(xh, br1, c1_1);
            xl = *reinterpret_cast<const uint32_t*>(&xrot[2][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[2][k_hi]);
            c0_2 = exl3_fdot2(xl, bl0, c0_2); c0_2 = exl3_fdot2(xh, bl1, c0_2);
            c1_2 = exl3_fdot2(xl, br0, c1_2); c1_2 = exl3_fdot2(xh, br1, c1_2);
            xl = *reinterpret_cast<const uint32_t*>(&xrot[3][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[3][k_hi]);
            c0_3 = exl3_fdot2(xl, bl0, c0_3); c0_3 = exl3_fdot2(xh, bl1, c0_3);
            c1_3 = exl3_fdot2(xl, br0, c1_3); c1_3 = exl3_fdot2(xh, br1, c1_3);
        }
        if constexpr (CHUNK_T >= 8) {
            xl = *reinterpret_cast<const uint32_t*>(&xrot[4][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[4][k_hi]);
            c0_4 = exl3_fdot2(xl, bl0, c0_4); c0_4 = exl3_fdot2(xh, bl1, c0_4);
            c1_4 = exl3_fdot2(xl, br0, c1_4); c1_4 = exl3_fdot2(xh, br1, c1_4);
            xl = *reinterpret_cast<const uint32_t*>(&xrot[5][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[5][k_hi]);
            c0_5 = exl3_fdot2(xl, bl0, c0_5); c0_5 = exl3_fdot2(xh, bl1, c0_5);
            c1_5 = exl3_fdot2(xl, br0, c1_5); c1_5 = exl3_fdot2(xh, br1, c1_5);
            xl = *reinterpret_cast<const uint32_t*>(&xrot[6][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[6][k_hi]);
            c0_6 = exl3_fdot2(xl, bl0, c0_6); c0_6 = exl3_fdot2(xh, bl1, c0_6);
            c1_6 = exl3_fdot2(xl, br0, c1_6); c1_6 = exl3_fdot2(xh, br1, c1_6);
            xl = *reinterpret_cast<const uint32_t*>(&xrot[7][k_lo]); xh = *reinterpret_cast<const uint32_t*>(&xrot[7][k_hi]);
            c0_7 = exl3_fdot2(xl, bl0, c0_7); c0_7 = exl3_fdot2(xh, bl1, c0_7);
            c1_7 = exl3_fdot2(xl, br0, c1_7); c1_7 = exl3_fdot2(xh, br1, c1_7);
        }
    };

    if constexpr (kExl3HipRegTile<BPW_X2>) {
        // n_kt_super is always a positive multiple of 8 (each 128-K chunk = 8 tiles).
        // CHUNK_T == 1: 4-tile ring buffer (3-4 outstanding global_load_dword per Wave32, 0 spills).
        // CHUNK_T >= 4: 2-tile ping-pong ring buffer (<= 80 VGPRs, 0 spills, ZERO vmcnt(0) stalls).
        if constexpr (CHUNK_T == 1) {
            Exl3RegTileWord<BPW_X2> w0 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
            Exl3RegTileWord<BPW_X2> w1 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
            Exl3RegTileWord<BPW_X2> w2 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
            Exl3RegTileWord<BPW_X2> w3 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;

            const int kt_main = n_kt_super - 4;
#pragma unroll 1
            for (int kt = 0; kt < kt_main; kt += 4) {
                uint32_t bl0, bl1, br0, br1;
                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
                w0 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 0, bl0, bl1, br0, br1);

                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
                w1 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 1, bl0, bl1, br0, br1);

                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
                w2 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 2, bl0, bl1, br0, br1);

                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
                w3 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 3, bl0, bl1, br0, br1);
            }
            uint32_t bl0, bl1, br0, br1;
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 0, bl0, bl1, br0, br1);
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 1, bl0, bl1, br0, br1);
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w2, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 2, bl0, bl1, br0, br1);
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w3, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 3, bl0, bl1, br0, br1);
        } else {
            Exl3RegTileWord<BPW_X2> w0 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
            Exl3RegTileWord<BPW_X2> w1 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;

            const int kt_main = n_kt_super - 2;
#pragma unroll 1
            for (int kt = 0; kt < kt_main; kt += 2) {
                uint32_t bl0, bl1, br0, br1;
                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
                w0 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 0, bl0, bl1, br0, br1);

                exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
                w1 = exl3_hip_load_tile_reg_lane<BPW_X2>(tp, ld); tp += tile_step;
                acc_tile(kt + 1, bl0, bl1, br0, br1);
            }
            uint32_t bl0, bl1, br0, br1;
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w0, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 0, bl0, bl1, br0, br1);
            exl3_hip_decode_lane_tile_reg<BPW_X2, CB_ID>(w1, ld, rt_cb_id, bl0, bl1, br0, br1);
            acc_tile(kt_main + 1, bl0, bl1, br0, br1);
        }
    } else {
        // Zero-LDS register-only 2-tile pipelined fallback (eliminates blocking LDS + workgroup atomic fences!)
        const int bpw = (BPW_X2 > 0) ? BPW_X2 : rt_bpw_x2;
        const int words = 4 * bpw;
        const bool lo_lane = (ld < words);
        const bool hi_lane = (words > 32) && (ld + 32 < words);
        uint32_t w0_a = lo_lane ? exl3_hip_gload_u32(tp + ld) : 0u;
        uint32_t w0_b = hi_lane ? exl3_hip_gload_u32(tp + ld + 32) : 0u;
        tp += tile_step;
        uint32_t w1_a = lo_lane ? exl3_hip_gload_u32(tp + ld) : 0u;
        uint32_t w1_b = hi_lane ? exl3_hip_gload_u32(tp + ld + 32) : 0u;
        tp += tile_step;
        const int kt_main = n_kt_super - 2;
#pragma unroll 1
        for (int kt = 0; kt < kt_main; kt += 2) {
            uint32_t bl0, bl1, br0, br1;
            exl3_decode_lane_tile_3word(w0_a, w0_b, ld, bpw, words, rt_cb_id, bl0, bl1, br0, br1);
            w0_a = lo_lane ? exl3_hip_gload_u32(tp + ld) : 0u;
            w0_b = hi_lane ? exl3_hip_gload_u32(tp + ld + 32) : 0u;
            tp += tile_step;
            acc_tile(kt + 0, bl0, bl1, br0, br1);

            exl3_decode_lane_tile_3word(w1_a, w1_b, ld, bpw, words, rt_cb_id, bl0, bl1, br0, br1);
            w1_a = lo_lane ? exl3_hip_gload_u32(tp + ld) : 0u;
            w1_b = hi_lane ? exl3_hip_gload_u32(tp + ld + 32) : 0u;
            tp += tile_step;
            acc_tile(kt + 1, bl0, bl1, br0, br1);
        }
        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_3word(w0_a, w0_b, ld, bpw, words, rt_cb_id, bl0, bl1, br0, br1);
        acc_tile(kt_main + 0, bl0, bl1, br0, br1);
        exl3_decode_lane_tile_3word(w1_a, w1_b, ld, bpw, words, rt_cb_id, bl0, bl1, br0, br1);
        acc_tile(kt_main + 1, bl0, bl1, br0, br1);
        (void) tile_smem;
    }
}

// Polymorphic HIP super-chunk dispatcher (BPW_X2 == 0):
// Outside-the-loop bitrate dispatch into specialized 4-tile/2-tile unrolled loops (0 per-tile branches,
// 0 ring-shift v_movs, single pre-loop lane barrier -> 0 VGPR spills!).
template <int CHUNK_T, int K_SUPER>
__device__ __forceinline__ void exl3_hip_superchunk_poly(
    const uint16_t (&xrot)[CHUNK_T][K_SUPER * 128],
    const uint32_t*& tp,
    size_t tile_step,
    int n_kt_super,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int lane,
    int r0,
    float& c0_0, float& c0_1, float& c0_2, float& c0_3,
    float& c0_4, float& c0_5, float& c0_6, float& c0_7,
    float& c1_0, float& c1_1, float& c1_2, float& c1_3,
    float& c1_4, float& c1_5, float& c1_6, float& c1_7) {
    if (rt_cb_id == kExl3CbMul1) {
        auto run_reg = [&](auto tag) {
            constexpr int BPW = decltype(tag)::value;
            const uint32_t* tp_lane = tp + lane;
            exl3_hip_superchunk_t<BPW, kExl3CbMul1, CHUNK_T, K_SUPER, true>(
                xrot, tp_lane, tile_step, n_kt_super, nullptr,
                rt_bpw_x2, rt_cb_id, lane, r0,
                c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
            tp = tp_lane - lane;
        };
        switch (rt_bpw_x2) {
            case 3:  run_reg(std::integral_constant<int, 3>{});  return;
            case 4:  run_reg(std::integral_constant<int, 4>{});  return;
            case 5:  run_reg(std::integral_constant<int, 5>{});  return;
            case 6:  run_reg(std::integral_constant<int, 6>{});  return;
            case 7:  run_reg(std::integral_constant<int, 7>{});  return;
            case 8:  run_reg(std::integral_constant<int, 8>{});  return;
            case 9:  run_reg(std::integral_constant<int, 9>{});  return;
            case 10: run_reg(std::integral_constant<int, 10>{}); return;
            case 12: run_reg(std::integral_constant<int, 12>{}); return;
            default: break;
        }
    }
    exl3_hip_superchunk_t<0, -1, CHUNK_T, K_SUPER, true>(
        xrot, tp, tile_step, n_kt_super, nullptr,
        rt_bpw_x2, rt_cb_id, lane, r0,
        c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
}

template <int CHUNK_T, int EP_STRIDE>
__device__ __forceinline__ void exl3_hip_ep_scatter(
    float (&ep)[CHUNK_T][EP_STRIDE],
    int cb,
    int lane,
    int chunk_tok,
    float c0_0, float c0_1, float c0_2, float c0_3,
    float c0_4, float c0_5, float c0_6, float c0_7,
    float c1_0, float c1_1, float c1_2, float c1_3,
    float c1_4, float c1_5, float c1_6, float c1_7) {
    auto emit_tok = [&](int t, float v0, float v1) {
        const float s0 = exl3_reduce4(v0);
        const float s1 = exl3_reduce4(v1);
        if ((lane & 3) == 0) {
            ep[t][cb + 0] = s0;
            ep[t][cb + 8] = s1;
        }
    };
    emit_tok(0, c0_0, c1_0);
    if constexpr (CHUNK_T >= 4) {
        if (chunk_tok > 1) emit_tok(1, c0_1, c1_1);
        if (chunk_tok > 2) emit_tok(2, c0_2, c1_2);
        if (chunk_tok > 3) emit_tok(3, c0_3, c1_3);
    }
    if constexpr (CHUNK_T >= 8) {
        if (chunk_tok > 4) emit_tok(4, c0_4, c1_4);
        if (chunk_tok > 5) emit_tok(5, c0_5, c1_5);
        if (chunk_tok > 6) emit_tok(6, c0_6, c1_6);
        if (chunk_tok > 7) emit_tok(7, c0_7, c1_7);
    }
}

// Decode Kernel 1 (AMD RDNA2 HIP Wave32): Split-Gate/Up + Parallel Super-Chunk FWHT + 4-Tile Ring Pipeline
// Grid: (n_ff / 128, gy, 2) [or z=1 twice for mixed bpw_g != bpw_u], Block: 256 threads (8 Wave32s, 1 N-tile/wave).
// For T=1 (K_SUPER=16): all 8 waves precompute all 2048 elements of xrot in parallel with ONLY 1 barrier
// for the entire 128-tile matrix multiply (ZERO mid-loop barriers, ZERO L0 cache flushes!).
template <int BPW_X2, int CHUNK_T>
__global__ void __launch_bounds__(256, 8)
exl3_gu_256_hip_kernel(const unsigned long long* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups,
                       const int32_t* __restrict__ ent_tok,
                       const float* __restrict__ x_f32,
                       int n_embd,
                       int n_ff,
                       int proj_fixed,
                       float* __restrict__ gate_out,
                       float* __restrict__ up_out) {
    constexpr int kSuper    = (CHUNK_T == 1) ? 16 : 4;  // 4 KiB LDS for T=1/T=4, 8 KiB LDS for T=8
    constexpr int kEpStride = 132;
    union SmemUnion {
        struct {
            uint16_t xrot[CHUNK_T][kSuper * 128];
        } kphase;
        float ep[CHUNK_T][kEpStride];
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7 (1 N-tile per Wave32)
    const int lane    = tid & 31;
    const int r0      = (lane & 3) << 1;
    const int c0_tile = lane >> 2;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int ng      = *n_groups;

    const int proj = (proj_fixed < 0) ? static_cast<int>(blockIdx.z) : proj_fixed;
    const int nt   = (n_blk << 3) + warp;
    const int cb   = (warp << 4) + c0_tile;
    float* out_base = (proj == 0) ? gate_out : up_out;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const int bpw       = (BPW_X2 > 0) ? BPW_X2 : static_cast<int>(hdr->bpw_x2[proj]);
        const int words     = 4 * bpw;

        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));
        const uint16_t* suh     = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]);
        const uint16_t* svh     = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]) + n_base;
        const size_t tile_step  = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += CHUNK_T) {
            const int chunk_tok = (e1 - e_base < CHUNK_T) ? (e1 - e_base) : CHUNK_T;

            float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
            float c0_4 = 0.0f, c0_5 = 0.0f, c0_6 = 0.0f, c0_7 = 0.0f;
            float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
            float c1_4 = 0.0f, c1_5 = 0.0f, c1_6 = 0.0f, c1_7 = 0.0f;

            const uint32_t* tp = mat_u32 +
                static_cast<size_t>(nt) * static_cast<size_t>(words) + (kExl3HipRegTile<BPW_X2> ? lane : 0);

            for (int kc_base = 0; kc_base < n_kc; kc_base += kSuper) {
                if (kc_base > 0) __syncthreads();
                const int n_kc_cur = (n_kc - kc_base < kSuper) ? (n_kc - kc_base) : kSuper;

                // All 8 waves cooperatively compute (chunk_tok * n_kc_cur) 128-point FWHTs in parallel!
                const int total_jobs = chunk_tok * n_kc_cur;
                for (int job = warp; job < total_jobs; job += 8) {
                    const int t      = (CHUNK_T == 1) ? 0 : (job / n_kc_cur);
                    const int kc_loc = (CHUNK_T == 1) ? job : (job - t * n_kc_cur);
                    const int k_off  = (kc_base + kc_loc) << 7;
                    const float s0 = exl3_f16_load(suh + k_off + lane);
                    const float s1 = exl3_f16_load(suh + k_off + lane + 32);
                    const float s2 = exl3_f16_load(suh + k_off + lane + 64);
                    const float s3 = exl3_f16_load(suh + k_off + lane + 96);

                    const float* xt = x_f32 + static_cast<size_t>(ent_tok[e_base + t]) * static_cast<size_t>(n_embd) + k_off;
                    float v0 = xt[lane] * s0;
                    float v1 = xt[lane + 32] * s1;
                    float v2 = xt[lane + 64] * s2;
                    float v3 = xt[lane + 96] * s3;
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    const int loc_off = kc_loc << 7;
                    sm.kphase.xrot[t][loc_off + lane]      = exl3_f32_to_f16_bits(v0);
                    sm.kphase.xrot[t][loc_off + lane + 32] = exl3_f32_to_f16_bits(v1);
                    sm.kphase.xrot[t][loc_off + lane + 64] = exl3_f32_to_f16_bits(v2);
                    sm.kphase.xrot[t][loc_off + lane + 96] = exl3_f32_to_f16_bits(v3);
                }
                __syncthreads();

                const int n_kt_cur = n_kc_cur << 3;
                if constexpr (kExl3HipRegTile<BPW_X2>) {
                    if (cb_id == kExl3CbMul1) {
                        exl3_hip_superchunk_t<BPW_X2, kExl3CbMul1, CHUNK_T, kSuper>(
                            sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                            bpw, cb_id, lane, r0,
                            c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                            c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                    } else {
                        exl3_hip_superchunk_t<BPW_X2, -1, CHUNK_T, kSuper>(
                            sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                            bpw, cb_id, lane, r0,
                            c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                            c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                    }
                } else if constexpr (BPW_X2 == 0) {
                    exl3_hip_superchunk_poly<CHUNK_T, kSuper>(
                        sm.kphase.xrot, tp, tile_step, n_kt_cur,
                        bpw, cb_id, lane, r0,
                        c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                } else {
                    exl3_hip_superchunk_t<BPW_X2, -1, CHUNK_T, kSuper>(
                        sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                        bpw, cb_id, lane, r0,
                        c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                }
            }

            __syncthreads();
            exl3_hip_ep_scatter<CHUNK_T, kEpStride>(
                sm.ep, cb, lane, chunk_tok,
                c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
            __syncthreads();

            if (warp < chunk_tok) {
                const float sv0 = exl3_f16_load(svh + lane);
                const float sv1 = exl3_f16_load(svh + lane + 32);
                const float sv2 = exl3_f16_load(svh + lane + 64);
                const float sv3 = exl3_f16_load(svh + lane + 96);

                float v0 = sm.ep[warp][lane];
                float v1 = sm.ep[warp][lane + 32];
                float v2 = sm.ep[warp][lane + 64];
                float v3 = sm.ep[warp][lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);

                float* dst = out_base + static_cast<size_t>(e_base + warp) * static_cast<size_t>(n_ff) + n_base;
                dst[lane]      = v0 * sv0;
                dst[lane + 32] = v1 * sv1;
                dst[lane + 64] = v2 * sv2;
                dst[lane + 96] = v3 * sv3;
            }
            __syncthreads();
        }
    }
}

// Decode Kernel 2 (AMD RDNA2 HIP Wave32): Fused SwiGLU/GeGLU + Parallel Super-Chunk FWHT + Down Projection
// Reads L2/Infinity-Cache-hot `gate_in` & `up_in` and fuses `act(gate, up) * suh_d` into input FWHT.
// For n_ff=512 (n_kc=4): ALL 4 chunks precomputed in parallel with ONLY 1 barrier for the entire Down matmul!
// Grid: (n_embd / 128, gy), Block: 256 threads (8 Wave32s, 1 N-tile/wave), STACK:0!
template <int BPW_D_X2, int CHUNK_T>
__global__ void __launch_bounds__(256, 8)
exl3_down_256_hip_kernel(const unsigned long long* __restrict__ grp_ptr,
                         const int32_t* __restrict__ grp_start,
                         const int32_t* __restrict__ n_groups,
                         const int32_t* __restrict__ ent_dst,
                         const float* __restrict__ gate_in,
                         const float* __restrict__ up_in,
                         int n_embd,
                         int n_ff,
                         int act,
                         float* __restrict__ out) {
    constexpr int kSuper    = 4;  // 1 KiB (T=1), 4 KiB (T=4), 8 KiB (T=8); covers full n_ff=512 in 1 shot!
    constexpr int kEpStride = 132;
    union SmemUnion {
        struct {
            uint16_t xrot[CHUNK_T][kSuper * 128];
        } kphase;
        float ep[CHUNK_T][kEpStride];
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7
    const int lane    = tid & 31;
    const int r0      = (lane & 3) << 1;
    const int c0_tile = lane >> 2;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk << 7;
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;
    const int ng      = *n_groups;

    const int nt = (n_blk << 3) + warp;
    const int cb = (warp << 4) + c0_tile;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
        const int words_d   = 4 * bpw_d;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const uint16_t* suh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
        const uint16_t* svh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
        const size_t tile_step   = static_cast<size_t>(n_tiles) * static_cast<size_t>(words_d);

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += CHUNK_T) {
            const int chunk_tok = (e1 - e_base < CHUNK_T) ? (e1 - e_base) : CHUNK_T;

            float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
            float c0_4 = 0.0f, c0_5 = 0.0f, c0_6 = 0.0f, c0_7 = 0.0f;
            float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
            float c1_4 = 0.0f, c1_5 = 0.0f, c1_6 = 0.0f, c1_7 = 0.0f;

            const uint32_t* tp = down_u32 +
                static_cast<size_t>(nt) * static_cast<size_t>(words_d) + (kExl3HipRegTile<BPW_D_X2> ? lane : 0);

            for (int kc_base = 0; kc_base < n_kc; kc_base += kSuper) {
                if (kc_base > 0) __syncthreads();
                const int n_kc_cur = (n_kc - kc_base < kSuper) ? (n_kc - kc_base) : kSuper;

                const int total_jobs = chunk_tok * n_kc_cur;
                for (int job = warp; job < total_jobs; job += 8) {
                    const int t      = (CHUNK_T == 1) ? 0 : (job / n_kc_cur);
                    const int kc_loc = (CHUNK_T == 1) ? job : (job - t * n_kc_cur);
                    const int k_off  = (kc_base + kc_loc) << 7;

                    const float sd0 = exl3_f16_load(suh_d + k_off + lane);
                    const float sd1 = exl3_f16_load(suh_d + k_off + lane + 32);
                    const float sd2 = exl3_f16_load(suh_d + k_off + lane + 64);
                    const float sd3 = exl3_f16_load(suh_d + k_off + lane + 96);

                    const size_t h_off = static_cast<size_t>(e_base + t) * static_cast<size_t>(n_ff) + static_cast<size_t>(k_off);
                    const float* gt = gate_in + h_off;
                    const float* ut = up_in   + h_off;
                    float v0 = exl3_apply_act(gt[lane],      ut[lane],      act) * sd0;
                    float v1 = exl3_apply_act(gt[lane + 32], ut[lane + 32], act) * sd1;
                    float v2 = exl3_apply_act(gt[lane + 64], ut[lane + 64], act) * sd2;
                    float v3 = exl3_apply_act(gt[lane + 96], ut[lane + 96], act) * sd3;
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    const int loc_off = kc_loc << 7;
                    sm.kphase.xrot[t][loc_off + lane]      = exl3_f32_to_f16_bits(v0);
                    sm.kphase.xrot[t][loc_off + lane + 32] = exl3_f32_to_f16_bits(v1);
                    sm.kphase.xrot[t][loc_off + lane + 64] = exl3_f32_to_f16_bits(v2);
                    sm.kphase.xrot[t][loc_off + lane + 96] = exl3_f32_to_f16_bits(v3);
                }
                __syncthreads();

                const int n_kt_cur = n_kc_cur << 3;
                if constexpr (kExl3HipRegTile<BPW_D_X2>) {
                    if (cb_id == kExl3CbMul1) {
                        exl3_hip_superchunk_t<BPW_D_X2, kExl3CbMul1, CHUNK_T, kSuper>(
                            sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                            bpw_d, cb_id, lane, r0,
                            c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                            c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                    } else {
                        exl3_hip_superchunk_t<BPW_D_X2, -1, CHUNK_T, kSuper>(
                            sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                            bpw_d, cb_id, lane, r0,
                            c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                            c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                    }
                } else if constexpr (BPW_D_X2 == 0) {
                    exl3_hip_superchunk_poly<CHUNK_T, kSuper>(
                        sm.kphase.xrot, tp, tile_step, n_kt_cur,
                        bpw_d, cb_id, lane, r0,
                        c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                } else {
                    exl3_hip_superchunk_t<BPW_D_X2, -1, CHUNK_T, kSuper>(
                        sm.kphase.xrot, tp, tile_step, n_kt_cur, nullptr,
                        bpw_d, cb_id, lane, r0,
                        c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                        c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
                }
            }

            __syncthreads();
            exl3_hip_ep_scatter<CHUNK_T, kEpStride>(
                sm.ep, cb, lane, chunk_tok,
                c0_0, c0_1, c0_2, c0_3, c0_4, c0_5, c0_6, c0_7,
                c1_0, c1_1, c1_2, c1_3, c1_4, c1_5, c1_6, c1_7);
            __syncthreads();

            if (warp < chunk_tok) {
                const float vd_s0 = exl3_f16_load(svh_d + lane);
                const float vd_s1 = exl3_f16_load(svh_d + lane + 32);
                const float vd_s2 = exl3_f16_load(svh_d + lane + 64);
                const float vd_s3 = exl3_f16_load(svh_d + lane + 96);

                float v0 = sm.ep[warp][lane];
                float v1 = sm.ep[warp][lane + 32];
                float v2 = sm.ep[warp][lane + 64];
                float v3 = sm.ep[warp][lane + 96];
                exl3_warp_fwht_128(v0, v1, v2, v3, lane);

                float* dst = out + static_cast<size_t>(ent_dst[e_base + warp]) * static_cast<size_t>(n_embd) + n_base;
                dst[lane]      = v0 * vd_s0;
                dst[lane + 32] = v1 * vd_s1;
                dst[lane + 64] = v2 * vd_s2;
                dst[lane + 96] = v3 * vd_s3;
            }
            __syncthreads();
        }
    }
}
#endif  // !defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Optimized Prefill / Parity 2D H_128 FP16 Reconstruction Core
// ---------------------------------------------------------------------------
// Reconstructs one 128x128 block (kb, nb) of W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh)
// and writes transposed [N, K] FP16 to `dst_nk[(nb*128 + n) * row_stride + row_offset + kb*128 + k]`.
//
// Key optimizations (32.0 KiB exact SMEM/LDS -> 3 CTAs/SM on sm_86/sm_89/sm_120, 2 CTAs/CU on gfx1032):
//   - Zero SMEM for tile staging (register-only warp-shuffle bit extraction for ALL bpw_x2 in [2..16],
//     with specialized BPW_X2 in {4, 5, 8} + kExl3CbMul1 dp4a/udot4 fast paths + 2-tile prefetching)
//     and zero SMEM for svh (L1-cached broadcast load).
//   - CUDA sm_80+: Tensor-Core H_128 = H_16 (x) H_8 factorization using mma.sync.m16n8k16 for 2D H_16
//     in-register directly from decoded B-fragments + in-register FP32 H_8 along N -> ONLY 1 __syncthreads()
//     in the entire kernel, 32.0 KiB XOR-swizzled bank-conflict-free SMEM, 3-stage H_8 along K, and
//     coalesced 64-bit uint2 (256 B/warp) global stores.
//   - AMD HIP (gfx1032) & pre-sm_80 fallback: 256-thread (8 Wave32) XOR-swizzled 32.0 KiB LDS,
//     paired uint32_t (half2) loads/stores, contiguous warp-FWHT, and coalesced 64-bit uint2 stores.

__device__ __forceinline__ void exl3_load_decode_tile_generic_reg(
    const uint32_t* __restrict__ tile_gmem,
    int lane,
    int bpw_x2,
    uint8_t cb_id,
    uint32_t& b_l0,
    uint32_t& b_l1,
    uint32_t& b_r0,
    uint32_t& b_r1) {
    const int words = 4 * bpw_x2;
#if defined(__HIPCC__)
    const uint32_t w0 = (lane < words) ? exl3_hip_gload_u32(tile_gmem + lane) : 0u;
    const uint32_t w1 = (words > 32 && lane + 32 < words) ? exl3_hip_gload_u32(tile_gmem + lane + 32) : 0u;
#else
    const uint32_t w0 = (lane < words) ? __ldg(tile_gmem + lane) : 0u;
    const uint32_t w1 = (words > 32 && lane + 32 < words) ? __ldg(tile_gmem + lane + 32) : 0u;
#endif
    exl3_decode_lane_tile_3word(w0, w1, lane, bpw_x2, words, cb_id, b_l0, b_l1, b_r0, b_r1);
}

__device__ __forceinline__ void exl3_store_f16x4(uint16_t* dst, uint32_t p0, uint32_t p1) {
    if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
        *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    } else {
        dst[0] = static_cast<uint16_t>(p0 & 0xFFFFu);
        dst[1] = static_cast<uint16_t>(p0 >> 16);
        dst[2] = static_cast<uint16_t>(p1 & 0xFFFFu);
        dst[3] = static_cast<uint16_t>(p1 >> 16);
    }
}

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int exl3_tc_swiz_k(int k) {
    return (((k & 7) << 2) ^ (k >> 2)) & 31;
}

__device__ __forceinline__ void exl3_mma_m16n8k16_f16_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0u), "r"(0u));
}

__device__ __forceinline__ uint4 exl3_tc_tile_h16_2d(
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    uint32_t ha_pos) {
    const uint32_t ha_neg = ha_pos ^ 0x80008000u;
    uint32_t a0, a1, a2, a3;
    exl3_mma_m16n8k16_f16_f16(a0, a1, ha_pos, ha_pos, ha_pos, ha_neg, bl0, bl1);
    exl3_mma_m16n8k16_f16_f16(a2, a3, ha_pos, ha_pos, ha_pos, ha_neg, br0, br1);
    uint32_t c0, c1, c2, c3;
    exl3_mma_m16n8k16_f16_f16(c0, c1, a0, a1, a2, a3, ha_pos, ha_pos);
    exl3_mma_m16n8k16_f16_f16(c2, c3, a0, a1, a2, a3, ha_pos, ha_neg);
    return make_uint4(c0, c1, c2, c3);
}

template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_tc_step1_reg(
    const uint32_t* __restrict__ row_tiles,
    int lane,
    uint8_t rt_cb_id,
    uint32_t ha_pos,
    uint4& t0, uint4& t1, uint4& t2, uint4& t3,
    uint4& t4, uint4& t5, uint4& t6, uint4& t7) {
    constexpr int kWords = 4 * BPW_X2;
    const uint32_t* tp = row_tiles + lane;
    Exl3RegTileWord<BPW_X2> w_cur  = exl3_load_tile_reg_lane<BPW_X2>(tp, lane); tp += kWords;
    Exl3RegTileWord<BPW_X2> w_next = exl3_load_tile_reg_lane<BPW_X2>(tp, lane); tp += kWords;
    auto step = [&](uint4& dst, bool load_more) {
        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_reg<BPW_X2, CB_ID>(w_cur, lane, rt_cb_id, bl0, bl1, br0, br1);
        w_cur = w_next;
        if (load_more) {
            w_next = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
            tp += kWords;
        }
        dst = exl3_tc_tile_h16_2d(bl0, bl1, br0, br1, ha_pos);
    };
    step(t0, true);
    step(t1, true);
    step(t2, true);
    step(t3, true);
    step(t4, true);
    step(t5, true);
    step(t6, false);
    step(t7, false);
}

__device__ __forceinline__ void exl3_tc_h8_store_channel(
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7,
    uint32_t (&s_blk_u32)[128][64],
    int k,
    int n2_base) {
    // Unnormalized H_8 in FP16x2 (0.125 = 1/8 = 1/sqrt(8)*1/sqrt(8) exact power of 2 folded into Step 3!)
    const __half2 h0 = exl3_u32_to_h2(p0), h1 = exl3_u32_to_h2(p1);
    const __half2 h2 = exl3_u32_to_h2(p2), h3 = exl3_u32_to_h2(p3);
    const __half2 h4 = exl3_u32_to_h2(p4), h5 = exl3_u32_to_h2(p5);
    const __half2 h6 = exl3_u32_to_h2(p6), h7 = exl3_u32_to_h2(p7);
    const __half2 a0 = __hadd2(h0, h1), a1 = __hsub2(h0, h1);
    const __half2 a2 = __hadd2(h2, h3), a3 = __hsub2(h2, h3);
    const __half2 a4 = __hadd2(h4, h5), a5 = __hsub2(h4, h5);
    const __half2 a6 = __hadd2(h6, h7), a7 = __hsub2(h6, h7);
    const __half2 b0 = __hadd2(a0, a2), b1 = __hadd2(a1, a3);
    const __half2 b2 = __hsub2(a0, a2), b3 = __hsub2(a1, a3);
    const __half2 b4 = __hadd2(a4, a6), b5 = __hadd2(a5, a7);
    const __half2 b6 = __hsub2(a4, a6), b7 = __hsub2(a5, a7);
    const int sw = exl3_tc_swiz_k(k);
    uint32_t* row = s_blk_u32[k];
    row[(0  + n2_base) ^ sw] = exl3_h2_to_u32(__hadd2(b0, b4));
    row[(8  + n2_base) ^ sw] = exl3_h2_to_u32(__hadd2(b1, b5));
    row[(16 + n2_base) ^ sw] = exl3_h2_to_u32(__hadd2(b2, b6));
    row[(24 + n2_base) ^ sw] = exl3_h2_to_u32(__hadd2(b3, b7));
    row[(32 + n2_base) ^ sw] = exl3_h2_to_u32(__hsub2(b0, b4));
    row[(40 + n2_base) ^ sw] = exl3_h2_to_u32(__hsub2(b1, b5));
    row[(48 + n2_base) ^ sw] = exl3_h2_to_u32(__hsub2(b2, b6));
    row[(56 + n2_base) ^ sw] = exl3_h2_to_u32(__hsub2(b3, b7));
}

__device__ __forceinline__ void exl3_tc_phase12_generic(
    const uint32_t* __restrict__ row_tiles,
    int warp,
    int lane,
    int bpw_x2,
    uint8_t cb_id,
    uint32_t ha_pos,
    uint32_t (&s_blk_u32)[128][64]) {
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int k_lo    = (warp << 4) + groupID;
    const int k_hi    = k_lo + 8;
    const int sw_lo   = exl3_tc_swiz_k(k_lo);
    const int sw_hi   = exl3_tc_swiz_k(k_hi);
    const size_t words = static_cast<size_t>(4 * bpw_x2);
    const uint32_t* tp = row_tiles;
#pragma unroll 1
    for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
        uint32_t bl0, bl1, br0, br1;
        exl3_load_decode_tile_generic_reg(tp, lane, bpw_x2, cb_id, bl0, bl1, br0, br1);
        tp += words;
        const uint4 v = exl3_tc_tile_h16_2d(bl0, bl1, br0, br1, ha_pos);
        const int base_n2 = nt_loc << 3;
        s_blk_u32[k_lo][(base_n2 + tid_g)     ^ sw_lo] = v.x;
        s_blk_u32[k_hi][(base_n2 + tid_g)     ^ sw_hi] = v.y;
        s_blk_u32[k_lo][(base_n2 + tid_g + 4) ^ sw_lo] = v.z;
        s_blk_u32[k_hi][(base_n2 + tid_g + 4) ^ sw_hi] = v.w;
    }
    auto h8_inplace = [&](int k, int n2_base) {
        const int sw = exl3_tc_swiz_k(k);
        const uint32_t* row = s_blk_u32[k];
        exl3_tc_h8_store_channel(
            row[(0  + n2_base) ^ sw], row[(8  + n2_base) ^ sw],
            row[(16 + n2_base) ^ sw], row[(24 + n2_base) ^ sw],
            row[(32 + n2_base) ^ sw], row[(40 + n2_base) ^ sw],
            row[(48 + n2_base) ^ sw], row[(56 + n2_base) ^ sw],
            s_blk_u32, k, n2_base);
    };
    h8_inplace(k_lo, tid_g);
    h8_inplace(k_hi, tid_g);
    h8_inplace(k_lo, tid_g + 4);
    h8_inplace(k_hi, tid_g + 4);
}

__device__ __forceinline__ void exl3_tc_h8_store_4ch(
    uint4 t0, uint4 t1, uint4 t2, uint4 t3,
    uint4 t4, uint4 t5, uint4 t6, uint4 t7,
    uint32_t (&s_blk_u32)[128][64]) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
    const int k_lo    = (warp << 4) + groupID;
    const int k_hi    = k_lo + 8;
    exl3_tc_h8_store_channel(t0.x, t1.x, t2.x, t3.x, t4.x, t5.x, t6.x, t7.x, s_blk_u32, k_lo, tid_g);
    exl3_tc_h8_store_channel(t0.y, t1.y, t2.y, t3.y, t4.y, t5.y, t6.y, t7.y, s_blk_u32, k_hi, tid_g);
    exl3_tc_h8_store_channel(t0.z, t1.z, t2.z, t3.z, t4.z, t5.z, t6.z, t7.z, s_blk_u32, k_lo, tid_g + 4);
    exl3_tc_h8_store_channel(t0.w, t1.w, t2.w, t3.w, t4.w, t5.w, t6.w, t7.w, s_blk_u32, k_hi, tid_g + 4);
}

template <int BPW_SPEC, int CB_SPEC>
__device__ __forceinline__ void exl3_tc_phase12(
    const uint32_t* __restrict__ trellis_u32,
    int N,
    int rt_bpw_x2,
    uint8_t rt_cb_id,
    int kb,
    int nb,
    uint32_t (&s_blk_u32)[128][64]) {

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7 (kt_loc)
    const int lane    = tid & 31;
    const int groupID = lane >> 2;      // 0..7
    const int tid_g   = lane & 3;       // 0..3
    const int n_tiles = N >> 4;
    const int bpw_x2  = (BPW_SPEC > 0) ? BPW_SPEC : rt_bpw_x2;
    const uint8_t cb_id = (CB_SPEC >= 0) ? static_cast<uint8_t>(CB_SPEC) : rt_cb_id;
    const int words   = 4 * bpw_x2;

    // Constant H_16 (+/-0.25f FP16) fragment in 1 register (zero SMEM / zero memory loads!)
    const uint32_t hs0    = (__popc(groupID & (tid_g << 1)) & 1u) << 15;
    const uint32_t hs1    = (__popc(groupID & ((tid_g << 1) | 1)) & 1u) << 15;
    const uint32_t ha_pos = (0x3400u | hs0) | ((0x3400u | hs1) << 16);

    const int kt = (kb << 3) + warp;
    const size_t row_tile_off =
        (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nb << 3)) *
        static_cast<size_t>(words);
    const uint32_t* row_tiles = trellis_u32 + row_tile_off;

    // Step 1 + Step 2 fused per branch so t0..t7 NEVER cross an if/else phi-node merge (STACK:0 LOCAL:0!).
    if constexpr (kExl3RegTile<BPW_SPEC>) {
        uint4 t0, t1, t2, t3, t4, t5, t6, t7;
        exl3_tc_step1_reg<BPW_SPEC, CB_SPEC>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7);
        exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32);
    } else if constexpr (BPW_SPEC == -1) {
        exl3_tc_phase12_generic(row_tiles, warp, lane, bpw_x2, cb_id, ha_pos, s_blk_u32);
    } else {
        // Self-describing blob kernel: uniform runtime dispatch on (cb_id, bpw_x2)
        if (cb_id == kExl3CbMul1) {
            switch (bpw_x2) {
                case 3: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<3, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 4: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<4, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 5: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<5, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 6: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<6, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 7: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<7, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 8: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<8, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 9: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<9, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 10: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<10, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                case 12: { uint4 t0, t1, t2, t3, t4, t5, t6, t7; exl3_tc_step1_reg<12, kExl3CbMul1>(row_tiles, lane, cb_id, ha_pos, t0, t1, t2, t3, t4, t5, t6, t7); exl3_tc_h8_store_4ch(t0, t1, t2, t3, t4, t5, t6, t7, s_blk_u32); return; }
                default: break;
            }
        }
        exl3_tc_phase12_generic(row_tiles, warp, lane, bpw_x2, cb_id, ha_pos, s_blk_u32);
    }
}

template <bool GUARANTEED_ALIGNED>
__device__ __forceinline__ void exl3_tc_phase3(
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    int kb,
    int nb,
    uint16_t* __restrict__ dst_nk,
    int64_t row_stride,
    int64_t row_offset,
    const uint32_t (&s_blk_u32)[128][64]) {

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Step 3: 3-stage FP16x2 H_8 along K (ONLY 12 SHFL per 2 rows!) + scale by 0.125*suh*svh + uint2 stores
    const int k_base = kb << 7;
    const int k0     = lane << 2;
    const uint2 suh_u2 = __ldg(reinterpret_cast<const uint2*>(suh + k_base + k0));
    const __half2 kScale18 = __float2half2_rn(0.125f);
    const __half2 suh_01_h2 = __hmul2(exl3_u32_to_h2(suh_u2.x), kScale18);
    const __half2 suh_23_h2 = __hmul2(exl3_u32_to_h2(suh_u2.y), kScale18);
    const uint32_t suh_01_u = exl3_h2_to_u32(suh_01_h2);
    const uint32_t suh_23_u = exl3_h2_to_u32(suh_23_h2);
    const __half2 sk0_h2 = exl3_u32_to_h2(__byte_perm(suh_01_u, 0u, 0x1010u));
    const __half2 sk1_h2 = exl3_u32_to_h2(__byte_perm(suh_01_u, 0u, 0x3232u));
    const __half2 sk2_h2 = exl3_u32_to_h2(__byte_perm(suh_23_u, 0u, 0x1010u));
    const __half2 sk3_h2 = exl3_u32_to_h2(__byte_perm(suh_23_u, 0u, 0x3232u));

    const int sw0 = exl3_tc_swiz_k(k0 + 0);
    const int sw1 = exl3_tc_swiz_k(k0 + 1);
    const int sw2 = exl3_tc_swiz_k(k0 + 2);
    const int sw3 = exl3_tc_swiz_k(k0 + 3);
    const int64_t n_base = static_cast<int64_t>(nb) << 7;
    const bool aligned = GUARANTEED_ALIGNED ||
                         ((reinterpret_cast<uintptr_t>(dst_nk + row_offset) & 7u) == 0u && ((row_stride & 3) == 0));

#pragma unroll 1
    for (int n2 = warp; n2 < 64; n2 += 8) {
        const __half2 sv_h2 = exl3_u32_to_h2(__ldg(reinterpret_cast<const uint32_t*>(svh + n_base + (n2 << 1))));

        __half2 h0 = exl3_u32_to_h2(s_blk_u32[k0 + 0][n2 ^ sw0]);
        __half2 h1 = exl3_u32_to_h2(s_blk_u32[k0 + 1][n2 ^ sw1]);
        __half2 h2 = exl3_u32_to_h2(s_blk_u32[k0 + 2][n2 ^ sw2]);
        __half2 h3 = exl3_u32_to_h2(s_blk_u32[k0 + 3][n2 ^ sw3]);

#pragma unroll
        for (int mask = 4; mask < 32; mask <<= 1) {
            const __half2 o0 = exl3_u32_to_h2(__shfl_xor_sync(0xFFFFFFFFu, exl3_h2_to_u32(h0), mask));
            const __half2 o1 = exl3_u32_to_h2(__shfl_xor_sync(0xFFFFFFFFu, exl3_h2_to_u32(h1), mask));
            const __half2 o2 = exl3_u32_to_h2(__shfl_xor_sync(0xFFFFFFFFu, exl3_h2_to_u32(h2), mask));
            const __half2 o3 = exl3_u32_to_h2(__shfl_xor_sync(0xFFFFFFFFu, exl3_h2_to_u32(h3), mask));
            if (lane & mask) {
                h0 = __hsub2(o0, h0);
                h1 = __hsub2(o1, h1);
                h2 = __hsub2(o2, h2);
                h3 = __hsub2(o3, h3);
            } else {
                h0 = __hadd2(h0, o0);
                h1 = __hadd2(h1, o1);
                h2 = __hadd2(h2, o2);
                h3 = __hadd2(h3, o3);
            }
        }

        const uint32_t q0 = exl3_h2_to_u32(__hmul2(__hmul2(h0, sv_h2), sk0_h2));
        const uint32_t q1 = exl3_h2_to_u32(__hmul2(__hmul2(h1, sv_h2), sk1_h2));
        const uint32_t q2 = exl3_h2_to_u32(__hmul2(__hmul2(h2, sv_h2), sk2_h2));
        const uint32_t q3 = exl3_h2_to_u32(__hmul2(__hmul2(h3, sv_h2), sk3_h2));

        const uint32_t r0_01 = __byte_perm(q0, q1, 0x5410u);
        const uint32_t r0_23 = __byte_perm(q2, q3, 0x5410u);
        const uint32_t r1_01 = __byte_perm(q0, q1, 0x7632u);
        const uint32_t r1_23 = __byte_perm(q2, q3, 0x7632u);

        const int64_t row_n0 = n_base + static_cast<int64_t>(n2 << 1);
        uint16_t* dst_r0 = dst_nk + row_n0 * row_stride + row_offset + k_base + k0;
        uint16_t* dst_r1 = dst_r0 + row_stride;

        if (aligned) {
            *reinterpret_cast<uint2*>(dst_r0) = make_uint2(r0_01, r0_23);
            *reinterpret_cast<uint2*>(dst_r1) = make_uint2(r1_01, r1_23);
        } else {
            exl3_store_f16x4(dst_r0, r0_01, r0_23);
            exl3_store_f16x4(dst_r1, r1_01, r1_23);
        }
    }
}

template <bool GUARANTEED_ALIGNED, int BPW_SPEC = 0, int CB_SPEC = -1>
__device__ __forceinline__ void exl3_reconstruct_block_128x128(
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    int K,
    int N,
    int bpw_x2,
    uint8_t cb_id,
    int kb,
    int nb,
    uint16_t* __restrict__ dst_nk,
    int64_t row_stride,
    int64_t row_offset,
    uint32_t (&s_blk_u32)[128][64]) {
    exl3_tc_phase12<BPW_SPEC, CB_SPEC>(trellis_u32, N, bpw_x2, cb_id, kb, nb, s_blk_u32);
    __syncthreads();
    exl3_tc_phase3<GUARANTEED_ALIGNED>(suh, svh, kb, nb, dst_nk, row_stride, row_offset, s_blk_u32);
    (void) K;
}
#else
// AMD HIP (gfx1032 Wave32) & pre-sm_80 CUDA: 256 threads (8 warps), exact 32.0 KiB XOR-swizzled LDS
// (2 CTAs/CU on 64 KiB RDNA2 LDS), zero-LDS register tile decode, paired uint32_t FWHT, uint2 stores.
__device__ __forceinline__ int exl3_swiz_n(int n) {
    return ((n & 7) << 2) | ((n >> 3) & 3);
}

__device__ __forceinline__ void exl3_warp_fwht_128_contig_unscaled(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    exl3_warp_fwht_stage<1>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<2>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<4>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<8>(v0, v1, v2, v3, lane);
    exl3_warp_fwht_stage<16>(v0, v1, v2, v3, lane);
}

template <bool GUARANTEED_ALIGNED, int BPW_SPEC = 0, int CB_SPEC = -1>
__device__ __forceinline__ void exl3_reconstruct_block_128x128(
    const uint32_t* __restrict__ trellis_u32,
    const uint16_t* __restrict__ suh,
    const uint16_t* __restrict__ svh,
    int K,
    int N,
    int bpw_x2,
    uint8_t cb_id,
    int kb,
    int nb,
    uint16_t* __restrict__ dst_nk,
    int64_t row_stride,
    int64_t row_offset,
    uint32_t (&s_blk_u32)[128][64]) {
    (void) BPW_SPEC; (void) CB_SPEC;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n_tiles = N >> 4;
    const int words   = 4 * bpw_x2;
    const int k2_loc  = lane & 3;
    const int c0      = lane >> 2;

    // Step 1: Decode 8x8 = 64 tiles of 16x16 into s_blk_u32[n][k2 ^ swiz_n(n)] (zero bank conflicts!)
    for (int t_idx = warp; t_idx < 64; t_idx += 8) {
        const int kt_loc = t_idx >> 3;
        const int nt_loc = t_idx & 7;
        const int kt     = (kb << 3) + kt_loc;
        const int nt     = (nb << 3) + nt_loc;
        const uint32_t* tile_ptr = trellis_u32 +
            (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
            static_cast<size_t>(words);

        uint32_t bl0, bl1, br0, br1;
#if defined(__HIPCC__)
        if (cb_id == kExl3CbMul1 && bpw_x2 == 12) {
            const auto w = exl3_hip_load_tile_reg_lane<12>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<12, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 10) {
            const auto w = exl3_hip_load_tile_reg_lane<10>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<10, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 9) {
            const auto w = exl3_hip_load_tile_reg_lane<9>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<9, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 8) {
            const auto w = exl3_hip_load_tile_reg_lane<8>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<8, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 7) {
            const auto w = exl3_hip_load_tile_reg_lane<7>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<7, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 6) {
            const auto w = exl3_hip_load_tile_reg_lane<6>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<6, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 5) {
            const auto w = exl3_hip_load_tile_reg_lane<5>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<5, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 4) {
            const auto w = exl3_hip_load_tile_reg_lane<4>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<4, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else if (cb_id == kExl3CbMul1 && bpw_x2 == 3) {
            const auto w = exl3_hip_load_tile_reg_lane<3>(tile_ptr + lane, lane);
            exl3_hip_decode_lane_tile_reg<3, kExl3CbMul1>(w, lane, cb_id, bl0, bl1, br0, br1);
        } else {
            exl3_load_decode_tile_generic_reg(tile_ptr, lane, bpw_x2, cb_id, bl0, bl1, br0, br1);
        }
#else
        exl3_load_decode_tile_generic_reg(tile_ptr, lane, bpw_x2, cb_id, bl0, bl1, br0, br1);
#endif
        const int k2_lo = (kt_loc << 3) + k2_loc;
        const int k2_hi = k2_lo + 4;
        const int n_lo  = (nt_loc << 4) + c0;
        const int n_hi  = n_lo + 8;
        const int sw_lo = exl3_swiz_n(n_lo);
        const int sw_hi = exl3_swiz_n(n_hi);
        s_blk_u32[n_lo][k2_lo ^ sw_lo] = bl0;
        s_blk_u32[n_lo][k2_hi ^ sw_lo] = bl1;
        s_blk_u32[n_hi][k2_lo ^ sw_hi] = br0;
        s_blk_u32[n_hi][k2_hi ^ sw_hi] = br1;
    }
    __syncthreads();

    // Step 2: Paired column-wise 128-point FWHT along N (8 warps x 8 k2-pairs = 128 k-cols)
    const int sw_lane = exl3_swiz_n(lane);
    for (int k2 = warp; k2 < 64; k2 += 8) {
        const int col = k2 ^ sw_lane;
        const float2 p0 = exl3_unpack_h2(s_blk_u32[lane +  0][col]);
        const float2 p1 = exl3_unpack_h2(s_blk_u32[lane + 32][col]);
        const float2 p2 = exl3_unpack_h2(s_blk_u32[lane + 64][col]);
        const float2 p3 = exl3_unpack_h2(s_blk_u32[lane + 96][col]);
        float a0 = p0.x, a1 = p1.x, a2 = p2.x, a3 = p3.x;
        float b0 = p0.y, b1 = p1.y, b2 = p2.y, b3 = p3.y;
        exl3_warp_fwht_128(a0, a1, a2, a3, lane);
        exl3_warp_fwht_128(b0, b1, b2, b3, lane);
        s_blk_u32[lane +  0][col] = exl3_pack_h2_rn(a0, b0);
        s_blk_u32[lane + 32][col] = exl3_pack_h2_rn(a1, b1);
        s_blk_u32[lane + 64][col] = exl3_pack_h2_rn(a2, b2);
        s_blk_u32[lane + 96][col] = exl3_pack_h2_rn(a3, b3);
    }
    __syncthreads();

    // Step 3: Row-wise 128-point FWHT along K + scale by suh * svh + coalesced uint2 stores
    const int k_base = kb << 7;
    const int k0     = lane << 2;
    const uint2 suh_u2 = *reinterpret_cast<const uint2*>(suh + k_base + k0);
    const float2 suh_01 = exl3_unpack_h2(suh_u2.x);
    const float2 suh_23 = exl3_unpack_h2(suh_u2.y);
    const float sk0 = suh_01.x * kExl3HadScale;
    const float sk1 = suh_01.y * kExl3HadScale;
    const float sk2 = suh_23.x * kExl3HadScale;
    const float sk3 = suh_23.y * kExl3HadScale;

    const int64_t n_base = static_cast<int64_t>(nb) << 7;
    for (int n = warp; n < 128; n += 8) {
        const int sw = exl3_swiz_n(n);
        const uint2 row_u2 = reinterpret_cast<const uint2*>(s_blk_u32[n])[lane ^ (sw >> 1)];
        const uint32_t lo_u32 = (sw & 1) ? row_u2.y : row_u2.x;
        const uint32_t hi_u32 = (sw & 1) ? row_u2.x : row_u2.y;
        const float2 f0 = exl3_unpack_h2(lo_u32);
        const float2 f1 = exl3_unpack_h2(hi_u32);
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        exl3_warp_fwht_128_contig_unscaled(v0, v1, v2, v3, lane);

        const float sv = exl3_f16_load(svh + n_base + n);
        uint16_t* dst = dst_nk + (n_base + static_cast<int64_t>(n)) * row_stride + row_offset + k_base + k0;
        const uint32_t o0 = exl3_pack_h2_rn(v0 * sv * sk0, v1 * sv * sk1);
        const uint32_t o1 = exl3_pack_h2_rn(v2 * sv * sk2, v3 * sv * sk3);
        if constexpr (GUARANTEED_ALIGNED) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(o0, o1);
        } else {
            exl3_store_f16x4(dst, o0, o1);
        }
    }
    (void) K;
}
#endif

#if defined(__HIPCC__)
#define EXL3_TC_MIN_BLOCKS_PER_SM 2
#else
#define EXL3_TC_MIN_BLOCKS_PER_SM 3
#endif

template <int BPW_SPEC, int CB_SPEC>
__global__ void __launch_bounds__(256, EXL3_TC_MIN_BLOCKS_PER_SM)
exl3_reconstruct_f16_kernel(const uint32_t* __restrict__ trellis_u32,
                            const uint16_t* __restrict__ suh,
                            const uint16_t* __restrict__ svh,
                            int K,
                            int N,
                            int bpw_x2,
                            uint8_t cb_id,
                            uint16_t* __restrict__ dst_nk,
                            int64_t row_stride,
                            int64_t row_offset) {
    __shared__ __align__(16) uint32_t s_blk_u32[128][64];  // Exactly 32,768 B (32.0 KiB)!
    exl3_reconstruct_block_128x128<false, BPW_SPEC, CB_SPEC>(
        trellis_u32, suh, svh, K, N, bpw_x2, cb_id,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        dst_nk, row_stride, row_offset, s_blk_u32);
}

// Self-describing blob reconstruction kernel: reads Exl3ExpertHeader on device (zero host sync!).
// MODE == 0: gate+up interleaved (grid.z = 2 -> blockIdx.z 0=gate, 1=up into single dst0)
// MODE == 1: gate+up separate    (grid.z = 2 -> blockIdx.z 0=gate into dst0, 1=up into dst1)
// MODE == 2: down                (grid.z = 1 -> down into dst0)
template <int MODE>
__global__ void __launch_bounds__(256, EXL3_TC_MIN_BLOCKS_PER_SM)
exl3_reconstruct_blob_f16_kernel(const uint8_t* __restrict__ blob,
                                 uint16_t* __restrict__ dst0,
                                 uint16_t* __restrict__ dst1) {
    __shared__ __align__(16) uint32_t s_blk_u32[128][64];  // Exactly 32,768 B (32.0 KiB)!

    const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        const int proj   = (MODE == 2) ? 2 : static_cast<int>(blockIdx.z);
        const int K      = static_cast<int>((MODE == 2) ? hdr->n_ff : hdr->n_embd);
        const int N      = static_cast<int>((MODE == 2) ? hdr->n_embd : hdr->n_ff);
        const uint32_t t_off = (MODE == 2) ? hdr->down_off
                                           : ((proj == 0) ? hdr->gate_off : hdr->up_off);
        const uint32_t* mat_u32 = reinterpret_cast<const uint32_t*>(blob + t_off);
        const int bpw_x2 = static_cast<int>(hdr->bpw_x2[proj]);
        if ((hdr->flags & kExl3FlagLaneAligned) != 0u) {
            const int tid     = static_cast<int>(threadIdx.x);
            const int warp    = tid >> 5;
            const int lane    = tid & 31;
            const int groupID = lane >> 2;
            const int tid_g   = lane & 3;
            const int k_lo    = (warp << 4) + groupID;
            const int k_hi    = k_lo + 8;
            const int sw_lo   = exl3_tc_swiz_k(k_lo);
            const int sw_hi   = exl3_tc_swiz_k(k_hi);
            const uint32_t hs0    = (__popc(groupID & (tid_g << 1)) & 1u) << 15;
            const uint32_t hs1    = (__popc(groupID & ((tid_g << 1) | 1)) & 1u) << 15;
            const uint32_t ha_pos = (0x3400u | hs0) | ((0x3400u | hs1) << 16);
            const int kb = static_cast<int>(blockIdx.x);
            const int nb = static_cast<int>(blockIdx.y);
            const int n_kb = K >> 7;
#pragma unroll 1
            for (int nt_loc = 0; nt_loc < 8; ++nt_loc) {
                const uint32_t* unit_u32 = mat_u32 + exl3_la_unit_u32_offset(nb, kb, nt_loc, n_kb, bpw_x2);
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_load_decode_tile_generic(unit_u32, warp, lane, bpw_x2, hdr->cb_id, bl0, bl1, br0, br1);
                const uint4 v = exl3_tc_tile_h16_2d(bl0, bl1, br0, br1, ha_pos);
                const int base_n2 = nt_loc << 3;
                s_blk_u32[k_lo][(base_n2 + tid_g)     ^ sw_lo] = v.x;
                s_blk_u32[k_hi][(base_n2 + tid_g)     ^ sw_hi] = v.y;
                s_blk_u32[k_lo][(base_n2 + tid_g + 4) ^ sw_lo] = v.z;
                s_blk_u32[k_hi][(base_n2 + tid_g + 4) ^ sw_hi] = v.w;
            }
            auto h8_inplace = [&](int k, int n2_base) {
                const int sw = exl3_tc_swiz_k(k);
                const uint32_t* row = s_blk_u32[k];
                exl3_tc_h8_store_channel(
                    row[(0  + n2_base) ^ sw], row[(8  + n2_base) ^ sw],
                    row[(16 + n2_base) ^ sw], row[(24 + n2_base) ^ sw],
                    row[(32 + n2_base) ^ sw], row[(40 + n2_base) ^ sw],
                    row[(48 + n2_base) ^ sw], row[(56 + n2_base) ^ sw],
                    s_blk_u32, k, n2_base);
            };
            h8_inplace(k_lo, tid_g);
            h8_inplace(k_hi, tid_g);
            h8_inplace(k_lo, tid_g + 4);
            h8_inplace(k_hi, tid_g + 4);
        } else {
            exl3_tc_phase12<0, -1>(
                mat_u32,
                N, bpw_x2, hdr->cb_id,
                static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                s_blk_u32);
        }
    }
    __syncthreads();

    const int proj   = (MODE == 2) ? 2 : static_cast<int>(blockIdx.z);
    const int n_embd = static_cast<int>(hdr->n_embd);
    const int n_ff   = static_cast<int>(hdr->n_ff);
    uint16_t* dst = (MODE == 1 && proj == 1) ? dst1 : dst0;
    const int64_t row_stride = (MODE == 0) ? (static_cast<int64_t>(n_embd) * 2)
                             : (MODE == 1) ? static_cast<int64_t>(n_embd)
                                           : static_cast<int64_t>(n_ff);
    const int64_t row_offset = (MODE == 0 && proj == 1) ? static_cast<int64_t>(n_embd) : 0;
    exl3_tc_phase3<true>(
        reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]),
        reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]),
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        dst, row_stride, row_offset, s_blk_u32);
    if constexpr (MODE != 1) { (void) dst1; }
#else
    const int n_embd = static_cast<int>(hdr->n_embd);
    const int n_ff   = static_cast<int>(hdr->n_ff);
    const int proj   = (MODE == 2) ? 2 : static_cast<int>(blockIdx.z);
    const int K      = (MODE == 2) ? n_ff : n_embd;
    const int N      = (MODE == 2) ? n_embd : n_ff;
    const uint32_t t_off = (MODE == 2) ? hdr->down_off
                                       : ((proj == 0) ? hdr->gate_off : hdr->up_off);
    uint16_t* dst = (MODE == 1 && proj == 1) ? dst1 : dst0;
    const int64_t row_stride = (MODE == 0) ? (static_cast<int64_t>(n_embd) * 2)
                             : (MODE == 1) ? static_cast<int64_t>(n_embd)
                                           : static_cast<int64_t>(n_ff);
    const int64_t row_offset = (MODE == 0 && proj == 1) ? static_cast<int64_t>(n_embd) : 0;
    exl3_reconstruct_block_128x128<true>(
        reinterpret_cast<const uint32_t*>(blob + t_off),
        reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]),
        reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]),
        K, N, static_cast<int>(hdr->bpw_x2[proj]), hdr->cb_id,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        dst, row_stride, row_offset, s_blk_u32);
    if constexpr (MODE != 1) { (void) dst1; }
#endif
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (Fast Common bpw_x2 Specializations + Generic Fallback)
// ---------------------------------------------------------------------------
#if !defined(__HIPCC__)
int exl3_device_sm_count() noexcept {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (cached[dev] == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            cached[dev] = sms;
        } else {
            (void) cudaGetLastError();
            cached[dev] = -1;
        }
    }
    return cached[dev] > 0 ? cached[dev] : 0;
}

bool exl3_t1_simt_enabled() noexcept {
    static const bool on = [] {
        const char* v = slender::env_get("EXL3_T1_SIMT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

template <bool INTRA_SPLITK>
void launch_exl3_gu_t1_mode(int bpw_x2,
                            dim3 grid, cudaStream_t s,
                            const unsigned long long* grp_ptr,
                            const int32_t* grp_start,
                            const int32_t* n_groups,
                            const int32_t* ent_tok,
                            const float* x_f32,
                            int n_embd, int n_ff, int proj_fixed,
                            int split_k, size_t stride_f_floats,
                            float* gate_out, float* up_out) {
    const dim3 block(INTRA_SPLITK ? 512u : 256u);
    if (exl3_t1_simt_enabled()) {
        if (exl3_la_enabled()) {
            switch (bpw_x2) {
                case 3:  launch_pdl(exl3_gu_t1_la_kernel<3,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 4:  launch_pdl(exl3_gu_t1_la_kernel<4,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 5:  launch_pdl(exl3_gu_t1_la_kernel<5,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 6:  launch_pdl(exl3_gu_t1_la_kernel<6,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 7:  launch_pdl(exl3_gu_t1_la_kernel<7,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 8:  launch_pdl(exl3_gu_t1_la_kernel<8,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 9:  launch_pdl(exl3_gu_t1_la_kernel<9,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 10: launch_pdl(exl3_gu_t1_la_kernel<10, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                case 12: launch_pdl(exl3_gu_t1_la_kernel<12, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
                default: break;
            }
            launch_pdl(exl3_gu_t1_la_kernel<0, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out);
            return;
        }
        switch (bpw_x2) {
            case 3:  launch_pdl(exl3_gu_t1_simt_kernel<3,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 4:  launch_pdl(exl3_gu_t1_simt_kernel<4,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 5:  launch_pdl(exl3_gu_t1_simt_kernel<5,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 6:  launch_pdl(exl3_gu_t1_simt_kernel<6,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 7:  launch_pdl(exl3_gu_t1_simt_kernel<7,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 8:  launch_pdl(exl3_gu_t1_simt_kernel<8,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 9:  launch_pdl(exl3_gu_t1_simt_kernel<9,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 10: launch_pdl(exl3_gu_t1_simt_kernel<10, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            case 12: launch_pdl(exl3_gu_t1_simt_kernel<12, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
            default: break;
        }
        launch_pdl(exl3_gu_t1_simt_kernel<0, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out);
        return;
    }
    switch (bpw_x2) {
        case 3:  launch_pdl(exl3_gu_t1_kernel<3,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 4:  launch_pdl(exl3_gu_t1_kernel<4,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 5:  launch_pdl(exl3_gu_t1_kernel<5,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 6:  launch_pdl(exl3_gu_t1_kernel<6,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 7:  launch_pdl(exl3_gu_t1_kernel<7,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 8:  launch_pdl(exl3_gu_t1_kernel<8,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 9:  launch_pdl(exl3_gu_t1_kernel<9,  INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 10: launch_pdl(exl3_gu_t1_kernel<10, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        case 12: launch_pdl(exl3_gu_t1_kernel<12, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out); return;
        default: break;
    }
    launch_pdl(exl3_gu_t1_kernel<0, INTRA_SPLITK>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out);
}

void launch_exl3_gu_t1(int bpw_x2,
                       dim3 grid, cudaStream_t s,
                       const unsigned long long* grp_ptr,
                       const int32_t* grp_start,
                       const int32_t* n_groups,
                       const int32_t* ent_tok,
                       const float* x_f32,
                       int n_embd, int n_ff, int proj_fixed,
                       int split_k, size_t stride_f_floats,
                       float* gate_out, float* up_out) {
    if (split_k > 1) {
        launch_exl3_gu_t1_mode<false>(bpw_x2, grid, s, grp_ptr, grp_start, n_groups, ent_tok,
                                      x_f32, n_embd, n_ff, proj_fixed, split_k, stride_f_floats, gate_out, up_out);
    } else {
        launch_exl3_gu_t1_mode<true>(bpw_x2, grid, s, grp_ptr, grp_start, n_groups, ent_tok,
                                     x_f32, n_embd, n_ff, proj_fixed, 1, stride_f_floats, gate_out, up_out);
    }
}

void launch_exl3_down_t1(int bpw_d_x2,
                         dim3 grid, cudaStream_t s,
                         const unsigned long long* grp_ptr,
                         const int32_t* grp_start,
                         const int32_t* n_groups,
                         const int32_t* ent_dst,
                         const float* gate_in,
                         const float* up_in,
                         int n_embd, int n_ff, int act,
                         int split_k, size_t stride_f_floats,
                         float* out) {
    const dim3 block(256u);
    if (exl3_t1_simt_enabled()) {
        if (exl3_la_enabled()) {
            switch (bpw_d_x2) {
                case 3:  launch_pdl(exl3_down_t1_la_kernel<3>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 4:  launch_pdl(exl3_down_t1_la_kernel<4>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 5:  launch_pdl(exl3_down_t1_la_kernel<5>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 6:  launch_pdl(exl3_down_t1_la_kernel<6>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 7:  launch_pdl(exl3_down_t1_la_kernel<7>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 8:  launch_pdl(exl3_down_t1_la_kernel<8>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 9:  launch_pdl(exl3_down_t1_la_kernel<9>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 10: launch_pdl(exl3_down_t1_la_kernel<10>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                case 12: launch_pdl(exl3_down_t1_la_kernel<12>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
                default: break;
            }
            launch_pdl(exl3_down_t1_la_kernel<0>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out);
            return;
        }
        switch (bpw_d_x2) {
            case 3:  launch_pdl(exl3_down_t1_simt_kernel<3>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 4:  launch_pdl(exl3_down_t1_simt_kernel<4>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 5:  launch_pdl(exl3_down_t1_simt_kernel<5>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 6:  launch_pdl(exl3_down_t1_simt_kernel<6>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 7:  launch_pdl(exl3_down_t1_simt_kernel<7>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 8:  launch_pdl(exl3_down_t1_simt_kernel<8>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 9:  launch_pdl(exl3_down_t1_simt_kernel<9>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 10: launch_pdl(exl3_down_t1_simt_kernel<10>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            case 12: launch_pdl(exl3_down_t1_simt_kernel<12>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
            default: break;
        }
        launch_pdl(exl3_down_t1_simt_kernel<0>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out);
        return;
    }
    switch (bpw_d_x2) {
        case 3:  launch_pdl(exl3_down_t1_kernel<3>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 4:  launch_pdl(exl3_down_t1_kernel<4>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 5:  launch_pdl(exl3_down_t1_kernel<5>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 6:  launch_pdl(exl3_down_t1_kernel<6>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 7:  launch_pdl(exl3_down_t1_kernel<7>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 8:  launch_pdl(exl3_down_t1_kernel<8>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 9:  launch_pdl(exl3_down_t1_kernel<9>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 10: launch_pdl(exl3_down_t1_kernel<10>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        case 12: launch_pdl(exl3_down_t1_kernel<12>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out); return;
        default: break;
    }
    launch_pdl(exl3_down_t1_kernel<0>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, split_k, stride_f_floats, out);
}

void launch_exl3_sh9_gu(int bpw_gu_x2,
                        dim3 grid, cudaStream_t s,
                        const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* n_groups,
                        const int32_t* ent_tok,
                        const float* x_f32,
                        const Exl3ShQ81Block* x_q8_1,
                        float* gate_out,
                        float* up_out,
                        const Exl3ShQ80Block* sh_gate,
                        const Exl3ShQ80Block* sh_up,
                        Exl3ShQ81Block* sh_hq) {
    const dim3 block(512u);
    switch (bpw_gu_x2) {
        case 3:  launch_pdl(exl3_sh9_gu_kernel<3>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 4:  launch_pdl(exl3_sh9_gu_kernel<4>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 5:  launch_pdl(exl3_sh9_gu_kernel<5>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 6:  launch_pdl(exl3_sh9_gu_kernel<6>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 7:  launch_pdl(exl3_sh9_gu_kernel<7>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 8:  launch_pdl(exl3_sh9_gu_kernel<8>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 9:  launch_pdl(exl3_sh9_gu_kernel<9>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 10: launch_pdl(exl3_sh9_gu_kernel<10>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        case 12: launch_pdl(exl3_sh9_gu_kernel<12>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq); return;
        default: break;
    }
    launch_pdl(exl3_sh9_gu_kernel<0>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, x_q8_1, gate_out, up_out, sh_gate, sh_up, sh_hq);
}

void launch_exl3_sh9_down(int bpw_d_x2,
                          dim3 grid, cudaStream_t s,
                          const unsigned long long* grp_ptr,
                          const int32_t* grp_start,
                          const int32_t* n_groups,
                          const int32_t* ent_dst,
                          const float* gate_in,
                          const float* up_in,
                          float* out,
                          const Exl3ShQ80Block* sh_down,
                          const Exl3ShQ81Block* sh_hq,
                          float* sh_out) {
    const dim3 block(256u);
    switch (bpw_d_x2) {
        case 3:  launch_pdl(exl3_sh9_down_kernel<3>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 4:  launch_pdl(exl3_sh9_down_kernel<4>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 5:  launch_pdl(exl3_sh9_down_kernel<5>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 6:  launch_pdl(exl3_sh9_down_kernel<6>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 7:  launch_pdl(exl3_sh9_down_kernel<7>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 8:  launch_pdl(exl3_sh9_down_kernel<8>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 9:  launch_pdl(exl3_sh9_down_kernel<9>,  grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 10: launch_pdl(exl3_sh9_down_kernel<10>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        case 12: launch_pdl(exl3_sh9_down_kernel<12>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out); return;
        default: break;
    }
    launch_pdl(exl3_sh9_down_kernel<0>, grid, block, 0, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, out, sh_down, sh_hq, sh_out);
}

void launch_exl3_gu_512(int bpw_x2,
                        dim3 grid, cudaStream_t s,
                        const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* n_groups,
                        const int32_t* ent_tok,
                        const float* x_f32,
                        int n_embd, int n_ff, int proj_fixed,
                        float* gate_out, float* up_out) {
    switch (bpw_x2) {
        case 3:  exl3_gu_512_kernel<3><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 4:  exl3_gu_512_kernel<4><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 5:  exl3_gu_512_kernel<5><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 6:  exl3_gu_512_kernel<6><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 7:  exl3_gu_512_kernel<7><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 8:  exl3_gu_512_kernel<8><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 9:  exl3_gu_512_kernel<9><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 10: exl3_gu_512_kernel<10><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 12: exl3_gu_512_kernel<12><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        default: break;
    }
    exl3_gu_512_kernel<0><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out);
}

void launch_exl3_down(int bpw_d_x2,
                      dim3 grid, cudaStream_t s,
                      const unsigned long long* grp_ptr,
                      const int32_t* grp_start,
                      const int32_t* n_groups,
                      const int32_t* ent_dst,
                      const float* gate_in,
                      const float* up_in,
                      int n_embd, int n_ff, int act,
                      float* out) {
    switch (bpw_d_x2) {
        case 3:  exl3_down_kernel<3><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 4:  exl3_down_kernel<4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 5:  exl3_down_kernel<5><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 6:  exl3_down_kernel<6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 7:  exl3_down_kernel<7><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 8:  exl3_down_kernel<8><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 9:  exl3_down_kernel<9><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 10: exl3_down_kernel<10><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 12: exl3_down_kernel<12><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        default: break;
    }
    exl3_down_kernel<0><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
}
#else
template <int CHUNK_T>
void launch_exl3_gu_256_hip_t(int bpw_x2,
                              dim3 grid, cudaStream_t s,
                              const unsigned long long* grp_ptr,
                              const int32_t* grp_start,
                              const int32_t* n_groups,
                              const int32_t* ent_tok,
                              const float* x_f32,
                              int n_embd, int n_ff, int proj_fixed,
                              float* gate_out, float* up_out) {
    switch (bpw_x2) {
        case 3:  exl3_gu_256_hip_kernel<3,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 4:  exl3_gu_256_hip_kernel<4,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 5:  exl3_gu_256_hip_kernel<5,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 6:  exl3_gu_256_hip_kernel<6,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 7:  exl3_gu_256_hip_kernel<7,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 8:  exl3_gu_256_hip_kernel<8,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 9:  exl3_gu_256_hip_kernel<9,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 10: exl3_gu_256_hip_kernel<10, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 12: exl3_gu_256_hip_kernel<12, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        default: break;
    }
    exl3_gu_256_hip_kernel<0, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out);
}

void launch_exl3_gu_hip(int bpw_x2, int chunk_t,
                        dim3 grid, cudaStream_t s,
                        const unsigned long long* grp_ptr,
                        const int32_t* grp_start,
                        const int32_t* n_groups,
                        const int32_t* ent_tok,
                        const float* x_f32,
                        int n_embd, int n_ff, int proj_fixed,
                        float* gate_out, float* up_out) {
    if (chunk_t == 1) {
        launch_exl3_gu_256_hip_t<1>(bpw_x2, grid, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out);
    } else if (chunk_t == 4) {
        launch_exl3_gu_256_hip_t<4>(bpw_x2, grid, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out);
    } else {
        launch_exl3_gu_256_hip_t<8>(bpw_x2, grid, s, grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out);
    }
}

template <int CHUNK_T>
void launch_exl3_down_256_hip_t(int bpw_d_x2,
                                dim3 grid, cudaStream_t s,
                                const unsigned long long* grp_ptr,
                                const int32_t* grp_start,
                                const int32_t* n_groups,
                                const int32_t* ent_dst,
                                const float* gate_in,
                                const float* up_in,
                                int n_embd, int n_ff, int act,
                                float* out) {
    switch (bpw_d_x2) {
        case 3:  exl3_down_256_hip_kernel<3,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 4:  exl3_down_256_hip_kernel<4,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 5:  exl3_down_256_hip_kernel<5,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 6:  exl3_down_256_hip_kernel<6,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 7:  exl3_down_256_hip_kernel<7,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 8:  exl3_down_256_hip_kernel<8,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 9:  exl3_down_256_hip_kernel<9,  CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 10: exl3_down_256_hip_kernel<10, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 12: exl3_down_256_hip_kernel<12, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        default: break;
    }
    exl3_down_256_hip_kernel<0, CHUNK_T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
}

void launch_exl3_down_hip(int bpw_d_x2, int chunk_t,
                          dim3 grid, cudaStream_t s,
                          const unsigned long long* grp_ptr,
                          const int32_t* grp_start,
                          const int32_t* n_groups,
                          const int32_t* ent_dst,
                          const float* gate_in,
                          const float* up_in,
                          int n_embd, int n_ff, int act,
                          float* out) {
    if (chunk_t == 1) {
        launch_exl3_down_256_hip_t<1>(bpw_d_x2, grid, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
    } else if (chunk_t == 4) {
        launch_exl3_down_256_hip_t<4>(bpw_d_x2, grid, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
    } else {
        launch_exl3_down_256_hip_t<8>(bpw_d_x2, grid, s, grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
    }
}
#endif

#if !defined(STRATA_HIP_GFX906)
#include "exl3_prefill_fused.cuh"
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---------------------------------------------------------------------------
// AMD RDNA2/3/4 (gfx10xx / gfx11xx / gfx12xx) Native Wave32 fdot2 Fused EXL3 Prefill
//   - Zero-spill __launch_bounds__(256, 2) (128 VGPRs/thread -> 0 scratch bytes!)
//   - BM=64, BN=128, N_SUB=4 (8x4 outer-product register tile per thread, ds_read_b64, 0 K-replication!)
//   - 25.75 KiB LDS (<= 32 KiB -> 2 workgroups/CU on 64 KiB RDNA2 LDS)
//   - Overlapped global weight prefetch + compile-time {3..10, 12} kExl3CbMul1 decoders
//   - 1-cycle DPP quad_perm / row_xmask / permlanex16 contiguous 128-pt FWHT
// ---------------------------------------------------------------------------
bool exl3_hip_rdna_wave32_ok() noexcept {
    static int cached[64] = {};  // 0 = unknown, 1 = unsupported, 2 = RDNA2/3/4 Wave32
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        cudaDeviceProp prop{};
        const bool ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) &&
                        (prop.warpSize == 32) &&
                        (std::strncmp(prop.gcnArchName, "gfx10", 5) == 0 ||
                         std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
        (void) cudaGetLastError();
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
}

template <int MASK>
__device__ __forceinline__ void exl3_hip_pf_fwht_stage(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float o0 = exl3_hip_shfl_xor_f32<MASK>(v0);
    const float o1 = exl3_hip_shfl_xor_f32<MASK>(v1);
    const float o2 = exl3_hip_shfl_xor_f32<MASK>(v2);
    const float o3 = exl3_hip_shfl_xor_f32<MASK>(v3);
    if (lane & MASK) {
        v0 = o0 - v0;
        v1 = o1 - v1;
        v2 = o2 - v2;
        v3 = o3 - v3;
    } else {
        v0 = v0 + o0;
        v1 = v1 + o1;
        v2 = v2 + o2;
        v3 = v3 + o3;
    }
}

__device__ __forceinline__ void exl3_hip_pf_fwht_128_contig(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    exl3_hip_pf_fwht_stage<1>(v0, v1, v2, v3, lane);
    exl3_hip_pf_fwht_stage<2>(v0, v1, v2, v3, lane);
    exl3_hip_pf_fwht_stage<4>(v0, v1, v2, v3, lane);
    exl3_hip_pf_fwht_stage<8>(v0, v1, v2, v3, lane);
    exl3_hip_pf_fwht_stage<16>(v0, v1, v2, v3, lane);
    v0 *= kExl3HadScale;
    v1 *= kExl3HadScale;
    v2 *= kExl3HadScale;
    v3 *= kExl3HadScale;
}

constexpr int kExl3HipPfSxStride = 68;   // 64 + 4 uint32 -> 16B aligned, 0 conflict on ds_read_b64
constexpr int kExl3HipPfSwStride = 136;  // 128 + 8 uint32 -> 16B aligned, 0 write & read bank conflicts

__device__ __forceinline__ void exl3_hip_pf_decode_tile_to_sw(
    uint32_t w_a, uint32_t w_b,
    int warp, int lane, int bpw, int words, uint8_t cb_id,
    uint32_t (&sW)[8][kExl3HipPfSwStride]) {
    int ld = lane;
    asm volatile("" : "+v"(ld));
    uint32_t bl0, bl1, br0, br1;
    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3:  exl3_hip_decode_lane_tile_reg<3,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 4:  exl3_hip_decode_lane_tile_reg<4,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 5:  exl3_hip_decode_lane_tile_reg<5,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 6:  exl3_hip_decode_lane_tile_reg<6,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 7:  exl3_hip_decode_lane_tile_reg<7,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 8:  exl3_hip_decode_lane_tile_reg<8,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 9:  exl3_hip_decode_lane_tile_reg<9,  kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 10: exl3_hip_decode_lane_tile_reg<10, kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            case 12: exl3_hip_decode_lane_tile_reg<12, kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); goto store_sw;
            default: break;
        }
    }
    exl3_decode_lane_tile_3word(w_a, w_b, ld, bpw, words, cb_id, bl0, bl1, br0, br1);
store_sw:
    const int r_pair = lane & 3;
    const int col_l  = (warp << 4) + (lane >> 2);
    sW[r_pair][col_l]         = bl0;
    sW[r_pair + 4][col_l]     = bl1;
    sW[r_pair][col_l + 8]     = br0;
    sW[r_pair + 4][col_l + 8] = br1;
}

__device__ __forceinline__ void exl3_hip_pf_fma_1proj(
    const uint32_t (&sX)[64][kExl3HipPfSxStride],
    const uint32_t (&sW)[8][kExl3HipPfSwStride],
    int kt_loc,
    int m_base,
    int n_base,
    float (&acc)[8][4]) {
    const int k2_base = kt_loc << 3;
#pragma unroll 1
    for (int k2_loc = 0; k2_loc < 8; ++k2_loc) {
        const int k2 = k2_base + k2_loc;
        const uint2 w01 = *reinterpret_cast<const uint2*>(&sW[k2_loc][n_base + 0]);
        const uint2 w23 = *reinterpret_cast<const uint2*>(&sW[k2_loc][n_base + 2]);
#pragma unroll
        for (int mp = 0; mp < 4; ++mp) {
            const uint2 xp = *reinterpret_cast<const uint2*>(&sX[k2][m_base + (mp << 1)]);
            const int r0 = mp << 1;
            const int r1 = r0 + 1;
            acc[r0][0] = exl3_fdot2(xp.x, w01.x, acc[r0][0]);
            acc[r0][1] = exl3_fdot2(xp.x, w01.y, acc[r0][1]);
            acc[r0][2] = exl3_fdot2(xp.x, w23.x, acc[r0][2]);
            acc[r0][3] = exl3_fdot2(xp.x, w23.y, acc[r0][3]);
            acc[r1][0] = exl3_fdot2(xp.y, w01.x, acc[r1][0]);
            acc[r1][1] = exl3_fdot2(xp.y, w01.y, acc[r1][1]);
            acc[r1][2] = exl3_fdot2(xp.y, w23.x, acc[r1][2]);
            acc[r1][3] = exl3_fdot2(xp.y, w23.y, acc[r1][3]);
        }
    }
}

template <bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(256, 4)
exl3_prefill_gu_hip_kernel(Exl3PrefillBatch b,
                           Exl3PfTables tb,
                           const uint16_t* __restrict__ x_f16,
                           const int32_t* __restrict__ src,
                           int n_embd,
                           int n_ff,
                           int act,
                           uint16_t* __restrict__ h_f16_out) {
    union SmemHipGU64 {
        struct {
            uint32_t sX[64][kExl3HipPfSxStride];      // 17,408 B (17.0 KiB): 64 rows x 128 FP16 transposed
            uint32_t sW[2][8][kExl3HipPfSwStride];    //  8,704 B ( 8.5 KiB): Gate+Up or double-buffered sW
        } kphase;                                     // 26,112 B (25.5 KiB)
        float ep[2][16][kExl3PfEpStride];             // 16,896 B (16.5 KiB): 16 rows/pass x 2 projs
    };
    __shared__ __align__(16) SmemHipGU64 sm;
    __shared__ int32_t s_tok[kExl3PrefillTileRows];   //    256 B -> total LDS 26,368 B (25.75 KiB <= 32 KiB!)

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_ff >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7
    const int lane    = tid & 31;
    const int wm      = warp >> 1;      // 0..3 (16 rows/wave)
    const int wn      = warp & 1;       // 0..1 (64 cols/wave)
    const int lm      = lane >> 4;      // 0..1 (8 rows/lane -> BM=64)
    const int ln      = lane & 15;      // 0..15 (4 cols/lane -> N_SUB=4)
    const int m_base  = (wm << 4) + (lm << 3);
    const int n_base_loc = (wn << 6) + (ln << 2);
    const int k0      = lane << 2;      // 0, 4, 8, ..., 124
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int tile_idx = t0 + item / n_nb;
        const int n_blk    = item % n_nb;
        const int2 tile    = tb.tiles[tile_idx];
        const int e        = tile.x;
        const int row0     = tile.y;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;

        const int rem = tb.off[e + 1] - row0;
        if (rem <= 0) continue;
        const int chunk_tok = (rem < kExl3PrefillTileRows) ? rem : kExl3PrefillTileRows;

        if (tid < chunk_tok) {
            s_tok[tid] = (src != nullptr) ? src[row0 + tid] : (row0 + tid);
        }
        __syncthreads();

        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const bool shared_suh = (hdr->flags & kExl3FlagSharedGuSuh) != 0u;
        const int n_base_blk  = n_blk << 7;
        const int nt          = (n_blk << 3) + warp;

        float acc_g[8][4];
        float acc_u[8][4];
#pragma unroll
        for (int im = 0; im < 8; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc_g[im][in] = 0.0f;
                acc_u[im][in] = 0.0f;
            }
        }

        auto load_sx_proj = [&](int kc, const uint16_t* suh_ptr) {
            const int k_off = kc << 7;
            const uint2 s_u2 = *reinterpret_cast<const uint2*>(suh_ptr + k_off + k0);
            const float2 sf01 = exl3_unpack_h2(s_u2.x);
            const float2 sf23 = exl3_unpack_h2(s_u2.y);
            const uint16_t* xbase = x_f16 + k_off + k0;
#pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const int r = warp + (ri << 3);
                if (r < chunk_tok) {
                    const uint2 x_u2 = *reinterpret_cast<const uint2*>(
                        xbase + static_cast<size_t>(s_tok[r]) * static_cast<size_t>(n_embd));
                    const float2 xf01 = exl3_unpack_h2(x_u2.x);
                    const float2 xf23 = exl3_unpack_h2(x_u2.y);
                    float v0 = xf01.x * sf01.x, v1 = xf01.y * sf01.y;
                    float v2 = xf23.x * sf23.x, v3 = xf23.y * sf23.y;
                    exl3_hip_pf_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.kphase.sX[(lane << 1) + 0][r] = exl3_pack_h2_rn(v0, v1);
                    sm.kphase.sX[(lane << 1) + 1][r] = exl3_pack_h2_rn(v2, v3);
                } else {
                    sm.kphase.sX[(lane << 1) + 0][r] = 0u;
                    sm.kphase.sX[(lane << 1) + 1][r] = 0u;
                }
            }
        };

        // Single unified projection loop: computes per-proj pointers locally -> <=96 SGPRs, <=128 VGPRs, 0 scratch!
#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
#pragma unroll 1
            for (int proj_pass = 0; proj_pass < 2; ++proj_pass) {
                if (kc > 0 || proj_pass > 0) __syncthreads();
                if (proj_pass == 0 || !shared_suh) {
                    load_sx_proj(kc, reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj_pass]));
                }
                const int bpw       = static_cast<int>(hdr->bpw_x2[proj_pass]);
                const int words     = 4 * bpw;
                const size_t step   = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
                const bool lo       = (lane < words);
                const bool hi       = (words > 32) && (lane + 32 < words);
                const uint32_t* tp  = reinterpret_cast<const uint32_t*>(
                    blob + ((proj_pass == 0) ? hdr->gate_off : hdr->up_off)) +
                    (static_cast<size_t>(kc << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
                    static_cast<size_t>(words);

                uint32_t cur_a = lo ? exl3_hip_gload_u32(tp + lane) : 0u;
                uint32_t cur_b = hi ? exl3_hip_gload_u32(tp + lane + 32) : 0u;
                tp += step;
#pragma unroll 1
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int buf = kt_loc & 1;
                    exl3_hip_pf_decode_tile_to_sw(cur_a, cur_b, warp, lane, bpw, words, cb_id, sm.kphase.sW[buf]);
                    __syncthreads();
                    if (kt_loc < 7) {
                        cur_a = lo ? exl3_hip_gload_u32(tp + lane) : 0u;
                        cur_b = hi ? exl3_hip_gload_u32(tp + lane + 32) : 0u;
                        tp += step;
                    }
                    if (m_base < chunk_tok) {
                        if (proj_pass == 0) {
                            exl3_hip_pf_fma_1proj(sm.kphase.sX, sm.kphase.sW[buf], kt_loc, m_base, n_base_loc, acc_g);
                        } else {
                            exl3_hip_pf_fma_1proj(sm.kphase.sX, sm.kphase.sW[buf], kt_loc, m_base, n_base_loc, acc_u);
                        }
                    }
                }
            }
        }

        // Fused Epilogue: 4 passes of 16 rows (wm == pass scatters float4 directly, all 8 waves run FWHT + act)
        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_base_blk;
        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_base_blk;
        const uint2 svg_u2 = *reinterpret_cast<const uint2*>(svh_g + k0);
        const uint2 svu_u2 = *reinterpret_cast<const uint2*>(svh_u + k0);
        const float2 svg01 = exl3_unpack_h2(svg_u2.x);
        const float2 svg23 = exl3_unpack_h2(svg_u2.y);
        const float2 svu01 = exl3_unpack_h2(svu_u2.x);
        const float2 svu23 = exl3_unpack_h2(svu_u2.y);
        float2 sfd01 = make_float2(0.0f, 0.0f);
        float2 sfd23 = make_float2(0.0f, 0.0f);
        if constexpr (FUSE_DOWN_ROT) {
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + n_base_blk;
            const uint2 sd_u2 = *reinterpret_cast<const uint2*>(suh_d + k0);
            sfd01 = exl3_unpack_h2(sd_u2.x);
            sfd23 = exl3_unpack_h2(sd_u2.y);
        }

        __syncthreads();
#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            if ((pass << 4) >= chunk_tok) break;
            if (pass > 0) __syncthreads();
            if (wm == pass) {
                const int r_ep0 = lm << 3;
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    *reinterpret_cast<float4*>(&sm.ep[0][r_ep0 + im][n_base_loc]) =
                        make_float4(acc_g[im][0], acc_g[im][1], acc_g[im][2], acc_g[im][3]);
                    *reinterpret_cast<float4*>(&sm.ep[1][r_ep0 + im][n_base_loc]) =
                        make_float4(acc_u[im][0], acc_u[im][1], acc_u[im][2], acc_u[im][3]);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r_loc = warp + (ri << 3);
                const int r_abs = (pass << 4) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 g4 = *reinterpret_cast<const float4*>(&sm.ep[0][r_loc][k0]);
                    float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                    exl3_hip_pf_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_hip_pf_fwht_128_contig(u0, u1, u2, u3, lane);
                    u0 *= svu01.x; u1 *= svu01.y; u2 *= svu23.x; u3 *= svu23.y;

                    const float h0 = exl3_pf_sat_f16(exl3_apply_act(g0, u0, act));
                    const float h1 = exl3_pf_sat_f16(exl3_apply_act(g1, u1, act));
                    const float h2 = exl3_pf_sat_f16(exl3_apply_act(g2, u2, act));
                    const float h3 = exl3_pf_sat_f16(exl3_apply_act(g3, u3, act));

                    const uint32_t hp01 = exl3_pack_h2_rn(h0, h1);
                    const uint32_t hp23 = exl3_pack_h2_rn(h2, h3);
                    uint2 out_u2;
                    if constexpr (FUSE_DOWN_ROT) {
                        const float2 hf01 = exl3_unpack_h2(hp01);
                        const float2 hf23 = exl3_unpack_h2(hp23);
                        float v0 = hf01.x * sfd01.x;
                        float v1 = hf01.y * sfd01.y;
                        float v2 = hf23.x * sfd23.x;
                        float v3 = hf23.y * sfd23.y;
                        exl3_hip_pf_fwht_128_contig(v0, v1, v2, v3, lane);
                        out_u2 = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                    } else {
                        out_u2 = make_uint2(hp01, hp23);
                    }
                    uint16_t* dst = h_f16_out +
                        static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_ff) + n_base_blk + k0;
                    *reinterpret_cast<uint2*>(dst) = out_u2;
                }
            }
        }
        __syncthreads();
    }
}

template <bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(256, 4)
exl3_prefill_down_hip_kernel(Exl3PrefillBatch b,
                             Exl3PfTables tb,
                             const uint16_t* __restrict__ h_f16_in,
                             int n_embd,
                             int n_ff,
                             float* __restrict__ dm_f32_out) {
    union SmemHipDown64 {
        struct {
            uint32_t sX[64][kExl3HipPfSxStride];      // 17,408 B (17.0 KiB): 64 rows x 128 FP16 transposed
            uint32_t sW[2][8][kExl3HipPfSwStride];    //  8,704 B ( 8.5 KiB): double-buffered 16x128 weight tiles
        } kphase;                                     // 26,112 B (25.5 KiB <= 32 KiB -> 2 WG/CU!)
        float ep[32][kExl3PfEpStride];                // 16,896 B (16.5 KiB): 32 rows/pass
    };
    __shared__ __align__(16) SmemHipDown64 sm;

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_embd >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7
    const int lane    = tid & 31;
    const int wm      = warp >> 1;      // 0..3 (16 rows/wave)
    const int wn      = warp & 1;       // 0..1 (64 cols/wave)
    const int lm      = lane >> 4;      // 0..1 (8 rows/lane -> BM=64)
    const int ln      = lane & 15;      // 0..15 (4 cols/lane -> N_SUB=4)
    const int m_base  = (wm << 4) + (lm << 3);
    const int n_base_loc = (wn << 6) + (ln << 2);
    const int k0      = lane << 2;      // 0, 4, 8, ..., 124
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int tile_idx = t0 + item / n_nb;
        const int n_blk    = item % n_nb;
        const int2 tile    = tb.tiles[tile_idx];
        const int e        = tile.x;
        const int row0     = tile.y;
        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;

        const int rem = tb.off[e + 1] - row0;
        if (rem <= 0) continue;
        const int chunk_tok = (rem < kExl3PrefillTileRows) ? rem : kExl3PrefillTileRows;

        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const int bpw         = static_cast<int>(hdr->bpw_x2[2]);
        const int words       = 4 * bpw;
        const int n_base_blk  = n_blk << 7;
        const int nt          = (n_blk << 3) + warp;
        const size_t tile_step = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
        const bool lo_lane    = (lane < words);
        const bool hi_lane    = (words > 32) && (lane + 32 < words);
        const uint32_t* tp = reinterpret_cast<const uint32_t*>(blob + hdr->down_off) +
                             static_cast<size_t>(nt) * static_cast<size_t>(words);

        float acc[8][4];
#pragma unroll
        for (int im = 0; im < 8; ++im) {
#pragma unroll
            for (int in = 0; in < 4; ++in) {
                acc[im][in] = 0.0f;
            }
        }

#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            if (kc > 0) __syncthreads();
            const int k_off = kc << 7;
            const uint16_t* hbase = h_f16_in + k_off + k0;
            if constexpr (FUSE_DOWN_ROT) {
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = warp + (ri << 3);
                    if (r < chunk_tok) {
                        const uint2 h_u2 = *reinterpret_cast<const uint2*>(
                            hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff));
                        sm.kphase.sX[(lane << 1) + 0][r] = h_u2.x;
                        sm.kphase.sX[(lane << 1) + 1][r] = h_u2.y;
                    } else {
                        sm.kphase.sX[(lane << 1) + 0][r] = 0u;
                        sm.kphase.sX[(lane << 1) + 1][r] = 0u;
                    }
                }
            } else {
                const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
                const uint2 sd_u2 = *reinterpret_cast<const uint2*>(suh_d + k_off + k0);
                const float2 sf01 = exl3_unpack_h2(sd_u2.x);
                const float2 sf23 = exl3_unpack_h2(sd_u2.y);
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = warp + (ri << 3);
                    if (r < chunk_tok) {
                        const uint2 h_u2 = *reinterpret_cast<const uint2*>(
                            hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff));
                        const float2 hf01 = exl3_unpack_h2(h_u2.x);
                        const float2 hf23 = exl3_unpack_h2(h_u2.y);
                        float v0 = hf01.x * sf01.x, v1 = hf01.y * sf01.y;
                        float v2 = hf23.x * sf23.x, v3 = hf23.y * sf23.y;
                        exl3_hip_pf_fwht_128_contig(v0, v1, v2, v3, lane);
                        sm.kphase.sX[(lane << 1) + 0][r] = exl3_pack_h2_rn(v0, v1);
                        sm.kphase.sX[(lane << 1) + 1][r] = exl3_pack_h2_rn(v2, v3);
                    } else {
                        sm.kphase.sX[(lane << 1) + 0][r] = 0u;
                        sm.kphase.sX[(lane << 1) + 1][r] = 0u;
                    }
                }
            }

            // Single decode instantiation in kt_loc loop -> minimal VGPRs & 0 scratch spills!
            uint32_t cur_a = lo_lane ? exl3_hip_gload_u32(tp + lane) : 0u;
            uint32_t cur_b = hi_lane ? exl3_hip_gload_u32(tp + lane + 32) : 0u;
            tp += tile_step;
#pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int buf = kt_loc & 1;
                exl3_hip_pf_decode_tile_to_sw(cur_a, cur_b, warp, lane, bpw, words, cb_id, sm.kphase.sW[buf]);
                __syncthreads();
                if (kt_loc < 7) {
                    cur_a = lo_lane ? exl3_hip_gload_u32(tp + lane) : 0u;
                    cur_b = hi_lane ? exl3_hip_gload_u32(tp + lane + 32) : 0u;
                    tp += tile_step;
                }
                if (m_base < chunk_tok) {
                    exl3_hip_pf_fma_1proj(sm.kphase.sX, sm.kphase.sW[buf], kt_loc, m_base, n_base_loc, acc);
                }
            }
        }

        // Epilogue: 2 passes of 32 rows (H_128 + svh_d -> coalesced float4 stores to dm_f32_out)
        const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base_blk;
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_d + k0);
        const float2 sv01 = exl3_unpack_h2(sv_u2.x);
        const float2 sv23 = exl3_unpack_h2(sv_u2.y);

        __syncthreads();
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if ((pass << 5) >= chunk_tok) break;
            if (pass > 0) __syncthreads();
            if ((wm >> 1) == pass) {
                const int r_ep0 = ((wm & 1) << 4) + (lm << 3);
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    *reinterpret_cast<float4*>(&sm.ep[r_ep0 + im][n_base_loc]) =
                        make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r_loc = warp + (ri << 3);
                const int r_abs = (pass << 5) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 y4 = *reinterpret_cast<const float4*>(&sm.ep[r_loc][k0]);
                    float y0 = y4.x, y1 = y4.y, y2 = y4.z, y3 = y4.w;
                    exl3_hip_pf_fwht_128_contig(y0, y1, y2, y3, lane);
                    float* dst = dm_f32_out +
                        static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_embd) + n_base_blk + k0;
                    *reinterpret_cast<float4*>(dst) =
                        make_float4(y0 * sv01.x, y1 * sv01.y, y2 * sv23.x, y3 * sv23.y);
                }
            }
        }
        __syncthreads();
    }
}
#endif  // defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

bool exl3_device_ok() noexcept {
#if defined(__HIPCC__)
    return true;
#else
    static int cached[64] = {};  // 0 = unknown, 1 = unsupported, 2 = supported (sm_80+)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        int major = 0;
        const bool ok = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                        (major >= 8);
        (void) cudaGetLastError();
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
#endif
}

}  // namespace

bool exl3_expert_supported(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    if (!is_exl3_type(gate_type) || !is_exl3_type(up_type) || !is_exl3_type(d_type)) return false;
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) return false;
    return exl3_device_ok();
}

static int g_exl3_bench_phase = 0;  // 0 = all, 1 = gu only, 2 = down only

void exl3_set_bench_phase(int phase) noexcept {
    g_exl3_bench_phase = phase;
}

void exl3_expert_grouped(const NativeExpertLayout& L,
                         const unsigned long long* grp_ptr,
                         const int32_t* grp_start,
                         const int32_t* n_groups,
                         const int32_t* ent_dst,
                         const int32_t* ent_tok,
                         int64_t cap_groups,
                         int64_t cap_entries,
                         const float* x_f32,
                         void* scratch,
                         float* out,
                         void* stream,
                         int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (x_f32 == nullptr || scratch == nullptr || out == nullptr) {
        std::fprintf(stderr, "exl3_expert_grouped: null buffer (x_f32=%p scratch=%p out=%p)\n",
                     (const void*) x_f32, scratch, (void*) out);
        std::exit(1);
    }
    if ((L.n_embd % 128) != 0 || (L.n_ff % 128) != 0) {
        std::fprintf(stderr, "exl3_expert_grouped: dimensions (%lld, %lld) must be divisible by 128\n",
                     (long long) L.n_embd, (long long) L.n_ff);
        std::exit(1);
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const int bpw_g  = exl3_bpw_x2(L.gu_type);
    const int bpw_u  = exl3_bpw_x2(L.eff_up_type());
    const int bpw_d  = exl3_bpw_x2(L.d_type);
#if !defined(__HIPCC__)
    const size_t f_bytes  = static_cast<size_t>(cap_entries) * static_cast<size_t>(L.n_ff) * sizeof(float);
    const size_t stride_f = (f_bytes + 255u) & ~static_cast<size_t>(255u);
    const bool use_t1 = (cap_entries <= cap_groups);

    if (use_t1) {
        const size_t scratch_bytes = native_expert_scratch_bytes(cap_entries, L.n_ff);
        const int sms = exl3_device_sm_count();
        const int n_kc_gu = static_cast<int>(L.n_embd / 128);
        // On <=44 SMs (e.g. 36-SM RTX 5060 Ti), split_k=1 (64 CTAs) avoids doubling FWHT work and partial-sum
        // reduction; on >44 SMs (e.g. 60-SM RTX 4070 Ti), split_k=4 (256 CTAs) fills all SMs across 2+ waves.
        int split_k = (sms > 44) ? 4 : 1;
        while (split_k > 1 &&
               (static_cast<size_t>(split_k) * 2u * stride_f > scratch_bytes || (n_kc_gu % split_k) != 0)) {
            split_k >>= 1;
        }
        const size_t stride_f_floats = stride_f / sizeof(float);
        float* gate_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
        float* up_buf   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + static_cast<size_t>(split_k) * stride_f);

        if (g_exl3_bench_phase != 2) {
            if (bpw_g == bpw_u) {
                const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy),
                                   static_cast<unsigned>(2 * split_k));
                launch_exl3_gu_t1(bpw_g, grid_gu, s,
                                  grp_ptr, grp_start, n_groups, ent_tok,
                                  x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                  -1, split_k, stride_f_floats, gate_buf, up_buf);
            } else {
                const dim3 grid_one(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy),
                                    static_cast<unsigned>(split_k));
                launch_exl3_gu_t1(bpw_g, grid_one, s,
                                  grp_ptr, grp_start, n_groups, ent_tok,
                                  x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                  0, split_k, stride_f_floats, gate_buf, up_buf);
                launch_exl3_gu_t1(bpw_u, grid_one, s,
                                  grp_ptr, grp_start, n_groups, ent_tok,
                                  x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                  1, split_k, stride_f_floats, gate_buf, up_buf);
            }
            exl3_check("exl3_expert_grouped/gu_t1");
        }

        if (g_exl3_bench_phase != 1) {
            const dim3 grid_down(static_cast<unsigned>(L.n_embd / 128), static_cast<unsigned>(gy));
            launch_exl3_down_t1(bpw_d, grid_down, s,
                                grp_ptr, grp_start, n_groups, ent_dst,
                                gate_buf, up_buf, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), L.act,
                                split_k, stride_f_floats, out);
            exl3_check("exl3_expert_grouped/down_t1");
        }
    } else {
        float* gate_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
        float* up_buf   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + stride_f);

        if (g_exl3_bench_phase != 2) {
            if (bpw_g == bpw_u) {
                const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy), 2u);
                launch_exl3_gu_512(bpw_g, grid_gu, s,
                                   grp_ptr, grp_start, n_groups, ent_tok,
                                   x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                   -1, gate_buf, up_buf);
            } else {
                const dim3 grid_one(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy), 1u);
                launch_exl3_gu_512(bpw_g, grid_one, s,
                                   grp_ptr, grp_start, n_groups, ent_tok,
                                   x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                   0, gate_buf, up_buf);
                launch_exl3_gu_512(bpw_u, grid_one, s,
                                   grp_ptr, grp_start, n_groups, ent_tok,
                                   x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                                   1, gate_buf, up_buf);
            }
            exl3_check("exl3_expert_grouped/gu");
        }

        if (g_exl3_bench_phase != 1) {
            const dim3 grid_down(static_cast<unsigned>(L.n_embd / 128), static_cast<unsigned>(gy));
            launch_exl3_down(bpw_d, grid_down, s,
                             grp_ptr, grp_start, n_groups, ent_dst,
                             gate_buf, up_buf, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), L.act, out);
            exl3_check("exl3_expert_grouped/down");
        }
    }
#else
    const size_t f_bytes  = static_cast<size_t>(cap_entries) * static_cast<size_t>(L.n_ff) * sizeof(float);
    const size_t stride_f = (f_bytes + 255u) & ~static_cast<size_t>(255u);
    float* gate_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
    float* up_buf   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + stride_f);
    const int chunk_t = (cap_entries <= cap_groups && cap_entries <= 8) ? 1
                      : (cap_entries <= 4 * cap_groups && cap_entries <= 32) ? 4
                      : 8;

    if (g_exl3_bench_phase != 2) {
        if (bpw_g == bpw_u) {
            const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy), 2u);
            launch_exl3_gu_hip(bpw_g, chunk_t, grid_gu, s,
                               grp_ptr, grp_start, n_groups, ent_tok,
                               x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                               -1, gate_buf, up_buf);
        } else {
            const dim3 grid_one(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy), 1u);
            launch_exl3_gu_hip(bpw_g, chunk_t, grid_one, s,
                               grp_ptr, grp_start, n_groups, ent_tok,
                               x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                               0, gate_buf, up_buf);
            launch_exl3_gu_hip(bpw_u, chunk_t, grid_one, s,
                               grp_ptr, grp_start, n_groups, ent_tok,
                               x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff),
                               1, gate_buf, up_buf);
        }
        exl3_check("exl3_expert_grouped/gu");
    }

    if (g_exl3_bench_phase != 1) {
        const dim3 grid_down(static_cast<unsigned>(L.n_embd / 128), static_cast<unsigned>(gy));
        launch_exl3_down_hip(bpw_d, chunk_t, grid_down, s,
                             grp_ptr, grp_start, n_groups, ent_dst,
                             gate_buf, up_buf, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), L.act, out);
        exl3_check("exl3_expert_grouped/down");
    }
#endif
}

void exl3_expert_grouped_mixed(int64_t n_embd,
                               int64_t n_ff,
                               int act,
                               int bpw_g_uniform,
                               int bpw_u_uniform,
                               int bpw_d_uniform,
                               const unsigned long long* grp_ptr,
                               const int32_t* grp_start,
                               const int32_t* n_groups,
                               const int32_t* ent_dst,
                               const int32_t* ent_tok,
                               int64_t cap_groups,
                               int64_t cap_entries,
                               const float* x_f32,
                               void* scratch,
                               float* out,
                               void* stream,
                               int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (x_f32 == nullptr || scratch == nullptr || out == nullptr) {
        std::fprintf(stderr, "exl3_expert_grouped_mixed: null buffer (x_f32=%p scratch=%p out=%p)\n",
                     (const void*) x_f32, scratch, (void*) out);
        std::exit(1);
    }
    if ((n_embd % 128) != 0 || (n_ff % 128) != 0) {
        std::fprintf(stderr, "exl3_expert_grouped_mixed: dimensions (%lld, %lld) must be divisible by 128\n",
                     (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int64_t gy = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const size_t f_bytes  = static_cast<size_t>(cap_entries) * static_cast<size_t>(n_ff) * sizeof(float);
    const size_t stride_f = (f_bytes + 255u) & ~static_cast<size_t>(255u);
    float* gate_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
    float* up_buf   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + stride_f);
    const int gu_bpw = (bpw_g_uniform > 0 && bpw_g_uniform == bpw_u_uniform) ? bpw_g_uniform : 0;
#if !defined(__HIPCC__)
    const bool use_t1 = (cap_entries <= cap_groups);
    if (use_t1) {
        const size_t scratch_bytes = native_expert_scratch_bytes(cap_entries, n_ff);
        const int sms = exl3_device_sm_count();
        const int n_kc_gu = static_cast<int>(n_embd / 128);
        // On <=44 SMs (e.g. 36-SM RTX 5060 Ti), split_k=1 (64 CTAs) avoids doubling FWHT work and partial-sum
        // reduction; on >44 SMs (e.g. 60-SM RTX 4070 Ti), split_k=4 (256 CTAs) fills all SMs across 2+ waves.
        int split_k = (sms > 44) ? 4 : 1;
        while (split_k > 1 &&
               (static_cast<size_t>(split_k) * 2u * stride_f > scratch_bytes || (n_kc_gu % split_k) != 0)) {
            split_k >>= 1;
        }
        const size_t stride_f_floats = stride_f / sizeof(float);
        float* t1_gate = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
        float* t1_up   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + static_cast<size_t>(split_k) * stride_f);
        if (g_exl3_bench_phase != 2) {
            const dim3 grid_gu(static_cast<unsigned>(n_ff / 128), static_cast<unsigned>(gy),
                               static_cast<unsigned>(2 * split_k));
            launch_exl3_gu_t1(gu_bpw, grid_gu, s,
                              grp_ptr, grp_start, n_groups, ent_tok,
                              x_f32, static_cast<int>(n_embd), static_cast<int>(n_ff),
                              -1, split_k, stride_f_floats, t1_gate, t1_up);
            exl3_check("exl3_expert_grouped_mixed/gu_t1");
        }
        if (g_exl3_bench_phase != 1) {
            const dim3 grid_down(static_cast<unsigned>(n_embd / 128), static_cast<unsigned>(gy));
            launch_exl3_down_t1(bpw_d_uniform, grid_down, s,
                                grp_ptr, grp_start, n_groups, ent_dst,
                                t1_gate, t1_up, static_cast<int>(n_embd), static_cast<int>(n_ff), act,
                                split_k, stride_f_floats, out);
            exl3_check("exl3_expert_grouped_mixed/down_t1");
        }
    } else {
        if (g_exl3_bench_phase != 2) {
            const dim3 grid_gu(static_cast<unsigned>(n_ff / 128), static_cast<unsigned>(gy), 2u);
            launch_exl3_gu_512(gu_bpw, grid_gu, s,
                               grp_ptr, grp_start, n_groups, ent_tok,
                               x_f32, static_cast<int>(n_embd), static_cast<int>(n_ff),
                               -1, gate_buf, up_buf);
            exl3_check("exl3_expert_grouped_mixed/gu");
        }
        if (g_exl3_bench_phase != 1) {
            const dim3 grid_down(static_cast<unsigned>(n_embd / 128), static_cast<unsigned>(gy));
            launch_exl3_down(bpw_d_uniform, grid_down, s,
                             grp_ptr, grp_start, n_groups, ent_dst,
                             gate_buf, up_buf, static_cast<int>(n_embd), static_cast<int>(n_ff), act, out);
            exl3_check("exl3_expert_grouped_mixed/down");
        }
    }
#else
    const int chunk_t = (cap_entries <= cap_groups && cap_entries <= 8) ? 1
                      : (cap_entries <= 4 * cap_groups && cap_entries <= 32) ? 4
                      : 8;
    if (g_exl3_bench_phase != 2) {
        const dim3 grid_gu(static_cast<unsigned>(n_ff / 128), static_cast<unsigned>(gy), 2u);
        launch_exl3_gu_hip(gu_bpw, chunk_t, grid_gu, s,
                           grp_ptr, grp_start, n_groups, ent_tok,
                           x_f32, static_cast<int>(n_embd), static_cast<int>(n_ff),
                           -1, gate_buf, up_buf);
        exl3_check("exl3_expert_grouped_mixed/gu");
    }
    if (g_exl3_bench_phase != 1) {
        const dim3 grid_down(static_cast<unsigned>(n_embd / 128), static_cast<unsigned>(gy));
        launch_exl3_down_hip(bpw_d_uniform, chunk_t, grid_down, s,
                             grp_ptr, grp_start, n_groups, ent_dst,
                             gate_buf, up_buf, static_cast<int>(n_embd), static_cast<int>(n_ff), act, out);
        exl3_check("exl3_expert_grouped_mixed/down");
    }
#endif
}

bool exl3_sh9_enabled() noexcept {
#if defined(__HIPCC__)
    return false;
#else
    static const bool on = [] {
        const char* v = slender::env_get("EXL3_SH9");
        return v == nullptr || v[0] == 0 || std::atoi(v) != 0;
    }();
    return on;
#endif
}

bool exl3_sh9_supported(int64_t n_embd, int64_t n_ff, int act) noexcept {
#if defined(__HIPCC__)
    (void) n_embd; (void) n_ff; (void) act;
    return false;
#else
    return n_embd == 2048 && n_ff == 512 && act == 0 && exl3_device_ok();
#endif
}

bool exl3_expert_grouped_sh9(int64_t n_embd,
                             int64_t n_ff,
                             int act,
                             int bpw_g_uniform,
                             int bpw_u_uniform,
                             int bpw_d_uniform,
                             const unsigned long long* grp_ptr,
                             const int32_t* grp_start,
                             const int32_t* n_groups,
                             const int32_t* ent_dst,
                             const int32_t* ent_tok,
                             int64_t cap_groups,
                             int64_t cap_entries,
                             const float* x_f32,
                             const void* x_q8_1,
                             void* scratch,
                             float* out,
                             const void* sh_gate,
                             const void* sh_up,
                             const void* sh_down,
                             void* sh_hq,
                             float* sh_out,
                             int sh_ntok,
                             void* stream) {
#if defined(__HIPCC__)
    (void) n_embd; (void) n_ff; (void) act;
    (void) bpw_g_uniform; (void) bpw_u_uniform; (void) bpw_d_uniform;
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok;
    (void) cap_groups; (void) cap_entries; (void) x_f32; (void) x_q8_1;
    (void) scratch; (void) out; (void) sh_gate; (void) sh_up; (void) sh_down;
    (void) sh_hq; (void) sh_out; (void) sh_ntok; (void) stream;
    return false;
#else
    if (!exl3_sh9_supported(n_embd, n_ff, act)) return false;
    if (sh_ntok != 1 || cap_groups < 0 || cap_entries < 0 || cap_entries > cap_groups) return false;
    if (x_f32 == nullptr || sh_gate == nullptr || sh_up == nullptr || sh_down == nullptr ||
        sh_hq == nullptr || sh_out == nullptr) return false;
    if (cap_groups > 0 && (scratch == nullptr || out == nullptr || grp_ptr == nullptr ||
                           grp_start == nullptr || n_groups == nullptr ||
                           ent_dst == nullptr || ent_tok == nullptr)) return false;
    if (((reinterpret_cast<uintptr_t>(sh_gate) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(sh_up)   & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(sh_down) & 3u) != 0u)) return false;

    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int gu_bpw = (bpw_g_uniform > 0 && bpw_g_uniform == bpw_u_uniform) ? bpw_g_uniform : 0;
    const size_t f_bytes  = static_cast<size_t>(cap_entries > 0 ? cap_entries : 1) * static_cast<size_t>(n_ff) * sizeof(float);
    const size_t stride_f = (f_bytes + 255u) & ~static_cast<size_t>(255u);
    float* gate_buf = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch));
    float* up_buf   = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + stride_f);

    // 1:1 fast-shared backfill grids:
    //   Launch 1: 16 Q8_0 shared CTAs [0..15] + 8*cap_groups full 2-way split-K EXL3-LA GU CTAs [16..].
    //   Launch 2: 64 Q8_0 shared Down CTAs [0..63] + 16*cap_groups EXL3-LA Down CTAs [64..].
    const unsigned gu_ctas = static_cast<unsigned>(16 + cap_groups * 8);
    const unsigned dn_ctas = static_cast<unsigned>(64 + cap_groups * 16);

    const auto* xq_in = static_cast<const Exl3ShQ81Block*>(x_q8_1);
    const auto* sg_in = static_cast<const Exl3ShQ80Block*>(sh_gate);
    const auto* su_in = static_cast<const Exl3ShQ80Block*>(sh_up);
    const auto* sd_in = static_cast<const Exl3ShQ80Block*>(sh_down);
    auto* shq_buf     = static_cast<Exl3ShQ81Block*>(sh_hq);

    if (g_exl3_bench_phase != 2) {
        launch_exl3_sh9_gu(gu_bpw, dim3(gu_ctas), s,
                           grp_ptr, grp_start, n_groups, ent_tok,
                           x_f32, xq_in, gate_buf, up_buf, sg_in, su_in, shq_buf);
        exl3_check("exl3_expert_grouped_sh9/gu");
    }
    if (g_exl3_bench_phase != 1) {
        launch_exl3_sh9_down(bpw_d_uniform, dim3(dn_ctas), s,
                             grp_ptr, grp_start, n_groups, ent_dst,
                             gate_buf, up_buf, out, sd_in, shq_buf, sh_out);
        exl3_check("exl3_expert_grouped_sh9/down");
    }
    return true;
#endif
}

void exl3_reconstruct_matrix_f16(const uint16_t* trellis,
                                 const uint16_t* suh,
                                 const uint16_t* svh,
                                 int64_t K,
                                 int64_t N,
                                 int bpw_x2,
                                 uint8_t cb_id,
                                 uint16_t* dst_nk,
                                 void* stream,
                                 int64_t row_stride,
                                 int64_t row_offset) {
    if (K <= 0 || N <= 0 || (K % 128) != 0 || (N % 128) != 0 || bpw_x2 < 2 || bpw_x2 > 16) {
        std::fprintf(stderr, "exl3_reconstruct_matrix_f16: bad dims/bpw (%lld, %lld, bpw_x2=%d)\n",
                     (long long) K, (long long) N, bpw_x2);
        std::exit(1);
    }
    const int64_t eff_stride = (row_stride > 0) ? row_stride : K;
    const dim3 grid(static_cast<unsigned>(K / 128), static_cast<unsigned>(N / 128));
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (cb_id == kExl3CbMul1) {
        switch (bpw_x2) {
            case 3: exl3_reconstruct_f16_kernel<3, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 4: exl3_reconstruct_f16_kernel<4, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 5: exl3_reconstruct_f16_kernel<5, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 6: exl3_reconstruct_f16_kernel<6, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 7: exl3_reconstruct_f16_kernel<7, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 8: exl3_reconstruct_f16_kernel<8, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 9: exl3_reconstruct_f16_kernel<9, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 10: exl3_reconstruct_f16_kernel<10, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            case 12: exl3_reconstruct_f16_kernel<12, kExl3CbMul1><<<grid, 256, 0, s>>>(reinterpret_cast<const uint32_t*>(trellis), suh, svh, static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id, dst_nk, eff_stride, row_offset); exl3_check("exl3_reconstruct_matrix_f16"); return;
            default: break;
        }
    }
    exl3_reconstruct_f16_kernel<-1, -1><<<grid, 256, 0, s>>>(
        reinterpret_cast<const uint32_t*>(trellis), suh, svh,
        static_cast<int>(K), static_cast<int>(N), bpw_x2, cb_id,
        dst_nk, eff_stride, row_offset);
    exl3_check("exl3_reconstruct_matrix_f16");
}

void exl3_reconstruct_gu_f16(const void* blob,
                             int64_t n_embd,
                             int64_t n_ff,
                             uint16_t* W_gate_out,
                             uint16_t* W_up_out,
                             void* stream) {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) {
        std::fprintf(stderr, "exl3_reconstruct_gu_f16: bad dims (%lld, %lld)\n",
                     (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const dim3 grid(static_cast<unsigned>(n_embd / 128), static_cast<unsigned>(n_ff / 128), 2u);
    exl3_reconstruct_blob_f16_kernel<1><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), W_gate_out, W_up_out);
    exl3_check("exl3_reconstruct_gu_f16");
}

void exl3_reconstruct_gu_interleaved_f16(const void* blob,
                                         int64_t n_embd,
                                         int64_t n_ff,
                                         uint16_t* dst_interleaved,
                                         void* stream) {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) {
        std::fprintf(stderr, "exl3_reconstruct_gu_interleaved_f16: bad dims (%lld, %lld)\n",
                     (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const dim3 grid(static_cast<unsigned>(n_embd / 128), static_cast<unsigned>(n_ff / 128), 2u);
    exl3_reconstruct_blob_f16_kernel<0><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), dst_interleaved, nullptr);
    exl3_check("exl3_reconstruct_gu_interleaved_f16");
}

void exl3_reconstruct_down_f16(const void* blob,
                               int64_t n_embd,
                               int64_t n_ff,
                               uint16_t* W_down_out,
                               void* stream) {
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) {
        std::fprintf(stderr, "exl3_reconstruct_down_f16: bad dims (%lld, %lld)\n",
                     (long long) n_embd, (long long) n_ff);
        std::exit(1);
    }
    const dim3 grid(static_cast<unsigned>(n_ff / 128), static_cast<unsigned>(n_embd / 128), 1u);
    exl3_reconstruct_blob_f16_kernel<2><<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), W_down_out, nullptr);
    exl3_check("exl3_reconstruct_down_f16");
}

bool exl3_prefill_fused_supported(int64_t n_embd, int64_t n_ff) noexcept {
#if defined(STRATA_HIP_GFX906)
    (void) n_embd; (void) n_ff;
    return false;
#elif defined(__HIPCC__)
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) return false;
    return exl3_hip_rdna_wave32_ok();
#else
    if (n_embd <= 0 || n_ff <= 0 || (n_embd % 128) != 0 || (n_ff % 128) != 0) return false;
    return exl3_device_ok();
#endif
}

bool exl3_prefill_fused_enabled(int64_t n_embd, int64_t n_ff) noexcept {
    if (!exl3_prefill_fused_supported(n_embd, n_ff)) return false;
    static const bool on = [] {
        const char* v = slender::env_get("EXL3_FUSED_PF");
#if defined(__HIPCC__)
        // Pillar A12: Default ON on RDNA2/3/3.5/4 (gfx103x/11xx/120x) with upgraded 8x8 ds_read_b128 +
        // v_dot2_f32_f16 / FP16 WMMA fused prefill (opt-out via SLENDER_EXL3_FUSED_PF=0).
        if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
        return exl3_hip_pf_arch_default_on();
#else
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
#endif
    }();
    return on;
}

size_t exl3_prefill_group_bytes(int64_t n_rows, int n_expert) noexcept {
    const int e = (n_expert > 0) ? n_expert : 1;
    const size_t head = ((static_cast<size_t>(4 * e + 2) * 4u) + 15u) & ~static_cast<size_t>(15u);
    const size_t max_tiles = static_cast<size_t>((n_rows > 0 ? (n_rows / kExl3PrefillTileRows) : 0) + e);
    const size_t tiles_b = max_tiles * sizeof(int2);
#if !defined(STRATA_HIP_GFX906)
    const size_t part_b = static_cast<size_t>(kExl3PfMaxCountBlocks) * static_cast<size_t>(e) * sizeof(int32_t);
    return head + ((tiles_b > part_b) ? tiles_b : part_b);
#else
    return head + tiles_b;
#endif
}

void exl3_prefill_group(const int32_t* ids,
                        int64_t n_rows,
                        int k,
                        int n_expert,
                        void* scratch,
                        int32_t* slot,
                        int32_t* src,
                        void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) ids; (void) n_rows; (void) k; (void) n_expert;
    (void) scratch; (void) slot; (void) src; (void) stream;
#else
    if (n_rows <= 0 || n_expert <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const Exl3PfTables tb = exl3_pf_tables(scratch, n_expert);
    // Pillar F05: Zero-CE SM-only grouping (0 cudaMemsetAsync -> never stalls behind cudaMemcpyBatchAsync!).
    const int c_blocks = static_cast<int>(
        (std::min<int64_t>)((n_rows + 1023) / 1024, static_cast<int64_t>(kExl3PfMaxCountBlocks)));
    exl3_pf_count_kernel<<<c_blocks, 256, static_cast<size_t>(n_expert) * sizeof(int32_t), s>>>(
        ids, n_rows, n_expert, reinterpret_cast<int32_t*>(tb.tiles));
    int scan_threads = 32;
    while (scan_threads < n_expert) scan_threads <<= 1;
    exl3_pf_scan_kernel<<<1, scan_threads, 0, s>>>(tb, n_expert, c_blocks);
    const int p_blocks = static_cast<int>((n_rows + 255) / 256);
    exl3_pf_place_kernel<<<p_blocks, 256, 0, s>>>(ids, n_rows, k, n_expert, tb, slot, src);
    exl3_check("exl3_prefill_group");
#endif
}

void exl3_prefill_group_bounds(const int32_t* bounds,
                               int n_expert,
                               void* scratch,
                               void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) bounds; (void) n_expert; (void) scratch; (void) stream;
#else
    if (n_expert <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const Exl3PfTables tb = exl3_pf_tables(scratch, n_expert);
    int scan_threads = 32;
    while (scan_threads < n_expert) scan_threads <<= 1;
    exl3_pf_bounds_kernel<<<1, scan_threads, 0, s>>>(bounds, tb, n_expert);
    exl3_check("exl3_prefill_group_bounds");
#endif
}

void exl3_prefill_experts(const Exl3PrefillBatch& b,
                          int n_expert,
                          int64_t n_rows,
                          int64_t n_embd,
                          int64_t n_ff,
                          int act,
                          const void* scratch,
                          const uint16_t* x_f16,
                          const int32_t* src,
                          uint16_t* h_f16,
                          float* dm_f32,
                          void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) b; (void) n_expert; (void) n_rows; (void) n_embd; (void) n_ff;
    (void) act; (void) scratch; (void) x_f16; (void) src; (void) h_f16; (void) dm_f32; (void) stream;
#elif defined(__HIPCC__)
    if (b.e1 <= b.e0 || n_rows <= 0 || n_expert <= 0) return;
    if ((n_embd % 128) != 0 || (n_ff % 128) != 0 || (b.e1 - b.e0) > kExl3PrefillMaxBatch) {
        std::fprintf(stderr, "exl3_prefill_experts: invalid args (n_embd=%lld, n_ff=%lld, batch=%d)\n",
                     (long long) n_embd, (long long) n_ff, b.e1 - b.e0);
        std::exit(1);
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const Exl3PfTables tb = exl3_pf_tables(const_cast<void*>(scratch), n_expert);
    const int64_t max_tiles = (n_rows / kExl3PrefillTileRows) + static_cast<int64_t>(b.e1 - b.e0);
    static const bool fuse_hrot_env = [] {
        const char* v = slender::env_get("EXL3_PF_FUSE_HROT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool fuse_hrot = fuse_hrot_env && !b.keep_unrotated_h;
    const unsigned gu_blocks = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * (n_ff / 128), 131072));
    const unsigned dn_blocks = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * (n_embd / 128), 131072));

    static const bool use_v1 = [] {
        const char* v = slender::env_get("EXL3_HIP_PF_V1");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    if (!use_v1) {
        exl3_prefill_experts_hip_v2(
            b, tb, gu_blocks, dn_blocks, fuse_hrot, g_exl3_bench_phase,
            x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16, dm_f32, s);
        return;
    }

    if (g_exl3_bench_phase != 2) {
        if (fuse_hrot) {
            exl3_prefill_gu_hip_kernel<true><<<gu_blocks, 256, 0, s>>>(
                b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
        } else {
            exl3_prefill_gu_hip_kernel<false><<<gu_blocks, 256, 0, s>>>(
                b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
        }
        exl3_check("exl3_prefill_experts/gu_hip");
    }
    if (g_exl3_bench_phase != 1) {
        if (fuse_hrot) {
            exl3_prefill_down_hip_kernel<true><<<dn_blocks, 256, 0, s>>>(
                b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
        } else {
            exl3_prefill_down_hip_kernel<false><<<dn_blocks, 256, 0, s>>>(
                b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
        }
        exl3_check("exl3_prefill_experts/down_hip");
    }
#else
    if (b.e1 <= b.e0 || n_rows <= 0 || n_expert <= 0) return;
    if ((n_embd % 128) != 0 || (n_ff % 128) != 0 || (b.e1 - b.e0) > kExl3PrefillMaxBatch) {
        std::fprintf(stderr, "exl3_prefill_experts: invalid args (n_embd=%lld, n_ff=%lld, batch=%d)\n",
                     (long long) n_embd, (long long) n_ff, b.e1 - b.e0);
        std::exit(1);
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const Exl3PfTables tb = exl3_pf_tables(const_cast<void*>(scratch), n_expert);
    const int64_t max_tiles = (n_rows / kExl3PrefillTileRows) + static_cast<int64_t>(b.e1 - b.e0);
    static const bool f16acc = [] {
        const char* v = slender::env_get("EXL3_PF_F16ACC");
        const bool on = v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
        if (on) {
            std::fprintf(stderr, "slenderengine: EXL3 prefill FP16 accumulation ON (SLENDER_EXL3_PF_F16ACC=1)\n");
        }
        return on;
    }();
    static const bool fuse_hrot_env = [] {
        const char* v = slender::env_get("EXL3_PF_FUSE_HROT");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    static const int bm64_mode = [] {
        const char* v = slender::env_get("EXL3_PF_BM64");
        if (v == nullptr || v[0] == '\0') return 1;  // auto: BM=64 when avg rows/expert > 16
        return (std::atoi(v) != 0) ? 2 : 0;          // 2 = force BM=64, 0 = opt-out (BM=32)
    }();
    static const bool bn256_env = [] {
        const char* v = slender::env_get("EXL3_PF_BN256");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    const bool fuse_hrot = fuse_hrot_env && !b.keep_unrotated_h;
    const bool use_bm64  = (bm64_mode == 2) || (bm64_mode == 1 && n_rows > static_cast<int64_t>(n_expert) * 16);
    const bool use_bn256 = use_bm64 && bn256_env && ((n_ff % 256) == 0);
    const unsigned gu_blocks_32 = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * 2 * (n_ff / 128), 131072));
    const unsigned gu_blocks_64 = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * (n_ff / 128), 131072));
    const unsigned gu_blocks_256 = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * (n_ff / 256), 131072));
    const unsigned dn_blocks = static_cast<unsigned>(
        (std::min<int64_t>)(max_tiles * (n_embd / 128), 131072));

    static const bool carveout_init = [] {
        // GU BM=32 uses 32,896 B SMEM; GU BM=64 uses 34,048 B SMEM (<= 48 KiB -> 2 CTAs/SM in 100 KiB).
        // Request max shared memory carveout (100 KiB on sm_89/sm_120) once to unlock 2-3 CTAs/SM.
        // Note: GU BN=256 runs 512t @ 1 CTA/SM with 34 KiB SMEM -> keep default/max-L1 carveout (64 KiB L1)!
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_kernel<false, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_kernel<true, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_kernel<false, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_kernel<true, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_bm64_kernel<false, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_bm64_kernel<true, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_bm64_kernel<false, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_gu_swiglu_bm64_kernel<true, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_down_kernel<false, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_down_kernel<true, false>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_down_kernel<false, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaFuncSetAttribute(exl3_prefill_down_kernel<true, true>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        (void) cudaGetLastError();
        return true;
    }();
    (void) carveout_init;
    if (g_exl3_bench_phase != 2) {
        if (use_bn256) {
            if (fuse_hrot) {
                if (f16acc) {
                    exl3_prefill_gu_swiglu_bn256_kernel<true, true><<<gu_blocks_256, 512, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                } else {
                    exl3_prefill_gu_swiglu_bn256_kernel<false, true><<<gu_blocks_256, 512, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                }
            } else {
                if (f16acc) {
                    exl3_prefill_gu_swiglu_bn256_kernel<true, false><<<gu_blocks_256, 512, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                } else {
                    exl3_prefill_gu_swiglu_bn256_kernel<false, false><<<gu_blocks_256, 512, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                }
            }
        } else if (use_bm64) {
            if (fuse_hrot) {
                if (f16acc) {
                    exl3_prefill_gu_swiglu_bm64_kernel<true, true><<<gu_blocks_64, 256, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                } else {
                    exl3_prefill_gu_swiglu_bm64_kernel<false, true><<<gu_blocks_64, 256, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                }
            } else {
                if (f16acc) {
                    exl3_prefill_gu_swiglu_bm64_kernel<true, false><<<gu_blocks_64, 256, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                } else {
                    exl3_prefill_gu_swiglu_bm64_kernel<false, false><<<gu_blocks_64, 256, 0, s>>>(
                        b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
                }
            }
        } else if (fuse_hrot) {
            if (f16acc) {
                exl3_prefill_gu_swiglu_kernel<true, true><<<gu_blocks_32, 256, 0, s>>>(
                    b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
            } else {
                exl3_prefill_gu_swiglu_kernel<false, true><<<gu_blocks_32, 256, 0, s>>>(
                    b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
            }
        } else {
            if (f16acc) {
                exl3_prefill_gu_swiglu_kernel<true, false><<<gu_blocks_32, 256, 0, s>>>(
                    b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
            } else {
                exl3_prefill_gu_swiglu_kernel<false, false><<<gu_blocks_32, 256, 0, s>>>(
                    b, tb, x_f16, src, static_cast<int>(n_embd), static_cast<int>(n_ff), act, h_f16);
            }
        }
        exl3_check("exl3_prefill_experts/gu");
    }
    if (g_exl3_bench_phase != 1) {
        if (fuse_hrot) {
            if (f16acc) {
                exl3_prefill_down_kernel<true, true><<<dn_blocks, 256, 0, s>>>(
                    b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
            } else {
                exl3_prefill_down_kernel<false, true><<<dn_blocks, 256, 0, s>>>(
                    b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
            }
        } else {
            if (f16acc) {
                exl3_prefill_down_kernel<true, false><<<dn_blocks, 256, 0, s>>>(
                    b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
            } else {
                exl3_prefill_down_kernel<false, false><<<dn_blocks, 256, 0, s>>>(
                    b, tb, h_f16, static_cast<int>(n_embd), static_cast<int>(n_ff), dm_f32);
            }
        }
        exl3_check("exl3_prefill_experts/down");
    }
#endif
}

}  // namespace strata::kernels

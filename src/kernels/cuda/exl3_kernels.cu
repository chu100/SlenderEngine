// src/kernels/cuda/exl3_kernels.cu - Native ExLlamaV3 (EXL3) GPU kernels:
//   - CUDA sm_80+ (sm_86 / sm_89 / sm_120): Tensor-Core mma.sync.m16n8k16 fused FWHT + trellis decode
//     exploiting kExl3TensorCorePerm for zero-shuffle B-fragment unpack, STACK:0 LOCAL:0 across all archs.
//   - AMD RDNA2 (gfx1032) HIP: Wave32 v_dot2_f32_f16 fused FWHT + trellis decode consuming the exact same
//     kExl3TensorCorePerm layout in-register with zero weight shuffles.
//   - Fused 2D H_128 FP16 reconstruction kernel (warp-FWHT, only 2 __syncthreads per 128x128 block).
#include "strata/kernels/exl3_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
__device__ __forceinline__ float exl3_shfl_xor(float v, int mask) {
#if defined(__HIPCC__)
    return __shfl_xor(v, mask, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, mask);
#endif
}

__device__ __forceinline__ void exl3_syncwarp() {
#if !defined(__HIPCC__)
    __syncwarp();
#endif
}

__device__ __forceinline__ uint32_t exl3_shf_r(uint32_t lo, uint32_t hi, uint32_t s) {
#if defined(__HIPCC__)
    const uint64_t m = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    return static_cast<uint32_t>(m >> (s & 31u));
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

__device__ __forceinline__ uint32_t exl3_decode_cb_pair(uint16_t s0, uint16_t s1, uint8_t cb_id) {
    return exl3_decode_cb_pair_t<-1>(static_cast<uint32_t>(s0), static_cast<uint32_t>(s1), cb_id);
}

// ---------------------------------------------------------------------------
// Register-Only 32-Thread Warp 128-Point Normalized Sylvester FWHT
// ---------------------------------------------------------------------------
// Thread `lane` in [0, 31] holds elements at indices {lane, lane+32, lane+64, lane+96}.
// Zero SMEM, zero __syncthreads()!
__device__ __forceinline__ void exl3_warp_fwht_128(float& v0, float& v1, float& v2, float& v3, int lane) {
#pragma unroll
    for (int stride = 1; stride < 32; stride <<= 1) {
        const float o0 = exl3_shfl_xor(v0, stride);
        const float o1 = exl3_shfl_xor(v1, stride);
        const float o2 = exl3_shfl_xor(v2, stride);
        const float o3 = exl3_shfl_xor(v3, stride);
        if (lane & stride) {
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

// Register-only coalesced warp tile load + zero-SMEM bit extraction for BPW_X2 in {4, 5, 8}.
template <int BPW_X2>
constexpr bool kExl3RegTile = (BPW_X2 == 4 || BPW_X2 == 5 || BPW_X2 == 8);

template <int BPW_X2>
__device__ __forceinline__ uint32_t exl3_load_tile_reg_lane(const uint32_t* __restrict__ tile_lane_ptr, int lane) {
    if constexpr (BPW_X2 == 8) {
        (void) lane;
        return __ldg(tile_lane_ptr);
    } else if constexpr (BPW_X2 == 5) {
        return (lane < 20) ? __ldg(tile_lane_ptr) : 0u;
    } else if constexpr (BPW_X2 == 4) {
        return (lane < 16) ? __ldg(tile_lane_ptr) : 0u;
    } else {
        (void) tile_lane_ptr;
        (void) lane;
        return 0u;
    }
}

template <int BPW_X2, int CB_ID>
__device__ __forceinline__ void exl3_decode_lane_tile_reg(uint32_t w,
                                                          int lane,
                                                          uint8_t rt_cb_id,
                                                          uint32_t& b_l0,
                                                          uint32_t& b_l1,
                                                          uint32_t& b_r0,
                                                          uint32_t& b_r1) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    if constexpr (BPW_X2 == 8) {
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
    } else if constexpr (BPW_X2 == 5) {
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
    } else {
        // BPW_X2 == 4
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
    uint32_t& w0,
    uint32_t& w1,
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
            const uint32_t w_cur = w0;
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

// Decode Kernel 1 (CUDA sm_80+): Split-Gate/Up + Intra-CTA 2-Way Split-K + In-CTA H_128 + svh
// Grid: (n_ff / 128, gy, 2) [or z=1 twice for mixed bpw_g != bpw_u], Block: 512 threads (16 warps).
// Warps 0..7 = K-half 0 (8 N-tiles), Warps 8..15 = K-half 1 (8 N-tiles).
// Zero cudaMemsetAsync, zero atomicAdd, zero separate epilogue kernel!
// Only 8 float accumulators per thread -> <= 64 regs (2 CTAs/SM = 32 warps/SM), STACK:0 LOCAL:0!
template <int BPW_X2>
__global__ void __launch_bounds__(512, kExl3RegTile<BPW_X2> ? 2 : 1)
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
    constexpr int kSrotStride = 136;  // 128 + 8 half padding (16-byte aligned rows, bank-conflict free)
    constexpr int kEpStride   = 132;  // 128 + 4 float padding (bank-conflict free scatter)
    union SmemUnion {
        struct {
            uint16_t xrot[2][16][kSrotStride];  // 8,704 B
            uint32_t tile[kExl3RegTile<BPW_X2> ? 1 : 16][kExl3RegTile<BPW_X2> ? 1 : 64];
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

            uint32_t w0 = 0u, w1 = 0u;
            if constexpr (kExl3RegTile<BPW_X2>) {
                if (kc0 < kc1) {
                    w0 = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
                    tp += tile_step;
                    w1 = exl3_load_tile_reg_lane<BPW_X2>(tp, lane);
                    tp += tile_step;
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
                    const bool has_next_kc = (kc + 1 < kc1);
                    uint32_t* wtile = kExl3RegTile<BPW_X2> ? nullptr : sm.kphase.tile[warp];
                    if constexpr (kExl3RegTile<BPW_X2>) {
                        if (cb_id == kExl3CbMul1) {
                            exl3_mma_kchunk_1tile<BPW_X2, kExl3CbMul1>(
                                smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        } else {
                            exl3_mma_kchunk_1tile<BPW_X2, -1>(
                                smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw, cb_id, lane,
                                dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                        }
                    } else {
                        exl3_mma_kchunk_1tile<BPW_X2, -1>(
                            smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw, cb_id, lane,
                            dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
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
    constexpr int kSrotStride = 136;
    constexpr int kEpStride   = 132;
    union SmemUnion {
        struct {
            uint16_t xrot[16][kSrotStride];  // 4,352 B
            uint32_t tile[kExl3RegTile<BPW_D_X2> ? 1 : 8][kExl3RegTile<BPW_D_X2> ? 1 : 64];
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

            uint32_t w0 = 0u, w1 = 0u;
            if constexpr (kExl3RegTile<BPW_D_X2>) {
                w0 = exl3_load_tile_reg_lane<BPW_D_X2>(tp, lane);
                tp += tile_step;
                w1 = exl3_load_tile_reg_lane<BPW_D_X2>(tp, lane);
                tp += tile_step;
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

                const bool has_next_kc = (kc + 1 < n_kc);
                uint32_t* wtile = kExl3RegTile<BPW_D_X2> ? nullptr : sm.kphase.tile[warp];
                if constexpr (kExl3RegTile<BPW_D_X2>) {
                    if (cb_id == kExl3CbMul1) {
                        exl3_mma_kchunk_1tile<BPW_D_X2, kExl3CbMul1>(
                            smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw_d, cb_id, lane,
                            dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    } else {
                        exl3_mma_kchunk_1tile<BPW_D_X2, -1>(
                            smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw_d, cb_id, lane,
                            dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    }
                } else {
                    exl3_mma_kchunk_1tile<BPW_D_X2, -1>(
                        smem_a_base, tp, tile_step, w0, w1, has_next_kc, wtile, bpw_d, cb_id, lane,
                        dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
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

#else  // defined(__HIPCC__)
// ---------------------------------------------------------------------------
// AMD RDNA2 (gfx1032) HIP Wave32 Path (`v_dot2_f32_f16`, zero weight shuffles)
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
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    return v;
}

// Decode Kernel 1 (HIP Wave32): Fused Gate + Up + SwiGLU/GeGLU
// Processes 4 tokens per chunk (32 FP32 accumulators per lane -> zero spills).
template <int BPW_G_X2, int BPW_U_X2>
__global__ void __launch_bounds__(128, 2)
exl3_gu_swiglu_kernel(const unsigned long long* __restrict__ grp_ptr,
                      const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups,
                      const int32_t* __restrict__ ent_tok,
                      const float* __restrict__ x_f32,
                      int n_embd,
                      int n_ff,
                      int act,
                      float* __restrict__ h_out) {
    constexpr int kChunkT = 4;
    constexpr int kSrotStride = 136;
    union SmemUnion {
        struct {
            uint16_t xrot_g[kChunkT][kSrotStride];
            uint16_t xrot_u[kChunkT][kSrotStride];
            uint32_t tile[4][64];
        } kphase;
        struct {
            float ep_g[kChunkT][128];
            float ep_u[kChunkT][128];
        } epilogue;
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r0      = (lane & 3) << 1;
    const int c0_tile = lane >> 2;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk * 128;
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int ng      = *n_groups;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const bool shared_suh = (hdr->flags & kExl3FlagSharedGuSuh) != 0u;
        const int bpw_g       = (BPW_G_X2 > 0) ? BPW_G_X2 : static_cast<int>(hdr->bpw_x2[0]);
        const int bpw_u       = (BPW_U_X2 > 0) ? BPW_U_X2 : static_cast<int>(hdr->bpw_x2[1]);
        const int words_g     = 4 * bpw_g;
        const int words_u     = 4 * bpw_u;

        const uint32_t* gate_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->gate_off);
        const uint32_t* up_u32   = reinterpret_cast<const uint32_t*>(blob + hdr->up_off);
        const uint16_t* suh_g    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
        const uint16_t* suh_u    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[1]);
        const uint16_t* svh_g    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_base;
        const uint16_t* svh_u    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_base;

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += kChunkT) {
            const int chunk_tok = (e1 - e_base < kChunkT) ? (e1 - e_base) : kChunkT;

            float g0c0[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float g0c1[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float g1c0[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float g1c1[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u0c0[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u0c1[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1c0[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};
            float u1c1[kChunkT] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                const int k_off = kc << 7;

                const float sg0 = exl3_f16_load(suh_g + k_off + lane);
                const float sg1 = exl3_f16_load(suh_g + k_off + lane + 32);
                const float sg2 = exl3_f16_load(suh_g + k_off + lane + 64);
                const float sg3 = exl3_f16_load(suh_g + k_off + lane + 96);

                float su0 = sg0, su1 = sg1, su2 = sg2, su3 = sg3;
                if (!shared_suh) {
                    su0 = exl3_f16_load(suh_u + k_off + lane);
                    su1 = exl3_f16_load(suh_u + k_off + lane + 32);
                    su2 = exl3_f16_load(suh_u + k_off + lane + 64);
                    su3 = exl3_f16_load(suh_u + k_off + lane + 96);
                }

                if (warp < chunk_tok) {
                    const int t = warp;
                    const float* xt = x_f32 + static_cast<size_t>(ent_tok[e_base + t]) * static_cast<size_t>(n_embd) + k_off;
                    const float x0 = xt[lane];
                    const float x1 = xt[lane + 32];
                    const float x2 = xt[lane + 64];
                    const float x3 = xt[lane + 96];

                    float vg0 = x0 * sg0, vg1 = x1 * sg1, vg2 = x2 * sg2, vg3 = x3 * sg3;
                    exl3_warp_fwht_128(vg0, vg1, vg2, vg3, lane);
                    sm.kphase.xrot_g[t][lane]      = exl3_f32_to_f16_bits(vg0);
                    sm.kphase.xrot_g[t][lane + 32] = exl3_f32_to_f16_bits(vg1);
                    sm.kphase.xrot_g[t][lane + 64] = exl3_f32_to_f16_bits(vg2);
                    sm.kphase.xrot_g[t][lane + 96] = exl3_f32_to_f16_bits(vg3);

                    if (!shared_suh) {
                        float vu0 = x0 * su0, vu1 = x1 * su1, vu2 = x2 * su2, vu3 = x3 * su3;
                        exl3_warp_fwht_128(vu0, vu1, vu2, vu3, lane);
                        sm.kphase.xrot_u[t][lane]      = exl3_f32_to_f16_bits(vu0);
                        sm.kphase.xrot_u[t][lane + 32] = exl3_f32_to_f16_bits(vu1);
                        sm.kphase.xrot_u[t][lane + 64] = exl3_f32_to_f16_bits(vu2);
                        sm.kphase.xrot_u[t][lane + 96] = exl3_f32_to_f16_bits(vu3);
                    }
                }
                __syncthreads();

                const int nt0 = (n_blk << 3) + (warp << 1);
                const int nt1 = nt0 + 1;

                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int kt   = (kc << 3) + kt_loc;
                    const int k_lo = (kt_loc << 4) + r0;
                    const int k_hi = k_lo + 8;

                    uint32_t xgl[kChunkT], xgh[kChunkT];
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        xgl[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[t][k_lo]) : 0u;
                        xgh[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[t][k_hi]) : 0u;
                    }

                    // Gate N-tile 0
                    const size_t t_idx0 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0);
                    exl3_load_tile_warp<BPW_G_X2>(gate_u32 + t_idx0 * static_cast<size_t>(words_g), sm.kphase.tile[warp], lane, bpw_g);
                    uint32_t bl0, bl1, br0, br1;
                    exl3_decode_lane_tile<BPW_G_X2>(sm.kphase.tile[warp], lane, bpw_g, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        g0c0[t] = exl3_fdot2(xgl[t], bl0, g0c0[t]);
                        g0c0[t] = exl3_fdot2(xgh[t], bl1, g0c0[t]);
                        g0c1[t] = exl3_fdot2(xgl[t], br0, g0c1[t]);
                        g0c1[t] = exl3_fdot2(xgh[t], br1, g0c1[t]);
                    }

                    // Gate N-tile 1
                    const size_t t_idx1 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt1);
                    exl3_load_tile_warp<BPW_G_X2>(gate_u32 + t_idx1 * static_cast<size_t>(words_g), sm.kphase.tile[warp], lane, bpw_g);
                    exl3_decode_lane_tile<BPW_G_X2>(sm.kphase.tile[warp], lane, bpw_g, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        g1c0[t] = exl3_fdot2(xgl[t], bl0, g1c0[t]);
                        g1c0[t] = exl3_fdot2(xgh[t], bl1, g1c0[t]);
                        g1c1[t] = exl3_fdot2(xgl[t], br0, g1c1[t]);
                        g1c1[t] = exl3_fdot2(xgh[t], br1, g1c1[t]);
                    }

                    uint32_t xul[kChunkT], xuh[kChunkT];
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        if (shared_suh) {
                            xul[t] = xgl[t];
                            xuh[t] = xgh[t];
                        } else {
                            xul[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[t][k_lo]) : 0u;
                            xuh[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[t][k_hi]) : 0u;
                        }
                    }

                    // Up N-tile 0
                    exl3_load_tile_warp<BPW_U_X2>(up_u32 + t_idx0 * static_cast<size_t>(words_u), sm.kphase.tile[warp], lane, bpw_u);
                    exl3_decode_lane_tile<BPW_U_X2>(sm.kphase.tile[warp], lane, bpw_u, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        u0c0[t] = exl3_fdot2(xul[t], bl0, u0c0[t]);
                        u0c0[t] = exl3_fdot2(xuh[t], bl1, u0c0[t]);
                        u0c1[t] = exl3_fdot2(xul[t], br0, u0c1[t]);
                        u0c1[t] = exl3_fdot2(xuh[t], br1, u0c1[t]);
                    }

                    // Up N-tile 1
                    exl3_load_tile_warp<BPW_U_X2>(up_u32 + t_idx1 * static_cast<size_t>(words_u), sm.kphase.tile[warp], lane, bpw_u);
                    exl3_decode_lane_tile<BPW_U_X2>(sm.kphase.tile[warp], lane, bpw_u, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        u1c0[t] = exl3_fdot2(xul[t], bl0, u1c0[t]);
                        u1c0[t] = exl3_fdot2(xuh[t], bl1, u1c0[t]);
                        u1c1[t] = exl3_fdot2(xul[t], br0, u1c1[t]);
                        u1c1[t] = exl3_fdot2(xuh[t], br1, u1c1[t]);
                    }
                }
            }

            // Reduce across 4 K-lanes and scatter into epilogue SMEM
            __syncthreads();
            const int cb0 = (warp << 5) + c0_tile;
            const int cb1 = cb0 + 16;
#pragma unroll
            for (int t = 0; t < kChunkT; ++t) {
                const float sg00 = exl3_reduce4(g0c0[t]);
                const float sg01 = exl3_reduce4(g0c1[t]);
                const float sg10 = exl3_reduce4(g1c0[t]);
                const float sg11 = exl3_reduce4(g1c1[t]);
                const float su00 = exl3_reduce4(u0c0[t]);
                const float su01 = exl3_reduce4(u0c1[t]);
                const float su10 = exl3_reduce4(u1c0[t]);
                const float su11 = exl3_reduce4(u1c1[t]);
                if (t < chunk_tok && (lane & 3) == 0) {
                    sm.epilogue.ep_g[t][cb0 + 0] = sg00;
                    sm.epilogue.ep_g[t][cb0 + 8] = sg01;
                    sm.epilogue.ep_g[t][cb1 + 0] = sg10;
                    sm.epilogue.ep_g[t][cb1 + 8] = sg11;
                    sm.epilogue.ep_u[t][cb0 + 0] = su00;
                    sm.epilogue.ep_u[t][cb0 + 8] = su01;
                    sm.epilogue.ep_u[t][cb1 + 0] = su10;
                    sm.epilogue.ep_u[t][cb1 + 8] = su11;
                }
            }
            __syncthreads();

            if (warp < chunk_tok) {
                const int t = warp;
                const float vg_s0 = exl3_f16_load(svh_g + lane);
                const float vg_s1 = exl3_f16_load(svh_g + lane + 32);
                const float vg_s2 = exl3_f16_load(svh_g + lane + 64);
                const float vg_s3 = exl3_f16_load(svh_g + lane + 96);

                const float vu_s0 = exl3_f16_load(svh_u + lane);
                const float vu_s1 = exl3_f16_load(svh_u + lane + 32);
                const float vu_s2 = exl3_f16_load(svh_u + lane + 64);
                const float vu_s3 = exl3_f16_load(svh_u + lane + 96);

                float gv0 = sm.epilogue.ep_g[t][lane];
                float gv1 = sm.epilogue.ep_g[t][lane + 32];
                float gv2 = sm.epilogue.ep_g[t][lane + 64];
                float gv3 = sm.epilogue.ep_g[t][lane + 96];
                exl3_warp_fwht_128(gv0, gv1, gv2, gv3, lane);

                float uv0 = sm.epilogue.ep_u[t][lane];
                float uv1 = sm.epilogue.ep_u[t][lane + 32];
                float uv2 = sm.epilogue.ep_u[t][lane + 64];
                float uv3 = sm.epilogue.ep_u[t][lane + 96];
                exl3_warp_fwht_128(uv0, uv1, uv2, uv3, lane);

                float* dst = h_out + static_cast<size_t>(e_base + t) * static_cast<size_t>(n_ff) + n_base;
                dst[lane]      = exl3_apply_act(gv0 * vg_s0, uv0 * vu_s0, act);
                dst[lane + 32] = exl3_apply_act(gv1 * vg_s1, uv1 * vu_s1, act);
                dst[lane + 64] = exl3_apply_act(gv2 * vg_s2, uv2 * vu_s2, act);
                dst[lane + 96] = exl3_apply_act(gv3 * vg_s3, uv3 * vu_s3, act);
            }
            __syncthreads();
        }
    }
}

// Decode Kernel 2 (HIP Wave32): Down Projection (8 tokens per chunk)
template <int BPW_D_X2>
__global__ void __launch_bounds__(128, 2)
exl3_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                 const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups,
                 const int32_t* __restrict__ ent_dst,
                 const float* __restrict__ h_in,
                 int n_embd,
                 int n_ff,
                 float* __restrict__ out) {
    constexpr int kChunkT = 8;
    constexpr int kSrotStride = 136;
    union SmemUnion {
        struct {
            uint16_t xrot[kChunkT][kSrotStride];
            uint32_t tile[4][64];
        } kphase;
        float ep[kChunkT][128];
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r0      = (lane & 3) << 1;
    const int c0_tile = lane >> 2;
    const int n_blk   = static_cast<int>(blockIdx.x);
    const int n_base  = n_blk * 128;
    const int n_tiles = n_embd >> 4;
    const int n_kc    = n_ff >> 7;
    const int ng      = *n_groups;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id = hdr->cb_id;
        const int bpw_d     = (BPW_D_X2 > 0) ? BPW_D_X2 : static_cast<int>(hdr->bpw_x2[2]);
        const int words_d   = 4 * bpw_d;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const uint16_t* suh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
        const uint16_t* svh_d    = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;

        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];

        for (int e_base = e0; e_base < e1; e_base += kChunkT) {
            const int chunk_tok = (e1 - e_base < kChunkT) ? (e1 - e_base) : kChunkT;

            float d0c0[kChunkT] = {0, 0, 0, 0, 0, 0, 0, 0};
            float d0c1[kChunkT] = {0, 0, 0, 0, 0, 0, 0, 0};
            float d1c0[kChunkT] = {0, 0, 0, 0, 0, 0, 0, 0};
            float d1c1[kChunkT] = {0, 0, 0, 0, 0, 0, 0, 0};

            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                const int k_off = kc << 7;

                const float sd0 = exl3_f16_load(suh_d + k_off + lane);
                const float sd1 = exl3_f16_load(suh_d + k_off + lane + 32);
                const float sd2 = exl3_f16_load(suh_d + k_off + lane + 64);
                const float sd3 = exl3_f16_load(suh_d + k_off + lane + 96);

                for (int t = warp; t < chunk_tok; t += 4) {
                    const float* ht = h_in + static_cast<size_t>(e_base + t) * static_cast<size_t>(n_ff) + k_off;
                    float v0 = ht[lane] * sd0;
                    float v1 = ht[lane + 32] * sd1;
                    float v2 = ht[lane + 64] * sd2;
                    float v3 = ht[lane + 96] * sd3;
                    exl3_warp_fwht_128(v0, v1, v2, v3, lane);
                    sm.kphase.xrot[t][lane]      = exl3_f32_to_f16_bits(v0);
                    sm.kphase.xrot[t][lane + 32] = exl3_f32_to_f16_bits(v1);
                    sm.kphase.xrot[t][lane + 64] = exl3_f32_to_f16_bits(v2);
                    sm.kphase.xrot[t][lane + 96] = exl3_f32_to_f16_bits(v3);
                }
                __syncthreads();

                const int nt0 = (n_blk << 3) + (warp << 1);
                const int nt1 = nt0 + 1;

                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int kt   = (kc << 3) + kt_loc;
                    const int k_lo = (kt_loc << 4) + r0;
                    const int k_hi = k_lo + 8;

                    uint32_t xl[kChunkT], xh[kChunkT];
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        xl[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[t][k_lo]) : 0u;
                        xh[t] = (t < chunk_tok) ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[t][k_hi]) : 0u;
                    }

                    // Down N-tile 0
                    const size_t t_idx0 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0);
                    exl3_load_tile_warp<BPW_D_X2>(down_u32 + t_idx0 * static_cast<size_t>(words_d), sm.kphase.tile[warp], lane, bpw_d);
                    uint32_t bl0, bl1, br0, br1;
                    exl3_decode_lane_tile<BPW_D_X2>(sm.kphase.tile[warp], lane, bpw_d, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        d0c0[t] = exl3_fdot2(xl[t], bl0, d0c0[t]);
                        d0c0[t] = exl3_fdot2(xh[t], bl1, d0c0[t]);
                        d0c1[t] = exl3_fdot2(xl[t], br0, d0c1[t]);
                        d0c1[t] = exl3_fdot2(xh[t], br1, d0c1[t]);
                    }

                    // Down N-tile 1
                    const size_t t_idx1 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt1);
                    exl3_load_tile_warp<BPW_D_X2>(down_u32 + t_idx1 * static_cast<size_t>(words_d), sm.kphase.tile[warp], lane, bpw_d);
                    exl3_decode_lane_tile<BPW_D_X2>(sm.kphase.tile[warp], lane, bpw_d, cb_id, bl0, bl1, br0, br1);
#pragma unroll
                    for (int t = 0; t < kChunkT; ++t) {
                        d1c0[t] = exl3_fdot2(xl[t], bl0, d1c0[t]);
                        d1c0[t] = exl3_fdot2(xh[t], bl1, d1c0[t]);
                        d1c1[t] = exl3_fdot2(xl[t], br0, d1c1[t]);
                        d1c1[t] = exl3_fdot2(xh[t], br1, d1c1[t]);
                    }
                }
            }

            __syncthreads();
            const int cb0 = (warp << 5) + c0_tile;
            const int cb1 = cb0 + 16;
#pragma unroll
            for (int t = 0; t < kChunkT; ++t) {
                const float s00 = exl3_reduce4(d0c0[t]);
                const float s01 = exl3_reduce4(d0c1[t]);
                const float s10 = exl3_reduce4(d1c0[t]);
                const float s11 = exl3_reduce4(d1c1[t]);
                if (t < chunk_tok && (lane & 3) == 0) {
                    sm.ep[t][cb0 + 0] = s00;
                    sm.ep[t][cb0 + 8] = s01;
                    sm.ep[t][cb1 + 0] = s10;
                    sm.ep[t][cb1 + 8] = s11;
                }
            }
            __syncthreads();

            const float vd_s0 = exl3_f16_load(svh_d + lane);
            const float vd_s1 = exl3_f16_load(svh_d + lane + 32);
            const float vd_s2 = exl3_f16_load(svh_d + lane + 64);
            const float vd_s3 = exl3_f16_load(svh_d + lane + 96);

            for (int t = warp; t < chunk_tok; t += 4) {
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
            __syncthreads();
        }
    }
}
#endif  // !defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Shared Prefill / Parity Reconstruction Core (CUDA & HIP identical!)
// ---------------------------------------------------------------------------
// Reconstructs one 128x128 block (kb, nb) of W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh)
// and writes transposed [N, K] FP16 to `dst_nk[(nb*128 + n) * row_stride + row_offset + kb*128 + k]`.
// Uses warp-level 128-point FWHT: ONLY 2 __syncthreads() per 128x128 block, ~34.5 KiB SMEM!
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
    uint16_t (&s_blk)[128][132],
    uint32_t (&s_tile)[4][64],
    float (&s_svh)[128]) {

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int n_tiles = N >> 4;
    const int words   = 4 * bpw_x2;
    const int r0      = (lane & 3) << 1;
    const int c0      = lane >> 2;
    const int c1      = c0 + 8;

    s_svh[tid] = exl3_f16_load(svh + (nb << 7) + tid);

    // Step 1: Decode 8x8 = 64 tiles of 16x16 into s_blk[128][132]
    for (int t_idx = warp; t_idx < 64; t_idx += 4) {
        const int kt_loc = t_idx >> 3;
        const int nt_loc = t_idx & 7;
        const int kt     = (kb << 3) + kt_loc;
        const int nt     = (nb << 3) + nt_loc;
        const size_t tile_off = (static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt))
                                * static_cast<size_t>(words);
        exl3_load_tile_warp<0>(trellis_u32 + tile_off, s_tile[warp], lane, bpw_x2);

        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile<0>(s_tile[warp], lane, bpw_x2, cb_id, bl0, bl1, br0, br1);

        const int kr = (kt_loc << 4) + r0;
        const int nc = (nt_loc << 4);
        s_blk[kr + 0][nc + c0] = static_cast<uint16_t>(bl0 & 0xFFFFu);
        s_blk[kr + 1][nc + c0] = static_cast<uint16_t>(bl0 >> 16);
        s_blk[kr + 8][nc + c0] = static_cast<uint16_t>(bl1 & 0xFFFFu);
        s_blk[kr + 9][nc + c0] = static_cast<uint16_t>(bl1 >> 16);
        s_blk[kr + 0][nc + c1] = static_cast<uint16_t>(br0 & 0xFFFFu);
        s_blk[kr + 1][nc + c1] = static_cast<uint16_t>(br0 >> 16);
        s_blk[kr + 8][nc + c1] = static_cast<uint16_t>(br1 & 0xFFFFu);
        s_blk[kr + 9][nc + c1] = static_cast<uint16_t>(br1 >> 16);
    }
    __syncthreads();

    // Step 2: Row-wise 128-point FWHT along N (4 warps x 32 rows, zero barriers!)
    for (int k = warp; k < 128; k += 4) {
        float v0 = __half2float(__ushort_as_half(s_blk[k][lane]));
        float v1 = __half2float(__ushort_as_half(s_blk[k][lane + 32]));
        float v2 = __half2float(__ushort_as_half(s_blk[k][lane + 64]));
        float v3 = __half2float(__ushort_as_half(s_blk[k][lane + 96]));
        exl3_warp_fwht_128(v0, v1, v2, v3, lane);
        s_blk[k][lane]      = exl3_f32_to_f16_bits(v0);
        s_blk[k][lane + 32] = exl3_f32_to_f16_bits(v1);
        s_blk[k][lane + 64] = exl3_f32_to_f16_bits(v2);
        s_blk[k][lane + 96] = exl3_f32_to_f16_bits(v3);
    }
    __syncthreads();

    // Step 3: Column-wise 128-point FWHT along K + scale by suh * svh + coalesced transposed store [N, K]
    const int k_base = kb << 7;
    const float sk0 = exl3_f16_load(suh + k_base + lane);
    const float sk1 = exl3_f16_load(suh + k_base + lane + 32);
    const float sk2 = exl3_f16_load(suh + k_base + lane + 64);
    const float sk3 = exl3_f16_load(suh + k_base + lane + 96);

    const int64_t n_base = static_cast<int64_t>(nb) << 7;
    for (int n = warp; n < 128; n += 4) {
        float v0 = __half2float(__ushort_as_half(s_blk[lane][n]));
        float v1 = __half2float(__ushort_as_half(s_blk[lane + 32][n]));
        float v2 = __half2float(__ushort_as_half(s_blk[lane + 64][n]));
        float v3 = __half2float(__ushort_as_half(s_blk[lane + 96][n]));
        exl3_warp_fwht_128(v0, v1, v2, v3, lane);

        const float sv = s_svh[n];
        uint16_t* row_dst = dst_nk + (n_base + static_cast<int64_t>(n)) * row_stride + row_offset + k_base;
        row_dst[lane]      = exl3_f32_to_f16_bits(v0 * sk0 * sv);
        row_dst[lane + 32] = exl3_f32_to_f16_bits(v1 * sk1 * sv);
        row_dst[lane + 64] = exl3_f32_to_f16_bits(v2 * sk2 * sv);
        row_dst[lane + 96] = exl3_f32_to_f16_bits(v3 * sk3 * sv);
    }
    (void) K;
}

__global__ void __launch_bounds__(128, 2)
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
    __shared__ uint16_t s_blk[128][132];  // 33,792 B
    __shared__ uint32_t s_tile[4][64];    //  1,024 B
    __shared__ float    s_svh[128];       //    512 B
    exl3_reconstruct_block_128x128(
        trellis_u32, suh, svh, K, N, bpw_x2, cb_id,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        dst_nk, row_stride, row_offset, s_blk, s_tile, s_svh);
}

// Self-describing blob reconstruction kernel: reads Exl3ExpertHeader on device (zero host sync!).
// mode == 0: gate+up interleaved (grid.z = 2 -> blockIdx.z 0=gate, 1=up into single dst0)
// mode == 1: gate+up separate    (grid.z = 2 -> blockIdx.z 0=gate into dst0, 1=up into dst1)
// mode == 2: down                (grid.z = 1 -> down into dst0)
__global__ void __launch_bounds__(128, 2)
exl3_reconstruct_blob_f16_kernel(const uint8_t* __restrict__ blob,
                                 int mode,
                                 uint16_t* __restrict__ dst0,
                                 uint16_t* __restrict__ dst1) {
    __shared__ uint16_t s_blk[128][132];
    __shared__ uint32_t s_tile[4][64];
    __shared__ float    s_svh[128];

    const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
    const int n_embd = static_cast<int>(hdr->n_embd);
    const int n_ff   = static_cast<int>(hdr->n_ff);

    int proj = 0;
    int K = n_embd, N = n_ff;
    uint32_t t_off = hdr->gate_off;
    uint16_t* dst = dst0;
    int64_t row_stride = static_cast<int64_t>(n_embd);
    int64_t row_offset = 0;

    if (mode == 0) {
        proj = static_cast<int>(blockIdx.z);
        t_off = (proj == 0) ? hdr->gate_off : hdr->up_off;
        row_stride = static_cast<int64_t>(n_embd) * 2;
        row_offset = (proj == 0) ? 0 : static_cast<int64_t>(n_embd);
    } else if (mode == 1) {
        proj = static_cast<int>(blockIdx.z);
        t_off = (proj == 0) ? hdr->gate_off : hdr->up_off;
        dst = (proj == 0) ? dst0 : dst1;
    } else {
        proj = 2;
        K = n_ff;
        N = n_embd;
        t_off = hdr->down_off;
        row_stride = static_cast<int64_t>(n_ff);
        row_offset = 0;
    }

    exl3_reconstruct_block_128x128(
        reinterpret_cast<const uint32_t*>(blob + t_off),
        reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[proj]),
        reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[proj]),
        K, N, static_cast<int>(hdr->bpw_x2[proj]), hdr->cb_id,
        static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
        dst, row_stride, row_offset, s_blk, s_tile, s_svh);
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (Fast Common bpw_x2 Specializations + Generic Fallback)
// ---------------------------------------------------------------------------
#if !defined(__HIPCC__)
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
        case 4:  exl3_gu_512_kernel<4><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 5:  exl3_gu_512_kernel<5><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 6:  exl3_gu_512_kernel<6><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 7:  exl3_gu_512_kernel<7><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
        case 8:  exl3_gu_512_kernel<8><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, proj_fixed, gate_out, up_out); return;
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
        case 4:  exl3_down_kernel<4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 5:  exl3_down_kernel<5><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 6:  exl3_down_kernel<6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 7:  exl3_down_kernel<7><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 8:  exl3_down_kernel<8><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 10: exl3_down_kernel<10><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        case 12: exl3_down_kernel<12><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out); return;
        default: break;
    }
    exl3_down_kernel<0><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, gate_in, up_in, n_embd, n_ff, act, out);
}
#else
void launch_exl3_gu_swiglu(int bpw_g_x2, int bpw_u_x2,
                           dim3 grid, cudaStream_t s,
                           const unsigned long long* grp_ptr,
                           const int32_t* grp_start,
                           const int32_t* n_groups,
                           const int32_t* ent_tok,
                           const float* x_f32,
                           int n_embd, int n_ff, int act,
                           float* h_out) {
    if (bpw_g_x2 == bpw_u_x2) {
        switch (bpw_g_x2) {
            case 4:  exl3_gu_swiglu_kernel<4, 4><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 5:  exl3_gu_swiglu_kernel<5, 5><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 6:  exl3_gu_swiglu_kernel<6, 6><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 7:  exl3_gu_swiglu_kernel<7, 7><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 8:  exl3_gu_swiglu_kernel<8, 8><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 10: exl3_gu_swiglu_kernel<10, 10><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            case 12: exl3_gu_swiglu_kernel<12, 12><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out); return;
            default: break;
        }
    }
    exl3_gu_swiglu_kernel<0, 0><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, x_f32, n_embd, n_ff, act, h_out);
}

void launch_exl3_down(int bpw_d_x2,
                      dim3 grid, cudaStream_t s,
                      const unsigned long long* grp_ptr,
                      const int32_t* grp_start,
                      const int32_t* n_groups,
                      const int32_t* ent_dst,
                      const float* h_in,
                      int n_embd, int n_ff,
                      float* out) {
    switch (bpw_d_x2) {
        case 4:  exl3_down_kernel<4><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 5:  exl3_down_kernel<5><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 6:  exl3_down_kernel<6><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 7:  exl3_down_kernel<7><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 8:  exl3_down_kernel<8><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 10: exl3_down_kernel<10><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        case 12: exl3_down_kernel<12><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out); return;
        default: break;
    }
    exl3_down_kernel<0><<<grid, 128, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, h_in, n_embd, n_ff, out);
}
#endif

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
#else
    float* h = static_cast<float*>(scratch);
    if (g_exl3_bench_phase != 2) {
        const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy));
        launch_exl3_gu_swiglu(bpw_g, bpw_u, grid_gu, s,
                              grp_ptr, grp_start, n_groups, ent_tok,
                              x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), L.act, h);
        exl3_check("exl3_expert_grouped/gu_swiglu");
    }

    if (g_exl3_bench_phase != 1) {
        const dim3 grid_down(static_cast<unsigned>(L.n_embd / 128), static_cast<unsigned>(gy));
        launch_exl3_down(bpw_d, grid_down, s,
                         grp_ptr, grp_start, n_groups, ent_dst,
                         h, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), out);
        exl3_check("exl3_expert_grouped/down");
    }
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
    exl3_reconstruct_f16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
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
    exl3_reconstruct_blob_f16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), 1, W_gate_out, W_up_out);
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
    exl3_reconstruct_blob_f16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), 0, dst_interleaved, nullptr);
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
    exl3_reconstruct_blob_f16_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint8_t*>(blob), 2, W_down_out, nullptr);
    exl3_check("exl3_reconstruct_down_f16");
}

}  // namespace strata::kernels

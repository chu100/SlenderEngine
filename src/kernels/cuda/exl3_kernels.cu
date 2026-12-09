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
    return (g / (1.0f + __expf(-g))) * u;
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

// ---------------------------------------------------------------------------
// Exact 0-ULP FP16 Pair Codebook Decode (3inst / mcg / mul1)
// ---------------------------------------------------------------------------
// Returns packed uint32_t = (f16_bits(s1) << 16) | f16_bits(s0).
// Avoids any __half -> uint8/int cast (100% immune to CUDA 12.9/13.x ptxas F2I.U8.F16 miscompile).
__device__ __forceinline__ uint32_t exl3_decode_cb_pair(uint16_t s0, uint16_t s1, uint8_t cb_id) {
    if (cb_id == kExl3CbMul1) {
        const uint32_t x0 = static_cast<uint32_t>(s0) * kExl3Mul1Mult;
        const uint32_t x1 = static_cast<uint32_t>(s1) * kExl3Mul1Mult;
        const uint32_t b0 = (x0 & 0xFFu) + ((x0 >> 8) & 0xFFu) + ((x0 >> 16) & 0xFFu) + (x0 >> 24);
        const uint32_t b1 = (x1 & 0xFFu) + ((x1 >> 8) & 0xFFu) + ((x1 >> 16) & 0xFFu) + (x1 >> 24);
        // 0x6400 + bsum in IEEE-754 binary16 is exact integer (1024 + bsum) since bsum in [0, 1020].
        const __half2 hv = __halves2half2(
            __ushort_as_half(static_cast<uint16_t>(0x6400u + b0)),
            __ushort_as_half(static_cast<uint16_t>(0x6400u + b1)));
        const __half2 k_inv  = __halves2half2(__ushort_as_half(kExl3Mul1KInvF16),  __ushort_as_half(kExl3Mul1KInvF16));
        const __half2 k_bias = __halves2half2(__ushort_as_half(kExl3Mul1KBiasF16), __ushort_as_half(kExl3Mul1KBiasF16));
        const __half2 out = __hfma2(hv, k_inv, k_bias);
        uint32_t bits = 0;
        memcpy(&bits, &out, sizeof(bits));
        return bits;
    }
    uint32_t x0 = (cb_id == kExl3CbMcg)
                      ? (static_cast<uint32_t>(s0) * kExl3McgMult)
                      : (static_cast<uint32_t>(s0) * kExl3Inst3Mult + kExl3Inst3Add);
    uint32_t x1 = (cb_id == kExl3CbMcg)
                      ? (static_cast<uint32_t>(s1) * kExl3McgMult)
                      : (static_cast<uint32_t>(s1) * kExl3Inst3Mult + kExl3Inst3Add);
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const __half2 lo = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0 & 0xFFFFu)),
                                      __ushort_as_half(static_cast<uint16_t>(x1 & 0xFFFFu)));
    const __half2 hi = __halves2half2(__ushort_as_half(static_cast<uint16_t>(x0 >> 16)),
                                      __ushort_as_half(static_cast<uint16_t>(x1 >> 16)));
    const __half2 out = __hadd2(lo, hi);
    uint32_t bits = 0;
    memcpy(&bits, &out, sizeof(bits));
    return bits;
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

// Decode Kernel 1 (CUDA sm_80+): Fused Gate + Up + SwiGLU/GeGLU
// Grid: (n_ff / 128, gy), Block: 128 threads (4 warps), SMEM: 16 KiB (union).
template <int BPW_G_X2, int BPW_U_X2>
__global__ void __launch_bounds__(128, 4)
exl3_gu_swiglu_kernel(const unsigned long long* __restrict__ grp_ptr,
                      const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups,
                      const int32_t* __restrict__ ent_tok,
                      const float* __restrict__ x_f32,
                      int n_embd,
                      int n_ff,
                      int act,
                      float* __restrict__ h_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kSrotStride = 136;  // 128 + 8 half padding (4-byte aligned, bank-conflict free)
    union SmemUnion {
        struct {
            uint16_t xrot_g[16][kSrotStride];  // 4352 B
            uint16_t xrot_u[16][kSrotStride];  // 4352 B
            uint32_t tile[4][64];              // 1024 B
        } kphase;
        struct {
            float ep_g[16][128];               // 8192 B
            float ep_u[16][128];               // 8192 B
        } epilogue;
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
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

        for (int e_base = e0; e_base < e1; e_base += 16) {
            const int chunk_tok = (e1 - e_base < 16) ? (e1 - e_base) : 16;

            // Explicit scalar accumulators (zero dynamic indexing -> guaranteed STACK:0 LOCAL:0)
            float g0l0 = 0.0f, g0l1 = 0.0f, g0l2 = 0.0f, g0l3 = 0.0f;
            float g0r0 = 0.0f, g0r1 = 0.0f, g0r2 = 0.0f, g0r3 = 0.0f;
            float g1l0 = 0.0f, g1l1 = 0.0f, g1l2 = 0.0f, g1l3 = 0.0f;
            float g1r0 = 0.0f, g1r1 = 0.0f, g1r2 = 0.0f, g1r3 = 0.0f;

            float u0l0 = 0.0f, u0l1 = 0.0f, u0l2 = 0.0f, u0l3 = 0.0f;
            float u0r0 = 0.0f, u0r1 = 0.0f, u0r2 = 0.0f, u0r3 = 0.0f;
            float u1l0 = 0.0f, u1l1 = 0.0f, u1l2 = 0.0f, u1l3 = 0.0f;
            float u1r0 = 0.0f, u1r1 = 0.0f, u1r2 = 0.0f, u1r3 = 0.0f;

            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                const int k_off = kc << 7;

                // Load suh_g (and suh_u if distinct) once per warp-lane for this 128-K chunk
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

                // 4 warps rotate up to 16 tokens in parallel using register-only warp FWHT
                for (int t = warp; t < chunk_tok; t += 4) {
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
                const int r_lo = groupID;
                const int r_hi = groupID + 8;

#pragma unroll 1
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int kt   = (kc << 3) + kt_loc;
                    const int k_lo = (kt_loc << 4) + (tid_g << 1);
                    const int k_hi = k_lo + 8;

                    // Load A fragment for gate
                    const uint32_t ag0 = (r_lo < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[r_lo][k_lo]) : 0u;
                    const uint32_t ag1 = (r_hi < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[r_hi][k_lo]) : 0u;
                    const uint32_t ag2 = (r_lo < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[r_lo][k_hi]) : 0u;
                    const uint32_t ag3 = (r_hi < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_g[r_hi][k_hi]) : 0u;

                    // Gate N-tile 0
                    const size_t t_idx0 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0);
                    exl3_load_tile_warp<BPW_G_X2>(gate_u32 + t_idx0 * static_cast<size_t>(words_g), sm.kphase.tile[warp], lane, bpw_g);
                    uint32_t bl0, bl1, br0, br1;
                    exl3_decode_lane_tile<BPW_G_X2>(sm.kphase.tile[warp], lane, bpw_g, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(g0l0, g0l1, g0l2, g0l3, ag0, ag1, ag2, ag3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(g0r0, g0r1, g0r2, g0r3, ag0, ag1, ag2, ag3, br0, br1);

                    // Gate N-tile 1
                    const size_t t_idx1 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt1);
                    exl3_load_tile_warp<BPW_G_X2>(gate_u32 + t_idx1 * static_cast<size_t>(words_g), sm.kphase.tile[warp], lane, bpw_g);
                    exl3_decode_lane_tile<BPW_G_X2>(sm.kphase.tile[warp], lane, bpw_g, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(g1l0, g1l1, g1l2, g1l3, ag0, ag1, ag2, ag3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(g1r0, g1r1, g1r2, g1r3, ag0, ag1, ag2, ag3, br0, br1);

                    // Load A fragment for up (reuse ag0..ag3 when shared_suh is true)
                    uint32_t au0 = ag0, au1 = ag1, au2 = ag2, au3 = ag3;
                    if (!shared_suh) {
                        au0 = (r_lo < chunk_tok)
                            ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[r_lo][k_lo]) : 0u;
                        au1 = (r_hi < chunk_tok)
                            ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[r_hi][k_lo]) : 0u;
                        au2 = (r_lo < chunk_tok)
                            ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[r_lo][k_hi]) : 0u;
                        au3 = (r_hi < chunk_tok)
                            ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot_u[r_hi][k_hi]) : 0u;
                    }

                    // Up N-tile 0
                    exl3_load_tile_warp<BPW_U_X2>(up_u32 + t_idx0 * static_cast<size_t>(words_u), sm.kphase.tile[warp], lane, bpw_u);
                    exl3_decode_lane_tile<BPW_U_X2>(sm.kphase.tile[warp], lane, bpw_u, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(u0l0, u0l1, u0l2, u0l3, au0, au1, au2, au3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(u0r0, u0r1, u0r2, u0r3, au0, au1, au2, au3, br0, br1);

                    // Up N-tile 1
                    exl3_load_tile_warp<BPW_U_X2>(up_u32 + t_idx1 * static_cast<size_t>(words_u), sm.kphase.tile[warp], lane, bpw_u);
                    exl3_decode_lane_tile<BPW_U_X2>(sm.kphase.tile[warp], lane, bpw_u, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(u1l0, u1l1, u1l2, u1l3, au0, au1, au2, au3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(u1r0, u1r1, u1r2, u1r3, au0, au1, au2, au3, br0, br1);
                }
            }

            // Epilogue: scatter MMA accumulators to union SMEM, run warp-FWHT, scale by svh, apply SwiGLU/GeGLU
            __syncthreads();
            const int c0 = (warp << 5) + (tid_g << 1);
            const int c1 = c0 + 16;
            const int r_lo = groupID;
            const int r_hi = groupID + 8;

            if (r_lo < chunk_tok) {
                sm.epilogue.ep_g[r_lo][c0 + 0] = g0l0; sm.epilogue.ep_g[r_lo][c0 + 1] = g0l1;
                sm.epilogue.ep_g[r_lo][c0 + 8] = g0r0; sm.epilogue.ep_g[r_lo][c0 + 9] = g0r1;
                sm.epilogue.ep_g[r_lo][c1 + 0] = g1l0; sm.epilogue.ep_g[r_lo][c1 + 1] = g1l1;
                sm.epilogue.ep_g[r_lo][c1 + 8] = g1r0; sm.epilogue.ep_g[r_lo][c1 + 9] = g1r1;

                sm.epilogue.ep_u[r_lo][c0 + 0] = u0l0; sm.epilogue.ep_u[r_lo][c0 + 1] = u0l1;
                sm.epilogue.ep_u[r_lo][c0 + 8] = u0r0; sm.epilogue.ep_u[r_lo][c0 + 9] = u0r1;
                sm.epilogue.ep_u[r_lo][c1 + 0] = u1l0; sm.epilogue.ep_u[r_lo][c1 + 1] = u1l1;
                sm.epilogue.ep_u[r_lo][c1 + 8] = u1r0; sm.epilogue.ep_u[r_lo][c1 + 9] = u1r1;
            }
            if (r_hi < chunk_tok) {
                sm.epilogue.ep_g[r_hi][c0 + 0] = g0l2; sm.epilogue.ep_g[r_hi][c0 + 1] = g0l3;
                sm.epilogue.ep_g[r_hi][c0 + 8] = g0r2; sm.epilogue.ep_g[r_hi][c0 + 9] = g0r3;
                sm.epilogue.ep_g[r_hi][c1 + 0] = g1l2; sm.epilogue.ep_g[r_hi][c1 + 1] = g1l3;
                sm.epilogue.ep_g[r_hi][c1 + 8] = g1r2; sm.epilogue.ep_g[r_hi][c1 + 9] = g1r3;

                sm.epilogue.ep_u[r_hi][c0 + 0] = u0l2; sm.epilogue.ep_u[r_hi][c0 + 1] = u0l3;
                sm.epilogue.ep_u[r_hi][c0 + 8] = u0r2; sm.epilogue.ep_u[r_hi][c0 + 9] = u0r3;
                sm.epilogue.ep_u[r_hi][c1 + 0] = u1l2; sm.epilogue.ep_u[r_hi][c1 + 1] = u1l3;
                sm.epilogue.ep_u[r_hi][c1 + 8] = u1r2; sm.epilogue.ep_u[r_hi][c1 + 9] = u1r3;
            }
            __syncthreads();

            const float vg_s0 = exl3_f16_load(svh_g + lane);
            const float vg_s1 = exl3_f16_load(svh_g + lane + 32);
            const float vg_s2 = exl3_f16_load(svh_g + lane + 64);
            const float vg_s3 = exl3_f16_load(svh_g + lane + 96);

            const float vu_s0 = exl3_f16_load(svh_u + lane);
            const float vu_s1 = exl3_f16_load(svh_u + lane + 32);
            const float vu_s2 = exl3_f16_load(svh_u + lane + 64);
            const float vu_s3 = exl3_f16_load(svh_u + lane + 96);

            for (int t = warp; t < chunk_tok; t += 4) {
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
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok;
    (void) x_f32; (void) n_embd; (void) n_ff; (void) act; (void) h_out;
#endif
}

// Decode Kernel 2 (CUDA sm_80+): Down Projection
// Grid: (n_embd / 128, gy), Block: 128 threads (4 warps), SMEM: 8 KiB (union).
template <int BPW_D_X2>
__global__ void __launch_bounds__(128, 4)
exl3_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                 const int32_t* __restrict__ grp_start,
                 const int32_t* __restrict__ n_groups,
                 const int32_t* __restrict__ ent_dst,
                 const float* __restrict__ h_in,
                 int n_embd,
                 int n_ff,
                 float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kSrotStride = 136;
    union SmemUnion {
        struct {
            uint16_t xrot[16][kSrotStride];  // 4352 B
            uint32_t tile[4][64];            // 1024 B
        } kphase;
        float ep[16][128];                   // 8192 B
    };
    __shared__ __align__(16) SmemUnion sm;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int groupID = lane >> 2;
    const int tid_g   = lane & 3;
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

        for (int e_base = e0; e_base < e1; e_base += 16) {
            const int chunk_tok = (e1 - e_base < 16) ? (e1 - e_base) : 16;

            float d0l0 = 0.0f, d0l1 = 0.0f, d0l2 = 0.0f, d0l3 = 0.0f;
            float d0r0 = 0.0f, d0r1 = 0.0f, d0r2 = 0.0f, d0r3 = 0.0f;
            float d1l0 = 0.0f, d1l1 = 0.0f, d1l2 = 0.0f, d1l3 = 0.0f;
            float d1r0 = 0.0f, d1r1 = 0.0f, d1r2 = 0.0f, d1r3 = 0.0f;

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
                const int r_lo = groupID;
                const int r_hi = groupID + 8;

#pragma unroll 1
                for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                    const int kt   = (kc << 3) + kt_loc;
                    const int k_lo = (kt_loc << 4) + (tid_g << 1);
                    const int k_hi = k_lo + 8;

                    const uint32_t a0 = (r_lo < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[r_lo][k_lo]) : 0u;
                    const uint32_t a1 = (r_hi < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[r_hi][k_lo]) : 0u;
                    const uint32_t a2 = (r_lo < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[r_lo][k_hi]) : 0u;
                    const uint32_t a3 = (r_hi < chunk_tok)
                        ? *reinterpret_cast<const uint32_t*>(&sm.kphase.xrot[r_hi][k_hi]) : 0u;

                    // Down N-tile 0
                    const size_t t_idx0 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0);
                    exl3_load_tile_warp<BPW_D_X2>(down_u32 + t_idx0 * static_cast<size_t>(words_d), sm.kphase.tile[warp], lane, bpw_d);
                    uint32_t bl0, bl1, br0, br1;
                    exl3_decode_lane_tile<BPW_D_X2>(sm.kphase.tile[warp], lane, bpw_d, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(d0l0, d0l1, d0l2, d0l3, a0, a1, a2, a3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(d0r0, d0r1, d0r2, d0r3, a0, a1, a2, a3, br0, br1);

                    // Down N-tile 1
                    const size_t t_idx1 = static_cast<size_t>(kt) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt1);
                    exl3_load_tile_warp<BPW_D_X2>(down_u32 + t_idx1 * static_cast<size_t>(words_d), sm.kphase.tile[warp], lane, bpw_d);
                    exl3_decode_lane_tile<BPW_D_X2>(sm.kphase.tile[warp], lane, bpw_d, cb_id, bl0, bl1, br0, br1);
                    exl3_mma_m16n8k16_f32_f16(d1l0, d1l1, d1l2, d1l3, a0, a1, a2, a3, bl0, bl1);
                    exl3_mma_m16n8k16_f32_f16(d1r0, d1r1, d1r2, d1r3, a0, a1, a2, a3, br0, br1);
                }
            }

            __syncthreads();
            const int c0 = (warp << 5) + (tid_g << 1);
            const int c1 = c0 + 16;
            const int r_lo = groupID;
            const int r_hi = groupID + 8;

            if (r_lo < chunk_tok) {
                sm.ep[r_lo][c0 + 0] = d0l0; sm.ep[r_lo][c0 + 1] = d0l1;
                sm.ep[r_lo][c0 + 8] = d0r0; sm.ep[r_lo][c0 + 9] = d0r1;
                sm.ep[r_lo][c1 + 0] = d1l0; sm.ep[r_lo][c1 + 1] = d1l1;
                sm.ep[r_lo][c1 + 8] = d1r0; sm.ep[r_lo][c1 + 9] = d1r1;
            }
            if (r_hi < chunk_tok) {
                sm.ep[r_hi][c0 + 0] = d0l2; sm.ep[r_hi][c0 + 1] = d0l3;
                sm.ep[r_hi][c0 + 8] = d0r2; sm.ep[r_hi][c0 + 9] = d0r3;
                sm.ep[r_hi][c1 + 0] = d1l2; sm.ep[r_hi][c1 + 1] = d1l3;
                sm.ep[r_hi][c1 + 8] = d1r2; sm.ep[r_hi][c1 + 9] = d1r3;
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
#else
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst;
    (void) h_in; (void) n_embd; (void) n_ff; (void) out;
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
    float* h = static_cast<float*>(scratch);

    const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 128), static_cast<unsigned>(gy));
    launch_exl3_gu_swiglu(bpw_g, bpw_u, grid_gu, s,
                          grp_ptr, grp_start, n_groups, ent_tok,
                          x_f32, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), L.act, h);
    exl3_check("exl3_expert_grouped/gu_swiglu");

    const dim3 grid_down(static_cast<unsigned>(L.n_embd / 128), static_cast<unsigned>(gy));
    launch_exl3_down(bpw_d, grid_down, s,
                     grp_ptr, grp_start, n_groups, ent_dst,
                     h, static_cast<int>(L.n_embd), static_cast<int>(L.n_ff), out);
    exl3_check("exl3_expert_grouped/down");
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

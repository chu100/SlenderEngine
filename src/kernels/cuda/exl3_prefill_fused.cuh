// src/kernels/cuda/exl3_prefill_fused.cuh - 0-ULP Fused Direct EXL3 Grouped Prefill:
//   - Portable GPU grouping kernels (CUDA sm_80+ & AMD HIP RDNA2/3/4 Wave32)
//   - CUDA sm_80+ Tensor-Core MMA kernels:
//       * Kernel 1a (exl3_prefill_gu_swiglu_kernel):      BM=32, 256t, 3 CTAs/SM (small-M / opt-out)
//       * Kernel 1b (exl3_prefill_gu_swiglu_bm64_kernel): BM=64, 256t, 2 CTAs/SM (<=128 regs/thr, 33.25 KiB SMEM,
//         2x M-reuse, double-buffered ldmatrix.x4, zero-extra-SMEM in-place cp.async for shared & distinct suh)
//       * Kernel 2  (exl3_prefill_down_kernel):           BM=64, 256t, 3 CTAs/SM, pure cp.async (both fused & LoRA)
//
// Included by src/kernels/cuda/exl3_kernels.cu inside `namespace slender::kernels { namespace { ... } }`
// under `#if !defined(SLENDER_HIP_GFX906)`.
//
// Mathematical equivalence (0-ULP exact FP16-operand / FP32-accumulate TC math):
//   W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh)
//   Y = X @ W = H_128( (H_128(X * suh)) @ W_hat ) * svh
#pragma once

#if !defined(SLENDER_HIP_GFX906)

constexpr int kExl3PfEpStride = 132;  // 128 + 4 float padding -> bank-conflict-free float4 loads
constexpr int kExl3PfMaxCountBlocks = 32;  // SM-only zero-CE grouping partials [<=32][E]

struct Exl3PfTables {
    int32_t* cnt;    // [E]
    int32_t* off;    // [E + 1]
    int32_t* fill;   // [E]
    int32_t* ts;     // [E + 1]
    int2*    tiles;  // [ts[E]]: {expert_idx, row0} (64-row tiles)
};

inline size_t exl3_pf_tiles_at(int n_expert) noexcept {
    return ((static_cast<size_t>(4 * n_expert + 2) * 4u) + 15u) & ~static_cast<size_t>(15u);
}

inline Exl3PfTables exl3_pf_tables(void* scratch, int n_expert) noexcept {
    int32_t* p = static_cast<int32_t*>(scratch);
    return {
        p,
        p + n_expert,
        p + 2 * n_expert + 1,
        p + 3 * n_expert + 1,
        reinterpret_cast<int2*>(static_cast<uint8_t*>(scratch) + exl3_pf_tiles_at(n_expert))
    };
}

// ---------------------------------------------------------------------------
// Self-Contained Zero-CE SM-Only GPU Grouping Kernels (CUDA sm_80+ & AMD HIP)
//   - Zero Copy-Engine ops (no cudaMemsetAsync -> never serializes behind DMA!)
//   - Zero extra kernel launches & 100% safe on uninitialized/dirty scratch:
//     count writes per-block partials[blockIdx.x * E + e] into tb.tiles space,
//     scan sums partials into registers before __syncthreads(), then writes tb.
// ---------------------------------------------------------------------------
__global__ void exl3_pf_count_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ partials) {
    extern __shared__ int32_t hist[];
    for (int e = static_cast<int>(threadIdx.x); e < E; e += static_cast<int>(blockDim.x)) hist[e] = 0;
    __syncthreads();
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int e = ids[i];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    int32_t* dst = partials + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(E);
    for (int e = static_cast<int>(threadIdx.x); e < E; e += static_cast<int>(blockDim.x)) {
        dst[e] = hist[e];
    }
}

__device__ __forceinline__ int exl3_pf_block_excl_sum(int v, int* total, int* sh) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int w    = static_cast<int>(threadIdx.x) >> 5;
    const int nw   = static_cast<int>(blockDim.x) >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
#if defined(__HIPCC__)
        const int y = __shfl_up(x, o, 32);
#else
        const int y = __shfl_up_sync(0xFFFFFFFFu, x, o);
#endif
        if (lane >= o) x += y;
    }
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) {
        int s = (lane < nw) ? sh[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
#if defined(__HIPCC__)
            const int y = __shfl_up(s, o, 32);
#else
            const int y = __shfl_up_sync(0xFFFFFFFFu, s, o);
#endif
            if (lane >= o) s += y;
        }
        sh[lane] = s;
    }
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

__global__ void exl3_pf_scan_kernel(Exl3PfTables tb, int E, int c_blocks) {
    __shared__ int sh[32];
    const int e = static_cast<int>(threadIdx.x);
    int c = 0;
    if (e < E) {
        const int32_t* partials = reinterpret_cast<const int32_t*>(tb.tiles);
        for (int b = 0; b < c_blocks; ++b) {
            c += partials[static_cast<size_t>(b) * static_cast<size_t>(E) + static_cast<size_t>(e)];
        }
    }
    const int nt = (c + kExl3PrefillTileRows - 1) / kExl3PrefillTileRows;
    int rows = 0, tiles = 0;
    const int o  = exl3_pf_block_excl_sum(c, &rows, sh);
    const int to = exl3_pf_block_excl_sum(nt, &tiles, sh);
    // All threads passed __syncthreads() inside exl3_pf_block_excl_sum -> partials in tb.tiles are dead.
    if (e < E) {
        tb.cnt[e]  = c;
        tb.off[e]  = o;
        tb.fill[e] = o;
        tb.ts[e]   = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kExl3PrefillTileRows);
    }
    if (e == 0) {
        tb.off[E] = rows;
        tb.ts[E]  = tiles;
    }
}

__global__ void exl3_pf_bounds_kernel(const int32_t* __restrict__ bounds, Exl3PfTables tb, int E) {
    __shared__ int sh[32];
    const int e  = static_cast<int>(threadIdx.x);
    const int o  = (e < E) ? bounds[e] : 0;
    const int c  = (e < E) ? (bounds[e + 1] - o) : 0;
    const int nt = (c + kExl3PrefillTileRows - 1) / kExl3PrefillTileRows;
    int tiles = 0;
    const int to = exl3_pf_block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.cnt[e]  = c;
        tb.off[e]  = o;
        tb.fill[e] = o + c;
        tb.ts[e]   = to;
        for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kExl3PrefillTileRows);
    }
    if (e == 0) {
        tb.off[E] = bounds[E];
        tb.ts[E]  = tiles;
    }
}

__global__ void exl3_pf_place_kernel(const int32_t* __restrict__ ids,
                                     int64_t n,
                                     int k,
                                     int E,
                                     Exl3PfTables tb,
                                     int32_t* __restrict__ slot,
                                     int32_t* __restrict__ src) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if (static_cast<unsigned>(e) >= static_cast<unsigned>(E)) {
        slot[i] = 0;
        return;
    }
    const int p = atomicAdd(&tb.fill[e], 1);
    slot[i] = p;
    src[p]  = static_cast<int32_t>(i / k);
}

__device__ __forceinline__ float exl3_pf_sat_f16(float v) {
    return isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}

#if !defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Device Helpers: Contiguous 128-pt Normalized FWHT + Swizzled X_rot + MMA
// ---------------------------------------------------------------------------
__device__ __forceinline__ void exl3_pf_warp_fwht_128_contig(
    float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        if (lane & mask) {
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
    v0 *= kExl3HadScale;
    v1 *= kExl3HadScale;
    v2 *= kExl3HadScale;
    v3 *= kExl3HadScale;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// 2-M-tile (BM=32) MMA helper for GU+SwiGLU kernel.
__device__ __forceinline__ void exl3_pf_mma_2m(
    const uint2 (&xrot)[32][32],
    int kt_loc,
    int lane,
    bool two_m,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    float& dl00, float& dl01, float& dl02, float& dl03,
    float& dr00, float& dr01, float& dr02, float& dr03,
    float& dl10, float& dl11, float& dl12, float& dl13,
    float& dr10, float& dr11, float& dr12, float& dr13) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));
    uint32_t a0, a1, a2, a3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    if (two_m) {
        uint32_t b0, b1, b2, b3;
        exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 4096u);
        exl3_mma_m16n8k16_f32_f16(dl00, dl01, dl02, dl03, a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr00, dr01, dr02, dr03, a0, a1, a2, a3, br0, br1);
        exl3_mma_m16n8k16_f32_f16(dl10, dl11, dl12, dl13, b0, b1, b2, b3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr10, dr11, dr12, dr13, b0, b1, b2, b3, br0, br1);
    } else {
        exl3_mma_m16n8k16_f32_f16(dl00, dl01, dl02, dl03, a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr00, dr01, dr02, dr03, a0, a1, a2, a3, br0, br1);
    }
}

__device__ __forceinline__ void exl3_pf_add_h2_to_f32(
    uint32_t h0, uint32_t h1, float& d0, float& d1, float& d2, float& d3) {
    const float2 f01 = exl3_unpack_h2(h0);
    const float2 f23 = exl3_unpack_h2(h1);
    d0 += f01.x;
    d1 += f01.y;
    d2 += f23.x;
    d3 += f23.y;
}

__device__ __forceinline__ void exl3_pf_mma_m16n8k16_f16_acc(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, "
        "{%2, %3, %4, %5}, "
        "{%6, %7}, "
        "{%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
}

__device__ __forceinline__ void exl3_pf_mma_2m_f16(
    const uint2 (&xrot)[32][32],
    int kt_loc,
    int lane,
    bool two_m,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    uint32_t& hl00, uint32_t& hl01, uint32_t& hr00, uint32_t& hr01,
    uint32_t& hl10, uint32_t& hl11, uint32_t& hr10, uint32_t& hr11) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));
    uint32_t a0, a1, a2, a3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    if (two_m) {
        uint32_t b0, b1, b2, b3;
        exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 4096u);
        exl3_pf_mma_m16n8k16_f16_acc(hl00, hl01, a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr00, hr01, a0, a1, a2, a3, br0, br1);
        exl3_pf_mma_m16n8k16_f16_acc(hl10, hl11, b0, b1, b2, b3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr10, hr11, b0, b1, b2, b3, br0, br1);
    } else {
        exl3_pf_mma_m16n8k16_f16_acc(hl00, hl01, a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr00, hr01, a0, a1, a2, a3, br0, br1);
    }
}

template <int BPW_X2, bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_2m_reg(
    const uint2 (&xrot)[32][32],
    const uint32_t* tp,
    uint32_t tile_step,
    int lane,
    bool two_m,
    float& dl00, float& dl01, float& dl02, float& dl03,
    float& dr00, float& dr01, float& dr02, float& dr03,
    float& dl10, float& dl11, float& dl12, float& dl13,
    float& dr10, float& dr11, float& dr12, float& dr13) {

    uint32_t hl00 = 0u, hl01 = 0u, hr00 = 0u, hr01 = 0u;
    uint32_t hl10 = 0u, hl11 = 0u, hr10 = 0u, hr11 = 0u;

    const uint32_t* t_lane = tp + lane;
    Exl3RegTileWord<BPW_X2> w_cur  = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane); t_lane += tile_step;
    Exl3RegTileWord<BPW_X2> w_next = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane); t_lane += tile_step;
#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        uint32_t bl0, bl1, br0, br1;
        exl3_decode_lane_tile_reg<BPW_X2, kExl3CbMul1>(w_cur, lane, kExl3CbMul1, bl0, bl1, br0, br1);
        w_cur = w_next;
        if (kt_loc < 6) {
            w_next = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane);
            t_lane += tile_step;
        }
        if constexpr (F16ACC) {
            exl3_pf_mma_2m_f16(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                               hl00, hl01, hr00, hr01, hl10, hl11, hr10, hr11);
        } else {
            exl3_pf_mma_2m(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                           dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03,
                           dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13);
        }
    }
    if constexpr (F16ACC) {
        exl3_pf_add_h2_to_f32(hl00, hl01, dl00, dl01, dl02, dl03);
        exl3_pf_add_h2_to_f32(hr00, hr01, dr00, dr01, dr02, dr03);
        if (two_m) {
            exl3_pf_add_h2_to_f32(hl10, hl11, dl10, dl11, dl12, dl13);
            exl3_pf_add_h2_to_f32(hr10, hr11, dr10, dr11, dr12, dr13);
        }
    }
}

// Fast specialized EXL3-LA 8-K-tile unit decoder (32/32-lane LDG.E.128, zero dynamic shifts,
// zero SEL, 1 SHFL/tile for BPW_X2 >= 4, 0-ULP bit-exact to v8 for kExl3CbMul1).
template <int BPW_X2, typename EmitFn>
__device__ __forceinline__ void exl3_pf_la_unit_apply(
    const uint32_t* __restrict__ unit_u32,
    int lane,
    EmitFn&& emit) {
    const int prev1 = (lane - 1) & 31;
    if constexpr (BPW_X2 == 3) {
        const int prev2 = (lane - 2) & 31;
        const uint2 v0 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32) + lane);
        const uint32_t w2 = detail_la::la_ldg_cs_u32(unit_u32 + 64 + lane);
        uint32_t r0 = v0.x, r1 = v0.y, r2 = w2;
#pragma unroll 1
        for (int q = 0; q < 8; ++q) {
            uint32_t bl0, bl1, br0, br1;
            detail_la::la_decode_b3_tile<kExl3CbMul1>(r0, prev1, prev2, kExl3CbMul1, bl0, bl1, br0, br1);
            emit(q, bl0, bl1, br0, br1);
            r0 = __funnelshift_r(r0, r1, 12u);
            r1 = __funnelshift_r(r1, r2, 12u);
            r2 >>= 12;
        }
    } else if constexpr (BPW_X2 == 4) {
        const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
        uint32_t w0 = v0.x, w1 = v0.y, w2 = v0.z, w3 = v0.w;
#pragma unroll 1
        for (int q = 0; q < 4; ++q) {
            const uint32_t w = w0;
            w0 = w1; w1 = w2; w2 = w3;
            const uint32_t w_prev = __shfl_sync(0xFFFFFFFFu, w, prev1);
#pragma unroll 1
            for (int sub = 0; sub < 2; ++sub) {
                const uint32_t u = (sub == 0) ? __byte_perm(w, w_prev, 0x5410u) : __byte_perm(w, w_prev, 0x7632u);
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b4_from_u32<kExl3CbMul1>(u, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((q << 1) + sub, bl0, bl1, br0, br1);
            }
        }
    } else if constexpr (BPW_X2 == 5) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                r0 = v0.x; r1 = v0.y; r2 = v0.z;
            } else {
                const uint2 zw = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32) + (lane << 1) + 1);
                const uint32_t w4 = detail_la::la_ldg_cs_u32(unit_u32 + 128 + lane);
                r0 = __byte_perm(zw.x, zw.y, 0x5432u);
                r1 = __byte_perm(zw.y, w4, 0x5432u);
                r2 = w4 >> 16;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b5_tile<kExl3CbMul1>(r0, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __funnelshift_r(r0, r1, 20u);
                r1 = __funnelshift_r(r1, r2, 20u);
                r2 >>= 20;
            }
        }
    } else if constexpr (BPW_X2 == 6) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                r0 = v0.x; r1 = v0.y; r2 = v0.z;
            } else {
                const uint32_t w3 = detail_la::la_ldg_cs_u32(unit_u32 + (lane << 2) + 3);
                const uint2 v1 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32 + 128) + lane);
                r0 = w3; r1 = v1.x; r2 = v1.y;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b6_tile<kExl3CbMul1>(r0, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __byte_perm(r0, r1, 0x6543u);
                r1 = __byte_perm(r1, r2, 0x6543u);
                r2 >>= 24;
            }
        }
    } else if constexpr (BPW_X2 == 7) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2, r3;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                r0 = v0.x; r1 = v0.y; r2 = v0.z; r3 = v0.w;
            } else {
                const uint32_t w3 = detail_la::la_ldg_cs_u32(unit_u32 + (lane << 2) + 3);
                const uint2 v1 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32 + 128) + lane);
                const uint32_t w6 = detail_la::la_ldg_cs_u32(unit_u32 + 192 + lane);
                r0 = __byte_perm(w3, v1.x, 0x5432u);
                r1 = __byte_perm(v1.x, v1.y, 0x5432u);
                r2 = __byte_perm(v1.y, w6, 0x5432u);
                r3 = w6 >> 16;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b7_tile<kExl3CbMul1>(r0, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __funnelshift_r(r0, r1, 28u);
                r1 = __funnelshift_r(r1, r2, 28u);
                r2 = __funnelshift_r(r2, r3, 28u);
                r3 >>= 28;
            }
        }
    } else if constexpr (BPW_X2 == 8) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const uint4 v = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32 + (half << 7)) + lane);
            uint32_t w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                const uint32_t w = w0;
                w0 = w1; w1 = w2; w2 = w3;
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b8_tile<kExl3CbMul1>(w, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
            }
        }
    } else if constexpr (BPW_X2 == 9) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2, r3, r4;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                r0 = v0.x; r1 = v0.y; r2 = v0.z; r3 = v0.w;
                r4 = detail_la::la_ldg_cs_u32(unit_u32 + 128 + (lane << 2));
            } else {
                const uint4 v1 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32 + 128) + lane);
                const uint32_t w8 = detail_la::la_ldg_cs_u32(unit_u32 + 256 + lane);
                r0 = __byte_perm(v1.x, v1.y, 0x5432u);
                r1 = __byte_perm(v1.y, v1.z, 0x5432u);
                r2 = __byte_perm(v1.z, v1.w, 0x5432u);
                r3 = __byte_perm(v1.w, w8, 0x5432u);
                r4 = w8 >> 16;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b9_tile<kExl3CbMul1>(r0, r1, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __funnelshift_r(r1, r2, 4u);
                r1 = __funnelshift_r(r2, r3, 4u);
                r2 = __funnelshift_r(r3, r4, 4u);
                r3 = r4 >> 4;
                r4 = 0u;
            }
        }
    } else if constexpr (BPW_X2 == 10) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2, r3, r4;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                r0 = v0.x; r1 = v0.y; r2 = v0.z; r3 = v0.w;
                r4 = detail_la::la_ldg_cs_u32(unit_u32 + 128 + (lane << 2));
            } else {
                const uint4 v1 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32 + 128) + lane);
                const uint2 v2 = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32 + 256) + lane);
                r0 = v1.y; r1 = v1.z; r2 = v1.w; r3 = v2.x; r4 = v2.y;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b10_tile<kExl3CbMul1>(r0, r1, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __byte_perm(r1, r2, 0x4321u);
                r1 = __byte_perm(r2, r3, 0x4321u);
                r2 = __byte_perm(r3, r4, 0x4321u);
                r3 = r4 >> 8;
            }
        }
    } else if constexpr (BPW_X2 == 12) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            uint32_t r0, r1, r2, r3, r4, r5;
            if (half == 0) {
                const uint4 v0 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32) + lane);
                const uint2 v1_lo = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32 + 128) + (lane << 1));
                r0 = v0.x; r1 = v0.y; r2 = v0.z; r3 = v0.w; r4 = v1_lo.x; r5 = v1_lo.y;
            } else {
                const uint2 v1_hi = detail_la::la_ldg_cs_v2(reinterpret_cast<const uint2*>(unit_u32 + 128) + (lane << 1) + 1);
                const uint4 v2 = detail_la::la_ldg_cs_v4(reinterpret_cast<const uint4*>(unit_u32 + 256) + lane);
                r0 = v1_hi.x; r1 = v1_hi.y; r2 = v2.x; r3 = v2.y; r4 = v2.z; r5 = v2.w;
            }
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                uint32_t bl0, bl1, br0, br1;
                detail_la::la_decode_b12_tile<kExl3CbMul1>(r0, r1, prev1, kExl3CbMul1, bl0, bl1, br0, br1);
                emit((half << 2) + q, bl0, bl1, br0, br1);
                r0 = __byte_perm(r1, r2, 0x5432u);
                r1 = __byte_perm(r2, r3, 0x5432u);
                r2 = __byte_perm(r3, r4, 0x5432u);
                r3 = __byte_perm(r4, r5, 0x5432u);
                r4 = r5 >> 16;
                r5 = 0u;
            }
        }
    }
}

template <int BPW_X2, bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_2m_la_spec(
    const uint2 (&xrot)[32][32],
    const uint32_t* unit_u32,
    int lane,
    bool two_m,
    float& dl00, float& dl01, float& dl02, float& dl03,
    float& dr00, float& dr01, float& dr02, float& dr03,
    float& dl10, float& dl11, float& dl12, float& dl13,
    float& dr10, float& dr11, float& dr12, float& dr13) {
    uint32_t hl00 = 0u, hl01 = 0u, hr00 = 0u, hr01 = 0u;
    uint32_t hl10 = 0u, hl11 = 0u, hr10 = 0u, hr11 = 0u;
    exl3_pf_la_unit_apply<BPW_X2>(unit_u32, lane, [&](int kt_loc, uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1) {
        if constexpr (F16ACC) {
            exl3_pf_mma_2m_f16(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                               hl00, hl01, hr00, hr01, hl10, hl11, hr10, hr11);
        } else {
            exl3_pf_mma_2m(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                           dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03,
                           dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13);
        }
    });
    if constexpr (F16ACC) {
        exl3_pf_add_h2_to_f32(hl00, hl01, dl00, dl01, dl02, dl03);
        exl3_pf_add_h2_to_f32(hr00, hr01, dr00, dr01, dr02, dr03);
        if (two_m) {
            exl3_pf_add_h2_to_f32(hl10, hl11, dl10, dl11, dl12, dl13);
            exl3_pf_add_h2_to_f32(hr10, hr11, dr10, dr11, dr12, dr13);
        }
    }
}

template <bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_2m_la(
    const uint2 (&xrot)[32][32],
    const uint32_t* unit_u32,
    int bpw,
    uint8_t cb_id,
    int lane,
    bool two_m,
    float& dl00, float& dl01, float& dl02, float& dl03,
    float& dr00, float& dr01, float& dr02, float& dr03,
    float& dl10, float& dl11, float& dl12, float& dl13,
    float& dr10, float& dr11, float& dr12, float& dr13) {
    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3: exl3_pf_kchunk_mma_2m_la_spec<3, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 4: exl3_pf_kchunk_mma_2m_la_spec<4, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 5: exl3_pf_kchunk_mma_2m_la_spec<5, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 6: exl3_pf_kchunk_mma_2m_la_spec<6, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 7: exl3_pf_kchunk_mma_2m_la_spec<7, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 8: exl3_pf_kchunk_mma_2m_la_spec<8, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 9: exl3_pf_kchunk_mma_2m_la_spec<9, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 10: exl3_pf_kchunk_mma_2m_la_spec<10, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 12: exl3_pf_kchunk_mma_2m_la_spec<12, F16ACC>(xrot, unit_u32, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            default: break;
        }
    }
    uint32_t hl00 = 0u, hl01 = 0u, hr00 = 0u, hr01 = 0u;
    uint32_t hl10 = 0u, hl11 = 0u, hr10 = 0u, hr11 = 0u;
#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        uint32_t bl0, bl1, br0, br1;
        detail_la::la_load_decode_tile_generic(unit_u32, kt_loc, lane, bpw, cb_id, bl0, bl1, br0, br1);
        if constexpr (F16ACC) {
            exl3_pf_mma_2m_f16(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                               hl00, hl01, hr00, hr01, hl10, hl11, hr10, hr11);
        } else {
            exl3_pf_mma_2m(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                           dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03,
                           dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13);
        }
    }
    if constexpr (F16ACC) {
        exl3_pf_add_h2_to_f32(hl00, hl01, dl00, dl01, dl02, dl03);
        exl3_pf_add_h2_to_f32(hr00, hr01, dr00, dr01, dr02, dr03);
        if (two_m) {
            exl3_pf_add_h2_to_f32(hl10, hl11, dl10, dl11, dl12, dl13);
            exl3_pf_add_h2_to_f32(hr10, hr11, dr10, dr11, dr12, dr13);
        }
    }
}

// Decode + MMA over 8 k-tiles (128 K) for 1 projection on BM=32 rows.
// When F16ACC == true, accumulates each 128-K Hadamard block in FP16 (2x TC throughput on Ada/Blackwell)
// and immediately widens to FP32 across K-blocks.
template <bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_2m_dispatch(
    const uint2 (&xrot)[32][32],
    const uint32_t* tp,
    uint32_t tile_step,
    int bpw,
    uint8_t cb_id,
    int lane,
    bool two_m,
    float& dl00, float& dl01, float& dl02, float& dl03,
    float& dr00, float& dr01, float& dr02, float& dr03,
    float& dl10, float& dl11, float& dl12, float& dl13,
    float& dr10, float& dr11, float& dr12, float& dr13) {

    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3: exl3_pf_kchunk_mma_2m_reg<3, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 4: exl3_pf_kchunk_mma_2m_reg<4, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 5: exl3_pf_kchunk_mma_2m_reg<5, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 6: exl3_pf_kchunk_mma_2m_reg<6, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 7: exl3_pf_kchunk_mma_2m_reg<7, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 8: exl3_pf_kchunk_mma_2m_reg<8, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 9: exl3_pf_kchunk_mma_2m_reg<9, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 10: exl3_pf_kchunk_mma_2m_reg<10, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            case 12: exl3_pf_kchunk_mma_2m_reg<12, F16ACC>(xrot, tp, tile_step, lane, two_m, dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03, dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13); return;
            default: break;
        }
    }

    uint32_t hl00 = 0u, hl01 = 0u, hr00 = 0u, hr01 = 0u;
    uint32_t hl10 = 0u, hl11 = 0u, hr10 = 0u, hr11 = 0u;

#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        uint32_t bl0, bl1, br0, br1;
        exl3_load_decode_tile_generic_reg(tp + static_cast<size_t>(kt_loc) * static_cast<size_t>(tile_step),
                                          lane, bpw, cb_id, bl0, bl1, br0, br1);
        if constexpr (F16ACC) {
            exl3_pf_mma_2m_f16(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                               hl00, hl01, hr00, hr01, hl10, hl11, hr10, hr11);
        } else {
            exl3_pf_mma_2m(xrot, kt_loc, lane, two_m, bl0, bl1, br0, br1,
                           dl00, dl01, dl02, dl03, dr00, dr01, dr02, dr03,
                           dl10, dl11, dl12, dl13, dr10, dr11, dr12, dr13);
        }
    }
    if constexpr (F16ACC) {
        exl3_pf_add_h2_to_f32(hl00, hl01, dl00, dl01, dl02, dl03);
        exl3_pf_add_h2_to_f32(hr00, hr01, dr00, dr01, dr02, dr03);
        if (two_m) {
            exl3_pf_add_h2_to_f32(hl10, hl11, dl10, dl11, dl12, dl13);
            exl3_pf_add_h2_to_f32(hr10, hr11, dr10, dr11, dr12, dr13);
        }
    }
}

// Full-tile (BM=64) pipelined 4-M-tile MMA for Down kernel: double-buffers ldmatrix (a0..a3 / b0..b3).
__device__ __forceinline__ void exl3_pf_mma_4m_full64(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    int kt_loc,
    int lane,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));
    uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t b0, b1, b2, b3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 4096u);
    exl3_mma_m16n8k16_f32_f16(dl0[0], dl1[0], dl2[0], dl3[0], a0, a1, a2, a3, bl0, bl1);
    exl3_mma_m16n8k16_f32_f16(dr0[0], dr1[0], dr2[0], dr3[0], a0, a1, a2, a3, br0, br1);
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 8192u);
    exl3_mma_m16n8k16_f32_f16(dl0[1], dl1[1], dl2[1], dl3[1], b0, b1, b2, b3, bl0, bl1);
    exl3_mma_m16n8k16_f32_f16(dr0[1], dr1[1], dr2[1], dr3[1], b0, b1, b2, b3, br0, br1);
    exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 12288u);
    exl3_mma_m16n8k16_f32_f16(dl0[2], dl1[2], dl2[2], dl3[2], a0, a1, a2, a3, bl0, bl1);
    exl3_mma_m16n8k16_f32_f16(dr0[2], dr1[2], dr2[2], dr3[2], a0, a1, a2, a3, br0, br1);
    exl3_mma_m16n8k16_f32_f16(dl0[3], dl1[3], dl2[3], dl3[3], b0, b1, b2, b3, bl0, bl1);
    exl3_mma_m16n8k16_f32_f16(dr0[3], dr1[3], dr2[3], dr3[3], b0, b1, b2, b3, br0, br1);
#else
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + static_cast<uint32_t>(m) * 4096u);
        exl3_mma_m16n8k16_f32_f16(dl0[m], dl1[m], dl2[m], dl3[m], a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr0[m], dr1[m], dr2[m], dr3[m], a0, a1, a2, a3, br0, br1);
    }
#endif
}

__device__ __forceinline__ void exl3_pf_mma_4m_tail(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    int kt_loc,
    int lane,
    int chunk_tok,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));

    uint32_t a0, a1, a2, a3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    exl3_mma_m16n8k16_f32_f16(dl0[0], dl1[0], dl2[0], dl3[0], a0, a1, a2, a3, bl0, bl1);
    exl3_mma_m16n8k16_f32_f16(dr0[0], dr1[0], dr2[0], dr3[0], a0, a1, a2, a3, br0, br1);

    if (chunk_tok > 16) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 4096u);
        exl3_mma_m16n8k16_f32_f16(dl0[1], dl1[1], dl2[1], dl3[1], a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr0[1], dr1[1], dr2[1], dr3[1], a0, a1, a2, a3, br0, br1);
    }
    if (chunk_tok > 32) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 8192u);
        exl3_mma_m16n8k16_f32_f16(dl0[2], dl1[2], dl2[2], dl3[2], a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr0[2], dr1[2], dr2[2], dr3[2], a0, a1, a2, a3, br0, br1);
    }
    if (chunk_tok > 48) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 12288u);
        exl3_mma_m16n8k16_f32_f16(dl0[3], dl1[3], dl2[3], dl3[3], a0, a1, a2, a3, bl0, bl1);
        exl3_mma_m16n8k16_f32_f16(dr0[3], dr1[3], dr2[3], dr3[3], a0, a1, a2, a3, br0, br1);
    }
}

__device__ __forceinline__ void exl3_pf_mma_4m_full64_f16(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    int kt_loc,
    int lane,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    uint32_t (&hl0)[4], uint32_t (&hl1)[4],
    uint32_t (&hr0)[4], uint32_t (&hr1)[4]) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));

    uint32_t a0, a1, a2, a3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t b0, b1, b2, b3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 4096u);
    exl3_pf_mma_m16n8k16_f16_acc(hl0[0], hl1[0], a0, a1, a2, a3, bl0, bl1);
    exl3_pf_mma_m16n8k16_f16_acc(hr0[0], hr1[0], a0, a1, a2, a3, br0, br1);
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 8192u);
    exl3_pf_mma_m16n8k16_f16_acc(hl0[1], hl1[1], b0, b1, b2, b3, bl0, bl1);
    exl3_pf_mma_m16n8k16_f16_acc(hr0[1], hr1[1], b0, b1, b2, b3, br0, br1);
    exl3_ldmatrix_x4(b0, b1, b2, b3, base_addr + 12288u);
    exl3_pf_mma_m16n8k16_f16_acc(hl0[2], hl1[2], a0, a1, a2, a3, bl0, bl1);
    exl3_pf_mma_m16n8k16_f16_acc(hr0[2], hr1[2], a0, a1, a2, a3, br0, br1);
    exl3_pf_mma_m16n8k16_f16_acc(hl0[3], hl1[3], b0, b1, b2, b3, bl0, bl1);
    exl3_pf_mma_m16n8k16_f16_acc(hr0[3], hr1[3], b0, b1, b2, b3, br0, br1);
#else
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + static_cast<uint32_t>(m) * 4096u);
        exl3_pf_mma_m16n8k16_f16_acc(hl0[m], hl1[m], a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr0[m], hr1[m], a0, a1, a2, a3, br0, br1);
    }
#endif
}

__device__ __forceinline__ void exl3_pf_mma_4m_tail_f16(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    int kt_loc,
    int lane,
    int chunk_tok,
    uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
    uint32_t (&hl0)[4], uint32_t (&hl1)[4],
    uint32_t (&hr0)[4], uint32_t (&hr1)[4]) {
    const int r_in_m = lane & 15;
    const int c16_swiz = ((kt_loc << 1) | (lane >> 4)) ^ (r_in_m & 7);
    const uint32_t base_addr = static_cast<uint32_t>(
        __cvta_generic_to_shared(&xrot[r_in_m][c16_swiz << 1]));

    uint32_t a0, a1, a2, a3;
    exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr);
    exl3_pf_mma_m16n8k16_f16_acc(hl0[0], hl1[0], a0, a1, a2, a3, bl0, bl1);
    exl3_pf_mma_m16n8k16_f16_acc(hr0[0], hr1[0], a0, a1, a2, a3, br0, br1);

    if (chunk_tok > 16) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 4096u);
        exl3_pf_mma_m16n8k16_f16_acc(hl0[1], hl1[1], a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr0[1], hr1[1], a0, a1, a2, a3, br0, br1);
    }
    if (chunk_tok > 32) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 8192u);
        exl3_pf_mma_m16n8k16_f16_acc(hl0[2], hl1[2], a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr0[2], hr1[2], a0, a1, a2, a3, br0, br1);
    }
    if (chunk_tok > 48) {
        exl3_ldmatrix_x4(a0, a1, a2, a3, base_addr + 12288u);
        exl3_pf_mma_m16n8k16_f16_acc(hl0[3], hl1[3], a0, a1, a2, a3, bl0, bl1);
        exl3_pf_mma_m16n8k16_f16_acc(hr0[3], hr1[3], a0, a1, a2, a3, br0, br1);
    }
}

template <int BPW_X2, bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_4m_reg(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    const uint32_t*& tp,
    uint32_t tile_step,
    int lane,
    int chunk_tok,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {

    uint32_t hl0[4] = {0u, 0u, 0u, 0u};
    uint32_t hl1[4] = {0u, 0u, 0u, 0u};
    uint32_t hr0[4] = {0u, 0u, 0u, 0u};
    uint32_t hr1[4] = {0u, 0u, 0u, 0u};

    const bool full64 = (chunk_tok == kExl3PrefillTileRows);
    const uint32_t* t_lane = tp + lane;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    if constexpr (F16ACC) {
#pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            const Exl3RegTileWord<BPW_X2> w_cur = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane);
            t_lane += tile_step;
            uint32_t bl0, bl1, br0, br1;
            exl3_decode_lane_tile_reg<BPW_X2, kExl3CbMul1>(w_cur, lane, kExl3CbMul1, bl0, bl1, br0, br1);
            if (full64) {
                exl3_pf_mma_4m_full64_f16(xrot, kt_loc, lane, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_tail_f16(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            }
        }
    } else
#endif
    {
        Exl3RegTileWord<BPW_X2> w_cur  = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane); t_lane += tile_step;
        Exl3RegTileWord<BPW_X2> w_next = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane); t_lane += tile_step;
#pragma unroll 1
        for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
            uint32_t bl0, bl1, br0, br1;
            exl3_decode_lane_tile_reg<BPW_X2, kExl3CbMul1>(w_cur, lane, kExl3CbMul1, bl0, bl1, br0, br1);
            w_cur = w_next;
            if (kt_loc < 6) {
                w_next = exl3_load_tile_reg_lane<BPW_X2>(t_lane, lane);
                t_lane += tile_step;
            }
            if (full64) {
                if constexpr (F16ACC) {
                    exl3_pf_mma_4m_full64_f16(xrot, kt_loc, lane, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
                } else {
                    exl3_pf_mma_4m_full64(xrot, kt_loc, lane, bl0, bl1, br0, br1,
                                          dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                }
            } else {
                if constexpr (F16ACC) {
                    exl3_pf_mma_4m_tail_f16(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
                } else {
                    exl3_pf_mma_4m_tail(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1,
                                        dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                }
            }
        }
    }
    if constexpr (F16ACC) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            exl3_pf_add_h2_to_f32(hl0[m], hl1[m], dl0[m], dl1[m], dl2[m], dl3[m]);
            exl3_pf_add_h2_to_f32(hr0[m], hr1[m], dr0[m], dr1[m], dr2[m], dr3[m]);
        }
    }
    tp += static_cast<size_t>(tile_step) * 8u;
}

template <bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_dispatch(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    const uint32_t*& tp,
    uint32_t tile_step,
    int bpw,
    uint8_t cb_id,
    int lane,
    int chunk_tok,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {

    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3: exl3_pf_kchunk_mma_4m_reg<3, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 4: exl3_pf_kchunk_mma_4m_reg<4, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 5: exl3_pf_kchunk_mma_4m_reg<5, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 6: exl3_pf_kchunk_mma_4m_reg<6, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 7: exl3_pf_kchunk_mma_4m_reg<7, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 8: exl3_pf_kchunk_mma_4m_reg<8, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 9: exl3_pf_kchunk_mma_4m_reg<9, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 10: exl3_pf_kchunk_mma_4m_reg<10, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 12: exl3_pf_kchunk_mma_4m_reg<12, F16ACC>(xrot, tp, tile_step, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            default: break;
        }
    }

    uint32_t hl0[4] = {0u, 0u, 0u, 0u};
    uint32_t hl1[4] = {0u, 0u, 0u, 0u};
    uint32_t hr0[4] = {0u, 0u, 0u, 0u};
    uint32_t hr1[4] = {0u, 0u, 0u, 0u};

#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        uint32_t bl0, bl1, br0, br1;
        exl3_load_decode_tile_generic_reg(tp + static_cast<size_t>(kt_loc) * static_cast<size_t>(tile_step),
                                          lane, bpw, cb_id, bl0, bl1, br0, br1);
        if (chunk_tok == kExl3PrefillTileRows) {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_full64_f16(xrot, kt_loc, lane, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_full64(xrot, kt_loc, lane, bl0, bl1, br0, br1,
                                      dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        } else {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_tail_f16(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_tail(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1,
                                    dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        }
    }
    if constexpr (F16ACC) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            exl3_pf_add_h2_to_f32(hl0[m], hl1[m], dl0[m], dl1[m], dl2[m], dl3[m]);
            exl3_pf_add_h2_to_f32(hr0[m], hr1[m], dr0[m], dr1[m], dr2[m], dr3[m]);
        }
    }
    tp += static_cast<size_t>(tile_step) * 8u;
}

template <int BPW_X2, bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_4m_la_spec(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    const uint32_t* unit_u32,
    int lane,
    int chunk_tok,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {
    uint32_t hl0[4] = {0u, 0u, 0u, 0u};
    uint32_t hl1[4] = {0u, 0u, 0u, 0u};
    uint32_t hr0[4] = {0u, 0u, 0u, 0u};
    uint32_t hr1[4] = {0u, 0u, 0u, 0u};
    const bool full64 = (chunk_tok == kExl3PrefillTileRows);
    exl3_pf_la_unit_apply<BPW_X2>(unit_u32, lane, [&](int kt_loc, uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1) {
        if (full64) {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_full64_f16(xrot, kt_loc, lane, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_full64(xrot, kt_loc, lane, bl0, bl1, br0, br1,
                                      dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        } else {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_tail_f16(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_tail(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1,
                                    dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        }
    });
    if constexpr (F16ACC) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            exl3_pf_add_h2_to_f32(hl0[m], hl1[m], dl0[m], dl1[m], dl2[m], dl3[m]);
            exl3_pf_add_h2_to_f32(hr0[m], hr1[m], dr0[m], dr1[m], dr2[m], dr3[m]);
        }
    }
}

template <bool F16ACC>
__device__ __forceinline__ void exl3_pf_kchunk_mma_4m_la(
    const uint2 (&xrot)[kExl3PrefillTileRows][32],
    const uint32_t* unit_u32,
    int bpw,
    uint8_t cb_id,
    int lane,
    int chunk_tok,
    float (&dl0)[4], float (&dl1)[4], float (&dl2)[4], float (&dl3)[4],
    float (&dr0)[4], float (&dr1)[4], float (&dr2)[4], float (&dr3)[4]) {
    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3: exl3_pf_kchunk_mma_4m_la_spec<3, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 4: exl3_pf_kchunk_mma_4m_la_spec<4, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 5: exl3_pf_kchunk_mma_4m_la_spec<5, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 6: exl3_pf_kchunk_mma_4m_la_spec<6, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 7: exl3_pf_kchunk_mma_4m_la_spec<7, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 8: exl3_pf_kchunk_mma_4m_la_spec<8, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 9: exl3_pf_kchunk_mma_4m_la_spec<9, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 10: exl3_pf_kchunk_mma_4m_la_spec<10, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            case 12: exl3_pf_kchunk_mma_4m_la_spec<12, F16ACC>(xrot, unit_u32, lane, chunk_tok, dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3); return;
            default: break;
        }
    }
    uint32_t hl0[4] = {0u, 0u, 0u, 0u};
    uint32_t hl1[4] = {0u, 0u, 0u, 0u};
    uint32_t hr0[4] = {0u, 0u, 0u, 0u};
    uint32_t hr1[4] = {0u, 0u, 0u, 0u};
    const bool full64 = (chunk_tok == kExl3PrefillTileRows);
#pragma unroll 1
    for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
        uint32_t bl0, bl1, br0, br1;
        detail_la::la_load_decode_tile_generic(unit_u32, kt_loc, lane, bpw, cb_id, bl0, bl1, br0, br1);
        if (full64) {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_full64_f16(xrot, kt_loc, lane, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_full64(xrot, kt_loc, lane, bl0, bl1, br0, br1,
                                      dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        } else {
            if constexpr (F16ACC) {
                exl3_pf_mma_4m_tail_f16(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1, hl0, hl1, hr0, hr1);
            } else {
                exl3_pf_mma_4m_tail(xrot, kt_loc, lane, chunk_tok, bl0, bl1, br0, br1,
                                    dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
            }
        }
    }
    if constexpr (F16ACC) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            exl3_pf_add_h2_to_f32(hl0[m], hl1[m], dl0[m], dl1[m], dl2[m], dl3[m]);
            exl3_pf_add_h2_to_f32(hr0[m], hr1[m], dr0[m], dr1[m], dr2[m], dr3[m]);
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---------------------------------------------------------------------------
// Kernel 1: Fused Grouped EXL3 Gate + Up + SwiGLU/GeGLU -> FP16 H
//   256 threads (8 warps), BM = 32 rows/CTA, exact 32.0 KiB SMEM -> 2-3 CTAs/SM!
//   Double-buffered xrot[2][2][32][32] = 1 __syncthreads()/kc EVEN when suh_g != suh_u!
// ---------------------------------------------------------------------------
template <bool F16ACC, bool FUSE_DOWN_ROT = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(256, F16ACC ? 2 : 3)
#else
__global__ void __launch_bounds__(256, 2)
#endif
exl3_prefill_gu_swiglu_kernel(Exl3PrefillBatch b,
                              Exl3PfTables tb,
                              const uint16_t* __restrict__ x_f16,
                              const int32_t* __restrict__ src,
                              int n_embd,
                              int n_ff,
                              int act,
                              uint16_t* __restrict__ h_f16_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union SmemGU32 {
        // [buf 0..1][proj 0..1][row 0..31][uint2 0..31] = exact 32,768 B (32.0 KiB)!
        uint2 xrot[2][2][32][32];
        // Epilogue: 16 rows/pass x 2 projections (Gate + Up) = 16,896 B (16.5 KiB)
        float ep[2][16][kExl3PfEpStride];
    };
    __shared__ __align__(16) SmemGU32 sm;
    __shared__ int32_t s_tok[32];  // 128 B -> total SMEM 32,896 B (still 3 CTAs/SM on 100 KiB!)

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_ff >> 7;
    // Each 64-row tile from tb.tiles splits into 2 sub-tiles of 32 rows (sub = 0, 1).
    const int n_sub_per_tile = n_nb << 1;
    const int total_items = (t1 - t0) * n_sub_per_tile;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7 (16 cols/warp -> 128 cols)
    const int lane    = tid & 31;
    const int groupID = lane >> 2;      // 0..7
    const int tid_g   = lane & 3;       // 0..3
    const int k0      = lane << 2;      // 0, 4, 8, ..., 124
    const int n_tiles = n_ff >> 4;
    const int n_kc    = n_embd >> 7;
    const int c0      = (warp << 4) + (tid_g << 1);

    for (int item = static_cast<int>(blockIdx.x); item < total_items; item += static_cast<int>(gridDim.x)) {
        const int tile_idx = t0 + item / n_sub_per_tile;
        const int rem_item = item % n_sub_per_tile;
        const int sub      = rem_item / n_nb;  // 0 (rows 0..31) or 1 (rows 32..63)
        const int n_blk    = rem_item % n_nb;
        const int2 tile    = tb.tiles[tile_idx];
        const int e        = tile.x;
        const int row0     = tile.y + (sub << 5);
        const int e_end    = tb.off[e + 1];
        if (row0 >= e_end) continue;

        const uint8_t* blob = b.blob[e - b.e0];
        if (blob == nullptr) continue;

        const int rem = e_end - row0;
        const int chunk_tok = (rem < 32) ? rem : 32;
        const bool two_m = (chunk_tok > 16);

        if (tid < chunk_tok) {
            s_tok[tid] = (src != nullptr) ? src[row0 + tid] : (row0 + tid);
        }
        if (chunk_tok < 32) {
            const int r_pad_end = two_m ? 32 : 16;
            for (int r = chunk_tok + warp; r < r_pad_end; r += 8) {
                sm.xrot[0][0][r][lane] = make_uint2(0u, 0u);
                sm.xrot[0][1][r][lane] = make_uint2(0u, 0u);
                sm.xrot[1][0][r][lane] = make_uint2(0u, 0u);
                sm.xrot[1][1][r][lane] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const bool shared_suh = (hdr->flags & kExl3FlagSharedGuSuh) != 0u;
        const bool is_la      = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int n_base      = n_blk << 7;
        const int nt          = (n_blk << 3) + warp;

        // 32 float accumulators/thread: 16 Gate (2 M-tiles) + 16 Up (2 M-tiles)
        float gl00 = 0.0f, gl01 = 0.0f, gl02 = 0.0f, gl03 = 0.0f;
        float gr00 = 0.0f, gr01 = 0.0f, gr02 = 0.0f, gr03 = 0.0f;
        float gl10 = 0.0f, gl11 = 0.0f, gl12 = 0.0f, gl13 = 0.0f;
        float gr10 = 0.0f, gr11 = 0.0f, gr12 = 0.0f, gr13 = 0.0f;
        float ul00 = 0.0f, ul01 = 0.0f, ul02 = 0.0f, ul03 = 0.0f;
        float ur00 = 0.0f, ur01 = 0.0f, ur02 = 0.0f, ur03 = 0.0f;
        float ul10 = 0.0f, ul11 = 0.0f, ul12 = 0.0f, ul13 = 0.0f;
        float ur10 = 0.0f, ur11 = 0.0f, ur12 = 0.0f, ur13 = 0.0f;

        auto load_xrot32 = [&](int kc, int buf) {
            const int k_off = kc << 7;
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
            const uint2 sg_u2 = __ldg(reinterpret_cast<const uint2*>(suh_g + k_off + k0));
            const float2 sfg01 = exl3_unpack_h2(sg_u2.x);
            const float2 sfg23 = exl3_unpack_h2(sg_u2.y);
            float2 sfu01 = sfg01, sfu23 = sfg23;
            if (!shared_suh) {
                const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[1]);
                const uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(suh_u + k_off + k0));
                sfu01 = exl3_unpack_h2(su_u2.x);
                sfu23 = exl3_unpack_h2(su_u2.y);
            }
            const int sw_col = lane ^ ((warp & 7) << 1);
            const uint16_t* xbase = x_f16 + k_off + k0;
            uint2 x_cur = (warp < chunk_tok)
                ? __ldg(reinterpret_cast<const uint2*>(xbase + static_cast<size_t>(s_tok[warp]) * static_cast<size_t>(n_embd)))
                : make_uint2(0u, 0u);
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const int r = warp + (ri << 3);
                if (r >= chunk_tok) break;
                const int r_nxt = r + 8;
                uint2 x_nxt = make_uint2(0u, 0u);
                if (ri < 3 && r_nxt < chunk_tok) {
                    x_nxt = __ldg(reinterpret_cast<const uint2*>(
                        xbase + static_cast<size_t>(s_tok[r_nxt]) * static_cast<size_t>(n_embd)));
                }
                const float2 xf01 = exl3_unpack_h2(x_cur.x);
                const float2 xf23 = exl3_unpack_h2(x_cur.y);
                {
                    float v0 = xf01.x * sfg01.x, v1 = xf01.y * sfg01.y;
                    float v2 = xf23.x * sfg23.x, v3 = xf23.y * sfg23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[buf][0][r][sw_col] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
                if (!shared_suh) {
                    float v0 = xf01.x * sfu01.x, v1 = xf01.y * sfu01.y;
                    float v2 = xf23.x * sfu23.x, v3 = xf23.y * sfu23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[buf][1][r][sw_col] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
                x_cur = x_nxt;
            }
        };

        // Double-buffered for BOTH shared_suh AND distinct_suh: ONLY 1 __syncthreads() per 128-K chunk!
        const int bpw_g = static_cast<int>(hdr->bpw_x2[0]);
        const int bpw_u = static_cast<int>(hdr->bpw_x2[1]);
        const uint32_t* gate_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->gate_off);
        const uint32_t* up_u32   = reinterpret_cast<const uint32_t*>(blob + hdr->up_off);

        load_xrot32(0, 0);
        __syncthreads();
        const int u_plane = shared_suh ? 0 : 1;
#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            const int cur = kc & 1;
            if (is_la) {
                const uint32_t* unit_g = gate_u32 + exl3_la_unit_u32_offset(n_blk, kc, warp, n_kc, bpw_g);
                exl3_pf_kchunk_mma_2m_la<F16ACC>(sm.xrot[cur][0], unit_g, bpw_g, cb_id, lane, two_m,
                                                 gl00, gl01, gl02, gl03, gr00, gr01, gr02, gr03,
                                                 gl10, gl11, gl12, gl13, gr10, gr11, gr12, gr13);
                const uint32_t* unit_u = up_u32 + exl3_la_unit_u32_offset(n_blk, kc, warp, n_kc, bpw_u);
                exl3_pf_kchunk_mma_2m_la<F16ACC>(sm.xrot[cur][u_plane], unit_u, bpw_u, cb_id, lane, two_m,
                                                 ul00, ul01, ul02, ul03, ur00, ur01, ur02, ur03,
                                                 ul10, ul11, ul12, ul13, ur10, ur11, ur12, ur13);
            } else {
                const uint32_t words_g = static_cast<uint32_t>(4 * bpw_g);
                const uint32_t step_g  = static_cast<uint32_t>(n_tiles) * words_g;
                const uint32_t* tp_g = gate_u32 +
                    (static_cast<size_t>(kc << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
                    static_cast<size_t>(words_g);
                exl3_pf_kchunk_mma_2m_dispatch<F16ACC>(sm.xrot[cur][0], tp_g, step_g, bpw_g, cb_id, lane, two_m,
                                                       gl00, gl01, gl02, gl03, gr00, gr01, gr02, gr03,
                                                       gl10, gl11, gl12, gl13, gr10, gr11, gr12, gr13);
                const uint32_t words_u = static_cast<uint32_t>(4 * bpw_u);
                const uint32_t step_u  = static_cast<uint32_t>(n_tiles) * words_u;
                const uint32_t* tp_u = up_u32 +
                    (static_cast<size_t>(kc << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt)) *
                    static_cast<size_t>(words_u);
                exl3_pf_kchunk_mma_2m_dispatch<F16ACC>(sm.xrot[cur][u_plane], tp_u, step_u, bpw_u, cb_id, lane, two_m,
                                                       ul00, ul01, ul02, ul03, ur00, ur01, ur02, ur03,
                                                       ul10, ul11, ul12, ul13, ur10, ur11, ur12, ur13);
            }
            if (kc + 1 < n_kc) {
                load_xrot32(kc + 1, cur ^ 1);
            }
            __syncthreads();
        }

        // Fused Epilogue: 2 passes of 16 rows (H_128 + svh_g / svh_u + SwiGLU/GeGLU [+ optional 0-ULP suh_d + H_128])
        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_base;
        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_base;
        const uint2 svg_u2 = __ldg(reinterpret_cast<const uint2*>(svh_g + k0));
        const uint2 svu_u2 = __ldg(reinterpret_cast<const uint2*>(svh_u + k0));
        const float2 svg01 = exl3_unpack_h2(svg_u2.x);
        const float2 svg23 = exl3_unpack_h2(svg_u2.y);
        const float2 svu01 = exl3_unpack_h2(svu_u2.x);
        const float2 svu23 = exl3_unpack_h2(svu_u2.y);
        float2 sfd01 = make_float2(0.0f, 0.0f);
        float2 sfd23 = make_float2(0.0f, 0.0f);
        if constexpr (FUSE_DOWN_ROT) {
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + n_base;
            const uint2 sd_u2 = __ldg(reinterpret_cast<const uint2*>(suh_d + k0));
            sfd01 = exl3_unpack_h2(sd_u2.x);
            sfd23 = exl3_unpack_h2(sd_u2.y);
        }

        auto run_ep16 = [&](int pass,
                            float g_l0, float g_l1, float g_l2, float g_l3,
                            float g_r0, float g_r1, float g_r2, float g_r3,
                            float u_l0, float u_l1, float u_l2, float u_l3,
                            float u_r0, float u_r1, float u_r2, float u_r3) {
            if (pass > 0) __syncthreads();
            const int r_lo = groupID;
            const int r_hi = groupID + 8;
            sm.ep[0][r_lo][c0 + 0] = g_l0; sm.ep[0][r_lo][c0 + 1] = g_l1;
            sm.ep[0][r_lo][c0 + 8] = g_r0; sm.ep[0][r_lo][c0 + 9] = g_r1;
            sm.ep[0][r_hi][c0 + 0] = g_l2; sm.ep[0][r_hi][c0 + 1] = g_l3;
            sm.ep[0][r_hi][c0 + 8] = g_r2; sm.ep[0][r_hi][c0 + 9] = g_r3;
            sm.ep[1][r_lo][c0 + 0] = u_l0; sm.ep[1][r_lo][c0 + 1] = u_l1;
            sm.ep[1][r_lo][c0 + 8] = u_r0; sm.ep[1][r_lo][c0 + 9] = u_r1;
            sm.ep[1][r_hi][c0 + 0] = u_l2; sm.ep[1][r_hi][c0 + 1] = u_l3;
            sm.ep[1][r_hi][c0 + 8] = u_r2; sm.ep[1][r_hi][c0 + 9] = u_r3;
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r_loc = warp + (ri << 3);
                const int r_abs = (pass << 4) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 g4 = *reinterpret_cast<const float4*>(&sm.ep[0][r_loc][k0]);
                    float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                    exl3_pf_warp_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_pf_warp_fwht_128_contig(u0, u1, u2, u3, lane);
                    u0 *= svu01.x; u1 *= svu01.y; u2 *= svu23.x; u3 *= svu23.y;

                    const float h0 = exl3_pf_sat_f16(exl3_apply_act(g0, u0, act));
                    const float h1 = exl3_pf_sat_f16(exl3_apply_act(g1, u1, act));
                    const float h2 = exl3_pf_sat_f16(exl3_apply_act(g2, u2, act));
                    const float h3 = exl3_pf_sat_f16(exl3_apply_act(g3, u3, act));

                    const uint32_t hp01 = exl3_pack_h2_rn(h0, h1);
                    const uint32_t hp23 = exl3_pack_h2_rn(h2, h3);
                    uint2 out_u2;
                    if constexpr (FUSE_DOWN_ROT) {
                        // 0-ULP bit-exact to unfused Down prologue: FP16 round -> unpack -> * suh_d -> H_128 -> FP16.
                        const float2 hf01 = exl3_unpack_h2(hp01);
                        const float2 hf23 = exl3_unpack_h2(hp23);
                        float v0 = hf01.x * sfd01.x;
                        float v1 = hf01.y * sfd01.y;
                        float v2 = hf23.x * sfd23.x;
                        float v3 = hf23.y * sfd23.y;
                        exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                        out_u2 = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                    } else {
                        out_u2 = make_uint2(hp01, hp23);
                    }
                    uint16_t* dst = h_f16_out +
                        static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_ff) + n_base + k0;
                    *reinterpret_cast<uint2*>(dst) = out_u2;
                }
            }
        };

        run_ep16(0, gl00, gl01, gl02, gl03, gr00, gr01, gr02, gr03,
                    ul00, ul01, ul02, ul03, ur00, ur01, ur02, ur03);
        if (two_m) {
            run_ep16(1, gl10, gl11, gl12, gl13, gr10, gr11, gr12, gr13,
                        ul10, ul11, ul12, ul13, ur10, ur11, ur12, ur13);
        }
        __syncthreads();
    }
#else
    (void) b; (void) tb; (void) x_f16; (void) src;
    (void) n_embd; (void) n_ff; (void) act; (void) h_f16_out;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1b: Fused Grouped EXL3 Gate + Up + SwiGLU/GeGLU (BM = 64, 2 CTAs/SM!)
//   256 threads (8 warps, 16 cols/warp = 128 cols), BM = 64 rows/CTA (full 64-row tile).
//   64 float accumulators/thread -> <= 128 regs/thr -> 2 CTAs/SM on sm_80/86/89/120!
//   2x M-reuse per decoded 16x16 trellis tile (8 MMAs/tile + double-buffered ldmatrix.x4).
//   34,048 B (33.25 KiB <= 48 KiB) static SMEM -> 2 CTAs/SM = 66.5 KiB << 100 KiB on sm_89/sm_120!
//   Zero-extra-SMEM in-place cp.async.ca (8B/lane) overlaps x_f16 DRAM/L2 fetch with MMA for
//   BOTH shared_suh (1 sync/128-K) AND distinct_suh (Up MMA overlaps next kc cp.async into xrot[0])!
// ---------------------------------------------------------------------------
template <int V>
struct Exl3PfConst {
    static constexpr int value = V;
};

struct Exl3PfGuMeta {
    const uint8_t* blob;
    int item;
    int row0;
    int n_blk;
    int chunk_tok;
    int bpw_g;
    int bpw_u;
    uint32_t cb_flags;  // bits 0..7 = cb_id, bit 8 = shared_suh, bit 9 = is_la
};

template <bool F16ACC, bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(256, 2)
exl3_prefill_gu_swiglu_bm64_kernel(Exl3PrefillBatch b,
                                   Exl3PfTables tb,
                                   const uint16_t* __restrict__ x_f16,
                                   const int32_t* __restrict__ src,
                                   int n_embd,
                                   int n_ff,
                                   int act,
                                   uint16_t* __restrict__ h_f16_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union SmemGU64 {
        // [buf 0..1][row 0..63][uint2 0..31] = exact 32,768 B (32.0 KiB)
        uint2 xrot[2][kExl3PrefillTileRows][32];
        // Epilogue: 32 rows/pass x 2 projections (Gate + Up) = 33,792 B (33.0 KiB) -> 2 passes!
        float ep[2][32][kExl3PfEpStride];
    };
    __shared__ __align__(16) SmemGU64 sm;
    __shared__ int32_t s_tok[kExl3PrefillTileRows];  // 256 B
    __shared__ Exl3PfGuMeta s_meta;                  // 40 B -> total static SMEM 34,096 B (<= 48 KiB)!

    const int t0 = tb.ts[b.e0];
    const int n_nb = n_ff >> 7;
    const int total_items = (tb.ts[b.e1] - t0) * n_nb;
    if (total_items <= 0) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool kUseF16Acc = F16ACC;
#else
    constexpr bool kUseF16Acc = false;
#endif
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;       // 0..7 (16 cols/warp -> 128 cols)
    const int lane = tid & 31;
    const int n_kc = n_embd >> 7;

    for (int item_cur = static_cast<int>(blockIdx.x); item_cur < total_items; item_cur += static_cast<int>(gridDim.x)) {
        const int tile_idx = t0 + item_cur / n_nb;
        const int n_blk_i  = item_cur % n_nb;
        const int2 tile    = tb.tiles[tile_idx];
        const int e        = tile.x;
        const int row0_i   = tile.y;
        const uint8_t* blob_i = b.blob[e - b.e0];
        if (blob_i == nullptr) continue;

        const int rem = tb.off[e + 1] - row0_i;
        if (rem <= 0) continue;
        const int chunk_tok_i = (rem < kExl3PrefillTileRows) ? rem : kExl3PrefillTileRows;

        if (tid < chunk_tok_i) {
            s_tok[tid] = (src != nullptr) ? src[row0_i + tid] : (row0_i + tid);
        }
        if (chunk_tok_i < kExl3PrefillTileRows) {
            const int r_pad_end = (chunk_tok_i + 15) & ~15;
            for (int r = chunk_tok_i + warp; r < r_pad_end; r += 8) {
                sm.xrot[0][r][lane] = make_uint2(0u, 0u);
                sm.xrot[1][r][lane] = make_uint2(0u, 0u);
            }
        }
        const Exl3ExpertHeader* hdr_i = reinterpret_cast<const Exl3ExpertHeader*>(blob_i);
        const bool shared_i = (hdr_i->flags & kExl3FlagSharedGuSuh) != 0u;
        const bool is_la_i  = (hdr_i->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw_g_i   = static_cast<int>(hdr_i->bpw_x2[0]);
        const int bpw_u_i   = static_cast<int>(hdr_i->bpw_x2[1]);
        if (tid == 0) {
            s_meta.blob      = blob_i;
            s_meta.item      = item_cur;
            s_meta.row0      = row0_i;
            s_meta.n_blk     = n_blk_i;
            s_meta.chunk_tok = chunk_tok_i;
            s_meta.bpw_g     = bpw_g_i;
            s_meta.bpw_u     = bpw_u_i;
            s_meta.cb_flags  = static_cast<uint32_t>(hdr_i->cb_id)
                             | (shared_i ? 256u : 0u)
                             | (is_la_i ? 512u : 0u);
        }
        __syncthreads();

        const int nt = (n_blk_i << 3) + warp;
        const uint32_t* gate_u32 = reinterpret_cast<const uint32_t*>(blob_i + hdr_i->gate_off);
        const uint32_t* up_u32   = reinterpret_cast<const uint32_t*>(blob_i + hdr_i->up_off);
        const uint32_t* tp_g = is_la_i
            ? (gate_u32 + exl3_la_unit_u32_offset(n_blk_i, 0, warp, n_kc, bpw_g_i))
            : (gate_u32 + static_cast<size_t>(nt) * static_cast<size_t>(bpw_g_i << 2));
        const uint32_t* tp_u = is_la_i
            ? (up_u32 + exl3_la_unit_u32_offset(n_blk_i, 0, warp, n_kc, bpw_u_i))
            : (up_u32 + static_cast<size_t>(nt) * static_cast<size_t>(bpw_u_i << 2));

        // 64 float accumulators/thread: 32 Gate (4 M-tiles) + 32 Up (4 M-tiles)
        float gl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        float ul0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        // Volatile SMEM broadcast prevents ptxas on sm_80/89 from pinning uniform metadata in GPRs across K-loop!
        const volatile Exl3PfGuMeta& vm = s_meta;

        auto issue_x_cpasync = [&](int kc, int buf) {
            const int ct = vm.chunk_tok;
            const uint16_t* xbase = x_f16 + (kc << 7) + (lane << 2);
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r = warp + (ri << 3);
                if (r < ct) {
                    const uint32_t dst_smem = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sm.xrot[buf][r][lane]));
                    const void* src_gmem =
                        xbase + static_cast<size_t>(s_tok[r]) * static_cast<size_t>(n_embd);
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                                 :: "r"(dst_smem), "l"(src_gmem) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        auto transform_x = [&](int kc, int buf, bool is_shared) {
            const int k_off = kc << 7;
            const int k0_l  = lane << 2;
            const int sw_c  = lane ^ ((warp & 7) << 1);
            const int ct    = vm.chunk_tok;
            const uint8_t* bl = vm.blob;
            const Exl3ExpertHeader* hd = reinterpret_cast<const Exl3ExpertHeader*>(bl);
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(bl + hd->suh_off[0]);
            const uint2 sg_u2 = __ldg(reinterpret_cast<const uint2*>(suh_g + k_off + k0_l));
            const float2 sfg01 = exl3_unpack_h2(sg_u2.x);
            const float2 sfg23 = exl3_unpack_h2(sg_u2.y);
            float2 sfu01 = sfg01, sfu23 = sfg23;
            if (!is_shared) {
                const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(bl + hd->suh_off[1]);
                const uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(suh_u + k_off + k0_l));
                sfu01 = exl3_unpack_h2(su_u2.x);
                sfu23 = exl3_unpack_h2(su_u2.y);
            }
#pragma unroll 1
            for (int ri = 0; ri < 8; ++ri) {
                const int r = warp + (ri << 3);
                if (r >= ct) break;
                const uint2 x_cur = sm.xrot[buf][r][lane];
                __syncwarp();
                const float2 xf01 = exl3_unpack_h2(x_cur.x);
                const float2 xf23 = exl3_unpack_h2(x_cur.y);
                {
                    float v0 = xf01.x * sfg01.x, v1 = xf01.y * sfg01.y;
                    float v2 = xf23.x * sfg23.x, v3 = xf23.y * sfg23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[buf][r][sw_c] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
                if (!is_shared) {
                    float v0 = xf01.x * sfu01.x, v1 = xf01.y * sfu01.y;
                    float v2 = xf23.x * sfu23.x, v3 = xf23.y * sfu23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[1][r][sw_c] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
            }
        };

        issue_x_cpasync(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        transform_x(0, 0, (vm.cb_flags & 256u) != 0u);
        __syncthreads();

#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            const uint32_t cf = vm.cb_flags;
            const bool sh_suh = (cf & 256u) != 0u;
            const bool la_fl  = (cf & 512u) != 0u;
            const uint8_t cbi = static_cast<uint8_t>(cf & 255u);
            const int ct      = vm.chunk_tok;
            const int g_buf   = sh_suh ? (kc & 1) : 0;
            const int u_buf   = sh_suh ? (kc & 1) : 1;
            if (sh_suh && (kc + 1 < n_kc)) {
                issue_x_cpasync(kc + 1, g_buf ^ 1);
            }
            {
                const int bpw_g = vm.bpw_g;
                if (la_fl) {
                    exl3_pf_kchunk_mma_4m_la<kUseF16Acc>(sm.xrot[g_buf], tp_g, bpw_g, cbi, lane, ct,
                                                         gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3);
                    tp_g += static_cast<size_t>(bpw_g) << 8;
                } else {
                    const uint32_t step_g = static_cast<uint32_t>(n_ff >> 4) * static_cast<uint32_t>(bpw_g << 2);
                    exl3_pf_kchunk_mma_dispatch<kUseF16Acc>(sm.xrot[g_buf], tp_g, step_g, bpw_g, cbi, lane, ct,
                                                            gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3);
                }
            }
            if (!sh_suh) {
                __syncthreads();
                if (kc + 1 < n_kc) {
                    issue_x_cpasync(kc + 1, 0);
                }
            }
            {
                const int bpw_u = vm.bpw_u;
                if (la_fl) {
                    exl3_pf_kchunk_mma_4m_la<kUseF16Acc>(sm.xrot[u_buf], tp_u, bpw_u, cbi, lane, ct,
                                                         ul0, ul1, ul2, ul3, ur0, ur1, ur2, ur3);
                    tp_u += static_cast<size_t>(bpw_u) << 8;
                } else {
                    const uint32_t step_u = static_cast<uint32_t>(n_ff >> 4) * static_cast<uint32_t>(bpw_u << 2);
                    exl3_pf_kchunk_mma_dispatch<kUseF16Acc>(sm.xrot[u_buf], tp_u, step_u, bpw_u, cbi, lane, ct,
                                                            ul0, ul1, ul2, ul3, ur0, ur1, ur2, ur3);
                }
            }
            if (sh_suh) {
                if (kc + 1 < n_kc) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    transform_x(kc + 1, g_buf ^ 1, true);
                }
                __syncthreads();
            } else {
                __syncthreads();
                if (kc + 1 < n_kc) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    transform_x(kc + 1, 0, false);
                    __syncthreads();
                }
            }
        }

        // Epilogue metadata loaded AFTER K-loop (zero K-loop register cost!)
        const uint8_t* blob   = s_meta.blob;
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const int row0        = s_meta.row0;
        const int n_base      = s_meta.n_blk << 7;
        const int chunk_tok   = s_meta.chunk_tok;
        const int groupID     = lane >> 2;
        const int tid_g       = lane & 3;
        const int k0          = lane << 2;
        const int c0          = (warp << 4) + (tid_g << 1);
        item_cur              = s_meta.item;

        // Fused Epilogue: 2 passes of 32 rows (H_128 + svh_g / svh_u + SwiGLU/GeGLU [+ optional 0-ULP suh_d + H_128])
        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_base;
        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_base;
        const uint2 svg_u2 = __ldg(reinterpret_cast<const uint2*>(svh_g + k0));
        const uint2 svu_u2 = __ldg(reinterpret_cast<const uint2*>(svh_u + k0));
        const float2 svg01 = exl3_unpack_h2(svg_u2.x);
        const float2 svg23 = exl3_unpack_h2(svg_u2.y);
        const float2 svu01 = exl3_unpack_h2(svu_u2.x);
        const float2 svu23 = exl3_unpack_h2(svu_u2.y);
        float2 sfd01 = make_float2(0.0f, 0.0f);
        float2 sfd23 = make_float2(0.0f, 0.0f);
        if constexpr (FUSE_DOWN_ROT) {
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + n_base;
            const uint2 sd_u2 = __ldg(reinterpret_cast<const uint2*>(suh_d + k0));
            sfd01 = exl3_unpack_h2(sd_u2.x);
            sfd23 = exl3_unpack_h2(sd_u2.y);
        }

        auto run_ep32 = [&](auto pass_c) {
            constexpr int pass = decltype(pass_c)::value;
            constexpr int m0   = pass << 1;
            constexpr int m1   = m0 + 1;
            if constexpr (pass > 0) __syncthreads();
            {
                const int r_lo = groupID;
                const int r_hi = groupID + 8;
                sm.ep[0][r_lo][c0 + 0] = gl0[m0]; sm.ep[0][r_lo][c0 + 1] = gl1[m0];
                sm.ep[0][r_lo][c0 + 8] = gr0[m0]; sm.ep[0][r_lo][c0 + 9] = gr1[m0];
                sm.ep[0][r_hi][c0 + 0] = gl2[m0]; sm.ep[0][r_hi][c0 + 1] = gl3[m0];
                sm.ep[0][r_hi][c0 + 8] = gr2[m0]; sm.ep[0][r_hi][c0 + 9] = gr3[m0];
                sm.ep[1][r_lo][c0 + 0] = ul0[m0]; sm.ep[1][r_lo][c0 + 1] = ul1[m0];
                sm.ep[1][r_lo][c0 + 8] = ur0[m0]; sm.ep[1][r_lo][c0 + 9] = ur1[m0];
                sm.ep[1][r_hi][c0 + 0] = ul2[m0]; sm.ep[1][r_hi][c0 + 1] = ul3[m0];
                sm.ep[1][r_hi][c0 + 8] = ur2[m0]; sm.ep[1][r_hi][c0 + 9] = ur3[m0];
            }
            if (((pass << 5) + 16) < chunk_tok) {
                const int r_lo = 16 + groupID;
                const int r_hi = 24 + groupID;
                sm.ep[0][r_lo][c0 + 0] = gl0[m1]; sm.ep[0][r_lo][c0 + 1] = gl1[m1];
                sm.ep[0][r_lo][c0 + 8] = gr0[m1]; sm.ep[0][r_lo][c0 + 9] = gr1[m1];
                sm.ep[0][r_hi][c0 + 0] = gl2[m1]; sm.ep[0][r_hi][c0 + 1] = gl3[m1];
                sm.ep[0][r_hi][c0 + 8] = gr2[m1]; sm.ep[0][r_hi][c0 + 9] = gr3[m1];
                sm.ep[1][r_lo][c0 + 0] = ul0[m1]; sm.ep[1][r_lo][c0 + 1] = ul1[m1];
                sm.ep[1][r_lo][c0 + 8] = ur0[m1]; sm.ep[1][r_lo][c0 + 9] = ur1[m1];
                sm.ep[1][r_hi][c0 + 0] = ul2[m1]; sm.ep[1][r_hi][c0 + 1] = ul3[m1];
                sm.ep[1][r_hi][c0 + 8] = ur2[m1]; sm.ep[1][r_hi][c0 + 9] = ur3[m1];
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r_loc = warp + (ri << 3);
                const int r_abs = (pass << 5) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 g4 = *reinterpret_cast<const float4*>(&sm.ep[0][r_loc][k0]);
                    float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                    exl3_pf_warp_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_pf_warp_fwht_128_contig(u0, u1, u2, u3, lane);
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
                        exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                        out_u2 = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                    } else {
                        out_u2 = make_uint2(hp01, hp23);
                    }
                    uint16_t* dst = h_f16_out +
                        static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_ff) + n_base + k0;
                    *reinterpret_cast<uint2*>(dst) = out_u2;
                }
            }
        };

        run_ep32(Exl3PfConst<0>{});
        if (chunk_tok > 32) {
            run_ep32(Exl3PfConst<1>{});
        }
        __syncthreads();
    }
#else
    (void) b; (void) tb; (void) x_f16; (void) src;
    (void) n_embd; (void) n_ff; (void) act; (void) h_f16_out;
#endif
}

__device__ __forceinline__ void exl3_pf_red_add_f32(float* addr, float val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val) : "memory");
#else
    atomicAdd(addr, val);
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1c (Pillar F05): Fused Grouped EXL3 Gate + Up + SwiGLU/GeGLU
//   BN = 256, BM = 64, 512 threads (16 warps, 16 cols/warp = 256 cols/CTA, 1 CTA/SM)!
//   - 2x fewer redundant x_f16 DRAM/L2 loads and 2x fewer H_128 forward transforms!
//   - 16B warp-owned cp.async.cg (ONLY 2 instructions/thread, ZERO extra __syncthreads()!)
//   - Hoisted bpw & EXL3-LA/v8 dispatch OUTSIDE the K-loop (0 switches per kc!)
//   - 34,048 B static SMEM (<= 48 KiB -> preserves 64 KiB L1 cache on sm_86/89/120!)
//   - 0-ULP bit-exact to BM=64 BN=128 kernel across all bitrates, codebooks & shared/distinct suh.
// ---------------------------------------------------------------------------
template <bool F16ACC, bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(512, 1)
exl3_prefill_gu_swiglu_bn256_kernel(Exl3PrefillBatch b,
                                    Exl3PfTables tb,
                                    const uint16_t* __restrict__ x_f16,
                                    const int32_t* __restrict__ src,
                                    int n_embd,
                                    int n_ff,
                                    int act,
                                    uint16_t* __restrict__ h_f16_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union SmemGU64BN256 {
        // [buf 0..1][row 0..63][uint2 0..31] = exact 32,768 B (32.0 KiB)
        uint2 xrot[2][kExl3PrefillTileRows][32];
        // Epilogue: 2 sub-blocks (0..127, 128..255) x 2 projs (Gate, Up) x 16 rows = 33,792 B (33.0 KiB)
        float ep[2][2][16][kExl3PfEpStride];
    };
    __shared__ __align__(16) SmemGU64BN256 sm;
    __shared__ int32_t s_tok[kExl3PrefillTileRows];  // 256 B
    __shared__ Exl3PfGuMeta s_meta;                  // 40 B -> total static SMEM 34,096 B (<= 48 KiB)!

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr bool kUseF16Acc = F16ACC;
#else
    constexpr bool kUseF16Acc = false;
#endif
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;       // 0..15 (16 cols/warp -> 256 cols)
    const int lane = tid & 31;

    for (int item_cur = static_cast<int>(blockIdx.x); ; item_cur += static_cast<int>(gridDim.x)) {
        const int t0_i      = tb.ts[b.e0];
        const int n_nb256_i = n_ff >> 8;
        const int tot_i     = (tb.ts[b.e1] - t0_i) * n_nb256_i;
        if (item_cur >= tot_i) break;
        const int tile_idx  = t0_i + item_cur / n_nb256_i;
        const int n_blk_i   = item_cur % n_nb256_i;
        const int2 tile     = tb.tiles[tile_idx];
        const int e         = tile.x;
        const int row0_i    = tile.y;
        const uint8_t* blob_i = b.blob[e - b.e0];
        if (blob_i == nullptr) continue;

        const int rem = tb.off[e + 1] - row0_i;
        if (rem <= 0) continue;
        const int chunk_tok_i = (rem < kExl3PrefillTileRows) ? rem : kExl3PrefillTileRows;

        if (tid < chunk_tok_i) {
            s_tok[tid] = (src != nullptr) ? src[row0_i + tid] : (row0_i + tid);
        }
        if (chunk_tok_i < kExl3PrefillTileRows) {
            const int r_pad_end = (chunk_tok_i + 15) & ~15;
            for (int r = chunk_tok_i + warp; r < r_pad_end; r += 16) {
                sm.xrot[0][r][lane] = make_uint2(0u, 0u);
                sm.xrot[1][r][lane] = make_uint2(0u, 0u);
            }
        }
        const Exl3ExpertHeader* hdr_i = reinterpret_cast<const Exl3ExpertHeader*>(blob_i);
        const bool shared_i = (hdr_i->flags & kExl3FlagSharedGuSuh) != 0u;
        const bool is_la_i  = (hdr_i->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw_g_i   = static_cast<int>(hdr_i->bpw_x2[0]);
        const int bpw_u_i   = static_cast<int>(hdr_i->bpw_x2[1]);
        if (tid == 0) {
            s_meta.blob      = blob_i;
            s_meta.item      = item_cur;
            s_meta.row0      = row0_i;
            s_meta.n_blk     = n_blk_i;
            s_meta.chunk_tok = chunk_tok_i;
            s_meta.bpw_g     = bpw_g_i;
            s_meta.bpw_u     = bpw_u_i;
            s_meta.cb_flags  = static_cast<uint32_t>(hdr_i->cb_id)
                             | (shared_i ? 256u : 0u)
                             | (is_la_i ? 512u : 0u);
        }
        __syncthreads();

        const int sub_n_i    = warp >> 3;
        const int w_in_sub_i = warp & 7;
        const int nb_128_i   = (n_blk_i << 1) + sub_n_i;
        const int nt_i       = (n_blk_i << 4) + warp;
        const int n_kc_i     = n_embd >> 7;

        const uint32_t* gate_u32 = reinterpret_cast<const uint32_t*>(blob_i + hdr_i->gate_off);
        const uint32_t* up_u32   = reinterpret_cast<const uint32_t*>(blob_i + hdr_i->up_off);
        const uint32_t* tp_g = is_la_i
            ? (gate_u32 + exl3_la_unit_u32_offset(nb_128_i, 0, w_in_sub_i, n_kc_i, bpw_g_i))
            : (gate_u32 + static_cast<size_t>(nt_i) * static_cast<size_t>(bpw_g_i << 2));
        const uint32_t* tp_u = is_la_i
            ? (up_u32 + exl3_la_unit_u32_offset(nb_128_i, 0, w_in_sub_i, n_kc_i, bpw_u_i))
            : (up_u32 + static_cast<size_t>(nt_i) * static_cast<size_t>(bpw_u_i << 2));

        // 64 float accumulators/thread: 32 Gate (4 M-tiles) + 32 Up (4 M-tiles)
        float gl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gl3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float gr3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        float ul0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ul3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ur3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        const volatile Exl3PfGuMeta& vm = s_meta;

        // Warp-owned 16B cp.async.cg: warp w copies ONLY the 4 rows (w, w+16, w+32, w+48) that
        // warp w transforms -> ONLY 2 cp.async.cg/thread & ZERO cross-warp __syncthreads() before FWHT!
        auto issue_x_cpasync_16b = [&](int kc, int buf) {
            const int ct = vm.chunk_tok;
            const int c16_l = lane & 15;
            const int hw    = lane >> 4;
            const uint16_t* xbase = x_f16 + (kc << 7) + (c16_l << 3);
            const int r0 = warp + (hw << 4);
            if (r0 < ct) {
                const uint32_t dst_smem = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sm.xrot[buf][r0][c16_l << 1]));
                const void* src_gmem = xbase + static_cast<size_t>(s_tok[r0]) * static_cast<size_t>(n_embd);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(dst_smem), "l"(src_gmem) : "memory");
            }
            const int r1 = r0 + 32;
            if (r1 < ct) {
                const uint32_t dst_smem = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sm.xrot[buf][r1][c16_l << 1]));
                const void* src_gmem = xbase + static_cast<size_t>(s_tok[r1]) * static_cast<size_t>(n_embd);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :: "r"(dst_smem), "l"(src_gmem) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };

        auto transform_x = [&](int kc, int buf, bool is_shared) {
            const int k_off = kc << 7;
            const int k0_l  = lane << 2;
            const int sw_c  = lane ^ ((warp & 7) << 1);
            const int ct    = vm.chunk_tok;
            const uint8_t* bl = vm.blob;
            const Exl3ExpertHeader* hd = reinterpret_cast<const Exl3ExpertHeader*>(bl);
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(bl + hd->suh_off[0]);
            const uint2 sg_u2 = __ldg(reinterpret_cast<const uint2*>(suh_g + k_off + k0_l));
            const float2 sfg01 = exl3_unpack_h2(sg_u2.x);
            const float2 sfg23 = exl3_unpack_h2(sg_u2.y);
            float2 sfu01 = sfg01, sfu23 = sfg23;
            if (!is_shared) {
                const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(bl + hd->suh_off[1]);
                const uint2 su_u2 = __ldg(reinterpret_cast<const uint2*>(suh_u + k_off + k0_l));
                sfu01 = exl3_unpack_h2(su_u2.x);
                sfu23 = exl3_unpack_h2(su_u2.y);
            }
#pragma unroll 1
            for (int ri = 0; ri < 4; ++ri) {
                const int r = warp + (ri << 4);
                if (r >= ct) break;
                const uint2 x_cur = sm.xrot[buf][r][lane];
                __syncwarp();
                const float2 xf01 = exl3_unpack_h2(x_cur.x);
                const float2 xf23 = exl3_unpack_h2(x_cur.y);
                {
                    float v0 = xf01.x * sfg01.x, v1 = xf01.y * sfg01.y;
                    float v2 = xf23.x * sfg23.x, v3 = xf23.y * sfg23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[buf][r][sw_c] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
                if (!is_shared) {
                    float v0 = xf01.x * sfu01.x, v1 = xf01.y * sfu01.y;
                    float v2 = xf23.x * sfu23.x, v3 = xf23.y * sfu23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[1][r][sw_c] = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
            }
        };

        // Prologue: load & rotate kc = 0
        issue_x_cpasync_16b(0, 0);
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncwarp();
        transform_x(0, 0, (vm.cb_flags & 256u) != 0u);
        __syncthreads();

        // Single compact K-loop with zero K-loop register bloat (STACK:0 on sm_80/89/120!)
#pragma unroll 1
        for (int kc = 0; kc < (n_embd >> 7); ++kc) {
            const uint32_t cf = vm.cb_flags;
            const bool sh_suh = (cf & 256u) != 0u;
            const bool la_fl  = (cf & 512u) != 0u;
            const uint8_t cbi = static_cast<uint8_t>(cf & 255u);
            const int ct      = vm.chunk_tok;
            const int g_buf   = sh_suh ? (kc & 1) : 0;
            const int u_buf   = sh_suh ? (kc & 1) : 1;
            const bool has_next = (kc + 1 < (n_embd >> 7));
            if (sh_suh && has_next) {
                issue_x_cpasync_16b(kc + 1, g_buf ^ 1);
            }
            {
                const int bpw_g = vm.bpw_g;
                if (la_fl) {
                    exl3_pf_kchunk_mma_4m_la<kUseF16Acc>(sm.xrot[g_buf], tp_g, bpw_g, cbi, lane, ct,
                                                         gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3);
                    tp_g += static_cast<size_t>(bpw_g) << 8;
                } else {
                    const uint32_t step_g = static_cast<uint32_t>(n_ff >> 4) * static_cast<uint32_t>(bpw_g << 2);
                    exl3_pf_kchunk_mma_dispatch<kUseF16Acc>(sm.xrot[g_buf], tp_g, step_g, bpw_g, cbi, lane, ct,
                                                            gl0, gl1, gl2, gl3, gr0, gr1, gr2, gr3);
                }
            }
            if (!sh_suh) {
                __syncthreads();
                if (has_next) {
                    issue_x_cpasync_16b(kc + 1, 0);
                }
            }
            {
                const int bpw_u = vm.bpw_u;
                if (la_fl) {
                    exl3_pf_kchunk_mma_4m_la<kUseF16Acc>(sm.xrot[u_buf], tp_u, bpw_u, cbi, lane, ct,
                                                         ul0, ul1, ul2, ul3, ur0, ur1, ur2, ur3);
                    tp_u += static_cast<size_t>(bpw_u) << 8;
                } else {
                    const uint32_t step_u = static_cast<uint32_t>(n_ff >> 4) * static_cast<uint32_t>(bpw_u << 2);
                    exl3_pf_kchunk_mma_dispatch<kUseF16Acc>(sm.xrot[u_buf], tp_u, step_u, bpw_u, cbi, lane, ct,
                                                            ul0, ul1, ul2, ul3, ur0, ur1, ur2, ur3);
                }
            }
            if (sh_suh) {
                if (has_next) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncwarp();
                    transform_x(kc + 1, g_buf ^ 1, true);
                }
                __syncthreads();
            } else {
                __syncthreads();
                if (has_next) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    __syncwarp();
                    transform_x(kc + 1, 0, false);
                    __syncthreads();
                }
            }
        }

        // Epilogue metadata loaded AFTER K-loop (zero K-loop register cost!)
        const uint8_t* blob   = s_meta.blob;
        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const int row0        = s_meta.row0;
        const int sub_n       = warp >> 3;
        const int w_in_sub    = warp & 7;
        const int n_sub_base  = ((s_meta.n_blk << 1) + sub_n) << 7;
        const int chunk_tok   = s_meta.chunk_tok;
        const int groupID     = lane >> 2;
        const int tid_g       = lane & 3;
        const int k0          = lane << 2;
        const int c0_sub      = (w_in_sub << 4) + (tid_g << 1);
        item_cur              = s_meta.item;

        // Fused Epilogue: 4 passes of 16 rows x 2 sub-blocks (0..127 and 128..255)
        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_sub_base;
        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_sub_base;
        const uint2 svg_u2 = __ldg(reinterpret_cast<const uint2*>(svh_g + k0));
        const uint2 svu_u2 = __ldg(reinterpret_cast<const uint2*>(svh_u + k0));
        const float2 svg01 = exl3_unpack_h2(svg_u2.x);
        const float2 svg23 = exl3_unpack_h2(svg_u2.y);
        const float2 svu01 = exl3_unpack_h2(svu_u2.x);
        const float2 svu23 = exl3_unpack_h2(svu_u2.y);
        float2 sfd01 = make_float2(0.0f, 0.0f);
        float2 sfd23 = make_float2(0.0f, 0.0f);
        if constexpr (FUSE_DOWN_ROT) {
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + n_sub_base;
            const uint2 sd_u2 = __ldg(reinterpret_cast<const uint2*>(suh_d + k0));
            sfd01 = exl3_unpack_h2(sd_u2.x);
            sfd23 = exl3_unpack_h2(sd_u2.y);
        }

        auto run_ep16 = [&](auto m_c) {
            constexpr int m = decltype(m_c)::value;
            if constexpr (m > 0) __syncthreads();
            const int r_lo = groupID;
            const int r_hi = groupID + 8;
            sm.ep[sub_n][0][r_lo][c0_sub + 0] = gl0[m]; sm.ep[sub_n][0][r_lo][c0_sub + 1] = gl1[m];
            sm.ep[sub_n][0][r_lo][c0_sub + 8] = gr0[m]; sm.ep[sub_n][0][r_lo][c0_sub + 9] = gr1[m];
            sm.ep[sub_n][0][r_hi][c0_sub + 0] = gl2[m]; sm.ep[sub_n][0][r_hi][c0_sub + 1] = gl3[m];
            sm.ep[sub_n][0][r_hi][c0_sub + 8] = gr2[m]; sm.ep[sub_n][0][r_hi][c0_sub + 9] = gr3[m];
            sm.ep[sub_n][1][r_lo][c0_sub + 0] = ul0[m]; sm.ep[sub_n][1][r_lo][c0_sub + 1] = ul1[m];
            sm.ep[sub_n][1][r_lo][c0_sub + 8] = ur0[m]; sm.ep[sub_n][1][r_lo][c0_sub + 9] = ur1[m];
            sm.ep[sub_n][1][r_hi][c0_sub + 0] = ul2[m]; sm.ep[sub_n][1][r_hi][c0_sub + 1] = ul3[m];
            sm.ep[sub_n][1][r_hi][c0_sub + 8] = ur2[m]; sm.ep[sub_n][1][r_hi][c0_sub + 9] = ur3[m];
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int r_loc = w_in_sub + (ri << 3);
                const int r_abs = (m << 4) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 g4 = *reinterpret_cast<const float4*>(&sm.ep[sub_n][0][r_loc][k0]);
                    float g0 = g4.x, g1 = g4.y, g2 = g4.z, g3 = g4.w;
                    exl3_pf_warp_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[sub_n][1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_pf_warp_fwht_128_contig(u0, u1, u2, u3, lane);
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
                        exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                        out_u2 = make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                    } else {
                        out_u2 = make_uint2(hp01, hp23);
                    }
                    uint16_t* dst = h_f16_out +
                        static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_ff) + n_sub_base + k0;
                    *reinterpret_cast<uint2*>(dst) = out_u2;
                }
            }
        };

        run_ep16(Exl3PfConst<0>{});
        if (chunk_tok > 16) run_ep16(Exl3PfConst<1>{});
        if (chunk_tok > 32) run_ep16(Exl3PfConst<2>{});
        if (chunk_tok > 48) run_ep16(Exl3PfConst<3>{});
        __syncthreads();
    }
#else
    (void) b; (void) tb; (void) x_f16; (void) src;
    (void) n_embd; (void) n_ff; (void) act; (void) h_f16_out;
#endif
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Grouped EXL3 Down Projection (FP16 H -> FP32 Dm or Direct ScatterAdd)
//   256 threads (8 warps), BM = 64 rows/CTA, exact 32.0 KiB SMEM -> 3 CTAs/SM on sm_89/sm_120!
//   Pure cp.async on BOTH fused (16B cp.async.cg) and LoRA unrotated (8B cp.async.ca) paths!
// ---------------------------------------------------------------------------
template <bool F16ACC, bool FUSE_DOWN_ROT = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(256, F16ACC ? 2 : 3)
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__global__ void __launch_bounds__(256, (!F16ACC && FUSE_DOWN_ROT) ? 3 : 2)
#else
__global__ void __launch_bounds__(256, 2)
#endif
exl3_prefill_down_kernel(Exl3PrefillBatch b,
                         Exl3PfTables tb,
                         const uint16_t* __restrict__ h_f16_in,
                         int n_embd,
                         int n_ff,
                         float* __restrict__ dm_f32_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    union SmemDown {
        uint2 xrot[2][kExl3PrefillTileRows][32];       // Exact 32,768 B (32.0 KiB -> 3 CTAs/SM!)
        float ep[32][kExl3PfEpStride];                 // 16,896 B (16.5 KiB: 32 rows/pass)
    };
    __shared__ __align__(16) SmemDown sm;

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_embd >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7 (16 cols/warp -> 128 cols)
    const int lane    = tid & 31;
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
        const int chunk_tok = (rem < kExl3PrefillTileRows) ? rem : kExl3PrefillTileRows;

        if (chunk_tok < kExl3PrefillTileRows) {
            const int r_pad_end = (chunk_tok + 15) & ~15;
            for (int r = chunk_tok + warp; r < r_pad_end; r += 8) {
                sm.xrot[0][r][lane] = make_uint2(0u, 0u);
                sm.xrot[1][r][lane] = make_uint2(0u, 0u);
            }
        }

        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const bool is_la      = (hdr->flags & kExl3FlagLaneAligned) != 0u;
        const int bpw         = static_cast<int>(hdr->bpw_x2[2]);
        const uint32_t words  = static_cast<uint32_t>(4 * bpw);
        const int nt          = (n_blk << 3) + warp;

        const uint32_t* down_u32 = reinterpret_cast<const uint32_t*>(blob + hdr->down_off);
        const uint32_t tile_step = static_cast<uint32_t>(n_tiles) * words;
        const uint32_t* tp       = is_la
            ? (down_u32 + exl3_la_unit_u32_offset(n_blk, 0, warp, n_kc, bpw))
            : (down_u32 + static_cast<size_t>(nt) * static_cast<size_t>(words));

        float dl0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dl1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dl2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dl3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dr0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dr1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dr2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dr3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if constexpr (FUSE_DOWN_ROT) {
            auto issue_hrot_cpasync = [&](int kc, int buf) {
                const int k_off = kc << 7;
                const int c16 = tid & 15;
                const int r_t = tid >> 4;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int r = (m << 4) + r_t;
                    if (r < chunk_tok) {
                        const int c16_swiz = c16 ^ (r & 7);
                        const uint32_t dst_smem = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sm.xrot[buf][r][c16_swiz << 1]));
                        const void* src_gmem =
                            h_f16_in + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff) + k_off + (c16 << 3);
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                                     :: "r"(dst_smem), "l"(src_gmem) : "memory");
                    }
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            };

            issue_hrot_cpasync(0, 0);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                const int cur = kc & 1;
                if (kc + 1 < n_kc) {
                    issue_hrot_cpasync(kc + 1, cur ^ 1);
                }
                if (is_la) {
                    exl3_pf_kchunk_mma_4m_la<F16ACC>(sm.xrot[cur], tp, bpw, cb_id, lane, chunk_tok,
                                                     dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    tp += static_cast<size_t>(bpw) << 8;
                } else {
                    exl3_pf_kchunk_mma_dispatch<F16ACC>(sm.xrot[cur], tp, tile_step, bpw, cb_id, lane, chunk_tok,
                                                        dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                }
                if (kc + 1 < n_kc) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                }
                __syncthreads();
            }
        } else {
            // Pure cp.async.ca (8B/lane) pipeline for LoRA keep_unrotated_h path:
            // overlaps h_f16_in DRAM/L2 fetch for kc+1 with kc's 64 MMAs at ZERO extra SMEM!
            auto issue_h_cpasync = [&](int kc, int buf) {
                const uint16_t* hbase = h_f16_in + (kc << 7) + (lane << 2);
#pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = warp + (ri << 3);
                    if (r < chunk_tok) {
                        const uint32_t dst_smem = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sm.xrot[buf][r][lane]));
                        const void* src_gmem =
                            hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff);
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n"
                                     :: "r"(dst_smem), "l"(src_gmem) : "memory");
                    }
                }
                asm volatile("cp.async.commit_group;\n" ::: "memory");
            };
            auto transform_hrot = [&](int kc, int buf) {
                const int sw_c = lane ^ ((warp & 7) << 1);
                const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
                const uint2 suh_u2 = __ldg(reinterpret_cast<const uint2*>(suh_d + (kc << 7) + (lane << 2)));
                const float2 sf01 = exl3_unpack_h2(suh_u2.x);
                const float2 sf23 = exl3_unpack_h2(suh_u2.y);
#pragma unroll 1
                for (int ri = 0; ri < 8; ++ri) {
                    const int r = warp + (ri << 3);
                    if (r >= chunk_tok) break;
                    const uint2 h_cur = sm.xrot[buf][r][lane];
                    __syncwarp();
                    const float2 hf01 = exl3_unpack_h2(h_cur.x);
                    const float2 hf23 = exl3_unpack_h2(h_cur.y);
                    float v0 = hf01.x * sf01.x;
                    float v1 = hf01.y * sf01.y;
                    float v2 = hf23.x * sf23.x;
                    float v3 = hf23.y * sf23.y;
                    exl3_pf_warp_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.xrot[buf][r][sw_c] =
                        make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                }
            };

            issue_h_cpasync(0, 0);
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            transform_hrot(0, 0);
            __syncthreads();
#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                const int cur = kc & 1;
                if (kc + 1 < n_kc) {
                    issue_h_cpasync(kc + 1, cur ^ 1);
                }
                if (is_la) {
                    exl3_pf_kchunk_mma_4m_la<F16ACC>(sm.xrot[cur], tp, bpw, cb_id, lane, chunk_tok,
                                                     dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                    tp += static_cast<size_t>(bpw) << 8;
                } else {
                    exl3_pf_kchunk_mma_dispatch<F16ACC>(sm.xrot[cur], tp, tile_step, bpw, cb_id, lane, chunk_tok,
                                                        dl0, dl1, dl2, dl3, dr0, dr1, dr2, dr3);
                }
                if (kc + 1 < n_kc) {
                    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    transform_hrot(kc + 1, cur ^ 1);
                }
                __syncthreads();
            }
        }

        // Epilogue: H_128 + svh_d -> coalesced float4 stores to dm_f32_out
        const int groupID = lane >> 2;
        const int tid_g   = lane & 3;
        const int k0      = lane << 2;
        const int c0      = (warp << 4) + (tid_g << 1);
        const int n_base  = n_blk << 7;
        const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base;
        const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(svh_d + k0));
        const float2 sv01 = exl3_unpack_h2(sv_u2.x);
        const float2 sv23 = exl3_unpack_h2(sv_u2.y);

        auto run_down_epilogue_pass = [&](int pass,
                                          float d0l0, float d0l1, float d0l2, float d0l3,
                                          float d0r0, float d0r1, float d0r2, float d0r3,
                                          float d1l0, float d1l1, float d1l2, float d1l3,
                                          float d1r0, float d1r1, float d1r2, float d1r3) {
            if (pass > 0) __syncthreads();
            {
                const int r_lo = groupID;
                const int r_hi = groupID + 8;
                sm.ep[r_lo][c0 + 0] = d0l0; sm.ep[r_lo][c0 + 1] = d0l1;
                sm.ep[r_lo][c0 + 8] = d0r0; sm.ep[r_lo][c0 + 9] = d0r1;
                sm.ep[r_hi][c0 + 0] = d0l2; sm.ep[r_hi][c0 + 1] = d0l3;
                sm.ep[r_hi][c0 + 8] = d0r2; sm.ep[r_hi][c0 + 9] = d0r3;
            }
            if (((pass << 5) + 16) < chunk_tok) {
                const int r_lo = 16 + groupID;
                const int r_hi = 24 + groupID;
                sm.ep[r_lo][c0 + 0] = d1l0; sm.ep[r_lo][c0 + 1] = d1l1;
                sm.ep[r_lo][c0 + 8] = d1r0; sm.ep[r_lo][c0 + 9] = d1r1;
                sm.ep[r_hi][c0 + 0] = d1l2; sm.ep[r_hi][c0 + 1] = d1l3;
                sm.ep[r_hi][c0 + 8] = d1r2; sm.ep[r_hi][c0 + 9] = d1r3;
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int r_loc = warp + (ri << 3);
                const int r_abs = (pass << 5) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 y4 = *reinterpret_cast<const float4*>(&sm.ep[r_loc][k0]);
                    float y0 = y4.x, y1 = y4.y, y2 = y4.z, y3 = y4.w;
                    exl3_pf_warp_fwht_128_contig(y0, y1, y2, y3, lane);
                    const float o0 = y0 * sv01.x;
                    const float o1 = y1 * sv01.y;
                    const float o2 = y2 * sv23.x;
                    const float o3 = y3 * sv23.y;
                    if (b.scatter_acc != nullptr) {
                        const int32_t tok = __ldg(b.scatter_tok + (row0 + r_abs));
                        const float w = __ldg(b.scatter_w + (row0 + r_abs));
                        float* dst = b.scatter_acc +
                            static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + n_base + k0;
                        exl3_pf_red_add_f32(dst + 0, o0 * w);
                        exl3_pf_red_add_f32(dst + 1, o1 * w);
                        exl3_pf_red_add_f32(dst + 2, o2 * w);
                        exl3_pf_red_add_f32(dst + 3, o3 * w);
                    } else {
                        float* dst = dm_f32_out +
                            static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_embd) + n_base + k0;
                        *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
                    }
                }
            }
        };

        run_down_epilogue_pass(0,
                               dl0[0], dl1[0], dl2[0], dl3[0], dr0[0], dr1[0], dr2[0], dr3[0],
                               dl0[1], dl1[1], dl2[1], dl3[1], dr0[1], dr1[1], dr2[1], dr3[1]);
        if (chunk_tok > 32) {
            run_down_epilogue_pass(1,
                                   dl0[2], dl1[2], dl2[2], dl3[2], dr0[2], dr1[2], dr2[2], dr3[2],
                                   dl0[3], dl1[3], dl2[3], dl3[3], dr0[3], dr1[3], dr2[3], dr3[3]);
        }
        __syncthreads();
    }
#else
    (void) b; (void) tb; (void) h_f16_in;
    (void) n_embd; (void) n_ff; (void) dm_f32_out;
#endif
}

#else  // defined(__HIPCC__)

// ========================================================================================================
// Pillar A12: Upgraded AMD RDNA2/3/3.5/4 Wave32 Fused Direct EXL3 Grouped Prefill v2
//   - RDNA2 (gfx103x):
//       * GU v2:   256t (8 waves: warps 0..3 Gate + warps 4..7 Up IN PARALLEL on shared sX!), 8x8 acc/thread,
//                  ds_read_b128 (16 v_dot2 per ds_read_b128, 3x higher LDS efficiency!), HALF the barriers!
//       * Down v2: 128t (4 waves), 8x8 acc/thread, ds_read_b128 + v_dot2_f32_f16, 25.5 KiB LDS (2 WGs/CU!),
//                  supports direct scatter-add (b.scatter_acc != nullptr) & 0 scratch spills!
//   - RDNA3/3.5/4 (gfx11xx/gfx120x):
//       * Compile-guarded native FP16 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32[_gfx12])!
// ========================================================================================================

#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SLENDER_EXL3_HIP_PF_W11 1
#else
#define SLENDER_EXL3_HIP_PF_W11 0
#endif

#if (defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SLENDER_EXL3_HIP_PF_W12 1
#else
#define SLENDER_EXL3_HIP_PF_W12 0
#endif

#define SLENDER_EXL3_HIP_PF_WMMA (SLENDER_EXL3_HIP_PF_W11 || SLENDER_EXL3_HIP_PF_W12)

constexpr int kExl3HipPfV2SxStride = 68;   // 64 + 4 uint32 -> 16B aligned, 0 conflict on ds_read_b128
constexpr int kExl3HipPfV2SwStride = 136;  // 128 + 8 uint32 -> 16B aligned, 0 conflict on writes AND ds_read_b128

template <int MASK>
__device__ __forceinline__ void exl3_hip_pf2_fwht_stage(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float o0 = exl3_hip_shfl_xor_f32<MASK>(v0);
    const float o1 = exl3_hip_shfl_xor_f32<MASK>(v1);
    const float o2 = exl3_hip_shfl_xor_f32<MASK>(v2);
    const float o3 = exl3_hip_shfl_xor_f32<MASK>(v3);
    if (lane & MASK) {
        v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
    } else {
        v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
    }
}

__device__ __forceinline__ void exl3_hip_pf2_fwht_128_contig(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    exl3_hip_pf2_fwht_stage<1>(v0, v1, v2, v3, lane);
    exl3_hip_pf2_fwht_stage<2>(v0, v1, v2, v3, lane);
    exl3_hip_pf2_fwht_stage<4>(v0, v1, v2, v3, lane);
    exl3_hip_pf2_fwht_stage<8>(v0, v1, v2, v3, lane);
    exl3_hip_pf2_fwht_stage<16>(v0, v1, v2, v3, lane);
    v0 *= kExl3HadScale; v1 *= kExl3HadScale; v2 *= kExl3HadScale; v3 *= kExl3HadScale;
}

__device__ __forceinline__ void exl3_hip_pf2_decode_tile(uint32_t w_a, uint32_t w_b, int lane, int bpw, int words,
                                                         uint8_t cb_id, uint32_t& bl0, uint32_t& bl1,
                                                         uint32_t& br0, uint32_t& br1) {
    int ld = lane;
    asm volatile("" : "+v"(ld));
    if (cb_id == kExl3CbMul1) {
        switch (bpw) {
            case 3:  exl3_hip_decode_lane_tile_reg<3,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 4:  exl3_hip_decode_lane_tile_reg<4,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 5:  exl3_hip_decode_lane_tile_reg<5,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 6:  exl3_hip_decode_lane_tile_reg<6,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 7:  exl3_hip_decode_lane_tile_reg<7,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 8:  exl3_hip_decode_lane_tile_reg<8,  kExl3CbMul1>({w_a},      ld, cb_id, bl0, bl1, br0, br1); return;
            case 9:  exl3_hip_decode_lane_tile_reg<9,  kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); return;
            case 10: exl3_hip_decode_lane_tile_reg<10, kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); return;
            case 12: exl3_hip_decode_lane_tile_reg<12, kExl3CbMul1>({w_a, w_b}, ld, cb_id, bl0, bl1, br0, br1); return;
            default: break;
        }
    }
    exl3_decode_lane_tile_3word(w_a, w_b, ld, bpw, words, cb_id, bl0, bl1, br0, br1);
}

__device__ __forceinline__ void exl3_hip_pf2_store_sw_col(uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
                                                          int tile_in_blk, int lane,
                                                          uint32_t (&sW)[8][kExl3HipPfV2SwStride]) {
    const int r_pair = lane & 3;
    const int col_l  = (tile_in_blk << 4) + (lane >> 2);
    sW[r_pair][col_l]         = bl0;
    sW[r_pair + 4][col_l]     = bl1;
    sW[r_pair][col_l + 8]     = br0;
    sW[r_pair + 4][col_l + 8] = br1;
}

// 8x8 ds_read_b128 + v_dot2_f32_f16 micro-kernel: 4 ds_read_b128 -> 64 fdot2 (16 fdot2 / ds_read_b128!)
__device__ __forceinline__ void exl3_hip_pf2_fma_8x8(const uint32_t (&sX)[64][kExl3HipPfV2SxStride],
                                                     const uint32_t (&sW)[8][kExl3HipPfV2SwStride],
                                                     int kt_loc, int m_base, int n_base0, int n_base1,
                                                     float (&acc)[8][8]) {
    const int k2_base = kt_loc << 3;
#pragma unroll 1
    for (int k2_loc = 0; k2_loc < 8; ++k2_loc) {
        const int k2 = k2_base + k2_loc;
        const uint4 x0 = *reinterpret_cast<const uint4*>(&sX[k2][m_base]);
        const uint4 x1 = *reinterpret_cast<const uint4*>(&sX[k2][m_base + 4]);
        const uint4 w0 = *reinterpret_cast<const uint4*>(&sW[k2_loc][n_base0]);
        const uint4 w1 = *reinterpret_cast<const uint4*>(&sW[k2_loc][n_base1]);
        const uint32_t xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int im = 0; im < 8; ++im) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[im][j] = exl3_fdot2(xv[im], wv[j], acc[im][j]);
            }
        }
    }
}

// Kernel 1 (RDNA2): Parallel 8x8 Gate+Up+SwiGLU/GeGLU (256 threads: warps 0..3 Gate, warps 4..7 Up)
template <bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(256, 1)
exl3_prefill_gu_hip_v2_kernel(Exl3PrefillBatch b,
                              Exl3PfTables tb,
                              const uint16_t* __restrict__ x_f16,
                              const int32_t* __restrict__ src,
                              int n_embd,
                              int n_ff,
                              int act,
                              uint16_t* __restrict__ h_f16_out) {
    union SmemHipGU64V2 {
        struct {
            uint32_t sX[64][kExl3HipPfV2SxStride];       // 17,408 B
            uint32_t sW[2][2][8][kExl3HipPfV2SwStride];  // 17,408 B: [buf][proj][k2_loc][col]
        } kphase;
        float ep[2][16][kExl3PfEpStride];                // 16,896 B: [proj][row16][col128]
    };
    __shared__ __align__(16) SmemHipGU64V2 sm;
    __shared__ int32_t s_tok[kExl3PrefillTileRows];

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_ff >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..7
    const int lane    = tid & 31;
    const int proj    = warp >> 2;      // 0 = Gate (warps 0..3), 1 = Up (warps 4..7)
    const int w_in_p  = warp & 3;       // 0..3 within proj
    const int wm      = w_in_p >> 1;    // 0..1 (32 rows/wave)
    const int wn      = w_in_p & 1;     // 0..1 (64 cols/wave)
    const int lm      = lane >> 3;      // 0..3 (8 rows/lane)
    const int ln      = lane & 7;       // 0..7 (8 cols/lane as 2 x uint4)
    const int m_base  = (wm << 5) + (lm << 3);
    const int n_base0 = (wn << 6) + (ln << 2);
    const int n_base1 = n_base0 + 32;
    const int k0      = lane << 2;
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
        const int bpw         = static_cast<int>(hdr->bpw_x2[proj]);
        const int words       = 4 * bpw;
        const size_t step     = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
        const bool lo_lane    = (lane < words);
        const bool hi_lane    = (words > 32) && (lane + 32 < words);
        // Each of the 4 warps in `proj` decodes 2 tiles: tile_in_blk = 2*w_in_p and 2*w_in_p + 1
        const int tile_loc0   = w_in_p << 1;
        const int nt0         = (n_blk << 3) + tile_loc0;
        const uint32_t* base_mat = reinterpret_cast<const uint32_t*>(
            blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));

        float acc[8][8];
#pragma unroll
        for (int im = 0; im < 8; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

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
                    exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
                    sm.kphase.sX[(lane << 1) + 0][r] = exl3_pack_h2_rn(v0, v1);
                    sm.kphase.sX[(lane << 1) + 1][r] = exl3_pack_h2_rn(v2, v3);
                } else {
                    sm.kphase.sX[(lane << 1) + 0][r] = 0u;
                    sm.kphase.sX[(lane << 1) + 1][r] = 0u;
                }
            }
        };

        auto run_kc_kloop = [&](int kc, bool active_proj) {
            const uint32_t* tp0 = base_mat +
                (static_cast<size_t>(kc << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
                static_cast<size_t>(words);
            const uint32_t* tp1 = tp0 + static_cast<size_t>(words);
            uint32_t c0a = (active_proj && lo_lane) ? exl3_hip_gload_u32(tp0 + lane) : 0u;
            uint32_t c0b = (active_proj && hi_lane) ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
            uint32_t c1a = (active_proj && lo_lane) ? exl3_hip_gload_u32(tp1 + lane) : 0u;
            uint32_t c1b = (active_proj && hi_lane) ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
            tp0 += step; tp1 += step;

#pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int buf = kt_loc & 1;
                if (active_proj) {
                    uint32_t bl0, bl1, br0, br1;
                    exl3_hip_pf2_decode_tile(c0a, c0b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                    exl3_hip_pf2_store_sw_col(bl0, bl1, br0, br1, tile_loc0, lane, sm.kphase.sW[buf][proj]);
                    exl3_hip_pf2_decode_tile(c1a, c1b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                    exl3_hip_pf2_store_sw_col(bl0, bl1, br0, br1, tile_loc0 + 1, lane, sm.kphase.sW[buf][proj]);
                }
                __syncthreads();
                if (kt_loc < 7 && active_proj) {
                    c0a = lo_lane ? exl3_hip_gload_u32(tp0 + lane) : 0u;
                    c0b = hi_lane ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
                    c1a = lo_lane ? exl3_hip_gload_u32(tp1 + lane) : 0u;
                    c1b = hi_lane ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
                    tp0 += step; tp1 += step;
                }
                if (active_proj && m_base < chunk_tok) {
                    exl3_hip_pf2_fma_8x8(sm.kphase.sX, sm.kphase.sW[buf][proj], kt_loc, m_base, n_base0, n_base1, acc);
                }
            }
        };

        if (shared_suh) {
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                load_sx_proj(kc, suh_g);
                run_kc_kloop(kc, true);
            }
        } else {
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
            const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[1]);
#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                if (kc > 0) __syncthreads();
                load_sx_proj(kc, suh_g);
                run_kc_kloop(kc, proj == 0);
                __syncthreads();
                load_sx_proj(kc, suh_u);
                run_kc_kloop(kc, proj == 1);
            }
        }

        // Fused Epilogue: 4 passes of 16 rows (Gate & Up scatter simultaneously!)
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
            if (wm == (pass >> 1) && (lm >> 1) == (pass & 1)) {
                const int r_ep0 = (lm & 1) << 3;
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    *reinterpret_cast<float4*>(&sm.ep[proj][r_ep0 + im][n_base0]) =
                        make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                    *reinterpret_cast<float4*>(&sm.ep[proj][r_ep0 + im][n_base1]) =
                        make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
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
                    exl3_hip_pf2_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_hip_pf2_fwht_128_contig(u0, u1, u2, u3, lane);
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
                        float v0 = hf01.x * sfd01.x, v1 = hf01.y * sfd01.y;
                        float v2 = hf23.x * sfd23.x, v3 = hf23.y * sfd23.y;
                        exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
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

// Kernel 2 (RDNA2): 8x8 Down Projection (128 threads = 4 waves, 25.5 KiB LDS -> 2 WGs/CU, 0 spills!)
template <bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(128, 2)
exl3_prefill_down_hip_v2_kernel(Exl3PrefillBatch b,
                                Exl3PfTables tb,
                                const uint16_t* __restrict__ h_f16_in,
                                int n_embd,
                                int n_ff,
                                float* __restrict__ dm_f32_out) {
    union SmemHipDown64V2 {
        struct {
            uint32_t sX[64][kExl3HipPfV2SxStride];     // 17,408 B
            uint32_t sW[2][8][kExl3HipPfV2SwStride];   //  8,704 B -> Total 26,112 B (25.5 KiB <= 32 KiB -> 2 WGs/CU!)
        } kphase;
        float ep[32][kExl3PfEpStride];                 // 16,896 B
    };
    __shared__ __align__(16) SmemHipDown64V2 sm;

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_embd >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;       // 0..3
    const int lane    = tid & 31;
    const int wm      = warp >> 1;      // 0..1 (32 rows/wave)
    const int wn      = warp & 1;       // 0..1 (64 cols/wave)
    const int lm      = lane >> 3;      // 0..3 (8 rows/lane)
    const int ln      = lane & 7;       // 0..7 (8 cols/lane as 2 x uint4)
    const int m_base  = (wm << 5) + (lm << 3);
    const int n_base0 = (wn << 6) + (ln << 2);
    const int n_base1 = n_base0 + 32;
    const int k0      = lane << 2;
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
        const int tile_loc0   = warp << 1;
        const int nt0         = (n_blk << 3) + tile_loc0;
        const size_t tile_step = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
        const bool lo_lane    = (lane < words);
        const bool hi_lane    = (words > 32) && (lane + 32 < words);
        const uint32_t* tp0   = reinterpret_cast<const uint32_t*>(blob + hdr->down_off) +
                                static_cast<size_t>(nt0) * static_cast<size_t>(words);
        const uint32_t* tp1   = tp0 + static_cast<size_t>(words);

        float acc[8][8];
#pragma unroll
        for (int im = 0; im < 8; ++im)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[im][j] = 0.0f;

#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            if (kc > 0) __syncthreads();
            const int k_off = kc << 7;
            const uint16_t* hbase = h_f16_in + k_off + k0;
            if constexpr (FUSE_DOWN_ROT) {
#pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp + (ri << 2);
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
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp + (ri << 2);
                    if (r < chunk_tok) {
                        const uint2 h_u2 = *reinterpret_cast<const uint2*>(
                            hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff));
                        const float2 hf01 = exl3_unpack_h2(h_u2.x);
                        const float2 hf23 = exl3_unpack_h2(h_u2.y);
                        float v0 = hf01.x * sf01.x, v1 = hf01.y * sf01.y;
                        float v2 = hf23.x * sf23.x, v3 = hf23.y * sf23.y;
                        exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
                        sm.kphase.sX[(lane << 1) + 0][r] = exl3_pack_h2_rn(v0, v1);
                        sm.kphase.sX[(lane << 1) + 1][r] = exl3_pack_h2_rn(v2, v3);
                    } else {
                        sm.kphase.sX[(lane << 1) + 0][r] = 0u;
                        sm.kphase.sX[(lane << 1) + 1][r] = 0u;
                    }
                }
            }

            uint32_t c0a = lo_lane ? exl3_hip_gload_u32(tp0 + lane) : 0u;
            uint32_t c0b = hi_lane ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
            uint32_t c1a = lo_lane ? exl3_hip_gload_u32(tp1 + lane) : 0u;
            uint32_t c1b = hi_lane ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
            tp0 += tile_step; tp1 += tile_step;
#pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const int buf = kt_loc & 1;
                uint32_t bl0, bl1, br0, br1;
                exl3_hip_pf2_decode_tile(c0a, c0b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                exl3_hip_pf2_store_sw_col(bl0, bl1, br0, br1, tile_loc0, lane, sm.kphase.sW[buf]);
                exl3_hip_pf2_decode_tile(c1a, c1b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                exl3_hip_pf2_store_sw_col(bl0, bl1, br0, br1, tile_loc0 + 1, lane, sm.kphase.sW[buf]);
                __syncthreads();
                if (kt_loc < 7) {
                    c0a = lo_lane ? exl3_hip_gload_u32(tp0 + lane) : 0u;
                    c0b = hi_lane ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
                    c1a = lo_lane ? exl3_hip_gload_u32(tp1 + lane) : 0u;
                    c1b = hi_lane ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
                    tp0 += tile_step; tp1 += tile_step;
                }
                if (m_base < chunk_tok) {
                    exl3_hip_pf2_fma_8x8(sm.kphase.sX, sm.kphase.sW[buf], kt_loc, m_base, n_base0, n_base1, acc);
                }
            }
        }

        const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base_blk;
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_d + k0);
        const float2 sv01 = exl3_unpack_h2(sv_u2.x);
        const float2 sv23 = exl3_unpack_h2(sv_u2.y);

        __syncthreads();
#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if ((pass << 5) >= chunk_tok) break;
            if (pass > 0) __syncthreads();
            if (wm == pass) {
                const int r_ep0 = lm << 3;
#pragma unroll
                for (int im = 0; im < 8; ++im) {
                    *reinterpret_cast<float4*>(&sm.ep[r_ep0 + im][n_base0]) =
                        make_float4(acc[im][0], acc[im][1], acc[im][2], acc[im][3]);
                    *reinterpret_cast<float4*>(&sm.ep[r_ep0 + im][n_base1]) =
                        make_float4(acc[im][4], acc[im][5], acc[im][6], acc[im][7]);
                }
            }
            __syncthreads();

#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r_loc = warp + (ri << 2);
                const int r_abs = (pass << 5) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 y4 = *reinterpret_cast<const float4*>(&sm.ep[r_loc][k0]);
                    float y0 = y4.x, y1 = y4.y, y2 = y4.z, y3 = y4.w;
                    exl3_hip_pf2_fwht_128_contig(y0, y1, y2, y3, lane);
                    const float o0 = y0 * sv01.x, o1 = y1 * sv01.y, o2 = y2 * sv23.x, o3 = y3 * sv23.y;
                    if (b.scatter_acc != nullptr) {
                        const int32_t tok = __ldg(b.scatter_tok + (row0 + r_abs));
                        const float w = __ldg(b.scatter_w + (row0 + r_abs));
                        float* dst = b.scatter_acc +
                            static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + n_base_blk + k0;
                        atomicAdd(dst + 0, o0 * w);
                        atomicAdd(dst + 1, o1 * w);
                        atomicAdd(dst + 2, o2 * w);
                        atomicAdd(dst + 3, o3 * w);
                    } else {
                        float* dst = dm_f32_out +
                            static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_embd) + n_base_blk + k0;
                        *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ========================================================================================================
// RDNA 3 / 3.5 / 4 (gfx11xx / gfx120x) Native FP16 WMMA Fused EXL3 Prefill Kernels
// ========================================================================================================
#if SLENDER_EXL3_HIP_PF_WMMA
#if SLENDER_EXL3_HIP_PF_W11
constexpr int kExl3WmmaKL = 16;
#define EXL3_W_KOFF(hi) 0
#define EXL3_W_ROW(i, hi) (2 * (i) + (hi))
#else
constexpr int kExl3WmmaKL = 8;
#define EXL3_W_KOFF(hi) ((hi) * 8)
#define EXL3_W_ROW(i, hi) ((hi) * 8 + (i))
#endif

typedef _Float16 exl3_wh_t __attribute__((ext_vector_type(kExl3WmmaKL)));
typedef float exl3_wf8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ exl3_wf8_t exl3_hip_wmma_f16(const uint16_t* a_ptr, const uint16_t* b_ptr, exl3_wf8_t c) {
    exl3_wh_t af, bf;
    __builtin_memcpy(&af, a_ptr, sizeof(af));
    __builtin_memcpy(&bf, b_ptr, sizeof(bf));
#if SLENDER_EXL3_HIP_PF_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, c);
#endif
}

__device__ __forceinline__ void exl3_hip_pf2_store_sw_wmma(uint32_t bl0, uint32_t bl1, uint32_t br0, uint32_t br1,
                                                           int tile_in_blk, int lane, uint16_t (&sW)[128][24]) {
    const int r_pair = lane & 3;
    const int col_l  = (tile_in_blk << 4) + (lane >> 2);
    uint32_t* rl = reinterpret_cast<uint32_t*>(&sW[col_l][0]);
    uint32_t* rr = reinterpret_cast<uint32_t*>(&sW[col_l + 8][0]);
    rl[r_pair]     = bl0;
    rl[r_pair + 4] = bl1;
    rr[r_pair]     = br0;
    rr[r_pair + 4] = br1;
}

template <bool FUSE_DOWN_ROT = false>
__global__ void __launch_bounds__(256, 2)
exl3_prefill_gu_hip_wmma_kernel(Exl3PrefillBatch b,
                                Exl3PfTables tb,
                                const uint16_t* __restrict__ x_f16,
                                const int32_t* __restrict__ src,
                                int n_embd,
                                int n_ff,
                                int act,
                                uint16_t* __restrict__ h_f16_out) {
    union SmemHipGUWmma {
        struct {
            uint16_t sX[64][136];       // 17,408 B row-major [row][k]
            uint16_t sW[2][128][24];    // 12,288 B row-major [proj][col][k16]
        } kphase;
        float ep[2][16][kExl3PfEpStride];
    };
    __shared__ __align__(16) SmemHipGUWmma sm;
    __shared__ int32_t s_tok[kExl3PrefillTileRows];

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_ff >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int proj   = warp >> 2;
    const int w_in_p = warp & 3;
    const int wm     = w_in_p >> 1;
    const int wn     = w_in_p & 1;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int k0     = lane << 2;
    const int n_tiles = n_ff >> 4;
    const int n_kc   = n_embd >> 7;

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

        if (tid < chunk_tok) s_tok[tid] = (src != nullptr) ? src[row0 + tid] : (row0 + tid);
        __syncthreads();

        const Exl3ExpertHeader* hdr = reinterpret_cast<const Exl3ExpertHeader*>(blob);
        const uint8_t cb_id   = hdr->cb_id;
        const bool shared_suh = (hdr->flags & kExl3FlagSharedGuSuh) != 0u;
        const int n_base_blk  = n_blk << 7;
        const int bpw         = static_cast<int>(hdr->bpw_x2[proj]);
        const int words       = 4 * bpw;
        const size_t step     = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
        const bool lo_lane    = (lane < words);
        const bool hi_lane    = (words > 32) && (lane + 32 < words);
        const int tile_loc0   = w_in_p << 1;
        const int nt0         = (n_blk << 3) + tile_loc0;
        const uint32_t* base_mat = reinterpret_cast<const uint32_t*>(
            blob + ((proj == 0) ? hdr->gate_off : hdr->up_off));

        exl3_wf8_t acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = exl3_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        auto load_sx_wmma = [&](int kc, const uint16_t* suh_ptr) {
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
                    exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
                    *reinterpret_cast<uint2*>(&sm.kphase.sX[r][k0]) =
                        make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                } else {
                    *reinterpret_cast<uint2*>(&sm.kphase.sX[r][k0]) = make_uint2(0u, 0u);
                }
            }
        };

        auto run_kc_wmma = [&](int kc, bool active_proj) {
            const uint32_t* tp0 = base_mat +
                (static_cast<size_t>(kc << 3) * static_cast<size_t>(n_tiles) + static_cast<size_t>(nt0)) *
                static_cast<size_t>(words);
            const uint32_t* tp1 = tp0 + static_cast<size_t>(words);
#pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                if (active_proj) {
                    const uint32_t c0a = lo_lane ? exl3_hip_gload_u32(tp0 + lane) : 0u;
                    const uint32_t c0b = hi_lane ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
                    const uint32_t c1a = lo_lane ? exl3_hip_gload_u32(tp1 + lane) : 0u;
                    const uint32_t c1b = hi_lane ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
                    uint32_t bl0, bl1, br0, br1;
                    exl3_hip_pf2_decode_tile(c0a, c0b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                    exl3_hip_pf2_store_sw_wmma(bl0, bl1, br0, br1, tile_loc0, lane, sm.kphase.sW[proj]);
                    exl3_hip_pf2_decode_tile(c1a, c1b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                    exl3_hip_pf2_store_sw_wmma(bl0, bl1, br0, br1, tile_loc0 + 1, lane, sm.kphase.sW[proj]);
                    tp0 += step; tp1 += step;
                }
                __syncthreads();
                if (active_proj) {
                    const int x_koff = (kt_loc << 4) + EXL3_W_KOFF(hi);
                    const int w_koff = EXL3_W_KOFF(hi);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const uint16_t* ap = &sm.kphase.sX[wm * 32 + mt * 16 + l16][x_koff];
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            acc[mt][nt] = exl3_hip_wmma_f16(ap, &sm.kphase.sW[proj][wn * 64 + nt * 16 + l16][w_koff], acc[mt][nt]);
                        }
                    }
                }
                __syncthreads();
            }
        };

        if (shared_suh) {
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                load_sx_wmma(kc, suh_g);
                run_kc_wmma(kc, true);
            }
        } else {
            const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[0]);
            const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[1]);
#pragma unroll 1
            for (int kc = 0; kc < n_kc; ++kc) {
                load_sx_wmma(kc, suh_g);
                run_kc_wmma(kc, proj == 0);
                load_sx_wmma(kc, suh_u);
                run_kc_wmma(kc, proj == 1);
            }
        }

        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[0]) + n_base_blk;
        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[1]) + n_base_blk;
        const uint2 svg_u2 = *reinterpret_cast<const uint2*>(svh_g + k0);
        const uint2 svu_u2 = *reinterpret_cast<const uint2*>(svh_u + k0);
        const float2 svg01 = exl3_unpack_h2(svg_u2.x);
        const float2 svg23 = exl3_unpack_h2(svg_u2.y);
        const float2 svu01 = exl3_unpack_h2(svu_u2.x);
        const float2 svu23 = exl3_unpack_h2(svu_u2.y);
        float2 sfd01 = make_float2(0.0f, 0.0f), sfd23 = make_float2(0.0f, 0.0f);
        if constexpr (FUSE_DOWN_ROT) {
            const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]) + n_base_blk;
            const uint2 sd_u2 = *reinterpret_cast<const uint2*>(suh_d + k0);
            sfd01 = exl3_unpack_h2(sd_u2.x);
            sfd23 = exl3_unpack_h2(sd_u2.y);
        }

#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            if ((pass << 4) >= chunk_tok) break;
            if (pass > 0) __syncthreads();
            if (wm == (pass >> 1)) {
                const int mt = pass & 1;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = wn * 64 + nt * 16 + l16;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sm.ep[proj][EXL3_W_ROW(i, hi)][col] = acc[mt][nt][i];
                    }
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
                    exl3_hip_pf2_fwht_128_contig(g0, g1, g2, g3, lane);
                    g0 *= svg01.x; g1 *= svg01.y; g2 *= svg23.x; g3 *= svg23.y;

                    const float4 u4 = *reinterpret_cast<const float4*>(&sm.ep[1][r_loc][k0]);
                    float u0 = u4.x, u1 = u4.y, u2 = u4.z, u3 = u4.w;
                    exl3_hip_pf2_fwht_128_contig(u0, u1, u2, u3, lane);
                    u0 *= svu01.x; u1 *= svu01.y; u2 *= svu23.x; u3 *= svu23.y;

                    const uint32_t hp01 = exl3_pack_h2_rn(exl3_pf_sat_f16(exl3_apply_act(g0, u0, act)),
                                                          exl3_pf_sat_f16(exl3_apply_act(g1, u1, act)));
                    const uint32_t hp23 = exl3_pack_h2_rn(exl3_pf_sat_f16(exl3_apply_act(g2, u2, act)),
                                                          exl3_pf_sat_f16(exl3_apply_act(g3, u3, act)));
                    uint2 out_u2;
                    if constexpr (FUSE_DOWN_ROT) {
                        const float2 hf01 = exl3_unpack_h2(hp01), hf23 = exl3_unpack_h2(hp23);
                        float v0 = hf01.x * sfd01.x, v1 = hf01.y * sfd01.y;
                        float v2 = hf23.x * sfd23.x, v3 = hf23.y * sfd23.y;
                        exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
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
__global__ void __launch_bounds__(128, 2)
exl3_prefill_down_hip_wmma_kernel(Exl3PrefillBatch b,
                                  Exl3PfTables tb,
                                  const uint16_t* __restrict__ h_f16_in,
                                  int n_embd,
                                  int n_ff,
                                  float* __restrict__ dm_f32_out) {
    union SmemHipDownWmma {
        struct {
            uint16_t sX[64][136];       // 17,408 B
            uint16_t sW[128][24];       //  6,144 B -> Total 23,552 B (23.0 KiB -> 2 WGs/CU!)
        } kphase;
        float ep[32][kExl3PfEpStride];
    };
    __shared__ __align__(16) SmemHipDownWmma sm;

    const int t0 = tb.ts[b.e0];
    const int t1 = tb.ts[b.e1];
    const int n_nb = n_embd >> 7;
    const int total_items = (t1 - t0) * n_nb;
    if (total_items <= 0) return;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int wm     = warp >> 1;
    const int wn     = warp & 1;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int k0     = lane << 2;
    const int n_tiles = n_embd >> 4;
    const int n_kc   = n_ff >> 7;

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
        const int tile_loc0   = warp << 1;
        const int nt0         = (n_blk << 3) + tile_loc0;
        const size_t tile_step = static_cast<size_t>(n_tiles) * static_cast<size_t>(words);
        const bool lo_lane    = (lane < words);
        const bool hi_lane    = (words > 32) && (lane + 32 < words);
        const uint32_t* tp0   = reinterpret_cast<const uint32_t*>(blob + hdr->down_off) +
                                static_cast<size_t>(nt0) * static_cast<size_t>(words);
        const uint32_t* tp1   = tp0 + static_cast<size_t>(words);

        exl3_wf8_t acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = exl3_wf8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
        for (int kc = 0; kc < n_kc; ++kc) {
            const int k_off = kc << 7;
            const uint16_t* hbase = h_f16_in + k_off + k0;
            if constexpr (FUSE_DOWN_ROT) {
#pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp + (ri << 2);
                    *reinterpret_cast<uint2*>(&sm.kphase.sX[r][k0]) = (r < chunk_tok)
                        ? *reinterpret_cast<const uint2*>(hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff))
                        : make_uint2(0u, 0u);
                }
            } else {
                const uint16_t* suh_d = reinterpret_cast<const uint16_t*>(blob + hdr->suh_off[2]);
                const uint2 sd_u2 = *reinterpret_cast<const uint2*>(suh_d + k_off + k0);
                const float2 sf01 = exl3_unpack_h2(sd_u2.x), sf23 = exl3_unpack_h2(sd_u2.y);
#pragma unroll 1
                for (int ri = 0; ri < 16; ++ri) {
                    const int r = warp + (ri << 2);
                    if (r < chunk_tok) {
                        const uint2 h_u2 = *reinterpret_cast<const uint2*>(
                            hbase + static_cast<size_t>(row0 + r) * static_cast<size_t>(n_ff));
                        const float2 hf01 = exl3_unpack_h2(h_u2.x), hf23 = exl3_unpack_h2(h_u2.y);
                        float v0 = hf01.x * sf01.x, v1 = hf01.y * sf01.y;
                        float v2 = hf23.x * sf23.x, v3 = hf23.y * sf23.y;
                        exl3_hip_pf2_fwht_128_contig(v0, v1, v2, v3, lane);
                        *reinterpret_cast<uint2*>(&sm.kphase.sX[r][k0]) =
                            make_uint2(exl3_pack_h2_rn(v0, v1), exl3_pack_h2_rn(v2, v3));
                    } else {
                        *reinterpret_cast<uint2*>(&sm.kphase.sX[r][k0]) = make_uint2(0u, 0u);
                    }
                }
            }

#pragma unroll 1
            for (int kt_loc = 0; kt_loc < 8; ++kt_loc) {
                const uint32_t c0a = lo_lane ? exl3_hip_gload_u32(tp0 + lane) : 0u;
                const uint32_t c0b = hi_lane ? exl3_hip_gload_u32(tp0 + lane + 32) : 0u;
                const uint32_t c1a = lo_lane ? exl3_hip_gload_u32(tp1 + lane) : 0u;
                const uint32_t c1b = hi_lane ? exl3_hip_gload_u32(tp1 + lane + 32) : 0u;
                uint32_t bl0, bl1, br0, br1;
                exl3_hip_pf2_decode_tile(c0a, c0b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                exl3_hip_pf2_store_sw_wmma(bl0, bl1, br0, br1, tile_loc0, lane, sm.kphase.sW);
                exl3_hip_pf2_decode_tile(c1a, c1b, lane, bpw, words, cb_id, bl0, bl1, br0, br1);
                exl3_hip_pf2_store_sw_wmma(bl0, bl1, br0, br1, tile_loc0 + 1, lane, sm.kphase.sW);
                tp0 += tile_step; tp1 += tile_step;
                __syncthreads();
                const int x_koff = (kt_loc << 4) + EXL3_W_KOFF(hi);
                const int w_koff = EXL3_W_KOFF(hi);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint16_t* ap = &sm.kphase.sX[wm * 32 + mt * 16 + l16][x_koff];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        acc[mt][nt] = exl3_hip_wmma_f16(ap, &sm.kphase.sW[wn * 64 + nt * 16 + l16][w_koff], acc[mt][nt]);
                    }
                }
                __syncthreads();
            }
        }

        const uint16_t* svh_d = reinterpret_cast<const uint16_t*>(blob + hdr->svh_off[2]) + n_base_blk;
        const uint2 sv_u2 = *reinterpret_cast<const uint2*>(svh_d + k0);
        const float2 sv01 = exl3_unpack_h2(sv_u2.x), sv23 = exl3_unpack_h2(sv_u2.y);

#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            if ((pass << 5) >= chunk_tok) break;
            if (pass > 0) __syncthreads();
            if (wm == pass) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int col = wn * 64 + nt * 16 + l16;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            sm.ep[mt * 16 + EXL3_W_ROW(i, hi)][col] = acc[mt][nt][i];
                        }
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int ri = 0; ri < 8; ++ri) {
                const int r_loc = warp + (ri << 2);
                const int r_abs = (pass << 5) + r_loc;
                if (r_abs < chunk_tok) {
                    const float4 y4 = *reinterpret_cast<const float4*>(&sm.ep[r_loc][k0]);
                    float y0 = y4.x, y1 = y4.y, y2 = y4.z, y3 = y4.w;
                    exl3_hip_pf2_fwht_128_contig(y0, y1, y2, y3, lane);
                    const float o0 = y0 * sv01.x, o1 = y1 * sv01.y, o2 = y2 * sv23.x, o3 = y3 * sv23.y;
                    if (b.scatter_acc != nullptr) {
                        const int32_t tok = __ldg(b.scatter_tok + (row0 + r_abs));
                        const float w = __ldg(b.scatter_w + (row0 + r_abs));
                        float* dst = b.scatter_acc +
                            static_cast<size_t>(tok) * static_cast<size_t>(n_embd) + n_base_blk + k0;
                        atomicAdd(dst + 0, o0 * w);
                        atomicAdd(dst + 1, o1 * w);
                        atomicAdd(dst + 2, o2 * w);
                        atomicAdd(dst + 3, o3 * w);
                    } else {
                        float* dst = dm_f32_out +
                            static_cast<size_t>(row0 + r_abs) * static_cast<size_t>(n_embd) + n_base_blk + k0;
                        *reinterpret_cast<float4*>(dst) = make_float4(o0, o1, o2, o3);
                    }
                }
            }
        }
        __syncthreads();
    }
}
#endif  // SLENDER_EXL3_HIP_PF_WMMA

inline bool exl3_hip_pf_arch_default_on() noexcept {
    static int cached[64] = {};  // 0 unknown, 1 off, 2 on (gfx103x / gfx11xx / gfx12xx)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        cudaDeviceProp prop{};
        const bool ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) &&
                        (prop.warpSize == 32) &&
                        (std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ||
                         std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
        (void) cudaGetLastError();
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
}

inline bool exl3_hip_pf_wmma_ok() noexcept {
#if SLENDER_EXL3_HIP_PF_WMMA
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    if (cached[dev] == 0) {
        cudaDeviceProp prop{};
        const bool ok = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) &&
                        (prop.warpSize == 32) &&
                        (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
                         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
        (void) cudaGetLastError();
        cached[dev] = ok ? 2 : 1;
    }
    return cached[dev] == 2;
#else
    return false;
#endif
}

inline void exl3_prefill_experts_hip_v2(const Exl3PrefillBatch& b,
                                        const Exl3PfTables& tb,
                                        unsigned gu_blocks,
                                        unsigned dn_blocks,
                                        bool fuse_hrot,
                                        int bench_phase,
                                        const uint16_t* x_f16,
                                        const int32_t* src,
                                        int n_embd,
                                        int n_ff,
                                        int act,
                                        uint16_t* h_f16,
                                        float* dm_f32,
                                        cudaStream_t s) {
    const bool use_wmma = exl3_hip_pf_wmma_ok();
    if (bench_phase != 2) {
#if SLENDER_EXL3_HIP_PF_WMMA
        if (use_wmma) {
            if (fuse_hrot) {
                exl3_prefill_gu_hip_wmma_kernel<true><<<gu_blocks, 256, 0, s>>>(
                    b, tb, x_f16, src, n_embd, n_ff, act, h_f16);
            } else {
                exl3_prefill_gu_hip_wmma_kernel<false><<<gu_blocks, 256, 0, s>>>(
                    b, tb, x_f16, src, n_embd, n_ff, act, h_f16);
            }
        } else
#endif
        {
            if (fuse_hrot) {
                exl3_prefill_gu_hip_v2_kernel<true><<<gu_blocks, 256, 0, s>>>(
                    b, tb, x_f16, src, n_embd, n_ff, act, h_f16);
            } else {
                exl3_prefill_gu_hip_v2_kernel<false><<<gu_blocks, 256, 0, s>>>(
                    b, tb, x_f16, src, n_embd, n_ff, act, h_f16);
            }
        }
    }
    if (bench_phase != 1) {
#if SLENDER_EXL3_HIP_PF_WMMA
        if (use_wmma) {
            if (fuse_hrot) {
                exl3_prefill_down_hip_wmma_kernel<true><<<dn_blocks, 128, 0, s>>>(
                    b, tb, h_f16, n_embd, n_ff, dm_f32);
            } else {
                exl3_prefill_down_hip_wmma_kernel<false><<<dn_blocks, 128, 0, s>>>(
                    b, tb, h_f16, n_embd, n_ff, dm_f32);
            }
        } else
#endif
        {
            if (fuse_hrot) {
                exl3_prefill_down_hip_v2_kernel<true><<<dn_blocks, 128, 0, s>>>(
                    b, tb, h_f16, n_embd, n_ff, dm_f32);
            } else {
                exl3_prefill_down_hip_v2_kernel<false><<<dn_blocks, 128, 0, s>>>(
                    b, tb, h_f16, n_embd, n_ff, dm_f32);
            }
        }
    }
    (void) use_wmma;
}

#endif  // !defined(__HIPCC__)

#endif  // !defined(SLENDER_HIP_GFX906)

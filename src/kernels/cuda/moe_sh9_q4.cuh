// src/kernels/cuda/moe_sh9_q4.cuh - Universal sm_80+ Zero-Spill sh9_v2 (All-UD Quants, N=2048, FF=512, T<=8).
//
// MIT License
// Copyright (c) 2026 Slender contributors
//
// Pillar S06 (`sh9_v2`):
//   - Universal Ampere+ (sm_80/86/89/120), MSVC 14.44 clean, STACK:0 LOCAL:0 across ALL UD quant types:
//       Q4_0(2), Q4_1(3), Q5_0(6), Q5_1(7), Q8_0(8), Q2_K(10), Q3_K(11), Q4_K(12), Q5_K(13), Q6_K(14),
//       IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ4_NL(20), IQ3_S(21), IQ2_S(22), IQ4_XS(23), MXFP4(39),
//       including mixed gate/up vs down quant types within the same layer!
//   - Replaces fixed 2D grids (144/288 CTAs -> 33% wave tail on 60-SM 4070 Ti and wasted empty-group CTAs) with
//     SM-exact flat persistent grids (`k * sm_count` CTAs) using disjoint shared/routed CTA partitioning:
//       * Shared CTAs [0, sh_ctas) execute Q8_0 shared expert and return early -> 100% disjoint register live
//         range from routed Split<T> -> STACK:0 LOCAL:0 across all 18 quant types at 4 CTAs/SM (NT=256) / 2 CTAs/SM (NT=512).
//       * Shared Q8_0 upgraded from 16-bit Split<8>::load to coalesced 32-bit 8-block L2::evict_first burst loader
//         (ZERO LDG.U16!) with 2-stage chunk pipelining; 0-ULP bitwise exact to shared_expert_multi.
//       * Launch 2 (Down) uses 32-row tiles (64 tiles/expert = 576 tiles at ng=8) with per-group activation staging
//         (s_hq staged ONCE per expert across all contiguous tiles owned by a CTA) and 16-lane sub-warps whenever
//         n_items == 16 (IQ2_*, IQ3_*, IQ4_XS, MXFP4).
#pragma once

#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__)

namespace {

// Match native_mmvq.cu (--use_fast_math) div.full.f32 without changing iq_kernels.cu's IEEE division for routed experts.
__device__ __forceinline__ float sh9_fast_div(float a, float b) {
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

__device__ __forceinline__ int8_t sh9_q8_1_quant_fast(float xi, float d, float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(sh9_fast_div(xi, d));
    return (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

struct Sh9Q80ChunkRaw {
    uint32_t wa, wb, w_tail;
};

// Coalesced 32-bit 8-block Q8_0 burst loader with sm_80+ L2::evict_first (272 B = 68 uint32_t, 4-byte aligned; ZERO LDG.U16!).
__device__ __forceinline__ Sh9Q80ChunkRaw sh9_q80_load_chunk_raw(const block_q8_0* __restrict__ chunk_ptr,
                                                                 int lane, uint64_t pol) {
    const uint32_t* p32 = reinterpret_cast<const uint32_t*>(chunk_ptr);
    const int b = lane >> 2;
    const int p = lane & 3;
    const int qs_w = (34 * b + 2 + 8 * p) >> 2;
    Sh9Q80ChunkRaw r;
    r.wa = iq_ld_ef_u32(p32 + qs_w, pol);
    r.wb = iq_ld_ef_u32(p32 + qs_w + 1, pol);
    r.w_tail = ((lane & 7) == 3) ? iq_ld_ef_u32(p32 + qs_w + 2, pol) : 0u;
    return r;
}

__device__ __forceinline__ void sh9_q80_decode_chunk(const Sh9Q80ChunkRaw& raw, int lane,
                                                     int& v0, int& v1, float& d0) {
    const int b = lane >> 2;
    const int p = lane & 3;
    const uint32_t wa_next = __shfl_down_sync(0xffffffffu, raw.wa, 1);
    const uint32_t wc = (p == 3) ? raw.w_tail : wa_next;
    const uint32_t d_src = (p == 0) ? raw.wa : raw.w_tail;
    const uint32_t wd = __shfl_sync(0xffffffffu, d_src, 4 * b - (b & 1));
    const uint16_t d_bits = (b & 1) ? uint16_t(wd >> 16) : uint16_t(wd & 0xffffu);
    d0 = __half2float(__ushort_as_half(d_bits));
    if ((b & 1) == 0) {
        v0 = int(__funnelshift_r(raw.wa, raw.wb, 16));
        v1 = int(__funnelshift_r(raw.wb, wc, 16));
    } else {
        v0 = int(raw.wa);
        v1 = int(raw.wb);
    }
}

__device__ __forceinline__ float sh9_q80_apply_decoded(int q0, int q1, float d0,
                                                       const block_q8_1* __restrict__ bq8, int iqs) {
    const int* u = reinterpret_cast<const int*>(bq8->qs);
    int sumi = 0;
    sumi = ggml_cuda_dp4a(q0, u[iqs], sumi);
    sumi = ggml_cuda_dp4a(q1, u[iqs + 1], sumi);
    const float d8_1 = __low2float(bq8->ds);
    return d0 * d8_1 * float(sumi);
}

// Compute disjoint shared-CTA count proportional to shared tiles vs total tiles.
__device__ __forceinline__ int sh9_shared_cta_count(int n_ctas, int sh_tiles, int rt_tiles) {
    if (rt_tiles <= 0) return min(n_ctas, sh_tiles);
    const int total = sh_tiles + rt_tiles;
    if (n_ctas >= total) return sh_tiles;
    const int c = (sh_tiles * n_ctas + (total >> 1)) / total;
    return max(1, min(n_ctas - 1, c));
}

template<int TY>
struct Sh9GridTraits {
    static constexpr bool kHasGrid = (TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 22);
    static constexpr int kWords = (TY == 22) ? 2048 : (TY == 17 || TY == 21) ? 1024 : (TY == 16 || TY == 18) ? 512 : 4;
};

template<int TY, int NT>
__device__ __forceinline__ const uint32_t* sh9_stage_grid(uint32_t* s_buf, int tid) {
    if constexpr (!Sh9GridTraits<TY>::kHasGrid) {
        return nullptr;
    } else if constexpr (TY == 16) {
        uint2* dst = reinterpret_cast<uint2*>(s_buf);
        const uint2* src = reinterpret_cast<const uint2*>(iq2xxs_grid);
        for (int i = tid; i < 256; i += NT) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 17) {
        uint2* dst = reinterpret_cast<uint2*>(s_buf);
        const uint2* src = reinterpret_cast<const uint2*>(iq2xs_grid);
        for (int i = tid; i < 512; i += NT) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 22) {
        uint2* dst = reinterpret_cast<uint2*>(s_buf);
        const uint2* src = reinterpret_cast<const uint2*>(iq2s_grid);
        for (int i = tid; i < 1024; i += NT) dst[i] = src[i];
        __syncthreads();
        return s_buf;
    } else if constexpr (TY == 18) {
        for (int i = tid; i < 256; i += NT) s_buf[i] = iq3xxs_grid[i];
        stage_iq3xxs_masks(s_buf, tid, NT);
        __syncthreads();
        return s_buf;
    } else {   // TY == 21 (IQ3_S)
        for (int i = tid; i < 512; i += NT) s_buf[i] = iq3s_grid[i];
        stage_iq3s_masks(s_buf, tid, NT);
        __syncthreads();
        return s_buf;
    }
}

// Launch 1: SM-exact persistent GU + SwiGLU + Q8_1 with 9th-route coalesced-32b Q8_0 shared expert.
// NT=256, LNT=1 specializes T=1 decode (4 CTAs/SM); NT=512, LNT=LDS_NT covers T=2..8 (2 CTAs/SM).
template<int TG, int NT = 512, int LNT = LDS_NT>
__global__ void __launch_bounds__(NT, (NT == 256 ? 4 : ((TG == 10 || TG == 11) ? 1 : 2))) native_gu_fused_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_tok_,
                                                                     const block_q8_1* xq_,
                                                                     NativeExpertLayout L,
                                                                     block_q8_1* hq_,
                                                                     const uint8_t* sh_gate_,
                                                                     const uint8_t* sh_up_,
                                                                     block_q8_1* sh_hq_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    static_assert((NT == 512 && LNT == LDS_NT) || (NT == 256 && LNT == 1),
                  "native_gu_fused_sh9_kernel: supported configs are (512, LDS_NT) and (256, 1)");
    pdl_trigger();
    pdl_wait();
    const block_q8_1* SLENDER_PDL_RESTRICT xq = xq_;
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    const int ng = *n_groups;
    const int n_ctas = (int) gridDim.x;
    const int bid = (int) blockIdx.x;
    const int sh_ctas = sh9_shared_cta_count(n_ctas, 16, ng * 16);

    constexpr int kWarps = NT / 32;        // 16 (NT=512) or 8 (NT=256)
    constexpr int kPasses = 32 / kWarps;   //  2 (NT=512) or 4 (NT=256)
    constexpr int xb = 64;                 // 2048 / 32
    constexpr int hb = 16;                 //  512 / 32
    __shared__ float res[LNT][64];
    SLENDER_SHARED_ALIGN16_U32(sgrid_buf, Sh9GridTraits<TG>::kWords);
    extern __shared__ int sx_raw[];
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(sx_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (bid < sh_ctas) {
        // 9th-route Q8_0 shared expert: coalesced 32-bit 8-block L2::evict_first burst loader + 2-stage pipelining.
        // Early return keeps Q8_0 and Split<TG> live ranges 100% disjoint -> STACK:0 across all UD quant types!
        const int base = 16 / sh_ctas;
        const int rem = 16 % sh_ctas;
        const int t0 = bid * base + min(bid, rem);
        const int t1 = t0 + base + (bid < rem ? 1 : 0);
        if (t0 >= t1) return;

        const block_q8_0* SLENDER_PDL_RESTRICT w_gate = reinterpret_cast<const block_q8_0*>(sh_gate_);
        const block_q8_0* SLENDER_PDL_RESTRICT w_up = reinterpret_cast<const block_q8_0*>(sh_up_);
        block_q8_1* __restrict__ sh_hq = sh_hq_;
        const uint64_t pol = iq_l2_ef_policy();
        const int kbx_base = lane >> 2;   // 0..7
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6

        for (int c0 = 0; c0 < sh_ntok; c0 += LNT) {
            const int cn = min(LNT, sh_ntok - c0);
            if (c0 > 0) __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(xq + (size_t) c0 * xb);
                const int total_ints = cn * xb * 9;
                for (int i = tid; i < total_ints; i += NT) sx_raw[i] = src[i];
            }
            __syncthreads();

            for (int tile = t0; tile < t1; ++tile) {
                if (tile > t0) __syncthreads();
                const int r0 = tile * 32;
                for (int p = 0; p < kPasses; ++p) {
                    const int i0 = p * (2 * kWarps) + warp;
                    const int i1 = i0 + kWarps;
                    const block_q8_0* w0 = (i0 < 32 ? w_gate : w_up) + (size_t) (r0 + (i0 & 31)) * xb;
                    const block_q8_0* w1 = (i1 < 32 ? w_gate : w_up) + (size_t) (r0 + (i1 & 31)) * xb;
                    if constexpr (LNT == 1) {
                        float s0 = 0.0f, s1 = 0.0f;
                        // Exact 4-warp tree of native_small_mmvq_kernel<Q80Block, 8> (0-ULP bitwise exact).
                        Sh9Q80ChunkRaw cur0a = sh9_q80_load_chunk_raw(w0, lane, pol);
                        Sh9Q80ChunkRaw cur1a = sh9_q80_load_chunk_raw(w1, lane, pol);
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const Sh9Q80ChunkRaw cur0b = sh9_q80_load_chunk_raw(w0 + 8 * w + 32, lane, pol);
                            const Sh9Q80ChunkRaw cur1b = sh9_q80_load_chunk_raw(w1 + 8 * w + 32, lane, pol);
                            const int kbx0 = 8 * w + kbx_base;
                            const int kbx1 = kbx0 + 32;
                            int q0a, q1a; float d0a;
                            sh9_q80_decode_chunk(cur0a, lane, q0a, q1a, d0a);
                            float t0v = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0a, q1a, d0a, sx + kbx0, iqs));
                            int q0b, q1b; float d0b;
                            sh9_q80_decode_chunk(cur1a, lane, q0b, q1b, d0b);
                            float t1v = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0b, q1b, d0b, sx + kbx0, iqs));
                            if (w + 1 < 4) {
                                cur0a = sh9_q80_load_chunk_raw(w0 + 8 * (w + 1), lane, pol);
                                cur1a = sh9_q80_load_chunk_raw(w1 + 8 * (w + 1), lane, pol);
                            }
                            sh9_q80_decode_chunk(cur0b, lane, q0a, q1a, d0a);
                            t0v += sh9_q80_apply_decoded(q0a, q1a, d0a, sx + kbx1, iqs);
                            s0 = (w == 0) ? t0v : __fadd_rn(s0, t0v);
                            sh9_q80_decode_chunk(cur1b, lane, q0b, q1b, d0b);
                            t1v += sh9_q80_apply_decoded(q0b, q1b, d0b, sx + kbx1, iqs);
                            s1 = (w == 0) ? t1v : __fadd_rn(s1, t1v);
                        }
                        const float a = warp_sum(s0);
                        const float b = warp_sum(s1);
                        if (lane == 0) { res[0][i0] = a; res[0][i1] = b; }
                    } else {
                        // LNT > 1: one row at a time keeps live registers <= 44 (STACK:0 at 2 CTAs/SM).
                        auto pass_row = [&](auto ntc, int row_idx, const block_q8_0* wr) {
                            constexpr int NTC = decltype(ntc)::value;
                            float s[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                            Sh9Q80ChunkRaw cur_a = sh9_q80_load_chunk_raw(wr, lane, pol);
#pragma unroll 1
                            for (int w = 0; w < 4; ++w) {
                                const Sh9Q80ChunkRaw cur_b = sh9_q80_load_chunk_raw(wr + 8 * w + 32, lane, pol);
                                const int kbx0 = 8 * w + kbx_base;
                                const int kbx1 = kbx0 + 32;
                                int q0a, q1a; float d0a;
                                sh9_q80_decode_chunk(cur_a, lane, q0a, q1a, d0a);
                                float tv[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    tv[j] = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0a, q1a, d0a, sx + (size_t) j * xb + kbx0, iqs));
                                if (w + 1 < 4) cur_a = sh9_q80_load_chunk_raw(wr + 8 * (w + 1), lane, pol);
                                sh9_q80_decode_chunk(cur_b, lane, q0a, q1a, d0a);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    tv[j] += sh9_q80_apply_decoded(q0a, q1a, d0a, sx + (size_t) j * xb + kbx1, iqs);
                                    s[j] = (w == 0) ? tv[j] : __fadd_rn(s[j], tv[j]);
                                }
                            }
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const float a = warp_sum(s[j]);
                                if (lane == 0) res[j][row_idx] = a;
                            }
                        };
                        for (int ri = 0; ri < 2; ++ri) {
                            const int row_idx = ri == 0 ? i0 : i1;
                            const block_q8_0* wr = ri == 0 ? w0 : w1;
                            switch (cn) {
                                case 1: pass_row(std::integral_constant<int, 1>{}, row_idx, wr); break;
                                case 2: pass_row(std::integral_constant<int, 2>{}, row_idx, wr); break;
                                case 3: pass_row(std::integral_constant<int, 3>{}, row_idx, wr); break;
                                default: pass_row(std::integral_constant<int, 4>{}, row_idx, wr); break;
                            }
                        }
                    }
                }
                __syncthreads();
                if (warp < cn) {
                    const float gg = res[warp][lane];
                    const float uu = res[warp][32 + lane];
                    const float xi = __fmul_rn(__fdividef(gg, __fadd_rn(1.0f, __expf(-gg))), uu);
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(sh9_fast_div(amax, 127.0f));
                    const int8_t q = sh9_q8_1_quant_fast(xi, d, amax);
                    block_q8_1* y = sh_hq + (size_t) (c0 + warp) * hb + tile;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                }
            }
        }
        return;
    }

    // Routed experts: persistent contiguous tiles [t0, t1) of 0 .. ng*16 - 1 across (n_ctas - sh_ctas) CTAs.
    const int rt_ctas = n_ctas - sh_ctas;
    const int rt_tiles = ng * 16;
    if (rt_tiles <= 0 || rt_ctas <= 0) return;
    const int rbid = bid - sh_ctas;
    const int rbase = rt_tiles / rt_ctas;
    const int rrem = rt_tiles % rt_ctas;
    const int t0 = rbid * rbase + min(rbid, rrem);
    const int t1 = t0 + rbase + (rbid < rrem ? 1 : 0);
    if (t0 >= t1) return;

    const unsigned long long* SLENDER_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT ent_tok = ent_tok_;
    block_q8_1* __restrict__ hq = hq_;

    constexpr bool kStageGrid = Sh9GridTraits<TG>::kHasGrid;
    const uint32_t* sgrid = sh9_stage_grid<TG, NT>(sgrid_buf, tid);
    using F = Fmt<TG>;
    constexpr int nb = 2048 / F::qk;
    constexpr int n_items = nb * F::ipb;

    int tile = t0;
    while (tile < t1) {
        const int g = tile >> 4;
        const int g_tile_end = min(t1, (g + 1) << 4);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 < e1) {
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            for (int c0 = e0; c0 < e1; c0 += LNT) {
                const int cn = min(LNT, e1 - c0);
                __syncthreads();
                for (int j = 0; j < cn; ++j) {
                    const int* src = reinterpret_cast<const int*>(xq + (size_t) ent_tok[c0 + j] * xb);
                    for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
                }
                __syncthreads();
                for (int tk = tile; tk < g_tile_end; ++tk) {
                    if (tk > tile) __syncthreads();
                    const int bx = tk & 15;
                    const int r0 = bx * 32;
                    auto wrow = [&](int i) -> const uint8_t* {
                        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
                    };
                    for (int p = 0; p < kPasses; ++p) {
                        const int i0 = p * (2 * kWarps) + warp;
                        const int i1 = i0 + kWarps;
                        const uint8_t* w0 = wrow(i0);
                        const uint8_t* w1 = wrow(i1);
                        if constexpr (LNT == 1) {
                            float s0 = 0.0f, s1 = 0.0f;
                            for (int k = lane; k < n_items; k += 32) {
                                const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                                const block_q8_1* xk = sx + kbx * (F::qk / 32);
                                {
                                    const auto rw0 = Split<TG>::template load<kStageGrid>(w0, kbx, iqs, sgrid);
                                    s0 += Split<TG>::apply(rw0, xk, iqs);
                                }
                                {
                                    const auto rw1 = Split<TG>::template load<kStageGrid>(w1, kbx, iqs, sgrid);
                                    s1 += Split<TG>::apply(rw1, xk, iqs);
                                }
                            }
                            const float a = warp_sum(s0);
                            const float b = warp_sum(s1);
                            if (lane == 0) { res[0][i0] = a; res[0][i1] = b; }
                        } else {
                            // LNT > 1: one row per inner pass + unroll 1 prevents Split<23/39> register hoarding -> STACK:0.
                            auto pass_row = [&](auto ntc, int row_idx, const uint8_t* wr) {
                                constexpr int NTC = decltype(ntc)::value;
                                float s[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
#pragma unroll 1
                                for (int k = lane; k < n_items; k += 32) {
                                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                                    const auto rw = Split<TG>::template load<kStageGrid>(wr, kbx, iqs, sgrid);
#pragma unroll
                                    for (int j = 0; j < NTC; ++j) {
                                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                        s[j] += Split<TG>::apply(rw, xk, iqs);
                                    }
                                }
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const float a = warp_sum(s[j]);
                                    if (lane == 0) res[j][row_idx] = a;
                                }
                            };
                            for (int ri = 0; ri < 2; ++ri) {
                                const int row_idx = ri == 0 ? i0 : i1;
                                const uint8_t* wr = ri == 0 ? w0 : w1;
                                switch (cn) {
                                    case 1: pass_row(std::integral_constant<int, 1>{}, row_idx, wr); break;
                                    case 2: pass_row(std::integral_constant<int, 2>{}, row_idx, wr); break;
                                    case 3: pass_row(std::integral_constant<int, 3>{}, row_idx, wr); break;
                                    default: pass_row(std::integral_constant<int, 4>{}, row_idx, wr); break;
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (warp < cn) {
                        const float gg = res[warp][lane];
                        const float uu = res[warp][32 + lane];
                        const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                        float amax = fabsf(xi), sum = xi;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                            sum += __shfl_xor_sync(0xffffffffu, sum, o);
                        }
                        const float d = q8_1_finite(amax / 127.0f);
                        const int8_t q = q8_1_quant(xi, d, amax);
                        block_q8_1* y = hq + (size_t) (c0 + warp) * hb + bx;
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
            }
        }
        tile = g_tile_end;
    }
#endif
}

// Launch 2: SM-exact persistent Down projection (32-row tiles = 64 tiles/expert, 576 tiles at ng=8).
// Eliminates the 33% wave tail on 60-SM RTX 4070 Ti and amortizes s_hq SMEM staging across contiguous tiles.
// Automatically uses 16-lane sub-warp whenever n_items == 16 (IQ2_*, IQ3_*, IQ4_XS, MXFP4).
template<int TD, int NT = 512, int LNT = LDS_NT>
__global__ void __launch_bounds__(NT, (NT == 256 ? (TD == 11 ? 3 : 4) : ((TD == 10 || TD == 11) ? 1 : 2))) native_down_lds_sh9_kernel(const unsigned long long* grp_ptr_,
                                                                     const int32_t* grp_start_,
                                                                     const int32_t* n_groups_,
                                                                     const int32_t* ent_dst_,
                                                                     const block_q8_1* hq_,
                                                                     NativeExpertLayout L,
                                                                     float* out_,
                                                                     const uint8_t* sh_down_,
                                                                     const block_q8_1* sh_hq_,
                                                                     float* sh_out_,
                                                                     int sh_ntok) {
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 750)
    static_assert((NT == 512 && LNT == LDS_NT) || (NT == 256 && LNT == 1),
                  "native_down_lds_sh9_kernel: supported configs are (512, LDS_NT) and (256, 1)");
    pdl_trigger();
    pdl_wait();
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    const int ng = *n_groups;
    const int n_ctas = (int) gridDim.x;
    const int bid = (int) blockIdx.x;
    constexpr int kTileRows = 32;
    constexpr int kTilesPerExp = 2048 / kTileRows;  // 64
    const int sh_ctas = sh9_shared_cta_count(n_ctas, kTilesPerExp, ng * kTilesPerExp);

    constexpr int kWarps = NT / 32;                 // 16 (NT=512) or 8 (NT=256)
    constexpr int kPasses = kTileRows / (2 * kWarps); // 1 (NT=512) or 2 (NT=256)
    constexpr int hb = 16;                          // 512 / 32
    SLENDER_SHARED_ALIGN16_U32(sgrid_buf, Sh9GridTraits<TD>::kWords);
    extern __shared__ int sh_raw[];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(sh_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    if (bid < sh_ctas) {
        // 9th-route Q8_0 shared expert Down: coalesced 32-bit L2::evict_first burst loader, exact 2-warp FADD tree.
        const int base = kTilesPerExp / sh_ctas;
        const int rem = kTilesPerExp % sh_ctas;
        const int t0 = bid * base + min(bid, rem);
        const int t1 = t0 + base + (bid < rem ? 1 : 0);
        if (t0 >= t1) return;

        const block_q8_0* SLENDER_PDL_RESTRICT w_down = reinterpret_cast<const block_q8_0*>(sh_down_);
        const block_q8_1* SLENDER_PDL_RESTRICT sh_hq = sh_hq_;
        float* __restrict__ sh_out = sh_out_;
        const uint64_t pol = iq_l2_ef_policy();
        const int kbx0 = lane >> 2;       // 0..7
        const int kbx1 = kbx0 + 8;        // 8..15
        const int iqs = 2 * (lane & 3);   // 0, 2, 4, 6

        for (int c0 = 0; c0 < sh_ntok; c0 += LNT) {
            const int cn = min(LNT, sh_ntok - c0);
            if (c0 > 0) __syncthreads();
            {
                const int* src = reinterpret_cast<const int*>(sh_hq + (size_t) c0 * hb);
                const int total_ints = cn * hb * 9;
                for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
            }
            __syncthreads();
            for (int tk = t0; tk < t1; ++tk) {
                for (int p = 0; p < kPasses; ++p) {
                    const int r0 = tk * kTileRows + p * (2 * kWarps) + warp;
                    const int r1 = r0 + kWarps;
                    const block_q8_0* w0 = w_down + (size_t) r0 * hb;
                    const block_q8_0* w1 = w_down + (size_t) r1 * hb;
                    const Sh9Q80ChunkRaw c0a = sh9_q80_load_chunk_raw(w0, lane, pol);
                    const Sh9Q80ChunkRaw c0b = sh9_q80_load_chunk_raw(w0 + 8, lane, pol);
                    const Sh9Q80ChunkRaw c1a = sh9_q80_load_chunk_raw(w1, lane, pol);
                    const Sh9Q80ChunkRaw c1b = sh9_q80_load_chunk_raw(w1 + 8, lane, pol);
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
                        int q0, q1; float d0;
                        sh9_q80_decode_chunk(c0a, lane, q0, q1, d0);
#pragma unroll
                        for (int j = 0; j < NTC; ++j)
                            s0[j] = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0, q1, d0, s_hq + (size_t) j * hb + kbx0, iqs));
                        sh9_q80_decode_chunk(c1a, lane, q0, q1, d0);
#pragma unroll
                        for (int j = 0; j < NTC; ++j)
                            s1[j] = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0, q1, d0, s_hq + (size_t) j * hb + kbx0, iqs));
                        sh9_q80_decode_chunk(c0b, lane, q0, q1, d0);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float p0 = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0, q1, d0, s_hq + (size_t) j * hb + kbx1, iqs));
                            s0[j] = __fadd_rn(s0[j], p0);
                        }
                        sh9_q80_decode_chunk(c1b, lane, q0, q1, d0);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float p1 = __fadd_rn(0.0f, sh9_q80_apply_decoded(q0, q1, d0, s_hq + (size_t) j * hb + kbx1, iqs));
                            s1[j] = __fadd_rn(s1[j], p1);
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]);
                            const float b = warp_sum(s1[j]);
                            if (lane == 0) {
                                sh_out[(size_t) (c0 + j) * 2048 + r0] = a;
                                sh_out[(size_t) (c0 + j) * 2048 + r1] = b;
                            }
                        }
                    };
                    if constexpr (LNT == 1) {
                        pass(std::integral_constant<int, 1>{});
                    } else {
                        switch (cn) {
                            case 1: pass(std::integral_constant<int, 1>{}); break;
                            case 2: pass(std::integral_constant<int, 2>{}); break;
                            case 3: pass(std::integral_constant<int, 3>{}); break;
                            default: pass(std::integral_constant<int, 4>{}); break;
                        }
                    }
                }
            }
        }
        return;
    }

    // Routed experts: persistent contiguous tiles [t0, t1) of 0 .. ng*64 - 1 across (n_ctas - sh_ctas) CTAs.
    const int rt_ctas = n_ctas - sh_ctas;
    const int rt_tiles = ng * kTilesPerExp;
    if (rt_tiles <= 0 || rt_ctas <= 0) return;
    const int rbid = bid - sh_ctas;
    const int rbase = rt_tiles / rt_ctas;
    const int rrem = rt_tiles % rt_ctas;
    const int t0 = rbid * rbase + min(rbid, rrem);
    const int t1 = t0 + rbase + (rbid < rrem ? 1 : 0);
    if (t0 >= t1) return;

    const unsigned long long* SLENDER_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* SLENDER_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr bool kStageGrid = Sh9GridTraits<TD>::kHasGrid;
    const uint32_t* sgrid = sh9_stage_grid<TD, NT>(sgrid_buf, tid);
    using F = Fmt<TD>;
    constexpr int nb = 512 / F::qk;
    constexpr int n_items = nb * F::ipb;

    int tile = t0;
    while (tile < t1) {
        const int g = tile >> 6;
        const int g_tile_end = min(t1, (g + 1) << 6);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 < e1) {
            const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
            for (int c0 = e0; c0 < e1; c0 += LNT) {
                const int cn = min(LNT, e1 - c0);
                __syncthreads();
                {
                    const int* src = reinterpret_cast<const int*>(hq + (size_t) c0 * hb);
                    const int total_ints = cn * hb * 9;
                    for (int i = tid; i < total_ints; i += NT) sh_raw[i] = src[i];
                }
                __syncthreads();
                if constexpr (n_items == 16) {
                    // 16-lane sub-warp for IQ2_*, IQ3_*, IQ4_XS, MXFP4 (100% active lanes, 0-ULP bit-exact).
                    constexpr int kSub16Rows = NT / 16;                // 16 (NT=256) or 32 (NT=512)
                    constexpr int kSub16Passes = kTileRows / kSub16Rows; // 2 (NT=256) or  1 (NT=512)
                    const int sub_row = tid >> 4;
                    const int t16 = tid & 15;
                    const int kbx = t16 / F::ipb, iqs = F::step * (t16 % F::ipb);
                    for (int tk = tile; tk < g_tile_end; ++tk) {
                        const int bx = tk & 63;
                        for (int p = 0; p < kSub16Passes; ++p) {
                            const int r = bx * kTileRows + p * kSub16Rows + sub_row;
                            const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                            auto pass16 = [&](auto ntc) {
                                constexpr int NTC = decltype(ntc)::value;
                                const auto rw = Split<TD>::template load<kStageGrid>(w, kbx, iqs, sgrid);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                                    float v = __fadd_rn(Split<TD>::apply(rw, xk, iqs), 0.0f);
#pragma unroll
                                    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                                    if (t16 == 0) {
                                        const size_t dst = (size_t) ent_dst[c0 + j] * 2048;
                                        out[dst + r] = v;
                                    }
                                }
                            };
                            if constexpr (LNT == 1) {
                                pass16(std::integral_constant<int, 1>{});
                            } else {
                                switch (cn) {
                                    case 1: pass16(std::integral_constant<int, 1>{}); break;
                                    case 2: pass16(std::integral_constant<int, 2>{}); break;
                                    case 3: pass16(std::integral_constant<int, 3>{}); break;
                                    default: pass16(std::integral_constant<int, 4>{}); break;
                                }
                            }
                        }
                    }
                } else {
                    for (int tk = tile; tk < g_tile_end; ++tk) {
                        const int bx = tk & 63;
                        for (int p = 0; p < kPasses; ++p) {
                            const int r0 = bx * kTileRows + p * (2 * kWarps) + warp;
                            const int r1 = r0 + kWarps;
                            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                            const uint8_t* w1 = blob + L.down_off + (size_t) r1 * L.d_row;
                            auto pass = [&](auto ntc) {
                                constexpr int NTC = decltype(ntc)::value;
                                float s0[NTC], s1[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                                for (int k = lane; k < n_items; k += 32) {
                                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                                    {
                                        const auto rw0 = Split<TD>::template load<kStageGrid>(w0, kbx, iqs, sgrid);
#pragma unroll
                                        for (int j = 0; j < NTC; ++j) {
                                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                                        }
                                    }
                                    {
                                        const auto rw1 = Split<TD>::template load<kStageGrid>(w1, kbx, iqs, sgrid);
#pragma unroll
                                        for (int j = 0; j < NTC; ++j) {
                                            const block_q8_1* xk = s_hq + (size_t) j * hb + kbx * (F::qk / 32);
                                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                                        }
                                    }
                                }
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const float a = warp_sum(s0[j]);
                                    const float b = warp_sum(s1[j]);
                                    if (lane == 0) {
                                        const size_t dst = (size_t) ent_dst[c0 + j] * 2048;
                                        out[dst + r0] = a;
                                        out[dst + r1] = b;
                                    }
                                }
                            };
                            if constexpr (LNT == 1) {
                                pass(std::integral_constant<int, 1>{});
                            } else {
                                switch (cn) {
                                    case 1: pass(std::integral_constant<int, 1>{}); break;
                                    case 2: pass(std::integral_constant<int, 2>{}); break;
                                    case 3: pass(std::integral_constant<int, 3>{}); break;
                                    default: pass(std::integral_constant<int, 4>{}); break;
                                }
                            }
                        }
                    }
                }
            }
        }
        tile = g_tile_end;
    }
#endif
}

inline bool moe_sh9_type_ok(int ty) {
    return ty == 2 || ty == 3 || ty == 6 || ty == 7 || ty == 8 ||
           ty == 10 || ty == 11 || ty == 12 || ty == 13 ||
#ifdef SLENDER_Q6K_EXPERTS
           ty == 14 ||
#endif
           ty == 16 || ty == 17 || ty == 18 || ty == 20 || ty == 21 || ty == 22 || ty == 23 || ty == 39;
}

#ifdef SLENDER_Q6K_EXPERTS
#define SLENDER_SH9_FMTS(X) X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(14) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(39)
#else
#define SLENDER_SH9_FMTS(X) X(2) X(3) X(6) X(7) X(8) X(10) X(11) X(12) X(13) X(16) X(17) X(18) X(20) X(21) X(22) X(23) X(39)
#endif

}  // namespace

#endif

// src/kernels/cuda/iq_kernels.cu - grouped down, S26/S27, AMD/HIP LDS layouts, and native_expert_grouped dispatch TU.
#if defined(__HIPCC__)
#include <cuda_runtime.h>
#endif
#include "iq_kernels_common.cuh"
#include "slender/kernels/exl3_kernels.hpp"

namespace slender::kernels {
namespace {
__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + off;
        const float sd = L.tail_off ? ((const float*) (blob + L.tail_off))[2] : 1.0f;   // NVFP4: s_down
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s * sd;
        }
    }
}

// the 8-lane down rows: IQ4_NL's K = 40, NVFP4's K = 20
template<int TD, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t,
                                             float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    if constexpr (TD == 40) row_dot_20_sub8<TD, NC, EXACT_N>(row, x, off, n, t, s);
    else row_dot_40_sub8<TD, NC, EXACT_N, STAGE_GRID>(row, x, off, n, t, s, s_grid);
}

// native_down_kernel with the entries taken GRP_NC at a time.
// L2 residency note (Queue 13): cold MoE expert weight loads intentionally keep normal L1 caching (no __ldcs) because
// neighboring sub-warp lanes share 128-byte cache lines and T > 1 verify windows reuse expert weights across chunks;
// L2 evict-first is instead applied at the stream level via cudaAccessPolicyWindow (missProp=cudaAccessPropertyStreaming)
// in verify.cpp so cold expert weights do not evict pinned GDN recurrent state without hurting L1 reuse.
template<int TD, bool SUB_DOWN = true, bool STAGE_TQ = false>
__global__ void __launch_bounds__(256) native_down_multi_kernel(const unsigned long long* grp_ptr_,
                                                                const int32_t* grp_start_,
                                                                const int32_t* n_groups_,
                                                                const int32_t* ent_dst_,
                                                                const block_q8_1* hq_, NativeExpertLayout L,
                                                                float* out_) {
    const unsigned long long* SLENDER_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* SLENDER_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* SLENDER_PDL_RESTRICT hq = hq_;
    float* SLENDER_PDL_RESTRICT out = out_;
    SLENDER_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TD, STAGE_TQ>::value);   // the trellis codebook on a cc 6.0 card, else 4 unused words
    const uint32_t* s_grid = stage_iq_grid<TD, STAGE_TQ>(s_grid_buf, threadIdx.x, 256);
    __shared__ uint32_t s_hq_buf[GRP_NC * 24 * 9];
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    pdl_wait();
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    if constexpr (SUB_DOWN && kTqType<TD> && STAGE_TQ) {
        // cc 6.0 trellis down rows (K = 40 dots at n_ff 640, the IQ4_NL row shape): 8 lanes a row, 32 rows a chunk, and a
        // block takes the chunks blockIdx.x, + gridDim.x, ... of one staged codebook and one staged set of activations
        // (the launch shrinks the grid to match).  The sums are row_dot_40_sub8's, as the IQ4_NL rows.
        if (hb == 20) {
            const int t = threadIdx.x & 7;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    for (int rc = blockIdx.x; rc * 32 < L.n_embd; rc += gridDim.x) {
                        const int r = rc * 32 + (threadIdx.x >> 3);
                        if (r >= L.n_embd) continue;
                        const uint8_t* wr = gp + L.down_off + (size_t) r * L.d_row;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick2(s2, t) * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick3(s3, t) * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick4(s4, t) * sd;
                        }
                    }
                }
            }
            pdl_trigger();
            return;
        }
    } else
    if constexpr (SUB_DOWN && (TD == 20 || TD == 40)) {   // IQ4_NL (K 40) and NVFP4 (K 20): 8-lane rows
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;   // NVFP4: s_down
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_sub8<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_sub8<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick2(s2, t) * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_sub8<TD, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick3(s3, t) * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_sub8<TD, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick4(s4, t) * sd;
                        }
                    }
                }
            }
            pdl_trigger();
            return;
        }
    } else if constexpr (SUB_DOWN && TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;   // NVFP4: s_down
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick2(s2, t) * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 20, 40 };
                            float s3[3];
                            row_dot_20_sub16<TD, 3, true>(wr, s_hq, off3, 3, t, s3);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick3(s3, t) * sd;
                        } else {
                            const int off4[4] = { 0, 20, 40, 60 };
                            float s4[4];
                            row_dot_20_sub16<TD, 4, true>(wr, s_hq, off4, 4, t, s4);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick4(s4, t) * sd;
                        }
                    }
                }
            }
            pdl_trigger();
            return;
        }
    }
    if constexpr (SUB_DOWN && kSub16D512<TD>) {
        // n_ff == 512 (hb == 16): separate `if constexpr` (not `else if`) so IQ4_NL (20), NVFP4 (40), and Q2_0 (42)
        // also take the 16-lane path at FF=512; 16 rows per 256-thread block with staged hq and optional staged IQ grid.
        if (hb == 16) {
            constexpr int K_D512 = (512 / Fmt<TD>::qk) * Fmt<TD>::ipb;
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 16);
                    const int words = n * (16 * 9);
                    if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    iq_sync_lds();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_k_sub16<TD, K_D512, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, t, s1, s_grid);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                        } else if (n == 2) {
                            const int off2[2] = { 0, 16 };
                            float s2[2];
                            row_dot_k_sub16<TD, K_D512, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, t, s2, s_grid);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick2(s2, t) * sd;
                        } else if (n == 3) {
                            const int off3[3] = { 0, 16, 32 };
                            float s3[3];
                            row_dot_k_sub16<TD, K_D512, 3, true, STAGE_TQ>(wr, s_hq, off3, 3, t, s3, s_grid);
                            if (t < 3) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick3(s3, t) * sd;
                        } else {
                            const int off4[4] = { 0, 16, 32, 48 };
                            float s4[4];
                            row_dot_k_sub16<TD, K_D512, 4, true, STAGE_TQ>(wr, s_hq, off4, 4, t, s4, s_grid);
                            if (t < 4) out[(size_t) ent_dst[e + t] * L.n_embd + r] = iq_pick4(s4, t) * sd;
                        }
                    }
                }
            }
            pdl_trigger();
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const float sd = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[2] : 1.0f;   // NVFP4: s_down
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (hb <= 24) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * hb);
                const int words = n * (hb * 9);
                if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                iq_sync_lds();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi<TD, 1, true, STAGE_TQ>(wr, s_hq, off1, 1, nb, lane, s1, s_grid);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0] * sd;
                    } else if (n == 2) {
                        const int off2[2] = { 0, hb };
                        float s2[2];
                        row_dot_multi<TD, 2, true, STAGE_TQ>(wr, s_hq, off2, 2, nb, lane, s2, s_grid);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = iq_pick2(s2, lane) * sd;
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * hb;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC, false, STAGE_TQ>(wr, s_hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC, false, STAGE_TQ>(wr, hq, off, n, nb, lane, s, s_grid);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c] * sd;
            }
        }
    }
    pdl_trigger();
}

// swiglu_entries_kernel and quantize_q8_1_kernel in one pass, over the call's own entries only:
// [grp_start[0], grp_start[*n_groups]) (a call's entries are contiguous; the verify window's PCIe call starts after
// its VRAM call) instead of all cap_entries twice - nothing reads the others: the down kernel reads its groups'.
// n_ff is a multiple of 32, so a warp is one q8_1 block and the bounds are warp-uniform.  The values are the two
// kernels': the SwiGLU product is rounded on its own - it must not contract into the first add of q8_1_store's block
// sum, as it could not when it went through memory (CUDA: __fmul_rn; HIP's __fmul_rn is a plain product, so there
// the product is written here under contract(off)) - then q8_1_store unchanged: the same blocks, bit for bit.
__global__ void __launch_bounds__(256) swiglu_q8_1_entries_kernel(const float* gate_,
                                                                  const float* up_,
                                                                  const int32_t* grp_start_,
                                                                  const int32_t* n_groups_, int n_ff,
                                                                  block_q8_1* hq_) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const float* SLENDER_PDL_RESTRICT gate = gate_;
    const float* SLENDER_PDL_RESTRICT up = up_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    block_q8_1* SLENDER_PDL_RESTRICT hq = hq_;
    pdl_wait();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
#if defined(__HIPCC__)
        const float h = (g / (1.0f + __expf(-g))) * up[i];
#else
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
#endif
        q8_1_store(h, hq, i);
    }
    pdl_trigger();
}

// MM2b (L.act == 1, Gemma 4): GeGLU in place of SwiGLU, ggml's CUDA GELU (the tanh form), the same two shapes as the
// SwiGLU kernels above (float h for the separate passes; h straight into its q8_1 block over the call's entries)
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}
__global__ void geglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                     long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    h[i] = gelu_tanh(gate[i]) * up[i];
}
__global__ void __launch_bounds__(256) geglu_q8_1_entries_kernel(const float* __restrict__ gate,
                                                                 const float* __restrict__ up,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, int n_ff,
                                                                 block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
#if defined(__HIPCC__)
        const float h = gelu_tanh(gate[i]) * up[i];
#else
        const float h = __fmul_rn(gelu_tanh(gate[i]), up[i]);
#endif
        q8_1_store(h, hq, i);
    }
}


// ---------------------------------------------------------------- S26 SLENDER_EXPERT_V2=1 (opt-in): IQ3_S gate/up + IQ4_NL down
// Bitwise equal to native_gu_multi_kernel / native_down_multi_kernel (S26 harness, real UD-IQ4_XS expert blobs, T 1-3,
// memcmp of every output): each row's lane sums and warp_sum are the same; a warp interleaves RPW rows (more loads in
// flight) and reads the chunk's activation rows from LDS and, for IQ3_S, the grid table from LDS (the same values).
#if defined(__HIPCC__)
#define SLENDER_NT_LOAD(p) __builtin_nontemporal_load(p)
#else   // (opt-in S26 kernels, AMD-tuned: a CUDA build compiles them with plain loads)
#define SLENDER_NT_LOAD(p) (*(p))
#endif
template<bool NT> __device__ __forceinline__ int ld16i(const uint16_t* p) {
    if constexpr (NT) return (int) SLENDER_NT_LOAD(p); else return (int) *p;
}
template<bool NT> __device__ __forceinline__ int ldb2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*) x;
    int x32 = ld16i<NT>(x16 + 2 * i32 + 0) << 0;
    x32 |= ld16i<NT>(x16 + 2 * i32 + 1) << 16;
    return x32;
}
template<bool NT> __device__ __forceinline__ int ld8i(const uint8_t* p) {
    if constexpr (NT) return (int) SLENDER_NT_LOAD(p); else return (int) *p;
}
template<bool NT> __device__ __forceinline__ float ldhalf(const half* p) {
    return __half2float(__ushort_as_half((unsigned short) ld16i<NT>(reinterpret_cast<const uint16_t*>(p))));
}
template<int TY, bool NT> struct S26Split;
template<bool NT> struct S26Split<21, NT> {   // IQ3_S: Split<21>::load with the loads made explicit (zero address-taken locals)
    using W = Split<21>::W;
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const uint32_t qs_lo = (uint32_t) ldb2<NT>(bq3->qs, iqs + 0);
        const uint32_t qs_hi = (uint32_t) ldb2<NT>(bq3->qs, iqs + 1);
        const int qh = ld8i<NT>(bq3->qh + iqs / 2);
        const uint32_t signs_packed_32 = (uint32_t) ldb2<NT>(bq3->signs, iqs / 2);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_lo : qs_hi;
            const uint32_t sh = (uint32_t) (8 * (l0 & 3));
            const uint32_t sb = (signs_packed_32 >> (4 * l0)) & 0xFFu;
            const int2 grid_pos = make_int2(iq3s_grid[((qw >> sh) & 0xFFu) | ((qh << (8 - l0)) & 0x100)],
                                            iq3s_grid[((qw >> (sh + 8u)) & 0xFFu) | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = 1 + 2 * ((ld8i<NT>(bq3->scales + iqs / 4) >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = ldhalf<NT>(&bq3->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ b, int iqs) { return Split<21>::apply(r, b, iqs); }
};
template<bool NT> struct S26Split<20, NT> {   // IQ4_NL
    using W = Split<20>::W;
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
        W r;
#pragma unroll
        for (int l = 0; l < 2; ++l) r.v[l] = get_int_from_table_16(ldb2<NT>(bq4->qs, iqs + l), kvalues_iq4nl);
        r.dw = ldhalf<NT>(&bq4->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ b, int iqs) { return Split<20>::apply(r, b, iqs); }
};

// S26 v13+: v6 (4 interleaved rows per warp) with the IQ3_S grid table (LT) and / or the chunk's activation rows (LX)
// read from LDS: the same table values and the same q8_1 bytes, so the same arithmetic and bits.
struct S26IQ3S {   // Split<21>::load with the grid from `grid` (LT) or iq3s_grid itself (zero address-taken locals)
    using W = Split<21>::W;
    template<bool LT = true>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* grid) {
        const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
        const uint32_t qs_lo = (uint32_t) get_int_b2(bq3->qs, iqs + 0);
        const uint32_t qs_hi = (uint32_t) get_int_b2(bq3->qs, iqs + 1);
        const int qh = bq3->qh[iqs / 2];
        const uint32_t signs_packed_32 = (uint32_t) get_int_b2(bq3->signs, iqs / 2);
        W r;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const uint32_t qw = (l0 < 4) ? qs_lo : qs_hi;
            const uint32_t sh = (uint32_t) (8 * (l0 & 3));
            const uint32_t sb = (signs_packed_32 >> (4 * l0)) & 0xFFu;
            const int i0 = (int) ((qw >> sh) & 0xFFu) | ((qh << (8 - l0)) & 0x100);
            const int i1 = (int) ((qw >> (sh + 8u)) & 0xFFu) | ((qh << (7 - l0)) & 0x100);
            const int2 grid_pos = LT ? make_int2(grid[i0], grid[i1]) : make_int2(iq3s_grid[i0], iq3s_grid[i1]);
            const int signs0 = __vcmpne4(((sb & 0x03u) << 7) | ((sb & 0x0Cu) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((sb & 0x30u) << 3) | ((sb & 0xC0u) << 17), 0x00000000);
            r.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            r.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        r.ls = 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
        r.dw = __half2float(bq3->d);
        return r;
    }
};

constexpr int S26_XMAX = 2560 / 32;   // q8_1 blocks of one activation row (n_embd 2560)

// S26 BAL: step I of a warp's RPW x NI items (item p = 32 I + lane): rows QA / QB (lanes >= THR take QB)
template<int I, int NI, int RPW> struct S26Bal {
    static constexpr int P0 = 32 * I, QA = P0 / NI, QB0 = (P0 + 31) / NI, QB = QB0 < RPW ? QB0 : RPW - 1;
    static constexpr int THR = (QA + 1) * NI - P0;
    static_assert(NI >= 32, "a step spans at most two rows");
};

template<bool LT, bool LX, int RPW, bool SL = false, bool TS = false>
__global__ void __launch_bounds__(256) s26_gu_l_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    __shared__ uint32_t s_grid[LT ? 512 : 1];
    __shared__ block_q8_1 s_x[LX ? GRP_NC * S26_XMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    if constexpr (LT)
        for (int i = threadIdx.x; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * GU_ROWS * RPW + warp;
    const bool live = row0 + GU_ROWS * (RPW - 1) < 2 * L.n_ff;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
    int rr[RPW];
    bool upq[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int row = row0 + q * GU_ROWS;
        upq[q] = row >= L.n_ff;
        rr[q] = upq[q] ? row - (int) L.n_ff : row;
        wr[q] = blob + (upq[q] ? L.up_off : 0) + (size_t) rr[q] * L.gu_row;
    }
    const uint32_t* grid = LT ? s_grid : reinterpret_cast<const uint32_t*>(iq3s_grid);
    const int nb = (int) (L.n_embd / 256), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* xbase = xq;
        int off[GRP_NC];
        if constexpr (LX) {
            __syncthreads();   // the previous chunk is done with s_x
            for (int i = threadIdx.x; i < n * xb; i += 256) {
                const int c = i / xb, j = i - c * xb;
                memcpy(&s_x[c * S26_XMAX + j], &xq[(size_t) ent_tok[e + c] * xb + j], sizeof(s_x[0]));
            }
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_XMAX;
            xbase = s_x;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
        }
        if constexpr (LT || LX) __syncthreads();   // s_grid / s_x ready
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * 8; k += 32) {
            const int kbx = k / 8, iqs = 2 * (k % 8);
            Split<21>::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) { if constexpr (SL && !LT) w[q] = S26Split<21, false>::load(wr[q], kbx, iqs); else w[q] = S26IQ3S::load<LT>(wr[q], kbx, iqs, grid); }
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += Split<21>::apply(w[q], xbase + off[c] + kbx * 8, iqs);
        }
        if constexpr (TS) {   // S26: all RPW x GRP_NC sums in one transposed butterfly (bitwise the same sums)
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC) {
                const int c = j % GRP_NC;
#pragma unroll
                for (int q = 0; q < RPW; ++q)
                    if (j / GRP_NC == q && c < n) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = sum;
            }
            continue;
        } else {
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = s[q][c];
        }
    }
}

constexpr int S26_HMAX = 640 / 32;    // q8_1 blocks of one SwiGLU row (n_ff 640)

template<bool LX, int RPW, bool SL = false, bool TS = false, int BAL = 0>
__global__ void __launch_bounds__(256) s26_down_l_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                         float* __restrict__ out) {
    __shared__ block_q8_1 s_h[LX ? GRP_NC * S26_HMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 * RPW + warp;
    const bool live = r0 + 8 * (RPW - 1) < L.n_embd;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) wr[q] = blob + L.down_off + (size_t) (r0 + 8 * q) * L.d_row;
    const int nb = (int) (L.n_ff / 32), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* hbase = hq;
        int off[GRP_NC];
        if constexpr (LX) {
            __syncthreads();
            for (int i = threadIdx.x; i < n * hb; i += 256) {
                const int c = i / hb, j = i - c * hb;
                memcpy(&s_h[c * S26_HMAX + j], &hq[(size_t) (e + c) * hb + j], sizeof(s_h[0]));
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_HMAX;
            hbase = s_h;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        if constexpr (BAL > 0) {   // S26: 5 items per lane instead of 8 / 4, in BAL groups (loads first)
            constexpr int NI = 2 * S26_HMAX, IT = RPW * NI / 32;
            static_assert(RPW * NI % 32 == 0, "whole steps");
            auto group = [&]<int G0, int... J>(std::integer_sequence<int, J...>) {
                Split<20>::W w[sizeof...(J)];
                int kk[sizeof...(J)];
                bool hh[sizeof...(J)];
                ([&] {
                    using B = S26Bal<G0 + J, NI, RPW>;
                    hh[J] = B::QB != B::QA && lane >= B::THR;
                    kk[J] = B::P0 + lane - (hh[J] ? B::QB : B::QA) * NI;
                    const uint8_t* rp = hh[J] ? wr[B::QB] : wr[B::QA];
                    if constexpr (SL) w[J] = S26Split<20, false>::load(rp, kk[J] / 2, 2 * (kk[J] % 2));
                    else w[J] = Split<20>::load(rp, kk[J] / 2, 2 * (kk[J] % 2));
                }(), ...);
                ([&] {
                    using B = S26Bal<G0 + J, NI, RPW>;
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n) {
                            const float v = Split<20>::apply(w[J], hbase + off[c] + kk[J] / 2, 2 * (kk[J] % 2));
                            if (hh[J]) s[B::QB][c] += v; else s[B::QA][c] += v;
                        }
                }(), ...);
            };
            constexpr int G = (IT + BAL - 1) / BAL;
            [&]<int... Q>(std::integer_sequence<int, Q...>) {
                (group.template operator()<Q * G>(std::make_integer_sequence<int, (IT - Q * G < G ? IT - Q * G : G)>{}), ...);
            }(std::make_integer_sequence<int, BAL>{});
        } else
        for (int k = lane; k < nb * 2; k += 32) {
            const int kbx = k / 2, iqs = 2 * (k % 2);
            Split<20>::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) { if constexpr (SL) w[q] = S26Split<20, false>::load(wr[q], kbx, iqs); else w[q] = Split<20>::load(wr[q], kbx, iqs); }
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += Split<20>::apply(w[q], hbase + off[c] + kbx, iqs);
        }
        if constexpr (TS) {   // S26: all RPW x GRP_NC sums in one transposed butterfly (bitwise the same sums)
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            const int q = j / GRP_NC, c = j % GRP_NC;
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC && c < n)
                out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = sum;
            continue;
        } else {
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = s[q][c];
        }
    }
}


// S26: swiglu_entries_kernel + quantize_q8_1_kernel in one launch (the same h expression, then the same block quantizer,
// contraction off so the product cannot fuse into the first sum); h is still written (it is the scratch the old pair used)
__global__ void s26_swiglu_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                       block_q8_1* __restrict__ y, long long n) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // n is a multiple of 32: whole warps only
    const float g = gate[i];
    const float xi = (g / (1.0f + __expf(-g))) * up[i];
    h[i] = xi;
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);   // #606: clamped scale/sum (the S26 path bypassed the finite helper)
}
template<bool LT, bool LX, int RG, int RD, bool SL = false, bool FQ = false, bool TS = false, int BD = 0>
void s26_launch_l(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                  const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                  const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    const dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * RG)), (unsigned) cap_groups);
    s26_gu_l_kernel<LT, LX, RG, SL, TS><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    if (FQ) {
        s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
    } else {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        iq_detail::launch_quantize_q8_1_raw(h, hq, nh, s);
    }
    const dim3 gd((unsigned) (L.n_embd / (8 * RD)), (unsigned) cap_groups);
    s26_down_l_kernel<LX, RD, SL, TS, BD><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// ---------------------------------------------------------------- stream B: UD-Q4_K_XL grouped decode experts
// SLENDER_EXPERT_V2K=1: s26_gu_l_kernel / s26_down_l_kernel's structure (4 interleaved rows per warp, the chunk's q8_1
// activation rows in LDS, SwiGLU + q8_1 fused, optionally SLENDER_TSUM's transposed butterfly) for Q4_K / Q5_K gate/up
// and Q5_1 / Q8_0 down, which otherwise run native_gu_kernel / native_down_kernel (one entry at a time, the weight
// words re-read per column).  Each Fmt<TY>::dot is split into S27<TY>::load (everything that depends on the weight) and
// apply (the activation words and the same integer / float expression), the same impl functions, so a row's lane-strided
// k order, its terms and warp_sum are the old kernels': every output is bitwise the old one's (iq harness, memcmp).

template<int TG, bool LX, int RPW, bool TS>
__global__ void __launch_bounds__(256) s27_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                     float* __restrict__ gate, float* __restrict__ up) {
    using F = Fmt<TG>;
    using S = S27<TG>;
    __shared__ block_q8_1 s_x[LX ? GRP_NC * S26_XMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * GU_ROWS * RPW + warp;
    const bool live = row0 + GU_ROWS * (RPW - 1) < 2 * L.n_ff;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
    int rr[RPW];
    bool upq[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) {
        const int row = row0 + q * GU_ROWS;
        upq[q] = row >= L.n_ff;
        rr[q] = upq[q] ? row - (int) L.n_ff : row;
        wr[q] = blob + (upq[q] ? L.up_off : 0) + (size_t) rr[q] * L.gu_row;
    }
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* xbase = xq;
        int off[GRP_NC];
        if constexpr (LX) {
            __syncthreads();   // the previous chunk is done with s_x
            for (int i = threadIdx.x; i < n * xb; i += 256) {
                const int c = i / xb, j = i - c * xb;
                memcpy(&s_x[c * S26_XMAX + j], &xq[(size_t) ent_tok[e + c] * xb + j], sizeof(s_x[0]));
            }
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_XMAX;
            xbase = s_x;
            __syncthreads();
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            typename S::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) w[q] = S::load(wr[q], kbx, iqs);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += S::apply(w[q], xbase + off[c] + kbx * (F::qk / 32), iqs);
        }
        if constexpr (TS) {
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC) {
                const int c = j % GRP_NC;
#pragma unroll
                for (int q = 0; q < RPW; ++q)
                    if (j / GRP_NC == q && c < n) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = sum;
            }
            continue;
        } else {
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) (upq[q] ? up : gate)[(size_t) (e + c) * L.n_ff + rr[q]] = s[q][c];
        }
    }
}

template<int TD, bool LX, int RPW, bool TS>
__global__ void __launch_bounds__(256) s27_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_dst,
                                                       const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                       float* __restrict__ out) {
    using F = Fmt<TD>;
    using S = S27<TD>;
    __shared__ block_q8_1 s_h[LX ? GRP_NC * S26_HMAX : 1];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * 8 * RPW + warp;
    const bool live = r0 + 8 * (RPW - 1) < L.n_embd;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const uint8_t* wr[RPW];
#pragma unroll
    for (int q = 0; q < RPW; ++q) wr[q] = blob + L.down_off + (size_t) (r0 + 8 * q) * L.d_row;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        const block_q8_1* hbase = hq;
        int off[GRP_NC];
        if constexpr (LX) {
            __syncthreads();
            for (int i = threadIdx.x; i < n * hb; i += 256) {
                const int c = i / hb, j = i - c * hb;
                memcpy(&s_h[c * S26_HMAX + j], &hq[(size_t) (e + c) * hb + j], sizeof(s_h[0]));
            }
            __syncthreads();
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * S26_HMAX;
            hbase = s_h;
        } else {
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
        }
        if (!live) continue;
        float s[RPW][GRP_NC];
#pragma unroll
        for (int q = 0; q < RPW; ++q)
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) s[q][c] = 0.0f;
        for (int k = lane; k < nb * F::ipb; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            typename S::W w[RPW];
#pragma unroll
            for (int q = 0; q < RPW; ++q) w[q] = S::load(wr[q], kbx, iqs);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] += S::apply(w[q], hbase + off[c] + kbx * (F::qk / 32), iqs);
        }
        if constexpr (TS) {
            constexpr int P = s26ts::pow2_ceil(RPW * GRP_NC);
            float v[P];
#pragma unroll
            for (int j = 0; j < P; ++j) v[j] = j < RPW * GRP_NC ? s[j / GRP_NC][j % GRP_NC] : 0.0f;
            const float sum = s26ts::tsum<P>(v, lane);
            const int j = s26ts::tsum_token<P>(lane);
            const int q = j / GRP_NC, c = j % GRP_NC;
            if (lane == s26ts::tsum_lane<P>(j) && j < RPW * GRP_NC && c < n)
                out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = sum;
            continue;
        } else {
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[q][c] = warp_sum(s[q][c]);
#pragma unroll
            for (int q = 0; q < RPW; ++q)
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 8 * q] = s[q][c];
        }
    }
}

template<int TG, int TD, bool LX, int RG, int RD, bool TS>
void s27_launch(const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                const block_q8_1* X, float* gate, float* up, float* h, block_q8_1* hq, float* out, long long nh) {
    const dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * RG)), (unsigned) cap_groups);
    s27_gu_kernel<TG, LX, RG, TS><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
    const dim3 gd((unsigned) (L.n_embd / (8 * RD)), (unsigned) cap_groups);
    s27_down_kernel<TD, LX, RD, TS><<<gd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
template<int TG, int TD>
void s27_launch_ts(bool ts, const NativeExpertLayout& L, int64_t cap_groups, cudaStream_t s,
                   const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                   const int32_t* ent_dst, const int32_t* ent_tok, const block_q8_1* X, float* gate, float* up, float* h,
                   block_q8_1* hq, float* out, long long nh) {
    if (ts) s27_launch<TG, TD, true, 4, 4, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
    else s27_launch<TG, TD, true, 4, 4, false>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh);
}


template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out) {
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels || split_off<TD>()) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if constexpr (kTqType<TD>) {   // the trellis down types: the codebook staged where tq_stage_on() or tq_sub8_on()
        if (tq_stage_on() || tq_sub8_on()) {
            if (g_no_sub16_gu) launch_pdl(native_down_multi_kernel<TD, false, true>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else launch_pdl(native_down_multi_kernel<TD, true, true>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else launch_pdl(native_down_multi_kernel<TD, true, false>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else if constexpr (kStageIqGrid<TD>) {   // IQ1-IQ3 down: stage codebook LUTs in shared memory (same policy as launch_gu)
        const bool stage = g_stage_grid && !((TD == 18 || TD == 21) && !stage_tables_on());
        if (stage) {
            if (g_no_sub16_gu) launch_pdl(native_down_multi_kernel<TD, false, true>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else launch_pdl(native_down_multi_kernel<TD, true, true>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        } else {
            if (g_no_sub16_gu) launch_pdl(native_down_multi_kernel<TD, false, false>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else launch_pdl(native_down_multi_kernel<TD, true, false>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
    }
    else if (g_no_sub16_gu) launch_pdl(native_down_multi_kernel<TD, false, false>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else launch_pdl(native_down_multi_kernel<TD, true, false>, grid, dim3(256), 0, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// ---------------------------------------------------------------- SLENDER_DOWN_WS: the decode down projection, staged
// (opt-in, default off; cc 6.0 only).  native_down_multi_kernel's IQ4_NL (K 40, n_ff 640) and Q2_0 (K 20) rows read each
// weight as 2-byte loads, an item at a time, straight from global memory, and a block (32 / 16 rows) waits on that.
// Here a block copies its rows (IQ4_NL 32, Q2_0 64: 11,520 bytes) into shared memory with 16-byte loads - one round
// trip, all in flight - reads the plan words before the group test and the entries' destination rows before the weights
// land, and then runs the production row dots on the copy: the same 8 / 16-lane sub-warp, lane t, items, float
// expressions and order (row_dot_40_sub8 / row_dot_20_sub16: s += item t (+ t + 32), s16, s8, s24, the __fadd_rn's,
// xor 4..1 / 8..1, * sd).  Two integer-only changes inside an item: the dp4a emulation's byte products are taken from
// the table lookup's bytes with vmad byte selectors (no interleaving byte_perm), and IQ4_NL's lookup uses raw prmt
// selectors (bit 3, sign replicate, only touches the bytes the low/high merge drops; lhsi's nibbles are 0..7, so no
// 0x7777 masks).  An item's int32 sum is the sum of the same int8 x int8 products, so every output is bit for bit
// native_down_multi_kernel's (memcmp equal on all 48 layers of the Swift 1.5 IQ3_S pack, all 512 experts, 1-6
// entries a group and T = 1..4 plans; native_expert_bench checks it against mode 0 and mode 8 by output hash).
#if defined(SLENDER_EXPERIMENTAL_SM60) && !defined(__HIPCC__) && !defined(SLENDER_USE_HIP) && !defined(SLENDER_HIP_GFX906) && \
    !defined(SLENDER_GPU_METAL)
#define SLENDER_DOWN_WS_BUILT 1   // the CUDA build with SLENDER_EXPERIMENTAL_SM60 only
#else
#define SLENDER_DOWN_WS_BUILT 0
#endif
#if SLENDER_DOWN_WS_BUILT
#define SLENDER_DWS_VMAD(r, a, sa, b, sb) asm("vmad.s32.s32.s32 %0, %1.b" #sa ", %2.b" #sb ", %0;" : "+r"(r) : "r"(a), "r"(b))

__device__ __forceinline__ uint32_t dws_prmt(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// get_int_from_table_16(q4, kvalues_iq4nl) before its 0x6420 / 0x7531 interleave: t0 = T(v0) T(v16) T(v1) T(v17),
// t1 = T(v2) T(v18) T(v3) T(v19).  low = prmt(T0..7, q) is right for codes < 8, high = prmt(T8..15, q ^ 0x8..) for
// codes >= 8, and the merge with lhsi (nibbles 0..7) takes exactly those bytes - the same bytes as __byte_perm's masked
// selectors give.
__device__ __forceinline__ void dws_iq4_tab(uint32_t q4, int& t0, int& t1) {
    const uint32_t* table32 = (const uint32_t*) kvalues_iq4nl;
    const uint32_t lhsi = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t qx = q4 ^ 0x88888888u;
    t0 = (int) dws_prmt(dws_prmt(table32[0], table32[1], q4), dws_prmt(table32[2], table32[3], qx), lhsi);
    t1 = (int) dws_prmt(dws_prmt(table32[0], table32[1], q4 >> 16), dws_prmt(table32[2], table32[3], qx >> 16), lhsi >> 16);
}

struct DwsIq4W { int t0[2], t1[2]; float dw; };

__device__ __forceinline__ DwsIq4W dws_iq4_load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_iq4_nl* bq4 = (const block_iq4_nl*) vbq + kbx;
    DwsIq4W r;
#pragma unroll
    for (int l = 0; l < 2; ++l) dws_iq4_tab((uint32_t) get_int_b2(bq4->qs, iqs + l), r.t0[l], r.t1[l]);
    r.dw = __half2float(bq4->d);
    return r;
}

// = Split<20>::apply(Split<20>::load(...)): x_l = (t0.b0 t0.b2 t1.b0 t1.b2) . q8[l], y_l = (t0.b1 t0.b3 t1.b1 t1.b3) . q8[l + 4]
__device__ __forceinline__ float dws_iq4_apply(const DwsIq4W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = (const int*) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < 2; ++l) {
        const int A = q8[l + 0], B = q8[l + 4];
        SLENDER_DWS_VMAD(sumi, r.t0[l], 0, A, 0);
        SLENDER_DWS_VMAD(sumi, r.t0[l], 2, A, 1);
        SLENDER_DWS_VMAD(sumi, r.t1[l], 0, A, 2);
        SLENDER_DWS_VMAD(sumi, r.t1[l], 2, A, 3);
        SLENDER_DWS_VMAD(sumi, r.t0[l], 1, B, 0);
        SLENDER_DWS_VMAD(sumi, r.t0[l], 3, B, 1);
        SLENDER_DWS_VMAD(sumi, r.t1[l], 1, B, 2);
        SLENDER_DWS_VMAD(sumi, r.t1[l], 3, B, 3);
    }
    const float d = r.dw * __low2float(bq8_1->ds);
    return d * sumi;
}

// row_dot_40_sub8<20, NC, true> (t < 8: its k loop is k = t, t + 32), the five items' words loaded first
template<int NC>
__device__ __forceinline__ void dws_row40(const uint8_t* row, const block_q8_1* x, int t, float (&s)[NC]) {
    const int k0 = t, k1 = t + 32, k2 = t + 16, k3 = t + 8, k4 = t + 24;
    const DwsIq4W w0 = dws_iq4_load(row, k0 / 2, 2 * (k0 % 2));
    const DwsIq4W w1 = dws_iq4_load(row, k1 / 2, 2 * (k1 % 2));
    const DwsIq4W w2 = dws_iq4_load(row, k2 / 2, 2 * (k2 % 2));
    const DwsIq4W w3 = dws_iq4_load(row, k3 / 2, 2 * (k3 % 2));
    const DwsIq4W w4 = dws_iq4_load(row, k4 / 2, 2 * (k4 % 2));
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const block_q8_1* xc = x + 20 * c;
        s[c] = 0.0f;
        s[c] += dws_iq4_apply(w0, xc + k0 / 2, 2 * (k0 % 2));
        s[c] += dws_iq4_apply(w1, xc + k1 / 2, 2 * (k1 % 2));
        {
            float s16 = 0.0f;
            s16 += dws_iq4_apply(w2, xc + k2 / 2, 2 * (k2 % 2));
            s[c] = __fadd_rn(s[c], s16);
        }
        float s8 = 0.0f;
        s8 += dws_iq4_apply(w3, xc + k3 / 2, 2 * (k3 % 2));
        {
            float s24 = 0.0f;
            s24 += dws_iq4_apply(w4, xc + k4 / 2, 2 * (k4 % 2));
            s[c] = __fadd_rn(s[c], __fadd_rn(s8, s24));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

// Split<42>::load before its 0x5140 / 0x7362 interleave (qx = qe.b0 qo.b0 qe.b1 qo.b1, qy = qe.b2 qo.b2 qe.b3 qo.b3)
struct DwsQ2W { int qe[4], qo[4]; float d2; };

__device__ __forceinline__ DwsQ2W dws_q2_load(const void* __restrict__ vbq, int kbx, int iqs) {
    const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
    DwsQ2W r;
    r.d2 = bq2_0->d;
    const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        r.qe[j] = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
        r.qo[j] = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
    }
    return r;
}

// = Split<42>::apply, the 32 products summed in two int32 chains
__device__ __forceinline__ float dws_q2_apply(const DwsQ2W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
    const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
    int a[2] = { 0, 0 };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
        const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
        int& x = a[j & 1];
        SLENDER_DWS_VMAD(x, u, 0, r.qe[j], 0);
        SLENDER_DWS_VMAD(x, u, 1, r.qo[j], 0);
        SLENDER_DWS_VMAD(x, u, 2, r.qe[j], 1);
        SLENDER_DWS_VMAD(x, u, 3, r.qo[j], 1);
        SLENDER_DWS_VMAD(x, v, 0, r.qe[j], 2);
        SLENDER_DWS_VMAD(x, v, 1, r.qo[j], 2);
        SLENDER_DWS_VMAD(x, v, 2, r.qe[j], 3);
        SLENDER_DWS_VMAD(x, v, 3, r.qo[j], 3);
    }
    const int sumi = a[0] + a[1];
    const float d8 = __low2float(bq8_1_chunk->ds);
    return r.d2 * d8 * sumi;
}

// row_dot_20_sub16<42, NC, true>
template<int NC>
__device__ __forceinline__ void dws_row20(const uint8_t* row, const block_q8_1* x, int t, float (&s)[NC]) {
    const DwsQ2W w = dws_q2_load(row, t / 2, t % 2);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = 0.0f;
        s[c] += dws_q2_apply(w, x + 20 * c + (t / 2) * 2, t % 2);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
    if (t < 4) {
        const int k = t + 16;
        const DwsQ2W w2 = dws_q2_load(row, k / 2, k % 2);
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[c] += dws_q2_apply(w2, x + 20 * c + (k / 2) * 2, k % 2);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

// NC entries of one row; every lane of the sub-warp holds the same sum (butterfly), lane c stores entry c
template<int TD, int NC>
__device__ __forceinline__ void dws_rows(const uint8_t* wr, const block_q8_1* s_hq, int t, float sd, float* __restrict__ out,
                                         const int (&dst)[NC], int64_t n_embd, int r) {
    float s[NC];
    if constexpr (TD == 20) dws_row40<NC>(wr, s_hq, t, s);
    else dws_row20<NC>(wr, s_hq, t, s);
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (t == c) out[(size_t) dst[c] * n_embd + r] = s[c] * sd;
}

// grid (n_embd / RB, gy), 256 threads: RB = 32 IQ4_NL rows (one pass of 8-lane rows) or 64 Q2_0 rows (four passes of
// 16-lane rows); entries NCMAX at a time (1: a T = 1 window, every group one entry; 4: as GRP_NC)
template<int TD, int NCMAX>
__global__ void __launch_bounds__(256, 4) native_down_ws_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    constexpr int LPR = TD == 20 ? 8 : 16, RPP = 256 / LPR, P = TD == 20 ? 1 : 4, RB = RPP * P;
    constexpr int DROW = TD == 20 ? 360 : 180, WB = RB * DROW, NV = (WB / 16 + 255) / 256;
    static_assert(WB % 16 == 0, "16-byte copies");
    SLENDER_SHARED_ALIGN16_U32(s_w, WB / 4);
    SLENDER_SHARED_ALIGN16_U32(s_hq_buf, NCMAX * 20 * 9);
    const int tid = threadIdx.x, t = tid % LPR, sub = tid / LPR;
    const int r0 = blockIdx.x * RB;
    const int nrow = min(RB, (int) L.n_embd - r0);
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    // the plan words of this block row's first group before the test (gridDim.y <= cap_groups: in bounds)
    int g = blockIdx.y;
    unsigned long long gpu = grp_ptr[g];
    int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int ng = *n_groups;
    for (; g < ng; g += gridDim.y) {   // the group stride, as native_down_multi_kernel
        if (g != (int) blockIdx.y) {
            __syncthreads();
            gpu = grp_ptr[g];
            e0 = grp_start[g];
            e1 = grp_start[g + 1];
        }
        const uint8_t* gp = (const uint8_t*) gpu + L.down_off + (size_t) r0 * DROW;
        const float sd = L.tail_off ? ((const float*) (gpu + L.tail_off))[2] : 1.0f;
        int dst[NCMAX];
#pragma unroll
        for (int c = 0; c < NCMAX; ++c) dst[c] = ent_dst[min(e0 + c, e1 - 1)];
        const int nbytes = nrow * DROW;
        if ((((uintptr_t) gp) & 15) == 0 && (nbytes & 15) == 0) {
            const uint4* src = reinterpret_cast<const uint4*>(gp);
            uint4* dw = reinterpret_cast<uint4*>(s_w);
            uint4 v[NV];
#pragma unroll
            for (int k = 0; k < NV; ++k)
                if (tid + 256 * k < (nbytes >> 4)) v[k] = __ldg(src + tid + 256 * k);
#pragma unroll
            for (int k = 0; k < NV; ++k)
                if (tid + 256 * k < (nbytes >> 4)) dw[tid + 256 * k] = v[k];
        } else {
            const uint16_t* s2 = reinterpret_cast<const uint16_t*>(gp);
            uint16_t* d2 = reinterpret_cast<uint16_t*>(s_w);
            for (int i = tid; i < (nbytes >> 1); i += 256) d2[i] = s2[i];
        }
        for (int e = e0; e < e1; e += NCMAX) {
            const int n = min(NCMAX, e1 - e);
            if (e != e0) {
                __syncthreads();
#pragma unroll
                for (int c = 0; c < NCMAX; ++c) dst[c] = ent_dst[min(e + c, e1 - 1)];
            }
            const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
            for (int i = tid; i < n * 180; i += 256) s_hq_buf[i] = src[i];
            __syncthreads();
#pragma unroll
            for (int p = 0; p < P; ++p) {
                const int rl = p * RPP + sub;
                if (rl >= nrow) continue;
                const uint8_t* wr = reinterpret_cast<const uint8_t*>(s_w) + rl * DROW;
                const int r = r0 + rl;
                if constexpr (NCMAX == 1) {
                    const int d1[1] = { dst[0] };
                    dws_rows<TD, 1>(wr, s_hq, t, sd, out, d1, L.n_embd, r);
                } else {
                    static_assert(NCMAX == 4, "NCMAX 1 or 4");
                    if (n == 1) {
                        const int d1[1] = { dst[0] };
                        dws_rows<TD, 1>(wr, s_hq, t, sd, out, d1, L.n_embd, r);
                    } else if (n == 2) {
                        const int d2[2] = { dst[0], dst[1] };
                        dws_rows<TD, 2>(wr, s_hq, t, sd, out, d2, L.n_embd, r);
                    } else if (n == 3) {
                        const int d3[3] = { dst[0], dst[1], dst[2] };
                        dws_rows<TD, 3>(wr, s_hq, t, sd, out, d3, L.n_embd, r);
                    } else {
                        const int d4[4] = { dst[0], dst[1], dst[2], dst[3] };
                        dws_rows<TD, 4>(wr, s_hq, t, sd, out, d4, L.n_embd, r);
                    }
                }
            }
        }
    }
}
#undef SLENDER_DWS_VMAD

// SLENDER_DOWN_WS=1 on a compute capability 6.0 device: the IQ4_NL / Q2_0 down rows at n_ff 640 take
// native_down_ws_kernel (whatever the expert mode: it is bitwise mode 0's, and mode 8's matches mode 0)
bool down_ws_on(const NativeExpertLayout& L) {
    static const bool env = env_on("SLENDER_DOWN_WS");
    if (!env || g_old_kernels || g_no_sub16_gu || L.n_ff != 640 || (L.d_type != 20 && L.d_type != 42)) return false;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = slender::cc_major_of(major) == 6 && slender::cc_minor_of(minor) == 0 ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

void launch_down_ws(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                    const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    const int rb = L.d_type == 20 ? 32 : 64;
    const dim3 grid((unsigned) ((L.n_embd + rb - 1) / rb), (unsigned) gy);
    const bool one = cap_groups <= 10;   // a T = 1 window: ten groups of one entry
    if (L.d_type == 20) {
        if (one) native_down_ws_kernel<20, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_ws_kernel<20, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        if (one) native_down_ws_kernel<42, 1><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_ws_kernel<42, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
}
#endif  // SLENDER_DOWN_WS_BUILT


}  // namespace

namespace {
inline size_t expert_row_bytes(int ty, int64_t n) noexcept {
    if (ty == 39) return (n > 0 && n % 32 == 0) ? (size_t) (n / 32) * sizeof(block_mxfp4) : 0;
    return iq_row_bytes(ty, n);
}
inline bool expert_type_ok(int ty) noexcept {
    return is_iq(ty) || ty == 39;
}
#if !defined(__HIPCC__)
inline int iq_device_sm_count() noexcept {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 36; }
    int sm = cached[dev].load(std::memory_order_acquire);
    if (sm <= 0) {
        int v = 0;
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) {
            (void) cudaGetLastError();
            v = 36;
        }
        cached[dev].store(v, std::memory_order_release);
        sm = v;
    }
    return sm;
}
#endif
}  // namespace

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return native_expert_supported(gu_type, gu_type, d_type, n_embd, n_ff);
}

bool native_expert_supported(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    if (is_exl3_type(gate_type) && is_exl3_type(up_type) && is_exl3_type(d_type)) {
        return exl3_expert_supported(gate_type, up_type, d_type, n_embd, n_ff);
    }
    const int qg = gu_qk(gate_type), qu = gu_qk(up_type), qd = d_qk(d_type);
    // a type without row bytes would make every row (and the up/down offsets) 0: refused, not run wrong
    return qg > 0 && qu > 0 && qd > 0 && expert_row_bytes(gate_type, n_embd) > 0 && expert_row_bytes(up_type, n_embd) > 0 &&
           expert_row_bytes(d_type, n_ff) > 0 && expert_type_ok(gate_type) && expert_type_ok(up_type) && expert_type_ok(d_type) &&
           n_embd % qg == 0 && n_embd % qu == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return native_expert_layout(gu_type, gu_type, d_type, n_embd, n_ff);
}

NativeExpertLayout native_expert_layout(int gate_type, int up_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gate_type;
    L.up_type = up_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    if (is_exl3_type(gate_type) && is_exl3_type(up_type) && is_exl3_type(d_type)) {
        const Exl3BlobOffsets off = exl3_expert_blob_offsets(
            n_embd, n_ff, exl3_bpw_x2(gate_type), exl3_bpw_x2(up_type), exl3_bpw_x2(d_type));
        L.gu_row = 0;
        L.up_row = 0;
        L.d_row = 0;
        L.up_off = off.up_off;
        L.down_off = off.down_off;
        L.bytes = off.total_bytes;
        return L;
    }
    L.gu_row = expert_row_bytes(gate_type, n_embd);
    L.up_row = expert_row_bytes(up_type, n_embd);
    L.d_row = expert_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = L.up_off + (size_t) n_ff * L.up_row;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    // NVFP4: {s_gate, s_up, s_down, 0} after down (tools/iq_pack.py) whenever any projection is NVFP4; a mixed
    // expert's other projection has 1.0 there, so the kernels below multiply by it unconditionally
    if (gate_type == 40 || up_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

NativeExpertLayout native_expert_layout_nib(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    namespace nb = slender::core::nibble;
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.gu_nib = true;
    L.gu_row = (size_t) (nb::kItems * nb::kItemBytes);   // a row's codes (the scales and d follow all the codes)
    L.up_off = nb::kUpCodesOff;
    L.down_off = nb::kDownOff;
    L.bytes = nb::slot_bytes_for((uint64_t) n_embd * L.d_row);
    return L;
}


size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    const size_t stride_f = (f + 255) & ~(size_t) 255;
    const size_t q8_bytes = (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
    // At T=1 (cap <= 16), reserve 8 * stride_f + q8_bytes (~136 KiB at cap=8, n_ff=512) to unlock EXL3 T=1
    // external split_k=2/4 (requires 2 * split_k * stride_f) with negligible VRAM cost.
    const size_t f_mult = (cap > 0 && cap <= 16) ? (size_t) 8 : (size_t) 3;
    return f_mult * stride_f + q8_bytes;
}


// The AMD layouts below (SLENDER_EXP_MODE) also build for CUDA: Volta takes mode 8 by default (exp_mode), every
// other CUDA card keeps mode 0, the CUDA layout above.
#if 1  // dflash2-kern: the layouts build for every HIP arch too (default mode stays 0 off gfx906; SLENDER_EXP_MODE picks one)
#define SLENDER_EXP_LAYOUTS 1
#else
#define SLENDER_EXP_LAYOUTS 0
#endif
#if defined(SLENDER_HIP_GFX906)
constexpr int kExpModeDefault = 7;
constexpr int kExpFallback = 2;   // modes 5-8 on a format without an LDS kernel: R2
constexpr bool kExpLds16 = false; // IQ2_XXS gate/up: R2 as measured on gfx906
#else
constexpr int kExpModeDefault = 0;
constexpr int kExpFallback = 0;   // ... the CUDA layout (V100, IQ2_XXS gate/up: R2 183 us vs 113)
constexpr bool kExpLds16 = true;  // IQ2_XXS gate/up in LDS too
#endif
#if SLENDER_EXP_LAYOUTS
// ---- AMD layouts for the grouped native experts (SLENDER_EXP_MODE; 0 = the CUDA one above).
// 1 (W64): a row per 64-lane wavefront - 4x the wavefronts, ~1-2 calls per lane, a 64-lane butterfly.
// 2 (R2):  a 32-lane logical warp computes TWO rows in one loop - two independent load chains in flight.
// Either way a (row, entry) sum does not depend on the window size.
template<int TY>
__device__ __forceinline__ float row_dot64(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 64) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
#pragma unroll
#if defined(__HIPCC__)
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
#else
    __trap();   // a 64-lane wavefront: mode 1 is gfx906's only
#endif
    return s;
}
template<int TY>
__device__ __forceinline__ void row_dot2(const uint8_t* r0, const uint8_t* r1, const block_q8_1* x, int nb, int lane,
                                         float& o0, float& o1) {
    using F = Fmt<TY>;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        const float a = F::dot(r0, xk, kbx, iqs);
        const float b = F::dot(r1, xk, kbx, iqs);
        s0 += a;
        s1 += b;
    }
    o0 = warp_sum(s0);
    o1 = warp_sum(s1);
}
template<int TY, int NR>
__device__ __forceinline__ void row_dotn(const uint8_t* const* r, const block_q8_1* x, int nb, int lane, float* o) {
    using F = Fmt<TY>;
    float acc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) acc[i] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        float d[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) d[i] = F::dot(r[i], xk, kbx, iqs);
#pragma unroll
        for (int i = 0; i < NR; ++i) acc[i] += d[i];
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) o[i] = warp_sum(acc[i]);
}
template<int TG, int MODE>
__global__ void __launch_bounds__(256) native_gu_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = 2 * (int) L.n_ff;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    if constexpr (MODE == 1) {
        const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + (threadIdx.x >> 6);
        if (row >= nrow) return;
        const uint8_t* wr = wrow(row);
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) put(row, e, v);
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 32 + warp;
        if (row0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = wrow(row0 + 8 * i < nrow ? row0 + 8 * i : row0);
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TG, 4>(w, xq + (size_t) ent_tok[e] * xb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (row0 + 8 * i < nrow) put(row0 + 8 * i, e, o[i]);
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 16 + warp, row1 = row0 + 8;
        if (row0 >= nrow) return;
        const bool two = row1 < nrow;
        const uint8_t* w0 = wrow(row0);
        const uint8_t* w1 = wrow(two ? row1 : row0);
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TG>(w0, w1, xq + (size_t) ent_tok[e] * xb, nb, lane, a, b);
            if (lane == 0) { put(row0, e, a); if (two) put(row1, e, b); }
        }
    }
}
template<int TD, int MODE>
__global__ void __launch_bounds__(256) native_down_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                              float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = (int) L.n_embd;
    if constexpr (MODE == 1) {
        const int lane = threadIdx.x & 63, r = blockIdx.x * 4 + (threadIdx.x >> 6);
        if (r >= nrow) return;
        const uint8_t* wr = blob + L.down_off + (size_t) r * L.d_row;
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = v;
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 32 + warp;
        if (r0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = blob + L.down_off + (size_t) (r0 + 8 * i < nrow ? r0 + 8 * i : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TD, 4>(w, hq + (size_t) e * hb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (r0 + 8 * i < nrow) out[(size_t) ent_dst[e] * L.n_embd + r0 + 8 * i] = o[i];
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 16 + warp, r1 = r0 + 8;
        if (r0 >= nrow) return;
        const bool two = r1 < nrow;
        const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
        const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TD>(w0, w1, hq + (size_t) e * hb, nb, lane, a, b);
            if (lane == 0) {
                out[(size_t) ent_dst[e] * L.n_embd + r0] = a;
                if (two) out[(size_t) ent_dst[e] * L.n_embd + r1] = b;
            }
        }
    }
}
// ---- 5 (LDS): gate/up of the grid formats (IQ2_S, IQ3_XXS, IQ3_S) with the codebook grid and the group's q8_1
// activations in LDS.  The bench showed gate/up compute-bound, not bandwidth-bound (T = 2 costs ~1.8x T = 1 on the
// same weights, 110-130 GB/s): each call issues its grid lookups and eight activation loads through the vector
// memory path after the weight load.  Same calls, same lane-strided k, same R2 row pairs, same warp_sum: the
// output is bitwise the mode-2 one.
template<int TY> struct GridOf;
template<> struct GridOf<22> { using T = uint64_t; static constexpr int N = 1024; __device__ static const T* src() { return iq2s_grid; } };
template<> struct GridOf<16> { using T = uint64_t; static constexpr int N = 256; __device__ static const T* src() { return iq2xxs_grid; } };
template<> struct GridOf<17> { using T = uint64_t; static constexpr int N = 512; __device__ static const T* src() { return iq2xs_grid; } };
template<> struct GridOf<18> { using T = uint32_t; static constexpr int N = 256; __device__ static const T* src() { return iq3xxs_grid; } };
template<> struct GridOf<21> { using T = uint32_t; static constexpr int N = 512; __device__ static const T* src() { return iq3s_grid; } };
template<> struct GridOf<23> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // IQ4_XS: no grid
template<> struct GridOf<40> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // NVFP4: no grid

// SG = 1 (mode 6): the signs without byte-SIMD ops, which gfx906 lacks (slender_vcmpne4 / slender_vsub4 unpack to
// ~12 word ops each).  m = the sign nibble as 0x00/0xff bytes; (g ^ m) is g or -g-1 per byte, so
// dp4a(g ^ m, u) - dp4a(m, u) = sum(s g u) exactly - the same integers, the same floats.
__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = __umul24(n & 0xFu, 0x204081u) & 0x01010101u;
    return (int) ((b << 8) - b);
}
template<int TY, int SG> struct DotG;
template<int SG> struct DotG<22, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs_packed_8[l0 / 2]), m1 = nib_mask(signs_packed_8[l0 / 2] >> 4);
            acc = ggml_cuda_dp4a(grid_pos[0] ^ m0, u0, acc);
            acc = ggml_cuda_dp4a(grid_pos[1] ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
            acc = ggml_cuda_dp4a(grid_l, u0, acc);
            acc = ggml_cuda_dp4a(grid_h, u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<18, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(grid[q3[l0 + 0]], grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs), m1 = nib_mask(signs >> 4);
            sumi = ggml_cuda_dp4a(grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<21, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs_packed_8[l0 / 2]), m1 = nib_mask(signs_packed_8[l0 / 2] >> 4);
            sumi = ggml_cuda_dp4a(grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats
template<int SG> struct DotG<16, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + aux8[k0 / 2]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        if constexpr (SG == 1) {
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            sumi = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, sumi);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, sumi);
        }
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XS: vec_dot_iq2_xs_q8_1 with the 512-entry iq2xs_grid in LDS (4 KB) - bitwise equal to mode 0
template<int SG> struct DotG<17, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + (q2[l0 / 2] & 0x1FF));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            acc = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, acc);
            acc = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, acc);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

template<int SG> struct DotG<23, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); } };
template<int SG> struct DotG<40, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_nvfp4_q8_1(vbq, bq8_1, kbx, iqs); } };

constexpr int LDS_RB = 64;       // gate/up rows per block (4 R2 passes of 16)
constexpr int LDS_NT = 4;        // entries whose activations sit in LDS at once (T <= 4)
constexpr int LDS_NT_WIDE = 8;   // wider LDS batching for T = 5..8 (eliminates 2x MoE weight reload)

template<int TG, int SG, bool TI = false>
__global__ void __launch_bounds__(256) native_gu_lds_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    __shared__ GT sgrid[GridOf<TG>::N];
    extern __shared__ int sx_raw[];   // LDS_NT tokens x xb blocks of q8_1 (36 bytes = 9 ints each)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;       // uniform over the block
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = 2 * (int) L.n_ff;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int row0 = blockIdx.x * LDS_RB + p * 16 + warp, row1 = row0 + 8;
            if (row0 >= nrow) break;
            const bool two = row1 < nrow;
            const uint8_t* w0 = wrow(row0);
            const uint8_t* w1 = wrow(two ? row1 : row0);
            if constexpr (TI) {   // mode 7: the tokens inside the k loop - one weight load per k for all of them
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                            const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { put(row0, c0 + j, a); if (two) put(row1, c0 + j, b); }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
                continue;
            }
            for (int j = 0; j < cn; ++j) {
                const block_q8_1* x = sx + (size_t) j * xb;
                float s0 = 0.0f, s1 = 0.0f;
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const block_q8_1* xk = x + kbx * (F::qk / 32);
                    const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                    const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                    s0 += a;
                    s1 += b;
                }
                s0 = warp_sum(s0);
                s1 = warp_sum(s1);
                if (lane == 0) { put(row0, c0 + j, s0); if (two) put(row1, c0 + j, s1); }
            }
        }
    }
}

#if defined(__HIPCC__)
#define SLENDER_LDS_LNT_BOUNDS(NT_, LNT_) __launch_bounds__(NT_)
#else
#define SLENDER_LDS_LNT_BOUNDS(NT_, LNT_) __launch_bounds__(NT_, ((LNT_) == 1 && (NT_) == 256) ? 4 : 1)
#endif

// ---- 7 (down): the group's q8_1 h rows in LDS, the tokens inside the k loop, the R2 row pairs of mode 2 -
// the same per-(row, entry) sums in the same order: bitwise the mode-2 output.
template<int TD, int NT = 256, int LNT = LDS_NT, bool SKIP_HOT = false>   // NT = 512 (SLENDER_GU_NT512, n_embd 2048 K-quant / Q8_0 down only): the same rows over 16 warps, bit-identical
__global__ void SLENDER_LDS_LNT_BOUNDS(NT, LNT) native_down_lds_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_dst_,
                                                              const block_q8_1* hq_, NativeExpertLayout L,
                                                              float* out_) {
    using F = Fmt<TD>;
    static_assert(NT == 256 || (NT == 512 && (TD == 8 || TD == 12 || TD == 13 || TD == 14 || TD == 23)), "native_down_lds_kernel: NT = 512 is for K-quant, Q8_0, and IQ4_XS formats");
    static_assert(LNT == 1 || (LNT >= 4 && LNT <= 8), "native_down_lds_kernel: LNT must be 1 or in 4..8");
    pdl_trigger();
    pdl_wait();
    const unsigned long long* SLENDER_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* SLENDER_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* SLENDER_PDL_RESTRICT hq = hq_;
    float* SLENDER_PDL_RESTRICT out = out_;
    constexpr int kWarps = NT / 32;
    constexpr bool kStageSplit = (TD == 18 || TD == 21);
    constexpr int kGridN = (TD == 21) ? 1024 : (TD == 18) ? 512 : 1;
    __shared__ uint32_t sgrid[kGridN];
    extern __shared__ int sh_raw[];   // LNT entries x hb blocks of q8_1
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    if constexpr (SKIP_HOT) { if (e1 - e0 > 8) return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
    const int nb = (int) (L.n_ff / F::qk), hb = (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kCanSub8 = kSplit<TD> && (TD == 20 || TD == 40 || TD == 42);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 42 && TD != 20);
    // Bit-exact sub-warp paths only: row_dot_40_sub8 (IQ4_NL n_ff=640), row_dot_20_sub8 (NVFP4/Q2_0 n_ff=640),
    // row_dot_80_sub16 (Q8_0 n_ff=640), and 1-item-per-lane n_items==16 (IQ3_XXS/IQ3_S/IQ4_XS n_ff=512).
    const bool use_sub8 = NT == 256 && kCanSub8 && ((TD == 20 && n_items == 40) || ((TD == 40 || TD == 42) && n_items == 20));
    const bool use_sub16 = (NT == 256 || (NT == 512 && TD == 23)) && kCanSub16 && !use_sub8 && ((TD == 8 && LNT <= 4 && n_items == 80) || n_items == 16);
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * hb);   // the chunk's entries are contiguous
            for (int i = tid; i < cn * hb * 9; i += NT) sh_raw[i] = src[i];
        }
        __syncthreads();
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    int off[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                    if constexpr (TD == 20) {
                        row_dot_40_sub8<TD, NTC, true, kStageSplit>(w, sh, off, NTC, slane, s, sgrid);
                    } else if constexpr (TD == 40 || TD == 42) {
                        row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s);
                    }
                    if (slane == 0) {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = s[j];
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                if constexpr (LNT == 1) {
                    pass8(std::integral_constant<int, 1>{});
                } else {
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        case 4: pass8(std::integral_constant<int, 4>{}); break;
                        case 5: if constexpr (LNT >= 5) pass8(std::integral_constant<int, 5>{}); break;
                        case 6: if constexpr (LNT >= 6) pass8(std::integral_constant<int, 6>{}); break;
                        case 7: if constexpr (LNT >= 7) pass8(std::integral_constant<int, 7>{}); break;
                        default: if constexpr (LNT >= 8) pass8(std::integral_constant<int, 8>{}); break;
                    }
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = NT/16 rows/pass x LDS_RB/(NT/16) passes = 64 rows), 100% active lanes + hoisted load!
            constexpr int kSub16Rows = NT / 16;
            constexpr int kSub16Passes = LDS_RB / kSub16Rows;
            const int sub_row = (tid >> 4);   // 0..kSub16Rows-1 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            for (int p = 0; p < kSub16Passes; ++p) {
                const int r = blockIdx.x * LDS_RB + p * kSub16Rows + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        if constexpr (TD == 8 && LNT <= 4) {
                            if (n_items == 80) {
                                float s[NTC];
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
                        // n_items == 16: one item per lane t16 in 0..15; + 0.0f matches warp_sum's o=16 step bit-for-bit.
                        const int k = t16;
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            float v = __fadd_rn(Split<TD>::apply(rw, xk, iqs), 0.0f);
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                            if (t16 == 0) {
                                if constexpr (TD == 40) v *= sd;
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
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
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: if constexpr (LNT >= 5) pass16(std::integral_constant<int, 5>{}); break;
                        case 6: if constexpr (LNT >= 6) pass16(std::integral_constant<int, 6>{}); break;
                        case 7: if constexpr (LNT >= 7) pass16(std::integral_constant<int, 7>{}); break;
                        default: if constexpr (LNT >= 8) pass16(std::integral_constant<int, 8>{}); break;
                    }
                }
            }
            continue;
        }
        if constexpr (LNT > 4) {
            // Single-row loop for LNT=8: halves live accumulators (s[NTC] instead of s0+s1) and Split
            // weight structs, eliminating register spills with 0 extra HBM reads and 0-ULP bit-exact sums.
            for (int p = 0; p < LDS_RB / kWarps; ++p) {
                const int r = blockIdx.x * LDS_RB + p * kWarps + warp;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass1 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += F::dot(w, xk, kbx, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float v = warp_sum(s[j]) * sd;
                        if (lane == 0) out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                    }
                };
                switch (cn) {
                    case 1: pass1(std::integral_constant<int, 1>{}); break;
                    case 2: pass1(std::integral_constant<int, 2>{}); break;
                    case 3: pass1(std::integral_constant<int, 3>{}); break;
                    case 4: pass1(std::integral_constant<int, 4>{}); break;
                    case 5: pass1(std::integral_constant<int, 5>{}); break;
                    case 6: pass1(std::integral_constant<int, 6>{}); break;
                    case 7: pass1(std::integral_constant<int, 7>{}); break;
                    default: pass1(std::integral_constant<int, 8>{}); break;
                }
            }
        } else {
            for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
                const int r0 = blockIdx.x * LDS_RB + p * (2 * kWarps) + warp, r1 = r0 + kWarps;
                if (r0 >= nrow) break;
                const bool two = r1 < nrow;
                const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
                const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < n_items; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            {
                                const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                    s0[j] += Split<TD>::apply(rw0, xk, iqs);
                                }
                            }
                            {
                                const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                    s1[j] += Split<TD>::apply(rw1, xk, iqs);
                                }
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                const float a = F::dot(w0, xk, kbx, iqs);
                                const float b = F::dot(w1, xk, kbx, iqs);
                                s0[j] += a;
                                s1[j] += b;
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                        if (lane == 0) {
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                            if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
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

// ---- 8: mode 7's gate/up with SwiGLU and the q8_1 quantization in the epilogue.  A block takes h rows
// [r0, r0 + 32): gate rows r0.. and up rows r0.. (64 weight rows, the same per-(row, entry) sums as mode 7), so
// one 32-lane warp per entry holds exactly one q8_1 block of h and runs quantize_q8_1_kernel's own code on it -
// bitwise the separate kernels' hq, two launches fewer per call.
// Hoists Split<TG>::load outside the per-entry loop (j = 0..NTC-1) so multi-token verify hits decode weights ONCE
// instead of NTC times, and supports all Unsloth K-quants, Q8_0, IQ*, Q2_0, and NVFP4 with exact tail scales.
// SLENDER_GU_NT512: native_gu_fused_kernel and native_down_lds_kernel with 16 warps a block (512 threads) for the K-quant / Q8_0 experts of an n_embd 2048 model (Qwen4-35B-A3B's Unsloth GGUFs):
// the same per-row arithmetic, so the logits are bit-identical; 1 = on, 0 = off, unset = on for compute capability 12.0 and 8.9, off elsewhere.  Decided per card (the card the calling thread is on).
bool gu_nt512() {
    static const int env = [] { const char* v = std::getenv("SLENDER_GU_NT512"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    static int per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const int emaj = slender::cc_major_of(major);
        per_dev[dev] = (emaj >= 8) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

template<int TG, int NT = 256, int LNT = LDS_NT, bool SKIP_HOT = false>   // NT = 512 (SLENDER_GU_NT512, n_embd 2048 K-quant / Q8_0 gate-up only): the same rows over 16 warps, bit-identical
__global__ void SLENDER_LDS_LNT_BOUNDS(NT, LNT) native_gu_fused_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_tok_,
                                                              const block_q8_1* xq_, NativeExpertLayout L,
                                                              block_q8_1* hq_) {
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    static_assert(NT == 256 || (NT == 512 && !kHasGrid && TG != 40), "native_gu_fused_kernel: NT = 512 is for the K-quant and Q8_0 formats");
    static_assert(LNT == 1 || (LNT >= 4 && LNT <= NT / 32), "native_gu_fused_kernel: LNT must be 1 or in 4..NT/32");
    pdl_trigger();
    pdl_wait();
    const unsigned long long* SLENDER_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* SLENDER_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* SLENDER_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* SLENDER_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* SLENDER_PDL_RESTRICT xq = xq_;
    block_q8_1* SLENDER_PDL_RESTRICT hq = hq_;
    constexpr int kWarps = NT / 32, kPasses = 32 / kWarps;
    // TG == 18 (IQ3_XXS): 256 grid + 256 sign masks = 512 u32s; TG == 21 (IQ3_S): 512 grid + 512 sign masks = 1024 u32s!
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 1024 : TG == 21 ? 1024 : (TG == 17 || TG == 18) ? 512 : 256) : 1;
    using GT = typename std::conditional<(TG == 16 || TG == 17 || TG == 22), uint64_t, uint32_t>::type;
    __shared__ GT sgrid[kGridN];
    __shared__ float res[LNT][64];
    extern __shared__ int sx_raw[];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    if constexpr (SKIP_HOT) { if (e1 - e0 > 8) return; }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (kHasGrid) {
        const GT* gsrc = GridOf<TG>::src();
        for (int i = tid; i < GridOf<TG>::N; i += NT) sgrid[i] = gsrc[i];
        if constexpr (TG == 18) {
            stage_iq3xxs_masks((uint32_t*) sgrid, tid, 256);
        } else if constexpr (TG == 21) {
            // Fill sign mask tables at [512..767] (low nibble) and [768..1023] (high nibble) for Split<21>::load<true>.
            const uint32_t m_lo = (uint32_t) nib_mask((uint32_t) tid);
            const uint32_t m_hi = (uint32_t) nib_mask((uint32_t) tid >> 4);
            sgrid[512 + tid] = m_lo;
            sgrid[768 + tid] = m_hi;
        }
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += NT) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        bool did_sub16 = false;
        if constexpr (NT == 256 && kSplit<TG> && LNT <= 4) {
            if (nb * F::ipb == 80) {
                did_sub16 = true;
                // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes (0 idle
                // lanes on k=64..79), halves shared activation reads, bitwise identical addition tree to warp_sum!
                const int sub = tid >> 4;
                const int t16 = tid & 15;
                for (int p = 0; p < 2; ++p) {
                    const int i0 = p * 16 + sub;
                    const int i1 = 32 + i0;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    auto pass16 = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        row_dot2_80_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                      (const uint32_t*) sgrid);
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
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
        }
        if (!did_sub16) {
            if constexpr (LNT > 4) {
                for (int p = 0; p < 64 / kWarps; ++p) {
                    const int idx = p * kWarps + warp;
                    const uint8_t* w = wrow(idx);
                    auto pass1 = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = lane; k < nb * F::ipb; k += 32) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            if constexpr (kSplit<TG>) {
                                const auto rw = Split<TG>::template load<kStageSplit>(w, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                    s[j] += Split<TG>::apply(rw, xk, iqs);
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                    s[j] += DotG<TG, 1>::f(w, xk, kbx, iqs, sgrid);
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float v = warp_sum(s[j]);
                            if (lane == 0) res[j][idx] = v;
                        }
                    };
                    switch (cn) {
                        case 1: pass1(std::integral_constant<int, 1>{}); break;
                        case 2: pass1(std::integral_constant<int, 2>{}); break;
                        case 3: pass1(std::integral_constant<int, 3>{}); break;
                        case 4: pass1(std::integral_constant<int, 4>{}); break;
                        case 5: pass1(std::integral_constant<int, 5>{}); break;
                        case 6: pass1(std::integral_constant<int, 6>{}); break;
                        case 7: pass1(std::integral_constant<int, 7>{}); break;
                        default: pass1(std::integral_constant<int, 8>{}); break;
                    }
                }
            } else {
                for (int p = 0; p < kPasses; ++p) {
                    const int i0 = p * (2 * kWarps) + warp, i1 = i0 + kWarps;
                    const uint8_t* w0 = wrow(i0);
                    const uint8_t* w1 = wrow(i1);
                    auto pass = [&](auto ntc) {
                        constexpr int NTC = decltype(ntc)::value;
                        float s0[NTC], s1[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                        for (int k = lane; k < nb * F::ipb; k += 32) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            if constexpr (kSplit<TG>) {
                                {
                                    const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                                    for (int j = 0; j < NTC; ++j) {
                                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                        s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                    }
                                }
                                {
                                    const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                                    for (int j = 0; j < NTC; ++j) {
                                        const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                        s1[j] += Split<TG>::apply(rw1, xk, iqs);
                                    }
                                }
                            } else {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                    const float a = DotG<TG, 1>::f(w0, xk, kbx, iqs, sgrid);
                                    const float b = DotG<TG, 1>::f(w1, xk, kbx, iqs, sgrid);
                                    s0[j] += a;
                                    s1[j] += b;
                                }
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                            if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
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
        __syncthreads();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
#if defined(__HIPCC__)
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
            const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

#undef SLENDER_LDS_LNT_BOUNDS

template<int LNT>
static void launch_gu_fused_lnt(const NativeExpertLayout& L, dim3 gl, size_t sh, bool nt512, cudaStream_t s,
                                const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                const int32_t* ent_tok, const block_q8_1* X, block_q8_1* hq) {
    (void) nt512;
    if constexpr (LNT > 1) {
        if (nt512) {
            switch (L.gu_type) {
                case 8:  launch_pdl(native_gu_fused_kernel<8, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 10: launch_pdl(native_gu_fused_kernel<10, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 11: launch_pdl(native_gu_fused_kernel<11, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 12: launch_pdl(native_gu_fused_kernel<12, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 13: launch_pdl(native_gu_fused_kernel<13, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef SLENDER_Q6K_EXPERTS
                case 14: launch_pdl(native_gu_fused_kernel<14, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
                case 23: launch_pdl(native_gu_fused_kernel<23, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                default: break;
            }
            return;
        }
    }
    switch (L.gu_type) {
        case 2:  launch_pdl(native_gu_fused_kernel<2, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 3:  launch_pdl(native_gu_fused_kernel<3, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 6:  launch_pdl(native_gu_fused_kernel<6, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 7:  launch_pdl(native_gu_fused_kernel<7, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 8:  launch_pdl(native_gu_fused_kernel<8, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 10: launch_pdl(native_gu_fused_kernel<10, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 11: launch_pdl(native_gu_fused_kernel<11, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 12: launch_pdl(native_gu_fused_kernel<12, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 13: launch_pdl(native_gu_fused_kernel<13, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef SLENDER_Q6K_EXPERTS
        case 14: launch_pdl(native_gu_fused_kernel<14, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
        case 16: launch_pdl(native_gu_fused_kernel<16, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 17: launch_pdl(native_gu_fused_kernel<17, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 18: launch_pdl(native_gu_fused_kernel<18, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 20: launch_pdl(native_gu_fused_kernel<20, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 21: launch_pdl(native_gu_fused_kernel<21, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 23: launch_pdl(native_gu_fused_kernel<23, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 29: launch_pdl(native_gu_fused_kernel<29, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 39: launch_pdl(native_gu_fused_kernel<39, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 40: launch_pdl(native_gu_fused_kernel<40, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        case 42: launch_pdl(native_gu_fused_kernel<42, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
        default: launch_pdl(native_gu_fused_kernel<22, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
    }
}

template<int LNT>
static void launch_down_lds_lnt(const NativeExpertLayout& L, dim3 gl, size_t sh, bool nt512, cudaStream_t s,
                                const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                                const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    (void) nt512;
    if constexpr (LNT > 1) {
        if (nt512) {
            switch (L.d_type) {
                case 8:  launch_pdl(native_down_lds_kernel<8, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                case 12: launch_pdl(native_down_lds_kernel<12, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                case 13: launch_pdl(native_down_lds_kernel<13, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#ifdef SLENDER_Q6K_EXPERTS
                case 14: launch_pdl(native_down_lds_kernel<14, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#endif
                case 23: launch_pdl(native_down_lds_kernel<23, 512, LNT>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                default: break;
            }
            return;
        }
    }
    switch (L.d_type) {
        case 2:  launch_pdl(native_down_lds_kernel<2, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 3:  launch_pdl(native_down_lds_kernel<3, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 6:  launch_pdl(native_down_lds_kernel<6, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 7:  launch_pdl(native_down_lds_kernel<7, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 8:  launch_pdl(native_down_lds_kernel<8, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 10: launch_pdl(native_down_lds_kernel<10, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 11: launch_pdl(native_down_lds_kernel<11, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 12: launch_pdl(native_down_lds_kernel<12, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 13: launch_pdl(native_down_lds_kernel<13, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#ifdef SLENDER_Q6K_EXPERTS
        case 14: launch_pdl(native_down_lds_kernel<14, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#endif
        case 16: launch_pdl(native_down_lds_kernel<16, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 17: launch_pdl(native_down_lds_kernel<17, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 18: launch_pdl(native_down_lds_kernel<18, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 20: launch_pdl(native_down_lds_kernel<20, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 21: launch_pdl(native_down_lds_kernel<21, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 22: launch_pdl(native_down_lds_kernel<22, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 23: launch_pdl(native_down_lds_kernel<23, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 39: launch_pdl(native_down_lds_kernel<39, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 40: launch_pdl(native_down_lds_kernel<40, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: launch_pdl(native_down_lds_kernel<42, 256, LNT>, gl, dim3(256), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
}

// dflash2-kern: Strix Halo (gfx1151) takes mode 8 (gate/up + SwiGLU + q8_1 in one launch, the group's activations in LDS) for the
// IQ packs' gate/up: native_expert_bench on the IQ3_S pack's real rows, 45 groups of one entry (a 8-token verify window's call),
// gate/up -25% (IQ2_S), -8% (IQ3_XXS), -6% (IQ3_S), bitwise equal to mode 0.  SLENDER_GFX1151_EXP8=0 keeps the old layout.
bool gfx1151_exp8(int dev) {
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        const char* v = std::getenv("SLENDER_GFX1151_EXP8");
        cudaDeviceProp p;
        per_dev[dev] = !(v != nullptr && v[0] == '0') && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                               slender::kernels::gfx_arch_is_gfx1151(p.gcnArchName) ? 2 : 1;
        (void) cudaGetLastError();
    }
    return per_dev[dev] == 2;
#else
    (void) dev;
    return false;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode (the bench); -1 = SLENDER_EXP_MODE, else the card's default
int exp_mode() {
    static const int m = [] { const char* v = std::getenv("SLENDER_EXP_MODE"); return v ? std::atoi(v) : -1; }();
    if (g_exp_mode >= 0) return g_exp_mode;
    if (m >= 0) return m;
#if defined(SLENDER_HIP_GFX906)
    return kExpModeDefault;
#else
    // Mode 8 keeps the grid and the group's activations in shared memory with SwiGLU + q8_1 fused.  Volta can opt in;
    // GB10 takes it with the sm_121 defaults (IQ3_S, fixed 512-token MTP workload, 8 balanced pairs: decode +11.7%
    // paired median, 6/8 wins, identical output).  Every other CUDA card keeps the CUDA layout.
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return kExpModeDefault;
    if (!per_dev[dev] && gfx1151_exp8(dev)) per_dev[dev] = 1 + 8;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const int emaj = slender::cc_major_of(major), emin = slender::cc_minor_of(minor);
        const char* sm70 = std::getenv("SLENDER_SM70_TABLE");   // PR 1401: Volta's mode 8 is opt-in until confirmed on a V100
        // Pascal GP100 (sm_60): mode 8 too, on by default (Tesla P100: bitwise equal on the model's layers, the down
        // projection 116 -> 94 us and IQ3_S gate/up 360 -> 229 us in a 28-group VRAM call); SLENDER_SM60_TABLE=0 keeps the CUDA layout
        const char* sm60 = std::getenv("SLENDER_SM60_TABLE");
        const bool p100 = emaj == 6 && emin == 0 && (sm60 == nullptr || std::atoi(sm60) != 0);
        // Pascal with dp4a (sm_61): mode 8 as well, on by default (Tesla P40, native_expert_bench on the IQ3_S pack's
        // layers, an 18-group call at 2 tokens: IQ3_S 390 -> 255 us, IQ3_XXS 345 -> 252 us, IQ2_S 290 -> 238 us,
        // IQ4_XS 328 -> 261 us, bitwise equal); SLENDER_SM61_TABLE=0 keeps the CUDA layout
        const char* sm61 = std::getenv("SLENDER_SM61_TABLE");
        const bool p40 = emaj == 6 && emin == 1 && (sm61 == nullptr || std::atoi(sm61) != 0);
        const char* sm121 = std::getenv("SLENDER_SM121_PERF");
        const bool gb10 = emaj == 12 && emin == 1 && !slender::qwen_defaults_026() &&
                          (sm121 == nullptr || std::atoi(sm121) != 0);
        // Turing (sm_75): mode 4 (native_expert_bench, real Q2_0 rows of Flash-Next, bitwise equal to mode 0 on an RTX
        // 2080 Ti: 10 experts x 1 entry 47.3 -> 41.4 us, 30 x 1 120.2 -> 100.2 us); the down projection keeps the CUDA
        // layout in windows of 4+ tokens (sm75_down_em below).  SLENDER_SM75_EXP=0 keeps the CUDA layout.
        const bool turing = slender::sm75_switch("SLENDER_SM75_EXP", major, minor);
        per_dev[dev] = 1 + ((emaj == 7 && emin == 0 && sm70 != nullptr && std::atoi(sm70) != 0) || p100 || p40 || gb10 ? 8 : turing ? 4 : kExpModeDefault);
    }
    return per_dev[dev] - 1;
#endif
}
#endif
int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only, 3 gate/up only
#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__)
// The down projection's mode on Turing's default: mode 4 is slower than the CUDA layout once groups have 3+ entries
// (12 x 3: 36.5 -> 40.8 us, 16 x 4: 56.9 -> 68.9) - windows of 4+ tokens (cap_groups > 30) keep mode 0 there.
int sm75_down_em(int em0, int64_t cap_groups) {
    if (em0 != 4 || g_exp_mode >= 0 || std::getenv("SLENDER_EXP_MODE") != nullptr || cap_groups <= 30) return em0;
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return em0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return slender::is_sm75(major, minor) ? 0 : em0;
}
#else
int sm75_down_em(int em0, int64_t) { return em0; }
#endif

void native_expert_set_mode(int mode, int phase) {
#if SLENDER_EXP_LAYOUTS
    g_exp_mode = mode;
#else
    (void) mode;
#endif
    g_exp_phase = phase;
}

namespace {
bool g_grouped_v1 = env_on("SLENDER_GROUPED_V1");
}  // namespace

#include "moe_sh9_q4.cuh"
#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__) && (SLENDER_VERIFY_MAX_T > 8)
#include "moe_tc_kq_w64.cuh"
#endif

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

bool native_expert_sh9_enabled() {
#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__)
    const char* v = std::getenv("SLENDER_MOE_SH9");
    if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_IQ3_SH9");
    if (v == nullptr || v[0] == '\0') v = std::getenv("SLENDER_MOE_SH9");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    static std::atomic<int> per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa{};
        const bool got_cc = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        const int cmaj = slender::cc_major_of(maj);
        const bool ok = got_cc &&
                        (cmaj >= 8) &&
                        cudaFuncGetAttributes(&fa, native_gu_fused_sh9_kernel<12>) == cudaSuccess &&
                        fa.binaryVersion >= 75;
        (void) cudaGetLastError();
        cur = ok ? 2 : 1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur == 2;
#else
    return false;
#endif
}

bool native_expert_sh9_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__)
    return n_embd == 2048 && n_ff == 512 && moe_sh9_type_ok(gu_type) && moe_sh9_type_ok(d_type) &&
           !g_grouped_v1 && exp_mode() == 8 && gu_nt512() && g_exp_phase == 0;
#else
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
#endif
}

bool native_expert_grouped_sh9(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                               const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                               int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                               const void* sh_gate, const void* sh_up, const void* sh_down, void* sh_hq, float* sh_out,
                               int sh_ntok, void* stream) {
#if SLENDER_EXP_LAYOUTS && !defined(__HIPCC__)
    if (!native_expert_sh9_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff) || L.mixed_gu() || L.act != 0 ||
        L.had_block != 0 || L.tail_off != 0 || nib_layout(L) || cap_groups <= 0 || cap_entries <= 0 ||
        sh_ntok < 1 || sh_ntok > 8 || !sh_gate || !sh_up || !sh_down || !sh_hq || !sh_out)
        return false;
    if (((uintptr_t) sh_gate & 3u) != 0u || ((uintptr_t) sh_up & 3u) != 0u || ((uintptr_t) sh_down & 3u) != 0u)
        return false;
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255) & ~(size_t) 255;
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
    const uint8_t* sh_g = (const uint8_t*) sh_gate;
    const uint8_t* sh_u = (const uint8_t*) sh_up;
    const uint8_t* sh_d = (const uint8_t*) sh_down;
    block_q8_1* sh_hq_p = (block_q8_1*) sh_hq;

    const bool t1 = (cap_entries <= cap_groups) && (sh_ntok == 1);
    const int sm = iq_device_sm_count();
    const int k_cta = t1 ? 4 : 2;
    const int max_gu_tiles = (int) ((cap_groups + 1) * 16);
    const int gu_ctas = (std::max)(1, (std::min)(max_gu_tiles, k_cta * sm));
    const dim3 gl_gu((unsigned) gu_ctas);
    const size_t sh_gu = (size_t) (t1 ? 1 : LDS_NT) * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
    if (t1) {
        switch (L.gu_type) {
#define SLENDER_SH9_GU1(T) \
            case T: launch_pdl(native_gu_fused_sh9_kernel<T, 256, 1>, gl_gu, dim3(256), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
            SLENDER_SH9_FMTS(SLENDER_SH9_GU1)
#undef SLENDER_SH9_GU1
            default: return false;
        }
    } else {
        switch (L.gu_type) {
#define SLENDER_SH9_GUM(T) \
            case T: launch_pdl(native_gu_fused_sh9_kernel<T, 512, LDS_NT>, gl_gu, dim3(512), sh_gu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, sh_g, sh_u, sh_hq_p, sh_ntok); break;
            SLENDER_SH9_FMTS(SLENDER_SH9_GUM)
#undef SLENDER_SH9_GUM
            default: return false;
        }
    }
    const int max_dn_tiles = (int) ((cap_groups + 1) * 64);
    const int dn_ctas = (std::max)(1, (std::min)(max_dn_tiles, k_cta * sm));
    const dim3 gl_dn((unsigned) dn_ctas);
    const size_t sh_dn = (size_t) (t1 ? 1 : LDS_NT) * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
    if (t1) {
        switch (L.d_type) {
#define SLENDER_SH9_DN1(T) \
            case T: launch_pdl(native_down_lds_sh9_kernel<T, 256, 1>, gl_dn, dim3(256), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
            SLENDER_SH9_FMTS(SLENDER_SH9_DN1)
#undef SLENDER_SH9_DN1
            default: return false;
        }
    } else {
        switch (L.d_type) {
#define SLENDER_SH9_DNM(T) \
            case T: launch_pdl(native_down_lds_sh9_kernel<T, 512, LDS_NT>, gl_dn, dim3(512), sh_dn, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, sh_d, sh_hq_p, sh_out, sh_ntok); break;
            SLENDER_SH9_FMTS(SLENDER_SH9_DNM)
#undef SLENDER_SH9_DNM
            default: return false;
        }
    }
    slender::dispatch::kernel(slender::dispatch::kExpert, 2, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    check("native_expert_grouped_sh9");
    return true;
#else
    (void) L; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_dst; (void) ent_tok;
    (void) cap_groups; (void) cap_entries; (void) x_q8_1; (void) scratch; (void) out;
    (void) sh_gate; (void) sh_up; (void) sh_down; (void) sh_hq; (void) sh_out; (void) sh_ntok; (void) stream;
    return false;
#endif
}


void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups, const float* x_f32
#if defined(SLENDER_HAVE_LORA)
                           , const int32_t* ent_ids,
                           const slender::core::MoeExpertLora* moe_lora
#endif
) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
#if defined(SLENDER_HAVE_LORA)
    const bool has_lora_gu = moe_lora != nullptr && (moe_lora->gate != nullptr || moe_lora->up != nullptr);
    const bool has_lora_down = moe_lora != nullptr && moe_lora->down != nullptr;
    const bool has_lora = has_lora_gu || has_lora_down;
    if (has_lora && (ent_ids == nullptr || (has_lora_gu && x_f32 == nullptr))) {
        std::fprintf(stderr, "native_expert_grouped: moe_lora requires ent_ids (and x_f32 for gate/up)\n");
        std::exit(1);
    }
#else
    const bool has_lora_down = false;
    const bool has_lora = false;
#endif
    if (is_exl3_type(L.gu_type)) {
        slender::dispatch::kernel(slender::dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
        exl3_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                            cap_groups, cap_entries, x_f32, scratch, out, stream, grid_groups);
#if defined(SLENDER_HAVE_LORA)
        if (has_lora_down) {
            lora_moe_grouped_add(static_cast<const float*>(scratch), /*x_by_tok=*/false, ent_tok, ent_dst,
                                 grp_start, n_groups, ent_ids, (int) cap_groups, *moe_lora->down, out,
                                 (int) L.n_embd, stream);
        }
#endif
        return;
    }
#if !defined(SLENDER_HAVE_LORA)
    (void) x_f32;
#endif
    slender::dispatch::kernel(slender::dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);   // BW-MEASURE: one grouped expert call
    if (L.n_ff % 32 != 0) { std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long) L.n_ff); std::exit(1); }
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
#if !SLENDER_EXPERT_NIBBLE_BUILT
    if (L.gu_nib) {   // SLENDER_EXPERT_NIBBLE's slots: the switch is refused at start in a build without the kernels
        std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up slots are not built into this engine\n");
        std::exit(1);
    }
#endif
    const bool mixed_gu = L.mixed_gu();
    // SLENDER_EXPERT_NIBBLE (nib_layout): only the gate/up step below takes another kernel (launch_gu_nib, in place of
    // launch_gu); SwiGLU, the q8_1 quantization and the down rows (GGUF, at L.down_off) are the layout's own
    static const bool v2 = [] { const char* v = std::getenv("SLENDER_EXPERT_V2"); return v && v[0] == '1'; }();
    if (!mixed_gu && !has_lora && v2 && L.act == 0 && !nib_layout(L) && L.gu_type == 21 && L.d_type == 20 && L.n_embd == 2560 && L.n_ff == 640) {   // S26: see s26_gu_l_kernel
        // S26 SLENDER_TSUM=1: the sums as one transposed butterfly per warp (s26_tsum.cuh; bitwise the same values)
        static const bool ts = [] { const char* v = std::getenv("SLENDER_TSUM"); return v && v[0] == '1'; }();
        // (+ down rows' items spread evenly over the lanes, one load group: bitwise, harness 1.09-1.12x vs 1.03-1.06x;
        // the same for gate / up was 0.6-0.8x)
        if (ts) s26_launch_l<true, true, 4, 4, true, true, true, 1>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                             hq, out, (long long) cap_entries * L.n_ff);
        else s26_launch_l<true, true, 4, 4, true, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                        hq, out, (long long) cap_entries * L.n_ff);
        check("native_expert_grouped (v2)");
        return;
    }
    // stream B: UD-Q4_K_XL's Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down (see S27 above)
    // MODEL-UPDATE: on by default on gfx12 (every output the old kernels' bits; R9700, UD-Q4_K_XL decode, 5 interleaved
    // pairs: story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5); SLENDER_EXPERT_V2K=0 turns it off, =1 turns it on
    // elsewhere (not measured on other cards)
    static const bool v2k = [] {
        const char* v = std::getenv("SLENDER_EXPERT_V2K");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         slender::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        return g12;
#else
        return false;
#endif
    }();
    // Qwen3.6-35B-A3B (n_embd 2048, n_ff 512, Q4_K / Q5_K gate+up, Q5_K down): the same kernels, the geometry only sizes the grid
    const bool q36geo = L.n_embd == 2048 && L.n_ff == 512 && L.d_type == 13;
    if (!mixed_gu && !has_lora && v2k && L.act == 0 && (L.gu_type == 12 || L.gu_type == 13) &&
        (((L.d_type == 7 || L.d_type == 8) && L.n_embd == 2560 && L.n_ff == 640) || q36geo)) {
        static const bool ts = [] { const char* v = std::getenv("SLENDER_TSUM"); return v && v[0] == '1'; }();
        const long long nh = (long long) cap_entries * L.n_ff;
#define SLENDER_V2K(G, D) s27_launch_ts<G, D>(ts, L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh)
        if (q36geo) {
            // the gate/up of the V2K path (4 rows per warp, the chunk's activations in LDS) + SwiGLU/q8_1, and the old down kernel:
            // for n_ff 512 the new down kernel measured slower (15.1 vs 13.4 us per layer on gfx1201, R9700)
            const dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * 4)), (unsigned) cap_groups);
            if (L.gu_type == 12) s27_gu_kernel<12, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else s27_gu_kernel<13, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
            const int d13_rows = (!g_old_kernels && !g_no_sub16_gu && d_split(13)) ? 16 : 8;
            const dim3 gd((unsigned) ((L.n_embd + d13_rows - 1) / d13_rows), (unsigned) cap_groups);
            launch_down<13>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else if (L.gu_type == 12 && L.d_type == 7) SLENDER_V2K(12, 7);
        else if (L.gu_type == 12) SLENDER_V2K(12, 8);
        else if (L.d_type == 7) SLENDER_V2K(13, 7);
        else SLENDER_V2K(13, 8);
#undef SLENDER_V2K
        check("native_expert_grouped (v2k)");
        return;
    }
    const bool v1 = g_grouped_v1;
    const int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    const bool gu_sub16_2560 = L.n_embd == 2560 && gu_dots(L.gu_type, L.n_embd) == 80;
    const bool gu_sub16_2048 = L.n_embd == 2048 && gu_sub16_2048_ok(L.gu_type);
    const int gu_rows = (!g_old_kernels && !g_no_sub16_gu && gu_split(L.gu_type) &&
                         (gu_sub16_2560 || gu_sub16_2048)) ? 16 : GU_ROWS;   // qk 128 (APR trellis), 160/320-dot types at 2560: no sub-16 rows, see launch_gu
    const dim3 ggu((unsigned) ((2 * L.n_ff + gu_rows - 1) / gu_rows), (unsigned) gy);
#if SLENDER_EXP_LAYOUTS
#if defined(SLENDER_HIP_GFX906)
    const int em0 = exp_mode();
#else
    // CUDA: the AMD layouts launch a block row per possible group, so a call that strides (a verify window's PCIe
    // call, grid_groups 1..cap) keeps the CUDA layout: V100, 0 groups 11.3 vs 6.5 us, 1 group of 2 29.6 vs 21.3
    const int em0 = (grid_groups > 0 && grid_groups < cap_groups) ? 0 : exp_mode();
#endif
#endif
    bool hip_gu_done = false;
#if defined(SLENDER_USE_HIP)
    if (!mixed_gu && hip_native_moe_enabled() && !has_lora && !v1 && g_exp_phase != 2 && g_exp_phase != 3) {
        hip_gu_done = hip_moe_gu_swiglu_kq(L, grp_ptr, grp_start, n_groups, ent_tok, cap_groups, cap_entries,
                                           gy, X, hq, s);
        if (hip_gu_done) check("native_expert_grouped/hip_gu_swiglu");
    }
#endif
#if SLENDER_EXP_LAYOUTS
    // Opt-in Wide-64 Swap-AB INT8 TC K-quant grouped MoE + Hot/Cold cnt>8 disjoint split (SLENDER_MOE_W64_TC=1..7, T>=32).
    bool w64_tc_gu_done = false;
    bool w64_tc_hot_gu = false;
    bool w64_tc_hot_dn = false;
#if !defined(__HIPCC__) && (SLENDER_VERIFY_MAX_T > 8)
    if (!mixed_gu && !has_lora && !hip_gu_done && !nib_layout(L) && L.act == 0 && !v1 && g_exp_phase == 0 && em0 == 8 &&
        cap_entries >= 256) {
        const bool hot_cold_ok = gu_nt512() && L.n_embd == 2048 && (L.n_ff % 32) == 0;
        const int w64_rc = launch_moe_w64_tc_kq(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                                                X, scratch, out, hot_cold_ok, s);
        if (w64_rc == 1) {
            slender::dispatch::kernel(slender::dispatch::kExpert, 3, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            check("native_expert_grouped/w64_tc_kq");
            return;
        }
        w64_tc_gu_done = (w64_rc == 2);
        w64_tc_hot_gu = (w64_rc == 3 || w64_rc == 4);
        w64_tc_hot_dn = (w64_rc == 3);
    }
#endif
    const bool fused_gu = w64_tc_gu_done || (!mixed_gu && !hip_gu_done && !has_lora && !nib_layout(L) && L.act == 0 && L.had_block == 0 && em0 == 8 && L.n_embd <= 4096 &&
                          ((kExpLds16 && L.gu_type == 16) || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 20 ||
                           L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42 ||
                           L.gu_type == 2 || L.gu_type == 3 || L.gu_type == 6 || L.gu_type == 7 ||
                           L.gu_type == 8 || L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 ||
#ifdef SLENDER_Q6K_EXPERTS
                           L.gu_type == 14 ||
#endif
                           L.gu_type == 39 || L.gu_type == 40) &&
                          L.n_ff % 32 == 0);
    if (fused_gu && g_exp_phase != 2 && !w64_tc_gu_done) {
        const dim3 gl((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        // At T=1 (cap_entries <= cap_groups), use dedicated LNT=1, NT=256 (2.5 KiB SMEM, 4 CTAs/SM -> 1 wave, zero tail).
        // Use LNT=8 when T=5..8 (or small-group wide batches) and N<=2560 so hot experts read weights once
        // without hurting SMEM/register occupancy on T=1..4 or N=4096.
        const bool lnt1 = !w64_tc_hot_gu && (cap_entries <= cap_groups);
        const bool lnt8 = !lnt1 && !w64_tc_hot_gu && (L.n_embd <= 2560) && (cap_entries > LDS_NT) && (cap_groups <= LDS_NT || cap_entries > 32);
        const size_t sh = (size_t) (lnt1 ? 1 : (lnt8 ? LDS_NT_WIDE : LDS_NT)) * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        const bool nt512 = !lnt1 && gu_nt512() && L.n_embd == 2048 && (L.gu_type == 8 || (L.gu_type >= 10 && L.gu_type <= 13)
#ifdef SLENDER_Q6K_EXPERTS
                                                                || L.gu_type == 14
#endif
                                                                || L.gu_type == 23);   // K-quant / Q8_0 / IQ4_XS gate-up of Qwen4's width: 16 warps a block (SLENDER_GU_NT512=1)
#if !defined(__HIPCC__) && (SLENDER_VERIFY_MAX_T > 8)
        if (w64_tc_hot_gu) {
            switch (L.gu_type) {
                case 12: launch_pdl(native_gu_fused_kernel<12, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
                case 13: launch_pdl(native_gu_fused_kernel<13, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#ifdef SLENDER_Q6K_EXPERTS
                case 14: launch_pdl(native_gu_fused_kernel<14, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq); break;
#endif
                default: break;
            }
        } else
#endif
        if (lnt1)      launch_gu_fused_lnt<1>(L, gl, sh, false, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        else if (lnt8) launch_gu_fused_lnt<LDS_NT_WIDE>(L, gl, sh, nt512, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        else           launch_gu_fused_lnt<LDS_NT>(L, gl, sh, nt512, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        check("native_expert_grouped/gu fused");
    }
#endif
    // 147-verify SLENDER_GU_SWIGLU=1: gate/up + SwiGLU + q8_1 in one launch where the CUDA layout's 16-lane kernel would run
    bool gs_done = hip_gu_done;
#if SLENDER_EXP_LAYOUTS
    const bool gs_layout = !fused_gu && (em0 == 0 || (em0 >= 5 && kExpFallback == 0));
#else
    const bool gs_layout = true;
#endif
    if (!mixed_gu && !gs_done && !has_lora && gs_layout && L.act == 0 && !nib_layout(L) && g_exp_phase == 0 && !v1) {
        gs_done = iq_detail::dispatch_gu_swiglu(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        if (gs_done) check("native_expert_grouped/gu+swiglu");
    }
    {   // BW-MEASURE: which gate/up form ran: 1 = fused gate/up/SwiGLU/q8_1 (em 8), 2 = GU_SWIGLU one launch, 3 = separate gate/up + SwiGLU launches
#if SLENDER_EXP_LAYOUTS
        const int gu_form = fused_gu ? 1 : (gs_done ? 2 : 3);
#else
        const int gu_form = gs_done ? 2 : 3;
#endif
        slender::dispatch::kernel(slender::dispatch::kExpert, gu_form, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    }
#if SLENDER_EXP_LAYOUTS
    if (g_exp_phase != 2 && !fused_gu && !gs_done) {
#else
    if (g_exp_phase != 2 && !gs_done) {
#endif
    if (mixed_gu) {
        const dim3 gs_grid((unsigned) ((L.n_ff + GU_ROWS - 1) / GU_ROWS), (unsigned) gy);
        iq_detail::dispatch_single_gu(L.gu_type, gs_grid, s, grp_ptr, grp_start, n_groups, ent_tok, X,
                         L.n_embd, L.n_ff, 0, L.gu_row, L.tail_off, 0, gate);
        iq_detail::dispatch_single_gu(L.eff_up_type(), gs_grid, s, grp_ptr, grp_start, n_groups, ent_tok, X,
                         L.n_embd, L.n_ff, L.up_off, L.eff_up_row(), L.tail_off, 1, up);
    } else {
#if SLENDER_EXP_LAYOUTS
    const bool lds_gu = !nib_layout(L) && (em0 == 5 || em0 == 6 || em0 == 7 || em0 == 8) && ((kExpLds16 && L.gu_type == 16) || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23);
    if (lds_gu) {
        const dim3 gl((unsigned) ((2 * L.n_ff + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 16: if (em0 >= 7) native_gu_lds_kernel<16, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<16, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<16, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 18: if (em0 >= 7) native_gu_lds_kernel<18, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<18, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<18, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 21: if (em0 >= 7) native_gu_lds_kernel<21, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<21, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<21, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 23: if (em0 >= 7) native_gu_lds_kernel<23, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<23, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            default: if (em0 >= 7) native_gu_lds_kernel<22, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<22, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<22, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        }
    } else {
    const int em = em0 >= 5 ? kExpFallback : em0;
    const dim3 ggu_amd((unsigned) ((2 * L.n_ff + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define SLENDER_GU_AMD(T) \
    case T: if (em == 1) native_gu_amd_kernel<T, 1><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else if (em == 4) native_gu_amd_kernel<T, 4><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else native_gu_amd_kernel<T, 2><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    // the AMD layouts cover the IQ packs' gate/up types; Unsloth's Q4_K / Q5_K take the CUDA layout below
    const bool amd_gu = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 ||
                        L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42;
    if ((em == 1 || em == 2 || em == 4) && amd_gu && !nib_layout(L)) {
        switch (L.gu_type) {
            SLENDER_GU_AMD(16) SLENDER_GU_AMD(17) SLENDER_GU_AMD(18) SLENDER_GU_AMD(21) SLENDER_GU_AMD(22) SLENDER_GU_AMD(23)
            SLENDER_GU_AMD(29) SLENDER_GU_AMD(42)
        }
    } else
#undef SLENDER_GU_AMD
#endif
#if SLENDER_EXPERT_NIBBLE_BUILT
    if (nib_layout(L))   // SLENDER_EXPERT_NIBBLE: a converted layer's VRAM slots, native_gu_multi_kernel's grid and bits
        iq_detail::dispatch_gu_nib(L, dim3((unsigned) (slender::core::nibble::kRows / 16), (unsigned) gy), s, grp_ptr, grp_start,
                      n_groups, ent_tok, X, gate, up);
    else
#endif
    if (!iq_detail::dispatch_expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up))   // SLENDER_EXPDEC=1
    iq_detail::dispatch_gu(L.gu_type, ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
#if SLENDER_EXP_LAYOUTS
    }
#endif
    }
    check("native_expert_grouped/gu");
#if defined(SLENDER_HAVE_LORA)
    if (has_lora_gu) {
        if (moe_lora->gate != nullptr)
            lora_moe_grouped_add(x_f32, /*x_by_tok=*/true, ent_tok, ent_dst, grp_start, n_groups, ent_ids,
                                 (int) cap_groups, *moe_lora->gate, gate, (int) L.n_ff, stream);
        if (moe_lora->up != nullptr)
            lora_moe_grouped_add(x_f32, /*x_by_tok=*/true, ent_tok, ent_dst, grp_start, n_groups, ent_ids,
                                 (int) cap_groups, *moe_lora->up, up, (int) L.n_ff, stream);
    }
#endif
    if (g_exp_phase == 3) return;   // the bench: gate/up only
    const long long nh = (long long) cap_entries * L.n_ff;
#if defined(SLENDER_HIP_GFX906)
    // gfx906: the separate SwiGLU and q8_1 passes stay the default (the A/B baseline); the RDNA one-pass
    // kernel (bitwise the same) with SLENDER_HIP_SWIGLU_FUSED=1
    static const bool sw_fused = env_on("SLENDER_HIP_SWIGLU_FUSED");
    const bool sw_v1 = v1 || !sw_fused || has_lora;
#else
    const bool sw_v1 = v1 || has_lora;
#endif
    // APR: Hadamard-folded down weights take the rotated h, so h exists as floats first (the separate passes)
    if (sw_v1 || L.had_block > 0) {
        if (L.act == 1) geglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        else swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        if (L.had_block > 0) {   // APR: the down weights are Hadamard-folded, so is their input
            if (has_lora_down) {
                // Keep unrotated FP32 `h` intact for down LoRA; rotate into dead `gate` buffer for quantization.
                hadamard_rows(h, gate, cap_entries, L.n_ff, L.had_block, L.d_signs, s);
                iq_detail::launch_quantize_q8_1_raw(gate, hq, nh, s);
            } else {
                hadamard_rows(h, h, cap_entries, L.n_ff, L.had_block, L.d_signs, s);
                iq_detail::launch_quantize_q8_1_raw(h, hq, nh, s);
            }
        } else {
            iq_detail::launch_quantize_q8_1_raw(h, hq, nh, s);
        }
    } else if (L.act == 1) {
        geglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                               (int) L.n_ff, hq);
    } else {
        launch_pdl(swiglu_q8_1_entries_kernel, dim3((unsigned) ((nh + 255) / 256)), dim3(256), 0, s,
                   gate, up, grp_start, n_groups, (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const bool tq_sub8 = (L.d_type == 144 || L.d_type == 146) && !g_old_kernels && !g_no_sub16_gu && L.n_ff == 640 && (tq_stage_on() || tq_sub8_on());   // the trellis down rows as 8-lane rows
    const bool sub16_d512 = !g_old_kernels && !g_no_sub16_gu && L.n_ff == 512 &&
                            d_sub16_512_ok(L.d_type) && d_split(L.d_type);
    const int d_rows = sub16_d512 ? 16 :
                       ((!g_old_kernels && !g_no_sub16_gu && L.n_ff == 640) ? (L.d_type == 20 || L.d_type == 40 || tq_sub8 ? 32 : (L.d_type == 42 ? 16 : 8)) : 8);
    const int tq_ch = tq_sub8 ? tq_row_chunks() : 1;   // the staged trellis down kernel takes this many 32-row chunks a block
    const dim3 gd((unsigned) (((L.n_embd + d_rows - 1) / d_rows + tq_ch - 1) / tq_ch), (unsigned) gy);
    auto finish_down_lora = [&]() {
#if defined(SLENDER_HAVE_LORA)
        if (has_lora_down) {
            lora_moe_grouped_add(h, /*x_by_tok=*/false, ent_tok, ent_dst, grp_start, n_groups, ent_ids,
                                 (int) cap_groups, *moe_lora->down, out, (int) L.n_embd, stream);
        }
#endif
    };
#if defined(SLENDER_USE_HIP)
    if (hip_native_moe_enabled() && !v1) {
        if (hip_moe_down_kq(L, grp_ptr, grp_start, n_groups, ent_dst, cap_groups, cap_entries, gy, hq, out, s)) {
            check("native_expert_grouped/hip_down");
            finish_down_lora();
            return;
        }
    }
#endif
#if SLENDER_DOWN_WS_BUILT
    if (down_ws_on(L)) {   // SLENDER_DOWN_WS=1 (cc 6.0): the staged down rows, bitwise native_down_multi_kernel's
        launch_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        check("native_expert_grouped/down ws");
        finish_down_lora();
        return;
    }
#endif
#if SLENDER_EXP_LAYOUTS
    const int em0d = sm75_down_em(em0, cap_groups);
    int dev_d = 0;
    cudaGetDevice(&dev_d);
    // gfx1151: the LDS down kernel is slower than the CUDA layout for IQ4_NL (86 vs 63 us, 24 groups) and faster for Q2_0 (-18%)
    const bool lds_down_ok = L.n_ff <= 4096 &&
                             (L.d_type == 2 || L.d_type == 3 || L.d_type == 6 || L.d_type == 7 ||
                              L.d_type == 8 || L.d_type == 10 || L.d_type == 11 || L.d_type == 12 || L.d_type == 13 ||
#ifdef SLENDER_Q6K_EXPERTS
                              L.d_type == 14 ||
#endif
                              L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 21 ||
                              L.d_type == 22 || L.d_type == 23 || L.d_type == 39 ||
                              L.d_type == 42 || L.d_type == 40 || (L.d_type == 20 && !gfx1151_exp8(dev_d)));
    if ((em0d == 7 || em0d == 8) && lds_down_ok) {
        const dim3 gl((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const bool lnt1 = !w64_tc_hot_dn && (cap_entries <= cap_groups);
        const bool lnt8 = !lnt1 && !w64_tc_hot_dn && (L.n_ff <= 2560) && (cap_entries > LDS_NT) && (cap_groups <= LDS_NT || cap_entries > 32);
        const size_t sh = (size_t) (lnt1 ? 1 : (lnt8 ? LDS_NT_WIDE : LDS_NT)) * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
        const bool nt512 = !lnt1 && gu_nt512() && L.n_embd == 2048 && (L.d_type == 8 || L.d_type == 12 || L.d_type == 13 || L.d_type == 23
#ifdef SLENDER_Q6K_EXPERTS
                                                              || L.d_type == 14
#endif
                                                              );   // K-quant / Q8_0 / IQ4_XS down of Qwen4's width: 16 warps a block (SLENDER_GU_NT512=1)
#if !defined(__HIPCC__) && (SLENDER_VERIFY_MAX_T > 8)
        if (w64_tc_hot_dn) {
            switch (L.d_type) {
                case 12: launch_pdl(native_down_lds_kernel<12, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
                case 13: launch_pdl(native_down_lds_kernel<13, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#ifdef SLENDER_Q6K_EXPERTS
                case 14: launch_pdl(native_down_lds_kernel<14, 512, LDS_NT, true>, gl, dim3(512), sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
#endif
                default: break;
            }
        } else
#endif
        if (lnt1)      launch_down_lds_lnt<1>(L, gl, sh, false, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        else if (lnt8) launch_down_lds_lnt<LDS_NT_WIDE>(L, gl, sh, nt512, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        else           launch_down_lds_lnt<LDS_NT>(L, gl, sh, nt512, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        check("native_expert_grouped/down");
        finish_down_lora();
        return;
    }
    const int em = em0d >= 5 ? kExpFallback : em0d;
    const dim3 gd_amd((unsigned) ((L.n_embd + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define SLENDER_D_AMD(T) \
    case T: if (em == 1) native_down_amd_kernel<T, 1><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else if (em == 4) native_down_amd_kernel<T, 4><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else native_down_amd_kernel<T, 2><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    // the AMD layouts cover the IQ packs' down types; the others (Unsloth's Q4_K / Q5_K / Q5_1 / Q8_0) take the
    // CUDA layout below
    if ((em == 1 || em == 2 || em == 4) && (L.d_type == 20 || L.d_type == 23 || L.d_type == 42)) {
        switch (L.d_type) {
            SLENDER_D_AMD(20) SLENDER_D_AMD(23) SLENDER_D_AMD(42)
        }
    } else
#undef SLENDER_D_AMD
#endif
    if (!iq_detail::dispatch_expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out))   // SLENDER_EXPDEC=1
    switch (L.d_type) {
#define SLENDER_DOWN(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        SLENDER_D_FMTS(SLENDER_DOWN)
#undef SLENDER_DOWN
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
    finish_down_lora();
}

namespace {

constexpr int kMixedMaxTiers = 4;

__global__ void __launch_bounds__(32)
partition_grouped_by_tier_kernel(int n_tiers, const uint8_t* __restrict__ expert_tier,
                                 const int32_t* __restrict__ ent_ids,
                                 const unsigned long long* __restrict__ grp_ptr,
                                 const int32_t* __restrict__ grp_start,
                                 const int32_t* __restrict__ n_groups,
                                 const int32_t* __restrict__ ent_dst,
                                 const int32_t* __restrict__ ent_tok,
                                 int64_t cap_groups, int64_t cap_entries,
                                 unsigned long long* __restrict__ b_ptr,
                                 int32_t* __restrict__ b_start,
                                 int32_t* __restrict__ b_n,
                                 int32_t* __restrict__ b_dst,
                                 int32_t* __restrict__ b_tok) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int g0 = 0, g1 = 0, g2 = 0, g3 = 0;
    int ec0 = 0, ec1 = 0, ec2 = 0, ec3 = 0;
    const int ng = *n_groups;
    const int nt = n_tiers < kMixedMaxTiers ? n_tiers : kMixedMaxTiers;
    const size_t cg = (size_t) cap_groups;
    const size_t cs = (size_t) (cap_groups + 1);
    const size_t ce = (size_t) cap_entries;
    for (int g = 0; g < ng; ++g) {
        const int e0 = grp_start[g];
        const int e1 = grp_start[g + 1];
        if (e1 <= e0) continue;
        const int32_t d0 = ent_dst[e0];
        const int32_t eid = ent_ids[d0];
        int t = (int) expert_tier[eid];
        if (t < 0 || t >= nt) t = 0;
        int bg = 0, be0 = 0;
        if (t == 0) { bg = g0++; be0 = ec0; ec0 += (e1 - e0); }
        else if (t == 1) { bg = g1++; be0 = ec1; ec1 += (e1 - e0); }
        else if (t == 2) { bg = g2++; be0 = ec2; ec2 += (e1 - e0); }
        else { bg = g3++; be0 = ec3; ec3 += (e1 - e0); }
        const size_t ts = (size_t) t;
        b_ptr[ts * cg + (size_t) bg] = grp_ptr[g];
        b_start[ts * cs + (size_t) bg] = be0;
        for (int e = e0; e < e1; ++e) {
            const size_t be = ts * ce + (size_t) (be0 + (e - e0));
            b_dst[be] = ent_dst[e];
            b_tok[be] = ent_tok[e];
        }
    }
    b_start[0 * cs + (size_t) g0] = ec0;
    b_n[0] = g0;
    if (nt > 1) {
        b_start[1 * cs + (size_t) g1] = ec1;
        b_n[1] = g1;
    }
    if (nt > 2) {
        b_start[2 * cs + (size_t) g2] = ec2;
        b_n[2] = g2;
    }
    if (nt > 3) {
        b_start[3 * cs + (size_t) g3] = ec3;
        b_n[3] = g3;
    }
}

inline size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

}  // namespace

size_t native_expert_mixed_bucket_bytes(int64_t cap_groups, int64_t cap_entries) {
    if (cap_groups <= 0 || cap_entries <= 0) return 0;
    const size_t bn_b = align256((size_t) kMixedMaxTiers * sizeof(int32_t));
    const size_t bp_b = align256((size_t) kMixedMaxTiers * (size_t) cap_groups * sizeof(unsigned long long));
    const size_t bs_b = align256((size_t) kMixedMaxTiers * (size_t) (cap_groups + 1) * sizeof(int32_t));
    const size_t bd_b = align256((size_t) kMixedMaxTiers * (size_t) cap_entries * sizeof(int32_t));
    const size_t bt_b = align256((size_t) kMixedMaxTiers * (size_t) cap_entries * sizeof(int32_t));
    return bn_b + bp_b + bs_b + bd_b + bt_b;
}

void native_expert_grouped_mixed(const NativeExpertLayout* tiers, int n_tiers,
                                 const uint8_t* expert_tier, const int32_t* ent_ids,
                                 const unsigned long long* grp_ptr, const int32_t* grp_start,
                                 const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                 int64_t cap_groups, int64_t cap_entries,
                                 const void* x_q8_1, void* scratch, void* bucket_scratch, float* out, void* stream,
                                 int64_t grid_groups, const float* x_f32
#if defined(SLENDER_HAVE_LORA)
                                 , const slender::core::MoeExpertLora* moe_lora
#endif
) {
    if (tiers == nullptr || n_tiers <= 0 || cap_groups <= 0 || cap_entries <= 0) return;
    const int nt = n_tiers < kMixedMaxTiers ? n_tiers : kMixedMaxTiers;
    // Single-launch polymorphic EXL3 path: every EXL3 blob carries its own 64-byte Exl3ExpertHeader
    // (bpw_x2[0..2], cb_id, offsets), so all-EXL3 mixed-tier layers bypass tier partitioning completely.
    bool all_exl3 = (nt > 0);
    int bpw_g_u = 0, bpw_u_u = 0, bpw_d_u = 0;
    for (int t = 0; t < nt && all_exl3; ++t) {
        if (!is_exl3_type(tiers[t].gu_type) ||
            !is_exl3_type(tiers[t].eff_up_type()) ||
            !is_exl3_type(tiers[t].d_type) ||
            tiers[t].n_embd != tiers[0].n_embd ||
            tiers[t].n_ff != tiers[0].n_ff ||
            tiers[t].act != tiers[0].act) {
            all_exl3 = false;
            break;
        }
        const int bg = exl3_bpw_x2(tiers[t].gu_type);
        const int bu = exl3_bpw_x2(tiers[t].eff_up_type());
        const int bd = exl3_bpw_x2(tiers[t].d_type);
        if (t == 0) {
            bpw_g_u = bg; bpw_u_u = bu; bpw_d_u = bd;
        } else {
            if (bg != bpw_g_u) bpw_g_u = 0;
            if (bu != bpw_u_u) bpw_u_u = 0;
            if (bd != bpw_d_u) bpw_d_u = 0;
        }
    }
    if (all_exl3) {
        slender::dispatch::kernel(slender::dispatch::kExpert, 0, tiers[0].gu_type, (int) tiers[0].n_embd,
                                 (int) tiers[0].n_ff, tiers[0].d_type);
        exl3_expert_grouped_mixed(
            tiers[0].n_embd, tiers[0].n_ff, tiers[0].act,
            bpw_g_u, bpw_u_u, bpw_d_u,
            grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
            cap_groups, cap_entries, x_f32, scratch, out, stream, grid_groups);
#if defined(SLENDER_HAVE_LORA)
        if (moe_lora != nullptr && moe_lora->down != nullptr && ent_ids != nullptr) {
            lora_moe_grouped_add(static_cast<const float*>(scratch), /*x_by_tok=*/false, ent_tok, ent_dst,
                                 grp_start, n_groups, ent_ids, (int) cap_groups, *moe_lora->down, out,
                                 (int) tiers[0].n_embd, stream);
        }
#endif
        return;
    }
    if (n_tiers <= 1 || expert_tier == nullptr || ent_ids == nullptr || bucket_scratch == nullptr) {
        native_expert_grouped(tiers[0], grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries,
                              x_q8_1, scratch, out, stream, grid_groups, x_f32
#if defined(SLENDER_HAVE_LORA)
                              , ent_ids, moe_lora
#endif
        );
        return;
    }
    uint8_t* base = static_cast<uint8_t*>(bucket_scratch);
    const size_t bn_b = align256((size_t) kMixedMaxTiers * sizeof(int32_t));
    const size_t bp_b = align256((size_t) kMixedMaxTiers * (size_t) cap_groups * sizeof(unsigned long long));
    const size_t bs_b = align256((size_t) kMixedMaxTiers * (size_t) (cap_groups + 1) * sizeof(int32_t));
    const size_t bd_b = align256((size_t) kMixedMaxTiers * (size_t) cap_entries * sizeof(int32_t));
    int32_t* b_n = reinterpret_cast<int32_t*>(base);
    unsigned long long* b_ptr = reinterpret_cast<unsigned long long*>(base + bn_b);
    int32_t* b_start = reinterpret_cast<int32_t*>(base + bn_b + bp_b);
    int32_t* b_dst = reinterpret_cast<int32_t*>(base + bn_b + bp_b + bs_b);
    int32_t* b_tok = reinterpret_cast<int32_t*>(base + bn_b + bp_b + bs_b + bd_b);
    cudaStream_t s = (cudaStream_t) stream;
    partition_grouped_by_tier_kernel<<<1, 1, 0, s>>>(
        nt, expert_tier, ent_ids, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
        cap_groups, cap_entries, b_ptr, b_start, b_n, b_dst, b_tok);
    check("native_expert_grouped_mixed/partition");
    for (int t = 0; t < nt; ++t) {
        native_expert_grouped(
            tiers[t],
            b_ptr + (size_t) t * (size_t) cap_groups,
            b_start + (size_t) t * (size_t) (cap_groups + 1),
            b_n + t,
            b_dst + (size_t) t * (size_t) cap_entries,
            b_tok + (size_t) t * (size_t) cap_entries,
            cap_groups, cap_entries, x_q8_1, scratch, out, stream, grid_groups, x_f32
#if defined(SLENDER_HAVE_LORA)
            , ent_ids, moe_lora
#endif
        );
    }
}

}  // namespace slender::kernels

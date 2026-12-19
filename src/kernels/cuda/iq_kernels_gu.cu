// src/kernels/cuda/iq_kernels_gu.cu - grouped gate/up, fused GU+SwiGLU, EXPDEC, and 4-bit nibble slot TU.
#include "iq_kernels_common.cuh"

namespace slender::kernels {
namespace {
// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).
template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + off;
        // NVFP4: the expert's global scales from the blob's tail; s_down goes on the down output (native_down_kernel):
        // folded into up it left the hidden near 1e-5, whose q8_1 block scale is an FP16 subnormal
        float scale = 1.0f;
        if (L.tail_off) {
            const float* tail = (const float*) (blob + L.tail_off);
            scale = is_up ? tail[1] : tail[0];
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s * scale;
        }
    }
}

// Single-projection (gate-only or up-only) grouped kernel for layers where gate_type != up_type
// (e.g. llama.cpp Q4_K_M / Q5_K_M / Q6_K / IQ3_M). Uses the exact same row_dot<TG> arithmetic as native_gu_kernel.
template<int TG>
__global__ void __launch_bounds__(256) native_single_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_tok,
                                                               const block_q8_1* __restrict__ xq,
                                                               int64_t n_embd, int64_t n_ff, size_t base_off,
                                                               size_t row_bytes, size_t tail_off, int tail_idx,
                                                               float* __restrict__ dst) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * GU_ROWS + warp;
    if (r >= n_ff) return;
    const size_t off = base_off + (size_t) r * row_bytes;
    const int nb = (int) (n_embd / Fmt<TG>::qk), xb = (int) (n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint8_t* wr = blob + off;
        float scale = 1.0f;
        if (tail_off) {
            const float* tail = (const float*) (blob + tail_off);
            scale = tail[tail_idx];
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; ++e) {
            const float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) dst[(size_t) e * n_ff + r] = s * scale;
        }
    }
}

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>, bool SUB16 = true>
__global__ void __launch_bounds__(256) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    SLENDER_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    if constexpr (SUB16 && (TG == 144 || TG == 145)) {
        if (nb * Fmt<TG>::ipb == 160) {   // the trellis rows (tq_sub8_on): 160 dots at n_embd 2560, 8 lanes a row
            const int subwarp = threadIdx.x >> 3, t = threadIdx.x & 7;
            const int row = blockIdx.x * 32 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const float sc = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_160_sub8<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_160_sub8<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick2(s2, t) * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_160_sub8<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick3(s3, t) * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_160_sub8<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick4(s4, t) * sc;
                    }
                }
            }
            return;
        }
    } else if constexpr (SUB16) {
        if (xb == 80 && nb * Fmt<TG>::ipb == 80) {   // row_dot_80_sub16 covers exactly 80 dots (not the 128-value TQ blocks)
            const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
            const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
            if (row >= 2 * L.n_ff) return;
            const bool is_up = row >= L.n_ff;
            const int r = is_up ? row - (int) L.n_ff : row;
            const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
            float* dst = is_up ? up : gate;
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
                const float sc = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    if (n == 1) {
                        const int off1[1] = { ent_tok[e] * 80 };
                        float s1[1];
                        row_dot_80_sub16<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, t, s1, s_grid);
                        if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                    } else if (n == 2) {
                        const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                        float s2[2];
                        row_dot_80_sub16<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, t, s2, s_grid);
                        if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick2(s2, t) * sc;
                    } else if (n == 3) {
                        const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                        float s3[3];
                        row_dot_80_sub16<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, t, s3, s_grid);
                        if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick3(s3, t) * sc;
                    } else {
                        const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                        float s4[4];
                        row_dot_80_sub16<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, t, s4, s_grid);
                        if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick4(s4, t) * sc;
                    }
                }
            }
            return;
        }
        if constexpr (kGuSub16_2048<TG>) {
            if (xb == 64) {   // n_embd == 2048: 16-lane rows (16 per block) with staged q8_1 activations
                constexpr int K_2048 = (2048 / Fmt<TG>::qk) * Fmt<TG>::ipb;
                SLENDER_SHARED_ALIGN16_U32(s_x_buf, GRP_NC * 64 * 9);
                const block_q8_1* s_x = reinterpret_cast<const block_q8_1*>(s_x_buf);
                const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
                const int row = blockIdx.x * 16 + subwarp;            // 0 .. 2*n_ff
                const bool valid_r = (row < 2 * L.n_ff);
                const int row_c = valid_r ? row : 0;
                const bool is_up = row_c >= L.n_ff;
                const int r = is_up ? row_c - (int) L.n_ff : row_c;
                const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
                float* dst = is_up ? up : gate;
                for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                    const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                    const float sc = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                    const int e0 = grp_start[g], e1 = grp_start[g + 1];
                    for (int e = e0; e < e1; e += GRP_NC) {
                        const int n = min(GRP_NC, e1 - e);
                        if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
                        for (int c = 0; c < n; ++c) {
                            const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + c] * 64);
                            uint32_t* sdst = s_x_buf + c * (64 * 9);
                            sdst[threadIdx.x] = src[threadIdx.x];
                            sdst[256 + threadIdx.x] = src[256 + threadIdx.x];
                            if (threadIdx.x < 64) sdst[512 + threadIdx.x] = src[512 + threadIdx.x];
                        }
                        iq_sync_lds();
                        if (valid_r) {
                            if (n == 1) {
                                const int off1[1] = { 0 };
                                float s1[1];
                                row_dot_k_sub16<TG, K_2048, 1, true, STAGE_GRID>(wr, s_x, off1, 1, t, s1, s_grid);
                                if (t == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                            } else if (n == 2) {
                                const int off2[2] = { 0, 64 };
                                float s2[2];
                                row_dot_k_sub16<TG, K_2048, 2, true, STAGE_GRID>(wr, s_x, off2, 2, t, s2, s_grid);
                                if (t < 2) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick2(s2, t) * sc;
                            } else if (n == 3) {
                                const int off3[3] = { 0, 64, 128 };
                                float s3[3];
                                row_dot_k_sub16<TG, K_2048, 3, true, STAGE_GRID>(wr, s_x, off3, 3, t, s3, s_grid);
                                if (t < 3) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick3(s3, t) * sc;
                            } else {
                                const int off4[4] = { 0, 64, 128, 192 };
                                float s4[4];
                                row_dot_k_sub16<TG, K_2048, 4, true, STAGE_GRID>(wr, s_x, off4, 4, t, s4, s_grid);
                                if (t < 4) dst[(size_t) (e + t) * L.n_ff + r] = iq_pick4(s4, t) * sc;
                            }
                        }
                    }
                }
                return;
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // cc 6.0 trellis experts (staged codebook): a block takes the row chunks blockIdx.x, + gridDim.x, ... so the 4 KB
    // codebook staging above is paid once for several chunks (the launch shrinks the grid to match); every other
    // launch has one chunk per block and this is the single pass it always was
    constexpr bool kRowLoop = kTqType<TG> && STAGE_GRID;
    if constexpr (kRowLoop) {
        // cc 6.0 trellis gate/up: the group's entries (GRP_NC at a time) are copied once to shared memory by the block, and the
        // block's row chunks all apply them from there: the apply reads each entry's q8_1 block with five 4-byte loads per
        // lane, which from global memory is what an extra entry costs on this card.  The same words, the same operations
        // in the same order (row_dot_multi), so the same sums.
        if (xb <= 80) {
            __shared__ uint32_t s_x[GRP_NC * 80 * 9];
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(s_x);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* gp = (const uint8_t*) grp_ptr[g];
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    __syncthreads();
                    for (int i = 0; i < n; ++i) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + i] * xb);
                        for (int j = threadIdx.x; j < xb * 9; j += 256) s_x[i * xb * 9 + j] = src[j];
                    }
                    __syncthreads();
                    for (int rc = blockIdx.x; rc * GU_ROWS < 2 * L.n_ff; rc += gridDim.x) {
                        const int row = rc * GU_ROWS + warp;
                        if (row >= 2 * L.n_ff) continue;
                        const bool is_up = row >= L.n_ff;
                        const int r = is_up ? row - (int) L.n_ff : row;
                        const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
                        float* dst = is_up ? up : gate;
                        const uint8_t* wr = gp + w_off;
                        const float sc = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[is_up ? 1 : 0] : 1.0f;
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xs, off1, 1, nb, lane, s1, s_grid);
                            if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
                        } else if (n == 2) {
                            const int off2[2] = { 0, xb };
                            float s2[2];
                            row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xs, off2, 2, nb, lane, s2, s_grid);
                            if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick2(s2, lane) * sc;
                        } else if (n == 3) {
                            const int off3[3] = { 0, xb, 2 * xb };
                            float s3[3];
                            row_dot_multi<TG, 3, true, STAGE_GRID>(wr, xs, off3, 3, nb, lane, s3, s_grid);
                            if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick3(s3, lane) * sc;
                        } else {
                            const int off4[4] = { 0, xb, 2 * xb, 3 * xb };
                            float s4[4];
                            row_dot_multi<TG, 4, true, STAGE_GRID>(wr, xs, off4, 4, nb, lane, s4, s_grid);
                            if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick4(s4, lane) * sc;
                        }
                    }
                }
            }
            return;
        }
    }
    for (int rc = blockIdx.x; ; rc += gridDim.x) {
    const int row = rc * GU_ROWS + warp;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) break;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                // NVFP4: the expert's s_gate / s_up on the FP32 output, as native_gu_kernel (1 otherwise: exact)
                const float sc = L.tail_off ? ((const float*) (grp_ptr[g] + L.tail_off))[is_up ? 1 : 0] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0] * sc;
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick2(s2, lane) * sc;
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb };
                float s3[3];
                row_dot_multi<TG, 3, true, STAGE_GRID>(wr, xq, off3, 3, nb, lane, s3, s_grid);
                if (lane < 3) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick3(s3, lane) * sc;
            } else {
                const int off4[4] = { ent_tok[e] * xb, ent_tok[e + 1] * xb, ent_tok[e + 2] * xb, ent_tok[e + 3] * xb };
                float s4[4];
                row_dot_multi<TG, 4, true, STAGE_GRID>(wr, xq, off4, 4, nb, lane, s4, s_grid);
                if (lane < 4) dst[(size_t) (e + lane) * L.n_ff + r] = iq_pick4(s4, lane) * sc;
            }
        }
    }
    if constexpr (!kRowLoop) break;
    }
}

// ---------------------------------------------------------------- EXPDEC (SLENDER_EXPDEC=1): the group's activations
// in shared memory, R rows per lane
//
// native_gu_multi_kernel / native_down_multi_kernel decode each weight part once and apply it to every entry of the
// group, but the gate/up apply re-reads the entry's q8_1 block from global memory with 9 scattered 4-byte loads
// (36-byte blocks: a warp's load touches 32 sectors), so an entry costs about 60% of a whole expert (nsys, 2080 Ti,
// L02 at 131k: ~2.6 us per expert and ~1.6 us per entry and layer) although it reads nothing from DRAM.  Here a
// block stages its group's entries (ED_NC at a time, as the default) in shared memory laid out so that a call's
// words are two 16-byte loads (gate/up, Q2_0 down: the block's two halves in separate planes, conflict-free) or two
// 8-byte loads (IQ4_NL down), the fp16 block scale already a float; every lane computes R rows at once, so the
// activation words are loaded once per R rows; the IQ3_XXS / IQ3_S codebooks are staged too (IQ2_* already were),
// and a block takes `rb` rows (auto: the most that keep ~SLENDER_EXPDEC_MINBLK blocks in flight) instead of 16.
// Each (row, entry) sum is the default kernel's sum tree (row_dot_80_sub16 / row_dot_40_sub8 / row_dot_20_sub16: the
// same lane does the same calls in the same order with the same operations, `apply_u` = `apply` on the block's
// words), so the output is bitwise the same (expdec_bench checks it; docs/EXPERTDEC.md).
#ifndef SLENDER_EXPDEC_MINB
#define SLENDER_EXPDEC_MINB 4   // gate/up __launch_bounds__ min blocks per SM by default (SLENDER_EXPDEC_MINB at runtime): 4 = up to 64
                               // registers, as the default kernels (bench: equal on the 2080 Ti, 0.87-0.95 on the 3060); 2 = up to 128
#endif
constexpr int ED_NC = GRP_NC;   // entries staged at once
constexpr int ED_XB = 80;       // q8_1 blocks of a gate/up row (n_embd 2560)
constexpr int ED_HB = 20;       // q8_1 blocks of a down row (n_ff 640)

// the codebook of a gate/up format in shared memory: words, and the copy (every thread of the block; sync after)
template<int TG> struct EdGrid;
template<> struct EdGrid<16> { static constexpr int words = 512;
    __device__ static void copy(uint32_t* s, int tid) { const uint2* src = (const uint2*) iq2xxs_grid; uint2* dst = (uint2*) s; for (int i = tid; i < 256; i += 256) dst[i] = src[i]; } };
template<> struct EdGrid<17> { static constexpr int words = 1024;
    __device__ static void copy(uint32_t* s, int tid) { const uint2* src = (const uint2*) iq2xs_grid; uint2* dst = (uint2*) s; for (int i = tid; i < 512; i += 256) dst[i] = src[i]; } };
template<> struct EdGrid<22> { static constexpr int words = 2048;
    __device__ static void copy(uint32_t* s, int tid) { const uint2* src = (const uint2*) iq2s_grid; uint2* dst = (uint2*) s; for (int i = tid; i < 1024; i += 256) dst[i] = src[i]; } };
// (IQ3_XXS / IQ3_S: the codebook and, behind it, the sign-mask tables Split<TG>::load<true> reads - stage_iq_grid's layout)
template<> struct EdGrid<18> { static constexpr int words = 512;
    __device__ static void copy(uint32_t* s, int tid) {
        for (int i = tid; i < 256; i += 256) s[i] = iq3xxs_grid[i];
        stage_iq3xxs_masks(s, tid, 256);
    } };
template<> struct EdGrid<21> { static constexpr int words = 1024;
    __device__ static void copy(uint32_t* s, int tid) {
        for (int i = tid; i < 512; i += 256) s[i] = iq3s_grid[i];
        stage_iq3s_masks(s, tid, 256);
    } };

// One entry's q8_1 row (XB blocks of 36 bytes, 4-byte aligned) into shared memory as entry c: the 8 words of block k
// in planes (HALVES: s_u[(2 c + h) XB + k] = words 4h..4h+3, two 16-byte loads per call, conflict-free over 16
// consecutive k; else s_u[(c XB + k) 2 + h], the block's 32 bytes together, for the IQ4_NL pairs) and the fp16 scale
// as s_ds[c XB + k] = __low2float(ds), the value `apply` computes.  All 256 threads.
template<int XB, bool HALVES>
__device__ __forceinline__ void ed_stage_entry(int4* __restrict__ s_u, float* __restrict__ s_ds, int c,
                                               const block_q8_1* __restrict__ src, int tid) {
    static_assert(XB <= 128, "XB must fit in 128 thread-pairs");
    const int* w32 = (const int*) src;
    const int k = tid >> 1, h = tid & 1;
    if (k < XB) {
        const int* p = w32 + k * 9 + 1 + 4 * h;
        const int4 v = make_int4(p[0], p[1], p[2], p[3]);
        if constexpr (HALVES) s_u[(c * 2 + h) * XB + k] = v;
        else s_u[(c * XB + k) * 2 + h] = v;
    }
    if (tid < XB) {
        const int v = w32[tid * 9];
        const half2 h2 = *reinterpret_cast<const half2*>(&v);
        s_ds[c * XB + tid] = __low2float(h2);
    }
}
template<int XB>
__device__ __forceinline__ void ed_load_u(const int4* __restrict__ s_u, int c, int k, int (&u)[8]) {
    const int4 a = s_u[(c * 2 + 0) * XB + k], b = s_u[(c * 2 + 1) * XB + k];
    u[0] = a.x; u[1] = a.y; u[2] = a.z; u[3] = a.w;
    u[4] = b.x; u[5] = b.y; u[6] = b.z; u[7] = b.w;
}

// R gate/up rows against the NC staged entries, lane t of a 16-lane sub-warp: row_dot_80_sub16's tree (calls t,
// t+32, t+64 into s; t+16, t+48 into s16; s = __fadd_rn(s, s16); xor 8-4-2-1), every call's weight part decoded once
// per row and the entry's block loaded once per NC x R products.
template<int TG, int R, int NC>
__device__ __forceinline__ void ed_gu_rows(const uint8_t* const* wr, const int4* __restrict__ s_u,
                                           const float* __restrict__ s_ds, const uint32_t* __restrict__ s_grid, int t,
                                           float (&s)[R][NC]) {
    using F = Fmt<TG>;
    using S = Split<TG>;
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) { s[r][c] = 0.0f; s16[r][c] = 0.0f; }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int k = t + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = t + 16 + 32 * j;
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::template load<true>(wr[r], kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_XB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_XB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = __fadd_rn(s[r][c], s16[r][c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[r][c] += __shfl_xor_sync(0xffffffffu, s[r][c], o);
        }
}

// gate/up: 16 sub-warps of 16 lanes, R rows each = 16 R rows per pass, `rb` rows per block (a multiple of 16 R; 2 n_ff
// is one too, so a pass is whole or absent for the entire block).  Group stride as native_gu_multi_kernel.
template<int TG, int R, int MINB>
#if defined(__HIPCC__)
__global__ void __launch_bounds__(256, MINB * 2) expdec_gu_kernel(
#else
__global__ void __launch_bounds__(256, (R >= 2 ? 2 : (MINB > 2 ? 2 : MINB))) expdec_gu_kernel(
#endif
                                                                            const unsigned long long* __restrict__ grp_ptr,
                                                                            const int32_t* __restrict__ grp_start,
                                                                            const int32_t* __restrict__ n_groups,
                                                                            const int32_t* __restrict__ ent_tok,
                                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                            float* __restrict__ gate, float* __restrict__ up, int rb) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    __shared__ __align__(16) int4 s_u[ED_NC * 2 * ED_XB];
    __shared__ float s_ds[ED_NC * ED_XB];
    SLENDER_SHARED_ALIGN16_U32(s_grid_buf, EdGrid<TG>::words);
    const int tid = threadIdx.x;
    EdGrid<TG>::copy(s_grid_buf, tid);   // visible after the staging's iq_sync_lds
    const int sw = tid >> 4, t = tid & 15;
    const int nrow = 2 * (int) L.n_ff, n_ff = (int) L.n_ff;
    const int row_base = blockIdx.x * rb;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = min(ED_NC, e1 - e);
            if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_XB, true>(s_u, s_ds, c, xq + (size_t) ent_tok[e + c] * ED_XB, tid);
            iq_sync_lds();
            for (int p = 0; p * 16 * R < rb; ++p) {
                const int row0 = row_base + p * 16 * R + sw * R;
                if (row0 >= nrow) break;   // uniform over the block
                const bool is_up = row0 >= n_ff;
                const int r0 = is_up ? row0 - n_ff : row0;
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (is_up ? L.up_off : 0) + (size_t) (r0 + r) * L.gu_row;
                float* dst = is_up ? up : gate;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    ed_gu_rows<TG, R, NC>(wr, s_u, s_ds, s_grid_buf, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (t == c)
#pragma unroll
                            for (int r = 0; r < R; ++r) dst[(size_t) (e + c) * n_ff + r0 + r] = s[r][c];
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}

// R IQ4_NL down rows, lane t of an 8-lane sub-warp: row_dot_40_sub8's tree.  s_p: the block's 8 words together
// (ed_stage_entry<ED_HB, false>), read as the int2 pairs (iqs, iqs + 1) and (iqs + 4, iqs + 5).
template<int R, int NC>
__device__ __forceinline__ void ed_d20_rows(const uint8_t* const* wr, const int2* __restrict__ s_p,
                                            const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
    using F = Fmt<20>;
    using S = Split<20>;
    auto term = [&](int k, int r, int c, const typename S::W& w) -> float {
        const int kbx = k / F::ipb, par = k & 1;
        const int2 p0 = s_p[(c * ED_HB + kbx) * 4 + par], p1 = s_p[(c * ED_HB + kbx) * 4 + 2 + par];
        return S::apply_u(w, p0, p1, s_ds[c * ED_HB + kbx]);
    };
    auto loadw = [&](int k, typename S::W (&w)[R]) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
    };
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {   // k = t, t + 32
        const int k = t + 32 * j;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 16;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s16 = 0.0f;
                s16 += term(k, r, c, w[r]);
                s[r][c] = __fadd_rn(s[r][c], s16);
            }
    }
    float s8[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s8[r][c] = 0.0f;
    {
        const int k = t + 8;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) s8[r][c] += term(k, r, c, w[r]);
    }
    {
        const int k = t + 24;
        typename S::W w[R];
        loadw(k, w);
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float s24 = 0.0f;
                s24 += term(k, r, c, w[r]);
                s[r][c] = __fadd_rn(s[r][c], __fadd_rn(s8[r][c], s24));
            }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[r][c] += __shfl_xor_sync(0xffffffffu, s[r][c], o);
}

// R Q2_0 down rows, lane t of a 16-lane sub-warp: row_dot_20_sub16's tree (call t; call t + 16 for t < 4 into s16).
template<int R, int NC>
__device__ __forceinline__ void ed_d42_rows(const uint8_t* const* wr, const int4* __restrict__ s_u,
                                            const float* __restrict__ s_ds, int t, float (&s)[R][NC]) {
    using F = Fmt<42>;
    using S = Split<42>;
    {
        const int k = t, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) { s[r][c] = 0.0f; s[r][c] += S::apply_u(w[r], u, d8); }
        }
    }
    float s16[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[r][c] = 0.0f;
    if (t < 4) {
        const int k = t + 16, kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        typename S::W w[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w[r] = S::load(wr[r], kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int u[8];
            ed_load_u<ED_HB>(s_u, c, k, u);
            const float d8 = s_ds[c * ED_HB + k];
#pragma unroll
            for (int r = 0; r < R; ++r) s16[r][c] += S::apply_u(w[r], u, d8);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            s[r][c] = __fadd_rn(s[r][c], s16[r][c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[r][c] += __shfl_xor_sync(0xffffffffu, s[r][c], o);
        }
}

// down (IQ4_NL: 32 sub-warps of 8 lanes; Q2_0: 16 of 16), R rows per lane, `rb` rows per block (a multiple of the
// rows per pass; n_embd too).  The entries' h rows are contiguous in hq (entry e at e * ED_HB).
template<int TD, int R>
#if defined(__HIPCC__)
__global__ void __launch_bounds__(256, SLENDER_EXPDEC_MINB) expdec_down_kernel(const unsigned long long* __restrict__ grp_ptr,
#else
__global__ void __launch_bounds__(256, (R >= 2 ? 2 : SLENDER_EXPDEC_MINB)) expdec_down_kernel(const unsigned long long* __restrict__ grp_ptr,
#endif
                                                                              const int32_t* __restrict__ grp_start,
                                                                              const int32_t* __restrict__ n_groups,
                                                                              const int32_t* __restrict__ ent_dst,
                                                                              const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                              float* __restrict__ out, int rb) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    constexpr int LANES = TD == 20 ? 8 : 16;
    constexpr int RPP = (256 / LANES) * R;   // rows per pass
    __shared__ __align__(16) int4 s_u[ED_NC * 2 * ED_HB];
    __shared__ float s_ds[ED_NC * ED_HB];
    const int tid = threadIdx.x;
    const int sw = tid / LANES, t = tid % LANES;
    const int nrow = (int) L.n_embd;
    const int row_base = blockIdx.x * rb;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g] + L.down_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += ED_NC) {
            const int n = min(ED_NC, e1 - e);
            if (g > (int) blockIdx.y || e > e0) iq_sync_lds();
            for (int c = 0; c < n; ++c) ed_stage_entry<ED_HB, TD == 42>(s_u, s_ds, c, hq + (size_t) (e + c) * ED_HB, tid);
            iq_sync_lds();
            for (int p = 0; p * RPP < rb; ++p) {
                const int row0 = row_base + p * RPP + sw * R;
                if (row0 >= nrow) break;   // uniform over the block
                const uint8_t* wr[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wr[r] = blob + (size_t) (row0 + r) * L.d_row;
                auto run = [&](auto nc) {
                    constexpr int NC = decltype(nc)::value;
                    float s[R][NC];
                    if constexpr (TD == 20) ed_d20_rows<R, NC>(wr, (const int2*) s_u, s_ds, t, s);
                    else ed_d42_rows<R, NC>(wr, s_u, s_ds, t, s);
#pragma unroll
                    for (int c = 0; c < NC; ++c)
                        if (t == c) {
                            const size_t o = (size_t) ent_dst[e + c] * L.n_embd + row0;
#pragma unroll
                            for (int r = 0; r < R; ++r) out[o + r] = s[r][c];
                        }
                };
                switch (n) {
                    case 1: run(std::integral_constant<int, 1>{}); break;
                    case 2: run(std::integral_constant<int, 2>{}); break;
                    case 3: run(std::integral_constant<int, 3>{}); break;
                    default: run(std::integral_constant<int, 4>{}); break;
                }
            }
        }
    }
}


// 147-verify (SLENDER_GU_SWIGLU=1): native_gu_multi_kernel's 16-lane gate and up rows, SwiGLU and the q8_1 blocks in ONE
// launch.  A block owns 32 consecutive hidden columns r of a group: its 32 sub-warps each compute gate row r and up row
// r (the same row_dot_80_sub16 calls, entries GRP_NC at a time, the same NVFP4 tail scale), so the product
// h = silu(gate) * up is formed in the block and warp k quantizes entry k's 32 values with q8_1_store - the q8_1 block
// of those columns.  Every value is the separate kernels': the dots are the same calls, gate and up are the same floats
// (written to memory before), the product is rounded on its own as in swiglu_q8_1_entries_kernel, and q8_1_store is the
// same.  It saves the gate/up round trip through memory and one launch per layer.
template<int TG, bool STAGE_GRID>
__global__ void __launch_bounds__(512) native_gu_swiglu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_tok,
                                                               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                               block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    SLENDER_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 512);
    __shared__ float sh[GRP_NC][32];
    const int sw = threadIdx.x >> 4, t = threadIdx.x & 15, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 32 + sw;                       // the hidden column (gate row r, up row r)
    const size_t g_off = (size_t) r * L.gu_row, u_off = L.up_off + (size_t) r * L.gu_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float sg = L.tail_off ? ((const float*) (blob + L.tail_off))[0] : 1.0f;   // NVFP4: s_gate / s_up
        const float su = L.tail_off ? ((const float*) (blob + L.tail_off))[1] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            float gv[GRP_NC], uv[GRP_NC];
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * 80 };
                float a1[1], b1[1];
                row_dot2_80_sub16<TG, 1, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off1, 1, t, a1, b1, s_grid);
                gv[0] = a1[0]; uv[0] = b1[0];
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * 80, ent_tok[e + 1] * 80 };
                float a2[2], b2[2];
                row_dot2_80_sub16<TG, 2, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off2, 2, t, a2, b2, s_grid);
#pragma unroll
                for (int c = 0; c < 2; ++c) { gv[c] = a2[c]; uv[c] = b2[c]; }
            } else if (n == 3) {
                const int off3[3] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80 };
                float a3[3], b3[3];
                row_dot2_80_sub16<TG, 3, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off3, 3, t, a3, b3, s_grid);
#pragma unroll
                for (int c = 0; c < 3; ++c) { gv[c] = a3[c]; uv[c] = b3[c]; }
            } else {
                const int off4[4] = { ent_tok[e] * 80, ent_tok[e + 1] * 80, ent_tok[e + 2] * 80, ent_tok[e + 3] * 80 };
                float a4[4], b4[4];
                row_dot2_80_sub16<TG, 4, true, STAGE_GRID>(blob + g_off, blob + u_off, xq, off4, 4, t, a4, b4, s_grid);
#pragma unroll
                for (int c = 0; c < 4; ++c) { gv[c] = a4[c]; uv[c] = b4[c]; }
            }
            // sub-lane c holds entry c's sums (as the separate kernel's store): h of column r, entry c
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) {
                if (c < n && t == c) {
                    const float gg = gv[c] * sg, uu = uv[c] * su;
#if defined(__HIPCC__)
                    sh[c][sw] = (gg / (1.0f + __expf(-gg))) * uu;
#else
                    sh[c][sw] = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
                }
            }
            __syncthreads();
            if (warp < n) q8_1_store(sh[warp][lane], hq, (long long) (e + warp) * L.n_ff + (long long) blockIdx.x * 32 + lane);
            __syncthreads();
        }
    }
    pdl_trigger();
}

// Fused gate/up + SwiGLU + q8_1 for n_embd == 2048 (all kGuSub16_2048 formats: IQ*/Q2_0/NVFP4 K=64,
// Q2_K/Q3_K/Q4_K/Q5_K/Q5_0/Q5_1/IQ4_NL K=128, Q6_K/Q8_0 K=256): stages the optional IQ grid LUT (<= 8 KB) and the
// chunk's q8_1 activations (<= 9 KB) once per 64 rows (32 gate + 32 up), computes 32 16-lane row pairs with
// row_dot2_k_sub16, forms SwiGLU in sh[GRP_NC][32], and quantizes directly into hq.  Bitwise equal to
// native_gu_kernel + swiglu_q8_1_entries_kernel.
template<int TG, int K, bool STAGE_GRID = false>
__global__ void __launch_bounds__(512) native_gu_swiglu_2048_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_tok,
                                                                    const block_q8_1* __restrict__ xq,
                                                                    NativeExpertLayout L,
                                                                    block_q8_1* __restrict__ hq) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    SLENDER_SHARED_ALIGN16_U32(s_grid_buf, IqGridWords<TG, STAGE_GRID>::value);
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 512);
    SLENDER_SHARED_ALIGN16_U32(s_x_buf, GRP_NC * 64 * 9);
    const block_q8_1* s_x = reinterpret_cast<const block_q8_1*>(s_x_buf);
    __shared__ float sh[GRP_NC][32];
    const int sw = threadIdx.x >> 4, t = threadIdx.x & 15, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 32 + sw;                       // the hidden column (gate row r, up row r)
    const size_t g_off = (size_t) r * L.gu_row, u_off = L.up_off + (size_t) r * L.gu_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float sg = L.tail_off ? ((const float*) (blob + L.tail_off))[0] : 1.0f;
        const float su = L.tail_off ? ((const float*) (blob + L.tail_off))[1] : 1.0f;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            for (int c = 0; c < n; ++c) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[e + c] * 64);
                uint32_t* sdst = s_x_buf + c * (64 * 9);
                sdst[threadIdx.x] = src[threadIdx.x];
                if (threadIdx.x < 64) sdst[512 + threadIdx.x] = src[512 + threadIdx.x];
            }
            __syncthreads();
            float gv[GRP_NC], uv[GRP_NC];
            if (n == 1) {
                const int off1[1] = { 0 };
                float a1[1], b1[1];
                row_dot2_k_sub16<TG, K, 1, true, STAGE_GRID>(blob + g_off, blob + u_off, s_x, off1, 1, t, a1, b1, s_grid);
                gv[0] = a1[0]; uv[0] = b1[0];
            } else if (n == 2) {
                const int off2[2] = { 0, 64 };
                float a2[2], b2[2];
                row_dot2_k_sub16<TG, K, 2, true, STAGE_GRID>(blob + g_off, blob + u_off, s_x, off2, 2, t, a2, b2, s_grid);
#pragma unroll
                for (int c = 0; c < 2; ++c) { gv[c] = a2[c]; uv[c] = b2[c]; }
            } else if (n == 3) {
                const int off3[3] = { 0, 64, 128 };
                float a3[3], b3[3];
                row_dot2_k_sub16<TG, K, 3, true, STAGE_GRID>(blob + g_off, blob + u_off, s_x, off3, 3, t, a3, b3, s_grid);
#pragma unroll
                for (int c = 0; c < 3; ++c) { gv[c] = a3[c]; uv[c] = b3[c]; }
            } else {
                const int off4[4] = { 0, 64, 128, 192 };
                float a4[4], b4[4];
                row_dot2_k_sub16<TG, K, 4, true, STAGE_GRID>(blob + g_off, blob + u_off, s_x, off4, 4, t, a4, b4, s_grid);
#pragma unroll
                for (int c = 0; c < 4; ++c) { gv[c] = a4[c]; uv[c] = b4[c]; }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC; ++c) {
                if (c < n && t == c) {
                    const float gg = gv[c] * sg, uu = uv[c] * su;
#if defined(__HIPCC__)
                    sh[c][sw] = (gg / (1.0f + __expf(-gg))) * uu;
#else
                    sh[c][sw] = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
                }
            }
            __syncthreads();
            if (warp < n) q8_1_store(sh[warp][lane], hq, (long long) (e + warp) * L.n_ff + (long long) blockIdx.x * 32 + lane);
            __syncthreads();
        }
    }
    pdl_trigger();
}

// ---- EXPDEC launch: knobs, shapes, rows per block
int env_int_or(const char* name, int dflt) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' ? std::atoi(v) : dflt;
}
// read at first use (not at load), so a per-architecture default set at start (nv_defaults.hpp) is seen; native_expert_set_expdec overrides
int g_expdec = -1;
int expdec_mode() { if (g_expdec < 0) g_expdec = env_on("SLENDER_EXPDEC") ? 1 : 0; return g_expdec; }
int g_expdec_r = env_int_or("SLENDER_EXPDEC_R", 1);          // gate/up rows per lane: 1, 2 (bench: R=1 wins on the 2080 Ti)
int g_expdec_dr = env_int_or("SLENDER_EXPDEC_DR", 4);        // down rows per lane: 1, 2, 4 (Q2_0: R=4 wins on both cards)
int g_expdec_minb = env_int_or("SLENDER_EXPDEC_MINB", SLENDER_EXPDEC_MINB);   // gate/up __launch_bounds__ min blocks: 2 (<= 128 regs) or 4 (<= 64)
int g_expdec_d20 = env_int_or("SLENDER_EXPDEC_D20", 0);      // 1: EXPDEC also for the IQ4_NL down (bench: no gain, default kernel)
// 1: EXPDEC for the down too (Q2_0; IQ4_NL with _D20).  Default 0: in the engine (nsys of a 131k decode on a 2080 Ti) the Q2_0 down
// with EXPDEC was ~10% slower than the default kernel although the bench alone had it at 0.78.  Read at first use, so a per-architecture
// default set at start (arch_defaults.cpp: gfx12) is seen; native_expert_set_expdec_params overrides.
int g_expdec_down = -1;
int expdec_down_on() { if (g_expdec_down < 0) g_expdec_down = env_int_or("SLENDER_EXPDEC_DOWN", 0) != 0 ? 1 : 0; return g_expdec_down; }
int g_expdec_rb = env_int_or("SLENDER_EXPDEC_RB", 0);        // gate/up rows per block (0 = auto)
int g_expdec_drb = env_int_or("SLENDER_EXPDEC_DRB", 0);      // down rows per block (0 = auto)
int g_expdec_minblk = env_int_or("SLENDER_EXPDEC_MINBLK", 800);   // auto: the most rows per block that keep this many blocks
int expdec_r() { return g_expdec_r == 2 ? 2 : 1; }
int expdec_dr() { return g_expdec_dr == 1 || g_expdec_dr == 2 ? g_expdec_dr : 4; }

bool expdec_gu_ok(const NativeExpertLayout& L) {
    const bool fmt = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22;
    return fmt && L.n_embd == 32 * ED_XB && L.n_ff % 64 == 0 && L.n_ff > 0;
}
bool expdec_down_ok(const NativeExpertLayout& L) {
    return expdec_down_on() && ((L.d_type == 20 && g_expdec_d20) || L.d_type == 42) && L.n_ff == 32 * ED_HB && L.n_embd % 128 == 0 &&
           L.n_embd > 0;
}
// rows per block: `knob` rounded up to the rows per pass, or (0) doubled from one pass while ceil(nrow / rb) x
// cap_groups blocks stay >= g_expdec_minblk (cap_groups: the launch's group rows; every block row g >= n_groups returns)
int expdec_rows_per_block(int nrow, int rpp, int64_t cap_groups, int knob) {
    if (knob > 0) {
        int rb = (knob + rpp - 1) / rpp * rpp;
        return rb > nrow ? nrow : rb;
    }
    int rb = rpp;
    const int64_t cap = cap_groups > 0 ? cap_groups : 1;
    while (rb * 2 <= nrow && ((int64_t) ((nrow + 2 * rb - 1) / (2 * rb))) * cap >= g_expdec_minblk) rb *= 2;
    return rb;
}

template<int TG, int R, int MINB>
void expdec_gu_r(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    const int nrow = 2 * (int) L.n_ff;
    const int rb = expdec_rows_per_block(nrow, 16 * R, cap_groups, g_expdec_rb);
    const dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
    expdec_gu_kernel<TG, R, MINB><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up, rb);
}
template<int TG>
void expdec_gu_t(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                 float* gate, float* up) {
    const bool b4 = g_expdec_minb >= 4;
    if (expdec_r() == 2) {
        if (b4) expdec_gu_r<TG, 2, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 2, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (b4) expdec_gu_r<TG, 1, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else expdec_gu_r<TG, 1, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}
// One line on stderr per (role, format, taken or not), the first time SLENDER_EXPDEC=1 meets it: the proof in the
// engine's log that the EXPDEC kernels are the ones launched (or captured into the window's graph), with the
// choices in force.
void expdec_note(const NativeExpertLayout& L, bool gu, bool taken, cudaStream_t s, int64_t gy, int64_t cap_groups) {
    static bool seen[2][64][2] = {};
    const int ty = gu ? L.gu_type : L.d_type;
    if (ty < 0 || ty >= 64 || seen[gu ? 0 : 1][ty][taken ? 1 : 0]) return;
    seen[gu ? 0 : 1][ty][taken ? 1 : 0] = true;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    (void) cudaStreamIsCapturing(s, &cs);
    int dev = -1;
    (void) cudaGetDevice(&dev);
    if (!taken) {
        std::fprintf(stderr, "slender expdec: CUDA%d %s type %d (n_embd %lld, n_ff %lld) not covered: the default kernel runs\n", dev,
                     gu ? "gate/up" : "down", ty, (long long) L.n_embd, (long long) L.n_ff);
        return;
    }
    if (gu) {
        const int R = expdec_r(), rb = expdec_rows_per_block(2 * (int) L.n_ff, 16 * R, cap_groups, g_expdec_rb);
        std::fprintf(stderr, "slender expdec: CUDA%d gate/up type %d: expdec_gu_kernel R %d MINB %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, g_expdec_minb >= 4 ? 4 : 2, rb, (2 * (int) L.n_ff + rb - 1) / rb,
                     (long long) gy, (long long) cap_groups, cs != cudaStreamCaptureStatusNone ? ", captured into a graph" : "");
    } else {
        const int R = expdec_dr(), lanes = ty == 20 ? 8 : 16;
        const int rb = expdec_rows_per_block((int) L.n_embd, (256 / lanes) * R, cap_groups, g_expdec_drb);
        std::fprintf(stderr, "slender expdec: CUDA%d down type %d: expdec_down_kernel R %d, %d rows per block, grid %d x %lld "
                             "(cap %lld groups)%s\n", dev, ty, R, rb, ((int) L.n_embd + rb - 1) / rb, (long long) gy,
                     (long long) cap_groups, cs != cudaStreamCaptureStatusNone ? ", captured into a graph" : "");
    }
}

// false: EXPDEC is off or does not take this layout (the caller launches the default kernels)
bool expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
               const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, float* gate,
               float* up) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_gu_ok(L)) { expdec_note(L, true, false, s, gy, cap_groups); return false; }
    expdec_note(L, true, true, s, gy, cap_groups);
    switch (L.gu_type) {
        case 16: expdec_gu_t<16>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 17: expdec_gu_t<17>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 18: expdec_gu_t<18>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        case 21: expdec_gu_t<21>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        default: expdec_gu_t<22>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    }
    return true;
}
template<int TD, int R>
void expdec_down_r(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    constexpr int LANES = TD == 20 ? 8 : 16;
    const int nrow = (int) L.n_embd;
    const int rb = expdec_rows_per_block(nrow, (256 / LANES) * R, cap_groups, g_expdec_drb);
    const dim3 grid((unsigned) ((nrow + rb - 1) / rb), (unsigned) gy);
    expdec_down_kernel<TD, R><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, rb);
}
template<int TD>
void expdec_down_t(int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                   const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L, float* out) {
    switch (expdec_dr()) {
        case 1: expdec_down_r<TD, 1>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        case 2: expdec_down_r<TD, 2>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        default: expdec_down_r<TD, 4>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    }
}
bool expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, float* out) {
    if (!expdec_mode() || g_old_kernels) return false;
    if (!expdec_down_ok(L)) { expdec_note(L, false, false, s, gy, cap_groups); return false; }
    expdec_note(L, false, true, s, gy, cap_groups);
    if (L.d_type == 20) expdec_down_t<20>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else expdec_down_t<42>(gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    return true;
}

void launch_single_gu(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                      const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                      int64_t n_embd, int64_t n_ff, size_t base_off, size_t row_bytes, size_t tail_off, int tail_idx,
                      float* dst) {
    switch (ty) {
#define SLENDER_SGU(T) \
    case T: native_single_gu_kernel<T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, n_embd, n_ff, \
                                                            base_off, row_bytes, tail_off, tail_idx, dst); break;
        SLENDER_GU_FMTS(SLENDER_SGU)
#undef SLENDER_SGU
        default: std::fprintf(stderr, "native_expert_grouped: mixed gate/up type %d\n", ty); std::exit(1);
    }
}

template<int TG>
void launch_gu(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up) {
    // sub-16 rows: n_embd 2560 with 80 dots/row (row_dot_80_sub16), and n_embd 2048 for all kGuSub16_2048 formats (row_dot_k_sub16).
    const bool sub16_ok = (L.n_embd == 2560 && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 80) ||
                          (L.n_embd == 2048 && kGuSub16_2048<TG>);
    const bool no_sub16 = ::slender::kernels::g_no_sub16_gu || !sub16_ok;
    if constexpr (!kSplit<TG>) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels || split_off<TG>()) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if constexpr (kStageIqGrid<TG>) {
        if constexpr (TG == 144 || TG == 145) {   // tq_sub8_on: the 8-lane trellis rows, 32 rows a block
            if (tq_sub8_on() && (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == 160) {
                dim3 g8 = grid;
                g8.x = (unsigned) ((2 * L.n_ff + 31) / 32);
                native_gu_multi_kernel<TG, true, true><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
        }
        if (!g_stage_grid || ((TG == 18 || TG == 21) && !stage_tables_on()) || (kTqType<TG> && !tq_stage_on())) {
            if (no_sub16) native_gu_multi_kernel<TG, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else native_gu_multi_kernel<TG, false, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        dim3 sg = grid;
        if constexpr (kTqType<TG>) sg.x = (grid.x + tq_row_chunks() - 1) / tq_row_chunks();   // the staged codebook is paid once per chunks
        if (no_sub16) native_gu_multi_kernel<TG, true, false><<<sg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_kernel<TG, true, true><<<sg, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else {
        if (no_sub16) native_gu_multi_kernel<TG, false, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_kernel<TG, false, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
}

// 147-verify: SLENDER_GU_SWIGLU=1 runs gate/up, SwiGLU and the q8_1 blocks as native_gu_swiglu_kernel, where launch_gu would
// run native_gu_multi_kernel's 16-lane path (n_embd 2560, the split formats; and n_embd 2048 for Q4_K / Q5_K / IQ4_XS);
// bitwise the same hq.  Unset: on for n_embd 2048 on CUDA and on for n_embd 2560 on compute capability 12.0 (sm120_series.hpp),
// off elsewhere; SLENDER_GU_SWIGLU=0 turns it off.
bool gu_swiglu_on(int64_t n_embd = 0) {
    static const int env = [] { const char* v = std::getenv("SLENDER_GU_SWIGLU"); return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1; }();
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    (void) n_embd;
    return false;
#else
    if (n_embd == 2048) return true;
    static int per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = ok && slender::sm120_default(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
#endif
}
template<int TG>
bool launch_gu_swiglu(const NativeExpertLayout& L, int64_t gy, cudaStream_t s, const unsigned long long* grp_ptr,
                      const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                      block_q8_1* hq) {
    if constexpr (!kSplit<TG>) {
        return false;
    } else {
        if (g_old_kernels || split_off<TG>() || g_no_sub16_gu || L.had_block != 0 || L.n_ff % 32 != 0 || L.n_ff <= 0) return false;
        if constexpr (kGuSub16_2048<TG>) {
            if (L.n_embd == 2048) {
                constexpr int K_2048 = (2048 / Fmt<TG>::qk) * Fmt<TG>::ipb;
                const dim3 grid((unsigned) (L.n_ff / 32), (unsigned) gy);
                if constexpr (kStageIqGrid<TG>) {
                    const bool stage = g_stage_grid && !((TG == 18 || TG == 21) && !stage_tables_on());
                    if (stage) native_gu_swiglu_2048_kernel<TG, K_2048, true><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                    else native_gu_swiglu_2048_kernel<TG, K_2048, false><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                } else {
                    native_gu_swiglu_2048_kernel<TG, K_2048, false><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
                }
                return true;
            }
        }
        if (L.n_embd != 2560) return false;
        // the 16-lane rows assume 80 dots a row (as launch_gu): the 256-value K-quants and the APR trellis types (TQ2_T /
        // TQK6 gate/up: qk 128, ipb 8) have 160 at n_embd 2560 and take launch_gu's full-warp multi kernel.  Gyro-S (TQK6
        // gate/up) went through here on every 12.0 card from 147-verify on: half of each gate/up row, looping answers.
        if ((L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb != 80) return false;
        const dim3 grid((unsigned) (L.n_ff / 32), (unsigned) gy);
        bool stage = false;
        if constexpr (kStageIqGrid<TG>) stage = g_stage_grid && !((TG == 18 || TG == 21) && !stage_tables_on()) && !(kTqType<TG> && !tq_stage_on());
        if constexpr (kStageIqGrid<TG>) {
            if (stage) native_gu_swiglu_kernel<TG, true><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
            else native_gu_swiglu_kernel<TG, false><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        } else {
            native_gu_swiglu_kernel<TG, false><<<grid, 512, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        }
        return true;
    }
}

// ---------------------------------------------------------------- SLENDER_EXPERT_NIBBLE: gate/up on 4-bit slots
// (opt-in, default off; slender/core/expert_nibble.hpp has the slot layout and the item code).  A converted layer's
// VRAM slot holds each 32-weight item of a gate/up row as 16 bytes of 4-bit codes (one 16-byte load), its integer
// scale byte and the superblock's fp16 d bit for bit; the kernels below decode an item into the production
// Split<TG>::W (or IQ3_S's offset form) with 1-4 instructions per four weights instead of the codebook lookups, then
// run the production integer chain and float tail in the production lane / item / addition order (row_dot_80_sub16:
// k = t, t+32, t+64 into s, t+16, t+48 into s16, __fadd_rn, xor 8, 4, 2, 1), so every gate / up value is bit for bit
// native_gu_multi_kernel<TG, *, true>'s.  Two skeletons in the shape of native_gu_multi_kernel (grid (80, gy), 256
// threads, 16 lanes a row, a group's entries GRP_NC at a time, the group stride):
//   S  the entries' q8_1 blocks staged in shared memory, each item's code loaded and decoded where it is used, the
//      production apply on it (IQ3_S: v = 2u - 15 restored per byte - no sum of x)
//   P  the lane's five items' codes, scales and d loaded before the staging (in flight during it), the entries' qs
//      words staged as 16-byte rows and ds as a float, the production chain written out on the registers (IQ3_S:
//      sumi = 2 dot(u, x) - 15 sum(x) with sum(x) from the staged words: the same int32)
// Then the load-time transcoder, the GGUF rebuild (the start-up check and the prompt path's gather) and the slot hash.
// Built only with SLENDER_EXPERT_NIBBLE_BUILT (a CUDA build with SLENDER_EXPERIMENTAL_SM60); elsewhere a gu_nib layout
// stops in native_expert_grouped, and the switch is refused at start.
#if SLENDER_EXPERT_NIBBLE_BUILT
namespace nibk = slender::core::nibble;

__device__ __forceinline__ uint32_t nib_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));   // the sign-replicate modes too
    return r;
}

// One item's code -> the production W (what Split<TG>::load gives for the same GGUF item, byte for byte).
template<int TG> struct NibLoad;
template<> struct NibLoad<22> {   // IQ2_S: the nibble is the PRMT selector into {8,25,43,0} {-8,-25,-43,0}
    using W = Split<22>::W;
    __device__ static W load(uint4 q, uint32_t sc, __half d) {
        constexpr uint32_t T0 = 0x002B1908u, T1 = 0x00D5E7F8u;
        W r;
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            r.g[2 * m + 0] = (int) nib_prmt(T0, T1, qw[m]);
            r.g[2 * m + 1] = (int) nib_prmt(T0, T1, qw[m] >> 16);
        }
        r.ls0 = sc & 0x0F;
        r.ls1 = sc >> 4;
        r.dw = __half2float(d);
        return r;
    }
};
template<> struct NibLoad<18> {   // IQ3_XXS: magnitude PRMT into {4..62}, sign-replicated byte masks, (g ^ m) + (m & 1s)
    using W = Split<18>::W;
    __device__ static W load(uint4 q, uint32_t sc, __half d) {
        constexpr uint32_t T0 = 0x1C140C04u, T1 = 0x3E342C24u;   // {4,12,20,28} {36,44,52,62}
        W r;
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t w = qw[m], ms = w & 0x77777777u, a = w << 4;
            const uint32_t m0 = nib_prmt(a, w, 0xD9C8u), m1 = nib_prmt(a, w, 0xFBEAu);
            const uint32_t g0 = nib_prmt(T0, T1, ms), g1 = nib_prmt(T0, T1, ms >> 16);
            r.g[2 * m + 0] = (int) ((g0 ^ m0) + (m0 & 0x01010101u));
            r.g[2 * m + 1] = (int) ((g1 ^ m1) + (m1 & 0x01010101u));
        }
        r.ls = (int) sc;
        r.dw = __half2float(d);
        return r;
    }
};
template<> struct NibLoad<21> {   // IQ3_S: v = 2u - 15 per byte, ((2u | 0x80) - 0x0F) ^ 0x80 (every byte >= 0x80: no borrow)
    using W = Split<21>::W;
    __device__ static W load(uint4 q, uint32_t sc, __half d) {
        W r;
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t lo2 = (qw[m] << 1) & 0x1E1E1E1Eu, hi2 = (qw[m] >> 3) & 0x1E1E1E1Eu;   // 2u per byte
            r.g[2 * m + 0] = (int) (((lo2 | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);
            r.g[2 * m + 1] = (int) (((hi2 | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);
        }
        r.ls = (int) sc;
        r.dw = __half2float(d);
        return r;
    }
};

// S skeleton row dot over one converted row (codes, scales, d of row `row`), x the staged blocks
template<int TG, int NC>
__device__ __forceinline__ void nib_row_dot_s(const uint4* __restrict__ crow, const uint8_t* __restrict__ srow,
                                              const __half* __restrict__ drow, const block_q8_1* x, const int (&off)[NC],
                                              int t, float (&s)[NC]) {
    using Q = NibLoad<TG>;
    const int iqs = 2 * (t & 7), kb = t >> 3;
    const block_q8_1* xb[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) { s[c] = 0.0f; xb[c] = x + off[c] + kb * 8; }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const typename Q::W w = Q::load(crow[t + 32 * i], srow[t + 32 * i], drow[kb + 4 * i]);
#pragma unroll
        for (int c = 0; c < NC; ++c) s[c] += Split<TG>::apply(w, xb[c] + 32 * i, iqs);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const typename Q::W w = Q::load(crow[t + 16 + 32 * i], srow[t + 16 + 32 * i], drow[kb + 2 + 4 * i]);
#pragma unroll
        for (int c = 0; c < NC; ++c) s16[c] += Split<TG>::apply(w, xb[c] + 16 + 32 * i, iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

// One pass of the S skeleton: the n (1..GRP_NC) entries from e staged, then this thread's row against them.
// Block-uniform (e, n): every thread reaches both barriers.
template<int TG>
__device__ __forceinline__ void nib_pass_s(block_q8_1* s_x, const uint4* crow, const uint8_t* srow, const __half* drow,
                                           const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
                                           int e, int n, int t, float* dst, int r) {
    int tok[GRP_NC];
#pragma unroll
    for (int c = 0; c < GRP_NC; ++c) tok[c] = ent_tok[e + min(c, n - 1)];
    __syncthreads();
    for (int i = threadIdx.x; i < n * 80 * 9; i += 256) {   // 80 blocks x 36 B an entry, as 9 words a block
        const int c = i / 720, rem = i % 720;
        ((int*) s_x)[c * 720 + rem] = ((const int*) (xq + (size_t) tok[c] * 80))[rem];
    }
    __syncthreads();
    if (n == 1) {
        const int o[1] = { 0 }; float s[1];
        nib_row_dot_s<TG, 1>(crow, srow, drow, s_x, o, t, s);
        if (t == 0) dst[(size_t) e * nibk::kNFf + r] = s[0];
    } else if (n == 2) {
        const int o[2] = { 0, 80 }; float s[2];
        nib_row_dot_s<TG, 2>(crow, srow, drow, s_x, o, t, s);
        if (t < 2) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
    } else if (n == 3) {
        const int o[3] = { 0, 80, 160 }; float s[3];
        nib_row_dot_s<TG, 3>(crow, srow, drow, s_x, o, t, s);
        if (t < 3) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
    } else {
        const int o[4] = { 0, 80, 160, 240 }; float s[4];
        nib_row_dot_s<TG, 4>(crow, srow, drow, s_x, o, t, s);
        if (t < 4) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
    }
}

// P skeleton: x as two LDS.128 per item and entry, ds as the float __low2float gives
struct NibXQ { int4 a, b; };

template<int TG>
__device__ __forceinline__ float nib_p_apply(const uint4& q, uint32_t sc, __half dh, const NibXQ& x, float dx, int xsum) {
    if constexpr (TG == 22) {   // SplitLs2::apply on the registers
        const typename NibLoad<22>::W w = NibLoad<22>::load(q, sc, dh);
        int sumi0 = 0, sumi1 = 0;
        sumi0 = ggml_cuda_dp4a(w.g[0], x.a.x, sumi0); sumi0 = ggml_cuda_dp4a(w.g[1], x.a.y, sumi0);
        sumi0 = ggml_cuda_dp4a(w.g[2], x.a.z, sumi0); sumi0 = ggml_cuda_dp4a(w.g[3], x.a.w, sumi0);
        sumi1 = ggml_cuda_dp4a(w.g[4], x.b.x, sumi1); sumi1 = ggml_cuda_dp4a(w.g[5], x.b.y, sumi1);
        sumi1 = ggml_cuda_dp4a(w.g[6], x.b.z, sumi1); sumi1 = ggml_cuda_dp4a(w.g[7], x.b.w, sumi1);
        const int sumi = (sumi0 * w.ls0 + sumi1 * w.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = w.dw * dx;
        return d * sumi;
    } else if constexpr (TG == 18) {   // Split<18>::apply on the registers
        const typename NibLoad<18>::W w = NibLoad<18>::load(q, sc, dh);
        int sumi = 0;
        sumi = ggml_cuda_dp4a(w.g[0], x.a.x, sumi); sumi = ggml_cuda_dp4a(w.g[1], x.a.y, sumi);
        sumi = ggml_cuda_dp4a(w.g[2], x.a.z, sumi); sumi = ggml_cuda_dp4a(w.g[3], x.a.w, sumi);
        sumi = ggml_cuda_dp4a(w.g[4], x.b.x, sumi); sumi = ggml_cuda_dp4a(w.g[5], x.b.y, sumi);
        sumi = ggml_cuda_dp4a(w.g[6], x.b.z, sumi); sumi = ggml_cuda_dp4a(w.g[7], x.b.w, sumi);
        sumi = (w.ls * sumi + sumi / 2) / 2;
        const float d = w.dw * dx;
        return d * sumi;
    } else {   // IQ3_S, offset form: dot(v, x) = 2 dot(u, x) - 15 sum(x), exact (|2 dot(u, x)| < 2^17); then Split<21>'s
        int u[8];
        const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            u[2 * m + 0] = (int) (qw[m] & 0x0F0F0F0Fu);
            u[2 * m + 1] = (int) ((qw[m] >> 4) & 0x0F0F0F0Fu);
        }
        int sumu = 0;
        sumu = ggml_cuda_dp4a(u[0], x.a.x, sumu); sumu = ggml_cuda_dp4a(u[1], x.a.y, sumu);
        sumu = ggml_cuda_dp4a(u[2], x.a.z, sumu); sumu = ggml_cuda_dp4a(u[3], x.a.w, sumu);
        sumu = ggml_cuda_dp4a(u[4], x.b.x, sumu); sumu = ggml_cuda_dp4a(u[5], x.b.y, sumu);
        sumu = ggml_cuda_dp4a(u[6], x.b.z, sumu); sumu = ggml_cuda_dp4a(u[7], x.b.w, sumu);
        int sumi = 2 * sumu - 15 * xsum;
        sumi *= (int) sc;
        const float d = __half2float(dh) * dx;
        return d * sumi;
    }
}

// the lane's items in the production order: k = t, t+32, t+64 (sum s), then t+16, t+48 (sum s16)
template<int TG, int NC>
__device__ __forceinline__ void nib_row_dot_p(const uint4 (&q)[5], const uint32_t (&sc)[5], const __half (&dh)[5],
                                              const NibXQ* __restrict__ sx, const float* __restrict__ sd,
                                              const int* __restrict__ sxs, int t, float (&s)[NC]) {
    constexpr int K[5] = { 0, 32, 64, 16, 48 };
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int k = t + K[i];
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s[c] += nib_p_apply<TG>(q[i], sc[i], dh[i], sx[c * 80 + k], sd[c * 80 + k], TG == 21 ? sxs[c * 80 + k] : 0);
    }
    float s16[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s16[c] = 0.0f;
#pragma unroll
    for (int i = 3; i < 5; ++i) {
        const int k = t + K[i];
#pragma unroll
        for (int c = 0; c < NC; ++c)
            s16[c] += nib_p_apply<TG>(q[i], sc[i], dh[i], sx[c * 80 + k], sd[c * 80 + k], TG == 21 ? sxs[c * 80 + k] : 0);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s[c] = __fadd_rn(s[c], s16[c]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
    }
}

// The P skeleton's work on one group: this lane's five items into registers, then the passes.  Block-uniform.
template<int TG>
__device__ __forceinline__ void nib_group_p(NibXQ* s_x, float* s_d, int* s_xs, const uint4* crow, const uint8_t* srow,
                                            const __half* drow, const int32_t* __restrict__ ent_tok,
                                            const block_q8_1* __restrict__ xq, int e0, int e1, int t, float* dst, int r) {
    const int kb = t >> 3;
    uint4 q[5]; uint32_t sc[5]; __half dh[5];
    q[0] = crow[t]; q[1] = crow[t + 32]; q[2] = crow[t + 64]; q[3] = crow[t + 16]; q[4] = crow[t + 48];
    sc[0] = srow[t]; sc[1] = srow[t + 32]; sc[2] = srow[t + 64]; sc[3] = srow[t + 16]; sc[4] = srow[t + 48];
    dh[0] = drow[kb]; dh[1] = drow[kb + 4]; dh[2] = drow[kb + 8]; dh[3] = drow[kb + 2]; dh[4] = drow[kb + 6];
    for (int e = e0; e < e1; e += GRP_NC) {
        const int n = min(GRP_NC, e1 - e);
        __syncthreads();
        for (int i = threadIdx.x; i < n * 80; i += 256) {
            const int c = i >= 240 ? 3 : i >= 160 ? 2 : i >= 80 ? 1 : 0, kk = i - 80 * c;
            const int tok = ent_tok[e + c];
            const int* src = (const int*) (xq + (size_t) tok * 80 + kk);
            NibXQ v;
            v.a = make_int4(src[1], src[2], src[3], src[4]);
            v.b = make_int4(src[5], src[6], src[7], src[8]);
            s_x[i] = v;
            s_d[i] = __low2float(xq[(size_t) tok * 80 + kk].ds);
            if constexpr (TG == 21) {   // sum(x): the production dp4a against 0x01010101 over the 8 qs words
                int xs = 0;
                xs = ggml_cuda_dp4a(v.a.x, 0x01010101, xs); xs = ggml_cuda_dp4a(v.a.y, 0x01010101, xs);
                xs = ggml_cuda_dp4a(v.a.z, 0x01010101, xs); xs = ggml_cuda_dp4a(v.a.w, 0x01010101, xs);
                xs = ggml_cuda_dp4a(v.b.x, 0x01010101, xs); xs = ggml_cuda_dp4a(v.b.y, 0x01010101, xs);
                xs = ggml_cuda_dp4a(v.b.z, 0x01010101, xs); xs = ggml_cuda_dp4a(v.b.w, 0x01010101, xs);
                s_xs[i] = xs;
            }
        }
        __syncthreads();
        if (n == 1) {
            float s[1]; nib_row_dot_p<TG, 1>(q, sc, dh, s_x, s_d, s_xs, t, s);
            if (t == 0) dst[(size_t) e * nibk::kNFf + r] = s[0];
        } else if (n == 2) {
            float s[2]; nib_row_dot_p<TG, 2>(q, sc, dh, s_x, s_d, s_xs, t, s);
            if (t < 2) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
        } else if (n == 3) {
            float s[3]; nib_row_dot_p<TG, 3>(q, sc, dh, s_x, s_d, s_xs, t, s);
            if (t < 3) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
        } else {
            float s[4]; nib_row_dot_p<TG, 4>(q, sc, dh, s_x, s_d, s_xs, t, s);
            if (t < 4) dst[(size_t) (e + t) * nibk::kNFf + r] = s[t];
        }
    }
}

// SKEL kSkelS or kSkelP for every group.  grid (80, gy): 2 x 640 rows = 80 x 16, so every thread has a row and
// reaches every barrier.
constexpr int kNibSWords = GRP_NC * 80 * (int) (sizeof(block_q8_1) / 4);   // S: the blocks
constexpr int kNibXqWords = GRP_NC * 80 * (int) (sizeof(NibXQ) / 4);         // P: the qs rows, then ds, then sum(x)
template<int TG, int SKEL>
inline constexpr int kNibSmemWords = SKEL == nibk::kSkelS ? kNibSWords : kNibXqWords + GRP_NC * 80 + (TG == 21 ? GRP_NC * 80 : 0);
template<int TG, int SKEL>
__global__ void __launch_bounds__(256) nib_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                     const int32_t* __restrict__ grp_start,
                                                     const int32_t* __restrict__ n_groups,
                                                     const int32_t* __restrict__ ent_tok,
                                                     const block_q8_1* __restrict__ xq, float* __restrict__ gate,
                                                     float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= (unsigned) ng) return;
    SLENDER_SHARED_ALIGN16_U32(s_buf, kNibSmemWords<TG, SKEL>);
    const int subwarp = threadIdx.x >> 4, t = threadIdx.x & 15;
    const int row = blockIdx.x * 16 + subwarp;   // 0 .. 2 n_ff
    const bool is_up = row >= nibk::kNFf;
    const int r = is_up ? row - (int) nibk::kNFf : row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* slot = (const uint8_t*) grp_ptr[g];
        const uint4* crow = (const uint4*) (slot + nibk::kCodesOff) + (size_t) row * nibk::kItems;
        const uint8_t* srow = slot + nibk::kScOff + (size_t) row * nibk::kItems;
        const __half* drow = (const __half*) (slot + nibk::kDOff) + (size_t) row * nibk::kSuper;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if constexpr (SKEL == nibk::kSkelP) {
            nib_group_p<TG>((NibXQ*) s_buf, (float*) (s_buf + kNibXqWords), (int*) (s_buf + kNibXqWords + GRP_NC * 80),
                            crow, srow, drow, ent_tok, xq, e0, e1, t, dst, r);
        } else {
            for (int e = e0; e < e1; e += GRP_NC)
                nib_pass_s<TG>((block_q8_1*) s_buf, crow, srow, drow, ent_tok, xq, e, min(GRP_NC, e1 - e), t, dst, r);
        }
    }
}

#include "nib_gu_proto.cuh"   // SLENDER_NIB_GU_PROTO: the staged-once 4-bit gate/up kernel (id 31)

int g_nib_variant = -1;   // native_expert_nib_set_variant (the bench / parity); -1 = expert_nibble.hpp's gu_skeleton

// SLENDER_NIB_GU_PROTO: unset / 0 = off (the S / P skeleton per format); 1 (or 31) = gu-proto 31 (the activations staged
// once per two row blocks with 16-byte loads, the production row dot).  Read once.
int nib_gu_proto_env() {
    static const int v = [] {
        const char* e = std::getenv("SLENDER_NIB_GU_PROTO");
        int id = e != nullptr ? std::atoi(e) : 0;
        if (id == 1) id = 31;
        if (id != 31) id = 0;
        if (id != 0) std::fprintf(stderr, "native_expert_grouped: SLENDER_NIB_GU_PROTO: 4-bit gate/up kernel gu-proto %d\n", id);
        return id;
    }();
    return v;
}

// The gate/up of a converted layer's VRAM groups: native_gu_multi_kernel's grid and outputs.
void launch_gu_nib(const NativeExpertLayout& L, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                   const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                   float* gate, float* up) {
    if (g_nib_variant >= 10) {   // gu-proto (nib_gu_proto.cuh), forced by the bench / parity
        if (((uintptr_t) X & 15) != 0 ||
            !nibx_launch(L.gu_type, g_nib_variant, grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up)) {
            std::fprintf(stderr, "native_expert_grouped: gu-proto variant %d for type %d is not built (or x is not 16-aligned)\n",
                         g_nib_variant, L.gu_type);
            std::exit(1);
        }
        return;
    }
    // SLENDER_NIB_GU_PROTO (opt-in, default off): the gu-proto kernel in place of the S / P skeleton - bitwise the
    // same gate / up (iq_nibble_parity (7), native_expert_bench --nibble --vs).  The 16-byte staging needs x 16-aligned
    // (verify's nat_xq_ rows are: a 256-aligned buffer, 2,880 B a token); otherwise the production kernel runs.
    if (g_nib_variant < 0) {
        const int pv = nib_gu_proto_env();
        if (pv != 0 && ((uintptr_t) X & 15) == 0 &&
            nibx_launch(L.gu_type, pv, grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up))
            return;
    }
    const int skel = g_nib_variant >= 0 ? (g_nib_variant == 1 ? nibk::kSkelP : nibk::kSkelS) : nibk::gu_skeleton(L.gu_type);
#define SLENDER_NIB_GU(TG, S) \
    case TG * 2 + S: nib_gu_kernel<TG, S><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, gate, up); break;
    switch (L.gu_type * 2 + skel) {
        SLENDER_NIB_GU(22, 0) SLENDER_NIB_GU(22, 1)
        SLENDER_NIB_GU(18, 0) SLENDER_NIB_GU(18, 1)
        SLENDER_NIB_GU(21, 0) SLENDER_NIB_GU(21, 1)
        default:
            std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up type %d at %lld x %lld is not built\n", L.gu_type,
                         (long long) L.n_embd, (long long) L.n_ff);
            std::exit(1);
    }
#undef SLENDER_NIB_GU
}

// ---- the load-time transcoder (expert_nibble.hpp's transcode)
template<int TG>
__device__ __forceinline__ uint32_t nib_code(int v, bool& ok) {
    if constexpr (TG == 21) {   // v odd in -15..15 -> u = (v + 15) / 2
        if ((v & 1) == 0 || v < -15 || v > 15) { ok = false; return 0; }
        return (uint32_t) ((v + 15) >> 1);
    } else if constexpr (TG == 18) {   // index of {4, 12, ..., 52, 62} | sign << 3
        const int a = v < 0 ? -v : v;
        const int i = a == 62 ? 7 : ((a & 7) == 4 && a <= 52) ? (a - 4) >> 3 : -1;
        if (i < 0) { ok = false; return 0; }
        return (uint32_t) i | (v < 0 ? 8u : 0u);
    } else {   // IQ2_S: index of {8, 25, 43} | sign << 2
        const int a = v < 0 ? -v : v;
        const int i = a == 8 ? 0 : a == 25 ? 1 : a == 43 ? 2 : -1;
        if (i < 0) { ok = false; return 0; }
        return (uint32_t) i | (v < 0 ? 4u : 0u);
    }
}

// The GGUF blocks (ggml-common.h): their size and the fp16 d at their start
template<int TG> struct NibBlk;
template<> struct NibBlk<22> { using B = block_iq2_s; };
template<> struct NibBlk<18> { using B = block_iq3_xxs; };
template<> struct NibBlk<21> { using B = block_iq3_s; };

// One thread per (expert, row, item): the production load, the code, scale and d written, read back from memory and
// decoded with the kernels' own decoders, compared with the load's W (and, for IQ3_S, the P skeleton's u against v);
// `bad` counts the items that differ or hold a weight outside the code set.
template<int TG>
__global__ void __launch_bounds__(256) nib_transcode_kernel(const uint8_t* __restrict__ src, uint64_t raw_bytes,
                                                            uint64_t gu_row, uint64_t up_off,
                                                            const unsigned long long* __restrict__ slots, long long n,
                                                            unsigned long long* __restrict__ bad) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * nibk::kRows * nibk::kItems) return;
    const int k = (int) (i % nibk::kItems);
    const int row = (int) ((i / nibk::kItems) % nibk::kRows);
    const long long ex = i / (nibk::kItems * nibk::kRows);
    const bool is_up = row >= nibk::kNFf;
    const int r = is_up ? row - (int) nibk::kNFf : row;
    const uint8_t* wr = src + (size_t) ex * raw_bytes + (is_up ? up_off : 0) + (size_t) r * gu_row;
    const int kbx = k / Fmt<TG>::ipb, iqs = Fmt<TG>::step * (k % Fmt<TG>::ipb);
    using S = Split<TG>;
    const typename S::W w = S::template load<false>(wr, kbx, iqs, nullptr);
    bool ok = true;
    uint32_t words[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t g0 = (uint32_t) w.g[2 * m], g1 = (uint32_t) w.g[2 * m + 1];
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t c0 = nib_code<TG>((int) (int8_t) (g0 >> (8 * b)), ok);
            const uint32_t c1 = nib_code<TG>((int) (int8_t) (g1 >> (8 * b)), ok);
            if constexpr (TG == 21) word |= (c0 | c1 << 4) << (8 * b);
            else word |= c0 << (4 * b) | c1 << (16 + 4 * b);
        }
        words[m] = word;
    }
    uint32_t sc;
    if constexpr (TG == 22) sc = (uint32_t) (w.ls0 | w.ls1 << 4);
    else sc = (uint32_t) w.ls;
    ok = ok && sc < 256u;
    uint8_t* slot = (uint8_t*) slots[ex];
    uint4* cp = (uint4*) (slot + nibk::code_off(row, k));
    uint8_t* sp = slot + nibk::scale_off(row, k);
    *cp = make_uint4(words[0], words[1], words[2], words[3]);
    *sp = (uint8_t) sc;
    const __half dsrc = ((const typename NibBlk<TG>::B*) wr + kbx)->d;   // the block's d, bit for bit
    __half dread = dsrc;
    if (k % Fmt<TG>::ipb == 0) {   // the superblock's first item writes its d
        __half* dp = (__half*) (slot + nibk::d_off(row, kbx));
        *dp = dsrc;
        dread = __ushort_as_half(*(volatile const unsigned short*) dp);
        ok = ok && __half_as_ushort(dread) == __half_as_ushort(dsrc);
    }
    // the code and the scale read back from memory and decoded as the kernels do
    const uint4 qb = __ldcv(cp);
    const uint32_t sb = *(volatile const uint8_t*) sp;
    const typename NibLoad<TG>::W v = NibLoad<TG>::load(qb, sb, dread);
#pragma unroll
    for (int j = 0; j < 8; ++j) ok = ok && v.g[j] == w.g[j];
    if constexpr (TG == 22) ok = ok && v.ls0 == w.ls0 && v.ls1 == w.ls1;
    else ok = ok && v.ls == w.ls;
    ok = ok && __float_as_uint(v.dw) == __float_as_uint(w.dw);
    if constexpr (TG == 21) {   // the P skeleton's u: 2u - 15 per byte is v
        const uint32_t qw[4] = { qb.x, qb.y, qb.z, qb.w };
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t u0 = qw[m] & 0x0F0F0F0Fu, u1 = (qw[m] >> 4) & 0x0F0F0F0Fu;
            ok = ok && __vsub4(__vadd4(u0, u0), 0x0F0F0F0Fu) == (uint32_t) w.g[2 * m] &&
                 __vsub4(__vadd4(u1, u1), 0x0F0F0F0Fu) == (uint32_t) w.g[2 * m + 1];
        }
    }
    if (!ok) atomicAdd(bad, 1ull);
}

// ---- the GGUF rebuild (expert_nibble.hpp's check_gguf and gather_gguf)
// The reverse codebooks: a group's magnitude pattern -> its grid index (0xFFFFFFFF: not in the grid).  32-bit
// entries for atomicCAS, which also counts a pattern two grid entries share (none in ggml's grids; then refused).
constexpr int kNibRev22 = 6561, kNibRev18 = 4096, kNibRev21 = 4096;   // 3^8 (IQ2_S: 8 weights), 8^4, 8^4 (4 weights)
__device__ uint32_t g_nib_rev22[kNibRev22];
__device__ uint32_t g_nib_rev18[kNibRev18];
__device__ uint32_t g_nib_rev21[kNibRev21];
__device__ unsigned long long g_nib_rev_bad;

__device__ __forceinline__ int nib_mag22(uint32_t b) { return b == 8 ? 0 : b == 25 ? 1 : b == 43 ? 2 : -1; }
__device__ __forceinline__ int nib_mag18(uint32_t b) { return b == 62 ? 7 : ((b & 7) == 4 && b <= 52) ? (int) (b - 4) >> 3 : -1; }
__device__ __forceinline__ int nib_mag21(uint32_t b) { return (b & 1) && b <= 15 ? (int) (b - 1) >> 1 : -1; }

__global__ void nib_rev_clear_kernel() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kNibRev22) g_nib_rev22[i] = 0xFFFFFFFFu;
    if (i < kNibRev18) g_nib_rev18[i] = 0xFFFFFFFFu;
    if (i < kNibRev21) g_nib_rev21[i] = 0xFFFFFFFFu;
    if (i == 0) g_nib_rev_bad = 0;
}
__global__ void nib_rev_fill_kernel() {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t* tab = nullptr;
    int key = 0;
    bool ok = true;
    uint32_t idx = 0;
    if (i < 1024) {   // iq2s_grid: 8 bytes of {8, 25, 43}
        const uint64_t g = iq2s_grid[i];
        for (int j = 7; j >= 0; --j) { const int m = nib_mag22((uint32_t) (g >> (8 * j)) & 0xFF); ok = ok && m >= 0; key = key * 3 + (m < 0 ? 0 : m); }
        tab = g_nib_rev22; idx = (uint32_t) i;
    } else if (i < 1024 + 256) {   // iq3xxs_grid: 4 bytes of {4, ..., 62}
        const uint32_t g = iq3xxs_grid[i - 1024];
        for (int j = 3; j >= 0; --j) { const int m = nib_mag18((g >> (8 * j)) & 0xFF); ok = ok && m >= 0; key = key * 8 + (m < 0 ? 0 : m); }
        tab = g_nib_rev18; idx = (uint32_t) (i - 1024);
    } else if (i < 1024 + 256 + 512) {   // iq3s_grid: 4 bytes of {1, 3, ..., 15}
        const uint32_t g = iq3s_grid[i - 1280];
        for (int j = 3; j >= 0; --j) { const int m = nib_mag21((g >> (8 * j)) & 0xFF); ok = ok && m >= 0; key = key * 8 + (m < 0 ? 0 : m); }
        tab = g_nib_rev21; idx = (uint32_t) (i - 1280);
    } else {
        return;
    }
    if (!ok || atomicCAS(tab + key, 0xFFFFFFFFu, idx) != 0xFFFFFFFFu) atomicAdd(&g_nib_rev_bad, 1ull);
}

// The bytes of GGUF block `s` of row `row`'s item `ib` (0..7) rebuilt from the slot into `blk` (shared memory, the
// block's first byte): the codes give each weight's magnitude index and sign, the reverse codebook the grid index,
// the scale byte and d are the block's own.  Disjoint bytes per item (IQ3_S: the even item writes the shared scale
// byte); item 0 writes d.
template<int TG>
__device__ __forceinline__ void nib_gguf_item(uint8_t* blk, int ib, const uint8_t* __restrict__ slot, int row, int k) {
    const uint4 q4 = *(const uint4*) (slot + nibk::code_off(row, k));
    const uint32_t w[4] = { q4.x, q4.y, q4.z, q4.w };
    const uint32_t sc = slot[nibk::scale_off(row, k)];
    if (ib == 0) {
        const uint8_t* dp = slot + nibk::d_off(row, k / 8);
        blk[0] = dp[0];
        blk[1] = dp[1];
    }
    if constexpr (TG == 22) {   // block_iq2_s: d, qs[32] grid low bits, qs[32] signs, qh[8], scales[8]
        uint32_t qh = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            int key = 0;
            uint32_t sg = 0;
#pragma unroll
            for (int j = 7; j >= 0; --j) {
                const uint32_t c = j < 4 ? (w[l] >> (4 * j)) & 15u : (w[l] >> (16 + 4 * (j - 4))) & 15u;
                key = key * 3 + (int) (c & 3u);
                sg |= ((c >> 2) & 1u) << j;
            }
            const uint32_t idx = key < kNibRev22 ? g_nib_rev22[key] : 0xFFFFFFFFu;
            blk[2 + 4 * ib + l] = (uint8_t) idx;
            blk[2 + 32 + 4 * ib + l] = (uint8_t) sg;
            qh |= ((idx >> 8) & 3u) << (2 * l);
        }
        blk[66 + ib] = (uint8_t) qh;
        blk[74 + ib] = (uint8_t) sc;
    } else if constexpr (TG == 18) {   // block_iq3_xxs: d, qs[64] grid indices, 8 x aux32 (4 x 7 sign bits | scale << 28)
        uint32_t aux = sc << 28;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t sg = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int key = 0;
#pragma unroll
                for (int j = 3; j >= 0; --j) {
                    const uint32_t c = (w[l] >> (16 * h + 4 * j)) & 15u;
                    key = key * 8 + (int) (c & 7u);
                    sg |= ((c >> 3) & 1u) << (4 * h + j);
                }
                blk[2 + 8 * ib + 2 * l + h] = (uint8_t) g_nib_rev18[key];
            }
            aux |= (sg & 0x7Fu) << (7 * l);   // the 8th sign is the parity of the other 7 (ksigns_iq2xs)
        }
        blk[2 + 64 + 4 * ib + 0] = (uint8_t) aux;
        blk[2 + 64 + 4 * ib + 1] = (uint8_t) (aux >> 8);
        blk[2 + 64 + 4 * ib + 2] = (uint8_t) (aux >> 16);
        blk[2 + 64 + 4 * ib + 3] = (uint8_t) (aux >> 24);
    } else {   // block_iq3_s: d, qs[64] grid low bits, qh[8], signs[32], scales[4] (two items' nibbles each)
        uint32_t qh = 0;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t sg = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                int key = 0;
#pragma unroll
                for (int j = 3; j >= 0; --j) {
                    const uint32_t u = (w[l] >> (8 * j + 4 * h)) & 15u;   // v = 2u - 15: negative for u <= 7
                    key = key * 8 + (int) (u <= 7u ? 7u - u : u - 8u);
                    sg |= (u <= 7u ? 1u : 0u) << (4 * h + j);
                }
                const uint32_t idx = g_nib_rev21[key];
                blk[2 + 8 * ib + 2 * l + h] = (uint8_t) idx;
                qh |= ((idx >> 8) & 1u) << (2 * l + h);
            }
            blk[74 + 4 * ib + l] = (uint8_t) sg;
        }
        blk[66 + ib] = (uint8_t) qh;
        if ((ib & 1) == 0) {
            const uint32_t sc1 = slot[nibk::scale_off(row, k + 1)];
            blk[106 + ib / 2] = (uint8_t) (((sc - 1u) >> 1) | (((sc1 - 1u) >> 1) << 4));
        }
    }
}

constexpr int kNibGgufRows = 8;        // gate/up rows a block rebuilds (in shared memory, then one coalesced pass)
constexpr int kNibGgufThreads = 128;
constexpr int kNibGgufWords = 8;       // uint4 per thread in the down / tail part
struct NibGgufArgs {
    const unsigned long long* dev;     // the slots' device addresses (check), or nullptr: `p`
    const uint8_t* p[16];              // the slots (gather: an MMQ group, at most mmq::kGatherGroupMax)
    int first, n;
    uint8_t* gu;                       // gather: the rebuilt [gate | up]; check: the raw blobs' first byte
    uint64_t gu_stride;
    uint8_t* d;                        // gather: the down rows; check: the raw blobs' down rows
    uint64_t d_stride;
    uint64_t gu_row, down16, zero16;   // GGUF row bytes; down rows and MMQ tail in uint4
    unsigned long long* bad;           // check: 32-bit words / uint4 that differ
};
// blockIdx.y: expert first + y.  blockIdx.x < kRows / kNibGgufRows: rows [8x, 8x + 8) rebuilt into shared memory,
// then written (gather) or compared (check) as 32-bit words; the rest: the down rows as uint4, and (gather, the last
// expert) the zeroed tails after gate/up and down.
template<int TG, bool CHECK>
__global__ void __launch_bounds__(kNibGgufThreads) nib_gguf_kernel(NibGgufArgs a) {
    constexpr int BB = (int) sizeof(typename NibBlk<TG>::B);
    __shared__ uint32_t s_rows[kNibGgufRows * 1100 / 4];
    const int q = a.first + (int) blockIdx.y;
    const uint8_t* slot = a.dev != nullptr ? (const uint8_t*) a.dev[q] : a.p[q];
    constexpr int kRowBlocks = (int) (nibk::kRows / kNibGgufRows);
    unsigned long long nbad = 0;
    if ((int) blockIdx.x < kRowBlocks) {
        const int r0 = (int) blockIdx.x * kNibGgufRows;
        uint8_t* sb = (uint8_t*) s_rows;
        for (int u = threadIdx.x; u < kNibGgufRows * (int) nibk::kItems; u += kNibGgufThreads) {
            const int rr = u / (int) nibk::kItems, k = u % (int) nibk::kItems;
            nib_gguf_item<TG>(sb + (size_t) rr * a.gu_row + (size_t) (k >> 3) * BB, k & 7, slot, r0 + rr, k);
        }
        __syncthreads();
        const int nw = (int) (kNibGgufRows * a.gu_row / 4);
        uint32_t* dst = (uint32_t*) (a.gu + (size_t) q * a.gu_stride + (size_t) r0 * a.gu_row);
        for (int i = threadIdx.x; i < nw; i += kNibGgufThreads) {
            if constexpr (CHECK) nbad += dst[i] != s_rows[i];
            else dst[i] = s_rows[i];
        }
    } else {
        const uint4* src = (const uint4*) (slot + nibk::kDownOff);
        uint4* dd = (uint4*) (a.d + (size_t) q * a.d_stride);
        const int64_t base = ((int64_t) blockIdx.x - kRowBlocks) * (kNibGgufThreads * kNibGgufWords);
#pragma unroll
        for (int w = 0; w < kNibGgufWords; ++w) {
            const int64_t i = base + (int64_t) w * kNibGgufThreads + threadIdx.x;
            if (i < (int64_t) a.down16) {
                if constexpr (CHECK) {
                    const uint4 x = src[i], y = dd[i];
                    nbad += x.x != y.x || x.y != y.y || x.z != y.z || x.w != y.w;
                } else {
                    dd[i] = src[i];
                }
            } else if (!CHECK && q == a.n - 1 && i < (int64_t) (a.down16 + 2 * a.zero16)) {
                const int64_t z = i - (int64_t) a.down16;
                if (z < (int64_t) a.zero16) ((uint4*) (a.gu + (size_t) a.n * a.gu_stride))[z] = make_uint4(0, 0, 0, 0);
                else ((uint4*) (a.d + (size_t) a.n * a.d_stride))[z - (int64_t) a.zero16] = make_uint4(0, 0, 0, 0);
            }
        }
    }
    if constexpr (CHECK) {
        if (nbad) atomicAdd(a.bad, nbad);
    }
}

// sum_i (w_i ^ i) * kHashMul mod 2^64 over the first `bytes` bytes of each slot (little-endian words, the last one
// zero-extended): expert_nibble.hpp's hash_host.  A sum, so the blocks' order of adding does not change it.
__global__ void __launch_bounds__(256) nib_hash_kernel(const unsigned long long* __restrict__ slots, uint64_t bytes,
                                                       unsigned long long* __restrict__ out) {
    const uint8_t* p = (const uint8_t*) slots[blockIdx.y];
    const uint64_t n16 = bytes / 16, nw = (bytes + 3) / 4;
    uint64_t h = 0;
    for (uint64_t q = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; q < n16; q += (uint64_t) gridDim.x * blockDim.x) {
        const uint4 v = ((const uint4*) p)[q];
        const uint32_t i = (uint32_t) (4 * q);
        h += (uint64_t) (v.x ^ i) * nibk::kHashMul + (uint64_t) (v.y ^ (i + 1)) * nibk::kHashMul +
             (uint64_t) (v.z ^ (i + 2)) * nibk::kHashMul + (uint64_t) (v.w ^ (i + 3)) * nibk::kHashMul;
    }
    if (blockIdx.x == 0)
        for (uint64_t i = 4 * n16 + threadIdx.x; i < nw; i += blockDim.x) {
            uint32_t w = 0;
            for (uint64_t b = 4 * i; b < 4 * i + 4 && b < bytes; ++b) w |= (uint32_t) p[b] << (8 * (b - 4 * i));
            h += (uint64_t) (w ^ (uint32_t) i) * nibk::kHashMul;
        }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) h += __shfl_xor_sync(0xffffffffu, h, o);
    __shared__ uint64_t s_h[8];
    if ((threadIdx.x & 31) == 0) s_h[threadIdx.x >> 5] = h;
    __syncthreads();
    if (threadIdx.x == 0) {
        uint64_t t = 0;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += s_h[w];
        atomicAdd(out + blockIdx.y, (unsigned long long) t);
    }
}
#endif  // SLENDER_EXPERT_NIBBLE_BUILT


}  // namespace


namespace iq_detail {
void dispatch_single_gu(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                        const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, int64_t n_embd, int64_t n_ff, size_t base_off,
                        size_t row_bytes, size_t tail_off, int tail_idx, float* dst) {
    launch_single_gu(ty, grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, n_embd, n_ff, base_off, row_bytes, tail_off, tail_idx, dst);
}
void dispatch_gu(int ty, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr,
                 const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                 const block_q8_1* X, const NativeExpertLayout& L, float* gate, float* up) {
    switch (ty) {
#define SLENDER_GU(T) case T: launch_gu<T>(grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        SLENDER_GU_FMTS(SLENDER_GU)
#undef SLENDER_GU
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", ty); std::exit(1);
    }
}
bool dispatch_gu_swiglu(const NativeExpertLayout& L, int64_t gy, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, block_q8_1* hq) {
    if (!gu_swiglu_on(L.n_embd) || (expdec_mode() && !g_old_kernels && expdec_gu_ok(L))) return false;
    switch (L.gu_type) {
#define SLENDER_GS(T) case T: return launch_gu_swiglu<T>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq);
        SLENDER_GU_FMTS(SLENDER_GS)
#undef SLENDER_GS
        default: return false;
    }
}
bool expdec_gu_blocked(const NativeExpertLayout& L) {
    return expdec_mode() && !g_old_kernels && expdec_gu_ok(L);
}
bool dispatch_expdec_gu(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_tok,
                        const block_q8_1* X, float* gate, float* up) {
    return expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up);
}
bool dispatch_expdec_down(const NativeExpertLayout& L, int64_t gy, int64_t cap_groups, cudaStream_t s,
                          const unsigned long long* grp_ptr, const int32_t* grp_start,
                          const int32_t* n_groups, const int32_t* ent_dst,
                          const block_q8_1* hq, float* out) {
    return expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
}
#if SLENDER_EXPERT_NIBBLE_BUILT
void dispatch_gu_nib(const NativeExpertLayout& L, dim3 grid, cudaStream_t s,
                     const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_tok,
                     const block_q8_1* X, float* gate, float* up) {
    launch_gu_nib(L, grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up);
}
#endif
}  // namespace iq_detail

bool native_expert_nib_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#if SLENDER_EXPERT_NIBBLE_BUILT
    namespace nb = slender::core::nibble;
    return nb::fmt_built(gu_type) && n_embd == nb::kNEmbd && n_ff == nb::kNFf && d_type != 40 &&
           native_expert_supported(gu_type, d_type, n_embd, n_ff);
#else
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
#endif
}

void native_expert_nib_set_variant(int v) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    g_nib_variant = v;
#else
    (void) v;
#endif
}

bool native_expert_nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    cudaFuncAttributes a{};
    if (!nibx_launch(gu_type, v, dim3(80, 1), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &a)) return false;
    *regs = a.numRegs;
    *local_bytes = (int) a.localSizeBytes;
    *blocks_per_sm = g_nibx_occ;
    return true;
#else
    (void) v; (void) gu_type; (void) regs; (void) local_bytes; (void) blocks_per_sm;
    return false;
#endif
}


void native_expert_set_expdec(int on) { g_expdec = on < 0 ? -1 : (on ? 1 : 0); }
int native_expert_expdec() { return expdec_mode(); }
void native_expert_set_expdec_params(const NativeExpertExpdecParams& p) {
    if (p.gu_rows_per_lane > 0) g_expdec_r = p.gu_rows_per_lane;
    if (p.down_rows_per_lane > 0) g_expdec_dr = p.down_rows_per_lane;
    if (p.gu_min_blocks_per_sm > 0) g_expdec_minb = p.gu_min_blocks_per_sm;
    if (p.down_iq4_nl >= 0) g_expdec_d20 = p.down_iq4_nl;
    if (p.down >= 0) g_expdec_down = p.down;
    if (p.gu_rows_per_block >= 0) g_expdec_rb = p.gu_rows_per_block;
    if (p.down_rows_per_block >= 0) g_expdec_drb = p.down_rows_per_block;
    if (p.min_blocks > 0) g_expdec_minblk = p.min_blocks;
}
NativeExpertExpdecParams native_expert_expdec_params() {
    NativeExpertExpdecParams p;
    p.gu_rows_per_lane = expdec_r();
    p.down_rows_per_lane = expdec_dr();
    p.gu_min_blocks_per_sm = g_expdec_minb >= 4 ? 4 : 2;
    p.down_iq4_nl = g_expdec_d20 ? 1 : 0;
    p.down = expdec_down_on() ? 1 : 0;
    p.gu_rows_per_block = g_expdec_rb;
    p.down_rows_per_block = g_expdec_drb;
    p.min_blocks = g_expdec_minblk;
    return p;
}
bool native_expert_expdec_takes(const NativeExpertLayout& L, bool& gu, bool& down) {
    gu = expdec_gu_ok(L);
    down = expdec_down_ok(L);
    return gu || down;
}


}  // namespace slender::kernels

// ---------------------------------------------------------------- SLENDER_EXPERT_NIBBLE: expert_nibble.hpp's functions
namespace slender::core::nibble {

#if SLENDER_EXPERT_NIBBLE_BUILT
namespace {
int g_rev_ready[64];   // per device: 0 not built, 1 built, 2 a grid entry not unique (refused)

bool rev_ready() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_rev_ready[dev] == 1;
}
}  // namespace
#endif

int prepare(void* stream) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
    if (g_rev_ready[dev] == 1) return 0;
    if (g_rev_ready[dev] == 2) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    slender::kernels::nib_rev_clear_kernel<<<(slender::kernels::kNibRev22 + 255) / 256, 256, 0, s>>>();
    slender::kernels::nib_rev_fill_kernel<<<(1024 + 256 + 512 + 255) / 256, 256, 0, s>>>();
    cudaError_t e = cudaGetLastError();
    unsigned long long bad = 0;
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpyFromSymbol(&bad, slender::kernels::g_nib_rev_bad, sizeof bad);
    if (e != cudaSuccess) return (int) e;
    g_rev_ready[dev] = bad == 0 ? 1 : 2;
    return bad == 0 ? 0 : (int) cudaErrorInvalidValue;
#else
    (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int transcode(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
              unsigned long long* bad, void* stream) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_bytes < 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    const long long nthr = (long long) n * kRows * kItems;
    const dim3 grid((unsigned) ((nthr + 255) / 256));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* src = (const uint8_t*) staging;
#define SLENDER_NIB_TC(TG) \
    slender::kernels::nib_transcode_kernel<TG><<<grid, 256, 0, s>>>(src, L.raw_bytes, L.raw_gu_row, L.raw_up_off, slot_ptrs, n, bad)
    switch (L.gu_type) {
        case kIQ2_S: SLENDER_NIB_TC(22); break;
        case kIQ3_XXS: SLENDER_NIB_TC(18); break;
        case kIQ3_S: SLENDER_NIB_TC(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef SLENDER_NIB_TC
    return (int) cudaGetLastError();
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

#if SLENDER_EXPERT_NIBBLE_BUILT
namespace {
int launch_gguf(const LayerVram& L, slender::kernels::NibGgufArgs& a, bool check, cudaStream_t s) {
    namespace K = slender::kernels;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) || L.down_bytes % 16 != 0 ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_down_off != 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    if (!rev_ready()) return (int) cudaErrorNotReady;   // prepare() was not run on this device
    a.gu_row = L.raw_gu_row;
    a.down16 = L.down_bytes / 16;
    const int64_t tail = (int64_t) (a.down16 + 2 * a.zero16);
    const int64_t per = (int64_t) K::kNibGgufThreads * K::kNibGgufWords;
    const dim3 grid((unsigned) (kRows / K::kNibGgufRows + (tail + per - 1) / per), (unsigned) (a.n - a.first));
#define SLENDER_NIB_GG(TG) \
    (check ? K::nib_gguf_kernel<TG, true><<<grid, K::kNibGgufThreads, 0, s>>>(a) \
           : K::nib_gguf_kernel<TG, false><<<grid, K::kNibGgufThreads, 0, s>>>(a))
    switch (L.gu_type) {
        case kIQ2_S: SLENDER_NIB_GG(22); break;
        case kIQ3_XXS: SLENDER_NIB_GG(18); break;
        case kIQ3_S: SLENDER_NIB_GG(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef SLENDER_NIB_GG
    return (int) cudaGetLastError();
}
}  // namespace
#endif

int check_gguf(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
               unsigned long long* bad, void* stream) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (n > 65535) return (int) cudaErrorInvalidValue;
    slender::kernels::NibGgufArgs a{};
    a.dev = slot_ptrs;
    a.first = 0;
    a.n = (int) n;
    a.gu = (uint8_t*) staging;
    a.gu_stride = L.raw_bytes;
    a.d = (uint8_t*) staging + L.raw_down_off;
    a.d_stride = L.raw_bytes;
    a.zero16 = 0;
    a.bad = bad;
    if (((uintptr_t) staging | L.raw_bytes) % 16 != 0) return (int) cudaErrorInvalidValue;
    return launch_gguf(L, a, true, (cudaStream_t) stream);
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int gather_gguf(const LayerVram& L, const uint8_t* const* slots, int first, int n, void* gu_dst, uint64_t gu_stride,
                void* d_dst, uint64_t d_stride, uint64_t zero_bytes, void* stream) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    if (first < 0 || n <= first || n > 16) return (int) cudaErrorInvalidValue;
    uintptr_t al = (uintptr_t) gu_dst | (uintptr_t) d_dst | gu_stride | d_stride | zero_bytes;
    for (int q = first; q < n; ++q) al |= (uintptr_t) slots[q];
    if (al % 16 != 0 || gu_stride < (uint64_t) kRows * L.raw_gu_row || d_stride < L.down_bytes) return (int) cudaErrorInvalidValue;
    slender::kernels::NibGgufArgs a{};
    a.dev = nullptr;
    for (int q = first; q < n; ++q) a.p[q] = slots[q];
    a.first = first;
    a.n = n;
    a.gu = (uint8_t*) gu_dst;
    a.gu_stride = gu_stride;
    a.d = (uint8_t*) d_dst;
    a.d_stride = d_stride;
    a.zero16 = zero_bytes / 16;
    a.bad = nullptr;
    return launch_gguf(L, a, false, (cudaStream_t) stream);
#else
    (void) L; (void) slots; (void) first; (void) n; (void) gu_dst; (void) gu_stride; (void) d_dst; (void) d_stride;
    (void) zero_bytes; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int hash_slots(const LayerVram& L, const unsigned long long* slot_ptrs, int64_t n, unsigned long long* out, void* stream) {
#if SLENDER_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (L.hashed == 0) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    const cudaError_t e = cudaMemsetAsync(out, 0, (size_t) n * sizeof(unsigned long long), s);
    if (e != cudaSuccess) return (int) e;
    // ~2.7 MB a slot: 32 blocks of 256 threads each, ~21 16-byte loads a thread
    slender::kernels::nib_hash_kernel<<<dim3(32, (unsigned) n), 256, 0, s>>>(slot_ptrs, L.hashed, out);
    return (int) cudaGetLastError();
#else
    (void) L; (void) slot_ptrs; (void) n; (void) out; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

}  // namespace slender::core::nibble


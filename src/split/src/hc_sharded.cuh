// MG14: Sharded-hc_down Stream-Parallel Hyper-Connections Kernel (CUDA PLX P2P, Qwen4 TP2 / TP4).
// Included by kernels.cu inside FNX_KPART == 0 (per-NCARD namespace), after hc.cuh and CUDA P2P helpers.
//
// In Qwen4 (N=2048, HC=4, D=8192, LR=256), each card owns HS_OWN = HC / NCARD streams of hc_down / hc_inj:
//   - TP4 (NCARD=4): 1 stream = 2048 cols (0.54 MiB/call, -1.67 MiB/call HBM read = 4x less down bandwidth!)
//   - TP2 (NCARD=2): 2 streams = 4096 cols (1.08 MiB/call, -1.11 MiB/call HBM read = 2x less down bandwidth!)
//
// Architecture:
//   - Phase 1 (Down, 64 resident CTAs = 2 blocks/SM on 36-SM RTX 5060 Ti):
//       * TP4: 4 slices x 16 row-groups (16 rows/CTA = 1 single L2::evict_first cp.async stage, 0 ping-pong!)
//       * TP2: 8 slices x 8 row-groups (32 rows/CTA = 2 ping-pong L2::evict_first cp.async stages)
//       * Exact 32-lane wsum per 512-col slice (0-ULP identical to k_hc_v3).
//   - Phase 2 (Zero grid_sync! Overlapped w_up stage-0 DMA + single-CTA XOR exact-FP32 P2P exchange):
//       * Every CTA immediately launches w_up stage-0 cp.async.cg.L2::evict_first (~557 KB = ~1.4 us) BEFORE P2P wait!
//       * Last CTA finishing Phase 1 (atom.acq_rel.gpu) becomes Leader, pushes exact FP32 (p[256], inj[4], rs) per
//         owned stream (1,056 B/tok on TP4, 2,096 B/tok on TP2) via single-fence XOR P2P, computes exact fmaf(rs, p)
//         reduction + silu + q8_block -> a.loq/a.lod/a.ssp/a.inject, and broadcasts st.release.gpu to all 64 CTAs!
//   - Phase 3 (Up + Mix + Q8_1, 64 CTAs x 32 cols = N):
//       * Stage 0 w_up is ALREADY hot in SMEM behind the P2P wait; runs 4-stage L2::evict_first up + 0-atomic q8_1.
//   - 0-ULP bit-exact with k_hc_v3 on both TP2 & TP4, 0 B STACK / 0 B LOCAL across T=1..16.
#if FNX_QWEN4 && defined(FNX_CUDA_PEER) && FNX_CUDA_PEER && !FNX_HIP && (FNX_NCARD == 2 || FNX_NCARD == 4)
namespace {

constexpr int HS_OWN = HC / NCARD;                          // 1 on TP4, 2 on TP2
constexpr int HS_SL = H3_SL;                                // 512
constexpr int HS_SPS = H3_SPS;                              // 4 slices per stream
constexpr int HS_NS_OWN = HS_OWN * HS_SPS;                  // 4 on TP4, 8 on TP2
constexpr int HS_BLOCKS = H3_BLOCKS;                        // 64 resident CTAs
constexpr int HS_RG = HS_BLOCKS / HS_NS_OWN;                // 16 on TP4, 8 on TP2
constexpr int HS_RPG = LR / HS_RG;                          // 16 rows/CTA on TP4, 32 rows/CTA on TP2
constexpr int HS_STAGES = HS_RPG / 16;                      // 1 on TP4, 2 on TP2
constexpr int HS_DT = H3_DT;                                // 256
constexpr int HS_WARPS = H3_WARPS;                          // 8
constexpr int HS_UPC = H3_UPC;                              // 32 cols/CTA
static_assert(HS_OWN * NCARD == HC, "HC must divide evenly across NCARD");
static_assert(HS_NS_OWN * HS_RG == HS_BLOCKS && HS_RG * HS_RPG == LR, "sharded HC down geometry");
static_assert(HS_STAGES == 1 || HS_STAGES == 2, "sharded HC stages must be 1 (TP4) or 2 (TP2)");
static_assert(H_ROWS == 260 && (H_ROWS % 4) == 0, "H_ROWS must be 260 (65 float4s)");

// Dedicated hc_pk P2P mailbox geometry:
//   [0, HS_PAYLOAD_BYTES): uint4[2 sets][NCARD src][MAXT][HS_VEC_PER_TOK]
//     Per token per owned stream: 64 uint4 (lo partial [256]) + 1 uint4 (inj partial [4]) = 65 uint4
//     Plus 1 uint4 per token holding rs[0..HS_OWN-1]
//   [HS_PAYLOAD_BYTES, +HS_FLAG_BYTES): 2 sets x NCARD x 128 B cacheline-isolated doorbells
//   [+HS_FLAG_BYTES, +HS_SYNC_BYTES):   2 sets x {hc_done, hc_go} x 128 B cacheline-isolated local sync
constexpr int HS_VEC_PER_TOK = HS_OWN * 65 + 1;             // 66 uint4 (1,056 B) TP4; 131 uint4 (2,096 B) TP2
constexpr size_t HS_SLOT_V = (size_t) MAXT * HS_VEC_PER_TOK;
constexpr size_t HS_SET_V = (size_t) NCARD * HS_SLOT_V;
constexpr size_t HS_PAYLOAD_BYTES = (size_t) 2 * HS_SET_V * sizeof(uint4);
constexpr size_t HS_FLAG_STRIDE_U32 = 32u;
constexpr size_t HS_FLAG_BYTES = (size_t) 2 * NCARD * HS_FLAG_STRIDE_U32 * sizeof(unsigned);
constexpr size_t HS_SYNC_BYTES = (size_t) 2 * 2 * HS_FLAG_STRIDE_U32 * sizeof(unsigned);
constexpr size_t HS_MAILBOX_BYTES = HS_PAYLOAD_BYTES + HS_FLAG_BYTES + HS_SYNC_BYTES;

template <int T> struct HcShardedDown {
    uint4 s_wq[HS_STAGES][HS_WARPS][2][32];     // TP4: 8,192 B (1 stage); TP2: 16,384 B (2 stages)
    uint16_t s_wd[HS_STAGES][16][HS_SL / 32];   // TP4:   512 B;           TP2:  1,024 B
    int8_t xq[T][HS_SL];                        // T * 512 B
    float xd[T][HS_SL / 32];                    // T *  64 B
    float red_ss[T][HS_WARPS];                  // T *  32 B
    float red_inj[T][HS_WARPS];                 // T *  32 B
};

template <typename FlagPtrFn>
__device__ __forceinline__ void hc_peer_emit_doorbells(const Ring& r, int g, unsigned htag, FlagPtrFn flag_ptr) {
    if constexpr (NCARD == 2) {
        const int d = g ^ 1;
        peer_st_release_u32(flag_ptr(r.peer_hc_pk[d], g), htag);
    } else {
        peer_fence_acq_rel_sys();
#pragma unroll
        for (int s = 1; s < NCARD; ++s) {
            const int d = peer_step_dst(g, s);
            peer_st_relaxed_u32(flag_ptr(r.peer_hc_pk[d], g), htag);
        }
    }
}

template <int T>
__global__ void __launch_bounds__(HS_DT, 2)
k_hc_sharded(HcArgs a, Ring r, const unsigned* __restrict__ tagp, int hc_call, int hotspin) {
    __shared__ __align__(16) union {
        HcShardedDown<T> dn;
        HcV3Up<T> up;
    } smem;
    __shared__ bool is_leader;
    auto& dn = smem.dn;
    auto& up = smem.up;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int g = r.card;
    const unsigned grid = gridDim.x;
    const uint64_t l2_ef_dn = hc_l2_evict_first_policy();

    // ---------------- Phase 1: Stream-Sharded Down (TP4: 1 stream = 4x less HBM; TP2: 2 streams = 2x less HBM)
    for (int vb = (int) blockIdx.x; vb < HS_BLOCKS; vb += (int) grid) {
        if (vb != (int) blockIdx.x) __syncthreads();
        const int sl = vb / HS_RG;
        const int grp = vb - sl * HS_RG;
        const int s_local = sl / HS_SPS;
        const int ss = sl - s_local * HS_SPS;
        const int c = g * HS_OWN + s_local;
        const int i0 = ss * HS_SL;
        const int col0 = c * N + i0;
        const int grp_row0 = grp * HS_RPG;

        // Compile-time constant slot 0 preload (avoids sm_120 ptxas [R+UR] LDGSTS descriptor bug)
        {
            const int r0 = grp_row0;
            const int rb = r0 + warp * 2;
            const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 0) * D + col0);
            const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 1) * D + col0);
            hc_cp16_evict(&dn.s_wq[0][warp][0][lane], w0 + lane, l2_ef_dn);
            hc_cp16_evict(&dn.s_wq[0][warp][1][lane], w1 + lane, l2_ef_dn);
            if (warp == 0) {
                const int dr = lane >> 1, dh = lane & 1;
                const uint16_t* wd_src = a.w_down.d + ((size_t) (r0 + dr) * D + col0) / 32 + dh * 8;
                hc_cp16_evict(&dn.s_wd[0][dr][dh * 8], wd_src, l2_ef_dn);
            }
            hc_cp_commit();
        }

        const bool do_inj = (a.w_inj != nullptr) && (grp < HC);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = p * HS_DT + t;
            const int blk = p * HS_WARPS + warp;
            const float wn = __ldg(a.w_norm + col0 + col);
            const float wi = do_inj ? bf(__ldg(a.w_inj + (size_t) grp * D + col0 + col)) : 0.f;
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                const float rv = rprime(a, k, c, i0 + col);
                if (grp == 0) {
                    const float vs = wsum(rv * rv);
                    if (lane == 0) dn.red_ss[k][warp] = (p == 0) ? vs : (dn.red_ss[k][warp] + vs);
                }
                const float xv = rv * wn;
                if (do_inj) {
                    const float vi = wsum(wi * xv);
                    if (lane == 0) dn.red_inj[k][warp] = (p == 0) ? vi : (dn.red_inj[k][warp] + vi);
                }
                q8_block(xv, &dn.xq[k][blk * 32], &dn.xd[k][blk]);
            }
        }
        hc_cp_wait0();
        __syncthreads();
        if (grp == 0 && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HS_WARPS; ++w) v += dn.red_ss[t][w];
            a.ssp[(size_t) t * HS_NS_OWN + sl] = v;
        }
        if (do_inj && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HS_WARPS; ++w) v += dn.red_inj[t][w];
            a.part[((size_t) sl * T + t) * H_ROWS + LR + grp] = v;
        }

        const int blk = lane >> 1;
        auto run_dn_stage_0 = [&]() {
            const int row_base = grp_row0 + warp * 2;
            const uint4 u0 = dn.s_wq[0][warp][0][lane];
            const uint4 u1 = dn.s_wq[0][warp][1][lane];
            const float sc0 = f16(dn.s_wd[0][warp * 2 + 0][blk]);
            const float sc1 = f16(dn.s_wd[0][warp * 2 + 1][blk]);
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                    const float xdk = dn.xd[k][blk];
                    const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                    const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                    if (lane == 0) {
                        a.part[((size_t) sl * T + k) * H_ROWS + row_base + 0] = v0;
                        a.part[((size_t) sl * T + k) * H_ROWS + row_base + 1] = v1;
                    }
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                    const float xdk = dn.xd[k][blk];
                    const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                    const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                    if (lane == 0) {
                        a.part[((size_t) sl * T + k) * H_ROWS + row_base + 0] = v0;
                        a.part[((size_t) sl * T + k) * H_ROWS + row_base + 1] = v1;
                    }
                }
            }
        };

        if constexpr (HS_STAGES == 1) {
            run_dn_stage_0();
        } else {
            // TP2: preload stage 1 (rows 16..31) overlapped behind stage 0 dp4a
            {
                const int r0 = grp_row0 + 16;
                const int rb = r0 + warp * 2;
                const uint4* w0 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 0) * D + col0);
                const uint4* w1 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) (rb + 1) * D + col0);
                hc_cp16_evict(&dn.s_wq[1][warp][0][lane], w0 + lane, l2_ef_dn);
                hc_cp16_evict(&dn.s_wq[1][warp][1][lane], w1 + lane, l2_ef_dn);
                if (warp == 0) {
                    const int dr = lane >> 1, dh = lane & 1;
                    const uint16_t* wd_src = a.w_down.d + ((size_t) (r0 + dr) * D + col0) / 32 + dh * 8;
                    hc_cp16_evict(&dn.s_wd[1][dr][dh * 8], wd_src, l2_ef_dn);
                }
                hc_cp_commit();
            }
            run_dn_stage_0();
            hc_cp_wait0();
            __syncthreads();
            {
                const int row_base = grp_row0 + 16 + warp * 2;
                const uint4 u0 = dn.s_wq[1][warp][0][lane];
                const uint4 u1 = dn.s_wq[1][warp][1][lane];
                const float sc0 = f16(dn.s_wd[1][warp * 2 + 0][blk]);
                const float sc1 = f16(dn.s_wd[1][warp * 2 + 1][blk]);
                if constexpr (T <= 8) {
#pragma unroll
                    for (int k = 0; k < T; ++k) {
                        const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                        const float xdk = dn.xd[k][blk];
                        const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                        const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                        if (lane == 0) {
                            a.part[((size_t) sl * T + k) * H_ROWS + row_base + 0] = v0;
                            a.part[((size_t) sl * T + k) * H_ROWS + row_base + 1] = v1;
                        }
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < T; ++k) {
                        const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][lane * 16]);
                        const float xdk = dn.xd[k][blk];
                        const float v0 = wsum(sc0 * xdk * (float) dot16i(u0, xv));
                        const float v1 = wsum(sc1 * xdk * (float) dot16i(u1, xv));
                        if (lane == 0) {
                            a.part[((size_t) sl * T + k) * H_ROWS + row_base + 0] = v0;
                            a.part[((size_t) sl * T + k) * H_ROWS + row_base + 1] = v1;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    // Compile-time constant slot0/slot1 preload helpers for Phase 3 (4 streams x 8 cols = 8,192 B int8 + 512 B scales)
    const uint64_t l2_ef_up = hc_l2_evict_first_policy();
    auto preload_up_0 = [&](int col_base) {
        const int cc = t >> 6, ui = t & 63;
        const size_t base_row = (size_t) cc * N + (size_t) col_base;
        const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + base_row * LR);
        uint4* dst = &up.s_wq[0][cc][0][0];
        hc_cp16_evict(dst + ui, wp + ui, l2_ef_up);
        hc_cp16_evict(dst + 64 + ui, wp + 64 + ui, l2_ef_up);
        if (warp == 0) {
            const int sc_c = lane >> 3, sc_d = lane & 7;
            const size_t srow = (size_t) sc_c * N + (size_t) col_base + sc_d;
            hc_cp16_evict(&up.s_wd[0][sc_c][sc_d][0], a.w_up.d + srow * (LR / 32), l2_ef_up);
        }
        hc_cp_commit();
    };
    auto preload_up_1 = [&](int col_base) {
        const int cc = t >> 6, ui = t & 63;
        const size_t base_row = (size_t) cc * N + (size_t) col_base;
        const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + base_row * LR);
        uint4* dst = &up.s_wq[1][cc][0][0];
        hc_cp16_evict(dst + ui, wp + ui, l2_ef_up);
        hc_cp16_evict(dst + 64 + ui, wp + 64 + ui, l2_ef_up);
        if (warp == 0) {
            const int sc_c = lane >> 3, sc_d = lane & 7;
            const size_t srow = (size_t) sc_c * N + (size_t) col_base + sc_d;
            hc_cp16_evict(&up.s_wd[1][sc_c][sc_d][0], a.w_up.d + srow * (LR / 32), l2_ef_up);
        }
        hc_cp_commit();
    };

    // Issue Phase 3 stage-0 w_up DMA NOW on every CTA so all ~557 KB hides behind Phase-1 tail + P2P exchange!
    if ((int) blockIdx.x < HS_BLOCKS) preload_up_0((int) blockIdx.x * HS_UPC);

    // ---------------- Phase 2: Last-arriving CTA executes P2P exchange + exact FP32 reduce (0 grid_sync!)
    const unsigned win_tag = *tagp;
    const unsigned htag = win_tag * 256u + (unsigned) (hc_call + 1);
    const int set = (int) ((win_tag + (unsigned) hc_call) & 1u);
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.hc_pk) + HS_PAYLOAD_BYTES + HS_FLAG_BYTES);
    unsigned* hc_done = sync_base + (size_t) (set * 2 + 0) * HS_FLAG_STRIDE_U32;
    unsigned* hc_go   = sync_base + (size_t) (set * 2 + 1) * HS_FLAG_STRIDE_U32;

    if (t == 0) {
        const unsigned arrived = local_atomic_add_acq_rel_gpu(hc_done, 1u);
        if (arrived == grid - 1u) {
            local_st_relaxed_gpu_u32(hc_done, 0u);
            is_leader = true;
        } else {
            is_leader = false;
        }
    }
    __syncthreads();

    if (is_leader) {
        // Compute rs for owned stream(s) into up.rs (disjoint from up.s_wq[0] / up.s_wd[0] DMA target!)
        if (t < T * HS_OWN) {
            const int k = t / HS_OWN, sl_idx = t - k * HS_OWN;
            float v = 0.f;
#pragma unroll
            for (int ss = 0; ss < HS_SPS; ++ss)
                v += __ldcg(a.ssp + (size_t) k * HS_NS_OWN + sl_idx * HS_SPS + ss);
            up.rs[k][g * HS_OWN + sl_idx] = rsqrtf(v / (float) N + a.eps);
        }
        __syncthreads();

        // Reduce owned 4-slice partials -> store local hc_pk & push to all peers via 16B peer_st_v4_u32
        const int total_v = T * HS_VEC_PER_TOK;
        const size_t my_base_v = (size_t) set * HS_SET_V + (size_t) g * HS_SLOT_V;
        for (int idx = t; idx < total_v; idx += HS_DT) {
            const int k = idx / HS_VEC_PER_TOK;
            const int vec = idx - k * HS_VEC_PER_TOK;
            uint4 u4;
            if (vec < HS_OWN * 65) {
                const int sl_idx = vec / 65;
                const int v = vec - sl_idx * 65;
                if (v == 64 && !a.w_inj) {
                    u4 = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int ss = 0; ss < HS_SPS; ++ss) {
                        const int sl = sl_idx * HS_SPS + ss;
                        const float4* sp = reinterpret_cast<const float4*>(a.part + ((size_t) sl * T + k) * H_ROWS + v * 4);
                        const float4 q = __ldcg(sp);
                        p.x += q.x;
                        p.y += q.y;
                        p.z += q.z;
                        p.w += q.w;
                    }
                    u4 = f4_to_u4(p);
                }
            } else {
                const float r0 = up.rs[k][g * HS_OWN + 0];
                const float r1 = (HS_OWN > 1) ? up.rs[k][g * HS_OWN + 1] : 0.f;
                u4 = f4_to_u4(make_float4(r0, r1, 0.f, 0.f));
            }
            const size_t off_v = my_base_v + (size_t) k * HS_VEC_PER_TOK + (size_t) vec;
            reinterpret_cast<uint4*>(r.hc_pk)[off_v] = u4;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_hc_pk[d]) + off_v, u4);
            }
        }
        __syncthreads();

        auto flag_ptr = [&](void* base, int src) -> unsigned* {
            return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + HS_PAYLOAD_BYTES)
                   + ((size_t) set * NCARD + (size_t) src) * HS_FLAG_STRIDE_U32;
        };
        if (t == 0) {
            hc_peer_emit_doorbells(r, g, htag, flag_ptr);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.hc_pk, src)) == htag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(a.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
        __syncthreads();

        if (!(*(const volatile unsigned*) a.err & 1u)) {
            const uint4* mine_set = reinterpret_cast<const uint4*>(r.hc_pk) + (size_t) set * HS_SET_V;
            if (t < T * NCARD) {
                const int k = t / NCARD, src = t - k * NCARD;
                if (src != g) {
                    const uint4 u = peer_ld_v4_u32(mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + HS_OWN * 65);
                    up.rs[k][src * HS_OWN + 0] = __uint_as_float(u.x);
                    if constexpr (HS_OWN > 1) up.rs[k][src * HS_OWN + 1] = __uint_as_float(u.y);
                }
            }
            __syncthreads();
            if (t < T * HC) a.ssp[t] = up.rs[t / HC][t % HC];

            // Exact FP32 reduction + silu + q8_block (0-ULP identical to k_hc_v3)
            for (int it = warp; it < T * (LR / 32); it += HS_WARPS) {
                const int k = it >> 3, blk = it & 7, r_idx = blk * 32 + lane;
                float sum = 0.f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) {
                    const int src = cc / HS_OWN, sl_idx = cc - src * HS_OWN;
                    const float* pp = reinterpret_cast<const float*>(
                        mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + (size_t) sl_idx * 65);
                    const float pv = (src == g) ? pp[r_idx] : peer_ld_f32_sys(pp + r_idx);
                    sum = fmaf(up.rs[k][cc], pv, sum);
                }
                q8_block(silu_(sum / (float) HC), a.loq + k * LR + blk * 32, a.lod + k * (LR / 32) + blk);
            }
            if (a.w_inj) {
                for (int k = warp; k < T; k += HS_WARPS) {
                    if (lane < HC) {
                        float sum = 0.f;
#pragma unroll
                        for (int cc = 0; cc < HC; ++cc) {
                            const int src = cc / HS_OWN, sl_idx = cc - src * HS_OWN;
                            const float* pp = reinterpret_cast<const float*>(
                                mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + (size_t) sl_idx * 65 + 64);
                            const float pv = (src == g) ? pp[lane] : peer_ld_f32_sys(pp + lane);
                            sum = fmaf(up.rs[k][cc], pv, sum);
                        }
                        a.inject[k * HC + lane] = sum;
                    }
                }
            }
        }
        __syncthreads();
        if (t == 0) local_st_release_gpu_u32(hc_go, htag);
    } else {
        if (t == 0) {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(hc_go) != htag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(a.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
    hc_cp_wait0();
    if (*(const volatile unsigned*) a.err & 1u) return;

    // Load loq / lod / rs from L2 (~304 B/tok) while w_up stage 0 is already hot in SMEM!
    if (t < T * HC) up.rs[t / HC][t % HC] = __ldcg(a.ssp + t);
    for (int e = t; e < T * LR / 4; e += HS_DT)
        reinterpret_cast<int*>(&up.lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += HS_DT)
        up.ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();

    // ---------------- Phase 3: 4-Stage Double-Buffered Up (identical to k_hc_v3, 32 cols/CTA = 1 exact q8_1 block)
    const int uj = t & 7, r_idx = t >> 3;
    const int r_cc = r_idx >> 3, r_dd = r_idx & 7;
    for (int vb = (int) blockIdx.x; vb < HS_BLOCKS; vb += (int) grid) {
        const int d0 = vb * HS_UPC;
        if (vb != (int) blockIdx.x) {
            preload_up_0(d0);
            hc_cp_wait0();
            __syncthreads();
        }
        auto run_up_stage = [&](int slot_idx, int stg) {
            const int col_off = stg * 8;
            const uint4 w0 = up.s_wq[slot_idx][r_cc][r_dd][uj];
            const uint4 w1 = up.s_wq[slot_idx][r_cc][r_dd][8 + uj];
            const float sc0 = f16(up.s_wd[slot_idx][r_cc][r_dd][uj >> 1]);
            const float sc1 = f16(up.s_wd[slot_idx][r_cc][r_dd][4 + (uj >> 1)]);
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) {
                        const int dc = d0 + col_off + r_dd;
                        const float rv = rprime(a, k, r_cc, dc);
                        if (a.bo) a.R[(size_t) k * D + r_cc * N + dc] = rv;
                        up.gs[k][r_cc][r_dd] = sigm(v) * (rv * __ldg(a.w_norm + r_cc * N + dc) * up.rs[k][r_cc]);
                    }
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) {
                        const int dc = d0 + col_off + r_dd;
                        const float rv = rprime(a, k, r_cc, dc);
                        if (a.bo) a.R[(size_t) k * D + r_cc * N + dc] = rv;
                        up.gs[k][r_cc][r_dd] = sigm(v) * (rv * __ldg(a.w_norm + r_cc * N + dc) * up.rs[k][r_cc]);
                    }
                }
            }
            __syncthreads();
            for (int e = t; e < T * 8; e += HS_DT) {
                const int col = e & 7, k = e >> 3;
                const float sum = (up.gs[k][0][col] + up.gs[k][1][col] + up.gs[k][2][col] + up.gs[k][3][col]) / (float) HC;
                a.mixed[(size_t) k * N + d0 + col_off + col] = sum;
                if (a.q8) up.mx[k][col_off + col] = sum;
            }
        };

        preload_up_1(d0 +  8); run_up_stage(0, 0); hc_cp_wait0(); __syncthreads();
        preload_up_0(d0 + 16); run_up_stage(1, 1); hc_cp_wait0(); __syncthreads();
        preload_up_1(d0 + 24); run_up_stage(0, 2); hc_cp_wait0(); __syncthreads();
        run_up_stage(1, 3);

        if (a.q8) {
            __syncthreads();
            for (int k = warp; k < T; k += HS_WARPS) {
                const float xi = up.mx[k][lane];
                const float amax = wmax(fabsf(xi)), sm = wsum(xi);
                const float dq = amax / 127.0f;
                block_q8_1& yq = a.q8[(size_t) k * (N / 32) + vb];
                const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
                yq.qs[lane] = qv;
                if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
                if (a.tq) {
                    a.tq[(size_t) k * N + vb * 32 + lane] = qv;
                    if (lane == 0) a.td[(size_t) k * (N / 32) + vb] = __half2float(__float2half(dq));
                }
            }
        }
        if (vb + (int) grid < HS_BLOCKS) __syncthreads();
    }
}

// ========================================================================================================
// MG14 v2: 0-ULP Direct-Register Stream-Sharded HC Kernel for T >= 3 (bit-exact with k_hc_v2!):
//   - 512-col slice geometry matching k_hc_v2's exact intra-slice q=0..3 fmaf + shfl_xor(1,2,4) order:
//       * TP4 (HS_OWN=1): 4 slices x 16 row-groups (16 rows/CTA: 128 lanes x 4 uint4/row) = 64 CTAs
//       * TP2 (HS_OWN=2): 8 slices x  8 row-groups (32 rows/CTA: 256 lanes x 4 uint4/row) = 64 CTAs
//   - Zero grid_sync (last-arriving CTA runs XOR P2P exchange + exact FP32 reduce -> st.release.gpu broadcast).
//   - Fast k_hc_v2-style direct-register Phase 3 (all 32 cols in parallel, 3 barriers vs 12+ in v3).
//   - LITERAL 0-ULP (0.000e+00, q8_diff=0) bit-identical to unsharded k_hc_v2! 0 B STACK / 0 B LOCAL.
// ========================================================================================================
template <int T>
__global__ void __launch_bounds__(HS_DT, 2)
k_hc_sharded_v2(HcArgs a, Ring r, const unsigned* __restrict__ tagp, int hc_call, int hotspin) {
    __shared__ __align__(16) union {
        HcV2Down<T> dn;
        HcV2Up<T> up;
    } smem;
    __shared__ bool is_leader;
    auto& dn = smem.dn;
    auto& up = smem.up;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int g = r.card;
    const unsigned grid = gridDim.x;

    // ---------------- Phase 1: 512-col Stream-Sharded Down (exact k_hc_v2 order -> 0-ULP bit-identical!)
    for (int vb = (int) blockIdx.x; vb < HS_BLOCKS; vb += (int) grid) {
        if (vb != (int) blockIdx.x) __syncthreads();
        const int sl = vb / HS_RG;
        const int grp = vb - sl * HS_RG;
        const int s_local = sl / HS_SPS;
        const int ss = sl - s_local * HS_SPS;
        const int c = g * HS_OWN + s_local;
        const int i0 = ss * HS_SL;
        const int col0 = c * N + i0;
        const int grp_row0 = grp * HS_RPG;
        const bool do_inj = (a.w_inj != nullptr) && (grp < HC);

#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int col = p * HS_DT + t;
            const int blk = p * HS_WARPS + warp;
            const float wn = __ldg(a.w_norm + col0 + col);
            const float wi = do_inj ? bf(__ldg(a.w_inj + (size_t) grp * D + col0 + col)) : 0.f;
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float rv = rprime(a, k, c, i0 + col);
                if (grp == 0) {
                    const float vs = wsum(rv * rv);
                    if (lane == 0) dn.red_ss[k][warp] = (p == 0) ? vs : (dn.red_ss[k][warp] + vs);
                }
                const float xv = rv * wn;
                if (do_inj) {
                    const float vi = wsum(wi * xv);
                    if (lane == 0) dn.red_inj[k][warp] = (p == 0) ? vi : (dn.red_inj[k][warp] + vi);
                }
                q8_block(xv, &dn.xq[k][blk * 32], &dn.xd[k][blk]);
            }
        }
        __syncthreads();
        if (grp == 0 && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HS_WARPS; ++w) v += dn.red_ss[t][w];
            a.ssp[(size_t) t * HS_NS_OWN + sl] = v;
        }
        if (do_inj && t < T) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < HS_WARPS; ++w) v += dn.red_inj[t][w];
            a.part[((size_t) sl * T + t) * H_ROWS + LR + grp] = v;
        }

        // Exact k_hc_v2 dot loop: 8 lanes/row (q=0..3, ch=q*8+j, fmaf, shfl_xor 1/2/4) -> 0-ULP identical!
        const int j = t & 7, rlocal = t >> 3;
        if (rlocal < HS_RPG) {
            const int row = grp_row0 + rlocal;
            const uint4* wp = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) row * D + col0);
            const uint16_t* wd = a.w_down.d + ((size_t) row * D + col0) / 32;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int ch = q * 8 + j;
                const int blk = ch >> 1;
                const uint4 u = __ldg(wp + ch);
                const float sc = f16(__ldg(wd + blk));
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 xv = *reinterpret_cast<const int4*>(&dn.xq[k][ch * 16]);
                    acc[k] = fmaf(sc * dn.xd[k][blk], (float) dot16i(u, xv), acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float v = acc[k];
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                if (j == 0) a.part[((size_t) sl * T + k) * H_ROWS + row] = v;
            }
        }
    }
    __syncthreads();

    // ---------------- Phase 2: Last-arriving CTA runs XOR exact-FP32 P2P exchange + reduce (0 grid_sync!)
    const unsigned win_tag = *tagp;
    const unsigned htag = win_tag * 256u + (unsigned) (hc_call + 1);
    const int set = (int) ((win_tag + (unsigned) hc_call) & 1u);
    unsigned* sync_base = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(r.hc_pk) + HS_PAYLOAD_BYTES + HS_FLAG_BYTES);
    unsigned* hc_done = sync_base + (size_t) (set * 2 + 0) * HS_FLAG_STRIDE_U32;
    unsigned* hc_go   = sync_base + (size_t) (set * 2 + 1) * HS_FLAG_STRIDE_U32;

    if (t == 0) {
        const unsigned arrived = local_atomic_add_acq_rel_gpu(hc_done, 1u);
        if (arrived == grid - 1u) {
            local_st_relaxed_gpu_u32(hc_done, 0u);
            is_leader = true;
        } else {
            is_leader = false;
        }
    }
    __syncthreads();

    if (is_leader) {
        if (t < T * HS_OWN) {
            const int k = t / HS_OWN, sl_idx = t - k * HS_OWN;
            float v = 0.f;
#pragma unroll
            for (int ss = 0; ss < HS_SPS; ++ss)
                v += __ldcg(a.ssp + (size_t) k * HS_NS_OWN + sl_idx * HS_SPS + ss);
            up.rs[k][g * HS_OWN + sl_idx] = rsqrtf(v / (float) N + a.eps);
        }
        __syncthreads();

        const int total_v = T * HS_VEC_PER_TOK;
        const size_t my_base_v = (size_t) set * HS_SET_V + (size_t) g * HS_SLOT_V;
        for (int idx = t; idx < total_v; idx += HS_DT) {
            const int k = idx / HS_VEC_PER_TOK;
            const int vec = idx - k * HS_VEC_PER_TOK;
            uint4 u4;
            if (vec < HS_OWN * 65) {
                const int sl_idx = vec / 65;
                const int v = vec - sl_idx * 65;
                if (v == 64 && !a.w_inj) {
                    u4 = make_uint4(0u, 0u, 0u, 0u);
                } else {
                    float4 p = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int ss = 0; ss < HS_SPS; ++ss) {
                        const int sl = sl_idx * HS_SPS + ss;
                        const float4* sp = reinterpret_cast<const float4*>(a.part + ((size_t) sl * T + k) * H_ROWS + v * 4);
                        const float4 q = __ldcg(sp);
                        p.x += q.x;
                        p.y += q.y;
                        p.z += q.z;
                        p.w += q.w;
                    }
                    u4 = f4_to_u4(p);
                }
            } else {
                const float r0 = up.rs[k][g * HS_OWN + 0];
                const float r1 = (HS_OWN > 1) ? up.rs[k][g * HS_OWN + 1] : 0.f;
                u4 = f4_to_u4(make_float4(r0, r1, 0.f, 0.f));
            }
            const size_t off_v = my_base_v + (size_t) k * HS_VEC_PER_TOK + (size_t) vec;
            reinterpret_cast<uint4*>(r.hc_pk)[off_v] = u4;
#pragma unroll
            for (int s = 1; s < NCARD; ++s) {
                const int d = peer_step_dst(g, s);
                peer_st_v4_u32(reinterpret_cast<uint4*>(r.peer_hc_pk[d]) + off_v, u4);
            }
        }
        __syncthreads();

        auto flag_ptr = [&](void* base, int src) -> unsigned* {
            return reinterpret_cast<unsigned*>(reinterpret_cast<char*>(base) + HS_PAYLOAD_BYTES)
                   + ((size_t) set * NCARD + (size_t) src) * HS_FLAG_STRIDE_U32;
        };
        if (t == 0) {
            hc_peer_emit_doorbells(r, g, htag, flag_ptr);
            const long long t0 = clock64();
            unsigned pending = ((1u << NCARD) - 1u) & ~(1u << g);
            int spin = 0;
            while (pending) {
#pragma unroll
                for (int s = 1; s < NCARD; ++s) {
                    const int src = peer_step_dst(g, s);
                    if ((pending & (1u << src)) && peer_ld_acquire_u32(flag_ptr(r.hc_pk, src)) == htag) {
                        pending &= ~(1u << src);
                    }
                }
                if (!pending) break;
                if (clock64() - t0 > 4000000000LL) {
                    atomicOr(a.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
        __syncthreads();

        if (!(*(const volatile unsigned*) a.err & 1u)) {
            const uint4* mine_set = reinterpret_cast<const uint4*>(r.hc_pk) + (size_t) set * HS_SET_V;
            if (t < T * NCARD) {
                const int k = t / NCARD, src = t - k * NCARD;
                if (src != g) {
                    const uint4 u = peer_ld_v4_u32(mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + HS_OWN * 65);
                    up.rs[k][src * HS_OWN + 0] = __uint_as_float(u.x);
                    if constexpr (HS_OWN > 1) up.rs[k][src * HS_OWN + 1] = __uint_as_float(u.y);
                }
            }
            __syncthreads();
            if (t < T * HC) a.ssp[t] = up.rs[t / HC][t % HC];

            for (int it = warp; it < T * (LR / 32); it += HS_WARPS) {
                const int k = it >> 3, blk = it & 7, r_idx = blk * 32 + lane;
                float sum = 0.f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) {
                    const int src = cc / HS_OWN, sl_idx = cc - src * HS_OWN;
                    const float* pp = reinterpret_cast<const float*>(
                        mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + (size_t) sl_idx * 65);
                    const float pv = (src == g) ? pp[r_idx] : peer_ld_f32_sys(pp + r_idx);
                    sum = fmaf(up.rs[k][cc], pv, sum);
                }
                q8_block(silu_(sum / (float) HC), a.loq + k * LR + blk * 32, a.lod + k * (LR / 32) + blk);
            }
            if (a.w_inj) {
                for (int k = warp; k < T; k += HS_WARPS) {
                    if (lane < HC) {
                        float sum = 0.f;
#pragma unroll
                        for (int cc = 0; cc < HC; ++cc) {
                            const int src = cc / HS_OWN, sl_idx = cc - src * HS_OWN;
                            const float* pp = reinterpret_cast<const float*>(
                                mine_set + (size_t) src * HS_SLOT_V + (size_t) k * HS_VEC_PER_TOK + (size_t) sl_idx * 65 + 64);
                            const float pv = (src == g) ? pp[lane] : peer_ld_f32_sys(pp + lane);
                            sum = fmaf(up.rs[k][cc], pv, sum);
                        }
                        a.inject[k * HC + lane] = sum;
                    }
                }
            }
        }
        __syncthreads();
        if (t == 0) local_st_release_gpu_u32(hc_go, htag);
    } else {
        if (t == 0) {
            const long long t0 = clock64();
            int spin = 0;
            while (local_ld_acquire_gpu_u32(hc_go) != htag) {
                if (clock64() - t0 > 4500000000LL) {
                    atomicOr(a.err, 1u);
                    break;
                }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                if (++spin > hotspin) __nanosleep(32);
#endif
            }
        }
    }
    __syncthreads();
    if (*(const volatile unsigned*) a.err & 1u) return;

    if (t < T * HC) up.rs[t / HC][t % HC] = __ldcg(a.ssp + t);
    for (int e = t; e < T * LR / 4; e += HS_DT)
        reinterpret_cast<int*>(&up.lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += HS_DT)
        up.ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();

    // ---------------- Phase 3: Direct-Register Up (identical to k_hc_v2: all 32 cols in parallel!)
    const int uj = t & 7, udd = t >> 3;
    for (int vb = (int) blockIdx.x; vb < HS_BLOCKS; vb += (int) grid) {
        if (vb != (int) blockIdx.x) __syncthreads();
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const size_t urow = (size_t) cc * N + (size_t) vb * H2_UPC + udd;
            const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR);
            const uint4 w0 = __ldg(wp + uj);
            const uint4 w1 = __ldg(wp + 8 + uj);
            const float sc0 = f16(__ldg(a.w_up.d + urow * (LR / 32) + (uj >> 1)));
            const float sc1 = f16(__ldg(a.w_up.d + urow * (LR / 32) + 4 + (uj >> 1)));
            if constexpr (T <= 8) {
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) up.gs[k][cc][udd] = v;
                }
            } else {
#pragma unroll 1
                for (int k = 0; k < T; ++k) {
                    const int4 x0 = *reinterpret_cast<const int4*>(&up.lq[k][uj * 16]);
                    const int4 x1 = *reinterpret_cast<const int4*>(&up.lq[k][128 + uj * 16]);
                    float v = fmaf(sc0 * up.ld[k][uj >> 1], (float) dot16i(w0, x0),
                                   sc1 * up.ld[k][4 + (uj >> 1)] * (float) dot16i(w1, x1));
#pragma unroll
                    for (int o = 1; o < 8; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                    if (uj == 0) up.gs[k][cc][udd] = v;
                }
            }
        }
        __syncthreads();
        const int b = vb;
        for (int e = t; e < T * HC * H2_UPC; e += HS_DT) {
            const int col = e & (H2_UPC - 1), cc = (e / H2_UPC) & (HC - 1), k = e / (H2_UPC * HC), dc = b * H2_UPC + col;
            const float rv = rprime(a, k, cc, dc);
            if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
            up.gs[k][cc][col] = sigm(up.gs[k][cc][col]) * (rv * __ldg(a.w_norm + cc * N + dc) * up.rs[k][cc]);
        }
        __syncthreads();
        for (int e = t; e < T * H2_UPC; e += HS_DT) {
            const int col = e & (H2_UPC - 1), k = e / H2_UPC;
            const float sum = (up.gs[k][0][col] + up.gs[k][1][col] + up.gs[k][2][col] + up.gs[k][3][col]) / (float) HC;
            a.mixed[(size_t) k * N + b * H2_UPC + col] = sum;
            up.ms[k][col] = sum;
        }
        if (a.q8) {
            __syncthreads();
            for (int k = warp; k < T; k += HS_WARPS) {
                const float xi = up.ms[k][lane];
                const float amax = wmax(fabsf(xi)), sm = wsum(xi);
                const float dq = amax / 127.0f;
                block_q8_1& yq = a.q8[(size_t) k * (N / 32) + b];
                const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
                yq.qs[lane] = qv;
                if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
                if (a.tq) {
                    a.tq[(size_t) k * N + b * 32 + lane] = qv;
                    if (lane == 0) a.td[(size_t) k * (N / 32) + b] = __half2float(__float2half(dq));
                }
            }
        }
    }
}

}  // namespace
#endif

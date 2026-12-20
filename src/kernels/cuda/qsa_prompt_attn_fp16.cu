// src/kernels/cuda/qsa_prompt_attn_fp16.cu - FP16/Q4/NVFP4-fallback & Volta sm_70 QSA prompt attention TU.
#include "qsa_prompt_attn_common.cuh"

#if !defined(__HIPCC__)
namespace slender::kernels {
namespace {
template <int G, int KV_MODE, bool PF = false, bool GATE = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap, const float* __restrict__ qf = nullptr,
                                                              uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = ids[c0 + c];
        const long long page = (long long) p.page_table[cell / page_size];
        return (page * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const int c = t / 4, g = t % 4;
            const long long r = row_of(c0, c);
            pa = r >= 0 ? __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g])) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            __syncthreads();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[t / 4][t % 4] = pa;
            S.vs[t / 4][t % 4] = pb;
            __syncthreads();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[t] = r;
        }
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 5) {
            // NVFP4 K and V: one (K or V, cell, 16-elem micro-block) per item.
            // 2 * E2M1 in {-12..12} enters SMEM as exact int8_t; scale 0.5 * ue4m3(d[b]) goes to ks/vs.
            constexpr int BLKS = HD / QK_NVFP4;
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 unpacked = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const Nvfp4KvRow* row_ptr = reinterpret_cast<const Nvfp4KvRow*>(
                        (kv == 0 ? p.k_nvfp4 : p.v_nvfp4) + r * (long long) sizeof(Nvfp4KvRow));
                    d = 0.5f * nvfp4_ue4m3_to_f32(__ldg(&row_ptr->d[b]));
                    const uint2 q8 = __ldg(reinterpret_cast<const uint2*>(row_ptr->qs + b * 8));
                    uint32_t out_w[4];
                    const uint32_t words[2] = {q8.x, q8.y};
#pragma unroll
                    for (int wi = 0; wi < 2; ++wi) {
                        const uint32_t w = words[wi];
                        out_w[2 * wi] = (uint32_t) (uint8_t) nvfp4_e2m1_x2_i8(w & 15u)
                                      | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 4) & 15u) << 8)
                                      | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 8) & 15u) << 16)
                                      | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 12) & 15u) << 24);
                        out_w[2 * wi + 1] = (uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 16) & 15u)
                                          | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 20) & 15u) << 8)
                                          | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 24) & 15u) << 16)
                                          | ((uint32_t) (uint8_t) nvfp4_e2m1_x2_i8((w >> 28) & 15u) << 24);
                    }
                    unpacked = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK_NVFP4] : &S.kv.v[c][b * QK_NVFP4];
                *reinterpret_cast<uint4*>(dst) = unpacked;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        __syncthreads();
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
            vdown_g[gi] = vmax * (1.0f / 16384.0f);
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4 || KV_MODE == 5) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    __syncthreads();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        if constexpr (GATE) {
            const int h0 = kvh * G + gid;
            const size_t qf0 = (size_t) qi * n_head * 2 * HD + (size_t) h0 * 2 * HD + HD + d;
            const size_t o0 = (size_t) qi * ld16 + (size_t) h0 * HD + d;
            o16[o0] = gate_f16(acc[j][0] * i0, qf[qf0]);
            o16[o0 + 1] = gate_f16(acc[j][1] * i0, qf[qf0 + 1]);
            if constexpr (G > 8) {
                if (gid + 8 < G) {
                    const int h1 = kvh * G + gid + 8;
                    const size_t qf1 = (size_t) qi * n_head * 2 * HD + (size_t) h1 * 2 * HD + HD + d;
                    const size_t o1 = (size_t) qi * ld16 + (size_t) h1 * HD + d;
                    o16[o1] = gate_f16(acc[j][2] * i1, qf[qf1]);
                    o16[o1 + 1] = gate_f16(acc[j][3] * i1, qf[qf1 + 1]);
                }
            }
        } else {
            *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
            if constexpr (G > 8) {
                if (gid + 8 < G)
                    *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
            }
        }
    }
}

template <int G, int KV_MODE, bool PF = false, bool GATE = false>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
            const float* qf = nullptr, uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    static bool attr[64] = {};   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE, PF>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<G, KV_MODE, PF, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<G, KV_MODE, PF, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
            GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ========================================================================================================
// WAVE-2 PILLAR F02: Lossless 16Q / 8Q Block-Union + L2-Swizzled KV-Stripe FP16 Prompt Attention (sm_80+)
//   - G = 8 (Qwen4-35B-A3B): NWARPS warps x (2 queries/warp x 8 heads = 16 FULL M-rows per mma.m16n8k16!)
//   - NWARPS = 8 -> 16Q/CTA (256 threads), NWARPS = 4 -> 8Q/CTA (128 threads), exact 16-bit membership mask
//   - Double-buffered ping-pong cp.async.cg K/V staging + XOR-swizzled ldmatrix.x4(.trans)
//   - Register-native online softmax (ZERO S.p SMEM, ZERO softmax __syncthreads) + 2-term FP16 Q & P (< 3e-6 vs FP64!)
//   - L2-swizzled KV-stripe scheduling (20 MiB stripes on 5060 Ti 32 MiB L2; 32 MiB on 4070 Ti 48 MiB L2)
// ========================================================================================================
constexpr int FP16U_CH = 32;
constexpr int FP16U_WIN = 256;   // 256 4-cell blocks = 1024 cells per streaming union window
constexpr int FP16U_QGRP = 8;    // 8 queries / CTA = 4 query-pairs x 2 Split-D warps (each pair = 16 full M-rows!)
constexpr int FP16U_WARPS = 8;   // 256 threads/CTA, 2 CTAs/SM -> 16 warps/SM = 16 queries/SM in flight!

struct UnionFp16 {
    uint32_t bmask[FP16U_WIN][2];         // 2,048 B: sub 0,1 in [0], sub 2,3 in [1] (8 bits/sub, 16-bit slots)
    uint16_t act_off[FP16U_WIN * 4];      // 2,048 B
    uint16_t act_qmask[FP16U_WIN * 4];    // 2,048 B
    uint16_t chunk_qm[FP16U_CH];          //    64 B
    int32_t u_row[2][FP16U_CH];           //   256 B
    uint32_t u_qmask[2][FP16U_QGRP];      //    64 B
    int32_t u_cur[FP16U_QGRP];            //    32 B
    int32_t u_end[FP16U_QGRP];            //    32 B
    int32_t u_len[FP16U_QGRP];            //    32 B
    int32_t w_tmp[FP16U_WARPS];           //    32 B
    int32_t u_b0, u_total, u_pos, dense_flag, nmax, cta_max_cell;
};

struct SmemFp16Union {
    uint16_t k[FP16U_CH][HD];             // 16,384 B (XOR-swizzled 16B chunks)
    uint16_t v[FP16U_CH][HD];             // 16,384 B (XOR-swizzled 16B chunks)
    uint32_t xchg[4][18][32];             //  9,216 B: Split-D pair exchange (sc[16] -> ph[8]+pl[8]+alpha[2], 0 bank conflicts!)
    UnionFp16 U;                          //  ~6.6 KiB
};
static_assert(sizeof(SmemFp16Union) <= 50176, "SmemFp16Union fits <= 49 KiB (2 CTAs/SM on Ampere/Ada/Blackwell!)");

template <int Q_PER_PAIR>
__device__ __forceinline__ void fp16u_fill_window(UnionFp16& U, const int32_t* ids0, const int32_t* ids1,
                                                  int t, int warp, int lane) {
    constexpr int NT = FP16U_WARPS * 32;
    constexpr int Q_GRP = 4 * Q_PER_PAIR;
    const int pair = warp >> 1, d_half = warp & 1;
    if (d_half == 0 && lane == 0) {
#pragma unroll
        for (int qr = 0; qr < Q_PER_PAIR; ++qr) {
            const int q = pair * Q_PER_PAIR + qr;
            const int32_t* q_ids = (qr == 0) ? ids0 : ids1;
            const int c = U.u_cur[q], e = U.u_end[q];
            U.w_tmp[q] = (c < e) ? (__ldg(q_ids + c) >> 2) : 0x7fffffff;
        }
    }
    for (int i = t; i < FP16U_WIN * 2; i += NT) U.bmask[i >> 1][i & 1] = 0u;
    __syncthreads();
    int b0 = 0x7fffffff;
#pragma unroll
    for (int i = 0; i < Q_GRP; ++i) b0 = min(b0, U.w_tmp[i]);
    if (b0 == 0x7fffffff) {
        if (t == 0) { U.u_total = 0; U.u_pos = 0; }
        __syncthreads();
        return;
    }
    const int lim_cell = (b0 + FP16U_WIN) * 4;
    if (d_half == 0) {
#pragma unroll
        for (int qr = 0; qr < Q_PER_PAIR; ++qr) {
            const int q = pair * Q_PER_PAIR + qr;
            const int32_t* q_ids = (qr == 0) ? ids0 : ids1;
            int cur = U.u_cur[q];
            const int end = U.u_end[q];
            while (cur < end) {
                const int idx = cur + lane;
                const int cell = (idx < end) ? __ldg(q_ids + idx) : 0x7fffffff;
                const bool in_win = cell < lim_cell;
                const uint32_t ball = __ballot_sync(0xffffffffu, in_win);
                if (ball == 0u) break;
                if (in_win) {
                    const int blk = (cell >> 2) - b0;
                    const int sub = cell & 3;
                    atomicOr(&U.bmask[blk][sub >> 1], 1u << (((sub & 1) << 4) + q));
                }
                const int adv = __popc(ball);
                cur += adv;
                if (adv < 32) break;
            }
            if (lane == 0) U.u_cur[q] = cur;
        }
    }
    __syncthreads();

    const uint32_t bm0 = U.bmask[t][0];
    const uint32_t bm1 = U.bmask[t][1];
    const int cnt = (int) ((bm0 & 0xffffu) != 0u) + (int) ((bm0 >> 16) != 0u)
                  + (int) ((bm1 & 0xffffu) != 0u) + (int) ((bm1 >> 16) != 0u);
    int x = cnt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) U.w_tmp[warp] = x;
    __syncthreads();
    int wb = 0, total = 0;
#pragma unroll
    for (int i = 0; i < FP16U_WARPS; ++i) {
        if (i < warp) wb += U.w_tmp[i];
        total += U.w_tmp[i];
    }
    int out_p = wb + x - cnt;
    const uint16_t qm[4] = {
        (uint16_t) (bm0 & 0xffffu), (uint16_t) (bm0 >> 16),
        (uint16_t) (bm1 & 0xffffu), (uint16_t) (bm1 >> 16)
    };
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (qm[r] != 0u) {
            U.act_off[out_p] = (uint16_t) (t * 4 + r);
            U.act_qmask[out_p] = qm[r];
            ++out_p;
        }
    }
    if (t == 0) {
        U.u_b0 = b0;
        U.u_total = total;
        U.u_pos = 0;
    }
    __syncthreads();
}

template <int Q_PER_PAIR>
__device__ __forceinline__ int fp16u_prepare_chunk(UnionFp16& U, int st, int stripe_lo,
                                                   const int32_t* page_table, const int32_t* ids0, const int32_t* ids1,
                                                   int n_kv_heads, int kvh, int page_size, int t, int warp, int lane) {
    constexpr int Q_GRP = 4 * Q_PER_PAIR;
    auto row_of = [&](int cell) -> int32_t {
        if (cell < 0) return -1;
        const int32_t page = __ldg(page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    if (U.dense_flag != 0) {
        const int nmax = U.nmax;
        const int c_rel = U.u_pos * FP16U_CH;
        if (c_rel >= nmax) return 0;
        if (warp == 0) {
            const int32_t r = (c_rel + lane < nmax) ? row_of(stripe_lo + c_rel + lane) : -1;
            U.u_row[st][lane] = r;
            const uint32_t vm = __ballot_sync(0xffffffffu, r >= 0);
            if (lane < Q_GRP) {
                const int rem = U.u_len[lane] - c_rel;
                const uint32_t qm = (rem >= 32) ? 0xffffffffu : (rem > 0 ? ((1u << rem) - 1u) : 0u);
                U.u_qmask[st][lane] = qm & vm;
            }
        }
        __syncthreads();
        if (t == 0) U.u_pos += 1;
        __syncthreads();
        return min(FP16U_CH, nmax - c_rel);
    }
    int filled = 0;
    while (filled < FP16U_CH) {
        if (U.u_pos >= U.u_total) {
            fp16u_fill_window<Q_PER_PAIR>(U, ids0, ids1, t, warp, lane);
            if (U.u_total == 0) break;
        }
        const int avail = U.u_total - U.u_pos;
        const int take = min(FP16U_CH - filled, avail);
        if (warp == 0 && lane < take) {
            const int idx = U.u_pos + lane;
            const int cell = U.u_b0 * 4 + (int) U.act_off[idx];
            const int32_t r = row_of(cell);
            U.u_row[st][filled + lane] = r;
            U.chunk_qm[filled + lane] = (r >= 0) ? U.act_qmask[idx] : (uint16_t) 0;
        }
        __syncthreads();
        if (t == 0) U.u_pos += take;
        filled += take;
        __syncthreads();
    }
    if (warp == 0) {
        if (lane >= filled) {
            U.u_row[st][lane] = -1;
            U.chunk_qm[lane] = 0;
        }
        __syncwarp();
        const uint16_t qm_l = U.chunk_qm[lane];
#pragma unroll
        for (int q = 0; q < Q_GRP; ++q) {
            const uint32_t m = __ballot_sync(0xffffffffu, ((qm_l >> q) & 1u) != 0u);
            if (lane == 0) U.u_qmask[st][q] = m;
        }
    }
    __syncthreads();
    return filled;
}

__device__ __forceinline__ void fp16u_stage_plane(uint16_t (*dst)[HD], const uint16_t* pool,
                                                  const int32_t* rows, int t) {
    constexpr int NT = FP16U_WARPS * 32;
    constexpr int TOTAL = FP16U_CH * (HD / 8);  // 32 * 32 = 1024 16B transfers -> 4 per thread
#pragma unroll
    for (int idx = t; idx < TOTAL; idx += NT) {
        const int cell = idx >> 5;
        const int c8 = idx & 31;
        const int c8_swz = c8 ^ (cell & 7);
        const int32_t rr = rows[cell];
        const bool ok = rr >= 0;
        const size_t off = ok ? ((size_t) rr * HD + (size_t) c8 * 8u) : 0u;
        pa_cp_async16_pred(&dst[cell][c8_swz * 8], pool + off, ok);
    }
}

__device__ __forceinline__ void fp16u_split2_p(float e, uint16_t& hi_u, uint16_t& lo_u) {
    const float es = e * 16384.0f;
    const __half h = __float2half_rn(es);
    const __half l = __float2half_rn((es - __half2float(h)) * 2048.0f);
    hi_u = __half_as_ushort(h);
    lo_u = __half_as_ushort(l);
}

template <int G, bool GATE, bool STRIPED>
__global__ void __launch_bounds__(FP16U_WARPS * 32, 1)
prompt_attn_fp16_union_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ steps, int n_kv_heads, int kvh_arg, int page_size,
                              float scale_log2, float* __restrict__ attn, int cap, int n_q,
                              const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16,
                              bool dense_fast, int stripe_lo, int stripe_hi,
                              float* __restrict__ stripe_acc, float2* __restrict__ stripe_ml) {
#if !SLENDER_PA_SM80
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) kvh_arg; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) n_q; (void) qf; (void) o16; (void) ld16;
    (void) dense_fast; (void) stripe_lo; (void) stripe_hi; (void) stripe_acc; (void) stripe_ml;
    __trap();
#else
    constexpr int Q_PER_PAIR = (G == 8) ? 2 : 1;
    constexpr int Q_GRP = 4 * Q_PER_PAIR;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemFp16Union& S = *reinterpret_cast<SmemFp16Union*>(smem_raw);
    const int group_blk = (int) blockIdx.x;
    const int kvh = STRIPED ? kvh_arg : (int) blockIdx.y;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int pair = warp >> 1, d_half = warp & 1;   // 4 pairs x 2 Split-D warps (each warp owns 128 dims!)
    const int d_off = d_half * 128;
    const int gid = lane >> 2, tig = lane & 3;
    const int qi0 = group_blk * Q_GRP + pair * Q_PER_PAIR;
    const int qi1 = (G == 8) ? (qi0 + 1) : qi0;
    const int hl0 = gid;
    const int hl1 = (G == 8) ? gid : (8 + gid);
    const bool has0 = qi0 < n_q;
    const bool has1 = (G == 8) ? (qi1 < n_q) : ((qi0 < n_q) && (hl1 < G));
    const int n_head = n_kv_heads * G;
    const int32_t* ids0 = has0 ? (ids + (size_t) qi0 * cap) : nullptr;
    const int32_t* ids1 = (G == 8 && (qi1 < n_q)) ? (ids + (size_t) qi1 * cap) : nullptr;

    // 1. Inspect max cell across this CTA's queries for zero-sync stripe early-exit!
    if (d_half == 0 && lane == 0) {
#pragma unroll
        for (int qr = 0; qr < Q_PER_PAIR; ++qr) {
            const int q_idx_l = pair * Q_PER_PAIR + qr;
            const int qi_q = (qr == 0) ? qi0 : qi1;
            const int32_t* q_ids = (qr == 0) ? ids0 : ids1;
            const int nq_w = (qi_q < n_q) ? __ldg(steps + (size_t) qi_q * kStepCount + kStepWidth) : 0;
            S.U.u_end[q_idx_l] = nq_w;
            S.U.w_tmp[q_idx_l] = (nq_w > 0) ? __ldg(q_ids + nq_w - 1) : -1;
        }
    }
    __syncthreads();
    if (t == 0) {
        int mc = -1;
#pragma unroll
        for (int i = 0; i < Q_GRP; ++i) mc = max(mc, S.U.w_tmp[i]);
        S.U.cta_max_cell = mc;
    }
    __syncthreads();
    const int cta_max = S.U.cta_max_cell;
    if constexpr (STRIPED) {
        if (stripe_lo > 0 && cta_max < stripe_lo) return;
    }
    const bool is_first = !STRIPED || (stripe_lo == 0);
    const bool is_last = !STRIPED || (cta_max < stripe_hi);

    // 2. Stripe-bounded [lo_i, hi_i) cursors + dense fast-path detection.
    if (d_half == 0 && lane == 0) {
#pragma unroll
        for (int qr = 0; qr < Q_PER_PAIR; ++qr) {
            const int q_idx_l = pair * Q_PER_PAIR + qr;
            const int32_t* q_ids = (qr == 0) ? ids0 : ids1;
            const int n_tot = S.U.u_end[q_idx_l];
            int lo_i = 0, hi_i = n_tot;
            if constexpr (STRIPED) {
                if (!is_first && n_tot > 0) lo_i = pa_lower_bound_ids(q_ids, n_tot, stripe_lo);
                if (!is_last && n_tot > 0)  hi_i = pa_lower_bound_ids(q_ids, n_tot, stripe_hi);
            }
            if (hi_i < lo_i) hi_i = lo_i;
            S.U.u_cur[q_idx_l] = lo_i;
            S.U.u_end[q_idx_l] = hi_i;
            const int len = hi_i - lo_i;
            S.U.u_len[q_idx_l] = len;
            const bool my_dense = (len == 0) ||
                (__ldg(q_ids + lo_i) == stripe_lo && __ldg(q_ids + hi_i - 1) == stripe_lo + len - 1);
            S.U.w_tmp[q_idx_l] = (dense_fast && my_dense) ? 1 : 0;
        }
    }
    __syncthreads();
    if (t == 0) {
        int df = 1, nm = 0;
#pragma unroll
        for (int i = 0; i < Q_GRP; ++i) {
            df &= S.U.w_tmp[i];
            if (S.U.u_len[i] > nm) nm = S.U.u_len[i];
        }
        S.U.dense_flag = df;
        S.U.nmax = nm;
        S.U.u_b0 = 0;
        S.U.u_total = 0;
        S.U.u_pos = 0;
    }
    __syncthreads();

    // 3. Per-half power-of-2 prescale for q0 & q1 (128 dims per warp -> exact 22-bit hi+lo FP16 split!)
    float qm0 = 0.0f, qm1 = 0.0f;
    {
        const float* q0_p = has0 ? (q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD + (size_t) hl0 * HD + d_off) : nullptr;
        const float* q1_p = has1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD + (size_t) hl1 * HD + d_off) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16 + 2 * tig;
            if (q0_p != nullptr) {
                const float2 a = *reinterpret_cast<const float2*>(q0_p + d0);
                const float2 b = *reinterpret_cast<const float2*>(q0_p + d0 + 8);
                qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            }
            if (q1_p != nullptr) {
                const float2 a = *reinterpret_cast<const float2*>(q1_p + d0);
                const float2 b = *reinterpret_cast<const float2*>(q1_p + d0 + 8);
                qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            }
        }
    }
#pragma unroll
    for (int o = 1; o < 4; o <<= 1) {
        qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, o));
        qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, o));
    }
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f) frexpf(qm0, &qe0);
    if (qm1 > 0.0f) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0), qdown0 = ldexpf(scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1), qdown1 = ldexpf(scale_log2, qe1 - 14);

    // ONLY 64 accumulator registers per thread (Split-D = 128 dims/warp) -> STACK:0 LOCAL:0 & 2 CTAs/SM!
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    float mrow[2] = {-INFINITY, -INFINITY};
    float lsum[2] = {0.0f, 0.0f};

    int cnt_cur = fp16u_prepare_chunk<Q_PER_PAIR>(S.U, 0, stripe_lo, p.page_table, ids0, ids1, n_kv_heads, kvh, page_size, t, warp, lane);
    int cnt_nxt = 0;
    if (cnt_cur > 0) {
        fp16u_stage_plane(S.k, p.k_pool, S.U.u_row[0], t);
        pa_cp_async_commit();
        fp16u_stage_plane(S.v, p.v_pool, S.U.u_row[0], t);
        pa_cp_async_commit();
        cnt_nxt = fp16u_prepare_chunk<Q_PER_PAIR>(S.U, 1, stripe_lo, p.page_table, ids0, ids1, n_kv_heads, kvh, page_size, t, warp, lane);
    }

#pragma unroll 1
    for (int ci = 0; cnt_cur > 0; ++ci) {
        const int st = ci & 1, nst = st ^ 1;
        const bool more = cnt_nxt > 0;
        pa_cp_async_wait<1>();   // K(ci) ready, V(ci) pending
        __syncthreads();

        const uint32_t m0 = has0 ? S.U.u_qmask[st][pair * Q_PER_PAIR] : 0u;
        const uint32_t m1 = has1 ? S.U.u_qmask[st][(G == 8) ? (pair * 2 + 1) : pair] : 0u;
        const uint32_t m_any = m0 | m1;
        const bool do_p0 = (m_any & 0xffffu) != 0u;
        const bool do_p1 = (m_any >> 16) != 0u;

        float sc[4][4];
        if (m_any != 0u) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;

            // 1. Split-D Q @ K^T: each warp computes 8 k16-steps (128 dims), 100% 16 M-rows + ldmatrix.x4!
            const float* q0_ptr = has0 ? (q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD + (size_t) hl0 * HD + d_off) : nullptr;
            const float* q1_ptr = has1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD + (size_t) hl1 * HD + d_off) : nullptr;
            const int ks_base = d_half * 8;
#pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const int d0 = ks * 16 + 2 * tig;
                uint32_t ah[4], al[4];
                auto load_split_q = [&](const float* qp, float qup, uint32_t& h0, uint32_t& l0, uint32_t& h1, uint32_t& l1) {
                    if (qp != nullptr) {
                        const float2 a = *reinterpret_cast<const float2*>(qp + d0);
                        const float2 b = *reinterpret_cast<const float2*>(qp + d0 + 8);
                        const float ax = a.x * qup, ay = a.y * qup;
                        const float bx = b.x * qup, by = b.y * qup;
                        const __half2 ha = __floats2half2_rn(ax, ay);
                        const __half2 hb = __floats2half2_rn(bx, by);
                        const float2 fa = __half22float2(ha);
                        const float2 fb = __half22float2(hb);
                        const __half2 la = __floats2half2_rn(ax - fa.x, ay - fa.y);
                        const __half2 lb = __floats2half2_rn(bx - fb.x, by - fb.y);
                        h0 = *reinterpret_cast<const uint32_t*>(&ha);
                        l0 = *reinterpret_cast<const uint32_t*>(&la);
                        h1 = *reinterpret_cast<const uint32_t*>(&hb);
                        l1 = *reinterpret_cast<const uint32_t*>(&lb);
                    } else {
                        h0 = l0 = h1 = l1 = 0u;
                    }
                };
                load_split_q(q0_ptr, qup0, ah[0], al[0], ah[2], al[2]);
                load_split_q(q1_ptr, qup1, ah[1], al[1], ah[3], al[3]);

                const int k_abs = ks_base + ks;
                if (do_p0) {
                    const int cell_k = ((lane >> 4) * 8) + (lane & 7);
                    const int c8_k = (2 * k_abs) + ((lane >> 3) & 1);
                    uint32_t kb[4];
                    pa_ldmatrix_x4(kb[0], kb[1], kb[2], kb[3], pa_smem_addr(&S.k[cell_k][(c8_k ^ (cell_k & 7)) * 8]));
                    mma16816(sc[0], ah, &kb[0]);
                    mma16816(sc[0], al, &kb[0]);
                    mma16816(sc[1], ah, &kb[2]);
                    mma16816(sc[1], al, &kb[2]);
                }
                if (do_p1) {
                    const int cell_k = 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int c8_k = (2 * k_abs) + ((lane >> 3) & 1);
                    uint32_t kb[4];
                    pa_ldmatrix_x4(kb[0], kb[1], kb[2], kb[3], pa_smem_addr(&S.k[cell_k][(c8_k ^ (cell_k & 7)) * 8]));
                    mma16816(sc[2], ah, &kb[0]);
                    mma16816(sc[2], al, &kb[0]);
                    mma16816(sc[3], ah, &kb[2]);
                    mma16816(sc[3], al, &kb[2]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                sc[nt][0] *= qdown0; sc[nt][1] *= qdown0;
                sc[nt][2] *= qdown1; sc[nt][3] *= qdown1;
            }
            if (d_half == 1) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    S.xchg[pair][nt * 4 + 0][lane] = __float_as_uint(sc[nt][0]);
                    S.xchg[pair][nt * 4 + 1][lane] = __float_as_uint(sc[nt][1]);
                    S.xchg[pair][nt * 4 + 2][lane] = __float_as_uint(sc[nt][2]);
                    S.xchg[pair][nt * 4 + 3][lane] = __float_as_uint(sc[nt][3]);
                }
            }
        }

        __syncthreads();  // all warps finished reading K(ci) & d_half==1 published sc_half1!
        if (more) fp16u_stage_plane(S.k, p.k_pool, S.U.u_row[nst], t);
        pa_cp_async_commit();

        // 2. d_half==0 sums both 128-dim QK halves, runs online softmax, and publishes ph/pl/alpha to S.xchg while V(ci) lands!
        float alpha[2] = {1.0f, 1.0f};
        uint32_t ph[2][4], pl[2][4];
        if (m_any != 0u && d_half == 0) {
            float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = nt * 8 + 2 * tig;
                const bool a00 = ((m0 >> c) & 1u) != 0u, a01 = ((m0 >> (c + 1)) & 1u) != 0u;
                const bool a10 = ((m1 >> c) & 1u) != 0u, a11 = ((m1 >> (c + 1)) & 1u) != 0u;
                const float s0 = sc[nt][0] + __uint_as_float(S.xchg[pair][nt * 4 + 0][lane]);
                const float s1 = sc[nt][1] + __uint_as_float(S.xchg[pair][nt * 4 + 1][lane]);
                const float s2 = sc[nt][2] + __uint_as_float(S.xchg[pair][nt * 4 + 2][lane]);
                const float s3 = sc[nt][3] + __uint_as_float(S.xchg[pair][nt * 4 + 3][lane]);
                sc[nt][0] = a00 ? s0 : -INFINITY;
                sc[nt][1] = a01 ? s1 : -INFINITY;
                sc[nt][2] = a10 ? s2 : -INFINITY;
                sc[nt][3] = a11 ? s3 : -INFINITY;
                mx0 = fmaxf(mx0, fmaxf(sc[nt][0], sc[nt][1]));
                mx1 = fmaxf(mx1, fmaxf(sc[nt][2], sc[nt][3]));
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
            }
            const float mn0 = fmaxf(mrow[0], mx0), mn1 = fmaxf(mrow[1], mx1);
            alpha[0] = (mrow[0] == -INFINITY) ? 0.0f : exp2f(mrow[0] - mn0);
            alpha[1] = (mrow[1] == -INFINITY) ? 0.0f : exp2f(mrow[1] - mn1);
            mrow[0] = mn0;
            mrow[1] = mn1;

            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int nt0 = ks * 2, nt1 = nt0 + 1;
                auto pack_pair = [&](float s0, float s1, float mn, float& sum_acc, uint32_t& h_out, uint32_t& l_out) {
                    const float e0 = (s0 == -INFINITY) ? 0.0f : exp2f(s0 - mn);
                    const float e1 = (s1 == -INFINITY) ? 0.0f : exp2f(s1 - mn);
                    sum_acc += e0 + e1;
                    uint16_t h0, l0, h1, l1;
                    fp16u_split2_p(e0, h0, l0);
                    fp16u_split2_p(e1, h1, l1);
                    h_out = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    l_out = (uint32_t) l0 | ((uint32_t) l1 << 16);
                };
                pack_pair(sc[nt0][0], sc[nt0][1], mn0, sum0, ph[ks][0], pl[ks][0]);
                pack_pair(sc[nt0][2], sc[nt0][3], mn1, sum1, ph[ks][1], pl[ks][1]);
                pack_pair(sc[nt1][0], sc[nt1][1], mn0, sum0, ph[ks][2], pl[ks][2]);
                pack_pair(sc[nt1][2], sc[nt1][3], mn1, sum1, ph[ks][3], pl[ks][3]);
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) {
                sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
                sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
            }
            lsum[0] = fmaf(lsum[0], alpha[0], sum0);
            lsum[1] = fmaf(lsum[1], alpha[1], sum1);

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                S.xchg[pair][ks * 4 + 0][lane] = ph[ks][0];
                S.xchg[pair][ks * 4 + 1][lane] = ph[ks][1];
                S.xchg[pair][ks * 4 + 2][lane] = ph[ks][2];
                S.xchg[pair][ks * 4 + 3][lane] = ph[ks][3];
                S.xchg[pair][8 + ks * 4 + 0][lane] = pl[ks][0];
                S.xchg[pair][8 + ks * 4 + 1][lane] = pl[ks][1];
                S.xchg[pair][8 + ks * 4 + 2][lane] = pl[ks][2];
                S.xchg[pair][8 + ks * 4 + 3][lane] = pl[ks][3];
            }
            S.xchg[pair][16][lane] = __float_as_uint(alpha[0]);
            S.xchg[pair][17][lane] = __float_as_uint(alpha[1]);
        }

        pa_cp_async_wait<1>();  // V(ci) ready, K(ci+1) pending
        __syncthreads();        // V(ci) ready AND ph/pl/alpha visible to d_half==1!

        // 3. Split-D P @ V: each warp computes ONLY 8 jj-steps (128 dims, acc[16][4] = 64 regs!)
        if (m_any != 0u) {
            if (d_half == 1) {
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    ph[ks][0] = S.xchg[pair][ks * 4 + 0][lane];
                    ph[ks][1] = S.xchg[pair][ks * 4 + 1][lane];
                    ph[ks][2] = S.xchg[pair][ks * 4 + 2][lane];
                    ph[ks][3] = S.xchg[pair][ks * 4 + 3][lane];
                    pl[ks][0] = S.xchg[pair][8 + ks * 4 + 0][lane];
                    pl[ks][1] = S.xchg[pair][8 + ks * 4 + 1][lane];
                    pl[ks][2] = S.xchg[pair][8 + ks * 4 + 2][lane];
                    pl[ks][3] = S.xchg[pair][8 + ks * 4 + 3][lane];
                }
                alpha[0] = __uint_as_float(S.xchg[pair][16][lane]);
                alpha[1] = __uint_as_float(S.xchg[pair][17][lane]);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] *= alpha[0]; acc[j][1] *= alpha[0];
                acc[j][2] *= alpha[1]; acc[j][3] *= alpha[1];
            }
            const int jj_base = d_half * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if ((ks == 0 && !do_p0) || (ks == 1 && !do_p1)) continue;
                const int cell_v = ks * 16 + (lane & 15);
                const int swz_v = cell_v & 7;
                const int hbit = lane >> 4;
                const uint32_t v_row_base = pa_smem_addr(&S.v[cell_v][0]) + (uint32_t) (d_half * 256);
                const uint32_t v_r4[4] = {
                    v_row_base + (uint32_t) (((0 + hbit) ^ swz_v) * 16),
                    v_row_base + (uint32_t) (((2 + hbit) ^ swz_v) * 16),
                    v_row_base + (uint32_t) (((4 + hbit) ^ swz_v) * 16),
                    v_row_base + (uint32_t) (((6 + hbit) ^ swz_v) * 16),
                };
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    (void) jj_base;
                    uint32_t vb[4];
                    pa_ldmatrix_x4_trans(vb[0], vb[1], vb[2], vb[3], v_r4[jj & 3] + (uint32_t) ((jj >> 2) * 128));
                    float tl0[4] = {0.f, 0.f, 0.f, 0.f}, tl1[4] = {0.f, 0.f, 0.f, 0.f};
                    mma16816(acc[2 * jj],     ph[ks], &vb[0]);
                    mma16816(tl0,             pl[ks], &vb[0]);
                    mma16816(acc[2 * jj + 1], ph[ks], &vb[2]);
                    mma16816(tl1,             pl[ks], &vb[2]);
                    constexpr float kInv2048 = 1.0f / 2048.0f;
                    acc[2 * jj][0]     = fmaf(tl0[0], kInv2048, acc[2 * jj][0]);
                    acc[2 * jj][1]     = fmaf(tl0[1], kInv2048, acc[2 * jj][1]);
                    acc[2 * jj][2]     = fmaf(tl0[2], kInv2048, acc[2 * jj][2]);
                    acc[2 * jj][3]     = fmaf(tl0[3], kInv2048, acc[2 * jj][3]);
                    acc[2 * jj + 1][0] = fmaf(tl1[0], kInv2048, acc[2 * jj + 1][0]);
                    acc[2 * jj + 1][1] = fmaf(tl1[1], kInv2048, acc[2 * jj + 1][1]);
                    acc[2 * jj + 1][2] = fmaf(tl1[2], kInv2048, acc[2 * jj + 1][2]);
                    acc[2 * jj + 1][3] = fmaf(tl1[3], kInv2048, acc[2 * jj + 1][3]);
                }
            }
        }

        __syncthreads();  // all warps finished reading V(ci)
        if (more) {
            fp16u_stage_plane(S.v, p.v_pool, S.U.u_row[nst], t);
            pa_cp_async_commit();
            cnt_cur = cnt_nxt;
            cnt_nxt = fp16u_prepare_chunk<Q_PER_PAIR>(S.U, st, stripe_lo, p.page_table, ids0, ids1, n_kv_heads, kvh, page_size, t, warp, lane);
        } else {
            break;
        }
    }

    // Broadcast final mrow/lsum from d_half==0 to d_half==1 (1 barrier at end of CTA)
    if (d_half == 0) {
        S.xchg[pair][0][lane] = __float_as_uint(mrow[0]);
        S.xchg[pair][1][lane] = __float_as_uint(mrow[1]);
        S.xchg[pair][2][lane] = __float_as_uint(lsum[0]);
        S.xchg[pair][3][lane] = __float_as_uint(lsum[1]);
    }
    __syncthreads();
    if (d_half == 1) {
        mrow[0] = __uint_as_float(S.xchg[pair][0][lane]);
        mrow[1] = __uint_as_float(S.xchg[pair][1][lane]);
        lsum[0] = __uint_as_float(S.xchg[pair][2][lane]);
        lsum[1] = __uint_as_float(S.xchg[pair][3][lane]);
    }

    // 4. Split-D Stripe merge + final normalize / fused gate epilogue (128 dims/warp -> 0 spills!)
    float2 out_ml[2] = {make_float2(-INFINITY, 0.0f), make_float2(-INFINITY, 0.0f)};
    bool write_ml[2] = {false, false};
    auto finish_query = [&](bool has, int qi, int hl, int rh, float m_cur, float l_cur) {
        if (!has) return;
        const size_t ml_idx = (size_t) qi * G + (size_t) hl;
        float m_fin = m_cur, l_fin = l_cur;
        if constexpr (STRIPED) {
            if (!is_first) {
                if (!is_last && m_cur == -INFINITY) return;
                const float2 prev = stripe_ml[ml_idx];
                const float m_old = prev.x, l_old = prev.y;
                m_fin = fmaxf(m_old, m_cur);
                const float a_old = (m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_fin);
                const float a_cur = (m_cur == -INFINITY) ? 0.0f : exp2f(m_cur - m_fin);
                l_fin = fmaf(l_old, a_old, l_cur * a_cur);
                const float* sa_row = stripe_acc + ml_idx * HD + d_off;
                if (m_old != -INFINITY) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int d = j * 8 + 2 * tig;
                        const float2 p2 = *reinterpret_cast<const float2*>(sa_row + d);
                        acc[j][rh * 2 + 0] = fmaf(p2.x, a_old, acc[j][rh * 2 + 0] * a_cur);
                        acc[j][rh * 2 + 1] = fmaf(p2.y, a_old, acc[j][rh * 2 + 1] * a_cur);
                    }
                } else if (a_cur != 1.0f) {
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        acc[j][rh * 2 + 0] *= a_cur;
                        acc[j][rh * 2 + 1] *= a_cur;
                    }
                }
            }
            if (!is_last) {
                out_ml[rh] = make_float2(m_fin, l_fin);
                write_ml[rh] = true;
                if (m_fin != -INFINITY) {
                    float* sa_row = stripe_acc + ml_idx * HD + d_off;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const int d = j * 8 + 2 * tig;
                        *reinterpret_cast<float2*>(sa_row + d) =
                            make_float2(acc[j][rh * 2 + 0], acc[j][rh * 2 + 1]);
                    }
                }
                return;
            }
        }
        const float inv = (l_fin > 0.0f) ? ((1.0f / 16384.0f) / l_fin) : 0.0f;
        const int h_abs = kvh * G + hl;
        if constexpr (GATE) {
            const size_t qf_base = (size_t) qi * n_head * 2 * HD + (size_t) h_abs * 2 * HD + HD + d_off;
            const size_t o_base = (size_t) qi * ld16 + (size_t) h_abs * HD + d_off;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 8 + 2 * tig;
                o16[o_base + d]     = gate_f16(acc[j][rh * 2 + 0] * inv, qf[qf_base + d]);
                o16[o_base + d + 1] = gate_f16(acc[j][rh * 2 + 1] * inv, qf[qf_base + d + 1]);
            }
        } else {
            float* a_base = attn + (size_t) qi * n_head * HD + (size_t) h_abs * HD + d_off;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 8 + 2 * tig;
                *reinterpret_cast<float2*>(a_base + d) =
                    make_float2(acc[j][rh * 2 + 0] * inv, acc[j][rh * 2 + 1] * inv);
            }
        }
    };
    finish_query(has0, qi0, hl0, 0, mrow[0], lsum[0]);
    finish_query(has1, qi1, hl1, 1, mrow[1], lsum[1]);
    if constexpr (STRIPED) {
        if (!is_last) {
            __syncthreads();  // ensure d_half==1 finished reading old stripe_ml before d_half==0 updates it
            if (d_half == 0 && tig == 0) {
                if (write_ml[0]) stripe_ml[(size_t) qi0 * G + (size_t) hl0] = out_ml[0];
                if (write_ml[1]) stripe_ml[(size_t) qi1 * G + (size_t) hl1] = out_ml[1];
            }
        }
    }
#endif
}

inline bool fp16_union_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_FP16_UNION");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

inline bool fp16_l2_stripe_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_L2_STRIPE");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

inline bool fp16_dense_fast_on() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_QSA_DENSE_FAST");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

inline int fp16_device_cc(int dev) {
    static int cached[64] = {};
    if (dev < 0 || dev >= 64) return 0;
    if (cached[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        cached[dev] = 10 * slender::cc_major_of(maj) + slender::cc_minor_of(mnr);
    }
    return cached[dev];
}

template <int G, bool GATE>
bool launch_fp16_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                       int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, int dev, cudaStream_t st,
                       const float* qf, uint16_t* o16, int64_t ld16) {
    constexpr int Q_GRP = (G == 8) ? 8 : 4;
    const int bytes = (int) sizeof(SmemFp16Union);
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool dense_fast = fp16_dense_fast_on();

    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone);
    PaStripeScratch scr{};
    const bool use_stripes = fp16_l2_stripe_on() && !capturing && n_q >= 64 && cap >= 2048 &&
                             pa_get_stripe_scratch(dev, 1024, scr);

    if (use_stripes) {
        static bool attr_s[64] = {};
        if (!attr_s[dev]) {
            if (cudaFuncSetAttribute(prompt_attn_fp16_union_kernel<G, GATE, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            (void) cudaFuncSetAttribute(prompt_attn_fp16_union_kernel<G, GATE, true>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            attr_s[dev] = true;
        }
        const int stripe_cells = pa_l2_stripe_cells(dev, 2 * HD * 2);  // 1024 B/cell -> 20,480 (5060Ti) / 32,768 (4070Ti)
        const int max_stripes = (262144 + stripe_cells - 1) / stripe_cells;
        const int64_t q_super = (G == 8) ? (int64_t) scr.q_cap : (((int64_t) scr.q_cap * 8 / 12) & ~3LL);
        for (int64_t q0 = 0; q0 < n_q; q0 += q_super) {
            const int64_t nb = (n_q - q0) < q_super ? (n_q - q0) : q_super;
            const unsigned n_groups = (unsigned) ((nb + Q_GRP - 1) / Q_GRP);
            const float* qq = q + q0 * s.n_head * HD;
            const int32_t* idq = ids + q0 * cap;
            const int32_t* stq = steps + q0 * kStepCount;
            float* aq = GATE ? nullptr : (attn + q0 * s.n_head * HD);
            const float* qfq = GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
            uint16_t* oq = GATE ? (o16 + (size_t) q0 * ld16) : nullptr;
            for (int kvh = 0; kvh < (int) s.n_head_kv; ++kvh) {
                for (int si = 0; si < max_stripes; ++si) {
                    const int s_lo = si * stripe_cells;
                    const int s_hi = (si + 1 < max_stripes) ? ((si + 1) * stripe_cells) : 0x7fffffff;
                    prompt_attn_fp16_union_kernel<G, GATE, true><<<dim3(n_groups, 1), FP16U_WARPS * 32, bytes, st>>>(
                        qq, pools, idq, stq, (int) s.n_head_kv, kvh, (int) s.page_size, scale_log2, aq, (int) cap,
                        (int) nb, qfq, oq, ld16, dense_fast, s_lo, s_hi, scr.acc, scr.ml);
                }
            }
        }
    } else {
        static bool attr_u[64] = {};
        if (!attr_u[dev]) {
            if (cudaFuncSetAttribute(prompt_attn_fp16_union_kernel<G, GATE, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            (void) cudaFuncSetAttribute(prompt_attn_fp16_union_kernel<G, GATE, false>,
                                        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaGetLastError();
            attr_u[dev] = true;
        }
        constexpr int64_t kMaxChunkQ = 65535LL * Q_GRP;
        for (int64_t q0 = 0; q0 < n_q; q0 += kMaxChunkQ) {
            const int64_t nb = (n_q - q0) < kMaxChunkQ ? (n_q - q0) : kMaxChunkQ;
            const unsigned n_groups = (unsigned) ((nb + Q_GRP - 1) / Q_GRP);
            prompt_attn_fp16_union_kernel<G, GATE, false><<<dim3(n_groups, (unsigned) s.n_head_kv), FP16U_WARPS * 32, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv, 0,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
                GATE ? (qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
                GATE ? (o16 + (size_t) q0 * ld16) : nullptr, ld16, dense_fast, 0, 0x7fffffff, nullptr, nullptr);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (fp16_union): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// PR #600: compiled into Volta (sm_70) and experimental sm_60/sm_70 builds; sm_75+ CUDA 13 builds omit it.
#if !defined(__HIPCC__) && (defined(SLENDER_EXPERIMENTAL_SM60) || defined(SLENDER_SM70_BUILT))
// ---- sm_70 (Volta): v1's structure on mma.m8n8k4 ------------------------------------------------------------------
// Volta's tensor cores only have m8n8k4 (FP16 in, FP32 accumulate): per warp FOUR independent 8x8x4 products, one per
// quad-pair (QP q = lanes 4q..4q+3 and 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it). Layout, measured on
// a V100 (tools-free microtest, and equal to turbomind's SM70_MMA_884): the thread holds row j of A (k 0..3 as two
// registers) and column j of B (k 0..3); C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1),
// column (lane & 2) + 4 * (i >> 2) + (i & 1) of its QP's 8x8 tile.
//   q.k: warp w owns dims [64w, 64w+64) = int8 scale group w; QP q takes cells 8q..8q+7 of the 32-cell chunk; 16 k-steps
//        of 4 dims, two 8-row blocks (12 heads + 4 zero rows), q as hi + lo halves. The warp's partial (times the
//        cells' K scale) goes to S.part[w]; the softmax adds the four groups in a fixed order (deterministic).
//   p.v: warp w owns dims [64w, 64w+64) again; QP q takes the 16 dims 64w+16q.. (two n-tiles of 8); k = the 32 cells in
//        steps of 4; p carries the V scale (as v1) and is split into hi + lo halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define SLENDER_PA_VOLTA 1
#else
#define SLENDER_PA_VOLTA 0
#endif

__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if SLENDER_PA_VOLTA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

template <int KV_MODE>
struct Smem70 {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    __half ql[16][QS];
    KElem k[CH][KROW];
    VElem v[CH][VROW];
    float ks[CH][4];
    float vs[CH][4];
    float part[4][16][CH + 4];   // q.k per dim group (scaled by the cell's K scale)
    float s[16][CH + 4];         // the chunk's probabilities
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[2][CH];        // double-buffered pool rows: the next chunk's lookups hide under p.v
};

template <int G, int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int n_kv_heads,
                                                                  int page_size, float scale_log2,
                                                                  float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem70<KV_MODE>& S = *reinterpret_cast<Smem70<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);   // quad-pair, thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);                        // C row of register 0 (+2 per register pair)
    const int ccol = lane & 2;                                           // C column of register 0 (+4 per half, +1 per reg)

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool rows of a chunk: -1 past the selection and for a page the KV streaming left non-resident (the
    // decode kernel masks those, so this kernel does too).  Chunk 0's rows fill one buffer here; every later
    // chunk's lookups fill the other just before the previous p.v, where their global latency hides.
    int rbuf = 0;
    if (t < CH) {
        long long r = -1;
        if (t < min(CH, n)) {
            const int cell = ids[t];
            const long long page = (long long) p.page_table[cell / page_size];
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row[0][t] = r;
    }
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            constexpr int KPT = (CH * KPIECES + THREADS - 1) / THREADS;
            static_assert((CH * KPIECES) % THREADS == 0, "the staging pieces divide evenly");
            // issue every global load of a thread before any of its stores: they then overlap each other instead
            // of paying the HBM latency one at a time
            uint4 kx[KPT];
            int kc[KPT], kp[KPT];
#pragma unroll
            for (int s = 0; s < KPT; ++s) {
                const int i = t + s * THREADS;
                kc[s] = i / KPIECES; kp[s] = i % KPIECES;
                const long long r = S.row[rbuf][kc[s]];
                kx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + kp[s]);
                    else   // modes 1 and 3: the K side is INT8
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + kp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < KPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[kc[s]][0]) + kp[s] * 16) = kx[s];
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[rbuf][c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                constexpr int VPT = (CH * VPIECES + THREADS - 1) / THREADS;
                static_assert((CH * VPIECES) % THREADS == 0, "the staging pieces divide evenly");
                uint4 vx[VPT];
                int vc[VPT], vp[VPT];
#pragma unroll
                for (int s = 0; s < VPT; ++s) {
                    const int i = t + s * THREADS;
                    vc[s] = i / VPIECES; vp[s] = i % VPIECES;
                    const long long r = S.row[rbuf][vc[s]];
                    vx[s] = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + vp[s]);
                        else
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + vp[s]);
                    }
                }
#pragma unroll
                for (int s = 0; s < VPT; ++s)
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[vc[s]][0]) + vp[s] * 16) = vx[s];
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[rbuf][c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w = dim group w (64 dims), QP q = cells 8q..8q+7. The hi and lo halves of q accumulate in
        // separate m8n8k4 chains (tg, tgl), added in FP32 at the end: Volta's tensor cores truncate as they
        // accumulate, and in one chain behind the hi products most of the lo half was lost (error vs FP64 at 32K
        // 5.1e-6 -> 2.3e-6, the FP32 kernel's level). The same for p.v below.
        {
            float tg[2][8], tgl[2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) tg[rb][i] = tgl[rb][i] = 0.0f;
            const int cell_b = qp * 8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp * 64 + ks * 4;
                uint32_t b0, b1;
                if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes, exact in FP16
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&S.k[cell_b][d0]);
                    b0 = i8x2_to_h2(raw & 0xffffu);
                    b1 = i8x2_to_h2(raw >> 16);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&S.k[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][d0]);
                    const uint2 al = *reinterpret_cast<const uint2*>(&S.ql[rb * 8 + jj][d0]);
                    mma884(tg[rb], ah.x, ah.y, b0, b1);
                    mma884(tgl[rb], al.x, al.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
                    const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                    S.part[warp][row][cell] = (tg[rb][i] + tgl[rb][i]) * S.ks[cell][warp];
                }
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64) (int8 scale group w), QP q its 16 dims 64w+16q..; the V scale is folded
        // into p relative to the chunk's largest, times 2^14 (as v1)
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[2][2][8], tmpl[2][2][8];   // the hi and lo halves of p in separate chains (see the scores)
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = tmpl[rb][nt][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 4; ++ks) {
                const int c0 = ks * 4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = S.vs[c0 + e][warp] * vup;
                uint2 ah[2], al[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0]);
                    const float p0 = pv.x * w[0], p1 = pv.y * w[1], p2 = pv.z * w[2], p3 = pv.w * w[3];
                    ah[rb].x = pack_h2(p0, p1);
                    ah[rb].y = pack_h2(p2, p3);
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].x));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&ah[rb].y));
                    al[rb].x = pack_h2(p0 - f01.x, p1 - f01.y);
                    al[rb].y = pack_h2(p2 - f23.x, p3 - f23.y);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp * 64 + qp * 16 + nt * 8 + jj;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[c0][d] | ((uint32_t) (uint8_t) S.v[c0 + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[c0 + 2][d] | ((uint32_t) (uint8_t) S.v[c0 + 3][d] << 8);
                        b0 = i8x2_to_h2(x0);
                        b1 = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[c0][d], S.v[c0 + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[c0 + 2][d], S.v[c0 + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) {
                        mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                        mma884(tmpl[rb][nt], al[rb].x, al[rb].y, b0, b1);
                    }
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                float a_[2];
                a_[0] = S.alpha[rb * 8 + crow];
                a_[1] = S.alpha[rb * 8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], a_[(i >> 1) & 1], (tmp[rb][nt][i] + tmpl[rb][nt][i]) * vdown);
            }
        }
        // the next chunk's pool rows, into the other buffer: the two global lookups per cell hide under p.v
        if (c0 + CH < n && t < CH) {
            long long r = -1;
            const int idx = c0 + CH + t;
            if (idx < n) {
                const int cell = ids[idx];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf ^ 1][t] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2;               // registers i, i+1: row h, columns ccol + 4 * hh + {0, 1}
                    const int d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) =
                        make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
}

template <int G, int KV_MODE>
bool launch70(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static bool attr[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem70<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_v70_kernel<G, KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev] = true;
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_v70_kernel<G, KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (sm_70): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#else   // AMD, or a build without sm_70 support: no m8n8k4 kernel (the caller keeps the old one)
template <int G, int KV_MODE>
bool launch70(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&, float*,
              int64_t, cudaStream_t) {
    return false;
}
#endif  // !__HIPCC__ && (SLENDER_EXPERIMENTAL_SM60 || SLENDER_SM70_BUILT)

}  // namespace

namespace qsa_pa_detail {
bool launch_fp16_dispatch(int g, int kv_mode, bool pf, bool gate, const float* q, const QsaAttnPools& pools,
                          const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                          float* attn, int64_t n_q, cudaStream_t st,
                          const float* qf, uint16_t* o16, int64_t ld16) {
    auto run_g = [&](auto g_tag) -> bool {
        constexpr int G = decltype(g_tag)::value;
        auto run_gate = [&](auto gate_tag) -> bool {
            constexpr bool GATE = decltype(gate_tag)::value;
            switch (kv_mode) {
                case 0: {
                    int dev = 0;
                    if (n_q >= 4 && fp16_union_on() && cudaGetDevice(&dev) == cudaSuccess &&
                        fp16_device_cc(dev) >= 80) {
                        return launch_fp16_union<G, GATE>(q, pools, ids, steps, cap, s, attn, n_q, dev, st, qf, o16, ld16);
                    }
                    return launch<G, 0, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
                }
                case 1: return pf ? launch<G, 1, true, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16)
                                  : launch<G, 1, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
                case 3: return launch<G, 3, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
                case 4: return launch<G, 4, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
                case 5: return launch<G, 5, false, GATE>(q, pools, ids, steps, cap, s, attn, n_q, st, qf, o16, ld16);
                default: return false;
            }
        };
        return gate ? run_gate(std::true_type{}) : run_gate(std::false_type{});
    };
    return g == 12 ? run_g(std::integral_constant<int, 12>{}) : run_g(std::integral_constant<int, 8>{});
}

bool launch_v70_dispatch(int g, int kv_mode, const float* q, const QsaAttnPools& pools,
                         const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                         float* attn, int64_t n_q, cudaStream_t st) {
    auto run_g = [&](auto g_tag) -> bool {
        constexpr int G = decltype(g_tag)::value;
        switch (kv_mode) {
            case 0: return launch70<G, 0>(q, pools, ids, steps, cap, s, attn, n_q, st);
            case 1: return launch70<G, 1>(q, pools, ids, steps, cap, s, attn, n_q, st);
            case 3: return launch70<G, 3>(q, pools, ids, steps, cap, s, attn, n_q, st);
            default: return false;
        }
    };
    return g == 12 ? run_g(std::integral_constant<int, 12>{}) : run_g(std::integral_constant<int, 8>{});
}
}  // namespace qsa_pa_detail
}  // namespace slender::kernels
#endif  // !__HIPCC__

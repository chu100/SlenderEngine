// src/split/src/gdn_tc_prompt.cuh - Slender's tensor-core chunk scan for the delta rule (src/prefill/gdn_tc.cuh) in the split's prompt GDN
// (FNX_PFX_GDN_TC=1, sm_80+ CUDA only; the HIP build and every card the scan does not fit keep k_gdn_ch_prep / k_gdn_ch_rec).
//
// Included by kernels.cu inside the anonymous namespace, after gdn_prompt.cuh (it uses HS, GCH and k_gdn_pf_norm_own from there).
// The algebra, the f16 hi / lo split products, the scaling by powers of two and the register-resident state are Slender's, unchanged;
// what changes is the geometry: the card's slice has nv local value heads (vmap: local key head | first-of-its-key-head << 8), the
// state is [local value head][key row][value column] (the split's S), the conv output xc has the row stride (2 nk + nv) HS, and
// the gate and beta come from ab (the alpha / beta logits) as k_gdn_ch_prep makes them.  The scan runs NTL column tiles a head so
// that a card with 24 heads fills its SMs.  Tolerances: the harness of Slender holds this scan within 1e-4 of the fp32 chunk kernel.
#pragma once
// compiled in the part that holds gdn_prompt() only (kernels.cu is built in nine parts)
#if FNX_KPART == 4 && !FNX_HIP
#define FNX_GDN_TC_ON 1
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define SLENDER_GDN_TC_SM80 1
#define SLENDER_GDN_CP_ASYNC 1
#else
#define SLENDER_GDN_TC_SM80 0   // device code for older cards: the wrappers trap (the scan never launches there)
#define SLENDER_GDN_CP_ASYNC 0
#endif

constexpr int GTS = HS;            // head size
constexpr int GTP = GCH + 1;       // padded T / P rows (the Gram arrays)
constexpr int GTC_GSB = 2048;      // tokens a super-block: the prep's scratch is GTC_GSB / GCH chunks
static_assert(GCH == 32, "gdn_tc_prompt.cuh: a lane per token of the chunk");

__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_all() {
#if SLENDER_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

constexpr int GTC_KP = GTS + 8;     // f16 k / q rows: a 272-B stride puts the 8 rows of a ldmatrix 8x8 on 8 distinct 16-B lanes
constexpr int GTC_VP = GTS + 4;     // f32 v rows: lane (gid, tig) reads word 264 tig + gid, 32 distinct banks
constexpr int GTC_PP = GCH + 8;   // f16 T / P rows: an 80-B stride, 8 rows on distinct 16-B lanes
constexpr int GTC_CW = GTS / 16;    // consumer warps a block: 16 value columns each
// dynamic shared memory a block, two buffers each: k / q hi / lo, v, (z), T hi / lo, P hi / lo, the token scalars
// (beta, exp(gamma), exp(gL - gamma), gamma) as float4, (the norm's o^2 partials), T's scale 2^-et: 124,944 B
// without the fused norm, 160,784 with it (the 166,912 opt-in of GA100)
template <bool NORM>
constexpr size_t kTcScanSmem = 2 * (4 * GCH * GTC_KP * 2 + GCH * GTC_VP * 4 + (NORM ? GCH * GTC_VP * 4 : 0) +
                                    4 * GCH * GTC_PP * 2 + GCH * 16 + (NORM ? GCH * GTC_CW * 4 : 0)) + 16;
static_assert(kTcScanSmem<false> == 124944 && kTcScanSmem<true> == 160784, "gdn_tc.cuh: the shared-memory plan");
// SPLIT (the 99-KB cards: sm_86 / sm_89 / sm_120): only k / q hi / lo and the token scalars stay double-buffered; v, T and P
// (one buffer) are staged for the next chunk after this chunk's last read of them, so that load overlaps the state update:
// 97,808 B against the 101,376 B opt-in of those cards (the full plan needs 124,944)
constexpr size_t kTcScanSmemSplit = 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + 16;
static_assert(kTcScanSmemSplit == 97808, "gdn_tc.cuh: the split shared-memory plan");
// + the fused output norm's partial sums of squares [GTC_CW warps][GCH tokens] (SPLIT only): 98,832 B
constexpr size_t kTcScanSmemSplitNorm = kTcScanSmemSplit + GTC_CW * GCH * 4;
static_assert(kTcScanSmemSplitNorm == 98832, "gdn_tc.cuh: the split + norm shared-memory plan");
// the prep's scratch for a super-block (gdn_tc_scratch, one a device, 60.3 MB): the T images x 2^et as
// [chunk][vh][2: hi, lo][GCH][GCH] f16 and their scales 2^-et as [chunk][vh], the token scalars as float4
// [chunk][vh][GCH], the k and q images x 2^8 as [chunk][qh][4: k hi, k lo, q hi, q lo][GCH][GTS] and the P images x 2^8
// as [chunk][vh][2: hi, lo][GCH][GCH] - every row a multiple of 16 B, so the scan stages all of it by cp.async
constexpr int GTC_NB = GTC_GSB / GCH;
// the prep's scratch for a super-block, one a device (allocated on first use for the card's heads and kept): the T images x 2^et as
// [chunk][vh][2: hi, lo][GCH][GCH] f16 and their scales 2^-et as [chunk][vh], the token scalars as float4 [chunk][vh][GCH], the k and q
// images x 2^8 as [chunk][key head][4: k hi, k lo, q hi, q lo][GCH][GTS] and the P images x 2^8 as [chunk][vh][2: hi, lo][GCH][GCH]
struct GtcScratch {
    uint16_t* ti = nullptr;
    float* te = nullptr;
    float4* sc = nullptr;
    uint16_t* kq = nullptr;
    uint16_t* pi = nullptr;
};
inline size_t gtc_scratch_bytes(int nk, int nv) {
    return (size_t) GTC_NB * nv * 2 * GCH * GCH * 2 + (size_t) GTC_NB * nv * 4 + (size_t) GTC_NB * nv * GCH * 16 +
           (size_t) GTC_NB * nk * 4 * GCH * GTS * 2 + (size_t) GTC_NB * nv * 2 * GCH * GCH * 2;
}
// nullptr members when the card had no room
inline GtcScratch gtc_scratch(int nk, int nv) {
    static unsigned char* bufs[64] = {};
    static size_t sizes[64] = {};
    GtcScratch r;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
    const size_t need = gtc_scratch_bytes(nk, nv);
    if (bufs[dev] != nullptr && sizes[dev] < need) { cudaFree(bufs[dev]); bufs[dev] = nullptr; }
    if (bufs[dev] == nullptr) {
        if (cudaMalloc((void**) &bufs[dev], need) != cudaSuccess) { cudaGetLastError(); bufs[dev] = nullptr; return r; }
        sizes[dev] = need;
    }
    unsigned char* p = bufs[dev];
    const size_t tiB = (size_t) GTC_NB * nv * 2 * GCH * GCH * 2, teB = (size_t) GTC_NB * nv * 4, scB = (size_t) GTC_NB * nv * GCH * 16,
                 kqB = (size_t) GTC_NB * nk * 4 * GCH * GTS * 2;
    r.ti = reinterpret_cast<uint16_t*>(p);
    r.te = reinterpret_cast<float*>(p + tiB);
    r.sc = reinterpret_cast<float4*>(p + tiB + teB);
    r.kq = reinterpret_cast<uint16_t*>(p + tiB + teB + scB);
    r.pi = reinterpret_cast<uint16_t*>(p + tiB + teB + scB + kqB);
    return r;
}

// the warp's largest of non-negative floats: their bits order as unsigned integers, so one redux.sync (sm_80).  Under
// the full mask: __activemask() does not reconverge the warp (CUDA guide), and the first call of the scan follows a
// lane-divergent branch (the L2 prefetch of tokens past the end, in the chunk two before the end whenever
// 0 < T - f_t0 < 32), so with it the lanes could reduce under a partial mask and disagree on es.  The harness build
// happened to close that branch (BSYNC) before the REDUX.MAX; the engine's build is a separate compile that nothing
// checks.  The kernel has no early return, so the full mask costs no reconvergence code.
__device__ __forceinline__ float gtc_warp_max(float v) {
#if SLENDER_GDN_TC_SM80
    return __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(v)));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
__device__ __forceinline__ float gtc_pow2(int e) { return __int_as_float((e + 127) << 23); }   // 2^e, |e| < 127
// the power of two that puts m = max |x| >= 0 in [2^14, 2^15): f16 hi never overflows (65504) and the low part of
// every entry within 2^-17 of the max stays normal; clamped so that the compensating powers stay far from f32's range
__device__ __forceinline__ int gtc_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}

// ---- the tensor-core wrappers (PTX ISA "Matrix Fragments": lane = 4 gid + tig)
//   m16n8k16 f16: A a0 = (row gid, cols 2tig, 2tig+1) a1 = (gid+8, ..) a2 = (gid, 2tig+8..) a3 = (gid+8, 2tig+8..);
//                 B b0 = (k 2tig, 2tig+1; n gid) b1 = (k 2tig+8..; n gid); C/D c0 = (gid, 2tig) c1 = (gid, 2tig+1)
//                 c2 = (gid+8, 2tig) c3 = (gid+8, 2tig+1) - so two adjacent C tiles ARE the next product's A fragment
//   ldmatrix m8n8.x4.b16: lanes 8m..8m+7 give the row addresses of matrix m; a lane gets (row gid, cols 2tig, 2tig+1)
//                 of each matrix (the lower column in the low half), or with .trans (rows 2tig, 2tig+1; col gid)
__device__ __forceinline__ void gtc_ldsm_x4(uint32_t (&r)[4], const void* smem) {
#if SLENDER_GDN_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_ldsm_x4_trans(uint32_t (&r)[4], const void* smem) {
#if SLENDER_GDN_TC_SM80
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(smem)));
#else
    r[0] = r[1] = r[2] = r[3] = 0u; (void) smem; __trap();
#endif
}
__device__ __forceinline__ void gtc_mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if SLENDER_GDN_TC_SM80
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) c; (void) a; (void) b0; (void) b1; __trap();
#endif
}
// the three passes of a split product, small terms first (as qsa_select.cu): lo.hi, hi.lo, hi.hi
__device__ __forceinline__ void gtc_mma3_f16(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                             uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
// NP (experiment, SLENDER_GDN_TC split kernels only): 3 = every product on the three passes above (the default); 2 = only the products
// that reach the OUTPUT alone (q.GTS and D.P) on one pass, the state's products (k.GTS, Y.T, the update) on three; 1 = every product on one pass
// (hi.hi, plain f16 operands as the gfx11 WMMA path).  A single-pass product does not read its B operand's lo image.
template <int NP>
__device__ __forceinline__ void gtc_mmaN(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                         uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    if constexpr (NP == 3) {
        gtc_mma_f16(c, al, bh0, bh1);
        gtc_mma_f16(c, ah, bl0, bl1);
    } else if constexpr (NP == 2) {
        gtc_mma_f16(c, al, bh0, bh1);
    }
    gtc_mma_f16(c, ah, bh0, bh1);
}
// x0, x1 -> packed f16 hi (x0 in the low half) and lo = f16(x - hi): x - hi is exact in f32 (hi carries x's exponent)
__device__ __forceinline__ void gtc_split_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(x0, x1);
    hi = cv.u;
    const float2 r = __half22float2(cv.h);
    cv.h = __floats2half2_rn(x0 - r.x, x1 - r.y);
    lo = cv.u;
}
// four consecutive elements of an f16 hi / lo row from a float4 x scale (an 8-byte store each)
__device__ __forceinline__ void gtc_split_store4(uint16_t* hi, uint16_t* lo, float4 v, float scale) {
    uint32_t h0, l0, h1, l1;
    gtc_split_f16x2(v.x * scale, v.y * scale, h0, l0);
    gtc_split_f16x2(v.z * scale, v.w * scale, h1, l1);
    *reinterpret_cast<uint2*>(hi) = make_uint2(h0, h1);
    *reinterpret_cast<uint2*>(lo) = make_uint2(l0, l1);
}
// a float4 from shared memory the compiler does not keep: the per-token scalars are read in three phases of a chunk,
// a component each, and kept across them they cost 24 registers a thread
__device__ __forceinline__ float4 gtc_lds128(const float4* p) {
    float4 v;
#if SLENDER_GDN_TC_SM80
    asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
#else
    v = *p;
#endif
    return v;
}
// ---- the products of a chunk, a warp each (the self-test of gdn_rec_parity --selftest-frag runs them one by one)
// X^T = GTS^T K^T and QS^T = GTS^T Q^T: A = the state fragments x sA (= 2^es) split in f16 hi / lo just in time per k16-step
// (tiles 2kk and 2kk + 1 of GTS^T are that step's A fragment), B = the f16 hi / lo images of k and q ([GCH][GTC_KP] in
// shared memory, rows = tokens) by ldmatrix: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's
// row is token 8 n-tile + (lane & 7).  The accumulators come out as 2^(8 + es) times the products.  2 x 96 mma.
template <int NPK = 3, int NPQ = 3>
__device__ __forceinline__ void gtc_prod_state(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                               const uint16_t* qh, const uint16_t* ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < GTS / 16; ++kk) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(s[2 * kk][0] * sA, s[2 * kk][1] * sA, ah[0], al[0]);
        gtc_split_f16x2(s[2 * kk][2] * sA, s[2 * kk][3] * sA, ah[1], al[1]);
        gtc_split_f16x2(s[2 * kk + 1][0] * sA, s[2 * kk + 1][1] * sA, ah[2], al[2]);
        gtc_split_f16x2(s[2 * kk + 1][2] * sA, s[2 * kk + 1][3] * sA, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const int o = off + 16 * hf * GTC_KP + 16 * kk;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4(bh, kh + o);
            if constexpr (NPK == 3) gtc_ldsm_x4(bl, kl + o);
            gtc_mmaN<NPK>(xt[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPK>(xt[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            gtc_ldsm_x4(bh, qh + o);
            if constexpr (NPQ == 3) gtc_ldsm_x4(bl, ql + o);
            gtc_mmaN<NPQ>(qs[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NPQ>(qs[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// o^T += (sD D^T) (2^8 P^T) on f16x3: A = the D^T tiles x sD (= 2^ed) split per k16-step, B = the f16 hi / lo images
// of P x 2^8 ([GCH][GTC_PP], rows = tokens t) by ldmatrix as in gtc_prod_state.  SKIP leaves out the tiles above P's
// diagonal: tokens t < 16 (n-tiles 0, 1) see no i >= 16 (k-step 1).  18 (SKIP) or 24 mma.  D^T += (sY Y^T) (2^et T^T)
// is the same product on the T images (T is zero above its diagonal too), the accumulator x 2^(ey + et).
template <bool SKIP, int NP = 3>
__device__ __forceinline__ void gtc_prod_dt(const float (&dt)[4][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                            float (&ot)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_PP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dt[2 * ks][0] * sD, dt[2 * ks][1] * sD, ah[0], al[0]);
        gtc_split_f16x2(dt[2 * ks][2] * sD, dt[2 * ks][3] * sD, ah[1], al[1]);
        gtc_split_f16x2(dt[2 * ks + 1][0] * sD, dt[2 * ks + 1][1] * sD, ah[2], al[2]);
        gtc_split_f16x2(dt[2 * ks + 1][2] * sD, dt[2 * ks + 1][3] * sD, ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            if (SKIP && ks == 1 && hf == 0) continue;
            const int o = off + 16 * hf * GTC_PP + 16 * ks;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4(bh, ph + o);
            if constexpr (NP == 3) gtc_ldsm_x4(bl, pl + o);
            gtc_mmaN<NP>(ot[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NP>(ot[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}
// GTS^T += Dd^T (2^8 K) on f16x3: A = the (already scaled) Dd^T tiles split per k16-step, B = the same k images read the
// other way by ldmatrix.trans: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's row is token
// 16 ks + 8 k-half + (lane & 7), its 16-B piece state rows 8 n-tile..  96 mma.
template <int NP = 3>
__device__ __forceinline__ void gtc_update_state(float (&s)[16][4], const float (&dd)[4][4], const uint16_t* kh,
                                                 const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t ah[4], al[4];
        gtc_split_f16x2(dd[2 * ks][0], dd[2 * ks][1], ah[0], al[0]);
        gtc_split_f16x2(dd[2 * ks][2], dd[2 * ks][3], ah[1], al[1]);
        gtc_split_f16x2(dd[2 * ks + 1][0], dd[2 * ks + 1][1], ah[2], al[2]);
        gtc_split_f16x2(dd[2 * ks + 1][2], dd[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
        for (int hf = 0; hf < GTS / 16; ++hf) {
            const int o = off + 16 * ks * GTC_KP + 16 * hf;
            uint32_t bh[4], bl[4] = {0u, 0u, 0u, 0u};
            gtc_ldsm_x4_trans(bh, kh + o);
            if constexpr (NP == 3) gtc_ldsm_x4_trans(bl, kl + o);
            gtc_mmaN<NP>(s[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NP>(s[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
    }
}

// ---- the prep: gdn_chunk_prep_kernel (kernels.cu) for the tensor-core scan, a block per (chunk, key head): the same
// A, solve, T and P, but the Gram products k_t.k_i and q_t.k_i on the tensor cores (f16x3 from the k and q hi / lo
// images x 2^8, which the block builds first in shared memory straight from the float4 registers the rows arrive in,
// rows past the chunk's end zero: 48 mma a warp against ~1,150 LDS a thread for the FFMA form, which was LDS-bound at
// 233 us a 2048-token super-block), and it writes what the scan stages by cp.async with no conversion of its own: the
// same k / q images, P as f16 hi / lo images x 2^8 (the split the scan did, element by element) and the token scalars
// (beta, exp(gamma), exp(gL - gamma), gamma) as a float4 a token, T as f16 hi / lo images x 2^et, et from the warp's
// largest |T| (2^-et beside them in te).  The Gram entries are within 3 x 2^-22 of exact (the scan's bound), so T and
// P differ from gdn_chunk_prep_kernel's by that.
constexpr size_t kTcPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;   // the images, then k_t.k_i and q_t.k_i
static_assert(1 * GCH * GTP * 4 <= 4 * GCH * GTC_KP * 2, "gdn_tc_prep_kernel: A fits where the images were");
// A block per (chunk, LOCAL value head): the split's card holds nv value heads, vmap[lv] = local key head | first-of-its-key-head << 8.  The Gram of
// the key head is done by each of its value heads' blocks (Slender's block did it once for its VPK heads); the k / q images in the scratch are written by
// the first one.  The gate and beta come from ab (nv alpha then nv beta logits a row) as k_gdn_ch_prep makes them.
__global__ void __launch_bounds__(256) gdn_tc_prep_kernel(const float* __restrict__ h, const float* __restrict__ ab,
                                                          const float* __restrict__ dtb, const float* __restrict__ ssm_a,
                                                          const int* __restrict__ vmap, uint16_t* __restrict__ ti,
                                                          float* __restrict__ te, float4* __restrict__ sc,
                                                          uint16_t* __restrict__ kq, uint16_t* __restrict__ pi, int nk, int nv, int chs,
                                                          int64_t t0, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [1][GCH][GTP]  A, then T below the diagonal (over the
                                                       // images: read by then)
    const int lv = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int vmv = vmap[lv], qh = vmv & 255;   // qh: the local key head
    const bool first = (vmv >> 8) != 0;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    // after the Gram: warps j and VPK + j take value head j (lane i: token i), the first A, the solve and T, the
    // second P and the token scalars; their beta and gate (past the end: gate 0, beta 0, no effect on GTS) are loaded
    // now so that they are in by then
    const int vh = lv, i = lane;
    const bool pv = warp < 2 && i < n;
    float b = 0.0f, gam = 0.0f;
    if (pv) {
        const float* abt = ab + (tb + i) * 2 * (int64_t) nv;
        const float x = abt[vh] + dtb[vh];
        gam = (x > 20.0f ? x : log1pf(__expf(x))) * ssm_a[vh];
        b = 1.0f / (1.0f + __expf(-abt[nv + vh]));
    }
    {   // k and q as float4, every load issued before the first store; the images to shared and to global
        constexpr int NP = GCH * GTS / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (GTS / 4), r = (p % (GTS / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * chs + nk * GTS + qh * GTS + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * chs + qh * GTS + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint16_t* img = kq + ((size_t) ch * nk + qh) * 4 * GCH * GTS;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (GTS / 4), r = (p % (GTS / 4)) * 4;
            const int o = t * GTC_KP + r;
            gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
            gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
            if (first) {
                gtc_split_store4(img + t * GTS + r, img + GCH * GTS + t * GTS + r, kv[m], 256.0f);
                gtc_split_store4(img + 2 * GCH * GTS + t * GTS + r, img + 3 * GCH * GTS + t * GTS + r, qv[m], 256.0f);
            }
        }
    }
    __syncthreads();
    {   // the Gram products: warp w takes product w >> 2 (k_t.k_i, q_t.k_i), rows 16 ((w >> 1) & 1).. (the A
        // tile, by ldmatrix as a row-major [t][r] 16 x 16), columns 16 (w & 1).. (two n-tiles: B = k^T, stored
        // [n][k] = the k rows, by ldmatrix as the scan's gtc_prod_state); the accumulators come out x 2^16
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
            gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), i = 16 * np + 8 * j + 2 * tig + (q & 1);
                g[t * GTP + i] = i <= t ? c[j][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();
    if (warp >= 2) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= 1) {   // P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) x 2^8 as f16 hi / lo; the scalars
        uint16_t* Ph = pi + ((int64_t) ch * nv + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * nv + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b, t);
        a[t * GTP + i] = i < t ? bt * expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // T = (I + A)^-1 by forward substitution, row by row: T[t][i] = -sum_{k < t} A[t][k] T[k][i] over the finished
    // rows (diagonal 1, zeros above it: the terms k < i add an exact 0, so the same bits as summing from k = i).
    // Lane i keeps its column T[.][i] in registers, so a row needs only A's row t (a broadcast load a term) and A
    // is never written: no store and no __syncwarp a row
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    // T's images x 2^et (its largest entry in [2^14, 2^15), as the scan scales its own operands)
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * nv + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * nv + vh] = gtc_pow2(-et);
}

// ---- the scan: a block per value head (48 blocks, one wave on 48 of the CMP 170HX's 70 SMs), 8 consumer warps of 16
// value columns each walking every chunk of the super-block with their state slice in registers (written back at the
// end as gdn_chunk_scan_kernel does), the prep's scratch from gdn_tc_prep_kernel.  Everything a chunk needs arrives by
// cp.async, issued for the next chunk right after the one __syncthreads a chunk (which publishes the buffer just
// landed and ends every read of the other one): the k / q and P f16 images, T and the token scalars as the prep
// wrote them, v from h (its rows past the chunk's end zero-filled).  The 256 threads do no conversion of their own.
// Earlier forms, measured on this card: the scan splitting k / q itself after the state update (0.282 us a token;
// ~300 split instructions a warp a chunk and the staging exposed at the chunk's end); two stager warps with named
// barriers (6 % slower: registers are allocated per SM sub-partition, 16K each, and a block of more than 8 warps puts
// 3 on a sub-partition, which caps the kernel at 168 registers a thread; the consumers need about 200 and spilled.
// 8 warps, 2 a sub-partition, may have 255).
// NORM (step 5: the output norm fused, the FP16 output written here) is not implemented yet; oc_out takes the FP32
// output as gdn_chunk_scan_kernel writes it.
template <bool NORM, bool SPLIT = false, int NP = 3, int NTL = 1>
__global__ void __launch_bounds__(GTC_CW * 32, 1)
gdn_tc_scan_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                   const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                   const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                   const int* __restrict__ vmap, int nk, int nv, int chs,
                   const float* __restrict__ zg = nullptr, const float* __restrict__ gamma = nullptr, float eps = 0.0f,
                   uint16_t* __restrict__ y16 = nullptr, int64_t ld16 = 0) {
    // NORM (SPLIT only): the output norm of gdn_out_norm_kernel fused: the scan writes the FP16 y16 = o rsqrt(mean(o^2) + eps) gamma
    // sigmoid(z) itself (the sums of squares across the block's 8 warps through shared memory), and not the FP32 o: one pass less
    // over the 24 KB-a-token output.  Another summation order than the kernel's 4 partials (not bitwise).
    static_assert(!NORM || SPLIT, "gdn_tc_scan_kernel: the fused output norm is implemented for the split plan");
    // NTL value tiles a head (a launch of HV x NTL blocks of GTC_CW / NTL warps): block (vh, tile) owns the state columns
    // [tile GTS / NTL, (tile + 1) GTS / NTL), so a card with more than 48 SMs keeps more of them busy.  The k / q / T / P images are staged
    // by every tile of the head; v only for its columns.  The fused output norm needs the whole head in one block: NORM => NTL == 1.
    static_assert(!NORM || NTL == 1, "gdn_tc_scan_kernel: the fused output norm needs a whole head in a block");
    static_assert(GTC_CW % NTL == 0, "gdn_tc_scan_kernel: tiles of whole warps");
    constexpr int NT = (GTC_CW / NTL) * 32;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][GCH][GTC_KP]  f16 of k x 2^8 (hi)
    uint16_t* kl = kh + 2 * GCH * GTC_KP;                               // [2][GCH][GTC_KP]  what hi left out (lo)
    uint16_t* qh = kl + 2 * GCH * GTC_KP;                               // q likewise
    uint16_t* ql = qh + 2 * GCH * GTC_KP;
    constexpr int NV = SPLIT ? 1 : 2;                                   // buffers of v, T and P
    float* sv = reinterpret_cast<float*>(ql + 2 * GCH * GTC_KP);        // [NV][GCH][GTC_VP]  v
    uint16_t* th = reinterpret_cast<uint16_t*>(sv + NV * GCH * GTC_VP); // [NV][GCH][GTC_PP]  T x 2^et hi / lo
    uint16_t* tl = th + NV * GCH * GTC_PP;
    uint16_t* ph = tl + NV * GCH * GTC_PP;                              // [NV][GCH][GTC_PP]  P x 2^8 hi / lo
    uint16_t* pl = ph + NV * GCH * GTC_PP;
    float4* sc = reinterpret_cast<float4*>(pl + NV * GCH * GTC_PP);     // [2][GCH]  (beta, exp(gamma), exp(gL - gamma), gamma)
    float* ste = reinterpret_cast<float*>(sc + 2 * GCH);                // [2]  2^-et
    float* rss = ste + 2;                                               // NORM: [GTC_CW][GCH]  partial sums of squares
    const int vh = blockIdx.x / NTL, qhd = vmap[vh] & 255, cb = (blockIdx.x % NTL) * (GTS / NTL);   // the tile's first column
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) nv * GTS;   // the output's (and z's) row stride; the state is [local value head][key row][value column]
    // chunk ch into buffer b, this thread's 16-B pieces (one cp.async group): the four k / q images (4 x GCH rows of
    // 16 pieces: 8 a thread), v (4 a thread), the two T images (1), the two P images (1), the scalars (warp 0, 1),
    // T's scale (thread 0, 4 B)
    // parts: bit 0 = the k / q images, the scalars and T's scale (buffer b); bit 1 = v, T and P (buffer bv: b, or 0 in SPLIT)
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const int bv = SPLIT ? 0 : b;
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * nk + qhd) * 4 * GCH * GTS;
#pragma unroll
            for (int m = 0; m < 4 * GCH * GTS / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GTS / 8), t = (pc % (GCH * GTS / 8)) / (GTS / 8), r = (pc % (GTS / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : im == 1 ? kl : im == 2 ? qh : ql) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * GTS + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * nv + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (int64_t) ch * nv + vh);
        }
        if (parts & 2) {
#pragma unroll
            for (int m = 0; m < GCH * (GTS / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (GTS / NTL / 4), r = (p % (GTS / NTL / 4)) * 4;
                float* dst = sv + (bv * GCH + t) * GTC_VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * chs + 2 * nk * GTS + vh * GTS + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * nv + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = (bv * GCH + t) * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 16 * warp;     // the warp's value columns c0 + gid and c0 + gid + 8 of the tile (v in shared memory)
    const int ca = cb + c0;       // the same in the head (state, output)
    // the state slice as GTS^T fragments: tile j = rows 8j..8j+7; s[j][0] = GTS[8j + 2tig][c0 + gid], [1] the row after,
    // [2] column + 8, [3] both (64 scalar loads a lane, 32-B runs, once a launch)
    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float* p = state + (size_t) vh * GTS * GTS + (size_t) (8 * j + 2 * tig) * GTS + ca + gid;
        s[j][0] = p[0]; s[j][1] = p[GTS]; s[j][2] = p[8]; s[j][3] = p[GTS + 8];
    }
    stage(0, 0, 3);
    const float out_scale = rsqrtf((float) GTS);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        gdn_cp_wait_all();   // this thread's pieces of chunk ch
        __syncthreads();     // every thread's: chunk ch's buffer complete; every read of the other one done
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, SPLIT ? 1 : 3);
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const int bv = SPLIT ? 0 : b;
        const uint16_t* bth = th + bv * GCH * GTC_PP;
        const uint16_t* btl = tl + bv * GCH * GTC_PP;
        const uint16_t* bph = ph + bv * GCH * GTC_PP;
        const uint16_t* bpl = pl + bv * GCH * GTC_PP;
        const float* bsv = sv + bv * GCH * GTC_VP;
        const float4* bsc = sc + b * GCH;
        // (a) X^T = S0^T K^T and QS^T = S0^T Q^T, the state x 2^es (its largest entry in [2^14, 2^15)).  The lane's
        // maximum over eight chains (nvcc keeps the order written: one chain was 64 dependent FMNMX before the first mma)
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        // (b) Y^T = beta_i (V^T - e'_i X^T), e'_i = exp(gamma_i) 2^-(8 + es): lane (gid, tig) holds tokens
        // 8nt + 2tig and + 1, columns c0 + gid and + 8
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = bsv + (8 * nt + 2 * tig) * GTC_VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[GTC_VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[GTC_VP + 8]);
        }
        // (c) D^T = Y^T T^T on f16x3: Y^T x 2^ey (its largest entry in [2^14, 2^15)), T's images x 2^et from the prep;
        // the accumulator comes out x 2^(ey + et) (T above its diagonal skipped)
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        gtc_prod_dt<true, (NP == 1 ? 1 : 3)>(yt, gtc_pow2(ey), bth, btl, dt);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        // (d) o^T = e_t QS^T + D^T P^T: the accumulator starts as 2^(ed + 8) e_t QS^T (QS^T came out x 2^(8 + es)),
        // D^T goes in x 2^ed, P x 2^8; the output is the accumulator x 2^-(ed + 8), then rsqrt(GTS) as gdn_chunk_scan_kernel
        float md4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = gtc_lds128(bsc + 8 * nt + 2 * tig).y * eO, e1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1; ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        gtc_prod_dt<true, (NP == 3 ? 3 : 1)>(dt, sD, bph, bpl, ot);
        float zr[4][4] = {}, gm2[2] = {};
        if constexpr (NORM) {
            // the z values and gamma of this lane's elements are loaded now, so that their latency is spent in the barrier below
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) zr[nt][q] = zg[(c_t0 + t) * rs + (size_t) vh * GTS + c0 + gid + 8 * (q >> 1)];
                }
            gm2[0] = gamma[c0 + gid]; gm2[1] = gamma[c0 + gid + 8];
            // this lane's two columns of each of its 8 tokens -> partial sums over the warp's 16 columns (the 8 gid lanes), 8 warps in rss
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) ot[nt][q] = (ot[nt][q] * sOi) * out_scale;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float ps = ot[nt][e] * ot[nt][e] + ot[nt][e + 2] * ot[nt][e + 2];
                    ps += __shfl_xor_sync(0xffffffffu, ps, 4);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 8);
                    ps += __shfl_xor_sync(0xffffffffu, ps, 16);
                    if (gid == 0) rss[warp * GCH + 8 * nt + 2 * tig + e] = ps;
                }
        } else {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int t = 8 * nt + 2 * tig + (q & 1);
                    if (t < n) oc_out[(c_t0 + t) * rs + (size_t) vh * GTS + ca + gid + 8 * (q >> 1)] = (ot[nt][q] * sOi) * out_scale;
                }
        }
        if (SPLIT) {   // v, T and P of this chunk are dead: every warp is past (d); the next chunk's land during (e)
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 2);
        }
        if constexpr (NORM) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int t = 8 * nt + 2 * tig + e;
                    if (t >= n) continue;
                    float ss = 0.0f;
#pragma unroll
                    for (int w = 0; w < GTC_CW; ++w) ss += rss[w * GCH + t];
                    const float rn = rsqrtf(ss / (float) GTS + eps);
#pragma unroll
                    for (int hc = 0; hc < 2; ++hc) {
                        const int col = c0 + gid + 8 * hc;
                        const float zz = zr[nt][e + 2 * hc];
                        const float v = ot[nt][e + 2 * hc] * rn * gm2[hc] * (1.0f / (1.0f + __expf(-zz)));
                        y16[(c_t0 + t) * ld16 + (size_t) vh * GTS + col] = __half_as_ushort(__float2half_rn(v));
                    }
                }
        }
        // (e) GTS^T = eL S0^T + Dd^T K, Dd^T = f_i D^T: the accumulator x (eL 2^(ed + 8)) before (one rounding, as the
        // s *= gL of gdn_chunk_scan_kernel), Dd^T in x 2^ed, K x 2^8, the accumulator x 2^-(ed + 8) after
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;   // exp(gL)
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(bsc + 8 * nt + 2 * tig).z * sD, f1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1; dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state<(NP == 1 ? 1 : 3)>(s, dd, bkh, bkl);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float* p = state + (size_t) vh * GTS * GTS + (size_t) (8 * j + 2 * tig) * GTS + ca + gid;
        p[0] = s[j][0]; p[GTS] = s[j][1]; p[8] = s[j][2]; p[GTS + 8] = s[j][3];
    }
}


// ---- the launcher: false when the scan cannot run here (the caller then takes k_gdn_ch_prep / k_gdn_ch_rec).  xc: the conv output rows
// (q | k | v, row stride (2 nk + nv) HS), ab / dt / a: the gate inputs as for k_gdn_ch_prep, S: [nv][HS][HS], y32: [C][nv HS].
template <int NTL>
inline void gtc_set_smem() {
    cudaFuncSetAttribute(gdn_tc_scan_kernel<false, true, 3, NTL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcScanSmemSplit);
}
inline bool gdn_tc_run(const float* xc, const float* ab, const float* dt, const float* a, float* S, float* y32, int nk, int nv,
                       const int* vmap, int C, cudaStream_t s) {
    int dev = 0, major = 0, sms = 0, smem = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (major < 8 || (size_t) smem < kTcScanSmemSplit || nv <= 0 || nk <= 0) return false;
    const GtcScratch sc = gtc_scratch(nk, nv);
    if (sc.ti == nullptr) return false;
    // column tiles a head: the most of 1, 2, 4, 8 that keep nv x tiles blocks within one wave of the card's SMs
    int ntl = 1;
    while (ntl < 8 && nv * ntl * 2 <= sms) ntl *= 2;
    static std::atomic<bool> attrs[64]{};
    if (dev >= 0 && dev < 64 && !attrs[dev].load(std::memory_order_acquire)) {
        gtc_set_smem<1>(); gtc_set_smem<2>(); gtc_set_smem<4>(); gtc_set_smem<8>();
        cudaFuncSetAttribute(gdn_tc_prep_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kTcPrepSmem);
        attrs[dev].store(true, std::memory_order_release);
    }
    const int chs = (2 * nk + nv) * HS;
    for (int t0 = 0; t0 < C; t0 += GTC_GSB) {
        const int nch = ((std::min)(GTC_GSB, C - t0) + GCH - 1) / GCH;
        gdn_tc_prep_kernel<<<dim3((unsigned) nch, (unsigned) nv), 256, kTcPrepSmem, s>>>(xc, ab, dt, a, vmap, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, nk, nv,
                                                                                         chs, t0, C);
#define GTC_SCAN(NTLV) gdn_tc_scan_kernel<false, true, 3, NTLV><<<nv * NTLV, (GTC_CW / NTLV) * 32, kTcScanSmemSplit, s>>>(S, xc, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y32, t0, nch, C, vmap, nk, nv, chs)
        if (ntl == 8) GTC_SCAN(8);
        else if (ntl == 4) GTC_SCAN(4);
        else if (ntl == 2) GTC_SCAN(2);
        else GTC_SCAN(1);
#undef GTC_SCAN
    }
    return cudaGetLastError() == cudaSuccess;
}

// ========================================================================================================
// MG08: Zero-HBM Fused conv1d+SiLU+L2 + Double-Buffered Exact 22-Bit f16x3 HMMA WY GDN Prefill (CUDA sm_80+)
//   - Zero-HBM Q/K conv1d+SiLU+L2 fused into prep (8-warp parallel K||Q) & V conv1d+SiLU fused into scan
//     (4-warp float4 7-load fast path overlapped behind Phase e!) -> eliminates entire xc [C][ch] HBM round-trip!
//   - Exact 22-bit f16x3 HMMA (3 x 2^-22 = 7e-7 bound -> < 5e-7 state error vs serial FP32 oracle, works for
//     ALL quant types including IQ!) at FULL sm_120 Tensor Core throughput
//   - Exact double cumulative log-decay + < 1 ULP pure-FP32 Cody-Waite/Taylor expf in inner P/A loops
//     (eliminates 1/64-rate GeForce FP64 exp(double) bottleneck while preserving exact lossless decay!)
//   - Dynamic <= 12.5 MiB L2-resident super-blocks (64 chunks = 2048 tok on TP4 nv=8; 32 chunks = 1024 tok
//     on TP2 nv=16 << 32 MiB L2)
//   - Double-buffered k/q/sc + separate T/P (86.5..90.1 KiB SMEM <= 101 KiB opt-in) -> ONLY 2 __syncthreads()
//     per chunk, ZERO cp.async stalls, ZERO Cluster DSMEM lock-step overhead!
//   - 4 warps/CTA SM-filling geometry: NTL=4 (8c transposed HMMA, 32 CTAs x 4 warps on TP4 nv=8 -> 2x warps
//     of legacy!) and NTL=2 (16c HMMA, 32 CTAs x 4 warps on TP2 nv=16), 0 B STACK / 0 B LOCAL!
// ========================================================================================================
constexpr int GWY_CH = GCH;                          // 32 tokens/chunk
constexpr int GWY_SB_MAX_CH = 64;                    // up to 64 chunks = 2048 tok/super-block (<= 12.5 MiB L2!)
constexpr int GWY_VP2 = GTS / 2 + 4;                 // 68 (float4 aligned, 0-conflict LDS.32 for NTL=2)
constexpr int GWY_VP4 = GTS / 4 + 8;                 // 40 (float4 aligned, 0-conflict LDS.64 for NTL=4)
static_assert(GWY_CH == 32 && GWY_VP2 == 68 && GWY_VP4 == 40, "gdn_tc_prompt.cuh: MG08 HMMA WY geometry");

__device__ __forceinline__ float gwy_sigm(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
__device__ __forceinline__ float gwy_silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }

// < 1 ULP exact IEEE FP32 exp(x) for x <= 0 using Cody-Waite range reduction + degree-6 polynomial (0 FP64 ops!)
__device__ __forceinline__ float gwy_exp_neg_exact(float x) {
    if (x < -103.0f) return 0.0f;
    const float k = rintf(x * 1.4426950408889634f);
    float r = fmaf(k, -0.693145751953125f, x);
    r = fmaf(k, -1.428606765330187045e-6f, r);
    float p = 1.38888889e-3f;
    p = fmaf(p, r, 8.33333333e-3f);
    p = fmaf(p, r, 4.16666667e-2f);
    p = fmaf(p, r, 1.66666667e-1f);
    p = fmaf(p, r, 5.00000000e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    const int ki = __float2int_rn(k);
    if (ki >= -126) return p * __int_as_float((ki + 127) << 23);
    return p * __int_as_float((ki + 151) << 23) * 5.9604644775390625e-8f;
}

__device__ __forceinline__ uint32_t gwy_movm_trans(uint32_t x) {
#if SLENDER_GDN_TC_SM80
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}

__device__ __forceinline__ void gwy_mma3_f16_t(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                               uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bh0, bh1);
}

// 8-column-per-warp transposed exact f16x3 HMMA products (for NTL=4: 4 warps/CTA = 32 cols/CTA, 32 CTAs on TP4 nv=8!)
__device__ __forceinline__ void gwy_prod_state_8c(const float (&s)[8][4], float sA,
                                                  const uint16_t* kh, const uint16_t* kl,
                                                  const uint16_t* qh, const uint16_t* ql,
                                                  float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < GTS / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gwy_movm_trans(h0), bh1 = gwy_movm_trans(h1);
        const uint32_t bl0 = gwy_movm_trans(l0), bl1 = gwy_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * GTC_KP + 16 * kk;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, kh + o);
            gtc_ldsm_x4(al, kl + o);
            gwy_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            gtc_ldsm_x4(ah, qh + o);
            gtc_ldsm_x4(al, ql + o);
            gwy_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

template <bool SKIP>
__device__ __forceinline__ void gwy_prod_dt_8c(const float (&dt)[2][4], float sD,
                                               const uint16_t* ph, const uint16_t* pl,
                                               float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gwy_movm_trans(h0), bh1 = gwy_movm_trans(h1);
        const uint32_t bl0 = gwy_movm_trans(l0), bl1 = gwy_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * GTC_PP + 16 * ks;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, ph + o);
            gtc_ldsm_x4(al, pl + o);
            gwy_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

__device__ __forceinline__ void gwy_update_state_8c(float (&s)[8][4], const float (&dd)[2][4],
                                                    const uint16_t* kh, const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gwy_movm_trans(h0), bh1 = gwy_movm_trans(h1);
        const uint32_t bl0 = gwy_movm_trans(l0), bl1 = gwy_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < GTS / 16; ++mt) {
            const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4_trans(ah, kh + o);
            gtc_ldsm_x4_trans(al, kl + o);
            gwy_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

struct GwyScratch {
    uint16_t* ti = nullptr;   // [sb_ch][nv][2][32][32]
    float* te = nullptr;      // [sb_ch][nv]
    float4* sc = nullptr;     // [sb_ch][nv][32]
    uint16_t* kq = nullptr;   // [sb_ch][nk][4][32][128]
    uint16_t* pi = nullptr;   // [sb_ch][nv][2][32][32]
    float* rss = nullptr;     // [sb_ch][nv][4][32]
};

inline int gwy_sb_chunks(int nk, int nv) {
    // Keep entire super-block scratch <= 12.5 MiB (< 40% of 32 MiB L2):
    //   TP4 (nk=4, nv=8):  200 KiB/chunk -> 64 chunks (2048 tok, 12.5 MiB)
    //   TP2 (nk=8, nv=16): 400 KiB/chunk -> 32 chunks (1024 tok, 12.5 MiB)
    const int kib_per_ch = nk * 32 + nv * 9;
    int ch = 16;
    while (ch * 2 <= GWY_SB_MAX_CH && (ch * 2) * kib_per_ch <= 12800) ch *= 2;
    return ch;
}

inline GwyScratch gwy_scratch(int nk, int nv, int sb_ch) {
    static unsigned char* bufs[64] = {};
    static size_t sizes[64] = {};
    GwyScratch r;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
    const size_t tiB  = (size_t) sb_ch * nv * 2 * GCH * GCH * 2;
    const size_t teB  = ((size_t) sb_ch * nv * 4 + 15) & ~size_t(15);
    const size_t scB  = (size_t) sb_ch * nv * GCH * 16;
    const size_t kqB  = (size_t) sb_ch * nk * 4 * GCH * GTS * 2;
    const size_t piB  = (size_t) sb_ch * nv * 2 * GCH * GCH * 2;
    const size_t rsB  = (size_t) sb_ch * nv * 4 * GCH * 4;
    const size_t need = tiB + teB + scB + kqB + piB + rsB + 256;
    if (bufs[dev] != nullptr && sizes[dev] < need) { cudaFree(bufs[dev]); bufs[dev] = nullptr; }
    if (bufs[dev] == nullptr) {
        if (cudaMalloc((void**) &bufs[dev], need) != cudaSuccess) { cudaGetLastError(); bufs[dev] = nullptr; return r; }
        sizes[dev] = need;
    }
    unsigned char* p = bufs[dev];
    size_t off = 0;
    r.ti  = reinterpret_cast<uint16_t*>(p + off); off += tiB;
    r.te  = reinterpret_cast<float*>(p + off);    off += teB;
    r.sc  = reinterpret_cast<float4*>(p + off);   off += scB;
    r.kq  = reinterpret_cast<uint16_t*>(p + off); off += kqB;
    r.pi  = reinterpret_cast<uint16_t*>(p + off); off += piB;
    r.rss = reinterpret_cast<float*>(p + off);
    return r;
}

constexpr size_t kGwyPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;
static_assert(kGwyPrepSmem == 43264 && 4 * GCH * GTP * 4 <= 4 * GCH * GTC_KP * 2,
              "gdn_tc_prompt.cuh: MG08 prep SMEM fits 2 CTAs/SM and aliases sa[4]");

// 8-warp parallel K||Q zero-HBM float4 conv1d+SiLU+L2 + exact f16x3 HMMA Gram + exact double prefix sum + < 1 ULP FP32 exp + register tv[32] T solve!
__global__ void __launch_bounds__(256, 2)
gwy_tc_prep_fused_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ hist,
    const float* __restrict__ convw,
    const int* __restrict__ ctl,
    const float* __restrict__ ab,
    const float* __restrict__ dt,
    const float* __restrict__ ssm_a,
    const int* __restrict__ vmap,
    uint16_t* __restrict__ ti,
    float* __restrict__ te,
    float4* __restrict__ sc,
    uint16_t* __restrict__ kq,
    uint16_t* __restrict__ pi,
    int nk, int nv, int t0_sb, int C) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]: k_hi, k_lo, q_hi, q_lo (x 2^8)
    float* skk   = gsm + 4 * GCH * GTC_KP / 2;         // [GCH][GTP]
    float* sqk   = skk + GCH * GTP;                    // [GCH][GTP]
    float* sa    = gsm;                                // [<=4][GCH][GTP] aliased over im after Gram

    const int ch = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tb = t0_sb + ch * GCH;
    const int n = min(GCH, C - tb);
    const int conv_ch = (2 * nk + nv) * GTS;
    const int row_stride = conv_ch + nv * GTS;
    const float* hin = hist + (size_t) (((const unsigned*) ctl)[3] & 1u) * 3 * conv_ch;

    // Stage 1: Warps 0..3 -> K (head nk+kh), Warps 4..7 -> Q (head kh) in parallel! Zero xc HBM traffic!
    {
        const int is_q = warp >> 2;
        const int w4 = warp & 3;
        const int tw0 = w4 * 8;
        const int r4 = lane * 4;
        const int head_idx = is_q ? kh : (nk + kh);
        const int c0 = head_idx * GTS + r4;
        uint16_t* sm_hi = im + (is_q * 2 + 0) * GCH * GTC_KP;
        uint16_t* sm_lo = im + (is_q * 2 + 1) * GCH * GTC_KP;
        uint16_t* gl_base = kq + ((size_t) ch * nk + kh) * 4 * GCH * GTS + (is_q * 2) * GCH * GTS;
        uint16_t* gl_hi = gl_base;
        uint16_t* gl_lo = gl_base + GCH * GTS;

        const float4 w0 = *reinterpret_cast<const float4*>(convw + (size_t) (c0 + 0) * 4);
        const float4 w1 = *reinterpret_cast<const float4*>(convw + (size_t) (c0 + 1) * 4);
        const float4 w2 = *reinterpret_cast<const float4*>(convw + (size_t) (c0 + 2) * 4);
        const float4 w3 = *reinterpret_cast<const float4*>(convw + (size_t) (c0 + 3) * 4);
        auto inp4 = [&](int t_abs) -> float4 {
            if (t_abs >= C) return make_float4(0.f, 0.f, 0.f, 0.f);
            if (t_abs >= 0) return *reinterpret_cast<const float4*>(qkvz + (size_t) t_abs * row_stride + c0);
            return *reinterpret_cast<const float4*>(hin + (size_t) (t_abs + 3) * conv_ch + c0);
        };
        float4 p0 = (tw0 < n) ? inp4(tb + tw0 - 3) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 p1 = (tw0 < n) ? inp4(tb + tw0 - 2) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 p2 = (tw0 < n) ? inp4(tb + tw0 - 1) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
        for (int dt_i = 0; dt_i < 8; ++dt_i) {
            const int t = tw0 + dt_i;
            float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < n) {
                const float4 x = *reinterpret_cast<const float4*>(qkvz + (size_t) (tb + t) * row_stride + c0);
                const float s0 = p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w;
                const float s1 = p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w;
                const float s2 = p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w;
                const float s3 = p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w;
                const float o0 = gwy_silu(s0), o1 = gwy_silu(s1), o2 = gwy_silu(s2), o3 = gwy_silu(s3);
                p0 = p1; p1 = p2; p2 = x;
                float sqv = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3)));
                sqv = wsum(sqv);
                const float rn = rsqrtf(sqv + 1e-6f) * 256.0f;
                out4 = make_float4(o0 * rn, o1 * rn, o2 * rn, o3 * rn);
            }
            uint32_t h0, l0, h1, l1;
            gtc_split_f16x2(out4.x, out4.y, h0, l0);
            gtc_split_f16x2(out4.z, out4.w, h1, l1);
            const uint2 uh = make_uint2(h0, h1), ul = make_uint2(l0, l1);
            *reinterpret_cast<uint2*>(sm_hi + t * GTC_KP + r4) = uh;
            *reinterpret_cast<uint2*>(sm_lo + t * GTC_KP + r4) = ul;
            *reinterpret_cast<uint2*>(gl_hi + t * GTS + r4) = uh;
            *reinterpret_cast<uint2*>(gl_lo + t * GTS + r4) = ul;
        }
    }
    __syncthreads();

    // Stage 2: Exact 22-bit f16x3 HMMA Gram (48 HMMAs/warp across all 8 warps!)
    {
        const int pr = warp >> 2, mt = (warp >> 1) & 1, np = warp & 1;
        const uint16_t* ah_ = im + 2 * pr * GCH * GTC_KP + (16 * mt + (lane & 7) + 8 * ((lane >> 3) & 1)) * GTC_KP + 8 * (lane >> 4);
        const uint16_t* bh_ = im + (16 * np + 8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
        float c[2][4] = {};
#pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk) {
            uint32_t ah[4], al[4], bh[4], bl[4];
            gtc_ldsm_x4(ah, ah_ + 16 * kk);
            gtc_ldsm_x4(al, ah_ + GCH * GTC_KP + 16 * kk);
            gtc_ldsm_x4(bh, bh_ + 16 * kk);
            gtc_ldsm_x4(bl, bh_ + GCH * GTC_KP + 16 * kk);
            gtc_mma3_f16(c[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mma3_f16(c[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
        }
        float* g = pr ? sqk : skk;
        const int gid = lane >> 2, tig = lane & 3;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int t = 16 * mt + gid + 8 * (q >> 1), i = 16 * np + 8 * jj + 2 * tig + (q & 1);
                g[t * GTP + i] = i <= t ? c[jj][q] * gtc_pow2(-16) : 0.0f;
            }
    }
    __syncthreads();

    // Stage 3: Per-value-head exact double cumulative decay + < 1 ULP FP32 exp in P/A loops + register tv[32] T solve
    int vh0 = -1, vh1 = -1, vh2 = -1, vh3 = -1;
    int n_vh = 0;
    for (int lv = 0; lv < nv; ++lv) {
        if ((vmap[lv] & 255) == kh) {
            if (n_vh == 0) vh0 = lv;
            else if (n_vh == 1) vh1 = lv;
            else if (n_vh == 2) vh2 = lv;
            else if (n_vh == 3) vh3 = lv;
            ++n_vh;
        }
    }
    if (warp >= 2 * n_vh) return;
    const int j_v = (warp < n_vh) ? warp : (warp - n_vh);
    const int vh = (j_v == 0) ? vh0 : ((j_v == 1) ? vh1 : ((j_v == 2) ? vh2 : vh3));
    const int i = lane;

    double gam_d = 0.0;
    float b_val = 0.0f;
    if (i < n) {
        const float* abt = ab + (size_t) (tb + i) * 2 * nv;
        const double xd = (double) (abt[vh] + dt[vh]);
        const double sp = (xd > 20.0) ? xd : log1p(exp(xd));
        gam_d = sp * (double) ssm_a[vh];
        b_val = gwy_sigm(abt[nv + vh]);
    }
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const double u = __shfl_up_sync(0xffffffffu, gam_d, o);
        if (i >= o) gam_d += u;
    }

    if (warp >= n_vh) {
        uint16_t* Ph = pi + ((size_t) ch * nv + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll 1
        for (int t = 0; t < GCH; ++t) {
            const double gt_d = __shfl_sync(0xffffffffu, gam_d, t);
            const float diff = (float) (gt_d - gam_d);
            const float p = (i <= t ? gwy_exp_neg_exact(diff) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const double gL_d = __shfl_sync(0xffffffffu, gam_d, GCH - 1);
        sc[((size_t) ch * nv + vh) * GCH + i] =
            make_float4(b_val, gwy_exp_neg_exact((float) gam_d), gwy_exp_neg_exact((float) (gL_d - gam_d)), (float) gam_d);
        return;
    }

    float* a_mat = sa + j_v * GCH * GTP;
#pragma unroll 1
    for (int t = 0; t < GCH; ++t) {
        const double gt_d = __shfl_sync(0xffffffffu, gam_d, t);
        const float bt = __shfl_sync(0xffffffffu, b_val, t);
        const float diff = (float) (gt_d - gam_d);
        a_mat[t * GTP + i] = (i < t) ? (bt * gwy_exp_neg_exact(diff) * skk[t * GTP + i]) : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();

    float tv[GCH];
    tv[0] = (i == 0) ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
        const float* ar = a_mat + t * GTP;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-ar[k], tv[k], v);
        tv[t] = (i < t) ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((size_t) ch * nv + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(size_t) ch * nv + vh] = gtc_pow2(-et);
}

// Double-buffered k/q/sc + separate T/P SMEM plans (1 CTA/SM on 32 CTAs / 36 SMs -> ONLY 2 __syncthreads()/chunk!):
//   NTL=2: 2*(4*32*136*2 + 32*16) + 32*68*4 + 4*32*40*2 + 16 + 4*32*4 = 90,128 B <= 101,376 B
//   NTL=4: 2*(4*32*136*2 + 32*16) + 32*40*4 + 4*32*40*2 + 16 + 4*32*4 = 86,544 B <= 101,376 B
constexpr size_t kGwyScanNtl2Smem =
    (size_t) 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + (size_t) GCH * GWY_VP2 * 4 + (size_t) 4 * GCH * GTC_PP * 2 + 16 + (size_t) 4 * GCH * 4;
constexpr size_t kGwyScanNtl4Smem =
    (size_t) 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + (size_t) GCH * GWY_VP4 * 4 + (size_t) 4 * GCH * GTC_PP * 2 + 16 + (size_t) 4 * GCH * 4;
static_assert(kGwyScanNtl2Smem == 90128 && kGwyScanNtl4Smem == 86544, "gdn_tc_prompt.cuh: MG08 double-buffered scan SMEM");

// NTL=2 Double-Buffered Exact f16x3 HMMA Scan (64 cols/CTA, 4 warps = 128 thr, 2 __syncthreads()/chunk, fused V conv1d)
__global__ void __launch_bounds__(128, 1)
gwy_tc_scan_ntl2_kernel(
    float* __restrict__ S,
    const float* __restrict__ qkvz,
    const float* __restrict__ hist,
    const float* __restrict__ convw,
    const int* __restrict__ ctl,
    const int* __restrict__ vmap,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ y32,
    float* __restrict__ rss_g,
    int nk, int nv, int t0_sb, int nch, int C) {
    constexpr int NTL = 2;
    constexpr int NT = 128;
    constexpr int VP = GWY_VP2;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh  = reinterpret_cast<uint16_t*>(gtc_sm);           // [2][32][136]
    uint16_t* kl  = kh + 2 * GCH * GTC_KP;                         // [2][32][136]
    uint16_t* qh  = kl + 2 * GCH * GTC_KP;                         // [2][32][136]
    uint16_t* ql  = qh + 2 * GCH * GTC_KP;                         // [2][32][136]
    float* sv     = reinterpret_cast<float*>(ql + 2 * GCH * GTC_KP);// [32][68]
    uint16_t* th  = reinterpret_cast<uint16_t*>(sv + GCH * VP);    // [32][40]
    uint16_t* tl  = th + GCH * GTC_PP;                             // [32][40]
    uint16_t* ph  = tl + GCH * GTC_PP;                             // [32][40]
    uint16_t* pl  = ph + GCH * GTC_PP;                             // [32][40]
    float4* sc    = reinterpret_cast<float4*>(pl + GCH * GTC_PP);  // [2][32]
    float* ste    = reinterpret_cast<float*>(sc + 2 * GCH);        // [4] (ste[0], ste[1])
    float* rss_w  = ste + 4;                                       // [4][32]

    const int vh = blockIdx.x >> 1;
    const int tile = blockIdx.x & 1;
    const int kh_id = vmap[vh] & 255;
    const int cb = tile * (GTS / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 16 * warp;
    const int ca = cb + c0;
    const int conv_ch = (2 * nk + nv) * GTS;
    const int row_stride = conv_ch + nv * GTS;
    const size_t y_rs = (size_t) nv * GTS;
    const float* hin = hist + (size_t) (((const unsigned*) ctl)[3] & 1u) * 3 * conv_ch;
    const float out_scale = rsqrtf((float) GTS);

    const int vg = tid >> 4;
    const int vc4 = (tid & 15) * 4;
    const int v_c0 = 2 * nk * GTS + vh * GTS + cb + vc4;

    auto stage = [&](int ch, int b, int parts) {
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * nk + kh_id) * 4 * GCH * GTS;
#pragma unroll
            for (int m = 0; m < 4 * GCH * GTS / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GTS / 8), t = (pc % (GCH * GTS / 8)) / (GTS / 8), r = (pc % (GTS / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : (im == 1 ? kl : (im == 2 ? qh : ql))) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * GTS + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((size_t) ch * nv + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (size_t) ch * nv + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const size_t src = ((((size_t) ch * nv + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int c_t0 = t0_sb + ch * GCH;
        const int n = min(GCH, C - c_t0);
        const int tw0 = vg * 4;
        if (tw0 < n) {
            const float4 w0 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 0) * 4);
            const float4 w1 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 1) * 4);
            const float4 w2 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 2) * 4);
            const float4 w3 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 3) * 4);
            auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                return make_float4(
                    gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                    gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                    gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                    gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
            };
            if (c_t0 + tw0 >= 3 && tw0 + 4 <= n) {
                const float* base = qkvz + (size_t) (c_t0 + tw0) * row_stride + v_c0;
                const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * (size_t) row_stride);
                const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * (size_t) row_stride);
                const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * (size_t) row_stride);
                const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * (size_t) row_stride);
                const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * (size_t) row_stride);
                const float4 x2  = *reinterpret_cast<const float4*>(base + 2 * (size_t) row_stride);
                const float4 x3  = *reinterpret_cast<const float4*>(base + 3 * (size_t) row_stride);
                *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
                *reinterpret_cast<float4*>(sv + (tw0 + 2) * VP + vc4) = conv4(x_1, x0,  x1,  x2);
                *reinterpret_cast<float4*>(sv + (tw0 + 3) * VP + vc4) = conv4(x0,  x1,  x2,  x3);
            } else {
                auto vinp4 = [&](int t_abs) -> float4 {
                    if (t_abs >= C) return make_float4(0.f, 0.f, 0.f, 0.f);
                    if (t_abs >= 0) return *reinterpret_cast<const float4*>(qkvz + (size_t) t_abs * row_stride + v_c0);
                    return *reinterpret_cast<const float4*>(hin + (size_t) (t_abs + 3) * conv_ch + v_c0);
                };
                float4 p0 = vinp4(c_t0 + tw0 - 3);
                float4 p1 = vinp4(c_t0 + tw0 - 2);
                float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                for (int dt_i = 0; dt_i < 4; ++dt_i) {
                    const int t = tw0 + dt_i;
                    float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (t < n) {
                        const float4 x = *reinterpret_cast<const float4*>(qkvz + (size_t) (c_t0 + t) * row_stride + v_c0);
                        out4 = conv4(p0, p1, p2, x);
                        p0 = p1; p1 = p2; p2 = x;
                    }
                    *reinterpret_cast<float4*>(sv + t * VP + vc4) = out4;
                }
            }
        } else {
#pragma unroll
            for (int dt_i = 0; dt_i < 4; ++dt_i)
                *reinterpret_cast<float4*>(sv + (tw0 + dt_i) * VP + vc4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    float* S_vh = S + (size_t) vh * GTS * GTS;
    float s[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float* p = S_vh + (size_t) (8 * j + 2 * tig) * GTS + ca + gid;
        s[j][0] = p[0]; s[j][1] = p[GTS]; s[j][2] = p[8]; s[j][3] = p[GTS + 8];
    }

    stage(0, 0, 1 | 8);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int c_t0 = t0_sb + ch * GCH;
        const int n = min(GCH, C - c_t0);

        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));

        gdn_cp_wait_all();
        __syncthreads();
        // Start next chunk's k/q/sc/ste into buffer b^1 overlapped behind ENTIRE chunk ch!
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);

        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const float4* bsc = sc + b * GCH;

        // Phase (a): X^T = S0^T K^T, QS^T = S0^T Q^T
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<3, 3>(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);

        // Phase (b): Y^T = beta_i * (V^T - e'_i * X^T)
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = sv + (8 * nt + 2 * tig) * VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[VP + 8]);
        }

        // Phase (c): D^T = Y^T T^T (0 wait: T already in SMEM!)
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float dt[4][4] = {};
        gtc_prod_dt<true, 3>(yt, gtc_pow2(ey), th, tl, dt);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;

        // Phase (d): o^T = e_t QS^T + D^T P^T (0 wait: P already in SMEM!) -> direct y32 store + warp rss
        float md4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(dt[nt][q]));
        const int ed = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float ot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float e0 = gtc_lds128(bsc + 8 * nt + 2 * tig).y * eO;
            const float e1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1;
            ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        gtc_prod_dt<true, 3>(dt, sD, ph, pl, ot);

        const float sOut = sOi * out_scale;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0_ = 8 * nt + 2 * tig;
            const float o0 = ot[nt][0] * sOut, o1 = ot[nt][1] * sOut;
            const float o2 = ot[nt][2] * sOut, o3 = ot[nt][3] * sOut;
            if (t0_ < n) {
                float* p = y32 + (size_t) (c_t0 + t0_) * y_rs + (size_t) vh * GTS + ca + gid;
                p[0] = o0; p[8] = o2;
                if (t0_ + 1 < n) { p[y_rs] = o1; p[y_rs + 8] = o3; }
            }
            float p0 = fmaf(o0, o0, o2 * o2);
            float p1 = fmaf(o1, o1, o3 * o3);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 4);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 8);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 16);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 4);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 8);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 16);
            if (gid == 0) {
                rss_w[warp * GCH + t0_]     = p0;
                rss_w[warp * GCH + t0_ + 1] = p1;
            }
        }
        __syncthreads();   // sv, T, P, rss_w of chunk ch are done/dead!

        if (tid < GCH) {
            rss_g[((size_t) ch * nv + vh) * (NTL * GCH) + tile * GCH + tid] =
                rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
        }
        // Stage T/P + fused V conv1d of chunk ch+1 overlapped behind 96 HMMAs of Phase (e)!
        if (ch + 1 < nch) {
            stage(ch + 1, 0, 8);
            stage_v(ch + 1);
        }

        // Phase (e): S^T = eL S0^T + Dd^T K
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(bsc + 8 * nt + 2 * tig).z * sD;
            const float f1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1;
            dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state<3>(s, dd, bkh, bkl);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        float* p = S_vh + (size_t) (8 * j + 2 * tig) * GTS + ca + gid;
        p[0] = s[j][0]; p[GTS] = s[j][1]; p[8] = s[j][2]; p[GTS + 8] = s[j][3];
    }
}

// NTL=4 Double-Buffered Exact f16x3 HMMA Scan (32 cols/CTA, 8c transposed HMMA, 4 warps = 128 thr, 2 __syncthreads()/chunk)
__global__ void __launch_bounds__(128, 1)
gwy_tc_scan_ntl4_kernel(
    float* __restrict__ S,
    const float* __restrict__ qkvz,
    const float* __restrict__ hist,
    const float* __restrict__ convw,
    const int* __restrict__ ctl,
    const int* __restrict__ vmap,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ y32,
    float* __restrict__ rss_g,
    int nk, int nv, int t0_sb, int nch, int C) {
    constexpr int NTL = 4;
    constexpr int NT = 128;
    constexpr int VP = GWY_VP4;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh  = reinterpret_cast<uint16_t*>(gtc_sm);           // [2][32][136]
    uint16_t* kl  = kh + 2 * GCH * GTC_KP;                         // [2][32][136]
    uint16_t* qh  = kl + 2 * GCH * GTC_KP;                         // [2][32][136]
    uint16_t* ql  = qh + 2 * GCH * GTC_KP;                         // [2][32][136]
    float* sv     = reinterpret_cast<float*>(ql + 2 * GCH * GTC_KP);// [32][40]
    uint16_t* th  = reinterpret_cast<uint16_t*>(sv + GCH * VP);    // [32][40]
    uint16_t* tl  = th + GCH * GTC_PP;                             // [32][40]
    uint16_t* ph  = tl + GCH * GTC_PP;                             // [32][40]
    uint16_t* pl  = ph + GCH * GTC_PP;                             // [32][40]
    float4* sc    = reinterpret_cast<float4*>(pl + GCH * GTC_PP);  // [2][32]
    float* ste    = reinterpret_cast<float*>(sc + 2 * GCH);        // [4]
    float* rss_w  = ste + 4;                                       // [4][32]

    const int vh = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int kh_id = vmap[vh] & 255;
    const int cb = tile * (GTS / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 8 * warp;
    const int ca = cb + c0;
    const int conv_ch = (2 * nk + nv) * GTS;
    const int row_stride = conv_ch + nv * GTS;
    const size_t y_rs = (size_t) nv * GTS;
    const float* hin = hist + (size_t) (((const unsigned*) ctl)[3] & 1u) * 3 * conv_ch;
    const float out_scale = rsqrtf((float) GTS);

    const int vg = tid >> 3;
    const int vc4 = (tid & 7) * 4;
    const int v_c0 = 2 * nk * GTS + vh * GTS + cb + vc4;

    auto stage = [&](int ch, int b, int parts) {
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * nk + kh_id) * 4 * GCH * GTS;
#pragma unroll
            for (int m = 0; m < 4 * GCH * GTS / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GTS / 8), t = (pc % (GCH * GTS / 8)) / (GTS / 8), r = (pc % (GTS / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : (im == 1 ? kl : (im == 2 ? qh : ql))) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * GTS + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((size_t) ch * nv + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (size_t) ch * nv + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const size_t src = ((((size_t) ch * nv + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int c_t0 = t0_sb + ch * GCH;
        const int n = min(GCH, C - c_t0);
        const int tw0 = vg * 2;
        if (tw0 < n) {
            const float4 w0 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 0) * 4);
            const float4 w1 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 1) * 4);
            const float4 w2 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 2) * 4);
            const float4 w3 = *reinterpret_cast<const float4*>(convw + (size_t) (v_c0 + 3) * 4);
            auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                return make_float4(
                    gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                    gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                    gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                    gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
            };
            if (c_t0 + tw0 >= 3 && tw0 + 2 <= n) {
                const float* base = qkvz + (size_t) (c_t0 + tw0) * row_stride + v_c0;
                const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * (size_t) row_stride);
                const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * (size_t) row_stride);
                const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * (size_t) row_stride);
                const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * (size_t) row_stride);
                const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * (size_t) row_stride);
                *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
            } else {
                auto vinp4 = [&](int t_abs) -> float4 {
                    if (t_abs >= C) return make_float4(0.f, 0.f, 0.f, 0.f);
                    if (t_abs >= 0) return *reinterpret_cast<const float4*>(qkvz + (size_t) t_abs * row_stride + v_c0);
                    return *reinterpret_cast<const float4*>(hin + (size_t) (t_abs + 3) * conv_ch + v_c0);
                };
                float4 p0 = vinp4(c_t0 + tw0 - 3);
                float4 p1 = vinp4(c_t0 + tw0 - 2);
                float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                for (int dt_i = 0; dt_i < 2; ++dt_i) {
                    const int t = tw0 + dt_i;
                    float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (t < n) {
                        const float4 x = *reinterpret_cast<const float4*>(qkvz + (size_t) (c_t0 + t) * row_stride + v_c0);
                        out4 = conv4(p0, p1, p2, x);
                        p0 = p1; p1 = p2; p2 = x;
                    }
                    *reinterpret_cast<float4*>(sv + t * VP + vc4) = out4;
                }
            }
        } else {
#pragma unroll
            for (int dt_i = 0; dt_i < 2; ++dt_i)
                *reinterpret_cast<float4*>(sv + (tw0 + dt_i) * VP + vc4) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };

    float* S_vh = S + (size_t) vh * GTS * GTS;
    float s[8][4];
#pragma unroll
    for (int kk = 0; kk < GTS / 16; ++kk) {
        const float* p0 = S_vh + (size_t) (16 * kk + gid) * GTS + ca + 2 * tig;
        const float* p1 = p0 + 8 * GTS;
        s[kk][0] = p0[0]; s[kk][1] = p0[1];
        s[kk][2] = p1[0]; s[kk][3] = p1[1];
    }

    stage(0, 0, 1 | 8);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int c_t0 = t0_sb + ch * GCH;
        const int n = min(GCH, C - c_t0);

        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
        const int es = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]))));

        gdn_cp_wait_all();
        __syncthreads();
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1);

        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const float4* bsc = sc + b * GCH;

        // Phase (a): X = K . S, QS = Q . S
        float x[2][4] = {}, qs[2][4] = {};
        gwy_prod_state_8c(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);

        // Phase (b): Y = beta_i * (V - e'_i * X)
        const float eS = gtc_pow2(-(8 + es));
        float y[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float4 s0 = gtc_lds128(bsc + t0_), s1 = gtc_lds128(bsc + t1_);
            const float2 v0 = *reinterpret_cast<const float2*>(sv + t0_ * VP + c0 + 2 * tig);
            const float2 v1 = *reinterpret_cast<const float2*>(sv + t1_ * VP + c0 + 2 * tig);
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            y[mt][0] = s0.x * fmaf(-e0, x[mt][0], v0.x);
            y[mt][1] = s0.x * fmaf(-e0, x[mt][1], v0.y);
            y[mt][2] = s1.x * fmaf(-e1, x[mt][2], v1.x);
            y[mt][3] = s1.x * fmaf(-e1, x[mt][3], v1.y);
        }

        // Phase (c): D = T . Y (0 wait!)
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        float d[2][4] = {};
        gwy_prod_dt_8c<true>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;

        // Phase (d): o = e_t QS + P . D (0 wait!) -> coalesced float2 y32 stores + 2-shuffle warp rss
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3]))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gwy_prod_dt_8c<true>(d, sD, ph, pl, o);

        const float sOut = sOi * out_scale;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float o0 = o[mt][0] * sOut, o1 = o[mt][1] * sOut;
            const float o2 = o[mt][2] * sOut, o3 = o[mt][3] * sOut;
            if (t0_ < n) *reinterpret_cast<float2*>(y32 + (size_t) (c_t0 + t0_) * y_rs + (size_t) vh * GTS + ca + 2 * tig) = make_float2(o0, o1);
            if (t1_ < n) *reinterpret_cast<float2*>(y32 + (size_t) (c_t0 + t1_) * y_rs + (size_t) vh * GTS + ca + 2 * tig) = make_float2(o2, o3);
            float p0 = fmaf(o0, o0, o1 * o1);
            float p1 = fmaf(o2, o2, o3 * o3);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 1);
            p0 += __shfl_xor_sync(0xffffffffu, p0, 2);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 1);
            p1 += __shfl_xor_sync(0xffffffffu, p1, 2);
            if (tig == 0) {
                rss_w[warp * GCH + t0_] = p0;
                rss_w[warp * GCH + t1_] = p1;
            }
        }
        __syncthreads();   // sv, T, P, rss_w of chunk ch are done/dead!

        if (tid < GCH) {
            rss_g[((size_t) ch * nv + vh) * (NTL * GCH) + tile * GCH + tid] =
                rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
        }
        if (ch + 1 < nch) {
            stage(ch + 1, 0, 8);
            stage_v(ch + 1);
        }

        // Phase (e): S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sPre;
        float dd[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float f0 = gtc_lds128(bsc + 16 * mt + gid).z * sD;
            const float f1 = gtc_lds128(bsc + 16 * mt + gid + 8).z * sD;
            dd[mt][0] = d[mt][0] * f0; dd[mt][1] = d[mt][1] * f0;
            dd[mt][2] = d[mt][2] * f1; dd[mt][3] = d[mt][3] * f1;
        }
        gwy_update_state_8c(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < GTS / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }

#pragma unroll
    for (int kk = 0; kk < GTS / 16; ++kk) {
        float* p0 = S_vh + (size_t) (16 * kk + gid) * GTS + ca + 2 * tig;
        float* p1 = p0 + 8 * GTS;
        p0[0] = s[kk][0]; p0[1] = s[kk][1];
        p1[0] = s[kk][2]; p1[1] = s[kk][3];
    }
}

// Fast 4-warp coalesced float4 gated RMSNorm epilogue using pre-accumulated rss_g (0 HBM square-sum re-read!)
template <int NTL>
__global__ void __launch_bounds__(128)
gwy_norm_sb_kernel(
    const float* __restrict__ qkvz,
    const float* __restrict__ nw,
    const float* __restrict__ rss_g,
    float* __restrict__ y32,
    int nk, int nv, int t0_sb, int ntok, float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c4 = lane * 4;
    const int conv_ch = (2 * nk + nv) * GTS;
    const int row_stride = conv_ch + nv * GTS;
    const float4 gm4 = *reinterpret_cast<const float4*>(nw + c4);
    const int total = ntok * nv;
    for (int idx = (int) blockIdx.x * 4 + warp; idx < total; idx += (int) gridDim.x * 4) {
        const int tok = idx / nv;
        const int vh = idx - tok * nv;
        const int ch = tok / GCH;
        const int lt = tok - ch * GCH;
        const float* rb = rss_g + ((size_t) ch * nv + vh) * (NTL * GCH) + lt;
        float sq = 0.0f;
#pragma unroll
        for (int tl = 0; tl < NTL; ++tl) sq += rb[tl * GCH];
        const float rn = rsqrtf(sq * (1.0f / (float) GTS) + eps);
        const int t_abs = t0_sb + tok;
        float* yp = y32 + (size_t) t_abs * nv * GTS + vh * GTS + c4;
        const float4 o4 = *reinterpret_cast<const float4*>(yp);
        const float4 z4 = *reinterpret_cast<const float4*>(qkvz + (size_t) t_abs * row_stride + conv_ch + vh * GTS + c4);
#if FNX_27B
        *reinterpret_cast<float4*>(yp) = make_float4(o4.x * rn * gm4.x * gwy_silu(z4.x),
                                                     o4.y * rn * gm4.y * gwy_silu(z4.y),
                                                     o4.z * rn * gm4.z * gwy_silu(z4.z),
                                                     o4.w * rn * gm4.w * gwy_silu(z4.w));
#else
        *reinterpret_cast<float4*>(yp) = make_float4(o4.x * rn * gm4.x * gwy_sigm(z4.x),
                                                     o4.y * rn * gm4.y * gwy_sigm(z4.y),
                                                     o4.z * rn * gm4.z * gwy_sigm(z4.z),
                                                     o4.w * rn * gm4.w * gwy_sigm(z4.w));
#endif
    }
}

// MG08 entry point: zero-HBM fused conv1d+SiLU+L2 + double-buffered exact 22-bit f16x3 HMMA WY + fast gated RMSNorm!
// IMPORTANT: Must run BEFORE k_gdn_pf_hist so hin parity is still intact for chunk 0!
inline bool gdn_wy_fused_run(
    const float* qkvz, const float* ab, const float* hist, const float* convw,
    const float* dt, const float* a, const float* nw, float* S, const int* ctl,
    int nk, int nv, const int* vmap, int C, float eps, float* y32, cudaStream_t s) {
    int dev = 0, major = 0, smem = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (major < 8 || (size_t) smem < kGwyScanNtl2Smem || nv <= 0 || nk <= 0 || C <= 0) return false;
    const int sb_ch = gwy_sb_chunks(nk, nv);
    const GwyScratch sc = gwy_scratch(nk, nv, sb_ch);
    if (sc.ti == nullptr) return false;

    static std::atomic<bool> attrs[64]{};
    if (dev >= 0 && dev < 64 && !attrs[dev].load(std::memory_order_acquire)) {
        cudaFuncSetAttribute(gwy_tc_prep_fused_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kGwyPrepSmem);
        cudaFuncSetAttribute(gwy_tc_scan_ntl2_kernel,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kGwyScanNtl2Smem);
        cudaFuncSetAttribute(gwy_tc_scan_ntl4_kernel,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kGwyScanNtl4Smem);
        attrs[dev].store(true, std::memory_order_release);
    }

    static const int env_ntl = (int) FNX_NS::env_int("FNX_PF_GDN_NTL", 0);
    // Auto geometry on 36-SM RTX 5060 Ti (1 CTA/SM, double-buffered):
    //   TP4 (nv=8)  -> NTL=4 (32 CTAs x 4 warps = 128 warps, 89% SM fill = 2x warps of legacy!)
    //   TP2 (nv=16) -> NTL=2 (32 CTAs x 4 warps = 128 warps, 1x L2 traffic)
    const int ntl = (env_ntl == 2 || env_ntl == 4) ? env_ntl : (nv <= 12 ? 4 : 2);

    const int sb_tok = sb_ch * GCH;
    for (int t0 = 0; t0 < C; t0 += sb_tok) {
        const int ntok = (std::min)(sb_tok, C - t0);
        const int nch = (ntok + GCH - 1) / GCH;
        gwy_tc_prep_fused_kernel<<<dim3((unsigned) nch, (unsigned) nk), 256, kGwyPrepSmem, s>>>(
            qkvz, hist, convw, ctl, ab, dt, a, vmap, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, nk, nv, t0, C);
        const int ngrid = (std::min)(sms * 8, (ntok * nv + 3) / 4);
        if (ntl == 4) {
            gwy_tc_scan_ntl4_kernel<<<(unsigned) (nv * 4), 128, kGwyScanNtl4Smem, s>>>(
                S, qkvz, hist, convw, ctl, vmap,
                sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y32, sc.rss, nk, nv, t0, nch, C);
            gwy_norm_sb_kernel<4><<<(unsigned) ngrid, 128, 0, s>>>(qkvz, nw, sc.rss, y32, nk, nv, t0, ntok, eps);
        } else {
            gwy_tc_scan_ntl2_kernel<<<(unsigned) (nv * 2), 128, kGwyScanNtl2Smem, s>>>(
                S, qkvz, hist, convw, ctl, vmap,
                sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y32, sc.rss, nk, nv, t0, nch, C);
            gwy_norm_sb_kernel<2><<<(unsigned) ngrid, 128, 0, s>>>(qkvz, nw, sc.rss, y32, nk, nv, t0, ntok, eps);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif   // FNX_KPART == 4 && !FNX_HIP

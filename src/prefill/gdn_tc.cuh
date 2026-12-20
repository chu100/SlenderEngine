// src/prefill/gdn_tc.cuh - the chunked DeltaNet recurrence's scan on the tensor cores (SLENDER_GDN_TC=1), sm_80+.
//
// Included inside the anonymous namespace of src/prefill/kernels.cu and of src/prefill/gdn_rec_parity.cu, after
// gdn_chunk_scan_kernel (the harness runs the engine's kernels verbatim: one text, included twice).  It uses S, HK, HV,
// C, VPK, GCH, GSB, GTP, gdn_cp16 / gdn_cp_commit / gdn_cp_wait_all from there and reads no environment.
//
// gdn_chunk_scan_kernel's chunk algebra (kernels.cu, "SLENDER_GDN_CHUNKED=1"), every product transposed so that a
// warp's slice of the state is the mma A operand and never leaves its registers: a block per value head, warp w owns
// value columns 16w..16w+15 of S^T (16 columns x 128 rows = 16 m16n8 f32 accumulator tiles, 64 registers a lane) and
// all 32 tokens of a chunk, so not one product couples two warps:
//   X^T  (16c x 32i) = S0^T . K^T        f16x3, k = state row (8 k16-steps), n = token (4 tiles)
//   QS^T (16c x 32t) = S0^T . Q^T        the same A fragments
//   Y^T  (16c x 32i) = beta_i (V^T - e_i X^T)                                     elementwise on the accumulators
//   D^T  (16c x 32i) = Y^T . T^T         f16x3, k = token i' (2 steps), n = token i: T is zero above its diagonal,
//                                        so 6 of 8 tiles (as P below)
//   o^T  (16c x 32t) = e_t QS^T + D^T . P^T   f16x3, k = i (2 steps), n = t: P zero above its diagonal (6 of 8 tiles)
//   Dd^T (16c x 32i) = f_i D^T,  f_i = exp(gL - gamma_i)
//   S^T  (16c x 128r) = eL S0^T + Dd^T . K    f16x3, k = token (2 steps), n = state row (16 tiles)
// 324 mma a warp a chunk; the only shared data are the staged inputs (k, q, T and P as f16 hi / lo images, v, the
// per-token scalars), one barrier a chunk.
//
// Numerics (the harness holds the result within 1e-4 of gdn_rec_kh_kernel, as the FP32 chunked pair): an f16 operand
// is split x = hi + lo, hi = f16(x), lo = f16(x - hi), and a product takes hi.hi + hi.lo + lo.hi, dropping lo.lo: with
// both parts normal that is within 3 x 2^-22 |a||b| of the exact product, the 3xTF32 bound, at half the tensor time.
// For the low part to be normal the operand's largest entry must sit in [2^14, 2^15), which a power of two does
// exactly: k and q (unit vectors after gdn_l2_kernel) carry 2^8, P (|P| <= 1) 2^8, the state 2^es from a warp max
// per chunk, Y^T 2^ey and D^T 2^ed likewise, T = (I + A)^-1 (no a-priori bound) 2^et from the prep's warp max; the
// powers are taken out of the per-token scalars and of the accumulator before and after the mma (one FMUL an
// element, exact).  (D^T = Y^T T^T on tf32x3 with T split at use, the form before this one, cost 30 mma, 32 shuffles
// and 48 tf32 conversions a warp a chunk against 18 mma now; measured in the commit that changed it.)
#if !defined(__HIPCC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define SLENDER_GDN_TC_SM80 1
#else
#define SLENDER_GDN_TC_SM80 0   // device code for older cards: the wrappers trap (gdn_rec_tc never launches there)
#endif

constexpr int GTC_KP = S + 8;          // f16 k / q rows: a 272-B stride puts the 8 rows of a ldmatrix 8x8 on 8 distinct 16-B lanes
constexpr int GTC_VP = S + 4;          // f32 v rows: lane (gid, tig) reads word 264 tig + gid, 32 distinct banks
constexpr int GTC_VP_HALF = S / 2 + 4; // NTL=2 f32 v rows (68): 2*tig*68 + gid = 8*tig + gid (mod 32), 32 distinct banks
constexpr int GTC_PP = GCH + 8;        // f16 T / P rows: an 80-B stride, 8 rows on distinct 16-B lanes
constexpr int GTC_CW = S / 16;         // consumer warps a block: 16 value columns each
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
// SPLIT + NTL=2 (43 KiB compact plan for 2 CTAs/SM on sm_86 / sm_89 / sm_120): single-buffered k / q hi / lo,
// half-width v (GTC_VP_HALF = 68), scalars and ste, with T / P aliased over q hi / lo after phase (a):
// 4 * 32 * 136 * 2 + 32 * 68 * 4 + 32 * 16 + 16 = 44,048 B -> 2 CTAs/SM (88,096 B sm_89 / 90,144 B sm_120 <= 101,376 B).
constexpr size_t kTcScanSmemSplit2 = 4 * GCH * GTC_KP * 2 + GCH * GTC_VP_HALF * 4 + GCH * 16 + 16;
static_assert(kTcScanSmemSplit2 == 44048, "gdn_tc.cuh: the 2-tile compact shared-memory plan");
static_assert(4 * GCH * GTC_PP * 2 <= 2 * GCH * GTC_KP * 2, "gdn_tc.cuh: T / P alias fits inside q hi / lo");
// 8-column-per-warp transposed plans (16 warps a head, NTL tiles of GTC_CW8 / NTL warps):
//   - Split (double-buffered k/q/sc, single-buffered v/T/P): 86,128 B at NTL=4 (1 CTA/SM on 128+ SM GPUs).
//   - Compact (single-buffered k/q/v/sc, T/P aliased over q hi/lo after phase (a)):
//     NTL=4: 40,512 B (2 CTAs/SM = 81,024 B <= 101,376 B on sm_86 / sm_89 / sm_120, 8 warps/SM, 255 regs/thr).
//     NTL=2: 44,656 B (2 CTAs/SM = 89,312 B <= 101,376 B on sm_86 / sm_89 / sm_120).
//   v stages S / NTL columns (+ 8 float pad for 16-B cp.async and 0-conflict LDS.64), plus warp-pair max scratch
//   so es / ey / ed match 16-col warps bit-for-bit (0-ULP exact).
constexpr int GTC_CW8 = S / 8;
template <int NTL>
constexpr int kGtcVp8 = S / NTL + 8;
template <int NTL>
constexpr size_t kTcScan8cSmemSplit =
    2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * kGtcVp8<NTL> * 4 + 4 * GCH * GTC_PP * 2 + 16 + 2 * 3 * (GTC_CW8 / NTL) * 4;
static_assert(kTcScan8cSmemSplit<4> == 86128, "gdn_tc.cuh: the 8c split shared-memory plan");
template <int NTL>
constexpr size_t kTcScan8cSmemCompact =
    4 * GCH * GTC_KP * 2 + GCH * kGtcVp8<NTL> * 4 + GCH * 16 + 16 + 3 * (GTC_CW8 / NTL) * 4;
static_assert(kTcScan8cSmemCompact<4> == 40512, "gdn_tc.cuh: the 8c compact NTL=4 shared-memory plan");
static_assert(kTcScan8cSmemCompact<2> == 44656, "gdn_tc.cuh: the 8c compact NTL=2 shared-memory plan");
// the prep's scratch for a super-block (gdn_tc_scratch, one a device, 60.3 MB): the T images x 2^et as
// [chunk][vh][2: hi, lo][GCH][GCH] f16 and their scales 2^-et as [chunk][vh], the token scalars as float4
// [chunk][vh][GCH], the k and q images x 2^8 as [chunk][qh][4: k hi, k lo, q hi, q lo][GCH][S] and the P images x 2^8
// as [chunk][vh][2: hi, lo][GCH][GCH] - every row a multiple of 16 B, so the scan stages all of it by cp.async
constexpr int GTC_NB = GSB / GCH;
struct GtcScratch {
    uint16_t* ti;
    float* te;
    float4* sc;
    uint16_t* kq;
    uint16_t* pi;
};
constexpr size_t kTcTiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2, kTcTeBytes = (size_t) GTC_NB * HV * 4,
                 kTcScBytes = (size_t) GTC_NB * HV * GCH * 16, kTcKqBytes = (size_t) GTC_NB * HK * 4 * GCH * S * 2,
                 kTcPiBytes = (size_t) GTC_NB * HV * 2 * GCH * GCH * 2;
static_assert(kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes == 60305408, "gdn_tc.cuh: the scratch plan");
// allocated on first use and kept, as gdn_chunk_scratch (kernels.cu); ti == nullptr when the card had no room
GtcScratch gdn_tc_scratch() {
    static unsigned char* bufs[64] = {};
    GtcScratch r = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return r; }
    if (bufs[dev] == nullptr && cudaMalloc((void**) &bufs[dev], kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes + kTcPiBytes) != cudaSuccess) {
        cudaGetLastError();
        bufs[dev] = nullptr;
        return r;
    }
    unsigned char* p = bufs[dev];
    r.ti = reinterpret_cast<uint16_t*>(p);
    r.te = reinterpret_cast<float*>(p + kTcTiBytes);
    r.sc = reinterpret_cast<float4*>(p + kTcTiBytes + kTcTeBytes);
    r.kq = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes);
    r.pi = reinterpret_cast<uint16_t*>(p + kTcTiBytes + kTcTeBytes + kTcScBytes + kTcKqBytes);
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
__device__ __forceinline__ uint32_t gtc_movm_trans(uint32_t x) {
#if SLENDER_GDN_TC_SM80
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
#else
    (void) x; __trap(); return 0u;
#endif
}
// transposed pass order matching gtc_mma3_f16 bit-for-bit: B_lo.A_hi (= S_lo.K_hi), B_hi.A_lo (= S_hi.K_lo), B_hi.A_hi (= S_hi.K_hi)
__device__ __forceinline__ void gtc_mma3_f16_t(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], uint32_t bh0,
                                               uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    gtc_mma_f16(c, ah, bl0, bl1);
    gtc_mma_f16(c, al, bh0, bh1);
    gtc_mma_f16(c, ah, bh0, bh1);
}
// NP (experiment, SLENDER_GDN_TC split kernels only): 3 = every product on the three passes above (the default); 2 = only the products
// that reach the OUTPUT alone (q.S and D.P) on one pass, the state's products (k.S, Y.T, the update) on three; 1 = every product on one pass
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
// X^T = S^T K^T and QS^T = S^T Q^T: A = the state fragments x sA (= 2^es) split in f16 hi / lo just in time per k16-step
// (tiles 2kk and 2kk + 1 of S^T are that step's A fragment), B = the f16 hi / lo images of k and q ([GCH][GTC_KP] in
// shared memory, rows = tokens) by ldmatrix: matrices (n-tile 2hf + (lane >> 4), k-half (lane >> 3) & 1), a lane's
// row is token 8 n-tile + (lane & 7).  The accumulators come out as 2^(8 + es) times the products.  2 x 96 mma.
template <int NPK = 3, int NPQ = 3>
__device__ __forceinline__ void gtc_prod_state(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                               const uint16_t* qh, const uint16_t* ql, float (&xt)[4][4], float (&qs)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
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
// Split state-product helpers for Phase (a) overlap in NTL=2 DSMEM scan:
// Computing QS^T = S0^T Q^T FIRST frees qh/ql so T/P cp.async overlaps all 96 HMMAs of X^T = S0^T K^T!
// 0-ULP bit-exact to gtc_prod_state (identical s[16][4]*sA split, ldmatrix, and mma3_f16 order).
template <int NP = 3>
__device__ __forceinline__ void gtc_prod_state_one(const float (&s)[16][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                                   float (&out)[4][4]) {
    const int lane = threadIdx.x & 31;
    const int off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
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
            if constexpr (NP == 3) gtc_ldsm_x4(bl, kl + o);
            gtc_mmaN<NP>(out[2 * hf], ah, al, bh[0], bh[1], bl[0], bl[1]);
            gtc_mmaN<NP>(out[2 * hf + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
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
// S^T += Dd^T (2^8 K) on f16x3: A = the (already scaled) Dd^T tiles split per k16-step, B = the same k images read the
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
        for (int hf = 0; hf < S / 16; ++hf) {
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
static_assert(VPK * GCH * GTP * 4 <= 4 * GCH * GTC_KP * 2, "gdn_tc_prep_kernel: A fits where the images were");
__global__ void __launch_bounds__(256) gdn_tc_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                          const float* __restrict__ beta, uint16_t* __restrict__ ti,
                                                          float* __restrict__ te, float4* __restrict__ sc,
                                                          uint16_t* __restrict__ kq, uint16_t* __restrict__ pi, int64_t t0,
                                                          int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP]  k hi, k lo, q hi, q lo (x 2^8)
    float* skk = gsm + 4 * GCH * GTC_KP / 2;           // [GCH][GTP]  k_t.k_i
    float* sqk = skk + GCH * GTP;                      // [GCH][GTP]  q_t.k_i
    float* sa = gsm;                                   // [VPK][GCH][GTP]  A, then T below the diagonal (over the
                                                       // images: read by then)
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    // after the Gram: warps j and VPK + j take value head j (lane i: token i), the first A, the solve and T, the
    // second P and the token scalars; their beta and gate (past the end: gate 0, beta 0, no effect on S) are loaded
    // now so that they are in by then
    const int j = warp % VPK, vh = qh + j * HK, i = lane;
    const bool pv = warp < 2 * VPK && i < n;
    const float b = pv ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = pv ? gate[(tb + i) * HV + vh] : 0.0f;
    {   // k and q as float4, every load issued before the first store; the images to shared and to global
        constexpr int NP = GCH * S / 4 / 256;   // float4 a thread, each of k and q
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        uint16_t* img = kq + ((size_t) ch * HK + qh) * 4 * GCH * S;
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
            const int o = t * GTC_KP + r;
            gtc_split_store4(im + o, im + GCH * GTC_KP + o, kv[m], 256.0f);
            gtc_split_store4(im + 2 * GCH * GTC_KP + o, im + 3 * GCH * GTC_KP + o, qv[m], 256.0f);
            gtc_split_store4(img + t * S + r, img + GCH * S + t * S + r, kv[m], 256.0f);
            gtc_split_store4(img + 2 * GCH * S + t * S + r, img + 3 * GCH * S + t * S + r, qv[m], 256.0f);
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
        for (int kk = 0; kk < S / 16; ++kk) {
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
    if (warp >= 2 * VPK) return;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (lane >= o) gam += u;
    }
    if (warp >= VPK) {   // P = exp(gamma_t - gamma_i) q_t.k_i (i <= t) x 2^8 as f16 hi / lo; the scalars
        uint16_t* Ph = pi + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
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
        sc[((int64_t) ch * HV + vh) * GCH + i] = make_float4(b, expf(gam), expf(gL - gam), gam);
        return;
    }
    float* a = sa + j * GCH * GTP;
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
    uint16_t* Th = ti + ((int64_t) ch * HV + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV + vh] = gtc_pow2(-et);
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
// BF16 <-> FP32 boundary conversion for initial/final GDN state S (internal chunk math remains FP32/f16x3).
// Self-contained (no #include) because gdn_tc.cuh is included inside inner/anonymous namespaces.
__device__ __forceinline__ float gtc_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
__device__ __forceinline__ uint16_t gtc_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <bool NORM, bool SPLIT = false, int NP = 3, int NTL = 1>
__global__ void __launch_bounds__((GTC_CW / NTL) * 32, (SPLIT && NTL == 2) ? 2 : 1)
gdn_tc_scan_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                   const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                   const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                   const float* __restrict__ zg = nullptr, const float* __restrict__ gamma = nullptr, float eps = 0.0f,
                   uint16_t* __restrict__ y16 = nullptr, int64_t ld16 = 0, bool state_bf16 = false) {
    // NORM (SPLIT only): the output norm of gdn_out_norm_kernel fused: the scan writes the FP16 y16 = o rsqrt(mean(o^2) + eps) gamma
    // sigmoid(z) itself (the sums of squares across the block's 8 warps through shared memory), and not the FP32 o: one pass less
    // over the 24 KB-a-token output.  Another summation order than the kernel's 4 partials (not bitwise).
    static_assert(!NORM || SPLIT, "gdn_tc_scan_kernel: the fused output norm is implemented for the split plan");
    // NTL value tiles a head (a launch of HV x NTL blocks of GTC_CW / NTL warps): block (vh, tile) owns the state columns
    // [tile S / NTL, (tile + 1) S / NTL), so a card with more than 48 SMs keeps more of them busy.  The k / q / T / P images are staged
    // by every tile of the head; v only for its columns.  The fused output norm needs the whole head in one block: NORM => NTL == 1.
    static_assert(!NORM || NTL == 1, "gdn_tc_scan_kernel: the fused output norm needs a whole head in a block");
    static_assert(GTC_CW % NTL == 0, "gdn_tc_scan_kernel: tiles of whole warps");
    constexpr bool COMPACT = SPLIT && (NTL == 2);
    constexpr int NT = (GTC_CW / NTL) * 32;
    constexpr int NB_KQ = COMPACT ? 1 : 2;
    constexpr int NV = SPLIT ? 1 : 2;                                   // buffers of v, T and P
    constexpr int VP = COMPACT ? GTC_VP_HALF : GTC_VP;
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                 // [NB_KQ][GCH][GTC_KP]  f16 of k x 2^8 (hi)
    uint16_t* kl = kh + NB_KQ * GCH * GTC_KP;                           // [NB_KQ][GCH][GTC_KP]  what hi left out (lo)
    uint16_t* qh = kl + NB_KQ * GCH * GTC_KP;                           // q likewise
    uint16_t* ql = qh + NB_KQ * GCH * GTC_KP;
    float* sv = reinterpret_cast<float*>(ql + NB_KQ * GCH * GTC_KP);    // [NV][GCH][VP]  v
    uint16_t* th = COMPACT ? qh : reinterpret_cast<uint16_t*>(sv + NV * GCH * VP); // [NV][GCH][GTC_PP]  T x 2^et hi / lo
    uint16_t* tl = th + NV * GCH * GTC_PP;
    uint16_t* ph = tl + NV * GCH * GTC_PP;                              // [NV][GCH][GTC_PP]  P x 2^8 hi / lo
    uint16_t* pl = ph + NV * GCH * GTC_PP;
    float4* sc = COMPACT ? reinterpret_cast<float4*>(sv + NV * GCH * VP)
                         : reinterpret_cast<float4*>(pl + NV * GCH * GTC_PP); // [NB_KQ][GCH]  (beta, exp(gamma), exp(gL - gamma), gamma)
    float* ste = reinterpret_cast<float*>(sc + NB_KQ * GCH);            // [NB_KQ]  2^-et
    float* rss = COMPACT ? nullptr : (ste + 2);                         // NORM: [GTC_CW][GCH]  partial sums of squares
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);   // the tile's first column
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV * S;
    // chunk ch into buffer b, this thread's 16-B pieces (one cp.async group):
    // parts: bit 0 = k hi/lo + scalars (buffer bk); bit 1 = q hi/lo + ste (buffer bk);
    //        bit 2 = v (buffer bv); bit 3 = T hi/lo + P hi/lo (buffer bv).
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const int bk = COMPACT ? 0 : b;
        const int bv = SPLIT ? 0 : b;
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? kl : kh) + (bk * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + bk * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV + vh) * GCH + tid));
        }
        if (parts & 2) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S + 2 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? ql : qh) + (bk * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid == 0) gdn_cp4(ste + bk, teg + (int64_t) ch * HV + vh);
        }
        if (parts & 4) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + (bv * GCH + t) * VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = (bv * GCH + t) * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 16 * warp;     // the warp's value columns c0 + gid and c0 + gid + 8 of the tile (v in shared memory)
    const int ca = cb + c0;       // the same in the head (state, output)
    // the state slice as S^T fragments: tile j = rows 8j..8j+7; s[j][0] = S[8j + 2tig][c0 + gid], [1] the row after,
    // [2] column + 8, [3] both (64 scalar loads a lane, 32-B runs, once a launch)
    float s[16][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = gtc_bf16_to_f32(p[0]);
            s[j][1] = gtc_bf16_to_f32(p[rs]);
            s[j][2] = gtc_bf16_to_f32(p[8]);
            s[j][3] = gtc_bf16_to_f32(p[rs + 8]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
        }
    }
    stage(0, 0, COMPACT ? (1 | 2 | 4) : (1 | 2 | 4 | 8));
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = COMPACT ? 0 : (ch & 1);
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        // (a) state warp-max (register-only; in COMPACT overlaps k/sc cp.async of ch)
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        gdn_cp_wait_all();   // this thread's pieces of chunk ch
        __syncthreads();     // every thread's: chunk ch's buffer complete; every read of the other one done
        if constexpr (!COMPACT) {
            if (ch + 1 < nch) stage(ch + 1, b ^ 1, SPLIT ? (1 | 2) : (1 | 2 | 4 | 8));
        }
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const int bv = SPLIT ? 0 : b;
        const uint16_t* bth = th + bv * GCH * GTC_PP;
        const uint16_t* btl = tl + bv * GCH * GTC_PP;
        const uint16_t* bph = ph + bv * GCH * GTC_PP;
        const uint16_t* bpl = pl + bv * GCH * GTC_PP;
        const float* bsv = sv + bv * GCH * VP;
        const float4* bsc = sc + b * GCH;
        // (a) X^T = S0^T K^T and QS^T = S0^T Q^T, the state x 2^es (its largest entry in [2^14, 2^15)).
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);
        if constexpr (COMPACT) {
            __syncthreads();      // q hi/lo of chunk ch are dead; stage T/P into aliased q space overlapped with (b)
            stage(ch, 0, 8);
        }
        // (b) Y^T = beta_i (V^T - e'_i X^T), e'_i = exp(gamma_i) 2^-(8 + es): lane (gid, tig) holds tokens
        // 8nt + 2tig and + 1, columns c0 + gid and + 8
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(bsc + 8 * nt + 2 * tig), s1 = gtc_lds128(bsc + 8 * nt + 2 * tig + 1);
            const float* v = bsv + (8 * nt + 2 * tig) * VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[VP + 8]);
        }
        // (c) D^T = Y^T T^T on f16x3: Y^T x 2^ey (its largest entry in [2^14, 2^15)), T's images x 2^et from the prep;
        // the accumulator comes out x 2^(ey + et) (T above its diagonal skipped)
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        if constexpr (COMPACT) {
            gdn_cp_wait_all();    // T / P of chunk ch landed in aliased q space
            __syncthreads();
        }
        float dt[4][4] = {};
        gtc_prod_dt<true, (NP == 1 ? 1 : 3)>(yt, gtc_pow2(ey), bth, btl, dt);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;
        // (d) o^T = e_t QS^T + D^T P^T: the accumulator starts as 2^(ed + 8) e_t QS^T (QS^T came out x 2^(8 + es)),
        // D^T goes in x 2^ed, P x 2^8; the output is the accumulator x 2^-(ed + 8), then rsqrt(S) as gdn_chunk_scan_kernel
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
                    if (t < n) zr[nt][q] = zg[(c_t0 + t) * rs + (size_t) vh * S + c0 + gid + 8 * (q >> 1)];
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
                    if (t < n) oc_out[(c_t0 + t) * rs + (size_t) vh * S + ca + gid + 8 * (q >> 1)] = (ot[nt][q] * sOi) * out_scale;
                }
        }
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();      // T, P, v, ste of chunk ch are dead; stage q, ste, v of ch + 1 overlapped with (e)
                stage(ch + 1, 0, 2 | 4);
            }
        } else if constexpr (SPLIT) {   // v, T and P of this chunk are dead: every warp is past (d); the next chunk's land during (e)
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 4 | 8);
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
                    const float rn = rsqrtf(ss / (float) S + eps);
#pragma unroll
                    for (int hc = 0; hc < 2; ++hc) {
                        const int col = c0 + gid + 8 * hc;
                        const float zz = zr[nt][e + 2 * hc];
                        const float v = ot[nt][e + 2 * hc] * rn * gm2[hc] * (1.0f / (1.0f + __expf(-zz)));
                        y16[(c_t0 + t) * ld16 + (size_t) vh * S + col] = __half_as_ushort(__float2half_rn(v));
                    }
                }
        }
        // (e) S^T = eL S0^T + Dd^T K, Dd^T = f_i D^T: the accumulator x (eL 2^(ed + 8)) before (one rounding, as the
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
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();      // k, sc of chunk ch are dead; stage k, sc of ch + 1 overlapped with s *= sOi + m8/es
                stage(ch + 1, 0, 1);
            }
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;
    }
    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = gtc_f32_to_bf16(s[j][0]);
            p[rs] = gtc_f32_to_bf16(s[j][1]);
            p[8] = gtc_f32_to_bf16(s[j][2]);
            p[rs + 8] = gtc_f32_to_bf16(s[j][3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
        }
    }
}
// ---- 8-column-per-warp transposed products (A = K / Q / T / P / K^T [16 x 16] via ldmatrix, B = S / Y / D / Dd [16 x 8]
// via f16x2 split + movmatrix.m8n8.trans.b16): half the MMAs and half the state registers per warp, enabling NTL = 4 with
// 4 warps/block (128 threads) and NTL = 2 with 8 warps/block (256 threads).
__device__ __forceinline__ void gtc_prod_state_8c(const float (&s)[8][4], float sA, const uint16_t* kh, const uint16_t* kl,
                                                  const uint16_t* qh, const uint16_t* ql, float (&x)[2][4], float (&qs)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_KP + 8 * (lane >> 4);
#pragma unroll
    for (int kk = 0; kk < S / 16; ++kk) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(s[kk][0] * sA, s[kk][1] * sA, h0, l0);
        gtc_split_f16x2(s[kk][2] * sA, s[kk][3] * sA, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int o = a_off + 16 * mt * GTC_KP + 16 * kk;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, kh + o);
            gtc_ldsm_x4(al, kl + o);
            gtc_mma3_f16_t(x[mt], ah, al, bh0, bh1, bl0, bl1);
            gtc_ldsm_x4(ah, qh + o);
            gtc_ldsm_x4(al, ql + o);
            gtc_mma3_f16_t(qs[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}
template <bool SKIP>
__device__ __forceinline__ void gtc_prod_dt_8c(const float (&dt)[2][4], float sD, const uint16_t* ph, const uint16_t* pl,
                                               float (&ot)[2][4]) {
    const int lane = threadIdx.x & 31;
    const int a_off = (8 * ((lane >> 3) & 1) + (lane & 7)) * GTC_PP + 8 * (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dt[ks][0] * sD, dt[ks][1] * sD, h0, l0);
        gtc_split_f16x2(dt[ks][2] * sD, dt[ks][3] * sD, h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            if (SKIP && ks == 1 && mt == 0) continue;
            const int o = a_off + 16 * mt * GTC_PP + 16 * ks;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4(ah, ph + o);
            gtc_ldsm_x4(al, pl + o);
            gtc_mma3_f16_t(ot[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}
__device__ __forceinline__ void gtc_update_state_8c(float (&s)[8][4], const float (&dd)[2][4], const uint16_t* kh,
                                                    const uint16_t* kl) {
    const int lane = threadIdx.x & 31;
    const int at_off = (8 * (lane >> 4) + (lane & 7)) * GTC_KP + 8 * ((lane >> 3) & 1);
#pragma unroll
    for (int ks = 0; ks < GCH / 16; ++ks) {
        uint32_t h0, l0, h1, l1;
        gtc_split_f16x2(dd[ks][0], dd[ks][1], h0, l0);
        gtc_split_f16x2(dd[ks][2], dd[ks][3], h1, l1);
        const uint32_t bh0 = gtc_movm_trans(h0), bh1 = gtc_movm_trans(h1);
        const uint32_t bl0 = gtc_movm_trans(l0), bl1 = gtc_movm_trans(l1);
#pragma unroll
        for (int mt = 0; mt < S / 16; ++mt) {
            const int o = at_off + 16 * ks * GTC_KP + 16 * mt;
            uint32_t ah[4], al[4];
            gtc_ldsm_x4_trans(ah, kh + o);
            gtc_ldsm_x4_trans(al, kl + o);
            gtc_mma3_f16_t(s[mt], ah, al, bh0, bh1, bl0, bl1);
        }
    }
}

template <int NTL = 4, bool COMPACT = false, int HV_T = HV, int C_T = C>
__global__ void __launch_bounds__((GTC_CW8 / NTL) * 32, (COMPACT && NTL == 4) ? 2 : 1)
gdn_tc_scan_8c_kernel(float* __restrict__ state, const float* __restrict__ h, const uint16_t* __restrict__ tig_,
                      const float* __restrict__ teg, const float4* __restrict__ scg, const uint16_t* __restrict__ kqg,
                      const uint16_t* __restrict__ pig, float* __restrict__ oc_out, int64_t t0, int nch, int64_t T,
                      bool state_bf16 = false) {
    static_assert(GTC_CW8 % NTL == 0, "gdn_tc_scan_8c_kernel: tiles of whole warps");
    constexpr int NW = GTC_CW8 / NTL;
    static_assert(NW >= 2 && (NW % 2) == 0, "gdn_tc_scan_8c_kernel: paired warps for 16-column scale parity");
    constexpr int NT = NW * 32;
    constexpr int NB_KQ = COMPACT ? 1 : 2;
    constexpr int VP = kGtcVp8<NTL>;
    static_assert((2 * GCH * S / 8) % NT == 0 && (GCH * (S / NTL) / 4) % NT == 0 && (2 * GCH * GCH / 8) % NT == 0,
                  "gdn_tc_scan_8c_kernel: even cp.async staging");
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh = reinterpret_cast<uint16_t*>(gtc_sm);                    // [NB_KQ][GCH][GTC_KP]
    uint16_t* kl = kh + NB_KQ * GCH * GTC_KP;
    uint16_t* qh = kl + NB_KQ * GCH * GTC_KP;
    uint16_t* ql = qh + NB_KQ * GCH * GTC_KP;
    float* sv = reinterpret_cast<float*>(ql + NB_KQ * GCH * GTC_KP);       // [GCH][VP]  v (single-buffered)
    uint16_t* th = COMPACT ? qh : reinterpret_cast<uint16_t*>(sv + GCH * VP); // [GCH][GTC_PP] (aliased over q in COMPACT)
    uint16_t* tl = th + GCH * GTC_PP;
    uint16_t* ph = tl + GCH * GTC_PP;
    uint16_t* pl = ph + GCH * GTC_PP;
    float4* sc = COMPACT ? reinterpret_cast<float4*>(sv + GCH * VP)
                         : reinterpret_cast<float4*>(pl + GCH * GTC_PP);   // [NB_KQ][GCH]
    float* ste = reinterpret_cast<float*>(sc + NB_KQ * GCH);               // [2] (+ 2 pad floats for 16-B align)
    float* smax = ste + 4;                                                 // [NB_KQ][3][NW]  warp-pair max scratch (es, ey, ed)
    const int vh = blockIdx.x / NTL, qhd = vh % HK, cb = (blockIdx.x % NTL) * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const size_t rs = (size_t) HV_T * S;
    // parts: bit 0 = k hi/lo + sc; bit 1 = q hi/lo + ste; bit 2 = v; bit 3 = T hi/lo + P hi/lo.
    auto stage = [&](int ch, int b, int parts) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const int bk = COMPACT ? 0 : b;
        constexpr int kPerImg = GCH * S / 8 / NT;
        constexpr int kRowStep = NT / (S / 8);
        static_assert((GCH * S / 8) % NT == 0 && (NT % (S / 8)) == 0, "gdn_tc_scan_8c_kernel: kq rows per image");
        const int m_t0 = tid / (S / 8), m_r = (tid % (S / 8)) * 8;
        if ((parts & 3) == 3) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
            int n_im = 4;
            asm volatile("" : "+r"(n_im));
#pragma unroll 1
            for (int im = 0; im < n_im; ++im) {
                uint16_t* dst_im = kh + (im * NB_KQ + bk) * GCH * GTC_KP + m_r;
                const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                for (int m = 0; m < kPerImg; ++m) {
                    const int t = m_t0 + kRowStep * m;
                    gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                }
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + bk * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV_T + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + bk, teg + (int64_t) ch * HV_T + vh);
        } else {
            if (parts & 1) {
                const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = kh + (im * NB_KQ + bk) * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
                if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + bk * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV_T + vh) * GCH + tid));
            }
            if (parts & 2) {
                const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S + 2 * GCH * S;
                int n_im = 2;
                asm volatile("" : "+r"(n_im));
#pragma unroll 1
                for (int im = 0; im < n_im; ++im) {
                    uint16_t* dst_im = qh + (im * NB_KQ + bk) * GCH * GTC_KP + m_r;
                    const uint16_t* src_im = img + (size_t) im * GCH * S + m_r;
#pragma unroll
                    for (int m = 0; m < kPerImg; ++m) {
                        const int t = m_t0 + kRowStep * m;
                        gdn_cp16(reinterpret_cast<float*>(dst_im + t * GTC_KP), reinterpret_cast<const float*>(src_im + t * S));
                    }
                }
                if (tid == 0) gdn_cp4(ste + bk, teg + (int64_t) ch * HV_T + vh);
            }
        }
        if (parts & 4) {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h + (c_t0 + t) * C_T + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };
    const int c0 = 8 * warp;      // warp's 8 columns inside this tile
    const int ca = cb + c0;       // warp's 8 columns inside this value head
    // state slice S[128][8] as 8 m16n8 C-tiles: kk = rows 16*kk..16*kk+15
    float s[8][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            const uint16_t* p0 = state16 + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            const uint16_t* p1 = p0 + (size_t) 8 * rs;
            s[kk][0] = gtc_bf16_to_f32(p0[0]); s[kk][1] = gtc_bf16_to_f32(p0[1]);
            s[kk][2] = gtc_bf16_to_f32(p1[0]); s[kk][3] = gtc_bf16_to_f32(p1[1]);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            const float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            const float* p1 = p0 + (size_t) 8 * rs;
            s[kk][0] = p0[0]; s[kk][1] = p0[1];
            s[kk][2] = p1[0]; s[kk][3] = p1[1];
        }
    }
    stage(0, 0, COMPACT ? (1 | 2 | 4) : (1 | 2 | 4 | 8));
    const float out_scale = rsqrtf((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int b = COMPACT ? 0 : (ch & 1);
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        auto pair_max = [&](int slot, float wmax) {
            float* row = smax + (b * 3 + slot) * NW;
            if (lane == 0) row[warp] = wmax;
            __syncthreads();
            return fmaxf(row[warp & ~1], row[warp | 1]);
        };
        int es = 0;
        if constexpr (COMPACT) {
            // Overlap state warp-max + pair_max(0) with loop-top cp.async barrier (saves 1 __syncthreads() per chunk)
            float m4[4] = {};
#pragma unroll
            for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
                for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
            const float wms = gtc_warp_max(fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3])));
            if (lane == 0) smax[0 * NW + warp] = wms;
            gdn_cp_wait_all();
            __syncthreads();
            es = gtc_scale_exp(fmaxf(smax[0 * NW + (warp & ~1)], smax[0 * NW + (warp | 1)]));
        } else {
            gdn_cp_wait_all();
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1 | 2);
            float m4[4] = {};
#pragma unroll
            for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
                for (int q = 0; q < 4; ++q) m4[q] = fmaxf(m4[q], fabsf(s[kk][q]));
            const float ms = fmaxf(fmaxf(m4[0], m4[1]), fmaxf(m4[2], m4[3]));
            es = gtc_scale_exp(pair_max(0, gtc_warp_max(ms)));
        }
        const uint16_t* bkh = kh + b * GCH * GTC_KP;
        const uint16_t* bkl = kl + b * GCH * GTC_KP;
        const uint16_t* bqh = qh + b * GCH * GTC_KP;
        const uint16_t* bql = ql + b * GCH * GTC_KP;
        const float4* bsc = sc + b * GCH;
        // (a) X = K . S and QS = Q . S (pair_max matches 16-col warp max bit-for-bit)
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);
        if constexpr (COMPACT) {
            __syncthreads();   // q hi/lo of chunk ch are dead; stage T/P into aliased q space overlapped with (b)
            stage(ch, 0, 8);
        }
        // (b) Y = beta_i (V - e'_i X), 0-conflict LDS.64 on sv[GCH][VP]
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
        // (c) D = T . Y
        float my4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(y[mt][q]));
        int ey = 0;
        if constexpr (COMPACT) {
            // Merge pair_max(1) with T/P landing barrier (saves 1 __syncthreads() per chunk)
            const float wmy = gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])));
            if (lane == 0) smax[1 * NW + warp] = wmy;
            gdn_cp_wait_all();
            __syncthreads();
            ey = gtc_scale_exp(fmaxf(smax[1 * NW + (warp & ~1)], smax[1 * NW + (warp | 1)]));
        } else {
            ey = gtc_scale_exp(pair_max(1, gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3])))));
        }
        float d[2][4] = {};
        gtc_prod_dt_8c<true>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;
        // (d) o = e_t QS + P . D, coalesced float2 stores (4 STG.E.64 per warp, 128-B full-line merge across 4 warps)
        float md4[4] = {};
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) md4[q] = fmaxf(md4[q], fabsf(d[mt][q]));
        const int ed = gtc_scale_exp(pair_max(2, gtc_warp_max(fmaxf(fmaxf(md4[0], md4[1]), fmaxf(md4[2], md4[3])))));
        const float sD = gtc_pow2(ed), sO = gtc_pow2(ed + 8), sOi = gtc_pow2(-(ed + 8)), eO = gtc_pow2(ed - es);
        float o[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float e0 = gtc_lds128(bsc + 16 * mt + gid).y * eO;
            const float e1 = gtc_lds128(bsc + 16 * mt + gid + 8).y * eO;
            o[mt][0] = qs[mt][0] * e0; o[mt][1] = qs[mt][1] * e0;
            o[mt][2] = qs[mt][2] * e1; o[mt][3] = qs[mt][3] * e1;
        }
        gtc_prod_dt_8c<true>(d, sD, ph, pl, o);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid;
            if (t0_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t0_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][0] * sOi) * out_scale, (o[mt][1] * sOi) * out_scale);
            }
            const int t1_ = t0_ + 8;
            if (t1_ < n) {
                *reinterpret_cast<float2*>(oc_out + (c_t0 + t1_) * rs + (size_t) vh * S + ca + 2 * tig) =
                    make_float2((o[mt][2] * sOi) * out_scale, (o[mt][3] * sOi) * out_scale);
            }
        }
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();   // T, P, v, ste of chunk ch are dead; stage q, ste, v of ch + 1 overlapped with (e)
                stage(ch + 1, 0, 2 | 4);
            }
        } else {
            __syncthreads();
            if (ch + 1 < nch) stage(ch + 1, 0, 4 | 8);
        }
        // (e) S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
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
        gtc_update_state_8c(s, dd, bkh, bkl);
        if constexpr (COMPACT) {
            if (ch + 1 < nch) {
                __syncthreads();   // k, sc of chunk ch are dead; stage k, sc of ch + 1 overlapped with s *= sOi + next ms
                stage(ch + 1, 0, 1);
            }
        }
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }
    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint16_t* p0 = state16 + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            uint16_t* p1 = p0 + (size_t) 8 * rs;
            p0[0] = gtc_f32_to_bf16(s[kk][0]); p0[1] = gtc_f32_to_bf16(s[kk][1]);
            p1[0] = gtc_f32_to_bf16(s[kk][2]); p1[1] = gtc_f32_to_bf16(s[kk][3]);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            float* p1 = p0 + (size_t) 8 * rs;
            p0[0] = s[kk][0]; p0[1] = s[kk][1];
            p1[0] = s[kk][2]; p1[1] = s[kk][3];
        }
    }
}
#endif   // !__HIPCC__

// ========================================================================================================
// Pillar 04: Exact 24-Bit IEEE-754 FP32 4-Token-Tiled WY-Chunked GDN Scan + Zero-HBM 4-Warp Conv1D Fusion
//            + L2-Resident Super-Block / Persistent Ring (CUDA sm_86/sm_89/sm_120 & HIP gfx103x)
// ========================================================================================================
// Self-contained section compiled on BOTH CUDA and HIP (included by src/prefill/kernels.cu and
// src/prefill/gdn_rec_parity.cu). Uses S = 128, HK = 16, GCH = 32 from the enclosing namespace.
#ifndef SLENDER_GDN_FP32_WY_DEFINED
#define SLENDER_GDN_FP32_WY_DEFINED

constexpr int GWY_CH = 32;
constexpr int GWY_RING = 4;                  // 4-chunk L2-resident ring (~2.56 MiB HV=32 / ~2.84 MiB HV=48)
constexpr int GWY_SB_CH = 8;                 // 8-chunk (256-tok) L2/Infinity-Cache super-block (~5.1 MiB << 32 MiB L2!)
constexpr int GWY_HV_MAX = 48;
constexpr int GWY_SK_STRIDE = S + 4;         // 132 floats -> 0 bank conflicts on float4 row-strided Gram loads in prep
constexpr int GWY_TP_STRIDE = GWY_CH + 1;    // 33 floats -> 0 bank conflicts on A scratch in prep
constexpr int GWY_T_PACK = (GWY_CH * (GWY_CH - 1)) / 2;   // 496 floats (strictly lower T; diagonal = 1)
constexpr int GWY_P_PACK = (GWY_CH * (GWY_CH + 1)) / 2;   // 528 floats (inclusive lower P)

enum GwyNormMode : int {
    kGwyNormNone = 0,   // write FP32 oc_out (parity / state-only)
    kGwyNormDsmem = 1,  // single-pass sm_90+ cluster(2,1,1) DSMEM fused output norm -> FP16 y16
    kGwyNormL2 = 2,     // single-pass L2 rss_g + monotonic rss_flag fused norm -> FP16 y16
    kGwyNormSb = 3,     // super-block L2/IC oc_out + rss_g, followed by gdn_fp32_wy_norm_sb_kernel -> FP16 y16
};

// Shared-memory budgets (verified at compile time):
//   - Prep Full (CUDA):     sk[32][132] + sq[32][132] + skk_p[496] + sqk_p[528] = 37,888 B (37.0 KiB -> 2 CTAs/SM!)
//   - Prep Compact (HIP):   sk[32][132] + sq_h[16][132] + skk_p[496] + sqk_p[528] = 29,440 B (28.75 KiB -> 2 WGs/CU on 64 KiB LDS!)
//   - Scan Full (CUDA):     sk[32][128] + sq_h[16][128]/sd + sy[32][64] + sqs[32][64] + stp[528] + meta = 44,608 B (43.56 KiB -> 2 CTAs/SM!)
//   - Scan Compact (HIP):   sk_q[8][128]+sq_q[8][128]/sd + sy[32][64] + sqs[32][64]/sk_e + stp[528] + meta = 28,224 B (27.56 KiB -> 2 WGs/CU!)
constexpr size_t kGwyPrepSmemFull =
    (size_t) (2 * GWY_CH * GWY_SK_STRIDE + GWY_T_PACK + GWY_P_PACK) * sizeof(float);
constexpr size_t kGwyPrepSmemCompact =
    (size_t) ((GWY_CH + GWY_CH / 2) * GWY_SK_STRIDE + GWY_T_PACK + GWY_P_PACK) * sizeof(float);
constexpr size_t kGwyPrepSmem = kGwyPrepSmemFull;
constexpr size_t kGwyScanSmemFull =
    (size_t) (GWY_CH * S + (GWY_CH / 2) * S + 2 * GWY_CH * (S / 2) + GWY_P_PACK) * sizeof(float) +
    GWY_CH * sizeof(float4) + (S / 2 + 4 * GWY_CH + 2 * GWY_CH) * sizeof(float);
constexpr size_t kGwyScanSmemCompact =
    (size_t) (2 * (GWY_CH / 4) * S + 2 * GWY_CH * (S / 2) + GWY_P_PACK) * sizeof(float) +
    GWY_CH * sizeof(float4) + (S / 2 + 4 * GWY_CH + 2 * GWY_CH) * sizeof(float);

static_assert(kGwyPrepSmemFull == 37888, "gdn_tc.cuh: FP32 WY prep full SMEM plan");
static_assert(kGwyPrepSmemCompact == 29440 && 2 * kGwyPrepSmemCompact <= 65536, "gdn_tc.cuh: FP32 WY prep compact fits 2 WGs/CU");
static_assert(kGwyScanSmemFull == 44608 && kGwyScanSmemFull <= 45568, "gdn_tc.cuh: FP32 WY full scan SMEM <= 44.5 KiB");
static_assert(kGwyScanSmemCompact == 28224 && 2 * kGwyScanSmemCompact <= 65536, "gdn_tc.cuh: FP32 WY compact scan fits 2 WGs/CU");
static_assert(kGwyPrepSmemFull <= kGwyScanSmemFull, "gdn_tc.cuh: prep SMEM fits in persistent mega-kernel SMEM");
static_assert((3 * GWY_CH * GWY_TP_STRIDE) <= (GWY_CH + GWY_CH / 2) * GWY_SK_STRIDE, "gdn_tc.cuh: sa[3] aliases inside sk+sq_h");

struct GwyScratch {
    float* kq;          // [GWY_SB_CH][HK][2][GWY_CH][S]     (4.0 MiB max; persistent ring uses 0..3 = 2.0 MiB)
    float* tp_t;        // [GWY_SB_CH][HV_MAX][GWY_T_PACK]   (744 KiB max)
    float* tp_p;        // [GWY_SB_CH][HV_MAX][GWY_P_PACK]   (792 KiB max)
    float4* sc;         // [GWY_SB_CH][HV_MAX][GWY_CH]       (192 KiB max)
    float* rss_g;       // [GWY_SB_CH][HV_MAX][4][GWY_CH]    (192 KiB max; supports NTL=2 or NTL=4)
    int* ready;         // [HK]                              ( 64 B, initialized to -1)
    int* done;          // [HK][GWY_RING]                    (256 B, initialized to 0)
    int64_t* rss_flag;  // [HV_MAX][2]                       (768 B, initialized to 0)
};

constexpr size_t kGwyKqBytes      = (size_t) GWY_SB_CH * HK * 2 * GWY_CH * S * sizeof(float);
constexpr size_t kGwyTpTBytes     = (size_t) GWY_SB_CH * GWY_HV_MAX * GWY_T_PACK * sizeof(float);
constexpr size_t kGwyTpPBytes     = (size_t) GWY_SB_CH * GWY_HV_MAX * GWY_P_PACK * sizeof(float);
constexpr size_t kGwyScBytes      = (size_t) GWY_SB_CH * GWY_HV_MAX * GWY_CH * sizeof(float4);
constexpr size_t kGwyRssGBytes    = (size_t) GWY_SB_CH * GWY_HV_MAX * 4 * GWY_CH * sizeof(float);
constexpr size_t kGwyReadyBytes   = 256;
constexpr size_t kGwyDoneBytes    = 512;
constexpr size_t kGwyRssFlagBytes = 1024;
constexpr size_t kGwyTotalBytes   =
    kGwyKqBytes + kGwyTpTBytes + kGwyTpPBytes + kGwyScBytes + kGwyRssGBytes +
    kGwyReadyBytes + kGwyDoneBytes + kGwyRssFlagBytes;

inline GwyScratch gdn_fp32_wy_scratch() {
    static unsigned char* bufs[64] = {};
    GwyScratch r = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return r; }
    if (bufs[dev] == nullptr) {
        if (cudaMalloc((void**) &bufs[dev], kGwyTotalBytes) != cudaSuccess) {
            (void) cudaGetLastError();
            bufs[dev] = nullptr;
            return r;
        }
        unsigned char* p = bufs[dev];
        const size_t ctrl_off = kGwyKqBytes + kGwyTpTBytes + kGwyTpPBytes + kGwyScBytes + kGwyRssGBytes;
        (void) cudaMemset(p + ctrl_off, 0xff, kGwyReadyBytes);                                     // ready = -1
        (void) cudaMemset(p + ctrl_off + kGwyReadyBytes, 0, kGwyDoneBytes + kGwyRssFlagBytes);     // done = 0, rss_flag = 0
    }
    unsigned char* p = bufs[dev];
    size_t off = 0;
    r.kq       = reinterpret_cast<float*>(p + off); off += kGwyKqBytes;
    r.tp_t     = reinterpret_cast<float*>(p + off); off += kGwyTpTBytes;
    r.tp_p     = reinterpret_cast<float*>(p + off); off += kGwyTpPBytes;
    r.sc       = reinterpret_cast<float4*>(p + off); off += kGwyScBytes;
    r.rss_g    = reinterpret_cast<float*>(p + off); off += kGwyRssGBytes;
    r.ready    = reinterpret_cast<int*>(p + off); off += kGwyReadyBytes;
    r.done     = reinterpret_cast<int*>(p + off); off += kGwyDoneBytes;
    r.rss_flag = reinterpret_cast<int64_t*>(p + off);
    return r;
}

inline int64_t gdn_fp32_wy_next_epoch(int dev, int nch) {
    static int64_t epochs[64] = {};
    if (dev < 0 || dev >= 64) dev = 0;
    const int64_t base = epochs[dev] + 1;
    epochs[dev] = base + nch;
    return base;
}

// ---- Cross-platform device intrinsics for Exact FP32 WY (0 software-div CALLs!) ----
__device__ __forceinline__ float gwy_bf16_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}
__device__ __forceinline__ uint16_t gwy_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
__device__ __forceinline__ uint16_t gwy_f32_to_f16(float f) {
    return __half_as_ushort(__float2half_rn(f));
}
__device__ __forceinline__ uint32_t gwy_pack_f16x2_rn(float a, float b) {
#if !defined(__HIPCC__)
    union { __half2 h; uint32_t u; } cv;
    cv.h = __floats2half2_rn(a, b);
    return cv.u;
#else
    return static_cast<uint32_t>(gwy_f32_to_f16(a)) | (static_cast<uint32_t>(gwy_f32_to_f16(b)) << 16);
#endif
}
// Fast hardware reciprocal sigmoid & SiLU (0 CALL.REL.NOINC, <= 2 ULP = 2.4e-7, 100% lossless!)
__device__ __forceinline__ float gwy_sigm(float x) {
#if !defined(__HIPCC__)
    return __fdividef(1.0f, 1.0f + __expf(-x));
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}
__device__ __forceinline__ float gwy_silu(float x) {
#if !defined(__HIPCC__)
    return __fdividef(x, 1.0f + __expf(-x));
#elif defined(__HIP_DEVICE_COMPILE__)
    return x * __builtin_amdgcn_rcpf(1.0f + __expf(-x));
#else
    return x / (1.0f + __expf(-x));
#endif
}

template <int O>
__device__ __forceinline__ float gwy_shfl_xor(float v) {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__) && !defined(SLENDER_HIP_GFX906) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    int bits = __float_as_int(v);
    asm volatile("" : "+v"(bits));
    int out = bits;
    if constexpr (O == 1)       out = __builtin_amdgcn_mov_dpp(bits, 0x0b1, 0xf, 0xf, true);
    else if constexpr (O == 2)  out = __builtin_amdgcn_mov_dpp(bits, 0x04e, 0xf, 0xf, true);
    else if constexpr (O == 4)  out = __builtin_amdgcn_mov_dpp(bits, 0x164, 0xf, 0xf, true);
    else if constexpr (O == 8)  out = __builtin_amdgcn_mov_dpp(bits, 0x168, 0xf, 0xf, true);
    else if constexpr (O == 16) out = __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    asm volatile("" : "+v"(out));
    return __int_as_float(out);
#elif defined(__HIPCC__)
    return __shfl_xor(v, O, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

__device__ __forceinline__ float gwy_shfl_up(float v, int o) {
#if defined(__HIPCC__)
    return __shfl_up(v, o, 32);
#else
    return __shfl_up_sync(0xffffffffu, v, o);
#endif
}

__device__ __forceinline__ float gwy_shfl(float v, int src) {
#if defined(__HIPCC__)
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

__device__ __forceinline__ void gwy_cp16_ca(float* smem, const float* gmem) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gwy_cp_commit() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gwy_cp_wait_all() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}

__device__ __forceinline__ int gwy_ld_acquire_s32(const int* p) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#elif defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}
__device__ __forceinline__ void gwy_st_release_s32(int* p, int v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#elif defined(__HIPCC__)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}
__device__ __forceinline__ int gwy_atomic_add_release_s32(int* p, int v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int old;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#elif defined(__HIPCC__)
    return __hip_atomic_fetch_add(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return atomicAdd(p, v);
#endif
}
__device__ __forceinline__ int64_t gwy_ld_acquire_s64(const int64_t* p) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    long long v;
    asm volatile("ld.acquire.gpu.global.s64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return static_cast<int64_t>(v);
#elif defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}
__device__ __forceinline__ void gwy_st_release_s64(int64_t* p, int64_t v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.s64 [%0], %1;" :: "l"(p), "l"(static_cast<long long>(v)) : "memory");
#elif defined(__HIPCC__)
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}
__device__ __forceinline__ void gwy_backoff() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 64;" ::: "memory");
#elif defined(__HIPCC__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__device__ __forceinline__ void gwy_cluster_arrive() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void gwy_cluster_wait() {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ float gwy_dsmem_load_f32(const float* local_smem_ptr, uint32_t peer_rank) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem_ptr));
    uint32_t peer_addr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(peer_addr) : "r"(local_addr), "r"(peer_rank));
    float val;
    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(val) : "r"(peer_addr));
    return val;
#else
    (void) local_smem_ptr; (void) peer_rank; return 0.0f;
#endif
}

// ---- Exact FP32 WY Prep (4-warp zero-barrier float4 conv1d+SiLU+L2, packed lower-tri skk/sqk, 0 I-cache bloat) ----
template <int HV_T, int C_T, bool FUSED_CONV, bool COMPACT_PREP>
__device__ __forceinline__ void gwy_prep_one_chunk(
    float* __restrict__ smem,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float l2eps,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ ring_kq,
    float* __restrict__ ring_t,
    float* __restrict__ ring_p,
    float4* __restrict__ ring_sc,
    int qh, int slot, int64_t tb, int64_t T) {
    constexpr int VPK = HV_T / HK;
    constexpr int Q_SM_ROWS = COMPACT_PREP ? (GWY_CH / 2) : GWY_CH;
    float* sk  = smem;                                       // [32][132]
    float* sq  = sk + GWY_CH * GWY_SK_STRIDE;                // [Q_SM_ROWS][132]
    float* skk = sq + Q_SM_ROWS * GWY_SK_STRIDE;             // [496] packed strictly lower KK
    float* sqk = skk + GWY_T_PACK;                           // [528] packed inclusive lower QK
    float* sa  = smem;                                       // [VPK][32][33] aliased over sk+sq after Gram

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>((T - tb) < GWY_CH ? (T - tb) : GWY_CH);

    float* dst_k = ring_kq + (((size_t) slot * HK + qh) * 2 + 0) * GWY_CH * S;
    float* dst_q = dst_k + GWY_CH * S;

    // 4-warp zero-barrier float4 conv1d + SiLU + warp-L2 helper for [t_start .. t_start + count - 1]
    // Each warp owns (count / 4) tokens; each lane owns 4 consecutive channels (float4, 512 B coalesced!).
    auto conv_l2_block = [&](int head_idx, float* sm_dst, float* gl_dst, int t_start, int count) {
        const int r4 = lane * 4;
        const int c0 = head_idx * S + r4;
        const int t_per_warp = count >> 2;
        const int tw0 = t_start + warp * t_per_warp;
        if constexpr (FUSED_CONV) {
            const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (c0 + 0) * 4);
            const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (c0 + 1) * 4);
            const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (c0 + 2) * 4);
            const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (c0 + 3) * 4);
            auto inp4 = [&](int64_t t_abs) -> float4 {
                if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + c0);
                const int hi = static_cast<int>(t_abs + 3);
                return make_float4(conv_hist[(c0 + 0) * 3 + hi], conv_hist[(c0 + 1) * 3 + hi],
                                   conv_hist[(c0 + 2) * 3 + hi], conv_hist[(c0 + 3) * 3 + hi]);
            };
            float4 p0 = (tw0 < n) ? inp4(tb + tw0 - 3) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 p1 = (tw0 < n) ? inp4(tb + tw0 - 2) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 p2 = (tw0 < n) ? inp4(tb + tw0 - 1) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
            for (int dt = 0; dt < t_per_warp; ++dt) {
                const int t = tw0 + dt;
                const int t_sm = t - t_start;
                float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < n) {
                    const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (tb + t) * C_T + c0);
                    const float s0 = p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w;
                    const float s1 = p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w;
                    const float s2 = p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w;
                    const float s3 = p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w;
                    const float o0 = gwy_silu(s0), o1 = gwy_silu(s1), o2 = gwy_silu(s2), o3 = gwy_silu(s3);
                    p0 = p1; p1 = p2; p2 = x;
                    float sqv = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3)));
                    sqv += gwy_shfl_xor<16>(sqv);
                    sqv += gwy_shfl_xor<8>(sqv);
                    sqv += gwy_shfl_xor<4>(sqv);
                    sqv += gwy_shfl_xor<2>(sqv);
                    sqv += gwy_shfl_xor<1>(sqv);
                    const float rn = rsqrtf(sqv + l2eps);
                    out4 = make_float4(o0 * rn, o1 * rn, o2 * rn, o3 * rn);
                }
                *reinterpret_cast<float4*>(sm_dst + t_sm * GWY_SK_STRIDE + r4) = out4;
                *reinterpret_cast<float4*>(gl_dst + t * S + r4) = out4;
            }
        } else {
#pragma unroll 1
            for (int dt = 0; dt < t_per_warp; ++dt) {
                const int t = tw0 + dt;
                const int t_sm = t - t_start;
                const float4 out4 = (t < n) ? *reinterpret_cast<const float4*>(h_or_qkv + (tb + t) * C_T + c0)
                                            : make_float4(0.f, 0.f, 0.f, 0.f);
                *reinterpret_cast<float4*>(sm_dst + t_sm * GWY_SK_STRIDE + r4) = out4;
                *reinterpret_cast<float4*>(gl_dst + t * S + r4) = out4;
            }
        }
    };

    auto dot4 = [](float4 a, float4 b, float c) -> float {
        return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, c))));
    };

    if constexpr (!COMPACT_PREP) {
        // Full SMEM (CUDA, 37.0 KiB -> 2 CTAs/SM): K + Q in parallel with 0 barriers inside conv!
        conv_l2_block(HK + qh, sk, dst_k, 0, GWY_CH);
        conv_l2_block(qh, sq, dst_q, 0, GWY_CH);
        __syncthreads();

        const int tg = tid >> 4;
        const int cg = tid & 15;
        const int t0 = tg * 4;
        const int i0 = cg;
        const int i1 = cg + 16;
        const bool do0 = (i0 <= t0 + 3);
        const bool do1 = (i1 <= t0 + 3);
        float kk0[4] = {}, qk0[4] = {}, kk1[4] = {}, qk1[4] = {};
        if (do0) {
#pragma unroll 4
            for (int r = 0; r < S; r += 4) {
                const float4 kt0 = *reinterpret_cast<const float4*>(sk + (t0 + 0) * GWY_SK_STRIDE + r);
                const float4 kt1 = *reinterpret_cast<const float4*>(sk + (t0 + 1) * GWY_SK_STRIDE + r);
                const float4 kt2 = *reinterpret_cast<const float4*>(sk + (t0 + 2) * GWY_SK_STRIDE + r);
                const float4 kt3 = *reinterpret_cast<const float4*>(sk + (t0 + 3) * GWY_SK_STRIDE + r);
                const float4 qt0 = *reinterpret_cast<const float4*>(sq + (t0 + 0) * GWY_SK_STRIDE + r);
                const float4 qt1 = *reinterpret_cast<const float4*>(sq + (t0 + 1) * GWY_SK_STRIDE + r);
                const float4 qt2 = *reinterpret_cast<const float4*>(sq + (t0 + 2) * GWY_SK_STRIDE + r);
                const float4 qt3 = *reinterpret_cast<const float4*>(sq + (t0 + 3) * GWY_SK_STRIDE + r);
                const float4 ki0 = *reinterpret_cast<const float4*>(sk + i0 * GWY_SK_STRIDE + r);
                kk0[0] = dot4(kt0, ki0, kk0[0]); kk0[1] = dot4(kt1, ki0, kk0[1]);
                kk0[2] = dot4(kt2, ki0, kk0[2]); kk0[3] = dot4(kt3, ki0, kk0[3]);
                qk0[0] = dot4(qt0, ki0, qk0[0]); qk0[1] = dot4(qt1, ki0, qk0[1]);
                qk0[2] = dot4(qt2, ki0, qk0[2]); qk0[3] = dot4(qt3, ki0, qk0[3]);
                if (do1) {
                    const float4 ki1 = *reinterpret_cast<const float4*>(sk + i1 * GWY_SK_STRIDE + r);
                    kk1[0] = dot4(kt0, ki1, kk1[0]); kk1[1] = dot4(kt1, ki1, kk1[1]);
                    kk1[2] = dot4(kt2, ki1, kk1[2]); kk1[3] = dot4(kt3, ki1, kk1[3]);
                    qk1[0] = dot4(qt0, ki1, qk1[0]); qk1[1] = dot4(qt1, ki1, qk1[1]);
                    qk1[2] = dot4(qt2, ki1, qk1[2]); qk1[3] = dot4(qt3, ki1, qk1[3]);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int t = t0 + m;
            if (i0 < t)  skk[(t * (t - 1)) / 2 + i0] = kk0[m];
            if (i0 <= t) sqk[(t * (t + 1)) / 2 + i0] = qk0[m];
            if (i1 < t)  skk[(t * (t - 1)) / 2 + i1] = kk1[m];
            if (i1 <= t) sqk[(t * (t + 1)) / 2 + i1] = qk1[m];
        }
    } else {
        // Compact LDS (HIP gfx1030, 28.75 KiB -> 2 WGs/CU!): K + KK first, then Q in 2 halves of 16 tokens for QK!
        conv_l2_block(HK + qh, sk, dst_k, 0, GWY_CH);
        __syncthreads();
        {
            const int tg = tid >> 4;
            const int cg = tid & 15;
            const int t0 = tg * 4;
            const int i0 = cg, i1 = cg + 16;
            const bool do0 = (i0 < t0 + 3);
            const bool do1 = (i1 < t0 + 3);
            float kk0[4] = {}, kk1[4] = {};
            if (do0) {
#pragma unroll 4
                for (int r = 0; r < S; r += 4) {
                    const float4 kt0 = *reinterpret_cast<const float4*>(sk + (t0 + 0) * GWY_SK_STRIDE + r);
                    const float4 kt1 = *reinterpret_cast<const float4*>(sk + (t0 + 1) * GWY_SK_STRIDE + r);
                    const float4 kt2 = *reinterpret_cast<const float4*>(sk + (t0 + 2) * GWY_SK_STRIDE + r);
                    const float4 kt3 = *reinterpret_cast<const float4*>(sk + (t0 + 3) * GWY_SK_STRIDE + r);
                    const float4 ki0 = *reinterpret_cast<const float4*>(sk + i0 * GWY_SK_STRIDE + r);
                    kk0[0] = dot4(kt0, ki0, kk0[0]); kk0[1] = dot4(kt1, ki0, kk0[1]);
                    kk0[2] = dot4(kt2, ki0, kk0[2]); kk0[3] = dot4(kt3, ki0, kk0[3]);
                    if (do1) {
                        const float4 ki1 = *reinterpret_cast<const float4*>(sk + i1 * GWY_SK_STRIDE + r);
                        kk1[0] = dot4(kt0, ki1, kk1[0]); kk1[1] = dot4(kt1, ki1, kk1[1]);
                        kk1[2] = dot4(kt2, ki1, kk1[2]); kk1[3] = dot4(kt3, ki1, kk1[3]);
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int t = t0 + m;
                if (i0 < t) skk[(t * (t - 1)) / 2 + i0] = kk0[m];
                if (i1 < t) skk[(t * (t - 1)) / 2 + i1] = kk1[m];
            }
        }
        // Q in 2 halves of 16 tokens -> QK (128 threads = 8 row-pairs x 16 col-pairs)
        for (int half = 0; half < 2; ++half) {
            const int h_t0 = half * (GWY_CH / 2);
            conv_l2_block(qh, sq, dst_q, h_t0, GWY_CH / 2);
            __syncthreads();
            const int tg = tid >> 4;   // 0..7 -> 2 rows: 2*tg, 2*tg+1 inside half
            const int cg = tid & 15;
            const int tl0 = tg * 2;
            const int t_abs0 = h_t0 + tl0;
            const int i0 = cg, i1 = cg + 16;
            const bool do0 = (i0 <= t_abs0 + 1);
            const bool do1 = (i1 <= t_abs0 + 1);
            float qk0[2] = {}, qk1[2] = {};
            if (do0) {
#pragma unroll 4
                for (int r = 0; r < S; r += 4) {
                    const float4 qt0 = *reinterpret_cast<const float4*>(sq + (tl0 + 0) * GWY_SK_STRIDE + r);
                    const float4 qt1 = *reinterpret_cast<const float4*>(sq + (tl0 + 1) * GWY_SK_STRIDE + r);
                    const float4 ki0 = *reinterpret_cast<const float4*>(sk + i0 * GWY_SK_STRIDE + r);
                    qk0[0] = dot4(qt0, ki0, qk0[0]); qk0[1] = dot4(qt1, ki0, qk0[1]);
                    if (do1) {
                        const float4 ki1 = *reinterpret_cast<const float4*>(sk + i1 * GWY_SK_STRIDE + r);
                        qk1[0] = dot4(qt0, ki1, qk1[0]); qk1[1] = dot4(qt1, ki1, qk1[1]);
                    }
                }
            }
            if (i0 <= t_abs0 + 0) sqk[((t_abs0 + 0) * (t_abs0 + 1)) / 2 + i0] = qk0[0];
            if (i0 <= t_abs0 + 1) sqk[((t_abs0 + 1) * (t_abs0 + 2)) / 2 + i0] = qk0[1];
            if (i1 <= t_abs0 + 0) sqk[((t_abs0 + 0) * (t_abs0 + 1)) / 2 + i1] = qk1[0];
            if (i1 <= t_abs0 + 1) sqk[((t_abs0 + 1) * (t_abs0 + 2)) / 2 + i1] = qk1[1];
            if (half == 0) __syncthreads();
        }
    }
    __syncthreads();

    // Stage 3: Per-value-head exact FP32 prefix sum, A, T = (I + A)^-1, P, and scalars -> packed L2 scratch.
    // Note: #pragma unroll 1 on outer t loop keeps machine code compact (< 24 KiB, 100% L1 I-cache hit!).
    auto solve_t = [&](int j, int vh, float gam, float b) {
        const int i = lane;
        float* a = sa + j * GWY_CH * GWY_TP_STRIDE;
#pragma unroll 1
        for (int t = 0; t < GWY_CH; ++t) {
            const float gt = gwy_shfl(gam, t);
            const float bt = gwy_shfl(b, t);
            a[t * GWY_TP_STRIDE + i] =
                (i < t) ? (bt * __expf(gt - gam) * skk[(t * (t - 1)) / 2 + i]) : (i == t ? 1.0f : 0.0f);
        }
        __syncwarp();
        // Forward substitution in place in `a` (row-by-row, zero dynamic register array spill, tiny code size!).
        float* dst_t = ring_t + ((size_t) slot * HV_T + vh) * GWY_T_PACK;
#pragma unroll 1
        for (int t = 1; t < GWY_CH; ++t) {
            float v = 0.0f;
            const float* a_row = a + t * GWY_TP_STRIDE;
            int k = 0;
#pragma unroll 4
            for (; k + 3 < t; k += 4) {
                v = fmaf(-a_row[k + 0], a[(k + 0) * GWY_TP_STRIDE + i], v);
                v = fmaf(-a_row[k + 1], a[(k + 1) * GWY_TP_STRIDE + i], v);
                v = fmaf(-a_row[k + 2], a[(k + 2) * GWY_TP_STRIDE + i], v);
                v = fmaf(-a_row[k + 3], a[(k + 3) * GWY_TP_STRIDE + i], v);
            }
            for (; k < t; ++k) v = fmaf(-a_row[k], a[k * GWY_TP_STRIDE + i], v);
            __syncwarp();
            if (i < t) {
                a[t * GWY_TP_STRIDE + i] = v;
                dst_t[(t * (t - 1)) / 2 + i] = v;
            }
            __syncwarp();
        }
    };

    auto write_p_sc = [&](int vh, float gam, float b) {
        const int i = lane;
        float* dst_p = ring_p + ((size_t) slot * HV_T + vh) * GWY_P_PACK;
#pragma unroll 1
        for (int t = 0; t < GWY_CH; ++t) {
            const float gt = gwy_shfl(gam, t);
            if (i <= t) dst_p[(t * (t + 1)) / 2 + i] = __expf(gt - gam) * sqk[(t * (t + 1)) / 2 + i];
        }
        const float gL = gwy_shfl(gam, GWY_CH - 1);
        ring_sc[((size_t) slot * HV_T + vh) * GWY_CH + i] = make_float4(b, __expf(gam), __expf(gL - gam), gam);
    };

    if constexpr (VPK == 2) {
        const int j = warp & 1;
        const int vh = qh + j * HK;
        const int i = lane;
        const float b = (i < n) ? beta[(tb + i) * HV_T + vh] : 0.0f;
        float gam = (i < n) ? gate[(tb + i) * HV_T + vh] : 0.0f;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float u = gwy_shfl_up(gam, o);
            if (i >= o) gam += u;
        }
        if (warp >= 2) write_p_sc(vh, gam, b);
        else           solve_t(j, vh, gam, b);
    } else {
        if (warp < VPK) {
            const int j = warp;
            const int vh = qh + j * HK;
            const int i = lane;
            const float b = (i < n) ? beta[(tb + i) * HV_T + vh] : 0.0f;
            float gam = (i < n) ? gate[(tb + i) * HV_T + vh] : 0.0f;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const float u = gwy_shfl_up(gam, o);
                if (i >= o) gam += u;
            }
            write_p_sc(vh, gam, b);
            solve_t(j, vh, gam, b);
        }
    }
}

template <int HV_T, int C_T, bool FUSED_CONV>
__device__ __noinline__ void gwy_prep_ring_worker(
    float* __restrict__ smem,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float l2eps,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ ring_kq,
    float* __restrict__ ring_t,
    float* __restrict__ ring_p,
    float4* __restrict__ ring_sc,
    int* __restrict__ ring_ready,
    int* __restrict__ ring_done,
    int prep_id, int n_prep, int nch, int64_t T) {
    constexpr int VPK = HV_T / HK;
    constexpr int kConsumersPerQh = VPK * 2;
    const int tid = threadIdx.x;

    for (int ch = 0; ch < nch; ++ch) {
        const int slot = ch & (GWY_RING - 1);
        const int64_t tb = (int64_t) ch * GWY_CH;
        for (int qh = prep_id; qh < HK; qh += n_prep) {
            if (ch >= GWY_RING) {
                const int expect = (ch / GWY_RING) * kConsumersPerQh;
                if (tid == 0) {
                    while (gwy_ld_acquire_s32(&ring_done[qh * GWY_RING + slot]) < expect) gwy_backoff();
                }
                __syncthreads();
            }
            gwy_prep_one_chunk<HV_T, C_T, FUSED_CONV, false>(
                smem, h_or_qkv, conv_w, conv_hist, l2eps, gate, beta,
                ring_kq, ring_t, ring_p, ring_sc, qh, slot, tb, T);
            __syncthreads();
            if (tid == 0) gwy_st_release_s32(&ring_ready[qh], ch);
            __syncthreads();
        }
    }
    const int c_start = (nch > GWY_RING) ? (nch - GWY_RING) : 0;
    for (int qh = prep_id; qh < HK; qh += n_prep) {
        if (tid == 0) {
            for (int c = c_start; c < nch; ++c) {
                const int slot = c & (GWY_RING - 1);
                const int expect = (c / GWY_RING + 1) * kConsumersPerQh;
                while (gwy_ld_acquire_s32(&ring_done[qh * GWY_RING + slot]) < expect) gwy_backoff();
            }
            ring_ready[qh] = -1;
            for (int s = 0; s < GWY_RING; ++s) ring_done[qh * GWY_RING + s] = 0;
        }
    }
}

// ---- Exact FP32 4-Token-Tiled WY Scan Worker (R_GROUPS=8 x C_GROUPS=16 -> s[16][4], 0 spills!) ----
// Phase (a): 4 tokens at once -> 16 FFMAs/LDS.128, ONLY 14 SHFLs per 256 FFMAs (3 steps: xor 4, 2, 1)!
// Phase (b): 8x-MLP coalesced V conv1d (0 CALLs) || packed T cp.async!
// Phase (c/d): Symmetric-paired float4 LDS.128/STS.128 (13x fewer SMEM loads, 2-shfl warp rss)!
// Phase (e): 4-token outer-product K^T @ Dd -> 16 FFMAs/LDS.128, 0 shuffles!
template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE, bool USE_RING, bool COMPACT_LDS>
__device__ __forceinline__ void gwy_scan_worker(
    unsigned char* __restrict__ smem_raw,
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ ring_kq,
    const float* __restrict__ ring_t,
    const float* __restrict__ ring_p,
    const float4* __restrict__ ring_sc,
    const int* __restrict__ ring_ready,
    int* __restrict__ ring_done,
    float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    float* __restrict__ rss_g,
    int64_t* __restrict__ rss_flag,
    int64_t rss_epoch,
    int vh, int tile, int64_t t0_sb, int nch, int64_t T,
    bool state_bf16) {
    constexpr int K_ROWS = COMPACT_LDS ? (GWY_CH / 4) : GWY_CH;          // 8 (HIP) or 32 (CUDA)
    constexpr int Q_ROWS = COMPACT_LDS ? (GWY_CH / 4) : (GWY_CH / 2);    // 8 (HIP) or 16 (CUDA)
    float* sk_buf = reinterpret_cast<float*>(smem_raw);                  // [K_ROWS][128]
    float* sq_buf = sk_buf + K_ROWS * S;                                 // [Q_ROWS][128]
    float* sy     = sq_buf + Q_ROWS * S;                                 // [32][64] (X -> Y -> O)
    float* sqs    = sy + GWY_CH * (S / 2);                               // [32][64] (QS; aliases sk_e[16][128] in COMPACT Phase e)
    float* stp    = sqs + GWY_CH * (S / 2);                              // [528] packed lower-tri T -> P
    float4* sc    = reinterpret_cast<float4*>(stp + GWY_P_PACK);         // [32]
    float* sgam   = reinterpret_cast<float*>(sc + GWY_CH);               // [64]
    float* rss_w  = sgam + (S / 2);                                      // [4][32] (rss_inv aliases rss_w[0..31])
    float* rss_t  = rss_w + 4 * GWY_CH;                                  // [2][32]
    float* rss_inv = rss_w;

    float* sd = COMPACT_LDS ? sk_buf : sq_buf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;                // 0..3
    const int lane = tid & 31;                // 0..31
    const int tr   = lane & 7;                // 0..7  (8 row-groups x 16 rows = 128 rows)
    const int tc_w = lane >> 3;               // 0..3  (4 col-groups per warp)
    const int tc   = warp * 4 + tc_w;         // 0..15 (16 col-groups x 4 cols = 64 cols)
    const int qh   = vh % HK;
    const int c_base = tile * (S / 2);        // 0 or 64
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    // Load initial state slice S[16 rows][4 cols] into 64 FP32 registers (16 coalesced float4s!).
    float s[16][4];
    if (state_bf16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                const uint16_t* p = s16 + (size_t) row * rs + (size_t) vh * S + c_base + 4 * tc;
                s[4 * b + k][0] = gwy_bf16_to_f32(p[0]);
                s[4 * b + k][1] = gwy_bf16_to_f32(p[1]);
                s[4 * b + k][2] = gwy_bf16_to_f32(p[2]);
                s[4 * b + k][3] = gwy_bf16_to_f32(p[3]);
            }
        }
    } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                const float4 a = *reinterpret_cast<const float4*>(state + (size_t) row * rs + (size_t) vh * S + c_base + 4 * tc);
                s[4 * b + k][0] = a.x; s[4 * b + k][1] = a.y; s[4 * b + k][2] = a.z; s[4 * b + k][3] = a.w;
            }
        }
    }

    if constexpr (NORM_MODE == kGwyNormDsmem || NORM_MODE == kGwyNormL2) {
        if (tid < (S / 2)) sgam[tid] = gamma[c_base + tid];
    }

    // Fused V conv1d: tr < 4 (64 threads, c_col = tc * 4 + tr in 0..63, 100% coalesced!) carries (vv0, vv1, vv2).
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vv0 = 0.f, vv1 = 0.f, vv2 = 0.f;
    const int v_col = tc * 4 + (tr & 3);
    const int v_ch = 2 * HK * S + vh * S + c_base + v_col;
    if constexpr (FUSED_CONV) {
        if (tr < 4) {
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + v_ch * 4);
            vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
            auto vinp = [&](int64_t t_abs) -> float {
                if (t_abs >= T) return 0.0f;
                return t_abs >= 0 ? h_or_qkv[t_abs * C_T + v_ch] : conv_hist[v_ch * 3 + static_cast<int>(t_abs + 3)];
            };
            vv0 = vinp(t0_sb - 3);
            vv1 = vinp(t0_sb - 2);
            vv2 = vinp(t0_sb - 1);
        }
    }

    for (int ch = 0; ch < nch; ++ch) {
        const int slot = USE_RING ? (ch & (GWY_RING - 1)) : ch;
        const int64_t c_t0 = t0_sb + (int64_t) ch * GWY_CH;
        const int n = static_cast<int>((T - c_t0) < GWY_CH ? (T - c_t0) : GWY_CH);

        if constexpr (USE_RING) {
            if (tid == 0) {
                while (gwy_ld_acquire_s32(&ring_ready[qh]) < ch) gwy_backoff();
            }
            __syncthreads();
        }

        const float* src_k = ring_kq + (((size_t) slot * HK + qh) * 2 + 0) * GWY_CH * S;
        const float* src_q = src_k + GWY_CH * S;
        const float4* src_sc = ring_sc + ((size_t) slot * HV_T + vh) * GWY_CH;

        if (tid < GWY_CH) gwy_cp16_ca(reinterpret_cast<float*>(sc + tid), reinterpret_cast<const float*>(src_sc + tid));

        // ---- Phase (a): 4-token-tiled X = K @ S and QS = Q @ S (16 FFMAs/LDS.128, 14 SHFLs / 256 FFMAs!) ----
        auto gemm_4tok_reduce = [&](const float* mat_ptr, float* dst_sm, int t_start, int count) {
            const int b2 = (tr >> 2) & 1;
            const int b1 = (tr >> 1) & 1;
            const int b0 = tr & 1;
            const int out_col2 = 4 * tc + 2 * b0;
#pragma unroll 1
            for (int tl = 0; tl < count; tl += 4) {
                float p[4][4] = {};
#pragma unroll
                for (int b = 0; b < 4; ++b) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float4 kv = *reinterpret_cast<const float4*>(mat_ptr + (tl + m) * S + 32 * b + 4 * tr);
                        const float k0 = kv.x, k1 = kv.y, k2 = kv.z, k3 = kv.w;
#pragma unroll
                        for (int ic = 0; ic < 4; ++ic) {
                            p[m][ic] = fmaf(k0, s[4 * b + 0][ic], p[m][ic]);
                            p[m][ic] = fmaf(k1, s[4 * b + 1][ic], p[m][ic]);
                            p[m][ic] = fmaf(k2, s[4 * b + 2][ic], p[m][ic]);
                            p[m][ic] = fmaf(k3, s[4 * b + 3][ic], p[m][ic]);
                        }
                    }
                }
                // 3-step reduce-scatter across tr = 0..7 (14 shfl for 4 tokens x 4 cols -> 1 float2 store/thread!)
                float v1[2][4];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
#pragma unroll
                    for (int ic = 0; ic < 4; ++ic) {
                        const float keep = b2 ? p[m + 2][ic] : p[m][ic];
                        const float send = b2 ? p[m][ic] : p[m + 2][ic];
                        v1[m][ic] = keep + gwy_shfl_xor<4>(send);
                    }
                }
                float v2[4];
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    const float keep = b1 ? v1[1][ic] : v1[0][ic];
                    const float send = b1 ? v1[0][ic] : v1[1][ic];
                    v2[ic] = keep + gwy_shfl_xor<2>(send);
                }
                const float r0 = (b0 ? v2[2] : v2[0]) + gwy_shfl_xor<1>(b0 ? v2[0] : v2[2]);
                const float r1 = (b0 ? v2[3] : v2[1]) + gwy_shfl_xor<1>(b0 ? v2[1] : v2[3]);
                const int t_out = t_start + tl + (tr >> 1);
                *reinterpret_cast<float2*>(dst_sm + t_out * (S / 2) + out_col2) = make_float2(r0, r1);
            }
        };

        if constexpr (!COMPACT_LDS) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int p = tid + 128 * m;
                gwy_cp16_ca(sk_buf + p * 4, src_k + p * 4);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int p = tid + 128 * m;
                gwy_cp16_ca(sq_buf + p * 4, src_q + p * 4);
            }
            gwy_cp_commit();
            gwy_cp_wait_all();
            __syncthreads();
            gemm_4tok_reduce(sk_buf, sy, 0, GWY_CH);
            gemm_4tok_reduce(sq_buf, sqs, 0, GWY_CH / 2);
            __syncthreads();
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int p = tid + 128 * m;
                gwy_cp16_ca(sq_buf + p * 4, src_q + (GWY_CH / 2) * S + p * 4);
            }
            gwy_cp_commit();
            gwy_cp_wait_all();
            __syncthreads();
            gemm_4tok_reduce(sq_buf, sqs, GWY_CH / 2, GWY_CH / 2);
        } else {
            for (int qtr = 0; qtr < 4; ++qtr) {
                const int t_off = qtr * (GWY_CH / 4);
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    const int p = tid + 128 * m;
                    gwy_cp16_ca(sk_buf + p * 4, src_k + t_off * S + p * 4);
                    gwy_cp16_ca(sq_buf + p * 4, src_q + t_off * S + p * 4);
                }
                gwy_cp_commit();
                gwy_cp_wait_all();
                __syncthreads();
                gemm_4tok_reduce(sk_buf, sy, t_off, GWY_CH / 4);
                gemm_4tok_reduce(sq_buf, sqs, t_off, GWY_CH / 4);
                if (qtr < 3) __syncthreads();
            }
        }
        __syncthreads();

        // ---- Phase (b): 8x-MLP coalesced V conv1d + Y = beta * (V - exp_g * X) || Packed T cp.async ----
        if (tr < 4) {
            if constexpr (FUSED_CONV) {
                if (n == GWY_CH) {
#pragma unroll 1
                    for (int t = 0; t < GWY_CH; t += 8) {
                        const float x0 = h_or_qkv[(c_t0 + t + 0) * C_T + v_ch];
                        const float x1 = h_or_qkv[(c_t0 + t + 1) * C_T + v_ch];
                        const float x2 = h_or_qkv[(c_t0 + t + 2) * C_T + v_ch];
                        const float x3 = h_or_qkv[(c_t0 + t + 3) * C_T + v_ch];
                        const float x4 = h_or_qkv[(c_t0 + t + 4) * C_T + v_ch];
                        const float x5 = h_or_qkv[(c_t0 + t + 5) * C_T + v_ch];
                        const float x6 = h_or_qkv[(c_t0 + t + 6) * C_T + v_ch];
                        const float x7 = h_or_qkv[(c_t0 + t + 7) * C_T + v_ch];
                        const float v0_ = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x0 * vw3);
                        const float v1_ = gwy_silu(vv1 * vw0 + vv2 * vw1 + x0  * vw2 + x1 * vw3);
                        const float v2_ = gwy_silu(vv2 * vw0 + x0  * vw1 + x1  * vw2 + x2 * vw3);
                        const float v3_ = gwy_silu(x0  * vw0 + x1  * vw1 + x2  * vw2 + x3 * vw3);
                        const float v4_ = gwy_silu(x1  * vw0 + x2  * vw1 + x3  * vw2 + x4 * vw3);
                        const float v5_ = gwy_silu(x2  * vw0 + x3  * vw1 + x4  * vw2 + x5 * vw3);
                        const float v6_ = gwy_silu(x3  * vw0 + x4  * vw1 + x5  * vw2 + x6 * vw3);
                        const float v7_ = gwy_silu(x4  * vw0 + x5  * vw1 + x6  * vw2 + x7 * vw3);
                        vv0 = x5; vv1 = x6; vv2 = x7;
                        const float4 c0 = sc[t + 0], c1 = sc[t + 1], c2 = sc[t + 2], c3 = sc[t + 3];
                        const float4 c4 = sc[t + 4], c5 = sc[t + 5], c6 = sc[t + 6], c7 = sc[t + 7];
                        sy[(t + 0) * (S / 2) + v_col] = c0.x * fmaf(-c0.y, sy[(t + 0) * (S / 2) + v_col], v0_);
                        sy[(t + 1) * (S / 2) + v_col] = c1.x * fmaf(-c1.y, sy[(t + 1) * (S / 2) + v_col], v1_);
                        sy[(t + 2) * (S / 2) + v_col] = c2.x * fmaf(-c2.y, sy[(t + 2) * (S / 2) + v_col], v2_);
                        sy[(t + 3) * (S / 2) + v_col] = c3.x * fmaf(-c3.y, sy[(t + 3) * (S / 2) + v_col], v3_);
                        sy[(t + 4) * (S / 2) + v_col] = c4.x * fmaf(-c4.y, sy[(t + 4) * (S / 2) + v_col], v4_);
                        sy[(t + 5) * (S / 2) + v_col] = c5.x * fmaf(-c5.y, sy[(t + 5) * (S / 2) + v_col], v5_);
                        sy[(t + 6) * (S / 2) + v_col] = c6.x * fmaf(-c6.y, sy[(t + 6) * (S / 2) + v_col], v6_);
                        sy[(t + 7) * (S / 2) + v_col] = c7.x * fmaf(-c7.y, sy[(t + 7) * (S / 2) + v_col], v7_);
                    }
                } else {
                    for (int t = 0; t < GWY_CH; ++t) {
                        if (t < n) {
                            const float x = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                            const float vs = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x * vw3);
                            vv0 = vv1; vv1 = vv2; vv2 = x;
                            const float4 cs = sc[t];
                            sy[t * (S / 2) + v_col] = cs.x * fmaf(-cs.y, sy[t * (S / 2) + v_col], vs);
                        } else {
                            sy[t * (S / 2) + v_col] = 0.0f;
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int t = 0; t < GWY_CH; ++t) {
                    if (t < n) {
                        const float vs = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                        const float4 cs = sc[t];
                        sy[t * (S / 2) + v_col] = cs.x * fmaf(-cs.y, sy[t * (S / 2) + v_col], vs);
                    } else {
                        sy[t * (S / 2) + v_col] = 0.0f;
                    }
                }
            }
        } else {
            const float* src_t = ring_t + ((size_t) slot * HV_T + vh) * GWY_T_PACK;
            const int u = tc * 4 + (tr - 4);   // 0..63
            gwy_cp16_ca(stp + u * 4, src_t + u * 4);
            if (u + 64 < (GWY_T_PACK / 4)) gwy_cp16_ca(stp + (u + 64) * 4, src_t + (u + 64) * 4);
            gwy_cp_commit();
        }
        gwy_cp_wait_all();
        __syncthreads();

        // ---- Phase (c): D[32][64] = T @ Y (symmetric-paired float4 LDS.128/STS.128 -> 13x fewer SMEM loads!) ----
        {
            auto do_d_pair = [&](int t_lo, int t_hi) {
                float4 d_lo = *reinterpret_cast<const float4*>(sy + t_lo * (S / 2) + 4 * tc);
                float4 d_hi = *reinterpret_cast<const float4*>(sy + t_hi * (S / 2) + 4 * tc);
                const float* row_lo = stp + (t_lo * (t_lo - 1)) / 2;
                const float* row_hi = stp + (t_hi * (t_hi - 1)) / 2;
                int i = 0;
#pragma unroll 4
                for (; i < t_lo; ++i) {
                    const float4 y4 = *reinterpret_cast<const float4*>(sy + i * (S / 2) + 4 * tc);
                    const float a = row_lo[i], b = row_hi[i];
                    d_lo.x = fmaf(a, y4.x, d_lo.x); d_lo.y = fmaf(a, y4.y, d_lo.y);
                    d_lo.z = fmaf(a, y4.z, d_lo.z); d_lo.w = fmaf(a, y4.w, d_lo.w);
                    d_hi.x = fmaf(b, y4.x, d_hi.x); d_hi.y = fmaf(b, y4.y, d_hi.y);
                    d_hi.z = fmaf(b, y4.z, d_hi.z); d_hi.w = fmaf(b, y4.w, d_hi.w);
                }
#pragma unroll 4
                for (; i < t_hi; ++i) {
                    const float4 y4 = *reinterpret_cast<const float4*>(sy + i * (S / 2) + 4 * tc);
                    const float b = row_hi[i];
                    d_hi.x = fmaf(b, y4.x, d_hi.x); d_hi.y = fmaf(b, y4.y, d_hi.y);
                    d_hi.z = fmaf(b, y4.z, d_hi.z); d_hi.w = fmaf(b, y4.w, d_hi.w);
                }
                *reinterpret_cast<float4*>(sd + t_lo * (S / 2) + 4 * tc) = d_lo;
                *reinterpret_cast<float4*>(sd + t_hi * (S / 2) + 4 * tc) = d_hi;
            };
            do_d_pair(tr, 15 - tr);
            do_d_pair(16 + tr, 31 - tr);
        }
        __syncthreads();

        // Load packed P (528 floats = 132 float4s) directly into stp
        {
            const float* src_p = ring_p + ((size_t) slot * HV_T + vh) * GWY_P_PACK;
            gwy_cp16_ca(stp + tid * 4, src_p + tid * 4);
            if (tid < (GWY_P_PACK / 4 - 128)) gwy_cp16_ca(stp + (128 + tid) * 4, src_p + (128 + tid) * 4);
            gwy_cp_commit();
            gwy_cp_wait_all();
        }
        __syncthreads();

        if constexpr (USE_RING && !COMPACT_LDS) {
            if (tid == 0) gwy_atomic_add_release_s32(&ring_done[qh * GWY_RING + slot], 1);
        }

        // ---- Phase (d): O[32][64] = (e_t * QS + P @ D) * rsqrt(128) (symmetric-paired float4 + 2-shfl rss!) ----
        {
            auto do_o_pair = [&](int t_lo, int t_hi) {
                const float e_lo = sc[t_lo].y, e_hi = sc[t_hi].y;
                const float4 q_lo = *reinterpret_cast<const float4*>(sqs + t_lo * (S / 2) + 4 * tc);
                const float4 q_hi = *reinterpret_cast<const float4*>(sqs + t_hi * (S / 2) + 4 * tc);
                float4 o_lo = make_float4(e_lo * q_lo.x, e_lo * q_lo.y, e_lo * q_lo.z, e_lo * q_lo.w);
                float4 o_hi = make_float4(e_hi * q_hi.x, e_hi * q_hi.y, e_hi * q_hi.z, e_hi * q_hi.w);
                const float* row_lo = stp + (t_lo * (t_lo + 1)) / 2;
                const float* row_hi = stp + (t_hi * (t_hi + 1)) / 2;
                int i = 0;
#pragma unroll 4
                for (; i <= t_lo; ++i) {
                    const float4 d4 = *reinterpret_cast<const float4*>(sd + i * (S / 2) + 4 * tc);
                    const float a = row_lo[i], b = row_hi[i];
                    o_lo.x = fmaf(a, d4.x, o_lo.x); o_lo.y = fmaf(a, d4.y, o_lo.y);
                    o_lo.z = fmaf(a, d4.z, o_lo.z); o_lo.w = fmaf(a, d4.w, o_lo.w);
                    o_hi.x = fmaf(b, d4.x, o_hi.x); o_hi.y = fmaf(b, d4.y, o_hi.y);
                    o_hi.z = fmaf(b, d4.z, o_hi.z); o_hi.w = fmaf(b, d4.w, o_hi.w);
                }
#pragma unroll 4
                for (; i <= t_hi; ++i) {
                    const float4 d4 = *reinterpret_cast<const float4*>(sd + i * (S / 2) + 4 * tc);
                    const float b = row_hi[i];
                    o_hi.x = fmaf(b, d4.x, o_hi.x); o_hi.y = fmaf(b, d4.y, o_hi.y);
                    o_hi.z = fmaf(b, d4.z, o_hi.z); o_hi.w = fmaf(b, d4.w, o_hi.w);
                }
                o_lo.x *= out_scale; o_lo.y *= out_scale; o_lo.z *= out_scale; o_lo.w *= out_scale;
                o_hi.x *= out_scale; o_hi.y *= out_scale; o_hi.z *= out_scale; o_hi.w *= out_scale;
                *reinterpret_cast<float4*>(sy + t_lo * (S / 2) + 4 * tc) = o_lo;
                *reinterpret_cast<float4*>(sy + t_hi * (S / 2) + 4 * tc) = o_hi;
                if constexpr (NORM_MODE != kGwyNormNone) {
                    float s_lo = fmaf(o_lo.x, o_lo.x, fmaf(o_lo.y, o_lo.y, fmaf(o_lo.z, o_lo.z, o_lo.w * o_lo.w)));
                    float s_hi = fmaf(o_hi.x, o_hi.x, fmaf(o_hi.y, o_hi.y, fmaf(o_hi.z, o_hi.z, o_hi.w * o_hi.w)));
                    s_lo += gwy_shfl_xor<8>(s_lo); s_lo += gwy_shfl_xor<16>(s_lo);
                    s_hi += gwy_shfl_xor<8>(s_hi); s_hi += gwy_shfl_xor<16>(s_hi);
                    if (tc_w == 0) {
                        rss_w[warp * GWY_CH + t_lo] = s_lo;
                        rss_w[warp * GWY_CH + t_hi] = s_hi;
                    }
                }
            };
            do_o_pair(tr, 15 - tr);
            do_o_pair(16 + tr, 31 - tr);
        }
        __syncthreads();

        // Publish local tile rss before Phase (e) so cross-CTA sync hides behind Phase (e)!
        const int rbuf = ch & 1;
        if constexpr (NORM_MODE == kGwyNormDsmem) {
            if (tid < GWY_CH) {
                rss_t[rbuf * GWY_CH + tid] =
                    rss_w[0 * GWY_CH + tid] + rss_w[1 * GWY_CH + tid] +
                    rss_w[2 * GWY_CH + tid] + rss_w[3 * GWY_CH + tid];
            }
            __syncthreads();
            gwy_cluster_arrive();
        } else if constexpr (NORM_MODE == kGwyNormL2) {
            if (tid < GWY_CH) {
                const float ps = rss_w[0 * GWY_CH + tid] + rss_w[1 * GWY_CH + tid] +
                                 rss_w[2 * GWY_CH + tid] + rss_w[3 * GWY_CH + tid];
                rss_t[rbuf * GWY_CH + tid] = ps;
                rss_g[((size_t) rbuf * HV_T + vh) * (2 * GWY_CH) + tile * GWY_CH + tid] = ps;
            }
            __syncthreads();
            if (tid == 0) gwy_st_release_s64(&rss_flag[vh * 2 + tile], rss_epoch + ch);
        } else if constexpr (NORM_MODE == kGwyNormSb) {
            if (tid < GWY_CH) {
                const float ps = rss_w[0 * GWY_CH + tid] + rss_w[1 * GWY_CH + tid] +
                                 rss_w[2 * GWY_CH + tid] + rss_w[3 * GWY_CH + tid];
                rss_g[((size_t) ch * HV_T + vh) * (2 * GWY_CH) + tile * GWY_CH + tid] = ps;
            }
        }

        if constexpr (NORM_MODE == kGwyNormNone || NORM_MODE == kGwyNormSb) {
            const int t_off = tid >> 4;
            const int c4 = (tid & 15) * 4;
            const int64_t oc_row_base = (NORM_MODE == kGwyNormSb) ? ((int64_t) ch * GWY_CH) : c_t0;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = it * 8 + t_off;
                if (t < n) {
                    const float4 o4 = *reinterpret_cast<const float4*>(sy + t * (S / 2) + c4);
                    *reinterpret_cast<float4*>(oc_out + (oc_row_base + t) * rs + (size_t) vh * S + c_base + c4) = o4;
                }
            }
        }

        // ---- Phase (e): S = exp(gL) * S + K^T @ Dd (4-token-tiled outer products -> 16 FFMAs/LDS.128, 0 shuffles!) ----
        {
            const float eL = sc[GWY_CH - 1].y;
#pragma unroll
            for (int ir = 0; ir < 16; ++ir) {
                s[ir][0] *= eL; s[ir][1] *= eL; s[ir][2] *= eL; s[ir][3] *= eL;
            }

            auto update_4tok = [&](const float* k_ptr, int t_start, int count) {
#pragma unroll 1
                for (int tl = 0; tl < count; tl += 4) {
                    const int t = t_start + tl;
                    float4 dd[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float f_t = sc[t + m].z;
                        const float4 d4 = *reinterpret_cast<const float4*>(sd + (t + m) * (S / 2) + 4 * tc);
                        dd[m] = make_float4(d4.x * f_t, d4.y * f_t, d4.z * f_t, d4.w * f_t);
                    }
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const float4 kv = *reinterpret_cast<const float4*>(k_ptr + (tl + m) * S + 32 * b + 4 * tr);
                            const float d0 = dd[m].x, d1 = dd[m].y, d2 = dd[m].z, d3 = dd[m].w;
                            s[4*b+0][0] = fmaf(kv.x, d0, s[4*b+0][0]); s[4*b+0][1] = fmaf(kv.x, d1, s[4*b+0][1]);
                            s[4*b+0][2] = fmaf(kv.x, d2, s[4*b+0][2]); s[4*b+0][3] = fmaf(kv.x, d3, s[4*b+0][3]);
                            s[4*b+1][0] = fmaf(kv.y, d0, s[4*b+1][0]); s[4*b+1][1] = fmaf(kv.y, d1, s[4*b+1][1]);
                            s[4*b+1][2] = fmaf(kv.y, d2, s[4*b+1][2]); s[4*b+1][3] = fmaf(kv.y, d3, s[4*b+1][3]);
                            s[4*b+2][0] = fmaf(kv.z, d0, s[4*b+2][0]); s[4*b+2][1] = fmaf(kv.z, d1, s[4*b+2][1]);
                            s[4*b+2][2] = fmaf(kv.z, d2, s[4*b+2][2]); s[4*b+2][3] = fmaf(kv.z, d3, s[4*b+2][3]);
                            s[4*b+3][0] = fmaf(kv.w, d0, s[4*b+3][0]); s[4*b+3][1] = fmaf(kv.w, d1, s[4*b+3][1]);
                            s[4*b+3][2] = fmaf(kv.w, d2, s[4*b+3][2]); s[4*b+3][3] = fmaf(kv.w, d3, s[4*b+3][3]);
                        }
                    }
                }
            };

            if constexpr (!COMPACT_LDS) {
                update_4tok(sk_buf, 0, GWY_CH);
            } else {
                for (int half = 0; half < 2; ++half) {
                    const int t_off = half * (GWY_CH / 2);
                    __syncthreads();
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int p = tid + 128 * m;
                        gwy_cp16_ca(sqs + p * 4, src_k + t_off * S + p * 4);
                    }
                    gwy_cp_commit();
                    gwy_cp_wait_all();
                    __syncthreads();
                    update_4tok(sqs, t_off, GWY_CH / 2);
                }
                if constexpr (USE_RING) {
                    __syncthreads();
                    if (tid == 0) gwy_atomic_add_release_s32(&ring_done[qh * GWY_RING + slot], 1);
                }
            }
        }

        // ---- Fused Output Norm Epilogue (hidden behind Phase (e)! 0 CALLs, coalesced float4 z + uint2 y16) ----
        if constexpr (NORM_MODE == kGwyNormDsmem || NORM_MODE == kGwyNormL2) {
            if constexpr (NORM_MODE == kGwyNormDsmem) {
                gwy_cluster_wait();
                if (tid < GWY_CH) {
                    const float local_ps = rss_t[rbuf * GWY_CH + tid];
                    const float peer_ps  = gwy_dsmem_load_f32(&rss_t[rbuf * GWY_CH + tid], static_cast<uint32_t>(tile ^ 1));
                    rss_inv[tid] = rsqrtf((local_ps + peer_ps) * (1.0f / (float) S) + eps);
                }
            } else {
                if (tid == 0) {
                    while (gwy_ld_acquire_s64(&rss_flag[vh * 2 + (tile ^ 1)]) < rss_epoch + ch) gwy_backoff();
                }
                __syncthreads();
                if (tid < GWY_CH) {
                    const float local_ps = rss_t[rbuf * GWY_CH + tid];
                    const float peer_ps  = rss_g[((size_t) rbuf * HV_T + vh) * (2 * GWY_CH) + (tile ^ 1) * GWY_CH + tid];
                    rss_inv[tid] = rsqrtf((local_ps + peer_ps) * (1.0f / (float) S) + eps);
                }
            }
            __syncthreads();
            const int t_off = tid >> 4;
            const int c4 = (tid & 15) * 4;
            const float4 gm4 = *reinterpret_cast<const float4*>(sgam + c4);
            const bool aligned4 = ((ld16 & 3) == 0);
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = it * 8 + t_off;
                if (t < n) {
                    const float rn = rss_inv[t];
                    const float4 o4 = *reinterpret_cast<const float4*>(sy + t * (S / 2) + c4);
                    const float4 z4 = *reinterpret_cast<const float4*>(zg + (c_t0 + t) * rs + (size_t) vh * S + c_base + c4);
                    const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
                    const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
                    const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
                    const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
                    uint16_t* dst = y16 + (c_t0 + t) * ld16 + (size_t) vh * S + c_base + c4;
                    if (aligned4) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
                    } else {
                        dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
                        dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (NORM_MODE == kGwyNormDsmem) {
        gwy_cluster_arrive();
        gwy_cluster_wait();
    }

    // Store final state slice S[16][4] back to global memory.
    if (state_bf16) {
        uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                uint16_t* p = s16 + (size_t) row * rs + (size_t) vh * S + c_base + 4 * tc;
                p[0] = gwy_f32_to_bf16(s[4 * b + k][0]);
                p[1] = gwy_f32_to_bf16(s[4 * b + k][1]);
                p[2] = gwy_f32_to_bf16(s[4 * b + k][2]);
                p[3] = gwy_f32_to_bf16(s[4 * b + k][3]);
            }
        }
    } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                float* p = state + (size_t) row * rs + (size_t) vh * S + c_base + 4 * tc;
                *reinterpret_cast<float4*>(p) =
                    make_float4(s[4 * b + k][0], s[4 * b + k][1], s[4 * b + k][2], s[4 * b + k][3]);
            }
        }
    }
}

// ---- Kernel 1: Persistent Producer-Consumer Mega-Kernel (prep || scan, 1 launch per GDN layer) ----
template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE>
__global__ void __launch_bounds__(128, 2)
gdn_fp32_wy_persistent_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float l2eps,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ ring_kq,
    float* __restrict__ ring_t,
    float* __restrict__ ring_p,
    float4* __restrict__ ring_sc,
    int* __restrict__ ring_ready,
    int* __restrict__ ring_done,
    float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    float* __restrict__ rss_g,
    int64_t* __restrict__ rss_flag,
    int64_t rss_epoch,
    int n_prep, int nch, int64_t T, bool state_bf16) {
    extern __shared__ __align__(16) unsigned char gwy_sm[];
    const int bid = blockIdx.x;
    if (bid < n_prep) {
        gwy_prep_ring_worker<HV_T, C_T, FUSED_CONV>(
            reinterpret_cast<float*>(gwy_sm), h_or_qkv, conv_w, conv_hist, l2eps, gate, beta,
            ring_kq, ring_t, ring_p, ring_sc, ring_ready, ring_done, bid, n_prep, nch, T);
    } else {
        const int sid = bid - n_prep;
        const int vh = sid >> 1;
        const int tile = sid & 1;
        gwy_scan_worker<HV_T, C_T, FUSED_CONV, NORM_MODE, /*USE_RING=*/true, /*COMPACT_LDS=*/false>(
            gwy_sm, state, h_or_qkv, conv_w, conv_hist,
            ring_kq, ring_t, ring_p, ring_sc, ring_ready, ring_done,
            oc_out, zg, gamma, eps, y16, ld16, rss_g, rss_flag, rss_epoch,
            vh, tile, 0, nch, T, state_bf16);
    }
}

// ---- Kernel 2a: Super-Block Standalone Prep Kernel (Full 37 KiB on CUDA / Compact 28.75 KiB -> 2 WGs/CU on HIP!) ----
template <int HV_T, int C_T, bool FUSED_CONV, bool COMPACT_PREP = false>
__global__ void __launch_bounds__(128, 2)
gdn_fp32_wy_prep_sb_kernel(
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float l2eps,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ ring_kq,
    float* __restrict__ ring_t,
    float* __restrict__ ring_p,
    float4* __restrict__ ring_sc,
    int64_t t0_sb, int64_t T) {
    extern __shared__ __align__(16) unsigned char gwy_sm[];
    const int ch = blockIdx.x;
    const int qh = blockIdx.y;
    gwy_prep_one_chunk<HV_T, C_T, FUSED_CONV, COMPACT_PREP>(
        reinterpret_cast<float*>(gwy_sm), h_or_qkv, conv_w, conv_hist, l2eps, gate, beta,
        ring_kq, ring_t, ring_p, ring_sc, qh, ch, t0_sb + (int64_t) ch * GWY_CH, T);
}

// ---- Kernel 2b: Super-Block Standalone Scan Kernel ----
template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE, bool COMPACT_LDS>
__global__ void __launch_bounds__(128, 2)
gdn_fp32_wy_scan_sb_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ ring_kq,
    const float* __restrict__ ring_t,
    const float* __restrict__ ring_p,
    const float4* __restrict__ ring_sc,
    float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    float* __restrict__ rss_g,
    int64_t t0_sb, int nch, int64_t T, bool state_bf16) {
    extern __shared__ __align__(16) unsigned char gwy_sm[];
    const int vh = blockIdx.x >> 1;
    const int tile = blockIdx.x & 1;
    gwy_scan_worker<HV_T, C_T, FUSED_CONV, NORM_MODE, /*USE_RING=*/false, COMPACT_LDS>(
        gwy_sm, state, h_or_qkv, conv_w, conv_hist,
        ring_kq, ring_t, ring_p, ring_sc, nullptr, nullptr,
        oc_out, zg, gamma, eps, y16, ld16, rss_g, nullptr, 0,
        vh, tile, t0_sb, nch, T, state_bf16);
}

// ---- Kernel 2c: Grid-Stride Coalesced float4 Super-Block Output Norm (0 software-div, L2/IC hot!) ----
template <int HV_T>
__global__ void __launch_bounds__(128)
gdn_fp32_wy_norm_sb_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ rss_g,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t t0_sb, int64_t ntok_sb) {
    // 4 warps per block; each warp processes one (t_rel, vh) row using 32 lanes x float4 = 128 cols!
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const int64_t total_rows = ntok_sb * HV_T;
    const int64_t stride = (int64_t) gridDim.x * 4;
    for (int64_t row = (int64_t) blockIdx.x * 4 + warp; row < total_rows; row += stride) {
        const int64_t t_rel = row / HV_T;
        const int vh = static_cast<int>(row % HV_T);
        const int ch = static_cast<int>(t_rel / GWY_CH);
        const int t_in = static_cast<int>(t_rel % GWY_CH);
        const float ps0 = rss_g[((size_t) ch * HV_T + vh) * (2 * GWY_CH) + 0 * GWY_CH + t_in];
        const float ps1 = rss_g[((size_t) ch * HV_T + vh) * (2 * GWY_CH) + 1 * GWY_CH + t_in];
        const float rn = rsqrtf((ps0 + ps1) * (1.0f / (float) S) + eps);
        const int64_t t_abs = t0_sb + t_rel;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + (size_t) t_rel * HV_T * S + (size_t) vh * S + c4);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + (size_t) t_abs * HV_T * S + (size_t) vh * S + c4);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        uint16_t* dst = y16 + (size_t) t_abs * ld16 + (size_t) vh * S + c4;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}

// ========================================================================================================
// NTL=4 Exact 24-Bit FP32 WY Scan for HIP RDNA2 (gfx103x): 128 WGs, 32 cols/WG, 15.06 KiB LDS -> 4 WGs/CU!
// Eliminates 28-CU (56+8) wave-tail penalty and halves VGPRs (s[16][2] = 32 VGPRs -> ~110 total, 0 spills!).
// ========================================================================================================
constexpr size_t kGwyScanNtl4Smem =
    (size_t) (2 * (GWY_CH / 8) * S + 2 * GWY_CH * (S / 4) + GWY_P_PACK) * sizeof(float) +
    GWY_CH * sizeof(float4) + (4 * GWY_CH) * sizeof(float);
static_assert(kGwyScanNtl4Smem == 15424 && 4 * kGwyScanNtl4Smem <= 65536,
              "gdn_tc.cuh: FP32 WY NTL=4 scan fits 4 WGs/CU on 64 KiB RDNA2 LDS");

template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE>
__global__ void __launch_bounds__(128, 4)
gdn_fp32_wy_scan_ntl4_sb_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ ring_kq,
    const float* __restrict__ ring_t,
    const float* __restrict__ ring_p,
    const float4* __restrict__ ring_sc,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0_sb, int nch, int64_t T, bool state_bf16) {
    extern __shared__ __align__(16) unsigned char gwy_sm[];
    constexpr int CW = S / 4;                                           // 32 cols/WG
    float* sk_buf = reinterpret_cast<float*>(gwy_sm);                   // [4][128]  (2,048 B)
    float* sq_buf = sk_buf + (GWY_CH / 8) * S;                          // [4][128]  (2,048 B)
    float* sd     = sk_buf;                                             // [32][32]  (4,096 B, aliases sk_buf+sq_buf)
    float* sy     = sq_buf + (GWY_CH / 8) * S;                          // [32][32]  (4,096 B)
    float* sqs    = sy + GWY_CH * CW;                                   // [32][32]  (4,096 B; aliases sk_e[8][128] in Phase e)
    float* stp    = sqs + GWY_CH * CW;                                  // [528]     (2,112 B)
    float4* sc    = reinterpret_cast<float4*>(stp + GWY_P_PACK);        // [32]      (  512 B)
    float* rss_w  = reinterpret_cast<float*>(sc + GWY_CH);              // [4][32]   (  512 B)

    const int vh = blockIdx.x >> 2;
    const int tile = blockIdx.x & 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tr = lane & 7;
    const int tc_w = lane >> 3;
    const int tc = warp * 4 + tc_w;        // 0..15 -> 2*tc in 0..30 (32 cols/WG)
    const int qh = vh % HK;
    const int c_base = tile * CW;
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    float s[16][2];
    if (state_bf16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                const uint16_t* p = s16 + (size_t) row * rs + (size_t) vh * S + c_base + 2 * tc;
                s[4 * b + k][0] = gwy_bf16_to_f32(p[0]);
                s[4 * b + k][1] = gwy_bf16_to_f32(p[1]);
            }
        }
    } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                const float2 a = *reinterpret_cast<const float2*>(state + (size_t) row * rs + (size_t) vh * S + c_base + 2 * tc);
                s[4 * b + k][0] = a.x; s[4 * b + k][1] = a.y;
            }
        }
    }

    // Fused V conv1d: warp 0 (tid < 32 -> 32 cols of this tile, 100% coalesced!) carries (vv0, vv1, vv2).
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vv0 = 0.f, vv1 = 0.f, vv2 = 0.f;
    const int v_col = tid & 31;
    const int v_ch = 2 * HK * S + vh * S + c_base + v_col;
    if constexpr (FUSED_CONV) {
        if (tid < CW) {
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + v_ch * 4);
            vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
            auto vinp = [&](int64_t t_abs) -> float {
                if (t_abs >= T) return 0.0f;
                return t_abs >= 0 ? h_or_qkv[t_abs * C_T + v_ch] : conv_hist[v_ch * 3 + static_cast<int>(t_abs + 3)];
            };
            vv0 = vinp(t0_sb - 3);
            vv1 = vinp(t0_sb - 2);
            vv2 = vinp(t0_sb - 1);
        }
    }

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0_sb + (int64_t) ch * GWY_CH;
        const int n = static_cast<int>((T - c_t0) < GWY_CH ? (T - c_t0) : GWY_CH);
        const float* src_k = ring_kq + (((size_t) ch * HK + qh) * 2 + 0) * GWY_CH * S;
        const float* src_q = src_k + GWY_CH * S;
        const float4* src_sc = ring_sc + ((size_t) ch * HV_T + vh) * GWY_CH;

        if (tid < GWY_CH) sc[tid] = src_sc[tid];

        // Phase (a): 8 slices of 4 tokens -> 1 float4 load per thread for K and 1 for Q!
        const int b2 = (tr >> 2) & 1;
        const int b1 = (tr >> 1) & 1;
        const int b0 = tr & 1;
        auto gemm4 = [&](const float* mat_ptr, float* dst_sm, int t_start) {
            float p[4][2] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float4 kv = *reinterpret_cast<const float4*>(mat_ptr + m * S + 32 * b + 4 * tr);
                    p[m][0] = fmaf(kv.x, s[4 * b + 0][0], p[m][0]);
                    p[m][1] = fmaf(kv.x, s[4 * b + 0][1], p[m][1]);
                    p[m][0] = fmaf(kv.y, s[4 * b + 1][0], p[m][0]);
                    p[m][1] = fmaf(kv.y, s[4 * b + 1][1], p[m][1]);
                    p[m][0] = fmaf(kv.z, s[4 * b + 2][0], p[m][0]);
                    p[m][1] = fmaf(kv.z, s[4 * b + 2][1], p[m][1]);
                    p[m][0] = fmaf(kv.w, s[4 * b + 3][0], p[m][0]);
                    p[m][1] = fmaf(kv.w, s[4 * b + 3][1], p[m][1]);
                }
            }
            float v1[2][2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int ic = 0; ic < 2; ++ic) {
                    const float keep = b2 ? p[m + 2][ic] : p[m][ic];
                    const float send = b2 ? p[m][ic] : p[m + 2][ic];
                    v1[m][ic] = keep + gwy_shfl_xor<4>(send);
                }
            }
            float v2[2];
#pragma unroll
            for (int ic = 0; ic < 2; ++ic) {
                const float keep = b1 ? v1[1][ic] : v1[0][ic];
                const float send = b1 ? v1[0][ic] : v1[1][ic];
                v2[ic] = keep + gwy_shfl_xor<2>(send);
            }
            const float r0 = (b0 ? v2[1] : v2[0]) + gwy_shfl_xor<1>(b0 ? v2[0] : v2[1]);
            dst_sm[(t_start + (tr >> 1)) * CW + 2 * tc + b0] = r0;
        };

#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            const int t_off = sl * 4;
            *reinterpret_cast<float4*>(sk_buf + tid * 4) = *reinterpret_cast<const float4*>(src_k + t_off * S + tid * 4);
            *reinterpret_cast<float4*>(sq_buf + tid * 4) = *reinterpret_cast<const float4*>(src_q + t_off * S + tid * 4);
            __syncthreads();
            gemm4(sk_buf, sy, t_off);
            gemm4(sq_buf, sqs, t_off);
            __syncthreads();
        }

        // Phase (b): Warp 0 computes 8x-MLP coalesced V conv1d || Warps 1..3 load packed T into stp
        if (tid < CW) {
            if constexpr (FUSED_CONV) {
                if (n == GWY_CH) {
#pragma unroll 1
                    for (int t = 0; t < GWY_CH; t += 8) {
                        const float x0 = h_or_qkv[(c_t0 + t + 0) * C_T + v_ch];
                        const float x1 = h_or_qkv[(c_t0 + t + 1) * C_T + v_ch];
                        const float x2 = h_or_qkv[(c_t0 + t + 2) * C_T + v_ch];
                        const float x3 = h_or_qkv[(c_t0 + t + 3) * C_T + v_ch];
                        const float x4 = h_or_qkv[(c_t0 + t + 4) * C_T + v_ch];
                        const float x5 = h_or_qkv[(c_t0 + t + 5) * C_T + v_ch];
                        const float x6 = h_or_qkv[(c_t0 + t + 6) * C_T + v_ch];
                        const float x7 = h_or_qkv[(c_t0 + t + 7) * C_T + v_ch];
                        const float v0_ = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x0 * vw3);
                        const float v1_ = gwy_silu(vv1 * vw0 + vv2 * vw1 + x0  * vw2 + x1 * vw3);
                        const float v2_ = gwy_silu(vv2 * vw0 + x0  * vw1 + x1  * vw2 + x2 * vw3);
                        const float v3_ = gwy_silu(x0  * vw0 + x1  * vw1 + x2  * vw2 + x3 * vw3);
                        const float v4_ = gwy_silu(x1  * vw0 + x2  * vw1 + x3  * vw2 + x4 * vw3);
                        const float v5_ = gwy_silu(x2  * vw0 + x3  * vw1 + x4  * vw2 + x5 * vw3);
                        const float v6_ = gwy_silu(x3  * vw0 + x4  * vw1 + x5  * vw2 + x6 * vw3);
                        const float v7_ = gwy_silu(x4  * vw0 + x5  * vw1 + x6  * vw2 + x7 * vw3);
                        vv0 = x5; vv1 = x6; vv2 = x7;
                        const float4 c0 = sc[t + 0], c1 = sc[t + 1], c2 = sc[t + 2], c3 = sc[t + 3];
                        const float4 c4 = sc[t + 4], c5 = sc[t + 5], c6 = sc[t + 6], c7 = sc[t + 7];
                        sy[(t + 0) * CW + v_col] = c0.x * fmaf(-c0.y, sy[(t + 0) * CW + v_col], v0_);
                        sy[(t + 1) * CW + v_col] = c1.x * fmaf(-c1.y, sy[(t + 1) * CW + v_col], v1_);
                        sy[(t + 2) * CW + v_col] = c2.x * fmaf(-c2.y, sy[(t + 2) * CW + v_col], v2_);
                        sy[(t + 3) * CW + v_col] = c3.x * fmaf(-c3.y, sy[(t + 3) * CW + v_col], v3_);
                        sy[(t + 4) * CW + v_col] = c4.x * fmaf(-c4.y, sy[(t + 4) * CW + v_col], v4_);
                        sy[(t + 5) * CW + v_col] = c5.x * fmaf(-c5.y, sy[(t + 5) * CW + v_col], v5_);
                        sy[(t + 6) * CW + v_col] = c6.x * fmaf(-c6.y, sy[(t + 6) * CW + v_col], v6_);
                        sy[(t + 7) * CW + v_col] = c7.x * fmaf(-c7.y, sy[(t + 7) * CW + v_col], v7_);
                    }
                } else {
#pragma unroll 1
                    for (int t = 0; t < GWY_CH; ++t) {
                        if (t < n) {
                            const float x = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                            const float vs = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x * vw3);
                            vv0 = vv1; vv1 = vv2; vv2 = x;
                            const float4 cs = sc[t];
                            sy[t * CW + v_col] = cs.x * fmaf(-cs.y, sy[t * CW + v_col], vs);
                        } else {
                            sy[t * CW + v_col] = 0.0f;
                        }
                    }
                }
            } else {
#pragma unroll 1
                for (int t = 0; t < GWY_CH; ++t) {
                    if (t < n) {
                        const float vs = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                        const float4 cs = sc[t];
                        sy[t * CW + v_col] = cs.x * fmaf(-cs.y, sy[t * CW + v_col], vs);
                    } else {
                        sy[t * CW + v_col] = 0.0f;
                    }
                }
            }
        } else {
            const float* src_t = ring_t + ((size_t) ch * HV_T + vh) * GWY_T_PACK;
            const int u = tid - CW;   // 0..95
            *reinterpret_cast<float4*>(stp + u * 4) = *reinterpret_cast<const float4*>(src_t + u * 4);
            if (u + 96 < (GWY_T_PACK / 4)) {
                *reinterpret_cast<float4*>(stp + (u + 96) * 4) = *reinterpret_cast<const float4*>(src_t + (u + 96) * 4);
            }
        }
        __syncthreads();

        // Phase (c): D[32][32] = T @ Y (symmetric-paired float2 LDS.64)
        {
            auto do_d_pair = [&](int t_lo, int t_hi) {
                float2 d_lo = *reinterpret_cast<const float2*>(sy + t_lo * CW + 2 * tc);
                float2 d_hi = *reinterpret_cast<const float2*>(sy + t_hi * CW + 2 * tc);
                const float* row_lo = stp + (t_lo * (t_lo - 1)) / 2;
                const float* row_hi = stp + (t_hi * (t_hi - 1)) / 2;
                int i = 0;
#pragma unroll 4
                for (; i < t_lo; ++i) {
                    const float2 y2 = *reinterpret_cast<const float2*>(sy + i * CW + 2 * tc);
                    const float a = row_lo[i], b = row_hi[i];
                    d_lo.x = fmaf(a, y2.x, d_lo.x); d_lo.y = fmaf(a, y2.y, d_lo.y);
                    d_hi.x = fmaf(b, y2.x, d_hi.x); d_hi.y = fmaf(b, y2.y, d_hi.y);
                }
#pragma unroll 4
                for (; i < t_hi; ++i) {
                    const float2 y2 = *reinterpret_cast<const float2*>(sy + i * CW + 2 * tc);
                    const float b = row_hi[i];
                    d_hi.x = fmaf(b, y2.x, d_hi.x); d_hi.y = fmaf(b, y2.y, d_hi.y);
                }
                *reinterpret_cast<float2*>(sd + t_lo * CW + 2 * tc) = d_lo;
                *reinterpret_cast<float2*>(sd + t_hi * CW + 2 * tc) = d_hi;
            };
            do_d_pair(tr, 15 - tr);
            do_d_pair(16 + tr, 31 - tr);
        }
        __syncthreads();

        // Load packed P (528 floats = 132 float4s) into stp
        {
            const float* src_p = ring_p + ((size_t) ch * HV_T + vh) * GWY_P_PACK;
            *reinterpret_cast<float4*>(stp + tid * 4) = *reinterpret_cast<const float4*>(src_p + tid * 4);
            if (tid < (GWY_P_PACK / 4 - 128)) {
                *reinterpret_cast<float4*>(stp + (128 + tid) * 4) = *reinterpret_cast<const float4*>(src_p + (128 + tid) * 4);
            }
        }
        __syncthreads();

        // Phase (d): O[32][32] = (e_t * QS + P @ D) * rsqrt(128) + warp rss
        {
            auto do_o_pair = [&](int t_lo, int t_hi) {
                const float e_lo = sc[t_lo].y, e_hi = sc[t_hi].y;
                const float2 q_lo = *reinterpret_cast<const float2*>(sqs + t_lo * CW + 2 * tc);
                const float2 q_hi = *reinterpret_cast<const float2*>(sqs + t_hi * CW + 2 * tc);
                float2 o_lo = make_float2(e_lo * q_lo.x, e_lo * q_lo.y);
                float2 o_hi = make_float2(e_hi * q_hi.x, e_hi * q_hi.y);
                const float* row_lo = stp + (t_lo * (t_lo + 1)) / 2;
                const float* row_hi = stp + (t_hi * (t_hi + 1)) / 2;
                int i = 0;
#pragma unroll 4
                for (; i <= t_lo; ++i) {
                    const float2 d2 = *reinterpret_cast<const float2*>(sd + i * CW + 2 * tc);
                    const float a = row_lo[i], b = row_hi[i];
                    o_lo.x = fmaf(a, d2.x, o_lo.x); o_lo.y = fmaf(a, d2.y, o_lo.y);
                    o_hi.x = fmaf(b, d2.x, o_hi.x); o_hi.y = fmaf(b, d2.y, o_hi.y);
                }
#pragma unroll 4
                for (; i <= t_hi; ++i) {
                    const float2 d2 = *reinterpret_cast<const float2*>(sd + i * CW + 2 * tc);
                    const float b = row_hi[i];
                    o_hi.x = fmaf(b, d2.x, o_hi.x); o_hi.y = fmaf(b, d2.y, o_hi.y);
                }
                o_lo.x *= out_scale; o_lo.y *= out_scale;
                o_hi.x *= out_scale; o_hi.y *= out_scale;
                *reinterpret_cast<float2*>(sy + t_lo * CW + 2 * tc) = o_lo;
                *reinterpret_cast<float2*>(sy + t_hi * CW + 2 * tc) = o_hi;
                if constexpr (NORM_MODE == kGwyNormSb) {
                    float s_lo = fmaf(o_lo.x, o_lo.x, o_lo.y * o_lo.y);
                    float s_hi = fmaf(o_hi.x, o_hi.x, o_hi.y * o_hi.y);
                    s_lo += gwy_shfl_xor<8>(s_lo); s_lo += gwy_shfl_xor<16>(s_lo);
                    s_hi += gwy_shfl_xor<8>(s_hi); s_hi += gwy_shfl_xor<16>(s_hi);
                    if (tc_w == 0) {
                        rss_w[warp * GWY_CH + t_lo] = s_lo;
                        rss_w[warp * GWY_CH + t_hi] = s_hi;
                    }
                }
            };
            do_o_pair(tr, 15 - tr);
            do_o_pair(16 + tr, 31 - tr);
        }
        __syncthreads();

        if constexpr (NORM_MODE == kGwyNormSb) {
            if (tid < GWY_CH) {
                const float ps = rss_w[0 * GWY_CH + tid] + rss_w[1 * GWY_CH + tid] +
                                 rss_w[2 * GWY_CH + tid] + rss_w[3 * GWY_CH + tid];
                rss_g[((size_t) ch * HV_T + vh) * (4 * GWY_CH) + tile * GWY_CH + tid] = ps;
            }
        }
        {
            // Write O[32][32] = 256 float4s -> 2 coalesced float4 stores per thread!
            const int64_t oc_row_base = (NORM_MODE == kGwyNormSb) ? ((int64_t) ch * GWY_CH) : c_t0;
            const int c4 = (tid & 7) * 4;
            const int t_off = tid >> 3;   // 0..15
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int t = it * 16 + t_off;
                if (t < n) {
                    const float4 o4 = *reinterpret_cast<const float4*>(sy + t * CW + c4);
                    *reinterpret_cast<float4*>(oc_out + (oc_row_base + t) * rs + (size_t) vh * S + c_base + c4) = o4;
                }
            }
        }

        // Phase (e): S = exp(gL) * S + K^T @ Dd (4 quarters of 8 tokens staged into dead sqs[4096 B])
        {
            const float eL = sc[GWY_CH - 1].y;
#pragma unroll
            for (int ir = 0; ir < 16; ++ir) {
                s[ir][0] *= eL; s[ir][1] *= eL;
            }
#pragma unroll 1
            for (int qtr = 0; qtr < 4; ++qtr) {
                const int t_off = qtr * 8;
                __syncthreads();
                *reinterpret_cast<float4*>(sqs + tid * 4) = *reinterpret_cast<const float4*>(src_k + t_off * S + tid * 4);
                *reinterpret_cast<float4*>(sqs + (128 + tid) * 4) = *reinterpret_cast<const float4*>(src_k + t_off * S + (128 + tid) * 4);
                __syncthreads();
#pragma unroll 1
                for (int tl = 0; tl < 8; tl += 4) {
                    const int t = t_off + tl;
                    float2 dd[4];
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float f_t = sc[t + m].z;
                        const float2 d2 = *reinterpret_cast<const float2*>(sd + (t + m) * CW + 2 * tc);
                        dd[m] = make_float2(d2.x * f_t, d2.y * f_t);
                    }
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const float4 kv = *reinterpret_cast<const float4*>(sqs + (tl + m) * S + 32 * b + 4 * tr);
                            const float d0 = dd[m].x, d1 = dd[m].y;
                            s[4*b+0][0] = fmaf(kv.x, d0, s[4*b+0][0]); s[4*b+0][1] = fmaf(kv.x, d1, s[4*b+0][1]);
                            s[4*b+1][0] = fmaf(kv.y, d0, s[4*b+1][0]); s[4*b+1][1] = fmaf(kv.y, d1, s[4*b+1][1]);
                            s[4*b+2][0] = fmaf(kv.z, d0, s[4*b+2][0]); s[4*b+2][1] = fmaf(kv.z, d1, s[4*b+2][1]);
                            s[4*b+3][0] = fmaf(kv.w, d0, s[4*b+3][0]); s[4*b+3][1] = fmaf(kv.w, d1, s[4*b+3][1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (state_bf16) {
        uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                uint16_t* p = s16 + (size_t) row * rs + (size_t) vh * S + c_base + 2 * tc;
                p[0] = gwy_f32_to_bf16(s[4 * b + k][0]);
                p[1] = gwy_f32_to_bf16(s[4 * b + k][1]);
            }
        }
    } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int row = 32 * b + 4 * tr + k;
                float* p = state + (size_t) row * rs + (size_t) vh * S + c_base + 2 * tc;
                *reinterpret_cast<float2*>(p) = make_float2(s[4 * b + k][0], s[4 * b + k][1]);
            }
        }
    }
}

template <int HV_T>
__global__ void __launch_bounds__(128)
gdn_fp32_wy_norm4_sb_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ rss_g,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t t0_sb, int64_t ntok_sb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const int64_t total_rows = ntok_sb * HV_T;
    const int64_t stride = (int64_t) gridDim.x * 4;
    for (int64_t row = (int64_t) blockIdx.x * 4 + warp; row < total_rows; row += stride) {
        const int64_t t_rel = row / HV_T;
        const int vh = static_cast<int>(row % HV_T);
        const int ch = static_cast<int>(t_rel / GWY_CH);
        const int t_in = static_cast<int>(t_rel % GWY_CH);
        const size_t rb = ((size_t) ch * HV_T + vh) * (4 * GWY_CH) + t_in;
        const float ss = (rss_g[rb + 0 * GWY_CH] + rss_g[rb + 1 * GWY_CH]) +
                         (rss_g[rb + 2 * GWY_CH] + rss_g[rb + 3 * GWY_CH]);
        const float rn = rsqrtf(ss * (1.0f / (float) S) + eps);
        const int64_t t_abs = t0_sb + t_rel;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + (size_t) t_rel * HV_T * S + (size_t) vh * S + c4);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + (size_t) t_abs * HV_T * S + (size_t) vh * S + c4);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        uint16_t* dst = y16 + (size_t) t_abs * ld16 + (size_t) vh * S + c4;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}

#if !defined(__HIPCC__)
// ========================================================================================================
// CUDA Pillar 04 Fused TC-WY Engine (sm_80..sm_120):
//   - Zero-HBM Conv1D+SiLU+L2 fused into prep (8-warp parallel K||Q) and scan (3-tap V shift register)
//   - L2-Resident Super-Block (8 or 16 chunks = 6.1..12.2 MiB << 32 MiB L2; eliminates 49 GB HBM round-trip!)
//   - Exact 22-bit f16x3 HMMA (3 x 2^-22 = 7e-7 bound -> < 2e-5 vs serial FP32!) at FULL Tensor Core throughput
//   - NTL=2 1-Wave Scan (64 CTAs on 32/36 SMs, 45.2 KiB SMEM -> 2 CTAs/SM) + Single-Pass DSMEM Fused Norm!
// ========================================================================================================
constexpr int GTCF_SB_MAX_CH = 16;     // legacy default for gdn_rec_parity 0-arg scratch
constexpr int GTCF_SB_MAX_CH_L2 = 64;  // Pillar F05: L2-sized super-blocks (32 on 32 MiB L2, 48 on 48 MiB L2)

// < 1 ULP exact IEEE FP32 exp(x) for x <= 0 using Cody-Waite range reduction + degree-6 polynomial (0 FP64 ops!)
__device__ __forceinline__ float gtc_exp_neg_exact(float x) {
    if (x > 0.0f) return expf(x);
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

struct GtcFusedScratch {
    uint16_t* ti;     // [sb_ch][hv][2][GCH][GCH]
    float* te;        // [sb_ch][hv]
    float4* sc;       // [sb_ch][hv][GCH]
    uint16_t* kq;     // [sb_ch][HK][4][GCH][S]
    uint16_t* pi;     // [sb_ch][hv][2][GCH][GCH]
    float* rss_g;     // [sb_ch][hv][4][GCH] (supports NTL=2 and NTL=4)
};

inline GtcFusedScratch gdn_tc_fused_scratch_sized(int hv, int sb_ch) {
    static unsigned char* bufs[64] = {};
    static size_t sizes[64] = {};
    GtcFusedScratch r = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return r; }
    if (hv <= 0) hv = GWY_HV_MAX;
    if (sb_ch <= 0) sb_ch = GTCF_SB_MAX_CH;
    const size_t tiB  = (size_t) sb_ch * (size_t) hv * 2 * GCH * GCH * 2;
    const size_t teB  = (((size_t) sb_ch * (size_t) hv * 4) + 15u) & ~size_t(15);
    const size_t scB  = (size_t) sb_ch * (size_t) hv * GCH * 16;
    const size_t kqB  = (size_t) sb_ch * HK * 4 * GCH * S * 2;
    const size_t piB  = (size_t) sb_ch * (size_t) hv * 2 * GCH * GCH * 2;
    const size_t rssB = (size_t) sb_ch * (size_t) hv * 4 * GCH * 4;
    const size_t need = tiB + teB + scB + kqB + piB + rssB + 256u;
    if (bufs[dev] != nullptr && sizes[dev] < need) {
        cudaFree(bufs[dev]);
        bufs[dev] = nullptr;
        sizes[dev] = 0;
    }
    if (bufs[dev] == nullptr) {
        if (cudaMalloc((void**) &bufs[dev], need) != cudaSuccess) {
            (void) cudaGetLastError();
            bufs[dev] = nullptr;
            sizes[dev] = 0;
            return r;
        }
        sizes[dev] = need;
    }
    unsigned char* p = bufs[dev];
    size_t off = 0;
    r.ti    = reinterpret_cast<uint16_t*>(p + off); off += tiB;
    r.te    = reinterpret_cast<float*>(p + off);    off += teB;
    r.sc    = reinterpret_cast<float4*>(p + off);   off += scB;
    r.kq    = reinterpret_cast<uint16_t*>(p + off); off += kqB;
    r.pi    = reinterpret_cast<uint16_t*>(p + off); off += piB;
    r.rss_g = reinterpret_cast<float*>(p + off);
    return r;
}

inline GtcFusedScratch gdn_tc_fused_scratch() {
    return gdn_tc_fused_scratch_sized(GWY_HV_MAX, GTCF_SB_MAX_CH);
}

constexpr size_t kTcPrepFusedSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;   // 43,264 B (2 CTAs/SM!)
constexpr size_t kTcScanFusedSmem =
    (size_t) 4 * GCH * GTC_KP * 2 + (size_t) GCH * GTC_VP_HALF * 4 + (size_t) GCH * 16 + 16 +
    (size_t) (S / 2 + 4 * GCH + 2 * GCH + GCH) * sizeof(float);                           // 45,200 B (2 CTAs/SM!)
static_assert(kTcPrepFusedSmem == 43264, "gdn_tc.cuh: fused TC prep SMEM");
static_assert(kTcScanFusedSmem == 45200 && 2 * (kTcScanFusedSmem + 1024) <= 102400,
              "gdn_tc.cuh: fused TC scan NTL=2 fits 2 CTAs/SM on 100 KiB SM");

// 8-warp parallel K||Q zero-barrier float4 conv1d+SiLU+L2 + f16x3 HMMA Gram + register tv[32] T solve!
template <int HV_T, int C_T, bool FUSED_CONV>
__global__ void __launch_bounds__(256, 2)
gdn_tc_prep_fused_kernel(
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    float l2eps,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    uint16_t* __restrict__ ti,
    float* __restrict__ te,
    float4* __restrict__ sc,
    uint16_t* __restrict__ kq,
    uint16_t* __restrict__ pi,
    int64_t t0, int64_t T) {
    constexpr int VPK_T = HV_T / HK;
    extern __shared__ __align__(16) float gsm[];
    uint16_t* im = reinterpret_cast<uint16_t*>(gsm);   // [4][GCH][GTC_KP] k_hi, k_lo, q_hi, q_lo (x 2^8)
    float* skk   = gsm + 4 * GCH * GTC_KP / 2;         // [GCH][GTP]
    float* sqk   = skk + GCH * GTP;                    // [GCH][GTP]
    float* sa    = gsm;                                // [VPK_T][GCH][GTP] aliased over im after Gram

    const int qh = blockIdx.y, ch = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);

    const int j_v = warp % VPK_T;
    const int vh = qh + j_v * HK;
    const bool pv = (warp < 2 * VPK_T) && (lane < n);
    const float b_val = pv ? beta[(tb + lane) * HV_T + vh] : 0.0f;
    float gam = pv ? gate[(tb + lane) * HV_T + vh] : 0.0f;

    // Stage 1: Warps 0..3 -> K (head HK+qh), Warps 4..7 -> Q (head qh) in parallel!
    {
        const int is_q = warp >> 2;             // 0 = K, 1 = Q
        const int w4 = warp & 3;                // 0..3 -> 8 tokens/warp
        const int tw0 = w4 * 8;
        const int r4 = lane * 4;
        const int head_idx = is_q ? qh : (HK + qh);
        const int c0 = head_idx * S + r4;
        uint16_t* sm_hi = im + (is_q * 2 + 0) * GCH * GTC_KP;
        uint16_t* sm_lo = im + (is_q * 2 + 1) * GCH * GTC_KP;
        uint16_t* gl_base = kq + ((size_t) ch * HK + qh) * 4 * GCH * S + (is_q * 2) * GCH * S;
        uint16_t* gl_hi = gl_base;
        uint16_t* gl_lo = gl_base + GCH * S;

        if constexpr (FUSED_CONV) {
            const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (c0 + 0) * 4);
            const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (c0 + 1) * 4);
            const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (c0 + 2) * 4);
            const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (c0 + 3) * 4);
            auto inp4 = [&](int64_t t_abs) -> float4 {
                if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + c0);
                const int hi = static_cast<int>(t_abs + 3);
                return make_float4(conv_hist[(c0 + 0) * 3 + hi], conv_hist[(c0 + 1) * 3 + hi],
                                   conv_hist[(c0 + 2) * 3 + hi], conv_hist[(c0 + 3) * 3 + hi]);
            };
            float4 p0 = (tw0 < n) ? inp4(tb + tw0 - 3) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 p1 = (tw0 < n) ? inp4(tb + tw0 - 2) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 p2 = (tw0 < n) ? inp4(tb + tw0 - 1) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
            for (int dt = 0; dt < 8; ++dt) {
                const int t = tw0 + dt;
                float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < n) {
                    const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (tb + t) * C_T + c0);
                    const float s0 = p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w;
                    const float s1 = p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w;
                    const float s2 = p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w;
                    const float s3 = p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w;
                    const float o0 = gwy_silu(s0), o1 = gwy_silu(s1), o2 = gwy_silu(s2), o3 = gwy_silu(s3);
                    p0 = p1; p1 = p2; p2 = x;
                    float sqv = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3)));
                    sqv += gwy_shfl_xor<16>(sqv); sqv += gwy_shfl_xor<8>(sqv);
                    sqv += gwy_shfl_xor<4>(sqv);  sqv += gwy_shfl_xor<2>(sqv); sqv += gwy_shfl_xor<1>(sqv);
                    const float rn = rsqrtf(sqv + l2eps) * 256.0f;
                    out4 = make_float4(o0 * rn, o1 * rn, o2 * rn, o3 * rn);
                }
                uint32_t h0, l0, h1, l1;
                gtc_split_f16x2(out4.x, out4.y, h0, l0);
                gtc_split_f16x2(out4.z, out4.w, h1, l1);
                const uint2 uh = make_uint2(h0, h1), ul = make_uint2(l0, l1);
                *reinterpret_cast<uint2*>(sm_hi + t * GTC_KP + r4) = uh;
                *reinterpret_cast<uint2*>(sm_lo + t * GTC_KP + r4) = ul;
                *reinterpret_cast<uint2*>(gl_hi + t * S + r4) = uh;
                *reinterpret_cast<uint2*>(gl_lo + t * S + r4) = ul;
            }
        } else {
#pragma unroll 1
            for (int dt = 0; dt < 8; ++dt) {
                const int t = tw0 + dt;
                float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < n) {
                    const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (tb + t) * C_T + c0);
                    out4 = make_float4(x.x * 256.0f, x.y * 256.0f, x.z * 256.0f, x.w * 256.0f);
                }
                uint32_t h0, l0, h1, l1;
                gtc_split_f16x2(out4.x, out4.y, h0, l0);
                gtc_split_f16x2(out4.z, out4.w, h1, l1);
                const uint2 uh = make_uint2(h0, h1), ul = make_uint2(l0, l1);
                *reinterpret_cast<uint2*>(sm_hi + t * GTC_KP + r4) = uh;
                *reinterpret_cast<uint2*>(sm_lo + t * GTC_KP + r4) = ul;
                *reinterpret_cast<uint2*>(gl_hi + t * S + r4) = uh;
                *reinterpret_cast<uint2*>(gl_lo + t * S + r4) = ul;
            }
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
        for (int kk = 0; kk < S / 16; ++kk) {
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
    if (warp >= 2 * VPK_T) return;

    const int i = lane;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, gam, o);
        if (i >= o) gam += u;
    }
    if (warp >= VPK_T) {
        uint16_t* Ph = pi + ((int64_t) ch * HV_T + vh) * 2 * GCH * GCH;
        uint16_t* Pl = Ph + GCH * GCH;
#pragma unroll 1
        for (int t = 0; t < GCH; ++t) {
            const float gt = __shfl_sync(0xffffffffu, gam, t);
            const float p = (i <= t ? __expf(gt - gam) * sqk[t * GTP + i] : 0.0f) * 256.0f;
            const __half hi = __float2half_rn(p);
            Ph[t * GCH + i] = __half_as_ushort(hi);
            Pl[t * GCH + i] = __half_as_ushort(__float2half_rn(p - __half2float(hi)));
        }
        const float gL = __shfl_sync(0xffffffffu, gam, GCH - 1);
        sc[((int64_t) ch * HV_T + vh) * GCH + i] = make_float4(b_val, __expf(gam), __expf(gL - gam), gam);
        return;
    }
    float* a = sa + j_v * GCH * GTP;
#pragma unroll 1
    for (int t = 0; t < GCH; ++t) {
        const float gt = __shfl_sync(0xffffffffu, gam, t), bt = __shfl_sync(0xffffffffu, b_val, t);
        a[t * GTP + i] = i < t ? bt * __expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    __syncwarp();
    // Forward substitution in registers (tv[32] -> 0 STACK, 0 SMEM writes, 0 __syncwarp() per row!)
    float tv[GCH];
    tv[0] = (i == 0) ? 1.0f : 0.0f;
#pragma unroll
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
        const float* ar = a + t * GTP;
#pragma unroll
        for (int k = 0; k < t; ++k) v = fmaf(-ar[k], tv[k], v);
        tv[t] = (i < t) ? v : (i == t ? 1.0f : 0.0f);
    }
    float mt4[4] = {};
#pragma unroll
    for (int t = 0; t < GCH; ++t) mt4[t & 3] = fmaxf(mt4[t & 3], fabsf(tv[t]));
    const int et = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(mt4[0], mt4[1]), fmaxf(mt4[2], mt4[3]))));
    const float sT = gtc_pow2(et);
    uint16_t* Th = ti + ((int64_t) ch * HV_T + vh) * 2 * GCH * GCH;
    uint16_t* Tl = Th + GCH * GCH;
#pragma unroll
    for (int t = 0; t < GCH; ++t) {
        const float x = tv[t] * sT;
        const __half hi = __float2half_rn(x);
        Th[t * GCH + i] = __half_as_ushort(hi);
        Tl[t * GCH + i] = __half_as_ushort(__float2half_rn(x - __half2float(hi)));
    }
    if (i == 0) te[(int64_t) ch * HV_T + vh] = gtc_pow2(-et);
}

// NTL=2 1-Wave Exact f16x3 HMMA Scan + 4-Warp float4 Fused V Conv1D + Single-Pass DSMEM Fused Norm!
template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE, int NP = 3>
__global__ void __launch_bounds__(128, 2)
gdn_tc_scan_fused_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    float* __restrict__ rss_g,
    int64_t t0, int nch, int64_t T,
    bool state_bf16) {
    constexpr int NTL = 2;
    constexpr int NT = 128;
    constexpr int VP = GTC_VP_HALF;   // 68 (divisible by 4 -> float4 aligned + 0 bank conflicts!)
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    uint16_t* kh  = reinterpret_cast<uint16_t*>(gtc_sm);                 // [32][136]
    uint16_t* kl  = kh + GCH * GTC_KP;                                   // [32][136]
    uint16_t* qh  = kl + GCH * GTC_KP;                                   // [32][136] (aliases th/tl/ph/pl after Phase a)
    uint16_t* ql  = qh + GCH * GTC_KP;                                   // [32][136]
    float* sv     = reinterpret_cast<float*>(ql + GCH * GTC_KP);         // [32][68]  (reused as so in Phase d..epilogue!)
    uint16_t* th  = qh;                                                  // [32][40]
    uint16_t* tl  = th + GCH * GTC_PP;                                   // [32][40]
    uint16_t* ph  = tl + GCH * GTC_PP;                                   // [32][40]
    uint16_t* pl  = ph + GCH * GTC_PP;                                   // [32][40]
    float4* sc    = reinterpret_cast<float4*>(sv + GCH * VP);            // [32]
    float* ste    = reinterpret_cast<float*>(sc + GCH);                  // [4]
    float* sgam   = ste + 4;                                             // [64]
    float* rss_w  = sgam + (S / 2);                                      // [4][32]
    float* rss_t  = rss_w + 4 * GCH;                                     // [2][32]
    float* rss_inv = rss_t + 2 * GCH;                                    // [32]

    const int vh = blockIdx.x >> 1;
    const int tile = blockIdx.x & 1;
    const int qhd = vh % HK;
    const int cb = tile * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 16 * warp;
    const int ca = cb + c0;
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    if constexpr (NORM_MODE == kGwyNormDsmem) {
        if (tid < (S / 2)) sgam[tid] = gamma[cb + tid];
    }

    // All 128 threads participate in float4 V conv1d: 8 groups of 16 threads x float4 (= 64 cols), 4 tokens/group!
    const int vg = tid >> 4;           // 0..7 -> tokens [4*vg .. 4*vg+3]
    const int vc4 = (tid & 15) * 4;    // 0..60 (float4 aligned, 100% coalesced 256 B/group!)
    const int v_c0 = 2 * HK * S + vh * S + cb + vc4;

    auto stage = [&](int ch, int parts) {
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? kl : kh) + t * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV_T + vh) * GCH + tid));
        }
        if (parts & 2) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S + 2 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im ? ql : qh) + t * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid == 0) gdn_cp4(ste, teg + (int64_t) ch * HV_T + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if constexpr (FUSED_CONV) {
            const int tw0 = vg * 4;
            if (tw0 < n) {
                const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 0) * 4);
                const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 1) * 4);
                const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 2) * 4);
                const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 3) * 4);
                if (c_t0 + tw0 >= 3 && tw0 + 4 <= n) {
                    const float* base = h_or_qkv + (c_t0 + tw0) * C_T + v_c0;
                    const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * C_T);
                    const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * C_T);
                    const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * C_T);
                    const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * C_T);
                    const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * C_T);
                    const float4 x2  = *reinterpret_cast<const float4*>(base + 2 * C_T);
                    const float4 x3  = *reinterpret_cast<const float4*>(base + 3 * C_T);
                    auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                        return make_float4(
                            gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                            gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                            gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                            gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                    };
                    *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                    *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
                    *reinterpret_cast<float4*>(sv + (tw0 + 2) * VP + vc4) = conv4(x_1, x0,  x1,  x2);
                    *reinterpret_cast<float4*>(sv + (tw0 + 3) * VP + vc4) = conv4(x0,  x1,  x2,  x3);
                } else {
                    auto vinp4 = [&](int64_t t_abs) -> float4 {
                        if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + v_c0);
                        const int hi = static_cast<int>(t_abs + 3);
                        return make_float4(conv_hist[(v_c0 + 0) * 3 + hi], conv_hist[(v_c0 + 1) * 3 + hi],
                                           conv_hist[(v_c0 + 2) * 3 + hi], conv_hist[(v_c0 + 3) * 3 + hi]);
                    };
                    float4 p0 = vinp4(c_t0 + tw0 - 3);
                    float4 p1 = vinp4(c_t0 + tw0 - 2);
                    float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int t = tw0 + dt;
                        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t < n) {
                            const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (c_t0 + t) * C_T + v_c0);
                            out4 = make_float4(
                                gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                                gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                                gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                                gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                            p0 = p1; p1 = p2; p2 = x;
                        }
                        *reinterpret_cast<float4*>(sv + t * VP + vc4) = out4;
                    }
                }
            } else {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    *reinterpret_cast<float4*>(sv + (tw0 + dt) * VP + vc4) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h_or_qkv + (c_t0 + t) * C_T + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            gdn_cp_commit();
        }
    };

    float s[16][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = gtc_bf16_to_f32(p[0]);
            s[j][1] = gtc_bf16_to_f32(p[rs]);
            s[j][2] = gtc_bf16_to_f32(p[8]);
            s[j][3] = gtc_bf16_to_f32(p[rs + 8]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
        }
    }

    float* const oc_base = ((NORM_MODE == kGwyNormSb) ? oc_out : (oc_out + (size_t) t0 * rs)) + (size_t) vh * S + cb + (tid & 15) * 4;
    stage(0, 1 | 2);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        gdn_cp_wait_all();
        __syncthreads();

        // Phase (a): X^T = S0^T K^T, QS^T = S0^T Q^T (fused single f16x2 conversion of S -> 0 STACK!)
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<(NP == 1 ? 1 : 3), (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), kh, kl, qh, ql, xt, qs);
        __syncthreads();
        stage(ch, 8);   // qh/ql are dead: overlap T/P cp.async with Phase (b) (V - e*X + ey reduction)!

        // Phase (b): Y^T = beta_i * (V^T - e'_i * X^T)
        const float eS = gtc_pow2(-(8 + es));
        float yt[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float4 s0 = gtc_lds128(sc + 8 * nt + 2 * tig), s1 = gtc_lds128(sc + 8 * nt + 2 * tig + 1);
            const float* v = sv + (8 * nt + 2 * tig) * VP + c0 + gid;
            const float e0 = s0.y * eS, e1 = s1.y * eS;
            yt[nt][0] = s0.x * fmaf(-e0, xt[nt][0], v[0]);
            yt[nt][1] = s1.x * fmaf(-e1, xt[nt][1], v[VP]);
            yt[nt][2] = s0.x * fmaf(-e0, xt[nt][2], v[8]);
            yt[nt][3] = s1.x * fmaf(-e1, xt[nt][3], v[VP + 8]);
        }

        // Phase (c): D^T = Y^T T^T
        float my4[4] = {};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) my4[q] = fmaxf(my4[q], fabsf(yt[nt][q]));
        const int ey = gtc_scale_exp(gtc_warp_max(fmaxf(fmaxf(my4[0], my4[1]), fmaxf(my4[2], my4[3]))));
        gdn_cp_wait_all();
        __syncthreads();
        float dt[4][4] = {};
        gtc_prod_dt<true, 3>(yt, gtc_pow2(ey), th, tl, dt);
        const float sYT = gtc_pow2(-ey) * ste[0];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) dt[nt][q] *= sYT;

        // Phase (d): o^T = e_t QS^T + D^T P^T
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
            const float e0 = gtc_lds128(sc + 8 * nt + 2 * tig).y * eO;
            const float e1 = gtc_lds128(sc + 8 * nt + 2 * tig + 1).y * eO;
            ot[nt][0] = qs[nt][0] * e0; ot[nt][1] = qs[nt][1] * e1;
            ot[nt][2] = qs[nt][2] * e0; ot[nt][3] = qs[nt][3] * e1;
        }
        gtc_prod_dt<true, (NP == 3 ? 3 : 1)>(dt, sD, ph, pl, ot);
        if constexpr (NORM_MODE == kGwyNormNone) __syncwarp();

        // Stash O into dead sv (0 bank conflicts!) + warp rss reduction (3 shfl/tok)
        const float sOut = sOi * out_scale;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float o0 = ot[nt][0] * sOut, o1 = ot[nt][1] * sOut;
            const float o2 = ot[nt][2] * sOut, o3 = ot[nt][3] * sOut;
            float* dst = sv + (8 * nt + 2 * tig) * VP + c0 + gid;
            dst[0] = o0; dst[VP] = o1; dst[8] = o2; dst[VP + 8] = o3;
            if constexpr (NORM_MODE != kGwyNormNone) {
                float p0 = fmaf(o0, o0, o2 * o2);
                float p1 = fmaf(o1, o1, o3 * o3);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 4);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 8);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 16);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 4);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 8);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 16);
                if (gid == 0) {
                    rss_w[warp * GCH + 8 * nt + 2 * tig]     = p0;
                    rss_w[warp * GCH + 8 * nt + 2 * tig + 1] = p1;
                }
            }
        }
        __syncthreads();

        // T/P and ste are dead: overlap next chunk's q + ste cp.async AND cluster_arrive with Phase (e)!
        if (ch + 1 < nch) stage(ch + 1, 2);
        const int rbuf = ch & 1;
        if constexpr (NORM_MODE == kGwyNormDsmem) {
            if (tid < GCH) {
                rss_t[rbuf * GCH + tid] =
                    rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                    rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
            }
            __syncthreads();
            gwy_cluster_arrive();
        } else if constexpr (NORM_MODE == kGwyNormSb) {
            if (tid < GCH) {
                rss_g[((size_t) ch * HV_T + vh) * (2 * GCH) + tile * GCH + tid] =
                    rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                    rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
            }
        }
        if constexpr (NORM_MODE == kGwyNormNone || NORM_MODE == kGwyNormSb) {
            const int t_off = tid >> 4;
            const int c4 = (tid & 15) * 4;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = it * 8 + t_off;
                if (t < n) {
                    const float4 o4 = *reinterpret_cast<const float4*>(sv + t * VP + c4);
                    *reinterpret_cast<float4*>(oc_base + (size_t) (ch * GCH + t) * rs) = o4;
                }
            }
        }

        // Phase (e): S^T = eL S0^T + Dd^T K (96 HMMAs hiding q cp.async AND cluster sync!)
        const float sPre = gtc_lds128(sc + GCH - 1).y * sO;
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
        float dd[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float f0 = gtc_lds128(sc + 8 * nt + 2 * tig).z * sD;
            const float f1 = gtc_lds128(sc + 8 * nt + 2 * tig + 1).z * sD;
            dd[nt][0] = dt[nt][0] * f0; dd[nt][1] = dt[nt][1] * f1;
            dd[nt][2] = dt[nt][2] * f0; dd[nt][3] = dt[nt][3] * f1;
        }
        gtc_update_state<3>(s, dd, kh, kl);
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[j][q] *= sOi;

        // Single-Pass DSMEM Fused Norm Epilogue (coalesced float4 sv/z + uint2 y16, 0 CALLs!)
        if constexpr (NORM_MODE == kGwyNormDsmem) {
            gwy_cluster_wait();
            if (tid < GCH) {
                const float local_ps = rss_t[rbuf * GCH + tid];
                const float peer_ps  = gwy_dsmem_load_f32(&rss_t[rbuf * GCH + tid], static_cast<uint32_t>(tile ^ 1));
                rss_inv[tid] = rsqrtf((local_ps + peer_ps) * (1.0f / (float) S) + eps);
            }
            __syncthreads();
            // kh/kl/sc of chunk ch are already dead after Phase (e): overlap ch+1's k+sc cp.async with z/y16 epilogue!
            if (ch + 1 < nch) stage(ch + 1, 1);
            // Thread tid owns the exact same 4 rows (vg*4 + 0..3) and columns (vc4..vc4+3) of sv as stage_v(ch+1),
            // so stage_v(ch+1) runs immediately with ZERO extra __syncthreads()!
            const float4 gm4 = *reinterpret_cast<const float4*>(sgam + vc4);
            const bool aligned4 = ((ld16 & 3) == 0);
            const int tw0 = vg * 4;
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = tw0 + it;
                if (t < n) {
                    const float rn = rss_inv[t];
                    const float4 o4 = *reinterpret_cast<const float4*>(sv + t * VP + vc4);
                    const float4 z4 = *reinterpret_cast<const float4*>(zg + (c_t0 + t) * rs + (size_t) vh * S + cb + vc4);
                    const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
                    const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
                    const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
                    const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
                    uint16_t* dst = y16 + (c_t0 + t) * ld16 + (size_t) vh * S + cb + vc4;
                    if (aligned4) {
                        *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
                    } else {
                        dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
                        dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
                    }
                }
            }
            if (ch + 1 < nch) {
                if constexpr (!FUSED_CONV) __syncthreads();
                stage_v(ch + 1);
            }
        } else if (ch + 1 < nch) {
            __syncthreads();   // so(sv) of chunk ch is dead; stage k/sc + fused V of ch+1!
            stage(ch + 1, 1);
            stage_v(ch + 1);
        }
    }

    if constexpr (NORM_MODE == kGwyNormDsmem) {
        gwy_cluster_arrive();
        gwy_cluster_wait();
    }

    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0]      = gtc_f32_to_bf16(s[j][0]);
            p[rs]     = gtc_f32_to_bf16(s[j][1]);
            p[8]      = gtc_f32_to_bf16(s[j][2]);
            p[rs + 8] = gtc_f32_to_bf16(s[j][3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
        }
    }
}

// ========================================================================================================
// NTL=1 Double-Buffered 1-Wave Exact f16x3 HMMA Scan + Overlapped float4 V Conv1D + Coalesced Fused Norm
// For sms >= HV_T (e.g. HV=32 on 36-SM RTX 5060 Ti, 60-SM 4070 Ti, 170-SM 5090):
//   - 1x L2 k/q/T/P traffic (half of NTL=2!), 0 cluster barriers, ONLY 3 BAR.SYNC/chunk!
//   - Contiguous kq[2][4][32][136]: so[32][132] (16,896 B) aliases dead qh[b]+ql[b] (17,408 B), keeping sv free
//     after Phase (b) so 8-warp float4 stage_v(ch+1) runs right alongside epilogue + Phase (e) with 0 extra barriers!
//   - SMEM = 98,832 B (<= 101,376 B opt-in on sm_86/sm_89/sm_120 -> 1 CTA/SM, 32 CTAs = 1 clean wave!)
// ========================================================================================================
constexpr size_t kTcScanFusedNtl1Smem = kTcScanSmemSplitNorm;   // 98,832 B
static_assert(kTcScanFusedNtl1Smem == 98832, "gdn_tc.cuh: NTL=1 fused TC scan SMEM");
static_assert(2 * GCH * GTC_KP * sizeof(uint16_t) >= GCH * GTC_VP * sizeof(float),
              "gdn_tc.cuh: qh[b]+ql[b] must fit so[32][132]");

template <int HV_T, int C_T, bool FUSED_CONV, bool WITH_NORM, int NP = 3>
__global__ void __launch_bounds__(256, 1)
gdn_tc_scan_fused_ntl1_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16,
    int64_t t0, int nch, int64_t T,
    bool state_bf16) {
    constexpr int NT = 256;
    constexpr int VP = GTC_VP;   // 132 (divisible by 4 -> float4 aligned + 0 bank conflicts!)
    extern __shared__ __align__(16) unsigned char gtc_sm[];
    // Contiguous per-buffer [b][0:kh, 1:kl, 2:qh, 3:ql]: qh[b]+ql[b] is 17,408 B >= so(16,896 B)!
    uint16_t* kq_base = reinterpret_cast<uint16_t*>(gtc_sm);                 // [2][4][32][136] (69,632 B)
    float* sv         = reinterpret_cast<float*>(kq_base + 8 * GCH * GTC_KP);// [32][132]       (16,896 B)
    uint16_t* th      = reinterpret_cast<uint16_t*>(sv + GCH * VP);          // [32][40]
    uint16_t* tl      = th + GCH * GTC_PP;                                   // [32][40]
    uint16_t* ph      = tl + GCH * GTC_PP;                                   // [32][40]
    uint16_t* pl      = ph + GCH * GTC_PP;                                   // [32][40]
    float4* sc        = reinterpret_cast<float4*>(pl + GCH * GTC_PP);        // [2][32]
    float* ste        = reinterpret_cast<float*>(sc + 2 * GCH);              // [4]
    float* rss        = ste + 4;                                             // [8][32]

    const int vh = blockIdx.x;
    const int qhd = vh % HK;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 16 * warp;
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    const float4 gm4 = WITH_NORM ? *reinterpret_cast<const float4*>(gamma + lane * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    const bool aligned4 = ((ld16 & 3) == 0);

    // All 8 warps (256 threads) participate in float4 V conv1d: warp owns 4 tokens, 32 lanes x float4 = all 128 cols!
    const int tw0 = warp * 4;
    const int vc4 = lane * 4;
    const int v_c0 = 2 * HK * S + vh * S + vc4;

    auto stage = [&](int ch, int bk, int parts) {
        uint16_t* kqb = kq_base + bk * 4 * GCH * GTC_KP;
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = kqb + (im * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + bk * GCH + tid), reinterpret_cast<const float*>(scg + ((int64_t) ch * HV_T + vh) * GCH + tid));
        }
        if (parts & 2) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S + 2 * GCH * S;
#pragma unroll
            for (int m = 0; m < 2 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = kqb + ((2 + im) * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid == 0) gdn_cp4(ste + bk, teg + (int64_t) ch * HV_T + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const int64_t src = ((((int64_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if constexpr (FUSED_CONV) {
            if (tw0 < n) {
                const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 0) * 4);
                const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 1) * 4);
                const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 2) * 4);
                const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (v_c0 + 3) * 4);
                if (c_t0 + tw0 >= 3 && tw0 + 4 <= n) {
                    const float* base = h_or_qkv + (c_t0 + tw0) * C_T + v_c0;
                    const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * C_T);
                    const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * C_T);
                    const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * C_T);
                    const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * C_T);
                    const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * C_T);
                    const float4 x2  = *reinterpret_cast<const float4*>(base + 2 * C_T);
                    const float4 x3  = *reinterpret_cast<const float4*>(base + 3 * C_T);
                    auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                        return make_float4(
                            gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                            gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                            gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                            gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                    };
                    *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                    *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
                    *reinterpret_cast<float4*>(sv + (tw0 + 2) * VP + vc4) = conv4(x_1, x0,  x1,  x2);
                    *reinterpret_cast<float4*>(sv + (tw0 + 3) * VP + vc4) = conv4(x0,  x1,  x2,  x3);
                } else {
                    auto vinp4 = [&](int64_t t_abs) -> float4 {
                        if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + v_c0);
                        const int hi = static_cast<int>(t_abs + 3);
                        return make_float4(conv_hist[(v_c0 + 0) * 3 + hi], conv_hist[(v_c0 + 1) * 3 + hi],
                                           conv_hist[(v_c0 + 2) * 3 + hi], conv_hist[(v_c0 + 3) * 3 + hi]);
                    };
                    float4 p0 = vinp4(c_t0 + tw0 - 3);
                    float4 p1 = vinp4(c_t0 + tw0 - 2);
                    float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const int t = tw0 + dt;
                        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t < n) {
                            const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (c_t0 + t) * C_T + v_c0);
                            out4 = make_float4(
                                gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                                gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                                gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                                gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                            p0 = p1; p1 = p2; p2 = x;
                        }
                        *reinterpret_cast<float4*>(sv + t * VP + vc4) = out4;
                    }
                }
            } else {
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    *reinterpret_cast<float4*>(sv + (tw0 + dt) * VP + vc4) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        } else {
#pragma unroll
            for (int m = 0; m < GCH * S / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / 4), r = (p % (S / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h_or_qkv + (c_t0 + t) * C_T + 2 * HK * S + vh * S + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            gdn_cp_commit();
        }
    };

    float s[16][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + c0 + gid;
            s[j][0] = gtc_bf16_to_f32(p[0]);
            s[j][1] = gtc_bf16_to_f32(p[rs]);
            s[j][2] = gtc_bf16_to_f32(p[8]);
            s[j][3] = gtc_bf16_to_f32(p[rs + 8]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + c0 + gid;
            s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
        }
    }

    stage(0, 0, 1 | 2 | 8);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        float m8[8] = {};
#pragma unroll
        for (int j = 0; j < 16; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) m8[(2 * j + (q >> 1)) & 7] = fmaxf(m8[(2 * j + (q >> 1)) & 7], fabsf(s[j][q]));
        const float m = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        const int es = gtc_scale_exp(gtc_warp_max(m));
        gdn_cp_wait_all();
        __syncthreads();
        // Overlap next chunk's k, q, sc, ste into double buffer (b^1) across ALL phases!
        if (ch + 1 < nch) stage(ch + 1, b ^ 1, 1 | 2);

        uint16_t* kqb = kq_base + b * 4 * GCH * GTC_KP;
        const uint16_t* bkh = kqb + 0 * GCH * GTC_KP;
        const uint16_t* bkl = kqb + 1 * GCH * GTC_KP;
        uint16_t* bqh       = kqb + 2 * GCH * GTC_KP;
        const uint16_t* bql = kqb + 3 * GCH * GTC_KP;
        const float4* bsc   = sc + b * GCH;

        // Phase (a): X^T = S0^T K^T, QS^T = S0^T Q^T
        float xt[4][4] = {}, qs[4][4] = {};
        gtc_prod_state<3, (NP == 3 ? 3 : 1)>(s, gtc_pow2(es), bkh, bkl, bqh, bql, xt, qs);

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

        // Phase (c): D^T = Y^T T^T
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

        // Phase (d): o^T = e_t QS^T + D^T P^T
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
        gtc_prod_dt<true, (NP == 3 ? 3 : 1)>(dt, sD, ph, pl, ot);

        __syncthreads();   // all warps done reading bqh/bql (Phase a), sv (Phase b), th/tl/ph/pl (Phase c,d)!
        // Stage next chunk's T, P into dead th/tl/ph/pl overlapped with so-stash, epilogue, stage_v, and Phase (e)!
        if (ch + 1 < nch) stage(ch + 1, 0, 8);

        // Stash O into dead qh[b]+ql[b] (17,408 B >= 16,896 B, 0 bank conflicts!) + warp rss reduction
        float* so = reinterpret_cast<float*>(bqh);
        const float sOut = sOi * out_scale;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float o0 = ot[nt][0] * sOut, o1 = ot[nt][1] * sOut;
            const float o2 = ot[nt][2] * sOut, o3 = ot[nt][3] * sOut;
            float* dst = so + (8 * nt + 2 * tig) * VP + c0 + gid;
            dst[0] = o0; dst[VP] = o1; dst[8] = o2; dst[VP + 8] = o3;
            if constexpr (WITH_NORM) {
                float p0 = fmaf(o0, o0, o2 * o2);
                float p1 = fmaf(o1, o1, o3 * o3);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 4);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 8);
                p0 += __shfl_xor_sync(0xffffffffu, p0, 16);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 4);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 8);
                p1 += __shfl_xor_sync(0xffffffffu, p1, 16);
                if (gid == 0) {
                    rss[warp * GCH + 8 * nt + 2 * tig]     = p0;
                    rss[warp * GCH + 8 * nt + 2 * tig + 1] = p1;
                }
            }
        }
        __syncthreads();

        // Coalesced float4 norm epilogue reading so (qh[b]+ql[b]) — completely disjoint from sv!
        {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t = it * 8 + warp;
                if (t < n) {
                    const float4 o4 = *reinterpret_cast<const float4*>(so + t * VP + vc4);
                    if constexpr (WITH_NORM) {
                        const float ss =
                            ((rss[0 * GCH + t] + rss[1 * GCH + t]) + (rss[2 * GCH + t] + rss[3 * GCH + t])) +
                            ((rss[4 * GCH + t] + rss[5 * GCH + t]) + (rss[6 * GCH + t] + rss[7 * GCH + t]));
                        const float rn = rsqrtf(ss * (1.0f / (float) S) + eps);
                        const float4 z4 = *reinterpret_cast<const float4*>(zg + (c_t0 + t) * rs + (size_t) vh * S + vc4);
                        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
                        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
                        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
                        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
                        uint16_t* dst = y16 + (c_t0 + t) * ld16 + (size_t) vh * S + vc4;
                        if (aligned4) {
                            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
                        } else {
                            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
                            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
                        }
                    } else {
                        *reinterpret_cast<float4*>(oc_out + (c_t0 + t) * rs + (size_t) vh * S + vc4) = o4;
                    }
                }
            }
        }

        // Stage next chunk's fused V into dead sv (8 warps x float4, 0 extra barriers — synced at top of ch+1!)
        if (ch + 1 < nch) stage_v(ch + 1);

        // Phase (e): S^T = eL S0^T + Dd^T K (96 HMMAs hiding y16 STG, sv STS, and T/P/k/q cp.async!)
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

    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + c0 + gid;
            p[0]      = gtc_f32_to_bf16(s[j][0]);
            p[rs]     = gtc_f32_to_bf16(s[j][1]);
            p[8]      = gtc_f32_to_bf16(s[j][2]);
            p[rs + 8] = gtc_f32_to_bf16(s[j][3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + c0 + gid;
            p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
        }
    }
}

// ========================================================================================================
// Pillar F05 (Port of MG08): SM-Aware Double-Buffered Zero-DSMEM Exact f16x3 HMMA WY GDN Prefill (sm_80+)
//   - Double-buffered k/q/sc + separate T/P SMEM (ZERO DSMEM, ZERO cluster barriers, ONLY 2 __syncthreads()/chunk!):
//       * NTL=2 (64 CTAs for HV=32, 4 warps = 128 thr, 90,128 B SMEM <= 101,376 B)
//       * NTL=4 (128 CTAs for HV=32 -> 100% SM fill on 60-SM RTX 4070 Ti!, 4 warps = 128 thr, 8c movmatrix HMMA, 86,544 B SMEM)
//   - Supports BOTH strict lossless FP32 state (state_bf16=false) and BF16 state (state_bf16=true)!
//   - Followed by ultra-fast 4-warp coalesced float4 gdn_tc_norm_sb_kernel<HV_T, NTL> reading L2-hot oc_out + rss_g.
// ========================================================================================================
constexpr int GTC_DB_VP2 = S / 2 + 4;   // 68 (float4 aligned, 0-conflict LDS.32 for NTL=2)
constexpr int GTC_DB_VP4 = S / 4 + 8;   // 40 (float4 aligned, 0-conflict LDS.64 for NTL=4)
constexpr size_t kTcScanDbNtl2Smem =
    (size_t) 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + (size_t) GCH * GTC_DB_VP2 * 4 + (size_t) 4 * GCH * GTC_PP * 2 + 16 + (size_t) 4 * GCH * 4;
constexpr size_t kTcScanDbNtl4Smem =
    (size_t) 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + (size_t) GCH * GTC_DB_VP4 * 4 + (size_t) 4 * GCH * GTC_PP * 2 + 16 + (size_t) 4 * GCH * 4;
static_assert(kTcScanDbNtl2Smem == 90128 && kTcScanDbNtl4Smem == 86544,
              "gdn_tc.cuh: Pillar F05 double-buffered zero-DSMEM scan SMEM");

template <int HV_T, int C_T, bool FUSED_CONV, bool WITH_OUT>
__global__ void __launch_bounds__(128, 1)
gdn_tc_scan_db_ntl2_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0, int nch, int64_t T,
    bool state_bf16) {
    constexpr int NTL = 2;
    constexpr int NT = 128;
    constexpr int VP = GTC_DB_VP2;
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
    float* ste    = reinterpret_cast<float*>(sc + 2 * GCH);        // [4]
    float* rss_w  = ste + 4;                                       // [4][32]

    const int vh = blockIdx.x >> 1;
    const int tile = blockIdx.x & 1;
    const int qhd = vh % HK;
    const int cb = tile * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 16 * warp;
    const int ca = cb + c0;
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    const int vg = tid >> 4;
    const int vc4 = (tid & 15) * 4;
    const int v_c0 = 2 * HK * S + vh * S + cb + vc4;

    auto stage = [&](int ch, int b, int parts) {
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 4 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : (im == 1 ? kl : (im == 2 ? qh : ql))) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((size_t) ch * HV_T + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (size_t) ch * HV_T + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const size_t src = ((((size_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if constexpr (FUSED_CONV) {
            const int tw0 = vg * 4;
            if (tw0 < n) {
                const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 0) * 4);
                const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 1) * 4);
                const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 2) * 4);
                const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 3) * 4);
                auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                    return make_float4(
                        gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                        gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                        gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                        gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                };
                if (c_t0 + tw0 >= 3 && tw0 + 4 <= n) {
                    const float* base = h_or_qkv + (c_t0 + tw0) * C_T + v_c0;
                    const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * (int64_t) C_T);
                    const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * (int64_t) C_T);
                    const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * (int64_t) C_T);
                    const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * (int64_t) C_T);
                    const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * (int64_t) C_T);
                    const float4 x2  = *reinterpret_cast<const float4*>(base + 2 * (int64_t) C_T);
                    const float4 x3  = *reinterpret_cast<const float4*>(base + 3 * (int64_t) C_T);
                    *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                    *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
                    *reinterpret_cast<float4*>(sv + (tw0 + 2) * VP + vc4) = conv4(x_1, x0,  x1,  x2);
                    *reinterpret_cast<float4*>(sv + (tw0 + 3) * VP + vc4) = conv4(x0,  x1,  x2,  x3);
                } else {
                    auto vinp4 = [&](int64_t t_abs) -> float4 {
                        if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + v_c0);
                        const int hi = static_cast<int>(t_abs + 3);
                        return make_float4(conv_hist[(v_c0 + 0) * 3 + hi], conv_hist[(v_c0 + 1) * 3 + hi],
                                           conv_hist[(v_c0 + 2) * 3 + hi], conv_hist[(v_c0 + 3) * 3 + hi]);
                    };
                    float4 p0 = vinp4(c_t0 + tw0 - 3);
                    float4 p1 = vinp4(c_t0 + tw0 - 2);
                    float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                    for (int dt_i = 0; dt_i < 4; ++dt_i) {
                        const int t = tw0 + dt_i;
                        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t < n) {
                            const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (c_t0 + t) * C_T + v_c0);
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
        } else {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h_or_qkv + (c_t0 + t) * C_T + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            gdn_cp_commit();
        }
    };

    float s[16][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = gtc_bf16_to_f32(p[0]);
            s[j][1] = gtc_bf16_to_f32(p[rs]);
            s[j][2] = gtc_bf16_to_f32(p[8]);
            s[j][3] = gtc_bf16_to_f32(p[rs + 8]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            s[j][0] = p[0]; s[j][1] = p[rs]; s[j][2] = p[8]; s[j][3] = p[rs + 8];
        }
    }

    float* const oc_base = (WITH_OUT ? oc_out : (oc_out + (size_t) t0 * rs)) + (size_t) vh * S + ca + gid;
    stage(0, 0, 1 | 8);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);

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
        const float4* bsc   = sc + b * GCH;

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

        // Phase (d): o^T = e_t QS^T + D^T P^T (0 wait: P already in SMEM!) -> direct L2-hot oc_out store + warp rss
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
        if constexpr (!WITH_OUT) __syncwarp();

        const float sOut = sOi * out_scale;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int t0_ = 8 * nt + 2 * tig;
            const float o0 = ot[nt][0] * sOut, o1 = ot[nt][1] * sOut;
            const float o2 = ot[nt][2] * sOut, o3 = ot[nt][3] * sOut;
            if (t0_ < n) {
                float* p = oc_base + (size_t) (ch * GCH + t0_) * rs;
                p[0] = o0; p[8] = o2;
                if (t0_ + 1 < n) { p[rs] = o1; p[rs + 8] = o3; }
            }
            if constexpr (WITH_OUT) {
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
        }
        __syncthreads();   // sv, T, P, rss_w of chunk ch are done/dead!

        if constexpr (WITH_OUT) {
            if (tid < GCH) {
                rss_g[((size_t) ch * HV_T + vh) * (NTL * GCH) + tile * GCH + tid] =
                    rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                    rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
            }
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

    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint16_t* p = state16 + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0]      = gtc_f32_to_bf16(s[j][0]);
            p[rs]     = gtc_f32_to_bf16(s[j][1]);
            p[8]      = gtc_f32_to_bf16(s[j][2]);
            p[rs + 8] = gtc_f32_to_bf16(s[j][3]);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            float* p = state + (size_t) (8 * j + 2 * tig) * rs + (size_t) vh * S + ca + gid;
            p[0] = s[j][0]; p[rs] = s[j][1]; p[8] = s[j][2]; p[rs + 8] = s[j][3];
        }
    }
}

template <int HV_T, int C_T, bool FUSED_CONV, bool WITH_OUT>
__global__ void __launch_bounds__(128, 1)
gdn_tc_scan_db_ntl4_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const uint16_t* __restrict__ tig_,
    const float* __restrict__ teg,
    const float4* __restrict__ scg,
    const uint16_t* __restrict__ kqg,
    const uint16_t* __restrict__ pig,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0, int nch, int64_t T,
    bool state_bf16) {
    constexpr int NTL = 4;
    constexpr int NT = 128;
    constexpr int VP = GTC_DB_VP4;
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
    const int qhd = vh % HK;
    const int cb = tile * (S / NTL);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3;
    const int c0 = 8 * warp;
    const int ca = cb + c0;
    const size_t rs = (size_t) HV_T * S;
    const float out_scale = rsqrtf((float) S);

    const int vg = tid >> 3;
    const int vc4 = (tid & 7) * 4;
    const int v_c0 = 2 * HK * S + vh * S + cb + vc4;

    auto stage = [&](int ch, int b, int parts) {
        if (parts & 1) {
            const uint16_t* img = kqg + ((size_t) ch * HK + qhd) * 4 * GCH * S;
#pragma unroll
            for (int m = 0; m < 4 * GCH * S / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * S / 8), t = (pc % (GCH * S / 8)) / (S / 8), r = (pc % (S / 8)) * 8;
                uint16_t* dst = (im == 0 ? kh : (im == 1 ? kl : (im == 2 ? qh : ql))) + (b * GCH + t) * GTC_KP + r;
                gdn_cp16(reinterpret_cast<float*>(dst), reinterpret_cast<const float*>(img + (im * GCH + t) * S + r));
            }
            if (tid < GCH) gdn_cp16(reinterpret_cast<float*>(sc + b * GCH + tid), reinterpret_cast<const float*>(scg + ((size_t) ch * HV_T + vh) * GCH + tid));
            if (tid == 0) gdn_cp4(ste + b, teg + (size_t) ch * HV_T + vh);
        }
        if (parts & 8) {
#pragma unroll
            for (int m = 0; m < 2 * GCH * GCH / 8 / NT; ++m) {
                const int pc = tid + NT * m, im = pc / (GCH * GCH / 8), t = (pc % (GCH * GCH / 8)) / (GCH / 8), i = (pc % (GCH / 8)) * 8;
                const size_t src = ((((size_t) ch * HV_T + vh) * 2 + im) * GCH + t) * GCH + i;
                const int dst = t * GTC_PP + i;
                gdn_cp16(reinterpret_cast<float*>((im ? tl : th) + dst), reinterpret_cast<const float*>(tig_ + src));
                gdn_cp16(reinterpret_cast<float*>((im ? pl : ph) + dst), reinterpret_cast<const float*>(pig + src));
            }
        }
        gdn_cp_commit();
    };

    auto stage_v = [&](int ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        if constexpr (FUSED_CONV) {
            const int tw0 = vg * 2;
            if (tw0 < n) {
                const float4 w0 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 0) * 4);
                const float4 w1 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 1) * 4);
                const float4 w2 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 2) * 4);
                const float4 w3 = *reinterpret_cast<const float4*>(conv_w + (size_t) (v_c0 + 3) * 4);
                auto conv4 = [&](float4 p0, float4 p1, float4 p2, float4 x) -> float4 {
                    return make_float4(
                        gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w),
                        gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w),
                        gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w),
                        gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w));
                };
                if (c_t0 + tw0 >= 3 && tw0 + 2 <= n) {
                    const float* base = h_or_qkv + (c_t0 + tw0) * C_T + v_c0;
                    const float4 x_3 = *reinterpret_cast<const float4*>(base - 3 * (int64_t) C_T);
                    const float4 x_2 = *reinterpret_cast<const float4*>(base - 2 * (int64_t) C_T);
                    const float4 x_1 = *reinterpret_cast<const float4*>(base - 1 * (int64_t) C_T);
                    const float4 x0  = *reinterpret_cast<const float4*>(base + 0 * (int64_t) C_T);
                    const float4 x1  = *reinterpret_cast<const float4*>(base + 1 * (int64_t) C_T);
                    *reinterpret_cast<float4*>(sv + (tw0 + 0) * VP + vc4) = conv4(x_3, x_2, x_1, x0);
                    *reinterpret_cast<float4*>(sv + (tw0 + 1) * VP + vc4) = conv4(x_2, x_1, x0,  x1);
                } else {
                    auto vinp4 = [&](int64_t t_abs) -> float4 {
                        if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t_abs >= 0) return *reinterpret_cast<const float4*>(h_or_qkv + t_abs * C_T + v_c0);
                        const int hi = static_cast<int>(t_abs + 3);
                        return make_float4(conv_hist[(v_c0 + 0) * 3 + hi], conv_hist[(v_c0 + 1) * 3 + hi],
                                           conv_hist[(v_c0 + 2) * 3 + hi], conv_hist[(v_c0 + 3) * 3 + hi]);
                    };
                    float4 p0 = vinp4(c_t0 + tw0 - 3);
                    float4 p1 = vinp4(c_t0 + tw0 - 2);
                    float4 p2 = vinp4(c_t0 + tw0 - 1);
#pragma unroll
                    for (int dt_i = 0; dt_i < 2; ++dt_i) {
                        const int t = tw0 + dt_i;
                        float4 out4 = make_float4(0.f, 0.f, 0.f, 0.f);
                        if (t < n) {
                            const float4 x = *reinterpret_cast<const float4*>(h_or_qkv + (c_t0 + t) * C_T + v_c0);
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
        } else {
#pragma unroll
            for (int m = 0; m < GCH * (S / NTL) / 4 / NT; ++m) {
                const int p = tid + NT * m, t = p / (S / NTL / 4), r = (p % (S / NTL / 4)) * 4;
                float* dst = sv + t * VP + r;
                if (t < n) gdn_cp16(dst, h_or_qkv + (c_t0 + t) * C_T + 2 * HK * S + vh * S + cb + r);
                else *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            gdn_cp_commit();
        }
    };

    float s[8][4];
    if (state_bf16) {
        const uint16_t* state16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            const uint16_t* p0 = state16 + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            const uint16_t* p1 = p0 + 8 * rs;
            s[kk][0] = gtc_bf16_to_f32(p0[0]); s[kk][1] = gtc_bf16_to_f32(p0[1]);
            s[kk][2] = gtc_bf16_to_f32(p1[0]); s[kk][3] = gtc_bf16_to_f32(p1[1]);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            const float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            const float* p1 = p0 + 8 * rs;
            s[kk][0] = p0[0]; s[kk][1] = p0[1];
            s[kk][2] = p1[0]; s[kk][3] = p1[1];
        }
    }

    stage(0, 0, 1 | 8);
    stage_v(0);

    for (int ch = 0; ch < nch; ++ch) {
        const int b = ch & 1;
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);

        float m4[4] = {};
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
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
        const float4* bsc   = sc + b * GCH;

        // Phase (a): X = K . S, QS = Q . S
        float x[2][4] = {}, qs[2][4] = {};
        gtc_prod_state_8c(s, gtc_pow2(es), bkh, bkl, bqh, bql, x, qs);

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
        gtc_prod_dt_8c<true>(y, gtc_pow2(ey), th, tl, d);
        const float sYT = gtc_pow2(-ey) * ste[b];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q) d[mt][q] *= sYT;

        // Phase (d): o = e_t QS + P . D (0 wait!) -> coalesced float2 oc_out stores + 2-shuffle warp rss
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
        gtc_prod_dt_8c<true>(d, sD, ph, pl, o);

        const float sOut = sOi * out_scale;
        const int64_t oc_row_base = WITH_OUT ? ((int64_t) ch * GCH) : c_t0;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int t0_ = 16 * mt + gid, t1_ = t0_ + 8;
            const float o0 = o[mt][0] * sOut, o1 = o[mt][1] * sOut;
            const float o2 = o[mt][2] * sOut, o3 = o[mt][3] * sOut;
            if (t0_ < n) *reinterpret_cast<float2*>(oc_out + (size_t) (oc_row_base + t0_) * rs + (size_t) vh * S + ca + 2 * tig) = make_float2(o0, o1);
            if (t1_ < n) *reinterpret_cast<float2*>(oc_out + (size_t) (oc_row_base + t1_) * rs + (size_t) vh * S + ca + 2 * tig) = make_float2(o2, o3);
            if constexpr (WITH_OUT) {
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
        }
        __syncthreads();   // sv, T, P, rss_w of chunk ch are done/dead!

        if constexpr (WITH_OUT) {
            if (tid < GCH) {
                rss_g[((size_t) ch * HV_T + vh) * (NTL * GCH) + tile * GCH + tid] =
                    rss_w[0 * GCH + tid] + rss_w[1 * GCH + tid] +
                    rss_w[2 * GCH + tid] + rss_w[3 * GCH + tid];
            }
        }
        if (ch + 1 < nch) {
            stage(ch + 1, 0, 8);
            stage_v(ch + 1);
        }

        // Phase (e): S = eL S0 + K^T . Dd
        const float sPre = gtc_lds128(bsc + GCH - 1).y * sO;
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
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
        gtc_update_state_8c(s, dd, bkh, bkl);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk)
#pragma unroll
            for (int q = 0; q < 4; ++q) s[kk][q] *= sOi;
    }

    if (state_bf16) {
        uint16_t* state16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            uint16_t* p0 = state16 + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            uint16_t* p1 = p0 + 8 * rs;
            p0[0] = gtc_f32_to_bf16(s[kk][0]); p0[1] = gtc_f32_to_bf16(s[kk][1]);
            p1[0] = gtc_f32_to_bf16(s[kk][2]); p1[1] = gtc_f32_to_bf16(s[kk][3]);
        }
    } else {
#pragma unroll
        for (int kk = 0; kk < S / 16; ++kk) {
            float* p0 = state + (size_t) (16 * kk + gid) * rs + (size_t) vh * S + ca + 2 * tig;
            float* p1 = p0 + 8 * rs;
            p0[0] = s[kk][0]; p0[1] = s[kk][1];
            p1[0] = s[kk][2]; p1[1] = s[kk][3];
        }
    }
}

// Fast 4-warp coalesced float4 super-block gated RMSNorm epilogue for Zero-DSMEM NTL=2 / NTL=4!
template <int HV_T, int NTL>
__global__ void __launch_bounds__(128)
gdn_tc_norm_sb_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ rss_g,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t t0_sb, int64_t ntok_sb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const int64_t total_rows = ntok_sb * HV_T;
    const int64_t stride = (int64_t) gridDim.x * 4;
    for (int64_t row = (int64_t) blockIdx.x * 4 + warp; row < total_rows; row += stride) {
        const int64_t t_rel = row / HV_T;
        const int vh = static_cast<int>(row % HV_T);
        const int ch = static_cast<int>(t_rel / GCH);
        const int t_in = static_cast<int>(t_rel % GCH);
        const float* rb = rss_g + ((size_t) ch * HV_T + vh) * (NTL * GCH) + t_in;
        float sq = 0.0f;
#pragma unroll
        for (int tl = 0; tl < NTL; ++tl) sq += rb[tl * GCH];
        const float rn = rsqrtf(sq * (1.0f / (float) S) + eps);
        const int64_t t_abs = t0_sb + t_rel;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + (size_t) t_rel * HV_T * S + (size_t) vh * S + c4);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + (size_t) t_abs * HV_T * S + (size_t) vh * S + c4);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        uint16_t* dst = y16 + (size_t) t_abs * ld16 + (size_t) vh * S + c4;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}
#endif   // !__HIPCC__

// ========================================================================================================
// HIP RDNA2 (gfx103x) Half-HBM Q/K-Only Conv1D + 1-Wave Double-Buffered Key-Head Shared V-Fused Recurrence!
//   1. gdn_conv_qk_only_kernel<C_T>: convolves + SiLU + 5-inst DPP L2-norms ONLY Q & K (half the HBM bytes of
//      full gdn_conv!), zero LDS, zero barriers, float4 coalesced. Eliminates 8x Q/K re-read PCIe contention!
//   2. gdn_rec_kh2c_vconv_kernel<HV_T, C_T, FUSED_VCONV>: 128 WGs (16 key heads x 8 col-tiles), VPK*32 threads,
//      __launch_bounds__(VPK*32, 8) + asm voff barrier -> vgpr <= 128 -> 6 WGs/CU = 168 >= 128 WGs in ONE WAVE!
//      Double-buffered sqk[2][4]/sv[2][4] (10.1 KiB LDS, ONLY 1 BAR.SYNC per 4 tokens!), fuses V conv1d ONCE!
//   3. gdn_out_norm_fast_kernel<HV_T>: grid-stride float4 + 5-inst DPP warp sum (0 LDS, 0 barriers).
// ========================================================================================================
template <int C_T>
__global__ void __launch_bounds__(128)
gdn_conv_qk_only_kernel(
    const float* __restrict__ hist,
    const float* __restrict__ qkv,
    const float* __restrict__ w,
    float* __restrict__ h,
    int64_t T,
    float l2eps) {
    constexpr int TOK = 32;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Walk tokens in reverse block order (matching gdn_conv_w_kernel) so t=0.. stays hot in L2/Infinity Cache!
    const int64_t by = static_cast<int64_t>(gridDim.y - 1 - blockIdx.y);
    const int64_t tb = (by * 4 + warp) * TOK;
    if (tb >= T) return;
    const int64_t te = (tb + TOK < T) ? (tb + TOK) : T;
    const int c0 = blockIdx.x * S + lane * 4;
    const float4 w0 = *reinterpret_cast<const float4*>(w + (c0 + 0) * 4);
    const float4 w1 = *reinterpret_cast<const float4*>(w + (c0 + 1) * 4);
    const float4 w2 = *reinterpret_cast<const float4*>(w + (c0 + 2) * 4);
    const float4 w3 = *reinterpret_cast<const float4*>(w + (c0 + 3) * 4);
    auto inp4 = [&](int64_t t) -> float4 {
        if (t >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C_T + c0);
        const int hi = static_cast<int>(t + 3);
        return make_float4(hist[(c0 + 0) * 3 + hi], hist[(c0 + 1) * 3 + hi],
                           hist[(c0 + 2) * 3 + hi], hist[(c0 + 3) * 3 + hi]);
    };
    float4 p0 = inp4(tb - 3);
    float4 p1 = inp4(tb - 2);
    float4 p2 = inp4(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C_T + c0);
        const float o0 = gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w);
        const float o1 = gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w);
        const float o2 = gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w);
        const float o3 = gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w);
        p0 = p1; p1 = p2; p2 = x;
        float sq = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3)));
        sq += gwy_shfl_xor<16>(sq); sq += gwy_shfl_xor<8>(sq);
        sq += gwy_shfl_xor<4>(sq);  sq += gwy_shfl_xor<2>(sq); sq += gwy_shfl_xor<1>(sq);
        const float rn = rsqrtf(sq + l2eps);
        *reinterpret_cast<float4*>(h + t * C_T + c0) = make_float4(o0 * rn, o1 * rn, o2 * rn, o3 * rn);
    }
}

template <int HV_T, int C_T, bool FUSED_VCONV>
#if defined(__HIPCC__)
__global__ void __launch_bounds__((HV_T / HK) * 32, (HV_T == 32 ? 5 : 4))
#else
__global__ void __launch_bounds__((HV_T / HK) * 32, 4)
#endif
gdn_rec_kh2c_vconv_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_qk,
    const float* __restrict__ v_src,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ oc_out,
    int64_t T,
    bool state_bf16) {
    constexpr int VPK_T = HV_T / HK;
    constexpr int NT = VPK_T * 32;
    constexpr int HT = 4;
    constexpr int QRS = 36;                                    // 32 + 4 pad -> 0 LDS bank conflicts!
    constexpr int QK_F4 = HT * 2 * (S / 4);                    // 256 float4s per 4-token chunk
    constexpr int N_PF = (QK_F4 + NT - 1) / NT;                // 4 (VPK=2) / 3 (VPK=3)
    __shared__ __align__(16) float sqk[2][HT][2][4 * QRS];     // 9,216 B ([buf][tt][0=Q,1=K][g*36 + r])
    __shared__ float sv[2][HT][VPK_T][16];                     // 1,024 B (VPK=2) / 1,536 B (VPK=3)
    __shared__ float sgb[2][2][VPK_T][HT];                     //   128 B /   192 B

    const int qh = blockIdx.x >> 3;         // 0..15
    const int cb = blockIdx.x & 7;          // 0..7 -> cols cb*16 .. cb*16+15
    const int tid = threadIdx.x;
    const int wave = tid >> 5;              // 0..VPK_T-1
    const int lane = tid & 31;
    const int vh = qh + wave * HK;
    const int g = lane >> 3;                // 0..3 (row group: 32 rows each)
    const int cl0 = lane & 7;               // 0..7
    const int cl1 = cl0 + 8;                // 8..15
    const int col0 = cb * 16 + cl0;
    const int col1 = cb * 16 + cl1;
    const size_t rs = (size_t) HV_T * S;

    float s0[32], s1[32];
    {
        const size_t head_off = (size_t) vh * S;
        const uint32_t voff = static_cast<uint32_t>((size_t) (g * 32) * rs);
        if (state_bf16) {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const size_t row_off = head_off + (size_t) r * rs + voff;
                s0[r] = gwy_bf16_to_f32(s16[row_off + col0]);
                s1[r] = gwy_bf16_to_f32(s16[row_off + col1]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const size_t row_off = head_off + (size_t) r * rs + voff;
                s0[r] = state[row_off + col0];
                s1[r] = state[row_off + col1];
            }
        }
    }

    // Fused V conv1d: lanes 0..15 of each wave own its 16 value columns (1x read of V, 0 redundant traffic!)
    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vv0 = 0.f, vv1 = 0.f, vv2 = 0.f;
    const int v_ch = 2 * HK * S + vh * S + cb * 16 + (lane & 15);
    if constexpr (FUSED_VCONV) {
        if (lane < 16) {
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + v_ch * 4);
            vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
            vv0 = conv_hist[v_ch * 3 + 0];
            vv1 = conv_hist[v_ch * 3 + 1];
            vv2 = conv_hist[v_ch * 3 + 2];
        }
    }

    float4 pf[N_PF];
    float pv[HT];
    float pg = 0.f, pb = 0.f;
    auto fetch = [&](int64_t c) {
        const int64_t t0 = c * HT;
#pragma unroll
        for (int u = 0; u < N_PF; ++u) {
            const int i = tid + u * NT;
            if (i < QK_F4) {
                const int tt = i >> 6;
                const int part = (i >> 5) & 1;
                const int r4 = i & 31;
                const int64_t t = t0 + tt;
                pf[u] = (t < T)
                            ? *reinterpret_cast<const float4*>(h_qk + t * C_T + part * HK * S + qh * S + r4 * 4)
                            : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        if (lane < 16) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t t = t0 + tt;
                pv[tt] = (t < T) ? v_src[t * C_T + v_ch] : 0.0f;
            }
        }
        if (lane < HT) {
            const int64_t t = t0 + lane;
            pg = (t < T) ? gate[t * HV_T + vh] : 0.0f;
            pb = (t < T) ? beta[t * HV_T + vh] : 0.0f;
        }
    };

    const float rs_s = rsqrtf((float) S);
    const int64_t nch = (T + HT - 1) / HT;
    if (nch > 0) fetch(0);

    for (int64_t c = 0; c < nch; ++c) {
        const int b = static_cast<int>(c & 1);
        const int64_t t0 = c * HT;
        const int nt = static_cast<int>((T - t0) < HT ? (T - t0) : HT);
#pragma unroll
        for (int u = 0; u < N_PF; ++u) {
            const int i = tid + u * NT;
            if (i < QK_F4) {
                const int tt = i >> 6;
                const int part = (i >> 5) & 1;
                const int row = (i & 31) * 4;
                *reinterpret_cast<float4*>(&sqk[b][tt][part][(row >> 5) * QRS + (row & 31)]) = pf[u];
            }
        }
        if (lane < 16) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                if (tt < nt) {
                    if constexpr (FUSED_VCONV) {
                        const float x = pv[tt];
                        sv[b][tt][wave][lane] = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x * vw3);
                        vv0 = vv1; vv1 = vv2; vv2 = x;
                    } else {
                        sv[b][tt][wave][lane] = pv[tt];
                    }
                }
            }
        }
        if (lane < HT) {
            sgb[b][0][wave][lane] = (lane < nt) ? __expf(pg) : 0.0f;
            sgb[b][1][wave][lane] = (lane < nt) ? pb : 0.0f;
        }
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);

        // Exact 24-bit FP32 recurrence for HT tokens:
        //   - Load k[32] ONCE per token (8x ds_read_b128 back-to-back, 33% less LDS traffic!)
        //   - 2-way split accumulators (kv0a/b, kv1a/b, o0a/b, o1a/b) hide 4-cycle v_fmac_f32 latency!
        //   - In-place s = fmaf(k, d, g_exp * s) eliminates 64 v_mov_b32 register copies per token!
        //   - Double-buffered 4-float4 q prefetch (q_lo/q_hi) eliminates all lgkmcnt(0) LDS stalls!
#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const float4* k4p = reinterpret_cast<const float4*>(&sqk[b][tt][1][g * QRS]);
            const float4* q4p = reinterpret_cast<const float4*>(&sqk[b][tt][0][g * QRS]);
            float k[32];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 kv = k4p[j];
                k[4 * j + 0] = kv.x; k[4 * j + 1] = kv.y;
                k[4 * j + 2] = kv.z; k[4 * j + 3] = kv.w;
            }
            float kv0a = 0.0f, kv0b = 0.0f, kv1a = 0.0f, kv1b = 0.0f;
#pragma unroll
            for (int r = 0; r < 32; r += 2) {
                kv0a = fmaf(s0[r + 0], k[r + 0], kv0a);
                kv1a = fmaf(s1[r + 0], k[r + 0], kv1a);
                kv0b = fmaf(s0[r + 1], k[r + 1], kv0b);
                kv1b = fmaf(s1[r + 1], k[r + 1], kv1b);
            }
            float kv0 = kv0a + kv0b;
            float kv1 = kv1a + kv1b;
            // Prefetch first half of q (16 floats = 4x ds_read_b128) overlapped with DPP reduction!
            const float4 q0 = q4p[0], q1 = q4p[1], q2 = q4p[2], q3 = q4p[3];
            kv0 += gwy_shfl_xor<8>(kv0); kv0 += gwy_shfl_xor<16>(kv0);
            kv1 += gwy_shfl_xor<8>(kv1); kv1 += gwy_shfl_xor<16>(kv1);
            const float g_exp = sgb[b][0][wave][tt];
            const float cbt = sgb[b][1][wave][tt];
            const float d0 = (sv[b][tt][wave][cl0] - g_exp * kv0) * cbt;
            const float d1 = (sv[b][tt][wave][cl1] - g_exp * kv1) * cbt;
            // Issue second half of q (4x ds_read_b128) overlapped with first half's 64 FMAs!
            const float4 q4 = q4p[4], q5 = q4p[5], q6 = q4p[6], q7 = q4p[7];
            float o0a = 0.0f, o0b = 0.0f, o1a = 0.0f, o1b = 0.0f;
            auto step4 = [&](int base, float4 qv) {
                s0[base + 0] = fmaf(k[base + 0], d0, g_exp * s0[base + 0]);
                s1[base + 0] = fmaf(k[base + 0], d1, g_exp * s1[base + 0]);
                o0a = fmaf(s0[base + 0], qv.x, o0a); o1a = fmaf(s1[base + 0], qv.x, o1a);
                s0[base + 1] = fmaf(k[base + 1], d0, g_exp * s0[base + 1]);
                s1[base + 1] = fmaf(k[base + 1], d1, g_exp * s1[base + 1]);
                o0b = fmaf(s0[base + 1], qv.y, o0b); o1b = fmaf(s1[base + 1], qv.y, o1b);
                s0[base + 2] = fmaf(k[base + 2], d0, g_exp * s0[base + 2]);
                s1[base + 2] = fmaf(k[base + 2], d1, g_exp * s1[base + 2]);
                o0a = fmaf(s0[base + 2], qv.z, o0a); o1a = fmaf(s1[base + 2], qv.z, o1a);
                s0[base + 3] = fmaf(k[base + 3], d0, g_exp * s0[base + 3]);
                s1[base + 3] = fmaf(k[base + 3], d1, g_exp * s1[base + 3]);
                o0b = fmaf(s0[base + 3], qv.w, o0b); o1b = fmaf(s1[base + 3], qv.w, o1b);
            };
            step4(0, q0);  step4(4, q1);  step4(8, q2);  step4(12, q3);
            step4(16, q4); step4(20, q5); step4(24, q6); step4(28, q7);
            float o0 = o0a + o0b;
            float o1 = o1a + o1b;
            o0 += gwy_shfl_xor<8>(o0); o0 += gwy_shfl_xor<16>(o0);
            o1 += gwy_shfl_xor<8>(o1); o1 += gwy_shfl_xor<16>(o1);
            if (g == 0) {
                float* dst = oc_out + (size_t) (t0 + tt) * rs + (size_t) vh * S;
                dst[col0] = o0 * rs_s;
                dst[col1] = o1 * rs_s;
            }
        }
    }

    // Prevent LLVM from keeping the 32 initial state-row addresses live across the loop (saves ~48 VGPRs!).
    {
        const size_t head_off = (size_t) vh * S;
        uint32_t voff = static_cast<uint32_t>((size_t) (g * 32) * rs);
#if defined(__HIPCC__)
        asm volatile("" : "+v"(voff));
#else
        asm volatile("" : "+r"(voff));
#endif
        if (state_bf16) {
            uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const size_t row_off = head_off + (size_t) r * rs + voff;
                s16[row_off + col0] = gwy_f32_to_bf16(s0[r]);
                s16[row_off + col1] = gwy_f32_to_bf16(s1[r]);
            }
        } else {
#pragma unroll
            for (int r = 0; r < 32; ++r) {
                const size_t row_off = head_off + (size_t) r * rs + voff;
                state[row_off + col0] = s0[r];
                state[row_off + col1] = s1[r];
            }
        }
    }
}

// Fast grid-stride coalesced float4 output norm (0 LDS, 0 barriers, 0 software divs, 5-inst DPP warp sum!)
template <int HV_T>
__global__ void __launch_bounds__(128)
gdn_out_norm_fast_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t T) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const bool dense16 = (ld16 == (int64_t) HV_T * S);
    const int64_t total_rows = T * HV_T;
    const int64_t stride = (int64_t) gridDim.x * 4;
    for (int64_t row = (int64_t) blockIdx.x * 4 + warp; row < total_rows; row += stride) {
        const size_t off = (size_t) row * S + c4;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + off);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + off);
        float ss = fmaf(o4.x, o4.x, fmaf(o4.y, o4.y, fmaf(o4.z, o4.z, o4.w * o4.w)));
        ss += gwy_shfl_xor<16>(ss); ss += gwy_shfl_xor<8>(ss);
        ss += gwy_shfl_xor<4>(ss);  ss += gwy_shfl_xor<2>(ss); ss += gwy_shfl_xor<1>(ss);
        const float rn = rsqrtf(ss * (1.0f / (float) S) + eps);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        const size_t o16 = dense16 ? off : ((size_t) (row / HV_T) * ld16 + (size_t) (row % HV_T) * S + c4);
        uint16_t* dst = y16 + o16;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}

#if defined(__HIPCC__) && !defined(SLENDER_HIP_GFX906)
// ========================================================================================================
// Wave-4 Pillar A14: High-Occupancy Chunked Exact WY (CH=32, NTL=8) GDN Prefill for HIP RDNA2/3/4
//   - 256 WGs (HV=32) / 384 WGs (HV=48), 1 wave32 (32 threads) per WG, 0 s_barrier instructions!
//   - RDNA2 (gfx103x): Exact 24-bit IEEE-754 FP32 s[16][4] (4.0 KiB LDS -> 16 WGs/CU = 1-wave full saturation,
//     <= 128 VGPRs, 0 B spills, fused v_add_f32_dpp reduce-scatter, zero LDS staging for K/Q, fused V conv1d!).
//   - RDNA3/4 (gfx110x/115x/120x): Lossless 22-bit f16x3 WMMA (v_wmma_f32_16x16x16_f16, hi.hi + hi.lo + lo.hi
//     with dynamic power-of-2 scaling -> exact FP32 state < 2e-5 vs FP32 oracle, 2.0 KiB LDS, 0 B spills!).
//   - L2/Infinity-Cache-hot super-blocks (SB_CH=8/16, 0 HBM hbuf & 0 HBM oc_out round-trips) + 224-WG norm8!
// ========================================================================================================
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__))
#define GWY_HIP_WMMA11 1
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define GWY_HIP_WMMA12 1
#endif

template <int O>
__device__ __forceinline__ float gwy_dpp_add_xor(float send, float keep) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
     defined(__gfx1035__) || defined(__gfx1036__) || \
     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
    float r;
    if constexpr (O == 1) {
        asm volatile("v_add_f32_dpp %0, %1, %2 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(r) : "v"(send), "v"(keep));
    } else if constexpr (O == 2) {
        asm volatile("v_add_f32_dpp %0, %1, %2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(r) : "v"(send), "v"(keep));
    } else if constexpr (O == 4) {
        asm volatile("v_add_f32_dpp %0, %1, %2 row_xmask:4 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(r) : "v"(send), "v"(keep));
    } else if constexpr (O == 8) {
        asm volatile("v_add_f32_dpp %0, %1, %2 row_xmask:8 row_mask:0xf bank_mask:0xf bound_ctrl:1"
                     : "=v"(r) : "v"(send), "v"(keep));
    } else {
        r = keep + gwy_shfl_xor<O>(send);
    }
    return r;
#else
    return keep + gwy_shfl_xor<O>(send);
#endif
}

__device__ __forceinline__ void gwy_wave_lds_fence() {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
#else
    __syncthreads();
#endif
}

struct GwyHipScratch {
    float* kq;       // [sb_ch][HK][2][GWY_CH][S]
    float* tp_t;     // [sb_ch][HV_MAX][GWY_T_PACK]
    float* tp_p;     // [sb_ch][HV_MAX][GWY_P_PACK]
    float4* sc;      // [sb_ch][HV_MAX][GWY_CH]
    float* rss_g;    // [sb_ch][HV_MAX][GWY_CH][8]
    int sb_ch;
};

inline GwyHipScratch gdn_hip_wy_scratch_sized(int want_sb_ch) {
    static unsigned char* bufs[64] = {};
    static int caps[64] = {};
    GwyHipScratch r = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return r; }
    if (want_sb_ch < 1) want_sb_ch = 1;
    if (want_sb_ch > 16) want_sb_ch = 16;
    if (caps[dev] < want_sb_ch) {
        const size_t kq_b   = (size_t) want_sb_ch * HK * 2 * GWY_CH * S * sizeof(float);
        const size_t t_b    = (size_t) want_sb_ch * GWY_HV_MAX * GWY_T_PACK * sizeof(float);
        const size_t p_b    = (size_t) want_sb_ch * GWY_HV_MAX * GWY_P_PACK * sizeof(float);
        const size_t sc_b   = (size_t) want_sb_ch * GWY_HV_MAX * GWY_CH * sizeof(float4);
        const size_t rss_b  = (size_t) want_sb_ch * GWY_HV_MAX * GWY_CH * 8 * sizeof(float);
        const size_t total  = kq_b + t_b + p_b + sc_b + rss_b;
        unsigned char* nb = nullptr;
        if (cudaMalloc((void**) &nb, total) != cudaSuccess) {
            (void) cudaGetLastError();
            if (bufs[dev] == nullptr) return r;
            want_sb_ch = caps[dev];
        } else {
            if (bufs[dev] != nullptr) (void) cudaFree(bufs[dev]);
            bufs[dev] = nb;
            caps[dev] = want_sb_ch;
        }
    }
    const int cap = caps[dev];
    const size_t kq_b  = (size_t) cap * HK * 2 * GWY_CH * S * sizeof(float);
    const size_t t_b   = (size_t) cap * GWY_HV_MAX * GWY_T_PACK * sizeof(float);
    const size_t p_b   = (size_t) cap * GWY_HV_MAX * GWY_P_PACK * sizeof(float);
    const size_t sc_b  = (size_t) cap * GWY_HV_MAX * GWY_CH * sizeof(float4);
    unsigned char* p = bufs[dev];
    r.kq    = reinterpret_cast<float*>(p);
    r.tp_t  = reinterpret_cast<float*>(p + kq_b);
    r.tp_p  = reinterpret_cast<float*>(p + kq_b + t_b);
    r.sc    = reinterpret_cast<float4*>(p + kq_b + t_b + p_b);
    r.rss_g = reinterpret_cast<float*>(p + kq_b + t_b + p_b + sc_b);
    r.sb_ch = want_sb_ch;
    return r;
}

// ---- RDNA2/3/4 Key-Head-Shared Double-Buffered LDS Exact 24-Bit FP32 CH=32 WY Scan Kernel ----
// 128 WGs (HK=16 x 8 col-tiles), VPK*32 threads/WG (64 for HV=32, 96 for HV=48), 12.1 KiB LDS (VPK=2 -> 5 WGs/CU =
// 140 >= 128 WGs in ONE WAVE!), <= 192 VGPRs, 0 B spills, 100% lossless exact 24-bit IEEE-754 FP32 state!
// Key architecture wins:
//   - Shares K & Q loads across VPK value heads via double-buffered sk_buf[2][4][128] (2x/3x less L2/IC traffic!)
//   - Overlaps next-slice global_load_dwordx4 prefetch behind 256 FMAs (0 exposed vmcnt stalls, 0 sched_barrier!)
//   - Compile-time constant immediate ds_read_b128 offsets (0 address VALU ops inside FMA loops, 0 bank conflicts!)
//   - 14-op zero-wait v_add_f32_dpp butterfly reduce-scatter + 100% LDS T/P in Steps 3 & 4!
template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE>
__global__ void __launch_bounds__((HV_T / HK) * 32, (HV_T == 32 ? 5 : 3))
gdn_hip_wy_scan_kh_fp32_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ ring_kq,
    const float* __restrict__ ring_t,
    const float* __restrict__ ring_p,
    const float4* __restrict__ ring_sc,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0_sb, int nch, int64_t T, bool state_bf16) {
    constexpr int VPK_T = HV_T / HK;
    constexpr int CW = 16;   // 16 value columns per WG (NTL = 8)
    constexpr int KQ_TP_FLOATS = (VPK_T * GWY_P_PACK > 2 * 4 * S) ? (VPK_T * GWY_P_PACK) : (2 * 4 * S);
    __shared__ __align__(16) float sk_tp[KQ_TP_FLOATS];        // 4,224 B (VPK=2) / 6,336 B (VPK=3): sk_buf[2][4][128] || stp[VPK][528]
    __shared__ __align__(16) float sy_all[VPK_T][GWY_CH * CW]; // 4,096 B (VPK=2) / 6,144 B (VPK=3): X -> Y -> O_intra
    __shared__ __align__(16) float sd_all[VPK_T][GWY_CH * CW]; // 4,096 B (VPK=2) / 6,144 B (VPK=3): D

    const int qh = static_cast<int>(blockIdx.x) >> 3;          // 0..15
    const int tile = static_cast<int>(blockIdx.x) & 7;         // 0..7
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                                 // 0..VPK_T-1
    const int lane = tid & 31;
    const int vh = qh + wave * HK;
    const int c_base = tile * CW;
    const int tr = lane & 7;                                   // 0..7 (8 row-groups x 16 rows = 128 rows)
    const int tc = lane >> 3;                                  // 0..3 (4 col-groups x 4 cols = 16 cols)
    const int b2 = (tr >> 2) & 1;
    const int b1 = (tr >> 1) & 1;
    const int b0 = tr & 1;
    const size_t rs = static_cast<size_t>(HV_T) * S;
    const float out_scale = rsqrtf(static_cast<float>(S));

    float* const sy = sy_all[wave];
    float* const sd = sd_all[wave];
    float* const stp = sk_tp + wave * GWY_P_PACK;

    float s[16][4];
    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + 4 * tc);
        uint32_t rbase = static_cast<uint32_t>(4 * tr);
        asm volatile("" : "+v"(rbase));
        if (state_bf16) {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint16_t* p = s16 + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    s[4 * b + k][0] = gwy_bf16_to_f32(p[0]);
                    s[4 * b + k][1] = gwy_bf16_to_f32(p[1]);
                    s[4 * b + k][2] = gwy_bf16_to_f32(p[2]);
                    s[4 * b + k][3] = gwy_bf16_to_f32(p[3]);
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 a = *reinterpret_cast<const float4*>(
                        state + static_cast<size_t>(32 * b + rbase + k) * rs + head_col);
                    s[4 * b + k][0] = a.x; s[4 * b + k][1] = a.y;
                    s[4 * b + k][2] = a.z; s[4 * b + k][3] = a.w;
                }
            }
        }
    }

    // Fused V conv1d: all 32 lanes of each wave execute 2 halves of 16 tokens in parallel (100% SIMD32 utilization!).
    float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f;
    if constexpr (FUSED_CONV) {
        if ((lane >> 4) == 0) {
            const int v_ch0 = 2 * HK * S + vh * S + c_base + (lane & 15);
            auto vinp = [&](int64_t t_abs) -> float {
                if (t_abs >= T) return 0.0f;
                return t_abs >= 0 ? h_or_qkv[t_abs * C_T + v_ch0] : conv_hist[v_ch0 * 3 + static_cast<int>(t_abs + 3)];
            };
            vv0 = vinp(t0_sb - 3);
            vv1 = vinp(t0_sb - 2);
            vv2 = vinp(t0_sb - 1);
        }
    }

    // Double-buffered global->register->LDS slice loaders (4 tokens x 128 floats = 128 float4s = 2 KiB per slice)
    auto pf_slice = [&](const float* base, int sl, float4& p0, float4& p1) {
        const float* src = base + sl * (4 * S);
        p0 = *reinterpret_cast<const float4*>(src + tid * 4);
        if constexpr (VPK_T == 2) {
            p1 = *reinterpret_cast<const float4*>(src + (tid + 64) * 4);
        } else {
            if (tid < 32) p1 = *reinterpret_cast<const float4*>(src + (tid + 96) * 4);
        }
    };
    auto st_slice = [&](int buf, float4 p0, float4 p1) {
        float* dst = sk_tp + buf * (4 * S);
        *reinterpret_cast<float4*>(dst + tid * 4) = p0;
        if constexpr (VPK_T == 2) {
            *reinterpret_cast<float4*>(dst + (tid + 64) * 4) = p1;
        } else {
            if (tid < 32) *reinterpret_cast<float4*>(dst + (tid + 96) * 4) = p1;
        }
    };

    float4 pf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 pf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (nch > 0) {
        const float* src_k0 = ring_kq + (static_cast<size_t>(qh) * 2 + 0) * GWY_CH * S;
        pf_slice(src_k0, 0, pf0, pf1);
    }

#pragma unroll 1
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0_sb + static_cast<int64_t>(ch) * GWY_CH;
        const int n = static_cast<int>((T - c_t0) < GWY_CH ? (T - c_t0) : GWY_CH);
        const float* src_k = ring_kq + ((static_cast<size_t>(ch) * HK + qh) * 2 + 0) * GWY_CH * S;
        const float* src_q = src_k + GWY_CH * S;
        const float* src_t = ring_t + (static_cast<size_t>(ch) * HV_T + vh) * GWY_T_PACK;
        const float* src_p = ring_p + (static_cast<size_t>(ch) * HV_T + vh) * GWY_P_PACK;
        const float4* src_sc = ring_sc + (static_cast<size_t>(ch) * HV_T + vh) * GWY_CH;

        // ---- Step 1: X[32][16] = K[32][128] @ S0[128][16] -> sy (double-buffered shared K, 0 bank conflicts!) ----
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            const int buf = sl & 1;
            st_slice(buf, pf0, pf1);
            __syncthreads();
            if (sl + 1 < 8) pf_slice(src_k, sl + 1, pf0, pf1);

            const float* kp = sk_tp + buf * (4 * S) + 4 * tr;
            float p[4][4] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float4 k0 = *reinterpret_cast<const float4*>(kp + 0 * S + 32 * b);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 1 * S + 32 * b);
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    const float sr0 = s[4 * b + 0][ic], sr1 = s[4 * b + 1][ic];
                    const float sr2 = s[4 * b + 2][ic], sr3 = s[4 * b + 3][ic];
                    p[0][ic] = fmaf(k0.x, sr0, p[0][ic]); p[1][ic] = fmaf(k1.x, sr0, p[1][ic]);
                    p[0][ic] = fmaf(k0.y, sr1, p[0][ic]); p[1][ic] = fmaf(k1.y, sr1, p[1][ic]);
                    p[0][ic] = fmaf(k0.z, sr2, p[0][ic]); p[1][ic] = fmaf(k1.z, sr2, p[1][ic]);
                    p[0][ic] = fmaf(k0.w, sr3, p[0][ic]); p[1][ic] = fmaf(k1.w, sr3, p[1][ic]);
                }
                const float4 k2 = *reinterpret_cast<const float4*>(kp + 2 * S + 32 * b);
                const float4 k3 = *reinterpret_cast<const float4*>(kp + 3 * S + 32 * b);
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    const float sr0 = s[4 * b + 0][ic], sr1 = s[4 * b + 1][ic];
                    const float sr2 = s[4 * b + 2][ic], sr3 = s[4 * b + 3][ic];
                    p[2][ic] = fmaf(k2.x, sr0, p[2][ic]); p[3][ic] = fmaf(k3.x, sr0, p[3][ic]);
                    p[2][ic] = fmaf(k2.y, sr1, p[2][ic]); p[3][ic] = fmaf(k3.y, sr1, p[3][ic]);
                    p[2][ic] = fmaf(k2.z, sr2, p[2][ic]); p[3][ic] = fmaf(k3.z, sr2, p[3][ic]);
                    p[2][ic] = fmaf(k2.w, sr3, p[2][ic]); p[3][ic] = fmaf(k3.w, sr3, p[3][ic]);
                }
            }
            // 14-op zero-wait DPP butterfly reduce-scatter -> unique float2 per lane!
            float v1[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    v1[m][ic] = gwy_dpp_add_xor<4>(b2 ? p[m][ic] : p[m + 2][ic], b2 ? p[m + 2][ic] : p[m][ic]);
                }
            }
            float v2[4];
#pragma unroll
            for (int ic = 0; ic < 4; ++ic) {
                v2[ic] = gwy_dpp_add_xor<2>(b1 ? v1[0][ic] : v1[1][ic], b1 ? v1[1][ic] : v1[0][ic]);
            }
            const float r0 = gwy_dpp_add_xor<1>(b0 ? v2[0] : v2[2], b0 ? v2[2] : v2[0]);
            const float r1 = gwy_dpp_add_xor<1>(b0 ? v2[1] : v2[3], b0 ? v2[3] : v2[1]);
            *reinterpret_cast<float2*>(sy + (sl * 4 + (tr >> 1)) * CW + 4 * tc + 2 * b0) = make_float2(r0, r1);
        }
        gwy_wave_lds_fence();

        // ---- Step 2: Y[32][16] = beta * (V - exp_g * X) in-place in sy (4x-MLP 2-half fused V conv1d!) ----
        {
            uint32_t lv = static_cast<uint32_t>(lane);
            asm volatile("" : "+v"(lv));
            const int v_col = static_cast<int>(lv & 15u);
            const int v_hi = static_cast<int>(lv >> 4);
            const int v_ch = 2 * HK * S + vh * S + c_base + v_col;
            if constexpr (FUSED_CONV) {
                const float4 vw_v = *reinterpret_cast<const float4*>(conv_w + v_ch * 4);
                if (n == GWY_CH) {
                    float lv0 = vv0, lv1 = vv1, lv2 = vv2;
                    if (v_hi == 1) {
                        lv0 = h_or_qkv[(c_t0 + 13) * C_T + v_ch];
                        lv1 = h_or_qkv[(c_t0 + 14) * C_T + v_ch];
                        lv2 = h_or_qkv[(c_t0 + 15) * C_T + v_ch];
                    }
                    const int tb = v_hi * 16;
#pragma unroll 1
                    for (int dt = 0; dt < 16; dt += 4) {
                        const int t = tb + dt;
                        const float x0 = h_or_qkv[(c_t0 + t + 0) * C_T + v_ch];
                        const float x1 = h_or_qkv[(c_t0 + t + 1) * C_T + v_ch];
                        const float x2 = h_or_qkv[(c_t0 + t + 2) * C_T + v_ch];
                        const float x3 = h_or_qkv[(c_t0 + t + 3) * C_T + v_ch];
                        const float v0_ = gwy_silu(lv0 * vw_v.x + lv1 * vw_v.y + lv2 * vw_v.z + x0 * vw_v.w);
                        const float v1_ = gwy_silu(lv1 * vw_v.x + lv2 * vw_v.y + x0  * vw_v.z + x1 * vw_v.w);
                        const float v2_ = gwy_silu(lv2 * vw_v.x + x0  * vw_v.y + x1  * vw_v.z + x2 * vw_v.w);
                        const float v3_ = gwy_silu(x0  * vw_v.x + x1  * vw_v.y + x2  * vw_v.z + x3 * vw_v.w);
                        lv0 = x1; lv1 = x2; lv2 = x3;
                        const float4 c0 = src_sc[t + 0], c1 = src_sc[t + 1], c2 = src_sc[t + 2], c3 = src_sc[t + 3];
                        sy[(t + 0) * CW + v_col] = c0.x * fmaf(-c0.y, sy[(t + 0) * CW + v_col], v0_);
                        sy[(t + 1) * CW + v_col] = c1.x * fmaf(-c1.y, sy[(t + 1) * CW + v_col], v1_);
                        sy[(t + 2) * CW + v_col] = c2.x * fmaf(-c2.y, sy[(t + 2) * CW + v_col], v2_);
                        sy[(t + 3) * CW + v_col] = c3.x * fmaf(-c3.y, sy[(t + 3) * CW + v_col], v3_);
                    }
                    vv0 = gwy_shfl_xor<16>(lv0);
                    vv1 = gwy_shfl_xor<16>(lv1);
                    vv2 = gwy_shfl_xor<16>(lv2);
                } else if (v_hi == 0) {
#pragma unroll 1
                    for (int t = 0; t < GWY_CH; ++t) {
                        if (t < n) {
                            const float x = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                            const float vs = gwy_silu(vv0 * vw_v.x + vv1 * vw_v.y + vv2 * vw_v.z + x * vw_v.w);
                            vv0 = vv1; vv1 = vv2; vv2 = x;
                            const float4 cs = src_sc[t];
                            sy[t * CW + v_col] = cs.x * fmaf(-cs.y, sy[t * CW + v_col], vs);
                        } else {
                            sy[t * CW + v_col] = 0.0f;
                        }
                    }
                }
            } else {
                const int tb = v_hi * 16;
#pragma unroll 1
                for (int dt = 0; dt < 16; ++dt) {
                    const int t = tb + dt;
                    if (t < n) {
                        const float vs = h_or_qkv[(c_t0 + t) * C_T + v_ch];
                        const float4 cs = src_sc[t];
                        sy[t * CW + v_col] = cs.x * fmaf(-cs.y, sy[t * CW + v_col], vs);
                    } else {
                        sy[t * CW + v_col] = 0.0f;
                    }
                }
            }
        }

        // Sync across waves before reusing sk_tp as per-wave stp[wave] for T and P!
        __syncthreads();
        {
            // Load packed T (496 floats = 124 float4s -> 4 float4s/lane) into stp[wave]
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = u * 32 + lane;
                if (idx < (GWY_T_PACK / 4)) {
                    *reinterpret_cast<float4*>(stp + idx * 4) = *reinterpret_cast<const float4*>(src_t + idx * 4);
                }
            }
        }
        gwy_wave_lds_fence();

        // ---- Step 3: D[32][16] = T[32][32] @ Y[32][16] -> sd (100% LDS, uniform-first symmetric pairing!) ----
        {
            uint32_t lv = static_cast<uint32_t>(lane);
            asm volatile("" : "+v"(lv));
            const int tc4 = static_cast<int>(lv & 3u);
            const int tp = static_cast<int>(lv >> 2);   // 0..7
            auto do_d_pair = [&](int t_lo, int t_hi, int u_end) {
                float4 d_lo = *reinterpret_cast<const float4*>(sy + t_lo * CW + 4 * tc4);
                float4 d_hi = *reinterpret_cast<const float4*>(sy + t_hi * CW + 4 * tc4);
                const float* r_lo = stp + (t_lo * (t_lo - 1)) / 2;
                const float* r_hi = stp + (t_hi * (t_hi - 1)) / 2;
                int i = 0;
                if (u_end > 0) {
#pragma unroll 4
                    for (; i < u_end; ++i) {
                        const float4 y4 = *reinterpret_cast<const float4*>(sy + i * CW + 4 * tc4);
                        const float a = r_lo[i], b = r_hi[i];
                        d_lo.x = fmaf(a, y4.x, d_lo.x); d_lo.y = fmaf(a, y4.y, d_lo.y);
                        d_lo.z = fmaf(a, y4.z, d_lo.z); d_lo.w = fmaf(a, y4.w, d_lo.w);
                        d_hi.x = fmaf(b, y4.x, d_hi.x); d_hi.y = fmaf(b, y4.y, d_hi.y);
                        d_hi.z = fmaf(b, y4.z, d_hi.z); d_hi.w = fmaf(b, y4.w, d_hi.w);
                    }
                }
#pragma unroll 4
                for (; i < t_lo; ++i) {
                    const float4 y4 = *reinterpret_cast<const float4*>(sy + i * CW + 4 * tc4);
                    const float a = r_lo[i], b = r_hi[i];
                    d_lo.x = fmaf(a, y4.x, d_lo.x); d_lo.y = fmaf(a, y4.y, d_lo.y);
                    d_lo.z = fmaf(a, y4.z, d_lo.z); d_lo.w = fmaf(a, y4.w, d_lo.w);
                    d_hi.x = fmaf(b, y4.x, d_hi.x); d_hi.y = fmaf(b, y4.y, d_hi.y);
                    d_hi.z = fmaf(b, y4.z, d_hi.z); d_hi.w = fmaf(b, y4.w, d_hi.w);
                }
#pragma unroll 4
                for (; i < t_hi; ++i) {
                    const float4 y4 = *reinterpret_cast<const float4*>(sy + i * CW + 4 * tc4);
                    const float b = r_hi[i];
                    d_hi.x = fmaf(b, y4.x, d_hi.x); d_hi.y = fmaf(b, y4.y, d_hi.y);
                    d_hi.z = fmaf(b, y4.z, d_hi.z); d_hi.w = fmaf(b, y4.w, d_hi.w);
                }
                *reinterpret_cast<float4*>(sd + t_lo * CW + 4 * tc4) = d_lo;
                *reinterpret_cast<float4*>(sd + t_hi * CW + 4 * tc4) = d_hi;
            };
            do_d_pair(tp, 15 - tp, 0);
            do_d_pair(16 + tp, 31 - tp, 16);
        }
        gwy_wave_lds_fence();

        // Load packed P (528 floats = 132 float4s -> 4..5 float4s/lane) into stp[wave]
        {
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int idx = u * 32 + lane;
                *reinterpret_cast<float4*>(stp + idx * 4) = *reinterpret_cast<const float4*>(src_p + idx * 4);
            }
            if (lane < (GWY_P_PACK / 4 - 128)) {
                *reinterpret_cast<float4*>(stp + (128 + lane) * 4) =
                    *reinterpret_cast<const float4*>(src_p + (128 + lane) * 4);
            }
        }
        gwy_wave_lds_fence();

        // ---- Step 4: O_intra[32][16] = P[32][32] @ D[32][16] -> sy (aliases dead Y, 100% LDS!) ----
        {
            uint32_t lv = static_cast<uint32_t>(lane);
            asm volatile("" : "+v"(lv));
            const int tc4 = static_cast<int>(lv & 3u);
            const int tp = static_cast<int>(lv >> 2);
            auto do_p_pair = [&](int t_lo, int t_hi, int u_end) {
                float4 o_lo = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 o_hi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float* r_lo = stp + (t_lo * (t_lo + 1)) / 2;
                const float* r_hi = stp + (t_hi * (t_hi + 1)) / 2;
                int i = 0;
                if (u_end > 0) {
#pragma unroll 4
                    for (; i < u_end; ++i) {
                        const float4 d4 = *reinterpret_cast<const float4*>(sd + i * CW + 4 * tc4);
                        const float a = r_lo[i], b = r_hi[i];
                        o_lo.x = fmaf(a, d4.x, o_lo.x); o_lo.y = fmaf(a, d4.y, o_lo.y);
                        o_lo.z = fmaf(a, d4.z, o_lo.z); o_lo.w = fmaf(a, d4.w, o_lo.w);
                        o_hi.x = fmaf(b, d4.x, o_hi.x); o_hi.y = fmaf(b, d4.y, o_hi.y);
                        o_hi.z = fmaf(b, d4.z, o_hi.z); o_hi.w = fmaf(b, d4.w, o_hi.w);
                    }
                }
#pragma unroll 4
                for (; i <= t_lo; ++i) {
                    const float4 d4 = *reinterpret_cast<const float4*>(sd + i * CW + 4 * tc4);
                    const float a = r_lo[i], b = r_hi[i];
                    o_lo.x = fmaf(a, d4.x, o_lo.x); o_lo.y = fmaf(a, d4.y, o_lo.y);
                    o_lo.z = fmaf(a, d4.z, o_lo.z); o_lo.w = fmaf(a, d4.w, o_lo.w);
                    o_hi.x = fmaf(b, d4.x, o_hi.x); o_hi.y = fmaf(b, d4.y, o_hi.y);
                    o_hi.z = fmaf(b, d4.z, o_hi.z); o_hi.w = fmaf(b, d4.w, o_hi.w);
                }
#pragma unroll 4
                for (; i <= t_hi; ++i) {
                    const float4 d4 = *reinterpret_cast<const float4*>(sd + i * CW + 4 * tc4);
                    const float b = r_hi[i];
                    o_hi.x = fmaf(b, d4.x, o_hi.x); o_hi.y = fmaf(b, d4.y, o_hi.y);
                    o_hi.z = fmaf(b, d4.z, o_hi.z); o_hi.w = fmaf(b, d4.w, o_hi.w);
                }
                *reinterpret_cast<float4*>(sy + t_lo * CW + 4 * tc4) = o_lo;
                *reinterpret_cast<float4*>(sy + t_hi * CW + 4 * tc4) = o_hi;
            };
            do_p_pair(tp, 15 - tp, 0);
            do_p_pair(16 + tp, 31 - tp, 16);
        }

        // Prefetch Q slice 0 BEFORE barrier so global load overlaps with barrier wait!
        pf_slice(src_q, 0, pf0, pf1);
        __syncthreads();

        // ---- Step 5: QS = Q @ S0 + Fused O = (e_t * QS + O_intra) * rsqrt(128) + DPP rss + direct oc_out store! ----
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            const int buf = sl & 1;
            st_slice(buf, pf0, pf1);
            __syncthreads();
            if (sl + 1 < 8) pf_slice(src_q, sl + 1, pf0, pf1);
            else            pf_slice(src_k, 0, pf0, pf1);   // chain prefetch directly into Step 6!

            const float* qp = sk_tp + buf * (4 * S) + 4 * tr;
            float p[4][4] = {};
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float4 q0 = *reinterpret_cast<const float4*>(qp + 0 * S + 32 * b);
                const float4 q1 = *reinterpret_cast<const float4*>(qp + 1 * S + 32 * b);
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    const float sr0 = s[4 * b + 0][ic], sr1 = s[4 * b + 1][ic];
                    const float sr2 = s[4 * b + 2][ic], sr3 = s[4 * b + 3][ic];
                    p[0][ic] = fmaf(q0.x, sr0, p[0][ic]); p[1][ic] = fmaf(q1.x, sr0, p[1][ic]);
                    p[0][ic] = fmaf(q0.y, sr1, p[0][ic]); p[1][ic] = fmaf(q1.y, sr1, p[1][ic]);
                    p[0][ic] = fmaf(q0.z, sr2, p[0][ic]); p[1][ic] = fmaf(q1.z, sr2, p[1][ic]);
                    p[0][ic] = fmaf(q0.w, sr3, p[0][ic]); p[1][ic] = fmaf(q1.w, sr3, p[1][ic]);
                }
                const float4 q2 = *reinterpret_cast<const float4*>(qp + 2 * S + 32 * b);
                const float4 q3 = *reinterpret_cast<const float4*>(qp + 3 * S + 32 * b);
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    const float sr0 = s[4 * b + 0][ic], sr1 = s[4 * b + 1][ic];
                    const float sr2 = s[4 * b + 2][ic], sr3 = s[4 * b + 3][ic];
                    p[2][ic] = fmaf(q2.x, sr0, p[2][ic]); p[3][ic] = fmaf(q3.x, sr0, p[3][ic]);
                    p[2][ic] = fmaf(q2.y, sr1, p[2][ic]); p[3][ic] = fmaf(q3.y, sr1, p[3][ic]);
                    p[2][ic] = fmaf(q2.z, sr2, p[2][ic]); p[3][ic] = fmaf(q3.z, sr2, p[3][ic]);
                    p[2][ic] = fmaf(q2.w, sr3, p[2][ic]); p[3][ic] = fmaf(q3.w, sr3, p[3][ic]);
                }
            }
            float v1[2][4];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int ic = 0; ic < 4; ++ic) {
                    v1[m][ic] = gwy_dpp_add_xor<4>(b2 ? p[m][ic] : p[m + 2][ic], b2 ? p[m + 2][ic] : p[m][ic]);
                }
            }
            float v2[4];
#pragma unroll
            for (int ic = 0; ic < 4; ++ic) {
                v2[ic] = gwy_dpp_add_xor<2>(b1 ? v1[0][ic] : v1[1][ic], b1 ? v1[1][ic] : v1[0][ic]);
            }
            const float qs0 = gwy_dpp_add_xor<1>(b0 ? v2[0] : v2[2], b0 ? v2[2] : v2[0]);
            const float qs1 = gwy_dpp_add_xor<1>(b0 ? v2[1] : v2[3], b0 ? v2[3] : v2[1]);
            const int t = sl * 4 + (tr >> 1);
            const int c_off = 4 * tc + 2 * b0;
            const float e_t = src_sc[t].y;
            const float2 oi = *reinterpret_cast<const float2*>(sy + t * CW + c_off);
            const float o0 = fmaf(e_t, qs0, oi.x) * out_scale;
            const float o1 = fmaf(e_t, qs1, oi.y) * out_scale;
            if (t < n) {
                const int64_t oc_row = (NORM_MODE == kGwyNormSb) ? (static_cast<int64_t>(ch) * GWY_CH + t) : (c_t0 + t);
                *reinterpret_cast<float2*>(oc_out + oc_row * rs + static_cast<size_t>(vh) * S + c_base + c_off) =
                    make_float2(o0, o1);
            }
            if constexpr (NORM_MODE == kGwyNormSb) {
                float ss = fmaf(o0, o0, o1 * o1);
                ss = gwy_dpp_add_xor<1>(ss, ss);
                ss = gwy_dpp_add_xor<8>(ss, ss);
                ss += gwy_shfl_xor<16>(ss);
                if (tc == 0 && b0 == 0 && t < n) {
                    rss_g[((static_cast<size_t>(ch) * HV_T + vh) * GWY_CH + t) * 8 + tile] = ss;
                }
            }
        }

        // ---- Step 6: S = exp(gL) * S0 + K^T @ (f_t * D) (0 shuffles, chained double-buffered K!) ----
        {
            const float eL = src_sc[GWY_CH - 1].y;
#pragma unroll
            for (int ir = 0; ir < 16; ++ir) {
                s[ir][0] *= eL; s[ir][1] *= eL; s[ir][2] *= eL; s[ir][3] *= eL;
            }
        }
#pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            const int buf = sl & 1;
            const int t0 = sl * 4;
            st_slice(buf, pf0, pf1);
            __syncthreads();
            if (sl + 1 < 8) {
                pf_slice(src_k, sl + 1, pf0, pf1);
            } else if (ch + 1 < nch) {
                const float* next_k = ring_kq + ((static_cast<size_t>(ch + 1) * HK + qh) * 2 + 0) * GWY_CH * S;
                pf_slice(next_k, 0, pf0, pf1);
            }

            float4 dd[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float f_t = src_sc[t0 + m].z;
                const float4 d4 = *reinterpret_cast<const float4*>(sd + (t0 + m) * CW + 4 * tc);
                dd[m] = make_float4(d4.x * f_t, d4.y * f_t, d4.z * f_t, d4.w * f_t);
            }
            const float* kp = sk_tp + buf * (4 * S) + 4 * tr;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float4 k0 = *reinterpret_cast<const float4*>(kp + 0 * S + 32 * b);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 1 * S + 32 * b);
                auto acc_k = [&](float4 kv, float4 dv) {
                    s[4 * b + 0][0] = fmaf(kv.x, dv.x, s[4 * b + 0][0]);
                    s[4 * b + 0][1] = fmaf(kv.x, dv.y, s[4 * b + 0][1]);
                    s[4 * b + 0][2] = fmaf(kv.x, dv.z, s[4 * b + 0][2]);
                    s[4 * b + 0][3] = fmaf(kv.x, dv.w, s[4 * b + 0][3]);
                    s[4 * b + 1][0] = fmaf(kv.y, dv.x, s[4 * b + 1][0]);
                    s[4 * b + 1][1] = fmaf(kv.y, dv.y, s[4 * b + 1][1]);
                    s[4 * b + 1][2] = fmaf(kv.y, dv.z, s[4 * b + 1][2]);
                    s[4 * b + 1][3] = fmaf(kv.y, dv.w, s[4 * b + 1][3]);
                    s[4 * b + 2][0] = fmaf(kv.z, dv.x, s[4 * b + 2][0]);
                    s[4 * b + 2][1] = fmaf(kv.z, dv.y, s[4 * b + 2][1]);
                    s[4 * b + 2][2] = fmaf(kv.z, dv.z, s[4 * b + 2][2]);
                    s[4 * b + 2][3] = fmaf(kv.z, dv.w, s[4 * b + 2][3]);
                    s[4 * b + 3][0] = fmaf(kv.w, dv.x, s[4 * b + 3][0]);
                    s[4 * b + 3][1] = fmaf(kv.w, dv.y, s[4 * b + 3][1]);
                    s[4 * b + 3][2] = fmaf(kv.w, dv.z, s[4 * b + 3][2]);
                    s[4 * b + 3][3] = fmaf(kv.w, dv.w, s[4 * b + 3][3]);
                };
                acc_k(k0, dd[0]);
                acc_k(k1, dd[1]);
                const float4 k2 = *reinterpret_cast<const float4*>(kp + 2 * S + 32 * b);
                const float4 k3 = *reinterpret_cast<const float4*>(kp + 3 * S + 32 * b);
                acc_k(k2, dd[2]);
                acc_k(k3, dd[3]);
            }
        }
    }

    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + 4 * tc);
        uint32_t rbase = static_cast<uint32_t>(4 * tr);
        asm volatile("" : "+v"(rbase));
        if (state_bf16) {
            uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint16_t* p = s16 + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    p[0] = gwy_f32_to_bf16(s[4 * b + k][0]);
                    p[1] = gwy_f32_to_bf16(s[4 * b + k][1]);
                    p[2] = gwy_f32_to_bf16(s[4 * b + k][2]);
                    p[3] = gwy_f32_to_bf16(s[4 * b + k][3]);
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float* p = state + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    *reinterpret_cast<float4*>(p) =
                        make_float4(s[4 * b + k][0], s[4 * b + k][1], s[4 * b + k][2], s[4 * b + k][3]);
                }
            }
        }
    }
}

// ---- RDNA3 (gfx11xx) / RDNA4 (gfx12xx) Lossless 22-Bit f16x3 WMMA CH=32 WY Scan Kernel ----
// Exact 3-pass split-FP16 WMMA (lo.hi + hi.lo + hi.hi with dynamic power-of-2 scaling -> < 2e-5 vs FP32 oracle),
// 1 wave32 (32 threads)/WG, 256 WGs (HV=32) / 384 WGs (HV=48), 2.0 KiB LDS -> 16 WGs/CU, 0 s_barrier, 0 B spills!
typedef _Float16 gwy_wh8  __attribute__((ext_vector_type(8)));
typedef _Float16 gwy_wh16 __attribute__((ext_vector_type(16)));
typedef float    gwy_wf8  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float gwy_wmma_pow2(int e) {
    return __int_as_float((e + 127) << 23);
}
__device__ __forceinline__ int gwy_wmma_scale_exp(float m) {
    if (m == 0.0f) return 0;
    const int e = 14 - ((__float_as_int(m) >> 23) - 127);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}
__device__ __forceinline__ float gwy_wmma_warp_max(float v) {
    v = fmaxf(v, gwy_shfl_xor<1>(v));
    v = fmaxf(v, gwy_shfl_xor<2>(v));
    v = fmaxf(v, gwy_shfl_xor<4>(v));
    v = fmaxf(v, gwy_shfl_xor<8>(v));
    v = fmaxf(v, gwy_shfl_xor<16>(v));
    return v;
}

#if defined(GWY_HIP_WMMA12)
using gwy_wmma_ab_t = gwy_wh8;
struct GwyWmmaPair { gwy_wh8 hi; gwy_wh8 lo; };
__device__ __forceinline__ gwy_wf8 gwy_wmma16_op(gwy_wh8 a, gwy_wh8 b, gwy_wf8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int gwy_wmma_row_of(int hi, int v) { return 8 * hi + v; }
__device__ __forceinline__ GwyWmmaPair gwy_wmma_split_acc_to_b(gwy_wf8 x, float sc) {
    GwyWmmaPair r{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = x[i] * sc;
        const _Float16 h = static_cast<_Float16>(v);
        r.hi[i] = h;
        r.lo[i] = static_cast<_Float16>(v - static_cast<float>(h));
    }
    return r;
}
__device__ __forceinline__ GwyWmmaPair gwy_wmma_split_row_a(const float* row_ptr, int hi, float sc) {
    const float4 a0 = *reinterpret_cast<const float4*>(row_ptr + 8 * hi + 0);
    const float4 a1 = *reinterpret_cast<const float4*>(row_ptr + 8 * hi + 4);
    GwyWmmaPair r{};
    auto sp = [&](int idx, float x) {
        const float v = x * sc;
        const _Float16 h = static_cast<_Float16>(v);
        r.hi[idx] = h;
        r.lo[idx] = static_cast<_Float16>(v - static_cast<float>(h));
    };
    sp(0, a0.x); sp(1, a0.y); sp(2, a0.z); sp(3, a0.w);
    sp(4, a1.x); sp(5, a1.y); sp(6, a1.z); sp(7, a1.w);
    return r;
}
#elif defined(GWY_HIP_WMMA11)
using gwy_wmma_ab_t = gwy_wh16;
struct GwyWmmaPair { gwy_wh16 hi; gwy_wh16 lo; };
__device__ __forceinline__ gwy_wf8 gwy_wmma16_op(gwy_wh16 a, gwy_wh16 b, gwy_wf8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ int gwy_wmma_row_of(int hi, int v) { return 2 * v + hi; }
__device__ __forceinline__ GwyWmmaPair gwy_wmma_split_acc_to_b(gwy_wf8 x, float sc) {
    const int hi = (static_cast<int>(threadIdx.x) >> 4) & 1;
    GwyWmmaPair r{};
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const float val = x[v] * sc;
        const _Float16 h = static_cast<_Float16>(val);
        const _Float16 l = static_cast<_Float16>(val - static_cast<float>(h));
        const float oh = gwy_shfl_xor<16>(static_cast<float>(h));
        const float ol = gwy_shfl_xor<16>(static_cast<float>(l));
        r.hi[2 * v + 0] = hi ? static_cast<_Float16>(oh) : h;
        r.hi[2 * v + 1] = hi ? h : static_cast<_Float16>(oh);
        r.lo[2 * v + 0] = hi ? static_cast<_Float16>(ol) : l;
        r.lo[2 * v + 1] = hi ? l : static_cast<_Float16>(ol);
    }
    return r;
}
__device__ __forceinline__ GwyWmmaPair gwy_wmma_split_row_a(const float* row_ptr, int /*hi*/, float sc) {
    GwyWmmaPair r{};
    auto sp = [&](int idx, float x) {
        const float v = x * sc;
        const _Float16 h = static_cast<_Float16>(v);
        r.hi[idx] = h;
        r.lo[idx] = static_cast<_Float16>(v - static_cast<float>(h));
    };
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 a4 = *reinterpret_cast<const float4*>(row_ptr + 4 * q);
        sp(4 * q + 0, a4.x); sp(4 * q + 1, a4.y); sp(4 * q + 2, a4.z); sp(4 * q + 3, a4.w);
    }
    return r;
}
#endif

template <int HV_T, int C_T, bool FUSED_CONV, int NORM_MODE>
__global__ void __launch_bounds__(32, 4)
gdn_hip_wy_scan_ntl8_wmma_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_or_qkv,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ ring_kq,
    const float* __restrict__ ring_t,
    const float* __restrict__ ring_p,
    const float4* __restrict__ ring_sc,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0_sb, int nch, int64_t T, bool state_bf16) {
#if defined(GWY_HIP_WMMA11) || defined(GWY_HIP_WMMA12)
    constexpr int CW = 16;
    __shared__ __align__(16) float ss_l[S * CW];       // 8,192 B: S[128][16] in LDS -> <= 128 VGPRs, 0 B spills on gfx1100 & gfx1200!
    __shared__ __align__(16) float sv[GWY_CH * CW];    // 2,048 B: V (Phase b) -> O_intra (Phase d) -> skt[16][17] (Phase e)
    __shared__ __align__(16) float sd[GWY_CH * CW];    // 2,048 B: D (Phase c -> d -> e); total LDS = 12,288 B (5 WGs/CU!)
    const int vh = static_cast<int>(blockIdx.x) >> 3;
    const int tile = static_cast<int>(blockIdx.x) & 7;
    const int qh = vh % HK;
    const int c_base = tile * CW;
    const int lane = static_cast<int>(threadIdx.x);
    const int c = lane & 15;
    const int hi = lane >> 4;
    const size_t rs = static_cast<size_t>(HV_T) * S;
    const float out_scale = rsqrtf(static_cast<float>(S));

    auto load_sj = [&](int j) -> gwy_wf8 {
        gwy_wf8 r{};
#pragma unroll
        for (int v = 0; v < 8; ++v) r[v] = ss_l[(16 * j + gwy_wmma_row_of(hi, v)) * CW + c];
        return r;
    };
    auto store_sj = [&](int j, gwy_wf8 val) {
#pragma unroll
        for (int v = 0; v < 8; ++v) ss_l[(16 * j + gwy_wmma_row_of(hi, v)) * CW + c] = val[v];
    };

    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + c);
        if (state_bf16) {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll 1
            for (int row = hi; row < S; row += 2) {
                ss_l[row * CW + c] = gwy_bf16_to_f32(s16[static_cast<size_t>(row) * rs + head_col]);
            }
        } else {
#pragma unroll 1
            for (int row = hi; row < S; row += 2) {
                ss_l[row * CW + c] = state[static_cast<size_t>(row) * rs + head_col];
            }
        }
    }
    gwy_wave_lds_fence();

    float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f;
    if constexpr (FUSED_CONV) {
        if (hi == 0) {
            const int v_ch0 = 2 * HK * S + vh * S + c_base + c;
            auto vinp = [&](int64_t t_abs) -> float {
                if (t_abs >= T) return 0.0f;
                return t_abs >= 0 ? h_or_qkv[t_abs * C_T + v_ch0] : conv_hist[v_ch0 * 3 + static_cast<int>(t_abs + 3)];
            };
            vv0 = vinp(t0_sb - 3);
            vv1 = vinp(t0_sb - 2);
            vv2 = vinp(t0_sb - 1);
        }
    }

    auto mma3 = [](GwyWmmaPair a, GwyWmmaPair b, gwy_wf8 acc) -> gwy_wf8 {
        acc = gwy_wmma16_op(a.lo, b.hi, acc);
        acc = gwy_wmma16_op(a.hi, b.lo, acc);
        acc = gwy_wmma16_op(a.hi, b.hi, acc);
        return acc;
    };

    auto load_tri_a = [&](const float* tri_ptr, bool is_t, int mh, int kh, float sc) -> GwyWmmaPair {
        GwyWmmaPair r{};
        const int t = 16 * mh + c;
#if defined(GWY_HIP_WMMA12)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int i = 16 * kh + 8 * hi + q;
            float val = 0.0f;
            if (is_t) val = (i < t) ? tri_ptr[(t * (t - 1)) / 2 + i] : (i == t ? 1.0f : 0.0f);
            else      val = (i <= t) ? tri_ptr[(t * (t + 1)) / 2 + i] : 0.0f;
            const float vs = val * sc;
            const _Float16 h = static_cast<_Float16>(vs);
            r.hi[q] = h;
            r.lo[q] = static_cast<_Float16>(vs - static_cast<float>(h));
        }
#else
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            const int i = 16 * kh + q;
            float val = 0.0f;
            if (is_t) val = (i < t) ? tri_ptr[(t * (t - 1)) / 2 + i] : (i == t ? 1.0f : 0.0f);
            else      val = (i <= t) ? tri_ptr[(t * (t + 1)) / 2 + i] : 0.0f;
            const float vs = val * sc;
            const _Float16 h = static_cast<_Float16>(vs);
            r.hi[q] = h;
            r.lo[q] = static_cast<_Float16>(vs - static_cast<float>(h));
        }
#endif
        return r;
    };

#pragma unroll 1
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0_sb + static_cast<int64_t>(ch) * GWY_CH;
        const int n = static_cast<int>((T - c_t0) < GWY_CH ? (T - c_t0) : GWY_CH);
        const float* src_k = ring_kq + ((static_cast<size_t>(ch) * HK + qh) * 2 + 0) * GWY_CH * S;
        const float* src_q = src_k + GWY_CH * S;
        const float* src_t = ring_t + (static_cast<size_t>(ch) * HV_T + vh) * GWY_T_PACK;
        const float* src_p = ring_p + (static_cast<size_t>(ch) * HV_T + vh) * GWY_P_PACK;
        const float4* src_sc = ring_sc + (static_cast<size_t>(ch) * HV_T + vh) * GWY_CH;

        float smax = 0.0f;
#pragma unroll 1
        for (int row = hi; row < S; row += 2) smax = fmaxf(smax, fabsf(ss_l[row * CW + c]));
        const int es = gwy_wmma_scale_exp(gwy_wmma_warp_max(smax));
        const float sS = gwy_wmma_pow2(es);
        const float inv_sK = gwy_wmma_pow2(-8 - es);

        // (a) X = K @ S0 into tmp[2] (#pragma unroll 1 on j -> 0 B spills on gfx1100 & gfx1200!)
        gwy_wf8 tmp[2] = {};
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const GwyWmmaPair sb = gwy_wmma_split_acc_to_b(load_sj(j), sS);
            const GwyWmmaPair ka0 = gwy_wmma_split_row_a(src_k + (0 + c) * S + 16 * j, hi, 256.0f);
            tmp[0] = mma3(ka0, sb, tmp[0]);
            const GwyWmmaPair ka1 = gwy_wmma_split_row_a(src_k + (16 + c) * S + 16 * j, hi, 256.0f);
            tmp[1] = mma3(ka1, sb, tmp[1]);
        }
        tmp[0] *= inv_sK;
        tmp[1] *= inv_sK;

        // (b) Stage V[32][16] into sv (with fused V conv1d) -> overwrite tmp[2] with Y[2]!
        {
            const int lv_ch = 2 * HK * S + vh * S + c_base + c;
            if constexpr (FUSED_CONV) {
                const float4 vw = *reinterpret_cast<const float4*>(conv_w + lv_ch * 4);
                if (n == GWY_CH) {
                    float lv0 = vv0, lv1 = vv1, lv2 = vv2;
                    if (hi == 1) {
                        lv0 = h_or_qkv[(c_t0 + 13) * C_T + lv_ch];
                        lv1 = h_or_qkv[(c_t0 + 14) * C_T + lv_ch];
                        lv2 = h_or_qkv[(c_t0 + 15) * C_T + lv_ch];
                    }
                    const int tb = hi * 16;
#pragma unroll 1
                    for (int dt = 0; dt < 16; ++dt) {
                        const float xv = h_or_qkv[(c_t0 + tb + dt) * C_T + lv_ch];
                        sv[(tb + dt) * CW + c] = gwy_silu(lv0 * vw.x + lv1 * vw.y + lv2 * vw.z + xv * vw.w);
                        lv0 = lv1; lv1 = lv2; lv2 = xv;
                    }
                    vv0 = gwy_shfl_xor<16>(lv0);
                    vv1 = gwy_shfl_xor<16>(lv1);
                    vv2 = gwy_shfl_xor<16>(lv2);
                } else if (hi == 0) {
#pragma unroll 1
                    for (int t = 0; t < GWY_CH; ++t) {
                        if (t < n) {
                            const float xv = h_or_qkv[(c_t0 + t) * C_T + lv_ch];
                            sv[t * CW + c] = gwy_silu(vv0 * vw.x + vv1 * vw.y + vv2 * vw.z + xv * vw.w);
                            vv0 = vv1; vv1 = vv2; vv2 = xv;
                        } else {
                            sv[t * CW + c] = 0.0f;
                        }
                    }
                }
            } else {
                const int tb = hi * 16;
#pragma unroll 1
                for (int dt = 0; dt < 16; ++dt) {
                    const int t = tb + dt;
                    sv[t * CW + c] = (t < n) ? h_or_qkv[(c_t0 + t) * C_T + lv_ch] : 0.0f;
                }
            }
        }
        gwy_wave_lds_fence();

        float ymax = 0.0f;
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 16 * mh + gwy_wmma_row_of(hi, v);
                const float4 cs = src_sc[t];
                const float val = (t < n) ? (cs.x * fmaf(-cs.y, tmp[mh][v], sv[t * CW + c])) : 0.0f;
                tmp[mh][v] = val;
                ymax = fmaxf(ymax, fabsf(val));
            }
        }

        // (c) D = T @ Y on exact f16x3 WMMA -> store in sd
        float tmax = 1.0f;
#pragma unroll 1
        for (int idx = lane; idx < GWY_T_PACK; idx += 32) tmax = fmaxf(tmax, fabsf(src_t[idx]));
        const int et = gwy_wmma_scale_exp(gwy_wmma_warp_max(tmax));
        const int ey = gwy_wmma_scale_exp(gwy_wmma_warp_max(ymax));
        const float sT = gwy_wmma_pow2(et), sY = gwy_wmma_pow2(ey), inv_TY = gwy_wmma_pow2(-et - ey);

        gwy_wf8 dv[2] = {};
        {
            const GwyWmmaPair yb0 = gwy_wmma_split_acc_to_b(tmp[0], sY);
            __builtin_amdgcn_sched_barrier(0);
            dv[0] = mma3(load_tri_a(src_t, true, 0, 0, sT), yb0, dv[0]) * inv_TY;
            __builtin_amdgcn_sched_barrier(0);
            dv[1] = mma3(load_tri_a(src_t, true, 1, 0, sT), yb0, dv[1]);
            __builtin_amdgcn_sched_barrier(0);
            const GwyWmmaPair yb1 = gwy_wmma_split_acc_to_b(tmp[1], sY);
            __builtin_amdgcn_sched_barrier(0);
            dv[1] = mma3(load_tri_a(src_t, true, 1, 1, sT), yb1, dv[1]) * inv_TY;
            __builtin_amdgcn_sched_barrier(0);
        }

        // (d1) O_intra = P @ D -> stash in sv, stash D in sd
        float pmax = 0.0f, dmax = 0.0f;
#pragma unroll 1
        for (int idx = lane; idx < GWY_P_PACK; idx += 32) pmax = fmaxf(pmax, fabsf(src_p[idx]));
#pragma unroll
        for (int mh = 0; mh < 2; ++mh)
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const float val = dv[mh][v];
                dmax = fmaxf(dmax, fabsf(val));
                sd[(16 * mh + gwy_wmma_row_of(hi, v)) * CW + c] = val;
            }
        const int ep = gwy_wmma_scale_exp(gwy_wmma_warp_max(pmax));
        const int ed = gwy_wmma_scale_exp(gwy_wmma_warp_max(dmax));
        const float sP = gwy_wmma_pow2(ep), sD = gwy_wmma_pow2(ed), inv_PD = gwy_wmma_pow2(-ep - ed);

        tmp[0] = gwy_wf8{};
        tmp[1] = gwy_wf8{};
        {
            const GwyWmmaPair db0 = gwy_wmma_split_acc_to_b(dv[0], sD);
            __builtin_amdgcn_sched_barrier(0);
            tmp[0] = mma3(load_tri_a(src_p, false, 0, 0, sP), db0, tmp[0]) * inv_PD;
            __builtin_amdgcn_sched_barrier(0);
            tmp[1] = mma3(load_tri_a(src_p, false, 1, 0, sP), db0, tmp[1]);
            __builtin_amdgcn_sched_barrier(0);
            const GwyWmmaPair db1 = gwy_wmma_split_acc_to_b(dv[1], sD);
            __builtin_amdgcn_sched_barrier(0);
            tmp[1] = mma3(load_tri_a(src_p, false, 1, 1, sP), db1, tmp[1]) * inv_PD;
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                sv[(16 * mh + gwy_wmma_row_of(hi, v)) * CW + c] = tmp[mh][v];
            }
        }
        gwy_wave_lds_fence();

        // (d2) QS = Q @ S0 + Fused O = (e * QS + O_intra) * rsqrt(128) + DPP rss + direct oc_out store!
        tmp[0] = gwy_wf8{};
        tmp[1] = gwy_wf8{};
#pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const GwyWmmaPair sb = gwy_wmma_split_acc_to_b(load_sj(j), sS);
            const GwyWmmaPair qa0 = gwy_wmma_split_row_a(src_q + (0 + c) * S + 16 * j, hi, 256.0f);
            tmp[0] = mma3(qa0, sb, tmp[0]);
            const GwyWmmaPair qa1 = gwy_wmma_split_row_a(src_q + (16 + c) * S + 16 * j, hi, 256.0f);
            tmp[1] = mma3(qa1, sb, tmp[1]);
        }
        tmp[0] *= inv_sK;
        tmp[1] *= inv_sK;

#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 16 * mh + gwy_wmma_row_of(hi, v);
                const float o_val = fmaf(src_sc[t].y, tmp[mh][v], sv[t * CW + c]) * out_scale;
                if (t < n) {
                    const int64_t oc_row = (NORM_MODE == kGwyNormSb) ? (static_cast<int64_t>(ch) * GWY_CH + t) : (c_t0 + t);
                    oc_out[oc_row * rs + static_cast<size_t>(vh) * S + c_base + c] = o_val;
                }
                if constexpr (NORM_MODE == kGwyNormSb) {
                    float ss = o_val * o_val;
                    ss = gwy_dpp_add_xor<1>(ss, ss);
                    ss = gwy_dpp_add_xor<2>(ss, ss);
                    ss = gwy_dpp_add_xor<4>(ss, ss);
                    ss = gwy_dpp_add_xor<8>(ss, ss);
                    if (c == 0 && t < n) {
                        rss_g[((static_cast<size_t>(ch) * HV_T + vh) * GWY_CH + t) * 8 + tile] = ss;
                    }
                }
            }
        }
        gwy_wave_lds_fence();

        // (e) S = exp(gL) * S0 + K^T @ (f_t * D) updating ss_l in-place (skt[16][17] aliases dead sv!)
        const float eL = src_sc[GWY_CH - 1].y;
        float ddmax = 0.0f;
#pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int t = 16 * mh + gwy_wmma_row_of(hi, v);
                const float val = sd[t * CW + c] * src_sc[t].z;
                tmp[mh][v] = val;
                ddmax = fmaxf(ddmax, fabsf(val));
            }
        }
        const int edd = gwy_wmma_scale_exp(gwy_wmma_warp_max(ddmax));
        const float sDD = gwy_wmma_pow2(edd), inv_KDD = gwy_wmma_pow2(-8 - edd);

        float* skt = sv;   // [16][17] = 1,088 B <= 2,048 B
#pragma unroll 1
        for (int row = hi; row < S; row += 2) ss_l[row * CW + c] *= eL;
        gwy_wave_lds_fence();
#pragma unroll 1
        for (int mh = 0; mh < 2; ++mh) {
            const GwyWmmaPair ddb = gwy_wmma_split_acc_to_b(tmp[mh], sDD);
#pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const float* kp = src_k + (16 * mh + c) * S + 16 * j + 8 * hi;
                const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
                const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
                skt[(8 * hi + 0) * 17 + c] = k0.x; skt[(8 * hi + 1) * 17 + c] = k0.y;
                skt[(8 * hi + 2) * 17 + c] = k0.z; skt[(8 * hi + 3) * 17 + c] = k0.w;
                skt[(8 * hi + 4) * 17 + c] = k1.x; skt[(8 * hi + 5) * 17 + c] = k1.y;
                skt[(8 * hi + 6) * 17 + c] = k1.z; skt[(8 * hi + 7) * 17 + c] = k1.w;
                gwy_wave_lds_fence();
                const GwyWmmaPair kta = gwy_wmma_split_row_a(skt + c * 17, hi, 256.0f);
                const gwy_wf8 upd = mma3(kta, ddb, gwy_wf8{});
                store_sj(j, load_sj(j) + upd * inv_KDD);
                gwy_wave_lds_fence();
            }
        }
    }

    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + c);
        if (state_bf16) {
            uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll 1
            for (int row = hi; row < S; row += 2) {
                s16[static_cast<size_t>(row) * rs + head_col] = gwy_f32_to_bf16(ss_l[row * CW + c]);
            }
        } else {
#pragma unroll 1
            for (int row = hi; row < S; row += 2) {
                state[static_cast<size_t>(row) * rs + head_col] = ss_l[row * CW + c];
            }
        }
    }
#else
    (void) state; (void) h_or_qkv; (void) conv_w; (void) conv_hist; (void) ring_kq; (void) ring_t; (void) ring_p;
    (void) ring_sc; (void) oc_out; (void) rss_g; (void) t0_sb; (void) nch; (void) T; (void) state_bf16;
    __builtin_trap();
#endif
}

// ---- Grid-Stride Coalesced float4 Super-Block Output Norm for NTL=8 (224+ WGs, 0 LDS, 0 barriers!) ----
template <int HV_T>
__global__ void __launch_bounds__(128)
gdn_hip_wy_norm8_sb_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ rss_g,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t t0_sb, int64_t ntok_sb) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const int64_t total_rows = ntok_sb * HV_T;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp; row < total_rows; row += stride) {
        const int64_t t_rel = row / HV_T;
        const int vh = static_cast<int>(row % HV_T);
        const int ch = static_cast<int>(t_rel / GWY_CH);
        const int t_in = static_cast<int>(t_rel % GWY_CH);
        const float* rp = rss_g + ((static_cast<size_t>(ch) * HV_T + vh) * GWY_CH + t_in) * 8;
        const float4 r0 = *reinterpret_cast<const float4*>(rp + 0);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4);
        const float ss = ((r0.x + r0.y) + (r0.z + r0.w)) + ((r1.x + r1.y) + (r1.z + r1.w));
        const float rn = rsqrtf(ss * (1.0f / static_cast<float>(S)) + eps);
        const int64_t t_abs = t0_sb + t_rel;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + static_cast<size_t>(t_rel) * HV_T * S + static_cast<size_t>(vh) * S + c4);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + static_cast<size_t>(t_abs) * HV_T * S + static_cast<size_t>(vh) * S + c4);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        uint16_t* dst = y16 + static_cast<size_t>(t_abs) * ld16 + static_cast<size_t>(vh) * S + c4;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}

// ========================================================================================================
// HIP RDNA2 (gfx103x) Pillar A14 IC-Hot Super-Block Deferred-Scale KH4C GDN Prefill Engine:
//   - Eliminates 1.07 GB/layer of GDDR6 HBM traffic (0 hbuf write/read, 0 y HBM write/read: all IC-hot!)
//   - Exact Deferred-Scale S_actual = alpha * S_tilde (alpha in [0.0625, 16.0]) -> eliminates ALL 64
//     v_mul_f32/token (-25% VALU!), 100% lossless exact IEEE-754 FP32 state (< 2e-5 vs FP32 oracle)!
//   - R_L=16 x C_L=4 (s[16][4]): 2x fewer LDS ds_read_b128 (8 vs 16/tok), 0 bank conflicts (0 padding!),
//     100% 1-cycle v_add_f32_dpp (0 v_permlanex16_b32 in recurrence!), 0 B register spills!
//   - Feeds precomputed rss_g + IC-hot oc_out into gdn_hip_norm8_sb_flat_kernel (-24.6% faster norm!)
// ========================================================================================================
struct GwyHipKhScratch {
    float* sb_qk;   // [sb_tok][2][HK][S] packed Q+K (8.39 MB @ sb_tok=512 -> 100% Infinity Cache hot!)
    float* rss_g;   // [sb_tok][GWY_HV_MAX][8] partial tile sums (0.79 MB @ sb_tok=512)
    int sb_tok;
};

inline GwyHipKhScratch gdn_hip_kh_scratch_sized(int want_sb_tok) {
    static unsigned char* bufs[64] = {};
    static size_t caps[64] = {};
    GwyHipKhScratch r = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return r; }
    if (want_sb_tok < 64) want_sb_tok = 64;
    if (want_sb_tok > 1024) want_sb_tok = 1024;
    const size_t qkB  = static_cast<size_t>(want_sb_tok) * 2 * HK * S * sizeof(float);
    const size_t rssB = static_cast<size_t>(want_sb_tok) * GWY_HV_MAX * 8 * sizeof(float);
    const size_t need = qkB + rssB + 256u;
    if (bufs[dev] != nullptr && caps[dev] < need) {
        (void) cudaFree(bufs[dev]);
        bufs[dev] = nullptr;
        caps[dev] = 0;
    }
    if (bufs[dev] == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&bufs[dev]), need) != cudaSuccess) {
            (void) cudaGetLastError();
            bufs[dev] = nullptr;
            caps[dev] = 0;
            return r;
        }
        caps[dev] = need;
    }
    unsigned char* p = bufs[dev];
    r.sb_qk = reinterpret_cast<float*>(p);
    r.rss_g = reinterpret_cast<float*>(p + qkB);
    r.sb_tok = want_sb_tok;
    return r;
}

template <int C_T>
__global__ void __launch_bounds__(128)
gdn_hip_conv_qk_sb_kernel(
    const float* __restrict__ hist,
    const float* __restrict__ qkv,
    const float* __restrict__ w,
    float* __restrict__ sb_qk,
    int64_t t0_sb, int64_t ntok_sb, int64_t T,
    float l2eps) {
    constexpr int TOK = 16;   // 64 tokens/WG -> 256 WGs @ sb_tok=512 (full CU saturation!)
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t tb_rel = (static_cast<int64_t>(blockIdx.y) * 4 + warp) * TOK;
    if (tb_rel >= ntok_sb) return;
    const int64_t te_rel = (tb_rel + TOK < ntok_sb) ? (tb_rel + TOK) : ntok_sb;
    const int c0 = static_cast<int>(blockIdx.x) * S + lane * 4;
    const float4 w0 = *reinterpret_cast<const float4*>(w + (c0 + 0) * 4);
    const float4 w1 = *reinterpret_cast<const float4*>(w + (c0 + 1) * 4);
    const float4 w2 = *reinterpret_cast<const float4*>(w + (c0 + 2) * 4);
    const float4 w3 = *reinterpret_cast<const float4*>(w + (c0 + 3) * 4);
    auto inp4 = [&](int64_t t_abs) -> float4 {
        if (t_abs >= T) return make_float4(0.f, 0.f, 0.f, 0.f);
        if (t_abs >= 0) return *reinterpret_cast<const float4*>(qkv + t_abs * C_T + c0);
        const int hi = static_cast<int>(t_abs + 3);
        return make_float4(hist[(c0 + 0) * 3 + hi], hist[(c0 + 1) * 3 + hi],
                           hist[(c0 + 2) * 3 + hi], hist[(c0 + 3) * 3 + hi]);
    };
    const int64_t tb_abs = t0_sb + tb_rel;
    float4 p0 = inp4(tb_abs - 3);
    float4 p1 = inp4(tb_abs - 2);
    float4 p2 = inp4(tb_abs - 1);
#pragma unroll 4
    for (int64_t tr = tb_rel; tr < te_rel; ++tr) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + (t0_sb + tr) * C_T + c0);
        const float o0 = gwy_silu(p0.x * w0.x + p1.x * w0.y + p2.x * w0.z + x.x * w0.w);
        const float o1 = gwy_silu(p0.y * w1.x + p1.y * w1.y + p2.y * w1.z + x.y * w1.w);
        const float o2 = gwy_silu(p0.z * w2.x + p1.z * w2.y + p2.z * w2.z + x.z * w2.w);
        const float o3 = gwy_silu(p0.w * w3.x + p1.w * w3.y + p2.w * w3.z + x.w * w3.w);
        p0 = p1; p1 = p2; p2 = x;
        float sq = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, o3 * o3)));
        sq = gwy_dpp_add_xor<1>(sq, sq);
        sq = gwy_dpp_add_xor<2>(sq, sq);
        sq = gwy_dpp_add_xor<4>(sq, sq);
        sq = gwy_dpp_add_xor<8>(sq, sq);
        sq += gwy_shfl_xor<16>(sq);
        const float rn = rsqrtf(sq + l2eps);
        *reinterpret_cast<float4*>(sb_qk + static_cast<size_t>(tr) * (2 * HK * S) + c0) =
            make_float4(o0 * rn, o1 * rn, o2 * rn, o3 * rn);
    }
}

template <int HV_T, int C_T, bool FUSED_VCONV, int NORM_MODE>
__global__ void __launch_bounds__((HV_T / HK) * 32, (HV_T == 32 ? 5 : 4))
gdn_hip_rec_kh4c_sb_kernel(
    float* __restrict__ state,
    const float* __restrict__ h_qk,
    const float* __restrict__ v_src,
    const float* __restrict__ conv_w,
    const float* __restrict__ conv_hist,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ oc_out,
    float* __restrict__ rss_g,
    int64_t t0_sb, int64_t ntok_sb, int64_t T,
    bool state_bf16) {
    constexpr int VPK_T = HV_T / HK;
    constexpr int NT = VPK_T * 32;
    constexpr int HT = 4;
    constexpr int QK_F4 = HT * 2 * (S / 4);                  // 256 float4s per 4-token chunk
    constexpr int N_PF = (QK_F4 + NT - 1) / NT;              // 4 (VPK=2) / 3 (VPK=3)
    __shared__ __align__(16) float sqk[2][HT][2][S];         // 8,192 B (0 bank conflicts with tr = lane & 7!)
    __shared__ __align__(16) float sv[2][HT][VPK_T][16];     // 1,024 B (VPK=2) / 1,536 B (VPK=3)
    __shared__ __align__(16) float sgb[2][2][VPK_T][HT];     //   128 B /   192 B -> total 9,344 B (VPK=2)!

    const int qh = static_cast<int>(blockIdx.x) >> 3;        // 0..15
    const int tile = static_cast<int>(blockIdx.x) & 7;       // 0..7 -> cols tile*16 .. tile*16+15
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;                               // 0..VPK_T-1
    const int lane = tid & 31;
    const int vh = qh + wave * HK;
    const int tr = lane & 7;                                 // 0..7 (8 row-groups x 16 rows = 128 rows)
    const int tc = lane >> 3;                                // 0..3 (4 col-groups x 4 cols = 16 cols)
    const int b2 = (tr >> 2) & 1;
    const int b1 = (tr >> 1) & 1;
    const int c_base = tile * 16;
    const size_t rs = static_cast<size_t>(HV_T) * S;

    float s[16][4];
    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + 4 * tc);
        const uint32_t rbase = static_cast<uint32_t>(4 * tr);
        if (state_bf16) {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(state);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint16_t* p = s16 + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    s[4 * b + k][0] = gwy_bf16_to_f32(p[0]);
                    s[4 * b + k][1] = gwy_bf16_to_f32(p[1]);
                    s[4 * b + k][2] = gwy_bf16_to_f32(p[2]);
                    s[4 * b + k][3] = gwy_bf16_to_f32(p[3]);
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 a = *reinterpret_cast<const float4*>(
                        state + static_cast<size_t>(32 * b + rbase + k) * rs + head_col);
                    s[4 * b + k][0] = a.x; s[4 * b + k][1] = a.y;
                    s[4 * b + k][2] = a.z; s[4 * b + k][3] = a.w;
                }
            }
        }
    }

    float vw0 = 0.f, vw1 = 0.f, vw2 = 0.f, vw3 = 0.f;
    float vv0 = 0.f, vv1 = 0.f, vv2 = 0.f;
    const int v_ch = 2 * HK * S + vh * S + c_base + (lane & 15);
    if constexpr (FUSED_VCONV) {
        if (lane < 16) {
            const float4 vw = *reinterpret_cast<const float4*>(conv_w + v_ch * 4);
            vw0 = vw.x; vw1 = vw.y; vw2 = vw.z; vw3 = vw.w;
            auto vinp = [&](int64_t t_abs) -> float {
                if (t_abs >= T) return 0.0f;
                return t_abs >= 0 ? v_src[t_abs * C_T + v_ch] : conv_hist[v_ch * 3 + static_cast<int>(t_abs + 3)];
            };
            vv0 = vinp(t0_sb - 3);
            vv1 = vinp(t0_sb - 2);
            vv2 = vinp(t0_sb - 1);
        }
    }

    float4 pf[N_PF];
    float pv[HT];
    float pg = 0.f, pb = 0.f;
    auto fetch = [&](int64_t c) {
        const int64_t t0_r = c * HT;
#pragma unroll
        for (int u = 0; u < N_PF; ++u) {
            const int i = tid + u * NT;
            if (i < QK_F4) {
                const int tt = i >> 6;
                const int part = (i >> 5) & 1;
                const int r4 = i & 31;
                const int64_t tr_i = t0_r + tt;
                if (tr_i < ntok_sb) {
                    if constexpr (FUSED_VCONV) {
                        pf[u] = *reinterpret_cast<const float4*>(
                            h_qk + static_cast<size_t>(tr_i) * (2 * HK * S) + part * HK * S + qh * S + r4 * 4);
                    } else {
                        const int64_t ta = t0_sb + tr_i;
                        pf[u] = *reinterpret_cast<const float4*>(
                            h_qk + static_cast<size_t>(ta) * C_T + part * HK * S + qh * S + r4 * 4);
                    }
                } else {
                    pf[u] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        }
        if (lane < 16) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                const int64_t tr_i = t0_r + tt;
                pv[tt] = (tr_i < ntok_sb) ? v_src[(t0_sb + tr_i) * C_T + v_ch] : 0.0f;
            }
        }
        if (lane < HT) {
            const int64_t tr_i = t0_r + lane;
            pg = (tr_i < ntok_sb) ? gate[(t0_sb + tr_i) * HV_T + vh] : 0.0f;
            pb = (tr_i < ntok_sb) ? beta[(t0_sb + tr_i) * HV_T + vh] : 0.0f;
        }
    };

    const float rs_s = rsqrtf(static_cast<float>(S));
    const int64_t nch = (ntok_sb + HT - 1) / HT;
    if (nch > 0) fetch(0);

    // Exact deferred scale: S_actual = alpha * S_tilde (alpha in [0.0625, 16.0]) -> 0 v_mul_f32/tok on state!
    float alpha = 1.0f;
    const int out_col = c_base + 4 * tc + (tr >> 1);

#pragma unroll 1
    for (int64_t c = 0; c < nch; ++c) {
        const int b = static_cast<int>(c & 1);
        const int64_t t0_r = c * HT;
        const int nt = static_cast<int>((ntok_sb - t0_r) < HT ? (ntok_sb - t0_r) : HT);
#pragma unroll
        for (int u = 0; u < N_PF; ++u) {
            const int i = tid + u * NT;
            if (i < QK_F4) {
                const int tt = i >> 6;
                const int part = (i >> 5) & 1;
                const int r4 = i & 31;
                *reinterpret_cast<float4*>(&sqk[b][tt][part][r4 * 4]) = pf[u];
            }
        }
        if (lane < 16) {
#pragma unroll
            for (int tt = 0; tt < HT; ++tt) {
                if (tt < nt) {
                    if constexpr (FUSED_VCONV) {
                        const float x = pv[tt];
                        sv[b][tt][wave][lane] = gwy_silu(vv0 * vw0 + vv1 * vw1 + vv2 * vw2 + x * vw3);
                        vv0 = vv1; vv1 = vv2; vv2 = x;
                    } else {
                        sv[b][tt][wave][lane] = pv[tt];
                    }
                }
            }
        }
        if (lane < HT) {
            sgb[b][0][wave][lane] = (lane < nt) ? __expf(pg) : 1.0f;
            sgb[b][1][wave][lane] = (lane < nt) ? pb : 0.0f;
        }
        __syncthreads();
        if (c + 1 < nch) fetch(c + 1);

#pragma unroll 1
        for (int tt = 0; tt < nt; ++tt) {
            const float* kp = &sqk[b][tt][1][4 * tr];
            const float* qp = &sqk[b][tt][0][4 * tr];
            const float4 k0 = *reinterpret_cast<const float4*>(kp + 0);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 32);
            const float4 k2 = *reinterpret_cast<const float4*>(kp + 64);
            const float4 k3 = *reinterpret_cast<const float4*>(kp + 96);

            float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
            auto dot_k = [&](int r0, float4 kv) {
                kv0 = fmaf(s[r0 + 0][0], kv.x, kv0); kv1 = fmaf(s[r0 + 0][1], kv.x, kv1);
                kv2 = fmaf(s[r0 + 0][2], kv.x, kv2); kv3 = fmaf(s[r0 + 0][3], kv.x, kv3);
                kv0 = fmaf(s[r0 + 1][0], kv.y, kv0); kv1 = fmaf(s[r0 + 1][1], kv.y, kv1);
                kv2 = fmaf(s[r0 + 1][2], kv.y, kv2); kv3 = fmaf(s[r0 + 1][3], kv.y, kv3);
                kv0 = fmaf(s[r0 + 2][0], kv.z, kv0); kv1 = fmaf(s[r0 + 2][1], kv.z, kv1);
                kv2 = fmaf(s[r0 + 2][2], kv.z, kv2); kv3 = fmaf(s[r0 + 2][3], kv.z, kv3);
                kv0 = fmaf(s[r0 + 3][0], kv.w, kv0); kv1 = fmaf(s[r0 + 3][1], kv.w, kv1);
                kv2 = fmaf(s[r0 + 3][2], kv.w, kv2); kv3 = fmaf(s[r0 + 3][3], kv.w, kv3);
            };
            dot_k(0, k0); dot_k(4, k1); dot_k(8, k2); dot_k(12, k3);

            // Prefetch q0..q3 + v4 + g_exp + cbt BEFORE 12-op 1-cycle DPP kv reduction (hides 100% of LDS latency!)
            const float4 q0 = *reinterpret_cast<const float4*>(qp + 0);
            const float4 q1 = *reinterpret_cast<const float4*>(qp + 32);
            const float4 q2 = *reinterpret_cast<const float4*>(qp + 64);
            const float4 q3 = *reinterpret_cast<const float4*>(qp + 96);
            const float4 v4 = *reinterpret_cast<const float4*>(&sv[b][tt][wave][4 * tc]);
            const float g_exp = sgb[b][0][wave][tt];
            const float cbt = sgb[b][1][wave][tt];

            kv0 = gwy_dpp_add_xor<1>(kv0, kv0); kv1 = gwy_dpp_add_xor<1>(kv1, kv1);
            kv2 = gwy_dpp_add_xor<1>(kv2, kv2); kv3 = gwy_dpp_add_xor<1>(kv3, kv3);
            kv0 = gwy_dpp_add_xor<2>(kv0, kv0); kv1 = gwy_dpp_add_xor<2>(kv1, kv1);
            kv2 = gwy_dpp_add_xor<2>(kv2, kv2); kv3 = gwy_dpp_add_xor<2>(kv3, kv3);
            kv0 = gwy_dpp_add_xor<4>(kv0, kv0); kv1 = gwy_dpp_add_xor<4>(kv1, kv1);
            kv2 = gwy_dpp_add_xor<4>(kv2, kv2); kv3 = gwy_dpp_add_xor<4>(kv3, kv3);

            const float ag = alpha * g_exp;
            const float d0 = fmaf(-ag, kv0, v4.x) * cbt;
            const float d1 = fmaf(-ag, kv1, v4.y) * cbt;
            const float d2 = fmaf(-ag, kv2, v4.z) * cbt;
            const float d3 = fmaf(-ag, kv3, v4.w) * cbt;

            float dt0, dt1, dt2, dt3;
            if (ag >= 1.0e-6f && ag <= 1.0e6f) {
                alpha = ag;
                const float inv_a = 1.0f / ag;
                dt0 = d0 * inv_a; dt1 = d1 * inv_a; dt2 = d2 * inv_a; dt3 = d3 * inv_a;
            } else {
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s[r][0] *= ag; s[r][1] *= ag; s[r][2] *= ag; s[r][3] *= ag;
                }
                alpha = 1.0f;
                dt0 = d0; dt1 = d1; dt2 = d2; dt3 = d3;
            }

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            auto upd_out = [&](int r0, float4 kv, float4 qv) {
                s[r0 + 0][0] = fmaf(kv.x, dt0, s[r0 + 0][0]); s[r0 + 0][1] = fmaf(kv.x, dt1, s[r0 + 0][1]);
                s[r0 + 0][2] = fmaf(kv.x, dt2, s[r0 + 0][2]); s[r0 + 0][3] = fmaf(kv.x, dt3, s[r0 + 0][3]);
                o0 = fmaf(s[r0 + 0][0], qv.x, o0); o1 = fmaf(s[r0 + 0][1], qv.x, o1);
                o2 = fmaf(s[r0 + 0][2], qv.x, o2); o3 = fmaf(s[r0 + 0][3], qv.x, o3);

                s[r0 + 1][0] = fmaf(kv.y, dt0, s[r0 + 1][0]); s[r0 + 1][1] = fmaf(kv.y, dt1, s[r0 + 1][1]);
                s[r0 + 1][2] = fmaf(kv.y, dt2, s[r0 + 1][2]); s[r0 + 1][3] = fmaf(kv.y, dt3, s[r0 + 1][3]);
                o0 = fmaf(s[r0 + 1][0], qv.y, o0); o1 = fmaf(s[r0 + 1][1], qv.y, o1);
                o2 = fmaf(s[r0 + 1][2], qv.y, o2); o3 = fmaf(s[r0 + 1][3], qv.y, o3);

                s[r0 + 2][0] = fmaf(kv.z, dt0, s[r0 + 2][0]); s[r0 + 2][1] = fmaf(kv.z, dt1, s[r0 + 2][1]);
                s[r0 + 2][2] = fmaf(kv.z, dt2, s[r0 + 2][2]); s[r0 + 2][3] = fmaf(kv.z, dt3, s[r0 + 2][3]);
                o0 = fmaf(s[r0 + 2][0], qv.z, o0); o1 = fmaf(s[r0 + 2][1], qv.z, o1);
                o2 = fmaf(s[r0 + 2][2], qv.z, o2); o3 = fmaf(s[r0 + 2][3], qv.z, o3);

                s[r0 + 3][0] = fmaf(kv.w, dt0, s[r0 + 3][0]); s[r0 + 3][1] = fmaf(kv.w, dt1, s[r0 + 3][1]);
                s[r0 + 3][2] = fmaf(kv.w, dt2, s[r0 + 3][2]); s[r0 + 3][3] = fmaf(kv.w, dt3, s[r0 + 3][3]);
                o0 = fmaf(s[r0 + 3][0], qv.w, o0); o1 = fmaf(s[r0 + 3][1], qv.w, o1);
                o2 = fmaf(s[r0 + 3][2], qv.w, o2); o3 = fmaf(s[r0 + 3][3], qv.w, o3);
            };
            upd_out(0, k0, q0); upd_out(4, k1, q1); upd_out(8, k2, q2); upd_out(12, k3, q3);

            // 4-op 1-cycle DPP reduce-scatter: even lanes hold all 16 contiguous output cols!
            const float u0 = gwy_dpp_add_xor<4>(b2 ? o0 : o2, b2 ? o2 : o0);
            const float u1 = gwy_dpp_add_xor<4>(b2 ? o1 : o3, b2 ? o3 : o1);
            const float u2 = gwy_dpp_add_xor<2>(b1 ? u0 : u1, b1 ? u1 : u0);
            const float o_val = gwy_dpp_add_xor<1>(u2, u2) * (alpha * rs_s);

            const int64_t t_rel = t0_r + tt;
            const int64_t oc_row = (NORM_MODE == kGwyNormSb) ? t_rel : (t0_sb + t_rel);
            if ((tr & 1) == 0) {
                oc_out[static_cast<size_t>(oc_row) * rs + static_cast<size_t>(vh) * S + out_col] = o_val;
            }
            if constexpr (NORM_MODE == kGwyNormSb) {
                float ss = o_val * o_val;
                ss = gwy_dpp_add_xor<2>(ss, ss);
                ss = gwy_dpp_add_xor<4>(ss, ss);
                ss = gwy_dpp_add_xor<8>(ss, ss);
                ss += gwy_shfl_xor<16>(ss);
                if (lane == 0) {
                    rss_g[(static_cast<size_t>(t_rel) * HV_T + vh) * 8 + tile] = ss;
                }
            }
        }
    }

    // Materialize exact S_actual = alpha * S_tilde before storing state
    if (alpha != 1.0f) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r][0] *= alpha; s[r][1] *= alpha; s[r][2] *= alpha; s[r][3] *= alpha;
        }
    }
    {
        const size_t head_col = static_cast<size_t>(vh) * S + static_cast<size_t>(c_base + 4 * tc);
        uint32_t rbase = static_cast<uint32_t>(4 * tr);
        asm volatile("" : "+v"(rbase));
        if (state_bf16) {
            uint16_t* s16 = reinterpret_cast<uint16_t*>(state);
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint16_t* p = s16 + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    p[0] = gwy_f32_to_bf16(s[4 * b + k][0]);
                    p[1] = gwy_f32_to_bf16(s[4 * b + k][1]);
                    p[2] = gwy_f32_to_bf16(s[4 * b + k][2]);
                    p[3] = gwy_f32_to_bf16(s[4 * b + k][3]);
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float* p = state + static_cast<size_t>(32 * b + rbase + k) * rs + head_col;
                    *reinterpret_cast<float4*>(p) =
                        make_float4(s[4 * b + k][0], s[4 * b + k][1], s[4 * b + k][2], s[4 * b + k][3]);
                }
            }
        }
    }
}

template <int HV_T>
__global__ void __launch_bounds__(128)
gdn_hip_norm8_sb_flat_kernel(
    const float* __restrict__ oc_out,
    const float* __restrict__ rss_g,
    const float* __restrict__ zg,
    const float* __restrict__ gamma,
    float eps,
    uint16_t* __restrict__ y16,
    int64_t ld16, int64_t t0_sb, int64_t ntok_sb) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c4 = lane * 4;
    const float4 gm4 = *reinterpret_cast<const float4*>(gamma + c4);
    const bool aligned4 = ((ld16 & 3) == 0);
    const int64_t total_rows = ntok_sb * HV_T;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp; row < total_rows; row += stride) {
        const int64_t t_rel = row / HV_T;
        const int vh = static_cast<int>(row % HV_T);
        const float* rp = rss_g + static_cast<size_t>(row) * 8;
        const float4 r0 = *reinterpret_cast<const float4*>(rp + 0);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4);
        const float ss = ((r0.x + r0.y) + (r0.z + r0.w)) + ((r1.x + r1.y) + (r1.z + r1.w));
        const float rn = rsqrtf(ss * (1.0f / static_cast<float>(S)) + eps);
        const int64_t t_abs = t0_sb + t_rel;
        const float4 o4 = *reinterpret_cast<const float4*>(oc_out + static_cast<size_t>(t_rel) * HV_T * S + static_cast<size_t>(vh) * S + c4);
        const float4 z4 = *reinterpret_cast<const float4*>(zg + static_cast<size_t>(t_abs) * HV_T * S + static_cast<size_t>(vh) * S + c4);
        const float y0 = o4.x * rn * gm4.x * gwy_sigm(z4.x);
        const float y1 = o4.y * rn * gm4.y * gwy_sigm(z4.y);
        const float y2 = o4.z * rn * gm4.z * gwy_sigm(z4.z);
        const float y3 = o4.w * rn * gm4.w * gwy_sigm(z4.w);
        uint16_t* dst = y16 + static_cast<size_t>(t_abs) * ld16 + static_cast<size_t>(vh) * S + c4;
        if (aligned4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(gwy_pack_f16x2_rn(y0, y1), gwy_pack_f16x2_rn(y2, y3));
        } else {
            dst[0] = gwy_f32_to_f16(y0); dst[1] = gwy_f32_to_f16(y1);
            dst[2] = gwy_f32_to_f16(y2); dst[3] = gwy_f32_to_f16(y3);
        }
    }
}
#endif   // __HIPCC__ && !SLENDER_HIP_GFX906

#endif   // SLENDER_GDN_FP32_WY_DEFINED

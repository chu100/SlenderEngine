// The prompt path's routed experts on the tensor cores, as llama.cpp's CUDA backend runs a mul_mat_id of more than
// MMQ_DP4A_MAX_BATCH_SIZE rows on a V100: each expert's weights dequantized to f16 (the f32 product d * q - m rounded
// once), the activations as f16, the products f16 x f16 with fp32 accumulation (llama.cpp's cuBLAS call accumulates
// in f16). A block of 4 warps takes one BigJob (one expert, up to PF_JOB rows) and MM_BM of the expert's rows: per
// MM_KC columns the weight tile is dequantized into shared memory next to the job's activation rows, and each warp runs
// a 32-row x 32-token corner of the output on HMMA.884 (mma_884: each quad-pair 2 x 2 tiles of 8 x 8, its operands
// 16-byte loads laid out without bank conflicts; shared-memory bandwidth is what limits these kernels on a V100). The
// next step's raw weights and
// activations are fetched into registers while the tensor cores run the current one. On random experts of the real
// shapes (tools/moe_mma_bench, 4,096 tokens) this takes gate|up 3.4 ms and down 2.2 ms per layer and card, against
// 4.8 and 4.0 ms for 8 warps of 16-row tiles at 128 columns.
#include <mma.h>   // HIP: src/hip/mma.h (gfx12 WMMA)

namespace {

// a k-step of MM_KC columns; a K-quant row takes MM_TPR threads (16 quant bytes, 32 weights each), so one pass of the
// block's threads fills MM_PASS rows; tile rows are padded to MM_LD halves (8: the fewest bank conflicts)
constexpr int MM_BM = 64, MM_KC = 64, MM_TPR = MM_KC / 32, MM_THREADS = 128, MM_PASS = MM_THREADS / MM_TPR, MM_LD = MM_KC + 8;
constexpr int MM_XV = PF_JOB * MM_KC / 8 / MM_THREADS;   // activation uint4s per thread and step, at most
// a K-quant tile's thread: its row and which half of the step's 64 columns (MM_TPR = 2). Eight threads in a row take 8
// rows at the same columns, so a quarter-warp's 16-byte stores hit 8 different bank groups (a 144-byte row stride); both
// halves of a row are still fetched by one warp (threads t and t + 8)
static_assert(MM_TPR == 2 && MM_THREADS == 128, "the K-quant thread layout");
__device__ __forceinline__ int mm_kq_row() { return (threadIdx.x & 7) | ((threadIdx.x >> 4) << 3); }
__device__ __forceinline__ int mm_kq_part() { return (threadIdx.x >> 3) & 1; }

// get_scale_min_k4 on a K-quant block's first 16 bytes (scales[0..11] are hd.y, hd.z, hd.w), by shifts: a byte index
// into a register would put it on the stack
__device__ __forceinline__ void mm_scale_min_k4(int j, const uint4& hd, int& d, int& m) {
    if (j < 4) {
        d = (hd.y >> (8 * j)) & 63;
        m = (hd.z >> (8 * j)) & 63;
    } else {
        const int s = 8 * (j - 4);
        d = ((hd.w >> s) & 0xF) | (((hd.y >> (s + 6)) & 3) << 4);
        m = ((hd.w >> (s + 4)) & 0xF) | (((hd.z >> (s + 6)) & 3) << 4);
    }
}
// the 4 bytes of w (each 0..255) as two half2 {b0, b1}, {b2, b3}: each byte under 0x64 is 1024 + b exactly; minus `bias`
__device__ __forceinline__ void mm_bytes_h2(uint32_t w, __half2 bias, __half2& a, __half2& b) {
    uint32_t x = __byte_perm(w, 0x64646464u, 0x4140), y = __byte_perm(w, 0x64646464u, 0x4342);
    a = __hsub2(*reinterpret_cast<__half2*>(&x), bias);
    b = __hsub2(*reinterpret_cast<__half2*>(&y), bias);
}
__device__ __forceinline__ __half2 mm_k1024() { return __half2half2(__ushort_as_half(0x6400)); }
// bit k of the low 4 bits of t to bit 4 of byte k
__device__ __forceinline__ uint32_t mm_spread4(uint32_t t) {
    return ((t & 1u) << 4) | ((t & 2u) << 11) | ((t & 4u) << 18) | ((t & 8u) << 25);
}
// 16 values (8 half2) to shared memory
__device__ __forceinline__ void mm_store8(__half* dst, const __half2* h) {
    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(h);
    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(h + 4);
}

// One k-step of the weight tile, MM_PASS rows x kc columns from column k0: fetch() reads this thread's raw bytes,
// put() writes their f16 values into shared memory, row stride MM_LD. The quants become f16 exactly (the 0x6400
// trick) and one half fma applies the scale: for Q4_1, Q5_1 and Q8_0 that is llama.cpp's dequantize_block_* value (its f32
// d * q + m is exact, rounded once to f16); for the K-quants the sub-block scale d * sc and min dmin * m are f16 here,
// rounded where llama.cpp keeps them f32 (at most an ulp of f16 per weight).
// The K-quants: 4 threads per row, each 16 bytes of the step's 64 quant bytes (one byte = a weight of sub-block 2j and
// one of 2j + 1). The 32-weight blocks: a block per thread (MM_TPR per row; those past a short last step idle).
template <int TYPE> struct MmTile;

// the K-quants' two sub-blocks 2j and 2j + 1 of one thread: lo / hi nibbles of the 16 quant bytes (plus, Q5_K, the
// high bits), scaled in exact FP32 before a single FP16 cast, into columns (i / 2) * 64 + l0 and + 32
template <bool Q5>
__device__ __forceinline__ void mm_put_k(const uint4& hd, const uint4& qv, const uint4& hv, bool live, int k0, __half* sw) {
    const int r = mm_kq_row(), i = mm_kq_part();
    const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
    __half2 lo[8], hi[8];
    if (live) {
        const float d = __half2float(__ushort_as_half((uint16_t) (hd.x & 0xFFFF))), dmin = __half2float(__ushort_as_half((uint16_t) (hd.x >> 16)));
        int sc, m;
        mm_scale_min_k4(2 * j, hd, sc, m);
        const float d1 = d * (float) sc, nm1 = -(dmin * (float) m);
        mm_scale_min_k4(2 * j + 1, hd, sc, m);
        const float d2 = d * (float) sc, nm2 = -(dmin * (float) m);
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t a = q[w] & 0x0F0F0F0Fu, b = (q[w] >> 4) & 0x0F0F0F0Fu;
            if (Q5) {
                a |= ((h[w] >> (2 * j)) & 0x01010101u) << 4;
                b |= ((h[w] >> (2 * j + 1)) & 0x01010101u) << 4;
            }
            lo[2 * w]     = __floats2half2_rn(fmaf(d1, (float) (a & 0xFFu), nm1), fmaf(d1, (float) ((a >> 8) & 0xFFu), nm1));
            lo[2 * w + 1] = __floats2half2_rn(fmaf(d1, (float) ((a >> 16) & 0xFFu), nm1), fmaf(d1, (float) (a >> 24), nm1));
            hi[2 * w]     = __floats2half2_rn(fmaf(d2, (float) (b & 0xFFu), nm2), fmaf(d2, (float) ((b >> 8) & 0xFFu), nm2));
            hi[2 * w + 1] = __floats2half2_rn(fmaf(d2, (float) ((b >> 16) & 0xFFu), nm2), fmaf(d2, (float) (b >> 24), nm2));
        }
    } else {
#pragma unroll
        for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
    }
    __half* dst = sw + r * MM_LD + (i / 2) * 64 + l0;
    mm_store8(dst, lo);
    mm_store8(dst + 32, hi);
}

template <> struct MmTile<GGML_TYPE_Q4_K> {
    uint4 hd, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 144;
            hd = *reinterpret_cast<const uint4*>(b);
            qv = *reinterpret_cast<const uint4*>(b + 16 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<false>(hd, qv, qv, live, k0, sw); }
};
template <> struct MmTile<GGML_TYPE_Q5_K> {
    uint4 hd, hv, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 176;
            hd = *reinterpret_cast<const uint4*>(b);
            hv = *reinterpret_cast<const uint4*>(b + 16 + l0);
            qv = *reinterpret_cast<const uint4*>(b + 48 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<true>(hd, qv, hv, live, k0, sw); }
};
template <bool Q5>
__device__ __forceinline__ void mm_put_k128(const uint4& hd, const uint4& qv, const uint4& hv, bool live, int k0, __half* sw) {
    const int r = mm_kq_row(), i = mm_kq_part();
    const int j = (k0 % 128) / 64 + i / 2, l0 = 16 * (i % 2);
    __half2 lo[8], hi[8];
    if (live) {
        const float d = __half2float(__ushort_as_half((uint16_t) (hd.x & 0xFFFF))), dmin = __half2float(__ushort_as_half((uint16_t) (hd.x >> 16)));
        const int sc0 = (int) ((hd.y >> (16 * j)) & 0xFFu), m0 = (int) ((hd.z >> (16 * j)) & 0xFFu);
        const int sc1 = (int) ((hd.y >> (16 * j + 8)) & 0xFFu), m1 = (int) ((hd.z >> (16 * j + 8)) & 0xFFu);
        const __half2 d1 = __float2half2_rn(d * sc0), nm1 = __float2half2_rn(-(dmin * m0));
        const __half2 d2 = __float2half2_rn(d * sc1), nm2 = __float2half2_rn(-(dmin * m1));
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
        const int sh_lo = (i & 1) * 4 + 2 * j, sh_hi = sh_lo + 1;
        const __half2 k = mm_k1024();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t a = q[w] & 0x0F0F0F0Fu, b = (q[w] >> 4) & 0x0F0F0F0Fu;
            if (Q5) {
                a |= ((h[w] >> sh_lo) & 0x01010101u) << 4;
                b |= ((h[w] >> sh_hi) & 0x01010101u) << 4;
            }
            __half2 x0, x1;
            mm_bytes_h2(a, k, x0, x1);
            lo[2 * w] = __hfma2(x0, d1, nm1);
            lo[2 * w + 1] = __hfma2(x1, d1, nm1);
            mm_bytes_h2(b, k, x0, x1);
            hi[2 * w] = __hfma2(x0, d2, nm2);
            hi[2 * w + 1] = __hfma2(x1, d2, nm2);
        }
    } else {
#pragma unroll
        for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
    }
    __half* dst = sw + r * MM_LD + (i / 2) * 64 + l0;
    mm_store8(dst, lo);
    mm_store8(dst + 32, hi);
}
template <> struct MmTile<T_Q4_K_128> {
    uint4 hd, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 128) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 128) * 80;
            hd = *reinterpret_cast<const uint4*>(b);
            qv = *reinterpret_cast<const uint4*>(b + 16 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k128<false>(hd, qv, qv, live, k0, sw); }
};
template <> struct MmTile<T_Q5_K_128> {
    uint4 hd, hv, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 128) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 128) * 96;
            hd = *reinterpret_cast<const uint4*>(b);
            hv = *reinterpret_cast<const uint4*>(b + 16);
            qv = *reinterpret_cast<const uint4*>(b + 32 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k128<true>(hd, qv, hv, live, k0, sw); }
};
template <> struct MmTile<GGML_TYPE_Q4_1> {
    uint32_t v[5];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint32_t* b = reinterpret_cast<const uint32_t*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 20);
#pragma unroll
            for (int l = 0; l < 5; ++l) v[l] = b[l];
        }
    }
    // byte l of the 16 quant bytes: value l (low nibble) and value l + 16 (high nibble), val = d * q + m
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half((uint16_t) (v[0] & 0xFFFF))), m = __half2half2(__ushort_as_half((uint16_t) (v[0] >> 16)));
            const __half2 k = mm_k1024();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t qw = v[1 + w];
                const uint32_t a = qw & 0x0F0F0F0Fu;
                const uint32_t b = (qw >> 4) & 0x0F0F0F0Fu;
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                lo[2 * w] = __hfma2(x0, d, m);
                lo[2 * w + 1] = __hfma2(x1, d, m);
                mm_bytes_h2(b, k, x0, x1);
                hi[2 * w] = __hfma2(x0, d, m);
                hi[2 * w + 1] = __hfma2(x1, d, m);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
template <> struct MmTile<GGML_TYPE_Q5_1> {
    uint2 v[3];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint2* b = reinterpret_cast<const uint2*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 24);
            v[0] = b[0];
            v[1] = b[1];
            v[2] = b[2];
        }
    }
    // byte l of the 16 quant bytes: value l (low nibble, high bit qh bit l) and value l + 16 (high nibble, qh bit l + 16)
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half((uint16_t) (v[0].x & 0xFFFF))), m = __half2half2(__ushort_as_half((uint16_t) (v[0].x >> 16)));
            const uint32_t qh = v[0].y, q[4] = {v[1].x, v[1].y, v[2].x, v[2].y};
            const __half2 k = mm_k1024();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = (q[w] & 0x0F0F0F0Fu) | mm_spread4(qh >> (4 * w));
                const uint32_t b = ((q[w] >> 4) & 0x0F0F0F0Fu) | mm_spread4(qh >> (16 + 4 * w));
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                lo[2 * w] = __hfma2(x0, d, m);
                lo[2 * w + 1] = __hfma2(x1, d, m);
                mm_bytes_h2(b, k, x0, x1);
                hi[2 * w] = __hfma2(x0, d, m);
                hi[2 * w + 1] = __hfma2(x1, d, m);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
template <> struct MmTile<GGML_TYPE_Q8_0> {
    uint32_t raw[9];
    int r_lim;
    // Warp-cooperative coalesced Q8_0 fetch: each warp loads its 16 rows x 68 B (17 uint32_t) as 8 coalesced
    // 64-byte half-warp loads (2 rows x 16 uint32_t per instruction) + 1 half-warp load for word 16, eliminating
    // the 272 uncoalesced 2-byte loads/warp while keeping bit-exact FP16 dequantization and zero spills.
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        static_assert(MM_THREADS == 128 && MM_PASS == 64 && MM_KC == 64, "Q8_0 warp-cooperative tile layout");
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int h = lane >> 4, l = lane & 15;
        const int row_base = row0 + warp * 16;
        r_lim = nrows - row_base;
        const uint8_t* base = reinterpret_cast<const uint8_t*>(we) + (size_t) (k0 / 32) * 34;
        const bool fast = (kc == 64) && ((((uintptr_t) base | row_a) & 3u) == 0u);
        if (fast) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rl = 2 * k + h;
                raw[k] = rl < r_lim
                             ? __ldg(reinterpret_cast<const uint32_t*>(base + (size_t) (row_base + rl) * row_a) + l)
                             : 0u;
            }
            raw[8] = (lane < 16 && lane < r_lim)
                         ? __ldg(reinterpret_cast<const uint32_t*>(base + (size_t) (row_base + lane) * row_a) + 16)
                         : 0u;
        } else {
            const int nbytes = (kc / 32) * 34;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int rl = 2 * k + h;
                uint32_t v = 0u;
                if (rl < r_lim && l * 4 < nbytes) {
                    const uint8_t* bp = base + (size_t) (row_base + rl) * row_a + l * 4;
                    v = (uint32_t) *reinterpret_cast<const uint16_t*>(bp);
                    if (l * 4 + 2 < nbytes) v |= (uint32_t) *reinterpret_cast<const uint16_t*>(bp + 2) << 16;
                }
                raw[k] = v;
            }
            uint32_t v8 = 0u;
            if (lane < 16 && lane < r_lim && 64 < nbytes) {
                const uint8_t* bp = base + (size_t) (row_base + lane) * row_a + 64;
                v8 = (uint32_t) *reinterpret_cast<const uint16_t*>(bp)
                   | ((uint32_t) *reinterpret_cast<const uint16_t*>(bp + 2) << 16);
            }
            raw[8] = v8;
        }
    }
    // the signed quants offset by 128 (bytes 0..255), so the f16 is 1152 + q: minus 1152, times d
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int h = lane >> 4, l = lane & 15;
        const __half2 k1152 = __half2half2(__ushort_as_half(0x6480));   // 1152
        const bool active_col = l * 4 < kc;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int rl = 2 * k + h;
            const uint32_t w_cur = raw[k];
            const uint32_t w_next = __shfl_sync(0xffffffffu, w_cur, (lane + 1) & 31);
            const uint32_t w_last = __shfl_sync(0xffffffffu, raw[8], rl);
            const uint32_t w_d0 = __shfl_sync(0xffffffffu, w_cur, h * 16);
            const uint32_t w_d1 = __shfl_sync(0xffffffffu, w_cur, h * 16 + 8);
            if (!active_col) continue;
            __half2 y[2];
            if (rl < r_lim) {
                const uint32_t q4 = (l < 8) ? ((w_cur >> 16) | (w_next << 16)) : ((l < 15) ? w_next : w_last);
                const uint16_t d_u16 = (l < 8) ? (uint16_t) (w_d0 & 0xFFFFu) : (uint16_t) (w_d1 >> 16);
                const __half2 d = __half2half2(__ushort_as_half(d_u16));
                __half2 x0, x1;
                mm_bytes_h2(q4 ^ 0x80808080u, k1152, x0, x1);
                y[0] = __hmul2(x0, d);
                y[1] = __hmul2(x1, d);
            } else {
                y[0] = y[1] = __float2half2_rn(0.f);
            }
            *reinterpret_cast<uint2*>(sw + (warp * 16 + rl) * MM_LD + l * 4) = *reinterpret_cast<const uint2*>(y);
        }
    }
};

// the job's activation rows for one k-step: rows past n (up to the token tiles' 16 * nt) are zeros. A thread's rows and
// columns are the same at every step (element e = threadIdx.x + i * MM_THREADS is row e / MM_V8, 8 columns e % MM_V8)
constexpr int MM_V8 = MM_KC / 8;
struct MmX {
    uint4 v[MM_XV];
    int y[MM_XV];   // the row's token, -1 past the job's rows, -2 past its token tiles
    __device__ __forceinline__ void rows(const BigJob& jb, int nt) {
#pragma unroll
        for (int i = 0; i < MM_XV; ++i) {
            const int j = (threadIdx.x + i * MM_THREADS) / MM_V8;
            y[i] = j < jb.n ? jb.y[j] : j < nt * 16 ? -1 : -2;
        }
    }
    __device__ __forceinline__ void fetch(const __half* x, int ldx, int k0, int kc) {
        const int c = threadIdx.x % MM_V8 * 8;   // MM_THREADS is a multiple of MM_V8
#pragma unroll
        for (int i = 0; i < MM_XV; ++i) {
            v[i] = make_uint4(0, 0, 0, 0);
            if (y[i] >= 0 && c < kc) v[i] = *reinterpret_cast<const uint4*>(x + (size_t) y[i] * ldx + k0 + c);
        }
    }
    __device__ __forceinline__ void put(int kc, __half* sx) const {
        const int c = threadIdx.x % MM_V8 * 8;
#pragma unroll
        for (int i = 0; i < MM_XV; ++i)
            if (y[i] >= -1 && c < kc) *reinterpret_cast<uint4*>(sx + (threadIdx.x + i * MM_THREADS) / MM_V8 * MM_LD + c) = v[i];
    }
};

#if FNX_HIP
// gfx12 (RDNA4): v_wmma_f32_16x16x16_f16, wave32. A is 16 weight rows x 16 k (lane l: row l & 15, k 8 * (l >> 4) + 0..7), B is 16 k x
// 16 tokens (lane l: token l & 15, the same k), the accumulator lane l holds token l & 15 and rows 8 * (l >> 4) + 0..7. f16 products,
// fp32 accumulation, as the HMMA.884 did.
// gfx11 (RDNA3, FNX_WMMA_GFX11, not run on a card yet; hip/selftest.h checks it): an operand is 16 k a lane, the same in lanes l and l + 16; the accumulator lane l holds
// rows 2 j + (l >> 4) (hip/mma.h)
typedef nvcuda::wmma::fnx_hab mm_h8;   // an A or B operand: 8 (gfx12) or 16 (gfx11) halves
typedef float mm_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mm_f8 mma_wmma12(const mm_h8& a, const mm_h8& b, const mm_f8& c) {
#if FNX_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();   // not a gfx12 device pass: the launcher never selects it
    return c;
#endif
}
#else
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
// d (each quad-pair's 8 x 8) += a (8 x 4, row-major: this lane's row, 4 halves in a0 a1) b (4 x 8, col-major: this
// lane's column), f16 products with f32 accumulation: Volta's HMMA.884
__device__ __forceinline__ void mma_884(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
// d (16 x 8) += a (16 x 8, row-major) b (8 x 8, col-major): Turing's HMMA.1688, f16 products with f32 accumulation.
// Same lane fragment layout as mma_16816 split into two k=8 halves.
__device__ __forceinline__ void mma_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// d (16 x 8) += a (16 x 16, row-major) b (16 x 8, col-major): Ampere's HMMA.16816, f16 products with f32 accumulation. Lane (g = lane / 4,
// t = lane % 4) holds a0 = (row g, k 2t..2t+1), a1 = (row g + 8, k 2t..), a2 = (row g, k 2t + 8..), a3 = (row g + 8, k 2t + 8..);
// b0 = (k 2t..2t+1, column g), b1 = (k 2t + 8.., column g); d0 d1 = (row g, columns 2t, 2t + 1), d2 d3 = (row g + 8, same columns)
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
#endif

// the output staging's row stride in floats (8 past the tile: fewer conflicts than none or 16)
template <int BM>
constexpr int MM_SLD = BM + 8;
// the block's shared memory: the weight and activation tiles, later the output staging over them
template <int BM>
constexpr size_t mm_smem() { return (std::max)(sizeof(__half) * (BM + PF_JOB) * MM_LD, PF_JOB * MM_SLD<BM> * sizeof(float)); }

// out[jb.out[j] * nrows + row] = sum_k W_e[row][k] * x[jb.y[j] * ldx + k] for the job's rows j, BM rows of the expert
// from row BM * blockIdx.x. Each warp holds a 32-row x (64 / WT)-token output (2 x TT WMMA tiles, so a fragment loaded
// from shared memory feeds TT or 2 products): warp w takes rows 32 (w % WR) and tokens (64 / WT) (w / WR). A job of at
// most TT token tiles runs on every warp anyway: the WT warps of a row group then take every WT-th 16 columns of each
// k-step, summed at the end.
template <int TYPE, int BM>
__global__ void __launch_bounds__(MM_THREADS) k_moe_mma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const __half* __restrict__ x, int ldx, float* __restrict__ out) {
    using namespace nvcuda;
    constexpr int MM_NT = PF_JOB / 16;   // token tiles of a job
    constexpr int WR = BM / 32, WT = MM_THREADS / 32 / WR, TT = MM_NT / WT, NP = BM / MM_PASS, LO = 16 * TT;
    static_assert(WR * WT == MM_THREADS / 32 && TT * WT == MM_NT && NP * MM_PASS == BM, "warp layout");
#if !FNX_HIP && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    static_assert(PF_JOB == 64, "the m8n8k4 path is laid out for 64-row jobs");
#endif
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ __align__(32) __half smem[];   // the weight tile (BM rows), then the activation rows (PF_JOB)
    __half* sw = smem;
    __half* sx = smem + BM * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, row0 = blockIdx.x * BM;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = WT > 1 && nt <= TT;
    const int tb = split ? 0 : tg * TT;   // the warp's first token tile
#if FNX_HIP
    // the warp's 32 rows x 16 TT tokens: 2 x TT WMMA tiles of 16 x 16 (lane l loads weight row / token l & 15 of a tile, 8 k at
    // 8 * (l >> 4))
    const int lane = threadIdx.x & 31, ln = lane & 15, lh = lane >> 4;
    const int kq = FNX_WMMA_GFX11 ? 0 : 8 * lh;                              // gfx12: this lane's 8 k of 16; gfx11: all 16
    const __half* arow = sw + (rg * 32 + ln) * MM_LD + kq;                   // + 16 MM_LD for tile row 1
    const __half* bcol = sx + (tb * 16 + ln) * MM_LD + kq;                   // + 16 MM_LD per token tile
    mm_f8 acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < TT; ++b)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[a][b][j] = 0.f;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    // the warp's 32 rows x 16 TT tokens on HMMA.884 (mma_884): quad-pair q (lanes 4q..4q+3, 4q+16..4q+19) takes rows
    // 16 (q >> 1) and tokens 8 TT (q & 1) of them, as 2 x TT tiles of 8 x 8; this lane loads row / token `rl` of a tile
    const int lane = threadIdx.x & 31, q = (lane >> 2) & 3, rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const __half* arow = sw + (rg * 32 + (q >> 1) * 16 + rl) * MM_LD;            // + 8 MM_LD for tile row 1
    // quad-pair 1's lanes take token rl ^ 4 of a tile: their loads share wavefronts with quad-pair 0's, whose rows are rl,
    // and rows 8 apart share banks (a 144-byte stride); its output columns are swizzled back below
    const int sw4 = (q & 1) << 2;
    const __half* bcol = sx + (tb * 16 + (q & 1) * 8 * TT + (rl ^ sw4)) * MM_LD;   // + 8 MM_LD per token tile
    float acc[2][TT][8];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < TT; ++b)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[a][b][j] = 0.f;
#else
    // sm_80+ (HMMA.16816), sm_75 (HMMA.1688 x2), and < sm_70 scalar fallback share the same 16x8 lane-accumulator layout:
    // 2 row tiles of 16 x 2 TT token tiles of 8; lane (g, t4) owns rows g, g+8 and columns 2*t4, 2*t4+1.
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const __half* arow = sw + (rg * 32 + g) * MM_LD + 2 * t4;
    const __half* bcol = sx + (tb * 16 + g) * MM_LD + 2 * t4;
    float acc[2][2 * TT][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2 * TT; ++b)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[a][b][j] = 0.f;
#endif
    const char* we = moe_expert(w, jb.w);
    MmTile<TYPE> wt[NP];
    MmX xt;
    xt.rows(jb, nt);
#pragma unroll
    for (int p = 0; p < NP; ++p) wt[p].fetch(we, w.row_a, w.nrows, row0 + p * MM_PASS, 0, min(MM_KC, w.ncols));
    xt.fetch(x, ldx, 0, min(MM_KC, w.ncols));
    for (int k0 = 0; k0 < w.ncols; k0 += MM_KC) {
        const int kc = min(MM_KC, w.ncols - k0);
#pragma unroll
        for (int p = 0; p < NP; ++p) wt[p].put(k0, kc, sw + p * MM_PASS * MM_LD);
        xt.put(kc, sx);
        __syncthreads();
        if (k0 + MM_KC < w.ncols) {
            const int kn = min(MM_KC, w.ncols - k0 - MM_KC);
#pragma unroll
            for (int p = 0; p < NP; ++p) wt[p].fetch(we, w.row_a, w.nrows, row0 + p * MM_PASS, k0 + MM_KC, kn);
            xt.fetch(x, ldx, k0 + MM_KC, kn);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
#pragma unroll
            for (int i = 0; i < MM_KC / 16; ++i) {
                const int kt = kt0 + i * kts, kk = kt * 16;
                if (kt >= kc / 16) break;
#if FNX_HIP
                mm_h8 a[2], b[TT];
#pragma unroll
                for (int r = 0; r < 2; ++r) a[r] = nvcuda::wmma::fnx_ld_ab(arow + r * 16 * MM_LD + kk);
#pragma unroll
                for (int t = 0; t < TT; ++t) b[t] = nvcuda::wmma::fnx_ld_ab(bcol + t * 16 * MM_LD + kk);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[r][t] = mma_wmma12(a[r], b[t], acc[r][t]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t fa[2][4], fb[2 * TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half* ap = arow + r * 16 * MM_LD + kk;
                    fa[r][0] = *reinterpret_cast<const uint32_t*>(ap);
                    fa[r][1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD);
                    fa[r][2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                    fa[r][3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD + 8);
                }
#pragma unroll
                for (int u = 0; u < 2 * TT; ++u) {
                    const __half* bp = bcol + u * 8 * MM_LD + kk;
                    fb[u][0] = *reinterpret_cast<const uint32_t*>(bp);
                    fb[u][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int u = 0; u < 2 * TT; ++u) mma_16816(acc[r][u], fa[r][0], fa[r][1], fa[r][2], fa[r][3], fb[u][0], fb[u][1]);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
                uint32_t fa[2][4], fb[2 * TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half* ap = arow + r * 16 * MM_LD + kk;
                    fa[r][0] = *reinterpret_cast<const uint32_t*>(ap);
                    fa[r][1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD);
                    fa[r][2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                    fa[r][3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD + 8);
                }
#pragma unroll
                for (int u = 0; u < 2 * TT; ++u) {
                    const __half* bp = bcol + u * 8 * MM_LD + kk;
                    fb[u][0] = *reinterpret_cast<const uint32_t*>(bp);
                    fb[u][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int u = 0; u < 2 * TT; ++u) {
                        mma_1688(acc[r][u], fa[r][0], fa[r][1], fb[u][0]);
                        mma_1688(acc[r][u], fa[r][2], fa[r][3], fb[u][1]);
                    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                // 16 k: a 16-byte load per tile row (8 k) twice; each 4 k of it is one HMMA's operand
                uint4 a[2][2], b[TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int h = 0; h < 2; ++h) a[r][h] = *reinterpret_cast<const uint4*>(arow + r * 8 * MM_LD + kk + h * 8);
#pragma unroll
                for (int t = 0; t < TT; ++t)
#pragma unroll
                    for (int h = 0; h < 2; ++h) b[t][h] = *reinterpret_cast<const uint4*>(bcol + t * 8 * MM_LD + kk + h * 8);
#pragma unroll
                for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int t = 0; t < TT; ++t) {
                            const uint4& A = a[r][k4 >> 1];
                            const uint4& B = b[t][k4 >> 1];
                            mma_884(acc[r][t], k4 & 1 ? A.z : A.x, k4 & 1 ? A.w : A.y, k4 & 1 ? B.z : B.x, k4 & 1 ? B.w : B.y);
                        }
#else
                // Safe scalar FP16/FP32 fallback for pre-Volta (< sm_70) / host pass
                for (int r = 0; r < 2; ++r) {
                    const __half* a0p = sw + (rg * 32 + r * 16 + g) * MM_LD + kk;
                    const __half* a1p = sw + (rg * 32 + r * 16 + g + 8) * MM_LD + kk;
                    for (int u = 0; u < 2 * TT; ++u) {
                        const __half* b0p = sx + (tb * 16 + u * 8 + 2 * t4) * MM_LD + kk;
                        const __half* b1p = sx + (tb * 16 + u * 8 + 2 * t4 + 1) * MM_LD + kk;
                        for (int k = 0; k < 16; ++k) {
                            const float a0f = __half2float(a0p[k]), a1f = __half2float(a1p[k]);
                            const float b0f = __half2float(b0p[k]), b1f = __half2float(b1p[k]);
                            acc[r][u][0] = fmaf(a0f, b0f, acc[r][u][0]);
                            acc[r][u][1] = fmaf(a0f, b1f, acc[r][u][1]);
                            acc[r][u][2] = fmaf(a1f, b0f, acc[r][u][2]);
                            acc[r][u][3] = fmaf(a1f, b1f, acc[r][u][3]);
                        }
                    }
                }
#endif
            }
        }
        __syncthreads();
    }
    // the output through shared memory over the tiles, token-major [token][row] with rows padded to MM_SLD<BM> floats,
    // so the read back below takes consecutive rows; a split's partial sums are one such [LO][row] block per tg
    float* so = reinterpret_cast<float*>(smem);
    constexpr int SLD = MM_SLD<BM>;
    static_assert(MM_LD % 8 == 0, "16-byte operand loads");
#if FNX_HIP
    // the accumulator lane l holds token ln and rows 8 lh + 0..7 of a tile (gfx12): eight consecutive floats of the staging's row; gfx11: rows 2 j + lh
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32 + (FNX_WMMA_GFX11 ? lh : 8 * lh);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float* d = sob + (t * 16 + ln) * SLD + r * 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) d[FNX_WMMA_GFX11 ? 2 * j : j] = acc[r][t][j];
        }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    // a lane's accumulators in an 8 x 8 tile (measured, tools/m884_probe.cu): rows r0 and r0 + 2, columns cb, cb + 1,
    // cb + 4, cb + 5, in the order (r0,cb) (r0,cb+1) (r1,cb) (r1,cb+1) (r0,cb+4) (r0,cb+5) (r1,cb+4) (r1,cb+5)
    const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32 + (q >> 1) * 16;   // the warp's rows, its first token
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = r * 8 + r0 + ((j >> 1) & 1) * 2;
                const int tok = (q & 1) * 8 * TT + t * 8 + ((cb + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                sob[tok * SLD + row] = acc[r][t][j];
            }
#else
    // a lane's accumulators of a 16 x 8 tile: rows g and g + 8, columns 2 t4 and 2 t4 + 1 (mma_16816 / mma_1688 / fallback)
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32;   // the warp's rows, its first token
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int u = 0; u < 2 * TT; ++u)
#pragma unroll
            for (int j = 0; j < 4; ++j) sob[(u * 8 + 2 * t4 + (j & 1)) * SLD + r * 16 + g + (j >> 1) * 8] = acc[r][u][j];
#endif
    __syncthreads();
    for (int e = threadIdx.x; e < n * BM; e += MM_THREADS) {
        const int j = e / BM, r = e % BM, row = row0 + r;
        if (row >= w.nrows) continue;
        float v = so[j * SLD + r];
        if (split) {
#pragma unroll
            for (int g = 1; g < WT; ++g) v += so[g * LO * SLD + j * SLD + r];
        }
        out[(size_t) jb.out[j] * w.nrows + row] = v;
    }
}

// h = silu(gate) * up of the stacked gate|up rows, rounded to f16 (llama.cpp's swiglu output, converted for cuBLAS)
__global__ void k_swiglu_h16(const float* __restrict__ gu, int ffs, int P, __half* __restrict__ h) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) P * ffs; e += (size_t) gridDim.x * blockDim.x) {
        const size_t r = e / ffs, i = e % ffs;
        const float g = gu[r * 2 * ffs + i];
        h[e] = __float2half(silu_(g) * gu[r * 2 * ffs + ffs + i]);
    }
}

#if !FNX_HIP
// ================================================================================================================
// MG06 Clean-Slate sm_80+ / sm_120 High-Occupancy 16-bit-Exact 2-Pass INT8 IMMA Fused MoE Prefill Engine
//   - k_moe_gu_swiglu_imma<TYPE>:  256 threads (3 CTAs/SM = 50% SM occupancy, 24-28 KiB double-buffered SMEM),
//     cp.async + ldmatrix.x4 + 2x mma.m16n8k32 (95 TOPS/card effective), exact FP32 scales & block-sum min term,
//     fuses SwiGLU + 2-pass INT8 quantization directly into (h_hi, h_lo, h_d, h_s) -> ZERO p.gu, ZERO k_swiglu_h16!
//   - k_moe_down_scatter_imma<TYPE>: 256 threads (3 CTAs/SM = 50% SM occupancy), fuses weighted scatter-add
//     topw[p] * down_out directly into L2-resident bo_f -> ZERO p.part (saves 268.4 MB/layer & 302 MB/card VRAM)!
//   - k_moe_gu_swiglu_hmma<TYPE> & k_moe_down_scatter_hmma<TYPE>: fused Zero-p.gu / Zero-p.part HMMA path for
//     exotic i-quant types (IQ3_S, IQ3_XXS, IQ2_S) with ldmatrix.x4 on sm_80+.
// ================================================================================================================

constexpr int IMMA_THREADS = 256;          // 8 warps/CTA (2x4 warp grid -> 2-3 CTAs/SM overlaps barriers across CTAs!)
constexpr int IMMA_BM = PF_JOB;          // 64 (default) or 128
constexpr int IMMA_BN = 64;              // 32 gate + 32 up (GU) or 64 output rows (Down)
constexpr int IMMA_GU_OUT = IMMA_BN / 2; // 32 SwiGLU output channels per GU CTA
constexpr int IMMA_BK = 64;              // 2 sub-blocks of 32 per stage
constexpr int IMMA_MT = IMMA_BM / 32;    // 2 warps in M -> 2 (or 4) 16-token tiles per warp
constexpr int IMMA_AS_STRIDE = 12;       // 48B per row (16B aligned for cp.async.cg, gcd(12,32)=4 -> 0 LDS.128 conflicts!)
constexpr float IMMA_INV256 = 1.0f / 256.0f;

// IQ4_NL / IQ4_XS codebook packed in 4 little-endian uint32 immediates
constexpr uint32_t IMMA_IQ4NL_W0 = 0xBFAD9881u;
constexpr uint32_t IMMA_IQ4NL_W1 = 0xF6EADDCFu;
constexpr uint32_t IMMA_IQ4NL_W2 = 0x26190D01u;
constexpr uint32_t IMMA_IQ4NL_W3 = 0x71594535u;

__device__ __forceinline__ uint32_t imma_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int imma_sw64(int row, int byte) {
    return (row << 6) + (byte ^ ((row & 6) << 3));
}

__device__ __forceinline__ void imma_cp16_cg(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(imma_smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
#endif
}

__device__ __forceinline__ void imma_cp8_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(imma_smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#endif
}

__device__ __forceinline__ void imma_cp_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void imma_cp_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void imma_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0;
    (void) addr;
#endif
}

__device__ __forceinline__ void imma_mma_s8_k32_zero(int& d0, int& d1, int& d2, int& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int z = 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
#else
    d0 = d1 = d2 = d3 = 0;
    (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__device__ __forceinline__ uint2 imma_iq4nl_lut8(uint32_t q4_bytes) {
    const uint32_t sel = 0x32103210u | ((q4_bytes & 0x88888888u) >> 1);
    const uint32_t lo0 = __byte_perm(IMMA_IQ4NL_W0, IMMA_IQ4NL_W1, q4_bytes);
    const uint32_t hi0 = __byte_perm(IMMA_IQ4NL_W2, IMMA_IQ4NL_W3, q4_bytes);
    const uint32_t t0 = __byte_perm(lo0, hi0, sel);
    const uint32_t lo1 = __byte_perm(IMMA_IQ4NL_W0, IMMA_IQ4NL_W1, q4_bytes >> 16);
    const uint32_t hi1 = __byte_perm(IMMA_IQ4NL_W2, IMMA_IQ4NL_W3, q4_bytes >> 16);
    const uint32_t t1 = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(t0, t1, 0x6420), __byte_perm(t0, t1, 0x7531));
}

__device__ __forceinline__ uint32_t imma_ld16(const uint8_t* p) {
    return static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
}

__device__ __forceinline__ uint32_t imma_ld32_b2(const uint8_t* p) {
    return imma_ld16(p) | (imma_ld16(p + 2) << 16);
}

__device__ __forceinline__ float imma_wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float imma_wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

template <int TYPE>
constexpr bool imma_is_sb256() {
    return TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_IQ4_XS;
}

template <int TYPE>
constexpr bool imma_has_min() {
    return TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_Q4_1 || TYPE == GGML_TYPE_Q5_1;
}

template <int TYPE>
constexpr int imma_w_stride() {
    if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K || TYPE == GGML_TYPE_IQ4_XS ||
                  TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_IQ4_NL) {
        return 48;   // 16B aligned, gcd(12, 32) = 4 -> 0 SMEM bank conflicts
    } else {
        return 80;   // Q8_0, Q4_1, Q5_1: gcd(20, 32) = 4 -> 0 SMEM bank conflicts
    }
}

template <int TYPE>
constexpr size_t imma_moe_smem_bytes() {
    constexpr size_t kA = static_cast<size_t>(IMMA_BM) * IMMA_BK * 2u;   // ahi + alo per stage
    constexpr size_t kW = static_cast<size_t>(IMMA_BN) * static_cast<size_t>(imma_w_stride<TYPE>());
    constexpr size_t kLoop = imma_is_sb256<TYPE>()
        ? (2u * (kA + kW) +
           ((TYPE == GGML_TYPE_Q5_K) ? (static_cast<size_t>(IMMA_BN) * 48u) : 0u) +
           static_cast<size_t>(IMMA_BM) * sizeof(float) +
           (imma_has_min<TYPE>() ? (static_cast<size_t>(IMMA_BM) * static_cast<size_t>(IMMA_AS_STRIDE) * sizeof(int32_t)) : 0u) +
           static_cast<size_t>(IMMA_BN) * sizeof(float) * (imma_has_min<TYPE>() ? 2u : 1u) +
           8u * static_cast<size_t>(IMMA_BN) * (imma_has_min<TYPE>() ? 2u : 1u))
        : (2u * (kA + kW) +
           (imma_has_min<TYPE>() ? (2u * static_cast<size_t>(IMMA_BM) * 2u * sizeof(int32_t)) : 0u) +
           2u * 2u * static_cast<size_t>(IMMA_BN) * sizeof(float) * (imma_has_min<TYPE>() ? 2u : 1u));
    constexpr size_t kEpi = static_cast<size_t>(IMMA_BM) * static_cast<size_t>(IMMA_BN + 4) * sizeof(float);
    return (kLoop > kEpi) ? kLoop : kEpi;
}

__device__ __forceinline__ void imma_cp4_ca(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(imma_smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#endif
}

__device__ __forceinline__ void imma_cp8_ca_f2(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(imma_smem_addr(dst)), "l"(src));
#else
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
#endif
}

// Pre-decode 256-element superblock integer scales (s_sc[8][128], s_m_u2[128]), FP32 d/dmin, Q5_K qh,
// and per-256 activation scales (s_ad[64], s_as256[64][12]) ONCE per 256 cols — all 512 threads concurrent!
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_load_sb256_hdr(const char* we, size_t row_a, int nrows, int ffs, int row0,
                                                    int k_sb, const BigJob& jb, int nb256, int nb32,
                                                    const float* x_d, const int32_t* x_s,
                                                    float* s_dw, float* s_dmw, int8_t* s_sc, uint2* s_m_u2,
                                                    uint8_t* s_qh, float* s_ad, int32_t* s_as256, int tid) {
    constexpr bool kHasMin = imma_has_min<TYPE>();
    auto row_of = [&](int r) -> int {
        int gr = IS_GU ? ((r < IMMA_GU_OUT) ? (row0 + r) : (ffs + row0 + (r - IMMA_GU_OUT))) : (row0 + r);
        return (gr < nrows) ? gr : (nrows - 1);
    };
    const int sb_idx = k_sb >> 8;

    // Threads 64..64+IMMA_BM-1 load s_ad[64] concurrently with weight header decode (0..63)!
    if (tid >= 64 && tid < 64 + IMMA_BM) {
        const int r = tid - 64;
        s_ad[r] = (r < jb.n) ? __ldg(x_d + static_cast<size_t>(jb.y[r]) * nb256 + sb_idx) : 0.0f;
    }
    if constexpr (kHasMin) {
        // Threads 128..255 load s_as256[64][12] (64 rows x 2 chunks of 16B = 128 cp.async.cg chunks, 0 conflicts!)
        if (tid >= 128 && tid < 256) {
            const int idx = tid - 128;
            const int r = idx >> 1;
            const int c = idx & 1;
            if (r < jb.n) {
                const int32_t* src = x_s + static_cast<size_t>(jb.y[r]) * nb32 + sb_idx * 8 + c * 4;
                imma_cp16_cg(s_as256 + r * IMMA_AS_STRIDE + c * 4, src);
            } else {
                *reinterpret_cast<uint4*>(s_as256 + r * IMMA_AS_STRIDE + c * 4) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }

    if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        constexpr size_t kSbBytes = (TYPE == GGML_TYPE_Q4_K) ? 144u : 176u;
        const size_t sb_off = static_cast<size_t>(sb_idx) * kSbBytes;
        if (tid < IMMA_BN) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(tid)) * row_a + sb_off;
            const uint4 hd = *reinterpret_cast<const uint4*>(b);
            s_dw[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(hd.x & 0xFFFFu)));
            s_dmw[tid] = -__half2float(__ushort_as_half(static_cast<uint16_t>(hd.x >> 16)));
            uint32_t m_lo = 0u, m_hi = 0u;
#pragma unroll
            for (int sb = 0; sb < 8; ++sb) {
                int sc, m;
                mm_scale_min_k4(sb, hd, sc, m);
                s_sc[sb * IMMA_BN + tid] = static_cast<int8_t>(sc);
                if (sb < 4) m_lo |= static_cast<uint32_t>(m & 0xFF) << (sb * 8);
                else m_hi |= static_cast<uint32_t>(m & 0xFF) << ((sb - 4) * 8);
            }
            s_m_u2[tid] = make_uint2(m_lo, m_hi);
        }
        if constexpr (TYPE == GGML_TYPE_Q5_K) {
            // Threads 128..255 load s_qh (64 rows x 32B = 128 x 16B chunks) concurrently!
            if (tid >= 128) {
                const int idx = tid - 128;
                const int r = idx >> 1;
                const int c = idx & 1;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a + sb_off;
                imma_cp16_cg(s_qh + r * 48 + c * 16, b + 16 + c * 16);
            }
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        const size_t sb_off = static_cast<size_t>(sb_idx) * 136u;
        if (tid < IMMA_BN) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(tid)) * row_a + sb_off;
            const uint32_t hd0 = imma_ld32_b2(b);
            const uint32_t hd1 = imma_ld32_b2(b + 4);
            s_dw[tid] = __half2float(__ushort_as_half(static_cast<uint16_t>(hd0 & 0xFFFFu)));
            const uint32_t sh = hd0 >> 16;
#pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t sl = (hd1 >> (8 * (ib >> 1))) & 0xFFu;
                const int ls = static_cast<int>(((sl >> (4 * (ib & 1))) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
                s_sc[ib * IMMA_BN + tid] = static_cast<int8_t>(ls - 32);
            }
        }
    }
}

// Fast inner-step loader for 256-col superblock types (ONLY loads qs[32B] per row via 100% async cp.async!).
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_load_sb256_qs(const char* we, size_t row_a, int nrows, int ffs, int row0,
                                                   int k_sb, int j, uint8_t* qs_st, int tid) {
    auto row_of = [&](int r) -> int {
        int gr = IS_GU ? ((r < IMMA_GU_OUT) ? (row0 + r) : (ffs + row0 + (r - IMMA_GU_OUT))) : (row0 + r);
        return (gr < nrows) ? gr : (nrows - 1);
    };
    if constexpr (TYPE == GGML_TYPE_Q4_K || TYPE == GGML_TYPE_Q5_K) {
        constexpr size_t kSbBytes = (TYPE == GGML_TYPE_Q4_K) ? 144u : 176u;
        constexpr int kQsOff = (TYPE == GGML_TYPE_Q4_K) ? 16 : 48;
        const size_t sb_off = static_cast<size_t>(k_sb >> 8) * kSbBytes + static_cast<size_t>(kQsOff + 32 * j);
        // 64 rows x 2 chunks of 16B = 128 chunks
        if (tid < 128) {
            const int r = tid >> 1;
            const int c = tid & 1;
            const uint8_t* src = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a + sb_off + c * 16;
            imma_cp16_cg(qs_st + r * 48 + c * 16, src);
        }
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        const size_t sb_off = static_cast<size_t>(k_sb >> 8) * 136u + static_cast<size_t>(8 + 32 * j);
        // 64 rows x 4 chunks of 8B = 256 chunks -> 1 cp.async.ca 8B per thread!
        const int r = tid >> 2;
        const int c = tid & 3;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a + sb_off + c * 8;
        imma_cp8_ca(qs_st + r * 48 + c * 8, src);
    }
}

// Non-superblock (32-element block) weight + pre-decoded scale loader for Q8_0, Q4_0, IQ4_NL, Q4_1, Q5_1.
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_load_w32_stage(const char* we, size_t row_a, int nrows, int ffs, int row0,
                                                    int k0, bool has_s1, uint8_t* w_st, float* ds_st, float* ms_st, int tid) {
    constexpr int kWS = imma_w_stride<TYPE>();
    auto row_of = [&](int r) -> int {
        int gr = IS_GU ? ((r < IMMA_GU_OUT) ? (row0 + r) : (ffs + row0 + (r - IMMA_GU_OUT))) : (row0 + r);
        return (gr < nrows) ? gr : (nrows - 1);
    };
    const int blk_idx = tid >> 1;
    const int r = blk_idx >> 1;
    const int s = blk_idx & 1;
    const int half = tid & 1;
    if (s != 0 && !has_s1) return;

    if constexpr (TYPE == GGML_TYPE_Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a +
                            static_cast<size_t>((k0 >> 5) + s) * 34u;
        if (half == 0) ds_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(imma_ld16(bp))));
        const uint8_t* qs = bp + 2 + half * 16;
        uint32_t* dst = reinterpret_cast<uint32_t*>(w_st + r * kWS + s * 32 + half * 16);
        dst[0] = imma_ld32_b2(qs + 0);
        dst[1] = imma_ld32_b2(qs + 4);
        dst[2] = imma_ld32_b2(qs + 8);
        dst[3] = imma_ld32_b2(qs + 12);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0 || TYPE == GGML_TYPE_IQ4_NL) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a +
                            static_cast<size_t>((k0 >> 5) + s) * 18u;
        if (half == 0) ds_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(imma_ld16(bp))));
        const uint8_t* qs = bp + 2 + half * 8;
        uint32_t* dst = reinterpret_cast<uint32_t*>(w_st + r * kWS + s * 16 + half * 8);
        dst[0] = imma_ld32_b2(qs + 0);
        dst[1] = imma_ld32_b2(qs + 4);
    } else if constexpr (TYPE == GGML_TYPE_Q4_1) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a +
                            static_cast<size_t>((k0 >> 5) + s) * 20u;
        if (half == 0) {
            const uint32_t dm = __ldg(reinterpret_cast<const uint32_t*>(bp));
            ds_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
            ms_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));
        }
        const uint8_t* qs = bp + 4 + half * 8;
        uint8_t* dst = w_st + r * kWS + s * 16 + half * 8;
        imma_cp4_ca(dst + 0, qs + 0);
        imma_cp4_ca(dst + 4, qs + 4);
    } else if constexpr (TYPE == GGML_TYPE_Q5_1) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(we) + static_cast<size_t>(row_of(r)) * row_a +
                            static_cast<size_t>((k0 >> 5) + s) * 24u;
        if (half == 0) {
            const uint2 dmqh = __ldg(reinterpret_cast<const uint2*>(bp));
            ds_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dmqh.x & 0xFFFFu)));
            ms_st[s * IMMA_BN + r] = __half2float(__ushort_as_half(static_cast<uint16_t>(dmqh.x >> 16)));
            *reinterpret_cast<uint32_t*>(w_st + r * kWS + 32 + s * 4) = dmqh.y;
        }
        const uint8_t* qs = bp + 8 + half * 8;
        imma_cp8_ca(w_st + r * kWS + s * 16 + half * 8, qs);
    }
}

// Decode 32 int8 weights (b0, b1) from SMEM for row `wrow` (scales already pre-decoded in s_ds/s_ms -> 0 shuffles!).
template <int TYPE>
__device__ __forceinline__ void imma_unpack_w_bits(int s, const uint8_t* w_st, const uint8_t* s_qh,
                                                   int wrow, int sb_in_256, int tig, uint32_t& b0, uint32_t& b1) {
    constexpr int kWS = imma_w_stride<TYPE>();
    const uint8_t* blk = w_st + wrow * kWS;
    if constexpr (TYPE == GGML_TYPE_Q4_K) {
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
        const int sh = s * 4;
        b0 = (raw0 >> sh) & 0x0F0F0F0Fu;
        b1 = (raw1 >> sh) & 0x0F0F0F0Fu;
    } else if constexpr (TYPE == GGML_TYPE_Q5_K) {
        const uint8_t* qhp = s_qh + wrow * 48;
        const uint32_t qh0 = *reinterpret_cast<const uint32_t*>(qhp + 4 * tig);
        const uint32_t qh1 = *reinterpret_cast<const uint32_t*>(qhp + 16 + 4 * tig);
        const uint32_t raw0 = *reinterpret_cast<const uint32_t*>(blk + 4 * tig);
        const uint32_t raw1 = *reinterpret_cast<const uint32_t*>(blk + 16 + 4 * tig);
        const int sh = s * 4;
        const uint32_t lo0 = (raw0 >> sh) & 0x0F0F0F0Fu;
        const uint32_t lo1 = (raw1 >> sh) & 0x0F0F0F0Fu;
        b0 = lo0 | (((qh0 >> sb_in_256) & 0x01010101u) << 4);
        b1 = lo1 | (((qh1 >> sb_in_256) & 0x01010101u) << 4);
    } else if constexpr (TYPE == GGML_TYPE_IQ4_XS) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
        const uint2 lu = imma_iq4nl_lut8(raw);
        b0 = lu.x;
        b1 = lu.y;
    } else if constexpr (TYPE == GGML_TYPE_Q8_0) {
        b0 = *reinterpret_cast<const uint32_t*>(blk + s * 32 + 4 * tig);
        b1 = *reinterpret_cast<const uint32_t*>(blk + s * 32 + 16 + 4 * tig);
    } else if constexpr (TYPE == GGML_TYPE_Q4_0) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
        const uint32_t lo = raw & 0x0F0F0F0Fu;
        const uint32_t hi = (raw >> 4) & 0x0F0F0F0Fu;
        b0 = ((lo | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
        b1 = ((hi | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
    } else if constexpr (TYPE == GGML_TYPE_IQ4_NL) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
        const uint2 lu = imma_iq4nl_lut8(raw);
        b0 = lu.x;
        b1 = lu.y;
    } else if constexpr (TYPE == GGML_TYPE_Q4_1) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
        b0 = raw & 0x0F0F0F0Fu;
        b1 = (raw >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (TYPE == GGML_TYPE_Q5_1) {
        const uint32_t qh = *reinterpret_cast<const uint32_t*>(blk + 32 + s * 4);
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(blk + s * 16 + 4 * tig);
        b0 = (raw & 0x0F0F0F0Fu) | mm_spread4(qh >> (4 * tig));
        b1 = ((raw >> 4) & 0x0F0F0F0Fu) | mm_spread4(qh >> (16 + 4 * tig));
    }
}

// Superblock-256 pure-int32 sub-block accumulate (Q4_K, Q5_K, IQ4_XS):
// ZERO FFMA, ZERO FMUL, ZERO I2F, ZERO SHFL, ZERO ad/as loads inside all 8 sub-blocks!
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_moe_sub_step_sb256(int s, uint32_t ahi_addr, uint32_t alo_addr,
                                                        const uint8_t* w_st, const uint8_t* s_qh,
                                                        const int8_t* sc_row, int sb_in_256,
                                                        int n_tok, int wm, int wn, int group, int tig,
                                                        int a_row, int a_col,
                                                        int (&acc_hi)[IMMA_MT][2][4], int (&acc_lo)[IMMA_MT][2][4]) {
    const int tok_base = wm * (IMMA_MT * 16);
    if (tok_base >= n_tok) return;

    uint32_t b0[2], b1[2];
    int sc_x[2], sc_y[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int wrow_base = IS_GU ? (r * IMMA_GU_OUT + wn * 8) : (wn * 16 + r * 8);
        imma_unpack_w_bits<TYPE>(s, w_st, s_qh, wrow_base + group, sb_in_256, tig, b0[r], b1[r]);
        const uint16_t pair = *reinterpret_cast<const uint16_t*>(sc_row + wrow_base + 2 * tig);
        sc_x[r] = static_cast<int>(static_cast<int8_t>(pair & 0xFFu));
        sc_y[r] = static_cast<int>(static_cast<int8_t>(pair >> 8));
    }

#pragma unroll
    for (int mt = 0; mt < IMMA_MT; ++mt) {
        const int mt_tok = tok_base + mt * 16;
        if (mt_tok >= n_tok) break;
        const uint32_t off_a = static_cast<uint32_t>(imma_sw64(mt_tok + a_row, s * 32 + a_col));
        uint32_t a0, a1, a2, a3;
        imma_ldmatrix_x4(a0, a1, a2, a3, ahi_addr + off_a);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int ih0, ih1, ih2, ih3;
            imma_mma_s8_k32_zero(ih0, ih1, ih2, ih3, a0, a1, a2, a3, b0[r], b1[r]);
            acc_hi[mt][r][0] += sc_x[r] * ih0;
            acc_hi[mt][r][1] += sc_y[r] * ih1;
            acc_hi[mt][r][2] += sc_x[r] * ih2;
            acc_hi[mt][r][3] += sc_y[r] * ih3;
        }
        imma_ldmatrix_x4(a0, a1, a2, a3, alo_addr + off_a);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int il0, il1, il2, il3;
            imma_mma_s8_k32_zero(il0, il1, il2, il3, a0, a1, a2, a3, b0[r], b1[r]);
            acc_lo[mt][r][0] += sc_x[r] * il0;
            acc_lo[mt][r][1] += sc_y[r] * il1;
            acc_lo[mt][r][2] += sc_x[r] * il2;
            acc_lo[mt][r][3] += sc_y[r] * il3;
        }
    }
}

// Block-32 sub-block accumulate (Q8_0, Q4_0, IQ4_NL, Q4_1, Q5_1):
// Exact int32 `(ih << 8) + il` -> single I2F + single FFMA into sub_acc (3x fewer FFMAs, 0 FMULs)!
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_moe_sub_step_b32(int s, uint32_t ahi_addr, uint32_t alo_addr,
                                                      const int32_t* as_st, const uint8_t* w_st,
                                                      const float* ds_row, const float* ms_row,
                                                      int n_tok, int wm, int wn, int group, int tig,
                                                      int a_row, int a_col, float (&sub_acc)[IMMA_MT][2][4]) {
    constexpr bool kHasMin = imma_has_min<TYPE>();
    const int tok_base = wm * (IMMA_MT * 16);
    if (tok_base >= n_tok) return;

    uint32_t b0[2], b1[2];
    float ds_x[2], ds_y[2];
    float ms_x[2], ms_y[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int wrow_base = IS_GU ? (r * IMMA_GU_OUT + wn * 8) : (wn * 16 + r * 8);
        imma_unpack_w_bits<TYPE>(s, w_st, nullptr, wrow_base + group, s, tig, b0[r], b1[r]);
        const float2 ds2 = *reinterpret_cast<const float2*>(ds_row + wrow_base + 2 * tig);
        ds_x[r] = ds2.x;
        ds_y[r] = ds2.y;
        if constexpr (kHasMin) {
            const float2 ms2 = *reinterpret_cast<const float2*>(ms_row + wrow_base + 2 * tig);
            ms_x[r] = ms2.x;
            ms_y[r] = ms2.y;
        }
    }

#pragma unroll
    for (int mt = 0; mt < IMMA_MT; ++mt) {
        const int mt_tok = tok_base + mt * 16;
        if (mt_tok >= n_tok) break;
        const uint32_t off_a = static_cast<uint32_t>(imma_sw64(mt_tok + a_row, s * 32 + a_col));
        uint32_t a0, a1, a2, a3;
        imma_ldmatrix_x4(a0, a1, a2, a3, ahi_addr + off_a);
        int ih[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            imma_mma_s8_k32_zero(ih[r][0], ih[r][1], ih[r][2], ih[r][3], a0, a1, a2, a3, b0[r], b1[r]);
        }
        imma_ldmatrix_x4(a0, a1, a2, a3, alo_addr + off_a);

        float as0 = 0.0f, as1 = 0.0f;
        if constexpr (kHasMin) {
            as0 = __int2float_rn(as_st[(mt_tok + group) * 2 + s]);
            as1 = __int2float_rn(as_st[(mt_tok + group + 8) * 2 + s]);
        }

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int il0, il1, il2, il3;
            imma_mma_s8_k32_zero(il0, il1, il2, il3, a0, a1, a2, a3, b0[r], b1[r]);

            sub_acc[mt][r][0] = fmaf(ds_x[r], __int2float_rn((ih[r][0] << 8) + il0), sub_acc[mt][r][0]);
            sub_acc[mt][r][1] = fmaf(ds_y[r], __int2float_rn((ih[r][1] << 8) + il1), sub_acc[mt][r][1]);
            sub_acc[mt][r][2] = fmaf(ds_x[r], __int2float_rn((ih[r][2] << 8) + il2), sub_acc[mt][r][2]);
            sub_acc[mt][r][3] = fmaf(ds_y[r], __int2float_rn((ih[r][3] << 8) + il3), sub_acc[mt][r][3]);
            if constexpr (kHasMin) {
                sub_acc[mt][r][0] = fmaf(ms_x[r], as0, sub_acc[mt][r][0]);
                sub_acc[mt][r][1] = fmaf(ms_y[r], as0, sub_acc[mt][r][1]);
                sub_acc[mt][r][2] = fmaf(ms_x[r], as1, sub_acc[mt][r][2]);
                sub_acc[mt][r][3] = fmaf(ms_y[r], as1, sub_acc[mt][r][3]);
            }
        }
    }
}

// Shared K-loop driver for both GU (IS_GU=true) and Down (IS_GU=false):
//   - Superblock-256 types (Q4_K, Q5_K, IQ4_XS): pure int32 IMAD across all 8 sub-blocks, 1 FP32 flush per 256 cols!
//   - Block-32 types (Q8_0, Q4_0, IQ4_NL, Q4_1, Q5_1): int32 `(ih << 8) + il` + 1 FFMA + per-256 ad flush!
//   - When split_k (jb.n <= 32 && w.ncols % 128 == 0): wm=0 and wm=1 split K 2-way on tokens 0..31 (0 idle warps, 2x fewer barriers)!
template <int TYPE, bool IS_GU>
__device__ __forceinline__ void imma_moe_kloop(const MoeW& w, const BigJob& jb, int ffs, int row0,
                                               const int8_t* x_hi, const int8_t* x_lo,
                                               const float* x_d, const int32_t* x_s,
                                               uint8_t* smem_base, bool split_k, float (&acc)[IMMA_MT][2][4]) {
    constexpr bool kSb256 = imma_is_sb256<TYPE>();
    constexpr bool kHasMin = imma_has_min<TYPE>();
    constexpr size_t kAStage = static_cast<size_t>(IMMA_BM) * IMMA_BK;
    constexpr size_t kWStage = static_cast<size_t>(IMMA_BN) * static_cast<size_t>(imma_w_stride<TYPE>());

    uint8_t* s_ahi = smem_base;
    uint8_t* s_alo = s_ahi + 2u * kAStage;
    uint8_t* s_w = s_alo + 2u * kAStage;

    const int tid = static_cast<int>(threadIdx.x);
    const int n = jb.n;
    const int nb32 = w.ncols >> 5;
    const int nb256 = (w.ncols + 255) >> 8;
    const char* we = moe_expert(w, jb.w);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1 (2 warps in M, or 2 K-halves when split_k)
    const int wn = warp & 3;     // 0..3 (4 warps in N -> 64 output rows per CTA, 2-3 CTAs/SM!)
    const int eff_wm = split_k ? 0 : wm;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = (lane >> 4) * 16;

    auto load_a_q = [&](int st, int k0, bool has_s1) {
        uint8_t* ahi_st = s_ahi + st * kAStage;
        uint8_t* alo_st = s_alo + st * kAStage;
        constexpr int kAChunks = IMMA_BM * 4;
#pragma unroll
        for (int i = tid; i < kAChunks; i += IMMA_THREADS) {
            const int r = i >> 2;
            const int c16 = i & 3;
            if (r < n && (kSb256 || c16 < 2 || has_s1)) {
                const size_t goff = static_cast<size_t>(jb.y[r]) * w.ncols + k0 + c16 * 16;
                const int soff = imma_sw64(r, c16 * 16);
                imma_cp16_cg(ahi_st + soff, x_hi + goff);
                imma_cp16_cg(alo_st + soff, x_lo + goff);
            }
        }
    };

    if constexpr (kSb256) {
        uint8_t* p_cur = s_w + 2u * kWStage;
        uint8_t* s_qh = (TYPE == GGML_TYPE_Q5_K) ? p_cur : nullptr;
        if constexpr (TYPE == GGML_TYPE_Q5_K) p_cur += static_cast<size_t>(IMMA_BN) * 48u;
        float* s_ad = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(IMMA_BM) * sizeof(float);
        int32_t* s_as256 = kHasMin ? reinterpret_cast<int32_t*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(IMMA_BM) * static_cast<size_t>(IMMA_AS_STRIDE) * sizeof(int32_t);
        float* s_dw = reinterpret_cast<float*>(p_cur);
        p_cur += static_cast<size_t>(IMMA_BN) * sizeof(float);
        float* s_dmw = kHasMin ? reinterpret_cast<float*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(IMMA_BN) * sizeof(float);
        uint2* s_m_u2 = kHasMin ? reinterpret_cast<uint2*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += static_cast<size_t>(IMMA_BN) * sizeof(uint2);
        int8_t* s_sc = reinterpret_cast<int8_t*>(p_cur);

        for (int k_sb = 0; k_sb < w.ncols; k_sb += 256) {
            imma_load_sb256_hdr<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k_sb, jb, nb256, nb32,
                                             x_d, x_s, s_dw, s_dmw, s_sc, s_m_u2, s_qh, s_ad, s_as256, tid);
            int acc_hi[IMMA_MT][2][4];
            int acc_lo[IMMA_MT][2][4];
#pragma unroll
            for (int mt = 0; mt < IMMA_MT; ++mt)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    acc_hi[mt][r][0] = acc_hi[mt][r][1] = acc_hi[mt][r][2] = acc_hi[mt][r][3] = 0;
                    acc_lo[mt][r][0] = acc_lo[mt][r][1] = acc_lo[mt][r][2] = acc_lo[mt][r][3] = 0;
                }

            if (split_k) {
                // 2-way K-split for small jobs (n <= 32): wm=0 runs j={0,2}, wm=1 runs j={1,3} concurrently!
                for (int pair = 0; pair < 2; ++pair) {
                    const int j0 = pair * 2;
                    load_a_q(0, k_sb + j0 * 64, true);
                    load_a_q(1, k_sb + (j0 + 1) * 64, true);
                    imma_load_sb256_qs<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k_sb, j0, s_w, tid);
                    imma_load_sb256_qs<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k_sb, j0 + 1, s_w + kWStage, tid);
                    imma_cp_commit();
                    imma_cp_wait<0>();
                    __syncthreads();

                    const int j_my = j0 + wm;
                    const uint32_t ahi_addr = imma_smem_addr(s_ahi + wm * kAStage);
                    const uint32_t alo_addr = imma_smem_addr(s_alo + wm * kAStage);
                    const uint8_t* w_st = s_w + wm * kWStage;
#pragma unroll 1
                    for (int s = 0; s < 2; ++s) {
                        const int sb_idx = 2 * j_my + s;
                        imma_moe_sub_step_sb256<TYPE, IS_GU>(s, ahi_addr, alo_addr, w_st, s_qh,
                                                             s_sc + sb_idx * IMMA_BN, sb_idx,
                                                             n, 0, wn, group, tig, a_row, a_col, acc_hi, acc_lo);
                    }
                    if (pair == 0) __syncthreads();
                }
            } else {
                load_a_q(0, k_sb, true);
                imma_load_sb256_qs<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k_sb, 0, s_w, tid);
                imma_cp_commit();
                imma_cp_wait<0>();
                __syncthreads();

#pragma unroll 1
                for (int j = 0; j < 4; ++j) {
                    const int st = j & 1;
                    if (j + 1 < 4) {
                        load_a_q(st ^ 1, k_sb + (j + 1) * 64, true);
                        imma_load_sb256_qs<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k_sb, j + 1, s_w + (st ^ 1) * kWStage, tid);
                        imma_cp_commit();
                    }

                    const uint32_t ahi_addr = imma_smem_addr(s_ahi + st * kAStage);
                    const uint32_t alo_addr = imma_smem_addr(s_alo + st * kAStage);
                    const uint8_t* w_st = s_w + st * kWStage;

#pragma unroll 1
                    for (int s = 0; s < 2; ++s) {
                        const int sb_idx = 2 * j + s;
                        imma_moe_sub_step_sb256<TYPE, IS_GU>(s, ahi_addr, alo_addr, w_st, s_qh,
                                                             s_sc + sb_idx * IMMA_BN, sb_idx,
                                                             n, wm, wn, group, tig, a_row, a_col, acc_hi, acc_lo);
                    }

                    if (j + 1 < 4) {
                        imma_cp_wait<0>();
                        __syncthreads();
                    }
                }
            }

            // Single FP32 conversion & scaling ONCE per 256 elements (0-conflict LDS.128 on s_as256 + LDS.64 on s_m_u2!)
            const int tok_base = eff_wm * (IMMA_MT * 16);
            if (tok_base < n) {
                float d_x[2], d_y[2], dm_x[2], dm_y[2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int wrow_base = IS_GU ? (r * IMMA_GU_OUT + wn * 8) : (wn * 16 + r * 8);
                    const float2 d2 = *reinterpret_cast<const float2*>(s_dw + wrow_base + 2 * tig);
                    d_x[r] = d2.x;
                    d_y[r] = d2.y;
                    if constexpr (kHasMin) {
                        const float2 dm2 = *reinterpret_cast<const float2*>(s_dmw + wrow_base + 2 * tig);
                        dm_x[r] = dm2.x * IMMA_INV256;
                        dm_y[r] = dm2.y * IMMA_INV256;
                    }
                }
#pragma unroll
                for (int mt = 0; mt < IMMA_MT; ++mt) {
                    const int mt_tok = tok_base + mt * 16;
                    if (mt_tok >= n) break;
                    const float ad0 = s_ad[mt_tok + group];
                    const float ad1 = s_ad[mt_tok + group + 8];
                    int4 s0a{}, s0b{}, s1a{}, s1b{};
                    if constexpr (kHasMin) {
                        const int32_t* as0p = s_as256 + (mt_tok + group) * IMMA_AS_STRIDE;
                        const int32_t* as1p = s_as256 + (mt_tok + group + 8) * IMMA_AS_STRIDE;
                        s0a = *reinterpret_cast<const int4*>(as0p);
                        s0b = *reinterpret_cast<const int4*>(as0p + 4);
                        s1a = *reinterpret_cast<const int4*>(as1p);
                        s1b = *reinterpret_cast<const int4*>(as1p + 4);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float m0f = 0.0f, m1f = 0.0f, m2f = 0.0f, m3f = 0.0f;
                        if constexpr (kHasMin) {
                            const int wrow_base = IS_GU ? (r * IMMA_GU_OUT + wn * 8) : (wn * 16 + r * 8);
                            const int col_m = wrow_base + 2 * tig;
                            const uint2 mx = s_m_u2[col_m];
                            const uint2 my = s_m_u2[col_m + 1];
                            auto dot_m = [&](uint2 mv, int4 a, int4 b) -> int {
                                if (!split_k) {
                                    return static_cast<int>(mv.x & 0xFFu) * a.x +
                                           static_cast<int>((mv.x >> 8) & 0xFFu) * a.y +
                                           static_cast<int>((mv.x >> 16) & 0xFFu) * a.z +
                                           static_cast<int>(mv.x >> 24) * a.w +
                                           static_cast<int>(mv.y & 0xFFu) * b.x +
                                           static_cast<int>((mv.y >> 8) & 0xFFu) * b.y +
                                           static_cast<int>((mv.y >> 16) & 0xFFu) * b.z +
                                           static_cast<int>(mv.y >> 24) * b.w;
                                } else if (wm == 0) {
                                    return static_cast<int>(mv.x & 0xFFu) * a.x +
                                           static_cast<int>((mv.x >> 8) & 0xFFu) * a.y +
                                           static_cast<int>(mv.y & 0xFFu) * b.x +
                                           static_cast<int>((mv.y >> 8) & 0xFFu) * b.y;
                                } else {
                                    return static_cast<int>((mv.x >> 16) & 0xFFu) * a.z +
                                           static_cast<int>(mv.x >> 24) * a.w +
                                           static_cast<int>((mv.y >> 16) & 0xFFu) * b.z +
                                           static_cast<int>(mv.y >> 24) * b.w;
                                }
                            };
                            m0f = dm_x[r] * __int2float_rn(dot_m(mx, s0a, s0b));
                            m1f = dm_y[r] * __int2float_rn(dot_m(my, s0a, s0b));
                            m2f = dm_x[r] * __int2float_rn(dot_m(mx, s1a, s1b));
                            m3f = dm_y[r] * __int2float_rn(dot_m(my, s1a, s1b));
                        }
                        const float v0 = fmaf(d_x[r], fmaf(IMMA_INV256, __int2float_rn(acc_lo[mt][r][0]), __int2float_rn(acc_hi[mt][r][0])), m0f);
                        const float v1 = fmaf(d_y[r], fmaf(IMMA_INV256, __int2float_rn(acc_lo[mt][r][1]), __int2float_rn(acc_hi[mt][r][1])), m1f);
                        const float v2 = fmaf(d_x[r], fmaf(IMMA_INV256, __int2float_rn(acc_lo[mt][r][2]), __int2float_rn(acc_hi[mt][r][2])), m2f);
                        const float v3 = fmaf(d_y[r], fmaf(IMMA_INV256, __int2float_rn(acc_lo[mt][r][3]), __int2float_rn(acc_hi[mt][r][3])), m3f);
                        acc[mt][r][0] = fmaf(ad0, v0, acc[mt][r][0]);
                        acc[mt][r][1] = fmaf(ad0, v1, acc[mt][r][1]);
                        acc[mt][r][2] = fmaf(ad1, v2, acc[mt][r][2]);
                        acc[mt][r][3] = fmaf(ad1, v3, acc[mt][r][3]);
                    }
                }
            }
            if (k_sb + 256 < w.ncols) __syncthreads();
        }
    } else {
        uint8_t* p_cur = s_w + 2u * kWStage;
        int32_t* s_as = kHasMin ? reinterpret_cast<int32_t*>(p_cur) : nullptr;
        if constexpr (kHasMin) p_cur += 2u * static_cast<size_t>(IMMA_BM) * 2u * sizeof(int32_t);
        float* s_ds = reinterpret_cast<float*>(p_cur);
        float* s_ms = kHasMin ? (s_ds + 4u * IMMA_BN) : nullptr;

        auto load_as = [&](int st, int k0, bool has_s1) {
            if constexpr (kHasMin) {
                int32_t* as_st = s_as + st * (IMMA_BM * 2);
                if (tid < IMMA_BM) {
                    if (tid < n) {
                        const size_t boff = static_cast<size_t>(jb.y[tid]) * nb32 + (k0 >> 5);
                        if ((nb32 & 1) == 0) {
                            imma_cp8_ca_f2(as_st + tid * 2, x_s + boff);
                        } else {
                            as_st[tid * 2] = __ldg(x_s + boff);
                            as_st[tid * 2 + 1] = has_s1 ? __ldg(x_s + boff + 1) : 0;
                        }
                    } else {
                        as_st[tid * 2] = 0;
                        as_st[tid * 2 + 1] = 0;
                    }
                }
            }
        };

        float sub_acc[IMMA_MT][2][4];
#pragma unroll
        for (int mt = 0; mt < IMMA_MT; ++mt)
#pragma unroll
            for (int r = 0; r < 2; ++r)
                sub_acc[mt][r][0] = sub_acc[mt][r][1] = sub_acc[mt][r][2] = sub_acc[mt][r][3] = 0.0f;

        const int nkt = (w.ncols + IMMA_BK - 1) >> 6;
        if (split_k) {
            // 2-way K-split for small jobs (n <= 32, ncols % 128 == 0): loads kt & kt+1 together, wm=0/1 run concurrently!
            for (int kt = 0; kt < nkt; kt += 2) {
                const int k0 = kt * IMMA_BK;
                const int k1 = k0 + IMMA_BK;
                load_a_q(0, k0, true);
                load_a_q(1, k1, true);
                load_as(0, k0, true);
                load_as(1, k1, true);
                imma_load_w32_stage<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k0, true, s_w, s_ds, s_ms, tid);
                imma_load_w32_stage<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, k1, true,
                                                 s_w + kWStage, s_ds + 2 * IMMA_BN, kHasMin ? (s_ms + 2 * IMMA_BN) : nullptr, tid);
                imma_cp_commit();
                imma_cp_wait<0>();
                __syncthreads();

                const uint32_t ahi_addr = imma_smem_addr(s_ahi + wm * kAStage);
                const uint32_t alo_addr = imma_smem_addr(s_alo + wm * kAStage);
                const int32_t* as_st = kHasMin ? (s_as + wm * (IMMA_BM * 2)) : nullptr;
                const uint8_t* w_st = s_w + wm * kWStage;
                const float* ds_st = s_ds + wm * (2 * IMMA_BN);
                const float* ms_st = kHasMin ? (s_ms + wm * (2 * IMMA_BN)) : nullptr;

#pragma unroll 1
                for (int s = 0; s < 2; ++s) {
                    imma_moe_sub_step_b32<TYPE, IS_GU>(s, ahi_addr, alo_addr, as_st, w_st,
                                                       ds_st + s * IMMA_BN, kHasMin ? (ms_st + s * IMMA_BN) : nullptr,
                                                       n, 0, wn, group, tig, a_row, a_col, sub_acc);
                }

                if (((kt & 2) == 2) || (kt + 2 >= nkt)) {
                    const int g = kt >> 2;
#pragma unroll
                    for (int mt = 0; mt < IMMA_MT; ++mt) {
                        const int mt_tok = mt * 16;
                        if (mt_tok >= n) break;
                        const int t0_i = mt_tok + group;
                        const int t1_i = mt_tok + group + 8;
                        const float ad0 = (t0_i < n) ? (__ldg(x_d + static_cast<size_t>(jb.y[t0_i]) * nb256 + g) * IMMA_INV256) : 0.0f;
                        const float ad1 = (t1_i < n) ? (__ldg(x_d + static_cast<size_t>(jb.y[t1_i]) * nb256 + g) * IMMA_INV256) : 0.0f;
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            acc[mt][r][0] = fmaf(ad0, sub_acc[mt][r][0], acc[mt][r][0]);
                            acc[mt][r][1] = fmaf(ad0, sub_acc[mt][r][1], acc[mt][r][1]);
                            acc[mt][r][2] = fmaf(ad1, sub_acc[mt][r][2], acc[mt][r][2]);
                            acc[mt][r][3] = fmaf(ad1, sub_acc[mt][r][3], acc[mt][r][3]);
                            sub_acc[mt][r][0] = sub_acc[mt][r][1] = sub_acc[mt][r][2] = sub_acc[mt][r][3] = 0.0f;
                        }
                    }
                }
                if (kt + 2 < nkt) __syncthreads();
            }
        } else {
            load_a_q(0, 0, 32 < w.ncols);
            load_as(0, 0, 32 < w.ncols);
            imma_load_w32_stage<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, 0, 32 < w.ncols,
                                             s_w, s_ds, s_ms, tid);
            imma_cp_commit();
            imma_cp_wait<0>();
            __syncthreads();

            for (int kt = 0; kt < nkt; ++kt) {
                const int k0 = kt * IMMA_BK;
                const int st = kt & 1;
                const bool has_next = (kt + 1 < nkt);
                if (has_next) {
                    const int kn = k0 + IMMA_BK;
                    const bool hn1 = (kn + 32 < w.ncols);
                    load_a_q(st ^ 1, kn, hn1);
                    load_as(st ^ 1, kn, hn1);
                    imma_load_w32_stage<TYPE, IS_GU>(we, w.row_a, w.nrows, ffs, row0, kn, hn1,
                                                     s_w + (st ^ 1) * kWStage,
                                                     s_ds + (st ^ 1) * (2 * IMMA_BN),
                                                     kHasMin ? (s_ms + (st ^ 1) * (2 * IMMA_BN)) : nullptr, tid);
                    imma_cp_commit();
                }

                const uint32_t ahi_addr = imma_smem_addr(s_ahi + st * kAStage);
                const uint32_t alo_addr = imma_smem_addr(s_alo + st * kAStage);
                const int32_t* as_st = kHasMin ? (s_as + st * (IMMA_BM * 2)) : nullptr;
                const uint8_t* w_st = s_w + st * kWStage;
                const float* ds_st = s_ds + st * (2 * IMMA_BN);
                const float* ms_st = kHasMin ? (s_ms + st * (2 * IMMA_BN)) : nullptr;

                const int nsub = (k0 + 32 < w.ncols) ? 2 : 1;
#pragma unroll 1
                for (int s = 0; s < nsub; ++s) {
                    imma_moe_sub_step_b32<TYPE, IS_GU>(s, ahi_addr, alo_addr, as_st, w_st,
                                                       ds_st + s * IMMA_BN, kHasMin ? (ms_st + s * IMMA_BN) : nullptr,
                                                       n, wm, wn, group, tig, a_row, a_col, sub_acc);
                }

                // Flush per-256 activation scale ONCE every 4 stages (or last stage)
                if (((kt & 3) == 3) || !has_next) {
                    const int g = kt >> 2;
                    const int tok_base = wm * (IMMA_MT * 16);
                    if (tok_base < n) {
#pragma unroll
                        for (int mt = 0; mt < IMMA_MT; ++mt) {
                            const int mt_tok = tok_base + mt * 16;
                            if (mt_tok >= n) break;
                            const int t0_i = mt_tok + group;
                            const int t1_i = mt_tok + group + 8;
                            const float ad0 = (t0_i < n) ? (__ldg(x_d + static_cast<size_t>(jb.y[t0_i]) * nb256 + g) * IMMA_INV256) : 0.0f;
                            const float ad1 = (t1_i < n) ? (__ldg(x_d + static_cast<size_t>(jb.y[t1_i]) * nb256 + g) * IMMA_INV256) : 0.0f;
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                acc[mt][r][0] = fmaf(ad0, sub_acc[mt][r][0], acc[mt][r][0]);
                                acc[mt][r][1] = fmaf(ad0, sub_acc[mt][r][1], acc[mt][r][1]);
                                acc[mt][r][2] = fmaf(ad1, sub_acc[mt][r][2], acc[mt][r][2]);
                                acc[mt][r][3] = fmaf(ad1, sub_acc[mt][r][3], acc[mt][r][3]);
                                sub_acc[mt][r][0] = sub_acc[mt][r][1] = sub_acc[mt][r][2] = sub_acc[mt][r][3] = 0.0f;
                            }
                        }
                    }
                }

                if (has_next) {
                    imma_cp_wait<0>();
                    __syncthreads();
                }
            }
        }
    }
}

// Fused MoE Gate+Up + SwiGLU -> FP32 h_f32 (ZERO p.gu, ZERO k_swiglu_h16, 2-3 CTAs/SM + 2-way K-split for n <= 32!)
template <int TYPE>
__global__ void __launch_bounds__(IMMA_THREADS, (IMMA_BM == 64 && !imma_is_sb256<TYPE>()) ? 3 : 2)
k_moe_gu_swiglu_imma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                     const int8_t* __restrict__ x_hi, const int8_t* __restrict__ x_lo,
                     const float* __restrict__ x_d, const int32_t* __restrict__ x_s,
                     float* __restrict__ h_f32) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ji = static_cast<int>(blockIdx.y);
    if (ji >= *njobs) return;

    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n;
    if (n <= 0) return;

    extern __shared__ __align__(128) uint8_t imma_gu_smem[];
    const int ffs = w.nrows >> 1;
    const int row0 = static_cast<int>(blockIdx.x) * IMMA_GU_OUT;
    const bool split_k = (n <= 32) && ((w.ncols & 127) == 0) && (IMMA_BM == 64);

    float acc[IMMA_MT][2][4];
#pragma unroll
    for (int mt = 0; mt < IMMA_MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;

    imma_moe_kloop<TYPE, true>(w, jb, ffs, row0, x_hi, x_lo, x_d, x_s, imma_gu_smem, split_k, acc);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    if (split_k) {
        // Reduce the 2 K-halves (wm=0 in rows 0..31, wm=1 in rows 32..63) through reused SMEM [64][68]
        __syncthreads();
        constexpr int kOSt = IMMA_BN + 4;
        float* s_o = reinterpret_cast<float*>(imma_gu_smem);
        const int c0 = wn * 8 + 2 * tig;
#pragma unroll
        for (int mt = 0; mt < IMMA_MT; ++mt) {
            const int ta = mt * 16 + group;
            const int tb = ta + 8;
            if (ta < n) {
                s_o[(wm * 32 + ta) * kOSt + c0]                 = acc[mt][0][0];
                s_o[(wm * 32 + ta) * kOSt + c0 + 1]             = acc[mt][0][1];
                s_o[(wm * 32 + ta) * kOSt + IMMA_GU_OUT + c0]   = acc[mt][1][0];
                s_o[(wm * 32 + ta) * kOSt + IMMA_GU_OUT + c0 + 1] = acc[mt][1][1];
            }
            if (tb < n) {
                s_o[(wm * 32 + tb) * kOSt + c0]                 = acc[mt][0][2];
                s_o[(wm * 32 + tb) * kOSt + c0 + 1]             = acc[mt][0][3];
                s_o[(wm * 32 + tb) * kOSt + IMMA_GU_OUT + c0]   = acc[mt][1][2];
                s_o[(wm * 32 + tb) * kOSt + IMMA_GU_OUT + c0 + 1] = acc[mt][1][3];
            }
        }
        __syncthreads();
        for (int j = warp; j < n; j += (IMMA_THREADS / 32)) {
            if (row0 + lane < ffs) {
                const float g = s_o[j * kOSt + lane] + s_o[(32 + j) * kOSt + lane];
                const float u = s_o[j * kOSt + IMMA_GU_OUT + lane] + s_o[(32 + j) * kOSt + IMMA_GU_OUT + lane];
                h_f32[static_cast<size_t>(jb.out[j]) * ffs + row0 + lane] = silu_(g) * u;
            }
        }
    } else {
        // Direct coalesced float2 SwiGLU write into h_f32[p * ffs + row0 + c] (0 SMEM, 0 shuffles, 0 syncthreads!)
        const int tok_base = wm * (IMMA_MT * 16);
        const int col = row0 + wn * 8 + 2 * tig;
        if (col < ffs) {
#pragma unroll
            for (int mt = 0; mt < IMMA_MT; ++mt) {
                const int ta = tok_base + mt * 16 + group;
                const int tb = ta + 8;
                if (ta < n) {
                    const float v0 = silu_(acc[mt][0][0]) * acc[mt][1][0];
                    const float v1 = silu_(acc[mt][0][1]) * acc[mt][1][1];
                    *reinterpret_cast<float2*>(h_f32 + static_cast<size_t>(jb.out[ta]) * ffs + col) = make_float2(v0, v1);
                }
                if (tb < n) {
                    const float v2 = silu_(acc[mt][0][2]) * acc[mt][1][2];
                    const float v3 = silu_(acc[mt][0][3]) * acc[mt][1][3];
                    *reinterpret_cast<float2*>(h_f32 + static_cast<size_t>(jb.out[tb]) * ffs + col) = make_float2(v2, v3);
                }
            }
        }
    }
#else
    (void) w; (void) jobs; (void) njobs;
    (void) x_hi; (void) x_lo; (void) x_d; (void) x_s; (void) h_f32;
#endif
}

// Fused MoE Down + Weighted Scatter-Add directly into L2-resident bo_f (ZERO p.part, 2-3 CTAs/SM + 2-way K-split for n <= 32!)
template <int TYPE>
__global__ void __launch_bounds__(IMMA_THREADS, (IMMA_BM == 64 && !imma_is_sb256<TYPE>()) ? 3 : 2)
k_moe_down_scatter_imma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                        const int8_t* __restrict__ h_hi, const int8_t* __restrict__ h_lo,
                        const float* __restrict__ h_d, const int32_t* __restrict__ h_s,
                        const float* __restrict__ topw, int topk, float* __restrict__ bo_f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ji = static_cast<int>(blockIdx.y);
    if (ji >= *njobs) return;

    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n;
    if (n <= 0) return;

    extern __shared__ __align__(128) uint8_t imma_gu_smem[];
    const int row0 = static_cast<int>(blockIdx.x) * IMMA_BN;
    const bool split_k = (n <= 32) && ((w.ncols & 127) == 0) && (IMMA_BM == 64);

    float acc[IMMA_MT][2][4];
#pragma unroll
    for (int mt = 0; mt < IMMA_MT; ++mt)
#pragma unroll
        for (int r = 0; r < 2; ++r)
            acc[mt][r][0] = acc[mt][r][1] = acc[mt][r][2] = acc[mt][r][3] = 0.0f;

    imma_moe_kloop<TYPE, false>(w, jb, 0, row0, h_hi, h_lo, h_d, h_s, imma_gu_smem, split_k, acc);

    // Coalesced weighted scatter-add into L2-resident bo_f[tok * nrows + row] via reused SMEM [IMMA_BM][68]
    __syncthreads();
    constexpr int kOSt = IMMA_BN + 4;
    float* s_o = reinterpret_cast<float*>(imma_gu_smem);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int group = lane >> 2;
    const int tig = lane & 3;
    const int tok_base = split_k ? 0 : (wm * (IMMA_MT * 16));
    const int dst_row_off = split_k ? (wm * 32) : 0;
#pragma unroll
    for (int mt = 0; mt < IMMA_MT; ++mt) {
        const int ta = tok_base + mt * 16 + group;
        const int tb = ta + 8;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int c0 = wn * 16 + r * 8 + 2 * tig;
            if (ta < n) {
                s_o[(dst_row_off + ta) * kOSt + c0]     = acc[mt][r][0];
                s_o[(dst_row_off + ta) * kOSt + c0 + 1] = acc[mt][r][1];
            }
            if (tb < n) {
                s_o[(dst_row_off + tb) * kOSt + c0]     = acc[mt][r][2];
                s_o[(dst_row_off + tb) * kOSt + c0 + 1] = acc[mt][r][3];
            }
        }
    }
    __syncthreads();

    for (int j = warp; j < n; j += (IMMA_THREADS / 32)) {
        const int p = jb.out[j];
        const int tok = p / topk;
        const float wt = topw[p];
        float* dst = bo_f + static_cast<size_t>(tok) * w.nrows + row0;
        const float* src0 = s_o + j * kOSt;
        const float* src1 = s_o + (32 + j) * kOSt;
#pragma unroll
        for (int off = 0; off < IMMA_BN; off += 32) {
            if (row0 + off + lane < w.nrows) {
                const float v = split_k ? (src0[off + lane] + src1[off + lane]) : src0[off + lane];
                atomicAdd(dst + off + lane, wt * v);
            }
        }
    }
#else
    (void) w; (void) jobs; (void) njobs;
    (void) h_hi; (void) h_lo; (void) h_d; (void) h_s;
    (void) topw; (void) topk; (void) bo_f;
#endif
}

// Fused FP16->FP32 HMMA (with ldmatrix.x4) for exotic i-quant types (IQ3_S, IQ3_XXS, IQ2_S):
// Zero-p.gu (fuses SwiGLU -> h16) and Zero-p.part (fuses topw * down -> atomicAdd bo_f).
template <int TYPE>
__global__ void __launch_bounds__(MM_THREADS)
k_moe_gu_swiglu_hmma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                     const __half* __restrict__ x, int ldx, __half* __restrict__ h16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MM_NT = PF_JOB / 16;
    constexpr int WR = 2, WT = 2, TT = MM_NT / WT, LO = 16 * TT;
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ __align__(32) __half smem[];
    __half* sw = smem;
    __half* sx = smem + MM_BM * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, ffs = w.nrows >> 1, row0 = blockIdx.x * 32;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = nt <= TT;
    const int tb = split ? 0 : tg * TT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = (lane >> 4) * 8;
    const int b_row = (lane & 7), b_col = ((lane >> 3) & 1) * 8;
    float acc[2][2 * TT][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2 * TT; ++b)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[a][b][j] = 0.f;

    const char* we = moe_expert(w, jb.w);
    MmTile<TYPE> wt;
    MmX xt;
    xt.rows(jb, nt);
    wt.fetch_gu(we, w.row_a, w.nrows, ffs, row0, 0, min(MM_KC, w.ncols));
    xt.fetch(x, ldx, 0, min(MM_KC, w.ncols));
    for (int k0 = 0; k0 < w.ncols; k0 += MM_KC) {
        const int kc = min(MM_KC, w.ncols - k0);
        wt.put(k0, kc, sw);
        xt.put(kc, sx);
        __syncthreads();
        if (k0 + MM_KC < w.ncols) {
            const int kn = min(MM_KC, w.ncols - k0 - MM_KC);
            wt.fetch_gu(we, w.row_a, w.nrows, ffs, row0, k0 + MM_KC, kn);
            xt.fetch(x, ldx, k0 + MM_KC, kn);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
#pragma unroll
            for (int i = 0; i < MM_KC / 16; ++i) {
                const int kt = kt0 + i * kts, kk = kt * 16;
                if (kt >= kc / 16) break;
                uint32_t fa[2][4], fb[2 * TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half* ap = sw + (rg * 32 + r * 16 + a_row) * MM_LD + kk + a_col;
                    imma_ldmatrix_x4(fa[r][0], fa[r][1], fa[r][2], fa[r][3], imma_smem_addr(ap));
                }
#pragma unroll
                for (int u = 0; u < 2 * TT; ++u) {
                    const __half* bp = sx + (tb * 16 + u * 8 + g) * MM_LD + kk + 2 * t4;
                    fb[u][0] = *reinterpret_cast<const uint32_t*>(bp);
                    fb[u][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int u = 0; u < 2 * TT; ++u)
                        mma_16816(acc[r][u], fa[r][0], fa[r][1], fa[r][2], fa[r][3], fb[u][0], fb[u][1]);
            }
        }
        __syncthreads();
    }
    float* so = reinterpret_cast<float*>(smem);
    constexpr int SLD = MM_SLD<MM_BM>;
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int u = 0; u < 2 * TT; ++u)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sob[(u * 8 + 2 * t4 + (j & 1)) * SLD + r * 16 + g + (j >> 1) * 8] = acc[r][u][j];
    __syncthreads();
    for (int e = threadIdx.x; e < n * 32; e += MM_THREADS) {
        const int j = e / 32, r = e % 32, col = row0 + r;
        if (col >= ffs) continue;
        float gv = so[j * SLD + r];
        float uv = so[j * SLD + 32 + r];
        if (split) {
            gv += so[LO * SLD + j * SLD + r];
            uv += so[LO * SLD + j * SLD + 32 + r];
        }
        h16[(size_t) jb.out[j] * ffs + col] = __float2half(silu_(gv) * uv);
    }
    (void) b_row; (void) b_col;
#else
    (void) w; (void) jobs; (void) njobs; (void) x; (void) ldx; (void) h16;
#endif
}

template <int TYPE>
__global__ void __launch_bounds__(MM_THREADS)
k_moe_down_scatter_hmma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                        const __half* __restrict__ h16, int ldx, const float* __restrict__ topw,
                        int topk, float* __restrict__ bo_f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MM_NT = PF_JOB / 16;
    constexpr int WR = 2, WT = 2, TT = MM_NT / WT, LO = 16 * TT;
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ __align__(32) __half smem[];
    __half* sw = smem;
    __half* sx = smem + MM_BM * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, row0 = blockIdx.x * MM_BM;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = nt <= TT;
    const int tb = split ? 0 : tg * TT;
    const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = (lane >> 4) * 8;
    float acc[2][2 * TT][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2 * TT; ++b)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[a][b][j] = 0.f;

    const char* we = moe_expert(w, jb.w);
    MmTile<TYPE> wt;
    MmX xt;
    xt.rows(jb, nt);
    wt.fetch(we, w.row_a, w.nrows, row0, 0, min(MM_KC, w.ncols));
    xt.fetch(h16, ldx, 0, min(MM_KC, w.ncols));
    for (int k0 = 0; k0 < w.ncols; k0 += MM_KC) {
        const int kc = min(MM_KC, w.ncols - k0);
        wt.put(k0, kc, sw);
        xt.put(kc, sx);
        __syncthreads();
        if (k0 + MM_KC < w.ncols) {
            const int kn = min(MM_KC, w.ncols - k0 - MM_KC);
            wt.fetch(we, w.row_a, w.nrows, row0, k0 + MM_KC, kn);
            xt.fetch(h16, ldx, k0 + MM_KC, kn);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
#pragma unroll
            for (int i = 0; i < MM_KC / 16; ++i) {
                const int kt = kt0 + i * kts, kk = kt * 16;
                if (kt >= kc / 16) break;
                uint32_t fa[2][4], fb[2 * TT][2];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half* ap = sw + (rg * 32 + r * 16 + a_row) * MM_LD + kk + a_col;
                    imma_ldmatrix_x4(fa[r][0], fa[r][1], fa[r][2], fa[r][3], imma_smem_addr(ap));
                }
#pragma unroll
                for (int u = 0; u < 2 * TT; ++u) {
                    const __half* bp = sx + (tb * 16 + u * 8 + g) * MM_LD + kk + 2 * t4;
                    fb[u][0] = *reinterpret_cast<const uint32_t*>(bp);
                    fb[u][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int u = 0; u < 2 * TT; ++u)
                        mma_16816(acc[r][u], fa[r][0], fa[r][1], fa[r][2], fa[r][3], fb[u][0], fb[u][1]);
            }
        }
        __syncthreads();
    }
    float* so = reinterpret_cast<float*>(smem);
    constexpr int SLD = MM_SLD<MM_BM>;
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32;
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int u = 0; u < 2 * TT; ++u)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                sob[(u * 8 + 2 * t4 + (j & 1)) * SLD + r * 16 + g + (j >> 1) * 8] = acc[r][u][j];
    __syncthreads();
    for (int e = threadIdx.x; e < n * MM_BM; e += MM_THREADS) {
        const int j = e / MM_BM, r = e % MM_BM, row = row0 + r;
        if (row >= w.nrows) continue;
        float v = so[j * SLD + r];
        if (split) v += so[LO * SLD + j * SLD + r];
        const int p = jb.out[j];
        atomicAdd(bo_f + (size_t) (p / topk) * w.nrows + row, topw[p] * v);
    }
#else
    (void) w; (void) jobs; (void) njobs; (void) h16; (void) ldx; (void) topw; (void) topk; (void) bo_f;
#endif
}

#endif  // !FNX_HIP

}  // namespace

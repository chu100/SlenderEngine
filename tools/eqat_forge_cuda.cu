// tools/eqat_forge_cuda.cu - Native sm_120 CUDA EfficientQAT Block-AP Quantizer & GGML Packer
// Forges Q5_K (type 13, 176 B), IQ4_XS (type 23, 136 B), and IQ3_S (type 21, 110 B) blocks
// directly from Q8_0 teacher weights + per-channel Hessian diagonals H = diag(X^T X).
//
// Compile:
//   nvcc -O3 -arch=sm_120 -shared -Xcompiler -fPIC tools/eqat_forge_cuda.cu -o /tmp/eqat_forge_cuda.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

// Exact GGML kvalues_iq4nl codebook (ggml-common.h)
__constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Exact GGML iq3s_grid[512] (ggml-common.h)
__constant__ uint32_t d_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

struct __align__(2) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};

__device__ __forceinline__ float fp16_u16_to_f32(uint16_t h) {
    __half hh = *reinterpret_cast<const __half*>(&h);
    return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_fp16_u16(float f) {
    __half hh = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&hh);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

// ---------------------------------------------------------------------------
// BF16 Dequantizer: raw uint16 [n] -> f32 [n] (exact 0-ULP bit shift)
// ---------------------------------------------------------------------------
__global__ void k_dequant_bf16(const uint16_t* __restrict__ raw, float* __restrict__ out, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = bf16_u16_to_f32(raw[idx]);
}

// ---------------------------------------------------------------------------
// Q8_0 Dequantizer: raw [n_blocks * 34] -> f32 [n_blocks * 32]
// ---------------------------------------------------------------------------
__global__ void k_dequant_q8_0(const uint8_t* __restrict__ raw, float* __restrict__ out, int64_t n_blocks) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = idx >> 5;
    int lane = idx & 31;
    if (blk >= n_blocks) return;
    const uint8_t* p = raw + blk * 34;
    uint16_t d_u16 = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    float d = fp16_u16_to_f32(d_u16);
    int8_t q = (int8_t)p[2 + lane];
    out[idx] = d * (float)q;
}

// ---------------------------------------------------------------------------
// Q5_K Block-AP Kernel (1 block of 256 weights per CUDA block of 8 threads: 1 thread per subblock!)
//Wait: 1 warp (32 threads) handles 4 superblocks? Even simpler: 128 threads = 16 superblocks (8 threads/sb)!
// ---------------------------------------------------------------------------
__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__global__ void k_quant_q5_k(
    const float* __restrict__ W,   // [n_sb * 256]
    const float* __restrict__ H,   // [n_sb * 256] or nullptr
    uint8_t* __restrict__ out,     // [n_sb * 176]
    int64_t n_sb,
    int rtn
) {
    // 1 thread per subblock of 32 weights; 8 consecutive threads = 1 superblock (256 weights).
    // blockDim.x = 128 -> 16 superblocks per CUDA block.
    int tid = threadIdx.x;
    int sb_local = tid >> 3;        // 0..15
    int sub = tid & 7;              // 0..7
    int64_t sb = (int64_t)blockIdx.x * 16 + sb_local;
    if (sb >= n_sb) return;

    const float* wx = W + sb * 256 + sub * 32;
    const float* hx = H ? (H + sb * 256 + sub * 32) : nullptr;

    float x[32];
    float hw[32];
    float xmin = 0.0f;
    float xmax = -1e30f;
    float sum_hw = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        x[i] = wx[i];
        hw[i] = (hx && !rtn) ? fmaxf(hx[i], 1e-12f) : 1.0f;
        xmin = fminf(xmin, x[i]);
        xmax = fmaxf(xmax, x[i]);
        sum_hw += hw[i];
    }
    float m_val = -xmin; // >= 0
    float s_val = fmaxf((xmax - xmin) / 31.0f, 0.0f);

    if (!rtn) {
        const float shrinks[6] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f};
        float best_err = 1e38f;
        float best_s = s_val;
        float best_m = m_val;
        for (int k = 0; k < 6; ++k) {
            float st = s_val * shrinks[k];
            float mt = m_val * shrinks[k];
            for (int it = 0; it < 2; ++it) {
                float inv_s = (st > 1e-12f) ? (1.0f / st) : 0.0f;
                float sq = 0.0f, sq2 = 0.0f, sx = 0.0f, sqx = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float q = clampf(rintf((x[i] + mt) * inv_s), 0.0f, 31.0f);
                    float w = hw[i];
                    sq += w * q;
                    sq2 += w * q * q;
                    sx += w * x[i];
                    sqx += w * q * x[i];
                }
                float det = sum_hw * sq2 - sq * sq;
                if (det > 1e-12f) {
                    float sn = fmaxf((sum_hw * sqx - sq * sx) / det, 0.0f);
                    float mn = fmaxf((-sq2 * sx + sq * sqx) / det, 0.0f);
                    if (mn <= 0.0f && sq2 > 1e-12f) sn = fmaxf(sqx / sq2, 0.0f);
                    st = sn;
                    mt = mn;
                }
            }
            float inv_s = (st > 1e-12f) ? (1.0f / st) : 0.0f;
            float err = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float q = clampf(rintf((x[i] + mt) * inv_s), 0.0f, 31.0f);
                float diff = st * q - mt - x[i];
                err += hw[i] * diff * diff;
            }
            if (err < best_err) {
                best_err = err;
                best_s = st;
                best_m = mt;
            }
        }
        s_val = best_s;
        m_val = best_m;
    }

    // Share subblock s_val, m_val, sum_hw across the 8 threads of this superblock
    __shared__ float sm_s[16][8];
    __shared__ float sm_m[16][8];
    __shared__ float sm_w[16][8];
    __shared__ uint16_t sm_d[16];
    __shared__ uint16_t sm_dm[16];
    __shared__ uint8_t sm_sc[16][8];
    __shared__ uint8_t sm_mi[16][8];
    __shared__ uint8_t sm_q[16][8][32];

    sm_s[sb_local][sub] = s_val;
    sm_m[sb_local][sub] = m_val;
    sm_w[sb_local][sub] = sum_hw;
    __syncwarp();

    if (sub == 0) {
        float s_max = 0.0f, m_max = 0.0f;
        for (int j = 0; j < 8; ++j) {
            s_max = fmaxf(s_max, sm_s[sb_local][j]);
            m_max = fmaxf(m_max, sm_m[sb_local][j]);
        }
        float d_base = s_max / 63.0f;
        float dm_base = m_max / 63.0f;
        float best_d = d_base;
        float best_dm = dm_base;
        if (!rtn) {
            const float mults[10] = {1.00f, 0.98f, 0.96f, 0.94f, 0.92f, 0.90f, 0.87f, 0.84f, 1.02f, 1.04f};
            float best_de = 1e38f;
            for (int k = 0; k < 10; ++k) {
                float dc = d_base * mults[k];
                float inv = (dc > 1e-12f) ? (1.0f / dc) : 0.0f;
                float num = 0.0f, den = 0.0f;
                float sc_c[8];
                for (int j = 0; j < 8; ++j) {
                    sc_c[j] = clampf(rintf(sm_s[sb_local][j] * inv), 0.0f, 63.0f);
                    num += sm_w[sb_local][j] * sm_s[sb_local][j] * sc_c[j];
                    den += sm_w[sb_local][j] * sc_c[j] * sc_c[j];
                }
                float dr = (den > 1e-12f) ? (num / den) : dc;
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float diff = dr * sc_c[j] - sm_s[sb_local][j];
                    err += sm_w[sb_local][j] * diff * diff;
                }
                if (err < best_de) { best_de = err; best_d = dr; }
            }
            float best_me = 1e38f;
            for (int k = 0; k < 10; ++k) {
                float mc = dm_base * mults[k];
                float inv = (mc > 1e-12f) ? (1.0f / mc) : 0.0f;
                float num = 0.0f, den = 0.0f;
                float mi_c[8];
                for (int j = 0; j < 8; ++j) {
                    mi_c[j] = clampf(rintf(sm_m[sb_local][j] * inv), 0.0f, 63.0f);
                    num += sm_w[sb_local][j] * sm_m[sb_local][j] * mi_c[j];
                    den += sm_w[sb_local][j] * mi_c[j] * mi_c[j];
                }
                float mr = (den > 1e-12f) ? (num / den) : mc;
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float diff = mr * mi_c[j] - sm_m[sb_local][j];
                    err += sm_w[sb_local][j] * diff * diff;
                }
                if (err < best_me) { best_me = err; best_dm = mr; }
            }
        }
        sm_d[sb_local] = f32_to_fp16_u16(best_d);
        sm_dm[sb_local] = f32_to_fp16_u16(best_dm);
    }
    __syncwarp();

    float d_eff = fp16_u16_to_f32(sm_d[sb_local]);
    float dm_eff = fp16_u16_to_f32(sm_dm[sb_local]);
    int sc_i = (d_eff > 1e-12f) ? (int)clampf(rintf(s_val / d_eff), 0.0f, 63.0f) : 0;
    int m_i = (dm_eff > 1e-12f) ? (int)clampf(rintf(m_val / dm_eff), 0.0f, 63.0f) : 0;

    if (!rtn) {
        float best_e = 1e38f;
        int best_sc = sc_i, best_mi = m_i;
        for (int ds = -1; ds <= 1; ++ds) {
            int st = min(max(sc_i + ds, 0), 63);
            float dl = d_eff * (float)st;
            float inv = (dl > 1e-12f) ? (1.0f / dl) : 0.0f;
            for (int dm = -1; dm <= 1; ++dm) {
                int mt = min(max(m_i + dm, 0), 63);
                float ml = dm_eff * (float)mt;
                float err = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float q = clampf(rintf((x[i] + ml) * inv), 0.0f, 31.0f);
                    float diff = dl * q - ml - x[i];
                    err += hw[i] * diff * diff;
                }
                if (err < best_e) { best_e = err; best_sc = st; best_mi = mt; }
            }
        }
        sc_i = best_sc;
        m_i = best_mi;
    }

    sm_sc[sb_local][sub] = (uint8_t)sc_i;
    sm_mi[sb_local][sub] = (uint8_t)m_i;
    float dl = d_eff * (float)sc_i;
    float ml = dm_eff * (float)m_i;
    float inv_dl = (dl > 1e-12f) ? (1.0f / dl) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        sm_q[sb_local][sub][i] = (uint8_t)clampf(rintf((x[i] + ml) * inv_dl), 0.0f, 31.0f);
    }
    __syncwarp();

    if (sub == 0) {
        uint8_t* dst = out + sb * 176;
        uint16_t du = sm_d[sb_local];
        uint16_t dmu = sm_dm[sb_local];
        dst[0] = du & 0xFF; dst[1] = du >> 8;
        dst[2] = dmu & 0xFF; dst[3] = dmu >> 8;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0 = sm_sc[sb_local][j];
            uint8_t sc4 = sm_sc[sb_local][j + 4];
            uint8_t m0 = sm_mi[sb_local][j];
            uint8_t m4 = sm_mi[sb_local][j + 4];
            dst[4 + j] = (sc0 & 63) | ((sc4 >> 4) << 6);
            dst[4 + j + 4] = (m0 & 63) | ((m4 >> 4) << 6);
            dst[4 + j + 8] = (sc4 & 0x0F) | ((m4 & 0x0F) << 4);
        }
        for (int l = 0; l < 32; ++l) {
            uint8_t qh = 0;
            for (int j = 0; j < 8; ++j) {
                if (sm_q[sb_local][j][l] & 16) qh |= (uint8_t)(1u << j);
            }
            dst[16 + l] = qh;
        }
        for (int g = 0; g < 4; ++g) {
            for (int l = 0; l < 32; ++l) {
                dst[48 + 32 * g + l] = (sm_q[sb_local][2 * g][l] & 0x0F) | ((sm_q[sb_local][2 * g + 1][l] & 0x0F) << 4);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// IQ4_XS Block-AP Kernel (8 threads per superblock = 1 thread per subblock)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int nearest_iq4nl(float scaled) {
    // Binary search on 16 sorted kvalues_iq4nl entries
    int lo = 0, hi = 15;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        float mval = 0.5f * ((float)d_kvalues_iq4nl[mid] + (float)d_kvalues_iq4nl[mid + 1]);
        if (scaled > mval) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__global__ void k_quant_iq4_xs(
    const float* __restrict__ W,
    const float* __restrict__ H,
    uint8_t* __restrict__ out,
    int64_t n_sb,
    int rtn
) {
    int tid = threadIdx.x;
    int sb_local = tid >> 3;
    int sub = tid & 7;
    int64_t sb = (int64_t)blockIdx.x * 16 + sb_local;
    if (sb >= n_sb) return;

    const float* wx = W + sb * 256 + sub * 32;
    const float* hx = H ? (H + sb * 256 + sub * 32) : nullptr;

    float x[32], hw[32];
    float amax = 0.0f, vmax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        x[i] = wx[i];
        hw[i] = (hx && !rtn) ? fmaxf(hx[i], 1e-12f) : 1.0f;
        float ax = fabsf(x[i]);
        if (ax > amax) { amax = ax; vmax = x[i]; }
    }
    float dl_opt = (vmax >= 0.0f) ? (-amax / 127.0f) : (amax / 127.0f);

    if (!rtn && amax > 1e-12f) {
        const float facs[8] = {0.72f, 0.80f, 0.86f, 0.92f, 0.97f, 1.02f, 1.08f, 1.15f};
        float best_err = 1e38f;
        float best_dl = dl_opt;
        for (int sgn_i = 0; sgn_i < 2; ++sgn_i) {
            float sgn = sgn_i ? 1.0f : -1.0f;
            for (int f = 0; f < 8; ++f) {
                float dl_t = sgn * (amax / 127.0f) * facs[f];
                for (int it = 0; it < 2; ++it) {
                    float inv = (fabsf(dl_t) > 1e-12f) ? (1.0f / dl_t) : 0.0f;
                    float num = 0.0f, den = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        int q = nearest_iq4nl(x[i] * inv);
                        float c = (float)d_kvalues_iq4nl[q];
                        num += hw[i] * x[i] * c;
                        den += hw[i] * c * c;
                    }
                    if (den > 1e-12f) dl_t = num / den;
                }
                float inv = (fabsf(dl_t) > 1e-12f) ? (1.0f / dl_t) : 0.0f;
                float err = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = nearest_iq4nl(x[i] * inv);
                    float diff = dl_t * (float)d_kvalues_iq4nl[q] - x[i];
                    err += hw[i] * diff * diff;
                }
                if (err < best_err) { best_err = err; best_dl = dl_t; }
            }
        }
        dl_opt = best_dl;
    }

    // Compute a_sub = sum(hw * x * c_ref), b_sub = sum(hw * c_ref^2) at dl_opt
    float a_sub = 0.0f, b_sub = 0.0f;
    {
        float inv = (fabsf(dl_opt) > 1e-12f) ? (1.0f / dl_opt) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = nearest_iq4nl(x[i] * inv);
            float c = (float)d_kvalues_iq4nl[q];
            a_sub += hw[i] * x[i] * c;
            b_sub += hw[i] * c * c;
        }
    }

    __shared__ float sm_dl[16][8];
    __shared__ float sm_a[16][8];
    __shared__ float sm_b[16][8];
    __shared__ uint16_t sm_d[16];
    __shared__ uint8_t sm_ls[16][8];
    __shared__ uint8_t sm_q[16][8][32];

    sm_dl[sb_local][sub] = dl_opt;
    sm_a[sb_local][sub] = a_sub;
    sm_b[sb_local][sub] = b_sub;
    __syncwarp();

    if (sub == 0) {
        float dl_amax = 0.0f, dl_vmax = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float ad = fabsf(sm_dl[sb_local][j]);
            if (ad > dl_amax) { dl_amax = ad; dl_vmax = sm_dl[sb_local][j]; }
        }
        float d_base = (dl_vmax >= 0.0f) ? (-dl_amax / 32.0f) : (dl_amax / 32.0f);
        float best_d = d_base;
        if (!rtn && dl_amax > 1e-12f) {
            const float facs[8] = {0.86f, 0.90f, 0.94f, 0.97f, 1.00f, 1.03f, 1.06f, 1.10f};
            float best_e = 1e38f;
            for (int si = 0; si < 2; ++si) {
                float sgn = si ? -1.0f : 1.0f;
                for (int f = 0; f < 8; ++f) {
                    float dc = sgn * d_base * facs[f];
                    float inv = (fabsf(dc) > 1e-12f) ? (1.0f / dc) : 0.0f;
                    float num = 0.0f, den = 0.0f;
                    float sc_c[8];
                    for (int j = 0; j < 8; ++j) {
                        sc_c[j] = clampf(rintf(sm_dl[sb_local][j] * inv), -32.0f, 31.0f);
                        num += sm_a[sb_local][j] * sc_c[j];
                        den += sm_b[sb_local][j] * sc_c[j] * sc_c[j];
                    }
                    float dr = (den > 1e-12f) ? (num / den) : dc;
                    float err = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        float dlc = dr * sc_c[j];
                        err += sm_b[sb_local][j] * dlc * dlc - 2.0f * sm_a[sb_local][j] * dlc;
                    }
                    if (err < best_e) { best_e = err; best_d = dr; }
                }
            }
        }
        sm_d[sb_local] = f32_to_fp16_u16(best_d);
    }
    __syncwarp();

    float d_eff = fp16_u16_to_f32(sm_d[sb_local]);
    int s_i = (fabsf(d_eff) > 1e-12f) ? (int)clampf(rintf(dl_opt / d_eff), -32.0f, 31.0f) : 0;

    if (!rtn && fabsf(d_eff) > 1e-12f) {
        float best_e = 1e38f;
        int best_s = s_i;
        for (int ds = -2; ds <= 2; ++ds) {
            int st = min(max(s_i + ds, -32), 31);
            float dlt = d_eff * (float)st;
            float inv = (fabsf(dlt) > 1e-12f) ? (1.0f / dlt) : 0.0f;
            float err = 0.0f;
            for (int i = 0; i < 32; ++i) {
                int q = (fabsf(dlt) > 1e-12f) ? nearest_iq4nl(x[i] * inv) : 8;
                float diff = dlt * (float)d_kvalues_iq4nl[q] - x[i];
                err += hw[i] * diff * diff;
            }
            if (err < best_e) { best_e = err; best_s = st; }
        }
        s_i = best_s;
    }

    sm_ls[sb_local][sub] = (uint8_t)(s_i + 32);
    float dl_f = d_eff * (float)s_i;
    float inv_f = (fabsf(dl_f) > 1e-12f) ? (1.0f / dl_f) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        sm_q[sb_local][sub][i] = (uint8_t)((fabsf(dl_f) > 1e-12f) ? nearest_iq4nl(x[i] * inv_f) : 8);
    }
    __syncwarp();

    if (sub == 0) {
        uint8_t* dst = out + sb * 136;
        uint16_t du = sm_d[sb_local];
        dst[0] = du & 0xFF; dst[1] = du >> 8;
        uint16_t sh = 0;
        for (int ib = 0; ib < 8; ++ib) {
            sh |= (uint16_t)(((sm_ls[sb_local][ib] >> 4) & 3) << (2 * ib));
        }
        dst[2] = sh & 0xFF; dst[3] = sh >> 8;
        for (int k = 0; k < 4; ++k) {
            dst[4 + k] = (sm_ls[sb_local][2 * k] & 0x0F) | ((sm_ls[sb_local][2 * k + 1] & 0x0F) << 4);
        }
        for (int ib = 0; ib < 8; ++ib) {
            for (int j = 0; j < 16; ++j) {
                dst[8 + 16 * ib + j] = (sm_q[sb_local][ib][j] & 0x0F) | ((sm_q[sb_local][ib][j + 16] & 0x0F) << 4);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// IQ3_S Exact 512-Codebook Block-AP Kernel
// 64 threads per superblock (1 thread per 4-tuple, 8 threads per subblock!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    return v;
}

__global__ void k_quant_iq3_s(
    const float* __restrict__ W,
    const float* __restrict__ H,
    uint8_t* __restrict__ out,
    int64_t n_sb,
    int rtn
) {
    // 1 superblock per block of 64 threads (2 warps)
    __shared__ uint32_t s_grid[512];
    int tid = threadIdx.x; // 0..63
    for (int i = tid; i < 512; i += 64) s_grid[i] = d_iq3s_grid[i];
    __syncthreads();

    int64_t sb = blockIdx.x;
    if (sb >= n_sb) return;

    int sub = tid >> 3;  // 0..7
    int tup = tid & 7;   // 0..7

    const float* wx = W + sb * 256 + tid * 4;
    const float* hx = H ? (H + sb * 256 + tid * 4) : nullptr;

    float a0 = fabsf(wx[0]), a1 = fabsf(wx[1]), a2 = fabsf(wx[2]), a3 = fabsf(wx[3]);
    uint8_t sg4 = (uint8_t)((wx[0] < 0.0f ? 1 : 0) | (wx[1] < 0.0f ? 2 : 0) |
                            (wx[2] < 0.0f ? 4 : 0) | (wx[3] < 0.0f ? 8 : 0));
    float h0 = (hx && !rtn) ? fmaxf(hx[0], 1e-12f) : 1.0f;
    float h1 = (hx && !rtn) ? fmaxf(hx[1], 1e-12f) : 1.0f;
    float h2 = (hx && !rtn) ? fmaxf(hx[2], 1e-12f) : 1.0f;
    float h3 = (hx && !rtn) ? fmaxf(hx[3], 1e-12f) : 1.0f;

    float ha0 = h0 * a0, ha1 = h1 * a1, ha2 = h2 * a2, ha3 = h3 * a3;
    float local_ha2 = ha0 * a0 + ha1 * a1 + ha2 * a2 + ha3 * a3;
    float local_hsum = h0 + h1 + h2 + h3;
    float local_amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));

    float sub_ha2 = sub8_sum(local_ha2);
    float sub_hsum = sub8_sum(local_hsum);
    float sub_amax = sub8_max(local_amax);
    float sub_arms = sqrtf(sub_ha2 / fmaxf(sub_hsum, 1e-12f));
    float db_init = fmaxf(fmaxf(sub_amax / 15.0f, sub_arms / 6.0f), 1e-12f);

    // Exact 512-entry 4D lattice search for a given positive db
    auto exact_search = [&](float db, int& best_idx, float& p1_sub, float& p2_sub, float& err_sub) {
        float best_sc = 1e38f;
        int bi = 0;
        float bp1 = 0.0f, bp2 = 1.0f;
        #pragma unroll 4
        for (int m = 0; m < 512; ++m) {
            uint32_t g = s_grid[m];
            float g0 = (float)(g & 0xFFu);
            float g1 = (float)((g >> 8) & 0xFFu);
            float g2 = (float)((g >> 16) & 0xFFu);
            float g3 = (float)((g >> 24) & 0xFFu);
            float p1 = ha0 * g0 + ha1 * g1 + ha2 * g2 + ha3 * g3;
            float p2 = h0 * g0 * g0 + h1 * g1 * g1 + h2 * g2 * g2 + h3 * g3 * g3;
            float sc = db * p2 - 2.0f * p1;
            if (sc < best_sc) {
                best_sc = sc;
                bi = m;
                bp1 = p1;
                bp2 = p2;
            }
        }
        best_idx = bi;
        p1_sub = sub8_sum(bp1);
        p2_sub = sub8_sum(bp2);
        err_sub = sub_ha2 + db * db * p2_sub - 2.0f * db * p1_sub;
    };

    __shared__ float sm_db[8];
    __shared__ float sm_p1[8];
    __shared__ float sm_p2[8];
    __shared__ uint16_t sm_d;
    __shared__ uint8_t sm_s4[8];
    __shared__ uint16_t sm_gidx[64];
    __shared__ uint8_t sm_sg4[64];

    if (rtn) {
        if (tup == 0) sm_db[sub] = db_init;
        __syncthreads();
        if (tid == 0) {
            float db_max = 0.0f;
            for (int j = 0; j < 8; ++j) db_max = fmaxf(db_max, sm_db[j]);
            sm_d = f32_to_fp16_u16(db_max / 31.0f);
        }
        __syncthreads();
        float d_eff = fp16_u16_to_f32(sm_d);
        int s4 = (d_eff > 1e-12f) ? (int)clampf(rintf((db_init / d_eff - 1.0f) * 0.5f), 0.0f, 15.0f) : 0;
        float db_f = d_eff * (float)(1 + 2 * s4);
        int gidx = 0; float p1, p2, err;
        exact_search(db_f, gidx, p1, p2, err);
        if (tup == 0) sm_s4[sub] = (uint8_t)s4;
        sm_gidx[tid] = (uint16_t)gidx;
        sm_sg4[tid] = sg4;
    } else {
        // Stage A: continuous subblock db_opt via 7-point factor sweep + 2 closed-form LS steps
        const float facs[7] = {0.55f, 0.68f, 0.80f, 0.92f, 1.04f, 1.18f, 1.35f};
        float best_err = 1e38f;
        float best_db = db_init;
        float best_p1 = 0.0f, best_p2 = 1.0f;
        for (int f = 0; f < 7; ++f) {
            float db_t = db_init * facs[f];
            int gi = 0; float p1 = 0.0f, p2 = 1.0f, err = 0.0f;
            for (int it = 0; it < 2; ++it) {
                exact_search(db_t, gi, p1, p2, err);
                if (p2 > 1e-12f) db_t = fmaxf(p1 / p2, 1e-12f);
            }
            exact_search(db_t, gi, p1, p2, err);
            if (err < best_err) {
                best_err = err;
                best_db = db_t;
                best_p1 = p1;
                best_p2 = p2;
            }
        }
        if (tup == 0) {
            sm_db[sub] = best_db;
            sm_p1[sub] = best_p1;
            sm_p2[sub] = best_p2;
        }
        __syncthreads();

        // Stage B: Joint superblock d search over 9 factors + closed-form weighted LS
        if (tid == 0) {
            float db_max = 0.0f;
            for (int j = 0; j < 8; ++j) db_max = fmaxf(db_max, sm_db[j]);
            float d_base = db_max / 31.0f;
            float best_d = d_base;
            float best_de = 1e38f;
            const float dfacs[9] = {0.85f, 0.90f, 0.94f, 0.97f, 1.00f, 1.03f, 1.07f, 1.12f, 1.18f};
            for (int f = 0; f < 9; ++f) {
                float dc = fmaxf(d_base * dfacs[f], 1e-12f);
                float num = 0.0f, den = 0.0f;
                float mc[8];
                for (int j = 0; j < 8; ++j) {
                    float s4c = clampf(rintf((sm_db[j] / dc - 1.0f) * 0.5f), 0.0f, 15.0f);
                    mc[j] = 1.0f + 2.0f * s4c;
                    num += sm_p1[j] * mc[j];
                    den += sm_p2[j] * mc[j] * mc[j];
                }
                float dr = (den > 1e-12f) ? fmaxf(num / den, 1e-12f) : dc;
                float err = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    float dbc = dr * mc[j];
                    err += sm_p2[j] * dbc * dbc - 2.0f * sm_p1[j] * dbc;
                }
                if (err < best_de) { best_de = err; best_d = dr; }
            }
            sm_d = f32_to_fp16_u16(best_d);
        }
        __syncthreads();

        // Stage C Pass 1: s4 +- 1 refinement under FP16 d with exact 512-codebook search
        float d_eff = fp16_u16_to_f32(sm_d);
        int s4_init = (d_eff > 1e-12f) ? (int)clampf(rintf((best_db / d_eff - 1.0f) * 0.5f), 0.0f, 15.0f) : 0;
        float best_se = 1e38f;
        int best_s4 = s4_init;
        int best_gi = 0;
        float bp1_f = 0.0f, bp2_f = 1.0f;
        for (int ds = -1; ds <= 1; ++ds) {
            int st = min(max(s4_init + ds, 0), 15);
            float dbt = d_eff * (float)(1 + 2 * st);
            int gi = 0; float p1, p2, err;
            exact_search(dbt, gi, p1, p2, err);
            if (err < best_se) {
                best_se = err;
                best_s4 = st;
                best_gi = gi;
                bp1_f = p1;
                bp2_f = p2;
            }
        }
        if (tup == 0) {
            sm_s4[sub] = (uint8_t)best_s4;
            sm_p1[sub] = bp1_f;
            sm_p2[sub] = bp2_f;
        }
        __syncthreads();

        // Stage C Pass 2: Closed-form superblock d update + final s4 +- 1 polish
        if (tid == 0) {
            float num = 0.0f, den = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float mf = (float)(1 + 2 * (int)sm_s4[j]);
                num += sm_p1[j] * mf;
                den += sm_p2[j] * mf * mf;
            }
            if (den > 1e-12f) sm_d = f32_to_fp16_u16(fmaxf(num / den, 0.0f));
        }
        __syncthreads();

        float d_eff2 = fp16_u16_to_f32(sm_d);
        int s4_prev = (int)sm_s4[sub];
        float best_e2 = 1e38f;
        int final_s4 = s4_prev;
        int final_gi = best_gi;
        for (int ds = -1; ds <= 1; ++ds) {
            int st = min(max(s4_prev + ds, 0), 15);
            float dbt = d_eff2 * (float)(1 + 2 * st);
            int gi = 0; float p1, p2, err;
            exact_search(dbt, gi, p1, p2, err);
            if (err < best_e2) {
                best_e2 = err;
                final_s4 = st;
                final_gi = gi;
            }
        }
        if (tup == 0) sm_s4[sub] = (uint8_t)final_s4;
        sm_gidx[tid] = (uint16_t)final_gi;
        sm_sg4[tid] = sg4;
    }
    __syncthreads();

    // Pack 110 bytes of block_iq3_s cleanly on thread 0
    if (tid == 0) {
        uint8_t* dst = out + sb * 110;
        dst[0] = sm_d & 0xFF;
        dst[1] = sm_d >> 8;
        for (int t = 0; t < 64; ++t) {
            dst[2 + t] = (uint8_t)(sm_gidx[t] & 0xFFu);
        }
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t qh = 0;
            for (int t = 0; t < 8; ++t) {
                if (sm_gidx[8 * ib + t] & 256u) qh |= (uint8_t)(1u << t);
            }
            dst[66 + ib] = qh;
        }
        for (int l = 0; l < 32; ++l) {
            dst[74 + l] = (sm_sg4[2 * l] & 0x0Fu) | ((sm_sg4[2 * l + 1] & 0x0Fu) << 4);
        }
        for (int k = 0; k < 4; ++k) {
            dst[106 + k] = (sm_s4[2 * k] & 0x0Fu) | ((sm_s4[2 * k + 1] & 0x0Fu) << 4);
        }
    }
}

// ---------------------------------------------------------------------------
// Q6_K (GGML type 14, 210 B / 256 weights) Block-AP Kernel
// 16 subblocks of 16 weights per superblock; 16 threads/sb (8 sb per 128-thread block)
// Exact GGML block_q6_K layout: ql[128], qh[64], scales[16], d[2]
// ---------------------------------------------------------------------------
__global__ void k_quant_q6_k(
    const float* __restrict__ W,   // [n_sb * 256]
    const float* __restrict__ H,   // [n_sb * 256] or nullptr
    uint8_t* __restrict__ out,     // [n_sb * 210]
    int64_t n_sb,
    int rtn
) {
    int tid = threadIdx.x;
    int sb_local = tid >> 4;        // 0..7
    int sub = tid & 15;             // 0..15
    int64_t sb = (int64_t)blockIdx.x * 8 + sb_local;
    bool active = (sb < n_sb);

    float x[16], hw[16];
    float amax = 0.0f, vmax = 0.0f;
    if (active) {
        const float* wx = W + sb * 256 + sub * 16;
        const float* hx = H ? (H + sb * 256 + sub * 16) : nullptr;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            x[i] = wx[i];
            hw[i] = (hx && !rtn) ? fmaxf(hx[i], 1e-12f) : 1.0f;
            float ax = fabsf(x[i]);
            if (ax > amax) { amax = ax; vmax = x[i]; }
        }
    }
    float dl_opt = (vmax >= 0.0f) ? (-amax / 32.0f) : (amax / 32.0f);

    if (active && !rtn && amax > 1e-12f) {
        const float facs[6] = {0.80f, 0.86f, 0.92f, 0.96f, 1.00f, 1.05f};
        float best_err = 1e38f;
        float best_dl = dl_opt;
        for (int sgn_i = 0; sgn_i < 2; ++sgn_i) {
            float sgn = sgn_i ? 1.0f : -1.0f;
            for (int f = 0; f < 6; ++f) {
                float dl_t = sgn * (amax / 32.0f) * facs[f];
                for (int it = 0; it < 2; ++it) {
                    float inv = (fabsf(dl_t) > 1e-12f) ? (1.0f / dl_t) : 0.0f;
                    float num = 0.0f, den = 0.0f;
                    for (int i = 0; i < 16; ++i) {
                        float q = clampf(rintf(x[i] * inv), -32.0f, 31.0f);
                        num += hw[i] * x[i] * q;
                        den += hw[i] * q * q;
                    }
                    if (den > 1e-12f) dl_t = num / den;
                }
                float inv = (fabsf(dl_t) > 1e-12f) ? (1.0f / dl_t) : 0.0f;
                float err = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    float q = clampf(rintf(x[i] * inv), -32.0f, 31.0f);
                    float diff = dl_t * q - x[i];
                    err += hw[i] * diff * diff;
                }
                if (err < best_err) { best_err = err; best_dl = dl_t; }
            }
        }
        dl_opt = best_dl;
    }

    float a_sub = 0.0f, b_sub = 0.0f;
    if (active && fabsf(dl_opt) > 1e-12f) {
        float inv = 1.0f / dl_opt;
        for (int i = 0; i < 16; ++i) {
            float q = clampf(rintf(x[i] * inv), -32.0f, 31.0f);
            a_sub += hw[i] * x[i] * q;
            b_sub += hw[i] * q * q;
        }
    }

    __shared__ float sm_dl[8][16];
    __shared__ float sm_a[8][16];
    __shared__ float sm_b[8][16];
    __shared__ uint16_t sm_d[8];
    __shared__ int8_t sm_sc[8][16];
    __shared__ uint8_t sm_L[8][256];

    sm_dl[sb_local][sub] = dl_opt;
    sm_a[sb_local][sub] = a_sub;
    sm_b[sb_local][sub] = b_sub;
    __syncwarp();

    if (active && sub == 0) {
        float dl_amax = 0.0f, dl_vmax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            float ad = fabsf(sm_dl[sb_local][j]);
            if (ad > dl_amax) { dl_amax = ad; dl_vmax = sm_dl[sb_local][j]; }
        }
        float d_base = (dl_vmax >= 0.0f) ? (-dl_amax / 128.0f) : (dl_amax / 128.0f);
        float best_d = (dl_amax > 1e-12f) ? d_base : 0.0f;
        if (!rtn && dl_amax > 1e-12f) {
            const float facs[8] = {0.86f, 0.90f, 0.94f, 0.97f, 1.00f, 1.03f, 1.06f, 1.10f};
            float best_e = 1e38f;
            for (int si = 0; si < 2; ++si) {
                float sgn = si ? -1.0f : 1.0f;
                for (int f = 0; f < 8; ++f) {
                    float dc = sgn * d_base * facs[f];
                    float inv = (fabsf(dc) > 1e-12f) ? (1.0f / dc) : 0.0f;
                    float num = 0.0f, den = 0.0f;
                    float sc_c[16];
                    for (int j = 0; j < 16; ++j) {
                        sc_c[j] = clampf(rintf(sm_dl[sb_local][j] * inv), -128.0f, 127.0f);
                        num += sm_a[sb_local][j] * sc_c[j];
                        den += sm_b[sb_local][j] * sc_c[j] * sc_c[j];
                    }
                    float dr = (den > 1e-12f) ? (num / den) : dc;
                    float err = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        float dlc = dr * sc_c[j];
                        err += sm_b[sb_local][j] * dlc * dlc - 2.0f * sm_a[sb_local][j] * dlc;
                    }
                    if (err < best_e) { best_e = err; best_d = dr; }
                }
            }
        }
        sm_d[sb_local] = f32_to_fp16_u16(best_d);
    }
    __syncwarp();

    if (active) {
        float d_eff = fp16_u16_to_f32(sm_d[sb_local]);
        int sc_i = (fabsf(d_eff) > 1e-12f) ? (int)clampf(rintf(dl_opt / d_eff), -128.0f, 127.0f) : 0;

        if (!rtn && fabsf(d_eff) > 1e-12f) {
            float best_e = 1e38f;
            int best_sc = sc_i;
            for (int ds = -2; ds <= 2; ++ds) {
                int st = min(max(sc_i + ds, -128), 127);
                float dlt = d_eff * (float)st;
                float inv = (fabsf(dlt) > 1e-12f) ? (1.0f / dlt) : 0.0f;
                float err = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    float q = (fabsf(dlt) > 1e-12f) ? clampf(rintf(x[i] * inv), -32.0f, 31.0f) : 0.0f;
                    float diff = dlt * q - x[i];
                    err += hw[i] * diff * diff;
                }
                if (err < best_e) { best_e = err; best_sc = st; }
            }
            sc_i = best_sc;
        }

        sm_sc[sb_local][sub] = (int8_t)sc_i;
        float dl_f = d_eff * (float)sc_i;
        float inv_f = (fabsf(dl_f) > 1e-12f) ? (1.0f / dl_f) : 0.0f;
        for (int i = 0; i < 16; ++i) {
            int q = (fabsf(dl_f) > 1e-12f) ? (int)clampf(rintf(x[i] * inv_f), -32.0f, 31.0f) : 0;
            sm_L[sb_local][sub * 16 + i] = (uint8_t)(q + 32);
        }
    }
    __syncwarp();

    if (active && sub == 0) {
        uint8_t* dst = out + sb * 210;
        uint8_t* ql = dst;
        uint8_t* qh = dst + 128;
        const uint8_t* L = sm_L[sb_local];
        for (int h = 0; h < 2; ++h) {
            int j = 128 * h;
            for (int l = 0; l < 32; ++l) {
                uint8_t L1 = L[j + l +  0];
                uint8_t L2 = L[j + l + 32];
                uint8_t L3 = L[j + l + 64];
                uint8_t L4 = L[j + l + 96];
                ql[64 * h + l +  0] = (uint8_t)((L1 & 0x0Fu) | ((L3 & 0x0Fu) << 4));
                ql[64 * h + l + 32] = (uint8_t)((L2 & 0x0Fu) | ((L4 & 0x0Fu) << 4));
                qh[32 * h + l]      = (uint8_t)(((L1 >> 4) & 3u) | (((L2 >> 4) & 3u) << 2) |
                                                (((L3 >> 4) & 3u) << 4) | (((L4 >> 4) & 3u) << 6));
            }
        }
        for (int ib = 0; ib < 16; ++ib) {
            dst[192 + ib] = (uint8_t)sm_sc[sb_local][ib];
        }
        uint16_t du = sm_d[sb_local];
        dst[208] = du & 0xFF;
        dst[209] = du >> 8;
    }
}

// ---------------------------------------------------------------------------
// Exact Per-Expert Hessian-Weighted MSE directly from Packed GGML Blocks
// 1 block (256 threads) per expert -> exact float64 sum_{i,j} h_j (W[i,j] - dequant(Q)[i,j])^2
// ---------------------------------------------------------------------------
__global__ void k_wmse_packed(
    int fmt,
    const float* __restrict__ W,         // [n_e * sb_per_e * 256]
    const float* __restrict__ H,         // [n_e * sb_per_e * 256] or nullptr
    const uint8_t* __restrict__ packed,  // [n_e * sb_per_e * bsize]
    double* __restrict__ mse_out,        // [n_e]
    int n_e,
    int sb_per_e
) {
    int e = blockIdx.x;
    if (e >= n_e) return;
    int tid = threadIdx.x;

    int bsize = (fmt == 14) ? 210 : (fmt == 13) ? 176 : (fmt == 23) ? 136 : 110;
    int64_t sb_base = (int64_t)e * sb_per_e;

    double acc = 0.0;
    for (int sbl = tid; sbl < sb_per_e; sbl += blockDim.x) {
        int64_t sb = sb_base + sbl;
        const float* wx = W + sb * 256;
        const float* hx = H ? (H + sb * 256) : nullptr;
        const uint8_t* p = packed + sb * bsize;

        if (fmt == 14) {
            // Q6_K: ql[128], qh[64], scales[16], d[2]
            uint16_t du = (uint16_t)p[208] | ((uint16_t)p[209] << 8);
            float d = fp16_u16_to_f32(du);
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*)(p + 192);
            for (int h = 0; h < 2; ++h) {
                int y0 = 128 * h;
                const uint8_t* qlh = ql + 64 * h;
                const uint8_t* qhh = qh + 32 * h;
                const int8_t* sch = sc + 8 * h;
                for (int l = 0; l < 32; ++l) {
                    int is = l >> 4;
                    int q1 = (int)((qlh[l +  0] & 0xF) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((qlh[l +  0] >> 4)  | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((qlh[l + 32] >> 4)  | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    float y1 = d * (float)sch[is + 0] * (float)q1;
                    float y2 = d * (float)sch[is + 2] * (float)q2;
                    float y3 = d * (float)sch[is + 4] * (float)q3;
                    float y4 = d * (float)sch[is + 6] * (float)q4;
                    double d1 = (double)y1 - (double)wx[y0 + l +  0];
                    double d2 = (double)y2 - (double)wx[y0 + l + 32];
                    double d3 = (double)y3 - (double)wx[y0 + l + 64];
                    double d4 = (double)y4 - (double)wx[y0 + l + 96];
                    double h1 = hx ? (double)hx[y0 + l +  0] : 1.0;
                    double h2 = hx ? (double)hx[y0 + l + 32] : 1.0;
                    double h3 = hx ? (double)hx[y0 + l + 64] : 1.0;
                    double h4 = hx ? (double)hx[y0 + l + 96] : 1.0;
                    acc += h1 * d1 * d1 + h2 * d2 * d2 + h3 * d3 * d3 + h4 * d4 * d4;
                }
            }
        } else if (fmt == 13) {
            // Q5_K: d[2], dmin[2], scales[12], qh[32], qs[128]
            float d = fp16_u16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            float dmin = fp16_u16_to_f32((uint16_t)p[2] | ((uint16_t)p[3] << 8));
            const uint8_t* scales = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* qs = p + 48;
            uint8_t sc[8], m[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = scales[j] & 63;
                m[j] = scales[j + 4] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
                m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
            }
            uint8_t u1 = 1, u2 = 2;
            for (int g = 0; g < 4; ++g) {
                float d1 = d * (float)sc[2 * g], m1 = dmin * (float)m[2 * g];
                float d2 = d * (float)sc[2 * g + 1], m2 = dmin * (float)m[2 * g + 1];
                const uint8_t* ql = qs + 32 * g;
                for (int l = 0; l < 32; ++l) {
                    float y1 = d1 * (float)((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    float y2 = d2 * (float)((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    int i1 = 64 * g + l;
                    int i2 = 64 * g + 32 + l;
                    double e1 = (double)y1 - (double)wx[i1];
                    double e2 = (double)y2 - (double)wx[i2];
                    double h1 = hx ? (double)hx[i1] : 1.0;
                    double h2 = hx ? (double)hx[i2] : 1.0;
                    acc += h1 * e1 * e1 + h2 * e2 * e2;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        } else if (fmt == 23) {
            // IQ4_XS: d[2], scales_h[2], scales_l[4], qs[128]
            float d = fp16_u16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            uint16_t sh = (uint16_t)p[2] | ((uint16_t)p[3] << 8);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            for (int ib = 0; ib < 8; ++ib) {
                int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                float dl = d * (float)(ls - 32);
                const uint8_t* q = qs + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    float y1 = dl * (float)d_kvalues_iq4nl[q[j] & 0xF];
                    float y2 = dl * (float)d_kvalues_iq4nl[q[j] >> 4];
                    int i1 = 32 * ib + j;
                    int i2 = 32 * ib + 16 + j;
                    double e1 = (double)y1 - (double)wx[i1];
                    double e2 = (double)y2 - (double)wx[i2];
                    double h1 = hx ? (double)hx[i1] : 1.0;
                    double h2 = hx ? (double)hx[i2] : 1.0;
                    acc += h1 * e1 * e1 + h2 * e2 * e2;
                }
            }
        } else if (fmt == 21) {
            // IQ3_S: d[2], qs[64], qh[8], signs[32], scales[4]
            float d = fp16_u16_to_f32((uint16_t)p[0] | ((uint16_t)p[1] << 8));
            const uint8_t* qs = p + 2;
            const uint8_t* qh = p + 66;
            const uint8_t* sg = p + 74;
            const uint8_t* sc = p + 106;
            for (int ib = 0; ib < 8; ++ib) {
                int s4 = (sc[ib >> 1] >> (4 * (ib & 1))) & 0xF;
                float db = d * (float)(1 + 2 * s4);
                for (int l = 0; l < 4; ++l) {
                    int idx1 = (int)qs[8 * ib + 2 * l + 0] | (((int)qh[ib] << (8 - 2 * l)) & 256);
                    int idx2 = (int)qs[8 * ib + 2 * l + 1] | (((int)qh[ib] << (7 - 2 * l)) & 256);
                    uint32_t g1 = d_iq3s_grid[idx1];
                    uint32_t g2 = d_iq3s_grid[idx2];
                    uint8_t sbyte = sg[4 * ib + l];
                    for (int j = 0; j < 4; ++j) {
                        float y1 = db * (float)((g1 >> (8 * j)) & 0xFFu) * ((sbyte & (1 << j)) ? -1.0f : 1.0f);
                        float y2 = db * (float)((g2 >> (8 * j)) & 0xFFu) * ((sbyte & (1 << (j + 4))) ? -1.0f : 1.0f);
                        int i1 = 32 * ib + 8 * l + j;
                        int i2 = 32 * ib + 8 * l + 4 + j;
                        double e1 = (double)y1 - (double)wx[i1];
                        double e2 = (double)y2 - (double)wx[i2];
                        double h1 = hx ? (double)hx[i1] : 1.0;
                        double h2 = hx ? (double)hx[i2] : 1.0;
                        acc += h1 * e1 * e1 + h2 * e2 * e2;
                    }
                }
            }
        }
    }

    __shared__ double sm[256];
    sm[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) mse_out[e] = sm[0];
}

// ---------------------------------------------------------------------------
// C ABI Exports for Python ctypes
// ---------------------------------------------------------------------------
static inline int eqat_fmt_bsize(int fmt) {
    if (fmt == 14) return 210; // Q6_K
    if (fmt == 13) return 176; // Q5_K
    if (fmt == 23) return 136; // IQ4_XS
    if (fmt == 21) return 110; // IQ3_S
    return 0;
}

static inline void eqat_launch_quant(int fmt, const float* d_W, const float* d_H, uint8_t* d_out, int64_t n_sb, int rtn) {
    if (fmt == 14) {
        k_quant_q6_k<<<(int)((n_sb + 7) / 8), 128>>>(d_W, d_H, d_out, n_sb, rtn);
    } else if (fmt == 13) {
        k_quant_q5_k<<<(int)((n_sb + 15) / 16), 128>>>(d_W, d_H, d_out, n_sb, rtn);
    } else if (fmt == 23) {
        k_quant_iq4_xs<<<(int)((n_sb + 15) / 16), 128>>>(d_W, d_H, d_out, n_sb, rtn);
    } else if (fmt == 21) {
        k_quant_iq3_s<<<(int)n_sb, 64>>>(d_W, d_H, d_out, n_sb, rtn);
    }
}

extern "C" {

int eqat_set_device(int gpu_id) {
    return (int)cudaSetDevice(gpu_id);
}

int eqat_quantize_f32(
    int fmt,            // 14 = Q6_K, 13 = Q5_K, 23 = IQ4_XS, 21 = IQ3_S
    const float* h_W,   // [n_sb * 256] host float32
    const float* h_H,   // [n_sb * 256] host float32 or nullptr
    uint8_t* h_out,     // [n_sb * bsize] host uint8
    int64_t n_sb,
    int rtn
) {
    int bsize = eqat_fmt_bsize(fmt);
    if (bsize <= 0) return -1;
    float *d_W = nullptr, *d_H = nullptr;
    uint8_t *d_out = nullptr;
    size_t w_bytes = (size_t)n_sb * 256 * sizeof(float);
    size_t o_bytes = (size_t)n_sb * bsize;
    cudaError_t e;
    if ((e = cudaMalloc(&d_W, w_bytes)) != cudaSuccess) return (int)e;
    if (h_H) {
        if ((e = cudaMalloc(&d_H, w_bytes)) != cudaSuccess) { cudaFree(d_W); return (int)e; }
    }
    if ((e = cudaMalloc(&d_out, o_bytes)) != cudaSuccess) { cudaFree(d_W); cudaFree(d_H); return (int)e; }

    cudaMemcpy(d_W, h_W, w_bytes, cudaMemcpyHostToDevice);
    if (h_H) cudaMemcpy(d_H, h_H, w_bytes, cudaMemcpyHostToDevice);

    eqat_launch_quant(fmt, d_W, d_H, d_out, n_sb, rtn);
    e = cudaDeviceSynchronize();
    if (e == cudaSuccess) {
        e = cudaMemcpy(h_out, d_out, o_bytes, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_W);
    cudaFree(d_H);
    cudaFree(d_out);
    return (int)e;
}

// Fast fused Q8_0 -> dequant -> quantize for a batch of experts' role matrix [n_e, rows, cols]
// h_H_cols is [n_e, cols] (broadcast across rows on GPU!)
__global__ void k_expand_h(
    const float* __restrict__ H_cols, // [n_e, cols]
    float* __restrict__ H_full,       // [n_e * rows * cols]
    int n_e, int rows, int cols
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n_e * rows * cols;
    if (idx >= total) return;
    int col = (int)(idx % cols);
    int e = (int)(idx / ((int64_t)rows * cols));
    H_full[idx] = H_cols[(int64_t)e * cols + col];
}

int eqat_quantize_q8_batch(
    int fmt,                  // 14 = Q6_K, 13 = Q5_K, 23 = IQ4_XS, 21 = IQ3_S
    const uint8_t* h_q8_raw,  // [n_e * rows * cols / 32 * 34]
    const float* h_H_cols,    // [n_e * cols] or nullptr
    uint8_t* h_out,           // [n_e * rows * cols / 256 * bsize]
    int n_e, int rows, int cols,
    int rtn
) {
    int64_t total_w = (int64_t)n_e * rows * cols;
    int64_t n_q8 = total_w / 32;
    int64_t n_sb = total_w / 256;
    int bsize = eqat_fmt_bsize(fmt);
    if (bsize <= 0) return -1;

    uint8_t *d_raw = nullptr, *d_out = nullptr;
    float *d_W = nullptr, *d_Hc = nullptr, *d_H = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_raw, (size_t)n_q8 * 34)) != cudaSuccess) return (int)e;
    if ((e = cudaMalloc(&d_W, (size_t)total_w * sizeof(float))) != cudaSuccess) { cudaFree(d_raw); return (int)e; }
    if ((e = cudaMalloc(&d_out, (size_t)n_sb * bsize)) != cudaSuccess) { cudaFree(d_raw); cudaFree(d_W); return (int)e; }
    if (h_H_cols && !rtn) {
        cudaMalloc(&d_Hc, (size_t)n_e * cols * sizeof(float));
        cudaMalloc(&d_H, (size_t)total_w * sizeof(float));
        cudaMemcpy(d_Hc, h_H_cols, (size_t)n_e * cols * sizeof(float), cudaMemcpyHostToDevice);
        int g = (int)((total_w + 255) / 256);
        k_expand_h<<<g, 256>>>(d_Hc, d_H, n_e, rows, cols);
    }

    cudaMemcpy(d_raw, h_q8_raw, (size_t)n_q8 * 34, cudaMemcpyHostToDevice);
    k_dequant_q8_0<<<(int)((total_w + 255) / 256), 256>>>(d_raw, d_W, n_q8);

    eqat_launch_quant(fmt, d_W, d_H, d_out, n_sb, rtn);
    e = cudaDeviceSynchronize();
    if (e == cudaSuccess) {
        e = cudaMemcpy(h_out, d_out, (size_t)n_sb * bsize, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_raw);
    cudaFree(d_W);
    cudaFree(d_out);
    cudaFree(d_Hc);
    cudaFree(d_H);
    return (int)e;
}

// Fast fused native BF16 -> dequant -> Block-AP quantize + optional exact per-expert Hessian-weighted MSE
int eqat_quantize_bf16_batch(
    int fmt,                    // 14 = Q6_K, 13 = Q5_K, 23 = IQ4_XS, 21 = IQ3_S
    const uint16_t* h_bf16_raw, // [n_exp * rows * cols] raw BF16 uint16
    const float* h_H_cols,      // [n_exp * cols] or nullptr
    uint8_t* h_out,             // [n_exp * rows * cols / 256 * bsize] or nullptr (if only MSE desired)
    int n_exp, int rows, int cols,
    int rtn,
    double* h_mse_out           // [n_exp] or nullptr
) {
    int64_t total_w = (int64_t)n_exp * rows * cols;
    int64_t n_sb = total_w / 256;
    int sb_per_e = (rows * cols) / 256;
    int bsize = eqat_fmt_bsize(fmt);
    if (bsize <= 0) return -1;

    uint16_t *d_raw = nullptr;
    uint8_t *d_out = nullptr;
    float *d_W = nullptr, *d_Hc = nullptr, *d_H = nullptr;
    double *d_mse = nullptr;
    cudaError_t e;
    if ((e = cudaMalloc(&d_raw, (size_t)total_w * sizeof(uint16_t))) != cudaSuccess) return (int)e;
    if ((e = cudaMalloc(&d_W, (size_t)total_w * sizeof(float))) != cudaSuccess) { cudaFree(d_raw); return (int)e; }
    if ((e = cudaMalloc(&d_out, (size_t)n_sb * bsize)) != cudaSuccess) { cudaFree(d_raw); cudaFree(d_W); return (int)e; }
    if (h_H_cols && (!rtn || h_mse_out != nullptr)) {
        if ((e = cudaMalloc(&d_Hc, (size_t)n_exp * cols * sizeof(float))) != cudaSuccess) {
            cudaFree(d_raw); cudaFree(d_W); cudaFree(d_out); return (int)e;
        }
        if ((e = cudaMalloc(&d_H, (size_t)total_w * sizeof(float))) != cudaSuccess) {
            cudaFree(d_raw); cudaFree(d_W); cudaFree(d_out); cudaFree(d_Hc); return (int)e;
        }
        cudaMemcpy(d_Hc, h_H_cols, (size_t)n_exp * cols * sizeof(float), cudaMemcpyHostToDevice);
        k_expand_h<<<(int)((total_w + 255) / 256), 256>>>(d_Hc, d_H, n_exp, rows, cols);
    }
    if (h_mse_out != nullptr) {
        if ((e = cudaMalloc(&d_mse, (size_t)n_exp * sizeof(double))) != cudaSuccess) {
            cudaFree(d_raw); cudaFree(d_W); cudaFree(d_out); cudaFree(d_Hc); cudaFree(d_H); return (int)e;
        }
    }

    cudaMemcpy(d_raw, h_bf16_raw, (size_t)total_w * sizeof(uint16_t), cudaMemcpyHostToDevice);
    k_dequant_bf16<<<(int)((total_w + 255) / 256), 256>>>(d_raw, d_W, total_w);

    eqat_launch_quant(fmt, d_W, d_H, d_out, n_sb, rtn);

    if (h_mse_out != nullptr) {
        k_wmse_packed<<<n_exp, 256>>>(fmt, d_W, d_H, d_out, d_mse, n_exp, sb_per_e);
    }

    e = cudaDeviceSynchronize();
    if (e == cudaSuccess && h_out != nullptr) {
        e = cudaMemcpy(h_out, d_out, (size_t)n_sb * bsize, cudaMemcpyDeviceToHost);
    }
    if (e == cudaSuccess && h_mse_out != nullptr) {
        e = cudaMemcpy(h_mse_out, d_mse, (size_t)n_exp * sizeof(double), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_raw);
    cudaFree(d_W);
    cudaFree(d_out);
    cudaFree(d_Hc);
    cudaFree(d_H);
    cudaFree(d_mse);
    return (int)e;
}

// Fast per-expert Hessian-weighted energy ||W||_H^2 from Q8_0 raw bytes
__global__ void k_q8_energy(
    const uint8_t* __restrict__ raw,   // [n_e * rows * cols / 32 * 34]
    const float* __restrict__ H_cols,  // [n_e * cols]
    double* __restrict__ energy_out,   // [n_e]
    int n_e, int rows, int cols
) {
    int e = blockIdx.x;
    if (e >= n_e) return;
    int tid = threadIdx.x;
    int64_t n_blk_e = ((int64_t)rows * cols) / 32;
    const uint8_t* base = raw + (int64_t)e * n_blk_e * 34;
    const float* he = H_cols + (int64_t)e * cols;

    double acc = 0.0;
    for (int64_t b = tid; b < n_blk_e; b += blockDim.x) {
        const uint8_t* p = base + b * 34;
        uint16_t du = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
        float d = fp16_u16_to_f32(du);
        int col0 = (int)((b * 32) % cols);
        double bsum = 0.0;
        for (int j = 0; j < 32; ++j) {
            float w = d * (float)((int8_t)p[2 + j]);
            bsum += (double)he[col0 + j] * (double)w * (double)w;
        }
        acc += bsum;
    }
    __shared__ double sm[256];
    sm[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) energy_out[e] += sm[0];
}

int eqat_q8_energy(
    const uint8_t* h_q8_raw,
    const float* h_H_cols,
    double* h_energy_inout,
    int n_e, int rows, int cols
) {
    int64_t n_q8 = ((int64_t)n_e * rows * cols) / 32;
    uint8_t* d_raw = nullptr;
    float* d_H = nullptr;
    double* d_en = nullptr;
    cudaMalloc(&d_raw, (size_t)n_q8 * 34);
    cudaMalloc(&d_H, (size_t)n_e * cols * sizeof(float));
    cudaMalloc(&d_en, (size_t)n_e * sizeof(double));
    cudaMemcpy(d_raw, h_q8_raw, (size_t)n_q8 * 34, cudaMemcpyHostToDevice);
    cudaMemcpy(d_H, h_H_cols, (size_t)n_e * cols * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_en, h_energy_inout, (size_t)n_e * sizeof(double), cudaMemcpyHostToDevice);
    k_q8_energy<<<n_e, 256>>>(d_raw, d_H, d_en, n_e, rows, cols);
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) {
        e = cudaMemcpy(h_energy_inout, d_en, (size_t)n_e * sizeof(double), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_raw);
    cudaFree(d_H);
    cudaFree(d_en);
    return (int)e;
}

} // extern "C"

// src/models/muse_glimmer/mg_kernels.cu - Explicit-stream CUDA kernels for Muse Glimmer 1.5 Day-0.
#include "mg_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

#include "slender/kernels/code_strips_cuda.hpp"

namespace slender::muse_glimmer {
namespace {

inline cudaStream_t to_stream(void* s) { return reinterpret_cast<cudaStream_t>(s); }

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("muse_glimmer CUDA error in ") + name + ": " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16 h = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t b) {
    __half h = *reinterpret_cast<const __half*>(&b);
    return __half2float(h);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__global__ void k_embed_lookup_q4(const uint8_t* __restrict__ packed,
                                  const uint16_t* __restrict__ scales_f16,
                                  const uint16_t* __restrict__ offsets_f16,
                                  int hidden, int64_t token_id, float* __restrict__ out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    const int groups = hidden / 256;
    const int g = c / 256;
    const uint8_t byte = packed[token_id * (hidden / 2) + (c >> 1)];
    const uint32_t q = (c & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
    const float s = f16_bits_to_f32(scales_f16[token_id * groups + g]);
    const float off = f16_bits_to_f32(offsets_f16[token_id * groups + g]);
    out[c] = (static_cast<float>(q) + off) * s;
}

__global__ void k_rmsnorm(const float* __restrict__ x, const uint16_t* __restrict__ w_bf16,
                          int n, float eps, float weight_offset, float* __restrict__ out) {
    __shared__ float s_sum[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    float local_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = x[i];
        local_sq += v * v;
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        total_sq = (lane < n_warps) ? s_sum[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_sum[0] = rsqrtf(total_sq / static_cast<float>(n) + eps);
    }
    __syncthreads();

    const float inv_rms = s_sum[0];
    if (w_bf16 == nullptr) {
        for (int i = tid; i < n; i += blockDim.x) {
            out[i] = x[i] * inv_rms;
        }
    } else {
        for (int i = tid; i < n; i += blockDim.x) {
            out[i] = x[i] * inv_rms * (weight_offset + bf16_bits_to_f32(w_bf16[i]));
        }
    }
}

__global__ void k_qk_norm_scaled(const float* __restrict__ x, int head_dim, float eps,
                                 float scale_factor, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xh = x + static_cast<int64_t>(h) * head_dim;
    float* oh = out + static_cast<int64_t>(h) * head_dim;

    __shared__ float s_sum[32];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    float local_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float v = xh[i];
        local_sq += v * v;
    }
    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) s_sum[warp] = local_sq;
    __syncthreads();

    if (warp == 0) {
        float total_sq = (lane < n_warps) ? s_sum[lane] : 0.0f;
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) s_sum[0] = rsqrtf(total_sq / static_cast<float>(head_dim) + eps) * scale_factor;
    }
    __syncthreads();

    const float coeff = s_sum[0];
    for (int i = tid; i < head_dim; i += blockDim.x) {
        oh[i] = xh[i] * coeff;
    }
}

__global__ void k_rope_half_split(float* __restrict__ x, int head_dim, int pos, float rope_theta) {
    const int h = blockIdx.x;
    const int half = head_dim >> 1;
    const int d = threadIdx.x;
    if (d >= half) return;

    float* xh = x + static_cast<int64_t>(h) * head_dim;
    const float exponent = -2.0f * static_cast<float>(d) / static_cast<float>(head_dim);
    const float inv_freq = powf(rope_theta, exponent);
    const float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    sincosf(angle, &s, &c);

    const float x0 = xh[d];
    const float x1 = xh[d + half];
    xh[d] = x0 * c - x1 * s;
    xh[d + half] = x1 * c + x0 * s;
}

__global__ void k_kv_store_bf16(const float* __restrict__ k, const float* __restrict__ v,
                                int kv_dim, int64_t slot,
                                uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kv_dim) return;
    const int64_t off = slot * kv_dim + i;
    k_cache[off] = f32_to_bf16_bits(k[i]);
    v_cache[off] = f32_to_bf16_bits(v[i]);
}

// Single-token GQA decode attention with online softmax in FP32.
// One block per Q head; blockDim.x == 128 (or head_dim <= 256).
__global__ void k_gqa_attn_decode_bf16(const float* __restrict__ q,
                                       const uint16_t* __restrict__ k_cache,
                                       const uint16_t* __restrict__ v_cache,
                                       int n_kv_heads, int gqa_ratio, int head_dim,
                                       int pos, int start_pos, int kv_cap, float scale,
                                       float* __restrict__ out) {
    const int qh = blockIdx.x;
    const int kvh = qh / gqa_ratio;
    const int kv_dim = n_kv_heads * head_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    extern __shared__ float shmem[];
    float* s_q = shmem;                   // [head_dim]
    float* s_acc = shmem + head_dim;      // [head_dim]
    float* s_red = s_acc + head_dim;      // [32]

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q[qh * head_dim + d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (int t = start_pos; t <= pos; ++t) {
        const int64_t slot = static_cast<int64_t>(t % kv_cap);
        const int64_t base = slot * kv_dim + static_cast<int64_t>(kvh) * head_dim;

        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += s_q[d] * bf16_bits_to_f32(k_cache[base + d]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();

        if (warp == 0) {
            float total = (lane < n_warps) ? s_red[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0) s_red[0] = total * scale;
        }
        __syncthreads();

        const float score = s_red[0];
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p = expf(score - new_max);
        l_sum = l_sum * alpha + p;
        m_max = new_max;

        for (int d = tid; d < head_dim; d += blockDim.x) {
            s_acc[d] = s_acc[d] * alpha + p * bf16_bits_to_f32(v_cache[base + d]);
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out[qh * head_dim + d] = s_acc[d] * inv_l;
    }
}

__global__ void k_sigmoid_gate_mul(const float* __restrict__ gate, const float* __restrict__ x,
                                   int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    out[i] = sig * x[i];
}

__global__ void k_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
                         int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float silu = g / (1.0f + expf(-g));
    out[i] = silu * up[i];
}

__global__ void k_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
}

__global__ void k_logit_mul_softcap(float* __restrict__ logits, int n, float output_mul, float softcap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = logits[i] * output_mul;
    logits[i] = (softcap > 0.0f) ? (softcap * tanhf(v / softcap)) : v;
}

__global__ void k_argmax_f32(const float* __restrict__ logits, int n, int32_t* __restrict__ out_idx) {
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        const float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < (blockDim.x >> 5)) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < (blockDim.x >> 5)) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) *out_idx = wi;
    }
}

}  // namespace

bool mg_embed_lookup_q4(const uint8_t* d_packed, const uint16_t* d_scales_f16, const uint16_t* d_offsets_f16,
                        int hidden, int32_t token_id, float* d_out, void* stream, std::string& err) {
    const int threads = 256;
    const int blocks = (hidden + threads - 1) / threads;
    k_embed_lookup_q4<<<blocks, threads, 0, to_stream(stream)>>>(
        d_packed, d_scales_f16, d_offsets_f16, hidden, static_cast<int64_t>(token_id), d_out);
    return check_launch("mg_embed_lookup_q4", err);
}

bool mg_rmsnorm(const float* d_x, const uint16_t* d_weight_bf16, int n, float eps, float* d_out,
                void* stream, std::string& err, float weight_offset) {
    const int threads = 256;
    k_rmsnorm<<<1, threads, 0, to_stream(stream)>>>(d_x, d_weight_bf16, n, eps, weight_offset, d_out);
    return check_launch("mg_rmsnorm", err);
}

bool mg_qk_norm_scaled(const float* d_x, int n_heads, int head_dim, float eps, float scale_factor,
                       float* d_out, void* stream, std::string& err) {
    const int threads = (head_dim >= 128) ? 128 : 64;
    k_qk_norm_scaled<<<n_heads, threads, 0, to_stream(stream)>>>(d_x, head_dim, eps, scale_factor, d_out);
    return check_launch("mg_qk_norm_scaled", err);
}

bool mg_rope_half_split(float* d_x, int n_heads, int head_dim, int pos, float rope_theta,
                        void* stream, std::string& err) {
    const int half = head_dim >> 1;
    const int threads = ((half + 31) / 32) * 32;
    k_rope_half_split<<<n_heads, threads, 0, to_stream(stream)>>>(d_x, head_dim, pos, rope_theta);
    return check_launch("mg_rope_half_split", err);
}

bool mg_kv_store_bf16(const float* d_k, const float* d_v, int kv_dim, int slot,
                      uint16_t* d_k_cache, uint16_t* d_v_cache, void* stream, std::string& err) {
    const int threads = 128;
    const int blocks = (kv_dim + threads - 1) / threads;
    k_kv_store_bf16<<<blocks, threads, 0, to_stream(stream)>>>(
        d_k, d_v, kv_dim, static_cast<int64_t>(slot), d_k_cache, d_v_cache);
    return check_launch("mg_kv_store_bf16", err);
}

bool mg_gqa_attn_decode_bf16(const float* d_q, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
                             int n_q_heads, int n_kv_heads, int head_dim,
                             int pos, int start_pos, int kv_cap, float scale,
                             float* d_out, void* stream, std::string& err) {
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || kv_cap <= 0 || start_pos < 0 || pos < start_pos) {
        err = "muse_glimmer: invalid parameters to mg_gqa_attn_decode_bf16";
        return false;
    }
    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int threads = (head_dim >= 128) ? 128 : 64;
    const size_t shmem = static_cast<size_t>(2 * head_dim + 32) * sizeof(float);
    k_gqa_attn_decode_bf16<<<n_q_heads, threads, shmem, to_stream(stream)>>>(
        d_q, d_k_cache, d_v_cache, n_kv_heads, gqa_ratio, head_dim, pos, start_pos, kv_cap, scale, d_out);
    return check_launch("mg_gqa_attn_decode_bf16", err);
}

bool mg_sigmoid_gate_mul(const float* d_gate, const float* d_x, int n, float* d_out,
                         void* stream, std::string& err) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    k_sigmoid_gate_mul<<<blocks, threads, 0, to_stream(stream)>>>(d_gate, d_x, n, d_out);
    return check_launch("mg_sigmoid_gate_mul", err);
}

bool mg_swiglu(const float* d_gate, const float* d_up, int n, float* d_out,
               void* stream, std::string& err) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    k_swiglu<<<blocks, threads, 0, to_stream(stream)>>>(d_gate, d_up, n, d_out);
    return check_launch("mg_swiglu", err);
}

bool mg_add_inplace(float* d_dst, const float* d_src, int n, void* stream, std::string& err) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    k_add_inplace<<<blocks, threads, 0, to_stream(stream)>>>(d_dst, d_src, n);
    return check_launch("mg_add_inplace", err);
}

bool mg_logit_mul_softcap(float* d_logits, int n, float output_mul, float softcap,
                          void* stream, std::string& err) {
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    k_logit_mul_softcap<<<blocks, threads, 0, to_stream(stream)>>>(d_logits, n, output_mul, softcap);
    return check_launch("mg_logit_mul_softcap", err);
}

bool mg_argmax_f32(const float* d_logits, int n, int32_t* d_out_idx, void* stream, std::string& err) {
    if (d_logits == nullptr || d_out_idx == nullptr || n <= 0) {
        err = "muse_glimmer: invalid arguments to mg_argmax_f32";
        return false;
    }
    k_argmax_f32<<<1, 256, 0, to_stream(stream)>>>(d_logits, n, d_out_idx);
    return check_launch("mg_argmax_f32", err);
}

// ============================================================================
// MG-4: Exact fractional_q4 g32 global KV cache (4,160 B/tok vs 8,192 B/tok BF16)
// ============================================================================

namespace {

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__global__ void k_kv_store_q4g32_one(const float* __restrict__ src, int kv_dim, int64_t slot,
                                     uint8_t* __restrict__ q4, uint16_t* __restrict__ scales_f16,
                                     uint16_t* __restrict__ mins_f16) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int n_groups = kv_dim >> 5;
    if (g >= n_groups) return;
    const int base = g << 5;
    float mn = src[base];
    float mx = mn;
    for (int i = 1; i < 32; ++i) {
        const float v = src[base + i];
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const float span = mx - mn;
    const float scale = (span > 0.0f) ? (span / 15.0f) : 1.0f;
    const float inv_scale = (span > 0.0f) ? (15.0f / span) : 0.0f;
    scales_f16[slot * n_groups + g] = f32_to_f16_bits(scale);
    mins_f16[slot * n_groups + g] = f32_to_f16_bits(mn);
    uint8_t* dst = q4 + slot * (kv_dim >> 1) + (g << 4);
    for (int i = 0; i < 16; ++i) {
        float q0 = rintf((src[base + i * 2] - mn) * inv_scale);
        float q1 = rintf((src[base + i * 2 + 1] - mn) * inv_scale);
        q0 = fminf(fmaxf(q0, 0.0f), 15.0f);
        q1 = fminf(fmaxf(q1, 0.0f), 15.0f);
        dst[i] = static_cast<uint8_t>(static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 4));
    }
}

__global__ void k_gqa_attn_decode_q4g32(const float* __restrict__ q,
                                        const uint8_t* __restrict__ k_q4,
                                        const uint16_t* __restrict__ k_sc,
                                        const uint16_t* __restrict__ k_mn,
                                        const uint8_t* __restrict__ v_q4,
                                        const uint16_t* __restrict__ v_sc,
                                        const uint16_t* __restrict__ v_mn,
                                        int n_q_heads, int n_kv_heads, int head_dim,
                                        int pos, int start_pos, int kv_cap, float scale,
                                        float* __restrict__ out) {
    extern __shared__ float smem[];
    const int qh = blockIdx.x;
    const int tid = threadIdx.x;
    if (qh >= n_q_heads) return;
    const int group_size = n_q_heads / n_kv_heads;
    const int kvh = qh / group_size;
    const int kv_dim = n_kv_heads * head_dim;
    const int n_groups = kv_dim >> 5;
    const int head_groups = head_dim >> 5;
    const int kvh_g_off = kvh * head_groups;

    float* s_q = smem;
    float* s_acc = smem + head_dim;
    float* s_red = smem + 2 * head_dim;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_warps = blockDim.x >> 5;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q[qh * head_dim + d];
        s_acc[d] = 0.0f;
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    for (int p = start_pos; p <= pos; ++p) {
        const int64_t slot = static_cast<int64_t>(p % kv_cap);
        const uint8_t* kb = k_q4 + slot * (kv_dim >> 1) + kvh * (head_dim >> 1);
        const uint8_t* vb = v_q4 + slot * (kv_dim >> 1) + kvh * (head_dim >> 1);
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            const int g = kvh_g_off + (d >> 5);
            const float sc = f16_bits_to_f32(k_sc[slot * n_groups + g]);
            const float mn = f16_bits_to_f32(k_mn[slot * n_groups + g]);
            const uint8_t byte = kb[d >> 1];
            const float qv = static_cast<float>((d & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu));
            dot += s_q[d] * (qv * sc + mn);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float total = (lane < n_warps) ? s_red[lane] : 0.0f;
            total = warp_reduce_sum(total);
            if (lane == 0) s_red[0] = total * scale;
        }
        __syncthreads();
        const float score = s_red[0];
        const float new_max = fmaxf(m_max, score);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float w_p = expf(score - new_max);
        l_sum = l_sum * alpha + w_p;
        m_max = new_max;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            const int g = kvh_g_off + (d >> 5);
            const float sc = f16_bits_to_f32(v_sc[slot * n_groups + g]);
            const float mn = f16_bits_to_f32(v_mn[slot * n_groups + g]);
            const uint8_t byte = vb[d >> 1];
            const float qv = static_cast<float>((d & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu));
            s_acc[d] = s_acc[d] * alpha + w_p * (qv * sc + mn);
        }
        __syncthreads();
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out[qh * head_dim + d] = s_acc[d] * inv_l;
    }
}

}  // namespace

bool mg_kv_store_q4g32(const float* d_k, const float* d_v, int kv_dim, int slot,
                       uint8_t* d_k_q4, uint16_t* d_k_scales_f16, uint16_t* d_k_mins_f16,
                       uint8_t* d_v_q4, uint16_t* d_v_scales_f16, uint16_t* d_v_mins_f16,
                       void* stream, std::string& err) {
    if (kv_dim <= 0 || (kv_dim % 32) != 0) {
        err = "muse_glimmer: kv_dim must be a positive multiple of 32 for Q4g32 KV";
        return false;
    }
    const int n_groups = kv_dim >> 5;
    const int threads = 64;
    const int blocks = (n_groups + threads - 1) / threads;
    k_kv_store_q4g32_one<<<blocks, threads, 0, to_stream(stream)>>>(
        d_k, kv_dim, static_cast<int64_t>(slot), d_k_q4, d_k_scales_f16, d_k_mins_f16);
    if (!check_launch("mg_kv_store_q4g32 (K)", err)) return false;
    k_kv_store_q4g32_one<<<blocks, threads, 0, to_stream(stream)>>>(
        d_v, kv_dim, static_cast<int64_t>(slot), d_v_q4, d_v_scales_f16, d_v_mins_f16);
    return check_launch("mg_kv_store_q4g32 (V)", err);
}

bool mg_gqa_attn_decode_q4g32(const float* d_q,
                              const uint8_t* d_k_q4, const uint16_t* d_k_scales_f16, const uint16_t* d_k_mins_f16,
                              const uint8_t* d_v_q4, const uint16_t* d_v_scales_f16, const uint16_t* d_v_mins_f16,
                              int n_q_heads, int n_kv_heads, int head_dim,
                              int pos, int start_pos, int kv_cap, float scale,
                              float* d_out, void* stream, std::string& err) {
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || (head_dim % 32) != 0 ||
        kv_cap <= 0 || start_pos < 0 || pos < start_pos) {
        err = "muse_glimmer: invalid parameters to mg_gqa_attn_decode_q4g32";
        return false;
    }
    const int threads = 128;
    const size_t smem = static_cast<size_t>(2 * head_dim + 32) * sizeof(float);
    k_gqa_attn_decode_q4g32<<<n_q_heads, threads, smem, to_stream(stream)>>>(
        d_q, d_k_q4, d_k_scales_f16, d_k_mins_f16, d_v_q4, d_v_scales_f16, d_v_mins_f16,
        n_q_heads, n_kv_heads, head_dim, pos, start_pos, kv_cap, scale, d_out);
    return check_launch("mg_gqa_attn_decode_q4g32", err);
}

bool mg_linear_w4a16(const slender::kernels::IntGroups& desc, const slender::kernels::StripLayout& layout,
                     const uint8_t* d_w_buf, const float* d_x, int64_t m, float* d_y,
                     void* stream, std::string& err) {
    return slender::kernels::cs_cuda_gemm_4bit_w4a16(desc, layout, d_w_buf, d_x, m, d_y, stream, err);
}

}  // namespace slender::muse_glimmer

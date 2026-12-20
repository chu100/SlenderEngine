// src/kernels/cuda/ple.cu - P2.S4: the PLE block's GPU half.
//
// See include/slender/kernels/ple.hpp for the structure and for the `normalized`-is-the-conv-input finding.
//
// The legacy arithmetic below follows the captured CPU ggml graph
// (`bench/micro/ple_in.bin` / `ple_out.bin`, produced by `ple_layer_xcheck.cpp`):
//
//   * `rms_norm` accumulates `(double)(x*x)` with the PRODUCT rounded in f32 first - that is literally what
//     `ggml_compute_forward_rms_norm_f32` does (`sum += (ggml_float)(x[i00]*x[i00])` with `ggml_float` =
//     double), and it is not the same as accumulating in f32 or as widening before the multiply.
//   * `silu` is `x / (1 + expf(-x))` in f32, which is `ggml_silu_f32`.
//   * the gate's `sqrt` and `sigmoid` are f32.
//
// The opt-in native BF16 path replaces only ple_value with the pinned CUDA single-token BF16/F32 MMVF.
// A separate opt-in native postops path follows the pinned CUDA arithmetic after both projections.
#include "slender/kernels/ple.hpp"
#include "slender/kernels/bf16_gemv.hpp"
#include "slender/kernels/f16_bits.hpp"
#include "slender/kernels/ngram.hpp"
#include "slender/kernels/quantize_act.hpp"
#include "slender/kernels/s2_gemv_q8.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/native_ple_postops.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace slender::kernels {
namespace {

constexpr int THREADS = 256;
bool native_bf16 = false;
bool native_postops = false;

bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa < bb ? bb - aa < a_bytes : aa - bb < b_bytes;
}

template <int HcDim>
__global__ void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= HcDim) return;
    float* column = history + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

__global__ void history_advance_kernel_rt(float* __restrict__ history, const float* __restrict__ normalized, int hc_dim) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= hc_dim) return;
    float* column = history + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

__device__ __forceinline__ uint16_t bf16_bits(float f) {
    uint32_t i;
    memcpy(&i, &f, 4);
    // a NaN stays a quiet NaN, as in bf16_bits.hpp: the rounding add would carry it into -0 or inf
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

__device__ __forceinline__ float bf16_float(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    memcpy(&f, &i, 4);
    return f;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

/// Block-wide sum in double, broadcast to all threads.  The leading `__syncthreads` matters: the result is
/// read out of `scratch[0]` and a later call reuses the array, so without a barrier a fast thread can
/// overwrite it before a slow one has read it - invisible in most runs and a slightly different norm when it
/// fires.
__device__ double block_sum(double v, double* scratch) {
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
    if (warp == 0)
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

/// `grouped_norm`, ONE BLOCK PER STREAM.  The ggml form is `reshape_3d(x, n_embd, hc, T)` then
/// `rms_norm(..., eps) * w`, so ne0 = n_embd is the reduction axis and each hc stream is normalised on its
/// own.  In the flat ggml layout (ne0 fastest) stream c occupies [c*n_embd, (c+1)*n_embd).
__global__ void gnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, int n_embd, float eps) {
    __shared__ double scratch[8];
    const int c = blockIdx.x;
    const float* xc = x + (size_t) c * n_embd;
    const float* wc = w + (size_t) c * n_embd;
    float* yc = y + (size_t) c * n_embd;

    double acc = 0.0;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        // The PRODUCT is rounded in f32 before it is widened - `(ggml_float)(x[i00]*x[i00])`.
        const float sq = xc[d] * xc[d];
        acc += (double) sq;
    }
    const float mean = (float) (block_sum(acc, scratch) / (double) n_embd);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) yc[d] = xc[d] * scale * wc[d];
}

/// `s[c] = sum_d key[c][d]*query[c][d] / sqrt(n_embd)`, then the signed square root and the sigmoid.
///
/// `mag = sqrt(clamp(|s|, 1e-6, inf))` and `gate = sigmoid(sgn(s) * mag)`.  The clamp is a floor on |s|, so
/// it only bites near zero; the SIGN is carried separately, which is what keeps the gate symmetric about 0.5.
__global__ void gate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                            float* __restrict__ gate, int n_embd, float inv_sqrt_n) {
    __shared__ double scratch[8];
    const int c = blockIdx.x;
    const float* kc = key + (size_t) c * n_embd;
    const float* qc = query + (size_t) c * n_embd;
    double acc = 0.0;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) acc += (double) (kc[d] * qc[d]);
    const float s = (float) (block_sum(acc, scratch) / (double) 1.0) * inv_sqrt_n;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    if (threadIdx.x == 0) gate[c] = 1.0f / (1.0f + expf(-(sgn * mag)));
}

/// `gated[c][d] = value[d] * gate[c]` - the value broadcast across the hc streams.
__global__ void bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                             float* __restrict__ gated, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * hc) return;
    gated[i] = value[i % n_embd] * gate[i / n_embd];
}

/// The depthwise causal dilated conv, then SiLU.  One thread per channel.
///
/// `out[c] = sum_k kW[k][c] * terms[t - (kern-1-k)*dil][c]` with `t = hist` (the first new position), so tap k
/// reads row `hist - (kern-1-k)*dil` of `[history | new]`.  For the real geometry (kern 4, dil 3, hist 9) the
/// four taps read rows 0, 3, 6 and 9 - and row 9 is the NEW row, which is the only one beyond the history.
/// That is why no `terms` buffer is built: three taps come from the caller's history and one from `norm`.
///
/// `kW` IS GGML-NATIVE: `kW[k + kern*c]`.  The manifest's shape is [4, 10240] with ne0 = 4 fast, and
/// `ref/ngram.py`'s (4, 10240) numpy `kernel[k][c]` is the TRANSPOSE of that.  The source's own view
/// (`ggml_view_2d(model.layers[il].ple_conv1d, 1, hc_dim, nb[1], k*nb[0])`) settles which one is meant.
__global__ void conv_kernel(const float* __restrict__ hist, const float* __restrict__ norm,
                            const uint16_t* __restrict__ kW, float* __restrict__ out, int hc_dim, int kern,
                            int dil, int nhist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int row = nhist - (kern - 1 - k) * dil;      // tap 0 reads the FURTHEST back
        // ROW-FASTEST: `hist[row + nhist*c]`.  The conv state is `ggml_reshape_3d(state, d_conv-1,
        // conv_channels, n_seqs)`, so ne0 = hist varies fastest and the flat index is row + hist*channel.
        // Channel-slowest (`row*hc_dim + c`) is the natural thing to write and would read a transposed state -
        // `ple_layer_xcheck.cpp` L79-83 records getting this wrong once already.
        const float v = (row == nhist) ? norm[c] : hist[(size_t) row + (size_t) nhist * c];
        acc += f32_from_f16(kW[k + kern * c]) * v;
    }
    out[c] = silu_f(acc);
}

/// `result = hidden + gated + conv`, elementwise over hc_dim.
__global__ void add3_kernel(const float* __restrict__ hidden, const float* __restrict__ gated,
                            const float* __restrict__ conv, float* __restrict__ result, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = hidden[i] + gated[i] + conv[i];
}

/// `y[o] = sum_i bf16(x[i]) * bf16(w[o*n_in + i])`.  The weight is BF16 and so is the ACTIVATION, which is
/// the contract for a BF16 tensor (`docs/activation-contract.md`); with both sides bf16 the products are
/// exact in f32 and only the summation order differs from ggml's.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                 float* __restrict__ y, int n_in, int n_out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t) o * n_in;
    double acc = 0.0;
    for (int i = 0; i < n_in; ++i) acc += (double) bf16_float(x[i]) * (double) bf16_float(row[i]);
    y[o] = (float) acc;
}

__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_bits(x[i]);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ple_block: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void ple_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool ple_native_bf16_enabled() { return native_bf16; }
void ple_set_native_postops(bool enabled) { native_postops = enabled; }
bool ple_native_postops_enabled() { return native_postops; }

void ple_history_advance(float* hist, const float* normalized, void* stream, int n_embd) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (n_embd <= 0)
        throw std::invalid_argument("ple_history_advance: invalid n_embd");
    const int hc_dim = NG_HC * n_embd;
    if (overlap(hist, (size_t) NG_HIST * hc_dim * sizeof(float),
                normalized, (size_t) hc_dim * sizeof(float)))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    const int grid = (hc_dim + THREADS - 1) / THREADS;
    if (hc_dim == 10240)
        history_advance_kernel<10240><<<grid, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized);
    else if (hc_dim == 8192)
        history_advance_kernel<8192><<<grid, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized);
    else
        history_advance_kernel_rt<<<grid, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized, hc_dim);
    ck(cudaGetLastError(), "history advance launch");
}

bool ple_block_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint64_t ple_block_scratch_bytes(int n_embd) {
    // five hc_dim floats + n_embd + hc, then the Q8 activation image, then the BF16 embedding copy, each
    // 16-byte aligned because `d_scratch` is cast to `float*` and `d_act` to `uint8_t*` at those offsets.
    const int embd = n_embd > 0 ? n_embd : NG_N_EMBD;
    const int hc_dim = NG_HC * embd;
    const size_t f = (size_t) (5 * hc_dim + embd + NG_HC) * sizeof(float);
    const size_t q = (size_t) (embd / 32) * 34;
    const size_t e = (size_t) embd * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream, int n_embd_arg) {
    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key && (!emb || !hidden || !hist_rows || !out.result || !scratch || !stream ||
                       !w.key_native_q8_1 || !native_mmvq_supported(w.key_native_type)))
        throw std::invalid_argument("ple_block: native key requires a supported native MMVQ weight type, input/output, private scratch and explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = n_embd_arg > 0 ? n_embd_arg : (w.n_embd > 0 ? w.n_embd : NG_N_EMBD);
    if (n_embd != 2560 && n_embd != 2048)
        throw std::invalid_argument("ple_block: unsupported n_embd=" + std::to_string(n_embd) + " (expected 2560 or 2048)");
    const int hc = NG_HC, hc_dim = hc * n_embd;
    const size_t float_bytes = (size_t) (5 * hc_dim + n_embd + hc) * sizeof(float);
    const size_t scratch_bytes = (size_t) ple_block_scratch_bytes(n_embd);
    cudaStream_t st = (cudaStream_t) stream;

    // One allocation for every intermediate.
    //
    // THE ENGINE WILL NOT DO THIS.  P2.T10 requires zero token-path allocations, and the fix is the same one
    // `gr_read` already uses: a caller-owned workspace carved once at startup.  It is done this way here
    // because this function's job in P2.S4 is to be CORRECT and comparable against the oracle, and matching
    // `shared_expert.cu`'s existing shape keeps the diff small.  Recorded rather than hidden.
    //
    // FIVE SEPARATE hc_dim BUFFERS, deliberately.  `key` and `normalized` are both needed at the end for the
    // oracle comparison, so aliasing one onto the other - which the first version did - silently returns the
    // WRONG `key`.  Two buffers of the same size look like an obvious saving and the only thing it saves is
    // 40 KB.
    // **THE WORKSPACE IS CARVED FROM THE CALLER'S, NOT ALLOCATED.**  Three `cudaMalloc`s and a
    // `cudaStreamSynchronize` used to live here, and inside a stream capture both are errors: the engine
    // reported `ple_block: scratch: operation not permitted when stream is capturing`, and a token-path
    // allocation is a P2.T10 violation besides.  The comment this replaces already said the right shape was
    // "a caller-owned workspace carved once at startup"; this is that.
    const size_t q8_bytes = (size_t) (n_embd / 32) * 34;
    if (scratch == nullptr) {
        std::fprintf(stderr, "ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)\n");
        std::exit(1);
    }
    const struct Export { const float* pointer; size_t count; const char* name; } exports[] = {
        {out.key, (size_t) hc_dim, "key"}, {out.value, (size_t) n_embd, "value"},
        {out.gate, (size_t) hc, "gate"}, {out.gated, (size_t) hc_dim, "gated"},
        {out.normalized, (size_t) hc_dim, "normalized"}, {out.conv, (size_t) hc_dim, "conv"},
        {out.result, (size_t) hc_dim, "result"}
    };
    for (const auto& item : exports) {
        if (overlap(item.pointer, item.count * sizeof(float), scratch, scratch_bytes))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");
    }
    if (native_key) {
        const size_t native_bytes = native_q8_1_bytes(n_embd);
        const size_t weight_bytes = native_mmvq_weight_bytes(w.key_native_type, n_embd, hc_dim);
        if ((reinterpret_cast<uintptr_t>(w.key_native_data) & 3u) ||
            (reinterpret_cast<uintptr_t>(w.key_native_q8_1) & 3u))
            throw std::invalid_argument("ple_block: native key buffers require four-byte alignment");
        const struct Region { const void* pointer; size_t bytes; } regions[] = {
            {scratch, scratch_bytes}, {emb, (size_t) n_embd * 4},
            {hidden, (size_t) hc_dim * 4}, {hist_rows, (size_t) NG_HIST * hc_dim * 4},
            {w.key_native_data, weight_bytes}, {w.value_bf16, (size_t) n_embd * n_embd * 2},
            {w.norm_key, (size_t) hc_dim * 4}, {w.norm_query, (size_t) hc_dim * 4},
            {w.norm_conv, (size_t) hc_dim * 4}, {w.conv1d_f16, (size_t) PLE_CONV_KERNEL * hc_dim * 2}
        };
        for (const auto& region : regions)
            if (overlap(w.key_native_q8_1, native_bytes, region.pointer, region.bytes))
                throw std::invalid_argument("ple_block: native key scratch overlaps workspace, input or weight");
        for (const auto& item : exports)
            if (overlap(w.key_native_q8_1, native_bytes, item.pointer, item.count * sizeof(float)))
                throw std::invalid_argument(std::string("ple_block: native key scratch overlaps output ") + item.name);
    }
    uint8_t* base = (uint8_t*) scratch;
    float* d_scratch = (float*) base;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_bytes + 15) & ~(size_t) 15));
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;

    // ---- key = grouped_norm(ple_key @ emb). The optional native projection
    // follows pinned CUDA Q8_1 MMVQ; the default retains its canonical Q8_0 path.
    if (w.pre_key != nullptr) {
        cudaMemcpyAsync(d_key, w.pre_key, (size_t) hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (w.key_bf16 != nullptr) {
        bf16_gemv_fp32_mmvf(emb, w.key_bf16, d_key, n_embd, hc_dim, stream);
    } else if (native_key) {
        native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1,
                    d_key, n_embd, hc_dim, 1, stream);
    } else {
        quantize_q8_0(emb, d_act, n_embd, st);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, st);
    }
    if (!native_postops) {
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_key, w.norm_key, d_key, n_embd, NG_RMS_EPS);
        gnorm_kernel<<<hc, THREADS, 0, st>>>(hidden, w.norm_query, d_query, n_embd, NG_RMS_EPS);
    }

    // The value projection's independent option leaves the nonlinear PLE operations unchanged.
    if (w.pre_value != nullptr) {
        cudaMemcpyAsync(d_value, w.pre_value, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (native_bf16) {
        bf16_gemv_fp32_mmvf(emb, w.value_bf16, d_value, n_embd, n_embd, stream);
    } else {
        to_bf16_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(emb, d_emb16, n_embd);
        bf16_gemv_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_emb16, w.value_bf16, d_value,
                                                                              n_embd, n_embd);
    }

    const float* normalized_key = d_key;
    if (native_postops) {
        // The key norm has a distinct destination; temporary query storage can
        // be reused for normalized gated values after the gate consumes it.
        PleWeights w_eff = w;
        w_eff.n_embd = n_embd;
        NativePlePostopsBuffers buffers{d_query,d_norm,d_gate,d_gated,d_norm,d_conv,out.result};
        native_ple_postops(d_key,hidden,d_value,hist_rows,w_eff,buffers,stream);
        normalized_key = d_query;
    } else {
        gate_kernel<<<hc, THREADS, 0, st>>>(d_key, d_query, d_gate, n_embd, 1.0f / sqrtf((float) n_embd));
        bcast_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_value, d_gate, d_gated, n_embd, hc);
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_gated, w.norm_conv, d_norm, n_embd, NG_RMS_EPS);
        conv_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(hist_rows, d_norm, w.conv1d_f16, d_conv,
                                                                         hc_dim, PLE_CONV_KERNEL, NGRAM_SIZE,
                                                                         NG_HIST);
        add3_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(hidden, d_gated, d_conv, out.result,
                                                                         hc_dim);
    }

    // ---- the intermediates the oracle comparison needs.  `key` is the NORMALISED key, because the source's
    //      `cb(key, ...)` capture is after `gnorm`; `value` is the projection before the gate.  Each stage the
    //      oracle records is reproduced here so a mismatch can be attributed instead of guessed at.
    if (out.key) ck(cudaMemcpyAsync(out.key, normalized_key, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "key");
    if (out.value)
        ck(cudaMemcpyAsync(out.value, d_value, n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st), "value");
    if (out.gate) ck(cudaMemcpyAsync(out.gate, d_gate, hc * sizeof(float), cudaMemcpyDeviceToDevice, st), "gate");
    if (out.gated)
        ck(cudaMemcpyAsync(out.gated, d_gated, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "gated");
    if (out.normalized)
        ck(cudaMemcpyAsync(out.normalized, d_norm, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "norm");
    if (out.conv)
        ck(cudaMemcpyAsync(out.conv, d_conv, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "conv");

    ck(cudaGetLastError(), "launch");
    // **NO `cudaStreamSynchronize` HERE.**  It was there to make the function self-contained for the parity
    // test, and inside a capture it is an error - a caller that wants the result immediately synchronises
    // itself, and the engine's caller does not want that at all.
}

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream,
                         int n_embd_arg) {
    if (!projected_key || !projected_value || !hidden || !hist_rows || !out.result || !scratch) return;
    const int n_embd = n_embd_arg > 0 ? n_embd_arg : (w.n_embd > 0 ? w.n_embd : NG_N_EMBD);
    if (n_embd != 2560 && n_embd != 2048)
        throw std::invalid_argument("ple_block_projected: unsupported n_embd=" + std::to_string(n_embd) + " (expected 2560 or 2048)");
    const int hc = NG_HC, hc_dim = hc * n_embd;
    float* d_scratch = (float*) scratch;
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    PleWeights w_eff = w;
    w_eff.n_embd = n_embd;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops(projected_key, hidden, projected_value, hist_rows, w_eff, buffers, stream);
}

namespace {
__constant__ int8_t kPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// one thread a value: row r, block b (18 bytes: fp16 d, 16 bytes of codes), element j of 32 (j < 16: low nibble of
// qs[j], else the high nibble of qs[j - 16] - the split halves of iq4nl_dequant_row)
template <int HeadDim>
__global__ void ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    (void) HeadDim;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 18;
    float d = 0.0f;
    if (j == 0) d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * (float) kPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
}

__global__ void ple_iq4nl_dequant_kernel_rt(const uint8_t* __restrict__ raw, int64_t n, int head_dim,
                                            int row_bytes, float* __restrict__ out) {
    (void) head_dim;
    (void) row_bytes;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 18;
    float d = 0.0f;
    if (j == 0) d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * (float) kPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
}
}  // namespace

void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim) {
    if (head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("ple_iq4nl_dequant: head_dim must be a positive multiple of 32");
    const int64_t n = rows * (int64_t) head_dim;
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    if (head_dim == 160)
        ple_iq4nl_dequant_kernel<160><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else if (head_dim == 128)
        ple_iq4nl_dequant_kernel<128><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else
        ple_iq4nl_dequant_kernel_rt<<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, head_dim, (head_dim / 32) * 18, out);
}

// ================================ Async Side-Stream Quantized PLE Prefetch & GPU Dequant (6.16) ================
namespace {

// Q8_0 block: 2-byte FP16 scale `d` + 32 signed int8 values = 34 bytes per 32 elements.
// Bitwise identical to `slender::dequantize_q8_0` (`out[j] = d * (float) qs[j]`).
template <int HeadDim>
__global__ void ple_q8_0_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    (void) HeadDim;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 34;
    float d = 0.0f;
    if (j == 0) d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    out[i] = d * (float) (int8_t) blk[2 + j];
}

__global__ void ple_q8_0_dequant_kernel_rt(const uint8_t* __restrict__ raw, int64_t n, int head_dim,
                                           int row_bytes, float* __restrict__ out) {
    (void) head_dim;
    (void) row_bytes;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 34;
    float d = 0.0f;
    if (j == 0) d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    out[i] = d * (float) (int8_t) blk[2 + j];
}

// Q5_0 block: 2-byte FP16 scale `d` + 4-byte `qh` (32 high bits) + 16-byte `qs` (nibbles) = 22 bytes per 32 elements.
// Bitwise identical to `slender::dequantize_q5_0`: out[j] = (float)(val - 16) * d.
template <int HeadDim>
__global__ void ple_q5_0_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    (void) HeadDim;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 22;
    float d = 0.0f;
    uint32_t h = 0u;
    if (j == 0) {
        d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
        h = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) | ((uint32_t) blk[5] << 24);
    }
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    h = __shfl_sync(0xFFFFFFFFu, h, 0);
    const uint8_t q = blk[6 + (j & 15)];
    const int low4 = (j < 16) ? (int) (q & 0x0F) : (int) (q >> 4);
    const int hi1 = (int) ((h >> j) & 1u);
    const int val = (low4 | (hi1 << 4)) - 16;
    out[i] = (float) val * d;
}

__global__ void ple_q5_0_dequant_kernel_rt(const uint8_t* __restrict__ raw, int64_t n, int head_dim,
                                           int row_bytes, float* __restrict__ out) {
    (void) head_dim;
    (void) row_bytes;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t blk_idx = i >> 5;
    const int j = (int) (i & 31);
    const uint8_t* blk = raw + blk_idx * 22;
    float d = 0.0f;
    uint32_t h = 0u;
    if (j == 0) {
        d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
        h = (uint32_t) blk[2] | ((uint32_t) blk[3] << 8) | ((uint32_t) blk[4] << 16) | ((uint32_t) blk[5] << 24);
    }
    d = __shfl_sync(0xFFFFFFFFu, d, 0);
    h = __shfl_sync(0xFFFFFFFFu, h, 0);
    const uint8_t q = blk[6 + (j & 15)];
    const int low4 = (j < 16) ? (int) (q & 0x0F) : (int) (q >> 4);
    const int hi1 = (int) ((h >> j) & 1u);
    const int val = (low4 | (hi1 << 4)) - 16;
    out[i] = (float) val * d;
}

__global__ void ple_bf16_dequant_kernel(const uint16_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __uint_as_float((uint32_t) raw[i] << 16);
}

}  // namespace

bool ple_async_quant_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("SLENDER_PLE_ASYNC_QUANT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

uint32_t ple_quant_row_bytes(PleQuantFormat fmt, int head_dim) {
    if (head_dim <= 0) return 0;
    switch (fmt) {
        case PleQuantFormat::IQ4_NL:
            return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 18) : 0u;
        case PleQuantFormat::Q8_0:
            return (head_dim % 32) == 0 ? (uint32_t) ((head_dim / 32) * 34) : 0u;
        case PleQuantFormat::BF16:
            return (uint32_t) (head_dim * 2);
    }
    return 0u;
}

void ple_q8_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim) {
    if (head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("ple_q8_0_dequant: head_dim must be a positive multiple of 32");
    const int64_t n = rows * (int64_t) head_dim;
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    if (head_dim == 160)
        ple_q8_0_dequant_kernel<160><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else if (head_dim == 128)
        ple_q8_0_dequant_kernel<128><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else
        ple_q8_0_dequant_kernel_rt<<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, head_dim, (head_dim / 32) * 34, out);
    ck(cudaGetLastError(), "ple_q8_0_dequant launch");
}

void ple_q5_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim) {
    if (head_dim <= 0 || (head_dim % 32) != 0)
        throw std::invalid_argument("ple_q5_0_dequant: head_dim must be a positive multiple of 32");
    const int64_t n = rows * (int64_t) head_dim;
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    if (head_dim == 128)
        ple_q5_0_dequant_kernel<128><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else if (head_dim == 160)
        ple_q5_0_dequant_kernel<160><<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, out);
    else
        ple_q5_0_dequant_kernel_rt<<<grid, 256, 0, (cudaStream_t) stream>>>(raw, n, head_dim, (head_dim / 32) * 22, out);
    ck(cudaGetLastError(), "ple_q5_0_dequant launch");
}

void ple_bf16_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim) {
    if (head_dim <= 0)
        throw std::invalid_argument("ple_bf16_dequant: head_dim must be positive");
    const int64_t n = rows * (int64_t) head_dim;
    if (n <= 0) return;
    const unsigned grid = (unsigned) ((n + 255) / 256);
    ple_bf16_dequant_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint16_t*>(raw), n, out);
    ck(cudaGetLastError(), "ple_bf16_dequant launch");
}

void ple_quant_dequant(PleQuantFormat fmt, const uint8_t* raw, int64_t rows, float* out, void* stream, int head_dim) {
    switch (fmt) {
        case PleQuantFormat::IQ4_NL:
            ple_iq4nl_dequant(raw, rows, out, stream, head_dim);
            ck(cudaGetLastError(), "ple_iq4nl_dequant launch");
            return;
        case PleQuantFormat::Q8_0:
            ple_q8_0_dequant(raw, rows, out, stream, head_dim);
            return;
        case PleQuantFormat::BF16:
            ple_bf16_dequant(raw, rows, out, stream, head_dim);
            return;
    }
    throw std::invalid_argument("ple_quant_dequant: unsupported PleQuantFormat");
}

PleQuantStaging::PleQuantStaging(PleQuantStaging&& o) noexcept {
    *this = std::move(o);
}

PleQuantStaging& PleQuantStaging::operator=(PleQuantStaging&& o) noexcept {
    if (this != &o) {
        reset();
        host_raw = o.host_raw;
        dev_raw = o.dev_raw;
        ready_event = o.ready_event;
        max_rows = o.max_rows;
        head_dim = o.head_dim;
        row_bytes = o.row_bytes;
        format = o.format;
        owns_host = o.owns_host;
        owns_dev = o.owns_dev;
        owns_event = o.owns_event;
        o.host_raw = nullptr;
        o.dev_raw = nullptr;
        o.ready_event = nullptr;
        o.max_rows = 0;
        o.head_dim = 0;
        o.row_bytes = 0;
        o.owns_host = false;
        o.owns_dev = false;
        o.owns_event = false;
    }
    return *this;
}

bool PleQuantStaging::init(int64_t max_rows_cap, int head_dim_val, PleQuantFormat fmt, bool alloc_pinned_host) {
    reset();
    const uint32_t rb = ple_quant_row_bytes(fmt, head_dim_val);
    if (max_rows_cap <= 0 || rb == 0) return false;
    const size_t bytes = (size_t) max_rows_cap * (size_t) rb;

    uint8_t* d_ptr = nullptr;
    if (cudaMalloc((void**) &d_ptr, bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    uint8_t* h_ptr = nullptr;
    if (alloc_pinned_host) {
        if (cudaMallocHost((void**) &h_ptr, bytes) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(d_ptr);
            return false;
        }
    }
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        if (h_ptr) cudaFreeHost(h_ptr);
        cudaFree(d_ptr);
        return false;
    }
    host_raw = h_ptr;
    dev_raw = d_ptr;
    ready_event = ev;
    max_rows = max_rows_cap;
    head_dim = head_dim_val;
    row_bytes = rb;
    format = fmt;
    owns_host = (h_ptr != nullptr);
    owns_dev = true;
    owns_event = true;
    return true;
}

void PleQuantStaging::reset() {
    if (owns_event && ready_event) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
    if (owns_host && host_raw) cudaFreeHost(host_raw);
    if (owns_dev && dev_raw) cudaFree(dev_raw);
    host_raw = nullptr;
    dev_raw = nullptr;
    ready_event = nullptr;
    max_rows = 0;
    head_dim = 0;
    row_bytes = 0;
    owns_host = false;
    owns_dev = false;
    owns_event = false;
}

bool ple_upload_and_dequant_async(PleQuantFormat fmt, const uint8_t* host_raw, uint8_t* dev_raw_staging,
                                  float* dev_emb_out, int64_t rows, int head_dim, void* aux_stream,
                                  void* compute_stream, void* ready_event, void* fork_event,
                                  bool join_compute_stream, bool respect_env) {
    if (respect_env && !ple_async_quant_enabled()) return false;
    if (!host_raw || !dev_raw_staging || !dev_emb_out || rows <= 0) return false;
    const uint32_t rb = ple_quant_row_bytes(fmt, head_dim);
    if (rb == 0) return false;

    void* upload_void = aux_stream != nullptr ? aux_stream : compute_stream;
    cudaStream_t upload_st = static_cast<cudaStream_t>(upload_void);
    cudaStream_t comp_st = static_cast<cudaStream_t>(compute_stream);
    const bool separate_streams = (aux_stream != nullptr && compute_stream != nullptr && aux_stream != compute_stream);

    // Optional in-graph fork so stream capture tracks the side-stream dependency edge cleanly.
    if (separate_streams && fork_event != nullptr) {
        cudaEvent_t fev = static_cast<cudaEvent_t>(fork_event);
        if (cudaEventRecord(fev, comp_st) != cudaSuccess || cudaStreamWaitEvent(upload_st, fev, 0) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }

    const size_t bytes = (size_t) rows * (size_t) rb;
    if (cudaMemcpyAsync(dev_raw_staging, host_raw, bytes, cudaMemcpyHostToDevice, upload_st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    ple_quant_dequant(fmt, dev_raw_staging, rows, dev_emb_out, upload_void, head_dim);

    if (ready_event != nullptr) {
        cudaEvent_t rev = static_cast<cudaEvent_t>(ready_event);
        if (cudaEventRecord(rev, upload_st) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (join_compute_stream && separate_streams) {
            if (cudaStreamWaitEvent(comp_st, rev, 0) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
    }
    return true;
}

bool ple_upload_and_dequant_async(const PleQuantStaging& staging, int64_t rows, float* dev_emb_out,
                                  void* aux_stream, void* compute_stream, void* fork_event,
                                  bool join_compute_stream, bool respect_env) {
    if (!staging.valid() || !staging.host_raw || rows <= 0 || rows > staging.max_rows) return false;
    return ple_upload_and_dequant_async(staging.format, staging.host_raw, staging.dev_raw, dev_emb_out, rows,
                                        staging.head_dim, aux_stream, compute_stream, staging.ready_event,
                                        fork_event, join_compute_stream, respect_env);
}

void ple_wait_async_ready(void* compute_stream, void* ready_event) {
    if (!compute_stream || !ready_event) return;
    ck(cudaStreamWaitEvent(static_cast<cudaStream_t>(compute_stream), static_cast<cudaEvent_t>(ready_event), 0),
       "ple_wait_async_ready");
}

}  // namespace slender::kernels

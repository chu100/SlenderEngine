// src/core/dflash2.cpp - see include/slender/core/dflash2.hpp.
#include "slender/core/dflash2.hpp"
#include "slender/core/emulate.hpp"

#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/json.hpp"
#include "slender/artifact/safetensors_reader.hpp"
#include "slender/core/native_head.hpp"
#include "slender/core/on_device.hpp"
#include "slender/core/weights.hpp"
#include "slender/kernels/dflash2.hpp"
#include "slender/kernels/elementwise.hpp"
#include "slender/kernels/native_mmvq.hpp"
#include "slender/kernels/native_qsa.hpp"
#include "slender/kernels/pdl.hpp"
#include "slender/kernels/q80_bitplane_head.hpp"
#include "slender/kernels/q80_screen.hpp"
#include "slender/kernels/verify_kernels.hpp"
#include "slender/platform/cpu_relax.hpp"
#include "slender/platform/memory.hpp"
#include "slender/platform/slender_env.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace slender::core {
namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

constexpr int GGML_Q8_0 = 8;

bool alloc_host_copy(uint64_t bytes, uint8_t** ptr, bool* pinned) {
    if (bytes == 0) { *ptr = nullptr; *pinned = false; return true; }
    void* p = nullptr;
    if (cudaMallocHost(&p, (size_t) bytes) == cudaSuccess) {
        *ptr = static_cast<uint8_t*>(p);
        *pinned = true;
        return true;
    }
    (void) cudaGetLastError();
    *ptr = static_cast<uint8_t*>(std::malloc((size_t) bytes));
    *pinned = false;
    return *ptr != nullptr;
}

void free_host_copy(uint8_t*& ptr, bool& pinned) {
    if (ptr == nullptr) return;
    if (pinned) cudaFreeHost(ptr);
    else std::free(ptr);
    ptr = nullptr;
    pinned = false;
}

bool keep_room_host_copy() {
    static const bool keep = [] {
        if (const char* v = std::getenv("SLENDER_KEEP_ROOM_HOST"); v != nullptr && v[0] != '\0')
            return std::atoi(v) != 0;
        const uint64_t ram = slender::platform::total_physical_memory();
        return !(ram > 0 && ram <= (36ull << 30));
    }();
    return keep;
}

bool df2_screen_env_allowed(int device, bool& forced) {
    const char* env = std::getenv("SLENDER_DF2_SCREEN");
    if (env != nullptr && env[0] == '0') { forced = false; return false; }
    forced = env != nullptr && env[0] == '1';
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906)
    return forced;
#else
    if (!forced) {
        int cc_major = 0, cc_minor = 0;
        if (cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            slender::cc_major_of(cc_major) * 10 + slender::cc_minor_of(cc_minor) < 70) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
#endif
}

int df2_screen_k_env() {
    int k = kernels::kQ80ScreenDefaultCand;
    if (const char* ek = std::getenv("SLENDER_DF2_SCREEN_K"); ek != nullptr && ek[0] != '\0') {
        const int v = std::atoi(ek);
        k = (std::max)(kernels::kQ80ScreenMinCand, (std::min)(kernels::kQ80ScreenMaxCand, v));
    }
    return k;
}

bool parse_bool_str(const char* s) {
    if (!s || !s[0]) return false;
    return s[0] == '1' || s[0] == 't' || s[0] == 'T' || s[0] == 'y' || s[0] == 'Y';
}

bool is_directory_path(const std::string& p) {
#if defined(_WIN32)
    const DWORD attr = GetFileAttributesA(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

bool ends_with(const std::string& s, const char* suf) {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) x = sign;
        else {
            int s = 0;
            uint32_t mm = m;
            while (!(mm & 0x400u)) { mm <<= 1; ++s; }
            x = sign | ((uint32_t) (127 - 15 - s + 1) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) x = sign | 0x7f800000u | (m << 13);
    else x = sign | ((e - 15 + 127) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

uint16_t f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

void quant_q8_0_rows(const float* w, int64_t rows, int64_t cols, uint8_t* out) {
    const int64_t nb = cols / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const float* rw = w + (size_t) r * (size_t) cols;
        uint8_t* ro = out + (size_t) r * (size_t) nb * 34u;
        for (int64_t b = 0; b < nb; ++b) {
            const float* bw = rw + b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(bw[i]));
            const float d = amax / 127.0f;
            const float inv = d != 0.0f ? 1.0f / d : 0.0f;
            const uint16_t dh = f32_to_f16_bits(d);
            uint8_t* dst = ro + (size_t) b * 34u;
            dst[0] = (uint8_t) (dh & 0xffu);
            dst[1] = (uint8_t) (dh >> 8);
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(bw[i] * inv);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                dst[2 + i] = (uint8_t) (int8_t) q;
            }
        }
    }
}

void widen_st_to_f32(const uint8_t* src, slender::StDtype dt, int64_t n, float* dst) {
    if (dt == slender::StDtype::BF16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(p[i]);
    } else if (dt == slender::StDtype::F16) {
        const auto* p = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < n; ++i) dst[i] = f16_to_f32(p[i]);
    } else if (dt == slender::StDtype::F32) {
        std::memcpy(dst, src, (size_t) n * 4u);
    } else {
        throw std::runtime_error(std::string("dflash2: unsupported safetensors dtype ") + slender::st_dtype_name(dt));
    }
}

}  // namespace

Dflash2Drafter::~Dflash2Drafter() {
    if (device_ < 0) return;
    prof_report();
    prof_free();
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (early_cs_) cudaStreamSynchronize(early_cs_);
    for (cudaGraphExec_t& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (cudaGraphExec_t& e : ctx_exec_)
        if (e) cudaGraphExecDestroy(e);
    auto fr = [](void* p) { if (p) cudaFree(p); };
    if (h_logq_) cudaFreeHost(h_logq_);
    if (h_logd_) cudaFreeHost(h_logd_);
    fr(rb_q_); fr(rb_d_); fr(rb_pos_);
    if (!blob_shared_) fr(blob_);
    fr(landing_); if (dpend_) cudaFreeHost(dpend_); fr(tag_); fr(d_meta_); fr(d_meta_ctx_); fr(xq_); fr(xil_); fr(xqp_); fr(xdp_); fr(xqc_); fr(xdc_); fr(rt_ctx_); fr(rope_inv_);
    for (int l = 0; l < 8; ++l) { fr(kring_[l]); fr(vring_[l]); }
    fr(fcy_); fr(hctx_); fr(kc_); fr(vc_); fr(h_); fr(mask_x_); fr(xn_); fr(xc_); fr(dyn_); fr(q_); fr(qn_); fr(k_); fr(v_); fr(kblk_); fr(ao_); fr(o_);
    fr(gate_); fr(up_); fr(mlp_); fr(part_); fr(fn_); fr(logits_); fr(topval_); fr(hsel_); fr(toptok_); fr(topscratch_);
    if (!screen_shared_ && !blob_shared_) fr(screen_);
    fr(screen_scr_);
    if (!dhead_shared_ && !blob_shared_) { fr(dvocab_); fr(dhead_); }
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_meta_ctx_) cudaFreeHost(h_meta_ctx_);
    if (h_out_) cudaFreeHost(h_out_);
    free_host_copy(h_blob_, h_blob_pinned_);
    free_host_copy(h_dhead_, h_dhead_pinned_);
    free_host_copy(h_screen_, h_screen_pinned_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cs2_) cudaStreamDestroy(cs2_);
    if (early_cs_) cudaStreamDestroy(early_cs_);
    for (cudaEvent_t e : ev_hs_) if (e) cudaEventDestroy(e);
    if (ev_fork_) cudaEventDestroy(ev_fork_);
    if (ev_join_) cudaEventDestroy(ev_join_);
    if (ev_early_done_) cudaEventDestroy(ev_early_done_);
    for (cudaEvent_t e : ev_ctx_) if (e) cudaEventDestroy(e);
    if (ev_a_) cudaEventDestroy(ev_a_);
    if (ev_b_) cudaEventDestroy(ev_b_);
    free_ctx_batch();
}

struct Dflash2Drafter::CtxBatch {
    static constexpr int kB = 64;
    int32_t* pos = nullptr;
    float* rt = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    float* taps_stage = nullptr;
    int8_t* h_logq[2] = {};
    float* h_logd[2] = {};
    cudaEvent_t ev[2] = {};
};

void Dflash2Drafter::free_ctx_batch() {
    if (!ctx_batch_) return;
    auto* cb = ctx_batch_;
    ctx_batch_ = nullptr;
    auto fr = [](void* p) { if (p) cudaFree(p); };
    fr(cb->pos); fr(cb->rt); fr(cb->xqc); fr(cb->xdc); fr(cb->fcy); fr(cb->kc); fr(cb->vc); fr(cb->taps_stage);
    for (int i = 0; i < 2; ++i) {
        if (cb->h_logq[i]) cudaFreeHost(cb->h_logq[i]);
        if (cb->h_logd[i]) cudaFreeHost(cb->h_logd[i]);
        if (cb->ev[i]) cudaEventDestroy(cb->ev[i]);
    }
    delete cb;
}

bool Dflash2Drafter::ensure_ctx_batch(std::string& err) {
    if (ctx_batch_) return true;
    auto* cb = new CtxBatch();
    constexpr int B = CtxBatch::kB;
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        return cudaMalloc((void**) p, n * sizeof(T)) == cudaSuccess;
    };
    const size_t n_taps = (std::max)(taps_.size(), size_t(1));
    const size_t tap_n = n_taps * (size_t) N_;
    bool ok = dev(&cb->pos, (size_t) B) && dev(&cb->rt, (size_t) B * (size_t) HD_) &&
              dev(&cb->xqc, (size_t) B * tap_n + 4096) && dev(&cb->xdc, (size_t) B * (tap_n / 32) + 64) &&
              dev(&cb->fcy, (size_t) B * (size_t) N_) && dev(&cb->kc, (size_t) L_ * (size_t) B * (size_t) NKV_ * (size_t) HD_) &&
              dev(&cb->vc, (size_t) L_ * (size_t) B * (size_t) NKV_ * (size_t) HD_);
    for (int i = 0; ok && i < 2; ++i) {
        ok = cudaEventCreateWithFlags(&cb->ev[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok && log_on_) {
            ok = cudaHostAlloc((void**) &cb->h_logq[i], (size_t) B * (size_t) N_, cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &cb->h_logd[i], (size_t) B * (size_t) (N_ / 32) * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
    }
    if (!ok) {
        (void) cudaGetLastError();
        ctx_batch_ = cb;
        free_ctx_batch();
        (void) err;
        return false;
    }
    ctx_batch_ = cb;
    return true;
}

// SLENDER_DF2_PROFILE=1 (measurement only): the round runs without its graph and an event follows every stage; the per-stage averages print at exit
struct Dflash2Drafter::Prof {
    std::vector<cudaEvent_t> ev;
    std::vector<std::string> name;
    std::vector<std::pair<std::string, double>> total;
    int64_t rounds = 0;
};

void Dflash2Drafter::prof_free() {
    delete prof_;
    prof_ = nullptr;
}

// SLENDER_DF2_SKIP=attn,head,ctx,mlp,qkvo (measurement only): leaves those parts out of the round, so the graph's GPU time without them can be read
static bool skip_part(const char* what) {
    static const std::string list = [] { const char* e = std::getenv("SLENDER_DF2_SKIP"); return std::string(e ? e : ""); }();
    return !list.empty() && list.find(what) != std::string::npos;
}

void Dflash2Drafter::stamp(const char* name) {
    if (!prof_) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cs_);
    prof_->ev.push_back(e);
    prof_->name.push_back(name);
}

void Dflash2Drafter::prof_collect() {
    if (!prof_ || prof_->ev.size() < 2) return;
    cudaStreamSynchronize(cs_);
    for (size_t i = 1; i < prof_->ev.size(); ++i) {
        float ms = 0;
        cudaEventElapsedTime(&ms, prof_->ev[i - 1], prof_->ev[i]);
        auto it = std::find_if(prof_->total.begin(), prof_->total.end(), [&](const auto& t) { return t.first == prof_->name[i]; });
        if (it == prof_->total.end()) prof_->total.emplace_back(prof_->name[i], ms); else it->second += ms;
    }
    for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);
    prof_->ev.clear();
    prof_->name.clear();
    ++prof_->rounds;
}

void Dflash2Drafter::prof_report() const {
    if (!prof_ || prof_->rounds == 0) return;
    double sum = 0;
    for (const auto& t : prof_->total) sum += t.second;
    std::fprintf(stderr, "slender dflash2 profile (%lld rounds, ms per round, total %.3f):", (long long) prof_->rounds, sum / (double) prof_->rounds);
    for (const auto& t : prof_->total) std::fprintf(stderr, " %s %.3f", t.first.c_str(), t.second / (double) prof_->rounds);
    std::fputc(10, stderr);
}

const Dflash2Drafter::Tensor& Dflash2Drafter::find(const std::string& name) const {
    for (const Tensor& t : tensors_)
        if (t.name == name) return t;
    throw std::runtime_error("dflash2: tensor " + name + " is missing from the pack");
}

bool Dflash2Drafter::validate_shape(std::string& err) const {
    if (tensors_.empty()) { err = "dflash2: the pack contains no tensors"; return false; }
    if (N_ < 512 || N_ > 3072 || N_ % 512 != 0) {
        err = "dflash2: unsupported hidden size " + std::to_string(N_) + " (expected 2048 or 2560)";
        return false;
    }
    if (L_ < 1 || L_ > 8) {
        err = "dflash2: unsupported layer count " + std::to_string(L_) + " (expected 1..8)";
        return false;
    }
    if (HD_ != 128 && HD_ != 256) {
        err = "dflash2: unsupported head_dim " + std::to_string(HD_) + " (expected 128 or 256)";
        return false;
    }
    if (NKV_ < 1 || NH_ < 1 || NH_ % NKV_ != 0) {
        err = "dflash2: invalid head counts (heads=" + std::to_string(NH_) + ", kv_heads=" + std::to_string(NKV_) + ")";
        return false;
    }
    const int gqa = NH_ / NKV_;
    if ((HD_ == 128 && gqa != 1 && gqa != 2 && (gqa % 4 != 0)) || (HD_ == 256 && gqa != 1 && (gqa % 2 != 0))) {
        err = "dflash2: unsupported GQA ratio " + std::to_string(gqa) + " for head_dim " + std::to_string(HD_);
        return false;
    }
    if ((NH_ * HD_) % 512 != 0 || (NKV_ * HD_) % 16 != 0) {
        err = "dflash2: attention projection width must be compatible with df2_gemm";
        return false;
    }
    if (I_ < 512 || I_ % 512 != 0) {
        err = "dflash2: unsupported intermediate size " + std::to_string(I_) + " (must be a multiple of 512)";
        return false;
    }
    if (group_ < 1 || N_ % group_ != 0 || (4 * (N_ / group_)) % 16 != 0) {
        err = "dflash2: unsupported conv_group " + std::to_string(group_) + " for hidden size " + std::to_string(N_);
        return false;
    }
    if (rank_ != 256) {
        err = "dflash2: unsupported selector rank " + std::to_string(rank_) + " (expected 256)";
        return false;
    }
    if (taps_.empty() || ((int) taps_.size() * N_) % 512 != 0) {
        err = "dflash2: invalid tap configuration (taps=" + std::to_string(taps_.size()) + ", hidden=" + std::to_string(N_) + ")";
        return false;
    }
    if (window_ < 1 || window_ + 16 > kRing) {
        err = "dflash2: unsupported sliding window " + std::to_string(window_) + " (max " + std::to_string(kRing - 16) + ")";
        return false;
    }
    return true;
}

bool Dflash2Drafter::load_df2p(const std::string& path, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
    struct Closer { std::FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    uint32_t hdr[3];
    if (std::fread(hdr, 4, 3, f) != 3 || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) { err = "dflash2: " + path + " is not a DF2P v1 pack"; return false; }
    std::string index(hdr[2], ' ');
    if (std::fread(index.data(), 1, hdr[2], f) != hdr[2]) { err = "dflash2: the pack's index is cut short"; return false; }
    const int64_t data_off = 12 + (int64_t) hdr[2];
    uint64_t total = 0;
    for (size_t i = 0; i < index.size();) {
        const size_t j = index.find('\n', i);
        if (j == std::string::npos) break;
        const std::string line = index.substr(i, j - i);
        i = j + 1;
        char a[256], b[64], c[256];
        long long v1, v2, v3, v4;
        if (std::sscanf(line.c_str(), "cfg %63s %255s", b, c) == 2) {
            const std::string key = b;
            if (key == "hidden") N_ = std::atoi(c);
            else if (key == "layers") L_ = std::atoi(c);
            else if (key == "heads") NH_ = std::atoi(c);
            else if (key == "kv_heads") NKV_ = std::atoi(c);
            else if (key == "head_dim") HD_ = std::atoi(c);
            else if (key == "inter" || key == "ff") I_ = std::atoi(c);
            else if (key == "window") window_ = std::atoi(c);
            else if (key == "rope_theta") theta_ = (float) std::atof(c);
            else if (key == "eps") eps_ = (float) std::atof(c);
            else if (key == "conv_group") group_ = std::atoi(c);
            else if (key == "rank") rank_ = std::atoi(c);
            else if (key == "top_k") top_k_ = std::atoi(c);
            else if (key == "mask_token" || key == "mask_token_id") mask_token_ = std::atoi(c);
            else if (key == "vocab") vocab_ = std::atoll(c);
            else if (key == "causal" || key == "is_causal") causal_ = parse_bool_str(c);
            else if (key == "taps" || key == "target_layers") {
                taps_.clear();
                for (const char* q = c; *q;) { taps_.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q == ',') ++q; }
            }
        } else if (std::sscanf(line.c_str(), "t %255s %63s %lld %lld %lld %lld", a, b, &v1, &v2, &v3, &v4) == 6) {
            Tensor t;
            t.name = a; t.dtype = b; t.rows = v1; t.cols = v2; t.off = (uint64_t) v3; t.bytes = (uint64_t) v4;
            tensors_.push_back(t);
            total = std::max(total, t.off + t.bytes);
        }
    }
    if (!validate_shape(err)) return false;
    if (cudaMalloc((void**) &blob_, total) != cudaSuccess) { err = "dflash2: the pack does not fit in VRAM (" + std::to_string(total >> 20) + " MiB)"; return false; }
    vram_ += total;
    blob_bytes_ = total;
    uint64_t max_bytes = 0;
    for (const Tensor& t : tensors_) max_bytes = std::max(max_bytes, t.bytes);
    uint8_t* tmp = nullptr;
    if (max_bytes > 0 && cudaMalloc((void**) &tmp, (size_t) max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
    // Declared before upload stream guard so `tmp` is freed AFTER the stream has been synchronized.
    struct TmpFree { uint8_t* p; ~TmpFree() { if (p) cudaFree(p); } } tmp_free{tmp};

    // Double-buffered pinned staging + non-blocking stream: overlap file reads with async H2D + tile kernels,
    // syncing ONCE at the end instead of per-tensor cudaDeviceSynchronize().
    struct UploadCtx {
        cudaStream_t st = nullptr;
        uint8_t* pin[2] = {nullptr, nullptr};
        cudaEvent_t ev[2] = {nullptr, nullptr};
        bool async_pinned = false;
        ~UploadCtx() {
            if (st != nullptr) {
                (void) cudaStreamSynchronize(st);
                (void) cudaStreamDestroy(st);
            }
            for (int i = 0; i < 2; ++i) {
                if (ev[i] != nullptr) (void) cudaEventDestroy(ev[i]);
                if (pin[i] != nullptr) (void) cudaFreeHost(pin[i]);
            }
        }
    } up;
    if (max_bytes > 0 && cudaStreamCreateWithFlags(&up.st, cudaStreamNonBlocking) == cudaSuccess) {
        bool ok_pin = true;
        for (int i = 0; i < 2 && ok_pin; ++i) {
            if (cudaHostAlloc((void**) &up.pin[i], (size_t) max_bytes, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&up.ev[i], cudaEventDisableTiming) != cudaSuccess) {
                ok_pin = false;
            }
        }
        if (ok_pin) {
            up.async_pinned = true;
        } else {
            (void) cudaGetLastError();
            for (int i = 0; i < 2; ++i) {
                if (up.ev[i] != nullptr) { (void) cudaEventDestroy(up.ev[i]); up.ev[i] = nullptr; }
                if (up.pin[i] != nullptr) { (void) cudaFreeHost(up.pin[i]); up.pin[i] = nullptr; }
            }
        }
    } else if (max_bytes > 0) {
        (void) cudaGetLastError();
    }
    std::vector<uint8_t> stage(up.async_pinned ? 0 : (size_t) max_bytes);

    int64_t cur_pos = data_off;
    int buf_idx = 0;
    bool ev_live[2] = {false, false};
    for (const Tensor& t : tensors_) {
        const int64_t want_pos = data_off + (int64_t) t.off;
        if (cur_pos != want_pos) {
#if defined(_WIN32)
            _fseeki64(f, (long long) want_pos, SEEK_SET);
#else
            fseeko(f, (off_t) want_pos, SEEK_SET);
#endif
            cur_pos = want_pos;
        }
        uint8_t* host_buf = stage.data();
        if (up.async_pinned) {
            if (ev_live[buf_idx] && cudaEventSynchronize(up.ev[buf_idx]) != cudaSuccess) {
                err = "dflash2: weight upload sync failed";
                return false;
            }
            host_buf = up.pin[buf_idx];
        }
        if (std::fread(host_buf, 1, (size_t) t.bytes, f) != (size_t) t.bytes) {
            err = "dflash2: the pack is shorter than its index";
            return false;
        }
        cur_pos += (int64_t) t.bytes;
        auto h2d = [&](void* dst) -> bool {
            if (up.async_pinned) {
                if (cudaMemcpyAsync(dst, host_buf, (size_t) t.bytes, cudaMemcpyHostToDevice, up.st) != cudaSuccess)
                    return false;
                if (cudaEventRecord(up.ev[buf_idx], up.st) != cudaSuccess)
                    return false;
                ev_live[buf_idx] = true;
                buf_idx ^= 1;
                return true;
            }
            return (up.st != nullptr
                        ? cudaMemcpyAsync(dst, host_buf, (size_t) t.bytes, cudaMemcpyHostToDevice, up.st)
                        : cudaMemcpy(dst, host_buf, (size_t) t.bytes, cudaMemcpyHostToDevice)) == cudaSuccess;
        };
        if (t.dtype == "q8_0") {   // GGUF blocks -> the tiled qs plane at the tensor's offset, then the d plane (same total bytes)
            if (!h2d(tmp)) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, (void*) up.st);
            if (!up.async_pinned && up.st != nullptr && cudaStreamSynchronize(up.st) != cudaSuccess) {
                err = "dflash2: weight conversion failed";
                return false;
            }
        } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {   // the selector's Q4_0 rows stay in block order (read row by row)
            if (!h2d(blob_ + t.off)) { err = "dflash2: weight upload failed"; return false; }
            if (!up.async_pinned && up.st != nullptr && cudaStreamSynchronize(up.st) != cudaSuccess) {
                err = "dflash2: weight upload failed";
                return false;
            }
        } else if (t.dtype == "q4_0") {   // GGML Q4_0 blocks -> the tiled nibble plane at the tensor's offset, then the d plane (same total bytes)
            if (!h2d(tmp)) { err = "dflash2: weight upload failed"; return false; }
            kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, (void*) up.st);
            q4_ = true;
            if (!up.async_pinned && up.st != nullptr && cudaStreamSynchronize(up.st) != cudaSuccess) {
                err = "dflash2: weight conversion failed";
                return false;
            }
        } else {
            if (!h2d(blob_ + t.off)) { err = "dflash2: weight upload failed"; return false; }
            if (!up.async_pinned && up.st != nullptr && cudaStreamSynchronize(up.st) != cudaSuccess) {
                err = "dflash2: weight upload failed";
                return false;
            }
        }
    }
    if (up.st != nullptr) {
        if (cudaStreamSynchronize(up.st) != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
    } else if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "dflash2: weight conversion failed";
        return false;
    }
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
    return true;
}

bool Dflash2Drafter::load_safetensors(const std::string& path, std::string& err) {
    std::string dir = path, st_path;
    if (ends_with(path, ".safetensors")) {
        st_path = path;
        const size_t sl = path.find_last_of("/\\");
        dir = sl == std::string::npos ? "." : path.substr(0, sl);
    } else {
        while (dir.size() > 1 && (dir.back() == '/' || dir.back() == '\\')) dir.pop_back();
        st_path = dir + "/model.safetensors";
    }
    const std::string cfg_path = dir + "/config.json";
    std::ifstream cf(cfg_path, std::ios::binary);
    if (!cf) { err = "dflash2: cannot open " + cfg_path; return false; }
    const std::string cfg_text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    try {
        const slender::json::Value cfg = slender::json::parse(cfg_text.data(), cfg_text.size(), cfg_path.c_str());
        const slender::json::Value* dc = cfg.get("dflash_config");
        if (!dc || !dc->is_obj()) { err = "dflash2: config.json lacks dflash_config"; return false; }
        auto req_int = [&](const slender::json::Value& obj, const char* k, int& out) -> bool {
            const slender::json::Value* v = obj.get(k);
            int64_t iv = 0;
            if (!v || !v->integer(iv)) { err = std::string("dflash2: config.json lacks integer ") + k; return false; }
            out = (int) iv;
            return true;
        };
        if (!req_int(cfg, "hidden_size", N_) || !req_int(cfg, "num_hidden_layers", L_) ||
            !req_int(cfg, "num_attention_heads", NH_) || !req_int(cfg, "num_key_value_heads", NKV_) ||
            !req_int(cfg, "head_dim", HD_) || !req_int(cfg, "intermediate_size", I_) ||
            !req_int(cfg, "sliding_window", window_) || !req_int(*dc, "conv_group_size", group_) ||
            !req_int(*dc, "mask_token_id", mask_token_) || !req_int(*dc, "selector_rank", rank_))
            return false;
        if (const slender::json::Value* v = cfg.get("vocab_size"); v && v->is_num()) vocab_ = (int64_t) v->number;
        if (const slender::json::Value* v = cfg.get("rms_norm_eps"); v && v->is_num()) eps_ = (float) v->number;
        if (const slender::json::Value* rp = cfg.get("rope_parameters"); rp && rp->is_obj()) {
            if (const slender::json::Value* rt = rp->get("rope_theta"); rt && rt->is_num()) theta_ = (float) rt->number;
        }
        if (const slender::json::Value* rt = cfg.get("rope_theta"); rt && rt->is_num()) theta_ = (float) rt->number;
        if (const slender::json::Value* v = cfg.get("is_causal"); v && v->kind == slender::json::Kind::Bool) causal_ = v->boolean;
        else if (const slender::json::Value* v2 = dc->get("is_causal"); v2 && v2->kind == slender::json::Kind::Bool) causal_ = v2->boolean;
        if (const slender::json::Value* v = dc->get("selector_top_k"); v && v->is_num()) top_k_ = (int) v->number;
        const slender::json::Value* tl = dc->get("target_layer_ids");
        if (!tl || !tl->is_arr() || tl->array.empty()) { err = "dflash2: config.json lacks dflash_config.target_layer_ids"; return false; }
        taps_.clear();
        for (const slender::json::Value& x : tl->array) {
            int64_t iv = 0;
            if (!x.integer(iv)) { err = "dflash2: non-integer target_layer_ids entry"; return false; }
            taps_.push_back((int) iv);
        }

        slender::SafetensorsFile sf(st_path);
        auto lookup = [&](const std::string& name) -> const slender::StTensor* {
            if (const auto* t = sf.find(name)) return t;
            return sf.find("model." + name);
        };
        struct Item { std::string name; std::string kind; const slender::StTensor* st; };
        std::vector<Item> items;
        auto want = [&](const std::string& name, const char* kind) -> bool {
            const slender::StTensor* st = lookup(name);
            if (!st) { err = "dflash2: safetensors lacks " + name; return false; }
            items.push_back({name, kind, st});
            return true;
        };
        if (!want("fc.weight", "q8_0") || !want("hidden_norm.weight", "f32") || !want("norm.weight", "f32")) return false;
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            for (const char* m : {"self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                                  "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
                                  "mlp.down_proj.weight", "attention_conv.kernel_projection.weight",
                                  "mlp_conv.kernel_projection.weight"})
                if (!want(p + m, "q8_0")) return false;
            for (const char* v : {"input_layernorm.weight", "post_attention_layernorm.weight",
                                  "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                                  "attention_conv.base_kernel", "mlp_conv.base_kernel"})
                if (!want(p + v, "f32")) return false;
        }
        if (!want("candidate_selector.hidden_projection.weight", "q8_0") ||
            !want("candidate_selector.predecessor_codebook", "bf16") ||
            !want("candidate_selector.successor_codebook", "bf16"))
            return false;

        uint64_t off = 0, max_bytes = 0;
        for (const Item& it : items) {
            off = (off + 255ull) & ~255ull;
            Tensor t;
            t.name = it.name;
            t.dtype = it.kind;
            t.rows = it.st->rows();
            t.cols = it.st->ne0();
            if (it.kind == "q8_0") {
                if (t.cols % 32 != 0) { err = "dflash2: " + it.name + " cols not divisible by 32"; return false; }
                t.bytes = (uint64_t) t.rows * (uint64_t) (t.cols / 32) * 34u;
            } else if (it.kind == "f32") {
                t.bytes = (uint64_t) it.st->elements() * 4u;
            } else {
                t.bytes = (uint64_t) it.st->elements() * 2u;
            }
            t.off = off;
            off += t.bytes;
            max_bytes = std::max(max_bytes, t.bytes);
            tensors_.push_back(t);
        }
        if (!validate_shape(err)) return false;
        if (cudaMalloc((void**) &blob_, off) != cudaSuccess) { err = "dflash2: weights do not fit in VRAM (" + std::to_string(off >> 20) + " MiB)"; return false; }
        vram_ += off;
        blob_bytes_ = off;
        uint8_t* tmp = nullptr;
        if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
        struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
        std::vector<float> fbuf;
        std::vector<uint8_t> qbuf;
        for (size_t i = 0; i < items.size(); ++i) {
            const Item& it = items[i];
            const Tensor& t = tensors_[i];
            const int64_t elems = it.st->elements();
            const uint8_t* src = sf.data(*it.st);
            if (t.dtype == "q8_0") {
                fbuf.resize((size_t) elems);
                widen_st_to_f32(src, it.st->dtype, elems, fbuf.data());
                qbuf.resize((size_t) t.bytes);
                quant_q8_0_rows(fbuf.data(), t.rows, t.cols, qbuf.data());
                if (cudaMemcpy(tmp, qbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            } else if (t.dtype == "f32") {
                fbuf.resize((size_t) elems);
                widen_st_to_f32(src, it.st->dtype, elems, fbuf.data());
                if (cudaMemcpy(blob_ + t.off, fbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
            } else if (it.st->dtype == slender::StDtype::BF16) {
                if (cudaMemcpy(blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: codebook upload failed"; return false; }
            } else {
                fbuf.resize((size_t) elems);
                widen_st_to_f32(src, it.st->dtype, elems, fbuf.data());
                std::vector<uint16_t> bbuf((size_t) elems);
                for (int64_t k = 0; k < elems; ++k) bbuf[(size_t) k] = f32_to_bf16_bits(fbuf[(size_t) k]);
                if (cudaMemcpy(blob_ + t.off, bbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: codebook upload failed"; return false; }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Dflash2Drafter::load_gguf(const std::string& path, std::string& err) {
    try {
        slender::GgufFile gf(path);
        std::string arch;
        if (const auto* a = gf.get("general.architecture"); a && a->type == slender::MetaType::STRING) arch = a->s;
        auto find_meta = [&](const std::string& suffix) -> const slender::MetaValue* {
            if (!arch.empty()) {
                if (const auto* v = gf.get(arch + ".dflash2." + suffix)) return v;
                if (const auto* v = gf.get(arch + "." + suffix)) return v;
            }
            return gf.get("dflash2." + suffix);
        };
        if (const auto* v = find_meta("embedding_length"); v && v->is_num()) N_ = (int) v->num();
        if (const auto* v = find_meta("block_count"); v && v->is_num()) L_ = (int) v->num();
        if (const auto* v = find_meta("attention.head_count"); v && v->is_num()) NH_ = (int) v->num();
        if (const auto* v = find_meta("attention.head_count_kv"); v && v->is_num()) NKV_ = (int) v->num();
        if (const auto* v = find_meta("attention.key_length"); v && v->is_num()) HD_ = (int) v->num();
        if (const auto* v = find_meta("feed_forward_length"); v && v->is_num()) I_ = (int) v->num();
        if (const auto* v = find_meta("sliding_window"); v && v->is_num()) window_ = (int) v->num();
        if (const auto* v = find_meta("rope.freq_base"); v && v->is_num()) theta_ = (float) v->num();
        if (const auto* v = find_meta("attention.layer_norm_rms_epsilon"); v && v->is_num()) eps_ = (float) v->num();
        if (const auto* v = find_meta("conv_group"); v && v->is_num()) group_ = (int) v->num();
        if (const auto* v = find_meta("selector_rank"); v && v->is_num()) rank_ = (int) v->num();
        if (const auto* v = find_meta("selector_top_k"); v && v->is_num()) top_k_ = (int) v->num();
        if (const auto* v = find_meta("mask_token_id"); v && v->is_num()) mask_token_ = (int) v->num();
        if (const auto* v = find_meta("vocab_size"); v && v->is_num()) vocab_ = (int64_t) v->num();
        if (const auto* v = find_meta("is_causal"); v && v->is_num()) causal_ = v->u != 0;
        else if (const auto* v2 = find_meta("causal"); v2 && v2->is_num()) causal_ = v2->u != 0;
        if (const auto* v = find_meta("target_layers"); v && v->type == slender::MetaType::ARRAY) {
            taps_.clear();
            for (const auto& item : v->items) taps_.push_back((int) item.num());
        }

        auto lookup = [&](std::initializer_list<std::string> names) -> const slender::TensorInfo* {
            for (const std::string& n : names)
                if (const auto* ti = gf.find(n)) return ti;
            return nullptr;
        };
        struct Item { std::string canon; std::string target_dtype; const slender::TensorInfo* ti; };
        std::vector<Item> items;
        auto want = [&](const std::string& canon, std::initializer_list<std::string> alts, const char* kind) -> bool {
            const slender::TensorInfo* ti = lookup(alts);
            if (!ti) { err = "dflash2: GGUF lacks " + canon; return false; }
            std::string dt = kind;
            if (dt == "mat") dt = (ti->type == 2) ? "q4_0" : "q8_0";
            else if (dt == "cb") dt = (ti->type == 2) ? "q4_0" : "bf16";
            items.push_back({canon, dt, ti});
            return true;
        };
        if (!want("fc.weight", {"fc.weight", "dflash2.fc.weight"}, "mat") ||
            !want("hidden_norm.weight", {"hidden_norm.weight", "dflash2.hidden_norm.weight"}, "f32") ||
            !want("norm.weight", {"norm.weight", "dflash2.norm.weight", "output_norm.weight"}, "f32"))
            return false;
        for (int l = 0; l < L_; ++l) {
            const std::string lp = "layers." + std::to_string(l) + ".";
            const std::string bp = "dflash2.blk." + std::to_string(l) + ".";
            const std::string b2 = "blk." + std::to_string(l) + ".";
            if (!want(lp + "self_attn.q_proj.weight", {lp + "self_attn.q_proj.weight", bp + "attn_q.weight", b2 + "attn_q.weight"}, "mat") ||
                !want(lp + "self_attn.k_proj.weight", {lp + "self_attn.k_proj.weight", bp + "attn_k.weight", b2 + "attn_k.weight"}, "mat") ||
                !want(lp + "self_attn.v_proj.weight", {lp + "self_attn.v_proj.weight", bp + "attn_v.weight", b2 + "attn_v.weight"}, "mat") ||
                !want(lp + "self_attn.o_proj.weight", {lp + "self_attn.o_proj.weight", bp + "attn_output.weight", b2 + "attn_output.weight"}, "mat") ||
                !want(lp + "mlp.gate_proj.weight", {lp + "mlp.gate_proj.weight", bp + "ffn_gate.weight", b2 + "ffn_gate.weight"}, "mat") ||
                !want(lp + "mlp.up_proj.weight", {lp + "mlp.up_proj.weight", bp + "ffn_up.weight", b2 + "ffn_up.weight"}, "mat") ||
                !want(lp + "mlp.down_proj.weight", {lp + "mlp.down_proj.weight", bp + "ffn_down.weight", b2 + "ffn_down.weight"}, "mat") ||
                !want(lp + "attention_conv.kernel_projection.weight", {lp + "attention_conv.kernel_projection.weight", bp + "attn_conv.proj.weight", b2 + "attn_conv.proj.weight"}, "mat") ||
                !want(lp + "mlp_conv.kernel_projection.weight", {lp + "mlp_conv.kernel_projection.weight", bp + "mlp_conv.proj.weight", b2 + "mlp_conv.proj.weight"}, "mat") ||
                !want(lp + "input_layernorm.weight", {lp + "input_layernorm.weight", bp + "attn_norm.weight", b2 + "attn_norm.weight"}, "f32") ||
                !want(lp + "post_attention_layernorm.weight", {lp + "post_attention_layernorm.weight", bp + "ffn_norm.weight", b2 + "ffn_norm.weight"}, "f32") ||
                !want(lp + "self_attn.q_norm.weight", {lp + "self_attn.q_norm.weight", bp + "attn_q_norm.weight", b2 + "attn_q_norm.weight"}, "f32") ||
                !want(lp + "self_attn.k_norm.weight", {lp + "self_attn.k_norm.weight", bp + "attn_k_norm.weight", b2 + "attn_k_norm.weight"}, "f32") ||
                !want(lp + "attention_conv.base_kernel", {lp + "attention_conv.base_kernel", bp + "attn_conv.base", b2 + "attn_conv.base"}, "f32") ||
                !want(lp + "mlp_conv.base_kernel", {lp + "mlp_conv.base_kernel", bp + "mlp_conv.base", b2 + "mlp_conv.base"}, "f32"))
                return false;
        }
        if (!want("candidate_selector.hidden_projection.weight", {"candidate_selector.hidden_projection.weight", "dflash2.selector.proj.weight", "selector_hidden_projection.weight"}, "mat") ||
            !want("candidate_selector.predecessor_codebook", {"candidate_selector.predecessor_codebook", "dflash2.selector.pred", "selector_predecessor"}, "cb") ||
            !want("candidate_selector.successor_codebook", {"candidate_selector.successor_codebook", "dflash2.selector.succ", "selector_successor"}, "cb"))
            return false;

        uint64_t off = 0, max_bytes = 0;
        for (const Item& it : items) {
            off = (off + 255ull) & ~255ull;
            Tensor t;
            t.name = it.canon;
            t.dtype = it.target_dtype;
            const int64_t cols = it.ti->shape.empty() ? 0 : (int64_t) it.ti->shape[0];
            int64_t rows = 1;
            for (size_t d = 1; d < it.ti->shape.size(); ++d) rows *= (int64_t) it.ti->shape[d];
            t.rows = rows;
            t.cols = cols;
            if (t.dtype == "q8_0") {
                if (cols % 32 != 0) { err = "dflash2: GGUF " + t.name + " cols not divisible by 32"; return false; }
                t.bytes = (uint64_t) rows * (uint64_t) (cols / 32) * 34u;
            } else if (t.dtype == "q4_0") {
                if (cols % 32 != 0) { err = "dflash2: GGUF " + t.name + " cols not divisible by 32"; return false; }
                t.bytes = (uint64_t) rows * (uint64_t) (cols / 32) * 18u;
            } else if (t.dtype == "f32") t.bytes = it.ti->elements() * 4u;
            else t.bytes = it.ti->elements() * 2u;
            t.off = off;
            off += t.bytes;
            max_bytes = std::max(max_bytes, t.bytes);
            tensors_.push_back(t);
        }
        if (!validate_shape(err)) return false;
        if (cudaMalloc((void**) &blob_, off) != cudaSuccess) { err = "dflash2: GGUF weights do not fit in VRAM (" + std::to_string(off >> 20) + " MiB)"; return false; }
        vram_ += off;
        blob_bytes_ = off;
        uint8_t* tmp = nullptr;
        if (cudaMalloc((void**) &tmp, max_bytes) != cudaSuccess) { err = "dflash2: upload scratch"; return false; }
        struct TmpFree { uint8_t* p; ~TmpFree() { cudaFree(p); } } tmp_free{tmp};
        std::vector<float> fbuf;
        std::vector<uint8_t> qbuf;
        for (size_t i = 0; i < items.size(); ++i) {
            const Item& it = items[i];
            const Tensor& t = tensors_[i];
            const uint8_t* src = gf.tensor_data(*it.ti);
            const int64_t elems = (int64_t) it.ti->elements();
            if (t.dtype == "q8_0") {
                const uint8_t* qsrc = src;
                if (it.ti->type != 8) {
                    fbuf.resize((size_t) elems);
                    if (it.ti->type == 0) std::memcpy(fbuf.data(), src, (size_t) elems * 4u);
                    else if (it.ti->type == 1) { const auto* p = reinterpret_cast<const uint16_t*>(src); for (int64_t k = 0; k < elems; ++k) fbuf[(size_t) k] = f16_to_f32(p[k]); }
                    else if (it.ti->type == 30) { const auto* p = reinterpret_cast<const uint16_t*>(src); for (int64_t k = 0; k < elems; ++k) fbuf[(size_t) k] = bf16_to_f32(p[k]); }
                    else { err = "dflash2: unsupported GGUF tensor type " + std::string(it.ti->type_name()) + " for " + t.name; return false; }
                    qbuf.resize((size_t) t.bytes);
                    quant_q8_0_rows(fbuf.data(), t.rows, t.cols, qbuf.data());
                    qsrc = qbuf.data();
                }
                if (cudaMemcpy(tmp, qsrc, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
                kernels::df2_q8_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols, (int) t.cols, t.rows * t.cols / 32, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
            } else if (t.dtype == "q4_0" && t.name.find("_codebook") != std::string::npos) {
                if (cudaMemcpy(blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: codebook upload failed"; return false; }
            } else if (t.dtype == "q4_0") {
                if (cudaMemcpy(tmp, src, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: weight upload failed"; return false; }
                kernels::df2_q4_tile(tmp, blob_ + t.off, blob_ + t.off + (uint64_t) t.rows * (uint64_t) t.cols / 2, (int) t.cols, t.rows * t.cols / 32, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: weight conversion failed"; return false; }
                q4_ = true;
            } else if (t.dtype == "f32") {
                if (it.ti->type == 0) {
                    if (cudaMemcpy(blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: vector upload failed"; return false; }
                } else {
                    fbuf.resize((size_t) elems);
                    if (it.ti->type == 1) { const auto* p = reinterpret_cast<const uint16_t*>(src); for (int64_t k = 0; k < elems; ++k) fbuf[(size_t) k] = f16_to_f32(p[k]); }
                    else if (it.ti->type == 30) { const auto* p = reinterpret_cast<const uint16_t*>(src); for (int64_t k = 0; k < elems; ++k) fbuf[(size_t) k] = bf16_to_f32(p[k]); }
                    else { err = "dflash2: unsupported GGUF float type " + std::string(it.ti->type_name()) + " for " + t.name; return false; }
                    if (cudaMemcpy(blob_ + t.off, fbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: vector upload failed"; return false; }
                }
            } else {
                if (it.ti->type == 30) {
                    if (cudaMemcpy(blob_ + t.off, src, t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: codebook upload failed"; return false; }
                } else {
                    fbuf.resize((size_t) elems);
                    if (it.ti->type == 0) std::memcpy(fbuf.data(), src, (size_t) elems * 4u);
                    else if (it.ti->type == 1) { const auto* p = reinterpret_cast<const uint16_t*>(src); for (int64_t k = 0; k < elems; ++k) fbuf[(size_t) k] = f16_to_f32(p[k]); }
                    else { err = "dflash2: unsupported GGUF codebook type " + std::string(it.ti->type_name()); return false; }
                    std::vector<uint16_t> bbuf((size_t) elems);
                    for (int64_t k = 0; k < elems; ++k) bbuf[(size_t) k] = f32_to_bf16_bits(fbuf[(size_t) k]);
                    if (cudaMemcpy(blob_ + t.off, bbuf.data(), t.bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "dflash2: codebook upload failed"; return false; }
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Dflash2Drafter::load(const std::string& path, int device, std::string& err) {
    device_ = device;
    const OnDevice on_device(device_);
    tensors_.clear();
    taps_.clear();
    causal_ = false;
    top_k_ = 16;
    q4_ = false;
    bool loaded = false;
    if (is_directory_path(path) || ends_with(path, ".safetensors")) {
        loaded = load_safetensors(path, err);
    } else {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) { err = "dflash2: cannot open " + path; return false; }
        char magic[4] = {};
        const size_t got = std::fread(magic, 1, 4, f);
        std::fclose(f);
        if (got == 4 && std::memcmp(magic, "DF2P", 4) == 0) loaded = load_df2p(path, err);
        else if (got == 4 && std::memcmp(magic, "GGUF", 4) == 0) loaded = load_gguf(path, err);
        else { err = "dflash2: " + path + " is not a DF2P pack, GGUF file, or safetensors directory"; return false; }
    }
    if (!loaded) return false;
    if (!make_streams(err)) return false;
    return alloc(err);
}

bool Dflash2Drafter::make_streams(std::string& err) {
    // the draft round runs while the verifier's async commit still has work on the card: a high-priority stream keeps it from queueing behind that
    // (CUDA by default; on HIP only with SLENDER_DF2_PRIO=1, where the engine's other streams keep the default priority)
    int prio_lo = 0, prio_hi = 0;
#if defined(SLENDER_USE_HIP)
    static const bool hi_prio = [] { const char* e = std::getenv("SLENDER_DF2_PRIO"); return e && e[0] == '1'; }();
    if (hi_prio) hipDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        hipStreamCreateWithPriority(&cs2_, hipStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#else
    static const bool hi_prio = [] { const char* e = std::getenv("SLENDER_DF2_PRIO"); return !(e && e[0] == '0'); }();
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess ||
        cudaStreamCreateWithPriority(&cs2_, cudaStreamNonBlocking, hi_prio ? prio_hi : 0) != cudaSuccess) {
#endif
        err = "dflash2: stream";
        return false;
    }
    if (cudaStreamCreateWithFlags(&early_cs_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "dflash2: early stream";
        return false;
    }
    for (auto& e : ev_hs_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    if (cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_early_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: events";
        return false;
    }
    for (int l = 0; l < 8; ++l)
        if (cudaEventCreateWithFlags(&ev_ctx_[l], cudaEventDisableTiming) != cudaSuccess) { err = "dflash2: events"; return false; }
    if (const char* e = std::getenv("SLENDER_DF2_PROFILE"); e && e[0] == '1') prof_ = new Prof();
    if (const char* e = std::getenv("SLENDER_DF2_TIMING"); e && e[0] == '1') {
        timing_ = true;
        cudaEventCreate(&ev_a_);
        cudaEventCreate(&ev_b_);
    }
    return true;
}

bool Dflash2Drafter::alloc(std::string& err) {
    auto dev = [&](auto** p, size_t n) {
        using T = std::remove_pointer_t<std::remove_reference_t<decltype(*p)>>;
        if (cudaMalloc((void**) p, n * sizeof(T)) != cudaSuccess) return false;
        vram_ += n * sizeof(T);
        return true;
    };
    const size_t B = kRows;
    const size_t max_in = std::max<size_t>({std::max<size_t>(taps_.size(), 1) * (size_t) N_, (size_t) I_, (size_t) NH_ * (size_t) HD_, (size_t) N_});
    const size_t dyn_stride = (size_t) (4 * (N_ / group_));
    const size_t part_floats = kernels::df2_attention_part_floats(NH_, NKV_, HD_);
    bool ok = dev(&d_meta_, 32) && dev(&d_meta_ctx_, 32) && dev(&xq_, kernels::native_q8_1_bytes(N_, kRows) + 4096) && dev(&xil_, kernels::native_q8_1_il_bytes(N_, kRows) + 4096) &&
              dev(&xqp_, max_in * kRows + (size_t) N_ + 4096) && dev(&xdp_, (max_in / 32) * kRows + (size_t) (N_ / 32) + 64) &&
              dev(&xqc_, max_in * kRows + 4096) && dev(&xdc_, (max_in / 32) * kRows + 64) &&
              dev(&rt_ctx_, 2 * B * (size_t) HD_) && dev(&rope_inv_, (size_t) (HD_ / 2)) &&
              dev(&fcy_, B * N_) && dev(&hctx_, B * N_) && dev(&kc_, (size_t) L_ * B * NKV_ * HD_) && dev(&vc_, (size_t) L_ * B * NKV_ * HD_) && dev(&h_, B * N_) && dev(&mask_x_, (size_t) kDrafts * (size_t) N_) && dev(&xn_, B * N_) &&
              dev(&xc_, B * N_) && dev(&dyn_, B * dyn_stride) && dev(&q_, B * NH_ * HD_) && dev(&qn_, B * NH_ * HD_) && dev(&k_, B * NKV_ * HD_) && dev(&v_, B * NKV_ * HD_) &&
              dev(&kblk_, B * NKV_ * HD_) && dev(&ao_, B * NH_ * HD_) && dev(&o_, B * N_) && dev(&gate_, B * I_) && dev(&up_, B * I_) && dev(&mlp_, B * N_) &&
              dev(&part_, part_floats) && dev(&fn_, B * N_) && dev(&topval_, kDrafts * 16) && dev(&toptok_, kDrafts * 16) &&
              dev(&hsel_, kDrafts * rank_) && dev(&topscratch_, (size_t) kDrafts * kernels::kDf2TopBlocks * kernels::kDf2TopK * 2);
    const char* kv_f32_env = std::getenv("SLENDER_DF2_KV_F32");
    kv_fp16_ = !(kv_f32_env != nullptr && kv_f32_env[0] == '1');
    const size_t kv_ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
    ok = ok && dev(&landing_, (size_t) kRows * (std::max)(taps_.size(), size_t(1)) * (size_t) N_);
    for (int l = 0; ok && l < L_; ++l) {
        if (cudaMalloc(&kring_[l], kv_ring_bytes) != cudaSuccess || cudaMalloc(&vring_[l], kv_ring_bytes) != cudaSuccess) {
            ok = false;
        } else {
            vram_ += 2u * kv_ring_bytes;
        }
    }
    if (!ok) { err = "dflash2: the drafter's buffers do not fit in VRAM"; return false; }
    void* hd = nullptr;
    void* dd = nullptr;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped staging"; return false; }
    h_meta_ = (int32_t*) hd;
    m_meta_ = (int32_t*) dd;
    if (!mapped(32 * 4, (void**) &hd, &dd)) { err = "dflash2: mapped context staging"; return false; }
    h_meta_ctx_ = (int32_t*) hd;
    m_meta_ctx_ = (int32_t*) dd;
    if (!mapped(64 * 4, &hd, &dd)) { err = "dflash2: mapped output"; return false; }
    h_out_ = (int32_t*) hd;
    out_tok_ = (int32_t*) dd;            // the select kernel writes the 7 picks here (host-visible) ...
    out_prob_ = (float*) dd + 16;        // ... and their probabilities at +16 ints
    rt_blk_ = rt_ctx_ + B * (size_t) HD_;
    cudaMemset(rt_ctx_, 0, 2 * B * (size_t) HD_ * 4);
    kernels::df2_rope_inv(theta_, rope_inv_, nullptr, HD_);
    if (cudaMalloc((void**) &tag_, (size_t) kRing * 8) != cudaSuccess) { err = "dflash2: ring tags"; return false; }
    vram_ += (uint64_t) kRing * 8;
    cudaMemset(tag_, 0xff, (size_t) kRing * 8);   // -1: no slot holds a context row yet
    for (int64_t& t : slot_pos_) t = -1;
    init_ring_log();
    cudaMemset(xqp_, 0, max_in * kRows + (size_t) N_ + 4096);
    cudaMemset(xdp_, 0, ((max_in / 32) * kRows + (size_t) (N_ / 32) + 64) * 4);
    cudaMemset(xqc_, 0, max_in * kRows + 4096);
    cudaMemset(xdc_, 0, ((max_in / 32) * kRows + 64) * 4);
    for (int l = 0; l < L_; ++l) { cudaMemset(kring_[l], 0, kv_ring_bytes); cudaMemset(vring_[l], 0, kv_ring_bytes); }
    mask_x_set_ = false;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool Dflash2Drafter::ensure_mask_x(std::string& err) {
    if (mask_x_set_) return true;
    if (!embed_ || mask_x_ == nullptr || d_meta_ == nullptr) {
        err = "dflash2: mask embedding cache is not initialized";
        return false;
    }
    const OnDevice on_device(device_);
    int32_t mk[kDrafts];
    for (int i = 0; i < kDrafts; ++i) mk[i] = mask_token_;
    if (cudaMemcpyAsync(d_meta_ + 25, mk, (size_t) kDrafts * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
        err = std::string("dflash2: mask_x upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    embed_(d_meta_ + 25, kDrafts, mask_x_, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = std::string("dflash2: mask_x gather: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    mask_x_set_ = true;
    return true;
}

bool Dflash2Drafter::head_bp_inplace() const {
    return !head_is_dhead_ && !dhead_shared_ && native_head_ != nullptr && native_head_->bitplane_inplace();
}

void Dflash2Drafter::reset_context_tokens() {
    if (!screen_mapped_ || n_dvocab_cap_ <= 0 || dvocab_ == nullptr || screen_ == nullptr) return;
    if (dyn_oov_tokens_.empty() && dyn_pending_.empty() && dyn_flushed_ == 0) return;
    const OnDevice on_device(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    for (int32_t tok : dyn_oov_tokens_) {
        if (tok >= 0 && (int64_t) tok < (int64_t) in_dyn_vocab_.size()) in_dyn_vocab_[(size_t) tok] = 0u;
    }
    dyn_oov_tokens_.clear();
    dyn_pending_.clear();
    if (dyn_flushed_ > 0) {
        for (int64_t i = n_dvocab_base_; i < n_dvocab_base_ + dyn_flushed_; ++i) dvocab_host_[(size_t) i] = -1;
        cudaMemcpyAsync(dvocab_ + n_dvocab_base_, dvocab_host_.data() + n_dvocab_base_,
                        (size_t) dyn_flushed_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
        kernels::q80_screen_pack_mapped(head_w_, dvocab_, n_dvocab_base_, dyn_flushed_, n_dvocab_, N_, head_n_vocab_,
                                        head_bp_inplace(), screen_, cs_);
        cudaStreamSynchronize(cs_);
        dyn_flushed_ = 0;
        h_screen_dirty_ = true;
    }
}

void Dflash2Drafter::note_context_tokens(const int32_t* toks, int n) {
    if (!screen_mapped_ || n_dvocab_cap_ <= 0 || toks == nullptr || n <= 0) return;
    const int cap = (int) n_dvocab_cap_;
    if ((int) dyn_oov_tokens_.size() >= cap) return;
    for (int i = 0; i < n; ++i) {
        const int32_t tok = toks[i];
        if (tok < 0 || (int64_t) tok >= head_n_vocab_) continue;
        if ((int64_t) tok < (int64_t) in_base_vocab_.size() && in_base_vocab_[(size_t) tok] != 0u) continue;
        if ((int64_t) tok < (int64_t) in_dyn_vocab_.size() && in_dyn_vocab_[(size_t) tok] != 0u) continue;
        if ((int64_t) tok < (int64_t) in_dyn_vocab_.size()) in_dyn_vocab_[(size_t) tok] = 1u;
        dyn_oov_tokens_.push_back(tok);
        dyn_pending_.push_back(tok);
        if ((int) dyn_oov_tokens_.size() >= cap) break;
    }
}

void Dflash2Drafter::flush_dynamic_vocab(cudaStream_t cs) {
    if (dyn_pending_.empty() || !screen_mapped_ || screen_ == nullptr || dvocab_ == nullptr || head_w_ == nullptr) return;
    const int64_t at = n_dvocab_base_ + dyn_flushed_;
    const int64_t m = (std::min)((int64_t) dyn_pending_.size(), n_dvocab_ - at);
    if (m <= 0) { dyn_pending_.clear(); return; }
    for (int64_t i = 0; i < m; ++i) dvocab_host_[(size_t) (at + i)] = dyn_pending_[(size_t) i];
    cudaMemcpyAsync(dvocab_ + at, dvocab_host_.data() + at, (size_t) m * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
    kernels::q80_screen_pack_mapped(head_w_, dvocab_, at, m, n_dvocab_, N_, head_n_vocab_, head_bp_inplace(), screen_, cs);
    dyn_flushed_ += m;
    dyn_pending_.clear();
    h_screen_dirty_ = true;
}

void Dflash2Drafter::init_screen() {
    if (screen_ != nullptr) return;   // already built (e.g. mapped 65K+512 OOV screen in bind())
    screen_scr_ = nullptr;
    screen_bytes_ = 0;
    screen_shared_ = false;
    screen_was_on_ = false;
    if (head_type_ != GGML_Q8_0 || head_w_ == nullptr || !kernels::q80_screen_supported(N_) || n_dvocab_ < 4096) return;
    bool forced = false;
    if (!df2_screen_env_allowed(device_, forced)) return;
    screen_k_ = df2_screen_k_env();
    const size_t s_bytes = kernels::q80_screen_bytes(N_, n_dvocab_);
    const size_t scr_bytes = kernels::q80_screen_topk_scratch_bytes(n_dvocab_, kDrafts);
    if (!forced) {
        size_t free_mem = 0, total_mem = 0;
        if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess && free_mem < s_bytes + scr_bytes + (64ull << 20)) {
            std::fprintf(stderr, "slender dflash2: skipping 2-bit head screen (needs %.1f MiB, %.1f MiB free; falling back to full Q8_0 head)\n",
                         (double) (s_bytes + scr_bytes) / 1048576.0, (double) free_mem / 1048576.0);
            return;
        }
    }
    void* sp = nullptr;
    void* scr = nullptr;
    if (cudaMalloc(&sp, s_bytes) != cudaSuccess || cudaMalloc(&scr, scr_bytes) != cudaSuccess) {
        if (sp) cudaFree(sp);
        if (scr) cudaFree(scr);
        (void) cudaGetLastError();
        std::fprintf(stderr, "slender dflash2: 2-bit head screen OOM (%.1f MiB); falling back to full Q8_0 head\n",
                     (double) (s_bytes + scr_bytes) / 1048576.0);
        return;
    }
    try {
        const int64_t nv_pack = screen_mapped_ ? head_n_vocab_ : n_dvocab_;
        const int32_t* map_pack = screen_mapped_ ? dvocab_ : nullptr;
        kernels::q80_screen_pack_mapped(head_w_, map_pack, 0, n_dvocab_, n_dvocab_, N_, nv_pack, head_bp_inplace(), sp, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(sp);
            cudaFree(scr);
            (void) cudaGetLastError();
            std::fprintf(stderr, "slender dflash2: 2-bit head screen pack failed; falling back to full Q8_0 head\n");
            return;
        }
    } catch (const std::exception&) {
        cudaFree(sp);
        cudaFree(scr);
        (void) cudaGetLastError();
        return;
    }
    screen_ = sp;
    screen_scr_ = scr;
    screen_bytes_ = s_bytes;
    screen_was_on_ = true;
    h_screen_dirty_ = true;
    vram_ += s_bytes + scr_bytes;
}

bool Dflash2Drafter::bind_raw(EmbedFn embed, const void* head_w, int head_type, int64_t head_rows, const std::vector<int32_t>& vocab, std::string& err) {
    const OnDevice on_device(device_);
    embed_ = std::move(embed);
    mask_x_set_ = false;
    head_w_ = head_w;
    head_type_ = head_type;
    if (screen_ == nullptr) {
        n_dvocab_ = head_rows;
        if (!vocab.empty()) {
            n_dvocab_ = (int64_t) vocab.size();
            if (dhead_shared_) {   // the MTP drafter's copy of the same vocabulary (checked in bind)
                dvocab_ = const_cast<int32_t*>(shared_.vocab_dev);
            } else {
                if (cudaMalloc((void**) &dvocab_, vocab.size() * 4) != cudaSuccess) { err = "dflash2: draft vocabulary"; return false; }
                vram_ += vocab.size() * 4;
                cudaMemcpy(dvocab_, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            }
        }
        init_screen();
    }
    if (screen_ == nullptr) {
        if ((n_dvocab_ + kernels::kDf2TopBlocks - 1) / kernels::kDf2TopBlocks > 4096) { err = "dflash2: the head has too many rows for the top-k"; return false; }
        if (!logits_ && cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

bool Dflash2Drafter::bind_external_head(EmbedFn embed, int64_t n_vocab, ExternalHeadFn head_fn, std::string& err,
                                        std::function<void()> pre_launch, std::function<void()> post_finish) {
    if (n_vocab <= 0) { err = "dflash2: empty external draft head"; return false; }
    embed_ = std::move(embed);
    mask_x_set_ = false;
    head_w_ = nullptr;
    head_type_ = -1;
    head_n_vocab_ = n_vocab;
    n_dvocab_ = n_vocab;
    ext_head_ = true;
    ext_head_fn_ = std::move(head_fn);
    ext_head_pre_launch_ = std::move(pre_launch);
    ext_head_post_finish_ = std::move(post_finish);
    bound_ = true;
    return true;
}

void Dflash2Drafter::set_external_head(ExternalHeadFn head_fn, std::function<void()> pre_launch,
                                       std::function<void()> post_finish) {
    const OnDevice on_device(device_);
    for (cudaGraphExec_t& e : exec_) {
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    }
    graph_taps_ = nullptr;
    ext_head_ = true;
    ext_head_fn_ = std::move(head_fn);
    ext_head_pre_launch_ = std::move(pre_launch);
    ext_head_post_finish_ = std::move(post_finish);
}

#ifndef SLENDER_DF2_NO_BIND   // the split engine (src/split) binds through bind_raw only: bind() copies head rows between cards with the peer API
namespace {

bool df2_dynamic_vocab_on() {
    static const bool on = [] {
        const char* e = slender::env_get("DF2_DYNAMIC_VOCAB");
        return !(e != nullptr && e[0] == '0');
    }();
    return on;
}

int64_t df2_screen_vocab_cap() {
    static const int64_t cap = [] {
        const char* e = slender::env_get("DF2_SCREEN_VOCAB");
        if (e == nullptr || e[0] == '\0') return int64_t(0);
        const long long v = std::atoll(e);
        return v > 0 ? (int64_t) v : int64_t(0);
    }();
    return cap;
}

}  // namespace

bool Dflash2Drafter::bind(const WeightTable& wt, const NativeHead* head, const std::string& vocab_file, std::string& err, int head_device) {
    const OnDevice on_device(device_);
    if (head == nullptr || !head->loaded()) { err = "dflash2: the drafter needs the native head (--native)"; return false; }
    const WeightRef* we = wt.find("token_embd.weight");
    if (we == nullptr && native_embed() == nullptr) { err = "dflash2: token_embd.weight is missing"; return false; }   // (a later stage of a layer split may not carry it: the native table serves)
    EmbedFn embed = [we](const int32_t* tok, int n, float* out, cudaStream_t cs) {
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok, n, out, cs);
        } else if (we != nullptr) {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            kernels::embedding_gather_dev(codes, scales, offsets, tok, n, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                          (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), out, cs);
        }
    };
    std::vector<int32_t> vocab;
    // SLENDER_DF2_HEAD=native: the drafter runs its head on the target's own resident head (every vocabulary row, no 213 MiB pruned copy, no vocabulary file read)
    // (a head on another card, a layer split's last stage, is not read in place: the pruned copy is gathered there and copied over, as before)
    const bool head_native = Dflash2Drafter::head_native() && (head_device < 0 || head_device == device_);
    if (!vocab_file.empty() && !head_native) {
        if (std::FILE* vf = std::fopen(vocab_file.c_str(), "rb")) {
            std::fseek(vf, 0, SEEK_END);
            const long size = std::ftell(vf);
            std::fseek(vf, 0, SEEK_SET);
            if (size >= 4 && size % 4 == 0) {
                vocab.resize((size_t) size / 4);
                if (std::fread(vocab.data(), 4, vocab.size(), vf) != vocab.size()) vocab.clear();
            }
            std::fclose(vf);
        }
    }
    native_head_ = head;
    const void* hw = head->weights();
    const int64_t row_bytes = (int64_t) head->row_bytes();
    int64_t head_rows = row_bytes > 0 ? (int64_t) (head->weight_bytes() / (uint64_t) row_bytes) : 0;
    head_n_vocab_ = head_rows;
    screen_mapped_ = false;
    bool built_mapped_screen = false;
    const bool same_dev = head_device < 0 || head_device == device_;
    // Opt-in compact prefix + dynamic OOV 2-bit screener (SLENDER_DF2_SCREEN_VOCAB=65536): when no draft_vocab.bin
    // was provided, builds the zero-copy mapped 2-bit screen over [0..cap) + 512 dynamic OOV context tokens
    // (~40.3 MiB vs ~151.6 MiB for full 248K vocab on Qwen4, saving ~111 MiB VRAM). Default OFF (0) so full-vocab
    // models without a frequency-ranked draft_vocab.bin never lose acceptance on high-ID BPE/special/CJK tokens.
    if (vocab.empty() && !head_native && same_dev && head->type() == GGML_Q8_0 && !head->on_host() &&
        kernels::q80_screen_supported(N_)) {
        const int64_t cap = df2_screen_vocab_cap();
        if (cap >= 4096 && cap < head_rows) {
            vocab.resize((size_t) cap);
            for (int64_t i = 0; i < cap; ++i) vocab[(size_t) i] = (int32_t) i;
        }
    }
    // Mapped 2-bit proxy screen over `vocab` (+ 512 dynamic OOV slots) reading Stage-2 directly from the target
    // NativeHead (both raw Q8_0 and 4+2+2 bit-plane inplace): ~41 MiB total VRAM, ZERO dhead_ copy!
    if (!vocab.empty() && same_dev && head->type() == GGML_Q8_0 && !head->on_host() &&
        kernels::q80_screen_supported(N_) && (int64_t) vocab.size() >= 4096) {
        bool forced = false;
        if (df2_screen_env_allowed(device_, forced)) {
            bool ids_ok = true;
            for (int32_t id : vocab) {
                if (id < 0 || (int64_t) id >= head_rows) { ids_ok = false; break; }
            }
            if (ids_ok) {
                const int64_t n_base = (int64_t) vocab.size();
                const int64_t n_cap = df2_dynamic_vocab_on()
                    ? (std::min)((int64_t) kMaxDynamicVocab, (std::max)(int64_t(0), head_rows - n_base))
                    : int64_t(0);
                const int64_t n_tot = n_base + n_cap;
                const size_t dv_bytes = (size_t) n_tot * sizeof(int32_t);
                const size_t s_bytes = kernels::q80_screen_bytes(N_, n_tot);
                const size_t scr_bytes = kernels::q80_screen_topk_scratch_bytes(n_tot, kDrafts);
                bool vram_ok = true;
                if (!forced) {
                    size_t free_mem = 0, total_mem = 0;
                    if (cudaMemGetInfo(&free_mem, &total_mem) == cudaSuccess &&
                        free_mem < s_bytes + scr_bytes + dv_bytes + (64ull << 20)) {
                        vram_ok = false;
                    }
                }
                int32_t* dv = nullptr;
                void* sp = nullptr;
                void* scr = nullptr;
                if (vram_ok && cudaMalloc((void**) &dv, dv_bytes) == cudaSuccess &&
                    cudaMalloc(&sp, s_bytes) == cudaSuccess && cudaMalloc(&scr, scr_bytes) == cudaSuccess) {
                    dvocab_host_.resize((size_t) n_tot);
                    std::memcpy(dvocab_host_.data(), vocab.data(), (size_t) n_base * sizeof(int32_t));
                    for (int64_t i = n_base; i < n_tot; ++i) dvocab_host_[(size_t) i] = -1;
                    cudaMemcpy(dv, dvocab_host_.data(), dv_bytes, cudaMemcpyHostToDevice);
                    try {
                        kernels::q80_screen_pack_mapped(hw, dv, 0, n_tot, n_tot, N_, head_rows, head->bitplane_inplace(), sp, nullptr);
                        if (cudaDeviceSynchronize() == cudaSuccess) {
                            dvocab_ = dv;
                            screen_ = sp;
                            screen_scr_ = scr;
                            screen_bytes_ = s_bytes;
                            screen_k_ = df2_screen_k_env();
                            screen_was_on_ = true;
                            screen_mapped_ = true;
                            h_screen_dirty_ = true;
                            n_dvocab_base_ = n_base;
                            n_dvocab_cap_ = n_cap;
                            n_dvocab_ = n_tot;
                            head_is_dhead_ = false;
                            dhead_ = nullptr;
                            dhead_bytes_ = 0;
                            vram_ += s_bytes + scr_bytes + dv_bytes;
                            in_base_vocab_.assign((size_t) head_rows, 0u);
                            for (int64_t i = 0; i < n_base; ++i) in_base_vocab_[(size_t) dvocab_host_[(size_t) i]] = 1u;
                            in_dyn_vocab_.assign((size_t) head_rows, 0u);
                            dyn_oov_tokens_.clear();
                            dyn_pending_.clear();
                            dyn_flushed_ = 0;
                            built_mapped_screen = true;
                        }
                    } catch (const std::exception&) {
                        (void) cudaGetLastError();
                    }
                }
                if (!built_mapped_screen) {
                    (void) cudaGetLastError();
                    if (dv) cudaFree(dv);
                    if (sp) cudaFree(sp);
                    if (scr) cudaFree(scr);
                    dvocab_host_.clear();
                }
            }
        }
    }
    if (built_mapped_screen) {
        // Zero-copy mapped 2-bit screen built directly against target head `hw` (`head->weights()`).
    } else if (!vocab.empty() && shared_.rows != nullptr && !std::getenv("SLENDER_DF2_SHARE_HEAD_OFF") && shared_.type == head->type() &&
        shared_.n == (int64_t) vocab.size() && shared_.vocab_host != nullptr && *shared_.vocab_host == vocab && shared_.vocab_dev != nullptr) {
        // DF-05: the MTP drafter gathered these very rows (same vocabulary ids in the same order, the main head's own layout and type): use them
        dhead_ = const_cast<uint8_t*>(shared_.rows);
        dhead_shared_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && !head->bitplane_inplace() && head_device >= 0 && head_device != device_) {
        // the head is on another card: gather the subset's rows there, copy them over once
        const size_t bytes = (size_t) ((int64_t) vocab.size() * row_bytes);
        uint8_t* tmp = nullptr;
        int32_t* dv = nullptr;
        {
            const OnDevice on_head(head_device);
            if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &tmp, bytes) != cudaSuccess) {
                if (dv) cudaFree(dv);
                err = "dflash2: the draft vocabulary's head rows do not fit on the head's card";
                return false;
            }
            cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
            kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), tmp, nullptr);
            cudaDeviceSynchronize();
            cudaFree(dv);
        }
        if (cudaMalloc((void**) &dhead_, bytes) != cudaSuccess) {
            { const OnDevice on_head(head_device); cudaFree(tmp); }
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        const cudaError_t pe = cudaMemcpyPeer(dhead_, device_, tmp, head_device, bytes);
        { const OnDevice on_head(head_device); cudaFree(tmp); }
        if (pe != cudaSuccess) { err = std::string("dflash2: the head rows' copy to the drafter's card: ") + cudaGetErrorString(pe); return false; }
        vram_ += bytes;
        dhead_bytes_ = bytes;
        head_is_dhead_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else if (!vocab.empty() && !head->bitplane_inplace()) {
        int32_t* dv = nullptr;
        if (cudaMalloc((void**) &dv, vocab.size() * 4) != cudaSuccess || cudaMalloc((void**) &dhead_, (size_t) ((int64_t) vocab.size() * row_bytes)) != cudaSuccess) {
            if (dv) cudaFree(dv);
            err = "dflash2: the draft vocabulary's head rows do not fit";
            return false;
        }
        cudaMemcpy(dv, vocab.data(), vocab.size() * 4, cudaMemcpyHostToDevice);
        kernels::gather_rows((const uint8_t*) hw, row_bytes, dv, (int64_t) vocab.size(), dhead_, nullptr);
        cudaDeviceSynchronize();
        cudaFree(dv);
        vram_ += (uint64_t) ((int64_t) vocab.size() * row_bytes);
        dhead_bytes_ = (uint64_t) ((int64_t) vocab.size() * row_bytes);
        head_is_dhead_ = true;
        hw = dhead_;
        head_rows = (int64_t) vocab.size();
    } else {
        // Full target head in place (no vocab subset, SLENDER_DF2_HEAD=native, or already bit-plane repacked without subset gather).
        vocab.clear();
        if (same_dev) screen_mapped_ = true;
    }
    if (!bind_raw(embed, hw, head->type(), head_rows, vocab, err)) return false;
    std::fprintf(stderr, "slender dflash2: N=%d L=%d NH=%d NKV=%d HD=%d%s%s, %lld-token draft head (%.1f MiB%s), drafter %.0f MiB of VRAM (%s weights)\n",
                 N_, L_, NH_, NKV_, HD_, causal_ ? " causal" : "", kv_fp16_ ? " kv-bf16" : " kv-f32", (long long) n_dvocab_,
                 built_mapped_screen ? 0.0 : (double) (n_dvocab_ * row_bytes) / 1048576.0,
                 built_mapped_screen ? ", zero-copy mapped 2-bit screen" : (dhead_shared_ ? ", the MTP drafter's copy, no second one" : ""),
                 (double) vram_ / 1048576.0, q4_ ? "Q4_0" : "Q8_0");
    if (screen_ != nullptr) {
        if (built_mapped_screen) {
            std::fprintf(stderr, "slender dflash2: 2-bit mapped Q8_0 draft screen active over %lld base + %lld dynamic OOV tokens (%.1f MiB proxy, K_cand=%d, 0-ULP exact rescore)\n",
                         (long long) n_dvocab_base_, (long long) n_dvocab_cap_, (double) screen_bytes_ / 1048576.0, screen_k_);
        } else {
            std::fprintf(stderr, "slender dflash2: 2-bit proxy head screener active (%.1f MiB proxy, K_cand=%d, 0-ULP exact Q8_0 rescore)\n",
                         (double) screen_bytes_ / 1048576.0, screen_k_);
        }
    }
    // the pack's selector codebooks as Q4_0 rows (tools/dflash2_pack.py --q4_0-selector; slender_control/drafting.py reads this text from the program to know it can use that pack)
    if (find("candidate_selector.predecessor_codebook").dtype == "q4_0")
        std::fprintf(stderr, "slender dflash2: selector codebooks: Q4_0 rows (about 174 MiB less than bf16)\n");
    return true;
}

#endif  // SLENDER_DF2_NO_BIND
void Dflash2Drafter::gemm(std::initializer_list<const char*> names, std::initializer_list<float*> outs, int ncols, cudaStream_t cs, const uint8_t* xq, const float* xd, bool prefer_tc) {
    kernels::Df2Mat mats[3];
    int n = 0, n_in = 0;
    auto o = outs.begin();
    for (const char* name : names) {
        const Tensor& t = find(name);
        mats[n] = kernels::Df2Mat{blob_ + t.off, *o++, (int) t.rows, t.dtype == "q4_0"};
        if (n == 0) n_in = (int) t.cols;
        ++n;
    }
    kernels::df2_gemm(mats, n, xq, xd, n_in, ncols, cs, prefer_tc);
}

void Dflash2Drafter::project_and_write_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd,
                                          float* kc_buf, float* vc_buf, const int32_t* pos, const float* rt,
                                          const int32_t* epoch_dev) {
    using namespace kernels;
    const size_t kv_stride = (size_t) n * (size_t) NKV_ * (size_t) HD_;
    Df2Mat mats[kDf2MaxMats];
    Df2KvRingLayer rlayers[kDf2MaxLayers];
    int n_in = 0;
    bool same_fmt = true;
    for (int l = 0; l < L_; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        const Tensor& tk = find(p + "self_attn.k_proj.weight");
        const Tensor& tv = find(p + "self_attn.v_proj.weight");
        const bool kq4 = tk.dtype == "q4_0";
        const bool vq4 = tv.dtype == "q4_0";
        if (l == 0) n_in = (int) tk.cols;
        if (kq4 != vq4 || (l > 0 && kq4 != mats[0].q4) || (int) tk.cols != n_in || (int) tv.cols != n_in) same_fmt = false;
        mats[2 * l + 0] = Df2Mat{blob_ + tk.off, kc_buf + (size_t) l * kv_stride, (int) tk.rows, kq4};
        mats[2 * l + 1] = Df2Mat{blob_ + tv.off, vc_buf + (size_t) l * kv_stride, (int) tv.rows, vq4};
        rlayers[l] = Df2KvRingLayer{f32(p + "self_attn.k_norm.weight"), kring_[l], vring_[l]};
    }
    if (same_fmt && 2 * L_ <= kDf2MaxMats && L_ <= kDf2MaxLayers) {
        df2_gemm(mats, 2 * L_, xq, xd, n_in, n, cs, /*prefer_tc=*/true);
        stamp("gemm:kp");
        df2_kv_ring_multi(kc_buf, vc_buf, rlayers, L_, pos, rt, kRing, n, NKV_, eps_, cs, tag_, epoch_dev, HD_, kv_fp16_);
        stamp("df2_kv_ring");
    } else {
        for (int l = 0; l < L_; ++l) {
            df2_gemm(&mats[2 * l], 2, xq, xd, n_in, n, cs, /*prefer_tc=*/true);
            stamp("gemm:kp");
            df2_kv_ring(kc_buf + (size_t) l * kv_stride, vc_buf + (size_t) l * kv_stride, rlayers[l].gk, pos, rt,
                        kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, l == 0 ? tag_ : nullptr, epoch_dev, HD_, kv_fp16_);
            stamp("df2_kv_ring");
        }
    }
}

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err, const int32_t* epoch_dev) {
    const int32_t* ep = epoch_dev != nullptr ? epoch_dev : (d_meta_ + 18);
    try {
        project_and_write_kv(n, cs, xq, xd, kc_, vc_, pos, rt_ctx_, ep);
        if (fork_) {
            for (int l = 0; l < L_; ++l) cudaEventRecord(ev_ctx_[l], cs);   // all layers' keys and values are in the ring
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope, const int32_t* meta_dev) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    const int32_t* md = meta_dev != nullptr ? meta_dev : d_meta_;
    try {
        const int tap_n = (int) taps_.size() * N_;
        if (rope) df2_rope_table_inv(md + 0, n, rope_inv_, rt_ctx_, cs, HD_);
        stamp("df2_rope_table");
        df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
        stamp("df2_quant_rows");
        gemm({"fc.weight"}, {fcy_}, n, cs, xqc_, xdc_, /*prefer_tc=*/true);
        stamp("gemm:fc");
        df2_rms_quant(fcy_, f32("hidden_norm.weight"), nullptr, n, N_, eps_, xqc_, xdc_, cs);
        stamp("df2_rms_quant");
        if (log_on_) {   // the ring log: these codes and scales are all the K/V of the five layers are made from (see begin_request)
            cudaMemcpyAsync(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
            cudaMemcpyAsync(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs);
        }
        if (!record_kv(n, cs, xqc_, xdc_, md + 0, err, md + 18)) return false;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    try {
        const int B = kRows;
        const int dyn_stride = 4 * (N_ / group_);
        const int dyn_half = dyn_stride / 2;
        if (rope) df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs, HD_);
        stamp("df2_rope_table");
        // Cached mask_x_ holds the B - 1 invariant mask rows gathered once on bind; each round gathers only the anchor.
        cudaMemcpyAsync(h_ + N_, mask_x_, (size_t) (B - 1) * (size_t) N_ * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        embed_(d_meta_ + 24, 1, h_, cs);
        stamp("embed_");
        df2_rms_quant(h_, f32("layers.0.input_layernorm.weight"), xn_, B, N_, eps_, xqp_, xdp_, cs);
        stamp("df2_rms_quant");
        for (int l = 0; l < L_; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            const float* base_a = f32(p + "attention_conv.base_kernel");
            const float* base_m = f32(p + "mlp_conv.base_kernel");
            const std::string akp = p + "attention_conv.kernel_projection.weight", mkp = p + "mlp_conv.kernel_projection.weight";
            const std::string qp = p + "self_attn.q_proj.weight", kp = p + "self_attn.k_proj.weight", vp = p + "self_attn.v_proj.weight";
            const std::string gp = p + "mlp.gate_proj.weight", up = p + "mlp.up_proj.weight";
            const std::string op = p + "self_attn.o_proj.weight";
            if (!skip_part("tiny")) gemm({akp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:akp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride, base_a, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("qkvo")) gemm({qp.c_str(), kp.c_str(), vp.c_str()}, {q_, k_, v_}, B, cs, xqp_, xdp_);
            stamp("gemm:qp");
            if (!skip_part("small")) df2_norm_rope_qk(q_, k_, f32(p + "self_attn.q_norm.weight"), f32(p + "self_attn.k_norm.weight"), rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs, HD_);
            stamp("df2_norm_rope_qk");
            if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
            if (!skip_part("attn")) df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18, NH_, NKV_, HD_, causal_, kv_fp16_);
            stamp("df2_attention");
            if (!skip_part("qkvo")) gemm({op.c_str()}, {o_}, B, cs, xqp_, xdp_);
            stamp("gemm:o_proj");
            if (!skip_part("small")) df2_conv_rms_quant(o_, dyn_ + dyn_half, dyn_stride, base_a + 2 * N_, h_, f32(p + "post_attention_layernorm.weight"), xn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
            if (!skip_part("tiny")) gemm({mkp.c_str()}, {dyn_}, B, cs, xqp_, xdp_);
            stamp("gemm:mkp");
            if (!skip_part("small")) df2_conv_quant(xn_, dyn_, dyn_stride, base_m, B, N_, group_, xqp_, xdp_, cs);
            stamp("df2_conv_quant");
            if (!skip_part("mlp")) gemm({gp.c_str(), up.c_str()}, {gate_, up_}, B, cs, xqp_, xdp_);
            stamp("gemm:gp");
            if (!skip_part("small")) df2_swiglu_quant(gate_, up_, B, I_, xqp_, xdp_, cs);
            stamp("df2_swiglu_quant");
            if (!skip_part("mlp")) gemm({(p + "mlp.down_proj.weight").c_str()}, {mlp_}, B, cs, xqp_, xdp_);
            stamp("gemm:mlp.down_proj");
            // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
            const std::string next_gamma = l + 1 < L_ ? "layers." + std::to_string(l + 1) + ".input_layernorm.weight" : std::string("norm.weight");
            if (!skip_part("small")) df2_conv_rms_quant(mlp_, dyn_ + dyn_half, dyn_stride, base_m + 2 * N_, h_, f32(next_gamma), l + 1 < L_ ? xn_ : fn_, B, N_, group_, eps_, xqp_, xdp_, cs);
            stamp("df2_conv_rms_quant");
        }
        // Layer L_-1's df2_conv_rms_quant already quantized all B=8 rows of fn_ into planar xqp_ / xdp_ via the exact
        // same quant_block() math as df2_quant_rows, so rows 1..ndraft_ are ready at xqp_ + N_, xdp_ + (N_ / 32).
        const uint8_t* xqp_draft = xqp_ + (size_t) N_;
        const float* xdp_draft = xdp_ + (size_t) (N_ / 32);
        const bool hs_fork = hs_fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr;   // the selector's projection beside quant, head, top-k
        if (hs_fork) {
            cudaEventRecord(ev_hs_[0], cs);
            cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
            gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs2_, xqp_draft, xdp_draft);
            cudaEventRecord(ev_hs_[1], cs2_);
        }
        native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);   // rows 1..7, the head's format
        if (!skip_part("head")) {
            const bool bp = head_bp_inplace();
            if (ext_head_) {
                if (!ext_head_fn_) throw std::runtime_error("dflash2: external head callback is not set");
                ext_head_fn_(xq_, ndraft_, kDf2TopK, topval_, toptok_, cs);
                stamp("ext_head");
            } else if (screen_ != nullptr) {
                q80_screen_topk_mapped(screen_, head_w_, xq_, N_, n_dvocab_, screen_mapped_ ? head_n_vocab_ : n_dvocab_,
                                       ndraft_, kDf2TopK, screen_k_, dvocab_, bp, screen_mapped_, screen_scr_, topval_, toptok_, cs);
                stamp("q80_screen_topk");
            } else {
                // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
                static const bool il_on = [] { const char* e = std::getenv("SLENDER_DF2_HEAD_IL"); return !(e && e[0] == '0'); }();
                if (bp) {
                    q80_bp_mmvq_inplace(head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
                } else if (il_on && native_mmvq_il_supported(head_type_, ndraft_, (int) n_dvocab_)) {
                    native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
                    native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
                } else
                    native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
                stamp("native_mmvq");
                df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs);
                stamp("df2_topk");
            }
        }
        if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
        else gemm({"candidate_selector.hidden_projection.weight"}, {hsel_}, ndraft_, cs, xqp_draft, xdp_draft);
        stamp("gemm:candidate_selector.hidden_projection");
        df2_select(hsel_, topval_, toptok_, reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.predecessor_codebook").off),
                   reinterpret_cast<const uint16_t*>(blob_ + find("candidate_selector.successor_codebook").off), rank_, ndraft_, d_meta_ + 16, out_tok_,
                   out_prob_, cs, find("candidate_selector.predecessor_codebook").dtype == "q4_0",
                   reinterpret_cast<float*>(topscratch_));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    if (exec_[n]) return true;
    if (!ensure_mask_x(err)) return false;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
    // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (SLENDER_DF2_FORK=1 / 0 overrides)
#if defined(SLENDER_USE_HIP)
    static const bool fork_default = false;
#else
    static const bool fork_default = true;
#endif
    static const bool fork_on = [] { const char* e = std::getenv("SLENDER_DF2_FORK"); return e && e[0] ? e[0] == '1' : fork_default; }();
    bool ok = true;
    if (n == 0) {
        // Block-only graph used when commit_after() already ran context ingest overlapped with the target verify window.
        kernels::df2_rope_table_inv(d_meta_ + 8, kRows, rope_inv_, rt_blk_, cs_, HD_);
        fork_ = false;
        hs_fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
        ok = record_block(cs_, err, false);
        hs_fork_ = false;
    } else {
        kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_, HD_);   // the context rows' and the block rows' tables in one launch, before the branches split
        fork_ = fork_on && prof_ == nullptr && cs2_ != nullptr;
        hs_fork_ = fork_;
        if (fork_) {
            cudaEventRecord(ev_fork_, cs_);
            cudaStreamWaitEvent(cs2_, ev_fork_, 0);
        }
        ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
        if (fork_) cudaEventRecord(ev_join_, cs2_);
        if (ok) ok = record_block(cs_, err, false);
        if (fork_) cudaStreamWaitEvent(cs_, ev_join_, 0);
        fork_ = false;
        hs_fork_ = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(exec_[n], cs_);
    cudaStreamSynchronize(cs_);
    head_bp_captured_ = head_bp_inplace();
    return true;
}

bool Dflash2Drafter::capture_context(int n, const float* taps, std::string& err) {
    if (n < 1 || n > kRows || early_cs_ == nullptr || d_meta_ctx_ == nullptr || m_meta_ctx_ == nullptr) return true;
    if (ctx_exec_[n]) return true;
    if (cudaStreamBeginCapture(early_cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "dflash2: begin context capture";
        return false;
    }
    struct Df2PdlScope {
        bool prev;
        explicit Df2PdlScope(bool on) : prev(kernels::pdl_scope()) { kernels::pdl_scope() = on; }
        ~Df2PdlScope() { kernels::pdl_scope() = prev; }
    };
    const Df2PdlScope pdl_guard(kernels::pdl_supported());
    const bool prev_fork = fork_;
    fork_ = false;
    kernels::copy_i32_from_mapped(d_meta_ctx_, m_meta_ctx_, 32, early_cs_);
    const bool ok = record_context(taps, n, early_cs_, err, true, d_meta_ctx_);
    fork_ = prev_fork;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(early_cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess || cudaGraphInstantiate(&ctx_exec_[n], graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: context capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    cudaGraphUpload(ctx_exec_[n], early_cs_);
    cudaStreamSynchronize(early_cs_);
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) {
    if (parent.blob_ == nullptr) { err = "dflash2: the parent drafter has no pack loaded"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; top_k_ = parent.top_k_; causal_ = parent.causal_; mask_token_ = parent.mask_token_;
    theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    kv_fp16_ = parent.kv_fp16_;
    blob_ = parent.blob_; blob_shared_ = true;
    return make_streams(err) && alloc(err);
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "dflash2: the parent drafter is not bound"; return false; }
    const OnDevice on_device(device_);
    embed_ = parent.embed_; mask_x_set_ = false; native_head_ = parent.native_head_; head_w_ = parent.head_w_; head_type_ = parent.head_type_;
    head_n_vocab_ = parent.head_n_vocab_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    ext_head_ = parent.ext_head_;
    ext_head_fn_ = parent.ext_head_fn_;
    ext_head_pre_launch_ = parent.ext_head_pre_launch_;
    ext_head_post_finish_ = parent.ext_head_post_finish_;
    screen_mapped_ = parent.screen_mapped_;
    head_bp_captured_ = parent.head_bp_captured_;
    ndraft_ = parent.ndraft_;
    if (!ext_head_ && parent.screen_ != nullptr) {
        const size_t scr_bytes = kernels::q80_screen_topk_scratch_bytes(n_dvocab_, kDrafts);
        if (cudaMalloc(&screen_scr_, scr_bytes) == cudaSuccess) {
            screen_ = parent.screen_;
            screen_shared_ = true;
            screen_bytes_ = parent.screen_bytes_;
            screen_k_ = parent.screen_k_;
            vram_ += scr_bytes;
        } else {
            (void) cudaGetLastError();
            screen_scr_ = nullptr;
        }
    }
    if (!ext_head_ && screen_ == nullptr) {
        if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the slot drafter's draft logits do not fit"; return false; }
        vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
    }
    bound_ = true;
    return true;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err) {
    if (src.device_ != device_ || src.L_ != L_ || src.NKV_ != NKV_ || src.HD_ != HD_ || src.N_ != N_ || src.kv_fp16_ != kv_fp16_) { err = "dflash2: the two drafters are not alike"; return false; }
    if (!src.context_wait(err) || !context_wait(err)) return false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(src.cs_) != cudaSuccess || cudaStreamSynchronize(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const size_t ring_bytes = (size_t) kRing * (size_t) NKV_ * (size_t) HD_ * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
    for (int l = 0; l < L_; ++l)
        if (cudaMemcpyAsync(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: ring copy"; return false; }
    if (cudaMemcpyAsync(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) { err = "dflash2: tag copy"; return false; }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: state copy: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    if (dpend_ == nullptr) {
        const OnDevice on_device(device_);
        if (cudaHostAlloc((void**) &dpend_, (size_t) kRing2048 * taps_.size() * (size_t) N_ * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            dpend_ = nullptr;
            err = "dflash2: the deferred-rows buffer does not fit in pinned memory";
            return nullptr;
        }
    }
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dpend_ + (size_t) (pos0 % kRing2048) * (size_t) (taps_.size() * (size_t) N_);
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    const size_t row = taps_.size() * (size_t) N_;
    int64_t from = (std::max)(dpend_lo_, upto - int64_t(2047));
    upto = (std::min)(upto, dpend_hi_);
    int64_t replayed = 0;

    // Batched catch-up: when replaying > kRows deferred rows (e.g. after a ShadowSam / lookup streak),
    // stage up to CtxBatch::kB (64) contiguous rows in 1-2 H2D transfers so context() takes the batched path.
    static const bool batch_on = [] {
        const char* e = std::getenv("SLENDER_DF2_CTX_BATCH");
        return !(e != nullptr && e[0] == '0');
    }();
    float* stage_buf = landing_;
    int chunk_cap = kRows;
    if (batch_on && (upto - from) > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        if (ctx_batch_->taps_stage == nullptr) {
            if (cudaMalloc((void**) &ctx_batch_->taps_stage, (size_t) CtxBatch::kB * row * sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                ctx_batch_->taps_stage = nullptr;
            }
        }
        if (ctx_batch_->taps_stage != nullptr) {
            stage_buf = ctx_batch_->taps_stage;
            chunk_cap = CtxBatch::kB;
        }
    }

    while (from < upto) {
        const int m = (int) (std::min)(int64_t(chunk_cap), upto - from);
        if (!context_wait(err)) return false;
        const int64_t ring_pos = from % kRing2048;
        const int first_n = (int) (std::min)(int64_t(m), int64_t(kRing2048) - ring_pos);
        if (cudaMemcpyAsync(stage_buf, dpend_ + (size_t) ring_pos * row, (size_t) first_n * row * sizeof(float), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "dflash2: the deferred rows' upload";
            return false;
        }
        if (first_n < m) {
            const int second_n = m - first_n;
            if (cudaMemcpyAsync(stage_buf + (size_t) first_n * row, dpend_, (size_t) second_n * row * sizeof(float), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                err = "dflash2: the deferred rows' upload";
                return false;
            }
        }
        if (!context(stage_buf, m, from, err)) return false;   // (waits for the stream, so the next chunk may reuse stage_buf)
        from += m;
        replayed += m;
    }
    dpend_lo_ = (std::max)(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = (std::max)(1, (std::min)(n, (int) kDrafts));
    if (n == ndraft_) return;
    std::string dummy;
    (void) early_wait_discard(dummy);
    const OnDevice on_device(device_);
    cudaDeviceSynchronize();
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : ctx_exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (prof_ != nullptr) return true;   // the profile runs without graphs
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;
    for (int i = 0; i < 8; ++i) h_meta_ctx_[i] = i;
    h_meta_ctx_[18] = epoch_;
    const int cap_n = (std::min)((int) kRows, ndraft_ + 1);
    if (overlap_on() && !blob_shared_) {
        if (!capture(0, taps, err)) return false;
        for (int n = 1; n <= cap_n; ++n)
            if (!capture_context(n, taps, err)) return false;
    } else {
        for (int n = 1; n <= cap_n; ++n)
            if (!capture(n, taps, err)) return false;
    }
    graph_taps_ = taps;
    last_blob_ = blob_;
    last_dhead_ = dhead_;
    last_screen_ = screen_;
    ms_capture = ms_since(t0);
    return true;
}

bool Dflash2Drafter::park(std::string& err) {
    if (parked_) return true;
    if (blob_shared_ || blob_ == nullptr || blob_bytes_ == 0) { err = "dflash2 park: no pack of its own"; return false; }
    if (dhead_shared_) { err = "dflash2 park: the draft head is the MTP drafter's"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (cudaDeviceSynchronize() != cudaSuccess) { err = std::string("dflash2 park: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    const bool own_head = head_is_dhead_ && dhead_ != nullptr && dhead_bytes_ > 0;
    // the host copies are made once: the weights never change after load / bind
    if (h_blob_ == nullptr) {
        if (!alloc_host_copy(blob_bytes_, &h_blob_, &h_blob_pinned_)) { err = "dflash2 park: no RAM for the pack"; return false; }
        if (cudaMemcpy(h_blob_, blob_, blob_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_host_copy(h_blob_, h_blob_pinned_); err = "dflash2 park: the pack's copy to RAM failed"; return false;
        }
    }
    if (own_head && h_dhead_ == nullptr) {
        if (!alloc_host_copy(dhead_bytes_, &h_dhead_, &h_dhead_pinned_)) { err = "dflash2 park: no RAM for the draft head"; return false; }
        if (cudaMemcpy(h_dhead_, dhead_, dhead_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_host_copy(h_dhead_, h_dhead_pinned_); err = "dflash2 park: the draft head's copy to RAM failed"; return false;
        }
    }
    cudaFree(blob_);
    blob_ = nullptr;
    if (own_head) { cudaFree(dhead_); dhead_ = nullptr; head_w_ = nullptr; }
    if (screen_ != nullptr && !screen_shared_) { cudaFree(screen_); screen_ = nullptr; }
    parked_ = true;
    ++n_parks;
    ms_park += ms_since(t0);
    return true;
}

bool Dflash2Drafter::unpark(std::string& err) {
    if (!parked_) return true;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool own_head = head_is_dhead_ && h_dhead_ != nullptr && dhead_bytes_ > 0;
    uint8_t* b = nullptr;
    uint8_t* h = nullptr;
    if (cudaMalloc((void**) &b, blob_bytes_) != cudaSuccess) {
        (void) cudaGetLastError(); err = "dflash2 unpark: the pack does not fit in VRAM again (" + std::to_string(blob_bytes_ >> 20) + " MiB)"; return false;
    }
    if (own_head && cudaMalloc((void**) &h, dhead_bytes_) != cudaSuccess) {
        (void) cudaGetLastError(); cudaFree(b); err = "dflash2 unpark: the draft head does not fit in VRAM again"; return false;
    }
    if (cudaMemcpy(b, h_blob_, blob_bytes_, cudaMemcpyHostToDevice) != cudaSuccess ||
        (own_head && cudaMemcpy(h, h_dhead_, dhead_bytes_, cudaMemcpyHostToDevice) != cudaSuccess)) {
        cudaFree(b); if (h) cudaFree(h); err = "dflash2 unpark: the copy back failed"; return false;
    }
    blob_ = b;
    if (own_head) { dhead_ = h; head_w_ = dhead_; }
    void* s_new = screen_;
    if (screen_was_on_ && !screen_shared_ && screen_bytes_ > 0 && head_w_ != nullptr) {
        if (cudaMalloc(&s_new, screen_bytes_) == cudaSuccess) {
            kernels::q80_screen_pack_mapped(head_w_, screen_mapped_ ? dvocab_ : nullptr, 0, n_dvocab_, n_dvocab_, N_,
                                            screen_mapped_ ? head_n_vocab_ : n_dvocab_, head_bp_inplace(), s_new, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(s_new); s_new = nullptr; (void) cudaGetLastError(); }
        } else {
            s_new = nullptr;
            (void) cudaGetLastError();
        }
        screen_ = s_new;
        h_screen_dirty_ = true;
        if (screen_ == nullptr && logits_ == nullptr) {
            if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "dflash2 unpark: neither 2-bit screen nor draft logits fit in VRAM";
                return false;
            }
            vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        }
    }
    // the round graphs hold the old addresses: recapture them unless the allocator gave the same places back
    const bool moved = b != last_blob_ || (own_head && h != last_dhead_) || screen_ != last_screen_;
    parked_ = false;
    if (moved && graph_taps_ != nullptr && prof_ == nullptr) {
        for (auto& e : exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        for (auto& e : ctx_exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        const float* taps = graph_taps_;
        graph_taps_ = nullptr;
        const double cap = ms_capture;
        if (!prepare(taps, err)) { err = "dflash2 unpark: recapture: " + err; return false; }
        ms_capture = cap;
        ++n_recaptures;
    }
    ms_unpark += ms_since(t0);
    return true;
}

bool Dflash2Drafter::room_lend(std::string& err) {
    if (room_lent_) return true;
    if (blob_shared_ || blob_ == nullptr || blob_bytes_ == 0) { err = "dflash2 room: no pack of its own"; return false; }
    if (parked_) { err = "dflash2 room: the drafter is parked"; return false; }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    // the drafter's last kernels read the pack: they are done before a prompt stages a byte into it
    if (cudaDeviceSynchronize() != cudaSuccess) { err = std::string("dflash2 room: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (h_blob_ == nullptr) {   // once: the weights never change after load (pinned cudaMallocHost with malloc fallback)
        if (!alloc_host_copy(blob_bytes_, &h_blob_, &h_blob_pinned_)) { err = "dflash2 room: no RAM for the pack's copy"; return false; }
        if (cudaMemcpy(h_blob_, blob_, blob_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_host_copy(h_blob_, h_blob_pinned_); err = "dflash2 room: the pack's copy to RAM failed"; return false;
        }
    }
    if (room_head_ && dhead_room_base() != nullptr && h_dhead_ == nullptr) {   // SLENDER_DF2_ROOM_HEAD: the owned draft head too, its copy once
        if (!alloc_host_copy(dhead_bytes_, &h_dhead_, &h_dhead_pinned_)) { err = "dflash2 room: no RAM for the draft head's copy"; return false; }
        if (cudaMemcpy(h_dhead_, dhead_, dhead_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            free_host_copy(h_dhead_, h_dhead_pinned_); err = "dflash2 room: the draft head's copy to RAM failed"; return false;
        }
    }
    if (room_screen_ && screen_room_base() != nullptr) {   // owned 2-bit proxy screen buffer: one-shot pinned snapshot (re-synced only if dynamic OOV updated)
        if (h_screen_ == nullptr) {
            if (!alloc_host_copy(screen_bytes_, &h_screen_, &h_screen_pinned_)) { err = "dflash2 room: no RAM for the screen's copy"; return false; }
            h_screen_dirty_ = true;
        }
        if (h_screen_dirty_) {
            if (cudaMemcpy(h_screen_, screen_, screen_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess) {
                free_host_copy(h_screen_, h_screen_pinned_);
                h_screen_dirty_ = true;
                err = "dflash2 room: the screen's copy to RAM failed";
                return false;
            }
            h_screen_dirty_ = false;
        }
    }
    room_lent_ = true;
    ++n_room_lends;
    return true;
}

bool Dflash2Drafter::room_reclaim(std::string& err) {
    if (!room_lent_) return true;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    // the same bytes to the same address: the round graphs captured with it read the weights again
    if (cudaMemcpy(blob_, h_blob_, blob_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("dflash2 room: the pack's copy back failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (room_head_ && dhead_room_base() != nullptr && h_dhead_ != nullptr &&
        cudaMemcpy(dhead_, h_dhead_, dhead_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("dflash2 room: the draft head's copy back failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (room_screen_ && screen_room_base() != nullptr && h_screen_ != nullptr &&
        cudaMemcpy(screen_, h_screen_, screen_bytes_, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("dflash2 room: the screen's copy back failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!keep_room_host_copy()) {
        // On <= 36 GiB RAM hosts, release temporary pinned backup copies after restoring VRAM so they don't sit
        // permanently pinned; the next room_lend() cleanly re-allocates if needed (SLENDER_KEEP_ROOM_HOST=1 opts out).
        (void) cudaStreamSynchronize(nullptr);
        free_host_copy(h_blob_, h_blob_pinned_);
        free_host_copy(h_dhead_, h_dhead_pinned_);
        free_host_copy(h_screen_, h_screen_pinned_);
        h_screen_dirty_ = true;
    }
    room_lent_ = false;
    ms_room_reclaim += ms_since(t0);
    return true;
}

// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them (2.9 KB a position; the K/V is 40 KB and the taps 51 KB), per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.
bool Dflash2Drafter::Lineage::logged(int64_t pos) const {
    const size_t c = (size_t) (pos / kLogChunk);
    return pos >= 0 && c < chunks.size() && chunks[c] && chunks[c]->ok[(size_t) (pos % kLogChunk)] != 0;
}

uint64_t Dflash2Drafter::Lineage::bytes() const {
    uint64_t b = (uint64_t) hist.capacity() * 4;
    for (const auto& c : chunks)
        if (c) b += c->q.size() + c->d.size() * 4 + c->ok.size();
    return b;
}

Dflash2Drafter::LogChunk& Dflash2Drafter::Lineage::writable(size_t chunk, int n_embd) {
    if (chunks.size() <= chunk) chunks.resize(chunk + 1);
    if (!chunks[chunk]) {
        auto c = std::make_shared<LogChunk>();
        c->q.assign((size_t) kLogChunk * (size_t) n_embd, 0);
        c->d.assign((size_t) kLogChunk * (size_t) (n_embd / 32), 0.0f);
        c->ok.assign((size_t) kLogChunk, 0);
        chunks[chunk] = std::move(c);
    } else if (chunks[chunk].use_count() > 1) {
        chunks[chunk] = std::make_shared<LogChunk>(*chunks[chunk]);   // copy on write: a stashed copy keeps the old rows
    }
    return *chunks[chunk];
}

void Dflash2Drafter::Lineage::truncate(int64_t keep) {
    keep = std::max<int64_t>(0, keep);
    const size_t c0 = (size_t) (keep / kLogChunk);
    for (size_t c = c0 + 1; c < chunks.size(); ++c) chunks[c].reset();
    if (chunks.size() > c0 + 1) chunks.resize(c0 + 1);
    if (c0 < chunks.size() && chunks[c0]) {
        if (keep % kLogChunk == 0) {
            chunks[c0].reset();
        } else {
            if (chunks[c0].use_count() > 1) chunks[c0] = std::make_shared<LogChunk>(*chunks[c0]);
            LogChunk& ch = *chunks[c0];
            for (int i = (int) (keep % kLogChunk); i < kLogChunk; ++i) ch.ok[(size_t) i] = 0;
        }
    }
}

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const {
    uint64_t b = 0;
    for (const Lineage& l : stash_) b += l.bytes();
    return b;
}

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    const char* off = slender::env_get("DF2_RING_LOG");
    if (off && off[0] == '0') { log_on_ = false; return; }
    if (const char* e = std::getenv("SLENDER_DF2_LOG_MIB"); e && e[0]) {
        stash_budget_ = (uint64_t) (std::max)(0, std::atoi(e)) << 20;
    } else {
        const uint64_t ram = slender::platform::total_physical_memory();
        if (ram > 0 && ram <= (36ull << 30)) stash_budget_ = 64ull << 20;
    }
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, (size_t) kRows * N_, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, (size_t) kRows * (N_ / 32) * 4, cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "slender dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    std::string dummy;
    (void) early_wait_discard(dummy);
    clear_deferred();
    have_ctx_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    ++epoch_;
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    stash_.push_back(std::move(l));
    ++ring_stats.stash_stores;
    uint64_t total = ring_stash_bytes();
    while (!stash_.empty() && total > stash_budget_) {
        total -= std::min(total, stash_.front().bytes());
        stash_.pop_front();
        ++ring_stats.stash_evictions;
    }
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_) return;
    pend_pos0_ = pos0;
    pend_n_ = n;
    for (int i = 0; i < n; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + i);
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0) return;
    const size_t n_q = (size_t) N_;
    const size_t n_d = (size_t) (N_ / 32);
    for (int i = 0; i < pend_n_; ++i) {
        const int64_t pos = pend_pos0_ + i;
        LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
        const size_t r = (size_t) (pos % kLogChunk);
        std::memcpy(&ch.q[r * n_q], h_logq_ + (size_t) i * n_q, n_q);
        std::memcpy(&ch.d[r * n_d], h_logd_ + (size_t) i * n_d, n_d * sizeof(float));
        ch.ok[r] = 1;
    }
    pend_pos0_ = -1;
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    *rebuilt = 0;
    *missing = 0;
    std::vector<int32_t> pos;
    for (int64_t p = lo; p < hi; ++p) {
        if (slot_pos_[(size_t) (p % kRing)] == (((int64_t) epoch_ << 32) | p)) continue;   // the ring already holds this row
        if (cur_.logged(p)) pos.push_back((int32_t) p);
        else {
            if (++*missing <= 8 && std::getenv("SLENDER_DF2_RING_STATS") != nullptr) std::fprintf(stderr, "slender dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    const size_t n_q = (size_t) N_;
    const size_t n_d = (size_t) (N_ / 32);
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * n_q) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * n_d * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess) {
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        (void) cudaMemsetAsync(rb_q_, 0, (cap + kRows) * n_q, cs_);
        (void) cudaMemsetAsync(rb_d_, 0, (cap + kRows) * n_d * sizeof(float), cs_);
        rb_bytes_ = (cap + kRows) * (n_q + n_d * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    std::vector<int8_t> q(rows * n_q);
    std::vector<float> d(rows * n_d);
    for (size_t i = 0; i < rows; ++i) {
        const int64_t p = pos[i];
        const LogChunk& ch = *cur_.chunks[(size_t) (p / kLogChunk)];
        const size_t r = (size_t) (p % kLogChunk);
        std::memcpy(&q[i * n_q], &ch.q[r * n_q], n_q);
        std::memcpy(&d[i * n_d], &ch.d[r * n_d], n_d * sizeof(float));
    }
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    cudaMemcpyAsync(rb_q_, q.data(), q.size(), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_d_, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice, cs_);
    cudaMemcpyAsync(rb_pos_, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    // (the host vectors die with this scope: wait for the copies)
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    static const bool batch_on = [] {
        const char* e = std::getenv("SLENDER_DF2_CTX_BATCH");
        return !(e != nullptr && e[0] == '0');
    }();
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    if (batch_on && rows > (size_t) kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr size_t B = (size_t) CtxBatch::kB;
        try {
            for (size_t r0 = 0; r0 < rows; r0 += B) {
                const int m = (int) (std::min)(B, rows - r0);
                const uint8_t* xq_r = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * n_q;
                const float* xd_r = rb_d_ + r0 * n_d;
                const int32_t* pos_r = rb_pos_ + r0;
                kernels::df2_rope_table_inv(pos_r, m, rope_inv_, cb->rt, cs_, HD_);
                project_and_write_kv(m, cs_, xq_r, xd_r, cb->kc, cb->vc, pos_r, cb->rt, d_meta_ + 18);
            }
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    } else {
        for (size_t r0 = 0; ok && r0 < rows; r0 += kRows) {
            const int m = (int) (std::min)((size_t) kRows, rows - r0);
            try { kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, rt_ctx_, cs_, HD_); } catch (const std::exception& e) { err = e.what(); ok = false; break; }
            ok = record_kv(m, cs_, reinterpret_cast<const uint8_t*>(rb_q_) + r0 * n_q, rb_d_ + r0 * n_d, rb_pos_ + r0, err);
        }
    }
    fork_ = was_fork;
    if (!ok) return false;
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = ((int64_t) epoch_ << 32) | p;
    *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold) {
    resume = std::max<int64_t>(0, std::min(resume, n));
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    std::string err;
    (void) context_wait(err);
    const Clock::time_point t0 = Clock::now();
    auto lcp_of = [&](const std::vector<int32_t>& h) {
        int64_t l = 0;
        const int64_t lim = std::min<int64_t>((int64_t) h.size(), resume);
        while (l < lim && h[(size_t) l] == ids[l]) ++l;
        return l;
    };
    if (!log_on_) {   // the pre-log rule: a history that does not cover the resumed prefix (or a fresh resume==0 request) starts the ring over
        const int64_t lcp = lcp_of(cur_.hist);
        const bool stale = ring_hi_ > lcp && (lcp < resume || resume == 0);
        if (stale) { ++epoch_; ring_hi_ = 0; }
        if (cold) *cold = stale;
        cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = lcp_of(cur_.hist) >= resume;
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (lcp_of(stash_[i].hist) < resume) continue;
            Lineage got = std::move(stash_[i]);
            stash_.erase(stash_.begin() + (std::ptrdiff_t) i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if ((int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume); }
    if (resume == 0 && ring_hi_ > 0) invalidate_ring();
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        if (!rebuild(lo, hi, &rebuilt, &missing, err)) {
            std::fprintf(stderr, "slender dflash2: %s: the ring starts over for this request\n", err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    static const bool verbose = std::getenv("SLENDER_DF2_RING_STATS") != nullptr;
    if (verbose)
        std::fprintf(stderr, "slender dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0) return;
    if (screen_mapped_ && n_dvocab_cap_ > 0 && toks != nullptr && n > 0)
        note_context_tokens(toks, (int) (std::min)(n, int64_t(0x7fffffff)));
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (room_lent_) { err = "dflash2: context() while the pack is lent as the prompt room"; return false; }
    // Fast path: if commit_after() already ingested these exact rows during the verify window, simply wait
    // on its event and flush the accepted prefix to the ring log without re-running context projections.
    if (early_pending_ && early_taps_ == taps && early_pos0_ == pos0 &&
        n >= 1 && n <= early_n_ && early_epoch_ == epoch_) {
        if (!wait_ctx_only(err)) return false;
        early_pending_ = false;
        const OnDevice on_device(device_);
        if (ev_early_done_ != nullptr && cudaEventSynchronize(ev_early_done_) != cudaSuccess) {
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int i = (int) n; i < early_n_; ++i)
            slot_pos_[(size_t) ((pos0 + i) % kRing)] = -1;
        log_stage(pos0, (int) n);
        log_flush();
        have_ctx_ = (std::max)(have_ctx_, pos0 + n);
        ring_hi_ = (std::max)(ring_hi_, pos0 + n);
        return true;
    }
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    static const bool batch_on = [] {
        const char* e = std::getenv("SLENDER_DF2_CTX_BATCH");
        return !(e != nullptr && e[0] == '0');
    }();
    if (batch_on && n > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = ctx_batch_;
        constexpr int B = CtxBatch::kB;
        const size_t n_q = (size_t) N_;
        const size_t n_d = (size_t) (N_ / 32);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (cudaEventSynchronize(cb->ev[s]) != cudaSuccess) {
                err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (log_on_) {
                for (int i = 0; i < slot_cnt[s]; ++i) {
                    const int64_t pos = slot_p0[s] + i;
                    LogChunk& ch = cur_.writable((size_t) (pos / kLogChunk), N_);
                    const size_t r = (size_t) (pos % kLogChunk);
                    std::memcpy(&ch.q[r * n_q], cb->h_logq[s] + (size_t) i * n_q, n_q);
                    std::memcpy(&ch.d[r * n_d], cb->h_logd[s] + (size_t) i * n_d, n_d * sizeof(float));
                    ch.ok[r] = 1;
                }
            }
            return true;
        };

        try {
            int b_idx = 0;
            for (int64_t r0 = 0; r0 < n; r0 += B, ++b_idx) {
                const int m = (int) (std::min)(int64_t(B), n - r0);
                const bool need_kv = (r0 + m) > (n - kRing);
                if (!log_on_ && !need_kv) continue;
                const int s = b_idx & 1;
                if (log_on_ && !flush_slot(s)) return false;

                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0), m, cs_);
                kernels::df2_quant_rows(taps + (size_t) r0 * (size_t) tap_n, tap_n, m, cb->xqc, cb->xdc, cs_);
                gemm({"fc.weight"}, {cb->fcy}, m, cs_, cb->xqc, cb->xdc, /*prefer_tc=*/true);
                kernels::df2_rms_quant(cb->fcy, f32("hidden_norm.weight"), nullptr, m, N_, eps_, cb->xqc, cb->xdc, cs_);
                if (log_on_) {
                    cudaMemcpyAsync(cb->h_logq[s], cb->xqc, (size_t) m * n_q, cudaMemcpyDeviceToHost, cs_);
                    cudaMemcpyAsync(cb->h_logd[s], cb->xdc, (size_t) m * n_d * sizeof(float), cudaMemcpyDeviceToHost, cs_);
                    cudaEventRecord(cb->ev[s], cs_);
                    slot_pend[s] = true;
                    slot_p0[s] = pos0 + r0;
                    slot_cnt[s] = m;
                }
                if (need_kv) {
                    kernels::df2_rope_table_inv(cb->pos, m, rope_inv_, cb->rt, cs_, HD_);
                    project_and_write_kv(m, cs_, cb->xqc, cb->xdc, cb->kc, cb->vc, cb->pos, cb->rt, d_meta_ + 18);
                    for (int i = 0; i < m; ++i)
                        slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = ((int64_t) epoch_ << 32) | (pos0 + r0 + i);
                }
            }
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (log_on_ && (!flush_slot(0) || !flush_slot(1))) return false;
        have_ctx_ = (std::max)(have_ctx_, pos0 + n);
        ring_hi_ = (std::max)(ring_hi_, pos0 + n);
        return true;
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        h_meta_[18] = epoch_;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1 || n > kRows) { err = "dflash2: context_async rows out of range"; return false; }
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    h_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, cs_, err)) return false;
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::overlap_on() {
#if defined(SLENDER_USE_HIP) || defined(SLENDER_HIP_GFX906) || defined(SLENDER_GPU_METAL) || !defined(CUDART_VERSION) || CUDART_VERSION < 11010
    return false;
#else
    static const bool on = [] {
        const char* e = slender::env_get("DF2_OVERLAP");
        if (e == nullptr) return true;
        return !(e[0] == '0' || e[0] == 'f' || e[0] == 'F' || !slender::env_truthy(e));
    }();
    return on;
#endif
}

bool Dflash2Drafter::wait_ctx_only(std::string& err) {
    if (!ctx_pending_) return true;
    ctx_pending_ = false;
    const OnDevice on_device(device_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    log_flush();
    return true;
}

bool Dflash2Drafter::early_wait_discard(std::string& err) {
    if (!early_pending_) return true;
    early_pending_ = false;
    const OnDevice on_device(device_);
    if (ev_early_done_ != nullptr && cudaEventSynchronize(ev_early_done_) != cudaSuccess) {
        err = std::string("dflash2: early commit sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int i = 0; i < early_n_; ++i)
        slot_pos_[(size_t) ((early_pos0_ + i) % kRing)] = -1;
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!wait_ctx_only(err)) return false;
    return early_wait_discard(err);
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, const float* taps, int n, int64_t pos0, std::string& err) {
    err.clear();
    if (!overlap_on() || !bound_ || blob_shared_ || room_lent_ || parked_ || prof_ != nullptr) return false;
    if (after == nullptr || taps == nullptr || n < 1 || n > kRows) return false;
    if (graph_taps_ != taps || ctx_exec_[n] == nullptr || exec_[0] == nullptr) return false;
    if (head_bp_captured_ != head_bp_inplace()) return false;
    if (early_cs_ == nullptr || ev_early_done_ == nullptr || h_meta_ctx_ == nullptr) return false;
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    for (int i = 0; i < 8; ++i) h_meta_ctx_[i] = (int32_t) (pos0 + (std::min)(i, n - 1));
    h_meta_ctx_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaStreamWaitEvent(early_cs_, after, 0) != cudaSuccess) {
        err = std::string("dflash2: commit_after wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaGraphLaunch(ctx_exec_[n], early_cs_) != cudaSuccess) {
        err = std::string("dflash2: commit_after launch: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaEventRecord(ev_early_done_, early_cs_) != cudaSuccess) {
        err = std::string("dflash2: commit_after event: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(early_cs_);
    early_pending_ = true;
    early_taps_ = taps;
    early_n_ = n;
    early_pos0_ = pos0;
    early_epoch_ = epoch_;
    return true;
}

bool Dflash2Drafter::update_slots(Dflash2Drafter* const* slots, const float* const* taps_dev, const int64_t* n, const int64_t* pos0, int count, std::string& err) {
    if (count <= 0) return true;
    std::vector<int64_t> done((size_t) count, 0);
    for (;;) {
        bool any = false;
        for (int i = 0; i < count; ++i) {
            Dflash2Drafter* s = slots[i];
            if (s == nullptr || done[(size_t) i] >= n[i]) continue;
            if (s->room_lent_) { err = "dflash2: update_slots() while the pack is lent as the prompt room"; return false; }
            const int64_t rem = n[i] - done[(size_t) i];
            const int m = (int) std::min<int64_t>(kRows, rem);
            const size_t tap_n = s->taps_.size() * (size_t) s->N_;
            if (!s->context_async(taps_dev[i] + (size_t) done[(size_t) i] * tap_n, m, pos0[i] + done[(size_t) i], err)) return false;
            done[(size_t) i] += m;
            any = true;
        }
        if (!any) break;
        for (int i = 0; i < count; ++i) {
            if (slots[i] != nullptr && !slots[i]->context_wait(err)) return false;
        }
    }
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (room_lent_) { err = "dflash2: draft() while the pack is lent as the prompt room"; return false; }
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    if (!wait_ctx_only(err)) return false;
    const bool use_early = early_pending_ && early_taps_ == taps && early_pos0_ == pos0 &&
                           early_n_ >= n_new && early_epoch_ == epoch_ && prof_ == nullptr &&
                           exec_[0] != nullptr && head_bp_captured_ == head_bp_inplace();
    if (!use_early && !early_wait_discard(err)) return false;
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    if (graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    // If NativeHead::enable_bitplane_inplace() ran AFTER prepare(), recapture exec_[] so Stage-2 / fallback head
    // reads the 4+2+2 bit-plane layout instead of raw Q8_0.
    if (graph_taps_ != nullptr && prof_ == nullptr && head_bp_captured_ != head_bp_inplace()) {
        for (auto& e : exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        for (auto& e : ctx_exec_)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
        const float* prev_taps = graph_taps_;
        graph_taps_ = nullptr;
        const double cap = ms_capture;
        if (!prepare(prev_taps, err)) return false;
        ms_capture = cap;
        ++n_recaptures;
    }
    if (!prof_ && !exec_[use_early ? 0 : n_new]) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(use_early ? 0 : n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    if (screen_mapped_ && n_dvocab_cap_ > 0) note_context_tokens(&anchor, 1);
    if (!dyn_pending_.empty()) flush_dynamic_vocab(cs_);
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + (std::min)(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[18] = epoch_;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (use_early) {
        early_pending_ = false;
        for (int i = n_new; i < early_n_; ++i)
            slot_pos_[(size_t) ((pos0 + i) % kRing)] = -1;
    }
    log_stage(pos0, n_new);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (use_early) {
        if (cudaStreamWaitEvent(cs_, ev_early_done_, 0) != cudaSuccess) {
            err = std::string("dflash2 draft: wait early commit: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (ext_head_ && ext_head_pre_launch_) ext_head_pre_launch_();
    if (prof_) {   // the same round without its graph, an event after every stage
        if (!ensure_mask_x(err)) return false;
        cudaStreamSynchronize(cs_);
        for (cudaEvent_t e : prof_->ev) cudaEventDestroy(e);   // the stamps of context() calls are not a round
        prof_->ev.clear();
        prof_->name.clear();
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        stamp("start");
        if (!record_context(taps, n_new, cs_, err) || !record_block(cs_, err)) return false;
        prof_collect();
    } else
    if (cudaGraphLaunch(exec_[use_early ? 0 : n_new], cs_) != cudaSuccess) { err = std::string("dflash2 draft: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    (void) cudaStreamQuery(cs_);
    launch_t0_ = t0;
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    launched_ = false;
    const OnDevice on_device(device_);
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    // Low-latency user-space spin (up to ~400 us) before blocking cudaStreamSynchronize:
    // avoids WDDM/OS wakeup jitter (~15-40 us/round) when the ~1 ms DFlash2 draft graph is
    // already done or finishes within microseconds of verify completion.
    {
        cudaError_t qrc = cudaStreamQuery(cs_);
        if (qrc == cudaErrorNotReady) {
            const auto spin_end = Clock::now() + std::chrono::microseconds(400);
            while (qrc == cudaErrorNotReady && Clock::now() < spin_end) {
                slender_cpu_pause();
                qrc = cudaStreamQuery(cs_);
            }
        }
        if (qrc == cudaErrorNotReady) qrc = cudaStreamSynchronize(cs_);
        if (qrc != cudaSuccess) {
            err = std::string("dflash2 draft: ") + cudaGetErrorString(qrc);
            return false;
        }
    }
    if (ext_head_ && ext_head_post_finish_) ext_head_post_finish_();
    log_flush();
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * (size_t) NKV_ * (size_t) HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "dflash2: debug ring sync"; return false; }
    if (kv_fp16_) {
        std::vector<uint16_t> tmp(per);
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(tmp.data(), kring_[l], per * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
            float* dst_k = kv.data() + ((size_t) l * 2) * per;
            for (size_t i = 0; i < per; ++i) dst_k[i] = bf16_to_f32(tmp[i]);
            if (cudaMemcpy(tmp.data(), vring_[l], per * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
            float* dst_v = kv.data() + ((size_t) l * 2 + 1) * per;
            for (size_t i = 0; i < per; ++i) dst_v[i] = bf16_to_f32(tmp[i]);
        }
    } else {
        for (int l = 0; l < L_; ++l) {
            if (cudaMemcpy(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug ring copy"; return false; }
        }
    }
    if (cudaMemcpy(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug tag copy"; return false; }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    rows.resize((size_t) kRows * (size_t) N_);
    if (cudaMemcpy(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}

}  // namespace slender::core

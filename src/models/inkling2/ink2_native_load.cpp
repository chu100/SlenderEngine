// src/models/inkling2/ink2_native_load.cpp - a native NVFP4 safetensors checkpoint of Inkling 2 Mini.
//
// Provides two interfaces over the exact same conversion rules:
//   * `NativeSource`: streaming, zero-duplication source for the GPU path. Keeps only the metadata + read-only
//     safetensors mmap (< 2 MiB RAM) and converts each dense tensor / expert layer directly into its final destination
//     (VRAM staging buffer or pinned host arena), dropping consumed file pages so peak RSS stays minimal.
//   * `open()`: legacy full in-memory synthetic `GgufModel` for CPU/replay oracle paths.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "slender/artifact/gguf_reader.hpp"
#include "slender/artifact/native_ckpt.hpp"
#include "models/inkling2/ink2_native_load_api.hpp"
#include "models/inkling2/ink2_nvfp4.hpp"

namespace slender::inkling2native {
namespace {

using namespace slender::ink2nvfp4;

constexpr int kPhys = slender::kNativeInkPhys;
constexpr int64_t kEmb = 2304;
constexpr int64_t kNFF = 1152;
constexpr int64_t kExperts = 128;
constexpr int64_t kVocabPadded = 201024;
constexpr int64_t kVocabUnpadded = 200058;

/// Run `fn(i0, i1)` for contiguous slices `[i0, i1)` covering `[0, n)` across up to 16 worker threads.
template <class Fn>
void parallel_for_range(int64_t n, Fn&& fn) {
    unsigned nt = std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    if (n < 4 || nt == 1) {
        fn(0, n);
        return;
    }
    if ((int64_t) nt > n) nt = (unsigned) n;
    std::vector<std::thread> threads;
    threads.reserve(nt);
    std::mutex exc_mu;
    std::exception_ptr first_exc;
    for (unsigned t = 0; t < nt; ++t) {
        const int64_t i0 = (n * t) / nt;
        const int64_t i1 = (n * (t + 1)) / nt;
        threads.emplace_back([&, i0, i1]() {
            try {
                fn(i0, i1);
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mu);
                if (!first_exc) first_exc = std::current_exception();
            }
        });
    }
    for (auto& th : threads) th.join();
    if (first_exc) std::rethrow_exception(first_exc);
}

/// Run `fn(i)` for `i in [0, n)` across up to 16 worker threads.
template <class Fn>
void parallel_for(int64_t n, Fn&& fn) {
    parallel_for_range(n, [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) fn(i);
    });
}

/// One BF16 value at flat index `at` of a little-endian tensor.
inline float bf16_at(const uint16_t* src, int64_t at) {
    const uint32_t u = (uint32_t) src[(size_t) at] << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// f32 -> f16, round to nearest even (the conversion `float_to_half`/`_cvtss_sh` does).
uint16_t f32_to_f16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t) ((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);   // overflow or inf: the pack's scales never reach it
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1))) ++q;
        return (uint16_t) (sign | q);
    }
    uint32_t q = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1))) {
        ++q;
        if (q == 0x400u) {
            q = 0;
            ++e;
            if (e >= 31) return (uint16_t) (sign | 0x7C00u);
        }
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | q);
}

/// One 32-value block of GGML Q8_0, through ggml's own reference rule.
void q8_0_block(const float* x, uint8_t* out) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
    const float d = amax / 127.0f;
    const float inv = d > 0.f ? 1.0f / d : 0.0f;
    const uint16_t dh = f32_to_f16(d);
    out[0] = (uint8_t) (dh & 0xFF);
    out[1] = (uint8_t) (dh >> 8);
    for (int i = 0; i < 32; ++i) {
        const float q = x[i] * inv;
        const float a = std::floor(std::fabs(q) + 0.5f);
        const int v = (int) (q < 0.f ? -a : a);
        out[2 + i] = (uint8_t) (int8_t) (v < -128 ? -128 : (v > 127 ? 127 : v));
    }
}

void drop_tensor_pages(const slender::CkTensor& t) {
    if (!t.data || t.ne0 <= 0 || t.rows <= 0) return;
    const size_t bytes = (size_t) t.ne0 * (size_t) t.rows * (size_t) t.itemsize();
    NativeSource::drop_pages(t.data, bytes);
}

void meta_num(std::map<std::string, slender::MetaValue>& m, const char* key, double v, bool f32) {
    slender::MetaValue mv;
    if (f32) {
        mv.type = slender::MetaType::F32;
        mv.f = v;
    } else {
        mv.type = slender::MetaType::U32;
        mv.u = (uint64_t) (int64_t) v;
    }
    m[key] = mv;
}

void meta_str(std::map<std::string, slender::MetaValue>& m, const char* key, const std::string& s) {
    slender::MetaValue mv;
    mv.type = slender::MetaType::STRING;
    mv.s = s;
    m[key] = mv;
}

enum class DescKind : uint8_t {
    VocabTable = 0,
    Projection,
    F32,
    ConvStatic,
    ExpertWeight,
    ExpertScale,
};

struct TensorDesc {
    DescKind kind = DescKind::F32;
    slender::TensorInfo info;
    size_t bytes = 0;
    std::string ckpt_name;
    int64_t vocab = 0;
    int phys = -1;
    bool q8 = false;
    bool plus_one = false;
    bool expect_full_layout = false;
    bool is_down = false;
};

}  // namespace

struct NativeSource::Impl {
    std::string dir;
    bool dense_bf16 = false;
    std::unique_ptr<slender::NativeCheckpoint> ck;
    std::map<std::string, slender::MetaValue> meta;
    std::vector<slender::TensorInfo> tensors;
    std::vector<TensorDesc> descs;
    std::unordered_map<std::string, size_t> index_by_name;
    std::string mx_layers;

    // Cached per-layer global scales (computed once per MXFP8 or NVFP4 layer; 24 KiB total).
    mutable std::mutex scale_mu;
    mutable std::vector<bool> scales_ready;
    mutable std::vector<std::vector<float>> s_gu;
    mutable std::vector<std::vector<float>> s_dn;

    bool ensure_expert_scales(int phys, std::string& err) const {
        if (phys < 0 || phys >= kPhys) {
            err = "native: layer index out of range: " + std::to_string(phys);
            return false;
        }
        std::lock_guard<std::mutex> lk(scale_mu);
        if (scales_ready[(size_t) phys]) return true;
        const std::string& kind = ck->expert_kind(phys);
        if (kind == "nvfp4") {
            std::string why;
            std::vector<float> sg, sd;
            if (!ck->expert_scales(phys, sg, sd, why)) {
                err = "native: " + why;
                return false;
            }
            s_gu[(size_t) phys] = std::move(sg);
            s_dn[(size_t) phys] = std::move(sd);
            scales_ready[(size_t) phys] = true;
            return true;
        }
        if (kind == "mxfp8") {
            const std::string p = "model.llm.layers." + std::to_string(phys) + ".mlp.experts.";
            slender::CkTensor w13, s13, w2, s2;
            if (!ck->find_ckpt(p + "w13_weight", w13) || !ck->find_ckpt(p + "w13_weight_scale", s13) ||
                !ck->find_ckpt(p + "w2_weight", w2) || !ck->find_ckpt(p + "w2_weight_scale", s2)) {
                err = "native: layer " + std::to_string(phys) + " has no MXFP8 expert tensors";
                return false;
            }
            if (w13.dtype != slender::StDtype::F8_E4M3 || w2.dtype != slender::StDtype::F8_E4M3 ||
                s13.dtype != slender::StDtype::U8 || s2.dtype != slender::StDtype::U8) {
                err = "native: layer " + std::to_string(phys) + "'s MXFP8 tensors are not E4M3/U8";
                return false;
            }
            const int64_t c13_row = kEmb, s13_row = kEmb / 32;
            const int64_t c2_row = kNFF, s2_row = kNFF / 32;
            std::vector<float> sg((size_t) kExperts, 1.0f);
            std::vector<float> sd((size_t) kExperts, 1.0f);
            parallel_for(kExperts, [&](int64_t e) {
                const uint8_t* c13 = w13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) c13_row;
                const uint8_t* q13 = s13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) s13_row;
                const uint8_t* c2 = w2.data + (size_t) e * (size_t) kEmb * (size_t) c2_row;
                const uint8_t* q2 = s2.data + (size_t) e * (size_t) kEmb * (size_t) s2_row;
                sg[(size_t) e] = mxfp8_matrix_global_scale(c13, q13, 2 * kNFF, (int) kEmb);
                sd[(size_t) e] = mxfp8_matrix_global_scale(c2, q2, kEmb, (int) kNFF);
            });
            drop_tensor_pages(w13);
            drop_tensor_pages(s13);
            drop_tensor_pages(w2);
            drop_tensor_pages(s2);
            s_gu[(size_t) phys] = std::move(sg);
            s_dn[(size_t) phys] = std::move(sd);
            scales_ready[(size_t) phys] = true;
            return true;
        }
        err = "native: layer " + std::to_string(phys) + " has no expert scheme in hf_quant_config";
        return false;
    }

    bool convert_desc(const TensorDesc& d, void* dst, size_t dst_bytes, std::string& err) const {
        if (!dst) {
            err = "native: null destination buffer for " + d.info.name;
            return false;
        }
        if (dst_bytes < d.bytes) {
            err = "native: destination buffer too small for " + d.info.name;
            return false;
        }
        uint8_t* out_u8 = static_cast<uint8_t*>(dst);
        switch (d.kind) {
        case DescKind::Projection: {
            slender::CkTensor t;
            if (!ck->find_ckpt(d.ckpt_name, t)) {
                err = "native: the checkpoint has no " + d.ckpt_name;
                return false;
            }
            const int64_t n_in = t.ne0, n_out = t.rows;
            if (d.q8) {
                const size_t rb = (size_t) n_in / 32 * 34;
                const uint16_t* src = (const uint16_t*) t.data;
                parallel_for_range(n_out, [&](int64_t r0, int64_t r1) {
                    std::vector<float> row((size_t) n_in);
                    for (int64_t r = r0; r < r1; ++r) {
                        for (int64_t i = 0; i < n_in; ++i) {
                            const uint32_t u = (uint32_t) src[(size_t) (r * n_in + i)] << 16;
                            std::memcpy(&row[(size_t) i], &u, 4);
                        }
                        uint8_t* o = out_u8 + (size_t) r * rb;
                        for (int64_t k = 0; k < n_in; k += 32) q8_0_block(row.data() + k, o + (size_t) k / 32 * 34);
                    }
                });
            } else {
                std::memcpy(out_u8, t.data, d.bytes);
            }
            drop_tensor_pages(t);
            return true;
        }
        case DescKind::VocabTable: {
            slender::CkTensor t;
            if (!ck->find_ckpt(d.ckpt_name, t)) {
                err = "native: the checkpoint has no " + d.ckpt_name;
                return false;
            }
            const int64_t n_in = t.ne0;
            if (d.q8) {
                const size_t rb = (size_t) n_in / 32 * 34;
                const uint16_t* src = (const uint16_t*) t.data;
                parallel_for_range(d.vocab, [&](int64_t r0, int64_t r1) {
                    std::vector<float> row((size_t) n_in);
                    for (int64_t r = r0; r < r1; ++r) {
                        for (int64_t i = 0; i < n_in; ++i) {
                            const uint32_t u = (uint32_t) src[(size_t) (r * n_in + i)] << 16;
                            std::memcpy(&row[(size_t) i], &u, 4);
                        }
                        uint8_t* o = out_u8 + (size_t) r * rb;
                        for (int64_t k = 0; k < n_in; k += 32) q8_0_block(row.data() + k, o + (size_t) k / 32 * 34);
                    }
                });
            } else {
                std::memcpy(out_u8, t.data, d.bytes);
            }
            drop_tensor_pages(t);
            return true;
        }
        case DescKind::F32: {
            slender::CkTensor t;
            if (!ck->find_ckpt(d.ckpt_name, t)) {
                err = "native: the checkpoint has no " + d.ckpt_name;
                return false;
            }
            const int64_t n = t.ne0 * t.rows;
            float* out = reinterpret_cast<float*>(out_u8);
            std::vector<float> src((size_t) n);
            if (t.dtype == slender::StDtype::F32) {
                std::memcpy(src.data(), t.data, (size_t) n * 4);
            } else {
                const uint16_t* s = (const uint16_t*) t.data;
                for (int64_t i = 0; i < n; ++i) {
                    const uint32_t u = (uint32_t) s[i] << 16;
                    std::memcpy(&src[(size_t) i], &u, 4);
                }
            }
            const int64_t dst_ne0 = (int64_t) d.info.shape[0];
            int64_t dst_rows = 1;
            for (size_t i = 1; i < d.info.shape.size(); ++i) dst_rows *= (int64_t) d.info.shape[i];
            if (d.info.shape.size() == 1) dst_rows = 1;
            if (t.ne0 == dst_ne0 && t.rows == dst_rows) {
                std::memcpy(out, src.data(), (size_t) n * 4);
            } else if (t.ndim == 2 && t.rows == dst_ne0 && t.ne0 == dst_rows) {
                for (int64_t r = 0; r < dst_rows; ++r)
                    for (int64_t c = 0; c < dst_ne0; ++c)
                        out[(size_t) (r * dst_ne0 + c)] = src[(size_t) (c * t.ne0 + r)];
            } else {
                err = "native: " + d.ckpt_name + " shape mismatch";
                return false;
            }
            if (d.plus_one) {
                for (int64_t i = 0; i < n; ++i) out[i] += 1.0f;
            }
            drop_tensor_pages(t);
            return true;
        }
        case DescKind::ConvStatic: {
            slender::CkTensor t;
            if (!ck->find_ckpt(d.ckpt_name, t)) {
                err = "native: the checkpoint has no " + d.ckpt_name + " (static conv)";
                return false;
            }
            const int64_t k = 4;
            float* out = reinterpret_cast<float*>(out_u8);
            const uint16_t* src = (const uint16_t*) t.data;
            if (t.ndim == 3) {
                const int64_t nch = t.rows;
                for (int64_t ch = 0; ch < nch; ++ch)
                    for (int64_t j = 0; j < k; ++j) out[(size_t) (ch * k + j)] = bf16_at(src, ch * k + j);
            } else {
                const bool tap_is_rows = t.rows == k;
                const int64_t c = tap_is_rows ? t.ne0 : t.rows;
                for (int64_t j = 0; j < k; ++j) {
                    const int64_t dst_tap = d.expect_full_layout ? (k - 1 - j) : j;
                    for (int64_t ch = 0; ch < c; ++ch)
                        out[(size_t) (ch * k + dst_tap)] =
                            tap_is_rows ? bf16_at(src, j * t.ne0 + ch) : bf16_at(src, ch * t.ne0 + j);
                }
            }
            drop_tensor_pages(t);
            return true;
        }
        case DescKind::ExpertScale: {
            if (!ensure_expert_scales(d.phys, err)) return false;
            const std::vector<float>& sv = d.is_down ? s_dn[(size_t) d.phys] : s_gu[(size_t) d.phys];
            std::memcpy(out_u8, sv.data(), (size_t) kExperts * 4);
            return true;
        }
        case DescKind::ExpertWeight: {
            if (d.is_down) return pack_dn(d.phys, out_u8, dst_bytes, err);
            return pack_gu(d.phys, out_u8, dst_bytes, err);
        }
        }
        err = "native: unknown descriptor kind for " + d.info.name;
        return false;
    }

    bool pack_gu(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const {
        if (!dst) {
            err = "native: null gu destination for layer " + std::to_string(phys);
            return false;
        }
        if (phys < 0 || phys >= kPhys) {
            err = "native: layer index out of range: " + std::to_string(phys);
            return false;
        }
        const ExpertLayout L = expert_layout(kEmb, kNFF);
        const size_t gu_slice = L.row_gu * (size_t) (2 * kNFF);
        const size_t need = gu_slice * (size_t) kExperts;
        if (dst_bytes < need) {
            err = "native: gu destination buffer too small for layer " + std::to_string(phys);
            return false;
        }
        const std::string& kind = ck->expert_kind(phys);
        if (kind == "nvfp4") {
            slender::CkTensor w13, w2, s13, s2;
            std::string why;
            if (!ck->expert_matrices(phys, w13, w2, s13, s2, why)) {
                err = "native: " + why;
                return false;
            }
            const int64_t c_row = kEmb / 2, s_row = kEmb / 16;
            const int64_t w13_per = 2 * kNFF * c_row, s13_per = 2 * kNFF * s_row;
            parallel_for(kExperts, [&](int64_t e) {
                uint8_t* gu = dst + (size_t) e * gu_slice;
                const uint8_t* c13 = w13.data + (size_t) e * (size_t) w13_per;
                const uint8_t* q13 = s13.data + (size_t) e * (size_t) s13_per;
                for (int64_t r = 0; r < kNFF; ++r) {
                    repack_row(c13 + (size_t) (2 * r) * c_row, q13 + (size_t) (2 * r) * s_row, (int) kEmb,
                               gu + (size_t) r * L.row_gu);
                    repack_row(c13 + (size_t) (2 * r + 1) * c_row, q13 + (size_t) (2 * r + 1) * s_row, (int) kEmb,
                               gu + L.up_off + (size_t) r * L.row_gu);
                }
            });
            drop_tensor_pages(w13);
            drop_tensor_pages(s13);
            return true;
        }
        if (kind == "mxfp8") {
            if (!ensure_expert_scales(phys, err)) return false;
            const std::string p = "model.llm.layers." + std::to_string(phys) + ".mlp.experts.";
            slender::CkTensor w13, s13;
            if (!ck->find_ckpt(p + "w13_weight", w13) || !ck->find_ckpt(p + "w13_weight_scale", s13)) {
                err = "native: layer " + std::to_string(phys) + " has no MXFP8 w13 tensors";
                return false;
            }
            const int64_t c13_row = kEmb, s13_row = kEmb / 32;
            const std::vector<float>& sg = s_gu[(size_t) phys];
            parallel_for(kExperts, [&](int64_t e) {
                uint8_t* g = dst + (size_t) e * gu_slice;
                const uint8_t* c13 = w13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) c13_row;
                const uint8_t* q13 = s13.data + (size_t) e * (size_t) (2 * kNFF) * (size_t) s13_row;
                const float gs_gu = sg[(size_t) e];
                for (int64_t r = 0; r < kNFF; ++r) {
                    requant_row_mxfp8(c13 + (size_t) (2 * r) * c13_row, q13 + (size_t) (2 * r) * s13_row, (int) kEmb,
                                      gs_gu, g + (size_t) r * L.row_gu);
                    requant_row_mxfp8(c13 + (size_t) (2 * r + 1) * c13_row, q13 + (size_t) (2 * r + 1) * s13_row,
                                      (int) kEmb, gs_gu, g + L.up_off + (size_t) r * L.row_gu);
                }
            });
            drop_tensor_pages(w13);
            drop_tensor_pages(s13);
            return true;
        }
        err = "native: layer " + std::to_string(phys) + " has no expert scheme in hf_quant_config";
        return false;
    }

    bool pack_dn(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const {
        if (!dst) {
            err = "native: null dn destination for layer " + std::to_string(phys);
            return false;
        }
        if (phys < 0 || phys >= kPhys) {
            err = "native: layer index out of range: " + std::to_string(phys);
            return false;
        }
        const ExpertLayout L = expert_layout(kEmb, kNFF);
        const size_t dn_slice = L.row_d * (size_t) kEmb;
        const size_t need = dn_slice * (size_t) kExperts;
        if (dst_bytes < need) {
            err = "native: dn destination buffer too small for layer " + std::to_string(phys);
            return false;
        }
        const std::string& kind = ck->expert_kind(phys);
        if (kind == "nvfp4") {
            slender::CkTensor w13, w2, s13, s2;
            std::string why;
            if (!ck->expert_matrices(phys, w13, w2, s13, s2, why)) {
                err = "native: " + why;
                return false;
            }
            const int64_t c_row_d = kNFF / 2, s_row_d = kNFF / 16;
            const int64_t w2_per = kEmb * c_row_d, s2_per = kEmb * s_row_d;
            parallel_for(kExperts, [&](int64_t e) {
                uint8_t* dn = dst + (size_t) e * dn_slice;
                const uint8_t* c2 = w2.data + (size_t) e * (size_t) w2_per;
                const uint8_t* q2 = s2.data + (size_t) e * (size_t) s2_per;
                for (int64_t r = 0; r < kEmb; ++r)
                    repack_row(c2 + (size_t) r * c_row_d, q2 + (size_t) r * s_row_d, (int) kNFF,
                               dn + (size_t) r * L.row_d);
            });
            drop_tensor_pages(w2);
            drop_tensor_pages(s2);
            return true;
        }
        if (kind == "mxfp8") {
            if (!ensure_expert_scales(phys, err)) return false;
            const std::string p = "model.llm.layers." + std::to_string(phys) + ".mlp.experts.";
            slender::CkTensor w2, s2;
            if (!ck->find_ckpt(p + "w2_weight", w2) || !ck->find_ckpt(p + "w2_weight_scale", s2)) {
                err = "native: layer " + std::to_string(phys) + " has no MXFP8 w2 tensors";
                return false;
            }
            const int64_t c2_row = kNFF, s2_row = kNFF / 32;
            const std::vector<float>& sd = s_dn[(size_t) phys];
            parallel_for(kExperts, [&](int64_t e) {
                uint8_t* d = dst + (size_t) e * dn_slice;
                const uint8_t* c2 = w2.data + (size_t) e * (size_t) kEmb * (size_t) c2_row;
                const uint8_t* q2 = s2.data + (size_t) e * (size_t) kEmb * (size_t) s2_row;
                const float gs_dn = sd[(size_t) e];
                for (int64_t r = 0; r < kEmb; ++r)
                    requant_row_mxfp8(c2 + (size_t) r * c2_row, q2 + (size_t) r * s2_row, (int) kNFF, gs_dn,
                                      d + (size_t) r * L.row_d);
            });
            drop_tensor_pages(w2);
            drop_tensor_pages(s2);
            return true;
        }
        err = "native: layer " + std::to_string(phys) + " has no expert scheme in hf_quant_config";
        return false;
    }

    void add_desc(TensorDesc d) {
        const size_t idx = descs.size();
        index_by_name[d.info.name] = idx;
        tensors.push_back(d.info);
        descs.push_back(std::move(d));
    }

    void plan_projection(const std::string& engine, const std::string& ckpt_name, bool q8) {
        slender::CkTensor t;
        if (!ck->find_ckpt(ckpt_name, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt_name);
        if (t.dtype != slender::StDtype::BF16) throw std::runtime_error("native: " + ckpt_name + " is not BF16");
        const int64_t n_in = t.ne0, n_out = t.rows;
        TensorDesc d;
        d.kind = DescKind::Projection;
        d.ckpt_name = ckpt_name;
        d.q8 = q8;
        d.info.name = engine;
        d.info.shape = {(uint64_t) n_in, (uint64_t) n_out};
        if (q8) {
            if (n_in % 32 != 0) throw std::runtime_error("native: " + ckpt_name + " rows are not whole Q8_0 blocks");
            d.bytes = ((size_t) n_in / 32 * 34) * (size_t) n_out;
            d.info.type = 8;
        } else {
            d.bytes = (size_t) n_in * (size_t) n_out * 2;
            d.info.type = 30;
        }
        add_desc(std::move(d));
    }

    void plan_f32(const std::string& engine, const std::string& ckpt_name, bool plus_one,
                  std::vector<uint64_t> shape) {
        slender::CkTensor t;
        if (!ck->find_ckpt(ckpt_name, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt_name);
        if (t.dtype != slender::StDtype::BF16 && t.dtype != slender::StDtype::F32)
            throw std::runtime_error("native: " + ckpt_name + " is not a float");
        const int64_t n = t.ne0 * t.rows;
        int64_t want = 1;
        for (uint64_t dim : shape) want *= (int64_t) dim;
        if (want != n)
            throw std::runtime_error("native: " + ckpt_name + " holds " + std::to_string(n) + " values, the engine's " +
                                     engine + " takes " + std::to_string(want));
        const int64_t dst_ne0 = (int64_t) shape[0];
        int64_t dst_rows = 1;
        for (size_t i = 1; i < shape.size(); ++i) dst_rows *= (int64_t) shape[i];
        if (shape.size() == 1) dst_rows = 1;
        const bool same = (t.ne0 == dst_ne0 && t.rows == dst_rows);
        const bool transposed = (t.ndim == 2 && t.rows == dst_ne0 && t.ne0 == dst_rows);
        if (!same && !transposed)
            throw std::runtime_error("native: " + ckpt_name + " is " + std::to_string(t.ne0) + " x " +
                                     std::to_string(t.rows) + ", which is neither the engine's " +
                                     std::to_string(dst_ne0) + " x " + std::to_string(dst_rows) + " nor its transpose");
        TensorDesc d;
        d.kind = DescKind::F32;
        d.ckpt_name = ckpt_name;
        d.plus_one = plus_one;
        d.info.name = engine;
        d.info.shape = std::move(shape);
        d.info.type = 0;
        d.bytes = (size_t) n * 4;
        add_desc(std::move(d));
    }

    void plan_conv_static(const std::string& engine, const std::string& ckpt_name, bool expect_full_layout) {
        slender::CkTensor t;
        if (!ck->find_ckpt(ckpt_name, t))
            throw std::runtime_error("native: the checkpoint has no " + ckpt_name + " (static conv)");
        if (t.dtype != slender::StDtype::BF16) throw std::runtime_error("native: " + ckpt_name + " is not BF16");
        const int64_t k = 4;
        int64_t c = 0;
        if (t.ndim == 3) {
            if (t.ne0 != k)
                throw std::runtime_error("native: " + ckpt_name + " is [C, 1, K] with K = " + std::to_string(t.ne0));
            c = t.rows;
        } else {
            if (t.ne0 != k && t.rows != k)
                throw std::runtime_error("native: " + ckpt_name + " has no 4-tap dimension");
            c = (t.rows == k) ? t.ne0 : t.rows;
        }
        TensorDesc d;
        d.kind = DescKind::ConvStatic;
        d.ckpt_name = ckpt_name;
        d.expect_full_layout = expect_full_layout;
        d.info.name = engine;
        d.info.shape = {(uint64_t) k, (uint64_t) c};
        d.info.type = 0;
        d.bytes = (size_t) k * (size_t) c * 4;
        add_desc(std::move(d));
    }

    void plan_vocab_table(const std::string& engine, const std::string& ckpt_name, int64_t vocab, bool q8) {
        slender::CkTensor t;
        if (!ck->find_ckpt(ckpt_name, t)) throw std::runtime_error("native: the checkpoint has no " + ckpt_name);
        if (t.dtype != slender::StDtype::BF16) throw std::runtime_error("native: " + ckpt_name + " is not BF16");
        const int64_t n_in = t.ne0;
        if (t.rows < vocab)
            throw std::runtime_error("native: " + ckpt_name + " has fewer rows than unpadded_vocab_size");
        TensorDesc d;
        d.kind = DescKind::VocabTable;
        d.ckpt_name = ckpt_name;
        d.vocab = vocab;
        d.q8 = q8;
        d.info.name = engine;
        d.info.shape = {(uint64_t) n_in, (uint64_t) vocab};
        if (q8) {
            if (n_in % 32 != 0) throw std::runtime_error("native: " + ckpt_name + " rows are not whole Q8_0 blocks");
            d.bytes = ((size_t) n_in / 32 * 34) * (size_t) vocab;
            d.info.type = 8;
        } else {
            d.bytes = (size_t) n_in * (size_t) vocab * 2;
            d.info.type = 30;
        }
        add_desc(std::move(d));
    }

    void plan_experts(int phys) {
        const std::string& kind = ck->expert_kind(phys);
        if (kind == "nvfp4") {
            slender::CkTensor w13, w2, s13, s2;
            std::string why;
            if (!ck->expert_matrices(phys, w13, w2, s13, s2, why)) throw std::runtime_error("native: " + why);
        } else if (kind == "mxfp8") {
            const std::string p = "model.llm.layers." + std::to_string(phys) + ".mlp.experts.";
            slender::CkTensor w13, s13, w2, s2;
            if (!ck->find_ckpt(p + "w13_weight", w13) || !ck->find_ckpt(p + "w13_weight_scale", s13) ||
                !ck->find_ckpt(p + "w2_weight", w2) || !ck->find_ckpt(p + "w2_weight_scale", s2))
                throw std::runtime_error("native: layer " + std::to_string(phys) + " has no MXFP8 expert tensors");
            if (w13.dtype != slender::StDtype::F8_E4M3 || w2.dtype != slender::StDtype::F8_E4M3 ||
                s13.dtype != slender::StDtype::U8 || s2.dtype != slender::StDtype::U8)
                throw std::runtime_error("native: layer " + std::to_string(phys) + "'s MXFP8 tensors are not E4M3/U8");
            if (!mx_layers.empty()) mx_layers += ", ";
            mx_layers += std::to_string(phys);
        } else {
            throw std::runtime_error("native: layer " + std::to_string(phys) +
                                     " has no expert scheme in hf_quant_config");
        }
        const ExpertLayout L = expert_layout(kEmb, kNFF);
        const size_t gu_bytes = L.row_gu * (size_t) (2 * kNFF) * (size_t) kExperts;
        const size_t dn_bytes = L.row_d * (size_t) kEmb * (size_t) kExperts;

        {
            TensorDesc d;
            d.kind = DescKind::ExpertWeight;
            d.phys = phys;
            d.is_down = false;
            d.info.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.weight";
            d.info.shape = {(uint64_t) kEmb, (uint64_t) (2 * kNFF), (uint64_t) kExperts};
            d.info.type = 40;
            d.bytes = gu_bytes;
            add_desc(std::move(d));
        }
        {
            TensorDesc d;
            d.kind = DescKind::ExpertWeight;
            d.phys = phys;
            d.is_down = true;
            d.info.name = "blk." + std::to_string(phys) + ".ffn_down_exps.weight";
            d.info.shape = {(uint64_t) kNFF, (uint64_t) kEmb, (uint64_t) kExperts};
            d.info.type = 40;
            d.bytes = dn_bytes;
            add_desc(std::move(d));
        }
        {
            TensorDesc d;
            d.kind = DescKind::ExpertScale;
            d.phys = phys;
            d.is_down = false;
            d.info.name = "blk." + std::to_string(phys) + ".ffn_gate_up_exps.scale";
            d.info.shape = {(uint64_t) kExperts};
            d.info.type = 0;
            d.bytes = (size_t) kExperts * 4;
            add_desc(std::move(d));
        }
        {
            TensorDesc d;
            d.kind = DescKind::ExpertScale;
            d.phys = phys;
            d.is_down = true;
            d.info.name = "blk." + std::to_string(phys) + ".ffn_down_exps.scale";
            d.info.shape = {(uint64_t) kExperts};
            d.info.type = 0;
            d.bytes = (size_t) kExperts * 4;
            add_desc(std::move(d));
        }
    }

    void build_plan() {
        scales_ready.assign((size_t) kPhys, false);
        s_gu.resize((size_t) kPhys);
        s_dn.resize((size_t) kPhys);

        const slender::json::Value& tc = ck->text_config();
        auto jnum = [&](const char* k, int64_t dflt) {
            const slender::json::Value* v = tc.get(k);
            int64_t x = 0;
            return v && v->integer(x) ? x : dflt;
        };
        auto jf = [&](const char* k, float dflt) {
            const slender::json::Value* v = tc.get(k);
            return v && v->is_num() ? (float) v->number : dflt;
        };

        const slender::json::Value* local = tc.get("local_layer_ids");
        std::vector<bool> swa((size_t) kPhys, true);
        if (local && local->is_arr())
            for (int i = 0; i < kPhys; ++i) {
                bool is_local = false;
                for (const auto& v : local->array) {
                    int64_t id = 0;
                    if (v.integer(id) && id == i) is_local = true;
                }
                swa[(size_t) i] = is_local;
            }

        std::map<std::string, slender::MetaValue>& m = meta;
        meta_str(m, "general.architecture", "inkling2");
        meta_str(m, "general.name", "Inkling-2-Mini (native NVFP4)");
        meta_str(m, "general.type", "model");
        meta_num(m, "inkling2.block_count", 48, false);
        meta_num(m, "inkling2.embedding_length", (double) kEmb, false);
        meta_num(m, "inkling2.expert_count", (double) kExperts, false);
        meta_num(m, "inkling2.expert_used_count", (double) jnum("num_experts_per_tok", 8), false);
        meta_num(m, "inkling2.expert_feed_forward_length", (double) kNFF, false);
        meta_num(m, "inkling2.attention.key_length", (double) jnum("head_dim", 128), false);
        meta_num(m, "inkling2.attention.value_length", (double) jnum("head_dim", 128), false);
        meta_num(m, "inkling2.attention.layer_norm_rms_epsilon", (double) jf("rms_norm_eps", 1e-6f), true);
        meta_num(m, "inkling2.attention.sliding_window", (double) jnum("sliding_window_size", 1024), false);
        meta_num(m, "inkling2.attention.relative_length", (double) jnum("d_rel", 16), false);
        meta_num(m, "inkling2.attention.relative_extent", (double) jnum("rel_extent", 1024), false);
        meta_num(m, "inkling2.attention.qk_clip", (double) jf("qk_l2_clip_threshold", 22.6274166f), true);
        meta_num(m, "inkling2.attention.relative_clip", (double) jf("rel_l2_clip_threshold", 8.0f), true);
        meta_num(m, "inkling2.attention.log_scale_floor", (double) jnum("log_scaling_n_floor", 8192), false);
        meta_num(m, "inkling2.attention.log_scale_alpha", (double) jf("log_scaling_alpha", 0.1f), true);
        meta_num(m, "inkling2.rope.dimension_count", 0, false);
        meta_num(m, "inkling2.shortconv.l_cache", (double) jnum("sconv_kernel_size", 4), false);
        meta_num(m, "inkling2.expert_weights_scale", (double) jf("route_scale", 8.0f), true);
        meta_num(m, "inkling2.activation.situ_beta", (double) jf("mlp_gate_softcap", 4.0f), true);
        meta_num(m, "inkling2.activation.situ_linear_beta", (double) jf("mlp_up_softcap", 25.0f), true);
        meta_num(m, "inkling2.attn_res.block_size", (double) jnum("n_layers_per_attn_res_block", 6), false);
        meta_num(m, "inkling2.final_logit_softcapping", (double) jf("final_logit_softcapping", 30.0f), true);
        meta_num(m, "inkling2.vocab_size", (double) kVocabPadded, false);
        meta_num(m, "inkling2.vocab_size_unpadded", (double) kVocabUnpadded, false);
        meta_num(m, "inkling2.num_loops", 3, false);
        meta_num(m, "inkling2.loop.core_start", 6, false);
        meta_num(m, "inkling2.loop.core_end", 18, false);
        meta_num(m, "inkling2.loop.gate_rank", 64, false);
        {
            slender::MetaValue nh, nkv, pat;
            nh.type = nkv.type = pat.type = slender::MetaType::ARRAY;
            nh.elem = nkv.elem = slender::MetaType::U32;
            pat.elem = slender::MetaType::BOOL;
            for (int i = 0; i < kPhys; ++i) {
                slender::MetaValue a, k, w;
                a.type = slender::MetaType::U32;
                a.u = (uint64_t) jnum("num_attention_heads", 24);
                k.type = slender::MetaType::U32;
                k.u = (uint64_t) jnum("num_key_value_heads", 8);
                w.type = slender::MetaType::BOOL;
                w.u = swa[(size_t) i] ? 1u : 0u;
                nh.items.push_back(a);
                nkv.items.push_back(k);
                pat.items.push_back(w);
            }
            nh.count = nkv.count = pat.count = (uint64_t) kPhys;
            m["inkling2.attention.head_count"] = nh;
            m["inkling2.attention.head_count_kv"] = nkv;
            m["inkling2.attention.sliding_window_pattern"] = pat;
            slender::MetaValue toks;
            toks.type = slender::MetaType::ARRAY;
            toks.elem = slender::MetaType::STRING;
            toks.count = (uint64_t) kVocabUnpadded;
            m["tokenizer.ggml.tokens"] = toks;
        }

        // Global tensors
        plan_vocab_table("token_embd.weight", "model.llm.embed.weight", kVocabUnpadded, false);
        plan_vocab_table("output.weight", "model.llm.unembed.weight", kVocabUnpadded, !dense_bf16);
        plan_f32("token_embd_norm.weight", "model.llm.embed_norm.weight", false, {kEmb});
        plan_f32("output_norm.weight", "model.llm.norm.weight", false, {kEmb});
        plan_f32("output_res_query.weight", "model.llm.attn_res.output_query", false, {kEmb});
        plan_f32("loop_res_query.weight", "model.llm.middle_cycle_cross_pass_queries", false, {kEmb, (uint64_t) 24});
        plan_f32("loop_kv_res_query.weight", "model.llm.middle_cycle_cross_pass_kv_queries", false, {kEmb, (uint64_t) 24});

        for (int l = 0; l < kPhys; ++l) {
            const std::string p = "model.llm.layers." + std::to_string(l) + ".";
            const std::string e = "blk." + std::to_string(l) + ".";
            plan_projection(e + "attn_q.weight", p + "attn.wq_du.weight", !dense_bf16);
            plan_projection(e + "attn_k.weight", p + "attn.wk_dv.weight", !dense_bf16);
            plan_projection(e + "attn_v.weight", p + "attn.wv_dv.weight", !dense_bf16);
            plan_projection(e + "attn_output.weight", p + "attn.wo_ud.weight", !dense_bf16);
            plan_projection(e + "attn_gate.weight", p + "attn.gate_attn.weight", !dense_bf16);
            plan_projection(e + "attn_rel.weight", p + "attn.wr_du.weight", !dense_bf16);
            plan_projection(e + "attn_sink_proj.weight", p + "attn.attn_sink_proj.weight", !dense_bf16);
            plan_f32(e + "ffn_gate_inp.weight", p + "mlp.gate.weight", false, {(uint64_t) kEmb, (uint64_t) kExperts});
            plan_f32(e + "attn_q_clip.weight", p + "attn.q_l2_clip.scale", false, {(uint64_t) 128, (uint64_t) 24});
            plan_f32(e + "attn_rel_clip.weight", p + "attn.rel_l2_clip.scale", false, {(uint64_t) 16, (uint64_t) 24});
            plan_f32(e + "attn_rel_bias.weight", p + "attn.rel_logits_proj.proj", false, {(uint64_t) 16, (uint64_t) 1024});
            plan_f32(e + "ffn_norm.weight", p + "mlp_norm.weight", false, {kEmb});
            plan_f32(e + "exp_probs_b.bias", p + "mlp.gate.bias", false, {kExperts});
            if (swa[(size_t) l]) {
                plan_f32(e + "attn_norm.weight", p + "attn_norm.weight", false, {kEmb});
                plan_conv_static(e + "attn_k_conv.weight", p + "attn.k_sconv.weight", false);
                plan_conv_static(e + "attn_v_conv.weight", p + "attn.v_sconv.weight", false);
                if (l > 0)
                    plan_f32(e + "attn_res_query.weight", "model.llm.attn_res.attn_queries." + std::to_string(l - 1),
                             false, {kEmb});
            } else {
                plan_f32(e + "attn_q_inp_norm.weight", p + "q_input_norm.weight", false, {kEmb});
                plan_f32(e + "attn_k_inp_norm.weight", p + "k_input_norm.weight", false, {kEmb});
                plan_f32(e + "attn_v_inp_norm.weight", p + "v_input_norm.weight", false, {kEmb});
                plan_conv_static(e + "attn_k_conv.weight", p + "attn.k_sconv.static_w", true);
                plan_conv_static(e + "attn_v_conv.weight", p + "attn.v_sconv.static_w", true);
                plan_projection(e + "attn_k_conv_proj.weight", p + "attn.k_sconv.weight_proj", !dense_bf16);
                plan_projection(e + "attn_v_conv_proj.weight", p + "attn.v_sconv.weight_proj", !dense_bf16);
                plan_f32(e + "attn_res_query.weight", "model.llm.attn_res.attn_queries." + std::to_string(l - 1),
                         false, {(uint64_t) kEmb, (uint64_t) 3});
            }
            plan_conv_static(e + "attn_post_conv.weight", p + "attn_sconv.weight", false);
            plan_conv_static(e + "ffn_post_conv.weight", p + "mlp_sconv.weight", false);
            plan_f32(e + "ffn_res_query.weight", "model.llm.attn_res.mlp_queries." + std::to_string(l), false, {kEmb});
            if (l >= 6 && l < 18) {
                static const char* const streams[4] = {"attn", "k", "v", "mlp"};
                for (int s = 0; s < 4; ++s)
                    for (const char* part : {"down", "gain", "forget"})
                        plan_f32(e + "loop_" + streams[s] + "_" + part + ".weight",
                                 p + "controllers." + streams[s] + "." + part + "_weight", false,
                                 std::string(part) == "down" ? std::vector<uint64_t>{(uint64_t) (2 * kEmb), (uint64_t) 64}
                                                             : std::vector<uint64_t>{(uint64_t) 64, (uint64_t) kEmb});
            }
            plan_experts(l);
        }
    }
};

NativeSource::NativeSource(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
NativeSource::~NativeSource() = default;

void NativeSource::drop_pages(const void* ptr, size_t bytes) {
#if !defined(_WIN32)
    if (!ptr || bytes < 65536) return;
    static const size_t page = [] {
        const long p = sysconf(_SC_PAGE_SIZE);
        return p > 0 ? (size_t) p : (size_t) 4096;
    }();
    const uintptr_t lo = ((uintptr_t) ptr + page - 1) & ~(uintptr_t) (page - 1);
    const uintptr_t hi = ((uintptr_t) ptr + bytes) & ~(uintptr_t) (page - 1);
    if (hi > lo) {
        (void) madvise((void*) lo, (size_t) (hi - lo), MADV_DONTNEED);
    }
#else
    (void) ptr;
    (void) bytes;
#endif
}

std::unique_ptr<NativeSource> NativeSource::open(const std::string& dir, bool dense_bf16, std::string& err) {
    try {
        auto impl = std::make_unique<Impl>();
        impl->dir = dir;
        impl->dense_bf16 = dense_bf16;
        impl->ck = std::make_unique<slender::NativeCheckpoint>(dir);
        impl->ck->check_geometry(err);
        if (!err.empty()) return nullptr;
        impl->build_plan();
        return std::unique_ptr<NativeSource>(new NativeSource(std::move(impl)));
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

const std::string& NativeSource::dir() const { return impl_->dir; }
bool NativeSource::dense_bf16() const { return impl_->dense_bf16; }
const std::string& NativeSource::mx_layers() const { return impl_->mx_layers; }
const std::vector<slender::TensorInfo>& NativeSource::tensors() const { return impl_->tensors; }

const slender::MetaValue* NativeSource::get_meta(const std::string& key) const {
    const auto it = impl_->meta.find(key);
    return it == impl_->meta.end() ? nullptr : &it->second;
}

const slender::TensorInfo* NativeSource::find(const std::string& name) const {
    const auto it = impl_->index_by_name.find(name);
    return it == impl_->index_by_name.end() ? nullptr : &impl_->tensors[it->second];
}

size_t NativeSource::tensor_bytes(const std::string& name) const {
    const auto it = impl_->index_by_name.find(name);
    return it == impl_->index_by_name.end() ? 0 : impl_->descs[it->second].bytes;
}

bool NativeSource::read_tensor_into(const std::string& name, void* dst, size_t dst_bytes,
                                    slender::TensorInfo* out_info, std::string& err) const {
    const auto it = impl_->index_by_name.find(name);
    if (it == impl_->index_by_name.end()) {
        err = "native: missing tensor " + name;
        return false;
    }
    const TensorDesc& d = impl_->descs[it->second];
    if (out_info) *out_info = d.info;
    try {
        return impl_->convert_desc(d, dst, dst_bytes, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool NativeSource::read_tensor(const std::string& name, std::vector<uint8_t>& dst,
                               slender::TensorInfo* out_info, std::string& err) const {
    const auto it = impl_->index_by_name.find(name);
    if (it == impl_->index_by_name.end()) {
        err = "native: missing tensor " + name;
        return false;
    }
    const TensorDesc& d = impl_->descs[it->second];
    try {
        dst.resize(d.bytes);
    } catch (const std::exception& e) {
        err = std::string("native: host allocation failed for ") + name + ": " + e.what();
        return false;
    }
    return read_tensor_into(name, dst.data(), dst.size(), out_info, err);
}

bool NativeSource::pack_layer_experts_gu(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const {
    try {
        return impl_->pack_gu(phys, dst, dst_bytes, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool NativeSource::pack_layer_experts_dn(int phys, uint8_t* dst, size_t dst_bytes, std::string& err) const {
    try {
        return impl_->pack_dn(phys, dst, dst_bytes, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool NativeSource::pack_layer_experts(int phys, uint8_t* dst_gu, size_t gu_bytes,
                                      uint8_t* dst_dn, size_t dn_bytes, std::string& err) const {
    if (dst_gu != nullptr && !pack_layer_experts_gu(phys, dst_gu, gu_bytes, err)) return false;
    if (dst_dn != nullptr && !pack_layer_experts_dn(phys, dst_dn, dn_bytes, err)) return false;
    return true;
}

std::vector<int32_t> read_native_eos_ids(const std::string& path, int64_t vocab) {
    std::vector<int32_t> out;
    auto push_id = [&](int64_t id) {
        if (id < 0 || (vocab > 0 && id >= vocab)) return;
        const int32_t v = (int32_t) id;
        for (int32_t existing : out) {
            if (existing == v) return;
        }
        out.push_back(v);
    };
    auto extract_eos_field = [&](const slender::json::Value& obj) {
        if (!obj.is_obj()) return;
        const slender::json::Value* v = obj.get("eos_token_id");
        if (!v) return;
        int64_t id = 0;
        if (v->integer(id)) {
            push_id(id);
        } else if (v->is_arr()) {
            for (const auto& item : v->array) {
                if (item.integer(id)) push_id(id);
            }
        }
    };
    auto read_json = [](const std::filesystem::path& f, slender::json::Value& doc) -> bool {
        std::error_code ec;
        if (!std::filesystem::exists(f, ec)) return false;
        std::ifstream in(f, std::ios::binary);
        if (!in) return false;
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        if (text.empty()) return false;
        try {
            doc = slender::json::parse(text.data(), text.size(), f.string().c_str());
            return true;
        } catch (...) {
            return false;
        }
    };

    std::error_code ec;
    std::filesystem::path p(path);
    std::filesystem::path dir = std::filesystem::is_directory(p, ec) ? p : p.parent_path();

    // 1. config.json (root and text_config)
    {
        slender::json::Value doc;
        if (read_json(dir / "config.json", doc)) {
            extract_eos_field(doc);
            if (const slender::json::Value* tc = doc.get("text_config")) extract_eos_field(*tc);
        }
    }
    // 2. generation_config.json
    {
        slender::json::Value doc;
        if (read_json(dir / "generation_config.json", doc)) {
            extract_eos_field(doc);
        }
    }
    // 3. tokenizer_config.json (`added_tokens_decoder` maps id string -> {content: ...})
    {
        slender::json::Value doc;
        if (read_json(dir / "tokenizer_config.json", doc)) {
            if (const slender::json::Value* dec = doc.get("added_tokens_decoder"); dec && dec->is_obj()) {
                for (const auto& kv : dec->object) {
                    if (!kv.second.is_obj()) continue;
                    const slender::json::Value* c = kv.second.get("content");
                    if (!c || !c->is_str()) continue;
                    if (c->string == "<|content_model_end_sampling|>" || c->string == "<|end_of_text|>") {
                        char* end = nullptr;
                        const long long id = std::strtoll(kv.first.c_str(), &end, 10);
                        if (end != kv.first.c_str() && *end == '\0') push_id((int64_t) id);
                    }
                }
            }
        }
    }
    // 4. Fast targeted scan of tokenizer.json `added_tokens` (avoids parsing a 15 MB full vocab JSON).
    if (out.empty()) {
        std::filesystem::path tf = dir / "tokenizer.json";
        if (std::filesystem::exists(tf, ec)) {
            std::ifstream in(tf, std::ios::binary);
            if (in) {
                std::string head(262144, '\0');
                in.read(&head[0], (std::streamsize) head.size());
                head.resize((size_t) in.gcount());
                for (const char* tok : {"\"<|content_model_end_sampling|>\"", "\"<|end_of_text|>\""}) {
                    const size_t pos = head.find(tok);
                    if (pos == std::string::npos) continue;
                    const size_t obj_lo = head.rfind('{', pos);
                    const size_t obj_hi = head.find('}', pos);
                    if (obj_lo == std::string::npos || obj_hi == std::string::npos || obj_lo >= obj_hi) continue;
                    const std::string sub = head.substr(obj_lo, obj_hi - obj_lo + 1);
                    try {
                        const slender::json::Value obj = slender::json::parse(sub.data(), sub.size(), "tokenizer.json");
                        int64_t id = 0;
                        if (const slender::json::Value* iv = obj.get("id"); iv && iv->integer(id)) push_id(id);
                    } catch (...) {
                    }
                }
            }
        }
    }
    // 5. Safe fallback for native Inkling-2 (`<|content_model_end_sampling|>` = 200006).
    if (out.empty()) push_id(200006);
    return out;
}

/// Legacy full in-memory conversion (for `--inkling-cpu` / `--inkling-replay` orals).
std::shared_ptr<const slender::GgufModel> open(const std::string& dir, bool dense_bf16, std::string& err) {
    try {
        auto src = NativeSource::open(dir, dense_bf16, err);
        if (!src) return nullptr;
        if (!src->mx_layers().empty())
            std::fprintf(stderr,
                         "inkling2: native checkpoint: layers %s carried MXFP8 experts, requantized once at load to "
                         "the same NVFP4 blocks as the rest (one expert path for every layer)\n",
                         src->mx_layers().c_str());

        slender::GgufFile::Synth shard;
        shard.path = dir;
        for (const auto& t : src->tensors()) {
            // Re-copy metadata via get_meta? Easier: expose through NativeSource::open's tensors.
            (void) t;
        }
        // Populate metadata and payloads from the unified NativeSource plan.
        std::vector<std::shared_ptr<std::vector<uint8_t>>> keep;
        keep.reserve(src->tensors().size());
        shard.tensors = src->tensors();
        // Copy all metadata keys known to Inkling-2-Mini.
        static const char* const kMetaKeys[] = {
            "general.architecture",
            "general.name",
            "general.type",
            "inkling2.block_count",
            "inkling2.embedding_length",
            "inkling2.expert_count",
            "inkling2.expert_used_count",
            "inkling2.expert_feed_forward_length",
            "inkling2.attention.key_length",
            "inkling2.attention.value_length",
            "inkling2.attention.layer_norm_rms_epsilon",
            "inkling2.attention.sliding_window",
            "inkling2.attention.relative_length",
            "inkling2.attention.relative_extent",
            "inkling2.attention.qk_clip",
            "inkling2.attention.relative_clip",
            "inkling2.attention.log_scale_floor",
            "inkling2.attention.log_scale_alpha",
            "inkling2.rope.dimension_count",
            "inkling2.shortconv.l_cache",
            "inkling2.expert_weights_scale",
            "inkling2.activation.situ_beta",
            "inkling2.activation.situ_linear_beta",
            "inkling2.attn_res.block_size",
            "inkling2.final_logit_softcapping",
            "inkling2.vocab_size",
            "inkling2.vocab_size_unpadded",
            "inkling2.num_loops",
            "inkling2.loop.core_start",
            "inkling2.loop.core_end",
            "inkling2.loop.gate_rank",
            "inkling2.attention.head_count",
            "inkling2.attention.head_count_kv",
            "inkling2.attention.sliding_window_pattern",
            "tokenizer.ggml.tokens",
        };
        for (const char* k : kMetaKeys) {
            if (const slender::MetaValue* mv = src->get_meta(k)) shard.meta[k] = *mv;
        }
        for (const auto& t : shard.tensors) {
            auto buf = std::make_shared<std::vector<uint8_t>>();
            if (!src->read_tensor(t.name, *buf, nullptr, err)) return nullptr;
            shard.data.push_back(buf->data());
            keep.push_back(std::move(buf));
        }
        std::vector<slender::GgufFile::Synth> shards;
        shards.push_back(std::move(shard));
        auto keep_sp = std::make_shared<std::vector<std::shared_ptr<std::vector<uint8_t>>>>(std::move(keep));
        auto model = std::make_shared<slender::GgufModel>(std::move(shards));
        struct Holder {
            std::shared_ptr<const slender::GgufModel> model;
            std::shared_ptr<std::vector<std::shared_ptr<std::vector<uint8_t>>>> keep;
        };
        auto h = std::make_shared<Holder>();
        h->model = model;
        h->keep = keep_sp;
        return std::shared_ptr<const slender::GgufModel>(h, model.get());
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
}

}  // namespace slender::inkling2native

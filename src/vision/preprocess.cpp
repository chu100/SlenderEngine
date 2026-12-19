// src/vision/preprocess.cpp - see include/slender/vision/preprocess.hpp.
#include "slender/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO
#include "stb_image.h"

namespace slender::vision {

bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err, int64_t max_pixels,
                  std::vector<uint8_t>* alpha) {
    if (data == nullptr || len == 0) {
        err = "empty image";
        return false;
    }
    const size_t max_len = (size_t) 0x7fffffffu;
    const int n = (int) (std::min)(len, max_len);
    int w = 0, h = 0, c = 0;
    if (!stbi_info_from_memory(data, n, &w, &h, &c) || w <= 0 || h <= 0) {
        err = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
        return false;
    }
    if (max_pixels <= 0 || (int64_t) w * (int64_t) h > max_pixels) {
        const std::string limit = max_pixels >= (1ll << 20) ? std::to_string(max_pixels >> 20) + " megapixels"
                                                            : std::to_string(max_pixels) + " pixels";
        err = "the image is " + std::to_string(w) + "x" + std::to_string(h) + " pixels; the limit is " + limit;
        return false;
    }
    if (alpha) alpha->clear();
    const bool keep = alpha && (c == 2 || c == 4);
    uint8_t* px = stbi_load_from_memory(data, n, &w, &h, &c, keep ? 4 : 3);
    if (!px) {
        err = stbi_failure_reason() ? stbi_failure_reason() : "unreadable image";
        return false;
    }
    out.w = w;
    out.h = h;
    if (keep) {
        const size_t np = (size_t) w * (size_t) h;
        out.rgb.resize(np * 3);
        alpha->resize(np);
        for (size_t i = 0; i < np; ++i) {
            out.rgb[i * 3] = px[i * 4];
            out.rgb[i * 3 + 1] = px[i * 4 + 1];
            out.rgb[i * 3 + 2] = px[i * 4 + 2];
            (*alpha)[i] = px[i * 4 + 3];
        }
    } else {
        out.rgb.assign(px, px + (size_t) w * (size_t) h * 3);
    }
    stbi_image_free(px);
    return true;
}

Image composite_alpha_white(const Image& src, const std::vector<uint8_t>& alpha) {
    Image img;
    img.w = src.w;
    img.h = src.h;
    const size_t np = (size_t) src.w * (size_t) src.h;
    if (alpha.empty() || alpha.size() != np) {
        img.rgb = src.rgb;
        return img;
    }
    img.rgb.resize(np * 3);
    for (size_t i = 0; i < np; ++i) {
        const int a = (int) alpha[i];
        for (int c = 0; c < 3; ++c) {
            img.rgb[i * 3 + c] = (uint8_t) (((int) src.rgb[i * 3 + c] * a + 255 * (255 - a) + 127) / 255);
        }
    }
    return img;
}

Size fit_size(int w, int h, const Geometry& g) {
    if (w <= 0 || h <= 0 || g.patch <= 0 || g.merge <= 0 || g.max_tokens <= 0) return {0, 0};
    const int64_t f = (int64_t) g.patch * (int64_t) g.merge;
    const int64_t min_tok = (int64_t) (std::max)(0, g.min_tokens);
    const int64_t min_px = min_tok * f * f;
    const int64_t max_px = (int64_t) g.max_tokens * f * f;
    auto round_f = [f](double x) { return (int64_t) std::nearbyint(x / (double) f) * f; };
    auto ceil_f = [f](double x) { return (int64_t) std::ceil(x / (double) f) * f; };
    auto floor_f = [f](double x) { return (int64_t) std::floor(x / (double) f) * f; };
    int64_t wb = round_f((double) w);
    int64_t hb = round_f((double) h);
    if (hb * wb > max_px) {
        const double beta = std::sqrt((double) h * (double) w / (double) max_px);
        hb = (std::max)(f, floor_f((double) h / beta));
        wb = (std::max)(f, floor_f((double) w / beta));
    } else if (hb * wb < min_px) {
        const double beta = std::sqrt((double) min_px / ((double) h * (double) w));
        hb = ceil_f((double) h * beta);
        wb = ceil_f((double) w * beta);
    }
    hb = (std::max)(f, hb);
    wb = (std::max)(f, wb);
    while ((hb / f) * (wb / f) > (int64_t) g.max_tokens) {
        if (hb == f && wb == f) break;
        if (hb == f) {
            wb = (std::max)(f, (int64_t) g.max_tokens * f);
        } else if (wb == f) {
            hb = (std::max)(f, (int64_t) g.max_tokens * f);
        } else {
            const double beta = std::sqrt((double) hb * (double) wb / (double) max_px);
            const int64_t h2 = (std::max)(f, floor_f((double) hb / beta));
            const int64_t w2 = (std::max)(f, floor_f((double) wb / beta));
            if (h2 == hb && w2 == wb) {
                if (hb > wb) hb -= f;
                else wb -= f;
            } else {
                hb = h2;
                wb = w2;
            }
        }
    }
    return {(int) wb, (int) hb};
}

bool plan_gemma4_image(int w, int h, int patch, int k, int max_cells, Gemma4ImagePlan& p, std::string& err) {
    if (w <= 0 || h <= 0) {
        err = "an empty image";
        return false;
    }
    if (patch <= 0 || k <= 0 || max_cells <= 0) {
        err = "invalid Gemma 4 image budget parameters";
        return false;
    }
    p = {};
    const int64_t max_patches = (int64_t) max_cells * (int64_t) k * (int64_t) k;
    const int64_t side = (int64_t) k * (int64_t) patch;
    const double target_px = (double) max_patches * (double) patch * (double) patch;
    const double factor = std::sqrt(target_px / ((double) h * (double) w));
    int64_t th = (int64_t) std::floor(factor * (double) h / (double) side) * side;
    int64_t tw = (int64_t) std::floor(factor * (double) w / (double) side) * side;
    if (th == 0 && tw == 0) {
        err = "an image too small to resize";
        return false;
    }
    const int64_t max_side = (max_patches / ((int64_t) k * (int64_t) k)) * side;
    if (th == 0) {
        th = side;
        const int64_t cand = (int64_t) std::floor((double) w / (double) h) * side;
        tw = (std::min)(cand, max_side);
    } else if (tw == 0) {
        tw = side;
        const int64_t cand = (int64_t) std::floor((double) h / (double) w) * side;
        th = (std::min)(cand, max_side);
    }
    if ((double) th * (double) tw > target_px) {
        err = "an image whose aspect ratio leaves it more patches than the budget";
        return false;
    }
    p.w = (int) tw;
    p.h = (int) th;
    p.cols = (int) (tw / side);
    p.rows = (int) (th / side);
    p.resized = (p.w != w || p.h != h);
    return true;
}

namespace {

struct Taps {
    int ksize = 0;
    std::vector<int> start, count;
    std::vector<int32_t> w;
};

double cubic(double x) {
    constexpr double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

Taps make_taps(int in, int out) {
    constexpr int kBits = 22;
    const double scale = (double) in / (double) out;
    const double fscale = (std::max)(1.0, scale);
    const double support = 2.0 * fscale;
    Taps t;
    t.ksize = (int) std::ceil(support) * 2 + 1;
    t.start.resize((size_t) out);
    t.count.resize((size_t) out);
    t.w.assign((size_t) out * (size_t) t.ksize, 0);
    std::vector<double> tmp((size_t) t.ksize);
    for (int o = 0; o < out; ++o) {
        const double center = ((double) o + 0.5) * scale;
        int lo = (int) (center - support + 0.5);
        int hi = (int) (center + support + 0.5);
        lo = (std::max)(lo, 0);
        hi = (std::min)(hi, in) - lo;
        const double ss = 1.0 / fscale;
        double sum = 0.0;
        for (int i = 0; i < hi; ++i) {
            tmp[(size_t) i] = cubic(((double) (i + lo) - center + 0.5) * ss);
            sum += tmp[(size_t) i];
        }
        for (int i = 0; i < hi; ++i) {
            const double v = sum != 0.0 ? tmp[(size_t) i] / sum : tmp[(size_t) i];
            const double s = v * (double) (1 << kBits);
            t.w[(size_t) o * (size_t) t.ksize + (size_t) i] = (int32_t) (s + (v < 0.0 ? -0.5 : 0.5));
        }
        t.start[(size_t) o] = lo;
        t.count[(size_t) o] = hi;
    }
    return t;
}

uint8_t clip8(int v) { return (uint8_t) (v < 0 ? 0 : (v > 255 ? 255 : v)); }

std::vector<uint8_t> resample_x(const uint8_t* src, int iw, int ih, int ow, const Taps& t) {
    constexpr int kBits = 22;
    std::vector<uint8_t> dst((size_t) ow * (size_t) ih * 3);
    for (int y = 0; y < ih; ++y) {
        const uint8_t* row = src + (size_t) y * (size_t) iw * 3;
        uint8_t* d = dst.data() + (size_t) y * (size_t) ow * 3;
        for (int x = 0; x < ow; ++x) {
            const int32_t* k = &t.w[(size_t) x * (size_t) t.ksize];
            const uint8_t* p = row + (size_t) t.start[(size_t) x] * 3;
            int32_t s0 = 1 << (kBits - 1), s1 = s0, s2 = s0;
            const int cnt = t.count[(size_t) x];
            for (int i = 0; i < cnt; ++i, p += 3) {
                s0 += (int32_t) p[0] * k[i];
                s1 += (int32_t) p[1] * k[i];
                s2 += (int32_t) p[2] * k[i];
            }
            d[x * 3] = clip8(s0 >> kBits);
            d[x * 3 + 1] = clip8(s1 >> kBits);
            d[x * 3 + 2] = clip8(s2 >> kBits);
        }
    }
    return dst;
}

std::vector<uint8_t> resample_y(const uint8_t* src, int iw, int oh, const Taps& t) {
    constexpr int kBits = 22;
    const size_t row = (size_t) iw * 3;
    std::vector<uint8_t> dst(row * (size_t) oh);
    std::vector<int32_t> acc(row);
    for (int y = 0; y < oh; ++y) {
        std::fill(acc.begin(), acc.end(), 1 << (kBits - 1));
        const int32_t* k = &t.w[(size_t) y * (size_t) t.ksize];
        const int cnt = t.count[(size_t) y];
        const int st = t.start[(size_t) y];
        for (int i = 0; i < cnt; ++i) {
            const uint8_t* s = src + (size_t) (st + i) * row;
            for (size_t j = 0; j < row; ++j) acc[j] += (int32_t) s[j] * k[i];
        }
        for (size_t j = 0; j < row; ++j) dst[(size_t) y * row + j] = clip8(acc[j] >> kBits);
    }
    return dst;
}

Image resize_bicubic(const Image& s, int ow, int oh) {
    Image d;
    d.w = ow;
    d.h = oh;
    const bool hx = ow != s.w, hy = oh != s.h;
    if (hx && hy) {
        const auto mid = resample_x(s.rgb.data(), s.w, s.h, ow, make_taps(s.w, ow));
        d.rgb = resample_y(mid.data(), ow, oh, make_taps(s.h, oh));
    } else if (hx) {
        d.rgb = resample_x(s.rgb.data(), s.w, s.h, ow, make_taps(s.w, ow));
    } else if (hy) {
        d.rgb = resample_y(s.rgb.data(), s.w, oh, make_taps(s.h, oh));
    } else {
        d.rgb = s.rgb;
    }
    return d;
}

}  // namespace

Image resize_bicubic_to(const Image& src, int w, int h) { return resize_bicubic(src, w, h); }

Image to_canvas(const Image& src, Size target) { return resize_bicubic(src, target.w, target.h); }

void normalize_planar(const Image& c, std::vector<float>& out) {
    const size_t n = (size_t) c.w * (size_t) c.h;
    out.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
            out[(size_t) ch * n + i] = ((float) c.rgb[i * 3 + (size_t) ch] - 127.5f) / 127.5f;
        }
    }
}

void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out) {
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t plane = (size_t) canvas.w * (size_t) canvas.h;
    const size_t row = (size_t) 3 * (size_t) P * (size_t) P;
    out.resize((size_t) gx * (size_t) gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m) {
        for (int xb = 0; xb < gx; xb += m) {
            for (int dy = 0; dy < m; ++dy) {
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < P; ++ky) {
                            std::copy_n(&planar[(size_t) c * plane +
                                                (size_t) ((yb + dy) * P + ky) * (size_t) canvas.w +
                                                (size_t) ((xb + dx) * P)],
                                        P, d + ((size_t) c * (size_t) P + (size_t) ky) * (size_t) P);
                        }
                    }
                }
            }
        }
    }
}

Size padded_canvas(int w, int h, const Geometry& g) {
    const int f = g.patch * g.merge;
    return {(w + f - 1) / f * f, (h + f - 1) / f * f};
}

void patchify_padded(const Image& img, const Geometry& g, const float mean[3], const float std[3],
                     std::vector<float>& out) {
    const Size canvas = padded_canvas(img.w, img.h, g);
    const int P = g.patch, gx = canvas.w / P, gy = canvas.h / P, m = g.merge;
    const size_t row = (size_t) 3 * (size_t) P * (size_t) P;
    const auto bf16 = [](float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, 4);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        std::memcpy(&f, &u, 4);
        return f;
    };
    float cm[3], cs[3];
    for (int c = 0; c < 3; ++c) {
        cm[c] = bf16(kClipMean[c]);
        cs[c] = bf16(kClipStd[c]);
    }
    out.resize((size_t) gx * (size_t) gy * row);
    size_t n = 0;
    for (int yb = 0; yb < gy; yb += m) {
        for (int xb = 0; xb < gx; xb += m) {
            for (int dy = 0; dy < m; ++dy) {
                for (int dx = 0; dx < m; ++dx, ++n) {
                    float* d = &out[n * row];
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < P; ++ky) {
                            for (int kx = 0; kx < P; ++kx) {
                                const int X = (xb + dx) * P + kx;
                                const int Y = (yb + dy) * P + ky;
                                const float v = (X < img.w && Y < img.h)
                                                    ? (float) img.rgb[((size_t) Y * (size_t) img.w + (size_t) X) * 3 +
                                                                      (size_t) c]
                                                    : -1.0f;
                                const float x = bf16((v / 255.0f - kClipMean[c]) / kClipStd[c]);
                                d[((size_t) c * (size_t) P + (size_t) ky) * (size_t) P + (size_t) kx] =
                                    bf16((x * cs[c] + cm[c] - mean[c]) / std[c]);
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace slender::vision

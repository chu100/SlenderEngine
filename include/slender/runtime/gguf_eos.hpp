// include/slender/runtime/gguf_eos.hpp - lightweight header-only GGUF v2/v3 EOS/EOT metadata reader.
//
// Reads scalar `tokenizer.ggml.eos_token_id` / `tokenizer.ggml.eot_token_id` and, when requested, scans
// `tokenizer.ggml.tokens` for exact special-token strings (e.g. "<eos>", "<turn|>") without mmap or extra link
// dependencies.  Used by model backends and the runtime driver/serve fallback so every GGUF family stops at its
// own end-of-turn tokens rather than hardcoding Qwen's {248044, 248046}.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace slender::runtime {
namespace detail {

class GgufBufReader {
public:
    explicit GgufBufReader(std::FILE* f) : f_(f) {}

    bool read_bytes(void* dst, size_t n) {
        auto* out = static_cast<uint8_t*>(dst);
        while (n > 0) {
            if (pos_ == len_) {
                if (!refill()) return false;
            }
            const size_t avail = len_ - pos_;
            const size_t take = (std::min)(n, avail);
            std::memcpy(out, buf_ + pos_, take);
            pos_ += take;
            out += take;
            n -= take;
        }
        return true;
    }

    bool skip(uint64_t n) {
        while (n > 0) {
            if (pos_ == len_) {
                if (!refill()) return false;
            }
            const uint64_t avail = (uint64_t) (len_ - pos_);
            const uint64_t take = (std::min)(n, avail);
            pos_ += (size_t) take;
            n -= take;
        }
        return true;
    }

    template <class T>
    bool read(T& v) {
        return read_bytes(&v, sizeof(T));
    }

    bool read_string(std::string& out, size_t max_len = (1u << 20)) {
        uint64_t n = 0;
        if (!read(n) || n > max_len) return false;
        out.resize((size_t) n);
        return n == 0 || read_bytes(out.data(), (size_t) n);
    }

    bool read_int_scalar(uint32_t type, int64_t& out) {
        switch (type) {
        case 0: { uint8_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 1: { int8_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 2: { uint16_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 3: { int16_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 4: { uint32_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 5: { int32_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 10: { uint64_t v = 0; if (!read(v)) return false; out = (int64_t) v; return true; }
        case 11: { int64_t v = 0; if (!read(v)) return false; out = v; return true; }
        default: return false;
        }
    }

    bool skip_value(uint32_t type, int depth = 0) {
        if (depth > 4) return false;
        switch (type) {
        case 0: case 1: case 7: return skip(1);
        case 2: case 3: return skip(2);
        case 4: case 5: case 6: return skip(4);
        case 10: case 11: case 12: return skip(8);
        case 8: {
            uint64_t n = 0;
            return read(n) && skip(n);
        }
        case 9: {
            uint32_t elem = 0;
            uint64_t count = 0;
            if (!read(elem) || !read(count) || count > (1u << 26)) return false;
            const uint64_t fixed = fixed_size(elem);
            if (fixed > 0) return skip(count * fixed);
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(elem, depth + 1)) return false;
            }
            return true;
        }
        default:
            return false;
        }
    }

private:
    static uint64_t fixed_size(uint32_t type) {
        switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    }

    bool refill() {
        pos_ = 0;
        len_ = std::fread(buf_, 1, sizeof(buf_), f_);
        return len_ > 0;
    }

    std::FILE* f_ = nullptr;
    uint8_t buf_[16384];
    size_t pos_ = 0;
    size_t len_ = 0;
};

}  // namespace detail

inline void append_unique_eos(std::vector<int32_t>& out, int64_t id, int64_t vocab_limit) {
    if (id < 0 || id > INT32_MAX) return;
    if (vocab_limit > 0 && id >= vocab_limit) return;
    const int32_t v = (int32_t) id;
    if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
}

/// Scans a GGUF file header for `tokenizer.ggml.eos_token_id`, `tokenizer.ggml.eot_token_id`, and (when
/// `piece_names` is non-empty) any exact token strings in `tokenizer.ggml.tokens`.
/// Returns an empty vector if `path` is not a readable GGUF file or holds none of those keys.
inline std::vector<int32_t> read_gguf_eos_ids(const std::string& path,
                                              const std::vector<std::string>& piece_names = {},
                                              int64_t vocab_limit = 0,
                                              bool* out_scanned_tokens = nullptr) {
    if (out_scanned_tokens) *out_scanned_tokens = false;
    std::vector<int32_t> out;
    if (path.empty()) return out;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return out;

    detail::GgufBufReader r(f);
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(magic) || magic != 0x46554747u || !r.read(version) || (version != 2 && version != 3) ||
        !r.read(n_tensors) || !r.read(n_kv)) {
        std::fclose(f);
        return out;
    }

    size_t max_piece = 0;
    for (const auto& s : piece_names) max_piece = (std::max)(max_piece, s.size());

    bool saw_eos = false, saw_eot = false, saw_tokens = piece_names.empty();
    std::string key;
    std::string tok_buf;
    tok_buf.reserve(max_piece);

    for (uint64_t i = 0; i < n_kv; ++i) {
        if (!r.read_string(key)) break;
        uint32_t type = 0;
        if (!r.read(type)) break;

        if (key == "tokenizer.ggml.eos_token_id" || key == "tokenizer.ggml.eot_token_id") {
            int64_t val = -1;
            if (r.read_int_scalar(type, val)) {
                append_unique_eos(out, val, vocab_limit);
                if (key == "tokenizer.ggml.eos_token_id") saw_eos = true;
                else saw_eot = true;
            } else {
                if (!r.skip_value(type)) break;
            }
        } else if (!piece_names.empty() && key == "tokenizer.ggml.tokens" && type == 9) {
            uint32_t elem = 0;
            uint64_t count = 0;
            if (!r.read(elem) || !r.read(count) || count > (1u << 24)) break;
            if (elem == 8) {
                for (uint64_t t = 0; t < count; ++t) {
                    uint64_t slen = 0;
                    if (!r.read(slen)) { count = 0; break; }
                    if (slen <= max_piece) {
                        tok_buf.resize((size_t) slen);
                        if (slen > 0 && !r.read_bytes(tok_buf.data(), (size_t) slen)) { count = 0; break; }
                        for (const auto& want : piece_names) {
                            if (tok_buf == want) {
                                append_unique_eos(out, (int64_t) t, vocab_limit);
                                break;
                            }
                        }
                    } else {
                        if (!r.skip(slen)) { count = 0; break; }
                    }
                }
                if (count > 0) {
                    saw_tokens = true;
                    if (out_scanned_tokens) *out_scanned_tokens = true;
                }
            } else {
                // Unexpected non-string array: bail out cleanly
                break;
            }
        } else {
            if (!r.skip_value(type)) break;
        }
        if (saw_eos && saw_eot && saw_tokens) break;
    }

    std::fclose(f);
    return out;
}

}  // namespace slender::runtime

// src/artifact/json.hpp - a small, strict JSON reader, for the checkpoint files the native loaders parse.
//
// The engine has no third-party JSON dependency, and it needs very little: a safetensors header (an object of objects
// of strings, numbers and arrays), `config.json`, `hf_quant_config.json` and a tokenizer file's vocab/merges.  This
// reader is one translation unit's worth of code with no state to hide:
//
//   * `parse(text, n)` returns a Value (Object / Array / String / Number / Bool / Null); numbers are kept as double
//     plus their exact text, so an integer id or a 64-bit count survives (a double would lose >2^53; nothing in these
//     files is that large, and `integer()` refuses a number that is not whole);
//   * duplicate keys are refused rather than silently taking the last one (a malformed checkpoint must not load as a
//     different model);
//   * `\uXXXX` escapes decode UTF-8 including surrogate pairs, because the tokenizer's added tokens carry them;
//   * a syntax error throws `std::runtime_error` with the byte offset and a sentence, so a broken file names itself.
//
// Values own their strings; a parsed document is traversed with `get(key)` / `array` / `string` / `number`.  Objects
// keep IN FILE ORDER (an ordered vector of pairs): the checkpoint loaders visit tensors in the order the file lists
// them, which is what makes a load a sequential read.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace slender::json {

enum class Kind : uint8_t { Null = 0, Bool, Number, String, Array, Object };

struct Member;

struct Value {
    Kind kind = Kind::Null;
    bool boolean = false;
    double number = 0;      ///< Number: the value as a double (exact for every integer these files carry)
    std::string text;       ///< Number: the literal as written, so a 64-bit count can be read exactly
    std::string string;     ///< String
    std::vector<Value> array;
    std::vector<Member> object;

    Value();
    ~Value();
    Value(const Value&);
    Value(Value&&) noexcept;
    Value& operator=(const Value&);
    Value& operator=(Value&&) noexcept;

    const Value* get(const std::string& key) const;
    bool is_num() const { return kind == Kind::Number; }
    bool is_str() const { return kind == Kind::String; }
    bool is_arr() const { return kind == Kind::Array; }
    bool is_obj() const { return kind == Kind::Object; }
    /// A whole number (an id, a count, a dimension); false for a fractional one or a non-number.
    bool integer(int64_t& out) const {
        if (kind != Kind::Number || number != (double) (int64_t) number) return false;
        out = (int64_t) number;
        return true;
    }
};

struct Member {
    std::string first;
    Value second;
};

inline Value::Value() = default;
inline Value::~Value() = default;
inline Value::Value(const Value&) = default;
inline Value::Value(Value&&) noexcept = default;
inline Value& Value::operator=(const Value&) = default;
inline Value& Value::operator=(Value&&) noexcept = default;

inline const Value* Value::get(const std::string& key) const {
    if (kind != Kind::Object) return nullptr;
    for (const auto& kv : object)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

namespace detail {

class Parser {
public:
    Parser(const char* p, size_t n, const char* what) : p_(p), n_(n), what_(what) {}

    Value document() {
        Value v = value(0);
        ws();
        if (pos_ != n_) fail("trailing bytes after the document");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error(std::string("json: ") + (what_ ? what_ : "document") + ": " + why + " at byte " +
                                 std::to_string(pos_));
    }
    void ws() {
        while (pos_ < n_) {
            const char c = p_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }
    bool eat(char c) {
        ws();
        if (pos_ < n_ && p_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }
    void expect(char c) {
        if (!eat(c)) fail(std::string("expected '") + c + "'");
    }

    void utf8(uint32_t cp, std::string& out) {
        if (cp < 0x80) {
            out.push_back((char) cp);
        } else if (cp < 0x800) {
            out.push_back((char) (0xC0 | (cp >> 6)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char) (0xE0 | (cp >> 12)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else if (cp <= 0x10FFFF) {
            out.push_back((char) (0xF0 | (cp >> 18)));
            out.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char) (0x80 | (cp & 0x3F)));
        } else {
            fail("a code point above U+10FFFF");
        }
    }
    uint32_t hex4() {
        if (pos_ + 4 > n_) fail("a short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = p_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t) (c - 'A' + 10);
            else fail("a non-hex digit in a \\u escape");
        }
        return v;
    }

    std::string str() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= n_) fail("an unterminated string");
            const unsigned char c = (unsigned char) p_[pos_++];
            if (c == '"') break;
            if (c < 0x20) fail("a control character inside a string");
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (pos_ >= n_) fail("a trailing backslash");
            const char e = p_[pos_++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (pos_ + 1 >= n_ || p_[pos_] != '\\' || p_[pos_ + 1] != 'u') fail("a lone high surrogate");
                    pos_ += 2;
                    const uint32_t lo = hex4();
                    if (lo < 0xDC00 || lo > 0xDFFF) fail("a bad low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    fail("a lone low surrogate");
                }
                utf8(cp, out);
                break;
            }
            default:
                fail(std::string("an unknown escape \\") + e);
            }
        }
        return out;
    }

    Value value(int depth) {
        if (depth > 64) fail("nesting deeper than 64 levels");
        ws();
        if (pos_ >= n_) fail("the document ends where a value was expected");
        const char c = p_[pos_];
        if (c == '{') return object(depth);
        if (c == '[') return arr(depth);
        if (c == '"') {
            Value v;
            v.kind = Kind::String;
            v.string = str();
            return v;
        }
        if (c == 't' || c == 'f') {
            const bool b = c == 't';
            const char* lit = b ? "true" : "false";
            const size_t len = b ? 4u : 5u;
            if (pos_ + len > n_ || std::string(p_ + pos_, len) != lit) fail("not a true/false literal");
            pos_ += len;
            Value v;
            v.kind = Kind::Bool;
            v.boolean = b;
            return v;
        }
        if (c == 'n') {
            if (pos_ + 4 > n_ || std::string(p_ + pos_, 4) != "null") fail("not a null literal");
            pos_ += 4;
            return Value{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) return number();
        fail(std::string("an unexpected character '") + c + "'");
    }

    Value object(int depth) {
        expect('{');
        Value v;
        v.kind = Kind::Object;
        if (eat('}')) return v;
        // Duplicate-key detection: a linear scan is O(n^2) and made a 60k-entry safetensors index (and the 15k-tensor
        // shard headers) take ~12 s to parse.  Small objects keep the cheap linear scan; once an object grows past 16
        // members a hash set takes over, preserving the same refusal and message.
        std::unordered_set<std::string> seen;
        bool seen_ready = false;
        while (true) {
            ws();
            if (pos_ >= n_ || p_[pos_] != '"') fail("an object key that is not a string");
            std::string key = str();
            expect(':');
            Value item = value(depth + 1);
            if (v.object.size() < 16u) {
                for (const auto& kv : v.object)
                    if (kv.first == key) fail("the duplicate key \"" + key + "\"");
            } else {
                if (!seen_ready) {
                    seen.reserve(v.object.size() * 2u + 8u);
                    for (const auto& kv : v.object) seen.insert(kv.first);
                    seen_ready = true;
                }
                if (!seen.insert(key).second) fail("the duplicate key \"" + key + "\"");
            }
            v.object.push_back(Member{std::move(key), std::move(item)});
            if (eat('}')) break;
            expect(',');
        }
        return v;
    }

    Value arr(int depth) {
        expect('[');
        Value v;
        v.kind = Kind::Array;
        if (eat(']')) return v;
        while (true) {
            v.array.push_back(value(depth + 1));
            if (eat(']')) break;
            expect(',');
        }
        return v;
    }

    Value number() {
        ws();
        const size_t start = pos_;
        if (pos_ < n_ && p_[pos_] == '-') ++pos_;
        size_t digits = 0;
        while (pos_ < n_ && p_[pos_] >= '0' && p_[pos_] <= '9') {
            ++pos_;
            ++digits;
        }
        if (digits == 0) fail("a number with no digits");
        if (pos_ < n_ && p_[pos_] == '.') {
            ++pos_;
            size_t f = 0;
            while (pos_ < n_ && p_[pos_] >= '0' && p_[pos_] <= '9') {
                ++pos_;
                ++f;
            }
            if (f == 0) fail("a fraction with no digits");
        }
        if (pos_ < n_ && (p_[pos_] == 'e' || p_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < n_ && (p_[pos_] == '+' || p_[pos_] == '-')) ++pos_;
            size_t e = 0;
            while (pos_ < n_ && p_[pos_] >= '0' && p_[pos_] <= '9') {
                ++pos_;
                ++e;
            }
            if (e == 0) fail("an exponent with no digits");
        }
        Value v;
        v.kind = Kind::Number;
        v.text.assign(p_ + start, pos_ - start);
        v.number = std::strtod(v.text.c_str(), nullptr);
        return v;
    }

    const char* p_;
    size_t n_;
    size_t pos_ = 0;
    const char* what_;
};

}  // namespace detail

/// Parse `n` bytes at `p`.  `what` names the document in an error ("config.json", "safetensors header").
inline Value parse(const char* p, size_t n, const char* what = nullptr) {
    return detail::Parser(p, n, what).document();
}

}  // namespace slender::json

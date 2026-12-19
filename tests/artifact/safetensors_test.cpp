// tests/artifact/safetensors_test.cpp - the safetensors header reader and its JSON parser, on files built here.
//
// A checkpoint reader is the first thing a wrong model load goes through, so this test builds its own files (a valid
// one with every dtype and every JSON shape the loader meets, and the MALFORMED ones a broken download produces) and
// asserts both what is read and what is refused:
//
//   * a header with `__metadata__`, a rank-1 and a rank-3 tensor, and the dtype names a ModelOpt checkpoint uses
//     (BF16, F32, F8_E4M3, U8): shape, offsets and a byte read are checked against what was written;
//   * JSON: escapes, a surrogate pair, nested arrays and objects, a negative number, a fractional one;
//   * refusals: a header length past the file, a tensor whose data_offsets leave the file, a byte count that does not
//     match shape x itemsize, an unknown dtype, a duplicate key, a duplicate tensor, an unterminated string, a lone
//     surrogate, trailing bytes - each must throw, and the message must name the culprit.
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "slender/artifact/json.hpp"
#include "slender/artifact/safetensors_reader.hpp"

namespace {

int g_checks = 0, g_failures = 0;

void checkf(bool ok, const char* fmt, ...) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    va_list ap;
    va_start(ap, fmt);
    std::fprintf(stderr, "FAIL: ");
    std::vfprintf(stderr, fmt, ap);
    std::fprintf(stderr, "\n");
    va_end(ap);
}

/// Where this test's synthetic files go: the platform's temp directory, not a POSIX path - on Windows `/tmp` is a path
/// on the current drive that may not exist, so the whole suite failed at its first write there (Track U U1).
std::string temp_path(const std::string& name) {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec);
    if (ec) dir = std::filesystem::current_path(ec);
    return (dir / ("st_test_" + name + ".safetensors")).string();
}

/// Write a safetensors file: the header text as given, then `payload` bytes.  The header's data_offsets must describe
/// `payload` themselves (the caller writes them), so this is a byte-exact writer, not a builder.
std::string write_file(const std::string& name, const std::string& header, const std::vector<uint8_t>& payload) {
    const std::string path = temp_path(name);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const uint64_t n = header.size();
    for (int i = 0; i < 8; ++i) f.put((char) ((n >> (8 * i)) & 0xFF));
    f.write(header.data(), (std::streamsize) header.size());
    f.write((const char*) payload.data(), (std::streamsize) payload.size());
    return path;
}

bool throws_with(const char* what_must_appear, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        const bool ok = std::strstr(e.what(), what_must_appear) != nullptr;
        if (!ok) std::fprintf(stderr, "  (the message was: %s)\n", e.what());
        return ok;
    }
    return false;
}

void test_json() {
    using namespace slender::json;
    {
        const Value v = parse(R"({"a": 1, "b": [1.5, -2e3, "x\n\"y\""], "c": {"d": true, "e": null}, "f": false})",
                              strlen(R"({"a": 1, "b": [1.5, -2e3, "x\n\"y\""], "c": {"d": true, "e": null}, "f": false})"));
        checkf(v.is_obj(), "json: the document is an object");
        int64_t a = 0;
        checkf(v.get("a") && v.get("a")->integer(a) && a == 1, "json: a == 1");
        const Value* b = v.get("b");
        checkf(b && b->is_arr() && b->array.size() == 3, "json: b is a 3-element array");
        checkf(b && b->array[0].number == 1.5, "json: b[0] == 1.5");
        checkf(b && b->array[1].number == -2000.0, "json: b[1] == -2e3");
        checkf(b && b->array[2].string == "x\n\"y\"", "json: b[2] is the escaped string");
        checkf(v.get("c") && v.get("c")->get("d") && v.get("c")->get("d")->boolean, "json: c.d is true");
        checkf(v.get("c") && v.get("c")->get("e") && v.get("c")->get("e")->kind == Kind::Null, "json: c.e is null");
        checkf(v.get("f") && v.get("f")->kind == Kind::Bool && !v.get("f")->boolean, "json: f is false");
    }
    {
        // a surrogate pair, and an object's key order kept
        const char* src = R"({"\ud83d\ude00": "ok", "z": 1})";
        const Value v = parse(src, strlen(src));
        checkf(v.object.size() == 2, "json: two keys");
        checkf(!v.object.empty() && v.object[0].first == "\xF0\x9F\x98\x80", "json: the surrogate pair decoded to U+1F600");
        checkf(!v.object.empty() && v.object[0].second.string == "ok", "json: the escaped key's value");
    }
    {
        const char* bad[] = {
            "{\"a\": 1,}", "{\"a\" 1}", "{\"a\": 1} x", "[1, 2", "{\"a\": tru}", "\"abc", "{\"a\": 1, \"a\": 2}",
            "{\"\\ud800\": 1}", "{'a': 1}", "{\"a\": 01.}", "",
        };
        for (const char* b : bad) {
            const std::string s(b);
            checkf(throws_with("json:", [&] { (void) parse(s.data(), s.size()); }), "json: %s is refused", b);
        }
    }
    {
        // a whole count survives; a fractional one is not an integer
        const char* src = R"({"n": 201024, "f": 1.5})";
        const Value v = parse(src, strlen(src));
        int64_t n = 0;
        checkf(v.get("n") && v.get("n")->integer(n) && n == 201024, "json: 201024 is a whole number");
        int64_t f = 0;
        checkf(v.get("f") && !v.get("f")->integer(f), "json: 1.5 is not a whole number");
    }
}

void test_st_valid() {
    // one tensor of each dtype the loader meets, back to back: BF16 [4, 3] (24 B), F32 [3] (12 B), F8_E4M3 [64]
    // (64 B), U8 [8] (8 B) = 108 bytes
    std::vector<uint8_t> payload(108);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = (uint8_t) (i * 7 + 1);
    const std::string header = R"({"__metadata__": {"format": "pt"},)"
                               R"("bf": {"dtype": "BF16", "shape": [4, 3], "data_offsets": [0, 24]},)"
                               R"("f3": {"dtype": "F32", "shape": [3], "data_offsets": [24, 36]},)"
                               R"("e4": {"dtype": "F8_E4M3", "shape": [64], "data_offsets": [36, 100]},)"
                               R"("u8": {"dtype": "U8", "shape": [8], "data_offsets": [100, 108]}})";
    const std::string path = write_file("valid", header, payload);
    slender::SafetensorsFile f(path);
    checkf(f.tensors().size() == 4, "st: four tensors");
    checkf(f.metadata().count("format") && f.metadata().at("format") == "pt", "st: metadata read");
    const slender::StTensor* bf = f.find("bf");
    checkf(bf && bf->dtype == slender::StDtype::BF16 && bf->ne0() == 3 && bf->rows() == 4 && bf->elements() == 12,
           "st: bf is [4, 3] BF16, ne0 3, 4 rows");
    checkf(bf && bf->itemsize() == 2 && bf->bytes == 24, "st: bf is 24 bytes of 2-byte values");
    checkf(bf && f.data(*bf)[0] == payload[0] && f.data(*bf)[23] == payload[23], "st: bf's bytes are the file's");
    const slender::StTensor* f3 = f.find("f3");
    checkf(f3 && f3->shape.size() == 1 && f3->ne0() == 3 && f3->rows() == 1, "st: a rank-1 tensor has one row");
    checkf(f.find("u8") && f.find("u8")->bytes == 8, "st: u8 is 8 bytes");
    checkf(f.find("nope") == nullptr, "st: an absent name is null");
    checkf(f.data_start() == 8 + header.size(), "st: the data section starts after the header");
}

void test_st_rank3() {
    // an expert matrix: [expert, out, in], the shape a ModelOpt checkpoint stores
    std::vector<uint8_t> payload(2 * 4 * 8, 0x11);   // U8 [2, 4, 8]
    const std::string header = R"({"w": {"dtype": "U8", "shape": [2, 4, 8], "data_offsets": [0, 64]}})";
    slender::SafetensorsFile f(write_file("rank3", header, payload));
    const slender::StTensor* w = f.find("w");
    checkf(w && w->ne0() == 8 && w->rows() == 8, "st: [2, 4, 8] reads as ne0 8 and 8 rows");
}

void test_st_refusals() {
    auto no_file = [] { slender::SafetensorsFile f(temp_path("does_not_exist_12345")); };
    checkf(throws_with("safetensors:", no_file), "st: a missing file is refused");

    const std::vector<uint8_t> p8(8, 0);
    auto bad = [&](const char* name, const std::string& header, const std::vector<uint8_t>& payload,
                   const char* needle) {
        checkf(throws_with(needle, [&] {
                   slender::SafetensorsFile f(write_file(name, header, payload));
               }),
               "st: %s is refused naming '%s'", name, needle);
    };
    bad("past", R"({"a": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}})", p8, "leave the file");
    bad("count", R"({"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 8]}})", p8, "bytes of U8");
    bad("dtype", R"({"a": {"dtype": "Q4_K", "shape": [1], "data_offsets": [0, 1]}})", std::vector<uint8_t>(1),
        "no value type");
    // 0-D scalar tensors (empty shape, e.g. EXL3 .mul1/.mcg I32 markers) and I16/U16 dtypes are valid.
    {
        const std::vector<uint8_t> p4(4, 0x2A);
        const std::string path = write_file(
            "scalar_i16",
            R"({"s": {"dtype": "I32", "shape": [], "data_offsets": [0, 4]}, "t": {"dtype": "I16", "shape": [2], "data_offsets": [0, 4]}})",
            p4);
        slender::SafetensorsFile sf(path);
        const auto* ts = sf.find("s");
        const auto* tt = sf.find("t");
        checkf(ts != nullptr && ts->is_scalar() && ts->elements() == 1 && ts->nbytes() == 4,
               "st: 0-D scalar tensor (empty shape) is accepted");
        checkf(tt != nullptr && tt->dtype == slender::StDtype::I16 && tt->elements() == 2 && tt->nbytes() == 4,
               "st: I16 dtype is accepted");
    }
    bad("neg", R"({"a": {"dtype": "U8", "shape": [1], "data_offsets": [-4, 1]}})", std::vector<uint8_t>(1), "data_offsets");
    bad("nooff", R"({"a": {"dtype": "U8", "shape": [1]}})", std::vector<uint8_t>(1), "no data_offsets");
    bad("noshape", R"({"a": {"dtype": "U8", "data_offsets": [0, 1]}})", std::vector<uint8_t>(1), "no shape");
    bad("nodtype", R"({"a": {"shape": [1], "data_offsets": [0, 1]}})", std::vector<uint8_t>(1), "no dtype");
    bad("note", R"({"a": 3})", std::vector<uint8_t>(1), "not an object");
    // a header length past the file
    {
        const std::string path = temp_path("len");
        const uint64_t n = (uint64_t) 1 << 40;
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            for (int i = 0; i < 8; ++i) f.put((char) ((n >> (8 * i)) & 0xFF));
            const std::string body = R"({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}})" +
                                     std::string(72, ' ');
            f.write(body.data(), (std::streamsize) body.size());
        }
        checkf(throws_with("header length", [&] { slender::SafetensorsFile s(path); }),
               "st: a header length past the file is refused");
    }
    // a duplicate tensor (the JSON reader refuses duplicate keys first, which is the same refusal at an earlier layer)
    bad("dup", R"({"a": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},)"
                R"("a": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]}})",
        std::vector<uint8_t>(2), "duplicate key");
    // no tensors at all
    bad("empty", R"({"__metadata__": {}})", std::vector<uint8_t>(1), "no tensors");
}

}  // namespace

int main() {
    test_json();
    test_st_valid();
    test_st_rank3();
    test_st_refusals();
    if (g_checks == 0) {
        std::fprintf(stderr, "FAIL: no checks ran\n");
        return 1;
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "FAIL: safetensors_test (%d of %d checks)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: safetensors_test (%d checks)\n", g_checks);
    return 0;
}

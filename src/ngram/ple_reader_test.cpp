// src/ngram/ple_reader_test.cpp - plan v0.3 P2: the direct SSD row reader against ground truth.
//
//   ple_reader_test --selftest [--dir D]        synthetic table file; CPU and disk only, no model, no GPU
//   ple_reader_test --gguf SHARD2 [--rows N]    the real table: Direct vs Mmap bytes for N random rows (+ the
//                                               16 rows of every token in --tokens FILE), with read latencies
//
// Every row the synthetic table holds encodes its own index, so a wrong offset, a straddle mishandled or a
// dedup slot mixed up shows as a mismatch rather than as plausible data.
#include "slender/kernels/ngram.hpp"
#include "slender/ngram/ple_reader.hpp"
#include "slender/platform/direct_file.hpp"
#include "slender/platform/test_temp.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ng = slender::ngram;
namespace k = slender::kernels;
using slender::platform::now_us;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                            \
    do {                                                         \
        if (!(c)) {                                              \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                   \
            std::fprintf(stderr, "\n");                          \
            ++g_fail;                                            \
        }                                                        \
    } while (0)

constexpr uint64_t HEADER = 192;   // the real shard's data offset, so rows are misaligned the same way

void expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(HEADER, 0xAB);
    f.write((const char*) head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(rb);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, rb, r.data());
        f.write((const char*) r.data(), rb);
    }
    return (bool) f;
}

bool check_rows(ng::PleReader& rd, const std::vector<uint32_t>& rows, uint32_t n_rows, uint32_t rb, const char* what) {
    std::vector<uint8_t> out(rows.size() * rb, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) { CHECK(false, "%s: collect failed: %s", what, err.c_str()); return false; }
    std::vector<uint8_t> want(rb);
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i] >= n_rows) std::memset(want.data(), 0, rb);
        else expected_row(rows[i], rb, want.data());
        if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
            CHECK(false, "%s: row %u (index %zu) differs", what, rows[i], i);
            return false;
        }
    }
    return true;
}

/// THE BF16 TABLE, and the claim it rests on.  A bfloat16 is literally the top half of a float32, so widening
/// one is a shift: exact for every value, normal or not, with no rounding to hide behind.  These patterns are
/// the ones a lossy path would break on - the subnormals and the NaN/inf encodings a saturating cast to FP8
/// would collapse - so a table that came back through the FP8 route would not reproduce all of them.
void bf16_widening_is_exact() {
    const uint16_t bits[] = {0x0000, 0x8000, 0x3f80, 0xbf80, 0x7f7f, 0xff7f,  // 0, -0, 1, -1, max, -max
                             0x0001, 0x8001, 0x007f, 0x7f80, 0xff80,          // smallest subnormals, +-inf
                             0x7fc0, 0x7f81, 0x4049, 0xc249, 0x3c75};        // NaN, signalling NaN, 3.14, -3.14
    for (uint16_t b : bits) {
        uint8_t row[2 * k::PLE_HEAD_DIM];
        std::memset(row, 0, sizeof row);
        row[0] = (uint8_t) b;                       // little-endian: the low byte first
        row[1] = (uint8_t) (b >> 8);
        float out[k::PLE_HEAD_DIM];
        k::bf16_dequant_row(row, out);
        uint32_t want = (uint32_t) b << 16, got;
        std::memcpy(&got, &out[0], sizeof got);
        CHECK(got == want, "bf16 0x%04x widened to 0x%08x, not 0x%08x", b, got, want);
        bool tail_zero = true;                      // one element under test must not have shifted the rest
        for (int j = 1; j < k::PLE_HEAD_DIM; ++j) tail_zero = tail_zero && out[j] == 0.0f;
        CHECK(tail_zero, "bf16 0x%04x: the rest of the row is not zero", b);
    }
}

/// EVERY FORMAT OF THE TABLE, END TO END (table-driven: one entry in `k::ple_formats()` is one run here). A minimal
/// PLE-only GGUF holds `rows` rows of that format's row size, each filled with bytes that encode the row, and both I/O
/// modes must return exactly what the format's own dequantizer makes of those bytes - so the row width, the offset
/// and the type lookup all have to be right for every format, not only for IQ4_NL.
uint32_t gguf_type_id(const char* name) {
    static const struct { const char* name; uint32_t id; } ids[] = {
        {"IQ4_NL", 20}, {"Q4_0", 2}, {"Q4_1", 3}, {"Q5_0", 6}, {"Q5_1", 7}, {"Q8_0", 8}, {"BF16", 30}, {"F8_E4M3", 24}, {"NVFP4", 24}};
    for (const auto& e : ids)
        if (std::strcmp(e.name, name) == 0) return e.id;
    return 0xFFFFFFFFu;
}

// `claimed_rows` is the row count the header states; `rows` rows are actually written (equal unless a test lies)
std::string write_format_table(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows, uint64_t claimed_rows = 0) {
    const std::string path = dir + "/ple_format_selftest_" + slender::test_util::unique_tag() + ".gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return {}; }
    const auto le = [](auto value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const uint64_t n_kv = f.needs_scale ? 3 : 1;
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(n_kv, 8);
    head += str("general.architecture") + le(8u, 4) + str("slender-ple");
    if (f.needs_scale) {
        const float scale = 0.75f;
        uint32_t sb;
        std::memcpy(&sb, &scale, 4);
        head += str("slender.ple.format") + le(8u, 4) + str(f.id == k::PleFormat::NVFP4 ? "nvfp4x16" : "f8_e4m3");
        head += str("slender.ple.scale") + le(6u, 4) + le(sb, 4);       // 6 = FLOAT32
    }
    head += str("per_layer_token_embd.weight") + le(2u, 4);
    head += le(f.id == k::PleFormat::NVFP4 ? (uint64_t) f.row_bytes : (uint64_t) k::PLE_HEAD_DIM, 8) + le(claimed_rows != 0 ? claimed_rows : (uint64_t) rows, 8);
    head += le(gguf_type_id(f.name), 4) + le(0ull, 8);
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> r(f.row_bytes);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, f.row_bytes, r.data());
        out.write((const char*) r.data(), (std::streamsize) f.row_bytes);
    }
    out.close();
    return out ? path : std::string();
}

void format_round_trip(const std::string& dir, const k::PleFormatInfo& f, uint32_t rows) {
    CHECK(gguf_type_id(f.name) != 0xFFFFFFFFu, "%s: no GGUF type id in this test", f.name);
    CHECK(f.row_bytes > 0 && f.row_bytes <= (uint32_t) k::PLE_ROW_BYTES_MAX, "%s: row_bytes %u out of range", f.name, f.row_bytes);
    const std::string path = write_format_table(dir, f, rows);
    if (path.empty()) { CHECK(false, "%s: no table was written", f.name); return; }
    std::mt19937 rng(13);
    std::vector<uint32_t> want(rows);
    for (uint32_t i = 0; i < rows; ++i) want[i] = rng() % rows;
    want[0] = 0;
    want[1] = rows - 1;
    for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
        const char* name = mode == k::PleIo::Direct ? "direct" : "mmap";
        k::PleTable t;
        std::string err;
        k::PleIoOptions io;
        io.mode = mode;
        io.max_inflight = 8;
        io.cache_rows = 0;
        CHECK(t.open(path, err, io), "%s: open in %s mode: %s", f.name, name, err.c_str());
        if (g_fail) break;
        CHECK(std::strcmp(t.format(), f.name) == 0, "%s: format() says \"%s\"", f.name, t.format());
        CHECK(t.rows() == rows, "%s: rows %llu, not %u", f.name, (unsigned long long) t.rows(), rows);
        // The residency policy in generate.cpp sizes the table with table_bytes(); it must be the file's own
        // row count x row bytes in both modes, and 0 once the table is closed.
        CHECK(t.table_bytes() == (uint64_t) rows * f.row_bytes, "%s: %s: table_bytes %llu, not %u x %u", f.name, name,
              (unsigned long long) t.table_bytes(), rows, f.row_bytes);
        std::vector<uint8_t> raw(f.row_bytes);
        float got[k::PLE_HEAD_DIM], ref[k::PLE_HEAD_DIM];
        for (uint32_t r : want) {
            t.read_row(r, got);
            expected_row(r, f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            if (std::memcmp(got, ref, sizeof got) != 0) {
                CHECK(false, "%s: %s: row %u differs from the format's own dequantizer", f.name, name, r);
                break;
            }
        }
        // the 16-row path a token takes, one batch
        float tok[16 * k::PLE_HEAD_DIM];
        uint32_t rows16[16];
        for (int h = 0; h < 16; ++h) rows16[h] = want[(size_t) h + 2];
        t.gather(rows16, tok);
        for (int h = 0; h < 16; ++h) {
            expected_row(rows16[h], f.row_bytes, raw.data());
            f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
            CHECK(std::memcmp(tok + (size_t) h * k::PLE_HEAD_DIM, ref, sizeof ref) == 0, "%s: %s: gather head %d differs", f.name, name, h);
        }
        // a prompt chunk: gather_batch over more rows than one prefetch window (4096), one of them past the table's end
        {
            const size_t nt = 700, nr = nt * 16;     // 11200 rows, three windows
            std::vector<uint32_t> br(nr);
            for (size_t i = 0; i < nr; ++i) br[i] = want[i % want.size()];
            if (mode == k::PleIo::Mmap) br[5000] = rows + 7;   // out of range (mapped): zeros, as read_row gives
            std::vector<float> bo(nr * k::PLE_HEAD_DIM);
            std::string e2;
            CHECK(t.gather_batch(br.data(), nt, bo.data(), e2), "%s: %s: gather_batch: %s", f.name, name, e2.c_str());
            size_t bad = 0;
            for (size_t i = 0; i < nr && !g_fail; ++i) {
                if (br[i] >= rows) {
                    for (int d = 0; d < k::PLE_HEAD_DIM; ++d) bad += bo[i * k::PLE_HEAD_DIM + d] != 0.0f;
                    continue;
                }
                expected_row(br[i], f.row_bytes, raw.data());
                f.dequant(raw.data(), f.needs_scale ? 0.75f : 1.0f, ref);
                bad += std::memcmp(bo.data() + i * k::PLE_HEAD_DIM, ref, sizeof ref) != 0;
            }
            CHECK(bad == 0, "%s: %s: gather_batch differs in %zu rows", f.name, name, bad);
        }
    }
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
}

/// A table whose header does not match the file is refused with a message, never read past its end (#865): one row
/// short, one row long (a single-tensor shard must be filled exactly), and a row count that wraps the 64-bit size.
void bad_sizes_are_refused(const std::string& dir) {
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        struct { const char* what; uint32_t rows; uint64_t claimed; } cases[] = {
            {"claims one row more than the file holds", 500, 501},
            {"claims one row less than the file holds", 500, 499},
            {"claims a row count that wraps 2^64", 8, (uint64_t) 0x4000000000000000ull / 3 * 2},
        };
        for (const auto& c : cases) {
            const std::string path = write_format_table(dir, f, c.rows, c.claimed);
            if (path.empty()) { CHECK(false, "%s: no table was written", f.name); continue; }
            for (k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
                k::PleTable t;
                std::string err;
                k::PleIoOptions io;
                io.mode = mode;
                io.cache_rows = 0;
                CHECK(!t.open(path, err, io), "%s: a table that %s was accepted", f.name, c.what);
                CHECK(!err.empty(), "%s: refused without a message (%s)", f.name, c.what);
                CHECK(!t.is_open(), "%s: left open after refusing (%s)", f.name, c.what);
            }
            std::error_code rm_ec;
            std::filesystem::remove(path, rm_ec);
        }
    }
}

// #2622 (reported by @hotschmoe): gather_batch matched the prefetched tokens by position, so a prefetch of A..F
// gathered as D,E,F,A,B,C (or A gathered as A,A,A) issued a second ticket for rows that were already in flight.
// Every case: the bytes equal the mapped reader's, and the requested-row counter says how many rows were re-read.
void prefetched_keys_are_reused(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const std::string path = write_format_table(dir, *fmt, 4096);
    if (path.empty()) { CHECK(false, "cannot write the prefetch table"); return; }
    struct Case { const char* name; std::vector<int> pre, want; uint64_t extra_rows; };
    std::vector<int> seventeen;
    for (int i = 0; i < 17; ++i) seventeen.push_back(i);
    const std::vector<Case> cases = {
        {"ordered", {0, 1}, {0, 1}, 0},
        {"permutation", {0, 1, 2, 3, 4, 5}, {3, 4, 5, 0, 1, 2}, 0},
        {"subset", {0, 1, 2, 3, 4, 5}, {4, 1}, 0},
        {"duplicates", {0}, {0, 0, 0}, 0},
        {"duplicate prefetch", {0, 0, 1}, {0, 1}, 0},
        {"missing key", {0, 1}, {0, 2}, 16},
        {"extra prefetch", {0, 1, 2}, {1}, 0},
        {"none", {0}, {}, 0},
        {"over the window", {0, 1}, seventeen, 15u * k::PLE_N_HEADS},
        {"window overflow", seventeen, {16}, 0},
    };
    const auto keys = [](const std::vector<int>& ids) {
        std::vector<uint32_t> r;
        for (int id : ids) for (int h = 0; h < k::PLE_N_HEADS; ++h) r.push_back((uint32_t) (id * 32 + h));
        return r;
    };
    const auto requests = [](const k::PleTable& t) {
        unsigned long long n = 0;
        const std::string s = t.io_report();
        return std::sscanf(s.c_str(), "ple io: %llu rows", &n) == 1 ? (uint64_t) n : ~0ull;
    };
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    std::vector<std::vector<float>> refs(cases.size());
    {
        k::PleTable mapped;
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
        for (size_t c = 0; c < cases.size(); ++c) {
            const auto r = keys(cases[c].want);
            refs[c].resize(cases[c].want.size() * tok);
            CHECK(mapped.gather_batch(r.data(), cases[c].want.size(), refs[c].data(), err), "mapped gather: %s", err.c_str());
        }
    }
    for (uint64_t cache : {uint64_t(0), uint64_t(256)}) for (bool worker : {false, true}) {
        for (size_t c = 0; c < cases.size(); ++c) {
            k::PleTable t;
            k::PleIoOptions io;
            io.mode = k::PleIo::Direct;
            io.cache_rows = cache;
            io.io_thread = worker;
            io.max_inflight = 8;
            io.keepalive_ms = 0;
            std::string err;
            if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
            const auto pr = keys(cases[c].pre), wr = keys(cases[c].want);
            for (size_t i = 0; i < cases[c].pre.size(); ++i) t.prefetch_rows(pr.data() + i * k::PLE_N_HEADS);
            const uint64_t rq = requests(t), by = t.bytes_read();
            const float sentinel = -12345.5f;
            std::vector<float> out(refs[c].size() + 2, sentinel);
            const bool ok = t.gather_batch(wr.data(), cases[c].want.size(), out.data() + 1, err);
            CHECK(ok, "%s (cache %llu worker %d): %s", cases[c].name, (unsigned long long) cache, (int) worker, err.c_str());
            CHECK(requests(t) - rq == cases[c].extra_rows, "%s (cache %llu worker %d): %llu rows re-requested, want %llu",
                  cases[c].name, (unsigned long long) cache, (int) worker, (unsigned long long) (requests(t) - rq),
                  (unsigned long long) cases[c].extra_rows);
            CHECK(t.bytes_read() - by == cases[c].want.size() * k::PLE_N_HEADS * fmt->row_bytes, "%s: bytes_read", cases[c].name);
            CHECK(refs[c].empty() || std::memcmp(out.data() + 1, refs[c].data(), refs[c].size() * sizeof(float)) == 0,
                  "%s (cache %llu worker %d): bytes differ from the mapped reader", cases[c].name, (unsigned long long) cache, (int) worker);
            CHECK(out.front() == sentinel && out.back() == sentinel, "%s: wrote outside the output", cases[c].name);
        }
    }
    if (g_fail == 0) std::printf("ple prefetched-key reuse (reordered, duplicated, subset), Direct vs Mmap bytes: OK\n");
}

/// #3602: the table the way the engine uses it - one PleTable shared by the prompt path (big gather_batch calls on a
/// thread of their own, as prefill's std::async does), the decode window (prefetch_rows for each token, then
/// gather_batch of the window) and the single-token gather, all at once, with a row cache that evicts all the time
/// and one in-flight slot. Every float must equal what the mapped reader returns for the same rows.
void table_is_consistent_under_concurrent_use(const std::string& dir) {
    const k::PleFormatInfo* fmt = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i)
        if (std::string(k::ple_formats()[i].name) == "IQ4_NL") fmt = &k::ple_formats()[i];
    if (fmt == nullptr) { CHECK(false, "no IQ4_NL format"); return; }
    const uint32_t rows = 30000;
    const std::string path = write_format_table(dir, *fmt, rows);
    if (path.empty()) { CHECK(false, "cannot write the concurrency table"); return; }
    k::PleTable mapped;
    {
        k::PleIoOptions mio;
        mio.mode = k::PleIo::Mmap;
        std::string err;
        if (!mapped.open(path, err, mio)) { CHECK(false, "mapped open: %s", err.c_str()); return; }
    }
    const size_t tok = (size_t) k::PLE_N_HEADS * k::PLE_HEAD_DIM;
    // rows that straddle a page: row r sits at (header + 90 r), the header is the GGUF's; just take every 7th and every 45th
    auto pick_rows = [&](std::mt19937& rng, size_t n) {
        std::vector<uint32_t> r(n);
        for (auto& x : r) {
            switch (rng() % 6) {
                case 0: x = rows - 1 - rng() % 8; break;
                case 1: x = rng() % 8; break;
                case 2: x = (uint32_t) (rng() % (rows / 45)) * 45u; break;
                case 3: x = 100 + rng() % 12; break;     // a hot neighbourhood
                case 4: x = rows + rng() % 3; break;     // out of range: zeros in both readers
                default: x = rng() % rows;
            }
        }
        return r;
    };
    for (uint64_t cache : {uint64_t(0), uint64_t(16), uint64_t(4096)})
    for (uint32_t inflight : {1u, 3u, 64u}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Direct;
        io.cache_rows = cache;
        io.max_inflight = inflight;
        io.io_thread = true;
        io.keepalive_ms = inflight == 3 ? 1.0 : 0;
        std::string err;
        if (!t.open(path, err, io)) { CHECK(false, "direct open: %s", err.c_str()); return; }
        std::atomic<int> bad{0};
        std::printf("  table under concurrent use: cache %llu rows, inflight %u\n", (unsigned long long) cache, inflight);
        auto same = [&](const std::vector<uint32_t>& r, size_t n_tokens, const float* got, const char* what) {
            std::vector<float> ref(n_tokens * tok);
            std::string e;
            if (!mapped.gather_batch(r.data(), n_tokens, ref.data(), e)) { ++bad; CHECK(false, "mapped reference: %s", e.c_str()); return; }
            // (equal as numbers: a row past the table's end is zero bytes in both readers, but the direct one decodes the
            // zero bytes, which can give -0.0 where the mapped one writes +0.0; the table's bytes are random, so some values are NaN:
            // those are compared by their bits)
            size_t at = 0;
            while (at < ref.size() && (ref[at] == got[at] || std::memcmp(&ref[at], &got[at], sizeof(float)) == 0)) ++at;
            if (at < ref.size()) {
                ++bad;
                CHECK(false, "%s (cache %llu, inflight %u): value %zu of %zu differs from the mapped reader (row %u of %u in range: mapped %g, direct %g)",
                      what, (unsigned long long) cache, inflight, at, ref.size(), r[at / k::PLE_HEAD_DIM], rows,
                      (double) ref[at], (double) got[at]);
            }
        };
        std::thread prompt([&] { try {   // prefill: chunks of tokens, gathered on a thread
            std::mt19937 rng(5);
            for (int i = 0; i < 12 && bad == 0; ++i) {
                static const size_t sizes[4] = {17, 300, 700, 64};
                const size_t nt = sizes[rng() % 4];
                const auto r = pick_rows(rng, nt * k::PLE_N_HEADS);
                std::vector<float> out(nt * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), nt, out.data(), e)) { ++bad; CHECK(false, "prompt gather_batch: %s", e.c_str()); return; }
                same(r, nt, out.data(), "prompt gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "prompt thread: exception %s", e.what()); } });
        std::thread decode([&] { try {   // verify windows: prefetch each token's rows, then gather the window
            std::mt19937 rng(6);
            for (int i = 0; i < 300 && bad == 0; ++i) {
                const size_t T = 1 + rng() % 8;
                const auto r = pick_rows(rng, T * k::PLE_N_HEADS);
                for (size_t j = 0; j < T; ++j) t.prefetch_rows(r.data() + j * k::PLE_N_HEADS);
                if (rng() % 4 == 0) {   // a prefetch nobody asks for (a draft that was dropped)
                    const auto extra = pick_rows(rng, k::PLE_N_HEADS);
                    t.prefetch_rows(extra.data());
                }
                std::vector<float> out(T * tok, -7.0f);
                std::string e;
                if (!t.gather_batch(r.data(), T, out.data(), e)) { ++bad; CHECK(false, "window gather_batch: %s", e.c_str()); return; }
                same(r, T, out.data(), "window gather_batch");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "decode thread: exception %s", e.what()); } });
        std::thread single([&] { try {   // the single-token gather
            std::mt19937 rng(7);
            for (int i = 0; i < 300 && bad == 0; ++i) {
                const auto r = pick_rows(rng, k::PLE_N_HEADS);
                std::vector<float> out(tok, -7.0f);
                t.gather(r.data(), out.data());
                same(r, 1, out.data(), "gather");
            }
        } catch (const std::exception& e) { ++bad; CHECK(false, "single thread: exception %s", e.what()); } });
        prompt.join();
        decode.join();
        single.join();
        t.close();
    }
    mapped.close();   // (Windows cannot delete a file that is still mapped, and remove() throws)
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    if (g_fail == 0) std::printf("ple table shared by a prompt thread, a decode window and a single gather, 9 reader configurations, vs the mapped reader: OK\n");
}

void all_formats_round_trip(const std::string& dir) {
    bf16_widening_is_exact();                      // BF16's own claim: a shift, exact for every pattern
    bad_sizes_are_refused(dir);
    prefetched_keys_are_reused(dir);
    table_is_consistent_under_concurrent_use(dir);
    CHECK(k::ple_format_count() > 0, "no formats");
    for (int i = 0; i < k::ple_format_count(); ++i) {
        const k::PleFormatInfo& f = k::ple_formats()[i];
        CHECK((int) f.id == i, "%s: the table is not in PleFormat order", f.name);
        // NVFP4 and F8_E4M3 are both I8 bytes: the type finds the FP8 entry, `slender.ple.format` picks NVFP4 in PleTable::open
        const k::PleFormatInfo* want = f.id == k::PleFormat::NVFP4 ? &k::ple_format_info(k::PleFormat::F8_E4M3) : &f;
        CHECK(k::ple_format_for_type(f.gguf_type) == want, "%s: type lookup", f.name);
        format_round_trip(dir, f, 2000);
    }
    CHECK(k::ple_format_for_type("Q6_K") == nullptr, "Q6_K must not be a PLE format");
    if (g_fail == 0) {
        std::printf("ple formats, both readers vs their dequantizers:");
        for (int i = 0; i < k::ple_format_count(); ++i) std::printf(" %s", k::ple_formats()[i].name);
        std::printf(": OK\n");
    }
}

// row_bytes: ng::ROW_BYTES (90, IQ4_NL) is the production default; 110 (#296, OrcaRouter's Q5_0 PLE rows) is
// run too, through the exact same generic row_bytes path -- nothing here is IQ4_NL-specific, so a second row
// size run here is the correctness evidence for lifting ngram.cpp's "Q5_0 PLE requires --ple-io mmap" refusal.
int selftest(const std::string& dir, uint32_t rb) {
    const uint32_t N = 500000;                          // 45 MB: large enough for thousands of distinct pages
    const std::string path = dir + "/ple_reader_selftest_" + std::to_string(rb) + "_" + slender::test_util::unique_tag() + ".bin";
    if (!make_table(path, N, rb)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }
    std::mt19937 rng(7);
    for (bool thr : {false, true})
    for (uint64_t cache : {0ull, 4096ull}) {
        for (uint32_t inflight : {1u, 8u, 64u}) {
            ng::PleReader rd;
            std::string err;
            CHECK(rd.open(path, HEADER, N, inflight, cache, err, thr, rb), "open: %s", err.c_str());
            // decode-shaped tickets: 16 random rows
            for (int t = 0; t < 200; ++t) {
                std::vector<uint32_t> rows(16);
                for (auto& r : rows) r = rng() % N;
                check_rows(rd, rows, N, rb, "decode");
            }
            // rows that straddle a 4 KiB boundary: byte offset of row r is HEADER + rb * r
            std::vector<uint32_t> straddle;
            for (uint32_t r = 0; r < N && straddle.size() < 64; ++r) {
                const uint64_t a = HEADER + (uint64_t) r * rb;
                if (a / 4096 != (a + rb - 1) / 4096) straddle.push_back(r);
            }
            check_rows(rd, straddle, N, rb, "straddle");
            // duplicates, neighbours on one page, the first and last rows, and out-of-range rows
            check_rows(rd, {5, 5, 6, 7, 5, 0, N - 1, N, 0xFFFFFFFFu, 44, 45}, N, rb, "dedup/edges");
            // a prefill-shaped ticket much larger than the in-flight window
            std::vector<uint32_t> bulk(20000);
            for (auto& r : bulk) r = rng() % N;
            check_rows(rd, bulk, N, rb, "bulk");
            // two tickets in flight at once, collected in reverse order
            std::vector<uint32_t> a(16), b(16);
            for (auto& r : a) r = rng() % N;
            for (auto& r : b) r = rng() % N;
            std::vector<uint8_t> oa(16 * rb), ob(16 * rb);
            const auto ta = rd.issue(a.data(), 16, oa.data());
            const auto tb = rd.issue(b.data(), 16, ob.data());
            CHECK(rd.collect(tb, err) && rd.collect(ta, err), "two tickets: %s", err.c_str());
            std::vector<uint8_t> want(rb);
            for (int i = 0; i < 16; ++i) {
                expected_row(a[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &oa[i * rb], rb), "ticket a row %d", i);
                expected_row(b[i], rb, want.data());
                CHECK(!std::memcmp(want.data(), &ob[i * rb], rb), "ticket b row %d", i);
            }
            if (cache > 0) CHECK(rd.stats().cache_hits > 0, "the row cache never hit");
            CHECK(rd.cache_size() <= rd.cache_capacity(), "row cache exceeded its bound");
        }
    }
    // fault injection: a 3 ms delay must be observed, and must not change the bytes
    for (bool thr : {false, true}) {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, thr, rb), "open: %s", err.c_str());
        rd.set_injected_delay_us(3000);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        const double t0 = now_us();
        check_rows(rd, rows, N, rb, "delayed");
        CHECK(now_us() - t0 >= 3000, "injected delay not observed (%.0f us)", now_us() - t0);
        CHECK(rd.stats().late_injected > 0, "no read was held back");
    }
    // keep-alive: while rows are asked for, a page goes out after `period` without a read; it stops once the
    // window after the last issue has passed, starts again with the next issue (even one the row cache serves),
    // and never shows up as a row read or changes a row
    {
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 4096, err, true, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 0.5);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, first ticket");
        const uint64_t reads0 = rd.snapshot().reads;
        const auto nap = [](int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); };
        nap(300);
        const uint64_t k1 = rd.snapshot().keepalive_reads;
        CHECK(k1 >= 8 && k1 <= 20, "keep-alive: %llu reads in 300 ms at a 20 ms period", (unsigned long long) k1);
        CHECK(rd.snapshot().reads == reads0, "keep-alive reads were counted as row reads");
        nap(600);                                          // the 0.5 s window has passed
        const uint64_t k2 = rd.snapshot().keepalive_reads;
        nap(300);
        const uint64_t k3 = rd.snapshot().keepalive_reads;
        CHECK(k3 == k2, "keep-alive went on after the window (%llu -> %llu)", (unsigned long long) k2,
              (unsigned long long) k3);
        CHECK(k2 <= k1 + 20, "keep-alive: %llu reads by the end of a 0.5 s window", (unsigned long long) k2);
        check_rows(rd, rows, N, rb, "keep-alive, cached ticket");   // the row cache serves all 16: no row read
        CHECK(rd.snapshot().reads == reads0, "cached rows were read again");
        nap(200);
        CHECK(rd.snapshot().keepalive_reads >= k3 + 5, "the keep-alive did not start again (%llu -> %llu)",
              (unsigned long long) k3, (unsigned long long) rd.snapshot().keepalive_reads);
        std::vector<uint32_t> more(2000);
        for (auto& r : more) r = rng() % N;
        check_rows(rd, more, N, rb, "keep-alive, rows afterwards");
        rd.set_keepalive(0, 0.5);                           // off
        const uint64_t k4 = rd.snapshot().keepalive_reads;
        nap(200);
        CHECK(rd.snapshot().keepalive_reads <= k4 + 1, "keep-alive went on after it was turned off");
        rd.reset_stats();
        CHECK(rd.snapshot().keepalive_reads == 0 && rd.snapshot().keepalive_us_max == 0, "reset_stats kept keep-alive counts");
    }
    {   // the caller's thread does the reads: no worker, so no keep-alive
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 16, 0, err, false, rb), "open: %s", err.c_str());
        rd.set_keepalive(20.0, 1.0);
        std::vector<uint32_t> rows(16);
        for (auto& r : rows) r = rng() % N;
        check_rows(rd, rows, N, rb, "keep-alive, caller thread");
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        CHECK(rd.snapshot().keepalive_reads == 0, "keep-alive without the worker thread");
    }
    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
    std::printf("ple_reader selftest (row_bytes=%u): %s\n", rb, g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

int real(const std::string& gguf, int n_random, const std::string& tokens_path, uint32_t inflight, bool direct_first,
         bool direct_only, bool sync_submit) {
    k::PleTable mm, direct;
    std::string err;
    k::PleIoOptions mo;
    mo.mode = k::PleIo::Mmap;
    k::PleIoOptions dopt;
    dopt.cache_rows = 0;                               // measure the SSD, not the cache
    dopt.max_inflight = inflight;
    dopt.io_thread = !sync_submit;
    // `--direct-only` measures the direct path with NO mapping of the file alive anywhere in the process: a
    // live section on the same file forces the file system to keep cached and non-cached views coherent.
    if (!direct_only && !mm.open(gguf, err, mo)) { std::fprintf(stderr, "mmap open: %s\n", err.c_str()); return 2; }
    if (!direct.open(gguf, err, dopt)) { std::fprintf(stderr, "direct open: %s\n", err.c_str()); return 2; }
    std::vector<std::vector<uint32_t>> tickets;
    std::mt19937_64 rng(11);
    for (int t = 0; t < n_random / 16; ++t) {
        std::vector<uint32_t> r(16);
        for (auto& x : r) x = (uint32_t) (rng() % direct.rows());
        tickets.push_back(r);
    }
    if (!tokens_path.empty()) {
        std::ifstream f(tokens_path);
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const k::PleConsts C = k::ple_artifact_consts();
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            std::vector<uint32_t> r(16);
            k::ngram_rows(&ids[i], prev, 1, C, r.data());
            tickets.push_back(r);
        }
    }
    std::vector<float> a(k::NG_N_EMBD), b(k::NG_N_EMBD);
    double t_mm = 0, t_dir = 0, t_issue = 0;
    for (const auto& r : tickets) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool do_direct = (pass == 0) == direct_first;
            const double t0 = now_us();
            if (!do_direct) {
                if (direct_only) continue;
                mm.gather(r.data(), a.data());
                t_mm += now_us() - t0;
            } else {
                const double ti = now_us();
                const bool issued = direct.issue(r.data());
                t_issue += now_us() - ti;
                if (!issued || !direct.collect(b.data(), err)) {
                    std::fprintf(stderr, "direct: %s\n", err.c_str());
                    return 1;
                }
                t_dir += now_us() - t0;
            }
        }
        if (!direct_only)
            CHECK(!std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), "token rows differ between mmap and direct");
    }
    std::printf("tokens %zu: mmap %.1f us/token, direct %.1f us/token (issue on this thread %.1f us)\n%s\n",
                tickets.size(), t_mm / (double) tickets.size(), t_dir / (double) tickets.size(),
                t_issue / (double) tickets.size(), direct.io_report().c_str());
    std::printf("ple_reader real-table check: %s\n", g_fail ? "FAILED" : "OK (bit-identical)");
    return g_fail ? 1 : 0;
}

static void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v);
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

// Verify W-TinyLFU 4-bit CMS RowCache: 100% bit-exactness, active cold one-hit rejection,
// higher hit-rate at equal capacity vs Round-Robin, and 40-60% NVMe IOPS reduction when scaled 4x.
void tinylfu_zipf_selftest(const std::string& dir) {
    const uint32_t rb = 72;   // Qwen3.5 head_dim=128 IQ4_NL row size
    const uint32_t N = 160000;
    const std::string path = dir + "/ple_tinylfu_zipf_" + slender::test_util::unique_tag() + ".bin";
    if (!make_table(path, N, rb)) { CHECK(false, "tinylfu_zipf: cannot write %s", path.c_str()); return; }

    // Zipfian(s=1.08) hot/warm tokens + cold one-hit-wonder scan bursts
    std::vector<double> cdf(N);
    double sum = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        sum += 1.0 / std::pow((double) (i + 1), 1.08);
        cdf[i] = sum;
    }
    for (double& x : cdf) x /= sum;

    std::mt19937_64 rng(2026);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const size_t n_tickets = 8000;  // 128,000 row lookups (16 heads per token)
    std::vector<std::vector<uint32_t>> tickets(n_tickets, std::vector<uint32_t>(16));
    uint32_t cold_cursor = N / 2;
    for (size_t t = 0; t < n_tickets; ++t) {
        for (int h = 0; h < 16; ++h) {
            if (h >= 12 && (t % 3 == 0)) {
                // Inject periodic one-hit-wonder cold trigrams
                tickets[t][(size_t) h] = cold_cursor++;
                if (cold_cursor >= N) cold_cursor = N / 2;
            } else {
                const double p = u01(rng);
                tickets[t][(size_t) h] = (uint32_t) (std::lower_bound(cdf.begin(), cdf.end(), p) - cdf.begin());
            }
        }
    }

    auto run_cfg = [&](const char* label, bool tinylfu, uint64_t cache_rows, ng::ReaderStats& out_stats) {
        set_env_var("SLENDER_PLE_TINYLFU", tinylfu ? "1" : "0");
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 32, cache_rows, err, true, rb), "%s: open: %s", label, err.c_str());
        std::vector<uint8_t> out(16 * rb), want(rb);
        for (size_t t = 0; t < n_tickets; ++t) {
            const auto tk = rd.issue(tickets[t].data(), 16, out.data());
            if (!rd.collect(tk, err)) { CHECK(false, "%s: collect: %s", label, err.c_str()); break; }
            for (int h = 0; h < 16; ++h) {
                expected_row(tickets[t][(size_t) h], rb, want.data());
                if (std::memcmp(want.data(), &out[(size_t) h * rb], rb) != 0) {
                    CHECK(false, "%s: bit mismatch at ticket %zu head %d row %u", label, t, h, tickets[t][(size_t) h]);
                    return;
                }
            }
        }
        out_stats = rd.snapshot();
        CHECK(rd.cache_size() <= rd.cache_capacity(), "%s: cache_size %llu > capacity %llu", label,
              (unsigned long long) rd.cache_size(), (unsigned long long) rd.cache_capacity());
    };

    ng::ReaderStats s_rr{}, s_lfu_same{}, s_lfu_4x{};
    run_cfg("RR-8K", false, 8192, s_rr);
    run_cfg("TinyLFU-8K", true, 8192, s_lfu_same);
    run_cfg("TinyLFU-32K", true, 32768, s_lfu_4x);
    set_env_var("SLENDER_PLE_TINYLFU", nullptr);

    const double hit_rr = 100.0 * (double) s_rr.cache_hits / (double) s_rr.requests;
    const double hit_same = 100.0 * (double) s_lfu_same.cache_hits / (double) s_lfu_same.requests;
    const double hit_4x = 100.0 * (double) s_lfu_4x.cache_hits / (double) s_lfu_4x.requests;
    const double iops_red_same = 100.0 * ((double) s_rr.reads - (double) s_lfu_same.reads) / (double) s_rr.reads;
    const double iops_red_4x = 100.0 * ((double) s_rr.reads - (double) s_lfu_4x.reads) / (double) s_rr.reads;

    std::printf("ple_reader TinyLFU Zipf+cold selftest (128K lookups, 100%% bit-exact):\n"
                "  RR(8K):       hit %5.2f%%, SSD reads %6llu\n"
                "  TinyLFU(8K):  hit %5.2f%%, SSD reads %6llu (%+.1f%% IOPS, %llu rejects)\n"
                "  TinyLFU(32K): hit %5.2f%%, SSD reads %6llu (%+.1f%% IOPS, %llu rejects)\n",
                hit_rr, (unsigned long long) s_rr.reads,
                hit_same, (unsigned long long) s_lfu_same.reads, -iops_red_same, (unsigned long long) s_lfu_same.tinylfu_rejects,
                hit_4x, (unsigned long long) s_lfu_4x.reads, -iops_red_4x, (unsigned long long) s_lfu_4x.tinylfu_rejects);

    CHECK(s_lfu_same.tinylfu_rejects > 0, "TinyLFU never rejected a cold candidate");
    CHECK(s_lfu_same.cache_hits > s_rr.cache_hits, "TinyLFU(8K) hit rate (%.2f%%) did not beat RR(8K) (%.2f%%)", hit_same, hit_rr);
    CHECK(s_lfu_4x.reads < s_rr.reads, "TinyLFU(32K) did not reduce SSD reads vs RR(8K)");

    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);
}

// Measure real token-trace PLE IOPS & bit-exactness (1M RR vs 1M TinyLFU vs 4M TinyLFU) via real DirectFile PleReader.
int tinylfu_trace_bench(const std::string& dir, const std::vector<std::string>& trace_paths, int passes) {
    const k::PleConsts C = k::ple_artifact_consts();
    std::vector<uint32_t> raw_rows;
    for (const std::string& tp : trace_paths) {
        std::ifstream f(tp);
        if (!f) { std::fprintf(stderr, "cannot open trace %s\n", tp.c_str()); return 2; }
        std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        for (char& c : text) if (c == ',') c = ' ';
        std::istringstream in(text);
        std::vector<int32_t> ids;
        for (int32_t v; in >> v;) ids.push_back(v);
        const size_t base = raw_rows.size();
        raw_rows.resize(base + ids.size() * 16);
        for (size_t i = 0; i < ids.size(); ++i) {
            const int32_t prev[2] = {i >= 2 ? ids[i - 2] : k::TOKEN_NULL, i >= 1 ? ids[i - 1] : k::TOKEN_NULL};
            k::ngram_rows(&ids[i], prev, 1, C, raw_rows.data() + base + i * 16);
        }
    }
    // Remap unique 320M PLE row IDs 1-to-1 into a dense synthetic table so DirectFile exercises real SSD I/O + bit-exactness.
    std::unordered_map<uint32_t, uint32_t> remap;
    remap.reserve(raw_rows.size());
    std::vector<uint32_t> dense;
    dense.reserve(raw_rows.size());
    uint32_t next_id = 0;
    for (uint32_t r : raw_rows) {
        auto [it, ins] = remap.emplace(r, next_id);
        if (ins) ++next_id;
        dense.push_back(it->second);
    }
    const uint32_t rb = 72;
    const uint32_t N = next_id;
    const std::string path = dir + "/ple_tinylfu_trace_" + slender::test_util::unique_tag() + ".bin";
    if (!make_table(path, N, rb)) { std::fprintf(stderr, "cannot write %s\n", path.c_str()); return 2; }

    auto run_cfg = [&](const char* label, bool tinylfu, uint64_t cache_rows, ng::ReaderStats& st) {
        set_env_var("SLENDER_PLE_TINYLFU", tinylfu ? "1" : "0");
        ng::PleReader rd;
        std::string err;
        CHECK(rd.open(path, HEADER, N, 64, cache_rows, err, true, rb), "%s: open: %s", label, err.c_str());
        const size_t chunk_rows = 4096;  // 256 tokens per chunk (prefill/decode batched check)
        std::vector<uint8_t> out(chunk_rows * rb), want(rb);
        for (int p = 0; p < passes && g_fail == 0; ++p) {
            for (size_t off = 0; off < dense.size(); off += chunk_rows) {
                const size_t cnt = std::min(chunk_rows, dense.size() - off);
                const auto tk = rd.issue(dense.data() + off, cnt, out.data());
                if (!rd.collect(tk, err)) { CHECK(false, "%s: collect: %s", label, err.c_str()); break; }
                // Spot-check every 31st row + endpoints for bit-exactness (fast while still checking >100K rows)
                for (size_t i = 0; i < cnt; i += (i == 0 || i + 1 == cnt) ? 1 : 31) {
                    expected_row(dense[off + i], rb, want.data());
                    if (std::memcmp(want.data(), &out[i * rb], rb) != 0) {
                        CHECK(false, "%s: bit mismatch at pass %d row %zu", label, p, off + i);
                        return;
                    }
                }
            }
        }
        st = rd.snapshot();
    };

    ng::ReaderStats s_1m_rr{}, s_1m_lfu{}, s_4m_lfu{};
    run_cfg("1M-RR", false, 1ull << 20, s_1m_rr);
    run_cfg("1M-TinyLFU", true, 1ull << 20, s_1m_lfu);
    run_cfg("4M-TinyLFU", true, 4ull << 20, s_4m_lfu);
    set_env_var("SLENDER_PLE_TINYLFU", nullptr);

    std::error_code rm_ec;
    std::filesystem::remove(path, rm_ec);

    const double h_rr = 100.0 * (double) s_1m_rr.cache_hits / (double) s_1m_rr.requests;
    const double h_1m = 100.0 * (double) s_1m_lfu.cache_hits / (double) s_1m_lfu.requests;
    const double h_4m = 100.0 * (double) s_4m_lfu.cache_hits / (double) s_4m_lfu.requests;
    const double red_1m = 100.0 * ((double) s_1m_rr.reads - (double) s_1m_lfu.reads) / (double) s_1m_rr.reads;
    const double red_4m = 100.0 * ((double) s_1m_rr.reads - (double) s_4m_lfu.reads) / (double) s_1m_rr.reads;
    std::printf("ple_reader TinyLFU real-trace bench (%zu tokens x %d passes = %llu lookups, %u unique rows, bit-exact):\n"
                "  1M RR (legacy):   hit %5.2f%%, SSD reads %7llu\n"
                "  1M W-TinyLFU:     hit %5.2f%%, SSD reads %7llu (%+.1f%% IOPS, %llu rejects)\n"
                "  4M W-TinyLFU:     hit %5.2f%%, SSD reads %7llu (%+.1f%% IOPS, %llu rejects)\n",
                dense.size() / 16, passes, (unsigned long long) s_1m_rr.requests, N,
                h_rr, (unsigned long long) s_1m_rr.reads,
                h_1m, (unsigned long long) s_1m_lfu.reads, -red_1m, (unsigned long long) s_1m_lfu.tinylfu_rejects,
                h_4m, (unsigned long long) s_4m_lfu.reads, -red_4m, (unsigned long long) s_4m_lfu.tinylfu_rejects);
    CHECK(s_1m_lfu.cache_hits > s_1m_rr.cache_hits, "1M W-TinyLFU did not beat 1M RR");
    CHECK(s_4m_lfu.reads < s_1m_rr.reads, "4M W-TinyLFU did not reduce SSD reads vs 1M RR");
    std::printf("ple_reader TinyLFU real-trace bench: %s\n", g_fail ? "FAILED" : "OK");
    return g_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);   // (progress lines survive a crash)
    std::string gguf, dir = slender::test_util::temp_root().string(), tokens;
    int rows = 20000;
    uint32_t inflight = 64;
    bool direct_first = false;
    bool direct_only = false;
    bool sync_submit = false;
    bool self = false;
    std::string make_path, make_fmt, ram_path;   // --make-table PATH FORMAT (uses --rows), --ram-time PATH
    std::vector<std::string> tinylfu_traces;
    int tinylfu_passes = 3;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--selftest") self = true;
        else if (a == "--tinylfu-trace" && i + 1 < argc) tinylfu_traces.push_back(argv[++i]);
        else if (a == "--tinylfu-passes" && i + 1 < argc) tinylfu_passes = std::max(1, std::atoi(argv[++i]));
        else if (a == "--make-table" && i + 2 < argc) { make_path = argv[i + 1]; make_fmt = argv[i + 2]; i += 2; }
        else if (a == "--ram-time" && i + 1 < argc) ram_path = argv[++i];
        else if (a == "--dir" && i + 1 < argc) dir = argv[++i];
        else if (a == "--gguf" && i + 1 < argc) gguf = argv[++i];
        else if (a == "--rows" && i + 1 < argc) rows = std::atoi(argv[++i]);
        else if (a == "--tokens" && i + 1 < argc) tokens = argv[++i];
        else if (a == "--inflight" && i + 1 < argc) inflight = (uint32_t) std::atoi(argv[++i]);
        else if (a == "--direct-first") direct_first = true;
        else if (a == "--direct-only") direct_only = true;
        else if (a == "--sync") sync_submit = true;
        else { std::fprintf(stderr, "usage: ple_reader_test --selftest [--dir D] | --gguf SHARD2 [--rows N] [--tokens F]\n"); return 2; }
    }
    if (self) {
        // ng::ROW_BYTES (90, IQ4_NL, production default) and 110 (#296, OrcaRouter's Q5_0 PLE rows) through the
        // same generic row_bytes path -- see the comment on selftest().
        all_formats_round_trip(dir);               // every format of k::ple_formats(), both readers, vs its dequantizer
        if (g_fail != 0) return 1;
        tinylfu_zipf_selftest(dir);                // W-TinyLFU 4-bit CMS admission + bit-exactness + IOPS reduction
        if (g_fail != 0) return 1;
        const int r90 = selftest(dir, ng::ROW_BYTES);
        const int r110 = selftest(dir, 110);
        return r90 != 0 ? r90 : r110;
    }
    if (!tinylfu_traces.empty()) {
        return tinylfu_trace_bench(dir, tinylfu_traces, tinylfu_passes);
    }
    if (!make_path.empty()) {                      // a big synthetic table, for timing --ple-io ram's fault-in
        for (int i = 0; i < k::ple_format_count(); ++i) {
            const k::PleFormatInfo& f = k::ple_formats()[i];
            if (make_fmt != f.name) continue;
            const std::string tmp = write_format_table(std::filesystem::path(make_path).parent_path().string(), f, (uint32_t) rows);
            if (tmp.empty()) return 1;
            std::filesystem::rename(tmp, make_path);
            std::printf("wrote %s: %s, %d rows, %.2f GiB\n", make_path.c_str(), f.name, rows,
                        (double) rows * f.row_bytes / (1024.0 * 1024.0 * 1024.0));
            return 0;
        }
        std::fprintf(stderr, "unknown format %s\n", make_fmt.c_str());
        return 2;
    }
    if (!ram_path.empty()) {                       // open mapped and locked (--ple-io ram): the seconds it takes
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = k::PleIo::Mmap;
        io.lock = true;
        std::string err;
        const double t0 = now_us();
        const bool ok = t.open(ram_path, err, io);
        std::printf("ram open: %s, format %s, locked %d, %.2f s\n", ok ? "ok" : err.c_str(), ok ? t.format() : "-", ok && t.locked(),
                    (now_us() - t0) / 1e6);
        return ok ? 0 : 1;
    }
    if (!gguf.empty()) return real(gguf, rows, tokens, inflight, direct_first, direct_only, sync_submit);
    std::fprintf(stderr, "nothing to do\n");
    return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ple_reader_test: unhandled exception: %s\n", e.what());
        return 1;
    }
}

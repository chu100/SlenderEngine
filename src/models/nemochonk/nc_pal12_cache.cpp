// src/models/nemochonk/nc_pal12_cache.cpp - Phase 3B.5a: fast CPU PAL12 packing and the validated sidecar cache for
// the packed coalesced PAL12 GDP arenas.  CPU-only; no CUDA calls.
#include "nc_pal12_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <thread>

namespace slender::nemochonk {
namespace {

constexpr char kMagic[8] = {'N', 'C', 'P', 'A', 'L', '1', '2', 'C'};
constexpr uint32_t kCacheVersion = 1;
constexpr size_t kHeaderBytes = 128;
constexpr size_t kMatMetaBytes = 4 + 4 + 64 + 8 * 8;
constexpr uint64_t kKeySeed = 0x50414C3132434143ULL;   // "PAL12CAC"

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}
void put_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back((uint8_t) ((v >> (8 * i)) & 0xFFu));
}
void put_i32(std::vector<uint8_t>& out, int32_t v) { put_u32(out, (uint32_t) v); }

uint32_t get_u32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t) p[i] << (8 * i);
    return v;
}
uint64_t get_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t) p[i] << (8 * i);
    return v;
}
int32_t get_i32(const uint8_t* p) { return (int32_t) get_u32(p); }

bool seek64(std::FILE* f, uint64_t off) {
#ifdef _WIN32
    return _fseeki64(f, (__int64) off, SEEK_SET) == 0;
#else
    return fseeko(f, (off_t) off, SEEK_SET) == 0;
#endif
}

bool read_exact(std::FILE* f, void* dst, size_t bytes) {
    if (bytes == 0) return true;
    return std::fread(dst, 1, bytes, f) == bytes;
}

// Parallel range read: each worker opens its own FILE* and reads a contiguous slice.  Falls back to a single
// sequential stream when the parallel open fails.  `dst` must hold `bytes`.
bool read_range_parallel(const std::string& path, uint64_t offset, void* dst, size_t bytes) {
    if (bytes == 0) return true;
    uint8_t* d = static_cast<uint8_t*>(dst);
    const int threads = nc_load_threads();
    if (bytes < (4u << 20) || threads <= 1) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return false;
        const bool ok = seek64(f, offset) && read_exact(f, d, bytes);
        std::fclose(f);
        return ok;
    }
    const size_t chunk = 8u << 20;   // 8 MiB per fread
    const int nchunks = (int) ((bytes + chunk - 1) / chunk);
    const int nt = std::min(threads, nchunks);
    std::atomic<bool> failed{false};
    nc_parallel_chunks(nchunks, nt, [&](int b, int e, int) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) {
            failed.store(true, std::memory_order_relaxed);
            return;
        }
        for (int c = b; c < e && !failed.load(std::memory_order_relaxed); ++c) {
            const size_t off = (size_t) c * chunk;
            const size_t len = std::min(chunk, bytes - off);
            if (!seek64(f, offset + off) || !read_exact(f, d + off, len)) {
                failed.store(true, std::memory_order_relaxed);
                break;
            }
        }
        std::fclose(f);
    });
    return !failed.load();
}

// Hash of the payload, chained per layer in file order (writer and reader use the same chaining).
uint64_t payload_hash_chain(uint64_t seed, const void* data, size_t bytes) {
    return nc_hash64(data, bytes, seed);
}

}  // namespace

int nc_load_threads() {
    static int cached = -1;
    if (cached > 0) return cached;
    int n = 0;
    if (const char* e = std::getenv("SLENDER_NC_LOAD_THREADS")) {
        n = std::atoi(e);
        if (n < 1) n = 1;
        if (n > 64) n = 64;
    }
    if (n <= 0) {
        const unsigned hc = std::thread::hardware_concurrency();
        n = (hc == 0) ? 1 : (int) hc;
        if (n > 32) n = 32;
    }
    cached = n;
    return cached;
}

void nc_parallel_chunks(int n, int threads, const std::function<void(int begin, int end, int tid)>& fn) {
    if (n <= 0) return;
    if (threads < 1) threads = 1;
    if (threads > n) threads = n;
    if (threads == 1) {
        fn(0, n, 0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve((size_t) (threads - 1));
    std::exception_ptr eptr = nullptr;
    std::mutex mu;
    auto run = [&](int tid) {
        try {
            fn(n * tid / threads, n * (tid + 1) / threads, tid);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu);
            if (!eptr) eptr = std::current_exception();
        }
    };
    for (int t = 1; t < threads; ++t) pool.emplace_back(run, t);
    run(0);
    for (auto& th : pool) th.join();
    if (eptr) std::rethrow_exception(eptr);
}

void nc_parallel_copy(void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    if (bytes < (2u << 20)) {
        std::memcpy(d, s, bytes);
        return;
    }
    const size_t chunk = 1u << 20;
    const int nchunks = (int) ((bytes + chunk - 1) / chunk);
    nc_parallel_chunks(nchunks, nc_load_threads(), [&](int b, int e, int) {
        for (int c = b; c < e; ++c) {
            const size_t off = (size_t) c * chunk;
            const size_t len = std::min(chunk, bytes - off);
            std::memcpy(d + off, s + off, len);
        }
    });
}

uint64_t nc_hash64(const void* data, size_t bytes, uint64_t seed) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h0 = seed ^ 0x9E3779B97F4A7C15ULL;
    uint64_t h1 = seed ^ 0xC2B2AE3D27D4EB4FULL;
    uint64_t h2 = seed ^ 0x165667B19E3779F9ULL;
    uint64_t h3 = seed ^ 0x85EBCA77C2B2AE63ULL;
    size_t n = bytes;
    while (n >= 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p, 8);
        std::memcpy(&w1, p + 8, 8);
        std::memcpy(&w2, p + 16, 8);
        std::memcpy(&w3, p + 24, 8);
        p += 32;
        n -= 32;
        h0 = (h0 ^ w0) * 0x9E3779B185EBCA87ULL;
        h0 ^= h0 >> 29;
        h1 = (h1 ^ w1) * 0xC2B2AE3D27D4EB4FULL;
        h1 ^= h1 >> 31;
        h2 = (h2 ^ w2) * 0x165667B19E3779F9ULL;
        h2 ^= h2 >> 33;
        h3 = (h3 ^ w3) * 0x85EBCA77C2B2AE63ULL;
        h3 ^= h3 >> 27;
    }
    uint64_t h = h0 ^ (h1 * 0x9E3779B97F4A7C15ULL) ^ (h2 * 0xC2B2AE3D27D4EB4FULL) ^ (h3 * 0x165667B19E3779F9ULL);
    h ^= (uint64_t) bytes * 0x27D4EB2F165667C5ULL;
    while (n > 0) {
        h ^= *p++;
        h *= 0x100000001B3ULL;
        --n;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= h >> 33;
    return h;
}

size_t nc_pal12_layer_index_bytes(size_t n_mats) { return 16 + n_mats * kMatMetaBytes; }

// ============================================================================
// Fast multi-threaded lossless PAL12 packer.  Bitwise identical to the original single-thread encoder:
//  * histogram -> top-15 exponents (same partial_sort order / tie-break),
//  * per-row escape counts -> prefix-summed esc_off,
//  * per-row encode writing sm, packed e4 nibbles and the row's escapes at its own esc_off slice.
// Rows are independent in every phase, so row-parallelism produces the same bytes.
// ============================================================================

bool nc_pal12_pack(const uint16_t* w_bf16, int in, int out, NcPal12Host& dst, std::string& err) {
    if (w_bf16 == nullptr || in <= 0 || out <= 0 || (in % 16) != 0) {
        err = "NEMOCHONK pal12_pack: invalid shape (in must be a positive multiple of 16)";
        return false;
    }
    const size_t n = (size_t) in * (size_t) out;
    const int threads = (n >= (size_t) (1 << 20)) ? nc_load_threads() : 1;

    // 1. Histogram all 256 exponents.  Integer sums merge in any order; per-worker private tables keep it lock-free.
    int64_t hist[256] = {};
    if (threads == 1) {
        for (size_t i = 0; i < n; ++i) ++hist[(w_bf16[i] >> 7) & 0xFFu];
    } else {
        std::vector<int64_t> hists((size_t) threads * 256, 0);
        nc_parallel_chunks(out, threads, [&](int r0, int r1, int tid) {
            int64_t* h = hists.data() + (size_t) tid * 256;
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = w_bf16 + (size_t) r * (size_t) in;
                for (int c = 0; c < in; ++c) ++h[(row[c] >> 7) & 0xFFu];
            }
        });
        for (int t = 0; t < threads; ++t) {
            const int64_t* h = hists.data() + (size_t) t * 256;
            for (int e = 0; e < 256; ++e) hist[e] += h[e];
        }
    }
    // 2. Pick top-15 exponents (identical ordering rule: count desc, exponent asc).
    int order[256];
    for (int e = 0; e < 256; ++e) order[e] = e;
    std::partial_sort(order, order + 15, order + 256,
                      [&](int a, int b) { return hist[a] != hist[b] ? hist[a] > hist[b] : a < b; });
    uint8_t exp_to_code[256];
    std::memset(exp_to_code, 15, sizeof(exp_to_code));
    std::memset(dst.pal32, 0, sizeof(dst.pal32));
    for (int c = 0; c < 15; ++c) {
        const uint8_t e = (uint8_t) order[c];
        exp_to_code[e] = (uint8_t) c;
        dst.pal32[c] = ((uint32_t) e) << 23;
    }
    dst.in = in;
    dst.out = out;
    dst.sm.resize(n);
    dst.e4.assign(n >> 1, 0u);

    // 3. Per-row escape counts -> esc_off prefix sum.
    std::vector<uint32_t> row_esc((size_t) out, 0);
    if (threads == 1) {
        for (int r = 0; r < out; ++r) {
            const uint16_t* row = w_bf16 + (size_t) r * (size_t) in;
            uint32_t cnt = 0;
            for (int c = 0; c < in; ++c) cnt += (exp_to_code[(row[c] >> 7) & 0xFFu] == 15u) ? 1u : 0u;
            row_esc[(size_t) r] = cnt;
        }
    } else {
        nc_parallel_chunks(out, threads, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* row = w_bf16 + (size_t) r * (size_t) in;
                uint32_t cnt = 0;
                for (int c = 0; c < in; ++c) cnt += (exp_to_code[(row[c] >> 7) & 0xFFu] == 15u) ? 1u : 0u;
                row_esc[(size_t) r] = cnt;
            }
        });
    }
    dst.esc_off.assign((size_t) out + 1, 0u);
    uint32_t total_esc = 0;
    for (int r = 0; r < out; ++r) {
        dst.esc_off[(size_t) r] = total_esc;
        total_esc += row_esc[(size_t) r];
    }
    dst.esc_off[(size_t) out] = total_esc;
    dst.esc_col.resize(total_esc);
    dst.esc_exp.resize(total_esc);

    // 4. Encode per row: sm, low-nibble-first e4 pairs, escapes in increasing column order at the row's offset.
    auto encode_rows = [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const uint16_t* row = w_bf16 + (size_t) r * (size_t) in;
            uint8_t* sm = dst.sm.data() + (size_t) r * (size_t) in;
            uint8_t* e4 = dst.e4.data() + (((size_t) r * (size_t) in) >> 1);
            uint32_t e = dst.esc_off[(size_t) r];
            for (int c = 0; c < in; c += 2) {
                const uint16_t b0 = row[c];
                const uint16_t b1 = row[c + 1];
                const uint8_t exp0 = (uint8_t) ((b0 >> 7) & 0xFFu);
                const uint8_t exp1 = (uint8_t) ((b1 >> 7) & 0xFFu);
                const uint8_t c0 = exp_to_code[exp0];
                const uint8_t c1 = exp_to_code[exp1];
                sm[c] = (uint8_t) (((b0 >> 8) & 0x80u) | (b0 & 0x7Fu));
                sm[c + 1] = (uint8_t) (((b1 >> 8) & 0x80u) | (b1 & 0x7Fu));
                e4[c >> 1] = (uint8_t) (c0 | (uint8_t) (c1 << 4));
                if (c0 == 15u) {
                    dst.esc_col[e] = (uint32_t) c;
                    dst.esc_exp[e] = exp0;
                    ++e;
                }
                if (c1 == 15u) {
                    dst.esc_col[e] = (uint32_t) (c + 1);
                    dst.esc_exp[e] = exp1;
                    ++e;
                }
            }
        }
    };
    if (threads == 1) {
        encode_rows(0, out);
    } else {
        nc_parallel_chunks(out, threads, [&](int r0, int r1, int) { encode_rows(r0, r1); });
    }
    return true;
}

// ============================================================================
// Sidecar cache writer / reader
// ============================================================================

NcPal12CacheWriter::NcPal12CacheWriter() = default;
NcPal12CacheWriter::~NcPal12CacheWriter() { abandon(); }

bool NcPal12CacheWriter::open(const std::string& path, const std::vector<uint8_t>& key, uint32_t expected_layers,
                              std::string& err) {
    abandon();
    if (expected_layers == 0) {
        err = "PAL12 cache: nothing to write";
        return false;
    }
    path_ = path;
    tmp_path_ = path + ".tmp";
    key_ = key;
    expected_layers_ = expected_layers;
    layers_added_ = 0;
    payload_hash_ = 0;
    payload_bytes_ = 0;
    index_.clear();
    std::FILE* f = std::fopen(tmp_path_.c_str(), "wb");
    if (f == nullptr) {
        err = "PAL12 cache: cannot create " + tmp_path_;
        return false;
    }
    file_ = f;
    // Header placeholder (patched by finish()) + key bytes.
    std::vector<uint8_t> hdr(kHeaderBytes, 0);
    std::memcpy(hdr.data(), kMagic, 8);
    for (size_t i = 0; i < 8; ++i) hdr[8 + i] = (uint8_t) ((kCacheVersion >> (8 * i)) & 0xFFu);  // version at 8 (u32)
    hdr[12] = (uint8_t) (kHeaderBytes & 0xFFu);
    hdr[13] = (uint8_t) ((kHeaderBytes >> 8) & 0xFFu);
    hdr[14] = (uint8_t) ((kHeaderBytes >> 16) & 0xFFu);
    hdr[15] = (uint8_t) ((kHeaderBytes >> 24) & 0xFFu);
    const uint64_t key_bytes = (uint64_t) key_.size();
    const uint64_t key_hash = nc_hash64(key_.data(), key_.size(), kKeySeed);
    for (size_t i = 0; i < 8; ++i) {
        hdr[16 + i] = (uint8_t) ((key_bytes >> (8 * i)) & 0xFFu);
        hdr[24 + i] = (uint8_t) ((key_hash >> (8 * i)) & 0xFFu);
    }
    if (std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size() ||
        (!key_.empty() && std::fwrite(key_.data(), 1, key_.size(), f) != key_.size())) {
        err = "PAL12 cache: header write failed (" + tmp_path_ + ")";
        abandon();
        return false;
    }
    return true;
}

bool NcPal12CacheWriter::add_layer(const NcPal12LayerMeta& meta, const void* arena, size_t arena_bytes,
                                   std::string& err) {
    if (file_ == nullptr) {
        err = "PAL12 cache: writer not open";
        return false;
    }
    if (layers_added_ >= expected_layers_) {
        err = "PAL12 cache: too many layers";
        return false;
    }
    if (arena == nullptr || arena_bytes == 0 || arena_bytes != meta.arena_bytes || meta.mats.empty()) {
        err = "PAL12 cache: bad layer payload";
        return false;
    }
    // Index record.
    put_u64(index_, (uint64_t) meta.arena_bytes);
    put_u32(index_, (uint32_t) meta.mats.size());
    put_u32(index_, 0u);
    for (const NcPal12MatMeta& mm : meta.mats) {
        put_i32(index_, mm.in);
        put_i32(index_, mm.out);
        for (int i = 0; i < 16; ++i) put_u32(index_, mm.pal32[i]);
        put_u64(index_, mm.sm_off);
        put_u64(index_, mm.e4_off);
        put_u64(index_, mm.pal_off);
        put_u64(index_, mm.off_off);
        put_u64(index_, mm.col_off);
        put_u64(index_, mm.exp_off);
        put_u64(index_, mm.esc_col_count);
        put_u64(index_, mm.esc_exp_count);
    }
    if (std::fwrite(arena, 1, arena_bytes, static_cast<std::FILE*>(file_)) != arena_bytes) {
        err = "PAL12 cache: payload write failed (" + tmp_path_ + ")";
        return false;
    }
    payload_hash_ = payload_hash_chain(payload_hash_, arena, arena_bytes);
    payload_bytes_ += (uint64_t) arena_bytes;
    ++layers_added_;
    return true;
}

bool NcPal12CacheWriter::finish(std::string& err) {
    if (file_ == nullptr) {
        err = "PAL12 cache: writer not open";
        return false;
    }
    if (layers_added_ != expected_layers_) {
        err = "PAL12 cache: incomplete layer set";
        abandon();
        return false;
    }
    std::FILE* f = static_cast<std::FILE*>(file_);
    const uint64_t payload_start = (uint64_t) kHeaderBytes + (uint64_t) key_.size();
    const uint64_t index_offset = payload_start + payload_bytes_;
    const uint64_t index_bytes = (uint64_t) index_.size();
    if (std::fwrite(index_.data(), 1, index_.size(), f) != index_.size()) {
        err = "PAL12 cache: index write failed (" + tmp_path_ + ")";
        abandon();
        return false;
    }
    std::vector<uint8_t> hdr(kHeaderBytes, 0);
    std::memcpy(hdr.data(), kMagic, 8);
    auto put = [&](size_t off, uint64_t v) {
        for (size_t i = 0; i < 8; ++i) hdr[off + i] = (uint8_t) ((v >> (8 * i)) & 0xFFu);
    };
    for (size_t i = 0; i < 4; ++i) hdr[8 + i] = (uint8_t) ((kCacheVersion >> (8 * i)) & 0xFFu);
    for (size_t i = 0; i < 4; ++i) hdr[12 + i] = (uint8_t) ((kHeaderBytes >> (8 * i)) & 0xFFu);
    put(16, (uint64_t) key_.size());
    put(24, nc_hash64(key_.data(), key_.size(), kKeySeed));
    put(32, payload_bytes_);
    put(40, payload_hash_);
    put(48, index_offset);
    put(56, index_bytes);
    for (size_t i = 0; i < 4; ++i) hdr[64 + i] = (uint8_t) ((layers_added_ >> (8 * i)) & 0xFFu);
    if (!seek64(f, 0) || std::fwrite(hdr.data(), 1, hdr.size(), f) != hdr.size() || std::fflush(f) != 0) {
        err = "PAL12 cache: header patch failed (" + tmp_path_ + ")";
        abandon();
        return false;
    }
    std::fclose(f);
    file_ = nullptr;
    // Atomic replace of an existing cache (remove target first; a crash between the two only loses the cache).
    std::error_code ec;
    std::filesystem::remove(path_, ec);
    ec.clear();
    std::filesystem::rename(tmp_path_, path_, ec);
    if (ec) {
        err = "PAL12 cache: cannot rename " + tmp_path_ + " -> " + path_ + ": " + ec.message();
        std::filesystem::remove(tmp_path_, ec);
        return false;
    }
    return true;
}

void NcPal12CacheWriter::abandon() {
    if (file_ != nullptr) {
        std::fclose(static_cast<std::FILE*>(file_));
        file_ = nullptr;
    }
    if (!tmp_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(tmp_path_, ec);
    }
    tmp_path_.clear();
    path_.clear();
    key_.clear();
    index_.clear();
    expected_layers_ = 0;
    layers_added_ = 0;
    payload_hash_ = 0;
    payload_bytes_ = 0;
}

NcPal12CacheReader::NcPal12CacheReader() = default;
NcPal12CacheReader::~NcPal12CacheReader() = default;

bool NcPal12CacheReader::open(const std::string& path, const std::vector<uint8_t>& key, uint32_t expected_layers,
                              std::string& err) {
    path_ = path;
    layers_.clear();
    payload_.clear();
    payload_bytes_ = 0;
    payload_hash_ = 0;
    payload_off_ = 0;
    layers_total_ = 0;
    if (expected_layers == 0) {
        err = "PAL12 cache: no expected layers";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "PAL12 cache: not found (" + path + ")";
        return false;
    }
    uint64_t fsize = 0;
    std::error_code ec;
    const auto fsz = std::filesystem::file_size(path, ec);
    if (ec) {
        std::fclose(f);
        err = "PAL12 cache: cannot size " + path;
        return false;
    }
    fsize = (uint64_t) fsz;
    bool ok = false;
    do {
        if (fsize < kHeaderBytes) {
            err = "PAL12 cache: file too short";
            break;
        }
        uint8_t hdr[kHeaderBytes];
        if (!read_exact(f, hdr, sizeof(hdr))) {
            err = "PAL12 cache: header read failed";
            break;
        }
        if (std::memcmp(hdr, kMagic, 8) != 0) {
            err = "PAL12 cache: bad magic";
            break;
        }
        const uint32_t version = get_u32(hdr + 8);
        const uint32_t header_bytes = get_u32(hdr + 12);
        if (version != kCacheVersion) {
            err = "PAL12 cache: version mismatch";
            break;
        }
        if (header_bytes != kHeaderBytes) {
            err = "PAL12 cache: header size mismatch";
            break;
        }
        const uint64_t key_bytes = get_u64(hdr + 16);
        const uint64_t key_hash = get_u64(hdr + 24);
        const uint64_t payload_bytes = get_u64(hdr + 32);
        const uint64_t payload_hash = get_u64(hdr + 40);
        const uint64_t index_offset = get_u64(hdr + 48);
        const uint64_t index_bytes = get_u64(hdr + 56);
        const uint32_t layer_count = get_u32(hdr + 64);
        if (key_bytes != (uint64_t) key.size()) {
            err = "PAL12 cache: key length mismatch (stale cache)";
            break;
        }
        if (key_hash != nc_hash64(key.data(), key.size(), kKeySeed)) {
            err = "PAL12 cache: key hash mismatch (stale cache)";
            break;
        }
        if (layer_count != expected_layers) {
            err = "PAL12 cache: layer count mismatch (stale cache)";
            break;
        }
        const uint64_t payload_start = (uint64_t) kHeaderBytes + key_bytes;
        if (index_offset != payload_start + payload_bytes || index_offset > fsize ||
            index_bytes > fsize - index_offset || index_offset + index_bytes != fsize) {
            err = "PAL12 cache: layout/size mismatch";
            break;
        }
        std::vector<uint8_t> key_on_disk((size_t) key_bytes);
        if (!key_on_disk.empty() && !read_exact(f, key_on_disk.data(), key_on_disk.size())) {
            err = "PAL12 cache: key read failed";
            break;
        }
        if (!key_on_disk.empty() && std::memcmp(key_on_disk.data(), key.data(), key.size()) != 0) {
            err = "PAL12 cache: key bytes mismatch (stale cache)";
            break;
        }
        std::vector<uint8_t> idx((size_t) index_bytes);
        if (!idx.empty() && (!seek64(f, index_offset) || !read_exact(f, idx.data(), idx.size()))) {
            err = "PAL12 cache: index read failed";
            break;
        }
        // Parse the index and validate every offset against its layer arena.
        std::vector<LayerRead> layers;
        layers.reserve(layer_count);
        size_t pos = 0;
        uint64_t sum_arena = 0;
        bool index_ok = true;
        for (uint32_t li = 0; li < layer_count && index_ok; ++li) {
            if (pos + 16 > idx.size()) { index_ok = false; break; }
            LayerRead lr;
            lr.meta.arena_bytes = get_u64(idx.data() + pos);
            const uint32_t n_mats = get_u32(idx.data() + pos + 8);
            pos += 16;
            if (n_mats == 0 || n_mats > 64 || pos + (size_t) n_mats * kMatMetaBytes > idx.size()) {
                index_ok = false;
                break;
            }
            lr.meta.mats.resize(n_mats);
            const uint64_t ab = lr.meta.arena_bytes;
            for (uint32_t mi = 0; mi < n_mats && index_ok; ++mi) {
                const uint8_t* q = idx.data() + pos;
                NcPal12MatMeta& mm = lr.meta.mats[mi];
                mm.in = get_i32(q);
                mm.out = get_i32(q + 4);
                for (int i = 0; i < 16; ++i) mm.pal32[i] = get_u32(q + 8 + 4 * i);
                mm.sm_off = get_u64(q + 72);
                mm.e4_off = get_u64(q + 80);
                mm.pal_off = get_u64(q + 88);
                mm.off_off = get_u64(q + 96);
                mm.col_off = get_u64(q + 104);
                mm.exp_off = get_u64(q + 112);
                mm.esc_col_count = get_u64(q + 120);
                mm.esc_exp_count = get_u64(q + 128);
                pos += kMatMetaBytes;
                if (mm.in <= 0 || mm.out <= 0 || (mm.in % 16) != 0 || mm.esc_col_count != mm.esc_exp_count ||
                    mm.esc_col_count > (uint64_t) mm.in * (uint64_t) mm.out) {
                    index_ok = false;
                    break;
                }
                const uint64_t n_elem = (uint64_t) mm.in * (uint64_t) mm.out;
                if (ab == 0 || mm.sm_off + n_elem > ab || mm.e4_off + (n_elem >> 1) > ab ||
                    mm.pal_off + 64 > ab || mm.off_off + (uint64_t) (mm.out + 1) * 4 > ab ||
                    mm.col_off + mm.esc_col_count * 4 > ab || mm.exp_off + mm.esc_exp_count > ab) {
                    index_ok = false;
                    break;
                }
            }
            if (!index_ok) break;
            lr.payload_off = (size_t) sum_arena;
            sum_arena += lr.meta.arena_bytes;
            if (sum_arena > payload_bytes) { index_ok = false; break; }
            layers.push_back(std::move(lr));
        }
        if (!index_ok || pos != idx.size() || sum_arena != payload_bytes) {
            err = "PAL12 cache: index corrupt";
            break;
        }
        layers_ = std::move(layers);
        layers_total_ = layer_count;
        payload_bytes_ = payload_bytes;
        payload_hash_ = payload_hash;
        payload_off_ = payload_start;
        ok = true;
    } while (false);
    std::fclose(f);
    return ok;
}

bool NcPal12CacheReader::load_payload(std::string& err) {
    payload_.clear();
    if (layers_total_ == 0 || payload_bytes_ == 0 || payload_off_ == 0) {
        err = "PAL12 cache: reader not open";
        return false;
    }
    if (payload_bytes_ > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "PAL12 cache: payload too large";
        return false;
    }
    payload_.resize((size_t) payload_bytes_);
    if (!read_range_parallel(path_, payload_off_, payload_.data(), (size_t) payload_bytes_)) {
        payload_.clear();
        err = "PAL12 cache: payload read failed";
        return false;
    }
    // Checksum: chained per layer in file order (same construction as the writer).
    uint64_t h = 0;
    for (const LayerRead& lr : layers_) {
        h = payload_hash_chain(h, payload_.data() + lr.payload_off, (size_t) lr.meta.arena_bytes);
    }
    if (h != payload_hash_) {
        payload_.clear();
        char buf[160];
        std::snprintf(buf, sizeof(buf), "PAL12 cache: payload checksum mismatch (got %016llx want %016llx, %llu bytes)",
                      (unsigned long long) h, (unsigned long long) payload_hash_, (unsigned long long) payload_bytes_);
        err = buf;
        return false;
    }
    return true;
}

}  // namespace slender::nemochonk

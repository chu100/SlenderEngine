// src/memory/blob_store.cu - the blob cache of src/memory/blob_store.hpp, moved verbatim out of
// src/qwen35/q36_engine.cu (MR-5).
#include "memory/blob_store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "memory/detail.hpp"

namespace slender::memory::blobcache {

using slender::models::expert_blob;
using slender::models::kMmqTail;
using slender::models::Layer;

constexpr size_t kHeader = 4096;   // the key, then zeros; the arena starts page-aligned after it

static std::string file_key(const std::string& model, size_t host, int64_t ne, const std::vector<std::pair<size_t, size_t>>& layers) {
    std::string k = "slender q36 blob cache v1\nmodel " + model + "\n";
#ifdef _WIN32
    WIN32_FILE_ATTRIBUTE_DATA a{};
    if (GetFileAttributesExA(model.c_str(), GetFileExInfoStandard, &a)) {
        const uint64_t sz = ((uint64_t) a.nFileSizeHigh << 32) | a.nFileSizeLow;
        const uint64_t mt = ((uint64_t) a.ftLastWriteTime.dwHighDateTime << 32) | a.ftLastWriteTime.dwLowDateTime;
        k += "size " + std::to_string(sz) + " mtime " + std::to_string(mt) + "\n";
    }
#else
    struct stat st{};
    if (stat(model.c_str(), &st) == 0) k += "size " + std::to_string((uint64_t) st.st_size) + " mtime " + std::to_string((uint64_t) st.st_mtime) + "\n";
#endif
    k += "arena " + std::to_string(host) + " experts " + std::to_string(ne) + " tail " + std::to_string(kMmqTail) + "\n";
    for (const auto& [stride, bytes] : layers) k += std::to_string(stride) + "/" + std::to_string(bytes) + " ";
    k += "\n";
    return k;
}

static bool header_matches(const std::string& path, const std::string& key, size_t total) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::string h(kHeader, '\0');
    const bool ok = std::fread(h.data(), 1, kHeader, f) == kHeader;
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const int64_t sz = _ftelli64(f);
#else
    fseeko(f, 0, SEEK_END);
    const int64_t sz = (int64_t) ftello(f);
#endif
    std::fclose(f);
    return ok && sz == (int64_t) total && h.compare(0, key.size(), key) == 0 && h[key.size()] == '\0';
}

// write the arena the malloc path would have built, in the same order, to path (via a temporary file)
static bool build(const std::string& path, const std::string& key, const std::vector<Layer*>& layers, int64_t ne,
                  std::string& err) {
    const std::string tmp = path + ".part";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        err = "cannot create " + tmp;
        return false;
    }
    std::vector<uint8_t> buf;
    buf.reserve((size_t) 64 << 20);
    auto flush = [&]() -> bool {
        const bool ok = buf.empty() || std::fwrite(buf.data(), 1, buf.size(), f) == buf.size();
        buf.clear();
        return ok;
    };
    std::vector<uint8_t> head(kHeader, 0);
    std::memcpy(head.data(), key.data(), key.size());
    bool ok = std::fwrite(head.data(), 1, kHeader, f) == kHeader;
    for (const Layer* L : layers) {
        std::vector<uint8_t> blob(L->stride, 0);
        for (int64_t e = 0; e < ne && ok; ++e) {
            std::fill(blob.begin(), blob.end(), 0);
            expert_blob(*L, e, blob.data());
            buf.insert(buf.end(), blob.begin(), blob.end());
            if (buf.size() >= ((size_t) 64 << 20)) ok = flush();
        }
        buf.insert(buf.end(), kMmqTail, 0);
    }
    ok = ok && flush();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) {
        std::remove(tmp.c_str());
        err = "writing " + tmp + " failed (disk full?)";
        return false;
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        err = "cannot rename " + tmp + " to " + path;
        return false;
    }
    return true;
}

static bool map(const std::string& path, size_t total, Map& out, std::string& err) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + path;
        return false;
    }
    HANDLE mh = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(h);   // the mapping keeps the file open
    if (!mh) {
        err = "CreateFileMapping failed for " + path;
        return false;
    }
    const uint8_t* base = (const uint8_t*) MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mh);  // the view keeps the mapping alive for the process's lifetime
    if (!base) {
        err = "MapViewOfFile failed for " + path;
        return false;
    }
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open " + path;
        return false;
    }
    void* p = mmap(nullptr, total, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        err = "mmap failed for " + path;
        return false;
    }
    const uint8_t* base = (const uint8_t*) p;
#endif
    out.base = base + kHeader;
    out.size = total - kHeader;
    return true;
}

// the arena for `layers` (each L->stride * ne + kMmqTail), mapped from the cache file; false + why to keep the malloc
bool arena(const std::string& model, const std::vector<Layer*>& layers, int64_t ne, size_t host, Map& out,
                  std::string& why) {
    const char* env = std::getenv("SLENDER_Q36_BLOB_CACHE");
    if (env && std::strcmp(env, "0") == 0) {
        why = "SLENDER_Q36_BLOB_CACHE=0";
        return false;
    }
    const std::string path = env && *env ? std::string(env) : model + ".q36blobs";
    std::vector<std::pair<size_t, size_t>> geo;
    for (const Layer* L : layers) geo.emplace_back(L->stride, L->L.bytes);
    const std::string key = file_key(model, host, ne, geo);
    if (key.size() >= kHeader) {
        why = "cache key too long";
        return false;
    }
    const size_t total = kHeader + host;
    if (!header_matches(path, key, total)) {
        const auto t0 = Clock::now();
        std::fprintf(stderr, "slenderengine: writing the expert blob cache %s (%.2f GiB, once per model file)...\n",
                     path.c_str(), (double) host / (1 << 30));
        if (!build(path, key, layers, ne, why)) return false;
        std::fprintf(stderr, "slenderengine: expert blob cache written in %.1f s\n", ms_since(t0) / 1000.0);
    }
    if (!map(path, total, out, why)) return false;
    std::fprintf(stderr, "slenderengine: experts mapped from %s (file-backed: cold pages can leave RAM and come back from "
                 "the SSD)\n", path.c_str());
    return true;
}

}  // namespace slender::memory::blobcache

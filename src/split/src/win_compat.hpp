// Cross-platform OS compatibility helpers for src/split (Linux POSIX and native Windows MSVC).
#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <io.h>
#  include <malloc.h>
#  include <sys/stat.h>
#else
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#include "fnx_ns.hpp"
namespace FNX_NS {

inline int fnx_setenv(const char* name, const char* value, int overwrite) {
    if (!name || !value) return -1;
#if defined(_WIN32)
    if (!overwrite) {
        const char* cur = std::getenv(name);
        if (cur != nullptr) return 0;
    }
    return _putenv_s(name, value) == 0 ? 0 : -1;
#else
    return ::setenv(name, value, overwrite);
#endif
}

inline int fnx_unsetenv(const char* name) {
    if (!name) return -1;
#if defined(_WIN32)
    return _putenv_s(name, "") == 0 ? 0 : -1;
#else
    return ::unsetenv(name);
#endif
}

inline bool fnx_file_readable(const char* path) {
    if (!path) return false;
#if defined(_WIN32)
    return _access(path, 4) == 0;
#else
    return ::access(path, R_OK) == 0;
#endif
}

inline bool fnx_file_size_from_fp(std::FILE* f, uint64_t& out_size) {
    out_size = 0;
    if (!f) return false;
#if defined(_WIN32)
    struct __stat64 st{};
    if (_fstat64(_fileno(f), &st) != 0 || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
#else
    struct stat st{};
    if (::fstat(::fileno(f), &st) != 0 || st.st_size < 0) return false;
    out_size = static_cast<uint64_t>(st.st_size);
    return true;
#endif
}

inline void* fnx_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0) size = alignment;
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    void* p = nullptr;
    if (::posix_memalign(&p, alignment, size) != 0) return nullptr;
    return p;
#endif
}

inline void fnx_aligned_free(void* p) {
    if (!p) return;
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

inline bool fnx_mul_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max)() / a) return true;
    *out = a * b;
    return false;
}

inline bool fnx_add_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > (std::numeric_limits<uint64_t>::max)() - a) return true;
    *out = a + b;
    return false;
}

inline int64_t fnx_avail_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!GlobalMemoryStatusEx(&ms)) return -1;
    return static_cast<int64_t>(ms.ullAvailPhys);
#else
    std::FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f)) {
        if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
    }
    std::fclose(f);
    return kb < 0 ? -1 : kb * 1024LL;
#endif
}

// RAII read-only memory-mapped file supporting >4 GiB files on both Windows and POSIX.
struct FnxMmap {
    void* data = nullptr;
    size_t size = 0;
    std::string path;

    FnxMmap() = default;
    ~FnxMmap() { close(); }

    FnxMmap(const FnxMmap&) = delete;
    FnxMmap& operator=(const FnxMmap&) = delete;

    FnxMmap(FnxMmap&& o) noexcept
        : data(o.data),
          size(o.size),
          path(std::move(o.path))
#if defined(_WIN32)
          , file_(o.file_),
          mapping_(o.mapping_)
#else
          , fd_(o.fd_)
#endif
    {
        o.data = nullptr;
        o.size = 0;
#if defined(_WIN32)
        o.file_ = INVALID_HANDLE_VALUE;
        o.mapping_ = nullptr;
#else
        o.fd_ = -1;
#endif
    }

    FnxMmap& operator=(FnxMmap&& o) noexcept {
        if (this != &o) {
            close();
            data = o.data;
            size = o.size;
            path = std::move(o.path);
            o.data = nullptr;
            o.size = 0;
#if defined(_WIN32)
            file_ = o.file_;
            mapping_ = o.mapping_;
            o.file_ = INVALID_HANDLE_VALUE;
            o.mapping_ = nullptr;
#else
            fd_ = o.fd_;
            o.fd_ = -1;
#endif
        }
        return *this;
    }

    bool open(const std::string& file_path, std::string& err, bool shared = true) {
        close();
        err.clear();
        path = file_path;
#if defined(_WIN32)
        (void) shared;
        file_ = CreateFileA(file_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            err = "cannot open " + file_path + " (win32 error " + std::to_string(GetLastError()) + ")";
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(file_, &li) || li.QuadPart < 0) {
            err = "cannot stat " + file_path + " (win32 error " + std::to_string(GetLastError()) + ")";
            close();
            return false;
        }
        const uint64_t fsize = static_cast<uint64_t>(li.QuadPart);
        if (fsize > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "file too large to map: " + file_path;
            close();
            return false;
        }
        size = static_cast<size_t>(fsize);
        if (size == 0) {
            return true;
        }
        mapping_ = CreateFileMappingA(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            err = "CreateFileMappingA failed for " + file_path + " (win32 error " + std::to_string(GetLastError()) + ")";
            close();
            return false;
        }
        data = MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!data) {
            err = "MapViewOfFile failed for " + file_path + " (win32 error " + std::to_string(GetLastError()) + ")";
            close();
            return false;
        }
        return true;
#else
        fd_ = ::open(file_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            err = "cannot open " + file_path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size < 0) {
            err = "cannot stat " + file_path + ": " + std::strerror(errno);
            close();
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        if (size == 0) {
            return true;
        }
        void* p = ::mmap(nullptr, size, PROT_READ, shared ? MAP_SHARED : MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            err = "mmap failed for " + file_path + ": " + std::strerror(errno);
            close();
            return false;
        }
        data = p;
        return true;
#endif
    }

    void close() noexcept {
#if defined(_WIN32)
        if (data) {
            UnmapViewOfFile(data);
            data = nullptr;
        }
        if (mapping_) {
            CloseHandle(mapping_);
            mapping_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (data && size > 0) {
            ::munmap(data, size);
            data = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        size = 0;
    }

private:
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace fnx

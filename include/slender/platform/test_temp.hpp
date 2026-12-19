#pragma once
// include/slender/platform/test_temp.hpp - Cross-platform per-process unique temporary path helper for unit tests.
// Avoids fixed-filename collisions under parallel ctest runs and prevents uncaught temp_directory_path()
// exceptions on Windows MSVC (0xc0000409).

#include <atomic>
#include <cstdio>
#include <filesystem>
#include <string>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace slender::test_util {

inline long long current_pid() {
#if defined(_WIN32)
    return (long long) _getpid();
#else
    return (long long) ::getpid();
#endif
}

inline std::filesystem::path temp_root() {
    std::error_code ec;
    std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    if (ec || base.empty()) {
        ec.clear();
        base = std::filesystem::current_path(ec);
        if (ec || base.empty()) base = std::filesystem::path(".");
    }
    return base;
}

inline std::string unique_tag() {
    static std::atomic<unsigned long long> seq{0};
    const unsigned long long n = seq.fetch_add(1, std::memory_order_relaxed);
    return std::to_string(current_pid()) + "_" + std::to_string(n);
}

inline std::filesystem::path unique_temp_path(const std::string& prefix, const std::string& suffix = {}) {
    return temp_root() / (prefix + "_" + unique_tag() + suffix);
}

}  // namespace slender::test_util

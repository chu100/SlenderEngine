#pragma once
// SlenderEngine runtime environment helper:
//   - Accepts SLENDER_<NAME> as the canonical public env var prefix, with transparent
//     backwards-compatible fallback to legacy STRATA_<NAME>.
//   - propagate_slender_env() mirrors any user-set SLENDER_* variable to STRATA_* once at
//     startup so internal engine/kernel lookups honor SLENDER_* everywhere (SLENDER_* wins).
//   - env_verbose() / set_verbose() gates verbose internal tuning logs behind --verbose or
//     SLENDER_VERBOSE=1 so normal startup output stays clean and free of internal knob noise.

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
extern char** environ;
#endif

namespace slender {

inline std::atomic<int>& verbose_state() {
    static std::atomic<int> st{-1};   // -1 = uninitialized, 0 = quiet, 1 = verbose
    return st;
}

inline void env_set_raw(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

inline void set_verbose(bool on) {
    verbose_state().store(on ? 1 : 0, std::memory_order_release);
    env_set_raw("SLENDER_VERBOSE", on ? "1" : "0");
}

inline bool env_truthy(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "OFF") != 0;
}

inline const char* env_get(const char* suffix) {
    if (suffix == nullptr || suffix[0] == '\0') return nullptr;
    std::string k = std::string("SLENDER_") + suffix;
    if (const char* v = std::getenv(k.c_str()); v != nullptr && v[0] != '\0') return v;
    k = std::string("STRATA_") + suffix;
    if (const char* v = std::getenv(k.c_str()); v != nullptr && v[0] != '\0') return v;
    return nullptr;
}

inline bool env_verbose() {
    int st = verbose_state().load(std::memory_order_acquire);
    if (st >= 0) return st != 0;
    const bool v = env_truthy(env_get("VERBOSE"));
    verbose_state().store(v ? 1 : 0, std::memory_order_release);
    return v;
}

// Mirror every SLENDER_<X>=<V> in the process environment to STRATA_<X>=<V> (SLENDER_* wins).
// Call once at process startup before defaults or kernels read std::getenv().
inline void propagate_slender_env() {
    constexpr const char* kPrefix = "SLENDER_";
    constexpr size_t kPrefixLen = 8;
    std::vector<std::pair<std::string, std::string>> pairs;
#if defined(_WIN32)
    LPCH env_block = GetEnvironmentStringsA();
    if (env_block != nullptr) {
        for (const char* p = env_block; *p != '\0'; p += std::strlen(p) + 1) {
            if (std::strncmp(p, kPrefix, kPrefixLen) == 0) {
                const char* eq = std::strchr(p, '=');
                if (eq != nullptr && eq > p + kPrefixLen) {
                    pairs.emplace_back(std::string(p + kPrefixLen, (size_t) (eq - (p + kPrefixLen))),
                                       std::string(eq + 1));
                }
            }
        }
        FreeEnvironmentStringsA(env_block);
    }
#else
    if (environ != nullptr) {
        for (char** ep = environ; *ep != nullptr; ++ep) {
            const char* p = *ep;
            if (std::strncmp(p, kPrefix, kPrefixLen) == 0) {
                const char* eq = std::strchr(p, '=');
                if (eq != nullptr && eq > p + kPrefixLen) {
                    pairs.emplace_back(std::string(p + kPrefixLen, (size_t) (eq - (p + kPrefixLen))),
                                       std::string(eq + 1));
                }
            }
        }
    }
#endif
    for (const auto& kv : pairs) {
        if (kv.first == "VERBOSE") {
            set_verbose(env_truthy(kv.second.c_str()));
            continue;
        }
        env_set_raw((std::string("STRATA_") + kv.first).c_str(), kv.second.c_str());
    }
}

}  // namespace slender

// pin_budget_test: the pinned-memory headroom (include/slender/core/pin_budget.hpp) with the simulated ceiling.
// Needs a GPU for the pinned calls; without one it prints SKIP and passes.
#include "slender/core/pin_budget.hpp"
#include "slender/core/device.hpp"
#include "slender/core/pinned.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

#ifdef _WIN32
#define SETENV(k, v) _putenv_s(k, v)
#else
#define SETENV(k, v) setenv(k, v, 1)
#endif

static void test_pin_reserve_windows_hip_math() {
    using namespace slender::core::pin_detail;
    // Windows HIP default: 512 + 128 MiB (replaces old 0 MiB bug)
    {
        const auto p = resolve_pin_reserve_mib(/*is_windows=*/true, /*is_hip=*/true, false, 0, false);
        CHECK(p.soft_mib == 512 && p.hard_mib == 128);
    }
    // Windows CUDA default: unchanged 640 + 160 MiB
    {
        const auto p = resolve_pin_reserve_mib(/*is_windows=*/true, /*is_hip=*/false, false, 0, false);
        CHECK(p.soft_mib == 640 && p.hard_mib == 160);
    }
    // Linux without sim ceiling: 0 + 0 MiB
    {
        const auto p_hip = resolve_pin_reserve_mib(/*is_windows=*/false, /*is_hip=*/true, false, 0, false);
        const auto p_cu = resolve_pin_reserve_mib(/*is_windows=*/false, /*is_hip=*/false, false, 0, false);
        CHECK(p_hip.soft_mib == 0 && p_hip.hard_mib == 0);
        CHECK(p_cu.soft_mib == 0 && p_cu.hard_mib == 0);
    }
    // Linux with sim ceiling active
    {
        const auto p_hip = resolve_pin_reserve_mib(/*is_windows=*/false, /*is_hip=*/true, false, 0, true);
        const auto p_cu = resolve_pin_reserve_mib(/*is_windows=*/false, /*is_hip=*/false, false, 0, true);
        CHECK(p_hip.soft_mib == 512 && p_hip.hard_mib == 128);
        CHECK(p_cu.soft_mib == 640 && p_cu.hard_mib == 160);
    }
    // Explicit override (0 disables; small value respects 64 MiB hard floor)
    {
        const auto p0 = resolve_pin_reserve_mib(true, true, true, 0, false);
        const auto p32 = resolve_pin_reserve_mib(true, true, true, 32, false);
        CHECK(p0.soft_mib == 0 && p0.hard_mib == 0);
        CHECK(p32.soft_mib == 32 && p32.hard_mib == 64);
    }
}

static void test_dxgi_current_usage_clamp_math() {
    using slender::core::clamp_wddm_dxgi_free_bytes;
    constexpr uint64_t MiB = 1ull << 20;
    // Budget=0 -> hip_free unchanged
    CHECK(clamp_wddm_dxgi_free_bytes(6000 * MiB, 8192 * MiB, 0, 0) == 6000 * MiB);
    // Exact match: hip_free - (total - Budget) == Budget - CurrentUsage
    CHECK(clamp_wddm_dxgi_free_bytes(6000 * MiB, 8192 * MiB, 7168 * MiB, 2192 * MiB) == 4976 * MiB);
    // CurrentUsage tighter (Chrome/Discord/PAL driver overhead): clamp to Budget - CurrentUsage
    CHECK(clamp_wddm_dxgi_free_bytes(6000 * MiB, 8192 * MiB, 7168 * MiB, 2600 * MiB) == 4568 * MiB);
    // hip_free tighter: clamp to hip_free - (total - Budget)
    CHECK(clamp_wddm_dxgi_free_bytes(5000 * MiB, 8192 * MiB, 7168 * MiB, 2000 * MiB) == 3976 * MiB);
    // Budget >= total still honors CurrentUsage clamp
    CHECK(clamp_wddm_dxgi_free_bytes(7000 * MiB, 8192 * MiB, 8192 * MiB, 1500 * MiB) == 6692 * MiB);
    // Underflow safety: CurrentUsage >= Budget -> 0; hip_free <= withheld -> 0
    CHECK(clamp_wddm_dxgi_free_bytes(6000 * MiB, 8192 * MiB, 7168 * MiB, 7500 * MiB) == 0);
    CHECK(clamp_wddm_dxgi_free_bytes(500 * MiB, 8192 * MiB, 7168 * MiB, 1000 * MiB) == 0);
}

static void test_win_hip_alias_3431_detection() {
    using namespace slender::core;
    constexpr uint64_t gran = 64ull << 10;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t top = 0x00007FFFFFFEFFFFull;
    const void* fake_host = (const void*) 0x10000000ull;

    // 1. Clean free alias with sub-granule start aligns down to granule boundary a0
    {
        std::vector<WinHipAliasRegion> map = {
            {0x20000000ull, 8 * MiB, 0x20000000ull, WinHipAliasState::Free, WinHipAliasMemType::Other},
        };
        auto query = [&](uint64_t addr, WinHipAliasRegion& out) -> bool {
            for (const auto& r : map) {
                if (addr >= r.base && addr < r.base + r.size) { out = r; return true; }
            }
            return false;
        };
        std::vector<std::pair<uint64_t, uint64_t>> reserved;
        auto reserve = [&](uint64_t b, uint64_t len, void*& ptr, unsigned long&) -> bool {
            reserved.emplace_back(b, len);
            ptr = (void*) (uintptr_t) b;
            return true;
        };
        std::vector<void*> released;
        auto release = [&](void* p) { released.push_back(p); };
        std::vector<void*> claims;
        std::string why;
        const bool ok = win_hip_alias_check_regions(
            fake_host, 0x20004000ull, 2 * MiB, gran, top, 0, 0, 0, 0, {},
            query, reserve, release, claims, why);
        CHECK(ok);
        CHECK(why.empty());
        CHECK(claims.size() == 1 && reserved.size() == 1);
        CHECK(reserved[0].first == 0x20000000ull);
        CHECK(reserved[0].second == (2 * MiB + 0x4000ull));
        CHECK(released.empty());
    }

    // 2. Collision with own stack after an earlier free segment rolls back partial reservation
    {
        const uint64_t stack_lo = 0x30200000ull, stack_hi = 0x30300000ull;
        std::vector<WinHipAliasRegion> map = {
            {0x30000000ull, 2 * MiB, 0x30000000ull, WinHipAliasState::Free, WinHipAliasMemType::Other},
            {stack_lo, 1 * MiB, stack_lo, WinHipAliasState::InUse, WinHipAliasMemType::Private},
            {0x30300000ull, 1 * MiB, 0x30300000ull, WinHipAliasState::Free, WinHipAliasMemType::Other},
        };
        auto query = [&](uint64_t addr, WinHipAliasRegion& out) -> bool {
            for (const auto& r : map) {
                if (addr >= r.base && addr < r.base + r.size) { out = r; return true; }
            }
            return false;
        };
        auto reserve = [&](uint64_t b, uint64_t, void*& ptr, unsigned long&) -> bool {
            ptr = (void*) (uintptr_t) b;
            return true;
        };
        std::vector<void*> released;
        auto release = [&](void* p) { released.push_back(p); };
        std::vector<void*> claims;
        std::string why;
        const bool ok = win_hip_alias_check_regions(
            fake_host, 0x30000000ull, 4 * MiB, gran, top, 0, 0, stack_lo, stack_hi, {},
            query, reserve, release, claims, why);
        CHECK(!ok);
        CHECK(why.find("this thread's stack") != std::string::npos);
        CHECK(claims.empty());
        CHECK(released.size() == 1 && released[0] == (void*) (uintptr_t) 0x30000000ull);
    }

    // 3. Collision with a module is rejected; held reservation & idle stack are exempted
    {
        const uint64_t held_base = 0x40000000ull;
        const uint64_t idle_lo = 0x40100000ull, idle_hi = 0x40200000ull;
        std::vector<WinHipAliasRegion> map = {
            {held_base, 1 * MiB, held_base, WinHipAliasState::Reserved, WinHipAliasMemType::Private},
            {idle_lo, 1 * MiB, idle_lo, WinHipAliasState::InUse, WinHipAliasMemType::Private},
            {0x40200000ull, 1 * MiB, 0x40200000ull, WinHipAliasState::Free, WinHipAliasMemType::Other},
        };
        auto query = [&](uint64_t addr, WinHipAliasRegion& out) -> bool {
            for (const auto& r : map) {
                if (addr >= r.base && addr < r.base + r.size) { out = r; return true; }
            }
            return false;
        };
        auto reserve = [&](uint64_t b, uint64_t, void*& ptr, unsigned long&) -> bool {
            ptr = (void*) (uintptr_t) b;
            return true;
        };
        auto release = [&](void*) {};
        std::vector<void*> claims;
        std::string why;
        const bool ok = win_hip_alias_check_regions(
            fake_host, held_base, 3 * MiB, gran, top, idle_lo, idle_hi, 0, 0, {held_base},
            query, reserve, release, claims, why);
        CHECK(ok);
        CHECK(claims.size() == 1 && claims[0] == (void*) (uintptr_t) 0x40200000ull);

        // Now add a loaded module in the range -> must reject
        map[2] = {0x40200000ull, 1 * MiB, 0x40200000ull, WinHipAliasState::InUse, WinHipAliasMemType::Image};
        claims.clear();
        const bool ok2 = win_hip_alias_check_regions(
            fake_host, held_base, 3 * MiB, gran, top, idle_lo, idle_hi, 0, 0, {held_base},
            query, reserve, release, claims, why);
        CHECK(!ok2);
        CHECK(why.find("a module") != std::string::npos);
        CHECK(claims.empty());
    }
}

int main() {
    test_pin_reserve_windows_hip_math();
    test_dxgi_current_usage_clamp_math();
    test_win_hip_alias_3431_detection();

    // the singleton reads its environment on first use: set everything first
    SETENV("SLENDER_TEST_PIN_BUDGET_MIB", "100");
    SETENV("SLENDER_PIN_RESERVE_MIB", "32");   // soft 32 MiB, hard 64 MiB (a quarter of 32 is below the 64 MiB floor)
    using namespace slender::core;
    if (cudaFree(0) != cudaSuccess) {
        std::printf(g_fail == 0 ? "pin_budget_test: OK (pure checks passed; GPU part SKIPPED)\n"
                                : "pin_budget_test: %d FAILED\n", g_fail);
        return g_fail == 0 ? 0 : 1;
    }
    (void) cudaGetLastError();

    // 1. a registration beyond the ceiling is refused, one inside it works and is charged
    {
        void* big = std::malloc(160u << 20);
        void* small = std::malloc(8u << 20);
        CHECK(pin_register(big, 160u << 20, cudaHostRegisterPortable) == cudaErrorMemoryAllocation);
        CHECK(pin_register(small, 8u << 20, cudaHostRegisterPortable) == cudaSuccess);
        CHECK(pin_detail::st().sim_used == (8u << 20));
        CHECK(pin_unregister(small) == cudaSuccess);
        CHECK(pin_detail::st().sim_used == 0);
        std::free(big);
        std::free(small);
    }
    // 2. without a reserve a refused guarded allocation stays refused
    {
        void* p = nullptr;
        CHECK(host_alloc_guarded(&p, 200u << 20, cudaHostAllocMapped) != cudaSuccess);
        (void) cudaGetLastError();
    }
    // 3. the reserves are held, the arena (here: a registration) takes what is left, a required buffer is then
    //    refused, the held headroom is handed back and the retry works
    {
        pin_reserve_take();
        CHECK(pin_detail::st().hard != nullptr && pin_detail::st().hard_bytes == (64u << 20));
        CHECK(pin_detail::st().soft != nullptr && pin_detail::st().soft_bytes == (32u << 20));
        CHECK(pin_detail::st().sim_used == (96u << 20));
        void* arena = std::malloc(4u << 20);
        CHECK(pin_register(arena, 4u << 20, cudaHostRegisterPortable) == cudaSuccess);   // 100 MiB used: the ceiling
        pin_reserve_release_soft();
        CHECK(pin_detail::st().soft == nullptr);
        CHECK(pin_detail::st().sim_used == (68u << 20));
        void* a = nullptr;
        CHECK(host_alloc_guarded(&a, 16u << 20, cudaHostAllocMapped) == cudaSuccess);   // fits beside the hard reserve
        void* b = nullptr;
        CHECK(host_alloc_guarded(&b, 40u << 20, cudaHostAllocMapped) == cudaSuccess);   // refused first, then the hard reserve goes
        CHECK(pin_detail::st().hard == nullptr);
        CHECK(pin_detail::st().hard_retries == 1);
        void* c = nullptr;
        CHECK(host_alloc_guarded(&c, 60u << 20, cudaHostAllocMapped) != cudaSuccess);   // truly out: reported, not hidden
        (void) cudaGetLastError();
        CHECK(pin_exhausted_hint().find("[pinned-memory-exhausted]") != std::string::npos);
        (void) pin_unregister(arena);
        std::free(arena);
    }
    std::printf(g_fail == 0 ? "pin_budget_test: OK\n" : "pin_budget_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}

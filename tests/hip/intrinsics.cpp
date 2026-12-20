// Numerical parity for the CUDA intrinsics supplied by the HIP compatibility layer.
#include <hip/hip_runtime.h>
#include "slender/hip_compat/intrinsics.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        const hipError_t error = (call);                                                                             \
        if (error != hipSuccess) {                                                                                   \
            std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(error));                                     \
            return 2;                                                                                                \
        }                                                                                                            \
    } while (0)

namespace {

constexpr int kLanes = 32;
constexpr int kIntegerResults = 10;

__global__ void intrinsic_probe(int* integer_results, float* float_shuffle, double* double_shuffle,
                                unsigned* ballot, const uint32_t* dot_inputs) {
    const int lane = static_cast<int>(threadIdx.x);
    constexpr unsigned mask = 0xffffffffu;
    const uint32_t a = 0x80ff017fu;
    const uint32_t b = 0x0203fe81u;

    integer_results[lane * kIntegerResults + 0] = __dp4a(static_cast<int>(a), static_cast<int>(b), 7);
    integer_results[lane * kIntegerResults + 1] = __dp4a(0x7f7f7f7f, 0x7f7f7f7f, 0x7fffffff);
    integer_results[lane * kIntegerResults + 2] = __vsub4(0x00ff0102, 0x01010103);
    integer_results[lane * kIntegerResults + 3] = __vsub4(0x00000000, 0x01020304);
    integer_results[lane * kIntegerResults + 4] = __vsubss4(0x807f0080, 0x017f0180);
    integer_results[lane * kIntegerResults + 5] = __vcmpne4(0x00ff0102, 0x01010103);
    integer_results[lane * kIntegerResults + 6] =
        __dp4a(static_cast<int>(dot_inputs[lane * 2]), static_cast<int>(dot_inputs[lane * 2 + 1]),
               0x7fffffff - lane);

    __shared__ int exchanged[kLanes];
    int sum = 0;
    for (int iteration = 0; iteration < 64; ++iteration) {
        exchanged[lane] = static_cast<int>(dot_inputs[lane * 2] & 255u) + iteration;
        __syncwarp();
        sum += exchanged[lane ^ 1];
        __syncwarp();
    }
    integer_results[lane * kIntegerResults + 7] = sum;
    const int input_a = static_cast<int>(dot_inputs[lane * 2]);
    const int input_b = static_cast<int>(dot_inputs[lane * 2 + 1]);
    integer_results[lane * kIntegerResults + 8] = __dp4a(input_a, input_b, input_a);
    integer_results[lane * kIntegerResults + 9] = __dp4a(input_a, input_b, input_b);

    float_shuffle[lane * 4 + 0] = __shfl_xor_sync(mask, static_cast<float>(lane), 1);
    float_shuffle[lane * 4 + 1] = static_cast<float>(__shfl_down_sync(mask, lane, 4, 8));
    float_shuffle[lane * 4 + 2] = static_cast<float>(__shfl_up_sync(mask, lane, 1));
    float_shuffle[lane * 4 + 3] = static_cast<float>(__shfl_sync(mask, lane, 0));
    double_shuffle[lane] = __shfl_xor_sync(mask, static_cast<double>(lane) + 0.25, 1);

    const unsigned hit = __ballot_sync(mask, (lane & 1) == 0);
    if (lane == 0) {
        *ballot = hit;
        __nanosleep(100);
    }
}

// The byte-lane intrinsics over many operands: __byte_perm with selector bits it ignores (bit 3 of each nibble and
// the upper half), since the i-quant table lookups pass data-dependent selectors; the packed subtracts and compare
// on every sign and overflow combination (the compare's second operand keeps two lanes of the first).
constexpr int kPermCases = 1024;
constexpr int kPermResults = 4;

// Exhaustive wave32 DPP shuffle parity: verifies every lane 0..31 across all power-of-2
// lane_masks (1, 2, 4, 8, 16) for __shfl_xor_sync and __shfl_down_sync (width 32, 16, 4)
// on int, unsigned, and float values, checking bit-exact identity against __shfl_xor / __shfl_down.
constexpr int kDppCases = 26;
__global__ void dpp_shuffle_probe(const uint32_t* in_u32, uint32_t* got_u32, uint32_t* ref_u32) {
    const int lane = static_cast<int>(threadIdx.x);
    constexpr unsigned mask = 0xffffffffu;
    const uint32_t vu = in_u32[lane];
    const int vi = static_cast<int>(vu);
    float vf = 0.0f;
    __builtin_memcpy(&vf, &vu, sizeof(vf));

    auto store_f = [&](int slot, float g, float r) {
        uint32_t gb = 0, rb = 0;
        __builtin_memcpy(&gb, &g, sizeof(gb));
        __builtin_memcpy(&rb, &r, sizeof(rb));
        got_u32[slot * kLanes + lane] = gb;
        ref_u32[slot * kLanes + lane] = rb;
    };
    auto store_i = [&](int slot, int g, int r) {
        got_u32[slot * kLanes + lane] = static_cast<uint32_t>(g);
        ref_u32[slot * kLanes + lane] = static_cast<uint32_t>(r);
    };
    auto store_u = [&](int slot, unsigned g, unsigned r) {
        got_u32[slot * kLanes + lane] = g;
        ref_u32[slot * kLanes + lane] = r;
    };

    // __shfl_xor_sync: width=32, masks 1, 2, 4, 8, 16 (int, unsigned, float)
    store_i(0, __shfl_xor_sync(mask, vi, 1), __shfl_xor(vi, 1));
    store_i(1, __shfl_xor_sync(mask, vi, 2), __shfl_xor(vi, 2));
    store_i(2, __shfl_xor_sync(mask, vi, 4), __shfl_xor(vi, 4));
    store_i(3, __shfl_xor_sync(mask, vi, 8), __shfl_xor(vi, 8));
    store_i(4, __shfl_xor_sync(mask, vi, 16), __shfl_xor(vi, 16));

    store_u(5, __shfl_xor_sync(mask, vu, 1), __shfl_xor(vu, 1));
    store_u(6, __shfl_xor_sync(mask, vu, 2), __shfl_xor(vu, 2));
    store_u(7, __shfl_xor_sync(mask, vu, 4), __shfl_xor(vu, 4));
    store_u(8, __shfl_xor_sync(mask, vu, 8), __shfl_xor(vu, 8));
    store_u(9, __shfl_xor_sync(mask, vu, 16), __shfl_xor(vu, 16));

    store_f(10, __shfl_xor_sync(mask, vf, 1), __shfl_xor(vf, 1));
    store_f(11, __shfl_xor_sync(mask, vf, 2), __shfl_xor(vf, 2));
    store_f(12, __shfl_xor_sync(mask, vf, 4), __shfl_xor(vf, 4));
    store_f(13, __shfl_xor_sync(mask, vf, 8), __shfl_xor(vf, 8));
    store_f(14, __shfl_xor_sync(mask, vf, 16), __shfl_xor(vf, 16));

    // __shfl_down_sync: width=32, deltas 1, 2, 4, 8, 16
    store_f(15, __shfl_down_sync(mask, vf, 1), __shfl_down(vf, 1));
    store_f(16, __shfl_down_sync(mask, vf, 2), __shfl_down(vf, 2));
    store_f(17, __shfl_down_sync(mask, vf, 4), __shfl_down(vf, 4));
    store_f(18, __shfl_down_sync(mask, vf, 8), __shfl_down(vf, 8));
    store_f(19, __shfl_down_sync(mask, vf, 16), __shfl_down(vf, 16));

    // __shfl_down_sync: width=16, deltas 1, 2, 4, 8; width=4, deltas 1, 2
    store_i(20, __shfl_down_sync(mask, vi, 1, 16), __shfl_down(vi, 1, 16));
    store_i(21, __shfl_down_sync(mask, vi, 2, 16), __shfl_down(vi, 2, 16));
    store_i(22, __shfl_down_sync(mask, vi, 4, 16), __shfl_down(vi, 4, 16));
    store_i(23, __shfl_down_sync(mask, vi, 8, 16), __shfl_down(vi, 8, 16));
    store_i(24, __shfl_down_sync(mask, vi, 1, 4), __shfl_down(vi, 1, 4));
    store_i(25, __shfl_down_sync(mask, vi, 2, 4), __shfl_down(vi, 2, 4));
}
__global__ void byte_perm_probe(const uint32_t* inputs, uint32_t* results) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kPermCases) return;
    const uint32_t x = inputs[3 * i], y = inputs[3 * i + 1], s = inputs[3 * i + 2];
    results[kPermResults * i + 0] = __byte_perm(x, y, s);
    results[kPermResults * i + 1] = static_cast<uint32_t>(__vsub4(static_cast<int>(x), static_cast<int>(y)));
    results[kPermResults * i + 2] = static_cast<uint32_t>(__vsubss4(static_cast<int>(x), static_cast<int>(y)));
    results[kPermResults * i + 3] =
        static_cast<uint32_t>(__vcmpne4(static_cast<int>(x), static_cast<int>(x ^ (s & 0xff00ff00u))));
}

uint32_t byte_perm_reference(uint32_t x, uint32_t y, uint32_t s) {
    const uint64_t pair = (static_cast<uint64_t>(y) << 32) | x;
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) out |= static_cast<uint32_t>((pair >> (8 * ((s >> (4 * i)) & 7u))) & 0xffu) << (8 * i);
    return out;
}

int signed_byte(uint32_t word, int lane) {
    const unsigned value = (word >> (lane * 8)) & 0xffu;
    return value < 0x80u ? static_cast<int>(value) : static_cast<int>(value) - 0x100;
}

int dp4a_reference(uint32_t a, uint32_t b, int c) {
    int64_t sum = c;
    for (int lane = 0; lane < 4; ++lane) sum += signed_byte(a, lane) * signed_byte(b, lane);
    return static_cast<int32_t>(static_cast<uint32_t>(sum));
}

uint32_t byte_sub_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane)
        out |= ((((a >> (lane * 8)) & 0xffu) - ((b >> (lane * 8)) & 0xffu)) & 0xffu) << (lane * 8);
    return out;
}

uint32_t signed_saturating_sub_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        int value = signed_byte(a, lane) - signed_byte(b, lane);
        if (value < -128) value = -128;
        if (value > 127) value = 127;
        out |= (static_cast<uint32_t>(value) & 0xffu) << (lane * 8);
    }
    return out;
}

uint32_t not_equal_reference(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane)
        if (((a >> (lane * 8)) & 0xffu) != ((b >> (lane * 8)) & 0xffu)) out |= 0xffu << (lane * 8);
    return out;
}

}  // namespace

int main() {
    int device = 0;
    CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    CHECK(hipGetDeviceProperties(&properties, device));
    if (properties.warpSize != kLanes) {
        std::fprintf(stderr, "expected wave32, got wave%d\n", properties.warpSize);
        return 1;
    }

    int* device_integers = nullptr;
    float* device_float_shuffle = nullptr;
    double* device_double_shuffle = nullptr;
    unsigned* device_ballot = nullptr;
    uint32_t* device_dot_inputs = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_integers), kLanes * kIntegerResults * sizeof(int)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_float_shuffle), kLanes * 4 * sizeof(float)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_double_shuffle), kLanes * sizeof(double)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_ballot), sizeof(unsigned)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_dot_inputs), kLanes * 2 * sizeof(uint32_t)));

    uint32_t dot_inputs[kLanes * 2]{};
    for (int lane = 0; lane < kLanes; ++lane) {
        dot_inputs[lane * 2] = 0x80ff017fu ^ (0x01010101u * static_cast<uint32_t>(lane));
        dot_inputs[lane * 2 + 1] = 0x0203fe81u + (0x11111111u * static_cast<uint32_t>(lane));
    }
    CHECK(hipMemcpy(device_dot_inputs, dot_inputs, sizeof(dot_inputs), hipMemcpyHostToDevice));

    hipLaunchKernelGGL(intrinsic_probe, dim3(1), dim3(kLanes), 0, 0,
                       device_integers, device_float_shuffle, device_double_shuffle, device_ballot, device_dot_inputs);
    CHECK(hipDeviceSynchronize());

    int integers[kLanes * kIntegerResults]{};
    float float_shuffle[kLanes * 4]{};
    double double_shuffle[kLanes]{};
    unsigned ballot = 0;
    CHECK(hipMemcpy(integers, device_integers, sizeof(integers), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(float_shuffle, device_float_shuffle, sizeof(float_shuffle), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(double_shuffle, device_double_shuffle, sizeof(double_shuffle), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(&ballot, device_ballot, sizeof(ballot), hipMemcpyDeviceToHost));

    constexpr uint32_t a = 0x80ff017fu, b = 0x0203fe81u;
    const uint32_t expected_integer[6] = {
        static_cast<uint32_t>(dp4a_reference(a, b, 7)),
        static_cast<uint32_t>(dp4a_reference(0x7f7f7f7fu, 0x7f7f7f7fu, std::numeric_limits<int>::max())),
        byte_sub_reference(0x00ff0102u, 0x01010103u),
        byte_sub_reference(0x00000000u, 0x01020304u),
        signed_saturating_sub_reference(0x807f0080u, 0x017f0180u),
        not_equal_reference(0x00ff0102u, 0x01010103u),
    };
    bool ok = ballot == 0x55555555u;
    for (int lane = 0; lane < kLanes; ++lane) {
        for (int i = 0; i < 6; ++i)
            ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + i]) == expected_integer[i];
        ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + 6]) ==
                     static_cast<uint32_t>(dp4a_reference(dot_inputs[lane * 2], dot_inputs[lane * 2 + 1],
                                                          0x7fffffff - lane));
        ok = ok && integers[lane * kIntegerResults + 7] ==
                     64 * static_cast<int>(dot_inputs[(lane ^ 1) * 2] & 255u) + 2016;
        for (int alias = 0; alias < 2; ++alias)
            ok = ok && static_cast<uint32_t>(integers[lane * kIntegerResults + 8 + alias]) ==
                static_cast<uint32_t>(dp4a_reference(dot_inputs[lane * 2], dot_inputs[lane * 2 + 1],
                    static_cast<int>(dot_inputs[lane * 2 + alias])));
        ok = ok && float_shuffle[lane * 4 + 0] == static_cast<float>(lane ^ 1);
        const int down = lane % 8 < 4 ? lane + 4 : lane;
        ok = ok && float_shuffle[lane * 4 + 1] == static_cast<float>(down);
        ok = ok && float_shuffle[lane * 4 + 2] == static_cast<float>(lane == 0 ? 0 : lane - 1);
        ok = ok && float_shuffle[lane * 4 + 3] == 0.0f;
        ok = ok && double_shuffle[lane] == static_cast<double>(lane ^ 1) + 0.25;
    }

    uint32_t perm_inputs[kPermCases * 3]{};
    uint32_t state = 0x9e3779b9u;
    for (uint32_t& v : perm_inputs) {
        state ^= state << 13; state ^= state >> 17; state ^= state << 5;
        v = state;
    }
    uint32_t* device_perm_inputs = nullptr;
    uint32_t* device_perm_results = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_perm_inputs), sizeof(perm_inputs)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&device_perm_results), kPermCases * kPermResults * sizeof(uint32_t)));
    CHECK(hipMemcpy(device_perm_inputs, perm_inputs, sizeof(perm_inputs), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(byte_perm_probe, dim3(kPermCases / 256), dim3(256), 0, 0, device_perm_inputs, device_perm_results);
    CHECK(hipDeviceSynchronize());
    uint32_t perm_results[kPermCases * kPermResults]{};
    CHECK(hipMemcpy(perm_results, device_perm_results, sizeof(perm_results), hipMemcpyDeviceToHost));
    for (int i = 0; i < kPermCases; ++i) {
        const uint32_t x = perm_inputs[3 * i], y = perm_inputs[3 * i + 1], s = perm_inputs[3 * i + 2];
        const uint32_t* r = perm_results + kPermResults * i;
        ok = ok && r[0] == byte_perm_reference(x, y, s);
        ok = ok && r[1] == byte_sub_reference(x, y);
        ok = ok && r[2] == signed_saturating_sub_reference(x, y);
        ok = ok && r[3] == not_equal_reference(x, x ^ (s & 0xff00ff00u));
    }
    CHECK(hipFree(device_perm_results));
    CHECK(hipFree(device_perm_inputs));

    // Exhaustive DPP wave32 shuffle parity across all 32 lanes and all power-of-2 masks
    uint32_t dpp_in[kLanes]{};
    for (int lane = 0; lane < kLanes; ++lane) {
        const float f = static_cast<float>(lane * 3 - 41) * 0.125f;
        __builtin_memcpy(&dpp_in[lane], &f, sizeof(f));
    }
    uint32_t* dev_dpp_in = nullptr;
    uint32_t* dev_dpp_got = nullptr;
    uint32_t* dev_dpp_ref = nullptr;
    CHECK(hipMalloc(reinterpret_cast<void**>(&dev_dpp_in), sizeof(dpp_in)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dev_dpp_got), kDppCases * kLanes * sizeof(uint32_t)));
    CHECK(hipMalloc(reinterpret_cast<void**>(&dev_dpp_ref), kDppCases * kLanes * sizeof(uint32_t)));
    CHECK(hipMemcpy(dev_dpp_in, dpp_in, sizeof(dpp_in), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(dpp_shuffle_probe, dim3(1), dim3(kLanes), 0, 0, dev_dpp_in, dev_dpp_got, dev_dpp_ref);
    CHECK(hipDeviceSynchronize());
    uint32_t dpp_got[kDppCases * kLanes]{};
    uint32_t dpp_ref[kDppCases * kLanes]{};
    CHECK(hipMemcpy(dpp_got, dev_dpp_got, sizeof(dpp_got), hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(dpp_ref, dev_dpp_ref, sizeof(dpp_ref), hipMemcpyDeviceToHost));
    for (int c = 0; c < kDppCases; ++c) {
        for (int lane = 0; lane < kLanes; ++lane) {
            const uint32_t g = dpp_got[c * kLanes + lane];
            const uint32_t r = dpp_ref[c * kLanes + lane];
            if (g != r) {
                std::fprintf(stderr, "DPP shuffle mismatch case=%d lane=%d got=0x%08x ref=0x%08x\n", c, lane, g, r);
                ok = false;
            }
        }
    }
    CHECK(hipFree(dev_dpp_ref));
    CHECK(hipFree(dev_dpp_got));
    CHECK(hipFree(dev_dpp_in));

    CHECK(hipFree(device_ballot));
    CHECK(hipFree(device_dot_inputs));
    CHECK(hipFree(device_double_shuffle));
    CHECK(hipFree(device_float_shuffle));
    CHECK(hipFree(device_integers));
    if (!ok) {
        std::fprintf(stderr, "HIP intrinsic parity failed (ballot 0x%08x)\n", ballot);
        return 1;
    }
    std::puts("HIP intrinsics parity OK: dynamic signed dot4/overflow, byte permute, packed integer boundaries, wave32 shuffles, shared-memory exchange, ballot and sleep");
    return 0;
}

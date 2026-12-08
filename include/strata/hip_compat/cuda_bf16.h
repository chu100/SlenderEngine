#pragma once
// CUDA's BF16 names over HIP's.
#include <hip/hip_bf16.h>
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
#if defined(__HIPCC__)
__host__ __device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float x, float y) {
    return __float22bfloat162_rn(make_float2(x, y));
}
__host__ __device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float x) { return __float2bfloat16(x); }
#endif

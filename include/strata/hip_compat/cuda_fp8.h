#pragma once
// CUDA's FP8 names over HIP's (the conversion Inkling 2's NVFP4 scale quantizer uses).
#include <hip/hip_fp8.h>
typedef __hip_fp8_storage_t __nv_fp8_storage_t;
#define __nv_cvt_float_to_fp8 __hip_cvt_float_to_fp8
#define __NV_SATFINITE __HIP_SATFINITE
#define __NV_E4M3 __HIP_E4M3

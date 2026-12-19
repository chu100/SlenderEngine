# slenderengine-split: the multi-GPU engine that splits EVERY layer of Qwen4-35B-A3B and Qwen3.8-Flash-Next across 2-4 NVIDIA or AMD cards
# (sFNX, MIT, Copyright (c) 2026 John Fink, https://github.com/johnfink8/sfnx; third_party/sfnx/NOTICE.md).
# Embedded directly into the single unified `slenderengine` binary by default on CUDA (Linux & Windows) so `--tp 2`, `--tp 4`, and `--tp auto`
# dispatch in-process with zero separate `-split-*` executables required. Optional standalone `slenderengine-split-*` targets remain available
# on demand (EXCLUDE_FROM_ALL unless -DSLENDER_BUILD_SPLIT_STANDALONE=ON).
#
# NCARD-independent kernel partitions (FNX_KPART 1, 2, 3, 4, 6, 7, 8 + moe_mma.cu) are compiled ONCE per model family into
# `slender_split_qwen4_shared` / `slender_split_fnx_shared`, cutting per-card kernel TUs from 10 to 2 (`p0`, `p5`).
#
# No card ever writes into another card's memory in the Flash-Next split: the buffers the cards exchange sums through live in page-locked host
# memory (src/engine.cu, src/prefill.cu), so no peer access is enabled, and tests/split/test_split_engine.py fails the
# build's tests if a peer API call appears in this directory.
#
#   SLENDER_SPLIT_CARDS             Flash-Next card counts to build, e.g. "2" or "2;3"
#   SLENDER_SPLIT_QWEN4_CARDS       Qwen4 card counts to build, default "2;4"
#   SLENDER_SPLIT_ARCHS             compute capabilities (default: CMAKE_CUDA_ARCHITECTURES)
#   SLENDER_BUILD_SPLIT_EMBEDDED    embed split TP engines directly into `slenderengine` (default ON)
#   SLENDER_BUILD_SPLIT_STANDALONE  also build standalone `slenderengine-split-*` executables in default build (default OFF)
set(SLENDER_SPLIT_CARDS "2" CACHE STRING "card counts slenderengine-split is built for (2, 3, 4)")
set(SLENDER_SPLIT_ARCH "" CACHE STRING "single compute capability slenderengine-split is built for (legacy override, e.g. 86)")
set(SLENDER_SPLIT_ARCHS "" CACHE STRING "compute capabilities slenderengine-split is built for (e.g. 86;89;120)")
set(SLENDER_SPLIT_PF_JOB "64" CACHE STRING "rows of one expert per prompt-path job: 64 (default) or 128")
option(SLENDER_SPLIT_QWEN4 "Build Qwen4-35B-A3B split TP2/TP4 support" ON)
set(SLENDER_SPLIT_QWEN4_CARDS "2;4" CACHE STRING "card counts Qwen4 split is built for (2, 4)")
option(SLENDER_BUILD_SPLIT_EMBEDDED "Embed multi-GPU split TP engines directly into slenderengine" ON)
option(SLENDER_BUILD_SPLIT_STANDALONE "Build legacy standalone slenderengine-split-* executables in default target" OFF)

set(_fnx_hip OFF)
if(SLENDER_ENABLE_HIP AND NOT SLENDER_ENABLE_CUDA AND NOT WIN32 AND NOT APPLE)
  set(_fnx_hip ON)
endif()
if(NOT _fnx_hip AND (NOT SLENDER_ENABLE_CUDA OR APPLE))
  message(STATUS "SLENDER_BUILD_SPLIT: needs a CUDA (Linux/Windows) or Linux HIP build, skipped")
  return()
endif()

function(_fnx_apply_win32_flags target)
  if(WIN32)
    target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
  endif()
  if(MSVC)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:/bigobj /utf-8 /Zc:__cplusplus>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj -Xcompiler=/utf-8 -Xcompiler=/Zc:__cplusplus>)
  endif()
endfunction()

set(_sp_ggml_dir "${SLENDER_GGML_DIR}")
if((NOT _sp_ggml_dir OR NOT EXISTS "${_sp_ggml_dir}/ggml/src/ggml-cuda/vecdotq.cuh") AND DEFINED slender_llamacpp_SOURCE_DIR AND EXISTS "${slender_llamacpp_SOURCE_DIR}/ggml/src/ggml-cuda/vecdotq.cuh")
  set(_sp_ggml_dir "${slender_llamacpp_SOURCE_DIR}")
endif()
if(NOT _sp_ggml_dir OR NOT EXISTS "${_sp_ggml_dir}/ggml/src/ggml-cuda/vecdotq.cuh")
  message(WARNING "SLENDER_BUILD_SPLIT: -DSLENDER_GGML_DIR=<llama.cpp checkout> or slender_llamacpp is needed (its ggml-cuda headers); split TP skipped")
  return()
endif()

if(_fnx_hip)
  set(SLENDER_SPLIT_HIP_ARCHS "" CACHE STRING "code objects of slenderengine-split-N (gfx1201;gfx1200;gfx11-generic), empty: CMAKE_HIP_ARCHITECTURES")
  if(SLENDER_SPLIT_HIP_ARCHS)
    set(_fnx_hip_archs ${SLENDER_SPLIT_HIP_ARCHS})
  else()
    set(_fnx_hip_archs ${SLENDER_HIP_ARCH_LIST})
  endif()
  set(_fnx_hip_ok gfx1100 gfx1101 gfx1102 gfx1103 gfx11-generic gfx1200 gfx1201)
  set(_fnx_hip_bad "")
  foreach(_a ${_fnx_hip_archs})
    if(NOT _a IN_LIST _fnx_hip_ok)
      list(APPEND _fnx_hip_bad ${_a})
    endif()
  endforeach()
  if(NOT _fnx_hip_archs OR _fnx_hip_bad)
    message(WARNING "SLENDER_BUILD_SPLIT (HIP): the split engine builds for ${_fnx_hip_ok} only (got ${_fnx_hip_archs}), skipped")
    return()
  endif()
  set(SLENDER_SPLIT_ARCH 1201)
else()
  # Multi-arch CUDA fatbin support: SLENDER_SPLIT_ARCHS defaults to SLENDER_SPLIT_ARCH if set, else CMAKE_CUDA_ARCHITECTURES
  if(SLENDER_SPLIT_ARCHS)
    set(_fnx_cuda_archs_raw ${SLENDER_SPLIT_ARCHS})
  elseif(SLENDER_SPLIT_ARCH)
    set(_fnx_cuda_archs_raw ${SLENDER_SPLIT_ARCH})
  elseif(CMAKE_CUDA_ARCHITECTURES)
    set(_fnx_cuda_archs_raw ${CMAKE_CUDA_ARCHITECTURES})
  else()
    set(_fnx_cuda_archs_raw 86)
  endif()
  if(_fnx_cuda_archs_raw STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_fnx_cuda_archs_raw ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  endif()
  set(_fnx_arch_nums "")
  set(_fnx_arch_specs "")
  set(_fnx_cuda_archs_real "")
  set(_fnx_min_arch 9999)
  foreach(_a ${_fnx_cuda_archs_raw})
    string(REGEX MATCH "[0-9]+[a-z]?" _spec "${_a}")
    string(REGEX MATCH "[0-9]+" _num "${_a}")
    if(_spec AND _num)
      list(FIND _fnx_arch_specs "${_spec}" _seen)
      if(_seen EQUAL -1)
        list(APPEND _fnx_arch_specs "${_spec}")
        list(APPEND _fnx_cuda_archs_real "${_spec}-real")
      endif()
      list(FIND _fnx_arch_nums "${_num}" _seen_num)
      if(_seen_num EQUAL -1)
        list(APPEND _fnx_arch_nums "${_num}")
        if(_num LESS _fnx_min_arch)
          set(_fnx_min_arch ${_num})
        endif()
      endif()
    endif()
  endforeach()
  if(NOT _fnx_arch_nums)
    set(_fnx_arch_nums 86)
    set(_fnx_cuda_archs_real "86-real")
    set(_fnx_min_arch 86)
  endif()
  string(REPLACE ";" "," _fnx_arch_list "${_fnx_arch_nums}")
  set(SLENDER_SPLIT_ARCH ${_fnx_min_arch})
endif()

set(_sp ${CMAKE_CURRENT_SOURCE_DIR})
# Engine sources excluding moe_mma.cu (moe_mma.cu is NCARD-independent and compiled once into *_shared)
set(_sp_engine_core
    ${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/exl3_pack.cpp ${_sp}/src/split_lora.cpp ${_sp}/src/store.cpp ${_sp}/src/engine.cu
    ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu ${_sp}/src/session.cpp ${_sp}/src/batch.cpp ${_sp}/tools/sfnx.cpp)
set(_sp_engine ${_sp_engine_core} ${_sp}/src/moe_mma.cu)
if(_fnx_hip)
  list(APPEND _sp_engine_core ${_sp}/src/selftest.cu)
  list(APPEND _sp_engine ${_sp}/src/selftest.cu)   # the kernel self-test of a card Slender has not run the split on (hip/selftest_policy.hpp)
endif()
if(_fnx_hip)
  set(_fnx_lang HIP)
else()
  set(_fnx_lang CUDA)
endif()
set_source_files_properties(${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/exl3_pack.cpp ${_sp}/src/split_lora.cpp ${_sp}/src/store.cpp ${_sp}/src/session.cpp ${_sp}/src/batch.cpp
                            ${_sp}/tools/sfnx.cpp PROPERTIES LANGUAGE ${_fnx_lang})
if(_fnx_hip)
  set_source_files_properties(${_sp}/src/moe_mma.cu ${_sp}/src/engine.cu ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu ${_sp}/src/selftest.cu PROPERTIES LANGUAGE HIP)
endif()

# kernels.cu is compiled in twelve parts (FNX_KPART 0..11; MoE part 2 split across 2/9/10/11 for 4x faster parallel nvcc):
#   - Shared NCARD-independent parts (1, 2, 3, 4, 6, 7, 8, 9, 10, 11) + moe_mma.cu -> compiled ONCE per model family
#   - NCARD-dependent parts (0, 5) -> compiled per card count (only 2 kernel TUs per NCARD!)
set(_sp_kparts "")
set(_sp_kparts_shared "")
set(_sp_kparts_ncard "")
foreach(_p RANGE 0 11)
  set(_f ${CMAKE_CURRENT_BINARY_DIR}/kernels_p${_p}.cu)
  file(GENERATE OUTPUT ${_f} CONTENT "#define FNX_KPART ${_p}\n#include \"${_sp}/src/kernels.cu\"\n")
  if(_fnx_hip)
    set_source_files_properties(${_f} PROPERTIES LANGUAGE HIP GENERATED TRUE)
  endif()
  list(APPEND _sp_kparts ${_f})
  if(_p EQUAL 0 OR _p EQUAL 5)
    list(APPEND _sp_kparts_ncard ${_f})
  else()
    list(APPEND _sp_kparts_shared ${_f})
  endif()
endforeach()

set(_sp_standalone_excl "")
if(NOT SLENDER_BUILD_SPLIT_STANDALONE)
  set(_sp_standalone_excl EXCLUDE_FROM_ALL)
endif()

# DFlash2 bridge for the split engine:
#  - slender_split_df2_bridge: df2_bridge.cpp ONLY (linked by embedded split libs inside `slender`, which already links dflash2.cpp via slender_engine)
#  - slender_split_df2: dflash2.cpp (SLENDER_DF2_NO_BIND=1) + df2_bridge.cpp (linked ONLY by optional standalone slenderengine-split-* executables)
set(_sp_df2 OFF)
if(TARGET slender_kernels AND TARGET slender_core)
  add_library(slender_split_df2_bridge STATIC ${_sp}/src/df2_bridge.cpp)
  target_include_directories(slender_split_df2_bridge PRIVATE ${_sp}/src)
  target_link_libraries(slender_split_df2_bridge PUBLIC slender_kernels slender_core ${_slender_gpu_runtime_target})
  _fnx_apply_win32_flags(slender_split_df2_bridge)

  add_library(slender_split_df2 STATIC ${_sp_standalone_excl} ${CMAKE_SOURCE_DIR}/src/core/dflash2.cpp ${_sp}/src/df2_bridge.cpp)
  target_compile_definitions(slender_split_df2 PRIVATE SLENDER_DF2_NO_BIND=1)
  target_include_directories(slender_split_df2 PRIVATE ${_sp}/src)
  target_link_libraries(slender_split_df2 PUBLIC slender_kernels slender_core ${_slender_gpu_runtime_target})
  _fnx_apply_win32_flags(slender_split_df2)
  set(_sp_df2 ON)
endif()

# Standalone CUDA LoRA kernel library for split targets that do not link slender_kernels (e.g., split_fnx_run)
if(NOT _fnx_hip)
  add_library(slender_split_lora STATIC EXCLUDE_FROM_ALL ${CMAKE_SOURCE_DIR}/src/kernels/cuda/lora.cu)
  target_include_directories(slender_split_lora PUBLIC ${CMAKE_SOURCE_DIR}/include)
  target_compile_definitions(slender_split_lora PUBLIC SLENDER_HAVE_LORA=1)
  set_target_properties(slender_split_lora PROPERTIES
                        CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}"
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17
                        CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(slender_split_lora PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(slender_split_lora)
endif()

find_package(Threads REQUIRED)
if(NOT _fnx_hip)
  find_package(CUDAToolkit REQUIRED)
endif()

# ---- Flash-Next split shared NCARD-independent kernel library (compiled ONCE for all Flash-Next card counts) ----
set(_sp_fnx_embed OFF)
if(SLENDER_BUILD_SPLIT_EMBEDDED AND TARGET slender)
  set(_sp_fnx_embed ON)
  target_include_directories(slender PRIVATE ${_sp}/include)
endif()

add_library(slender_split_fnx_shared STATIC ${_sp_kparts_shared} ${_sp}/src/moe_mma.cu)
if(_fnx_hip)
  target_include_directories(slender_split_fnx_shared PRIVATE ${_sp}/src/hip ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                             ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(slender_split_fnx_shared PRIVATE FNX_NCARD=2 FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1 GGML_USE_HIP=1
                             FNX_DIR="${_sp}" FNX_NS=fnx_fnx_sh FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=0 FNX_SHARED_TU=1)
  target_compile_options(slender_split_fnx_shared PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
  target_link_libraries(slender_split_fnx_shared PRIVATE slender_hip_runtime ${SLENDER_HIP_BLAS_TARGETS})
  set_target_properties(slender_split_fnx_shared PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
else()
  target_include_directories(slender_split_fnx_shared PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                             ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(slender_split_fnx_shared PRIVATE FNX_NCARD=2 FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1
                             FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB} FNX_DIR="${_sp}" FNX_NS=fnx_fnx_sh FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1
                             FNX_USE_SHARED_KERNELS=0 FNX_SHARED_TU=1)
  target_compile_options(slender_split_fnx_shared PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(slender_split_fnx_shared)
  set_target_properties(slender_split_fnx_shared PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
  target_link_libraries(slender_split_fnx_shared PRIVATE ${_slender_gpu_runtime_target})
endif()

foreach(_n ${SLENDER_SPLIT_CARDS})
  if(NOT _n MATCHES "^[234]$")
    message(FATAL_ERROR "SLENDER_SPLIT_CARDS: 2, 3 or 4, not ${_n}")
  endif()

  # Embedded library linked directly into unified `slenderengine` binary
  if(_sp_fnx_embed)
    set(_lib slender_split_fnx_${_n}_lib)
    add_library(${_lib} STATIC ${_sp_engine_core} ${_sp_kparts_ncard})
    if(_fnx_hip)
      target_include_directories(${_lib} PRIVATE ${_sp}/src/hip ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                                 ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
      target_compile_definitions(${_lib} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1 GGML_USE_HIP=1
                                 FNX_DIR="${_sp}" FNX_NS=fnx_fnx_${_n} FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1
                                 FNX_ENTRY_FN=slender_split_fnx_${_n}_main)
      target_compile_options(${_lib} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
      target_link_libraries(${_lib} PUBLIC slender_split_fnx_shared slender_hip_runtime ${SLENDER_HIP_BLAS_TARGETS} Threads::Threads)
      set_target_properties(${_lib} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
    else()
      target_include_directories(${_lib} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                                 ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
      target_compile_definitions(${_lib} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1
                                 FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB} FNX_DIR="${_sp}" SLENDER_HAVE_LORA=1
                                 FNX_NS=fnx_fnx_${_n} FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1
                                 FNX_ENTRY_FN=slender_split_fnx_${_n}_main)
      target_compile_options(${_lib} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
      _fnx_apply_win32_flags(${_lib})
      set_target_properties(${_lib} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
      target_link_libraries(${_lib} PUBLIC slender_split_fnx_shared CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    endif()
    if(_sp_df2)
      target_compile_definitions(${_lib} PRIVATE FNX_DF2=1)
      target_link_libraries(${_lib} PUBLIC slender_split_df2_bridge)
    endif()
    if(NOT _fnx_hip AND TARGET slender_vision)
      target_compile_definitions(${_lib} PRIVATE FNX_VISION=1)
      target_link_libraries(${_lib} PUBLIC slender_vision)
    endif()
    target_link_libraries(slender PRIVATE ${_lib})
    target_compile_definitions(slender PRIVATE SLENDER_HAS_EMBEDDED_SPLIT_FNX_${_n}=1)
  endif()

  # Optional standalone executable (EXCLUDE_FROM_ALL by default; enable via -DSLENDER_BUILD_SPLIT_STANDALONE=ON)
  set(_t slenderengine-split-${_n})
  add_executable(${_t} ${_sp_standalone_excl} ${_sp_engine_core} ${_sp_kparts_ncard})
  if(_fnx_hip)
    target_include_directories(${_t} PRIVATE ${_sp}/src/hip ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda
                               ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1 GGML_USE_HIP=1
                               FNX_DIR="${_sp}" FNX_NS=fnx_fnx_${_n} FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1)
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
    target_link_libraries(${_t} PRIVATE slender_split_fnx_shared slender_hip_runtime ${SLENDER_HIP_BLAS_TARGETS} Threads::Threads)
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
    if(_sp_df2)
      target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
      target_link_libraries(${_t} PRIVATE slender_split_df2)
    endif()
    continue()
  endif()
  target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                             ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1 FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB}
                             FNX_DIR="${_sp}" SLENDER_HAVE_LORA=1 FNX_NS=fnx_fnx_${_n} FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1)
  target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(${_t})
  if(COMMAND slender_utf8_manifest)
    slender_utf8_manifest(${_t})
  endif()
  set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  target_link_libraries(${_t} PRIVATE slender_split_fnx_shared CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
  if(_sp_df2)
    target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
    target_link_libraries(${_t} PRIVATE slender_split_df2)
  else()
    target_link_libraries(${_t} PRIVATE slender_split_lora)
  endif()
  if(TARGET slender_vision)
    target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_definitions(${_t} PRIVATE FNX_VISION=1)
    target_link_libraries(${_t} PRIVATE slender_vision)
  endif()
  set_target_properties(${_t} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endforeach()

# Qwen4-35B-A3B split targets (embedded into unified `slenderengine` + optional standalone slenderengine-split-qwen4-2/4):
# CUDA PLX P2P peer push lives in src/kernels/cuda/split_cuda_peer.cu (linked ONLY here, never into Flash-Next),
# with automatic fallback to FNX_HOSTRING when peer access is unavailable or FNX_PEER=0 / SLENDER_NO_P2P=1.
if(SLENDER_SPLIT_QWEN4 AND NOT _fnx_hip)
  add_library(slender_split_cuda_peer STATIC ${CMAKE_SOURCE_DIR}/src/kernels/cuda/split_cuda_peer.cu)
  target_include_directories(slender_split_cuda_peer PUBLIC ${CMAKE_SOURCE_DIR}/include)
  set_target_properties(slender_split_cuda_peer PROPERTIES
                        CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}"
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17)
  target_compile_options(slender_split_cuda_peer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(slender_split_cuda_peer)

  set(_sp_qwen4_kparts_shared "")
  set(_sp_qwen4_kparts_ncard "")
  foreach(_p RANGE 0 11)
    set(_fq ${CMAKE_CURRENT_BINARY_DIR}/kernels_qwen4_p${_p}.cu)
    file(GENERATE OUTPUT ${_fq} CONTENT "#define FNX_KPART ${_p}\n#include \"${_sp}/src/kernels.cu\"\n")
    if(_p EQUAL 0 OR _p EQUAL 5)
      list(APPEND _sp_qwen4_kparts_ncard ${_fq})
    else()
      list(APPEND _sp_qwen4_kparts_shared ${_fq})
    endif()
  endforeach()

  # Shared NCARD-independent Qwen4 kernel library: 8 heavy CUDA TUs (p1, p2, p3, p4, p6, p7, p8 + moe_mma.cu) compiled ONCE for TP2 + TP4!
  add_library(slender_split_qwen4_shared STATIC ${_sp_qwen4_kparts_shared} ${_sp}/src/moe_mma.cu)
  target_include_directories(slender_split_qwen4_shared PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                             ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(slender_split_qwen4_shared PRIVATE FNX_NCARD=2 FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0
                             FNX_QWEN4=1 FNX_HOSTRING=1 FNX_CUDA_PEER=1 FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB} FNX_DIR="${_sp}"
                             FNX_NS=fnx_q4_sh FNX_SHARED_NS=fnx_q4_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=0 FNX_SHARED_TU=1)
  target_compile_options(slender_split_qwen4_shared PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(slender_split_qwen4_shared)
  set_target_properties(slender_split_qwen4_shared PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
  target_link_libraries(slender_split_qwen4_shared PRIVATE ${_slender_gpu_runtime_target})

  foreach(_n ${SLENDER_SPLIT_QWEN4_CARDS})
    if(NOT _n MATCHES "^[248]$")
      message(FATAL_ERROR "SLENDER_SPLIT_QWEN4_CARDS: 2, 4 or 8, not ${_n}")
    endif()

    # Embedded Qwen4 split library linked directly into unified `slenderengine` binary
    if(_sp_fnx_embed)
      set(_qlib slender_split_qwen4_${_n}_lib)
      add_library(${_qlib} STATIC ${_sp_engine_core} ${_sp_qwen4_kparts_ncard})
      target_include_directories(${_qlib} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                                 ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
      target_compile_definitions(${_qlib} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_QWEN4=1
                                 FNX_HOSTRING=1 FNX_CUDA_PEER=1 FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB} FNX_DIR="${_sp}" SLENDER_HAVE_LORA=1
                                 FNX_NS=fnx_q4_${_n} FNX_SHARED_NS=fnx_q4_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1
                                 FNX_ENTRY_FN=slender_split_qwen4_${_n}_main)
      target_compile_options(${_qlib} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
      _fnx_apply_win32_flags(${_qlib})
      set_target_properties(${_qlib} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
      target_link_libraries(${_qlib} PUBLIC slender_split_qwen4_shared slender_split_cuda_peer CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
      if(_sp_df2)
        target_compile_definitions(${_qlib} PRIVATE FNX_DF2=1 FNX_EXL3=1)
        target_link_libraries(${_qlib} PUBLIC slender_split_df2_bridge)
      endif()
      if(TARGET slender_vision)
        target_compile_definitions(${_qlib} PRIVATE FNX_VISION=1)
        target_link_libraries(${_qlib} PUBLIC slender_vision)
      endif()
      target_link_libraries(slender PRIVATE ${_qlib})
      target_compile_definitions(slender PRIVATE SLENDER_HAS_EMBEDDED_SPLIT_QWEN4_${_n}=1)
    endif()

    # Optional standalone executable (EXCLUDE_FROM_ALL by default; enable via -DSLENDER_BUILD_SPLIT_STANDALONE=ON)
    set(_tq slenderengine-split-qwen4-${_n})
    add_executable(${_tq} ${_sp_standalone_excl} ${_sp_engine_core} ${_sp_qwen4_kparts_ncard})
    target_include_directories(${_tq} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                               ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(${_tq} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_QWEN4=1
                               FNX_HOSTRING=1 FNX_CUDA_PEER=1 FNX_PF_JOB=${SLENDER_SPLIT_PF_JOB} FNX_DIR="${_sp}" SLENDER_HAVE_LORA=1
                               FNX_NS=fnx_q4_${_n} FNX_SHARED_NS=fnx_q4_sh FNX_IS_NAMESPACED=1 FNX_USE_SHARED_KERNELS=1)
    target_compile_options(${_tq} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    _fnx_apply_win32_flags(${_tq})
    if(COMMAND slender_utf8_manifest)
      slender_utf8_manifest(${_tq})
    endif()
    set_target_properties(${_tq} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17
                          CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared
                          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_link_libraries(${_tq} PRIVATE slender_split_qwen4_shared slender_split_cuda_peer CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    if(_sp_df2)
      target_compile_definitions(${_tq} PRIVATE FNX_DF2=1 FNX_EXL3=1)
      target_link_libraries(${_tq} PRIVATE slender_split_df2)
    else()
      target_link_libraries(${_tq} PRIVATE slender_split_lora)
    endif()
    if(TARGET slender_vision)
      target_compile_definitions(${_tq} PRIVATE FNX_VISION=1)
      target_link_libraries(${_tq} PRIVATE slender_vision)
    endif()
  endforeach()
  if(_sp_df2)
    add_executable(split_exl3_parity_test EXCLUDE_FROM_ALL ${_sp}/tools/exl3_parity_test.cu ${_sp}/src/exl3_pack.cpp)
    target_include_directories(split_exl3_parity_test PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools)
    target_compile_definitions(split_exl3_parity_test PRIVATE FNX_NCARD=2 FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_27B=0 FNX_QWEN4=1 FNX_EXL3=1 FNX_IS_NAMESPACED=0 FNX_USE_SHARED_KERNELS=0)
    target_compile_options(split_exl3_parity_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    _fnx_apply_win32_flags(split_exl3_parity_test)
    set_target_properties(split_exl3_parity_test PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_link_libraries(split_exl3_parity_test PRIVATE slender_kernels slender_core ${_slender_gpu_runtime_target} Threads::Threads)
  endif()
endif()

# the CPU unit tests sFNX ships (split rule, ring plan, card checks, batch plan, rope, input parser): plain C++, no GPU
if(SLENDER_BUILD_TESTS)
  list(GET SLENDER_SPLIT_CARDS 0 _n0)
  set(_sp_unit_tests batch_plan_test pf_ring_plan_test card_check_test rope_test sfnx_input_test peer_policy_test selftest_policy_test)
  if(NOT WIN32)
    list(APPEND _sp_unit_tests rccl_policy_test)
  endif()
  foreach(_tt ${_sp_unit_tests})
    add_executable(split_${_tt} ${_sp}/tools/${_tt}.cpp)
    target_include_directories(split_${_tt} PRIVATE ${_sp}/src ${_sp}/tools)
    target_compile_definitions(split_${_tt} PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
    target_compile_features(split_${_tt} PRIVATE cxx_std_17)
    _fnx_apply_win32_flags(split_${_tt})
    set_target_properties(split_${_tt} PROPERTIES CUDA_ARCHITECTURES OFF)
    target_link_libraries(split_${_tt} PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
    add_test(NAME split_${_tt} COMMAND split_${_tt})
  endforeach()
  # the load-time conversion's oracle tool (tests/split/convert_check.py compares its output with gguf-py on a real file; not a ctest)
  add_executable(split_convert_dump ${_sp}/tools/convert_dump.cpp ${_sp}/src/gguf.cpp)
  target_include_directories(split_convert_dump PRIVATE ${_sp}/src ${_sp}/tools)
  target_compile_definitions(split_convert_dump PRIVATE FNX_NCARD=${_n0} FNX_27B=0)
  target_compile_features(split_convert_dump PRIVATE cxx_std_17)
  _fnx_apply_win32_flags(split_convert_dump)
  set_target_properties(split_convert_dump PROPERTIES CUDA_ARCHITECTURES OFF)
  target_link_libraries(split_convert_dump PRIVATE Threads::Threads)
  # the weight tiles of the prompt kernel run on a GPU against the file (tests/split/tile_check.py reads its output); not a ctest
  add_executable(split_moe_tile_test ${_sp}/tools/moe_tile_test.cu ${_sp}/src/gguf.cpp)
  target_include_directories(split_moe_tile_test PRIVATE ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                             ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(split_moe_tile_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0)
  target_compile_options(split_moe_tile_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(split_moe_tile_test)
  set_target_properties(split_moe_tile_test PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CXX_STANDARD 17)
  target_link_libraries(split_moe_tile_test PRIVATE Threads::Threads)
  # FNX_PFX_GDN_TC's tensor-core chunk scan against the sub-chunk kernels it replaces, one card, random inputs (not a ctest: needs a GPU)
  if(NOT _fnx_hip)
    add_executable(split_gdn_tc_test ${_sp}/tools/gdn_tc_test.cu)
    target_include_directories(split_gdn_tc_test PRIVATE ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(split_gdn_tc_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0)
    target_compile_options(split_gdn_tc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    _fnx_apply_win32_flags(split_gdn_tc_test)
    set_target_properties(split_gdn_tc_test PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CXX_STANDARD 17)
  endif()
  # fnx_run: sFNX's Linux lab test driver (uses dladdr, /proc/self/maps, popen; skipped on Windows)
  if(NOT WIN32)
    set(_sp_run_src ${_sp_engine_core})
    list(REMOVE_ITEM _sp_run_src ${_sp}/tools/sfnx.cpp)
    add_executable(split_fnx_run ${_sp_run_src} ${_sp}/tools/fnx_run.cpp ${_sp_kparts_ncard})
    set_source_files_properties(${_sp}/tools/fnx_run.cpp PROPERTIES LANGUAGE CUDA)
    target_include_directories(split_fnx_run PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(split_fnx_run PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${SLENDER_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1 FNX_DIR="${_sp}" SLENDER_HAVE_LORA=1
                               FNX_SHARED_NS=fnx_fnx_sh FNX_IS_NAMESPACED=0 FNX_USE_SHARED_KERNELS=1)
    target_compile_options(split_fnx_run PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extra-device-vectorization --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_fnx_run PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
    target_link_libraries(split_fnx_run PRIVATE slender_split_fnx_shared slender_split_lora CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    set_target_properties(split_fnx_run PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()

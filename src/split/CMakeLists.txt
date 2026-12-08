# slenderengine-split: the opt-in engine that splits EVERY layer of Qwen3.8-Flash-Next across 2-4 NVIDIA or AMD cards (sFNX, MIT,
# Copyright (c) 2026 John Fink, https://github.com/johnfink8/sfnx; third_party/sfnx/NOTICE.md).  Its own executable, one per card
# count and architecture, driven by serve/server.py through the same line protocol as `strata --serve`.  OFF by default
# (-DSTRATA_BUILD_SPLIT=ON), Linux + CUDA (sm_86) or Linux + HIP (-DSTRATA_ENABLE_HIP=ON, gfx1201: R9700, RX 9070), and nothing else
# in the tree depends on it. The HIP build compiles the same sources as HIP (FNX_HIP=1): gfx12 WMMA for the expert prompt kernel
# and the attention tiles (src/hip/mma.h, moe_mma.cuh), the driver's stream memory operations through hipStreamWrite/WaitValue32
# (src/hip/cuda.h), the rest through the tree's hip_compat shim plus src/hip/fnx_hip.h.
#
# No card ever writes into another card's memory: the buffers the cards exchange sums through live in page-locked host
# memory (src/engine.cu, src/prefill.cu), so no peer access is enabled, and tests/split/test_split_no_peer.py fails the
# build's tests if a peer API call appears in this directory.
#
#   STRATA_SPLIT_CARDS   card counts to build, e.g. "2;3" (default "2": 3 and 4 cards have not been run with the host exchange)
#   STRATA_SPLIT_ARCH    the one compute capability the kernels are built for (default: the first number in CMAKE_CUDA_ARCHITECTURES, else 86);
#                        the engine refuses a card of any other architecture
set(STRATA_SPLIT_CARDS "2" CACHE STRING "card counts slenderengine-split is built for (2, 3, 4)")
set(STRATA_SPLIT_ARCH "" CACHE STRING "single compute capability slenderengine-split is built for (legacy override, e.g. 86)")
set(STRATA_SPLIT_ARCHS "" CACHE STRING "compute capabilities slenderengine-split is built for (e.g. 86;89;120)")
set(STRATA_SPLIT_PF_JOB "64" CACHE STRING "rows of one expert per prompt-path job: 64 (default) or 128")
option(STRATA_SPLIT_QWEN4 "Build slenderengine-split-qwen4-N targets for Qwen4-35B-A3B" ON)
set(STRATA_SPLIT_QWEN4_CARDS "2;4" CACHE STRING "card counts slenderengine-split-qwen4 is built for (2, 4)")

set(_fnx_hip OFF)
if(STRATA_ENABLE_HIP AND NOT STRATA_ENABLE_CUDA AND NOT WIN32 AND NOT APPLE)
  set(_fnx_hip ON)
endif()
if(NOT _fnx_hip AND (NOT STRATA_ENABLE_CUDA OR APPLE))
  message(STATUS "STRATA_BUILD_SPLIT: needs a CUDA (Linux/Windows) or Linux HIP build, skipped")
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
set(_sp_ggml_dir "${STRATA_GGML_DIR}")
if((NOT _sp_ggml_dir OR NOT EXISTS "${_sp_ggml_dir}/ggml/src/ggml-cuda/vecdotq.cuh") AND DEFINED strata_llamacpp_SOURCE_DIR AND EXISTS "${strata_llamacpp_SOURCE_DIR}/ggml/src/ggml-cuda/vecdotq.cuh")
  set(_sp_ggml_dir "${strata_llamacpp_SOURCE_DIR}")
endif()
if(NOT _sp_ggml_dir OR NOT EXISTS "${_sp_ggml_dir}/ggml/src/ggml-cuda/vecdotq.cuh")
  message(WARNING "STRATA_BUILD_SPLIT: -DSTRATA_GGML_DIR=<llama.cpp checkout> is needed (its ggml-cuda headers); slenderengine-split skipped")
  return()
endif()
if(_fnx_hip)
  # one binary per card count with a code object for each listed architecture: gfx1201 (R9700, RX 9070; run), gfx1200 (RX 9060; same ISA, not run), and RDNA3
  # gfx11-generic = gfx1100 gfx1101 gfx1102 gfx1103 in one code object (RX 7000 and the 780M iGPU; the gfx11 WMMA path, hip/mma.h FNX_WMMA_GFX11; the self-test passes on a 780M,
  # no multi-card PC has run it). Only gfx1201 is automatic
  # (strata_control/split_engine.py AUTO_SPLIT_AMD_ARCHS); on another card the engine runs src/selftest.cu before it loads the model
  # STRATA_SPLIT_HIP_ARCHS names the split engine's code objects when they are not the tree's CMAKE_HIP_ARCHITECTURES (whose list the HIP backend checks for the main
  # engine and does not know gfx11-generic); empty: the tree's list
  set(STRATA_SPLIT_HIP_ARCHS "" CACHE STRING "code objects of slenderengine-split-N (gfx1201;gfx1200;gfx11-generic), empty: CMAKE_HIP_ARCHITECTURES")
  if(STRATA_SPLIT_HIP_ARCHS)
    set(_fnx_hip_archs ${STRATA_SPLIT_HIP_ARCHS})
  else()
    set(_fnx_hip_archs ${STRATA_HIP_ARCH_LIST})
  endif()
  set(_fnx_hip_ok gfx1100 gfx1101 gfx1102 gfx1103 gfx11-generic gfx1200 gfx1201)
  set(_fnx_hip_bad "")
  foreach(_a ${_fnx_hip_archs})
    if(NOT _a IN_LIST _fnx_hip_ok)
      list(APPEND _fnx_hip_bad ${_a})
    endif()
  endforeach()
  if(NOT _fnx_hip_archs OR _fnx_hip_bad)
    message(WARNING "STRATA_BUILD_SPLIT (HIP): the split engine builds for ${_fnx_hip_ok} only (got ${_fnx_hip_archs}), skipped")
    return()
  endif()
  set(STRATA_SPLIT_ARCH 1201)   # (FNX_ARCH is only compared with 80 and 70: any HIP value takes the WMMA paths)
else()
  # Multi-arch CUDA fatbin support: STRATA_SPLIT_ARCHS defaults to STRATA_SPLIT_ARCH if set, else CMAKE_CUDA_ARCHITECTURES
  if(STRATA_SPLIT_ARCHS)
    set(_fnx_cuda_archs_raw ${STRATA_SPLIT_ARCHS})
  elseif(STRATA_SPLIT_ARCH)
    set(_fnx_cuda_archs_raw ${STRATA_SPLIT_ARCH})
  elseif(CMAKE_CUDA_ARCHITECTURES)
    set(_fnx_cuda_archs_raw ${CMAKE_CUDA_ARCHITECTURES})
  else()
    set(_fnx_cuda_archs_raw 86)
  endif()
  set(_fnx_arch_nums "")
  set(_fnx_cuda_archs_real "")
  set(_fnx_min_arch 9999)
  foreach(_a ${_fnx_cuda_archs_raw})
    string(REGEX MATCH "[0-9]+" _num "${_a}")
    if(_num)
      list(FIND _fnx_arch_nums "${_num}" _seen)
      if(_seen EQUAL -1)
        list(APPEND _fnx_arch_nums "${_num}")
        list(APPEND _fnx_cuda_archs_real "${_num}-real")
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
  set(STRATA_SPLIT_ARCH ${_fnx_min_arch})
endif()

set(_sp ${CMAKE_CURRENT_SOURCE_DIR})
set(_sp_engine
    ${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/split_lora.cpp ${_sp}/src/store.cpp ${_sp}/src/moe_mma.cu ${_sp}/src/engine.cu
    ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu ${_sp}/src/session.cpp ${_sp}/src/batch.cpp ${_sp}/tools/sfnx.cpp)
if(_fnx_hip)
  list(APPEND _sp_engine ${_sp}/src/selftest.cu)   # the kernel self-test of a card Strata has not run the split on (hip/selftest_policy.hpp)
endif()
if(_fnx_hip)
  set(_fnx_lang HIP)
else()
  set(_fnx_lang CUDA)
endif()
set_source_files_properties(${_sp}/src/gguf.cpp ${_sp}/src/model.cpp ${_sp}/src/split_lora.cpp ${_sp}/src/store.cpp ${_sp}/src/session.cpp ${_sp}/src/batch.cpp
                            ${_sp}/tools/sfnx.cpp PROPERTIES LANGUAGE ${_fnx_lang})
if(_fnx_hip)
  set_source_files_properties(${_sp}/src/moe_mma.cu ${_sp}/src/engine.cu ${_sp}/src/engine_common.cu ${_sp}/src/prefill.cu ${_sp}/src/selftest.cu PROPERTIES LANGUAGE HIP)
endif()
# kernels.cu is compiled in nine parts (FNX_KPART), each with its share of the launchers, so the build runs in parallel
set(_sp_kparts "")
foreach(_p RANGE 0 8)
  set(_f ${CMAKE_CURRENT_BINARY_DIR}/kernels_p${_p}.cu)
  file(GENERATE OUTPUT ${_f} CONTENT "#define FNX_KPART ${_p}\n#include \"${_sp}/src/kernels.cu\"\n")
  if(_fnx_hip)
    set_source_files_properties(${_f} PROPERTIES LANGUAGE HIP GENERATED TRUE)
  endif()
  list(APPEND _sp_kparts ${_f})
endforeach()

# DFlash2 on the split (src/split/src/df2_bridge.*): the main tree's drafter (src/core/dflash2.cpp, bind() compiled out: it copies head rows between cards with
# the peer API, which this engine never calls) and its kernels, in a library of their own; the fnx sources see only df2_bridge.hpp. CUDA builds of the split
# must be configured with -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared (the engine links the shared runtime so the no-peer check can read its symbols)
set(_sp_df2 OFF)
if(TARGET strata_kernels AND TARGET strata_core)
  add_library(strata_split_df2 STATIC ${CMAKE_SOURCE_DIR}/src/core/dflash2.cpp ${_sp}/src/df2_bridge.cpp)
  target_compile_definitions(strata_split_df2 PRIVATE STRATA_DF2_NO_BIND=1)
  target_include_directories(strata_split_df2 PRIVATE ${_sp}/src)
  target_link_libraries(strata_split_df2 PUBLIC strata_kernels strata_core ${_strata_gpu_runtime_target})
  _fnx_apply_win32_flags(strata_split_df2)
  set(_sp_df2 ON)
endif()

# Standalone CUDA LoRA kernel library for split targets that do not link strata_kernels via strata_split_df2
# (e.g., split_fnx_run or builds without strata_core/strata_kernels). Zero peer calls.
if(NOT _fnx_hip)
  add_library(strata_split_lora STATIC ${CMAKE_SOURCE_DIR}/src/kernels/cuda/lora.cu)
  target_include_directories(strata_split_lora PUBLIC ${CMAKE_SOURCE_DIR}/include)
  target_compile_definitions(strata_split_lora PUBLIC STRATA_HAVE_LORA=1)
  set_target_properties(strata_split_lora PROPERTIES
                        CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}"
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17
                        CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(strata_split_lora PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(strata_split_lora)
endif()

foreach(_n ${STRATA_SPLIT_CARDS})
  if(NOT _n MATCHES "^[234]$")
    message(FATAL_ERROR "STRATA_SPLIT_CARDS: 2, 3 or 4, not ${_n}")
  endif()
  set(_t slenderengine-split-${_n})
  add_executable(${_t} ${_sp_engine} ${_sp_kparts})
  if(_fnx_hip)
    # HIP: src/hip first (cuda.h, mma.h stand-ins), the force-included fnx_hip.h after the tree's cuda_runtime.h shim
    target_include_directories(${_t} PRIVATE ${_sp}/src/hip ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda
                               ${_sp_ggml_dir}/ggml/src ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_27B=0 FNX_HOSTRING=1 FNX_HIP=1 GGML_USE_HIP=1
                               FNX_DIR="${_sp}")
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include ${_sp}/src/hip/fnx_hip.h>")
    target_link_libraries(${_t} PRIVATE strata_hip_runtime ${STRATA_HIP_BLAS_TARGETS})
    set_target_properties(${_t} PROPERTIES CXX_STANDARD 17 HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON HIP_ARCHITECTURES "${_fnx_hip_archs}")
    find_package(Threads REQUIRED)
    target_link_libraries(${_t} PRIVATE Threads::Threads)
    if(_sp_df2)
      target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
      target_link_libraries(${_t} PRIVATE strata_split_df2)
    endif()
    continue()
  endif()
  target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                             ${_sp_ggml_dir}/ggml/include)
  target_compile_definitions(${_t} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1 FNX_PF_JOB=${STRATA_SPLIT_PF_JOB}
                             FNX_DIR="${_sp}" STRATA_HAVE_LORA=1)
  target_compile_options(${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(${_t})
  if(COMMAND strata_utf8_manifest)
    strata_utf8_manifest(${_t})
  endif()
  set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17 RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  find_package(Threads REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  target_link_libraries(${_t} PRIVATE CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
  if(_sp_df2)
    target_compile_definitions(${_t} PRIVATE FNX_DF2=1)
    target_link_libraries(${_t} PRIVATE strata_split_df2)
  else()
    target_link_libraries(${_t} PRIVATE strata_split_lora)
  endif()
  if(TARGET strata_vision)
    target_include_directories(${_t} PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_compile_definitions(${_t} PRIVATE FNX_VISION=1)
    target_link_libraries(${_t} PRIVATE strata_vision)
  endif()
  # libcudart shared: every runtime call the binary can make is then visible to `nm -D --undefined-only` (the no-peer test reads it)
  set_target_properties(${_t} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endforeach()

# Qwen4-35B-A3B split targets (slenderengine-split-qwen4-2, slenderengine-split-qwen4-4): CUDA PLX P2P peer push lives in
# src/kernels/cuda/split_cuda_peer.cu (linked ONLY here, never into Flash-Next slenderengine-split-*), with automatic
# fallback to FNX_HOSTRING when peer access is unavailable or FNX_PEER=0 / STRATA_NO_P2P=1.
if(STRATA_SPLIT_QWEN4 AND NOT _fnx_hip)
  find_package(Threads REQUIRED)
  find_package(CUDAToolkit REQUIRED)
  add_library(strata_split_cuda_peer STATIC ${CMAKE_SOURCE_DIR}/src/kernels/cuda/split_cuda_peer.cu)
  target_include_directories(strata_split_cuda_peer PUBLIC ${CMAKE_SOURCE_DIR}/include)
  set_target_properties(strata_split_cuda_peer PROPERTIES
                        CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}"
                        CUDA_STANDARD 17
                        CUDA_STANDARD_REQUIRED ON
                        CXX_STANDARD 17
                        CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(strata_split_cuda_peer PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(strata_split_cuda_peer)

  set(_sp_qwen4_kparts "")
  foreach(_p RANGE 0 8)
    set(_fq ${CMAKE_CURRENT_BINARY_DIR}/kernels_qwen4_p${_p}.cu)
    file(GENERATE OUTPUT ${_fq} CONTENT "#define FNX_KPART ${_p}\n#include \"${_sp}/src/kernels.cu\"\n")
    list(APPEND _sp_qwen4_kparts ${_fq})
  endforeach()

  foreach(_n ${STRATA_SPLIT_QWEN4_CARDS})
    if(NOT _n MATCHES "^[248]$")
      message(FATAL_ERROR "STRATA_SPLIT_QWEN4_CARDS: 2, 4 or 8, not ${_n}")
    endif()
    set(_tq slenderengine-split-qwen4-${_n})
    add_executable(${_tq} ${_sp_engine} ${_sp_qwen4_kparts})
    target_include_directories(${_tq} PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools
                               ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(${_tq} PRIVATE FNX_NCARD=${_n} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_QWEN4=1
                               FNX_HOSTRING=1 FNX_CUDA_PEER=1 FNX_PF_JOB=${STRATA_SPLIT_PF_JOB} FNX_DIR="${_sp}" STRATA_HAVE_LORA=1)
    target_compile_options(${_tq} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    _fnx_apply_win32_flags(${_tq})
    if(COMMAND strata_utf8_manifest)
      strata_utf8_manifest(${_tq})
    endif()
    set_target_properties(${_tq} PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17
                          CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17 CUDA_RUNTIME_LIBRARY Shared
                          RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_link_libraries(${_tq} PRIVATE strata_split_cuda_peer CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    if(_sp_df2)
      target_compile_definitions(${_tq} PRIVATE FNX_DF2=1)
      target_link_libraries(${_tq} PRIVATE strata_split_df2)
    else()
      target_link_libraries(${_tq} PRIVATE strata_split_lora)
    endif()
    if(TARGET strata_vision)
      target_compile_definitions(${_tq} PRIVATE FNX_VISION=1)
      target_link_libraries(${_tq} PRIVATE strata_vision)
    endif()
  endforeach()
endif()

# the CPU unit tests sFNX ships (split rule, ring plan, card checks, batch plan, rope, input parser): plain C++, no GPU
if(STRATA_BUILD_TESTS)
  list(GET STRATA_SPLIT_CARDS 0 _n0)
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
    find_package(Threads REQUIRED)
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
  target_compile_definitions(split_moe_tile_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0)
  target_compile_options(split_moe_tile_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
  _fnx_apply_win32_flags(split_moe_tile_test)
  set_target_properties(split_moe_tile_test PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CXX_STANDARD 17)
  target_link_libraries(split_moe_tile_test PRIVATE Threads::Threads)
  # FNX_PFX_GDN_TC's tensor-core chunk scan against the sub-chunk kernels it replaces, one card, random inputs (not a ctest: needs a GPU)
  if(NOT _fnx_hip)
    add_executable(split_gdn_tc_test ${_sp}/tools/gdn_tc_test.cu)
    target_include_directories(split_gdn_tc_test PRIVATE ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(split_gdn_tc_test PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0)
    target_compile_options(split_gdn_tc_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    _fnx_apply_win32_flags(split_gdn_tc_test)
    set_target_properties(split_gdn_tc_test PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CXX_STANDARD 17)
  endif()
  # fnx_run: sFNX's Linux lab test driver (uses dladdr, /proc/self/maps, popen; skipped on Windows)
  if(NOT WIN32)
    set(_sp_run_src ${_sp_engine})
    list(REMOVE_ITEM _sp_run_src ${_sp}/tools/sfnx.cpp)
    add_executable(split_fnx_run ${_sp_run_src} ${_sp}/tools/fnx_run.cpp ${_sp_kparts})
    set_source_files_properties(${_sp}/tools/fnx_run.cpp PROPERTIES LANGUAGE CUDA)
    target_include_directories(split_fnx_run PRIVATE ${CMAKE_SOURCE_DIR}/include ${_sp}/src ${_sp}/tools ${_sp_ggml_dir}/ggml/src/ggml-cuda ${_sp_ggml_dir}/ggml/src
                               ${_sp_ggml_dir}/ggml/include)
    target_compile_definitions(split_fnx_run PRIVATE FNX_NCARD=${_n0} FNX_ARCH=${STRATA_SPLIT_ARCH} FNX_ARCH_LIST="${_fnx_arch_list}" FNX_27B=0 FNX_HOSTRING=1 FNX_DIR="${_sp}" STRATA_HAVE_LORA=1)
    target_compile_options(split_fnx_run PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets>)
    set_target_properties(split_fnx_run PROPERTIES CUDA_ARCHITECTURES "${_fnx_cuda_archs_real}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CXX_STANDARD 17)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(split_fnx_run PRIVATE strata_split_lora CUDA::cublas CUDA::cublasLt CUDA::cuda_driver Threads::Threads)
    set_target_properties(split_fnx_run PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
  endif()
endif()

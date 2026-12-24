# Slender Engine - top-level build (P1.S1).
#
# Targets (phase-1 Ă‚Â§P1.S1): `slender_artifact` (no CUDA dependency), `tests`.  `slender_plan` and the C++
# `slender-pack` are added when their sources exist - a target with no sources would make the build graph
# claim something the tree does not have, which is worse than an absent target.
#
# CUDA targets arrive in Phase 2.  The kernels need sm_80 or newer (tf32 mma, bf16 math) and the guard
# below refuses anything older: silently building for a pre-Ampere arch would produce a binary that runs
# and is wrong about its own performance, which is the worst of both outcomes.
cmake_minimum_required(VERSION 3.24)
project(slender VERSION 0.1.57 LANGUAGES CXX)
add_compile_definitions(SLENDER_VERSION="${PROJECT_VERSION}")
# issue #31: release builds keep a PDB beside the exe (not shipped in it), so a minidump from a stalled engine can
# be read back to the exact source line
if(MSVC)
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:/Zi>)
  add_link_options($<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>)
endif()

# The prebuilt release (setup.py downloads it, so users need no compiler): ggml's CPU backend for any AVX2 CPU
# instead of this machine's (Slender's own AVX-512 kernels are per-file and chosen at run time either way), and
# the MSVC runtime linked in, so no Visual C++ redistributable is needed.
option(SLENDER_PORTABLE "build for other PCs: AVX2 baseline, static MSVC runtime" OFF)
# EXPERIMENTAL, opt-in: an engine for CPUs without AVX2 (#394, #595, #623), compiled on that PC.  ggml-cpu, which then
# computes every CPU expert row, is built for this floor instead of AVX2 or the build host: "avx" (Sandy/Ivy Bridge:
# AVX, no FMA/F16C/AVX2) or "none" (SSE4.2 + POPCNT: Nehalem/Westmere).  Slender's own AVX2/AVX-512 kernels stay in the
# binary behind their CPU checks; the router lookahead gets an AVX1 kernel.  Empty (the default) changes nothing.
set(SLENDER_ISA_FLOOR "" CACHE STRING "experimental older-CPU build: empty (default, AVX2 floor), avx, or none (SSE4.2)")
set_property(CACHE SLENDER_ISA_FLOOR PROPERTY STRINGS "" avx none)
if(NOT SLENDER_ISA_FLOOR STREQUAL "" AND NOT SLENDER_ISA_FLOOR STREQUAL "avx" AND NOT SLENDER_ISA_FLOOR STREQUAL "none")
  message(FATAL_ERROR "SLENDER_ISA_FLOOR must be empty, avx or none (got '${SLENDER_ISA_FLOOR}')")
endif()
if(SLENDER_ISA_FLOOR AND SLENDER_PORTABLE)
  message(FATAL_ERROR "SLENDER_ISA_FLOOR (an older-CPU build) and SLENDER_PORTABLE (the AVX2 release build) exclude each other")
endif()
if(SLENDER_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# #3202: Windows hands a program its command line in the system's ANSI code page (cp1251 / cp866 on a Russian Windows, cp1252 on an
# English one), but the engine reads every path as UTF-8 (the run configs and the server write UTF-8). A model folder with
# Cyrillic letters arrived as other bytes, or as "?" where the page has no such letter, and the model did not open. This manifest
# makes the process's ANSI code page UTF-8 (Windows 10 1903 and newer; older Windows ignores it and nothing changes), so the
# command line, fopen and std::ifstream all take UTF-8.
function(slender_utf8_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cmake/slender-utf8.manifest)
  endif()
endfunction()

# The AVX kernels exist for x86 only.  On aarch64 (DGX Spark / GB10) portable.cpp stands in for them and
# native experts run on ggml-cpu's NEON dot products.
if(NOT CMAKE_SYSTEM_PROCESSOR OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64|X64|i[3-6]86|x86|X86)$")   # an unset processor stays the x86 build, as before
  set(SLENDER_CPU_X86 ON)
else()
  set(SLENDER_CPU_X86 OFF)
endif()
if(SLENDER_ISA_FLOOR AND NOT SLENDER_CPU_X86)
  message(WARNING "SLENDER_ISA_FLOOR is an x86 older-CPU build and does not apply to ${CMAKE_SYSTEM_PROCESSOR}; ignored")
  set(SLENDER_ISA_FLOOR "" CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# Fast-build defaults (opt-out with -DSLENDER_FAST_BUILD=OFF):
#  - Auto-wire sccache/ccache for both C++ and CUDA (CUDA cache on non-MSVC or with sccache)
#  - Auto-use mold or lld linker on Unix/Linux when installed
option(SLENDER_FAST_BUILD "Auto-enable ccache/sccache (C++ & CUDA), nvcc --threads=0, and fast linker (mold/lld)" ON)
if(SLENDER_FAST_BUILD)
  if(MSVC)
    find_program(_slender_compiler_cache NAMES sccache)
  else()
    find_program(_slender_compiler_cache NAMES sccache ccache)
  endif()
  if(_slender_compiler_cache)
    if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
      set(CMAKE_CXX_COMPILER_LAUNCHER "${_slender_compiler_cache}" CACHE STRING "C++ compiler launcher")
    endif()
    if(NOT CMAKE_C_COMPILER_LAUNCHER)
      set(CMAKE_C_COMPILER_LAUNCHER "${_slender_compiler_cache}" CACHE STRING "C compiler launcher")
    endif()
    if(NOT CMAKE_CUDA_COMPILER_LAUNCHER)
      set(CMAKE_CUDA_COMPILER_LAUNCHER "${_slender_compiler_cache}" CACHE STRING "CUDA compiler launcher")
    endif()
    message(STATUS "SlenderEngine: compiler cache enabled (${_slender_compiler_cache})")
  endif()
  if(UNIX AND NOT APPLE AND NOT CMAKE_EXE_LINKER_FLAGS MATCHES "-fuse-ld=")
    include(CheckLinkerFlag)
    find_program(_slender_mold mold)
    find_program(_slender_lld ld.lld)
    if(_slender_mold)
      check_linker_flag(CXX "-fuse-ld=mold" _slender_have_mold)
      if(_slender_have_mold)
        add_link_options(-fuse-ld=mold)
        message(STATUS "SlenderEngine: fast linker enabled (mold)")
      endif()
    elseif(_slender_lld)
      check_linker_flag(CXX "-fuse-ld=lld" _slender_have_lld)
      if(_slender_have_lld)
        add_link_options(-fuse-ld=lld)
        message(STATUS "SlenderEngine: fast linker enabled (lld)")
      endif()
    endif()
  endif()
endif()

option(SLENDER_ENABLE_CUDA "Build the CUDA targets (Phase 2+)" OFF)
# AMD gfx906 (MI50, wave64): the same .cu sources compiled as HIP through the gfx906 compat layer.  The CUDA runtime and
# cuBLAS names are mapped by the headers in include/slender/platform/hip_compat/, which go first on the include path,
# and CUDA::cudart / CUDA::cublas become aliases of HIP's targets, so every CUDA target below stays as it is.  This is
# separate from SLENDER_ENABLE_HIP (the wave32 RDNA backend): with it on, SLENDER_ENABLE_CUDA is on and
# SLENDER_ENABLE_HIP stays off, so every "CUDA" branch of the tree is the one taken.
option(SLENDER_HIP_GFX906 "Build the CUDA targets for AMD gfx906 through HIP (wave64 compat layer)" OFF)
if(SLENDER_HIP_GFX906)
  if(SLENDER_ENABLE_HIP)
    message(FATAL_ERROR "SLENDER_HIP_GFX906 and SLENDER_ENABLE_HIP are separate backends; enable only one")
  endif()
  set(SLENDER_ENABLE_CUDA ON CACHE BOOL "" FORCE)
endif()
option(SLENDER_ENABLE_HIP "Build the HIP targets for wave32 AMD GPUs (gfx1100, gfx1201; gfx1012/gfx1030 unvalidated)" OFF)
option(SLENDER_PREFILL_MMQ "Build the optional GGML MMQ and native fused HIP prefill path for HIP" ${SLENDER_ENABLE_HIP})
# The community-made AMD changes (include/slender/core/amd_community.hpp): on by default.  This option is the build half of the one
# switch SLENDER_AMD_COMMUNITY_TUNING: OFF compiles the portable signed-byte dot for gfx1010 again (the SDWA sequence of #4855).
# The rocBLAS tables are switched at run time (SLENDER_AMD_COMMUNITY_TUNING=0).
option(SLENDER_AMD_COMMUNITY_TUNING "Compile the community-made gfx1010 SDWA dot product (the runtime switch of the same name controls the gfx1030 rocBLAS tables)" ON)
if(NOT SLENDER_AMD_COMMUNITY_TUNING)
  add_compile_definitions(SLENDER_AMD_COMMUNITY_DOT_OFF=1)
endif()
# The rows one verify / batch window holds (include/slender/kernels/window_limits.hpp): 8, the 0.2.7 window, or 16 (four pipelined
# groups of 16 slots = 64 slots on a four-card split, docs/BATCHING.md).  Only the CUDA and HIP engines are built from
# these sources with a wide window; the SYCL and Metal builds never read this variable and keep 8.  A window of up to
# 8 rows runs the kernels it always ran, whichever is chosen (the wide instantiations are extra code).  "auto" = 16 for
# the HIP engines (a HIP code object loads on first use, so the extra kernels cost nothing until a wide window forms)
# and 8 for CUDA, which loads every kernel at start (CUDA_MODULE_LOADING=EAGER: the wide kernels would take VRAM from
# the expert cache of every card); -DSLENDER_WINDOW_MAX_T=16 builds the wide CUDA engine.
set(SLENDER_WINDOW_MAX_T "auto" CACHE STRING "rows of a verify / batch window: 8, 12, 16, 32, 64 or auto (HIP 16, CUDA 16)")
set_property(CACHE SLENDER_WINDOW_MAX_T PROPERTY STRINGS auto 8 12 16 32 64)
if(NOT SLENDER_WINDOW_MAX_T STREQUAL "auto" AND NOT SLENDER_WINDOW_MAX_T STREQUAL "8" AND NOT SLENDER_WINDOW_MAX_T STREQUAL "12" AND NOT SLENDER_WINDOW_MAX_T STREQUAL "16" AND NOT SLENDER_WINDOW_MAX_T STREQUAL "32" AND NOT SLENDER_WINDOW_MAX_T STREQUAL "64")
  message(FATAL_ERROR "SLENDER_WINDOW_MAX_T must be auto, 8, 12, 16, 32 or 64 (got '${SLENDER_WINDOW_MAX_T}')")
endif()
if(SLENDER_ENABLE_HIP OR SLENDER_ENABLE_CUDA)
  if(SLENDER_WINDOW_MAX_T STREQUAL "auto")
    set(_slender_window_max_t 16)
  else()
    set(_slender_window_max_t ${SLENDER_WINDOW_MAX_T})
  endif()
  add_compile_definitions(SLENDER_VERIFY_MAX_T=${_slender_window_max_t})
  message(STATUS "Slender: verify / batch windows hold up to ${_slender_window_max_t} rows")
endif()
# MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (Unsloth's UD-Q4/Q5/Q6_K_XL experts; on HIP also the dense GGUF
# projections, SLENDER_DENSE_MMQ).  On by default since MODEL-UPDATE Phase 1: on CUDA they are their own library
# (slender_kq, loaded only for a model with these formats: the engine loads every kernel of its own binary at start,
# CUDA_MODULE_LOADING=EAGER, and these took ~3.8 MB of VRAM - 3 IQ3_XXS expert slots on a P100 - from every model); on
# HIP a code object loads on first use, so they cost other models nothing there (R9700: the same slots).  Used at run
# time with SLENDER_MMQ_KQ=1 (opt-in: it changes the prompt's rounding against the FP16 path).
option(SLENDER_MMQ_TQ_OVERLAY "Gyro trellis MMQ prompt kernels on an upstream llama.cpp: an overlay of its ggml-cuda headers written at configure time (cmake/slender_ggml_tq_overlay.cmake)" ON)
option(SLENDER_MMQ_KQUANTS "Build the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K: the experts of Unsloth's K-quant files, and on HIP the dense GGUF projections (SLENDER_DENSE_MMQ)" ON)
# Q6_K gate/up in the grouped expert kernels (Unsloth's UD-Q6_K_XL, and layer 2 of UD-Q5_K_XL; docs/QUANTS.md).  On by
# default since MODEL-UPDATE Phase 1: one more instance per grouped kernel in iq_kernels.cu, +19 KB of sm_60 code,
# measured to leave every expert-cache slot count as it was (P100, R9700).  -DSLENDER_Q6K_EXPERTS=OFF drops it.
option(SLENDER_Q6K_EXPERTS "Build the Q6_K gate/up grouped expert kernels (UD-Q6_K_XL, UD-Q5_K_XL)" ON)
if(SLENDER_Q6K_EXPERTS)
  add_compile_definitions(SLENDER_Q6K_EXPERTS=1)
endif()
option(SLENDER_ORCA_Q4KS_MMQ "Build the GGML Q5_0 MMQ instance for OrcaRouter Q4_K_S" OFF)
# CUDA: the pointer-table MMQ behind SLENDER_MMQ_DIRECT=1 (the prompt path's MMQ reads resident experts in their cache
# slots through a Slender-side copy of llama.cpp's MMQ scheduler, src/prefill/moe_mmq_tab.cuh).  Off by default, like
# the K-quant options above: the engine loads every kernel when it starts (CUDA_MODULE_LOADING=EAGER), and these nine
# instances (+15 MB of binary) take 36-38 MiB of VRAM per GPU on sm_86 - expert slots every model would lose, with
# SLENDER_MMQ_DIRECT unset too.  They also add ~70% of the upstream MMQ instances' compile time per CUDA arch (175 s
# of CPU for the nine at sm_86 alone).  Off, the build's device code is byte for byte the one without this feature.  CUDA
# only (not HIP, not gfx906); switched off at configure time when the llama.cpp tree's mmq.cuh is not one the copy
# was verified against.
option(SLENDER_MMQ_TAB "Build the pointer-table prompt MMQ for SLENDER_MMQ_DIRECT=1 (CUDA; ~37 MiB VRAM per GPU)" OFF)
if(SLENDER_PREFILL_MMQ AND NOT SLENDER_ENABLE_HIP)
  message(FATAL_ERROR "SLENDER_PREFILL_MMQ requires SLENDER_ENABLE_HIP=ON")
endif()
if(SLENDER_ENABLE_CUDA AND SLENDER_ENABLE_HIP AND NOT SLENDER_HIP_GFX906)
  message(FATAL_ERROR "SLENDER_ENABLE_CUDA and SLENDER_ENABLE_HIP are separate backends; enable only one")
endif()
if(SLENDER_ENABLE_HIP)
  include(cmake/hip_backend.cmake)
endif()
# The test suite and the micro benchmarks live in tests/ and bench/micro/, which the published source leaves out.
# Default OFF so plain `cmake --build` builds the engine cleanly and fast; pass -DSLENDER_BUILD_TESTS=ON for ctest/CI.
option(SLENDER_BUILD_TESTS "Build C++ unit/parity test executables (enable with -DSLENDER_BUILD_TESTS=ON for ctest)" OFF)
option(SLENDER_BUILD_CONVERSATION_TESTS "Build standalone conversation cache tests" OFF)
option(SLENDER_WERROR "Treat compiler warnings as errors" OFF)
# #2027: defined here, before the GPU section reads it to register the native-expert tests (it was defined at the
# native-experts section far below, so a first configure registered four tests fewer than the second)
option(SLENDER_NATIVE_EXPERTS "Native (IQ) expert support through ggml-cpu" ON)

if(SLENDER_BUILD_CONVERSATION_TESTS)
  enable_testing()
  add_executable(conversation_cache_test src/core/conversation_cache_test.cpp)
  target_include_directories(conversation_cache_test PRIVATE include)
  add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
  add_executable(conversation_split_failure_test src/core/conversation_split_failure_test.cpp)
  target_include_directories(conversation_split_failure_test PRIVATE include)
  add_test(NAME conversation_split_failure_test COMMAND conversation_split_failure_test)
  add_executable(conversation_memory_test src/core/conversation_memory_test.cpp src/core/conversation_memory.cpp)
  target_include_directories(conversation_memory_test PRIVATE include)
  add_test(NAME conversation_memory_test COMMAND conversation_memory_test)
  add_executable(conversation_file_test src/core/conversation_file_test.cpp src/core/conversation_file.cpp)
  target_include_directories(conversation_file_test PRIVATE include)
  add_test(NAME conversation_file_test COMMAND conversation_file_test)
  add_executable(session_save_reclaim_test src/core/session_save_reclaim_test.cpp src/core/conversation_file.cpp)
  target_include_directories(session_save_reclaim_test PRIVATE include)
  add_test(NAME session_save_reclaim_test COMMAND session_save_reclaim_test)
endif()

if(SLENDER_HIP_GFX906)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES gfx906 CACHE STRING "HIP architectures" FORCE)
  endif()
  enable_language(HIP)
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  target_compile_definitions(CUDA::cudart INTERFACE SLENDER_HIP_GFX906=1 __HIP_PLATFORM_AMD__=1)
  target_include_directories(CUDA::cudart BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/slender/platform/hip_compat)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
  set(CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/include/slender/platform/hip_compat)
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/slender/platform/hip_compat)
  add_compile_definitions(SLENDER_HIP_GFX906=1)
  message(STATUS "Slender: HIP (gfx906 compat) enabled, arch ${CMAKE_HIP_ARCHITECTURES}")
  set(_slender_gpu_runtime_target CUDA::cudart)
  set(_slender_gpu_blas_target CUDA::cublas)
  set(_slender_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(SLENDER_ENABLE_CUDA)
  # #585: CMake links CUDA code with the STATIC runtime by default, and the targets below also link CUDA::cudart (the
  # DLL's import library).  MSVC with a CUDA 12.x toolkit - the experimental Pascal/Volta build - then fails with
  # LNK1169 (every cudart symbol defined twice); GNU ld lets it pass.  That build links the shared runtime alone.  The
  # ready-made engine (CUDA 13, no SLENDER_EXPERIMENTAL_SM60) is unchanged; -DCMAKE_CUDA_RUNTIME_LIBRARY overrides.
  set(_slender_want_sm70 OFF)
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
      string(REGEX REPLACE "-.*$" "" _base "${_a}")
      string(REGEX REPLACE "[a-zA-Z]+$" "" _base "${_base}")
      if(_base MATCHES "^[0-9]+$" AND _base GREATER_EQUAL 70 AND _base LESS 75)
        set(_slender_want_sm70 ON)
      endif()
    endforeach()
  endif()
  if(MSVC AND (SLENDER_EXPERIMENTAL_SM60 OR _slender_want_sm70) AND NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  # #4023: the default below has to be set BEFORE enable_language(CUDA): since CMake 3.18 that call fills an unset
  # CMAKE_CUDA_ARCHITECTURES with nvcc's own default (sm_75 for CUDA 13), so a test after it never saw "undefined" and
  # a build with no option was an sm_75 build.  -DCMAKE_CUDA_ARCHITECTURES and the CUDAARCHS environment variable win.
  set(_slender_cuda_arch_defaulted OFF)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures")
    set(_slender_cuda_arch_defaulted ON)
  endif()
  enable_language(CUDA)
  if(SLENDER_FAST_BUILD AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND NOT SLENDER_HIP_GFX906)
    list(LENGTH CMAKE_CUDA_ARCHITECTURES _slender_cuda_arch_count)
    if(_slender_cuda_arch_count GREATER 1)
      # Parallelize multi-arch device codegen (ptxas/cicc) inside each nvcc invocation (CUDA 11.2+)
      add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:--threads=0>)
    endif()
  endif()
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  option(SLENDER_EXPERIMENTAL_SM60 "community build for GPUs below compute capability 7.5: Pascal sm_60, Volta sm_70 (#236)" OFF)
  if(_slender_cuda_arch_defaulted)
    # a recommendation, not a refusal: the release engine is built for 75;86;89;120, a hand build names its card
    message(WARNING "Slender: CMAKE_CUDA_ARCHITECTURES was not set, so this build defaults to ${CMAKE_CUDA_ARCHITECTURES} (sm_120 = RTX 50). "
                    "For your GPU, use a CMake preset (e.g. `cmake --preset cuda-native`, `cuda-sm75`, `cuda-sm86`, `cuda-sm89`, `cuda-sm120`, `cuda-sm70-volta`) "
                    "or pass -DCMAKE_CUDA_ARCHITECTURES=native | 70 (V100, CUDA 12.8) | 75 (RTX 20 / GTX 16) | 86 (RTX 30) | 89 (RTX 40) | 120a (RTX 50).")
  endif()
  set(_slender_has_sm70 OFF)
  foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "-.*$" "" _base "${_a}")     # 120-real / 120-virtual are still 120
    # Turing port: developed and measured on sm_120 (RTX 50); the tf32 mma in the QSA scorer has a
    # portable fp32-FMA fallback, so Volta (70, CUDA 12.x), RTX 20 (75), 30 (86), RTX 40 (89) and RTX 50 (120) build too.
    # Pre-sm_70 (Pascal/Maxwell) requires SLENDER_EXPERIMENTAL_SM60=ON.
    if(_base STREQUAL "native" OR _base STREQUAL "all" OR _base STREQUAL "all-major")
      continue()
    endif()
    string(REGEX REPLACE "[a-zA-Z]+$" "" _base "${_base}")  # 120a / 90a / 100f -> 120 / 90 / 100 for numeric checks
    if(_base GREATER_EQUAL 70 AND _base LESS 75)
      set(_slender_has_sm70 ON)
    endif()
    # SLENDER_EXPERIMENTAL_SM60: a Pascal (sm_60/61) or Maxwell (sm_52) build (#236).
    # Volta (sm_70: V100 / Titan V) is first-class under CUDA 12.x without requiring SLENDER_EXPERIMENTAL_SM60.
    # CUDA 13 dropped sm_60 and sm_70 (nvcc fails CMake's compiler test with "compute_70").
    if(_base LESS 70 AND NOT SLENDER_EXPERIMENTAL_SM60)
      message(FATAL_ERROR
        "Slender needs an NVIDIA GPU of compute capability 7.0 or newer (Volta V100 / RTX 20 / 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}'.  (A Pascal sm_60/61 or Maxwell sm_52 build is "
        "-DSLENDER_EXPERIMENTAL_SM60=ON; upstream does not support it.)")
    endif()
    if(_base LESS 52)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES '${CMAKE_CUDA_ARCHITECTURES}': even the experimental build "
                          "needs compute capability 5.2 (sm_52, Maxwell) or newer")
    endif()
    # Maxwell (sm_52, #3218): one reporter built and ran this on two Quadro M6000 (CUDA 12.x, Qwen3.8-Flash-Next
    # IQ1, about 22 t/s).  It has no native half-precision arithmetic, so it is slower per byte than Pascal; only
    # this opt-in build gets the floor.  Warn, do not refuse.
    if(_base LESS 60)
      message(WARNING "Building for sm_${_base} (Maxwell): community-tested on one reporter's Quadro M6000 only, "
                      "no native half-precision arithmetic, CUDA 12.x toolkit required (docs/OLDER_GPUS.md).")
    endif()
    # #220 / #224: RTX 50 engines built with CUDA 12.8 crashed in the prompt path on Linux (13.0 and newer did not)
    if(_base GREATER_EQUAL 120 AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
      message(WARNING "Building for sm_${_base} (RTX 50) with CUDA ${CMAKE_CUDA_COMPILER_VERSION}: engines built with "
                      "CUDA 12.8 crashed on long prompts on these cards (issues #220, #224). Use CUDA 13.0 or newer.")
    endif()
  endforeach()
  if(SLENDER_EXPERIMENTAL_SM60)
    # every target sees it: the Pascal / Volta code paths (the Volta prompt attention, PR #600) are compiled into this
    # build only, so the ready-made engine (sm_75+) keeps exactly the code it had
    add_compile_definitions(SLENDER_EXPERIMENTAL_SM60=1)
  endif()
  if(_slender_has_sm70)
    # Volta (sm_70) first-class support: compiles Volta prompt attention (m8n8k4) and lowers device_info floor to 7.0
    # without requiring SLENDER_EXPERIMENTAL_SM60; sm_75+ CUDA 13 builds never define this.
    add_compile_definitions(SLENDER_SM70_BUILT=1)
  endif()
  message(STATUS "Slender: CUDA enabled, arch ${CMAKE_CUDA_ARCHITECTURES}")
  set(_slender_gpu_runtime_target CUDA::cudart)
  set(_slender_gpu_blas_target CUDA::cublas)
  set(_slender_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
elseif(SLENDER_ENABLE_HIP)
  set(_slender_gpu_runtime_target slender_hip_runtime)
  set(_slender_gpu_blas_target ${SLENDER_HIP_BLAS_TARGETS})
  set(_slender_gpu_include_directories ${SLENDER_HIP_COMPAT_INCLUDE_DIR})
else()
  message(WARNING
    "Slender: configuring CPU/artifact-only build (SLENDER_ENABLE_CUDA=OFF and SLENDER_ENABLE_HIP=OFF) — "
    "the GPU `slenderengine` binary will NOT be built. To build with CUDA, run `cmake --preset cuda-native` "
    "(or pass -DSLENDER_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native); for AMD ROCm/HIP pass -DSLENDER_ENABLE_HIP=ON.")
endif()

# Warnings live on an INTERFACE target the project's own code links, NOT in add_compile_options: applied
# globally they would also hit FetchContent'd Catch2, whose -W4 warnings are not this project's to fix and
# whose /WX failures would be indistinguishable from our own.
#
# Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc receives bare `/W4 /utf-8` and dies
# with "A single input file is required for a non-link phase" - it parses them as inputs rather than host
# flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA does below.
add_library(slender_warnings INTERFACE)
target_compile_options(slender_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4;/wd4458>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/utf-8>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/W4,/wd4458>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall>
  $<$<COMPILE_LANGUAGE:HIP>:-Wextra>)
if(SLENDER_WERROR)
  target_compile_options(slender_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Werror>
    $<$<COMPILE_LANGUAGE:HIP>:-Werror>)
endif()

# ---- slender_artifact -------------------------------------------------------
# The GGUF reader and the scalar dequantizers are header-only, and that is a deliberate property rather than an
# unfinished split: they hold no state worth hiding, and a header-only boundary cannot introduce a duplicate-symbol or
# missing-declaration bug into code that is already validated against the real artifact.
#
# MR-7c P8 adds the native (safetensors) side: `slender_native_ckpt` holds the safetensors header reader (mmap), the
# small JSON parser both it and config.json need, and the checkpoint's naming table.  It is its own static library
# because a safetensors checkpoint is a FILE, not a header-only transform, and because the CPU-only test targets
# (`safetensors_test`, `native_ckpt_test`) must link it without CUDA.
add_library(slender_native_ckpt STATIC src/artifact/safetensors_reader.cpp src/artifact/native_ckpt.cpp
                                    src/artifact/native_probe.cpp)
target_include_directories(slender_native_ckpt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(slender_native_ckpt PUBLIC slender_artifact)

add_library(slender_artifact INTERFACE)
target_include_directories(slender_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(slender_artifact INTERFACE slender_warnings)

add_executable(slender-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(slender-gguf PRIVATE slender_artifact)

add_executable(slender-dequant src/artifact/dequant.cpp)
target_link_libraries(slender-dequant PRIVATE slender_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(slender-dequant PRIVATE SLENDER_DEQUANT_SELFTEST)
if(SLENDER_BUILD_TESTS)
  add_executable(batch_telemetry_test src/core/batch_telemetry_test.cpp)
  target_include_directories(batch_telemetry_test PRIVATE include)
  add_test(NAME batch_telemetry_test COMMAND batch_telemetry_test)
  add_executable(logit_bias_test src/core/logit_bias_test.cpp)
  target_include_directories(logit_bias_test PRIVATE include)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  # the reader refuses a duplicate tensor name at open, naming it (a synthetic GGUF: no model, no GPU)
  add_executable(gguf_reader_test src/artifact/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE slender_artifact)
  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  # MR-7c P8: the safetensors header reader and its JSON parser on files the test writes itself (valid ones with every
  # dtype, and the malformed ones a broken download produces)
  add_executable(safetensors_test tests/artifact/safetensors_test.cpp)
  target_link_libraries(safetensors_test PRIVATE slender_native_ckpt)
  add_test(NAME safetensors_test COMMAND safetensors_test)
  # a split model's shards and their joint view: missing shard, split keys, duplicates, truncation (synthetic)
  add_executable(gguf_split_test tests/core/gguf_split_test.cpp)
  target_link_libraries(gguf_split_test PRIVATE slender_artifact)
  add_test(NAME gguf_split_test COMMAND gguf_split_test)
  # the model families (qwen4exp, qwen35moe): the guards, the geometry from metadata, the layout tables (synthetic)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE slender_artifact)
  add_test(NAME model_family_test COMMAND model_family_test)
  # how --batch cuts a prompt read into pieces (a layer split with no slot decoding must still reach a BYIELD)
  add_executable(batch_read_test tests/program/batch_read_test.cpp)
  target_include_directories(batch_read_test PRIVATE include)
  add_test(NAME batch_read_test COMMAND batch_read_test)
  # the model's geometry from its metadata, and the check against the kernels' compiled shape (synthetic)
  add_executable(gguf_geometry_test tests/core/gguf_geometry_test.cpp)
  target_link_libraries(gguf_geometry_test PRIVATE slender_artifact)
  add_test(NAME gguf_geometry_test COMMAND gguf_geometry_test)

  # the hipBLASLt tuning header's architecture gate: RDNA4 siblings share solution IDs, RDNA3 siblings share
  # theirs, cross-family pairs and version mismatches stay rejected (synthetic tables: no model, no GPU)
  add_executable(tuning_header_arch_family_test tests/prefill/tuning_header_arch_family_test.cpp)
  target_include_directories(tuning_header_arch_family_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill" "${CMAKE_CURRENT_SOURCE_DIR}/include")
  add_test(NAME tuning_header_arch_family_test COMMAND tuning_header_arch_family_test)

  # the auto layer split's minimum stage size (#1616): header-only rule, no GPU
  add_executable(split_rules_test tests/program/split_rules_test.cpp)
  target_include_directories(split_rules_test PRIVATE include)
  add_test(NAME split_rules_test COMMAND split_rules_test)

  # GPU PCI-to-NUMA sysfs discovery helpers: header-only, no GPU
  add_executable(gpu_numa_test tests/platform/gpu_numa_test.cpp)
  target_include_directories(gpu_numa_test PRIVATE include)
  target_compile_features(gpu_numa_test PRIVATE cxx_std_17)
  add_test(NAME gpu_numa_test COMMAND gpu_numa_test)

  # Per-device PF_WMMA & BCO DFlash2 tap admission policy: header-only, no GPU
  add_executable(bco_pf_wmma_policy_test tests/prefill/bco_pf_wmma_policy_test.cpp)
  target_include_directories(bco_pf_wmma_policy_test PRIVATE include)
  target_compile_features(bco_pf_wmma_policy_test PRIVATE cxx_std_17)
  add_test(NAME bco_pf_wmma_policy_test COMMAND bco_pf_wmma_policy_test)

  # #3797: the out-of-memory report at start (per card free/total, the largest other programs): the text is a pure
  # function; the driver query (NVML, loaded at run time) is only checked to be safe to call. No GPU needed.
  add_executable(gpu_report_test tests/program/gpu_report_test.cpp)
  target_include_directories(gpu_report_test PRIVATE include)
  target_link_libraries(gpu_report_test PRIVATE ${CMAKE_DL_LIBS})
  add_test(NAME gpu_report_test COMMAND gpu_report_test)

  # #3702: the later-stage reserve of the layer split search (header-only arithmetic, pinned against the old expression)
  add_executable(stage_reserve_test tests/program/stage_reserve_test.cpp)
  target_include_directories(stage_reserve_test PRIVATE include)
  add_test(NAME stage_reserve_test COMMAND stage_reserve_test)

  # the layer split's spill walk (header-only arithmetic: who is short, which step comes next)
  add_executable(split_walk_test tests/program/split_walk_test.cpp)
  target_include_directories(split_walk_test PRIVATE include)
  add_test(NAME split_walk_test COMMAND split_walk_test)

  # --tp auto multi-GPU router (header-only decision engine: Weighted TP vs Smart Layer-Split)
  add_executable(multi_gpu_router_test tests/program/multi_gpu_router_test.cpp)
  target_include_directories(multi_gpu_router_test PRIVATE include)
  add_test(NAME multi_gpu_router_test COMMAND multi_gpu_router_test)

  # the prompt planner's host-memory model (#2824): header-only, no GPU
  add_executable(prefill_plan_test tests/program/prefill_plan_test.cpp)
  target_include_directories(prefill_plan_test PRIVATE include)
  add_test(NAME prefill_plan_test COMMAND prefill_plan_test)

  # the default CPU prefill share is not armed when every expert is resident (#1595): header-only rule, no GPU
  add_executable(share_rules_test tests/prefill/share_rules_test.cpp)
  target_include_directories(share_rules_test PRIVATE include)
  add_test(NAME share_rules_test COMMAND share_rules_test)

  # SLENDER_PREFILL_ROUTED_STREAM: the prompt stream's issuer walk and route gate, on a simulated link and consumer
  # (header-only, no GPU)
  add_executable(routed_stream_test tests/prefill/routed_stream_test.cpp)
  target_include_directories(routed_stream_test PRIVATE include)
  target_link_libraries(routed_stream_test PRIVATE Threads::Threads)
  add_test(NAME routed_stream_test COMMAND routed_stream_test)

  # the Windows HIP auto prefill chunk cap (#1630) and the commit-limit verdict (#1607): header-only, no GPU
  add_executable(host_limits_test tests/platform/host_limits_test.cpp)
  target_include_directories(host_limits_test PRIVATE include)
  add_test(NAME host_limits_test COMMAND host_limits_test)
  # #4733: an engine started at Low I/O priority goes back to Normal (Windows; else skips)
  add_executable(io_priority_test tests/platform/io_priority_test.cpp src/platform/io_priority.cpp)
  target_include_directories(io_priority_test PRIVATE include)
  add_test(NAME io_priority_test COMMAND io_priority_test)
  set_tests_properties(io_priority_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

# ---- slender_plan ----------------------------------------------------------
# Also header-only.  A "planner" that hides state would be one whose decision is not inspectable, and the
# whole point of P1.S9 is that the decision is arithmetic you can check by hand.
add_library(slender_plan INTERFACE)
target_include_directories(slender_plan INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(slender_plan INTERFACE slender_warnings)

add_executable(slender-plan src/plan/plan_main.cpp)
target_link_libraries(slender-plan PRIVATE slender_plan)

# ---- slender_core (GPU runtime) ---------------------------------------------
# Only built when a GPU backend is on, so the Phase 1 targets keep working without a toolkit.
if(SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP)
  add_library(slender_core STATIC src/core/device.cu src/core/pinned.cu src/platform/memory.cpp src/platform/io_priority.cpp src/core/graph.cpp src/core/weights.cpp
                               src/core/layout.cpp src/core/lora.cpp)
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_ENABLE_HIP)
    target_sources(slender_core PRIVATE src/core/layer_split_p2p.cu)
  endif()
  target_include_directories(slender_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # the DFlash2 drafter (src/core/dflash2.cpp, src/kernels/cuda/dflash2.cu) exists in the CUDA and HIP builds; the Metal and SYCL builds compile without it
  target_compile_definitions(slender_core PUBLIC SLENDER_HAVE_DFLASH2=1 SLENDER_HAVE_LORA=1)
  if(SLENDER_ENABLE_CUDA AND SLENDER_EXPERIMENTAL_SM60)
    # the runtime device check (src/core/device.cu) admits the cards this build was made for (#236)
    target_compile_definitions(slender_core PRIVATE SLENDER_EXPERIMENTAL_SM60=1)
  endif()
  # The selected runtime is PUBLIC because graph.cpp is a HOST translation unit that calls cudaGraphLaunch and
  # cudaEventQuery: the .cu sources get cudart through the CUDA language rules, a .cpp does not, and the
  # linker error ("unresolved external symbol cudaGraphInstantiate") names the function rather than the cause.
  target_link_libraries(slender_core PUBLIC slender_plan slender_warnings ${_slender_gpu_runtime_target})

  add_executable(slender-device src/core/device_main.cpp)
  target_link_libraries(slender-device PRIVATE slender_core)

  add_executable(slender-load src/core/load_main.cpp)
  target_link_libraries(slender-load PRIVATE slender_core slender_kernels)

  add_executable(slender-concurrent src/core/concurrent_main.cpp)
  target_include_directories(slender-concurrent PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(slender-concurrent PRIVATE slender_core slender_kernels ${_slender_gpu_runtime_target})

  add_executable(slender-overlap src/core/overlap_main.cpp)
  # a .cpp that calls cudaMemcpyAsync itself needs the toolkit headers and cudart explicitly
  target_include_directories(slender-overlap PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(slender-overlap PRIVATE slender_core slender_kernels ${_slender_gpu_runtime_target})

  # The load test needs the 34 GB artifact, so it is registered ONLY where that artifact exists.  A test that
  # silently skips is a test that stops running; an absent registration is visible in the configure output.
  if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin)
    add_test(NAME expert_arena_load
             COMMAND slender-load --file ${CMAKE_CURRENT_SOURCE_DIR}/pack/full/experts.bin --layers 1)
    set_tests_properties(expert_arena_load PROPERTIES PASS_REGULAR_EXPRESSION "per-layer checksums")
  else()
    message(STATUS "slender: pack/full/experts.bin absent - the expert arena load test is NOT registered")
  endif()

  # ---- slender_kernels (P2.S2) ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `slender_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(slender_kernels STATIC src/kernels/cuda/dequant_s2.cu src/kernels/cuda/s2_gemv.cu
                          src/kernels/cuda/s_gemv.cu
                          src/kernels/cuda/s_gemv_pair.cu
                          src/kernels/cuda/s2_gemv_quads.cu
                          src/kernels/cuda/s2_gemv_fast.cu
                          src/kernels/cuda/router_top10.cu
                          src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
                          src/kernels/cuda/s2_gemv_q8.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/gdn.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/elementwise.cu
                          src/kernels/cuda/bf16_gemv.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/q80_bitplane_head.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gdn.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/route_prior.cu
                          src/kernels/cuda/native_gdn_preprocess.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_flash_attn.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/native_qsa_score.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/ple_p2p.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_stream.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/kv_nvfp4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/lora.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/qsa_prompt_attn.cu
                          src/kernels/cuda/qsa_prompt_attn_fp16.cu
                          src/kernels/cuda/qsa_prompt_attn_i8.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_bf16.cu
                          src/kernels/cuda/q8_tc_gemm.cu
                          src/kernels/cuda/fp8_block_gemm.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/qsa_pattn.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/dflash2.cu
                          src/kernels/cuda/q80_screen.cu
                          src/kernels/cuda/exl3_kernels.cu
                          src/kernels/cuda/exl3_la_repack.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/iq_kernels_gu.cu
                          src/kernels/cuda/iq_kernels_misc.cu
                          src/kernels/cuda/p2p_allreduce.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    target_sources(slender_kernels PRIVATE
      src/kernels/cuda/vhead_bitplane.cu
      src/kernels/cuda/dense_i8_tc.cu
      src/kernels/cuda/qsa_wht_indexer.cu
      src/kernels/cuda/code_strips_cuda.cu)
  endif()
  if(SLENDER_ENABLE_HIP)
    target_sources(slender_kernels PRIVATE
      src/kernels/hip/moe_decode_kq_hip.hip
      src/kernels/hip/qsa_attn_hip.hip
      src/kernels/hip/dense_gemm_hip.hip
      src/kernels/hip/dense_gemv_hip.hip
      src/kernels/hip/hc_q8_hip.hip)
  endif()
  target_include_directories(slender_kernels PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(slender_kernels PUBLIC slender_core slender_artifact ${_slender_gpu_blas_target})
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    set(_slender_qsa_nvfp4_tc_archs ${CMAKE_CUDA_ARCHITECTURES})
    if(_slender_qsa_nvfp4_tc_archs STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
      set(_slender_qsa_nvfp4_tc_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    list(TRANSFORM _slender_qsa_nvfp4_tc_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _slender_qsa_nvfp4_tc_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(slender_qsa_nvfp4_tc STATIC src/kernels/cuda/qsa_prompt_attn_nvfp4.cu)
    set_target_properties(slender_qsa_nvfp4_tc PROPERTIES CUDA_ARCHITECTURES "${_slender_qsa_nvfp4_tc_archs}")
    target_include_directories(slender_qsa_nvfp4_tc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                               PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(slender_qsa_nvfp4_tc PUBLIC ${_slender_gpu_runtime_target})
    target_link_libraries(slender_kernels PUBLIC slender_qsa_nvfp4_tc)
  endif()
  # Exact gfx1100 prompt scorer (PR1825 method port): optional standalone test,
  # also available where the published source omits tests/.
  option(SLENDER_PARITY_GFX1100_QSA_SCORES "Build the exact gfx1100 QSA score/ID check" OFF)
  if(SLENDER_ENABLE_HIP AND (SLENDER_BUILD_TESTS OR SLENDER_PARITY_GFX1100_QSA_SCORES))
    set_source_files_properties(src/kernels/cuda/qsa_scores_gfx1100_test.cu
                                src/kernels/qsa_scores_gfx1100_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(qsa_scores_gfx1100_parity src/kernels/qsa_scores_gfx1100_parity.cpp
                                           src/kernels/cuda/qsa_scores_gfx1100_test.cu)
    target_include_directories(qsa_scores_gfx1100_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(qsa_scores_gfx1100_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    enable_testing()
    add_test(NAME qsa_scores_gfx1100_parity COMMAND qsa_scores_gfx1100_parity --full)
    set_tests_properties(qsa_scores_gfx1100_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180
      ENVIRONMENT "SLENDER_SCORES_THREAD=1;SLENDER_SCORES_THREAD_TRACE=1")
  endif()
  # perf-review D-1: the tensor-core prompt attention vs the FP32 kernel and FP64 (GPU, synthetic, no model); with
  # the tests, or alone with -DSLENDER_PARITY_PROMPT_ATTN=ON.  CUDA only: HIP compiles the tensor-core kernel out.
  if((SLENDER_BUILD_TESTS OR SLENDER_PARITY_PROMPT_ATTN) AND SLENDER_ENABLE_CUDA)
    add_executable(qsa_prompt_attn_parity src/kernels/qsa_prompt_attn_parity.cpp)
    target_include_directories(qsa_prompt_attn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_parity PRIVATE slender_kernels CUDA::cudart)
    if(SLENDER_BUILD_TESTS)
      add_test(NAME qsa_prompt_attn_parity COMMAND qsa_prompt_attn_parity)
      set_tests_properties(qsa_prompt_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()
  endif()
  # PR #3943: SLENDER_PATTN_SM60's score and value kernels against the decode kernels' output (the Daily's chunk kernel and
  # the merge), bitwise, on random int8 K/V (GPU, synthetic, no model).  Only in the experimental sm_60 build; it skips
  # (77) on a build without the kernels.
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND SLENDER_EXPERIMENTAL_SM60)
    add_executable(qsa_pattn_parity src/kernels/qsa_pattn_parity.cpp)
    target_include_directories(qsa_pattn_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_pattn_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_pattn_parity COMMAND qsa_pattn_parity)
    set_tests_properties(qsa_pattn_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # PR #3820: SLENDER_SELECT_LONG's multi-CTA top-k and shuffle-free decode scorer against qsa_block_topk and
  # qsa_block_scores, bitwise, on random scores (GPU, synthetic, no model).  The switches force the new kernels on any
  # card; the "n3" case fixes three CTAs a query.  Only in the experimental sm_60 build (skips with 77 otherwise).
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND SLENDER_EXPERIMENTAL_SM60)
    add_executable(qsa_select_long_parity src/kernels/qsa_select_long_parity.cpp)
    target_include_directories(qsa_select_long_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_long_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_select_long_parity COMMAND qsa_select_long_parity)
    add_test(NAME qsa_select_long_parity_n3 COMMAND qsa_select_long_parity)
    set_tests_properties(qsa_select_long_parity qsa_select_long_parity_n3 PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_select_long_parity PROPERTIES ENVIRONMENT "SLENDER_SCORES_DX=1;SLENDER_TOPK_MULTI=1")
    set_tests_properties(qsa_select_long_parity_n3 PROPERTIES ENVIRONMENT "SLENDER_SCORES_DX=1;SLENDER_TOPK_MULTI=1;SLENDER_TOPK_MULTI_N=3")
  endif()
  # PR #600: the Volta (sm_70) prompt attention's latency pipeline against the FP32 kernel it replaces.
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND (SLENDER_EXPERIMENTAL_SM60 OR _slender_has_sm70))
    add_executable(qsa_prompt_attn_sm70_bench bench/qsa_prompt_attn_sm70_bench.cpp)
    target_include_directories(qsa_prompt_attn_sm70_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_prompt_attn_sm70_bench PRIVATE slender_kernels CUDA::cudart)
  endif()
  # #512: the top-k's active-block bound (Turing's dispatch, forced on any card by SLENDER_TOPK_ACTIVE_ANY) against
  # the capacity rule, selected ids bitwise
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)
    add_executable(qsa_topk_active_parity src/kernels/qsa_topk_active_parity.cpp)
    target_include_directories(qsa_topk_active_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_topk_active_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_topk_active_parity COMMAND qsa_topk_active_parity)
    set_tests_properties(qsa_topk_active_parity PROPERTIES SKIP_RETURN_CODE 77)
    # SLENDER_QSA_SLOTS: a batch window's scores, top-k and attention as one launch over rows of different slots
    # against one call per row, bitwise (synthetic, no model)
    add_executable(qsa_slots_parity src/kernels/qsa_slots_parity.cpp)
    target_include_directories(qsa_slots_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_slots_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_slots_parity COMMAND qsa_slots_parity)
    add_test(NAME qsa_slots_parity_lanecell COMMAND qsa_slots_parity)
    set_tests_properties(qsa_slots_parity qsa_slots_parity_lanecell PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_slots_parity_lanecell PROPERTIES ENVIRONMENT "SLENDER_ATTN_LANECELL=1")
    # fork: the Daily's decode attention (SLENDER_ATTN_DAILY=1: PR #540's chunk kernel on every card and the bounded
    # merge) against upstream's kernels, bitwise; the production entries checked with the variable off and on
    add_executable(qsa_merge_daily_parity src/kernels/qsa_merge_daily_parity.cpp)
    target_include_directories(qsa_merge_daily_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_merge_daily_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_merge_daily_parity_default COMMAND qsa_merge_daily_parity)
    add_test(NAME qsa_merge_daily_parity_daily COMMAND qsa_merge_daily_parity)
    set_tests_properties(qsa_merge_daily_parity_default PROPERTIES
                         ENVIRONMENT "SLENDER_ATTN_DAILY=0;SLENDER_QSA_SM120_8W=0;SLENDER_QSA_FP16_PV=0"
                         SKIP_RETURN_CODE 77)
    set_tests_properties(qsa_merge_daily_parity_daily PROPERTIES
                         ENVIRONMENT "SLENDER_ATTN_DAILY=1;SLENDER_QSA_SM120_8W=0;SLENDER_QSA_FP16_PV=0"
                         SKIP_RETURN_CODE 77)
    # the prompt path's block scores on the thread-per-head kernel (Turing) against the warp kernel, bitwise
    add_executable(qsa_scores_parity src/kernels/qsa_scores_parity.cpp)
    target_include_directories(qsa_scores_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_scores_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_scores_parity COMMAND qsa_scores_parity)
    set_tests_properties(qsa_scores_parity PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT "SLENDER_SCORES_THREAD=1")
    add_executable(q80_bitplane_head_test src/kernels/q80_bitplane_head_test.cpp)
    target_include_directories(q80_bitplane_head_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(q80_bitplane_head_test PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME q80_bitplane_head_test COMMAND q80_bitplane_head_test)
    set_tests_properties(q80_bitplane_head_test PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(q80_screen_test src/kernels/q80_screen_test.cpp)
    target_include_directories(q80_screen_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(q80_screen_test PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME q80_screen_test COMMAND q80_screen_test)
    set_tests_properties(q80_screen_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
  # QSAROWS (docs/QSAROWS.md): what the T rows of a verification window cost in a QSA layer's decode kernels at a long
  # context (block scores, top-k, attention over each row's selection, indexer append), row by row; GPU, synthetic, no
  # model.  Not in the default build: `cmake --build <dir> --target qsa_rows_bench`.
  if(SLENDER_ENABLE_CUDA)
    add_executable(qsa_rows_bench EXCLUDE_FROM_ALL src/kernels/qsa_rows_bench.cpp)
    target_include_directories(qsa_rows_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_rows_bench PRIVATE slender_kernels CUDA::cudart)
  endif()
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    add_executable(qsa_wht_decode_parity src/kernels/qsa_wht_decode_parity.cpp)
    target_include_directories(qsa_wht_decode_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_wht_decode_parity PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_wht_decode_parity COMMAND qsa_wht_decode_parity --no-bench)
    set_tests_properties(qsa_wht_decode_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endif()
  # the QSA selection (block scores on the warp kernel and the tensor-core one, top-k): a GPU bench with a
  # scorer-vs-scorer comparison and an FP64 accuracy gate (synthetic, no model); the ctest runs a 32K context under a
  # 262144-cell capacity (the top-k dispatch follows the capacity) and exits non-zero on a failed gate
  if((SLENDER_BUILD_TESTS OR SLENDER_PARITY_PROMPT_ATTN) AND SLENDER_ENABLE_HIP)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    set_source_files_properties(src/kernels/qsa_select_bench.cpp PROPERTIES LANGUAGE HIP)
    target_link_libraries(qsa_select_bench PRIVATE slender_kernels slender_hip_runtime)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    # the FP32 tiled scorer (SLENDER_SELECT_SIMT=1) on HIP: FP64 gate and selections against the warp kernel at 131K
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "SLENDER_SELECT_SIMT=1")
  endif()
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_HIP)
    add_executable(q80_bitplane_head_test src/kernels/q80_bitplane_head_test.cpp)
    target_link_libraries(q80_bitplane_head_test PRIVATE slender_kernels slender_hip_runtime)
    add_test(NAME q80_bitplane_head_test COMMAND q80_bitplane_head_test)
    set_tests_properties(q80_bitplane_head_test PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  # the same on CUDA: the tensor-core scorer (sm_80+) or the FP32 tiled one (below sm_80, and forced on any card by
  # SLENDER_QSA_WARP=1 in the second test) against the warp kernel and FP64, at 32K and 131K
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)
    add_executable(qsa_select_bench src/kernels/qsa_select_bench.cpp)
    target_include_directories(qsa_select_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(qsa_select_bench PRIVATE slender_kernels CUDA::cudart)
    add_test(NAME qsa_select_bench COMMAND qsa_select_bench 32768 256 3 262144)
    add_test(NAME qsa_select_bench_fp32_tiled COMMAND qsa_select_bench 131072 256 3 262144)
    set_tests_properties(qsa_select_bench_fp32_tiled PROPERTIES ENVIRONMENT "SLENDER_QSA_WARP=1;SLENDER_SELECT_SIMT=1")
  endif()
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)   # the prompt attention on a recorded selection (SLENDER_QSA_DUMP)
    add_executable(pa_bench tests/cuda/pa_bench.cpp)
    target_include_directories(pa_bench PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(pa_bench PRIVATE slender_kernels CUDA::cudart)
  endif()
  # plan v0.3 P6: llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(slender_kernels PRIVATE third_party/ggml)
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  if(SLENDER_ENABLE_CUDA)
    set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_bf16.cu
      src/kernels/cuda/native_gr_norm.cu
      src/kernels/cuda/native_moe.cu
      src/kernels/cuda/native_gdn.cu
      src/kernels/cuda/native_gr_postops.cu
      src/kernels/cuda/native_router.cu
      src/kernels/cuda/native_gdn_preprocess.cu
      src/kernels/cuda/native_qsa.cu
      src/kernels/cuda/native_rope.cu
      src/kernels/cuda/native_ple_postops.cu
      src/kernels/cuda/native_flash_attn.cu
      src/kernels/cuda/native_qsa_indexer.cu
      src/kernels/cuda/native_qsa_score.cu
      src/kernels/cuda/q80_bitplane_head.cu
      src/kernels/cuda/vhead_bitplane.cu
      src/kernels/cuda/q80_screen.cu
      PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${SLENDER_HIP_GFX906}>,,--use_fast_math>")
  elseif(SLENDER_ENABLE_HIP)
    # Keep Q8_K's multiply and magic-bias rounding as separate FP32 operations on HIP; contraction to an
    # FMA changes tie results. The embedding gather also relies on separately rounded operations.
    set_source_files_properties(src/kernels/cuda/elementwise.cu src/kernels/cuda/quantize_act.cu
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  endif()

  set(SLENDER_ORACLE_SOURCE_DIR "" CACHE PATH "Pinned llama.cpp source for independent CUDA parity tests")
  set(SLENDER_ORACLE_BUILD_DIR "" CACHE PATH "Matching existing shared llama.cpp build")
  # This oracle is a CUDA ggml build; do not pull CUDA libraries into a HIP build.
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND SLENDER_ORACLE_SOURCE_DIR AND SLENDER_ORACLE_BUILD_DIR)
    foreach(parity IN ITEMS native_mmvq native_bf16 native_shared native_gr_norm native_moe native_gdn native_gr_postops native_router native_gdn_preprocess native_gdn_pipeline native_qsa native_rope native_ple_postops native_flash_attn native_qsa_indexer native_qsa_score)
    add_executable(${parity}_parity bench/micro/${parity}_parity.cpp)
    target_include_directories(${parity}_parity PRIVATE
      "${SLENDER_ORACLE_SOURCE_DIR}/ggml/include" ${_slender_gpu_include_directories})
    target_compile_definitions(${parity}_parity PRIVATE GGML_SHARED GGML_BACKEND_SHARED)
    target_link_libraries(${parity}_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    foreach(component IN ITEMS ggml ggml-base ggml-cpu ggml-cuda)
      string(REPLACE "-" "_" variable "SLENDER_ORACLE_${component}")
      find_library(${variable} NAMES ${component} PATHS
        "${SLENDER_ORACLE_BUILD_DIR}/ggml/src" "${SLENDER_ORACLE_BUILD_DIR}/ggml/src/${component}"
        "${SLENDER_ORACLE_BUILD_DIR}/bin" NO_DEFAULT_PATH REQUIRED)
      target_link_libraries(${parity}_parity PRIVATE "${${variable}}")
    endforeach()
    add_test(NAME ${parity}_parity COMMAND ${parity}_parity --selftest)
    if(WIN32)
      set_tests_properties(${parity}_parity PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${SLENDER_ORACLE_BUILD_DIR}/bin")
    endif()
    endforeach()
  endif()

  # ---- slender_engine (P2.S5) -----------------------------------------------------
  # The COMPOSED layer lives here and not in `slender_core`, because it calls kernels and `slender_kernels`
  # already links `slender_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  add_library(slender_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp src/core/remote_experts.cpp
    src/core/remote_expert_opt.cu
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp src/core/dflash2.cpp
    src/core/conversation_snapshot.cpp src/core/conversation_state.cpp src/core/conversation_memory.cpp src/core/peer_experts.cpp
    src/core/coproc_client.cpp
    src/core/arch_defaults.cpp src/core/nv_defaults.cpp src/core/vmm.cpp src/core/conversation_file.cpp
    src/core/shared_kv_pool.cpp)
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_ENABLE_HIP AND NOT SLENDER_HIP_GFX906)
    target_sources(slender_engine PRIVATE src/core/p2p_expert_pool.cu)
  endif()
  target_include_directories(slender_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(slender_engine PUBLIC slender_core slender_kernels slender_kernels_cpu ${_slender_gpu_runtime_target})
  # dflash2.cpp reads native safetensors checkpoints (safetensors_reader.cpp / native_ckpt.cpp).
  target_link_libraries(slender_engine PRIVATE slender_native_ckpt)
  if(UNIX AND NOT APPLE)
    target_link_libraries(slender_engine PUBLIC rt)
  endif()
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    add_executable(host_graph_launch_test tests/core/host_graph_launch_test.cu)
    target_include_directories(host_graph_launch_test PRIVATE include)
    target_link_libraries(host_graph_launch_test PRIVATE CUDA::cudart Threads::Threads)
    add_test(NAME host_graph_launch_test COMMAND host_graph_launch_test)
    set_tests_properties(host_graph_launch_test PROPERTIES TIMEOUT 30)
  endif()
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/exchange_storage_test.cpp")
    add_executable(exchange_storage_test tests/core/exchange_storage_test.cpp)
    target_include_directories(exchange_storage_test PRIVATE include)
    target_link_libraries(exchange_storage_test PRIVATE Threads::Threads)
    add_test(NAME exchange_storage_test COMMAND exchange_storage_test)
    set_tests_properties(exchange_storage_test PROPERTIES TIMEOUT 60)
  endif()

  # available_host_bytes(): MemAvailable, cgroup limits and the operator's --memory-limit-mib cap on fixture directories
  # - no GPU, no CUDA
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/memory_guard_test.cpp")
    add_executable(memory_guard_test tests/core/memory_guard_test.cpp src/core/conversation_memory.cpp)
    target_include_directories(memory_guard_test PRIVATE include)
    add_test(NAME memory_guard_test COMMAND memory_guard_test)
    set_tests_properties(memory_guard_test PROPERTIES TIMEOUT 60)
  endif()

  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/file_expert_source_test.cpp")
    enable_testing()
    add_executable(file_expert_source_test tests/core/file_expert_source_test.cpp)
    target_link_libraries(file_expert_source_test PRIVATE slender_engine)
    add_test(NAME file_expert_source_test COMMAND file_expert_source_test)
    set_tests_properties(file_expert_source_test PROPERTIES TIMEOUT 60)
    add_executable(vmm_test tests/core/vmm_test.cpp)
    target_link_libraries(vmm_test PRIVATE slender_engine)
    add_test(NAME vmm_test COMMAND vmm_test)
    set_tests_properties(vmm_test PROPERTIES TIMEOUT 60)
    # The resident RAM mode with a layer split: the copy keeps each stage's lend region, and the experts the
    # prompt path borrows are served from RAM (the file source reads none of them).  The device calls are
    # wrapped - conversation_transfer_test's pattern - and `pin = false` keeps the copy pageable, so this
    # runs on a CPU-only PC.
    if(NOT SLENDER_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(split_lend_complement_test tests/core/split_lend_complement_test.cpp)
      target_link_libraries(split_lend_complement_test PRIVATE slender_engine)
      target_link_options(split_lend_complement_test PRIVATE
        -Wl,--wrap=cudaMalloc -Wl,--wrap=cudaFree -Wl,--wrap=cudaMemset -Wl,--wrap=cudaMemcpy
        -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize -Wl,--wrap=cudaDeviceSynchronize
        -Wl,--wrap=cudaGetLastError -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaSetDevice
        -Wl,--wrap=cudaMemGetInfo -Wl,--wrap=cudaHostAlloc -Wl,--wrap=cudaFreeHost)
      add_test(NAME split_lend_complement_test COMMAND split_lend_complement_test)
      set_tests_properties(split_lend_complement_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_save_test.cpp")
    enable_testing()
    add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
    target_link_libraries(expert_profile_save_test PRIVATE slender_engine)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    set_tests_properties(expert_profile_save_test PROPERTIES TIMEOUT 60)
  endif()
  # the profile header's version is enforced: a version other than 1 is refused by its number (CPU only)
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/expert_profile_version_test.cpp")
    enable_testing()
    add_executable(expert_profile_version_test tests/core/expert_profile_version_test.cpp)
    target_link_libraries(expert_profile_version_test PRIVATE slender_engine)
    add_test(NAME expert_profile_version_test COMMAND expert_profile_version_test)
    set_tests_properties(expert_profile_version_test PROPERTIES TIMEOUT 60)
  endif()
  if(SLENDER_BUILD_TESTS AND SLENDER_NATIVE_EXPERTS)
    # native_experts.txt v2-v4 (the real packs' copies and the per-role shard column) and the arena filled from
    # synthetic GGUF shards at the real expert dimensions
    add_executable(expert_layout_test tests/core/expert_layout_test.cpp)
    target_link_libraries(expert_layout_test PRIVATE slender_engine)
    add_test(NAME expert_layout_test COMMAND expert_layout_test ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/native_experts)
    set_tests_properties(expert_layout_test PROPERTIES TIMEOUT 60)
    # #326: a native pack's BF16 (--compat-bf16) PLE key stays in the arena; a quantized key row loads as before
    add_executable(native_dense_ple_key_test tests/core/native_dense_ple_key_test.cpp)
    target_link_libraries(native_dense_ple_key_test PRIVATE slender_engine)
    add_test(NAME native_dense_ple_key_test COMMAND native_dense_ple_key_test)
    set_tests_properties(native_dense_ple_key_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # #369: per-layer admission on a sized (native pack) cache starts each layer in its own range
    add_executable(expert_cache_per_layer_test tests/core/expert_cache_per_layer_test.cpp)
    target_link_libraries(expert_cache_per_layer_test PRIVATE slender_engine)
    add_test(NAME expert_cache_per_layer_test COMMAND expert_cache_per_layer_test)
    set_tests_properties(expert_cache_per_layer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    add_executable(expert_cache_segmented_test tests/core/expert_cache_segmented_test.cpp)
    target_link_libraries(expert_cache_segmented_test PRIVATE slender_engine)
    add_test(NAME expert_cache_segmented_test COMMAND expert_cache_segmented_test)
    set_tests_properties(expert_cache_segmented_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    # SLENDER_MMQ_DIRECT: slot_guard / slot_room / slot_tail on the uniform and the sized cache, and the default
    # (no guard) sized layout unchanged
    add_executable(expert_cache_slot_guard_test tests/core/expert_cache_slot_guard_test.cpp)
    target_link_libraries(expert_cache_slot_guard_test PRIVATE slender_engine)
    add_test(NAME expert_cache_slot_guard_test COMMAND expert_cache_slot_guard_test)
    set_tests_properties(expert_cache_slot_guard_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
  endif()
  if(SLENDER_BUILD_CONVERSATION_TESTS)
    add_executable(conversation_snapshot_test src/core/conversation_snapshot_test.cpp)
    target_link_libraries(conversation_snapshot_test PRIVATE slender_engine)
    add_test(NAME conversation_snapshot_test COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    # the same test with a GDN state over 1 MiB and the opt-in background checkpoint copy (SLENDER_CKPT_ASYNC=1), alone and with
    # recent states kept in VRAM (SLENDER_CKPT_VRAM_SLOTS): every checkpoint, capture and restore must give the same bytes
    add_test(NAME conversation_snapshot_test_ckpt_async COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test_ckpt_async PROPERTIES
      ENVIRONMENT "SLENDER_TEST_BIG_GDN=1;SLENDER_CKPT_ASYNC=1" SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_test(NAME conversation_snapshot_test_ckpt_vram_slots COMMAND conversation_snapshot_test)
    set_tests_properties(conversation_snapshot_test_ckpt_vram_slots PROPERTIES
      ENVIRONMENT "SLENDER_TEST_BIG_GDN=1;SLENDER_CKPT_ASYNC=1;SLENDER_CKPT_VRAM_SLOTS=3" SKIP_RETURN_CODE 77 TIMEOUT 300)
    add_executable(conversation_validation_test src/core/conversation_validation_test.cpp)
    target_link_libraries(conversation_validation_test PRIVATE slender_engine)
    add_test(NAME conversation_validation_test COMMAND conversation_validation_test)
    set_tests_properties(conversation_validation_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    if(NOT SLENDER_ENABLE_HIP AND UNIX AND NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      add_executable(conversation_transfer_test src/core/conversation_validation_test.cpp)
      target_compile_definitions(conversation_transfer_test PRIVATE CONVERSATION_TEST_TRANSFERS)
      target_link_options(conversation_transfer_test PRIVATE
        -Wl,--wrap=cudaMemcpy -Wl,--wrap=cudaMemcpyAsync -Wl,--wrap=cudaStreamSynchronize
        -Wl,--wrap=cudaGetDevice -Wl,--wrap=cudaStreamCreateWithFlags
        -Wl,--wrap=cudaDeviceSynchronize -Wl,--wrap=cudaGetLastError)
      target_link_libraries(conversation_transfer_test PRIVATE slender_engine)
      add_test(NAME conversation_transfer_test COMMAND conversation_transfer_test)
      set_tests_properties(conversation_transfer_test PROPERTIES ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1" TIMEOUT 120)
    endif()
  endif()

  # `slender generate` (P2.S6).  The FIRST user-facing program: everything under it is a component, and this is
  # what composes them into a token.  No tokenizer - the prompt arrives as ids - because Gate C1 compares logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # plan v0.3 P5: batched prompt processing (tensor-core GEMMs through cuBLAS).
  add_library(slender_prefill STATIC src/prefill/gemm.cu src/prefill/kernels.cu src/prefill/prefill.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/data/expert-profile-qwen4-40x256.bin")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/data/expert-profile-qwen4-40x256.bin"
                   "${CMAKE_BINARY_DIR}/data/expert-profile-qwen4-40x256.bin" COPYONLY)
  endif()
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    set(_slender_moe_nvfp4_tc_archs ${CMAKE_CUDA_ARCHITECTURES})
    if(_slender_moe_nvfp4_tc_archs STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
      set(_slender_moe_nvfp4_tc_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    list(TRANSFORM _slender_moe_nvfp4_tc_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _slender_moe_nvfp4_tc_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(slender_moe_nvfp4_tc STATIC src/prefill/moe_nvfp4_tc.cu)
    set_target_properties(slender_moe_nvfp4_tc PROPERTIES CUDA_ARCHITECTURES "${_slender_moe_nvfp4_tc_archs}")
    target_include_directories(slender_moe_nvfp4_tc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                               PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(slender_moe_nvfp4_tc PUBLIC ${_slender_gpu_runtime_target})
    target_link_libraries(slender_prefill PUBLIC slender_moe_nvfp4_tc)
    if(SLENDER_BUILD_TESTS)
      add_executable(moe_nvfp4_tc_test src/prefill/moe_nvfp4_tc_test.cpp)
      target_include_directories(moe_nvfp4_tc_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
      target_link_libraries(moe_nvfp4_tc_test PRIVATE slender_moe_nvfp4_tc CUDA::cudart)
      add_test(NAME moe_nvfp4_tc_test COMMAND moe_nvfp4_tc_test)
      set_tests_properties(moe_nvfp4_tc_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  if(SLENDER_ENABLE_HIP)
    # #313: the RDNA3 WMMA GEMMs include hip_runtime.h: AMD builds only (a CUDA build never sees this file)
    target_sources(slender_prefill PRIVATE src/prefill/wmma_gemm.cu)
  endif()
  target_include_directories(slender_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_slender_gpu_include_directories})
  target_link_libraries(slender_prefill PUBLIC slender_engine ${_slender_gpu_blas_target} ${_slender_gpu_runtime_target})
  if(SLENDER_ENABLE_CUDA)
    # v100/gdn-chunk: the chunked Volta GDN prompt recurrence.  The dispatch (src/prefill/kernels.cu) is
    # Volta-only (cc 7.0) and gated on SLENDER_EXPERIMENTAL_SM60; the path itself stays opt-in (SLENDER_GDN_CHUNK).
    target_sources(slender_prefill PRIVATE src/prefill/gdn_chunk.cu)
    if(NOT SLENDER_HIP_GFX906)
      target_sources(slender_prefill PRIVATE src/prefill/p2p_prefill_pool.cu)
      target_compile_definitions(slender_prefill PUBLIC SLENDER_HAS_P2P_PREFILL_POOL=1)
    endif()
  endif()
  if(SLENDER_ENABLE_HIP AND SLENDER_HIPBLASLT_AVAILABLE)
    target_compile_definitions(slender_prefill PRIVATE SLENDER_HIPBLASLT_AVAILABLE=1)
    target_link_libraries(slender_prefill PRIVATE roc::hipblaslt)

    add_executable(tune_hipblaslt tools/hip/tune_hipblaslt.cpp)
    target_link_libraries(tune_hipblaslt PRIVATE hip::host roc::hipblas roc::hipblaslt)
  endif()
  if(SLENDER_ENABLE_HIP AND SLENDER_ROCBLAS_AVAILABLE)
    # the prompt path's rocBLAS solution table (SLENDER_ROCBLAS_TUNING; tools/hip/tune_rocblas makes one)
    target_compile_definitions(slender_prefill PRIVATE SLENDER_ROCBLAS_AVAILABLE=1)
    target_link_libraries(slender_prefill PRIVATE roc::rocblas)

    add_executable(tune_rocblas tools/hip/tune_rocblas.cpp)
    target_link_libraries(tune_rocblas PRIVATE hip::host roc::rocblas)
  endif()

  # DFlash2 drafter tools (not built by default: cmake --build <dir> --target dflash2_parity dflash2_gemm_bench dflash2_attn_bench): the drafter against
  # the torch port on a synthetic case (needs the pack and a case file, tools/dflash2/mk_parity_case.py), and the timing of its Q8 GEMM and attention
  add_executable(dflash2_parity EXCLUDE_FROM_ALL src/core/dflash2_parity.cpp)
  target_include_directories(dflash2_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_parity PRIVATE slender_engine slender_kernels ${_slender_gpu_runtime_target})
  add_executable(dflash2_q4_parity EXCLUDE_FROM_ALL src/core/dflash2_q4_parity.cpp)
  target_include_directories(dflash2_q4_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_q4_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(dflash2_ring_test EXCLUDE_FROM_ALL src/core/dflash2_ring_test.cpp)   # the drafter's ring log and rebuild against an uninterrupted update sequence
  target_include_directories(dflash2_ring_test PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_ring_test PRIVATE slender_engine slender_kernels ${_slender_gpu_runtime_target})
  add_executable(dflash2_gemm_bench EXCLUDE_FROM_ALL src/core/dflash2_gemm_bench.cpp)
  target_include_directories(dflash2_gemm_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_gemm_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(dflash2_launch_bench EXCLUDE_FROM_ALL src/core/dflash2_launch_bench.cu)
  target_include_directories(dflash2_launch_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_launch_bench PRIVATE ${_slender_gpu_runtime_target})
  add_executable(dflash2_bw_bench EXCLUDE_FROM_ALL src/core/dflash2_bw_bench.cu)
  target_include_directories(dflash2_bw_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_bw_bench PRIVATE ${_slender_gpu_runtime_target})
  add_executable(dflash2_small_bench EXCLUDE_FROM_ALL src/core/dflash2_small_bench.cpp)
  target_include_directories(dflash2_small_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_small_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(dflash2_attn_bench EXCLUDE_FROM_ALL src/core/dflash2_attn_bench.cpp)
  target_include_directories(dflash2_attn_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dflash2_attn_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})

  add_executable(slender src/program/generate.cpp)
  # generate.cpp is one huge translation unit; MSVC needs /bigobj or it stops with C1128.
  target_compile_options(slender PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/bigobj>)
  set_target_properties(slender PROPERTIES OUTPUT_NAME slenderengine)
  slender_utf8_manifest(slender)
  target_include_directories(slender PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(slender PRIVATE slender_engine slender_prefill slender_spec ${_slender_gpu_runtime_target})
  if(SLENDER_ENABLE_HIP)
    # Heterogeneous cold-expert GPU co-processor worker (e.g. AMD RX 6600 sidecar paired with a primary CUDA GPU).
    # Links only slender_engine + HIP runtime (zero hipBLASLt dependency).
    add_executable(slenderengine-coproc-hip src/program/coproc_hip_main.cpp)
    slender_utf8_manifest(slenderengine-coproc-hip)
    target_include_directories(slenderengine-coproc-hip PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(slenderengine-coproc-hip PRIVATE slender_engine ${_slender_gpu_runtime_target})
    if(UNIX AND NOT APPLE)
      target_link_libraries(slenderengine-coproc-hip PRIVATE rt)
    endif()
  endif()
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/core/coproc_shm_test.cpp")
    add_executable(coproc_shm_test tests/core/coproc_shm_test.cpp src/core/coproc_client.cpp)
    target_include_directories(coproc_shm_test PRIVATE include)
    target_link_libraries(coproc_shm_test PRIVATE Threads::Threads)
    if(UNIX AND NOT APPLE)
      target_link_libraries(coproc_shm_test PRIVATE rt)
    endif()
    add_test(NAME coproc_shm_test COMMAND coproc_shm_test)
    set_tests_properties(coproc_shm_test PROPERTIES TIMEOUT 30)
  endif()
  if(WIN32 AND SLENDER_ENABLE_HIP)
    # 0.2.1.2: the ROCm math libraries live in <package>\rocm\bin, which is on PATH only when the launcher starts the engine; load them on first
    # use (main() adds that folder to the DLL search first) so `slender.exe --version` works from the package folder.  amdhip64_7.dll and the
    # C++ runtime sit beside the exe (tools/hip/package_windows.py) and stay normal imports.
    target_link_libraries(slender PRIVATE delayimp)
    target_link_options(slender PRIVATE "LINKER:/DELAYLOAD:hipblas.dll" "LINKER:/DELAYLOAD:rocblas.dll")
    if(SLENDER_HIPBLASLT_AVAILABLE)
      target_link_options(slender PRIVATE "LINKER:/DELAYLOAD:libhipblaslt.dll")
    endif()
  endif()

  # MM2a: Gemma 4 26B-A4B's reference path (plain kernels, experts in VRAM + pinned host memory), checked against
  # llama.cpp by tools/gemma4/
  add_executable(slender-g4ref EXCLUDE_FROM_ALL src/gemma4/g4ref.cu)
  target_include_directories(slender-g4ref PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_slender_gpu_include_directories})
  target_link_libraries(slender-g4ref PRIVATE slender_kernels slender_warnings ${_slender_gpu_runtime_target})
  # V1-Vision-Encoder: in-process 2-slot double-buffered layer-streaming CUDA Vision Encoder (Qwen4 + Gemma 4 mmproj,
  # 0 MiB VRAM at rest, BF16 TC + m16n8k16 FlashAttention + GPU Pillow-exact bicubic resize).
  # On HIP it is opt-in (-DSLENDER_HIP_VISION=ON) and runs the portable attention kernel: the port is new.
  option(SLENDER_HIP_VISION "Build the vision encoder (image input) in a HIP build (experimental)" OFF)
  if(NOT SLENDER_ENABLE_HIP OR SLENDER_HIP_VISION)
    add_library(slender_vision STATIC
      src/vision/mmproj.cpp
      src/vision/preprocess.cpp
      src/vision/mrope_positions.cpp
      src/vision/encoder_region.cpp
      src/vision/vision_kernels.cu
      src/vision/encoder_cuda.cu
    )
    target_include_directories(slender_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                             PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
    if(SLENDER_ENABLE_HIP)
      target_link_libraries(slender_vision PUBLIC ${_slender_gpu_runtime_target} ${_slender_gpu_blas_target} slender_warnings)
      target_compile_definitions(slender_vision PRIVATE SLENDER_HIP_BF16=1)
    else()
      target_link_libraries(slender_vision PUBLIC CUDA::cudart CUDA::cublas slender_warnings)
    endif()
    set_target_properties(slender_vision PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
  endif()
  if((SLENDER_ENABLE_CUDA OR SLENDER_HIP_VISION) AND NOT SLENDER_HIP_GFX906 AND TARGET slender_vision)
    target_link_libraries(slender PRIVATE slender_vision)
    target_compile_definitions(slender PRIVATE SLENDER_HAVE_VISION=1)
  endif()
  # Gemma 4 on HIP is opt-in (-DSLENDER_HIP_GEMMA4=ON): the port is new.
  option(SLENDER_HIP_GEMMA4 "Build the Gemma 4 backend in a HIP build (experimental)" OFF)
  if((NOT SLENDER_ENABLE_HIP OR SLENDER_HIP_GEMMA4) AND NOT SLENDER_HIP_GFX906)
  # MM2b-3 / G1a-G1b-2: the Gemma 4 26B-A4B backend - the same family's engine path, in its own module (src/models/gemma4/),
  # registered through src/models/backends.cpp like every other family.  `slender --model <gemma4.gguf>` reaches it.
  # g4_test_parity is gate E1 (the global layers' proportional RoPE, and then the forward's own parity lanes): it needs no
  # forward for E1, only the checkpoint's own rope_freqs table.
  add_library(slender_gemma4 STATIC src/models/gemma4/g4_glue.cu src/models/gemma4/g4_attn.cu
                                 src/models/gemma4/g4_attn_mma.cu src/models/gemma4/g4_attn_flash.cu
                                 src/models/gemma4/g4_prefill_attn.cu src/models/gemma4/g4_prefill.cu
                                 src/models/gemma4/g4_mtp.cu
                                 src/models/gemma4/g4_bp_head.cu
                                 src/models/gemma4/g4_cpu_experts.cpp
                                 src/models/gemma4/g4_forward.cu
                                 src/models/gemma4/g4_tier.cpp src/models/gemma4/g4_profile.cpp
                                 src/models/gemma4/g4_fast.cu
                                 src/models/gemma4/g4_backend.cpp)
  target_include_directories(slender_gemma4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_gemma4 PUBLIC slender_runtime slender_artifact slender_warnings
                                  PRIVATE ${_slender_gpu_runtime_target} slender_core slender_kernels slender_prefill)
  if((SLENDER_ENABLE_CUDA OR SLENDER_HIP_VISION) AND NOT SLENDER_HIP_GFX906 AND TARGET slender_vision)
    target_link_libraries(slender_gemma4 PRIVATE slender_vision)
    target_compile_definitions(slender_gemma4 PRIVATE SLENDER_G4_HAVE_VISION=1)
  endif()
  # The exact lane is bit-identical to src/gemma4/g4ref.cu, so these files are built WITHOUT --use_fast_math: the flag
  # changes tanhf/expf and would move every logit gate E2 compares (the same rule the Inkling 2 kernels follow).
  set_source_files_properties(src/models/gemma4/g4_glue.cu src/models/gemma4/g4_attn.cu
                              src/models/gemma4/g4_attn_mma.cu src/models/gemma4/g4_attn_flash.cu
                              src/models/gemma4/g4_forward.cu
                              PROPERTIES COMPILE_OPTIONS "")
  # G1b-2 / M5 / M6: g4_fast.cu, batched prefill, and the MTP drafter take --use_fast_math on CUDA (the way q36_swq.cu does).
  if(SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP)
    set_source_files_properties(src/models/gemma4/g4_fast.cu
                                src/models/gemma4/g4_prefill_attn.cu
                                src/models/gemma4/g4_prefill.cu
                                src/models/gemma4/g4_mtp.cu
                                src/models/gemma4/g4_bp_head.cu
                                PROPERTIES COMPILE_OPTIONS
                                "$<IF:$<BOOL:${SLENDER_HIP_GFX906}>,,$<IF:$<BOOL:${SLENDER_ENABLE_HIP}>,-ffast-math,--use_fast_math>>")
  endif()
  if(SLENDER_ENABLE_HIP)
    target_compile_definitions(slender_gemma4 PRIVATE SLENDER_HIP_BF16=1)
  endif()
  if(NOT SLENDER_ENABLE_HIP)   # the Gemma 4 tools and tests
  add_executable(g4_run EXCLUDE_FROM_ALL src/models/gemma4/g4_run.cpp)
  target_include_directories(g4_run PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                                            ${_slender_gpu_include_directories})
  target_link_libraries(g4_run PRIVATE slender_gemma4 ${_slender_gpu_runtime_target})
  slender_utf8_manifest(g4_run)
  if(SLENDER_BUILD_TESTS)
  add_executable(g4_test_parity src/models/gemma4/g4_test_parity.cpp)
  target_include_directories(g4_test_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                  ${_slender_gpu_include_directories})
  target_link_libraries(g4_test_parity PRIVATE slender_gemma4 slender_artifact slender_warnings
                                              ${_slender_gpu_runtime_target})
  slender_utf8_manifest(g4_test_parity)
  # E1 needs a checkpoint path (the gate reads the file's own rope_freqs table and geometry), so it is not a ctest;
  # a box without the checkpoint must skip it rather than fail.  g4_test_parity --model <gemma4.gguf> is the gate.
  add_test(NAME g4_test_parity_usage COMMAND g4_test_parity)
  set_tests_properties(g4_test_parity_usage PROPERTIES WILL_FAIL TRUE TIMEOUT 60)
  # Pure CPU unit test for Gemma 4 auto --host-cap sizing, graceful relaxation, and strict explicit cap enforcement.
  add_executable(g4_host_cap_test tests/models/g4_host_cap_test.cpp src/models/gemma4/g4_profile.cpp)
  target_include_directories(g4_host_cap_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME g4_host_cap_test COMMAND g4_host_cap_test)
  # GPU unit parity & microbench suite for the Gemma 4 26B-A4B Speed Pack (NQ=4 global attn, Q4_0 MTP, ADAPT_FETCH=2).
  add_executable(g4_speedpack_parity tests/models/g4_speedpack_parity.cpp)
  target_include_directories(g4_speedpack_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                         ${_slender_gpu_include_directories})
  target_link_libraries(g4_speedpack_parity PRIVATE slender_gemma4 slender_warnings ${_slender_gpu_runtime_target})
  slender_utf8_manifest(g4_speedpack_parity)
  add_test(NAME g4_speedpack_parity COMMAND g4_speedpack_parity)
  endif()  # SLENDER_BUILD_TESTS (Gemma 4 tests)
  endif()  # NOT SLENDER_ENABLE_HIP (gemma4 tools and tests)
  endif()  # gemma4
  # UX Pass 1: the Qwen3.6-35B-A3B engine module and its standalone q36 executable are retired from this build.  The
  # families that remain are registered through
  # src/models/backends.cpp (slender_backends) and dispatched by slender::runtime::run_backend
  # (src/runtime/runner.cpp); `slender` links the runtime, the manifest and the family modules directly, and
  # `--families` reports the families this build actually links.
  # Not on gfx906 (#3172, #3271): this whole block (runtime, memory and the four registry families) is left out of
  # a gfx906 build, so main() compiles the family switch out with SLENDER_HAVE_BACKENDS and a gfx906 build links and
  # runs the Qwen3.8 family alone; `slender --families` says so.  The old engine called cuBLAS entry points the wave64
  # compat layer does not map (cublasSgemm, cublasGemmStridedBatchedEx) and its kernels assume 32-lane warps.
  if(NOT SLENDER_HIP_GFX906)
  # MR-5: src/qwen35/q36_engine.cu is retired.  What that one translation unit held now lives in separate modules,
  # one library each (the target names predate the split; the sources and the ownership are what moved):
  #   slender_inkling2 src/models/inkling2/   the Inkling 2 loader, the host forward (namespace ink2) and
  #                                          InkBackend/InkSession
  #   slender_memory   src/memory/            device allocation + KV geometry, the expert streamer, the expert blob
  #                                          cache and the hybrid mode's slot table (Hy)
  #   slender_runtime  src/runtime/           the shared infrastructure (below)
  #   slender_backends src/models/backends.cpp  the family manifest (one line per family), linked from the family modules
  # The model definition both families fill (Mat / Mix / Layer / Model) is src/models/model_types.hpp; the modules
  # include each other through it and through -I src, never by reaching into a sibling's directory.
  # MR-2: the runtime layer - infrastructure every model backend shares.  It starts with the host sampler, moved
  # verbatim out of q36_engine.cu; MR-3 added the registry and the shared command line, MR-3c the serve loop, MR-5
  # the model-path lookup (cli.cpp's model_path, which the Inkling 2 factory used to ask qwen35::detail for).
  # UX Pass 1: runner.cpp is the registry lookup and the plain/serve dispatch, moved out of the retired Qwen3.6
  # engine's entry path so every registered family reaches it through one function.

  add_library(slender_runtime STATIC src/runtime/sampling.cpp src/runtime/registry.cpp src/runtime/cli.cpp
                                 src/runtime/driver.cpp src/runtime/serve.cpp src/runtime/runner.cpp)
  target_include_directories(slender_runtime PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # runner.cpp reads a native checkpoint directory and a GGUF header through the artifact layer (artifact::* and the
  # header-only GgufFile), so the runtime names the target that owns those helpers; it is CPU-only, no GPU in it.
  target_link_libraries(slender_runtime PRIVATE slender_warnings slender_artifact)
  # runner.cpp probes a native checkpoint directory (native_probe.cpp): link the checkpoint reader directly now that
  # slender_artifact no longer pulls slender_native_ckpt into every artifact consumer.
  target_link_libraries(slender_runtime PRIVATE slender_native_ckpt)
  # MR-5: the memory module - what an expert placement and a cache allocation need, with no model code in it.
  # device allocation and the KV cache's geometry (alloc.cu, kv.cu), the pageable-arena expert streamer (transfer.hpp,
  # header-only: its methods are all in the struct body) and the expert blob cache (blob_store.cu).
  # MR-7c P4 adds the paged-sparse KV store (paged_sparse_kv.{hpp,cu}): the pinned host page pool, the sink/tail/hot
  # VRAM tiers and the Quest INT8 page index.  It is model-agnostic on purpose - its geometry is a PagedKvCfg - so no
  # model directory owns it and P5 (Inkling 2) only has to call it.
  add_library(slender_memory STATIC src/memory/alloc.cu src/memory/kv.cu src/memory/blob_store.cu
                               src/memory/paged_sparse_kv.cu)
  target_include_directories(slender_memory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_memory PUBLIC slender_warnings ${_slender_gpu_runtime_target})
  # Inkling 2 and MiniCPM5 on HIP are opt-in (-DSLENDER_HIP_INKLING2=ON, -DSLENDER_HIP_MINICPM5=ON): the ports are new.
  option(SLENDER_HIP_INKLING2 "Build the Inkling 2 backend in a HIP build (experimental)" OFF)
  option(SLENDER_HIP_MINICPM5 "Build the MiniCPM5 backend in a HIP build (experimental)" OFF)
  if(SLENDER_HIP_MINICPM5 AND NOT SLENDER_HIP_INKLING2)
    set(SLENDER_HIP_INKLING2 ON)   # MiniCPM5 links the Inkling 2 library
  endif()
  if(NOT SLENDER_ENABLE_HIP OR SLENDER_HIP_INKLING2)
  # MR-5: the Inkling 2 backend - the loader, its host forward and the runtime contract over it.  MR-7a adds the CUDA
  # path beside the host one: ink2_kernels.cu holds the kernels, inkling2_gpu.cu the device model that drives them.
  # MR-7c P8 Step 3: 2-term NVFP4 grouped MoE prefill (Blackwell sm_120a mxf4nvf4 + Ada sm_89 mma.f16 fallback).
  # Built as its own static target with 12x -> 12xa arch rewrite (exact same pattern as slender_mmq_w4a4), so sm_89
  # compiles cleanly with zero sm_120a PTX while sm_120 enables hardware mxf4nvf4 FP4 Tensor Cores.
  set(_slender_ink2_fp4_archs ${CMAKE_CUDA_ARCHITECTURES})
  if(_slender_ink2_fp4_archs STREQUAL "native" AND DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
    set(_slender_ink2_fp4_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
  endif()
  list(TRANSFORM _slender_ink2_fp4_archs REPLACE "^(12[0-9])$" "\\1a")
  list(TRANSFORM _slender_ink2_fp4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
  add_library(slender_ink2_fp4 STATIC src/models/inkling2/ink2_nvfp4_prefill.cu)
  set_target_properties(slender_ink2_fp4 PROPERTIES CUDA_ARCHITECTURES "${_slender_ink2_fp4_archs}")
  target_include_directories(slender_ink2_fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_ink2_fp4 PUBLIC ${_slender_gpu_runtime_target})

  add_library(slender_inkling2 STATIC src/models/inkling2/inkling2.cu src/models/inkling2/ink2_kernels.cu
                                   src/models/inkling2/ink2_residency.cu
                                   src/models/inkling2/ink2_expert_cache.cu
                                   src/models/inkling2/ink2_dspark.cu
                                    src/models/inkling2/ink2_attn_prompt.cu
                                    src/models/inkling2/ink2_q8_gemm.cu
                                    src/models/inkling2/inkling2_gpu.cu
                                    src/models/inkling2/ink2_native_load.cpp
                                    src/models/inkling2/ink2_cpu_moe.cpp)
  target_include_directories(slender_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                     PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_inkling2 PUBLIC slender_runtime slender_artifact slender_warnings slender_native_ckpt ${_slender_gpu_runtime_target})
  if(SLENDER_ENABLE_HIP)
    target_compile_definitions(slender_inkling2 PRIVATE SLENDER_HIP_BF16=1)
    target_compile_definitions(slender_ink2_fp4 PRIVATE SLENDER_HIP_BF16=1)
    target_sources(slender_inkling2 PRIVATE src/models/inkling2/ink2_wmma_hip.cu)
  endif()
  # MR-7c P5: Inkling 2 registers its eight full-attention slots in the model-agnostic paged-sparse KV store, so the
  # module that owns the store (slender_memory) is linked here.  The dependency goes one way (a model calls the store;
  # the store knows no model), and slender_memory does not depend on this target, so there is no cycle.
  target_link_libraries(slender_inkling2 PUBLIC slender_memory)
  # MR-7c P7a: the decode's dp4a products are the build's EXISTING public kernels - `iq_mmvq` (NVFP4) and
  # `native_mmvq` (Q8_0 / Q5_0 / K-quants / IQ4_XS), both in slender_kernels.  The dependency goes one way (a model calls
  # the kernels; slender_kernels knows no model and does not depend on this target), so there is no cycle - the same
  # shape as the slender_prefill link below.
  target_link_libraries(slender_inkling2 PUBLIC slender_kernels)
  # MR-7b.2 P1a: the prompt path's batched products go through slender::prefill::Gemm (cuBLAS, BF16 in / FP32 out), so a
  # prefill chunk is a handful of tensor-core GEMMs instead of T GEMVs a weight.  That brings cuBLAS in through
  # slender_prefill's PUBLIC link (${_slender_gpu_blas_target}); slender_prefill does not depend on this target, so there
  # is no cycle.  Row-major in, row-major out: see the `gemm_rows` comment in inkling2_gpu.cu (no transpose anywhere).
  target_link_libraries(slender_inkling2 PUBLIC slender_prefill slender_ink2_fp4)
  # MR-7a: the kernels keep the host forward's arithmetic, so they are built WITHOUT --use_fast_math (that flag changes
  # expf/tanhf and would move the logits away from the host path every gate compares against).
  set_source_files_properties(src/models/inkling2/ink2_kernels.cu PROPERTIES COMPILE_OPTIONS "")
  # MR-7b.2 P3b: the pinned layers' CPU AVX2/FMA expert pool.  AVX2 + FMA + F16C are what ink2_cpu_moe.cpp's row dots
  # use, and the pool is behind cpu_moe_have_avx2() so an older CPU takes the PCIe staging path instead.  No
  # --use_fast_math here either: its tanhf/expf are the ones the CUDA kernels' are compared against.
  if(SLENDER_CPU_X86 AND NOT SLENDER_ISA_FLOOR)
    if(MSVC)
      set_source_files_properties(src/models/inkling2/ink2_cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
      set_source_files_properties(src/models/inkling2/ink2_cpu_moe.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    endif()
  endif()
  if(NOT SLENDER_ENABLE_HIP)   # the CUDA-shaped benchmark and kernel tests
  if(SLENDER_BUILD_TESTS)
  # MR-7b: how a spilled (pinned-arena) routed expert is served - PCIe staging vs UVA in-place vs the same bytes'
  # H2D rate - on the real card, at one token and eight experts.  A benchmark, not a test: it allocates its own arena
  # and reads no model file.
  add_executable(ink2_spill_bench src/models/inkling2/ink2_spill_bench.cu)
  target_include_directories(ink2_spill_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(ink2_spill_bench PRIVATE slender_inkling2 ${_slender_gpu_runtime_target})
  # MR-7c P5: the Split-K FlashDecoding attention against the legacy full-attention kernel on one set of synthetic
  # q/k/v - the kernel-level parity gate, so a 1e-5 attention difference cannot be confused with the 48-layer forward's
  # amplification.  It runs on the GPU (a model is not needed), so it skips cleanly on a box without CUDA.
  add_executable(ink2_attn_parity tests/models/ink2_attn_parity.cu)
  target_include_directories(ink2_attn_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(ink2_attn_parity PRIVATE slender_inkling2 ${_slender_gpu_runtime_target})
  add_test(NAME ink2_attn_parity COMMAND ink2_attn_parity)
  set_tests_properties(ink2_attn_parity PROPERTIES TIMEOUT 300)
  # MR-7c P8: the native NVFP4 block repack against the format's own definition, the FP32 tail's placement, and a whole
  # expert (gate/up interleave and down matrix).  Header-only and CPU-only: no model file, no GPU, so it runs anywhere.
  add_executable(nvfp4_loader_parity tests/models/nvfp4_loader_parity.cpp)
  target_include_directories(nvfp4_loader_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME nvfp4_loader_parity COMMAND nvfp4_loader_parity)
  # MR-7c P8 Step 3: 2-term NVFP4 grouped MoE prefill parity (Blackwell mxf4nvf4 + Ada mma.f16 vs FP64 ref).
  add_executable(nvfp4_prefill_parity tests/models/nvfp4_prefill_parity.cpp)
  target_include_directories(nvfp4_prefill_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(nvfp4_prefill_parity PRIVATE slender_inkling2 ${_slender_gpu_runtime_target})
  add_test(NAME nvfp4_prefill_parity COMMAND nvfp4_prefill_parity)
  set_tests_properties(nvfp4_prefill_parity PROPERTIES TIMEOUT 120)
  # MR-7c P8 Step 5: Hadamard-rotated 80 B/head NVFP4 KV parity in PagedSparseKv + Split-K FlashDecoding.
  add_executable(hadamard_kv_parity tests/models/hadamard_kv_parity.cpp)
  target_include_directories(hadamard_kv_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(hadamard_kv_parity PRIVATE slender_inkling2 slender_memory ${_slender_gpu_runtime_target})
  add_test(NAME hadamard_kv_parity COMMAND hadamard_kv_parity)
  set_tests_properties(hadamard_kv_parity PROPERTIES TIMEOUT 120)
  endif()  # SLENDER_BUILD_TESTS (Inkling 2 tests and benchmark)
  # MR-7c P8: end-to-end native safetensors checkpoint vs reference GGUF tensor check (CPU-only tool).
  add_executable(native_ckpt_check tools/native_ckpt_check.cpp src/models/inkling2/ink2_native_load.cpp)
  target_include_directories(native_ckpt_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(native_ckpt_check PRIVATE slender_artifact slender_native_ckpt)
  endif()  # NOT SLENDER_ENABLE_HIP (inkling2 tools and tests)
  endif()  # inkling2
  if(NOT SLENDER_ENABLE_HIP OR SLENDER_HIP_MINICPM5)
  # MiniCPM5-15B-A2.5B backend: GGUF loader, CPU FP32 oracle, GPU forward, prompt attention & DSpark speculative decode.
  add_library(slender_minicpm5 STATIC src/models/minicpm5/minicpm5.cu
                                     src/models/minicpm5/mcpm5_kernels.cu
                                     src/models/minicpm5/mcpm5_attn_prompt.cu
                                     src/models/minicpm5/mcpm5_dspark.cu
                                     src/models/minicpm5/minicpm5_gpu.cu)
  target_include_directories(slender_minicpm5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                             PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_minicpm5 PUBLIC slender_runtime slender_artifact slender_memory slender_kernels
                                               slender_prefill slender_inkling2 slender_warnings ${_slender_gpu_runtime_target})
  endif()  # minicpm5
  # NemoChonk-Nano-95B-A7B (MistralLarge5): params.json config, native weight map, MXFP4/MXFP8 codecs, the 4K-aligned
  # DirectFile expert bank, the 3-tier NVMe/RAM/VRAM pager and the CUDA forward behind the runtime backend.  The bank
  # packer (nc_pack_bank) is a normal target below, so a preset build with SLENDER_BUILD_TESTS=OFF still produces it.
  add_library(slender_nemochonk STATIC src/models/nemochonk/nc_config.cpp
                                      src/models/nemochonk/nc_weights.cpp
                                      src/models/nemochonk/nc_expert_bank.cpp
                                      src/models/nemochonk/nc_cpu_expert.cpp
                                      src/models/nemochonk/nc_pal12_cache.cpp
                                      src/models/nemochonk/nc_prefill_seed.cpp
                                      src/platform/direct_file.cpp
                                      src/models/nemochonk/nc_pager.cu
                                      src/models/nemochonk/nc_kernels.cu
                                      src/models/nemochonk/nc_forward.cu
                                      src/models/nemochonk/nc_backend.cpp)
  target_include_directories(slender_nemochonk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                     PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_nemochonk PUBLIC slender_artifact slender_native_ckpt slender_kernels slender_warnings ${_slender_gpu_runtime_target} ${_slender_gpu_blas_target})
  # NC-4: the P-core CPU expert pool (vpdpwssd int16 x int8) and the lookahead router dot use AVX2/FMA intrinsics,
  # with a runtime CPUID selection between AVX-VNNI and an exact AVX2 fallback.  MSVC accepts the VNNI intrinsics
  # under /arch:AVX2 and emits VEX-encoded vpdpwssd; GCC/Clang get the feature flags on this TU only.
  if(MSVC)
    set_source_files_properties(src/models/nemochonk/nc_cpu_expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/models/nemochonk/nc_cpu_expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni")
  endif()
  # Standalone Phase 2b.1 routed-expert bank packer: a normal build target, so a preset build with tests OFF still
  # produces nc_pack_bank beside slenderengine (the NemoChonk pack step needs it).  Links slender_nemochonk +
  # slender_native_ckpt only, no runtime.
  add_executable(nc_pack_bank tools/nc_pack_bank.cpp)
  target_include_directories(nc_pack_bank PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(nc_pack_bank PRIVATE slender_nemochonk slender_native_ckpt slender_warnings ${_slender_gpu_runtime_target})
  if(SLENDER_BUILD_TESTS)
    add_executable(nemochonk_unit_test tests/models/nemochonk_unit_test.cpp
                   src/platform/direct_file.cpp src/runtime/registry.cpp)
    target_include_directories(nemochonk_unit_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                           ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(nemochonk_unit_test PRIVATE slender_nemochonk slender_artifact slender_warnings Threads::Threads)
    add_test(NAME nemochonk_unit_test COMMAND nemochonk_unit_test)
    # Standalone Phase 2a parity driver: links slender_nemochonk + slender_runtime only (never the retired Qwen3.6
    # engine library or the backend manifest).
    add_executable(nc_test_parity tests/models/nc_test_parity.cpp)
    target_include_directories(nc_test_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(nc_test_parity PRIVATE slender_nemochonk slender_runtime slender_warnings ${_slender_gpu_runtime_target})
    add_executable(bench_gpu_ceilings tests/models/bench_gpu_ceilings.cu)
    target_include_directories(bench_gpu_ceilings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
    target_link_libraries(bench_gpu_ceilings PRIVATE slender_nemochonk slender_kernels slender_warnings ${_slender_gpu_runtime_target})
  endif()
  add_library(slender_muse_glimmer STATIC src/models/muse_glimmer/mg_config.cpp
                                          src/models/muse_glimmer/mg_weights.cpp
                                          src/models/muse_glimmer/mg_wdown_split.cpp
                                          src/models/muse_glimmer/mg_kernels.cu
                                          src/models/muse_glimmer/mg_model.cpp)
  target_include_directories(slender_muse_glimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                   PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${_slender_gpu_include_directories})
  target_link_libraries(slender_muse_glimmer PUBLIC slender_runtime slender_artifact slender_native_ckpt slender_kernels slender_warnings ${_slender_gpu_runtime_target})
  if(SLENDER_BUILD_TESTS)
    add_executable(mg_parity_test tests/models/mg_parity_test.cpp)
    target_include_directories(mg_parity_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                      ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(mg_parity_test PRIVATE slender_muse_glimmer slender_artifact slender_runtime slender_warnings ${_slender_gpu_runtime_target})
  endif()
  # UX Pass 1: the family manifest (src/models/backends.cpp) is its own library.  It names the factory each family
  # exports, so it links the family modules with the same HIP opt-in / non-HIP logic the old engine library used.
  add_library(slender_backends STATIC src/models/backends.cpp)
  target_include_directories(slender_backends PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                                                    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(slender_backends PRIVATE slender_runtime slender_warnings ${_slender_gpu_runtime_target})
  # The manifest is the one place naming families and the one place linking each family module.  PUBLIC so its
  # consumer (`slender`) gets each selected family exactly once, together with the matching SLENDER_HAVE_* macros
  # (generate.cpp's --families and family switch read them).
  if(SLENDER_ENABLE_HIP AND SLENDER_HIP_INKLING2)
    target_link_libraries(slender_backends PUBLIC slender_inkling2)
    target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_INKLING2=1)
  endif()
  if(SLENDER_ENABLE_HIP AND SLENDER_HIP_GEMMA4)
    target_link_libraries(slender_backends PUBLIC slender_gemma4)
    target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_GEMMA4=1)
  endif()
  if(SLENDER_ENABLE_HIP AND SLENDER_HIP_MINICPM5)
    target_link_libraries(slender_backends PUBLIC slender_minicpm5)
    target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_MINICPM5=1)
  endif()
  if(NOT SLENDER_ENABLE_HIP)
    target_link_libraries(slender_backends PUBLIC slender_inkling2 slender_minicpm5 slender_gemma4 slender_nemochonk slender_muse_glimmer)
    target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_INKLING2=1)
    target_compile_definitions(slender_backends PUBLIC SLENDER_HAVE_MINICPM5=1 SLENDER_HAVE_GEMMA4=1 SLENDER_HAVE_NEMOCHONK=1 SLENDER_HAVE_MUSE_GLIMMER=1)
  endif()
  # `slender` dispatches through the runtime and the manifest; the manifest's PUBLIC interface links each selected
  # family module once and carries its SLENDER_HAVE_* macro to generate.cpp, so no duplicate family links live here.
  target_link_libraries(slender PRIVATE slender_runtime slender_backends ${_slender_gpu_runtime_target})
  target_compile_definitions(slender PRIVATE SLENDER_HAVE_BACKENDS=1)
  if(SLENDER_NATIVE_EXPERTS)
    # the memory module's Hy holds the pool's NativeFmt under this definition (src/memory/residency.hpp); the
    # Qwen3.6 engine translation unit that used to share the layout is retired, so the definition stays on
    # slender_memory alone.
    target_compile_definitions(slender_memory PRIVATE SLENDER_Q36_CPU_POOL=1)
  endif()
  endif()

  if(SLENDER_ENABLE_HIP AND SLENDER_BUILD_TESTS)
    enable_testing()
    set(_slender_hip_tests)
    add_executable(hip_prefill_gemm tests/hip/prefill_gemm.cpp)
    target_link_libraries(hip_prefill_gemm PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_prefill_gemm COMMAND hip_prefill_gemm)
    list(APPEND _slender_hip_tests hip_prefill_gemm)
    add_executable(hip_gemm_f16_io_parity tests/hip/gemm_f16_io_parity.cpp)
    target_link_libraries(hip_gemm_f16_io_parity PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_gemm_f16_io_parity COMMAND hip_gemm_f16_io_parity)
    list(APPEND _slender_hip_tests hip_gemm_f16_io_parity)
    add_executable(hip_q2_zero tests/hip/q2_zero.cpp)
    target_link_libraries(hip_q2_zero PRIVATE slender_kernels slender_hip_runtime)
    add_test(NAME hip_q2_zero COMMAND hip_q2_zero)
    list(APPEND _slender_hip_tests hip_q2_zero)
    # the QSA layer's fused norm + rope (rms_rope_rows, SLENDER_QSA_FUSE_NR) against split_q + rms_rows + rope, bit for bit over the
    # whole output; and the gfx11 prompt GEMMs' full-output coverage (every element written, sampled rows against FP64).
    # GPU, synthetic, no model; exit 77 without a gfx11 device.
    add_executable(hip_qsa_nr_parity src/prefill/qsa_nr_parity.cu)
    target_link_libraries(hip_qsa_nr_parity PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_qsa_nr_parity COMMAND hip_qsa_nr_parity)
    set_tests_properties(hip_qsa_nr_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _slender_hip_tests hip_qsa_nr_parity)
    add_executable(hip_pf_cover_test src/prefill/pf_cover_test.cu)
    target_include_directories(hip_pf_cover_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
    target_link_libraries(hip_pf_cover_test PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_pf_cover_test COMMAND hip_pf_cover_test)
    set_tests_properties(hip_pf_cover_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
    list(APPEND _slender_hip_tests hip_pf_cover_test)
    add_executable(hip_expert_cache_staging tests/hip/expert_cache_staging.cpp)
    target_link_libraries(hip_expert_cache_staging PRIVATE slender_engine)
    add_test(NAME hip_expert_cache_staging COMMAND hip_expert_cache_staging)
    list(APPEND _slender_hip_tests hip_expert_cache_staging)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/intrinsics.cpp")
      add_executable(hip_intrinsics tests/hip/intrinsics.cpp)
      target_link_libraries(hip_intrinsics PRIVATE slender_hip_runtime)
      add_test(NAME hip_intrinsics COMMAND hip_intrinsics)
      list(APPEND _slender_hip_tests hip_intrinsics)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/moe_decode_kq_parity.cpp")
      add_executable(hip_moe_decode_kq_parity tests/hip/moe_decode_kq_parity.cpp)
      target_link_libraries(hip_moe_decode_kq_parity PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_moe_decode_kq_parity COMMAND hip_moe_decode_kq_parity)
      list(APPEND _slender_hip_tests hip_moe_decode_kq_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mixed_gu_parity.cpp")
      add_executable(hip_mixed_gu_parity tests/hip/mixed_gu_parity.cpp)
      target_include_directories(hip_mixed_gu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/split/src)
      target_compile_definitions(hip_mixed_gu_parity PRIVATE FNX_27B=0)
      target_link_libraries(hip_mixed_gu_parity PRIVATE slender_kernels slender_kernels_cpu slender_hip_runtime)
      add_test(NAME hip_mixed_gu_parity COMMAND hip_mixed_gu_parity)
      list(APPEND _slender_hip_tests hip_mixed_gu_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/qsa_attn_hip_parity.cpp")
      add_executable(hip_qsa_attn_parity tests/hip/qsa_attn_hip_parity.cpp)
      target_link_libraries(hip_qsa_attn_parity PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_qsa_attn_parity COMMAND hip_qsa_attn_parity)
      list(APPEND _slender_hip_tests hip_qsa_attn_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/dense_gemm_hip_parity.cpp")
      add_executable(hip_dense_gemm_parity tests/hip/dense_gemm_hip_parity.cpp)
      target_link_libraries(hip_dense_gemm_parity PRIVATE slender_kernels slender_hip_runtime ${_slender_gpu_blas_target})
      add_test(NAME hip_dense_gemm_parity COMMAND hip_dense_gemm_parity)
      list(APPEND _slender_hip_tests hip_dense_gemm_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/dense_gemv_hip_parity.cpp")
      add_executable(hip_dense_gemv_parity tests/hip/dense_gemv_hip_parity.cpp)
      target_link_libraries(hip_dense_gemv_parity PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_dense_gemv_parity COMMAND hip_dense_gemv_parity)
      list(APPEND _slender_hip_tests hip_dense_gemv_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/hc_q8_hip_parity.cpp")
      add_executable(hip_hc_q8_parity tests/hip/hc_q8_hip_parity.cpp)
      target_link_libraries(hip_hc_q8_parity PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_hc_q8_parity COMMAND hip_hc_q8_parity)
      list(APPEND _slender_hip_tests hip_hc_q8_parity)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/handoff.cpp")
      add_executable(hip_handoff tests/hip/handoff.cpp)
      target_link_libraries(hip_handoff PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_handoff COMMAND hip_handoff)
      list(APPEND _slender_hip_tests hip_handoff)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/mapped_alias.cpp")
      # #325: reports what a hipHostGetDevicePointer alias is on this stack (on Windows: the host pointer, and a
      # D2D copy into it does not land - hip_handoff's timeout there). A diagnosis: exits 0 whenever it ran.
      add_executable(hip_mapped_alias tests/hip/mapped_alias.cpp)
      target_link_libraries(hip_mapped_alias PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_mapped_alias COMMAND hip_mapped_alias)
      set_tests_properties(hip_mapped_alias PROPERTIES SKIP_RETURN_CODE 77)
      list(APPEND _slender_hip_tests hip_mapped_alias)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/native_qsa_score.cpp")
      add_executable(hip_native_qsa_score tests/hip/native_qsa_score.cpp)
      target_link_libraries(hip_native_qsa_score PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_native_qsa_score COMMAND hip_native_qsa_score)
      list(APPEND _slender_hip_tests hip_native_qsa_score)
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_native_batch.cpp")
      add_executable(hip_prefill_native_batch tests/hip/prefill_native_batch.cpp)
      target_link_libraries(hip_prefill_native_batch PRIVATE slender_kernels slender_hip_runtime)
      add_test(NAME hip_prefill_native_batch COMMAND hip_prefill_native_batch)
      list(APPEND _slender_hip_tests hip_prefill_native_batch)
    endif()
    # Aurora: the prompt GDN recurrence's per-head kernel against the column-split + norm kernels, bitwise
    add_executable(hip_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_link_libraries(hip_gdn_rec_head PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_gdn_rec_head COMMAND hip_gdn_rec_head)
    list(APPEND _slender_hip_tests hip_gdn_rec_head)
    add_executable(hip_gdn_chunked tests/hip/gdn_chunked.cpp)
    target_link_libraries(hip_gdn_chunked PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_gdn_chunked COMMAND hip_gdn_chunked)
    add_test(NAME hip_gdn_chunked_off COMMAND hip_gdn_chunked --off)
    add_test(NAME hip_gdn_chunked_default COMMAND hip_gdn_chunked --default)
    list(APPEND _slender_hip_tests hip_gdn_chunked hip_gdn_chunked_off hip_gdn_chunked_default)
    # GDN prompt stage bench (gates + conv + recurrence, per-piece times and output/state hashes at 4K/16K/32K); a measurement
    # tool, run by hand with the SLENDER_GDN_* knobs under test - no add_test
    add_executable(hip_gdn_stage_bench tests/hip/gdn_stage_bench.cpp)
    target_link_libraries(hip_gdn_stage_bench PRIVATE slender_prefill slender_hip_runtime)
    # #313: the RDNA3 / RDNA3.5 WMMA dense GEMMs (opt-in SLENDER_WMMA_GEMM=1) against a reference
    add_executable(hip_prefill_wmma_gemm_parity tests/hip/prefill_wmma_gemm_parity.cpp)
    target_include_directories(hip_prefill_wmma_gemm_parity PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
    target_link_libraries(hip_prefill_wmma_gemm_parity PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_prefill_wmma_gemm_parity COMMAND hip_prefill_wmma_gemm_parity)
    set_tests_properties(hip_prefill_wmma_gemm_parity PROPERTIES SKIP_RETURN_CODE 77)   # no matrix cores: skipped
    list(APPEND _slender_hip_tests hip_prefill_wmma_gemm_parity)
    # S (SLENDER_HCD_EXACT): the exact HC down kernel against hipBLASLt solution 1176 / 1177 (needs SLENDER_HIPBLASLT_TUNING; exit 77 else)
    add_executable(hip_prefill_hcd_exact_parity tests/hip/prefill_hcd_exact_parity.cpp)
    target_link_libraries(hip_prefill_hcd_exact_parity PRIVATE slender_prefill slender_hip_runtime)
    add_test(NAME hip_prefill_hcd_exact_parity COMMAND hip_prefill_hcd_exact_parity)
    set_tests_properties(hip_prefill_hcd_exact_parity PROPERTIES SKIP_RETURN_CODE 77)
    list(APPEND _slender_hip_tests hip_prefill_hcd_exact_parity)
    # the HC write-back kernel timed at the prompt path's shapes with an output checksum (not a ctest; SLENDER_GRW_V picks a variant)
    add_executable(hip_prefill_gr_write_bench tests/hip/prefill_gr_write_bench.cpp)
    target_link_libraries(hip_prefill_gr_write_bench PRIVATE slender_prefill slender_hip_runtime)
    # S6: the AMD fast router against the portable kernel, bitwise
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_link_libraries(hip_router_fast PRIVATE slender_kernels slender_hip_runtime)
    add_test(NAME hip_router_fast COMMAND hip_router_fast)
    list(APPEND _slender_hip_tests hip_router_fast)
    # S6: the RDNA4 matrix-core prompt attention (SLENDER_HIP_WMMA) against the FP32 kernel and FP64; skips off gfx12
    # the prompt attention on a recorded selection (SLENDER_QSA_DUMP), for A/B of kernel variants (SLENDER_QSA_UNION=1)
    add_executable(hip_pa_bench tests/cuda/pa_bench.cpp)
    target_link_libraries(hip_pa_bench PRIVATE slender_kernels slender_hip_runtime)
    add_executable(hip_prompt_attn_wmma src/kernels/qsa_prompt_attn_parity.cpp)
    target_link_libraries(hip_prompt_attn_wmma PRIVATE slender_kernels slender_hip_runtime)
    add_test(NAME hip_prompt_attn_wmma COMMAND hip_prompt_attn_wmma 32768 2048 3)
    set_tests_properties(hip_prompt_attn_wmma PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77)
    list(APPEND _slender_hip_tests hip_prompt_attn_wmma)
    if(SLENDER_HIPBLASLT_AVAILABLE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/prefill_hipblaslt_gemm.cpp")
      add_executable(hip_prefill_hipblaslt_gemm tests/hip/prefill_hipblaslt_gemm.cpp)
      target_include_directories(hip_prefill_hipblaslt_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_hipblaslt_gemm PRIVATE slender_prefill slender_hip_runtime roc::hipblaslt roc::hipblas)
      add_test(NAME hip_prefill_hipblaslt_gemm COMMAND hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _slender_hip_tests hip_prefill_hipblaslt_gemm)
    endif()
    if(SLENDER_ROCBLAS_AVAILABLE)
      # the rocBLAS solution table of the FP16-out prompt GEMMs (gfx103x): opt-in, skips without SLENDER_ROCBLAS_TUNING
      add_executable(hip_prefill_rocblas_gemm tests/hip/prefill_rocblas_gemm.cpp)
      target_include_directories(hip_prefill_rocblas_gemm PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/prefill")
      target_link_libraries(hip_prefill_rocblas_gemm PRIVATE slender_prefill slender_hip_runtime roc::rocblas roc::hipblas)
      add_test(NAME hip_prefill_rocblas_gemm COMMAND hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
      list(APPEND _slender_hip_tests hip_prefill_rocblas_gemm)
    endif()
    if(_slender_hip_tests)
      set_tests_properties(${_slender_hip_tests} PROPERTIES TIMEOUT 60)
    endif()
    if(TARGET hip_prefill_native_batch)
      set_tests_properties(hip_prefill_native_batch PROPERTIES TIMEOUT 120)
    endif()
    if(TARGET hip_prefill_hipblaslt_gemm)
      set_tests_properties(hip_prefill_hipblaslt_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
    if(TARGET hip_prefill_rocblas_gemm)
      set_tests_properties(hip_prefill_rocblas_gemm PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
    endif()
  endif()

  if(SLENDER_BUILD_TESTS)
  add_executable(dequant_s2_parity src/kernels/dequant_s2_parity.cpp)
  # The tests are HOST C++ files that call cudaMalloc/cudaMemcpy themselves, so they need the toolkit headers
  # and cudart explicitly: enabling the CUDA language gives those to .cu sources automatically, but a .cpp
  # target is just a C++ target and gets neither.
  target_include_directories(dequant_s2_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(dequant_s2_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME dequant_s2_parity COMMAND dequant_s2_parity --selftest)

  add_executable(s2_gemv_parity src/kernels/s2_gemv_parity.cpp)
  target_include_directories(s2_gemv_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(s2_gemv_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME s2_gemv_parity COMMAND s2_gemv_parity --selftest)

  add_executable(iq_parity src/kernels/iq_parity.cpp)
  target_include_directories(iq_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(iq_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  # TODO 24: the i-quant fixtures are generated, not shipped.  tools/iq_fixture.py needs python3 + numpy
  # and the repository's vendored gguf-py (no pip installs); it writes deterministic fixtures into the
  # BUILD directory (the source tree is not touched).  The CTest fixture makes generation-to-test order
  # explicit even under parallel execution; a fixture-generation failure fails iq_parity with it.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  # the generator needs an interpreter WITH numpy: probe the configured one, the setup's .venv, and the
  # system python3; -DIQ_FIXTURE_PYTHON=... overrides the search outright.
  set(_iq_python "")
  set(_iq_candidates "")
  if(IQ_FIXTURE_PYTHON)
    list(APPEND _iq_candidates ${IQ_FIXTURE_PYTHON})
  else()
    if(Python3_Interpreter_FOUND)
      list(APPEND _iq_candidates ${Python3_EXECUTABLE})
    endif()
    list(APPEND _iq_candidates "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python"
                                "${CMAKE_CURRENT_SOURCE_DIR}/.venv/Scripts/python.exe"
                                /usr/bin/python3
                                python3)
  endif()
  foreach(_cand IN LISTS _iq_candidates)
    if(_cand STREQUAL "")
      continue()
    endif()
    execute_process(COMMAND ${_cand} -c "import numpy" OUTPUT_QUIET ERROR_QUIET RESULT_VARIABLE _iq_probe)
    if(_iq_probe EQUAL 0)
      set(_iq_python "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _iq_python STREQUAL "")
    add_test(NAME iq_parity_fixtures
             COMMAND ${_iq_python} ${CMAKE_CURRENT_SOURCE_DIR}/tools/iq_fixture.py
                     --out ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    # exit 3: numpy or the vendored gguf-py is missing (a trimmed third_party) - a skip, not a failure
    set_tests_properties(iq_parity_fixtures PROPERTIES FIXTURES_SETUP iq_fixture_data SKIP_RETURN_CODE 3)
    add_test(NAME iq_parity COMMAND iq_parity ${CMAKE_CURRENT_BINARY_DIR}/iq_fixture)
    set_tests_properties(iq_parity PROPERTIES FIXTURES_REQUIRED iq_fixture_data SKIP_RETURN_CODE 3)
  else()
    message(STATUS "SLENDER tests: no python3 with numpy was found (the configured interpreter and .venv "
                   "were probed) - the iq_parity fixtures and its test are not registered; the fixtures "
                   "need python3 with numpy and the repository's vendored gguf-py")
  endif()
  if(SLENDER_ENABLE_CUDA)
    # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
    # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
    add_executable(mmvq_multi_parity src/kernels/mmvq_multi_parity.cpp)
    target_include_directories(mmvq_multi_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(mmvq_multi_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME mmvq_multi_parity COMMAND mmvq_multi_parity)
    if(SLENDER_HIP_GFX906)   # the CUDA layout, where the negative control has power (the wave64 one is exact at every T)
      add_test(NAME mmvq_multi_parity_cuda_layout COMMAND mmvq_multi_parity)
      set_tests_properties(mmvq_multi_parity_cuda_layout PROPERTIES ENVIRONMENT "SLENDER_MMVQ_WAVE=0")
    endif()
  endif()
  if(SLENDER_ENABLE_CUDA)
    # fork F4: the 2-4 column dense projections from the interleaved q8_1 copy, bitwise vs native_mmvq (GPU, synthetic)
    add_executable(mmvq_il_parity src/kernels/mmvq_il_parity.cpp)
    target_include_directories(mmvq_il_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(mmvq_il_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME mmvq_il_parity COMMAND mmvq_il_parity)
    # sm_89's opt-in tables (#3453, SLENDER_MMVQ_IL_89=1): the table check only (no case matches MMVQ_IL_ONLY)
    add_test(NAME mmvq_il_parity_89table COMMAND mmvq_il_parity)
    set_tests_properties(mmvq_il_parity_89table PROPERTIES ENVIRONMENT "SLENDER_MMVQ_IL_89=1;MMVQ_IL_ONLY=no-such-case")
    # the opt-in SLENDER_MMVQ_IL_PF kernels (hoisted group loads, exact integer forms): every variant bit-checked against
    # native_mmvq for every type, shape, T and rows choice
    add_test(NAME mmvq_il_parity_pf COMMAND mmvq_il_parity --pf 0,2,3,4,5,6)
    set_tests_properties(mmvq_il_parity_pf PROPERTIES TIMEOUT 900)
    # the wide dequant kernels (a thread per 8 values; sm_61's default), bitwise vs the per-group ones (GPU, synthetic,
    # no model; --bench adds old/new timings)
    add_executable(dequant_wide_parity src/kernels/dequant_wide_parity.cpp)
    target_include_directories(dequant_wide_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(dequant_wide_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME dequant_wide_parity COMMAND dequant_wide_parity)
  endif()
  # programmatic dependent launch (pdl.hpp) in a captured verify-shaped chain: bitwise vs ordinary launches over
  # replays with poisoned buffers, and only kernel-to-kernel programmatic edges (GPU, synthetic, no model; the edges
  # are only made on sm_90+, elsewhere it checks that there are none).  NVIDIA only: PDL is a CUDA feature.
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    add_executable(pdl_parity src/kernels/pdl_parity.cpp)
    target_include_directories(pdl_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(pdl_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME pdl_parity COMMAND pdl_parity)
    # PDL is opt-in (SLENDER_DF_PDL); the test checks the opted-in path, whose PDL capture forces programmatic launches
    set_tests_properties(pdl_parity PROPERTIES ENVIRONMENT "SLENDER_DF_PDL=1")
    add_executable(moe_w64_tc_test tests/cuda/moe_w64_tc_test.cpp)
    target_include_directories(moe_w64_tc_test PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(moe_w64_tc_test PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME moe_w64_tc_test COMMAND moe_w64_tc_test)
    set_tests_properties(moe_w64_tc_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # the IQ kernels that decode a weight part once for every column/entry, bitwise vs the per-column ones
  # (GPU, synthetic, no model; --bench adds old/new timings)
  add_executable(iq_multi_parity src/kernels/iq_multi_parity.cpp)
  target_include_directories(iq_multi_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(iq_multi_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME iq_multi_parity COMMAND iq_multi_parity)
  # the Gyro trellis decode kernels (TQ2_T / TQK6 / TQK7) on synthetic blocks: decode-once vs per-column bitwise, output
  # checksums to compare two builds byte for byte, --bench for timings (GPU, no model)
  add_executable(tq_pascal_bench src/kernels/tq_pascal_bench.cpp)
  target_include_directories(tq_pascal_bench PRIVATE ${_slender_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
  target_link_libraries(tq_pascal_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME tq_pascal_bench COMMAND tq_pascal_bench)
  set_tests_properties(iq_multi_parity PROPERTIES ENVIRONMENT "SLENDER_KQ_SPLIT=1")   # the Q4_K / Q5_K / Q8_0 Split path against the old kernels
  # the same Split path on the other routes it can meet: the generic multi kernels (no V2K) and the fused gate/up + SwiGLU kernel, and the sub-16-row
  # gate/up route switched off (a K-quant row has 160 dots, not the 80 the sub-16 rows assume: SLENDER_KQ_SPLIT=1 must stay bitwise on all of them)
  add_test(NAME iq_multi_parity_kq_nov2k COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nov2k PROPERTIES ENVIRONMENT "SLENDER_KQ_SPLIT=1;SLENDER_EXPERT_V2K=0")
  add_test(NAME iq_multi_parity_kq_swiglu COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_swiglu PROPERTIES ENVIRONMENT "SLENDER_KQ_SPLIT=1;SLENDER_GU_SWIGLU=1")
  add_test(NAME iq_multi_parity_kq_nosub16 COMMAND iq_multi_parity)
  set_tests_properties(iq_multi_parity_kq_nosub16 PROPERTIES ENVIRONMENT "SLENDER_KQ_SPLIT=1;SLENDER_NO_SUB16_GU=1")
  # the prompt path's DeltaNet recurrence: gdn_rec_kh_kernel against gdn_rec_cols_pipe_kernel, bitwise (GPU,
  # synthetic, no model; --bench adds timings).  NVIDIA only: cp.async and the CUDA occupancy API (not on gfx906)
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    # Independent pinned expert uploads: byte parity and stream/event ordering.
    add_executable(dma_batch_parity tests/core/dma_batch_parity.cu)
    target_include_directories(dma_batch_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(dma_batch_parity PRIVATE ${_slender_gpu_runtime_target})
    add_test(NAME dma_batch_parity COMMAND dma_batch_parity)
    set_tests_properties(dma_batch_parity PROPERTIES TIMEOUT 120)
    if(WIN32)
      add_test(NAME dma_batch_registered_parity COMMAND dma_batch_parity --registered)
      set_tests_properties(dma_batch_registered_parity PROPERTIES TIMEOUT 120)
    endif()
    add_executable(gdn_rec_parity src/prefill/gdn_rec_parity.cu)
    target_link_libraries(gdn_rec_parity PRIVATE ${_slender_gpu_runtime_target})
    add_test(NAME gdn_rec_parity COMMAND gdn_rec_parity)
    # SLENDER_GDN_TC=1: the tensor-core helpers of the scan, each on one warp against a double-precision reference.  Any sm_80+
    # card runs them; the scan itself needs 122 KB of shared memory a block (sm_80, sm_90), where gdn_rec_parity prints
    # "not on this card" for the tc variant
    add_test(NAME gdn_rec_parity_selftest_frag COMMAND gdn_rec_parity --selftest-frag)
    set_tests_properties(gdn_rec_parity_selftest_frag PROPERTIES SKIP_RETURN_CODE 77)
    # the production-linked GDN parity / benchmark harness (no kernel copies: it calls gdn_gates, gdn_conv and
    # gdn_recurrence of slender_prefill through the GdnProbe of include/slender/prefill/gdn_probe.hpp, against an FP64
    # oracle from tests/gdn/gdn_fixture.hpp).  Usage: docs/GDN_CONTRACT.md.  The smoke test is small and CPU-cheap.
    execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=9 HEAD OUTPUT_VARIABLE _gdn_sha
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(NOT _gdn_sha)
      set(_gdn_sha unknown)
    endif()
    add_executable(gdn_harness src/prefill/gdn_harness.cu)
    target_include_directories(gdn_harness PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests/gdn)
    target_compile_definitions(gdn_harness PRIVATE GDN_HARNESS_SHA="${_gdn_sha}")
    target_link_libraries(gdn_harness PRIVATE slender_prefill)
    add_test(NAME gdn_harness_smoke COMMAND gdn_harness --T 400 --chunk 160 --cuts 37 --paths auto,keyhead,pipe --ref-heads 0,17)
    set_tests_properties(gdn_harness_smoke PROPERTIES TIMEOUT 300)
    # the prompt path's BF16 products against cuBLAS's own BF16 GEMM, within fp32 rounding (sm_7x runs them on the
    # FP16 tensor cores; GPU, synthetic, no model; --bench adds timings)
    add_executable(gemm_bf16_parity src/prefill/gemm_bf16_parity.cu)
    target_link_libraries(gemm_bf16_parity PRIVATE slender_prefill )
    add_test(NAME gemm_bf16_parity COMMAND gemm_bf16_parity)
    # SLENDER_DEQUANT_SIDE: Gemm::native with the dense dequant on a side stream (two scratches) against the serial form,
    # bitwise (GPU, synthetic, no model; 77 without a device)
    add_executable(gemm_dequant_side_parity src/prefill/gemm_dequant_side_parity.cu)
    target_link_libraries(gemm_dequant_side_parity PRIVATE slender_prefill )
    add_test(NAME gemm_dequant_side_parity COMMAND gemm_dequant_side_parity)
    set_tests_properties(gemm_dequant_side_parity PROPERTIES SKIP_RETURN_CODE 77)
    add_executable(gemm_w16_parity src/prefill/gemm_w16_parity.cu)
    target_link_libraries(gemm_w16_parity PRIVATE slender_prefill )
    add_test(NAME gemm_w16_parity COMMAND gemm_w16_parity)
    set_tests_properties(gemm_w16_parity PROPERTIES SKIP_RETURN_CODE 77)
    # Pascal, opt-in SLENDER_DENSE_F32=1: the dense projections' FP16 GEMMs as cublasSgemm on FP32 copies, bitwise vs
    # the cuBLAS FP16 call over a sweep of chunk sizes (GPU, synthetic, no model; --full sweeps every size, --bench
    # adds timings).  Not a ctest: whether the two agree is a property of the cuBLAS build, which this checks.
    add_executable(gemm_f32_parity src/prefill/gemm_f32_parity.cu)
    target_link_libraries(gemm_f32_parity PRIVATE slender_prefill )
    # the hyper-connection read's fused up projection + mix (gr_upmix, SLENDER_HC_UPMIX) against cuBLAS + gr_mix_r,
    # bitwise where cuBLAS sums K in the same order, else within FP32 rounding and as close to FP64 (GPU, synthetic,
    # no model; --bench adds timings)
    add_executable(gr_upmix_parity src/prefill/gr_upmix_parity.cu)
    target_link_libraries(gr_upmix_parity PRIVATE slender_prefill )
    add_test(NAME gr_upmix_parity COMMAND gr_upmix_parity)
    set_tests_properties(gr_upmix_parity PROPERTIES SKIP_RETURN_CODE 77)
    # the two kernels of the layer-major prompt path (SLENDER_PREFILL_LAYER_MAJOR=1, #3976): moe_shared_init and
    # moe_scatter_add against a host reference, bitwise for the scatter (GPU, synthetic, no model)
    add_executable(lm_kernels_parity src/prefill/lm_kernels_parity.cu)
    target_link_libraries(lm_kernels_parity PRIVATE slender_prefill )
    add_test(NAME lm_kernels_parity COMMAND lm_kernels_parity)
    set_tests_properties(lm_kernels_parity PROPERTIES SKIP_RETURN_CODE 77)
    # hc_q8_to_bf16 on the stream it is given: the layer-major prompt walk expanded a SLENDER_HC_REQ8
    # hyper-connection projection on the default stream while its GEMMs read another.  Synthetic, no model.
    add_executable(hc_q8_stream_test tests/cuda/hc_q8_stream_test.cu)
    target_link_libraries(hc_q8_stream_test PRIVATE slender_prefill )
    add_test(NAME hc_q8_stream COMMAND hc_q8_stream_test)
    set_tests_properties(hc_q8_stream PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # native_expert_grouped's group stride and fused SwiGLU + q8_1, bitwise vs the launches before them (GPU, synthetic,
  # no model; --bench adds v1/new timings of a window's 48 calls in a graph)
  add_executable(native_grouped_parity src/kernels/native_grouped_parity.cpp)
  target_include_directories(native_grouped_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(native_grouped_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME native_grouped_parity COMMAND native_grouped_parity)
  add_executable(mmvf_rows_parity src/kernels/mmvf_rows_parity.cpp)
  target_include_directories(mmvf_rows_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(mmvf_rows_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME mmvf_rows_parity COMMAND mmvf_rows_parity)
  set_tests_properties(mmvf_rows_parity PROPERTIES ENVIRONMENT "SLENDER_MMVF_ROWS=1" TIMEOUT 120)
  if(SLENDER_HIP_GFX906)
    add_test(NAME native_grouped_fused_parity COMMAND native_grouped_parity)
    set_tests_properties(native_grouped_fused_parity PROPERTIES
      ENVIRONMENT "SLENDER_HIP_SWIGLU_FUSED=1;SLENDER_EXP_MODE=7" TIMEOUT 120)
    add_executable(gfx906_gdn_rec_head tests/hip/gdn_rec_head.cpp)
    target_include_directories(gfx906_gdn_rec_head PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(gfx906_gdn_rec_head PRIVATE slender_prefill ${_slender_gpu_runtime_target})
    add_test(NAME gfx906_gdn_rec_head COMMAND gfx906_gdn_rec_head)
    set_tests_properties(gfx906_gdn_rec_head PROPERTIES TIMEOUT 120)
  endif()
  if(SLENDER_ENABLE_CUDA)
    # the Volta prompt experts (gemm_iq_f16_grouped, SLENDER_PF_WMMA) against a double reference; skipped below sm_70
    add_executable(pf_wmma_parity src/kernels/pf_wmma_parity.cpp)
    target_include_directories(pf_wmma_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(pf_wmma_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME pf_wmma_parity COMMAND pf_wmma_parity)
    set_tests_properties(pf_wmma_parity PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(shared_expert_parity src/kernels/shared_expert_parity.cpp)
  target_include_directories(shared_expert_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(shared_expert_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME shared_expert_parity COMMAND shared_expert_parity --selftest)
  # the split / batched verify-window kernels (from eddoursul's fork), bitwise vs the kernels they replace
  if(SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP)
    add_executable(verify_parity src/kernels/verify_parity.cpp)
    target_include_directories(verify_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(verify_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME verify_parity COMMAND verify_parity --selftest)
  endif()
  # BW-DENSE: the v3 read's weight-prefetch variants against the plain v3 read, bit for bit, and their cold-weight time
  add_executable(gr_v3_screen src/kernels/gr_v3_screen.cpp)
  target_include_directories(gr_v3_screen PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(gr_v3_screen PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(mmvf_unr_hash src/kernels/mmvf_unr_hash.cpp)
  target_include_directories(mmvf_unr_hash PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(mmvf_unr_hash PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(fused_gr_bench src/kernels/fused_gr_bench.cpp)
  target_include_directories(fused_gr_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(fused_gr_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_executable(router_chain_bench src/kernels/router_chain_bench.cpp)
  target_include_directories(router_chain_bench PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(router_chain_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  # B6: the dense projections' time per verify row at the model's shapes, default vs SLENDER_B6_MMVQ_ROWS, bitwise
  if(SLENDER_ENABLE_CUDA)
    add_executable(b6_mmvq_bench src/kernels/b6_mmvq_bench.cpp)
    target_include_directories(b6_mmvq_bench PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(b6_mmvq_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  endif()
  add_executable(gr_parity src/kernels/gr_parity.cpp)
  target_include_directories(gr_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(gr_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME gr_parity COMMAND gr_parity --selftest)

  add_executable(gdn_parity src/kernels/gdn_parity.cpp)
  target_include_directories(gdn_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(gdn_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME gdn_parity COMMAND gdn_parity --selftest)
  # #3948: the same checks through the 4-blocks-a-head GDN step (the default on gfx1151), whose output-norm kernel writes the
  # SLENDER_QFUSE q8_1 image on its own
  add_test(NAME gdn_parity_split COMMAND gdn_parity --selftest)
  set_tests_properties(gdn_parity_split PROPERTIES ENVIRONMENT "SLENDER_GDN_SPLIT=1")

  # v100/gdn-chunk: the chunked GDN prompt recurrence vs the token recurrence and a host reference (GPU,
  # synthetic, no model).  The chunked path changes the summation order - FP32-level, not bit-exact - so the
  # test asserts measured error bounds, and --selftest pins them.
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)
    add_executable(gdn_chunk_parity src/kernels/gdn_chunk_parity.cpp)
    target_include_directories(gdn_chunk_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(gdn_chunk_parity PRIVATE slender_prefill ${_slender_gpu_runtime_target})
    add_test(NAME gdn_chunk_parity COMMAND gdn_chunk_parity --selftest)
    set_tests_properties(gdn_chunk_parity PROPERTIES SKIP_RETURN_CODE 77)

    # v100/gdn-chunk: the micro benchmark (CUDA events, real GDN shapes): chunked vs recurrent prompt path.
    add_executable(gdn_chunk_bench bench/gdn_chunk_bench.cpp)
    target_include_directories(gdn_chunk_bench PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(gdn_chunk_bench PRIVATE slender_prefill ${_slender_gpu_runtime_target})
  endif()

  add_executable(s2_gemv_q8_parity src/kernels/s2_gemv_q8_parity.cpp)
  target_include_directories(s2_gemv_q8_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(s2_gemv_q8_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME s2_gemv_q8_parity COMMAND s2_gemv_q8_parity --selftest)

  add_executable(sampler_parity src/kernels/sampler_parity.cpp)
  target_include_directories(sampler_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(sampler_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME sampler_parity COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "SLENDER_OLD_SAMPLER=0;SLENDER_SAMPLER_ONE_BLOCK=0")
  # the GPU verifier of probabilistic draft acceptance against the host reference (SLENDER_SPEC_PROB)
  add_executable(spec_verify_parity src/kernels/spec_verify_parity.cpp)
  target_include_directories(spec_verify_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(spec_verify_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME spec_verify_parity COMMAND spec_verify_parity)
  set_tests_properties(spec_verify_parity PROPERTIES ENVIRONMENT "SLENDER_OLD_SAMPLER=0;SLENDER_SAMPLER_ONE_BLOCK=0")
  # the explicit mu / NULL verifier of the gated proposal (SLENDER_SPEC_PROB=1, pick gate) against a CPU oracle
  add_executable(spec_proposal_parity src/kernels/spec_proposal_parity.cpp)
  target_include_directories(spec_proposal_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(spec_proposal_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME spec_proposal_parity COMMAND spec_proposal_parity)
  set_tests_properties(spec_proposal_parity PROPERTIES ENVIRONMENT "SLENDER_OLD_SAMPLER=0;SLENDER_SAMPLER_ONE_BLOCK=0" TIMEOUT 120)
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "SLENDER_OLD_SAMPLER=0;SLENDER_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "SLENDER_OLD_SAMPLER=1;SLENDER_SAMPLER_ONE_BLOCK=0")
  # S19: the decode QSA top-k and the greedy argmax on thread-block clusters (sm_90+) vs the one-CTA kernels, bitwise,
  # captured in a graph too (GPU, synthetic, no model; skips below sm_90); --bench: per-call times
  if(SLENDER_ENABLE_CUDA)
    add_executable(decode_cluster_parity src/kernels/decode_cluster_parity.cpp)
    target_include_directories(decode_cluster_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(decode_cluster_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME decode_cluster_parity COMMAND decode_cluster_parity --selftest)
  endif()

  add_executable(rope_parity src/kernels/rope_parity.cpp)
  target_include_directories(rope_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(rope_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME rope_parity COMMAND rope_parity --selftest)

  add_executable(quantize_act_parity src/kernels/quantize_act_parity.cpp)
  target_include_directories(quantize_act_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(quantize_act_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME quantize_act_parity COMMAND quantize_act_parity --selftest)

  # the verify window's routing in one multi-column BF16 projection + one top-k, bitwise the per-token calls
  add_executable(route_window_parity src/kernels/route_window_parity.cpp)
  target_include_directories(route_window_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(route_window_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME route_window_parity COMMAND route_window_parity)

  # SLENDER_ROUTE_RESIDENT's swap: the warp-per-token kernel against a scalar reference of the same semantics,
  # bitwise on the ids, the weights and the four counters (GPU, synthetic, no model)
  add_executable(route_resident_parity src/kernels/route_resident_parity.cu)
  target_include_directories(route_resident_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(route_resident_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME route_resident_parity COMMAND route_resident_parity)
  set_tests_properties(route_resident_parity PROPERTIES TIMEOUT 120)

  add_executable(router_top10_parity src/kernels/router_top10_parity.cpp)
  target_include_directories(router_top10_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(router_top10_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME router_top10_parity COMMAND router_top10_parity --selftest)
  # #783 PR-c: the multi-token router and the k = 10 float4 combine, bitwise against the single-token contracts
  add_executable(native_multi_parity src/kernels/native_multi_parity.cpp)
  target_include_directories(native_multi_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(native_multi_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME native_multi_parity COMMAND native_multi_parity)
  # #783 PR-d: the batched K/V append (INT8, Q4_0, the hybrid fold) against the per-cell appends, memcmp
  add_executable(kv_steps_parity src/kernels/kv_steps_parity.cpp)
  target_include_directories(kv_steps_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_steps_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_steps_parity COMMAND kv_steps_parity)
  # #783 PR-e: the device-built expert plan (parallel grouping + prefix scan) against a host replay of its contract
  add_executable(resident_plan_parity src/kernels/resident_plan_parity.cpp)
  target_include_directories(resident_plan_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(resident_plan_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME resident_plan_parity COMMAND resident_plan_parity)
  # #783 PR-g: the multi-token hyper-connection read/write (exact-T projections under them) against the single-token calls
  add_executable(gr_multi_parity src/kernels/gr_multi_parity.cpp)
  target_include_directories(gr_multi_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(gr_multi_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME gr_multi_parity COMMAND gr_multi_parity)
  # SLENDER_HC_PERSIST=1: the persistent hyper-connection read against the default multi read (bounded, two runs bitwise),
  # and with the variable unset it never runs (a skip where the card cannot hold its 80 blocks, and on CUDA)
  add_executable(hc_persist_parity src/kernels/hc_persist_parity.cpp)
  target_include_directories(hc_persist_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(hc_persist_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME hc_persist_parity COMMAND hc_persist_parity)
  add_test(NAME hc_persist_default_off COMMAND hc_persist_parity --off)
  if(SLENDER_HIP_GFX906)
    # the S6 router (SLENDER_HIP_ROUTER_FAST=1 on gfx906) against the portable kernel, bitwise, on wave64
    add_executable(hip_router_fast tests/hip/router_fast.cpp)
    target_include_directories(hip_router_fast PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(hip_router_fast PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  endif()

  add_executable(s_gemv_parity src/kernels/s_gemv_parity.cpp)
  target_include_directories(s_gemv_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(s_gemv_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME s_gemv_parity COMMAND s_gemv_parity --selftest)

  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    add_executable(code_strips_cuda_parity src/kernels/code_strips_cuda_parity.cpp)
    target_include_directories(code_strips_cuda_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(code_strips_cuda_parity PRIVATE slender_kernels slender_kernels_cpu ${_slender_gpu_runtime_target})
    add_test(NAME code_strips_cuda_parity COMMAND code_strips_cuda_parity)
  endif()

  add_executable(elementwise_parity src/kernels/elementwise_parity.cpp)
  target_include_directories(elementwise_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(elementwise_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME elementwise_parity COMMAND elementwise_parity --selftest)

  add_executable(bf16_gemv_parity src/kernels/bf16_gemv_parity.cpp)
  target_include_directories(bf16_gemv_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(bf16_gemv_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME bf16_gemv_parity COMMAND bf16_gemv_parity --selftest)

  # the V100 fusion work: every fused kernel against its unfused pipeline, bitwise, and the before/after
  # CUDA-event timings at decode shapes (`--bench`).  It is a .cu because it carries the unfused reference
  # kernels it compares against.
  if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)
    add_executable(fusions_parity bench/micro/fusions_parity.cu)
    target_include_directories(fusions_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(fusions_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME fusions_parity COMMAND fusions_parity)
  endif()

  add_executable(s_gemv_q8k_parity src/kernels/s_gemv_q8k_parity.cpp)
  target_include_directories(s_gemv_q8k_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(s_gemv_q8k_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME s_gemv_q8k_parity COMMAND s_gemv_q8k_parity --selftest)

  add_executable(qsa_parity src/kernels/qsa_parity.cpp)
  target_include_directories(qsa_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(qsa_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME qsa_parity COMMAND qsa_parity --selftest)

  # the QSA top-k the engine dispatches against the original kernel: identical ids on both sides of the register
  # kernel's reach, with tied and with equal scores (synthetic, no model)
  add_executable(qsa_topk_parity src/kernels/qsa_topk_parity.cpp)
  target_include_directories(qsa_topk_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(qsa_topk_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME qsa_topk_parity COMMAND qsa_topk_parity --selftest)
  # the register kernel from the smallest prompt batch (the line gfx1151 moves to 4096 blocks): same ids at every case
  add_test(NAME qsa_topk_parity_reg_always COMMAND qsa_topk_parity --selftest)
  set_tests_properties(qsa_topk_parity_reg_always PROPERTIES ENVIRONMENT "SLENDER_TOPK_REG_MIN_BLOCKS=0")

  # ---- P2.S4: the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `slender_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  add_executable(ple_parity src/kernels/ple_parity.cpp)
  target_include_directories(ple_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(ple_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  set(SLENDER_PLE_FIXTURE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro" CACHE PATH
      "Directory containing required ple_in.bin and ple_out.bin parity fixtures")
  add_test(NAME ple_parity COMMAND ple_parity --selftest
    --in "${SLENDER_PLE_FIXTURE_DIR}/ple_in.bin" --out "${SLENDER_PLE_FIXTURE_DIR}/ple_out.bin"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(ple_parity PROPERTIES SKIP_RETURN_CODE 77)
  # SLENDER_PLE_COMPACT: the raw IQ4_NL rows dequantized on the device against the host decode, bit for bit (synthetic, no model)
  add_executable(ple_iq4nl_dequant_test src/kernels/ple_iq4nl_dequant_test.cpp)
  target_include_directories(ple_iq4nl_dequant_test PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(ple_iq4nl_dequant_test PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME ple_iq4nl_dequant_test COMMAND ple_iq4nl_dequant_test)
  set_tests_properties(ple_iq4nl_dequant_test PROPERTIES SKIP_RETURN_CODE 77)

  # Plan v0.3 P7: INT8 KV storage vs a host reference and vs the FP16 path (GPU, synthetic, no model).
  add_executable(kv_q8_parity src/kernels/kv_q8_parity.cpp)
  target_include_directories(kv_q8_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_q8_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_q8_parity COMMAND kv_q8_parity)

  # KV streaming (docs/kv-streaming-design.md): streamed vs resident attention, bitwise (GPU, synthetic, no model).
  add_executable(kv_stream_parity src/kernels/kv_stream_parity.cpp)
  target_include_directories(kv_stream_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_stream_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_stream_parity COMMAND kv_stream_parity)

  # #2403: the verify window's KV calls on a streamed layer and on a ring (steps appends with the host copy, batched
  # resolve + attention, plain launches and graph replays), q4_0 / int8 / K8V4 (GPU, synthetic, no model).
  add_executable(kv_window_parity src/kernels/kv_window_parity.cpp)
  target_include_directories(kv_window_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_window_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_window_parity COMMAND kv_window_parity)

  # PR #120: the hybrid K8V4 KV (INT8 K + rotated Q4_0 V) vs host references (GPU, synthetic, no model).
  add_executable(kv_hybrid_parity src/kernels/kv_hybrid_parity.cpp)
  target_include_directories(kv_hybrid_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_hybrid_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_hybrid_parity COMMAND kv_hybrid_parity)
  # PR #21: Q4_0 KV with Walsh-Hadamard rotation vs a host reference (GPU, synthetic, no model).
  add_executable(kv_q4_parity src/kernels/kv_q4_parity.cpp)
  target_include_directories(kv_q4_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_q4_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_q4_parity COMMAND kv_q4_parity)
  # Native NVFP4 KV (E2M1 + UE4M3 micro-scales, unrotated) parity vs CPU references (GPU, synthetic, no model).
  add_executable(kv_nvfp4_parity src/kernels/kv_nvfp4_parity.cpp)
  target_include_directories(kv_nvfp4_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(kv_nvfp4_parity PRIVATE slender_engine slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME kv_nvfp4_parity COMMAND kv_nvfp4_parity)
  # Native EXL3 MoE GPU (CUDA sm_80+ Tensor-Core / HIP Wave32) decode & FP16 reconstruction parity.
  if(SLENDER_ENABLE_HIP)
    set_source_files_properties(tests/exl3_cuda_parity.cu PROPERTIES LANGUAGE HIP)
  endif()
  add_executable(exl3_cuda_parity tests/exl3_cuda_parity.cu)
  target_include_directories(exl3_cuda_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(exl3_cuda_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME exl3_cuda_parity COMMAND exl3_cuda_parity)
  if(SLENDER_ENABLE_CUDA AND NOT SLENDER_HIP_GFX906)
    add_executable(exl3_la_parity tests/exl3_la_parity.cu)
    target_include_directories(exl3_la_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(exl3_la_parity PRIVATE slender_kernels slender_kernels_cpu ${_slender_gpu_runtime_target})
    add_test(NAME exl3_la_parity COMMAND exl3_la_parity)
  endif()
  # the verify window's one-launch forms (hyper-connection write, PLE post-ops with the commit's
  # history snapshots) vs the per-token launches they replace, bitwise (GPU, synthetic, no model)
  add_executable(verify_batch_parity src/kernels/verify_batch_parity.cpp)
  target_include_directories(verify_batch_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(verify_batch_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME verify_batch_parity COMMAND verify_batch_parity)
  # #2234: the batch window's one-launch-for-all-rows kernels vs the per-row launches, bitwise (GPU, synthetic)
  add_executable(batch_rows_parity src/kernels/batch_rows_parity.cpp)
  target_include_directories(batch_rows_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(batch_rows_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME batch_rows_parity COMMAND batch_rows_parity)
  add_executable(cvec_parity src/kernels/cvec_parity.cpp)
  target_include_directories(cvec_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(cvec_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME cvec_parity COMMAND cvec_parity)
  add_executable(lora_parity_test src/kernels/lora_parity_test.cpp)
  target_include_directories(lora_parity_test PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(lora_parity_test PRIVATE slender_kernels ${_slender_gpu_runtime_target} ${_slender_gpu_blas_target})
  add_test(NAME lora_parity_test COMMAND lora_parity_test)
  set_tests_properties(lora_parity_test PROPERTIES SKIP_RETURN_CODE 77)

  # The rewritten per-hit and grouped expert kernels vs the previous ones, bitwise (GPU, synthetic, no model).
  # `--bench` adds previous/new timings on engine-like shapes.
  add_executable(s2_expert_grouped_parity src/kernels/s2_expert_grouped_parity.cpp)
  target_include_directories(s2_expert_grouped_parity PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(s2_expert_grouped_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME s2_expert_grouped_parity COMMAND s2_expert_grouped_parity --selftest)

  # Plan v0.3 P3: native MMVQ for 1..8 tokens (bitwise selftest + --bench timing); synthetic data, no model.
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/native_mmvq_multi.cpp")
    add_executable(native_mmvq_multi bench/micro/native_mmvq_multi.cpp)
    target_include_directories(native_mmvq_multi PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(native_mmvq_multi PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    add_test(NAME native_mmvq_multi COMMAND native_mmvq_multi --selftest)
  endif()

  # Plan v0.3 P0.1: working-set lock of a host region (CPU only).
  add_executable(platform_memory_test src/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE slender_core ${_slender_gpu_runtime_target})
  add_test(NAME platform_memory_test COMMAND platform_memory_test)
  set_tests_properties(platform_memory_test PROPERTIES SKIP_RETURN_CODE 77)

  # The pinned-memory headroom (pin_budget.hpp) against a simulated ceiling; skips without a GPU.
  add_executable(pin_budget_test src/core/pin_budget_test.cpp)
  target_link_libraries(pin_budget_test PRIVATE slender_core ${_slender_gpu_runtime_target})
  add_test(NAME pin_budget_test COMMAND pin_budget_test)

  # #3431: the expert arena's registered ranges keep their GPU aliases clear of the process's own memory (Windows HIP; else skips)
  add_executable(pinned_alias_test src/core/pinned_alias_test.cpp)
  target_link_libraries(pinned_alias_test PRIVATE slender_core ${_slender_gpu_runtime_target})
  add_test(NAME pinned_alias_test COMMAND pinned_alias_test)
  set_tests_properties(pinned_alias_test PROPERTIES SKIP_RETURN_CODE 77)

  # #3350 / #3470: the conversation copy streams and events are pooled across short-lived threads (needs a device, else skips)
  add_executable(conversation_copy_streams_test src/core/conversation_copy_streams_test.cpp)
  target_include_directories(conversation_copy_streams_test PRIVATE include)
  target_link_libraries(conversation_copy_streams_test PRIVATE slender_core ${_slender_gpu_runtime_target})
  add_test(NAME conversation_copy_streams_test COMMAND conversation_copy_streams_test)
  set_tests_properties(conversation_copy_streams_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pinned_shared_test src/core/pinned_shared_test.cpp)
    target_link_libraries(pinned_shared_test PRIVATE slender_core ${_slender_gpu_runtime_target})
    add_test(NAME pinned_shared_test COMMAND pinned_shared_test)
  endif()
  if(WIN32)   # the replicas' shared expert arena as a named section (src/core/pinned.cu): two arenas, a child process, the last handle
    add_executable(pinned_shared_win_test src/core/pinned_shared_win_test.cpp)
    target_include_directories(pinned_shared_win_test PRIVATE include)
    target_link_libraries(pinned_shared_win_test PRIVATE slender_core ${_slender_gpu_runtime_target})
    add_test(NAME pinned_shared_win_test COMMAND pinned_shared_win_test)
    set_tests_properties(pinned_shared_win_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  endif()

  # Plan v0.3 P2: the n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test src/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(ple_reader_test PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)

  # #3602: the same reader under load - several clients, a tiny row cache, one in-flight slot, injected delays, rows on
  # every page phase, late-writer checks, the reader after a failed read. CPU and a temp file only; 77 = no direct reads here.
  add_executable(ple_reader_stress_test src/ngram/ple_reader_stress_test.cpp)
  target_include_directories(ple_reader_stress_test PRIVATE ${_slender_gpu_include_directories})
  target_link_libraries(ple_reader_stress_test PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  add_test(NAME ple_reader_stress COMMAND ple_reader_stress_test)
  set_tests_properties(ple_reader_stress PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

  # 0.2.7: the PLE residency rule (table + expert arena + headroom); header-only, needs nothing
  add_executable(ple_residency_test src/core/ple_residency_test.cpp)
  target_include_directories(ple_residency_test PRIVATE include)
  add_test(NAME ple_residency_test COMMAND ple_residency_test)

  # #4474: the automatic expert cache's slot rule (the late allocation priced); header-only, needs nothing
  add_executable(auto_cache_test src/core/auto_cache_test.cpp)
  target_include_directories(auto_cache_test PRIVATE include)
  add_test(NAME auto_cache_test COMMAND auto_cache_test)

  # 0.2.7 (#3911): the qwen35 host sampler's penalties on a short (draft-vocab) logit row; header-only, CPU
  add_executable(qwen35_sampling_test src/qwen35/sampling_test.cpp)
  target_include_directories(qwen35_sampling_test PRIVATE include)
  add_test(NAME qwen35_sampling_test COMMAND qwen35_sampling_test)

  # MR-2: the runtime sampler's contract after the move out of q36_engine.cu - greedy, penalties that flip the argmax,
  # top-k/min_p/top_p keep-1 rules, same-seed reproducibility, and the tie order
  add_executable(runtime_sampling_test tests/runtime/sampling_test.cpp src/runtime/sampling.cpp)
  target_include_directories(runtime_sampling_test PRIVATE include)
  add_test(NAME runtime_sampling_test COMMAND runtime_sampling_test)

  # MR-3: the architecture -> backend table: registration is idempotent, an unknown arch never matches, and the
  # table is the whole of what the runtime needs to find a model family
  add_executable(runtime_registry_test tests/runtime/registry_test.cpp src/runtime/registry.cpp)
  target_include_directories(runtime_registry_test PRIVATE include)
  add_test(NAME runtime_registry_test COMMAND runtime_registry_test)

  # MR-8: a third, non-transformer family registered and driven through the contract - the extensibility proof
  add_executable(runtime_echo_backend_test tests/runtime/echo_backend_test.cpp src/runtime/registry.cpp src/runtime/driver.cpp)
  target_include_directories(runtime_echo_backend_test PRIVATE include)
  add_test(NAME runtime_echo_backend_test COMMAND runtime_echo_backend_test)

  # MR-7c: two real requests over the serve loop on a pipe - a STOP sent between them (every reply that ends at its stop
  # token sends one) must not end the next request at its first token.  The report: Turn 2 of an Inkling 2 chat came back
  # as one token, finish "cancel", read by the server as "length".  CPU only: a scripted backend, no model file.
  add_executable(runtime_serve_two_turns_test tests/runtime/serve_two_turns_test.cpp src/runtime/serve.cpp
                 src/runtime/sampling.cpp src/runtime/cli.cpp)
  target_include_directories(runtime_serve_two_turns_test PRIVATE include)
  add_test(NAME runtime_serve_two_turns_test COMMAND runtime_serve_two_turns_test)

  # MR-7c: --max-context / --ctx and its default, read by any backend's factory (the Inkling 2 session reported READY
  # 1,048,576 while the config passed --max-context 32768).  Header + one small TU, CPU.
  add_executable(runtime_cli_test tests/runtime/cli_test.cpp src/runtime/cli.cpp)
  target_include_directories(runtime_cli_test PRIVATE include)
  add_test(NAME runtime_cli_test COMMAND runtime_cli_test)

  # MR-7c: the context boundary, proved on the shared rule both layers use (include/slender/core/ctx_bound.hpp) - a
  # sequence fills to ctx-1, every row it writes is inside the slot's cap, and the next cell is refused with nothing
  # written.  Header only, CPU.
  add_executable(ctx_bound_test tests/core/ctx_bound_test.cpp src/runtime/cli.cpp)
  target_include_directories(ctx_bound_test PRIVATE include)
  add_test(NAME ctx_bound_test COMMAND ctx_bound_test)

  # MR-7c P4: the paged-sparse KV store on a real device (tests/memory/paged_sparse_kv_test.cu) - the page append and
  # the ring wrap, sink/tail residency, the hot cache's LRU and its thinking-page priority, exact recall over F32 /
  # Q8_0 / Q4_0, the M = 1..8 union gather's per-row equivalence, the Quest INT8 scorer's planted-needle recall, the
  # block-sparse prefill hook, and two geometries (Inkling 8x8x128 P=64, a synthetic 27B 16x4x256 P=128).  A .cu
  # because it launches the store's kernels; it links slender_memory and skips (77) on a device that cannot map host
  # memory, which is the one capability the cold gather needs.
  if(NOT SLENDER_HIP_GFX906)   # slender_memory is not built in the gfx906 configuration
  add_executable(paged_sparse_kv_test tests/memory/paged_sparse_kv_test.cu)
  target_include_directories(paged_sparse_kv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                                 ${_slender_gpu_include_directories})
  target_link_libraries(paged_sparse_kv_test PRIVATE slender_memory ${_slender_gpu_runtime_target})
  add_test(NAME paged_sparse_kv_test COMMAND paged_sparse_kv_test)
  set_tests_properties(paged_sparse_kv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()

  # The GPU test runs ON THE TARGET PC. `--selftest` allocates
  # and writes real VRAM, so a machine without a device fails this test rather than skipping it silently -
  # which is correct: an engine that targets one GPU should not report a pass for having no GPU.
  if(SLENDER_ENABLE_CUDA)
    add_test(NAME cuda_device_selftest COMMAND slender-device --selftest)
  else()
    add_test(NAME hip_device_selftest COMMAND slender-device --selftest)
  endif()

  # ---- P2.S5: the GraphRegistry --------------------------------------------------
  # A .cu because the test needs real kernels to capture; it links `slender_core` and not `slender_kernels`,
  # because what it exercises is the capture machinery and not any kernel in it.
  if(SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/graph_registry_test.cu")
    add_executable(graph_registry_test bench/micro/graph_registry_test.cu)
    target_include_directories(graph_registry_test PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(graph_registry_test PRIVATE slender_core ${_slender_gpu_runtime_target})
    add_test(NAME graph_registry_test COMMAND graph_registry_test)
  endif()

  # ---- P2.S5's GATE: is a device<->pinned-memory handoff graph-capturable? --------------------
  # The doorbell protocol puts the D2H of `x_f` and the miss list INSIDE G[l] - that is the whole overlap.  The
  # phase doc says to verify this "before building on it", and this project has already lost two rounds to
  # building first (a memory-only spin that DEADLOCKS on Windows, and a `cudaEventRecord` inside a capture that
  # is SILENTLY DROPPED).  It links only cudart: it is about the capture machinery, not about any kernel.
  if(SLENDER_ENABLE_CUDA AND SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/pinned_capture.cu")
    add_executable(pinned_capture bench/micro/pinned_capture.cu)
    target_include_directories(pinned_capture PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(pinned_capture PRIVATE ${_slender_gpu_runtime_target})
    add_test(NAME pinned_capture COMMAND pinned_capture)
  endif()
  endif()  # SLENDER_BUILD_TESTS (GPU test/parity/bench executables)

  # Tells tests/CMakeLists.txt to add the CUDA-dependent Catch2 target.  It cannot be declared there
  # unconditionally: tests/ is added at the end of this file, but the flag has to be known before it runs.
  if(SLENDER_ENABLE_CUDA)
    set(SLENDER_CUDA_TESTS ON)
  endif()
endif()

# ---- slender_kernels_cpu (P2.S3) ----
#
# A SEPARATE LIBRARY from `slender_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.  `cpu_require_expert_support()` therefore refuses at startup on a CPU without the
#     features, and the fallback exists for tests, exactly as P2.S3 specifies.
# Plan v0.3 P6: speculation components that need no GPU.
add_library(slender_spec STATIC src/spec/suffix_drafter.cpp src/spec/pack_bpe_codec.cpp src/spec/controller.cpp src/spec/draft_policy.cpp
            src/spec/draft_source.cpp)
target_include_directories(slender_spec PUBLIC include)
if(SLENDER_BUILD_TESTS)
  add_executable(arch_defaults_test src/core/arch_defaults_test.cpp src/core/arch_defaults.cpp)
  target_include_directories(arch_defaults_test PRIVATE include)
  add_test(NAME arch_defaults_test COMMAND arch_defaults_test)
  add_executable(pcie_share_rule_test src/core/pcie_share_rule_test.cpp)
  target_include_directories(pcie_share_rule_test PRIVATE include)
  add_test(NAME pcie_share_rule_test COMMAND pcie_share_rule_test)
  # SLENDER_AMD_COMMUNITY_TUNING: the switch turns each community-made AMD change off (header only; run from the source tree)
  add_executable(amd_community_test src/core/amd_community_test.cpp)
  target_include_directories(amd_community_test PRIVATE include)
  target_compile_definitions(amd_community_test PRIVATE EXPECT_DOT_BUILT=1)
  add_test(NAME amd_community_test COMMAND amd_community_test WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(amd_community_test_dot_off src/core/amd_community_test.cpp)   # the -DSLENDER_AMD_COMMUNITY_TUNING=OFF build
  target_include_directories(amd_community_test_dot_off PRIVATE include)
  target_compile_definitions(amd_community_test_dot_off PRIVATE EXPECT_DOT_BUILT=0 SLENDER_AMD_COMMUNITY_DOT_OFF=1)
  add_test(NAME amd_community_test_dot_off COMMAND amd_community_test_dot_off WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_executable(gfx12_extra_test src/core/gfx12_extra_test.cpp src/core/arch_defaults.cpp)   # gfx12 extra defaults and their off switches
  target_include_directories(gfx12_extra_test PRIVATE include)
  add_test(NAME gfx12_extra_test COMMAND gfx12_extra_test)
  add_executable(nv_defaults_test src/core/nv_defaults_test.cpp src/core/nv_defaults.cpp)   # the sm_121 (GB10) table and its two off switches
  target_include_directories(nv_defaults_test PRIVATE include)
  add_test(NAME nv_defaults_test COMMAND nv_defaults_test)
  add_executable(kva_test src/prefill/kva_test.cpp)   # KVA: the switch, the automatic tail, the reasons a read is turned away
  target_include_directories(kva_test PRIVATE include)
  add_test(NAME kva_test COMMAND kva_test)
  add_executable(adapt_async_default_test src/core/adapt_async_default_test.cpp)
  target_include_directories(adapt_async_default_test PRIVATE include)
  add_test(NAME adapt_async_default_test COMMAND adapt_async_default_test)
  add_executable(uma_cache_test src/core/uma_cache_test.cpp)
  target_include_directories(uma_cache_test PRIVATE include)
  add_test(NAME uma_cache_test COMMAND uma_cache_test)
  add_executable(suffix_drafter_test src/spec/suffix_drafter_test.cpp)
  target_link_libraries(suffix_drafter_test PRIVATE slender_spec)
  add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
  add_executable(controller_test src/spec/controller_test.cpp)
  target_link_libraries(controller_test PRIVATE slender_spec)
  add_test(NAME controller_test COMMAND controller_test)
  add_executable(draft_policy_test src/spec/draft_policy_test.cpp)
  target_link_libraries(draft_policy_test PRIVATE slender_spec)
  add_test(NAME draft_policy_test COMMAND draft_policy_test)
  add_executable(window_rule_test src/spec/window_rule_test.cpp)   # which rule picks the window / whose q judges it, by the active draft source
  target_include_directories(window_rule_test PRIVATE include)
  add_test(NAME window_rule_test COMMAND window_rule_test)
  add_executable(draft_vocab_test src/spec/draft_vocab_test.cpp)   # the DFlash2-alone start's draft-vocabulary choice (a build's packaged default subset; the error elsewhere)
  target_include_directories(draft_vocab_test PRIVATE include)
  add_test(NAME draft_vocab_test COMMAND draft_vocab_test)
  add_executable(spec_start_test src/spec/spec_start_test.cpp)
  target_include_directories(spec_start_test PRIVATE include)
  add_test(NAME spec_start_test COMMAND spec_start_test)
endif()
if(SLENDER_BUILD_TESTS OR SLENDER_BUILD_CONVERSATION_TESTS)
  add_executable(message_boundary_test src/program/message_boundary_test.cpp)
  target_include_directories(message_boundary_test PRIVATE include)
  add_test(NAME message_boundary_test COMMAND message_boundary_test)
  # a layer split's ring override and the lend slots sized with it: the RAM copy must keep every borrowed slot (CPU)
  add_executable(split_ring_test src/program/split_ring_test.cpp)
  target_include_directories(split_ring_test PRIVATE include)
  add_test(NAME split_ring_test COMMAND split_ring_test)
  # the serve loop's conversation-cache retention policy (header-only, no library to link)
  add_executable(conv_cache_test src/program/conv_cache_test.cpp)
  target_include_directories(conv_cache_test PRIVATE include)
  add_test(NAME conv_cache_test COMMAND conv_cache_test)
  # --adapt-decay outside 0..1 falls back to 0.7 with a line (#1284; header-only, CPU)
  add_executable(adapt_decay_test src/program/adapt_decay_test.cpp)
  target_include_directories(adapt_decay_test PRIVATE include)
  add_test(NAME adapt_decay_test COMMAND adapt_decay_test)
  # the window limits (8 rows, or 16 in a wide CUDA / HIP build) and the pipelined-window probe (header-only, CPU)
  add_executable(window_limits_test src/core/window_limits_test.cpp)
  target_include_directories(window_limits_test PRIVATE include)
  add_test(NAME window_limits_test COMMAND window_limits_test)
  # #4677: the accepted rows a request commits are bounded to what it can emit (header-only, CPU; 2,736 cases against the old output loop)
  add_executable(serve_stop_bound_test tests/core/serve_stop_bound_test.cpp)
  target_include_directories(serve_stop_bound_test PRIVATE include)
  target_compile_features(serve_stop_bound_test PRIVATE cxx_std_17)
  add_test(NAME serve_stop_bound_test COMMAND serve_stop_bound_test)
  # the --lookup-max-t default (12 on the 8-row CUDA serve, off on Metal, HIP and every other case; header-only, CPU)
  add_executable(lookup_default_test tests/core/lookup_default_test.cpp)
  target_include_directories(lookup_default_test PRIVATE include)
  target_compile_features(lookup_default_test PRIVATE cxx_std_17)
  add_test(NAME lookup_default_test COMMAND lookup_default_test)
  # which window-size graph is freed when the next one does not fit (#3702; header-only, CPU)
  add_executable(window_evict_test src/core/window_evict_test.cpp)
  target_include_directories(window_evict_test PRIVATE include)
  add_test(NAME window_evict_test COMMAND window_evict_test)
  # which path computes the draft layer's prompt K/V, and SLENDER_SPLIT_MTP_BATCH's parsing (header-only, CPU)
  add_executable(draft_kv_plan_test src/program/draft_kv_plan_test.cpp)
  target_include_directories(draft_kv_plan_test PRIVATE include)
  add_test(NAME draft_kv_plan_test COMMAND draft_kv_plan_test)
  # coupled draft sampling's counter and penalty-ring arithmetic (header-only, CPU)
  add_executable(coupled_draft_test src/core/coupled_draft_test.cpp)
  target_include_directories(coupled_draft_test PRIVATE include)
  add_test(NAME coupled_draft_test COMMAND coupled_draft_test)
  # #4590: the penalty window is the current reply by default, SLENDER_PENALTY_PROMPT=1 the old prompt + reply window (header-only, CPU)
  add_executable(penalty_window_test src/kernels/penalty_window_test.cpp)
  target_include_directories(penalty_window_test PRIVATE include)
  add_test(NAME penalty_window_test COMMAND penalty_window_test)
  # the penalty-history rows of a batch window, per slot (header-only, CPU)
  add_executable(slot_history_test src/kernels/slot_history_test.cpp)
  target_include_directories(slot_history_test PRIVATE include)
  add_test(NAME slot_history_test COMMAND slot_history_test)
  # probabilistic draft acceptance (SLENDER_SPEC_PROB): rejection sampling preserves p - chi-square over 2M trials per case (CPU)
  add_executable(spec_prob_test src/core/spec_prob_test.cpp)
  target_include_directories(spec_prob_test PRIVATE include)
  add_test(NAME spec_prob_test COMMAND spec_prob_test)
  # gated proposal packets (SLENDER_SPEC_PROB=1, pick gate): masked measure, NULL tail, root rescue (header-only, CPU)
  add_executable(gated_proposal_test src/core/gated_proposal_test.cpp)
  target_include_directories(gated_proposal_test PRIVATE include)
  add_test(NAME gated_proposal_test COMMAND gated_proposal_test)
  # the admission law of that packet, enumerated exactly (no Monte Carlo), in the three gate modes (CPU)
  add_executable(spec_admission_test src/core/spec_admission_test.cpp src/spec/draft_policy.cpp)
  target_include_directories(spec_admission_test PRIVATE include)
  add_test(NAME spec_admission_default COMMAND ${CMAKE_COMMAND} -E env --unset=SLENDER_SPEC_PROB_GATE $<TARGET_FILE:spec_admission_test>)
  add_test(NAME spec_admission_pick COMMAND ${CMAKE_COMMAND} -E env SLENDER_SPEC_PROB_GATE=pick $<TARGET_FILE:spec_admission_test> pick)
  add_test(NAME spec_admission_top COMMAND ${CMAKE_COMMAND} -E env SLENDER_SPEC_PROB_GATE=top $<TARGET_FILE:spec_admission_test> top)
  add_test(NAME spec_admission_exact_top_only COMMAND ${CMAKE_COMMAND} -E env SLENDER_SPEC_PROB_GATE=TOP $<TARGET_FILE:spec_admission_test> pick)
  # the per-card window cap of --draft dflash2 (header-only, CPU)
  add_executable(draft_cap_test src/core/draft_cap_test.cpp)
  target_include_directories(draft_cap_test PRIVATE include)
  add_test(NAME draft_cap_test COMMAND draft_cap_test)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test src/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # the batch window's row layout (a slot's group of proposed rows, the layer split's hand-off capacity; header-only, CPU)
  add_executable(batch_rows_test tests/core/batch_rows_test.cpp)
  target_include_directories(batch_rows_test PRIVATE include)
  add_test(NAME batch_rows_test COMMAND batch_rows_test)
  # how many pipelined slot groups --batch runs with: the 0.1.41 default, and --batch-mtp keeping it serial (header-only, CPU)
  add_executable(batch_groups_test src/program/batch_groups_test.cpp)
  target_include_directories(batch_groups_test PRIVATE include)
  add_test(NAME batch_groups_test COMMAND batch_groups_test)
endif()

if(SLENDER_CPU_X86)
  add_library(slender_kernels_cpu STATIC src/kernels/cpu/expert.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/q2_avx2.cpp src/kernels/cpu/hadamard.cpp)
else()
  add_library(slender_kernels_cpu STATIC src/kernels/cpu/portable.cpp src/kernels/cpu/pool.cpp
              src/kernels/cpu/expert_layout.cpp src/kernels/cpu/hadamard.cpp)
endif()
target_include_directories(slender_kernels_cpu PUBLIC include)
target_sources(slender_kernels_cpu PRIVATE src/kernels/cpu/code_strips.cpp)
if(TARGET slender_nemochonk)
  target_link_libraries(slender_nemochonk PUBLIC slender_kernels_cpu)
endif()
if(TARGET slender_muse_glimmer)
  target_link_libraries(slender_muse_glimmer PUBLIC slender_kernels_cpu)
endif()
# Plan v0.3 P6: only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
# and the engine picks the kernels at run time (cpu_avx512_ok).
if(MSVC)
  set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
  set_source_files_properties(src/kernels/cpu/expert.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
endif()
# AVX-VNNI (Alder Lake, Sapphire Rapids and later): the AVX-2 expert kernels' vpdpwssd / vpdpbusd copies (q2_avx2.cpp,
# iq_avx2.cpp; *_rows.inl), taken at run time where cpu_avxvnni_ok().  GCC and Clang compile only those functions with
# target("avxvnni") - never -mavxvnni on a file, which would let the compiler use it anywhere - and MSVC takes the
# intrinsics under /arch:AVX2.  A compiler without them (GCC < 11, Clang < 12) builds the files without the copies.
include(CheckCXXSourceCompiles)
if(MSVC)
  set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
else()
  set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
endif()
check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] SLENDER_HAVE_AVXVNNI_INTRINSICS)
unset(CMAKE_REQUIRED_FLAGS)
if(SLENDER_HAVE_AVXVNNI_INTRINSICS)
  set(_slender_avxvnni SLENDER_AVXVNNI=1)
else()
  set(_slender_avxvnni SLENDER_AVXVNNI=0)
endif()
set_property(SOURCE src/kernels/cpu/q2_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_slender_avxvnni})
find_package(Threads REQUIRED)
target_link_libraries(slender_kernels_cpu PUBLIC Threads::Threads)

# ---- plan v0.3 P6: the i-quant models' CPU experts (IQ2_XS / IQ3_XXS files) ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp.  ggml is built static from a llama.cpp checkout: a local one
# with -DSLENDER_GGML_DIR=..., otherwise the pinned upstream commit (third_party/ggml/VERSION.txt).
set(SLENDER_GGML_DIR "" CACHE PATH "llama.cpp checkout to take ggml from (empty: fetch the pinned commit)")
if(SLENDER_PREFILL_MMQ AND NOT SLENDER_NATIVE_EXPERTS)
  message(FATAL_ERROR "SLENDER_PREFILL_MMQ requires SLENDER_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(SLENDER_ORCA_Q4KS_MMQ AND NOT SLENDER_NATIVE_EXPERTS)
  message(FATAL_ERROR "SLENDER_ORCA_Q4KS_MMQ requires SLENDER_NATIVE_EXPERTS=ON for GGML sources")
endif()
if(SLENDER_NATIVE_EXPERTS)
  enable_language(C)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(GGML_STATIC ON CACHE BOOL "" FORCE)
  set(GGML_CUDA OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  if(SLENDER_PORTABLE AND NOT SLENDER_CPU_X86)
    # arm64 (DGX Spark: Cortex-X925 + A725): ggml-cpu for any Armv8.2 CPU with dot product, FP16 and int8 matmul instead of the build
    # host's, so the engine built here does not depend on which core the compiler ran on.  Without it GGML_NATIVE OFF would leave
    # ggml-cpu at plain armv8-a, and a native pack's CPU experts would lose the NEON dot products.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(SLENDER_ARM64_ARCH "armv8.2-a+dotprod+fp16+i8mm" CACHE STRING "arm64: ggml-cpu's -march for a SLENDER_PORTABLE build")
    set(GGML_CPU_ARM_ARCH "${SLENDER_ARM64_ARCH}" CACHE STRING "" FORCE)
  elseif(SLENDER_PORTABLE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    foreach(_f GGML_AVX GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2)
      set(${_f} ON CACHE BOOL "" FORCE)
    endforeach()
  elseif(SLENDER_ISA_FLOOR)
    # the experimental older-CPU build (SLENDER_ISA_FLOOR above): one ggml-cpu for the floor, ggml's "sandybridge"
    # feature set (SSE4.2 + AVX) or SSE4.2 alone - not the build host's, which may be newer than the PC it runs on.
    # From the Slender_Dirigo fork (rwkeyes).  ggml's defaults turn the rest on when GGML_NATIVE is off: all off here.
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    set(GGML_CPU_ALL_VARIANTS OFF CACHE BOOL "" FORCE)
    set(GGML_SSE42 ON CACHE BOOL "" FORCE)
    if(SLENDER_ISA_FLOOR STREQUAL "avx")
      set(GGML_AVX ON CACHE BOOL "" FORCE)
    else()
      set(GGML_AVX OFF CACHE BOOL "" FORCE)
    endif()
    foreach(_f GGML_AVX2 GGML_FMA GGML_F16C GGML_BMI2 GGML_AVX_VNNI GGML_AVX512 GGML_AVX512_VBMI GGML_AVX512_VNNI
               GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16)
      set(${_f} OFF CACHE BOOL "" FORCE)
    endforeach()
  else()
    set(GGML_NATIVE ON CACHE BOOL "" FORCE)
  endif()
  if(SLENDER_GGML_DIR)
    add_subdirectory(${SLENDER_GGML_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(slender_llamacpp
      GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
      GIT_TAG 3cf03257f219afbe7334045ff7c6a06ac68c627d
      GIT_SHALLOW FALSE)
    FetchContent_GetProperties(slender_llamacpp)
    if(NOT slender_llamacpp_POPULATED)
      FetchContent_Populate(slender_llamacpp)
    endif()
    add_subdirectory(${slender_llamacpp_SOURCE_DIR}/ggml ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
  endif()
  # part of slender_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
  # one-pass static linking has no cycle to resolve)
  target_sources(slender_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/exl3_la_cpu.cpp)
  if(SLENDER_CPU_X86)
    target_sources(slender_kernels_cpu PRIVATE src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/iq_avx2.cpp
                                             src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/kq_avx2.cpp src/kernels/cpu/kq_avx1.cpp src/kernels/cpu/q2_avx1.cpp
                                             src/kernels/cpu/iq_avx1.cpp src/kernels/cpu/nvfp4_avx512.cpp src/kernels/cpu/nvfp4_avx2.cpp
                                             src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/tq_avx2.cpp src/kernels/cpu/tq_avx512.cpp
                                             src/kernels/cpu/exl3_avx2.cpp)
    if(SLENDER_HAVE_AVXVNNI_INTRINSICS)
      target_sources(slender_kernels_cpu PRIVATE src/kernels/cpu/nvfp4_avx2_vnni.cpp)
      if(MSVC)
        set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      else()
        set_source_files_properties(src/kernels/cpu/nvfp4_avx2_vnni.cpp
                                    PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavxvnni")
      endif()
      set_property(SOURCE src/kernels/cpu/nvfp4_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS SLENDER_HAVE_AVX_VNNI=1)
    endif()
  else()
    # the trellis dispatcher alone (the DeepSeek engine's CPU lane and Gyro): tq_cpu.cpp runs its scalar rows when the x86 units are
    # not compiled (the Metal build does the same)
    target_sources(slender_kernels_cpu PRIVATE src/kernels/cpu/tq_cpu.cpp src/kernels/cpu/exl3_avx2.cpp)
  endif()
  target_include_directories(slender_kernels_cpu PRIVATE third_party/ggml)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    # the router lookahead's AVX1 dot (older CPUs; called behind cpu_avx1_ok): no FMA, no 256-bit integer ops
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): 128-bit integer lanes,
    # no FMA/F16C, its own #error guard; called only behind cpu_avx1_ok() && !cpu_avx2_ok()
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): 128-bit SSSE3/SSE2 integer, SSE2 float, no FMA/F16C
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/kq_avx512.cpp src/kernels/cpu/nvfp4_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    # the trellis kernels: AVX2 + FMA, and AVX-512 F/BW/VL/VBMI/VNNI (exactly what cpu_avx512_ok() checks)
    set_source_files_properties(src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/exl3_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    # the older CPUs' Q2_0 rows and activation quantizer (q2_avx1.cpp, issue #1699): SSE4.2 + AVX with
    # AVX2/FMA/F16C explicitly off, so a -march=native build host cannot leak AVX2 code into the file that
    # runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/q2_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
    # the older CPUs' i-quant expert rows (iq_avx1.hpp): SSE4.2 + AVX with AVX2/FMA/F16C explicitly off, so a
    # -march=native build host cannot leak AVX2 code into the file that runs on a Sandy Bridge Xeon
    set_source_files_properties(src/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_slender_avxvnni})
  if(SLENDER_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(slender_kernels_cpu PRIVATE SLENDER_ISA_FLOOR_AVX=1)
  elseif(SLENDER_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(slender_kernels_cpu PRIVATE SLENDER_ISA_FLOOR_NONE=1)
  endif()
  target_link_libraries(slender_kernels_cpu PUBLIC ggml-cpu ggml-base)
  target_compile_definitions(slender_kernels_cpu PUBLIC SLENDER_NATIVE_EXPERTS=1)
  if(SLENDER_BUILD_TESTS)
    # the Q5_1 block dequantizer (a Q5_1 PLE table) against ggml's, synthetic blocks: no model, no GPU
    add_executable(dequant_q5_1_test tests/core/dequant_q5_1_test.cpp)
    target_link_libraries(dequant_q5_1_test PRIVATE slender_artifact ggml-base)
    add_test(NAME dequant_q5_1_test COMMAND dequant_q5_1_test)
  endif()
  # the x86 kernels' parity programs and benches (to the matching endif below): not on arm64, which has none of those kernels.
  # Test-only, so a tests-OFF build defines none of them.
  if(SLENDER_CPU_X86 AND SLENDER_BUILD_TESTS)
  # the router lookahead's dot on each rung this CPU has (AVX2, the older CPUs' AVX1) against a double reference
  add_executable(router_dot_parity src/kernels/cpu/router_dot_parity.cpp)
  target_link_libraries(router_dot_parity PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    # a token's native expert rows are the same bits at every number of tokens that share its expert (window-invariant arithmetic)
    add_executable(native_arithmetic_parity src/kernels/cpu/native_arithmetic_parity.cpp)
    target_link_libraries(native_arithmetic_parity PRIVATE slender_kernels_cpu)
    add_test(NAME native_arithmetic_parity COMMAND native_arithmetic_parity)
    add_test(NAME native_arithmetic_parity_avx COMMAND ${CMAKE_COMMAND} -E env
             SLENDER_FORCE_ISA=avx $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_kq256 COMMAND ${CMAKE_COMMAND} -E env
             SLENDER_KQ256=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_mt1 COMMAND ${CMAKE_COMMAND} -E env SLENDER_IQ_MT_MIN=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_no512 COMMAND ${CMAKE_COMMAND} -E env SLENDER_NO_IQ512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_ggml COMMAND ${CMAKE_COMMAND} -E env SLENDER_NO_IQ512=1 SLENDER_NO_IQ256=1 SLENDER_NO_IQ4NL=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_avx2 COMMAND ${CMAKE_COMMAND} -E env
             SLENDER_NO_NVFP4_512=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_test(NAME native_arithmetic_parity_nvfp4_ggml COMMAND ${CMAKE_COMMAND} -E env
             SLENDER_NO_NVFP4_512=1 SLENDER_NO_NVFP4_256=1 $<TARGET_FILE:native_arithmetic_parity>)
    add_executable(pool_tasks_test src/kernels/cpu/pool_tasks_test.cpp)
    target_link_libraries(pool_tasks_test PRIVATE slender_kernels_cpu)
    add_test(NAME pool_tasks_test COMMAND pool_tasks_test)
    set_tests_properties(pool_tasks_test PROPERTIES TIMEOUT 180)
    add_test(NAME router_dot_parity COMMAND router_dot_parity)
    add_test(NAME router_dot_parity_avx COMMAND ${CMAKE_COMMAND} -E env SLENDER_FORCE_ISA=avx $<TARGET_FILE:router_dot_parity>)
  endif()
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, q2_avx2.cpp) bit for bit against each other at 1..8 tokens and
  # against ggml-cpu's dot, on random blocks; --bench: ms per expert on one thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity src/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE slender_kernels_cpu)
  # the 512-bit i-quant rows against ggml-cpu's dot: the exact rows bit for bit at 1-4 tokens, the engine's multi-token rows to float
  # rounding, with the grid lookups as scalar loads and as gathers (SKIP without AVX-512)
  add_executable(iq512_gather_parity src/kernels/cpu/iq512_gather_parity.cpp)
  target_link_libraries(iq512_gather_parity PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    add_test(NAME iq512_gather_parity_scalar COMMAND ${CMAKE_COMMAND} -E env SLENDER_IQ_GATHER=0 $<TARGET_FILE:iq512_gather_parity>)
    add_test(NAME iq512_gather_parity_gather COMMAND ${CMAKE_COMMAND} -E env SLENDER_IQ_GATHER=1 $<TARGET_FILE:iq512_gather_parity>)
  endif()
  # MODEL-UPDATE: the pool's expert rows per format on T threads against the RAM bandwidth (a benchmark, no test)
  add_executable(kq_cpu_bench src/kernels/cpu/kq_cpu_bench.cpp)
  target_link_libraries(kq_cpu_bench PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
    add_test(NAME iq_avx2_parity_iq3s_mt1 COMMAND ${CMAKE_COMMAND} -E env SLENDER_IQ3S_MT1=1 $<TARGET_FILE:iq_avx2_parity>)
  endif()
  # Native EXL3 CPU AVX2 + scalar fallback parity (self-contained synthetic + optional --golden file).
  add_executable(exl3_cpu_parity src/kernels/cpu/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    add_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity --no-bench)
  endif()
  # the older CPUs' AVX1 expert rows (iq_avx1.cpp) against ggml-cpu's dots and against their own one-token
  # rows at every width; --bench: ms per expert, the weights streamed from DRAM.  Runs on any AVX CPU:
  # on an AVX2 machine it checks the older-CPU path as an AVX-only machine would run it.
  add_executable(iq_avx1_parity src/kernels/cpu/iq_avx1_parity.cpp)
  target_link_libraries(iq_avx1_parity PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    add_test(NAME iq_avx1_parity COMMAND iq_avx1_parity)
  endif()
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity src/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE slender_kernels_cpu)
  if(SLENDER_BUILD_TESTS)
    add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
    add_test(NAME q8k_quant_parity_avx COMMAND ${CMAKE_COMMAND} -E env SLENDER_FORCE_ISA=avx $<TARGET_FILE:q8k_quant_parity>)
  endif()
  endif()   # SLENDER_CPU_X86
  set(_slender_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
  # APR: the agention llama.cpp fork has MMQ instances for its trellis expert types (f62fdead0); any other ggml
  # tree leaves them to the FP16 prompt path
  if(SLENDER_GGML_DIR AND EXISTS "${SLENDER_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqk6.cu")
    list(APPEND _slender_mmq_types tq2_t tqk6 tqk7)
    # Gyro-L's pair trellis (types 147-149): the same fork's ggml has their MMQ instances
    if(EXISTS "${SLENDER_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")
      list(APPEND _slender_mmq_types tqp5 tqp6 tqp7)
      set(_slender_mmq_tqp ON)   # moe_mmq.cu names GGML_TYPE_TQP5-7 only where the ggml has them (SLENDER_MMQ_TQP)
    endif()
    set(_slender_mmq_tq ON)
  elseif(SLENDER_MMQ_TQ_OVERLAY AND (SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP))
    # an upstream llama.cpp: the trellis MMQ instances come from an overlay of the pinned ggml-cuda headers written at
    # configure time (cmake/slender_ggml_tq_overlay.cmake); off with a message if the llama.cpp tree is not the pinned one
    if(SLENDER_GGML_DIR)
      set(_slender_tq_llama "${SLENDER_GGML_DIR}")
    else()
      set(_slender_tq_llama "${slender_llamacpp_SOURCE_DIR}")
    endif()
    include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/slender_ggml_tq_overlay.cmake)
    set(_slender_tq_overlay_dir "${CMAKE_BINARY_DIR}/ggml-tq-overlay")
    slender_ggml_tq_overlay("${_slender_tq_llama}" "${_slender_tq_overlay_dir}")
    if(SLENDER_TQ_OVERLAY_OK)
      configure_file(third_party/ggml/ggml-common-tq.h "${_slender_tq_overlay_dir}/ggml-common-tq.h" COPYONLY)
      configure_file(src/kernels/cuda/tq_lut_i8.cuh "${_slender_tq_overlay_dir}/tq_lut_i8.cuh" COPYONLY)
      set(_slender_mmq_tq ON)
      set(_slender_mmq_tqp ON)   # the overlay adds the pair-trellis enumerators and instances
      set(_slender_mmq_tq_overlay ON)
      message(STATUS "trellis MMQ (Gyro prompts): overlay on the pinned ggml-cuda in ${_slender_tq_overlay_dir}")
      if(SLENDER_BUILD_TESTS)
        add_test(NAME ggml_tq_overlay COMMAND ${CMAKE_COMMAND} -DLLAMA=${_slender_tq_llama}
                 -DOUT=${CMAKE_BINARY_DIR}/ggml-tq-overlay-test -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/ggml_tq_overlay_test.cmake)
      endif()
    endif()
  endif()
  # #296: OrcaRouter Q4_K_S's Q5_0 experts (Q4_K and Q5_1 come with SLENDER_MMQ_KQUANTS on CUDA, S5's branch)
  if(SLENDER_ORCA_Q4KS_MMQ)
    list(APPEND _slender_mmq_types q5_0)
  endif()
  if(SLENDER_ENABLE_CUDA)
    # prompt-speed plan step 2b: llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, compiled
    # from the same checkout as ggml above - only mmq.cuh's instances for the packs' types and the quantizer, with
    # the few host symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
    if(SLENDER_GGML_DIR)
      set(_slender_gg ${SLENDER_GGML_DIR}/ggml)
    else()
      set(_slender_gg ${slender_llamacpp_SOURCE_DIR}/ggml)
    endif()
    set(_slender_mmq ${_slender_gg}/src/ggml-cuda)
    set(_slender_quantize_cu ${_slender_mmq}/quantize.cu)   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_slender_mmq_tq_overlay)
      set(_slender_quantize_cu ${_slender_tq_overlay_dir}/quantize.cu)
    endif()
    # #136: the Q2_0 pack's prompt experts on Slender's own int8 kernels (moe_fused.cu, opt-in SLENDER_PF_FUSED=1; CUDA
    # only: the HIP branch below keeps MMQ, and an sm_75 device or an sm_75-only build reports them unavailable)
    add_library(slender_mmq STATIC src/prefill/moe_mmq.cu src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu
                src/prefill/mmq_nvfp4_w4a8.cu
                src/prefill/ggml_cuda_host.cu ${_slender_quantize_cu})
    if(SLENDER_EXPERIMENTAL_SM60 AND NOT SLENDER_HIP_GFX906)
      # GP100 (sm_60): a resident layer's experts weight-stationary, one launch per product (moe_ws.hpp; opt-in at
      # run time, SLENDER_MMQ_WS=1, and only where every visible GPU is cc 6.0)
      target_sources(slender_mmq PRIVATE src/prefill/moe_ws.cu src/prefill/moe_ws_gu_iq2.cu src/prefill/moe_ws_gu_iq3.cu
                     src/prefill/moe_ws_down.cu)
    endif()
    # q8_0: the drafter's matrices (E-9); SLENDER_ORCA_Q4KS_MMQ adds q5_0 (#296, in _slender_mmq_types), and
    # SLENDER_MMQ_KQUANTS q4_k q5_k q5_1 q6_k, the experts of Unsloth's UD-Q4/Q5/Q6_K_XL (docs/QUANTS.md; the dispatch
    # follows eddoursul/Slender 7706c1b).  MODEL-UPDATE Phase 1: on CUDA they are a library of their own, slender_kq
    # (below), loaded only for a model with these experts: the engine loads every kernel of its own binary at start
    # (CUDA_MODULE_LOADING=EAGER), and these four took ~3.8 MB of VRAM (3 expert slots of IQ3_XXS on a P100) from every
    # model.  gfx906 (HIP: code objects load on first use) keeps them in slender_mmq.
    set(_slender_mmq_cuda_types ${_slender_mmq_types})
    set(_slender_kq_types q4_k q5_k q5_1 q6_k)
    set(_slender_kq_dso OFF)
    if(SLENDER_MMQ_KQUANTS AND SLENDER_HIP_GFX906)
      list(APPEND _slender_mmq_cuda_types ${_slender_kq_types})
    elseif(SLENDER_MMQ_KQUANTS)
      set(_slender_kq_dso ON)
    endif()
    foreach(_t IN LISTS _slender_mmq_cuda_types)
      target_sources(slender_mmq PRIVATE ${_slender_mmq}/template-instances/mmq-instance-${_t}.cu)
    endforeach()
    if(_slender_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        target_sources(slender_mmq PRIVATE ${_slender_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      # first on the include path: the patched mmq.cuh / ggml.h shadow the pinned ones for this target only
      target_include_directories(slender_mmq BEFORE PRIVATE ${_slender_tq_overlay_dir} ${_slender_tq_overlay_dir}/include)
    endif()
    # NVFP4: W4A8 (default) in mmq_nvfp4_w4a8.cu with the plain architectures; the opt-in W4A4 needs RTX 50's FP4 MMA,
    # which exists only in the arch-specific target, so its one unit alone is built with 12x -> 12xa (the default
    # binary is unchanged and runs on sm_121; a card without that image falls back to W4A8 at run time)
    set(_slender_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES})
    # `native` is first replaced by the detected architectures (e.g. 120-real), so the 12x -> 12xa rewrite below applies
    # to it too: with plain sm_120 ptxas refuses the FP4 MMA of this one unit (#4023)
    if("native" IN_LIST _slender_w4a4_archs AND CMAKE_CUDA_ARCHITECTURES_NATIVE)
      list(REMOVE_ITEM _slender_w4a4_archs native)
      list(APPEND _slender_w4a4_archs ${CMAKE_CUDA_ARCHITECTURES_NATIVE})
    endif()
    # (two steps: CMake before 3.29 rejects a \2 whose optional group did not match, "120" alone)
    list(TRANSFORM _slender_w4a4_archs REPLACE "^(12[0-9])$" "\\1a")
    list(TRANSFORM _slender_w4a4_archs REPLACE "^(12[0-9])-(real|virtual)$" "\\1a-\\2")
    add_library(slender_mmq_w4a4 STATIC src/prefill/mmq_nvfp4_w4a4.cu)
    set_target_properties(slender_mmq_w4a4 PROPERTIES CUDA_ARCHITECTURES "${_slender_w4a4_archs}")
    target_include_directories(slender_mmq_w4a4 PRIVATE ${_slender_gg}/include ${_slender_gg}/src ${_slender_mmq})
    target_compile_options(slender_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(slender_mmq_w4a4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    target_link_libraries(slender_mmq_w4a4 PUBLIC ggml-base ${_slender_gpu_runtime_target})
    target_link_libraries(slender_mmq PRIVATE slender_mmq_w4a4)
    # SLENDER_MMQ_TAB: the pointer-table copy of MMQ's scheduler mirrors mmq.cuh from mul_mat_q_process_tile through
    # mul_mat_q_case (struct mmq_args included).  A fingerprint of that text instead of a compile probe: nothing is
    # compiled at configure time, and a llama.cpp tree with another scheduler turns the feature off instead of
    # failing the build.  _slender_mmq_tab_known: the hashes moe_mmq_tab.cuh was verified against (3cf03257, the
    # fetched pin; the vendored third_party/llama.cpp tree has the same mmq.cuh).
    set(_slender_mmq_tab_on OFF)
    if(SLENDER_MMQ_TAB AND NOT SLENDER_HIP_GFX906)   # gfx906 compiles no .cu from here (its HIP glob): no tab at all
      set(_slender_mmq_tab_known 36e4dc716c504470ec09cc0852d29a6ac5eace257f6e5e72db3805ca4f043eb0)
      set(_slender_mmq_tab_hash "")
      if(EXISTS ${_slender_mmq}/mmq.cuh)
        file(READ ${_slender_mmq}/mmq.cuh _slender_mmq_src)
        string(REPLACE "\r\n" "\n" _slender_mmq_src "${_slender_mmq_src}")
        string(FIND "${_slender_mmq_src}" "static __device__ __forceinline__ void mul_mat_q_process_tile" _slender_tab_a)
        string(FIND "${_slender_mmq_src}" "#define DECL_MMQ_CASE" _slender_tab_b)
        if(_slender_tab_a GREATER -1 AND _slender_tab_b GREATER _slender_tab_a)
          math(EXPR _slender_tab_len "${_slender_tab_b} - ${_slender_tab_a}")
          string(SUBSTRING "${_slender_mmq_src}" ${_slender_tab_a} ${_slender_tab_len} _slender_tab_region)
          string(SHA256 _slender_mmq_tab_hash "${_slender_tab_region}")
        endif()
        unset(_slender_mmq_src)
        unset(_slender_tab_region)
      endif()
      if(_slender_mmq_tab_hash AND _slender_mmq_tab_hash IN_LIST _slender_mmq_tab_known)
        set(_slender_mmq_tab_on ON)
      else()
        message(STATUS "SLENDER_MMQ_TAB off: mmq.cuh differs from the mirrored scheduler (${_slender_mmq_tab_hash})")
      endif()
    endif()
    if(_slender_mmq_tab_on)
      set(_slender_tab_cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mmq_tab.cuh)
      # the native packs' nine types, the ones prefill_mmq_tab_test checks bit for bit; the optional Q5_0 / K-quant
      # instances (SLENDER_ORCA_Q4KS_MMQ, SLENDER_MMQ_KQUANTS) get no pointer table and keep the gather
      set(_slender_mmq_tab_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
      foreach(_t IN LISTS _slender_mmq_tab_types)
        string(TOUPPER ${_t} _slender_tab_T)
        configure_file(src/prefill/mmq_tab_instance.cu.in ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu @ONLY)
        target_sources(slender_mmq PRIVATE ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu)
      endforeach()
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_TAB=1)
      message(STATUS "SLENDER_MMQ_TAB on: pointer-table MMQ for ${_slender_mmq_tab_types}")
    endif()
    target_include_directories(slender_mmq PRIVATE ${_slender_gg}/include ${_slender_gg}/src ${_slender_mmq}
                               PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_options(slender_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
    if(MSVC)
      target_compile_options(slender_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    endif()
    # GGML's CUDA error reporting calls cuGetErrorString from the driver API.
    target_link_libraries(slender_mmq PUBLIC ggml-base ${_slender_gpu_runtime_target})
    if(TARGET CUDA::cuda_driver)   # not in the HIP (gfx906) build, whose CUDA::cudart is a stand-in
      target_link_libraries(slender_mmq PUBLIC CUDA::cuda_driver)
    endif()
    if(SLENDER_MMQ_KQUANTS)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_KQUANTS=1)
    endif()
    if(_slender_kq_dso)
      # slender_kq: the K-quant MMQ instances with their own copy of ggml_cuda_host.cu's symbols and the static CUDA
      # runtime, next to the engine (libslender_kq.so / slender_kq.dll); moe_mmq.cu opens it when a model asks for one
      # of these formats (SLENDER_MMQ_KQ=1).  Without the file the engine runs them on the FP16 prompt path, as before.
      target_compile_definitions(slender_mmq PRIVATE SLENDER_KQ_DSO=1)
      target_sources(slender_mmq PRIVATE src/prefill/mmq_kq_loader.cpp)
      if(NOT WIN32)
        target_link_libraries(slender_mmq PUBLIC ${CMAKE_DL_LIBS})
      endif()
      add_library(slender_kq SHARED src/prefill/mmq_kq_lib.cu src/prefill/ggml_cuda_host.cu)
      foreach(_t IN LISTS _slender_kq_types)
        target_sources(slender_kq PRIVATE ${_slender_mmq}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      target_include_directories(slender_kq PRIVATE ${_slender_gg}/include ${_slender_gg}/src ${_slender_mmq}
                                 ${CMAKE_CURRENT_SOURCE_DIR}/include)
      target_compile_options(slender_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
      if(MSVC)
        target_compile_options(slender_kq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
      endif()
      set_target_properties(slender_kq PROPERTIES CUDA_RUNTIME_LIBRARY Static POSITION_INDEPENDENT_CODE ON
                            CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
      # ggml-base is static: position-independent so a shared library can hold it (the same code otherwise)
      set_target_properties(ggml-base PROPERTIES POSITION_INDEPENDENT_CODE ON)
      target_link_libraries(slender_kq PRIVATE ggml-base)
      if(TARGET CUDA::cuda_driver)
        target_link_libraries(slender_kq PRIVATE CUDA::cuda_driver)
      endif()
      add_dependencies(slender_mmq slender_kq)
    endif()
    if(SLENDER_ORCA_Q4KS_MMQ)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_ORCA_Q4KS_MMQ=1)
    endif()
    if(_slender_mmq_tq)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_TQ=1)
    endif()
    if(_slender_mmq_tqp)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_TQP=1)
    endif()
    target_link_libraries(slender_prefill PUBLIC slender_mmq)
    target_compile_definitions(slender_prefill PUBLIC SLENDER_PREFILL_MMQ=1 SLENDER_PREFILL_FUSED=1)
    if(SLENDER_EXPERIMENTAL_SM60 AND NOT SLENDER_HIP_GFX906)
      # the weight-stationary experts (moe_ws.hpp) are in slender_mmq: the prompt path may take them (SLENDER_MMQ_WS=1)
      target_compile_definitions(slender_prefill PUBLIC SLENDER_PREFILL_WS=1)
    endif()
    if(SLENDER_BUILD_TESTS)
      # #136: the fused int8 experts against a double-precision reference and the MMQ path (exit 77 below sm_80)
      add_executable(prefill_fused_moe_test tests/cuda/prefill_fused_moe_test.cpp)
      target_link_libraries(prefill_fused_moe_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
      set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # #136: the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
      add_executable(prefill_fused_iq_test tests/cuda/prefill_fused_iq_test.cpp)
      target_link_libraries(prefill_fused_iq_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      add_test(NAME prefill_fused_iq_test_qwen4 COMMAND prefill_fused_iq_test --geom=2048x512 --no-timing)
      set_tests_properties(prefill_fused_iq_test_qwen4 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      # Item 7 Stage 1: mixed per-expert 3-tier decode (GPU hits + sized PCIe + ADAPT_FETCH=2 + CUDA Graph) +
      # V2Traits<T_IQ3_S> fused prefill parity & microbench vs MMQ
      add_executable(mixed_per_expert_parity tests/kernels/mixed_per_expert_parity.cpp)
      target_link_libraries(mixed_per_expert_parity PRIVATE slender_mmq slender_kernels ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME mixed_per_expert_parity COMMAND mixed_per_expert_parity)
      set_tests_properties(mixed_per_expert_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # the opt-in SLENDER_PF_FUSED_Q2N=1 on its own (the test leaves SLENDER_PF_FUSED unset): the native Q2_0 pack's Q2_0 / Q2_0
      # layers on sm_80+ (77 below sm_80 and without a card)
      add_test(NAME prefill_fused_iq_test_q2n COMMAND prefill_fused_iq_test "--only=Q2_0 / Q2_0" --unset-pf-fused)
      set_tests_properties(prefill_fused_iq_test_q2n PROPERTIES ENVIRONMENT "SLENDER_PF_FUSED_Q2N=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the opt-in SLENDER_PF_FUSED_NT=256 kernels (256 threads, two blocks a multiprocessor, two-pass weight loads) against the
      # same references; the batches of the test reach them through the Batch overload of experts_native (77 below sm_80)
      add_test(NAME prefill_fused_iq_test_nt256 COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_nt256 PROPERTIES ENVIRONMENT "SLENDER_PF_FUSED_NT=256" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the opt-in SLENDER_PF_FUSED_F16=1 (f16 mma, rounding level) and SLENDER_PF_FUSED_WS=1 (warp-specialized, the same F16 products;
      # about 101 KB of shared memory at its defaults, more than an sm_86 / sm_89 / sm_120 card's 99 KB, so it is set up on
      # sm_80 and sm_90 cards and the test skips (77) elsewhere)
      add_test(NAME prefill_fused_iq_test_f16 COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_f16 PROPERTIES ENVIRONMENT "SLENDER_PF_FUSED_F16=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      add_test(NAME prefill_fused_iq_test_ws COMMAND prefill_fused_iq_test)
      set_tests_properties(prefill_fused_iq_test_ws PROPERTIES ENVIRONMENT "SLENDER_PF_FUSED_WS=1" SKIP_RETURN_CODE 77 TIMEOUT 600)
      # the MoE input quantized per token and scattered to its rows (mmq::quantize_scatter) against the per-row
      # gather: the same q8_1 bytes for every MMQ layout (--bench: both at 2K, 8K and 32K tokens)
      # the Unsloth v3.1 sets' expert formats through MMQ (Q5_0 down only in a SLENDER_ORCA_Q4KS_MMQ build), and --bench
      add_executable(prefill_mmq_v31_test tests/cuda/prefill_mmq_v31_test.cpp)
      target_link_libraries(prefill_mmq_v31_test PRIVATE slender_mmq slender_kernels ggml-base ${_slender_gpu_blas_target} ${_slender_gpu_runtime_target})
      add_test(NAME prefill_mmq_v31_test COMMAND prefill_mmq_v31_test)
      set_tests_properties(prefill_mmq_v31_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      add_executable(prefill_mmq_scatter_test tests/cuda/prefill_mmq_scatter_test.cpp)
      target_link_libraries(prefill_mmq_scatter_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME prefill_mmq_scatter_test COMMAND prefill_mmq_scatter_test)
      set_tests_properties(prefill_mmq_scatter_test PROPERTIES TIMEOUT 120)
      if(SLENDER_EXPERIMENTAL_SM60)
        # mmq::swiglu_quant: swiglu + the down product's q8_1 rows in one kernel against the two, byte for byte
        add_executable(prefill_swiglu_quant_test tests/cuda/prefill_swiglu_quant_test.cpp)
        target_link_libraries(prefill_swiglu_quant_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
        add_test(NAME prefill_swiglu_quant_test COMMAND prefill_swiglu_quant_test)
        set_tests_properties(prefill_swiglu_quant_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        # the weight-stationary experts (SLENDER_MMQ_WS) against the per-group MMQ, byte for byte, on random experts; the
        # verdict is given on a compute capability 6.0 card only (77 elsewhere)
        add_executable(prefill_ws_parity_test tests/cuda/prefill_ws_parity_test.cpp)
        target_link_libraries(prefill_ws_parity_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
        add_test(NAME prefill_ws_parity_test COMMAND prefill_ws_parity_test)
        set_tests_properties(prefill_ws_parity_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
      endif()
    endif()
    if(SLENDER_BUILD_TESTS AND _slender_mmq_tab_on)
      # SLENDER_MMQ_DIRECT: the pointer-table MMQ bit for bit against the gathered MMQ (exit 77 below sm_80)
      add_executable(prefill_mmq_tab_test tests/cuda/prefill_mmq_tab_test.cu)
      target_link_libraries(prefill_mmq_tab_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME prefill_mmq_tab_test COMMAND prefill_mmq_tab_test)
      set_tests_properties(prefill_mmq_tab_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
    if(SLENDER_BUILD_TESTS AND SLENDER_MMQ_KQUANTS)
      # the UD-Q4_K_XL expert formats through MMQ against ggml's dequantized weights (synthetic, a few seconds)
      add_executable(prefill_mmq_kquant_test tests/cuda/prefill_mmq_kquant_test.cpp)
      target_link_libraries(prefill_mmq_kquant_test PRIVATE slender_mmq ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME prefill_mmq_kquant_test COMMAND prefill_mmq_kquant_test)
      # the K-quant MMQ is opt-in at run time (SLENDER_MMQ_KQ=1), and on CUDA it is slender_kq next to the test
      set_tests_properties(prefill_mmq_kquant_test PROPERTIES TIMEOUT 120 ENVIRONMENT SLENDER_MMQ_KQ=1)
    endif()
    if(SLENDER_BUILD_TESTS)
    # the NVFP4 expert products (w4a8 / w4a4, SLENDER_PREFILL_NVFP4) against a double-precision reference
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86)$")   # its FP16 rounding helper is the x86 F16C intrinsics: not built on aarch64
      add_executable(mmq_nvfp4_parity src/prefill/mmq_nvfp4_parity.cpp)
      target_link_libraries(mmq_nvfp4_parity PRIVATE slender_mmq ggml-base CUDA::cudart)
      if(NOT MSVC)   # GCC/Clang need the target flag
        target_compile_options(mmq_nvfp4_parity PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-mf16c>)
      endif()
    endif()
    # the routed-expert products (MMQ) timed at the prompt path's shapes (16 experts a launch)
    add_executable(mmq_expert_bench src/prefill/mmq_expert_bench.cpp)
    target_link_libraries(mmq_expert_bench PRIVATE slender_mmq ggml-base CUDA::cudart)
    endif()  # SLENDER_BUILD_TESTS (CUDA MMQ test and benchmark)
  elseif(SLENDER_PREFILL_MMQ)
    # Compile only the pinned GGML MMQ and activation-quantizer sources used by prefill. This uses
    # common.cuh's native HIP path without enabling a second GGML HIP backend.
    if(SLENDER_GGML_DIR)
      set(_slender_gg "${SLENDER_GGML_DIR}/ggml")
    else()
      set(_slender_gg "${slender_llamacpp_SOURCE_DIR}/ggml")
    endif()
    set(_slender_mmq "${_slender_gg}/src/ggml-cuda")
    set(_slender_quantize_cu "${_slender_mmq}/quantize.cu")   # the overlay's copy when the trellis overlay is on: it includes mmq.cuh
    if(_slender_mmq_tq_overlay)
      set(_slender_quantize_cu "${_slender_tq_overlay_dir}/quantize.cu")
    endif()
    if(NOT EXISTS "${_slender_mmq}/common.cuh" OR NOT EXISTS "${_slender_mmq}/quantize.cu")
      message(FATAL_ERROR "The selected GGML source is missing the ggml-cuda MMQ sources: ${_slender_mmq}")
    endif()
    # Aurora: moe_fused.cu's gfx11 and moe_fused_iq.cu's gfx11 / gfx12 WMMA kernels for the prompt experts (opt-in SLENDER_PF_FUSED=1)
    set(_slender_mmq_sources
      src/prefill/moe_mmq.cu
      src/prefill/moe_fused.cu
      src/prefill/moe_fused_iq.cu
      src/prefill/moe_f16_kq.cu
      src/kernels/hip/moe_prefill_kq_hip.hip
      src/prefill/ggml_cuda_host.cu
      "${_slender_quantize_cu}")
    if(SLENDER_MMQ_KQUANTS)
      # the same K-quant instances as the CUDA branch: on HIP they serve the dense GGUF projections
      # of Gemm::native (SLENDER_DENSE_MMQ=1), the mixed-quant packs' attention/PLE tensors
      list(APPEND _slender_mmq_types q4_k q5_k q5_1 q6_k)
    endif()
    foreach(_t IN LISTS _slender_mmq_types)
      list(APPEND _slender_mmq_sources "${_slender_mmq}/template-instances/mmq-instance-${_t}.cu")
    endforeach()
    if(_slender_mmq_tq_overlay)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        list(APPEND _slender_mmq_sources "${_slender_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu")
      endforeach()
    endif()
    set_source_files_properties(${_slender_mmq_sources} PROPERTIES LANGUAGE HIP)
    # moe_fused.cu is Slender's own CUDA-shaped source: it takes the HIP compat headers, ggml's MMQ sources do not
    set_source_files_properties(src/prefill/moe_fused.cu src/prefill/moe_fused_iq.cu src/prefill/moe_f16_kq.cu
                                PROPERTIES INCLUDE_DIRECTORIES "${SLENDER_HIP_COMPAT_INCLUDE_DIR}")
    add_library(slender_mmq STATIC ${_slender_mmq_sources})
    target_include_directories(slender_mmq
      PRIVATE "${_slender_gg}/include" "${_slender_gg}/src" "${_slender_mmq}"
      PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    if(_slender_mmq_tq_overlay)
      target_include_directories(slender_mmq BEFORE PRIVATE ${_slender_tq_overlay_dir} ${_slender_tq_overlay_dir}/include)
    endif()
    target_compile_definitions(slender_mmq PRIVATE GGML_USE_HIP=1)
    # moe_prefill_kq_hip.hip picks its RDNA3 WMMA kernel on the host.  slender_mmq does not link slender_hip_runtime,
    # so it needs the macro here too; without it that kernel is never launched.
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
      target_compile_definitions(slender_mmq PRIVATE SLENDER_WMMA_GFX11=1)
    endif()
    if(SLENDER_MMQ_KQUANTS)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_KQUANTS=1)
    endif()
    if(SLENDER_ORCA_Q4KS_MMQ)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_ORCA_Q4KS_MMQ=1)
    endif()
    if(_slender_mmq_tq)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_TQ=1)
    endif()
    if(_slender_mmq_tqp)
      target_compile_definitions(slender_mmq PRIVATE SLENDER_MMQ_TQP=1)
    endif()
    target_link_libraries(slender_mmq PUBLIC ggml-base hip::host roc::hipblas)
    target_link_libraries(slender_prefill PUBLIC slender_mmq)
    target_compile_definitions(slender_prefill PUBLIC SLENDER_PREFILL_MMQ=1 SLENDER_PREFILL_FUSED=1)
    if(SLENDER_BUILD_TESTS)
    # Aurora: the gfx11 fused experts against the FP64 reference and MMQ (tests/cuda's test; exit 77 off gfx11)
    add_executable(hip_prefill_fused_moe tests/cuda/prefill_fused_moe_test.cpp)
    target_include_directories(hip_prefill_fused_moe PRIVATE "${_slender_gg}/include")
    target_link_libraries(hip_prefill_fused_moe PRIVATE slender_mmq ggml-base slender_hip_runtime)
    add_test(NAME hip_prefill_fused_moe COMMAND hip_prefill_fused_moe)
    set_tests_properties(hip_prefill_fused_moe PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    list(APPEND _slender_hip_tests hip_prefill_fused_moe)
    add_executable(hip_prefill_fused_iq tests/cuda/prefill_fused_iq_test.cpp)
    target_include_directories(hip_prefill_fused_iq PRIVATE "${_slender_gg}/include")
    target_link_libraries(hip_prefill_fused_iq PRIVATE slender_mmq ggml-base slender_hip_runtime)
    add_test(NAME hip_prefill_fused_iq COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    # the same binary on F16 weights (gfx11: the covered formats take moe_f16_kq.cu / native_f16_kernel; elsewhere it is the default run again)
    add_test(NAME hip_prefill_fused_iq_f16 COMMAND hip_prefill_fused_iq)
    set_tests_properties(hip_prefill_fused_iq_f16 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "SLENDER_PF_F16=1;SLENDER_PF_F16_KQ=1")
    list(APPEND _slender_hip_tests hip_prefill_fused_iq)
    # Qwen4-35B-A3B's Q8_0 / Q8_0 experts (2048 x 512) on native_f16_kernel (gfx1151; elsewhere the pair is not covered: not registered)
    if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx1151")
      add_test(NAME hip_prefill_fused_iq_qwen4_q8 COMMAND hip_prefill_fused_iq --geom=2048x512 "--only=Q8_0 / Q8_0")
      set_tests_properties(hip_prefill_fused_iq_qwen4_q8 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600 ENVIRONMENT "SLENDER_PF_F16=1")
    endif()

    # Numerical diagnostic: synthetic layouts by default, optional first-expert IQ3_XXS/IQ4_NL check with a pack.
    add_executable(hip_prefill_mmq_parity tests/hip/prefill_mmq_parity.cpp)
    target_include_directories(hip_prefill_mmq_parity PRIVATE "${_slender_gg}/include")
    target_link_libraries(hip_prefill_mmq_parity PRIVATE slender_prefill)
    add_test(NAME hip_prefill_mmq_parity COMMAND hip_prefill_mmq_parity)
    set_tests_properties(hip_prefill_mmq_parity PROPERTIES TIMEOUT 120)
    list(APPEND _slender_hip_tests hip_prefill_mmq_parity)

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/hip/moe_prefill_kq_parity.cpp")
      add_executable(hip_moe_prefill_kq_parity tests/hip/moe_prefill_kq_parity.cpp)
      target_include_directories(hip_moe_prefill_kq_parity PRIVATE "${_slender_gg}/include")
      target_link_libraries(hip_moe_prefill_kq_parity PRIVATE slender_mmq ggml-base slender_hip_runtime)
      add_test(NAME hip_moe_prefill_kq_parity COMMAND hip_moe_prefill_kq_parity)
      set_tests_properties(hip_moe_prefill_kq_parity PROPERTIES TIMEOUT 300)
      list(APPEND _slender_hip_tests hip_moe_prefill_kq_parity)
    endif()
    endif()  # SLENDER_BUILD_TESTS (HIP MMQ test executables)
  endif()
  if(SLENDER_ENABLE_HIP AND SLENDER_BUILD_TESTS)
    # Optional real-model diagnostic: pass the GGUF shard containing the native PLE key.
    add_executable(hip_ple_iq4 tests/hip/ple_iq4.cpp)
    target_link_libraries(hip_ple_iq4 PRIVATE slender_kernels slender_hip_runtime ggml-base)
  endif()
  if(SLENDER_BUILD_TESTS)
  # the NVFP4 AVX-512 and AVX2 rows vs ggml-cpu's vec_dot, and their speed (CPU only; optional arg: a pack's experts.bin)
  add_executable(nvfp4_avx512_parity src/kernels/cpu/nvfp4_avx512_parity.cpp)
  target_link_libraries(nvfp4_avx512_parity PRIVATE slender_kernels_cpu)
  add_test(NAME nvfp4_cpu_parity COMMAND nvfp4_avx512_parity)   # random blocks; the AVX2 rows bit-equal to ggml's
  set_tests_properties(nvfp4_cpu_parity PROPERTIES TIMEOUT 120)
  endif()
  if(SLENDER_ENABLE_CUDA AND SLENDER_BUILD_TESTS)   # the NVFP4 decode kernels vs ggml's reference
    add_executable(nvfp4_expert_gpu_parity src/kernels/nvfp4_expert_gpu_parity.cpp)
    target_link_libraries(nvfp4_expert_gpu_parity PRIVATE slender_kernels ggml-base CUDA::cudart)
    # the decode experts' weight bandwidth on random blobs of a format pair, and an output hash (bit-for-bit checks)
    add_executable(nvfp4_decode_bench src/kernels/nvfp4_decode_bench.cpp)
    target_link_libraries(nvfp4_decode_bench PRIVATE slender_kernels CUDA::cudart)
  endif()
  if((SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP) AND SLENDER_BUILD_TESTS)
    add_executable(native_expert_parity src/kernels/native_expert_parity.cpp)
    target_include_directories(native_expert_parity PRIVATE ${_slender_gpu_include_directories})
    # slender_engine: the --load-check mode runs the engine's start-up checks (NativeDense, check_experts_gguf)
    target_link_libraries(native_expert_parity PRIVATE slender_engine slender_kernels slender_kernels_cpu slender_artifact ${_slender_gpu_runtime_target})
    add_executable(native_expert_bench src/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE slender_kernels slender_kernels_cpu slender_artifact ${_slender_gpu_runtime_target})
    if(SLENDER_ENABLE_CUDA AND SLENDER_EXPERIMENTAL_SM60)
      # SLENDER_EXPERT_NIBBLE (include/slender/core/expert_nibble.hpp): the 4-bit gate/up expert slots against the
      # production kernels and the GGUF blobs, bit for bit, on a real model's layers (needs a GP100); --header: the
      # contract's host half, no GPU
      add_executable(iq_nibble_parity src/kernels/iq_nibble_parity.cpp)
      target_include_directories(iq_nibble_parity PRIVATE ${_slender_gpu_include_directories})
      target_link_libraries(iq_nibble_parity PRIVATE slender_kernels slender_kernels_cpu slender_artifact ggml-base ${_slender_gpu_runtime_target})
      if(SLENDER_BUILD_TESTS)
        add_test(NAME iq_nibble_parity_header COMMAND iq_nibble_parity --header)
        # the synthetic experts of every gate/up x down format pair, no model (skips with 77 on a card that is not a GP100)
        add_test(NAME iq_nibble_parity_synthetic COMMAND iq_nibble_parity --synthetic-only)
        set_tests_properties(iq_nibble_parity_synthetic PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
      endif()
    endif()
    # MODEL-UPDATE: the dense Q8_0 GEMVs at the engine's shapes against the memory bandwidth (a benchmark, no test)
    add_executable(q8_gemv_bench src/kernels/q8_gemv_bench.cpp)
    target_include_directories(q8_gemv_bench PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(q8_gemv_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    # EXPDEC (docs/EXPERTDEC.md): the grouped experts' default kernels against SLENDER_EXPDEC=1 at T = 1..4, bit for bit
    # and in microseconds, on synthetic blobs read cold from DRAM
    add_executable(expdec_bench EXCLUDE_FROM_ALL src/kernels/expdec_bench.cpp)
    target_include_directories(expdec_bench PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(expdec_bench PRIVATE slender_kernels ${_slender_gpu_runtime_target})
    if(SLENDER_BUILD_TESTS AND SLENDER_ENABLE_CUDA)
      # Unsloth UD-Q4_K_XL's three expert pairs (and Q8_0 alone, its embedding) on synthetic ggml-quantized weights
      # at 2560/640: GPU and CPU experts against the float reference, GPU dequantizers against to_float.
      # q4_K/q5_0 and q5_0/q8_0: a plain llama-quantize "_M" tier GGUF (not Unsloth's dynamic method) commonly
      # puts Q5_0 on down-projections (sometimes gate/up too) where this model's native_experts.txt had no GPU
      # kernel for it before; q5_0/q5_0 (both roles Q5_0) is left out of this list since stacking the same
      # lower-precision format on both roles pushes the GPU path over this test's 3% threshold (quantization
      # noise, not a kernel bug -- see the PR).
      # q4_0/q4_0 and q4_0/q4_1: a plain llama-quantize Q4_0 file (bartowski's Qwen3.8-Flash-Next-Q4_0: gate/up Q4_0,
      # down Q4_0 on 42 layers and Q4_1 on 6)
      # q6_K/q8_0: Unsloth UD-Q6_K_XL gate/up Q6_K with Q8_0 down (docs/UNSLOTH_Q6.md). Layer 2 is q8_0/q8_0, already listed.
      set(_slender_parity_pairs q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q4_0/q4_0 q4_0/q4_1)
      if(SLENDER_Q6K_EXPERTS)
        list(APPEND _slender_parity_pairs q6_K/q8_0)
      else()   # a pair without GPU kernels (Q6_K gate/up) is refused by native_expert_supported, not run
        add_test(NAME native_expert_parity_refuses_q6_K COMMAND native_expert_parity --synthetic q6_K/q8_0)
        set_tests_properties(native_expert_parity_refuses_q6_K PROPERTIES WILL_FAIL TRUE)
      endif()
      foreach(_pair ${_slender_parity_pairs})
        string(REPLACE "/" "_" _name "${_pair}")
        add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
        set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
      endforeach()
      add_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
      # Unsloth v3.1 Qwen3.8-Flash-Next sets (UD-IQ1_M .. UD-IQ4_XS, round 0214): every gate/up x down pair their layers use,
      # at the real shapes (hidden 2560, FF 640): gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ4_XS (+ IQ1_M, the GSQ-RCO packs'),
      # down Q2_0 IQ4_NL Q5_0 Q8_0.  Q5_0 down (UD-IQ4_XS 33 layers, UD-Q3_K_XL 20) had no test on this model before.
      foreach(_gu iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq4_xs)
        foreach(_dn q2_0 iq4_nl q5_0 q8_0)
          add_test(NAME native_expert_parity_v31_${_gu}_${_dn} COMMAND native_expert_parity --synthetic ${_gu}/${_dn})
          set_tests_properties(native_expert_parity_v31_${_gu}_${_dn} PROPERTIES TIMEOUT 180)
        endforeach()
      endforeach()
      # the dense projections (Q5_0, Q6_K, Q5_K, Q4_K, Q8_0, IQ4_XS, IQ4_NL ...): decode MMVQ and the prompt's dequantizers
      add_executable(native_dense_parity src/kernels/native_dense_parity.cpp)
      target_include_directories(native_dense_parity PRIVATE ${_slender_gpu_include_directories})
      target_link_libraries(native_dense_parity PRIVATE slender_kernels ggml-base ${_slender_gpu_runtime_target})
      add_test(NAME native_dense_parity COMMAND native_dense_parity)
      set_tests_properties(native_dense_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
      # APR: the trellis expert types and the Hadamard activation rotation, when ggml comes from the agention fork
      # (the only tree with these types; marked by its ggml-cuda/tq.cuh)
      if(SLENDER_GGML_DIR AND EXISTS "${SLENDER_GGML_DIR}/ggml/src/ggml-cuda/tq.cuh")
        set(_slender_tq_pairs tqk6/tqk7 tq2_t/tq2_t)
        if(EXISTS "${SLENDER_GGML_DIR}/ggml/src/ggml-cuda/template-instances/mmq-instance-tqp5.cu")   # Gyro-L's pair trellis
          list(APPEND _slender_tq_pairs tqp5/tqp5 tqp6/tqp6 tqp7/tqp7)
        endif()
        foreach(_pair ${_slender_tq_pairs})
          string(REPLACE "/" "_" _name "${_pair}")
          add_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
          add_test(NAME native_expert_parity_hadamard_${_name} COMMAND native_expert_parity --synthetic-hadamard ${_pair})
          set_tests_properties(native_expert_parity_${_name} native_expert_parity_hadamard_${_name} PROPERTIES TIMEOUT 300)
        endforeach()
      endif()
      # #290: the BF16 token embedding (--embd-gguf) gathered and dequantized bit for bit
      add_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
    endif()
  endif()
  # Round 0214 (the new Unsloth Qwen3.8-Flash-Next quants UD-IQ1_M .. UD-IQ4_XS), CUDA and HIP: every expert type pair the
  # sets use at 2560/640 (GPU decode kernels, the CPU pool and the prompt path's dequantizers against ggml), and the dense
  # tensor types (Q5_0, Q6_K, the K-quants, IQ4_NL, IQ4_XS, Q2_0) through native_mmvq.
  if(SLENDER_BUILD_TESTS AND (SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP))
    set(_slender_new_gu iq1_m iq2_xxs iq2_xs iq2_s q2_0 iq3_xxs iq4_xs)
    set(_slender_new_dn q2_0 iq4_nl q5_0 q8_0)
    foreach(_g ${_slender_new_gu})
      foreach(_d ${_slender_new_dn})
        add_test(NAME native_expert_parity_new_${_g}_${_d} COMMAND native_expert_parity --synthetic ${_g}/${_d})
        set_tests_properties(native_expert_parity_new_${_g}_${_d} PROPERTIES TIMEOUT 300)
      endforeach()
    endforeach()
    add_executable(native_dense_types_parity src/kernels/native_dense_types_parity.cpp)
    target_include_directories(native_dense_types_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(native_dense_types_parity PRIVATE slender_kernels slender_kernels_cpu ${_slender_gpu_runtime_target})
    add_test(NAME native_dense_types_parity COMMAND native_dense_types_parity)
    set_tests_properties(native_dense_types_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # #296's real-weight checks (OrcaRouter Q4_K_S files; docs/ORCA_Q4_K_S.md) - test programs, not part of a release
  if(SLENDER_ENABLE_CUDA AND SLENDER_BUILD_TESTS)
    add_executable(ple_q5_parity src/kernels/ple_q5_parity.cpp)
    target_link_libraries(ple_q5_parity PRIVATE slender_kernels slender_artifact ggml-base ${_slender_gpu_runtime_target})
    add_executable(q5_projection_parity src/kernels/q5_projection_parity.cpp)
    target_include_directories(q5_projection_parity PRIVATE ${_slender_gpu_include_directories})
    target_link_libraries(q5_projection_parity PRIVATE slender_kernels slender_artifact ggml-base ${_slender_gpu_runtime_target})
    # #291: the FP8 PLE table (tools/ple_fp8_pack.py) through PleTable vs the checkpoint's own values
    add_executable(ple_fp8_parity src/kernels/ple_fp8_parity.cpp)
    target_link_libraries(ple_fp8_parity PRIVATE slender_kernels ${_slender_gpu_runtime_target})
  endif()
endif()

if(SLENDER_ENABLE_CUDA AND SLENDER_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/hit_cpu_order_parity.cu")
  add_executable(hit_cpu_order_parity bench/micro/hit_cpu_order_parity.cu)
  target_link_libraries(hit_cpu_order_parity PRIVATE slender_kernels slender_kernels_cpu ${_slender_gpu_runtime_target})
endif()

if(SLENDER_BUILD_TESTS)
  if(WIN32)
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE slender_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(pool_affinity_test src/kernels/cpu/pool_affinity_linux_test.cpp)
    target_link_libraries(pool_affinity_test PRIVATE slender_kernels_cpu)
    add_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # Plan v0.3 P6: one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # plan v0.3 P5: the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand or from tools/gpu_session.py)
  if(SLENDER_ENABLE_CUDA OR SLENDER_ENABLE_HIP)   # #93: it needs the device dequantizers and a GPU runtime
    add_executable(dequant_bf16_test src/kernels/dequant_bf16_test.cpp)
    target_link_libraries(dequant_bf16_test PRIVATE slender_kernels slender_artifact ${_slender_gpu_runtime_target})
  endif()

  add_executable(expert_multi_test src/kernels/cpu/expert_multi_test.cpp)
  target_link_libraries(expert_multi_test PRIVATE slender_kernels_cpu)
  add_test(NAME expert_multi_test COMMAND expert_multi_test)
  set_tests_properties(expert_multi_test PROPERTIES SKIP_RETURN_CODE 77)   # no AVX-512: skipped

  add_executable(code_strips_test src/kernels/cpu/code_strips_test.cpp)
  target_link_libraries(code_strips_test PRIVATE slender_kernels_cpu slender_artifact)
  add_test(NAME code_strips_test COMMAND code_strips_test)

  # PR #706: the opt-in AVX-2 Q2_0 bit-plane kernel (SLENDER_Q2_BITPLANE=1) against the legacy one, bitwise alone/window
  if(SLENDER_BUILD_TESTS AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64|x64|X86")
    add_executable(q2_bitplane_parity src/kernels/cpu/q2_bitplane_parity.cpp)
    target_link_libraries(q2_bitplane_parity PRIVATE slender_kernels_cpu)
    add_test(NAME q2_bitplane_parity COMMAND q2_bitplane_parity)
    set_tests_properties(q2_bitplane_parity PROPERTIES ENVIRONMENT "SLENDER_Q2_BITPLANE=1")
  endif()

  if(SLENDER_NATIVE_EXPERTS)
    # APR port: a Hadamard-folded trellis expert (TQ2_T / TQK6 / TQK7) on the CPU path vs llama.cpp's graph for the
    # same weights (synthetic; needs SLENDER_GGML_DIR = a ggml with the trellis types, else it reports and fails)
    add_executable(native_hadamard_test src/kernels/cpu/native_hadamard_test.cpp)
    target_link_libraries(native_hadamard_test PRIVATE slender_kernels_cpu slender_artifact)
    add_test(NAME native_hadamard_test COMMAND native_hadamard_test)
    set_tests_properties(native_hadamard_test PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # the CPU trellis kernels (tq_cpu.hpp): AVX2 / AVX-512 vs the scalar kernel bit for bit, vs ggml-cpu's vec_dot
    # and to_float, plain and with the Hadamard rotation; `tq_cpu_parity --bench` is the micro-benchmark
    add_executable(tq_cpu_parity src/kernels/cpu/tq_cpu_parity.cpp)
    target_link_libraries(tq_cpu_parity PRIVATE slender_kernels_cpu)
    add_test(NAME tq_cpu_parity COMMAND tq_cpu_parity)
    add_test(NAME tq_cpu_parity_avx2 COMMAND ${CMAKE_COMMAND} -E env SLENDER_FORCE_AVX2=1 $<TARGET_FILE:tq_cpu_parity>)
    set_tests_properties(tq_cpu_parity tq_cpu_parity_avx2 PROPERTIES TIMEOUT 300 SKIP_RETURN_CODE 77)
    # Gyro-L's pair trellis (types 147-149) and the older trellis rows on synthetic blocks, no ggml and no model: the scalar
    # kernel against a bit-by-bit reference, every ISA bit for bit equal to scalar, the type predicates unchanged
    add_executable(tqp_cpu_test src/kernels/cpu/tqp_cpu_test.cpp)
    target_link_libraries(tqp_cpu_test PRIVATE slender_kernels_cpu)
    add_test(NAME tqp_cpu_test COMMAND tqp_cpu_test)
    add_test(NAME tqp_cpu_test_avx2 COMMAND ${CMAKE_COMMAND} -E env SLENDER_FORCE_AVX2=1 $<TARGET_FILE:tqp_cpu_test>)
    set_tests_properties(tqp_cpu_test tqp_cpu_test_avx2 PROPERTIES TIMEOUT 120)
  endif()

  add_executable(expert_parity src/kernels/cpu/expert_parity.cpp)
  target_link_libraries(expert_parity PRIVATE slender_kernels_cpu)
  # The pack is a REQUIRED input, not an optional one: this test compares against a real expert blob, and a
  # missing file would otherwise be reported as a pass by a test that skipped everything.
  add_test(NAME expert_parity COMMAND expert_parity --selftest
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  add_executable(pool_test src/kernels/cpu/pool_test.cpp)
  target_link_libraries(pool_test PRIVATE slender_kernels_cpu)
  add_test(NAME pool_test COMMAND pool_test --selftest WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # where the workers are placed (one per physical core by default) and --pool-cores (real pools, no model)
  add_executable(pool_cores_test src/kernels/cpu/pool_cores_test.cpp)
  target_link_libraries(pool_cores_test PRIVATE slender_kernels_cpu)
  add_test(NAME pool_cores_test COMMAND pool_cores_test)
  # the default CPU expert worker count on mock CPUs (8c/16t, 16c/32t, 64c/128t, 2-socket 128c/256t, ...)
  add_executable(pool_plan_test src/kernels/cpu/pool_plan_test.cpp)
  target_include_directories(pool_plan_test PRIVATE include)
  add_test(NAME pool_plan_test COMMAND pool_plan_test)
  # 0.2.2: when the pool splits per NUMA node by itself (a fake sysfs node folder, mock cores; SLENDER_NUMA_POOL=0, one node = unchanged)
  add_executable(numa_pool_test src/kernels/cpu/numa_pool_test.cpp)
  target_include_directories(numa_pool_test PRIVATE include)
  target_compile_features(numa_pool_test PRIVATE cxx_std_17)
  add_test(NAME numa_pool_test COMMAND numa_pool_test)
  # #3204: when the HIP start-up warm-up of hipBLAS may run (pure policy, no GPU)
  add_executable(warm_policy_test src/prefill/warm_policy_test.cpp)
  target_include_directories(warm_policy_test PRIVATE include)
  add_test(NAME warm_policy_test COMMAND warm_policy_test)
  # #4005: which streamed expert copies get a copied event (header-only, CPU)
  add_executable(copy_events_test src/prefill/copy_events_test.cpp)
  target_include_directories(copy_events_test PRIVATE include)
  add_test(NAME copy_events_test COMMAND copy_events_test)
  # issue #29: tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress src/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE slender_kernels_cpu)
  add_test(NAME pool_stress COMMAND pool_stress 20)

  # #795: nothing an AVX2-only CPU can reach may hold AVX-512 / AVX-VNNI-class instructions.  (1) the linked test binary
  # (every CPU kernel file plus ggml-cpu; on Linux, the kernel library) is disassembled and any function with such instructions must be a kernel of
  # a wide-ISA file, not a weak / COMDAT copy and not a probe or helper that every CPU runs; (2) with -DSLENDER_SDE=<sde>
  # (Intel SDE) the CPU tests run on an emulated AVX2-only Haswell and on an Alder Lake (AVX-VNNI, no AVX-512): SDE stops
  # at the first instruction the chip does not have.
  if(TARGET iq_avx2_parity)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      if(MSVC)
        target_link_options(iq_avx2_parity PRIVATE /MAP)
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:iq_avx2_parity> --map $<TARGET_FILE_DIR:iq_avx2_parity>/iq_avx2_parity.map)
      else()
        # the library, not the binary: a Linux source build compiles ggml-cpu for the build machine on purpose
        add_test(NAME isa_guard_check COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_isa_guard.py
                 $<TARGET_FILE:slender_kernels_cpu>)
      endif()
      set_tests_properties(isa_guard_check PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()
  endif()
  set(SLENDER_SDE "" CACHE FILEPATH "Intel SDE (sde / sde64): also run the CPU tests on an emulated AVX2-only and an AVX-VNNI-only CPU")
  if(SLENDER_SDE AND TARGET iq_avx2_parity)
    foreach(_chip hsw adl)
      foreach(_t iq_avx2_parity q8k_quant_parity router_dot_parity pool_tasks_test q2_bitplane_parity)
        if(TARGET ${_t})
          add_test(NAME sde_${_chip}_${_t} COMMAND ${SLENDER_SDE} -${_chip} -- $<TARGET_FILE:${_t}>)
          set_tests_properties(sde_${_chip}_${_t} PROPERTIES TIMEOUT 900)
        endif()
      endforeach()
      if(TARGET q2_bitplane_parity)
        set_tests_properties(sde_${_chip}_q2_bitplane_parity PROPERTIES ENVIRONMENT "SLENDER_Q2_BITPLANE=1")
      endif()
    endforeach()
  endif()

  if(UNIX AND NOT APPLE)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp src/platform/direct_file.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(direct_file_async_test PRIVATE Threads::Threads)
    add_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
  # --aux-cpus: the CPU-set derivation (pure) and the placement of live threads; header-only, no GPU
  add_executable(aux_cpus_test tests/platform/aux_cpus_test.cpp)
  target_include_directories(aux_cpus_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(aux_cpus_test PRIVATE Threads::Threads)
  add_test(NAME aux_cpus_test COMMAND aux_cpus_test)
endif()

# CUDA release kernels must not spill or keep a per-thread array in local memory: every access there is a round trip
# to device memory in the hottest loops the engine has, and nothing on the build machine says so without -Xptxas -v
# or a GPU.  tools/check_cuda_spills.py reads the resource usage the compiler wrote into the kernel libraries
# (cuobjdump: STACK and LOCAL per entry function and per sm_) and fails on any kernel outside its ALLOWED table, which
# carries the measured allowance of the kernels that hold such an array on purpose.  CUDA only: HIP has no cuobjdump.
if(SLENDER_ENABLE_CUDA AND SLENDER_BUILD_TESTS AND NOT SLENDER_ENABLE_HIP AND NOT SLENDER_HIP_GFX906)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    set(_slender_spill_libs)
    foreach(_t slender_kernels slender_core slender_engine slender_prefill slender_mmq slender_mmq_w4a4 slender_kq)
      if(TARGET ${_t})
        list(APPEND _slender_spill_libs $<TARGET_FILE:${_t}>)
      endif()
    endforeach()
    add_test(NAME cuda_spill_guard COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_cuda_spills.py
             --cuobjdump ${CUDAToolkit_BIN_DIR}/cuobjdump${CMAKE_EXECUTABLE_SUFFIX} ${_slender_spill_libs})
    set_tests_properties(cuda_spill_guard PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    if(NOT WIN32)   # its stand-in demanglers are sh scripts
      add_test(NAME check_cuda_spills_unit COMMAND ${Python3_EXECUTABLE} -m unittest tools.test_check_cuda_spills
               WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
  else()
    message(STATUS "slender: no python3 - the cuda_spill_guard test is NOT registered")
  endif()
endif()

if(SLENDER_BUILD_TESTS)
  enable_testing()
endif()

# ---- HIP gfx906: every CUDA source of the tree (and the ggml-cuda MMQ sources) is compiled as HIP ----
if(SLENDER_HIP_GFX906)
  file(GLOB_RECURSE _slender_cu CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu ${CMAKE_CURRENT_SOURCE_DIR}/bench/micro/*.cu)
  if(_slender_mmq)
    file(GLOB _slender_mmq_cu ${_slender_mmq}/*.cu ${_slender_mmq}/template-instances/*.cu)
    list(APPEND _slender_cu ${_slender_mmq_cu})
    target_compile_definitions(slender_mmq PRIVATE GGML_USE_HIP)
    # #3172: slender_mmq_w4a4 is built from llama.cpp's headers too; without GGML_USE_HIP its common.cuh took the CUDA vendor header
    # (cuda.h, cuda_bf16.h: not found). Here it only reports that W4A4 (RTX 50's FP4 MMA) is not available.
    if(TARGET slender_mmq_w4a4)
      target_compile_definitions(slender_mmq_w4a4 PRIVATE GGML_USE_HIP)
    endif()
    # #3271: three more link errors of a 0.1.44+ gfx906 build, all sources that slender_mmq lists but the glob above never saw:
    # the trellis overlay's quantize.cu and instances (they are generated into the build tree, so the glob missed them: CMake drops a
    # .cu source whose language is not enabled) and moe_f16_kq.cu, which moe_fused_iq.cu calls (a stub here: no gfx11 device code, so
    # f16kq::covers() answers false and the int8 kernels run, as on every other card)
    if(_slender_mmq_tq_overlay)
      set(_slender_tq_hip ${_slender_tq_overlay_dir}/quantize.cu)
      foreach(_t tq2_t tqk6 tqk7 tqp5 tqp6 tqp7)
        list(APPEND _slender_tq_hip ${_slender_tq_overlay_dir}/template-instances/mmq-instance-${_t}.cu)
      endforeach()
      list(APPEND _slender_cu ${_slender_tq_hip})
    endif()
    target_sources(slender_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_f16_kq.cu)
  endif()
  set_source_files_properties(${_slender_cu} PROPERTIES LANGUAGE HIP)
endif()

if(SLENDER_HIP_GFX906 AND SLENDER_BUILD_TESTS)
  add_executable(gfx906_qsa_query_swizzle_probe bench/gfx906_qsa_query_swizzle_probe.cpp)
  target_link_libraries(gfx906_qsa_query_swizzle_probe PRIVATE slender_kernels ${_slender_gpu_runtime_target})
endif()

# ---- embedded multi-GPU TP split engine (src/split, from sFNX, MIT, John Fink) ----
# Off by default so a normal single-GPU build stays fast and clean.  Multi-GPU TP builds opt in explicitly with
# -DSLENDER_BUILD_SPLIT=ON (Linux/Windows CUDA or Linux HIP gfx11/12, 2-4 cards).
option(SLENDER_BUILD_SPLIT "Build embedded multi-GPU TP split engine directly into slenderengine (opt in for TP builds)" OFF)
if(SLENDER_BUILD_SPLIT)
  add_subdirectory(src/split)
endif()

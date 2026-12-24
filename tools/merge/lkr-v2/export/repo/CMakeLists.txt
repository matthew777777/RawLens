# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22)
project(lkr_v2 C CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Vulkan REQUIRED)
find_program(GLSLC glslc HINTS $ENV{VULKAN_SDK}/bin REQUIRED)
set(V2_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(V2_GLSLC "${GLSLC}")
set(LITE "${V2_DIR}/lite")
set(LKRL_SRC "${LITE}")              # shaders.cmake builds a few of the front end's shaders too
include("${V2_DIR}/shaders.cmake")   # v2 shaders -> V2_INCS in ${V2_GEN}
include("${V2_DIR}/sources.cmake")   # v2 host sources -> V2_HOST
set(LITE_GEN "${CMAKE_CURRENT_BINARY_DIR}/lite_gen")
file(MAKE_DIRECTORY "${LITE_GEN}")
set(LITE_INCS "")
foreach(sh lkfit phase_fft phase_cross)
  add_custom_command(OUTPUT "${LITE_GEN}/${sh}.inc"
      COMMAND "${GLSLC}" --target-env=vulkan1.1 -fshader-stage=compute -O -mfmt=num -I "${LITE}/shaders" -o "${LITE_GEN}/${sh}.inc" "${LITE}/shaders/${sh}.comp"
      DEPENDS "${LITE}/shaders/${sh}.comp" "${LITE}/shaders/lite_common.glsl" VERBATIM)
  list(APPEND LITE_INCS "${LITE_GEN}/${sh}.inc")
endforeach()
add_custom_command(OUTPUT "${LITE_GEN}/srp_align.inc"
    COMMAND "${GLSLC}" --target-env=vulkan1.1 -fshader-stage=compute -O -mfmt=num -o "${LITE_GEN}/srp_align.inc" "${V2_DIR}/srp/shaders/align.comp"
    DEPENDS "${V2_DIR}/srp/shaders/align.comp" VERBATIM)
list(APPEND LITE_INCS "${LITE_GEN}/srp_align.inc")
add_custom_target(lite_shaders DEPENDS ${LITE_INCS})
file(GLOB TINYDNG_C "${V2_DIR}/deps/tinydng/tinydng_*.c" "${V2_DIR}/deps/tinydng/tiny_dng_ljpeg92_v2.c")
list(FILTER TINYDNG_C EXCLUDE REGEX "psd")
add_library(tinydng STATIC ${TINYDNG_C})
set_target_properties(tinydng PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(tinydng PUBLIC "${V2_DIR}/deps/tinydng")
target_compile_definitions(tinydng PRIVATE TINYDNG_NO_ZIP TINYDNG_NO_BASELINE_JPEG TINYDNG_NO_PSD TINYDNG_DISABLE_THREADS)
set(LITE_SRC lkrl_gpu lkrl_host lkrl_mhc lkrl_image lkrl_finish lkrl_full lkrl_lfc lkrl_blocksearch lkrl_patchseed lkrl_gpulk lkrl_phase)
list(TRANSFORM LITE_SRC PREPEND "${LITE}/")
list(TRANSFORM LITE_SRC APPEND ".cpp")
add_executable(lkrv2_run cli/lkrv2_run.cpp ${LITE_SRC} srp/srp_dng.cpp srp/srp_context.cpp
    ${V2_HOST} host/v2_hook.cpp host/v2_solver.cpp)
add_dependencies(lkrv2_run v2_shaders lite_shaders)
target_include_directories(lkrv2_run PRIVATE host lite srp "${V2_GEN}" "${LITE_GEN}")
target_link_libraries(lkrv2_run PRIVATE tinydng Vulkan::Vulkan ${CMAKE_DL_LIBS})
target_compile_definitions(lkrv2_run PRIVATE LKRV2_HOOK LKRV2_APACHE LKRL_DENOISER_DEFAULT_BIN="" LKRL_PRIOR_DEFAULT_BIN=""
    LKRL_PRIOR_FB_DEFAULT_BIN="" LKRL_APP_MODELS="${V2_DIR}/../models" LKRV2_APP_MODELS="${V2_DIR}/../models")
target_compile_options(lkrv2_run PRIVATE -O2)
set_source_files_properties(${LITE_SRC} host/v2_solver.cpp srp/srp_dng.cpp srp/srp_context.cpp
    PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-fast-math")   # as RawLens (lkrl_core, srpipeline): bit-identical output
set_source_files_properties(srp/srp_context.cpp PROPERTIES COMPILE_DEFINITIONS VK_ENABLE_BETA_EXTENSIONS)
if(APPLE)   # the SDK's vulkan.framework / libvulkan: find it at run time
  get_filename_component(VK_LIB_DIR "${Vulkan_LIBRARY}" DIRECTORY)
  set_target_properties(lkrv2_run PROPERTIES BUILD_RPATH "${VK_LIB_DIR}")
endif()
# single steps for python/steps_parity.py
add_library(v2_steps SHARED host/v2_steps.cpp ${LITE_SRC} srp/srp_dng.cpp srp/srp_context.cpp ${V2_HOST} host/v2_solver.cpp)
add_dependencies(v2_steps v2_shaders lite_shaders)
target_include_directories(v2_steps PRIVATE host lite srp "${V2_GEN}" "${LITE_GEN}")
target_link_libraries(v2_steps PRIVATE tinydng Vulkan::Vulkan ${CMAKE_DL_LIBS})
target_compile_definitions(v2_steps PRIVATE LKRV2_APACHE LKRL_DENOISER_DEFAULT_BIN="" LKRL_PRIOR_DEFAULT_BIN="" LKRL_PRIOR_FB_DEFAULT_BIN="")
target_compile_options(v2_steps PRIVATE -O2)
if(APPLE)
  set_target_properties(v2_steps PROPERTIES BUILD_RPATH "${VK_LIB_DIR}")
endif()

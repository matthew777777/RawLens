# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.22.1)
project(lkrv2 C CXX)
# LK-R Lite v2 (plan ~/.opencode/plan/lkr-lite-v2-final-plan.md): fresh core, Lite's Vulkan host
# (lkrl::Gpu, tools/merge/lkr-lite) as the device layer. Step 1 = operator/adjoint prototype + check.
set(V2_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(LKRL_SRC "${V2_DIR}/../lkr-lite/src/main/cpp")
add_subdirectory("${LKRL_SRC}" lkrlite)
if(ANDROID)
  string(TOLOWER "${CMAKE_HOST_SYSTEM_NAME}" _host)
  find_program(V2_GLSLC glslc HINTS "${ANDROID_NDK}/shader-tools/${_host}-x86_64" REQUIRED)
else()
  file(GLOB _ndk_glslc "$ENV{HOME}/Library/Android/sdk/ndk/*/shader-tools/darwin-x86_64")
  find_program(V2_GLSLC glslc HINTS ${_ndk_glslc} $ENV{VULKAN_SDK}/bin REQUIRED)
endif()
set(V2_PROTOTYPES ON)   # v2_adjoint_check
include("${V2_DIR}/shaders.cmake")
include("${V2_DIR}/sources.cmake")
add_executable(v2_adjoint_check host/v2_adjoint_check.cpp)
add_dependencies(v2_adjoint_check v2_shaders)
target_include_directories(v2_adjoint_check PRIVATE "${V2_GEN}")
target_link_libraries(v2_adjoint_check PRIVATE lkrl_core)
if(ANDROID)
  find_library(V2_LOG log REQUIRED)
  target_link_libraries(v2_adjoint_check PRIVATE android ${V2_LOG})
endif()
target_compile_options(v2_adjoint_check PRIVATE -O2 -Wall -ffp-contract=off)
set_target_properties(v2_adjoint_check PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# step 3: the lite-mode tile graph (schedule string) vs the Python model, and its device timing
add_executable(v2_tile host/v2_tile.cpp ${V2_HOST})
add_dependencies(v2_tile v2_shaders)
target_include_directories(v2_tile PRIVATE "${V2_GEN}" "${LKRL_SRC}")
target_link_libraries(v2_tile PRIVATE lkrl_core)
if(ANDROID)
  target_link_libraries(v2_tile PRIVATE android ${V2_LOG} dl)
endif()
target_compile_options(v2_tile PRIVATE -O2 -Wall -ffp-contract=off)
set_target_properties(v2_tile PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# single steps for python/lkr/v2/steps_parity.py (ctypes)
if(NOT ANDROID)
  add_library(v2_steps SHARED host/v2_steps.cpp ${V2_HOST})
  add_dependencies(v2_steps v2_shaders)
  target_include_directories(v2_steps PRIVATE "${V2_GEN}" "${LKRL_SRC}")
  target_link_libraries(v2_steps PRIVATE lkrl_core)
  target_compile_options(v2_steps PRIVATE -O2 -Wall)
  set_target_properties(v2_steps PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
endif()
# Integration (plan step 6, opt-in): Lite's own CLI (same front end, tiling, finish, I/O) with the v2 tile solver
# installed through lkrl::SetTileSolverHook when LKRV2_MODEL is set. Includes Lite's GPL-3.0 block_view research input.
set(LKRL_HOST "${LKRL_SRC}/../../../host")
add_executable(lkrv2_full_run "${LKRL_HOST}/lkrl_full_run.cpp" "${LKRL_HOST}/block_view.cpp"
               ${V2_HOST} host/v2_hook.cpp)
add_dependencies(lkrv2_full_run v2_shaders)
target_include_directories(lkrv2_full_run PRIVATE "${V2_GEN}" "${LKRL_SRC}")
target_link_libraries(lkrv2_full_run PRIVATE lkrl_core)
target_compile_definitions(lkrv2_full_run PRIVATE LKRL_BLOCK_CFA LKRV2_HOOK)
if(ANDROID)
  target_link_libraries(lkrv2_full_run PRIVATE android ${V2_LOG} dl)
  target_compile_definitions(lkrv2_full_run PRIVATE LKRL_APP_MODELS="/data/local/tmp/lkrbin/models" LKRV2_APP_MODELS="/data/local/tmp/lkrbin/models")
else()
  # 2026-12-21: v2 (the app's merge) from the app's assets; Lite's own networks (reference only) from tools/merge/lkr-lite/models.
  target_compile_definitions(lkrv2_full_run PRIVATE LKRL_APP_MODELS="${LKRL_SRC}/../../../models"
                             LKRV2_APP_MODELS="${LKRL_SRC}/../../../../../../app/src/main/assets/models")
endif()
target_compile_options(lkrv2_full_run PRIVATE -O2)
set_target_properties(lkrv2_full_run PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# Seed shared with Python training (ctypes): Lite's CPU RCD start + bilinear x s, Apache-2.0 sources only.
add_library(v2_seed SHARED host/v2_seed.cpp "${LKRL_SRC}/lkrl_mhc.cpp" "${LKRL_SRC}/lkrl_image.cpp" host/v2_dualgreen.cpp)
target_include_directories(v2_seed PRIVATE "${LKRL_SRC}")
target_compile_options(v2_seed PRIVATE -O2 -ffp-contract=off)
set_target_properties(v2_seed PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# Apache-only build (2026-12-19, plan §0.14 / D17): v2 + Lite's Apache-2.0 front end, no lkrl_rcd / lkrl_unet / block_view (GPL).
# The export script builds this target; anything GPL it still needs shows up as a link error here.
set(V2_LITE_APACHE lkrl_gpu lkrl_host lkrl_mhc lkrl_image lkrl_finish lkrl_full lkrl_lfc lkrl_blocksearch
    lkrl_patchseed lkrl_gpulk lkrl_phase)
list(TRANSFORM V2_LITE_APACHE PREPEND "${LKRL_SRC}/")
list(TRANSFORM V2_LITE_APACHE APPEND ".cpp")
add_executable(lkrv2_apache "${LKRL_HOST}/lkrl_full_run.cpp" ${V2_LITE_APACHE} host/v2_solver.cpp
               ${V2_HOST} host/v2_hook.cpp)
add_dependencies(lkrv2_apache v2_shaders lkrl_shaders)
target_include_directories(lkrv2_apache PRIVATE "${V2_GEN}" "${LKRL_SRC}" $<TARGET_PROPERTY:lkrl_core,INTERFACE_INCLUDE_DIRECTORIES>)
target_link_libraries(lkrv2_apache PRIVATE srpipeline ${LKRL_VULKAN_LIB})
target_compile_definitions(lkrv2_apache PRIVATE LKRV2_HOOK LKRV2_APACHE
                           LKRL_DENOISER_DEFAULT_BIN="" LKRL_PRIOR_DEFAULT_BIN="" LKRL_PRIOR_FB_DEFAULT_BIN=""
                           LKRL_APP_MODELS="${LKRL_SRC}/../../../models"
                           LKRV2_APP_MODELS="${LKRL_SRC}/../../../../../../app/src/main/assets/models")
target_compile_options(lkrv2_apache PRIVATE -O2)   # as lkrv2_full_run; Lite's files keep lkrl_core's float rules (bit-identical output)
set_source_files_properties(${V2_LITE_APACHE} host/v2_solver.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-fno-fast-math")
set_target_properties(lkrv2_apache PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

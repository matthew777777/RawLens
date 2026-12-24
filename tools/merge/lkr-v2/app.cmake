# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
# LK-R Lite v2 in the app (2026-12-18): its tile solver joins the LK-R library (lkrpipeline, tools/merge/lkr-lite) and is installed by
# LkrBridge.nativeSetV2 with the model files from the app's assets. Include after tools/merge/lkr-lite has been added.
set(V2_DIR "${CMAKE_CURRENT_LIST_DIR}")
set(LKRL_SRC "${V2_DIR}/../lkr-lite/src/main/cpp")
set(V2_GLSLC "${LKRL_GLSLC}")
if(NOT V2_GLSLC)
  string(TOLOWER "${CMAKE_HOST_SYSTEM_NAME}" _host)
  find_program(V2_GLSLC glslc HINTS "${ANDROID_NDK}/shader-tools/${_host}-x86_64" REQUIRED)
endif()
include("${V2_DIR}/shaders.cmake")
include("${V2_DIR}/sources.cmake")
add_library(lkrv2_core STATIC ${V2_HOST} "${V2_DIR}/host/v2_hook.cpp")
add_dependencies(lkrv2_core v2_shaders)
target_include_directories(lkrv2_core PRIVATE "${V2_GEN}" "${LKRL_SRC}")
target_link_libraries(lkrv2_core PRIVATE lkrl_core log)
target_compile_options(lkrv2_core PRIVATE -O2)
set_target_properties(lkrv2_core PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_link_libraries(lkrpipeline PRIVATE lkrv2_core)
target_compile_definitions(lkrpipeline PRIVATE LKRV2_HOOK)

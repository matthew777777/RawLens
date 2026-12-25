# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Desktop parity runner for the HDR+ merge port: builds the SAME host +
# recorder sources the app ships (app/src/main/cpp/hdrplus/*, minus JNI)
# against desktop Vulkan and runs both merge paths on synthetic bursts.
#
#   macOS:  cmake -S tools/merge/hdrplus-parity -B build/hdrplus-parity \
#               -DCMAKE_BUILD_TYPE=Release && cmake --build build/hdrplus-parity
#           (Vulkan SDK with KosmicKrisp, see ../hdrplus-vulkan.cmake)
#   Linux:  same, with the Vulkan SDK installed (find_package Vulkan).
#
#   ./build/hdrplus-parity/hdrplus_parity app/src/main/assets
cmake_minimum_required(VERSION 3.22.1)
project(hdrplus_parity C CXX)

set(HDRPLUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../app/src/main/cpp/hdrplus")

add_executable(hdrplus_parity
    "${CMAKE_CURRENT_SOURCE_DIR}/parity.cpp"
    "${HDRPLUS_DIR}/hdrplus_host.cpp"
    "${HDRPLUS_DIR}/hdrplus_run.cpp"
    "${HDRPLUS_DIR}/../common/vulkan_pipeline_cache.cpp")
target_include_directories(hdrplus_parity PRIVATE "${HDRPLUS_DIR}" "${HDRPLUS_DIR}/..")
set_target_properties(hdrplus_parity PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(MSVC)
    target_compile_options(hdrplus_parity PRIVATE /W4)
else()
    target_compile_options(hdrplus_parity PRIVATE -Wall -Wextra -Werror=return-type)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../hdrplus-vulkan.cmake")
hdrplus_link_vulkan(hdrplus_parity)

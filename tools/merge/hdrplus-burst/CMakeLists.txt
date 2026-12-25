# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Desktop HDR+ burst runner: merges real DNG bursts through the SAME host +
# recorder sources the app ships (app/src/main/cpp/hdrplus/*, minus JNI)
# against desktop Vulkan, with DNG I/O via the vendored tinydng the app
# uses natively.
#
#   macOS:  cmake -S tools/merge/hdrplus-burst -B build/hdrplus-burst \
#               -DCMAKE_BUILD_TYPE=Release && cmake --build build/hdrplus-burst
#           (Vulkan SDK with KosmicKrisp, see ../hdrplus-vulkan.cmake)
#   Linux:  same, with the Vulkan SDK installed (find_package Vulkan).
#
#   ./build/hdrplus-burst/hdrplus_burst app/src/main/assets out.dng frame*.dng
cmake_minimum_required(VERSION 3.22.1)
project(hdrplus_burst C CXX)

set(HDRPLUS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../app/src/main/cpp/hdrplus")
set(TINYDNG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../app/src/main/cpp/deps/tinydng")

add_executable(hdrplus_burst
    "${CMAKE_CURRENT_SOURCE_DIR}/burst.cpp"
    "${HDRPLUS_DIR}/hdrplus_host.cpp"
    "${HDRPLUS_DIR}/hdrplus_run.cpp"
    "${HDRPLUS_DIR}/../common/vulkan_pipeline_cache.cpp"
    "${TINYDNG_DIR}/tinydng_api.c"
    "${TINYDNG_DIR}/tinydng_io.c"
    "${TINYDNG_DIR}/tinydng_tiff.c"
    "${TINYDNG_DIR}/tinydng_dng.c"
    "${TINYDNG_DIR}/tinydng_codec.c"
    "${TINYDNG_DIR}/tinydng_write.c"
    "${TINYDNG_DIR}/tinydng_psd.c"
    "${TINYDNG_DIR}/tinydng_psd_write.c"
    "${TINYDNG_DIR}/tiny_dng_ljpeg92_v2.c")
target_include_directories(hdrplus_burst PRIVATE "${HDRPLUS_DIR}" "${HDRPLUS_DIR}/.." "${TINYDNG_DIR}")
set_target_properties(hdrplus_burst PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# Same tinydng recipe as the app (app/src/main/cpp/CMakeLists.txt).
target_compile_definitions(hdrplus_burst PRIVATE TINYDNG_NO_ZIP TINYDNG_NO_BASELINE_JPEG
    TINYDNG_NO_PSD TINYDNG_DISABLE_THREADS)
if(MSVC)
    target_compile_options(hdrplus_burst PRIVATE /W4)
else()
    target_compile_options(hdrplus_burst PRIVATE -Wall -Wextra -Werror=return-type)
endif()

include("${CMAKE_CURRENT_SOURCE_DIR}/../hdrplus-vulkan.cmake")
hdrplus_link_vulkan(hdrplus_burst)

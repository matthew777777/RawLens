# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.22.1)
project(dngCreator)

# Reproducible native libraries: no build-machine paths in the binaries
# (__FILE__, debug paths). The fdroid reference APK must match F-Droid's
# build byte for byte; see docs/fdroid.md.
get_filename_component(RAWLENS_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
set(RAWLENS_PREFIX_MAP "-ffile-prefix-map=${RAWLENS_REPO_ROOT}=. -ffile-prefix-map=${ANDROID_NDK}=/ndk")
string(APPEND CMAKE_C_FLAGS " ${RAWLENS_PREFIX_MAP}")
string(APPEND CMAKE_CXX_FLAGS " ${RAWLENS_PREFIX_MAP}")
string(APPEND CMAKE_ASM_FLAGS " ${RAWLENS_PREFIX_MAP}")

add_library(rawLensLapis SHARED lapis/lapis_root_camera_jni.cpp)
target_compile_options(rawLensLapis PRIVATE -O3)
target_link_options(rawLensLapis PRIVATE "-Wl,-z,max-page-size=16384")
target_link_libraries(rawLensLapis PRIVATE log)

# Independently implemented FP32 public-source RCD validation route. No retired
# backend or optional FP16 arithmetic. Tile-local product fusion is gated against
# the separate public baseline. Shader source is generated
# into assets by CompilePhotoRcdShader; source/attribution accompany that asset.
add_library(rawLensPhotoRcd SHARED
    photo_rcd/photo_rcd_engine.cpp photo_rcd/photo_rcd_jni.cpp)
target_compile_features(rawLensPhotoRcd PRIVATE cxx_std_17)
target_compile_options(rawLensPhotoRcd PRIVATE -fno-fast-math -ffp-contract=off)
target_link_libraries(rawLensPhotoRcd PRIVATE android vulkan)
target_link_options(rawLensPhotoRcd PRIVATE "-Wl,-z,max-page-size=16384")

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Source-built RAW peaking on all flavors, independent of the optional Halide archives.
add_library(rawLensFullSizeRaw SHARED vivo_raw/full_size_raw_jni.cpp)
target_compile_features(rawLensFullSizeRaw PRIVATE cxx_std_20)
target_compile_options(rawLensFullSizeRaw PRIVATE -O3)
target_link_libraries(rawLensFullSizeRaw PRIVATE nativewindow android log)
target_link_options(rawLensFullSizeRaw PRIVATE "-Wl,-z,max-page-size=16384")

add_library(rawLensFocusPeaking SHARED meters/focus_peaking_jni.cpp monitor/overlays/cpu_reference.cpp)
target_compile_features(rawLensFocusPeaking PRIVATE cxx_std_17)
target_compile_options(rawLensFocusPeaking PRIVATE -O3 -fno-fast-math -ffp-contract=off)
target_link_options(rawLensFocusPeaking PRIVATE "-Wl,-z,max-page-size=16384")
target_link_libraries(rawLensFocusPeaking jnigraphics)


# Source-only builds (F-Droid): -DRAWLENS_PREBUILT_NATIVE=OFF ignores the
# vendored Halide archives even when present; the Halide .so files are not
# built and their Kotlin callers already treat a missing library as unavailable.
option(RAWLENS_PREBUILT_NATIVE "Link vendored prebuilt Halide archives" ON)

# Reference kernel: checksum-verified upstream body, scalar arithmetic on all ABIs.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(AMAZE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../..")
set(AMAZE_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/amaze_reference.cpp")
add_custom_command(OUTPUT "${AMAZE_GENERATED}"
    COMMAND "${Python3_EXECUTABLE}" "${AMAZE_ROOT}/tools/demosaic/build_amaze_reference.py"
        "${AMAZE_ROOT}/references/RawTherapee/amaze_demosaic_RT.cc" "${AMAZE_GENERATED}"
    DEPENDS "${AMAZE_ROOT}/tools/demosaic/build_amaze_reference.py"
        "${AMAZE_ROOT}/references/RawTherapee/amaze_demosaic_RT.cc")
add_library(rawTherapeeAmaze SHARED "${AMAZE_GENERATED}"
    amaze/amaze_reference_api.cpp amaze/amaze_reference_jni.cpp)
target_include_directories(rawTherapeeAmaze PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/amaze")
target_compile_options(rawTherapeeAmaze PRIVATE -O2 -ffp-contract=off -fno-fast-math)
target_link_options(rawTherapeeAmaze PRIVATE "-Wl,-z,max-page-size=16384")

# libjpeg-turbo 3.x deliberately refuses add_subdirectory()/FetchContent_MakeAvailable().
# Keep this compatible with Android SDK CMake 3.22.1: DOWNLOAD_EXTRACT_TIMESTAMP was
# introduced later and CMake 3.22 mis-parses it as part of URL_HASH.
# Populate its source tree during *configure* so jpeglib.h already exists when Android/NDK
# generates dngCreator's compile rules, then build the library as an independent project.
# This keeps libjpeg-turbo isolated while avoiding the race where ExternalProject downloads
# jpeglib.h only after encoding/native_jpeg_encoder.cpp has already been scheduled for compilation.
include(FetchContent)
include(ExternalProject)
set(LIBJPEG_TURBO_VERSION "3.2.0")
# Source releases (tools/release/make_source_release.sh) carry the pinned tarball in
# third_party/libjpeg-turbo/, so the complete corresponding source builds
# offline. Same SHA-256 either way.
set(_rawlens_jpeg_tarball
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/libjpeg-turbo/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz")
if(EXISTS "${_rawlens_jpeg_tarball}")
    set(_rawlens_jpeg_url "${_rawlens_jpeg_tarball}")
else()
    set(_rawlens_jpeg_url
        "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/${LIBJPEG_TURBO_VERSION}/libjpeg-turbo-${LIBJPEG_TURBO_VERSION}.tar.gz")
endif()

FetchContent_Declare(libjpeg_turbo_source
    URL "${_rawlens_jpeg_url}"
    URL_HASH "SHA256=6f30092cef9fb839779646608f4ee14ae3cbac989c47fa05e841b0841f09878e"
)
FetchContent_GetProperties(libjpeg_turbo_source)
if(NOT libjpeg_turbo_source_POPULATED)
    FetchContent_Populate(libjpeg_turbo_source)
endif()

set(LIBJPEG_TURBO_SOURCE_DIR "${libjpeg_turbo_source_SOURCE_DIR}")
set(LIBJPEG_TURBO_INCLUDE_DIR "${LIBJPEG_TURBO_SOURCE_DIR}/src")
if(NOT EXISTS "${LIBJPEG_TURBO_INCLUDE_DIR}/jpeglib.h")
    message(FATAL_ERROR "libjpeg-turbo source was populated, but ${LIBJPEG_TURBO_INCLUDE_DIR}/jpeglib.h is missing")
endif()
set(LIBJPEG_TURBO_ROOT "${CMAKE_CURRENT_BINARY_DIR}/libjpeg-turbo")
set(LIBJPEG_TURBO_BINARY_DIR "${LIBJPEG_TURBO_ROOT}/build")
set(LIBJPEG_TURBO_STATIC_LIB "${LIBJPEG_TURBO_BINARY_DIR}/libjpeg.a")
file(MAKE_DIRECTORY "${LIBJPEG_TURBO_BINARY_DIR}")

ExternalProject_Add(libjpeg_turbo_external
    SOURCE_DIR "${LIBJPEG_TURBO_SOURCE_DIR}"
    BINARY_DIR "${LIBJPEG_TURBO_BINARY_DIR}"
    DOWNLOAD_COMMAND ""
    UPDATE_COMMAND ""
    PATCH_COMMAND ""
    CMAKE_GENERATOR "${CMAKE_GENERATOR}"
    CMAKE_ARGS
        "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}"
        "-DANDROID_ABI=${ANDROID_ABI}"
        "-DANDROID_PLATFORM=${ANDROID_PLATFORM}"
        "-DANDROID_NDK=${ANDROID_NDK}"
        "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}"
        "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
        "-DCMAKE_POSITION_INDEPENDENT_CODE=ON"
        "-DENABLE_SHARED=OFF"
        "-DENABLE_STATIC=ON"
        "-DWITH_TURBOJPEG=OFF"
        "-DWITH_TOOLS=OFF"
        "-DWITH_TESTS=OFF"
        "-DWITH_SIMD=ON"
        "-DCMAKE_C_FLAGS=${RAWLENS_PREFIX_MAP}"
        "-DCMAKE_ASM_FLAGS=${RAWLENS_PREFIX_MAP}"
    BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target jpeg-static
    INSTALL_COMMAND ""
    BUILD_BYPRODUCTS "${LIBJPEG_TURBO_STATIC_LIB}"
)

add_library(jpeg_turbo_static STATIC IMPORTED GLOBAL)
set_target_properties(jpeg_turbo_static PROPERTIES
    IMPORTED_LOCATION "${LIBJPEG_TURBO_STATIC_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "${LIBJPEG_TURBO_INCLUDE_DIR};${LIBJPEG_TURBO_BINARY_DIR}"
)
add_dependencies(jpeg_turbo_static libjpeg_turbo_external)

# JPEG JNI keeps its existing library name; RAW DNG uses rawLensDng below.
# encoding/ultra_hdr_writer.cpp is the RAWR-parity Ultra HDR file writer: dual
# libjpeg-turbo encode (SDR base + fitted gain map) + UltrahdrMux assembly
# (MPF + GContainer XMP + hdrgm + ISO 21496-1). gainmap/UltrahdrMux.cpp is the
# container mux (byte logic via RAWR from google/libultrahdr); color/ and
# encoding/ headers are header-only (UltraHdrParams, UltraHdrMapFit).
add_library(dngCreator SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/encoding/native_jpeg_encoder.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/encoding/ultra_hdr_writer.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/gainmap/UltrahdrMux.cpp")
add_dependencies(dngCreator libjpeg_turbo_external)
target_include_directories(dngCreator PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${LIBJPEG_TURBO_INCLUDE_DIR}"
    "${LIBJPEG_TURBO_BINARY_DIR}")
target_compile_features(dngCreator PRIVATE cxx_std_17)
target_link_libraries(dngCreator log dl m jnigraphics jpeg_turbo_static)
target_link_options(dngCreator PRIVATE "-Wl,-z,max-page-size=16384")

# JPEG XL encoder (libjxl, BSD-3-Clause; GPL-3.0 compatible, see NOTICE.md).
# Bundled by default: unless LIBJXL_SOURCE_DIR points at an existing full
# checkout (clone with --recurse-submodules; submodules carry
# highway/brotli/skcms), configure clones the pinned release below into
# the build tree (same network-at-configure discipline as the
# libjpeg-turbo FetchContent above). Encoder-only flags keep the per-ABI
# cost minimal; tools, tests, viewers, and plugins stay off.
#   cmake -DLIBJXL_SOURCE_DIR=<path to libjxl> ...   (reuse a checkout)
#   cmake -DRAWLENS_ENABLE_JXL=OFF ...                (offline builds)
# Source-only builds (-DRAWLENS_PREBUILT_NATIVE=OFF, e.g. F-Droid) skip
# the fetch like the Halide filters above unless LIBJXL_SOURCE_DIR is set.
# Without libjxl the jxlEncoder bridge still builds, but every encode call
# returns a "not bundled" error string that NativeJxlEncoder surfaces as
# an IOException (never a crash).
add_library(jxlEncoder SHARED "${CMAKE_CURRENT_SOURCE_DIR}/encoding/native_jxl_encoder.cpp")
target_link_libraries(jxlEncoder PRIVATE log)
target_link_options(jxlEncoder PRIVATE "-Wl,-z,max-page-size=16384")
option(RAWLENS_ENABLE_JXL "Bundle the libjxl JPEG XL encoder" ON)
set(LIBJXL_SOURCE_DIR "" CACHE PATH "Path to a libjxl checkout (with submodules) for JXL encoding")
# Resolved source: the user's explicit checkout, else the pinned fetch below.
# Kept in a private variable so a path derived in one configure can never be
# read back from the cache as if the user had chosen it.
set(_rawlens_jxl_src "${LIBJXL_SOURCE_DIR}")
# The pin is a normal variable on purpose: a CACHE STRING keeps whatever an
# existing build tree cached, so bumping it here would silently rebuild the old
# release. -DRAWLENS_LIBJXL_VERSION_OVERRIDE=<tag> selects another one.
set(RAWLENS_LIBJXL_VERSION_OVERRIDE "" CACHE STRING "Optional libjxl tag instead of the pinned release")
set(LIBJXL_VERSION "v0.13.0")  # keep equal to the third_party/libjxl submodule
if(NOT RAWLENS_LIBJXL_VERSION_OVERRIDE STREQUAL "")
    set(LIBJXL_VERSION "${RAWLENS_LIBJXL_VERSION_OVERRIDE}")
endif()
if(NOT RAWLENS_PREBUILT_NATIVE AND LIBJXL_SOURCE_DIR STREQUAL "")
    message(STATUS "RawLens: source-only build, JXL encoder not bundled (set LIBJXL_SOURCE_DIR to override)")
    set(RAWLENS_ENABLE_JXL OFF)
endif()
if(RAWLENS_ENABLE_JXL AND LIBJXL_SOURCE_DIR STREQUAL "")
    # Version-specific checkout: an existing clone is reused only for the same
    # pin, so bumping LIBJXL_VERSION always fetches the new release instead of
    # silently rebuilding the old one from a cached build directory.
    set(_jxl_fetch_dir "${CMAKE_BINARY_DIR}/libjxl-src-${LIBJXL_VERSION}")
    if(NOT EXISTS "${_jxl_fetch_dir}/CMakeLists.txt")
        find_package(Git QUIET)
        if(GIT_FOUND)
            message(STATUS "RawLens: fetching libjxl ${LIBJXL_VERSION} with submodules")
            execute_process(
                COMMAND ${GIT_EXECUTABLE} clone --branch ${LIBJXL_VERSION} --depth 1
                    --recurse-submodules --shallow-submodules
                    https://github.com/libjxl/libjxl.git ${_jxl_fetch_dir}
                RESULT_VARIABLE _jxl_clone_result
                OUTPUT_QUIET ERROR_QUIET)
            if(NOT _jxl_clone_result EQUAL 0)
                message(WARNING "RawLens: libjxl fetch failed (offline?); JXL saves report not-bundled. "
                    "Set LIBJXL_SOURCE_DIR or -DRAWLENS_ENABLE_JXL=OFF to silence.")
                set(RAWLENS_ENABLE_JXL OFF)
            endif()
        else()
            message(WARNING "RawLens: git not found, JXL encoder not bundled. "
                "Set LIBJXL_SOURCE_DIR or -DRAWLENS_ENABLE_JXL=OFF to silence.")
            set(RAWLENS_ENABLE_JXL OFF)
        endif()
    endif()
    if(RAWLENS_ENABLE_JXL)
        set(_rawlens_jxl_src ${_jxl_fetch_dir})
    endif()
endif()
if(RAWLENS_ENABLE_JXL AND NOT _rawlens_jxl_src STREQUAL "")
    if(NOT EXISTS "${_rawlens_jxl_src}/CMakeLists.txt")
        message(FATAL_ERROR "libjxl source has no CMakeLists.txt: ${_rawlens_jxl_src}")
    endif()
    # Tests stay off with the rest: googletest discovery executes the
    # test binaries at build time, which cannot run under an Android
    # cross-compile (host exec of arm64 objects fails the build).
    set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_TOOLS OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_FUZZERS OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_DOXYGEN OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_MANPAGES OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_VIEWERS OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_PLUGINS OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_DEVTOOLS OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_SKCMS ON CACHE BOOL "" FORCE)
    # sjpeg's vendored CMake references NDK cpufeatures sources that no
    # longer exist (NDK r27); jpegli is a JPEG codec we never call. Both
    # are tools-only codecs, unused by the still encoder.
    set(JPEGXL_ENABLE_SJPEG OFF CACHE BOOL "" FORCE)
    set(JPEGXL_ENABLE_JPEGLI OFF CACHE BOOL "" FORCE)
    message(STATUS "RawLens: building libjxl from ${_rawlens_jxl_src}")
    add_subdirectory("${_rawlens_jxl_src}" libjxl)
    target_compile_definitions(jxlEncoder PRIVATE RAWLENS_HAVE_LIBJXL)
    target_link_libraries(jxlEncoder PRIVATE jxl jxl_threads)
endif()

# Unified srvulkan compute backend: the SAME sources the desktop build
# compiles (tools/merge/sr-vulkan/src/main/cpp), referenced by path so the file
# is literally shared. Serves the app's VkRawSrProcessor through the
# com.matthew.rawlens.VulkanHub JNI facade (same package, same symbols).
set(SRVK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/merge/sr-vulkan/src/main/cpp")
if(EXISTS "${SRVK_DIR}/srvk_compute.cpp")
    add_library(srvulkan SHARED
        "${SRVK_DIR}/srvk_compute.cpp"
        "${SRVK_DIR}/srvk_resources.cpp"
        "${SRVK_DIR}/srvk_jni.cpp")
    target_include_directories(srvulkan PRIVATE "${SRVK_DIR}")
    target_compile_options(srvulkan PRIVATE -Wall -Wextra -Werror=return-type)
    find_library(SRVK_VULKAN_LIB vulkan REQUIRED)
    find_library(SRVK_LOG_LIB log REQUIRED)
    target_link_libraries(srvulkan PRIVATE ${SRVK_VULKAN_LIB} ${SRVK_LOG_LIB})
    set_target_properties(srvulkan PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_link_options(srvulkan PRIVATE "-Wl,-z,max-page-size=16384")
else()
    message(FATAL_ERROR "shared srvulkan sources not found at ${SRVK_DIR} (repo layout changed?)")
endif()

# Backend-independent learned RAW noise model (CPU only, no Vulkan/denoiser link).
add_library(rawLensNoise SHARED noise/noise_jni.cpp)
set_target_properties(rawLensNoise PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensNoise PRIVATE "-Wl,-z,max-page-size=16384")

# Highlight recovery with a small network (CPU only, portable; training and export in tools/models/highlight).
add_library(rawLensHighlight SHARED highlight/highlight_net.cpp highlight/highlight_jni.cpp)
target_compile_options(rawLensHighlight PRIVATE -O3 -Wall -Wextra)
set_target_properties(rawLensHighlight PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensHighlight PRIVATE "-Wl,-z,max-page-size=16384")

# Panorama stitcher (CPU only, portable; desktop check in tools/merge/pano).
add_library(rawLensPano SHARED pano/pano.cpp pano/pano_jni.cpp)
target_compile_options(rawLensPano PRIVATE -O3 -Wall -Wextra)
set_target_properties(rawLensPano PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensPano PRIVATE "-Wl,-z,max-page-size=16384")

# Single-frame RAW-domain denoiser (Vulkan); SPIR-V in assets spirv/rawdn, built by tools/models/raw-denoise/vulkan/build.sh.
find_library(RAWDN_VULKAN_LIB vulkan REQUIRED)
find_library(RAWDN_LOG_LIB log REQUIRED)
find_library(RAWDN_ANDROID_LIB android REQUIRED)
add_library(rawLensRawDn SHARED rawdn/rawdn.cpp rawdn/rawdn_jni.cpp)
target_compile_options(rawLensRawDn PRIVATE -O2 -Wall -Wextra -Werror=return-type)
target_link_libraries(rawLensRawDn PRIVATE ${RAWDN_VULKAN_LIB} ${RAWDN_LOG_LIB} ${RAWDN_ANDROID_LIB})
set_target_properties(rawLensRawDn PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensRawDn PRIVATE "-Wl,-z,max-page-size=16384")

# APV 422-10 video encoder (Vulkan compute, RFC 9924). Encoder library in
# tools/video/apv-vk, referenced by path; SPIR-V in assets spirv/apv, built by
# tools/video/apv-vk/build_app_spv.sh.
set(APV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/video/apv-vk")
add_library(rawLensApv SHARED apv/apv_jni.cpp common/vulkan_pipeline_cache.cpp "${APV_DIR}/apv_encoder.cpp")
target_include_directories(rawLensApv PRIVATE "${APV_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(rawLensApv PRIVATE -O2 -Wall -Werror=return-type)
target_link_libraries(rawLensApv PRIVATE ${RAWDN_VULKAN_LIB} ${RAWDN_LOG_LIB} ${RAWDN_ANDROID_LIB})
set_target_properties(rawLensApv PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensApv PRIVATE "-Wl,-z,max-page-size=16384")

# CineForm (CFHD) 422-10 video encoder (Vulkan compute). Encoder library in
# tools/video/cfhd-vk, referenced by path; SPIR-V in assets spirv/cfhd, built by
# tools/video/cfhd-vk/build_app_spv.sh.
set(CFHD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/video/cfhd-vk")
add_library(rawLensCfhd SHARED cfhd/cfhd_jni.cpp common/vulkan_pipeline_cache.cpp "${CFHD_DIR}/cfhd_encoder.cpp" "${CFHD_DIR}/cfhd_ref.cpp")
target_include_directories(rawLensCfhd PRIVATE "${CFHD_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(rawLensCfhd PRIVATE -O2 -Wall -Werror=return-type)
target_link_libraries(rawLensCfhd PRIVATE ${RAWDN_VULKAN_LIB} ${RAWDN_LOG_LIB} ${RAWDN_ANDROID_LIB})
set_target_properties(rawLensCfhd PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensCfhd PRIVATE "-Wl,-z,max-page-size=16384")

# Capture sharpening (Vulkan): host around the vendored rawr::capture_sharpening.
add_library(rawLensSharpen SHARED capture_sharpening/sharpen_host.cpp)
target_compile_options(rawLensSharpen PRIVATE -Wall -Wextra -Werror=return-type)
target_link_libraries(rawLensSharpen PRIVATE ${RAWDN_VULKAN_LIB} ${RAWDN_LOG_LIB})
set_target_properties(rawLensSharpen PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(rawLensSharpen PRIVATE "-Wl,-z,max-page-size=16384")

# HDR+ burst merge (Vulkan): 1:1 port of the upstream merge_hdrplus recorder
# (itself a port of Burst Photo / hdr-plus-swift). SPIR-V comes from app
# assets (spirv/hdrplus/); see assets UPSTREAM.md + README for provenance.
add_library(hdrplus SHARED
    "${CMAKE_CURRENT_SOURCE_DIR}/hdrplus/hdrplus_host.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hdrplus/hdrplus_run.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hdrplus/hdrplus_jni.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/common/vulkan_pipeline_cache.cpp")
target_include_directories(hdrplus PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/hdrplus"
    "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(hdrplus PRIVATE -Wall -Wextra -Werror=return-type)
find_library(HDRPLUS_VULKAN_LIB vulkan REQUIRED)
find_library(HDRPLUS_LOG_LIB log REQUIRED)
find_library(HDRPLUS_ANDROID_LIB android REQUIRED)
target_link_libraries(hdrplus PRIVATE ${HDRPLUS_VULKAN_LIB} ${HDRPLUS_LOG_LIB} ${HDRPLUS_ANDROID_LIB})
set_target_properties(hdrplus PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_link_options(hdrplus PRIVATE "-Wl,-z,max-page-size=16384")

# Pinned TinyDNG v3 writer. The app supplies Camera2 metadata as checked TIFF fields.
set(TINYDNG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/deps/tinydng")
add_library(tinydng_v3 STATIC
    ${TINYDNG_DIR}/tinydng_api.c ${TINYDNG_DIR}/tinydng_io.c
    ${TINYDNG_DIR}/tinydng_tiff.c ${TINYDNG_DIR}/tinydng_dng.c
    ${TINYDNG_DIR}/tinydng_codec.c ${TINYDNG_DIR}/tinydng_write.c
    ${TINYDNG_DIR}/tinydng_psd.c ${TINYDNG_DIR}/tinydng_psd_write.c
    ${TINYDNG_DIR}/tiny_dng_ljpeg92_v2.c)
target_include_directories(tinydng_v3 PUBLIC ${TINYDNG_DIR})
target_compile_features(tinydng_v3 PUBLIC c_std_11)
target_include_directories(tinydng_v3 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/dng_import")
target_link_libraries(tinydng_v3 PUBLIC z)
target_compile_definitions(tinydng_v3 PRIVATE
    TINYDNG_NO_BASELINE_JPEG TINYDNG_NO_PSD TINYDNG_DISABLE_THREADS)
# Camera package spoof: hidden-API exemption (PackageSpoof.kt).
add_library(rawLensHiddenApi SHARED common/hidden_api_jni.cpp)
target_link_libraries(rawLensHiddenApi PRIVATE log)
target_link_options(rawLensHiddenApi PRIVATE "-Wl,-z,max-page-size=16384")

add_library(rawLensDng SHARED dng/tinydng_jni.cpp dng_import/dng_import_jni.cpp)
target_link_libraries(rawLensDng PRIVATE tinydng_v3)
target_link_options(rawLensDng PRIVATE "-Wl,-z,max-page-size=16384")
# JXL-compressed DNG strips reuse the libjxl wired above for the still
# encoder; without it the JXL DNG path reports "needs a libjxl build".
if(TARGET jxl)
    target_compile_definitions(rawLensDng PRIVATE RAWLENS_IMPORT_JXL)
    target_compile_definitions(tinydng_v3 PRIVATE TINYDNG_HAVE_JXL)
    target_link_libraries(tinydng_v3 PUBLIC jxl jxl_threads)
endif()

# sr-pipeline native backend (tools/merge/sr-pipeline): Vulkan compute context +
# merge-accumulate dispatch + unified TinyDNG v3 DNG writer, exposed to
# Kotlin through SrpBridge. The module builds its own srp_tinydng_v3 static
# lib from these same vendored sources, so desktop and Android emit
# identical DNG files.
add_subdirectory("../../../../tools/merge/sr-pipeline/src/main/cpp" srpipeline)

# LK-R Lite v2 burst super-resolution, front end (tools/merge/lkr-lite, replaced tools/lkr-pipeline on
# 2026-11-14): builds liblkrpipeline.so with the same JNI symbols, so LkrBridge is unchanged.
# Links srpipeline for the shared Vulkan context / DNG I/O.
add_subdirectory("../../../../tools/merge/lkr-lite/src/main/cpp" lkrlite)
# LK-R Lite v2 tile solver (tools/merge/lkr-v2, 2026-12-18): joins liblkrpipeline, replaces Lite's solver at 1x and 2x (LkrBridge.nativeSetV2).
include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/merge/lkr-v2/app.cmake")
# MFSRv2 (tools/merge/mfsrv2, Mfsrv2Merge.kt): libmfsrv2.so, 64-bit only (whole-frame buffers).
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/merge/mfsrv2/app.cmake")
endif()

# Cinematic RAW Studio (.CRAW) RAW video / burst container (vendored,
# Apache-2.0; see third_party/craw/SOURCE.md, refresh with tools/video/sync_craw.sh).
# Encoder and decoder are separate libraries: they are independent
# implementations of the spec and share type names.
set(CRAW_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/craw")
include("${CMAKE_CURRENT_SOURCE_DIR}/craw/craw_fd_writer.cmake")
add_library(rawLensCraw SHARED
    ${CRAW_DIR}/encoder/src/AutoCodec.cpp
    ${CRAW_DIR}/encoder/src/Encoder.cpp
    ${CRAW_DIR}/encoder/src/Noise.cpp
    ${CRAW_DIR}/encoder/src/Dense.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/craw-fd/src/Writer.cpp
    craw/craw_payload_jni.cpp
    craw/craw_preview_jni.cpp
    craw/raw_lite_jni.cpp
    craw/craw_writer_jni.cpp)
target_include_directories(rawLensCraw PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/craw-fd/include"
    "${CRAW_DIR}/encoder/include" "${CRAW_DIR}/encoder/src")
add_library(rawLensCrawReader SHARED
    ${CRAW_DIR}/decoder/src/Decoder.cpp
    ${CRAW_DIR}/decoder/src/Dense.cpp
    ${CRAW_DIR}/decoder/src/Reader.cpp
    craw/craw_reader_jni.cpp)
target_include_directories(rawLensCrawReader PRIVATE "${CRAW_DIR}/decoder/include")
# As upstream: no fused multiply-add in the weight fit, so every build writes the same bytes.
set_source_files_properties(${CRAW_DIR}/encoder/src/Dense.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
foreach(craw_lib rawLensCraw rawLensCrawReader)
    set_target_properties(${craw_lib} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
    target_compile_options(${craw_lib} PRIVATE -O3)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        target_compile_options(${craw_lib} PRIVATE -march=armv8-a+crc)
    elseif(ANDROID_ABI STREQUAL "armeabi-v7a")
        target_compile_options(${craw_lib} PRIVATE -mfpu=neon)
    endif()
    target_link_libraries(${craw_lib} PRIVATE log)
    target_link_options(${craw_lib} PRIVATE "-Wl,-z,max-page-size=16384")
endforeach()

# BGU viewfinder spike: JNI bridge to Halide AOT filters. The .a archives are
# prebuilt per ABI by tools/gpu/halide/build_aot.sh and checked in (ncnn precedent).
# Source-only builds skip this library; BguSpike/BguFit/BguLook report
# unavailable and the viewfinder fails over to the legacy engine.
if(RAWLENS_PREBUILT_NATIVE)
set(BGU_FILTER_LIB "${CMAKE_CURRENT_SOURCE_DIR}/halide/filters/${ANDROID_ABI}/bgu_spike_downsample.a")
if(NOT EXISTS "${BGU_FILTER_LIB}")
    message(FATAL_ERROR "Halide spike filter missing for ${ANDROID_ABI}; run tools/gpu/halide/build_aot.sh")
endif()
add_library(halide_bgu_spike STATIC IMPORTED GLOBAL)
set_target_properties(halide_bgu_spike PROPERTIES IMPORTED_LOCATION "${BGU_FILTER_LIB}")
set(BGU_FIT_LIB "${CMAKE_CURRENT_SOURCE_DIR}/halide/filters/${ANDROID_ABI}/bgu_fit.a")
if(NOT EXISTS "${BGU_FIT_LIB}")
    message(FATAL_ERROR "Halide fit filter missing for ${ANDROID_ABI}; run tools/gpu/halide/build_aot.sh")
endif()
add_library(halide_bgu_fit STATIC IMPORTED GLOBAL)
set_target_properties(halide_bgu_fit PROPERTIES IMPORTED_LOCATION "${BGU_FIT_LIB}")
set(BGU_LOOK_LIB "${CMAKE_CURRENT_SOURCE_DIR}/halide/filters/${ANDROID_ABI}/bgu_look.a")
if(NOT EXISTS "${BGU_LOOK_LIB}")
    message(FATAL_ERROR "Halide look filter missing for ${ANDROID_ABI}; run tools/gpu/halide/build_aot.sh")
endif()
add_library(halide_bgu_look STATIC IMPORTED GLOBAL)
set_target_properties(halide_bgu_look PROPERTIES IMPORTED_LOCATION "${BGU_LOOK_LIB}")
add_library(rawLensBgu SHARED bgu/halide_bgu_jni.cpp bgu/halide_bgu_fit_jni.cpp bgu/halide_bgu_look_jni.cpp)
target_include_directories(rawLensBgu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rawLensBgu PRIVATE halide_bgu_spike halide_bgu_fit halide_bgu_look log)
target_link_options(rawLensBgu PRIVATE "-Wl,-z,max-page-size=16384")
else()
# Source-only builds: same rawLensBgu JNI surface on the portable C++
# filters (bgu_cpu.cpp, Halide parity: tools/gpu/halide/check_bgu_cpu.sh).
add_library(rawLensBgu SHARED bgu/bgu_cpu_jni.cpp bgu/bgu_cpu.cpp)
target_include_directories(rawLensBgu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(rawLensBgu PRIVATE -O3)
target_link_libraries(rawLensBgu PRIVATE log)
target_link_options(rawLensBgu PRIVATE "-Wl,-z,max-page-size=16384")
message(STATUS "rawlens: source-only build, rawLensBgu on portable C++ filters")
endif()

# HDR+ motion meter: JNI bridge to the Halide AOT meter filter (same
# prebuilt-archive discipline as BGU). Zero-copy direct buffers; the
# Kotlin meter stays as the fallback when this library is absent.
if(RAWLENS_PREBUILT_NATIVE)
set(METER_FILTER_LIB "${CMAKE_CURRENT_SOURCE_DIR}/halide/filters/${ANDROID_ABI}/hdrplus_meter.a")
if(NOT EXISTS "${METER_FILTER_LIB}")
    message(FATAL_ERROR "Halide meter filter missing for ${ANDROID_ABI}; run tools/gpu/halide/build_aot.sh")
endif()
add_library(halide_hdrplus_meter STATIC IMPORTED GLOBAL)
set_target_properties(halide_hdrplus_meter PROPERTIES IMPORTED_LOCATION "${METER_FILTER_LIB}")
add_library(rawLensHdrMeter SHARED meters/halide_meter_jni.cpp)
target_include_directories(rawLensHdrMeter PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rawLensHdrMeter PRIVATE halide_hdrplus_meter log)
target_link_options(rawLensHdrMeter PRIVATE "-Wl,-z,max-page-size=16384")
else()
message(STATUS "rawlens: source-only build, rawLensHdrMeter skipped")
endif()

# Fused scope+meter sampler: JNI bridge to the Halide AOT scope_meter
# filter (same prebuilt-archive discipline). Zero-copy direct buffers;
# the Kotlin samplers stay as the fallback when this library is absent.
if(RAWLENS_PREBUILT_NATIVE)
set(SCOPE_FILTER_LIB "${CMAKE_CURRENT_SOURCE_DIR}/halide/filters/${ANDROID_ABI}/scope_meter.a")
if(NOT EXISTS "${SCOPE_FILTER_LIB}")
    message(FATAL_ERROR "Halide scope filter missing for ${ANDROID_ABI}; run tools/gpu/halide/build_aot.sh")
endif()
add_library(halide_scope_meter STATIC IMPORTED GLOBAL)
set_target_properties(halide_scope_meter PROPERTIES IMPORTED_LOCATION "${SCOPE_FILTER_LIB}")
add_library(rawLensScopeMeter SHARED meters/halide_scope_jni.cpp)
target_include_directories(rawLensScopeMeter PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(rawLensScopeMeter PRIVATE halide_scope_meter log)
target_link_options(rawLensScopeMeter PRIVATE "-Wl,-z,max-page-size=16384")
else()
message(STATUS "rawlens: source-only build, rawLensScopeMeter skipped")
endif()

# Zero-copy viewfinder: EGL import bridge, the Vulkan superpixel compute
# module (import HAL RAW -> RGBA8 superpixel export buffer), and the NEON CPU
# fallback sampler (fast native replacement for the old Kotlin copy).
add_library(rawLensVfEgl SHARED viewfinder/vf_egl_jni.cpp viewfinder/vf_vulkan_vf.cpp viewfinder/vf_cpu_neon.cpp common/vulkan_pipeline_cache.cpp bgu/bgu_slice_cpu.cpp)
# NOTE: viewfinder/dual_raw_vulkan.cpp textually includes vf_vulkan_vf.cpp, so it
# needs every translation unit the viewfinder module uses.
add_library(rawLensDualRaw SHARED viewfinder/dual_raw_vulkan.cpp common/vulkan_pipeline_cache.cpp)
target_link_libraries(rawLensDualRaw PRIVATE android log vulkan)
target_link_options(rawLensDualRaw PRIVATE "-Wl,-z,max-page-size=16384")
target_link_libraries(rawLensVfEgl PRIVATE EGL GLESv2 android log vulkan)
target_link_options(rawLensVfEgl PRIVATE "-Wl,-z,max-page-size=16384")
# armeabi-v7a needs an explicit NEON FPU for the arm_neon.h path; arm64 has
# NEON unconditionally and x86 emulators take the scalar tier in the same file.
if(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(rawLensVfEgl PRIVATE -mfpu=neon)
endif()

# RAW Video (.craw) temporal 4x4 DCT denoiser: own Vulkan device (vf_rawdct.comp).
add_library(rawLensRawDct SHARED rawdct/raw_dct_vulkan.cpp)
target_link_libraries(rawLensRawDct PRIVATE android log vulkan)
target_link_options(rawLensRawDct PRIVATE "-Wl,-z,max-page-size=16384")

# Release optimization for every first-party target defined above:
# -O3 (overriding any target-local -O2; the last -O flag wins) plus
# link-time optimization where the toolchain supports it. Imported
# prebuilt archives are skipped: they carry no LLVM bitcode to inline
# across, and forcing IPO on them errors out. Vendored subdirectory
# builds (libjxl and friends) keep their upstream flags.
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    # Thin LTO via explicit flags: CMake's IPO probe links its test
    # binary with -fuse-ld=gold, which NDK r27 no longer ships, so
    # check_ipo_supported always fails here even though clang/LLD
    # thin LTO works.
    get_property(_rawlens_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_t IN LISTS _rawlens_targets)
        get_target_property(_imported ${_t} IMPORTED)
        get_target_property(_type ${_t} TYPE)
        if(_imported OR NOT _type MATCHES "^(SHARED|STATIC|MODULE|OBJECT)_LIBRARY$")
            continue()
        endif()
        target_compile_options(${_t} PRIVATE -O3 -flto=thin)
        target_link_options(${_t} PRIVATE -flto=thin)
    endforeach()
endif()

# Byte-identical RAWR capture sharpening, with its embedded SPIR-V build.
find_program(GLSLC NAMES glslc
    HINTS "${ANDROID_NDK}/shader-tools/darwin-x86_64"
          "${ANDROID_NDK}/shader-tools/linux-x86_64"
          "${ANDROID_NDK}/shader-tools/windows-x86_64"
    REQUIRED)
add_subdirectory(capture_sharpening/capture_sharpening)
target_link_libraries(rawLensSharpen PRIVATE rawr::capture_sharpening)

# HGF-U learned remosaic for Quad / 4x4 block CFAs (tools/demosaic/hgf/gpu/gen_app_u.py writes the shaders).
file(GLOB HGFU_SHADERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hgfu/shaders/*.comp")
set(HGFU_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/hgfu")
file(MAKE_DIRECTORY "${HGFU_GENERATED}")
add_custom_command(OUTPUT "${HGFU_GENERATED}/hgfu_spv.h"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/hgfu/embed_spv.py" "${GLSLC}" "${HGFU_GENERATED}/hgfu_spv.h"
    DEPENDS ${HGFU_SHADERS} "${CMAKE_CURRENT_SOURCE_DIR}/hgfu/embed_spv.py"
    VERBATIM)
add_library(rawLensHgfu STATIC hgfu/hgfu.cpp "${HGFU_GENERATED}/hgfu_spv.h")
target_compile_features(rawLensHgfu PRIVATE cxx_std_17)
target_compile_options(rawLensHgfu PRIVATE -O3 -fvisibility=hidden)
target_include_directories(rawLensHgfu PRIVATE "${HGFU_GENERATED}")
target_link_libraries(rawLensHgfu PUBLIC vulkan)
target_link_libraries(rawLensFullSizeRaw PRIVATE rawLensHgfu)
target_link_libraries(rawLensLapis PRIVATE rawLensHgfu)

# Coherent video MHC green prepass: source -> pinned NDK SPIR-V -> native
# constant. Building from source cannot silently reuse a stale blob.
set(MHC_GREEN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../assets/shaders/vf/vf_mhc_green.comp")
set(MHC_GREEN_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/mhc-green")
file(MAKE_DIRECTORY "${MHC_GREEN_GENERATED}")
add_custom_command(OUTPUT "${MHC_GREEN_GENERATED}/vf_mhc_green_spv.h"
    COMMAND "${GLSLC}" --target-env=vulkan1.1 -fshader-stage=compute "${MHC_GREEN_SOURCE}" -o "${MHC_GREEN_GENERATED}/vf_mhc_green.spv"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py" "${MHC_GREEN_GENERATED}/vf_mhc_green.spv" "${MHC_GREEN_GENERATED}/vf_mhc_green_spv.h"
    DEPENDS "${MHC_GREEN_SOURCE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py"
    VERBATIM)
# DualGreen video demosaic prepass (vf_dualgreen.comp), same recipe.
set(DUALGREEN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/../assets/shaders/vf/vf_dualgreen.comp")
add_custom_command(OUTPUT "${MHC_GREEN_GENERATED}/vf_dualgreen_spv.h"
    COMMAND "${GLSLC}" --target-env=vulkan1.1 -fshader-stage=compute "${DUALGREEN_SOURCE}" -o "${MHC_GREEN_GENERATED}/vf_dualgreen.spv"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py" "${MHC_GREEN_GENERATED}/vf_dualgreen.spv" "${MHC_GREEN_GENERATED}/vf_dualgreen_spv.h" kDualGreenSpv
    DEPENDS "${DUALGREEN_SOURCE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py"
    VERBATIM)
# Its inner-area pass again, flattened by the optimizer, for Adreno 6xx (dgGreenInterior).
add_custom_command(OUTPUT "${MHC_GREEN_GENERATED}/vf_dualgreen_flat_spv.h"
    COMMAND "${GLSLC}" -O -DDG_FLAT_PATH=1 --target-env=vulkan1.1 -fshader-stage=compute "${DUALGREEN_SOURCE}" -o "${MHC_GREEN_GENERATED}/vf_dualgreen_flat.spv"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py" "${MHC_GREEN_GENERATED}/vf_dualgreen_flat.spv" "${MHC_GREEN_GENERATED}/vf_dualgreen_flat_spv.h" kDualGreenFlatSpv
    DEPENDS "${DUALGREEN_SOURCE}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../../tools/demosaic/mhc-highlights/embed_spirv.py"
    VERBATIM)
add_custom_target(rawLensMhcGreenSpirv DEPENDS "${MHC_GREEN_GENERATED}/vf_mhc_green_spv.h" "${MHC_GREEN_GENERATED}/vf_dualgreen_spv.h" "${MHC_GREEN_GENERATED}/vf_dualgreen_flat_spv.h")
foreach(_mhc_target rawLensVfEgl rawLensDualRaw)
    add_dependencies(${_mhc_target} rawLensMhcGreenSpirv)
    target_include_directories(${_mhc_target} PRIVATE "${MHC_GREEN_GENERATED}")
endforeach()

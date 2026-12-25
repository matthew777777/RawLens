# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.22)
project(cameraprobe CXX)
add_library(cameraprobe SHARED native_tags.cpp raw_buffer.cpp)
target_compile_features(cameraprobe PRIVATE cxx_std_17)
target_link_libraries(cameraprobe android camera2ndk nativewindow)
target_link_options(cameraprobe PRIVATE -Wl,-z,max-page-size=16384)
# RawLens's own hidden-API exemption for PackageSpoof.kt.
add_library(rawLensHiddenApi SHARED ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../app/src/main/cpp/common/hidden_api_jni.cpp)
target_link_libraries(rawLensHiddenApi PRIVATE log)
target_link_options(rawLensHiddenApi PRIVATE -Wl,-z,max-page-size=16384)
# RawLens's own lossless video encoder, for the recording test: the same files and flags as the app.
set(APP_CPP "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../app/src/main/cpp")
set(CRAW_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../third_party/craw")
include("${APP_CPP}/craw/craw_fd_writer.cmake")
add_library(rawLensCraw SHARED
    ${CRAW_DIR}/encoder/src/AutoCodec.cpp
    ${CRAW_DIR}/encoder/src/Encoder.cpp
    ${CRAW_DIR}/encoder/src/Noise.cpp
    ${CRAW_DIR}/encoder/src/Dense.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/craw-fd/src/Writer.cpp
    ${APP_CPP}/craw/craw_payload_jni.cpp
    ${APP_CPP}/craw/craw_writer_jni.cpp)
target_include_directories(rawLensCraw PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/craw-fd/include"
    "${CRAW_DIR}/encoder/include" "${CRAW_DIR}/encoder/src")
set_source_files_properties(${CRAW_DIR}/encoder/src/Dense.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_target_properties(rawLensCraw PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
target_compile_options(rawLensCraw PRIVATE -O3)
if(ANDROID_ABI STREQUAL "arm64-v8a")
    target_compile_options(rawLensCraw PRIVATE -march=armv8-a+crc)
elseif(ANDROID_ABI STREQUAL "armeabi-v7a")
    target_compile_options(rawLensCraw PRIVATE -mfpu=neon)
endif()
target_link_libraries(rawLensCraw PRIVATE log)
target_link_options(rawLensCraw PRIVATE "-Wl,-z,max-page-size=16384")

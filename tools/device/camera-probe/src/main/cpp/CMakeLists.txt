# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.22)
project(cameraprobe CXX)
add_library(cameraprobe SHARED native_tags.cpp)
target_compile_features(cameraprobe PRIVATE cxx_std_17)
target_link_libraries(cameraprobe camera2ndk)
target_link_options(cameraprobe PRIVATE -Wl,-z,max-page-size=16384)

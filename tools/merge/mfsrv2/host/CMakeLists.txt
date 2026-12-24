# SPDX-License-Identifier: Apache-2.0
# MFSRv2 desktop/Android CLI build (M0 spike S1). One shader source tree; SPIR-V emitted into
# ${CMAKE_BINARY_DIR}/spv (desktop debug dir; Android pushes the same dir in the spike).
cmake_minimum_required(VERSION 3.20)
project(mfsrv2 CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(MFSRV2_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)
find_package(Vulkan REQUIRED)
if(APPLE)                                   # the SDK's loader has an @rpath install name
  get_filename_component(_vkdir ${Vulkan_LIBRARY} DIRECTORY)
  set(CMAKE_BUILD_RPATH ${_vkdir})
endif()

add_library(mfsrv2_framework STATIC
  ${MFSRV2_ROOT}/src/main/cpp/framework/vk_context.cpp
  ${MFSRV2_ROOT}/src/main/cpp/framework/compute.cpp ${MFSRV2_ROOT}/src/main/cpp/framework/memory_pool.cpp)
target_link_libraries(mfsrv2_framework PUBLIC Vulkan::Vulkan)
target_compile_options(mfsrv2_framework PRIVATE -Wall -Wextra -Wno-missing-field-initializers)

add_executable(mfsrv2_s1 ${MFSRV2_ROOT}/src/main/cpp/spike/s1_spike.cpp)
target_link_libraries(mfsrv2_s1 PRIVATE mfsrv2_framework)

# M2 pipeline nodes: C++ twins (cpu/nodes.hpp) and Vulkan nodes, checked against python/fixtures
add_executable(mfsrv2_nodes ${MFSRV2_ROOT}/src/main/cpp/tools/nodes_main.cpp)
target_link_libraries(mfsrv2_nodes PRIVATE mfsrv2_framework)
target_compile_options(mfsrv2_nodes PRIVATE -Wall -Wextra -Wno-missing-field-initializers -ffp-contract=off)

# Shaders: compiled on the host (glslangValidator, vulkan1.1 target env, no -O: spirv-opt
# level is a per-shader A/B gate per plan section 9).
find_program(GLSLANG glslangValidator REQUIRED)
file(GLOB MFSRV2_SPIKE_SHADERS ${MFSRV2_ROOT}/shaders/spike/*.comp ${MFSRV2_ROOT}/shaders/nodes/*.comp)
file(GLOB MFSRV2_INCLUDES CONFIGURE_DEPENDS ${MFSRV2_ROOT}/shaders/spike/*.glsl ${MFSRV2_ROOT}/shaders/nodes/*.glsl)
set(SPV_OUT ${CMAKE_BINARY_DIR}/spv)
set(SPV_FILES)
foreach(src ${MFSRV2_SPIKE_SHADERS})
  get_filename_component(n ${src} NAME_WE)
  set(o ${SPV_OUT}/${n}.spv)
  set(env vulkan1.1)
  if(n MATCHES "qcom|bmprobe")   # VK_QCOM_image_processing needs SPIR-V 1.4+; loaded only where the device has it
    set(env vulkan1.2)
  endif()
  add_custom_command(OUTPUT ${o}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SPV_OUT}
    COMMAND ${GLSLANG} -V --target-env ${env} -o ${o} ${src}
    DEPENDS ${src} ${MFSRV2_INCLUDES}
    COMMENT "SPIR-V ${n}" VERBATIM)
  list(APPEND SPV_FILES ${o})
endforeach()
add_custom_target(mfsrv2_spv ALL DEPENDS ${SPV_FILES})

# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Desktop Vulkan for the HDR+ tools. macOS: the LunarG SDK loader with the KosmicKrisp driver (not MoltenVK);
# the ICD path is compiled in and used unless VK_DRIVER_FILES is already set. SDK: $VULKAN_SDK, else the
# newest ~/VulkanSDK/*/macOS.
function(hdrplus_link_vulkan target)
    if(NOT APPLE)
        find_package(Vulkan REQUIRED)
        target_link_libraries(${target} PRIVATE Vulkan::Vulkan)
        return()
    endif()
    set(sdk "$ENV{VULKAN_SDK}")
    if(NOT sdk)
        file(GLOB sdks "$ENV{HOME}/VulkanSDK/*/macOS")
        list(SORT sdks COMPARE NATURAL)
        list(POP_BACK sdks sdk)
    endif()
    set(icd "${sdk}/share/vulkan/icd.d/libkosmickrisp_icd.json")
    if(NOT EXISTS "${sdk}/lib/libvulkan.dylib" OR NOT EXISTS "${icd}")
        message(FATAL_ERROR "Vulkan SDK with KosmicKrisp not found at '${sdk}' (set VULKAN_SDK)")
    endif()
    target_include_directories(${target} PRIVATE "${sdk}/include")
    target_link_libraries(${target} PRIVATE "${sdk}/lib/libvulkan.dylib")
    set_target_properties(${target} PROPERTIES BUILD_RPATH "${sdk}/lib")
    target_compile_definitions(${target} PRIVATE HDRPLUS_ICD="${icd}")
endfunction()

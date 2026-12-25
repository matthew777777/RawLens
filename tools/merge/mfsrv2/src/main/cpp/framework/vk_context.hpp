// SPDX-License-Identifier: Apache-2.0
// MFSRv2 framework (M0 spike S1): minimal Kompute-shaped compute backend over plain Vulkan.
// Shapes mirror PhotonCamera's framework/kompute (ComputeContext / nodes / sequences /
// GpuTimings) as an API pattern only; no PhotonCamera or Kompute code is copied.
#pragma once

#include "memory_pool.hpp"

#include <memory>
#include <vulkan/vulkan.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mfsrv2 {

#define MFSRV2_VK(expr)                                                     \
    do {                                                                    \
        VkResult r_ = (expr);                                               \
        if (r_ != VK_SUCCESS) ::mfsrv2::vkFail(#expr, r_, __FILE__, __LINE__); \
    } while (0)

[[noreturn]] void vkFail(const char* expr, VkResult r, const char* file, int line);

// Probed device capabilities. Everything optional is a probe result, never an assumption (§9).
struct DeviceCaps {
    std::string deviceName;
    std::string driverName;
    std::string driverInfo;
    uint32_t vendorId = 0, deviceId = 0, apiVersion = 0, driverVersion = 0;
    uint8_t pipelineCacheUUID[VK_UUID_SIZE] = {};
    float timestampPeriodNs = 0.f;
    bool timestampsCompute = false;
    bool portabilitySubset = false;  // must be enabled when listed; never relied upon
    bool shaderFloat16 = false;
    bool storageBuffer16 = false;   // storageBuffer16BitAccess
    bool shaderInt16 = false;
    bool subgroupArith = false;
    uint32_t subgroupSize = 0;
    bool wide16 = false;                        // subgroups of 64 or more: four tiles of 16 threads per group (lanes.glsl)
    uint32_t maxSharedBytes = 0;
    uint32_t maxWgInvocations = 0;
    uint32_t maxStorageBufferRange = 0;
    uint32_t maxStorageImages = 0, maxStorageBuffers = 0;   // per shader
    bool extendedFormats = false;               // shaderStorageImageExtendedFormats: r16f, rg16f, r16, rgba16 images
    uint64_t deviceLocalHostVisibleHeap = 0;  // 0 = discrete-style memory
    bool rgba16fStorageImage = false;
    // VK_QCOM_image_processing block matching (Adreno 740+): R16_UNORM textures matched in the texture unit (fa_match_qcom)
    bool blockMatchR16 = false;
    bool blockMatch8 = false;                    // R8_UNORM only (the formats the spec lists): fa_match_qcom on 8-bit copies
    uint32_t blockMatchW = 0, blockMatchH = 0;   // maxBlockMatchRegion
};

// What the merge's shaders need beyond the Vulkan minimum (4 storage images, 4 storage buffers, no extra formats); test_device_needs.py
// counts it in the shaders.
constexpr uint32_t kNeedStorageImages = 7, kNeedStorageBuffers = 8;
// Why the merge cannot run on such a device, or nullptr. Without this check a driver may crash or give a broken picture.
inline const char* missingFor(const DeviceCaps& c) {
    if (c.maxStorageImages < kNeedStorageImages) return "too few storage images per shader";
    if (c.maxStorageBuffers < kNeedStorageBuffers) return "too few storage buffers per shader";
    if (!c.extendedFormats) return "no extended storage image formats";
    return nullptr;
}

class Context {
public:
    struct Options {
        int deviceIndex = -1;            // -1 = first compute-capable device
        std::string deviceNameMatch;     // substring match beats index
        std::string pipelineCachePath;   // empty = no disk cache
        bool enable16Bit = true;         // enable probed 16-bit features if all present
        bool validation = false;
        int priority = 0;                // system-wide queue priority: -1 low (where refused: sliceMs = 4), 0 default, 1 high
        double sliceMs = 0;              // > 0: no single submission longer than about this, so that the viewfinder and the
                                         // system UI get the GPU in between (Sequence::dispatch)
    };

    static std::vector<std::string> listDevices();
    explicit Context(const Options& opt);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical() const { return phys_; }
    VkDevice device() const { return dev_; }
    VkQueue queue() const { return queue_; }
    uint32_t queueFamily() const { return qfam_; }
    VkPipelineCache pipelineCache() const { return cache_; }
    VkCommandPool commandPool() const { return cmdPool_; }
    const DeviceCaps& caps() const { return caps_; }
    bool fp16Enabled() const { return fp16Enabled_; }
    double sliceMs() const { return opt_.sliceMs; }
    int priority() const { return priority_; }  // as granted
    std::string describe() const;

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags want,
                            VkMemoryPropertyFlags avoid = 0) const;
    MemoryPool& memory() { return *memory_; }
    std::vector<VkImageMemoryBarrier> newImages;       // layout changes not submitted yet (compute.cpp)
    bool hostVisible(uint32_t type) const;     // and coherent
    // The GPU stopped answering (Sequence::stuck). Nothing is waited for or destroyed any more: the driver may still use it, so it leaks.
    bool dead = false;
    static constexpr double kStuckMs = 30000;          // no submission here runs longer than a few seconds on the slowest phone
    bool hostCoherent(uint32_t type) const;
    // Atomic write (tmp + rename) keyed by vendor/device/driver/cache UUID.
    void savePipelineCache() const;

private:
    std::unique_ptr<MemoryPool> memory_;
    void probe();
    std::string cacheFileName() const;

    Options opt_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfam_ = 0;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    VkCommandPool cmdPool_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memProps_{};
    DeviceCaps caps_;
    int priority_ = 0;
    bool fp16Enabled_ = false;
};

}  // namespace mfsrv2

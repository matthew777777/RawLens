// SPDX-License-Identifier: Apache-2.0
#include "vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fatal.hpp"
#include <fstream>
#include <sstream>

namespace mfsrv2 {

void vkFail(const char* expr, VkResult r, const char* file, int line) {
    fatal(134, "Vulkan error %d in %s (%s:%d)", (int)r, expr, file, line);
}

namespace {

bool hasExt(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

std::vector<VkExtensionProperties> instanceExts() {
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, v.data());
    return v;
}

std::vector<VkExtensionProperties> deviceExts(VkPhysicalDevice p) {
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(p, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> v(n);
    vkEnumerateDeviceExtensionProperties(p, nullptr, &n, v.data());
    return v;
}

VkInstance makeInstance(bool validation) {
    auto exts = instanceExts();
    std::vector<const char*> en;
    VkInstanceCreateFlags flags = 0;
    // macOS: MoltenVK / KosmicKrisp may be portability drivers; enumerate them explicitly.
    if (hasExt(exts, VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)) {
        en.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
        flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    if (hasExt(exts, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME))
        en.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    std::vector<const char*> layers;
    if (validation) layers.push_back("VK_LAYER_KHRONOS_validation");

    uint32_t loaderApi = VK_API_VERSION_1_0;
    auto enumVer = (PFN_vkEnumerateInstanceVersion)vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion");
    if (enumVer) enumVer(&loaderApi);

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "mfsrv2";
    app.apiVersion = loaderApi >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.flags = flags;
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = (uint32_t)en.size();
    ci.ppEnabledExtensionNames = en.data();
    ci.enabledLayerCount = (uint32_t)layers.size();
    ci.ppEnabledLayerNames = layers.data();
    VkInstance inst = VK_NULL_HANDLE;
    MFSRV2_VK(vkCreateInstance(&ci, nullptr, &inst));
    return inst;
}

std::vector<VkPhysicalDevice> physicalDevices(VkInstance inst) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> v(n);
    vkEnumeratePhysicalDevices(inst, &n, v.data());
    return v;
}

int computeFamily(VkPhysicalDevice p) {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(p, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(p, &n, q.data());
    for (uint32_t i = 0; i < n; ++i)
        if (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) return (int)i;
    return -1;
}

}  // namespace

std::vector<std::string> Context::listDevices() {
    VkInstance inst = makeInstance(false);
    std::vector<std::string> out;
    for (auto p : physicalDevices(inst)) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(p, &pr);
        std::ostringstream s;
        s << pr.deviceName << " (api " << VK_VERSION_MAJOR(pr.apiVersion) << "."
          << VK_VERSION_MINOR(pr.apiVersion) << "." << VK_VERSION_PATCH(pr.apiVersion) << ")";
        out.push_back(s.str());
    }
    vkDestroyInstance(inst, nullptr);
    return out;
}

Context::Context(const Options& opt) : opt_(opt) {
    instance_ = makeInstance(opt.validation);
    auto devs = physicalDevices(instance_);
    if (devs.empty()) fatal(134, "no Vulkan devices");
    int pick = -1;
    for (size_t i = 0; i < devs.size(); ++i) {
        VkPhysicalDeviceProperties pr;
        vkGetPhysicalDeviceProperties(devs[i], &pr);
        if (computeFamily(devs[i]) < 0) continue;
        if (!opt.deviceNameMatch.empty()) {
            if (std::strstr(pr.deviceName, opt.deviceNameMatch.c_str())) { pick = (int)i; break; }
            continue;
        }
        if (opt.deviceIndex >= 0) { if ((int)i == opt.deviceIndex) { pick = (int)i; break; } continue; }
        if (pick < 0) pick = (int)i;  // no device-0 assumption beyond "first compute-capable"
    }
    if (pick < 0) fatal(134, "no matching compute device");
    phys_ = devs[pick];
    qfam_ = (uint32_t)computeFamily(phys_);
    vkGetPhysicalDeviceMemoryProperties(phys_, &memProps_);
    probe();
    if (const char* why = missingFor(caps_)) {
        vkDestroyInstance(instance_, nullptr);      // fatal may throw, and then no destructor runs
        fatal(3, "%s: %s (images %u, buffers %u)", caps_.deviceName.c_str(), why, caps_.maxStorageImages, caps_.maxStorageBuffers);
    }

    auto dexts = deviceExts(phys_);
    std::vector<const char*> en;
    if (caps_.portabilitySubset) en.push_back("VK_KHR_portability_subset");
    const bool api12 = caps_.apiVersion >= VK_API_VERSION_1_2;
    if (!api12) {
        if (hasExt(dexts, VK_KHR_16BIT_STORAGE_EXTENSION_NAME)) en.push_back(VK_KHR_16BIT_STORAGE_EXTENSION_NAME);
        if (hasExt(dexts, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME)) en.push_back(VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME);
        if (hasExt(dexts, VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME))
            en.push_back(VK_KHR_STORAGE_BUFFER_STORAGE_CLASS_EXTENSION_NAME);
    }

    // VK_QCOM_image_processing block matching: opt-in (MFSRV2_QCOM=1). FTL 2026-12-21: R8 only, align no faster, image 72 dB off plain.
    VkPhysicalDeviceImageProcessingFeaturesQCOM ipf{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_FEATURES_QCOM};
    if (hasExt(dexts, VK_QCOM_IMAGE_PROCESSING_EXTENSION_NAME) && api12 && std::getenv("MFSRV2_QCOM")) {
        VkPhysicalDeviceFeatures2 q2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        q2.pNext = &ipf;
        vkGetPhysicalDeviceFeatures2(phys_, &q2);
        VkPhysicalDeviceImageProcessingPropertiesQCOM ipp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_PROCESSING_PROPERTIES_QCOM};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &ipp;
        vkGetPhysicalDeviceProperties2(phys_, &p2);
        VkFormatProperties3 f3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        const bool ff2 = caps_.apiVersion >= VK_API_VERSION_1_3 || hasExt(dexts, VK_KHR_FORMAT_FEATURE_FLAGS_2_EXTENSION_NAME);
        if (ff2) fp2.pNext = &f3;
        vkGetPhysicalDeviceFormatProperties2(phys_, VK_FORMAT_R16_UNORM, &fp2);
        const bool fmt = ff2 && (f3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM);
        VkFormatProperties3 g3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 gp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        if (ff2) gp2.pNext = &g3;
        vkGetPhysicalDeviceFormatProperties2(phys_, VK_FORMAT_R8_UNORM, &gp2);
        const bool fmt8 = ff2 && (g3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_BLOCK_MATCHING_BIT_QCOM);
        std::fprintf(stderr, "qcom image processing: R8_UNORM block-match format %d\n", (int)fmt8);
        std::fprintf(stderr, "qcom image processing: blockMatch %d, R16_UNORM block-match format %d (ff2 %d), max region %ux%u\n",
                     (int)ipf.textureBlockMatch, (int)fmt, (int)ff2, ipp.maxBlockMatchRegion.width, ipp.maxBlockMatchRegion.height);
        if (ipf.textureBlockMatch && (fmt || fmt8) && ipp.maxBlockMatchRegion.width >= 4 && ipp.maxBlockMatchRegion.height >= 4) {
            caps_.blockMatchR16 = fmt && !std::getenv("MFSRV2_QCOM_FORCE8"), caps_.blockMatch8 = fmt8, caps_.blockMatchW = ipp.maxBlockMatchRegion.width, caps_.blockMatchH = ipp.maxBlockMatchRegion.height;
            en.push_back(VK_QCOM_IMAGE_PROCESSING_EXTENSION_NAME);
            ipf.textureSampleWeighted = ipf.textureBoxFilter = VK_FALSE;
        }
    }

    // FP16 ladder (§9): enable only if *all* needed bits probe true.
    fp16Enabled_ = opt.enable16Bit && caps_.shaderFloat16 && caps_.storageBuffer16;
    VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
    VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    if (fp16Enabled_) {
        f16.shaderFloat16 = VK_TRUE;
        s16.storageBuffer16BitAccess = VK_TRUE;
        f16.pNext = &s16;
        f2.pNext = &f16;
    }
    f2.features.shaderInt16 = caps_.shaderInt16 && fp16Enabled_ ? VK_TRUE : VK_FALSE;
    f2.features.shaderStorageImageExtendedFormats = caps_.extendedFormats;  // r16f, rg16f images
    if (caps_.blockMatchR16 || caps_.blockMatch8) { ipf.pNext = f2.pNext; f2.pNext = &ipf; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &f2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)en.size();
    dci.ppEnabledExtensionNames = en.data();
    VkDeviceQueueGlobalPriorityCreateInfoEXT gp{VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT};
    const char* gpExt = hasExt(dexts, "VK_KHR_global_priority") ? "VK_KHR_global_priority" : hasExt(dexts, "VK_EXT_global_priority") ? "VK_EXT_global_priority" : nullptr;
    VkResult made = VK_ERROR_UNKNOWN;
    if (opt.priority && gpExt) {
        gp.globalPriority = opt.priority < 0 ? VK_QUEUE_GLOBAL_PRIORITY_LOW_EXT : VK_QUEUE_GLOBAL_PRIORITY_HIGH_EXT;
        en.push_back(gpExt), qci.pNext = &gp;
        dci.enabledExtensionCount = (uint32_t)en.size(), dci.ppEnabledExtensionNames = en.data();
        made = vkCreateDevice(phys_, &dci, nullptr, &dev_);
        if (made == VK_SUCCESS) priority_ = opt.priority;
        else en.pop_back(), qci.pNext = nullptr, dci.enabledExtensionCount = (uint32_t)en.size(), dci.ppEnabledExtensionNames = en.data();
    }
    if (made != VK_SUCCESS) MFSRV2_VK(vkCreateDevice(phys_, &dci, nullptr, &dev_));
    if (opt.priority < 0 && priority_ == 0 && opt_.sliceMs <= 0) opt_.sliceMs = 4;  // no low priority here: short submissions instead
    // Adreno's kernel driver ends a submission that runs for about 2 s, and the merge then never came back (Adreno 6xx, D146).
    if (caps_.vendorId == 0x5143 && opt_.sliceMs <= 0 && !std::getenv("MFSRV2_NO_SLICE")) opt_.sliceMs = 250;
    vkGetDeviceQueue(dev_, qfam_, 0, &queue_);
    VkPhysicalDeviceProperties lim;
    vkGetPhysicalDeviceProperties(phys_, &lim);
    memory_ = std::make_unique<MemoryPool>(dev_, lim.limits.bufferImageGranularity);

    std::vector<char> blob;
    if (!opt.pipelineCachePath.empty()) {
        std::ifstream in(cacheFileName(), std::ios::binary);
        if (in) blob.assign(std::istreambuf_iterator<char>(in), {});
    }
    VkPipelineCacheCreateInfo pc{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pc.initialDataSize = blob.size();
    pc.pInitialData = blob.empty() ? nullptr : blob.data();
    if (vkCreatePipelineCache(dev_, &pc, nullptr, &cache_) != VK_SUCCESS) {
        pc.initialDataSize = 0;  // stale/foreign blob: start fresh
        pc.pInitialData = nullptr;
        MFSRV2_VK(vkCreatePipelineCache(dev_, &pc, nullptr, &cache_));
    }

    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp.queueFamilyIndex = qfam_;
    MFSRV2_VK(vkCreateCommandPool(dev_, &cp, nullptr, &cmdPool_));
}

Context::~Context() {
    if (dead) { (void)memory_.release(); return; }
    if (dev_) {
        vkDeviceWaitIdle(dev_);
        savePipelineCache();
        memory_.reset();
        vkDestroyCommandPool(dev_, cmdPool_, nullptr);
        vkDestroyPipelineCache(dev_, cache_, nullptr);
        vkDestroyDevice(dev_, nullptr);
    }
    if (instance_) vkDestroyInstance(instance_, nullptr);
}

bool Context::hostVisible(uint32_t type) const {
    VkPhysicalDeviceMemoryProperties m;
    vkGetPhysicalDeviceMemoryProperties(phys_, &m);
    return type < m.memoryTypeCount && (m.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
}

bool Context::hostCoherent(uint32_t type) const {
    return type < memProps_.memoryTypeCount && (memProps_.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
}

void Context::probe() {
    VkPhysicalDeviceProperties pr;
    vkGetPhysicalDeviceProperties(phys_, &pr);
    caps_.deviceName = pr.deviceName;
    caps_.vendorId = pr.vendorID;
    caps_.deviceId = pr.deviceID;
    caps_.apiVersion = pr.apiVersion;
    caps_.driverVersion = pr.driverVersion;
    std::memcpy(caps_.pipelineCacheUUID, pr.pipelineCacheUUID, VK_UUID_SIZE);
    caps_.timestampPeriodNs = pr.limits.timestampPeriod;
    caps_.maxSharedBytes = pr.limits.maxComputeSharedMemorySize;
    caps_.maxWgInvocations = pr.limits.maxComputeWorkGroupInvocations;
    caps_.maxStorageBufferRange = pr.limits.maxStorageBufferRange;
    caps_.maxStorageImages = std::min(pr.limits.maxPerStageDescriptorStorageImages, pr.limits.maxDescriptorSetStorageImages);
    caps_.maxStorageBuffers = std::min(pr.limits.maxPerStageDescriptorStorageBuffers, pr.limits.maxDescriptorSetStorageBuffers);
    VkPhysicalDeviceFeatures have;
    vkGetPhysicalDeviceFeatures(phys_, &have);
    caps_.extendedFormats = have.shaderStorageImageExtendedFormats;

    auto dexts = deviceExts(phys_);
    caps_.portabilitySubset = hasExt(dexts, "VK_KHR_portability_subset");
    const bool api11 = pr.apiVersion >= VK_API_VERSION_1_1;

    VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    VkPhysicalDeviceSubgroupProperties sg{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    bool haveDrv = pr.apiVersion >= VK_API_VERSION_1_2 || hasExt(dexts, VK_KHR_DRIVER_PROPERTIES_EXTENSION_NAME);
    p2.pNext = &sg;
    if (haveDrv) sg.pNext = &drv;
    if (api11) {
        vkGetPhysicalDeviceProperties2(phys_, &p2);
        caps_.subgroupSize = sg.subgroupSize;
        caps_.subgroupArith = (sg.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
                              (sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT);
        caps_.wide16 = caps_.subgroupArith && (sg.subgroupSize >= 64 || std::getenv("MFSRV2_WIDE")) &&
                       (sg.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) && !std::getenv("MFSRV2_NO_WIDE");
        if (haveDrv) { caps_.driverName = drv.driverName; caps_.driverInfo = drv.driverInfo; }

        VkPhysicalDeviceShaderFloat16Int8Features f16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDevice16BitStorageFeatures s16{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES};
        f16.pNext = &s16;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &f16;
        vkGetPhysicalDeviceFeatures2(phys_, &f2);
        caps_.shaderFloat16 = f16.shaderFloat16;
        caps_.storageBuffer16 = s16.storageBuffer16BitAccess;
        caps_.shaderInt16 = f2.features.shaderInt16;
    }

    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_, &n, q.data());
    caps_.timestampsCompute = q[qfam_].timestampValidBits > 0 && caps_.timestampPeriodNs > 0;

    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
        auto f = memProps_.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            auto h = memProps_.memoryTypes[i].heapIndex;
            caps_.deviceLocalHostVisibleHeap = std::max<uint64_t>(caps_.deviceLocalHostVisibleHeap,
                                                                  memProps_.memoryHeaps[h].size);
        }
    }
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(phys_, VK_FORMAT_R16G16B16A16_SFLOAT, &fp);
    caps_.rgba16fStorageImage = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
}

uint32_t Context::findMemoryType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
    for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i) {
        auto f = memProps_.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (f & want) == want && !(f & avoid)) return i;
    }
    return UINT32_MAX;
}

std::string Context::cacheFileName() const {
    std::ostringstream s;
    s << opt_.pipelineCachePath << "/mfsrv2_" << std::hex << caps_.vendorId << "_" << caps_.deviceId << "_"
      << caps_.driverVersion << "_";
    for (int i = 0; i < VK_UUID_SIZE; ++i) s << (int)caps_.pipelineCacheUUID[i];
    s << ".vkcache";
    return s.str();
}

void Context::savePipelineCache() const {
    if (opt_.pipelineCachePath.empty() || !cache_) return;
    size_t sz = 0;
    if (vkGetPipelineCacheData(dev_, cache_, &sz, nullptr) != VK_SUCCESS || sz == 0) return;
    std::vector<char> blob(sz);
    if (vkGetPipelineCacheData(dev_, cache_, &sz, blob.data()) != VK_SUCCESS) return;
    std::string fn = cacheFileName(), tmp = fn + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(blob.data(), (std::streamsize)sz);
    }
    std::rename(tmp.c_str(), fn.c_str());
}

std::string Context::describe() const {
    std::ostringstream s;
    auto& c = caps_;
    s << "device=" << c.deviceName << " driver=" << c.driverName << " [" << c.driverInfo << "]"
      << " api=" << VK_VERSION_MAJOR(c.apiVersion) << "." << VK_VERSION_MINOR(c.apiVersion) << "."
      << VK_VERSION_PATCH(c.apiVersion) << " vendor=0x" << std::hex << c.vendorId << std::dec
      << " portability_subset=" << c.portabilitySubset << " fp16=" << c.shaderFloat16
      << " sb16=" << c.storageBuffer16 << " fp16_enabled=" << fp16Enabled_
      << " subgroup=" << c.subgroupSize << (c.subgroupArith ? "(arith)" : "") << (c.wide16 ? "(wide)" : "")
      << " shared=" << c.maxSharedBytes << " wg_max=" << c.maxWgInvocations
      << " ssbo_range=" << c.maxStorageBufferRange
      << " ts_period_ns=" << c.timestampPeriodNs << " ts_compute=" << c.timestampsCompute
      << " unified_heap=" << (c.deviceLocalHostVisibleHeap >> 20) << "MiB"
      << " images=" << c.maxStorageImages << " buffers=" << c.maxStorageBuffers << " ext_formats=" << c.extendedFormats
      << " rgba16f_storage_img=" << c.rgba16fStorageImage;
    return s.str();
}

}  // namespace mfsrv2

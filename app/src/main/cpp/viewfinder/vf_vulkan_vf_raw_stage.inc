// Encoded Video RAW staging for HALs whose camera AHB cannot be imported
// (Adreno 825 + its gralloc: buffer and image imports both fail with
// VK_ERROR_INVALID_EXTERNAL_HANDLE). The old fallback copied the plane into a
// BLOB AHB on one core and paid an AHB lock/unlock (cache maintenance over
// ~24 MB) every frame: cpuMax 82 ms at 4096x3072, so 60p dropped frames.
//
// Tier 1 (zero copy): import the Image plane's CPU mapping, the buffer the
//   app already holds, through VK_EXT_external_memory_host. Refused when the
//   mapping cannot be pinned (VM_PFNMAP dma-buf maps); latched per device.
// Tier 2 (cheaper copy): a host-visible, persistently mapped buffer per slot,
//   filled by a multi-threaded memcpy outside vkMutex, no AHB lock/unlock.
//
// Lifetime: Kotlin joins the slot's previous job (fence waited) before
// staging the slot again, exactly like the old staging AHB. The tier-1 import
// is released when the job's fence passes, before the Image closes, so the
// import never outlives the mapping on the normal path.

#include <thread>
#include <unistd.h>

namespace {

// One-shot: the submit for `buf` on `slot` uses the staged buffer, if any.
const ImportedBuffer* takeStagedInput(Context* c, AHardwareBuffer* buf, int slot) {
    if (slot < 0 || slot > 2) return nullptr;
    Context::RawStage& st = c->rawStage[slot];
    if (st.key == nullptr || st.key != buf) return nullptr;
    st.key = nullptr;
    return st.useHost ? &st.host : &st.mapped;
}

void releaseStageHost(Context* c, Context::RawStage& st) {
    if (st.host.buffer == VK_NULL_HANDLE && st.host.memory == VK_NULL_HANDLE) return;
    // A job that timed out never proved its fence: idle before freeing.
    if (st.hostNeedsIdle) vkQueueWaitIdle(c->queue);
    destroyImportedBuffer(c, &st.host);
    st.hostNeedsIdle = false;
}

// Tier 1. Returns VK_SUCCESS or the failing call's result (logged once).
VkResult importHostPlane(Context* c, void* ptr, VkDeviceSize bytes, ImportedBuffer* out) {
    *out = ImportedBuffer{};
    const VkDeviceSize align = c->hostImportAlign;
    const long page = sysconf(_SC_PAGESIZE);
    // Rounding to a coarser grain than the mmap page could reach past the
    // mapping; that is never safe, so such drivers stay on tier 2.
    if (align == 0 || (align & (align - 1)) != 0 || page <= 0 || align > (VkDeviceSize)page) {
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t base = p & ~(uintptr_t)(align - 1);
    const VkDeviceSize off = p - base;
    const VkDeviceSize allocSize = (off + bytes + align - 1) & ~(align - 1);
    VkMemoryHostPointerPropertiesEXT hp{};
    hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    VkResult r = c->getHostPtrProps(c->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                                    reinterpret_cast<void*>(base), &hp);
    if (r != VK_SUCCESS) return r;
    if (hp.memoryTypeBits == 0) return VK_ERROR_INVALID_EXTERNAL_HANDLE;
    VkExternalMemoryBufferCreateInfo ext{};
    ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.pNext = &ext;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    r = vkCreateBuffer(c->device, &bi, nullptr, &out->buffer);
    if (r != VK_SUCCESS) { *out = ImportedBuffer{}; return r; }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c->device, out->buffer, &req);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &memProps);
    const uint32_t memType = pickMemoryType(hp.memoryTypeBits & req.memoryTypeBits, memProps.memoryTypeCount);
    if (memType == UINT32_MAX || (req.alignment != 0 && off % req.alignment != 0) ||
        off + req.size > allocSize) {
        destroyImportedBuffer(c, out);
        return VK_ERROR_FORMAT_NOT_SUPPORTED;
    }
    VkImportMemoryHostPointerInfoEXT imp{};
    imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = reinterpret_cast<void*>(base);
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.pNext = &imp;
    ai.allocationSize = allocSize;
    ai.memoryTypeIndex = memType;
    r = vkAllocateMemory(c->device, &ai, nullptr, &out->memory);
    if (r == VK_SUCCESS) r = vkBindBufferMemory(c->device, out->buffer, out->memory, off);
    if (r != VK_SUCCESS) { destroyImportedBuffer(c, out); return r; }
    return VK_SUCCESS;
}

// Tier 2 buffer, (re)created on first use or a geometry change.
bool ensureStageMapped(Context* c, Context::RawStage& st, VkDeviceSize bytes) {
    if (st.mapped.buffer != VK_NULL_HANDLE && st.mappedSize == bytes) return true;
    if (st.mapped.buffer != VK_NULL_HANDLE) {
        vkQueueWaitIdle(c->queue);
        if (st.mappedPtr) vkUnmapMemory(c->device, st.mapped.memory);
        destroyImportedBuffer(c, &st.mapped);
        st.mappedPtr = nullptr;
        st.mappedSize = 0;
    }
    VkBufferCreateInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(c->device, &bi, nullptr, &st.mapped.buffer) != VK_SUCCESS) {
        st.mapped = ImportedBuffer{};
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(c->device, st.mapped.buffer, &req);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mp);
    // Streaming CPU writes: coherent, preferably uncached (write-combined), so
    // no per-frame cache clean; then any coherent; then flush by hand.
    uint32_t memType = UINT32_MAX;
    const VkMemoryPropertyFlags vc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t i = 0; i < mp.memoryTypeCount && memType == UINT32_MAX; ++i) {
        const VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i)) && (f & vc) == vc && !(f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) memType = i;
    }
    st.mappedCoherent = true;
    if (memType == UINT32_MAX) memType = pickMemoryTypeWithProps(req.memoryTypeBits, mp, vc);
    if (memType == UINT32_MAX) {
        memType = pickMemoryTypeWithProps(req.memoryTypeBits, mp, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        st.mappedCoherent = false;
    }
    if (memType == UINT32_MAX) {
        destroyImportedBuffer(c, &st.mapped);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memType;
    if (vkAllocateMemory(c->device, &ai, nullptr, &st.mapped.memory) != VK_SUCCESS ||
        vkBindBufferMemory(c->device, st.mapped.buffer, st.mapped.memory, 0) != VK_SUCCESS ||
        vkMapMemory(c->device, st.mapped.memory, 0, VK_WHOLE_SIZE, 0, &st.mappedPtr) != VK_SUCCESS) {
        st.mappedPtr = nullptr;
        destroyImportedBuffer(c, &st.mapped);
        return false;
    }
    st.mappedSize = bytes;
    LOGI("vf-vk: raw stage: mapped buffer %llu B memType=%u flags=%#x coherent=%d",
         (unsigned long long)bytes, memType, mp.memoryTypes[memType].propertyFlags,
         st.mappedCoherent ? 1 : 0);
    return true;
}

// Copy split across cores. The source is the camera mapping, whose read
// bandwidth one core cannot saturate; chunks are 64 B aligned.
void parallelCopy(uint8_t* dst, const uint8_t* src, size_t bytes) {
    constexpr size_t kMinChunk = 2u << 20;
    unsigned n = std::thread::hardware_concurrency();
    n = n == 0 ? 4 : (n > 4 ? 4 : n);
    if (bytes < kMinChunk * 2) n = 1;
    if (n <= 1) { memcpy(dst, src, bytes); return; }
    const size_t chunk = ((bytes / n) + 63) & ~(size_t)63;
    std::thread workers[3];
    unsigned started = 0;
    for (unsigned i = 1; i < n; ++i) {
        const size_t begin = chunk * i;
        if (begin >= bytes) break;
        const size_t len = (begin + chunk > bytes) ? bytes - begin : chunk;
        workers[started++] = std::thread([=] { memcpy(dst + begin, src + begin, len); });
    }
    memcpy(dst, src, chunk < bytes ? chunk : bytes);
    for (unsigned i = 0; i < started; ++i) workers[i].join();
}

}  // namespace

// Stage the camera plane for `slot`'s next submit of `key`.
// Returns 1 = tier 1 (zero copy), 2 = tier 2 (mapped copy), <0 = failed
// (caller keeps the old BLOB-upload path).
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVulkan_stageRawInputNative(
    JNIEnv* env, jobject, jobject keyBuffer, jobject src, jint copyBytes, jint totalBytes,
    jint slot, jboolean allowHost) {
    if (!keyBuffer || !src || slot < 0 || slot > 2 || copyBytes <= 0 || totalBytes < copyBytes) {
        return -VFVK_BAD_ARGUMENT;
    }
    AHardwareBuffer* key = AHardwareBuffer_fromHardwareBuffer(env, keyBuffer);
    auto* srcPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(src));
    if (!key || !srcPtr || env->GetDirectBufferCapacity(src) < totalBytes) return -VFVK_BAD_ARGUMENT;
    uint8_t* dst = nullptr;
    Context* owner = nullptr;
    VkDeviceSize mappedSize = 0;
    bool coherent = true;
    {
        const std::lock_guard<std::mutex> vkGuard(vkMutex);
        if (g == nullptr) return -VFVK_NOT_INITIALIZED;
        Context::RawStage& st = g->rawStage[slot];
        st.key = nullptr;
        releaseStageHost(g, st);
        if (allowHost == JNI_TRUE && g->hasHostMemImport && !g->hostImportFailed) {
            const VkResult r = importHostPlane(g, srcPtr, (VkDeviceSize)totalBytes, &st.host);
            if (r == VK_SUCCESS) {
                st.key = key;
                st.useHost = true;
                static bool okLogged = false;
                if (!okLogged) {
                    okLogged = true;
                    LOGI("vf-vk: raw stage: zero-copy host import ok %d B", totalBytes);
                }
                return 1;
            }
            g->hostImportFailed = true;
            LOGW("vf-vk: raw stage: host import failed %d (align %llu); mapped copy covers",
                 r, (unsigned long long)g->hostImportAlign);
        }
        if (!ensureStageMapped(g, st, (VkDeviceSize)totalBytes)) {
            LOGW("vf-vk: raw stage: mapped buffer unavailable");
            return -VFVK_SUBMIT_FAILED;
        }
        dst = static_cast<uint8_t*>(st.mappedPtr);
        owner = g;
        mappedSize = st.mappedSize;
        coherent = st.mappedCoherent;
    }
    // Outside vkMutex: the monitor/preview submits keep running. Only this
    // thread stages or submits this slot, and teardown waits for the slot's job.
    parallelCopy(dst, srcPtr, (size_t)copyBytes);
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g != owner) return -VFVK_NOT_INITIALIZED;
    Context::RawStage& st = g->rawStage[slot];
    if (st.mappedPtr != dst || st.mappedSize != mappedSize) return -VFVK_SUBMIT_FAILED;
    if (!coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = st.mapped.memory;
        range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(g->device, 1, &range);
    }
    st.key = key;
    st.useHost = false;
    return 2;
}

// The slot's fence passed (or the take ends): drop the tier-1 import before
// the Image closes. proven=false (fence timeout) defers the free until the
// queue idles at the next stage of this slot.
extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfVulkan_releaseRawStageHostNative(JNIEnv*, jobject, jint slot, jboolean proven) {
    if (slot < 0 || slot > 2) return;
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return;
    Context::RawStage& st = g->rawStage[slot];
    if (!st.useHost) return;
    if (proven != JNI_TRUE) { st.hostNeedsIdle = true; return; }
    st.key = nullptr;
    releaseStageHost(g, st);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_matthew_rawlens_VfVulkan_gpuNameNative(JNIEnv* env, jobject) {
    const std::lock_guard<std::mutex> guard(gGpuNameMutex);
    return gGpuName.empty() ? nullptr : env->NewStringUTF(gGpuName.c_str());
}

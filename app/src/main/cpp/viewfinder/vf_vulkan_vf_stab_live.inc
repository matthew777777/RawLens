// ---- Live stabilization warp (vf_stablive.comp) ---------------------------
// Encoded Video take with stabilization while recording: the developed frame
// waits in a ring of P010/P210 staging buffers, and this stage warps the
// oldest one into the slot staging the encoder reads. Per submit: ring buffer
// as two integer sampled images (R16 luma, RG16 chroma) -> one dispatch -> slot
// buffer, all in one command buffer per slot. On Mali the images lie over the
// ring buffer's own memory; elsewhere the frame is copied into scratch images
// (7.5 ms of a 4K frame on a G615). Scratch and mesh texture are shared by all
// slots: submits run in order on one queue and the barriers here order
// the reuse. Same slot gate and sync-fd export as the other record submits.

namespace {

struct StabLiveParams {
    int32_t dims[4];
    int32_t out[4];
};
static_assert(sizeof(StabLiveParams) == 32, "live stab push layout drift");

static void destroyStabLiveSized(Context* ctx) {
    auto& s = ctx->stabLive;
    destroyStabLiveSources(ctx);
    if (s.meshView) vkDestroyImageView(ctx->device, s.meshView, nullptr);
    if (s.meshImage) vkDestroyImage(ctx->device, s.meshImage, nullptr);
    if (s.meshImageMem) vkFreeMemory(ctx->device, s.meshImageMem, nullptr);
    s.meshView = VK_NULL_HANDLE; s.meshImage = VK_NULL_HANDLE; s.meshImageMem = VK_NULL_HANDLE;
    for (int i = 0; i < 2; ++i) {
        if (s.view[i]) vkDestroyImageView(ctx->device, s.view[i], nullptr);
        if (s.image[i]) vkDestroyImage(ctx->device, s.image[i], nullptr);
        if (s.imageMem[i]) vkFreeMemory(ctx->device, s.imageMem[i], nullptr);
        s.view[i] = VK_NULL_HANDLE; s.image[i] = VK_NULL_HANDLE; s.imageMem[i] = VK_NULL_HANDLE;
    }
    if (s.meshMap) vkUnmapMemory(ctx->device, s.meshMem);
    if (s.mesh) vkDestroyBuffer(ctx->device, s.mesh, nullptr);
    if (s.meshMem) vkFreeMemory(ctx->device, s.meshMem, nullptr);
    s.meshMap = nullptr; s.mesh = VK_NULL_HANDLE; s.meshMem = VK_NULL_HANDLE;
    s.w = s.h = 0;
}

// Queue must be idle.
void destroyStabLive(Context* ctx) {
    auto& s = ctx->stabLive;
    destroyStabLiveSized(ctx);
    if (s.cmd[0]) vkFreeCommandBuffers(ctx->device, ctx->commandPool, 3, s.cmd);
    if (s.queries) vkDestroyQueryPool(ctx->device, s.queries, nullptr);
    if (s.pool) vkDestroyDescriptorPool(ctx->device, s.pool, nullptr);
    if (s.pipeline) vkDestroyPipeline(ctx->device, s.pipeline, nullptr);
    if (s.layout) vkDestroyPipelineLayout(ctx->device, s.layout, nullptr);
    if (s.setLayout) vkDestroyDescriptorSetLayout(ctx->device, s.setLayout, nullptr);
    if (s.sampler) vkDestroySampler(ctx->device, s.sampler, nullptr);
    s = Context::StabLive{};
}

// GPU time of the slot's previous warp, logged every 120 frames. The slot is idle, so nothing waits.
static void stabLiveTiming(Context* ctx, int slot) {
    auto& s = ctx->stabLive;
    uint64_t t[3];
    if (!s.queried[slot] || vkGetQueryPoolResults(ctx->device, s.queries, uint32_t(slot) * 3u, 3, sizeof t, t, sizeof(uint64_t),
                                                  VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
    s.queried[slot] = false;
    const double ms = ctx->fusedTsPeriodNs * 1e-6;
    s.logCopy += double(t[1] - t[0]) * ms;
    s.logWarp += double(t[2] - t[1]) * ms;
    s.logMax = std::max(s.logMax, double(t[2] - t[0]) * ms);
    if (++s.logN < 120) return;
    LOGI("vf-vk: live stab gpu %dx%d textures=%.2f warp=%.2f total=%.2f/%.2f ms (avg/max, n=%u)", s.w, s.h,
         s.logCopy / s.logN, s.logWarp / s.logN, (s.logCopy + s.logWarp) / s.logN, s.logMax, s.logN);
    s.logN = 0; s.logCopy = s.logWarp = s.logMax = 0.0;
}

static bool createStabLivePipeline(Context* ctx, const std::vector<uint32_t>& code) {
    auto& s = ctx->stabLive;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_NEAREST; // gathers only
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(ctx->device, &si, nullptr, &s.sampler) != VK_SUCCESS) return false;
    VkDescriptorSetLayoutBinding b[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        b[i].binding = i;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    }
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 4; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(ctx->device, &li, nullptr, &s.setLayout) != VK_SUCCESS) return false;
    VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(StabLiveParams)};
    VkPipelineLayoutCreateInfo pi{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pi.setLayoutCount = 1; pi.pSetLayouts = &s.setLayout;
    pi.pushConstantRangeCount = 1; pi.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(ctx->device, &pi, nullptr, &s.layout) != VK_SUCCESS) return false;
    VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mi.codeSize = code.size() * 4; mi.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &mi, nullptr, &module) != VK_SUCCESS) return false;
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; ci.stage.module = module; ci.stage.pName = "main";
    const VkSpecializationMapEntry entries[2] = {{0, 0, 4}, {1, 4, 4}};
    const VkSpecializationInfo spec{2, entries, sizeof s.group, s.group};
    ci.stage.pSpecializationInfo = &spec;
    ci.layout = s.layout;
    const VkResult r = vkCreateComputePipelines(ctx->device, pipelineCacheFor(ctx), 1, &ci, nullptr, &s.pipeline);
    vkDestroyShaderModule(ctx->device, module, nullptr);
    if (r != VK_SUCCESS) { LOGW("vf-vk: live stab pipeline failed %d", r); return false; }
    savePipelineCache(ctx);
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 9}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3}};
    VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    di.maxSets = 3; di.poolSizeCount = 2; di.pPoolSizes = sizes;
    if (vkCreateDescriptorPool(ctx->device, &di, nullptr, &s.pool) != VK_SUCCESS) return false;
    VkDescriptorSetLayout ls[3] = {s.setLayout, s.setLayout, s.setLayout};
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = s.pool; ai.descriptorSetCount = 3; ai.pSetLayouts = ls;
    if (vkAllocateDescriptorSets(ctx->device, &ai, s.sets) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    if (ctx->fusedQueries != VK_NULL_HANDLE) {   // = this queue has timestamps
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 9;
        if (vkCreateQueryPool(ctx->device, &qi, nullptr, &s.queries) != VK_SUCCESS) s.queries = VK_NULL_HANDLE;
    }
    ca.commandPool = ctx->commandPool; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 3;
    return vkAllocateCommandBuffers(ctx->device, &ca, s.cmd) == VK_SUCCESS;
}

static const VkFormat kStabLiveFormats[2] = {VK_FORMAT_R16_UINT, VK_FORMAT_R16G16_UINT};

static bool stabLiveView(Context* ctx, VkImage image, VkFormat format, VkImageView* view) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = image; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return vkCreateImageView(ctx->device, &vi, nullptr, view) == VK_SUCCESS;
}

static bool stabLiveTexture(Context* ctx, VkFormat format, uint32_t w, uint32_t h, VkImage* image, VkDeviceMemory* mem, VkImageView* view) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(ctx->gpu, &mp);
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(ctx->gpu, format, &fp);
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((fp.optimalTilingFeatures & need) != need) {
        LOGW("vf-vk: live stab: format %d not sampled (features 0x%x)", format, fp.optimalTilingFeatures);
        return false;
    }
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D; ii.format = format;
    ii.extent = {w, h, 1};
    ii.mipLevels = ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (vkCreateImage(ctx->device, &ii, nullptr, image) != VK_SUCCESS) return false;
    VkMemoryRequirements rq{};
    vkGetImageMemoryRequirements(ctx->device, *image, &rq);
    const uint32_t type = pickMemoryTypeProps(rq.memoryTypeBits, mp, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ma.allocationSize = rq.size; ma.memoryTypeIndex = type;
    return vkAllocateMemory(ctx->device, &ma, nullptr, mem) == VK_SUCCESS &&
        vkBindImageMemory(ctx->device, *image, *mem, 0) == VK_SUCCESS && stabLiveView(ctx, *image, format, view);
}

// The scratch textures of the copying way; made when first needed.
static bool stabLiveScratch(Context* ctx) {
    auto& s = ctx->stabLive;
    for (int i = 0; i < 2; ++i)
        if (!s.view[i] && !stabLiveTexture(ctx, kStabLiveFormats[i], (uint32_t)(i ? s.w / 2 : s.w),
                                           (uint32_t)(i && !s.full ? s.h / 2 : s.h), &s.image[i], &s.imageMem[i], &s.view[i])) return false;
    return true;
}

// [src] seen as linear textures. Null when the driver wants other rows or offsets than the frame has:
// the caller copies then, and this take does not ask again.
static Context::StabLive::Source* stabLiveSource(Context* ctx, const ImportedBuffer& src) {
    auto& s = ctx->stabLive;
    if (!s.inPlace) return nullptr;
    const auto known = s.sources.find(src.buffer);
    if (known != s.sources.end()) return &known->second;
    Context::StabLive::Source o;
    const char* why = nullptr;
    for (int i = 0; i < 2 && !why; ++i) {
        VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ii.imageType = VK_IMAGE_TYPE_2D; ii.format = kStabLiveFormats[i];
        ii.extent = {(uint32_t)(i ? s.w / 2 : s.w), (uint32_t)(i && !s.full ? s.h / 2 : s.h), 1};
        ii.mipLevels = ii.arrayLayers = 1; ii.samples = VK_SAMPLE_COUNT_1_BIT;
        ii.tiling = VK_IMAGE_TILING_LINEAR; ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ii.initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED;  // the develop pass wrote it: keep it
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(ctx->gpu, ii.format, &fp);
        if (!(fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) { why = "format"; break; }
        if (vkCreateImage(ctx->device, &ii, nullptr, &o.image[i]) != VK_SUCCESS) { why = "image"; break; }
        const VkDeviceSize at = i ? (VkDeviceSize)s.w * 2 * s.h : 0;
        VkMemoryRequirements rq{};
        vkGetImageMemoryRequirements(ctx->device, o.image[i], &rq);
        const VkImageSubresource sub{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0};
        VkSubresourceLayout l{};
        vkGetImageSubresourceLayout(ctx->device, o.image[i], &sub, &l);
        const VkDeviceSize frame = (VkDeviceSize)s.w * s.h * (s.full ? 4 : 3);
        if (l.offset != 0 || l.rowPitch != (VkDeviceSize)s.w * 2) why = "rows";
        else if (at % rq.alignment != 0 || at + rq.size > frame + 4096) why = "place";
        else if (vkBindImageMemory(ctx->device, o.image[i], src.memory, at) != VK_SUCCESS) why = "memory";
        else if (!stabLiveView(ctx, o.image[i], ii.format, &o.view[i])) why = "view";
    }
    if (why) {
        for (int i = 0; i < 2; ++i) {
            if (o.view[i]) vkDestroyImageView(ctx->device, o.view[i], nullptr);
            if (o.image[i]) vkDestroyImage(ctx->device, o.image[i], nullptr);
        }
        LOGI("vf-vk: live stab copies its frames (%s)", why);
        s.inPlace = false;
        return nullptr;
    }
    return &(s.sources[src.buffer] = o);
}

static bool createStabLiveSized(Context* ctx, int w, int h, bool full) {
    auto& s = ctx->stabLive;
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(ctx->gpu, &mp);
    s.w = w; s.h = h; s.full = full;
    // Tried on Mali only. debug.rawlens.stab_inplace = 0 | 1 for A/B runs and other makers.
    char prop[PROP_VALUE_MAX] = {0};
    s.inPlace = __system_property_get("debug.rawlens.stab_inplace", prop) > 0 ? atoi(prop) != 0 : ctx->arm;
    if (!s.inPlace && !stabLiveScratch(ctx)) return false;
    s.meshW = (w + 63) / 64 + 1;
    s.meshH = (h + 63) / 64 + 1;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(ctx->gpu, &props);
    const VkDeviceSize align = std::max<VkDeviceSize>(props.limits.minStorageBufferOffsetAlignment, 256);
    s.meshStride = ((VkDeviceSize)s.meshW * s.meshH * 8 + align - 1) / align * align;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    if (!stabLiveTexture(ctx, VK_FORMAT_R32G32_SFLOAT, (uint32_t)s.meshW, (uint32_t)s.meshH, &s.meshImage, &s.meshImageMem, &s.meshView)) return false;
    bi.size = s.meshStride * 3; bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (vkCreateBuffer(ctx->device, &bi, nullptr, &s.mesh) != VK_SUCCESS) return false;
    VkMemoryRequirements rq{};
    vkGetBufferMemoryRequirements(ctx->device, s.mesh, &rq);
    const uint32_t type = pickMemoryTypeProps(rq.memoryTypeBits, mp,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ma.allocationSize = rq.size; ma.memoryTypeIndex = type;
    void* map = nullptr;
    if (vkAllocateMemory(ctx->device, &ma, nullptr, &s.meshMem) != VK_SUCCESS ||
        vkBindBufferMemory(ctx->device, s.mesh, s.meshMem, 0) != VK_SUCCESS ||
        vkMapMemory(ctx->device, s.meshMem, 0, VK_WHOLE_SIZE, 0, &map) != VK_SUCCESS) return false;
    s.meshMap = static_cast<uint8_t*>(map);
    return true;
}

}  // namespace

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfStabLive_initNative(JNIEnv* env, jobject, jbyteArray spv, jint w, jint h, jboolean full,
                                               jboolean eightBit) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (w <= 0 || h <= 0 || w > VFVK_MAX_EDGE || h > VFVK_MAX_EDGE || w % 2 || h % 2) return VFVK_BAD_ARGUMENT;
    auto& s = g->stabLive;
    const bool out8 = eightBit == JNI_TRUE;
    if (out8 && (full == JNI_TRUE || !g->storage16)) return VFVK_BAD_ARGUMENT;
    if (s.pipeline && s.out8 != out8) { vkQueueWaitIdle(g->queue); destroyStabLive(g); }
    if (s.pipeline && s.w == w && s.h == h && s.full == (full == JNI_TRUE)) return VFVK_OK;
    if (s.w) { vkQueueWaitIdle(g->queue); destroyStabLiveSized(g); }
    if (!s.pipeline) {
        const jsize bytes = spv ? env->GetArrayLength(spv) : 0;
        if (bytes <= 0 || bytes % 4) return VFVK_BAD_ARGUMENT;
        std::vector<uint32_t> code(bytes / 4);
        env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(code.data()));
        if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
        if (!createStabLivePipeline(g, code)) { destroyStabLive(g); return VFVK_PIPELINE_FAILED; }
    }
    if (!createStabLiveSized(g, w, h, full == JNI_TRUE)) { destroyStabLive(g); return VFVK_DEVICE_FAILED; }
    s.out8 = out8;
    LOGI("vf-vk: live stab ready %dx%d 4:2:%d %d-bit inPlace=%d", w, h, full ? 2 : 0, out8 ? 8 : 10, s.inPlace);
    return VFVK_OK;
}

static void stabLiveBuffer(Context* ctx, VkCommandBuffer cmd, VkBuffer buf, bool acquire,
                           VkPipelineStageFlags stage, VkAccessFlags access) {
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcAccessMask = acquire ? 0 : access;
    b.dstAccessMask = acquire ? access : 0;
    b.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_FOREIGN_EXT : ctx->queueFamily;
    b.dstQueueFamilyIndex = acquire ? ctx->queueFamily : VK_QUEUE_FAMILY_FOREIGN_EXT;
    b.buffer = buf; b.size = VK_WHOLE_SIZE;
    // ALL_COMMANDS as source: the develop pass that wrote the ring buffer is
    // an earlier submit on this queue.
    vkCmdPipelineBarrier(cmd, acquire ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : stage,
                         acquire ? stage : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}

// Ring buffer -> slot buffer. Returns the completion sync fd or a negative
// code. The fd also proves every earlier submit on this queue complete
// (semaphore signals cover all prior submissions), so it can stand in for the
// develop fd of the same frame cycle.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfStabLive_submitNative(JNIEnv* env, jobject, jobject srcBuffer, jobject dstBuffer,
                                                 jint yStrideB, jint uvStrideB, jintArray dstLayout,
                                                 jfloatArray mesh, jint slot) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return -VFVK_NOT_INITIALIZED;
    auto& s = g->stabLive;
    if (slot < 0 || slot > 2 || !srcBuffer || !dstBuffer || !mesh) return -VFVK_BAD_ARGUMENT;
    if (!s.pipeline || !s.w) return -VFVK_PIPELINE_FAILED;
    if (!g->hasSemaphoreFd) return -1;
    if (!slotIdle(g, {gateKey(s.cmd[slot])})) return -VFVK_BUSY;
    const jsize nodes = s.meshW * s.meshH * 2;
    // Tight staging only (createLinearP010/P210); a P210 uv stride is a row pair.
    if (env->GetArrayLength(mesh) != nodes || yStrideB != s.w * 2 || uvStrideB != s.w * (s.full ? 4 : 2))
        return -VFVK_BAD_ARGUMENT;
    AHardwareBuffer* srcBuf = AHardwareBuffer_fromHardwareBuffer(env, srcBuffer);
    AHardwareBuffer* dstBuf = AHardwareBuffer_fromHardwareBuffer(env, dstBuffer);
    if (!srcBuf || !dstBuf || srcBuf == dstBuf) return -VFVK_BAD_ARGUMENT;
    // Null = the same tight layout as the source; else y stride, uv stride, w, h, uv offset of an encoder picture.
    jint st[4] = {yStrideB, uvStrideB, s.w, s.h};
    int64_t dstUvBase = (int64_t)yStrideB * s.h;
    const int dstB = s.out8 ? 1 : 2;
    if (s.out8) {   // only ever a described NV12 picture
        jint bits = 0;
        if (dstLayout && env->GetArrayLength(dstLayout) >= 6) env->GetIntArrayRegion(dstLayout, 5, 1, &bits);
        if (bits != 8) return -VFVK_BAD_ARGUMENT;
    }
    if (dstLayout) {
        if (s.full || env->GetArrayLength(dstLayout) < 4) return -VFVK_BAD_ARGUMENT;
        env->GetIntArrayRegion(dstLayout, 0, 4, st);
        if (env->ExceptionCheck() || st[0] < s.w * dstB || st[1] < s.w * dstB || (st[0] & 3) || (st[1] & 3) ||
            st[2] != s.w || st[3] != s.h) return -VFVK_BAD_ARGUMENT;
        dstUvBase = p010UvBase(env, dstLayout, st[0], s.h);
    }
    ImportedBuffer src, dst;
    int rr = importP010Out(g, srcBuf, yStrideB, uvStrideB, s.w, s.h, &src);
    if (rr == VFVK_OK) rr = importP010Out(g, dstBuf, st[0], st[1], s.w, s.h, &dst,
                                          dstLayout ? p010Measured(env, dstLayout, dstUvBase) : 0, dstB);
    if (rr != VFVK_OK) return rr == -20 ? -20 : -rr;
    float* node = reinterpret_cast<float*>(s.meshMap + s.meshStride * slot);
    env->GetFloatArrayRegion(mesh, 0, nodes, node);
    if (env->ExceptionCheck()) return -VFVK_BAD_ARGUMENT;

    Context::StabLive::Source* own = stabLiveSource(g, src);
    if (!own && !stabLiveScratch(g)) return -VFVK_DEVICE_FAILED;
    VkDescriptorImageInfo img[3];
    for (int i = 0; i < 2; ++i) img[i] = {s.sampler, own ? own->view[i] : s.view[i],
                                          own ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    img[2] = {s.sampler, s.meshView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorBufferInfo out{dst.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet wr[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = s.sets[slot]; wr[i].dstBinding = i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (i < 3) wr[i].pImageInfo = &img[i]; else wr[i].pBufferInfo = &out;
    }
    vkUpdateDescriptorSets(g->device, 4, wr, 0, nullptr);

    VkCommandBuffer cmd = s.cmd[slot];
    const bool timed = gFusedTiming && s.queries != VK_NULL_HANDLE;
    if (timed) stabLiveTiming(g, slot);
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) return -VFVK_SUBMIT_FAILED;
    if (timed) {
        vkCmdResetQueryPool(cmd, s.queries, uint32_t(slot) * 3u, 3);
        // After the develop pass of this frame, or its time would count here.
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, s.queries, uint32_t(slot) * 3u);
    }
    const VkPipelineStageFlags readStage = own ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TRANSFER_BIT;
    const VkAccessFlags readAccess = own ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_TRANSFER_READ_BIT;
    stabLiveBuffer(g, cmd, src.buffer, true, readStage, readAccess);
    stabLiveBuffer(g, cmd, dst.buffer, true, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    // Old pixels are discarded, after the previous warp finished sampling them.
    const auto fill = [&](VkImage image, VkBuffer from, VkDeviceSize at, int iw, int ih) {
        layoutBarrier(cmd, image, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        VkBufferImageCopy c{};
        c.bufferOffset = at;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {(uint32_t)iw, (uint32_t)ih, 1};
        vkCmdCopyBufferToImage(cmd, from, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        layoutBarrier(cmd, image, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
    };
    fill(s.meshImage, s.mesh, s.meshStride * slot, s.meshW, s.meshH);
    for (int i = 0; i < 2; ++i) {
        if (own) {
            // The develop pass wrote these pixels through the buffer; the texture cache must not keep older ones.
            layoutBarrier(cmd, own->image[i], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT,
                          own->fresh ? VK_IMAGE_LAYOUT_PREINITIALIZED : VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                          VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED);
        } else fill(s.image[i], src.buffer, i ? (VkDeviceSize)yStrideB * s.h : 0, i ? s.w / 2 : s.w, i && !s.full ? s.h / 2 : s.h);
    }
    if (own) own->fresh = false;
    if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, s.queries, uint32_t(slot) * 3u + 1u);
    StabLiveParams pc{{s.w, s.h, s.meshW, s.full ? 1 : 0}, {dstLayout ? st[0] / dstB : s.w, dstLayout ? st[1] / dstB : s.w, (int32_t)(dstUvBase / dstB), s.meshH}};
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s.layout, 0, 1, &s.sets[slot], 0, nullptr);
    vkCmdPushConstants(cmd, s.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cmd, (uint32_t(s.w) / 2 + s.group[0] - 1) / s.group[0], (uint32_t(s.h) + s.group[1] - 1) / s.group[1], 1);
    if (timed) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, s.queries, uint32_t(slot) * 3u + 2u);
        s.queried[slot] = true;
    }
    stabLiveBuffer(g, cmd, src.buffer, false, readStage, readAccess);
    stabLiveBuffer(g, cmd, dst.buffer, false, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) return -VFVK_SUBMIT_FAILED;

    VkExportSemaphoreCreateInfo ex{VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    ex.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo sm{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    sm.pNext = &ex;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(g->device, &sm, nullptr, &sem) != VK_SUCCESS) return -VFVK_SUBMIT_FAILED;
    VkFence fence = gateFence(g);
    if (fence == VK_NULL_HANDLE) { vkDestroySemaphore(g->device, sem, nullptr); return -VFVK_SUBMIT_FAILED; }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1; si.pSignalSemaphores = &sem;
    const VkResult vr = vkQueueSubmit(g->queue, 1, &si, fence);
    if (vr != VK_SUCCESS) {
        g->gateFencePool.push_back(fence);
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkSemaphoreGetFdInfoKHR gi{VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR};
    gi.semaphore = sem; gi.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    const VkResult fr = g->getSemFd(g->device, &gi, &fd);
    slotSubmitted(g, {gateKey(s.cmd[slot])}, fence, sem);
    return fr == VK_SUCCESS && fd >= 0 ? fd : -VFVK_SUBMIT_FAILED;
}

// ---- Picture tracker (stab_motion.h) over a developed ring frame ----------
extern "C" JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_VfStabLive_trackerCreate(JNIEnv*, jobject, jint w, jint h) {
    auto* t = new (std::nothrow) stabmotion::Tracker();
    if (t && !t->init(w, h)) { delete t; t = nullptr; }
    return reinterpret_cast<jlong>(t);
}
extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfStabLive_trackerDestroy(JNIEnv*, jobject, jlong p) {
    delete reinterpret_cast<stabmotion::Tracker*>(p);
}
// Grid points in encode px (x,y pairs).
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_VfStabLive_trackerPoints(JNIEnv* env, jobject, jlong p) {
    auto* t = reinterpret_cast<stabmotion::Tracker*>(p);
    float o[2 * stabmotion::kPoints];
    for (int k = 0; k < stabmotion::kPoints; ++k) {
        t->point(k, &o[2 * k], &o[2 * k + 1]);
        o[2 * k] *= t->step(); o[2 * k + 1] *= t->step();
    }
    jfloatArray a = env->NewFloatArray(2 * stabmotion::kPoints);
    if (a) env->SetFloatArrayRegion(a, 0, 2 * stabmotion::kPoints, o);
    return a;
}
// Loads the frame (GPU work on it must be complete); it becomes the tracker's current frame.
extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_VfStabLive_trackerLoad(JNIEnv* env, jobject, jlong p, jobject buffer, jint yStrideB) {
    AHardwareBuffer* buf = buffer ? AHardwareBuffer_fromHardwareBuffer(env, buffer) : nullptr;
    void* map = nullptr;
    if (!buf || AHardwareBuffer_lock(buf, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &map) != 0 || !map) return JNI_FALSE;
    reinterpret_cast<stabmotion::Tracker*>(p)->load(static_cast<const uint16_t*>(map), yStrideB / 2);
    AHardwareBuffer_unlock(buf, nullptr);
    return JNI_TRUE;
}
// [pred] and the result in encode px: tx, ty, roll, scale, rms, tracked, inliers; null = no usable match.
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_VfStabLive_trackerMatch(JNIEnv* env, jobject, jlong p, jfloatArray pred) {
    auto* t = reinterpret_cast<stabmotion::Tracker*>(p);
    float in[2 * stabmotion::kPoints];
    if (!pred || env->GetArrayLength(pred) != 2 * stabmotion::kPoints) return nullptr;
    env->GetFloatArrayRegion(pred, 0, 2 * stabmotion::kPoints, in);
    const float k = (float)t->step();
    for (float& v : in) v /= k;
    stabmotion::Fit f;
    if (!t->match(in, &f)) return nullptr;
    const float o[7] = {f.tx * k, f.ty * k, f.roll, f.scale, f.rms * k, (float)f.tracked, (float)f.inliers};
    jfloatArray a = env->NewFloatArray(7);
    if (a) env->SetFloatArrayRegion(a, 0, 7, o);
    return a;
}

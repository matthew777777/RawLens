// ---- Malvar-He-Cutler fast demosaic (Encoded Video record path): single
// dispatch, CFA in + write-only rgb out. Same fd-exporting convention
// as the other submits (the recorder closes the fd when the grade's fd
// supersedes it... in practice MHC runs right before the grade, whose
// fd carries completion; probes poll the MHC fd for GPU timings). ----

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfMhc_initMhcNative(JNIEnv* env, jobject, jbyteArray spv) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (g->mhcPipeline != VK_NULL_HANDLE) return VFVK_OK;
    // Twin command buffers live with the grade init (as for RCD/YUV).
    if (g->gradePipeline == VK_NULL_HANDLE) return VFVK_PIPELINE_FAILED;
    if (!ensureTwinResources(g)) return VFVK_DEVICE_FAILED;
    if (!spv || env->GetArrayLength(spv) % 4 != 0) return VFVK_BAD_ARGUMENT;
    jsize bytes = env->GetArrayLength(spv);
    std::vector<uint32_t> code(bytes / 4);
    env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(code.data()));
    if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    if (!createMhcPipeline(g, code.data(), code.size())) {
        destroyGrade(g);
        return VFVK_PIPELINE_FAILED;
    }
    LOGI("vf-vk: mhc demosaic pipeline ready");
    return VFVK_OK;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfMhc_mhcSubmitNative(
    JNIEnv* env, jobject, jobject cfaBuffer, jobject rgbBuffer,
    jintArray iparams, jfloatArray fparams, jint slot) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return -VFVK_NOT_INITIALIZED;
    if (slot < 0 || slot > 2) return -VFVK_BAD_ARGUMENT;
    // A3/A4: never rewrite or reset slot state the GPU still executes.
    if (!slotIdle(g, {gateKey(g->twinMhcCmd[slot]), gateKey(g->mhcSets[slot])})) return -VFVK_BUSY;
    if (g->mhcPipeline == VK_NULL_HANDLE) return -VFVK_PIPELINE_FAILED;
    if (!g->hasSemaphoreFd) return -1;
    if (!cfaBuffer || !rgbBuffer || !iparams || !fparams) return -VFVK_BAD_ARGUMENT;
    if (env->GetArrayLength(iparams) < 10 || env->GetArrayLength(fparams) < 8) {
        return -VFVK_BAD_ARGUMENT;
    }
    AHardwareBuffer* cfaBuf = AHardwareBuffer_fromHardwareBuffer(env, cfaBuffer);
    AHardwareBuffer* outBuf = AHardwareBuffer_fromHardwareBuffer(env, rgbBuffer);
    if (!cfaBuf || !outBuf) return -VFVK_BAD_ARGUMENT;

    RcdParams params{};
    jint ii[10];
    jfloat ff[8];
    env->GetIntArrayRegion(iparams, 0, 10, ii);
    env->GetFloatArrayRegion(fparams, 0, 8, ff);
    if (env->ExceptionCheck()) return -VFVK_BAD_ARGUMENT;
    params.dims[0] = ii[0];
    params.dims[1] = ii[1];
    params.origin[0] = ii[2];
    params.origin[1] = ii[3];
    for (int i = 0; i < 4; ++i) params.chans[i] = ii[4 + i];
    params.pitch = ii[8];
    params.mode = ii[9];
    for (int i = 0; i < 4; ++i) params.black[i] = ff[i];
    for (int i = 0; i < 4; ++i) params.invRange[i] = ff[4 + i];
    if (params.dims[0] <= 0 || params.dims[1] <= 0 ||
        params.dims[0] > VFVK_MAX_EDGE || params.dims[1] > VFVK_MAX_EDGE ||
        params.pitch <= 0 || params.pitch > 16384 ||
        params.mode != 0 ||
        params.origin[0] < 0 || params.origin[1] < 0) {
        return -VFVK_BAD_ARGUMENT;
    }

    // CFA bytes in (shared input-buffer import, byte-exact).
    auto it = g->inputs.find(cfaBuf);
    if (it == g->inputs.end()) {
        ImportedBuffer imported;
        int r = importInputBuffer(g, cfaBuf, &imported);
        if (r != VFVK_OK) return -VFVK_INPUT_IMPORT_FAILED;
        if (g->inputOrder.size() >= INPUT_CACHE_CAP) {
            evictOldestInput(g);
        }
        AHardwareBuffer_acquire(cfaBuf);
        g->inputs[cfaBuf] = imported;
        g->inputOrder.push_back(cfaBuf);
        it = g->inputs.find(cfaBuf);
    }
    const ImportedBuffer& input = it->second;
    // Full-res rgb out (fresh overwrite every dispatch; imports share
    // the rgbOuts map with RCD — same buffers, same usage).
    ImportedImage rgbImg;
    int r = gradeImage(g, outBuf, "mhc-rgb", &g->rgbOuts, &rgbImg);
    if (r != VFVK_OK) return -r;

    VkCommandBuffer cmd = g->twinMhcCmd[slot];
    if (cmd == VK_NULL_HANDLE) return -VFVK_PIPELINE_FAILED;
    VkDescriptorBufferInfo inInfo{};
    inInfo.buffer = input.buffer;
    inInfo.offset = 0;
    inInfo.range = VK_WHOLE_SIZE;
    VkDescriptorImageInfo outInfo{};
    outInfo.imageView = rgbImg.view;
    outInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = g->mhcSets[slot];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &inInfo;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = g->mhcSets[slot];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo = &outInfo;
    vkUpdateDescriptorSets(g->device, 2, writes, 0, nullptr);

    VkExportSemaphoreCreateInfo exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semInfo.pNext = &exportInfo;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(g->device, &semInfo, nullptr, &sem) != VK_SUCCESS) {
        return -VFVK_SUBMIT_FAILED;
    }
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult vr = vkBeginCommandBuffer(cmd, &begin);
    if (vr != VK_SUCCESS) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkBufferMemoryBarrier bufBarrier{};
    bufBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bufBarrier.srcAccessMask = 0;
    bufBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bufBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    bufBarrier.dstQueueFamilyIndex = g->queueFamily;
    bufBarrier.buffer = input.buffer;
    bufBarrier.offset = 0;
    bufBarrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &bufBarrier, 0, nullptr);
    layoutBarrier(cmd, rgbImg.image,
                  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, (VkAccessFlags)0,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  VK_QUEUE_FAMILY_FOREIGN_EXT, g->queueFamily);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->mhcPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g->mhcPipelineLayout, 0, 1, &g->mhcSets[slot], 0, nullptr);
    vkCmdPushConstants(cmd, g->mhcPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(params), &params);
    // MHC uses 16x16 workgroups (vf_mhc.comp; all other vf stages 8x8).
    const uint32_t gx = (uint32_t)(params.dims[0] + 15) / 16;
    const uint32_t gy = (uint32_t)(params.dims[1] + 15) / 16;
    vkCmdDispatch(cmd, gx, gy, 1);
    layoutBarrier(cmd, rgbImg.image,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, (VkAccessFlags)0,
                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                  g->queueFamily, VK_QUEUE_FAMILY_FOREIGN_EXT);
    bufBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bufBarrier.dstAccessMask = 0;
    bufBarrier.srcQueueFamilyIndex = g->queueFamily;
    bufBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &bufBarrier, 0, nullptr);
    vr = vkEndCommandBuffer(cmd);
    if (vr != VK_SUCCESS) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &sem;
    VkFence gateF = gateFence(g);
    if (gateF == VK_NULL_HANDLE) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return -VFVK_SUBMIT_FAILED;
    }
    vr = vkQueueSubmit(g->queue, 1, &submit, gateF);
    if (vr != VK_SUCCESS) {
        g->gateFencePool.push_back(gateF);
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkSemaphoreGetFdInfoKHR fdInfo{};
    fdInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    fdInfo.semaphore = sem;
    fdInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    vr = g->getSemFd(g->device, &fdInfo, &fd);
    // A5: the semaphore lives until the submit's fence signals.
    slotSubmitted(g, {gateKey(g->twinMhcCmd[slot]), gateKey(g->mhcSets[slot])}, gateF, sem);
    if (vr != VK_SUCCESS || fd < 0) {
        return -VFVK_SUBMIT_FAILED;
    }
    return fd;
}

// ---- Fused MHC+grade record stage (vf_mhcyuv.comp) ---------------------
// Single dispatch: CFA mosaic -> demosaic -> grade -> P010. The split
// stages serialize on one queue (measured 38.6ms > the 33.3ms frame)
// and round-trip 150MB of RGB; fusing removes both. Params reuse the
// packMhc + packGrade arrays (same semantics) via a per-slot SSBO.

// Test-only GPU timing: enable before initFusedYuvNative; read after the
// submit's sync fd signalled. Returns {green ms, main ms} or null.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setFusedTimingNative(JNIEnv*, jobject, jboolean on) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    gFusedTiming = on;
    return VFVK_OK;
}

extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_VfVideoGrade_fusedTimingNative(JNIEnv* env, jobject, jint slot) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr || g->fusedQueries == VK_NULL_HANDLE || slot < 0 || slot > 2 || !g->fusedQueryWritten[slot]) return nullptr;
    uint64_t t[3];
    if (vkGetQueryPoolResults(g->device, g->fusedQueries, uint32_t(slot) * 3u, 3, sizeof(t), t, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return nullptr;
    const double ns = g->fusedTsPeriodNs;
    jfloat out[2] = {jfloat((t[1] - t[0]) * ns * 1e-6), jfloat((t[2] - t[1]) * ns * 1e-6)};
    jfloatArray arr = env->NewFloatArray(2);
    if (arr) env->SetFloatArrayRegion(arr, 0, 2, out);
    return arr;
}

// Test-only: see gFusedGreenOverride. null restores the embedded prepass.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setFusedGreenOverrideNative(JNIEnv* env, jobject, jbyteArray spv, jint pixels) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (pixels != 2 && pixels != 8) return VFVK_BAD_ARGUMENT;
    gFusedGreenOverride.clear();
    gFusedGreenPixels = 2;
    if (spv == nullptr) return VFVK_OK;
    jsize bytes = env->GetArrayLength(spv);
    if (bytes <= 0 || bytes % 4 != 0) return VFVK_BAD_ARGUMENT;
    gFusedGreenOverride.resize(bytes / 4);
    env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(gFusedGreenOverride.data()));
    gFusedGreenPixels = (uint32_t)pixels;
    return VFVK_OK;
}

// DualGreen green pass: [0] all cells, [1] interior of any take, [2] border. Made on first use: a normal take
// needs only the border one beside dgGreenInterior's.
static VkPipeline dgGreenPipe(Context* g, int which) {
    VkPipeline& pipe = g->dgGreenPipes[which];
    if (!g->dgGreenPipesTried[which] && g->dgGreenModule != VK_NULL_HANDLE) {
        g->dgGreenPipesTried[which] = true;
        const int32_t path = which == 2 ? 3 : which;
        const VkSpecializationMapEntry entry{0, 0, sizeof(int32_t)};
        const VkSpecializationInfo spec{1, &entry, sizeof(int32_t), &path};
        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = g->dgGreenModule;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &spec;
        info.layout = g->fusedPipelineLayout;
        if (vkCreateComputePipelines(g->device, pipelineCacheFor(g), 1, &info, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        else savePipelineCache(g);
        LOGI("vf-vk: DualGreen green pass %d %s", which, pipe != VK_NULL_HANDLE ? "ready" : "FAILED");
    }
    return pipe;
}

// Interior DualGreen pass for this take's CFA phase and scale.
static VkPipeline dgGreenInterior(Context* g, const FusedParams& params) {
    const int red = params.cChans[0] ^ (((params.cOrigin[1] & 1) << 1) | (params.cOrigin[0] & 1));
    const int full = params.cDims[0] == params.oDims[0] && params.cDims[1] == params.oDims[1];
    if (g->dgGreenModule == VK_NULL_HANDLE || red < 0 || red > 3 || params.cChans[3] != 3 - params.cChans[0])
        return dgGreenPipe(g, 1);
    VkPipeline& pipe = g->dgGreenFixed[full][red];
    if (!g->dgGreenFixedTried[full][red]) {
        g->dgGreenFixedTried[full][red] = true;
        const int32_t values[3] = {1, red, full};
        const VkSpecializationMapEntry entries[3] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}};
        const VkSpecializationInfo spec{3, entries, sizeof(values), values};
        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = g->dgGreenFlatModule != VK_NULL_HANDLE ? g->dgGreenFlatModule : g->dgGreenModule;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = &spec;
        info.layout = g->fusedPipelineLayout;
        if (vkCreateComputePipelines(g->device, pipelineCacheFor(g), 1, &info, nullptr, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
        else savePipelineCache(g);
        LOGI("vf-vk: DualGreen interior red=%d full=%d flat=%d %s", red, full, g->dgGreenFlatModule != VK_NULL_HANDLE, pipe != VK_NULL_HANDLE ? "ready" : "FAILED, generic used");
    }
    return pipe != VK_NULL_HANDLE ? pipe : dgGreenPipe(g, 1);
}

// vf_mhcyuv with {FUSED_PATH, DG_DELTA, FUSED_RED, FUSED_MODE} fixed.
static VkPipeline makeDgFused(Context* g, const int32_t (&values)[4]) {
    const VkSpecializationMapEntry entries[4] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
    const VkSpecializationInfo spec{4, entries, sizeof(values), values};
    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = g->fusedModule;
    info.stage.pName = "main";
    info.stage.pSpecializationInfo = &spec;
    info.layout = g->fusedPipelineLayout;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(g->device, pipelineCacheFor(g), 1, &info, nullptr, &pipe) != VK_SUCCESS) return VK_NULL_HANDLE;
    savePipelineCache(g);
    return pipe;
}

// vf_mhcyuv's MHC take shapes (FUSED_PATH 1..3), made on first use; VK_NULL_HANDLE = the all-path pipeline does it.
static VkPipeline fusedPath(Context* g, int path) {
    VkPipeline& pipe = g->fusedPathPipelines[path - 1];
    if (!g->fusedPathTried[path - 1]) {
        g->fusedPathTried[path - 1] = true;
        const int32_t values[4] = {path, 0, -1, -1};
        pipe = makeDgFused(g, values);
        LOGI("vf-vk: MHC path %d %s", path, pipe != VK_NULL_HANDLE ? "ready" : "FAILED, generic used");
    }
    return pipe;
}

// Crop to output ratios inside the shader's 2:1 / 3:2 window.
static bool fusedDownscales(const FusedParams& params) {
    auto near = [](float r) { return std::fabs(r - 2.0f) < 0.019f || std::fabs(r - 1.5f) < 0.014f; };
    return near(float(params.cDims[0]) / float(params.oDims[0])) && near(float(params.cDims[1]) / float(params.oDims[1]));
}

// DualGreen for every take the two shapes below do not cover. Seconds to compile, so only when needed.
static VkPipeline dgFusedGeneric(Context* g) {
    if (!g->dgFusedPipelineTried) {
        g->dgFusedPipelineTried = true;
        const int32_t values[4] = {0, kDualGreenBits, -1, -1};
        g->dgFusedPipeline = makeDgFused(g, values);
        LOGI("vf-vk: DualGreen any-shape %s", g->dgFusedPipeline != VK_NULL_HANDLE ? "ready" : "FAILED");
        if (g->dgFusedPipeline == VK_NULL_HANDLE) g->dgReady = false;   // next frame: MHC
    }
    return g->dgFusedPipeline;
}

// DualGreen 1:1 pass for this take, or VK_NULL_HANDLE when the take needs the
// all-path pipeline: vf_mhcyuv path 1 loads and stores whole words, so crop
// size, sensor x origin, pitch, strides and the UV base must be even.
static VkPipeline dgFusedAligned(Context* g, const FusedParams& params, bool guarded) {
    const int red = params.cChans[0] ^ (((params.cOrigin[1] & 1) << 1) | (params.cOrigin[0] & 1));
    const int mode = params.sDims[3] & 15;
    const long yStride = long(params.gMisc[1]), uvStride = long(params.gMisc[2]), uvBase = long(params.gMisc[3]) / 2;
    const long rowStep = (params.sDims[3] & 16) != 0 ? uvStride / 2 : uvStride;
    if (g->fusedModule == VK_NULL_HANDLE || red < 0 || red > 3 || params.cChans[3] != 3 - params.cChans[0] || mode > 3 ||
        params.cDims[0] != params.oDims[0] || params.cDims[1] != params.oDims[1] || params.cDims[0] < 6 || params.cDims[1] < 6 ||
        ((params.cDims[0] | params.cDims[1] | params.cOrigin[0] | params.cPitch) & 1) != 0 ||
        ((yStride | uvStride | rowStep | uvBase) & 1) != 0) return VK_NULL_HANDLE;
    const int guard = guarded ? 1 : 0;
    VkPipeline& pipe = g->dgFusedFixed[guard][red][mode];
    if (!g->dgFusedFixedTried[guard][red][mode]) {
        g->dgFusedFixedTried[guard][red][mode] = true;
        const int32_t values[4] = {1, guard ? 9 : 1, red, mode};
        pipe = makeDgFused(g, values);
        LOGI("vf-vk: DualGreen 1:1 red=%d profile=%d guard=%d %s", red, mode, guard, pipe != VK_NULL_HANDLE ? "ready" : "FAILED, generic used");
    }
    return pipe;
}

// DualGreen 2:1 / 3:2 pass for this take's CFA phase; VK_NULL_HANDLE = use the all-path pipeline.
static VkPipeline dgFusedDownscale(Context* g, const FusedParams& params) {
    const int red = params.cChans[0] ^ (((params.cOrigin[1] & 1) << 1) | (params.cOrigin[0] & 1));
    if (g->fusedModule == VK_NULL_HANDLE || red < 0 || red > 3 || params.cChans[3] != 3 - params.cChans[0]) return VK_NULL_HANDLE;
    const int half = params.cDims[0] * 4 > params.oDims[0] * 7 ? 1 : 0;   // dgPlus() in vf_mhcyuv
    VkPipeline& pipe = g->dgFusedScaled[half][red];
    if (!g->dgFusedScaledTried[half][red]) {
        g->dgFusedScaledTried[half][red] = true;
        const int32_t values[4] = {2, (kDualGreenBits & 6) | (half ? 16 : 0), red, -1};
        pipe = makeDgFused(g, values);
        LOGI("vf-vk: DualGreen downscale %s red=%d %s", half ? "2:1" : "3:2", red, pipe != VK_NULL_HANDLE ? "ready" : "FAILED, generic used");
    }
    return pipe;
}

// Encoded Video demosaic setting: DualGreen on/off for following fused
// submits (no-op on devices where the DualGreen pipelines failed: MHC).
// Returns 1 when DualGreen will run, 0 otherwise.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setDualGreenNative(JNIEnv*, jobject, jboolean on) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    gDualGreen = on == JNI_TRUE;
    const bool ready = g != nullptr && g->dgReady;
    return (ready && (gDualGreenProp >= 0 ? gDualGreenProp != 0 : gDualGreen)) ? 1 : 0;
}

// Encoded Video setting: DualGreen false-colour guard on/off for following
// fused submits (no effect while MHC runs).
extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setDualGreenGuardNative(JNIEnv*, jobject, jboolean on) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    gDualGreenGuard = on == JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setChroma422Native(JNIEnv*, jobject, jboolean on) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    gChroma422 = on == JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfVideoGrade_setFullRangeNative(JNIEnv*, jobject, jboolean on) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    gFullRange = on == JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_initFusedYuvNative(JNIEnv* env, jobject, jbyteArray spv) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (g->fusedPipeline != VK_NULL_HANDLE) return VFVK_OK;
    // Twin command buffers live with the grade init (as for RCD/MHC/YUV).
    if (g->gradePipeline == VK_NULL_HANDLE) return VFVK_PIPELINE_FAILED;
    if (!ensureTwinResources(g)) return VFVK_DEVICE_FAILED;
    if (!spv || env->GetArrayLength(spv) % 4 != 0) return VFVK_BAD_ARGUMENT;
    jsize bytes = env->GetArrayLength(spv);
    std::vector<uint32_t> code(bytes / 4);
    env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(code.data()));
    if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    if (!createFusedPipeline(g, code.data(), code.size())) {
        destroyFused(g);
        return VFVK_PIPELINE_FAILED;
    }
    if (!createFusedParams(g)) {
        destroyFused(g);
        return VFVK_DEVICE_FAILED;
    }
    LOGI("vf-vk: fused mhc+yuv pipeline ready");
    return VFVK_OK;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_gradeLutUploadNative(JNIEnv* env, jobject, jshortArray halfBits) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    // 129 RGBA half words; must match kGradeLutBytes above.
    constexpr jsize kHalfWords = 129 * 4;
    if (!halfBits || env->GetArrayLength(halfBits) != kHalfWords) {
        return VFVK_BAD_ARGUMENT;
    }
    std::vector<uint16_t> bits((size_t)kHalfWords);
    env->GetShortArrayRegion(halfBits, 0, (jsize)bits.size(),
                             reinterpret_cast<jshort*>(bits.data()));
    if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    return uploadGradeLut(g, bits.data());
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVideoGrade_fusedYuvSubmitNative(
    JNIEnv* env, jobject, jobject cfaBuffer, jobject p010Buffer,
    jintArray mhcIparams, jfloatArray mhcFparams,
    jintArray gradeIdims, jfloatArray gradeFparams, jintArray istrides, jint slot,
    jintArray shadeDims, jshortArray shadeGains) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return -VFVK_NOT_INITIALIZED;
    if (slot < 0 || slot > 2) return -VFVK_BAD_ARGUMENT;
    // A3/A4: never rewrite or reset slot state the GPU still executes.
    if (!slotIdle(g, {gateKey(g->twinFusedCmd[slot]), gateKey(g->fusedSets[slot]), gateKey(g->fusedParamBufs[slot])})) return -VFVK_BUSY;
    if (g->fusedPipeline == VK_NULL_HANDLE) return -VFVK_PIPELINE_FAILED;
    if (!g->hasSemaphoreFd) return -1;
    if (!cfaBuffer || !p010Buffer || !mhcIparams || !mhcFparams ||
        !gradeIdims || !gradeFparams || !istrides) {
        return -VFVK_BAD_ARGUMENT;
    }
    const jsize gfLen = env->GetArrayLength(gradeFparams);
    if (env->GetArrayLength(mhcIparams) < 10 || env->GetArrayLength(mhcFparams) < 8 ||
        env->GetArrayLength(gradeIdims) < 2 || gfLen < 17 ||
        env->GetArrayLength(istrides) < 4) {
        return -VFVK_BAD_ARGUMENT;
    }
    if (g->fusedParamMaps[slot] == nullptr) return -VFVK_DEVICE_FAILED;
    AHardwareBuffer* cfaBuf = AHardwareBuffer_fromHardwareBuffer(env, cfaBuffer);
    AHardwareBuffer* dstBuf = AHardwareBuffer_fromHardwareBuffer(env, p010Buffer);
    if (!cfaBuf || !dstBuf) return -VFVK_BAD_ARGUMENT;

    FusedParams params{};
    jint mi[10], gi[2], st[4];
    jfloat mf[8], gf[17];
    env->GetIntArrayRegion(mhcIparams, 0, 10, mi);
    env->GetFloatArrayRegion(mhcFparams, 0, 8, mf);
    env->GetIntArrayRegion(gradeIdims, 0, 2, gi);
    env->GetFloatArrayRegion(gradeFparams, 0, 17, gf);
    env->GetIntArrayRegion(istrides, 0, 4, st);
    // gf[17] selects the output profile (0 = BT.709, 1 = S-Log3,
    // 2 = HLG); short arrays heal to BT.709.
    int outMode = 0;
    if (gfLen >= 18) {
        jfloat m = 0;
        env->GetFloatArrayRegion(gradeFparams, 17, 1, &m);
        outMode = (int)(m + 0.5f);
    }
    if (env->ExceptionCheck()) return -VFVK_BAD_ARGUMENT;
    if (outMode < 0 || outMode > 3) return -VFVK_BAD_ARGUMENT;
    params.cDims[0] = mi[0];
    params.cDims[1] = mi[1];
    params.cOrigin[0] = mi[2];
    params.cOrigin[1] = mi[3];
    for (int i = 0; i < 4; ++i) params.cChans[i] = mi[4 + i];
    params.cPitch = mi[8];
    const int mhcMode = mi[9];
    for (int i = 0; i < 4; ++i) params.cNormBias[i] = mf[i];
    for (int i = 0; i < 4; ++i) params.cInvRange[i] = mf[4 + i];
    params.oDims[0] = gi[0];
    params.oDims[1] = gi[1];
    for (int i = 0; i < 4; ++i) params.gGains[i] = gf[i];
    foldGradeCcm(gf, params.gCcm);
    // Spare row components hold coverage scales, avoiding per-pixel division.
    params.gCcm[0][3]=float(params.cDims[0])/float(params.oDims[0]);
    params.gCcm[1][3]=float(params.cDims[1])/float(params.oDims[1]);
    params.gMisc[0] = yuvBlack();
    // gf[16] = vibrance, tone via readGradeTone; otherwise the record path
    // is direct-encode, no look. gGains.w still carries gf[16] (the
    // shader ignores it) so the SSBO layout never drifts.
    params.gGains[3] = gf[16];
    readGradeTone(env, gradeFparams, gf, params.gTone);
    params.gTone[3] = yuvChromaSpan(g->out8);
    const float bypass = gf[14];
    if (params.cDims[0] <= 0 || params.cDims[1] <= 0 ||
        params.cDims[0] > VFVK_MAX_EDGE || params.cDims[1] > VFVK_MAX_EDGE ||
        params.cPitch <= 0 || params.cPitch > 16384 ||
        mhcMode != 0 || bypass != 0.0f ||
        params.cOrigin[0] < 0 || params.cOrigin[1] < 0 ||
        params.oDims[0] <= 0 || params.oDims[1] <= 0 ||
        params.oDims[0] > VFVK_MAX_EDGE * 2 || params.oDims[1] > VFVK_MAX_EDGE * 2) {
        return -VFVK_BAD_ARGUMENT;
    }
    const int yStrideB = st[0], uvStrideB = st[1], sampleB = outSampleBytes(g, env, istrides);
    const int fw = st[2], fh = st[3];
    if (!sampleB || (sampleB == 1 && ((fw & 1) || gChroma422)) ||
        yStrideB < fw * sampleB || uvStrideB < fw * sampleB || fw <= 0 || fh <= 0 || (fh % 2) != 0 ||
        (yStrideB % 2) != 0 || (uvStrideB % 4) != 0) {
        LOGW("vf-vk: fused strides implausible y=%d uv=%d %dx%d", yStrideB, uvStrideB, fw, fh);
        return -VFVK_BAD_ARGUMENT;
    }
    params.gMisc[1] = (float)(yStrideB / sampleB);
    params.gMisc[2] = (float)(uvStrideB / sampleB);
    const int64_t uvBaseB = p010UvBase(env, istrides, yStrideB, fh);
    params.gMisc[3] = (float)uvBaseB;
    VkImageView shadeView = VK_NULL_HANDLE;
    uploadShadeMap(env, shadeDims, shadeGains, slot,
                   params.sDims, params.sActive, &shadeView);
    if (shadeView == VK_NULL_HANDLE) return -VFVK_SUBMIT_FAILED;
    // After the uploader (it zeroes sDims.w): the output profile word.
    params.sDims[3] = outMode | (gChroma422 ? 16 : 0) | (gDualGreenGuard ? 32 : 0);

    // CFA bytes in: this slot's staged plane (camera AHB not importable), else
    // the shared input-buffer import (byte-exact).
    const ImportedBuffer* staged = takeStagedInput(g, cfaBuf, slot);
    auto it = g->inputs.find(cfaBuf);
    if (staged == nullptr && it == g->inputs.end()) {
        ImportedBuffer imported;
        int r = importInputBuffer(g, cfaBuf, &imported);
        if (r != VFVK_OK) return -VFVK_INPUT_IMPORT_FAILED;
        if (g->inputOrder.size() >= INPUT_CACHE_CAP) {
            evictOldestInput(g);
        }
        AHardwareBuffer_acquire(cfaBuf);
        g->inputs[cfaBuf] = imported;
        g->inputOrder.push_back(cfaBuf);
        it = g->inputs.find(cfaBuf);
    }
    const ImportedBuffer& input = staged != nullptr ? *staged : it->second;
    // P010 bytes out (shared tight validation; -20 aborts loudly).
    ImportedBuffer dstImg;
    {
        int r = importP010Out(g, dstBuf, yStrideB, uvStrideB, fw, fh, &dstImg, p010Measured(env, istrides, uvBaseB), sampleB);
        if (r != VFVK_OK) return (r == -20) ? -20 : -r;
    }
    const bool diffPlanes = params.cDims[0] != params.oDims[0] || params.cDims[1] != params.oDims[1];
    const bool dualGreen = g->dgReady && (gDualGreenProp >= 0 ? gDualGreenProp != 0 : gDualGreen);
    if (int(dualGreen) != g->dgLogged) {
        LOGI("vf-vk: record demosaic %s", dualGreen ? (gDualGreenGuard ? "DualGreen" : "DualGreen (false-colour guard off)") : "MHC (coherent green)");
        g->dgLogged = int(dualGreen);
    }
    if(!ensureFusedGreen(g,slot,params.cDims[0],params.cDims[1],diffPlanes,dualGreen)) return -VFVK_DEVICE_FAILED;
    // Params in (per-slot coherent SSBO; flush for good measure).
    memcpy(g->fusedParamMaps[slot], &params, sizeof(params));
    {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = g->fusedParamMems[slot];
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(g->device, 1, &range);
    }

    VkCommandBuffer cmd = g->twinFusedCmd[slot];
    if (cmd == VK_NULL_HANDLE) return -VFVK_PIPELINE_FAILED;
    VkDescriptorBufferInfo inInfo{};
    inInfo.buffer = input.buffer;
    inInfo.offset = 0;
    inInfo.range = VK_WHOLE_SIZE;
    VkDescriptorBufferInfo outInfo{};
    outInfo.buffer = dstImg.buffer;
    outInfo.offset = 0;
    outInfo.range = VK_WHOLE_SIZE;
    VkDescriptorBufferInfo paramInfo{};
    paramInfo.buffer = g->fusedParamBufs[slot];
    paramInfo.offset = 0;
    paramInfo.range = sizeof(FusedParams);
    if (!g->gradeLutReady) return -VFVK_NOT_INITIALIZED;
    VkDescriptorImageInfo lutInfo{};
    lutInfo.sampler = g->gradeLutSampler;
    lutInfo.imageView = g->gradeLutView;
    lutInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorImageInfo shadeInfo{};
    shadeInfo.sampler = g->shadeSampler;
    shadeInfo.imageView = shadeView;
    shadeInfo.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkDescriptorBufferInfo greenInfo{};
    greenInfo.buffer=g->fusedGreenBufs[slot];greenInfo.offset=0;greenInfo.range=VK_WHOLE_SIZE;
    VkWriteDescriptorSet writes[6]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = g->fusedSets[slot];
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &inInfo;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = g->fusedSets[slot];
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &outInfo;
    writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet = g->fusedSets[slot];
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[2].pBufferInfo = &paramInfo;
    writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[3].dstSet = g->fusedSets[slot];
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[3].pImageInfo = &lutInfo;
    writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[4].dstSet = g->fusedSets[slot];
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[4].pImageInfo = &shadeInfo;
    writes[5].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[5].dstSet=g->fusedSets[slot];writes[5].dstBinding=5;
    writes[5].descriptorCount=1;writes[5].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[5].pBufferInfo=&greenInfo;
    vkUpdateDescriptorSets(g->device, 6, writes, 0, nullptr);

    VkExportSemaphoreCreateInfo exportInfo{};
    exportInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exportInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semInfo.pNext = &exportInfo;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(g->device, &semInfo, nullptr, &sem) != VK_SUCCESS) {
        return -VFVK_SUBMIT_FAILED;
    }
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult vr = vkBeginCommandBuffer(cmd, &begin);
    if (vr != VK_SUCCESS) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkBufferMemoryBarrier inBarrier{};
    inBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    inBarrier.srcAccessMask = 0;
    inBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    inBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    inBarrier.dstQueueFamilyIndex = g->queueFamily;
    inBarrier.buffer = input.buffer;
    inBarrier.offset = 0;
    inBarrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &inBarrier, 0, nullptr);
    {
        VkBufferMemoryBarrier acquire{};
        acquire.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        acquire.srcAccessMask = 0;
        acquire.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        acquire.dstQueueFamilyIndex = g->queueFamily;
        acquire.buffer = dstImg.buffer;
        acquire.offset = 0;
        acquire.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &acquire, 0, nullptr);
    }
    const bool timed = gFusedTiming && g->fusedQueries != VK_NULL_HANDLE;
    // Field log: the slot is idle (checked above), so its previous
    // timestamps are final; read without waiting, aggregate, log per window.
    if (timed && g->fusedQueryWritten[slot]) {
        uint64_t t[3];
        if (vkGetQueryPoolResults(g->device, g->fusedQueries, uint32_t(slot) * 3u, 3, sizeof(t), t, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            const double green = double(t[1] - t[0]) * g->fusedTsPeriodNs * 1e-6;
            const double main = double(t[2] - t[1]) * g->fusedTsPeriodNs * 1e-6;
            g->fusedLogGreen += green; g->fusedLogMain += main;
            g->fusedLogGreenMax = std::max(g->fusedLogGreenMax, green);
            g->fusedLogMainMax = std::max(g->fusedLogMainMax, main);
            if (++g->fusedLogN >= (g->fusedLogged ? 120u : 10u)) {
                g->fusedLogged = true;
                LOGI("vf-vk: fused gpu %dx%d->%dx%d path=%d green=%.2f/%.2f main=%.2f/%.2f total=%.2f ms (avg/max, n=%u)",
                     g->fusedLogDims[0], g->fusedLogDims[1], g->fusedLogDims[2], g->fusedLogDims[3], g->fusedLogPath,
                     g->fusedLogGreen / g->fusedLogN, g->fusedLogGreenMax, g->fusedLogMain / g->fusedLogN, g->fusedLogMainMax,
                     (g->fusedLogGreen + g->fusedLogMain) / g->fusedLogN, g->fusedLogN);
                g->fusedLogN = 0; g->fusedLogGreen = g->fusedLogMain = g->fusedLogGreenMax = g->fusedLogMainMax = 0;
            }
        }
    }
    if (timed) {
        vkCmdResetQueryPool(cmd, g->fusedQueries, uint32_t(slot) * 3u, 3);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g->fusedQueries, uint32_t(slot) * 3u);
    }
    vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,
                           g->fusedPipelineLayout,0,1,&g->fusedSets[slot],0,nullptr);
    if (dualGreen) {
        // vf_dualgreen: one 2x2 cell per invocation, 8x8 groups (16x16 px).
        // Interior pipeline + compact border dispatch when the window path
        // applies (even sensor-x origin and pitch, >= 5 cells per axis);
        // else the all-cells pipeline. Same counts as the shader's borderCell.
        const int cw = params.cDims[0], ch = params.cDims[1];
        const int cellsX = (cw + 1) / 2, cellsY = (ch + 1) / 2;
        VkPipeline green = VK_NULL_HANDLE;
        if ((params.cOrigin[0] & 1) == 0 && (params.cPitch & 1) == 0 && cellsX >= 5 && cellsY >= 5 &&
            dgGreenPipe(g, 2) != VK_NULL_HANDLE) green = dgGreenInterior(g, params);
        const bool split = green != VK_NULL_HANDLE;
        if (!split) green = dgGreenPipe(g, 0);
        if (green == VK_NULL_HANDLE) {
            g->dgReady = false;   // next frame: MHC
            vkEndCommandBuffer(cmd);
            vkDestroySemaphore(g->device, sem, nullptr);
            return -VFVK_PIPELINE_FAILED;
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, green);
        const uint32_t span = 16u;   // vf_dualgreen: 8x8 cells = 16x16 px per group
        vkCmdDispatch(cmd, (uint32_t(cw) + span - 1) / span, (uint32_t(ch) + span - 1) / span, 1);
        if (split) {
            const int xr = std::max(2, (cw - 4) / 2), yb = std::max(2, (ch - 3) / 2);
            const uint32_t border = uint32_t(2 * cellsX + (yb - 2) * (2 + cellsX - xr) + (cellsY - yb) * cellsX);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->dgGreenPipes[2]);
            vkCmdDispatch(cmd, (border + 63) / 64, 1, 1);
        }
    } else {
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,g->fusedGreenPipeline);
        // vf_mhc_green: 16x16 invocations, 2 pixels of one row each.
        const uint32_t greenSpan = 16u * gFusedGreenPixels;
        vkCmdDispatch(cmd,(uint32_t(params.cDims[0])+greenSpan-1)/greenSpan,(uint32_t(params.cDims[1])+15)/16,1);
    }
    VkBufferMemoryBarrier greenBarrier{};
    greenBarrier.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    greenBarrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;greenBarrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    greenBarrier.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;greenBarrier.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    greenBarrier.buffer=g->fusedGreenBufs[slot];greenBarrier.offset=0;greenBarrier.size=VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,0,nullptr,1,&greenBarrier,0,nullptr);
    if (timed) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, g->fusedQueries, uint32_t(slot) * 3u + 1u);
    // Take-shape pipeline: path 1 only for crop == output (its fallback has
    // no downscale filter); path 2 only for ratios inside the shader's
    // 2:1 / 3:2 window with margin (its fallback always downscales; the
    // margin dwarfs GPU division error, so the all-path shader would take
    // the same branch). Anything else binds the all-path pipeline.
    VkPipeline fusedPipe = g->fusedPipeline;
    VkPipeline borderPipe = VK_NULL_HANDLE;   // path 3, 1:1 only
    int dgPath = 0;
    const uint32_t cellsX = (uint32_t(params.oDims[0]) + 1) / 2, cellsY = (uint32_t(params.oDims[1]) + 1) / 2;
    if (params.cDims[0] == params.oDims[0] && params.cDims[1] == params.oDims[1]) {
        // Interior pipeline + border pipeline (needs even pitch: the shader's
        // interior test; and >= 4 cells per axis for the border indexing).
        if (!dualGreen && g->fusedPathOverride != 0 && (params.cPitch & 1) == 0 && cellsX >= 4 && cellsY >= 4 &&
            fusedPath(g, 1) != VK_NULL_HANDLE && fusedPath(g, 3) != VK_NULL_HANDLE) {
            fusedPipe = g->fusedPathPipelines[0];
            borderPipe = g->fusedPathPipelines[2];
        }
    } else if (!dualGreen && g->fusedPathOverride != 0 && fusedDownscales(params) && fusedPath(g, 2) != VK_NULL_HANDLE) {
        fusedPipe = g->fusedPathPipelines[1];
    }
    if (g->fusedPathOverride == 0) { fusedPipe = g->fusedPipeline; borderPipe = VK_NULL_HANDLE; }
    if (dualGreen) {
        // Same take-shape choice for DualGreen; its 1:1 pass covers the border
        // cells itself. Never a non-DualGreen kernel: the planes differ.
        const bool one2one = params.cDims[0] == params.oDims[0] && params.cDims[1] == params.oDims[1];
        const bool scaled = !one2one && fusedDownscales(params);
        VkPipeline f = g->fusedPathOverride == 0 ? VK_NULL_HANDLE : one2one ? dgFusedAligned(g, params, gDualGreenGuard) : scaled ? dgFusedDownscale(g, params) : VK_NULL_HANDLE;
        dgPath = f == VK_NULL_HANDLE ? 0 : one2one ? 1 : 2;
        fusedPipe = f != VK_NULL_HANDLE ? f : dgFusedGeneric(g);
        borderPipe = VK_NULL_HANDLE;
        if (fusedPipe == VK_NULL_HANDLE) {
            vkEndCommandBuffer(cmd);
            vkDestroySemaphore(g->device, sem, nullptr);
            return -VFVK_PIPELINE_FAILED;
        }
    }
    const int pathUsed = dualGreen ? dgPath : fusedPipe == g->fusedPathPipelines[0] ? 1 : fusedPipe == g->fusedPathPipelines[1] ? 2 : 0;
    if (pathUsed != g->fusedLogPath || params.cDims[0] != g->fusedLogDims[0] || params.oDims[0] != g->fusedLogDims[2]) {
        g->fusedLogN = 0; g->fusedLogGreen = g->fusedLogMain = g->fusedLogGreenMax = g->fusedLogMainMax = 0;
    }
    g->fusedLogPath = pathUsed;
    g->fusedLogDims[0] = params.cDims[0]; g->fusedLogDims[1] = params.cDims[1];
    g->fusedLogDims[2] = params.oDims[0]; g->fusedLogDims[3] = params.oDims[1];
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,fusedPipe);
    bindRecordCube(g, cmd, g->fusedPipelineLayout);
    // vf_mhcyuv: 16x16 invocations, each owning a complete 2x2 cell.
    // https://docs.vulkan.org/spec/latest/chapters/dispatch.html
    const uint32_t pairs = (uint32_t)(params.oDims[0] + 1) / 2;
    const uint32_t gx = (pairs + 15) / 16;
    const uint32_t gy = (uint32_t)(params.oDims[1] + 31) / 32;
    vkCmdDispatch(cmd, gx, gy, 1);
    if (borderPipe != VK_NULL_HANDLE) {
        // Border cells (disjoint from the interior dispatch's writes).
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, borderPipe);
        const uint32_t borderCells = 4 * cellsX + 4 * (cellsY - 4);
        vkCmdDispatch(cmd, (borderCells + 255) / 256, 1, 1);
    }
    if (timed) {
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->fusedQueries, uint32_t(slot) * 3u + 2u);
        g->fusedQueryWritten[slot] = true;
    }
    inBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    inBarrier.dstAccessMask = 0;
    inBarrier.srcQueueFamilyIndex = g->queueFamily;
    inBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &inBarrier, 0, nullptr);
    VkBufferMemoryBarrier outBarrier{};
    outBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    outBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    outBarrier.dstAccessMask = 0;
    outBarrier.srcQueueFamilyIndex = g->queueFamily;
    outBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    outBarrier.buffer = dstImg.buffer;
    outBarrier.offset = 0;
    outBarrier.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &outBarrier, 0, nullptr);
    vr = vkEndCommandBuffer(cmd);
    if (vr != VK_SUCCESS) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &sem;
    VkFence gateF = gateFence(g);
    if (gateF == VK_NULL_HANDLE) {
        vkDestroySemaphore(g->device, sem, nullptr);
        return -VFVK_SUBMIT_FAILED;
    }
    vr = vkQueueSubmit(g->queue, 1, &submit, gateF);
    if (vr != VK_SUCCESS) {
        g->gateFencePool.push_back(gateF);
        vkDestroySemaphore(g->device, sem, nullptr);
        return vr == VK_ERROR_DEVICE_LOST ? -VFVK_DEVICE_LOST : -VFVK_SUBMIT_FAILED;
    }
    VkSemaphoreGetFdInfoKHR fdInfo{};
    fdInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
    fdInfo.semaphore = sem;
    fdInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    int fd = -1;
    vr = g->getSemFd(g->device, &fdInfo, &fd);
    // A5: the semaphore lives until the submit's fence signals.
    slotSubmitted(g, {gateKey(g->twinFusedCmd[slot]), gateKey(g->fusedSets[slot]), gateKey(g->fusedParamBufs[slot])}, gateF, sem);
    if (vr != VK_SUCCESS || fd < 0) {
        return -VFVK_SUBMIT_FAILED;
    }
    return fd;
}

// ---- Post-record stabilization warp (vf_stabwarp.comp) -------------------
// Tight-P010 storage buffer in (one decoded frame, host-uploaded through
// a persistently-mapped staging buffer) + OUR P010 staging storage buffer
// out (importP010Out validation, shared yuvOuts cache). Single command
// buffer + blocking fence submit: the pass runs on a background thread
// after the take, so no twin ping-pong and no fd export. Plain VFVK_*
// return codes (non-negative, unlike the fd-exporting submits).
bool createStabPipeline(Context* ctx, const uint32_t* code, size_t words) {
    VkShaderModuleCreateInfo modInfo{};
    modInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    modInfo.codeSize = words * sizeof(uint32_t);
    modInfo.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(ctx->device, &modInfo, nullptr, &module) != VK_SUCCESS) {
        LOGW("vf-vk: stab shader module failed");
        return false;
    }
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = 2;
    setInfo.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(ctx->device, &setInfo, nullptr, &ctx->stabSetLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(ctx->device, module, nullptr);
        return false;
    }
    VkPushConstantRange push{};
    push.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push.size = sizeof(StabWarpParams);
    VkPipelineLayoutCreateInfo pipeLayoutInfo{};
    pipeLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeLayoutInfo.setLayoutCount = 1;
    pipeLayoutInfo.pSetLayouts = &ctx->stabSetLayout;
    pipeLayoutInfo.pushConstantRangeCount = 1;
    pipeLayoutInfo.pPushConstantRanges = &push;
    if (vkCreatePipelineLayout(ctx->device, &pipeLayoutInfo, nullptr,
                               &ctx->stabPipelineLayout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(ctx->device, ctx->stabSetLayout, nullptr);
        ctx->stabSetLayout = VK_NULL_HANDLE;
        vkDestroyShaderModule(ctx->device, module, nullptr);
        return false;
    }
    VkComputePipelineCreateInfo pipeInfo{};
    pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = module;
    pipeInfo.stage.pName = "main";
    pipeInfo.layout = ctx->stabPipelineLayout;
    VkResult r = vkCreateComputePipelines(ctx->device, pipelineCacheFor(ctx), 1, &pipeInfo, nullptr,
                                          &ctx->stabPipeline);
    vkDestroyShaderModule(ctx->device, module, nullptr);
    if (r != VK_SUCCESS) {
        LOGW("vf-vk: stab compute pipeline failed %d", r);
        return false;
    }
    savePipelineCache(ctx);
    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 2;
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(ctx->device, &poolInfo, nullptr, &ctx->stabPool) != VK_SUCCESS) {
        return false;
    }
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = ctx->stabPool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &ctx->stabSetLayout;
    if (vkAllocateDescriptorSets(ctx->device, &allocInfo, &ctx->stabSet) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferAllocateInfo cmdInfo{};
    cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdInfo.commandPool = ctx->commandPool;
    cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(ctx->device, &cmdInfo, &ctx->stabCmd) != VK_SUCCESS) {
        LOGW("vf-vk: stab command buffer failed");
        return false;
    }
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(ctx->device, &fenceInfo, nullptr, &ctx->stabFence) != VK_SUCCESS) {
        LOGW("vf-vk: stab fence failed");
        return false;
    }
    return true;
}

// Tight-P010 upload staging for one WxH frame (host-visible + coherent,
// mapped persistently): Y rows of W u16 + H/2 chroma rows of W u16.
bool createStabStaging(Context* ctx, int w, int h) {
    const uint64_t bytes = (uint64_t)w * (uint64_t)h * 3;
    VkBufferCreateInfo bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = bytes;
    bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(ctx->device, &bufInfo, nullptr, &ctx->stabStaging) != VK_SUCCESS) {
        LOGW("vf-vk: stab staging buffer failed");
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(ctx->device, ctx->stabStaging, &req);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(ctx->gpu, &memProps);
    uint32_t memType = pickMemoryTypeProps(
        req.memoryTypeBits, memProps,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (memType == UINT32_MAX) {
        LOGW("vf-vk: stab staging: no coherent type");
        return false;
    }
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.size;
    alloc.memoryTypeIndex = memType;
    if (vkAllocateMemory(ctx->device, &alloc, nullptr, &ctx->stabStagingMem) != VK_SUCCESS) {
        LOGW("vf-vk: stab staging alloc failed");
        return false;
    }
    if (vkBindBufferMemory(ctx->device, ctx->stabStaging, ctx->stabStagingMem, 0) != VK_SUCCESS) {
        LOGW("vf-vk: stab staging bind failed");
        return false;
    }
    if (vkMapMemory(ctx->device, ctx->stabStagingMem, 0, req.size, 0,
                    &ctx->stabStagingMap) != VK_SUCCESS) {
        LOGW("vf-vk: stab staging map failed");
        ctx->stabStagingMap = nullptr;
        return false;
    }
    ctx->stabW = w;
    ctx->stabH = h;
    return true;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfStab_initStabNative(JNIEnv* env, jobject, jbyteArray spv,
                                              jint width, jint height) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (width <= 0 || height <= 0 || width > VFVK_MAX_EDGE || height > VFVK_MAX_EDGE ||
        (width % 2) != 0 || (height % 2) != 0) {
        return VFVK_BAD_ARGUMENT;
    }
    if (g->stabPipeline != VK_NULL_HANDLE) {
        // Idempotent per dims: a same-size re-init is a no-op, a new size
        // reallocates the staging (the pipeline itself is size-agnostic).
        if (g->stabW == width && g->stabH == height) return VFVK_OK;
        if (g->stabStagingMap != nullptr && g->stabStagingMem != VK_NULL_HANDLE)
            vkUnmapMemory(g->device, g->stabStagingMem);
        g->stabStagingMap = nullptr;
        if (g->stabStaging != VK_NULL_HANDLE)
            vkDestroyBuffer(g->device, g->stabStaging, nullptr);
        g->stabStaging = VK_NULL_HANDLE;
        if (g->stabStagingMem != VK_NULL_HANDLE)
            vkFreeMemory(g->device, g->stabStagingMem, nullptr);
        g->stabStagingMem = VK_NULL_HANDLE;
        g->stabW = 0;
        g->stabH = 0;
        if (!createStabStaging(g, width, height)) {
            destroyStab(g);
            return VFVK_DEVICE_FAILED;
        }
        return VFVK_OK;
    }
    if (!spv || env->GetArrayLength(spv) % 4 != 0) return VFVK_BAD_ARGUMENT;
    jsize bytes = env->GetArrayLength(spv);
    std::vector<uint32_t> code(bytes / 4);
    env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(code.data()));
    if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    if (!createStabPipeline(g, code.data(), code.size()) ||
        !createStabStaging(g, width, height)) {
        destroyStab(g);
        return VFVK_PIPELINE_FAILED;
    }
    LOGI("vf-vk: stab warp pipeline ready %dx%d", width, height);
    return VFVK_OK;
}

// One decoded frame into the tight-P010 staging: Y rows then interleaved
// UV rows, u16 units, 10-bit codes in the upper bits (grade convention).
// 8-bit decoder output upscales video-range (v<<2); 10-bit copies as-is
// (decoder P010 matches the codec P010 convention by construction).
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfStab_stabUploadNative(
    JNIEnv* env, jobject, jobject yBuf, jobject uBuf, jobject vBuf,
    jint yStrideB, jint uStrideB, jint vStrideB,
    jint uPxB, jint vPxB, jint width, jint height, jboolean is10Bit) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (g->stabStagingMap == nullptr || g->stabW != width || g->stabH != height) {
        return VFVK_BAD_ARGUMENT;
    }
    // S1: the staging buffer is the previous warp's input; never overwrite
    // it while that warp may still be reading (see A1 / stabPending).
    if (g->stabPending) {
        if (vkGetFenceStatus(g->device, g->stabFence) == VK_NOT_READY) return VFVK_BUSY;
        vkResetFences(g->device, 1, &g->stabFence);
        g->stabPending = false;
    }
    if (!yBuf || !uBuf || !vBuf) return VFVK_BAD_ARGUMENT;
    if (width <= 0 || height <= 0 || (width % 2) != 0 || (height % 2) != 0) {
        return VFVK_BAD_ARGUMENT;
    }
    const int pxB = is10Bit ? 2 : 1;
    // S3: the 10-bit path loads 2 bytes per chroma sample, so a 1-byte pixel
    // stride would read one byte past the plane the capacity check allows.
    if (yStrideB < width * pxB || uStrideB < (width / 2) * uPxB ||
        vStrideB < (width / 2) * vPxB || uPxB < pxB || vPxB < pxB) {
        LOGW("vf-vk: stab upload strides implausible");
        return VFVK_BAD_ARGUMENT;
    }
    uint8_t* yPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(yBuf));
    uint8_t* uPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(uBuf));
    uint8_t* vPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(vBuf));
    if (!yPtr || !uPtr || !vPtr) return VFVK_BAD_ARGUMENT;
    const jlong yCap = env->GetDirectBufferCapacity(yBuf);
    const jlong uCap = env->GetDirectBufferCapacity(uBuf);
    const jlong vCap = env->GetDirectBufferCapacity(vBuf);
    // The last chroma sample needs only pxB bytes, not a full pixel stride:
    // interleaved U/V planes (Qualcomm P010, px stride 4) end 2 bytes short of
    // (w/2)*pxStride, which rejected every decoded frame ("planes too small").
    const int64_t yNeed = (int64_t)yStrideB * (height - 1) + (int64_t)width * pxB;
    const int64_t uNeed = (int64_t)uStrideB * (height / 2 - 1) + (int64_t)(width / 2 - 1) * uPxB + pxB;
    const int64_t vNeed = (int64_t)vStrideB * (height / 2 - 1) + (int64_t)(width / 2 - 1) * vPxB + pxB;
    if (yCap < yNeed || uCap < uNeed || vCap < vNeed) {
        LOGW("vf-vk: stab upload planes too small");
        return VFVK_BAD_ARGUMENT;
    }
    uint16_t* dst = static_cast<uint16_t*>(g->stabStagingMap);
    uint16_t* dstUv = dst + (int64_t)width * height;
    if (is10Bit) {
        for (int y = 0; y < height; ++y) {
            const uint8_t* row = yPtr + (int64_t)y * yStrideB;
            uint16_t* out = dst + (int64_t)y * width;
            for (int x = 0; x < width; ++x) {
                // Little-endian u16 load (ByteBuffer order is irrelevant).
                out[x] = (uint16_t)(row[x * 2] | (row[x * 2 + 1] << 8));
            }
        }
        for (int y = 0; y < height / 2; ++y) {
            const uint8_t* uRow = uPtr + (int64_t)y * uStrideB;
            const uint8_t* vRow = vPtr + (int64_t)y * vStrideB;
            uint16_t* out = dstUv + (int64_t)y * width;
            for (int x = 0; x < width / 2; ++x) {
                const uint8_t* us = uRow + (int64_t)x * uPxB;
                const uint8_t* vs = vRow + (int64_t)x * vPxB;
                out[x * 2] = (uint16_t)(us[0] | (us[1] << 8));
                out[x * 2 + 1] = (uint16_t)(vs[0] | (vs[1] << 8));
            }
        }
    } else {
        for (int y = 0; y < height; ++y) {
            const uint8_t* row = yPtr + (int64_t)y * yStrideB;
            uint16_t* out = dst + (int64_t)y * width;
            for (int x = 0; x < width; ++x) {
                out[x] = (uint16_t)(row[x] << 8);  // v<<2 code, stored <<6
            }
        }
        for (int y = 0; y < height / 2; ++y) {
            const uint8_t* uRow = uPtr + (int64_t)y * uStrideB;
            const uint8_t* vRow = vPtr + (int64_t)y * vStrideB;
            uint16_t* out = dstUv + (int64_t)y * width;
            for (int x = 0; x < width / 2; ++x) {
                out[x * 2] = (uint16_t)(uRow[(int64_t)x * uPxB] << 8);
                out[x * 2 + 1] = (uint16_t)(vRow[(int64_t)x * vPxB] << 8);
            }
        }
    }
    return VFVK_OK;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfStab_stabSubmitNative(
    JNIEnv* env, jobject, jobject p010Buffer, jintArray iparams, jfloatArray fparams) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return VFVK_NOT_INITIALIZED;
    if (g->stabPipeline == VK_NULL_HANDLE || g->stabCmd == VK_NULL_HANDLE ||
        g->stabFence == VK_NULL_HANDLE || g->stabStaging == VK_NULL_HANDLE) {
        return VFVK_PIPELINE_FAILED;
    }
    if (g->stabPending) {
        // A1: the previous warp outlived its bounded wait; never reset or
        // re-record under it.
        if (vkGetFenceStatus(g->device, g->stabFence) == VK_NOT_READY) return VFVK_BUSY;
        vkResetFences(g->device, 1, &g->stabFence);
        g->stabPending = false;
    }
    if (!p010Buffer || !iparams || !fparams) return VFVK_BAD_ARGUMENT;
    if (env->GetArrayLength(iparams) < 4 || env->GetArrayLength(fparams) < 9) {
        return VFVK_BAD_ARGUMENT;
    }
    AHardwareBuffer* dstBuf = AHardwareBuffer_fromHardwareBuffer(env, p010Buffer);
    if (!dstBuf) return VFVK_BAD_ARGUMENT;
    StabWarpParams params{};
    jint ii[4];
    // 9 floats = one homography for every row (legacy); 18 = row 0 + last row.
    const jsize nf = env->GetArrayLength(fparams) >= 18 ? 18 : 9;
    jfloat ff[18];
    env->GetIntArrayRegion(iparams, 0, 4, ii);
    env->GetFloatArrayRegion(fparams, 0, nf, ff);
    if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    const int w = ii[0], h = ii[1];
    const int yStrideB = ii[2], uvStrideB = ii[3];
    const int fw = w, fh = h;
    if (w != g->stabW || h != g->stabH || w <= 0 || h <= 0 ||
        w > VFVK_MAX_EDGE || h > VFVK_MAX_EDGE || (w % 2) != 0 || (h % 2) != 0) {
        return VFVK_BAD_ARGUMENT;
    }
    if (yStrideB < fw * 2 || uvStrideB < fw * 2 || (yStrideB % 2) != 0 ||
        (uvStrideB % 4) != 0) {
        LOGW("vf-vk: stab out strides implausible y=%d uv=%d %dx%d", yStrideB, uvStrideB, fw, fh);
        return VFVK_BAD_ARGUMENT;
    }
    params.dims[0] = w;
    params.dims[1] = h;
    params.srcStrides[0] = w;
    params.srcStrides[1] = w;
    params.outStrides[0] = yStrideB / 2;
    params.outStrides[1] = uvStrideB / 2;
    params.uvBase[0] = w * h * 2;
    params.uvBase[1] = yStrideB * fh;
    for (int i = 0; i < nf; ++i) {
        if (!std::isfinite(ff[i])) return VFVK_BAD_ARGUMENT;
    }
    for (int i = 0; i < 9; ++i) {
        params.mat0[i] = ff[i];
        params.mat1[i] = ff[nf == 18 ? 9 + i : i];
    }

    ImportedBuffer dstImg;
    {
        int rr = importP010Out(g, dstBuf, yStrideB, uvStrideB, fw, fh, &dstImg);
        if (rr != VFVK_OK) return rr;
    }
    VkDescriptorBufferInfo inInfo{};
    inInfo.buffer = g->stabStaging;
    inInfo.offset = 0;
    inInfo.range = VK_WHOLE_SIZE;
    VkDescriptorBufferInfo outInfo{};
    outInfo.buffer = dstImg.buffer;
    outInfo.offset = 0;
    outInfo.range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = g->stabSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &inInfo;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = g->stabSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &outInfo;
    vkUpdateDescriptorSets(g->device, 2, writes, 0, nullptr);

    VkCommandBuffer cmd = g->stabCmd;
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    VkResult vr = vkBeginCommandBuffer(cmd, &begin);
    if (vr != VK_SUCCESS) {
        return vr == VK_ERROR_DEVICE_LOST ? VFVK_DEVICE_LOST : VFVK_SUBMIT_FAILED;
    }
    // Host upload above happened-before this call (same thread): make it
    // visible to the shader read.
    {
        VkBufferMemoryBarrier upload{};
        upload.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        upload.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        upload.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        upload.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        upload.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        upload.buffer = g->stabStaging;
        upload.offset = 0;
        upload.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &upload,
                             0, nullptr);
    }
    // Re-acquire the staging output from FOREIGN (the CPU copy released it).
    {
        VkBufferMemoryBarrier acquire{};
        acquire.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        acquire.srcAccessMask = 0;
        acquire.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        acquire.dstQueueFamilyIndex = g->queueFamily;
        acquire.buffer = dstImg.buffer;
        acquire.offset = 0;
        acquire.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &acquire,
                             0, nullptr);
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g->stabPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                            g->stabPipelineLayout, 0, 1, &g->stabSet, 0, nullptr);
    vkCmdPushConstants(cmd, g->stabPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(params), &params);
    const uint32_t gx = (uint32_t)(w + 15) / 16;
    const uint32_t gy = (uint32_t)(h + 15) / 16;
    vkCmdDispatch(cmd, gx, gy, 1);
    // Release for the CPU copy path: ownership back to FOREIGN; the fence
    // below carries wall-time completion (no fd export on this stage).
    {
        VkBufferMemoryBarrier release{};
        release.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        release.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        release.dstAccessMask = 0;
        release.srcQueueFamilyIndex = g->queueFamily;
        release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        release.buffer = dstImg.buffer;
        release.offset = 0;
        release.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 1, &release,
                             0, nullptr);
    }
    vr = vkEndCommandBuffer(cmd);
    if (vr != VK_SUCCESS) {
        return vr == VK_ERROR_DEVICE_LOST ? VFVK_DEVICE_LOST : VFVK_SUBMIT_FAILED;
    }
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    vr = vkQueueSubmit(g->queue, 1, &submit, g->stabFence);
    if (vr != VK_SUCCESS) {
        return vr == VK_ERROR_DEVICE_LOST ? VFVK_DEVICE_LOST : VFVK_SUBMIT_FAILED;
    }
    g->stabPending = true;
    vr = vkWaitForFences(g->device, 1, &g->stabFence, VK_TRUE, 5000000000ULL);
    if (vr == VK_SUCCESS) {
        vkResetFences(g->device, 1, &g->stabFence);
        g->stabPending = false;
    }
    if (vr != VK_SUCCESS) {
        return vr == VK_ERROR_DEVICE_LOST ? VFVK_DEVICE_LOST : VFVK_SUBMIT_FAILED;
    }
    return VFVK_OK;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_VfStab_resetStabNative(JNIEnv*, jobject) {
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (g == nullptr) return;
    vkDeviceWaitIdle(g->device);
    destroyStab(g);
}


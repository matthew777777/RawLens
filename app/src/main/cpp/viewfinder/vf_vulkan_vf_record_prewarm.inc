// ---- Recorder pipelines ahead of the take ---------------------------------
// Builds the recorder's device and every pipeline the next take will bind,
// outside vkMutex so the viewfinder keeps drawing. Compiled from nothing
// (first take after an install or update) this takes seconds; it used to block
// the tap on the record button, and what was missing here (burned-in LUT,
// DualGreen take shape, live stabilization) still did.
//
// [spvs]: device, f16, grade, grade-yuv, fused, monitor, live stabilization.
// [shape]: red CFA place (-1 unknown), crop w, h, output w, h, profile wire id,
// DualGreen guard, 4:2:2. Only a guess at the take: a wrong one costs nothing
// but the late compile that take would have had anyway.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_VfVulkan_prewarmRecordNative(JNIEnv* env, jobject, jobjectArray spvs, jboolean bakeLut,
                                                      jintArray shape, jboolean forGpuEncoder,
                                                      jboolean eightBitDevelop, jboolean eightBitStab) {
    constexpr int kSpvs = 7, kShape = 8;
    if (!spvs || env->GetArrayLength(spvs) != kSpvs || !shape || env->GetArrayLength(shape) != kShape) return VFVK_BAD_ARGUMENT;
    jint sh[kShape];
    env->GetIntArrayRegion(shape, 0, kShape, sh);
    std::vector<uint32_t> code[kSpvs];
    for (int i = 1; i < kSpvs; ++i) {
        auto spv = static_cast<jbyteArray>(env->GetObjectArrayElement(spvs, i));
        const jsize bytes = spv ? env->GetArrayLength(spv) : 0;
        if (bytes <= 0 || bytes % 4 != 0) return VFVK_BAD_ARGUMENT;
        code[i].resize(bytes / 4);
        env->GetByteArrayRegion(spv, 0, bytes, reinterpret_cast<jbyte*>(code[i].data()));
        env->DeleteLocalRef(spv);
        if (env->ExceptionCheck()) return VFVK_BAD_ARGUMENT;
    }
    // Take the idle recorder device out of its parking place, if there is one:
    // nobody else can reach it until it is put back.
    Context* ctx = nullptr;
    {
        const std::lock_guard<std::mutex> vkGuard(vkMutex);
        if (recordSessionActive) return VFVK_BUSY;
        std::swap(ctx, parkedCtx);
    }
    if (ctx == nullptr) {
        const int r = createContext(env, static_cast<jbyteArray>(env->GetObjectArrayElement(spvs, 0)), true, forGpuEncoder == JNI_TRUE, &ctx);
        if (r != VFVK_OK) return r;
    }
    const bool lut = bakeLut == JNI_TRUE;
    if (ctx->yuvPipeline != VK_NULL_HANDLE && (ctx->prewarmedLut != lut || ctx->out8 != (eightBitDevelop == JNI_TRUE)))
        releaseSessionResources(ctx);
    // Without 16-bit stores there are no NV12 shaders; the take then finds out itself.
    if ((eightBitDevelop || eightBitStab) && !ctx->storage16) {
        destroyContext(ctx);
        return VFVK_NO_EXTENSION;
    }
    ctx->out8 = eightBitDevelop == JNI_TRUE;
    // Same order and fallbacks as the take's own init calls, which skip what exists.
    bool ok = ctx->f16Pipeline != VK_NULL_HANDLE || createLinkedPipeline(ctx, code[1].data(), code[1].size(), &ctx->f16Pipeline);
    if (ok && ctx->yuvPipeline == VK_NULL_HANDLE) {
        releaseSessionResources(ctx);
        ok = createGradePipeline(ctx, code[2].data(), code[2].size()) && ensureTwinResources(ctx) &&
            createYuvPipeline(ctx, code[3].data(), code[3].size());
        if (ok && !(createFusedPipeline(ctx, code[4].data(), code[4].size()) && createFusedParams(ctx))) destroyFused(ctx);
        ok = ok && createPreviewPipeline(ctx, code[5].data(), code[5].size());
    }
    if (ok && ctx->dgReady && sh[0] >= 0 && sh[0] <= 3 && sh[3] > 0 && sh[4] > 0) {
        FusedParams p{};
        p.cChans[0] = sh[0]; p.cChans[3] = 3 - sh[0];
        p.cDims[0] = sh[1]; p.cDims[1] = sh[2];
        p.oDims[0] = sh[3]; p.oDims[1] = sh[4];
        p.cPitch = sh[1];
        const int yStrideB = sh[3] * 2, uvStrideB = sh[3] * (sh[7] ? 4 : 2);  // allocateBuffers
        p.gMisc[1] = float(yStrideB / 2); p.gMisc[2] = float(uvStrideB / 2); p.gMisc[3] = float(int64_t(yStrideB) * sh[4]);
        p.sDims[3] = sh[5] | (sh[7] ? 16 : 0) | (sh[6] ? 32 : 0);
        dgGreenPipe(ctx, 2);
        dgGreenInterior(ctx, p);
        const VkPipeline shape = ctx->fusedPathOverride == 0 ? VK_NULL_HANDLE
            : sh[1] == sh[3] && sh[2] == sh[4] ? dgFusedAligned(ctx, p, sh[6] != 0)
            : fusedDownscales(p) ? dgFusedDownscale(ctx, p) : VK_NULL_HANDLE;
        if (shape == VK_NULL_HANDLE) dgFusedGeneric(ctx);
    }
    if (ok && ctx->fusedPipeline != VK_NULL_HANDLE && sh[0] < 0 && ctx->fusedPathOverride != 0) {   // MHC
        if (sh[1] == sh[3] && sh[2] == sh[4]) { fusedPath(ctx, 1); fusedPath(ctx, 3); } else fusedPath(ctx, 2);
    }
    // Optional: without it a stabilized take builds (or refuses) it itself.
    if (ctx->stabLive.pipeline != VK_NULL_HANDLE && ctx->stabLive.out8 != (eightBitStab == JNI_TRUE)) destroyStabLive(ctx);
    if (ok && ctx->stabLive.pipeline == VK_NULL_HANDLE && !createStabLivePipeline(ctx, code[6])) destroyStabLive(ctx);
    ctx->stabLive.out8 = eightBitStab == JNI_TRUE;
    const std::lock_guard<std::mutex> vkGuard(vkMutex);
    if (!ok || recordSessionActive || parkedCtx != nullptr) {
        destroyContext(ctx);
        return ok ? VFVK_OK : VFVK_PIPELINE_FAILED;
    }
    ctx->prewarmedLut = lut;
    parkedCtx = ctx;
    LOGI("vf-vk: recorder pipelines ready ahead of the take lut=%d shape=%d %dx%d->%dx%d", lut, sh[0], sh[1], sh[2], sh[3], sh[4]);
    return VFVK_OK;
}

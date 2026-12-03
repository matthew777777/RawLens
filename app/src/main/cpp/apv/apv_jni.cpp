// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// JNI bridge for com.matthew.rawlens.ApvVideoEncoder: APV 422-10 Vulkan
// compute encoder (tools/apv-vk, RFC 9924). Input is the recorder's own
// tight P010 staging (BLOB AHardwareBuffer, CPU-readable); output is one MP4
// sample (au_size + access unit) written into a direct ByteBuffer.
#include <android/asset_manager_jni.h>
#include <android/hardware_buffer_jni.h>
#include <android/log.h>
#include <jni.h>

#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "apv_encoder.h"

#define LOG_TAG "apv-vk"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

struct Handle {
    apv::Encoder* enc = nullptr;
    int width = 0, height = 0;
    std::mutex mu;  // two copy workers may call encode concurrently
    std::vector<uint8_t> au;
    double gpuMs = 0, wallMs = 0;
};

void raise(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls != nullptr) env->ThrowNew(cls, msg.c_str());
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeCreate(JNIEnv* env, jclass, jobject assets, jint width,
                                                      jint height) {
    static const char* kNames[apv::kShaderCount] = {"dct_quant_p010", "entropy_count", "layout",
                                                    "entropy_write", "entropy_zero"};
    AAssetManager* mgr = AAssetManager_fromJava(env, assets);
    std::vector<uint32_t> code[apv::kShaderCount];
    apv::EncoderConfig cfg;
    cfg.width = width;
    cfg.height = height;
    cfg.p010 = true;
    for (int i = 0; i < apv::kShaderCount; ++i) {
        const std::string name = std::string("spirv/apv/") + kNames[i] + ".spv";
        AAsset* a = mgr ? AAssetManager_open(mgr, name.c_str(), AASSET_MODE_BUFFER) : nullptr;
        const off_t len = a ? AAsset_getLength(a) : 0;
        bool ok = len > 0 && len % 4 == 0;
        if (ok) {
            code[i].resize(size_t(len) / 4);
            ok = AAsset_read(a, code[i].data(), size_t(len)) == len;
        }
        if (a) AAsset_close(a);
        if (!ok) {
            raise(env, "bad SPIR-V asset " + name);
            return 0;
        }
        cfg.spv[i] = code[i].data();
        cfg.spvBytes[i] = size_t(len);
    }
    std::string err;
    apv::Encoder* enc = apv::Encoder::create(cfg, &err);
    if (!enc) {
        raise(env, "APV encoder init failed: " + err);
        return 0;
    }
    auto* h = new Handle();
    h->enc = enc;
    h->width = width;
    h->height = height;
    LOGI("APV encoder %dx%d on %s", width, height, enc->deviceName());
    return reinterpret_cast<jlong>(h);
}

// Encodes one P010 staging frame. Returns the sample size written into `out`
// (direct ByteBuffer, from position 0), or a negative code:
// -1 bad args, -2 lock failed, -3 encode failed, -4 `out` too small.
extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeEncode(JNIEnv* env, jclass, jlong handle, jobject p010,
                                                      jint yStrideB, jint uvStrideB, jint qp, jobject out) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h || !p010 || !out) return -1;
    AHardwareBuffer* src = AHardwareBuffer_fromHardwareBuffer(env, p010);
    uint8_t* dst = static_cast<uint8_t*>(env->GetDirectBufferAddress(out));
    const jlong cap = env->GetDirectBufferCapacity(out);
    if (!src || !dst || yStrideB < h->width * 2 || uvStrideB < h->width * 2) return -1;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(src, &desc);
    const uint64_t need = uint64_t(yStrideB) * h->height + uint64_t(uvStrideB) * ((h->height + 1) / 2);
    if (desc.format != AHARDWAREBUFFER_FORMAT_BLOB || desc.width < need) return -1;
    std::lock_guard<std::mutex> lock(h->mu);
    void* ptr = nullptr;
    if (AHardwareBuffer_lock(src, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &ptr) != 0 || !ptr) return -2;
    const uint8_t* y = static_cast<const uint8_t*>(ptr);
    h->enc->uploadP010(y, size_t(yStrideB), y + size_t(yStrideB) * h->height, size_t(uvStrideB));
    AHardwareBuffer_unlock(src, nullptr);
    h->au.clear();
    apv::EncodeTimes t;
    std::string err;
    if (!h->enc->encode(qp, h->au, &t, &err)) {
        LOGW("APV encode failed: %s", err.c_str());
        return -3;
    }
    h->gpuMs = h->gpuMs == 0 ? t.gpuMs : h->gpuMs * 0.9 + t.gpuMs * 0.1;
    h->wallMs = h->wallMs == 0 ? t.wallMs : h->wallMs * 0.9 + t.wallMs * 0.1;
    if (jlong(h->au.size()) > cap) return -4;
    memcpy(dst, h->au.data(), h->au.size());
    return jint(h->au.size());
}

// [gpu ms EMA, encode wall ms EMA]
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeTimes(JNIEnv* env, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    jfloat v[2] = {h ? float(h->gpuMs) : 0.f, h ? float(h->wallMs) : 0.f};
    jfloatArray a = env->NewFloatArray(2);
    if (a) env->SetFloatArrayRegion(a, 0, 2, v);
    return a;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeDecoderConfig(JNIEnv* env, jclass, jint width, jint height) {
    std::vector<uint8_t> c = apv::apvDecoderConfig(width, height);
    jbyteArray a = env->NewByteArray(jsize(c.size()));
    if (a) env->SetByteArrayRegion(a, 0, jsize(c.size()), reinterpret_cast<const jbyte*>(c.data()));
    return a;
}

extern "C" JNIEXPORT void JNICALL
Java_com_matthew_rawlens_ApvVideoEncoder_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    auto* h = reinterpret_cast<Handle*>(handle);
    if (!h) return;
    {
        std::lock_guard<std::mutex> lock(h->mu);
        delete h->enc;
        h->enc = nullptr;
    }
    delete h;
}

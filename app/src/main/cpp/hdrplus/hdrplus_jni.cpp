// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// JNI bridge for com.matthew.rawlens.HdrPlusVulkan. Native methods throw
// java.lang.RuntimeException with the core's message on failure.
#include <android/asset_manager_jni.h>
#include <android/log.h>
#include <jni.h>
#include <stdint.h>
#include <stdio.h>

#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <vector>

#include "hdrplus_host.h"
#include "hdrplus_parallel.h"

#define HDRPLUS_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "hdrplus", __VA_ARGS__)
#define HDRPLUS_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "hdrplus", __VA_ARGS__)

static void throw_runtime(JNIEnv* env, const char* msg) {
    jclass cls = env->FindClass("java/lang/RuntimeException");
    if (cls != nullptr) env->ThrowNew(cls, msg != nullptr ? msg : "hdrplus error");
}

static void throw_oom(JNIEnv* env, const char* msg) {
    jclass cls = env->FindClass("java/lang/OutOfMemoryError");
    if (cls != nullptr)
        env->ThrowNew(cls, msg != nullptr ? msg : "hdrplus out of memory");
}

// malloc-backed direct buffers for the packed HDR+ frames and merge
// output: ByteBuffer.allocateDirect is charged to the 512MB Java heap
// (largeHeap is already on) and OOMs past ~12 frames at 12MP (logcat
// 2026-10-11, HdrPlusMerge.packFrame), while malloc memory is not. The
// registry makes free idempotent and refuses foreign (ART-owned) buffers,
// so a stray free can neither corrupt the heap nor double-free.
static std::mutex gAllocMutex;
static std::unordered_set<void*> gAllocs;

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeInit(JNIEnv* env, jobject /*thiz*/,
                                                  jobject assetManager, jstring cachePath) {
    char errmsg[512];
    HdrPlusContext* ctx = hdrplus_create(errmsg, sizeof(errmsg));
    if (ctx == nullptr) {
        HDRPLUS_LOGE("create failed: %s", errmsg);
        throw_runtime(env, errmsg);
        return 0;
    }
    if (cachePath != nullptr) {
        const char* path = env->GetStringUTFChars(cachePath, nullptr);
        if (path != nullptr) {
            hdrplus_set_pipeline_cache_path(ctx, path);
            env->ReleaseStringUTFChars(cachePath, path);
        }
    }
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    const int n = hdrplus_load_shaders(ctx, mgr, errmsg, sizeof(errmsg));
    if (n < 0) {
        HDRPLUS_LOGE("shader load failed: %s", errmsg);
        hdrplus_destroy(ctx);
        throw_runtime(env, errmsg);
        return 0;
    }
    HDRPLUS_LOGI("init: %d shader modules", n);
    return (jlong)(uintptr_t)ctx;
}

JNIEXPORT void JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeRelease(JNIEnv* /*env*/, jobject /*thiz*/,
                                                     jlong handle) {
    hdrplus_destroy((HdrPlusContext*)(uintptr_t)handle);
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeLoadedShaderCount(JNIEnv* env, jobject /*thiz*/,
                                                               jlong handle) {
    HdrPlusContext* ctx = (HdrPlusContext*)(uintptr_t)handle;
    if (ctx == nullptr) {
        throw_runtime(env, "null hdrplus context");
        return -1;
    }
    return hdrplus_loaded_shader_count(ctx);
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeExpectedShaderCount(JNIEnv* /*env*/, jobject /*thiz*/) {
    return hdrplus_shader_count();
}

JNIEXPORT jobject JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeAllocBuffer(JNIEnv* env, jobject /*thiz*/,
                                                        jlong bytes) {
    if (bytes <= 0) {
        throw_runtime(env, "hdrplus alloc: invalid size");
        return nullptr;
    }
    void* p = std::malloc(static_cast<size_t>(bytes));
    if (p == nullptr) {
        throw_oom(env, "hdrplus alloc: native out of memory");
        return nullptr;
    }
    jobject buf = env->NewDirectByteBuffer(p, bytes);
    if (buf == nullptr) {
        std::free(p);
        throw_oom(env, "hdrplus alloc: NewDirectByteBuffer failed");
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lock(gAllocMutex);
        gAllocs.insert(p);
    }
    return buf;
}

JNIEXPORT void JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeFreeBuffer(JNIEnv* env, jobject /*thiz*/,
                                                       jobject buffer) {
    if (buffer == nullptr) return;
    void* p = env->GetDirectBufferAddress(buffer);
    if (p == nullptr) return;
    bool owned = false;
    {
        std::lock_guard<std::mutex> lock(gAllocMutex);
        auto it = gAllocs.find(p);
        if (it != gAllocs.end()) {
            gAllocs.erase(it);
            owned = true;
        }
    }
    if (owned) std::free(p);
}

JNIEXPORT jdouble JNICALL
Java_com_matthew_rawlens_HdrPlusVulkan_nativeLastGpuMs(JNIEnv* env, jobject /*thiz*/, jlong handle) {
    HdrPlusContext* ctx = (HdrPlusContext*)(uintptr_t)handle;
    if (ctx == nullptr) {
        throw_runtime(env, "null hdrplus context");
        return -1.0;
    }
    return hdrplus_last_gpu_ms(ctx);
}

}  // extern "C"

namespace {
// Output sink of nativeMergeToArray: the Java float[] is created only when the merge calls it,
// after its GPU scratch is freed (see HdrPlusParams.write_output).
struct ArraySink {
    JNIEnv* env;
    size_t floats;
    jfloatArray array;
};

int write_to_array(void* user, const float* src, size_t first, size_t count) {
    auto* sink = static_cast<ArraySink*>(user);
    JNIEnv* env = sink->env;
    if (sink->array == nullptr) {
        sink->array = env->NewFloatArray(static_cast<jsize>(sink->floats));
        if (sink->array == nullptr) return -1;  // OutOfMemoryError pending
    }
    if (first + count > sink->floats) return -1;
    auto* to = static_cast<float*>(env->GetPrimitiveArrayCritical(sink->array, nullptr));
    if (to == nullptr) return -1;
    hdrplus_copy(to + first, src, count * sizeof(float));
    env->ReleasePrimitiveArrayCritical(sink->array, to, 0);
    return 0;
}

// Shared body: [output] direct buffer of W*H floats, or null with [sink] (result in sink->array).
jdouble merge_common(JNIEnv* env, jlong handle, jobjectArray frames, jfloatArray blacks,
    jfloatArray whites, jint refIndex, jfloatArray isoTime, jfloatArray colorFactors, jboolean brackets, jfloat noiseSlope, jfloat noiseOffset, jfloat strength, jfloatArray frameStrengths,
    jfloatArray strengthMaps, jint tileSize, jint searchDistance, jboolean highQuality, jint width, jint height, jobject output, ArraySink* sink) {
    HdrPlusContext* ctx = (HdrPlusContext*)(uintptr_t)handle;
    if (ctx == nullptr) {
        throw_runtime(env, "null hdrplus context");
        return -1.0;
    }
    if (frames == nullptr || blacks == nullptr || whites == nullptr || (output == nullptr && sink == nullptr)) {
        throw_runtime(env, "hdrplus merge: null argument");
        return -1.0;
    }
    const jsize n = env->GetArrayLength(frames);
    if (n < 2 || n > 64) {
        throw_runtime(env, "hdrplus merge: need 2..64 frames");
        return -1.0;
    }
    if (width <= 0 || height <= 0 || (width & 1) || (height & 1)) {
        throw_runtime(env, "hdrplus merge: dimensions must be nonzero/even");
        return -1.0;
    }
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (env->GetArrayLength(blacks) != n * 4 || env->GetArrayLength(whites) != n) {
        throw_runtime(env, "hdrplus merge: blacks must hold 4N floats, whites N floats");
        return -1.0;
    }
    float* out = nullptr;
    if (output != nullptr) {
        out = static_cast<float*>(env->GetDirectBufferAddress(output));
        const jlong outCap = env->GetDirectBufferCapacity(output);
        if (out == nullptr || outCap < static_cast<jlong>(pixels * sizeof(float))) {
            throw_runtime(env, "hdrplus merge: output must be a direct buffer of W*H floats");
            return -1.0;
        }
    }
    std::vector<const uint16_t*> framePtrs(static_cast<size_t>(n));
    for (jsize i = 0; i < n; ++i) {
        jobject buf = env->GetObjectArrayElement(frames, i);
        if (buf == nullptr) {
            throw_runtime(env, "hdrplus merge: null frame buffer");
            return -1.0;
        }
        uint16_t* ptr = static_cast<uint16_t*>(env->GetDirectBufferAddress(buf));
        const jlong cap = env->GetDirectBufferCapacity(buf);
        env->DeleteLocalRef(buf);
        if (ptr == nullptr || cap < static_cast<jlong>(pixels * sizeof(uint16_t))) {
            throw_runtime(env, "hdrplus merge: each frame must be a direct buffer of W*H uint16");
            return -1.0;
        }
        framePtrs[static_cast<size_t>(i)] = ptr;
    }
    std::vector<float> blackVec(static_cast<size_t>(n) * 4);
    std::vector<float> whiteVec(static_cast<size_t>(n));
    env->GetFloatArrayRegion(blacks, 0, n * 4, blackVec.data());
    env->GetFloatArrayRegion(whites, 0, n, whiteVec.data());
    std::vector<float> strengthVec;
    if (frameStrengths != nullptr) {
        if (env->GetArrayLength(frameStrengths) != n) {
            throw_runtime(env, "hdrplus merge: frameStrengths must hold N floats or be null");
            return -1.0;
        }
        strengthVec.resize(static_cast<size_t>(n));
        env->GetFloatArrayRegion(frameStrengths, 0, n, strengthVec.data());
    }
    std::vector<float> mapsVec;
    if (strengthMaps != nullptr) {
        int mw = 0, mh = 0;
        hdrplus_strength_map_cells(width, height, &mw, &mh);
        const jsize want = n * mw * mh;
        if (env->GetArrayLength(strengthMaps) != want) {
            throw_runtime(env, "hdrplus merge: strengthMaps must hold N*mw*mh floats or be null");
            return -1.0;
        }
        mapsVec.resize(static_cast<size_t>(want));
        env->GetFloatArrayRegion(strengthMaps, 0, want, mapsVec.data());
    }
    std::vector<float> isoVec, colorVec;
    const auto optional = [&](jfloatArray a, jsize want, std::vector<float>& v) {
        if (a == nullptr) return true;
        if (env->GetArrayLength(a) != want) return false;
        v.resize(static_cast<size_t>(want));
        env->GetFloatArrayRegion(a, 0, want, v.data());
        return true;
    };
    if (!optional(isoTime, n, isoVec) || !optional(colorFactors, 3 * n, colorVec)) {
        throw_runtime(env, "hdrplus merge: isoTime must hold N floats, colorFactors 3N, or be null");
        return -1.0;
    }
    HdrPlusParams params{};
    hdrplus_default_params(&params);
    params.strength = strength;
    params.frame_strengths = strengthVec.empty() ? nullptr : strengthVec.data();
    params.strength_maps = mapsVec.empty() ? nullptr : mapsVec.data();
    params.tile_size = static_cast<uint32_t>(tileSize);
    params.search_distance = static_cast<uint32_t>(searchDistance);
    params.high_quality = highQuality ? 1 : 0;
    params.brackets = brackets ? 1 : 0;
    params.noise_slope = noiseSlope;
    params.noise_offset = noiseOffset;
    params.iso_time = isoVec.empty() ? nullptr : isoVec.data();
    params.color_factors = colorVec.empty() ? nullptr : colorVec.data();
    if (out == nullptr) {
        sink->env = env;
        sink->floats = pixels;
        sink->array = nullptr;
        params.write_output = write_to_array;
        params.write_output_user = sink;
    }

    char errmsg[512];
    const int rc = hdrplus_merge(ctx, framePtrs.data(), blackVec.data(), whiteVec.data(), n, width,
                                 height, refIndex, &params, out, errmsg, sizeof(errmsg));
    if (rc != 0) {
        HDRPLUS_LOGE("merge failed: %s", errmsg);
        if (!env->ExceptionCheck()) throw_runtime(env, errmsg);
        return -1.0;
    }
    return hdrplus_last_gpu_ms(ctx);
}
}  // namespace

extern "C" {

JNIEXPORT jdouble JNICALL Java_com_matthew_rawlens_HdrPlusVulkan_nativeMerge(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jobjectArray frames, jfloatArray blacks,
    jfloatArray whites, jint refIndex, jfloatArray isoTime, jfloatArray colorFactors, jboolean brackets, jfloat noiseSlope, jfloat noiseOffset, jfloat strength, jfloatArray frameStrengths,
    jfloatArray strengthMaps, jint tileSize, jint searchDistance, jboolean highQuality, jint width, jint height, jobject output) {
    if (output == nullptr) {
        throw_runtime(env, "hdrplus merge: null argument");
        return -1.0;
    }
    return merge_common(env, handle, frames, blacks, whites, refIndex, isoTime, colorFactors, brackets, noiseSlope, noiseOffset, strength, frameStrengths,
                        strengthMaps, tileSize, searchDistance, highQuality, width, height, output,
                        nullptr);
}

// Same merge; returns the W*H normalized floats as a new float[], created after the merge's GPU
// memory is freed (no native output buffer at the peak). Null when the merge throws.
JNIEXPORT jfloatArray JNICALL Java_com_matthew_rawlens_HdrPlusVulkan_nativeMergeToArray(
    JNIEnv* env, jobject /*thiz*/, jlong handle, jobjectArray frames, jfloatArray blacks,
    jfloatArray whites, jint refIndex, jfloatArray isoTime, jfloatArray colorFactors, jboolean brackets, jfloat noiseSlope, jfloat noiseOffset, jfloat strength, jfloatArray frameStrengths,
    jfloatArray strengthMaps, jint tileSize, jint searchDistance, jboolean highQuality, jint width, jint height) {
    ArraySink sink{env, 0, nullptr};
    const jdouble rc = merge_common(env, handle, frames, blacks, whites, refIndex, isoTime, colorFactors, brackets, noiseSlope, noiseOffset, strength,
                                    frameStrengths, strengthMaps, tileSize, searchDistance, highQuality, width, height, nullptr, &sink);
    if (rc < 0.0 || env->ExceptionCheck()) return nullptr;
    return sink.array;
}

}  // extern "C"

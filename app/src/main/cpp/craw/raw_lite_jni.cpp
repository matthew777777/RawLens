// SPDX-License-Identifier: GPL-3.0-or-later
// RAW Lite recording: camera RAW16 rows into the video encoder's own P010 picture.
#include <jni.h>

#include <craw/Encoder.h>

#include "raw_lite.h"

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_RawLitePack_pack(
    JNIEnv* env, jobject, jobject src, jint srcStride, jint left, jint top, jint width, jint height,
    jfloat black, jfloat white, jfloat curveTop, jobject luma, jint lumaStride, jobject chroma, jint chromaStride) {
    const auto* s = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    auto* y = static_cast<uint8_t*>(env->GetDirectBufferAddress(luma));
    auto* uv = static_cast<uint8_t*>(env->GetDirectBufferAddress(chroma));
    if (!s || !y || !uv) return -2;
    if (width <= 0 || height <= 0 || ((left | top | width | height | srcStride | lumaStride | chromaStride) & 1) ||
        left < 0 || top < 0 || lumaStride < width * 2 || chromaStride < width * 2 || !(white > black) ||
        !(curveTop >= rawlite::kMinTop && curveTop <= rawlite::kTop)) return -3;
    // The last row of a camera or encoder plane may end right after its last sample.
    const jlong srcNeeds = jlong(top + height - 1) * srcStride + jlong(left + width) * 2;
    const jlong lumaNeeds = jlong(height - 1) * lumaStride + jlong(width) * 2;
    const jlong chromaHas = env->GetDirectBufferCapacity(chroma);
    if (env->GetDirectBufferCapacity(src) < srcNeeds || env->GetDirectBufferCapacity(luma) < lumaNeeds) return -4;
    rawlite::pack(reinterpret_cast<const uint16_t*>(s + size_t(top) * size_t(srcStride)) + left, size_t(srcStride) / 2,
                  width, height, {black, white, curveTop}, reinterpret_cast<uint16_t*>(y), size_t(lumaStride) / 2);
    for (jint r = 0; r < height / 2; ++r) {
        const jlong at = jlong(r) * chromaStride;
        const jlong n = std::min<jlong>(jlong(width), (chromaHas - at) / 2);
        if (n <= 0) break;
        auto* row = reinterpret_cast<uint16_t*>(uv + at);
        std::fill(row, row + n, uint16_t{512 << 6});
    }
    return 0;
}

// The curve end this frame needs. noise is CrawNoiseTracker.Frame.native, used as in applyNoise()
// (craw_writer_jni.cpp): the frame is measured when asked, and the platform model is the upper limit.
extern "C" JNIEXPORT jfloat JNICALL
Java_com_matthew_rawlens_RawLitePack_curveTop(
    JNIEnv* env, jobject, jobject src, jint srcStride, jint left, jint top, jint width, jint height,
    jint bitDepth, jdoubleArray noise) {
    if (!noise || env->GetArrayLength(noise) < 13) return rawlite::kTop;
    double v[13];
    env->GetDoubleArrayRegion(noise, 0, 13, v);
    double gain = v[2], readVar = v[3];
    const auto* s = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    const bool fits = s && left >= 0 && top >= 0 && width > 0 && height > 0 && srcStride > 0 && !(srcStride & 1) &&
        env->GetDirectBufferCapacity(src) >= jlong(top + height - 1) * srcStride + jlong(left + width) * 2;
    if (v[6] > 0 && fits) {
        craw::FrameDesc d;
        d.width = uint32_t(width);
        d.height = uint32_t(height);
        d.bitDepth = uint8_t(std::clamp(bitDepth, 1, 16));
        craw::NoiseModel seen;
        if (craw::estimateNoise(reinterpret_cast<const uint16_t*>(s + size_t(top) * size_t(srcStride)) + left,
                                size_t(srcStride) / 2, d, v[0], static_cast<uint16_t>(v[1]), seen)) {
            v[7] = 1;
            v[8] = seen.gain;
            v[9] = seen.readVar;
            gain = gain < 0 ? seen.gain : std::min(gain, seen.gain);
            readVar = readVar < 0 ? seen.readVar : std::min(readVar, seen.readVar);
        }
    }
    if (gain < 0) { env->SetDoubleArrayRegion(noise, 0, 13, v); return rawlite::kTop; }
    if (v[4] >= 0) gain = std::min(gain, v[4]);
    if (v[5] >= 0) readVar = std::min(readVar, v[5]);
    v[10] = 1;
    v[11] = gain;
    v[12] = readVar;
    env->SetDoubleArrayRegion(noise, 0, 13, v);
    return rawlite::topFor(gain, float(v[0]), float(v[1]));
}

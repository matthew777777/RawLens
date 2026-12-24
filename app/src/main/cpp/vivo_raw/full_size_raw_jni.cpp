// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU copy of a full-size RAW16 camera buffer that has no CPU usage (rawr Raw16CpuSnapshot.cpp),
// with rawr's block-CFA remosaic.
#include <android/hardware_buffer_jni.h>
#include <jni.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

#include <android/log.h>

#include "CfaRemosaic.h"
#include "../common/block_gain_flatten.h"
#include "../hgfu/hgfu.h"

namespace {
void fail(JNIEnv* env, const char* text) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/io/IOException"), text);
}
// Quad sub-pixel gain pattern (block_gain_flatten.h) on our own 2x2-block copy. black < 0 = off.
// White is never below the brightest sample, so a wrong static white level cannot clip data.
void flattenQuad(uint16_t* img, uint32_t w, uint32_t h, float black, float white, const char* route) {
    if (black < 0) return;
    uint16_t peak = 0;
    for (size_t i = 0, n = size_t(w) * h; i < n; ++i) peak = std::max(peak, img[i]);
    const auto r = rawlens::flattenBlockGain(img, int(w), int(h), 2, black, std::max(white, float(peak)));
    __android_log_print(ANDROID_LOG_INFO, "RawLens", "%s quad sub-pixel gain: %d flat tiles, p-p %.1f %%",
                        route, r.flatTiles, r.peakToPeak * 100);
}
// One-step development: a second result, the network's RGB, handed to Kotlin only when the network ran.
struct RgbSidecar {
    JNIEnv* env; jobjectArray slot; uint32_t* data = nullptr; size_t bytes = 0;
    RgbSidecar(JNIEnv* e, jobjectArray s) : env(e), slot(s) {}
    ~RgbSidecar() { std::free(data); }
    // Null when not wanted, or without memory for it: the caller then develops from the Bayer frame.
    uint32_t* open(size_t pixels) {
        if (!slot || pixels * 4 > size_t(INT32_MAX)) return nullptr;
        bytes = pixels * 4;
        return data = static_cast<uint32_t*>(std::malloc(bytes));
    }
    void publish() {
        if (!data) return;
        jobject buffer = env->NewDirectByteBuffer(data, jlong(bytes));
        if (!buffer) { env->ExceptionClear(); return; }
        env->SetObjectArrayElement(slot, 0, buffer);
        env->DeleteLocalRef(buffer);
        data = nullptr;
    }
};
bool learned(const hgfu::Job& job, const char* route) {
    hgfu::Report r;
    const bool ok = hgfu::remosaic(job, r);
    if (ok) __android_log_print(ANDROID_LOG_INFO, "RawLens", "%s: HGF-U %s %dx%d block %d in %.0f ms, noise a=%.3g b=%.3g (x%.0f), balance %.2f/%.2f, %.0f %% reversed by a shared lens",
                                route, job.rgb ? "remosaic + RGB" : "remosaic", job.width, job.height, job.block, r.ms, r.noiseA, r.noiseB, job.noiseScale, r.gainR, r.gainB, r.reversed * 100);
    else __android_log_print(ANDROID_LOG_WARN, "RawLens", "%s: HGF-U remosaic unavailable (%s)", route, r.error);
    return ok;
}
// In place: Quad -> Bayer with the network. False = image untouched. black < 0 (levels unknown) = off.
// White is never below the brightest sample, as in flattenQuad.
bool learnedQuad(uint16_t* img, uint32_t w, uint32_t h, uint32_t order, float black, float white, const char* route,
                 float noiseScale, RgbSidecar* rgb = nullptr) {
    if (black < 0) return false;
    uint16_t peak = 0;
    for (size_t i = 0, n = size_t(w) * h; i < n; ++i) peak = std::max(peak, img[i]);
    hgfu::Job j;
    j.src = j.dst = img; j.stride = w; j.width = int(w); j.height = int(h); j.block = 2; j.order = int(order);
    j.black = j.outBlack = black; j.white = j.outWhite = std::max(white, float(peak)); j.noiseScale = noiseScale;
    // Neighbours of one colour differ by up to 7 % (vivo V2454A), differently across the field.
    const auto g = rawlens::measureBlockGainMap(img, int(w), int(h), 2, black, j.white);
    if (g.flatTiles) { j.gain = g.gain.data(); j.gainCols = g.cols; j.gainRows = g.rows; }
    if (rgb) { j.rgb = rgb->open(size_t(w) * h); j.rgbWhite = white; }
    if (!learned(j, route)) return false;
    if (rgb) rgb->publish();
    return true;
}
}  // namespace

// block 1 = Bayer, 2 = quad (remosaiced), 4 = 4x4 (2x2 sums, then quad remosaic at half size).
// sensorBlock: the sensor's real block (2/4) when the copy is block-CFA data (also a quad kept as is with
// block 1), else 1; with black >= 0 the quad samples get the sub-pixel gain flattening first.
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_FullSizeRaw_nativeCopy(
    JNIEnv* env, jclass, jobject buffer, jint width, jint height, jint block, jint order,
    jint sensorBlock, jfloat black, jfloat white, jobjectArray rgbSlot, jfloat noiseScale) {
    AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, buffer);
    if (!ahb || width <= 0 || height <= 0 || (block != 1 && block != 2 && block != 4)) {
        fail(env, "Full-size RAW: invalid input");
        return nullptr;
    }
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahb, &desc);
    if (desc.format != 0x20 /* HAL_PIXEL_FORMAT_RAW16 */) {
        fail(env, "Full-size RAW: buffer is not RAW16");
        return nullptr;
    }
    const uint32_t w = uint32_t(width), h = uint32_t(height);
    if (desc.width < w || desc.height < h || desc.stride < w) {
        fail(env, "Full-size RAW: unexpected buffer layout");
        return nullptr;
    }
    const uint32_t scale = block == 4 ? 2 : 1;
    const uint32_t outW = w / scale, outH = h / scale;
    const size_t bytes = size_t(outW) * outH * 2;
    if (bytes > size_t(INT32_MAX)) {
        fail(env, "Full-size RAW: too large");
        return nullptr;
    }
    auto* out = static_cast<uint16_t*>(std::malloc(bytes));
    if (!out) {
        fail(env, "Full-size RAW: not enough memory");
        return nullptr;
    }
    void* address = nullptr;
    const int locked = AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &address);
    if (locked != 0 || !address) {
        std::free(out);
        char text[64];
        std::snprintf(text, sizeof(text), "Full-size RAW: CPU lock failed (%d)", locked);
        fail(env, text);
        return nullptr;
    }
    const auto* source = static_cast<const uint16_t*>(address);
    if (block == 4 && black >= 0) {
        // The network reads the full 4x4 samples and averages its RGB to half size: finer than sums first.
        // Levels x4, as the sums have.
        const auto g = rawlens::measureBlockGainMap(source, int(w), int(h), 4, black, white, desc.stride);
        hgfu::Job j;
        j.src = source; j.stride = desc.stride; j.width = int(w); j.height = int(h); j.block = 4; j.order = order; j.half = true;
        j.black = black; j.white = white; j.gain = g.flatTiles ? g.gain.data() : nullptr;
        j.gainCols = g.cols; j.gainRows = g.rows; j.noiseScale = noiseScale;
        j.dst = out; j.outBlack = black * 4; j.outWhite = std::min(65535.0f, white * 4);
        RgbSidecar rgb(env, rgbSlot);
        j.rgb = rgb.open(size_t(outW) * outH);
        if (learned(j, "Full-size RAW16")) {
            rgb.publish();
            AHardwareBuffer_unlock(ahb, nullptr);
            jobject result = env->NewDirectByteBuffer(out, jlong(bytes));
            if (!result) std::free(out);
            return result;
        }
    }
    for (uint32_t y = 0; y < outH; ++y) {
        uint16_t* row = out + size_t(y) * outW;
        if (scale == 1) {
            std::memcpy(row, source + size_t(y) * desc.stride, size_t(outW) * 2);
        } else {
            const uint16_t* a = source + size_t(y) * 2 * desc.stride;
            const uint16_t* b = a + desc.stride;
            for (uint32_t x = 0; x < outW; ++x)
                row[x] = uint16_t(std::min(65535u, uint32_t(a[2 * x]) + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]));
        }
    }
    AHardwareBuffer_unlock(ahb, nullptr);
    if (sensorBlock > 1) {
        const float k = scale == 2 ? 4.0f : 1.0f;  // 2x2 sums carry 4x the black and white levels
        flattenQuad(out, outW, outH, black < 0 ? -1.0f : black * k, std::min(65535.0f, white * k), "Full-size RAW16");
    }
    if (block > 1) {
        try {
            const uint32_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
            rawrcam::imaging::remosaicBlockCfa(out, outW, outH, 2, uint32_t(order), threads,
                                               rawrcam::imaging::CfaRemosaicQuality::Detail,
                                               scale == 2 ? 4.0f : 1.0f);
        } catch (const std::exception&) {
            std::free(out);
            fail(env, "Full-size RAW: remosaic failed");
            return nullptr;
        }
    }
    jobject result = env->NewDirectByteBuffer(out, jlong(bytes));
    if (!result) std::free(out);
    return result;
}

// OPPO full-size stills: RAW10 (MIPI packed, 4 px in 5 bytes) on a CPU-readable reader (rawr usage
// 0x3), unpacked to 16-bit and remosaiced like the RAW16 path. block 1 or 2 only.
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_FullSizeRaw_nativeCopyRaw10(
    JNIEnv* env, jclass, jobject plane, jint rowStride, jint width, jint height, jint block, jint order,
    jint sensorBlock, jfloat black, jfloat white, jobjectArray rgbSlot, jfloat noiseScale) {
    const auto* source = plane ? static_cast<const uint8_t*>(env->GetDirectBufferAddress(plane)) : nullptr;
    const jlong capacity = plane ? env->GetDirectBufferCapacity(plane) : 0;
    if (!source || width <= 0 || height <= 0 || (width & 3) || (block != 1 && block != 2) ||
        rowStride < width / 4 * 5 || capacity < jlong(rowStride) * (height - 1) + width / 4 * 5) {
        fail(env, "Full-size RAW10: invalid input");
        return nullptr;
    }
    const uint32_t w = uint32_t(width), h = uint32_t(height);
    const size_t bytes = size_t(w) * h * 2;
    auto* out = static_cast<uint16_t*>(std::malloc(bytes));
    if (!out) {
        fail(env, "Full-size RAW10: not enough memory");
        return nullptr;
    }
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* in = source + size_t(y) * uint32_t(rowStride);
        uint16_t* row = out + size_t(y) * w;
        for (uint32_t x = 0; x < w; x += 4, in += 5) {
            const uint8_t low = in[4];
            row[x] = uint16_t(in[0] << 2 | (low & 3));
            row[x + 1] = uint16_t(in[1] << 2 | (low >> 2 & 3));
            row[x + 2] = uint16_t(in[2] << 2 | (low >> 4 & 3));
            row[x + 3] = uint16_t(in[3] << 2 | (low >> 6));
        }
    }
    if (sensorBlock == 2) flattenQuad(out, w, h, black, white, "Full-size RAW10");
    RgbSidecar rgb(env, rgbSlot);
    if (block > 1 && !learnedQuad(out, w, h, uint32_t(order), black, white, "Full-size RAW10", noiseScale, &rgb)) {
        try {
            const uint32_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
            rawrcam::imaging::remosaicBlockCfa(out, w, h, 2, uint32_t(order), threads,
                                               rawrcam::imaging::CfaRemosaicQuality::Detail, 1.0f);
        } catch (const std::exception&) {
            std::free(out);
            fail(env, "Full-size RAW10: remosaic failed");
            return nullptr;
        }
    }
    jobject result = env->NewDirectByteBuffer(out, jlong(bytes));
    if (!result) std::free(out);
    return result;
}

// Empty buffer for a still read back from storage (allocateDirect would take Java heap). Freed with nativeFree.
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_FullSizeRaw_nativeAllocate(JNIEnv* env, jclass, jlong bytes) {
    void* out = bytes > 0 && bytes <= jlong(INT32_MAX) ? std::malloc(size_t(bytes)) : nullptr;
    if (!out) {
        fail(env, "Full-size RAW: not enough memory");
        return nullptr;
    }
    jobject result = env->NewDirectByteBuffer(out, bytes);
    if (!result) std::free(out);
    return result;
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_FullSizeRaw_nativeFree(JNIEnv* env, jclass, jobject buffer) {
    if (buffer) std::free(env->GetDirectBufferAddress(buffer));
}

// --- Quad in-sensor crop lenses (OPPO X9U 2x/6x/20x, rawr sensorLayout block 2) ---

// Viewfinder: Quad -> Bayer by swapping columns 1<->2 and rows 1<->2 in every 4x4 block
// (pixels move at most one place). In place on an app-owned RAW16 buffer, never a camera one.
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_QuadCrop_nativeSwap(
    JNIEnv* env, jclass, jobject buffer, jint width, jint height) {
    auto* p = buffer ? static_cast<uint16_t*>(env->GetDirectBufferAddress(buffer)) : nullptr;
    if (!p || width < 4 || height < 4 || env->GetDirectBufferCapacity(buffer) < jlong(width) * height * 2) return;
    const uint32_t w = uint32_t(width) & ~3u, h = uint32_t(height) & ~3u, stride = uint32_t(width);
    for (uint32_t y = 0; y < h; ++y) {
        uint16_t* row = p + size_t(y) * stride;
        for (uint32_t x = 0; x < w; x += 4) std::swap(row[x + 1], row[x + 2]);
    }
    for (uint32_t y = 0; y < h; y += 4) {
        uint16_t* a = p + size_t(y + 1) * stride;
        uint16_t* b = p + size_t(y + 2) * stride;
        std::swap_ranges(a, a + stride, b);
    }
}

// Photos and merges: copy (RAW16 or MIPI RAW10) to a new RAW16 buffer, then the HGF-U remosaic at levels
// netBlack / netWhite; without a usable GPU rawr's Standard one, or null when learnedOnly. Freed with free() (PhotoBinning.free / SrpBridge.nativeFreeDirect).
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_QuadCrop_nativeRemosaic(
    JNIEnv* env, jclass, jobject plane, jint rowStride, jint width, jint height, jboolean packed10, jint order,
    jfloat black, jfloat white, jfloat netBlack, jfloat netWhite, jboolean learnedOnly, jobjectArray rgbSlot, jfloat noiseScale) {
    const auto* source = plane ? static_cast<const uint8_t*>(env->GetDirectBufferAddress(plane)) : nullptr;
    const jlong capacity = plane ? env->GetDirectBufferCapacity(plane) : 0;
    const jlong rowBytes = packed10 ? jlong(width) / 4 * 5 : jlong(width) * 2;
    if (!source || width < 4 || height < 4 || (width & 3) || rowStride < rowBytes ||
        capacity < jlong(rowStride) * (height - 1) + rowBytes) {
        fail(env, "Quad remosaic: invalid input");
        return nullptr;
    }
    const uint32_t w = uint32_t(width), h = uint32_t(height);
    const size_t bytes = size_t(w) * h * 2;
    auto* out = static_cast<uint16_t*>(std::malloc(bytes));
    if (!out) {
        fail(env, "Quad remosaic: not enough memory");
        return nullptr;
    }
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t* in = source + size_t(y) * uint32_t(rowStride);
        uint16_t* row = out + size_t(y) * w;
        if (!packed10) {
            std::memcpy(row, in, size_t(w) * 2);
            continue;
        }
        for (uint32_t x = 0; x < w; x += 4, in += 5) {
            const uint8_t low = in[4];
            row[x] = uint16_t(in[0] << 2 | (low & 3));
            row[x + 1] = uint16_t(in[1] << 2 | (low >> 2 & 3));
            row[x + 2] = uint16_t(in[2] << 2 | (low >> 4 & 3));
            row[x + 3] = uint16_t(in[3] << 2 | (low >> 6));
        }
    }
    flattenQuad(out, w, h, black, white, "Quad crop");
    if (order < 0) return env->NewDirectByteBuffer(out, jlong(bytes));   // order -1: tight RAW16 copy, not remosaiced
    RgbSidecar rgb(env, rgbSlot);
    if (learnedQuad(out, w, h, uint32_t(order) & 3u, netBlack, netWhite, "Quad remosaic", noiseScale, &rgb)) {
        jobject result = env->NewDirectByteBuffer(out, jlong(bytes));
        if (!result) std::free(out);
        return result;
    }
    if (learnedOnly) { std::free(out); return nullptr; }
    try {
        const uint32_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
        rawrcam::imaging::remosaicBlockCfa(out, w, h, 2, uint32_t(order) & 3u, threads,
                                           rawrcam::imaging::CfaRemosaicQuality::Standard, 1.0f);
    } catch (const std::exception&) {
        std::free(out);
        fail(env, "Quad remosaic failed");
        return nullptr;
    }
    jobject result = env->NewDirectByteBuffer(out, jlong(bytes));
    if (!result) std::free(out);
    return result;
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// CPU copy of a full-size RAW16 camera buffer that has no CPU usage (rawr Raw16CpuSnapshot.cpp),
// with rawr's block-CFA remosaic.
#include <android/hardware_buffer_jni.h>
#include <jni.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

#include "CfaRemosaic.h"

namespace {
void fail(JNIEnv* env, const char* text) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/io/IOException"), text);
}
}  // namespace

// block 1 = Bayer, 2 = quad (remosaiced), 4 = 4x4 (2x2 sums, then quad remosaic at half size).
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_FullSizeRaw_nativeCopy(
    JNIEnv* env, jclass, jobject buffer, jint width, jint height, jint block, jint order) {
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
    JNIEnv* env, jclass, jobject plane, jint rowStride, jint width, jint height, jint block, jint order) {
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
    if (block > 1) {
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

// Photos and merges: copy (RAW16 or MIPI RAW10) to a new RAW16 buffer, then rawr's Standard
// block-CFA remosaic. Freed with free() (PhotoBinning.free / SrpBridge.nativeFreeDirect).
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_QuadCrop_nativeRemosaic(
    JNIEnv* env, jclass, jobject plane, jint rowStride, jint width, jint height, jboolean packed10, jint order) {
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
    if (order < 0) return env->NewDirectByteBuffer(out, jlong(bytes));   // order -1: tight RAW16 copy, not remosaiced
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

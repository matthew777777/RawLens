// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Reads a RAW16 buffer without CPU usage flags by locking it, as RawLens's full_size_raw_jni.cpp does.
#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <jni.h>

#include <cstdint>
#include <cstring>

extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_NativeTags_copyRaw(JNIEnv* env, jobject, jobject buffer, jobject into) {
    AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, buffer);
    auto* out = static_cast<uint8_t*>(env->GetDirectBufferAddress(into));
    if (!ahb || !out) return JNI_FALSE;
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahb, &desc);
    const size_t row = size_t(desc.width) * 2;
    const size_t stride = size_t(desc.stride) * 2;
    if (stride < row || jlong(row * desc.height) > env->GetDirectBufferCapacity(into)) return JNI_FALSE;
    void* address = nullptr;
    if (AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &address) != 0 || !address) return JNI_FALSE;
    const auto* in = static_cast<const uint8_t*>(address);
    for (uint32_t y = 0; y < desc.height; ++y) memcpy(out + y * row, in + y * stride, row);
    AHardwareBuffer_unlock(ahb, nullptr);
    return JNI_TRUE;
}

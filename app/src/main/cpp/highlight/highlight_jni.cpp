// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstring>
#include <jni.h>
#include <mutex>
#include <thread>

#include "highlight_net.h"

using namespace rawlens::highlight;

namespace {
std::mutex lock;
std::shared_ptr<const Net> loaded;
std::shared_ptr<const Net> net() { std::lock_guard<std::mutex> l(lock); return loaded; }
int threads() { return std::clamp(int(std::thread::hardware_concurrency()) - 2, 1, 6); }      // leaves two cores to the camera
jfloatArray report(JNIEnv* env, const Result& r) {
    const jfloat v[5] = {r.changed ? 1.f : 0.f, r.white, r.msStats, r.msNet, r.msApply};
    jfloatArray a = env->NewFloatArray(5);
    if (a) env->SetFloatArrayRegion(a, 0, 5, v);
    return a;
}
}  // namespace

extern "C" JNIEXPORT jboolean JNICALL Java_com_matthew_rawlens_HighlightNet_nativeLoad(JNIEnv* env, jclass, jbyteArray bytes) {
    const jsize n = env->GetArrayLength(bytes);
    std::vector<uint8_t> v(static_cast<size_t>(n));
    env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte*>(v.data()));
    auto m = load(v.data(), v.size());
    std::lock_guard<std::mutex> l(lock);
    loaded = m;
    return m != nullptr;
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_com_matthew_rawlens_HighlightNet_nativeRgb(JNIEnv* env, jclass, jobject rgb, jint w, jint h, jfloatArray wbj, jfloat clip) {
    auto n = net();
    auto* p = static_cast<float*>(env->GetDirectBufferAddress(rgb));
    if (!n || !p || w < 2 || h < 2 || env->GetDirectBufferCapacity(rgb) < jlong(w) * h * 12 || env->GetArrayLength(wbj) != 3) return nullptr;
    float wb[3];
    env->GetFloatArrayRegion(wbj, 0, 3, wb);
    return report(env, recoverRgb(*n, p, w, h, wb, clip, threads()));
}

// [block, width, height, rgba...]; three zeros when nothing is clipped.
extern "C" JNIEXPORT jfloatArray JNICALL Java_com_matthew_rawlens_HighlightNet_nativeLook(JNIEnv* env, jclass, jobject raw, jlong offset, jint stride,
        jint w, jint h, jfloatArray blackj, jfloat white, jintArray cellj, jfloatArray wbj, jfloat clip) {
    auto n = net();
    auto* p = static_cast<uint8_t*>(env->GetDirectBufferAddress(raw));
    if (!n || !p || w < 2 || h < 2 || offset < 0 || (offset & 1) || stride < w || offset + (jlong(stride) * (h - 1) + w) * 2 > env->GetDirectBufferCapacity(raw) ||
        env->GetArrayLength(blackj) != 4 || env->GetArrayLength(cellj) != 4 || env->GetArrayLength(wbj) != 3) return nullptr;
    float black[4], wb[3];
    jint cell[4];
    env->GetFloatArrayRegion(blackj, 0, 4, black);
    env->GetFloatArrayRegion(wbj, 0, 3, wb);
    env->GetIntArrayRegion(cellj, 0, 4, cell);
    for (jint c : cell) if (c < 0 || c > 2) return nullptr;
    const int c4[4] = {cell[0], cell[1], cell[2], cell[3]};
    const Guide g = look(*n, reinterpret_cast<const uint16_t*>(p + offset), stride, w, h, black, white, c4, wb, clip, threads());
    const jfloat head[3] = {float(g.block), float(g.width), float(g.height)};
    jfloatArray a = env->NewFloatArray(3 + jsize(g.rgba.size()));
    if (!a) return nullptr;
    env->SetFloatArrayRegion(a, 0, 3, head);
    if (!g.rgba.empty()) env->SetFloatArrayRegion(a, 3, jsize(g.rgba.size()), g.rgba.data());
    return a;
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_com_matthew_rawlens_HighlightNet_nativeBayer(JNIEnv* env, jclass, jfloatArray cfa, jint w, jint h, jintArray cellj,
                                                                                         jfloatArray wbj, jfloat clip, jlongArray maskj) {
    auto n = net();
    const jsize count = env->GetArrayLength(cfa);
    if (!n || w < 2 || h < 2 || jlong(count) < jlong(w) * h || env->GetArrayLength(cellj) != 4 || env->GetArrayLength(wbj) != 3) return nullptr;
    jint cell[4];
    float wb[3];
    env->GetIntArrayRegion(cellj, 0, 4, cell);
    env->GetFloatArrayRegion(wbj, 0, 3, wb);
    for (int c : cell) if (c < 0 || c > 2) return nullptr;
    std::vector<uint64_t> mask;
    if (maskj) {
        const jsize m = env->GetArrayLength(maskj);
        if (jlong(m) * 64 < jlong(w) * h) return nullptr;
        mask.resize(static_cast<size_t>(m));
        env->GetLongArrayRegion(maskj, 0, m, reinterpret_cast<jlong*>(mask.data()));
    }
    std::vector<float> v(static_cast<size_t>(w) * h);              // no critical section: the helpers may wait on other threads
    env->GetFloatArrayRegion(cfa, 0, w * h, v.data());
    const int c4[4] = {cell[0], cell[1], cell[2], cell[3]};
    const Result r = recoverBayer(*n, v.data(), w, h, c4, wb, clip, maskj ? mask.data() : nullptr, threads());
    if (r.changed) env->SetFloatArrayRegion(cfa, 0, w * h, v.data());
    return report(env, r);
}

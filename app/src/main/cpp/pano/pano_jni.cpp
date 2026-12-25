// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <jni.h>

#include <algorithm>
#include <vector>

#include "pano.h"

using namespace pano;

#define PANO_JNI(type, name) extern "C" JNIEXPORT type JNICALL Java_com_matthew_rawlens_PanoramaNative_##name

namespace {
struct Session { Stitcher* stitcher; std::vector<jobject> inputs; };
bool holds(JNIEnv* env, jobject buffer, jlong bytes) { return buffer && env->GetDirectBufferAddress(buffer) && env->GetDirectBufferCapacity(buffer) >= bytes; }
void refuse(JNIEnv* env, const char* why) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), why); }
}

/** rotations: 9 per frame, camera to world, row-major; levels: accelerometer "up" per frame in camera axes, zeros = unknown. Throws with the reason when the shots cannot be stitched. */
PANO_JNI(jlong, nativeSolve)(JNIEnv* env, jobject, jobjectArray buffers, jint w, jint h, jdoubleArray rotations, jdoubleArray levels,
                             jdouble focalPx, jdoubleArray up, jdoubleArray pictureUp, jlong maxPixels) {
    const int n = env->GetArrayLength(buffers);
    if (n < 2 || env->GetArrayLength(rotations) != 9 * n || env->GetArrayLength(levels) != 3 * n || env->GetArrayLength(up) != 3 || env->GetArrayLength(pictureUp) != 3) { refuse(env, "Bad panorama input"); return 0; }
    std::vector<double> r(9 * (size_t)n);
    env->GetDoubleArrayRegion(rotations, 0, 9 * n, r.data());
    std::vector<double> g(3 * (size_t)n);
    env->GetDoubleArrayRegion(levels, 0, 3 * n, g.data());
    Options o; o.width = w; o.height = h; o.focalPx = focalPx; o.maxPixels = (long)maxPixels;
    env->GetDoubleArrayRegion(up, 0, 3, o.up.data());
    env->GetDoubleArrayRegion(pictureUp, 0, 3, o.pictureUp.data());
    auto* s = new Session{nullptr, {}};
    std::vector<Frame> frames(n);
    bool ok = true;
    for (int i = 0; i < n && ok; i++) {
        jobject b = env->GetObjectArrayElement(buffers, i);
        ok = holds(env, b, (jlong)w * h * 8);
        if (!ok) break;
        s->inputs.push_back(env->NewGlobalRef(b));                      // the mappings must outlive the session
        frames[i].rgba = static_cast<const uint16_t*>(env->GetDirectBufferAddress(b));
        std::copy_n(&r[9 * (size_t)i], 9, frames[i].toWorld.begin());
        std::copy_n(&g[3 * (size_t)i], 3, frames[i].up.begin());
        env->DeleteLocalRef(b);
    }
    std::string why = "Panorama frame buffer too small";
    if (ok) {
        s->stitcher = new Stitcher(std::move(frames), o);
        ok = s->stitcher->solve();
        why = s->stitcher->error();
    }
    if (ok) return reinterpret_cast<jlong>(s);
    for (jobject b : s->inputs) env->DeleteGlobalRef(b);
    delete s->stitcher; delete s;
    refuse(env, why.c_str());
    return 0;
}

/** width, height, matches, residual px, residual px after local correction, focal px, k1, k2, span degrees, projection (0 flat, 1 cylinder, 2 wide), vertical, weak pairs */
PANO_JNI(jdoubleArray, nativeReport)(JNIEnv* env, jobject, jlong handle) {
    const Report& r = reinterpret_cast<Session*>(handle)->stitcher->report();
    const double v[12] = {(double)r.width, (double)r.height, (double)r.matches, r.medianResidualPx, r.localResidualPx, r.focalPx, r.k1, r.k2,
                          r.spanDegrees, r.cylinder ? 1.0 : r.wide ? 2.0 : 0.0, r.vertical ? 1.0 : 0.0, (double)r.weakPairs};
    jdoubleArray a = env->NewDoubleArray(12);
    if (a) env->SetDoubleArrayRegion(a, 0, 12, v);
    return a;
}

/** Rows [y0, y0 + rows) into their place in the whole half-float RGB canvas. */
PANO_JNI(void, nativeRender)(JNIEnv* env, jobject, jlong handle, jint y0, jint rows, jobject canvas) {
    const Stitcher& s = *reinterpret_cast<Session*>(handle)->stitcher;
    const Report& r = s.report();
    if (y0 < 0 || rows < 1 || y0 + rows > r.height || !holds(env, canvas, (jlong)r.width * r.height * 6)) { refuse(env, "Bad panorama canvas"); return; }
    s.render(y0, rows, static_cast<uint16_t*>(env->GetDirectBufferAddress(canvas)) + (size_t)y0 * r.width * 3);
}

PANO_JNI(void, nativeFree)(JNIEnv* env, jobject, jlong handle) {
    auto* s = reinterpret_cast<Session*>(handle);
    if (!s) return;
    delete s->stitcher;
    for (jobject b : s->inputs) env->DeleteGlobalRef(b);
    delete s;
}

/** Float RGB frame to half RGBA. */
PANO_JNI(void, nativePack)(JNIEnv* env, jobject, jobject rgb, jint w, jint h, jobject rgba) {
    if (!holds(env, rgb, (jlong)w * h * 12) || !holds(env, rgba, (jlong)w * h * 8)) { refuse(env, "Bad panorama frame"); return; }
    const auto* s = static_cast<const float*>(env->GetDirectBufferAddress(rgb));
    auto* d = static_cast<uint16_t*>(env->GetDirectBufferAddress(rgba));
    parallelFor(h, 0, [&](int y) {
        for (size_t k = (size_t)y * w, e = k + w; k < e; k++) { for (int c = 0; c < 3; c++) d[k * 4 + c] = floatToHalf(s[k * 3 + c]); d[k * 4 + 3] = 0x3c00; }
    });
}

/** Half RGB canvas to float RGB, same or smaller size. */
PANO_JNI(void, nativeResize)(JNIEnv* env, jobject, jobject canvas, jint w, jint h, jobject out, jint dw, jint dh) {
    if (dw < 1 || dh < 1 || dw > w || dh > h || !holds(env, canvas, (jlong)w * h * 6) || !holds(env, out, (jlong)dw * dh * 12)) { refuse(env, "Bad panorama canvas"); return; }
    resizeToFloat(static_cast<const uint16_t*>(env->GetDirectBufferAddress(canvas)), w, h, static_cast<float*>(env->GetDirectBufferAddress(out)), dw, dh, 0);
}

/** [count] half samples from sample [first] into a heap array. */
PANO_JNI(void, nativeRead)(JNIEnv* env, jobject, jobject canvas, jlong first, jint count, jfloatArray out) {
    if (first < 0 || count < 0 || env->GetArrayLength(out) < count || !holds(env, canvas, (first + count) * 2)) { refuse(env, "Bad panorama rows"); return; }
    const uint16_t* s = static_cast<const uint16_t*>(env->GetDirectBufferAddress(canvas)) + first;
    auto* d = static_cast<float*>(env->GetPrimitiveArrayCritical(out, nullptr));
    if (!d) return;
    for (int k = 0; k < count; k++) d[k] = halfToFloat(s[k]);
    env->ReleasePrimitiveArrayCritical(out, d, 0);
}

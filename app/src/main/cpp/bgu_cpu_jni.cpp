// SPDX-License-Identifier: GPL-3.0-or-later
//
// rawLensBgu for source-only builds (F-Droid, RAWLENS_PREBUILT_NATIVE=OFF):
// the same three JNI entry points as halide_bgu_jni.cpp,
// halide_bgu_fit_jni.cpp and halide_bgu_look_jni.cpp, with the same argument
// validation, backed by the portable C++ filters in bgu_cpu.cpp instead of
// the prebuilt Halide archives. Kotlin (BguSpike/BguFit/BguLook) is unchanged.
#include <jni.h>

#include <android/log.h>
#include <cmath>
#include <cstdint>

#include "bgu_cpu.h"
#include "bgu_jni_shape.h"

#define LOG_TAG "RawLensBgu"
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)

namespace {

// Pins a primitive array for the scope; released with JNI_ABORT unless commit().
template <typename JArr, typename T>
class Pinned {
public:
    using Get = T *(JNIEnv::*)(JArr, jboolean *);
    using Rel = void (JNIEnv::*)(JArr, T *, jint);
    Pinned(JNIEnv *env, JArr arr, Get get, Rel rel) : env_(env), arr_(arr), rel_(rel) {
        ptr_ = arr != nullptr ? (env->*get)(arr, nullptr) : nullptr;
    }
    ~Pinned() {
        if (ptr_ != nullptr) (env_->*rel_)(arr_, ptr_, commit_ ? 0 : JNI_ABORT);
    }
    T *get() const { return ptr_; }
    void commit() { commit_ = true; }

private:
    JNIEnv *env_;
    JArr arr_;
    Rel rel_;
    T *ptr_ = nullptr;
    bool commit_ = false;
};

using PinF = Pinned<jfloatArray, jfloat>;
using PinS = Pinned<jshortArray, jshort>;
using PinI = Pinned<jintArray, jint>;

PinF pinF(JNIEnv *env, jfloatArray a) {
    return PinF(env, a, &JNIEnv::GetFloatArrayElements, &JNIEnv::ReleaseFloatArrayElements);
}

}  // namespace

extern "C" JNIEXPORT jshortArray JNICALL
Java_com_matthew_rawlens_BguSpike_downsampleNative(
    JNIEnv *env, jobject /*thiz*/, jshortArray pixels, jint w, jint h, jint c, jint factor) {
    if (pixels == nullptr || w <= 0 || h <= 0 || c <= 0 || factor < 2 || factor > 16) {
        return nullptr;
    }
    if (env->GetArrayLength(pixels) != bguElementCount({w, h, c})) return nullptr;
    const int ow = 1 + (w - 1) / factor;
    const int oh = 1 + (h - 1) / factor;
    if (bguElementCount({ow, oh, c}) < 0) return nullptr;
    jshortArray out = env->NewShortArray((jsize)(ow * oh * c));
    if (out == nullptr) return nullptr;
    PinS in(env, pixels, &JNIEnv::GetShortArrayElements, &JNIEnv::ReleaseShortArrayElements);
    PinS o(env, out, &JNIEnv::GetShortArrayElements, &JNIEnv::ReleaseShortArrayElements);
    if (in.get() == nullptr || o.get() == nullptr) return nullptr;
    bgucpu::downsample(reinterpret_cast<const uint16_t *>(in.get()), w, h, c, factor,
                       reinterpret_cast<uint16_t *>(o.get()));
    o.commit();
    return out;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_BguFit_fitIntoNative(
    JNIEnv *env, jobject /*thiz*/, jfloatArray guide, jfloatArray developed, jint w, jint h,
    jint s, jfloat r, jfloat lambda, jint gw, jint gh, jint gz, jfloatArray coeffsOut) {
    if (guide == nullptr || developed == nullptr || coeffsOut == nullptr || w <= 0 || h <= 0 ||
        s < 1 || !(r > 0) || !std::isfinite(r) ||
        !(lambda > 0) || !std::isfinite(lambda) || gw <= 0 || gh <= 0 || gz <= 0) {
        return -1;
    }
    if (env->GetArrayLength(guide) != bguElementCount({w, h, 3}) ||
        env->GetArrayLength(developed) != bguElementCount({w, h, 3}) ||
        env->GetArrayLength(coeffsOut) != bguElementCount({gw, gh, gz, 12})) {
        return -1;
    }
    PinF g = pinF(env, guide), d = pinF(env, developed), o = pinF(env, coeffsOut);
    if (g.get() == nullptr || d.get() == nullptr || o.get() == nullptr) return -1;
    const int rc = bgucpu::fit(g.get(), d.get(), w, h, s, r, lambda, gw, gh, gz, o.get());
    if (rc == 0) {
        o.commit();
    } else {
        LOGW("bgu cpu fit failed rc=%d", rc);
    }
    return rc;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_BguLook_lookIntoNative(
    JNIEnv *env, jobject /*thiz*/, jfloatArray quad, jint w, jint h, jfloatArray lens,
    jint lensCols, jint lensRows, jfloatArray wb, jfloatArray ccm, jfloatArray aces,
    jfloatArray white, jfloatArray fparams, jintArray iparams, jfloatArray guideOut,
    jfloatArray devOut) {
    if (quad == nullptr || lens == nullptr || wb == nullptr || ccm == nullptr ||
        aces == nullptr || white == nullptr || fparams == nullptr || iparams == nullptr ||
        guideOut == nullptr || devOut == nullptr || w <= 0 || h <= 0 || lensCols <= 0 ||
        lensRows <= 0) {
        return -1;
    }
    if (env->GetArrayLength(fparams) != 11 || env->GetArrayLength(iparams) != 11 ||
        env->GetArrayLength(wb) != 4 || env->GetArrayLength(ccm) != 9 ||
        env->GetArrayLength(aces) != 9 || env->GetArrayLength(white) != 3 ||
        env->GetArrayLength(quad) != bguElementCount({w, h, 4}) ||
        env->GetArrayLength(lens) != bguElementCount({lensCols, lensRows, 4}) ||
        env->GetArrayLength(guideOut) != bguElementCount({w, h, 3}) ||
        env->GetArrayLength(devOut) != bguElementCount({w, h, 3})) {
        return -1;
    }
    PinF q = pinF(env, quad), l = pinF(env, lens), wbp = pinF(env, wb), cc = pinF(env, ccm),
         ac = pinF(env, aces), wh = pinF(env, white), fp = pinF(env, fparams),
         go = pinF(env, guideOut), dO = pinF(env, devOut);
    PinI ip(env, iparams, &JNIEnv::GetIntArrayElements, &JNIEnv::ReleaseIntArrayElements);
    if (q.get() == nullptr || l.get() == nullptr || wbp.get() == nullptr ||
        cc.get() == nullptr || ac.get() == nullptr || wh.get() == nullptr ||
        fp.get() == nullptr || ip.get() == nullptr || go.get() == nullptr ||
        dO.get() == nullptr) {
        return -1;
    }
    const float *f = fp.get();
    const jint *i = ip.get();
    bgucpu::LookParams p{};
    p.quad = q.get(); p.w = w; p.h = h;
    p.lens = l.get(); p.lensCols = lensCols; p.lensRows = lensRows;
    p.wb = wbp.get(); p.ccm = cc.get(); p.camToAces = ac.get(); p.camWhite = wh.get();
    // Packing documented on BguLook (same order as the Halide call).
    p.jpeg = i[0];
    p.exposureEv = f[0]; p.agxContrast = f[1]; p.agxSaturation = f[2]; p.agxPurity = f[3];
    p.agxHue = f[4]; p.agxShadowEv = f[5]; p.agxHighlightEv = f[6]; p.agxGamut = f[7];
    p.highlightShoulder = f[8]; p.shadowLift = f[9]; p.highlightRecovery = f[10];
    p.displayP3 = i[1]; p.applyLens = i[2]; p.lensGreenRow = i[3]; p.quadBaseX = i[4];
    p.quadBaseY = i[5]; p.lowStep = i[6]; p.activeL = i[7]; p.activeT = i[8];
    p.activeR = i[9]; p.activeB = i[10];
    const int rc = bgucpu::look(p, go.get(), dO.get());
    if (rc == 0) {
        go.commit();
        dO.commit();
    } else {
        LOGW("bgu cpu look failed rc=%d", rc);
    }
    return rc;
}

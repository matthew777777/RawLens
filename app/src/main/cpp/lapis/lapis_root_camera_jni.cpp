// SPDX-License-Identifier: GPL-3.0-or-later
#include <jni.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/v4l2-subdev.h>

extern "C" JNIEXPORT jintArray JNICALL
Java_com_matthew_rawlens_LapisRootCameraNative_activeSensorFormat(JNIEnv* env, jclass) {
    int fd = open("/dev/v4l-subdev24", O_RDWR | O_CLOEXEC);
    if (fd < 0) return nullptr;
    v4l2_subdev_format fmt{};
    fmt.which = V4L2_SUBDEV_FORMAT_ACTIVE;
    int status = ioctl(fd, VIDIOC_SUBDEV_G_FMT, &fmt);
    close(fd);
    if (status < 0) return nullptr;
    jint values[] = {static_cast<jint>(fmt.format.width), static_cast<jint>(fmt.format.height),
                     static_cast<jint>(fmt.format.code)};
    jintArray out = env->NewIntArray(3);
    if (out) env->SetIntArrayRegion(out, 0, 3, values);
    return out;
}

#include <chrono>

#include "../hexa/rawr_reduced.h"
#include "../hgfu/hgfu.h"
#include "../common/block_gain_flatten.h"
#include <android/log.h>
#include <array>
#include "../hexa/third_party/rawr/CfaRemosaic.h"
#include <vector>
#include <exception>

namespace {
// 200 MP 4x4 GBRG -> Bayer through the HGF-U network: half = 50 MP (2x2 area mean), else full resolution.
// Output black * 4 / white 4092, as the 2x2 sums have.
bool learnedHexa(const uint16_t* in, int w, int h, float black, uint16_t* out, bool half, uint32_t* rgb, float noiseScale) {
    const auto g = rawlens::measureBlockGainMap(in, w, h, 4, black, 1023.0f);
    hgfu::Job j;
    j.src = in; j.stride = size_t(w); j.width = w; j.height = h; j.block = 4; j.order = 2; j.half = half;
    j.black = black; j.white = 1023; j.gain = g.flatTiles ? g.gain.data() : nullptr; j.gainCols = g.cols; j.gainRows = g.rows;
    j.dst = out; j.outBlack = black * 4; j.outWhite = 4092; j.rgb = rgb; j.noiseScale = noiseScale;
    hgfu::Report r;
    const bool ok = hgfu::remosaic(j, r);
    __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_WARN, "RawLens", "HGF-U 4x4 remosaic %dx%d half=%d: %s, %.0f ms, noise a=%.3g b=%.3g, sub-pixel gain %d tiles p-p %.1f %%",
                        w, h, int(half), ok ? "ok" : r.error, r.ms, r.noiseA, r.noiseB, g.flatTiles, g.peakToPeak * 100);
    return ok;
}
// One-step development: the network's RGB goes here; null = not wanted.
uint32_t* rgbTarget(JNIEnv* env, jobject rgb, jlong pixels) {
    if (!rgb) return nullptr;
    if (env->GetDirectBufferCapacity(rgb) < pixels * 4) throw std::invalid_argument("RGB buffer too small");
    return static_cast<uint32_t*>(env->GetDirectBufferAddress(rgb));
}
double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

// Both return milliseconds; negative = the GPU could not run the network and the rawr CPU remosaic made the image.
extern "C" JNIEXPORT jdouble JNICALL
Java_com_matthew_rawlens_LapisRootCameraNative_hexaReduced(JNIEnv* env, jclass, jobject src,
        jint width, jint height, jfloat black, jobject dst, jboolean phaseFit, jobject rgb, jfloat noiseScale) {
    auto* in = static_cast<const uint16_t*>(env->GetDirectBufferAddress(src));
    auto* out = static_cast<uint16_t*>(env->GetDirectBufferAddress(dst));
    try {
        if (width < 16 || height < 16 ||
            env->GetDirectBufferCapacity(src) < jlong(width)*height*2 ||
            env->GetDirectBufferCapacity(dst) < jlong(width/2)*(height/2)*2)
            throw std::invalid_argument("Hexadeca reduction buffer too small");
        const auto start = std::chrono::steady_clock::now();
        if (!phaseFit && learnedHexa(in, width, height, black, out, true, rgbTarget(env, rgb, jlong(width/2)*(height/2)), noiseScale)) return since(start);
        rawlens::rawrReduced(in, width, height, 2, black, out, phaseFit, 8);
        return -since(start);
    } catch (const std::exception& e) {
        env->ThrowNew(env->FindClass("java/io/IOException"), e.what());
        return 0;
    }
}


#include <algorithm>
#include <array>
#include <cmath>
#include <android/log.h>

#include "../common/block_gain_flatten.h"

namespace {
// S5KHPE 4x4 sub-pixel pattern (canvas texture at 2x/4x): see block_gain_flatten.h.
void flattenHexaSubPixelGain(uint16_t* img, int w, int h, float black, float white) {
    const auto r = rawlens::flattenBlockGain(img, w, h, 4, black, white);
    __android_log_print(ANDROID_LOG_INFO, "RawLens", "Hexa sub-pixel gain: %d flat tiles, p-p %.1f %%",
                        r.flatTiles, r.peakToPeak * 100);
}
}  // namespace

// Own sensor zoom from the 200 MP 4x4 block readout: centre crop, then
// 4x: full-resolution 4x4-block -> Bayer remosaic (rawr High), DN scaled x4;
// Both first divide out the per-shot 4x4 sub-pixel gain pattern (flattenHexaSubPixelGain).
// 2x: 2x2 same-colour sums + Quad Detail remosaic (DN x4 by summation).
// Output is always 4080x3056 GBRG, black*4 / white 4092 like the 200->50 MP path.
extern "C" JNIEXPORT jdouble JNICALL
Java_com_matthew_rawlens_LapisRootCameraNative_hexaZoom(JNIEnv* env, jclass, jobject src,
        jint width, jint height, jfloat black, jobject dst, jint zoom, jobject rgb, jfloat noiseScale) {
    auto* in = static_cast<const uint16_t*>(env->GetDirectBufferAddress(src));
    auto* out = static_cast<uint16_t*>(env->GetDirectBufferAddress(dst));
    constexpr int ow = 4080, oh = 3056;
    try {
        if (zoom != 2 && zoom != 4) throw std::invalid_argument("zoom must be 2 or 4");
        const int cw = zoom == 4 ? ow : ow * 2, ch = zoom == 4 ? oh : oh * 2;
        if (width != 16320 || height != 12240 || !in || !out ||
            env->GetDirectBufferCapacity(src) < jlong(width)*height*2 ||
            env->GetDirectBufferCapacity(dst) < jlong(ow)*oh*2)
            throw std::invalid_argument("Hexadeca zoom buffer too small");
        // Offsets are multiples of 8 so the 4x4 block phase (GBRG) is kept.
        const int x0 = ((width - cw) / 2) & ~7, y0 = ((height - ch) / 2) & ~7;
        const auto start = std::chrono::steady_clock::now();
        std::vector<uint16_t> crop(size_t(cw) * ch);
        for (int y = 0; y < ch; ++y)
            std::copy_n(in + size_t(y0 + y) * width + x0, cw, crop.data() + size_t(y) * cw);
        if (learnedHexa(crop.data(), cw, ch, black, out, zoom == 2, rgbTarget(env, rgb, jlong(ow)*oh), noiseScale)) return since(start);
        // Crop origin is a multiple of 8, so crop (y&7, x&7) is the sensor's sub-pixel phase.
        flattenHexaSubPixelGain(crop.data(), cw, ch, black, 1023.0f);
        if (zoom == 4) {
            using namespace rawrcam::imaging;
            remosaicBlockCfa(crop.data(), cw, ch, 4, 2, 8, CfaRemosaicQuality::High, 1.0f, black);
            for (size_t i = 0; i < crop.size(); ++i) out[i] = uint16_t(std::min<uint32_t>(4092u, uint32_t(crop[i]) * 4u));
        } else {
            rawlens::rawrReduced(crop.data(), cw, ch, 2, black, out, false, 8);
        }
        return -since(start);
    } catch (const std::exception& e) {
        env->ThrowNew(env->FindClass("java/io/IOException"), e.what());
        return 0;
    }
}

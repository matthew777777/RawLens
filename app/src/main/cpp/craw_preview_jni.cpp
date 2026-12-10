// SPDX-License-Identifier: GPL-3.0-or-later
// Gallery preview of a .CRAW take: one RAW16 frame -> small sRGB JPEG
// (craw_preview.h), stored by the committer as a THMB chunk.
#include <jni.h>

#include "craw_preview.h"

#include <craw/Writer.h>

#include <algorithm>
#include <vector>

extern "C" {

// levels: black[4], white, neutral[3], colorMatrix[9] (zeros = unknown).
// Returns null when the frame cannot be rendered; a preview is never worth a take.
JNIEXPORT jbyteArray JNICALL
Java_com_matthew_rawlens_CrawWriter_renderPreview(JNIEnv* env, jobject, jobject src, jint offset, jint size, jint w,
                                                  jint h, jint stride, jint cfa, jdoubleArray levels, jint orientation) {
    const auto* s = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    if (!s || w < 2 || h < 2 || stride % 2 || stride < w * 2 || cfa < 0 || cfa > 3 || offset < 0 ||
        env->GetArrayLength(levels) != 17) return nullptr;
    if (static_cast<int64_t>(h - 1) * stride + int64_t{w} * 2 > size) return nullptr;
    double v[17];
    env->GetDoubleArrayRegion(levels, 0, 17, v);
    try {
        preview::PreviewDesc d;
        d.width = static_cast<uint32_t>(w & ~1);
        d.height = static_cast<uint32_t>(h & ~1);
        d.cfa = cfa;
        std::copy(v, v + 4, d.black.begin());
        d.white = v[4];
        std::copy(v + 5, v + 8, d.neutral.begin());
        std::copy(v + 8, v + 17, d.colorMatrix.begin());
        d.orientation = orientation;
        const auto jpeg = preview::encodeJpeg(
            preview::renderPreview(reinterpret_cast<const uint16_t*>(s + offset), static_cast<size_t>(stride / 2), d));
        jbyteArray out = env->NewByteArray(static_cast<jsize>(jpeg.size()));
        if (out) env->SetByteArrayRegion(out, 0, static_cast<jsize>(jpeg.size()), reinterpret_cast<const jbyte*>(jpeg.data()));
        return out;
    } catch (...) {
        return nullptr;
    }
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteThumbnail(JNIEnv* env, jobject, jlong handle, jlong timestampNs,
                                                            jbyteArray jpeg) {
    auto* writer = reinterpret_cast<craw::Writer*>(handle);
    if (!writer || !jpeg) return -2;
    std::vector<uint8_t> bytes(static_cast<size_t>(env->GetArrayLength(jpeg)));
    env->GetByteArrayRegion(jpeg, 0, static_cast<jsize>(bytes.size()), reinterpret_cast<jbyte*>(bytes.data()));
    try {
        writer->addThumbnail(timestampNs, bytes.data(), bytes.size());
        return 0;
    } catch (...) {
        return -5;
    }
}

}  // extern "C"

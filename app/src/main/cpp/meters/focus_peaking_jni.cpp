// SPDX-License-Identifier: GPL-3.0-or-later
// Display-preview mask and native RAW detail detection.
#include <jni.h>
#include <android/bitmap.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../monitor/overlays/cpu_reference.h"

namespace {
/**
 * Display-preview peaking mask. [rgba] is an ARGB_8888 bitmap in memory
 * order (R, G, B, A bytes), [out] receives one alpha byte per pixel.
 */
void displayMask(const uint8_t* rgba, uint32_t rgbaStride, int width, int height,
                 uint8_t* out, uint32_t outStride) {
    using namespace monitoring_overlays;
    const int count = width * height;
    static thread_local std::vector<float> luma, clean, core, mask;
    luma.resize(count);
    core.resize(count);
    mask.resize(count);
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = rgba + size_t(y) * rgbaStride;
        float* dst = luma.data() + size_t(y) * width;
        for (int x = 0; x < width; ++x) {
            const uint8_t* p = row + x * 4;
            dst[x] = (0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2]) / 255.0f;
        }
    }
    clean = luma;
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const int i = y * width + x;
            const float center = luma[i];
            const float axialLow = std::min({luma[i - 1], luma[i + 1], luma[i - width], luma[i + width]});
            const float axialHigh = std::max({luma[i - 1], luma[i + 1], luma[i - width], luma[i + width]});
            if (axialHigh - axialLow > 0.025f || (center >= axialLow && center <= axialHigh)) continue;
            const float low = std::min({axialLow, luma[i - width - 1], luma[i - width + 1],
                                       luma[i + width - 1], luma[i + width + 1]});
            const float high = std::max({axialHigh, luma[i - width - 1], luma[i - width + 1],
                                        luma[i + width - 1], luma[i + width + 1]});
            // Suppress isolated bright or dark pixels while retaining thin diagonal edges.
            if (high - low <= 0.025f) clean[i] = std::clamp(center, low, high);
        }
    }
    FocusPeakingParams params{};
    params.sensitivity = 0.50f;  // RAWr's live monitoring default.
    // Preview noise from sparse 2x2 diagonal differences: flat areas and ramps give zero, and the median
    // ignores edges. It only ever raises the threshold, so a clean picture looks as before (after RawLUX R2.0).
    std::array<int, 256> histogram{};
    float strict = 0.0f;  // 0 = clean picture, 1 = noisy: how much a lone dot is held back below
    int samples = 0;
    for (int y = 1; y < height; y += 9) {
        for (int x = 1; x < width; x += 9) {
            const int i = y * width + x;
            const float d = std::abs(luma[i] - luma[i - 1] - luma[i - width] + luma[i - width - 1]);
            ++histogram[std::min(255, int(d * 255.0f + 0.5f))];
            ++samples;
        }
    }
    if (samples >= 64) {
        int median = 0, below = histogram[0];
        while (below * 2 < samples && median < 255) below += histogram[++median];
        const float noise = float(median) / (255.0f * 1.34898f);
        params.absoluteNoiseFloor += std::clamp((noise - 0.012f) * 5.5f, 0.0f, 0.32f);
        strict = std::clamp((noise - 0.006f) / 0.014f, 0.0f, 1.0f);
    }
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::array<float, 9> neighborhood;
            int n = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const int row = std::clamp(y + dy, 0, height - 1) * width;
                for (int dx = -1; dx <= 1; ++dx) {
                    neighborhood[n++] = clean[row + std::clamp(x + dx, 0, width - 1)];
                }
            }
            core[y * width + x] = cpu_reference::focusAlphaFromScore(
                    cpu_reference::focusScore3x3(neighborhood, params), params);
        }
    }
    // Lines go on, noise does not: full weight only where the edge continues two pixels away on both sides,
    // farther than one bright pixel's own response reaches. The luma buffer is free now (after RawLUX R2.0).
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int i = y * width + x;
            const float a = core[i];
            if (strict <= 0.0f || x < 2 || y < 2 || x + 2 >= width || y + 2 >= height) { luma[i] = a; continue; }
            float top = 0.0f, bottom = 0.0f, left = 0.0f, right = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                top = std::max(top, core[i - 2 * width + k]);
                bottom = std::max(bottom, core[i + 2 * width + k]);
                left = std::max(left, core[i + k * width - 2]);
                right = std::max(right, core[i + k * width + 2]);
            }
            const float both = std::max(std::min(top, bottom), std::min(left, right));
            const float one = std::max({top, bottom, left, right});
            const float support = std::min(1.0f, both / 0.04f);
            const float kept = support + (1.0f - support) * 0.16f * std::min(1.0f, one / 0.08f);
            luma[i] = a * (1.0f - strict * (1.0f - kept));
        }
    }
    core.swap(luma);
    // rawr look: solid outline, not a faint glow. The core is lifted to full
    // strength quickly and the ring around it fills in, so edges read as a
    // continuous 2-3 px line once the mask is scaled up to the screen.
    for (int i = 0; i < count; ++i) core[i] = std::min(1.0f, core[i] * 2.0f);
    cpu_reference::dilateFocusAlpha(core.data(), mask.data(), width, height, 0.7f);
    for (int y = 0; y < height; ++y) {
        uint8_t* dst = out + size_t(y) * outStride;
        const float* src = mask.data() + size_t(y) * width;
        for (int x = 0; x < width; ++x) dst[x] = static_cast<uint8_t>(src[x] * 255.0f + 0.5f);
    }
}
}  // namespace

/**
 * [source] ARGB_8888 preview copy -> [target] ALPHA_8 mask of the same size,
 * both locked in place: no Java arrays, no per-frame allocation.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_NativeFocusPeaking_displayMaskBitmapNative(
        JNIEnv* env, jobject, jobject source, jobject target) {
    AndroidBitmapInfo in{}, out{};
    if (AndroidBitmap_getInfo(env, source, &in) != ANDROID_BITMAP_RESULT_SUCCESS ||
        AndroidBitmap_getInfo(env, target, &out) != ANDROID_BITMAP_RESULT_SUCCESS) return JNI_FALSE;
    if (in.format != ANDROID_BITMAP_FORMAT_RGBA_8888 || out.format != ANDROID_BITMAP_FORMAT_A_8 ||
        in.width != out.width || in.height != out.height || in.width == 0 || in.height == 0) return JNI_FALSE;
    void* src = nullptr;
    void* dst = nullptr;
    if (AndroidBitmap_lockPixels(env, source, &src) != ANDROID_BITMAP_RESULT_SUCCESS || !src) return JNI_FALSE;
    if (AndroidBitmap_lockPixels(env, target, &dst) != ANDROID_BITMAP_RESULT_SUCCESS || !dst) {
        AndroidBitmap_unlockPixels(env, source);
        return JNI_FALSE;
    }
    displayMask(static_cast<const uint8_t*>(src), in.stride, int(in.width), int(in.height),
                static_cast<uint8_t*>(dst), out.stride);
    AndroidBitmap_unlockPixels(env, target);
    AndroidBitmap_unlockPixels(env, source);
    return JNI_TRUE;
}

namespace {
constexpr int N = 16, P = 32, COUNT = N * N, STRIDE = N + 1;
template<typename T> T clamp(T value, T low, T high) { return std::min(std::max(value, low), high); }
struct Scratch {
    std::array<float, COUNT> green{}, clean{}, smooth{}, detail{};
    std::array<uint8_t, COUNT> clip{};
    std::array<float, COUNT / 4> residual{};
    std::array<int, STRIDE * STRIDE> integral{};
};
int detect(Scratch& s, float modelVariance) {
    auto& g = s.green;
    float low = g[0], high = g[0];
    for (float v : g) { if (!std::isfinite(v)) return -1; low = std::min(low, v); high = std::max(high, v); }
    if (high - low < 0.006f) return -1;
    int k = 0;
    for (int y = 0; y < N; y += 2) for (int x = 0; x < N; x += 2) {
        const int i = y * N + x;
        s.residual[k++] = std::abs(g[i] - g[i + 1] - g[i + N] + g[i + N + 1]);
    }
    std::sort(s.residual.begin(), s.residual.end());
    const float median = (s.residual[k / 2 - 1] + s.residual[k / 2]) * 0.5f;
    const float measured = median / 1.34898f;
    const float variance = std::max(std::isfinite(modelVariance) ? std::max(0.f, modelVariance) : 0.f,
                                    measured * measured);
    const float spike = std::max(0.03f, 6.f * std::sqrt(variance));
    s.clean = g;
    for (int y = 1; y < N - 1; ++y) for (int x = 1; x < N - 1; ++x) {
        const int i = y * N + x;
        const float l = g[i - 1], r = g[i + 1], u = g[i - N], d = g[i + N];
        const float mn = std::min({l, r, u, d}), mx = std::max({l, r, u, d});
        if ((g[i] > mx + spike || g[i] < mn - spike) && mx - mn < spike * 0.5f)
            s.clean[i] = (l + r + u + d) * 0.25f;
    }
    auto& p = s.clean; auto& b = s.smooth;
    for (int y = 1; y < N - 1; ++y) for (int x = 1; x < N - 1; ++x) {
        const int i = y * N + x;
        b[i] = (p[i-N-1] + 2.f*p[i-N] + p[i-N+1] + 2.f*p[i-1] + 4.f*p[i] +
                2.f*p[i+1] + p[i+N-1] + 2.f*p[i+N] + p[i+N+1]) / 16.f;
    }
    auto& integral = s.integral; integral.fill(0);
    for (int y = 0; y < N; ++y) {
        int sum = 0;
        for (int x = 0; x < N; ++x) {
            if (s.clip[y * N + x]) ++sum;
            integral[(y+1)*STRIDE+x+1] = integral[y*STRIDE+x+1] + sum;
        }
    }
    const float floor = std::max(0.006f, 6.f * std::sqrt(0.234375f * variance));
    const float floorSquared = floor * floor;
    s.detail.fill(0.f);
    for (int y = 3; y < N - 3; ++y) for (int x = 3; x < N - 3; ++x) {
        const int l = x-3, r = x+4, t = y-3, d = y+4;
        if (integral[d*STRIDE+r]-integral[t*STRIDE+r]-integral[d*STRIDE+l]+integral[t*STRIDE+l]) continue;
        const int i = y * N + x;
        const float gx = b[i+1]-b[i-1], gy = b[i+N]-b[i-N];
        const float hx = b[i+2]-b[i-2], hy = b[i+2*N]-b[i-2*N];
        const float fine = gx*gx+gy*gy, coarse = hx*hx+hy*hy;
        const float diagonal = fine > 0.f ? 2.f * std::abs(gx*gy) / fine : 0.f;
        const float ratio = 0.68f - 0.06f * diagonal;
        if (fine >= floorSquared && fine >= ratio*ratio*coarse) s.detail[i] = fine;
    }
    int best = -1; float strength = 0.f;
    for (int y = 3; y < N - 3; ++y) for (int x = 3; x < N - 3; ++x) {
        const int i = y * N + x;
        if (s.detail[i] <= strength) continue;
        int neighbors = 0;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx)
            if ((dx || dy) && s.detail[i + dy*N + dx] > 0.f) ++neighbors;
        if (neighbors >= 2) { best = i; strength = s.detail[i]; }
    }
    return best;
}
int tangentAt(int edge, const Scratch& s) {
    const float gx = s.smooth[edge+1] - s.smooth[edge-1];
    const float gy = s.smooth[edge+N] - s.smooth[edge-N];
    if (std::abs(gx) <= 0.41421356f * std::abs(gy)) return 0;
    if (std::abs(gy) <= 0.41421356f * std::abs(gx)) return 2;
    return gx * gy < 0.f ? 1 : 3;
}

}
extern "C" JNIEXPORT jboolean JNICALL
Java_com_matthew_rawlens_NativeFocusPeaking_sampleNative(
    JNIEnv* env, jobject, jobject raw, jint width, jint height, jint rowStride, jint pixelStride,
    jint packedBits, jint cfa, jfloatArray calibration, jdoubleArray noise, jint cols, jint rows, jintArray output) {
    auto* bytes = static_cast<const uint8_t*>(env->GetDirectBufferAddress(raw));
    const jlong capacity = env->GetDirectBufferCapacity(raw);
    if (!bytes || width < P || height < P || cols <= 0 || cols > 512 || rows <= 0 || rows > 512 ||
        width > 65536 || height > 65536 || int64_t(width) * height > INT32_MAX || cfa < 0 || cfa > 3 || rowStride <= 0 || !calibration || !noise || !output ||
        env->GetArrayLength(calibration) != 5 || env->GetArrayLength(noise) != 8 ||
        env->GetArrayLength(output) != cols * rows * 2) return JNI_FALSE;
    int64_t rowBytes;
    if (packedBits == 10 && width % 4 == 0) rowBytes = int64_t(width) / 4 * 5;
    else if (packedBits == 12 && width % 2 == 0) rowBytes = int64_t(width) / 2 * 3;
    else if (packedBits == 0 && pixelStride >= 2) rowBytes = int64_t(width - 1) * pixelStride + 2;
    else return JNI_FALSE;
    if (rowStride < rowBytes || int64_t(height - 1) * rowStride + rowBytes > capacity) return JNI_FALSE;
    float cal[5]; double profile[8];
    env->GetFloatArrayRegion(calibration, 0, 5, cal);
    env->GetDoubleArrayRegion(noise, 0, 8, profile);
    if (env->ExceptionCheck()) return JNI_FALSE;
    float inv[4];
    for (int phase = 0; phase < 4; ++phase) {
        if (!std::isfinite(cal[0]) || !std::isfinite(cal[phase+1]) || cal[0] <= cal[phase+1]) return JNI_FALSE;
        inv[phase] = 1.f / (cal[0] - cal[phase+1]);
    }
    auto code = [&](int x, int y) -> uint16_t {
        const uint8_t* row = bytes + int64_t(y) * rowStride;
        if (packedBits == 10) {
            const int base = x / 4 * 5, shift = x % 4 * 2;
            return uint16_t((uint16_t(row[base+x%4]) << 2) | ((row[base+4] >> shift) & 3));
        }
        if (packedBits == 12) {
            const int base = x / 2 * 3, shift = x % 2 * 4;
            return uint16_t((uint16_t(row[base+x%2]) << 4) | ((row[base+2] >> shift) & 15));
        }
        uint16_t v; std::memcpy(&v, row + int64_t(x) * pixelStride, sizeof(v)); return v;
    };
    Scratch scratch;
    std::vector<jint> points(cols * rows * 2, -1);
    const bool sameParity = cfa == 1 || cfa == 2;
    const int green0 = sameParity ? 0 : 1, green1 = sameParity ? 3 : 2;
    for (int row = 0; row < rows; ++row) {
        const int cy = int((float(row) + 0.5f) * float(height) / float(rows));
        const int qy = clamp((cy - P/2) / 2 * 2, 0, (height - P) / 2 * 2);
        for (int col = 0; col < cols; ++col) {
            const int cx = int((float(col) + 0.5f) * float(width) / float(cols));
            const int qx = clamp((cx - P/2) / 2 * 2, 0, (width - P) / 2 * 2);
            float mean = 0.f;
            for (int gy = 0; gy < N; ++gy) for (int gx = 0; gx < N; ++gx) {
                float quad[4]; bool saturated = false;
                for (int phase = 0; phase < 4; ++phase) {
                    const int x = qx + gx*2 + (phase & 1), y = qy + gy*2 + (phase >> 1);
                    const float normalized = (float(code(x, y)) - cal[phase+1]) * inv[phase];
                    if (normalized >= 0.98f) saturated = true;
                    quad[phase] = clamp(normalized, 0.f, 1.f);
                }
                const int i = gy * N + gx;
                scratch.green[i] = (quad[green0] + quad[green1]) * 0.5f;
                scratch.clip[i] = saturated;
                mean += scratch.green[i];
            }
            mean /= float(COUNT);
            float variance = 0.f;
            for (int phase = 0; phase < 4; ++phase) {
                const double slope = profile[phase*2], offset = profile[phase*2+1];
                if (std::isfinite(slope) && std::isfinite(offset) && slope >= 0 && offset >= 0)
                    variance = std::max(variance, float(slope * double(mean) + offset));
            }
            const int edge = detect(scratch, variance);
            if (edge >= 0) {
                const int index = (row * cols + col) * 2;
                points[index] = (qy + edge/N*2) * width + qx + edge%N*2;
                points[index+1] = tangentAt(edge, scratch);
            }
        }
    }
    env->SetIntArrayRegion(output, 0, cols * rows * 2, points.data());
    return env->ExceptionCheck() ? JNI_FALSE : JNI_TRUE;
}

// SPDX-License-Identifier: Apache-2.0
//
// RAW Lite: a Bayer frame carried inside a 10-bit video picture.
//
// The four colours of the Bayer pattern lie side by side in the luma plane, so
// the video encoder sees four smooth pictures instead of a checkerboard:
//
//     (row 0, column 0) | (row 0, column 1)
//     ------------------+------------------
//     (row 1, column 0) | (row 1, column 1)
//
// Samples go through a square-root curve, which keeps sensor noise about equally
// large at every brightness. The curve ends at `top`, at most 1023: a noisy
// frame gets a lower one, so its noise always reaches the encoder equally
// strong and no space is spent on storing noise exactly. The chroma planes are
// plain grey.
// Used by the recorder (pack) and by every converter (unpack).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace rawlite {

constexpr float kFloor = -0.02f;  // this much below black survives, as a part of the full range
constexpr float kTop = 1023.0f;
constexpr float kMinTop = 40.0f;
// Noise the encoder should see, in codes. Measured on MediaTek at QP 1-6: the
// error stays at 0.7-0.85 of the sensor noise, at ISO 100 and at ISO 9000.
constexpr float kNoiseCodes = 2.75f;

// Curve end for a sensor whose noise variance grows by `gain` per raw step.
inline float topFor(double gain, float black, float white) {
    if (!(gain > 0)) return kTop;
    return std::clamp(2 * kNoiseCodes * std::sqrt(float((white - black) * (1 - kFloor) / gain)), kMinTop, kTop);
}

struct Curve {
    float black, white, top = kTop;
    // code = sqrt(gain * raw + offset)
    float gain() const { return top * top / ((white - black) * (1 - kFloor)); }
    float offset() const { return -gain() * (black + kFloor * (white - black)); }
    uint16_t code(float raw) const {
        const float v = std::clamp(gain() * raw + offset(), 0.0f, top * top);
        return static_cast<uint16_t>(std::lrintf(std::sqrt(v)));
    }
    uint16_t raw(uint16_t code) const {
        code = std::min(code, static_cast<uint16_t>(std::lrintf(top)));
        const float v = (float(code) * float(code) - offset()) / gain();
        return static_cast<uint16_t>(std::clamp(std::lrintf(v), 0L, long(white)));
    }
};

// Two output rows (left and right half) from one Bayer row of `half` * 2 samples.
inline void packRow(const uint16_t* in, uint16_t* left, uint16_t* right, int half, const Curve& c) {
    int x = 0;
#if defined(__aarch64__)
    const float32x4_t g = vdupq_n_f32(c.gain()), o = vdupq_n_f32(c.offset());
    const float32x4_t zero = vdupq_n_f32(0), most = vdupq_n_f32(c.top * c.top);
    auto one = [&](uint16x4_t v) {
        const float32x4_t f = vfmaq_f32(o, vcvtq_f32_u32(vmovl_u16(v)), g);
        return vmovn_u32(vcvtnq_u32_f32(vsqrtq_f32(vminq_f32(vmaxq_f32(f, zero), most))));
    };
    for (; x + 8 <= half; x += 8) {
        const uint16x8x2_t p = vld2q_u16(in + 2 * x);
        vst1q_u16(left + x, vshlq_n_u16(vcombine_u16(one(vget_low_u16(p.val[0])), one(vget_high_u16(p.val[0]))), 6));
        vst1q_u16(right + x, vshlq_n_u16(vcombine_u16(one(vget_low_u16(p.val[1])), one(vget_high_u16(p.val[1]))), 6));
    }
#endif
    for (; x < half; ++x) {
        left[x] = static_cast<uint16_t>(c.code(in[2 * x]) << 6);
        right[x] = static_cast<uint16_t>(c.code(in[2 * x + 1]) << 6);
    }
}

// `in` points at the first sample of the window; strides count samples, width and height are even.
inline void pack(const uint16_t* in, size_t inStride, int width, int height, const Curve& c,
                 uint16_t* luma, size_t lumaStride) {
    for (int y = 0; y < height; ++y) {
        uint16_t* out = luma + size_t(y / 2 + (y & 1) * (height / 2)) * lumaStride;
        packRow(in + size_t(y) * inStride, out, out + width / 2, width / 2, c);
    }
}

// `luma` is P010 (10 bits at the top of each word); `out` gets the Bayer frame, tightly packed.
inline void unpack(const uint16_t* luma, size_t lumaStride, int width, int height, const Curve& c, uint16_t* out) {
    std::vector<uint16_t> table(1024);
    for (int i = 0; i < 1024; ++i) table[size_t(i)] = c.raw(static_cast<uint16_t>(i));
    for (int y = 0; y < height; ++y) {
        const uint16_t* in = luma + size_t(y / 2 + (y & 1) * (height / 2)) * lumaStride;
        uint16_t* o = out + size_t(y) * size_t(width);
        for (int x = 0; x < width / 2; ++x) {
            o[2 * x] = table[in[x] >> 6];
            o[2 * x + 1] = table[in[x + width / 2] >> 6];
        }
    }
}

}  // namespace rawlite

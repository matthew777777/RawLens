// SPDX-License-Identifier: Apache-2.0
//
// Small sRGB previews for the THMB chunk (SPEC.md section 1.5): RAW frame ->
// RGB -> baseline JPEG, no dependencies. RawLens's own copy of the
// CinematicRAWStudio-Encoder example (examples/preview); the CRAW library
// only stores the finished JPEG.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace preview {

struct PreviewDesc {
    uint32_t width = 0, height = 0;        // samples, even
    int cfa = 0;                           // 0 RGGB, 1 GRBG, 2 GBRG, 3 BGGR, 4 RGB cells
    std::array<double, 4> black{};         // 2x2 row-major
    double white = 65535;
    std::array<double, 3> neutral{};       // AsShotNeutral; zeros = estimate from the picture
    std::array<double, 9> colorMatrix{};   // XYZ -> camera (DNG ColorMatrix, daylight); zeros = none
    int orientation = 0;                   // degrees clockwise to turn the frame upright
    uint32_t maxEdge = 480;                // longest side of the preview in pixels
    // Optional lens shading: gains R, Gr, Gb, B per grid point (LSHD layout).
    const float* shading = nullptr;
    uint32_t shadingColumns = 0, shadingRows = 0;
};

struct PreviewImage {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb;  // interleaved sRGB
};

namespace detail {

inline std::array<double, 9> invert3(const std::array<double, 9>& m) {
    const double a = m[4] * m[8] - m[5] * m[7], b = m[5] * m[6] - m[3] * m[8], c = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * a + m[1] * b + m[2] * c;
    if (!(std::abs(det) > 1e-9)) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
    return {a / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
            b / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
            c / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det};
}

// White-balanced camera RGB -> linear sRGB. Rows are normalised so that
// neutral stays neutral whatever the matrix's illuminant.
inline std::array<double, 9> cameraToSrgb(const std::array<double, 9>& xyzToCamera) {
    static constexpr double kXyz[9] = {0.4124564, 0.3575761, 0.1804375, 0.2126729, 0.7151522,
                                       0.0721750, 0.0193339, 0.1191920, 0.9503041};
    std::array<double, 9> m{};
    for (int r = 0; r < 3; ++r) {
        double sum = 0;
        for (int c = 0; c < 3; ++c) {
            for (int k = 0; k < 3; ++k) m[r * 3 + c] += xyzToCamera[r * 3 + k] * kXyz[k * 3 + c];
            sum += m[r * 3 + c];
        }
        if (!(sum > 1e-6)) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
        for (int c = 0; c < 3; ++c) m[r * 3 + c] /= sum;
    }
    return invert3(m);
}

}  // namespace detail

// Averages up to 2x2 spread-out cells per pixel (no demosaic needed at this
// size, and reading the whole frame would cost several times more), then white
// balance, colour matrix, a brightness lift and the sRGB curve. A few
// milliseconds on a phone: one per recording is enough.
inline PreviewImage renderPreview(const uint16_t* raw, size_t stride, const PreviewDesc& d) {
    const uint32_t cw = d.width / 2, ch = d.height / 2;
    if (!raw || cw == 0 || ch == 0 || stride < d.width || d.maxEdge == 0 || d.cfa < 0 || d.cfa > 4)
        throw std::invalid_argument("preview::renderPreview: bad arguments");
    const double scale = std::min(1.0, double(d.maxEdge) / std::max(cw, ch));
    const uint32_t w = std::max(1u, static_cast<uint32_t>(cw * scale + 0.5));
    const uint32_t h = std::max(1u, static_cast<uint32_t>(ch * scale + 0.5));
    // Colour (0 R, 1 G, 2 B, 3 unused) and shading plane of each cell position.
    static constexpr int kColour[5][4] = {{0, 1, 1, 2}, {1, 0, 2, 1}, {1, 2, 0, 1}, {2, 1, 1, 0}, {0, 1, 2, 3}};
    static constexpr int kPlane[5][4] = {{0, 1, 2, 3}, {1, 0, 3, 2}, {2, 3, 0, 1}, {3, 2, 1, 0}, {0, 1, 3, 1}};
    const int *colour = kColour[d.cfa], *plane = kPlane[d.cfa];
    const bool shaded = d.shading && d.shadingColumns && d.shadingRows;

    std::vector<float> lin(size_t{w} * h * 3);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t y0 = static_cast<uint32_t>(uint64_t{y} * ch / h);
        const uint32_t y1 = std::max(y0 + 1, static_cast<uint32_t>((uint64_t{y} + 1) * ch / h));
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t x0 = static_cast<uint32_t>(uint64_t{x} * cw / w);
            const uint32_t x1 = std::max(x0 + 1, static_cast<uint32_t>((uint64_t{x} + 1) * cw / w));
            uint64_t sum[4] = {0, 0, 0, 0};
            const uint32_t sy = (y1 - y0 + 1) / 2, sx = (x1 - x0 + 1) / 2;
            for (uint32_t cy = y0; cy < y1; cy += sy) {
                const uint16_t *r0 = raw + 2 * size_t{cy} * stride, *r1 = r0 + stride;
                for (uint32_t cx = x0; cx < x1; cx += sx) {
                    sum[0] += r0[2 * cx]; sum[1] += r0[2 * cx + 1];
                    sum[2] += r1[2 * cx]; sum[3] += r1[2 * cx + 1];
                }
            }
            const double n = double((x1 - x0 + sx - 1) / sx) * ((y1 - y0 + sy - 1) / sy);
            double v[4] = {0, 0, 0, 0};
            int count[4] = {0, 0, 0, 0};
            for (int p = 0; p < 4; ++p) {
                double s = (sum[p] / n - d.black[p]) / std::max(1.0, d.white - d.black[p]);
                if (shaded) {
                    const auto tap = [](double f, uint32_t points, uint32_t& i, double& t) {
                        const double g = std::clamp(f * points - 0.5, 0.0, points - 1.0);
                        i = static_cast<uint32_t>(g); t = g - i;
                    };
                    uint32_t gx, gy;
                    double tx, ty;
                    tap((x + 0.5) / w, d.shadingColumns, gx, tx);
                    tap((y + 0.5) / h, d.shadingRows, gy, ty);
                    const uint32_t gx1 = std::min(gx + 1, d.shadingColumns - 1), gy1 = std::min(gy + 1, d.shadingRows - 1);
                    const auto at = [&](uint32_t i, uint32_t j) {
                        return double(d.shading[(size_t{j} * d.shadingColumns + i) * 4 + plane[p]]);
                    };
                    s *= (at(gx, gy) * (1 - tx) + at(gx1, gy) * tx) * (1 - ty) + (at(gx, gy1) * (1 - tx) + at(gx1, gy1) * tx) * ty;
                }
                v[colour[p]] += s;
                ++count[colour[p]];
            }
            for (int c = 0; c < 3; ++c) lin[(size_t{y} * w + x) * 3 + c] = static_cast<float>(std::max(0.0, v[c] / count[c]));
        }
    }

    std::array<double, 3> neutral = d.neutral;
    if (!(neutral[0] > 0 && neutral[1] > 0 && neutral[2] > 0)) {  // grey world over unclipped pixels
        neutral = {1e-6, 1e-6, 1e-6};
        for (size_t i = 0; i < lin.size(); i += 3)
            if (std::max({lin[i], lin[i + 1], lin[i + 2]}) < 0.95f)
                for (int c = 0; c < 3; ++c) neutral[c] += lin[i + c];
    }
    // Gains >= 1: every clipped channel reaches 1, so highlights stay white.
    const double top = std::max({neutral[0], neutral[1], neutral[2]});
    const bool hasMatrix = std::any_of(d.colorMatrix.begin(), d.colorMatrix.end(), [](double m) { return m != 0; });
    const std::array<double, 9> m = hasMatrix ? detail::cameraToSrgb(d.colorMatrix)
                                              : std::array<double, 9>{1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::vector<float> luma(size_t{w} * h);
    for (size_t i = 0; i < luma.size(); ++i) {
        double cam[3];
        for (int c = 0; c < 3; ++c) cam[c] = std::min(1.0, lin[3 * i + c] * std::min(64.0, top / neutral[c]));
        for (int c = 0; c < 3; ++c)
            lin[3 * i + c] = static_cast<float>(std::clamp(m[3 * c] * cam[0] + m[3 * c + 1] * cam[1] + m[3 * c + 2] * cam[2], 0.0, 1.0));
        luma[i] = 0.2126f * lin[3 * i] + 0.7152f * lin[3 * i + 1] + 0.0722f * lin[3 * i + 2];
    }
    // Linear RAW looks dark: lift the brightest 1 % towards white, at most 8x.
    const size_t q = luma.size() * 99 / 100;
    std::nth_element(luma.begin(), luma.begin() + static_cast<std::ptrdiff_t>(q), luma.end());
    const double lift = std::clamp(0.9 / std::max(1e-4, double(luma[q])), 1.0, 8.0);

    std::array<uint8_t, 4096> curve;
    for (size_t i = 0; i < curve.size(); ++i) {
        const double l = std::min(1.0, double(i) / 4095 * lift);
        curve[i] = static_cast<uint8_t>((l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1 / 2.4) - 0.055) * 255 + 0.5);
    }

    const int turns = (((d.orientation % 360) + 360) % 360 + 45) / 90 % 4;
    PreviewImage out;
    out.width = turns % 2 ? h : w;
    out.height = turns % 2 ? w : h;
    out.rgb.resize(lin.size());
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t ox = turns == 0 ? x : turns == 1 ? h - 1 - y : turns == 2 ? w - 1 - x : y;
            const uint32_t oy = turns == 0 ? y : turns == 1 ? x : turns == 2 ? h - 1 - y : w - 1 - x;
            const float* s = &lin[(size_t{y} * w + x) * 3];
            uint8_t* o = &out.rgb[(size_t{oy} * out.width + ox) * 3];
            for (int c = 0; c < 3; ++c) o[c] = curve[static_cast<size_t>(s[c] * 4095.f + 0.5f)];
        }
    return out;
}

// Baseline JFIF JPEG, 4:4:4, the standard (Annex K) tables.
inline std::vector<uint8_t> encodeJpeg(const PreviewImage& im, int quality = 85) {
    if (im.width == 0 || im.height == 0 || im.width > 65535 || im.height > 65535 ||
        im.rgb.size() != size_t{im.width} * im.height * 3)
        throw std::invalid_argument("preview::encodeJpeg: bad image");
    static constexpr uint8_t kZig[64] = {0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                         12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                         35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                         58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};
    static constexpr uint8_t kLumaQ[64] = {16, 11, 10, 16, 24,  40,  51,  61,  12, 12, 14, 19, 26,  58,  60,  55,
                                           14, 13, 16, 24, 40,  57,  69,  56,  14, 17, 22, 29, 51,  87,  80,  62,
                                           18, 22, 37, 56, 68,  109, 103, 77,  24, 35, 55, 64, 81,  104, 113, 92,
                                           49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99};
    static constexpr uint8_t kChromaQ[64] = {17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99,
                                             24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99, 99, 99, 99, 99,
                                             99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
                                             99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99};
    static constexpr uint8_t kDcBits[2][16] = {{0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0},
                                               {0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0}};
    static constexpr uint8_t kAcBits[2][16] = {{0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d},
                                               {0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77}};
    static constexpr uint8_t kAcLuma[162] = {
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71,
        0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0, 0x24, 0x33, 0x62, 0x72,
        0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x34, 0x35, 0x36, 0x37,
        0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83,
        0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3,
        0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};
    static constexpr uint8_t kAcChroma[162] = {
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71, 0x13, 0x22,
        0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0, 0x15, 0x62, 0x72, 0xd1,
        0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26, 0x27, 0x28, 0x29, 0x2a, 0x35, 0x36,
        0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a,
        0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a,
        0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba,
        0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8, 0xf9, 0xfa};

    std::vector<uint8_t> o{0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F', 0, 1, 1, 0, 0, 1, 0, 1, 0, 0};
    const auto put = [&](std::initializer_list<int> b) { for (int v : b) o.push_back(static_cast<uint8_t>(v)); };
    quality = std::clamp(quality, 1, 100);
    const int qs = quality < 50 ? 5000 / quality : 200 - 2 * quality;
    int quant[2][64];
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 64; ++i) quant[t][i] = std::clamp(((t ? kChromaQ : kLumaQ)[i] * qs + 50) / 100, 1, 255);
        put({0xFF, 0xDB, 0, 67, t});
        for (int i = 0; i < 64; ++i) put({quant[t][kZig[i]]});
    }
    put({0xFF, 0xC0, 0, 17, 8, static_cast<int>(im.height >> 8), static_cast<int>(im.height & 255),
         static_cast<int>(im.width >> 8), static_cast<int>(im.width & 255), 3, 1, 0x11, 0, 2, 0x11, 1, 3, 0x11, 1});
    struct Code { uint16_t bits = 0; uint8_t len = 0; };
    std::vector<Code> huff[2][2];  // [AC][chroma]
    for (int t = 0; t < 2; ++t)
        for (int ac = 0; ac < 2; ++ac) {
            const uint8_t* bits = ac ? kAcBits[t] : kDcBits[t];
            const int n = ac ? 162 : 12;
            auto& table = huff[ac][t];
            table.resize(256);
            put({0xFF, 0xC4, (19 + n) >> 8, (19 + n) & 255, ac << 4 | t});
            for (int i = 0; i < 16; ++i) put({bits[i]});
            int code = 0, at = 0;
            for (int len = 1; len <= 16; ++len, code <<= 1)
                for (int i = 0; i < bits[len - 1]; ++i, ++at) {
                    const int symbol = ac ? (t ? kAcChroma : kAcLuma)[at] : at;
                    put({symbol});
                    table[static_cast<size_t>(symbol)] = {static_cast<uint16_t>(code++), static_cast<uint8_t>(len)};
                }
        }
    put({0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0});

    uint32_t buffer = 0;
    int held = 0;
    const auto emit = [&](uint32_t v, int n) {
        buffer = buffer << n | v;
        for (held += n; held >= 8; held -= 8) {
            const auto b = static_cast<uint8_t>(buffer >> (held - 8));
            o.push_back(b);
            if (b == 0xFF) o.push_back(0);
        }
    };
    const auto value = [&](const Code& c, int v, int size) {
        emit(c.bits, c.len);
        if (size) emit(static_cast<uint32_t>(v < 0 ? v + (1 << size) - 1 : v), size);
    };
    const auto sizeOf = [](int v) { int n = 0; for (v = std::abs(v); v; v >>= 1) ++n; return n; };
    float basis[8][8];
    for (int u = 0; u < 8; ++u)
        for (int x = 0; x < 8; ++x)
            basis[u][x] = static_cast<float>((u ? 0.5 : std::sqrt(0.125)) * std::cos((2 * x + 1) * u * 3.14159265358979323846 / 16));
    int dc[3] = {0, 0, 0};
    for (uint32_t by = 0; by < im.height; by += 8)
        for (uint32_t bx = 0; bx < im.width; bx += 8) {
            float px[3][64];
            for (uint32_t y = 0; y < 8; ++y)
                for (uint32_t x = 0; x < 8; ++x) {
                    const uint8_t* p = &im.rgb[(size_t{std::min(by + y, im.height - 1)} * im.width + std::min(bx + x, im.width - 1)) * 3];
                    const float r = p[0], g = p[1], b = p[2];
                    px[0][y * 8 + x] = 0.299f * r + 0.587f * g + 0.114f * b - 128;
                    px[1][y * 8 + x] = -0.168736f * r - 0.331264f * g + 0.5f * b;
                    px[2][y * 8 + x] = 0.5f * r - 0.418688f * g - 0.081312f * b;
                }
            for (int c = 0; c < 3; ++c) {
                float t[64], f[64];
                for (int y = 0; y < 8; ++y)
                    for (int u = 0; u < 8; ++u) {
                        t[y * 8 + u] = 0;
                        for (int x = 0; x < 8; ++x) t[y * 8 + u] += px[c][y * 8 + x] * basis[u][x];
                    }
                for (int v = 0; v < 8; ++v)
                    for (int u = 0; u < 8; ++u) {
                        f[v * 8 + u] = 0;
                        for (int y = 0; y < 8; ++y) f[v * 8 + u] += t[y * 8 + u] * basis[v][y];
                    }
                const int k = c > 0;
                int z[64];
                for (int i = 0; i < 64; ++i) z[i] = static_cast<int>(std::lround(f[kZig[i]] / static_cast<float>(quant[k][kZig[i]])));
                const int diff = z[0] - dc[c];
                dc[c] = z[0];
                value(huff[0][k][static_cast<size_t>(sizeOf(diff))], diff, sizeOf(diff));
                int run = 0;
                for (int i = 1; i < 64; ++i) {
                    if (z[i] == 0) { ++run; continue; }
                    for (; run > 15; run -= 16) value(huff[1][k][0xF0], 0, 0);
                    const int n = sizeOf(z[i]);
                    value(huff[1][k][static_cast<size_t>(run << 4 | n)], z[i], n);
                    run = 0;
                }
                if (run) value(huff[1][k][0], 0, 0);
            }
        }
    if (held) emit((1u << (8 - held)) - 1, 8 - held);
    put({0xFF, 0xD9});
    return o;
}

}  // namespace preview

// SPDX-License-Identifier: GPL-3.0-or-later
//
// Portable C++ BGU viewfinder filters; see bgu_cpu.h. Each function is a
// line-by-line transcription of its Halide generator's algorithm (not its
// schedule). The VF low-res image is tiny (~68x51), so one thread is enough.
#include "bgu_cpu.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bgucpu {
namespace {

inline int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
// Halide float lerp: zero * (1 - w) + one * w.
inline float lerpf(float a, float b, float t) { return a * (1.0f - t) + b * t; }

}  // namespace

// ---------------------------------------------------------------- downsample

void downsample(const uint16_t *in, int w, int h, int c, int factor, uint16_t *out) {
    const int ow = 1 + (w - 1) / factor;
    const int oh = 1 + (h - 1) / factor;
    const int area = factor * factor;
    for (int ch = 0; ch < c; ++ch) {
        const uint16_t *plane = in + (size_t)ch * w * h;
        uint16_t *oplane = out + (size_t)ch * ow * oh;
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                int32_t sum = 0;
                for (int ry = 0; ry < factor; ++ry) {
                    const int sy = clampi(y * factor + ry, 0, h - 1);
                    for (int rx = 0; rx < factor; ++rx) {
                        sum += plane[(size_t)sy * w + clampi(x * factor + rx, 0, w - 1)];
                    }
                }
                oplane[(size_t)y * ow + x] = (uint16_t)((sum + area / 2) / area);
            }
        }
    }
}

// ----------------------------------------------------------------------- fit

namespace {

constexpr int kMoments = 22;  // 10 Gram (symmetric 4x4) + 12 rhs
constexpr int kPad = 3;       // 7-tap blur radius: cells outside the grid feed it

}  // namespace

int fit(const float *guide, const float *developed, int w, int h, int s, float r,
        float lambda, int gw, int gh, int gz, float *grid) {
    if (w <= 0 || h <= 0 || s < 1 || !(r > 0) || gw <= 0 || gh <= 0 || gz <= 0) return -1;
    const size_t plane = (size_t)w * h;
    auto at = [&](const float *img, int x, int y, int ch) {
        return img[ch * plane + (size_t)clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)];
    };

    // Histogram over the padded cell range [-3, g+3) in x and y (Halide's
    // bounds inference computes these virtual cells with repeat_edge
    // sampling); z outside [0, gz) is zero. Layout: [y][x][z][moment].
    const int pw = gw + 2 * kPad, ph = gh + 2 * kPad;
    thread_local std::vector<float> hist, tmpA, tmpB;
    const size_t cellStride = (size_t)gz * kMoments;
    hist.assign((size_t)pw * ph * cellStride, 0.0f);
    const float invR = 1.0f / r;
    for (int cy = -kPad; cy < gh + kPad; ++cy) {
        for (int cx = -kPad; cx < gw + kPad; ++cx) {
            float *cell = hist.data() + ((size_t)(cy + kPad) * pw + (cx + kPad)) * cellStride;
            for (int ry = 0; ry < s; ++ry) {
                const int sy = cy * s + ry - s / 2;
                for (int rx = 0; rx < s; ++rx) {
                    const int sx = cx * s + rx - s / 2;
                    const float sr = at(guide, sx, sy, 0);
                    const float sg = at(guide, sx, sy, 1);
                    const float sb = at(guide, sx, sy, 2);
                    // curve_alpha = 0 (generator default): gray = luma.
                    const float luma = 0.25f * sr + 0.5f * sg + 0.25f * sb;
                    const float pos = clampf(luma, 0.0f, 1.0f);
                    const int zi = (int)std::nearbyint(pos * invR);  // round half to even
                    if (zi < 0 || zi >= gz) continue;
                    const float vr = at(developed, sx, sy, 0);
                    const float vg = at(developed, sx, sy, 1);
                    const float vb = at(developed, sx, sy, 2);
                    float *m = cell + (size_t)zi * kMoments;
                    m[0] += sr * sr; m[1] += sr * sg; m[2] += sr * sb; m[3] += sr;
                    m[4] += sg * sg; m[5] += sg * sb; m[6] += sg;
                    m[7] += sb * sb; m[8] += sb; m[9] += 1.0f;
                    m[10] += vr * sr; m[11] += vr * sg; m[12] += vr * sb; m[13] += vr;
                    m[14] += vg * sr; m[15] += vg * sg; m[16] += vg * sb; m[17] += vg;
                    m[18] += vb * sr; m[19] += vb * sg; m[20] += vb * sb; m[21] += vb;
                }
            }
        }
    }

    // Separable 1/(d+1)^3 blur: z, then y, then x (generator order).
    const float t0 = 1.0f, t1 = 1.0f / 8, t2 = 1.0f / 27, t3 = 1.0f / 64;
    tmpA.assign(hist.size(), 0.0f);
    // blurz on the full padded range.
    for (int cy = 0; cy < ph; ++cy) {
        for (int cx = 0; cx < pw; ++cx) {
            const float *src = hist.data() + ((size_t)cy * pw + cx) * cellStride;
            float *dst = tmpA.data() + ((size_t)cy * pw + cx) * cellStride;
            auto hz = [&](int z, int m) {
                return (z < 0 || z >= gz) ? 0.0f : src[(size_t)z * kMoments + m];
            };
            for (int z = 0; z < gz; ++z) {
                for (int m = 0; m < kMoments; ++m) {
                    dst[(size_t)z * kMoments + m] =
                        t0 * hz(z, m) + t1 * (hz(z - 1, m) + hz(z + 1, m)) +
                        t2 * (hz(z - 2, m) + hz(z + 2, m)) + t3 * (hz(z - 3, m) + hz(z + 3, m));
                }
            }
        }
    }
    // blury: needed for padded x range, grid y range.
    tmpB.assign(hist.size(), 0.0f);
    for (int y = 0; y < gh; ++y) {
        const int py = y + kPad;
        for (int cx = 0; cx < pw; ++cx) {
            auto bz = [&](int yy, size_t k) {
                return tmpA[((size_t)yy * pw + cx) * cellStride + k];
            };
            float *dst = tmpB.data() + ((size_t)py * pw + cx) * cellStride;
            for (size_t k = 0; k < cellStride; ++k) {
                dst[k] = t0 * bz(py, k) + t1 * (bz(py - 1, k) + bz(py + 1, k)) +
                         t2 * (bz(py - 2, k) + bz(py + 2, k)) +
                         t3 * (bz(py - 3, k) + bz(py + 3, k));
            }
        }
    }

    const size_t gplane = (size_t)gw * gh * gz;
    for (int y = 0; y < gh; ++y) {
        const int py = y + kPad;
        for (int x = 0; x < gw; ++x) {
            const int px = x + kPad;
            auto by = [&](int xx, size_t k) {
                return tmpB[((size_t)py * pw + xx) * cellStride + k];
            };
            for (int z = 0; z < gz; ++z) {
                float bx[kMoments];
                for (int m = 0; m < kMoments; ++m) {
                    const size_t k = (size_t)z * kMoments + m;
                    bx[m] = t0 * by(px, k) + t1 * (by(px - 1, k) + by(px + 1, k)) +
                            t2 * (by(px - 2, k) + by(px + 2, k)) +
                            t3 * (by(px - 3, k) + by(px + 3, k));
                }
                // Normal equations A (4x4) x = b (4x3).
                float A[4][4] = {
                    {bx[0], bx[1], bx[2], bx[3]},
                    {bx[1], bx[4], bx[5], bx[6]},
                    {bx[2], bx[5], bx[7], bx[8]},
                    {bx[3], bx[6], bx[8], bx[9]},
                };
                float b[4][3];
                for (int j = 0; j < 3; ++j)
                    for (int i = 0; i < 4; ++i) b[i][j] = bx[10 + 4 * j + i];

                const float epsilon = 1e-6f;
                const float n = A[3][3];
                const float outLuma = b[3][0] + 2.0f * b[3][1] + b[3][2] + epsilon * (n + 1.0f);
                const float inLuma = A[3][0] + 2.0f * A[3][1] + A[3][2] + epsilon * (n + 1.0f);
                const float gain = outLuma / inLuma;
                const float wLambda = lambda * (n + 1.0f);
                A[0][0] += wLambda; A[1][1] += wLambda; A[2][2] += wLambda; A[3][3] += wLambda;
                b[0][0] += wLambda * gain;
                b[1][1] += wLambda * gain;
                b[2][2] += wLambda * gain;

                // Gauss-Jordan without pivoting, generator order.
                float f[4][7];
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) f[i][j] = A[i][j];
                    for (int j = 0; j < 3; ++j) f[i][4 + j] = b[i][j];
                }
                for (int k = 0; k < 3; ++k) {
                    for (int i = k + 1; i < 4; ++i) {
                        const float q = f[i][k] / f[k][k];
                        for (int j = k + 1; j < 7; ++j) f[i][j] -= f[k][j] * q;
                        f[i][k] = 0.0f;
                    }
                }
                for (int k = 3; k > 0; --k) {
                    for (int i = 0; i < k; ++i) {
                        const float q = f[i][k] / f[k][k];
                        for (int j = k + 1; j < 7; ++j) f[i][j] -= f[k][j] * q;
                        f[i][k] = 0.0f;
                    }
                }
                float sol[4][3];
                for (int i = 0; i < 4; ++i) {
                    const float inv = 1.0f / f[i][i];
                    for (int j = 0; j < 3; ++j) sol[i][j] = f[i][4 + j] * inv;
                }
                // result = transpose(sol): ch = row * 4 + col, row in 0..2.
                const size_t base = (size_t)x + (size_t)gw * ((size_t)y + (size_t)gh * z);
                for (int row = 0; row < 3; ++row)
                    for (int col = 0; col < 4; ++col)
                        grid[base + gplane * (row * 4 + col)] = sol[col][row];
            }
        }
    }
    return 0;
}

// ---------------------------------------------------------------------- look

namespace {

// [col][row], identical to the generator's tables.
const float AGX_INSET[3][3] = {
    {0.856627153315983f, 0.137318972929847f, 0.111898212999950f},
    {0.095121240538159f, 0.761241990602591f, 0.076799418603190f},
    {0.048251606145858f, 0.101439036467562f, 0.811302368396859f},
};
const float AGX_OUTSET[3][3] = {
    {1.127100581814437f, -0.141329763498438f, -0.141329763498438f},
    {-0.110606643096603f, 1.157823702216272f, -0.110606643096603f},
    {-0.016493938717835f, -0.016493938717834f, 1.251936406595040f},
};
const float ACESCG_TO_REC2020[3][3] = {
    {1.025877552449f, -0.002232441770f, -0.005013950857f},
    {-0.020020686312f, 1.004568990995f, -0.025282661381f},
    {-0.005775003430f, -0.002349522759f, 1.030082295555f},
};
const float REC2020_TO_SRGB[3][3] = {
    {1.6604910021f, -0.1245504745f, -0.0181507634f},
    {-0.5876411388f, 1.1328998971f, -0.1005788980f},
    {-0.0728498633f, -0.0083494226f, 1.1187296614f},
};
const float REC2020_TO_DISPLAY_P3[3][3] = {
    {1.343578252570f, -0.065297452837f, 0.002821787226f},
    {-0.282179670449f, 1.075787915784f, -0.019598494598f},
    {-0.061398582051f, -0.010490463088f, 1.016776707234f},
};

struct V3 {
    float r, g, b;
};

inline V3 mul(const float m[3][3], V3 v) {
    return V3{m[0][0] * v.r + m[1][0] * v.g + m[2][0] * v.b,
              m[0][1] * v.r + m[1][1] * v.g + m[2][1] * v.b,
              m[0][2] * v.r + m[1][2] * v.g + m[2][2] * v.b};
}

inline float smoothstepGlsl(float e0, float e1, float x) {
    const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

inline float agxSigmoid(float x) {
    return -17.86f * x * x * x * x * x * x * x + 78.01f * x * x * x * x * x * x +
           -126.7f * x * x * x * x * x + 92.06f * x * x * x * x + -28.72f * x * x * x +
           4.361f * x * x + -0.1718f * x + 0.002857f;
}

inline float gamutScale(float d, float a) {
    return std::fabs(d) < 0.000001f ? 1.0f : (d > 0.0f ? (1.0f - a) / d : -a / d);
}

inline float srgbOetf(float l) {
    return l <= 0.0031308f ? 12.92f * l : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
}

inline int emod2(int v) { return ((v % 2) + 2) % 2; }

}  // namespace

int look(const LookParams &p, float *guideOut, float *devOut) {
    if (p.w <= 0 || p.h <= 0 || p.lensCols <= 0 || p.lensRows <= 0) return -1;
    const int w = p.w, h = p.h;
    const size_t plane = (size_t)w * h;
    const size_t lplane = (size_t)p.lensCols * p.lensRows;
    auto M = [](const float *m, int col, int row) { return m[col + 3 * row]; };
    auto lensAt = [&](int ix, int iy, int ch) {
        return p.lens[ch * lplane + (size_t)iy * p.lensCols + ix];
    };
    const float cols = (float)p.lensCols, rows = (float)p.lensRows;
    const float aw = (float)std::max(p.activeR - p.activeL - 1, 1);
    const float ah = (float)std::max(p.activeB - p.activeT - 1, 1);
    const float evGain = std::pow(2.0f, p.exposureEv);
    const float shoulderAmt = clampf(p.highlightShoulder, 0.0f, 1.0f);
    const float evRange = p.agxShadowEv + p.agxHighlightEv;
    const float pivot = p.agxShadowEv / evRange;
    const float lo = -2.473931188f - p.agxShadowEv;
    const float invLn2 = 1.4426950408889634f;
    const bool isJpeg = p.jpeg != 0;
    const bool p3 = p.displayP3 != 0;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t)y * w + x;
            const float qr = p.quad[i], qgr = p.quad[plane + i], qgb = p.quad[2 * plane + i],
                        qb = p.quad[3 * plane + i];
            guideOut[i] = srgbOetf(qr);
            guideOut[plane + i] = srgbOetf((qgr + qgb) * 0.5f);
            guideOut[2 * plane + i] = srgbOetf(qb);

            // Lens gain, manual bilinear with clamp-to-edge.
            const int qx = p.quadBaseX + x * p.lowStep;
            const int qy = p.quadBaseY + y * p.lowStep;
            float br = qr, bgr = qgr, bgb = qgb, bb = qb;
            if (p.applyLens != 0) {
                const float nuvx = clampf((float)(qx - p.activeL) / aw, 0.0f, 1.0f);
                const float nuvy = clampf((float)(qy - p.activeT) / ah, 0.0f, 1.0f);
                const float uvx = (nuvx * (cols - 1.0f) + 0.5f) / cols;
                const float uvy = (nuvy * (rows - 1.0f) + 0.5f) / rows;
                const float tx = uvx * cols - 0.5f, ty = uvy * rows - 0.5f;
                const int ix0 = clampi((int)std::floor(tx), 0, p.lensCols - 1);
                const int iy0 = clampi((int)std::floor(ty), 0, p.lensRows - 1);
                const int ix1 = clampi(ix0 + 1, 0, p.lensCols - 1);
                const int iy1 = clampi(iy0 + 1, 0, p.lensRows - 1);
                const float fx = tx - std::floor(tx), fy = ty - std::floor(ty);
                auto bil = [&](int ch) {
                    return lerpf(lerpf(lensAt(ix0, iy0, ch), lensAt(ix1, iy0, ch), fx),
                                 lerpf(lensAt(ix0, iy1, ch), lensAt(ix1, iy1, ch), fx), fy);
                };
                const float lgR = bil(0), lgGe = bil(1), lgGo = bil(2), lgB = bil(3);
                const bool oddRow = emod2(qy + p.lensGreenRow) != 0;
                br = qr * lgR;
                bgr = qgr * (oddRow ? lgGo : lgGe);
                bgb = qgb * (oddRow ? lgGe : lgGo);
                bb = qb * lgB;
            }

            float outR, outG, outB;
            if (!isJpeg) {
                // Clipped highlights -> white, not pink: near sensor clip, converge on
                // the WB'd neutral (min gain on every channel) before the CCM.
                const float gG = (p.wb[1] + p.wb[2]) * 0.5f;
                const float minG = std::min(p.wb[0], std::min(gG, p.wb[3]));
                const float hBlend = std::max(smoothstepGlsl(0.70f, 0.99f, qr),
                                     std::max(smoothstepGlsl(0.70f, 0.99f, (qgr + qgb) * 0.5f),
                                              smoothstepGlsl(0.70f, 0.99f, qb)));
                const float rawR = lerpf(br * p.wb[0], minG, hBlend);
                const float rawG = lerpf((bgr * p.wb[1] + bgb * p.wb[2]) * 0.5f, minG, hBlend);
                const float rawB = lerpf(bb * p.wb[3], minG, hBlend);
                auto ch = [&](int row) {
                    const float v = std::max(
                        M(p.ccm, 0, row) * rawR + M(p.ccm, 1, row) * rawG + M(p.ccm, 2, row) * rawB,
                        0.0f);
                    return std::pow(v * 2.0f / (v * 2.0f + 1.0f), 1.0f / 2.2f);
                };
                outR = ch(0); outG = ch(1); outB = ch(2);
            } else {
                const V3 cam{std::max(br, 0.0f), std::max((bgr + bgb) * 0.5f, 0.0f),
                             std::max(bb, 0.0f)};
                const float wBlend = std::max(smoothstepGlsl(0.70f, 0.99f, cam.r),
                                              std::max(smoothstepGlsl(0.70f, 0.99f, cam.g),
                                                       smoothstepGlsl(0.70f, 0.99f, cam.b)));
                const V3 camW{lerpf(cam.r, p.camWhite[0], wBlend) * evGain,
                              lerpf(cam.g, p.camWhite[1], wBlend) * evGain,
                              lerpf(cam.b, p.camWhite[2], wBlend) * evGain};
                auto acesRow = [&](int row) {
                    return M(p.camToAces, 0, row) * camW.r + M(p.camToAces, 1, row) * camW.g +
                           M(p.camToAces, 2, row) * camW.b;
                };
                V3 toAces{acesRow(0), acesRow(1), acesRow(2)};
                const float peak = std::max(0.0f, std::max(toAces.r, std::max(toAces.g, toAces.b)));
                const float balanceT = clampf((peak - 0.18f) / 0.42f, 0.0f, 1.0f);
                const float balanceFade = 1.0f - balanceT * balanceT * (3.0f - 2.0f * balanceT);
                const float toe = 0.06f / (0.06f + peak);
                float balanceGain =
                    peak >= 0.6f ? 1.0f
                                 : 1.0f + 3.0f * clampf(p.shadowLift, 0.0f, 1.0f) * toe * toe *
                                              balanceFade * smoothstepGlsl(0.001f, 0.008f, peak);
                const float distance =
                    std::max(std::log(std::max(peak, 0.125f)) / std::log(2.0f) + 3.0f, 0.0f);
                const float depth = distance * distance / (distance + 1.0f);
                balanceGain *= std::pow(2.0f, -clampf(p.highlightRecovery, 0.0f, 1.0f) *
                                                  (1.0f - std::exp(-1.6f * depth)));
                toAces = V3{toAces.r * balanceGain, toAces.g * balanceGain, toAces.b * balanceGain};
                const V3 rec = mul(ACESCG_TO_REC2020, toAces);

                if (p.jpeg == 3) {
                    // Basic display transform in output primaries.
                    const V3 bs = mul(REC2020_TO_SRGB, rec);
                    const V3 bp = mul(REC2020_TO_DISPLAY_P3, rec);
                    const V3 bd{std::max(p3 ? bp.r : bs.r, 0.0f), std::max(p3 ? bp.g : bs.g, 0.0f),
                                std::max(p3 ? bp.b : bs.b, 0.0f)};
                    const float basicPeak = std::max(bd.r, std::max(bd.g, bd.b));
                    const float knee = 0.76f - 0.16f * shoulderAmt;
                    const float d = 1.0f - knee;
                    const float mapped = 1.0f - d * (d / (std::max(basicPeak, knee) + d - knee));
                    const float scale = mapped / std::max(basicPeak, 1e-6f);
                    const float white = 1.0f - 1.0f / (1.0f + 0.15f * (basicPeak - mapped));
                    auto bc = [&](float lin) {
                        const float compressed = lerpf(lin * scale, mapped, white);
                        return srgbOetf(clampf(basicPeak > knee ? compressed : lin, 0.0f, 1.0f));
                    };
                    outR = bc(bd.r); outG = bc(bd.g); outB = bc(bd.b);
                } else {
                    const V3 scene{std::max(rec.r, 0.0f), std::max(rec.g, 0.0f),
                                   std::max(rec.b, 0.0f)};
                    auto shoulder = [&](float s) {
                        if (!(s > 0.9f && p.highlightShoulder > 0.0f)) return s;
                        const float t = (s - 0.9f) / 0.8f;
                        return lerpf(s, 0.9f + 0.8f * (1.0f - std::exp(-t)), shoulderAmt);
                    };
                    const V3 sh{shoulder(scene.r), shoulder(scene.g), shoulder(scene.b)};
                    const V3 v0 = mul(AGX_INSET, sh);
                    auto tone = [&](float v) {
                        const float vl = std::log(std::max(v, 1e-10f)) * invLn2;
                        const float vn = clampf((vl - lo) / evRange, 0.0f, 1.0f);
                        const float vc = clampf(pivot + (vn - pivot) * p.agxContrast, 0.0f, 1.0f);
                        return agxSigmoid(vc);
                    };
                    V3 vs{tone(v0.r), tone(v0.g), tone(v0.b)};
                    if (p.jpeg == 2) {
                        const float ll = vs.r * 0.2126f + vs.g * 0.7152f + vs.b * 0.0722f;
                        auto pun = [&](float v) {
                            return ll + 1.4f * (std::pow(std::max(v, 0.0f), 1.35f) - ll);
                        };
                        vs = V3{pun(vs.r), pun(vs.g), pun(vs.b)};
                    }
                    const V3 vo = mul(AGX_OUTSET, vs);
                    const V3 vp{lerpf(vs.r, vo.r, p.agxPurity), lerpf(vs.g, vo.g, p.agxPurity),
                                lerpf(vs.b, vo.b, p.agxPurity)};
                    const V3 vpow{std::pow(std::max(vp.r, 0.0f), 2.2f),
                                  std::pow(std::max(vp.g, 0.0f), 2.2f),
                                  std::pow(std::max(vp.b, 0.0f), 2.2f)};
                    const float mappedLuma = vpow.r * 0.2627f + vpow.g * 0.6780f + vpow.b * 0.0593f;
                    const float sceneLuma = scene.r * 0.2627f + scene.g * 0.6780f + scene.b * 0.0593f;
                    const float ratio =
                        sceneLuma > 1e-9f ? mappedLuma / std::max(sceneLuma, 1e-9f) : 1.0f;
                    const V3 vh{lerpf(vpow.r, scene.r * ratio, p.agxHue),
                                lerpf(vpow.g, scene.g * ratio, p.agxHue),
                                lerpf(vpow.b, scene.b * ratio, p.agxHue)};
                    const float gsat = vh.r * 0.2627f + vh.g * 0.6780f + vh.b * 0.0593f;
                    const V3 vsat{gsat + p.agxSaturation * (vh.r - gsat),
                                  gsat + p.agxSaturation * (vh.g - gsat),
                                  gsat + p.agxSaturation * (vh.b - gsat)};
                    const V3 vd = p3 ? mul(REC2020_TO_DISPLAY_P3, vsat) : mul(REC2020_TO_SRGB, vsat);
                    const float anchor =
                        clampf(vd.r * 0.2126f + vd.g * 0.7152f + vd.b * 0.0722f, 0.0f, 1.0f);
                    const float dr = vd.r - anchor, dg = vd.g - anchor, db = vd.b - anchor;
                    const float sc = std::min(gamutScale(dr, anchor),
                                              std::min(gamutScale(dg, anchor), gamutScale(db, anchor)));
                    const float scm = lerpf(1.0f, clampf(sc, 0.0f, 1.0f), p.agxGamut);
                    outR = srgbOetf(clampf(anchor + scm * dr, 0.0f, 1.0f));
                    outG = srgbOetf(clampf(anchor + scm * dg, 0.0f, 1.0f));
                    outB = srgbOetf(clampf(anchor + scm * db, 0.0f, 1.0f));
                }
            }
            devOut[i] = outR;
            devOut[plane + i] = outG;
            devOut[2 * plane + i] = outB;
        }
    }
    return 0;
}

}  // namespace bgucpu

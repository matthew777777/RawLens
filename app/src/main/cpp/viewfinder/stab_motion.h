// SPDX-License-Identifier: GPL-3.0-or-later
//
// Live stabilization: picture motion between two developed frames, beyond what
// the gyro predicts. Gyro-guided pyramidal Lucas-Kanade (inverse compositional,
// gain/offset free) on a grid of points, then one robust similarity (shift,
// roll, scale) over all of them, so a person walking through the picture does
// not steer the camera path. Grid cells that kept disagreeing with the last
// fits (near ground while walking) count less, so the fit stays on one layer of
// the scene instead of hopping between near and far. No Android dependency (host-testable).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace stabmotion {

constexpr int kGridX = 12, kGridY = 7, kPoints = kGridX * kGridY;
constexpr int kLevels = 3;
constexpr int kHalf = 10;          // LK window half size, every level
constexpr int kTargetW = 640;      // luma width the tracker works at
constexpr int kMinInliers = 12;
constexpr float kMemoryRate = 0.2f;  // per frame: ~5 frames of memory

struct Fit {
    float tx = 0, ty = 0, roll = 0, scale = 0;  // luma px, rad (x' = x - roll*y), log
    float rms = 0;                              // inlier residual, luma px
    int tracked = 0, inliers = 0;
};

class Tracker {
public:
    // Whole-pixel downscale from the encode size; false when the frame is too small.
    bool init(int w, int h) {
        step_ = std::max(1, (w + kTargetW / 2) / kTargetW);
        srcW_ = w; srcH_ = h;
        w_[0] = w / step_; h_[0] = h / step_;
        for (int l = 1; l < kLevels; ++l) { w_[l] = w_[l - 1] / 2; h_[l] = h_[l - 1] / 2; }
        if (w_[kLevels - 1] < 4 * kHalf || h_[kLevels - 1] < 3 * kHalf) return false;
        for (auto& s : pyr_) for (int l = 0; l < kLevels; ++l) s[l].assign((size_t)w_[l] * h_[l], 0.f);
        cur_ = 0;
        return true;
    }
    int step() const { return step_; }
    int lumaW() const { return w_[0]; }
    int lumaH() const { return h_[0]; }
    // Grid point k in luma px.
    void point(int k, float* x, float* y) const {
        *x = (k % kGridX + 0.5f) * w_[0] / kGridX;
        *y = (k / kGridX + 0.5f) * h_[0] / kGridY;
    }

    // Loads the next frame (u16 luma, stride in samples, codes in the upper
    // bits); the previous one becomes the reference.
    void load(const uint16_t* y, int stride) {
        cur_ ^= 1;
        std::vector<float>& o = pyr_[cur_][0];
        const int n = std::min(step_, 4);  // up to 4x4 samples per cell: enough to not alias
        int off[4];
        for (int i = 0; i < n; ++i) off[i] = (2 * i + 1) * step_ / (2 * n);
        const float norm = 1.f / (64.f * n * n);
        for (int r = 0; r < h_[0]; ++r) {
            float* d = &o[(size_t)r * w_[0]];
            std::fill(d, d + w_[0], 0.f);
            for (int a = 0; a < n; ++a) {
                const uint16_t* s = y + (int64_t)(r * step_ + off[a]) * stride;
                for (int c = 0; c < w_[0]; ++c) {
                    uint32_t v = 0;
                    for (int b = 0; b < n; ++b) v += s[c * step_ + off[b]];
                    d[c] += (float)v;
                }
            }
            for (int c = 0; c < w_[0]; ++c) d[c] *= norm;
        }
        for (int l = 1; l < kLevels; ++l) down(pyr_[cur_][l - 1], w_[l - 1], h_[l - 1], pyr_[cur_][l], w_[l], h_[l]);
    }

    // pred: predicted content displacement per grid point (luma px, x/y pairs)
    // from the reference to the loaded frame. Returns false when the picture
    // is not trackable (dark, blurred, flat).
    bool match(const float* pred, Fit* out) {
        float px[kPoints], py[kPoints], rx[kPoints], ry[kPoints], q[kPoints];
        int cell[kPoints];
        int n = 0;
        for (int k = 0; k < kPoints; ++k) {
            float x, y, p[2], e;
            if (!corner(k, &x, &y)) continue;
            predAt(pred, x, y, p);
            float dx = p[0], dy = p[1];
            if (!track(x, y, &dx, &dy, &e)) continue;
            px[n] = x - 0.5f * w_[0]; py[n] = y - 0.5f * h_[0];
            rx[n] = dx - p[0]; ry[n] = dy - p[1];
            q[n] = std::sqrt(e * e + misfit_[k]); cell[n] = k; ++n;
        }
        *out = Fit{};
        out->tracked = n;
        if (n < kMinInliers) return false;
        if (!fit(px, py, rx, ry, q, n, out)) return false;
        for (int i = 0; i < n; ++i) {
            const float ex = out->tx + out->scale * px[i] - out->roll * py[i] - rx[i];
            const float ey = out->ty + out->scale * py[i] + out->roll * px[i] - ry[i];
            float& m = misfit_[cell[i]];
            m += kMemoryRate * (std::min(ex * ex + ey * ey, 4.f) - m);
        }
        return true;
    }

private:
    int step_ = 1, srcW_ = 0, srcH_ = 0, w_[kLevels]{}, h_[kLevels]{}, cur_ = 0;
    std::vector<float> pyr_[2][kLevels];
    float misfit_[kPoints]{};  // running squared residual per grid cell, luma px^2

    // Prediction between grid points (bilinear, linear past the outer ones).
    void predAt(const float* pred, float x, float y, float* o) const {
        const float gx = x * kGridX / w_[0] - 0.5f, gy = y * kGridY / h_[0] - 0.5f;
        const int ix = std::min(std::max((int)std::floor(gx), 0), kGridX - 2), iy = std::min(std::max((int)std::floor(gy), 0), kGridY - 2);
        const float fx = gx - ix, fy = gy - iy;
        const float* a = pred + 2 * (iy * kGridX + ix);
        const float* b = a + 2 * kGridX;
        for (int c = 0; c < 2; ++c)
            o[c] = (1 - fy) * ((1 - fx) * a[c] + fx * a[c + 2]) + fy * ((1 - fx) * b[c] + fx * b[c + 2]);
    }

    // Strongest corner of grid cell k in the reference frame: largest minimum
    // eigenvalue of 9x9 structure tensors on the half-size level. A fixed
    // point per cell sat on sky and pavement and starved the fit.
    bool corner(int k, float* x, float* y) const {
        const std::vector<float>& im = pyr_[cur_ ^ 1][1];
        const int w = w_[1], h = h_[1], cx = k % kGridX, cy = k / kGridX, m = kHalf / 2 + 6;
        const int x0 = std::max(cx * w / kGridX, m), x1 = std::min((cx + 1) * w / kGridX, w - m);
        const int y0 = std::max(cy * h / kGridY, m), y1 = std::min((cy + 1) * h / kGridY, h - m);
        float best = 0;
        for (int v = y0; v < y1; v += 3) for (int u = x0; u < x1; u += 3) {
            float a = 0, b = 0, d = 0;
            for (int j = -4; j <= 4; j += 2) for (int i = -4; i <= 4; i += 2) {
                const float* p = &im[(size_t)(v + j) * w + u + i];
                const float gx = p[1] - p[-1], gy = p[w] - p[-w];
                a += gx * gx; b += gx * gy; d += gy * gy;
            }
            const float e = 0.5f * (a + d - std::sqrt((a - d) * (a - d) + 4 * b * b));
            if (e > best) { best = e; *x = 2 * u + 0.5f; *y = 2 * v + 0.5f; }
        }
        return best > 0;
    }

    static void down(const std::vector<float>& a, int w, int h, std::vector<float>& o, int ow, int oh) {
        // [1 3 3 1]/8 on the even grid (centred half-size).
        std::vector<float> t((size_t)ow * h);
        for (int y = 0; y < h; ++y) {
            const float* s = &a[(size_t)y * w];
            for (int x = 0; x < ow; ++x) {
                const int c = 2 * x, m = std::max(c - 1, 0), p = std::min(c + 2, w - 1);
                t[(size_t)y * ow + x] = (s[m] + 3 * s[c] + 3 * s[std::min(c + 1, w - 1)] + s[p]) * 0.125f;
            }
        }
        for (int y = 0; y < oh; ++y) {
            const int c = 2 * y;
            const float *m = &t[(size_t)std::max(c - 1, 0) * ow], *a0 = &t[(size_t)c * ow],
                        *a1 = &t[(size_t)std::min(c + 1, h - 1) * ow], *p = &t[(size_t)std::min(c + 2, h - 1) * ow];
            for (int x = 0; x < ow; ++x) o[(size_t)y * ow + x] = (m[x] + 3 * a0[x] + 3 * a1[x] + p[x]) * 0.125f;
        }
    }

    // One bilinear (2*kHalf+1+2*pad)^2 patch centred on (x, y); false outside.
    static bool patch(const std::vector<float>& im, int w, int h, float x, float y, int half, float* o) {
        const int ix = (int)std::floor(x), iy = (int)std::floor(y);
        if (ix - half < 0 || iy - half < 0 || ix + half + 1 >= w || iy + half + 1 >= h) return false;
        const float fx = x - ix, fy = y - iy;
        const float a = (1 - fx) * (1 - fy), b = fx * (1 - fy), c = (1 - fx) * fy, d = fx * fy;
        const int n = 2 * half + 1;
        for (int r = 0; r < n; ++r) {
            const float* s = &im[(size_t)(iy - half + r) * w + ix - half];
            const float* t = s + w;
            for (int i = 0; i < n; ++i) o[r * n + i] = a * s[i] + b * s[i + 1] + c * t[i] + d * t[i + 1];
        }
        return true;
    }

    bool track(float x, float y, float* dx, float* dy, float* err) const {
        constexpr int N = 2 * kHalf + 1, NP = N + 2;
        float big[NP * NP], ref[N * N], gx[N * N], gy[N * N], cur[N * N];
        float ux = *dx, uy = *dy;
        bool any = false;
        for (int l = kLevels - 1; l >= 0; --l) {
            const float s = 1.f / (1 << l);
            // level l pixel centre: (x + .5) * s - .5
            const float lx = (x + .5f) * s - .5f, ly = (y + .5f) * s - .5f;
            if (!patch(pyr_[cur_ ^ 1][l], w_[l], h_[l], lx, ly, kHalf + 1, big)) { if (l == 0) return false; continue; }
            float mr = 0;
            for (int r = 0; r < N; ++r) for (int c = 0; c < N; ++c) {
                const float* p = &big[(r + 1) * NP + c + 1];
                const int i = r * N + c;
                ref[i] = p[0]; gx[i] = 0.5f * (p[1] - p[-1]); gy[i] = 0.5f * (p[NP] - p[-NP]);
                mr += p[0];
            }
            mr /= N * N;
            float a = 0, b = 0, d = 0, vr = 0, sgx = 0, sgy = 0;
            for (int i = 0; i < N * N; ++i) {
                ref[i] -= mr; vr += ref[i] * ref[i]; sgx += gx[i]; sgy += gy[i];
            }
            sgx /= N * N; sgy /= N * N;
            for (int i = 0; i < N * N; ++i) {
                gx[i] -= sgx; gy[i] -= sgy;
                a += gx[i] * gx[i]; b += gx[i] * gy[i]; d += gy[i] * gy[i];
            }
            const float det = a * d - b * b;
            const float mineig = 0.5f * (a + d - std::sqrt((a - d) * (a - d) + 4 * b * b));
            // Corner-ness against the patch's own noise-free contrast (codes^2 per px).
            if (mineig < 0.25f * N * N || det <= 0) { if (l == 0) return false; continue; }
            float vx = ux * s, vy = uy * s, e = 0;
            bool ok = true;
            for (int it = 0; it < 8; ++it) {
                if (!patch(pyr_[cur_][l], w_[l], h_[l], lx + vx, ly + vy, kHalf, cur)) { ok = false; break; }
                float mc = 0;
                for (float v : cur) mc += v;
                mc /= N * N;
                float bx = 0, by = 0; e = 0;
                for (int i = 0; i < N * N; ++i) {
                    const float r = ref[i] - (cur[i] - mc);
                    bx += r * gx[i]; by += r * gy[i]; e += r * r;
                }
                const float sx = (d * bx - b * by) / det, sy = (a * by - b * bx) / det;
                vx += sx; vy += sy;
                if (std::fabs(vx - ux * s) > 8 || std::fabs(vy - uy * s) > 8) { ok = false; break; }
                if (sx * sx + sy * sy < 1e-5f) break;
            }
            if (!ok) { if (l == 0) return false; continue; }
            ux = vx / s; uy = vy / s;
            any = true;
            if (l == 0) {
                if (e > 0.35f * vr) return false;     // window does not match (occlusion, blur change)
                *err = std::sqrt(e / (N * N) / std::max(mineig / (N * N), 1e-6f));  // position noise proxy
            }
        }
        *dx = ux; *dy = uy;
        return any;
    }

    // Residual flow r(p) = t + scale*p + roll*perp(p); Cauchy IRLS from the
    // best of deterministic two-point models.
    static bool fit(const float* px, const float* py, const float* rx, const float* ry, const float* q, int n, Fit* o) {
        float g[kPoints];  // point quality from its position noise
        for (int i = 0; i < n; ++i) g[i] = 1.f / (0.02f + q[i] * q[i]);
        auto cost = [&](const float* m) {
            float c = 0;
            for (int i = 0; i < n; ++i) {
                const float ex = m[0] + m[3] * px[i] - m[2] * py[i] - rx[i], ey = m[1] + m[3] * py[i] + m[2] * px[i] - ry[i];
                c += std::min(ex * ex + ey * ey, 1.0f) * g[i];
            }
            return c;
        };
        float best[4] = {0, 0, 0, 0}, bc = cost(best);
        uint32_t seed = 12345;
        auto rnd = [&] { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; };
        for (int it = 0; it < 160; ++it) {
            const int i = rnd() % n, j = rnd() % n;
            const float ax = px[j] - px[i], ay = py[j] - py[i], L = ax * ax + ay * ay;
            if (L < 60.f * 60.f) continue;
            const float bx = rx[j] - rx[i], by = ry[j] - ry[i];
            float m[4];
            m[3] = (ax * bx + ay * by) / L;
            m[2] = (ax * by - ay * bx) / L;
            if (std::fabs(m[3]) > 0.04f || std::fabs(m[2]) > 0.06f) continue;
            m[0] = rx[i] - m[3] * px[i] + m[2] * py[i];
            m[1] = ry[i] - m[3] * py[i] - m[2] * px[i];
            const float c = cost(m);
            if (c < bc) { bc = c; std::memcpy(best, m, sizeof m); }
        }
        const float c2 = 0.35f * 0.35f;
        for (int it = 0; it < 12; ++it) {
            // Unknowns t, scale, roll: normal equations with centred points (closed form).
            double sw = 0, mx = 0, my = 0, ux = 0, uy = 0;
            static thread_local float w[kPoints];
            for (int i = 0; i < n; ++i) {
                const float ex = best[0] + best[3] * px[i] - best[2] * py[i] - rx[i];
                const float ey = best[1] + best[3] * py[i] + best[2] * px[i] - ry[i];
                w[i] = g[i] / (1.f + (ex * ex + ey * ey) / c2);
                sw += w[i]; mx += w[i] * px[i]; my += w[i] * py[i]; ux += w[i] * rx[i]; uy += w[i] * ry[i];
            }
            mx /= sw; my /= sw; ux /= sw; uy /= sw;
            double S = 0, A = 0, B = 0;
            for (int i = 0; i < n; ++i) {
                const double x = px[i] - mx, y = py[i] - my, u = rx[i] - ux, v = ry[i] - uy;
                S += w[i] * (x * x + y * y); A += w[i] * (x * u + y * v); B += w[i] * (x * v - y * u);
            }
            if (S <= 0) return false;
            best[3] = (float)(A / S); best[2] = (float)(B / S);
            best[0] = (float)(ux - best[3] * mx + best[2] * my);
            best[1] = (float)(uy - best[3] * my - best[2] * mx);
        }
        int in = 0; float e2 = 0;
        for (int i = 0; i < n; ++i) {
            const float ex = best[0] + best[3] * px[i] - best[2] * py[i] - rx[i];
            const float ey = best[1] + best[3] * py[i] + best[2] * px[i] - ry[i];
            if (ex * ex + ey * ey < 1.f) { ++in; e2 += ex * ex + ey * ey; }
        }
        o->tx = best[0]; o->ty = best[1]; o->roll = best[2]; o->scale = best[3];
        o->inliers = in; o->rms = in ? std::sqrt(e2 / in) : 0;
        return in >= kMinInliers && in * 4 >= n;
    }
};

}  // namespace stabmotion

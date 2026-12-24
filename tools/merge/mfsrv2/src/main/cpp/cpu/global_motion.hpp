// SPDX-License-Identifier: Apache-2.0
// D128: camera motion of a frame from the whole picture. The fit over tile vectors (D45) needs tiles that see more than noise; in the dark nearly all
// of them match at random, near their start, and pull the fit to zero. Here RAW is summed over 4 x 4 .. 32 x 32 px (noise / 4 .. / 32) and one affine
// motion is solved on all of it: exhaustive shift on the coarsest sum, then robust Gauss-Newton steps down to 8 x 8, and to 4 x 4 where it is used.
#pragma once
#include "align.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mfsrv2::cpu {

struct GmImage { int h = 0, w = 0; std::vector<float> v; };
struct GmPyramid { GmImage l[4]; };                          // sums over 4, 8, 16, 32 raw px, divided by the count
struct GmMotion { double tx = 0, ty = 0, xx = 0, xy = 0, yx = 0, yy = 0; };   // raw px; displacement = t + M (p - centre)

inline GmPyramid gmPyramid(const uint16_t* raw, int H, int W, const float black[4]) {
    GmPyramid p;
    GmImage& a = p.l[0];
    a.h = H / 4, a.w = W / 4, a.v.resize((size_t)a.h * a.w);
    const float bl = 0.25f * (black[0] + black[1] + black[2] + black[3]);
    std::vector<uint32_t> s((size_t)a.w);
    for (int y = 0; y < a.h; ++y) {
        std::fill(s.begin(), s.end(), 0);
        for (int j = 0; j < 4; ++j) {
            const uint16_t* q = raw + (size_t)(4 * y + j) * W;
            for (int x = 0; x < a.w; ++x) s[(size_t)x] += (uint32_t)q[4 * x] + q[4 * x + 1] + q[4 * x + 2] + q[4 * x + 3];
        }
        for (int x = 0; x < a.w; ++x) a.v[(size_t)y * a.w + x] = (float)s[(size_t)x] / 16 - bl;
    }
    for (int k = 1; k < 4; ++k) {
        const GmImage& b = p.l[k - 1];
        GmImage& c = p.l[k];
        c.h = b.h / 2, c.w = b.w / 2, c.v.resize((size_t)c.h * c.w);
        for (int y = 0; y < c.h; ++y)
            for (int x = 0; x < c.w; ++x) {
                const float* q = &b.v[(size_t)(2 * y) * b.w + 2 * x];
                c.v[(size_t)y * c.w + x] = 0.25f * (q[0] + q[1] + q[b.w] + q[b.w + 1]);
            }
    }
    // 1 2 1 blur: resampling between pixels averages noise away and on pixels does not, which would favour wrong motion with half-pixel phases
    std::vector<float> r;
    for (GmImage& c : p.l) {
        r.resize((size_t)c.w);
        std::vector<float> up((size_t)c.w), cur((size_t)c.w);
        for (int y = 0; y < c.h; ++y) {
            float* q = &c.v[(size_t)y * c.w];
            const float* dn = &c.v[(size_t)std::min(y + 1, c.h - 1) * c.w];
            std::copy(q, q + c.w, cur.begin());
            if (!y) up = cur;
            for (int x = 0; x < c.w; ++x) r[(size_t)x] = 0.25f * (up[(size_t)x] + 2 * cur[(size_t)x] + dn[x]);
            for (int x = 0; x < c.w; ++x) q[x] = 0.25f * (r[(size_t)std::max(x - 1, 0)] + 2 * r[(size_t)x] + r[(size_t)std::min(x + 1, c.w - 1)]);
            up.swap(cur);
        }
    }
    return p;
}

inline void gmCubic(float f, float w[4]) {
    const float f2 = f * f, f3 = f2 * f;
    w[0] = -0.5f * f + f2 - 0.5f * f3, w[1] = 1 - 2.5f * f2 + 1.5f * f3, w[2] = 0.5f * f + 2 * f2 - 1.5f * f3, w[3] = -0.5f * f2 + 0.5f * f3;
}

// One pass over level k at motion m: robust cost per pixel (Geman-McClure at `scale`); with `N` also the Gauss-Newton system (6 x 7).
// scale <= 0: the median absolute difference is measured and returned in it.
inline double gmPass(const GmPyramid& R, const GmPyramid& F, int k, const GmMotion& m, float gain, float& scale, double (*N)[7]) {
    const GmImage &a = R.l[k], &b = F.l[k];
    const double px = 4 << k;                                // raw px per pixel
    const int step = std::max(1, (int)std::sqrt((double)a.h * a.w / 50000)), pad = 3;   // about 50,000 samples are plenty for 6 numbers
    const double cy = 0.5 * a.h, cx = 0.5 * a.w;
    if (N) for (int i = 0; i < 6; ++i) for (int j = 0; j < 7; ++j) N[i][j] = 0;
    std::vector<float> ds;
    double cost = 0;
    size_t n = 0;
    for (int turn = scale > 0 ? 1 : 0; turn < 2; ++turn) {
        const float is2 = turn ? 1 / (scale * scale) : 0;
        const int st = turn ? step : 5 * step;
        for (int y = pad; y < a.h - pad; y += st)
            for (int x = pad; x < a.w - pad; x += st) {
                const double ry = (y + 0.5 - cy) * px, rx = (x + 0.5 - cx) * px;
                const double fx = x + (m.tx + m.xx * rx + m.xy * ry) / px, fy = y + (m.ty + m.yx * rx + m.yy * ry) / px;
                const int ix = (int)std::floor(fx), iy = (int)std::floor(fy);
                if (ix < 2 || iy < 2 || ix + 3 >= b.w || iy + 3 >= b.h) continue;
                float wx[4], wy[4], s = 0;
                gmCubic((float)(fx - ix), wx), gmCubic((float)(fy - iy), wy);
                for (int j = 0; j < 4; ++j) {
                    const float* q = &b.v[(size_t)(iy + j - 1) * b.w + ix - 1];
                    s += wy[j] * (wx[0] * q[0] + wx[1] * q[1] + wx[2] * q[2] + wx[3] * q[3]);
                }
                const float* c = &a.v[(size_t)y * a.w + x];
                const float d = s * gain - c[0];
                if (!turn) { ds.push_back(std::fabs(d)); continue; }
                const float e = d * d * is2;
                cost += e / (1 + e), ++n;
                if (!N) continue;
                const float w = 1 / ((1 + e) * (1 + e)), gx = 0.5f * (c[1] - c[-1]), gy = 0.5f * (c[a.w] - c[-a.w]);
                const double J[6] = {gx, gy, gx * rx, gx * ry, gy * rx, gy * ry};
                for (int i = 0; i < 6; ++i) {
                    for (int j = i; j < 6; ++j) N[i][j] += w * J[i] * J[j];
                    N[i][6] -= w * J[i] * d;
                }
            }
        if (!turn) {
            if (ds.size() < 32) return 1;
            std::nth_element(ds.begin(), ds.begin() + (long)(ds.size() / 2), ds.end());
            scale = std::max(3 * ds[ds.size() / 2], 1e-6f);   // twice the standard deviation of clean Gaussian differences
        }
    }
    if (N) for (int i = 0; i < 6; ++i) for (int j = 0; j < i; ++j) N[i][j] = N[j][i];
    return n ? cost / (double)n : 1;
}

inline void gmStep(double (*N)[7], int dim, double px, GmMotion& m) {   // solves for the first `dim` (2 or 6) parameters
    for (int i = 0; i < dim; ++i) N[i][i] = N[i][i] * (1 + 1e-6) + 1e-12;
    for (int c = 0; c < dim; ++c)
        for (int r = 0; r < dim; ++r) {
            if (r == c) continue;
            const double q = N[r][c] / N[c][c];
            for (int j = c; j < dim; ++j) N[r][j] -= q * N[c][j];
            N[r][6] -= q * N[c][6];
        }
    double t[6] = {};
    for (int i = 0; i < dim; ++i) t[i] = N[i][6] / N[i][i] * px;
    m.tx += t[0], m.ty += t[1], m.xx += t[2], m.xy += t[3], m.yx += t[4], m.yy += t[5];
}

// The affine motion behind a grid of the tile fit (it is affine in the tile index; tile size T raw px) and back.
inline GmMotion gmFromGrid(const Grid<V2>& g, int T, int H, int W) {
    GmMotion m;
    if (g.nx < 2 || g.ny < 2) return m;
    const V2 o = g.at(0, 0), a = g.at(0, 1), b = g.at(1, 0);
    m.xx = (a.x - o.x) / T, m.yx = (a.y - o.y) / T, m.xy = (b.x - o.x) / T, m.yy = (b.y - o.y) / T;
    const double rx = 0.5 * T - 0.5 * W, ry = 0.5 * T - 0.5 * H;
    m.tx = o.x - m.xx * rx - m.xy * ry, m.ty = o.y - m.yx * rx - m.yy * ry;
    return m;
}
inline void gmToGrid(const GmMotion& m, int T, int H, int W, Grid<V2>& g) {
    for (int y = 0; y < g.ny; ++y)
        for (int x = 0; x < g.nx; ++x) {
            const double rx = (x + 0.5) * T - 0.5 * W, ry = (y + 0.5) * T - 0.5 * H;
            g.at(y, x) = {m.tx + m.xx * rx + m.xy * ry, m.ty + m.yx * rx + m.yy * ry};
        }
}

// Replaces the tile fit `g` where the motion solved on the whole picture explains it better. Returns true when it did.
inline bool globalMotion(const GmPyramid& R, const GmPyramid& F, float gain, int T, int H, int W, Grid<V2>& g, double* costs = nullptr) {
    GmMotion m;
    {                                                        // coarsest: every shift within 6 pixels = 192 raw px
        const GmImage &a = R.l[3], &b = F.l[3];
        double best = 1e30;
        for (int dy = -6; dy <= 6; ++dy)
            for (int dx = -6; dx <= 6; ++dx) {
                double s = 0;
                size_t n = 0;
                for (int y = std::max(0, -dy); y < std::min(a.h, b.h - dy); ++y) {
                    const float *p = &a.v[(size_t)y * a.w], *q = &b.v[(size_t)(y + dy) * b.w + dx];
                    float t = 0;
                    for (int x = std::max(0, -dx); x < std::min(a.w, b.w - dx); ++x) t += std::sqrt(std::fabs(q[x] * gain - p[x])), ++n;   // root: lamps do not rule
                    s += t;
                }
                if (n && s / (double)n < best) best = s / (double)n, m.tx = 32.0 * dx, m.ty = 32.0 * dy;
            }
    }
    double N[6][7];
    for (int k = 3; k >= 1; --k)
        for (int it = 0; it < (k == 1 ? 3 : 5); ++it) {
            float scale = 0;
            gmPass(R, F, k, m, gain, scale, N), gmStep(N, k == 1 && it ? 6 : 2, 4 << k, m);
        }
    const GmMotion t = gmFromGrid(g, T, H, W);
    float scale = 0;
    double c0 = gmPass(R, F, 1, m, gain, scale, nullptr), c1 = gmPass(R, F, 1, t, gain, scale, nullptr);
    if (costs) costs[0] = c0, costs[1] = c1;
    if (!(c0 < c1)) return false;
    for (int it = 0; it < 3; ++it) scale = 0, gmPass(R, F, 0, m, gain, scale, N), gmStep(N, 6, 4, m);
    scale = 0;
    c0 = gmPass(R, F, 0, m, gain, scale, nullptr), c1 = gmPass(R, F, 0, t, gain, scale, nullptr);
    if (costs) costs[0] = c0, costs[1] = c1;
    if (!(c0 < c1)) return false;
    gmToGrid(m, T, H, W, g);
    return true;
}

}  // namespace mfsrv2::cpu

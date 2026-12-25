// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "pano.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define PANO_NEON 1
#endif

namespace pano {

// ---------------------------------------------------------------- basics

float halfToFloat(uint16_t h) {
#ifdef PANO_NEON
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0);
#else
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? 65504.f : std::ldexp((float)(m + 1024), (int)e - 25);
    return s ? -v : v;
#endif
}

uint16_t floatToHalf(float f) {
#ifdef PANO_NEON
    return vget_lane_u16(vreinterpret_u16_f16(vcvt_f16_f32(vdupq_n_f32(f))), 0);
#else
    const uint16_t s = f < 0 ? 0x8000 : 0;
    f = std::fabs(f);
    if (!(f < 65504.f)) return s | 0x7bff;
    if (f < 6.103515625e-05f) return s | (uint16_t)std::lround(std::ldexp(f, 24));
    int e; const float m = std::frexp(f, &e);
    int q = (int)std::lround(std::ldexp(m, 11));
    if (q == 2048) { q = 1024; e++; }
    return s | (uint16_t)(((e + 14) << 10) + (q - 1024));
#endif
}

void parallelFor(int n, int threads, const std::function<void(int)>& body) {
    if (n <= 0) return;
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min(threads, n);
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next++) < n;) body(i); };
    std::vector<std::thread> pool;
    for (int t = 1; t < threads; t++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

static Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) r[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return r;
}
static Vec3 mul(const Mat3& a, const Vec3& v) {
    return {a[0] * v[0] + a[1] * v[1] + a[2] * v[2], a[3] * v[0] + a[4] * v[1] + a[5] * v[2], a[6] * v[0] + a[7] * v[1] + a[8] * v[2]};
}
static Vec3 mulT(const Mat3& a, const Vec3& v) {
    return {a[0] * v[0] + a[3] * v[1] + a[6] * v[2], a[1] * v[0] + a[4] * v[1] + a[7] * v[2], a[2] * v[0] + a[5] * v[1] + a[8] * v[2]};
}
static double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static Vec3 cross(const Vec3& a, const Vec3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
static double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
static Vec3 scaled(const Vec3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
static Vec3 unit(const Vec3& a) { return scaled(a, 1 / std::max(1e-12, norm(a))); }
static Vec3 reject(const Vec3& a, const Vec3& n) { const double d = dot(a, n); return {a[0] - d * n[0], a[1] - d * n[1], a[2] - d * n[2]}; }

static Mat3 expSO3(const Vec3& w) {
    const double t = norm(w);
    if (t < 1e-12) return {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const Vec3 a = scaled(w, 1 / t);
    const double c = std::cos(t), s = std::sin(t), k = 1 - c;
    return {c + a[0] * a[0] * k, a[0] * a[1] * k - a[2] * s, a[0] * a[2] * k + a[1] * s,
            a[1] * a[0] * k + a[2] * s, c + a[1] * a[1] * k, a[1] * a[2] * k - a[0] * s,
            a[2] * a[0] * k - a[1] * s, a[2] * a[1] * k + a[0] * s, c + a[2] * a[2] * k};
}

template <class T> static T medianOf(std::vector<T> v) {
    if (v.empty()) return T(0);
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
}

struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    Plane() = default;
    Plane(int w_, int h_, float f = 0) : w(w_), h(h_), v((size_t)w_ * h_, f) {}
    float& at(int x, int y) { return v[(size_t)y * w + x]; }
    float at(int x, int y) const { return v[(size_t)y * w + x]; }
    bool sample(double x, double y, float& out) const {
        if (!(x >= 0 && y >= 0 && x <= w - 1.001 && y <= h - 1.001)) return false;
        const int xi = (int)x, yi = (int)y;
        const float fx = (float)(x - xi), fy = (float)(y - yi);
        const float* p = &v[(size_t)yi * w + xi];
        out = (p[0] * (1 - fx) + p[1] * fx) * (1 - fy) + (p[w] * (1 - fx) + p[w + 1] * fx) * fy;
        return true;
    }
};

static Plane half(const Plane& a) {
    Plane r(a.w / 2, a.h / 2);
    for (int y = 0; y < r.h; y++) for (int x = 0; x < r.w; x++)
        r.at(x, y) = .25f * (a.at(2 * x, 2 * y) + a.at(2 * x + 1, 2 * y) + a.at(2 * x, 2 * y + 1) + a.at(2 * x + 1, 2 * y + 1));
    return r;
}

static Plane blur(const Plane& a, int radius) {           // box, edges renormalised
    Plane t(a.w, a.h), r(a.w, a.h);
    for (int y = 0; y < a.h; y++) for (int x = 0; x < a.w; x++) {
        float s = 0; int n = 0;
        for (int k = std::max(0, x - radius); k <= std::min(a.w - 1, x + radius); k++, n++) s += a.at(k, y);
        t.at(x, y) = s / n;
    }
    for (int y = 0; y < a.h; y++) for (int x = 0; x < a.w; x++) {
        float s = 0; int n = 0;
        for (int k = std::max(0, y - radius); k <= std::min(a.h - 1, y + radius); k++, n++) s += t.at(x, k);
        r.at(x, y) = s / n;
    }
    return r;
}

// ---------------------------------------------------------------- camera model

struct Lens {
    double f, k1 = 0, k2 = 0, cx, cy;
    bool project(const Vec3& c, double sx, double sy, double& x, double& y) const {
        if (c[2] < 0.15 * norm(c)) return false;
        const double a = c[0] / c[2], b = c[1] / c[2], r2 = a * a + b * b, d = 1 + r2 * (k1 + r2 * k2);
        x = cx + sx + f * a * d; y = cy + sy + f * b * d;
        return true;
    }
    Vec3 ray(double x, double y, double sx, double sy) const {
        const double px = (x - cx - sx) / f, py = (y - cy - sy) / f;
        double a = px, b = py;
        for (int i = 0; i < 6; i++) { const double r2 = a * a + b * b, d = 1 + r2 * (k1 + r2 * k2); a = px / d; b = py / d; }
        return {a, b, 1};
    }
};

struct Match { int i, j; double xi, yi, xj, yj; double weight = 1, trust = 1; double nx = 0, ny = 0; };   // n: an edge, only the distance along n counts

constexpr int Q = 4;             // matching runs at 1/4 size
constexpr int CELL = 8;          // seam / gain maps run at 1/8 canvas size
constexpr int D = 4;             // dense overlap alignment: canvas pixels per cell

struct Stitcher::Impl {
    std::vector<Frame> frames;
    Options o;
    Report rep;
    std::string err;
    int n = 0;
    double unit1 = 1;                         // pixel limits below are for a 1632 px wide frame
    int NODE = 128;                           // local correction grid, sensor pixels
    Lens lens{};
    std::vector<Mat3> R;
    std::vector<std::array<double, 2>> shift;
    std::vector<Vec3> gain;                   // per frame and colour, log
    std::vector<Plane> luma;                  // 1/4 size, square-root coded
    std::vector<Match> matches;
    int gw = 0, gh = 0;
    std::vector<std::vector<float>> flow;     // per frame: gw * gh * 2, sensor pixels

    // canvas
    Vec3 e1{}, e2{}, e3{};
    std::vector<int> order;                   // frames along the sweep
    std::vector<double> centre;               // sweep angle per frame, unwrapped
    enum class Look { FLAT, WIDE, CYLINDER } look = Look::FLAT;
    double scale = 0;                         // canvas pixels per unit
    double u0 = 0, v0 = 0;
    int cw = 0, ch = 0;                       // sweep x cross, uncropped canvas pixels
    int mw = 0, mh = 0;                       // maps
    std::vector<std::vector<float>> seam;     // per neighbour pair (order k, k+1): column per map row
    std::vector<std::vector<float>> seamGain; // log ratio (left / right) per map row, R G B in turn
    std::vector<float> reach;                 // how far each seam's gain fades, map columns
    int cropX = 0, cropY = 0;                 // upright

    /** Dense alignment of one overlap: the point at p in the middle geometry is at p - F/2 in the left frame, p + F/2 in the right. */
    struct Dense { double lo = 0, hi = 0; int x0 = 0; Plane fx, fy; };   // blend range and first cell, canvas pixels; F in canvas pixels
    std::vector<Dense> dense;                 // per neighbour pair
    std::vector<int> rank;                    // frame -> place in order

    // ------------------------------------------------------------ input

    void buildLuma() {
        luma.resize(n);
        parallelFor(n, o.threads, [&](int f) {
            Plane p(o.width / Q, o.height / Q);
            for (int y = 0; y < p.h; y++) for (int x = 0; x < p.w; x++) {
                float s = 0;
                for (int dy = 0; dy < Q; dy++) {
                    const uint16_t* row = frames[f].rgba + ((size_t)(y * Q + dy) * o.width + x * Q) * 4;
                    for (int dx = 0; dx < Q; dx++, row += 4) s += halfToFloat(row[0]) + 2 * halfToFloat(row[1]) + halfToFloat(row[2]);
                }
                p.at(x, y) = std::sqrt(std::min(1.f, std::max(0.f, s / (4 * Q * Q))) + 1e-4f);
            }
            luma[f] = std::move(p);
        });
    }

    // full-size pixel centre <-> level pixel centre
    static double down(double x, double s) { return (x + .5) / s - .5; }
    static double up(double x, double s) { return (x + .5) * s - .5; }

    bool map(int i, int j, double x, double y, double& xj, double& yj) const {
        const Vec3 w = mul(R[i], lens.ray(x, y, shift[i][0], shift[i][1]));
        return lens.project(mulT(R[j], w), shift[j][0], shift[j][1], xj, yj);
    }

    // ------------------------------------------------------------ rough rotation (gyro drift, start delay)

    /** Correction of frame b's rotation against frame a from one pyramid level; returns the best score. */
    double searchRotation(const Plane& A, const Plane& B, double s, const Mat3& Ra, Mat3& Rb, double reachDeg, double stepDeg,
                          bool roll, double prior) const {
        struct P { Vec3 w; float v; };
        std::vector<P> pts;
        const int stride = std::max(1, (int)std::sqrt(A.w * A.h / 9000.0));
        const int m = 3;
        for (int y = m; y < A.h - m; y += stride) for (int x = m; x < A.w - m; x += stride)
            pts.push_back({mul(Ra, lens.ray(up(x, s), up(y, s), 0, 0)), A.at(x, y)});
        const int steps = (int)std::ceil(reachDeg / stepDeg), rolls = roll ? 3 : 0;
        const int side = 2 * steps + 1, total = side * side * (2 * rolls + 1);
        std::vector<double> score(total, -2);
        const Mat3 base = Rb;
        auto candidate = [&](int c) {
            const int r = c / (side * side) - rolls, a = (c / side) % side - steps, b = c % side - steps;
            const double d = M_PI / 180;
            return mul(base, expSO3({a * stepDeg * d, b * stepDeg * d, r * stepDeg * d}));
        };
        parallelFor(total, o.threads, [&](int c) {
            const Mat3 Rc = candidate(c);
            double sa = 0, sb = 0, saa = 0, sbb = 0, sab = 0; int k = 0;
            for (const P& p : pts) {
                double x, y; float v;
                if (!lens.project(mulT(Rc, p.w), 0, 0, x, y) || !B.sample(down(x, s), down(y, s), v)) continue;
                sa += p.v; sb += v; saa += p.v * p.v; sbb += v * v; sab += p.v * v; k++;
            }
            if (k < (int)pts.size() / 20 || k < 60) return;
            const double va = saa - sa * sa / k, vb = sbb - sb * sb / k;
            if (va < 1e-9 || vb < 1e-9) return;
            const int a = (c / side) % side - steps, b = c % side - steps;
            // A small pull to the gyro settles repeated texture.
            score[c] = (sab - sa * sb / k) / std::sqrt(va * vb) - prior * (a * a + b * b) * stepDeg * stepDeg;
        });
        const int best = (int)(std::max_element(score.begin(), score.end()) - score.begin());
        if (score[best] > -2) Rb = candidate(best);
        return score[best];
    }

    static constexpr double GYRO_PULL = 0.02, SURE = 0.5;   // correlation lost per squared degree; least correlation to overrule the gyro

    void roughAlign() {
        std::vector<Plane> l8(n), l16(n);
        parallelFor(n, o.threads, [&](int i) {
            const Plane h8 = half(luma[i]), h16 = half(h8);
            const Plane b8 = blur(h8, 6), b16 = blur(h16, 6);
            l8[i] = h8; l16[i] = h16;
            for (size_t k = 0; k < h8.v.size(); k++) l8[i].v[k] -= b8.v[k];
            for (size_t k = 0; k < h16.v.size(); k++) l16[i].v[k] -= b16.v[k];
        });
        const double px16 = 16 / lens.f * 180 / M_PI;
        for (int i = 1; i < n; i++) {
            // carry the previous corrections along, then correct this step
            const Mat3 rel = mul(transposed(frames[i - 1].toWorld), frames[i].toWorld);
            const Mat3 guess = mul(R[i - 1], rel);
            Mat3 r = guess;
            const double s1 = searchRotation(l16[i - 1], l16[i], 16, R[i - 1], r, 6, px16, false, GYRO_PULL);
            const double s2 = searchRotation(l8[i - 1], l8[i], 8, R[i - 1], r, px16 * 1.5, px16 / 2, true, GYRO_PULL);
            // Waves, clouds and leaves move between shots and still correlate a little; the gyro is within half a degree.
            R[i] = s1 > SURE && s2 > SURE ? r : guess;
        }
    }

    static Mat3 transposed(const Mat3& a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }

    // ------------------------------------------------------------ matches

    void matchPair(int i, int j, int radius, std::vector<Match>& out) const {
        const Plane &A = luma[i], &B = luma[j];
        constexpr int P = 6, SIDE = 2 * P + 1, COUNT = SIDE * SIDE, GRID = 16;
        const int cols = A.w / GRID, rows = A.h / GRID;
        std::vector<Match> found((size_t)cols * rows);
        std::vector<uint8_t> ok(found.size(), 0);
        parallelFor(rows, o.threads, [&](int gy) {
            for (int gx = 0; gx < cols; gx++) {
                // strongest corner of the cell
                int bx = -1, by = -1; float best = 0;
                for (int y = gy * GRID; y < (gy + 1) * GRID; y += 2) for (int x = gx * GRID; x < (gx + 1) * GRID; x += 2) {
                    if (x < P + 2 || y < P + 2 || x >= A.w - P - 2 || y >= A.h - P - 2) continue;
                    float xx = 0, yy = 0, xy = 0;
                    for (int dy = -3; dy <= 3; dy++) for (int dx = -3; dx <= 3; dx++) {
                        const float ix = A.at(x + dx + 1, y + dy) - A.at(x + dx - 1, y + dy), iy = A.at(x + dx, y + dy + 1) - A.at(x + dx, y + dy - 1);
                        xx += ix * ix; yy += iy * iy; xy += ix * iy;
                    }
                    const float e = .5f * (xx + yy - std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy));
                    if (e > best) { best = e; bx = x; by = y; }
                }
                if (bx < 0 || best < 1e-3f) continue;
                double px[COUNT], py[COUNT]; float a[COUNT]; double sa = 0, saa = 0; bool in = true;
                for (int k = 0; k < COUNT && in; k++) {
                    const int x = bx + k % SIDE - P, y = by + k / SIDE - P;
                    double X, Y;
                    in = map(i, j, up(x, Q), up(y, Q), X, Y);
                    px[k] = down(X, Q); py[k] = down(Y, Q);
                    a[k] = A.at(x, y); sa += a[k]; saa += a[k] * a[k];
                }
                if (!in) continue;
                const double va = saa - sa * sa / COUNT;
                const int side = 2 * radius + 1;
                std::vector<float> z(side * side, -1);
                auto zncc = [&](double dx, double dy) {
                    double sb = 0, sbb = 0, sab = 0;
                    for (int k = 0; k < COUNT; k++) {
                        float b;
                        if (!B.sample(px[k] + dx, py[k] + dy, b)) return -1.0;
                        sb += b; sbb += b * b; sab += a[k] * b;
                    }
                    const double vb = sbb - sb * sb / COUNT;
                    return vb < 1e-7 ? -1.0 : (sab - sa * sb / COUNT) / std::sqrt(va * vb);
                };
                int bi = 0;
                const int stride = radius > 12 ? 2 : 1;                    // wide search: every second place, then around the best
                auto test = [&](int c) { if (z[c] == -1) z[c] = (float)zncc(c % side - radius, c / side - radius); if (z[c] > z[bi]) bi = c; };
                for (int y = 0; y < side; y += stride) for (int x = 0; x < side; x += stride) test(y * side + x);
                if (stride > 1) {
                    const int cx = bi % side, cy = bi / side;
                    for (int y = std::max(0, cy - 1); y <= std::min(side - 1, cy + 1); y++) for (int x = std::max(0, cx - 1); x <= std::min(side - 1, cx + 1); x++) test(y * side + x);
                }
                const int dx0 = bi % side - radius, dy0 = bi / side - radius;
                if (z[bi] < 0.8f || std::abs(dx0) == radius || std::abs(dy0) == radius) continue;
                float second = -1;
                for (int c = 0; c < side * side; c++)
                    if (std::abs(c % side - radius - dx0) > 2 || std::abs(c / side - radius - dy0) > 2) second = std::max(second, z[c]);
                if (second > 0.5f * (1 + z[bi]) - 0.02f) continue;       // looks the same elsewhere
                // sub-pixel: Gauss-Newton on gain / offset normalised patches
                double dx = dx0, dy = dy0; bool good = true;
                for (int it = 0; it < 12 && good; it++) {
                    float b[COUNT], gx_[COUNT], gy_[COUNT]; double sb = 0, sbb = 0;
                    for (int k = 0; k < COUNT && good; k++) {
                        float l = 0, r = 0, t = 0, d = 0;
                        good = B.sample(px[k] + dx, py[k] + dy, b[k]) && B.sample(px[k] + dx - .5, py[k] + dy, l) && B.sample(px[k] + dx + .5, py[k] + dy, r) &&
                               B.sample(px[k] + dx, py[k] + dy - .5, t) && B.sample(px[k] + dx, py[k] + dy + .5, d);
                        gx_[k] = r - l; gy_[k] = d - t; sb += b[k]; sbb += b[k] * b[k];
                    }
                    if (!good) break;
                    const double g = std::sqrt(std::max(1e-12, sbb - sb * sb / COUNT) / va);
                    double h11 = 1e-9, h12 = 0, h22 = 1e-9, r1 = 0, r2 = 0;
                    for (int k = 0; k < COUNT; k++) {
                        const double e = (a[k] - sa / COUNT) * g - (b[k] - sb / COUNT);
                        h11 += gx_[k] * gx_[k]; h12 += gx_[k] * gy_[k]; h22 += gy_[k] * gy_[k]; r1 += gx_[k] * e; r2 += gy_[k] * e;
                    }
                    const double det = h11 * h22 - h12 * h12;
                    if (det < 1e-14) { good = false; break; }
                    const double sx = (h22 * r1 - h12 * r2) / det, sy = (h11 * r2 - h12 * r1) / det;
                    dx += sx; dy += sy;
                    if (std::hypot(dx - dx0, dy - dy0) > 1.5) good = false;
                    if (std::hypot(sx, sy) < 0.003) break;
                }
                if (!good) continue;
                double X, Y;
                if (!map(i, j, up(bx, Q), up(by, Q), X, Y)) continue;
                Match m{i, j, up(bx, Q), up(by, Q), X + dx * Q, Y + dy * Q};
                found[gy * cols + gx] = m; ok[gy * cols + gx] = 1;
            }
        });
        for (size_t k = 0; k < found.size(); k++) if (ok[k]) out.push_back(found[k]);
    }

    /** Long straight edges (horizon, roof): no point to lock on to, but their distance across is exact. */
    void matchEdges(int i, int j, int radius, std::vector<Match>& out) const {
        const Plane &A = luma[i], &B = luma[j];
        constexpr int ALONG = 10, ACROSS = 6, GRID = 16, COUNT = (2 * ALONG + 1) * (2 * ACROSS + 1);
        const int cols = A.w / GRID, rows = A.h / GRID;
        std::vector<Match> found((size_t)cols * rows);
        std::vector<uint8_t> ok(found.size(), 0);
        parallelFor(rows, o.threads, [&](int gy) {
            for (int gx = 0; gx < cols; gx++) {
                int bx = -1, by = -1; float best = 0;
                for (int y = gy * GRID; y < (gy + 1) * GRID; y++) for (int x = gx * GRID; x < (gx + 1) * GRID; x++) {
                    if (x < 14 || y < 14 || x >= A.w - 14 || y >= A.h - 14) continue;
                    const float ix = A.at(x + 1, y) - A.at(x - 1, y), iy = A.at(x, y + 1) - A.at(x, y - 1), e = ix * ix + iy * iy;
                    if (e > best) { best = e; bx = x; by = y; }
                }
                if (best < 1e-3f) continue;
                double xx = 0, yy = 0, xy = 0;
                for (int dy = -6; dy <= 6; dy++) for (int dx = -6; dx <= 6; dx++) {
                    const double ix = A.at(bx + dx + 1, by + dy) - A.at(bx + dx - 1, by + dy), iy = A.at(bx + dx, by + dy + 1) - A.at(bx + dx, by + dy - 1);
                    xx += ix * ix; yy += iy * iy; xy += ix * iy;
                }
                const double root = std::sqrt((xx - yy) * (xx - yy) + 4 * xy * xy), big = .5 * (xx + yy + root), small = .5 * (xx + yy - root);
                if (small > 0.1 * big) continue;                              // texture, not one clean edge
                const double angle = .5 * std::atan2(2 * xy, xx - yy), nx = std::cos(angle), ny = std::sin(angle);
                double X0, Y0, X1, Y1;
                if (!map(i, j, up(bx, Q), up(by, Q), X0, Y0) || !map(i, j, up(bx - 8 * ny, Q), up(by + 8 * nx, Q), X1, Y1)) continue;
                const double len = std::hypot(X1 - X0, Y1 - Y0);              // the same edge as frame j sees it
                double mx = (Y1 - Y0) / len, my = -(X1 - X0) / len;
                if (len < 8) continue;
                float a[COUNT]; double px[COUNT], py[COUNT], sa = 0, saa = 0; bool in = true; int k = 0;
                for (int t = -ALONG; t <= ALONG && in; t++) for (int q = -ACROSS; q <= ACROSS && in; q++, k++) {
                    const double x = bx - t * ny + q * nx, y = by + t * nx + q * ny; double X, Y;
                    in = A.sample(x, y, a[k]) && map(i, j, up(x, Q), up(y, Q), X, Y);
                    if (!in) break;
                    px[k] = down(X, Q); py[k] = down(Y, Q); sa += a[k]; saa += a[k] * a[k];
                }
                if (!in) continue;
                const double va = saa - sa * sa / COUNT;
                auto zncc = [&](double d) {
                    double sb = 0, sbb = 0, sab = 0;
                    for (int c = 0; c < COUNT; c++) { float b; if (!B.sample(px[c] + d * mx, py[c] + d * my, b)) return -1.0; sb += b; sbb += b * b; sab += a[c] * b; }
                    const double vb = sbb - sb * sb / COUNT;
                    return vb < 1e-7 ? -1.0 : (sab - sa * sb / COUNT) / std::sqrt(va * vb);
                };
                std::vector<double> z(4 * radius + 1);
                for (int c = 0; c <= 4 * radius; c++) z[c] = zncc((c - 2 * radius) * .5);
                const int top = (int)(std::max_element(z.begin(), z.end()) - z.begin());
                if (z[top] < 0.93 || top == 0 || top == 4 * radius) continue;
                double second = -1; for (int c = 0; c <= 4 * radius; c++) if (std::abs(c - top) > 5) second = std::max(second, z[c]);
                if (second > 0.8) continue;
                const double curve = z[top - 1] - 2 * z[top] + z[top + 1];
                const double d = (top - 2 * radius + (curve < -1e-9 ? .5 * (z[top - 1] - z[top + 1]) / curve : 0)) * .5;
                Match m{i, j, up(bx, Q), up(by, Q), X0 + d * mx * Q, Y0 + d * my * Q};
                m.nx = mx; m.ny = my;
                found[(size_t)gy * cols + gx] = m; ok[(size_t)gy * cols + gx] = 1;
            }
        });
        for (size_t k = 0; k < found.size(); k++) if (ok[k]) out.push_back(found[k]);
    }

    /** Drops matches that disagree with their neighbours; keeps smooth parallax. */
    void keepConsistent(std::vector<Match>& m, const std::function<void(const Match&, double&, double&)>& residual) const {
        const size_t c = m.size();
        std::vector<std::array<double, 2>> r(c);
        for (size_t k = 0; k < c; k++) residual(m[k], r[k][0], r[k][1]);
        std::vector<Match> out;
        for (size_t k = 0; k < c; k++) {
            std::vector<std::pair<double, size_t>> near;
            for (size_t q = 0; q < c; q++) if (q != k) near.push_back({std::hypot(m[q].xi - m[k].xi, m[q].yi - m[k].yi), q});
            const size_t take = std::min<size_t>(8, near.size());
            if (take < 4) continue;
            std::partial_sort(near.begin(), near.begin() + take, near.end());
            std::vector<double> x, y;
            for (size_t q = 0; q < take; q++) { x.push_back(r[near[q].second][0]); y.push_back(r[near[q].second][1]); }
            if (std::hypot(r[k][0] - medianOf(x), r[k][1] - medianOf(y)) < 6 * unit1) out.push_back(m[k]);
        }
        m.swap(out);
    }

    // ------------------------------------------------------------ bundle adjustment

    void residual(const Match& m, double& rx, double& ry) const {
        double x, y;
        if (!map(m.i, m.j, m.xi, m.yi, x, y)) { rx = ry = 1e3; return; }
        rx = x - m.xj; ry = y - m.yj;
        if (m.nx != 0 || m.ny != 0) { rx = rx * m.nx + ry * m.ny; ry = 0; }
    }

    static constexpr double GYRO_FLOOR = 0.0035, GYRO_SCALE = 0.01;   // radians, share of the turn

    /** Turn from shot i to i + 1 against the gyro's, in sigmas. The gyro knows the angle to about 1 %; without it,
        near objects (parallax) can trade a wrong focal length for a wrong turn. */
    Vec3 gyroError(int i) const {
        const Mat3 want = mul(transposed(frames[i].toWorld), frames[i + 1].toWorld), have = mul(transposed(R[i]), R[i + 1]);
        const Mat3 d = mul(transposed(want), have);
        const double turn = std::acos(std::min(1.0, std::max(-1.0, (want[0] + want[4] + want[8] - 1) / 2)));
        const double sigma = (GYRO_FLOOR + GYRO_SCALE * turn) / unit1;
        const double half = std::acos(std::min(1.0, std::max(-1.0, (d[0] + d[4] + d[8] - 1) / 2)));
        const double k = (half < 1e-6 ? 0.5 : half / (2 * std::sin(half))) / sigma;
        return {(d[7] - d[5]) * k, (d[2] - d[6]) * k, (d[3] - d[1]) * k};
    }

    double levelPull = 1;                     // near 0 when every pair has plenty of points: they beat an accelerometer by far
    static constexpr double LEVEL_SIGMA = 0.006;                      // radians; a hand-held phone at rest

    /** Gravity of shot i against shot 0's, in sigmas. Unlike the gyro it does not drift along the sweep. */
    Vec3 levelError(int i) const {
        if (norm(frames[i].up) < 0.5 || norm(frames[0].up) < 0.5) return {0, 0, 0};
        return scaled(cross(mul(R[i], frames[i].up), mul(R[0], frames[0].up)), levelPull * unit1 / LEVEL_SIGMA);
    }

    void adjust(double lossPx) {
        const int P = 3 * n + 3 + 2 * n;          // rotations, focal + k1 + k2, optical-centre shifts
        const int L = 3 * n, S = 3 * n + 3;
        const double focal0 = o.focalPx;
        // Residuals are in pixels: the priors must weigh the same against them at every frame size.
        const double priorShift = 6 * unit1, priorFocal = 0.015 / unit1, priorK = 0.02 / unit1;
        auto energy = [&] {
            double e = 0;
            for (const Match& m : matches) { double x, y; residual(m, x, y); e += m.weight * lossPx * lossPx * std::log1p((x * x + y * y) / (lossPx * lossPx)); }
            const double df = std::log(lens.f / focal0) / priorFocal;
            e += df * df + (lens.k1 * lens.k1 + lens.k2 * lens.k2) / (priorK * priorK);
            for (auto& s : shift) e += (s[0] * s[0] + s[1] * s[1]) / (priorShift * priorShift) * unit1 * unit1;
            for (int i = 0; i + 1 < n; i++) { const Vec3 q = gyroError(i); e += q[0] * q[0] + q[1] * q[1] + q[2] * q[2]; }
            for (int i = 1; i < n; i++) { const Vec3 q = levelError(i); e += dot(q, q); }
            return e;
        };
        auto step = [&](int p, double d) {
            if (p < L) { Vec3 w{0, 0, 0}; w[p % 3] = d; R[p / 3] = mul(R[p / 3], expSO3(w)); }
            else if (p == L) lens.f *= std::exp(d);
            else if (p == L + 1) lens.k1 += d;
            else if (p == L + 2) lens.k2 += d;
            else shift[(p - S) / 2][(p - S) % 2] += d;
        };
        double mu = 1e-3, e0 = energy();
        for (int it = 0; it < 40; it++) {
            std::vector<double> H((size_t)P * P, 0), g(P, 0);
            const Impl& self = *this;
            for (const Match& m : matches) {
                double x, y; self.residual(m, x, y);
                const double w = m.weight / (1 + (x * x + y * y) / (lossPx * lossPx));
                const int ids[13] = {3 * m.i, 3 * m.i + 1, 3 * m.i + 2, 3 * m.j, 3 * m.j + 1, 3 * m.j + 2, L, L + 1, L + 2, S + 2 * m.i, S + 2 * m.i + 1, S + 2 * m.j, S + 2 * m.j + 1};
                double J[13][2];
                for (int k = 0; k < 13; k++) {
                    const double h = ids[k] >= S ? 1e-2 : 1e-5;
                    const Mat3 ri = R[m.i], rj = R[m.j]; const Lens l = lens; const auto si = shift[m.i], sj = shift[m.j];
                    double xp, yp; step(ids[k], h); residual(m, xp, yp);
                    R[m.i] = ri; R[m.j] = rj; lens = l; shift[m.i] = si; shift[m.j] = sj;
                    J[k][0] = (xp - x) / h; J[k][1] = (yp - y) / h;
                }
                for (int a = 0; a < 13; a++) {
                    g[ids[a]] -= w * (J[a][0] * x + J[a][1] * y);
                    for (int b = 0; b < 13; b++) H[(size_t)ids[a] * P + ids[b]] += w * (J[a][0] * J[b][0] + J[a][1] * J[b][1]);
                }
            }
            auto prior = [&](int p, double value, double sigma) { H[(size_t)p * P + p] += 1 / (sigma * sigma); g[p] -= value / (sigma * sigma); };
            prior(L, std::log(lens.f / focal0), priorFocal); prior(L + 1, lens.k1, priorK); prior(L + 2, lens.k2, priorK);
            for (int i = 0; i < n; i++) { prior(S + 2 * i, shift[i][0], priorShift / unit1); prior(S + 2 * i + 1, shift[i][1], priorShift / unit1); }
            for (int i = 0; i + 1 < n; i++) {
                const Vec3 q = gyroError(i);
                double J[6][3];
                for (int k = 0; k < 6; k++) {
                    const Mat3 keep = R[i + k / 3];
                    step(3 * i + k, 1e-6);
                    const Vec3 v = gyroError(i);
                    R[i + k / 3] = keep;
                    for (int c = 0; c < 3; c++) J[k][c] = (v[c] - q[c]) / 1e-6;
                }
                for (int a = 0; a < 6; a++) for (int c = 0; c < 3; c++) {
                    g[3 * i + a] -= J[a][c] * q[c];
                    for (int b = 0; b < 6; b++) H[(size_t)(3 * i + a) * P + 3 * i + b] += J[a][c] * J[b][c];
                }
            }
            for (int i = 1; i < n; i++) {
                const Vec3 q = levelError(i);
                double J[3][3];
                for (int k = 0; k < 3; k++) {
                    const Mat3 keep = R[i];
                    step(3 * i + k, 1e-6);
                    const Vec3 v = levelError(i);
                    R[i] = keep;
                    for (int c = 0; c < 3; c++) J[k][c] = (v[c] - q[c]) / 1e-6;
                }
                for (int a = 0; a < 3; a++) for (int c = 0; c < 3; c++) {
                    g[3 * i + a] -= J[a][c] * q[c];
                    for (int b = 0; b < 3; b++) H[(size_t)(3 * i + a) * P + 3 * i + b] += J[a][c] * J[b][c];
                }
            }
            for (int p = 0; p < 3; p++) H[(size_t)p * P + p] += 1e12;               // frame 0 is the world
            // frames without matches keep their gyro rotation
            for (int p = 3; p < L; p++) H[(size_t)p * P + p] += 1;
            bool improved = false;
            for (int attempt = 0; attempt < 6 && !improved; attempt++) {
                std::vector<double> A = H, d = g;
                for (int p = 0; p < P; p++) A[(size_t)p * P + p] *= 1 + mu;
                if (!solveSpd(A, d, P)) { mu *= 10; continue; }
                const auto R0 = R; const Lens l0 = lens; const auto s0 = shift;
                for (int p = 0; p < P; p++) step(p, d[p]);
                const double e1_ = energy();
                if (e1_ < e0) { improved = e0 - e1_ > 1e-7 * e0; e0 = e1_; mu = std::max(1e-9, mu / 5); if (!improved) return; }
                else { R = R0; lens = l0; shift = s0; mu *= 10; }
            }
            if (!improved) return;
        }
    }

    static bool solveSpd(std::vector<double>& A, std::vector<double>& b, int P) {      // Cholesky, in place
        for (int i = 0; i < P; i++) {
            for (int j = 0; j <= i; j++) {
                double s = A[(size_t)i * P + j];
                for (int k = 0; k < j; k++) s -= A[(size_t)i * P + k] * A[(size_t)j * P + k];
                if (i == j) { if (!(s > 0)) return false; A[(size_t)i * P + i] = std::sqrt(s); }
                else A[(size_t)i * P + j] = s / A[(size_t)j * P + j];
            }
        }
        for (int i = 0; i < P; i++) { for (int k = 0; k < i; k++) b[i] -= A[(size_t)i * P + k] * b[k]; b[i] /= A[(size_t)i * P + i]; }
        for (int i = P - 1; i >= 0; i--) { for (int k = i + 1; k < P; k++) b[i] -= A[(size_t)k * P + i] * b[k]; b[i] /= A[(size_t)i * P + i]; }
        return true;
    }

    // ------------------------------------------------------------ local correction (parallax), overlap only

    std::array<float, 2> flowAt(int f, double x, double y) const {
        const std::vector<float>& d = flow[f];
        double gx = std::min(std::max(x / NODE, 0.0), gw - 1.001), gy = std::min(std::max(y / NODE, 0.0), gh - 1.001);
        const int xi = (int)gx, yi = (int)gy; const float fx = (float)(gx - xi), fy = (float)(gy - yi);
        std::array<float, 2> r{};
        for (int c = 0; c < 2; c++) {
            auto v = [&](int a, int b) { return d[((size_t)(yi + b) * gw + xi + a) * 2 + c]; };
            r[c] = (v(0, 0) * (1 - fx) + v(1, 0) * fx) * (1 - fy) + (v(0, 1) * (1 - fx) + v(1, 1) * fx) * fy;
        }
        return r;
    }

    /** Smooth per-frame offsets D with D_j - A D_i = -residual at every match (A: local frame i to j map). */
    void solveFlow() {
        gw = o.width / NODE + 2; gh = o.height / NODE + 2;
        const size_t nodes = (size_t)gw * gh, total = nodes * 2 * n;
        flow.assign(n, std::vector<float>(nodes * 2, 0));
        struct Obs { size_t ni[4], nj[4]; float wi[4], wj[4]; float A[4]; float r[2]; float w; };
        std::vector<Obs> obs;
        for (const Match& m : matches) {
            if (m.nx != 0 || m.ny != 0) continue;
            double x0, y0, x1, y1, x2, y2;
            if (!map(m.i, m.j, m.xi, m.yi, x0, y0) || !map(m.i, m.j, m.xi + 4, m.yi, x1, y1) || !map(m.i, m.j, m.xi, m.yi + 4, x2, y2)) continue;
            Obs q{};
            q.A[0] = (float)(x1 - x0) / 4; q.A[1] = (float)(x2 - x0) / 4; q.A[2] = (float)(y1 - y0) / 4; q.A[3] = (float)(y2 - y0) / 4;
            q.r[0] = (float)-(x0 - m.xj); q.r[1] = (float)-(y0 - m.yj);
            const float len = std::hypot(q.r[0], q.r[1]);
            if (len > 40 * unit1) continue;                                          // the seam has to deal with these
            auto nodesAt = [&](int f, double x, double y, size_t* id, float* w) {
                const double gx = std::min(std::max(x / NODE, 0.0), gw - 1.001), gy = std::min(std::max(y / NODE, 0.0), gh - 1.001);
                const int xi = (int)gx, yi = (int)gy; const float fx = (float)(gx - xi), fy = (float)(gy - yi);
                for (int k = 0; k < 4; k++) {
                    id[k] = (nodes * f + (size_t)(yi + k / 2) * gw + xi + k % 2) * 2;
                    w[k] = (k % 2 ? fx : 1 - fx) * (k / 2 ? fy : 1 - fy);
                }
            };
            nodesAt(m.i, m.xi, m.yi, q.ni, q.wi); nodesAt(m.j, m.xj, m.yj, q.nj, q.wj);
            q.w = (float)m.trust; obs.push_back(q);
        }
        const float smooth = 1.0f, small = 0.02f;
        if (obs.empty()) return;
        std::vector<double> weight; for (const Obs& q : obs) weight.push_back(q.w);
        auto apply = [&](const std::vector<double>& x, std::vector<double>& y) {
            std::fill(y.begin(), y.end(), 0);
            for (size_t k = 0; k < obs.size(); k++) {
                const Obs& q = obs[k];
                double di[2]{}, dj[2]{};
                for (int c = 0; c < 2; c++) for (int t = 0; t < 4; t++) { di[c] += q.wi[t] * x[q.ni[t] + c]; dj[c] += q.wj[t] * x[q.nj[t] + c]; }
                const double e0 = dj[0] - (q.A[0] * di[0] + q.A[1] * di[1]), e1_ = dj[1] - (q.A[2] * di[0] + q.A[3] * di[1]);
                const double w = weight[k];
                for (int t = 0; t < 4; t++) {
                    y[q.nj[t]] += w * q.wj[t] * e0; y[q.nj[t] + 1] += w * q.wj[t] * e1_;
                    y[q.ni[t]] -= w * q.wi[t] * (q.A[0] * e0 + q.A[2] * e1_); y[q.ni[t] + 1] -= w * q.wi[t] * (q.A[1] * e0 + q.A[3] * e1_);
                }
            }
            for (int f = 0; f < n; f++) for (int gy = 0; gy < gh; gy++) for (int gx = 0; gx < gw; gx++) for (int c = 0; c < 2; c++) {
                const size_t id = (nodes * f + (size_t)gy * gw + gx) * 2 + c;
                y[id] += small * x[id];
                if (gx + 1 < gw) { const double d = smooth * (x[id] - x[id + 2]); y[id] += d; y[id + 2] -= d; }
                if (gy + 1 < gh) { const double d = smooth * (x[id] - x[id + 2 * gw]); y[id] += d; y[id + 2 * gw] -= d; }
            }
        };
        std::vector<double> x(total, 0), r(total), p(total), ap(total), rhs(total);
        for (int round = 0; round < 3; round++) {
            std::fill(rhs.begin(), rhs.end(), 0);
            for (size_t k = 0; k < obs.size(); k++) {
                const Obs& q = obs[k];
                if (round) {                                                 // Cauchy: a lone bad match must not bend the grid
                    double di[2]{}, dj[2]{};
                    for (int c = 0; c < 2; c++) for (int t = 0; t < 4; t++) { di[c] += q.wi[t] * x[q.ni[t] + c]; dj[c] += q.wj[t] * x[q.nj[t] + c]; }
                    const double e0 = dj[0] - (q.A[0] * di[0] + q.A[1] * di[1]) - q.r[0], e1_ = dj[1] - (q.A[2] * di[0] + q.A[3] * di[1]) - q.r[1];
                    weight[k] = q.w / (1 + (e0 * e0 + e1_ * e1_) / (4 * unit1 * unit1));
                }
                const double w = weight[k];
                for (int t = 0; t < 4; t++) {
                    rhs[q.nj[t]] += w * q.wj[t] * q.r[0]; rhs[q.nj[t] + 1] += w * q.wj[t] * q.r[1];
                    rhs[q.ni[t]] -= w * q.wi[t] * (q.A[0] * q.r[0] + q.A[2] * q.r[1]); rhs[q.ni[t] + 1] -= w * q.wi[t] * (q.A[1] * q.r[0] + q.A[3] * q.r[1]);
                }
            }
            apply(x, ap);
            double rr = 0;
            for (size_t k = 0; k < total; k++) { r[k] = rhs[k] - ap[k]; p[k] = r[k]; rr += r[k] * r[k]; }
            const double stop = rr * 1e-8 + 1e-12;
            for (int it = 0; it < 300 && rr > stop; it++) {
                apply(p, ap);
                double pap = 0; for (size_t k = 0; k < total; k++) pap += p[k] * ap[k];
                const double alpha = rr / pap; double next = 0;
                for (size_t k = 0; k < total; k++) { x[k] += alpha * p[k]; r[k] -= alpha * ap[k]; next += r[k] * r[k]; }
                const double beta = next / rr; rr = next;
                for (size_t k = 0; k < total; k++) p[k] = r[k] + beta * p[k];
            }
        }
        for (int f = 0; f < n; f++) for (size_t k = 0; k < nodes * 2; k++) flow[f][k] = (float)x[nodes * 2 * f + k];
        std::vector<double> left;
        for (const Match& m : matches) {
            if (m.nx != 0 || m.ny != 0) continue;
            const auto di = flowAt(m.i, m.xi, m.yi), dj = flowAt(m.j, m.xj, m.yj);
            double X, Y; if (!map(m.i, m.j, m.xi - di[0], m.yi - di[1], X, Y)) continue;
            left.push_back(std::hypot(X + dj[0] - m.xj, Y + dj[1] - m.yj));
        }
        rep.localResidualPx = medianOf(left);
    }

    // ------------------------------------------------------------ canvas

    /* WIDE is a Pannini projection: verticals and everything pointing at the centre stay straight, and people at the
       ends are not stretched as in a flat picture. Its rows are then pulled part of the way (LEVEL) to where a flat
       picture has them, which straightens level lines too. u depends on the turn only, so verticals stay vertical. */
    static constexpr double LEVEL = 0.25;
    double turnOf(double u) const { return look == Look::WIDE ? 2 * std::atan(u / 2) : look == Look::FLAT ? std::atan(u) : u; }
    double uOf(double turn) const { return look == Look::WIDE ? 2 * std::tan(std::min(1.5, std::max(-1.5, turn / 2))) : look == Look::FLAT ? std::tan(turn) : turn; }
    double rowScale(double turn) const {
        if (look == Look::CYLINDER) return 1;
        const double c = std::max(0.05, std::cos(turn));
        return look == Look::FLAT ? 1 / c : std::pow(2 / (1 + c), 1 - LEVEL) * std::pow(1 / c, LEVEL);
    }
    Vec3 worldAt(double u, double v) const {
        const double t = turnOf(u), b = v / rowScale(t), a = std::sin(t), c = std::cos(t);
        return {a * e1[0] + b * e2[0] + c * e3[0], a * e1[1] + b * e2[1] + c * e3[1], a * e1[2] + b * e2[2] + c * e3[2]};
    }

    bool toFrame(int f, double u, double v, double& x, double& y) const {
        if (!dense.empty()) shiftDense(f, u, v);
        if (std::fabs(turnOf(u) - turnOf(centre[f])) > 1.35) return false;
        const Vec3 w = worldAt(u, v);
        if (!lens.project(mulT(R[f], w), shift[f][0], shift[f][1], x, y)) return false;
        const double m = 2 * NODE;                                            // far outside: no local correction to read
        if (x < -m || y < -m || x > o.width + m || y > o.height + m) return false;
        const auto d = flowAt(f, x, y);
        x += d[0]; y += d[1];
        return true;
    }
    bool inside(double x, double y) const { return x >= 3 && y >= 3 && x <= o.width - 4 && y <= o.height - 4; }

    bool layout() {
        std::vector<Vec3> axis(n);
        for (int i = 0; i < n; i++) axis[i] = {R[i][2], R[i][5], R[i][8]};
        Vec3 turn{0, 0, 0};
        for (int i = 1; i < n; i++) { const Vec3 c = cross(axis[i - 1], axis[i]); for (int k = 0; k < 3; k++) turn[k] += c[k]; }
        if (norm(turn) < 0.02) { err = "The camera did not turn between the shots"; return false; }
        const Vec3 fwd = axis[n / 2];
        Vec3 upv = norm(o.up) > 0.5 ? unit(o.up) : o.pictureUp;
        if (std::fabs(dot(upv, fwd)) > 0.85) upv = o.pictureUp;             // looking up or down: "up" as the phone was held
        const Vec3 upPic = unit(reject(upv, fwd)), rightPic = cross(fwd, upPic);
        rep.vertical = std::fabs(dot(turn, upPic)) < std::fabs(dot(turn, rightPic));
        const Vec3 t = unit(turn);
        if (!rep.vertical) {
            Vec3 a = scaled(unit(upv), -1);                                 // down
            // A level cylinder keeps the horizon straight; a steep pitch would stretch it, so follow the sweep instead.
            if (std::fabs(dot(a, fwd)) > 0.57 || std::fabs(dot(a, t)) < 0.9) a = scaled(t, dot(t, a) < 0 ? -1 : 1);
            e2 = a;
        } else {
            Vec3 a = std::fabs(dot(unit(upv), t)) < 0.3 ? unit(reject(t, unit(upv))) : t;
            e2 = scaled(a, dot(a, rightPic) < 0 ? -1 : 1);
        }
        e3 = unit(reject(fwd, e2)); e1 = cross(e2, e3);

        centre.assign(n, 0);
        double prev = 0;
        for (int k = 0; k < n; k++) {
            double a = std::atan2(dot(axis[k], e1), dot(axis[k], e3));
            if (k) a += 2 * M_PI * std::round((prev - a) / (2 * M_PI));
            centre[k] = prev = a;
        }
        const double mid = 2 * M_PI * std::round(centre[n / 2] / (2 * M_PI));
        for (double& c : centre) c -= mid;
        order.resize(n); for (int i = 0; i < n; i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return centre[a] < centre[b]; });

        // Extent from the frame borders, first as angles.
        auto border = [&](const std::function<void(int, const Vec3&)>& f) {
            for (int i = 0; i < n; i++) for (int k = 0; k <= 32; k++) {
                const double x = (o.width - 1.0) * k / 32, y = (o.height - 1.0) * k / 32;
                for (const auto& p : {std::array<double, 2>{x, 0}, {x, o.height - 1.0}, {0, y}, {o.width - 1.0, y}}) {
                    const Vec3 w = mul(R[i], lens.ray(p[0], p[1], shift[i][0], shift[i][1]));
                    f(i, {dot(w, e1), dot(w, e2), dot(w, e3)});
                }
            }
        };
        double a0 = 1e9, a1 = -1e9;
        border([&](int i, const Vec3& c) {
            double a = std::atan2(c[0], c[2]); a += 2 * M_PI * std::round((centre[i] - a) / (2 * M_PI));
            a0 = std::min(a0, a); a1 = std::max(a1, a);
        });
        rep.spanDegrees = std::min(360.0, (a1 - a0) * 180 / M_PI);
        // A flat picture keeps every line straight; past this its ends stretch too much. A cylinder bends lines but has no limit.
        look = rep.spanDegrees <= 80 ? Look::FLAT : rep.spanDegrees <= 165 ? Look::WIDE : Look::CYLINDER;
        rep.cylinder = look == Look::CYLINDER; rep.wide = look == Look::WIDE;
        double lo = 1e9, hi = -1e9, vlo = 1e9, vhi = -1e9;
        if (!rep.cylinder) {                                                 // face the middle of the span
            const double m = (a0 + a1) / 2;
            const Vec3 f3 = e3, f1 = e1;
            for (int k = 0; k < 3; k++) { e3[k] = std::cos(m) * f3[k] + std::sin(m) * f1[k]; e1[k] = std::cos(m) * f1[k] - std::sin(m) * f3[k]; }
            for (double& c : centre) c = uOf(c - m);
        }
        border([&](int i, const Vec3& c) {
            double a = std::atan2(c[0], c[2]);
            if (rep.cylinder) a += 2 * M_PI * std::round((centre[i] - a) / (2 * M_PI));
            else if (std::fabs(a) > 1.5) return;
            const double u = uOf(a), v = c[1] / std::max(1e-3, std::hypot(c[0], c[2])) * rowScale(a);
            lo = std::min(lo, u); hi = std::max(hi, u); vlo = std::min(vlo, v); vhi = std::max(vhi, v);
        });
        vlo = std::max(vlo, -2.0); vhi = std::min(vhi, 2.0);
        if (rep.cylinder && hi - lo > 2 * M_PI) { const double m = (hi + lo) / 2; lo = m - M_PI; hi = m + M_PI; }
        scale = lens.f;
        const double area = (hi - lo) * (vhi - vlo) * scale * scale;
        // The crop removes some of this, so the limit is met with room to spare.
        if (area > o.maxPixels) scale *= std::sqrt(o.maxPixels / area);
        u0 = lo; v0 = vlo;
        mw = std::max(8, (int)((hi - lo) * scale / CELL)); mh = std::max(8, (int)((vhi - vlo) * scale / CELL));
        cw = mw * CELL; ch = mh * CELL;
        return true;
    }

    double uAt(double cx) const { return u0 + (cx + .5) / scale; }
    double vAt(double cy) const { return v0 + (cy + .5) / scale; }

    // ------------------------------------------------------------ dense alignment of the overlaps (near objects)

    static float lerp(const Plane& p, double x, double y) {
        x = std::min(std::max(x, 0.0), p.w - 1.001); y = std::min(std::max(y, 0.0), p.h - 1.001);
        const int xi = (int)x, yi = (int)y; const float fx = (float)(x - xi), fy = (float)(y - yi);
        const float* q = &p.v[(size_t)yi * p.w + xi];
        return (q[0] * (1 - fx) + q[1] * fx) * (1 - fy) + (q[p.w] * (1 - fx) + q[p.w + 1] * fx) * fy;
    }

    /** Across an overlap the picture goes from the left frame's geometry to the right one's, so neither has to break at the seam. */
    void shiftDense(int f, double& u, double& v) const {
        const double cx = (u - u0) * scale - .5, cy = (v - v0) * scale - .5;
        double dx = 0, dy = 0;
        for (int side = 0; side < 2; side++) {
            const int k = rank[f] - side;                                     // 0: f is the left frame of pair k, 1: the right one
            if (k < 0 || k >= n - 1) continue;
            const Dense& d = dense[k];
            if (d.hi <= d.lo || (side == 0 ? cx <= d.lo : cx >= d.hi)) continue;
            double s = std::min(1.0, std::max(0.0, (cx - d.lo) / (d.hi - d.lo))); s = s * s * (3 - 2 * s);
            double x = cx, y = cy, fx = 0, fy = 0;
            for (int it = 0; it < 4; it++) {
                const double gx = (x + .5) / D - .5 - d.x0, gy = (y + .5) / D - .5;
                fx = lerp(d.fx, gx, gy); fy = lerp(d.fy, gx, gy);
                x = cx - (s - .5) * fx; y = cy - (s - .5) * fy;
            }
            const double w = side == 0 ? -s : 1 - s;
            dx += w * fx; dy += w * fy;
        }
        u += dx / scale; v += dy / scale;
    }

    /** Texture with brightness and contrast taken out, and where it is valid. */
    static void flatten(Plane& p, const Plane& ok) {
        Plane a = p, b = p, c = ok;
        for (size_t i = 0; i < p.v.size(); i++) { a.v[i] *= ok.v[i]; b.v[i] = a.v[i] * p.v[i]; }
        a = blur(a, 6); b = blur(b, 6); c = blur(c, 6);
        for (size_t i = 0; i < p.v.size(); i++) {
            if (ok.v[i] == 0) { p.v[i] = 0; continue; }
            const float m = a.v[i] / c.v[i], var = std::max(0.f, b.v[i] / c.v[i] - m * m);
            p.v[i] = (p.v[i] - m) / std::sqrt(var + 1.5e-4f);
        }
    }
    static Plane halfOf(const Plane& p, const Plane& ok, Plane& okHalf) {
        Plane r(std::max(1, p.w / 2), std::max(1, p.h / 2)); okHalf = Plane(r.w, r.h);
        for (int y = 0; y < r.h; y++) for (int x = 0; x < r.w; x++) {
            float s = 0, c = 0;
            for (int k = 0; k < 4; k++) { const int X = std::min(p.w - 1, 2 * x + k % 2), Y = std::min(p.h - 1, 2 * y + k / 2); s += p.at(X, Y) * ok.at(X, Y); c += ok.at(X, Y); }
            r.at(x, y) = c > 0 ? s / c : 0; okHalf.at(x, y) = c >= 3 ? 1 : 0;
        }
        return r;
    }

    /** Variational flow, coarse to fine: robust brightness match of flattened texture, robust smoothness. */
    static void denseFlow(std::vector<Plane>& A, std::vector<Plane>& oa, std::vector<Plane>& B, std::vector<Plane>& ob, Plane& U, Plane& V) {
        const float ALPHA = 0.25f;
        for (int l = (int)A.size() - 1; l >= 0; l--) {
            const int w = A[l].w, h = A[l].h;
            if (l == (int)A.size() - 1) { U = Plane(w, h); V = Plane(w, h); }
            else {
                Plane u(w, h), v(w, h);
                for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { u.at(x, y) = 2 * lerp(U, (x + .5) / 2 - .5, (y + .5) / 2 - .5); v.at(x, y) = 2 * lerp(V, (x + .5) / 2 - .5, (y + .5) / 2 - .5); }
                U = std::move(u); V = std::move(v);
            }
            if (w < 4 || h < 4) continue;
            const size_t N = (size_t)w * h;
            Plane aw(w, h), bw(w, h), m(w, h), du(w, h), dv(w, h);
            std::vector<float> Ix(N), Iy(N), It(N), wx(N), wy(N), dat(N);
            for (int warp = 0; warp < (l == 0 ? 1 : l == 1 ? 3 : 6); warp++) {
                for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                    const float hx = U.at(x, y) / 2, hy = V.at(x, y) / 2;
                    const double ax = x - hx, ay = y - hy, bx = x + hx, by = y + hy;
                    aw.at(x, y) = lerp(A[l], ax, ay); bw.at(x, y) = lerp(B[l], bx, by);
                    m.at(x, y) = lerp(oa[l], ax, ay) > .99f && lerp(ob[l], bx, by) > .99f && ax >= 0 && bx >= 0 && ay >= 0 && by >= 0 && ax <= w - 1 && bx <= w - 1 && ay <= h - 1 && by <= h - 1;
                }
                for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                    const size_t i = (size_t)y * w + x;
                    const int l_ = std::max(0, x - 1), r_ = std::min(w - 1, x + 1), t_ = std::max(0, y - 1), b_ = std::min(h - 1, y + 1);
                    const bool in = m.at(x, y) > 0 && m.at(l_, y) > 0 && m.at(r_, y) > 0 && m.at(x, t_) > 0 && m.at(x, b_) > 0;
                    Ix[i] = in ? .25f * (aw.at(r_, y) - aw.at(l_, y) + bw.at(r_, y) - bw.at(l_, y)) : 0;
                    Iy[i] = in ? .25f * (aw.at(x, b_) - aw.at(x, t_) + bw.at(x, b_) - bw.at(x, t_)) : 0;
                    It[i] = in ? bw.v[i] - aw.v[i] : 0;
                }
                std::fill(du.v.begin(), du.v.end(), 0.f); std::fill(dv.v.begin(), dv.v.end(), 0.f);
                for (int outer = 0; outer < (l ? 2 : 1); outer++) {
                    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                        const size_t i = (size_t)y * w + x;
                        const float e = It[i] + Ix[i] * du.v[i] + Iy[i] * dv.v[i];
                        dat[i] = 1 / std::sqrt(e * e + 0.04f);
                        auto diff = [&](size_t j) { const float a = U.v[j] + du.v[j] - U.v[i] - du.v[i], b = V.v[j] + dv.v[j] - V.v[i] - dv.v[i]; return ALPHA / std::sqrt(a * a + b * b + 0.0025f); };
                        wx[i] = x + 1 < w ? diff(i + 1) : 0; wy[i] = y + 1 < h ? diff(i + w) : 0;
                    }
                    for (int it = 0; it < (l ? 24 : 12); it++) for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
                        const size_t i = (size_t)y * w + x;
                        float sw = 1e-4f, su = -1e-4f * U.v[i], sv = -1e-4f * V.v[i];
                        auto add = [&](size_t j, float c) { sw += c; su += c * (U.v[j] + du.v[j] - U.v[i]); sv += c * (V.v[j] + dv.v[j] - V.v[i]); };
                        if (x) add(i - 1, wx[i - 1]);
                        if (x + 1 < w) add(i + 1, wx[i]);
                        if (y) add(i - w, wy[i - w]);
                        if (y + 1 < h) add(i + w, wy[i]);
                        const float a = dat[i] * Ix[i], b = dat[i] * Iy[i];
                        const float nu = (su - a * (It[i] + Iy[i] * dv.v[i])) / (sw + a * Ix[i]);
                        du.v[i] += 1.8f * (nu - du.v[i]);
                        const float nv = (sv - b * (It[i] + Ix[i] * du.v[i])) / (sw + b * Iy[i]);
                        dv.v[i] += 1.8f * (nv - dv.v[i]);
                    }
                }
                for (size_t i = 0; i < N; i++) { U.v[i] += std::min(2.f, std::max(-2.f, du.v[i])); V.v[i] += std::min(2.f, std::max(-2.f, dv.v[i])); }
            }
        }
    }

    /**
     * Keeps the flow only where it makes the two pictures agree. Water, leaves and people differ between the shots:
     * there the flow is noise, bends straight lines and can point outside the frames. What is left fades to its
     * trusted neighbours, or to none.
     */
    static void keepHelpful(const Plane& a, const Plane& oa, const Plane& b, const Plane& ob, Plane& U, Plane& V, double focal) {
        const int w = a.w, h = a.h;
        const float limit = (float)(0.12 * focal);                            // 20 cm of arm against an object at 1.7 m
        Plane ab(w, h), aa(w, h), bb(w, h), n0(w, h), ab0(w, h), aa0(w, h), bb0(w, h);
        for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
            auto put = [&](float u, float v, Plane& s, Plane& p, Plane& q, Plane* c) {
                const double ax = x - u / 2, ay = y - v / 2, bx = x + u / 2, by = y + v / 2;
                if (!(lerp(oa, ax, ay) > .99f && lerp(ob, bx, by) > .99f) || ax < 0 || ay < 0 || bx < 0 || by < 0 || ax > w - 1 || bx > w - 1 || ay > h - 1 || by > h - 1) return;
                const float m = lerp(a, ax, ay), o = lerp(b, bx, by);
                s.at(x, y) = m * o; p.at(x, y) = m * m; q.at(x, y) = o * o; if (c) c->at(x, y) = 1;
            };
            put(U.at(x, y), V.at(x, y), ab, aa, bb, &n0);
            put(0, 0, ab0, aa0, bb0, nullptr);
        }
        for (Plane* p : {&ab, &aa, &bb, &n0, &ab0, &aa0, &bb0}) *p = blur(*p, 8);
        Plane c(w, h), u(w, h), v(w, h);
        for (size_t i = 0; i < c.v.size(); i++) {
            const float with = ab.v[i] / std::sqrt(aa.v[i] * bb.v[i] + 1e-3f), without = ab0.v[i] / std::sqrt(aa0.v[i] * bb0.v[i] + 1e-3f);
            const float len = std::hypot(U.v[i], V.v[i]);
            float t = std::min(1.f, std::max(0.f, (with - 0.5f) / 0.25f)) * std::min(1.f, std::max(0.f, (with - without + 0.02f) / 0.05f));
            if (n0.v[i] < 0.3f || len > limit) t = 0;
            c.v[i] = t; u.v[i] = t * U.v[i]; v.v[i] = t * V.v[i];
        }
        c = blur(blur(c, 8), 8); u = blur(blur(u, 8), 8); v = blur(blur(v, 8), 8);
        for (size_t i = 0; i < c.v.size(); i++) {
            const float len = std::hypot(U.v[i], V.v[i]), t = std::min(1.f, c.v[i] / 0.6f);
            const float fu = u.v[i] / (c.v[i] + 0.15f), fv = v.v[i] / (c.v[i] + 0.15f);      // trusted neighbours, else none
            const float own = len > limit ? 0 : t * t * (3 - 2 * t);
            U.v[i] = own * U.v[i] + (1 - own) * fu; V.v[i] = own * V.v[i] + (1 - own) * fv;
        }
    }

    void alignOverlaps() {
        rank.assign(n, 0); for (int k = 0; k < n; k++) rank[order[k]] = k;
        std::vector<Dense> out(n - 1);
        const int gh_ = ch / D;
        parallelFor(n - 1, o.threads, [&](int k) {
            const int fa = order[k], fb = order[k + 1];
            // Between the two frame centres only: the ranges of neighbouring pairs can never overlap.
            const int c0 = std::max(0, (int)((centre[fa] - u0) * scale / D)), c1 = std::min(cw / D, (int)((centre[fb] - u0) * scale / D));
            if (c1 - c0 < 16 || gh_ < 16) return;
            const int w = c1 - c0;
            Plane a(w, gh_), b(w, gh_), ma(w, gh_), mb(w, gh_);
            int lo = w, hi = -1;
            for (int y = 0; y < gh_; y++) for (int x = 0; x < w; x++) {
                const double u = uAt((x + c0 + .5) * D - .5), v = vAt((y + .5) * D - .5);
                double px, py; float t;
                if (toFrame(fa, u, v, px, py) && inside(px, py) && luma[fa].sample(down(px, Q), down(py, Q), t)) { a.at(x, y) = t; ma.at(x, y) = 1; }
                if (toFrame(fb, u, v, px, py) && inside(px, py) && luma[fb].sample(down(px, Q), down(py, Q), t)) { b.at(x, y) = t; mb.at(x, y) = 1; }
                if (ma.at(x, y) > 0 && mb.at(x, y) > 0) { lo = std::min(lo, x); hi = std::max(hi, x); }
            }
            if (hi - lo < 12) return;
            flatten(a, ma); flatten(b, mb);
            std::vector<Plane> A{a}, B{b}, OA{ma}, OB{mb};
            while (std::min(A.back().w, A.back().h) > 12 && (int)A.size() < 7) {
                Plane oa, ob;
                Plane pa = halfOf(A.back(), OA.back(), oa), pb = halfOf(B.back(), OB.back(), ob);
                A.push_back(std::move(pa)); OA.push_back(std::move(oa)); B.push_back(std::move(pb)); OB.push_back(std::move(ob));
            }
            Dense d; denseFlow(A, OA, B, OB, d.fx, d.fy);
            keepHelpful(a, ma, b, mb, d.fx, d.fy, lens.f / D);
            for (float& q : d.fx.v) q *= D;
            for (float& q : d.fy.v) q *= D;
            d.x0 = c0; d.lo = (double)(c0 + lo) * D; d.hi = (double)(c0 + hi + 1) * D;
            out[k] = std::move(d);
        });
        dense = std::move(out);
    }

    // ------------------------------------------------------------ seams and brightness

    void seamsAndGains() {
        // Every frame at map size: square-root coded RGB; alpha = usable.
        std::vector<std::vector<float>> warped(n);
        parallelFor(n, o.threads, [&](int f) {
            std::vector<float>& w = warped[f]; w.assign((size_t)mw * mh * 4, 0);
            for (int y = 0; y < mh; y++) for (int x = 0; x < mw; x++) {
                double px, py;
                if (!toFrame(f, uAt(x * CELL + CELL / 2 - .5), vAt(y * CELL + CELL / 2 - .5), px, py) || !inside(px, py)) continue;
                float* d = &w[((size_t)y * mw + x) * 4];
                int c = 0;
                for (int b = -3; b <= 3; b += 2) for (int a = -3; a <= 3; a += 2) {
                    const int xi = std::min(o.width - 1, std::max(0, (int)std::lround(px + a))), yi = std::min(o.height - 1, std::max(0, (int)std::lround(py + b)));
                    const uint16_t* s = frames[f].rgba + ((size_t)yi * o.width + xi) * 4;
                    for (int k = 0; k < 3; k++) d[k] += halfToFloat(s[k]);
                    c++;
                }
                for (int k = 0; k < 3; k++) d[k] = std::max(0.f, d[k] / c);
                d[3] = 1;
            }
        });
        auto px = [&](int f, int x, int y) { return &warped[f][((size_t)y * mw + x) * 4]; };
        auto usable = [](const float* a, const float* b) { for (int c = 0; c < 3; c++) if (!(a[c] > 0.003f && b[c] > 0.003f && a[c] < 0.85f && b[c] < 0.85f)) return false; return true; };

        // One gain per frame and colour from the overlaps. Exposure is locked, but lens shading is never fully right,
        // red least of all: clear sky shows a step of a few percent.
        gain.assign(n, {0, 0, 0});
        std::vector<Vec3> step(n, {0, 0, 0});
        for (int k = 0; k + 1 < n; k++) {
            std::vector<float> r[3];
            for (int y = 0; y < mh; y += 2) for (int x = 0; x < mw; x += 2) {
                const float *a = px(order[k], x, y), *b = px(order[k + 1], x, y);
                if (a[3] == 0 || b[3] == 0 || !usable(a, b)) continue;
                for (int c = 0; c < 3; c++) r[c].push_back(std::log(a[c] / b[c]));
            }
            for (int c = 0; c < 3; c++) step[k + 1][c] = step[k][c] + (r[c].size() > 50 ? std::min(0.3f, std::max(-0.3f, medianOf(r[c]))) : 0);
        }
        for (int c = 0; c < 3; c++) {
            double mean = 0; for (const Vec3& s : step) mean += s[c] / n;
            for (int k = 0; k < n; k++) gain[order[k]][c] = step[k][c] - mean;
        }

        seam.assign(n - 1, {}); seamGain.assign(n - 1, {}); reach.assign(n - 1, 1);
        for (int k = 0; k + 1 < n; k++) {
            const int fa = order[k], fb = order[k + 1];
            float ka[3], kb[3]; for (int c = 0; c < 3; c++) { ka[c] = (float)std::exp(gain[fa][c]); kb[c] = (float)std::exp(gain[fb][c]); }
            int x0 = mw, x1 = -1;
            // Only where the two geometries meet; outside it the frames are not aligned to each other.
            const Dense& al = dense[k];
            const bool aligned = al.hi > al.lo;
            const int from0 = aligned ? (int)std::ceil(al.lo / CELL) : 0, to0 = aligned ? (int)(al.hi / CELL) - 1 : mw - 1;
            for (int y = 0; y < mh; y++) for (int x = from0; x <= to0; x++) if (px(fa, x, y)[3] > 0 && px(fb, x, y)[3] > 0) { x0 = std::min(x0, x); x1 = std::max(x1, x); }
            if (x1 < x0) {                                                    // gap: split half way, the crop decides
                const double m = ((centre[fa] + centre[fb]) / 2 - u0) * scale / CELL;
                x0 = x1 = std::min(mw - 1, std::max(0, (int)m));
            }
            const int W = x1 - x0 + 1;
            const float OUT = 4;
            Plane diff(W, mh, OUT);
            auto coded = [](float v) { return std::sqrt(std::min(1.2f, v) + 1e-3f); };
            for (int y = 0; y < mh; y++) for (int x = 0; x < W; x++) {
                const float *a = px(fa, x + x0, y), *b = px(fb, x + x0, y);
                if (a[3] == 0 || b[3] == 0) continue;
                float d = 0;
                for (int c = 0; c < 3; c++) d += std::fabs(coded(a[c] * ka[c]) - coded(b[c] * kb[c]));
                // structure that differs between the frames shows more than a flat offset
                float g = 0;
                if (x + x0 + 1 < mw && y + 1 < mh && px(fa, x + x0 + 1, y)[3] > 0 && px(fb, x + x0 + 1, y)[3] > 0 && px(fa, x + x0, y + 1)[3] > 0 && px(fb, x + x0, y + 1)[3] > 0) {
                    auto l = [&](int f, float q, int X, int Y) { return coded(px(f, X, Y)[1] * q); };
                    const float al = l(fa, ka[1], x + x0, y), bl = l(fb, kb[1], x + x0, y);
                    g = std::fabs((l(fa, ka[1], x + x0 + 1, y) - al) - (l(fb, kb[1], x + x0 + 1, y) - bl)) + std::fabs((l(fa, ka[1], x + x0, y + 1) - al) - (l(fb, kb[1], x + x0, y + 1) - bl));
                }
                // Where the alignment stretches (edge of a near object) the seam would show it.
                float bend = 0;
                if (aligned) {
                    const double gx = (x + x0 + .5) * CELL / D - .5 - al.x0, gy = (y + .5) * CELL / D - .5;
                    bend = (std::fabs(lerp(al.fx, gx + 1, gy) - lerp(al.fx, gx - 1, gy)) + std::fabs(lerp(al.fy, gx, gy + 1) - lerp(al.fy, gx, gy - 1))) / (2 * D);
                }
                diff.at(x, y) = 0.01f + d + 2 * g + 0.3f * std::min(1.f, bend);
            }
            // The blend reaches a few cells to both sides: a seam right at the end of a frame would leave a hole there,
            // and one hole makes the crop throw away everything beyond it.
            Plane cost = diff;
            for (int y = 0; y < mh; y++) for (int x = 0; x < W; x++) {
                if (diff.at(x, y) >= OUT) continue;
                int room = 4;
                for (int d = 1; d < room; d++) if ((x - d >= 0 && diff.at(x - d, y) >= OUT) || (x + d < W && diff.at(x + d, y) >= OUT)) room = d;
                cost.at(x, y) += 0.75f * (4 - room);
            }
            // Left of the seam shows fa, right of it fb: every cell the chosen frame does not have costs.
            for (int y = 0; y < mh; y++) {
                float bad = 0;
                for (int x = 0; x < W; x++) bad += px(fa, x + x0, y)[3] > 0 && px(fb, x + x0, y)[3] == 0;
                for (int x = 0; x < W; x++) {
                    const bool A = px(fa, x + x0, y)[3] > 0, B = px(fb, x + x0, y)[3] > 0;
                    if (A && !B) bad--;
                    cost.at(x, y) += 0.5f * bad;
                    if (B && !A) bad++;
                }
            }
            // A slight pull to the middle: both frames are sharpest away from their borders.
            for (int y = 0; y < mh; y++) for (int x = 0; x < W; x++) { const float m = W > 1 ? 2.f * x / (W - 1) - 1 : 0; cost.at(x, y) += 0.02f * m * m; }
            if (k) for (int y = 0; y < mh; y++) for (int x = 0; x < W; x++) if (x + x0 < seam[k - 1][y] + 3) cost.at(x, y) += 1000;
            std::vector<int8_t> from((size_t)W * mh, 0);
            for (int y = 1; y < mh; y++) for (int x = 0; x < W; x++) {
                float best = 1e30f; int b = 0;
                for (int d = -2; d <= 2; d++) if (x + d >= 0 && x + d < W) {
                    const float c = cost.at(x + d, y - 1) + 0.004f * std::abs(d);
                    if (c < best) { best = c; b = d; }
                }
                cost.at(x, y) += best; from[(size_t)y * W + x] = (int8_t)b;
            }
            seam[k].assign(mh, 0);
            int x = 0; for (int q = 1; q < W; q++) if (cost.at(q, mh - 1) < cost.at(x, mh - 1)) x = q;
            for (int y = mh - 1; y >= 0; y--) { seam[k][y] = (float)(x + x0); x += y ? from[(size_t)y * W + x] : 0; }

            // Colour step left over along the seam, smooth along it.
            std::vector<Vec3> s(mh, {0, 0, 0}); std::vector<double> c(mh, 0);
            for (int y = 0; y < mh; y++) for (int d = -8; d <= 8; d++) {
                const int X = (int)seam[k][y] + d;
                if (X < 0 || X >= mw) continue;
                const float *a = px(fa, X, y), *b = px(fb, X, y);
                if (a[3] == 0 || b[3] == 0 || !usable(a, b)) continue;
                double r[3], most = 0;
                for (int q = 0; q < 3; q++) { r[q] = std::log(a[q] * ka[q] / (b[q] * kb[q])); most = std::max(most, std::fabs(r[q])); }
                const double w = 1 / (1 + (most / 0.1) * (most / 0.1));        // different content is not a colour step
                for (int q = 0; q < 3; q++) s[y][q] += w * r[q];
                c[y] += w;
            }
            seamGain[k].assign((size_t)mh * 3, 0);
            const double sigma = 16;
            for (int y = 0; y < mh; y++) {
                double a[3] = {0, 0, 0}, b = 4;                                // + 4: no evidence means no change
                for (int q = std::max(0, y - 48); q <= std::min(mh - 1, y + 48); q++) {
                    const double g = std::exp(-.5 * (q - y) * (q - y) / (sigma * sigma)); b += g * c[q];
                    for (int t = 0; t < 3; t++) a[t] += g * s[q][t];
                }
                for (int t = 0; t < 3; t++) seamGain[k][(size_t)y * 3 + t] = (float)std::min(0.25, std::max(-0.25, a[t] / b));
            }
            reach[k] = std::max(8.f, (float)W);
        }
    }

    /** Share and gain of the frames at one map position. At most two frames mix. */
    struct Mix { int f[2]; float w[2]; int count; };
    float lerpRow(const std::vector<float>& v, float my) const {
        const float y = std::min(std::max(my, 0.f), (float)mh - 1.001f); const int i = (int)y;
        return v[i] + (v[i + 1] - v[i]) * (y - i);
    }
    Mix mixAt(float mx, float my) const {
        constexpr float FEATHER = 2;                                            // map cells each side: 16 canvas pixels
        int k = 0; while (k < n - 1 && mx > lerpRow(seam[k], my)) k++;
        Mix m{{order[k], 0}, {1, 0}, 1};
        for (int q : {k - 1, k}) if (q >= 0 && q < n - 1) {
            const float d = mx - lerpRow(seam[q], my);
            if (std::fabs(d) >= FEATHER) continue;
            float t = .5f + .5f * d / FEATHER; t = t * t * (3 - 2 * t);
            m = {{order[q], order[q + 1]}, {1 - t, t}, 2};
        }
        return m;
    }
    std::array<float, 3> gainAt(int k, float mx, float my) const {              // k = position in order
        std::array<float, 3> r;
        double g[3]; for (int c = 0; c < 3; c++) g[c] = gain[order[k]][c];
        const float y = std::min(std::max(my, 0.f), (float)mh - 1.001f); const int i = (int)y;
        for (int q : {k - 1, k}) if (q >= 0 && q < n - 1) {
            const float d = std::fabs(mx - lerpRow(seam[q], my)) / reach[q];
            if (d >= 1) continue;
            const float f = 1 - d * d * (3 - 2 * d);
            for (int c = 0; c < 3; c++) {
                const float a = seamGain[q][(size_t)i * 3 + c], b = seamGain[q][(size_t)(i + 1) * 3 + c];
                g[c] += (q == k ? -.5f : .5f) * (a + (b - a) * (y - i)) * f;
            }
        }
        for (int c = 0; c < 3; c++) r[c] = (float)std::exp(g[c]);
        return r;
    }

    /** Largest upright rectangle without empty corners; the sweep counts more, a panorama keeps its width. */
    bool crop() {
        std::vector<uint8_t> ok((size_t)mw * mh, 0);
        parallelFor(mh, o.threads, [&](int y) {
            for (int x = 0; x < mw; x++) {
                const Mix m = mixAt((float)x, (float)y);
                bool good = false;                                             // the renderer uses whichever frame is there
                for (int c = 0; c < m.count; c++) { double a, b; good = good || (toFrame(m.f[c], uAt(x * CELL + CELL / 2), vAt(y * CELL + CELL / 2), a, b) && inside(a, b)); }
                ok[(size_t)y * mw + x] = good;
            }
        });
        std::vector<int> run(mw, 0);
        double best = 0; int bx = 0, by = 0, bw = 0, bh = 0;
        for (int y = 0; y < mh; y++) {
            std::vector<std::pair<int, int>> stack;                              // start, height
            for (int x = 0; x <= mw; x++) {
                const int h = x < mw ? (run[x] = ok[(size_t)y * mw + x] ? run[x] + 1 : 0) : 0;
                int start = x;
                while (!stack.empty() && stack.back().second >= h) {
                    const auto [s, H] = stack.back(); stack.pop_back(); start = s;
                    const double a = std::pow((double)(x - s), 1.5) * H;
                    if (a > best) { best = a; bx = s; by = y - H + 1; bw = x - s; bh = H; }
                }
                stack.push_back({start, h});
            }
        }
        if (bw < 24 || bh < 24) { err = "The shots do not overlap enough"; return false; }
        bx++; by++; bw -= 2; bh -= 2;                                             // half a cell is not checked
        int w = bw * CELL, h = bh * CELL;
        if (rep.vertical) { cropX = by * CELL; cropY = (mw - bx - bw) * CELL; rep.width = h; rep.height = w; }
        else { cropX = bx * CELL; cropY = by * CELL; rep.width = w; rep.height = h; }
        return true;
    }

    /** Upright canvas pixel to sweep / cross canvas position. */
    void toCanvas(double X, double Y, double& cx, double& cy) const {
        X += cropX; Y += cropY;
        if (rep.vertical) { cx = cw - 1 - Y; cy = X; } else { cx = X; cy = Y; }
    }

    // ------------------------------------------------------------ solve

    bool solve() {
        n = (int)frames.size();
        if (n < 2) { err = "A panorama needs two or more shots"; return false; }
        if (o.width < 256 || o.height < 256 || !(o.focalPx > 0)) { err = "Bad frame size or focal length"; return false; }
        lens = Lens{o.focalPx, 0, 0, (o.width - 1) / 2.0, (o.height - 1) / 2.0};
        unit1 = std::max(1.0, o.width / 1632.0);
        NODE = (int)std::lround(128 * unit1);
        shift.assign(n, {0, 0});
        R.resize(n);
        const Mat3 base = transposed(frames[0].toWorld);
        for (int i = 0; i < n; i++) R[i] = mul(base, frames[i].toWorld);
        for (Frame& f : frames) if (norm(f.up) > 0.5) f.up = unit(f.up);
        o.up = mul(base, o.up); o.pictureUp = mul(base, o.pictureUp);
        for (int i = 0; i < n; i++) frames[i].toWorld = R[i];
        buildLuma();
        roughAlign();
        for (int pass = 0; pass < 2; pass++) {
            matches.clear(); rep.weakPairs = 0; rep.edges = 0;
            double least = 1;
            for (int i = 0; i + 1 < n; i++) {
                std::vector<Match> m;
                matchPair(i, i + 1, (int)std::ceil((pass ? 10 : 8) * unit1), m);
                keepConsistent(m, [&](const Match& a, double& x, double& y) { residual(a, x, y); });
                if (m.size() < 12) { rep.weakPairs++; m.clear(); }
                // same pull for every pair, whatever its texture
                // ... but a handful of matches is as likely on waves or clouds as on something that stands still
                const double trust = std::min(1.0, m.size() / 60.0);
                least = std::min(least, trust);
                for (Match& a : m) { a.trust = trust * trust; a.weight = std::min(1.0, 150.0 / m.size()) * a.trust; }
                matches.insert(matches.end(), m.begin(), m.end());
                std::vector<Match> e;
                matchEdges(i, i + 1, (int)std::ceil((pass ? 10 : 8) * unit1), e);
                keepConsistent(e, [&](const Match& a, double& x, double& y) { residual(a, x, y); });
                if (e.size() < 6) continue;
                for (Match& a : e) a.weight = std::min(1.0, 40.0 / e.size()) * (1 - trust * trust);   // only where points are scarce: they know more
                matches.insert(matches.end(), e.begin(), e.end());
            }
            levelPull = 1 - 0.98 * least * least;
            adjust((pass ? 1.5 : 4) * unit1);
        }
        std::vector<double> res;
        for (const Match& m : matches) { double x, y; residual(m, x, y); if (m.nx != 0 || m.ny != 0) rep.edges++; else res.push_back(std::hypot(x, y)); }
        rep.matches = (int)res.size();
        rep.medianResidualPx = medianOf(res);
        rep.focalPx = lens.f; rep.k1 = lens.k1; rep.k2 = lens.k2; rep.rotations = R;
        Vec3 level{0, 0, 0};                                                  // the solved shots agree on "up" better than the gyro path does
        for (int i = 0; i < n; i++) { const Vec3 q = mul(R[i], frames[i].up); for (int k = 0; k < 3; k++) level[k] += q[k]; }
        if (norm(level) > 0.5) o.up = unit(level);
        solveFlow();
        if (!layout()) return false;
        alignOverlaps();
        luma.clear();
        seamsAndGains();
        return crop();
    }

    // ------------------------------------------------------------ full-size render

    static constexpr int PHASES = 256;
    float kernel[PHASES + 1][6];
    void buildKernel() {
        for (int p = 0; p <= PHASES; p++) {
            double s = 0, k[6];
            for (int t = 0; t < 6; t++) {
                const double x = (t - 2) - (double)p / PHASES;
                k[t] = std::fabs(x) < 1e-9 ? 1 : std::fabs(x) >= 3 ? 0 : 3 * std::sin(M_PI * x) * std::sin(M_PI * x / 3) / (M_PI * M_PI * x * x);
                s += k[t];
            }
            for (int t = 0; t < 6; t++) kernel[p][t] = (float)(k[t] / s);
        }
    }

    /** Lanczos-3, held inside the range of its 4 x 4 centre so bright edges do not ring. */
    bool fetch(int f, float x, float y, float* rgb) const {
        const int xi = (int)std::floor(x), yi = (int)std::floor(y);
        if (xi < 2 || yi < 2 || xi > o.width - 4 || yi > o.height - 4) return false;
        const float *kx = kernel[(int)((x - xi) * PHASES + .5f)], *ky = kernel[(int)((y - yi) * PHASES + .5f)];
        const uint16_t* s = frames[f].rgba + ((size_t)(yi - 2) * o.width + xi - 2) * 4;
#ifdef PANO_NEON
        float32x4_t sum = vdupq_n_f32(0), lo = vdupq_n_f32(1e9f), hi = vdupq_n_f32(-1e9f);
        for (int r = 0; r < 6; r++, s += (size_t)o.width * 4) {
            float32x4_t row = vdupq_n_f32(0);
            for (int c = 0; c < 6; c++) {
                const float32x4_t v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + c * 4)));
                row = vfmaq_n_f32(row, v, kx[c]);
                if (r >= 1 && r <= 4 && c >= 1 && c <= 4) { lo = vminq_f32(lo, v); hi = vmaxq_f32(hi, v); }
            }
            sum = vfmaq_n_f32(sum, row, ky[r]);
        }
        sum = vminq_f32(vmaxq_f32(sum, lo), hi);
        float t[4]; vst1q_f32(t, sum);
        for (int k = 0; k < 3; k++) rgb[k] = t[k];
#else
        for (int k = 0; k < 3; k++) {
            float sum = 0, lo = 1e9f, hi = -1e9f;
            for (int r = 0; r < 6; r++) for (int c = 0; c < 6; c++) {
                const float v = halfToFloat(s[((size_t)r * o.width + c) * 4 + k]);
                sum += v * kx[c] * ky[r];
                if (r >= 1 && r <= 4 && c >= 1 && c <= 4) { lo = std::min(lo, v); hi = std::max(hi, v); }
            }
            rgb[k] = std::min(std::max(sum, lo), hi);
        }
#endif
        return true;
    }

    void renderBlock(int X0, int Y0, int bw, int bh, int y0, uint16_t* out) const {
        // Geometry is smooth: exact at the block corners, linear inside.
        constexpr int B = 16;
        struct Corner { double cx, cy; } c[4];
        for (int k = 0; k < 4; k++) toCanvas(X0 + (k & 1) * B, Y0 + (k >> 1) * B, c[k].cx, c[k].cy);
        int used[4]; int count = 0;
        double px[4][4], py[4][4]; bool ok[4]; std::array<float, 3> gains[4][4];
        auto slot = [&](int f) {
            for (int q = 0; q < count; q++) if (used[q] == f) return q;
            if (count == 4) return -1;
            const int q = count++; used[q] = f; ok[q] = true;
            const int pos = (int)(std::find(order.begin(), order.end(), f) - order.begin());
            for (int k = 0; k < 4; k++) {
                ok[q] = toFrame(f, uAt(c[k].cx), vAt(c[k].cy), px[q][k], py[q][k]) && ok[q];
                gains[q][k] = gainAt(pos, (float)((c[k].cx + .5) / CELL - .5), (float)((c[k].cy + .5) / CELL - .5));
            }
            return q;
        };
        for (int y = 0; y < bh; y++) for (int x = 0; x < bw; x++) {
            double cx, cy; toCanvas(X0 + x, Y0 + y, cx, cy);
            const Mix m = mixAt((float)((cx + .5) / CELL - .5), (float)((cy + .5) / CELL - .5));
            const float fx = (float)x / B, fy = (float)y / B;
            const float w4[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
            float sum[3] = {0, 0, 0}, total = 0;
            for (int k = 0; k < m.count; k++) {
                if (m.w[k] <= 0) continue;
                const int q = slot(m.f[k]);
                if (q < 0 || !ok[q]) continue;
                double sx = 0, sy = 0; float g[3] = {0, 0, 0}, rgb[3];
                for (int t = 0; t < 4; t++) { sx += w4[t] * px[q][t]; sy += w4[t] * py[q][t]; for (int z = 0; z < 3; z++) g[z] += w4[t] * gains[q][t][z]; }
                if (!fetch(m.f[k], (float)sx, (float)sy, rgb)) continue;
                for (int t = 0; t < 3; t++) sum[t] += m.w[k] * g[t] * rgb[t];
                total += m.w[k];
            }
            uint16_t* d = out + ((size_t)(Y0 + y - y0) * rep.width + X0 + x) * 3;
            for (int t = 0; t < 3; t++) d[t] = floatToHalf(total > 0 ? sum[t] / total : 0);
        }
    }

    void render(int y0, int rows, uint16_t* out) const {
        constexpr int B = 16;
        parallelFor((rows + B - 1) / B, o.threads, [&](int r) {
            const int Y = y0 + r * B, bh = std::min(B, y0 + rows - Y);
            for (int X = 0; X < rep.width; X += B) renderBlock(X, Y, std::min(B, rep.width - X), bh, y0, out);
        });
    }
};

Stitcher::Stitcher(std::vector<Frame> frames, Options options) : impl(new Impl) {
    impl->frames = std::move(frames); impl->o = options; impl->buildKernel();
}
Stitcher::~Stitcher() { delete impl; }
bool Stitcher::solve() { return impl->solve(); }
void Stitcher::render(int y0, int rows, uint16_t* rgb) const { impl->render(y0, rows, rgb); }
Vec3 Stitcher::rayAt(double x, double y) const {
    double cx, cy; impl->toCanvas(x, y, cx, cy);
    return unit(impl->worldAt(impl->uAt(cx), impl->vAt(cy)));
}
const Report& Stitcher::report() const { return impl->rep; }
const std::string& Stitcher::error() const { return impl->err; }

void resizeToFloat(const uint16_t* src, int w, int h, float* dst, int dw, int dh, int threads) {
    const double sx = (double)w / dw, sy = (double)h / dh;
    parallelFor(dh, threads, [&](int y) {
        const double y0 = y * sy, y1 = (y + 1) * sy;
        for (int x = 0; x < dw; x++) {
            float* d = dst + ((size_t)y * dw + x) * 3;
            if (w == dw && h == dh) { const uint16_t* s = src + ((size_t)y * w + x) * 3; for (int k = 0; k < 3; k++) d[k] = halfToFloat(s[k]); continue; }
            const double x0 = x * sx, x1 = (x + 1) * sx;
            double sum[3] = {0, 0, 0}, total = 0;
            for (int b = (int)y0; b < std::min<double>(h, std::ceil(y1 - 1e-9)); b++) for (int a = (int)x0; a < std::min<double>(w, std::ceil(x1 - 1e-9)); a++) {
                const double c = (std::min(x1, a + 1.0) - std::max(x0, (double)a)) * (std::min(y1, b + 1.0) - std::max(y0, (double)b));
                const uint16_t* s = src + ((size_t)b * w + a) * 3;
                for (int k = 0; k < 3; k++) sum[k] += c * halfToFloat(s[k]);
                total += c;
            }
            for (int k = 0; k < 3; k++) d[k] = (float)(sum[k] / total);
        }
    });
}

}  // namespace pano

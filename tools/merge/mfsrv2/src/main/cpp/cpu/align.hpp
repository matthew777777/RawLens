// SPDX-License-Identifier: Apache-2.0
// C++ twin of python/mfsrv2/align.py: 4-level block matching (two chains, noise-aware), ICA refinement, camera-motion
// prior (D45) and aperture-aware consensus (D43). Images in R; per-tile sums and 2x2 / 6x6 solves in double (they run
// on the CPU in every build, only a few thousand tiles).
#pragma once

#include "nodes.hpp"

#include <array>
#include <cstdlib>
#include <thread>
#include <functional>
#include <limits>
#include <numeric>

namespace mfsrv2::cpu {

struct AlignOptions {
    int T = 16;                       // finest tile, grey px
    bool zeroEdge = false;            // pure mode: zeros outside the image; otherwise such samples are dropped (D29)
    bool dual = true, exposure = true, noiseGate = true, cameraPrior = true, consensus = true, localPrior = true, grainPrior = true;   // localPrior: D98
    double consensusGate = 0.6;         // D102: px; 0 = plain pooling as before
    double grainOdds = 0.9;            // D101: the camera motion wins where the unblurred half-size residual is this much smaller
    double greyGain = 0;              // variance gain of the grey filter on white noise
    double a = 0, b = 0, floor = 0;   // noise model of the mosaic (one channel)
    std::array<double, 4> pyrGain{1, 1, 1, 1}, pyrCorr{1, 1, 1, 1};  // align.pyramid_noise: variance gain relative to level 0, correlation
};
constexpr int kLevels = 4;
constexpr int kFactor[3] = {2, 4, 4}, kNorm[4] = {1, 2, 2, 2};       // finest -> coarsest
inline int tileAt(int T, int level) { return level < 3 ? T : std::max(T / 2, 4); }

struct V2 { double x = 0, y = 0; };
struct M2 { double xx = 0, xy = 0, yy = 0; double trace() const { return xx + yy; } };  // symmetric
template <class A> struct Grid {
    int ny = 0, nx = 0;
    std::vector<A> v;
    Grid() = default;
    Grid(int y, int x) : ny(y), nx(x), v((size_t)y * x) {}
    A& at(int y, int x) { return v[(size_t)y * nx + x]; }
    const A& at(int y, int x) const { return v[(size_t)y * nx + x]; }
};
struct I2 { int x = 0, y = 0; bool operator==(const I2& o) const { return x == o.x && y == o.y; } };

inline void eig2(const M2& m, double& l1, double& l2, double& c, double& s) {  // l1 >= l2, (c, s) = direction of l1
    double d = 0.5 * (m.xx - m.yy), r = std::hypot(d, m.xy), t = 0.5 * std::atan2(m.xy, d);
    l1 = 0.5 * m.trace() + r, l2 = 0.5 * m.trace() - r, c = std::cos(t), s = std::sin(t);
}
inline M2 compose(double l1, double l2, double c, double s) { return {l1 * c * c + l2 * s * s, (l1 - l2) * c * s, l1 * s * s + l2 * c * c}; }
inline M2 pinv(const M2& m) {  // minimum-norm inverse, relative cut-off 1e-9 (numpy pinv)
    double l1, l2, c, s;
    eig2(m, l1, l2, c, s);
    double cut = 1e-9 * std::max(std::abs(l1), std::abs(l2));
    return compose(std::abs(l1) > cut ? 1 / l1 : 0, std::abs(l2) > cut ? 1 / l2 : 0, c, s);
}
inline V2 solve2(const M2& m, V2 b) {
    double d = m.xx * m.yy - m.xy * m.xy;
    return {(m.yy * b.x - m.xy * b.y) / d, (m.xx * b.y - m.xy * b.x) / d};
}
inline double normIsf(double p) {  // upper quantile of the standard normal, Newton on erfc
    double x = std::sqrt(-2 * std::log(p));
    for (int i = 0; i < 50; ++i) x += (0.5 * std::erfc(x / std::sqrt(2.0)) - p) / (std::exp(-0.5 * x * x) / std::sqrt(2 * M_PI));
    return x;
}
inline double medianInPlace(std::vector<double>& v) {   // median() without the copy (reorders v)
    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)n, v.end());
    double hi = v[n];
    return v.size() % 2 ? hi : 0.5 * (hi + *std::max_element(v.begin(), v.begin() + (ptrdiff_t)n));
}
inline double median(std::vector<double> v) {
    size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + (ptrdiff_t)n, v.end());
    double hi = v[n];
    return v.size() % 2 ? hi : 0.5 * (hi + *std::max_element(v.begin(), v.begin() + (ptrdiff_t)n));
}

// ---------------------------------------------------------------- pyramid
template <class R>
Img<R> gaussian(const Img<R>& g, double sigma, bool mirror = false) {  // scipy gaussian_filter: radius 4 sigma; border replicated or mirrored (cba|abc)
    int r = (int)(4 * sigma + 0.5);
    std::vector<double> k((size_t)r + 1);
    double sum = 0;
    for (int i = 0; i <= r; ++i) k[i] = std::exp(-0.5 * i * i / (sigma * sigma)), sum += i ? 2 * k[i] : k[i];
    for (auto& x : k) x /= sum;
    Img<R> a(g.h, g.w), b(g.h, g.w);
    auto at = [mirror](int i, int n) {
        if (!mirror) return std::clamp(i, 0, n - 1);
        while (i < 0 || i >= n) i = i < 0 ? -1 - i : 2 * n - 1 - i;
        return i;
    };
    rows(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x) {
            R s = R(k[0]) * g.at(y, x);
            for (int i = 1; i <= r; ++i) s += R(k[i]) * (g.at(at(y - i, g.h), x) + g.at(at(y + i, g.h), x));
            a.at(y, x) = s;
        }
    });
    rows(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x) {
            R s = R(k[0]) * a.at(y, x);
            for (int i = 1; i <= r; ++i) s += R(k[i]) * (a.at(y, at(x - i, g.w)) + a.at(y, at(x + i, g.w)));
            b.at(y, x) = s;
        }
    });
    return b;
}
template <class R>
Img<R> down(const Img<R>& g, int f) {
    Img<R> b = gaussian(g, 0.5 * f), o(g.h / f, g.w / f);
    rows(o.h, [&](int y) {
        for (int x = 0; x < o.w; ++x) {
            R s = 0;
            for (int j = 0; j < f; ++j)
                for (int i = 0; i < f; ++i) s += b.at(y * f + j, x * f + i);
            o.at(y, x) = s / R(f * f);
        }
    });
    return o;
}
template <class R> using Pyr = std::array<Img<R>, kLevels>;
template <class R>
Pyr<R> pyramid(const Img<R>& g) {
    Pyr<R> p;
    p[0] = g;
    for (int l = 1; l < kLevels; ++l) p[l] = down(p[l - 1], kFactor[l - 1]);
    return p;
}

// ---------------------------------------------------------------- tiles
struct Rect { int y0, y1, x0, x1; int count() const { return std::max(0, y1 - y0) * std::max(0, x1 - x0); } };
inline Rect tileRect(int ty, int tx, int n, int H, int W) { return {ty * n, std::min((ty + 1) * n, H), tx * n, std::min((tx + 1) * n, W)}; }
inline int tiles(int n, int t) { return (n + t - 1) / t; }

// Reference samples whose match is inside the moving image for every offset in [lo, hi]; none left -> the whole tile, edge-extended
inline Rect common(Rect t, I2 lo, I2 hi, int H, int W, bool zeroEdge) {
    if (zeroEdge) return t;
    Rect r{std::max(t.y0, -lo.y), std::min(t.y1, H - hi.y), std::max(t.x0, -lo.x), std::min(t.x1, W - hi.x)};
    return r.count() ? r : t;
}
template <class R>
double dist(const Img<R>& ref, const Img<R>& mov, const Rect& r, I2 u, int p, bool zeroEdge) {
    double s = 0;
    for (int y = r.y0; y < r.y1; ++y) {
        R row = 0;
        for (int x = r.x0; x < r.x1; ++x) {
            int my = y + u.y, mx = x + u.x;
            R m = zeroEdge && (my < 0 || mx < 0 || my >= mov.h || mx >= mov.w) ? R(0) : mov.clamped(my, mx);
            R d = std::abs(ref.at(y, x) - m);
            row += p == 2 ? d * d : d;
        }
        s += (double)row;
    }
    return s;
}

template <class R>
void gradients(const Img<R>& g, Img<R>& gx, Img<R>& gy) {  // central differences, one-sided at the border (numpy.gradient)
    gx = Img<R>(g.h, g.w), gy = Img<R>(g.h, g.w);
    rows(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x) {
            int a = std::max(x - 1, 0), b = std::min(x + 1, g.w - 1), c = std::max(y - 1, 0), d = std::min(y + 1, g.h - 1);
            gx.at(y, x) = (g.at(y, b) - g.at(y, a)) / R(b - a), gy.at(y, x) = (g.at(d, x) - g.at(c, x)) / R(d - c);
        }
    });
}
// Sum of grad grad^T per tile minus what noise alone adds, positive semi-definite
template <class R>
Grid<M2> tileHessian(const Img<R>& G, int T, const Img<R>& nv) {
    Img<R> gx, gy;
    gradients(G, gx, gy);
    Grid<M2> o(tiles(G.h, T), tiles(G.w, T));
    rows(o.ny, [&](int ty) {
        for (int tx = 0; tx < o.nx; ++tx) {
            Rect t = tileRect(ty, tx, T, G.h, G.w);
            double xx = 0, xy = 0, yy = 0, n = 0, l1, l2, c, s;
            for (int y = t.y0; y < t.y1; ++y)
                for (int x = t.x0; x < t.x1; ++x) {
                    double a = gx.at(y, x), b = gy.at(y, x);
                    xx += a * a, xy += a * b, yy += b * b, n += 0.5 * nv.at(y, x);
                }
            eig2({xx - n, xy, yy - n}, l1, l2, c, s);
            o.at(ty, tx) = compose(std::max(l1, 0.0), std::max(l2, 0.0), c, s);
        }
    });
    return o;
}

// ---------------------------------------------------------------- N8
struct LevelNoise { Grid<double> s2, g2; double corr = 1; };  // per tile: noise variance per sample, sum |grad|^2 beyond noise
using PyrNoise = std::array<LevelNoise, kLevels>;

template <class R>
Img<R> greyNoise(const Img<R>& G, const AlignOptions& o) {
    Img<R> v(G.h, G.w);
    for (size_t i = 0; i < v.v.size(); ++i) v.v[i] = std::max(R(o.a) * G.v[i] + R(o.b), R(o.floor)) * R(o.greyGain);
    return v;
}
template <class R>
PyrNoise pyramidNoise(const Pyr<R>& ref, const Img<R>& nv, const AlignOptions& o) {
    PyrNoise p;
    Img<R> v = nv;
    for (int l = 0; l < kLevels; ++l) {
        if (l) v = down(v, kFactor[l - 1]);
        Img<R> s = v;
        for (auto& x : s.v) x *= R(o.pyrGain[l]);
        const int n = tileAt(o.T, l);
        Grid<M2> h = tileHessian(ref[l], n, s);
        p[l].corr = o.pyrCorr[l], p[l].s2 = p[l].g2 = Grid<double>(h.ny, h.nx);
        for (int ty = 0; ty < h.ny; ++ty)
            for (int tx = 0; tx < h.nx; ++tx) {
                Rect t = tileRect(ty, tx, n, s.h, s.w);
                double m = 0;
                for (int y = t.y0; y < t.y1; ++y)
                    for (int x = t.x0; x < t.x1; ++x) m += s.at(y, x);
                p[l].s2.at(ty, tx) = m / t.count(), p[l].g2.at(ty, tx) = h.at(ty, tx).trace();
            }
    }
    return p;
}

// D47: of the candidates the noise cannot tell from the best one, the closest to the prediction u0
inline int nearestPlausible(const std::vector<double>& D, const std::vector<I2>& U, I2 u0, int n, double s2, double corr, int p, double g2, double quantile) {
    double best = *std::min_element(D.begin(), D.end()), nn = std::max(n, 1), var, sub;
    if (p == 2) {
        double m = std::max(best / nn - 2 * s2, 0.0);
        var = corr * n * (12 * s2 * s2 + 8 * s2 * m), sub = g2 / 12;
    } else {
        var = corr * n * 2 * s2, sub = std::sqrt(2 / M_PI) * nn * (std::sqrt(2 * s2 + g2 / 12 / nn) - std::sqrt(2 * s2));
    }
    double lim = best + sub + quantile * std::sqrt(var), dk = 0;
    long nk = std::numeric_limits<long>::max();
    int k = 0;
    for (size_t i = 0; i < D.size(); ++i) {
        if (D[i] > lim) continue;
        long dx = U[i].x - u0.x, dy = U[i].y - u0.y, d2 = dx * dx + dy * dy;
        if (d2 < nk || (d2 == nk && D[i] < dk)) nk = d2, dk = D[i], k = (int)i;
    }
    return k;
}

template <class R>
Grid<I2> blockMatch(const Pyr<R>& ref, const Pyr<R>& mov, const AlignOptions& o, const std::array<int, 4>& radius, const PyrNoise* noise) {
    Grid<I2> u;
    const double q3 = normIsf(0.01 / 3);
    for (int l = kLevels - 1; l >= 0; --l) {
        const Img<R>&A = ref[l], &B = mov[l];
        const int n = tileAt(o.T, l), r = radius[l], K = (2 * r + 1) * (2 * r + 1);
        const double qk = normIsf(0.01 / K);
        Grid<I2> v(tiles(A.h, n), tiles(A.w, n)), prev = u;
        rows(v.ny, [&](int ty) {
            std::vector<double> D;
            std::vector<I2> U;
            for (int tx = 0; tx < v.nx; ++tx) {
                const Rect t = tileRect(ty, tx, n, A.h, A.w);
                I2 u0;
                if (l < kLevels - 1) {  // 3 candidates: the coarse tile containing this one and its nearest neighbours in y and x
                    const int f = kFactor[l], pn = tileAt(o.T, l + 1);
                    auto coarse = [&](int i, int np, int& c, int& nb) {
                        double z = ((i * n + (n - 1) / 2.0) - (f - 1) / 2.0) / f;
                        c = std::clamp((int)std::floor((z + 0.5) / pn), 0, np - 1);
                        nb = std::clamp(c + (z - (c * pn + (pn - 1) / 2.0) >= 0 ? 1 : -1), 0, np - 1);
                    };
                    int cy, cx, ny, nx;
                    coarse(ty, prev.ny, cy, ny), coarse(tx, prev.nx, cx, nx);
                    U = {prev.at(cy, cx), prev.at(ny, cx), prev.at(cy, nx)};
                    I2 lo{1 << 30, 1 << 30}, hi{-(1 << 30), -(1 << 30)};
                    for (auto& c : U) c.x *= f, c.y *= f, lo = {std::min(lo.x, c.x), std::min(lo.y, c.y)}, hi = {std::max(hi.x, c.x), std::max(hi.y, c.y)};
                    Rect q = common(t, lo, hi, B.h, B.w, o.zeroEdge);
                    D.clear();
                    for (auto c : U) D.push_back(dist(A, B, q, c, 1, o.zeroEdge));
                    int k = noise ? nearestPlausible(D, U, U[0], q.count(), (*noise)[l].s2.at(ty, tx), (*noise)[l].corr, 1, (*noise)[l].g2.at(ty, tx), q3)
                                  : (int)(std::min_element(D.begin(), D.end()) - D.begin());
                    u0 = U[k];
                }
                Rect q = common(t, {u0.x - r, u0.y - r}, {u0.x + r, u0.y + r}, B.h, B.w, o.zeroEdge);
                D.clear(), U.clear();
                for (int dy = -r; dy <= r; ++dy)
                    for (int dx = -r; dx <= r; ++dx) U.push_back({u0.x + dx, u0.y + dy}), D.push_back(dist(A, B, q, U.back(), kNorm[l], o.zeroEdge));
                int k = K / 2;  // zero innovation wins ties
                if (noise && l)  // the finest search is a plain minimum (D47)
                    k = nearestPlausible(D, U, u0, q.count(), (*noise)[l].s2.at(ty, tx), (*noise)[l].corr, kNorm[l], (*noise)[l].g2.at(ty, tx), qk);
                else
                    for (int i = 0; i < K; ++i) if (D[i] < D[k]) k = i;
                v.at(ty, tx) = U[k];
            }
        });
        u = v;
    }
    return u;
}

// ---------------------------------------------------------------- N9
template <class R>
struct Cubic {  // Keys a = -0.5 at p + v for integer p: the weights are the same for a whole tile
    int ix, iy;
    R wx[4], wy[4];
    explicit Cubic(V2 v) {
        ix = (int)std::floor(v.x), iy = (int)std::floor(v.y);
        set(R(v.x - ix), wx), set(R(v.y - iy), wy);
    }
    static void set(R t, R w[4]) {
        auto near = [](R x) { return R(1.5) * x * x * x - R(2.5) * x * x + 1; };
        auto far = [](R x) { return R(-0.5) * x * x * x + R(2.5) * x * x - 4 * x + 2; };
        w[0] = far(1 + t), w[1] = near(t), w[2] = near(1 - t), w[3] = far(2 - t);
    }
    R at(const Img<R>& g, int y, int x, bool zeroEdge) const {
        R s = 0;
        for (int j = 0; j < 4; ++j) {
            R row = 0;
            for (int i = 0; i < 4; ++i) {
                int yy = y + iy + j - 1, xx = x + ix + i - 1;
                if (zeroEdge && (yy < 0 || xx < 0 || yy >= g.h || xx >= g.w)) continue;
                row += wx[i] * g.clamped(yy, xx);
            }
            s += wy[j] * row;
        }
        return s;
    }
};
inline Rect inside(Rect t, V2 v, int H, int W) {  // samples with 0 <= y + v <= H - 1
    return {std::max(t.y0, (int)std::ceil(-v.y)), std::min(t.y1, (int)std::floor(H - 1 - v.y) + 1),
            std::max(t.x0, (int)std::ceil(-v.x)), std::min(t.x1, (int)std::floor(W - 1 - v.x) + 1)};
}

template <class R>
Grid<V2> ica(const Img<R>& G1, const Img<R>& gx, const Img<R>& gy, const Img<R>& Gn, const AlignOptions& o, const Grid<I2>& u, int iters = 3) {
    Grid<V2> v(u.ny, u.nx);
    rows(u.ny, [&](int ty) {
        for (int tx = 0; tx < u.nx; ++tx) {
            const Rect t = tileRect(ty, tx, o.T, G1.h, G1.w);
            V2 p{(double)u.at(ty, tx).x, (double)u.at(ty, tx).y};
            for (int it = 0; it < iters; ++it) {
                Rect q = o.zeroEdge ? t : inside(t, p, Gn.h, Gn.w);
                Cubic<R> c(p);
                M2 h;
                V2 b;
                for (int y = q.y0; y < q.y1; ++y)
                    for (int x = q.x0; x < q.x1; ++x) {
                        double e = (double)(c.at(Gn, y, x, o.zeroEdge) - G1.at(y, x)), a = gx.at(y, x), d = gy.at(y, x);
                        h.xx += a * a, h.xy += a * d, h.yy += d * d, b.x += a * e, b.y += d * e;
                    }
                if (h.trace() <= 0) break;  // no gradient: the vector stays
                M2 i = pinv(h);
                p.x -= i.xx * b.x + i.xy * b.y, p.y -= i.xy * b.x + i.yy * b.y;
            }
            v.at(ty, tx) = p;
        }
    });
    return v;
}

// Per tile l1 residual of two sub-pixel fields on their common in-image samples
template <class R>
void warpL1(const Img<R>& G1, const Img<R>& Gn, const AlignOptions& o, const Grid<V2>& a, const Grid<V2>& b, Grid<double>& da, Grid<double>& db, Grid<int>* cnt = nullptr) {
    da = db = Grid<double>(a.ny, a.nx);
    if (cnt) *cnt = Grid<int>(a.ny, a.nx);
    rows(a.ny, [&](int ty) {
        for (int tx = 0; tx < a.nx; ++tx) {
            Rect t = tileRect(ty, tx, o.T, G1.h, G1.w), q = t;
            if (!o.zeroEdge) {
                q = inside(inside(t, a.at(ty, tx), Gn.h, Gn.w), b.at(ty, tx), Gn.h, Gn.w);
                if (!q.count()) q = t;
            }
            Cubic<R> ca(a.at(ty, tx)), cb(b.at(ty, tx));
            for (int y = q.y0; y < q.y1; ++y)
                for (int x = q.x0; x < q.x1; ++x) {
                    R r = G1.at(y, x);
                    da.at(ty, tx) += std::abs(ca.at(Gn, y, x, o.zeroEdge) - r), db.at(ty, tx) += std::abs(cb.at(Gn, y, x, o.zeroEdge) - r);
                }
            if (cnt) cnt->at(ty, tx) = t.count();
        }
    });
}

template <class R>
double exposureGain(const Img<R>& a, const Img<R>& b, int T) {
    std::vector<double> q;
    for (int ty = 0; ty < a.h / T; ++ty)
        for (int tx = 0; tx < a.w / T; ++tx) {
            double s = 0, t = 0;
            for (int y = ty * T; y < (ty + 1) * T; ++y)
                for (int x = tx * T; x < (tx + 1) * T; ++x) s += a.at(y, x), t += b.at(y, x);
            if (s > 0 && t > 0) q.push_back(t / s);
        }
    return q.size() >= 4 ? median(q) : 1.0;
}

// ---------------------------------------------------------------- D45, D43 (tile grid only)
inline Grid<M2> precision(const Grid<M2>& H, double noiseMean, double eps = 0.05) {
    Grid<M2> o = H;
    for (auto& m : o.v) {
        double k = 1 / (noiseMean + eps * eps * m.trace() + 1e-30);
        m.xx *= k, m.xy *= k, m.yy *= k;
    }
    return o;
}
// Speed (same system and steps): the 6 x 6 normal matrix is sum w A (x) phi phi^T with phi = (1, x, y) (18 + 6 running sums per tile
// instead of the dense product), and the per-tile passes run on up to 4 threads over contiguous chunks whose partial sums are added
// in chunk order (deterministic). 48 k tiles x 10 iterations took 45 ms a frame on the phone's CPU, idle GPU meanwhile.
inline Grid<V2> globalAffine(const Grid<V2>& v, const Grid<M2>& A, int iters = 10) {
    const size_t N = v.v.size();
    std::vector<double> w(N, 1.0), m2(N), seen;
    std::vector<size_t> used;                       // tiles with information: the median runs over these
    for (size_t i = 0; i < N; ++i) if (A.v[i].trace() > 0) used.push_back(i);
    seen.resize(used.size());
    Grid<V2> g(v.ny, v.nx);
    auto X = [&](size_t i) { return V2{(double)(i % v.nx) - (v.nx - 1) / 2.0, (double)(i / v.nx) - (v.ny - 1) / 2.0}; };
    static const int Tmax = std::getenv("MFSRV2_AFFINE_T") ? std::max(std::atoi(std::getenv("MFSRV2_AFFINE_T")), 1) : 1;   // threads lost on the phone (spawn + contention)
    const int T = (int)std::min<size_t>(std::min((unsigned)Tmax, std::max(1u, std::thread::hardware_concurrency())), std::max<size_t>(N / 4096, 1));
    auto chunks = [&](size_t n, const std::function<void(int, size_t, size_t)>& f) {
        std::vector<std::thread> th;
        for (int t = 1; t < T; ++t) th.emplace_back([&, t] { f(t, n * t / T, n * (t + 1) / T); });
        f(0, 0, n / T);
        for (auto& x : th) x.join();
    };
    struct Sums { double Sxx[6] = {}, Sxy[6] = {}, Syy[6] = {}, Rx[3] = {}, Ry[3] = {}; };
    std::vector<Sums> part((size_t)T);
    for (int it = 0; it < iters; ++it) {
        chunks(N, [&](int t, size_t i0, size_t i1) {
            Sums s;                                  // phi products: 1, x, y, xx, xy, yy
            for (size_t i = i0; i < i1; ++i) {
                const V2 x = X(i);
                const M2& a = A.v[i];
                const double pp[6] = {1, x.x, x.y, x.x * x.x, x.x * x.y, x.y * x.y}, ph[3] = {1, x.x, x.y};
                const double axx = w[i] * a.xx, axy = w[i] * a.xy, ayy = w[i] * a.yy;
                for (int k = 0; k < 6; ++k) s.Sxx[k] += axx * pp[k], s.Sxy[k] += axy * pp[k], s.Syy[k] += ayy * pp[k];
                const double bx = axx * v.v[i].x + axy * v.v[i].y, by = axy * v.v[i].x + ayy * v.v[i].y;
                for (int k = 0; k < 3; ++k) s.Rx[k] += bx * ph[k], s.Ry[k] += by * ph[k];
            }
            part[(size_t)t] = s;
        });
        Sums s;
        for (const Sums& q : part) {
            for (int k = 0; k < 6; ++k) s.Sxx[k] += q.Sxx[k], s.Sxy[k] += q.Sxy[k], s.Syy[k] += q.Syy[k];
            for (int k = 0; k < 3; ++k) s.Rx[k] += q.Rx[k], s.Ry[k] += q.Ry[k];
        }
        double M[6][7] = {};  // parameters tx, ty, m00, m01, m10, m11
        const int xp[3] = {0, 2, 3}, yp[3] = {1, 4, 5}, pk[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                M[xp[i]][xp[j]] = s.Sxx[pk[i][j]], M[yp[i]][yp[j]] = s.Syy[pk[i][j]];
                M[xp[i]][yp[j]] = M[yp[j]][xp[i]] = s.Sxy[pk[i][j]];
            }
            M[xp[i]][6] = s.Rx[i], M[yp[i]][6] = s.Ry[i];
        }
        for (int r = 0; r < 6; ++r) M[r][r] += 1e-9;
        for (int c = 0; c < 6; ++c) {  // Gauss-Jordan with row pivoting
            int p = c;
            for (int r = c + 1; r < 6; ++r) if (std::abs(M[r][c]) > std::abs(M[p][c])) p = r;
            std::swap(M[c], M[p]);
            for (int r = 0; r < 6; ++r) {
                if (r == c) continue;
                double k = M[r][c] / M[c][c];
                for (int j = c; j < 7; ++j) M[r][j] -= k * M[c][j];
            }
        }
        double th[6];
        for (int r = 0; r < 6; ++r) th[r] = M[r][6] / M[r][r];
        chunks(N, [&](int, size_t i0, size_t i1) {
            for (size_t i = i0; i < i1; ++i) {
                const V2 x = X(i);
                g.v[i] = {th[0] + th[2] * x.x + th[3] * x.y, th[1] + th[4] * x.x + th[5] * x.y};
                double ex = v.v[i].x - g.v[i].x, ey = v.v[i].y - g.v[i].y;
                const M2& a = A.v[i];
                m2[i] = ex * ex * a.xx + 2 * ex * ey * a.xy + ey * ey * a.yy;
            }
        });
        for (size_t j = 0; j < used.size(); ++j) seen[j] = m2[used[j]];
        double sc = 4 * std::max(seen.empty() ? 1.0 : medianInPlace(seen), 1.0);
        for (size_t i = 0; i < N; ++i) w[i] = 1 / (1 + m2[i] / sc);
    }
    return g;
}
// D98: the motion most of the textured tiles around agree on (python/mfsrv2/align.py local_motion). Start = the camera model, then a robust
// weighted mean over the 24 tiles at offsets -4, -2, 0, 2, 4 with a shrinking scale. support = share of their weight that agrees with it.
inline Grid<double> voteWeight(const Grid<M2>& A) {
    Grid<double> w(A.ny, A.nx);
    for (size_t i = 0; i < w.v.size(); ++i) {              // smaller eigenvalue: a straight edge sees one direction only and slides along the other
        const M2& a = A.v[i];
        w.v[i] = std::max(0.5 * (a.trace() - std::hypot(a.xx - a.yy, 2 * a.xy)), 0.0);
    }
    std::vector<double> t = w.v;
    const size_t k = (size_t)(0.8 * (double)(t.size() - 1));
    std::nth_element(t.begin(), t.begin() + (long)k, t.end());
    for (double& x : w.v) x = std::min(x, t[k]);
    return w;
}
inline void localMotion(const Grid<V2>& v, const Grid<double>& w, const Grid<V2>& model, Grid<V2>& m, Grid<double>& support) {
    static const double sc[4] = {1.0, 0.5, 0.3, 0.3};
    const int ny = v.ny, nx = v.nx;
    m = model, support = Grid<double>(ny, nx);
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            double vx[24], vy[24], vw[24], sum = 0;
            int n = 0;
            for (int j = -4; j <= 4; j += 2)
                for (int i = -4; i <= 4; i += 2) {
                    if ((!i && !j) || y + j < 0 || y + j >= ny || x + i < 0 || x + i >= nx) continue;
                    const V2& u = v.at(y + j, x + i);
                    vx[n] = u.x, vy[n] = u.y, sum += vw[n++] = w.at(y + j, x + i);
                }
            V2 c = m.at(y, x);
            double sup = 0;
            for (int it = 0; it < 4 && sum > 0; ++it) {
                double a = 0, b = 0, d = 0;
                const double k = 1 / (sc[it] * sc[it]);
                for (int q = 0; q < n; ++q) {
                    const double ex = vx[q] - c.x, ey = vy[q] - c.y, t = vw[q] / (1 + (ex * ex + ey * ey) * k);
                    a += t * vx[q], b += t * vy[q], d += t;
                }
                c = {a / d, b / d}, sup = d / sum;
            }
            m.at(y, x) = c, support.at(y, x) = sup;
        }
}
constexpr double kGrainJump = 1.5;                        // D101: px from the camera motion before grain is compared
constexpr double kVoteSupport = 0.25, kVoteOdds = 0.6, kVoteJump = 1.5;   // D98: support needed; ln residual ratio per unit of support a tile's own vector must win by; px, shorter
// differences are no period jump
// The vector a tile is compared with, and by what factor its own residual must be smaller: the local motion where enough tiles agree, else the camera model.
inline Grid<double> priorCandidate(const Grid<V2>& v, const Grid<double>& w, Grid<V2>& m) {
    Grid<V2> l;
    Grid<double> f;
    localMotion(v, w, m, l, f);
    for (size_t i = 0; i < f.v.size(); ++i) {
        if (f.v[i] >= kVoteSupport && std::hypot(v.v[i].x - l.v[i].x, v.v[i].y - l.v[i].y) > kVoteJump) m.v[i] = l.v[i], f.v[i] = std::exp(kVoteOdds * f.v[i]);
        else f.v[i] = 1.0;
    }
    return f;
}
template <class R>
Grid<V2> cameraPrior(const Img<R>& blur1, const Img<R>& Gn, const AlignOptions& o, const Grid<V2>& v, const Grid<M2>& A) {
    Grid<V2> g = globalAffine(v, A), out = v;
    Grid<double> ro, rg, fac(v.ny, v.nx);
    if (o.localPrior) fac = priorCandidate(v, voteWeight(A), g);
    else std::fill(fac.v.begin(), fac.v.end(), 1.0);
    warpL1(blur1, gaussian(Gn, 3.0, true), o, v, g, ro, rg);
    for (size_t i = 0; i < v.v.size(); ++i)
        if (std::hypot(v.v[i].x - g.v[i].x, v.v[i].y - g.v[i].y) > 0.5 && rg.v[i] < fac.v[i] * ro.v[i]) out.v[i] = g.v[i];
    return out;
}
inline Grid<V2> consensus(const Grid<V2>& v0, const Grid<M2>& A, double smooth = 0.1, double far = 4.0, int iters = 40, double gate = 0) {
    const int ny = v0.ny, nx = v0.nx;
    // D102: weight of a neighbour's vector u for tile i: small where u contradicts what the tile can see itself. gate = px: a tile's own
    // vector is never trusted better than that (aliasing), so sub-pixel corrections pass; along a straight edge (unobserved) everything passes.
    auto agree = [&](size_t i, const V2& u) {
        if (!(gate > 0)) return 1.0;
        const M2& a = A.v[i];
        const double dx = u.x - v0.v[i].x, dy = u.y - v0.v[i].y, c = 1 / (1 + gate * gate * (a.xx + a.yy)), e = c * (a.xx * dx * dx + 2 * a.xy * dx * dy + a.yy * dy * dy) / 9;
        return 1 / (1 + e * e);
    };
    Grid<V2> b(ny, nx), v(ny, nx), n(ny, nx);
    for (size_t i = 0; i < b.v.size(); ++i) b.v[i] = {A.v[i].xx * v0.v[i].x + A.v[i].xy * v0.v[i].y, A.v[i].xy * v0.v[i].x + A.v[i].yy * v0.v[i].y};
    const double k = 1 / (far * far);
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {  // start: pooled least squares over 5 x 5 tiles
            M2 m{k, 0, k};
            V2 q;
            for (int j = std::max(y - 2, 0); j <= std::min(y + 2, ny - 1); ++j)
                for (int i = std::max(x - 2, 0); i <= std::min(x + 2, nx - 1); ++i)
                {
                    const double w = agree((size_t)y * nx + x, v0.at(j, i));
                    m.xx += w * A.at(j, i).xx, m.xy += w * A.at(j, i).xy, m.yy += w * A.at(j, i).yy, q.x += w * b.at(j, i).x, q.y += w * b.at(j, i).y;
                }
            v.at(y, x) = solve2(m, q);
        }
    // Inside the picture the eight neighbours' weights are computed together (the compiler makes vectors of them); sums keep their order, so
    // the result is the plain loop's. cc: the constant part of agree().
    const bool gated = gate > 0;
    std::vector<double> cc(gated ? v0.v.size() : 0);
    for (size_t i = 0; i < cc.size(); ++i) cc[i] = 1 / (1 + gate * gate * (A.v[i].xx + A.v[i].yy));
    const ptrdiff_t at8[8] = {-nx - 1, -nx, -nx + 1, -1, 1, nx - 1, nx, nx + 1};
    const double ss = smooth * smooth, s9 = 9 * smooth * smooth;
    auto inside = [&](size_t i) {
        const M2 a = A.v[i];
        const V2 c = v.v[i], o = v0.v[i];
        double ux[8], uy[8], w[8];
        for (int e = 0; e < 8; ++e) ux[e] = v.v[(size_t)((ptrdiff_t)i + at8[e])].x, uy[e] = v.v[(size_t)((ptrdiff_t)i + at8[e])].y;
        for (int e = 0; e < 8; ++e) {
            double d2 = (ux[e] - c.x) * (ux[e] - c.x) + (uy[e] - c.y) * (uy[e] - c.y);
            w[e] = 1 / (ss * (1 + d2 / s9));
        }
        if (gated) {
            const double g = cc[i];
            for (int e = 0; e < 8; ++e) {
                const double dx = ux[e] - o.x, dy = uy[e] - o.y, f = g * (a.xx * dx * dx + 2 * a.xy * dx * dy + a.yy * dy * dy) / 9;
                w[e] *= 1 / (1 + f * f);
            }
        }
        M2 m = a;
        m.xx += k, m.yy += k;
        V2 q = b.v[i];
        for (int e = 0; e < 8; ++e) m.xx += w[e], m.yy += w[e], q.x += w[e] * ux[e], q.y += w[e] * uy[e];
        V2 s = solve2(m, q);
        n.v[i] = {0.5 * c.x + 0.5 * s.x, 0.5 * c.y + 0.5 * s.y};
    };
    for (int it = 0; it < iters; ++it) {
        for (int y = 0; y < ny; ++y)
            for (int x = 0; x < nx; ++x) {
                if (y && x && y + 1 < ny && x + 1 < nx) { inside((size_t)y * nx + x); continue; }
                M2 m = A.at(y, x);
                m.xx += k, m.yy += k;
                V2 q = b.at(y, x), c = v.at(y, x);
                for (int j = std::max(y - 1, 0); j <= std::min(y + 1, ny - 1); ++j)
                    for (int i = std::max(x - 1, 0); i <= std::min(x + 1, nx - 1); ++i) {
                        if (j == y && i == x) continue;
                        V2 u = v.at(j, i);
                        double d2 = (u.x - c.x) * (u.x - c.x) + (u.y - c.y) * (u.y - c.y);
                        double w = 1 / (smooth * smooth * (1 + d2 / (9 * smooth * smooth)));
                        w *= agree((size_t)y * nx + x, u);
                        m.xx += w, m.yy += w, q.x += w * u.x, q.y += w * u.y;
                    }
                V2 s = solve2(m, q);
                n.at(y, x) = {0.5 * c.x + 0.5 * s.x, 0.5 * c.y + 0.5 * s.y};
            }
        std::swap(v, n);
    }
    return v;
}

// ---------------------------------------------------------------- whole alignment
template <class R>
struct RefAlign {  // once per burst
    Img<R> G, gx, gy, blur;
    Pyr<R> pyr;
    PyrNoise noise;
    Grid<M2> A;  // precision of each tile's vector
    RefAlign(const Img<R>& g, const AlignOptions& o) : G(g), pyr(pyramid(g)) {
        gradients(G, gx, gy);
        if (!o.noiseGate && !o.cameraPrior && !o.consensus) return;
        Img<R> nv = greyNoise(G, o);
        if (o.noiseGate) noise = pyramidNoise(pyr, nv, o);
        double m = 0;
        for (auto x : nv.v) m += x;
        A = precision(tileHessian(G, o.T, nv), m / nv.v.size());
        if (o.cameraPrior) blur = gaussian(G, 3.0, true);
    }
};
struct FrameFlow { Grid<I2> bm; Grid<V2> ica, flow; double gain = 1; };

template <class R>
FrameFlow alignFrame(const RefAlign<R>& ref, Img<R> Gn, const AlignOptions& o) {
    FrameFlow f;
    if (o.exposure) f.gain = exposureGain(ref.G, Gn, std::max(o.T, 16));
    if (f.gain != 1) for (auto& x : Gn.v) x /= R(f.gain);
    Pyr<R> mov = pyramid(Gn);
    const PyrNoise* nz = o.noiseGate ? &ref.noise : nullptr;
    const std::array<int, 4> wide{4, 4, 4, 4}, near{4, 1, 1, 1};
    f.bm = blockMatch(ref.pyr, mov, o, o.dual ? near : wide, nz);
    f.ica = ica(ref.G, ref.gx, ref.gy, Gn, o, f.bm);
    if (o.dual) {  // the far chain, decided after refinement (D35); it must win beyond the noise (D47)
        Grid<I2> ua = blockMatch(ref.pyr, mov, o, wide, nz);
        if (!(ua.v == f.bm.v)) {
            Grid<V2> va = ica(ref.G, ref.gx, ref.gy, Gn, o, ua);
            Grid<double> ra, rb;
            Grid<int> cnt;
            warpL1(ref.G, Gn, o, va, f.ica, ra, rb, &cnt);
            const double q = normIsf(0.01);
            for (size_t i = 0; i < ua.v.size(); ++i) {
                double m = nz ? q * std::sqrt((*nz)[0].corr * cnt.v[i] * 2 * (*nz)[0].s2.v[i]) : 0;
                if (ra.v[i] < rb.v[i] - m) f.bm.v[i] = ua.v[i], f.ica.v[i] = va.v[i];
            }
        }
    }
    f.flow = f.ica;
    if (o.cameraPrior) f.flow = cameraPrior(ref.blur, Gn, o, f.flow, ref.A);
    if (o.consensus) f.flow = consensus(f.flow, ref.A, 0.1, 4.0, 40, o.consensusGate);
    return f;
}

}  // namespace mfsrv2::cpu

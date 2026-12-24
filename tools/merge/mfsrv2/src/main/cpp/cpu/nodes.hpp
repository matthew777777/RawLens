// SPDX-License-Identifier: Apache-2.0
// C++ twins of the Python reference nodes (python/mfsrv2/*.py). Templated on the number type: double must reproduce the
// Python draft to rounding, float shows what FP32 alone costs before any GPU is involved. Correctness first, no tuning.
#pragma once

#include "../mfsrv2_params.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <thread>
#include <vector>

namespace mfsrv2::cpu {

template <class R>
struct Img {
    int h = 0, w = 0, c = 1;
    std::vector<R> v;
    Img() = default;
    Img(int h_, int w_, int c_ = 1, R fill = R(0)) : h(h_), w(w_), c(c_), v((size_t)h_ * w_ * c_, fill) {}
    R& at(int y, int x, int k = 0) { return v[((size_t)y * w + x) * c + k]; }
    const R& at(int y, int x, int k = 0) const { return v[((size_t)y * w + x) * c + k]; }
    const R& clamped(int y, int x, int k = 0) const { return at(std::clamp(y, 0, h - 1), std::clamp(x, 0, w - 1), k); }
};

inline void rows(int n, const std::function<void(int)>& f) {
    unsigned t = std::min(4u, std::max(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned i = 0; i < t; ++i)
        th.emplace_back([=, &f] { for (int y = (int)i; y < n; y += (int)t) f(y); });
    for (auto& x : th) x.join();
}

// ---------------------------------------------------------------- coordinates (coords.py)
// A position is kept as whole pixel p + small offset o: p + o as one float loses 2e-4 px at x = 4000, which moves samples
// and can even pick another 3x3 window.
template <class R> R outOffset(int u, int s) { return (R(u % s) + R(0.5)) / R(s) - R(0.5); }   // output u -> raw u / s + this
template <class R> void toQuad(int p, R o, int& q, R& f) {  // raw p + o -> quad coordinate q + f, f in [0, 1)
    f = (o + R(p & 1) - R(0.5)) * R(0.5);
    R fl = std::floor(f);
    q = (p >> 1) + (int)fl, f -= fl;
}

// ---------------------------------------------------------------- N1
template <class R>
Img<R> normalize(const std::vector<uint16_t>& raw, int h, int w, const double black[4], double white) {
    Img<R> o(h, w);
    rows(h, [&](int y) {
        for (int x = 0; x < w; ++x) {
            R b = R(black[2 * (y & 1) + (x & 1)]);
            o.at(y, x) = (R(raw[(size_t)y * w + x]) - b) / (R(white) - b);
        }
    });
    return o;
}

// ---------------------------------------------------------------- N7: separable half-band FIR, mirrored border
inline void halfbandTaps(double h[3]) {  // taps at +-1, +-3, +-5; the centre is 1/2, even taps are 0
    double sum = 0;
    for (int i = 0; i < 3; ++i) {
        double k = 2 * i + 1, x = k / 2.0;
        h[i] = 0.5 * std::sin(M_PI * x) / (M_PI * x) * (0.5 + 0.5 * std::cos(M_PI * k / 6.0));
        sum += 2 * h[i];
    }
    for (int i = 0; i < 3; ++i) h[i] *= 0.5 / sum;
}
inline int mirror(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }

template <class R>
Img<R> greyFir(const Img<R>& J) {
    double t[3];
    halfbandTaps(t);
    Img<R> a(J.h, J.w), b(J.h, J.w);
    rows(J.h, [&](int y) {
        for (int x = 0; x < J.w; ++x) {
            R s = R(0.5) * J.at(y, x);
            for (int i = 0; i < 3; ++i)
                s += R(t[i]) * (J.at(mirror(y - 2 * i - 1, J.h), x) + J.at(mirror(y + 2 * i + 1, J.h), x));
            a.at(y, x) = s;
        }
    });
    rows(J.h, [&](int y) {
        for (int x = 0; x < J.w; ++x) {
            R s = R(0.5) * a.at(y, x);
            for (int i = 0; i < 3; ++i)
                s += R(t[i]) * (a.at(y, mirror(x - 2 * i - 1, J.w)) + a.at(y, mirror(x + 2 * i + 1, J.w)));
            b.at(y, x) = s;
        }
    });
    return b;
}

// ---------------------------------------------------------------- N6
// GAT(j) - GAT(j0), j0 = 0 unless c < 0: (2 / a) sqrt(a j + c) without the difference of two huge numbers when a is small (and a = 0 included).
// Only gradients of it are used, so the constant per channel does not matter.
template <class R>
R gat0(R j, R a, R b) {
    R c = R(0.375) * a * a + b, lo = a > 0 ? -c / a : R(-1e30), j0 = std::max(lo, R(0));  // c < 0: the root is clamped below lo
    j = std::max(j, lo);
    return R(2) * (j - j0) / std::max(std::sqrt(a > 0 ? a * (j - lo) : c) + std::sqrt(std::max(c, R(0))), R(1e-20));
}
template <class R>
Img<R> gatRggb(const Img<R>& J, const double a[3], const double b[3]) {
    Img<R> o(J.h, J.w);
    rows(J.h, [&](int y) {
        for (int x = 0; x < J.w; ++x) {
            int c = (x & 1) + (y & 1);
            o.at(y, x) = gat0(J.at(y, x), R(a[c]), R(b[c]));
        }
    });
    return o;
}

// ---------------------------------------------------------------- N10 + N11 (threshold law, IPOL Eq.15)
template <class R>
Img<R> kernelMap(const Img<R>& Z, const Push& p) {
    const int H = Z.h / 2, W = Z.w / 2;
    Img<R> G(H, W), o(H, W, 3);
    rows(H, [&](int y) {
        for (int x = 0; x < W; ++x)
            G.at(y, x) = R(0.25) * (Z.at(2 * y, 2 * x) + Z.at(2 * y, 2 * x + 1) + Z.at(2 * y + 1, 2 * x) + Z.at(2 * y + 1, 2 * x + 1));
    });
    rows(H, [&](int y) {
        for (int x = 0; x < W; ++x) {
            R xx = 0, xy = 0, yy = 0;
            int n = 0;
            for (int j = -1; j <= 0; ++j)
                for (int i = -1; i <= 0; ++i) {  // the four pixel corners; outside ones are skipped, the sum rescaled (D36)
                    int y0 = y + j, x0 = x + i;
                    if (y0 < 0 || x0 < 0 || y0 + 1 >= H || x0 + 1 >= W) continue;
                    R a = G.at(y0, x0), b = G.at(y0, x0 + 1), c = G.at(y0 + 1, x0), d = G.at(y0 + 1, x0 + 1);
                    R gx = R(0.25) * ((b - a) + (d - c)), gy = R(0.25) * ((c - a) + (d - b));
                    xx += gx * gx, xy += gx * gy, yy += gy * gy, ++n;
                }
            R k = R(4) / R(n);
            xx *= k, xy *= k, yy *= k;
            R r = std::sqrt((xx - yy) * (xx - yy) + R(4) * xy * xy), tr = xx + yy;
            R A = R(1) + std::sqrt(std::clamp(tr > 0 ? r / tr : R(0), R(0), R(1)));
            R D = std::clamp(R(1) - std::sqrt(R(0.5) * (tr + r)) / R(p.dTr) + R(p.dTh), R(0), R(1));
            bool edge = A > R(1.9);
            R f1 = edge ? R(1) / R(p.kShrink) : R(1), f2 = edge ? R(p.kStretch) : R(1);
            R k1 = R(p.kDetail) * ((R(1) - D) * f1 + D * R(p.kDenoise)), k2 = R(p.kDetail) * ((R(1) - D) * f2 + D * R(p.kDenoise));
            R m = R(0.5) * (k1 * k1 + k2 * k2), h = R(0.5) * (k1 * k1 - k2 * k2);
            R c2 = r > 0 ? (xx - yy) / r : R(0), s2 = r > 0 ? R(2) * xy / r : R(0);
            o.at(y, x, 0) = m + h * c2, o.at(y, x, 1) = h * s2, o.at(y, x, 2) = m - h * c2;
        }
    });
    return o;
}

// ---------------------------------------------------------------- N12 + N13
template <class R>
Img<R> guide(const Img<R>& J, R gain) {
    Img<R> g(J.h / 2, J.w / 2, 3);
    rows(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x) {
            g.at(y, x, 0) = J.at(2 * y, 2 * x) / gain;
            g.at(y, x, 1) = R(0.5) * (J.at(2 * y, 2 * x + 1) + J.at(2 * y + 1, 2 * x)) / gain;
            g.at(y, x, 2) = J.at(2 * y + 1, 2 * x + 1) / gain;
        }
    });
    return g;
}
// 3x3 mean and population std, taken around the centre value: E[g^2] - E[g]^2 would lose the noise to rounding in FP32
template <class R>
void localStats(const Img<R>& g, Img<R>& mu, Img<R>& sg) {
    mu = Img<R>(g.h, g.w, 3), sg = Img<R>(g.h, g.w, 3);
    rows(g.h, [&](int y) {
        for (int x = 0; x < g.w; ++x)
            for (int c = 0; c < 3; ++c) {
                R g0 = g.at(y, x, c), m = 0, q = 0;
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) {
                        R d = g.clamped(y + j, x + i, c) - g0;
                        m += d, q += d * d;
                    }
                m /= R(9), q /= R(9);
                mu.at(y, x, c) = g0 + m;
                sg.at(y, x, c) = std::sqrt(std::max(q - m * m, R(0)));
            }
    });
}

// ---------------------------------------------------------------- N14
template <class R>
struct Tables {  // Monte-Carlo curves, [channel][sigma|d][0..L]
    int L = 0;
    std::vector<R> v;
    R at(int c, int kind, R mu) const {
        R x = std::clamp(mu, R(0), R(1)) * R(L);
        int i = std::min((int)x, L - 1);
        const R* t = &v[(size_t)(c * 2 + kind) * (L + 1)];
        return t[i] + (t[i + 1] - t[i]) * (x - R(i));
    }
};

template <class R>
Img<R> flowSpan(const Img<R>& f) {
    Img<R> M(f.h, f.w);
    for (int y = 0; y < f.h; ++y)
        for (int x = 0; x < f.w; ++x) {
            R lo[2] = {f.at(y, x, 0), f.at(y, x, 1)}, hi[2] = {lo[0], lo[1]};
            for (int j = -1; j <= 1; ++j)
                for (int i = -1; i <= 1; ++i)
                    for (int c = 0; c < 2; ++c) {
                        R q = f.clamped(y + j, x + i, c);
                        lo[c] = std::min(lo[c], q), hi[c] = std::max(hi[c], q);
                    }
            M.at(y, x) = std::sqrt((hi[0] - lo[0]) * (hi[0] - lo[0]) + (hi[1] - lo[1]) * (hi[1] - lo[1]));
        }
    return M;
}

template <class R>
void dodgson(R f, R w[3]) {  // quadratic B-spline (r = 1/2)
    auto o = [](R s) { return R(0.5) * s * s - R(1.5) * s + R(1.125); };
    w[0] = o(R(1) + f), w[1] = R(0.75) - f * f, w[2] = o(R(1) - f);
}
template <class R>
void resample(const Img<R>& img, int px, R ox, int py, R oy, R out[3]) {
    R fx, fy, wx[3], wy[3];
    int ix, iy;
    toQuad(px, ox, ix, fx), toQuad(py, oy, iy, fy);
    R nx = std::floor(fx + R(0.5)), ny = std::floor(fy + R(0.5));
    ix += (int)nx, iy += (int)ny;
    dodgson(fx - nx, wx), dodgson(fy - ny, wy);
    for (int c = 0; c < 3; ++c) {
        out[c] = 0;
        for (int j = 0; j < 3; ++j) {
            R row = 0;
            for (int i = 0; i < 3; ++i) row += wx[i] * img.clamped(iy + j - 1, ix + i - 1, c);
            out[c] += wy[j] * row;
        }
    }
}

// Which tile's vector a pixel uses: 0 its own, 1 / 2 the tile across the nearest vertical-direction / horizontal border (D44)
inline int acrossTile(int i, int T, int n) {
    double y = (i + 0.5) / T;
    int own = std::min((int)y, n - 1);
    return std::clamp((int)std::floor(y + 0.5) * 2 - 1 - own, 0, n - 1);
}

// R before the 5x5 minimum; -1 where the match lies outside frame n
template <class R>
Img<R> robustness(const Img<R>& mu1, const Img<R>& sg1, const Img<R>& mun, const Img<R>& flow, const Img<R>& M,
                  const Tables<R>& tab, const Push& p, int flowMode) {
    Img<R> o(p.H, p.W);
    rows(p.H, [&](int y) {
        for (int x = 0; x < p.W; ++x) {
            int ty = std::min(y / p.T, p.NY - 1), tx = std::min(x / p.T, p.NX - 1);
            int fy = flowMode == 1 ? acrossTile(y, p.T, p.NY) : ty, fx = flowMode == 2 ? acrossTile(x, p.T, p.NX) : tx;
            R vx = flow.at(fy, fx, 0), vy = flow.at(fy, fx, 1), h = R(0.5);
            if (vx < -h - R(x) || vx > R(p.W) - h - R(x) || vy < -h - R(y) || vy > R(p.H) - h - R(y)) { o.at(y, x) = R(-1); continue; }
            R m1[3], mn[3], sg[3], d2 = 0, s2 = 0;
            resample(mu1, x, R(0), y, R(0), m1), resample(mun, x, vx, y, vy, mn), resample(sg1, x, R(0), y, R(0), sg);
            for (int c = 0; c < 3; ++c) {
                R s = std::max(sg[c], tab.at(c, 0, m1[c])), dt = tab.at(c, 1, m1[c]), d = std::abs(m1[c] - mn[c]);
                d = d * d * d / std::max(d * d + dt * dt, R(1e-30));
                d2 += d * d, s2 += s * s;
            }
            R s = M.at(ty, tx) > R(p.mTh) ? R(p.sMoving) : R(p.sStatic);
            o.at(y, x) = std::clamp(s * std::exp(-d2 / std::max(s2, R(1e-30))) - R(p.tBias), R(0), R(1));
        }
    });
    return o;
}
template <class R>
Img<R> erode5(const Img<R>& R0) {
    Img<R> a(R0.h, R0.w), b(R0.h, R0.w);
    auto val = [](R v) { return v < 0 ? R(1) : v; };
    rows(R0.h, [&](int y) {
        for (int x = 0; x < R0.w; ++x) {
            R m = 1;
            for (int i = -2; i <= 2; ++i) m = std::min(m, val(R0.clamped(y, x + i)));
            a.at(y, x) = m;
        }
    });
    rows(R0.h, [&](int y) {
        for (int x = 0; x < R0.w; ++x) {
            R m = 1;
            for (int j = -2; j <= 2; ++j) m = std::min(m, a.clamped(y + j, x));
            b.at(y, x) = R0.at(y, x) < 0 ? R(0) : m;
        }
    });
    return b;
}
template <class R>
Img<R> crossTile(const Img<R>& r, const Img<R>& ry, const Img<R>& rx, const Push& p) {
    Img<R> o(r.h, r.w);
    auto hat = [&](int i) { R y = (R(i) + R(0.5)) / R(p.T); return std::clamp(R(1) - R(2) * std::abs(y - std::floor(y + R(0.5))), R(0), R(1)); };
    rows(r.h, [&](int y) {
        for (int x = 0; x < r.w; ++x) {
            R v = r.at(y, x), a = std::min(v, ry.at(y, x)), b = std::min(v, rx.at(y, x));
            o.at(y, x) = std::min(v + hat(y) * (a - v), v + hat(x) * (b - v));
        }
    });
    return o;
}

// ---------------------------------------------------------------- N15 - N17
template <class R>
void gather(const Img<R>& J, R gain, const Img<R>& Om, int px, R ox, int py, R oy, R weight, int half, R scale, R num[3], R den[3]) {
    R fx, fy, o[3];
    int x0, y0;
    toQuad(px, ox, x0, fx), toQuad(py, oy, y0, fy);
    auto lim = [](int& q, R& f, int n) { if (q < 0) q = 0, f = 0; else if (q > n - 2) q = n - 2, f = 1; };  // clamp to the quad grid
    lim(x0, fx, Om.w), lim(y0, fy, Om.h);
    for (int k = 0; k < 3; ++k)
        o[k] = scale * ((Om.at(y0, x0, k) * (1 - fx) + Om.at(y0, x0 + 1, k) * fx) * (1 - fy) +
                        (Om.at(y0 + 1, x0, k) * (1 - fx) + Om.at(y0 + 1, x0 + 1, k) * fx) * fy);
    R det = o[0] * o[2] - o[1] * o[1], ixx = o[2] / det, ixy = -o[1] / det, iyy = o[0] / det;
    const int rx = (int)std::floor(ox + R(0.5)), ry = (int)std::floor(oy + R(0.5)), cx = px + rx, cy = py + ry;
    const R dx0 = R(rx) - ox, dy0 = R(ry) - oy;  // centre sample - position
    for (int j = -half; j <= half; ++j)
        for (int i = -half; i <= half; ++i) {
            int ix = cx + i, iy = cy + j;
            if (ix < 0 || iy < 0 || ix >= J.w || iy >= J.h) continue;
            R dx = dx0 + R(i), dy = dy0 + R(j);
            R e = R(0.5) * (ixx * dx * dx + R(2) * ixy * dx * dy + iyy * dy * dy);
            if (sizeof(R) == 4) e = std::min(e, R(kMaxExponent));
            R w = weight * std::exp(-e);
            int c = (ix & 1) + (iy & 1);
            num[c] += w * J.at(iy, ix) / gain, den[c] += w;
        }
}
template <class R>
void accumulate(Img<R>& num, Img<R>& den, Img<R>& Rc, const Img<R>& J, const Img<R>& Om, const Img<R>& flow, const Img<R>& r, const Push& p) {
    rows(p.H * p.S, [&](int v) {
        R oy = outOffset<R>(v, p.S);
        int py = v / p.S, ty = std::min(py / p.T, p.NY - 1);
        for (int u = 0; u < p.W * p.S; ++u) {
            R ox = outOffset<R>(u, p.S);
            int px = u / p.S, tx = std::min(px / p.T, p.NX - 1);
            gather(J, R(p.gain), Om, px, ox + flow.at(ty, tx, 0), py, oy + flow.at(ty, tx, 1), r.at(py, px), 1, R(1), &num.at(v, u), &den.at(v, u));
        }
    });
    for (size_t i = 0; i < Rc.v.size(); ++i) Rc.v[i] += r.v[i];
}
template <class R>
void accumulateReference(Img<R>& num, Img<R>& den, Img<R>& few, const Img<R>& Rc, const Img<R>& J, const Img<R>& Om, const Push& p) {
    rows(p.H * p.S, [&](int v) {
        int py = v / p.S;
        for (int u = 0; u < p.W * p.S; ++u) {
            R *n = &num.at(v, u), *d = &den.at(v, u);
            int px = u / p.S;
            bool f = p.rMax >= 0 && Rc.at(py, px) < R(p.rMax);
            if (f) for (int k = 0; k < 3; ++k) n[k] = d[k] = 0;
            gather(J, R(1), Om, px, outOffset<R>(u, p.S), py, outOffset<R>(v, p.S), R(1), f ? 2 : 1, f ? R(p.cFallback) : R(1), n, d);
            few.at(v, u) = f;
        }
    });
}

}  // namespace mfsrv2::cpu

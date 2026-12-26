// SPDX-License-Identifier: Apache-2.0
// N3 (M1.3, ledger D22, D30, D42, D46): the burst's own noise model var = a_c y + b_c per channel, never from metadata.
// Twin of python/mfsrv2/noise.py fit_burst / fit_burst_temporal and pipeline.estimate_noise, in double. Sums are
// compensated (numpy sums pairwise; plain sums would differ by ~1e-12 relative on 1e5 patches).
#pragma once
#include "align.hpp"

#include <chrono>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>

namespace mfsrv2::cpu {

struct NoiseFit {
    double a[3] = {}, b[3] = {}, aSe[3] = {}, bSe[3] = {}, n[3] = {};
    std::string source = "burst-fit";
};

namespace nf {

constexpr int P = 8, kMinPatches = 40, kBins = 24;
// Weak-texture statistics of tau / s^2 under pure noise (q = 0.99 quantile, mean and std below it). They are constants of the
// method; the draft simulates them once (noise._noise_tau_stats seed 777, _pair_tau_stats seed 4242, 1e5 patches each) and
// these are its values; tests/test_m2_native.py checks they still agree.
constexpr double kSpatial[3] = {345.4189874307161, 222.81534179767198, 43.3258677586427};
constexpr double kPair[3] = {184.08806728049453, 125.30196934669193, 21.465597536682562};

struct Sum {  // Neumaier
    double s = 0, c = 0;
    void add(double x) {
        double t = s + x;
        c += std::abs(s) >= std::abs(x) ? (s - t) + x : (x - t) + s;
        s = t;
    }
    double get() const { return s + c; }
};

// numpy's sum of a contiguous run of n <= 128 values (8 partial sums, pairwise combined). Patch means sit exactly on
// brightness-bin edges in quantised (night) data, so they must be bit-identical to the draft's, not just close.
inline double npSum(const double* a, int n) {
    if (n < 8) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += a[i];
        return s;
    }
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    int i = 8;
    for (; i < n - (n % 8); i += 8)
        for (int j = 0; j < 8; ++j) r[j] += a[i + j];
    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) s += a[i];
    return s;
}
// mean and tau of one patch as noise._plane_patches computes them
inline void patchStats(const double v[P * P], double& mean, double& tau) {
    double dy[(P - 1) * P], dx[P * (P - 1)];
    for (int j = 0; j < P - 1; ++j)
        for (int i = 0; i < P; ++i) { double d = v[(j + 1) * P + i] - v[j * P + i]; dy[j * P + i] = d * d; }
    for (int j = 0; j < P; ++j)
        for (int i = 0; i < P - 1; ++i) { double d = v[j * P + i + 1] - v[j * P + i]; dx[j * (P - 1) + i] = d * d; }
    mean = npSum(v, P * P) / (P * P), tau = npSum(dy, (P - 1) * P) + npSum(dx, P * (P - 1));
}

inline double quantileSorted(const std::vector<double>& s, double q) {  // numpy "linear", including its lerp form
    const double n = (double)s.size(), h = n * q + (1 - q) - 1;
    if (h <= 0) return s.front();
    if (h >= n - 1) return s.back();
    const size_t i = (size_t)std::floor(h);
    const double t = h - (double)i, a = s[i], b = s[i + 1], d = b - a;
    return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

// Fixed-point weak-texture variance of one brightness bin -> (s2, se, n); n = 0: unusable
inline void binVariance(const std::vector<double>& tau, const double k[3], double& s2, double& se, int& n) {
    std::vector<double> s = tau;
    std::sort(s.begin(), s.end());
    const double Q = k[0], M = k[1], S = k[2];
    s2 = quantileSorted(s, 0.1) / M;
    auto select = [&](double v, Sum& sum) {
        int c = 0;
        for (double t : tau) if (t < v * Q) sum.add(t), ++c;
        return c;
    };
    int cnt = 0;
    for (int it = 0; it < 30; ++it) {
        Sum sum;
        cnt = select(s2, sum);
        if (cnt < 2) { s2 = se = NAN, n = 0; return; }
        double v = sum.get() / cnt / M;
        bool done = std::abs(v - s2) <= 1e-6 * s2;
        s2 = v;
        if (done) break;
    }
    n = cnt, se = s2 * (S / M) / std::sqrt((double)cnt);
}

// WLS var = a mu + b over bins, a >= 0, one-sided rejection of bins > 3 se above the line (noise._fit_line)
inline void fitLine(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& se, double& a, double& b, double& aSe, double& bSe) {
    const size_t N = x.size();
    if (N < 2) throw std::runtime_error("fewer than 2 usable brightness bins");
    std::vector<char> keep(N, 1);
    double cxx, cxy, cyy;  // covariance
    auto wls = [&](const std::vector<char>& k) {
        Sum s00, s01, s11, t0, t1, w;
        for (size_t i = 0; i < N; ++i) {
            if (!k[i]) continue;
            double W = 1 / (se[i] * se[i]);
            s00.add(W * x[i] * x[i]), s01.add(W * x[i]), s11.add(W), t0.add(W * x[i] * y[i]), t1.add(W * y[i]), w.add(W);
        }
        double A = s00.get(), B = s01.get(), C = s11.get(), det = A * C - B * B;
        cxx = C / det, cxy = -B / det, cyy = A / det;
        a = cxx * t0.get() + cxy * t1.get(), b = cxy * t0.get() + cyy * t1.get();
        if (a < 0) a = 0, b = t1.get() / w.get();
        else if (b < 0) b = 0, a = t0.get() / s00.get();   // D121: noise is never below zero in the dark: the line through the origin
    };
    for (int it = 0; it < 5; ++it) {
        wls(keep);
        std::vector<char> nk(N);
        size_t c = 0;
        for (size_t i = 0; i < N; ++i) c += nk[i] = (y[i] - (a * x[i] + b)) / se[i] < 3.0;
        if (c < 2 || nk == keep) break;
        keep = nk;
    }
    wls(keep);
    double rr = 0;
    size_t c = 0;
    for (size_t i = 0; i < N; ++i)
        if (keep[i]) { double r = (y[i] - (a * x[i] + b)) / se[i]; rr += r * r, ++c; }
    const double scale = std::max(rr / (double)std::max<long>((long)c - 2, 1), 1.0);
    aSe = std::sqrt(cxx * scale), bSe = std::sqrt(cyy * scale);
}

// Brightness bins of equal population -> (x, y, se) per usable bin; returns the patches used
inline int bins(const std::vector<double>& mu, const std::vector<double>& tau, int nb, const double k[3], std::vector<double>& xs, std::vector<double>& ys, std::vector<double>& ses) {
    std::vector<double> s = mu, e;
    std::sort(s.begin(), s.end());
    for (int i = 0; i <= nb; ++i) e.push_back(quantileSorted(s, i == nb ? 1.0 : (double)i * (1.0 / nb)));  // numpy linspace
    e.erase(std::unique(e.begin(), e.end()), e.end());
    int used = 0;
    for (size_t i = 0; i + 1 < e.size(); ++i) {
        const bool last = i + 2 == e.size();
        std::vector<double> t;
        Sum m;
        for (size_t j = 0; j < mu.size(); ++j)
            if (mu[j] >= e[i] && (last ? mu[j] <= e[i + 1] : mu[j] < e[i + 1])) t.push_back(tau[j]), m.add(mu[j]);
        if ((int)t.size() < kMinPatches) continue;
        double s2, se;
        int n;
        binVariance(t, k, s2, se, n);
        if (n < kMinPatches / 4 || !std::isfinite(s2)) continue;
        xs.push_back(m.get() / (double)t.size()), ys.push_back(s2), ses.push_back(se), used += n;
    }
    return used;
}

struct Frame {  // RGGB counts, read in place (the caller keeps them), normalised on access exactly as N1 does; and the valid mask
    const uint16_t* raw = nullptr;
    int h = 0, w = 0;
    double black[4] = {}, white = 1;
    std::vector<char> ok;
    double at(size_t k) const {
        const double b = black[2 * ((k / (size_t)w) & 1) + ((k % (size_t)w) & 1)];
        return ((double)raw[k] - b) / (white - b);
    }
    double at(size_t k, int site) const { return ((double)raw[k] - black[site]) / (white - black[site]); }
    Img<double> image() const { return normalize<double>(std::vector<uint16_t>(raw, raw + (size_t)h * w), h, w, black, white); }
};
inline const std::pair<int, int> kSites[3][2] = {{{0, 0}, {-1, -1}}, {{0, 1}, {1, 0}}, {{1, 1}, {-1, -1}}};  // (oy, ox)

}  // namespace nf

// Stage 1: weak-texture patches of each same-colour plane, pooled over frames
inline NoiseFit fitBurst(const std::vector<nf::Frame>& F, double floor) {
    using namespace nf;
    NoiseFit r;
    (void)floor;
    std::string why[3];
    struct Part { std::vector<double> mu, tau; };              // one plane of one frame
    static constexpr int kPlane[4][3] = {{0, 0, 0}, {1, 0, 1}, {1, 1, 0}, {2, 1, 1}};      // channel, oy, ox in the order of kSites
    std::vector<Part> parts(F.size() * 4);
    rows((int)parts.size(), [&](int i) {
        const Frame& f = F[(size_t)i / 4];
        const int oy = kPlane[i % 4][1], ox = kPlane[i % 4][2], h = (f.h - oy + 1) / 2, w = (f.w - ox + 1) / 2;
        Part& o = parts[(size_t)i];
        for (int py = 0; py < h / P; ++py)
            for (int px = 0; px < w / P; ++px) {
                double v[P * P], m, t;
                bool all = true;
                for (int j = 0; j < P; ++j)
                    for (int i = 0; i < P; ++i) {
                        const size_t k = (size_t)(2 * (py * P + j) + oy) * f.w + 2 * (px * P + i) + ox;
                        all &= f.ok[k] != 0, v[j * P + i] = f.at(k, 2 * oy + ox);
                    }
                if (!all) continue;
                patchStats(v, m, t);
                o.mu.push_back(m), o.tau.push_back(t);
            }
    });
    rows(3, [&](int c) {
        std::vector<double> mu, tau;
        for (size_t i = 0; i < parts.size(); ++i)
            if (kPlane[i % 4][0] == c) mu.insert(mu.end(), parts[i].mu.begin(), parts[i].mu.end()), tau.insert(tau.end(), parts[i].tau.begin(), parts[i].tau.end());
        if (mu.empty()) { why[c] = "!no usable patch: every one touches black or white"; return; }   // a dark scene whose blacks the phone cut off (Galaxy S24)
        const int nb = std::clamp((int)(mu.size() / (kMinPatches + 1)), 2, kBins);
        std::vector<double> xs, ys, ses;
        const int used = bins(mu, tau, nb, kSpatial, xs, ys, ses);
        if (xs.size() < 2 && (int)tau.size() >= kMinPatches) {  // no two brightness bins hold a flat population (D46)
            std::vector<double> s = tau;
            std::sort(s.begin(), s.end());
            Sum m;
            for (int i = 0; i < kMinPatches / 4; ++i) m.add(s[(size_t)i]);
            r.a[c] = 0, r.b[c] = m.get() / (kMinPatches / 4) / kSpatial[1], r.aSe[c] = r.bSe[c] = INFINITY, r.n[c] = kMinPatches / 4;
            why[c] = "flat";
            return;
        }
        try {
            fitLine(xs, ys, ses, r.a[c], r.b[c], r.aSe[c], r.bSe[c]);
        } catch (const std::runtime_error& e) { why[c] = std::string("!") + e.what(); }
        r.n[c] = used;
    });
    for (auto& w : why) {
        if (!w.empty() && w[0] == '!') throw std::runtime_error(w.substr(1));
        if (w == "flat") r.source = "burst-fit (no flat areas: flattest patches)";
    }
    return r;
}

// Stage 2: differences of frame pairs whose relative plane shift is within tol of a whole pixel (no interpolation)
// F holds one or more areas of the scene, `frames` frames each, one after the other; flow the same way (frames - 1 each).
inline NoiseFit fitTemporal(const std::vector<nf::Frame>& F, const std::vector<Grid<V2>>& flow, int tileRaw, double tol, size_t frames) {
    using namespace nf;
    if (tileRaw % (2 * P)) throw std::runtime_error("tile not a multiple of 16 raw px");
    const int tpp = tileRaw / (2 * P), ny = flow[0].ny, nx = flow[0].nx;
    NoiseFit r;
    r.source = "burst-fit (temporal)";
    std::string err[3];
    struct Part { int c, oy, ox; size_t base, fb, i, j; std::vector<double> mu, tau; };      // one plane of one pair of frames, in the order of the sums
    std::vector<Part> parts;
    for (int c = 0; c < 3; ++c)
        for (auto s : kSites[c])
            if (s.first >= 0)
                for (size_t base = 0, fb = 0; base < F.size(); base += frames, fb += frames - 1)
                    for (size_t i = 0; i < frames; ++i)
                        for (size_t j = i + 1; j < frames; ++j) parts.push_back({c, s.first, s.second, base, fb, i, j, {}, {}});
    rows((int)parts.size(), [&](int part) {
                    Part& o = parts[(size_t)part];
                    std::vector<double>&mu = o.mu, &tau = o.tau;
                    const int oy = o.oy, ox = o.ox;
                    const size_t base = o.base, fb = o.fb, i = o.i, j = o.j;
                    const int h = (F[0].h - oy + 1) / 2, w = (F[0].w - ox + 1) / 2, gy = h / P, gx = w / P;
                    auto at = [&](const Frame& f, int y, int x) { return (size_t)(2 * y + oy) * f.w + 2 * x + ox; };
                    std::vector<double> A, B, ma, mb;
                    for (int py = 0; py < gy; ++py)
                        for (int px = 0; px < gx; ++px) {
                            const int ty = std::min(py / tpp, ny - 1), tx = std::min(px / tpp, nx - 1);
                            V2 vi = i ? flow[fb + i - 1].at(ty, tx) : V2{}, vj = j ? flow[fb + j - 1].at(ty, tx) : V2{};
                            vi = {vi.x / 2, vi.y / 2}, vj = {vj.x / 2, vj.y / 2};
                            const double rx = std::nearbyint(vi.x - vj.x), ry = std::nearbyint(vi.y - vj.y);
                            if (!(std::abs(vi.x - vj.x - rx) <= tol && std::abs(vi.y - vj.y - ry) <= tol)) continue;
                            const long six = (long)std::nearbyint(vi.x), siy = (long)std::nearbyint(vi.y), sjx = six - (long)rx, sjy = siy - (long)ry;
                            const long y0 = py * P, x0 = px * P;
                            if (y0 + siy < 0 || x0 + six < 0 || y0 + P - 1 + siy >= h || x0 + P - 1 + six >= w || y0 + sjy < 0 || x0 + sjx < 0 ||
                                y0 + P - 1 + sjy >= h || x0 + P - 1 + sjx >= w)
                                continue;
                            double a[P * P], b[P * P];
                            bool ok = true;
                            for (int q = 0; q < P * P; ++q) {
                                const size_t ki = at(F[base + i], (int)(y0 + q / P + siy), (int)(x0 + q % P + six)), kj = at(F[base + j], (int)(y0 + q / P + sjy), (int)(x0 + q % P + sjx));
                                ok &= F[base + i].ok[ki] && F[base + j].ok[kj], a[q] = F[base + i].at(ki, 2 * oy + ox), b[q] = F[base + j].at(kj, 2 * oy + ox);
                            }
                            if (!ok) continue;
                            A.insert(A.end(), a, a + P * P), B.insert(B.end(), b, b + P * P), ma.push_back(npSum(a, P * P) / (P * P)), mb.push_back(npSum(b, P * P) / (P * P));
                        }
                    if (ma.empty()) return;
                    std::vector<double> q;  // exposure difference of the pair: median patch-mean ratio
                    for (size_t k = 0; k < ma.size(); ++k) if (mb[k] > 0) q.push_back(ma[k] / mb[k]);
                    const double g = q.size() >= 8 ? median(q) : 1.0;
                    for (size_t k = 0; k < ma.size(); ++k) {
                        double d[P * P], e2[P * P];
                        for (int e = 0; e < P * P; ++e) d[e] = A[k * P * P + e] - g * B[k * P * P + e];
                        const double m = npSum(d, P * P) / (P * P);
                        for (int e = 0; e < P * P; ++e) e2[e] = (d[e] - m) * (d[e] - m);
                        tau.push_back(npSum(e2, P * P) * (2.0 / (1.0 + g * g))), mu.push_back(0.5 * (ma[k] + g * mb[k]));
                    }
    });
    auto channel = [&](int c) {
        std::vector<double> mu, tau;
        for (const Part& o : parts)
            if (o.c == c) mu.insert(mu.end(), o.mu.begin(), o.mu.end()), tau.insert(tau.end(), o.tau.begin(), o.tau.end());
        if ((int)mu.size() < 2 * kMinPatches) throw std::runtime_error("too few integer-shift patch pairs");
        const int nb = std::clamp((int)(mu.size() / (4 * kMinPatches)), 2, kBins);
        std::vector<double> xs, ys, ses;
        bins(mu, tau, nb, kPair, xs, ys, ses);
        double a0, b0, s0, s1;
        fitLine(xs, ys, ses, a0, b0, s0, s1);
        // patch-level fixed point (noise._fit_patch_level)
        const double Q = kPair[0], M = kPair[1], S = kPair[2];
        double a = a0, b = b0;
        auto normal = [&](double wscale, double& A00, double& A01, double& A11, double& t0, double& t1, double& wsum, int& cnt) {
            Sum s00, s01, s11, u0, u1, ws;
            cnt = 0;
            for (size_t k = 0; k < mu.size(); ++k) {
                const double v = std::max(a * mu[k] + b, 1e-12);
                if (!(tau[k] < Q * v)) continue;
                const double W = 1 / (wscale * v * wscale * v);
                s00.add(W * mu[k] * mu[k]), s01.add(W * mu[k]), s11.add(W), u0.add(W * mu[k] * tau[k] / M), u1.add(W * tau[k] / M), ws.add(W), ++cnt;
            }
            A00 = s00.get(), A01 = s01.get(), A11 = s11.get(), t0 = u0.get(), t1 = u1.get(), wsum = ws.get();
        };
        for (int it = 0; it < 50; ++it) {
            double A00, A01, A11, t0, t1, ws;
            int cnt;
            normal(1.0, A00, A01, A11, t0, t1, ws, cnt);
            if (cnt < 4) break;
            const double det = A00 * A11 - A01 * A01;
            if (det == 0) throw std::runtime_error("singular patch-level fit");
            double na = (A11 * t0 - A01 * t1) / det, nb2 = (A00 * t1 - A01 * t0) / det;
            if (na < 0) na = 0, nb2 = t1 / ws;
            else if (nb2 < 0) nb2 = 0, na = t0 / A00;   // D121
            const bool done = std::abs(na - a) <= 1e-15 + 1e-6 * std::abs(a) && std::abs(nb2 - b) <= 1e-15 + 1e-6 * std::abs(b);
            a = na, b = nb2;
            if (done) break;
        }
        double A00, A01, A11, t0, t1, ws;
        int cnt;
        normal(S / M, A00, A01, A11, t0, t1, ws, cnt);
        const double det = A00 * A11 - A01 * A01;
        if (!(det != 0)) throw std::runtime_error("singular patch-level fit");
        r.a[c] = a, r.b[c] = b, r.aSe[c] = std::sqrt(A11 / det), r.bSe[c] = std::sqrt(A00 / det), r.n[c] = cnt;
    };
    rows(3, [&](int c) {                    // an exception must not leave its thread
        try {
            channel(c);
        } catch (const std::runtime_error& e) { err[c] = e.what(); }
    });
    for (auto& e : err) if (!e.empty()) throw std::runtime_error(e);
    return r;
}

// pipeline.estimate_noise: stage 1, then stage 2 along this burst's own motion (T = 32, plain IPOL alignment + D34/D35),
// accepting looser pairs only when there are too few near whole-pixel ones (D42); the lower variance at the median wins
struct NoiseTrace { NoiseFit first; std::vector<Grid<V2>> flow; double msSpatial = 0, msAlign = 0, msTemporal = 0; };  // intermediate results, for checks
// The motion of frames 1.. against frame 0 (raw px) for the given alignment options; default: this file's C++ twin, in double
using FlowFn = std::function<std::vector<Grid<V2>>(const std::vector<nf::Frame>&, const AlignOptions&)>;
inline std::vector<Grid<V2>> cpuFlow(const std::vector<nf::Frame>& F, const AlignOptions& o) {
    RefAlign<double> ref(greyFir(F[0].image()), o);
    std::vector<Grid<V2>> flow;
    for (size_t k = 1; k < F.size(); ++k) flow.push_back(alignFrame(ref, greyFir(F[k].image()), o).ica);
    return flow;
}
inline AlignOptions noiseAlign() {                             // how the noise fit aligns
    AlignOptions o;
    o.T = 32, o.zeroEdge = false, o.dual = true, o.exposure = true, o.noiseGate = o.cameraPrior = o.consensus = false;
    return o;
}
inline double noiseLevel(const std::vector<nf::Frame>& F, size_t areas) {     // the brightness the two stages are compared at
    const size_t frames = F.size() / areas;
    double mu = 0;
    for (size_t a = 0; a < areas; ++a) mu += median(F[a * frames].image().v) / (double)areas;
    return mu;
}
inline double noiseAt(const NoiseFit& m, double mu, double floor) {
    double s = 0;
    for (int c = 0; c < 3; ++c) s += std::max(m.a[c] * mu + m.b[c], floor);
    return s / 3;
}
// The noise this camera had at this ISO in earlier bursts (the caller keeps it: means of their fits), used without fitting again when the flat
// patches of the burst's single frames agree. Those alone read a little high or low, by an amount that repeats: ratio = mean log(patches / fit)
// of the earlier bursts at the brightness of the scene, spread = its standard deviation.
struct Known {
    NoiseFit m;
    double ratio = 0, spread = 0;
    bool on = false;
    bool agrees(const NoiseFit& first, double mu, double floor) const {
        const double r = std::log(noiseAt(first, mu, floor) / noiseAt(m, mu, floor));
        return on && std::isfinite(r) && std::fabs(r - ratio) <= 3 * spread;
    }
};
inline NoiseFit chooseNoise(const std::vector<nf::Frame>& F, double floor, size_t areas, const NoiseFit& first, const std::vector<Grid<V2>>& flow, double mu) {   // stage 2
    const size_t frames = F.size() / areas;
    auto level = [&](const NoiseFit& m) { return noiseAt(m, mu, floor); };
    const double tols[4] = {1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0 / 2};
    for (double tol : tols) {
        NoiseFit second;
        try {
            second = fitTemporal(F, flow, 32, tol, frames);
        } catch (const std::runtime_error&) {
            continue;
        }
        char buf[64];
        std::snprintf(buf, sizeof buf, "burst-fit (temporal, pairs within %g px)", tol);
        second.source = buf;
        return tol == tols[0] || level(second) < level(first) ? second : first;
    }
    return first;
}
// areas > 1: F holds that many equally sized areas of the scene (all frames of the first, then of the second, ...), pooled (D53)
inline NoiseFit estimateNoise(std::vector<nf::Frame> F, double floor, size_t maxFrames = 6, NoiseTrace* trace = nullptr, FlowFn flowFn = cpuFlow,
                              size_t areas = 1) {
    if (areas == 1 && F.size() > maxFrames) F.resize(maxFrames);
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = now();
    NoiseFit first = fitBurst(F, floor);
    auto t1 = now();
    if (F.size() / areas < 2) return first;
    std::vector<Grid<V2>> flow = flowFn(F, noiseAlign());
    auto t2 = now();
    NoiseFit r = chooseNoise(F, floor, areas, first, flow, noiseLevel(F, areas));
    if (trace) trace->first = first, trace->flow = std::move(flow), trace->msSpatial = ms(t0, t1), trace->msAlign = ms(t1, t2), trace->msTemporal = ms(t2, now());
    return r;
}

// D90 (MFSRv2-choice): the learned per-device prior, burst-checked (noise.resolve / noise.from_green twins). The caller (the app)
// passes the store's green prediction at this ISO; MFSRv2 never reads the store itself (the store's code is not part of MFSRv2).
// Spread defaults: relative error of such a prior, measured 2026-12-20 leave-one-out on nine REDMI Note 15 Pro ISO 50 bursts.
struct Learned {
    bool on = false;
    double a = 0, b = 0, samples = 1, sa = 0.09, sb = 0.40;
};

inline NoiseFit resolveLearned(const NoiseFit& burst, const Learned& L, double yCheck = 0.18, double zMax = 3.0) {
    if (!L.on) return burst;
    NoiseFit l;  // from_green: R and B follow the burst fit's own ratios
    for (int c = 0; c < 3; ++c) {
        l.a[c] = L.a * (burst.a[1] > 0 ? burst.a[c] / std::max(burst.a[1], 1e-30) : 1.0);
        l.b[c] = L.b * (burst.b[1] > 0 ? burst.b[c] / std::max(burst.b[1], 1e-30) : 1.0);
    }
    double aSe[3], bSe[3];
    for (int c = 0; c < 3; ++c) {
        aSe[c] = std::isfinite(burst.aSe[c]) ? burst.aSe[c] : INFINITY, bSe[c] = std::isfinite(burst.bSe[c]) ? burst.bSe[c] : INFINITY;
        const double vl = l.a[c] * yCheck + l.b[c], vb = burst.a[c] * yCheck + burst.b[c];
        const double sl = std::sqrt(std::pow(L.sa * l.a[c], 2) * yCheck * yCheck + std::pow(L.sb * l.b[c], 2)) / std::max(vl, 1e-30);
        const double sbu = std::sqrt(aSe[c] * aSe[c] * yCheck * yCheck + bSe[c] * bSe[c]) / std::max(vb, 1e-30);
        const double z = std::fabs(std::log(std::max(vl, 1e-30) / std::max(vb, 1e-30))) / std::sqrt(sl * sl + std::pow(std::min(sbu, 1e30), 2));
        if (!std::isfinite(z) || z > zMax) {
            NoiseFit r = burst;
            r.source = "burst-fit (learned rejected)";
            return r;
        }
    }
    NoiseFit r = burst;
    auto blend = [](double xl, double s, double xb, double se) {
        const double vl = s * xl * s * xl, vb = se * se, w = std::isinf(vb) ? 0.0 : vl / std::max(vl + vb, 1e-300);
        return (1 - w) * xl + w * xb;
    };
    for (int c = 0; c < 3; ++c) r.a[c] = blend(l.a[c], L.sa, burst.a[c], aSe[c]), r.b[c] = blend(l.b[c], L.sb, burst.b[c], bSe[c]), r.n[c] = burst.n[c] + L.samples;
    r.source = "learned+burst";
    return r;
}

// N1 masks as cfa.normalize: saturated, or at the sensor's hard floor (the frame's minimum of a site, if not above black)
inline nf::Frame frameOf(const uint16_t* raw, int h, int w, const double black[4], double white) {
    nf::Frame f;
    f.raw = raw, f.h = h, f.w = w, f.white = white, f.ok.resize((size_t)h * w);
    std::copy_n(black, 4, f.black);
    double lo[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) lo[2 * (y & 1) + (x & 1)] = std::min(lo[2 * (y & 1) + (x & 1)], (double)raw[(size_t)y * w + x]);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int s = 2 * (y & 1) + (x & 1);
            const double v = raw[(size_t)y * w + x];
            f.ok[(size_t)y * w + x] = !(v >= white || (v <= lo[s] && lo[s] <= black[s]));
        }
    return f;
}

}  // namespace mfsrv2::cpu

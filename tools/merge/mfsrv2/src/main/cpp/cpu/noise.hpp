// SPDX-License-Identifier: Apache-2.0
// N4 + N5 (IPOL Alg.10, Eq.22-24): Monte-Carlo curves of a clipped 3x3 constant patch, SNR, parameter schedule.
// Own random numbers (xoshiro256**, Box-Muller), one stream per brightness level: the same on every platform and thread
// count, but not numpy's, so a table matches the draft only within its Monte-Carlo error (ledger D49).
#pragma once
#include "nodes.hpp"

#include <cstdint>
#include <map>

namespace mfsrv2::cpu {

class Rng {
public:
    explicit Rng(uint64_t seed) {
        for (auto& x : s_) x = split(seed);
    }
    uint64_t next() {
        uint64_t r = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
        s_[2] ^= s_[0], s_[3] ^= s_[1], s_[1] ^= s_[2], s_[0] ^= s_[3], s_[2] ^= t, s_[3] = rotl(s_[3], 45);
        return r;
    }
    double uniform() { return (double)((next() >> 11) + 1) * 0x1.0p-53; }  // (0, 1]
    double normal() {
        if (have_) return have_ = false, spare_;
        double r = std::sqrt(-2 * std::log(uniform())), t = 2 * M_PI * uniform();
        spare_ = r * std::sin(t), have_ = true;
        return r * std::cos(t);
    }

private:
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    static uint64_t split(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull, z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    uint64_t s_[4];
    double spare_ = 0;
    bool have_ = false;
};

struct McCurve { std::vector<double> sigma, d, sigmaSe, dSe; };  // L + 1 levels, and the standard error of each value

// One channel: sigma = mean population std of two noisy clipped 3x3 patches, d = mean |difference of their means|.
// spp = 2: each sample is the mean of two clipped sites (the guide green, D21).
inline McCurve monteCarlo(double a, double b, int L, int trials, uint64_t seed, int spp, double floor) {
    McCurve c;
    for (auto* v : {&c.sigma, &c.d, &c.sigmaSe, &c.dSe}) v->assign((size_t)L + 1, 0);
    rows(L + 1, [&](int l) {
        Rng rng(seed * 1000003ull + (uint64_t)l);
        const double lv = (double)l / L, sd = std::sqrt(std::max(a * lv + b, floor));
        double s1 = 0, s2 = 0, d1 = 0, d2 = 0;
        for (int t = 0; t < trials; ++t) {
            double m[2], sg = 0;
            for (int p = 0; p < 2; ++p) {
                double x[9], mean = 0, var = 0;
                for (double& v : x) {
                    v = 0;
                    for (int k = 0; k < spp; ++k) v += std::clamp(lv + sd * rng.normal(), 0.0, 1.0);
                    mean += (v /= spp);
                }
                mean /= 9;
                for (double v : x) var += (v - mean) * (v - mean);
                m[p] = mean, sg += 0.5 * std::sqrt(var / 9);
            }
            const double dd = std::abs(m[0] - m[1]);
            s1 += sg, s2 += sg * sg, d1 += dd, d2 += dd * dd;
        }
        const double n = trials;
        c.sigma[(size_t)l] = s1 / n, c.d[(size_t)l] = d1 / n;
        c.sigmaSe[(size_t)l] = std::sqrt(std::max(s2 / n - c.sigma[(size_t)l] * c.sigma[(size_t)l], 0.0) / n);
        c.dSe[(size_t)l] = std::sqrt(std::max(d2 / n - c.d[(size_t)l] * c.d[(size_t)l], 0.0) / n);
    });
    return c;
}

#include "noise_curves.inc"
// The same table from the universal curves: no simulation per burst (D50). sigma / s and d / s depend only on the distance to
// the nearer clipping level in units of the pixel noise s.
inline McCurve curveTable(double a, double b, int L, int spp, double floor) {
    McCurve c;
    for (auto* v : {&c.sigma, &c.d, &c.sigmaSe, &c.dSe}) v->assign((size_t)L + 1, 0);
    for (int l = 0; l <= L; ++l) {
        const double lv = (double)l / L, sd = std::sqrt(std::max(a * lv + b, floor));
        const double z = std::min(std::min(lv, 1 - lv) / std::max(sd, 1e-30) / kCurveStep, kCurveN - 1.0);
        const int i = std::min((int)z, kCurveN - 2);
        auto at = [&](const double* t) { return sd * (t[i] + (t[i + 1] - t[i]) * (z - i)); };
        c.sigma[(size_t)l] = at(kCurves[spp - 1][0]), c.d[(size_t)l] = at(kCurves[spp - 1][1]);
    }
    return c;
}

inline double interp(const std::vector<double>& t, double mu) {
    const int L = (int)t.size() - 1;
    double x = std::clamp(mu, 0.0, 1.0) * L;
    int i = std::min((int)x, L - 1);
    return t[(size_t)i] + (t[(size_t)i + 1] - t[(size_t)i]) * (x - i);
}

// IPOL Eq.22-24: SNR of the reference, then every noise-dependent parameter linear in clip(SNR, 6, 30)
inline std::map<std::string, double> schedule(double snr) {
    const double u = (std::clamp(snr, 6.0, 30.0) - 6) / 24;
    auto lin = [u](double lo, double hi) { return lo + (hi - lo) * u; };
    return {{"k_detail", lin(0.33, 0.25)}, {"k_denoise", lin(5, 3)}, {"D_th", lin(0.81, 0.71)}, {"D_tr", lin(1.24, 1)},
            {"T", snr < 14 ? 64 : (snr <= 22 ? 32 : 16)}, {"k_stretch", 4}, {"k_shrink", 2}, {"t", 0.12}, {"s_moving", 2},
            {"s_static", 12}, {"M_th", 0.8}};
}

}  // namespace mfsrv2::cpu

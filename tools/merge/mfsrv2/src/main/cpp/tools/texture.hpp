// D111: natural grain and texture after the colour steps. SPDX-License-Identifier: Apache-2.0
// 1. The colour denoise makes red and blue follow green's noise, so all three dip together: black dots in dark areas. A share of what it
//    removed comes back, the finest scale only (blotches stay out).
// 2. The merge kernel blurs. Twicing (Tukey 1977): add what a second pass of about the same blur would take away, as grey, only where
//    enough frames merged and never by more than a share of the brightness plus a few noise sd, so strong edges get no halo.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace mfsrv2 {

struct TextureKeep {
    static float env(const char* n, float d) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : d; }
    float colour = env("MFSRV2_TEX_COLOUR", 0.5f), detail = env("MFSRV2_TEX_DETAIL", 1.0f), rel = env("MFSRV2_TEX_REL", 0.1f), sds = env("MFSRV2_TEX_SD", 3.0f), checker = env("MFSRV2_TEX_CHECKER", 1.0f), floorShare = env("MFSRV2_TEX_FLOOR", 0.5f);
    static constexpr float kFine = 1.2f, kBlur = 0.6f, kFrames = 2.0f, kFramesLo = 2.0f, kFramesHi = 6.0f;   // sigmas in raw px
    static constexpr float kSnrLo = 8.0f, kSnrHi = 25.0f, kClean = 0.5f;   // one frame's brightness over its noise; the share of the step left where clean
    double ms = 0;

    // rgb: image after the colour steps, changed in place; before: the same before them; rc: merged frames (H, W); W, H, S as in the merge
    void run(std::vector<float>& rgb, const std::vector<float>& before, const std::vector<float>& rc, int W, int H, int S, const float* a, const float* b, float wbR, float wbB) {
        const auto t0 = std::chrono::steady_clock::now();
        const int w = W * S, h = H * S;
        const float wb[3] = {wbR, 1.0f, wbB}, lum[3] = {0.25f, 0.5f, 0.25f};
        std::vector<float> p((size_t)w * h), q;
        for (int c = 0; c < 3; ++c) {
            rows(h, [&](int y) { for (size_t i = (size_t)y * w, e = i + w; i < e; ++i) p[i] = before[i * 3 + c] - rgb[i * 3 + c]; });
            blur(p, q, w, h, kFine * S);
            rows(h, [&](int y) { for (size_t i = (size_t)y * w, e = i + w; i < e; ++i) rgb[i * 3 + c] += colour * (p[i] - q[i]); });
        }
        std::vector<float> f;
        rows(h, [&](int y) { for (int x = 0; x < w; ++x) p[(size_t)y * w + x] = rc[(size_t)(y / S) * W + x / S]; });
        blur(p, f, w, h, kFrames * S);
        rows(h, [&](int y) { for (size_t i = (size_t)y * w, e = i + w; i < e; ++i) { p[i] = 0; for (int c = 0; c < 3; ++c) p[i] += lum[c] * wb[c] * rgb[i * 3 + c]; } });
        blur(p, q, w, h, kBlur * S);
        // the added detail holds no checkerboard: its part at the highest diagonal frequency (0 at DC and along both axes) is taken out
        std::vector<float> e(p.size());
        rows(h, [&](int y) {
            const size_t u = (size_t)std::max(y - 1, 0) * w, c = (size_t)y * w, d = (size_t)std::min(y + 1, h - 1) * w;
            auto D = [&](size_t i) { return p[i] - q[i]; };
            for (int x = 0; x < w; ++x) {
                const int l = std::max(x - 1, 0), g = std::min(x + 1, w - 1);
                const float k = (D(u + l) + D(u + g) + D(d + l) + D(d + g) - 2 * (D(u + x) + D(d + x) + D(c + l) + D(c + g)) + 4 * D(c + x)) / 16;
                e[c + x] = D(c + x) - checker * k;
            }
        });
        rows(h, [&](int y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = (size_t)y * w + x;
                float t = std::clamp((f[i] - kFramesLo) / (kFramesHi - kFramesLo), 0.0f, 1.0f);
                t *= t * (3 - 2 * t);
                const float m = std::max(q[i], 0.0f), lim = rel * m + sds * std::sqrt(std::max(a[1] * m + b[1], 0.0f) / 2);   // sd of one frame's brightness, about
                float u = std::clamp((m / std::sqrt(std::max(a[1] * m + b[1], 1e-12f)) - kSnrLo) / (kSnrHi - kSnrLo), 0.0f, 1.0f);
                u *= u * (3 - 2 * u);                                    // clean (bright) areas are sharp already: less there
                float d = t * std::clamp(detail * (1 - u * (1 - kClean)) * e[i], -lim, lim);
                d = std::max(d, -floorShare * std::max(p[i], 0.0f));     // a grain dip near black is not dug deeper (black dots)
                for (int c = 0; c < 3; ++c) rgb[i * 3 + c] += d / wb[c];
            }
        });
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

private:
    static void rows(int n, const std::function<void(int)>& f) {
        const int T = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 4);
        std::vector<std::thread> th;
        for (int k = 0; k < T; ++k) th.emplace_back([&, k] { for (int i = k; i < n; i += T) f(i); });
        for (auto& t : th) t.join();
    }
    static void blur(const std::vector<float>& in, std::vector<float>& out, int w, int h, float s) {
        const int r = (int)std::ceil(3 * s);
        std::vector<float> k(r + 1), t(in.size());
        float z = 0;
        for (int i = 0; i <= r; ++i) k[i] = std::exp(-i * i / (2 * s * s)), z += i ? 2 * k[i] : k[i];
        for (float& i : k) i /= z;
        out.resize(in.size());
        rows(h, [&](int y) {
            const float* p = &in[(size_t)y * w];
            for (int x = 0; x < w; ++x) { float o = k[0] * p[x]; for (int i = 1; i <= r; ++i) o += k[i] * (p[std::max(x - i, 0)] + p[std::min(x + i, w - 1)]); t[(size_t)y * w + x] = o; }
        });
        rows(h, [&](int y) {
            float* o = &out[(size_t)y * w];
            for (int x = 0; x < w; ++x) o[x] = k[0] * t[(size_t)y * w + x];
            for (int i = 1; i <= r; ++i) { const float *u = &t[(size_t)std::max(y - i, 0) * w], *d = &t[(size_t)std::min(y + i, h - 1) * w]; for (int x = 0; x < w; ++x) o[x] += k[i] * (u[x] + d[x]); }
        });
    }
};

}  // namespace mfsrv2

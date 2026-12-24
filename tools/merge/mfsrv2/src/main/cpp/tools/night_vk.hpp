// SPDX-License-Identifier: Apache-2.0
// D131 night cleaner on the GPU (shaders nc_*.comp; Python twin python/mfsrv2/night.py). Works on the merge before the colour stage and only where
// the merged picture is noisy; where brightness stands 25 noise units above black the finished picture stays bit for bit.
//   1. every 64th .. 2nd pixel: broad colour, averaged only over places that agree within the KNOWN noise of that size, judged on a calmer copy
//   2. five sizes of detail, each kept as far as it stands above the known noise: a clean pilot
//   3. full size: mean of similar pixels by the pilot, then even film grain and measured fine texture back on brightness
// Runs on the 1x grid; at 2x the change is enlarged. No statistics of the picture are needed: all noise levels follow from the noise model.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <thread>
#include <vector>

namespace mfsrv2 {

struct NightPush {  // shaders/nodes/nc.glsl
    int32_t W, H, y0, rows, s, f, w, h;
    float a[3], b[3], wbR, wbB, n0, n1;
    int32_t out0, level;
};
static_assert(sizeof(NightPush) == 80);

class NightCleaner {
public:
    // noise power per detail size (1, 2, 4, 8, 16 px) of the merge in units of one merged pixel: brightness, colours (measured on flat night crops)
    static constexpr float kLuma[5] = {0.15f, 0.13f, 0.051f, 0.015f, 0.0052f}, kColour[5] = {0.056f, 0.056f, 0.029f, 0.0098f, 0.0032f};
    // colour noise of f x f means: kArea / f^2 for f = 4, 8, 16, 32, 64; kArea2: f = 2
    static constexpr float kArea[5] = {1.3f, 2.3f, 3.0f, 3.6f, 3.6f}, kArea2 = 0.8f;
    static constexpr float kClean = 25.0f;
    static constexpr int kStrip = 256, kHalo = 40;
    double ms = 0, cpuMs = 0;
    int strips = 0, all = 0;                                                        // strips cleaned, strips of the image
    std::map<std::string, double> passMs;

    // rgb: finished picture (changed in place), before: merge without colour and texture steps, both (W s) x (H s); Rc: W x H merged frames - 1
    void run(Gpu& g, Pixels& rgb, const Pixels& before, const std::vector<float>& Rc, int W, int H, int s, const float a[3], const float b[3], float wbR, float wbB) {
        auto now = [] { return std::chrono::steady_clock::now(); };
        auto t0 = now();
        const int QW = (W + 3) / 4, QH = (H + 3) / 4;
        std::vector<float> lev((size_t)QW * QH * 4);
        std::vector<uint8_t> noisy((size_t)QH, 0);
        levels(before, Rc, W, H, s, a, b, wbR, wbB, QW, QH, lev, noisy);
        cpuMs = std::chrono::duration<double, std::milli>(now() - t0).count();
        all = (H + kStrip - 1) / kStrip;
        std::vector<int> todo;
        for (int c0 = 0; c0 < H; c0 += kStrip) {
            const int q0 = c0 / 4, q1 = std::min((c0 + kStrip + 3) / 4, QH);
            if (std::any_of(noisy.begin() + q0, noisy.begin() + q1, [](uint8_t v) { return v != 0; })) todo.push_back(c0);
        }
        strips = (int)todo.size();
        if (todo.empty()) return;

        auto number = [](const char* n, float v) { const char* e = std::getenv(n); return e && *e ? (float)std::atof(e) : v; };
        const float strength = number("MFSRV2_NIGHT_COLOUR", 1), grain = number("MFSRV2_NIGHT_GRAIN", 1);   // MFSRv2 Lab
        NightPush p{};
        p.W = W, p.H = H, p.s = s, p.wbR = wbR, p.wbB = wbB;
        for (int i = 0; i < 3; ++i) p.a[i] = a[i], p.b[i] = b[i];
        constexpr VkFormat k16 = VK_FORMAT_R16G16B16A16_SFLOAT;
        const int maxRows = std::min(kStrip + 2 * kHalo, (H + 3) / 4 * 4), hw = (W + 1) / 2, hr = maxRows / 2;
        auto full = [&](const char* n) { return g.img(W, maxRows, k16, n); };
        auto A = full("nc prep"), B = full("nc speck"), C = full("nc t0"), D = full("nc t1"), E = full("nc mean"), F = full("nc t2"), K = full("nc pilot");
        auto h0 = g.img(hw, hr, k16, "nc h0"), h1 = g.img(hw, hr, k16, "nc h1"), h2 = g.img(hw, hr, k16, "nc h2"), h3 = g.img(hw, hr, k16, "nc h3");
        struct Dim { int w, h; };
        constexpr int N = 5;
        Dim q[N];                                                                   // grids 4, 8, 16, 32, 64
        q[0] = {QW, QH};
        for (int i = 1; i < N; ++i) q[i] = {(q[i - 1].w + 1) / 2, (q[i - 1].h + 1) / 2};
        std::unique_ptr<Image> T[N], Z[N], S[N], X[N], P[N], G[N], V[N];            // box means, + coarser change, calm copy, change; pyramid, clean pyramid, bands
        for (int i = 0; i < N; ++i) {
            for (auto* m : {&T[i], &Z[i], &S[i], &X[i], &P[i], &G[i], &V[i]}) *m = g.img(q[i].w, q[i].h, k16, "nc grid");
        }
        auto L = g.img(QW, QH, k16, "nc level");
        std::unique_ptr<Image> A32[3];                                              // mean colour of 8, 16, 32 pixels
        for (int i = 0; i < 3; ++i) A32[i] = g.img(q[i + 1].w, q[i + 1].h, k16, "nc around");
        const size_t row = (size_t)W * s * 3;
        auto io = g.buf((size_t)maxRows * s * row, "nc merged"), out = g.buf((size_t)maxRows * s * row, "nc rgb", true), rc = g.buf((size_t)maxRows * W, "nc Rc");
        auto lb = g.buf(lev.size(), "nc level");
        lb->upload(lev.data(), lev.size() * 4);
        auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
        auto li = [](auto& t) { return Res{t.get(), Res::kLinear}; };
        auto go = [&](Sequence& sq, const char* sh, const std::vector<Res>& rs, NightPush u, int w, int h, const char* tag = nullptr) {
            u.w = w, u.h = h;
            sq.beginScope(tag ? tag : sh), sq.dispatch(g.pipe(sh, rs, sizeof u), rs, &u, (uint32_t)(w + 7) / 8, (uint32_t)(h + 7) / 8), sq.endScope(), sq.barrier();
        };
        auto done = [&](Sequence& sq) {
            sq.end(), ms += sq.submitAndWait();
            for (auto& t : sq.scopeTimes()) passMs[t.first] += t.second;
        };
        auto strip = [&](Sequence& sq, int y0, int y1, bool broad) {                // merged rows -> B: noise units, specks out
            NightPush u = p;
            u.y0 = y0, u.rows = y1 - y0, u.f = broad;
            before.put(*io, (size_t)y0 * s * row, (size_t)u.rows * s * row), rc->upload(&Rc[(size_t)y0 * W], (size_t)u.rows * W * 4);
            go(sq, "nc_prep", {io.get(), rc.get(), li(L), st(A)}, u, W, u.rows);
            const int hn = (u.rows + 1) / 2;
            if (broad) {                                                            // every 2nd pixel, on the strip
                NightPush v = p;
                v.f = 2, v.out0 = W, v.level = u.rows, v.s = 0, v.y0 = 0;
                go(sq, "nc_box", {li(A), st(h0)}, v, hw, hn, "nc_box half");
                v.y0 = y0 / 2, go(sq, "nc_add", {li(h0), li(X[0]), st(h1)}, v, hw, hn, "nc_add half");
                go(sq, "nc_soft", {li(h1), st(h2)}, v, hw, hn, "nc_soft half");
                v.n0 = kArea2 / 4, v.n1 = v.n0 * strength, v.level = 4;
                go(sq, "nc_wide", {li(h1), li(h2), li(h0), st(h3)}, v, hw, hn, "nc_wide half");
            }
            u.out0 = hn;
            go(sq, "nc_speck", {li(A), li(h3), st(B)}, u, W, u.rows);
        };
        // 1. every 4th pixel of the whole image: means (T) and the pyramid (P)
        for (int c0 = 0; c0 < H; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, H), y0 = std::max(c0 - 8, 0), y1 = std::min(c1 + 8, H), skip = (c0 - y0) / 4, n = (c1 + 3) / 4 - c0 / 4;
            Sequence sq(g.ctx);
            sq.begin();
            if (c0 == 0) go(sq, "nc_level", {lb.get(), st(L)}, p, QW, QH);
            strip(sq, y0, y1, false);
            NightPush u = p;
            u.f = 4, u.y0 = skip, u.s = c0 / 4, u.out0 = W, u.level = y1 - y0;
            go(sq, "nc_box", {li(A), st(T[0])}, u, QW, n);
            u.f = 0, u.y0 = 0;
            go(sq, "nc_down", {li(B), st(h0)}, u, hw, (y1 - y0 + 1) / 2);
            u.f = c0 / 4, u.y0 = skip, u.out0 = hw, u.level = (y1 - y0 + 1) / 2;
            go(sq, "nc_down", {li(h0), st(P[0])}, u, QW, n);
            done(sq);
        }
        {
            Sequence sq(g.ctx);
            sq.begin();
            NightPush u = p;
            u.y0 = 0;
            for (int i = 1; i < 4; ++i) u.f = 2, u.s = 0, u.out0 = q[i - 1].w, u.level = q[i - 1].h, go(sq, "nc_box", {li(i == 1 ? L : A32[i - 2]), st(A32[i - 1])}, u, q[i].w, q[i].h);
            for (int i = 1; i < N; ++i) u.f = 2, u.s = 0, u.out0 = q[i - 1].w, u.level = q[i - 1].h, go(sq, "nc_box", {li(T[i - 1]), st(T[i])}, u, q[i].w, q[i].h);
            for (int i = N - 1; i >= 0; --i) {                                      // broad colour, 64 -> 4 px
                const int f = 4 << i;
                u.f = i == N - 1 ? 0 : 2;
                go(sq, "nc_add", {li(T[i]), li(X[i == N - 1 ? 0 : i + 1]), st(Z[i])}, u, q[i].w, q[i].h);
                go(sq, "nc_soft", {li(Z[i]), st(S[i])}, u, q[i].w, q[i].h);
                u.n0 = kArea[i] / (float)(f * f), u.n1 = u.n0 * strength, u.level = 6;
                go(sq, "nc_wide", {li(Z[i]), li(S[i]), li(T[i]), st(X[i])}, u, q[i].w, q[i].h);
            }
            u.f = 1, go(sq, "nc_add", {li(P[0]), li(X[0]), st(G[0])}, u, q[0].w, q[0].h);
            std::swap(P[0], G[0]);
            for (int i = 1; i < 4; ++i) u.f = 0, u.out0 = q[i - 1].w, u.level = q[i - 1].h, go(sq, "nc_down", {li(P[i - 1]), st(P[i])}, u, q[i].w, q[i].h);
            for (int i = 2; i >= 0; --i) {                                          // clean pyramid from 32 px up to 4 px (sizes 16, 8, 4)
                const std::unique_ptr<Image>& up = i == 2 ? P[3] : G[i + 1];
                u.f = 0, u.out0 = q[i + 1].h, u.level = i + 2, u.n0 = kLuma[i + 2], u.n1 = kColour[i + 2];
                go(sq, "nc_band", {li(P[i]), li(P[i + 1]), st(V[i])}, u, q[i].w, q[i].h);
                go(sq, "nc_shrink", {li(V[i]), li(up), st(G[i])}, u, q[i].w, q[i].h);
            }
            done(sq);
        }
        // 2. + 3. strips that have something to clean
        for (int c0 : todo) {
            const int c1 = std::min(c0 + kStrip, H), y0 = std::max(c0 - kHalo, 0), y1 = std::min(c1 + kHalo, H), n = y1 - y0, hn = (n + 1) / 2;
            Sequence sq(g.ctx);
            sq.begin();
            strip(sq, y0, y1, true);
            NightPush u = p;
            u.out0 = W, u.level = n, u.f = 0, u.y0 = 0;
            go(sq, "nc_down", {li(B), st(h0)}, u, hw, hn);
            u.f = y0 / 4, u.out0 = QH, u.level = 1, u.n0 = kLuma[1], u.n1 = kColour[1];
            go(sq, "nc_band", {li(h0), li(P[0]), st(h1)}, u, hw, hn);
            go(sq, "nc_shrink", {li(h1), li(G[0]), st(h2)}, u, hw, hn);
            u.f = 0, u.out0 = hn, u.level = 0, u.n0 = kLuma[0], u.n1 = kColour[0];
            go(sq, "nc_band", {li(B), li(h0), st(C)}, u, W, n, "nc_band full");
            go(sq, "nc_shrink", {li(C), li(h2), st(K)}, u, W, n, "nc_shrink full");
            go(sq, "nc_mean", {li(B), li(K), st(E)}, u, W, n);
            u.level = 0, u.f = 0, go(sq, "nc_gauss", {li(E), li(E), st(C)}, u, W, n);
            u.f = 1, go(sq, "nc_gauss", {li(C), li(E), st(D)}, u, W, n);
            u.level = 1, u.f = 0, go(sq, "nc_gauss", {li(D), li(E), st(C)}, u, W, n);
            u.f = 1, go(sq, "nc_gauss", {li(C), li(E), st(F)}, u, W, n);
            u.y0 = y0, u.n0 = grain;
            go(sq, "nc_final", {li(E), li(D), li(F), li(L), li(P[0]), li(A), rc.get(), li(A32[2]), li(K), st(C)}, u, W, n);
            rgb.put(*out, (size_t)y0 * s * row, (size_t)n * s * row);
            go(sq, "nc_out", {io.get(), out.get(), li(C)}, u, W * s, n * s);
            done(sq);
            rgb.get(*out, (size_t)c0 * s * row, (size_t)(c1 - c0) * s * row, (size_t)(c0 - y0) * s * row);
        }
    }

private:
    // mean colour of every 4 x 4 pixels, and which rows of it hold noisy places
    static void levels(const Pixels& px, const std::vector<float>& Rc, int W, int H, int s, const float a[3], const float b[3], float wbR, float wbB, int QW, int QH, std::vector<float>& lev,
                       std::vector<uint8_t>& noisy) {
        std::atomic<int> next{0};
        auto work = [&] {
            const int n = 4 * s;
            std::vector<float> r((size_t)W * s * 3);
            for (int qy; (qy = next++) < QH;) {
                std::vector<float> sum((size_t)QW * 4, 0.0f);
                for (int y = qy * n; y < std::min((qy + 1) * n, H * s); ++y) {
                    toFloat(r.data(), &px.v[(size_t)y * W * s * 3], r.size());
                    for (int x = 0; x < W * s; ++x) {
                        float* o = &sum[(size_t)(x / n) * 4];
                        for (int c = 0; c < 3; ++c) o[c] += r[(size_t)x * 3 + c];
                        o[3] += 1;
                    }
                }
                for (int x = 0; x < QW; ++x) {
                    float* o = &sum[(size_t)x * 4];
                    for (int c = 0; c < 3; ++c) o[c] /= o[3];
                    const float k[3] = {wbR, 1, wbB};
                    float v = 0, m = 0;
                    for (int c = 0; c < 3; ++c) v += (c == 1 ? 2.0f : 1.0f) * k[c] * k[c] * (a[c] * std::max(o[c], 0.0f) + b[c]), m += (c == 1 ? 0.5f : 0.25f) * k[c] * o[c];
                    const float fr = 1 + Rc[(size_t)std::min(4 * qy + 1, H - 1) * W + std::min(4 * x + 1, W - 1)];
                    if (0.8f * m < 1.1f * kClean * std::sqrt(v / (16 * std::max(fr, 1.0f)))) noisy[qy] = 1;
                    o[3] = 1;
                }
                std::copy(sum.begin(), sum.end(), lev.begin() + (size_t)qy * QW * 4);
            }
        };
        std::vector<std::thread> th;
        for (unsigned i = 1; i < std::min(std::max(std::thread::hardware_concurrency(), 1u), 4u); ++i) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
    }
};

}  // namespace mfsrv2

// SPDX-License-Identifier: Apache-2.0
// D108 on the GPU (shaders ld_*.comp; python/mfsrv2/single.py luma_dct): the merge keeps every frame's sharpness (thin kernels everywhere) and
// brightness noise is taken out afterwards in 8 x 8 DCT blocks: a thresholded pilot, then a Wiener filter with the pilot's energy.
#pragma once
#include "chroma_vk.hpp"

#include <algorithm>
#include <cmath>

namespace mfsrv2 {

struct LumaDctPush {
    int32_t W, H, y0, rows, s, BX, BY;
    float thr, wien, q[3], b, keep, p[8];
};

class LumaDct {
public:
    static constexpr float kThreshold = 2.5f, kWiener = 0.3f, kKernelShare = 0.9f, kKeep = 0.6f;
    double ms = 0;
    std::map<std::string, double> passMs;
    // Noise spectrum of a flat merge kernel of std `sigma` raw px (bench/luma_dct_table.py), log-linear in between.
    static void spectrum(double sigma, int s, float out[8]) {
        static constexpr int N = 9;
        static constexpr double S[N] = {.15, .2, .25, .3, .4, .5, .65, .8, 1.0};
        static constexpr double T[2][N][8] = {
            {{2.2041, 2.1735, 2.1293, 2.1938, 2.1858, 2.2147, 2.2202, 2.1854}, {1.9014, 1.8602, 1.8166, 1.8522, 1.8182, 1.8306, 1.8143, 1.7814},
             {1.7268, 1.6713, 1.6177, 1.6075, 1.5426, 1.5188, 1.4701, 1.4279}, {1.6248, 1.5500, 1.4774, 1.4153, 1.3147, 1.2455, 1.1594, 1.1027},
             {1.5219, 1.4006, 1.2788, 1.1209, 0.9496, 0.7978, 0.6527, 0.5703}, {1.4715, 1.3094, 1.1426, 0.9172, 0.6938, 0.4964, 0.3339, 0.2465},
             {1.4397, 1.2350, 1.0178, 0.7314, 0.4661, 0.2562, 0.1179, 0.0557}, {1.4664, 1.2196, 0.9671, 0.6392, 0.3493, 0.1478, 0.0483, 0.0214},
             {1.4713, 1.1898, 0.9148, 0.5703, 0.2748, 0.0932, 0.0313, 0.0371}},
            {{3.2358, 3.0552, 2.8519, 2.5438, 1.9478, 1.8098, 1.5212, 1.3268}, {3.0784, 2.8351, 2.5602, 2.1534, 1.3631, 1.2640, 0.9396, 0.7286},
             {2.9354, 2.6134, 2.2627, 1.7810, 0.9452, 0.8406, 0.5354, 0.3525}, {2.7843, 2.3823, 1.9638, 1.4333, 0.6574, 0.5383, 0.2917, 0.1590},
             {2.4865, 1.9430, 1.4287, 0.8672, 0.3155, 0.1985, 0.0797, 0.0296}, {2.3513, 1.6585, 1.0555, 0.5052, 0.1466, 0.0644, 0.0205, 0.0061},
             {2.6620, 1.6274, 0.7887, 0.2387, 0.0453, 0.0118, 0.0055, 0.0041}, {2.5847, 1.4512, 0.5873, 0.1316, 0.0256, 0.0132, 0.0105, 0.0095},
             {2.5260, 1.3387, 0.4792, 0.0975, 0.0265, 0.0228, 0.0194, 0.0168}}};
        sigma = std::min(std::max(sigma, S[0]), S[N - 1]);
        int i = 0;
        while (i < N - 2 && sigma > S[i + 1]) ++i;
        const double f = (sigma - S[i]) / (S[i + 1] - S[i]);
        for (int k = 0; k < 8; ++k) out[k] = (float)std::exp((1 - f) * std::log(T[s > 1][i][k]) + f * std::log(T[s > 1][i + 1][k]));
    }
    // Noise variance x frames of each merged channel, from the measured motion: with thin kernels it depends on where the frames' samples fall.
    // Median over tiles of the mean over pixel positions of sum w^2 / (sum w)^2. flow: one image (NY x NX x 2, raw px) per moving frame.
    static void noiseFromMotion(const std::vector<cpu::Img<float>>& flow, double sigma, int s, double eff[3]) {
        const size_t n = flow.empty() ? 0 : flow[0].v.size() / 2, step = std::max<size_t>(n / 1500, 1);
        const double sg = kKernelShare * sigma, g = 0.5 / (sg * sg);
        std::vector<double> all[3];
        for (size_t t = 0; t < n; t += step) {
            double e[3] = {};
            const int P = 2 * s;                                                   // output positions of one RGGB quad
            for (int py = 0; py < P; ++py)
                for (int px = 0; px < P; ++px) {
                    const double qx = (px + 0.5) / s - 0.5, qy = (py + 0.5) / s - 0.5;
                    double A[3] = {}, B[3] = {};
                    for (size_t f = 0; f <= flow.size(); ++f) {
                        const double X = qx + (f ? flow[f - 1].v[2 * t] : 0.f), Y = qy + (f ? flow[f - 1].v[2 * t + 1] : 0.f);
                        const int cx = (int)std::floor(X + 0.5), cy = (int)std::floor(Y + 0.5);
                        for (int y = cy - 1; y <= cy + 1; ++y)
                            for (int xx = cx - 1; xx <= cx + 1; ++xx) {
                                const int c = (y & 1) + (xx & 1);
                                const double w = std::exp(-g * ((xx - X) * (xx - X) + (y - Y) * (y - Y)) * (c == 1 ? 1.0 : 0.5));
                                A[c] += w, B[c] += w * w;
                            }
                    }
                    for (int c = 0; c < 3; ++c) e[c] += B[c] / std::max(A[c] * A[c], 1e-30) * (double)(flow.size() + 1) / (P * P);
                }
            for (int c = 0; c < 3; ++c) all[c].push_back(e[c]);
        }
        for (int c = 0; c < 3; ++c) {
            eff[c] = 1;
            if (all[c].empty()) continue;
            std::nth_element(all[c].begin(), all[c].begin() + (ptrdiff_t)(all[c].size() / 2), all[c].end());
            eff[c] = all[c][all[c].size() / 2];
        }
    }
    // sigma: std of the merge kernel in flat areas, raw px. s: output scale (1 or 2).
    void run(Gpu& g, std::vector<float>& rgb, const std::vector<float>& Rc, int OW, int OH, int s, const float a[3], const float b[3], float wbR, float wbB,
             const float om[3], const double eff[3], double sigma) {
        LumaDctPush p{};
        p.W = OW, p.H = OH, p.s = s;
        // Brightness noise of one frame after the colour step: that step keeps the base om . (wbR R, G, wbB B) and makes the colour differences
        // smooth, so all channels carry the base's noise. eff: noise of each channel in the merge, from the measured motion.
        const double x = std::getenv("MFSRV2_LUMA_X") ? std::atof(std::getenv("MFSRV2_LUMA_X")) : 1.0, wb[3] = {wbR, 1.0, wbB}, L = 0.25 / wbR + 0.5 + 0.25 / wbB;
        for (int i = 0; i < 3; ++i) {
            const double v = x * L * L * om[i] * om[i] * wb[i] * wb[i] * eff[i];
            p.q[i] = (float)(v * a[i]), p.b += (float)(v * b[i]);
        }
        p.keep = std::getenv("MFSRV2_LUMA_KEEP") ? (float)std::atof(std::getenv("MFSRV2_LUMA_KEEP")) : kKeep;
        p.thr = kThreshold * kThreshold, p.wien = kWiener;
        spectrum(kKernelShare * sigma, s, p.p);
        float mean = 0;
        for (float v : p.p) mean += v / 8;
        for (float& v : p.p) v /= mean;
        constexpr int kStrip = 256, halo = 24;                                     // two overlapping block steps: 14 rows, multiple of 4
        const int maxRows = kStrip + 2 * halo, BX = OW / 4 + 2, BYmax = maxRows / 4 + 2;
        p.BX = BX;
        auto d0 = g.img(4 * BX + 8, 4 * BYmax + 8, VK_FORMAT_R32_SFLOAT, "ld pilot blocks", 4), d1 = g.img(4 * BX + 8, 4 * BYmax + 8, VK_FORMAT_R32_SFLOAT, "ld blocks", 4);
        auto w0 = g.buf((size_t)BX * BYmax, "ld pilot weights"), w1 = g.buf((size_t)BX * BYmax, "ld weights");
        auto in = g.buf((size_t)maxRows * OW * 3, "ld in"), out = g.buf((size_t)maxRows * OW * 3, "ld out"), rc = g.buf((size_t)(maxRows / s + 1) * (OW / s), "ld Rc");
        std::vector<float> strip((size_t)maxRows * OW * 3), keep, next;            // rows above a strip must be the unfiltered ones
        for (int c0 = 0; c0 < OH; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, OH), y0 = std::max(c0 - halo, 0), y1 = std::min(c1 + halo, OH);
            p.y0 = y0, p.rows = y1 - y0, p.BY = (p.rows + 3) / 4 + 1;
            std::memcpy(strip.data(), &rgb[(size_t)y0 * OW * 3], (size_t)p.rows * OW * 12);
            if (c0) std::memcpy(strip.data(), keep.data(), keep.size() * 4);
            const int k0 = std::max(c1 - halo, 0);
            next.assign(strip.begin() + (ptrdiff_t)((size_t)(k0 - y0) * OW * 3), strip.begin() + (ptrdiff_t)((size_t)(c1 - y0) * OW * 3));
            in->upload(strip.data(), (size_t)p.rows * OW * 12);
            rc->upload(&Rc[(size_t)(y0 / s) * (OW / s)], (size_t)((p.rows + s - 1) / s) * (OW / s) * 4);
            Sequence q(g.ctx);
            q.begin();
            auto go = [&](const char* sh, const std::vector<Res>& rs, int gx, int gy) {
                q.beginScope(sh), q.dispatch(g.pipe(sh, rs, sizeof p), rs, &p, (uint32_t)gx, (uint32_t)gy), q.endScope(), q.barrier();
            };
            auto st = [](auto& t) { return Res{t.get(), Res::kStore, -1}; };
            auto nr = [](auto& t) { return Res{t.get(), Res::kNearest, -1}; };
            go("ld_block", {in.get(), rc.get(), st(d0), w0.get()}, (OW + 3) / 4 + 1, p.BY);
            go("ld_wiener", {in.get(), rc.get(), st(d1), w1.get(), nr(d0), w0.get()}, (OW + 3) / 4 + 1, p.BY);
            go("ld_final", {in.get(), out.get(), nr(d1), w1.get()}, (OW + 7) / 8, (p.rows + 7) / 8);
            q.end();
            ms += q.submitAndWait();
            for (auto& t : q.scopeTimes()) passMs[t.first] += t.second;
            out->download(strip.data(), (size_t)p.rows * OW * 12);
            std::memcpy(&rgb[(size_t)c0 * OW * 3], &strip[(size_t)(c0 - y0) * OW * 3], (size_t)(c1 - c0) * OW * 12);
            keep.swap(next);
        }
    }
};

}  // namespace mfsrv2

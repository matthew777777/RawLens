// SPDX-License-Identifier: Apache-2.0
// D66 / D66b on the GPU (shaders cd_*.comp): colour noise after the merge, guided by green, limited to noise-sized changes; a wide pass
// where few frames merged, then a fine pass; before them the colour-difference low-pass (D81, dl_*.comp). One upload and one download per strip:
// the stages follow each other on the GPU, each a halo behind the one before, with ring buffers of finished rows between them. Every row is
// computed once per stage from finished rows of the stage before, so the strip height changes nothing.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace mfsrv2 {

struct ChromaPush {  // shaders/nodes/cd.glsl
    int32_t W, H, y0, rows, radius, dir, s, stage;
    float a[3], b[3];
    float wbR, wbB, strength, limit, wideFrames, noisyLo, noisyHi;
    float om[3];   // D80
    float sigA, sigB;   // D81
    int32_t rel;        // D84: colour relative to brightness
    int32_t out0, out1, ringIn, ringOut;
};
static_assert(sizeof(ChromaPush) <= 128);

class ChromaDenoiser {
public:
    static constexpr int kWide = 10, kFine = 3, kStrip1 = 512, kStrip2 = 256;   // radii in raw px (x s); strip core rows at 1x and 2x (512 at 2x: 2 % faster, GPU peak 818 -> 997 MiB)
    static constexpr float kStrength = 2.0f, kWideLimit = 3.0f, kFineLimit = 1.5f, kWideFrames = 3.0f, kNoisyLo = 0.05f, kNoisyHi = 0.25f;
    double ms = 0;
    std::map<std::string, double> passMs;   // GPU ms per pass (where timestamps work)

    // D80 (single.py base_weights): weights of the brightness base, inverse noise variance at the image's mean levels, green >= 0.5.
    static void baseWeights(const Pixels& rgb, const float a[3], const float b[3], float wbR, float wbB, float om[3]) {
        if (std::getenv("MFSRV2_CD_GREEN_BASE")) { om[0] = 0, om[1] = 1, om[2] = 0; return; }
        double m[3] = {0, 0, 0};
        const size_t n = rgb.size() / 3;
        constexpr size_t kPart = 4096;
        float t[3 * kPart];
        size_t used = 0;
        for (size_t o = 0; o < n; o += 8 * kPart) {                     // an eighth of the image is plenty for a mean
            const size_t c = std::min(kPart, n - o);
            toFloat(t, &rgb.v[3 * o], 3 * c);
            float u[3] = {0, 0, 0};
            for (size_t i = 0; i < c; ++i) u[0] += t[3 * i], u[1] += t[3 * i + 1], u[2] += t[3 * i + 2];
            for (int k = 0; k < 3; ++k) m[k] += u[k];
            used += c;
        }
        const double k[3] = {wbR, 1.0, wbB}, h[3] = {1.0, 0.5, 1.0};
        double v[3], vmax = 0, iv[3], sum = 0;
        for (int c = 0; c < 3; ++c) v[c] = k[c] * k[c] * (a[c] * std::max(m[c] / std::max<size_t>(used, 1), 0.0) + b[c]) * h[c], vmax = std::max(vmax, v[c]);
        for (int c = 0; c < 3; ++c) iv[c] = 1.0 / std::max(v[c], 1e-3 * vmax + 1e-20), sum += iv[c];
        for (int c = 0; c < 3; ++c) om[c] = (float)(iv[c] / sum);
        if (om[1] < 0.5f) { const float f = 0.5f / (1.0f - om[1]); om[0] *= f, om[2] *= f, om[1] = 0.5f; }
    }

    // rgb: (OH x OW x 3) output, modified in place. Rc: (OH / s) x (OW / s). a, b: noise model per channel; wb: R and B gains.
    // D81 (single.py diff_lowpass): wbR R - G, wbB B - G low-passed (sigma 0.6 s) where colour is smooth, before the colour denoise.
    static constexpr float kDiffSigma = 0.6f, kEdgeSigma = 0.7f, kEdgeNorm = 2.0f, kEdgeBlur = 1.0f;
    void diffLowpass(Gpu& g, Pixels& rgb, int OW, int OH, int s, float wbR, float wbB) {
        ChromaPush p{};
        p.W = OW, p.H = OH, p.s = s, p.wbR = wbR, p.wbB = wbB;
        chain(g, rgb, rgb, nullptr, p, true, false);
    }

    // src: the image before (may be rgb itself)
    void run(Gpu& g, Pixels& rgb, const Pixels& src, const std::vector<float>& Rc, int OW, int OH, int s, const float a[3], const float b[3], float wbR, float wbB) {
        ChromaPush p{};
        p.W = OW, p.H = OH, p.s = s, p.wbR = wbR, p.wbB = wbB, p.strength = std::getenv("MFSRV2_CD_STRENGTH") ? (float)std::atof(std::getenv("MFSRV2_CD_STRENGTH")) : kStrength, p.wideFrames = kWideFrames, p.noisyLo = kNoisyLo, p.noisyHi = kNoisyHi;
        if (std::getenv("MFSRV2_NO_NOISY_WIDE")) p.noisyLo = p.noisyHi = 0;
        for (int i = 0; i < 3; ++i) p.a[i] = a[i], p.b[i] = b[i];
        baseWeights(src, a, b, wbR, wbB, p.om);
        p.rel = std::getenv("MFSRV2_ADDITIVE_CHROMA") ? 0 : 1;
        chain(g, rgb, src, &Rc, p, !std::getenv("MFSRV2_NO_DIFFLP"), true);
    }

private:
    static void ringPut(const Pixels& px, Buffer& b, int ring, size_t row, int r0, int r1) {
        for (int r = r0; r < r1;) { const int n = std::min(r1 - r, ring - r % ring); px.put(b, r * row, n * row, (r % ring) * row), r += n; }
    }
    static void ringGet(Pixels& px, Buffer& b, int ring, size_t row, int r0, int r1) {
        for (int r = r0; r < r1;) { const int n = std::min(r1 - r, ring - r % ring); px.get(b, r * row, n * row, (r % ring) * row), r += n; }
    }

    // low: colour-difference low-pass (D81); guided: the wide and the fine pass (D66)
    void chain(Gpu& g, Pixels& rgb, const Pixels& src, const std::vector<float>* Rc, const ChromaPush& p0, bool low, bool guided) {
        const int OW = p0.W, OH = p0.H, s = p0.s, kStrip = s == 1 ? kStrip1 : kStrip2;
        auto rad = [&](float sg) { return (int)(4.0f * sg * s + 0.5f); };
        struct Stage { int kind, halo; };                                               // kind 0 = low-pass, 1 = wide, 2 = fine
        std::vector<Stage> st;
        if (low) st.push_back({0, (std::max(rad(kEdgeSigma) + rad(kEdgeNorm) + 1 + rad(kEdgeBlur), rad(kDiffSigma)) + 1) / 2 * 2});   // e at a core row needs q2 and q this far away
        if (guided) st.push_back({1, 2 * kWide * s}), st.push_back({2, 2 * kFine * s});
        if (st.empty()) return;
        int lagAll = 0;
        for (size_t i = 1; i < st.size(); ++i) lagAll += st[i].halo;
        // the last strip also takes the rows the later stages are behind; core rows + the halo on both sides
        int maxRows = 0, behind = 0;
        for (size_t i = 0; i < st.size(); ++i) behind += i ? st[i].halo : 0, maxRows = std::max(maxRows, kStrip + behind + 2 * st[i].halo);
        maxRows = std::min(maxRows, OH + 1);
        const int ring = std::min(kStrip + lagAll + 2 * kWide * 2 * s, OH);              // rows a stage still needs + the new ones
        const int ringCpu = std::min(ring + kStrip, OH);                                 // first and last ring: the CPU is a strip ahead or behind there
        const size_t row = (size_t)OW * 3;
        std::vector<std::unique_ptr<Buffer>> io;
        for (size_t i = 0; i <= st.size(); ++i) io.push_back(g.buf((i == 0 || i == st.size() ? ringCpu : ring) * row, "cd rows", true));
        auto tex = [&](VkFormat f, const char* n) { return g.img(OW, maxRows, f, n); };
        constexpr VkFormat k16 = VK_FORMAT_R16G16B16A16_SFLOAT, k32 = VK_FORMAT_R32G32B32A32_SFLOAT;
        auto t0 = tex(k16, "cd t0"), t1 = tex(k16, "cd t1"), t2 = tex(k16, "cd t2"), t3 = tex(k16, "cd t3");
        std::unique_ptr<Image> n1, n3;                                                   // colour edge: two values and one value per pixel
        if (low) n1 = tex(VK_FORMAT_R16G16_SFLOAT, "cd n1"), n3 = tex(VK_FORMAT_R16_SFLOAT, "cd n3");
        std::unique_ptr<Image> s0, s1;                                                   // sums of squares: FP32
        std::unique_ptr<Buffer> rcs[2][2];
        if (guided) {
            s0 = tex(k32, "cd s0"), s1 = tex(k32, "cd s1");
            for (auto& t : rcs) for (auto& r : t) r = g.buf((size_t)(maxRows / s + 2) * (OW / s), "cd Rc");
        }
        std::vector<int> done(st.size(), 0);                                             // rows finished per stage
        int loaded = 0;
        auto sto = [](auto& t) { return Res{t.get(), Res::kStore}; };
        auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
        StripPair pair(g);
        pair.pass = [&](const std::string& k, double t) { passMs[k] += t; };
        while (done.back() < OH) {
            auto& rc = rcs[pair.slot()];
            const int first = std::min(done[0] + kStrip, OH), need = std::min(first + st[0].halo, OH);
            ringPut(src, *io[0], ringCpu, row, loaded, need), loaded = need;
            Sequence& q = pair.begin();
            const int out0 = done.back();
            for (size_t i = 0; i < st.size(); ++i) {
                ChromaPush p = p0;
                const int c0 = done[i], have = i ? done[i - 1] : first, c1 = i ? (have == OH ? OH : have - st[i].halo) : first;
                if (c1 <= c0) continue;
                const int y0 = std::max(c0 - st[i].halo, 0) / 2 * 2, y1 = std::min(c1 + st[i].halo, OH);
                p.y0 = y0, p.rows = y1 - y0, p.out0 = c0, p.out1 = c1, p.ringIn = i ? ring : ringCpu, p.ringOut = i + 1 == st.size() ? ringCpu : ring;
                done[i] = c1;
                Buffer *in = io[i].get(), *out = io[i + 1].get();
                const char* tag = i || guided ? (st[i].kind == 0 ? "dl:" : st[i].kind == 1 ? "wide:" : "fine:") : "dl:";
                auto go = [&](const char* sh, const std::vector<Res>& rs, const ChromaPush& pp) {
                    q.beginScope(std::string(tag) + sh), q.dispatch(g.pipe(sh, rs, sizeof(ChromaPush)), rs, &pp, (uint32_t)(pp.W + 7) / 8, (uint32_t)(pp.rows + 7) / 8), q.endScope(), q.barrier();
                };
                if (st[i].kind == 0) {
                    auto gs = [&](const char* sh, auto& a, auto& b, int dir, float A, float B) { ChromaPush pp = p; pp.dir = dir, pp.sigA = A * s, pp.sigB = B * s; go(sh, {nr(a), sto(b)}, pp); };
                    go("dl_prep", {in, sto(t0)}, p);
                    gs("dl_gauss", t0, t1, 0, kEdgeSigma, kDiffSigma), gs("dl_gauss", t1, t2, 1, kEdgeSigma, kDiffSigma);   // t2: q (.xy), blurred differences (.zw)
                    gs("dl_gaussx", t2, n1, 0, kEdgeNorm, 0);
                    ChromaPush e = p, f = p;
                    e.sigA = kEdgeNorm * s, f.sigA = kEdgeBlur * s;
                    go("dl_edge", {nr(t2), nr(n1), sto(n3)}, e);
                    gs("dl_gaussx", n3, n1, 0, kEdgeBlur, 0);
                    go("dl_final", {in, nr(t2), nr(n1), out}, f);
                    continue;
                }
                const bool wide = st[i].kind == 1;
                p.stage = wide ? 0 : 1, p.limit = wide ? kWideLimit : kFineLimit, p.radius = (wide ? kWide : kFine) * s;
                rc[p.stage]->upload(&(*Rc)[(size_t)(y0 / s) * (OW / s)], (size_t)((p.rows + s - 1) / s) * (OW / s) * 4);
                go("cd_prep", {in, rc[p.stage].get(), sto(t0), sto(t1)}, p);
                if (wide) {                                                               // D95: the coefficients on the half grid (fast guided filter)
                    ChromaPush h = p;
                    h.W = (OW + 1) / 2, h.H = (OH + 1) / 2, h.y0 = y0 / 2, h.rows = (p.rows + 1) / 2, h.radius = std::max(p.radius / 2, 1);
                    ChromaPush hd = h, hy = h, f = p;
                    hd.radius = OW, hd.dir = p.rows, h.dir = 0, hy.dir = 1, f.dir = 2;
                    if (!h0) h0 = g.img(h.W, maxRows / 2 + 1, k16, "cd h0"), h1 = g.img(h.W, maxRows / 2 + 1, k16, "cd h1"), h2 = g.img(h.W, maxRows / 2 + 1, k16, "cd h2"), h3 = g.img(h.W, maxRows / 2 + 1, k16, "cd h3");
                    go("cd_down", {nr(t0), nr(t1), sto(h0), sto(h1)}, hd);
                    go("cd_statsx", {nr(h0), nr(h1), sto(s0), sto(s1)}, h);
                    go("cd_aby", {nr(s0), nr(s1), sto(h0)}, h);
                    go("cd_box", {nr(h0), nr(h1), sto(h2), sto(h3)}, h);
                    go("cd_box", {nr(h2), nr(h3), sto(h0), sto(h1)}, hy);
                    go("cd_final", {in, nr(t0), nr(t1), nr(h0), nr(h1), out}, f);        // h1 = box means of q1 (D66c)
                } else {
                    go("cd_statsx", {nr(t0), nr(t1), sto(s0), sto(s1)}, p);
                    go("cd_aby", {nr(s0), nr(s1), sto(t2)}, p);
                    go("cd_boxx", {nr(t2), sto(t3)}, p);
                    go("cd_finaly", {in, nr(t0), nr(t1), nr(t3), out}, p);
                }
            }
            pair.submit([&, out0, out1 = done.back()] { ringGet(rgb, *io[st.size()], ringCpu, row, out0, out1); });
        }
        pair.finish(), ms += pair.ms;
        h0.reset(), h1.reset(), h2.reset(), h3.reset();
    }
    std::unique_ptr<Image> h0, h1, h2, h3;                                               // half grid of the wide pass
};

}  // namespace mfsrv2

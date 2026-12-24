// SPDX-License-Identifier: Apache-2.0
// D92 on the GPU (shaders sg_*.comp, python/mfsrv2/scene_gate.py): the learned scene-change gate, after the merge and before the colour
// steps, 1x only. Inputs: the merged image, the single-frame image (StripMerger::sfOut), Rc, the reference RAW. Runs on the finished
// image in horizontal strips with a halo, like the colour stage. Layout D92b (scene_gate.apply_b): amplitudes and features on the even
// pixel grid, the network on that grid pooled 1 or 2 x. Weights: scene_gate.export_bin layout (5492 floats + pool).
#pragma once
#include "gpu.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mfsrv2 {

struct SgPush {  // shaders/nodes/sg.glsl
    int32_t W, H, y0, rows, layer, frames, pool, pad1;
    float a, b, black, white;
};

class SceneGate {
public:
    // halo: Gaussian 6 + box 3 rows, network reach (8 + 1 + 1) cells of 2 pool rows; strips and halo multiples of 4 (pool <= 2)
    static constexpr int kStrip = 512, kHalo = 64, kWeights = 5493;
    double ms = 0;
    std::vector<std::pair<std::string, double>> passMs;   // GPU ms per pass, summed over strips

    bool load(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        w.resize(kWeights);
        const size_t n = std::fread(w.data(), 4, kWeights, f);
        std::fclose(f);
        hash = 1469598103934665603ull;                             // FNV-1a of the weights: pipelines are cached per weights file
        for (float v : w) { uint32_t u; std::memcpy(&u, &v, 4); hash = (hash ^ u) * 1099511628211ull; }
        return n == (size_t)kWeights && (w.back() == 1.0f || w.back() == 2.0f);
    }

    // rgb, single: (H x W x 3); Rc: (H x W) sum of r over the moving frames; raw: reference RAW (H x W). rgb is corrected in place.
    void run(Gpu& g, std::vector<float>& rgb, const std::vector<float>& single, const std::vector<float>& Rc, const uint16_t* raw, int W, int H,
             float black, float white, float a, float b, int frames) {
        const int upto = std::getenv("MFSRV2_SG_UPTO") ? std::atoi(std::getenv("MFSRV2_SG_UPTO")) : 0;
        SgPush p{};
        p.W = W, p.H = H, p.frames = frames, p.pool = (int)w.back(), p.a = a, p.b = b, p.black = black, p.white = white;
        const int maxRows = kStrip + 2 * kHalo, QW = W / 2, QR = maxRows / 2, NW = (QW + p.pool - 1) / p.pool, NR = (QR + p.pool - 1) / p.pool;
        auto img = [&](int w_, int h_, const char* n) { return g.img(w_, h_, VK_FORMAT_R32G32B32A32_SFLOAT, n); };
        auto hA = img(QW, maxRows, "sg hA"), hB = img(QW, maxRows, "sg hB"), hC = img(QW, maxRows, "sg hC");
        auto C0 = img(QW, QR, "sg C0"), C1 = img(QW, QR, "sg C1"), C2 = img(QW, QR, "sg C2"), Q0 = img(QW, QR, "sg Q0"), Q1 = img(QW, QR, "sg Q1"),
             Q2 = img(QW, QR, "sg Q2"), Q3 = img(QW, QR, "sg Q3");
        auto P0 = img(NW, NR, "sg P0"), P1 = img(NW, NR, "sg P1"), P2 = img(NW, NR, "sg P2"), P3 = img(NW, NR, "sg P3"), X0 = img(NW, NR, "sg X0"),
             X1 = img(NW, NR, "sg X1"), X2 = img(NW, NR, "sg X2"), Y0 = img(NW, NR, "sg Y0"), Y1 = img(NW, NR, "sg Y1"), Y2 = img(NW, NR, "sg Y2"),
             G = img(NW, NR, "sg G");
        auto io = g.buf((size_t)maxRows * W * 3, "sg merged"), sf = g.buf((size_t)maxRows * W * 3, "sg single"), rw = g.buf((size_t)maxRows * W, "sg raw"),
             rc = g.buf((size_t)maxRows * W, "sg Rc"), wt = g.buf(kWeights, "sg weights");
        wt->upload(w.data(), (size_t)kWeights * 4);
        std::vector<float> stripOut((size_t)maxRows * W * 3), rawF((size_t)maxRows * W);
        const std::vector<float> merged = rgb;                     // halos must read the uncorrected merge, rgb is written strip by strip
        for (int c0 = 0; c0 < H; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, H), y0 = std::max(c0 - kHalo, 0) & ~3, y1 = std::min(c1 + kHalo, H);
            p.y0 = y0, p.rows = y1 - y0;
            io->upload(&merged[(size_t)y0 * W * 3], (size_t)p.rows * W * 12);
            sf->upload(&single[(size_t)y0 * W * 3], (size_t)p.rows * W * 12);
            rc->upload(&Rc[(size_t)y0 * W], (size_t)p.rows * W * 4);
            for (size_t i = 0; i < (size_t)p.rows * W; ++i) rawF[i] = (float)raw[(size_t)y0 * W + i];
            rw->upload(rawF.data(), (size_t)p.rows * W * 4);
            Sequence q(g.ctx);
            q.begin();
            const int qr = p.rows / 2, nr_ = (qr + p.pool - 1) / p.pool;
            int passNo = 0;
            auto go = [&](const char* sh, const std::vector<Res>& rs, SgPush pp, int gw, int gh) {
                if (upto && ++passNo > upto) return;                  // profiling: MFSRV2_SG_UPTO = passes to run
                // network layers: the weights are specialisation constants (shaders/nodes/gen_sg.py), one pipeline per layer
                const std::string n = sh;
                const int off = n == "sg_in" ? 0 : n == "sg_body" ? 208 + 1308 * pp.layer : n == "sg_out" ? 5440 : -1;
                const int cnt = n == "sg_in" ? 208 : n == "sg_body" ? 1308 : 52;
                Pipeline& pl = off < 0 ? g.pipe(n, rs, sizeof(SgPush)) : g.pipeSpec(n + std::to_string(pp.layer) + "@" + std::to_string(hash), n, rs, sizeof(SgPush), &w[off], cnt);
                q.beginScope(sh);
                if (n == "sg_h") q.dispatch(pl, rs, &pp, (uint32_t)(gw + 63) / 64, (uint32_t)gh);          // 64 x 1 row tiles
                else q.dispatch(pl, rs, &pp, (uint32_t)(gw + 7) / 8, (uint32_t)(gh + 7) / 8);
                q.endScope(), q.barrier();
            };
            auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
            go("sg_h", {io.get(), sf.get(), rw.get(), st(hA), st(hB), st(hC)}, p, QW, p.rows);
            go("sg_v", {nr(hA), nr(hB), nr(hC), sf.get(), rc.get(), st(C0), st(C1), st(C2), st(Q0), st(Q1), st(Q2), st(Q3)}, p, QW, qr);
            const bool pooled = p.pool > 1;
            if (pooled) go("sg_pool", {nr(Q0), nr(Q1), nr(Q2), nr(Q3), st(P0), st(P1), st(P2), st(P3)}, p, NW, nr_);
            if (pooled) go("sg_in", {nr(P0), nr(P1), nr(P2), nr(P3), wt.get(), st(X0), st(X1), st(X2)}, p, NW, nr_);
            else go("sg_in", {nr(Q0), nr(Q1), nr(Q2), nr(Q3), wt.get(), st(X0), st(X1), st(X2)}, p, NW, nr_);
            for (int l = 0; l < 4; ++l) {
                SgPush pl = p;
                pl.layer = l;
                if (l % 2 == 0) go("sg_body", {nr(X0), nr(X1), nr(X2), wt.get(), st(Y0), st(Y1), st(Y2)}, pl, NW, nr_);
                else go("sg_body", {nr(Y0), nr(Y1), nr(Y2), wt.get(), st(X0), st(X1), st(X2)}, pl, NW, nr_);
            }
            go("sg_out", {nr(X0), nr(X1), nr(X2), wt.get(), st(G)}, p, NW, nr_);
            go("sg_apply", {io.get(), sf.get(), nr(C0), nr(C1), nr(C2), nr(G)}, p, W, p.rows);
            q.end();
            ms += q.submitAndWait();
            for (auto& [k, t] : q.scopeTimes()) {
                auto it = std::find_if(passMs.begin(), passMs.end(), [&](auto& e) { return e.first == k; });
                if (it == passMs.end()) passMs.push_back({k, t}); else it->second += t;
            }
            io->download(stripOut.data(), (size_t)p.rows * W * 12);
            std::memcpy(&rgb[(size_t)c0 * W * 3], &stripOut[(size_t)(c0 - y0) * W * 3], (size_t)(c1 - c0) * W * 12);
        }
    }

private:
    std::vector<float> w;
    uint64_t hash = 0;
};

}  // namespace mfsrv2

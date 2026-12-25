// SPDX-License-Identifier: Apache-2.0
// D112 on the GPU (shaders sl_*.comp): takes the checker and zipper patterns out of the merged image without losing its detail. After the merge
// and before the colour steps. At 2x the same evidence is taken on raw pixels (means of 2 x 2 output pixels) and the difference to the clean
// candidate is corrected in three bands (s2_*.comp, reference ltrain2x.py). Inputs: the merged image, the clean candidate and its evidence (StripMerger::cleanOut, evidenceOut), Rc and
// the reference RAW. The finished image is processed in horizontal strips with a halo. Weights: python/native/export_select.py.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mfsrv2 {

struct SlPush {  // shaders/nodes/sl.glsl
    int32_t W, H, y0, rows, layer, frames, guard, pad1;
    float a, b, black, white, wbR, wbB;
};

class Selector {
public:
    // halo: network 8 quads, windows 4 quads, amplitudes and detail filter 6 px, all below 48 rows
    static constexpr int kHalo = 48, kBody = 2320;
    double ms = 0;
    std::vector<std::pair<std::string, double>> passMs;

    bool load(const std::string& path, int scale) {
        S = scale, kIn = S == 2 ? 448 : 430, kOut = S == 2 ? 102 : 68;
        const int kWeights = kIn + 4 * kBody + kOut;
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        w.resize(kWeights + 1);
        const size_t n = std::fread(w.data(), 4, kWeights + 1, f);
        std::fclose(f);
        hash = 1469598103934665603ull;
        for (int i = 0; i < kWeights; ++i) { uint32_t u; std::memcpy(&u, &w[(size_t)i], 4); hash = (hash ^ u) * 1099511628211ull; }
        return n == (size_t)kWeights;
    }

    // rgb: SH x SW x 3; clean: H x W x 3; evidence: 2 x 2 halves per quad; Rc: H x W, sum of r over the moving frames. rgb is corrected in place.
    void run(Gpu& g, Pixels& rgb, const Pixels& clean, const std::vector<uint32_t>& evidence, const std::vector<float>& Rc,
             const uint16_t* raw, int W, int H, float black, float white, float a, float b, int frames, float wbR, float wbB) {
        SlPush p{};
        p.wbR = wbR, p.wbB = wbB;
        const char* gs = std::getenv("MFSRV2_GUARD");                              // percent, app lab
        p.guard = gs ? std::clamp(std::atoi(gs), 0, 100) : 100;
        const bool colour = !std::getenv("MFSRV2_NO_COLOUR_RANGE");               // D118
        p.W = W, p.H = H, p.frames = frames, p.a = a, p.b = b, p.black = black, p.white = white;
        const bool two = S == 2;
        const int kStrip = two ? 256 : 512, R = std::min(kStrip + 2 * kHalo, H), QW = W / 2, QR = R / 2;
        const VkFormat f16 = VK_FORMAT_R16G16B16A16_SFLOAT, f32 = VK_FORMAT_R32G32B32A32_SFLOAT;
        using Tex = std::unique_ptr<Image>;
        Tex Q[5], T[5], A[3], X[2][4], G = g.img(QW, QR, f16, "sl gates"), D = g.img(S * W, S * R, f16, "sl difference"), B = g.img(S * W, S * R, f16, "sl band"), Sm = g.img(W, R, f16, "sl smooth"), Of = g.img((W + 3) / 4, (R + 3) / 4, f16, "sl colour offset"), CI, GB, Kx;
        if (two) CI = g.img(W, R, f16, "sl clean limited"), GB = g.img(QW, QR, f16, "sl band gates"), Kx = g.img(W, R, f16, "sl coarse");
        for (int i = 0; i < 5; ++i) Q[i] = g.img(QW, QR, i == 3 ? f32 : f16, "sl quads"), T[i] = g.img(QW, QR, i == 3 ? f32 : f16, "sl windows");
        for (auto& t : A) t = g.img(QW, QR, f16, "sl amplitudes");
        for (auto& l : X) for (auto& t : l) t = g.img(QW, QR, f16, "sl layer");
        const size_t N = (size_t)R * W;
        std::unique_ptr<Buffer> ios[2], cbs[2], rws[2], rcs[2], evs[2];             // what the CPU fills and reads, per strip on the way
        for (int i = 0; i < (H > kStrip ? 2 : 1); ++i)
            ios[i] = g.buf(N * 3 * S * S, "sl merged", true), cbs[i] = g.buf(N * 3, "sl clean"), rws[i] = g.buf(N / 2, "sl raw"), rcs[i] = g.buf(N, "sl Rc"), evs[i] = g.buf(N / 2, "sl evidence");
        auto o1 = two ? g.buf(N * 3, "sl merged at raw pitch") : nullptr, cl = two ? g.buf(N * 3, "sl clean limited rows") : nullptr;
        StripPair pair(g);
        pair.pass = [&](const std::string& k, double t) {
            auto it = std::find_if(passMs.begin(), passMs.end(), [&](auto& e) { return e.first == k; });
            if (it == passMs.end()) passMs.push_back({k, t}); else it->second += t;
        };
        for (int c0 = 0; c0 < H; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, H), y0 = std::max(c0 - kHalo, 0), y1 = std::min(c1 + kHalo, H);
            const size_t row = (size_t)W * 3, wide = row * S * S, top = (size_t)(c0 - y0) * wide;    // wide: floats of the merged image per raw row
            p.y0 = y0, p.rows = y1 - y0;
            auto &io = ios[pair.slot()], &cb = cbs[pair.slot()], &rw = rws[pair.slot()], &rc = rcs[pair.slot()], &ev = evs[pair.slot()];
            static_assert(kHalo <= 256);                                            // the rows above are still as the merge left them: the strip before
            rgb.put(*io, (size_t)y0 * wide, (size_t)p.rows * wide);                  // is written back after this
            clean.put(*cb, (size_t)y0 * row, (size_t)p.rows * row);
            rc->upload(&Rc[(size_t)y0 * W], (size_t)p.rows * W * 4);
            rw->upload(raw + (size_t)y0 * W, (size_t)p.rows * W * 2);
            ev->upload(&evidence[(size_t)(y0 / 2) * QW * 2], (size_t)(p.rows / 2) * QW * 8);
            Sequence& q = pair.begin();
            auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
            auto li = [](auto& t) { return Res{t.get(), Res::kLinear}; };
            auto go = [&](const char* sh, const std::vector<Res>& rs, int w_, int h_, int off = -1, int cnt = 0) {
                Pipeline& pl = off < 0 ? g.pipe(sh, rs, sizeof p) : g.pipeSpec(std::string(sh) + std::to_string(off) + "@" + std::to_string(hash), sh, rs, sizeof p, &w[(size_t)off], cnt);
                q.beginScope(sh), q.dispatch(pl, rs, &p, (uint32_t)(w_ + 7) / 8, (uint32_t)(h_ + 7) / 8), q.endScope(), q.barrier();
            };
            const int qr = p.rows / 2;
            if (two) {
                go("s2_prep", {io.get(), cb.get(), rw.get(), o1.get(), cl.get(), st(CI)}, W, p.rows);
                go("s2_quad", {o1.get(), cl.get(), rw.get(), st(Q[0]), st(Q[1]), st(Q[2]), st(Q[3]), nr(CI)}, QW, qr);
            } else
                go("sl_quad", {io.get(), cb.get(), rw.get(), st(Q[0]), st(Q[1]), st(Q[2]), st(Q[3])}, QW, qr);
            go("sl_mis", {two ? o1.get() : io.get(), two ? cl.get() : cb.get(), rw.get(), nr(Q[3]), st(Q[4])}, QW, qr);
            go("sl_h", {nr(Q[0]), nr(Q[1]), nr(Q[2]), nr(Q[3]), nr(Q[4]), st(T[0]), st(T[1]), st(T[2]), st(T[3]), st(T[4])}, QW, qr);
            go(two ? "s2_in" : "sl_in", {nr(T[0]), nr(T[1]), nr(T[2]), nr(T[3]), nr(T[4]), nr(Q[1]), nr(Q[2]), ev.get(), rc.get(), st(A[0]), st(A[1]), st(A[2]), st(X[0][0]), st(X[0][1]), st(X[0][2]), st(X[0][3])}, QW, qr, 0, kIn);
            for (int l = 0; l < 4; ++l) {
                auto &x = X[l & 1], &y = X[(l + 1) & 1];
                p.layer = l;
                go("sl_body", {nr(x[0]), nr(x[1]), nr(x[2]), nr(x[3]), st(y[0]), st(y[1]), st(y[2]), st(y[3])}, QW, qr, kIn + l * kBody, kBody);
            }
            if (two) {
                go("s2_net", {nr(X[0][0]), nr(X[0][1]), nr(X[0][2]), nr(X[0][3]), st(G), st(GB)}, QW, qr, kIn + 4 * kBody, kOut);
                go("s2_diff", {io.get(), li(CI), nr(A[0]), nr(A[1]), nr(A[2]), nr(G), st(D)}, 2 * W, 2 * p.rows);
                p.layer = 0, go("s2_x", {li(D), st(B)}, 2 * W, 2 * p.rows);
                p.layer = 1, go("s2_x", {li(D), st(Sm)}, W, p.rows);
                go("s2_y", {nr(Sm), st(Kx)}, W, p.rows);
                go("s2_apply", {io.get(), nr(D), nr(B), li(Kx), li(GB)}, 2 * W, 2 * p.rows);
            } else {
                go("sl_net", {nr(X[0][0]), nr(X[0][1]), nr(X[0][2]), nr(X[0][3]), st(G)}, QW, qr, kIn + 4 * kBody, kOut);
                go("sl_diff", {io.get(), cb.get(), rw.get(), nr(A[0]), nr(A[1]), nr(A[2]), nr(G), st(D)}, W, p.rows);
                go("sl_dx", {nr(D), st(B), st(Sm)}, W, p.rows);
                go("sl_apply", {io.get(), ev.get(), nr(D), nr(B), nr(Sm)}, W, p.rows);
            }
            if (colour) {                                                             // D118 false colour of thin lines
                go("sl_yc", {cb.get(), st(Sm)}, W, p.rows);
                p.layer = S, go("sl_off", {io.get(), nr(Sm), st(Of)}, (W + 3) / 4, (p.rows + 3) / 4);
                go("sl_colour", {io.get(), nr(Sm), li(Of)}, S * W, S * p.rows);
            }
            pair.submit([&rgb, &io, c0, c1, wide, top] { rgb.get(*io, (size_t)c0 * wide, (size_t)(c1 - c0) * wide, top); });
        }
        pair.finish(), ms += pair.ms;
    }

private:
    std::vector<float> w;
    uint64_t hash = 0;
    int S = 1, kIn = 430, kOut = 68;
};

}  // namespace mfsrv2

// SPDX-License-Identifier: Apache-2.0
// D111 on the GPU (shaders tx_*.comp); texture.hpp is the CPU twin and holds the constants. Horizontal strips with a halo.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"
#include "texture.hpp"

#include <cstring>
#include <map>
#include <string>

namespace mfsrv2 {

struct TexturePush {  // shaders/nodes/tx.glsl
    int32_t W, H, y0, rows, s, dir, rA, rB;
    float sigA, sigB, a, b, wbR, wbB, colour, detail, rel, sds, checker, floorShare;
};
static_assert(sizeof(TexturePush) == 80);

class TextureVk {
public:
    double ms = 0;
    std::map<std::string, double> passMs;

    // rows(first, end): called as rows of rgb become final, beside the GPU
    std::function<void(int, int)> rows;

    void run(Gpu& g, Pixels& rgb, const Pixels& before, const std::vector<float>& Rc, int OW, int OH, int s, const float a[3], const float b[3], float wbR, float wbB) {
        const TextureKeep k;
        auto rad = [&](float sg) { return (int)std::ceil(3 * sg * s); };
        const int kStrip = s == 1 ? 512 : 256;                  // as in chroma_vk.hpp
        const int halo = (rad(TextureKeep::kFrames) + rad(TextureKeep::kBlur) + 1 + s - 1) / s * s, maxRows = kStrip + 2 * halo;
        TexturePush p{};
        p.W = OW, p.H = OH, p.s = s, p.a = a[1], p.b = b[1], p.wbR = wbR, p.wbB = wbB;
        p.colour = k.colour, p.detail = k.detail, p.rel = k.rel, p.sds = k.sds, p.checker = k.checker, p.floorShare = k.floorShare;
        auto tex = [&](const char* n) { return g.img(OW, maxRows, VK_FORMAT_R16G16B16A16_SFLOAT, n); };
        auto t0 = tex("tx t0"), t1 = tex("tx t1"), t2 = tex("tx t2");
        std::unique_ptr<Buffer> wass[2], ios[2], rcs[2];
        for (int i = 0; i < (OH > kStrip ? 2 : 1); ++i) wass[i] = g.buf((size_t)maxRows * OW * 3, "tx before"), ios[i] = g.buf((size_t)maxRows * OW * 3, "tx rgb", true), rcs[i] = g.buf((size_t)(maxRows / s + 1) * (OW / s), "tx Rc");
        if (halo > kStrip) throw std::runtime_error("texture: halo taller than a strip");
        StripPair pair(g);
        pair.pass = [&](const std::string& k, double t) { passMs[k] += t; };
        const size_t row = (size_t)OW * 3;
        for (int c0 = 0; c0 < OH; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, OH), y0 = std::max(c0 - halo, 0), y1 = std::min(c1 + halo, OH);
            p.y0 = y0, p.rows = y1 - y0;
            auto &was = wass[pair.slot()], &io = ios[pair.slot()], &rc = rcs[pair.slot()];
            before.put(*was, y0 * row, p.rows * row);
            rgb.put(*io, y0 * row, p.rows * row);                // the rows above are still untouched: the strip before is written back after this
            rc->upload(&Rc[(size_t)(y0 / s) * (OW / s)], (size_t)((p.rows + s - 1) / s) * (OW / s) * 4);
            Sequence& q = pair.begin();
            auto go = [&](const char* sh, const std::vector<Res>& rs, int dir = 0, float sA = 0, float sB = 0) {
                TexturePush u = p;
                u.dir = dir, u.sigA = sA * s, u.sigB = sB * s, u.rA = rad(sA), u.rB = rad(sB);
                q.beginScope(sh), q.dispatch(g.pipe(sh, rs, sizeof u), rs, &u, (uint32_t)(OW + 7) / 8, (uint32_t)(p.rows + 7) / 8), q.endScope(), q.barrier();
            };
            auto st = [](auto& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](auto& t) { return Res{t.get(), Res::kNearest}; };
            go("tx_prep", {was.get(), io.get(), rc.get(), st(t0)});
            go("tx_blur", {nr(t0), st(t1)}, 0, TextureKeep::kFine, TextureKeep::kFrames);
            go("tx_blur", {nr(t1), st(t2)}, 1, TextureKeep::kFine, TextureKeep::kFrames);
            go("tx_mix", {io.get(), nr(t0), nr(t2), st(t1)});
            go("tx_blury", {nr(t1), st(t0)}, 0, 0, TextureKeep::kBlur);
            go("tx_blury", {nr(t0), st(t1)}, 1, 0, TextureKeep::kBlur);
            go("tx_final", {io.get(), nr(t1)});
            pair.submit([&, this, c0, c1, y0] {
                rgb.get(*io, c0 * row, (c1 - c0) * row, (c0 - y0) * row);
                if (rows) rows(c0, c1);
            });
        }
        pair.finish(), ms += pair.ms;
    }
};

}  // namespace mfsrv2

// SPDX-License-Identifier: Apache-2.0
// D122 KernelNet on the GPU (train/pkn.py Net, 24 channels, 28.7k weights; shaders pk_*.comp, dk_*.comp). run(): once per burst on the reference RAW,
// before the merge; leaves two half-resolution maps, M (change of the merge kernels, read by fm_accum_net / fm_final_net) and U (sharpening head).
// sharpen(): on the merged image, before the colour steps; the frames merged enter here. Weights: train/pkn_export.py.
#pragma once
#include "gpu.hpp"
#include "pixels.hpp"
#include "strip_vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <future>
#include <string>
#include <vector>

namespace mfsrv2 {

struct PkPush { int32_t inW, inH, inY0, inRows, outW, outRows, outY0, stride, residual, keep0, keep1, pad; };                             // pk.glsl
struct DkPush { int32_t W, H, y0, rows, s, dir, QW, qrows; float sigma, a, b, lamMax, c[3], wr[3], whR, whB, whG; };                      // dk.glsl

class KernelNet {
public:
    static constexpr int C = 24, kHead = 16;
    double ms = 0;
    std::vector<std::pair<std::string, double>> passMs;
    std::unique_ptr<Image> M, U;

    bool load(const std::string& path, int scale) {
        const size_t n = (6 * C * 9 + C) + 5 * (C * C * 9 + C) + (2 * C * C + C) + 2 * (3 * C + 3);
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return false;
        w.resize(kHead + n + 1);
        const size_t got = std::fread(w.data(), 4, w.size(), f);
        std::fclose(f);
        if (got != kHead + n || w[0] != 122.0f || (int)w[1] != scale || (int)w[2] != C) return false;
        hash = 1469598103934665603ull;
        for (size_t i = 0; i < got; ++i) { uint32_t u; std::memcpy(&u, &w[i], 4); hash = (hash ^ u) * 1099511628211ull; }
        S = scale;
        return true;
    }

    bool sharpens() const { return w[10] > 0; }                            // false: kernels only (1x)

    // p: push constants of the merge (noise, kernel law, black, white); raw: the reference frame
    // start(), then step() until done(): one strip per call, submitted and not waited for (the first call of the next one does), so that
    // the network can run beside other work. finish() = the rest.
    void run(Gpu& g, StripPush p, const uint16_t* raw) { start(g, p, raw), finish(); }
    bool started() const { return M != nullptr; }
    void step() { if (work && (!work->busy || work->sq.finished())) advance(); }
    void finish() { while (work) advance(); }
    int left() const { return work ? std::max(work->p.H / 2 - work->c0 + kStrip - 1, 0) / kStrip : 0; }   // strips not submitted yet
    void start(Gpu& g, StripPush p, const uint16_t* raw) {
        // Receptive field above and below, in quads: 2 context law, 3 local mean, 1 + 1 first layers, 4 coarse layers of 2
        const int W = p.W, H = p.H, QW = W / 2, QH = H / 2, R = std::min(kStrip + 2 * kHalo, QH), HW = (QW + 1) / 2, HR = (R + 1) / 2;
        const VkFormat f16 = VK_FORMAT_R16G16B16A16_SFLOAT;
        a = 0.25f * p.a[0] + 0.5f * p.a[1] + 0.25f * p.a[2], b = std::max(0.25f * p.b[0] + 0.5f * p.b[1] + 0.25f * p.b[2], 0.0f);
        snr = std::async(std::launch::async, [p, raw, W, QW, QH, a = a, b = b] {      // beside the alignment's first submission
        double s = 0;
        const int nx = (QW + 1) / 2, ny = (QH + 1) / 2;
        const size_t cnt = (size_t)nx * ny;
        std::vector<double> logs(cnt);
        cpu::rows(ny, [&](int j) {
            const int y = 2 * j;
            for (int x = 0; x < QW; x += 2) {                       // mean of the log SNR feature over the image
                const uint16_t *r0 = raw + (size_t)(2 * y) * W + 2 * x, *r1 = r0 + W;
                float l = 0;
                const uint16_t v[4] = {r0[0], r0[1], r1[0], r1[1]};
                for (int k = 0; k < 4; ++k) l += 0.25f * ((float)v[k] - p.black[k]) / (p.white - p.black[k]);
                logs[(size_t)j * nx + x / 2] = std::log(std::max(l, 1e-4f) / std::sqrt(std::max(a * std::max(l, 0.0f) + b, 1e-20f))) / 3.0;
            }
        });
        for (double v : logs) s += v;                                       // summed in the order of the picture
            return (float)(s / (double)std::max<size_t>(cnt, 1));
        });
        M = g.img(QW, QH, f16, "pk kernel change"), U = g.img(QW, QH, f16, "pk sharpening head");
        work = std::make_unique<Work>(g, p, raw);
        Tex &q = work->q, &z = work->z, &F0 = work->F0, &F1 = work->F1;
        Tex (&A)[6] = work->A, (&h)[3][6] = work->h;
        q = g.img(QW, R, VK_FORMAT_R16G16B16A16_UNORM, "pk quads"), z = g.img(QW, R, VK_FORMAT_R32_SFLOAT, "pk grey"), F0 = g.img(QW, R, f16, "pk features"), F1 = g.img(QW, R, f16, "pk features 2");
        for (auto& t : A) t = g.img(QW, R, f16, "pk layer 1");
        for (auto& l : h) for (auto& t : l) t = g.img(HW, HR, f16, "pk coarse layer");
        work->rb = g.buf((size_t)R * W, "pk raw");
        work->p.first = 1, work->p.S = 1;                                              // context law (D56)
        // blocks of weights per pass: a 24 -> 24 convolution runs as two passes of 12 outputs
        const float* v = w.data() + kHead;
        work->in = v;
        v += 6 * C * 9 + C;
        for (auto& l : work->half) {
            for (int k = 0; k < 2; ++k) l[k].assign(v + k * 12 * C * 9, v + (k + 1) * 12 * C * 9), l[k].insert(l[k].end(), v + C * C * 9 + 12 * k, v + C * C * 9 + 12 * (k + 1));
            v += C * C * 9 + C;
        }
        work->tail = v;
    }

private:
    using Tex = std::unique_ptr<Image>;
    static constexpr int kStrip = 256, kHalo = 24;                         // quads; the receptive field above and below: see start()
    struct Work {
        Work(Gpu& gpu, const StripPush& push, const uint16_t* r) : g(gpu), p(push), raw(r), sq(gpu.ctx) {}
        Gpu& g;
        StripPush p;
        const uint16_t* raw;
        Sequence sq;
        bool busy = false;
        int c0 = 0;
        Tex q, z, F0, F1, A[6], h[3][6];
        std::unique_ptr<Buffer> rb;
        const float *in, *tail;
        std::vector<float> half[5][2];
    };
    std::unique_ptr<Work> work;
    std::future<float> snr;
    void advance() {                                                       // take in the submitted strip, submit the next
        Work& k_ = *work;
        if (k_.busy) ms += k_.sq.wait(), add(k_.sq), k_.busy = false;
        const int W = k_.p.W, QW = W / 2, QH = k_.p.H / 2, HW = (QW + 1) / 2, c0 = k_.c0;
        if (c0 >= QH) { work.reset(); return; }
        if (snr.valid()) meanSnr = snr.get();
        k_.c0 += kStrip;
        Gpu& g = k_.g;
        StripPush& p = k_.p;
        const uint16_t* raw = k_.raw;
        Tex &q = k_.q, &z = k_.z, &F0 = k_.F0, &F1 = k_.F1, (&A)[6] = k_.A, (&h)[3][6] = k_.h;
        auto& rb = k_.rb;
        auto& half = k_.half;
        const float *in = k_.in, *tail = k_.tail;
        const int nTail = (2 * C * C + C) + 2 * (3 * C + 3);
        {
            const int y0 = std::max(c0 - kHalo, 0), y1 = std::min(std::min(c0 + kStrip, QH) + kHalo, QH), rows = y1 - y0;
            rb->upload(raw + (size_t)y0 * 2 * W, (size_t)rows * 2 * W * 2);
            p.ry = 2 * y0, p.rh = 2 * rows;
            Sequence& sq = k_.sq;
            sq.begin();
            auto st = [](const Tex& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](const Tex& t) { return Res{t.get(), Res::kNearest}; };
            auto go = [&](const char* sh, const std::vector<Res>& rs, const void* pc, uint32_t bytes, int w_, int h_, const float* wt = nullptr, int cntW = 0, int id = 0, bool barrier = true) {
                Pipeline& pl = wt ? g.pipeSpec(std::string(sh) + std::to_string(id) + "@" + std::to_string(hash), sh, rs, bytes, wt, cntW) : g.pipe(sh, rs, bytes);
                sq.beginScope(sh), sq.dispatch(pl, rs, pc, (uint32_t)(w_ + 7) / 8, (uint32_t)(h_ + 7) / 8), sq.endScope();
                if (barrier) sq.barrier();
            };
            go("fm_front", {rb.get(), st(q), st(z)}, &p, sizeof p, QW, rows);
            go("pk_feat", {nr(q), nr(z), st(F0), st(F1)}, &p, sizeof p, QW, rows);
            PkPush k{QW, QH, y0, rows, QW, rows, y0, 1, 0, 0, 0, 0};
            go("pk_in", {nr(F0), nr(F1), st(A[0]), st(A[1]), st(A[2]), st(A[3]), st(A[4]), st(A[5])}, &k, sizeof k, QW, rows, in, 6 * C * 9 + C);
            // coarse level: down, then h = h + conv(ReLU(conv(h))) twice
            const int hr = (rows + 1) / 2, hy = y0 / 2, HH = (QH + 1) / 2;
            auto layer = [&](int l, Tex* x, Tex* y, Tex* res, const PkPush& c) {
                for (int j = 0; j < 2; ++j)
                    go("pk_conv", {nr(x[0]), nr(x[1]), nr(x[2]), nr(x[3]), nr(x[4]), nr(x[5]), nr(res[3 * j]), nr(res[3 * j + 1]), nr(res[3 * j + 2]), st(y[3 * j]), st(y[3 * j + 1]), st(y[3 * j + 2])},
                       &c, sizeof c, HW, hr, half[l][j].data(), (int)half[l][j].size(), 2 * l + j, j == 1);
            };
            PkPush d{QW, QH, y0, rows, HW, hr, hy, 2, 0, 0, 0, 0}, e{HW, HH, hy, hr, HW, hr, hy, 1, 0, 0, 0, 0}, r = e;
            r.residual = 1;
            layer(0, A, h[0], h[2], d);
            layer(1, h[0], h[1], h[2], e), layer(2, h[1], h[2], h[0], r);  // h[2] = h[0] + ...
            layer(3, h[2], h[1], h[0], e), layer(4, h[1], h[0], h[2], r);  // h[0] = h[2] + ...
            PkPush o{HW, HH, hy, hr, QW, rows, y0, 1, (int)std::lround(1000 * number("MFSRV2_KERNELNET_SHARE", kShare)), c0, std::min(c0 + kStrip, QH), (int)std::lround(1000 * std::log(number("MFSRV2_KERNELNET_WIDE", kWide)))};
            std::vector<Res> rs;
            for (auto& t : A) rs.push_back(nr(t));
            for (auto& t : h[0]) rs.push_back(nr(t));
            rs.push_back(st(M)), rs.push_back(st(U));
            go(g.ctx.caps().vendorId == 0x5143 && !std::getenv("MFSRV2_PK_FP16") ? "pk_out_h" : "pk_out", rs, &o, sizeof o, QW, rows, tail, nTail);
            sq.end();
            sq.submit(), k_.busy = true;
        }
    }

public:

    // The network may widen a kernel 2.5 x (standard deviation); at that strength three noisy bursts lost 4 - 14 % of their real detail (D125).
    static constexpr float kWide = 1.25f, kShare = 1.0f;
    static float number(const char* n, float v) { const char* e = std::getenv(n); return e ? (float)std::atof(e) : v; }
    // rgb: SH x SW x 3, sharpened in place; clean: the image the detail is taken from (rgb itself, or rgb before the texture step); Rc: H x W (moving frames merged); wbR, wbB: white balance of the reference
    void sharpen(Gpu& g, Pixels& rgb, const Pixels& clean, const std::vector<float>& Rc, int W, int H, float wbR, float wbB) {
        constexpr int kStrip = 256, kHalo = 12;                            // raw rows; 3 blurs of 3 taps + the 3x3 range = 10 output rows; share 4 raw rows
        const int R = std::min(kStrip + 2 * kHalo, H), OW = W * S, QW = W / 2;
        DkPush p{};
        p.W = OW, p.H = H * S, p.s = S, p.QW = QW, p.sigma = w[3], p.a = a, p.b = b, p.lamMax = w[10];
        for (int k = 0; k < 3; ++k) p.c[k] = w[4 + k] + w[7 + k] * (meanSnr - 1.0f), p.wr[k] = w[11 + k];
        const float r = 1.0f / wbR, bl = 1.0f / wbB, y = 0.25f * (r + 2.0f + bl);
        p.whR = r / y, p.whG = 1.0f / y, p.whB = bl / y;
        using Tex = std::unique_ptr<Image>;
        const VkFormat f32 = VK_FORMAT_R32_SFLOAT;
        Tex L = g.img(QW, R / 2, VK_FORMAT_R16G16B16A16_SFLOAT, "dk strengths"), Y = g.img(OW, R * S, f32, "dk brightness"), T = g.img(OW, R * S, f32, "dk row blur"), D[3];
        for (auto& t : D) t = g.img(OW, R * S, f32, "dk detail");
        const size_t row = (size_t)W * 3 * S * S;                          // floats of the image per raw row
        auto io = g.buf((size_t)kStrip * row, "dk image"), cb = g.buf((size_t)R * row, "dk clean"), rc = g.buf((size_t)R * W, "dk frames merged");
        const bool same = &clean == &rgb;                                  // then the rows above a strip are kept as they were
        std::vector<uint16_t> keep(same ? (size_t)kHalo * row : 0), next;
        for (int c0 = 0; c0 < H; c0 += kStrip) {
            const int c1 = std::min(c0 + kStrip, H), y0 = std::max(c0 - kHalo, 0), y1 = std::min(c1 + kHalo, H), rows = y1 - y0;
            const size_t top = (size_t)(c0 - y0) * row;
            if (same) {
                if (c1 < H) next.assign(&rgb.v[(size_t)(c1 - kHalo) * row], &rgb.v[(size_t)(c1 - kHalo) * row] + kHalo * row);
                if (top) Pixels::put(*cb, keep.data(), top, 0);
                rgb.put(*cb, (size_t)c0 * row, (size_t)(y1 - c0) * row, top);
                keep.swap(next), next.resize((size_t)kHalo * row);
            } else
                clean.put(*cb, (size_t)y0 * row, (size_t)rows * row);
            rgb.put(*io, (size_t)c0 * row, (size_t)(c1 - c0) * row);
            rc->upload(&Rc[(size_t)y0 * W], (size_t)rows * W * 4);
            p.y0 = y0 * S, p.rows = rows * S, p.qrows = rows / 2, p.dir = (c0 - y0) * S;
            Sequence sq(g.ctx);
            sq.begin();
            auto st = [](const Tex& t) { return Res{t.get(), Res::kStore}; };
            auto nr = [](const Tex& t) { return Res{t.get(), Res::kNearest}; };
            auto go = [&](const char* sh, const std::vector<Res>& rs, int w_, int h_) {
                sq.beginScope(sh), sq.dispatch(g.pipe(sh, rs, sizeof p), rs, &p, (uint32_t)(w_ + 7) / 8, (uint32_t)(h_ + 7) / 8), sq.endScope(), sq.barrier();
            };
            go("dk_lam", {nr(U), rc.get(), st(L)}, QW, p.qrows);
            go("dk_y", {cb.get(), st(Y)}, OW, p.rows);
            for (int k = 0; k < 3; ++k) {
                const Tex& x = k ? D[k - 1] : Y;
                p.dir = 0, go("dk_blur", {nr(x), nr(x), st(T)}, OW, p.rows);
                p.dir = 1, go("dk_blur", {nr(T), nr(x), st(D[k])}, OW, p.rows);
            }
            p.dir = (c0 - y0) * S, go("dk_final", {io.get(), nr(Y), nr(D[0]), nr(D[1]), nr(D[2]), Res{L.get(), Res::kLinear}, rc.get()}, OW, p.rows);
            sq.end();
            ms += sq.submitAndWait(), add(sq);
            rgb.get(*io, (size_t)c0 * row, (size_t)(c1 - c0) * row);
        }
        M.reset(), U.reset();
    }

private:
    std::vector<float> w;
    uint64_t hash = 0;
    int S = 1;
    float a = 0, b = 0, meanSnr = 1;
    void add(Sequence& sq) {
        for (auto& [k, t] : sq.scopeTimes()) {
            auto it = std::find_if(passMs.begin(), passMs.end(), [&, n = &k](auto& e) { return e.first == *n; });
            if (it == passMs.end()) passMs.push_back({k, t}); else it->second += t;
        }
    }
};

}  // namespace mfsrv2

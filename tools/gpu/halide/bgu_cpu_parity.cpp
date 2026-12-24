// SPDX-License-Identifier: GPL-3.0-or-later
// Parity: portable C++ BGU filters (app/src/main/cpp/bgu/bgu_cpu.cpp) vs the
// Halide AOT host builds of bgu_spike_downsample, bgu_look and bgu_fit.
// Build + run: tools/gpu/halide/check_bgu_cpu.sh. Exits non-zero on mismatch.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "HalideBuffer.h"
#include "bgu_cpu.h"
#include "bgu_fit.h"
#include "bgu_look.h"
#include "bgu_spike_downsample.h"

using Halide::Runtime::Buffer;

static uint32_t rng = 0x5EEDu;
static float unit() {
    rng = rng * 1664525u + 1013904223u;
    return (rng >> 8) * (1.0f / 16777216.0f);
}

struct Err {
    double maxAbs = 0, sumSq = 0;
    size_t n = 0, nonFinite = 0;
    void add(float a, float b) {
        if (!std::isfinite(a) || !std::isfinite(b)) {
            if (std::isfinite(a) != std::isfinite(b)) ++nonFinite;
            return;
        }
        const double d = std::fabs((double)a - b);
        maxAbs = std::max(maxAbs, d);
        sumSq += d * d;
        ++n;
    }
    double psnr(double peak) const {
        const double mse = n ? sumSq / n : 0;
        return mse > 0 ? 10 * std::log10(peak * peak / mse) : 999;
    }
};

static int failures = 0;
static void report(const char *what, const Err &e, double peak, double minDb) {
    const double db = e.psnr(peak);
    const bool ok = e.nonFinite == 0 && db >= minDb;
    std::printf("%-34s max|d| %.3g  PSNR %6.1f dB  nonfinite %zu  %s\n", what, e.maxAbs, db,
                e.nonFinite, ok ? "OK" : "FAIL");
    if (!ok) ++failures;
}

static void checkDownsample() {
    const int dims[][4] = {{37, 23, 3, 4}, {64, 48, 3, 8}, {5, 3, 1, 2}};
    for (auto &d : dims) {
        const int w = d[0], h = d[1], c = d[2], f = d[3];
        const int ow = 1 + (w - 1) / f, oh = 1 + (h - 1) / f;
        Buffer<uint16_t> in(w, h, c), out(ow, oh, c);
        for (int ch = 0; ch < c; ++ch)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) in(x, y, ch) = (uint16_t)(unit() * 65535);
        bgu_spike_downsample(in, f, out);
        std::vector<uint16_t> mine((size_t)ow * oh * c);
        bgucpu::downsample(in.data(), w, h, c, f, mine.data());
        size_t bad = 0;
        for (int ch = 0; ch < c; ++ch)
            for (int y = 0; y < oh; ++y)
                for (int x = 0; x < ow; ++x)
                    bad += out(x, y, ch) != mine[(size_t)ch * ow * oh + y * ow + x];
        std::printf("downsample %dx%dx%d /%d              mismatches %zu  %s\n", w, h, c, f, bad,
                    bad ? "FAIL" : "OK");
        if (bad) ++failures;
    }
}

static void checkLook(int w, int h, int jpeg, int applyLens, int p3) {
    const int lc = 17, lr = 13;
    Buffer<float> quad(w, h, 4), lens(lc, lr, 4), wb(4), ccm(3, 3), aces(3, 3), white(3);
    for (int c = 0; c < 4; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) quad(x, y, c) = unit() * 1.1f;
    for (int c = 0; c < 4; ++c)
        for (int y = 0; y < lr; ++y)
            for (int x = 0; x < lc; ++x) lens(x, y, c) = 1.0f + unit() * 2.0f;
    const float wbv[4] = {2.1f, 1.0f, 1.02f, 1.7f};
    for (int i = 0; i < 4; ++i) wb(i) = wbv[i];
    const float ccmv[9] = {1.7f, -0.5f, -0.2f, -0.3f, 1.5f, -0.2f, 0.0f, -0.6f, 1.6f};
    const float acesv[9] = {0.6f, 0.1f, 0.05f, 0.3f, 0.8f, 0.15f, 0.1f, 0.1f, 0.8f};
    for (int i = 0; i < 9; ++i) {
        ccm(i % 3, i / 3) = ccmv[i];
        aces(i % 3, i / 3) = acesv[i];
    }
    white(0) = 0.95f; white(1) = 1.0f; white(2) = 0.9f;
    const float fp[11] = {0.3f, 1.2f, 1.1f, 0.4f, 0.2f, 10.0f, 6.5f, 0.8f, 0.6f, 0.5f, 0.4f};
    const int ip[11] = {jpeg, p3, applyLens, 1, 8, 4, 4, 0, 0, 4032, 3024};
    Buffer<float> hg(w, h, 3), hd(w, h, 3);
    bgu_look(quad, lens, wb, ccm, aces, white, ip[0], fp[0], fp[1], fp[2], fp[3], fp[4], fp[5],
             fp[6], fp[7], fp[8], fp[9], fp[10], ip[1], ip[2], ip[3], ip[4], ip[5], ip[6], ip[7],
             ip[8], ip[9], ip[10], hg, hd);

    bgucpu::LookParams p{};
    p.quad = quad.data(); p.w = w; p.h = h;
    p.lens = lens.data(); p.lensCols = lc; p.lensRows = lr;
    p.wb = wb.data(); p.ccm = ccm.data(); p.camToAces = aces.data(); p.camWhite = white.data();
    p.jpeg = ip[0];
    p.exposureEv = fp[0]; p.agxContrast = fp[1]; p.agxSaturation = fp[2]; p.agxPurity = fp[3];
    p.agxHue = fp[4]; p.agxShadowEv = fp[5]; p.agxHighlightEv = fp[6]; p.agxGamut = fp[7];
    p.highlightShoulder = fp[8]; p.shadowLift = fp[9]; p.highlightRecovery = fp[10];
    p.displayP3 = ip[1]; p.applyLens = ip[2]; p.lensGreenRow = ip[3]; p.quadBaseX = ip[4];
    p.quadBaseY = ip[5]; p.lowStep = ip[6]; p.activeL = ip[7]; p.activeT = ip[8];
    p.activeR = ip[9]; p.activeB = ip[10];
    std::vector<float> mg((size_t)w * h * 3), md((size_t)w * h * 3);
    bgucpu::look(p, mg.data(), md.data());
    Err eg, ed;
    for (int c = 0; c < 3; ++c)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const size_t i = (size_t)c * w * h + y * w + x;
                eg.add(hg(x, y, c), mg[i]);
                ed.add(hd(x, y, c), md[i]);
            }
    char name[96];
    std::snprintf(name, sizeof name, "look guide jpeg%d lens%d p3%d", jpeg, applyLens, p3);
    report(name, eg, 1.0, 90);
    std::snprintf(name, sizeof name, "look developed jpeg%d lens%d p3%d", jpeg, applyLens, p3);
    report(name, ed, 1.0, 80);
}

static void checkFit(int w, int h, int s, float r) {
    const int gw = (w + s - 1) / s, gh = (h + s - 1) / s, gz = (int)std::lround(1.0f / r) + 1;
    Buffer<float> guide(w, h, 3), dev(w, h, 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            // Smooth scene + noise so cells see a range of lumas.
            const float base = 0.5f + 0.45f * std::sin(x * 0.11f) * std::cos(y * 0.07f);
            for (int c = 0; c < 3; ++c) {
                const float g = std::min(1.0f, std::max(0.0f, base * (0.8f + 0.1f * c) + 0.05f * unit()));
                guide(x, y, c) = g;
                dev(x, y, c) = std::pow(g, 0.8f + 0.1f * c) * 0.9f + 0.03f;
            }
        }
    Buffer<float> hgrid(gw, gh, gz, 12);
    auto t0 = std::chrono::steady_clock::now();
    bgu_fit(guide, dev, s, r, 1e-6f, hgrid);
    auto t1 = std::chrono::steady_clock::now();
    std::vector<float> mine((size_t)gw * gh * gz * 12);
    bgucpu::fit(guide.data(), dev.data(), w, h, s, r, 1e-6f, gw, gh, gz, mine.data());
    auto t2 = std::chrono::steady_clock::now();
    Err e;
    double peak = 0;
    for (int c = 0; c < 12; ++c)
        for (int z = 0; z < gz; ++z)
            for (int y = 0; y < gh; ++y)
                for (int x = 0; x < gw; ++x) {
                    const float a = hgrid(x, y, z, c);
                    e.add(a, mine[x + (size_t)gw * (y + (size_t)gh * (z + (size_t)gz * c))]);
                    if (std::isfinite(a)) peak = std::max(peak, (double)std::fabs(a));
                }
    char name[96];
    std::snprintf(name, sizeof name, "fit %dx%d s%d r%.3g", w, h, s, r);
    report(name, e, peak, 70);
    std::printf("    halide %.3f ms, cpp %.3f ms\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count(),
                std::chrono::duration<double, std::milli>(t2 - t1).count());
}

int main() {
    checkDownsample();
    for (int jpeg = 0; jpeg <= 3; ++jpeg)
        for (int lens = 0; lens <= 1; ++lens)
            for (int p3 = 0; p3 <= 1; ++p3) checkLook(68, 51, jpeg, lens, p3);
    checkFit(68, 51, 16, 1.0f / 8);
    checkFit(120, 90, 16, 1.0f / 8);
    checkFit(17, 9, 8, 1.0f / 4);
    checkFit(256, 192, 16, 1.0f / 8);
    std::printf("%s\n", failures ? "PARITY FAILED" : "PARITY OK");
    return failures ? 1 : 0;
}

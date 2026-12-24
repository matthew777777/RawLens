// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Quad sensors whose 2x2 same-colour pixels share one lens: away from focus the four pixels see shifted views, and past
// the point where the shift cancels the spacing they are in reversed order; a demosaic then draws a dotted pattern on
// every edge there. measureViews finds those regions, turnBlocks puts their pixels back in order (both axes: focus moves
// them together). Score = correlation of the measured step inside a block with the step a plain sensor would show, which
// the always valid block means around it predict (kSlope: least-squares fit on photos): about +.55 on a plain sensor,
// about -.55 reversed. Turned below -kViewLimit: flat areas and fine patterns that fool the prediction stay as they are.
// Reference: tools/demosaic/hgf/views.py; test: tools/demosaic/hgf/gpu/parity_views.py.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace hgfu {

// [red or blue, green][row distance 0..2][column distance 1..2]; odd along the step, even across it (both sides together)
constexpr float kSlope[2][3][2] = {{{.2997f, .0512f}, {.0169f, -.1396f}, {.0040f, .0564f}}, {{.1764f, -.0292f}, {.2479f, -.0149f}, {-.0900f, .0010f}}};
constexpr int kViewTile = 16;  // blocks

constexpr float kViewLimit = .1f;

struct ViewMap { int cols = 0, rows = 0; std::vector<float> score; };

template <class Body> void parallelRows(int count, Body&& body) {
    const int threads = std::min(count, int(std::clamp(std::thread::hardware_concurrency(), 1u, 6u)));
    std::atomic<int> next{0};
    auto work = [&] { for (int i; (i = next++) < count;) body(i); };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
}

/** kSlope laid out for a row of blocks: entry i belongs to block i; `green`: whether block 0 is. */
struct SlopeRow {
    std::vector<float> c[6];
    SlopeRow(int n, bool green) {
        for (int t = 0; t < 6; ++t) { c[t].resize(size_t(n)); for (int i = 0; i < n; ++i) c[t][i] = kSlope[(i & 1) ^ int(green)][t / 2][t & 1] * (t < 2 ? 1 : .5f); }
    }
};

/** Predicted steps of blocks [from, to); r[0..4] = block means two rows above to two rows below. */
inline void predictSteps(const float* const r[5], const SlopeRow& s, int from, int to, float* __restrict sx, float* __restrict sy) {
    const float *a = r[0], *b = r[1], *m = r[2], *d = r[3], *e = r[4];
    const float *c0 = s.c[0].data(), *c1 = s.c[1].data(), *c2 = s.c[2].data(), *c3 = s.c[3].data(), *c4 = s.c[4].data(), *c5 = s.c[5].data();
    for (int i = from; i < to; ++i) {
        sx[i] = c0[i] * (m[i + 1] - m[i - 1]) + c1[i] * (m[i + 2] - m[i - 2])
              + c2[i] * (b[i + 1] - b[i - 1] + d[i + 1] - d[i - 1]) + c3[i] * (b[i + 2] - b[i - 2] + d[i + 2] - d[i - 2])
              + c4[i] * (a[i + 1] - a[i - 1] + e[i + 1] - e[i - 1]) + c5[i] * (a[i + 2] - a[i - 2] + e[i + 2] - e[i - 2]);
        sy[i] = c0[i] * (d[i] - b[i]) + c1[i] * (e[i] - a[i])
              + c2[i] * (d[i - 1] - b[i - 1] + d[i + 1] - b[i + 1]) + c3[i] * (e[i - 1] - a[i - 1] + e[i + 1] - a[i + 1])
              + c4[i] * (d[i - 2] - b[i - 2] + d[i + 2] - b[i + 2]) + c5[i] * (e[i - 2] - a[i - 2] + e[i + 2] - a[i + 2]);
    }
}

/**
 * reader() makes one per thread: a callable (y, float* out) -> balanced linear samples of row y, clipped ones as `kClipped`.
 * w, h: samples, even. greenFirst: whether block (0, 0) is green. Noise: variance = a * level + b per sample.
 */
constexpr float kClipped = 1e6f;
template <class MakeReader> ViewMap measureViews(int w, int h, bool greenFirst, float a, float b, MakeReader&& reader) {
    const int bw = w / 2, bh = h / 2, T = kViewTile;
    ViewMap map; map.cols = std::max(1, bw / T); map.rows = std::max(1, bh / T);
    const size_t cells = size_t(map.cols) * map.rows;
    struct Sum { double n, level, ds, ss, dd; };
    std::vector<Sum> sums(cells, Sum{});
    const SlopeRow slope[2] = {SlopeRow(bw, greenFirst), SlopeRow(bw, !greenFirst)};
    parallelRows(map.rows, [&](int row) {
        auto read = reader();
        const int y0 = row * T, y1 = row + 1 == map.rows ? bh : y0 + T;
        std::vector<float> line[2] = {std::vector<float>(size_t(w)), std::vector<float>(size_t(w))}, sx(static_cast<size_t>(bw)), sy(static_cast<size_t>(bw));
        struct Means { std::vector<float> m, d[2]; std::vector<uint8_t> top; };
        std::vector<Means> ring(5);
        auto load = [&](int by) {
            Means& t = ring[size_t((by % 5 + 5) % 5)];
            t.m.resize(size_t(bw)); t.d[0].resize(size_t(bw)); t.d[1].resize(size_t(bw)); t.top.resize(size_t(bw));
            const int from = by < 0 ? -by : by >= bh ? 2 * bh - 2 - by : by;  // mirrored: keeps the colours
            read(2 * from, line[0].data()); read(2 * from + 1, line[1].data());
            for (int i = 0; i < bw; ++i) {
                const float p = line[0][2 * i], q = line[0][2 * i + 1], r = line[1][2 * i], s = line[1][2 * i + 1];
                t.top[i] = std::max(std::max(p, q), std::max(r, s)) >= kClipped;
                t.m[i] = t.top[i] ? 0 : .25f * (p + q + r + s); t.d[0][i] = .5f * (q + s - p - r); t.d[1][i] = .5f * (r + s - p - q);
            }
        };
        for (int by = y0 - 2; by < y0 + 2; ++by) load(by);
        for (int by = y0; by < y1; ++by) {
            load(by + 2);
            const Means* t[5]; const float* r[5];
            for (int i = 0; i < 5; ++i) { t[i] = &ring[size_t(((by - 2 + i) % 5 + 5) % 5)]; r[i] = t[i]->m.data(); }
            predictSteps(r, slope[by & 1], 2, bw - 2, sx.data(), sy.data());
            for (int i = 2; i < bw - 2; ++i) {
                bool top = false;
                for (int k = 0; k < 5; ++k) for (int x = -2; x <= 2; ++x) top |= t[k]->top[i + x] != 0;
                if (top) continue;
                Sum& s = sums[size_t(row) * map.cols + std::min(i / T, map.cols - 1)];
                const float dx = t[2]->d[0][i], dy = t[2]->d[1][i];
                s.n += 1; s.level += r[2][i];
                s.ds += dx * sx[i] + dy * sy[i]; s.ss += sx[i] * sx[i] + sy[i] * sy[i]; s.dd += dx * dx + dy * dy;
            }
        }
    });
    float power = 0;  // noise of the prediction, in variances of a block mean, sum of both kinds of block
    for (const auto& t : kSlope) for (int r = 0; r < 3; ++r) for (const float c : t[r]) power += c * c * (r ? .5f : 1.f);
    auto smooth = [&](std::vector<float>& v) {
        std::vector<float> o(v.size());
        for (int round = 0; round < 2; ++round) for (const bool down : {false, true}) {
            for (int y = 0; y < map.rows; ++y) for (int x = 0; x < map.cols; ++x) {
                const size_t i = size_t(y) * map.cols + x;
                const size_t p = down ? size_t(std::max(y - 1, 0)) * map.cols + x : size_t(y) * map.cols + std::max(x - 1, 0);
                const size_t q = down ? size_t(std::min(y + 1, map.rows - 1)) * map.cols + x : size_t(y) * map.cols + std::min(x + 1, map.cols - 1);
                o[i] = .25f * v[p] + .5f * v[i] + .25f * v[q];
            }
            v.swap(o);
        }
    };
    std::vector<float> ds(cells), ss(cells), dd(cells), noise(cells);
    for (size_t i = 0; i < cells; ++i) {
        const Sum& s = sums[i];
        const double level = s.n > 0 ? std::max(0., s.level / s.n) : 0, weight = 1 / (level + 1e-3);
        ds[i] = float(weight * s.ds); ss[i] = float(weight * s.ss); dd[i] = float(weight * s.dd);
        noise[i] = float(weight * 2 * s.n * (a * level + b));
    }
    smooth(ds); smooth(ss); smooth(dd); smooth(noise);
    map.score.resize(cells);
    for (size_t i = 0; i < cells; ++i) {  // noise only hides the relation: its share comes out of both energies, at most three quarters of them
        const float predicted = std::max(ss[i] - noise[i] * power / 8, .25f * ss[i]), measured = std::max(dd[i] - noise[i], .25f * dd[i]);
        map.score[i] = ds[i] / std::sqrt(predicted * measured + 1e-20f);
    }
    return map;
}

/** Puts the pixels of reversed blocks back in order, in an n x n window (n even) that starts with frame block (blockX, blockY), which may lie outside the frame. */
template <class T> void turnBlocks(const ViewMap& map, T* window, int n, int blockX, int blockY) {
    parallelRows(n / 2, [&](int y) {
        const float fy = std::clamp((blockY + y + .5f) / kViewTile - .5f, 0.f, float(map.rows - 1));
        const int y0 = std::min(int(fy), std::max(0, map.rows - 2)), y1 = std::min(y0 + 1, map.rows - 1);
        const float *u = map.score.data() + size_t(y0) * map.cols, *v = map.score.data() + size_t(y1) * map.cols, ty = fy - y0;
        T *p = window + size_t(2 * y) * n, *q = p + n;
        for (int x = 0; x < n / 2; ++x) {
            const float fx = std::clamp((blockX + x + .5f) / kViewTile - .5f, 0.f, float(map.cols - 1));
            const int x0 = std::min(int(fx), std::max(0, map.cols - 2)), x1 = std::min(x0 + 1, map.cols - 1);
            const float s = u[x0] + (u[x1] - u[x0]) * (fx - x0), t = v[x0] + (v[x1] - v[x0]) * (fx - x0);
            if (s + (t - s) * ty >= -kViewLimit) continue;
            T &a = p[2 * x], &b = p[2 * x + 1], &c = q[2 * x], &d = q[2 * x + 1];
            std::swap(a, d); std::swap(b, c);
        }
    });
}

}  // namespace hgfu

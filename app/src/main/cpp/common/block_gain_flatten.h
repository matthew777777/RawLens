// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Per-shot sub-pixel gain flattening for block CFAs (Quad Bayer 2x2, Tetra2pixel/hexadeca 4x4).
//
// Same-colour pixels inside one block sit at different positions under the on-chip lens and do not
// respond equally (S5KHPE 4x4 measured ~20 % p-p, 2026-12-20). Vendor ISPs calibrate this out before
// their remosaic; routes that read the raw blocks themselves must do it too, or the fixed pattern
// shows as a woven "canvas" texture. The table is measured from the frame: 64 px tiles give each
// position's ratio to its block mean, the median over flat, unclipped tiles is taken, and every
// block's n*n gains are normalised to mean 1 so colour balance is unchanged. Image origin must be
// on the CFA super-cell (multiple of 2n) so (y mod 2n, x mod 2n) is the sensor position.
#include <cmath>
#include <thread>
#include <atomic>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace rawlens {

struct BlockGainResult {
    int flatTiles = 0;      // tiles used; 0 = skipped (too few flat tiles / bad input)
    float peakToPeak = 0;   // measured gain spread (0.2 = 20 %)
};

// Measures only: gain[(y mod 2n) * 2n + (x mod 2n)], mean 1 per block; flatTiles = 0 = not measurable (gain untouched).
inline BlockGainResult measureBlockGain(const uint16_t* img, int w, int h, int n, float black, float white,
                                        std::array<float, 64>& gain, size_t stride = 0) {
    if (!stride) stride = size_t(w);
    BlockGainResult result;
    if ((n != 2 && n != 4) || w < 128 || h < 128 || !(white > black + 64)) return result;
    constexpr int T = 64;
    const int P = 2 * n, PP = P * P, tx = w / T, ty = h / T;
    const float invN2 = 1.0f / float(n * n);
    std::vector<float> tiles;
    tiles.reserve(size_t(tx) * ty * PP);
    std::array<float, 64> sum{};
    std::array<float, 4> msum{};
    std::array<float, 16> quarter{};  // per tile quarter x colour: flatness check robust to per-block noise
    float v[16];
    for (int by = 0; by < ty; ++by) for (int bx = 0; bx < tx; ++bx) {
        sum.fill(0); msum.fill(0); quarter.fill(0);
        bool ok = true;
        for (int y0 = by*T; ok && y0 < by*T+T; y0 += n) for (int x0 = bx*T; x0 < bx*T+T; x0 += n) {
            float m = 0, mx = 0;
            for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
                const float s = float(img[size_t(y0+y)*stride + x0+x]) - black;
                v[y*n+x] = s; m += s; mx = std::max(mx, s);
            }
            m *= invN2;
            if (m < 8 || mx >= white - black - 4) { ok = false; break; }
            const int c = ((y0 / n) & 1)*2 + ((x0 / n) & 1);
            msum[c] += m;
            quarter[(((y0 - by*T) >= T/2)*2 + ((x0 - bx*T) >= T/2))*4 + c] += m;
            float* s = sum.data() + (y0 % P)*P + (x0 % P);
            for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) s[y*P+x] += v[y*n+x];
        }
        for (int c = 0; ok && c < 4; ++c) {  // textured tile: quarters of one colour differ > 15 %
            float a = quarter[c], b = quarter[c];
            for (int q = 1; q < 4; ++q) { a = std::min(a, quarter[q*4+c]); b = std::max(b, quarter[q*4+c]); }
            if (b > a*1.15f) ok = false;
        }
        if (!ok) continue;
        for (int k = 0; k < PP; ++k) tiles.push_back(sum[k] / msum[((k / P) / n)*2 + ((k % P) / n)]);
    }
    const size_t count = tiles.size() / PP;
    if (count < 64) return result;
    std::vector<float> col(count);
    for (int k = 0; k < PP; ++k) {
        for (size_t i = 0; i < count; ++i) col[i] = tiles[i*PP + k];
        std::nth_element(col.begin(), col.begin() + count/2, col.end());
        gain[k] = std::clamp(col[count/2], 0.7f, 1.3f);
    }
    for (int c = 0; c < 4; ++c) {
        const int oy = (c >> 1)*n, ox = (c & 1)*n;
        float m = 0;
        for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) m += gain[(oy+y)*P + ox+x];
        for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) gain[(oy+y)*P + ox+x] *= float(n*n) / m;
    }
    const auto [mn, mx] = std::minmax_element(gain.begin(), gain.begin() + PP);
    result.flatTiles = int(count);
    result.peakToPeak = *mx - *mn;
    return result;
}

inline BlockGainResult flattenBlockGain(uint16_t* img, int w, int h, int n, float black, float white) {
    std::array<float, 64> gain{};
    const BlockGainResult result = measureBlockGain(img, w, h, n, black, white, gain);
    if (!result.flatTiles) return result;
    const int P = 2 * n, PP = P * P;
    const int levels = int(white) + 1;
    if (size_t(levels) * PP <= (size_t(1) << 22)) {
        // Integer input up to white: one lookup per position (at most 8 MiB, 128 KiB for 10-bit 4x4).
        std::vector<uint16_t> lut(size_t(PP) * levels);
        for (int k = 0; k < PP; ++k) for (int i = 0; i < levels; ++i)
            lut[size_t(k)*levels + i] = uint16_t(std::min(std::max(black + (i - black) / gain[k], 0.0f), white) + 0.5f);
        for (int y = 0; y < h; ++y) {
            uint16_t* row = img + size_t(y)*w;
            const uint16_t* l = lut.data() + size_t(y % P)*P*levels;
            for (int x = 0; x < w; ++x) row[x] = l[(x % P)*levels + std::min<int>(row[x], levels - 1)];
        }
    } else {
        std::array<float, 64> inv{};
        for (int k = 0; k < PP; ++k) inv[k] = 1 / gain[k];
        for (int y = 0; y < h; ++y) {
            uint16_t* row = img + size_t(y)*w;
            const float* g = inv.data() + (y % P)*P;
            for (int x = 0; x < w; ++x)
                row[x] = uint16_t(std::min(std::max(black + (row[x] - black) * g[x % P], 0.0f), white) + 0.5f);
        }
    }
    return result;
}

/**
 * The same measurement across the field. Neighbours of one colour under a shared microlens differ by a few per cent in
 * the centre and up to 50 % at the edges (vivo V2454A; S5KHPE 5-14 %), smoothly: one table for the frame leaves most
 * of it. Every position of the (2n)^2 period gets a polynomial surface, fitted robustly to all unclipped tiles, textured
 * and dark ones with less weight: with flat tiles alone the surface runs away where a scene has none. Held-out regions
 * choose its order. The result is sampled into cols x rows tables, each
 * at its cell centre, meant for bilinear use. Empty = not measurable.
 */
struct BlockGainMap {
    int cols = 0, rows = 0, period = 0, flatTiles = 0 /* tiles used */, order = 0;
    float peakToPeak = 0;     // largest spread inside one table
    std::vector<float> gain;  // [row][col][(y mod P) * P + x mod P]
};

namespace gainfit {
constexpr int kTerms = 21;  // order 5
inline int terms(int order) { return (order + 1) * (order + 2) / 2; }
inline void basis(double x, double y, double* b) {
    int k = 0;
    for (int d = 0; d <= 5; ++d) for (int j = 0; j <= d; ++j) {  // ascending order: a prefix is the lower-order basis
        double v = 1;
        for (int i = 0; i < d - j; ++i) v *= x;
        for (int i = 0; i < j; ++i) v *= y;
        b[k++] = v;
    }
}
/** Robust (reweighted) least squares of value on the first n basis terms of the rows with fold != skip. */
inline bool fit(const std::vector<std::array<double, kTerms>>& A, const std::vector<float>& trust, const std::vector<float>& value, const std::vector<uint8_t>& fold,
                int skip, int n, int rounds, std::array<double, kTerms>& c) {
    std::vector<double> weight(trust.begin(), trust.end());
    std::vector<float> r;
    for (int round = 0; round < rounds; ++round) {
        double M[kTerms][kTerms + 1] = {};
        for (size_t i = 0; i < A.size(); ++i) {
            if (fold[i] == skip) continue;
            for (int a = 0; a < n; ++a) {
                const double wa = weight[i] * A[i][a];
                for (int b = a; b < n; ++b) M[a][b] += wa * A[i][b];
                M[a][n] += wa * value[i];
            }
        }
        for (int a = 0; a < n; ++a) { M[a][a] += 1e-3; for (int b = 0; b < a; ++b) M[a][b] = M[b][a]; }
        for (int a = 0; a < n; ++a) {  // symmetric positive definite: no pivoting
            if (!(M[a][a] > 1e-12)) return false;
            for (int b = a + 1; b < n; ++b) {
                const double f = M[b][a] / M[a][a];
                for (int k = a; k <= n; ++k) M[b][k] -= f * M[a][k];
            }
        }
        for (int a = n - 1; a >= 0; --a) {
            double v = M[a][n];
            for (int k = a + 1; k < n; ++k) v -= M[a][k] * c[k];
            c[a] = v / M[a][a];
        }
        if (round + 1 == rounds) break;
        r.clear();
        std::vector<float> all(A.size());
        for (size_t i = 0; i < A.size(); ++i) {
            double v = 0;
            for (int a = 0; a < n; ++a) v += A[i][a] * c[a];
            all[i] = std::fabs(float(value[i] - v));
            if (fold[i] != skip) r.push_back(all[i] * std::sqrt(trust[i]));
        }
        std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
        const float s = 1.4826f * r[r.size() / 2] + 1e-4f;
        for (size_t i = 0; i < A.size(); ++i) weight[i] = trust[i] / std::max(all[i] * std::sqrt(trust[i]) / s, .5f);
    }
    return true;
}
}  // namespace gainfit

inline BlockGainMap measureBlockGainMap(const uint16_t* img, int w, int h, int n, float black, float white, size_t stride = 0) {
    if (!stride) stride = size_t(w);
    BlockGainMap map;
    if ((n != 2 && n != 4) || w < 128 || h < 128 || !(white > black + 64)) return map;
    constexpr int T = 64;
    const int P = 2 * n, PP = P * P, tx = w / T, ty = h / T, threads = int(std::clamp(std::thread::hardware_concurrency(), 1u, 6u));
    struct Tile { float x, y, trust; std::array<float, 64> g; };
    std::vector<std::vector<Tile>> found(static_cast<size_t>(ty));
    auto parallel = [&](int count, auto&& body) {
        std::atomic<int> next{0};
        std::vector<std::thread> pool;
        auto work = [&] { for (int i; (i = next++) < count;) body(i); };
        for (int i = 1; i < threads; ++i) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
    };
    parallel(ty, [&](int by) {
        for (int bx = 0; bx < tx; ++bx) {
            Tile t{(bx + .5f) * T / w * 2 - 1, (by + .5f) * T / h * 2 - 1, 1, {}};
            std::array<float, 4> mean{}, lo, hi; std::array<float, 16> quarter{};
            bool ok = true;
            for (int y = 0; ok && y < T; ++y) {
                const uint16_t* r = img + size_t(by * T + y) * stride + bx * T;
                const int yp = y % P, c0 = (yp / n) * 2, q0 = (y >= T / 2) * 8;
                for (int x = 0; x < T; ++x) {
                    const float v = float(r[x]) - black;
                    if (v >= white - black - 4) { ok = false; break; }
                    const int xp = x % P, c = c0 + xp / n;
                    t.g[yp * P + xp] += v;
                    quarter[q0 + (x >= T / 2) * 4 + c] += v;
                }
            }
            for (int c = 0; ok && c < 4; ++c) {
                lo[c] = hi[c] = quarter[c];
                for (int q = 0; q < 4; ++q) { lo[c] = std::min(lo[c], quarter[q * 4 + c]); hi[c] = std::max(hi[c], quarter[q * 4 + c]); mean[c] += quarter[q * 4 + c]; }
                mean[c] /= float(n * n);  // of the sums of one position
                const float level = mean[c] * PP / (T * T);
                if (level < 2 || !(lo[c] > 0)) { ok = false; break; }
                // Expected error of the ratio: shading and texture, and one code of noise at this level.
                const float e = (hi[c] / lo[c] - 1) * .2f, noise = std::sqrt(float(PP)) / T * 1.5f / level;
                t.trust = std::min(t.trust, 1e-4f / (1e-4f + e * e + noise * noise));
            }
            if (!ok) continue;
            for (int k = 0; k < PP; ++k) t.g[k] /= mean[(k / P / n) * 2 + (k % P) / n];
            found[by].push_back(t);
        }
    });
    std::vector<Tile> tiles;
    for (auto& f : found) tiles.insert(tiles.end(), f.begin(), f.end());
    if (tiles.size() < 64) return map;
    map.flatTiles = int(tiles.size());
    auto thin = [&](size_t most) {
        std::vector<Tile> out;
        const double step = std::max(1.0, double(tiles.size()) / double(most));
        for (double i = 0; size_t(i) < tiles.size(); i += step) out.push_back(tiles[size_t(i)]);
        return out;
    };
    struct Data { std::vector<std::array<double, gainfit::kTerms>> A; std::vector<float> trust; std::vector<uint8_t> fold; std::vector<std::vector<float>> value; };
    auto prepare = [&](const std::vector<Tile>& from) {
        Data d; d.A.resize(from.size()); d.value.assign(size_t(PP), std::vector<float>(from.size()));
        for (size_t i = 0; i < from.size(); ++i) {
            gainfit::basis(from[i].x, from[i].y, d.A[i].data());
            d.trust.push_back(from[i].trust);
            d.fold.push_back(uint8_t((int((from[i].x + 1) * 6) * 5 + int((from[i].y + 1) * 5) * 3) % 4));  // whole regions
            for (int k = 0; k < PP; ++k) d.value[k][i] = from[i].g[k];
        }
        return d;
    };
    constexpr int kOrders[] = {0, 1, 2, 3, 5};
    std::array<double, 5> error{};
    {
        const Data d = prepare(thin(1200));
        std::vector<std::array<double, 5>> part(size_t(PP), std::array<double, 5>{});
        parallel(PP, [&](int k) {
            for (int o = 0; o < 5; ++o) for (int f = 0; f < 4; ++f) {
                std::array<double, gainfit::kTerms> c{};
                if (!gainfit::fit(d.A, d.trust, d.value[k], d.fold, f, gainfit::terms(kOrders[o]), 3, c)) { part[k][o] += 1e9; continue; }
                for (size_t i = 0; i < d.A.size(); ++i) if (d.fold[i] == f) {
                    double v = 0;
                    for (int a = 0; a < gainfit::terms(kOrders[o]); ++a) v += d.A[i][a] * c[a];
                    part[k][o] += std::fabs(d.value[k][i] - v) * std::sqrt(d.trust[i]);
                }
            }
        });
        for (const auto& p : part) for (int o = 0; o < 5; ++o) error[o] += p[o];
    }
    map.order = kOrders[std::min_element(error.begin(), error.end()) - error.begin()];
    const int count = gainfit::terms(map.order);
    std::vector<std::array<double, gainfit::kTerms>> surface(size_t(PP), std::array<double, gainfit::kTerms>{});
    std::atomic<bool> good{true};
    {
        const Data d = prepare(thin(4000));
        parallel(PP, [&](int k) { if (!gainfit::fit(d.A, d.trust, d.value[k], d.fold, -1, count, 8, surface[k])) good = false; });
    }
    if (!good) return map.flatTiles = 0, map;
    map.cols = 32; map.rows = 24; map.period = P;
    map.gain.resize(size_t(map.cols) * map.rows * PP);
    for (int y = 0; y < map.rows; ++y) for (int x = 0; x < map.cols; ++x) {
        std::array<double, gainfit::kTerms> b;
        gainfit::basis((x + .5) / map.cols * 2 - 1, (y + .5) / map.rows * 2 - 1, b.data());
        float* g = map.gain.data() + (size_t(y) * map.cols + x) * PP;
        for (int k = 0; k < PP; ++k) {
            double v = 0;
            for (int a = 0; a < count; ++a) v += b[a] * surface[k][a];
            g[k] = std::clamp(float(v), .4f, 2.f);
        }
        for (int c = 0; c < 4; ++c) {
            const int oy = (c >> 1) * n, ox = (c & 1) * n;
            float m = 0;
            for (int yy = 0; yy < n; ++yy) for (int xx = 0; xx < n; ++xx) m += g[(oy + yy) * P + ox + xx];
            for (int yy = 0; yy < n; ++yy) for (int xx = 0; xx < n; ++xx) g[(oy + yy) * P + ox + xx] *= float(n * n) / m;
        }
        const auto [mn, mx] = std::minmax_element(g, g + PP);
        map.peakToPeak = std::max(map.peakToPeak, *mx - *mn);
    }
    return map;
}

}  // namespace rawlens

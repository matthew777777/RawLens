// D110: motion followed through the burst. Block matching looks at every frame on its own: beyond its near chain's reach (46 grey px)
// a small object is outvoted by the background on the coarse levels. An object that moved v per frame is near n v in frame n, so each
// tile (and its neighbours) proposes that place, forwards and then backwards through the burst, and a proposal counts only where it
// fits clearly better. Own derivation (constant velocity); python: align.track. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace mfsrv2 {

struct MotionTrack {
    static constexpr int kTile = 8, kWin = 16, kPad = 4;       // half-size grey px; the window reaches 4 px past the tile
    static constexpr float kCap = 40.0f;                       // a sample's misfit in noise variances, at most
    static constexpr float kSettled = 1.6f;                    // mean misfit (1 = noise alone) from which a tile is looked at
    static constexpr float kMargin = 0.25f, kStep = 0.02f;     // a proposal / a local step must fit better by this
    static constexpr float kKeep = 0.85f, kFar = 1.5f;         // the old vector goes only for a 15 % better fit more than 1.5 raw px away
    static constexpr float kGainSpan = 1.5f;                   // frames exposed more differently than this are not followed
    float kSteadyPx = std::getenv("MFSRV2_TRACK_PX") ? (float)std::atof(std::getenv("MFSRV2_TRACK_PX")) : 2.0f, kSteady = 0.08f;   // half-size px, share of the vector
    // or fit so much better that chance and a repeated pattern are out (share of the old misfit, and the least gain)
    float kSure = std::getenv("MFSRV2_TRACK_SURE") ? (float)std::atof(std::getenv("MFSRV2_TRACK_SURE")) : 0.6f, kSureBy = std::getenv("MFSRV2_TRACK_BY") ? (float)std::atof(std::getenv("MFSRV2_TRACK_BY")) : 3.0f;
    float kGrad = std::getenv("MFSRV2_TRACK_GRAD") ? (float)std::atof(std::getenv("MFSRV2_TRACK_GRAD")) : 1.0f / 6;
    double ms = 0, share = 0;

    // raw(n): RGGB mosaic of frame n; flow[n - 1]: (ny, nx, 2) raw px, 16 px tiles, changed in place; a, b: noise variance a x + b per site
    template <class Raw, class Img>
    void run(const Raw& raw, int F, int H, int W, const float* gain, float black, float white, double a, double b, std::vector<Img>& flow) {
        const auto t0 = std::chrono::steady_clock::now();
        h = H / 2, w = W / 2;
        const int ny = flow[0].h, nx = flow[0].w, nt = ny * nx;
        std::vector<int> used{0};
        for (int n = 1; n < F; ++n)
            if (gain[n - 1] < kGainSpan && gain[n - 1] > 1 / kGainSpan) used.push_back(n);
        const int M = (int)used.size();
        if (M < 3 || std::getenv("MFSRV2_NO_TRACK")) return;
        std::vector<std::vector<float>> G(M);
        parallel(M, [&](int m) { G[m] = grey(raw(used[m]), W, black, white, m ? gain[used[m] - 1] : 1.0f); });
        // window weights, reference samples and their noise
        float k[kWin * kWin], ks = 0;
        for (int i = 0; i < kWin * kWin; ++i) { const float y = i / kWin - 7.5f, x = i % kWin - 7.5f;
            if (((i / kWin) & 1) || (i & 1)) { k[i] = 0; continue; }     // every second row and column: a quarter of the work, same result
            ks += k[i] = std::exp(-(y * y + x * x) / (2 * 4.5f * 4.5f)); }
        const float blurred = 0.1179f;                         // noise variance left by the blur, x 4 (two frames below)
        std::vector<float> iv(G[0].size());                    // 1 / expected squared misfit: noise + what a whole-pixel vector misses (up to half a
        parallel(h, [&](int y) {                               // pixel per axis, variance 1 / 12, times the squared gradient), so a sharp still edge is settled
            for (int x = 0; x < w; ++x) {
                const float *A = G[0].data(), r = A[(size_t)y * w + x];
                const float gx = 0.5f * (A[(size_t)y * w + std::min(x + 1, w - 1)] - A[(size_t)y * w + std::max(x - 1, 0)]);
                const float gy = 0.5f * (A[(size_t)std::min(y + 1, h - 1) * w + x] - A[(size_t)std::max(y - 1, 0) * w + x]);
                iv[(size_t)y * w + x] = 1 / ((float)(a * std::max(r, 0.0f) + b) * 0.5f * blurred + kGrad * (gx * gx + gy * gy) + 1e-12f);
            }
        });
        auto cost = [&](int m, int t, int fx, int fy) {
            const int y0 = t / nx * kTile - kPad, x0 = t % nx * kTile - kPad;
            const float *A = G[0].data(), *B = G[m].data();
            float s = 0;
            for (int j = 0; j < kWin; j += 2) {
                const int ry = std::clamp(y0 + j, 0, h - 1), my = y0 + j + fy;
                float row = 0;
                for (int i = 0; i < kWin; i += 2) {
                    const int mx = x0 + i + fx;
                    float e = kCap;
                    if (my >= 0 && my < h && mx >= 0 && mx < w) {
                        const size_t q = (size_t)ry * w + std::clamp(x0 + i, 0, w - 1);
                        const float d = B[(size_t)my * w + mx] - A[q];
                        e = std::min(kCap, d * d * iv[q]);
                    }
                    row += k[j * kWin + i] * e;
                }
                s += row;
            }
            return s / ks;
        };
        struct V { int x = 0, y = 0; };
        std::vector<std::vector<V>> v(M, std::vector<V>(nt));
        std::vector<std::vector<float>> c(M, std::vector<float>(nt)), old;
        std::vector<std::vector<uint8_t>> hot(M, std::vector<uint8_t>(nt, 0)), on = hot;
        auto rows = [&](const std::function<void(int)>& f) { parallel(ny, [&](int y) { for (int x = 0; x < nx; ++x) f(y * nx + x); }); };
        for (int m = 1; m < M; ++m) {
            const auto& q = flow[used[m] - 1].v;
            rows([&](int t) { v[m][t] = {(int)std::lrint(q[t * 2] / 2), (int)std::lrint(q[t * 2 + 1] / 2)}, c[m][t] = cost(m, t, v[m][t].x, v[m][t].y); });
            for (int t = 0; t < nt; ++t) hot[m][t] |= c[m][t] > kSettled;
        }
        old = c;
        for (int m = 1; m < M; ++m)
            for (int t = 0; t < nt; ++t)
                for (int j = -1; j <= 1; ++j)
                    for (int i = -1; i <= 1; ++i) on[m][t] |= hot[m][at(t, i, j, nx, ny)];
        static const int off[9][2] = {{0, 0}, {0, -1}, {0, 1}, {-1, 0}, {1, 0}, {-2, -2}, {2, 2}, {2, -2}, {-2, 2}};
        auto visit = [&](int m, const std::vector<std::function<V(int)>>& from) {
            const std::vector<V> v0 = v[m];
            rows([&](int t) {
                if (!on[m][t]) return;
                V best = v0[t];
                float bc = c[m][t];
                V seen[48];
                int ns = 0;
                seen[ns++] = best;
                auto offer = [&](V u, float margin) { for (int i = 0; i < ns; ++i) if (seen[i].x == u.x && seen[i].y == u.y) return; if (ns < 48) seen[ns++] = u; const float e = cost(m, t, u.x, u.y); if (e < bc - margin) best = u, bc = e; };
                for (auto& o : off) offer(v0[at(t, o[0], o[1], nx, ny)], kMargin);
                for (auto& p : from) for (auto& o : off) offer(p(at(t, o[0], o[1], nx, ny)), kMargin);
                ns = 0;
                for (int s = 2; s; --s) {
                    const V z = best;
                    for (int j = -s; j <= s; j += s) for (int i = -s; i <= s; i += s) offer({z.x + i, z.y + j}, kStep);
                }
                v[m][t] = best, c[m][t] = bc;
            });
        };
        auto scaled = [&](int m, int to) { const float s = (float)used[to] / used[m]; return [&, m, s](int t) { return V{(int)std::lrint(v[m][t].x * s), (int)std::lrint(v[m][t].y * s)}; }; };
        for (int it = 0; it < 2; ++it) {
            for (int m = 1; m < M; ++m) {
                std::vector<std::function<V(int)>> p;
                if (m > 1) {
                    const float s = (float)(used[m] - used[m - 1]) / (used[m - 1] - used[m - 2]);
                    p.push_back([&, m, s](int t) { const V p1 = v[m - 1][t], p2 = v[m - 2][t]; return V{p1.x + (int)std::lrint((p1.x - p2.x) * s), p1.y + (int)std::lrint((p1.y - p2.y) * s)}; });
                    p.push_back(scaled(m - 1, m));
                }
                visit(m, p);
            }
            for (int m = M - 2; m > 0; --m) visit(m, {scaled(m + 1, m)});
        }
        size_t changed = 0;
        for (int m = 1; m < M; ++m)
            for (int it = 0; it < 2; ++it) {                    // a single tile may not chase noise: the 3 x 3 vector median where it fits about as well
                const std::vector<V> v0 = v[m];
                rows([&](int t) {
                    if (!on[m][t]) return;
                    V q[9];
                    int n = 0, bi = 0, bd = 1 << 30;
                    for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) q[n++] = v0[at(t, i, j, nx, ny)];
                    for (int i = 0; i < 9; ++i) {
                        int d = 0;
                        for (auto& o : q) d += std::abs(o.x - q[i].x) + std::abs(o.y - q[i].y);
                        if (d < bd) bd = d, bi = i;
                    }
                    const float e = cost(m, t, q[bi].x, q[bi].y);
                    if (e < c[m][t] * 1.1f + kMargin) v[m][t] = q[bi], c[m][t] = e;
                });
            }
        // motion grows with time, a jump by one period of a pattern does not: the vector must agree with the frame before or after it
        auto steady = [&](int m, int t) {
            const V u = v[m][t];
            for (int o : {m - 1, m + 1}) {
                if (o < 1 || o >= M) continue;
                const float s = (float)used[m] / used[o], dx = u.x - s * v[o][t].x, dy = u.y - s * v[o][t].y;
                if (std::hypot(dx, dy) < kSteadyPx * std::max(s, 1.0f) + kSteady * std::hypot((float)u.x, (float)u.y)) return true;
            }
            return false;
        };
        auto moves = [&](int m, int t) {                        // and differ from the still scene's vector by more than it could slip
            const auto& q = flow[used[m] - 1].v;
            return std::hypot(2 * v[m][t].x - q[t * 2], 2 * v[m][t].y - q[t * 2 + 1]) > kFar;
        };
        for (int m = 1; m < M; ++m) {
            auto& q = flow[used[m] - 1].v;
            std::vector<uint8_t> did(nt, 0);
            rows([&](int t) {
                if (!on[m][t] || !(c[m][t] < old[m][t] * kKeep - kMargin) || !moves(m, t)) return;
                if (!steady(m, t) && !(c[m][t] < old[m][t] * kSure && old[m][t] - c[m][t] > kSureBy)) return;
                const V u = v[m][t];
                auto sub = [&](float l, float r) { const float z = l + r - 2 * c[m][t]; return z > 0.05f ? std::clamp((l - r) / (2 * z), -0.5f, 0.5f) : 0.0f; };
                const float x = 2 * (u.x + sub(cost(m, t, u.x - 1, u.y), cost(m, t, u.x + 1, u.y))), y = 2 * (u.y + sub(cost(m, t, u.x, u.y - 1), cost(m, t, u.x, u.y + 1)));
                if (std::hypot(x - q[t * 2], y - q[t * 2 + 1]) > kFar) q[t * 2] = x, q[t * 2 + 1] = y, did[t] = 1;
            });
            for (uint8_t d : did) changed += d;
        }
        share = (double)changed / ((double)nt * (M - 1));
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    friend class TrackVk;
private:
    int h = 0, w = 0;
    static int at(int t, int i, int j, int nx, int ny) { return std::clamp(t / nx + j, 0, ny - 1) * nx + std::clamp(t % nx + i, 0, nx - 1); }
    static void parallel(int n, const std::function<void(int)>& f) {
        const int T = std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 4);
        std::vector<std::thread> th;
        for (int k = 0; k < T; ++k) th.emplace_back([&, k] { for (int i = k; i < n; i += T) f(i); });
        for (auto& t : th) t.join();
    }
    std::vector<float> grey(const uint16_t* r, int W, float black, float white, float g) const {   // D124: Gaussian on the RAW pixels (tr_blur.glsl)
        static constexpr float k[6] = {0.22769839f, 0.15951692f, 0.07828893f, 0.02691788f, 0.00648378f, 0.00109411f};
        const int H = 2 * h;
        auto site = [](int i, int n) { return i < 0 ? i & 1 : i >= n ? n - 2 + (i & 1) : i; };
        std::vector<float> q((size_t)h * w), t((size_t)H * w);
        const float s = 1 / ((white - black) * g);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < w; ++x) { const uint16_t* p = r + (size_t)y * W; float o = 0; for (int i = 0; i < 6; ++i) o += k[i] * ((float)p[site(2 * x - i, W)] + p[site(2 * x + 1 + i, W)]); t[(size_t)y * w + x] = (o - black) * s; }
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) { float o = 0; for (int i = 0; i < 6; ++i) o += k[i] * (t[(size_t)site(2 * y - i, H) * w + x] + t[(size_t)site(2 * y + 1 + i, H) * w + x]); q[(size_t)y * w + x] = o; }
        return q;
    }
};

}  // namespace mfsrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The learned demosaic tools/demosaic/hgf on the CPU (reference form for LK-R v2's start image): sqrt, bias-free grouped convolutions on
// packed 2 x 2 cells, square; measured samples copied. File: int width, depth, then head[w][4][9], gate[w], per block g4[w][4][9], mix[w][w],
// gate[w], tail[8][w], skip[8][4][9] (float32; read in Python by python/lkr/v2/burst.py).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
namespace lkrv2 {
struct Hgf {
  int w = 0, d = 0;
  std::vector<float> head, hg, tail, skip;
  struct Blk { std::vector<float> a, b, g; };
  std::vector<Blk> blk;
  bool load(const char* file) {
    FILE* f = std::fopen(file, "rb");
    if (!f) return false;
    int n[2] = {0, 0};
    bool ok = std::fread(n, 4, 2, f) == 2 && n[0] > 0 && n[0] <= 64 && n[1] > 0 && n[1] <= 32;
    auto rd = [&](std::vector<float>& v, size_t k) { v.resize(k); ok = ok && std::fread(v.data(), 4, k, f) == k; };
    if (ok) {
      const size_t q = size_t(n[0]);
      rd(head, q * 36); rd(hg, q); blk.resize(size_t(n[1]));
      for (Blk& b : blk) { rd(b.a, q * 36); rd(b.b, q * q); rd(b.g, q); }
      rd(tail, 8 * q); rd(skip, 8 * 36);
    }
    std::fclose(f);
    w = ok ? n[0] : 0; d = n[1];
    return ok;
  }
  // view: h x w mosaic (RGGB, linear), out: 3 x h x w
  void run(const float* view, int h0, int w0, float* out) const {
    const int P = 20, H = h0 / 2 + 2 * P, W = w0 / 2 + 2 * P;
    const size_t n = size_t(H) * W;
    auto mir = [](int i, int m) { if (i < 0) i = -i; return i >= m ? 2 * (m - 1) - i : i; };
    std::vector<float> in(4 * n), x(n * w), t(n * w), u(n * w), o(8 * n, 0.0f);
    for (int c = 0; c < 4; ++c) for (int Y = 0; Y < H; ++Y) for (int X = 0; X < W; ++X) {
      const float v = view[size_t(mir(2 * (Y - P) + (c >> 1), h0)) * w0 + mir(2 * (X - P) + (c & 1), w0)];
      in[size_t(c) * n + size_t(Y) * W + X] = std::copysign(std::sqrt(std::abs(v)), v);
    }
    auto c3 = [&](const float* s, float* dst, const float* k) {   // dst += s * k (3 x 3, zero padding)
      for (int q = 0; q < 9; ++q) {
        const float kv = k[q];
        const int dy = q / 3 - 1, dx = q % 3 - 1;
        for (int Y = std::max(0, -dy); Y < H - std::max(0, dy); ++Y) {
          const float* a = s + size_t(Y + dy) * W + dx; float* b = dst + size_t(Y) * W;
          for (int X = std::max(0, -dx); X < W - std::max(0, dx); ++X) b[X] += kv * a[X];
        }
      }
    };
    auto gate = [&](std::vector<float>& v, const std::vector<float>& g) { for (int c = 0; c < w; ++c) { float* q = &v[size_t(c) * n]; const float s = g[size_t(c)]; for (size_t i = 0; i < n; ++i) q[i] = q[i] > 0 ? q[i] : s * q[i]; } };
    std::fill(x.begin(), x.end(), 0.0f);
    for (int c = 0; c < w; ++c) for (int i = 0; i < 4; ++i) c3(&in[size_t(i) * n], &x[size_t(c) * n], &head[(size_t(c) * 4 + i) * 9]);
    gate(x, hg);
    for (const Blk& b : blk) {
      std::fill(t.begin(), t.end(), 0.0f);
      for (int c = 0; c < w; ++c) for (int i = 0; i < 4; ++i) c3(&x[size_t(c / 4 * 4 + i) * n], &t[size_t(c) * n], &b.a[(size_t(c) * 4 + i) * 9]);
      u = x;
      for (int c = 0; c < w; ++c) for (int i = 0; i < w; ++i) { const float k = b.b[size_t(c) * w + i]; const float* s = &t[size_t(i) * n]; float* q = &u[size_t(c) * n]; for (size_t j = 0; j < n; ++j) q[j] += k * s[j]; }
      gate(u, b.g);
      x.swap(u);
    }
    for (int c = 0; c < 8; ++c) {
      float* q = &o[size_t(c) * n];
      for (int i = 0; i < 4; ++i) c3(&in[size_t(i) * n], q, &skip[(size_t(c) * 4 + i) * 9]);
      for (int i = 0; i < w; ++i) { const float k = tail[size_t(c) * w + i]; const float* s = &x[size_t(i) * n]; for (size_t j = 0; j < n; ++j) q[j] += k * s[j]; }
    }
    static const int ms[8][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 2}, {3, 0}, {3, 1}}, me[4] = {0, 1, 1, 2};
    const size_t m = size_t(h0) * w0;
    for (int Y = 0; Y < h0 / 2; ++Y) for (int X = 0; X < w0 / 2; ++X) {
      for (int p = 0; p < 4; ++p) { const size_t q = size_t(2 * Y + (p >> 1)) * w0 + 2 * X + (p & 1); out[size_t(me[p]) * m + q] = view[q]; }
      for (int c = 0; c < 8; ++c) {
        const float v = std::max(o[size_t(c) * n + size_t(Y + P) * W + X + P], 0.0f);
        out[size_t(ms[c][1]) * m + size_t(2 * Y + (ms[c][0] >> 1)) * w0 + 2 * X + (ms[c][0] & 1)] = v * v;
      }
    }
  }
};
}  // namespace lkrv2

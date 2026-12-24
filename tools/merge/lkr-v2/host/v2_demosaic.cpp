// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R v2 start-image demosaic (RGGB, R at (0,0)), written for noisy linear data that may be negative:
//  - colour differences, never ratios: exact for any offset, nothing blows up near 0;
//  - green from the horizontal / vertical neighbours plus a second-difference correction from the site's own colour, the
//    two directions weighted by their inverse local activity (5 x 5 mean square) after removing what noise alone gives;
//  - the correction is shrunk by signal / (signal + noise) of that activity, so flat noisy areas get the plain 4-neighbour
//    mean instead of amplified noise;
//  - red / blue by interpolating C - G (diagonals weighted the same way at the opposite colour).
// a, b = noise model (var = a v + b). Output planar 3 x h x w.
#include <algorithm>
#include <cstddef>
#include <vector>

namespace {
constexpr int kPad = 6;
inline int mirror(int i, int n) {   // reflect without repeating the edge: keeps the CFA phase
  if (n == 1) return 0;
  const int p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return i < n ? i : p - i;
}
// 5 x 5 box mean; the outer two pixels keep the input
void box5(const std::vector<float>& in, int W, int H, std::vector<float>& tmp, std::vector<float>& out) {
  tmp = in;
  for (int y = 0; y < H; ++y)
    for (int x = 2; x < W - 2; ++x) {
      const float* q = &in[size_t(y) * W + x];
      tmp[size_t(y) * W + x] = (q[-2] + q[-1] + q[0] + q[1] + q[2]) * 0.2f;
    }
  out = tmp;
  for (int y = 2; y < H - 2; ++y)
    for (int x = 0; x < W; ++x) {
      const float* q = &tmp[size_t(y) * W + x];
      out[size_t(y) * W + x] = (q[-2 * W] + q[-W] + q[0] + q[W] + q[2 * W]) * 0.2f;
    }
}
}  // namespace

extern "C" void lkrv2_demosaic(const float* raw, int h, int w, float a, float b, float* rgb) {
  const int W = w + 2 * kPad, H = h + 2 * kPad;   // kPad even: RGGB phase kept
  const size_t N = size_t(W) * H;
  std::vector<float> v(N), eh(N, 0.0f), ev(N, 0.0f), lv(N, 0.0f), t(N), G(N);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) v[size_t(y) * W + x] = raw[size_t(mirror(y - kPad, h)) * w + mirror(x - kPad, w)];
  // directional activity: first difference of the neighbours + second difference of the site (same colours each):
  // noise alone gives 2 s^2 + 6 s^2
  auto sq = [](float q) { return q * q; };
  for (int y = 2; y < H - 2; ++y)
    for (int x = 2; x < W - 2; ++x) {
      const size_t i = size_t(y) * W + x;
      eh[i] = sq(v[i - 1] - v[i + 1]) + sq(2 * v[i] - v[i - 2] - v[i + 2]);
      ev[i] = sq(v[i - W] - v[i + W]) + sq(2 * v[i] - v[i - 2 * W] - v[i + 2 * W]);
    }
  std::vector<float> Eh, Ev;
  box5(eh, W, H, t, Eh);
  box5(ev, W, H, t, Ev);
  box5(v, W, H, t, lv);
  auto noise = [&](size_t i) { return 8.0f * (a * std::max(lv[i], 0.0f) + b) + 1e-12f; };
  auto green = [](int y, int x) { return ((x + y) & 1) != 0; };
  for (int y = 2; y < H - 2; ++y)
    for (int x = 2; x < W - 2; ++x) {
      const size_t i = size_t(y) * W + x;
      if (green(y, x)) { G[i] = v[i]; continue; }
      const float n = noise(i), sh = std::max(Eh[i] - n, 0.0f), sv = std::max(Ev[i] - n, 0.0f);
      const float gh = 0.5f * (v[i - 1] + v[i + 1]) + 0.25f * (2 * v[i] - v[i - 2] - v[i + 2]) * (sh / (sh + n));
      const float gv = 0.5f * (v[i - W] + v[i + W]) + 0.25f * (2 * v[i] - v[i - 2 * W] - v[i + 2 * W]) * (sv / (sv + n));
      const float wh = sq(sv + 0.5f * n), wv = sq(sh + 0.5f * n);   // inverse activity, squared, cross-multiplied
      G[i] = (wh * gh + wv * gv) / (wh + wv);
    }
  std::vector<float>& d = t;   // C - G at the red and blue sites
  for (int y = 2; y < H - 2; ++y)
    for (int x = 2; x < W - 2; ++x) {
      const size_t i = size_t(y) * W + x;
      d[i] = green(y, x) ? 0.0f : v[i] - G[i];
    }
  const size_t P = size_t(h) * w;
  for (int y = kPad; y < H - kPad; ++y)
    for (int x = kPad; x < W - kPad; ++x) {
      const size_t i = size_t(y) * W + x, o = size_t(y - kPad) * w + (x - kPad);
      const float g = G[i];
      float r, bl;
      if (green(y, x)) {
        const float hh = 0.5f * (d[i - 1] + d[i + 1]), vv = 0.5f * (d[i - W] + d[i + W]);
        const bool red_row = (y & 1) == 0;
        r = g + (red_row ? hh : vv);
        bl = g + (red_row ? vv : hh);
      } else {
        const float n = noise(i);   // two diagonals of the other colour's C - G
        const float d1 = sq(d[i - W - 1] - d[i + W + 1]) + 0.5f * n, d2 = sq(d[i - W + 1] - d[i + W - 1]) + 0.5f * n;
        const float oth = g + 0.5f * (d2 * (d[i - W - 1] + d[i + W + 1]) + d1 * (d[i - W + 1] + d[i + W - 1])) / (d1 + d2);
        const bool red = (y & 1) == 0;
        r = red ? v[i] : oth;
        bl = red ? oth : v[i];
      }
      rgb[o] = r; rgb[P + o] = g; rgb[2 * P + o] = bl;
    }
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// DualGreen for merging: LK-R v2 start-image demosaic (RGGB, R at (0,0); linear data, may be noisy and negative).
// Colour is RawLens DualGreen's own local-ratio step (vf_mhcyuv dgRgb): R = (G + o) * mean(R + o) / mean(G + o) - o.
// The green step is NOT the video shader's (that one is RCD-family, GPL); it is new here:
//  - along each axis: neighbour mean + second difference of the site's own colour, scaled by the local green / own-colour
//    level (edges keep their contrast in both colours), shrunk by signal / (signal + noise);
//  - the two axes weighted by inverse 3 x 3 activity after removing what noise alone gives.
//    (Window 3 / 5 and the two noise factors below move the mean by < 0.1 dB over nine scenes: not sensitive.)
// Every ratio uses the floor o = 0.002 + 4 noise sigmas at the local level: well-lit areas work in ratios (no fringes at
// bright edges before white balance), noisy darks fall back to colour differences (nothing blows up near or below 0).
// a, b = noise model (var = a v + b). Output planar 3 x h x w.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {
constexpr int kPad = 6;          // even: RGGB phase kept
constexpr float kFloor = 0.002f, kSigmas = 4.0f, kMaxGain = 4.0f;
constexpr float kShrink = 0.25f;   // share of the noise energy in signal / (signal + noise)

inline int mirror(int i, int n) {   // reflect without repeating the edge: keeps the CFA phase
  if (n == 1) return 0;
  const int p = 2 * (n - 1);
  i = ((i % p) + p) % p;
  return i < n ? i : p - i;
}
inline float sq(float q) { return q * q; }

// (2r+1) x (2r+1) box mean, r <= 2; the outer two pixels keep the input
void box(const std::vector<float>& in, int W, int H, int r, std::vector<float>& tmp, std::vector<float>& out) {
  const float k = 1.0f / float(2 * r + 1);
  tmp = in;
  for (int y = 0; y < H; ++y)
    for (int x = 2; x < W - 2; ++x) {
      float q = 0;
      for (int j = -r; j <= r; ++j) q += in[size_t(y) * W + x + j];
      tmp[size_t(y) * W + x] = q * k;
    }
  out = tmp;
  for (int y = 2; y < H - 2; ++y)
    for (int x = 0; x < W; ++x) {
      float q = 0;
      for (int j = -r; j <= r; ++j) q += tmp[size_t(y + j) * W + x];
      out[size_t(y) * W + x] = q * k;
    }
}
}  // namespace

extern "C" void lkrv2_dualgreen(const float* raw, int h, int w, float a, float b, float* rgb) {
  const int W = w + 2 * kPad, H = h + 2 * kPad;
  const size_t N = size_t(W) * H, P = size_t(h) * w;
  std::vector<float> v(N), eh(N, 0.0f), ev(N, 0.0f), t(N), G(N), Eh, Ev, lv;
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) v[size_t(y) * W + x] = raw[size_t(mirror(y - kPad, h)) * w + mirror(x - kPad, w)];
  for (int y = 2; y < H - 2; ++y)   // noise alone gives 2 s^2 + 6 s^2
    for (int x = 2; x < W - 2; ++x) {
      const size_t i = size_t(y) * W + x;
      eh[i] = sq(v[i - 1] - v[i + 1]) + sq(2 * v[i] - v[i - 2] - v[i + 2]);
      ev[i] = sq(v[i - W] - v[i + W]) + sq(2 * v[i] - v[i - 2 * W] - v[i + 2 * W]);
    }
  box(eh, W, H, 1, t, Eh);
  box(ev, W, H, 1, t, Ev);
  box(v, W, H, 2, t, lv);
  auto var = [&](size_t i) { return a * std::max(lv[i], 0.0f) + b; };
  auto green = [](int y, int x) { return ((x + y) & 1) != 0; };
  for (int y = 2; y < H - 2; ++y)
    for (int x = 2; x < W - 2; ++x) {
      const size_t i = size_t(y) * W + x;
      if (green(y, x)) { G[i] = v[i]; continue; }
      const float s2 = var(i), n = 8.0f * s2 + 1e-12f, o = kFloor + kSigmas * std::sqrt(s2);
      const float sh = std::max(Eh[i] - n, 0.0f), sv = std::max(Ev[i] - n, 0.0f);
      auto along = [&](int d, float sig) {
        const float m = 0.5f * (v[i - d] + v[i + d]);
        const float low = 0.25f * (v[i - 2 * d] + 2 * v[i] + v[i + 2 * d]);
        const float gain = std::clamp(std::max(m + o, o) / std::max(low + o, 0.25f * o), 1.0f / kMaxGain, kMaxGain);
        return m + gain * (v[i] - low) * (sig / (sig + kShrink * n));
      };
      const float wh = sq(sv + n), wv = sq(sh + n);
      G[i] = (wh * along(1, sh) + wv * along(W, sv)) / (wh + wv);
    }
  for (int y = kPad; y < H - kPad; ++y)
    for (int x = kPad; x < W - kPad; ++x) {
      const size_t i = size_t(y) * W + x, at = size_t(y - kPad) * w + (x - kPad);
      const float g = G[i], s2 = var(i), o = kFloor + kSigmas * std::sqrt(s2);
      // colour from a pair / cross of same-colour sites: ratio of means on the green plane
      auto ratio = [&](float c, float gg) { return std::max(g + o, 0.0f) * std::max(c + o, 0.0f) / std::max(gg + o, 0.25f * o) - o; };
      float r, bl;
      if (green(y, x)) {
        const float hh = ratio(0.5f * (v[i - 1] + v[i + 1]), 0.5f * (G[i - 1] + G[i + 1]));
        const float vv = ratio(0.5f * (v[i - W] + v[i + W]), 0.5f * (G[i - W] + G[i + W]));
        const bool red_row = (y & 1) == 0;
        r = red_row ? hh : vv;
        bl = red_row ? vv : hh;
      } else {   // the diagonal whose C - G changes less counts more
        auto cd = [&](size_t j) { return v[j] - G[j]; };
        const size_t nw = i - W - 1, se = i + W + 1, ne = i - W + 1, sw = i + W - 1;
        const float d1 = sq(cd(nw) - cd(se)) + 4 * s2 + 1e-12f, d2 = sq(cd(ne) - cd(sw)) + 4 * s2 + 1e-12f;
        const float k1 = 0.5f * d2 / (d1 + d2), k2 = 0.5f * d1 / (d1 + d2);
        const float oth = ratio(k1 * (v[nw] + v[se]) + k2 * (v[ne] + v[sw]), k1 * (G[nw] + G[se]) + k2 * (G[ne] + G[sw]));
        const bool red = (y & 1) == 0;
        r = red ? v[i] : oth;
        bl = red ? oth : v[i];
      }
      rgb[at] = r; rgb[P + at] = g; rgb[2 * P + at] = bl;
    }
}

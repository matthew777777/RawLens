// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lkrv2 {
namespace fin {
// Exposure brackets: the same floor next to an HDR edge, then a 1 px glow over the edge itself.
void BracketEdges(FinishState& f) {
  const SolveParams& prm = *f.a.prm;
  const std::vector<float>& z = *f.z;
  std::vector<float>* x_out = f.x;
  const int H = f.H, W = f.W;
  if (std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; }) &&
      !(std::getenv("LKRL_HDR_DERING") && std::getenv("LKRL_HDR_DERING")[0] == '0')) {
    float emin = 1.0f;
    for (float v : prm.exposure) emin = std::min(emin, std::max(v, 1e-3f));
    const float edge = 4.0f * prm.clip * emin;   // prm.clip = the shortest frame's clip in reference units
    const size_t HW = size_t(H) * W;
    float* xo = x_out->data();
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        const size_t q = size_t(Y) * W + X;
        float zmax = 0.0f;
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx) {
            const size_t r = size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1);
            zmax = std::max({zmax, z[r], z[HW + r], z[2 * HW + r]});
          }
        if (zmax <= edge) continue;
        for (int c = 0; c < 3; ++c) {
          float lo = z[c * HW + q];
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
              lo = std::min(lo, z[c * HW + size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1)]);
          xo[c * HW + q] = std::max(xo[c * HW + q], std::max(lo, 0.0f));
        }
      }
    // Anti-alias the HDR edge itself: the Bayer sites straddling a ~25x lamp outline resolve it only on the 2 px
    // CFA grid, with false colour (stair-step teeth, green / yellow fringe; Hdr.zip 2026-12-06). Pixels whose
    // 3 x 3 spans > 4x in luma next to such a level get the 3 x 3 binomial mean of all channels, in LOG space: a
    // linear mean of 1.8 and 0.16 (x clip) is still blown white at any normal exposure, the log mean (~0.5) is the
    // grey in-between pixel an anti-aliased outline needs.
    // Default (user pick 2026-12-06, from full 1 / 2 px DNGs of Hdr.zip): a 1 px glow, a log-space Gaussian of sigma
    // 1 blended in by a soft mask of the edge pixels. LKRL_HDR_GLOW=<sigma> overrides; 0 = the plain 3 x 3 below.
    static const float glow = std::getenv("LKRL_HDR_GLOW") ? float(std::atof(std::getenv("LKRL_HDR_GLOW"))) : 1.0f;
    if (glow > 0.0f) {
      const int R = std::max(1, int(std::ceil(3.0f * glow)));
      std::vector<float> k(size_t(2 * R + 1));
      float ks = 0.0f;
      for (int d = -R; d <= R; ++d) ks += k[size_t(d + R)] = std::exp(-0.5f * d * d / (glow * glow));
      for (float& v : k) v /= ks;
      auto blur = [&](std::vector<float>& p) {   // separable, clamped, in place on one H x W plane
        std::vector<float> t(HW);
        for (int Y = 0; Y < H; ++Y)
          for (int X = 0; X < W; ++X) {
            float a = 0.0f;
            for (int d = -R; d <= R; ++d) a += k[size_t(d + R)] * p[size_t(Y) * W + std::clamp(X + d, 0, W - 1)];
            t[size_t(Y) * W + X] = a;
          }
        for (int Y = 0; Y < H; ++Y)
          for (int X = 0; X < W; ++X) {
            float a = 0.0f;
            for (int d = -R; d <= R; ++d) a += k[size_t(d + R)] * t[size_t(std::clamp(Y + d, 0, H - 1)) * W + X];
            p[size_t(Y) * W + X] = a;
          }
      };
      std::vector<float> lu(HW), m(HW, 0.0f);
      for (size_t q = 0; q < HW; ++q) lu[q] = 0.25f * xo[q] + 0.5f * xo[HW + q] + 0.25f * xo[2 * HW + q];
      for (int Y = 0; Y < H; ++Y)
        for (int X = 0; X < W; ++X) {
          float lmin = 1e30f, lmax = 0.0f, hmax = 0.0f;
          for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
              const float l = lu[size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1)];
              hmax = std::max(hmax, l);
              if (std::abs(dy) <= 1 && std::abs(dx) <= 1) { lmin = std::min(lmin, l); lmax = std::max(lmax, l); }
            }
          if (hmax > edge && lmax > 4.0f * std::max(lmin, 1e-6f)) m[size_t(Y) * W + X] = 1.0f;
        }
      blur(m);
      for (float& v : m) v = std::min(1.0f, 2.0f * v);
      for (int c = 0; c < 3; ++c) {
        std::vector<float> lg(HW);
        for (size_t q = 0; q < HW; ++q) lg[q] = std::log(std::max(xo[c * HW + q], 1e-5f));
        std::vector<float> bl = lg;
        blur(bl);
        for (size_t q = 0; q < HW; ++q)
          if (m[q] > 0.0f) xo[c * HW + q] = std::exp(lg[q] + m[q] * (bl[q] - lg[q]));
      }
    }
    const std::vector<float> xs(xo, xo + 3 * HW);
    auto lum = [&](size_t r) { return 0.25f * xs[r] + 0.5f * xs[HW + r] + 0.25f * xs[2 * HW + r]; };
    for (int Y = 1; Y + 1 < H; ++Y)
      for (int X = 1; X + 1 < W; ++X) {
        const size_t q = size_t(Y) * W + X;
        float lmin = 1e30f, lmax = 0.0f;
        for (int dy = -1; dy <= 1; ++dy)
          for (int dx = -1; dx <= 1; ++dx) {
            const float l = lum(q + size_t(dy * W) + dx);   // dy * W: int, q >= W + 1
            lmin = std::min(lmin, l); lmax = std::max(lmax, l);
          }
        if (glow > 0.0f || lmax <= 4.0f * std::max(lmin, 1e-6f)) continue;
        float hmax = 0.0f;   // an HDR level within 2 px: the outline pixel itself sits at ~1x clip
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx)
            hmax = std::max(hmax, lum(size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1)));
        if (hmax <= edge) continue;
        for (int c = 0; c < 3; ++c) {
          float a = 0.0f;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
              a += float((2 - std::abs(dy)) * (2 - std::abs(dx))) * std::log(std::max(xs[c * HW + size_t(int(q) + dy * W + dx)], 1e-5f));
          xo[c * HW + q] = std::exp(a / 16.0f);
        }
      }
  }
}
}  // namespace fin
}  // namespace lkrv2

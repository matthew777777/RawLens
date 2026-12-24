// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lkrv2 {
namespace fin {
// HDR bracket (2026-12-06): the finish's Bayer-period notches (5 x 5 B3 demodulation, CPU and GPU twins) ring
// at a recovered lamp edge (~25x the reference clip): a 1 px black dotted outline round bulbs (Hdr.zip). Next to
// such an edge no channel goes below the darkest of the solved image's 3 x 3. Normal merges untouched.
// Normal merges (2026-12-06, synthetic dark bars on a bright wall, HDR off): the same notches ring at any very
// high-contrast edge (> 16:1 within 5 x 5): magenta / dark fringe. Same floor there. LKRL_DERING=0: off.
void Dering(FinishState& f) {
  const SolveParams& prm = *f.a.prm;
  const std::vector<float>& z = *f.z;
  std::vector<float>* x_out = f.x;
  const int H = f.H, W = f.W;
  const bool hdr_br = std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; });
  if (!hdr_br && !(std::getenv("LKRL_DERING") && std::getenv("LKRL_DERING")[0] == '0')) {
    const size_t HW = size_t(H) * W;
    float* xo = x_out->data();
    std::vector<float> zl(HW);
    for (size_t q = 0; q < HW; ++q) zl[q] = std::min({z[q], z[HW + q], z[2 * HW + q]});
    std::vector<float> cx(size_t(W) + 4), cn(size_t(W) + 4), hot(size_t(W), 0.0f);
    for (int Y = 0; Y < H; ++Y) {
      // 5 x 5 max of green / min of all: columns first, then along the row, borders repeated
      std::fill(cx.begin(), cx.end(), 0.0f); std::fill(cn.begin(), cn.end(), 1e30f);
      for (int dy = -2; dy <= 2; ++dy) {
        const size_t r = size_t(std::clamp(Y + dy, 0, H - 1)) * W;
        const float *g = &z[HW + r], *l = &zl[r];
        for (int X = 0; X < W; ++X) { cx[size_t(X) + 2] = std::max(cx[size_t(X) + 2], g[X]); cn[size_t(X) + 2] = std::min(cn[size_t(X) + 2], l[X]); }
      }
      for (int t = 0; t < 2; ++t) { cx[size_t(t)] = cx[2]; cn[size_t(t)] = cn[2]; cx[size_t(W) + 2 + t] = cx[size_t(W) + 1]; cn[size_t(W) + 2 + t] = cn[size_t(W) + 1]; }
      int any = 0;
      const float lim = 0.05f * prm.clip, eps = 1e-4f * prm.clip;
      const float *a = cx.data(), *b = cn.data();
      for (int X = 0; X < W; ++X) {
        const float mx = std::max(std::max(std::max(a[X], a[X + 1]), std::max(a[X + 2], a[X + 3])), a[X + 4]);
        const float mi = std::min(std::min(std::min(b[X], b[X + 1]), std::min(b[X + 2], b[X + 3])), b[X + 4]);
        const float f = mx < lim || mx <= 16.0f * std::max(mi, eps) ? 0.0f : 1.0f;
        hot[size_t(X)] = f; any += f != 0.0f;
      }
      if (!any) continue;
      for (int X = 0; X < W; ++X) {
        if (hot[size_t(X)] == 0.0f) continue;
        const size_t q = size_t(Y) * W + X;
        for (int c = 0; c < 3; ++c) {
          float lo = z[c * HW + q];
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
              lo = std::min(lo, z[c * HW + size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1)]);
          xo[c * HW + q] = std::max(xo[c * HW + q], std::max(lo, 0.0f));
        }
      }
    }
  }
}
}  // namespace fin
}  // namespace lkrv2

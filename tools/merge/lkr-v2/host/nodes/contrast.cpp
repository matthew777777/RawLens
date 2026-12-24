// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>
#include <cmath>

#include "../v2_log.h"

namespace lkrv2 {
// 2026-12-21 (user: Lite still looks crisper): x_c += g (L - G_sigma L), L = (R + 2G + B) / 4, sigma in output px.
// s0 > 0 first cuts the top band on every plane (G_s0): on real bursts v2 had 10-25 x Lite's power at 0.67-0.95 Nyquist (single-pixel
// grain, almost no image signal at 2x) and too little at 0.37-0.52.
// q, kn (2026-12-22): noise-aware form. V = local mean of the band's square, Vn = kn (a L + b) / frames kept there; w = 1 - Vn / V is the
// band's signal share: gain g w on detail, -q (1 - w) on what is only noise. kn 0 = the plain mask.
bool ContrastNode::Run(TileState& t) {
  float cr[5];
  std::copy(t.opt.contrast, t.opt.contrast + 5, cr);
  if (t.hdr && !t.cfg.contrast_set) { cr[0] = 0.5f; cr[1] = 1.0f; cr[3] = cr[4] = 0.0f; }   // brackets: the plain form (coverage mixes exposures)
  cr[0] *= t.prm->v2_gain[3];
  if (!(cr[0] > 0 || cr[3] > 0 || cr[2] > 0)) return true;
  std::vector<float>& out = *t.out;
  const int H = t.H, W = t.W;
  const size_t P = size_t(H) * W; float* zo = out.data();
  auto blur = [&](const float* in, float* out, float sg) {   // separable Gaussian, clamped edges
    const int R = std::max(1, int(3 * sg + 0.5f));
    std::vector<float> k(size_t(2 * R + 1)); float ks = 0;
    for (int d = -R; d <= R; ++d) ks += (k[size_t(d + R)] = std::exp(-0.5f * float(d * d) / (sg * sg)));
    for (float& v : k) v /= ks;
    std::vector<float> T(P);
    // whole rows per kernel tap (vectorised), same sums in the same order
    std::vector<float> pad(size_t(W + 2 * R));
    for (int y = 0; y < H; ++y) {
      const float* r = in + size_t(y) * W;
      std::fill_n(pad.begin(), R, r[0]); std::copy(r, r + W, pad.begin() + R); std::fill_n(pad.begin() + R + W, R, r[W - 1]);
      float* o = &T[size_t(y) * W];
      for (int d = 0; d <= 2 * R; ++d) { const float kt = k[size_t(d)]; const float* q = &pad[size_t(d)]; for (int x = 0; x < W; ++x) o[x] += kt * q[x]; }
    }
    std::fill_n(out, P, 0.0f);
    for (int y = 0; y < H; ++y) {
      float* o = out + size_t(y) * W;
      for (int d = -R; d <= R; ++d) { const float kt = k[size_t(d + R)]; const float* q = &T[size_t(std::clamp(y + d, 0, H - 1)) * W]; for (int x = 0; x < W; ++x) o[x] += kt * q[x]; }
    }
  };
  if (cr[2] > 0) for (int c = 0; c < 3; ++c) { std::vector<float> o(P); blur(zo + c * P, o.data(), cr[2]); std::copy(o.begin(), o.end(), zo + c * P); }
  if (cr[0] > 0 || cr[3] > 0) {
    std::vector<float> L(P), T(P);
    for (size_t i = 0; i < P; ++i) L[i] = 0.25f * zo[i] + 0.5f * zo[P + i] + 0.25f * zo[2 * P + i];
    // Black pepper in night shadows (2026-12-22, 194618): single pixels below all 8 neighbours are solver noise at 2x (one output pixel is
    // finer than a sensor pixel). Lifted to the lowest neighbour, by at most 4 sigma of one frame, so real deep dips stay.
    if (t.cfg.pepper && cr[4] > 0 && t.s == 2) {
      T = L;
      for (int y = 1; y < H - 1; ++y)
        for (int x = 1; x < W - 1; ++x) {
          const float* q = &T[size_t(y) * W + x];
          const float mn = std::min({q[-W - 1], q[-W], q[-W + 1], q[-1], q[1], q[W - 1], q[W], q[W + 1]});
          if (q[0] >= mn) continue;
          const float d = std::min(mn - q[0], 4.0f * std::sqrt(t.noise_a * std::max(mn, 0.0f) + t.noise_b));
          const size_t i = size_t(y) * W + x;
          L[i] += d; zo[i] += d; zo[P + i] += d; zo[2 * P + i] += d;
        }
    }
    blur(L.data(), T.data(), cr[1]);
    if (cr[4] > 0) {
      std::vector<float> cov(3 * P), V(P);
      t.ReadCoverage(cov.data());
      for (size_t i = 0; i < P; ++i) V[i] = (L[i] - T[i]) * (L[i] - T[i]);
      blur(V.data(), V.data(), 2.0f);
      std::vector<float> ks;
      for (size_t i = 0; i < P; ++i) {
        const float nv = (t.noise_a * std::max(T[i], 0.0f) + t.noise_b) / std::max(cov[P + i] * float(t.s * t.s), 0.25f);
        if (t.cfg.contrast_log) ks.push_back(V[i] / nv);
        const float w = std::max(1.0f - cr[4] * nv / std::max(V[i], 1e-20f), 0.0f), d = (cr[0] * w - cr[3] * (1.0f - w)) * (L[i] - T[i]);
        zo[i] += d; zo[P + i] += d; zo[2 * P + i] += d;
      }
      if (t.cfg.contrast_log) { std::sort(ks.begin(), ks.end()); V2LOG("CR band / noise: 5 %% %.3f 10 %% %.3f 25 %% %.3f 50 %% %.3f 90 %% %.3f, coverage %.2f of %d\n", ks[P / 20], ks[P / 10], ks[P / 4], ks[P / 2], ks[P * 9 / 10], cov[P + P / 2 + W / 2] * float(t.s * t.s), t.K); }
    } else
    for (size_t i = 0; i < P; ++i) { const float d = cr[0] * (L[i] - T[i]); zo[i] += d; zo[P + i] += d; zo[2 * P + i] += d; }
  }
  return true;
}
}  // namespace lkrv2

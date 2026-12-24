// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>
#include <cmath>

#include "../v2_log.h"

namespace lkrv2 {
// Ringing floor (2026-12-20, user: black outlines around bright unclipped specks, IMG_20260917_141353_404; the lens
// deblur then deepened them). The solve rings below the data next to a bright point; no channel may drop below the
// darkest same-colour reference sample in the 3 x 3 LR neighbourhood minus k sigma of that sample (measured noise,
// a = shot, b = read; 5 x 5 had real dark texture 2 px off and floored nothing). LKRV2_RINGFLOOR=k, 0 = off.
// 2026-12-22: only next to a speck. Detail finer than the reference's own grid (133623 panels) has real dark lines between its
// samples; flooring them channel by channel painted a coarse red / purple pattern (low-frequency chroma error 4.0 -> 0.5e-3
// without). A speck stands far above the local median on the bright side only: (max - median) / (median - min + 2 sd) over the
// channel's 5 x 5 samples, floor faded in from LKRV2_RINGPEAK = lo,hi (3,6).
void RingFloorNode::Floors(const TileState& t) {
  const float ringk = t.cfg.ring_k;
  const size_t n = size_t(t.h) * t.w;
  std::vector<float>& fl = floors_;
  fl.resize(3 * n);
  const float rna = t.noise_a, rnb = t.noise_b;
  std::vector<float> mr(size_t(t.w) * 4);
  for (int i = 0; i < t.h; ++i) {
    const bool inner = i > 0 && i + 1 < t.h && t.w > 2;
    if (inner) {   // RGGB away from the border: each channel's 3 x 3 samples are the centre, the row pair, the column pair, the
                   // diagonals or a union of them, by the pixel's place in the cell
      const float *r = t.bayer + size_t(i) * t.w, *u = r - t.w, *d = r + t.w;
      float *c0 = mr.data(), *lr2 = c0 + t.w, *ud = lr2 + t.w, *dg = ud + t.w;
      for (int j = 1; j + 1 < t.w; ++j) {
        c0[j] = r[j]; lr2[j] = std::min(r[j - 1], r[j + 1]); ud[j] = std::min(u[j], d[j]);
        dg[j] = std::min(std::min(u[j - 1], u[j + 1]), std::min(d[j - 1], d[j + 1]));
      }
      float* o[3] = {&fl[size_t(i) * t.w], &fl[n + size_t(i) * t.w], &fl[2 * n + size_t(i) * t.w]};
      for (int j = 1; j + 1 < t.w; ++j) {
        const float cross = std::min(lr2[j], ud[j]), gd = std::min(c0[j], dg[j]);
        const bool gs = ((i ^ j) & 1) != 0;   // a green site
        const float own = gs ? lr2[j] : c0[j], oth = gs ? ud[j] : dg[j];   // row's own colour (R on even rows), the other one
        o[i & 1 ? 2 : 0][j] = own; o[i & 1 ? 0 : 2][j] = oth; o[1][j] = gs ? gd : cross;
      }
      for (int ch = 0; ch < 3; ++ch) {
        float* __restrict q = o[ch];
        for (int j = 1; j + 1 < t.w; ++j) q[j] -= ringk * std::sqrt(std::max(rna * std::max(q[j], 0.0f) + rnb, 0.0f));
      }
    }
    for (int j = 0; j < t.w; j += inner && j == 0 ? t.w - 1 : 1) {
      float mn[3] = {1e30f, 1e30f, 1e30f};
      for (int r = 1; r <= 2; ++r) {   // 3 x 3; 5 x 5 only for a channel with no sample in 3 x 3 (never on Bayer)
        for (int di = -r; di <= r; ++di)
          for (int dj = -r; dj <= r; ++dj) {
            const int ii = std::clamp(i + di, 0, t.h - 1), jj = std::clamp(j + dj, 0, t.w - 1);
            const int ch = BayerChannel(ii, jj);
            mn[ch] = std::min(mn[ch], t.bayer[size_t(ii) * t.w + jj]);
          }
        if (mn[0] < 1e29f && mn[1] < 1e29f && mn[2] < 1e29f) break;
      }
      for (int ch = 0; ch < 3; ++ch) {
        const float m = mn[ch] > 1e29f ? 0.0f : mn[ch];
        const float sd = std::sqrt(std::max(t.noise_a * std::max(m, 0.0f) + t.noise_b, 0.0f));
        fl[ch * n + size_t(i) * t.w + j] = m - ringk * sd;
      }
    }
  }
}

bool RingFloorNode::Run(TileState& t) {
  std::vector<float>& out = *t.out;
  const int s2 = t.s, H = t.H, W = t.W;
  const size_t HWp = size_t(H) * W, n = size_t(t.h) * t.w;
  const std::vector<float>& fl = floors_;
  const float plo = t.cfg.ring_lo, phi = t.cfg.ring_hi;
  std::vector<float> pk(3 * n, -1.0f);   // speck strength, computed only where the floor would act
  auto speck = [&](int ch, int i, int j) {
    float& c = pk[ch * n + size_t(i) * t.w + j];
    if (c >= 0.0f) return c;
    float v[25];
    int m = 0;
    for (int di = -2; di <= 2; ++di)
      for (int dj = -2; dj <= 2; ++dj) {
        const int ii = i + di, jj = j + dj;
        if (ii >= 0 && jj >= 0 && ii < t.h && jj < t.w && BayerChannel(ii, jj) == ch) v[m++] = t.bayer[size_t(ii) * t.w + jj];
      }
    if (m < 3) return c = 1.0f;
    std::sort(v, v + m);
    const float med = v[m / 2], sd = std::sqrt(std::max(t.noise_a * std::max(med, 0.0f) + t.noise_b, 0.0f));
    return c = std::clamp(((v[m - 1] - med) / (med - v[0] + 2.0f * sd + 1e-9f) - plo) / std::max(phi - plo, 1e-3f), 0.0f, 1.0f);
  };
  float* zo = out.data();
  size_t lifted = 0;
  for (int ch = 0; ch < 3; ++ch)
    for (int Y = 0; Y < H; ++Y) {
      if (s2 == 1) {   // most rows: nothing below the floor
        const float *zr = zo + ch * HWp + size_t(Y) * W, *fr = &fl[ch * n + size_t(Y) * t.w];
        int below = 0;
        for (int X = 0; X < W; ++X) below += zr[X] < fr[X];
        if (!below) continue;
      }
      for (int X = 0; X < W; ++X) {
        const float f = fl[ch * n + size_t(std::min(Y / s2, t.h - 1)) * t.w + std::min(X / s2, t.w - 1)];
        float& v = zo[ch * HWp + size_t(Y) * W + X];
        if (v < f)
          if (const float share = speck(ch, std::min(Y / s2, t.h - 1), std::min(X / s2, t.w - 1)); share > 0.0f) { v += share * (f - v); ++lifted; }
      }
    }
  if (t.cfg.clip_log) V2LOG("ring floor: lifted %zu values\n", lifted);
  return true;
}
}  // namespace lkrv2

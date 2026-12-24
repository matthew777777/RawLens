// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Where does the reference frame show a pattern as fine as its own pixels (2026-12-22)? A perforated panel (133623) has 6-45 x more energy in
// its finest band than in the next one; ordinary objects have less than 3.4 x (99 % of the moving blocks of 11 bursts). A 1x image cannot
// describe such a pattern between its own samples, so every sharp, still, well aligned frame misses the solve by more than the noise and the
// consistency weights (v2q_cons.comp) threw them out: the holes were blurred away. There, and only there, they get a contrast tolerance.
//   L = (R + 2 G + B) / 4 of the reference's demosaic, bands d1 = L - B1, d2 = B1 - B2 (a trous, [1 4 6 4 1] / 16), E = local mean of d^2 above
//   its noise n (a L + b); map = clamp((E1 / E2 - lo) / (hi - lo), 0, 1).
#pragma once
#include <algorithm>
#include <vector>
#include "v2_topcut.h"

namespace lkrv2 {
constexpr float kFineN1 = 0.54f, kFineN2 = 0.027f;   // 1.5 x the bands' share of white noise (demosaiced luma)
constexpr float kFineArea = 256.0f;   // smallest pattern (sum of the map, px) worth the slower shader: about 16 x 16 px
// rgb: planar, h x w. Returns true when the tile holds such a pattern; only then map is written.
// The wide window (lone specks in grass and water are no pattern) runs on 2 x 2 means: steps 1, 2 there = steps 1, 2, 4 on full size.
inline bool FineMap(const float* rgb, int h, int w, float a, float b, float lo, float hi, float* map, double* area = nullptr) {
  if (area) *area = 0;
  if (h < 32 || w < 32) return false;
  const size_t P = size_t(h) * w;
  static const float k5[3] = {6.0f / 16, 4.0f / 16, 1.0f / 16};
  const int hh = h / 2, hw = w / 2;
  const size_t Q = size_t(hh) * hw;
  thread_local std::vector<float> l, b1, b2, t, e1, e2, nn;
  for (auto* x : {&l, &b1, &b2}) if (x->size() < P) x->resize(P);
  for (auto* x : {&e1, &e2, &nn}) if (x->size() < Q) x->resize(Q);
  if (t.size() < size_t(17) * w) t.resize(size_t(17) * w);
  for (size_t i = 0; i < P; ++i) l[i] = 0.25f * rgb[i] + 0.5f * rgb[P + i] + 0.25f * rgb[2 * P + i];
  TopCutSep(l.data(), b1.data(), t.data(), h, w, k5, 2, 1);
  TopCutSep(b1.data(), b2.data(), t.data(), h, w, k5, 2, 2);
  for (int y = 0; y < hh; ++y) {
    const size_t r0 = size_t(2 * y) * w, r1 = r0 + w, d = size_t(y) * hw;
    const float *l0 = &l[r0], *l1 = &l[r1], *p0 = &b1[r0], *p1 = &b1[r1], *q0 = &b2[r0], *q1 = &b2[r1];
    auto sq = [](float v) { return v * v; };
    for (int x = 0; x < hw; ++x) {
      const int u = 2 * x, v = u + 1;
      const float n = a * std::max(0.25f * (q0[u] + q0[v] + q1[u] + q1[v]), 0.0f) + b;
      e1[d + x] = 0.25f * (sq(l0[u] - p0[u]) + sq(l0[v] - p0[v]) + sq(l1[u] - p1[u]) + sq(l1[v] - p1[v])) - kFineN1 * n;
      e2[d + x] = 0.25f * (sq(p0[u] - q0[u]) + sq(p0[v] - q0[v]) + sq(p1[u] - q1[u]) + sq(p1[v] - q1[v])) - kFineN2 * n;
      nn[d + x] = n;
    }
  }
  for (auto* q : {&e1, &e2}) for (int st : {1, 2}) TopCutSep(q->data(), q->data(), t.data(), hh, hw, k5, 2, st);
  double sum = 0;
  for (size_t i = 0; i < Q; ++i) {
    const float r = std::max(e1[i] - nn[i], 0.0f) / std::max(e2[i], 0.05f * nn[i] + 1e-12f);   // the fine band has to stand a full sigma^2 above the noise
    e1[i] = std::clamp((r - lo) / (hi - lo), 0.0f, 1.0f);
    sum += e1[i];
  }
  if (area) *area = 4 * sum;
  if (4 * sum < kFineArea) return false;
  for (int y = 0; y < h; ++y) {
    const float* s = &e1[size_t(std::min(y / 2, hh - 1)) * hw];
    for (int x = 0; x < w; ++x) map[size_t(y) * w + x] = s[std::min(x / 2, hw - 1)];
  }
  return true;
}
}  // namespace lkrv2

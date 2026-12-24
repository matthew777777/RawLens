// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The part of a 2x image that no burst pins down (2026-12-22). Even and odd frames of static scenes merged apart agree on only 13-29 % of
// the energy at the raw pixels' checker frequency (period 4 px in x and y), and on 16 truth scenes everything above 0.7 of the 2x
// Nyquist is noise and aliasing in v2 and Lite alike (kept 0.2, false 1.4). Two fixed filters take it out before the contrast step:
//   low-pass  1 - (1 - P)^4, P = [1 2 1] x [1 2 1] / 16: flat for the image, 0 at the top
//   notch     1 - B, B = b x b, b = [1 0 -4 0 6 0 -4 0 1] / 16: gain 1 at period 4 in both directions, 0 for lines, combs and flat areas
// With v2_shrink.h and the contrast step after it: truth 47.17 -> 47.56 dB (Lite 47.33), checker on rock / panel 4.7 / 5.1 -> 1.2 / 1.0 (Lite 2.5 / 2.4).
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace lkrv2 {
inline int TopCutReflect(int i, int n) { i = i < 0 ? -i : i; return i >= n ? 2 * n - 2 - i : i; }
// out = in filtered with the symmetric kernel k[0..r] (r = 1 or 2, k[t] on both sides) in x and y; out may be in. One pass over the rows:
// tmp holds only the last 2 r step + 1 rows filtered in x (it needs min(H, 2 r step + 1) W values), so everything stays in the cache.
inline void TopCutSep(const float* in, float* out, float* tmp, int H, int W, const float* k, int r, int step) {
  const int R = r * step, N = std::min(H, 2 * R + 1);
  thread_local std::vector<float> pad;
  if (pad.size() < size_t(W + 2 * R)) pad.resize(size_t(W + 2 * R));
  float* p = pad.data() + R;
  const float k0 = k[0], k1 = k[1], k2 = r > 1 ? k[2] : 0.0f;
  auto row = [&](int y) { return tmp + size_t(TopCutReflect(y, H) % N) * W; };
  int have = 0;
  for (int y = 0; y < H; ++y) {
    for (; have < H && have <= y + R; ++have) {
      const float* q = in + size_t(have) * W;
      std::copy(q, q + W, p);
      for (int t = 1; t <= R; ++t) { p[-t] = q[TopCutReflect(-t, W)]; p[W - 1 + t] = q[TopCutReflect(W - 1 + t, W)]; }
      float* __restrict o = tmp + size_t(have % N) * W;
      const float *a1 = p - step, *b1 = p + step, *a2 = p - R, *b2 = p + R;
      if (r > 1) for (int x = 0; x < W; ++x) o[x] = k0 * p[x] + k1 * (a1[x] + b1[x]) + k2 * (a2[x] + b2[x]);
      else for (int x = 0; x < W; ++x) o[x] = k0 * p[x] + k1 * (a1[x] + b1[x]);
    }
    float* __restrict o = out + size_t(y) * W;
    const float *c = row(y), *a1 = row(y - step), *b1 = row(y + step), *a2 = row(y - R), *b2 = row(y + R);
    if (r > 1) for (int x = 0; x < W; ++x) o[x] = k0 * c[x] + k1 * (a1[x] + b1[x]) + k2 * (a2[x] + b2[x]);
    else for (int x = 0; x < W; ++x) o[x] = k0 * c[x] + k1 * (a1[x] + b1[x]);
  }
}
inline void TopCut(float* z, int H, int W, int planes) {   // planar, in place
  if (H < 16 || W < 16) return;
  const size_t P = size_t(H) * W;
  static const float kl[2] = {0.5f, 0.25f}, kb[3] = {6.0f / 16, -4.0f / 16, 1.0f / 16};
  std::vector<float> r(P), t(P), u(P);
  for (int c = 0; c < planes; ++c) {
    float* v = z + size_t(c) * P;
    std::copy(v, v + P, r.begin());
    for (int n = 0; n < 4; ++n) { TopCutSep(r.data(), u.data(), t.data(), H, W, kl, 1, 1); for (size_t i = 0; i < P; ++i) r[i] -= u[i]; }
    for (size_t i = 0; i < P; ++i) v[i] -= r[i];
    TopCutSep(v, u.data(), t.data(), H, W, kb, 2, 2);
    for (size_t i = 0; i < P; ++i) v[i] -= u[i];
  }
}
// 1x: the pixel checker (period 2 in x and y) alone, B = h x h, h = [1 -4 6 -4 1] / 16. Truth 48.01 -> 48.12 dB (Lite 47.65).
inline void TopCut1x(float* z, int H, int W, int planes) {
  if (H < 16 || W < 16) return;
  const size_t P = size_t(H) * W;
  static const float kh[3] = {6.0f / 16, -4.0f / 16, 1.0f / 16};
  std::vector<float> t(P), u(P);
  for (int c = 0; c < planes; ++c) {
    float* v = z + size_t(c) * P;
    TopCutSep(v, u.data(), t.data(), H, W, kh, 2, 1);
    for (size_t i = 0; i < P; ++i) v[i] -= u[i];
  }
}
}  // namespace lkrv2

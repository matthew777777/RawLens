// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Noise removal without a network (2026-12-22): the merged image is split into kLv detail sizes (a trous, [1 4 6 4 1] / 16), as luma
// (R + 2 G + B) / 4 and colour R - G, B - G. In each size the local power E is compared with the noise power that must be there:
//   Vn = n_i^2 (a L + b) / frames kept,   factor = max(1 - k Vn / E, 0)
// 2026-12-22 late (user: smeared): weak texture kept only .2-.45 at night (halves of a burst). So the signal power is the larger of this
// size's own excess and up x the excess of the next size up (far less noise there; texture shows in both), only the two finest sizes are
// cleaned in luma, and a share of the luma grain always stays (floor, floor2: the second size
// holds twice the texture per noise, so most of it stays; weak night texture .46 -> .56, Lite .58 with more noise).
// (a, b) = our own noise fit, frames kept = the merge's coverage, n_i = how much of the noise the solve leaves in size i (measured on
// flat areas of s902 night / weak light, share of one frame's sigma / sqrt(frames)). Detail above the noise passes, flat ground is
// cleaned, a day shot is barely touched; the strength needs no scene switch. s902 with the true noise (prototype): 47.40 -> 48.16 dB, no scene worse.
#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>
#include "v2_topcut.h"

namespace lkrv2 {
struct ShrinkCfg { float kl = 1.2f, kc = 1.5f, floor = 0.25f, up = 3.0f, floor2 = 0.75f; int lv = 2; const float *nl = nullptr, *nc = nullptr; };
// z: planar R, G, B in place. frames[i] = frames kept at pixel i.
inline void Shrink(float* z, const float* frames, int H, int W, float a, float b, const ShrinkCfg& c) {
  if (H < 48 || W < 48) return;
  const size_t P = size_t(H) * W;
  static const float k5[3] = {6.0f / 16, 4.0f / 16, 1.0f / 16};
  const int hh = (H + 1) / 2, hw = (W + 1) / 2;
  const size_t Q = size_t(hh) * hw;   // powers and strengths are smooth: worked out on 2 x 2 means, bilinear on the way back
  thread_local std::vector<float> nv, e, eu, up, lo, v, lo2, v2, t, cr, band;   // kept per worker: fresh pages cost more than the sums
  for (auto* x : {&nv, &e, &eu, &up}) if (x->size() < Q) x->resize(Q);
  for (auto* x : {&lo, &v, &lo2, &v2}) if (x->size() < P) x->resize(P);
  if (cr.size() < Q) cr.resize(Q);
  if (band.size() < P) band.resize(P);
  if (t.size() < size_t(33) * W) t.resize(size_t(33) * W);   // TopCutSep: steps up to 8
  std::vector<float> row(size_t(hw) + 2), wr(size_t(W) + 2), wc(size_t(W) + 2);
  for (size_t i = 0; i < P; ++i) {   // in place: z holds luma, R - G, B - G until the end
    const float R = z[i], G = z[P + i], B = z[2 * P + i];
    z[i] = 0.25f * R + 0.5f * G + 0.25f * B; z[P + i] = R - G; z[2 * P + i] = B - G;
  }
  auto half = [&](const float* in, float* o, bool sq) {
    for (int y = 0; y < hh; ++y) {
      const float *r0 = in + size_t(2 * y) * W, *r1 = in + size_t(std::min(2 * y + 1, H - 1)) * W;
      float* d = o + size_t(y) * hw;
      const int n = W / 2;
      if (sq) for (int x = 0; x < n; ++x) d[x] = 0.25f * (r0[2 * x] * r0[2 * x] + r0[2 * x + 1] * r0[2 * x + 1] + r1[2 * x] * r1[2 * x] + r1[2 * x + 1] * r1[2 * x + 1]);
      else for (int x = 0; x < n; ++x) d[x] = 0.25f * (r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1]);
      if (n < hw) d[n] = sq ? 0.5f * (r0[W - 1] * r0[W - 1] + r1[W - 1] * r1[W - 1]) : 0.5f * (r0[W - 1] + r1[W - 1]);
    }
  };
  auto full = [&](const float* q, int y, float* o) {   // row y of a half-size plane, bilinear
    const int y0 = y / 2, y1 = std::clamp(y & 1 ? y0 + 1 : y0 - 1, 0, hh - 1);
    const float *a0 = q + size_t(y0) * hw, *a1 = q + size_t(y1) * hw;
    for (int x = 0; x < hw; ++x) row[size_t(x) + 1] = 0.75f * a0[x] + 0.25f * a1[x];
    row[0] = row[1]; row[size_t(hw) + 1] = row[size_t(hw)];
    const float* r = row.data() + 1;
    for (int x = 0; x < hw; ++x) { o[2 * x] = 0.75f * r[x] + 0.25f * r[x - 1]; o[2 * x + 1] = 0.75f * r[x] + 0.25f * r[x + 1]; }
  };
  half(z, nv.data(), false);
  half(frames, e.data(), false);
  TopCutSep(nv.data(), nv.data(), t.data(), hh, hw, k5, 2, 1);
  for (size_t i = 0; i < Q; ++i) nv[i] = (a * std::max(nv[i], 0.0f) + b) / std::max(e[i], 1.0f);
  {
    float* o = z;
    TopCutSep(o, lo.data(), t.data(), H, W, k5, 2, 1);
    for (size_t i = 0; i < P; ++i) v[i] = o[i] - lo[i];
    const int L = c.lv;
    for (int l = 0; l < L; ++l) {
      if (l && c.up > 0) e.swap(eu);   // worked out for the size below
      else { half(v.data(), e.data(), true); TopCutSep(e.data(), e.data(), t.data(), hh, hw, k5, 2, l > 1 ? 2 : 1); }
      if (l + 1 < L || c.up > 0) {   // the next size up, used again as the next round's own size
        TopCutSep(lo.data(), lo2.data(), t.data(), H, W, k5, 2, 2 << l);
        for (size_t i = 0; i < P; ++i) v2[i] = lo[i] - lo2[i];
      }
      if (c.up > 0) { half(v2.data(), eu.data(), true); TopCutSep(eu.data(), eu.data(), t.data(), hh, hw, k5, 2, l > 0 ? 2 : 1); }   // it holds far less noise: texture seen there vouches for this size
      const float n = c.nl[l], f = c.kl * n * n, fl = l ? c.floor2 : c.floor;   // some luma grain stays: ground cleaned to nothing looks like plastic, and lone specks stand out on it
      if (c.up > 0) {
        const float n1 = c.nl[l + 1], f1 = c.kl * n1 * n1;
        for (size_t i = 0; i < Q; ++i) {
          const float s = std::max(e[i] - f * nv[i], c.up * (eu[i] - f1 * nv[i]));
          up[i] = std::max(s / std::max(s + n * n * nv[i], 1e-20f), fl);
        }
      } else
        for (size_t i = 0; i < Q; ++i) up[i] = std::max(1.0f - f * nv[i] / std::max(e[i], 1e-20f), fl);
      for (int y = 0; y < H; ++y) {
        full(up.data(), y, wr.data());
        const size_t i0 = size_t(y) * W;
        float* __restrict oy = o + i0;
        const float *vy = &v[i0], *w = wr.data();
        if (l) for (int x = 0; x < W; ++x) oy[x] += vy[x] * w[x];
        else for (int x = 0; x < W; ++x) oy[x] = vy[x] * w[x];
      }
      if (l + 1 < L) { lo.swap(lo2); v.swap(v2); }
    }
    for (size_t i = 0; i < P; ++i) o[i] += lo[i];
  }
  // Colour: the finest size on full resolution, the coarser ones (blotches; one size more than luma) on 2 x 2 means of the smoothed plane.
  // kHalf = noise power the means keep of each size (1.00 of the smoothing before it), so the limits stay the measured ones.
  static const float kHalf[5] = {1.0f, 0.717f, 0.929f, 0.982f, 0.982f};   // last: only read with 3 luma sizes; not measured, repeated
  for (int p = 1; p < 3; ++p) {
    float* o = z + size_t(p) * P;
    TopCutSep(o, lo.data(), t.data(), H, W, k5, 2, 1);
    for (size_t i = 0; i < P; ++i) o[i] -= lo[i];
    half(o, e.data(), true); TopCutSep(e.data(), e.data(), t.data(), hh, hw, k5, 2, 2);
    half(lo.data(), v.data(), false);   // from here on v, lo2, v2 hold hh x hw values
    std::fill_n(cr.data(), Q, 0.0f);
    const int L = c.lv + 1;
    for (int l = 0; l < L; ++l) {   // e = power of size l, eu = of size l + 1 (v2 = that band itself)
      if (l + 1 < L || c.up > 0) {
        TopCutSep(v.data(), lo2.data(), t.data(), hh, hw, k5, 2, 1 << l);
        for (size_t i = 0; i < Q; ++i) { v[i] -= lo2[i]; eu[i] = v[i] * v[i]; }
        v.swap(v2); v.swap(lo2);
        TopCutSep(eu.data(), eu.data(), t.data(), hh, hw, k5, 2, 2);
      }
      const float n2 = c.nc[l] * c.nc[l] * kHalf[l], f = c.kc * n2, f1 = c.kc * c.nc[l + 1] * c.nc[l + 1] * kHalf[l + 1];
      auto keep = [&](size_t i) {
        if (!(c.up > 0)) return std::max(1.0f - f * nv[i] / std::max(e[i], 1e-20f), 0.0f);
        const float s = std::max(e[i] - f * nv[i], c.up * (eu[i] - f1 * nv[i]));
        return std::max(s / std::max(s + n2 * nv[i], 1e-20f), 0.0f);
      };
      if (l == 0) for (size_t i = 0; i < Q; ++i) up[i] = keep(i);
      else for (size_t i = 0; i < Q; ++i) cr[i] -= band[i] * (1.0f - keep(i));
      e.swap(eu); band.swap(v2);
    }
    for (int y = 0; y < H; ++y) {
      full(up.data(), y, wr.data()); full(cr.data(), y, wc.data());
      float* __restrict oy = o + size_t(y) * W;
      const float *ly = &lo[size_t(y) * W], *w = wr.data(), *q = wc.data();
      for (int x = 0; x < W; ++x) oy[x] = oy[x] * w[x] + ly[x] + q[x];
    }
  }
  for (size_t i = 0; i < P; ++i) {
    const float rg = z[P + i], bg = z[2 * P + i], g = z[i] - 0.25f * (rg + bg);
    z[i] = g + rg; z[P + i] = g; z[2 * P + i] = g + bg;
  }
}
}  // namespace lkrv2

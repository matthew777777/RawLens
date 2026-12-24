// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace lkrv2 {
namespace fin {
namespace {
// Lost-frame colour cleanup for the learned path (2026-12-08). Where motion rejection left few frames
// (walkers' hair and faces in 33TJ), the noise is up to sqrt(K) x the merge's and the UNet, told one noise
// level per tile, removes the fine colour noise but leaves 8-12 px red / blue blotches. The DCT path had a
// lost-frame chroma pass; the UNet path had none. Here: chroma (R - Y, B - Y) refitted on luma by a guided
// filter (box radius 8 s, double sums), blended in by w = 1 - 1 / ns^2 (ns = the solve's per-pixel noise
// scale = sqrt(0.8 / kept fraction), >= 1): the share of the noise variance that the lost frames added.
// Fully merged areas (ns 1) are unchanged; luma is never changed. LKRL_LOSTC=0 off.
// Streaming (2 r + 1)^2 box mean of Q interleaved planes with clamped edges: push rows top to bottom, pull each output row as
// soon as its last input row is in. Holds 2 r + 2 rows instead of whole planes.
#ifndef LOSTC_REAL
#define LOSTC_REAL float   // sums over 17 or 33 px
#endif
using Real = LOSTC_REAL;
template <int Q, class Real>
struct RowBox {
  int H, W, r, in = 0, out = 0;
  Real inv;
  std::vector<Real> ring, acc;
  RowBox(int h, int w, int rad) : H(h), W(w), r(rad), inv(Real(1.0) / (2 * rad + 1)), ring(size_t(2 * rad + 2) * w * Q), acc(size_t(w) * Q, Real(0)) {}
  const Real* row(int y) const { return &ring[size_t(y % (2 * r + 2)) * W * Q]; }
  void push(const Real* v) {
    Real* t = &ring[size_t(in % (2 * r + 2)) * W * Q];
    Real a[Q] = {};
    for (int k = -r; k <= r; ++k) for (int q = 0; q < Q; ++q) a[q] += v[std::clamp(k, 0, W - 1) * Q + q];
    for (int x = 0; x < W; ++x) {
      const Real* hi = v + std::min(x + r + 1, W - 1) * Q;
      const Real* lo = v + std::max(x - r, 0) * Q;
      for (int q = 0; q < Q; ++q) { t[x * Q + q] = a[q] * inv; a[q] += hi[q] - lo[q]; }
    }
    ++in;
  }
  bool ready() const { return out < H && in > std::min(out + r, H - 1); }
  void pull(Real* o) {
    const int n = W * Q;
    if (out == 0) {
      for (int k = -r; k <= r; ++k) { const Real* t = row(std::clamp(k, 0, H - 1)); for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x]; }
    } else {
      const Real* t = row(std::min(out + r, H - 1));
      const Real* b = row(std::max(out - 1 - r, 0));
      for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x] - b[x];
    }
    for (int x = 0; x < n; ++x) o[x] = acc[size_t(x)] * inv;
    ++out;
  }
};

// 2026-12-16: one streaming pass over rows (was ~25 whole planes of doubles, 80 MB and ~245 ms per 640 px tile on lapis).
// Same arithmetic in the same order, bit-identical output. 2026-12-23: single precision (LOSTC_REAL) after the variance.
void LostFrameChroma(std::vector<float>& z, const std::vector<float>& ns, int H, int W, int s, float na, float nb, int K) {
  const size_t n = size_t(H) * W;
  if (z.size() != 3 * n || ns.size() != n) return;
  if (std::getenv("LKRL_LOSTC_LOG")) {
    std::vector<float> v(ns); std::sort(v.begin(), v.end());
    std::fprintf(stderr, "lostc ns p50 %.2f p90 %.2f p99 %.2f max %.2f\n", v[n / 2], v[n * 9 / 10], v[n * 99 / 100], v.back());
  }
  static const Real kc = std::getenv("LKRL_LOSTC_K") ? std::atof(std::getenv("LKRL_LOSTC_K")) : Real(1.0);
  static const Real kg = std::getenv("LKRL_LOSTC_G") ? std::atof(std::getenv("LKRL_LOSTC_G")) : Real(1.0);
  const int r = 8 * std::max(s, 1);
  float* R = z.data(); float* G = R + n; float* B = G + n;
  auto yuv = [&](size_t i, Real& Y, Real& U, Real& V) { Y = Real(0.25) * R[i] + Real(0.5) * G[i] + Real(0.25) * B[i]; U = R[i] - Y; V = B[i] - Y; };
  RowBox<6, double> b1(H, W, r);   // Y U V YY UY VY
  RowBox<4, Real> b2(H, W, r);   // aU bU aV bV: local linear model colour = a Y + b
  RowBox<2, Real> b3(H, W, r);   // squared residuals of that model
  const int hold = 2 * r + 2;   // rows between a stage-1 / stage-2 output and its last use (stage 2 + 3 delay = 2 r)
  std::vector<double> v6(size_t(W) * 6), m6(size_t(W) * 6);   // a variance: the difference of two near equal means
  std::vector<Real> v4(size_t(W) * 4), v2(size_t(W) * 2), e2(size_t(W) * 2);
  std::vector<Real> mean(size_t(hold) * W * 2), fit(size_t(hold) * W * 4);
  for (int yi = 0; yi < H; ++yi) {
    for (int x = 0; x < W; ++x) {
      const size_t i = size_t(yi) * W + x;
      const double Y = 0.25 * R[i] + 0.5 * G[i] + 0.25 * B[i], U = R[i] - Y, V = B[i] - Y;
      double* o = &v6[size_t(x) * 6];
      o[0] = Y; o[1] = U; o[2] = V; o[3] = Y * Y; o[4] = U * Y; o[5] = V * Y;
    }
    b1.push(v6.data());
    while (b1.ready()) {
      Real* mk = &mean[size_t(b1.out % hold) * W * 2];
      b1.pull(m6.data());
      for (int x = 0; x < W; ++x) {
        const double* m = &m6[size_t(x) * 6];
        const double vy = std::max(m[3] - m[0] * m[0], 0.0);
        const double eps = std::max(double(na) * std::max(m[0], 0.0) + double(nb), 1e-12);   // single-frame luma noise
        Real* o = &v4[size_t(x) * 4];
        const double au = (m[4] - m[0] * m[1]) / (vy + eps), av = (m[5] - m[0] * m[2]) / (vy + eps);
        o[0] = Real(au); o[1] = Real(m[1] - au * m[0]);
        o[2] = Real(av); o[3] = Real(m[2] - av * m[0]);
        mk[x * 2] = Real(m[0]); mk[x * 2 + 1] = Real(vy);
      }
      b2.push(v4.data());
      while (b2.ready()) {
        const size_t y2 = size_t(b2.out);
        Real* f = &fit[(y2 % hold) * W * 4];
        b2.pull(f);
        // Wiener on the part the refit removes (d = C - fit): signal energy = local d^2 minus the expected merged
        // noise there, (a Y + b) ns^2 / (0.8 K) (ns^2 = 0.8 / kept fraction). Colour variation at noise level goes,
        // real colour texture well above it stays. Dark / lost areas get the most; clean merged daylight ~nothing.
        for (int x = 0; x < W; ++x) {
          Real Y, U, V; yuv(y2 * W + x, Y, U, V);
          const Real* a = f + x * 4;
          const Real du = U - (a[0] * Y + a[1]), dv = V - (a[2] * Y + a[3]);
          v2[size_t(x) * 2] = du * du; v2[size_t(x) * 2 + 1] = dv * dv;
        }
        b3.push(v2.data());
        while (b3.ready()) {
          const size_t y3 = size_t(b3.out);
          b3.pull(e2.data());
          const Real* mk3 = &mean[(y3 % hold) * W * 2];
          const Real* f3 = &fit[(y3 % hold) * W * 4];
          for (int x = 0; x < W; ++x) {
            const size_t i = y3 * W + x;
            Real Y, U, V; yuv(i, Y, U, V);
            const Real mY = mk3[x * 2], vy = mk3[x * 2 + 1];
            const Real* a = f3 + x * 4;
            const Real q = std::max(Real(ns[i]), Real(1.0));
            const Real nv = kc * std::max(Real(na) * std::max(mY, Real(0.0)) + Real(nb), Real(0.0)) * q * q / (Real(0.8) * std::max(K, 1));
            const Real su = std::max(e2[size_t(x) * 2] - nv, Real(0.0)), sv = std::max(e2[size_t(x) * 2 + 1] - nv, Real(0.0));
            // Edge guard: next to real luma structure (plate letters, grille: local luma variance far above one
            // frame's noise) the local linear colour model breaks (3 colours in a window -> invented cyan / green
            // fringes); keep the original colour there. Blotchy dark hair / skin is flat in luma and is not guarded.
            const Real e1 = std::max(Real(na) * std::max(mY, Real(0.0)) + Real(nb), Real(1e-12));
            const Real ke = vy / (vy + kg * e1);
            const Real ku = std::max(su / (su + nv + Real(1e-20)), ke), kv = std::max(sv / (sv + nv + Real(1e-20)), ke);   // kept share of d
            const Real fu = a[0] * Y + a[1], fv = a[2] * Y + a[3];
            const Real u = fu + ku * (U - fu), v = fv + kv * (V - fv);
            const Real r2 = Y + u, b2v = Y + v, g2 = Real(2.0) * (Y - Real(0.25) * r2 - Real(0.25) * b2v);
            R[i] = float(r2); G[i] = float(g2); B[i] = float(b2v);
          }
        }
      }
    }
  }
}
}  // namespace

void LostChroma(FinishState& f) {
  static const bool lostc = !(std::getenv("LKRL_LOSTC") && std::getenv("LKRL_LOSTC")[0] == '0');
  const SolveParams& prm = *f.a.prm;
  if (lostc && !f.noise.empty())
    LostFrameChroma(*f.z, f.noise, f.H, f.W, prm.s, prm.noise_a, prm.noise_b, f.a.K);
}
}  // namespace fin
}  // namespace lkrv2

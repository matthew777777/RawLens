// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "lkrl_mhc.h"

namespace lkrv2 {
namespace fin {
namespace {
// Few-frame fallback (2026-12-03; the idea of rawr rx_finalize, as MFSR's ref_fallback.comp). Where only the
// reference really merged (moving people, 33TJ), the 2x solve inverts the pixel box on ONE frame and lifts its
// noise into 2-8 px coloured speckle that no denoiser removes afterwards. There the fit is blended toward a
// bounded MHC demosaic of the reference (each channel clamped to its own samples' 5 x 5 range: no rings),
// Catmull-Rom upsampled: z = fb + (z - fb) conf, conf = smoothstep(lo, hi, I), I = information merged in
// reference-frame units: 1 + sum_k r_k e_k (r_k = frame k's robust weight without the HDR exposure factor,
// e_k its exposure / the reference's). Static, merged areas (I >= hi) are untouched.
// Exposure bracket (spread past 1.4x): the Lite solve's noise map has its own HDR formula there.
bool bracketed_tile(const std::vector<float>& expo) {
  float emin = 1.0f, emax = 1.0f;
  for (float e : expo) { emin = std::min(emin, e); emax = std::max(emax, e); }
  return !(emin > 0.0f) || emax > 1.4f * emin;
}

void RefFallback(const float* raw, int h, int w, int s, const std::vector<float>& wt, int K,
                 const std::vector<float>& expo, float lo, float hi, float na, float nb, std::vector<float>* z, std::vector<float>* ns) {
  const int H = s * h, W = s * w;
  const size_t hw = size_t(h) * w, HW = size_t(H) * W;
  if (z->size() != 3 * HW || wt.size() != size_t(K) * hw || hi <= lo) return;
  float fmax = 1.0f;
  std::vector<float> e(size_t(K), 1.0f);
  if (int(expo.size()) == K)
    for (int k = 0; k < K; ++k) { e[size_t(k)] = std::max(expo[size_t(k)], 1e-3f); fmax = std::max(fmax, e[size_t(k)] * e[size_t(k)]); }
  std::vector<float> conf(hw);
  bool any = false;
  for (size_t i = 0; i < hw; ++i) {
    double inf = 1.0;
    for (int k = 1; k < K; ++k) {
      const float ek = e[size_t(k)];
      const float r = std::min(wt[size_t(k) * hw + i] * fmax / (ek * ek), 1.0f);   // canc_apply's normalisation
      inf += double(r) * ek;
    }
    const float t = std::clamp(float((inf - lo) / (hi - lo)), 0.0f, 1.0f);
    conf[i] = t * t * (3.0f - 2.0f * t);
    any |= conf[i] < 1.0f;
  }
  if (!any) return;
  std::vector<float> fb(3 * hw);
  MhcCoherentRggb(raw, h, w, fb.data());
  // SNR gate: only where the reference is noise-dominated does its demosaic beat the box-inverting fit. Bright
  // moving areas (water glints, 0006_20160722_095223_970) carry little noise per frame: the fit keeps its detail
  // there (an ungated fallback blurred the water, fine detail -39 %). SNR = local mean / one frame's noise
  // sqrt(a m + b) from the measured model, mean = 3 x 3 box of the demosaic's green. Full fallback below
  // LKRL_FB_SNR lo (3), none above hi (8): 33TJ hair ~1, scooter ~3-5, water ~12.
  if (nb > 0.0f || na > 0.0f) {
    static float slo = 3.0f, shi = 8.0f;
    static const bool once = [] { if (const char* v = std::getenv("LKRL_FB_SNR")) std::sscanf(v, "%f,%f", &slo, &shi); return true; }();
    (void)once;
    const float* G = fb.data() + hw;
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j) {
        float m = 0;
        for (int di = -1; di <= 1; ++di)
          for (int dj = -1; dj <= 1; ++dj) m += G[size_t(std::clamp(i + di, 0, h - 1)) * w + std::clamp(j + dj, 0, w - 1)];
        m = std::max(m / 9.0f, 0.0f);
        const float snr = m / std::sqrt(std::max(na * m + nb, 1e-20f));
        const float t = shi > slo ? std::clamp((snr - slo) / (shi - slo), 0.0f, 1.0f) : 0.0f;
        const float keep = t * t * (3.0f - 2.0f * t);   // 1 = noise-free enough: keep the fit
        float& c = conf[size_t(i) * w + j];
        c = c + (1.0f - c) * keep;
      }
  }
  for (int i = 0; i < h; ++i)
    for (int j = 0; j < w; ++j) {
      float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
      for (int di = -2; di <= 2; ++di)
        for (int dj = -2; dj <= 2; ++dj) {
          const int y = std::clamp(i + di, 0, h - 1), x = std::clamp(j + dj, 0, w - 1);
          const int c = ((y & 1) == 0 && (x & 1) == 0) ? 0 : (((y & 1) && (x & 1)) ? 2 : 1);
          const float v = raw[size_t(y) * w + x];
          mn[c] = std::min(mn[c], v); mx[c] = std::max(mx[c], v);
        }
      for (int c = 0; c < 3; ++c) {
        float& v = fb[c * hw + size_t(i) * w + j];
        v = std::clamp(v, mn[c], mx[c]);
      }
    }
  auto cr = [](float t, float* wq) {   // Catmull-Rom weights for offsets -1, 0, 1, 2
    const float t2 = t * t, t3 = t2 * t;
    wq[0] = -0.5f * t3 + t2 - 0.5f * t; wq[1] = 1.5f * t3 - 2.5f * t2 + 1.0f;
    wq[2] = -1.5f * t3 + 2.0f * t2 + 0.5f * t; wq[3] = 0.5f * t3 - 0.5f * t2;
  };
  for (int Y = 0; Y < H; ++Y) {
    const float fy = (Y + 0.5f) / s - 0.5f;
    const int y0 = int(std::floor(fy));
    float wy[4]; cr(fy - y0, wy);
    for (int X = 0; X < W; ++X) {
      const float fx = (X + 0.5f) / s - 0.5f;
      const int x0 = int(std::floor(fx));
      float wx[4]; cr(fx - x0, wx);
      float cf = 0;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
          cf += wy[a] * wx[b] * conf[size_t(std::clamp(y0 - 1 + a, 0, h - 1)) * w + std::clamp(x0 - 1 + b, 0, w - 1)];
      cf = std::clamp(cf, 0.0f, 1.0f);
      if (cf >= 1.0f) continue;
      const size_t o = size_t(Y) * W + X;
      // The blended part carries the reference's own noise: K x a full merge's variance (0.8 = ns's full-merge
      // convention), so the DCT look that follows denoises it as such (the merge's ns under-reads it).
      if (ns && ns->size() == HW) {
        const float m0 = (*ns)[o] * (*ns)[o];
        (*ns)[o] = std::sqrt(m0 * cf + std::max(0.8f * float(K), m0) * (1.0f - cf));
      }
      for (int c = 0; c < 3; ++c) {
        const float* P = fb.data() + c * hw;
        float v = 0, lo2 = 1e30f, hi2 = -1e30f;
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) {
            const float q = P[size_t(std::clamp(y0 - 1 + a, 0, h - 1)) * w + std::clamp(x0 - 1 + b, 0, w - 1)];
            v += wy[a] * wx[b] * q;
            if (a == 1 || a == 2) if (b == 1 || b == 2) { lo2 = std::min(lo2, q); hi2 = std::max(hi2, q); }
          }
        v = std::clamp(v, lo2, hi2);   // no Catmull-Rom overshoot
        float& zz = (*z)[c * HW + o];
        zz = v + (zz - v) * cf;
      }
    }
  }
}
}  // namespace

// Noise of the solve per pixel (FinishState::noise) from the kept fraction of every frame, then the fallback above.
void FewFrames(FinishState& f) {
  const lkrl::TileSolveArgs& a = f.a;
  const SolveParams& prm = *a.prm;
  const float* frames = a.frames;
  const int K = a.K, h = a.h, w = a.w;
  std::vector<float>& wt = *f.wt;
  std::vector<float>& ex = f.exposure;
  ex.clear();
  if (int(prm.exposure.size()) == K) ex = prm.exposure;
  else if (prm.holdout && int(prm.exposure.size()) > K) ex.assign(prm.exposure.begin(), prm.exposure.begin() + K);
  static const bool litefix = !(std::getenv("LKRV2_LITEFIX") && std::getenv("LKRV2_LITEFIX")[0] == '0');
  std::vector<float>& nscale = f.noise;
  nscale.clear();
  // Few-frame fallback (RefFallback): LKRL_FB_REF=lo,hi (0 = off). Default at 2x+ (1x keeps its own samples:
  // no box inversion to undo): lo 1, hi = 0.45 x the full burst's information 1 + sum e_k, within 3..6
  // (MFSR uses Neff 1..3; 33TJ's half-merged hair at I ~3.4 still showed worm speckle, so a bracket with
  // I_full 13 goes to 6, an 8-frame burst to 3.6).
  float ifull = 1.0f;
  for (int k = 1; k < K; ++k) ifull += int(ex.size()) == K ? std::max(ex[size_t(k)], 1e-3f) : 1.0f;
  float fb_lo = 1.0f, fb_hi = prm.s >= 2 ? std::clamp(0.45f * ifull, 3.0f, 6.0f) : 0.0f;
  if (const char* v = std::getenv("LKRL_FB_REF")) {
    fb_lo = 0; fb_hi = 0;
    if (std::sscanf(v, "%f,%f", &fb_lo, &fb_hi) != 2) fb_hi = 0;
  }
  bool reffb = fb_hi > fb_lo && K > 1;
  if (!litefix || wt.size() != size_t(K) * h * w) { reffb = false; wt.clear(); }
      else if (!bracketed_tile(ex)) {   // noise map as the Lite solve's: ns = sqrt(0.8 / kept fraction)
        const int Hs = prm.s * h, Ws = prm.s * w;
        const size_t hw = size_t(h) * w;
        nscale.assign(size_t(Hs) * Ws, 1.0f);
        std::vector<float> kept(size_t(w), 1.0f), nr(size_t(w), 1.0f);
        const float rk = 1.0f / float(K), top = std::sqrt(float(K));
        for (int i = 0; i < h; ++i) {
          std::fill(kept.begin(), kept.end(), 1.0f);
          for (int k = 1; k < K; ++k) {
            const float* q = &wt[size_t(k) * hw + size_t(i) * w];
            for (int j = 0; j < w; ++j) kept[size_t(j)] += q[j];
          }
          for (int j = 0; j < w; ++j) nr[size_t(j)] = std::min(std::sqrt(std::max(0.8f / std::max(std::min(kept[size_t(j)] * rk, 1.0f), 1e-3f), 1.0f)), top);
          for (int Y = i * prm.s; Y < (i + 1) * prm.s; ++Y)
            for (int X = 0; X < Ws; ++X) nscale[size_t(Y) * Ws + X] = nr[size_t(X / prm.s)];
        }
      } else {   // exposure bracket, as the Lite solve's hdr branch (2026-12-16: HDR1-3 v2 chroma 4x Lite without it):
                 // merged information = sum_k wt_k (kept x e_k^2 / max e^2) x max e^2 over the usable (unclipped)
                 // samples; ns = sqrt(0.8 / inf), below 1 where the long frame cleans the shadows
        const int Hs = prm.s * h, Ws = prm.s * w;
        const size_t hw = size_t(h) * w;
        float fmax = 1.0f;
        for (float e : ex) fmax = std::max(fmax, e * e / (ex[0] * ex[0]));
        std::vector<float> lr_ns(hw, 1.0f);
        for (size_t i = 0; i < hw; ++i) {
          double inf = 0, use = 0;
          for (int k = 0; k < K; ++k) {
            if (!(frames[size_t(k) * hw + i] < prm.clip)) continue;
            use += 1;
            inf += double(wt[size_t(k) * hw + i]) * fmax;
          }
          inf = use > 0 ? inf / use : 1.0;
          lr_ns[i] = std::clamp(float(std::sqrt(0.8 / std::max(inf, 1e-3))), 0.3f, 2.0f * std::sqrt(float(K)));
        }
        nscale.assign(size_t(Hs) * Ws, 1.0f);
        for (int Y = 0; Y < Hs; ++Y)
          for (int X = 0; X < Ws; ++X) nscale[size_t(Y) * Ws + X] = lr_ns[size_t(Y / prm.s) * w + X / prm.s];
      }
  if (reffb) RefFallback(frames, h, w, prm.s, wt, K, ex, fb_lo, fb_hi, prm.noise_a, prm.noise_b, f.z, &nscale);
}
}  // namespace fin
}  // namespace lkrv2

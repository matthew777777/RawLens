// SPDX-License-Identifier: Apache-2.0
// Low-frequency colour noise (2026-11-20, night look). The 8 x 8 DCT colour shrink cannot see colour
// blotches larger than its block: on night bursts (IMG_20260921_194618_520) the road kept purple / green
// mottle at ~8-30 px (blotch-band colour noise -17 % for k 2 -> 12). Run once on the finished image:
//  1. quarter resolution (box means): Y, U = R - Y, V = B - Y (white-balanced, Y = (R + 2G + B) / 4);
//  2. colour refit to luma (guided filter, He et al. 2010) over 9 x 9 low-res px: Cg = A Y + B, so the
//     colour follows luma edges (no bleeding across them);
//  3. the residual Rl = C - Cg, smoothed (blotch band), shrunk by a Wiener weight w = e / (e + k s2):
//     e = local energy, s2 = its noise variance MEASURED on this image (low percentile of local variance:
//     flat areas are pure noise, texture only raises it). Real colour structure (e >> s2) is kept, so
//     clean daylight images are hardly changed;
//  4. full resolution: C += up((w - 1) Rs). Luma is never changed; fine colour detail stays.
#include "lkrl_lfc.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lkrl {
namespace {

// A few threads kept for the whole call. Starting threads and mapping fresh memory for each of the ~40 small steps below cost more than their
// arithmetic on Android (2026-12-25). Rows are handed out one by one: the small cores take fewer.
class Crew {
 public:
  explicit Crew(int n) { for (int t = 1; t < n; ++t) th_.emplace_back([this] { Loop(); }); }
  ~Crew() {
    { std::lock_guard<std::mutex> l(m_); stop_ = true; }
    go_.notify_all();
    for (auto& t : th_) t.join();
  }
  template <class F>
  void Rows(int h, const F& f) {
    const std::function<void(int)> g = [&](int y) { f(y); };
    {
      std::lock_guard<std::mutex> l(m_);
      f_ = &g; h_ = h; next_ = 0; busy_ = int(th_.size()); ++round_;
    }
    go_.notify_all();
    for (int y; (y = next_++) < h;) g(y);
    std::unique_lock<std::mutex> l(m_);
    done_.wait(l, [&] { return busy_ == 0; });
  }

 private:
  void Loop() {
    uint64_t seen = 0;
    for (;;) {
      const std::function<void(int)>* f;
      int h;
      {
        std::unique_lock<std::mutex> l(m_);
        go_.wait(l, [&] { return stop_ || round_ != seen; });
        if (stop_) return;
        seen = round_; f = f_; h = h_;
      }
      for (int y; (y = next_++) < h;) (*f)(y);
      std::lock_guard<std::mutex> l(m_);
      if (--busy_ == 0) done_.notify_one();
    }
  }
  std::vector<std::thread> th_;
  std::mutex m_;
  std::condition_variable go_, done_;
  const std::function<void(int)>* f_ = nullptr;
  std::atomic<int> next_{0};
  int h_ = 0, busy_ = 0;
  uint64_t round_ = 0;
  bool stop_ = false;
};

// f(i) for every sample, in blocks over the same threads
template <class F>
void Each(Crew& crew, size_t n, const F& f) {
  constexpr size_t kBlock = 16384;
  crew.Rows(int((n + kBlock - 1) / kBlock), [&](int b) { for (size_t i = size_t(b) * kBlock, e = std::min(n, i + kBlock); i < e; ++i) f(i); });
}

// Separable box mean, radius r, clamp-to-edge. Running sums in double (2026-12-08): the variances below are
// E[Y^2] - E[Y]^2 of a clean image (ISO 50 wall: ~1e-8 against Y^2 ~3e-4); float running sums drifted past that,
// every flat block read variance 0, the noise scale gY became 0 and the unregularised colour fit printed 6 px
// magenta / yellow blobs (IMG_20261206_145426_522).
// Columns go down side by side, one running sum per column (2026-12-25): the same sums in the same order as one column after the other,
// without a cache miss per pixel. Rows and column strips in threads.
void Box(Crew& crew, std::vector<float>& tmp, const std::vector<float>& in, std::vector<float>* out, int h, int w, int r) {
  tmp.resize(in.size());
  const double inv = 1.0 / double(2 * r + 1);
  crew.Rows(h, [&](int y) {
    const float* row = &in[size_t(y) * w];
    double s = 0;
    for (int t = -r; t <= r; ++t) s += row[std::clamp(t, 0, w - 1)];
    for (int x = 0; x < w; ++x) {
      tmp[size_t(y) * w + x] = float(s * inv);
      s += row[std::min(x + r + 1, w - 1)] - row[std::max(x - r, 0)];
    }
  });
  out->resize(in.size());
  constexpr int kStrip = 128;
  crew.Rows((w + kStrip - 1) / kStrip, [&](int strip) {
    const int x0 = strip * kStrip, nx = std::min(kStrip, w - x0);
    double s[kStrip] = {};
    for (int t = -r; t <= r; ++t) {
      const float* a = &tmp[size_t(std::clamp(t, 0, h - 1)) * w + x0];
      for (int x = 0; x < nx; ++x) s[x] += a[x];
    }
    for (int y = 0; y < h; ++y) {
      float* o = &(*out)[size_t(y) * w + x0];
      const float *a = &tmp[size_t(std::min(y + r + 1, h - 1)) * w + x0], *b = &tmp[size_t(std::max(y - r, 0)) * w + x0];
      for (int x = 0; x < nx; ++x) { o[x] = float(s[x] * inv); s[x] += a[x] - b[x]; }
    }
  });
}

float Percentile(std::vector<float>& v, float q)   {   // reorders v
  if (v.empty()) return 0.0f;
  const size_t k = size_t(q * float(v.size() - 1));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

}  // namespace

void LowFreqChroma(float* rgb, int w, int h, const float wb[3], float k, float na, float nb, int scale, LfcStats* st) {
  // blotches are ~2-8 sensor px: at 2x output they are twice as many output px, so the low-res grid follows
  const int f = 4 * std::max(scale, 1);
  constexpr int r = 4;
  const int lw = (w + f - 1) / f, lh = (h + f - 1) / f;
  if (lw < 2 * r + 2 || lh < 2 * r + 2 || k <= 0.0f) return;
  const size_t ln = size_t(lw) * lh;
  std::vector<float> Yl(ln, 0.0f), Ul(ln, 0.0f), Vl(ln, 0.0f);
  const int cores = std::max(1, std::min(8, int(std::thread::hardware_concurrency())));
  Crew all(cores);
  // 1. quarter-resolution means (partial edge blocks averaged over their own pixels)
  all.Rows(lh, [&](int ly) {
    for (int lx = 0; lx < lw; ++lx) {
      double sy = 0, su = 0, sv = 0; int n = 0;
      for (int y = ly * f; y < std::min(ly * f + f, h); ++y)
        for (int x = lx * f; x < std::min(lx * f + f, w); ++x) {
          const float* p = rgb + (size_t(y) * w + x) * 3;
          const float R = p[0] * wb[0], G = p[1] * wb[1], B = p[2] * wb[2];
          const float Y = 0.25f * R + 0.5f * G + 0.25f * B;
          sy += Y; su += R - Y; sv += B - Y; ++n;
        }
      const size_t i = size_t(ly) * lw + lx;
      Yl[i] = float(sy / n); Ul[i] = float(su / n); Vl[i] = float(sv / n);
    }
  });
  // 2. guided refit; eps = luma noise variance of the window, measured (2nd percentile of local variance)
  std::vector<float> tmp, my, yy(ln), vy(ln);
  Box(all, tmp, Yl, &my, lh, lw, r);
  Each(all, ln, [&](size_t i) { yy[i] = Yl[i] * Yl[i]; });
  Box(all, tmp, yy, &vy, lh, lw, r);
  Each(all, ln, [&](size_t i) { vy[i] = std::max(vy[i] - my[i] * my[i], 0.0f); });
  // chi^2(80)/80 at the 2nd percentile ~ 0.68: the lowest local variances under-read pure noise
  constexpr float kQ = 0.02f, kChi = 0.68f;
  // Noise follows brightness (night: shot noise dominates): every measured variance is taken relative to
  // the noise model m = a Y + b at that place, so the flattest blocks calibrate the scale and the level
  // then follows Y (the darkest-flattest blocks alone under-read a brighter road).
  std::vector<float> mdl(ln), ratio;
  Each(all, ln, [&](size_t i) { mdl[i] = std::max(na * std::max(my[i], 0.0f) + nb, 1e-12f); });
  // Measured only where noise is real: not near clip (blown areas are flat, variance 0) and not black.
  const float yclip = 0.85f * std::min(wb[0], std::min(wb[1], wb[2]));
  std::vector<uint8_t> use(ln);
  Each(all, ln, [&](size_t i) { use[i] = my[i] > 1e-5f && my[i] < yclip && Yl[i] < yclip; });
  auto scaleOf = [&](const std::vector<float>& var) {
    ratio.clear();
    for (size_t i = 0; i < ln; ++i) if (use[i]) ratio.push_back(var[i] / mdl[i]);
    return ratio.size() >= 64 ? Percentile(ratio, kQ) / kChi : 0.0f;
  };
  std::vector<float> sorted = mdl;
  const float mid = Percentile(sorted, 0.5f);
  const float gY = scaleOf(vy);
  const float epsY = gY * mid;
  std::vector<float> dU(ln), dV(ln);
  float s2out[2] = {0, 0}, wmean[2] = {0, 0};
  auto channel = [&](int c) {
    Crew crew(std::max(1, cores / 2));
    const std::vector<float>& C = c == 0 ? Ul : Vl;
    // Buffers are used again as soon as their content is done with
    std::vector<float> tmp, v1(ln), v2(ln), v3, v4, v5, v6, ratio;
    auto box = [&](const std::vector<float>& in, std::vector<float>* out, int rad) { Box(crew, tmp, in, out, lh, lw, rad); };
    {
      std::vector<float> &cy = v1, &mc = v3, &ccy = v4, &a = v1, &b = v2;
      box(C, &mc, r);
      Each(crew, ln, [&](size_t i) { cy[i] = C[i] * Yl[i]; });
      box(cy, &ccy, r);
      Each(crew, ln, [&](size_t i) {
        // Limits on slope and change adapted from RawLUX R2.0 lkrl_lfc.cpp (koboltzz, commit e25fe9a, Apache-2.0), modified: one bad value must not colour its surroundings.
        const float slope = (ccy[i] - my[i] * mc[i]) / (vy[i] + gY * mdl[i] + 1e-12f);
        a[i] = std::isfinite(slope) ? std::clamp(slope, -8.0f, 8.0f) : 0.0f;
        b[i] = mc[i] - a[i] * my[i];
      });
      box(a, &v5, r);
      box(b, &v6, r);
    }
    // 3. residual, blotch band (box 3 twice ~ gaussian sigma 1 low px = 4 px), Wiener weight
    std::vector<float> &R = v1, &R1 = v2, &Rs = v3;
    Each(crew, ln, [&](size_t i) { R[i] = C[i] - (v5[i] * Yl[i] + v6[i]); });
    box(R, &R1, 1);
    box(R1, &Rs, 1);
    // Noise variance of the blotch band itself, relative to the model, from the flattest 10 % of places.
    // (Low-frequency colour noise is spatially correlated: deriving it from R's per-sample variance and
    // the smoothing kernel under-read the road 3x. Correlated noise also has few degrees of freedom per
    // window, so a low percentile is used directly, not a chi^2 correction.)
    std::vector<float> &rr = v1, &mr = v4, &vr = v5, &e = v6;
    box(Rs, &mr, r);
    Each(crew, ln, [&](size_t i) { rr[i] = Rs[i] * Rs[i]; });
    box(rr, &vr, r);
    Each(crew, ln, [&](size_t i) { vr[i] = std::max(vr[i] - mr[i] * mr[i], 0.0f); });
    ratio.reserve(ln);
    for (size_t i = 0; i < ln; ++i) if (use[i]) ratio.push_back(vr[i] / mdl[i]);
    const float g2 = ratio.size() >= 64 ? Percentile(ratio, 0.10f) : 0.0f;
    const float s2 = g2 * mid;
    box(rr, &e, 1);
    std::vector<float>& d = c == 0 ? dU : dV;
    double ws = 0;
    for (size_t i = 0; i < ln; ++i) {
      const float wgt = e[i] / (e[i] + k * g2 * mdl[i] + 1e-20f);
      const float change = (wgt - 1.0f) * Rs[i];
      d[i] = std::abs(change) <= 0.008f + 0.5f * std::abs(Yl[i]) + 3.0f * std::sqrt(mdl[i]) ? change : 0.0f;   // NaN: 0
      ws += wgt;
    }
    s2out[c] = s2; wmean[c] = float(ws / double(ln));
  };
  {   // both colours at once
    std::thread u(channel, 0);
    channel(1);
    u.join();
  }
  // 4. full resolution: bilinear upsample of the colour change, luma kept
  all.Rows(h, [&](int y) {
    const float fy = std::clamp((y + 0.5f) / f - 0.5f, 0.0f, float(lh - 1));
    const int y0 = int(fy), y1 = std::min(y0 + 1, lh - 1);
    const float ty = fy - float(y0);
    for (int x = 0; x < w; ++x) {
      const float fx = std::clamp((x + 0.5f) / f - 0.5f, 0.0f, float(lw - 1));
      const int x0 = int(fx), x1 = std::min(x0 + 1, lw - 1);
      const float tx = fx - float(x0);
      auto bl = [&](const std::vector<float>& m) {
        const float a0 = m[size_t(y0) * lw + x0] + tx * (m[size_t(y0) * lw + x1] - m[size_t(y0) * lw + x0]);
        const float a1 = m[size_t(y1) * lw + x0] + tx * (m[size_t(y1) * lw + x1] - m[size_t(y1) * lw + x0]);
        return a0 + ty * (a1 - a0);
      };
      float* p = rgb + (size_t(y) * w + x) * 3;
      const float R = p[0] * wb[0], G = p[1] * wb[1], B = p[2] * wb[2];
      const float Y = 0.25f * R + 0.5f * G + 0.25f * B;
      const float R2 = R + bl(dU), B2 = B + bl(dV);
      const float G2 = (Y - 0.25f * R2 - 0.25f * B2) * 2.0f;
      p[0] = R2 / wb[0]; p[1] = G2 / wb[1]; p[2] = B2 / wb[2];
    }
  });
  if (st) { st->s2u = s2out[0]; st->s2v = s2out[1]; st->wu = wmean[0]; st->wv = wmean[1]; st->epsY = epsY; }
}

}  // namespace lkrl

// SPDX-License-Identifier: Apache-2.0
// lkrl::Solver: LK-R's Solver::solve signature (lkrl_api.h) on top of LiteSolver, so the copied
// MergeFull (tiling, noise fit, coarse / tile / sub-tile LK, block search, blend) is unchanged.
// After the GPU solve it applies LK-R's no-prior finishing: x = z, FinishLook(z, x, noise_scale)
// (Bayer notch, stronger where frames were rejected; clip halo; highlight desaturation).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <cstdio>
#include <cstdlib>

#include "lkrl_prior.h"
#include "lkrl_unet.h"
#include "lkrl_mhc.h"
#ifdef __ANDROID__
#include <android/log.h>
#define LKRA_LOG(...) __android_log_print(ANDROID_LOG_INFO, "RawLensLkr", __VA_ARGS__)
#else
#define LKRA_LOG(...) (std::fprintf(stderr, __VA_ARGS__), std::fputc('\n', stderr))
#endif
#include "lkrl_api.h"

namespace lkrl {
static std::atomic<TileSolverHook> g_tile_hook{nullptr};   // LK-R Lite v2 (opt-in), nullptr = Lite
void SetTileSolverHook(TileSolverHook hook) { g_tile_hook.store(hook); }
bool HasTileSolverHook() { return g_tile_hook.load() != nullptr; }
std::mutex& NpuSetupMutex() { static std::mutex m; return m; }
// One entry per scale (index s - 1, 1x and 2x): the hook may hold a network for each.
static std::atomic<int> g_hook_tile[2]{{0}, {0}}, g_hook_align[2]{{0}, {0}};
void SetTileSolverShape(int s, int tile, int align) {
  if (s < 1 || s > 2) return;
  g_hook_tile[s - 1] = tile; g_hook_align[s - 1] = align;
}
void TileSolverShape(int s, int* tile, int* align) {
  const bool on = g_tile_hook.load() != nullptr && s >= 1 && s <= 2;
  *tile = on ? g_hook_tile[s - 1].load() : 0;
  *align = on ? g_hook_align[s - 1].load() : 0;
}

namespace {
double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// LKRL_STAGE_MS=1: wall time of the host stages around a hooked tile, summed over tiles and workers, printed at exit.
struct StageMs {
  enum { kSetup, kHook, kNoise, kRefFb, kColour, kLostChroma, kRest, kN };
  std::atomic<long long> us[kN] = {};
  const bool on = std::getenv("LKRL_STAGE_MS") != nullptr;
  ~StageMs() {
    if (on) std::fprintf(stderr, "adapter ms (sum over workers): setup %.0f, hook %.0f, noise map %.0f, RefFallback %.0f, colour check %.0f, LostFrameChroma %.0f, rest %.0f\n",
                         us[0] / 1e3, us[1] / 1e3, us[2] / 1e3, us[3] / 1e3, us[4] / 1e3, us[5] / 1e3, us[6] / 1e3);
  }
};
static StageMs g_stage;
struct StageLap {
  double t = now_ms();
  void operator()(int i) { if (g_stage.on) { const double n = now_ms(); g_stage.us[i] += (long long)((n - t) * 1e3); t = n; } }
};

// Lost-frame colour cleanup for the learned path (2026-12-08). Where motion rejection left few frames
// (walkers' hair and faces in 33TJ), the noise is up to sqrt(K) x the merge's and the UNet, told one noise
// level per tile, removes the fine colour noise but leaves 8-12 px red / blue blotches. The DCT path had a
// lost-frame chroma pass; the UNet path had none. Here: chroma (R - Y, B - Y) refitted on luma by a guided
// filter (box radius 8 s, double sums), blended in by w = 1 - 1 / ns^2 (ns = the solve's per-pixel noise
// scale = sqrt(0.8 / kept fraction), >= 1): the share of the noise variance that the lost frames added.
// Fully merged areas (ns 1) are unchanged; luma is never changed. LKRL_LOSTC=0 off.
// Streaming (2 r + 1)^2 box mean of Q interleaved planes with clamped edges: push rows top to bottom, pull each output row as
// soon as its last input row is in. Holds 2 r + 2 rows instead of whole planes.
template <int Q>
struct RowBox {
  int H, W, r, in = 0, out = 0;
  double inv;
  std::vector<double> ring, acc;
  RowBox(int h, int w, int rad) : H(h), W(w), r(rad), inv(1.0 / (2 * rad + 1)), ring(size_t(2 * rad + 2) * w * Q), acc(size_t(w) * Q, 0.0) {}
  const double* row(int y) const { return &ring[size_t(y % (2 * r + 2)) * W * Q]; }
  void push(const double* v) {
    double* t = &ring[size_t(in % (2 * r + 2)) * W * Q];
    double a[Q] = {};
    for (int k = -r; k <= r; ++k) for (int q = 0; q < Q; ++q) a[q] += v[std::clamp(k, 0, W - 1) * Q + q];
    for (int x = 0; x < W; ++x) {
      const double* hi = v + std::min(x + r + 1, W - 1) * Q;
      const double* lo = v + std::max(x - r, 0) * Q;
      for (int q = 0; q < Q; ++q) { t[x * Q + q] = a[q] * inv; a[q] += hi[q] - lo[q]; }
    }
    ++in;
  }
  bool ready() const { return out < H && in > std::min(out + r, H - 1); }
  void pull(double* o) {
    const int n = W * Q;
    if (out == 0) {
      for (int k = -r; k <= r; ++k) { const double* t = row(std::clamp(k, 0, H - 1)); for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x]; }
    } else {
      const double* t = row(std::min(out + r, H - 1));
      const double* b = row(std::max(out - 1 - r, 0));
      for (int x = 0; x < n; ++x) acc[size_t(x)] += t[x] - b[x];
    }
    for (int x = 0; x < n; ++x) o[x] = acc[size_t(x)] * inv;
    ++out;
  }
};

// 2026-12-16: one streaming pass over rows (was ~25 whole planes of doubles, 80 MB and ~245 ms per 640 px tile on lapis).
// Same arithmetic in the same order, bit-identical output.
void LostFrameChroma(std::vector<float>& z, const std::vector<float>& ns, int H, int W, int s, float na, float nb, int K) {
  const size_t n = size_t(H) * W;
  if (z.size() != 3 * n || ns.size() != n) return;
  if (std::getenv("LKRL_LOSTC_LOG")) {
    std::vector<float> v(ns); std::sort(v.begin(), v.end());
    std::fprintf(stderr, "lostc ns p50 %.2f p90 %.2f p99 %.2f max %.2f\n", v[n / 2], v[n * 9 / 10], v[n * 99 / 100], v.back());
  }
  static const double kc = std::getenv("LKRL_LOSTC_K") ? std::atof(std::getenv("LKRL_LOSTC_K")) : 1.0;
  static const double kg = std::getenv("LKRL_LOSTC_G") ? std::atof(std::getenv("LKRL_LOSTC_G")) : 1.0;
  const int r = 8 * std::max(s, 1);
  float* R = z.data(); float* G = R + n; float* B = G + n;
  auto yuv = [&](size_t i, double& Y, double& U, double& V) { Y = 0.25 * R[i] + 0.5 * G[i] + 0.25 * B[i]; U = R[i] - Y; V = B[i] - Y; };
  RowBox<6> b1(H, W, r);   // Y U V YY UY VY
  RowBox<4> b2(H, W, r);   // aU bU aV bV: local linear model colour = a Y + b
  RowBox<2> b3(H, W, r);   // squared residuals of that model
  const int hold = 2 * r + 2;   // rows between a stage-1 / stage-2 output and its last use (stage 2 + 3 delay = 2 r)
  std::vector<double> v6(size_t(W) * 6), m6(size_t(W) * 6), v4(size_t(W) * 4), v2(size_t(W) * 2), e2(size_t(W) * 2);
  std::vector<double> mean(size_t(hold) * W * 2), fit(size_t(hold) * W * 4);
  for (int yi = 0; yi < H; ++yi) {
    for (int x = 0; x < W; ++x) {
      double Y, U, V; yuv(size_t(yi) * W + x, Y, U, V);
      double* o = &v6[size_t(x) * 6];
      o[0] = Y; o[1] = U; o[2] = V; o[3] = Y * Y; o[4] = U * Y; o[5] = V * Y;
    }
    b1.push(v6.data());
    while (b1.ready()) {
      double* mk = &mean[size_t(b1.out % hold) * W * 2];
      b1.pull(m6.data());
      for (int x = 0; x < W; ++x) {
        const double* m = &m6[size_t(x) * 6];
        const double vy = std::max(m[3] - m[0] * m[0], 0.0);
        const double eps = std::max(double(na) * std::max(m[0], 0.0) + double(nb), 1e-12);   // single-frame luma noise
        double* o = &v4[size_t(x) * 4];
        o[0] = (m[4] - m[0] * m[1]) / (vy + eps); o[1] = m[1] - o[0] * m[0];
        o[2] = (m[5] - m[0] * m[2]) / (vy + eps); o[3] = m[2] - o[2] * m[0];
        mk[x * 2] = m[0]; mk[x * 2 + 1] = m[3];
      }
      b2.push(v4.data());
      while (b2.ready()) {
        const size_t y2 = size_t(b2.out);
        double* f = &fit[(y2 % hold) * W * 4];
        b2.pull(f);
        // Wiener on the part the refit removes (d = C - fit): signal energy = local d^2 minus the expected merged
        // noise there, (a Y + b) ns^2 / (0.8 K) (ns^2 = 0.8 / kept fraction). Colour variation at noise level goes,
        // real colour texture well above it stays. Dark / lost areas get the most; clean merged daylight ~nothing.
        for (int x = 0; x < W; ++x) {
          double Y, U, V; yuv(y2 * W + x, Y, U, V);
          const double* a = f + x * 4;
          const double du = U - (a[0] * Y + a[1]), dv = V - (a[2] * Y + a[3]);
          v2[size_t(x) * 2] = du * du; v2[size_t(x) * 2 + 1] = dv * dv;
        }
        b3.push(v2.data());
        while (b3.ready()) {
          const size_t y3 = size_t(b3.out);
          b3.pull(e2.data());
          const double* mk3 = &mean[(y3 % hold) * W * 2];
          const double* f3 = &fit[(y3 % hold) * W * 4];
          for (int x = 0; x < W; ++x) {
            const size_t i = y3 * W + x;
            double Y, U, V; yuv(i, Y, U, V);
            const double mY = mk3[x * 2], mYY = mk3[x * 2 + 1];
            const double* a = f3 + x * 4;
            const double q = std::max(double(ns[i]), 1.0);
            const double nv = kc * std::max(double(na) * std::max(mY, 0.0) + double(nb), 0.0) * q * q / (0.8 * std::max(K, 1));
            const double su = std::max(e2[size_t(x) * 2] - nv, 0.0), sv = std::max(e2[size_t(x) * 2 + 1] - nv, 0.0);
            // Edge guard: next to real luma structure (plate letters, grille: local luma variance far above one
            // frame's noise) the local linear colour model breaks (3 colours in a window -> invented cyan / green
            // fringes); keep the original colour there. Blotchy dark hair / skin is flat in luma and is not guarded.
            const double vy = std::max(mYY - mY * mY, 0.0);
            const double e1 = std::max(double(na) * std::max(mY, 0.0) + double(nb), 1e-12);
            const double ke = vy / (vy + kg * e1);
            const double ku = std::max(su / (su + nv + 1e-20), ke), kv = std::max(sv / (sv + nv + 1e-20), ke);   // kept share of d
            const double fu = a[0] * Y + a[1], fv = a[2] * Y + a[3];
            const double u = fu + ku * (U - fu), v = fv + kv * (V - fv);
            const double r2 = Y + u, b2v = Y + v, g2 = 2.0 * (Y - 0.25 * r2 - 0.25 * b2v);
            R[i] = float(r2); G[i] = float(g2); B[i] = float(b2v);
          }
        }
      }
    }
  }
}

// Same half-pixel, block-centred interpolation and CFA tap rules as resid.comp.
void ScoreHoldout(const float* image, int h, int w, int scale, float clip,
                  const std::vector<float>& raw, const std::array<float, 6>& affine,
                  const std::vector<float>& local, SolveStats* stats) {
  const int H = h * scale, W = w * scale;
  const int bx_count = (w + 15) / 16, by_count = (h + 15) / 16;
  stats->ho_r.assign(raw.size(), 0.0f);
  stats->ho_valid.assign(raw.size(), 0.0f);
  auto mix = [](float a, float b, float t) { return a * (1 - t) + b * t; };
  auto sample = [&](const float* plane, float u, float v, float* out) {
    float dx = 0, dy = 0;
    if (!local.empty()) {
      const float bx = u / 16 - 0.5f, by = v / 16 - 0.5f;
      const int ix = int(std::floor(bx)), iy = int(std::floor(by));
      auto at = [&](int x, int y, int c) {
        return local[(size_t(std::clamp(y, 0, by_count - 1)) * bx_count
                      + std::clamp(x, 0, bx_count - 1)) * 2 + c];
      };
      auto offset = [&](int c) {
        return mix(mix(at(ix, iy, c), at(ix + 1, iy, c), bx - ix),
                   mix(at(ix, iy + 1, c), at(ix + 1, iy + 1, c), bx - ix), by - iy);
      };
      dx = offset(0);
      dy = offset(1);
    }
    const float x = scale * (affine[0] * u + affine[1] * v + affine[2] + dx) - 0.5f;
    const float y = scale * (affine[3] * u + affine[4] * v + affine[5] + dy) - 0.5f;
    if (!(x >= 0 && x < W - 1 && y >= 0 && y < H - 1)) return false;
    const int ix = int(x), iy = int(y);
    const float* taps = plane + size_t(iy) * W + ix;
    *out = mix(mix(taps[0], taps[1], x - ix), mix(taps[W], taps[W + 1], x - ix), y - iy);
    return std::isfinite(*out);
  };
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t i = size_t(y) * w + x;
      if (!(raw[i] < clip)) continue;
      const int c = (x & 1) + (y & 1);
      const float* plane = image + size_t(c) * H * W;
      float sum = 0;
      bool valid = true;
      for (int oy = 0; oy < scale && valid; ++oy)
        for (int ox = 0; ox < scale && valid; ++ox) {
          float value = 0;
          valid = sample(plane, x + (ox + 0.5f) / scale, y + (oy + 0.5f) / scale, &value);
          sum += value;
        }
      if (valid) {
        stats->ho_r[i] = sum / float(scale * scale) - raw[i];
        stats->ho_valid[i] = 1.0f;
      }
    }
}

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

Solver::Solver(Gpu* gpu) : gpu_(gpu), lite_(gpu) { ok_ = lite_.ok(); }
Solver::~Solver() = default;
std::string Solver::profileNames() const { return lite_.profileNames(); }

struct PendingTile {
  SolveParams prm;
  std::vector<float> z, xd, nscale, delta;
  bool dct = false, prior_ok = false, done_sync = false, npu_denoise = false, v2_final = false;
  LiteParams dct_fallback;
  int H = 0, W = 0;
  double t0 = 0.0;
  SolveStats S;
  std::vector<float> x_sync;   // finished in Begin (motion look reads the frames buffer)
  std::vector<float> holdout_raw, holdout_local;
  std::array<float, 6> holdout_affine{};
  std::future<void> prior;
  PriorStats pst; std::string perr;
};
// Wait for the tile's NPU prior (if started) and apply its correction to the DCT-cleaned copy too.
bool waitPrior(PendingTile& T, LiteSolver& solver) {
  if (!T.prior.valid()) return true;
  const double tw = now_ms();
  T.prior.wait();
  T.prior = std::future<void>();
  const double waited = now_ms() - tw;
  if (T.prior_ok) {
    if (T.npu_denoise) {
      T.S.prior_ms += T.pst.ms;
      ++T.S.prior_calls;
    }
    if (T.dct && T.xd.size() == T.z.size()) for (size_t i = 0; i < T.z.size(); ++i) T.xd[i] = std::max(T.xd[i] + T.delta[i], 0.0f);
    if (std::getenv("LKRL_PRIOR_LOG")) std::fprintf(stderr, "lkr-lite prior: %dx%d on %s %.1f ms (waited %.1f ms)\n", T.W, T.H, T.pst.device.c_str(), T.pst.ms, waited);
  } else {
    std::fprintf(stderr, "lkr-lite prior skipped: %s\n", T.perr.c_str());
    if (T.npu_denoise && T.dct_fallback.dct) {
      LiteStats fallback;
      std::string err;
      if (!solver.denoiseDct(T.z, T.H, T.W, T.dct_fallback, &T.nscale, &T.xd, &fallback, &err)) {
        std::fprintf(stderr, "lkr-lite DCT fallback failed: %s\n", err.c_str());
        return false;
      }
      T.S.prior_ms += fallback.ms_prior;
      T.S.prior_calls += fallback.prior_calls;
      T.S.submits += fallback.submits;
    }
  }
  return true;
}

void PendingDeleter::operator()(PendingTile* p) const {
  if (p && p->prior.valid()) p->prior.wait();
  delete p;
}

bool Solver::solve(const float* frames, int K, int h, int w, float* p, const SolveParams& prm,
                   const PriorFn& prior, std::vector<float>* x_out, SolveStats* st) {
  PendingPtr pend;
  if (!solveBegin(frames, K, h, w, p, prm, prior, &pend)) return false;
  return solveEnd(&pend, x_out, st);
}

bool Solver::solveBegin(const float* frames, int Kall, int h, int w, float* p, const SolveParams& requested,
                        const PriorFn& requested_prior, PendingPtr* pend) {
  const double t0 = now_ms();
  pend->reset(new PendingTile);
  PendingTile& T = **pend;
  T.prm = requested;
  if (T.prm.no_prior) {
    T.prm.dct_prior = false;
    T.prm.notch = false;
    T.prm.grain = 0.0f;
    T.prm.fallback_chroma = 0.0f;
    T.prm.shadow_chroma = 0.0f;
  }
  const SolveParams& prm = T.prm;
  const PriorFn prior = prm.no_prior ? PriorFn{} : requested_prior;
  T.t0 = t0;
  SolveStats& S = T.S;
  S = SolveStats{};
  if (prm.dct_prior && prm.dct_aperture > 0) {
    std::fprintf(stderr, "lkr-lite: only the plain DCT prior is implemented\n");
    return false;
  }
  const int K = prm.holdout ? Kall - 1 : Kall;   // the held-out frame never enters the merge
  if (K < 1) return false;
  LiteParams lp;
  lp.s = prm.s;
  lp.direct_rgb = prm.direct_rgb;
  lp.start_ref = prm.start_ref;
  if (lp.direct_rgb) lp.chroma_from_avg = 0;
  lp.debug_prefix = prm.debug_prefix;
  lp.dense_field_path = prm.dense_field_path;
  lp.noise_a = prm.noise_a;
  lp.unet_gain = prm.unet_gain;
  lp.noise_b = prm.noise_b;
  lp.clip = prm.clip;
  if (int(prm.exposure.size()) == K) lp.exposure = prm.exposure;
  else if (prm.holdout && int(prm.exposure.size()) == Kall)   // held-out frame last: merge the others' exposures
    lp.exposure.assign(prm.exposure.begin(), prm.exposure.begin() + K);
  lp.robust_k = prm.robust ? prm.robust_k : 0.0f;
  lp.robust_pow = prm.robust_pow;
  lp.robust_tau = prm.robust_tau;
  lp.robust_spread = prm.robust_spread;
  lp.guide = prm.guide_confidence;
  lp.guide_residual = prm.guide_residual;
  const bool denoise = !prm.no_prior && !prior && (prm.npu_denoise || NpuDenoiseEnabled());
  lp.prior_gpu = !prm.no_prior && !prior && !denoise && PriorEnabled() && !PriorNpuAvailable();   // Network on, no NPU: Vulkan fallback in the solver
  lp.robust = prm.robust;
  lp.temporal_k = prm.temporal_k; lp.temporal_tau = prm.temporal_tau; lp.temporal_detail = prm.temporal_detail;
  lp.temporal_dark_wide = prm.temporal_dark_wide; lp.temporal_dark_level = prm.temporal_dark_level;
  if (const char* v = std::getenv("LKRL_WONCE")) lp.lkr_weights_once = std::atoi(v) != 0;
  if (const char* v = std::getenv("LKRL_LKRW")) lp.lkr_weights = std::atoi(v) != 0;
  lp.local_lambda = prm.local_lambda;   // MergeFull already applied the noise scaling
  lp.local_floor = prm.local_floor;
  lp.align2 = prm.align2;
  lp.local_fine = prm.local_block == 16 && !prm.holdout ? prm.local_fine : nullptr;
  lp.fine_allowed = prm.local_block == 16 && !prm.holdout;
  lp.support_step = prm.support_step;
  lp.auto_local_lambda = false;
  lp.profile = gpu_->profiling();
  // Research overrides (desktop A/B): LKRL_SCHEDULE, LKRL_COV_FLOOR, LKRL_DAMP, LKRL_MHC.
  if (const char* v = std::getenv("LKRL_SCHEDULE")) lp.schedule = v;
  if (const char* v = std::getenv("LKRL_STEPS")) lp.lkr_steps = float(std::atof(v));   // total over the schedule
  if (const char* v = std::getenv("LKRL_L")) lp.lkr_l = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_DAMP")) lp.jacobi_damp = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_MHC")) lp.mhc_mix = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_COVR")) lp.cov_smooth = std::atoi(v);
  if (const char* v = std::getenv("LKRL_GMODE")) lp.guide_mode = std::atoi(v);
  // DCT prior: one x-step on the final z at LK-R's last-iteration level (sigma_end * prior_gain).
  if (const char* v = std::getenv("LKRL_CAVG")) lp.chroma_from_avg = std::atoi(v);
  // DCT look (2026-11-17, one pass at the end on the merged noise):
  //  - always (base look): colour noise removed everywhere, following the measured merged noise
  //    (k dct_chroma = 2: no edge bleeding; strong only where colour noise is visible);
  //  - dct_prior ("DCT denoise" on): + noise-following luma: shadows keep at most dct_grain x
  //    mid-grey's relative grain, mid-tones / highlights untouched. Off = luma unchanged (DCT round trip, ~1e-7).
  //  --fallback 0 / LKRL_FB=0 = no DCT pass at all. LK-R's old full-image x-step is gone (no gain vs truth).
  const char* fb = std::getenv("LKRL_FB");
  // In-loop UNet (UnetDefaultOn, 2026-12-05) replaces the DCT pass: no DCT unless LKRL_FB=1 asks for it.
  bool unet_on = UnetDefaultOn(prm.s);
  if (unet_on) UnetReleaseOther(prm.s);   // one NPU model resident during the merge + develop
  if (!prm.no_prior && !prior && (fb ? std::atoi(fb) != 0 : !unet_on && prm.dct_fallback && (denoise || !lp.direct_rgb || prm.dct_prior))) {
    lp.dct = true; lp.dct_fallback = true; lp.dct_chroma_all = true;
    lp.dct_sigma = prm.sigma_noise / std::sqrt(float(K));
  }
  lp.dct_chroma = prm.dct_chroma;
  lp.dct_dark_level = prm.dct_dark_level; lp.dct_dark_cap = 1.0f; lp.dct_dark_luma = prm.dct_dark_luma;
  for (int c = 0; c < 3; ++c) lp.wb[c] = prm.wb[c];
  lp.dct_grain = 0.0f; lp.dct_luma = 0.0f;
  if (lp.dct && prm.dct_prior) { lp.dct_grain = prm.dct_grain; lp.dct_luma = prm.dct_luma; lp.dct_luma_floor = prm.dct_luma_floor; lp.dct_luma_cap = prm.dct_luma_cap; }
  lp.dct_grain_rel = prm.dct_grain_rel; lp.dct_grain_rho = prm.dct_grain_rho; lp.dct_chroma_norm = prm.dct_chroma_norm; lp.dct_grain_tilt = prm.dct_grain_tilt; lp.dct_grain_sub = prm.dct_grain_sub;
  if (const char* v = std::getenv("LKRL_GSUB")) lp.dct_grain_sub = float(std::atof(v));
  lp.dct_wiener = lp.dct ? prm.dct_wiener : 0.0f;
  if (const char* v = std::getenv("LKRL_WIEN")) lp.dct_wiener = lp.dct ? float(std::atof(v)) : 0.0f;
  if (const char* v = std::getenv("LKRL_GTILT")) lp.dct_grain_tilt = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_GREL")) lp.dct_grain_rel = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_GRHO")) lp.dct_grain_rho = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_CNORM")) lp.dct_chroma_norm = std::atoi(v) != 0;
  if (const char* v = std::getenv("LKRL_LCAP")) lp.dct_luma_cap = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_LFLOOR")) lp.dct_luma_floor = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_GRAIN")) lp.dct_grain = float(std::atof(v));
  if (lp.dct_grain > 0.0f && lp.dct_luma <= 0.0f) lp.dct_luma = prm.dct_luma;
  // Grain evening (with LKRL_EVEN, solver denoiseDct): luma is shrunk too, but only by the noise above the clean
  // neighbours' level (lost / few-frame areas), at k = 1. LKRL_EVEN=0 or LKRL_DLUMA override.
  if (lp.dct && lp.dct_fallback && lp.dct_luma <= 0.0f && !(std::getenv("LKRL_EVEN") && std::getenv("LKRL_EVEN")[0] == '0'))
    lp.dct_luma = 1.0f;
  if (const char* v = std::getenv("LKRL_DSIG")) lp.dct_sigma *= float(std::atof(v));
  if (const char* v = std::getenv("LKRL_DLUMA")) lp.dct_luma = float(std::atof(v));
  if (const char* v = std::getenv("LKRL_DCHROMA")) lp.dct_chroma = float(std::atof(v));
  if (denoise && !unet_on && PriorNpuAvailable(true)) {   // the old packed post-fit denoiser: not with the UNet
    std::string prewarm_error;
    T.npu_denoise = PriorPrewarm(prm.s * h, prm.s * w, &prewarm_error, true);
    if (T.npu_denoise) {
      T.dct_fallback = lp;
      lp.dct = false;
      // The post-fit denoiser recovers shadow noise with fewer data updates.
      // Keep explicit schedules and the existing HDR fit.
      if (lp.schedule.empty() && lp.exposure.empty()) {
        if (lp.s == 1) lp.schedule = "GJJ";
        if (lp.s == 2) lp.schedule = "GGGJJJJJJ";
      }
    } else if (std::getenv("LKRL_PRIOR_LOG")) {
      std::fprintf(stderr, "lkr-lite NPU denoiser unavailable: %s\n", prewarm_error.c_str());
    }
  }
  std::vector<float> pv(p, p + size_t(K) * 6), dloc;
  const int nb = ((w + 15) / 16) * ((h + 15) / 16);
  if (prm.local_init && prm.local_block > 0) dloc.assign(prm.local_init, prm.local_init + size_t(K) * nb * 2);
  std::vector<float> z, xd;
  LiteStats ls;
  std::string err;
  std::vector<float> nscale, rr, wt;
  // Motion look is off in Lite (2026-11-14: with the hybrid merge + lost-frames cleanup it changed real
  // images by ~0.01 / 255 on average and cost CPU time); LKRL_MLOOK=1 restores it for comparisons.
  static const bool mlook = std::getenv("LKRL_MLOOK") && std::atoi(std::getenv("LKRL_MLOOK")) != 0;
  const bool msmooth = !prm.no_prior && mlook && prm.motion_smooth > 0.0f && prm.robust && prm.noise_b > 0 && K > 1 && !prm.holdout;
  // Few-frame fallback (RefFallback): LKRL_FB_REF=lo,hi (0 = off). Default at 2x+ (1x keeps its own samples:
  // no box inversion to undo): lo 1, hi = 0.45 x the full burst's information 1 + sum e_k, within 3..6
  // (MFSR uses Neff 1..3; 33TJ's half-merged hair at I ~3.4 still showed worm speckle, so a bracket with
  // I_full 13 goes to 6, an 8-frame burst to 3.6).
  float ifull = 1.0f;
  for (int k = 1; k < K; ++k) ifull += int(lp.exposure.size()) == K ? std::max(lp.exposure[size_t(k)], 1e-3f) : 1.0f;
  float fb_lo = 1.0f, fb_hi = prm.s >= 2 ? std::clamp(0.45f * ifull, 3.0f, 6.0f) : 0.0f;
  if (const char* v = std::getenv("LKRL_FB_REF")) {
    fb_lo = 0; fb_hi = 0;
    if (std::sscanf(v, "%f,%f", &fb_lo, &fb_hi) != 2) fb_hi = 0;
  }
  bool reffb = fb_hi > fb_lo && K > 1;
  StageLap lap;
  bool v2 = false;   // LK-R Lite v2 hook (SetTileSolverHook): its z is final
  std::vector<float> xfin;   // v2 finished the tile itself (TileSolveArgs::x_final)
  if (const TileSolverHook hk = g_tile_hook.load()) {
    bool declined = false;
    TileSolveArgs ta{gpu_, frames, K, h, w, pv.data(), &prm};
    ta.x_final = &xfin;
    // LKRV2_LITEFIX=0: v2 tiles without Lite's few-frame fallback / lost-frame chroma / noise map (A/B)
    static const bool litefix = !(std::getenv("LKRV2_LITEFIX") && std::getenv("LKRV2_LITEFIX")[0] == '0');
    if (hk(ta, &z, litefix ? &wt : nullptr, &declined, &err)) {
      lap(StageMs::kHook);
      v2 = true; unet_on = false; T.npu_denoise = false;
      if (!xfin.empty()) { reffb = false; lp.dct = false; }
      else if (!litefix || wt.size() != size_t(K) * h * w) { reffb = false; wt.clear(); }
      else if (!bracketed_tile(lp.exposure)) {   // noise map as the Lite solve's: ns = sqrt(0.8 / kept fraction)
        const int Hs = prm.s * h, Ws = prm.s * w;
        const size_t hw = size_t(h) * w;
        nscale.assign(size_t(Hs) * Ws, 1.0f);
        for (int Y = 0; Y < Hs; ++Y)
          for (int X = 0; X < Ws; ++X) {
            const size_t i = size_t(Y / prm.s) * w + X / prm.s;
            double kept = 1.0;
            for (int k = 1; k < K; ++k) kept += wt[size_t(k) * hw + i];
            const float rho = float(std::min(kept / K, 1.0));
            nscale[size_t(Y) * Ws + X] = std::min(std::sqrt(std::max(0.8f / std::max(rho, 1e-3f), 1.0f)), std::sqrt(float(K)));
          }
      } else {   // exposure bracket, as the Lite solve's hdr branch (2026-12-16: HDR1-3 v2 chroma 4x Lite without it):
                 // merged information = sum_k wt_k (kept x e_k^2 / max e^2) x max e^2 over the usable (unclipped)
                 // samples; ns = sqrt(0.8 / inf), below 1 where the long frame cleans the shadows
        const int Hs = prm.s * h, Ws = prm.s * w;
        const size_t hw = size_t(h) * w;
        float fmax = 1.0f;
        for (float e : lp.exposure) fmax = std::max(fmax, e * e / (lp.exposure[0] * lp.exposure[0]));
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
      // LKRV2_POSTDCT=1 (diagnostic, 2026-12-15 category gate): Lite's DCT denoiser on the v2 fit, as after RefFallback
      static const bool postdct = std::getenv("LKRV2_POSTDCT") && std::getenv("LKRV2_POSTDCT")[0] == '1';
      if (!xfin.empty()) {}
      else if (!(postdct && lp.dct)) lp.dct = false;
      else if (!lite_.denoiseDct(z, prm.s * h, prm.s * w, lp, nullptr, &xd, &ls, &err)) {
        std::fprintf(stderr, "lkr-lite: %s\n", err.c_str());
        return false;
      }
    } else if (!declined) {
      std::fprintf(stderr, "lkr-v2: %s\n", err.c_str());
      return false;
    }
  }
  if (!v2 && !lite_.solve(frames, K, h, w, pv, dloc, lp, &z, &ls, &err, &nscale, msmooth ? &rr : nullptr,
                          (msmooth || prm.debug_maps || reffb) ? &wt : nullptr, (lp.dct && !reffb) ? &xd : nullptr)) {
    std::fprintf(stderr, "lkr-lite: %s\n", err.c_str());
    return false;
  }
  lap(StageMs::kNoise);
  if (reffb) {
    RefFallback(frames, h, w, prm.s, wt, K, lp.exposure, fb_lo, fb_hi, lp.noise_a, lp.noise_b, &z, &nscale);
    if (lp.dct && !lite_.denoiseDct(z, prm.s * h, prm.s * w, lp, nscale.empty() ? nullptr : &nscale, &xd, &ls, &err)) {
      std::fprintf(stderr, "lkr-lite: %s\n", err.c_str());
      return false;
    }
  }
  lap(StageMs::kRefFb);
  std::copy(pv.begin(), pv.end(), p);
  // Colour sanity of the GPU solve (Adreno 650 pink LK-R, 2026-12-02: a saved DNG had green at 0.1x of
  // R/B in every tile while the finish check stayed quiet, so the solve itself broke). The solve keeps
  // each channel's mean: compare the solved tile with the reference frame's own RGGB site means and,
  // when a channel is off by more than 3x (the broken solve was 10x; lamps and edges move tile means
  // by up to ~2x legitimately), log it and rescale that channel to the raw mean.
  {
    const int Hs = prm.s * h, Ws = prm.s * w;
    const size_t hrp = size_t(Hs) * Ws;
    // Real HDR brackets (exposures spread past 1.4x): the reference raw is not in output units; skip.
    // Ordinary bursts carry per-frame brightness factors within a few % of the reference's 1.
    float emin = 1.0f, emax = 1.0f;
    for (float e : lp.exposure) { emin = std::min(emin, e); emax = std::max(emax, e); }
    const bool bracketed = !(emin > 0.0f) || emax > 1.4f * emin;
    if (z.size() == 3 * hrp && !bracketed && xfin.empty()) {
      // Same 2x2 cells on both sides: a cell counts only when all four raw samples and the solved
      // pixel at its corner are below the clip. Separate masks (raw per site, solved per pixel) let the
      // unclipped blue sites around warm lamps into the raw mean only: a false "blue lost" and a whole
      // tile pushed blue (bathroom lamps, 2026-12-03).
      double raw[3]{}, sol[3]{};
      size_t nraw[3]{}, nsol = 0;
      const float cl = 0.95f * prm.clip;
      // Block CFA (Quad / 4x4): the frames hold the sensor's own samples, whose 2x2 cells are one colour;
      // RGGB means from them come out equal and flagged real blue as "lost" (X9U crop lenses, purple
      // tiles, 2026-12-09). The Bayer view (start_ref) has the RGGB layout this check reads.
      const float* const gref = prm.start_ref ? prm.start_ref : frames;
      for (int i = 0; i + 1 < h; i += 2)
        for (int j = 0; j + 1 < w; j += 2) {
          const float* r0 = gref + size_t(i) * w + j;
          const float* r1 = r0 + w;
          if (!(r0[0] < cl && r0[1] < cl && r1[0] < cl && r1[1] < cl)) continue;
          const size_t q = size_t(i) * prm.s * Ws + size_t(j) * prm.s;
          if (!(z[q] < cl && z[hrp + q] < cl && z[2 * hrp + q] < cl)) continue;
          raw[0] += r0[0]; raw[1] += 0.5 * (r0[1] + r1[0]); raw[2] += r1[1];
          for (int c = 0; c < 3; ++c) sol[c] += z[c * hrp + q];
          ++nsol;
        }
      nraw[0] = nraw[1] = nraw[2] = nsol;
      bool bad = false;
      float gain[3] = {1.0f, 1.0f, 1.0f};
      for (int c = 0; c < 3; ++c) {
        if (!nraw[c] || !nsol) continue;
        raw[c] /= nraw[c];
        sol[c] /= nsol;
        if (!std::isfinite(sol[c])) { bad = true; continue; }
        if (raw[c] < 0.002 * prm.clip) continue;   // too dark for a stable ratio
        const double r = sol[c] / raw[c];
        if (r > 3.0 || r < 1.0 / 3.0) { bad = true; if (sol[c] > 1e-6) gain[c] = float(raw[c] / sol[c]); }
      }
      static std::atomic<int> logged{0};
      if (bad || logged.fetch_add(1) < 2) {
        LKRA_LOG("solve colour %s: raw RGGB means %.4f %.4f %.4f, solved %.4f %.4f %.4f%s",
                 bad ? "BROKEN" : "ok", raw[0], raw[1], raw[2], sol[0], sol[1], sol[2],
                 bad ? ", channel gains applied" : "");
      }
      if (bad) {
        for (std::vector<float>* v : {&z, &xd})
          if (v->size() == 3 * hrp)
            for (int c = 0; c < 3; ++c)
              for (size_t i = 0; i < hrp; ++i) {
                float& q = (*v)[c * hrp + i];
                q = std::isfinite(q) ? q * gain[c] : float(raw[c]);
              }
      }
    }
  }
  lap(StageMs::kColour);
  {
    static const bool lostc = !(std::getenv("LKRL_LOSTC") && std::getenv("LKRL_LOSTC")[0] == '0');
    if (lostc && (unet_on || v2) && !lp.dct && !nscale.empty() && xfin.empty())
      LostFrameChroma(z, nscale, prm.s * h, prm.s * w, prm.s, lp.noise_a, lp.noise_b, K);
  }
  lap(StageMs::kLostChroma);
  if (prm.holdout) {
    const size_t pixels = size_t(h) * w;
    T.holdout_raw.assign(frames + K * pixels, frames + Kall * pixels);
    std::copy_n(p + size_t(K) * 6, 6, T.holdout_affine.begin());
    if (prm.local_init && prm.local_block == 16) {
      const float* local = prm.local_init + size_t(K) * nb * 2;
      T.holdout_local.assign(local, local + size_t(nb) * 2);
    }
  }
  // Self-supervised training data (research/prior/selfsup): in holdout mode with tracing, also save the
  // held-out frame's raw tile and its motion to the reference (front-end affine + 16 px block offsets),
  // so the merged image can be re-sampled at that frame's positions and Bayer pattern.
  const std::string& hpre = prm.dump_prefix.empty() ? prm.debug_prefix : prm.dump_prefix;
  if (prm.holdout && !hpre.empty() && Kall > K) {
    auto dump = [&](const char* tag, const void* d, size_t bytes) {
      if (FILE* f = std::fopen((hpre + "-" + tag).c_str(), "wb")) { std::fwrite(d, 1, bytes, f); std::fclose(f); }
    };
    dump("holdout-raw.f32", frames + size_t(K) * h * w, size_t(h) * w * 4);
    dump("holdout-affine.f32", p + size_t(K) * 6, 6 * 4);
    const int nbh = ((w + 15) / 16) * ((h + 15) / 16);
    if (prm.local_init && prm.local_block == 16) dump("holdout-local.f32", prm.local_init + size_t(K) * nbh * 2, size_t(nbh) * 2 * 4);
    const int32_t meta[4] = {h, w, prm.s, prm.local_init ? 16 : 0};
    dump("holdout-meta.i32", meta, sizeof(meta));
  }
  S.gpu_ms = ls.ms_total - ls.ms_host;
  S.submits = ls.submits;
  S.prior_ms = ls.ms_prior;
  S.prior_calls = ls.prior_calls;
  const int H = prm.s * h, W = prm.s * w;
  // Learned post-fit prior (opt-in, LKRL_PRIOR=1 / debug.lkr.prior=1): corrects Lite's merged image before
  // finishing, on the NPU only (lkrl_prior.cpp). Started asynchronously here: the caller fits its next
  // tile on the GPU meanwhile, solveEnd waits. With the DCT cleanup, its output gets the same correction.
  T.dct = lp.dct; T.H = H; T.W = W;
  T.z = std::move(z); T.xd = std::move(xd); T.nscale = std::move(nscale);
  if (const char* dump = std::getenv("LKRL_DUMP_NS")) {   // diagnostics: noise map handed to FinishLook
    FILE* f = std::fopen(dump, "wb");
    if (f) { std::fwrite(T.nscale.data(), 4, T.nscale.size(), f); std::fclose(f); }
  }
  if (prm.debug_maps && wt.size() == size_t(K) * h * w) {   // plane 0 = effective frames, as LK-R
    S.dbg.assign(size_t(kDebugMaps) * H * W, 0.0f);
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        const int i = std::min(Y / prm.s, h - 1), j = std::min(X / prm.s, w - 1);
        float eff = 1.0f, inf = 1.0f, fm = 1.0f;
        for (float e : lp.exposure) fm = std::max(fm, e * e);
        for (int k = 1; k < K; ++k) {
          const float wk = wt[(size_t(k) * h + i) * w + j];
          const float ek = int(lp.exposure.size()) == K ? std::max(lp.exposure[size_t(k)], 1e-3f) : 1.0f;
          eff += wk;
          inf += std::min(wk * fm / (ek * ek), 1.0f) * ek;
        }
        S.dbg[size_t(Y) * W + X] = eff;
        S.dbg[size_t(H) * W + size_t(Y) * W + X] = inf;   // plane 1: information in reference frames (RefFallback's I)
      }
  }
  if (prior && !v2) {
    const double started = now_ms();
    T.xd.resize(T.z.size());
    if (!prior(T.z.data(), T.xd.data(), H, W, prm.sigma_end * prm.prior_gain,
               T.nscale.empty() ? nullptr : T.nscale.data())) {
      std::fprintf(stderr, "lkr-lite: external prior failed\n");
      return false;
    }
    S.prior_ms += now_ms() - started;
    ++S.prior_calls;
  } else if (!v2 && (T.npu_denoise || (!prm.no_prior && !denoise && PriorEnabled() && PriorNpuAvailable()))) {
    PendingTile* tp = &T;
    if (tp->dct) tp->delta.assign(tp->z.size(), 0.0f);
    tp->prior = std::async(std::launch::async, [tp]() {
      tp->prior_ok = PriorApply(tp->z.data(), tp->H, tp->W, tp->prm.noise_a, tp->dct ? tp->delta.data() : nullptr, &tp->pst, &tp->perr, tp->npu_denoise);
    });
  }
  if (!xfin.empty()) {   // v2 finished it: solveEnd hands it out as is
    T.x_sync = std::move(xfin);
    T.done_sync = true;
    T.v2_final = true;
  } else if (msmooth) {   // motion look reads the frames buffer, which the caller reuses: do it now (before finishing)
    if (!waitPrior(T, lite_)) return false;
    T.x_sync = T.xd.empty() ? T.z : T.xd;
    MotionLook(frames, K, h, w, rr.data(), wt.data(), pv.data(), dloc.data(), prm, T.z.data(), T.x_sync.data());
    T.done_sync = true;   // solveEnd: x = x_sync, then finishing
  }
  return true;
}

bool Solver::solveEnd(PendingPtr* pend, std::vector<float>* x_out, SolveStats* st) {
  PendingTile& T = **pend;
  const SolveParams& prm = T.prm;
  SolveStats local;
  SolveStats& S = st ? *st : local;
  const int H = T.H, W = T.W;
  if (!waitPrior(T, lite_)) return false;
  std::vector<float>& z = T.z;
  if (T.done_sync) *x_out = std::move(T.x_sync);
  else if (!T.xd.empty()) *x_out = std::move(T.xd); else *x_out = z;   // no prior: x = z (LK-R 'none')
  const double tf = now_ms();
  if (!T.v2_final) {
  // GPU finish for the default options (fallback_chroma / shadow stay on the CPU path); LKRL_FIN_CPU=1.
  static const bool fin_cpu = std::getenv("LKRL_FIN_CPU") != nullptr;
  bool fin_done = false;
  if (!fin_cpu && prm.fallback_chroma <= 0.0f) {
    LiteSolver::FinishArgs fa{{prm.wb[0], prm.wb[1], prm.wb[2]}, prm.clip, prm.grain, prm.equalize_strength,
                              prm.notch, prm.highlight_desat, {prm.hl_ratio[0], prm.hl_ratio[1], prm.hl_ratio[2]},
                              prm.highlight_desat && prm.highlight_recovery &&
                                  !(std::getenv("LKRL_HL_REC") && std::getenv("LKRL_HL_REC")[0] == '0')};
    std::string ferr;
    const size_t pixels = size_t(H) * W;
    const std::vector<float> x_solved = *x_out;
    fin_done = lite_.finish(z.data(), x_out, H, W, fa, T.nscale.empty() ? nullptr : &T.nscale, &ferr);
    if (!fin_done) {
      LKRA_LOG("finish: GPU failed (%s), CPU path", ferr.c_str());
    } else {
      // The tile is planar RGB. Check each channel using pixels below the
      // highlight ramp, where the finish should preserve the overall colour.
      std::array<double, 3> before{}, after{};
      size_t count = 0;
      bool finite = true;
      for (int y = 0; y < H; y += 7)
        for (int x = 0; x < W; x += 5) {
          const size_t i = size_t(y) * W + x;
          bool highlight = false;
          for (int c = 0; c < 3; ++c) {
            finite &= std::isfinite((*x_out)[c * pixels + i]);
            highlight |= x_solved[c * pixels + i] >= 0.85f * prm.clip;
          }
          if (highlight) continue;
          ++count;
          for (int c = 0; c < 3; ++c) {
            before[c] += x_solved[c * pixels + i];
            after[c] += (*x_out)[c * pixels + i];
          }
        }
      fin_done = finite;
      const double n = std::max(size_t{1}, count);
      for (int c = 0; c < 3; ++c) {
        before[c] /= n;
        after[c] /= n;
        fin_done &= std::abs(after[c] - before[c]) <= 0.005 + 0.25 * std::abs(before[c]);
      }
      if (!fin_done)
        LKRA_LOG("finish: RGB means %.4f %.4f %.4f -> %.4f %.4f %.4f, CPU path",
                 before[0], before[1], before[2], after[0], after[1], after[2]);
    }
    if (!fin_done) *x_out = x_solved;
  } else {
    LKRA_LOG("finish: CPU path (%s)", fin_cpu ? "LKRL_FIN_CPU" : "fallback chroma");
  }
  if (!fin_done) FinishLook(z.data(), x_out->data(), H, W, prm, T.nscale.empty() ? nullptr : T.nscale.data(), nullptr);
  // HDR bracket (2026-12-06): the finish's Bayer-period notches (5 x 5 B3 demodulation, CPU and GPU twins) ring
  // at a recovered lamp edge (~25x the reference clip): a 1 px black dotted outline round bulbs (Hdr.zip). Next to
  // such an edge no channel goes below the darkest of the solved image's 3 x 3. Normal merges untouched.
  // Normal merges (2026-12-06, synthetic dark bars on a bright wall, HDR off): the same notches ring at any very
  // high-contrast edge (> 16:1 within 5 x 5): magenta / dark fringe. Same floor there. LKRL_DERING=0: off.
  const bool hdr_br = std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; });
  if (!hdr_br && !(std::getenv("LKRL_DERING") && std::getenv("LKRL_DERING")[0] == '0')) {
    const size_t HW = size_t(H) * W;
    float* xo = x_out->data();
    std::vector<float> zl(HW);
    for (size_t q = 0; q < HW; ++q) zl[q] = std::min({z[q], z[HW + q], z[2 * HW + q]});
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        float zmax = 0.0f, zmin = 1e30f;
        for (int dy = -2; dy <= 2; ++dy)
          for (int dx = -2; dx <= 2; ++dx) {
            const size_t r = size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1);
            zmax = std::max(zmax, z[HW + r]); zmin = std::min(zmin, zl[r]);
          }
        if (zmax < 0.05f * prm.clip || zmax <= 16.0f * std::max(zmin, 1e-4f * prm.clip)) continue;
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
  }   // !T.v2_final
  if (!T.holdout_raw.empty()) {
    ScoreHoldout(x_out->data(), H / prm.s, W / prm.s, prm.s, prm.clip, T.holdout_raw,
                 T.holdout_affine, T.holdout_local, &T.S);
  }
  T.S.finish_ms = now_ms() - tf;
  T.S.total_ms = now_ms() - T.t0;
  S = std::move(T.S);
  pend->reset();
  return true;
}

}  // namespace lkrl

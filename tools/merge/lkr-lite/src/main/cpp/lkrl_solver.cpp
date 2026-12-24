// SPDX-License-Identifier: Apache-2.0
#include "lkrl_solver.h"
#include "lkrl_prior.h"
#include "lkrl_unet.h"

#include <algorithm>
#include <fstream>
#include <chrono>
#include <array>
#include <atomic>
#include <thread>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <deque>

#ifdef __ANDROID__
#include <android/log.h>
#endif

#include "lkrl_image.h"
#include "lkrl_mhc.h"

namespace lkrl {
static std::atomic<float> g_unet_mu{-1.0f};
void SetUnetStrength(float mu) { g_unet_mu.store(mu); }

namespace spv {
static const uint32_t local_search[] = {
#include "local_search.inc"
};
static const uint32_t resid[] = {
#include "resid.inc"
};
static const uint32_t werr[] = {
#include "werr.inc"
};
static const uint32_t wavg[] = {
#include "wavg.inc"
};
static const uint32_t wminh[] = {
#include "wminh.inc"
};
static const uint32_t wminv[] = {
#include "wminv.inc"
};
static const uint32_t adj[] = {
#include "adj.inc"
};
static const uint32_t nes[] = {
#include "nes.inc"
};
static const uint32_t ne_apply[] = {
#include "ne_apply.inc"
};
static const uint32_t ne_zupd[] = {
#include "ne_zupd.inc"
};

static const uint32_t adj_s1[] = {   // adj.comp built per scale (ADJ_SCALE): fewer registers at 1x
#include "adj_s1.inc"
};
static const uint32_t adj_s2[] = {
#include "adj_s2.inc"
};
static const uint32_t hqs[] = {
#include "hqs.inc"
};
static const uint32_t unet_pack[] = {
#include "unet_pack.inc"
};
static const uint32_t unet_unpack[] = {
#include "unet_unpack.inc"
};
static const uint32_t unet_conv[] = {
#include "unet_conv.inc"
};
static const uint32_t unet_conv_safe[] = {
#include "unet_conv_safe.inc"
};
static const uint32_t wnet_floor[] = {
#include "wnet_floor.inc"
};
static const uint32_t wnet_feat[] = {
#include "wnet_feat.inc"
};
static const uint32_t zupd[] = {
#include "zupd.inc"
};

// fp16 (round to nearest even) and the unet_conv.comp weight packing: w [co][tap][ci] -> [co / 8][tap][ci / 8][j] uvec4
// (4 fp16 input pairs of output j), appended to wq (uint32).
static uint32_t F2H(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sg = (x >> 16) & 0x8000u; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
  if (e <= 0) { if (e < -10) return sg; m |= 0x800000u; const int sh = 14 - e; uint32_t h = m >> sh; if ((m >> (sh - 1)) & 1u) h += ((m & ((1u << (sh - 1)) - 1)) || (h & 1u)) ? 1u : 0u; return sg | h; }
  if (e >= 31) return sg | 0x7c00u;
  uint32_t h = sg | uint32_t(e) << 10 | (m >> 13);
  if ((m & 0x1000u) && ((m & 0x2fffu) != 0)) ++h;
  return h;
}
// UNet noise-map scale (LKRL_UNET_SIGMA overrides). 1x: 1.2 (unet_1x). 2x: 0.5 in daylight, up to 0.8 as the read-noise
// floor rises (dark / high gain): 2026-12-05 synthetic 2x night +0.6 dB, night_motion +0.25 at 0.8, while shot-noise-only
// aliasing scenes (fence) lose up to 4 dB when pushed: read noise b, not a, tells them apart.
static float UnetSigmaScale(int scale, double noise_b) {
  if (const char* e = std::getenv("LKRL_UNET_SIGMA")) return float(std::atof(e));
  if (lkrl::UnetModelVersion(scale) >= 2) return 1.0f;   // UNT2: trained on the true per-pixel noise (no hand factor)
  if (scale == 1) return 1.2f;
  float t = std::min(std::max((float(noise_b) - 2e-6f) / 6e-6f, 0.0f), 1.0f);
  t = t * t * (3.0f - 2.0f * t);
  return 0.5f + 0.3f * t;
}

static void PackConvF16(const float* w, int ci, int co, int nt, std::vector<uint32_t>* wq) {
  const int nbi = (ci + 7) / 8, ng = (co + 7) / 8;
  for (int g = 0; g < ng; ++g)
    for (int t = 0; t < nt; ++t)
      for (int b = 0; b < nbi; ++b)
        for (int j = 0; j < 8; ++j)
          for (int pp = 0; pp < 4; ++pp) {
            const int o = g * 8 + j, c = b * 8 + 2 * pp;
            auto W = [&](int cc) { return o < co && cc < ci ? w[(size_t(o) * nt + t) * ci + cc] : 0.0f; };
            wq->push_back(F2H(W(c)) | F2H(W(c + 1)) << 16);
          }
}
static const uint32_t edgeshift[] = {
#include "edgeshift.inc"
};
static const uint32_t cdupd[] = {
#include "cdupd.inc"
};
static const uint32_t cdrow[] = {
#include "cdrow.inc"
};
static const uint32_t le_tensor[] = {
#include "le_tensor.inc"
};
static const uint32_t le_blur[] = {
#include "le_blur.inc"
};
static const uint32_t le_apply[] = {
#include "le_apply.inc"
};
static const uint32_t dln_apply[] = {
#include "dln_apply.inc"
};
static const uint32_t axn_apply[] = {
#include "axn_apply.inc"
};
static const uint32_t gcf_apply[] = {
#include "gcf_apply.inc"
};
static const uint32_t canc_apply[] = {
#include "canc_apply.inc"
};
static const uint32_t rcd_start[] = {
#include "rcd_start.inc"
};
static const uint32_t prior_conv[] = {
#include "prior_conv.inc"
};
static const uint32_t jac[] = {
#include "jac.inc"
};
static const uint32_t jacblk[] = {
#include "jacblk.inc"
};
static const uint32_t gstats[] = {
#include "gstats.inc"
};
static const uint32_t wguide[] = {
#include "wguide.inc"
};
static const uint32_t wvalid[] = {
#include "wvalid.inc"
};
static const uint32_t kdy[] = {
#include "lkr_dct_x_y.inc"
};
static const uint32_t kdu[] = {
#include "lkr_dct_x_u.inc"
};
static const uint32_t kdv[] = {
#include "lkr_dct_x_v.inc"
};
static const uint32_t kdyuv[] = {
#include "lkr_dct_yuv.inc"
};
static const uint32_t kdyo[] = {   // previous one-block-per-invocation DCT (A/B)
#include "lkr_dct_xo_y.inc"
};
static const uint32_t kduo[] = {
#include "lkr_dct_xo_u.inc"
};
static const uint32_t kdvo[] = {
#include "lkr_dct_xo_v.inc"
};
static const uint32_t fin[] = {
#include "fin.inc"
};
static const uint32_t adj_wg[] = {
#include "adj_wg.inc"
};
static const uint32_t hyb[] = {
#include "hyb.inc"
};
static const uint32_t kresid[] = {
#include "lkr_resid.inc"
};
static const uint32_t ktdet[] = {
#include "lkr_weight_tdet.inc"
};
static const uint32_t kth[] = {
#include "lkr_weight_th.inc"
};
static const uint32_t kt[] = {
#include "lkr_weight_t.inc"
};
static const uint32_t ktv[] = {
#include "lkr_weight_tv.inc"
};
static const uint32_t ktd[] = {
#include "lkr_weight_td.inc"
};
static const uint32_t kguide[] = {
#include "lkr_weight_guide.inc"
};
static const uint32_t kminh[] = {
#include "lkr_weight_minh.inc"
};
static const uint32_t kmin[] = {
#include "lkr_weight_min.inc"
};
static const uint32_t adj_cubic[] = {
#include "adj_cubic.inc"
};
static const uint32_t jac_cubic[] = {
#include "jac_cubic.inc"
};
static const uint32_t jacblk_cubic[] = {
#include "jacblk_cubic.inc"
};
static const uint32_t lkr_resid_cubic[] = {
#include "lkr_resid_cubic.inc"
};
static const uint32_t upfine[] = {
#include "upfine.inc"
};
static const uint32_t finelk[] = {
#include "finelk.inc"
};
static const uint32_t perpix[] = {
#include "perpix.inc"
};
static const uint32_t rescue_e[] = {
#include "rescue_e.inc"
};
static const uint32_t rescue_apply[] = {
#include "rescue_apply.inc"
};
static const uint32_t solveblk[] = {
#include "solveblk.inc"
};
}  // namespace spv

namespace {
// LK-R's push block (lkr_common.glsl) for the verbatim weight shaders.
struct KPush {
  int32_t h, w, s, K;
  int32_t H, W, kOff, mode;
  float eta, mu, scale, invScale;
  float f0, f1, f2, f3;
  float rob_a, rob_b, rob_k, rob_on;
};
static_assert(sizeof(KPush) == 80, "LK-R push layout");

struct Push {
  int h, w, s, K;
  int H, W, LB, mode;
  float a, b, clip, robk;
  float tau, rpow, scale, dscale;
};
static_assert(sizeof(Push) == 64, "push block");

struct DctPush {   // = lkr_solver.cpp DctPush
  int32_t H, W, ny, nx, py, px, ixo, has_ns;
  float sigma2, lv_a, lv_b, k_y2, k_c2, wb_r, wb_g, wb_b;
  float dark_level, dark_cap, dark_luma;
  float aperture_scale, aperture_strength;
  float coherence_sigma2;
  float correlated_error;
  float grain_rel2, grain_rho;   // dct_x.glsl luma grain mode (> 0): kept relative grain^2, min kept share
  float chroma_norm;             // 1: colour thresholds in the colour channel's own noise units
  float grain_tilt;              // grain mode: coarse-vs-fine threshold tilt (log units)
  float grain_sub;               // grain mode: > 0 = detail-keeping subtraction gain, beta (dct_x.glsl)
  float wien2;                   // coloured-noise luma Wiener: k^2 (0 = off), shape at iw float offset sho
  int32_t sho;
};

// float -> IEEE half, round to nearest even (frames: normalised raw, |x| < 65504).
uint16_t ToHalf(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t e = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (((x >> 23) & 0xff) == 0xff) return uint16_t(sign | 0x7c00u | (m ? 0x200u : 0u));
  if (e >= 31) return uint16_t(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return uint16_t(sign);
    m |= 0x800000u;
    const uint32_t shift = uint32_t(14 - e);
    uint32_t hm = m >> shift;
    const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (hm & 1u))) ++hm;
    return uint16_t(sign | hm);
  }
  uint32_t h = sign | (uint32_t(e) << 10) | (m >> 13);
  const uint32_t rem = m & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
  return uint16_t(h);
}
// HDR bracket start image: the reference mosaic with its clipped samples (>= clip) filled from the
// other frames at the same scene point (inverse tile affine, same-parity Bayer sub-grid, bilinear),
// each in reference units already, weighted by its inverse noise variance a y / e + b / e^2.
// Samples no frame sees unclipped stay clipped. Only the start (demosaic) uses it; the data term
// keeps the reference's own samples.
static std::vector<float> HdrFillReference(const float* frames, int K, int h, int w, const std::vector<float>& p,
                                           const std::vector<float>& e, float clip, float na, float nb,
                                           std::vector<uint8_t>* unfilled, std::vector<float>* lower = nullptr) {
  std::vector<float> out(frames, frames + size_t(h) * w);
  // Lower bound: the reference is clipped here, so the scene is at least the reference's clip level
  // (clip x the shortest exposure, reference units). A darker sample from another frame is not this
  // scene: lamp flicker caught off by a short frame (IMG_20261120_151412_514: an LED tube at ~1 % of
  // its normal-frame level at 1/400 s) or motion. Such samples do not fill (3 sigma below 0.9 x that).
  float emin = 1.0f;
  for (float v : e) emin = std::min(emin, std::max(v, 1e-3f));
  const double ref_clip = double(clip) * emin;
  std::vector<uint8_t> nodata(size_t(h) * w, 0);
  // Full-resolution colour planes of each frame (MHC, lazily, only where the reference clipped): the fill samples
  // its CFA colour there at the frame's exact position instead of the same-colour 2 px sub-grid, so a sharp
  // lamp outline is not snapped to 2 px steps (stair-step teeth, Hdr.zip 2026-12-06). Clamped to the sub-grid
  // taps' range: no MHC ringing. LKRL_HDR_MHCFILL=0: the old sub-grid value.
  static const bool mhc_fill = !(std::getenv("LKRL_HDR_MHCFILL") && std::getenv("LKRL_HDR_MHCFILL")[0] == '0');
  std::vector<std::vector<float>> dem(static_cast<size_t>(K));
  auto demOf = [&](int k) -> const float* {
    std::vector<float>& d = dem[size_t(k)];
    if (d.empty()) { d.resize(size_t(3) * h * w); MhcCoherentRggb(frames + size_t(k) * h * w, h, w, d.data()); }
    return d.data();
  };
  for (int i = 0; i < h; ++i)
    for (int j = 0; j < w; ++j) {
      const size_t o = size_t(i) * w + j;
      if (out[o] < clip) continue;
      const bool self_clip = out[o] >= 1.015f * clip;   // clipped itself (not only the colour ring)
      double sw = 0.0, sv = 0.0;
      double clip_bound = ref_clip;   // highest lower bound from frames that saw it clipped too
      int short_seen = 0;             // SHORTEST-exposure frames that saw it CLIPPED (in the tile)
      for (int k = 1; k < K; ++k) {
        const float* A = p.data() + size_t(k) * 6;
        const double det = double(A[0]) * A[4] - double(A[1]) * A[3];
        if (std::fabs(det) < 1e-9) continue;
        const double rx = j + 0.5 - A[2], ry = i + 0.5 - A[5];   // reference point minus translation
        const double ux = (A[4] * rx - A[1] * ry) / det - 0.5, uy = (-A[3] * rx + A[0] * ry) / det - 0.5;
        const double fx = (ux - (j & 1)) * 0.5, fy = (uy - (i & 1)) * 0.5;   // same-parity sub-grid
        const int x0 = int(std::floor(fx)), y0 = int(std::floor(fy));
        const int sw2 = (w - (j & 1) + 1) / 2, sh2 = (h - (i & 1) + 1) / 2;
        if (x0 < 0 || y0 < 0 || x0 + 1 >= sw2 || y0 + 1 >= sh2) continue;
        const double ax = fx - x0, ay = fy - y0;
        const float* fk = frames + size_t(k) * h * w;
        double v = 0.0;
        bool ok = true, invalid = false;
        for (int dy = 0; dy < 2 && ok; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const float t = fk[size_t(2 * (y0 + dy) + (i & 1)) * w + 2 * (x0 + dx) + (j & 1)];
            // 1.01 x clip = a bracket sample the flicker / motion pass dropped (frames_lb): no information, NOT
            // clipped. Read as clipped it raised the bound to the -6 EV frame's clip (68x) and painted glints on a
            // shaken chrome lamp rim HDR-white (Hdr.zip 2026-12-06).
            if (t >= clip && t < 1.015f * clip) { invalid = true; ok = false; break; }
            if (!(t < clip)) { ok = false; break; }
            v += t * (dx ? ax : 1.0 - ax) * (dy ? ay : 1.0 - ay);
          }
        if (invalid) continue;
        if (!ok) {
          // Clipped in frame k as well: the scene is at least frame k's clip (reference clip / its exposure).
          // Without this, a lamp core clipped even at -6 EV fell to the reference's clip level, ~50x under its
          // neighbours recovered from the short frame: black holes in lamps (flicker, 2026-12-04 synthetic h2/h3).
          clip_bound = std::max(clip_bound, ref_clip / std::max(double(e[size_t(k)]), 1e-3));
          if (e[size_t(k)] <= emin * 1.001f) ++short_seen;
          continue;
        }
        if (mhc_fill) {
          double tlo = 1e30, thi = -1e30;
          for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx) {
              const double t = fk[size_t(2 * (y0 + dy) + (i & 1)) * w + 2 * (x0 + dx) + (j & 1)];
              tlo = std::min(tlo, t); thi = std::max(thi, t);
            }
          const int c = (i & 1) == 0 ? ((j & 1) == 0 ? 0 : 1) : ((j & 1) == 0 ? 1 : 2);   // RGGB grid
          const int X0 = int(std::floor(ux)), Y0 = int(std::floor(uy));
          if (X0 >= 0 && Y0 >= 0 && X0 + 1 < w && Y0 + 1 < h) {
            const float* P = demOf(k) + size_t(c) * h * w;
            const double bx = ux - X0, by = uy - Y0;
            const double m = (P[size_t(Y0) * w + X0] * (1 - bx) + P[size_t(Y0) * w + X0 + 1] * bx) * (1 - by) +
                             (P[size_t(Y0 + 1) * w + X0] * (1 - bx) + P[size_t(Y0 + 1) * w + X0 + 1] * bx) * by;
            if (std::isfinite(m)) v = std::clamp(m, tlo, thi);
          }
        }
        const double ek = std::max(double(e[size_t(k)]), 1e-3), yy = std::max(v, 0.0);
        // Flicker / motion rule for BRACKET frames only. A same-exposure frame darker than the reference's clip
        // is a normal burst sample (a glint only the reference caught on a moving car): skipping those left the
        // glint "unfilled" and the white fill drew white dots with dark rims (33TJ taxi, 2026-12-02).
        if (self_clip && std::fabs(ek - 1.0) > 1e-3 &&
            v < 0.9 * ref_clip - 3.0 * std::sqrt(std::max(na * yy / ek + nb / (ek * ek), 0.0))) continue;
        const double wk = (na * yy + nb) / std::max(na * yy / ek + nb / (ek * ek), 1e-20);
        sw += wk; sv += wk * v;
      }
      // Physical lower bound: the reference (and any frame that saw it clipped) proves the scene is at least
      // clip_bound. Short frames at -6 EV carry ~64x noise in reference units, so the 3-sigma test above lets
      // their low outliers through: holes in night lamps (2026-12-04 synthetic h5). Clamp, never darken.
      if (sw > 0.0) out[o] = float(self_clip ? std::max(sv / sw, clip_bound) : sv / sw);
      if (self_clip && lower) (*lower)[o] = float(clip_bound);
      // (2026-12-06) This was an `else if` of the line above, so with a lower-bound map (always, since 2026-12-04)
      // a sample no frame filled kept the clip MARK (~64x the recovered level at -6 EV). At tile borders the short
      // frames are shifted out of the tile: a bright grid of lines along the seams in clipped areas (tester).
      if (sw <= 0.0 && self_clip) {
        // No frame saw it unclipped: start from the lower bound (the reference's clip level), as a normal
        // burst would. The clipped mark (~4x that) made the RCD start ring next to it (R -0.8 beside a
        // lamp tube, red / blue edges). The solver marks these white after the solve (unfilled mask).
        out[o] = float(clip_bound);
        // Only when the SHORTEST frame had a sample here and it was clipped too (lamp core beyond the bracket). A
        // darker shortest-frame sample rejected as motion / flicker is no proof either: a glint only the reference
        // caught on a chrome lamp reflector was painted HDR-white (white dashes on the rim, Hdr.zip 2026-12-06).
        // Frames merely shifted out of the tile (tile borders) prove nothing: marking those white drew a bright
        // grid along the tile seams inside clipped areas (tester, moto Adreno HDR 2026-12-06); with only the -3 EV
        // frame in view (clipped in a lamp, -6 EV shifted out) a 2-row white line crossed the bulbs (Hdr.zip).
        if (short_seen > 0) { if (unfilled) (*unfilled)[o] = 1; }
        else nodata[o] = 1;   // no evidence either way (tile border): filled from recovered neighbours below
      }
    }
  // Border samples no shorter frame covered: mean of recovered same-colour neighbours (+-2 px steps), grown
  // inward from the filled area a ring per pass; never under the lower bound already set. A few px wide.
  for (int pass = 0; pass < 16; ++pass) {
    std::vector<std::pair<size_t, float>> upd;
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j) {
        const size_t o = size_t(i) * w + j;
        if (!nodata[o]) continue;
        double sum = 0.0; int n = 0;
        for (int di = -2; di <= 2; di += 2)
          for (int dj = -2; dj <= 2; dj += 2) {
            const int ii = i + di, jj = j + dj;
            if ((di == 0 && dj == 0) || ii < 0 || jj < 0 || ii >= h || jj >= w) continue;
            const size_t q = size_t(ii) * w + jj;
            if (nodata[q] || !(out[q] < 1.015f * clip)) continue;   // filled or never clipped, not a mark
            sum += out[q]; ++n;
          }
        if (n > 0) upd.emplace_back(o, std::max(float(sum / n), out[o]));
      }
    if (upd.empty()) break;
    for (auto& u : upd) { out[u.first] = u.second; nodata[u.first] = 0; }
  }
  return out;
}

float HalfRound(float f) {   // value of ToHalf(f) as float (clip level as the fp16 frames see it)
  const uint16_t h = ToHalf(f);
  const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t x = e == 0 ? sign : (sign | ((e + 112u) << 23) | (m << 13));
  float out; std::memcpy(&out, &x, 4); return out;
}
void PackHalf(const float* src, size_t n, uint32_t* dst) {
  for (size_t i = 0; i < n; i += 2) {
    const uint32_t lo = ToHalf(src[i]), hi = i + 1 < n ? ToHalf(src[i + 1]) : 0u;
    dst[i / 2] = lo | (hi << 16);
  }
}

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

bool solve6(double A[6][6], double b[6], double x[6]) {   // Gaussian elimination, partial pivoting
  double M[6][7];
  for (int i = 0; i < 6; ++i) { for (int j = 0; j < 6; ++j) M[i][j] = A[i][j]; M[i][6] = b[i]; }
  for (int c = 0; c < 6; ++c) {
    int piv = c;
    for (int r = c + 1; r < 6; ++r) if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
    if (std::fabs(M[piv][c]) < 1e-30) return false;
    if (piv != c) for (int j = 0; j < 7; ++j) std::swap(M[c][j], M[piv][j]);
    for (int r = 0; r < 6; ++r) {
      if (r == c) continue;
      const double f = M[r][c] / M[c][c];
      for (int j = c; j < 7; ++j) M[r][j] -= f * M[c][j];
    }
  }
  for (int i = 0; i < 6; ++i) x[i] = M[i][6] / M[i][i];
  return true;
}
}  // namespace

#define LKRL_PIPE(name, nb) name##_ = gpu_->pipeline(spv::name, sizeof(spv::name), nb, sizeof(Push))

// After the solve, CPU (shared with LK-R Lite v2's tile hook since 2026-12-17; the maps are empty on normal bursts).
void SolveSafety(std::vector<float>* z_out, const float* ref_start, int h, int w, int s, float clip, const float* wb,
                 const std::vector<uint8_t>& hdr_unfilled, const std::vector<float>& hdr_lower, LiteStats* st) {
  const int H = s * h, W = s * w;
  // NaN safety net (2026-11-20). A merge that overflows the int32 fixed-point accumulators (an exposure
  // bracket merged without its exposures) produced NaN, which the later passes (LFC, DCT) spread into
  // blank areas. Any bad output pixel (below) takes the reference frame's own colour at that point
  // (mean of its same-colour raw samples in the 3 x 3 LR neighbourhood, clipped samples at the clip
  // level): a local, plausible value, never NaN. Normal merges are unchanged (no non-finite pixels).
  {
    const size_t HWp = size_t(H) * W;
    float* zo = z_out->data();
    const float cl = HalfRound(clip);
    // Bad = non-finite, dilated by 6 px: the overflow also leaves finite garbage next to each NaN and the
    // GPU post passes (gcf, canc) ran before this and smeared it into rings ~5 px out (2 px left visible
    // rings on My/HDR merged without exposures). No value-range test: merged lamps legitimately exceed
    // 2 x clip (a range test boxed every street light of IMG_20260921_194618_520).
    std::vector<uint8_t> bm(HWp, 0);
    bool any = false;
    for (size_t q = 0; q < HWp; ++q)
      for (int c = 0; c < 3; ++c) {
        const float v = zo[c * HWp + q];
        if (!std::isfinite(v)) { bm[q] = 1; any = true; break; }
      }
    if (any) {
      std::vector<uint8_t> d(bm);
      for (int Y = 0; Y < H; ++Y)
        for (int X = 0; X < W; ++X)
          if (bm[size_t(Y) * W + X])
            for (int dy = -6; dy <= 6; ++dy)
              for (int dx = -6; dx <= 6; ++dx) {
                const int yy = Y + dy, xx = X + dx;
                if (yy >= 0 && xx >= 0 && yy < H && xx < W) d[size_t(yy) * W + xx] = 1;
              }
      bm.swap(d);
    }
    size_t bad = 0;
    for (size_t q = 0; q < HWp && any; ++q) {
      if (!bm[q]) continue;
      ++bad;
      const int i = std::min(int(q / W) / s, h - 1), j = std::min(int(q % W) / s, w - 1);
      float sum[3] = {0, 0, 0}, cnt[3] = {0, 0, 0};
      for (int di = -1; di <= 1; ++di)
        for (int dj = -1; dj <= 1; ++dj) {
          const int ii = std::clamp(i + di, 0, h - 1), jj = std::clamp(j + dj, 0, w - 1);
          const float v = ref_start[size_t(ii) * w + jj];
          if (!std::isfinite(v)) continue;
          const int c = (ii & 1) == 0 ? ((jj & 1) == 0 ? 0 : 1) : ((jj & 1) == 0 ? 1 : 2);   // RGGB
          sum[c] += std::min(v, cl); cnt[c] += 1.0f;
        }
      for (int c = 0; c < 3; ++c) zo[c * HWp + q] = cnt[c] > 0.0f ? sum[c] / cnt[c] : 0.0f;
    }
    if (bad) {
      if (st) st->nonfinite += bad;
      std::fprintf(stderr, "lkr-lite: NaN safety net replaced %zu bad pixels in a %dx%d tile\n", bad, W, H);
    }
  }
  // HDR bracket: where no frame saw the scene unclipped (bare lamps, the sun) the solve has no data and
  // neighbouring edge samples pulled z down to ~ the reference's clip level, coloured (real bracket
  // IMG_20261120_151412_514: a ceiling tube at 1/4 of white, magenta with blue / orange beads). Such
  // pixels are at least the shortest frame's clip: set them clipped (all planes) so the finish turns
  // them neutral white like any clipped area. Mask = reference samples that clipped themselves and no
  // frame filled (HdrFillReference).
  static const bool hdr_fill_off = std::getenv("LKRL_HDR_FILL") && std::getenv("LKRL_HDR_FILL")[0] == '0';
  if (!hdr_lower.empty() && !hdr_fill_off) {
    const float cl = HalfRound(clip);
    // Soft: strength f = clamp(2 x binomial 3 x 3 of the mask) (often only the green sites of a lamp clip:
    // the raw mask is a checkerboard; a hard fill gave a dotted / jagged line). z = max(z, f x white),
    // white = neutral after white balance.
    std::vector<float> f(size_t(h) * w, 0.0f);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j) {
        float a = 0.0f;
        for (int di = -1; di <= 1; ++di)
          for (int dj = -1; dj <= 1; ++dj) {
            const int ii = std::clamp(i + di, 0, h - 1), jj = std::clamp(j + dj, 0, w - 1);
            a += float((2 - std::abs(di)) * (2 - std::abs(dj))) * hdr_unfilled[size_t(ii) * w + jj];
          }
        f[size_t(i) * w + j] = std::min(1.0f, a * (2.0f / 16.0f));
      }
    const size_t HWp = size_t(H) * W;
    float* zo = z_out->data();
    const float v = 1.02f * cl;
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        // bilinear of the LR strength at the HR pixel centre
        const float fy = std::clamp((Y + 0.5f) / s - 0.5f, 0.0f, float(h - 1)), fx = std::clamp((X + 0.5f) / s - 0.5f, 0.0f, float(w - 1));
        const int y0 = int(fy), x0 = int(fx), y1 = std::min(y0 + 1, h - 1), x1 = std::min(x0 + 1, w - 1);
        const float ay = fy - y0, ax = fx - x0;
        float st = (1 - ay) * ((1 - ax) * f[size_t(y0) * w + x0] + ax * f[size_t(y0) * w + x1]) +
                         ay * ((1 - ax) * f[size_t(y1) * w + x0] + ax * f[size_t(y1) * w + x1]);
        if (st <= 0.0f) continue;
        const size_t q = size_t(Y) * W + X;
        // Lift only as far as the solve fell below the clip (33TJ sunset, 2026-12-02): where the solved
        // pixel already sits at the clip (the sun's rim, data from the reference itself) a full neutral fill
        // made the area all-clipped, the finish lifted it to one flat level and drew a hard-edged blob.
        // Lamps pulled down to ~1/4 of white still get the full fill; continuous in z, so no edge.
        const float zmax = std::max({zo[q], zo[HWp + q], zo[2 * HWp + q]});
        const float pulled = std::clamp((cl - zmax) / (0.25f * cl), 0.0f, 1.0f);
        st *= pulled;
        if (st <= 0.0f) continue;
        // neutral after white balance (equal camera RGB turned magenta); G reaches the clip mark at st = 1
        for (int c = 0; c < 3; ++c) zo[c * HWp + q] = std::max(zo[c * HWp + q], st * v * wb[1] / std::max(wb[c], 1e-3f));
      }
  }
  // HDR bracket, physical lower bound on the SOLVED image (2026-12-04): where the reference clipped, the
  // scene is at least the bound (reference clip, or a clipped shorter frame's clip). The solve fits the
  // -6 EV frame's samples there, whose noise is ~64x in reference units: night lamps came out with black
  // holes. Lift a pixel whose brightest plane is under the bound of its nearest LR sample (min over the
  // 2 x 2 LR neighbourhood: edges keep their own value), all planes scaled together (keeps lamp colour).
  if (!hdr_lower.empty() && !hdr_fill_off) {
    const size_t HWp = size_t(H) * W;
    float* zo = z_out->data();
    size_t lifted = 0, nb = 0;
    for (float v : hdr_lower) nb += v > 0.0f;
    if (std::getenv("LKRL_HDR_LB_LOG")) std::fprintf(stderr, "hdr lower bound: %zu LR samples bounded\n", nb);
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        const int y0 = std::clamp(int((Y + 0.5f) / s - 0.5f), 0, h - 1), x0 = std::clamp(int((X + 0.5f) / s - 0.5f), 0, w - 1);
        const int y1 = std::min(y0 + 1, h - 1), x1 = std::min(x0 + 1, w - 1);
        const float lb = std::min({hdr_lower[size_t(y0) * w + x0], hdr_lower[size_t(y0) * w + x1],
                                   hdr_lower[size_t(y1) * w + x0], hdr_lower[size_t(y1) * w + x1]});
        if (lb <= 0.0f) continue;
        const size_t q = size_t(Y) * W + X;
        const float zmax = std::max({zo[q], zo[HWp + q], zo[2 * HWp + q]});
        if (zmax >= lb) continue;
        const float g = zmax > 1e-6f ? lb / zmax : 0.0f;
        for (int c = 0; c < 3; ++c) zo[c * HWp + q] = g > 0.0f ? zo[c * HWp + q] * g : lb;
        ++lifted;
      }
    if (std::getenv("LKRL_HDR_LB_LOG")) std::fprintf(stderr, "hdr lower bound: lifted %zu px\n", lifted);
  }
}

bool HdrStart(const float* frames, int K, int h, int w, const float* p, const std::vector<float>& exposure, float clip, float na, float nb,
              std::vector<float>* fused, std::vector<uint8_t>* unfilled, std::vector<float>* lower) {
  if (int(exposure.size()) < K || !std::any_of(exposure.begin(), exposure.begin() + K, [](float v) { return std::fabs(v - 1.0f) > 1e-3f; })) return false;
  unfilled->assign(size_t(h) * w, 0);
  lower->assign(size_t(h) * w, 0.0f);
  *fused = HdrFillReference(frames, K, h, w, std::vector<float>(p, p + size_t(K) * 6), std::vector<float>(exposure.begin(), exposure.begin() + K),
                            HalfRound(clip), na, nb, unfilled, lower);
  return true;
}

LiteSolver::LiteSolver(Gpu* gpu) : gpu_(gpu) {
  if (!gpu_ || !gpu_->ok()) return;
  // Old Adreno driver or a recorded hang: the UNet and learned rejection still run (never DCT), on the UNET_SAFE build.
  unet_safe_ = gpu_->vkNetUnsafe() && !(std::getenv("LKRL_UNET_SAFE") && std::atoi(std::getenv("LKRL_UNET_SAFE")) == 0);
  if (std::getenv("LKRL_UNET_SAFE") && std::atoi(std::getenv("LKRL_UNET_SAFE")) == 1) unet_safe_ = true;
#ifdef __ANDROID__
  if (unet_safe_) __android_log_print(ANDROID_LOG_WARN, "LkrUnet", "UNet / learned rejection convs: safe build (old Adreno driver or a recorded hang)");
#endif
  LKRL_PIPE(resid, 6); LKRL_PIPE(werr, 3); LKRL_PIPE(wavg, 2); LKRL_PIPE(wminh, 3); LKRL_PIPE(wminv, 5);
  LKRL_PIPE(adj, 7); LKRL_PIPE(adj_s1, 7); LKRL_PIPE(adj_s2, 7); LKRL_PIPE(edgeshift, 3); LKRL_PIPE(cdupd, 5); LKRL_PIPE(cdrow, 3); LKRL_PIPE(le_tensor, 2); LKRL_PIPE(le_blur, 2); LKRL_PIPE(le_apply, 3); LKRL_PIPE(dln_apply, 3); LKRL_PIPE(axn_apply, 3); LKRL_PIPE(gcf_apply, 3); LKRL_PIPE(canc_apply, 6); LKRL_PIPE(rcd_start, 4); LKRL_PIPE(prior_conv, 4); LKRL_PIPE(zupd, 4); LKRL_PIPE(hqs, 3); LKRL_PIPE(unet_pack, 4); LKRL_PIPE(unet_unpack, 4); LKRL_PIPE(unet_conv, 5); LKRL_PIPE(wnet_feat, 5); LKRL_PIPE(wnet_floor, 3);
  if (unet_safe_) { gpu_->destroy(unet_conv_); unet_conv_ = gpu_->pipeline(spv::unet_conv_safe, sizeof(spv::unet_conv_safe), 5, sizeof(Push)); }
  LKRL_PIPE(jac, 6); LKRL_PIPE(jacblk, 6); LKRL_PIPE(solveblk, 3); LKRL_PIPE(gstats, 3); LKRL_PIPE(wguide, 5); LKRL_PIPE(wvalid, 5);
#define LKRL_KPIPE(name, nb) name##_ = gpu_->pipeline(spv::name, sizeof(spv::name), nb, sizeof(KPush))
  LKRL_KPIPE(kresid, 6); LKRL_KPIPE(ktdet, 4); LKRL_KPIPE(kth, 5); LKRL_KPIPE(kt, 6); LKRL_KPIPE(ktv, 8);
  LKRL_KPIPE(ktd, 8); LKRL_KPIPE(kguide, 6); LKRL_KPIPE(kminh, 3); LKRL_KPIPE(kmin, 5);
  kdy_ = gpu_->pipeline(spv::kdy, sizeof(spv::kdy), 5, sizeof(DctPush));
  kdu_ = gpu_->pipeline(spv::kdu, sizeof(spv::kdu), 5, sizeof(DctPush));
  kdv_ = gpu_->pipeline(spv::kdv, sizeof(spv::kdv), 5, sizeof(DctPush));
  kdyo_ = gpu_->pipeline(spv::kdyo, sizeof(spv::kdyo), 5, sizeof(DctPush));
  kduo_ = gpu_->pipeline(spv::kduo, sizeof(spv::kduo), 5, sizeof(DctPush));
  kdvo_ = gpu_->pipeline(spv::kdvo, sizeof(spv::kdvo), 5, sizeof(DctPush));
  kdyuv_ = gpu_->pipeline(spv::kdyuv, sizeof(spv::kdyuv), 1, sizeof(DctPush));
  hyb_ = gpu_->pipeline(spv::hyb, sizeof(spv::hyb), 4, 48);
  adjwg_ = gpu_->pipeline(spv::adj_wg, sizeof(spv::adj_wg), 7, sizeof(Push));
  fin_ = gpu_->pipeline(spv::fin, sizeof(spv::fin), 7, 80);
  ok_ = true;
  for (Pipeline* q : {&resid_, &werr_, &wavg_, &wminh_, &wminv_, &adj_, &adj_s1_, &adj_s2_, &zupd_, &jac_, &jacblk_, &solveblk_, &gstats_, &wguide_, &wvalid_, &kresid_, &ktdet_, &kth_, &kt_, &ktv_, &ktd_, &kguide_, &kminh_, &kmin_, &kdy_, &kdu_, &kdv_, &kdyuv_, &kdyo_, &kduo_, &kdvo_, &hyb_, &adjwg_, &fin_, &edgeshift_, &cdupd_, &cdrow_, &le_tensor_, &le_blur_, &le_apply_, &dln_apply_, &axn_apply_, &gcf_apply_, &canc_apply_, &rcd_start_, &prior_conv_})
    ok_ = ok_ && q->made();
}

std::string LiteSolver::profileNames() const {
  std::string out;
  char b[64];
  const std::pair<const Pipeline*, const char*> names[] = {
      {&resid_, "resid"}, {&werr_, "werr"}, {&wavg_, "wavg"}, {&wminh_, "wminh"}, {&wminv_, "wminv"},
      {&adj_, "adj"}, {&adj_s1_, "adj_s1"}, {&adj_s2_, "adj_s2"}, {&nes_, "nes"}, {&ne_apply_, "ne_apply"}, {&ne_zupd_, "ne_zupd"}, {&zupd_, "zupd"}, {&jac_, "jac"}, {&jacblk_, "jacblk"}, {&solveblk_, "solveblk"},
      {&gstats_, "gstats"}, {&wguide_, "wguide"}, {&wvalid_, "wvalid"}, {&kresid_, "lkr_resid"},
      {&ktdet_, "lkr_weight_tdet"}, {&kth_, "lkr_weight_th"}, {&kt_, "lkr_weight_t"}, {&ktv_, "lkr_weight_tv"},
      {&ktd_, "lkr_weight_td"}, {&kguide_, "lkr_weight_guide"}, {&kminh_, "lkr_weight_minh"}, {&kmin_, "lkr_weight_min"},
      {&kdy_, "dct_y"}, {&kdu_, "dct_u"}, {&kdv_, "dct_v"}, {&kdyo_, "dct_y_old"}, {&kduo_, "dct_u_old"}, {&kdvo_, "dct_v_old"}, {&kdyuv_, "dct_yuv"},
      {&hyb_, "hyb"}, {&adjwg_, "adj_wg"}, {&fin_, "fin"}, {&edgeshift_, "edgeshift"}, {&cdupd_, "cdupd"}, {&cdrow_, "cdrow"}, {&le_tensor_, "le_tensor"}, {&le_blur_, "le_blur"}, {&le_apply_, "le_apply"}, {&dln_apply_, "dln_apply"}, {&axn_apply_, "axn_apply"}, {&gcf_apply_, "gcf_apply"}, {&canc_apply_, "canc_apply"}, {&rcd_start_, "rcd_start"}, {&prior_conv_, "prior_conv"}, {&unet_conv_, "unet_conv"}, {&unet_pack_, "unet_pack"}, {&unet_unpack_, "unet_unpack"}, {&upfine_, "upfine"}, {&finelk_, "finelk"}, {&perpix_, "perpix"}, {&local_search_, "local_search"}, {&rescue_e_, "rescue_e"}, {&rescue_apply_, "rescue_apply"}};
  for (const auto& n : names) {
    std::snprintf(b, sizeof(b), "%s%s=%p", out.empty() ? "" : " ", n.second, static_cast<const void*>(n.first));
    out += b;
  }
  return out;
}

LiteSolver::~LiteSolver() {
  if (!gpu_ || !gpu_->ok()) return;
  for (int i = 0; i < 4; ++i) { gpu_->free(uz_buf_[i]); UnetFreeAhwb(uz_ahb_[i]); }
  for (Buffer& b : ugw_) gpu_->free(b);
  for (Buffer& b : ugq_) gpu_->free(b);
  gpu_->free(wnw_); gpu_->free(wnq_);
  gpu_->destroy(local_search_);
  for (Pipeline* q : {&ne_zupd_, &upfine_, &finelk_, &perpix_, &rescue_e_, &rescue_apply_, &adj_cubic_, &jac_cubic_, &jacblk_cubic_, &kresid_cubic_}) if (q->made()) gpu_->destroy(*q);
  for (Entry& e : cache_) gpu_->free(e.buf);
  for (Entry& e : dcache_) gpu_->free(e.buf);
  for (Entry& e : fcache_) gpu_->free(e.buf);
  for (Pipeline* q : {&resid_, &werr_, &wavg_, &wminh_, &wminv_, &adj_, &adj_s1_, &adj_s2_, &nes_, &ne_apply_, &zupd_, &jac_, &jacblk_, &solveblk_, &gstats_, &wguide_, &wvalid_, &kresid_, &ktdet_, &kth_, &kt_, &ktv_, &ktd_, &kguide_, &kminh_, &kmin_, &kdy_, &kdu_, &kdv_, &kdyuv_, &kdyo_, &kduo_, &kdvo_, &hyb_, &adjwg_, &fin_, &edgeshift_, &cdupd_, &cdrow_, &le_tensor_, &le_blur_, &le_apply_, &dln_apply_, &axn_apply_, &gcf_apply_, &canc_apply_, &rcd_start_, &prior_conv_, &hqs_, &unet_pack_, &unet_unpack_, &unet_conv_, &wnet_feat_, &wnet_floor_}) gpu_->destroy(*q);
}

bool LiteSolver::solve(const float* frames, int K, int h, int w, std::vector<float>& p, std::vector<float>& dloc,
                       const LiteParams& prm, std::vector<float>* z_out, LiteStats* st, std::string* err,
                       std::vector<float>* noise_scale, std::vector<float>* resid_out,
                       std::vector<float>* weights_out, std::vector<float>* x_out) {
  auto fail = [&](const char* m) { if (err) *err = m; gpu_->resetSets(); return false; };
  if (!ok_) return fail("pipelines");
  if (prm.local_block != 16) return fail("local_block must be 16");
  if (prm.s != 1 && prm.s != 2) return fail("s must be 1 or 2");
  const double t0 = now_ms();
  LiteStats S;
  const int s = prm.s, H = s * h, W = s * w, LB = prm.local_block;
  // Hybrid merge mode; mode 5 is skipped (today's image, no extra cost) when the scene is bright enough
  // that its noise-following strength is 0 (relative noise at mid-grey <= 3 %).
  int cavg = prm.chroma_from_avg;
  // (The daylight skip is gone: the average start also removes the edge zipper, which every scene needs.)
  const int nbx = (w + LB - 1) / LB, nby = (h + LB - 1) / LB, nb = nbx * nby;
  const size_t nLR = size_t(K) * h * w, nHR = size_t(3) * H * W;
  // Opt-in stage audit. No extra submission or readback on the normal path.
  const std::string& trace_prefix = prm.debug_prefix;
  auto trace = [&](const std::string& tag, const void* data, size_t bytes) {
    if (trace_prefix.empty()) return;
    const std::string path = trace_prefix + "-" + tag;
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::fprintf(stderr,"cannot write stage trace %s\n",path.c_str()); return; }
    const bool ok = std::fwrite(data,1,bytes,f)==bytes;
    if (std::fclose(f)!=0 || !ok) std::fprintf(stderr,"short stage trace %s\n",path.c_str());
  };
  if (!trace_prefix.empty()) {
    char meta[512];
    const int length=std::snprintf(meta,sizeof(meta),
      "{\"h\":%d,\"w\":%d,\"s\":%d,\"K\":%d,\"wb\":[%.9g,%.9g,%.9g],\"a\":%.9g,\"b\":%.9g}\n",
      h,w,s,K,prm.wb[0],prm.wb[1],prm.wb[2],prm.noise_a,prm.noise_b);
    trace("meta.json",meta,size_t(length));
    trace("raw.f32",frames,nLR*4);
  }
  if (p.size() != size_t(K) * 6) return fail("p size");
  if (dloc.empty()) dloc.assign(size_t(K) * nb * 2, 0.0f);
  if (dloc.size() != size_t(K) * nb * 2) return fail("dloc size");
  // Research replay: one displacement per sensor pixel, measured from its
  // centre in the moving frame to the reference. Reuse the same interpolation
  // in the forward model, confidence shaders and reconstruction adjoint.
  const char* dense_path = prm.dense_field_path.empty() ? std::getenv("LKRL_DENSE_FIELD")
                                                        : prm.dense_field_path.c_str();
  std::vector<float> dense;
  if (dense_path) {
    if ((h & 1) || (w & 1)) return fail("dense field requires even dimensions");
    if (!prm.exposure.empty()) return fail("dense field with exposure bracket");
    if (std::getenv("LKRL_MLOOK")) return fail("dense field replay requires motion look off");
    FILE* f = std::fopen(dense_path, "rb");
    if (!f) return fail("open dense field");
    int32_t shape[3];
    bool valid = std::fread(shape, sizeof(int32_t), 3, f) == 3 &&
                 shape[0] == K && shape[1] == h && shape[2] == w;
    if (valid) {
      // The optional tail stores one visibility value per sensor sample.
      dense.resize(nLR * 3, 1.0f);
      valid = std::fread(dense.data(), sizeof(float), nLR * 2, f) == nLR * 2;
      if (valid && std::fgetc(f) != EOF) {
        valid = std::fseek(f, -1, SEEK_CUR) == 0 &&
                std::fread(dense.data() + nLR * 2, sizeof(float), nLR, f) == nLR;
      }
      valid = valid && std::fgetc(f) == EOF &&
              std::all_of(dense.begin(), dense.end(), [](float x) { return std::isfinite(x); });
    }
    std::fclose(f);
    if (!valid) return fail("invalid dense field");
    std::fill_n(dense.begin(), size_t(h) * w * 2, 0.0f);
    std::fill_n(dense.begin() + nLR * 2, size_t(h) * w, 1.0f);
  }

  const int nbf = ((w + 7) / 8) * ((h + 7) / 8);   // 8 px field for the merge (local_fine)
  // Sub-pixel 8 px refinement of the merge field (finelk.comp). LKRL_FINELK=0: the resampled 16 px field (old),
  // and the 8 px field only where the tile preparation measured own offsets.
  static const bool finelk_env = !(std::getenv("LKRL_FINELK") && std::getenv("LKRL_FINELK")[0] == '0');
  const bool finelk_hdr = std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float e) { return std::fabs(e - 1.0f) > 1e-3f; });
  // Only on tiles where the tile preparation measured local motion (prm.local_fine: foliage, movers). On rigid
  // tiles the 16 px field fits within noise and the refinement fitted template bias instead (align bench shake_2
  // 0.07 -> 0.10 px, repeat_2 2x -3.5 dB, gated or not). LKRL_FINELK_ALL=1: every tile (night_motion 2x 0.63 -> 0.46).
  static const bool finelk_all = std::getenv("LKRL_FINELK_ALL") && std::getenv("LKRL_FINELK_ALL")[0] == '1';
  const bool finelk_want = finelk_env && !finelk_hdr && !prm.direct_rgb && prm.fine_allowed;
  const bool fine = (prm.local_fine || (finelk_want && finelk_all)) && !dense_path && LB == 16 && K > 1;
  const bool finelk_on = fine && finelk_want;
  // Per-pixel choice among the 8 px field and its 4 nodes after the last finelk pass (perpix.comp). LKRL_PERPIX=0: off.
  static const bool perpix_env = !(std::getenv("LKRL_PERPIX") && std::getenv("LKRL_PERPIX")[0] == '0');
  const bool perpix_on = finelk_on && perpix_env;
  bool fine_pending = fine;
  // Buffers persist per solver (one per worker) and are reused while the tile size matches:
  // per-tile allocation cost 3.4 s summed on Mali for a 63-tile 1x merge.
  size_t slot = 0;
  auto buf = [&](size_t bytes, bool host_read = false) -> Buffer& {
    if (cache_.size() <= slot) cache_.emplace_back();
    Entry& en = cache_[slot++];
    if (!en.buf.map || en.bytes != bytes || en.host_read != host_read) {
      gpu_->free(en.buf);
      en.buf = gpu_->alloc(bytes, host_read);
      en.bytes = bytes;
      en.host_read = host_read;
    }
    return en.buf;
  };
  Buffer &y = buf((nLR + 1) / 2 * 4), &pb = buf(size_t(K) * 24, true),
         &db = buf(dense_path ? dense.size() * sizeof(float)
                              : std::max(size_t(K) * std::max(nb, fine ? nbf : 0) * 8, perpix_on ? nLR * 12 : size_t(0)), true);
  Buffer &dpp_own = buf(perpix_on && !(prm.lkr_weights && prm.guide > 0.0f && !(h & 1) && !(w & 1)) ? nLR * 12 : 16);
  Buffer &fms = buf(finelk_on ? size_t(K) * nbf * 4 : 16);   // finelk block misfit
  // 1x merge on summed normal equations (nes.comp / ne_apply.comp / ne_zupd.comp). Default since 2026-11-26
  // (96-101 dB vs the adjoint scatter, phone 1x ~-3 s); LKRL_NE=0 = the scatter path.
  static const bool ne_env = !(std::getenv("LKRL_NE") && std::atoi(std::getenv("LKRL_NE")) == 0);
  static const bool ne_exp = std::getenv("LKRL_CUBIC") || std::getenv("LKRL_FREQ") || std::getenv("LKRL_FITK") || std::getenv("LKRL_ADJ_WG");
  const bool ne = ne_env && !ne_exp && s == 1;
  Buffer &fxb = buf(fine ? size_t(K) * nbf * 8 : 16), &df = buf(fine ? size_t(K) * nbf * 8 : 16);
  Buffer &z = buf(nHR * 4, true), &z0 = buf(nHR * 4);
  Buffer &acc = buf(nHR * 4), &cov = buf(nHR * 4, true);
  Buffer &nelk = buf(ne ? nHR * 8 : 16), &ne2 = buf(ne ? nHR * 8 : 16);
  // Edge position correction / colour-difference fit scratch.
  Buffer &dlb = buf(size_t(H) * W * 16), &ztb = buf(nHR * 4);
  Buffer& cdb = buf(s == 2 ? size_t(H) * W * 24 : 16);   // cdrow / cdupd: row sums + kept coverage window sums
  Buffer& cov1 = buf(noise_scale ? nHR * 4 : 16, true);   // plain coverage U^T 1 (noise_scale only)
  Buffer &r = buf(nLR * 4), &vm = buf(nLR * 4), &e = buf(nLR * 4, resid_out != nullptr),
         &wt = buf(nLR * 4, weights_out != nullptr);
  const uint32_t jg = div_up(uint32_t(h * w), 256 * 8);   // jac.comp: 8 samples per lane (JAC_SPT)
  Buffer& part = buf(size_t(std::max(K - 1, 1)) * jg * 24 * 4, true);
  const bool guide = prm.guide > 0.0f && !(h & 1) && !(w & 1);
  Buffer &gm = buf(guide ? nLR * 4 : 16), &gv = buf(guide ? size_t(h) * w * 4 : 16);
  const bool lkw = prm.lkr_weights && guide;
  const size_t kb = lkw ? nLR * 4 : 16;
  Buffer &rrt = buf(kb), &rwt2 = buf(lkw ? nLR * 16 : 16), &wvt2 = buf(kb), &tdetb = buf(kb);
  Buffer &kebuf = buf(kb), &wrawb = buf(kb), &wl = buf(kb), &s3 = buf(kb), &s4 = buf(kb);
  // Memory (2026-12-03, bit-identical): weight_th rewrites all of rwt2 (16 B per sample) at the start of every weight
  // chain and only weight_t / weight_tv read it, so it also holds weight_min's unused validity output and the per-pixel
  // field before its copy to db (-55 MB per worker at 1x with the refinement on).
  // LKRL_ALIAS=0: separate buffers (A/B).
  static const bool alias = !(std::getenv("LKRL_ALIAS") && std::getenv("LKRL_ALIAS")[0] == '0');
  // weight_th is the only reader of the motion-gate term (tdetb), weight_t the first writer of wtr.
  Buffer &wtr = alias ? tdetb : buf(kb);
  Buffer &s5 = lkw && alias ? rwt2 : buf(kb);
  Buffer &dpp = lkw && alias ? rwt2 : (alias ? dpp_own : buf(perpix_on ? nLR * 12 : 16));
  Buffer &blk = buf(size_t(std::max(K - 1, 1)) * nb * 5 * 4), &dtmp = buf(size_t(K) * nb * 8);
  Buffer& dvb = buf(nHR * 4);   // merge-step divisor, recomputed when the coverage changes
  // HQS pull (research, hqs.comp): LKRL_X_FILE = planar 3 x HR float prior image x, LKRL_MU = pull strength.
  const char* x_file = std::getenv("LKRL_X_FILE");
  // In-loop learned prior. Default (UnetDefaultOn: 2x with a configured model, 2026-12-05 replaces DCT): UNet2x
  // Noise scale (LKRL_UNET_SIGMA): 2x 0.5 (in-loop images are multi-frame averages); 1x 1.2 with the 1x model
  // (unet_1x, 2026-12-05: night 40.65 -> 43.25 dB, fence 43.3 vs 2x net 39.5; beats the 2x net on all 4 scenes).
  // before J steps 6 and 9 (GGGAJJJJJJJJ), pull mu 3, 2-way shift ensemble. User 2026-12-05 chose 6+9 on the real
  // 133623 birch arcs (fewest beads, most continuous; 6 alone sharper but beads return). 6 alone beat 6+9 on 4 of 5 truth scenes
  // (fence_902 36.24 -> 38.84 dB, DCT 36.88) at half the NPU work; 5 / 7 alone ~1 dB worse. 1x (GAJJJ): before step 2
  // (the first J; 2x net at 1x already beat DCT: fence 38.78 -> 39.54, foliage 45.04 -> 46.01). LKRL_INLOOP / LKRL_MU override.
  const bool unet_default = UnetDefaultOn(prm.s);
  const std::string inloop_steps = std::getenv("LKRL_INLOOP") ? std::getenv("LKRL_INLOOP") : (unet_default ? (prm.s == 1 ? "3" : (prm.schedule.empty() ? "6+8" : "6+9")) : "");
  // 1x "3" (2026-12-08, was "2"): step 2 sees z = the plain all-frame average (A step, before any rejection),
  // so the UNet denoised a ghosted mix and every later pull dragged it back in: doubled faces on 33TJ walkers.
  // Step 3 runs after the first rejection-weighted J.
  const float inloop_mu = std::getenv("LKRL_MU") ? float(std::atof(std::getenv("LKRL_MU"))) : (unet_default ? (g_unet_mu.load() > 0.0f ? g_unet_mu.load() : 0.6f) * std::max(prm.unet_gain, 1.0f) : 0.0f);   // 0.6 (user pick 2026-12-06, night 194618 2x noise 10.2 -> 8.4 %, A/B 0.3/0.6/1/3). Was 0.3 (2026-12-06): real held-out frames, fine-tuned UNets: mu 3 -> 0.3 = 2x 0.970 -> 0.928, 1x 0.993 -> 0.917 (DCT 0.913 / 0.920); birch twigs unbeaded
  const bool inloop_hqs = !inloop_steps.empty() && inloop_mu > 0.0f && !std::getenv("LKRL_INLOOP_REPLACE");
  Buffer& xsb = buf(x_file || inloop_hqs ? (nHR + 1) * 4 : 16);
  // In-loop UNet with GPU pack / unpack (unet_pack.comp, unet_unpack.comp): the host only moves the packed tensors
  // to and from the network (LiteRT NPU, else CPU). LKRL_UNET_HOST=1: the older host pack path (lkrl_unet.cpp UnetApply).
  const bool unet_gpu = inloop_hqs && unet_default && !std::getenv("LKRL_UNET_HOST") &&
                        unet_pack_.made() && unet_unpack_.made() && !((H | W) & 1);
  // Network grid: the NPU model's fixed input when the tile fits it (padded by edge repeat; the app's 2x tiles are
  // <= 672 px, the shipped model 336 x 336 packed), else the tile rounded up to 4 (CPU network).
  int unet_mh = (H / 2 + 3) / 4 * 4, unet_mw = (W / 2 + 3) / 4 * 4;
  bool unet_model_fits = false;
  if (unet_gpu) {
    int mh = 0, mw = 0;
    if (UnetNpuShape(prm.s, &mh, &mw) && mh >= H / 2 && mw >= W / 2) { unet_mh = mh; unet_mw = mw; unet_model_fits = true; }
  }
  const size_t npk = size_t(unet_mh) * unet_mw;
  // 2-way shift ensemble (default; LKRL_UNET_ENS=1 = one pass): second pack / residual pair on the (1, 1)-shifted image.
  // LKRL_UNET_ENS=3: alternating ensemble, one pass per call, plain / shifted in turn (cancels across the steps).
  // 3 (default 2026-12-05): plain and (1, 1)-shifted passes alternate, one network call per pass; same quality as 2
  // (both every pass) on the synthetic set (fence +0.5, others within 0.05 dB) at half the NPU calls (full 2x ~-4 s).
  const int unet_ens_mode = std::getenv("LKRL_UNET_ENS") ? std::atoi(std::getenv("LKRL_UNET_ENS")) : (prm.s == 1 ? 1 : 3);   // 1x: one pass (2026-12-08: 2-way ensemble = 63 dB / 46 dB identical on 133623 / night 194618, phone -0.3 s)
  const bool unet_ens = unet_gpu && unet_ens_mode == 2;
  int unet_calls = 0;
  Buffer& upin = buf(unet_gpu ? npk * 13 * 4 : 16, true);
  Buffer& upout = buf(unet_gpu ? npk * 12 * 4 : 16);
  Buffer& upin1 = buf(unet_ens ? npk * 13 * 4 : 16, true);
  Buffer& upout1 = buf(unet_ens ? npk * 12 * 4 : 16);
  // Vulkan network (unet_conv.comp, 2026-12-05): when the NPU model does not take this tile (no NPU / LiteRT:
  // F-Droid, phones without one) and the CPU network's weights load. LKRL_UNET_VK=0 keeps the CPU network,
  // =1 prefers Vulkan over the NPU.
  const int uk = prm.s == 1 ? 0 : 1;
  bool unet_vk = false;
  if (unet_gpu && unet_conv_.made()) {
    const char* ve = std::getenv("LKRL_UNET_VK");
    unet_vk = ve ? std::atoi(ve) != 0 : !unet_model_fits;
    if (unet_vk && !ugw_[uk].buf && !ugw_failed_[uk]) {
      std::vector<float> wv; std::string werr2;
      if (UnetGpuWeights(prm.s, &wv, &ugl_[uk], &werr2) && ugl_[uk].size() == 12) {
        // unet_conv.comp weights: per layer [co / 8][tap][input pair] x 8 outputs, fp16 pairs (2 uvec4); the
        // layer's .off becomes its uvec4 offset in ugq_. Biases stay fp32 in ugw_ at .boff.
        auto f2h = [](float f) -> uint32_t {   // round to nearest even fp16
          uint32_t x; std::memcpy(&x, &f, 4);
          const uint32_t sg = (x >> 16) & 0x8000u; int e = int((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
          if (e <= 0) { if (e < -10) return sg; m |= 0x800000u; const int sh = 14 - e; uint32_t h = m >> sh; if ((m >> (sh - 1)) & 1u) h += ((m & ((1u << (sh - 1)) - 1)) || (h & 1u)) ? 1u : 0u; return sg | h; }
          if (e >= 31) return sg | 0x7c00u;
          uint32_t h = sg | uint32_t(e) << 10 | (m >> 13);
          if ((m & 0x1000u) && ((m & 0x2fffu) != 0)) ++h;
          return h;
        };
        // [co block][tap][ci block][j] uvec4 = 4 fp16 input pairs of output j (unet_conv.comp)
        std::vector<uint32_t> wq;
        for (UnetGpuLayer& L : ugl_[uk]) {
          const int nt = L.stride == 0 ? 4 : 9, nbi = (L.ci + 7) / 8, ng = (L.co + 7) / 8;
          const int qoff = int(wq.size() / 4);
          for (int g = 0; g < ng; ++g)
            for (int t = 0; t < nt; ++t)
              for (int b = 0; b < nbi; ++b)
                for (int j = 0; j < 8; ++j)
                  for (int pp = 0; pp < 4; ++pp) {
                    const int co = g * 8 + j, c = b * 8 + 2 * pp;
                    auto w = [&](int ci) { return co < L.co && ci < L.ci ? wv[size_t(L.off) + (size_t(co) * nt + t) * L.ci + ci] : 0.0f; };
                    wq.push_back(f2h(w(c)) | f2h(w(c + 1)) << 16);
                  }
          L.off = qoff;
        }
        ugw_[uk] = gpu_->alloc(wv.size() * 4);
        ugq_[uk] = gpu_->alloc(wq.size() * 4);
        if (ugw_[uk].map && ugq_[uk].map) {
          std::memcpy(ugw_[uk].map, wv.data(), wv.size() * 4);
          std::memcpy(ugq_[uk].map, wq.data(), wq.size() * 4);
        } else { gpu_->free(ugw_[uk]); gpu_->free(ugq_[uk]); }
      }
      if (!ugw_[uk].map) { ugw_failed_[uk] = true; std::fprintf(stderr, "lkr-lite: vulkan unet unavailable: %s\n", werr2.c_str()); }
    }
    unet_vk = unet_vk && ugw_[uk].map;
  }
  const int uc0 = unet_vk ? ugl_[uk][0].co : 2, uc1 = unet_vk ? ugl_[uk][2].co : 2, uc2 = unet_vk ? ugl_[uk][4].co : 2;
  auto ublk = [](int c) { return size_t((c + 7) / 8) * 16; };   // bytes per pixel, channel-blocked fp16
  const size_t ub0 = unet_vk ? npk * ublk(uc0) : 16, ub1 = unet_vk ? npk / 4 * ublk(uc1) : 16, ub2 = unet_vk ? npk / 16 * ublk(uc2) : 16;
  Buffer* ua[7] = {&buf(ub0), &buf(ub0), &buf(ub0),   // A B F0 (fp16 NHWC)
                   &buf(ub1), &buf(ub1),              // T1 F1
                   &buf(ub2), &buf(ub2)};             // T2 T3
  bool hqs_on = false;
  if (inloop_hqs && !x_file) {   // x comes from the in-loop prior; mu stays 0 until its first run
    std::memset(xsb.map, 0, (nHR + 1) * 4);
    hqs_on = hqs_.made();
  }
  if (x_file) {
    float* xs = static_cast<float*>(xsb.map);
    std::memset(xs, 0, (nHR + 1) * 4);
    if (FILE* f = std::fopen(x_file, "rb")) {
      const size_t got = std::fread(xs, sizeof(float), nHR, f); std::fclose(f);
      xs[nHR] = std::getenv("LKRL_MU") ? float(std::atof(std::getenv("LKRL_MU"))) : 1.0f;
      hqs_on = got == nHR && xs[nHR] > 0.0f && hqs_.made();
      std::fprintf(stderr, "lkr-lite: HQS x %s (%zu of %zu), mu %.3g%s\n", x_file, got, size_t(nHR), xs[nHR], hqs_on ? "" : " OFF");
    }
  }
  Buffer& zstart = buf(cavg >= 2 ? nHR * 4 : 16);
  // GPU combine (mode 5, chroma from the average: the default); LKRL_HYB_CPU=1 / LKRL_CT keep the host path.
  const bool gpu_hyb = cavg == 5 && !std::getenv("LKRL_CT") && !std::getenv("LKRL_HYB_CPU");
  Buffer &zavgB = buf(gpu_hyb ? nHR * 4 : 16), &hybD = buf(gpu_hyb ? size_t(4) * H * W * 4 : 16),
         &hybO = buf(gpu_hyb ? nHR * 4 : 16, true);
  Buffer& y2 = buf(std::getenv("LKRL_FREQ") ? (nLR + 1) / 2 * 4 : 16, true);   // freq-robust samples (prototype)   // start image (hybrid modes >= 2)
  for (size_t i = 0; i < slot; ++i)
    if (!cache_[i].buf.map) return fail("buffer allocation");
  struct Reset { Gpu* g; ~Reset() { g->resetSets(); } } reset_sets{gpu_};

  // Start image (2026-11-19): RCD at 1x and 2x by default (user: everything for the 2x zipper on 1x too).
  const int rcd_env = std::getenv("LKRL_RCD") ? std::atoi(std::getenv("LKRL_RCD")) : (prm.direct_rgb ? 0 : 2);
  const int rcd_mode = prm.start_notch > 0 ? (rcd_env > 0 ? 1 : 0) : rcd_env;   // the notch is host-side
  const float mhc_mix = rcd_mode > 0 ? 1.0f : (prm.mhc_mix >= 0.0f ? prm.mhc_mix : (s == 1 ? 0.75f : 1.0f));
  const float jacobi_damp = prm.jacobi_damp >= 0.0f ? prm.jacobi_damp : 0.0f;
  // HDR bracket, physical lower bound (2026-11-20, real bracket IMG_20261120_151412_514): where the
  // reference is clipped the scene is at least its clip level (reference units: clip x the shortest
  // exposure). A frame's sample there that is darker (3 sigma below 0.9 x that) is not this scene: lamp
  // flicker caught off by a 1/400 s frame (LED tube at ~1 % of its normal level) or motion. Frame k's LR
  // point u maps to the reference at A u + t.
  std::vector<float> frames_lb;
  if (int(prm.exposure.size()) == K && std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; })) {
    const float cl = HalfRound(prm.clip);
    float emin = 1.0f;
    for (float v : prm.exposure) emin = std::min(emin, std::max(v, 1e-3f));
    const double ref_clip = double(cl) * emin;
    frames_lb.assign(frames, frames + nLR);
    std::vector<uint8_t> rc(size_t(h) * w);   // reference sample clipped itself
    for (size_t o = 0; o < rc.size(); ++o) rc[o] = frames[o] >= 1.015f * cl;
    // Pass 1: per clipped reference sample, how many bracket samples of its colour land there and how many
    // are impossibly dark. Flicker contradicts nearly all of them over the lamp; sub-pixel misalignment at
    // the edge of a clipped sky with branches only a few (real bracket HDR 3 window: dropping on any single
    // contradiction blew out recovered sky detail). Contradicted = > half of those in the 5 x 5 window.
    std::vector<uint16_t> n_all(size_t(h) * w, 0), n_con(size_t(h) * w, 0);
    // The reference sample of the SAME CFA colour nearest to where frame k's sample (i, j) lands: the
    // bound holds per colour (near the sun the reference's blue clips while red is legitimately darker).
    auto refPos = [&](int k, int i, int j, int* ii, int* jj) {
      const float* A = p.data() + size_t(k) * 6;
      const double x = A[0] * (j + 0.5) + A[1] * (i + 0.5) + A[2], yv = A[3] * (j + 0.5) + A[4] * (i + 0.5) + A[5];
      const int pi = i & 1, pj = j & 1;   // same parity = same colour (RGGB; the two greens count as one)
      *ii = 2 * int(std::floor((yv - 0.5 - pi) * 0.5 + 0.5)) + pi;
      *jj = 2 * int(std::floor((x - 0.5 - pj) * 0.5 + 0.5)) + pj;
      return *ii >= 0 && *jj >= 0 && *ii < h && *jj < w;
    };
    for (int k = 1; k < K; ++k) {
      if (std::fabs(prm.exposure[size_t(k)] - 1.0f) <= 1e-3f) continue;
      const double ek = std::max(double(prm.exposure[size_t(k)]), 1e-3);
      const float* fk = frames + size_t(k) * h * w;
      for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j) {
          const float v = fk[size_t(i) * w + j];
          int ii, jj;
          if (v >= cl || !refPos(k, i, j, &ii, &jj) || !rc[size_t(ii) * w + jj]) continue;
          const size_t o = size_t(ii) * w + jj;
          ++n_all[o];
          const double yy = std::max(double(v), 0.0);
          if (v < 0.9 * ref_clip - 3.0 * std::sqrt(std::max(prm.noise_a * yy / ek + prm.noise_b / (ek * ek), 0.0)))
            ++n_con[o];
        }
    }
    std::vector<uint8_t> con(size_t(h) * w, 0);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j) {
        if (!n_con[size_t(i) * w + j]) continue;
        int a = 0, c = 0;
        for (int di = -2; di <= 2; ++di)
          for (int dj = -2; dj <= 2; ++dj) {
            const int ii = i + di, jj = j + dj;
            if (ii < 0 || jj < 0 || ii >= h || jj >= w) continue;
            a += n_all[size_t(ii) * w + jj]; c += n_con[size_t(ii) * w + jj];
          }
        con[size_t(i) * w + j] = 2 * c > a;
      }
    // Pass 2: there and 2 px around, the bracket frames (exposure != 1) are dropped: the area merges
    // like a normal burst (the reference's clipped samples become white in the finish), no mixed
    // sources, no colour from the frames that saw another scene.
    std::vector<uint8_t> drop(size_t(h) * w, 0);
    for (int i = 0; i < h; ++i)
      for (int j = 0; j < w; ++j)
        if (con[size_t(i) * w + j])
          for (int di = -2; di <= 2; ++di)
            for (int dj = -2; dj <= 2; ++dj) {
              const int ii = i + di, jj = j + dj;
              if (ii >= 0 && jj >= 0 && ii < h && jj < w) drop[size_t(ii) * w + jj] = 1;
            }
    for (int k = 1; k < K; ++k) {
      if (std::fabs(prm.exposure[size_t(k)] - 1.0f) <= 1e-3f) continue;
      float* fk = frames_lb.data() + size_t(k) * h * w;
      for (int i = 0; i < h; ++i)
        for (int j = 0; j < w; ++j) {
          int ii, jj;
          if (refPos(k, i, j, &ii, &jj) && drop[size_t(ii) * w + jj] && fk[size_t(i) * w + j] < cl)
            fk[size_t(i) * w + j] = 1.01f * cl;   // invalid, not "clipped itself" (no white fill from it)
        }
    }
    frames = frames_lb.data();
  }
  PackHalf(frames, nLR, y.as<uint32_t>());   // fp16 frames, two per uint (shaders: yv())
  trace("raw-staged.f16", y.map, nLR * 2);
  if (!prm.exposure.empty()) trace("exposure.f32", prm.exposure.data(), prm.exposure.size()*4);
  if (dense_path) {
    for (int k = 0; k < K; ++k) {
      const float identity[6] = {1, 0, 0, 0, 1, 0};
      std::copy_n(identity, 6, pb.as<float>() + size_t(k) * 6);
    }
    std::memcpy(db.map, dense.data(), dense.size() * sizeof(float));
  } else {
    std::memcpy(pb.map, p.data(), p.size() * 4);
    std::memcpy(db.map, dloc.data(), dloc.size() * 4);
    if (fine) {
      if (prm.local_fine) std::memcpy(fxb.map, prm.local_fine, size_t(K) * nbf * 8);
      else std::fill_n(fxb.as<float>(), size_t(K) * nbf * 2, 1e9f);   // no own offsets: upfine resamples the 16 px field
      if (!upfine_.made()) upfine_ = gpu_->pipeline(spv::upfine, sizeof(spv::upfine), 3, sizeof(Push));
      if (!upfine_.made()) return fail("upfine pipeline");
      if (finelk_on && !finelk_.made()) finelk_ = gpu_->pipeline(spv::finelk, sizeof(spv::finelk), 6, sizeof(Push));
      if (finelk_on && !finelk_.made()) return fail("finelk pipeline");
      if (perpix_on && !perpix_.made()) perpix_ = gpu_->pipeline(spv::perpix, sizeof(spv::perpix), 6, sizeof(Push));
      if (perpix_on && !perpix_.made()) return fail("perpix pipeline");
    }
  }
  // HDR bracket: the start images demosaic the reference with its clipped samples filled from the
  // other frames (the data term still excludes them). frames stays the reference elsewhere.
  std::vector<float> ref_fused;
  std::vector<uint8_t> hdr_unfilled;   // reference samples clipped in every frame (white after the solve)
  std::vector<float> hdr_lower;        // physical lower bound where the reference clipped (0 elsewhere)
  const float* ref_start = frames;
  if (int(prm.exposure.size()) == K && std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; })) {
    hdr_unfilled.assign(size_t(h) * w, 0);
    hdr_lower.assign(size_t(h) * w, 0.0f);
    ref_fused = HdrFillReference(frames, K, h, w, p, prm.exposure, HalfRound(prm.clip), prm.noise_a, prm.noise_b, &hdr_unfilled, &hdr_lower);
    ref_start = ref_fused.data();
    trace("hdr-reference.f32", ref_start, size_t(h) * w * 4);
  }
  if (ref_fused.empty() && prm.start_ref) ref_start = prm.start_ref;   // block-CFA: Bayer view starts
  const bool own_ref = !ref_fused.empty() || prm.start_ref;
  Buffer& yref = buf(!own_ref ? 16 : (size_t(h) * w + 1) / 2 * 4, true);
  if (own_ref) PackHalf(ref_start, size_t(h) * w, yref.as<uint32_t>());
  {
    std::vector<float> rgb(size_t(3) * h * w), up(nHR);
    // Edge-directed start at 2x (RcdRggb, 2026-11-19): with the luma-guided chroma it removes the blue
    // trunk fringe; luma detail equal (+0.5..1 %). LKRL_RCD=0 = MHC, =1 also at 1x.
    // LKRL_RCD: 2 (default) = GPU RCD (rcd_start.comp, the app's vf_rcd), 1 = CPU RcdRggb, 0 = MHC.
    if (rcd_mode == 0 && mhc_mix > 0.0f) MhcCoherentRggb(ref_start, h, w, rgb.data());
    if (rcd_mode == 1) RcdRggb(ref_start, h, w, rgb.data());
    // z0 (weights / first motion steps) = LK-R's own start, pure MHC; only the merge starts from
    // the MHC + bilinear mix. Mixed z0 lowered chrome glints (IMG_20261107) vs LK-R.
    static const int z0_mhc = std::getenv("LKRL_Z0MHC") ? std::atoi(std::getenv("LKRL_Z0MHC")) : 1;
    if (z0_mhc && mhc_mix < 1.0f) {
      std::vector<float> m(rgb.size()), u0(nHR);
      if (mhc_mix > 0.0f) m = rgb; else MhcCoherentRggb(ref_start, h, w, m.data());
      UpsampleBilinear(m.data(), 3, h, w, s, u0.data());
      std::memcpy(z0.map, u0.data(), nHR * 4);
    }
    if (mhc_mix < 1.0f) {
      std::vector<float> bil(rgb.size());
      DemosaicBilinear(ref_start, h, w, bil.data());
      const float a = mhc_mix;
      for (size_t o = 0; o < rgb.size(); ++o) rgb[o] = a > 0.0f ? a * rgb[o] + (1.0f - a) * bil[o] : bil[o];
    }
    if (prm.start_notch > 0) {
      // Demodulate the three Bayer-period carriers of Y, box-average, remodulate, subtract.
      const int rr = prm.start_notch;
      const size_t n = size_t(h) * w;
      std::vector<double> c(n), box(n), tmp(n);
      for (int mode = 0; mode < 3; ++mode) {
        auto sgn = [&](int i, int j) { return ((mode == 0 ? i + j : mode == 1 ? i : j) & 1) ? -1.0 : 1.0; };
        for (int i = 0; i < h; ++i)
          for (int j = 0; j < w; ++j) {
            const size_t o = size_t(i) * w + j;
            c[o] = sgn(i, j) * (rgb[o] + rgb[n + o] + rgb[2 * n + o]) / 3.0;
          }
        for (int i = 0; i < h; ++i)   // separable box, clamped borders
          for (int j = 0; j < w; ++j) {
            double a = 0;
            for (int d = -rr; d <= rr; ++d) a += c[size_t(i) * w + std::min(std::max(j + d, 0), w - 1)];
            tmp[size_t(i) * w + j] = a / (2 * rr + 1);
          }
        for (int i = 0; i < h; ++i)
          for (int j = 0; j < w; ++j) {
            double a = 0;
            for (int d = -rr; d <= rr; ++d) a += tmp[size_t(std::min(std::max(i + d, 0), h - 1)) * w + j];
            box[size_t(i) * w + j] = a / (2 * rr + 1);
          }
        for (int i = 0; i < h; ++i)
          for (int j = 0; j < w; ++j) {
            const size_t o = size_t(i) * w + j;
            const float v = float(sgn(i, j) * box[o]);
            rgb[o] -= v; rgb[n + o] -= v; rgb[2 * n + o] -= v;
          }
      }
    }
    if (rcd_mode != 2) {
    UpsampleBilinear(rgb.data(), 3, h, w, s, up.data());
    // Research hook: start image from a file (planar 3 x HR float, Lite's scale). LKRL_Z_FILE_Z0=1 also as z0.
    if (const char* zf = std::getenv("LKRL_Z_FILE")) {
      if (FILE* f = std::fopen(zf, "rb")) {
        const size_t got = std::fread(up.data(), sizeof(float), nHR, f); std::fclose(f);
        std::fprintf(stderr, "lkr-lite: start image %s (%zu of %zu)\n", zf, got, size_t(nHR));
        if (std::getenv("LKRL_Z_FILE_Z0")) std::memcpy(z0.map, up.data(), nHR * 4);
      }
    }
    std::memcpy(z.map, up.data(), nHR * 4);
    if (cavg >= 2) std::memcpy(zstart.map, up.data(), nHR * 4);
    if (!(z0_mhc && mhc_mix < 1.0f)) std::memcpy(z0.map, up.data(), nHR * 4);
    trace("seed.f32",up.data(),nHR*4);
    trace("reference.f32",z0.map,nHR*4);
    }
  }
  Push q{};
  q.h = h; q.w = w; q.s = s; q.K = K; q.H = H; q.W = W; q.LB = LB; q.mode = 0;
  if (dense_path) q.LB = 1;
  q.a = prm.noise_a; q.b = prm.noise_b; q.clip = HalfRound(prm.clip); q.robk = prm.robust_k;
  q.tau = prm.robust_tau; q.rpow = std::max(prm.robust_pow, 1.0f);
  q.scale = float(std::ldexp(1.0, 28) / K);   // |r| <= 1, <= 4 s^2 taps per frame and HR pixel
  // HDR bracket: samples (and residuals) reach the clip level (> 1) in reference units.
  const bool hdr_in = int(prm.exposure.size()) == K &&
                      std::any_of(prm.exposure.begin(), prm.exposure.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; });
  if (hdr_in) q.scale /= std::ceil(std::max(prm.clip, 1.0f));
  q.dscale = q.scale;

  const uint32_t gx = uint32_t(K) * div_up(uint32_t(w), 16), gy = div_up(uint32_t(h), 16);
  VkDescriptorSet sResid0 = gpu_->set(resid_, {&z0, &y, &pb, &db, &r, &vm});
  // Research hook (learned rejection, 2026-12-05): LKRL_ORACLE_Z = truth image (planar 3 x HR, Lite scale). At every
  // LK-R weight refresh the weights become the oracle's: each sample's residual against the TRUTH under the solver's
  // own geometry, e = r*^2 / (a y + b); w = exp(-max(e - 1, 0) / LKRL_ORACLE_K) (default 4), LKRL_ORACLE_BIN=t: 0/1 at e > t.
  // LKRL_ORACLE_TRACE = path prefix: also writes the hand weights (.hand), oracle e (.e), residual (.r) and validity
  // (.vm), K x h x w float each, for training.
  const char* oracle_z = std::getenv("LKRL_ORACLE_Z");
  // LKRL_WNET = learned rejection weights (research, CPU): "WNT1" c + 4 conv 3x3 layers (torch layouts), inputs as
  // research trace_all.py feats (log1p r^2/var, hand w, log1p same-colour grad^2/var, valid, is-ref), sigmoid out.
  // LKRL_WNET overrides the app's model (lkr_wnet.bin); LKRL_WNET=0 off. 2x only by default (2026-12-05): trained on 2x
  // traces, free at 2x on the phone (rescue off pays for it), +0.85 s on the 1x crop; LKRL_WNET1=1 also at 1x.
  static const bool wnet1 = std::getenv("LKRL_WNET1") && std::atoi(std::getenv("LKRL_WNET1")) != 0;
  const char* wnet_file = (prm.s >= 2 || wnet1) ? WnetPath() : nullptr;
  // Rescue stays on with the learned weights (default 2026-12-05; LKRL_WNET_RESCUE=0 = off): the net alone falsely
  // rejected the aliasing perforated balcony of 133623 at 2x (yellow / cyan stripes, panel chroma 0.0163 old -> 0.0213);
  // with rescue 0.0181 (= UNet alone), synthetic gains kept (foliage +0.6, fence +0.3 vs hand, rest even).
  static const bool wnet_rescue = !(std::getenv("LKRL_WNET_RESCUE") && std::atoi(std::getenv("LKRL_WNET_RESCUE")) == 0);
  // GPU path (wnet_feat.comp + unet_conv.comp, default with LKRL_WNET; LKRL_WNET_CPU=1 = the CPU reference).
  // Weight floor for samples far brighter / darker than the prediction (wnet_floor.comp): the sigmoid never reaches 0,
  // moved background leaked into dark hair (33TJ purple hair, 2026-12-10). LKRL_WNET_FLOOR=0 = the raw network.
  static const float wnet_floor_f = std::getenv("LKRL_WNET_FLOOR") ? std::clamp(float(std::atof(std::getenv("LKRL_WNET_FLOOR"))), 0.0f, 0.9f) : 0.15f;
  const bool wnet_gpu = wnet_file && !std::getenv("LKRL_WNET_CPU") && wnet_feat_.made() && unet_conv_.made();
  if (wnet_gpu && wn_file_ != wnet_file) {   // weights: "WNT1" c, 4 conv 3x3 (5 -> c -> c -> c -> 1), torch layout
    gpu_->free(wnw_); gpu_->free(wnq_); wn_file_.clear();
    FILE* f = std::fopen(wnet_file, "rb"); char mg[4]; int32_t c = 0;
    std::vector<float> bias; std::vector<uint32_t> wq; bool okw = false;
    if (f && std::fread(mg, 1, 4, f) == 4 && std::fread(&c, 4, 1, f) == 1 && c > 0 && c <= 64) {
      okw = true;
      // "WNT2" (2026-12-05, phone cost): one 3x3 conv then 1x1 layers, ~3x fewer MACs than WNT1's four 3x3.
      // "WNT3" (2026-12-05, 1x cost): stride-2 3x3, 1x1, 1x1 at half resolution, tconv 2x2 stride 2 back up.
      const bool v2 = std::memcmp(mg, "WNT2", 4) == 0, v3 = std::memcmp(mg, "WNT3", 4) == 0;
      wn_half_ = v3;
      const int ci[4] = {5, c, c, c}, co[4] = {c, c, c, 1};
      for (int l = 0; l < 4 && okw; ++l) {
        const int nt = (v3 && l == 3) ? 4 : ((v2 || v3) && l > 0) ? 1 : 9;
        wn_nt_[l] = nt;
        std::vector<float> wt((size_t)co[l] * ci[l] * nt), wr(wt.size()), b(co[l]);
        okw = std::fread(wt.data(), 4, wt.size(), f) == wt.size() && std::fread(b.data(), 4, b.size(), f) == b.size();
        for (int o = 0; o < co[l]; ++o)   // torch conv [co][ci][k][k] / tconv [ci][co][2][2] -> [co][tap][ci]
          for (int i2 = 0; i2 < ci[l]; ++i2)
            for (int t = 0; t < nt; ++t)
              wr[(size_t(o) * nt + t) * ci[l] + i2] = nt == 4 ? wt[(size_t(i2) * co[l] + o) * 4 + t]
                                                              : wt[(size_t(o) * ci[l] + i2) * nt + t];
        wn_off_[l] = int(wq.size() / 4); wn_boff_[l] = int(bias.size());
        spv::PackConvF16(wr.data(), ci[l], co[l], nt, &wq);
        bias.insert(bias.end(), b.begin(), b.end());
      }
    }
    if (f) std::fclose(f);
    if (okw) {
      wnw_ = gpu_->alloc(bias.size() * 4); wnq_ = gpu_->alloc(wq.size() * 4);
      if (wnw_.map && wnq_.map) {
        std::memcpy(wnw_.map, bias.data(), bias.size() * 4); std::memcpy(wnq_.map, wq.data(), wq.size() * 4);
        wn_file_ = wnet_file; wn_c_ = c;
      }
    }
    if (wn_file_.empty()) return fail("LKRL_WNET: cannot load the weights");
  }
  const size_t wnb = wnet_gpu ? nLR * size_t((wn_c_ + 7) / 8) * 16 : 16;
  Buffer& wnF = buf(wnet_gpu ? nLR * 16 : 16);
  Buffer& wnA = buf(wnb);
  Buffer& wnB = buf(wnb);
  Buffer& ozt = buf(oracle_z ? nHR * 4 : 16);
  Buffer& or2 = buf(oracle_z || wnet_file ? nLR * 4 : 16, true);
  Buffer& ovm = buf(oracle_z || wnet_file ? nLR * 4 : 16, true);
  VkDescriptorSet sResidO = VK_NULL_HANDLE;
  if (oracle_z) {
    std::vector<float> zt(nHR);
    FILE* f = std::fopen(oracle_z, "rb");
    const bool okz = f && std::fread(zt.data(), 4, nHR, f) == nHR;
    if (f) std::fclose(f);
    if (!okz) return fail("LKRL_ORACLE_Z: cannot read the truth image");
    std::memcpy(ozt.map, zt.data(), nHR * 4);
    sResidO = gpu_->set(resid_, {&ozt, &y, &pb, &db, &or2, &ovm});
  }
  int oracle_calls = 0;
  VkDescriptorSet sErr = gpu_->set(werr_, {&r, &y, &e});
  VkDescriptorSet sAvg = gpu_->set(wavg_, {&e, &r});      // r is dead after werr: holds pre-spread weights
  VkDescriptorSet sAvgRes = gpu_->set(wavg_, {&e, &wrawb});   // residual weights for the guide AND test
  VkDescriptorSet sMinH = gpu_->set(wminh_, {&r, &e, &vm});
  // HDR: per-frame exposure e_k (+ the weight normaliser at index K) for wvalid / wminv.
  const bool hdr = hdr_in;
  Buffer& fx = buf(size_t(K + 2) * 4, true);
  float hdr_fmax = 1.0f;
  {
    float* f = fx.as<float>();
    for (int k = 0; k < K; ++k) {
      f[k] = hdr ? std::max(prm.exposure[size_t(k)], 1e-3f) : 1.0f;
      hdr_fmax = std::max(hdr_fmax, f[k] * f[k]);   // read-noise limit of the inverse-variance ratio
    }
    f[K] = hdr_fmax;
    float emin = 1.0f;
    for (int k = 0; k < K; ++k) emin = std::min(emin, f[k]);
    f[K + 1] = hdr ? prm.clip * emin : 0.0f;   // reference's clip level (prm.clip = the shortest frame's)
  }
  VkDescriptorSet sMinV = gpu_->set(wminv_, {&e, &wt, &vm, &y, &fx});
  // adj.comp built for this scale (half the Mali registers at 1x); LKRL_ADJ_GENERIC = the pc.s build (A/B).
  static const bool adj_generic = std::getenv("LKRL_ADJ_GENERIC") && std::atoi(std::getenv("LKRL_ADJ_GENERIC")) != 0;
  const Pipeline& adjP = adj_generic ? adj_ : (s == 2 ? adj_s2_ : adj_s1_);
  VkDescriptorSet sAdj = gpu_->set(adjP, {&z, &y, &pb, &db, &wt, &acc, &cov});
  // Catmull-Rom forward model (experiment): LKRL_CUBIC bits 1 merge steps (U and U^T), 2 motion steps, 4 weight residual.
  static const int cubic = std::getenv("LKRL_CUBIC") ? std::atoi(std::getenv("LKRL_CUBIC")) : 0;
  auto lazy = [&](Pipeline& q, const uint32_t* code, size_t bytes, int nb_, size_t push) {
    if (!q.made()) q = gpu_->pipeline(code, bytes, nb_, push);
    return q.made();
  };
  if (((cubic & 1) && !lazy(adj_cubic_, spv::adj_cubic, sizeof(spv::adj_cubic), 7, sizeof(Push))) ||
      ((cubic & 2) && (!lazy(jac_cubic_, spv::jac_cubic, sizeof(spv::jac_cubic), 6, sizeof(Push)) ||
                       !lazy(jacblk_cubic_, spv::jacblk_cubic, sizeof(spv::jacblk_cubic), 6, sizeof(Push)))) ||
      ((cubic & 4) && !lazy(kresid_cubic_, spv::lkr_resid_cubic, sizeof(spv::lkr_resid_cubic), 6, sizeof(KPush))))
    return fail("cubic pipelines");
  const Pipeline& jacP = (cubic & 2) ? jac_cubic_ : jac_;
  const Pipeline& jacblkP = (cubic & 2) ? jacblk_cubic_ : jacblk_;
  const Pipeline& kresidP = (cubic & 4) ? kresid_cubic_ : kresid_;
  VkDescriptorSet sAdjC = (cubic & 1) ? gpu_->set(adj_cubic_, {&z, &y, &pb, &db, &wt, &acc, &cov}) : VK_NULL_HANDLE;
  // LKRL_ADJ_WG=1: workgroup-per-tile adjoint (bit-identical acc; phone A/B 2026-11-14: no gain, atomics
  // are not adj's cost -- off).
  static const bool adj_workgroup = std::getenv("LKRL_ADJ_WG") && std::atoi(std::getenv("LKRL_ADJ_WG")) != 0;
  const bool adj_old = dense_path || !adj_workgroup;
  VkDescriptorSet sAdjW = adj_old ? VK_NULL_HANDLE : gpu_->set(adjwg_, {&z, &y, &pb, &db, &wt, &acc, &cov});
  const uint32_t gxw = div_up(uint32_t(w), 16), gyw = div_up(uint32_t(h), 16);
  VkDescriptorSet sAdjF = gpu_->set(adjP, {&z, &y2, &pb, &db, &vm, &acc, &cov});   // freq-robust average
  VkDescriptorSet sGStats = gpu_->set(gstats_, {&y, &gm, &gv});
  VkDescriptorSet sGuide = gpu_->set(wguide_, {&gm, &gv, &pb, &db, &r});
  const uint32_t gqx = div_up(uint32_t(w / 2), 16), gqy = div_up(uint32_t(h / 2), 16);
  // LK-R weight chain descriptor sets (bindings exactly as lkr_solver.cpp; r, e: Lite scratch).
  VkDescriptorSet kRT = VK_NULL_HANDLE, kTDet = VK_NULL_HANDLE, kTH = VK_NULL_HANDLE, kWT = VK_NULL_HANDLE,
                  kWV = VK_NULL_HANDLE, kWD = VK_NULL_HANDLE, kG = VK_NULL_HANDLE, kMH = VK_NULL_HANDLE,
                  kM = VK_NULL_HANDLE, kV = VK_NULL_HANDLE;
  if (lkw) {
    kRT = gpu_->set(kresidP, {&z0, &y, &pb, &rrt, &db, &vm});
    kTDet = gpu_->set(ktdet_, {&rrt, &y, &tdetb, &db});
    kTH = gpu_->set(kth_, {&rrt, &y, &rwt2, &wvt2, &tdetb});
    kWT = gpu_->set(kt_, {&rrt, &y, &rwt2, &wtr, &wvt2, &kebuf});
    kWV = gpu_->set(ktv_, {&kebuf, &rwt2, &wvt2, &r, &e, &wrawb, &s3, &s4});
    kWD = gpu_->set(ktd_, {&kebuf, &y, &wtr, &r, &e, &wrawb, &s3, &s4});
    kG = gpu_->set(kguide_, {&gm, &gv, &pb, &wrawb, &db, &wtr});
    kMH = gpu_->set(kminh_, {&wrawb, &wtr, &kebuf});
    kM = gpu_->set(kmin_, {&rrt, &kebuf, &s3, &wl, &s5});
    kV = gpu_->set(wvalid_, {&wl, &vm, &wt, &y, &fx});
  }
  KPush kq{};
  kq.h = h; kq.w = w; kq.s = s; kq.K = K; kq.H = H; kq.W = W; kq.kOff = q.LB; kq.mode = 0;
  kq.f0 = 1e-9f; kq.f2 = HalfRound(prm.clip); kq.f3 = prm.robust_tau;
  kq.rob_a = prm.noise_a; kq.rob_b = prm.noise_b; kq.rob_k = prm.robust_k;
  kq.rob_on = (prm.robust && prm.noise_b > 0) ? std::max(1.0f, prm.robust_pow) : 0.0f;
  const bool ktemporal = prm.temporal_k > 0.0f && prm.robust_spread > 0;
  VkDescriptorSet sAdjPlain = noise_scale ? gpu_->set(adjP, {&z, &y, &pb, &db, &vm, &acc, &cov1}) : VK_NULL_HANDLE;
  // Final residual vs z (motion look): written to e, validity to r (both dead by then).
  VkDescriptorSet sResidZ = resid_out ? gpu_->set(resid_, {&z, &y, &pb, &db, &e, &r}) : VK_NULL_HANDLE;
  VkDescriptorSet sUpd = gpu_->set(zupd_, {&z, &acc, &cov, &dvb});
  VkDescriptorSet sJac = gpu_->set(jacP, {&z, &y, &pb, &db, &wt, &part});
  VkDescriptorSet sBlk = gpu_->set(jacblkP, {&z, &y, &pb, &db, &wt, &blk});
  Push qg = q;
  qg.mode = prm.gn_weights == 1 ? 1 : 0;   // 1: motion steps need no robust weights (refreshed lazily)
  VkDescriptorSet sSolveBlk = gpu_->set(solveblk_, {&blk, &db, &dtmp});
  float lam = prm.local_lambda;
  if (prm.auto_local_lambda) {
    const float sl = std::sqrt(std::max(prm.noise_a * 0.18f + prm.noise_b, 0.0f));
    lam = std::min(5.0f, lam * std::max(1.0f, (sl / 0.0025f) * (sl / 0.0025f)));
  }
  gpu_->profile(prm.profile);

  bool need_cov = true, weights_stale = false, chain_done = false, rescued = false;
  bool ne_stale = true;   // the sums follow the weights and the geometry
  bool ne_delta = false;  // the sums hold the rescue merge's weights (s4): add only the change
  bool ne_delta_vm = false;   // the delta's old weights are vm (else s4)
  bool wvalid_skip = false;   // weights(): leave wt to the rescue that follows
  bool cov1_done = false; // cov1 (plain coverage) taken from the rescue's weight-1 sums
  if (ne) {
    if (!nes_.made()) nes_ = gpu_->pipeline(spv::nes, sizeof(spv::nes), 9, sizeof(Push));
    if (!ne_apply_.made()) ne_apply_ = gpu_->pipeline(spv::ne_apply, sizeof(spv::ne_apply), 5, sizeof(Push));
    if (!ne_zupd_.made()) ne_zupd_ = gpu_->pipeline(spv::ne_zupd, sizeof(spv::ne_zupd), 7, sizeof(Push));
    if (!nes_.made() || !ne_apply_.made() || !ne_zupd_.made()) return fail("ne pipelines");
  }
  VkDescriptorSet sNes = ne ? gpu_->set(nes_, {&nelk, &y, &pb, &db, &wt, &acc, &cov, &ne2, &s4}) : VK_NULL_HANDLE;
  VkDescriptorSet sNesVm = ne ? gpu_->set(nes_, {&nelk, &y, &pb, &db, &vm, &acc, &cov, &ne2, &s4}) : VK_NULL_HANDLE;    // weights = validity
  VkDescriptorSet sNesDvm = ne ? gpu_->set(nes_, {&nelk, &y, &pb, &db, &wt, &acc, &cov, &ne2, &vm}) : VK_NULL_HANDLE;   // delta from validity
  VkDescriptorSet sNeApply = ne ? gpu_->set(ne_apply_, {&z, &nelk, &ne2, &acc, &cov}) : VK_NULL_HANDLE;
  VkDescriptorSet sNeZupd = ne ? gpu_->set(ne_zupd_, {&z, &nelk, &ne2, &dvb, &ztb, &acc, &cov}) : VK_NULL_HANDLE;
  // LKRL_NE_FUSE=0: separate ne_apply + zupd for the cached-divisor steps (A/B; the fused pass is bit-identical).
  static const bool ne_fuse = !(std::getenv("LKRL_NE_FUSE") && std::atoi(std::getenv("LKRL_NE_FUSE")) == 0) &&
                              !std::getenv("LKRL_CDFIT") && !std::getenv("LKRL_NO_DVCACHE") && !std::getenv("LKRL_UPDSMOOTH");
  bool ne_fused = false;
  Push ne_am{};
  const int fitK = std::getenv("LKRL_FITK") ? std::min(std::max(std::atoi(std::getenv("LKRL_FITK")), 1), K) : K;
  std::vector<float> zavg;
  auto weights = [&]() {   // robust weights vs the reference-only start image, current geometry
    ne_stale = true;
    ne_delta = false;
    if (lkw && chain_done && prm.lkr_weights_once) {   // keep LK-R's weights, new validity only
      gpu_->dispatch(resid_, sResid0, &q, gx, gy);
      gpu_->dispatch(wvalid_, kV, &q, div_up(uint32_t(nLR), 256));
      need_cov = true;
      weights_stale = false;
      return;
    }
    if (lkw) {   // LK-R's chain, same order and push values as lkr_solver.cpp (guide on)
      chain_done = true;
      if (ktemporal && kq.rob_on > 0.5f) {
        KPush qt = kq; qt.rob_k = prm.temporal_k; qt.f3 = prm.temporal_tau;
        // The temporal warp also writes validity for the final weight pass.
        gpu_->dispatch(kresidP, kRT, &qt, gx, gy, 1);
        KPush qd = qt; qd.f0 = prm.temporal_detail; qd.f1 = prm.temporal_dark_wide ? 1.0f : 0.0f;
        qd.f2 = prm.temporal_dark_level;
        KPush qh = qd; qh.f1 = 0.0f;
        const uint32_t g1 = div_up(uint32_t(w), 16);
        KPush qdet = qd;   // motion gate scale: the misregistration tolerance (LKRL_TDGATE A/B, 0 = off)
        static const float tdgate = std::getenv("LKRL_TDGATE") ? float(std::atof(std::getenv("LKRL_TDGATE"))) : prm.robust_tau;
        // Every scale (user 2026-11-19; at 1x it measured -10 % fine detail on the car-burst plate crop).
        qdet.rob_k = !dense_path && prm.local_block > 0 ? tdgate : 0.0f;
        static const float tdspread = std::getenv("LKRL_TDSPREAD") ? float(std::atof(std::getenv("LKRL_TDSPREAD"))) : 2.0f;
        static const float residual_sigma = std::getenv("LKRL_TDRESID")
            ? float(std::atof(std::getenv("LKRL_TDRESID"))) : 0.0f;
        // Brackets need exposure-specific residual variance before using this test.
        qdet.f1 = hdr ? 0.0f : residual_sigma;
        qdet.f2 = tdspread;   // 2 = field curvature (default), 1 = neighbour disagreement, 0 = offset size
        if (qd.f0 > 0.0f) gpu_->dispatch(ktdet_, kTDet, &qdet, g1, gy, uint32_t(K));
        gpu_->dispatch(kth_, kTH, &qh, g1, gy, uint32_t(K));
        gpu_->dispatch(kt_, kWT, &qd, g1, gy, uint32_t(K));
        if (prm.temporal_dark_wide) {
          gpu_->dispatch(ktv_, kWV, &qd, g1, gy, uint32_t(K));
          gpu_->dispatch(ktd_, kWD, &qd, g1, gy, uint32_t(K));
        }
      } else {
        gpu_->fill(wtr, 0x3f800000u);   // 1.0f: no temporal gate
      }
      KPush qg = kq; qg.f0 = prm.guide; qg.f1 = 0.0f;
      // Guide AND residual (LK-R guide_residual): the guide's local colour means miss wind-moved
      // leaves (IMG_20261112_125318_179: 12.1 / 16 frames merged on them -> blur). w = min(guide,
      // residual^a), residual = Lite's weight_e Cauchy test vs the reference start, into wrawb.
      static const float gres = std::getenv("LKRL_GRES") ? float(std::atof(std::getenv("LKRL_GRES"))) : prm.guide_residual;
      if (gres > 0.0f) {
        gpu_->dispatch(resid_, sResid0, &q, gx, gy);
        gpu_->dispatch(werr_, sErr, &q, gx, gy);
        gpu_->dispatch(wavg_, sAvgRes, &q, gx, gy);
        qg.f1 = gres;
      } else if (!ktemporal || kq.rob_on <= 0.5f) {
        gpu_->dispatch(resid_, sResid0, &q, gx, gy);
      }
      gpu_->dispatch(kguide_, kG, &qg, gqx, gqy, uint32_t(K));
      KPush qm = kq; qm.f3 = float(prm.robust_spread);
      const uint32_t g1 = div_up(uint32_t(w), 16);
      gpu_->dispatch(kminh_, kMH, &qm, g1, gy, uint32_t(K));
      gpu_->dispatch(kmin_, kM, &qm, g1, gy, uint32_t(K));
      static const float tsm = std::getenv("LKRL_TSMOOTH") ? float(std::atof(std::getenv("LKRL_TSMOOTH"))) : 0.0f;
      if (tsm > 0.0f && K > 3) {
        // Steady rejection (prototype): each non-reference frame's weight blended with its neighbours'
        // (frames 1..K-1, same LR sample) by tsm, so a sample does not flip in and out frame to frame.
        if (!gpu_->submit()) return;
        gpu_->begin();
        float* Wl = wl.as<float>();
        const size_t n1 = size_t(h) * w;
        std::vector<float> o(size_t(K) * n1);
        std::memcpy(o.data(), Wl, o.size() * 4);
        for (int k = 1; k < K; ++k) {
          const int a = k > 1 ? k - 1 : k + 1, b = k < K - 1 ? k + 1 : k - 1;
          for (size_t i = 0; i < n1; ++i) {
            const float v = o[size_t(k) * n1 + i], nb = 0.5f * (o[size_t(a) * n1 + i] + o[size_t(b) * n1 + i]);
            Wl[size_t(k) * n1 + i] = (1.0f - tsm) * v + tsm * nb;
          }
        }
      }
      if (wnet_gpu && !oracle_z && !(wn_half_ && ((h | w) & 1))) {   // LKRL_WNET on the GPU: features -> 4 convs (frames stacked) -> sigmoid into wl
        if (std::getenv("LKRL_WNET_LOG")) std::fprintf(stderr, "wnet run K %d %dx%d\n", K, w, h);
        gpu_->dispatch(resid_, gpu_->set(resid_, {&z, &y, &pb, &db, &or2, &ovm}), &q, gx, gy);
        gpu_->dispatch(wnet_feat_, gpu_->set(wnet_feat_, {&or2, &ovm, &wl, &y, &wnF}), &q, div_up(uint32_t(nLR), 256));
        Buffer* io[5] = {&wnF, &wnA, &wnB, &wnA, &wl};
        const int ci[4] = {5, wn_c_, wn_c_, wn_c_}, co[4] = {wn_c_, wn_c_, wn_c_, 1};
        for (int l = 0; l < 4; ++l) {
          Push cp = q;
          // WNT3: layer 0 stride 2 (full -> half), 1-2 at half, 3 tconv (half -> full); else all full resolution.
          const bool hf = wn_half_;
          const int ih = (hf && l > 0) ? h / 2 : h, iw = (hf && l > 0) ? w / 2 : w;
          const int oh = (hf && l < 3) ? h / 2 : h, ow = (hf && l < 3) ? w / 2 : w;
          cp.h = K * ih; cp.w = iw; cp.H = K * oh; cp.W = ow; cp.K = ci[l]; cp.LB = co[l];
          cp.s = (hf && l == 0) ? 2 : (hf && l == 3) ? 0 : 1;
          cp.mode = (l < 3 ? 1 : (4 | 16)) | (wn_nt_[l] == 1 ? 32 : 0);
          cp.clip = float(wn_off_[l]); cp.robk = float(wn_boff_[l]); cp.dscale = float(ih);
          gpu_->dispatch(unet_conv_, gpu_->set(unet_conv_, {io[l], io[l + 1], &wnw_, io[l], &wnq_}), &cp,
                         div_up(uint32_t(ow), unet_safe_ ? 8 : 16), div_up(uint32_t(K * oh), unet_safe_ ? 8 : 16), div_up(uint32_t(co[l]), 8));
        }
        if (wnet_floor_f > 0.0f && wnet_floor_.made()) {
          Push fp = q; fp.tau = wnet_floor_f;
          gpu_->dispatch(wnet_floor_, gpu_->set(wnet_floor_, {&or2, &y, &wl}), &fp, div_up(uint32_t(nLR), 256));
        }
        if (const char* dp = std::getenv("LKRL_WNET_DUMP")) {   // research: last refresh's weights + residuals (K x h x w each)
          if (!gpu_->submit()) return;
          gpu_->begin();
          if (FILE* f = std::fopen(dp, "wb")) {
            const int32_t hd[3] = {K, h, w}; const float nm[2] = {q.a, q.b};
            std::fwrite(hd, 4, 3, f); std::fwrite(nm, 4, 2, f);
            std::fwrite(wl.map, 4, nLR, f); std::fwrite(or2.map, 4, nLR, f); std::fwrite(ovm.map, 4, nLR, f); std::fclose(f);
          }
        }
      }
      if (wnet_file && !wnet_gpu && !oracle_z) {   // LKRL_WNET_CPU=1: learned weights into wl (CPU reference)
        gpu_->dispatch(resid_, gpu_->set(resid_, {&z, &y, &pb, &db, &or2, &ovm}), &q, gx, gy);
        if (!gpu_->submit()) return;
        gpu_->begin();
        static std::vector<std::vector<float>> WW, WB; static int wc = 0;
        if (WW.empty()) {
          FILE* f = std::fopen(wnet_file, "rb"); char mg[4]; int32_t c = 0;
          if (f && std::fread(mg, 1, 4, f) == 4 && std::fread(&c, 4, 1, f) == 1) {
            wc = c; const int ci[4] = {5, c, c, c}, co[4] = {c, c, c, 1};
            for (int l = 0; l < 4; ++l) {
              WW.emplace_back(size_t(co[l]) * ci[l] * 9); WB.emplace_back(co[l]);
              if (std::fread(WW.back().data(), 4, WW.back().size(), f) != WW.back().size() || std::fread(WB.back().data(), 4, co[l], f) != size_t(co[l])) { WW.clear(); break; }
            }
          }
          if (f) std::fclose(f);
          if (WW.empty()) { std::fprintf(stderr, "lkr-lite: LKRL_WNET: bad weights\n"); std::abort(); }
        }
        auto h2f = [](uint16_t hv) {
          const uint32_t sg = uint32_t(hv & 0x8000u) << 16, ex = (hv >> 10) & 31u, mn = hv & 0x3ffu;
          uint32_t bits;
          if (ex == 0) { if (!mn) bits = sg; else { float v = std::ldexp(float(mn), -24); std::memcpy(&bits, &v, 4); bits |= sg; } }
          else if (ex == 31) bits = sg | 0x7f800000u | (mn << 13);
          else bits = sg | ((ex + 112) << 23) | (mn << 13);
          float o; std::memcpy(&o, &bits, 4); return o;
        };
        const uint16_t* yh16 = static_cast<const uint16_t*>(y.map);
        const float* rr = or2.as<float>(); const float* rv = ovm.as<float>();
        float* Wl = wl.as<float>();
        const size_t n1 = size_t(h) * w;
        std::vector<std::thread> th;
        for (int k0 = 0; k0 < K; ++k0) th.emplace_back([&, k0] {
          const size_t o = size_t(k0) * n1;
          std::vector<float> yy(n1), a(5 * n1), b, cbuf;
          for (size_t i = 0; i < n1; ++i) yy[i] = h2f(yh16[o + i]);
          for (int yy0 = 0; yy0 < h; ++yy0)
            for (int xx = 0; xx < w; ++xx) {
              const size_t i = size_t(yy0) * w + xx;
              const float var = std::max(q.a * std::max(yy[i], 0.0f) + q.b, 1e-12f);
              auto Y = [&](int yq, int xq) { return yy[size_t(std::min(std::max(yq, 0), h - 1)) * w + std::min(std::max(xq, 0), w - 1)]; };
              const float gx2 = Y(yy0, xx + 2) - Y(yy0, xx - 2), gy2 = Y(yy0 + 2, xx) - Y(yy0 - 2, xx);
              a[i] = rv[o + i] > 0.0f ? std::log1p(rr[o + i] * rr[o + i] / var) : 0.0f;
              a[n1 + i] = Wl[o + i];
              a[2 * n1 + i] = std::log1p(0.5f * (gx2 * gx2 + gy2 * gy2) / var);
              a[3 * n1 + i] = rv[o + i];
              a[4 * n1 + i] = k0 == 0 ? 1.0f : 0.0f;
            }
          const int ci[4] = {5, wc, wc, wc}, co[4] = {wc, wc, wc, 1};
          for (int l = 0; l < 4; ++l) {
            b.assign(size_t(co[l]) * n1, 0.0f);
            for (int c2 = 0; c2 < co[l]; ++c2) {
              float* bo = &b[size_t(c2) * n1];
              std::fill(bo, bo + n1, WB[l][c2]);
              for (int c1 = 0; c1 < ci[l]; ++c1) {
                const float* ai = &a[size_t(c1) * n1];
                const float* wk = &WW[l][(size_t(c2) * ci[l] + c1) * 9];
                for (int t = 0; t < 9; ++t) {
                  const int dy = t / 3 - 1, dx = t % 3 - 1; const float wv = wk[t];
                  for (int yq = std::max(0, -dy); yq < std::min(h, h - dy); ++yq) {
                    const float* src = ai + size_t(yq + dy) * w; float* dst = bo + size_t(yq) * w;
                    for (int xq = std::max(0, -dx); xq < std::min(w, w - dx); ++xq) dst[xq] += wv * src[xq + dx];
                  }
                }
              }
              if (l < 3) for (size_t i = 0; i < n1; ++i) bo[i] = std::max(bo[i], 0.0f);
            }
            a.swap(b);
          }
          for (size_t i = 0; i < n1; ++i) Wl[o + i] = 1.0f / (1.0f + std::exp(-a[i]));
        });
        for (auto& t : th) t.join();
      }
      if (oracle_z) {   // LKRL_ORACLE_Z (see above): oracle weights into wl
        gpu_->dispatch(resid_, sResidO, &q, gx, gy);
        if (!gpu_->submit()) return;
        gpu_->begin();
        static const float ok_k = std::getenv("LKRL_ORACLE_K") ? float(std::atof(std::getenv("LKRL_ORACLE_K"))) : 4.0f;
        static const float ok_bin = std::getenv("LKRL_ORACLE_BIN") ? float(std::atof(std::getenv("LKRL_ORACLE_BIN"))) : 0.0f;
        const float* rr = or2.as<float>();
        const float* rv = ovm.as<float>();
        const uint16_t* yh16 = static_cast<const uint16_t*>(y.map);
        auto h2f = [](uint16_t h) {
          const uint32_t sg = uint32_t(h & 0x8000u) << 16, ex = (h >> 10) & 31u, mn = h & 0x3ffu;
          uint32_t bits;
          if (ex == 0) { if (!mn) bits = sg; else { float v = std::ldexp(float(mn), -24); std::memcpy(&bits, &v, 4); bits |= sg; } }
          else if (ex == 31) bits = sg | 0x7f800000u | (mn << 13);
          else bits = sg | ((ex + 112) << 23) | (mn << 13);
          float o; std::memcpy(&o, &bits, 4); return o;
        };
        float* Wl = wl.as<float>();
        static const bool okeep = std::getenv("LKRL_ORACLE_KEEP") != nullptr;   // trace only: keep the hand weights
        std::vector<float> ev(nLR), hand, yv(nLR);
        if (std::getenv("LKRL_ORACLE_TRACE")) hand.assign(Wl, Wl + nLR);
        for (size_t i = 0; i < nLR; ++i) {
          yv[i] = h2f(yh16[i]);
          const float var = std::max(q.a * std::max(yv[i], 0.0f) + q.b, 1e-12f);
          const float e1 = rr[i] * rr[i] / var;
          ev[i] = rv[i] > 0.0f ? e1 : -1.0f;
          if (!okeep) Wl[i] = ok_bin > 0.0f ? (e1 > ok_bin ? 0.0f : 1.0f) : std::exp(-std::max(e1 - 1.0f, 0.0f) / ok_k);
        }
        if (const char* tp = std::getenv("LKRL_ORACLE_TRACE")) {
          const std::string base = std::string(tp) + "." + std::to_string(oracle_calls);
          auto dump = [&](const char* ext, const float* d) {
            if (FILE* g = std::fopen((base + ext).c_str(), "wb")) { std::fwrite(d, 4, nLR, g); std::fclose(g); }
          };
          dump(".hand", hand.data()); dump(".e", ev.data()); dump(".y", yv.data());
          // the solver's own residual and validity (current z) for the network's inputs
          gpu_->dispatch(resid_, gpu_->set(resid_, {&z, &y, &pb, &db, &or2, &ovm}), &q, gx, gy);
          if (!gpu_->submit()) return;
          gpu_->begin();
          dump(".r", or2.as<float>()); dump(".vm", ovm.as<float>());
          if (FILE* g = std::fopen((base + ".meta").c_str(), "w")) { std::fprintf(g, "%d %d %d %g %g\n", K, h, w, q.a, q.b); std::fclose(g); }
        }
        ++oracle_calls;
      }
      if (!wvalid_skip) gpu_->dispatch(wvalid_, kV, &q, div_up(uint32_t(nLR), 256));
      need_cov = true;
      weights_stale = false;
      return;
    }
    gpu_->dispatch(resid_, sResid0, &q, gx, gy);
    gpu_->dispatch(werr_, sErr, &q, gx, gy);
    if (!guide || prm.guide_mode == 1) gpu_->dispatch(wavg_, sAvg, &q, gx, gy);
    if (guide) {
      Push g = q; g.robk = prm.guide; g.mode = prm.guide_mode;
      gpu_->dispatch(wguide_, sGuide, &g, gqx, gqy, uint32_t(K));
    }
    Push m = q; m.mode = prm.robust_spread;
    gpu_->dispatch(wminh_, sMinH, &m, gx, gy);
    gpu_->dispatch(wminv_, sMinV, &m, gx, gy);
    need_cov = true;
    weights_stale = false;
  };
  auto submit = [&]() -> bool { ++S.submits; return gpu_->submit(); };
    gpu_->begin();
  if (rcd_mode == 2) {   // GPU RCD start: reference frame (fp16, frame 0 of y) -> LR RGB -> x s into z
    Buffer &rcdS = buf(size_t(h) * w * 16), &rcdC = buf(size_t(h) * w * 16);
    VkDescriptorSet rS = gpu_->set(rcd_start_, {!own_ref ? &y : &yref, &rcdS, &rcdC, &z});
    Push rq = q;
    for (int m = 0; m < 4; ++m) {
      rq.mode = m;
      gpu_->dispatch(rcd_start_, rS, &rq, div_up(uint32_t(w), m == 0 ? 8u : 16u), div_up(uint32_t(h), 8));
    }
    rq.mode = 4; gpu_->dispatch(rcd_start_, rS, &rq, div_up(uint32_t(W), 8), div_up(uint32_t(H), 8));
    gpu_->copy(z, z0, nHR * 4);
    if (cavg >= 2) gpu_->copy(z, zstart, nHR * 4);
  }
  gpu_->fill(acc, 0);
  if (guide) gpu_->dispatch(gstats_, sGStats, &q, gqx, gqy, uint32_t(K));
  weights_stale = true;
  // 2026-11-20: 1x 3 -> 1 motion step (GJJJ; the tile LK prefetch already aligns): vs GGJJJ 64-70 dB on 4
  // bursts (day, night, two shakier), fine detail -0.9..+0.5 %, no visible change. GGJJJ alone: phone -0.8 s.
  // 2026-11-14 (hybrid merge): 1x 5 -> 3 merge steps (real detail 0.99-1.01), 2x 10 -> 8 (finest band 0.94).
  // Finish geometry against the reference-only start before the average or
  // reconstruction can blur it. A late G fitted the intermediate merge instead.
  // G steps stay (2026-12-05): dropping them looked free on the synthetic set (>= -0.09 dB) but no-G / GJJ were
  // rejected before on REAL hold-out bursts (car +5 %, b125 +3.5 % error); synthetic motion misjudges G. 2x with the UNet: 5 merge steps instead of 8 (same total LK-R steps, UNet before 6 and 8): within 0.05 dB
  // on the synthetic set (fence +0.2), ~3 fewer adj_s2 + cdupd per tile. 4 steps was fragile (fence 27.8 dB at 5+7).
  std::string sched = !prm.schedule.empty() ? prm.schedule : (s == 1 ? "GJJJ" : (unet_default ? "GGGJJJJJ" : "GGGJJJJJJJJ"));
  // Hybrid chroma: the shift-and-add average after the first motion steps (its chroma, the fit's luma).
  if (cavg && sched.find('A') == std::string::npos) {
    const size_t at = sched.find('J');
    sched.insert(at == std::string::npos ? sched.size() : at, 1, 'A');
  }
  // LK-R's N data steps are emulated over the WHOLE schedule: each merge step applies the response of
  // N / (merge steps) LK-R steps. (Applying all N at every merge step over-converged sparsely covered
  // pixels: a Bayer colour maze on moving subjects and grass at 2x, 1.9x LK-R's.)
  const int n_merge = std::max(1, int(std::count(sched.begin(), sched.end(), 'J')));
  const float steps_per_merge = prm.lkr_steps / float(n_merge);
  // Desktop experiment. Search once after the leading motion updates,
  // before the first weighted fusion pass. The normal path allocates nothing.
  const char* search_opt = std::getenv("LKRL_LOCAL_SEARCH");
  const int search_mode = search_opt ? std::atoi(search_opt) : 0;
  bool local_search_pending = search_mode > 0 && !dense_path &&
                              !hdr && K > 1 && !prm.direct_rgb;
  if (local_search_pending && !local_search_.made()) {
    gpu_->destroy(local_search_);
    local_search_ = gpu_->pipeline(spv::local_search, sizeof(spv::local_search), 5, sizeof(Push));
  }
  local_search_pending = local_search_pending && local_search_.made();
  int trace_j = 0;
  // Default bit 0 only (the start pass against z0), 2026-12-03: the passes against the merged z (bits 2, 3) misfit
  // the moving car's plate text in 184641 at 2x (fine detail 0.132 HEAD -> 0.109; bit 0 only 0.131) with the same
  // frame count. Align bench (14 scenes): textured EPE mean 0.828 -> 0.835 px at 2x (foliage 0.27 -> 0.31, off 0.52),
  // psnr 44.78 -> 44.81, sharp_texture 0.912 -> 0.915. LKRL_FINELK_AT=13 = all three passes.
  static const int finelk_at = std::getenv("LKRL_FINELK_AT") ? std::atoi(std::getenv("LKRL_FINELK_AT")) : 1;
  int merges_done = 0;
  int finelk_last = -1;   // highest merge count with a finelk pass
  for (int b = 0; b < std::min(n_merge, 31); ++b) if ((finelk_at >> b) & 1) finelk_last = b;
  trace("schedule.txt",sched.data(),sched.size());
  trace("affine-initial.f32",pb.map,size_t(K)*24);
  const size_t field_bytes = dense_path ? nLR * 2 * sizeof(float) : size_t(K) * nb * 8;
  trace("local-initial.f32",db.map,field_bytes);
  bool local_add_done = false;
  const VkDescriptorSet sHqs = hqs_on ? gpu_->set(hqs_, {&z, &cov, &xsb}) : VK_NULL_HANDLE;
  bool hqs_after = false;   // the previous step was a data step: pull its result toward x
  auto hqsPull = [&]() {
    if (hqs_after) gpu_->dispatch(hqs_, sHqs, &q, div_up(uint32_t(nHR), 256));
    hqs_after = false;
  };
  // In-loop UNet x-step (GPU pack -> network -> GPU unpack into the HQS target xsb, pull mu). false = GPU submit failed.
  // Per-pass settings (paper: one strength per iteration). LKRL_MU_LIST / LKRL_SIG_LIST = ',' or ':' lists, entry k for the
  // k-th UNet pass of this tile (missing entries = the scalar default); research knobs for the real held-out tuning.
  int unet_xk = 0;
  auto listAt = [](const char* env, int k, float dflt) {
    const char* e = std::getenv(env); if (!e || !*e) return dflt;
    for (int i = 0; *e; ++i) { if (i == k) return float(std::atof(e)); while (*e && *e != ',' && *e != ':') ++e; if (*e) ++e; }
    return dflt;
  };
  // Per-pixel noise input (UNT2 models, 2026-12-09; LKRL_UNET_NS=0/1 forces off / on): the network's sigma channel
  // x ns = sqrt(0.8 / rho), rho = weighted / plain coverage (the frames the rejection kept), the same map the final
  // noise_scale and the training pairs use. The plain coverage depends on geometry only: one adjoint pass per solve.
  const int unet_ver = unet_default ? UnetModelVersion(prm.s) : 1;
  const bool unet_ns = noise_scale && (std::getenv("LKRL_UNET_NS") ? std::atoi(std::getenv("LKRL_UNET_NS")) != 0 : unet_ver >= 2);
  const bool unet_ns_dump = noise_scale && std::getenv("LKRL_UNET_IN_DUMP");   // research: dump the map with z
  bool unet_cov1 = false;
  auto unetCov1 = [&]() {
    if (!(unet_ns || unet_ns_dump) || unet_cov1) return;
    gpu_->fill(cov1, 0);
    Push m = q; m.mode = 2;
    gpu_->dispatch(adjP, sAdjPlain, &m, gx, gy);
    unet_cov1 = true;
  };
  auto hostNs = [&](std::vector<float>* nsv) {   // after submit: cov / cov1 mapped (same formula as the final map)
    const size_t HW = size_t(H) * W;
    const int* c1 = cov1.as<int>(); const int* cw = cov.as<int>();
    nsv->resize(HW);
    for (size_t i = 0; i < HW; ++i) {
      const double a = double(c1[i]) + c1[HW + i] + c1[2 * HW + i], b = double(cw[i]) + cw[HW + i] + cw[2 * HW + i];
      if (hdr) { const double inf = a > 0 ? b * hdr_fmax / a : 1.0; (*nsv)[i] = std::clamp(float(std::sqrt(0.8 / std::max(inf, 1e-3))), 0.3f, 2.0f * std::sqrt(float(K))); continue; }
      const float rho = a > 0 ? float(std::min(b / a, 1.0)) : 1.0f;
      (*nsv)[i] = std::min(std::sqrt(std::max(0.8f / std::max(rho, 1e-3f), 1.0f)), std::sqrt(float(K)));
    }
  };
  auto unetX = [&](float mu0, size_t si) -> bool {
    const int xk = unet_xk++;
    const float mu = listAt("LKRL_MU_LIST", xk, mu0);
    const float ss = spv::UnetSigmaScale(prm.s, prm.noise_b) * listAt("LKRL_SIG_LIST", xk, 1.0f);
    const int np = unet_ens ? 2 : 1;   // passes: plain + (1, 1)-shifted
    Push up = q;
    up.scale = 100.0f * std::sqrt(std::max(prm.noise_a, 1e-9f) * 0.18f) * ss;
    up.h = unet_mh; up.w = unet_mw;   // network grid (unet_pack / unet_unpack)
    unetCov1();
    up.clip = unet_ver >= 2 ? 0.0f : 0.5f;   // input offset (v2 bias-free: none)
    up.tau = unet_ns ? (hdr ? 2.0f : 1.0f) : 0.0f; up.rpow = hdr_fmax;   // unet_pack: per-pixel ns from cov / cov1
    // Zero copy when the NPU model is exactly this tile (LKRL_UNET_ZC=0 turns it off): the pack shader writes
    // the AHWB LiteRT reads, LiteRT writes the AHWB the unpack shader reads. uz_ [2p] = input, [2p + 1] = output.
    int mh = 0, mw = 0;
    bool zc = !uz_failed_ && !(std::getenv("LKRL_UNET_ZC") && std::atoi(std::getenv("LKRL_UNET_ZC")) == 0) &&
              unet_model_fits && UnetNpuShape(prm.s, &mh, &mw);
    if (zc && uz_npk_ != npk) {   // model grid changed (1x / 2x models differ): new AHWBs
      for (int i = 0; i < 4; ++i) { gpu_->free(uz_buf_[i]); uz_buf_[i] = Buffer{}; UnetFreeAhwb(uz_ahb_[i]); uz_ahb_[i] = nullptr; }
      uz_npk_ = npk;
    }
    for (int i = 0; zc && i < 2 * np; ++i) {
      if (uz_buf_[i].buf) continue;
      const size_t bytes = npk * ((i & 1) ? 12 : 13) * 4;
      uz_ahb_[i] = UnetAllocAhwb(bytes);
      uz_buf_[i] = gpu_->importAhwb(uz_ahb_[i], bytes);
      if (!uz_buf_[i].buf) { zc = false; uz_failed_ = true; std::fprintf(stderr, "lkr-lite: unet zero copy unavailable\n"); }
    }
    if (unet_vk) zc = false;
    Buffer* pin[2] = {zc ? &uz_buf_[0] : &upin, zc ? &uz_buf_[2] : &upin1};
    Buffer* pout[2] = {zc ? &uz_buf_[1] : &upout, zc ? &uz_buf_[3] : &upout1};
    const bool alt_shift = unet_ens_mode == 3 && (unet_calls++ & 1);
    up.LB = unet_vk ? 1 : 0;   // pack layout: fp16 blocks for the Vulkan network, else fp32 NHWC
    for (int p = 0; p < np; ++p) {
      up.mode = alt_shift ? 1 : p;
      gpu_->dispatch(unet_pack_, gpu_->set(unet_pack_, {&z, pin[p], &cov, unet_ns ? &cov1 : &cov}), &up, div_up(uint32_t(npk), 256));
    }
    if (unet_vk) {   // the 12 layers, as RunNet: e0 e0 d1 d1 d2 d2 d2 u2(+f1) m1 u1(+f0) m0 out
      const std::vector<UnetGpuLayer>& Ls = ugl_[uk];
      const int h0 = unet_mh, w0 = unet_mw;
      for (int p = 0; p < np; ++p) {
        Buffer *A = ua[0], *B = ua[1], *F0 = ua[2], *T1 = ua[3], *F1 = ua[4], *T2 = ua[5], *T3 = ua[6];
        struct St { Buffer *in, *out, *skip; int h, w; };
        const St st[12] = {{pin[p], A, nullptr, h0, w0}, {A, F0, nullptr, h0, w0}, {F0, T1, nullptr, h0, w0},
                           {T1, F1, nullptr, h0 / 2, w0 / 2}, {F1, T2, nullptr, h0 / 2, w0 / 2}, {T2, T3, nullptr, h0 / 4, w0 / 4},
                           {T3, T2, nullptr, h0 / 4, w0 / 4}, {T2, T1, F1, h0 / 4, w0 / 4}, {T1, F1, nullptr, h0 / 2, w0 / 2},
                           {F1, A, F0, h0 / 2, w0 / 2}, {A, B, nullptr, h0, w0}, {B, pout[p], nullptr, h0, w0}};
        for (int l = 0; l < 12; ++l) {
          const UnetGpuLayer& L = Ls[size_t(l)];
          Push cp = q;
          cp.h = st[l].h; cp.w = st[l].w;
          cp.H = L.stride == 0 ? st[l].h * 2 : (st[l].h + L.stride - 1) / L.stride;
          cp.W = L.stride == 0 ? st[l].w * 2 : (st[l].w + L.stride - 1) / L.stride;
          cp.s = L.stride; cp.K = L.ci; cp.LB = L.co;
          cp.mode = L.relu | (l == 11 ? 4 : 0) | (st[l].skip ? 8 : 0);
          cp.clip = float(L.off); cp.robk = float(L.boff); cp.dscale = 0.0f;
          gpu_->dispatch(unet_conv_, gpu_->set(unet_conv_, {st[l].in, st[l].out, &ugw_[uk], st[l].skip ? st[l].skip : st[l].in, &ugq_[uk]}), &cp,
                         div_up(uint32_t(cp.W), unet_safe_ ? 8 : 16), div_up(uint32_t(cp.H), unet_safe_ ? 8 : 16), div_up(uint32_t(L.co), 8));
        }
      }
      up.LB = 0;
    }
    if (!submit()) return false;
    gpu_->begin();
    if (const char* dp = std::getenv("LKRL_UNET_PACK_DUMP"))   // research: the packed fp32 input (LKRL_UNET_VK=0) + host ns
      if (!unet_vk && !zc) {
        if (FILE* f = std::fopen((std::string(dp) + ".s" + std::to_string(si) + ".pack").c_str(), "wb")) {
          std::fprintf(f, "%d %d\n", unet_mh, unet_mw); std::fwrite(pin[0]->map, 4, npk * 13, f); std::fclose(f);
        }
        std::vector<float> nsv; hostNs(&nsv);
        std::fprintf(stderr, "lkr-lite: packdump hdr %d fmax %g K %d scale %g tau %g rpow %g H %d W %d\n", int(hdr), hdr_fmax, K, up.scale, up.tau, up.rpow, up.H, up.W);
        if (FILE* f = std::fopen((std::string(dp) + ".s" + std::to_string(si) + ".cov").c_str(), "wb")) { std::fwrite(cov.map, 4, size_t(3) * H * W, f); std::fwrite(cov1.map, 4, size_t(3) * H * W, f); std::fclose(f); }
        if (FILE* f = std::fopen((std::string(dp) + ".s" + std::to_string(si) + ".hns").c_str(), "wb")) { std::fwrite(nsv.data(), 4, nsv.size(), f); std::fclose(f); }
      }
    std::string dev = unet_vk ? "vulkan" : "", uerr;
    bool ran = true;
    for (int p = 0; p < np && ran && !unet_vk; ++p)
      ran = zc ? UnetRunAhwb(prm.s, uz_ahb_[2 * p], uz_ahb_[2 * p + 1], &dev, &uerr)
               : UnetRunPacked(prm.s, static_cast<const float*>(pin[p]->map), static_cast<float*>(pout[p]->map), unet_mh, unet_mw, &dev, &uerr);
    if (zc && !ran) {   // AHWB path refused: host path from the next call on (this tile keeps z)
      uz_failed_ = true;
      std::fprintf(stderr, "lkr-lite: unet zero copy failed (%s)\n", uerr.c_str());
    }
    if (!ran) { std::fprintf(stderr, "lkr-lite: inloop unet failed: %s\n", uerr.c_str()); return true; }
    static_cast<float*>(xsb.map)[nHR] = mu;
    up.mode = alt_shift ? 2 : np - 1;
    gpu_->dispatch(unet_unpack_, gpu_->set(unet_unpack_, {&z, pout[0], &xsb, pout[np - 1]}), &up, div_up(uint32_t(nHR), 256));
    if (std::getenv("LKRL_INLOOP_LOG")) std::fprintf(stderr, "lkr-lite: unet x%d on %s at step %zu, mu %g\n", np, dev.c_str(), si, mu);
    return true;
  };
#ifdef __ANDROID__
  {
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1) < 2)
      __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "solve %dx%d s=%d sched %s steps '%s' mu %.2g hqs %d unet_gpu %d default %d",
                          W, H, prm.s, sched.c_str(), inloop_steps.c_str(), inloop_mu, int(hqs_on), int(unet_gpu), int(unet_default));
  }
#endif
  for (size_t si = 0; si < sched.size(); ++si) {
    const char c = sched[si];
    if (hqs_on) { hqsPull(); hqs_after = c == 'J'; }
    // Research hook (AlignNet test): add K x nb vec2 offsets from a file to the block field once the motion
    // steps are done, before the image steps. Single-tile runs only (one file for one tile).
    if (!local_add_done && c != 'G' && !dense_path) {
      local_add_done = true;
      if (const char* fp = std::getenv("LKRL_LOCAL_ADD")) {
        const int lam = std::getenv("LKRL_LOCAL_ADD_MODE") ? std::atoi(std::getenv("LKRL_LOCAL_ADD_MODE")) : 0;
        if (lam != 2) { if (!submit()) return fail("local add submit"); gpu_->begin(); }
        std::vector<float> add(size_t(K) * nb * 2);
        if (FILE* f = std::fopen(fp, "rb")) {
          const size_t got = std::fread(add.data(), sizeof(float), add.size(), f); std::fclose(f);
          if (got == add.size()) {
            float* d = static_cast<float*>(db.map);
            if (lam != 1) for (size_t i = 0; i < add.size(); ++i) d[i] += add[i];
            std::fprintf(stderr, "lkr-lite: local add %s (%zu values)\n", fp, got);
          } else std::fprintf(stderr, "lkr-lite: local add size %zu != %zu, ignored\n", got, add.size());
        }
      }
    }
    // Research hook (in-loop learned prior, paper-style PnP): LKRL_INLOOP = comma list of step indices;
    // before each listed step z = Prior(z) (the denoiser .bin, LKRL_DENOISER_BIN). LKRL_INLOOP_ID=1: hook
    // runs (submit + read/write z) but leaves z unchanged, to check the hook itself.
    if (!inloop_steps.empty()) {
      const char* il = inloop_steps.c_str();
      bool hit = false;
      for (const char* p = il; *p;) { if (std::atoi(p) == int(si)) hit = true; while (*p >= '0' && *p <= '9') ++p; if (*p) ++p; }   // '6,9' or '6+9' (phone props: ',' splits)
      if (hit && c == 'J' && unet_gpu && !std::getenv("LKRL_INLOOP_ID")) {
        if (!unetX(inloop_mu, si)) return fail("inloop unet submit");
      } else if (hit && c == 'J') {
        if (unet_default) unetCov1();
        if (!submit()) return fail("inloop submit");
        gpu_->begin();
        float* zm = static_cast<float*>(z.map);
        if (!std::getenv("LKRL_INLOOP_ID")) {
          PriorStats pst; std::string perr;
          float* tgt = zm;
          if (inloop_hqs) {   // HQS: x = Prior(z) into the pull target, z untouched
            float* xs = static_cast<float*>(xsb.map);
            std::memcpy(xs, zm, nHR * 4); tgt = xs;
          }
          // LKRL_INLOOP_CMD (research, Mac): external prior. z goes to $LKRL_INLOOP_IO.z (planar 3 x H x W
          // float) + .meta ("H W a"), the command writes $LKRL_INLOOP_IO.x (same layout), read back as Prior(z).
          if (unet_default) {   // UNet2x prior (lkrl_unet.cpp): LiteRT NPU, else CPU network
            std::string dev;
            const float ss = spv::UnetSigmaScale(prm.s, prm.noise_b);
            // LKRL_UNET_IN_DUMP=<prefix> (research, with LKRL_UNET_HOST=1): the UNet's in-loop input z (planar 3 x H x W)
            // + meta "H W noise_a sigma_scale step", for real-burst self-supervised fine-tuning (held-out frame loss).
            if (const char* dp = std::getenv("LKRL_UNET_IN_DUMP")) {
              const std::string b = std::string(dp) + ".s" + std::to_string(si);
              if (FILE* f = std::fopen((b + ".z").c_str(), "wb")) { std::fwrite(tgt, 4, nHR, f); std::fclose(f); }
              if (FILE* f = std::fopen((b + ".meta").c_str(), "w")) { std::fprintf(f, "%d %d %.9g %.6g %zu\n", int(H), int(W), prm.noise_a, ss, si); std::fclose(f); }
            }
            std::vector<float> nsv;
            if (unet_ns || unet_ns_dump) hostNs(&nsv);
            if (const char* dp = std::getenv("LKRL_UNET_IN_DUMP"))   // + the in-loop noise scale map (H x W)
              if (!nsv.empty())
                if (FILE* f = std::fopen((std::string(dp) + ".s" + std::to_string(si) + ".ns").c_str(), "wb")) { std::fwrite(nsv.data(), 4, nsv.size(), f); std::fclose(f); }
            if (!UnetApply(prm.s, tgt, H, W, prm.noise_a, ss, &dev, &perr, unet_ns ? nsv.data() : nullptr)) std::fprintf(stderr, "lkr-lite: inloop unet failed: %s\n", perr.c_str());
            else if (inloop_hqs) static_cast<float*>(xsb.map)[nHR] = inloop_mu;
            if (std::getenv("LKRL_INLOOP_LOG")) std::fprintf(stderr, "lkr-lite: inloop unet on %s\n", dev.c_str());
          } else if (const char* cmd = std::getenv("LKRL_INLOOP_CMD")) {
            const std::string io = std::getenv("LKRL_INLOOP_IO") ? std::getenv("LKRL_INLOOP_IO") : "/tmp/lkrl_inloop";
            bool ok = false;
            if (FILE* f = std::fopen((io + ".z").c_str(), "wb")) { std::fwrite(tgt, 4, nHR, f); std::fclose(f); }
            if (FILE* f = std::fopen((io + ".meta").c_str(), "w")) { std::fprintf(f, "%d %d %.9g\n", int(H), int(W), prm.noise_a); std::fclose(f); }
            if (std::system(cmd) == 0)
              if (FILE* f = std::fopen((io + ".x").c_str(), "rb")) { ok = std::fread(tgt, 4, nHR, f) == nHR; std::fclose(f); }
            if (!ok) std::fprintf(stderr, "lkr-lite: inloop cmd failed\n");
            else if (inloop_hqs) static_cast<float*>(xsb.map)[nHR] = inloop_mu;
          } else if (!PriorApply(tgt, H, W, prm.noise_a, nullptr, &pst, &perr, true))
            std::fprintf(stderr, "lkr-lite: inloop prior failed: %s\n", perr.c_str());
          else if (inloop_hqs) static_cast<float*>(xsb.map)[nHR] = inloop_mu;
        }
        if (std::getenv("LKRL_INLOOP_LOG")) std::fprintf(stderr, "lkr-lite: inloop prior before step %zu\n", si);
      }
    }
    if (c == 'J' || c == 'A') {
      // 'A': restart from the weighted aligned average z = U^T W y / U^T W 1 (shift-and-add: one
      // undamped Jacobi step from z = 0) -- every frame averaged instead of the reference start.
      const bool avg = c == 'A';
      if (local_search_pending) {
        const VkDescriptorSet search = gpu_->set(local_search_, {&z0, &y, &pb, &db, &dtmp});
        Push search_args = q;
        search_args.mode = search_mode;
        gpu_->dispatch(local_search_, search, &search_args, div_up(uint32_t(K * nb), 64));
        gpu_->copy(dtmp, db, size_t(K) * nb * 8);
        weights_stale = true;
        local_search_pending = false;
      }
      if (fine_pending) {   // motion steps done: the merge warps with the 8 px field
        Push u = q;
        gpu_->dispatch(upfine_, gpu_->set(upfine_, {&db, &fxb, &df}), &u, div_up(uint32_t(K * nbf), 64));
        gpu_->copy(df, db, size_t(K) * nbf * 8);
        q.LB = 8; kq.kOff = 8;
        weights_stale = true;
        fine_pending = false;
      }
      // Own sub-pixel offset per 8 px block (finelk.comp). fxb (upfine's input) is free by then. Against the start
      // alone, its demosaic interpolation bias moved rigid textured scenes 0.05 -> 0.07 px; after two merges alone,
      // foliage kept less of its gain (merged z is softened where leaves sway).
      // Runs at the merge counts in LKRL_FINELK_AT (bit n = before merge step n; default 0, 2, 3): first against the
      // single-frame start (sharp where leaves sway: the large corrections; only blocks that misfit), then against
      // the multi-frame estimate after two and three merges (no single-frame demosaic bias: rigid precision).
      // Align bench, textured median px (old field -> this): foliage 0.55-0.60 -> 0.31-0.39, person 0.09-0.12 ->
      // 0.09-0.11, vehicle_2 0.050 -> 0.053-0.062; foliage background 0.47-0.60 -> 0.20-0.29; psnr up to +1.1 dB.
      if (finelk_on && !fine_pending && merges_done < 31 && ((finelk_at >> merges_done) & 1)) {
        Push fq = q;
        fq.tau = merges_done == 0 ? 2.0f : 1.0f + 1.0f / float(K);   // template noise: single frame vs K-frame merge
        static const int finelk_gate = std::getenv("LKRL_FINELK_GATE") ? std::atoi(std::getenv("LKRL_FINELK_GATE")) : 0;
        fq.mode = (merges_done == 0 || finelk_gate) ? 1 : 0;          // only blocks the field does not fit within noise
        static const bool finelk_bic = !(std::getenv("LKRL_FINELK_BIC") && std::getenv("LKRL_FINELK_BIC")[0] == '0');
        fq.rpow = finelk_bic ? 1.0f : 0.0f;                           // acceptance: BIC (2 ln n) vs AIC (4)
        static const bool finelk_scale = !(std::getenv("LKRL_FINELK_SCALE") && std::getenv("LKRL_FINELK_SCALE")[0] == '0');
        fq.robk = finelk_scale ? 1.0f : 0.0f;
        const VkDescriptorSet fset = gpu_->set(finelk_, {merges_done == 0 ? &z0 : &z, &y, &pb, &db, &fxb, &fms});
        if (finelk_scale) { Push sq = fq; sq.mode = 3; gpu_->dispatch(finelk_, fset, &sq, div_up(uint32_t(K * nbf), 64)); }
        gpu_->dispatch(finelk_, fset, &fq, div_up(uint32_t(K * nbf), 64));
        gpu_->copy(fxb, db, size_t(K) * nbf * 8);
        weights_stale = true;
        if (std::getenv("LKRL_FINELK_LOG")) std::fprintf(stderr, "finelk before merge step %d (%c)\n", merges_done, c);
        if (perpix_on && merges_done == finelk_last) {   // last finelk pass: per-pixel field for the remaining merges
          Push pq = q;
          pq.tau = merges_done == 0 ? 2.0f : 1.0f + 1.0f / float(K);
          static const int pp_r = std::getenv("LKRL_PERPIX_R") ? std::atoi(std::getenv("LKRL_PERPIX_R")) : 2;
          static const int pp_soft = std::getenv("LKRL_PERPIX_SOFT") ? std::atoi(std::getenv("LKRL_PERPIX_SOFT")) : 1;
          pq.LB = pp_r; pq.mode = pp_soft;
          pq.robk = fq.robk;   // fms holds this template's misfit (the stats pass above)
          gpu_->dispatch(perpix_, gpu_->set(perpix_, {merges_done == 0 ? &z0 : &z, &y, &pb, &db, &dpp, &fms}), &pq, div_up(uint32_t(size_t(K) * ((h + 1) / 2) * ((w + 1) / 2)), 64));   // one thread per Bayer cell
          gpu_->copy(dpp, db, nLR * 12);
          q.LB = 1; kq.kOff = 1;
        }
      }
      ++merges_done;
      // Reference-only tests can reject static detail whose Bayer alias changes with sampling phase.
      // Probe all aligned frames with a 1x merge and restore weight only where both the frame and
      // the reference agree with the probe throughout the neighbourhood (rescue_e / rescue_apply).
      static const int rescue = std::getenv("LKRL_RESCUE") ? std::atoi(std::getenv("LKRL_RESCUE")) : 1;
      // Auto-exposure drift (car burst 184641: 2.4 %) is not a bracket: the noise model still holds.
      const bool bracket = hdr && *std::max_element(prm.exposure.begin(), prm.exposure.end()) >
                                  1.1f * *std::min_element(prm.exposure.begin(), prm.exposure.end());
      static const bool rescue_ne = !(std::getenv("LKRL_RESCUE_NE") && std::atoi(std::getenv("LKRL_RESCUE_NE")) == 0);
      static const bool ne_inc = !(std::getenv("LKRL_NE_DELTA") && std::atoi(std::getenv("LKRL_NE_DELTA")) == 0);
      // Learned rejection (LKRL_WNET) replaces the rescue: the oracle bound is best without it (2026-12-05).
      const bool rescue_now = rescue && (!wnet_file || wnet_rescue) && !rescued && lkw && !dense_path && !bracket && K >= 6;
      const bool rne = ne && rescue_ne;
      // Without HDR the weight-1 merge's weights are the validity itself (wvalid of 1 = vm): the NE sums read vm,
      // LK-R's weights stay in wl (rescue_apply updates them in place), the delta scatter's old weights are vm.
      const bool rvm = rne && ne_inc && !hdr;
      // The chain's own validity pass would be overwritten by the rescue's before anything reads wt: skip it.
      wvalid_skip = rescue_now && rvm;
      if (weights_stale) weights();
      wvalid_skip = false;
      if (rescue_now) {
        rescued = true;
        if (!rescue_e_.made()) rescue_e_ = gpu_->pipeline(spv::rescue_e, sizeof(spv::rescue_e), 5, sizeof(Push));
        if (!rescue_apply_.made()) rescue_apply_ = gpu_->pipeline(spv::rescue_apply, sizeof(spv::rescue_apply), 5, sizeof(Push));
        if (!rescue_e_.made() || !rescue_apply_.made()) return fail("rescue pipelines");
        if (!rvm) {   // s4 keeps LK-R's weights, s3 the support (both free between weight refreshes).
          gpu_->copy(wl, s4, nLR * 4);
          gpu_->fill(wl, 0x3f800000u);
          gpu_->dispatch(wvalid_, kV, &q, div_up(uint32_t(nLR), 256));
        }
        Push p1 = q; p1.s = 1; p1.H = h; p1.W = w;
        const uint32_t n3 = div_up(uint32_t(3 * size_t(h) * w), 256);
        Pipeline& a1 = adj_s1_.made() ? adj_s1_ : adj_;
        const VkDescriptorSet sA1 = gpu_->set(a1, {&z, &y, &pb, &db, &wt, &acc, &cov});
        gpu_->fill(z, 0); gpu_->fill(cov, 0); gpu_->fill(acc, 0);
        static const int rj = std::getenv("LKRL_RESCUE_J") ? std::atoi(std::getenv("LKRL_RESCUE_J")) : 1;
        // With NE (1x): one scatter of the weight-1 sums, then the average and the steps from them (no adjoint passes).
        if (rne) {
          gpu_->fill(nelk, 0);
          gpu_->fill(ne2, 0);
          Push sm = q; sm.mode = 1; sm.rpow = hdr_in ? -2.0f : -1.0f; sm.tau = 0.0f;
          gpu_->dispatch(nes_, rvm ? sNesVm : sNes, &sm, gx, gy);
        }
        for (int t = 0; t <= rj; ++t) {   // average, then rj merge steps (1x schedule's update)
          Push am = p1; am.mode = t <= 1 ? 1 : 0;
          if (t == 0) am.rpow = hdr_in ? -2.0f : -1.0f;
          if (rne) {
            Push an = q; an.mode = t == 0 ? 2 : (t == 1 ? 1 : 0);
            if (!ne_fuse) gpu_->dispatch(ne_apply_, sNeApply, &an, div_up(uint32_t(nHR), 256));
          } else {
          if (t == 1) gpu_->fill(cov, 0);
          gpu_->dispatch(a1, sA1, &am, uint32_t(K) * div_up(uint32_t(w), 16), gy);
          }
          Push um = p1; um.tau = 0.0f; um.LB = 0; um.a = t == 0 ? 0.0f : 8.0f; um.b = 1.45f * float(K) * 0.5f;
          um.clip = 0.0f; um.mode = t <= 1 ? 1 : 0; um.robk = 0.0f; um.rpow = t == 0 ? (hdr_in ? -2.0f : -1.0f) : 1.6f;
          if (rne && ne_fuse) {   // ne_apply + zupd fused (um.LB = 0, no filter)
            Push uf = um; uf.K = q.K; uf.scale = q.scale; uf.dscale = q.dscale; uf.H = H; uf.W = W;
            gpu_->dispatch(ne_zupd_, sNeZupd, &uf, div_up(uint32_t(nHR), 256));
            gpu_->copy(ztb, z, nHR * 4);
          } else {
            gpu_->dispatch(zupd_, sUpd, &um, n3);
          }
          if (t == 0) gpu_->fill(acc, 0);
        }
        gpu_->dispatch(resid_, gpu_->set(resid_, {&z, &y, &pb, &db, &r, &vm}), &p1, gx, gy);
        static const float lim = std::getenv("LKRL_RESCUE_LIM") ? float(std::atof(std::getenv("LKRL_RESCUE_LIM"))) : 4.0f;
        static const float snr = std::getenv("LKRL_RESCUE_SNR") ? float(std::atof(std::getenv("LKRL_RESCUE_SNR"))) : 0.5f;
        Push pe = q; pe.robk = lim; pe.tau = snr;
        static const float alias_tolerance = std::getenv("LKRL_RESCUE_ALIAS")
            ? std::clamp(float(std::atof(std::getenv("LKRL_RESCUE_ALIAS"))), 0.0f, 16.0f) : 16.0f;
        // Exposure-normalised residuals need a per-frame noise model before using this test.
        pe.rpow = s == 2 && !hdr ? alias_tolerance : 0.0f;
        // Texture gate by neighbourhood median (rescue_e writes (t, gate) packed; rescue_apply keeps the residual test's
        // minimum over its taps but takes the gate's 3x3 median in frame k and in the reference). LKRL_RESCUE_GMED=0: old
        // minimum of t * gate (one flat tap vetoed the whole rescue on aliased static panels at 2x).
        static const bool gate_median = !(std::getenv("LKRL_RESCUE_GMED") && std::getenv("LKRL_RESCUE_GMED")[0] == '0');
        static const float strict_lim = std::getenv("LKRL_RESCUE_STRICT") ? float(std::atof(std::getenv("LKRL_RESCUE_STRICT"))) : 1.5f;
        pe.dscale = gate_median ? 1.0f : 0.0f;
        Push pa = q; pa.dscale = pe.dscale; pa.robk = lim; pa.tau = strict_lim;
        const uint32_t tx = div_up(uint32_t(w), 16), ty = div_up(uint32_t(h), 16);
        static const bool rescue_skip = !(std::getenv("LKRL_RESCUE_SKIP") && std::getenv("LKRL_RESCUE_SKIP")[0] == '0');
        pe.scale = rescue_skip ? 1.0f : 0.0f;
        gpu_->dispatch(rescue_e_, gpu_->set(rescue_e_, {&r, &vm, &y, &s3, rvm ? &wl : &s4}), &pe, tx, ty, uint32_t(K));
        gpu_->dispatch(rescue_apply_, gpu_->set(rescue_apply_, {&s3, rvm ? &wl : &s4, &pb, &db, &wl}), &pa, tx, ty, uint32_t(K));   // in place: own sample only
        if (std::getenv("LKRL_RESCUE_LOG")) {
          if (!submit()) return fail("rescue log");
          const float *W0 = s4.as<float>(), *W1 = wl.as<float>();
          size_t nres = 0;
          for (size_t i = size_t(h) * w; i < nLR; ++i) nres += W1[i] > W0[i] + 0.1f;
          std::fprintf(stderr, "rescue: %.1f %% of samples\n", 100.0 * nres / double(nLR));
          gpu_->begin();
        }
        gpu_->fill(acc, 0); gpu_->copy(z0, z, nHR * 4);
        // validity depends on geometry and clipping only: at 1x the rescue's residual pass already wrote it
        if (s != 1) gpu_->dispatch(resid_, sResid0, &q, gx, gy);
        if (rne && ne_inc && !rvm) gpu_->copy(wt, s4, nLR * 4);   // the rescue merge's weights, still in the sums
        // Its coverage (weights = validity: exposure weights are 1 without HDR) is the plain coverage of the final
        // geometry, which the noise scale needs: same sums and rounding as the plain adjoint pass it replaces.
        if (rne && noise_scale && !hdr && rj >= 1) { gpu_->copy(cov, cov1, nHR * 4); cov1_done = true; }
        gpu_->dispatch(wvalid_, kV, &q, div_up(uint32_t(nLR), 256));
        need_cov = true;
        ne_stale = true;
        ne_delta = rne && ne_inc;
        ne_delta_vm = rvm;
      }
      if (avg) { gpu_->fill(z, 0); need_cov = true; }
      if (need_cov) gpu_->fill(cov, 0);
      Push m = q; m.mode = need_cov ? 1 : 0;
      if (avg) m.rpow = hdr_in ? -2.0f : -1.0f;   // average: clipped samples count (all-clipped pixels stay blown, not 0)
      static const float freq_c = std::getenv("LKRL_FREQ") ? float(std::atof(std::getenv("LKRL_FREQ"))) : 0.0f;
      if (avg && freq_c > 0.0f && K > 1) {
        // Frequency-domain robustness (HDR+ / IPOL merge, per sample): every frame enters with weight 1
        // (validity only) but as y' = U z0 + shrink(y - U z0), the residual against the reference start
        // shrunk per 8x8 DCT coefficient (per Bayer phase, half-overlapped sine windows) by
        // c s2 / (c s2 + X^2), s2 = residual noise (frame + reference, 2 (a y + b)). Small (noise-like)
        // differences pass -> averaged; large mismatches (motion, misalignment) are cut per frequency.
        gpu_->dispatch(resid_, sResid0, &q, gx, gy);
        if (!submit()) return fail("submit (freq resid)");
        gpu_->begin();
        const float* R = r.as<float>();
        const float* V = vm.as<float>();
        const float* Yin = frames;
        std::vector<float> Y2v(Yin, Yin + nLR);
        float* Y2 = Y2v.data();
        static float basis[8][8], win[8];
        static bool init = false;
        if (!init) {
          for (int u2 = 0; u2 < 8; ++u2)
            for (int x = 0; x < 8; ++x)
              basis[u2][x] = float((u2 == 0 ? std::sqrt(1.0 / 8) : std::sqrt(2.0 / 8)) * std::cos(M_PI * (2 * x + 1) * u2 / 16.0));
          for (int x = 0; x < 8; ++x) win[x] = float(std::sin(M_PI * (x + 0.5) / 8.0));
          init = true;
        }
        const int hp = h / 2, wp = w / 2;
        std::vector<float> P(size_t(hp) * wp), Qa(size_t(hp) * wp), Qw(size_t(hp) * wp), Mean(size_t(hp) * wp);
        for (int k = 1; k < K; ++k)
          for (int ph = 0; ph < 4; ++ph) {
            const int pi = ph >> 1, pj = ph & 1;
            for (int i = 0; i < hp; ++i)
              for (int j = 0; j < wp; ++j) {
                const size_t o = (size_t(k) * h + 2 * i + pi) * w + 2 * j + pj;
                P[size_t(i) * wp + j] = V[o] > 0.5f ? R[o] : 0.0f;
                Mean[size_t(i) * wp + j] = Yin[o];
              }
            std::fill(Qa.begin(), Qa.end(), 0.0f);
            std::fill(Qw.begin(), Qw.end(), 0.0f);
            for (int ty = -4; ty < hp; ty += 4)
              for (int tx = -4; tx < wp; tx += 4) {
                float blk[8][8], co[8][8], tmp[8][8];
                float ym = 0.0f; int nm = 0;
                for (int y = 0; y < 8; ++y)
                  for (int x = 0; x < 8; ++x) {
                    const int yy = ty + y, xx = tx + x;
                    const bool in = yy >= 0 && xx >= 0 && yy < hp && xx < wp;
                    blk[y][x] = in ? P[size_t(yy) * wp + xx] * win[y] * win[x] : 0.0f;
                    if (in) { ym += Mean[size_t(yy) * wp + xx]; ++nm; }
                  }
                ym = nm ? ym / float(nm) : 0.0f;
                const float s2 = 2.0f * std::max(prm.noise_a * ym + prm.noise_b, 1e-12f) * 0.5f;   // x mean(win^2) = 0.5 per axis^2 ~ 0.25..0.5
                for (int y = 0; y < 8; ++y)
                  for (int u2 = 0; u2 < 8; ++u2) { float a = 0; for (int x = 0; x < 8; ++x) a += blk[y][x] * basis[u2][x]; tmp[y][u2] = a; }
                for (int v2 = 0; v2 < 8; ++v2)
                  for (int u2 = 0; u2 < 8; ++u2) { float a = 0; for (int y = 0; y < 8; ++y) a += tmp[y][u2] * basis[v2][y]; co[v2][u2] = a; }
                for (int v2 = 0; v2 < 8; ++v2)
                  for (int u2 = 0; u2 < 8; ++u2) { const float x2 = co[v2][u2] * co[v2][u2]; co[v2][u2] *= freq_c * s2 / (freq_c * s2 + x2); }
                for (int v2 = 0; v2 < 8; ++v2)
                  for (int x = 0; x < 8; ++x) { float a = 0; for (int u2 = 0; u2 < 8; ++u2) a += co[v2][u2] * basis[u2][x]; tmp[v2][x] = a; }
                for (int y = 0; y < 8; ++y)
                  for (int x = 0; x < 8; ++x) {
                    float a = 0; for (int v2 = 0; v2 < 8; ++v2) a += tmp[v2][x] * basis[v2][y];
                    const int yy = ty + y, xx = tx + x;
                    if (yy < 0 || xx < 0 || yy >= hp || xx >= wp) continue;
                    Qa[size_t(yy) * wp + xx] += a * win[y] * win[x];
                    Qw[size_t(yy) * wp + xx] += win[y] * win[x] * win[y] * win[x];
                  }
              }
            for (int i = 0; i < hp; ++i)
              for (int j = 0; j < wp; ++j) {
                const size_t o = (size_t(k) * h + 2 * i + pi) * w + 2 * j + pj;
                if (V[o] < 0.5f) continue;
                const float rs = Qw[size_t(i) * wp + j] > 0 ? Qa[size_t(i) * wp + j] / Qw[size_t(i) * wp + j] : 0.0f;
                Y2[o] = Yin[o] - R[o] + rs;
              }
          }
        PackHalf(Y2, nLR, y2.as<uint32_t>());
        gpu_->dispatch(adjP, sAdjF, &m, gx, gy);
      } else if (ne) {
        if (ne_stale) {
          if (!ne_delta) {
            gpu_->fill(nelk, 0);
            gpu_->fill(ne2, 0);
          }
          Push sm = m; sm.mode = avg ? 1 : 0; sm.tau = ne_delta ? 1.0f : 0.0f;
          gpu_->dispatch(nes_, ne_delta && ne_delta_vm ? sNesDvm : sNes, &sm, gx, gy);
          ne_stale = false;
          ne_delta = false;
        }
        Push am = q; am.mode = avg ? 2 : (need_cov ? 1 : 0);
        ne_am = am;
        ne_fused = ne_fuse && trace_prefix.empty();   // gradient + update in one pass below (ne_zupd)
        if (!ne_fused) gpu_->dispatch(ne_apply_, sNeApply, &am, div_up(uint32_t(nHR), 256));
      } else if (!adj_old) {
        gpu_->dispatch(adjwg_, sAdjW, &m, gxw, gyw);
      } else {
        Push mk = m;
        if (!avg && fitK < K) mk.K = fitK;   // experiment: the fit on the first fitK frames only
        const bool cub = (cubic & 1) && !avg;
        gpu_->dispatch(cub ? adj_cubic_ : adjP, cub ? sAdjC : sAdj, &mk, uint32_t(mk.K) * div_up(uint32_t(w), 16), gy);
      }
      if (!avg) ++trace_j;
      const std::string audit_step = trace_prefix.empty() ? std::string() : "S" + std::to_string(si) + c;
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace adjoint submit");
        trace(audit_step+"-pre.f32",z.map,nHR*4);
        trace(audit_step+"-gradient.i32",acc.map,nHR*4);
        trace(audit_step+"-coverage.i32",cov.map,nHR*4);
        trace(audit_step+"-weights.f32",wt.map,nLR*4);
        trace(audit_step+"-affine.f32",pb.map,size_t(K)*24);
        trace(audit_step+"-local.f32",db.map,size_t(K)*((h+q.LB-1)/q.LB)*((w+q.LB-1)/q.LB)*8);
        trace(audit_step+"-adj.bin",&m,sizeof(m));
        const char* kind = ne ? "normal" : ((cubic&1) && !avg ? "cubic" : "scatter");
        trace(audit_step+"-kind.txt",kind,std::strlen(kind));
        gpu_->begin();
      }
      const int Kf = avg ? K : fitK;
      Push u = q; u.tau = jacobi_damp * float(Kf) / float(s * s); u.LB = prm.cov_smooth >= 0 ? prm.cov_smooth : (s == 1 ? 0 : 1); u.a = steps_per_merge; u.b = (prm.lkr_l > 0.0f ? prm.lkr_l : (s == 1 ? 1.45f : 1.8f)) * float(Kf) * 0.5f / float(s * s);
      // Expected R/B coverage at 2x is K/16 under uniform sampling.
      static const float chroma_support = std::getenv("LKRL_CHROMA_SUPPORT")
          ? std::clamp(float(std::atof(std::getenv("LKRL_CHROMA_SUPPORT"))), 0.0f, 1.0f)
          : 0.0f;
      const float chroma_floor = s == 2 && !avg && !hdr && chroma_support > 0.0f
          ? chroma_support * float(Kf) / 16.0f : 0.0f;
      u.clip = chroma_floor;  // zupd uses clip for the experimental R/B coverage floor.
      u.mode = need_cov || std::getenv("LKRL_NO_DVCACHE") ? 1 : 0;   // 1: (re)compute the divisor, 0: cached
      // Update smoothing ([1 2 1] on the step, 2x) tried 2026-11-13: checker only partly lower, parity
      // 63.4 -> 58.9 dB on the cat crop. Off unless LKRL_UPDSMOOTH is set.
      static const bool upd_smooth = std::getenv("LKRL_UPDSMOOTH") != nullptr;
      u.robk = (s == 2 && upd_smooth) ? 1.0f : 0.0f;
      // Over-relaxation, 1x only (glints: IMG_20261107 1x 53.6 -> 54.4 dB vs LK-R); at 2x it cost 0.7-1.3 dB.
      static const float omega_env = std::getenv("LKRL_OMEGA") ? float(std::atof(std::getenv("LKRL_OMEGA"))) : 0.0f;
      const float omega = omega_env > 0.0f ? omega_env : (s == 1 ? 1.6f : 1.0f);
      u.rpow = omega;
      static const int avg_r = std::getenv("LKRL_AVGR") ? std::atoi(std::getenv("LKRL_AVGR")) : -1;
      if (avg) { u.a = 0.0f; u.rpow = hdr_in ? -2.0f : -1.0f; u.robk = 0.0f; u.LB = avg_r >= 0 ? avg_r : (s == 1 ? 0 : 1); }
      if (!trace_prefix.empty()) trace(audit_step+"-update.bin",&u,sizeof(u));
      // At native resolution, fit each camera channel independently. The shared
      // green step in the colour-difference fit moves all three by the same
      // raw increment, which shifts chromaticity along fine brightness edges
      // (green/magenta fringes on the 133623 railings). At 2x, the sparse R/B
      // footprints still benefit from the coupled fit's Bayer-zipper suppression.
      static const char* cd_radius = std::getenv("LKRL_CDFIT");
      const int cd_r = cd_radius ? std::atoi(cd_radius) : (s == 1 ? -1 : 2);
      static const float cd_k = std::getenv("LKRL_CDK") ? float(std::atof(std::getenv("LKRL_CDK"))) : 0.0f;
      if (!avg && !prm.direct_rgb && cd_r >= 0 && u.robk <= 0.0f) {
        static const float cd_b = std::getenv("LKRL_CDB") ? float(std::atof(std::getenv("LKRL_CDB"))) : 1.0f;
        Push pc2 = q; pc2.tau = u.tau; pc2.LB = cd_r; pc2.robk = cd_k; pc2.rpow = cd_b;
        static const int cd_cl = std::getenv("LKRL_CDCL") ? std::atoi(std::getenv("LKRL_CDCL")) : 97;
        pc2.K = cd_cl;
        pc2.mode = int(std::lround(256.0f * chroma_floor));  // coverage floor in Q8
        static const float gsup_env = std::getenv("LKRL_GSUP") ? float(std::atof(std::getenv("LKRL_GSUP"))) : -1.0f;
        const float gsup = gsup_env >= 0.0f ? gsup_env : prm.support_step;
        pc2.s = s == 2 ? int(std::lround(256.0f * gsup * float(Kf) / 4.0f)) : 0;   // support-adaptive green step (Q8)
        if (cd_k > 0.0f) {   // the edge stop reads neighbours' G: write a copy, then swap it in
          gpu_->dispatch(cdupd_, gpu_->set(cdupd_, {&z, &acc, &cov, &ztb, &cdb}), &pc2, div_up(uint32_t(H * W), 256));
          gpu_->copy(ztb, z, nHR * 4);
        } else {   // each invocation reads only its own z: update in place (no copy)
          // separable window: cdrow's row sums (coverage rows only when the coverage changed), cdupd the columns
          static const bool cd_sep = !(std::getenv("LKRL_CD_SEP") && std::atoi(std::getenv("LKRL_CD_SEP")) == 0);
          pc2.h = !cd_sep ? -1 : (need_cov ? 1 : 0);
          if (cd_sep) gpu_->dispatch(cdrow_, gpu_->set(cdrow_, {&acc, &cov, &cdb}), &pc2, div_up(uint32_t(H * W), 256));
          gpu_->dispatch(cdupd_, gpu_->set(cdupd_, {&z, &acc, &cov, &z, &cdb}), &pc2, div_up(uint32_t(H * W), 256));
        }
        if (!trace_prefix.empty()) {
          trace(audit_step+"-cd.bin",&pc2,sizeof(pc2));
          if (!submit()) return fail("trace cd submit");
          trace(audit_step+"-post.f32",z.map,nHR*4);
          gpu_->begin();
        }
        gpu_->fill(acc, 0);
        need_cov = false;
        continue;
      }
      if (ne_fused && (u.LB != 0 || u.robk > 0.0f)) {   // not the per-pixel update: the two passes
        gpu_->dispatch(ne_apply_, sNeApply, &ne_am, div_up(uint32_t(nHR), 256));
        ne_fused = false;
      }
      if (ne_fused) {
        gpu_->dispatch(ne_zupd_, sNeZupd, &u, div_up(uint32_t(nHR), 256));
        gpu_->copy(ztb, z, nHR * 4);
        ne_fused = false;
      } else {
        gpu_->dispatch(zupd_, sUpd, &u, div_up(uint32_t(nHR), 256));
      }
      if (u.robk > 0.0f || avg) gpu_->fill(acc, 0);
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace update submit");
        trace(audit_step+"-post.f32",z.map,nHR*4);
        if (!avg) trace(audit_step+"-divisor.f32",dvb.map,nHR*4);
        gpu_->begin();
      }
      need_cov = avg;   // the next J recomputes its (gain) divisor
      if (avg && cavg && gpu_hyb) {   // keep the average on the GPU for the combine
        gpu_->copy(z, zavgB, nHR * 4);
        gpu_->copy(zstart, z, nHR * 4);
      } else if (avg && cavg) {   // hybrid: keep the average for its chroma
        if (!submit()) return fail("submit (avg)");
        zavg.assign(z.as<float>(), z.as<float>() + nHR);
        gpu_->begin();
        // the fit itself restarts from the usual start image: its luma stays exactly the current one
        // LKRL_FROMAVG=1: mode 5 fits from the average (tested 2026-11-14: no effect on the zipper; off).
        static const bool from_avg = std::getenv("LKRL_FROMAVG") && std::atoi(std::getenv("LKRL_FROMAVG")) != 0;
        if (cavg >= 2 && !(cavg == 5 && from_avg)) gpu_->copy(zstart, z, nHR * 4);
      }
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace merge submit");
        if (avg && gpu_hyb) trace("average.f32",zavgB.map,nHR*4);
        else trace("J"+std::to_string(trace_j)+".f32",z.map,nHR*4);
        if (!avg && trace_j==1) trace("divisor-J1.f32",dvb.map,nHR*4);
        gpu_->begin();
      }
    } else if (c == 'G') {
      if (K < 2 || dense_path) continue;
      if (weights_stale && qg.mode == 0) weights();
      static const bool g_noaff = std::getenv("LKRL_G_NOAFF") && std::atoi(std::getenv("LKRL_G_NOAFF")) != 0;
      const std::string motion_tag = trace_prefix.empty() ? std::string() : "S"+std::to_string(si)+"G";
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace motion input");
        trace(motion_tag+"-pre.f32",z.map,nHR*4);
        trace(motion_tag+"-pre-affine.f32",pb.map,size_t(K)*24);
        trace(motion_tag+"-pre-local.f32",db.map,size_t(K)*nb*8);
        if (qg.mode==0) trace(motion_tag+"-weights.f32",wt.map,nLR*4);
        trace(motion_tag+"-jac.bin",&qg,sizeof(qg));
        gpu_->begin();
      }
      if (!g_noaff) {   // the affine step (LKRL_G_NOAFF=1: block offsets only, no host round trip)
      gpu_->dispatch(jacP, sJac, &qg, jg, uint32_t(K - 1));
      if (!submit()) return fail("submit (jac)");
      if (!trace_prefix.empty()) trace(motion_tag+"-moments.f32",part.map,size_t(K-1)*jg*24*4);
      const double th = now_ms();
      const float* P = part.as<float>();
      float* pm = pb.as<float>();
      const double hx = 0.5 * w, hy = 0.5 * h;   // jac.comp moments are about the tile centre
      for (int k = 1; k < K; ++k) {
        double M[24] = {0};
        for (uint32_t g = 0; g < jg; ++g)
          for (int c2 = 0; c2 < 24; ++c2) M[c2] += P[(size_t(k - 1) * jg + g) * 24 + c2];
        // J = (gx X, gx Y, gx, gy X, gy Y, gy), X = x - hx: blocks of (X^2, XY, Y^2, X, Y, 1).
        auto blk3 = [&](const double* q, double B[3][3]) {
          B[0][0] = q[0]; B[0][1] = B[1][0] = q[1]; B[1][1] = q[2];
          B[0][2] = B[2][0] = q[3]; B[1][2] = B[2][1] = q[4]; B[2][2] = q[5];
        };
        double Bxx[3][3], Bxy[3][3], Byy[3][3], A[6][6], bv[6], dp[6];
        blk3(M, Bxx); blk3(M + 6, Bxy); blk3(M + 12, Byy);
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b) {
            A[a][b] = Bxx[a][b]; A[a][3 + b] = A[3 + b][a] = Bxy[a][b]; A[3 + a][3 + b] = Byy[a][b];
          }
        for (int a = 0; a < 6; ++a) bv[a] = M[18 + a];
        double tr = 0;
        for (int a = 0; a < 6; ++a) tr += A[a][a];
        for (int a = 0; a < 6; ++a) A[a][a] += 1e-9 * tr;
        if (!(tr > 0) || !solve6(A, bv, dp)) continue;
        // Centred parameters -> ours: a X + b Y + c = a x + b y + (c - a hx - b hy).
        dp[2] -= dp[0] * hx + dp[1] * hy;
        dp[5] -= dp[3] * hx + dp[4] * hy;
        for (int a = 0; a < 6; ++a) pm[k * 6 + a] = float(double(pm[k * 6 + a]) + dp[a]);
      }
      S.ms_host += now_ms() - th;
      gpu_->begin();
      }
      gpu_->dispatch(jacblkP, sBlk, &qg, uint32_t(nbx), uint32_t(nby), uint32_t(K - 1));
      // jacblk accumulates unnormalised squared camera-RGB gradients. Its
      // Hessian floor must have the same signal-squared units: a fixed .02
      // overwhelms dark wall texture and pins real subpixel misalignment.
      const float noise_floor = float(LB * LB) * std::max(prm.noise_a * 0.18f + prm.noise_b, 1e-12f);
      Push m = q; m.robk = lam; m.tau = std::min(prm.local_floor, noise_floor);
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace block jacobian");
        trace(motion_tag+"-block-moments.f32",blk.map,size_t(K-1)*nb*5*4);
        trace(motion_tag+"-mid-affine.f32",pb.map,size_t(K)*24);
        trace(motion_tag+"-block-solve.bin",&m,sizeof(m));
        gpu_->begin();
      }
      gpu_->dispatch(solveblk_, sSolveBlk, &m, div_up(uint32_t(K * nb), 64));
      gpu_->copy(dtmp, db, size_t(K) * nb * 8);
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace motion submit");
        const std::string tag = "S"+std::to_string(si)+"G";
        trace(tag+"-affine.f32",pb.map,size_t(K)*24);
        trace(tag+"-local.f32",db.map,size_t(K)*nb*8);
        gpu_->begin();
      }
      weights_stale = true;
    } else {
      return fail("schedule: only J, A and G");
    }
  }
  if (hqs_on) hqsPull();   // after the last data step
  // Final x (paper-style output = the prior's image): LKRL_UNET_FINAL=1, one more UNet pass, z replaced by x
  // (mu 1e6 in hqs.comp). Off: 2026-12-05 foliage 36.57 -> 36.32 dB with it (z after the last pull is better).
  if (unet_gpu && hqs_on && std::getenv("LKRL_UNET_FINAL") && std::getenv("LKRL_UNET_FINAL")[0] == '1') {
    hqs_after = true;
    if (!unetX(1e6f, sched.size())) return fail("final unet submit");
    hqsPull();
  }
  // Edge position correction after the fit (LKRL_ESHIFT = strength, LKRL_ESHT = contrast in
  // sigmas; prototype 2026-11-17): edgeshift.comp.
  static const float es_s = std::getenv("LKRL_ESHIFT") ? float(std::atof(std::getenv("LKRL_ESHIFT"))) : 0.0f;
  static const float es_t = std::getenv("LKRL_ESHT") ? float(std::atof(std::getenv("LKRL_ESHT"))) : 8.0f;
  if (es_s > 0.0f) {
    VkDescriptorSet se = gpu_->set(edgeshift_, {&z, &ztb, &dlb});
    static const float es_st = std::getenv("LKRL_ESHST") ? float(std::atof(std::getenv("LKRL_ESHST"))) : 0.9f;
    Push pe = q; pe.clip = es_s; pe.tau = es_t; pe.mode = 0; pe.robk = es_st;
    gpu_->dispatch(edgeshift_, se, &pe, div_up(uint32_t(W), 16), div_up(uint32_t(H), 16));
    pe.mode = 1;
    gpu_->dispatch(edgeshift_, se, &pe, div_up(uint32_t(W), 16), div_up(uint32_t(H), 16));
    gpu_->copy(ztb, z, nHR * 4);
  }
  if (noise_scale) {   // coverage of the final geometry: weighted (cov, up to date) vs plain
    if (weights_stale) weights();
    if (need_cov) {   // weights changed after the last merge step: weighted coverage too
      gpu_->fill(cov, 0);
      Push m = q; m.mode = 2;
      gpu_->dispatch(adjP, sAdj, &m, gx, gy);
    }
    if (!cov1_done) {
      gpu_->fill(cov1, 0);
      Push m = q; m.mode = 2;
      gpu_->dispatch(adjP, sAdjPlain, &m, gx, gy);
    }
  }
  if (resid_out || weights_out) {
    if (weights_stale) weights();
    if (resid_out) gpu_->dispatch(resid_, sResidZ, &q, gx, gy);
  }
  bool hyb_done = false;
  if (gpu_hyb && sched.find('A') != std::string::npos) {
    struct HybPush { int32_t H, W, K, mode; float a, b, t, clip, wbr, wbg, wbb, pad; };
    static_assert(sizeof(HybPush) == 48, "hyb push");
    const float rel = std::sqrt(std::max(0.18f * prm.noise_a + prm.noise_b, 0.0f)) / 0.18f;
    // Luma = the fit, always (2026-11-17). The noise-following shrink toward the average blurred moving leaves and the wall behind them
    // (IMG_20261112_125318_179 2x, noise reported 6 %: fine detail 0.067 -> 0.032) and removed the grain; LKRL_LT re-enables it.
    (void)rel; const float t_auto = 0.0f;
    const float t = std::getenv("LKRL_LT") ? float(std::atof(std::getenv("LKRL_LT"))) : t_auto;
    // Chroma: blurred fit chroma, r 1 at 1x / 2 at 2x (LKRL_CBLUR = radius; -1 = the average's chroma).
    const float cr = std::getenv("LKRL_CBLUR") ? float(std::atoi(std::getenv("LKRL_CBLUR"))) : (s == 1 ? 1.0f : 2.0f);
    HybPush hp{H, W, K, 0, prm.noise_a, prm.noise_b, t, prm.clip, prm.wb[0], prm.wb[1], prm.wb[2], cr};
    VkDescriptorSet sh = gpu_->set(hyb_, {&z, &zavgB, &hybD, &hybO});
    gpu_->dispatch(hyb_, sh, &hp, div_up(uint32_t(W), 16), div_up(uint32_t(H), 16));
    hp.mode = 1;
    gpu_->dispatch(hyb_, sh, &hp, div_up(uint32_t(W), 16), div_up(uint32_t(H), 16));
    // Long-straight-edge smoothing (le_*.comp, 2026-11-18): removes the dotting
    // on long straight thin lines (pole highlights) that AMaZE does not have; grass / leaves / rock texture
    // fail its straightness test and are untouched. Thresholds: LKRL_LE_K (edge vs noise), _COH, _TOL, _R.
    // Default ON since 2026-11-18 (full 2x car burst: 0.35 % of pixels changed, all on long straight
    // structure: poles, rails, road lines, car body lines; foliage / road / rocks 0.000-0.003 %, detail
    // equal; pole dotting -45 %; ~9 ms GPU per 1024 px tile on Mali-G615). LKRL_LONGEDGE=0 turns it off.
    // Directional lattice notch (dln_apply.comp, 2026-11-19), before the long-edge pass: removes the
    // lattice-period dashes / beads along thin near-axis lines at 2x (far poles, twigs, branch outlines;
    // IMG_20260919_184641_979 8 frames, far pole: dash energy at 4 HR px -75 %, at 2 px -51 %; foliage
    // detail -1.6 %). Gate = coherence of a radius-6 tensor + edge energy vs the noise model, so dashes on
    // a thin twig inside a leafy crown (low coherence there) are not reached.
    // LKRL_DLN=0 off.
    static const int dln_env = std::getenv("LKRL_DLN") ? std::atoi(std::getenv("LKRL_DLN")) : -1;
    // On at every scale (user 2026-11-19: all of today's fixes on for 1x, 1.5x and 2x; at 1x it measured
    // -5 % (dln) / -4 % (axn) fine detail on the car-burst plate crop). LKRL_DLN=0 off.
    if (dln_env != 0) {
      auto envf = [](const char* n, float d) { const char* v = std::getenv(n); return v ? float(std::atof(v)) : d; };
      const size_t HWs = size_t(H) * W;
      Buffer &dT = buf(HWs * 8), &dU = buf(HWs * 8), &dP = buf(HWs * 8);
      Push dq = q;
      dq.a = prm.noise_a / float(s * s); dq.b = prm.noise_b / float(s * s);   // merged noise at output px (prototype)
      dq.LB = int(envf("LKRL_DLN_R", 6.0f));
      const uint32_t ggx = div_up(uint32_t(W), 16), ggy = div_up(uint32_t(H), 16);
      gpu_->dispatch(le_tensor_, gpu_->set(le_tensor_, {&hybO, &dT}), &dq, ggx, ggy);
      dq.mode = 0; gpu_->dispatch(le_blur_, gpu_->set(le_blur_, {&dT, &dU}), &dq, ggx, ggy);
      dq.mode = 1; gpu_->dispatch(le_blur_, gpu_->set(le_blur_, {&dU, &dT}), &dq, ggx, ggy);
      dq.clip = envf("LKRL_DLN_K", 4.0f); dq.robk = envf("LKRL_DLN_C0", 0.5f); dq.tau = envf("LKRL_DLN_C1", 0.8f);
      dq.rpow = envf("LKRL_DLN_D", 1.0f);   // tap spacing (output px)
      dq.LB = int(envf("LKRL_DLN_N", 3.0f));  // triangle half-length (taps)
      VkDescriptorSet dS = gpu_->set(dln_apply_, {&hybO, &dT, &dP});
      dq.mode = 0; gpu_->dispatch(dln_apply_, dS, &dq, ggx, ggy);   // fp16 RGB copy (neighbour taps)
      dq.mode = 1; gpu_->dispatch(dln_apply_, dS, &dq, ggx, ggy);
      // Axis lattice notch (axn_apply.comp): thin near-axis poles in front of foliage, where the tensor
      // gate above stays shut (dots + textured background). Line test = sign consistency of the
      // across-line second difference over 17 px; short strokes (plate letters) are left alone.
      // 184641 8 frames: far lamp poles over bushes clean, car / plate / foliage detail -0.3..-3 %.
      // LKRL_AXN=0 off.
      static const bool axn_on = !std::getenv("LKRL_AXN") || std::atoi(std::getenv("LKRL_AXN")) != 0;
      if (axn_on) {
        dq.LB = int(envf("LKRL_AXN_N", 8.0f)); dq.clip = envf("LKRL_AXN_K", 4.0f);
        dq.robk = envf("LKRL_AXN_C0", 0.7f); dq.tau = envf("LKRL_AXN_C1", 0.9f);
        dq.rpow = envf("LKRL_AXN_M", 6.0f);   // along-line chroma half-length (taps)
        VkDescriptorSet aS = gpu_->set(axn_apply_, {&hybO, &dT, &dP});
        dq.mode = 0; gpu_->dispatch(axn_apply_, aS, &dq, ggx, ggy);
        dq.mode = 1; gpu_->dispatch(axn_apply_, aS, &dq, ggx, ggy);
      }
    }
    static const bool le_on = !std::getenv("LKRL_LONGEDGE") || std::atoi(std::getenv("LKRL_LONGEDGE")) != 0;
    if (le_on) {
      auto envf = [](const char* n, float d) { const char* v = std::getenv(n); return v ? float(std::atof(v)) : d; };
      const size_t HWs = size_t(H) * W;
      Buffer &leT = buf(HWs * 8), &leU = buf(HWs * 8), &leZ = buf(nHR * 4);
      Push lq = q; lq.a = prm.noise_a / 3.0f; lq.b = prm.noise_b / 3.0f;   // luma = mean of 3 planes
      lq.LB = 4;
      const uint32_t ggx = div_up(uint32_t(W), 16), ggy = div_up(uint32_t(H), 16);
      gpu_->dispatch(le_tensor_, gpu_->set(le_tensor_, {&hybO, &leT}), &lq, ggx, ggy);
      lq.mode = 0; gpu_->dispatch(le_blur_, gpu_->set(le_blur_, {&leT, &leU}), &lq, ggx, ggy);
      lq.mode = 1; gpu_->dispatch(le_blur_, gpu_->set(le_blur_, {&leU, &leT}), &lq, ggx, ggy);
      lq.clip = envf("LKRL_LE_K", 4.0f); lq.robk = envf("LKRL_LE_COH", 0.8f);
      lq.tau = std::cos(envf("LKRL_LE_TOL", 0.12f)); lq.LB = int(envf("LKRL_LE_R", 16.0f)); lq.rpow = envf("LKRL_LE_SIG", 1.5f);
      gpu_->copy(hybO, leZ, nHR * 4);   // le_apply reads the copy, writes only qualifying pixels in place
      gpu_->dispatch(le_apply_, gpu_->set(le_apply_, {&leZ, &leT, &hybO}), &lq, ggx, ggy);
    }
    // Luma-guided chroma (gcf_apply.comp, 2026-11-19): at 2x the sparse R / B planes put their edges
    // a little off the green edge (blue fringe / dots on a thin trunk against the sky, green fringes on
    // plate letters, IMG_20260919_184641_979). Colour differences refit as a local linear function of
    // luma over 5 x 5; luma unchanged. LKRL_GCF=0 off; LKRL_GCF_R / _K.
    static const int gcf_env = std::getenv("LKRL_GCF") ? std::atoi(std::getenv("LKRL_GCF")) : -1;
    if (gcf_env != 0) {   // 1x and 2x
      auto envf = [](const char* n, float d) { const char* v = std::getenv(n); return v ? float(std::atof(v)) : d; };
      const size_t HWs = size_t(H) * W;
      Buffer &gP = buf(HWs * 8), &gAB = buf(HWs * 16);
      Push gq = q;
      gq.a = prm.noise_a / float(s * s); gq.b = prm.noise_b / float(s * s);
      gq.LB = int(envf("LKRL_GCF_R", 2.0f)); gq.clip = envf("LKRL_GCF_K", 1.0f);
      const uint32_t ggx = div_up(uint32_t(W), 16), ggy = div_up(uint32_t(H), 16);
      VkDescriptorSet gS = gpu_->set(gcf_apply_, {&hybO, &gP, &gAB});
      for (int m = 0; m < 3; ++m) { gq.mode = m; gpu_->dispatch(gcf_apply_, gS, &gq, ggx, ggy); }
    }
    // Reference chroma anchor (canc_apply.comp, 2026-11-19): the merge's local-mean colour is moved to the
    // reference frame's (z0, its RCD start) where they differ beyond the reference's noise. Removes the
    // teal of a swaying trunk against the sky (other frames put sky colour on it; the reference alone is
    // right); luma and fine colour detail stay the merge's. Gated to pixels where most frames were
    // rejected (plate letters keep the merge's colour). 1x, 1.5x and 2x. LKRL_CANC=0 off; _R / _K.
    static const int canc_env = std::getenv("LKRL_CANC") ? std::atoi(std::getenv("LKRL_CANC")) : -1;
    if (canc_env != 0) {
      auto envf = [](const char* n, float d) { const char* v = std::getenv(n); return v ? float(std::atof(v)) : d; };
      const size_t HWs = size_t(H) * W;
      Buffer &cA = buf(HWs * 16), &cB = buf(HWs * 16);
      Push cq = q;
      cq.a = prm.noise_a; cq.b = prm.noise_b;
      cq.LB = int(envf("LKRL_CANC_R", 3.0f)); cq.clip = envf("LKRL_CANC_K", 3.0f);
      const uint32_t ggx = div_up(uint32_t(W), 16), ggy = div_up(uint32_t(H), 16);
      if (weights_stale) weights();   // final per-sample weights -> frames used per pixel
      VkDescriptorSet cS = gpu_->set(canc_apply_, {&hybO, &z0, &cA, &cB, &wt, &fx});
      for (int m = 0; m < 3; ++m) { cq.mode = m; gpu_->dispatch(canc_apply_, cS, &cq, ggx, ggy); }
    }
    hyb_done = true;
  }
  // Learned prior, Vulkan fallback (Network on, no usable NPU): the folded network, one dispatch per
  // layer, on the merged image in place (same weights / result as the NPU path, lkrl_prior.cpp).
  if (prm.prior_gpu && (hyb_done || prm.direct_rgb)) {
    Buffer& merged = hyb_done ? hybO : z;
    static std::vector<float> pwb; static std::vector<PriorLayerInfo> pinfo;
    static const bool have = PriorPacked(&pwb, &pinfo);
    if (have && !pinfo.empty()) {
      const size_t HWs = size_t(H) * W;
      Buffer &actA = buf(HWs * 24 * 2), &actB = buf(HWs * 24 * 2), &wbB = buf(pwb.size() * 4);
      std::memcpy(wbB.map, pwb.data(), pwb.size() * 4);
      Push cq = q;
      cq.a = 100.0f * std::sqrt(std::max(prm.noise_a, 1e-6f) * 0.18f);
      cq.b = PriorColourOnly() ? 0.0f : 1.0f;   // last layer: colour-only correction (prior_conv.comp)
      const uint32_t ggx = div_up(uint32_t(W), 16), ggy = div_up(uint32_t(H), 16);
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace prior input submit");
        trace("prior-input.f32",merged.map,nHR*4);
        trace("prior-weights.f32",pwb.data(),pwb.size()*4);
        trace("prior-layers.i32",pinfo.data(),pinfo.size()*sizeof(PriorLayerInfo));
        trace("prior-push.bin",&cq,sizeof(cq));
        gpu_->begin();
      }
      Buffer* in = &actA; Buffer* out = &actB;
      for (size_t li = 0; li < pinfo.size(); ++li) {
        const PriorLayerInfo& L = pinfo[li];
        cq.mode = li == 0 ? 0 : (li + 1 == pinfo.size() ? 2 : 1);
        cq.K = L.cin; cq.LB = L.cout; cq.s = L.relu; cq.h = L.woff; cq.w = L.boff;
        gpu_->dispatch(prior_conv_, gpu_->set(prior_conv_, {&merged, in, out, &wbB}), &cq, ggx, ggy, div_up(uint32_t(L.cout), 8));
        std::swap(in, out);
      }
      if (!trace_prefix.empty()) {
        if (!submit()) return fail("trace prior output submit");
        trace("prior-output.f32",merged.map,nHR*4);
        gpu_->begin();
      }
    }
  }
  if (hyb_done && !trace_prefix.empty()) {
    if (!submit()) return fail("trace hybrid submit");
    trace("hybrid.f32", hybO.map, nHR * 4);
    gpu_->begin();
  }
  if (!submit()) return fail("final submit");
  if (hyb_done) z_out->assign(hybO.as<float>(), hybO.as<float>() + nHR);
  else z_out->assign(z.as<float>(), z.as<float>() + nHR);
  SolveSafety(z_out, ref_start, h, w, s, prm.clip, prm.wb, hdr_unfilled, hdr_lower, st);
  if (!zavg.empty()) {   // luma of the fit (z), chroma (wb-space R-Y, B-Y) of the average
    const size_t HW = size_t(H) * W;
    const float* wb = prm.wb;
    float* o = z_out->data();
    // Mode 3: luma = Ya + w (Yf - Ya), w = structure / (structure + t noise): the average's clean luma
    // in flat areas, the fit's sharper luma on edges / texture (structure = 3x3 mean squared gradient
    // of the average's luma, noise = the per-sample model a y + b over K frames).
    if (cavg == 5) {
      // Mode 5: out = avg + w_c (fit - avg) per channel c in {Y, R-Y, B-Y} (wb space), Wiener weights
      // w_c = max(E_c - t_c nv_c, 0) / E_c from the 5x5 mean energy E_c of the detail layer and the
      // model noise of one merged sample nv = (a y + b) / K (chroma: t scaled by LKRL_CT).
      // Strength follows the measured noise (user 2026-11-14: ~1 sigma in dim scenes, off in daylight):
      // relative noise at mid-grey sqrt(0.18 a + b) / 0.18, ramp 3 % (off) .. 6 % (t = 1).
      const float rel = std::sqrt(std::max(0.18f * prm.noise_a + prm.noise_b, 0.0f)) / 0.18f;
      // Luma = the fit, always (2026-11-17); see the GPU path above. LKRL_LT re-enables the shrink.
      (void)rel; const float t_auto = 0.0f;
      const float t = std::getenv("LKRL_LT") ? float(std::atof(std::getenv("LKRL_LT"))) : t_auto;
      // Chroma: from the all-frame average by default (tc < 0). The 2x edge zipper is the fit's CHROMA
      // (car burst 184641: chroma zipper-line power 0.0152 vs luma 0.0021; average chroma 0.0055, fit luma
      // unchanged). LKRL_CT >= 0 = Wiener-shrunk fit chroma detail instead.
      static const float tc = std::getenv("LKRL_CT") ? float(std::atof(std::getenv("LKRL_CT"))) : -1.0f;
      std::vector<float> D[3], Ya(HW), Ua(HW), Va(HW), Yc(HW), tmp(HW), e(HW);
      for (int c = 0; c < 3; ++c) D[c].resize(HW);
      for (size_t i = 0; i < HW; ++i) {
        const float rf = wb[0] * o[i], gf = wb[1] * o[HW + i], bf = wb[2] * o[2 * HW + i];
        const float ra = wb[0] * zavg[i], ga = wb[1] * zavg[HW + i], ba = wb[2] * zavg[2 * HW + i];
        const float yf = 0.25f * rf + 0.5f * gf + 0.25f * bf, ya = 0.25f * ra + 0.5f * ga + 0.25f * ba;
        Ya[i] = ya; Ua[i] = ra - ya; Va[i] = ba - ya;
        D[0][i] = yf - ya; D[1][i] = (rf - yf) - Ua[i]; D[2][i] = (bf - yf) - Va[i];
        Yc[i] = 0.25f * zavg[i] + 0.5f * zavg[HW + i] + 0.25f * zavg[2 * HW + i];
      }
      const float wbl = 0.25f * wb[0] + 0.5f * wb[1] + 0.25f * wb[2];
      const int r = 2;
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < H; ++y)
          for (int x = 0; x < W; ++x) {
            float a = 0; int n = 0;
            for (int dx = -r; dx <= r; ++dx) { const int xx = x + dx; if (xx < 0 || xx >= W) continue; const float v = D[c][size_t(y) * W + xx]; a += v * v; ++n; }
            tmp[size_t(y) * W + x] = a / float(n);
          }
        for (int y = 0; y < H; ++y)
          for (int x = 0; x < W; ++x) {
            float a = 0; int n = 0;
            for (int dy = -r; dy <= r; ++dy) { const int yy = y + dy; if (yy < 0 || yy >= H) continue; a += tmp[size_t(yy) * W + x]; ++n; }
            const size_t i = size_t(y) * W + x;
            const float E = a / float(n);
            const float nv = wbl * wbl * std::max(prm.noise_a * Yc[i] + prm.noise_b, 1e-12f) / float(K);
            const float tt = c == 0 ? t : t * tc;
            const float w = (c > 0 && tc < 0.0f) ? 0.0f : (E > 0.0f ? std::max(E - tt * nv, 0.0f) / E : 0.0f);
            e[i] = w;
          }
        if (c > 0 && tc < 0.0f) {
          // Near-clipped highlights (and 2 px around): each channel clips differently across frames, so
          // the average's chroma is false colour there (rainbow glints); keep the fit's chroma (FinishLook
          // neutralises it like LK-R's).
          std::vector<uint8_t> hot(HW, 0);
          for (size_t i = 0; i < HW; ++i) {
            const float m = std::max({o[i], o[HW + i], o[2 * HW + i], zavg[i], zavg[HW + i], zavg[2 * HW + i]});
            if (m >= 0.85f * prm.clip) hot[i] = 1;
          }
          for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
              bool near = false;
              for (int dy = -2; dy <= 2 && !near; ++dy)
                for (int dx = -2; dx <= 2 && !near; ++dx) {
                  const int yy = y + dy, xx = x + dx;
                  if (yy >= 0 && xx >= 0 && yy < H && xx < W && hot[size_t(yy) * W + xx]) near = true;
                }
              if (near) e[size_t(y) * W + x] = 1.0f;
            }
        }
        for (size_t i = 0; i < HW; ++i) D[c][i] *= e[i];
      }
      for (size_t i = 0; i < HW; ++i) {
        const float y = Ya[i] + D[0][i], u = Ua[i] + D[1][i], v = Va[i] + D[2][i];
        const float rr = y + u, bb = y + v, gg = (y - 0.25f * rr - 0.25f * bb) / 0.5f;
        o[i] = rr / wb[0]; o[HW + i] = gg / wb[1]; o[2 * HW + i] = bb / wb[2];
      }
      zavg.clear();
    }
    std::vector<float> lw;
    if (cavg == 4) {
      // Mode 4: Wiener shrinkage of the detail layer D = Yf - Ya (what the fit adds over the average):
      // w = max(E - t nv, 0) / E, E = 5x5 mean of D^2, nv = model noise of one merged sample (a y + b) / K.
      // Real texture (E well above what noise explains) keeps the fit; noise-only areas get the average.
      static const float t = std::getenv("LKRL_LT") ? float(std::atof(std::getenv("LKRL_LT"))) : 16.0f;
      const float wbl = 0.25f * wb[0] + 0.5f * wb[1] + 0.25f * wb[2];
      std::vector<float> d2(HW), Yc(HW), tmp(HW);
      for (size_t i = 0; i < HW; ++i) {
        const float yf = 0.25f * wb[0] * o[i] + 0.5f * wb[1] * o[HW + i] + 0.25f * wb[2] * o[2 * HW + i];
        const float ya = 0.25f * wb[0] * zavg[i] + 0.5f * wb[1] * zavg[HW + i] + 0.25f * wb[2] * zavg[2 * HW + i];
        d2[i] = (yf - ya) * (yf - ya);
        Yc[i] = 0.25f * zavg[i] + 0.5f * zavg[HW + i] + 0.25f * zavg[2 * HW + i];
      }
      const int r = 2;
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          float a = 0; int n = 0;
          for (int dx = -r; dx <= r; ++dx) { const int xx = x + dx; if (xx < 0 || xx >= W) continue; a += d2[size_t(y) * W + xx]; ++n; }
          tmp[size_t(y) * W + x] = a / float(n);
        }
      lw.resize(HW);
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          float a = 0; int n = 0;
          for (int dy = -r; dy <= r; ++dy) { const int yy = y + dy; if (yy < 0 || yy >= H) continue; a += tmp[size_t(yy) * W + x]; ++n; }
          const size_t i = size_t(y) * W + x;
          const float E = a / float(n);
          const float nv = wbl * wbl * std::max(prm.noise_a * Yc[i] + prm.noise_b, 1e-12f) / float(K);
          lw[i] = E > 0.0f ? std::max(E - t * nv, 0.0f) / E : 0.0f;
        }
    }
    if (cavg == 3) {
      static const float t = std::getenv("LKRL_LT") ? float(std::atof(std::getenv("LKRL_LT"))) : 1.0f;
      std::vector<float> Ya(HW), Yc(HW), gq(HW);
      for (size_t i = 0; i < HW; ++i) {
        Ya[i] = 0.25f * wb[0] * zavg[i] + 0.5f * wb[1] * zavg[HW + i] + 0.25f * wb[2] * zavg[2 * HW + i];
        Yc[i] = 0.25f * zavg[i] + 0.5f * zavg[HW + i] + 0.25f * zavg[2 * HW + i];
      }
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          const size_t i = size_t(y) * W + x;
          const float gx = Ya[size_t(y) * W + std::min(x + 1, W - 1)] - Ya[size_t(y) * W + std::max(x - 1, 0)];
          const float gy = Ya[size_t(std::min(y + 1, H - 1)) * W + x] - Ya[size_t(std::max(y - 1, 0)) * W + x];
          gq[i] = 0.25f * (gx * gx + gy * gy);
        }
      lw.resize(HW);
      const float wbl = 0.25f * wb[0] + 0.5f * wb[1] + 0.25f * wb[2];
      for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
          float g = 0.0f; int n = 0;
          for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
              const int yy = y + dy, xx = x + dx;
              if (yy < 0 || xx < 0 || yy >= H || xx >= W) continue;
              g += gq[size_t(yy) * W + xx]; ++n;
            }
          g /= float(n);
          const size_t i = size_t(y) * W + x;
          const float nv = wbl * wbl * std::max(prm.noise_a * Yc[i] + prm.noise_b, 1e-12f) / float(K);
          lw[i] = g / (g + t * nv);
        }
    }
    for (size_t i = 0; i < (zavg.empty() ? 0 : HW); ++i) {
      float r = wb[0] * o[i], g = wb[1] * o[HW + i], b = wb[2] * o[2 * HW + i];
      float Yf = 0.25f * r + 0.5f * g + 0.25f * b;
      if (!lw.empty()) {
        const float Yav = 0.25f * wb[0] * zavg[i] + 0.5f * wb[1] * zavg[HW + i] + 0.25f * wb[2] * zavg[2 * HW + i];
        Yf = Yav + lw[i] * (Yf - Yav);
      }
      float ra = wb[0] * zavg[i], ga = wb[1] * zavg[HW + i], ba = wb[2] * zavg[2 * HW + i];
      const float Ya = 0.25f * ra + 0.5f * ga + 0.25f * ba;
      o[i] = (Yf + ra - Ya) / wb[0]; o[HW + i] = (Yf + ga - Ya) / wb[1]; o[2 * HW + i] = (Yf + ba - Ya) / wb[2];
    }
  }
  if (resid_out) resid_out->assign(e.as<float>(), e.as<float>() + nLR);
  if (weights_out) weights_out->assign(wt.as<float>(), wt.as<float>() + nLR);
  if (noise_scale) {
    const size_t HW = size_t(H) * W;
    const int* c1 = cov1.as<int>();
    const int* cw = cov.as<int>();
    noise_scale->resize(HW);
    if (std::getenv("LKRL_LDBG")) {
      double mx = 0; for (size_t i2 = 0; i2 < 3 * HW; ++i2) mx = std::max(mx, double(c1[i2]) / q.dscale);
      std::fprintf(stderr, "Ldbg max plain coverage %.3f  estimate K/(2 s^2) %.3f\n", mx, double(K) * 0.5 / (s * s));
    }
    for (size_t i = 0; i < HW; ++i) {
      const double a = double(c1[i]) + c1[HW + i] + c1[2 * HW + i];
      const double b = double(cw[i]) + cw[HW + i] + cw[2 * HW + i];
      const float rho = a > 0 ? float(std::min(b / a, 1.0)) : 1.0f;
      if (hdr) {   // weights carry each frame's inverse noise variance / hdr_fmax: below 1 where the long frame cleans shadows
        const double inf = a > 0 ? b * hdr_fmax / a : 1.0;   // merged information vs plain coverage of usable samples
        (*noise_scale)[i] = std::clamp(float(std::sqrt(0.8 / std::max(inf, 1e-3))), 0.3f, 2.0f * std::sqrt(float(K)));
        continue;
      }
      (*noise_scale)[i] = std::min(std::sqrt(std::max(0.8f / std::max(rho, 1e-3f), 1.0f)), std::sqrt(float(K)));
    }
  }
  // HDR bracket deringing (2026-12-06): at a recovered lamp edge the step is ~25x the reference clip, and the fit
  // undershoots one pixel outside it to ~0 (a black dotted outline round the bulbs in an editor, Hdr.zip). The
  // shift-and-add average does not ring: next to such an edge (5 x 5 max of the average > 4 x the reference
  // clip) no pixel goes below the darkest average pixel of its 3 x 3. Normal merges are unchanged.
  static const bool hdr_dering_off = std::getenv("LKRL_HDR_DERING") && std::getenv("LKRL_HDR_DERING")[0] == '0';
  if (z_out && !hdr_lower.empty() && !hdr_dering_off) {
    const float* av = (gpu_hyb && hyb_done) ? zavgB.as<float>() : (zavg.size() == nHR ? zavg.data() : nullptr);
    if (av) {
      float emin = 1.0f;
      for (float v : prm.exposure) emin = std::min(emin, std::max(v, 1e-3f));
      const float edge = 4.0f * HalfRound(prm.clip) * emin;
      const size_t HWp = size_t(H) * W;
      std::vector<float> amax(HWp), tmp(HWp);
      for (size_t q = 0; q < HWp; ++q) amax[q] = std::max({av[q], av[HWp + q], av[2 * HWp + q]});
      for (int pass = 0; pass < 2; ++pass) {   // separable 5 x 5 max
        for (int Y = 0; Y < H; ++Y)
          for (int X = 0; X < W; ++X) {
            float m = 0.0f;
            for (int d = -2; d <= 2; ++d) {
              const int YY = pass ? std::clamp(Y + d, 0, H - 1) : Y, XX = pass ? X : std::clamp(X + d, 0, W - 1);
              m = std::max(m, amax[size_t(YY) * W + XX]);
            }
            tmp[size_t(Y) * W + X] = m;
          }
        amax.swap(tmp);
      }
      float* zo = z_out->data();
      size_t fixed = 0;
      for (int Y = 0; Y < H; ++Y)
        for (int X = 0; X < W; ++X) {
          const size_t q = size_t(Y) * W + X;
          if (amax[q] <= edge) continue;
          for (int c = 0; c < 3; ++c) {
            const float* ac = av + c * HWp;
            float lo = ac[q];
            for (int dy = -1; dy <= 1; ++dy)
              for (int dx = -1; dx <= 1; ++dx)
                lo = std::min(lo, ac[size_t(std::clamp(Y + dy, 0, H - 1)) * W + std::clamp(X + dx, 0, W - 1)]);
            lo = std::max(lo, 0.0f);
            if (zo[c * HWp + q] < lo) { zo[c * HWp + q] = lo; ++fixed; }
          }
        }
      if (std::getenv("LKRL_HDR_LB_LOG")) std::fprintf(stderr, "hdr dering: %zu samples raised\n", fixed);
    }
  }
  if (z_out) trace("final-z.f32", z_out->data(), nHR * 4);   // BM3D-lite prototype input
  if (noise_scale && noise_scale->size() == size_t(H) * W) trace("noise-scale.f32", noise_scale->data(), size_t(H) * W * 4);
  if (x_out && prm.dct) {
    if (!denoiseDct(*z_out, H, W, prm, noise_scale, x_out, &S, err)) return false;
    if (S.prior_calls) trace("final-x.f32", x_out->data(), nHR * 4);
  }
  std::memcpy(p.data(), pb.map, p.size() * 4);
  if (!dense_path && !fine) std::memcpy(dloc.data(), db.map, dloc.size() * 4);
  if (prm.profile) S.profile = gpu_->profileReport();
  S.ms_total = now_ms() - t0;
  if (st) *st = S;
  return true;
}

bool LiteSolver::denoiseDct(const std::vector<float>& fit, int H, int W, const LiteParams& prm,
                            const std::vector<float>* noise_scale, std::vector<float>* x_out,
                            LiteStats* st, std::string* err) {
  auto fail = [&](const char* message) {
    if (err) *err = message;
    gpu_->resetSets();
    return false;
  };
  const size_t nHR = size_t(H) * W * 3;
  if (prm.dct_fallback && noise_scale && noise_scale->size() == size_t(H) * W &&
      prm.dct_grain <= 0.0f && !prm.dct_chroma_all && prm.dct_wiener <= 0.0f &&
      std::none_of(noise_scale->begin(), noise_scale->end(), [](float value) { return value > 1.0f; })) {
    *x_out = fit;
    return true;
  }
  const double prior_start = now_ms();
  size_t slot = 0;
  auto buf = [&](size_t bytes, bool host_read = false) -> Buffer& {
    if (dcache_.size() <= slot) dcache_.emplace_back();
    Entry& en = dcache_[slot++];
    if (!en.buf.map || en.bytes != bytes || en.host_read != host_read) {
      gpu_->free(en.buf);
      en.buf = gpu_->alloc(bytes, host_read);
      en.bytes = bytes;
      en.host_read = host_read;
    }
    return en.buf;
  };
  if (H < 8 || W < 8 || (H & 3) || (W & 3)) return fail("dct needs H, W >= 8 and divisible by 4");
  const int ny = (H - 8) / 4 + 1, nx = (W - 8) / 4 + 1;
  Buffer &z = buf(nHR * 4), &xb = buf(nHR * 4, true), &dns = buf(size_t(H) * W * 4), &diw = buf(size_t(((H + W + 8 + 3) & ~3) + 64) * 4),
         &dnv = buf(size_t(ny) * nx * 4);
  for (const auto& entry : dcache_) if (!entry.buf.map) return fail("dct buffers");
  std::memcpy(z.map, fit.data(), nHR * 4);
  static const float win[8] = {0.03806023f, 0.30865828f, 0.69134172f, 0.96193977f,
                               0.96193977f, 0.69134172f, 0.30865828f, 0.03806023f};
  float* iw = diw.as<float>();
  auto axis = [&](int n, int blocks, float* o) {
    std::vector<float> sum(size_t(n), 0.0f);
    for (int b = 0; b < blocks; ++b)
      for (int i = 0; i < 8; ++i) sum[size_t(b * 4 + i)] += win[i];
    for (int i = 0; i < n; ++i) o[i] = 1.0f / sum[size_t(i)];
  };
  axis(H, ny, iw);
  axis(W, nx, iw + H);
  const bool hns = noise_scale && noise_scale->size() == size_t(H) * W;
  if (hns && prm.dct_fallback) {
    float* d = dns.as<float>();
    static const int even = std::getenv("LKRL_EVEN") ? std::atoi(std::getenv("LKRL_EVEN")) : 1;
    if (!even) {   // old: only the noise left by lost frames relative to a full merge, sqrt(max(ns^2 - 1, 0))
      for (size_t i = 0; i < size_t(H) * W; ++i) d[i] = std::sqrt(std::max((*noise_scale)[i] * (*noise_scale)[i] - 1.0f, 0.0f));
    } else {
      // Grain evening (rawr rx_even, 2026-12-02): remove the noise above a FULL merge's level, not above 1.
      // m = ns^2 (variance vs an equal-exposure full merge, 0.8 = all frames). An HDR bracket's long frames
      // take static areas well below that (m_full = 0.8 K / sum e^2, 33TJ 0.29), so moving people kept the
      // reference's m ~ 1-8 untouched next to clean ground. A local "clean neighbours" minimum (first try)
      // failed on large movers: inside the woman of 33TJ (~800 px at 2x) every neighbour was as noisy.
      // Normal bursts: tol x m_full = 1 = the old rule.
      static const float tol = std::getenv("LKRL_EVEN_TOL") ? float(std::atof(std::getenv("LKRL_EVEN_TOL"))) : 1.25f;
      double se = 0;
      for (float e : prm.exposure) se += double(e) * e;
      const float mfull = prm.exposure.empty() || se <= 0 ? 0.8f : float(0.8 * prm.exposure.size() / se);
      const float mt = tol * std::max(mfull, 0.09f);   // 0.09 = ns floor 0.3 squared
      for (size_t i = 0; i < size_t(H) * W; ++i) {
        const float m = (*noise_scale)[i] * (*noise_scale)[i];
        d[i] = std::sqrt(std::max(m - mt, 0.0f));
      }
    }
  } else if (hns) std::memcpy(dns.map, noise_scale->data(), size_t(H) * W * 4);
  const float denom = prm.noise_a * 0.18f + prm.noise_b;
  // Measured merged noise (2026-11-17): sigma/sqrt(K) under-reads Lite's real merged noise ~3x on
  // real bursts (the fit does not average perfectly). In the noise-following modes the level is
  // scaled by the ratio measured on THIS image: per 8x8 block, pixel variance of the merged luma
  // over the model variance, on blocks with no lost frames; the 2nd percentile picks flat blocks
  // (texture only raises a block), divided by that percentile of chi^2(63)/63 (pure noise). 1..16.
  float noise_gain = 1.0f;
  if (prm.dct_chroma_all || prm.dct_grain > 0.0f) {
    static const float qf = std::getenv("LKRL_NQ") ? float(std::atof(std::getenv("LKRL_NQ"))) : 0.02f;
    const float* zz = fit.data();
    const size_t HW = size_t(H) * W;
    const float la = denom > 0 ? prm.noise_a / denom : 0.0f, lb = denom > 0 ? prm.noise_b / denom : 1.0f;
    const float s2 = prm.dct_sigma * prm.dct_sigma;
    std::vector<float> rr, rl;   // rl: blocks with lost frames, variance divided by their mean ns^2
    for (int by = 0; by + 8 <= H; by += 8)
      for (int bx = 0; bx + 8 <= W; bx += 8) {
        double sm = 0, sq = 0, n2 = 0; bool lostb = false;
        for (int y = by; y < by + 8; ++y)
          for (int x = bx; x < bx + 8; ++x) {
            const size_t i = size_t(y) * W + x;
            const float ns = hns ? (*noise_scale)[i] : 1.0f;
            if (ns > 1.0f) lostb = true;
            n2 += double(std::max(ns, 1.0f)) * std::max(ns, 1.0f);
            const double v = 0.25 * (zz[i] * prm.wb[0] + zz[2 * HW + i] * prm.wb[2]) + 0.5 * zz[HW + i] * prm.wb[1];
            sm += v; sq += v * v;
          }
        const double m = sm / 64, var = std::max(sq / 64 - m * m, 0.0) * 64.0 / 63.0;
        const double mv = s2 * std::max(la * std::max(m, 0.0) + lb, 0.0);
        if (!(mv > 0)) continue;
        if (lostb) rl.push_back(float(var / (mv * n2 / 64.0)));
        else rr.push_back(float(var / mv));
      }
    // A tile whose blocks all lost frames (moving water, people) used to fall back to gain 1 while its
    // neighbours measured ~16: rectangles of noisy next to smooth (0006_20160721_193344_227 river,
    // "lower half noisy, upper half heavily denoised", 2026-12-02). Measure it on the lost blocks with
    // their known extra noise (ns^2) instead, so every tile follows the same measured merged noise.
    if (rr.size() < 16) rr.insert(rr.end(), rl.begin(), rl.end());
    if (rr.size() >= 16) {
      const size_t k = size_t(qf * (rr.size() - 1));
      std::nth_element(rr.begin(), rr.begin() + k, rr.end());
      // percentile of chi^2(63)/63 for pure noise ~ 1 + z_q sqrt(2/63) (z from a logistic fit of the normal)
      const float zq = -1.7f * std::log((1.0f - qf) / qf) / 3.0f;
      const float pq = std::max(1.0f + zq * std::sqrt(2.0f / 63.0f), 0.3f);
      // Cap: a tile with no flat block cannot be measured (texture reads as noise); 16 = 4x the model sigma.
      noise_gain = std::min(std::max(rr[k] / pq, 1.0f), 16.0f);
    }
    if (std::getenv("LKRL_NGAIN_LOG")) std::fprintf(stderr, "dct noise gain %.2f (%zu blocks) sigma %.3g\n", noise_gain, rr.size(), prm.dct_sigma);
  }
  // Coloured-noise luma Wiener: per-coefficient noise spectrum of THIS tile's merged luma, in units of the
  // push's sigma2 x level (so the shader's threshold is k^2 x sigma2 x level x shape[j][r]). Blocks: 8x8 on
  // an 8 px grid, no lost frames, ranked by their LOW-frequency AC energy (u + v = 1..3) only, so the
  // lowest 10 % are flat without biasing the high-frequency estimate (ranking on all AC would pick blocks
  // whose fine noise happened to be small). Mean energy per coefficient over those blocks.
  const int sho = (H + W + 8 + 3) & ~3;
  float wien2 = 0.0f;
  if (prm.dct_wiener > 0.0f) {
    float* shape = diw.as<float>() + sho;
    for (int i = 0; i < 64; ++i) shape[i] = 0.0f;
    float Cm[8][8];
    for (int u = 0; u < 8; ++u)
      for (int x = 0; x < 8; ++x)
        Cm[u][x] = (u == 0 ? std::sqrt(0.125f) : 0.5f) * std::cos(float(M_PI) * (2 * x + 1) * u / 16.0f);
    const float* zz = fit.data();
    const size_t HW = size_t(H) * W;
    const float la = denom > 0 ? prm.noise_a / denom : 0.0f, lb = denom > 0 ? prm.noise_b / denom : 1.0f;
    const float s2g = prm.dct_sigma * prm.dct_sigma * noise_gain;
    struct Blk { float lf; std::array<float, 64> e; };
    std::vector<Blk> blks;
    blks.reserve(size_t(H / 8) * (W / 8));
    for (int by = 0; by + 8 <= H; by += 8)
      for (int bx = 0; bx + 8 <= W; bx += 8) {
        float b[8][8], t[8][8];
        double m = 0; bool lost = false;
        for (int y = 0; y < 8; ++y)
          for (int x = 0; x < 8; ++x) {
            const size_t i = size_t(by + y) * W + bx + x;
            if (hns && (*noise_scale)[i] > 1.0f) lost = true;
            b[y][x] = 0.25f * (zz[i] * prm.wb[0] + zz[2 * HW + i] * prm.wb[2]) + 0.5f * zz[HW + i] * prm.wb[1];
            m += b[y][x];
          }
        if (lost) continue;
        m /= 64.0;
        const double mv = s2g * std::max(la * std::max(m, 0.0) + lb, 0.0);
        if (!(mv > 0)) continue;
        for (int y = 0; y < 8; ++y)
          for (int u = 0; u < 8; ++u) { float a = 0; for (int x = 0; x < 8; ++x) a += Cm[u][x] * b[y][x]; t[y][u] = a; }
        Blk k; k.lf = 0;
        for (int v = 0; v < 8; ++v)
          for (int u = 0; u < 8; ++u) {
            float a = 0; for (int y = 0; y < 8; ++y) a += Cm[v][y] * t[y][u];
            const float e = float(a * a / mv);
            k.e[size_t(v * 8 + u)] = e;
            if (u + v >= 1 && u + v <= 3) k.lf += e;
          }
        blks.push_back(k);
      }
    if (blks.size() >= 64) {
      const size_t q = std::max<size_t>(32, blks.size() / 10);
      std::nth_element(blks.begin(), blks.begin() + q, blks.end(), [](const Blk& a, const Blk& b) { return a.lf < b.lf; });
      for (size_t i = 0; i < q; ++i)
        for (int c = 0; c < 64; ++c) shape[c] += blks[i].e[size_t(c)] / float(q);
      shape[0] = 0.0f;
      wien2 = prm.dct_wiener * prm.dct_wiener;
      if (std::getenv("LKRL_WIEN_LOG")) {
        std::fprintf(stderr, "wiener shape (%zu/%zu blocks), row v=0: ", q, blks.size());
        for (int c = 0; c < 8; ++c) std::fprintf(stderr, "%.2f ", shape[c]);
        std::fprintf(stderr, " diag: ");
        for (int c = 0; c < 8; ++c) std::fprintf(stderr, "%.2f ", shape[c * 9]);
        std::fprintf(stderr, "\n");
      }
    }
  }
  DctPush d{H, W, ny, nx, 0, 0, H / 4, hns ? 1 : 0, prm.dct_sigma * prm.dct_sigma * noise_gain,
            denom > 0 ? prm.noise_a / denom : 0.0f, denom > 0 ? prm.noise_b / denom : 1.0f,
            prm.dct_luma * prm.dct_luma, prm.dct_chroma * prm.dct_chroma, prm.wb[0], prm.wb[1], prm.wb[2],
            prm.dct_dark_level, prm.dct_dark_cap, prm.dct_dark_luma, prm.dct_luma_cap, prm.dct_chroma_all ? 1.0f : 0.0f, prm.dct_luma_floor,
            prm.dct_fallback ? prm.dct_grain * prm.dct_grain : 0.0f,
            prm.dct_grain_rel * prm.dct_grain_rel, prm.dct_grain_rho, prm.dct_chroma_norm ? 1.0f : 0.0f, prm.dct_grain_tilt,
            prm.dct_grain_sub, wien2, sho};
  gpu_->resetSets();
  // LKRL_DCT_OLD (debug.lkr.dctold): the previous one-block-per-invocation shaders, for A/B.
  static const bool dct_old = std::getenv("LKRL_DCT_OLD") && std::atoi(std::getenv("LKRL_DCT_OLD")) != 0;
  const Pipeline &py_ = dct_old ? kdyo_ : kdy_, &pu_ = dct_old ? kduo_ : kdu_, &pv_ = dct_old ? kdvo_ : kdv_;
  VkDescriptorSet sy = gpu_->set(py_, {&z, &xb, &dns, &diw, &dnv}), su = gpu_->set(pu_, {&z, &xb, &dns, &diw, &dnv}),
                  sv = gpu_->set(pv_, {&z, &xb, &dns, &diw, &dnv}), sc = gpu_->set(kdyuv_, {&xb});
  gpu_->begin();
  gpu_->fill(xb, 0);
  const std::pair<const Pipeline*, VkDescriptorSet> ch[3] = {{&py_, sy}, {&pu_, su}, {&pv_, sv}};
  for (const auto& c : ch)
    for (d.py = 0; d.py < 2; ++d.py)
      for (d.px = 0; d.px < 2; ++d.px) {
        if (dct_old)
          gpu_->dispatch(*c.first, c.second, &d, uint32_t((nx + 1) / 2 + 3) / 4, uint32_t((ny + 1) / 2 + 3) / 4);
        else   // dct_x.glsl: 8 blocks (8 row invocations each) per workgroup, blocks of this phase in x.
          gpu_->dispatch(*c.first, c.second, &d, uint32_t(((nx + 1) / 2) * ((ny + 1) / 2) + 7) / 8, 1);
      }
  gpu_->dispatch(kdyuv_, sc, &d, uint32_t(W / 4 + 15) / 16, uint32_t(H + 15) / 16);
  if (!gpu_->submit()) return fail("dct submit");
  // DCT keeps each block's DC component. A large change in a plane's
  // mean indicates a broken GPU result, even when every sample is finite.
  const float* filtered = xb.as<float>();
  const size_t pixels = size_t(H) * W;
  double before[3]{}, after[3]{};
  bool sane = true;
  for (int c = 0; c < 3; ++c) {
    for (size_t i = c * pixels; i < (c + 1) * pixels; ++i) {
      before[c] += fit[i];
      after[c] += filtered[i];
      sane &= std::isfinite(filtered[i]);
    }
    before[c] /= pixels;
    after[c] /= pixels;
    sane &= std::abs(after[c] - before[c]) <= 0.003 + 0.10 * std::abs(before[c]);
  }
  if (sane && d.k_y2 == 0.0f && d.grain_rel2 == 0.0f && d.wien2 == 0.0f) {
    // Colour-only filtering also preserves the white-balanced luma at each pixel.
    const auto luma = [&](const float* rgb, size_t i) {
      return 0.25f * (prm.wb[0] * rgb[i] + prm.wb[2] * rgb[2 * pixels + i]) +
             0.5f * prm.wb[1] * rgb[pixels + i];
    };
    for (size_t i = 0; i < pixels && sane; i += 17) {
      const float y = luma(fit.data(), i);
      sane = std::abs(luma(filtered, i) - y) <= 0.001f + 0.01f * std::abs(y);
    }
  }
  st->ms_prior += now_ms() - prior_start;
  ++st->submits;
  if (!sane) {
    const char* message = "DCT rejected: RGB means %.4f %.4f %.4f -> %.4f %.4f %.4f, using fitted RGB";
#ifdef __ANDROID__
    __android_log_print(ANDROID_LOG_WARN, "RawLensLkr", message,
                        before[0], before[1], before[2], after[0], after[1], after[2]);
#else
    std::fprintf(stderr, message, before[0], before[1], before[2], after[0], after[1], after[2]);
    std::fputc('\n', stderr);
#endif
    *x_out = fit;
    return true;
  }
  x_out->assign(xb.as<float>(), xb.as<float>() + nHR);
  if (std::getenv("LKRL_WIEN_LOG")) {
    double dmax = 0; for (size_t i = 0; i < nHR; ++i) dmax = std::max(dmax, double(std::fabs((*x_out)[i] - fit[i])));
    std::fprintf(stderr, "dct wien2 %.3f sho %d sigma2 %.3g max|x-fit| %.4g\n", d.wien2, d.sho, d.sigma2, dmax);
  }
  ++st->prior_calls;
  return true;
}

bool LiteSolver::finish(const float* z, std::vector<float>* x, int H, int W, const FinishArgs& fa,
                        const std::vector<float>* noise_scale, std::string* err) {
  auto fail = [&](const char* m) { if (err) *err = m; gpu_->resetSets(); return false; };
  if (!ok_ || !fin_.made()) return fail("fin pipeline");
  const size_t HW = size_t(H) * W;
  size_t slot = 0;
  auto buf = [&](size_t bytes, bool host_read = false) -> Buffer& {
    if (fcache_.size() <= slot) fcache_.emplace_back();
    Entry& en = fcache_[slot++];
    if (!en.buf.map || en.bytes != bytes || en.host_read != host_read) {
      gpu_->free(en.buf);
      en.buf = gpu_->alloc(bytes, host_read);
      en.bytes = bytes; en.host_read = host_read;
    }
    return en.buf;
  };
  const bool hns = noise_scale && noise_scale->size() == HW &&
      (fa.grain > 0.0f || (fa.notch && std::any_of(noise_scale->begin(), noise_scale->end(),
                                                 [](float factor) { return factor > 1.0f; })));
  Buffer &bx = buf(3 * HW * 4, true), &bz = buf(fa.grain > 0.0f ? 3 * HW * 4 : 16), &bns = buf(hns ? HW * 4 : 16), &bp = buf(4 * HW * 4),
         &bt = buf(fa.notch ? 3 * HW * 4 : 16), &bm = buf(2 * HW * 4), &bk = buf(3 * HW * 4);
  for (size_t i = 0; i < slot; ++i) if (!fcache_[i].buf.map) return fail("fin buffers");
  std::memcpy(bx.map, x->data(), 3 * HW * 4);
  if (fa.grain > 0.0f) std::memcpy(bz.map, z, 3 * HW * 4);
  if (hns) std::memcpy(bns.map, noise_scale->data(), HW * 4);
  struct FinPush { int32_t H, W, mode, pl, sm, has_ns, notch, desat; float wbr, wbg, wbb, clip, grain, eqs, p0, p1;
                   float hr, hg, hb, hrec; };
  static_assert(sizeof(FinPush) == 80, "fin push");
  FinPush f{H, W, 0, 0, 0, hns ? 1 : 0, fa.notch ? 1 : 0, fa.desat ? (std::getenv("LKRL_HL_OLD") ? 2 : 1) : 0, fa.wb[0], fa.wb[1], fa.wb[2],
            fa.clip, fa.grain, fa.eq_strength, 0.0f, 0.0f, fa.hl_ratio[0], fa.hl_ratio[1], fa.hl_ratio[2],
            fa.hl_rec ? 1.0f : 0.0f};
  gpu_->resetSets();
  VkDescriptorSet st = gpu_->set(fin_, {&bx, &bz, &bns, &bp, &bt, &bm, &bk});
  const uint32_t gx = div_up(uint32_t(W), 16), gy = div_up(uint32_t(H), 16);
  auto run = [&](int mode, int pl = 0, int sm = 0, uint32_t planes = 1) {
    FinPush p = f;
    p.mode = mode;
    p.pl = pl;
    p.sm = sm;
    gpu_->dispatch(fin_, st, &p, gx, gy, planes);
  };
  static const bool notch2 = std::getenv("LKRL_NOTCH2") != nullptr;
  // Three steps ping-pong P -> T -> P -> T, then one write-back (4 passes, was 6; same sums). LKRL_NOTCH2: separable.
  auto notch = [&](int pl, uint32_t planes = 1) {
    if (notch2) {
      for (int sm = 0; sm < 3; ++sm) { run(10, pl, sm, planes); run(11, pl, sm, planes); }
      return;
    }
    run(12, pl, 0, planes);
    run(14, pl, 1, planes);
    run(12, pl, 2, planes);
    run(13, pl, 2, planes);
  };
  gpu_->begin();
  if (fa.notch) {
    run(0); run(1); run(2);
    notch(1, 3);
    run(3);
    if (hns) { notch(1); run(4); }
  }
  if (fa.grain > 0.0f || fa.notch) run(5);
  if (fa.grain > 0.0f && fa.notch) notch(0);
  run(6);
  // Highlight recovery (2026-11-27): donor block sums, then the per-pixel rebuild. Same condition as the
  // shader's rec (desat 1 + hrec), so the CPU HighlightRecover and this path agree.
  if (fa.desat && fa.hl_rec && !std::getenv("LKRL_HL_OLD")) {
    FinPush p = f;
    p.mode = 20;
    gpu_->dispatch(fin_, st, &p, div_up(div_up(uint32_t(W), 16u), 16u), div_up(div_up(uint32_t(H), 16u), 16u), 1);
    run(21);
  }
  if (!gpu_->submit()) return fail("fin submit");
  x->assign(bx.as<float>(), bx.as<float>() + 3 * HW);
  return true;
}

}  // namespace lkrl

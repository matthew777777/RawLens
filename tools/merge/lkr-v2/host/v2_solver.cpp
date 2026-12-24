// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The Apache-only v2 build (lkrv2_apache, plan §0.14 / D17, 2026-12-19): lkrl::Solver without Lite's solver. Every tile goes to the v2
// tile hook, which also finishes it (finish/finish.cpp); a tile v2 declines is an error here (in RawLens Lite takes it). Also the pieces of
// lkrl_solver.cpp / lkrl_adapter.cpp the front end and the hook call (copied unchanged: HdrStart, SolveSafety, hook registry), and
// no-op stand-ins for Lite's NPU prior / UNet / Vulkan-hang record, which v2 does not use.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "lkrl_api.h"
#include "lkrl_gpu.h"
#include "lkrl_prior.h"
#include "lkrl_mhc.h"
#include "lkrl_parallel.h"

namespace lkrl {
static std::atomic<TileSolverHook> g_tile_hook{nullptr};
void SetTileSolverHook(TileSolverHook hook) { g_tile_hook.store(hook); }
bool HasTileSolverHook() { return g_tile_hook.load() != nullptr; }
std::mutex& NpuSetupMutex() { static std::mutex m; return m; }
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
bool PriorEnabled() { return false; }
bool NpuDenoiseEnabled() { return false; }
void RecordVulkanNetHang(unsigned, unsigned) {}
bool VulkanNetHangRecorded(unsigned, unsigned) { return false; }

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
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
std::vector<float> HdrFillReference(const float* frames, int K, int h, int w, const std::vector<float>& p,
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
}  // namespace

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

struct PendingTile {
  SolveParams prm;
  std::vector<float> x;
  SolveStats S;
  double t0 = 0;
};
void PendingDeleter::operator()(PendingTile* p) const { delete p; }

Solver::Solver(Gpu* gpu) : gpu_(gpu), ok_(gpu != nullptr) {}
Solver::~Solver() = default;
std::string Solver::profileNames() const { return std::string(); }

bool Solver::solveBegin(const float* frames, int Kall, int h, int w, float* p, const SolveParams& requested, const PriorFn&, PendingPtr* pend) {
  const double t0 = now_ms();
  pend->reset(new PendingTile);
  PendingTile& T = **pend;
  T.t0 = t0;
  T.prm = requested;
  T.prm = requested;
  if (T.prm.no_prior) {
    T.prm.dct_prior = false;
    T.prm.notch = false;
    T.prm.grain = 0.0f;
    T.prm.fallback_chroma = 0.0f;
    T.prm.shadow_chroma = 0.0f;
  }
  const SolveParams& prm = T.prm;
  const int K = prm.holdout ? Kall - 1 : Kall;
  const TileSolverHook hk = g_tile_hook.load();
  if (!hk) { std::fprintf(stderr, "lkr-v2: no tile solver installed (Apache build)\n"); return false; }
  std::vector<float> pv(p, p + size_t(K) * 6), z, wt;
  TileSolveArgs ta{gpu_, frames, K, h, w, pv.data(), &prm};
  ta.x_final = &T.x;
  bool declined = false;
  std::string err;
  if (!hk(ta, &z, &wt, &declined, &err) || declined || T.x.empty()) {
    std::fprintf(stderr, "lkr-v2: tile %s (the Apache build has no Lite solver): %s\n", declined ? "declined" : "failed", err.c_str());
    return false;
  }
  std::copy(pv.begin(), pv.end(), p);
  return true;
}

bool Solver::solveEnd(PendingPtr* pend, std::vector<float>* x_out, SolveStats* st) {
  PendingTile& T = **pend;
  *x_out = std::move(T.x);
  T.S.total_ms = now_ms() - T.t0;
  if (st) *st = std::move(T.S);
  pend->reset();
  return true;
}
}  // namespace lkrl

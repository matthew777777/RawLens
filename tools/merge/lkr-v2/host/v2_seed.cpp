// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R Lite v2 seed, shared by the tile hook and Python training (ctypes, libv2_seed): the learned demosaic (v2_hgf.h) of the RGGB
// view, then UpsampleBilinear x s. Without its weights: DualGreen (v2_dualgreen.cpp). 2026-12-19: the RCD fallback (lkrl_rcd.cpp, not
// Apache-licensed) is gone (plan §0.14 licence item 1).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "lkrl_image.h"
#include "v2_hgf.h"
#include "lkrl_mhc.h"

// Learned demosaic for the start image (LKRV2_HGF=weights file, v2_hgf.h); LKRV2_HGF_OFF = offset in noise sigmas as for RCD (default 0)
static const lkrv2::Hgf* HgfNet() {
  static const lkrv2::Hgf* n = [] { auto* q = new lkrv2::Hgf; const char* f = std::getenv("LKRV2_HGF"); if (f && *f && !q->load(f)) std::fprintf(stderr, "lkr-v2: cannot load %s\n", f); return q; }();
  return n->w > 0 ? n : nullptr;
}
extern "C" void lkrv2_dualgreen(const float* raw, int h, int w, float a, float b, float* rgb);

// Seed (name kept for the Python ctypes callers). History, noise-safe RCD seed (2026-12-16): RCD interpolates with colour ratios, which blow up where noisy dark samples are near
// or below 0; the robust seed average then rejects the good frames against those outliers. An offset of a few noise
// sigmas at the view's mean level before RCD, subtracted after, keeps the ratios stable. night_902 36.5 -> 43.0 dB with
// the same network. Flat from 1 to 16 sigma; 64 costs up to 0.3 dB on daylight detail (vehicle, foliage).
extern "C" void lkrv2_seed_rcd_noise(const float* view, int h, int w, int s, float a, float b, float* z) {
  const size_t n = size_t(h) * w;
  if (const lkrv2::Hgf* net = HgfNet()) {
    static const float k = std::getenv("LKRV2_HGF_OFF") ? float(std::atof(std::getenv("LKRV2_HGF_OFF"))) : 0.0f;
    std::vector<float> v(view, view + n), rgb(3 * n);
    double m = 0;
    for (float q : v) m += q;
    const float o = k * float(std::sqrt(std::max(double(a) * std::max(m / double(n), 0.0) + double(b), 0.0)));
    for (float& q : v) q += o;
    net->run(v.data(), h, w, rgb.data());
    for (float& q : rgb) q -= o;
    if (s == 1) std::copy(rgb.begin(), rgb.end(), z); else lkrl::UpsampleBilinear(rgb.data(), 3, h, w, s, z);
    return;
  }
  // no learned demosaic: DualGreen (its own noise floors replace the offset trick)
  if (s == 1) { lkrv2_dualgreen(view, h, w, a, b, z); return; }
  std::vector<float> rgb(3 * n);
  lkrv2_dualgreen(view, h, w, a, b, rgb.data());
  lkrl::UpsampleBilinear(rgb.data(), 3, h, w, s, z);
}

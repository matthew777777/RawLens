// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <atomic>

namespace lkrv2 {
namespace fin {
// Colour sanity of the GPU solve (Adreno 650 pink LK-R, 2026-12-02: a saved DNG had green at 0.1x of
// R/B in every tile while the finish check stayed quiet, so the solve itself broke). The solve keeps
// each channel's mean: compare the solved tile with the reference frame's own RGGB site means and,
// when a channel is off by more than 3x (the broken solve was 10x; lamps and edges move tile means
// by up to ~2x legitimately), log it and rescale that channel to the raw mean.
void ColourCheck(FinishState& f) {
  const SolveParams& prm = *f.a.prm;
  const float* frames = f.a.frames;
  const int h = f.a.h, w = f.a.w;
  std::vector<float>& z = *f.z;
  const int Hs = prm.s * h, Ws = prm.s * w;
  const size_t hrp = size_t(Hs) * Ws;
  // Real HDR brackets (exposures spread past 1.4x): the reference raw is not in output units; skip.
  // Ordinary bursts carry per-frame brightness factors within a few % of the reference's 1.
  float emin = 1.0f, emax = 1.0f;
  for (float e : f.exposure) { emin = std::min(emin, e); emax = std::max(emax, e); }
  const bool bracketed = !(emin > 0.0f) || emax > 1.4f * emin;
  if (z.size() == 3 * hrp && !bracketed) {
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
      for (std::vector<float>* v : {&z})
        if (v->size() == 3 * hrp)
          for (int c = 0; c < 3; ++c)
            for (size_t i = 0; i < hrp; ++i) {
              float& q = (*v)[c * hrp + i];
              q = std::isfinite(q) ? q * gain[c] : float(raw[c]);
            }
    }
  }
}
}  // namespace fin
}  // namespace lkrv2

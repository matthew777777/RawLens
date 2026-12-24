// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>
#include <cmath>

#include "../v2_log.h"
#include "../v2_shrink.h"
#include "../v2_topcut.h"

namespace lkrv2 {
bool ShrinkNode::Run(TileState& t) {
  const lkrl::SolveParams& prm = *t.prm;
  std::vector<float>& out = *t.out;
  static const float nl[2][5] = {{.80f, .23f, .10f, .05f, .03f}, {.72f, .48f, .19f, .09f, .05f}}, nc[2][5] = {{.33f, .08f, .06f, .04f, .04f}, {.27f, .15f, .10f, .07f, .05f}};
  const size_t P = size_t(t.H) * t.W;
  std::vector<float> cov(3 * P), fr(P), tmp(P);
  t.ReadCoverage(cov.data());
  // the solve weights each sample by (noise at the tile's level) / (its own noise): undone, so this counts frames
  const float fs = std::max(t.noise_a * (t.image_level > 0 ? t.image_level : t.mean) + t.noise_b, 1e-20f);
  const float* zi = out.data();
  for (size_t i = 0; i < P; ++i) {
    const float l = 0.25f * (zi[i] + zi[2 * P + i]) + 0.5f * zi[P + i];
    fr[i] = std::min((cov[i] + cov[P + i] + cov[2 * P + i]) * float(t.s * t.s) * (t.noise_a * std::max(l, 0.0f) + t.noise_b) / fs, float(t.K));
  }
  static const float kf[3] = {0.375f, 0.25f, 0.0625f};
  TopCutSep(fr.data(), fr.data(), tmp.data(), t.H, t.W, kf, 2, 2);   // D follows the raw grid; the frame count does not
  if (t.cfg.shrink_log) { auto q = fr; std::sort(q.begin(), q.end()); V2LOG("shrink: frames kept 5 %% %.2f 50 %% %.2f 95 %% %.2f of %d%s\n", q[P / 20], q[P / 2], q[P * 19 / 20], t.K, t.hdr ? " (bracket)" : ""); }
  ShrinkCfg c; c.kl = t.cfg.shrink[0]; c.kc = t.cfg.shrink[1]; c.floor = t.cfg.shrink[3]; c.up = t.cfg.shrink[4]; c.floor2 = t.cfg.shrink[5];
  // 1x: no upsampling, its grain is already less than half of Lite's
  if (t.s == 1 && !t.cfg.shrink_set) { c.floor = 0.45f; c.floor2 = 0.8f; }
  c.kl *= prm.v2_gain[0]; c.kc *= prm.v2_gain[1]; c.floor = std::min(c.floor * prm.v2_gain[2], 1.0f); c.floor2 = std::min(c.floor2 * prm.v2_gain[2], 1.0f);
  c.lv = std::clamp(int(t.cfg.shrink[2]), 1, 3); c.nl = nl[t.s - 1]; c.nc = nc[t.s - 1];
  Shrink(out.data(), fr.data(), t.H, t.W, t.noise_a, t.noise_b, c);
  return true;
}
}  // namespace lkrv2

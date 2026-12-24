// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>
#include <cmath>

#include "../v2_log.h"

namespace lkrv2 {
// 2026-12-18: where the reference is clipped the solve has no data (clipped samples are censored). On a sky clipped in every channel
// (IMG_20260928_185731_891) low guesses developed as a ring of pink dots. A reference sample at the clip is a lower bound of its own colour:
// each channel is lifted to clip x the share of its same-colour reference samples in the 3 x 3 sensor px neighbourhood that clipped (soft at
// the clip's edge). Values above are kept.
bool ClipFloorNode::Run(TileState& t) {
  const lkrl::SolveParams& prm = *t.prm;
  std::vector<float>& out = *t.out;
  const int s2 = t.s, H = t.H, W = t.W;
  const size_t HWp = size_t(H) * W;
  float* zo = out.data();
  size_t lifted = 0;
  for (int Y = 0; Y < H; ++Y)
    for (int X = 0; X < W; ++X) {
      const int i = std::min(Y / s2, t.h - 1), j = std::min(X / s2, t.w - 1);
      float n[3] = {0, 0, 0}, c[3] = {0, 0, 0}, mn[3] = {1e30f, 1e30f, 1e30f};
      bool near = false;   // a clipped reference sample within 2 LR px
      for (int di = -2; di <= 2; ++di)
        for (int dj = -2; dj <= 2; ++dj) {
          const int ii = std::clamp(i + di, 0, t.h - 1), jj = std::clamp(j + dj, 0, t.w - 1);
          const int ch = BayerChannel(ii, jj);
          const float r = t.bayer[size_t(ii) * t.w + jj];
          near |= r >= t.clip_level;
          if (std::abs(di) > 1 || std::abs(dj) > 1) continue;
          n[ch] += 1.0f; c[ch] += r >= t.clip_level ? 1.0f : 0.0f; mn[ch] = std::min(mn[ch], r);
        }
      // Undershoot floor (2026-12-20, same burst): beside a clipped highlight the censored solve rang to ~0 (black
      // pixels desktop LK-R does not have); there no channel drops below its darkest same-colour reference sample
      // in the 3 x 3 LR neighbourhood (a noisy sample's minimum: a floor below the truth, so detail is not raised)
      if (near)
        for (int ch = 0; ch < 3; ++ch) {
          float& v = zo[ch * HWp + size_t(Y) * W + X];
          if (n[ch] > 0.0f && v < mn[ch]) { v = mn[ch]; ++lifted; }
        }
      // Hue cap (2026-12-20, user: green / black pixels and 2 x 2 blocks at small speculars, IMG_20260917_141353_404):
      // green clips first, so only green was lifted (to clip on the highlight's rim, clip x 1/4 on its dark neighbours)
      // while red / blue kept their solved values. A lifted channel now stops at the white-balanced level of the
      // channels with no clipped sample nearby (their solve is real data); all channels clipped (skies) = no cap.
      float neutral = -1.0f;
      for (int k = 0; k < 3; ++k)
        if (c[k] <= 0.0f) neutral = std::max(neutral, zo[k * HWp + size_t(Y) * W + X] * prm.wb[size_t(k)]);
      for (int ch = 0; ch < 3; ++ch) {
        if (c[ch] <= 0.0f) continue;
        float lb = t.clip_level * c[ch] / n[ch];
        if (neutral >= 0.0f) lb = std::min(lb, neutral / prm.wb[size_t(ch)]);
        float& v = zo[ch * HWp + size_t(Y) * W + X];
        if (v < lb) { v = lb; ++lifted; }
      }
    }
  if (t.cfg.clip_log) V2LOG("clip floor: lifted %zu values\n", lifted);
  return true;
}
}  // namespace lkrv2

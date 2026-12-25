// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Last check for impossible values in the merged picture, adapted from RawLUX R2.0 lux_sanity.h
// (github.com/koboltzz/RawLUX, commit e25fe9a, Apache-2.0), modified.
// A value is only impossible when the reference frame shows nothing at that place that could explain it: a lamp
// several stops above white and small negative noise values stay as they are.
#pragma once
#include <algorithm>
#include <cmath>

namespace lkrl {

constexpr int kRangePatch = 6;   // reference samples looked at: 6 x 6, starting on an even row and column (RGGB)

// Cheap test for every pixel; most pictures have none that needs the look at the reference.
inline bool RangeSuspect(const float* p, float clip) {
  const float lo = std::min({p[0], p[1], p[2]}), hi = std::max({p[0], p[1], p[2]});
  return !(std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) && lo >= -0.35f * clip && hi <= 1.65f * clip);
}

// ref = the patch, (cx, cy) = the pixel's place in it. Returns true when p was replaced by the reference's own colour.
inline bool RangeRepair(float* p, float clip, const float ref[kRangePatch * kRangePatch], int cx, int cy) {
  float peak = 0.0f, sum[3] = {}, weight[3] = {};
  for (int j = 0; j < kRangePatch; ++j)
    for (int i = 0; i < kRangePatch; ++i) {
      const float v = ref[j * kRangePatch + i];
      if (!std::isfinite(v)) continue;
      peak = std::max(peak, v);
      const int c = (j & 1) + (i & 1), dx = i - cx, dy = j - cy;
      const float w = 1.0f / float(1 + dx * dx + dy * dy);
      sum[c] += w * v; weight[c] += w;
    }
  const float most = std::max({std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});   // not finite: the test below fails
  if (std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) && 
      (peak >= 0.24f || most <= 6.0f * peak + 0.2f * clip)) return false;   // bright reference: a real highlight, however far above white
  for (int c = 0; c < 3; ++c) p[c] = weight[c] > 0.0f ? sum[c] / weight[c] : 0.0f;
  return true;
}

}  // namespace lkrl

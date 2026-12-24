// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "fine_pattern.h"

#include "../v2_fine.h"
#include "../v2_log.h"

namespace lkrv2 {
bool FinePattern::Run(TileState& t) {
  on = false;
  const float tolerance = t.opt.fine_tolerance * t.prm->v2_gain[5];
  if (!(tolerance > 0 && !t.demosaic.empty() && t.consistency)) return true;
  if (!map.ready()) map.Alloc(t.gpu, (size_t(t.h) * t.w + 1) * 4, true);
  double area = 0;
  on = FineMap(t.demosaic.data(), t.h, t.w, t.noise_a, t.noise_b, t.opt.fine_lo, t.opt.fine_hi, map.as<float>(), &area);
  map.as<float>()[size_t(t.h) * t.w] = tolerance;
  if (t.cfg.fine_log) V2LOG("fine pattern: %.0f px %s tile %d,%d\n", area, on ? "ON" : "off", lkrl::g_tile_gx, lkrl::g_tile_gy);
  return true;
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <cmath>

#include "lkrl_image.h"

namespace lkrv2 {
bool SafetyNode::Run(TileState& t) {
  if (t.cfg.nan_test) for (int q = 0; q < 40; ++q) (*t.out)[size_t(t.H / 2 + q) * t.W + size_t(t.W / 2)] = std::nanf("");
  lkrl::SolveSafety(t.out, t.filled.empty() ? t.bayer : t.filled.data(), t.h, t.w, t.s, t.prm->clip, t.prm->wb.data(), t.unfilled, t.lower, nullptr);
  return true;
}
}  // namespace lkrv2

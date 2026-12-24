// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include "../v2_topcut.h"

namespace lkrv2 {
bool TopCutNode::Run(TileState& t) {
  if (t.s == 2) TopCut(t.out->data(), t.H, t.W, 3); else TopCut1x(t.out->data(), t.H, t.W, 3);
  return true;
}
}  // namespace lkrv2

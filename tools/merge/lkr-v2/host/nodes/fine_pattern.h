// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Patterns as fine as the raw pixels (v2_fine.h): where the reference shows one, FrameCheck gives the frames a contrast tolerance.
#pragma once
#include "../v2_state.h"

namespace lkrv2 {
class FinePattern : public Node {
 public:
  FinePattern() : Node("fine_pattern") {}
  bool Run(TileState& t) override;
  bool on = false;     // this tile holds such a pattern
  GpuBuffer map;       // h x w strength + the tolerance
};
}  // namespace lkrv2

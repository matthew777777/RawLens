// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The steps on the host after the solve. Each works on TileState::out (planar R, G, B, output size) in place, in this order.
#pragma once
#include "../v2_state.h"

namespace lkrv2 {
// The raw pixels' checker, at 2x also the top of the spectrum, which no burst pins down (v2_topcut.h).
struct TopCutNode : Node {
  TopCutNode() : Node("top_cut") {}
  bool On(const TileState& t) const override { return t.cfg.top_cut && !t.paper; }
  bool Run(TileState& t) override;
};

// Noise removal by detail size, no network (v2_shrink.h). LKRV2_SHRINK = "k luma,k colour,sizes,luma grain kept (finest),next size up,luma
// grain kept (second)", 0 = off.
struct ShrinkNode : Node {
  ShrinkNode() : Node("shrink") {}
  bool On(const TileState& t) const override { return (t.cfg.shrink[0] > 0 || t.cfg.shrink[1] > 0) && !t.paper; }
  bool Run(TileState& t) override;
};

// Contrast restore (LKRV2_CR = "g,sigma,s0,q,kn"): luma unsharp mask, by the band's signal share; at 2x first lifts single black pixels.
struct ContrastNode : Node {
  ContrastNode() : Node("contrast") {}
  bool Run(TileState& t) override;
};

// Texture add-back from the data image (LKRV2_GRAIN). Not after the top cut: the grain is part of what was just cut, 20 % of the checker
// came back.
struct GrainNode : Node {
  GrainNode() : Node("grain") {}
  bool On(const TileState& t) const override { return t.keep_image; }
  bool Run(TileState& t) override;
};

// Lite's safety net: bad values and colours the reference excludes.
struct SafetyNode : Node {
  SafetyNode() : Node("safety") {}
  bool On(const TileState& t) const override { return !t.paper; }
  bool Run(TileState& t) override;
};

// Where the reference is clipped the image does not fall below the clip (ordinary bursts).
struct ClipFloorNode : Node {
  ClipFloorNode() : Node("clip_floor") {}
  bool On(const TileState& t) const override { return t.any_clip; }
  bool Run(TileState& t) override;
};

// No dark rings around bright specks.
struct RingFloorNode : Node {
  RingFloorNode() : Node("ring_floor") {}
  bool On(const TileState& t) const override { return t.cfg.ring_k > 0.0f && !t.paper; }
  void Floors(const TileState& t);   // from the reference alone: runs beside the solve
  bool Run(TileState& t) override;   // needs Floors
 private:
  std::vector<float> floors_;        // per sensor pixel and channel
};

// Kept fraction of every sample for Lite's few-frame fixes.
struct WeightsOutNode : Node {
  WeightsOutNode() : Node("weights_out") {}
  bool On(const TileState& t) const override { return t.weights_out != nullptr; }
  bool Run(TileState& t) override;
};

inline int BayerChannel(int i, int j) {
  const bool ei = (i & 1) == 0, ej = (j & 1) == 0;
  return (ei && ej) ? 0 : ((!ei && !ej) ? 2 : 1);
}
}  // namespace lkrv2

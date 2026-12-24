// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Output passes on the GPU after the solve: the two-pixel pattern filter (v2q_fin.comp, 2x) and Lite's line / saw-tooth passes with Lite's
// constants. LKRV2_FIN bits: 1 grid, 2 dashes along edges, 4 near-axis lines, 8 long straight edges, 16 luma-guided chroma. Uses `image` as
// scratch; `previous` holds the result PLANAR.
#pragma once
#include "../v2_state.h"

namespace lkrv2 {
class OutputPasses : public Node {
 public:
  explicit OutputPasses(TileState& t);
  void Begin(const TileState& t);   // per tile: order of the two-pixel notch
  bool On(const TileState& t) const override { return t.output_passes != 0 && !t.paper; }
  bool Run(TileState& t) override;

 private:
  Pass grid_, tensor_, blur_, long_edges_, dashes_, axis_lines_, chroma_;
  std::unique_ptr<Pass> grid_block_;   // 4 x 2 pixels per thread
  GpuBuffer tensor_a_, tensor_b_, pick_, moments_;
  int order_ = 1;
};
}  // namespace lkrv2

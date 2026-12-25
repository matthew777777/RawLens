// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Start image: the reference frame's own demosaic at output size (TileState::start), and the image planes filled with it. Learned demosaic on
// the GPU (v2q_hgf.comp / v2q_hgfq.comp; v2_hgf.h is the CPU reference), without its weights the classic one (v2_seed.cpp).
#pragma once
#include <memory>

#include "../v2_state.h"

namespace lkrv2 {
class StartImage : public Node {
 public:
  explicit StartImage(TileState& t, const std::string& model_base);
  bool Run(TileState& t) override;
  const float* view = nullptr;   // set before Run(): the reference as Bayer mosaic, h x w

 private:
  bool Learned(TileState& t, const float* mosaic, float* rgb);   // rgb 3 x h x w; false = device error. Own submission.
  const std::string& model_base_;
  Pass plain_, quad_, quad_block_;
  std::unique_ptr<Pass> quad_block_tex_;   // reads the feature planes as textures (a_tex_, b_tex_)
  GpuBuffer weights_, view_, input_, a_, b_, out_, a_tex_, b_tex_;
};
}  // namespace lkrv2

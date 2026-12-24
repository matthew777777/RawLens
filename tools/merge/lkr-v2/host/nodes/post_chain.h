// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The steps after the solve on the GPU (v2q_post.comp, 2026-12-24), recorded behind the solve so nothing waits for the host: top cut,
// shrink, contrast, texture add-back; then (Finishes) the clip and ringing floors and the tile finish (finish/). The host nodes (image_nodes.h) are the reference and take over for brackets, paper mode, unusual
// settings and logs. `previous`, the solve's output, stays as it is, so they can always start again from it.
#pragma once
#include "../v2_state.h"

namespace lkrv2 {
class PostChain : public Node {
 public:
  explicit PostChain(TileState& t);
  bool On(const TileState& t) const override;   // valid after Pipeline::Setup
  bool Finishes(const TileState& t) const;      // also the floors and the finish: `result` is the finished tile
  bool Run(TileState& t) override;              // records only
  // After the submit, for a finished tile: false = bad values or a colour far off, the host steps start again from `previous`
  bool Good(const TileState& t) const;
  GpuBuffer result;                             // planar R, G, B

 private:
  PostParams Settings(const TileState& t) const;
  bool Finish(TileState& t, const PostParams& p, const GpuBuffer& image, const GpuBuffer& spare);
  Pass low_pass_, notch_, split_, luma_, strengths_, colour1_, colour2_, colour3_, join_, contrast_, grain_;
  Pass kept_, demosaic_, floors_, lost1_, lost2_, lost3_, lost4_, lost5_, lost6_, lost7_;
  Pass notches_, donors_, highlights_;
  GpuBuffer a_, b_, luma2_, power_, coarse_, power2_, strength_, band_, band2_, finest_, change_, squares_;   // the last nine: 2 x 2 means
  GpuBuffer reference_, frames_, few_, model_, cov_, spread_, left_, rest_, donor_, check_;
};
}  // namespace lkrv2

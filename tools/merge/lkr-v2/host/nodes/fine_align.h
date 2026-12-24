// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Sub-pixel fit of every 8 px block against the reference-only start image (v2q_flk.comp: only blocks that misfit, kept by BIC). Blocks it
// moved become own-motion cells. Own submission, before the seed average, while `image` still holds the start image. Off at 1x on ordinary
// bursts (2026-12-22): 66 ms of 390 per tile on Mali-G615, real bursts the same ghosts (0.38 -> 0.37 %) and less error where things move
// (1.04 -> 0.42 %), s902 -0.1 dB.
#pragma once
#include "camera_model.h"

namespace lkrv2 {
class FineAlign : public Node {
 public:
  FineAlign(TileState& t, CameraModel& camera, MotionField& motion);
  bool On(const TileState& t) const override;
  bool Run(TileState& t) override;
  int moved = 0;   // blocks

 private:
  CameraModel& camera_;
  MotionField& motion_;
  Pass fit_;
  std::unique_ptr<Pass> fit_means_;   // CameraModel::MeanForm
  GpuBuffer offset_, misfit_;
};
}  // namespace lkrv2

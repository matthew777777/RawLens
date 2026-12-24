// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Motion step: one Gauss-Newton update of every frame's affine against the current image (v2q_jac.comp sums, 6 x 6 solve on the host). The
// weights have to be made again afterwards.
#pragma once
#include "camera_model.h"

namespace lkrv2 {
class MotionStep : public Node {
 public:
  MotionStep(TileState& t, CameraModel& camera, MotionField& motion);
  bool Run(TileState& t) override;

 private:
  CameraModel& camera_;
  MotionField& motion_;
  Pass sums_;
  std::unique_ptr<Pass> sums_means_;   // CameraModel::MeanForm
  const int groups_;       // workgroups per frame: each leaves 27 partial sums
  GpuBuffer partial_;
};
}  // namespace lkrv2

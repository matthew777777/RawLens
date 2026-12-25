// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Better start: the average of all frames where they agree with the reference's demosaic (Cauchy, k = 2), that demosaic where they do not
// reach. Own submission; TileState::mean = mean of the result. Keeps the reference's demosaic for the pull of ImageStep.
#pragma once
#include <memory>

#include "camera_model.h"

namespace lkrv2 {
class SeedAverage : public Node {
 public:
  SeedAverage(TileState& t, CameraModel& camera, MotionField& motion);
  bool On(const TileState& t) const override { return t.model.seed_average; }
  bool Run(TileState& t) override;
  GpuBuffer reference;            // the reference's demosaic
  bool has_reference = false;     // of this tile

 private:
  void Mean(TileState& t, const Pass& mean, lkrl::Buffer& in, lkrl::Buffer& out);
  CameraModel& camera_;
  MotionField& motion_;
  Pass weigh_, average_, mean_, mean_coverage_;
  std::unique_ptr<Pass> weigh_means_, weigh_block_;   // CameraModel::MeanForm
  GpuBuffer coverage_mean_, image_mean_;
};
}  // namespace lkrv2

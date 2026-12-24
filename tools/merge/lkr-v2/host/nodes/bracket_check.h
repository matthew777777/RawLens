// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Frame weights of exposure brackets (and of ordinary bursts with LKRV2_CONS=off): the older per-sample rejection. The per-sample Cauchy and the
// local-mean test of v2q_rbox.comp against the current image; where the reference self-check fails, the frames must agree with the
// reference-only image.
#pragma once
#include "camera_model.h"
#include "reference_check.h"

namespace lkrv2 {
class BracketCheck : public Node {
 public:
  BracketCheck(TileState& t, CameraModel& camera, ReferenceCheck& reference);
  bool Run(TileState& t) override;
  bool robust = true;   // set before Run(): false = noise weights only (paper mode; before the first motion step)

 private:
  CameraModel& camera_;
  ReferenceCheck& reference_;
  Pass data1_, data3_, rbox_, rboxq_;
};
}  // namespace lkrv2

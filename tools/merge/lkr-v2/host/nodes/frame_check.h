// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Frame weights of ordinary bursts: frame consistency (v2q_cons.comp). A frame is judged by its residual energy over 5 x 5 samples against
// the current solve, in rounds with a falling limit (LKRV2_CONS "c,boost,last,tau1,tau2,..."), and by the window mean against the solve and
// against the reference-only image (LKRV2_CONSM). Round 0 = all frames, then one limit per Run() (the last repeats); boost = the reference's
// weight while limits still fall, last after. Leaves weight, weighted_residual and coverage for the next image step.
#pragma once
#include "camera_model.h"
#include "fine_pattern.h"
#include "reference_check.h"

namespace lkrv2 {
class FrameCheck : public Node {
 public:
  FrameCheck(TileState& t, CameraModel& camera, const MotionField& motion, ReferenceCheck& reference, FinePattern& fine);
  void Begin(const TileState& t) { round_ = t.cfg.first_round > 0 ? t.cfg.first_round : 0; }
  bool Run(TileState& t) override;
  bool Done(const TileState& t) const { return round_ > int(t.cons.size()) - 3; }   // the last limit has been used
  bool restart_due = false;      // set by the last round, cleared by the image step that restarts

 private:
  CameraModel& camera_;
  const MotionField& motion_;
  ReferenceCheck& reference_;
  FinePattern& fine_;
  Pass data1_, data3_, datav3_, cons_, consq_;
  std::unique_ptr<Pass> slim_data_, slim_check_;   // the same without `predicted` and with the weights made in the check
  // datav3 and datav4 (slim) on images (CameraModel::Textured). Two passes: tiles with a fine pattern need `predicted`, which datav4t
  // leaves out, and one worker solves both kinds of tile.
  std::unique_ptr<Pass> datav3t_, datav4t_;
  int round_ = 0;
};
}  // namespace lkrv2

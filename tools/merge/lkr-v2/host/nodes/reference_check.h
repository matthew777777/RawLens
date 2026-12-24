// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Reference self-check (v2q_gate.comp): a merge without ghosts reproduces the reference frame's own samples; where it does not, the frames
// must agree with the reference-only image. Its image and results are read by FrameCheck, BracketCheck and ImageStep; not a step of its own.
#pragma once
#include <memory>

#include "camera_model.h"

namespace lkrv2 {
class ReferenceCheck {
 public:
  explicit ReferenceCheck(TileState& t);
  void Begin(TileState& t, const float* start, const float par[6]);   // per tile, before recording; par: kg, cg, gate lo, hi, cr, boost
  // The check of the current residual into `value`, then read at any place, dilated, into `spread` (both h x w)
  void Run(TileState& t, GpuBuffer& value, GpuBuffer& spread, int mode = 0);
  CheckParams Params(const TileState& t) const;
  // The last weight round alone, not latched: is the solve wrong now
  void RunLast(TileState& t);

  GpuBuffer image;               // reference-only start image
  GpuBuffer residual;            // residual against it at the current motion
  int residual_version = -1;     // MotionField::version it was made with
  GpuBuffer value, spread;       // largest value of this tile's solve so far + the six parameters behind it; its smoothstep(lo, hi)
  GpuBuffer last_value, last_spread;
  Pass gate;                     // v2q_gate.comp: the check (mode 0) or kModeDilate

 private:
  Pass gate_quad_;
  std::unique_ptr<Pass> gate_slim_;   // plain Bayer, prediction = raw + residual (TileState::slim)               // v2q_gateq.comp: the same check per 2 x 2 samples
};
}  // namespace lkrv2

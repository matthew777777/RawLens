// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include "../v2_laps.h"

namespace lkrv2 {
// The tile finishing Lite's adapter ran on a v2 tile: z (v2's fit, s h x s w planar RGB) is adjusted in place, *x_out = the finished tile.
// wt: the per-frame weights the pipeline produced (may be empty).
bool FinishTile(const lkrl::TileSolveArgs& a, std::vector<float>& z, std::vector<float>& wt, std::vector<float>* x_out) {
  fin::FinishState f{a, &z, &wt, x_out, a.prm->s * a.h, a.prm->s * a.w, {}, {}};
  SubLaps lap;
  fin::FewFrames(f);
  lap("finish/few_frames");
  fin::ColourCheck(f);
  lap("finish/colour_check");
  fin::LostChroma(f);
  lap("finish/lost_chroma");
  fin::Look(f);
  lap("finish/look");
  fin::Dering(f);
  lap("finish/dering");
  fin::BracketEdges(f);
  lap("finish/bracket_edges");
  return true;
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Dumps and logs of one tile; none of them changes the result. All off unless their switch is set (v2_config.h).
#pragma once
#include "nodes/camera_model.h"
#include "nodes/reference_check.h"

namespace lkrv2 {
void LogMotion(const TileState& t);                                    // LKRV2_DUMPF, LKRV2_DUMPP
// Real-tile dump for statistics and v2_tile (LKRV2_DUMP_DIR -> SolveParams::dump_prefix): the solve's inputs after the seed and its output.
// Lite's adapter adds the held-out frame under the same prefix.
void DumpInputs(TileState& t, const MotionField& motion);
void DumpOutput(const TileState& t, const MotionField& motion);
void DumpTile(const TileState& t, int moved);                          // LKRV2_DUMPT "x,y,file": the tile holding grid point (x, y)
void LogReferenceCheck(const TileState& t, const ReferenceCheck& c);   // LKRV2_GATE_LOG
void LogResidual(const TileState& t);                                  // LKRV2_RES_LOG: squared residual over the predicted noise, all frames
// LKRV2_ADJ_TEST: coverage on the GPU against an exact scatter of the same weights on the CPU. Submits and begins again.
bool AdjointTest(TileState& t, const MotionField& motion);
}  // namespace lkrv2

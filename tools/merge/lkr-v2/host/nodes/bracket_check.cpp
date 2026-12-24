// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "bracket_check.h"

#include "../v2_log.h"

namespace lkrv2 {
BracketCheck::BracketCheck(TileState& t, CameraModel& camera, ReferenceCheck& reference)
    : Node("bracket_check"), camera_(camera), reference_(reference), data1_(t, name, "data1", 9), data3_(t, name, "data3", 9), rbox_(t, name, "rbox", 10),
      rboxq_(t, name, "rboxq", 9) {}

bool BracketCheck::Run(TileState& t) {
  t.slim = false;
  constexpr int kModeAnchor = 2048;
  constexpr int kModeReferenceAll = 2097152 | 15 << 22;   // v2q_rboxq: reference test on every frame, aliasing-aware
  const Config& cfg = t.cfg;
  const bool rob = robust && !t.paper, box = rob && cfg.box, anchor = box && t.anchor;
  auto q = t.Params<DataParams>();
  q.mode |= t.model.censor && !t.paper ? kModeCensor : 0;
  q.level = t.WeightLevel(); q.robust_k = rob && cfg.robust ? t.model.robust_k : 0.0f; q.noise_a = t.noise_a; q.noise_b = t.noise_b;
  if (box && t.skip_clipped) { q.mode |= kModeNoClip; q.k0 = t.k0; }
  if (box && cfg.sample_k > 0) q.robust_k = 0.0f;   // the per-sample Cauchy runs in v2q_rbox with its contrast tolerance instead
  if (box) q.mode |= kModeRes;
  CheckParams r = reference_.Params(t);
  r.sample_k_milli = int(cfg.sample_k * 1000 + 0.5f); r.sample_c_milli = int(cfg.sample_c * 1000 + 0.5f);
  if (cfg.rejection_log) V2LOG("rejection: robust %d box %d self-check %d\n", rob, box, anchor);
  if (anchor && cfg.sample_k > 0 && !t.hdr && t.w % 4 == 0 && t.h % 2 == 0) {
    // same exposures: both residuals from one warp, then the rejection per quad, which also leaves the next image step's residual
    camera_.PerSample(data3_, {&t.cells, &t.gain, &t.image, &t.raw, &t.weight, &reference_.image, &reference_.residual, &t.predicted, &t.residual}, q);
    reference_.Run(t, reference_.value, reference_.spread);
    r.mode |= kModeReferenceAll;
    rboxq_({&t.cells, &t.gain, &t.residual, &t.predicted, &t.weight, &t.weighted_residual, &reference_.residual, &reference_.value, &reference_.spread}, r,
           (t.w / 2 + 7) / 8, (t.h / 2 + 7) / 8, t.K);
    camera_.residual_ready = true;
    camera_.Coverage();
    return true;
  }
  if (anchor) {   // residual against the reference image at the current motion
    DataParams q2 = q; q2.mode |= kModeRes; q2.robust_k = 0;
    camera_.PerSample(data1_, {&t.cells, &t.gain, &reference_.image, &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2, &t.predicted, &reference_.residual}, q2);
  }
  camera_.PerSample(data1_, {&t.cells, &t.gain, &t.image, &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2, &t.predicted, &t.residual}, q);
  camera_.residual_ready = !box;
  if (box) {
    if (anchor) {
      r.mode |= kModeAnchor;
      reference_.gate({&t.cells, &t.gain, &t.residual, &t.predicted, &reference_.value, &reference_.spread}, r, Groups(t.w, 16), Groups(t.h, 16));
    }
    rbox_({&t.cells, &t.gain, &t.residual, &t.predicted, &t.weight, &t.weight_g2, anchor ? &reference_.residual : &t.residual,
           anchor ? &reference_.value : &t.predicted, &t.predicted, &t.predicted}, r, Groups(t.w, 16), Groups(t.h, 16), t.K);
  }
  camera_.Coverage();
  return true;
}
}  // namespace lkrv2

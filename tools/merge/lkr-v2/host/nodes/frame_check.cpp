// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "frame_check.h"

#include <algorithm>

namespace lkrv2 {
FrameCheck::FrameCheck(TileState& t, CameraModel& camera, const MotionField& motion, ReferenceCheck& reference, FinePattern& fine)
    : Node("frame_check"), camera_(camera), motion_(motion), reference_(reference), fine_(fine), data1_(t, name, "data1", 9), data3_(t, name, "data3", 9),
      datav3_(t, name, "datav3", 9), cons_(t, name, "cons", 10, sizeof(FrameCheckParams)), consq_(t, name, "consq", 9, sizeof(FrameCheckParams)) {}

bool FrameCheck::Run(TileState& t) {
  constexpr int kModeKeepReference = 8388608, kModeFine = 268435456;
  auto q = t.Params<DataParams>();
  q.mode |= (t.model.censor ? kModeCensor : 0) | kModeRes;
  q.level = t.WeightLevel(); q.robust_k = 0; q.noise_a = t.noise_a; q.noise_b = t.noise_b; q.k0 = t.k0;
  const bool mean_test = t.mean_limit > 0 && t.anchor;   // round 0 keeps every frame: nothing to test
  const bool fine = mean_test && fine_.on;
  const bool quads = !fine && t.gpu.cfaShift() == 0 && t.w % 4 == 0 && t.h % 2 == 0;   // production form per quad (v2q_consq.comp)
  t.slim = mean_test && quads && t.half && t.w % 4 == 0 && t.h % 2 == 0;
  if (mean_test) {
    if (reference_.residual_version == motion_.version) q.mode |= kModeKeepReference;   // the reference's half only changes with the motion
    const std::initializer_list<const lkrl::Buffer*> b = {&t.cells, &t.gain, &t.image, &t.raw, &t.weight, &reference_.image, &reference_.residual,
                                                          &t.predicted, &t.residual};
    if (t.slim) {
      if (!slim_data_) {
        slim_data_ = std::make_unique<Pass>(t, name, "datav4", 9);
        slim_check_ = std::make_unique<Pass>(t, name, "conss", 9, sizeof(FrameCheckParams));
      }
      if (camera_.Textured()) {
        if (!datav4t_) datav4t_ = std::make_unique<Pass>(t, name, "datav4t", 9, 48, 0, 1u << 2 | 1u << 5);
        camera_.PerSampleBlock(*datav4t_, {&t.cells, &t.gain, &camera_.ImageTex(t.image), &t.raw, &t.weight, &camera_.ReferenceTex(reference_.image), &reference_.residual, &t.predicted, &t.residual}, q);
      } else camera_.PerSampleBlock(*slim_data_, b, q);
    } else if (camera_.Textured()) {
      if (!datav3t_) datav3t_ = std::make_unique<Pass>(t, name, "datav3t", 9, 48, 0, 1u << 2 | 1u << 5);
      camera_.PerSampleBlock(*datav3t_, {&t.cells, &t.gain, &camera_.ImageTex(t.image), &t.raw, &t.weight, &camera_.ReferenceTex(reference_.image), &reference_.residual, &t.predicted, &t.residual}, q);
    } else if (camera_.BlockForm()) camera_.PerSampleBlock(datav3_, b, q);
    else camera_.PerSample(data3_, b, q);
    reference_.residual_version = motion_.version;
    reference_.Run(t, reference_.value, reference_.spread);   // where can the solve not reproduce the reference's own samples
  } else {
    camera_.PerSample(data1_, {&t.cells, &t.gain, &t.image, &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2, &t.predicted, &t.residual}, q);
  }
  const int nt = int(t.cons.size()) - 3, i = std::min(round_, nt);
  // The restart (ImageStep, LKRV2_REFPULL) asks whether the solve is wrong NOW. The latched check also remembers the first rounds, when
  // the image was blurry and the motion rough: it restarted fine detail that every frame agreed on by then from one Bayer frame
  // (2026-12-22, 184641 plate: unreadable, colour spots 6.1 against Lite's 3.0; 3.9 without a restart).
  if (mean_test && t.pull > 0 && round_ == nt) reference_.RunLast(t);
  auto c = t.Params<FrameCheckParams>();

  // The first round keeps every frame that is not grossly different: the first limit, without the mean test. With no test at all (until
  // 2026-12-25) a light that flashed in some frames went into the image, and the over-relaxed step after its frames were thrown out took it
  // out 1.5 times: a dark green ring (033221). 1x only: at 2x the ghost is weak, and the plain steps this needs (v2q_cdv.comp) cost
  // sharpness there (plate 0.91 -> 0.84 of Lite).
  c.tau = i > 0 ? t.cons[size_t(2 + i)] : t.s == 1 && t.cfg.check_first && nt > 0 ? t.cons[3] : 0.0f; c.noise_a = t.noise_a; c.noise_b = t.noise_b; c.k0 = t.k0; c.contrast2 = t.cons[0] * t.cons[0];
  c.boost_milli = int(1000 * (round_ >= nt ? t.cons[2] : t.cons[1] > 0 ? t.cons[1] : std::max(1.0f, 0.5f * float(t.K))) + 0.5f);
  // the mean test tightens with the energy limit: strict against the still blurry first solves it threw out every good frame of fine
  // static detail, and the solve then stayed at the reference alone
  const float ease = i > 0 ? t.cons[size_t(2 + i)] / t.cons.back() : 1.0f;
  c.mean_limit_milli = mean_test && i > 0 ? int(1000 * t.mean_limit * ease + 0.5f) : 0;
  c.contrast_milli = int(1000 * std::min(t.opt.mean_cr * ease, 30.0f) + 0.5f) | int(1000 * std::min(std::max(t.opt.mean_wide, t.opt.mean_cr * ease), 30.0f) + 0.5f) << 16;
  c.mode |= t.model.censor ? kModeCensor : 0; c.level = t.WeightLevel();   // slim form
  if (fine) c.mode |= kModeFine;   // plain form only: few tiles hold such a pattern
  const lkrl::Buffer *rr = mean_test ? &reference_.residual : &t.residual, *spread = mean_test ? &reference_.spread : &t.residual;
  const int gx = (t.w / 2 + 7) / 8, gy = (t.h / 2 + 7) / 8;
  if (t.slim)
    (*slim_check_)({&t.cells, &t.gain, &t.residual, &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2, rr, spread}, c, gx, gy, t.K);
  else if (quads)
    consq_({&t.cells, &t.gain, &t.residual, &t.predicted, &t.weight, &t.weighted_residual, &t.weight_g2, rr, spread}, c, gx, gy, t.K);
  else
    cons_({&t.cells, &t.gain, &t.residual, &t.predicted, &t.weight, &t.weighted_residual, &t.weight_g2, rr, spread, fine ? &fine_.map : &t.residual}, c, gx, gy, t.K);
  if (round_ == nt) restart_due = true;
  ++round_;
  camera_.residual_ready = true;
  camera_.Coverage();
  return true;
}
}  // namespace lkrv2

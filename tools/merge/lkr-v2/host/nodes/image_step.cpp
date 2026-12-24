// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_step.h"

#include <algorithm>
#include <cstring>

namespace lkrv2 {
ImageStep::ImageStep(TileState& t, CameraModel& camera, ReferenceCheck& reference, FrameCheck& check, SeedAverage& seed)
    : Node("image_step"), camera_(camera), reference_(reference), check_(check), seed_(seed), plain_(t, name, "gatherz", 6), spread_(t, name, "cdv", 8),
      unalias_(t, name, "unalias", 7) {}

void ImageStep::Spread(TileState& t, const SpreadParams& u, const lkrl::Buffer& x, const lkrl::Buffer& full, const lkrl::Buffer& off) {
  const int gx = (t.W / 2 + 7) / 8, gy = (t.H / 2 + 7) / 8;
  const GpuBuffer& gathered = camera_.Gathered();
  if (t.s == 1) {   // two steps per tile, each along another image: nothing to keep
    spread_({&t.cells, &t.gain, &gathered, &t.image, &x, &t.coverage, &full, &off}, u, gx, gy);
    return;
  }
  if (!spread_stats_) {
    spread_statistics_ = std::make_unique<Pass>(t, name, "cdst", 5);
    spread_stats_ = std::make_unique<Pass>(t, name, "cdvs", 10);
    statistics_.Alloc(t.gpu, size_t(t.H / 2) * (t.W / 2) * 4 * (t.half ? 8 : 16));
    luma_.Alloc(t.gpu, size_t(t.H / 2) * (t.W / 2) * 16);
  }
  if (statistics_of_ != &x) (*spread_statistics_)({&t.cells, &t.gain, &x, &statistics_, &luma_}, u, gx, gy);
  statistics_of_ = &x;
  (*spread_stats_)({&t.cells, &t.gain, &gathered, &t.image, &x, &t.coverage, &full, &off, &statistics_, &luma_}, u, gx, gy);
}

bool ImageStep::Run(TileState& t) {
  const bool have = camera_.residual_ready && camera_.gathered_ready;
  if (!camera_.residual_ready) camera_.Residual(t.image, t.weight);
  camera_.residual_ready = camera_.gathered_ready = camera_.image_fresh = false;
  const int gx = (t.W / 2 + 7) / 8, gy = (t.H / 2 + 7) / 8;
  if (!t.spread) {
    auto u = t.Params<GatherParams>();
    u.eta = eta; u.mu = mu;
    plain_({&t.cells, &t.gain, &t.weighted_residual, &t.image, &t.previous, &t.coverage}, u, gx, gy);
    return true;
  }
  GpuBuffer& gathered = camera_.Gathered();
  if (!have) camera_.Transpose(t.weighted_residual, gathered);
  const float level = t.WeightLevel();
  auto u = t.Params<SpreadParams>();
  u.eta = eta; u.mu_or_pull = mu; u.edge = t.opt.spread_edge; u.spread_frames = t.opt.spread_frames; u.mode = t.opt.spread_green;
  std::memcpy(&u.noise_a_bits, &t.noise_a, 4); std::memcpy(&u.noise_b_bits, &t.noise_b, 4); std::memcpy(&u.level_bits, &level, 4);
  // only after the last weights: earlier the pull towards the (aliased) reference image was taken as evidence against good frames
  const bool pull = t.pull > 0 && seed_.has_reference && (!t.consistency || check_.Done(t));
  if (!pull) {
    Spread(t, u, t.previous, t.coverage, t.coverage);
    return true;
  }
  u.mode |= 4 << 8 | int(10 * t.opt.pull_frames + 0.5f) << 16;
  lkrl::Buffer& full = camera_.FullCoverage();
  if (check_.restart_due && t.cfg.unalias_frames > 1 && t.s == 2) {
    if (!scratch_.ready()) scratch_.Alloc(t.gpu, t.ImageBytes());
    auto q = t.Params<RestartParams>();
    q.frames_end = t.cfg.unalias_frames; q.noise_a = t.noise_a; q.noise_b = t.noise_b; q.parts = t.cfg.unalias_parts; q.level = level;
    unalias_({&t.cells, &t.gain, &t.image, &seed_.reference, &t.coverage, &full, &scratch_}, q, gx, gy);
    t.gpu.copy(scratch_, t.image, t.ImageBytes());
  }
  u.mu_or_pull = -t.pull / float(t.K) - (check_.restart_due ? 1e4f : 0.0f);
  check_.restart_due = false;
  const bool checked = reference_.last_spread.ready() || reference_.spread.ready();
  if (!checked && !everywhere_.ready()) {
    everywhere_.Alloc(t.gpu, size_t(t.h) * t.w * 4);
    std::fill_n(everywhere_.as<float>(), size_t(t.h) * t.w, 1.0f);
  }
  const lkrl::Buffer& off = reference_.last_spread.ready() ? reference_.last_spread : checked ? reference_.spread : everywhere_;   // where the solve is off the reference
  Spread(t, u, seed_.reference, full, off);
  return true;
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "seed_average.h"

#include <algorithm>

namespace lkrv2 {
SeedAverage::SeedAverage(TileState& t, CameraModel& camera, MotionField& motion)
    : Node("seed_average"), camera_(camera), motion_(motion), weigh_(t, name, "data2", 7), average_(t, name, "seedavg", 6), mean_(t, name, "mean", 4), mean_coverage_(t, name, "meand", 4) {
  const size_t n = 4 + 3 * size_t((t.W + 31) / 32) * ((t.H + 31) / 32);
  coverage_mean_.Alloc(t.gpu, n * 4);
  image_mean_.Alloc(t.gpu, n * 4, true);
}

void SeedAverage::Mean(TileState& t, const Pass& mean, lkrl::Buffer& in, lkrl::Buffer& out) {   // block sums, then their mean
  auto q = t.Params<MeanParams>();
  q.blocks_x = (t.W + 31) / 32; q.blocks_y = (t.H + 31) / 32; q.mode = 0;
  mean({&t.cells, &t.gain, &in, &out}, q, q.blocks_x, q.blocks_y, 3);
  q.mode = 1;
  mean({&t.cells, &t.gain, &in, &out}, q, 1);
}

bool SeedAverage::Run(TileState& t) {
  if (t.pull > 0) {   // image still holds the reference's demosaic
    if (!reference.ready()) reference.Alloc(t.gpu, t.ImageBytes());
    t.gpu.copy(t.image, reference, t.ImageBytes());
    has_reference = true;
  }
  motion_.Build();
  auto q = t.Params<DataParams>();
  q.robust_k = 2.0f; q.noise_a = t.noise_a; q.noise_b = t.noise_b;
  const bool means = camera_.MeanForm() && camera_.Textured();
  if (means && !weigh_means_) weigh_means_ = std::make_unique<Pass>(t, name, "data2t", 7, 48, 0, 1u << 2);
  if (t.half && camera_.BlockForm() && t.cfg.plane_textures && camera_.Textured()) {   // 1x: 4 x 2 samples per thread
    if (!weigh_block_) weigh_block_ = std::make_unique<Pass>(t, name, "datav2t", 7, 48, 0, 1u << 2);
    camera_.PerSampleBlock(*weigh_block_, {&t.cells, &t.gain, &camera_.StartTex(t), &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2}, q);
  } else camera_.PerSample(means ? *weigh_means_ : weigh_, {&t.cells, &t.gain, means ? &camera_.StartTex(t) : &t.image, &t.raw, &t.weight, &t.weighted_residual, &t.weight_g2}, q);
  camera_.Transpose(t.weighted_residual, t.previous, t.weight_g2, t.coverage);
  Mean(t, mean_coverage_, t.coverage, coverage_mean_);
  auto u = t.Params<SeedAvgParams>();
  u.fill = 0.25f;
  average_({&t.cells, &t.gain, &t.previous, &t.coverage, &t.image, &coverage_mean_}, u, (t.W / 2 + 15) / 16, (t.H / 2 + 15) / 16);
  camera_.image_fresh = false;
  Mean(t, mean_, t.image, image_mean_);
  if (!t.gpu.submit()) return false;
  t.mean = std::max(image_mean_.as<float>()[3], 1e-4f);
  t.gpu.begin();
  return true;
}
}  // namespace lkrv2

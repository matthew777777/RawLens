// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "motion_step.h"

#include <cmath>

namespace lkrv2 {
MotionStep::MotionStep(TileState& t, CameraModel& camera, MotionField& motion)
    : Node("motion_step"), camera_(camera), motion_(motion), sums_(t, name, "jac", 6), groups_(((t.w + 15) / 16) * ((t.h + 16 * 32 - 1) / (16 * 32))) {
  partial_.Alloc(t.gpu, size_t(t.K) * groups_ * 27 * 4, true);
}

bool MotionStep::Run(TileState& t) {
  camera_.residual_ready = false;
  auto j = t.Params<JacParams>();
  j.groups = groups_;
  const bool means = camera_.MeanForm() && camera_.Textured();
  if (means && !sums_means_) sums_means_ = std::make_unique<Pass>(t, name, "jact", 6, 48, 0, 1u << 2);
  (means ? *sums_means_ : sums_)({&t.cells, &t.gain, means ? &camera_.ImageTex(t.image) : &t.image, &t.raw, &t.weight, &partial_}, j, (t.w + 15) / 16, (t.h + 511) / 512, t.K);
  if (!t.gpu.submit()) return false;
  float* p = motion_.affine.as<float>();
  for (int k = 0; k < t.K; ++k) {
    double s27[27] = {0};
    for (int wg = 0; wg < groups_; ++wg) for (int i = 0; i < 27; ++i) s27[i] += partial_.as<float>()[(size_t(k) * groups_ + wg) * 27 + i];
    if (k == t.k0) continue;
    double A[6][7];
    int mm = 0;
    for (int r = 0; r < 6; ++r) for (int c = r; c < 6; ++c) { A[r][c] = A[c][r] = s27[mm++]; }
    for (int r = 0; r < 6; ++r) { A[r][r] += 1e-6; A[r][6] = s27[21 + r]; }
    bool singular = false;
    for (int c = 0; c < 6; ++c) {   // Gauss-Jordan, partial pivot
      int pv = c; for (int r = c + 1; r < 6; ++r) if (std::abs(A[r][c]) > std::abs(A[pv][c])) pv = r;
      for (int cc = 0; cc < 7; ++cc) std::swap(A[c][cc], A[pv][cc]);
      if (std::abs(A[c][c]) < 1e-30) { singular = true; break; }
      for (int r = 0; r < 6; ++r) if (r != c) { double f = A[r][c] / A[c][c]; for (int cc = c; cc < 7; ++cc) A[r][cc] -= f * A[c][cc]; }
    }
    if (singular) continue;
    for (int r = 0; r < 6; ++r) p[k * 6 + r] -= float(A[r][6] / A[r][r]);
  }
  motion_.Build();
  t.gpu.begin();
  return true;
}
}  // namespace lkrv2

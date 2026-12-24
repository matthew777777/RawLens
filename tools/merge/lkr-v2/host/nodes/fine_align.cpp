// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "fine_align.h"

#include "../v2_log.h"

namespace lkrv2 {
FineAlign::FineAlign(TileState& t, CameraModel& camera, MotionField& motion)
    : Node("fine_align"), camera_(camera), motion_(motion), fit_(t, name, "flk", 6) {}

bool FineAlign::On(const TileState& t) const {
  return t.opt.fine_align && (t.s == 2 || t.hdr || t.cfg.fine_align_set || !t.consistency) && !t.paper && (!t.hdr || (t.cfg.bracket_parts & 4));
}

bool FineAlign::Run(TileState& t) {
  constexpr int kModeMisfit = 4;
  const int nx = (t.w + 7) / 8, ny = (t.h + 7) / 8;
  const size_t nb = size_t(nx) * ny;
  if (!offset_.ready()) { offset_.Alloc(t.gpu, size_t(t.K) * nb * 8, true); misfit_.Alloc(t.gpu, size_t(t.K) * nb * 4, true); }
  motion_.Build();
  auto p = t.Params<FineAlignParams>();
  p.clip = t.hdr ? 1.0f : t.prm->clip; p.noise_scale = 2.0f; p.noise_a = t.noise_a; p.noise_b = t.noise_b; p.k0 = t.k0;
  const bool means = camera_.MeanForm() && camera_.Textured();
  if (means && !fit_means_) fit_means_ = std::make_unique<Pass>(t, name, "flkt", 6, 48, 0, 1u << 2);
  const Pass& fit = means ? *fit_means_ : fit_;
  const lkrl::Buffer& image = means ? camera_.StartTex(t) : t.image;
  p.mode |= kModeMisfit;
  fit({&t.cells, &t.gain, &image, &t.raw, &offset_, &misfit_}, p, (nx + 15) / 16, t.K, (ny + 3) / 4);
  p.mode &= ~kModeMisfit;
  fit({&t.cells, &t.gain, &image, &t.raw, &offset_, &misfit_}, p, (nx + 15) / 16, t.K, (ny + 3) / 4);
  if (!t.gpu.submit()) return false;
  std::vector<float>& fine = motion_.fine;
  if (fine.empty()) fine.assign(size_t(t.K) * nb * 2, 1e9f);
  const float *o = offset_.as<float>(), *c = t.cells.as<float>(), *a = motion_.affine.as<float>();
  moved = 0;
  for (int k = 0; k < t.K; ++k, a += 6)
    for (int by = 0; by < ny; ++by)
      for (int bx = 0; bx < nx; ++bx) {
        const size_t i = (size_t(k) * ny + by) * nx + bx;
        if (o[2 * i] == 0 && o[2 * i + 1] == 0) continue;
        const double ux = bx * 8 + 4, uy = by * 8 + 4;
        fine[2 * i] = float(c[8 * i] - (a[0] * ux + a[1] * uy + a[2])) + o[2 * i];
        fine[2 * i + 1] = float(c[8 * i + 1] - (a[3] * ux + a[4] * uy + a[5])) + o[2 * i + 1];
        ++moved;
      }
  motion_.Build();
  if (t.cfg.align_log) V2LOG("finelk: %d of %d blocks moved\n", moved, t.K * nx * ny);
  t.gpu.begin();
  return true;
}
}  // namespace lkrv2

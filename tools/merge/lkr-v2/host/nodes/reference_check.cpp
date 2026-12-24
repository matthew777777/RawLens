// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "reference_check.h"

#include <algorithm>
#include <cstring>

namespace lkrv2 {
ReferenceCheck::ReferenceCheck(TileState& t) : gate(t, "reference_check", "gate", 6), gate_quad_(t, "reference_check", "gateq", 5) {}

void ReferenceCheck::Begin(TileState& t, const float* start, const float par[6]) {
  residual_version = -1;
  const size_t n = size_t(t.h) * t.w;
  if (!image.ready()) image.Alloc(t.gpu, t.ImageBytes(), true);
  if (!value.ready()) { value.Alloc(t.gpu, (n + 8) * 4, true); spread.Alloc(t.gpu, n * 4); residual.Alloc(t.gpu, t.SampleBytes(), true); }
  t.WriteImage(image, start);
  float* p = value.as<float>();
  std::fill(p, p + n, 0.0f);
  std::copy(par, par + 6, p + n);
}

CheckParams ReferenceCheck::Params(const TileState& t) const {
  auto r = t.Params<CheckParams>();
  r.box_k = t.cfg.box_k; r.box_c = t.cfg.box_c; r.noise_a = t.noise_a; r.noise_b = t.noise_b; r.k0 = t.k0;
  return r;
}

void ReferenceCheck::Run(TileState& t, GpuBuffer& val, GpuBuffer& spr, int mode) {
  CheckParams r = Params(t);
  r.mode |= mode;
  if (t.slim && !gate_slim_) gate_slim_ = std::make_unique<Pass>(t, "reference_check", "gates", 5);
  (t.slim ? *gate_slim_ : gate_quad_)({&t.cells, &t.gain, &t.residual, t.slim ? &t.raw : &t.predicted, &val}, r, (t.w / 2 + 7) / 8, (t.h / 2 + 7) / 8);
  r.mode |= kModeDilate;
  gate({&t.cells, &t.gain, &t.residual, &t.predicted, &val, &spr}, r, Groups(t.w, 16), Groups(t.h, 16));
}

void ReferenceCheck::RunLast(TileState& t) {
  constexpr int kModeFresh = 262144;
  const size_t n = size_t(t.h) * t.w;
  if (!last_value.ready()) { last_value.Alloc(t.gpu, (n + 8) * 4, true); last_spread.Alloc(t.gpu, n * 4); }
  float* p = last_value.as<float>() + n;
  std::memcpy(p, value.as<float>() + n, 8 * 4);
  p[2] *= t.cfg.restart_limit; p[3] *= t.cfg.restart_limit;
  Run(t, last_value, last_spread, kModeFresh);
}
}  // namespace lkrv2

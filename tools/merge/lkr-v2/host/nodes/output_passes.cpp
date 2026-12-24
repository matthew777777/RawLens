// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "output_passes.h"

#include <algorithm>
#include <cmath>

#include "../v2_log.h"

namespace lkrv2 {
namespace {
struct LiteParams {   // push constants of Lite's shaders (lite_common.glsl)
  int h, w, s, K;
  int H, W, LB, mode;
  float a, b, clip, robk;
  float tau, rpow, scale, dscale;
};
}  // namespace

OutputPasses::OutputPasses(TileState& t)
    : Node("output_passes"), grid_(t, name, "fin", 5), tensor_(t, name, "le_tensor", 2, sizeof(LiteParams)), blur_(t, name, "le_blur", 2, sizeof(LiteParams)),
      long_edges_(t, name, "le_apply", 3, sizeof(LiteParams)), dashes_(t, name, "dln_apply", 3, sizeof(LiteParams)),
      axis_lines_(t, name, "axn_apply", 3, sizeof(LiteParams)), chroma_(t, name, "gcf_apply", 3, sizeof(LiteParams)) {}

// Notch order by the tile's texture against its measured noise (2026-12-20): the order-8 filter cut the 2.5-3.5 px detail 2x adds (v2
// softer than Lite on asphalt / twigs, IMG_20260919_184641_979); order 32 keeps it but on flat or noisy tiles lets the solve's fine
// grid / noise through (synthetic 'weak' -0.57 dB, night false detail +7 %). T = variance of the reference's green (2 x 2 quad mean)
// minus its 3 x 3 quad mean, over the noise variance of that difference (a m + b per sample, measured): T >= 4 -> order 32, T <= 2 ->
// order 8, else 16.
void OutputPasses::Begin(const TileState& t) {
  order_ = t.cfg.grid_order;
  if (order_) return;
  const float* rf = t.bayer;
  const int qh = t.h / 2, qw = t.w / 2;
  std::vector<float> g(size_t(qh) * qw);
  for (int i = 0; i < qh; ++i) for (int j = 0; j < qw; ++j)
    g[size_t(i) * qw + j] = 0.5f * (rf[size_t(2 * i) * t.w + 2 * j + 1] + rf[size_t(2 * i + 1) * t.w + 2 * j]);
  double sv = 0, sm = 0; size_t cnt = 0;
  for (int i = 1; i + 1 < qh; ++i) for (int j = 1; j + 1 < qw; ++j) {
    float mloc = 0; for (int di = -1; di <= 1; ++di) for (int dj = -1; dj <= 1; ++dj) mloc += g[size_t(i + di) * qw + j + dj];
    const float c = g[size_t(i) * qw + j], d = c - mloc / 9.0f;
    sv += double(d) * d; sm += c; ++cnt;
  }
  const double m = cnt ? sm / double(cnt) : 0.0;
  const double nv = std::max(double(t.noise_a) * std::max(m, 0.0) + double(t.noise_b), 1e-20) * 0.5 * (1.0 + 1.0 / 9.0);   // var(c - mean3x3), white noise
  const double T = cnt ? sv / double(cnt) / nv : 0.0;
  order_ = T >= 4.0 ? 32 : T <= 2.0 ? 1 : 16;
  if (t.cfg.grid_log) V2LOG("p2n: tile texture/noise %.1f -> %d\n", T, order_);
}

bool OutputPasses::Run(TileState& t) {
  const int gx = (t.W + 15) / 16, gy = (t.H + 15) / 16, on = t.output_passes;
  GpuBuffer &x = t.previous, &z = t.image;
  auto f = t.Params<GridFilterParams>();
  f.order = t.s == 2 && (on & 1) ? order_ : 0;
  if (t.W % 4 == 0 && (f.order == 1 || f.order % 2 == 0)) {
    if (!grid_block_) grid_block_ = std::make_unique<Pass>(t, name, "finv", 4);
    f.mode = 0; (*grid_block_)({&t.cells, &t.gain, &x, &z}, f, Groups(t.W / 4, 8), Groups(t.H / 2, 8), 3);
    f.mode = 1; (*grid_block_)({&t.cells, &t.gain, &z, &x}, f, Groups(t.W / 4, 8), Groups(t.H / 2, 8), 3);
  } else {
    f.mode = 0; grid_({&t.cells, &t.gain, &x, &z, &x}, f, gx, gy, 3);
    f.mode = 1; grid_({&t.cells, &t.gain, &z, &x, &z}, f, gx, gy, 3);
  }
  t.output_planar = true;
  if (!(on & 30)) return true;
  const size_t HW = size_t(t.H) * t.W;
  if (!tensor_a_.ready()) { tensor_a_.Alloc(t.gpu, HW * 8); tensor_b_.Alloc(t.gpu, HW * 8); pick_.Alloc(t.gpu, HW * 8); moments_.Alloc(t.gpu, HW * 16); }
  LiteParams q{};
  q.h = t.h; q.w = t.w; q.s = t.s; q.K = t.K; q.H = t.H; q.W = t.W;
  auto tensor = [&](LiteParams l, int r) {
    l.LB = r; l.mode = 0;
    tensor_({&x, &tensor_a_}, l, gx, gy);
    blur_({&tensor_a_, &tensor_b_}, l, gx, gy);
    l.mode = 1; blur_({&tensor_b_, &tensor_a_}, l, gx, gy);
  };
  LiteParams o = q; o.a = t.noise_a / float(q.s * q.s); o.b = t.noise_b / float(q.s * q.s);   // merged noise at output px, as Lite
  if (on & 2) {
    tensor(o, 6);
    LiteParams d = o; d.clip = 4.0f; d.robk = 0.5f; d.tau = 0.8f; d.rpow = 1.0f; d.LB = 3;
    for (d.mode = 0; d.mode < 2; ++d.mode) dashes_({&x, &tensor_a_, &pick_}, d, gx, gy);
  }
  if (on & 4) {
    LiteParams d = o; d.LB = 8; d.clip = 4.0f; d.robk = 0.7f; d.tau = 0.9f; d.rpow = 6.0f;
    for (d.mode = 0; d.mode < 2; ++d.mode) axis_lines_({&x, &tensor_a_, &pick_}, d, gx, gy);
  }
  if (on & 8) {
    LiteParams l = q; l.a = t.noise_a / 3.0f; l.b = t.noise_b / 3.0f;
    tensor(l, 4);
    l.clip = 4.0f; l.robk = 0.8f; l.tau = std::cos(0.12f); l.LB = 16; l.rpow = 1.5f;
    t.gpu.copy(x, z, 3 * HW * 4);
    long_edges_({&z, &tensor_a_, &x}, l, gx, gy);
  }
  if (on & 16) {
    LiteParams c = o; c.LB = 2; c.clip = 1.0f;
    for (c.mode = 0; c.mode < 3; ++c.mode) chroma_({&x, &pick_, &moments_}, c, gx, gy);
  }
  return true;
}
}  // namespace lkrv2

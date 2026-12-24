// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Single steps of the tile solver for python/lkr/v2/steps_parity.py (ctypes): the shipped node or shader on given planes.
// All planes are planar floats: images 3 x H x W, samples K x h x w. Returns 0 = ok.
#include <algorithm>
#include <memory>
#include <vector>

#include "nodes/image_nodes.h"
#include "v2_fine.h"
#include "v2_state.h"

namespace {
using namespace lkrv2;
lkrl::Gpu& Device() { static lkrl::Gpu g; return g; }
Model ScaleModel(int s) { Model m; m.s = s; return m; }
void PutSamples(TileState& t, lkrl::Buffer& b, const float* v) {   // planar -> quads (LrIndex)
  for (int k = 0; k < t.K; ++k) for (int i = 0; i < t.h; ++i) for (int j = 0; j < t.w; ++j) b.as<float>()[t.LrIndex(k, i, j)] = *v++;
}
void GetSamples(const TileState& t, const lkrl::Buffer& b, float* v) {
  for (int k = 0; k < t.K; ++k) for (int i = 0; i < t.h; ++i) for (int j = 0; j < t.w; ++j) *v++ = b.as<float>()[t.LrIndex(k, i, j)];
}
template <class F> int Submit(F&& f) { Device().begin(); f(); return Device().submit() ? 0 : 2; }
}  // namespace

extern "C" {
// The noise map's pattern test: *on = pattern found, map written
int v2_step_fine(const float* rgb, int h, int w, float a, float b, float lo, float hi, float* map, int* on) {
  *on = FineMap(rgb, h, w, a, b, lo, hi, map);
  return 0;
}
// Host step 0 top cut, 1 shrink, 2 contrast (with pepper) on img, app defaults. cov = the solve's coverage, level = its data-weight level
int v2_step_image(int step, int s, int h, int w, int K, float a, float b, float level, const float* cov, float* img) {
  if (!Device().ok()) return 1;
  const Model m = ScaleModel(s);
  TileState t(Device(), m, h, w, K, 0, a, b, false);
  lkrl::SolveParams prm;
  std::vector<float> out(img, img + 3 * size_t(t.H) * t.W);
  t.prm = &prm; t.out = &out; t.image_level = level;
  t.WriteImage(t.coverage, cov);
  TopCutNode top; ShrinkNode shrink; ContrastNode contrast;
  Node* const nodes[3] = {&top, &shrink, &contrast};
  if (!nodes[step]->Run(t)) return 2;
  std::copy(out.begin(), out.end(), img);
  return 0;
}
// Frame check. quad 1 = the per-quad shader (v2q_consq), 0 = the plain one (v2q_cons, with fine[h w + 1] when given). par: boost, tau, c^2,
// mean limit, cr, wide. cells: K x cells x 8 floats. weight is changed in place, wres = the weighted residual
int v2_step_frame_check(int quad, int s, int h, int w, int K, int k0, float a, float b, const float* par, const float* cells, const float* residual,
                        const float* predicted, const float* ref_residual, const float* spread, const float* fine, float* weight, float* wres) {
  if (!Device().ok()) return 1;
  const Model m = ScaleModel(s);
  TileState t(Device(), m, h, w, K, k0, a, b, false);
  Pass cons(t, "steps", "cons", 10, sizeof(FrameCheckParams)), consq(t, "steps", "consq", 9, sizeof(FrameCheckParams));
  const size_t n = size_t(h) * w;
  GpuBuffer res, rr, sp, fm, out;
  for (GpuBuffer* g : {&res, &rr, &out}) g->Alloc(t.gpu, t.SampleBytes(), true);
  sp.Alloc(t.gpu, n * 4, true); fm.Alloc(t.gpu, (n + 1) * 4, true);
  std::copy(cells, cells + size_t(K) * ((w + 7) / 8) * ((h + 7) / 8) * 8, t.cells.as<float>());
  std::copy(residual, residual + t.Samples(), res.as<float>());
  std::copy(predicted, predicted + t.Samples(), t.predicted.as<float>());
  std::copy(ref_residual, ref_residual + t.Samples(), rr.as<float>());
  std::copy(spread, spread + n, sp.as<float>());
  if (fine) std::copy(fine, fine + n + 1, fm.as<float>());
  PutSamples(t, t.weight, weight);
  auto c = t.Params<FrameCheckParams>();
  c.k0 = k0; c.noise_a = a; c.noise_b = b; c.boost_milli = int(1000 * par[0] + 0.5f); c.tau = par[1]; c.contrast2 = par[2];
  c.mean_limit_milli = int(1000 * par[3] + 0.5f); c.contrast_milli = int(1000 * par[4] + 0.5f) | int(1000 * par[5] + 0.5f) << 16;
  if (fine) c.mode |= 268435456;
  const int gx = (w / 2 + 7) / 8, gy = (h / 2 + 7) / 8;
  const int e = Submit([&] {
    if (quad) consq({&t.cells, &t.gain, &res, &t.predicted, &t.weight, &out, &t.weight_g2, &rr, &sp}, c, gx, gy, K);
    else cons({&t.cells, &t.gain, &res, &t.predicted, &t.weight, &out, &t.weight_g2, &rr, &sp, &fm}, c, gx, gy, K);
  });
  GetSamples(t, t.weight, weight); GetSamples(t, out, wres);
  return e;
}
// Restart (v2q_unalias): z -> out from the reference image x, the coverage and the coverage with every frame
int v2_step_restart(int s, int h, int w, int K, float a, float b, float level, float frames_end, int parts, const float* z, const float* x,
                    const float* cov, const float* full, float* out) {
  if (!Device().ok()) return 1;
  const Model m = ScaleModel(s);
  TileState t(Device(), m, h, w, K, 0, a, b, false);
  Pass pass(t, "steps", "unalias", 7);
  GpuBuffer zb, xb, fb, ob;
  for (GpuBuffer* g : {&zb, &xb, &fb, &ob}) g->Alloc(t.gpu, t.ImageBytes(), true);
  t.WriteImage(zb, z); t.WriteImage(xb, x); t.WriteImage(t.coverage, cov); t.WriteImage(fb, full);
  auto q = t.Params<RestartParams>();
  q.frames_end = frames_end; q.noise_a = a; q.noise_b = b; q.parts = parts; q.level = level;
  const int e = Submit([&] { pass({&t.cells, &t.gain, &zb, &xb, &t.coverage, &fb, &ob}, q, (t.W / 2 + 7) / 8, (t.H / 2 + 7) / 8); });
  t.ReadImage(ob, out);
  return e;
}
}

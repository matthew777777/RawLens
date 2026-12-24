// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_debug.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "v2_log.h"

namespace lkrv2 {
void LogMotion(const TileState& t) {
  const lkrl::SolveParams& prm = *t.prm;
  if (!t.cfg.dump_field.empty() && prm.local_init && prm.local_block == 16)   // the front end's 16 px field (K x nb x 2, sensor px), one-tile crops
    if (FILE* f = std::fopen(t.cfg.dump_field.c_str(), "wb")) { std::fwrite(prm.local_init, 4, size_t(t.K) * ((t.w + 15) / 16) * ((t.h + 15) / 16) * 2, f); std::fclose(f); }
  if (t.cfg.dump_affine)   // the front end's affine per frame (u -> A u, tile px)
    for (int k = 0; k < t.K; ++k) { const float* q = t.args->p + k * 6; V2LOG("affine %d: %.5f %.5f %.3f | %.5f %.5f %.3f\n", k, q[0], q[1], q[2], q[3], q[4], q[5]); }
}

namespace {
void Write(const TileState& t, const char* tag, const void* d, size_t bytes) {
  if (FILE* f = std::fopen((t.prm->dump_prefix + "-" + tag).c_str(), "wb")) { std::fwrite(d, 1, bytes, f); std::fclose(f); }
}
}  // namespace

void DumpInputs(TileState& t, const MotionField& motion) {
  if (t.prm->dump_prefix.empty()) return;
  if (FILE* f = std::fopen((t.prm->dump_prefix + "-v2in.txt").c_str(), "w")) {
    std::fprintf(f, "%d %d %d %d %.9g %.9g %.9g %.9g %d\n", t.h, t.w, t.s, t.K, t.noise_a, t.noise_b, t.image_level, t.mean, motion.has_field ? 1 : 0);
    for (float v : t.exposure) std::fprintf(f, "%.9g ", v);
    std::fprintf(f, "\n");
    std::fclose(f);
  }
  Write(t, "v2y.f32", t.raw.map, t.Samples() * 4);
  Write(t, "v2p0.f32", t.args->p, size_t(t.K) * 24);
  std::vector<float> z(3 * size_t(t.H) * t.W);
  t.ReadImage(t.image, z.data());
  Write(t, "v2z0.f32", z.data(), z.size() * 4);
  if (motion.has_field) Write(t, "v2fld.f32", motion.field.map, motion.FieldBytes());
}

void DumpOutput(const TileState& t, const MotionField& motion) {
  if (t.prm->dump_prefix.empty()) return;
  Write(t, "v2x.f32", t.out->data(), t.out->size() * 4);
  Write(t, "v2p.f32", motion.affine.map, size_t(t.K) * 24);
}

void DumpTile(const TileState& t, int moved) {
  if (t.cfg.dump_tile.empty()) return;
  int tx = 0, ty = 0; char fn[512] = {0};
  if (std::sscanf(t.cfg.dump_tile.c_str(), "%d,%d,%511s", &tx, &ty, fn) != 3) return;
  if (!(tx >= lkrl::g_tile_gx && tx < lkrl::g_tile_gx + t.w && ty >= lkrl::g_tile_gy && ty < lkrl::g_tile_gy + t.h)) return;
  if (FILE* f = std::fopen(fn, "wb")) {   // header, frames, affine, final cells, final weights
    const int hd[6] = {lkrl::g_tile_gx, lkrl::g_tile_gy, t.K, t.h, t.w, t.s}, cells = t.K * ((t.w + 7) / 8) * ((t.h + 7) / 8);
    std::fwrite(hd, 4, 6, f);
    std::fwrite(t.args->frames, 4, t.Samples(), f);
    std::fwrite(t.args->p, 4, size_t(t.K) * 6, f);
    std::fwrite(t.cells.as<float>(), 4, size_t(cells) * 8, f);
    std::vector<float> wide;
    std::fwrite(t.HostSamples(t.weight, &wide), 4, t.Samples(), f);
    V2LOG("dumpt: tile %d,%d finelk moved %d of %d blocks\n", lkrl::g_tile_gx, lkrl::g_tile_gy, moved, cells);
    std::fclose(f);
  }
}

void LogReferenceCheck(const TileState& t, const ReferenceCheck& c) {
  const float* q = c.value.as<float>(); std::vector<float> v(q, q + size_t(t.h) * t.w); std::sort(v.begin(), v.end());
  auto at = [&](double f) { return v[size_t(f * double(v.size() - 1))]; };
  V2LOG("gate p10 %.2f p25 %.2f p50 %.2f p75 %.2f p90 %.2f p99 %.2f\n", at(.1), at(.25), at(.5), at(.75), at(.9), at(.99));
}

void LogResidual(const TileState& t) {
  std::vector<float> wh, fh, q;
  const float *W = t.HostSamples(t.weight, &wh), *f = t.HostSamples(t.slim ? t.residual : t.predicted, &fh);
  if (t.slim) { std::vector<float> yh; const float* y = t.HostSamples(t.raw, &yh); for (size_t i = 0; i < fh.size(); ++i) fh[i] = y[i] + fh[i] / 64; }
  for (int k = 0; k < t.K; ++k)
    for (int i = 2; i < t.h - 2; ++i)
      for (int j = 2; j < t.w - 2; ++j) {
        const size_t u = t.LrIndex(k, i, j);
        const float y = t.args->frames[(size_t(k) * t.h + i) * t.w + j], n = t.noise_a * std::max(f[u], 0.0f) + t.noise_b;
        if (W[u] <= 0.0f || y >= 0.95f * t.prm->clip || n <= 0.0f) continue;
        q.push_back((y - f[u]) * (y - f[u]) / n);
      }
  if (q.size() > 100) { std::sort(q.begin(), q.end()); V2LOG("residual / noise: 10 %% %.3f 25 %% %.3f 50 %% %.3f 75 %% %.3f (pure noise .016 .10 .455 1.32) a %.6f b %.7f\n", q[q.size() / 10], q[q.size() / 4], q[q.size() / 2], q[q.size() * 3 / 4], t.noise_a, t.noise_b); }
}

bool AdjointTest(TileState& t_, const MotionField& motion) {
  lkrl::Gpu& g = t_.gpu;
  const int h = t_.h, w = t_.w, s = t_.s, K = t_.K, H = t_.H, W = t_.W;
  const size_t HW = size_t(H) * W;
  lkrl::Buffer hd = g.alloc(3 * HW * 4, true), hw = g.alloc(t_.SampleBytes(), true);
  g.copy(t_.coverage, hd, t_.SumBytes()); g.copy(t_.weight, hw, t_.SampleBytes());
  if (!g.submit()) return false;
  std::vector<double> t(3 * HW, 0.0);
  std::vector<float> wide;
  const float *q = t_.HostSamples(hw, &wide), *cc = t_.cells.as<float>();
  const int nx = (w + 7) / 8, ny = (h + 7) / 8;
  for (int k = 0; k < K; ++k) for (int i = 0; i < h; ++i) for (int j = 0; j < w; ++j) {
    const double wv = q[t_.LrIndex(k, i, j)];
    if (wv <= 0) continue;
    const float* c = cc + ((size_t(k) * ny + i / 8) * nx + j / 8) * 8;
    const int ch = g.cfaShift() ? -1 : ((i & 1) == (j & 1) ? ((i & 1) ? 2 : 0) : 1);
    if (ch < 0) { g.free(hd); g.free(hw); g.begin(); return true; }
    for (int o = 0; o < s * s; ++o) {
      const double vx = j + ((o % s) + 0.5) / s - (j / 8 * 8 + 4), vy = i + ((o / s) + 0.5) / s - (i / 8 * 8 + 4);
      const double qx = s * (c[0] + c[2] * vx + c[4] * vy + c[6] * vx * vy) - 0.5, qy = s * (c[1] + c[3] * vx + c[5] * vy + c[7] * vx * vy) - 0.5;
      const int x0 = int(std::floor(qx)), y0 = int(std::floor(qy));
      const double fx = qx - x0, fy = qy - y0;
      if (x0 < 0 || y0 < 0 || x0 + 1 >= W || y0 + 1 >= H) continue;
      double* p = &t[ch * HW + size_t(y0) * W + x0];
      p[0] += wv * (1 - fx) * (1 - fy) / (s * s); p[1] += wv * fx * (1 - fy) / (s * s);
      p[W] += wv * (1 - fx) * fy / (s * s); p[W + 1] += wv * fx * fy / (s * s);
    }
  }
  std::vector<float> dd(3 * HW);
  t_.ReadImage(hd, dd.data());
  double e2 = 0, s2 = 0, sd = 0, st = 0, mx = 0; size_t big = 0;
  for (size_t i = 0; i < 3 * HW; ++i) { const double e = dd[i] - t[i]; e2 += e * e; s2 += t[i] * t[i]; sd += dd[i]; st += t[i]; mx = std::max(mx, std::abs(e)); big += std::abs(e) > 0.02; }
  std::fprintf(stderr, "blocks: %zu, shift %zu, torn %zu\n", size_t(K) * nx * ny * 4, motion.shift_blocks, motion.torn_blocks);
  std::fprintf(stderr, "adjoint: rel rms %.2e, sum ratio %.6f, max %.3f, off by > 0.02: %zu of %zu\n", std::sqrt(e2 / s2), sd / st, mx, big, 3 * HW);
  g.free(hd); g.free(hw);
  g.begin();
  return true;
}
}  // namespace lkrv2

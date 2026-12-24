// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>
#include <cmath>

namespace lkrv2 {
namespace {
// Texture add-back (2026-12-17, LKRV2_GRAIN="g,filter"): out = x + g x luma(z - x), neutral in white-balanced space (Lite's FinishLook
// grain rule). z = the data image before the final prior call, x = v2's output. v2's output is the prior's own image, so moving grass
// in few-frame areas came out waxy (154921). filter 1: the removed luma first loses its period-2 grid (v2q_fin's 9 taps per axis),
// which the camera model cannot see, so the add-back cannot bring the two-pixel grid back.
// wiener (2026-12-19, third LKRV2_GRAIN value): the gain per pixel is gk x max(0, E - N) / E, E = 5 x 5 mean of the removed luma's
// energy, N = its expected noise energy from the burst's own fit (a x level + b over K frames, white-noise filter gain), so flat
// noisy areas get little back and texture gets nearly gk.
void GrainBack(float* x, const float* z, int H, int W, const float wb[3], float gk, int filt, bool wiener = false, float na = 0,
               float nb = 0, int K = 1, float g0 = 0, float band = 0) {
  const size_t HW = size_t(H) * W;
  std::vector<float> l(HW), t(HW);
  for (size_t i = 0; i < HW; ++i)
    l[i] = 0.25f * wb[0] * (z[i] - x[i]) + 0.5f * wb[1] * (z[HW + i] - x[HW + i]) + 0.25f * wb[2] * (z[2 * HW + i] - x[2 * HW + i]);
  if (filt == 1) {
    static const float k[9] = {-1, 8, -28, 56, 186, 56, -28, 8, -1};
    std::vector<float> row(size_t(W) + 8);   // borders repeated; plain inner loops over a row, so the compiler vectorises them
    for (int Y = 0; Y < H; ++Y) {
      const float* q = &l[size_t(Y) * W];
      std::copy(q, q + W, row.begin() + 4);
      for (int d = 0; d < 4; ++d) { row[size_t(d)] = q[0]; row[size_t(W) + 4 + size_t(d)] = q[W - 1]; }
      const float* r = row.data();
      float* o = &t[size_t(Y) * W];
      for (int X = 0; X < W; ++X) o[X] = (k[4] * r[X + 4] + k[0] * (r[X] + r[X + 8]) + k[1] * (r[X + 1] + r[X + 7]) + k[2] * (r[X + 2] + r[X + 6]) + k[3] * (r[X + 3] + r[X + 5])) * (1.0f / 256.0f);
    }
    for (int Y = 0; Y < H; ++Y) {
      const float* r[9];
      for (int d = 0; d < 9; ++d) r[d] = &t[size_t(std::clamp(Y + d - 4, 0, H - 1)) * W];
      float* o = &l[size_t(Y) * W];
      for (int X = 0; X < W; ++X) o[X] = (k[4] * r[4][X] + k[0] * (r[0][X] + r[8][X]) + k[1] * (r[1][X] + r[7][X]) + k[2] * (r[2][X] + r[6][X]) + k[3] * (r[3][X] + r[5][X])) * (1.0f / 256.0f);
    }
  }
  if (wiener) {
    // filter energy for white noise: (sum k^2 / 256^2)^2 = 0.4219 for the 9-tap filter
    const float fe = filt == 1 ? 0.4219f : 1.0f, kinv = 1.0f / float(std::max(K, 1));
    const float w2[3] = {0.0625f * wb[0] * wb[0], 0.25f * wb[1] * wb[1], 0.0625f * wb[2] * wb[2]};
    std::vector<float> e(HW), r(HW);
    for (size_t i = 0; i < HW; ++i) e[i] = l[i] * l[i];
    for (int Y = 0; Y < H; ++Y)   // 5 x 5 box, separable, clamped borders
      for (int X = 0; X < W; ++X) {
        float acc = 0;
        for (int d = -2; d <= 2; ++d) acc += e[size_t(Y) * W + size_t(std::clamp(X + d, 0, W - 1))];
        r[size_t(Y) * W + size_t(X)] = acc * 0.2f;
      }
    for (int Y = 0; Y < H; ++Y)
      for (int X = 0; X < W; ++X) {
        float acc = 0;
        for (int d = -2; d <= 2; ++d) acc += r[size_t(std::clamp(Y + d, 0, H - 1)) * W + size_t(X)];
        e[size_t(Y) * W + size_t(X)] = acc * 0.2f;
      }
    for (size_t i = 0; i < HW; ++i) {
      float nv = 0;
      for (int c = 0; c < 3; ++c) nv += w2[c] * (na * std::max(z[size_t(c) * HW + i], 0.0f) + nb);
      nv *= fe * kinv;
      const float E = e[i];
      // g0 / gk of the removed luma always comes back (the plain add-back), the rest by the Wiener gain
      // band > 0: the extra also fades where the detail is far above the noise (E >> band x N: strong edges the prior already keeps)
      float wg = E > 0 ? std::max(0.0f, E - nv) / E : 0.0f;
      if (band > 0) wg *= band * nv / (E + band * nv);
      const float f0 = std::min(g0 / gk, 1.0f);
      l[i] *= f0 + (1.0f - f0) * wg;
    }
  }
  for (int c = 0; c < 3; ++c) { float* o = x + size_t(c) * HW; const float f = gk / wb[c]; for (size_t i = 0; i < HW; ++i) o[i] += f * l[i]; }
}
}  // namespace

bool GrainNode::Run(TileState& t) {
  const std::vector<float>& p = t.opt.grain;
  std::vector<float> z(t.out->size());
  t.ReadImage(t.image_copy, z.data());
  GrainBack(t.out->data(), z.data(), t.H, t.W, t.prm->wb.data(), p[0], int(p[1]), p[2] != 0, t.noise_a, t.noise_b, t.K, p[3], p[4]);
  return true;
}
}  // namespace lkrv2

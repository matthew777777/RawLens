// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "image_nodes.h"

#include <algorithm>

namespace lkrv2 {
// Lite's wt: the kept fraction W var / level (= act x Cauchy x learned factor, validity 0 outside), x e_k^2 / max e^2 on brackets
// (RefFallback undoes that), so Lite's few-frame fixes read v2 tiles.
bool WeightsOutNode::Run(TileState& t) {
  std::vector<float>& weights = *t.weights_out;
  const float mw = t.image_level > 0 ? t.image_level : t.mean, fs = t.noise_a * mw + t.noise_b;
  float fmax = 1.0f;
  for (float v : t.exposure) fmax = std::max(fmax, v * v);
  const size_t n = size_t(t.h) * t.w;
  weights.resize(t.Samples());
  std::vector<__fp16> line(t.slim ? size_t(t.w) : 0);   // slim: no plane of the prediction, it is raw + residual
  for (int k = 0; k < t.K; ++k) {
    const float sc = t.exposure[size_t(k)] * t.exposure[size_t(k)] / fmax, rf = 1.0f / std::max(fs, 1e-20f), ga = t.noise_a, gb = t.noise_b;
    auto rows = [&](const auto* W, const auto* f) {   // W in quads (lrIdx), fwd planar; straight loops for the vectoriser
      for (int i = 0; i < t.h; i += 2) {
        const auto* wq = W + t.LrIndex(k, i, 0);
        for (int r = 0; r < 2; ++r) {
          const size_t at = size_t(k) * n + size_t(i + r) * t.w;
          const auto* fr = f + at;
          if constexpr (sizeof(*f) == 2)
            if (t.slim) {
              const __fp16 *y = t.raw.as<__fp16>() + at, *e = t.residual.as<__fp16>() + at;
              for (int j = 0; j < t.w; ++j) line[size_t(j)] = __fp16(float(y[j]) + float(e[j]) * (1.0f / 64));
              fr = line.data();
            }
          float* __restrict o = weights.data() + size_t(k) * n + size_t(i + r) * t.w;
          const auto* wr = wq + 2 * r;
          for (int j = 0; j < t.w / 2; ++j) {
            const float v0 = float(wr[4 * j]) * (ga * std::max(float(fr[2 * j]), 0.0f) + gb) * rf, v1 = float(wr[4 * j + 1]) * (ga * std::max(float(fr[2 * j + 1]), 0.0f) + gb) * rf;
            o[2 * j] = std::min(std::max(v0, 0.0f), 1.0f) * sc; o[2 * j + 1] = std::min(std::max(v1, 0.0f), 1.0f) * sc;
          }
        }
      }
    };
    if (t.half) rows(t.weight.as<__fp16>(), t.predicted.as<__fp16>()); else rows(t.weight.as<float>(), t.predicted.as<float>());
  }
  return true;
}
}  // namespace lkrv2

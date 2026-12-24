// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_state.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "v2_shaders.h"

namespace lkrv2 {
TileState::TileState(lkrl::Gpu& gpu_, const Model& model_, int h_, int w_, int K_, int k0_, float a_, float b_, bool half_)
    : gpu(gpu_), model(model_), cfg(GetConfig()), opt(cfg.scale[model_.s - 1]), h(h_), w(w_), s(model_.s), K(K_), H(model_.s * h_), W(model_.s * w_), k0(k0_),
      half(half_ && gpu_.storage16()), noise_a(a_), noise_b(b_) {
  cells.Alloc(gpu, size_t(K) * ((w + 7) / 8) * ((h + 7) / 8) * 32, true);
  gain.Alloc(gpu, size_t(K) * 4, true);
  raw.Alloc(gpu, SampleBytes(), true);
  image.Alloc(gpu, ImageBytes());
  previous.Alloc(gpu, ImageBytes(), true);
  coverage.Alloc(gpu, SumBytes(), true);
  weight_g2.Alloc(gpu, SampleBytes());
  weight.Alloc(gpu, SampleBytes(), true);      // weight and predicted are read on the host after the solve
  weighted_residual.Alloc(gpu, SampleBytes());
  predicted.Alloc(gpu, SampleBytes(), true);
  residual.Alloc(gpu, SampleBytes(), true);
  SetExposure(nullptr);
}

void TileState::SetExposure(const float* e) {
  hdr = false;
  float* gm = gain.as<float>();
  for (int k = 0; k < K; ++k) { gm[k] = e ? e[k] : 1.0f; hdr = hdr || std::fabs(gm[k] - 1.0f) > 1e-3f; }
}

void TileState::WriteImage(lkrl::Buffer& b, const float* planar) const {
  float* o = b.as<float>();
  for (int c = 0; c < 3; ++c)
    for (int Y = 0; Y < H; Y += 2) {
      const float* r0 = planar + (size_t(c) * H + Y) * W;
      const float* r1 = r0 + W;
      for (int X = 0; X < W; X += 2, o += 4) { o[0] = r0[X]; o[1] = r0[X + 1]; o[2] = r1[X]; o[3] = r1[X + 1]; }
    }
}

namespace {
template <class T> void Unpack(const T* o, int H, int W, float* planar) {   // quads -> planar
  for (int c = 0; c < 3; ++c)
    for (int Y = 0; Y < H; Y += 2) {
      float* r0 = planar + (size_t(c) * H + Y) * W;
      float* r1 = r0 + W;
      for (int X = 0; X < W; X += 2, o += 4) { r0[X] = o[0]; r0[X + 1] = o[1]; r1[X] = o[2]; r1[X + 1] = o[3]; }
    }
}
}  // namespace

void TileState::ReadImage(const lkrl::Buffer& b, float* planar) const { Unpack(b.as<float>(), H, W, planar); }
void TileState::ReadCoverage(float* planar) const {
  if (half) Unpack(coverage.as<__fp16>(), H, W, planar); else Unpack(coverage.as<float>(), H, W, planar);
}

void TileState::FillSamples(lkrl::Buffer& b, float v) const {
  if (half) std::fill_n(b.as<uint16_t>(), b.bytes / 2, uint16_t(v == 0 ? 0 : 0x3c00));
  else std::fill_n(b.as<float>(), b.bytes / 4, v);
}

const float* TileState::HostSamples(const lkrl::Buffer& b, std::vector<float>* tmp) const {
  if (!half) return b.as<float>();
  const size_t n = Samples();
  tmp->resize(n);
  const __fp16* p = b.as<__fp16>();
  for (size_t i = 0; i < n; ++i) (*tmp)[i] = p[i];
  return tmp->data();
}

std::string TileState::Profile() const {
  std::string r = gpu.profileReport();
  for (const Pass* p : passes) {
    char b[32]; std::snprintf(b, sizeof(b), "%p:", static_cast<const void*>(p->pipeline()));
    const size_t q = r.find(b);
    if (q != std::string::npos) r.replace(q, std::strlen(b), p->name + " ");
  }
  return r;
}

Pass::Pass(TileState& t, const char* node, const char* shader, int bindings, size_t push_bytes, int scale, uint32_t sampled, uint32_t stored)
    : name(std::string(node) + "/" + shader), t_(t) {
  const ShaderCode& c = FindShader(shader, scale ? scale : t.s, t.half);
  pipe_ = t.gpu.pipeline(c.code, c.bytes, uint32_t(bindings), uint32_t(push_bytes), sampled, stored);
  t.passes.push_back(this);
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "start_image.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "../v2_hgf.h"
#include "../v2_laps.h"
#include "../v2_log.h"
#include "lkrl_image.h"

extern "C" void lkrv2_seed_rcd_noise(const float* view, int h, int w, int s, float a, float b, float* z);

namespace lkrv2 {
namespace {
// Weights: LKRV2_HGF, else <model>.hgf.bin beside the model; LKRV2_HGF=off = classic start image. Loaded once per process.
const Hgf& Net(const std::string& model_base) {
  static const Hgf* const net = [&] {
    auto* q = new Hgf;
    std::string f = GetConfig().demosaic;
    if (f.empty() && !model_base.empty()) f = model_base + ".hgf.bin";
    if (f.empty() || f == "off" || !q->load(f.c_str())) q->w = 0;
    if (q->w > 0) V2LOG("lkr-v2: learned demosaic start image (%s)\n", f.c_str());
    return q;
  }();
  return *net;
}

// GPU layout (v2q_hgf.comp): 4 x 4 blocks as 4 vec4 columns (column = input channel, row = output channel)
const std::vector<float>& GpuWeights(const Hgf& net) {
  static const std::vector<float> w = [&] {
    std::vector<float> v;
    const Hgf* hgn = &net;
    const int W = hgn->w, G = W / 4;
    if (W <= 0 || W % 4) return v;
    auto mat = [&](auto f) { for (int i = 0; i < 4; ++i) for (int o = 0; o < 4; ++o) v.push_back(f(o, i)); };
    for (int g = 0; g < G; ++g) for (int k = 0; k < 9; ++k) mat([&](int o, int i) { return hgn->head[(size_t(4 * g + o) * 4 + i) * 9 + k]; });
    v.insert(v.end(), hgn->hg.begin(), hgn->hg.end());
    for (const auto& b : hgn->blk) {
      for (int g = 0; g < G; ++g) for (int k = 0; k < 9; ++k) mat([&](int o, int i) { return b.a[(size_t(4 * g + o) * 4 + i) * 9 + k]; });
      for (int go = 0; go < G; ++go) for (int gi = 0; gi < G; ++gi) mat([&](int o, int i) { return b.b[size_t(4 * go + o) * W + 4 * gi + i]; });
      v.insert(v.end(), b.g.begin(), b.g.end());
    }
    for (int go = 0; go < 2; ++go) for (int g = 0; g < G; ++g) mat([&](int o, int i) { return hgn->tail[size_t(4 * go + o) * W + 4 * g + i]; });
    for (int go = 0; go < 2; ++go) for (int k = 0; k < 9; ++k) mat([&](int o, int i) { return hgn->skip[(size_t(4 * go + o) * 4 + i) * 9 + k]; });
    return v;
  }();
  return w;
}
}  // namespace

StartImage::StartImage(TileState& t, const std::string& model_base)
    : Node("start_image"), model_base_(model_base), plain_(t, name, "hgf", 6, 48, 1), quad_(t, name, "hgfq0", 6, 48, 1), quad_block_(t, name, "hgfq4", 6, 48, 1) {}

bool StartImage::Learned(TileState& t, const float* mosaic, float* rgb) {
  const Hgf& net = Net(model_base_);
  const std::vector<float>& weights = GpuWeights(net);
  const int P = 10, Hp = t.h / 2 + 2 * P, Wp = t.w / 2 + 2 * P, wd = net.w, dp = net.d;
  const bool quad = t.half && wd == 24 && (Wp & 1) == 0;   // half-float twin (v2q_hgfq.comp): shared weight loads
  const int row = quad ? (Wp + 7) / 8 * 8 : Wp;            // whole 64 byte rows: the planes are textures too
  const size_t n = size_t(Hp) * row, m = size_t(t.h) * t.w;
  if (!weights_.ready()) {
    const size_t f = quad ? 2 : 4;
    weights_.Alloc(t.gpu, weights.size() * f, true);
    if (quad) for (size_t i = 0; i < weights.size(); ++i) weights_.as<__fp16>()[i] = weights[i];
    else std::memcpy(weights_.map, weights.data(), weights.size() * 4);
    view_.Alloc(t.gpu, m * 4, true); input_.Alloc(t.gpu, 4 * n * f); a_.Alloc(t.gpu, size_t(wd) * n * f); b_.Alloc(t.gpu, size_t(wd) * n * f);   // vec4 per 4 channels
    out_.Alloc(t.gpu, 3 * m * 4, true);
    if (quad && t.cfg.plane_textures && a_tex_.View(t.gpu, a_, row, wd / 4 * Hp) && b_tex_.View(t.gpu, b_, row, wd / 4 * Hp))
      quad_block_tex_ = std::make_unique<Pass>(t, name, "hgfq4x", 6, 48, 1, 1u << 2);
  }
  std::memcpy(view_.map, mosaic, m * 4);
  t.gpu.begin();   // called between tiles (no recording open)
  DemosaicParams p;
  p.h = Hp; p.w = Wp; p.width = wd; p.raw_h = t.h; p.raw_w = t.w; p.pad = P; p.row = row;
  const int gx = (Wp + 7) / 8, gy = (Hp + 7) / 8;
  const Pass& ends = quad ? quad_ : plain_;
  p.step = 0; ends({&weights_, &view_, &input_, &a_, &b_, &out_}, p, gx, gy);
  p.step = 1; ends({&weights_, &view_, &input_, &a_, &b_, &out_}, p, gx, gy);
  for (int k = 0; k < dp; ++k) {
    p.step = 2; p.block = k;
    GpuBuffer &src = k & 1 ? b_ : a_, &dst = k & 1 ? a_ : b_;
    if (quad_block_tex_) (*quad_block_tex_)({&weights_, &view_, k & 1 ? &b_tex_ : &a_tex_, &src, &dst, &out_}, p, (Wp + 15) / 16, (Hp + 7) / 8);
    else if (quad) quad_block_({&weights_, &view_, &src, &src, &dst, &out_}, p, (Wp + 15) / 16, (Hp + 7) / 8);
    else plain_({&weights_, &view_, &input_, &a_, &b_, &out_}, p, gx, gy);
  }
  p.step = 3; p.block = dp;
  if (quad) quad_({&weights_, &view_, &input_, dp & 1 ? &b_ : &a_, dp & 1 ? &a_ : &b_, &out_}, p, gx, gy);
  else plain_({&weights_, &view_, &input_, &a_, &b_, &out_}, p, gx, gy);
  if (!t.gpu.submit()) return false;
  std::memcpy(rgb, out_.map, 3 * m * 4);
  return true;
}

bool StartImage::Run(TileState& t) {
  const size_t n = size_t(t.h) * t.w, hr = 3 * size_t(t.H) * t.W;
  const Hgf& net = Net(model_base_);
  t.start.assign(hr, 0.0f);
  t.demosaic.clear();
  bool done = false;
  if (t.cfg.demosaic_gpu && net.w <= 32 && !GpuWeights(net).empty()) {
    std::vector<float> v(view, view + n), rgb(3 * n);
    double mm = 0;
    for (float q : v) mm += q;
    const float o = t.cfg.demosaic_offset * float(std::sqrt(std::max(double(t.noise_a) * std::max(mm / double(n), 0.0) + double(t.noise_b), 0.0)));
    if (o != 0.0f) for (float& q : v) q += o;
    if (Learned(t, v.data(), rgb.data())) {
      if (o != 0.0f) for (float& q : rgb) q -= o;
      if (t.cfg.demosaic_check) {
        std::vector<float> c(3 * n);
        net.run(v.data(), t.h, t.w, c.data());
        double md = 0, mx = 0;
        for (size_t i = 0; i < 3 * n; ++i) { const double d = std::fabs(double(rgb[i]) - double(c[i] - o)); md += d; mx = std::max(mx, d); }
        V2LOG("hgf gpu vs cpu: mean %.3g max %.3g\n", md / double(3 * n), mx);
      }
      if (t.s == 1) std::copy(rgb.begin(), rgb.end(), t.start.begin()); else lkrl::UpsampleBilinear(rgb.data(), 3, t.h, t.w, t.s, t.start.data());
      t.demosaic.swap(rgb);
      done = true;
    }
  }
  if (!done) lkrv2_seed_rcd_noise(view, t.h, t.w, t.s, t.noise_a, t.noise_b, t.start.data());
  double zm = 0;
  for (float v : t.start) zm += v;
  t.mean = float(std::max(zm / double(hr), 1e-4));
  t.WriteImage(t.image, t.start.data());
  return true;
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "finish.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <string>

#include "v2_params.h"
#include "../v2_shaders.h"

namespace lkrv2 {
namespace fin {
namespace {
struct FinishArgs { float wb[3]; float clip, grain, eq_strength; bool notch, desat; float hl_ratio[3]; bool hl_rec; };
inline uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
struct Entry { Buffer buf; size_t bytes = 0; bool host_read = false; };
struct GpuState { Pipeline fin; std::deque<Entry> fcache; };
// One finish pipeline + buffer cache per Gpu (one Gpu per merge worker), freed when the Gpu goes away.
GpuState& State(Gpu* g) {
  static std::mutex mu;
  static std::map<Gpu*, GpuState*> m;
  std::lock_guard<std::mutex> lk(mu);
  GpuState*& s = m[g];
  if (!s) {
    s = new GpuState;
    const ShaderCode& code = FindShader("finish", 0, false);
    s->fin = g->pipeline(code.code, code.bytes, 7, sizeof(FinishParams));
    g->atDestroy([g]() {
      std::lock_guard<std::mutex> l2(mu);
      auto it = m.find(g);
      if (it == m.end()) return;
      for (Entry& e : it->second->fcache) g->free(e.buf);
      g->destroy(it->second->fin);
      delete it->second;
      m.erase(it);
    });
  }
  return *s;
}

bool GpuFinish(Gpu* gpu_, const float* z, std::vector<float>* x, int H, int W, const FinishArgs& fa,
               const std::vector<float>* noise_scale, std::string* err) {
  GpuState& gs = State(gpu_);
  std::deque<Entry>& fcache_ = gs.fcache;
  Pipeline& fin_ = gs.fin;
  auto fail = [&](const char* m) { if (err) *err = m; gpu_->resetSets(); return false; };
  if (!fin_.made()) return fail("fin pipeline");
  const size_t HW = size_t(H) * W;
  size_t slot = 0;
  auto buf = [&](size_t bytes, bool host_read = false) -> Buffer& {
    if (fcache_.size() <= slot) fcache_.emplace_back();
    Entry& en = fcache_[slot++];
    if (!en.buf.map || en.bytes != bytes || en.host_read != host_read) {
      gpu_->free(en.buf);
      en.buf = gpu_->alloc(bytes, host_read);
      en.bytes = bytes; en.host_read = host_read;
    }
    return en.buf;
  };
  const bool hns = noise_scale && noise_scale->size() == HW &&
      (fa.grain > 0.0f || (fa.notch && std::any_of(noise_scale->begin(), noise_scale->end(),
                                                 [](float factor) { return factor > 1.0f; })));
  Buffer &bx = buf(3 * HW * 4, true), &bz = buf(fa.grain > 0.0f ? 3 * HW * 4 : 16), &bns = buf(hns ? HW * 4 : 16), &bp = buf(4 * HW * 4),
         &bt = buf(fa.notch ? 3 * HW * 4 : 16), &bm = buf(2 * HW * 4), &bk = buf(3 * HW * 4);
  for (size_t i = 0; i < slot; ++i) if (!fcache_[i].buf.map) return fail("fin buffers");
  std::memcpy(bx.map, x->data(), 3 * HW * 4);
  if (fa.grain > 0.0f) std::memcpy(bz.map, z, 3 * HW * 4);
  if (hns) std::memcpy(bns.map, noise_scale->data(), HW * 4);
  FinishParams f{H, W, 0, 0, 0, hns ? 1 : 0, fa.notch ? 1 : 0, fa.desat ? (std::getenv("LKRL_HL_OLD") ? 2 : 1) : 0, fa.wb[0], fa.wb[1], fa.wb[2],
            fa.clip, fa.grain, fa.eq_strength, 0.0f, 0.0f, fa.hl_ratio[0], fa.hl_ratio[1], fa.hl_ratio[2],
            fa.hl_rec ? 1.0f : 0.0f};
  gpu_->resetSets();
  VkDescriptorSet st = gpu_->set(fin_, {&bx, &bz, &bns, &bp, &bt, &bm, &bk});
  const uint32_t gx = div_up(uint32_t(W), 16), gy = div_up(uint32_t(H), 16);
  auto run = [&](int mode, int pl = 0, int sm = 0, uint32_t planes = 1) {
    FinishParams p = f;
    p.step = mode;
    p.plane = pl;
    p.axis = sm;
    gpu_->dispatch(fin_, st, &p, gx, gy, planes);
  };
  static const bool notch2 = std::getenv("LKRL_NOTCH2") != nullptr;
  // Three steps ping-pong P -> T -> P -> T, then one write-back (4 passes, was 6; same sums). LKRL_NOTCH2: separable.
  auto notch = [&](int pl, uint32_t planes = 1) {
    if (notch2) {
      for (int sm = 0; sm < 3; ++sm) { run(10, pl, sm, planes); run(11, pl, sm, planes); }
      return;
    }
    run(12, pl, 0, planes);
    run(14, pl, 1, planes);
    run(12, pl, 2, planes);
    run(13, pl, 2, planes);
  };
  gpu_->begin();
  if (fa.notch) {
    run(0); run(1); run(2);
    notch(1, 3);
    run(3);
    if (hns) { notch(1); run(4); }
  }
  if (fa.grain > 0.0f || fa.notch) run(5);
  if (fa.grain > 0.0f && fa.notch) notch(0);
  run(6);
  // Highlight recovery (2026-11-27): donor block sums, then the per-pixel rebuild. Same condition as the
  // shader's rec (desat 1 + hrec), so the CPU HighlightRecover and this path agree.
  if (fa.desat && fa.hl_rec && !std::getenv("LKRL_HL_OLD")) {
    FinishParams p = f;
    p.step = 20;
    gpu_->dispatch(fin_, st, &p, div_up(div_up(uint32_t(W), 16u), 16u), div_up(div_up(uint32_t(H), 16u), 16u), 1);
    run(21);
  }
  if (!gpu_->submit()) return fail("fin submit");
  x->assign(bx.as<float>(), bx.as<float>() + 3 * HW);
  return true;
}
}  // namespace

bool LookBroke(double before, double after) { return !(std::abs(after - before) <= 0.005 + 0.25 * std::abs(before)); }

void Look(FinishState& f) {
  const SolveParams& prm = *f.a.prm;
  const std::vector<float>& z = *f.z;
  const std::vector<float>& noise = f.noise;
  std::vector<float>* x_out = f.x;
  Gpu* gpu = f.a.gpu;
  const int H = f.H, W = f.W;
  // x = z (v2's prior is in z; no post-fit prior), then the finish
  *x_out = z;
  // GPU finish for the default options (fallback_chroma / shadow stay on the CPU path); LKRL_FIN_CPU=1.
  static const bool fin_cpu = std::getenv("LKRL_FIN_CPU") != nullptr;
  bool fin_done = false;
  if (!fin_cpu && prm.fallback_chroma <= 0.0f) {
    FinishArgs fa{{prm.wb[0], prm.wb[1], prm.wb[2]}, prm.clip, prm.grain, prm.equalize_strength,
                              prm.notch, prm.highlight_desat, {prm.hl_ratio[0], prm.hl_ratio[1], prm.hl_ratio[2]},
                              prm.highlight_desat && prm.highlight_recovery &&
                                  !(std::getenv("LKRL_HL_REC") && std::getenv("LKRL_HL_REC")[0] == '0')};
    std::string ferr;
    const size_t pixels = size_t(H) * W;
    const std::vector<float> x_solved = *x_out;
    fin_done = GpuFinish(gpu, z.data(), x_out, H, W, fa, noise.empty() ? nullptr : &noise, &ferr);
    if (!fin_done) {
      LKRA_LOG("finish: GPU failed (%s), CPU path", ferr.c_str());
    } else {
      // The tile is planar RGB. Check each channel using pixels below the
      // highlight ramp, where the finish should preserve the overall colour.
      std::array<double, 3> before{}, after{};
      size_t count = 0;
      bool finite = true;
      for (int y = 0; y < H; y += 7)
        for (int x = 0; x < W; x += 5) {
          const size_t i = size_t(y) * W + x;
          bool highlight = false;
          for (int c = 0; c < 3; ++c) {
            finite &= std::isfinite((*x_out)[c * pixels + i]);
            highlight |= x_solved[c * pixels + i] >= 0.85f * prm.clip;
          }
          if (highlight) continue;
          ++count;
          for (int c = 0; c < 3; ++c) {
            before[c] += x_solved[c * pixels + i];
            after[c] += (*x_out)[c * pixels + i];
          }
        }
      fin_done = finite;
      const double n = std::max(size_t{1}, count);
      for (int c = 0; c < 3; ++c) {
        before[c] /= n;
        after[c] /= n;
        fin_done &= !LookBroke(before[c], after[c]);
      }
      if (!fin_done)
        LKRA_LOG("finish: RGB means %.4f %.4f %.4f -> %.4f %.4f %.4f, CPU path",
                 before[0], before[1], before[2], after[0], after[1], after[2]);
    }
    if (!fin_done) *x_out = x_solved;
  } else {
    LKRA_LOG("finish: CPU path (%s)", fin_cpu ? "LKRL_FIN_CPU" : "fallback chroma");
  }
  if (!fin_done) fin::FinishLook(z.data(), x_out->data(), H, W, prm, noise.empty() ? nullptr : noise.data(), nullptr);
}
}  // namespace fin
}  // namespace lkrv2

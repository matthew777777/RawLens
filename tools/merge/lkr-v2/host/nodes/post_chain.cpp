// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "post_chain.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "../finish/finish.h"

namespace lkrv2 {
PostChain::PostChain(TileState& t)
    : Node("post_chain"), low_pass_(t, name, "post0", 4, sizeof(PostParams), 2), notch_(t, name, "post1", 5, sizeof(PostParams)),
      split_(t, name, "post2", 6, sizeof(PostParams)), luma_(t, name, "post3", 5, sizeof(PostParams)),
      strengths_(t, name, "post4", 8, sizeof(PostParams)), colour1_(t, name, "post5", 7, sizeof(PostParams)),
      colour2_(t, name, "post6", 4, sizeof(PostParams)), colour3_(t, name, "post7", 7, sizeof(PostParams)),
      join_(t, name, "post8", 9, sizeof(PostParams)), contrast_(t, name, "post9", 5, sizeof(PostParams)),
      grain_(t, name, "post10", 6, sizeof(PostParams)), kept_(t, name, "post11", 6, sizeof(PostParams)),
      demosaic_(t, name, "post12", 5, sizeof(PostParams), 2), floors_(t, name, "post13", 8, sizeof(PostParams)),
      lost1_(t, name, "post14", 5, sizeof(PostParams)), lost2_(t, name, "post15", 6, sizeof(PostParams)),
      lost3_(t, name, "post16", 4, sizeof(PostParams)), lost4_(t, name, "post17", 6, sizeof(PostParams)),
      lost5_(t, name, "post18", 4, sizeof(PostParams)), lost6_(t, name, "post19", 5, sizeof(PostParams)),
      lost7_(t, name, "post20", 5, sizeof(PostParams)),
      notches_(t, name, "look0", 4, sizeof(LookParams)), donors_(t, name, "look1", 5, sizeof(LookParams)),
      highlights_(t, name, "look2", 7, sizeof(LookParams)) {}

bool PostChain::On(const TileState& t) const {
  const Config& c = t.cfg;
  const float* cr = t.opt.contrast;
  if (!(c.post & 1) || t.hdr || t.paper || t.H < 48 || t.W < 48 || !t.output_passes) return false;
  if (c.shrink_log || c.contrast_log || c.nan_test || !c.top_cut) return false;
  if (!(c.shrink[0] > 0 || c.shrink[1] > 0) || int(c.shrink[2]) != 2 || !(c.shrink[4] > 0)) return false;
  if (!(cr[0] > 0) || cr[2] > 0 || int(3 * cr[1] + 0.5f) != 3) return false;   // the shader's blur has 3 px to each side
  const std::vector<float>& g = t.opt.grain;
  return !t.keep_image || (int(g[1]) == 1 && g[2] == 0);
}

bool PostChain::Finishes(const TileState& t) const {
  // Test switches of the host finish: it runs then
  static const bool tests = [] {
    for (const char* e : {"LKRL_FB_REF", "LKRL_FB_SNR", "LKRL_LOSTC", "LKRL_LOSTC_K", "LKRL_LOSTC_G", "LKRL_LOSTC_LOG", "LKRL_FIN_CPU", "LKRL_HL_OLD", "LKRL_HL_REC", "LKRL_NOTCH2", "LKRL_DERING",
                          "LKRV2_LITEFIX"})
      if (std::getenv(e)) return true;
    return false;
  }();
  const lkrl::SolveParams& prm = *t.prm;
  return On(t) && (t.cfg.post & 2) && !tests && t.cfg.own_finish && t.args->x_final && t.weights_out && t.gpu.cfaShift() == 0 && !t.cfg.clip_log &&
         prm.dump_prefix.empty() && !prm.debug_maps && prm.notch && prm.fallback_chroma <= 0.0f && !(prm.grain > 0.0f);
}

PostParams PostChain::Settings(const TileState& t) const {
  const auto& gain = t.prm->v2_gain;   // Lab
  const float *s = t.cfg.shrink, *cr = t.opt.contrast;
  auto p = t.Params<PostParams>();
  p.k0 = t.k0;
  p.step = t.s;
  p.last = !Finishes(t);
  p.pepper = t.s == 2 && t.cfg.pepper && cr[4] > 0;
  p.noise_a = t.noise_a; p.noise_b = t.noise_b; p.level = std::max(t.WeightLevel(), 1e-20f);
  const bool own = t.s == 1 && !t.cfg.shrink_set;   // nodes/shrink.cpp
  p.keep_l = s[0] * gain[0]; p.keep_c = s[1] * gain[1];
  p.floor0 = std::min((own ? 0.45f : s[3]) * gain[2], 1.0f); p.floor1 = std::min((own ? 0.8f : s[5]) * gain[2], 1.0f);
  p.up = s[4];
  p.gain = cr[0] * gain[3]; p.sigma = cr[1]; p.quiet = cr[3]; p.kn = cr[4];
  p.grain = t.keep_image ? t.opt.grain[0] : 0.0f;
  p.wb_r = t.prm->wb[0]; p.wb_g = t.prm->wb[1]; p.wb_b = t.prm->wb[2];
  p.clip_level = t.any_clip ? t.clip_level : 1e30f;
  p.ring_k = std::max(t.cfg.ring_k, 0.0f); p.ring_lo = t.cfg.ring_lo; p.ring_hi = t.cfg.ring_hi;
  p.clip = t.prm->clip;
  p.few = t.s == 2 && t.K > 1 ? std::clamp(0.45f * float(t.K), 3.0f, 6.0f) : 0.0f;   // finish/few_frames.cpp
  p.slim = t.slim;
  return p;
}

bool PostChain::Run(TileState& t) {
  const size_t P = size_t(t.H) * t.W, Q = P / 4;
  if (!result.ready()) {
    // the solve is done with these two (every weights pass writes them anew); at 2x they are too small
    if (t.SampleBytes() < P * 16) { a_.Alloc(t.gpu, P * 16); b_.Alloc(t.gpu, P * 16); }
    luma2_.Alloc(t.gpu, P * 4);
    for (GpuBuffer* g : {&power_, &coarse_, &strength_, &band_, &band2_, &change_, &squares_}) g->Alloc(t.gpu, Q * 16);
    power2_.Alloc(t.gpu, Q * 8); finest_.Alloc(t.gpu, Q * 8);
    result.Alloc(t.gpu, P * 12, true);
    if (!result.ready()) return false;
  }
  const PostParams p = Settings(t);
  const int gx = Groups(t.W, 16), gy = Groups(t.H, 16), hx = Groups(t.W / 2, 16), hy = Groups(t.H / 2, 16);
  const GpuBuffer &c = t.cells, &g = t.gain, &x = t.previous, &a = a_.ready() ? a_ : t.weighted_residual, &b = b_.ready() ? b_ : t.weight_g2;
  if (t.s == 2) low_pass_({&c, &g, &x, &a}, p, gx, gy);
  notch_({&c, &g, t.s == 2 ? &a : &x, &b, &t.coverage}, p, gx, gy);
  split_({&c, &g, &b, &a, &power_, &coarse_}, p, gx, gy);
  luma_({&c, &g, &a, &luma2_, &power2_}, p, gx, gy);
  strengths_({&c, &g, &power_, &coarse_, &power2_, &strength_, &band_, &finest_}, p, hx, hy);
  colour1_({&c, &g, &band_, &finest_, &strength_, &change_, &band2_}, p, hx, hy);
  colour2_({&c, &g, &band2_, &squares_}, p, hx, hy);
  colour3_({&c, &g, &squares_, &band_, &band2_, &strength_, &change_}, p, hx, hy);
  join_({&c, &g, &b, &a, &luma2_, &strength_, &change_, &b, &t.coverage}, p, gx, gy);
  PostParams q = p;
  q.last = p.last && !t.keep_image;
  contrast_({&c, &g, &b, &a, &result}, q, gx, gy);
  if (t.keep_image) grain_({&c, &g, &a, &t.image_copy, &result, &b}, p, gx, gy);
  if (p.last) return true;
  return t.keep_image ? Finish(t, p, b, a) : Finish(t, p, a, b);
}

// The finish in the host's order (Pipeline::Run, finish.cpp). image: R, G, B per pixel; spare: a plane of the same size
bool PostChain::Finish(TileState& t, const PostParams& p, const GpuBuffer& image, const GpuBuffer& spare) {
  const size_t P = size_t(t.H) * t.W, n = size_t(t.h) * t.w;
  const int gx = Groups(t.W, 16), gy = Groups(t.H, 16);
  if (!check_.ready()) {
    reference_.Alloc(t.gpu, n * 4); frames_.Alloc(t.gpu, n * 4); few_.Alloc(t.gpu, t.s == 2 ? n * 16 : 16);
    model_.Alloc(t.gpu, P * 4); rest_.Alloc(t.gpu, P * 4); cov_.Alloc(t.gpu, P * 2); spread_.Alloc(t.gpu, P * 2); left_.Alloc(t.gpu, P * 2);
    donor_.Alloc(t.gpu, size_t(gx) * gy * 36);
    check_.Alloc(t.gpu, size_t(gx) * gy * 64, true);
    if (!check_.ready()) return false;
  }
  std::memcpy(reference_.map, t.bayer, n * 4);
  const GpuBuffer &c = t.cells, &g = t.gain, &z = spare, &work = image;   // z: the image from the floors on
  kept_({&c, &g, &t.weight, t.slim ? &t.raw : &t.predicted, &t.residual, &frames_}, p, Groups(t.w / 4, 16), Groups(t.h / 2, 16));
  if (p.few > 0) demosaic_({&c, &g, &reference_, &frames_, &few_}, p, Groups(t.w, 16), Groups(t.h, 16));
  floors_({&c, &g, &image, &reference_, &frames_, &few_, &z, &check_}, p, gx, gy);
  // on 2 x 2 px cells. Rows: one invocation per row and run of 8 s + 1 cells; columns the same way
  const int run = 8 * t.s + 1, rl = Groups(t.H / 2, 16), rr = Groups(t.W / 2, run), cl = Groups(t.W / 2, 16), cr = Groups(t.H / 2, run);
  lost1_({&c, &g, &z, &work, &cov_}, p, rl, rr);
  lost2_({&c, &g, &work, &cov_, &model_, &spread_}, p, cl, cr);
  lost3_({&c, &g, &model_, &work}, p, rl, rr);
  lost4_({&c, &g, &work, &z, &model_, &cov_}, p, cl, cr);
  lost5_({&c, &g, &cov_, &left_}, p, rl, rr);
  lost6_({&c, &g, &left_, &spread_, &rest_}, p, cl, cr);
  lost7_({&c, &g, &model_, &rest_, &z}, p, gx, gy);
  auto l = t.Params<LookParams>();
  l.wb_r = p.wb_r; l.wb_g = p.wb_g; l.wb_b = p.wb_b; l.clip = p.clip; l.highlight = !t.prm->highlight_desat ? 0 : t.prm->highlight_recovery ? 2 : 1;
  l.ratio_r = t.prm->hl_ratio[0]; l.ratio_g = t.prm->hl_ratio[1]; l.ratio_b = t.prm->hl_ratio[2];
  notches_({&c, &g, &z, &work}, l, gx, gy);
  if (l.highlight == 2) donors_({&c, &g, &z, &work, &donor_}, l, Groups(gx, 16), Groups(gy, 16));
  highlights_({&c, &g, &z, &work, &donor_, &result, &check_}, l, gx, gy);
  return true;
}

bool PostChain::Good(const TileState& t) const {
  const float* v = check_.as<float>();
  double s[16] = {};
  for (int i = 0, m = Groups(t.W, 16) * Groups(t.H, 16); i < m; ++i) for (int k = 0; k < 16; ++k) s[k] += v[16 * i + k];
  const double *solved = s, *raw = s + 4, *before = s + 8, *after = s + 12;
  if (raw[3] > 0 || after[3] > 0) return false;
  for (int k = 0; k < 3; ++k) {
    if (solved[3] > 0) {   // finish/colour_check.cpp
      const double a = solved[k] / solved[3], b = raw[k] / solved[3];
      if (!std::isfinite(a) || (b >= 0.002 * t.prm->clip && (a > 3.0 * b || a < b / 3.0))) return false;
    }
    const double m = std::max(1.0, before[3]);
    if (fin::LookBroke(before[k] / m, after[k] / m)) return false;
  }
  return true;
}
}  // namespace lkrv2

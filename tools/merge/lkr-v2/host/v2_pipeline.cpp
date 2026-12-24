// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>

#include "lkrl_image.h"
#include "v2_debug.h"
#include "v2_log.h"

namespace lkrv2 {
bool FinishTile(const lkrl::TileSolveArgs& a, std::vector<float>& z, std::vector<float>& wt, std::vector<float>* x_out);

namespace {
// Schedules with frame consistency weights: their rounds spread over the solve; no pull to the blurry start image (mu 0).
// 2026-12-22 speed: 7 Z + 1 M in place of 12 Z + 2 M. Over-relaxed steps (the coverage-normalised step converges below 2) reach the
// same solve, the last plain one damps their overshoot; the step after the restart is plain too. 184641 plate 0.94 -> 0.90 of Lite,
// s902 PSNR and ghosts as before, less checker.
// 1x: 3 Z, 2 weight rounds, no second motion step (it changed nothing after the block fit). 16 frames on the sensor's own grid
// determine the image well, more steps only sharpen past the truth (s902 at 1x: 43.50 -> 44.25 dB, false detail lower; real
// bursts: static sharpness 1.12 -> 1.07 of the reference, ghosts 0.50 -> 0.38 %).
// Everything else runs the model's own schedule. LKRV2_SCHED / LKRV2_ETA override.
struct Schedule { const char* steps; float eta[8]; };   // eta: step size of each Z, the last repeats
constexpr Schedule kConsistency[2] = {{"ZRZP", {1.0f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}},
                                      {"ZMZZRZRZRZZPZP", {1.0f, 1.8f, 1.8f, 1.8f, 1.8f, 1.0f, 1.9f, 1.0f}}};
constexpr float kConsistencyMu = 1e-6f;

bool SameExposure(const std::vector<float>& e) { return !std::any_of(e.begin(), e.end(), [](float v) { return std::fabs(v - 1.0f) > 1e-3f; }); }
}  // namespace

Pipeline::Pipeline(lkrl::Gpu& gpu, const Model& model, const std::string& model_base, int h, int w, int K, int k0, float noise_a, float noise_b, bool half)
    : state(gpu, model, h, w, K, k0, noise_a, noise_b, half), motion(state), camera(state, motion), reference_check(state), start_image(state, model_base),
      fine_align(state, camera, motion), seed_average(state, camera, motion), frame_check(state, camera, motion, reference_check, fine_pattern),
      bracket_check(state, camera, reference_check), motion_step(state, camera, motion), image_step(state, camera, reference_check, frame_check, seed_average),
      output_passes(state), post_chain(state) {}

bool Pipeline::WantsHalf(const Model& model, const lkrl::TileSolveArgs& a) {
  const Config& c = GetConfig();
  const lkrl::SolveParams& prm = *a.prm;
  bool half = c.half && c.scale[model.s - 1].cons.size() > 3 && prm.dump_prefix.empty() && a.gpu->storage16() && !prm.paper_parity &&
              c.schedule.find_first_not_of("ZMRP") == std::string::npos;
  for (float v : prm.exposure) half = half && prm.exposure[0] > 0 && std::fabs(v / prm.exposure[0] - 1.0f) <= 1e-3f;
  return half;
}

bool Pipeline::Step(Node& n) {
  if (!n.On(state)) return true;
  const bool ok = n.Run(state);
  laps_(n.name);
  return ok;
}

// Takes over Lite's tile: frames, motion, noise; decides which parts run on it.
void Pipeline::Setup(const lkrl::TileSolveArgs& a, std::vector<float>* out, std::vector<float>* weights) {
  TileState& t = state;
  const Config& cfg = t.cfg;
  const lkrl::SolveParams& prm = *a.prm;
  t.args = &a; t.prm = &prm; t.out = out; t.weights_out = weights;
  t.noise_a = float(prm.noise_a); t.noise_b = float(prm.noise_b);
  // data-weight level: one value per image (seam-free); the model says whether it was trained that way
  t.image_level = cfg.weight_level >= 0 ? cfg.weight_level : t.model.image_level ? prm.image_level : 0.0f;
  t.paper = prm.paper_parity;
  // Block CFA: the host steps read the Bayer view, as Lite's solver does (2026-12-19)
  t.bayer = (a.gpu->cfaShift() != 0 && prm.start_ref) ? prm.start_ref : a.frames;
  std::memcpy(motion.affine.map, a.p, size_t(a.K) * 24);

  // Exposure / reference exposure (Lite: frame 0 is the reference); all 1 for a same-exposure burst. With a held-out frame the exposures
  // have K + 1 entries, the held-out one last.
  t.exposure.assign(size_t(a.K), 1.0f);
  if (int(prm.exposure.size()) >= a.K && prm.exposure[0] > 0)
    for (int k = 0; k < a.K; ++k) t.exposure[size_t(k)] = prm.exposure[size_t(k)] / prm.exposure[0];
  t.SetExposure(t.exposure.data());
  // Lite HDR tiles are in reference units (x 1 / e_k) with clipped samples marked >= prm.clip (its HDR clip); v2 models each frame in its
  // own units (predicted = e_k x) with clipped = 1 (2026-12-15 fix: the gain was applied twice and the clip marks read as huge signal).
  const size_t n = size_t(a.h) * a.w;
  if (t.half) {   // equal exposures; the rounding (1.4e-4 near white) is far below the noise there
    __fp16* y = t.raw.as<__fp16>();
    for (size_t i = 0; i < n * size_t(a.K); ++i) y[i] = a.frames[i];
  } else if (SameExposure(t.exposure)) {
    std::memcpy(t.raw.map, a.frames, n * size_t(a.K) * 4);
  } else {
    for (int k = 0; k < a.K; ++k) {
      const float *src = a.frames + size_t(k) * n, ek = t.exposure[size_t(k)];
      float* dst = t.raw.as<float>() + size_t(k) * n;
      for (size_t i = 0; i < n; ++i) dst[i] = src[i] >= prm.clip ? 1.0f : std::min(src[i] * ek, 0.9999f);
    }
  }
  // Local motion from Lite's front end: 16 px blocks (parallax / wind / movers), 8 px blocks that move on their own (PatchSeedFine)
  motion.SetField(cfg.use_field && prm.local_init && prm.local_block == 16 ? prm.local_init : nullptr);
  motion.SetFine(cfg.use_fine && cfg.use_field && prm.local_fine && prm.local_block == 16 && !prm.holdout ? prm.local_fine : nullptr);

  // Clipped samples. Brackets, as Lite: the reference with its clipped samples filled by the shorter frames. Ordinary bursts: ClipFloorNode.
  t.filled.clear(); t.unfilled.clear(); t.lower.clear();
  if (t.hdr && cfg.bracket_fill && !t.paper)
    lkrl::HdrStart(a.frames, a.K, a.h, a.w, a.p, prm.exposure, prm.clip, t.noise_a, t.noise_b, &t.filled, &t.unfilled, &t.lower);
  t.any_clip = false;
  if (!t.hdr && cfg.clip_floor && !t.paper) {
    int ex = 0;   // the clip level as the fp16 frames see it (lkrl HalfRound: 11 significant bits)
    t.clip_level = std::ldexp(std::nearbyint(std::frexp(prm.clip, &ex) * 2048.0f) / 2048.0f, ex);
    t.any_clip = std::any_of(a.frames, a.frames + n, [&](float v) { return v >= t.clip_level; });
  }

  // Which parts run
  auto part = [&](int bit) { return !t.hdr || (cfg.bracket_parts & bit); };
  const float tolerance = std::max(prm.v2_gain[4], 0.1f);   // Lab: motion tolerance
  t.cons = t.opt.cons;
  for (size_t i = 3; i < t.cons.size(); ++i) t.cons[i] *= tolerance;
  t.mean_limit = t.opt.mean_limit * tolerance;
  t.pull = t.opt.pull;
  if (t.hdr || t.paper) { t.cons.clear(); t.pull = 0; }   // brackets keep their own tests
  t.consistency = t.cons.size() > 3;
  t.anchor = !t.opt.anchor.empty() && !t.paper && part(8);
  t.skip_clipped = t.hdr && t.anchor;
  t.spread = t.opt.spread && !t.paper && part(2);
  t.output_passes = part(1) ? t.opt.output_passes : 0;
  t.keep_image = !t.opt.grain.empty() && part(16) && !t.paper && !(cfg.top_cut && t.s == 2);
  robust_start = t.paper ? 0 : cfg.robust_start;
  seed_average.has_reference = false;
  // the reference view: brackets in v2 units (clip marks of Lite's tile would read as signal 14x white)
  start_image.view = t.hdr ? t.raw.as<float>() : (prm.start_ref ? prm.start_ref : a.frames);
}

bool Pipeline::Weights(bool robust) {
  if (state.consistency) return frame_check.Run(state);
  bracket_check.robust = robust;
  return bracket_check.Run(state);
}

bool Pipeline::Solve() {
  TileState& t = state;
  t.output_planar = false;
  frame_check.Begin(t);
  camera.residual_ready = false;
  motion.Build();
  t.gpu.copy(t.image, t.previous, t.ImageBytes()); image_step.SmoothedChanged();
  // Rejection from the first weights on (default since 2026-12-20, purple checkerboard ghost on 133623's road): without it the first Z steps
  // merge every frame, a mover in 16 of 20 frames went into the image between the reference's own samples, the self-check then passed and the
  // later passes could not pull it out.
  if (!Weights(robust_start == 2 || (robust_start == 1 && t.hdr))) return false;
  const bool own = !t.consistency || !t.cfg.schedule.empty();   // the model's schedule
  const Schedule& sc = kConsistency[t.s - 1];
  int iz = 0;
  for (char step : own ? t.model.toks : std::string(sc.steps)) {
    if (step == 'z') { ++iz; continue; }
    if (step == 'Z') {
      const size_t i = std::min(size_t(iz), t.model.mu.size() - 1);
      image_step.mu = t.consistency ? kConsistencyMu : t.model.mu[i];
      image_step.eta = !own && !t.cfg.own_eta ? sc.eta[std::min(iz, 7)] : t.model.eta[i];
      ++iz;
      if (!image_step.Run(t)) return false;
      // Short submissions: another context's frame (viewfinder) waits at most one step, not a third of the tile
      if (t.cfg.split) { if (!t.gpu.submit()) return false; t.gpu.begin(); }
    } else if (step == 'M') {
      if (!motion_step.Run(t) || !Weights(true)) return false;
    } else if (step == 'R') {
      if (!Weights(true)) return false;
    } else if (step == 'P') {
      t.gpu.copy(t.image, t.previous, t.ImageBytes()); image_step.SmoothedChanged();
    }
  }
  if (t.cfg.adjoint_test && !AdjointTest(t, motion)) return false;
  if (t.keep_image) {   // before the output passes use it as scratch
    if (!t.image_copy.ready()) t.image_copy.Alloc(t.gpu, t.ImageBytes(), true);
    t.gpu.copy(t.image, t.image_copy, t.ImageBytes());
  }
  if (output_passes.On(t) && !output_passes.Run(t)) return false;
  if (posted_ && !post_chain.Run(t)) return false;
  return t.gpu.submit();
}

bool Pipeline::Run(const lkrl::TileSolveArgs& a, std::vector<float>* out, std::vector<float>* weights, std::string* err) {
  TileState& t = state;
  StageClock clock;
  laps_.Start();
  auto fail = [&](const char* what) { if (err) *err = std::string("v2 ") + what + ": device error"; return false; };
  Setup(a, out, weights);
  camera.image_fresh = camera.reference_fresh = false;
  laps_("setup");
  clock(kStageSetup);
  if (!Step(start_image)) return fail("start image");
  if (t.anchor) reference_check.Begin(t, t.start.data(), t.opt.anchor.data());
  clock(kStageStart);
  posted_ = post_chain.On(t);
  bool finished = post_chain.Finishes(t);   // then none of the host steps below runs
  std::future<void> floors, kept;   // host steps that wait for nothing in the solve; their destructors join
  if (!finished && ring_floor_.On(t)) floors = std::async(std::launch::async, [&] { ring_floor_.Floors(t); });
  if (!Step(fine_pattern)) return fail("fine pattern");
  if (t.cfg.prof && !t.gpu.profiling()) t.gpu.profile(true);
  LogMotion(t);
  clock(kStageUpload);
  t.gpu.resetSets();
  t.gpu.begin();
  if (!Step(fine_align)) return fail("finelk");
  if (!Step(seed_average)) return fail("seed");
  clock(kStageSeed);
  DumpInputs(t, motion);
  output_passes.Begin(t);
  if (!Solve()) return fail("graph");
  laps_("solve");
  DumpTile(t, fine_align.moved);
  if (t.cfg.gate_log && t.anchor) LogReferenceCheck(t, reference_check);
  clock(kStageSolve);

  if (finished && post_chain.Good(t)) {
    const float* x = post_chain.result.as<float>();
    a.x_final->assign(x, x + 3 * size_t(t.H) * t.W);
    out->clear(); weights->clear();
    std::memcpy(a.p, motion.affine.map, size_t(a.K) * 24);
    if (t.cfg.residual_log) LogResidual(t);
    laps_("read_back");
    clock(kStageHost);
    return true;
  }
  if (finished) {   // something is wrong with this tile: all host steps, from the solve's output
    V2LOG("lkr-v2: tile check failed on the GPU, host steps\n");
    posted_ = false;
    if (ring_floor_.On(t)) ring_floor_.Floors(t);
  }
  out->resize(3 * size_t(t.H) * t.W);
  if (posted_) std::memcpy(out->data(), post_chain.result.map, out->size() * 4);
  else if (t.output_planar) std::memcpy(out->data(), t.previous.map, out->size() * 4);
  else t.ReadImage(t.previous, out->data());
  laps_("read_back");
  if (t.cfg.residual_log && !t.hdr) LogResidual(t);
  if (weights_out_.On(t)) kept = std::async(std::launch::async, [&] { weights_out_.Run(t); });   // reads GPU planes only, the steps below only `out`
  if (floors.valid()) floors.get();
  if (!posted_)
    for (Node* n : std::initializer_list<Node*>{&top_cut_, &shrink_, &contrast_, &grain_})
      if (!Step(*n)) return fail(n->name);
  for (Node* n : std::initializer_list<Node*>{&safety_, &clip_floor_, &ring_floor_})
    if (!Step(*n)) return fail(n->name);
  DumpOutput(t, motion);
  if (kept.valid()) kept.get();
  laps_("weights_out");
  std::memcpy(a.p, motion.affine.map, size_t(a.K) * 24);
  clock(kStageHost);
  // v2's own tile finishing (2026-12-19): the steps Lite ran on v2 tiles
  if (t.cfg.own_finish && a.x_final) {
    std::vector<float> none;
    if (!FinishTile(a, *out, weights ? *weights : none, a.x_final)) { if (err) *err = "v2 finish failed"; return false; }
  }
  return true;
}
}  // namespace lkrv2

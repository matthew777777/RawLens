// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R Lite v2 behind Lite's tile seam (lkrl::SetTileSolverHook): Lite's front end (tiling, noise fit, coarse / tile LK, block search) runs
// unchanged, every accepted tile is solved by v2_pipeline.cpp. Declined tiles (Lite solves them): no model for the scale, edges not a
// multiple of 16 (only crops smaller than a tile), brackets when the model does not take them.
//   LKRV2_MODEL=base[,base]   command line: model files <base>.txt + <base>.hgf.bin, one per scale; unset = the app's; lite / off = Lite's solver
//   LKRV2_SCHED, LKRV2_ETA    schedule and step sizes instead of the model's
//   LKRV2_TILE, LKRV2_TILE1   tile edge in sensor px at 2x, 1x (0 = Lite's own grid fit); LKRV2_BLOCK=0 = Quad / 4x4 CFA tiles go to Lite
// All other switches: v2_config.h.
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "lkrl_api.h"
#include "v2_log.h"
#include "v2_pipeline.h"

namespace lkrv2 {
namespace {
struct Installed {   // one model per output scale (2026-12-19: 1x got its own)
  Model model;
  std::string base;
  bool loaded = false;
};
Installed g_models[2];   // index scale - 1
bool g_installed = false;

// One pipeline per (Gpu, tile shape), kept while the worker's Gpu lives
struct Slot {
  lkrl::Gpu* gpu;
  int s, h, w, K;
  bool half;
  std::unique_ptr<Pipeline> pipeline;
};
std::mutex g_mu;   // guards the two below
std::vector<Slot*> g_slots;
std::map<const void*, std::string> g_prof;   // LKRV2_PROF, per worker
std::atomic<int> g_done{0}, g_declined{0};

// Some drivers offer half floats in buffers and then refuse the shaders that write them (Adreno 650, driver of 2025: "Unknown floating
// point rounding mode"). From the first refusal on, every tile of this process uses the full-float shaders.
std::atomic<bool> g_no_half{false};
void StopHalf() {
  if (!g_no_half.exchange(true)) V2LOG("lkr-v2: this driver refuses the half-float shaders, full floats from now on\n");
}

// Lite makes new Gpu objects for every merge. In the app the process lives on, so slots kept past their Gpu would leak the whole
// pipeline each time and could match a later Gpu at the same address (2026-12-17, from the Pixel 8 Pro memory log).
void DropSlots(const lkrl::Gpu* gpu) {
  std::vector<Slot*> gone;
  {
    std::lock_guard<std::mutex> lk(g_mu);
    for (size_t i = 0; i < g_slots.size();)
      if (g_slots[i]->gpu == gpu) { gone.push_back(g_slots[i]); g_slots.erase(g_slots.begin() + long(i)); } else ++i;
  }
  for (Slot* s : gone) delete s;
}

void DropSlot(const Pipeline* p) {
  std::unique_ptr<Slot> gone;
  std::lock_guard<std::mutex> lk(g_mu);
  for (size_t i = 0; i < g_slots.size(); ++i)
    if (g_slots[i]->pipeline.get() == p) { gone.reset(g_slots[i]); g_slots.erase(g_slots.begin() + long(i)); return; }
}

Pipeline& PipelineFor(const lkrl::TileSolveArgs& a, const Installed& m, bool half) {
  std::lock_guard<std::mutex> lk(g_mu);
  bool known = false;
  for (Slot* s : g_slots) {
    known = known || s->gpu == a.gpu;
    if (s->gpu == a.gpu && s->s == m.model.s && s->h == a.h && s->w == a.w && s->K == a.K && s->half == half) return *s->pipeline;
  }
  V2LOG("lkr-v2: new tile shape %dx%d K %d\n", a.w, a.h, a.K);
  a.gpu->lazyPipelines = true;   // the prewarm still builds them all, into the persistent cache
  auto s = std::make_unique<Slot>(Slot{a.gpu, m.model.s, a.h, a.w, a.K, half, nullptr});
  s->pipeline = std::make_unique<Pipeline>(*a.gpu, m.model, m.base, a.h, a.w, a.K, 0, float(a.prm->noise_a), float(a.prm->noise_b), half);
  if (!known) a.gpu->atDestroy([gpu = a.gpu] { DropSlots(gpu); });
  g_slots.push_back(s.release());
  return *g_slots.back()->pipeline;
}

bool Hook(const lkrl::TileSolveArgs& a, std::vector<float>* out, std::vector<float>* weights, bool* declined, std::string* err) {
  const lkrl::SolveParams& prm = *a.prm;
  float emin = 1, emax = 1;
  for (float e : prm.exposure) { emin = std::min(emin, e); emax = std::max(emax, e); }
  // Quad / 4x4 block CFA (Gpu::cfaShift): v2's GPU passes follow it (2026-12-19: Redmi 200 MP burst as Quad, 1x and 2x: same colour, less
  // noise than Lite, no tile steps)
  static const bool block_ok = !(std::getenv("LKRV2_BLOCK") && std::atoi(std::getenv("LKRV2_BLOCK")) == 0);
  const Installed* m = prm.s >= 1 && prm.s <= 2 ? &g_models[prm.s - 1] : nullptr;
  if (!m || !m->loaded || (a.h % 16) || (a.w % 16) || (emax > 1.4f * emin && !m->model.hdr) || !(emin > 0) || (a.gpu->cfaShift() != 0 && !block_ok)) {
    if (g_declined.fetch_add(1) == 0)
      V2LOG("lkr-v2: declined (s %d, model %s, tile %dx%d, exposure %.3g..%.3g, cfa block shift %d)\n", prm.s, m && m->loaded ? "loaded" : "missing", a.w, a.h,
            emin, emax, a.gpu->cfaShift());
    *declined = true;
    return false;
  }
  StageClock clock;
  bool half = !g_no_half && Pipeline::WantsHalf(m->model, a);
  for (;;) {
    const int refused = a.gpu->failed_pipelines;
    Pipeline& p = PipelineFor(a, *m, half);
    clock(kStageSlot);
    const bool ok = p.Run(a, out, weights, err);
    if (half && a.gpu->failed_pipelines > refused && a.gpu->ok()) {   // the same tile again in full floats
      StopHalf();
      DropSlot(&p);
      a.gpu->bad_pipe_ = false;
      if (err) err->clear();
      half = false;
      continue;
    }
    if (!ok) return false;
    if (GetConfig().prof) { std::lock_guard<std::mutex> lk(g_mu); g_prof[a.gpu] = p.state.Profile(); }
    break;
  }
  ++g_done;
  return true;
}

void Report() {
  for (const auto& q : g_prof) V2LOG("lkr-v2 gpu ms: %s\n", q.second.c_str());
  V2LOG("lkr-v2: %d tiles solved by v2, %d declined to Lite\n", int(g_done), int(g_declined));
  auto ms = [](Stage i) { return double(StageClock::Us(i)) / 1e3; };
  V2LOG("lkr-v2 tile ms (sum over workers): graph setup %.0f, view %.0f, start image CPU %.0f, upload %.0f, seed GPU %.0f, graph %.0f, read back %.0f\n",
        ms(kStageSlot), ms(kStageSetup), ms(kStageStart), ms(kStageUpload), ms(kStageSeed), ms(kStageSolve), ms(kStageHost));
}
}  // namespace

// Installs the hook, once per scale and process. base = the model files' common path.
bool Install(const char* base) {
  if (!base || !*base) return false;
  Model m;
  if (!LoadModel(base, m)) { V2LOG("lkr-v2: cannot load model %s\n", base); return false; }
  if (m.s < 1 || m.s > 2) { V2LOG("lkr-v2: model %s has scale %d (1 or 2 only)\n", base, m.s); return false; }
  Installed& slot = g_models[m.s - 1];
  if (slot.loaded) return true;
  if (const char* sc = std::getenv("LKRV2_SCHED")) m.toks = sc;
  if (const char* et = Opt("LKRV2_ETA", m.s)) {   // one value, or a list per Z step (the last one repeats)
    const std::vector<float> v = FloatList(et);
    if (!v.empty() && v[0] > 0) {
      m.eta.resize(std::max(m.eta.size(), v.size()));
      m.mu.resize(m.eta.size(), m.mu.empty() ? 0.0f : m.mu.back());
      for (size_t i = 0; i < m.eta.size(); ++i) m.eta[i] = v[std::min(i, v.size() - 1)];
    }
  }
  slot.model = std::move(m);
  slot.base = base;
  slot.loaded = true;
  const int s = slot.model.s;
  lkrl::SetTileSolverHook(&Hook);
  const char* te = std::getenv(s == 1 ? "LKRV2_TILE1" : "LKRV2_TILE");
  const int tile = te && *te ? std::atoi(te) : 640 / s;
  lkrl::SetTileSolverShape(s, tile, 16);
  V2LOG("lkr-v2: tile solver installed (s %d, schedule %s, tile %d)\n", s, slot.model.toks.c_str(), tile);
  if (!g_installed) std::atexit(Report);
  g_installed = true;
  return true;
}

// App start-up (LkrBridge.nativePrewarm): one small pipeline on the prewarm's Gpu creates every GPU pipeline, so they land in the
// persistent cache (first 2x merge after an install: 4.9 s -> 2.0 s on lapis, 2026-12-19). They do not depend on the tile size.
void Prewarm(lkrl::Gpu* gpu) {
  if (!g_installed || !gpu) return;
  for (const Installed& m : g_models) {
    if (!m.loaded) continue;
    try {
      { Pipeline p(*gpu, m.model, m.base, 64, 64, 2, 0, 1e-3f, 1e-5f, false); }
      if (gpu->storage16() && !g_no_half) {   // the half-float variants
        const int refused = gpu->failed_pipelines;
        { Pipeline p(*gpu, m.model, m.base, 64, 64, 2, 0, 1e-3f, 1e-5f, true); }
        if (gpu->failed_pipelines > refused) StopHalf();
      }
    } catch (...) {
    }
  }
}

// Command line form (lkrv2_full_run)
void InstallFromEnv() {
  // Default (2026-12-21, as the app): the app's v2 models at 2x and 1x. LKRV2_MODEL=lite (or off): Lite's own solver, the reference.
  const char* mv = std::getenv("LKRV2_MODEL");
  if (mv && (std::strcmp(mv, "lite") == 0 || std::strcmp(mv, "off") == 0)) return;
#ifdef LKRV2_APP_MODELS
  if (!mv || !*mv) mv = LKRV2_APP_MODELS "/lkr_v2," LKRV2_APP_MODELS "/lkr_v2_1x";
#endif
  if (!mv) return;
  const std::string list = mv;
  for (size_t p = 0; p <= list.size();) {
    const size_t q = std::min(list.find(',', p), list.size());
    Install(list.substr(p, q - p).c_str());
    p = q + 1;
  }
}
}  // namespace lkrv2

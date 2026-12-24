// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The tile solve alone (Pipeline::Solve), without Lite's front end and without the parts the hook switches on: the plain graph of
// python/lkr/v2/lite_model.py with the model's own schedule (image steps, motion steps, per-sample robust weights).
//   v2_tile check CASE MODEL           against Python: CASE from python/lkr/v2/export_tile_case.py, MODEL = the model files' common path
//   v2_tile bench MODEL [n] [K] [it]   timing on an n x n tile of random data
//   v2_tile frame MODEL [n] [K] [tiles] [workers]   throughput, each worker with its own Gpu, as Lite runs its tile workers
//   v2_tile tile PREFIX MODEL OUT [it]  replay a dumped real tile (LKRV2_DUMP_DIR), write x and the motion; timing
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "v2_pipeline.h"

namespace {
using namespace lkrv2;
// ---------------------------------------------------------------- check vs Python
// What the plain graph runs without; before the first GetConfig()
void PlainGraph(bool robust_from_start) {
  for (const char* off : {"LKRV2_LEGACY=1", "LKRV2_RBOX=0", "LKRV2_RS_K=0", "LKRV2_SPLIT=0"}) {
    const std::string s = off; const size_t e = s.find('=');
    setenv(s.substr(0, e).c_str(), s.c_str() + e + 1, 0);
  }
  if (!robust_from_start) setenv("LKRV2_ROB0", "0", 0);
}
void FillTile(Pipeline& p, const float* frames, const float* start, const float* affine) {   // v2 units, full floats
  TileState& t = p.state;
  std::memcpy(t.raw.map, frames, t.Samples() * 4);
  t.WriteImage(t.image, start);
  std::memcpy(p.motion.affine.map, affine, size_t(t.K) * 24);
}
const std::string kNoBase;   // the start image is given: no learned demosaic

int Check(const std::string& cbase, const std::string& mbase) {
  Model M;
  if (!LoadModel(mbase, M)) { std::printf("bad model %s\n", mbase.c_str()); return 2; }
  std::ifstream mt(cbase + ".meta");
  int h, w, s, K, blk, dx, dy, k0; double a, b;
  if (!(mt >> h >> w >> s >> K >> blk >> dx >> dy >> k0 >> a >> b) || s != M.s) { std::printf("bad case\n"); return 2; }
  std::string seed = "file"; double level = 0; int censor = 0;
  std::vector<float> ex(size_t(K), 1.0f);
  if (mt >> seed >> level >> censor) for (float& v : ex) mt >> v;
  M.censor = censor != 0;
  const size_t lr = size_t(K) * h * w, hr = 3 * size_t(s) * h * s * w;
  std::ifstream d(cbase + ".f32", std::ios::binary);
  auto rd = [&](size_t n) { std::vector<float> v(n); d.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4)); return v; };
  auto yv = rd(lr), p0 = rd(size_t(K) * 6), z0 = rd(hr), xn = rd(hr), pn = rd(size_t(K) * 6);
  rd(hr); rd(size_t(K) * 6);   // the result with the network prior v2 had until 2026-12-23
  if (!d) { std::printf("short case\n"); return 2; }
  std::vector<float> zavg;
  if (seed == "avg") { zavg = rd(hr); if (!d) { std::printf("short case (avg seed)\n"); return 2; } }
  int fails = 0;
  lkrl::Gpu g;
  if (!g.ok()) { std::printf("no GPU\n"); return 2; }
  g.setCfaBlock(blk == 4 ? 2 : (blk == 2 ? 1 : 0), dx, dy);
  Pipeline G(g, M, kNoBase, h, w, K, k0, float(a), float(b), false);
  TileState& t = G.state;
  G.robust_start = 0;   // lite_model.py: no robust weights before the first motion step (the app's default is robust from the start)
  double zm = 0; for (float v : z0) zm += v;
  t.mean = float(std::max(zm / double(hr), 1e-4));
  FillTile(G, yv.data(), z0.data(), p0.data());
  t.image_level = float(level);
  t.SetExposure(ex.data());
  g.begin();
  if (seed == "avg") {
    if (!G.seed_average.Run(t)) { std::printf("device error (seed)\n"); return 3; }
    std::vector<float> zg(hr); t.ReadImage(t.image, zg.data());
    double es = 0, ss = 0;
    for (size_t i = 0; i < hr; ++i) { es = std::max(es, double(std::abs(zg[i] - zavg[i]))); ss = std::max(ss, double(std::abs(zavg[i]))); }
    const bool sok = es / ss < 2e-4;
    fails += !sok;
    std::printf("avg seed: max|d|/max %.2e  %s\n", es / ss, sok ? "PASS" : "FAIL");
  }
  if (!G.Solve()) { std::printf("device error\n"); return 3; }
  std::vector<float> xg(hr); t.ReadImage(t.previous, xg.data());
  const float* pm = G.motion.affine.as<float>();
  double e = 0, sc = 0, se = 0;
  for (size_t i = 0; i < hr; ++i) { e = std::max(e, double(std::abs(xg[i] - xn[i]))); sc = std::max(sc, double(std::abs(xn[i]))); se += std::pow(xg[i] - xn[i], 2); }
  double ep = 0; for (size_t i = 0; i < pn.size(); ++i) ep = std::max(ep, double(std::abs(pm[i] - pn[i])) * (i % 3 == 2 ? 1.0 : double(std::max(h, w))));
  const double rrms = std::sqrt(se / double(hr)) / std::max(t.mean, 1e-6f);
  const bool ok = e / sc < 2e-4 && ep < 2e-3;   // fp32 vs fp32, the order of sums differs
  fails += !ok;
  std::printf("solve: x max|d|/max %.2e  rms/m %.2e  motion max px %.2e  %s\n", e / sc, rrms, ep, ok ? "PASS" : "FAIL");
  return fails ? 1 : 0;
}

// production path of one tile: the avg seed (when the model has it) on top of the start image, then the schedule
bool OneTile(Pipeline& G) {
  if (G.state.model.seed_average && !G.seed_average.Run(G.state)) return false;
  return G.Solve();
}
void BenchField(Pipeline& G, int n, int K) {   // smooth +-0.5 px local field, as Lite's front end gives
  if (std::getenv("V2_NOFIELD")) return;
  const int nb = (n + 15) / 16;
  std::vector<float> f(size_t(K) * nb * nb * 2, 0.0f);
  for (int k = 1; k < K; ++k) for (int by = 0; by < nb; ++by) for (int bx = 0; bx < nb; ++bx) {
    float* q = &f[((size_t(k) * nb + by) * nb + bx) * 2];
    q[0] = 0.5f * std::sin(0.7f * bx + k); q[1] = 0.5f * std::cos(0.6f * by + 2 * k);
  }
  G.motion.SetField(f.data());
}

int Replay(const std::string& pre, const std::string& mbase, const std::string& out, int iters) {
  Model M;
  if (!LoadModel(mbase, M)) { std::printf("bad model\n"); return 2; }
  std::ifstream t(pre + "-v2in.txt");
  int h, w, s, K, fl; double a, b, wl, m;
  if (!(t >> h >> w >> s >> K >> a >> b >> wl >> m >> fl) || s != M.s) { std::printf("bad tile %s\n", pre.c_str()); return 2; }
  std::vector<float> e(size_t(K), 1.0f);
  for (float& v : e) t >> v;
  auto rd = [&](const char* tag, size_t n) {
    std::vector<float> v(n);
    std::ifstream f(pre + "-" + tag, std::ios::binary); f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4));
    if (!f) { std::printf("short %s\n", tag); std::exit(2); }
    return v;
  };
  const size_t lr = size_t(K) * h * w, hr = 3 * size_t(s) * h * s * w;
  auto y = rd("v2y.f32", lr), p = rd("v2p0.f32", size_t(K) * 6), z0 = rd("v2z0.f32", hr);
  std::vector<float> f;
  if (fl) f = rd("v2fld.f32", size_t(K) * ((w + 15) / 16) * ((h + 15) / 16) * 2);
  lkrl::Gpu g;
  if (!g.ok()) return 2;
  Pipeline G(g, M, kNoBase, h, w, K, 0, float(a), float(b), false);
  G.robust_start = GetConfig().robust_start;
  G.state.mean = float(m); G.state.image_level = float(wl);
  G.state.SetExposure(e.data());
  G.motion.SetField(fl ? f.data() : nullptr);
  std::vector<double> ms;
  for (int it = 0; it <= iters; ++it) {
    FillTile(G, y.data(), z0.data(), p.data());
    g.resetSets(); g.profile(it == iters && it > 0);
    const auto t0 = std::chrono::steady_clock::now();
    g.begin();
    if (std::getenv("V2_RESEED") && !G.seed_average.Run(G.state)) return 3;   // seed on top of the dumped seed: same input for every build
    if (!G.Solve()) { std::printf("device error\n"); return 3; }
    if (it) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::ofstream o(out, std::ios::binary);
  std::vector<float> xg(hr); G.state.ReadImage(G.state.previous, xg.data());
  o.write(reinterpret_cast<const char*>(xg.data()), std::streamsize(hr * 4));
  o.write(static_cast<const char*>(G.motion.affine.map), std::streamsize(size_t(K) * 24));
  if (!ms.empty()) { std::sort(ms.begin(), ms.end()); std::printf("%dx%d K %d: median %.2f ms\n%s\n", w, h, K, ms[ms.size() / 2], G.state.Profile().c_str()); }
  return o ? 0 : 4;
}

int Bench(const std::string& mbase, int n, int K, int iters) {
  Model M;
  if (!LoadModel(mbase, M)) { std::printf("bad model\n"); return 2; }
  n -= n % 16;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> U(0.05f, 0.4f), T(-2.f, 2.f);
  lkrl::Gpu g;
  if (!g.ok()) return 2;
  const int H = M.s * n;
  std::vector<float> z0(3 * size_t(H) * H), y(size_t(K) * n * n), p(size_t(K) * 6);
  for (auto& v : z0) v = U(rng);
  for (auto& v : y) v = U(rng);
  for (int k = 0; k < K; ++k) { float t0 = k ? T(rng) : 0, t1 = k ? T(rng) : 0; float q[6] = {1, 0, t0, 0, 1, t1}; std::memcpy(&p[size_t(k) * 6], q, 24); }
  Pipeline G(g, M, kNoBase, n, n, K, 0, 1e-3f, 1e-6f, false);
  G.robust_start = GetConfig().robust_start; G.state.mean = 0.2f;
  BenchField(G, n, K);
  std::vector<double> ms;
  for (int it = 0; it <= iters; ++it) {
    FillTile(G, y.data(), z0.data(), p.data());
    g.resetSets();   // sets live until reset: one graph's worth per run
    g.profile(it == iters);
    auto t0 = std::chrono::steady_clock::now();
    g.begin();
    if (!OneTile(G)) { std::printf("device error\n"); return 3; }
    if (it) ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  std::printf("tile %d LR (s %d, HR %d), K %d, schedule %s: wall median %.2f ms (min %.2f, max %.2f), dispatches %llu\n", n, M.s, H, K,
              M.toks.c_str(), ms[ms.size() / 2], ms.front(), ms.back(), (unsigned long long)g.dispatches());
  std::printf("%s\n", G.state.Profile().c_str());
  return 0;
}
// Throughput: `workers` threads, each its own Gpu + Graph (+ NPU model), `tiles` tiles in total (a frame's worth),
// the way LK-R Lite runs its tile workers.
int Throughput(const std::string& mbase, int n, int K, int tiles, int workers) {
  Model M;
  if (!LoadModel(mbase, M)) { std::printf("bad model\n"); return 2; }
  n -= n % 16;
  const int H = M.s * n;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> U(0.05f, 0.4f), T(-2.f, 2.f);
  std::vector<float> z0(3 * size_t(H) * H), y(size_t(K) * n * n), p(size_t(K) * 6);
  for (auto& v : z0) v = U(rng);
  for (auto& v : y) v = U(rng);
  for (int k = 0; k < K; ++k) { float t0 = k ? T(rng) : 0, t1 = k ? T(rng) : 0; float q[6] = {1, 0, t0, 0, 1, t1}; std::memcpy(&p[size_t(k) * 6], q, 24); }
  std::atomic<int> next{0}, fails{0}, ready{0};
  std::atomic<bool> go{false};
  auto work = [&] {
    lkrl::Gpu g;
    if (!g.ok()) { ++fails; ++ready; return; }
    Pipeline G(g, M, kNoBase, n, n, K, 0, 1e-3f, 1e-6f, false);
    G.robust_start = GetConfig().robust_start; G.state.mean = 0.2f;
    BenchField(G, n, K);
    auto one = [&]() {
      FillTile(G, y.data(), z0.data(), p.data());
      g.resetSets(); g.begin();
      return OneTile(G);
    };
    if (!one()) ++fails;   // warm-up (pipelines, first NPU run)
    ++ready;
    while (!go) std::this_thread::yield();
    while (next.fetch_add(1) < tiles) if (!one()) ++fails;
  };
  std::vector<std::thread> th;
  for (int i = 0; i < workers; ++i) th.emplace_back(work);
  while (ready < workers) std::this_thread::yield();
  const auto t0 = std::chrono::steady_clock::now();
  go = true;
  for (auto& t : th) t.join();
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("throughput: %d tiles of %d LR (s %d), K %d, %d worker(s): %.0f ms total, %.1f ms/tile, fails %d\n", tiles, n, M.s, K, workers, ms,
              ms / tiles, int(fails));
  return fails ? 3 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  PlainGraph(argc < 2 || std::string(argv[1]) != "check");
  if (argc >= 4 && std::string(argv[1]) == "check") return Check(argv[2], argv[3]);
  if (argc >= 3 && std::string(argv[1]) == "frame")   // frame MODEL n K tiles workers
    return Throughput(argv[2], argc > 3 ? std::atoi(argv[3]) : 320, argc > 4 ? std::atoi(argv[4]) : 8, argc > 5 ? std::atoi(argv[5]) : 35,
                      argc > 6 ? std::atoi(argv[6]) : 2);
  if (argc >= 5 && std::string(argv[1]) == "tile") return Replay(argv[2], argv[3], argv[4], argc > 5 ? std::atoi(argv[5]) : 0);
  if (argc >= 3 && std::string(argv[1]) == "bench")
    return Bench(argv[2], argc > 3 ? std::atoi(argv[3]) : 320, argc > 4 ? std::atoi(argv[4]) : 8, argc > 5 ? std::atoi(argv[5]) : 10);
  std::printf("usage: v2_tile check CASE MODEL | bench MODEL [n] [K] [iters]\n");
  return 1;
}

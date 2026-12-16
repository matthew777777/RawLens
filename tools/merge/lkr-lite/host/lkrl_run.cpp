// SPDX-License-Identifier: Apache-2.0
// LK-R Lite desktop runner.
//   lkrl_run --trace PREFIX OUT.f32 [--schedule GGGJGGJ] [--guide 2] [--gmode 1] [--damp D] [--mhc M]
//            [--notch R] [--gnw 1] [--profile 1] [--repeat N]   (negative --damp / --mhc: by scale)
//            [--audit-prefix PATH] [--data-steps N] [--estimate-affine] [--fine-local]
// --trace: inputs from an LK-R solver trace (LKR_TRACE_PREFIX=... lkr_full_run): normalised
// frames, initial affine and local motion, noise fit and robust settings from _meta.txt, so
// Lite and LK-R are compared on identical inputs. OUT.f32: z, 3 x H x W planar float32.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lkrl_gpu.h"
#include "lkrl_host.h"
#include "lkrl_solver.h"

static bool readF32(const std::string& path, std::vector<float>* v, size_t count) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  v->resize(count);
  const size_t n = std::fread(v->data(), 4, count, f);
  const bool exact = n == count && std::fgetc(f) == EOF && !std::ferror(f);
  std::fclose(f);
  return exact;
}

int main(int argc, char** argv) {
  std::string trace, out, schedule, audit_prefix;
  bool profile = false;
  bool estimate_affine = false;
  bool fine_local = false;
  int repeat = 1, gnw = 1, gmode = 1;
  float guide = 2.0f, damp = -1.0f;
  float mhc = -1.0f;
  float data_steps = 24.0f;
  int notch = 0, covr = -1;
  bool dct_prior = false, no_prior = false;
  int audit_chroma = -1; bool audit_network = false;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--trace" && i + 2 < argc) { trace = argv[++i]; out = argv[++i]; }
    else if (k == "--audit-prefix" && i + 1 < argc) audit_prefix = argv[++i];
    else if (k == "--chroma-from-avg" && i + 1 < argc) audit_chroma = std::atoi(argv[++i]);
    else if (k == "--network") audit_network = true;
    else if (k == "--no-prior") no_prior = true;
    else if (k == "--prior") {
      if (i + 1 >= argc || (std::string(argv[i + 1]) != "0" && std::string(argv[i + 1]) != "1")) {
        std::fprintf(stderr, "--prior requires 0 or 1\n"); return 2;
      }
      dct_prior = std::string(argv[++i]) == "1";
    }
    else if (k == "--schedule" && i + 1 < argc) schedule = argv[++i];
    else if (k == "--profile" && i + 1 < argc) profile = std::atoi(argv[++i]) != 0;
    else if (k == "--estimate-affine") estimate_affine = true;
    else if (k == "--fine-local") fine_local = true;
    else if (k == "--gnw" && i + 1 < argc) gnw = std::atoi(argv[++i]);
    else if (k == "--guide" && i + 1 < argc) guide = float(std::atof(argv[++i]));
    else if (k == "--gmode" && i + 1 < argc) gmode = std::atoi(argv[++i]);
    else if (k == "--damp" && i + 1 < argc) damp = float(std::atof(argv[++i]));
    else if (k == "--mhc" && i + 1 < argc) mhc = float(std::atof(argv[++i]));
    else if (k == "--data-steps" && i + 1 < argc) {
      data_steps = float(std::atof(argv[++i]));
      if (!std::isfinite(data_steps) || data_steps < 0.0f) return 2;
    }
    else if (k == "--notch" && i + 1 < argc) notch = std::atoi(argv[++i]);
    else if (k == "--covr" && i + 1 < argc) covr = std::atoi(argv[++i]);
    else if (k == "--repeat" && i + 1 < argc) repeat = std::atoi(argv[++i]);
    else { std::fprintf(stderr, "unknown argument %s\n", k.c_str()); return 2; }
  }
  if (trace.empty()) {
    std::fprintf(stderr, "usage: lkrl_run --trace PREFIX OUT.f32 [--schedule S] [--prior 0|1] [--profile 1] [--repeat N] [--audit-prefix PATH] [--data-steps N] [--estimate-affine] [--fine-local]\n");
    return 2;
  }
  std::map<std::string, std::string> meta;
  {
    std::ifstream f(trace + "_meta.txt");
    std::string tok;
    while (f >> tok) {
      const size_t e = tok.find('=');
      if (e != std::string::npos) meta[tok.substr(0, e)] = tok.substr(e + 1);
    }
  }
  if (meta.empty()) { std::fprintf(stderr, "no %s_meta.txt\n", trace.c_str()); return 1; }
  auto num = [&](const char* k) { return std::atof(meta[k].c_str()); };
  const int K = int(num("K")), h = int(num("h")), w = int(num("w")), H = int(num("H"));
  const int nb = ((w + 15) / 16) * ((h + 15) / 16);
  lkrl::LiteParams prm;
  prm.s = H / h;
  prm.schedule = schedule;
  prm.debug_prefix = audit_prefix;
  if (audit_chroma >= 0) prm.chroma_from_avg = audit_chroma;
  prm.prior_gpu = audit_network;
  if (meta.count("exposure")) {
    std::istringstream ss(meta["exposure"]); std::string tok;
    while (std::getline(ss, tok, ',')) {
      float e = float(std::atof(tok.c_str()));
      if (!(e > 0) || !std::isfinite(e)) return 2;
      prm.exposure.push_back(e);
    }
    if (int(prm.exposure.size()) != K || prm.exposure[0] != 1.0f) return 2;
  }
  prm.noise_a = float(num("a")); prm.noise_b = float(num("b"));
  // Older PC traces omit these fields. Keep Lite's defaults for missing
  // values, especially clip, since a zero threshold rejects the burst.
  if (meta.count("clip")) prm.clip = float(num("clip"));
  if (meta.count("robust_k")) prm.robust_k = float(num("robust_k"));
  if (meta.count("robust_tau")) prm.robust_tau = float(num("robust_tau"));
  if (auto it = meta.find("wb"); it != meta.end()) {
    float r, g, b;
    if (std::sscanf(it->second.c_str(), "%f,%f,%f", &r, &g, &b) != 3 ||
        !std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r <= 0 || g <= 0 || b <= 0) {
      std::fprintf(stderr, "invalid white balance in trace metadata\n");
      return 1;
    }
    prm.wb[0] = r; prm.wb[1] = g; prm.wb[2] = b;
  }
  prm.profile = profile;
  prm.gn_weights = gnw;
  prm.guide = guide;
  prm.jacobi_damp = damp;
  prm.mhc_mix = mhc;
  prm.lkr_steps = data_steps;
  prm.start_notch = notch;
  prm.cov_smooth = covr;
  prm.guide_mode = gmode;
  dct_prior = dct_prior && !no_prior;
  prm.dct = dct_prior;
  // Match the full-frame default: final sigma is the fitted noise at middle grey,
  // with the default prior gain of 0.35.
  prm.dct_sigma = 0.35f * std::sqrt(std::max(0.0f, 0.18f * prm.noise_a + prm.noise_b));
  std::vector<float> frames, p0, d0, fine;
  if (!readF32(trace + "_frames.f32", &frames, size_t(K) * h * w) ||
      !readF32(trace + "_motion_initial.f32", &p0, size_t(K) * 6) ||
      !readF32(trace + "_local_initial.f32", &d0, size_t(K) * nb * 2)) {
    std::fprintf(stderr, "trace files missing\n");
    return 1;
  }
  if (fine_local) {
    const size_t count = size_t(K) * ((h + 7) / 8) * ((w + 7) / 8) * 2;
    if (!readF32(trace + "_local_fine.f32", &fine, count)) {
      std::fprintf(stderr, "invalid fine motion trace\n");
      return 1;
    }
    prm.local_fine = fine.data();
  }
  if (estimate_affine) {
    if (h < 8 || w < 8 || h % 2 || w % 2) {
      std::fprintf(stderr, "affine initialization needs even dimensions of at least 8 pixels\n");
      return 2;
    }
    const int gh = h / 2, gw = w / 2;
    std::vector<float> grey(size_t(K) * gh * gw);
    for (int k = 0; k < K; ++k)
      for (int y = 0; y < gh; ++y)
        for (int x = 0; x < gw; ++x) {
          const float* a = frames.data() + (size_t(k) * h + 2 * y) * w + 2 * x;
          grey[(size_t(k) * gh + y) * gw + x] = 0.25f * (a[0] + a[1] + a[w] + a[w + 1]);
        }
    const auto reference = lkrl::LkPrepare(grey.data(), gh, gw, 2);
    for (int k = 1; k < K; ++k) {
      auto affine = lkrl::LkAffine(reference, grey.data() + size_t(k) * gh * gw, 30);
      affine[2] *= 2;
      affine[5] *= 2;
      for (int i = 0; i < 6; ++i) p0[size_t(k) * 6 + i] = float(affine[i]);
    }
  }
  lkrl::Gpu gpu;
  if (!gpu.ok()) { std::fprintf(stderr, "no Vulkan device\n"); return 1; }
  lkrl::LiteSolver solver(&gpu);
  std::vector<float> z, x, noise_scale;
  lkrl::LiteStats st;
  std::string err;
  std::vector<float> p, d;
  for (int it = 0; it < repeat; ++it) {
    p = p0; d = d0;
    if (!solver.solve(frames.data(), K, h, w, p, d, prm, &z, &st, &err, &noise_scale, nullptr, nullptr, dct_prior ? &x : nullptr)) {
      std::fprintf(stderr, "solve failed: %s\n", err.c_str());
      return 1;
    }
    std::printf("lite %dx K=%d %dx%d schedule %s: %.1f ms (host %.1f ms, %d submits)\n", prm.s, K, w, h,
                schedule.c_str(), st.ms_total, st.ms_host, st.submits);
    std::printf("prior %s: %d calls, %.1f ms\n", dct_prior ? "dct" : "none", st.prior_calls, st.ms_prior);
  }
  if (profile) std::printf("%s\n", st.profile.c_str());
  if (dct_prior) z = std::move(x);
  FILE* f = std::fopen(out.c_str(), "wb");
  if (!f || std::fwrite(z.data(), 4, z.size(), f) != z.size()) return 1;
  std::fclose(f);
  f = std::fopen((out + ".motion").c_str(), "wb");   // final affine K x 6, then local K x nb x 2
  if (f) { std::fwrite(p.data(), 4, p.size(), f); std::fwrite(d.data(), 4, d.size(), f); std::fclose(f); }
  return 0;
}

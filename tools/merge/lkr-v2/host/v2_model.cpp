// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_model.h"

#include <fstream>

#include "v2_log.h"

namespace lkrv2 {
bool LoadModel(const std::string& base, Model& M) {
  std::ifstream t(base + ".txt");
  std::string key, sched;
  if (!(t >> key >> sched) || key != "schedule") return false;
  for (char c : sched) if (c != '|') M.toks.push_back(c);
  auto vec = [&](const char* k, std::vector<float>& v) {
    std::string kk; int n; if (!(t >> kk >> n) || kk != k) return false;
    v.resize(size_t(n)); for (float& x : v) t >> x; return bool(t);
  };
  int nl, unused;
  std::vector<float> network;   // alpha, gamma: of the network prior v2 had until 2026-12-23
  if (!(t >> key >> M.s >> key >> unused >> key >> unused >> key >> M.robust_k)) return false;
  if (!vec("mu", M.mu) || !vec("eta", M.eta) || !vec("alpha", network) || !vec("gamma", network)) return false;
  if (!(t >> key >> nl) || key != "layers") return false;
  std::string bad = nl > 0 ? "a network prior" : M.toks.find_first_not_of("ZzMRP") != std::string::npos ? "schedule " + M.toks : "";
  std::string line, seed = "bilinear";
  while (bad.empty() && t >> key) {
    std::string v;
    if (key == "seed") t >> seed;
    else if (key == "wlevel") { t >> v; M.image_level = v == "image"; }
    else if (key == "censor") { t >> v; M.censor = v == "1"; }
    else if (key == "hdr") { t >> v; M.hdr = v == "1"; }
    else if (key == "rej") bad = "a rejection network";
    else std::getline(t, line);   // lk, lowlock, field: read by the research model only
  }
  if (bad.empty() && seed != "avg" && seed != "rcd") bad = "start image " + seed;
  if (!bad.empty()) { V2LOG("lkr-v2: %s: %s is not supported any more (removed 2026-12-23)\n", base.c_str(), bad.c_str()); return false; }
  M.seed_average = seed == "avg";
  return true;
}
}  // namespace lkrv2

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Wall time, summed over tiles and workers, printed at exit: StageClock = the coarse stages (always), SubLaps = every step (LKRV2_LAPS=1).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
namespace lkrv2 {
enum Stage { kStageSlot, kStageSetup, kStageStart, kStageUpload, kStageSeed, kStageSolve, kStageHost, kStages };
struct StageClock {
  static std::atomic<long long>& Us(int i) { static std::atomic<long long> us[kStages]; return us[i]; }
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void operator()(Stage i) {
    const auto n = std::chrono::steady_clock::now();
    Us(i) += std::chrono::duration_cast<std::chrono::microseconds>(n - t).count();
    t = n;
  }
};
struct SubLaps {
  static bool on() { static const bool v = std::getenv("LKRV2_LAPS") != nullptr; return v; }
  std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
  void Start() { t = std::chrono::steady_clock::now(); }
  void operator()(const char* name) {
    if (!on()) return;
    static std::mutex mu;
    static auto* sum = [] {
      auto* m = new std::map<std::string, double>;
      std::atexit([] { std::string r; for (const auto& q : *slot()) { char b[96]; std::snprintf(b, sizeof(b), " %s %.0f", q.first.c_str(), q.second); r += b; } std::fprintf(stderr, "lkr-v2 laps ms:%s\n", r.c_str()); });
      *slotp() = m;
      return m;
    }();
    const auto n = std::chrono::steady_clock::now();
    { std::lock_guard<std::mutex> l(mu); (*sum)[name] += std::chrono::duration<double, std::milli>(n - t).count(); }
    t = std::chrono::steady_clock::now();
  }
 private:
  static std::map<std::string, double>** slotp() { static std::map<std::string, double>* p = nullptr; return &p; }
  static std::map<std::string, double>* slot() { return *slotp(); }
};
}  // namespace lkrv2

// SPDX-License-Identifier: Apache-2.0
// Input: int32 K followed by K 128² real-valued guides (float32).
// Output: (K-1) circular correlation planes (float32).
#include "lkrl_phase.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::fprintf(stderr, "usage: lkrl_phase_probe guides.bin output [--windowed|--ranked]\n");
    return 2;
  }
  const bool windowed = argc == 4 && std::string(argv[3]) == "--windowed";
  const bool ranked = argc == 4 && std::string(argv[3]) == "--ranked";
  if (argc == 4 && !windowed && !ranked) return 2;
  std::ifstream input(argv[1], std::ios::binary);
  int32_t frames = 0;
  if (!input.read(reinterpret_cast<char*>(&frames), sizeof(frames)) || frames < 2 || frames > 32)
    return 2;
  std::vector<float> guide(size_t(frames) * lkrl::PhaseSearch::kPixels);
  if (!input.read(reinterpret_cast<char*>(guide.data()), guide.size() * 4) ||
      input.peek() != EOF) return 2;

  lkrl::Gpu gpu;
  lkrl::PhaseSearch phase(gpu, uint32_t(frames));
  if (!phase.prepare(guide.data(), windowed) || !phase.dispatch()) return 1;
  constexpr int repeats = 20;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i) if (!phase.dispatch()) return 1;
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count() / repeats;

  std::ofstream out(argv[2], ranked ? std::ios::out : std::ios::binary);
  if (ranked) {
    std::vector<std::vector<lkrl::PhasePeak>> peaks;
    const auto rankStart = std::chrono::steady_clock::now();
    phase.rank(guide.data(), &peaks);
    const double rankMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - rankStart).count();
    for (size_t k = 0; k < peaks.size(); ++k)
      for (const auto& peak : peaks[k])
        out << k + 1 << ' ' << peak.x << ' ' << peak.y << ' ' << peak.cost << '\n';
    std::printf("Photometric ranking: %.3f ms per burst\n", rankMs);
  } else {
    std::vector<float> scores;
    phase.read(&scores);
    out.write(reinterpret_cast<const char*>(scores.data()), scores.size() * 4);
  }
  std::printf("%s, %d guides, %.3f ms per burst (%d warm runs)\n",
              gpu.info().c_str(), frames, ms, repeats);
  return out ? 0 : 1;
}

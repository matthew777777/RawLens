// SPDX-License-Identifier: Apache-2.0
#include "lkrl_gpu.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {
// Input: these 32 bytes, normalized reference quads, spline coefficients,
// then reference-to-moving flow in Bayer-cell pixels for each hypothesis.
struct Push {
  int32_t w, h, hypotheses, reserved;
  float invScale[4];
};
static_assert(sizeof(Push) == 32);

bool load(std::ifstream& f, lkrl::Buffer& b) {
  return b.map && bool(f.read(static_cast<char*>(b.map), b.bytes));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: lkrl_model_probe model_cost.spv input.bin costs.f32\n");
    return 2;
  }
  std::ifstream shader(argv[1], std::ios::binary | std::ios::ate);
  if (!shader || shader.tellg() <= 0 || shader.tellg() % 4 != 0) return 2;
  std::vector<uint32_t> spv(size_t(shader.tellg()) / 4);
  shader.seekg(0);
  if (!shader.read(reinterpret_cast<char*>(spv.data()), spv.size() * 4)) return 2;

  Push pc{};
  std::ifstream source(argv[2], std::ios::binary);
  if (!source.read(reinterpret_cast<char*>(&pc), sizeof(pc)) ||
      pc.w < 2 || pc.h < 2 || pc.w > 4096 || pc.h > 4096 ||
      pc.hypotheses < 1 || pc.hypotheses > 8) return 2;
  lkrl::Gpu gpu;
  if (!gpu.ok()) return 1;
  auto kernel = gpu.pipeline(spv.data(), spv.size() * 4, 4, sizeof(pc));
  if (!kernel.pipe) return 1;
  const size_t area = size_t(pc.w) * pc.h, entries = area * pc.hypotheses;
  auto ref = gpu.alloc(area * 16);
  auto coeff = gpu.alloc(area * 16);
  auto flow = gpu.alloc(entries * 8);
  auto cost = gpu.alloc(entries * 4, true);
  if (!load(source, ref) || !load(source, coeff) || !load(source, flow) ||
      !cost.map || source.peek() != EOF) return 1;

  const auto set = gpu.set(kernel, {&ref, &coeff, &flow, &cost});
  const auto run = [&] {
    gpu.begin();
    gpu.dispatch(kernel, set, &pc, (pc.w + 7) / 8, (pc.h + 7) / 8, pc.hypotheses);
    return gpu.submit();
  };
  if (!run()) return 1;
  gpu.profile(true);
  constexpr int runs = 20;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < runs; ++i) if (!run()) return 1;
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count() / runs;
  std::ofstream output(argv[3], std::ios::binary);
  output.write(static_cast<char*>(cost.map), cost.bytes);
  std::printf("%s, %dx%d cells, %d hypotheses, %.3f ms (%d warm runs)\n",
              gpu.info().c_str(), pc.w, pc.h, pc.hypotheses, ms, runs);
  std::printf("GPU timestamp sum: %s\n", gpu.profileReport().c_str());
  for (auto* b : {&ref, &coeff, &flow, &cost}) gpu.free(*b);
  gpu.destroy(kernel);
  return output ? 0 : 1;
}

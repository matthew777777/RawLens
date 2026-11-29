// SPDX-License-Identifier: Apache-2.0
// Headless benchmark for two residual updates and motion-aware smoothing.
// Input: little-endian int32 width/height, RGBA32F features (ref, moving), RG32F flow.
#include "lkrl_gpu.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {
struct Push {
  int32_t w, h, mode;
  float radius;
  int32_t step;
};

std::vector<uint32_t> readShader(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f || f.tellg() <= 0 || f.tellg() % 4 != 0) return {};
  std::vector<uint32_t> words(static_cast<size_t>(f.tellg()) / 4);
  f.seekg(0);
  if (!f.read(reinterpret_cast<char*>(words.data()), words.size() * 4)) return {};
  return words;
}

bool readBuffer(std::ifstream& input, lkrl::Buffer& b) {
  return b.map && bool(input.read(static_cast<char*>(b.map), b.bytes));
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) {
    std::fprintf(stderr, "usage: lkrl_refine_probe spv-dir input.bin output.f32 [2|4]\n");
    return 2;
  }
  std::ifstream input(argv[2], std::ios::binary);
  Push p{};
  const std::string step = argc == 5 ? argv[4] : "2";
  if (step != "2" && step != "4") return 2;
  p.step = step == "4" ? 4 : 2;
  if (!input.read(reinterpret_cast<char*>(&p.w), 2 * sizeof(int32_t)) ||
      p.w < 16 || p.h < 16 || p.w > 4096 || p.h > 4096 || (p.w % p.step || p.h % p.step)) {
    std::fprintf(stderr, "input dimensions must be in [16,4096] and divisible by the sample step\n");
    return 2;
  }

  lkrl::Gpu gpu;
  if (!gpu.ok()) return 1;
  const auto load = [&](const char* name, uint32_t bindings) {
    auto code = readShader(std::string(argv[1]) + "/" + name + ".spv");
    return code.empty() ? lkrl::Pipeline{} :
        gpu.pipeline(code.data(), code.size() * 4, bindings, sizeof(Push));
  };
  auto cost = load("cost", 4);
  auto blur = load("blur", 3);
  auto update = load("update", 3);
  if (!cost.pipe || !blur.pipe || !update.pipe) return 1;
  const size_t area = size_t(p.w) * p.h;
  auto ref = gpu.alloc(area * 16);
  auto mov = gpu.alloc(area * 16);
  auto initial = gpu.alloc(area * 8);
  auto flowA = gpu.alloc(area * 8, true);
  auto flowB = gpu.alloc(area * 8);
  const int w = p.w / p.step, hgt = p.h / p.step;
  const size_t costBytes = size_t(w) * hgt * 9 * 4;
  auto rawCost = gpu.alloc(costBytes);
  auto tempCost = gpu.alloc(costBytes);
  auto weights = gpu.alloc(29 * 4);
  if (!readBuffer(input, ref) || !readBuffer(input, mov) || !readBuffer(input, initial) ||
      input.peek() != EOF || !flowA.map || !flowB.map || !rawCost.map || !tempCost.map || !weights.map) {
    std::fprintf(stderr, "input data or GPU buffer allocation failed\n");
    return 1;
  }
  double normalization = 0.0;
  const double sigma = 14.0 / p.step;
  const int radius = 56 / p.step;
  for (int d = 0; d <= radius; ++d) {
    const double weight = std::exp(-0.5 * d * d / (sigma * sigma));
    weights.as<float>()[d] = float(weight);
    normalization += (d == 0 ? 1 : 2) * weight;
  }
  for (int d = 0; d <= radius; ++d) weights.as<float>()[d] /= float(normalization);
  const auto c0 = gpu.set(cost, {&ref, &mov, &initial, &rawCost});
  const auto c1 = gpu.set(cost, {&ref, &mov, &flowA, &rawCost});
  const auto h = gpu.set(blur, {&rawCost, &tempCost, &weights});
  const auto v = gpu.set(blur, {&tempCost, &rawCost, &weights});
  const auto u0 = gpu.set(update, {&rawCost, &initial, &flowA});
  const auto u1 = gpu.set(update, {&rawCost, &flowA, &flowB});
  const auto sm = gpu.set(update, {&rawCost, &flowB, &flowA});
  const auto run = [&] {
    gpu.begin();
    for (int i = 0; i < 2; ++i) {
      p.radius = i == 0 ? .35f : .225f;
      gpu.dispatch(cost, i == 0 ? c0 : c1, &p, (w + 7) / 8, (hgt + 7) / 8, 9);
      p.mode = 0;
      gpu.dispatch(blur, h, &p, (w + 15) / 16, (hgt + 3) / 4, 9);
      p.mode = 1;
      gpu.dispatch(blur, v, &p, (w + 15) / 16, (hgt + 3) / 4, 9);
      p.mode = 0;
      gpu.dispatch(update, i == 0 ? u0 : u1, &p, (p.w + 7) / 8, (p.h + 7) / 8);
    }
    p.mode = 1;
    gpu.dispatch(update, sm, &p, (p.w + 7) / 8, (p.h + 7) / 8);
    return gpu.submit();
  };
  if (!run()) return 1;
  gpu.profile(true);
  constexpr int repeats = 10;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeats; ++i) if (!run()) return 1;
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count() / repeats;
  std::ofstream output(argv[3], std::ios::binary);
  output.write(static_cast<char*>(flowA.map), flowA.bytes);
  std::printf("%s, %dx%d Bayer cells, cost step %d, %.3f ms per frame pair (%d warm runs)\n",
              gpu.info().c_str(), p.w, p.h, p.step, ms, repeats);
  std::printf("profile sum (ms, cost / blur / update pipeline IDs): %s\n", gpu.profileReport().c_str());
  for (auto* b : {&ref, &mov, &initial, &flowA, &flowB, &rawCost, &tempCost, &weights}) gpu.free(*b);
  for (auto* q : {&cost, &blur, &update}) gpu.destroy(*q);
  return output ? 0 : 1;
}

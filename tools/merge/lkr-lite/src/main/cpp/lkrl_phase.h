// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "lkrl_gpu.h"

#include <cstdint>
#include <vector>

namespace lkrl {

struct PhasePeak {
  float x, y;  // ref-to-moving displacement in guide pixels
  float cost;
};

// Fixed-size batched phase correlation. Output planes use circular indexing;
// a peak at (dx, dy) means that moving(u + d) matches reference(u).
// The caller provides a dedicated context for this stage. Construction and
// destruction delimit its descriptor sets, so benchmark runs can reuse them.
class PhaseSearch {
 public:
  static constexpr uint32_t kSide = 128;
  static constexpr uint32_t kPixels = kSide * kSide;

  PhaseSearch(Gpu& gpu, uint32_t count);
  ~PhaseSearch();
  PhaseSearch(const PhaseSearch&) = delete;
  PhaseSearch& operator=(const PhaseSearch&) = delete;

  // Guides are contiguous real-valued intensity images. Set windowed only
  // when the caller has already removed DC and applied the Hann window.
  bool prepare(const float* guides, bool windowed = false);
  bool dispatch();
  void read(std::vector<float>* correlations) const;
  // Select distinct phase peaks and rank them using the unwindowed guides.
  // Each frame gets up to six alternatives, best photometric fit first.
  void rank(const float* guides, std::vector<std::vector<PhasePeak>>* candidates) const;
  // The cost rank() uses, for frame k (>= 1) at any guide displacement (inf outside +-19 px).
  static float cost_at(const float* guides, uint32_t k, float dx, float dy);

 private:
  Gpu& gpu_;
  uint32_t count_;
  Pipeline fft_{}, cross_{};
  Buffer image_{}, a_{}, b_{}, product_{}, result_{}, weights_{};
  VkDescriptorSet row_{}, col_{}, mul_{}, irow_{}, icol_{};
  bool ready_ = false;
  bool hasInput_ = false;
  bool hasResult_ = false;
};

}  // namespace lkrl

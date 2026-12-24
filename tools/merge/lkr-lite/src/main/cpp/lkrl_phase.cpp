// SPDX-License-Identifier: Apache-2.0
#include "lkrl_phase.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <thread>

namespace lkrl {
namespace {
const uint32_t kFftSpv[] = {
#include "phase_fft.inc"
};
const uint32_t kCrossSpv[] = {
#include "phase_cross.inc"
};
constexpr double kPi = 3.14159265358979323846;
}  // namespace

PhaseSearch::PhaseSearch(Gpu& gpu, uint32_t count) : gpu_(gpu), count_(count) {
  if (!gpu.ok() || count < 2 || count > 32) return;
  fft_ = gpu.pipeline(kFftSpv, sizeof(kFftSpv), 3, 4);
  cross_ = gpu.pipeline(kCrossSpv, sizeof(kCrossSpv), 2, 0);
  if (!fft_.made() || !cross_.made()) return;

  const size_t bytes = size_t(count) * kPixels * 8;
  image_ = gpu.alloc(bytes);
  a_ = gpu.alloc(bytes);
  b_ = gpu.alloc(bytes);
  const size_t correlationBytes = size_t(count - 1) * kPixels * 8;
  product_ = gpu.alloc(correlationBytes);
  result_ = gpu.alloc(correlationBytes, true);
  weights_ = gpu.alloc(kSide / 2 * 8);
  if (!image_.map || !a_.map || !b_.map || !product_.map || !result_.map || !weights_.map) return;
  for (uint32_t i = 0; i < kSide / 2; ++i) {
    const double angle = -2.0 * kPi * i / kSide;
    weights_.as<float>()[2 * i] = float(std::cos(angle));
    weights_.as<float>()[2 * i + 1] = float(std::sin(angle));
  }
  row_ = gpu.set(fft_, {&image_, &a_, &weights_});
  col_ = gpu.set(fft_, {&a_, &b_, &weights_});
  mul_ = gpu.set(cross_, {&b_, &product_});
  irow_ = gpu.set(fft_, {&product_, &a_, &weights_});
  icol_ = gpu.set(fft_, {&a_, &result_, &weights_});
  ready_ = row_ && col_ && mul_ && irow_ && icol_;
}

PhaseSearch::~PhaseSearch() {
  if (!gpu_.ok()) return;
  if (row_) gpu_.resetSets();
  for (auto* buffer : {&image_, &a_, &b_, &product_, &result_, &weights_}) gpu_.free(*buffer);
  gpu_.destroy(fft_);
  gpu_.destroy(cross_);
}

bool PhaseSearch::prepare(const float* guides, bool windowed) {
  hasInput_ = hasResult_ = false;
  if (!ready_ || !guides) return false;
  std::array<float, kSide> window{};
  for (uint32_t i = 0; i < kSide; ++i)
    window[i] = float(.5 - .5 * std::cos(2.0 * kPi * i / (kSide - 1)));
  float* pairs = image_.as<float>();
  for (uint32_t k = 0; k < count_; ++k) {
    const float* guide = guides + size_t(k) * kPixels;
    double sum = 0.0;
    for (uint32_t i = 0; i < kPixels; ++i) {
      if (!std::isfinite(guide[i])) return false;
      sum += guide[i];
    }
    const float mean = float(sum / kPixels);
    for (uint32_t y = 0; y < kSide; ++y) {
      for (uint32_t x = 0; x < kSide; ++x) {
        const float v = guide[y * kSide + x];
        *pairs++ = windowed ? v : (v - mean) * window[x] * window[y];
        *pairs++ = 0.0f;
      }
    }
  }
  return hasInput_ = true;
}

bool PhaseSearch::dispatch() {
  if (!hasInput_) return false;
  const uint32_t comparisons = count_ - 1;
  const int32_t forward = 0, inverse = 1;
  gpu_.begin();
  gpu_.dispatch(fft_, row_, &forward, kSide, count_);
  gpu_.dispatch(fft_, col_, &forward, kSide, count_);
  gpu_.dispatch(cross_, mul_, nullptr, kPixels / 64, comparisons);
  gpu_.dispatch(fft_, irow_, &inverse, kSide, comparisons);
  gpu_.dispatch(fft_, icol_, &inverse, kSide, comparisons);
  return hasResult_ = gpu_.submit();
}

void PhaseSearch::read(std::vector<float>* correlations) const {
  correlations->clear();
  if (!hasResult_) return;
  correlations->resize(size_t(count_ - 1) * kPixels);
  for (size_t i = 0; i < correlations->size(); ++i)
    (*correlations)[i] = result_.as<float>()[2 * i];
}

// Robust photometric misfit of moving(u + d) against reference(u) on the 128 px guides: the 80th percentile of the
// absolute, median-debiased error on a staggered sparse grid inside a 20 px margin. |d| must stay within 19 px.
float PhaseGuideCost(const float* guides, const float* moving, float dx, float dy, std::vector<float>& error) {
  constexpr int side = int(PhaseSearch::kSide), margin = 20;
  error.clear();
  error.reserve(size_t((side - 2 * margin) / 2) * ((side - 2 * margin) / 2));
  const int ix = int(std::floor(dx)), iy = int(std::floor(dy));
  const float fx = dx - ix, fy = dy - iy;
  // Stagger alternate rows so the sparse samples do not repeat one
  // column phase across the whole overlap.
  for (int y = margin; y < side - margin; y += 2) {
    const float* top = moving + (y + iy) * side + ix;
    const float* bottom = top + side;
    const float* ref = guides + y * side;
    const int first = margin + ((y - margin) / 2 & 1);
    for (int x = first; x < side - margin; x += 2) {
      const float a = top[x] + fx * (top[x + 1] - top[x]);
      const float b = bottom[x] + fx * (bottom[x + 1] - bottom[x]);
      const float e = ref[x] - (a + fy * (b - a));
      error.push_back(e);
    }
  }
  auto mid = error.begin() + error.size() / 2;
  std::nth_element(error.begin(), mid, error.end());
  const float bias = *mid;
  for (float& e : error) e = std::abs(e - bias);
  auto q = error.begin() + error.size() * 4 / 5;
  std::nth_element(error.begin(), q, error.end());
  return *q;
}

float PhaseSearch::cost_at(const float* guides, uint32_t k, float dx, float dy) {
  if (!guides || k == 0 || !(std::abs(dx) <= 19.0f && std::abs(dy) <= 19.0f)) return std::numeric_limits<float>::infinity();
  std::vector<float> error;
  return PhaseGuideCost(guides, guides + size_t(k) * kPixels, dx, dy, error);
}

void PhaseSearch::rank(const float* guides, std::vector<std::vector<PhasePeak>>* candidates) const {
  candidates->clear();
  if (!hasResult_ || !guides) return;
  candidates->resize(count_ - 1);
  constexpr int side = int(kSide), search = 18, margin = 20;
  constexpr size_t nPeaks = 6;
  auto rank_frame = [&](uint32_t k) {
    std::vector<float> error;
    const int samples = (side - 2 * margin) / 2;
    error.reserve(size_t(samples) * samples);
    const auto cost = [&](const float* moving, float dx, float dy) { return PhaseGuideCost(guides, moving, dx, dy, error); };
    const float* plane = result_.as<float>() + size_t(k - 1) * kPixels * 2;
    const auto corr = [&](int x, int y) {
      return plane[2 * (((y + side) % side) * side + (x + side) % side)];
    };
    std::vector<PhasePeak> peaks;
    for (int y = -search; y <= search; ++y) {
      for (int x = -search; x <= search; ++x) {
        const float center = corr(x, y);
        if (!(center > 0.0f)) continue;
        bool best = true;
        for (int dy = -2; dy <= 2 && best; ++dy)
          for (int dx = -2; dx <= 2; ++dx)
            if (corr(x + dx, y + dy) > center) { best = false; break; }
        if (best) peaks.push_back({float(x), float(y), -center});
      }
    }
    const size_t count = std::min(nPeaks, peaks.size());
    std::partial_sort(peaks.begin(), peaks.begin() + count, peaks.end(),
                      [](const auto& a, const auto& b) { return a.cost < b.cost; });
    peaks.resize(count);
    if (peaks.empty()) peaks.push_back({0, 0, 0});
    const float* moving = guides + size_t(k) * kPixels;
    for (auto& peak : peaks) {
      PhasePeak best{peak.x, peak.y, std::numeric_limits<float>::infinity()};
      for (float dy : {-.5f, 0.0f, .5f}) {
        for (float dx : {-.5f, 0.0f, .5f}) {
          const float x = peak.x + dx, y = peak.y + dy;
          const float value = cost(moving, x, y);
          if (value < best.cost) best = {x, y, value};
        }
      }
      peak = best;
    }
    std::sort(peaks.begin(), peaks.end(), [](const auto& a, const auto& b) { return a.cost < b.cost; });
    (*candidates)[k - 1] = std::move(peaks);
  };
  const uint32_t workers = std::min({count_ - 1, 4u, std::max(1u, std::thread::hardware_concurrency() / 2)});
  auto rank_group = [&](uint32_t first) {
    for (uint32_t k = first; k < count_; k += workers) rank_frame(k);
  };
  std::vector<std::thread> pool;
  for (uint32_t first = 2; first <= workers; ++first) pool.emplace_back(rank_group, first);
  rank_group(1);
  for (auto& thread : pool) thread.join();
}

}  // namespace lkrl

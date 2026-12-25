// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Finished part of the running merge's tiles, for a progress display.
// The finished-tile count as progress follows RawLUX R1.0 (github.com/koboltzz/RawLUX).
#pragma once
#include <atomic>
#include <cstddef>

namespace lkrl {

// 0..100 while tiles are being solved, -1 otherwise. One merge runs at a time.
inline std::atomic<int>& tile_progress() {
  static std::atomic<int> percent{-1};
  return percent;
}

// Set from any thread: the running merge returns "cancelled" at its next tile. The app clears it before a merge.
inline std::atomic<bool>& merge_stop() {
  static std::atomic<bool> stop{false};
  return stop;
}

struct TileProgressScope {
  TileProgressScope() { tile_progress().store(0, std::memory_order_relaxed); }
  ~TileProgressScope() { tile_progress().store(-1, std::memory_order_relaxed); }
  static void done(size_t tiles, size_t all) {
    if (all) tile_progress().store(int(100 * tiles / all), std::memory_order_relaxed);
  }
};

}  // namespace lkrl

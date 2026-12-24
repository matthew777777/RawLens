// SPDX-License-Identifier: Apache-2.0
// Shutter priority over a running merge. From RawLUX R1.0 (github.com/koboltzz/RawLUX,
// x9u_capture.h, Apache-2.0), renamed for RawLens.
//
// While a photo is being captured, tile workers wait at the next tile boundary; work already on the
// GPU finishes. The deadline ends a wait whose capture never reported its end. Callers must hold no
// lock at a checkpoint. The merge result does not depend on it.
#pragma once
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace lkrl {
class CaptureGate final {
  using Clock = std::chrono::steady_clock;
  std::mutex guard_;
  std::condition_variable changed_;
  int64_t serial_ = 0, active_ = 0;
  Clock::time_point deadline_;

 public:
  int64_t begin(std::chrono::milliseconds timeout = std::chrono::milliseconds(6000)) {
    std::lock_guard<std::mutex> l(guard_);
    deadline_ = Clock::now() + timeout;
    active_ = ++serial_;
    changed_.notify_all();
    return active_;
  }
  // A token of an older capture must not release a newer one.
  void finish(int64_t token) {
    std::lock_guard<std::mutex> l(guard_);
    if (token != active_) return;
    active_ = 0;
    changed_.notify_all();
  }
  void checkpoint() {
    std::unique_lock<std::mutex> l(guard_);
    while (active_) {
      const auto expiry = deadline_;
      if (Clock::now() >= expiry) { active_ = 0; changed_.notify_all(); break; }
      changed_.wait_until(l, expiry);
    }
  }
};
inline CaptureGate& capture_gate() { static CaptureGate shared; return shared; }
}  // namespace lkrl

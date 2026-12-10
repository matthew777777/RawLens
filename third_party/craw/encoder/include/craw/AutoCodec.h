// SPDX-License-Identifier: Apache-2.0
// CRAW Auto: measure this device once, then pick the lossless codec with the
// smallest files that it can encode in time.
//
//   auto speeds = craw::measureCodecSpeeds(workers);         // at startup, off the UI thread
//   uint8_t id  = craw::chooseCodec(speeds, width, height, fps);
//
// Speed is in megapixels (million sensor samples) per second. It hardly depends
// on the frame size, frame rate or scene, so one measurement serves every mode.
#pragma once

#include <cstdint>
#include <vector>

namespace craw {

struct CodecSpeed {
    uint8_t id = 0;
    double mpPerSecond = 0;  // all workers together
};

// Share of the measured speed that a recording may use. A recorder should also
// watch its queue and switch frames to kDefaultCodec when it fills: heat and
// other work can slow the device below any measurement.
constexpr double kAutoLoad = 0.8;

// Encodes a synthetic frame with every lossless codec of kCodecs, on `workers`
// threads with one frame each: 3 x `milliseconds` of warm-up, then `milliseconds`
// per codec. Blocks for that long, 0.75 s by default; needs about 12 MB per worker. Use the worker count
// of the recorder, and call it from a thread with the recorder's priority: the
// workers inherit it.
std::vector<CodecSpeed> measureCodecSpeeds(unsigned workers, unsigned milliseconds = 150);

// The megapixels per second a recording produces.
constexpr double requiredMpPerSecond(uint32_t width, uint32_t height, double fps) {
    return double(width) * height * fps / 1e6;
}

// The smallest-file codec whose speed x `load` covers the recording, else the
// fastest one. kDefaultCodec when nothing was measured.
uint8_t chooseCodec(const std::vector<CodecSpeed>& speeds, uint32_t width, uint32_t height, double fps,
                    double load = kAutoLoad);

}  // namespace craw

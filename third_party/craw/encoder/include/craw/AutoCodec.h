// SPDX-License-Identifier: Apache-2.0
// CRAW Auto: measure this device once, then pick the lossless codec with the
// smallest files that it can encode in time.
//
//   if (craw::lowEndPhone(socModel)) id = craw::kDefaultCodec;   // no measurement needed
//   auto speeds = craw::measureCodecSpeeds(workers);             // at startup, off the UI thread
//   uint8_t id  = craw::chooseCodec(speeds, width, height, fps);
//   ... in each encode worker of a codec 5 recording: craw::pinToFastCores();
//
// Speed is in megapixels (million sensor samples) per second. It hardly depends
// on the frame size, frame rate or scene, so one measurement serves every mode.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace craw {

struct CodecSpeed {
    uint8_t id = 0;
    double mpPerSecond = 0;  // all workers together
};

// Share of the measured speed that a recording may use: the camera, the
// viewfinder, storage and heat take the rest. A recorder should also switch
// frames to kDefaultCodec when its queue fills, or when the average encode time
// passes 70 % of (workers / fps): a camera short of processor time leaves out
// frames long before the queue fills.
constexpr double kAutoLoad = 0.65;

// The cores for codec 5, from one relative speed per core (Linux cpu_capacity):
// all but the slowest group, when that group is much slower than the next one.
// A codec 5 frame takes several times longer on such an efficiency core and holds
// back every frame after it. A single prime core never stands alone: the
// middle cores count as fast too. Empty when `capacity` is empty or has zeros.
std::vector<unsigned> fastCores(const std::vector<long>& capacity);

// fastCores() of this device; empty when the system does not tell.
const std::vector<unsigned>& deviceFastCores();

// Restricts the calling thread to deviceFastCores(). Cheap after the first call
// on a thread. Without effect when they are unknown or are all cores.
void pinToFastCores();

// Phones that should record codec 3 at every size: fewer than four fast cores,
// or a chip that is known not to sustain codec 5 next to its camera. `socModel`
// is Android's Build.SOC_MODEL; letter case is ignored, empty = unknown.
bool lowEndPhone(const std::vector<unsigned>& fast, std::string_view socModel);
bool lowEndPhone(std::string_view socModel);  // this device

// Encodes a synthetic frame with every lossless codec of kCodecs, on `workers`
// threads with one frame each: 3 x `milliseconds` of warm-up, then `milliseconds`
// per codec. Blocks for that long, 0.75 s by default; needs about 12 MB per worker. Use the worker count
// of the recorder, and call it from a thread with the recorder's priority: the
// workers inherit it. They run on the fast cores, like those of a codec 5 recording.
std::vector<CodecSpeed> measureCodecSpeeds(unsigned workers, unsigned milliseconds = 150);

// The megapixels per second a recording produces.
constexpr double requiredMpPerSecond(uint32_t width, uint32_t height, double fps) {
    return double(width) * height * fps / 1e6;
}

// A phone whose slower codec does not reach this speed is low-end: it records with
// the fastest codec at every size.
constexpr double kMinAutoSpeed = 500;

// The smallest-file codec that reaches kMinAutoSpeed and whose speed x `load`
// covers the recording, else the fastest one. kDefaultCodec when nothing was
// measured. For phones that are not lowEndPhone().
uint8_t chooseCodec(const std::vector<CodecSpeed>& speeds, uint32_t width, uint32_t height, double fps,
                    double load = kAutoLoad);

}  // namespace craw

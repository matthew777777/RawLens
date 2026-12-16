// SPDX-License-Identifier: Apache-2.0
//
// Encoder for .CRAW frame payloads: 1 Balanced, 2 Live v1 — Legacy,
// 3 Live, 4 Compact — Offline, 5 Dense (all lossless), 6 Live VL (visually lossless). Names do not imply a universal speed/size ordering.
// Wire format: CinematicRAWStudio-Spec/SPEC.md section 3.
#pragma once

#include <craw/CodecNames.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace craw {

// RGB (SPEC 3.8): a W x H RGB image stored as a 2W x 2H cell frame, cells
// (0,0)=R, (0,1)=G, (1,0)=B, (1,1)=0. Codecs 2 to 5.
#ifndef CRAW_CFA_DEFINED
#define CRAW_CFA_DEFINED
enum class Cfa : uint8_t { RGGB = 0, GRBG = 1, GBRG = 2, BGGR = 3, RGB = 4 };
#endif

// Sensor noise in sample units: variance(x) = readVar + gain * (x - black).
// readVar includes the converter's own rounding noise.
struct NoiseModel {
    double gain = 0, readVar = 0;
};

// Codec 6: samples at or above `level` are rounded to multiples of `step`.
struct StepKnot {
    uint16_t level, step;
};
constexpr int kMaxStepKnots = 63;

struct FrameDesc {
    uint32_t width = 0;      // even
    uint32_t height = 0;     // even
    uint8_t bitDepth = 10;   // 1..16, every sample < 2^bitDepth
    Cfa cfa = Cfa::RGGB;
    uint16_t tile = 128;     // tile edge in plane samples
    uint16_t riceInit = 0;   // 0 = default noise class for bitDepth (codecs 1 and 5)
    // Use 3, 5 or 6 for new recordings; 1, 2 and 4 are deprecated (craw/CodecNames.h).
    // 1 = CRAW Balanced — Legacy (CRAW-Fast; block-adaptive Rice),
    // 2 = CRAW Live v1 — Legacy (left prediction, fixed-width block packing),
    // 3 = CRAW Live (legacy Live v2; 4-neighbour prediction, fixed packing),
    // 4 = CRAW Compact — Legacy (tile predictor search + explicit Rice; desktop only),
    // 5 = CRAW Dense (cross-plane least-squares prediction, contextual Rice; the smallest
    //     files, at about the encode cost of codec 1),
    // 6 = CRAW Live VL (visually lossless: noise-scaled rounding, block-adaptive Rice).
    uint8_t codec = 1;
    // Store a CRC32C of the raw samples in the frame header. The container's
    // per-chunk CRC32C covers the payload either way; turning this off saves a
    // full pass over the frame (live capture).
    bool frameCrc = true;
    // Codec 3 only: search patched (PFOR) blocks. ~0.2-0.5 % smaller files for
    // about twice the encode time; off for live capture.
    bool pfor = false;
    // Codec 6 only; fill with setNoiseSteps(). No knots = lossless. Blocks that
    // reach `white` (0 = 2^bitDepth - 1) are kept exact, so clipping survives.
    uint16_t white = 0;
    uint8_t stepCount = 0;
    StepKnot steps[kMaxStepKnots] = {};
};

// Codec 6: rounding step = quality * noise sigma at each level, at least 1.
// quality 1 = visually lossless default; 1.5 = smaller. Use a MEASURED model:
// phone SENSOR_NOISE_PROFILE values can overstate noise several times at low ISO.
// An invalid model or quality <= 0 leaves the frame lossless.
void setNoiseSteps(FrameDesc& d, const NoiseModel& model, double black, uint16_t white, double quality = 1.0);

// Measures the noise of one frame (about one encode's time; once a second is
// plenty while recording). Texture can bias it high, so combine it with the
// camera's calibrated gain for the ISO and use the LOWER of the two.
// Returns false, leaving `out` alone, when the frame has no usable flat areas
// or is smaller than about 1.5 megapixels.
// `hotPixels` (optional): `hotCount` x, y pairs of untrusted pixels (SPEC 2.2:
// mosaic samples, or RGB pixels for Cfa::RGB); blocks holding one are skipped.
bool estimateNoise(const uint16_t* raw, size_t strideSamples, const FrameDesc& desc, double black, uint16_t white,
                   NoiseModel& out, const uint32_t* hotPixels = nullptr, size_t hotCount = 0);

// SPEC 2.1 noise model object for frame or META JSON, the same in every cell:
// {"read_var":R,"gain":G,"black":B,"source":"..."}. `source` is "measured",
// "estimated" or "platform". Store the model a codec 6 step table came from
// in the frame's "noise_model" (see craw::jsonWithMember in craw/Writer.h).
// Empty for a negative or non-finite model.
std::string noiseModelJson(const NoiseModel& model, double black, const char* source);

// SPEC 2.1 iso_table: models measured at several ISOs, `iso` strictly increasing.
struct IsoNoiseEntry {
    double iso = 0;
    NoiseModel model;
};
// How read variance is interpolated between entries; gain is linear in ISO
// either way. ReadVarIso2 ("gain_iso_read_iso2") follows iso^2, as the
// Android noise modeler predicts; readers without it fall back to Linear.
enum class IsoInterpolation : uint8_t { Linear, ReadVarIso2 };

// The model a reader evaluates from the table at `iso`: interpolated between
// the two nearest entries, the end entry outside the table. False, leaving
// `out` alone, for an empty or unsorted table, a negative or non-finite value,
// or a non-finite `iso`.
bool noiseAtIso(const IsoNoiseEntry* entries, size_t count, double iso, IsoInterpolation interpolation,
                NoiseModel& out);

// The table as a SPEC 2.1 noise model object for META "sensor.noise_model",
// the same in every cell; "interpolation" is written only for ReadVarIso2.
// Empty for a table noiseAtIso() would reject.
std::string isoTableJson(const IsoNoiseEntry* entries, size_t count, double black, const char* source,
                         IsoInterpolation interpolation);

uint16_t defaultRiceInit(uint8_t bitDepth);

// Encodes one Bayer frame of `height` rows, `strideSamples` uint16 apart.
// `threads` > 1 encodes tiles in parallel; output is identical either way.
// `out` is cleared first and its capacity reused.
// Throws std::invalid_argument on bad geometry or out-of-range samples.
void encodeFrame(const uint16_t* raw, size_t strideSamples, const FrameDesc& desc,
                 std::vector<uint8_t>& out, unsigned threads = 1);

// Same, into caller memory (e.g. a pooled direct buffer); returns the payload
// size. Throws std::length_error when `capacity` is too small.
size_t encodeFrame(const uint16_t* raw, size_t strideSamples, const FrameDesc& desc,
                   uint8_t* dst, size_t capacity, unsigned threads = 1);

}  // namespace craw

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
// Highlight recovery with a small network (HlNet, tools/models/highlight).
//
// The network sees the whole photo as at most 256 x 256 blocks and says, for the clipped pixels of each block, what colour they have
// (log R - G, log B - G, white-balanced), one slope, and how far a fully clipped core rises above its rim. It never paints pixels:
// a fixed rule rebuilds each clipped channel from the channels of the same pixel that survived, so all detail is measured detail.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace rawlens::highlight {

class Net;

/** Weights from tools/models/highlight/export.py; null when the bytes are not one. */
std::shared_ptr<const Net> load(const uint8_t* data, size_t bytes);

struct Result {
    bool changed = false;     // false: nothing near the clip level, the image is untouched
    float white = 1.f;        // level that holds all but 0.01 % of the samples, >= 1 (same units as the input)
    float msStats = 0, msNet = 0, msApply = 0;
};

/** Interleaved camera RGB in place. [clip]: sensor clip in the image's units; [wb]: white-balance gains, G = 1. */
Result recoverRgb(const Net& net, float* rgb, int width, int height, const float wb[3], float clip, int threads);

/**
 * Bayer plane in place. [cell]: colour (0 R, 1 G, 2 B) of the 2 x 2 sites in raster order. [clipped] (may be null): one bit per site,
 * row by row from bit 0, which replaces the test against [clip]; only those sites change.
 */
Result recoverBayer(const Net& net, float* cfa, int width, int height, const int cell[4], const float wb[3], float clip,
                    const uint64_t* clipped, int threads);

/** The network's answer alone, for a shader that rebuilds the pixels (shaders/raw/highlight_net.glsl). */
struct Guide {
    int width = 0, height = 0, block = 0;     // blocks, and sensor pixels per block
    std::vector<float> rgba;                  // log R - G, log B - G, slope, dome; empty: nothing clipped
};
/** 16-bit sensor codes; [black] per site of the 2 x 2 cell, clip = 1 after black and white. */
Guide look(const Net& net, const uint16_t* raw, int strideSamples, int width, int height, const float black[4], float white,
           const int cell[4], const float wb[3], float clip, int threads);

}  // namespace rawlens::highlight

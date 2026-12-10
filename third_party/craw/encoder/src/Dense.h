// SPDX-License-Identifier: Apache-2.0
// Codec 5, CRAW Dense (SPEC 3.10). Internal to the encoder.
#pragma once

#include <cstddef>
#include <cstdint>

namespace craw::detail {

struct DenseTile {
    const uint16_t* raw;  // top-left sample of the whole frame
    size_t stride;        // samples
    int bitDepth, cfa;
    uint32_t riceInit;
    uint32_t tx, ty, tw, th;  // plane-space rectangle
};

// Upper bound of denseEncodeTile's output, including vector-store slack.
size_t denseBound(uint32_t tw, uint32_t th);

// Writes a coded (mode 0) tile and returns its size, or 0 when the tile must
// be stored instead. `maxSample` is raised to the largest raw sample seen.
size_t denseEncodeTile(const DenseTile& t, uint8_t* out, uint16_t& maxSample);

}  // namespace craw::detail

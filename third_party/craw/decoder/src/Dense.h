// SPDX-License-Identifier: Apache-2.0
// Codec 5, CRAW Dense (SPEC 3.10). Internal to the decoder.
#pragma once

#include <cstddef>
#include <cstdint>

namespace craw::detail {

// Decodes a coded (mode 0) tile of `len` bytes, mode byte included, straight
// into the frame: `out` is the tile's top-left sample, `stride` in samples.
// Returns nullptr, or what is wrong with the tile.
const char* denseDecodeTile(const uint8_t* d, size_t len, int bitDepth, int cfa, uint32_t riceInit,
                            uint32_t tw, uint32_t th, uint16_t* out, size_t stride);

}  // namespace craw::detail

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
// HGF-U learned remosaic (tools/demosaic/hgf): Quad (2x2) or 4x4 block CFA -> Bayer and, on request, straight to RGB, on the GPU (Vulkan compute).
#include <cstddef>
#include <cstdint>

namespace hgfu {

struct Job {
    const uint16_t* src = nullptr;  // block-CFA codes
    size_t stride = 0;              // samples per source row
    int width = 0, height = 0;      // multiples of 4 (Quad), 8 (4x4); origin on the CFA period
    int block = 2;                  // 2 or 4
    int order = 0;                  // Camera2 colour order of the blocks: 0 RGGB 1 GRBG 2 GBRG 3 BGGR
    float black = 0, white = 0;     // source codes
    bool half = false;              // 2x2 area mean: Bayer of half the size (200 -> 50 MP)
    const float* gain = nullptr;    // optional sub-pixel gain map, divided out: rows x cols tables of (2 block)^2
    float noiseScale = 1;           // noise variance told to the network / measured: more = smoother, less fine detail
    bool views = true;              // Quad: turn blocks whose shared lens reversed their order (views.h)
    int gainCols = 0, gainRows = 0; // (block_gain_flatten.h, BlockGainMap)
    uint16_t* dst = nullptr;        // tight Bayer codes, same colour order; may be src when !half and stride == width
    float outBlack = 0, outWhite = 0;
    // Optional: the network's own RGB, tight, same size as dst. Camera RGB above black over 0..1 (1 = rgbWhite in source
    // codes, 0 = white), stored as sqrt in 11/11/10 bits with R lowest.
    uint32_t* rgb = nullptr;
    float rgbWhite = 0;
};

struct Report {
    float noiseA = 0, noiseB = 0;   // own estimate: variance = a * level + b, level 0..1 above black
    float gainR = 1, gainB = 1;     // balance used for the network, measured from the frame
    float reversed = 0;             // share of the frame whose shared-lens pixels were in reversed order
    double ms = 0;
    char error[160] = {};
};

/** False (see Report::error) when the GPU cannot run it; dst is then unspecified unless it is src, which is intact. */
bool remosaic(const Job& job, Report& report);

}  // namespace hgfu

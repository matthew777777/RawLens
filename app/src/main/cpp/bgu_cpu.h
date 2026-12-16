// SPDX-License-Identifier: GPL-3.0-or-later
//
// Portable C++ versions of the three Halide BGU viewfinder filters
// (tools/gpu/halide/generators/bgu_spike_downsample.cpp, bgu_fit.cpp,
// bgu_look.cpp). Source-only builds (F-Droid, RAWLENS_PREBUILT_NATIVE=OFF)
// cannot link the prebuilt Halide archives; these keep the BGU viewfinder
// available there. Same math, same buffer layouts (planar, x fastest, then y,
// then channel), same parameter order as the Halide entry points.
// Parity against the Halide AOT host build: tools/gpu/halide/bgu_cpu_parity.cpp.
#pragma once

#include <cstdint>

namespace bgucpu {

// out: (1+(w-1)/factor) x (1+(h-1)/factor) x c, rounded box mean.
void downsample(const uint16_t *in, int w, int h, int c, int factor, uint16_t *out);

// guide/developed: w x h x 3. grid: gw x gh x gz x 12
// (index = x + gw * (y + gh * (z + gz * ch))). Returns 0 on success.
int fit(const float *guide, const float *developed, int w, int h, int s, float r,
        float lambda, int gw, int gh, int gz, float *grid);

struct LookParams {
    const float *quad;  // w x h x 4 (R, Gr, Gb, B)
    int w, h;
    const float *lens;  // lensCols x lensRows x 4
    int lensCols, lensRows;
    const float *wb;         // 4
    const float *ccm;        // 3x3, M(col, row) at index col + 3 * row (Halide ccm_(col, row))
    const float *camToAces;  // 3x3, same layout as ccm
    const float *camWhite;   // 3
    int jpeg;
    float exposureEv, agxContrast, agxSaturation, agxPurity, agxHue, agxShadowEv,
        agxHighlightEv, agxGamut, highlightShoulder, shadowLift, highlightRecovery;
    int displayP3, applyLens, lensGreenRow, quadBaseX, quadBaseY, lowStep, activeL,
        activeT, activeR, activeB;
};

// guideOut/devOut: w x h x 3. Returns 0 on success.
int look(const LookParams &p, float *guideOut, float *devOut);

}  // namespace bgucpu

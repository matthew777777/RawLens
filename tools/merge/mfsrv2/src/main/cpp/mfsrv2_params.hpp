// SPDX-License-Identifier: Apache-2.0
// Parameters shared by the C++ twins and the shaders: one push-constant block for every node (shaders/nodes/node.glsl).
#pragma once
#include <cstdint>

namespace mfsrv2 {

struct Push {
    int32_t W = 0, H = 0;            // raw size (even)
    int32_t NX = 0, NY = 0, T = 16;  // tile grid, tile size in raw px
    int32_t S = 1;                   // output scale
    int32_t mode = 0;                // per node: axis, flow choice, ...
    int32_t L = 500;                 // Monte-Carlo table intervals
    float gain = 1.f;                // exposure of this frame relative to the reference (D34)
    float kDetail = 0.25f, kDenoise = 3.f, dTh = 0.71f, dTr = 1.f, kStretch = 4.f, kShrink = 2.f;
    float tBias = 0.12f, sMoving = 2.f, sStatic = 12.f, mTh = 0.8f;
    float rMax = -1.f;               // Rc rule threshold; < 0 = rule off
    float cFallback = 8.f;
    float a[3] = {0, 0, 0}, b[3] = {0, 0, 0};  // noise model per channel
};
static_assert(sizeof(Push) == 108, "must match node.glsl and stay within 128 bytes");

// exp(-q/2) with q/2 limited to this: keeps every weight a normal FP32 number (finding F18). Python (FP64) has no limit.
constexpr float kMaxExponent = 80.f;

}  // namespace mfsrv2

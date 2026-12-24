// SPDX-License-Identifier: Apache-2.0
// Shared by every MFSRv2 node: workgroup size and the push-constant block of src/main/cpp/mfsrv2_params.hpp.
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
layout(push_constant) uniform P {
    int W, H, NX, NY, T, S, mode, L;
    float gain, kDetail, kDenoise, dTh, dTr, kStretch, kShrink;
    float tBias, sMoving, sStatic, mTh, rMax, cFallback;
    float a0, a1, a2, b0, b1, b2;
} pc;
const float MAX_EXPONENT = 80.0;   // kMaxExponent: every weight stays a normal FP32 number (F18)


// Positions are kept as whole pixel p + small offset o: p + o as one float loses 2e-4 px at x = 4000, which moves
// samples and can even pick another 3x3 window.
void outToRaw(ivec2 u, out ivec2 p, out vec2 o) {          // output pixel -> nearest raw pixel and the rest
    p = u / pc.S;
    o = (vec2(u - p * pc.S) + 0.5) / float(pc.S) - 0.5;
}
void toQuad(ivec2 p, vec2 o, out ivec2 q, out vec2 f) {    // raw p + o -> quad coordinate q + f, f in [0, 1)
    f = (o + vec2(p & 1) - 0.5) * 0.5;
    vec2 fl = floor(f);
    q = (p >> 1) + ivec2(fl);
    f -= fl;
}

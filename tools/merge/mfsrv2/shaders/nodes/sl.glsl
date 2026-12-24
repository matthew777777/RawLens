// SPDX-License-Identifier: Apache-2.0
// D112 selector (reference: python/bench/out/m2a-prototypes/gpu11.py): the super-resolving merge o loses the checker / zipper patterns it has beyond
// the clean candidate C, and is replaced by C (plus o's fine detail) where the network says so. A strip of output rows y0 .. y0 + rows
// (multiples of 2) at 1x; all evidence on the quad grid.
layout(push_constant) uniform P {
    int W, H, y0, rows, layer, frames, guard, pad1;                  // guard: strength of the network's gates in percent, 100 = as trained
    float a, b, black, white, wbR, wbB;                            // green noise model, RAW levels
} pc;
const float SL_SIG = 0.7;                                // pattern amplitudes: quads (their 2 x 2 mean included = 1.5 px)
int QW() { return pc.W >> 1; }
int QR() { return pc.rows >> 1; }
int QH() { return pc.H >> 1; }
float lum(vec3 c) { return 0.25 * c.r + 0.5 * c.g + 0.25 * c.b; }
float noiseOf(float g) { return max(pc.a * max(g, 0.0) + pc.b, 1e-12); }
ivec2 cl(ivec2 q) { return clamp(q, ivec2(0), ivec2(QW(), QR()) - 1); }
float gs(int k, float s) { return exp(-0.5 * float(k * k) / (s * s)); }

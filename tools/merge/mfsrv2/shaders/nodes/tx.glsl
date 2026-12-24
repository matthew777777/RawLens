// SPDX-License-Identifier: Apache-2.0
// D111 natural grain and texture (src/main/cpp/tools/texture.hpp is the CPU twin), on a strip of output rows y0 .. y0 + rows.
layout(push_constant) uniform P {
    int W, H, y0, rows, s, dir, rA, rB;                    // rA, rB: blur radii of .xyz and .w (output px)
    float sigA, sigB;
    float a, b, wbR, wbB;                                  // green's noise model, colour gains
    float colour, detail, rel, sds, checker, floorShare;
} pc;
int colAt(int x) { return clamp(x, 0, pc.W - 1); }
int rowAt(int t) { return clamp(clamp(t + pc.y0, 0, pc.H - 1) - pc.y0, 0, pc.rows - 1); }   // clamped at the image, not at the strip
bool outside(ivec2 t) { return t.x >= pc.W || t.y >= pc.rows; }

// SPDX-License-Identifier: Apache-2.0
// D131 night cleaner (src/main/cpp/tools/night_vk.hpp). Brightness n and the colours R - G, B - G are kept in units of their own noise (one merged
// pixel = 1), so every threshold is a fixed number. Whole-image grids hold every 4th .. 32nd pixel; the full-size passes run on strips.
layout(push_constant) uniform P {
    int W, H, y0, rows, s, f, w, h;                        // 1x grid; strip start and rows; output scale; grid step; size of the pass
    float a0, a1, a2, b0, b1, b2, wbR, wbB;
    float n0, n1;                                          // known noise power of this pass (brightness, colour)
    int out0, level;
} pc;
bool outside(ivec2 t) { return t.x >= pc.w || t.y >= pc.h; }
vec3 pixelVar(vec3 lev, float frames) { return vec3(pc.wbR * pc.wbR, 1.0, pc.wbB * pc.wbB) * (vec3(pc.a0, pc.a1, pc.a2) * max(lev, 0.0) + vec3(pc.b0, pc.b1, pc.b2)) / max(frames, 1.0); }
vec3 units(vec3 v) { v = max(v, vec3(1e-14)); return sqrt(vec3((v.r + 2.0 * v.g + v.b) / 16.0, v.r + v.g, v.b + v.g)); }   // brightness, R - G, B - G

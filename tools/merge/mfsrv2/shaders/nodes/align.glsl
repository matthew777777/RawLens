// SPDX-License-Identifier: Apache-2.0
// Shared by the alignment nodes (al_*.comp): push constants = AlignPush in src/main/cpp/tools/align_vk.hpp.
layout(push_constant) uniform P {
    int W, H, n, NX, NY;          // image of this level, tile size, tile grid
    int PNX, PNY, pn, f;          // coarser level: tile grid (PNX = 0: none), tile size, factor to it
    int r, norm, zeroEdge, gate, mode;   // mode of al_match: 1 = finest level; +2 = far chain, reuse the near chain where equal
    float corr, q3, qk, gain;
    float taps[13];
} pc;

// Rectangles are (x0, y0, x1, y1), end exclusive.
ivec4 tileRect(ivec2 t) { return ivec4(t * pc.n, min((t + 1) * pc.n, ivec2(pc.W, pc.H))); }
int area(ivec4 r) { return max(r.z - r.x, 0) * max(r.w - r.y, 0); }
ivec4 inside(ivec4 t, vec2 v) {   // samples with 0 <= p + v <= size - 1
    ivec2 lo = ivec2(ceil(-v)), hi = ivec2(floor(vec2(pc.W - 1, pc.H - 1) - v)) + 1;
    return ivec4(max(t.xy, lo), min(t.zw, hi));
}
void cubic(float t, out vec4 w) {  // Keys, a = -0.5
    float u = 1.0 - t;
    w = vec4(((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0, (1.5 * u - 2.5) * u * u + 1.0, ((-0.5 * u + 1.0) * u - 0.5) * u);
}
#ifdef WIDE                         // four tiles per group (lanes.glsl)
#define ROW ivec2 l2 = GROUP; int l_ = l2.y * 8192 + l2.x
#define ALL(t) ivec2 t = GROUP; if (t.x >= pc.NX) return
#else
#define ROW int l_ = int(gl_WorkGroupID.y) * 8192 + int(gl_WorkGroupID.x)
#define ALL(t) ivec2 t = ivec2(gl_WorkGroupID.xy)
#endif
#ifdef LIST                         // only the tiles of a list (pc.PNX of them, rows of 8192 tiles): the others would do nothing
layout(std430, binding = LIST) readonly buffer L_ { int tiles[]; };
#define TILE(t) ROW; if (l_ >= pc.PNX) return; ivec2 t = ivec2(tiles[l_] % pc.NX, tiles[l_] / pc.NX)
#else
#define TILE(t) ALL(t)
#endif

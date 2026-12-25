// SPDX-License-Identifier: Apache-2.0
// fa_residual for 8 x 8 tiles on a half-size image: 16 threads in one subgroup, 2 x 2 pixels each (9 gathers per vector), no shared memory.
// mode 0: vectors in pixels of this image, tiles whose chains agree are skipped; mode 1 (D45, D101): vectors of the full image, halved here.
#extension GL_KHR_shader_subgroup_arithmetic : require
#include "lanes.glsl"
#include "align.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2D mov;
layout(std430, binding = 2) readonly buffer C { float va[]; };
layout(std430, binding = 3) readonly buffer D { float vb[]; };
layout(std430, binding = 4) writeonly buffer E { float o[]; };
layout(std430, binding = 5) readonly buffer F { int ua[]; };
layout(std430, binding = 6) readonly buffer G_ { int ub[]; };
#include "fa_tex.glsl"
vec2 at(ivec2 p) { return (vec2(p) + 1.0) / vec2(pc.W, pc.H); }
void hrow(ivec2 p, vec4 X, out vec2 r0, out vec2 r1) {
    vec4 a = dec(textureGather(mov, at(p), 0)), b = dec(textureGather(mov, at(p + ivec2(2, 0)), 0)), c = dec(textureGather(mov, at(p + ivec2(4, 0)), 0));
    r0 = vec2(dot(X, vec4(a.w, a.z, b.w, b.z)), dot(X, vec4(a.z, b.w, b.z, c.w)));
    r1 = vec2(dot(X, vec4(a.x, a.y, b.x, b.y)), dot(X, vec4(a.y, b.x, b.y, c.x)));
}
vec4 warp4(ivec2 p, vec2 v) {                                        // moving image at p .. p + 1 moved by v, gather order
    vec4 X, Y;
    vec2 fl = floor(v), h0, h1, h2, h3, h4, h5;
    cubic(v.x - fl.x, X);
    cubic(v.y - fl.y, Y);
    p += ivec2(fl) - 1;
    hrow(p, X, h0, h1);
    hrow(p + ivec2(0, 2), X, h2, h3);
    hrow(p + ivec2(0, 4), X, h4, h5);
    vec2 a = Y.x * h0 + Y.y * h1 + Y.z * h2 + Y.w * h3, b = Y.x * h1 + Y.y * h2 + Y.z * h3 + Y.w * h4;
    return vec4(b.x, b.y, a.y, a.x);
}
void main() {
    TILE(t);
    int i = LANE, id = t.y * pc.NX + t.x;
    if (pc.mode == 0 && ua[2 * id] == ub[2 * id] && ua[2 * id + 1] == ub[2 * id + 1]) return;
    vec2 a = vec2(va[2 * id], va[2 * id + 1]), b = vec2(vb[2 * id], vb[2 * id + 1]);
    if (pc.mode == 1) {
        if (distance(a, b) < 0.49) return;
        a *= 0.5;
        b *= 0.5;
    }
    ivec4 tr = tileRect(t), q = inside(inside(tr, a), b);
    if (area(q) == 0) q = tr;
    ivec2 p = tr.xy + 2 * ivec2(i & 3, i >> 2);
    vec4 px = vec4(p.x, p.x + 1, p.x + 1, p.x), py = vec4(p.y + 1, p.y + 1, p.y, p.y), f = vec4(q);
    vec4 m = vec4(greaterThanEqual(px, f.xxxx)) * vec4(lessThan(px, f.zzzz)) * vec4(greaterThanEqual(py, f.yyyy)) * vec4(lessThan(py, f.wwww));
    vec4 r = dec(textureGather(ref, at(p), 0));
    vec2 s = SUM16(vec2(dot(m, abs(warp4(p, a) - r)), dot(m, abs(warp4(p, b) - r))));
    if (i == 0) o[2 * id] = s.x, o[2 * id + 1] = s.y;
}

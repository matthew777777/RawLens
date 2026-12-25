// SPDX-License-Identifier: Apache-2.0
// fa_ica for 8 x 8 tiles (half-size finest step), without shared memory: a group of 16 threads in one subgroup, each owns a 2 x 2 pixel block.
// Reference and gradients are read once, each step reads 6 x 6 moving texels (9 gathers) for 4 pixels; sums by subgroupAdd.
#extension GL_KHR_shader_subgroup_arithmetic : require
#include "lanes.glsl"
#include "align.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2D mov;
layout(std430, binding = 2) readonly buffer D { int start[]; };
layout(std430, binding = 3) writeonly buffer E { float flow[]; };
layout(std430, binding = 4) readonly buffer F { int startN[]; };
layout(binding = 5) uniform sampler2D grad;
#include "fa_tex.glsl"
vec2 pinvMul(vec3 h, vec2 b) {                 // as al_ica
    float d = 0.5 * (h.x - h.z), r = length(vec2(d, h.y)), l1 = 0.5 * (h.x + h.z) + r;
    if (!(l1 > 0.0)) return vec2(0);
    float det = h.x * h.z - h.y * h.y, l2 = det / l1;
    if (l2 > 1e-6 * l1) return vec2(h.z * b.x - h.y * b.y, h.x * b.y - h.y * b.x) / det;
    vec2 e = d >= 0.0 ? vec2(d + r, h.y) : vec2(h.y, r - d);
    float n = dot(e, e);
    return n > 0.0 ? e * (dot(e, b) / (n * l1)) : b / l1;
}
vec2 at(ivec2 p) { return (vec2(p) + 1.0) / vec2(pc.W, pc.H); }
void hrow(ivec2 p, vec4 X, out vec2 r0, out vec2 r1) {      // as fa_ica
    vec4 a = dec(textureGather(mov, at(p), 0)), b = dec(textureGather(mov, at(p + ivec2(2, 0)), 0)), c = dec(textureGather(mov, at(p + ivec2(4, 0)), 0));
    r0 = vec2(dot(X, vec4(a.w, a.z, b.w, b.z)), dot(X, vec4(a.z, b.w, b.z, c.w)));
    r1 = vec2(dot(X, vec4(a.x, a.y, b.x, b.y)), dot(X, vec4(a.y, b.x, b.y, c.x)));
}
void main() {
    TILE(t);
    int i = LANE, id = t.y * pc.NX + t.x;
    ivec2 s = ivec2(start[2 * id], start[2 * id + 1]);
    if (pc.r != 0 && s == ivec2(startN[2 * id], startN[2 * id + 1])) return;
    ivec4 tr = tileRect(t);
    ivec2 p = tr.xy + 2 * ivec2(i & 3, i >> 2);
    vec4 r = dec(textureGather(ref, at(p), 0)), gx0 = textureGather(grad, at(p), 0), gy0 = textureGather(grad, at(p), 1);
    vec4 px = vec4(p.x, p.x + 1, p.x + 1, p.x), py = vec4(p.y + 1, p.y + 1, p.y, p.y);          // gather order
    vec2 v = vec2(s);
    for (int it = 0; it < pc.mode; ++it) {
        vec4 q = vec4(inside(tr, v)), m = vec4(greaterThanEqual(px, q.xxxx)) * vec4(lessThan(px, q.zzzz)) * vec4(greaterThanEqual(py, q.yyyy)) * vec4(lessThan(py, q.wwww));
        vec4 gx = gx0 * m, gy = gy0 * m, X, Y;
        vec2 fl = floor(v), h0, h1, h2, h3, h4, h5;
        cubic(v.x - fl.x, X);
        cubic(v.y - fl.y, Y);
        ivec2 o = p + ivec2(fl) - 1;
        hrow(o, X, h0, h1);
        hrow(o + ivec2(0, 2), X, h2, h3);
        hrow(o + ivec2(0, 4), X, h4, h5);
        vec2 a = Y.x * h0 + Y.y * h1 + Y.z * h2 + Y.w * h3, b = Y.x * h1 + Y.y * h2 + Y.z * h3 + Y.w * h4;
        vec4 e = (vec4(b.x, b.y, a.y, a.x) - r) * m;
        v -= pinvMul(SUM16(vec3(dot(gx, gx), dot(gx, gy), dot(gy, gy))), SUM16(vec2(dot(gx, e), dot(gy, e))));
    }
    if (i == 0) flow[2 * id] = v.x, flow[2 * id + 1] = v.y;
}

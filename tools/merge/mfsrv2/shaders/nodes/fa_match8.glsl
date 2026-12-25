// SPDX-License-Identifier: Apache-2.0
// Finest match for 8 x 8 tiles on the half-size image (fa_match with mode 1, norm 1, factor 1, radius 2): a group of 16 threads in one
// subgroup, 2 x 2 pixels each. One 6 x 6 window of moving texels (9 gathers) gives all 25 candidates; no shared memory, no barriers.
#extension GL_KHR_shader_subgroup_arithmetic : require
#include "lanes.glsl"
#include "align.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2D mov;
layout(std430, binding = 2) readonly buffer C { int prev[]; };
layout(std430, binding = 3) readonly buffer D_ { float noise[]; };
layout(std430, binding = 4) writeonly buffer E { int flow[]; };
layout(std430, binding = 5) readonly buffer F { int prevN[]; };
layout(std430, binding = 6) readonly buffer G_ { int flowN[]; };
#include "fa_tex.glsl"
ivec2 pr(int t) { return ivec2(prev[2 * t], prev[2 * t + 1]); }
bool same(int t) { return prev[2 * t] == prevN[2 * t] && prev[2 * t + 1] == prevN[2 * t + 1]; }
ivec4 common_(ivec4 t, ivec2 lo, ivec2 hi) {
    ivec4 q = ivec4(max(t.xy, -lo), min(t.zw, ivec2(pc.W, pc.H) - hi));
    return area(q) > 0 ? q : t;
}
void coarse(int i, int np, out int c, out int nb) {                  // fa_match.glsl with factor 1
    float z = float(i * pc.n) + 0.5 * float(pc.n - 1);
    c = clamp(int(floor((z + 0.5) / float(pc.pn))), 0, np - 1);
    nb = clamp(c + (z - (float(c * pc.pn) + 0.5 * float(pc.pn - 1)) >= 0.0 ? 1 : -1), 0, np - 1);
}
vec4 gat(sampler2D t, ivec2 p) { return dec(textureGather(t, (vec2(p) + 1.0) / vec2(pc.W, pc.H), 0)); }
vec4 maskOf(ivec2 p, ivec4 q) {
    vec4 px = vec4(p.x, p.x + 1, p.x + 1, p.x), py = vec4(p.y + 1, p.y + 1, p.y, p.y), f = vec4(q);
    return vec4(greaterThanEqual(px, f.xxxx)) * vec4(lessThan(px, f.zzzz)) * vec4(greaterThanEqual(py, f.yyyy)) * vec4(lessThan(py, f.wwww));
}
void main() {
    TILE(t);
    ivec2 c, b;
    int i = LANE, id = t.y * pc.NX + t.x;
    coarse(t.x, pc.PNX, c.x, b.x);
    coarse(t.y, pc.PNY, c.y, b.y);
    int t0 = c.y * pc.PNX + c.x, t1 = b.y * pc.PNX + c.x, t2 = c.y * pc.PNX + b.x;
    if ((pc.mode & 2) != 0 && same(t0) && same(t1) && same(t2)) {
        if (i == 0) flow[2 * id] = flowN[2 * id], flow[2 * id + 1] = flowN[2 * id + 1];
        return;
    }
    ivec4 tr = tileRect(t), q;
    ivec2 p = tr.xy + 2 * ivec2(i & 3, i >> 2), a0 = pr(t0), a1 = pr(t1), a2 = pr(t2), u0 = a0;
    vec4 g = gat(ref, p), w;
    if (a0 != a1 || a0 != a2) {                                      // nearest plausible of the three (fa_match.glsl)
        q = common_(tr, min(min(a0, a1), a2), max(max(a0, a1), a2));
        w = maskOf(p, q);
        vec3 s = SUM16(vec3(dot(w, abs(gat(mov, p + a0) - g)), dot(w, abs(gat(mov, p + a1) - g)), dot(w, abs(gat(mov, p + a2) - g))));
        int a = s.y < s.x ? 1 : 0;
        if (s.z < min(s.x, s.y)) a = 2;
        if (pc.gate != 0) {
            vec2 nz = vec2(noise[2 * id], noise[2 * id + 1]);
            float nn = float(max(area(q), 1)), var = pc.corr * nn * 2.0 * nz.x;
            float sub = 0.7978845608 * (nz.y / 12.0) / max(sqrt(2.0 * nz.x + nz.y / 12.0 / nn) + sqrt(2.0 * nz.x), 1e-20);
            float lim = min(min(s.x, s.y), s.z) + sub + pc.q3 * sqrt(var);
            ivec2 d1 = a1 - a0, d2 = a2 - a0;
            int e1 = d1.x * d1.x + d1.y * d1.y, e2 = d2.x * d2.x + d2.y * d2.y;
            a = 0;
            if (s.x > lim) {
                bool o1 = s.y <= lim, o2 = s.z <= lim;
                a = o1 && (!o2 || e1 < e2 || (e1 == e2 && s.y <= s.z)) ? 1 : 2;
            } else if (s.y <= lim && e1 == 0 && s.y < s.x) a = 1;
        }
        u0 = a == 0 ? a0 : (a == 1 ? a1 : a2);
    }
    w = maskOf(p, common_(tr, u0 - 2, u0 + 2));
    float m[36];
    for (int y = 0; y < 3; ++y)
        for (int x = 0; x < 3; ++x) {
            vec4 k = gat(mov, p + u0 - 2 + 2 * ivec2(x, y));
            int o = 12 * y + 2 * x;
            m[o] = k.w, m[o + 1] = k.z, m[o + 6] = k.x, m[o + 7] = k.y;
        }
    float best = 0.0;
    int a = 12;                                                      // ties: the prediction first, then the lowest index
#define COST(k) dot(w, abs(vec4(m[(k) / 5 * 6 + (k) % 5 + 6], m[(k) / 5 * 6 + (k) % 5 + 7], m[(k) / 5 * 6 + (k) % 5 + 1], m[(k) / 5 * 6 + (k) % 5]) - g))
    vec4 S[6];
    for (int k = 0; k < 6; ++k) S[k] = SUM16(vec4(COST(4 * k), COST(4 * k + 1), COST(4 * k + 2), COST(4 * k + 3)));
    float z = SUM16(COST(24));
    if (i != 0) return;
    best = S[3].x;
    for (int k = 0; k < 6; ++k) {
        if (S[k].x < best) best = S[k].x, a = 4 * k;
        if (S[k].y < best) best = S[k].y, a = 4 * k + 1;
        if (S[k].z < best) best = S[k].z, a = 4 * k + 2;
        if (S[k].w < best) best = S[k].w, a = 4 * k + 3;
    }
    if (z < best) a = 24;
    ivec2 u = u0 + ivec2(a % 5, a / 5) - 2;
    flow[2 * id] = u.x, flow[2 * id + 1] = u.y;
}

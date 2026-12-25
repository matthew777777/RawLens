// SPDX-License-Identifier: Apache-2.0
// tr_search mode 1 with one group of 16 threads (one subgroup) per tile: every thread owns 2 x 2 samples of the window, reads the reference once
// and one gather per candidate; four candidates share one subgroupAdd. Same candidates, order and thresholds as tr_search.
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_control_flow_attributes : require
#include "lanes.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2DArray mov;
#include "tr.glsl"
layout(std430, binding = 2) readonly buffer V { uint vec[]; };
layout(std430, binding = 3) buffer C { float cst[]; };
layout(std430, binding = 4) readonly buffer O { uint on[]; };
layout(std430, binding = 5) writeonly buffer N { uint next[]; };
layout(std430, binding = 6) readonly buffer S { int stamp[]; };
const float kCap = 40.0;
const float kW[8] = float[8](0.24935221, 0.47382673, 0.73899130, 0.94595947, 0.99384617, 0.85699689, 0.60653066, 0.35232195);
// Vectors and positions are floats here: small whole numbers, exact, and integer work and conversions all go through one slow unit on Mali.
vec2 o0;                                                     // first sample of the tile's window
vec2 blk;                                                    // this thread's 2 x 2 samples
vec2 at0, one, hi;                                           // texture coordinates of this thread's gather at vector -o0; 1 / size; last start inside
vec4 rv, rw;                                                 // reference, weight / expected misfit / ks
vec4 wk;
ivec2 off(int i) { return i == 0 ? ivec2(0) : i < 3 ? ivec2(0, 2 * i - 3) : i < 5 ? ivec2(2 * i - 7, 0) : i == 5 ? ivec2(-2) : i == 6 ? ivec2(2) : i == 7 ? ivec2(2, -2) : ivec2(-2, 2); }
float part(vec2 f) {                                         // this thread's share of the misfit at vector f
    vec2 q = o0 + f, b = floor(q * 0.5), h = q - 2.0 * b;
    vec4 d = textureGather(mov, vec3(at0 + b * one, h.y * 2.0 + h.x)) - rv;
    vec4 e = min(vec4(kCap), d * d * rw);
    if (any(lessThan(q, vec2(0))) || any(greaterThanEqual(q, hi))) {
        vec4 x = q.x + 4.0 * blk.x + vec4(0, 2, 2, 0), y = q.y + 4.0 * blk.y + vec4(2, 2, 0, 0);
        e = mix(e, vec4(kCap), bvec4(uvec4(lessThan(x, vec4(0))) | uvec4(greaterThanEqual(x, vec4(hi.x + 14.0))) | uvec4(lessThan(y, vec4(0))) | uvec4(greaterThanEqual(y, vec4(hi.y + 14.0)))));
    }
    return dot(e, wk);
}
vec2 best;
float bc;
vec4 cx, cy;                                                // the last four proposals, oldest first
void four(int n, float gain) {                               // the newest n of them, in this order
    vec4 s = vec4(1e9);
    s.w = part(vec2(cx.w, cy.w));
    if (n > 1) s.z = part(vec2(cx.z, cy.z));
    if (n > 2) s.y = part(vec2(cx.y, cy.y));
    if (n > 3) s.x = part(vec2(cx.x, cy.x));
    s = SUM16(s);
    if (s.x < bc - gain) best = vec2(cx.x, cy.x), bc = s.x;
    if (s.y < bc - gain) best = vec2(cx.y, cy.y), bc = s.y;
    if (s.z < bc - gain) best = vec2(cx.z, cy.z), bc = s.z;
    if (s.w < bc - gain) best = vec2(cx.w, cy.w), bc = s.w;
}
uint proposal(int j, int t, int o, int nt, uint v0) {
    ivec2 d = off(j % 9);
    int u = at(t, d.x, d.y), k = j / 9;
    if (k == 0) return vec[o + u];
    if (k == 1) {
        if (!(pc.s1 > 0.0)) return v0;
        ivec2 p1 = unp(vec[o - nt + u]), p2 = unp(vec[o - 2 * nt + u]);
        return pck(p1 + ivec2(roundEven(vec2(p1 - p2) * pc.s1)));
    }
    return pc.from >= 1 ? pck(ivec2(roundEven(vec2(unp(vec[pc.from * nt + u])) * pc.s2))) : v0;
}
void main() {
    ivec2 g = GROUP;
#ifdef WIDE
    if (g.x >= pc.nx) return;
#endif
    int nt = pc.nx * pc.ny, t = g.y * pc.nx + g.x, o = pc.m * nt, i = LANE;
    uint v0 = vec[o + t];
    if (on[o + t] == 0u) { if (i == 0) next[t] = v0; return; }
    if (pc.last >= 0) {                                      // nothing this search depends on has changed: the same result again
        int late = -1;
        for (int j = i; j < 36; j += 16) {
            int k = j / 9, m = k == 0 ? pc.m : k == 1 ? pc.from : pc.m - k + 1;
            if (k == 1 ? pc.from >= 1 : k == 0 || pc.s1 > 0.0) { ivec2 d = off(j % 9); late = max(late, stamp[m * nt + at(t, d.x, d.y)]); }
        }
        if (MAX16(late) < pc.last) { if (i == 0) next[t] = v0; return; }
    }
    best = vec2(unp(v0)), bc = cst[o + t];
    ivec2 bi = ivec2(i & 3, i >> 2);
    o0 = vec2(g * 8 - 4), blk = vec2(bi), hi = vec2(pc.w, pc.h) - 14.0;
    one = 1.0 / vec2(textureSize(mov, 0).xy), at0 = (2.0 * blk + 1.0) * one;
    vec2 rp = (0.5 * o0 + 2.0 * blk + 1.0) / vec2(textureSize(ref, 0));
    rv = textureGather(ref, rp, 0), rw = textureGather(ref, rp, 1);
    wk = vec4(kW[2 * bi.x], kW[2 * bi.x + 1], kW[2 * bi.x + 1], kW[2 * bi.x]) * vec4(kW[2 * bi.y + 1], kW[2 * bi.y + 1], kW[2 * bi.y], kW[2 * bi.y]) / pc.ks;
    uint m0 = proposal(i, t, o, nt, v0), m1 = i < 11 ? proposal(i + 16, t, o, nt, v0) : v0;      // i and i + 16 of 27
    uvec4 lane = uvec4(equal(ivec4(i & 3), ivec4(0, 1, 2, 3)));
    uvec4 seen = uvec4(v0), cs = uvec4(0);
    vec2 z = vec2(0);
    int n = 0;
    // 0-27: the proposals, evaluated four by four; 28-31: rings of 8 around the best, 2 px then 1 px. One place evaluates, for few registers.
    [[dont_unroll]] for (int j = 0; j < 32; ++j) {
        if (j < 28) {
            if ((j & 3) == 0) cs = SUM16((i >> 2) == ((j >> 2) & 3) ? (j < 16 ? m0 : m1) * lane : uvec4(0));      // the 28th repeats v0
            uint x = cs.x;
            cs = cs.yzwx;
            if (!any(equal(seen, uvec4(x)))) {
                vec2 c = vec2(unp(x));
                seen = uvec4(x, seen.xyz), cx = vec4(cx.yzw, c.x), cy = vec4(cy.yzw, c.y), ++n;
            }
            if (n < 4 && (j < 27 || n == 0)) continue;
        } else {
            float s = j < 30 ? 2.0 : 1.0;
            if ((j & 1) == 0) z = best;
            cx = z.x + s * ((j & 1) == 0 ? vec4(-1, 0, 1, -1) : vec4(1, -1, 0, 1));
            cy = z.y + s * ((j & 1) == 0 ? vec4(-1, -1, -1, 0) : vec4(0, 1, 1, 1));
            n = 4;
        }
        four(n, j < 28 ? 0.25 : 0.02);
        n = 0;
    }
    if (i == 0) next[t] = pck(ivec2(best)), cst[o + t] = bc;
}

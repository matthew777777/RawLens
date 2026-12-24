// SPDX-License-Identifier: Apache-2.0
// Body of cd_final.comp / cd_finaly.comp.
layout(local_size_x = 8, local_size_y = 8) in;
#include "cd.glsl"
#ifdef FUSED_Y                                      // the fine pass (stage 1)
#define OUT 4
#else
#define OUT 5
#endif
layout(std430, binding = 0) readonly buffer I { float rgb[]; };
layout(std430, binding = OUT) writeonly buffer O { float dst[]; };
layout(binding = 1) uniform sampler2D q0;      // G, C_R, C_B, var_R
layout(binding = 2) uniform sampler2D q1;      // var_B, frames merged
layout(binding = 3) uniform sampler2D mab;     // mean A_R, B_R, A_B, B_B
#ifndef FUSED_Y
layout(binding = 4) uniform sampler2D mq1;     // box means of q1: var_B, frames, var(wbR R - G), G (D66c)
#endif
// D95 (pc.dir == 2): mab and mq1 are on the half grid (rows from y0 / 2); bilinear as single.py _up2 (centres (i + 0.5) / 2 - 0.5,
// edges held), exact weights from four reads
vec4 half2(sampler2D m, ivec2 t) {
    int hw = (pc.W + 1) / 2, hr = (pc.rows + 1) / 2;
    vec2 c = (vec2(t.x, t.y + pc.y0) + 0.5) * 0.5 - 0.5 - vec2(0.0, float(pc.y0 / 2));
    vec2 f = c - floor(c);
    f = mix(f, vec2(0.0), lessThan(c, vec2(0.0)));
    ivec2 i0 = clamp(ivec2(floor(c)), ivec2(0), ivec2(hw - 1, hr - 1)), i1 = min(i0 + 1, ivec2(hw - 1, hr - 1));
    vec4 r0 = mix(texelFetch(m, i0, 0), texelFetch(m, ivec2(i1.x, i0.y), 0), f.x), r1 = mix(texelFetch(m, ivec2(i0.x, i1.y), 0), texelFetch(m, i1, 0), f.x);
    return mix(r0, r1, f.y);
}
#ifdef FUSED_Y
vec4 coef(sampler2D m, ivec2 t) {                                   // the vertical cd_box of the horizontal sums, here (same arithmetic)
    vec4 s = vec4(0);
    for (int k = -pc.radius; k <= pc.radius; ++k) s += texelFetch(m, ivec2(t.x, rowOf(t.y + k)), 0);
    return s / float(2 * pc.radius + 1);
}
#else
vec4 coef(sampler2D m, ivec2 t) { return pc.dir == 2 ? half2(m, t) : texelFetch(m, t, 0); }
#endif
void main() {
    ivec2 t = ivec2(gl_GlobalInvocationID.xy);
    if (t.x >= pc.W || t.y >= pc.rows || !inCore(t.y)) return;
    vec4 a = texelFetch(q0, t, 0), b = texelFetch(q1, t, 0), m = coef(mab, t);
    vec2 C = a.yz, C2 = vec2(m.x * a.x + m.y, m.z * a.x + m.w), lim = pc.limit * sqrt(vec2(a.w, b.x));
    vec2 Cn = C + clamp(C2 - C, -lim, lim);
#ifndef FADE
#define FADE 3.0
#endif
#ifndef FUSED_Y                                                          // D105: wide pass: a change well above the noise is real colour, not noise
    if (pc.stage == 0) {                                             // judged on a 1 2 1 mean at raw-pixel steps: it cancels a checker, which is no colour
        vec2 z = vec2(0);
        for (int j = -1; j <= 1; ++j)
            for (int i = -1; i <= 1; ++i) {
                vec3 n = texelFetch(q0, ivec2(reflectI(t.x + i * pc.s, pc.W), rowOf(t.y + j * pc.s)), 0).xyz;
                z += float((2 - abs(i)) * (2 - abs(j))) * (vec2(m.x * n.x + m.y, m.z * n.x + m.w) - n.yz);
            }
        z /= 16.0 * lim;
        Cn = C + (Cn - C) / (1.0 + pow(dot(z, z) * FADE, 2.0));
    }
#endif
    float w = 1.0;
#ifndef FUSED_Y
    if (pc.stage == 0) {                                            // wide pass: few frames merged (D66b) or high merged colour noise (D66c)
        vec4 mq = coef(mq1, t);
        float rel = sqrt(max(mq.z, 0.0) / VAR_SCALE) / max(mq.w, 1e-6);
        w = max(clamp(1.0 - (b.y - 1.0) / pc.wideFrames, 0.0, 1.0), pc.noisyHi > pc.noisyLo ? clamp((rel - pc.noisyLo) / (pc.noisyHi - pc.noisyLo), 0.0, 1.0) : 0.0);
    }
#endif
    Cn = C + w * (Cn - C);
    int i = 3 * (inRow(t.y) * pc.W + t.x);
    float Y = a.x;
    if (pc.rel != 0) {                                              // D84: q0 holds log Ys and ratios: back to differences
        vec3 c = vec3(rgb[i], rgb[i + 1], rgb[i + 2]);
        Y = dot(vec3(pc.omR, pc.omG, pc.omB), vec3(pc.wbR * c.r, c.g, pc.wbB * c.b));
        Cn *= relScale(c, Y, b.y);
    }
    int o = 3 * (outRow(t.y) * pc.W + t.x);
    dst[o] = (Cn.x + Y) / pc.wbR, dst[o + 2] = (Cn.y + Y) / pc.wbB;
    dst[o + 1] = Y - (pc.omR * Cn.x + pc.omB * Cn.y) / pc.omG;   // D80: Y = om . (wbR R, G, wbB B); om = (0, 1, 0) keeps G (D66)
}

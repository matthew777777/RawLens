// SPDX-License-Identifier: Apache-2.0
// Body of fm_rfinal.comp / fm_rfinal_open.comp (see fm_rfinal.comp).
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
#include "strip.glsl"
layout(binding = 0) uniform usampler2DArray R;                        // see fm_robust.comp; rows sy ..
layout(binding = 1, rgba32ui) writeonly uniform uimage2D r;           // rows oy ..
layout(std430, binding = 2) buffer B { vec4 Rc[]; };
layout(binding = 3) uniform sampler2DArray edgeW;                   // D59 rows from oy; bit 20 of opening: one value per 2 x 2 px (D115)
layout(std430, binding = 4) readonly buffer K_ { vec4 blk[]; };      // D87: fine-motion blocks (fm_fmed.comp), w = local non-rigidity
layout(std430, binding = 5) buffer U_ { vec4 Ru[]; };                // D87: sum of r of frames whose motion deforms here
#ifndef U_LO
#define U_LO 0.15
#define U_HI 0.5
#endif
float edgeAt(ivec2 g, int i, int k) { return (pc.opening & 512) == 0 || (pc.opening & 2048) != 0 ? 1.0 : texelFetch(edgeW, (pc.opening & 1048576) != 0 ? ivec3((4 * g.x + i) >> 1, g.y >> 1, k) : ivec3(4 * g.x + i, g.y, k), 0).x; }
void main() {
    ivec2 g = ivec2(gl_GlobalInvocationID.xy);
    int QW = (pc.W + 3) >> 2;
    if (g.x >= QW || g.y >= pc.oh) return;
    ivec2 s = g + ivec2(0, pc.oy - pc.sy);
    vec2 ty = vec2(float(g.y + pc.oy) + 0.5) / float(pc.T);
    float hy = clamp(1.0 - 2.0 * abs(ty.x - floor(ty.x + 0.5)), 0.0, 1.0);
    vec4 tx = (float(4 * g.x) + vec4(0.5, 1.5, 2.5, 3.5)) / float(pc.T), hx = clamp(1.0 - 2.0 * abs(tx - floor(tx + 0.5)), 0.0, 1.0);
    vec4 sum = vec4(0), usum = vec4(0);
    bool fineOn = (pc.opening & 512) != 0 && pc.T == 4;
    uvec4 res = uvec4(0);
    for (int k = 0; k < pc.ry; ++k) {
        float uk = 0.0;
        if (fineOn) {                                   // rms spread of the median-filtered block vectors around this block (raw px)
            int nb = pc.W >> 2, mb = pc.H >> 2, base = k * nb * mb;
            ivec2 bb = ivec2(min(g.x, nb - 1), min((g.y + pc.oy) >> 2, mb - 1));
            vec2 mu = vec2(0), vv[9];
            for (int j = 0; j < 9; ++j) { ivec2 q = clamp(bb + ivec2(j % 3 - 1, j / 3 - 1), ivec2(0), ivec2(nb - 1, mb - 1)); vv[j] = blk[base + q.y * nb + q.x].xy; mu += vv[j]; }
            mu /= 9.0;
            float sp = 0.0;
            for (int j = 0; j < 9; ++j) sp += dot(vv[j] - mu, vv[j] - mu);
            uk = smoothstep(U_LO, U_HI, sqrt(sp / 9.0));
        }
        vec4 a = vec4(1), b = vec4(1), c = vec4(1), d = vec4(1);      // minimum for each of the four pixels: own, vertical, horizontal
        uvec4 own = uvec4(0);
#ifdef ROB_OPEN
        if ((pc.opening & 255) != 0) {
            int rn = (pc.opening & 255) == 2 ? 6 : 3;
            for (int j = -rn; j <= rn; ++j) {
                int y = clamp(s.y + j, max(0, -pc.sy), pc.H - 1 - pc.sy);
                uvec4 m = texelFetch(R, ivec3(s.x, y, k), 0);
                uvec4 l = s.x > 0 ? texelFetch(R, ivec3(s.x - 1, y, k), 0) : m;             // replicate at the border (max must not see 1.0 taps)
                uvec4 n = s.x + 1 < QW ? texelFetch(R, ivec3(s.x + 1, y, k), 0) : m;
                if (j == 0) own = m;
                vec4 p2 = unpackUnorm4x8(l.z), p3 = unpackUnorm4x8(l.w), p4 = unpackUnorm4x8(m.x), p5 = unpackUnorm4x8(m.y),
                     p6 = unpackUnorm4x8(m.z), p7 = unpackUnorm4x8(m.w), p8 = unpackUnorm4x8(n.x), p9 = unpackUnorm4x8(n.y);
                vec4 r0, r1, r2, r3;
                if ((pc.opening & 255) == 2) {
                    r0 = max(max(max(p2, p3), p4), max(p5, p6));
                    r1 = max(max(max(p3, p4), p5), max(p6, p7));
                    r2 = max(max(max(p4, p5), p6), max(p7, p8));
                    r3 = max(max(max(p5, p6), p7), max(p8, p9));
                } else {
                    r0 = max(max(p3, p4), p5);
                    r1 = max(max(p4, p5), p6);
                    r2 = max(max(p5, p6), p7);
                    r3 = max(max(p6, p7), p8);
                }
                a = min(a, r0); b = min(b, r1); c = min(c, r2); d = min(d, r3);
            }
        } else
#endif
        for (int j = -2; j <= 2; ++j) {
            int y = clamp(s.y + j, max(0, -pc.sy), pc.H - 1 - pc.sy);
            uvec4 m = texelFetch(R, ivec3(s.x, y, k), 0);
            uvec4 l = s.x > 0 ? texelFetch(R, ivec3(s.x - 1, y, k), 0) : uvec4(0xffffffffu), n = s.x + 1 < QW ? texelFetch(R, ivec3(s.x + 1, y, k), 0) : uvec4(0xffffffffu);
            if (j == 0) own = m;
            vec4 p2 = unpackUnorm4x8(l.z), p3 = unpackUnorm4x8(l.w), p4 = unpackUnorm4x8(m.x), p5 = unpackUnorm4x8(m.y), p6 = unpackUnorm4x8(m.z),
                 p7 = unpackUnorm4x8(m.w), p8 = unpackUnorm4x8(n.x), p9 = unpackUnorm4x8(n.y), e = min(p4, p5), f = min(p6, p7);
            a = min(a, min(min(p2, p3), min(e, p6)));
            b = min(b, min(p3, min(e, f)));
            c = min(c, min(p8, min(e, f)));
            d = min(d, min(min(p5, f), min(p8, p9)));
        }
    // 255 = outside. Not "== 1.0": Mali unpacks 255 to slightly less than 1 (F43).
#define FIN(v, o, i) { vec4 q = unpackUnorm4x8(o); v = mix(min(v * (255.0 / 254.0), vec4(1)), vec4(0), greaterThan(q, vec4(0.998)));  \
        float w = min(v.x + hy * (min(v.x, v.y) - v.x), v.x + hx[i] * (min(v.x, v.z) - v.x)) * edgeAt(g, i, k); uint u = uint(w * 255.0 + 0.5); res[i] |= u << (8 * k); sum[i] += float(u) / 255.0; usum[i] += uk * float(u) / 255.0; }
        FIN(a, own.x, 0)
        FIN(b, own.y, 1)
        FIN(c, own.z, 2)
        FIN(d, own.w, 3)
    }
    imageStore(r, g, res);
    int i = g.y * QW + g.x;
    Rc[i] = pc.first != 0 ? sum : Rc[i] + sum;
    Ru[i] = pc.first != 0 ? usum : Ru[i] + usum;
}

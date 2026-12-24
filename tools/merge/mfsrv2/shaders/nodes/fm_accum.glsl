// SPDX-License-Identifier: Apache-2.0
// Body of fm_accum.comp / fm_accum_long.comp (see fm_accum.comp).
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
#include "strip.glsl"
layout(binding = 0) uniform sampler2DArray quads;
layout(binding = 1) uniform sampler2DArray om;                          // linear
layout(binding = 2) uniform usampler2D r;                               // four pixels per texel, four 8-bit r each (fm_rfinal.comp)
#ifdef FLOW_BUF
layout(std430, binding = 3) readonly buffer D_ { vec4 flow[]; };        // per moving frame: NX * NY tiles
#else
layout(binding = 3) uniform sampler2DArray blkT;                  // block motion (x, y, span, w), one layer per frame of the batch
#endif
layout(std430, binding = 4) readonly buffer I { vec4 info[]; };         // per layer: frame index, first quad row, rows, 1 / gain
layout(std430, binding = 5) buffer E { uint A[]; };                     // per output pixel three words: num.rgb den.rgb in FP16 (D117)
#ifdef LONG_FRAMES
layout(std430, binding = 6) buffer C_ { float Rc[]; };                  // sum of r (fm_rfinal.glsl): a frame of other exposure adds its D72 factor
#endif
#ifdef NET                                                              // D122: KernelNet
layout(binding = NET) uniform sampler2D netM;                           // whole image, half resolution
#include "pk_m.glsl"
#endif
#include "fm_window.glsl"
#ifndef KW_MOVE
#define KW_MOVE 1.0
#define KW_LO 0.4
#define KW_HI 1.2
#endif
void pixel(ivec2 u, out vec3 num, out vec3 den) {
    ivec2 p, N = ivec2(pc.W, pc.H);
    vec2 o;
    num = den = vec3(0);
    outToRaw(u, p, o);
    ivec2 at = p;
    p.y += pc.oy;
    ivec2 t = min(p / pc.T, ivec2(pc.NX, pc.NY) - 1);
    vec2 one = 1.0 / vec2(textureSize(om, 0).xy);
#ifdef NET
    vec3 net = netAt(p, o);
#endif
    vec4 ws = unpackUnorm4x8(perQuad() ? texelFetch(r, at >> 1, 0).x : texelFetch(r, ivec2(at.x >> 2, at.y), 0)[at.x & 3]);
    for (int k = 0; k < pc.ry; ++k) {
        float w = ws[k];
        if (w <= 0.0) continue;
        vec4 f = info[k];
#ifdef FLOW_BUF
        vec4 fl = flow[int(f.x) * pc.NX * pc.NY + t.y * pc.NX + t.x];
#else
        vec4 fl = texelFetch(blkT, ivec3(t, k), 0);
#endif
        vec2 v = o + fl.xy, rn = floor(v + 0.5);
        ivec2 c = p + ivec2(rn), odd = c & 1, q = (c - 1) >> 1;         // centre sample; first of the 2x2 quads
        // covariance at the sample position, clamped to the quad grid
        vec2 x = clamp((vec2(p) + v) * 0.5 - 0.25, vec2(0), vec2(N / 2 - 1));
        vec3 m = textureLod(om, vec3((x.x + 0.5) * one.x, (x.y - f.y + 0.5) * one.y, k), 0.0).xyz;
#ifdef NET
        m = netOmega(net, m);
#endif
        vec3 inv = vec3(m.z, -2.0 * m.y, m.x) * (0.5 / (m.x * m.z - m.y * m.y));
        // D87: where the motion varies between tiles (span: wind, water, people) the registration is uncertain at the sub-pixel
        // scale; thin kernels then print the misplaced samples as a checker. Kernel scale x KW_MOVE there (variance x KW_MOVE^2).
        float km = mix(1.0, KW_MOVE, smoothstep(KW_LO, KW_HI, fl.z));
        inv /= km * km;
        ivec3 a = ivec3(q - ivec2(0, int(f.y)), k), b = a + ivec3(1, 1, 0), hiq = ivec3(N.x / 2 - 1, int(f.z) - 1, k);
        a = max(a, ivec3(0, 0, k));
        b = min(b, hiq);
        a = min(a, hiq);
        b = max(b, ivec3(0, 0, k));
        vec4 S = vec4(0), D = vec4(0);
        window(texelFetch(quads, a, 0), texelFetch(quads, ivec3(b.x, a.y, k), 0), texelFetch(quads, ivec3(a.x, b.y, k), 0), texelFetch(quads, b, 0), inv, rn - v, odd,
               max(vec2(-c), vec2(-2)), min(vec2(N - 1 - c), vec2(2)), S, D);
        if ((pc.opening & 65536) != 0 && abs(f.w - 1.0) > 0.05 * f.w) {
            // D72 (pipeline.py exposure_weight): a frame of gain g = 1 / f.w counts by its noise, (a y + b) g^2 / (a g y + b) frames, y = the
            // window's level at the reference exposure (green black); faded back to 1 as its raw level nears clipping (0.8 -> 0.9 of white)
            float g = 1.0 / f.w, y = max((dot(S, vec4(65535.0)) - pc.bl1 * dot(D, vec4(1.0))) / (max(dot(D, vec4(1.0)), 1e-20) * (pc.white - pc.bl1)), 0.0) * f.w;
            // the factor lies between g (shot noise) and g^2 (read noise); a fitted b < 0 made it negative in dark areas (Sea colour blobs)
            float e = clamp((pc.a1 * y + pc.b1) * g * g / max(pc.a1 * g * y + pc.b1, 1e-12), min(g, g * g), max(g, g * g));
#ifndef NO_MOVE_CAP
            // D106: where things move, a g times longer frame is smeared g times more, and an error of its motion would print g times stronger
            e = mix(e, min(e, f.w), smoothstep(KW_LO, KW_HI, fl.z));
#endif
            e = mix(e, 1.0, clamp((y * g - 0.8) / 0.1, 0.0, 1.0));
#ifdef LONG_FRAMES
            if (u.x % pc.S == 0 && u.y % pc.S == 0 && (!perQuad() || ((at.x | at.y) & 1) == 0)) Rc[rcAt(at)] += w * (e - 1.0);   // one output pixel per raw pixel or quad
#endif
            w *= e;
        }
        S = w * (S * 65535.0 - D * vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3)) / (pc.white - vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3)) * f.w;
        D *= w;
        num += vec3(S.x, S.y + S.z, S.w);
        den += vec3(D.x, D.y + D.z, D.w);
    }
}
void main() {
    ivec2 u = ivec2(gl_GlobalInvocationID.xy) * ivec2(2, 1);
    int OW = pc.W * pc.S, i = 3 * (u.y * OW + u.x);
    if (u.x >= OW || u.y >= pc.oh * pc.S) return;
    vec3 n0, d0, n1, d1;
    pixel(u, n0, d0);
    pixel(u + ivec2(1, 0), n1, d1);
    if (pc.first == 0) {
        vec2 a = unpackHalf2x16(A[i]), b = unpackHalf2x16(A[i + 1]), c = unpackHalf2x16(A[i + 2]);
        n0 += vec3(a, b.x), d0 += vec3(b.y, c);
        a = unpackHalf2x16(A[i + 3]), b = unpackHalf2x16(A[i + 4]), c = unpackHalf2x16(A[i + 5]);
        n1 += vec3(a, b.x), d1 += vec3(b.y, c);
    }
    A[i] = packHalf2x16(n0.xy), A[i + 1] = packHalf2x16(vec2(n0.z, d0.x)), A[i + 2] = packHalf2x16(d0.yz);
    A[i + 3] = packHalf2x16(n1.xy), A[i + 4] = packHalf2x16(vec2(n1.z, d1.x)), A[i + 5] = packHalf2x16(d1.yz);
}

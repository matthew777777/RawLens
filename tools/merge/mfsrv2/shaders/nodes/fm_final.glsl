// SPDX-License-Identifier: Apache-2.0
// Body of fm_final.comp / fm_final_net.comp.
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
#include "strip.glsl"
layout(binding = 0) uniform sampler2D quads;
layout(binding = 1) uniform sampler2D om;                     // linear
layout(std430, binding = 2) readonly buffer C { float Rc[]; };          // rows of (W + 3) / 4 * 4
layout(std430, binding = 3) readonly buffer D_ { uint A[]; };          // see fm_accum.comp
layout(std430, binding = 4) writeonly buffer F { float rgb[]; };
layout(binding = 5) uniform sampler2D greenPlane;                   // D60: green of the reference region (fm_green3.comp)
layout(std430, binding = 6) writeonly buffer DW { vec4 dw[]; };        // D87: weight field d and burst share for fm_phase.comp;
                                                                       // D92 (opening bit 18): the single-frame image instead (scene gate)
layout(std430, binding = 7) readonly buffer RU { float Ru[]; };          // D87: r of frames whose motion deforms here (fm_rfinal.comp)
#ifdef NET
layout(binding = NET) uniform sampler2D netM;
#include "pk_m.glsl"
#endif
#include "fm_demosaic.glsl"
float omegaQuad(vec3 m, vec2 d, float s, float add) {                 // d^T (s Omega + add I)^-1 d / 2
    vec3 o = s * m + vec3(add, 0.0, add);
    return 0.5 * (o.z * d.x * d.x - 2.0 * o.y * d.x * d.y + o.x * d.y * d.y) / (o.x * o.z - o.y * o.y);
}
// D60: demosaic of the reference alone (single.py reconstruct): green along the kernels, red and blue follow it by their local ratio
#ifndef GUIDE_SIGMAS
#define GUIDE_SIGMAS 3.0                                              // D89: 0 = off
#endif
vec3 demosaic(ivec2 p, vec2 o, vec3 m) {
    float a = mosaicA(), b = mosaicB(), gn = 0.0, gd = 0.0;
    float g0 = texelFetch(greenPlane, regionRow(mirrorP(p)), 0).x;     // D89: green at the output pixel
    float gi = 0.5 / max(GUIDE_SIGMAS * GUIDE_SIGMAS * 2.0 * (a * max(g0, 0.0) + b), 1e-12);
    vec2 n = vec2(0), d = vec2(0), l = vec2(0), d2 = vec2(0);
    for (int dy = -2; dy <= 2; ++dy)
        for (int dx = -2; dx <= 2; ++dx) {
            ivec2 g = p + ivec2(dx, dy), h = mirrorP(g);
            vec2 e = vec2(dx, dy) - o;
            float gr = texelFetch(greenPlane, regionRow(h), 0).x;
            float w = exp(-min(omegaQuad(m, e, 2.0, 0.0), MAX_EXPONENT));
            gn += w * gr, gd += w;
            int s = siteOf(h);
            if (s == 1) continue;
            w = exp(-min(omegaQuad(m, e, 4.0, 0.6), MAX_EXPONENT));
            // D89: a red / blue sample across a colour edge sits on another green: weight by green similarity (floor keeps d > 0)
            if (GUIDE_SIGMAS > 0.0) w *= exp(-min((gr - g0) * (gr - g0) * gi, MAX_EXPONENT)) + 1e-4;
            ivec2 q = ivec2(h.x >> 1, clamp((h.y >> 1) - (pc.ry >> 1), 0, (pc.rh >> 1) - 1));
            float j = norm(texelFetch(quads, q, 0))[(h.y & 1) * 2 + (h.x & 1)];
            int k = s >> 1;
            n[k] += w * j, d[k] += w, l[k] += w * gr, d2[k] += w * w;
        }
    float G = gn / gd;
    vec2 C = n / d, L = l / d, nu = (a * max(L, vec2(0)) + b) * d2 / (d * d);
    vec2 rb = C + clamp(C * L / (L * L + nu), vec2(0), vec2(2.0)) * (G - L);
    return vec3(rb.x, G, rb.y);
}
#ifndef PH_LO
#define PH_LO 0.2
#define PH_HI 0.6
#endif
#ifndef FB_LO
#define FB_LO 3.0
#define FB_HI 6.0
#endif
#ifndef FB_DARK_LO
#define FB_DARK_LO 1.0
#define FB_DARK_HI 3.0
#define FB_SNR_LO 6.0
#define FB_SNR_HI 14.0
#endif
// D61: share of the burst merge, from Rc blurred (sigma 1.5 raw px) inside the strip
float burstShare(ivec2 p) {
    float s = 0.0, ws = 0.0, gs = 0.0;
    for (int dy = -4; dy <= 4; ++dy)
        for (int dx = -4; dx <= 4; ++dx) {
            ivec2 q = clamp(p + ivec2(dx, dy), ivec2(0), ivec2(pc.W - 1, pc.oh - 1));
            float w = exp(-float(dx * dx + dy * dy) / 4.5);
            s += w * Rc[rcAt(q)], ws += w;
            gs += w * texelFetch(greenPlane, regionRow(mirrorP(p + ivec2(dx, dy) + ivec2(0, pc.oy))), 0).x;
        }
    // D107: one frame alone is worst where it is darkest (coloured dots), and the sparse-sampling checker D86 avoids is below the noise there
    float y = max(gs / ws, 0.0), snr = y / sqrt(max(mosaicA() * y + mosaicB(), 1e-12)), t = smoothstep(FB_SNR_LO, FB_SNR_HI, snr);
    float lo = mix(FB_DARK_LO, FB_LO, t), hi = mix(FB_DARK_HI, FB_HI, t);
    float u = clamp((s / ws - lo) / (hi - lo), 0.0, 1.0);   // D75 / D86: 3 -> 6 merged frames (single.py SWITCH)
    return u * u * (3.0 - 2.0 * u);
}
#include "fm_gather.glsl"
#define CAPPED
#include "fm_window.glsl"
void main() {
    ivec2 u = ivec2(gl_GlobalInvocationID.xy);
    if (u.x >= pc.W * pc.S || u.y >= pc.oh * pc.S) return;
    ivec2 p;
    vec2 o;
    outToRaw(u, p, o);
    int i = u.y * pc.W * pc.S + u.x;
    bool demo = (pc.opening & 256) != 0;                                   // D60 / D61 on
    float share = pc.first != 0 ? 0.0 : 1.0;
    if (demo && pc.first == 0 && pc.rMax >= 0.0 && Rc[rcAt(p)] < FB_HI + 1.5) share = burstShare(p);
    bool few = !demo && (pc.first != 0 || (pc.rMax >= 0.0 && Rc[rcAt(p)] < pc.rMax));   // first = 1: no moving frame
    vec3 n = vec3(0), d = vec3(0);
    if (!few) {
        vec2 a = unpackHalf2x16(A[3 * i]), b = unpackHalf2x16(A[3 * i + 1]), c = unpackHalf2x16(A[3 * i + 2]);
        n = vec3(a, b.x), d = vec3(b.y, c);
    }
    p.y += pc.oy;
    vec3 fb = vec3(0);
    bool sgOut = demo && (pc.opening & 262144) != 0;                       // D92: the gate needs the single-frame image everywhere
    if (demo && (share < 1.0 || sgOut)) {
        vec2 x = clamp((vec2(p) + o) * 0.5 - 0.25, vec2(0), vec2(ivec2(pc.W, pc.H) / 2 - 1)) - vec2(0, pc.ry >> 1);
        fb = demosaic(p, o, textureLod(om, (x + 0.5) / vec2(textureSize(om, 0)), 0.0).xyz);
    }
    if (few) gather(p, o, 1.0, 2, C_FALLBACK, n, d);
    else if (share > 0.0) {                                                             // the centre sample is p itself: |o| < 1/2
        ivec2 N = ivec2(pc.W, pc.H), q = (p - 1) >> 1, hi = ivec2(N.x, pc.rh) / 2 - 1;
        vec2 x = clamp((vec2(p) + o) * 0.5 - 0.25, vec2(0), vec2(N / 2 - 1)) - vec2(0, pc.ry >> 1);
        vec3 m = textureLod(om, (x + 0.5) / vec2(textureSize(om, 0)), 0.0).xyz;
#ifdef NET
        m = netOmega(netAt(p, o), m);
#endif
        ivec2 a = clamp(q - ivec2(0, pc.ry >> 1), ivec2(0), hi), b = clamp(q + 1 - ivec2(0, pc.ry >> 1), ivec2(0), hi);
        vec4 S = vec4(0), D = vec4(0);
        window(texelFetch(quads, a, 0), texelFetch(quads, ivec2(b.x, a.y), 0), texelFetch(quads, ivec2(a.x, b.y), 0), texelFetch(quads, b, 0),
               vec3(m.z, -2.0 * m.y, m.x) * (0.5 / (m.x * m.z - m.y * m.y)), -o, p & 1, max(vec2(-p), vec2(-2)), min(vec2(N - 1 - p), vec2(2)), S, D);
        S = (S * 65535.0 - D * vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3)) / (pc.white - vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3));
        vec3 sr = vec3(S.x, S.y + S.z, S.w), dr = vec3(D.x, D.y + D.z, D.w);
        n += sr;
        d += dr;
    }
    // D87 gate: only where moving frames were rejected here (non-rigid motion: wind, water, people) do the frames disagree, and only
    // there does an alternating weight field print as alternating values; with good registration the merge's Nyquist detail is real
    if (sgOut) dw[i] = vec4(fb, 0.0);
    else if ((pc.opening & 2097152) != 0) {
        int ri = (p.y - pc.oy) * ((pc.W + 3) & ~3) + p.x;                  // bit 21: fm_phase follows (needs Rc and Ru per pixel)
        float rej = 1.0 - (Rc[ri] - Ru[ri]) / max(pc.rMax * 19.0 / 8.0, 1.0);   // rejected or deforming share of the moving frames
        dw[i] = vec4(d, few ? 0.0 : share * smoothstep(PH_LO, PH_HI, rej));
    }
    n = share > 0.0 ? n / d : fb;
    if (share > 0.0 && share < 1.0) n = fb + share * (n - fb);
    rgb[3 * i] = n.r, rgb[3 * i + 1] = n.g, rgb[3 * i + 2] = n.b;
}

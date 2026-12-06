// SPDX-FileCopyrightText: 2022-2026 darktable developers
// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Opposed highlight reconstruction on the direct-RAW GLES path (darktable basic.cl,
// same algorithm as spirv/opposed.vk.glsl). Reads the uint16 sensor codes, so the
// sensor-domain clip test and references need no unshading and no CPU float plane.
// Modes: 0 clip mask (3x3 cells), 1 dilate, 2 row segment sums, 3 per-row reduce
// into the SSBO, 4 in-place rebuild of the shaded R32F CFA inside the clip ROI.
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
precision highp image2D;
precision highp uimage2D;
layout(local_size_x = 8, local_size_y = 8) in;

uniform highp usampler2D u_raw;
uniform sampler2D u_lens;
uniform ivec2 u_size;
uniform ivec2 u_sensor_origin;
uniform ivec4 u_fc;
uniform vec4 u_black;
uniform float u_white;
uniform ivec2 u_lens_size;
uniform ivec4 u_active;
uniform int u_apply_lens;
uniform int u_mode;
uniform vec3 u_balance;
uniform vec3 u_chroma;
uniform ivec4 u_roi;
layout(binding = 0, r32f) uniform highp image2D img_cfa;
layout(binding = 1, r32ui) uniform highp uimage2D img_mask;
layout(binding = 2, r32ui) uniform highp uimage2D img_dilated;
layout(binding = 3, rgba32f) writeonly uniform highp image2D img_seg;
uniform sampler2D u_seg;
layout(std430, binding = 0) buffer Rows { float rows[]; };

const float CLIP = 0.987;
const int SEG = 512;

int phaseIndex(ivec2 p) { return ((p.y & 1) << 1) | (p.x & 1); }
int colorAt(ivec2 p) {
    int phase = phaseIndex(p);
    return phase == 0 ? u_fc.x : phase == 1 ? u_fc.y : phase == 2 ? u_fc.z : u_fc.w;
}
float sensorAt(ivec2 p) {
    int phase = phaseIndex(p);
    float black = phase == 0 ? u_black.x : phase == 1 ? u_black.y : phase == 2 ? u_black.z : u_black.w;
    return (float(texelFetch(u_raw, p, 0).r) - black) / (u_white - black);
}
float lensGain(ivec2 p) {
    if (u_apply_lens == 0) return 1.0;
    ivec2 sensor = u_sensor_origin + p;
    int activeWidth = u_active.z - u_active.x;
    int activeHeight = u_active.w - u_active.y;
    float nx = activeWidth == 1 ? 0.0 : float(sensor.x - u_active.x) / float(activeWidth - 1);
    float ny = activeHeight == 1 ? 0.0 : float(sensor.y - u_active.y) / float(activeHeight - 1);
    vec2 mapPosition = clamp(vec2(nx, ny), 0.0, 1.0) * vec2(u_lens_size - ivec2(1));
    ivec2 p0 = ivec2(floor(mapPosition));
    ivec2 p1 = min(p0 + ivec2(1), u_lens_size - ivec2(1));
    vec2 t = mapPosition - vec2(p0);
    vec4 top = mix(texelFetch(u_lens, p0, 0), texelFetch(u_lens, ivec2(p1.x, p0.y), 0), t.x);
    vec4 bottom = mix(texelFetch(u_lens, ivec2(p0.x, p1.y), 0), texelFetch(u_lens, p1, 0), t.x);
    vec4 gains = mix(top, bottom, t.y);
    int color = colorAt(p);
    int channel = color == 0 ? 0 : color == 2 ? 3 : ((sensor.y & 1) == 0 ? 1 : 2);
    return gains[channel];
}
float bal(int c) { return c == 0 ? u_balance.x : c == 1 ? u_balance.y : u_balance.z; }
float refavg(ivec2 q) {
    vec3 mean = vec3(0.0); vec3 cnt = vec3(0.0);
    // Upstream's exclusive maxrow-1/maxcol-1 limits, including borders.
    for (int yy = max(0, q.y - 1); yy < min(u_size.y - 1, q.y + 2); ++yy)
        for (int xx = max(0, q.x - 1); xx < min(u_size.x - 1, q.x + 2); ++xx) {
            ivec2 s = ivec2(xx, yy);
            int c = colorAt(s); float r = max(0.0, sensorAt(s));
            if (c == 0) { mean.x += r; cnt.x += 1.0; }
            else if (c == 1) { mean.y += r; cnt.y += 1.0; }
            else { mean.z += r; cnt.z += 1.0; }
        }
    mean = mix(vec3(0.0), pow(u_balance * mean / max(cnt, vec3(1.0)), vec3(1.0 / 3.0)), greaterThan(cnt, vec3(0.0)));
    vec3 opp = 0.5 * vec3(mean.y + mean.z, mean.x + mean.z, mean.x + mean.y);
    int cc = colorAt(q);
    float v = cc == 0 ? opp.x : cc == 1 ? opp.y : opp.z;
    return v * v * v / bal(cc);
}

void main() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    ivec2 mw = u_size / 3;
    if (u_mode == 0) {
        if (any(greaterThanEqual(q, mw))) return;
        uint m = 0u;
        for (int y = 3 * q.y; y < 3 * q.y + 3; ++y)
            for (int x = 3 * q.x; x < 3 * q.x + 3; ++x)
                if (sensorAt(ivec2(x, y)) >= CLIP) m |= 1u << uint(colorAt(ivec2(x, y)));
        imageStore(img_mask, q, uvec4(m));
    } else if (u_mode == 1) {
        if (any(greaterThanEqual(q, mw))) return;
        uint m = imageLoad(img_mask, q).x;
        if (q.x >= 3 && q.y >= 3 && q.x < mw.x - 3 && q.y < mw.y - 3)
            for (int y = -3; y <= 3; ++y) for (int x = -3; x <= 3; ++x)
                if (abs(x) != 3 || abs(y) != 3) m |= imageLoad(img_mask, q + ivec2(x, y)).x;
        imageStore(img_dilated, q, uvec4(m));
    } else if (u_mode == 2) {
        int segs = (u_size.x + SEG - 1) / SEG;
        if (q.x >= segs || q.y >= u_size.y) return;
        vec3 sums = vec3(0.0); vec3 counts = vec3(0.0); float clipped = 0.0;
        int minX = u_size.x; int maxX = -1;
        int x1 = min(u_size.x, (q.x + 1) * SEG);
        for (int x = q.x * SEG; x < x1; ++x) {
            ivec2 s = ivec2(x, q.y);
            int c = colorAt(s); float v = sensorAt(s);
            // Upstream mask is planar with linear row/3*mwidth+col/3 addressing.
            int ix = (q.y / 3) * mw.x + x / 3;
            uint m = ix < mw.x * mw.y ? imageLoad(img_dilated, ivec2(ix % mw.x, ix / mw.x)).x : 0u;
            bool nearClip = (m & (1u << uint(c))) != 0u;
            bool isClipped = v >= CLIP;
            if (nearClip && !isClipped && v > 0.2 * CLIP) {
                float d = v - refavg(s);
                if (c == 0) { sums.x += d; counts.x += 1.0; }
                else if (c == 1) { sums.y += d; counts.y += 1.0; }
                else { sums.z += d; counts.z += 1.0; }
            }
            if (nearClip) clipped += 1.0;
            if (isClipped) { minX = min(minX, x); maxX = max(maxX, x); }
        }
        imageStore(img_seg, ivec2(q.x * 3, q.y), vec4(sums, clipped));
        imageStore(img_seg, ivec2(q.x * 3 + 1, q.y), vec4(counts, 0.0));
        imageStore(img_seg, ivec2(q.x * 3 + 2, q.y), vec4(float(minX), float(maxX), 0.0, 0.0));
    } else if (u_mode == 3) {
        if (q.x != 0 || q.y >= u_size.y) return;
        int segs = (u_size.x + SEG - 1) / SEG;
        vec4 a = vec4(0.0); vec4 b = vec4(0.0); float lo = float(u_size.x); float hi = -1.0;
        for (int s = 0; s < segs; ++s) {
            a += texelFetch(u_seg, ivec2(s * 3, q.y), 0);
            b += texelFetch(u_seg, ivec2(s * 3 + 1, q.y), 0);
            vec4 r = texelFetch(u_seg, ivec2(s * 3 + 2, q.y), 0);
            lo = min(lo, r.x); hi = max(hi, r.y);
        }
        int o = q.y * 12;
        rows[o] = a.x; rows[o + 1] = a.y; rows[o + 2] = a.z; rows[o + 3] = a.w;
        rows[o + 4] = b.x; rows[o + 5] = b.y; rows[o + 6] = b.z; rows[o + 7] = 0.0;
        rows[o + 8] = lo; rows[o + 9] = hi;
    } else if (u_mode == 5) {
        // Whole-frame reduce (OpposedHighlights.reduce) into rows[h*12 ..]: no CPU readback.
        if (q.x != 0 || q.y != 0) return;
        vec3 sums = vec3(0.0); vec3 counts = vec3(0.0); float any = 0.0;
        for (int y = 0; y < u_size.y; ++y) {
            int o = y * 12;
            sums += vec3(rows[o], rows[o + 1], rows[o + 2]);
            counts += vec3(rows[o + 4], rows[o + 5], rows[o + 6]);
            if (rows[o + 9] >= rows[o + 8]) any = 1.0;
        }
        vec3 chroma = mix(vec3(0.0), sums / max(counts, vec3(1.0)), greaterThan(counts, vec3(100.0)));
        int t = u_size.y * 12;
        rows[t] = chroma.x; rows[t + 1] = chroma.y; rows[t + 2] = chroma.z; rows[t + 3] = any;
    } else {
        int t = u_size.y * 12;
        if (rows[t + 3] == 0.0) return;
        vec3 gpuChroma = vec3(rows[t], rows[t + 1], rows[t + 2]);
        if (any(greaterThanEqual(q, u_roi.zw))) return;
        q += u_roi.xy;
        // Rows without clipped pixels have nothing to rebuild.
        if (rows[q.y * 12 + 9] < rows[q.y * 12 + 8]) return;
        float v = sensorAt(q);
        if (v < CLIP) return;
        int c = colorAt(q);
        vec3 ch = u_mode == 6 ? gpuChroma : u_chroma;
        float reconstructed = refavg(q) + (c == 0 ? ch.x : c == 1 ? ch.y : ch.z);
        if (reconstructed > v) {
            float original = imageLoad(img_cfa, q).x;
            imageStore(img_cfa, q, vec4(max(original, reconstructed * lensGain(q))));
        }
    }
}

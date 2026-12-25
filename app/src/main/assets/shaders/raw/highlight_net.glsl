// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Highlight recovery on the direct-RAW GLES path: rebuilds the clipped sites of the shaded Bayer frame with the highlight network's
// answer per block (cpp/highlight, recoverBayer is the CPU twin: keep both the same). Reads the sensor codes, before lens shading.
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
precision highp image2D;
layout(local_size_x = 8, local_size_y = 8) in;

uniform highp usampler2D u_raw;
uniform sampler2D u_lens;
uniform sampler2D u_guide;        // log R - G, log B - G (white-balanced), slope, dome of a fully clipped core
uniform ivec2 u_guide_size;
uniform float u_block;            // sensor pixels per guide texel
uniform ivec2 u_size;
uniform ivec2 u_sensor_origin;
uniform ivec4 u_fc;
uniform vec4 u_black;
uniform float u_white;
uniform ivec2 u_lens_size;
uniform ivec4 u_active;
uniform int u_apply_lens;
uniform vec3 u_balance;
layout(binding = 0, r32f) uniform highp image2D img_cfa;

const float LO = 0.97, HI = 0.987, EPS = 1e-3;

int phaseIndex(ivec2 p) { return ((p.y & 1) << 1) | (p.x & 1); }
int colorAt(ivec2 p) { return u_fc[phaseIndex(p)]; }
float sensorAt(ivec2 p) {
    float black = u_black[phaseIndex(p)];
    return min((float(texelFetch(u_raw, p, 0).r) - black) / (u_white - black), 1.0);
}
float soft(float v) { float t = clamp((v - LO) / (HI - LO), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
float lensGain(ivec2 p, int color) {      // raw/preprocess.glsl
    if (u_apply_lens == 0) return 1.0;
    ivec2 sensor = u_sensor_origin + p;
    vec2 span = vec2(max(u_active.zw - u_active.xy - 1, ivec2(1)));
    vec2 at = clamp(vec2(sensor - u_active.xy) / span, 0.0, 1.0) * vec2(u_lens_size - 1);
    ivec2 a = ivec2(floor(at)), b = min(a + 1, u_lens_size - 1);
    vec2 t = at - vec2(a);
    vec4 g = mix(mix(texelFetch(u_lens, a, 0), texelFetch(u_lens, ivec2(b.x, a.y), 0), t.x),
                 mix(texelFetch(u_lens, ivec2(a.x, b.y), 0), texelFetch(u_lens, b, 0), t.x), t.y);
    return color == 0 ? g.x : color == 2 ? g.w : (sensor.y & 1) == 0 ? g.y : g.z;
}
vec4 guideAt(ivec2 p) {
    vec2 at = clamp((vec2(p) + 0.5) / u_block - 0.5, vec2(0.0), vec2(u_guide_size - 1));
    ivec2 a = ivec2(at), b = min(a + 1, u_guide_size - 1);
    vec2 t = at - vec2(a);
    return mix(mix(texelFetch(u_guide, a, 0), texelFetch(u_guide, ivec2(b.x, a.y), 0), t.x),
               mix(texelFetch(u_guide, ivec2(a.x, b.y), 0), texelFetch(u_guide, b, 0), t.x), t.y);
}

void main() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(q, u_size))) return;
    float own = sensorAt(q), m = soft(own);
    if (m <= 0.0) return;
    vec3 sum = vec3(0.0), count = vec3(0.0), alive = vec3(0.0);
    for (int y = max(q.y - 1, 0); y <= min(q.y + 1, u_size.y - 1); ++y)
        for (int x = max(q.x - 1, 0); x <= min(q.x + 1, u_size.x - 1); ++x) {
            int c = colorAt(ivec2(x, y));
            float v = sensorAt(ivec2(x, y));
            sum[c] += max(v, EPS); count[c] += 1.0; alive[c] += 1.0 - soft(v);
        }
    vec3 lwb = log(u_balance / u_balance.y);
    vec3 n = max(count, vec3(1.0));
    vec3 l = log(mix(vec3(1.0), sum / n, greaterThan(count, vec3(0.0)))) + lwb, s = alive / n;
    vec4 f = guideAt(q);
    vec3 D = vec3(f.x, 0.0, f.y), r = l - D;
    int c = colorAt(q), a = c == 0 ? 1 : 0, b = c == 2 ? 1 : 2;
    float z = (s[a] * r[a] + s[b] * r[b]) / (s[a] + s[b] + 1e-4);
    if (c == 1) z += f.z * s.x * s.z * (r.x - r.z);
    vec3 floors = lwb - D;
    float core = max(floors.x, max(floors.y, floors.z)) + f.w;
    float t = 1.0 - (1.0 - s[a]) * (1.0 - s[b]);
    float mine = log(max(own, EPS)) + lwb[c], d = m * (D[c] + t * z + (1.0 - t) * core - mine);
    if (d <= 0.0) return;
    float rebuilt = exp(mine + d - lwb[c]) * lensGain(q, c);
    imageStore(img_cfa, q, vec4(max(imageLoad(img_cfa, q).x, rebuilt)));
}

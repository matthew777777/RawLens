// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// One-step HGF-U development: one tile of the network's own camera RGB (cpp/hgfu, sqrt-coded 11/11/10 bits, before
// lens shading) into the balanced, shaded RGB window the final pass reads. Highlights rebuilt in the Bayer frame
// (raw/opposed.glsl) are carried over as what they add above the clip level.
precision highp float;
precision highp int;
precision highp usampler2D;
precision highp sampler2D;
precision highp image2D;
layout(local_size_x = 8, local_size_y = 8) in;

uniform highp usampler2D u_rgb;   // tile window of the network RGB
uniform sampler2D u_cfa;          // shaded, highlight-rebuilt Bayer frame
uniform sampler2D u_lens;
uniform ivec2 u_size;             // frame
uniform ivec2 u_window;           // pixels to write
uniform ivec2 u_origin;           // frame position of output pixel (0,0)
uniform ivec2 u_upload;           // frame position of u_rgb texel (0,0)
uniform ivec2 u_sensor_origin;
uniform ivec4 u_fc;
uniform ivec2 u_lens_size;
uniform ivec4 u_active;
uniform int u_apply_lens;
uniform int u_rebuilt;
uniform vec3 u_balance;
layout(binding = 0, rgba16f) writeonly uniform highp image2D img_out;

int colorAt(ivec2 p) { return u_fc[((p.y & 1) << 1) | (p.x & 1)]; }

// R, G on even rows, G on odd rows, B: the map of raw/preprocess.glsl.
vec4 lensGains(ivec2 p) {
    if (u_apply_lens == 0) return vec4(1.0);
    vec2 span = vec2(max(u_active.zw - u_active.xy - 1, ivec2(1)));
    vec2 at = clamp(vec2(u_sensor_origin + p - u_active.xy) / span, 0.0, 1.0) * vec2(u_lens_size - 1);
    ivec2 a = ivec2(floor(at)), b = min(a + 1, u_lens_size - 1);
    vec2 t = at - vec2(a);
    return mix(mix(texelFetch(u_lens, a, 0), texelFetch(u_lens, ivec2(b.x, a.y), 0), t.x),
               mix(texelFetch(u_lens, ivec2(a.x, b.y), 0), texelFetch(u_lens, b, 0), t.x), t.y);
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(p, u_window))) return;
    ivec2 q = clamp(u_origin + p, ivec2(0), u_size - 1);
    uint word = texelFetch(u_rgb, q - u_upload, 0).r;
    vec3 v = vec3(word & 2047u, (word >> 11) & 2047u, word >> 22) / vec3(2047.0, 2047.0, 1023.0);
    vec4 gain = lensGains(q);
    vec3 rgb = v * v * vec3(gain.x, 0.5 * (gain.y + gain.z), gain.w);
    if (u_rebuilt != 0) {
        vec3 sum = vec3(0.0), weight = vec3(0.0);
        for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
            ivec2 n = q + ivec2(x, y);
            if (any(lessThan(n, ivec2(0))) || any(greaterThanEqual(n, u_size))) continue;
            int c = colorAt(n);
            float clip = c == 0 ? gain.x : c == 2 ? gain.w : ((u_sensor_origin.y + n.y) & 1) == 0 ? gain.y : gain.z;
            float w = float((2 - abs(x)) * (2 - abs(y)));
            sum[c] += w * max(texelFetch(u_cfa, n, 0).r - clip, 0.0);
            weight[c] += w;
        }
        rgb += sum / max(weight, vec3(1.0));
    }
    imageStore(img_out, p, vec4(rgb * u_balance, 1.0));
}

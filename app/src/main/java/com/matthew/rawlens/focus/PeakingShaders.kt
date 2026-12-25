// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** The steps of [SurfacePeaking]; the rules and numbers are those of displayMask() in focus_peaking_jni.cpp. */
internal object PeakingShaders {
    const val VERTEX = """#version 300 es
void main() {
    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
"""

    private const val HEAD = """#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D image;
out vec4 result;
"""

    /** Brightness without isolated bright or dark pixels, as 16 bits in red and green. */
    const val CLEAN = HEAD + """
float light(ivec2 p) { return dot(texelFetch(image, p, 0).rgb, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 last = textureSize(image, 0) - 1;
    float c = light(p);
    if (p.x > 0 && p.y > 0 && p.x < last.x && p.y < last.y) {
        vec4 near = vec4(light(p + ivec2(-1, 0)), light(p + ivec2(1, 0)), light(p + ivec2(0, -1)), light(p + ivec2(0, 1)));
        float low = min(min(near.x, near.y), min(near.z, near.w));
        float high = max(max(near.x, near.y), max(near.z, near.w));
        if (high - low <= 0.025 && (c < low || c > high)) {
            vec4 far = vec4(light(p + ivec2(-1, -1)), light(p + ivec2(1, -1)), light(p + ivec2(-1, 1)), light(p + ivec2(1, 1)));
            low = min(low, min(min(far.x, far.y), min(far.z, far.w)));
            high = max(high, max(max(far.x, far.y), max(far.z, far.w)));
            if (high - low <= 0.025) c = clamp(c, low, high);
        }
    }
    float code = floor(clamp(c, 0.0, 1.0) * 65535.0 + 0.5);
    float upper = floor(code / 256.0);
    result = vec4(upper / 255.0, (code - upper * 256.0) / 255.0, 0.0, 1.0);
}
"""

    /** How sharp the picture is at each pixel. */
    const val EDGES = HEAD + """
uniform float noiseFloor;
ivec2 last;
float light(ivec2 p) {
    vec2 v = floor(texelFetch(image, clamp(p, ivec2(0), last), 0).rg * 255.0 + 0.5);
    return (v.x * 256.0 + v.y) / 65535.0;
}
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    last = textureSize(image, 0) - 1;
    float a = light(p + ivec2(-1, -1)), b = light(p + ivec2(0, -1)), c = light(p + ivec2(1, -1));
    float d = light(p + ivec2(-1, 0)), e = light(p), f = light(p + ivec2(1, 0));
    float g = light(p + ivec2(-1, 1)), h = light(p + ivec2(0, 1)), i = light(p + ivec2(1, 1));
    float slope = abs((c + 2.0 * f + i) - (a + 2.0 * d + g)) + abs((g + 2.0 * h + i) - (a + 2.0 * b + c));
    float fine = abs(4.0 * e - b - d - f - h) + 0.5 * abs(4.0 * e - a - c - g - i);
    float mean = (a + b + c + d + e + f + g + h + i) / 9.0;
    float score = max(0.0, slope + 0.5 * fine - noiseFloor * (1.0 + 0.5 * sqrt(mean))) / (mean + 0.15);
    // Sensitivity 0.5: starts at 2.3, full 2.76 later.
    float t = clamp((score - 2.3) / 2.76, 0.0, 1.0);
    result = vec4(t * t * (3.0 - 2.0 * t), 0.0, 0.0, 1.0);
}
"""

    /** In a noisy picture an edge counts fully only where it goes on two pixels away on both sides. */
    const val GOES_ON = HEAD + """
uniform float strict;
float edge(ivec2 p) { return texelFetch(image, p, 0).r; }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(image, 0);
    float c = edge(p);
    if (c > 0.0 && strict > 0.0 && p.x > 1 && p.y > 1 && p.x + 2 < size.x && p.y + 2 < size.y) {
        float top = 0.0, bottom = 0.0, left = 0.0, right = 0.0;
        for (int k = -2; k <= 2; ++k) {
            top = max(top, edge(p + ivec2(k, -2)));
            bottom = max(bottom, edge(p + ivec2(k, 2)));
            left = max(left, edge(p + ivec2(-2, k)));
            right = max(right, edge(p + ivec2(2, k)));
        }
        float both = max(min(top, bottom), min(left, right));
        float one = max(max(top, bottom), max(left, right));
        float support = min(1.0, both / 0.04);
        float kept = support + (1.0 - support) * 0.16 * min(1.0, one / 0.08);
        c *= 1.0 - strict * (1.0 - kept);
    }
    result = vec4(min(1.0, 2.0 * c), 0.0, 0.0, 1.0);
}
"""

    /** A softer ring around each edge, so that it reads as one line. */
    const val THICKEN = HEAD + """
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 last = textureSize(image, 0) - 1;
    float most = 0.0;
    for (int y = -1; y <= 1; ++y) for (int x = -1; x <= 1; ++x)
        most = max(most, texelFetch(image, clamp(p + ivec2(x, y), ivec2(0), last), 0).r);
    result = vec4(max(texelFetch(image, p, 0).r, 0.7 * most), 0.0, 0.0, 1.0);
}
"""

    /** Noise readings: every ninth pixel against three neighbours. */
    const val NOISE = HEAD + """
float light(ivec2 p) { return dot(texelFetch(image, p, 0).rgb, vec3(0.2126, 0.7152, 0.0722)); }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) * 9 + 1;
    float d = light(p) - light(p + ivec2(-1, 0)) - light(p + ivec2(0, -1)) + light(p - 1);
    result = vec4(abs(d), 0.0, 0.0, 1.0);
}
"""

    /** The lines over the picture, or the loupe: a grey enlargement with its own lines and round corners. */
    const val SHOW = """#version 300 es
precision highp float;
uniform sampler2D lines;
uniform sampler2D picture;
uniform vec3 color;
uniform int loupe;
uniform vec4 box;
uniform float radius;
out vec4 result;
void main() {
    vec2 at = gl_FragCoord.xy - box.xy;
    vec2 uv = at / box.zw;
    float line = texture(lines, uv).r;
    if (loupe == 0) {
        result = vec4(color, line);
        return;
    }
    vec2 corner = max(abs(at - 0.5 * box.zw) - (0.5 * box.zw - radius), 0.0);
    if (length(corner) > radius) discard;
    float grey = dot(texture(picture, uv).rgb, vec3(0.213, 0.715, 0.072));
    result = vec4(mix(vec3(grey), color, line), 1.0);
}
"""
}

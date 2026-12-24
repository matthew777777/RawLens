// SPDX-License-Identifier: Apache-2.0
// Quadratic (Dodgson) resampling of a quad map at quad q + f in four bilinear reads: the weights of N14 are positive and sum to 1.
// Each read takes one outer sample and half of the centre one, so that none sits on a texel centre (see fm_mean.comp).
// hi = last valid row of the region in texels.
void tap(float f, out float g, out vec2 at) {     // f in -0.5 .. 0.5 around the nearest quad; g = weight of the first read
    float w0 = 0.5 * (0.5 - f) * (0.5 - f), h = 0.5 * (0.75 - f * f);
    g = w0 + h;
    at = vec2(h / g - 0.5, 1.5 - h / (1.0 - g));  // between -1 and 0, between 0 and +1 (texel centres at + 0.5)
}
// D88: Keys bicubic (a = -1/2) at quad q + f in nine bilinear reads (the two middle taps share one read per axis); sharper than the
// quadratic, so a misregistration of fine detail is not smoothed away before the robustness test (python robust.resample "bicubic").
vec4 bicubic(sampler2D t, vec2 P, float rows) {
    vec2 one = 1.0 / vec2(textureSize(t, 0)), b = floor(P), f = P - b;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2, c12 = b + 0.5 + w2 / w12, c0 = b - 0.5, c3 = b + 2.5;
    float y0 = clamp(c0.y, 0.5, rows - 0.5) * one.y, y1 = clamp(c12.y, 0.5, rows - 0.5) * one.y, y3 = clamp(c3.y, 0.5, rows - 0.5) * one.y;
    float x0 = c0.x * one.x, x1 = c12.x * one.x, x2 = c3.x * one.x;   // written out: a loop indexing xs[i] put them on the stack (Mali spill)
    vec4 r = w0.x * (w0.y * textureLod(t, vec2(x0, y0), 0.0) + w12.y * textureLod(t, vec2(x0, y1), 0.0) + w3.y * textureLod(t, vec2(x0, y3), 0.0));
    r += w12.x * (w0.y * textureLod(t, vec2(x1, y0), 0.0) + w12.y * textureLod(t, vec2(x1, y1), 0.0) + w3.y * textureLod(t, vec2(x1, y3), 0.0));
    r += w3.x * (w0.y * textureLod(t, vec2(x2, y0), 0.0) + w12.y * textureLod(t, vec2(x2, y1), 0.0) + w3.y * textureLod(t, vec2(x2, y3), 0.0));
    // D88b: clamp to the four nearest texels: bicubic rings at a colour step, differently for each frame's sub-pixel phase, and the
    // robustness read that as motion (synthetic colour chart: whole bands round the edges rejected, fallback dark lines)
    ivec2 sz = textureSize(t, 0), i0 = clamp(ivec2(b), ivec2(0), ivec2(sz.x - 1, int(rows) - 1)), i1 = clamp(ivec2(b) + 1, ivec2(0), ivec2(sz.x - 1, int(rows) - 1));
    vec4 a = texelFetch(t, i0, 0), bb = texelFetch(t, ivec2(i1.x, i0.y), 0), c = texelFetch(t, ivec2(i0.x, i1.y), 0), d = texelFetch(t, i1, 0);
    return clamp(r, min(min(a, bb), min(c, d)), max(max(a, bb), max(c, d)));
}
vec4 spline(sampler2D t, ivec2 q, vec2 f, float rows) {
    if ((pc.opening & 131072) != 0) return bicubic(t, vec2(q) + f, rows);
    q += ivec2(floor(f + 0.5));
    f -= floor(f + 0.5);
    vec2 gx, gy, one = 1.0 / vec2(textureSize(t, 0));
    vec2 ax, ay;
    tap(f.x, gx.x, ax);
    tap(f.y, gy.x, ay);
    ax = (ax + float(q.x)) * one.x;
    ay = clamp(ay + float(q.y), 0.5, rows - 0.5) * one.y;
    gx.y = 1.0 - gx.x;
    gy.y = 1.0 - gy.x;
    return gy.x * (gx.x * textureLod(t, vec2(ax.x, ay.x), 0.0) + gx.y * textureLod(t, vec2(ax.y, ay.x), 0.0))
         + gy.y * (gx.x * textureLod(t, vec2(ax.x, ay.y), 0.0) + gx.y * textureLod(t, vec2(ax.y, ay.y), 0.0));
}

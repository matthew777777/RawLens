// SPDX-License-Identifier: Apache-2.0
// D81 Gaussians (scipy gaussian_filter: radius int(4 sigma + 0.5), mode reflect), weights by recurrence: w(k + 1) = w(k) r, r *= g^2.
ivec2 tap(ivec2 t, int k, int dir) { return dir == 0 ? ivec2(reflectI(t.x + k, pc.W), t.y) : ivec2(t.x, rowOf(t.y + k)); }
vec2 gauss2(sampler2D m, ivec2 t, float sg, int dir) {
    int R = int(4.0 * sg + 0.5);
    float g = exp(-0.5 / (sg * sg)), g2 = g * g, r = g, w = 1.0, n = 1.0;
    vec2 s = texelFetch(m, t, 0).xy;
    for (int k = 1; k <= R; ++k) {
        w *= r, r *= g2;
        s += w * (texelFetch(m, tap(t, k, dir), 0).xy + texelFetch(m, tap(t, -k, dir), 0).xy), n += 2.0 * w;
    }
    return s / n;
}

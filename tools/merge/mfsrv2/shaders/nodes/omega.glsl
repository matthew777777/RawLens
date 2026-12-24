// SPDX-License-Identifier: Apache-2.0
// Context law of D56 (python/mfsrv2/kernel.py) at quad p of the strip region; needs `sampler2D z` (quad grey) and the StripPush `pc`.
// cov = Omega (xx, xy, yy); feat = the KernelNet features of that law (train/pkn.py analytic): log(k1 k2), log(k2 / k1), coherence,
// log(1 + max(excess, 0)).
void contextOmega(ivec2 p, out vec3 cov, out vec4 feat) {
    ivec2 Q = ivec2(pc.W, pc.H) >> 1;
    int qy = pc.ry >> 1;
    vec2 one = 1.0 / vec2(textureSize(z, 0));
    // Gradients at the 4 x 4 corners around the quad: the inner 2 x 2 give the tensor t (N10), all of them the context w (D56).
    vec3 t = vec3(0), w = vec3(0);
    float n = 0.0, wn = 0.0;
    for (int j = -2; j < 2; ++j)
        for (int i = -2; i < 2; ++i) {
            ivec2 c = p + ivec2(i, j), F = c + ivec2(0, qy);
            if (F.x < 0 || F.y < 0 || F.x + 1 >= Q.x || F.y + 1 >= Q.y) continue;
            vec4 g = textureGather(z, (vec2(c) + 1.0) * one);         // d e b a
            vec2 v = 0.25 * vec2((g.z - g.w) + (g.y - g.x), (g.x - g.w) + (g.y - g.z));
            vec3 o = vec3(v.x * v.x, v.x * v.y, v.y * v.y);
            w += o;
            wn += 1.0;
            if (i >= -1 && i < 1 && j >= -1 && j < 1) t += o, n += 1.0;
        }
    float wt = w.x + w.z, coh = length(vec2(w.x - w.z, 2.0 * w.y)) / max(wt, 1e-30), ex = wt * 8.0 / max(wn, 1.0) - 1.0;
    if (pc.first == 0) w = t, wn = n;                                 // paper mode (first = 1, 2: context law)
    float stretch = mix(STRETCH_MIN, K_STRETCH, pc.first == 0 ? 1.0 : clamp((coh - 0.90) / 0.08, 0.0, 1.0));   // full stretch only on really straight edges
    // D114 (first = 2: burst with a frame of another exposure): that frame holds much of the light and a thin kernel often misses its
    // samples, so texture close to the noise keeps a wider kernel; texture well above the noise (excess 4 -> 16) stays thin.
    float tx = pc.first == 2 ? mix(DENOISE_WEAK, DENOISE_TEXTURE, clamp(log2(max(ex, 1e-3) / WEAK_EXCESS) * 0.5, 0.0, 1.0)) : DENOISE_TEXTURE;
    float den = pc.first == 0 ? pc.kDenoise : max(pc.kDenoise * mix(DENOISE_FLAT, tx, clamp((wt * 8.0 / wn - 1.0) / 2.0, 0.0, 1.0)), 1.0);
    t *= 4.0 / n;
    float dx = t.x - t.z, r = sqrt(dx * dx + 4.0 * t.y * t.y), tr = t.x + t.z;
    float A = 1.0 + sqrt(tr > 0.0 ? clamp(r / tr, 0.0, 1.0) : 0.0);
    float D = clamp(1.0 - sqrt(0.5 * (tr + r)) / pc.dTr + pc.dTh, 0.0, 1.0);
    vec2 f = A > 1.9 ? vec2(1.0 / K_SHRINK, stretch) : vec2(1.0);
    vec2 k = pc.kDetail * ((1.0 - D) * f + D * den);
    feat = vec4(log(max(k.x * k.y, 1e-30)), log(max(k.y / max(k.x, 1e-30), 1e-30)), coh, log(1.0 + max(ex, 0.0)));
    k *= k;
    float m = 0.5 * (k.x + k.y), h = 0.5 * (k.x - k.y);
    vec2 ax = r > 0.0 ? vec2(dx, 2.0 * t.y) / r : vec2(0);
    cov = vec3(m + h * ax.x, h * ax.y, m - h * ax.x);
}

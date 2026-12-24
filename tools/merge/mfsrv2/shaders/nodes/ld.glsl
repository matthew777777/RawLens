// SPDX-License-Identifier: Apache-2.0
// D108 brightness denoise after the merge (python/mfsrv2/single.py luma_dct): overlapping 8 x 8 blocks every 4 output pixels. Blocks of equal
// parity (bx & 1, by & 1) do not overlap, so each parity class writes its own layer; block (bx, by) starts at pixel 4 (bx - 1), 4 (by - 1).
layout(push_constant) uniform P {
    int W, H, y0, rows, s, BX, BY;
    float thr, wien;                         // threshold^2, Wiener factor (both in noise variances)
    float q[3], b;                           // variance of the brightness of one merged frame = dot(q, mean colour) + b
    float keep;                              // share of the removed grain that stays
    float p[8];                              // noise spectrum of the merge kernel: variance x p[i] p[j], mean 1
} pc;
int reflectI(int i, int n) { return i < 0 ? -i - 1 : (i >= n ? 2 * n - i - 1 : i); }
int rowOf(int t) { return clamp(reflectI(t + pc.y0, pc.H) - pc.y0, 0, pc.rows - 1); }
float win(int u) { float c = sin(3.14159265 * float(u + 1) / 9.0); return c * c; }
#ifdef GATHER
// overlap-add at strip pixel t of the blocks in `src` with block weights `wt`
float gatherBlocks(ivec2 t) {
    ivec2 b0 = t >> 2;
    float n = 0.0, d = 0.0;
    for (int j = 0; j < 2; ++j)
        for (int i = 0; i < 2; ++i) {
            ivec2 b = b0 + ivec2(i, j), u = t - 4 * (b - 1);
            float w = wt[b.y * pc.BX + b.x] * win(u.x) * win(u.y);
            n += w * texelFetch(src, ivec3(t + 4, (b.x & 1) + 2 * (b.y & 1)), 0).x, d += w;
        }
    return n / d;
}
#endif

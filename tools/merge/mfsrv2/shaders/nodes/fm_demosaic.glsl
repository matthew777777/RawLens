// SPDX-License-Identifier: Apache-2.0
// D60 (python/mfsrv2/single.py): helpers of the reference demosaic used where the burst is rejected. Ref region rows ry .. ry + rh.
float mosaicA() { return 0.25 * pc.a0 + 0.5 * pc.a1 + 0.25 * pc.a2; }
float mosaicB() { return 0.25 * pc.b0 + 0.5 * pc.b1 + 0.25 * pc.b2; }
int mirrorI(int i, int n) { return abs(i) - 2 * max(i - n + 1, 0); }
ivec2 mirrorP(ivec2 g) { return ivec2(mirrorI(g.x, pc.W), mirrorI(g.y, pc.H)); }   // global raw position -> inside the image
ivec2 regionRow(ivec2 g) { return ivec2(g.x, clamp(g.y - pc.ry, 0, pc.rh - 1)); }    // global -> texel of a region texture
int siteOf(ivec2 g) { return (g.x & 1) + (g.y & 1); }                                // RGGB: 0 R, 1 G, 2 B

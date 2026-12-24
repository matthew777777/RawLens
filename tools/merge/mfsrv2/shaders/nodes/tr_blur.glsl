// SPDX-License-Identifier: Apache-2.0
// D124: Gaussian on the RAW pixels around the middle of a 2 x 2 site, variance 2.81 px^2 = the 2 x 2 mean + sigma 0.8 half-size px it replaces. That one
// thinned out first and blurred later: stripes of 2 - 3 px became coarse false stripes that move differently, and the tracker followed them.
// Taps at +- (i + 0.5); every colour gets its share within 1e-5. Past the border: the same colour of the last site.
const float kB[6] = float[6](0.22769839, 0.15951692, 0.07828893, 0.02691788, 0.00648378, 0.00109411);
int siteAt(int i, int n) { return i < 0 ? i & 1 : (i >= n ? n - 2 + (i & 1) : i); }
#ifdef BLUR_Y
layout(binding = 0) uniform sampler2D src;                 // tr_grey: half width, all RAW rows
float blurY(int x, int y) {
    float s = 0.0;
    for (int i = 0; i < 6; ++i) s += kB[i] * (texelFetch(src, ivec2(x, siteAt(2 * y - i, pc.H)), 0).x + texelFetch(src, ivec2(x, siteAt(2 * y + 1 + i, pc.H)), 0).x);
    return s;
}
#endif

// SPDX-License-Identifier: Apache-2.0
// Clean candidate at strip pixel t, never clearly below half the darkest same-colour RAW sample of the 3 x 3 window (dark dots beside glints).
// D129: 'clearly' = 3 standard deviations of one sample. Without the margin (and with a floor at zero) noise alone lifted deep shadows, red and
// blue (1 - 4 samples in the window) more than green (4 - 5): purple.
vec3 cleanAt(ivec2 t) {
    int i = 3 * (t.y * pc.W + t.x), x0 = max(t.x - 1, 0), x1 = min(t.x + 1, pc.W - 1), ph = t.x & 1;
    uvec3 lo = uvec3(0xffffu);
    for (int y = max(t.y - 1, 0); y <= min(t.y + 1, pc.rows - 1); ++y) {      // two loads hold the three samples of a row (W is even)
        int r = y * pc.W;
        uint a = raw[(r + x0) >> 1], b = raw[(r + x1) >> 1];
        uint l = (x0 & 1) == 0 ? a & 0xffffu : a >> 16, c = ph == 0 ? b & 0xffffu : a & 0xffffu, h = (x1 & 1) == 0 ? b & 0xffffu : b >> 16;
        if (ph == 1) c = a >> 16;
        if (t.x == 0) l = 0xffffu;
        if (t.x == pc.W - 1) h = 0xffffu;
        uint s = min(l, h);                                            // samples of the neighbour columns
        int k = (t.x & 1) + (y & 1), n = 1 - (t.x & 1) + (y & 1);      // colour of this column and of its neighbours
        lo[k] = min(lo[k], c), lo[n] = min(lo[n], s);
    }
    vec3 d = (vec3(lo) - pc.black) / (pc.white - pc.black);
    vec3 k = vec3(clean[i], clean[i + 1], clean[i + 2]);
    return max(k, 0.5 * max(d, vec3(0)) - 3.0 * sqrt(max(pc.a * max(max(d, k), vec3(0)) + pc.b, vec3(1e-12))));
}

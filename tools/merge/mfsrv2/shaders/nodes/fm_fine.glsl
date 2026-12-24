// SPDX-License-Identifier: Apache-2.0
// D57 / D59 on the quad grid (python/mfsrv2/align.py fine_motion, robust.py edge_shift; half-resolution form of F50).
// Push of the frame being merged, with: oy = first row of the REFERENCE region, oh = batch layer of this frame.
// Grey = mean of the four normalised samples of a quad (linear); the moving frame is divided by its gain.
const int BLOCK = 2, WIN = 6;                                      // quads (= 4 and 12 raw px)
#ifndef CS
#define CS 3.0
#endif
const float CHANGE_SIGMA = CS, PRIOR = 0.125, STEP = 0.5;         // noise sigmas, quad px, quad px
int nxb() { return pc.W >> 2; }
int nyb() { return pc.H >> 2; }
float refGrey(ivec2 q) {                                           // global quad, clamped to the image and the region
    q = clamp(q, ivec2(0), ivec2((pc.W >> 1) - 1, (pc.H >> 1) - 1));
    vec4 v = norm(texelFetch(refQ, ivec2(q.x, clamp(q.y - (pc.oy >> 1), 0, textureSize(refQ, 0).y - 1)), 0));
    return 0.25 * (v.x + v.y + v.z + v.w);
}
float movGrey(vec2 x) {                                            // global quad position (continuous, quad centres at integers)
    vec2 sz = vec2(textureSize(movQ, 0).xy);
    vec2 t = vec2(x.x + 0.5, x.y - float(pc.ry >> 1) + 0.5) / sz;
    vec4 v = norm(textureLod(movQ, vec3(t, float(pc.oh)), 0.0)) / pc.gain;
    return 0.25 * (v.x + v.y + v.z + v.w);
}
float noiseVar(float m) { return 0.25 * max((0.25 * pc.a0 + 0.5 * pc.a1 + 0.25 * pc.a2) * max(m, 0.0) + (0.25 * pc.b0 + 0.5 * pc.b1 + 0.25 * pc.b2), 1e-12); }

// SPDX-License-Identifier: Apache-2.0
// D112 clean candidate: a mosaic average with per-pixel motion and a strict match test. Errors in the motion can only blur here, they cannot
// print a checker. Reference: python/bench/out/m2a-prototypes/fast11.py (variant 3,1.2x2-cr). Push = StripPush of the frame being merged, with
// oy = first row of the REFERENCE region, frame = batch layer, first = iteration, T = window scale. Map textures start at row sy (a multiple of 4).
// "Half" grid = 2 x 2 quads = the 4 x 4 raw px blocks of fm_fine3 / fm_fmed. Vectors are in quad px.
#include "strip.glsl"
const float CL_SIG[2] = float[2](1.5, 0.6);                   // windows of 3 and 1.2 quad px, on the half grid
const int CL_RAD[2] = int[2](4, 2);
const float CL_STEP = 0.75, CL_COST_SIG = 1.2, CL_STRICT = 0.1, GS = 64.0;   // GS: gradients stored x 64 (FP16)
ivec2 QN() { return ivec2(pc.W, pc.H) >> 1; }                  // quads of the image
int QH() { return pc.sh >> 1; }                                // quad rows of the maps
ivec2 HN() { return ivec2((pc.W + 2) >> 2, (pc.sh + 2) >> 2); }  // half grid of the maps
int fRy = pc.ry, fRh = pc.rh;                                      // of the moving frame being read (cl_sum reads two)
float fGain = pc.gain;
float lastRow() { return float(fRh >> 1) - 0.5; }               // of the moving quads: below lies whatever the memory held (content that left the picture)
float greyOf(vec4 q) { return dot(norm(q), vec4(0.25)); }
float noiseOf(float g) { return max((0.25 * pc.a0 + 0.5 * pc.a1 + 0.25 * pc.a2) * max(g, 0.0) + (0.25 * pc.b0 + 0.5 * pc.b1 + 0.25 * pc.b2), 1e-12); }
#ifdef CL_CUBIC
// Catmull-Rom of a moving frame at quad position x (global), nine bilinear reads: its four colour planes (movQ), or its brightness (CL_GREY). Rows from ry.
#ifdef CL_LAYER
#define MOV(a, b) textureLod(movQ, vec3(a, b, layer), 0.0)
#define MOVT vec4
vec4 movAt(vec2 x, float layer) {
#else
#define MOV(a, b) textureLod(movG, vec2(a, b), 0.0).x
#define MOVT float
#define movQ movG
float movAt(vec2 x) {
#endif
    vec2 sz = vec2(textureSize(movQ, 0).xy), c = x - vec2(0, fRy >> 1), i = floor(c), f = c - i;
    vec2 w0 = ((-0.5 * f + 1.0) * f - 0.5) * f, w1 = (1.5 * f - 2.5) * f * f + 1.0, w3 = (0.5 * f - 0.5) * f * f, w2 = 1.0 - w0 - w1 - w3, w12 = w1 + w2;
    vec2 p0 = i - 0.5, p1 = i + 0.5 + w2 / w12, p3 = i + 2.5;
    p0.y = min(p0.y, lastRow()), p1.y = min(p1.y, lastRow()), p3.y = min(p3.y, lastRow());
    p0 /= sz, p1 /= sz, p3 /= sz;
    MOVT s = (MOV(p0.x, p0.y) * w0.x + MOV(p1.x, p0.y) * w12.x + MOV(p3.x, p0.y) * w3.x) * w0.y
           + (MOV(p0.x, p1.y) * w0.x + MOV(p1.x, p1.y) * w12.x + MOV(p3.x, p1.y) * w3.x) * w12.y
           + (MOV(p0.x, p3.y) * w0.x + MOV(p1.x, p3.y) * w12.x + MOV(p3.x, p3.y) * w3.x) * w3.y;
#ifdef CL_LAYER
    return norm(s) / fGain;
#else
    return greyNorm(s) / fGain;
#endif
}
#endif

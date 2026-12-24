// SPDX-License-Identifier: Apache-2.0
// D66 colour denoise after the merge (python/mfsrv2/single.py chroma_denoise_pass), on a strip of output rows y0 .. y0 + rows.
layout(push_constant) uniform P {
    int W, H, y0, rows, radius, dir, s, stage;
    float a0, a1, a2, b0, b1, b2;
    float wbR, wbB, strength, limit, wideFrames, noisyLo, noisyHi;
    float omR, omG, omB;                                   // D80: brightness base weights (single.py base_weights)
    float sigA, sigB;                                      // D81: Gaussian sigmas of dl_gauss (.xy, .zw)
    int rel;                                               // D84: colour as a ratio to brightness, guided by log brightness
    int out0, out1, ringIn, ringOut;                       // image rows a last pass writes; rows of the ring buffers it reads / writes (row r at r % ring)
} pc;
const float VAR_SCALE = 4096.0;                            // q1.z in FP16
const float LOG_MID = 4.0;                                 // log brightness is stored + this: centred for FP16, no effect on the fit
// D84 (single.py REL_CHROMA): Ys = max(Y, 2 x the brightness noise std) for pixel colour c with frames merged fm
float relScale(vec3 c, float Y, float fm) {
    vec3 v = vec3(pc.wbR * pc.wbR * (pc.a0 * max(c.r, 0.0) + pc.b0), 0.5 * (pc.a1 * max(c.g, 0.0) + pc.b1), pc.wbB * pc.wbB * (pc.a2 * max(c.b, 0.0) + pc.b2));
    vec3 om = vec3(pc.omR, pc.omG, pc.omB);
    return max(Y, 2.0 * sqrt(max(dot(om * om, v) / fm, 1e-20)));
}
int reflectI(int i, int n) { return i < 0 ? -i - 1 : (i >= n ? 2 * n - i - 1 : i); }      // scipy "reflect"
int rowOf(int t) { return clamp(reflectI(t + pc.y0, pc.H) - pc.y0, 0, pc.rows - 1); }     // texture row of strip row t (mirrored at the image)
int inRow(int t) { return (t + pc.y0) % pc.ringIn; }                                      // ring row of strip row t
int outRow(int t) { return (t + pc.y0) % pc.ringOut; }
bool inCore(int t) { return t + pc.y0 >= pc.out0 && t + pc.y0 < pc.out1; }

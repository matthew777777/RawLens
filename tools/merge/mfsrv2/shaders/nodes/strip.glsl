// SPDX-License-Identifier: Apache-2.0
// Strip merge (ledger D52): output rows oy .. oy + oh (raw units) of one burst. Textures hold a region of rows, not the frame:
// ry .. ry + rh of the frame being read, sy .. sy + sh of the maps on the reference grid. Same push block for every fm_* shader
// (StripPush in src/main/cpp/tools/strip_vk.hpp).
layout(push_constant) uniform P {
    int W, H, NX, NY, T, S;
    int ry, rh, sy, sh, oy, oh, first, frame;
    float gain, kDetail, kDenoise, dTh, dTr, rMax;
    float a0, a1, a2, b0, b1, b2;
    float bl0, bl1, bl2, bl3, white;
    int opening;                             // bits 0-7, fm_rfinal: 0 = 5x5 minimum (Eq.21); 1 = opening max3+min7 (raw px); 2 = max5+min13 (sr guide footprint). Bit 8: D60 / D61 demosaic fallback (fm_final)
} pc;
const float K_STRETCH = 4.0, K_SHRINK = 2.0, STRETCH_MIN = 1.5, DENOISE_TEXTURE = 0.35, DENOISE_FLAT = 0.45, DENOISE_WEAK = 0.7, WEAK_EXCESS = 4.0, T_BIAS = 0.12, S_MOVING = 2.0, S_STATIC = 12.0, M_TH = 0.8, C_FALLBACK = 8.0, MAX_EXPONENT = 80.0;
// Means are stored as g * 0.7 + 0.15 in 16-bit integer textures (range -0.21 .. 1.21, steps 2e-5); see F37.
vec4 enc(vec4 g) { return g * 0.7 + 0.15; }
vec4 dec(vec4 t) { return (t - 0.15) / 0.7; }
// 16-bit formats are for storage only. No mediump: squares of noise terms (3e-7) vanish in FP16 arithmetic.
// RAW quads (R, G, G, B) are stored exactly as count / 65535.
vec4 norm(vec4 q) { return (q * 65535.0 - vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3)) / (pc.white - vec4(pc.bl0, pc.bl1, pc.bl2, pc.bl3)); }

void outToRaw(ivec2 u, out ivec2 p, out vec2 o) { p = u / pc.S; o = (vec2(u - p * pc.S) + 0.5) / float(pc.S) - 0.5; }   // F30
void toQuad(ivec2 p, vec2 o, out ivec2 q, out vec2 f) {
    f = (o + vec2(p & 1) - 0.5) * 0.5;
    vec2 fl = floor(f);
    q = (p >> 1) + ivec2(fl);
    f -= fl;
}
// Sums of r (Rc): one value per quad (D116, bit 20 of opening) or per raw pixel (rows of (W + 3) / 4 * 4); p inside the strip
bool perQuad() { return (pc.opening & 1048576) != 0; }
int rcAt(ivec2 p) { return perQuad() ? (p.y >> 1) * (pc.W >> 1) + (p.x >> 1) : p.y * ((pc.W + 3) & ~3) + p.x; }
// Brightness of a quad as one 16-bit value: the sum of its four counts times the largest whole factor that fits, so it is exact up to 14-bit RAW.
float greyScale() { float k = 16383.75 / pc.white; return k >= 1.0 ? floor(k) : k; }
float greyCode(vec4 q) { return min(dot(q, vec4(1.0)) * greyScale(), 1.0); }
float greyNorm(float t) { float b = pc.bl0 + pc.bl1 + pc.bl2 + pc.bl3; return (t * (65535.0 / greyScale()) - b) / (4.0 * pc.white - b); }

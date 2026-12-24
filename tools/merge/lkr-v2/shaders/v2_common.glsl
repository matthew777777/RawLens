// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R Lite v2 shared definitions (step 1 adjoint prototype, 2026-12-15).
// Forward model = python/lkr/v2/ops_v2.py (the oracle): LR raw h x w, HR planar RGB H = S h, W = S w,
// pixel centres at +0.5, p_k = (a11 a12 tx a21 a22 ty) maps a frame-k LR point to reference LR coords,
// plus the local block field d_k(u) (bilinear between LB x LB block centres, at the sub-sample u).
// A sample averages S*S sub-samples, each bilinear in the plane of its block-CFA colour; it is valid
// only if every tap of every sub-sample is inside the image. S is a compile-time define (1 or 2).
#ifndef S
#define S 1
#endif

layout(push_constant) uniform PC {
  int h, w, K, LB;
  int nbx, nby, mode, nwg;   // mode bit0 field, bit1 gain, bit2 adjoint input = Y (no residual)
  float fixscale, p0, p1, p2;
} pc;
#define MODE_FIELD 1
#define MODE_GAIN 2
#define MODE_GIVEN 4
#define MODE_WGAIN 32    // with MODE_WEIGHTS: write gain^2 W (coverage input)
#define MODE_CENSOR 64   // with MODE_WEIGHTS: a clipped sample counts while fwd < 1 (lower bound)
#define MODE_SEED 128    // v2_resid: R = valid unclipped g y (or g^2 with MODE_WGAIN): P1 seed numerator / denominator
#define MODE_SEEDW 256   // v2_resid: R = valid unclipped Cauchy(fwd(rcd) - y, k = p0), one-sided where fwd >= 0.97 g
#define MODE_SEEDROB 512 // with MODE_SEED: multiply by wsq (the MODE_SEEDW weights)
#define MODE_WEIGHTS 8   // v2_resid: write the data weights W into R (lite_model.LiteV2.weights)
#define HH (S * pc.h)
#define WW (S * pc.w)

// Block CFA (day one): channel of an original sample from its block (same spec ids as Lite 900-902).
layout(constant_id = 900) const int CFA_SHIFT = 0;
layout(constant_id = 901) const int CFA_DX = 0;
layout(constant_id = 902) const int CFA_DY = 0;
int bayerChannel(int i, int j) {
  bool ei = (i & 1) == 0, ej = (j & 1) == 0;
  return (ei && ej) ? 0 : ((!ei && !ej) ? 2 : 1);
}
int dataChannel(int i, int j) { return bayerChannel((i + CFA_DY) >> CFA_SHIFT, (j + CFA_DX) >> CFA_SHIFT); }

// Geometry buffers, bound at fixed slots by every pass that warps.
layout(std430, binding = 0) readonly buffer PB { float pm[]; };      // K x 6
layout(std430, binding = 1) readonly buffer FB { vec2 fld[]; };      // K x nby x nbx (LR px)
layout(std430, binding = 2) readonly buffer GB { float gain[]; };    // K

// Per-thread geometry of one frame: the affine in registers + a one-cell cache of the field corners
// (sub-samples / gather candidates of one thread almost always share the LB x LB cell). Mali-G615 is
// load-bound: reloading p (6 loads) and 4 corners per sub-sample was 60 % of v2_resid's LS cycles.
struct Geo { vec2 r0, r1, t; int k; ivec2 cell; vec2 d00, d01, d10, d11; };
Geo geoLoad(int k) {
  int o = k * 6;
  Geo g;
  g.r0 = vec2(pm[o], pm[o + 1]); g.r1 = vec2(pm[o + 3], pm[o + 4]); g.t = vec2(pm[o + 2], pm[o + 5]);
  g.k = k; g.cell = ivec2(-1 << 20);
  g.d00 = g.d01 = g.d10 = g.d11 = vec2(0.0);
  return g;
}
vec2 blockOffset(inout Geo g, vec2 u) {
  vec2 c = u / float(pc.LB) - 0.5;
  vec2 fl = floor(c);
  vec2 f = c - fl;
  ivec2 cell = ivec2(fl);
  if (cell != g.cell) {
    g.cell = cell;
    int x0 = clamp(cell.x, 0, pc.nbx - 1), y0 = clamp(cell.y, 0, pc.nby - 1);
    int x1 = clamp(cell.x + 1, 0, pc.nbx - 1), y1 = clamp(cell.y + 1, 0, pc.nby - 1);
    int b = g.k * pc.nby;
    g.d00 = fld[(b + y0) * pc.nbx + x0]; g.d01 = fld[(b + y0) * pc.nbx + x1];
    g.d10 = fld[(b + y1) * pc.nbx + x0]; g.d11 = fld[(b + y1) * pc.nbx + x1];
  }
  // same weight order as ops_v2: w00 d00 + w01 d01 + w10 d10 + w11 d11
  return (1.0 - f.x) * (1.0 - f.y) * g.d00 + f.x * (1.0 - f.y) * g.d01 + (1.0 - f.x) * f.y * g.d10 + f.x * f.y * g.d11;
}

// Sub-sample (ox, oy) of LR pixel (i, j): ONE expression for every pass so taps are bit-identical.
vec2 subPos(int i, int j, int ox, int oy) {
  return vec2(float(j) + (float(ox) + 0.5) / float(S), float(i) + (float(oy) + 0.5) / float(S));
}

// Frame sub-sample position u -> HR coordinates q (same op order as ops_v2: a11 ux + a12 uy + tx).
vec2 warpQ(inout Geo g, vec2 u) {
  precise vec2 r = vec2(g.r0.x * u.x + g.r0.y * u.y + g.t.x, g.r1.x * u.x + g.r1.y * u.y + g.t.y);
  if ((pc.mode & MODE_FIELD) != 0) r += blockOffset(g, u);
  precise vec2 q = float(S) * r;
  return q;
}

bool taps(vec2 q, out ivec2 x0, out vec2 f) {
  vec2 g = q - 0.5;
  vec2 fl = floor(g);
  x0 = ivec2(fl);
  f = g - fl;
  return x0.x >= 0 && x0.y >= 0 && x0.x + 1 < WW && x0.y + 1 < HH;
}

float gainOf(int k) { return (pc.mode & MODE_GAIN) != 0 ? gain[k] : 1.0; }

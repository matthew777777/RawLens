// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R Lite v2, quad-packed data layout (2026-12-16). Mali's load unit costs the same for 1 float and for a vec4, and every
// pass is load bound, so planes are stored as vec4 per 2 x 2 pixels: (y0 x0), (y0 x1), (y1 x0), (y1 x1).
//   HR planes (z, x, D):   quad (c * HH/2 + Y/2) * WW/2 + X/2
//   LR samples (R, W, G):  quad (k * h/2 + i/2) * w/2 + j/2     y, fwd, res stay planar (k * h + i) * w + j
// Same forward model as v2_common.glsl (python/lkr/v2/ops_v2.py is the oracle). The motion of frame k (affine + local block
// field) is one table, built on the host: per CELL x CELL cell r(u) = c0 + cx ux + cy uy + cxy ux uy, u relative to the cell's centre.
// The 16 px block field is bilinear between block centres, so every 8 px cell lies inside one bilinear patch: the table is exact for
// affine + smooth field, and a cell can also carry its own motion (hard motion edges, fine field). A warp is 2 loads, no branch.
// HF: the per-sample planes W, R, fwd, res, resr as half floats (2026-12-22; these passes are limited by memory bandwidth: 12 / 16 / 24
// bytes per sample took 12 / 18 / 25 ms on Mali-G615, 6.3 GB/s each). Residuals are stored x RSC: 0 marks an invalid sample, and a
// driver may flush half denormals (< 6e-5) to it. CLIP1: y rebuilt as fwd - res is only good to a half float's step at 1.
// Also the image sums U^T W and U^T R (HR4, 2026-12-23): they are added up in half floats on the phone anyway.
#ifdef HF
#extension GL_EXT_shader_16bit_storage : require
#define HR4 f16vec4
#define LR1 float16_t
#define LR4 f16vec4
#define RSC 64.0
#define EXACT0 6.2e-5   // v2q_datav VAR 4
#define SEEN(r) greaterThan(abs(r), vec3(6.4e-5))   // evidence in its residuals
#define CLIP1 0.998
#else
#define HR4 vec4
#define LR1 float
#define LR4 vec4
#define RSC 1.0
#define EXACT0 0.0
#define SEEN(r) notEqual(r, vec3(0.0))
#define CLIP1 1.0
#endif
#ifndef S
#define S 1
#endif
// Each shader declares its own push constant block pc before including this file; h, w (tile), K (frames) and mode are read here.
#define MODE_GAIN 2
#define MODE_CENSOR 64
#define MODE_RES 1024    // v2q_data VAR 1: also write res = fwd - y
#define CELL 8    // motion cell, LR px; whole 2 x 2 quads lie in one cell
#define HH (S * pc.h)
#define WW (S * pc.w)
layout(constant_id = 900) const int CFA_SHIFT = 0;
layout(constant_id = 901) const int CFA_DX = 0;
layout(constant_id = 902) const int CFA_DY = 0;
int bayerChannel(int i, int j) {
  bool ei = (i & 1) == 0, ej = (j & 1) == 0;
  return (ei && ej) ? 0 : ((!ei && !ej) ? 2 : 1);
}
int dataChannel(int i, int j) { return bayerChannel((i + CFA_DY) >> CFA_SHIFT, (j + CFA_DX) >> CFA_SHIFT); }

layout(std430, binding = 0) readonly buffer CB { vec4 cells[]; };   // K x (h / CELL) x (w / CELL) x 2: (c0, cx), (cy, cxy)
layout(std430, binding = 1) readonly buffer GB { float gain[]; };   // K
float gainOf(int k) { return (pc.mode & MODE_GAIN) != 0 ? gain[k] : 1.0; }

struct Cell { vec2 org; vec2 c0, cx, cy, cxy; };
ivec2 cellN() { return (ivec2(pc.w, pc.h) + CELL - 1) / CELL; }
ivec2 cellId(vec2 u) { return clamp(ivec2(floor(u / float(CELL))), ivec2(0), cellN() - 1); }
Cell cellLoad(int k, ivec2 id) {
  ivec2 n = cellN();
  int o = ((k * n.y + id.y) * n.x + id.x) * 2;
  vec4 a = cells[o], b = cells[o + 1];
  return Cell((vec2(id) + 0.5) * float(CELL), a.xy, a.zw, b.xy, b.zw);
}
// LR point u of the cell's frame -> HR coordinates q
vec2 warp(Cell c, vec2 u) {
  precise vec2 v = u - c.org;
  precise vec2 q = float(S) * (c.c0 + c.cx * v.x + c.cy * v.y + c.cxy * (v.x * v.y));
  return q;
}
// Sub-sample (ox, oy) of LR pixel (i, j); all of them lie in the cell of the pixel centre (cell borders are whole pixels)
vec2 subPos(int i, int j, int ox, int oy) {
  return vec2(float(j) + (float(ox) + 0.5) / float(S), float(i) + (float(oy) + 0.5) / float(S));
}
bool taps(vec2 q, out ivec2 x0, out vec2 f) {
  vec2 g = q - 0.5;
  vec2 fl = floor(g);
  x0 = ivec2(fl);
  f = g - fl;
  return x0.x >= 0 && x0.y >= 0 && x0.x + 1 < WW && x0.y + 1 < HH;
}
int lrQuad(int k, int i, int j) { return (k * (pc.h >> 1) + (i >> 1)) * (pc.w >> 1) + (j >> 1); }
int lrIdx(int k, int i, int j) { return lrQuad(k, i, j) * 4 + (i & 1) * 2 + (j & 1); }   // same buffer bound as float[]
int hrQuad(int c, int Y, int X) { return (c * (HH >> 1) + (Y >> 1)) * (WW >> 1) + (X >> 1); }

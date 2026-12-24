// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Taps of one LR sample in the quad-packed HR plane z (needs v2q_common.glsl and vec4 z[]).
// S = 2, near-identity warp: the four 2 x 2 tap sets are one 3 x 3 window, always covered by 2 x 2 quads = 4 loads.
// TEXZ: the plane is an image (Gpu::linearTexture, v2q_toimg.comp) named ZTEX: textureGather reads the same 4 texels in one go, on Mali's texture
// unit instead of the load unit that bounds these passes. Own weights, so the values are the buffer form's.
// Included a second time with ZSRC / the function names redefined (v2q_data.comp VAR 3) it samples another image.
#ifndef ZSRC
#define ZSRC z
#define FWD_FIRST
#endif
#ifdef TEXZ
float zAt(int c, int Y, int X) { return texelFetch(ZTEX, ivec2(X, Y + c * HH), 0).x; }
vec4 tapsAt(int c, ivec2 p) { return textureGather(ZTEX, vec2(p + ivec2(1, 1 + c * HH)) / vec2(WW, 3 * HH)).wzxy; }
#else
float zAt(int c, int Y, int X) { return ZSRC[hrQuad(c, Y, X)][(Y & 1) * 2 + (X & 1)]; }
vec4 tapsAt(int c, ivec2 p) { return vec4(zAt(c, p.y, p.x), zAt(c, p.y, p.x + 1), zAt(c, p.y + 1, p.x), zAt(c, p.y + 1, p.x + 1)); }
#endif
#ifdef FWD_FIRST
// Bilinear value (x), and d/dqx, d/dqy (yz) of one tap set
vec3 bilGrad(vec4 t, vec2 f) {
  float dx0 = t.y - t.x, dx1 = t.w - t.z;
  return vec3((1.0 - f.x) * (1.0 - f.y) * t.x + f.x * (1.0 - f.y) * t.y + (1.0 - f.x) * f.y * t.z + f.x * f.y * t.w,
              dx0 * (1.0 - f.y) + dx1 * f.y, (t.z - t.x) * (1.0 - f.x) + (t.w - t.y) * f.x);
}
float bil(vec4 t, vec2 f) {
  return (1.0 - f.x) * (1.0 - f.y) * t.x + f.x * (1.0 - f.y) * t.y + (1.0 - f.x) * f.y * t.z + f.x * f.y * t.w;
}
#endif
#undef FWD_FIRST
#if S == 2 && !defined(TEXZ)
// t0..t3 = taps of sub-samples (0,0) (1,0) (0,1) (1,1) whose first taps are p0..p3 (all inside the image)
void taps4(int c, ivec2 p0, ivec2 p1, ivec2 p2, ivec2 p3, out vec4 t0, out vec4 t1, out vec4 t2, out vec4 t3) {
  if (p1 == p0 + ivec2(1, 0) && p2 == p0 + ivec2(0, 1) && p3 == p0 + ivec2(1, 1)) {
    int b = hrQuad(c, p0.y, p0.x), W2 = WW >> 1;
    bool ox = (p0.x & 1) != 0, oy = (p0.y & 1) != 0;
    vec4 a = ZSRC[b], d = ZSRC[b + 1], e = vec4(0.0), g = vec4(0.0);
    e = ZSRC[b + W2]; g = ZSRC[b + W2 + 1];
    vec3 r0 = ox ? vec3(a.y, d.xy) : vec3(a.xy, d.x), r1 = ox ? vec3(a.w, d.zw) : vec3(a.zw, d.z);
    vec3 r2 = ox ? vec3(e.y, g.xy) : vec3(e.xy, g.x), r3 = ox ? vec3(e.w, g.zw) : vec3(e.zw, g.z);
    vec3 m0 = oy ? r1 : r0, m1 = oy ? r2 : r1, m2 = oy ? r3 : r2;
    t0 = vec4(m0.xy, m1.xy); t1 = vec4(m0.yz, m1.yz); t2 = vec4(m1.xy, m2.xy); t3 = vec4(m1.yz, m2.yz);
  } else {
    t0 = tapsAt(c, p0); t1 = tapsAt(c, p1); t2 = tapsAt(c, p2); t3 = tapsAt(c, p3);
  }
}
#endif
#if S == 1 || !defined(TEXZ)
// Range of the image over the taps of one LR sample (the 3 x 3 HR window at 2x, 2 x 2 at 1x): the values a sample may take when the
// image is right up to about a pixel of misalignment (v2q_data VAR 3 range test, 2026-12-21). Same name rules as forward().
vec2 forwardRange(Cell g, int i, int j, out bool ok) {
  int c = dataChannel(i, j);
#if S == 2
  ivec2 p0, p1, p2, p3; vec2 f0, f1, f2, f3;
  ok = taps(warp(g, subPos(i, j, 0, 0)), p0, f0);
  ok = taps(warp(g, subPos(i, j, 1, 0)), p1, f1) && ok;
  ok = taps(warp(g, subPos(i, j, 0, 1)), p2, f2) && ok;
  ok = taps(warp(g, subPos(i, j, 1, 1)), p3, f3) && ok;
  if (!ok) return vec2(0.0);
  vec4 t0, t1, t2, t3;
  taps4(c, p0, p1, p2, p3, t0, t1, t2, t3);
  vec4 mn = min(min(t0, t1), min(t2, t3)), mx = max(max(t0, t1), max(t2, t3));
  return vec2(min(min(mn.x, mn.y), min(mn.z, mn.w)), max(max(mx.x, mx.y), max(mx.z, mx.w)));
#else
  ivec2 p0; vec2 f0;
  ok = taps(warp(g, subPos(i, j, 0, 0)), p0, f0);
  if (!ok) return vec2(0.0);
  vec4 t = tapsAt(c, p0);
  return vec2(min(min(t.x, t.y), min(t.z, t.w)), max(max(t.x, t.y), max(t.z, t.w)));
#endif
}
#endif
#if S == 2 && defined(TEXZ) && !defined(BOXAT)
#define BOXAT
// The sample's place in the image of 2 x 2 means (v2q_toimg.comp): first tap and fraction; the same limits as boxAt
bool meanAt(vec2 q, out ivec2 p, out vec2 f) {
  vec2 g = q - 1.0, fl = floor(g);
  p = ivec2(fl); f = g - fl;
  return p.x >= 0 && p.y >= 0 && p.x + 2 < WW && p.y + 2 < HH;
}
#endif
#if S == 2 && defined(HF) && !defined(BOXAT)
#define BOXAT
// Production form (2026-12-22): the four sub-samples sit +-1/2 HR px around the sample, so without rotation or stretch their bilinear
// reads add up to one trapezoid per axis over 3 x 3 px: one warp, 4 quads. Up to 80 % of these passes was the arithmetic of 4 x 4 taps.
// The exact form stays in the builds without HF (paper parity, dumps, brackets).
bool boxAt(vec2 q, out ivec2 b, out mediump vec4 kx, out mediump vec4 ky) {   // q = the sample's centre, HR px; b = first quad
  ivec2 lo = ivec2(floor(q - 1.0));
  b = lo >> 1;
  mediump vec2 d = q - vec2(2 * b);
  kx = clamp(1.5 - abs(d.x - vec4(0.5, 1.5, 2.5, 3.5)), 0.0, 1.0);
  ky = clamp(1.5 - abs(d.y - vec4(0.5, 1.5, 2.5, 3.5)), 0.0, 1.0);
  return lo.x >= 0 && lo.y >= 0 && lo.x + 2 < WW && lo.y + 2 < HH;
}
#endif
// mean over the sub-samples, 0 and ok = false when any tap leaves the image
float forward(Cell g, int i, int j, out bool ok) {
  int c = dataChannel(i, j);
#if S == 2 && defined(TEXZ)
  ivec2 p; vec2 f;
  ok = meanAt(warp(g, vec2(j, i) + 0.5), p, f);
  return ok ? bil(tapsAt(c, p), f) : 0.0;
#elif S == 2 && defined(HF)
  ivec2 b; mediump vec4 kx, ky;
  ok = boxAt(warp(g, vec2(j, i) + 0.5), b, kx, ky);
  if (!ok) return 0.0;
  int n = (c * (HH >> 1) + b.y) * (WW >> 1) + b.x, m = n + (WW >> 1);
  return 0.25 * (dot(ZSRC[n], kx.xyxy * ky.xxyy) + dot(ZSRC[n + 1], kx.zwzw * ky.xxyy) + dot(ZSRC[m], kx.xyxy * ky.zzww) + dot(ZSRC[m + 1], kx.zwzw * ky.zzww));
#elif S == 2
  ivec2 p0, p1, p2, p3; vec2 f0, f1, f2, f3;
  ok = taps(warp(g, subPos(i, j, 0, 0)), p0, f0);
  ok = taps(warp(g, subPos(i, j, 1, 0)), p1, f1) && ok;
  ok = taps(warp(g, subPos(i, j, 0, 1)), p2, f2) && ok;
  ok = taps(warp(g, subPos(i, j, 1, 1)), p3, f3) && ok;
  if (!ok) return 0.0;
  vec4 t0, t1, t2, t3;
  taps4(c, p0, p1, p2, p3, t0, t1, t2, t3);
  return (bil(t0, f0) + bil(t1, f1) + bil(t2, f2) + bil(t3, f3)) / 4.0;
#else
  ivec2 p0; vec2 f0;
  ok = taps(warp(g, subPos(i, j, 0, 0)), p0, f0);
  return ok ? bil(tapsAt(c, p0), f0) : 0.0;
#endif
}

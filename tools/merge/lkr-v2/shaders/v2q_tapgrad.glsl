// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Value and image gradient of every sub-sample of one LR sample: vg[o] = (bilinear, d/dqx, d/dqy), v2q_fwd.glsl taps.
bool tapGrad(Cell cl, int i, int j, out vec3 vg[S * S]) {
  int c = dataChannel(i, j);
#if S == 2
  ivec2 p0, p1, p2, p3; vec2 f0, f1, f2, f3;
  bool ok = taps(warp(cl, subPos(i, j, 0, 0)), p0, f0);
  ok = taps(warp(cl, subPos(i, j, 1, 0)), p1, f1) && ok;
  ok = taps(warp(cl, subPos(i, j, 0, 1)), p2, f2) && ok;
  ok = taps(warp(cl, subPos(i, j, 1, 1)), p3, f3) && ok;
  if (!ok) return false;
  vec4 t0, t1, t2, t3;
  taps4(c, p0, p1, p2, p3, t0, t1, t2, t3);
  vg[0] = bilGrad(t0, f0); vg[1] = bilGrad(t1, f1); vg[2] = bilGrad(t2, f2); vg[3] = bilGrad(t3, f3);
#else
  ivec2 p0; vec2 f0;
  if (!taps(warp(cl, subPos(i, j, 0, 0)), p0, f0)) return false;
  vg[0] = bilGrad(tapsAt(c, p0), f0);
#endif
  return true;
}

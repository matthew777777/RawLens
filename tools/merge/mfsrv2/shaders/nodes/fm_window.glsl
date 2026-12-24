// SPDX-License-Identifier: Apache-2.0
// N15 for a 3x3 window, written for few conversions (the CVT unit was the limit on Mali). The window lies in the 4x4 samples of
// 2x2 quads starting at an even row and column, so per axis exactly one of four positions is outside: its exponent gets 1000
// and its weight is 0. The exponent is a quadratic, built from sums per column and per row. Sums are kept per site of the quad
// (R, G, G, B) in raw counts / 65535; black, white and gain are applied once at the end (they are linear).
// CAPPED: exponents limited to MAX_EXPONENT (F18), needed only for the reference, which must never sum to zero.
void window(vec4 q00, vec4 q10, vec4 q01, vec4 q11, vec3 inv, vec2 d0, ivec2 odd, vec2 lo, vec2 hi, inout vec4 S, inout vec4 D) {
    // columns and rows relative to the window centre: centre odd -> -1 0 1 2, centre even -> -2 -1 0 1
    vec4 cx = vec4(-2, -1, 0, 1) + float(odd.x), cy = vec4(-2, -1, 0, 1) + float(odd.y), dx = d0.x + cx, dy = d0.y + cy;
    vec4 ox = odd.x == 1 ? vec4(0, 0, 0, 1e3) : vec4(1e3, 0, 0, 0), oy = odd.y == 1 ? vec4(0, 0, 0, 1e3) : vec4(1e3, 0, 0, 0);
    if (lo != vec2(-2) || hi != vec2(2)) {                              // near the frame border: samples outside it
        ox += 1e3 * (step(cx, vec4(lo.x - 0.5)) + step(vec4(hi.x + 0.5), cx));
        oy += 1e3 * (step(cy, vec4(lo.y - 0.5)) + step(vec4(hi.y + 0.5), cy));
    }
    vec4 qx = inv.x * dx * dx, qy = inv.z * dy * dy, bx = inv.y * dx;
    // D77: red and blue (a quarter of the sites each) get a wider kernel than green: exponent x cs (bits 13-15 of pc.opening)
    float cs = 1.0 - 0.125 * float((pc.opening >> 13) & 7);
    vec4 cR = vec4(cs, 1.0, cs, 1.0), cB = vec4(1.0, cs, 1.0, cs);
#ifdef CAPPED
#define ROW(j) exp(-(min((qx + bx * dy[j] + qy[j]) * ((j & 1) == 0 ? cR : cB), vec4(MAX_EXPONENT)) + ox + oy[j]))
#else
#define ROW(j) exp(-((qx + bx * dy[j] + qy[j]) * ((j & 1) == 0 ? cR : cB) + ox + oy[j]))
#endif
    vec4 a = ROW(0), b = ROW(1), c = ROW(2), e = ROW(3);                // rows: R G R G | G B G B | R G R G | G B G B
    S += vec4(a.x * q00.x + a.z * q10.x + c.x * q01.x + c.z * q11.x, a.y * q00.y + a.w * q10.y + c.y * q01.y + c.w * q11.y,
              b.x * q00.z + b.z * q10.z + e.x * q01.z + e.z * q11.z, b.y * q00.w + b.w * q10.w + e.y * q01.w + e.w * q11.w);
    D += vec4(a.x + a.z + c.x + c.z, a.y + a.w + c.y + c.w, b.x + b.z + e.x + e.z, b.y + b.w + e.y + e.w);
}

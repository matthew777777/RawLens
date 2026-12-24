// SPDX-License-Identifier: Apache-2.0
// Moving image at integer p + v: bicubic, the 16 weights are the same for a whole tile. Include after binding `mov`.
struct Cubic { ivec2 i; vec4 wx, wy; };
Cubic cubicOf(vec2 v) {
    Cubic c;
    vec2 fl = floor(v);
    c.i = ivec2(fl);
    cubic(v.x - fl.x, c.wx);
    cubic(v.y - fl.y, c.wy);
    return c;
}
float warped(ivec2 p, Cubic c) {
    float s = 0.0;
    for (int j = 0; j < 4; ++j) {
        int y = p.y + c.i.y + j - 1, yc = clamp(y, 0, pc.H - 1) * pc.W;
        ivec4 x = ivec4(p.x + c.i.x) + ivec4(-1, 0, 1, 2), xc = clamp(x, ivec4(0), ivec4(pc.W - 1));
        vec4 m = vec4(mov[yc + xc.x], mov[yc + xc.y], mov[yc + xc.z], mov[yc + xc.w]);
        if (pc.zeroEdge != 0) m = (y < 0 || y >= pc.H) ? vec4(0) : mix(m, vec4(0), notEqual(x, xc));
        s += c.wy[j] * dot(c.wx, m);
    }
    return s;
}

// SPDX-License-Identifier: Apache-2.0
// Fast path (ledger D51): alignment images are 16-bit integer (R16_UNORM) textures read four texels at a time with textureGather. Values
// outside the image are replicated by the sampler. A gathered quad is (bottom left, bottom right, top right, top left).
// Grey is stored as g * 0.7 + 0.15 (range -0.21 .. 1.21, the FIR overshoots at clipped edges): steps of 2e-5 everywhere, where FP16 has 5e-4 near white and flips
// matches in flat areas. Zero border: pure mode has its own sampler value, see quadAt.
const float NV_SCALE = 1024.0;           // noise variance maps use the same encoding
float enc(float g) { return g * 0.7 + 0.15; }
vec4 dec(vec4 t) { return (t - 0.15) / 0.7; }
float dec(float t) { return (t - 0.15) / 0.7; }
vec4 quadAt(sampler2D t, ivec2 p) {      // texels p .. p + 1
    vec4 q = dec(textureGather(t, (vec2(p) + 1.0) / vec2(pc.W, pc.H)));
    if (pc.zeroEdge != 0) {              // pure mode: zeros outside the image
        bvec4 o = bvec4(p.x < 0 || p.y + 1 < 0 || p.x >= pc.W || p.y + 1 >= pc.H, p.x + 1 < 0 || p.y + 1 < 0 || p.x + 1 >= pc.W || p.y + 1 >= pc.H,
                        p.x + 1 < 0 || p.y < 0 || p.x + 1 >= pc.W || p.y >= pc.H, p.x < 0 || p.y < 0 || p.x >= pc.W || p.y >= pc.H);
        q = mix(q, vec4(0), o);
    }
    return q;
}
struct Cubic4 { ivec2 i; vec4 w[4]; };
Cubic4 cubic4(vec2 v) {                 // the 16 weights are the same for a whole tile
    vec2 fl = floor(v);
    vec4 x, y;
    cubic(v.x - fl.x, x);
    cubic(v.y - fl.y, y);
    Cubic4 c;
    c.i = ivec2(fl) - 1;
    c.w[0] = vec4(x.xy, x.yx) * vec4(y.yy, y.xx);
    c.w[1] = vec4(x.zw, x.wz) * vec4(y.yy, y.xx);
    c.w[2] = vec4(x.xy, x.yx) * vec4(y.ww, y.zz);
    c.w[3] = vec4(x.zw, x.wz) * vec4(y.ww, y.zz);
    return c;
}
float warped(sampler2D t, ivec2 p, Cubic4 c) {
    p += c.i;
    return dot(c.w[0], quadAt(t, p)) + dot(c.w[1], quadAt(t, p + ivec2(2, 0))) + dot(c.w[2], quadAt(t, p + ivec2(0, 2))) + dot(c.w[3], quadAt(t, p + ivec2(2, 2)));
}

// SPDX-License-Identifier: Apache-2.0
// D131: next level at pixel t of this one (1 4 6 4 1 between inserted zeros): even pixels 1 6 1, odd pixels 1 1, as two linear fetches per
// direction (1 6 1 = halves at -1/4 and +1/4). f: row of the next level on our row 0, out0: its filled rows
vec3 enlarge(sampler2D q, ivec2 t) {
    vec2 n = 1.0 / vec2(textureSize(q, 0)), odd = vec2(t & 1), c = vec2(t >> 1) + 0.5 + vec2(0.0, float(pc.f));
    vec2 a = (c + mix(vec2(-0.25), vec2(0.5), odd)) * n, b = (c + mix(vec2(0.25), vec2(0.5), odd)) * n;
    float yl = (float(pc.out0) - 0.5) * n.y;
    a.y = min(a.y, yl), b.y = min(b.y, yl);
    return 0.25 * (textureLod(q, a, 0.0).xyz + textureLod(q, vec2(b.x, a.y), 0.0).xyz + textureLod(q, vec2(a.x, b.y), 0.0).xyz + textureLod(q, b, 0.0).xyz);
}

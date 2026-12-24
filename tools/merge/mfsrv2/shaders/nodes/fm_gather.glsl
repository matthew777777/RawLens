// SPDX-License-Identifier: Apache-2.0
// N15 on quad textures: the 3x3 (half_ = 1) or 5x5 nearest samples around raw position p + o. A 3x3 window always lies in 2x2
// quads: four reads. Colours need no branches: a quad is (R, G, G, B). Covariance by one bilinear read.
const vec4 QX = vec4(0, 1, 0, 1), QY = vec4(0, 0, 1, 1);
void gather(ivec2 p, vec2 o_, float weight, int half_, float scale, inout vec3 num, inout vec3 den) {
    ivec2 b;
    vec2 f;
    toQuad(p, o_, b, f);
    vec2 at = clamp(vec2(b) + f, vec2(0), vec2(ivec2(pc.W, pc.H) / 2 - 1)) - vec2(0, pc.ry >> 1);
    vec3 o = scale * textureLod(om, (at + 0.5) / vec2(textureSize(om, 0)), 0.0).xyz;
    vec3 inv = vec3(o.z, -2.0 * o.y, o.x) * (0.5 / (o.x * o.z - o.y * o.y));
    ivec2 r = ivec2(floor(o_ + 0.5)), c = p + r, q0 = (c - half_) >> 1, q1 = (c + half_) >> 1;
    vec2 d0 = vec2(r) - o_;                                           // centre sample - position
    vec4 N = vec4(0), D = vec4(0);
    for (int y = q0.y; y <= q1.y; ++y)
        for (int x = q0.x; x <= q1.x; ++x) {
            vec4 ix = float(2 * x - c.x) + QX, iy = float(2 * y - c.y) + QY, fx = ix + float(c.x), fy = iy + float(c.y);
            vec4 in_ = step(max(abs(ix), abs(iy)), vec4(half_)) * step(vec4(0), fx) * step(vec4(0), fy) * step(fx, vec4(pc.W - 1)) * step(fy, vec4(pc.H - 1));
            vec4 dx = d0.x + ix, dy = d0.y + iy;
            vec4 w = in_ * exp(-min(inv.x * dx * dx + inv.y * dx * dy + inv.z * dy * dy, vec4(MAX_EXPONENT)));
            N += w * norm(texelFetch(quads, ivec2(clamp(x, 0, pc.W / 2 - 1), clamp(y - (pc.ry >> 1), 0, pc.rh / 2 - 1)), 0));
            D += w;
        }
    num += weight * vec3(N.x, N.y + N.z, N.w);
    den += weight * vec3(D.x, D.y + D.z, D.w);
}

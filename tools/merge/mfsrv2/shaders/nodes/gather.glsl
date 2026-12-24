// SPDX-License-Identifier: Apache-2.0
// N15: the (2 half + 1)^2 nearest samples of one frame around raw position p + o, each added to its own colour (IPOL Alg.4).
// Needs J[] (mosaic) and om[] (covariance per quad).
void gather(ivec2 p, vec2 o_, float weight, int half_, float scale, inout vec3 num, inout vec3 den) {
    ivec2 Q = ivec2(pc.W, pc.H) >> 1;
    ivec2 b;
    vec2 f;
    toQuad(p, o_, b, f);
    f = mix(mix(f, vec2(0), lessThan(b, ivec2(0))), vec2(1), greaterThan(b, Q - 2));   // clamp to the quad grid
    b = clamp(b, ivec2(0), Q - 2);
    int i0 = b.y * Q.x + b.x;
    vec3 o = scale * mix(mix(om[i0].xyz, om[i0 + 1].xyz, f.x), mix(om[i0 + Q.x].xyz, om[i0 + Q.x + 1].xyz, f.x), f.y);
    vec3 inv = vec3(o.z, -2.0 * o.y, o.x) * (0.5 / (o.x * o.z - o.y * o.y));
    ivec2 r = ivec2(floor(o_ + 0.5)), c = p + r;
    vec2 d0 = vec2(r) - o_;                                 // centre sample - position
    for (int j = -half_; j <= half_; ++j)
        for (int i = -half_; i <= half_; ++i) {
            ivec2 s = c + ivec2(i, j);
            if (any(lessThan(s, ivec2(0))) || s.x >= pc.W || s.y >= pc.H) continue;
            vec2 d = d0 + vec2(i, j);
            float w = weight * exp(-min(inv.x * d.x * d.x + inv.y * d.x * d.y + inv.z * d.y * d.y, MAX_EXPONENT));
            vec3 wc = w * vec3(equal(ivec3((s.x & 1) + (s.y & 1)), ivec3(0, 1, 2)));   // no num[k]: that costs stack memory
            num += wc * J[s.y * pc.W + s.x];
            den += wc;
        }
}

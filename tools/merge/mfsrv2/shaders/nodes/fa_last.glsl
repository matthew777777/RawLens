// SPDX-License-Identifier: Apache-2.0
// Body of fa_last.comp / fa_last_s.comp; SUM = sum over the 16 threads.
vec2 pinvMul(vec3 h, vec2 b) {                 // as al_ica
    float d = 0.5 * (h.x - h.z), r = length(vec2(d, h.y)), l1 = 0.5 * (h.x + h.z) + r;
    if (!(l1 > 0.0)) return vec2(0);
    float det = h.x * h.z - h.y * h.y, l2 = det / l1;
    if (l2 > 1e-6 * l1) return vec2(h.z * b.x - h.y * b.y, h.x * b.y - h.y * b.x) / det;
    vec2 e = d >= 0.0 ? vec2(d + r, h.y) : vec2(h.y, r - d);
    float n = dot(e, e);
    return n > 0.0 ? e * (dot(e, b) / (n * l1)) : b / l1;
}
vec2 at(ivec2 p) { return (vec2(p) + 1.0) / vec2(pc.W, pc.H); }
void hrow(ivec2 p, vec4 X, out vec2 r0, out vec2 r1) {      // as fa_ica
    vec4 a = dec(textureGather(mov, at(p), 0)), b = dec(textureGather(mov, at(p + ivec2(2, 0)), 0)), c = dec(textureGather(mov, at(p + ivec2(4, 0)), 0));
    r0 = vec2(dot(X, vec4(a.w, a.z, b.w, b.z)), dot(X, vec4(a.z, b.w, b.z, c.w)));
    r1 = vec2(dot(X, vec4(a.x, a.y, b.x, b.y)), dot(X, vec4(a.y, b.x, b.y, c.x)));
}
void main() {
    TILE(t);
    int i = int(gl_LocalInvocationIndex), id = t.y * pc.NX + t.x;
    bool skip = pc.r != 0 && start[2 * id] == startN[2 * id] && start[2 * id + 1] == startN[2 * id + 1];
    ivec4 tr = tileRect(t);
    vec2 v0 = 2.0 * vec2(flow[2 * id], flow[2 * id + 1]), v = v0;
    if (skip) return;
    for (int it = 0; it < pc.mode; ++it) {
        vec4 q = vec4(inside(tr, v));
        vec2 fl = floor(v);
        vec4 X, Y;
        cubic(v.x - fl.x, X);
        cubic(v.y - fl.y, Y);
        vec3 h = vec3(0);
        vec2 g = vec2(0);
        for (int k = 0; k < pc.f; ++k) {                                       // 1: one block, alternating along rows; 2: the two on a diagonal; 4: all
            int c = pc.f == 1 ? ((i ^ (i >> 2)) & 1) * 3 : pc.f == 2 ? k * 3 : k;
            ivec2 p = tr.xy + 4 * ivec2(i & 3, i >> 2) + 2 * ivec2(c & 1, c >> 1);
            vec4 px = vec4(p.x, p.x + 1, p.x + 1, p.x), py = vec4(p.y + 1, p.y + 1, p.y, p.y);          // gather order
            vec4 m = vec4(greaterThanEqual(px, q.xxxx)) * vec4(lessThan(px, q.zzzz)) * vec4(greaterThanEqual(py, q.yyyy)) * vec4(lessThan(py, q.wwww));
            vec4 r = dec(textureGather(ref, at(p), 0)), L = dec(textureGather(ref, at(p - ivec2(1, 0)), 0)), R = dec(textureGather(ref, at(p + ivec2(1, 0)), 0)),
                 U = dec(textureGather(ref, at(p - ivec2(0, 1)), 0)), B = dec(textureGather(ref, at(p + ivec2(0, 1)), 0));
            vec4 gx = 0.5 * (R - L) * m, gy = 0.5 * (B - U) * m;
            vec2 h0, h1, h2, h3, h4, h5;
            ivec2 o = p + ivec2(fl) - 1;
            hrow(o, X, h0, h1);
            hrow(o + ivec2(0, 2), X, h2, h3);
            hrow(o + ivec2(0, 4), X, h4, h5);
            vec2 a = Y.x * h0 + Y.y * h1 + Y.z * h2 + Y.w * h3, b = Y.x * h1 + Y.y * h2 + Y.z * h3 + Y.w * h4;
            vec4 e = (vec4(b.x, b.y, a.y, a.x) - r) * m;
            h += vec3(dot(gx, gx), dot(gx, gy), dot(gy, gy));
            g += vec2(dot(gx, e), dot(gy, e));
        }
        vec3 H = SUM(h), G = SUM(vec3(g, 0));
        v -= clamp(pinvMul(H, G.xy), vec2(-0.5), vec2(0.5));                   // a correction, not a new search
    }
    if (i == 0) flow[2 * id] = 0.5 * v.x, flow[2 * id + 1] = 0.5 * v.y;
}

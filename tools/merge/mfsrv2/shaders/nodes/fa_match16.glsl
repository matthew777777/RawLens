// SPDX-License-Identifier: Apache-2.0
// D135: fa_match for 16 x 16 tiles on the half-size level (norm 2, noise gate on, radius R = 1 or 2), same decisions: a group of 16 threads in one
// subgroup, 4 x 4 pixels each; no shared memory, no barriers.
const int N = 2 * R + 1, K = N * N, M = 2 * R + 2;
layout(local_size_x = 16) in;
#include "align.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2D mov;
layout(std430, binding = 2) readonly buffer C { int prev[]; };
layout(std430, binding = 3) readonly buffer D_ { float noise[]; };
layout(std430, binding = 4) writeonly buffer E { int flow[]; };
layout(std430, binding = 5) readonly buffer F { int prevN[]; };
layout(std430, binding = 6) readonly buffer G_ { int flowN[]; };
#include "fa_tex.glsl"
ivec2 pr(int t) { return ivec2(prev[2 * t], prev[2 * t + 1]); }
bool same(int t) { return prev[2 * t] == prevN[2 * t] && prev[2 * t + 1] == prevN[2 * t + 1]; }
ivec4 common_(ivec4 t, ivec2 lo, ivec2 hi) {
    ivec4 q = ivec4(max(t.xy, -lo), min(t.zw, ivec2(pc.W, pc.H) - hi));
    return area(q) > 0 ? q : t;
}
void coarse(int i, int np, out int c, out int nb) {                  // fa_match.glsl
    float z = ((float(i * pc.n) + 0.5 * float(pc.n - 1)) - 0.5 * float(pc.f - 1)) / float(pc.f);
    c = clamp(int(floor((z + 0.5) / float(pc.pn))), 0, np - 1);
    nb = clamp(c + (z - (float(c * pc.pn) + 0.5 * float(pc.pn - 1)) >= 0.0 ? 1 : -1), 0, np - 1);
}
vec4 gat(sampler2D t, ivec2 p) { return dec(textureGather(t, (vec2(p) + 1.0) / vec2(pc.W, pc.H), 0)); }
vec4 maskOf(ivec2 p, ivec4 q) {
    vec4 px = vec4(p.x, p.x + 1, p.x + 1, p.x), py = vec4(p.y + 1, p.y + 1, p.y, p.y), f = vec4(q);
    return vec4(greaterThanEqual(px, f.xxxx)) * vec4(lessThan(px, f.zzzz)) * vec4(greaterThanEqual(py, f.yyyy)) * vec4(lessThan(py, f.wwww));
}
float D[K];
int cnt;                                                             // pixels of the last window
void window(ivec4 tr, ivec2 p0, ivec2 u0) {                          // sums of squares of the tile for the K vectors around u0
    ivec4 q = common_(tr, u0 - R, u0 + R);
    cnt = area(q);
    for (int k = 0; k < K; ++k) D[k] = 0.0;
    for (int j = 0; j < 4; ++j) {
        ivec2 p = p0 + 2 * ivec2(j & 1, j >> 1);
        vec4 w = maskOf(p, q), g = gat(ref, p);
        float m[M * M];
        for (int y = 0; y < R + 1; ++y)
            for (int x = 0; x < R + 1; ++x) {
                vec4 k = gat(mov, p + u0 - R + 2 * ivec2(x, y));
                int o = 2 * M * y + 2 * x;
                m[o] = k.w, m[o + 1] = k.z, m[o + M] = k.x, m[o + M + 1] = k.y;
            }
        for (int k = 0; k < K; ++k) {
            int o = k / N * M + k % N;
            vec4 e = vec4(m[o + M], m[o + M + 1], m[o + 1], m[o]) - g;
            D[k] += dot(w * e, e);
        }
    }
    for (int k = 0; k + 3 < K; k += 4) {
        vec4 s = subgroupAdd(vec4(D[k], D[k + 1], D[k + 2], D[k + 3]));
        D[k] = s.x, D[k + 1] = s.y, D[k + 2] = s.z, D[k + 3] = s.w;
    }
    D[K - 1] = subgroupAdd(D[K - 1]);
}
void main() {
    ivec2 t = ivec2(gl_WorkGroupID.xy), c, b;
    int i = int(gl_LocalInvocationIndex), id = t.y * pc.NX + t.x;
    coarse(t.x, pc.PNX, c.x, b.x);
    coarse(t.y, pc.PNY, c.y, b.y);
    int t0 = c.y * pc.PNX + c.x, t1 = b.y * pc.PNX + c.x, t2 = c.y * pc.PNX + b.x;
    if ((pc.mode & 2) != 0 && same(t0) && same(t1) && same(t2)) {
        if (i == 0) flow[2 * id] = flowN[2 * id], flow[2 * id + 1] = flowN[2 * id + 1];
        return;
    }
    ivec4 tr = tileRect(t), q;
    ivec2 p0 = tr.xy + 4 * ivec2(i & 3, i >> 2), a0 = pr(t0) * pc.f, a1 = pr(t1) * pc.f, a2 = pr(t2) * pc.f, u0 = a0;
    vec2 nz = vec2(noise[2 * id], noise[2 * id + 1]);
    if (a0 != a1 || a0 != a2) {                                      // nearest plausible of the three (fa_match.glsl)
        q = common_(tr, min(min(a0, a1), a2), max(max(a0, a1), a2));
        vec3 s = vec3(0);
        for (int j = 0; j < 4; ++j) {
            ivec2 p = p0 + 2 * ivec2(j & 1, j >> 1);
            vec4 w = maskOf(p, q), g = gat(ref, p);
            s += vec3(dot(w, abs(gat(mov, p + a0) - g)), dot(w, abs(gat(mov, p + a1) - g)), dot(w, abs(gat(mov, p + a2) - g)));
        }
        s = subgroupAdd(s);
        float nn = float(max(area(q), 1)), var = pc.corr * nn * 2.0 * nz.x;
        float sub = 0.7978845608 * (nz.y / 12.0) / max(sqrt(2.0 * nz.x + nz.y / 12.0 / nn) + sqrt(2.0 * nz.x), 1e-20);
        float lim = min(min(s.x, s.y), s.z) + sub + pc.q3 * sqrt(var);
        ivec2 d1 = a1 - a0, d2 = a2 - a0;
        int e1 = d1.x * d1.x + d1.y * d1.y, e2 = d2.x * d2.x + d2.y * d2.y, a = 0;
        if (s.x > lim) {
            bool o1 = s.y <= lim, o2 = s.z <= lim;
            a = o1 && (!o2 || e1 < e2 || (e1 == e2 && s.y <= s.z)) ? 1 : 2;
        } else if (s.y <= lim && e1 == 0 && s.y < s.x) a = 1;
        u0 = a == 0 ? a0 : (a == 1 ? a1 : a2);
    }
    window(tr, p0, u0);
    if (i != 0) return;
    float lo = D[0], nn = float(max(cnt, 1));
    for (int k = 1; k < K; ++k) lo = min(lo, D[k]);
    float lim = lo + nz.y / 12.0 + pc.qk * sqrt(pc.corr * nn * (12.0 * nz.x * nz.x + 8.0 * nz.x * max(lo / nn - 2.0 * nz.x, 0.0)));
    int a = K / 2, ea = 99;                                          // nearest to the prediction among the plausible, then the best, then the first
    float da = 0.0;
    for (int k = 0; k < K; ++k) {
        int dx = k % N - R, dy = k / N - R, e = dx * dx + dy * dy;
        if (D[k] <= lim && (e < ea || (e == ea && D[k] < da))) ea = e, da = D[k], a = k;
    }
    ivec2 u = u0 + ivec2(a % N, a / N) - R;
    flow[2 * id] = u.x, flow[2 * id + 1] = u.y;
}

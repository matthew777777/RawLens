// SPDX-License-Identifier: Apache-2.0
// Body of fa_match.comp / fa_match_qcom.comp / fa_match_qcoms.comp.
layout(local_size_x = 72) in;
#include "align.glsl"
layout(binding = 0) uniform sampler2D ref;
layout(binding = 1) uniform sampler2D mov;
layout(std430, binding = 2) readonly buffer C { int prev[]; };
layout(std430, binding = 3) readonly buffer D_ { float noise[]; };
layout(std430, binding = 4) writeonly buffer E { int flow[]; };
layout(std430, binding = 5) readonly buffer F { int prevN[]; };
layout(std430, binding = 6) readonly buffer G_ { int flowN[]; };
#include "fa_tex.glsl"
shared float part[648];
shared float D[81];
shared ivec2 U0;
shared int RE[64], RK[64];
shared float RD[64];
bool less(int e, float d, int k, int e2, float d2, int k2) { return e < e2 || (e == e2 && (d < d2 || (d == d2 && k < k2))); }
ivec2 pr(int t) { return ivec2(prev[2 * t], prev[2 * t + 1]); }
bool same(int t) { return prev[2 * t] == prevN[2 * t] && prev[2 * t + 1] == prevN[2 * t + 1]; }
ivec4 common_(ivec4 t, ivec2 lo, ivec2 hi) {
    if (pc.zeroEdge != 0) return t;
    ivec4 q = ivec4(max(t.xy, -lo), min(t.zw, ivec2(pc.W, pc.H) - hi));
    return area(q) > 0 ? q : t;
}
int dist2(int k) { ivec2 o = ivec2(k % 9, k / 9) - 4; return o.x * o.x + o.y * o.y; }
void keyOf(int k, bool gate, float lim, out int e, out float d, out int kk) {
    d = D[k];
    if (gate) e = d <= lim ? dist2(k) : 0x100000, kk = k;
    else e = 0, kk = k == 40 ? -1 : k;
}
float limit(float best, int K, int n, int p, vec2 nz, float quantile) {
    float nn = float(max(n, 1)), var, sub;
    if (p == 2) {
        var = pc.corr * nn * (12.0 * nz.x * nz.x + 8.0 * nz.x * max(best / nn - 2.0 * nz.x, 0.0));
        sub = nz.y / 12.0;
    } else {
        var = pc.corr * nn * 2.0 * nz.x;
        sub = 0.7978845608 * (nz.y / 12.0) / max(sqrt(2.0 * nz.x + nz.y / 12.0 / nn) + sqrt(2.0 * nz.x), 1e-20);
    }
    return best + sub + quantile * sqrt(var);
}
void coarse(int i, int np, out int c, out int nb) {
    float z = ((float(i * pc.n) + 0.5 * float(pc.n - 1)) - 0.5 * float(pc.f - 1)) / float(pc.f);
    c = clamp(int(floor((z + 0.5) / float(pc.pn))), 0, np - 1);
    nb = clamp(c + (z - (float(c * pc.pn) + 0.5 * float(pc.pn - 1)) >= 0.0 ? 1 : -1), 0, np - 1);
}
vec4 maskOf(int x, int y, ivec4 q) { return vec4(y + 1 < q.w, y + 1 < q.w && x + 1 < q.z, x + 1 < q.z, 1); }   // odd sizes
vec4 mid(vec4 a, vec4 b) { return vec4(a.y, b.x, b.w, a.z); }   // the quad one column to the right of a
#define COST(w, m) (pc.norm == 2 ? dot((w) * (m - g), m - g) : dot(w, abs(m - g)))
void main() {
    ivec2 t = ivec2(gl_WorkGroupID.xy);
    int i = int(gl_LocalInvocationIndex), id = t.y * pc.NX + t.x;
    ivec4 tr = tileRect(t), q;
    vec2 nz = pc.gate != 0 ? vec2(noise[2 * id], noise[2 * id + 1]) : vec2(0);
    if (i == 0) U0 = ivec2(0);
    if (pc.PNX > 0) {
        ivec2 c, b;
        coarse(t.x, pc.PNX, c.x, b.x);
        coarse(t.y, pc.PNY, c.y, b.y);
        if ((pc.mode & 2) != 0 && same(c.y * pc.PNX + c.x) && same(b.y * pc.PNX + c.x) && same(c.y * pc.PNX + b.x)) {
            if (i == 0) flow[2 * id] = flowN[2 * id], flow[2 * id + 1] = flowN[2 * id + 1];
            return;
        }
        ivec2 a0 = pr(c.y * pc.PNX + c.x) * pc.f, a1 = pr(b.y * pc.PNX + c.x) * pc.f, a2 = pr(c.y * pc.PNX + b.x) * pc.f;
        if (a0 == a1 && a0 == a2) {                        // nothing to choose
            if (i == 0) U0 = a0;
        } else {
            q = common_(tr, min(min(a0, a1), a2), max(max(a0, a1), a2));
            vec3 s = vec3(0);
            int y = q.y + 2 * i;                           // at most 64 rows
            if (y < q.w)
                for (int x = q.x; x < q.z; x += 2) {
                    ivec2 p = ivec2(x, y);
                    vec4 w = maskOf(x, y, q), g = quadAt(ref, p);
                    s += vec3(dot(w, abs(quadAt(mov, p + a0) - g)), dot(w, abs(quadAt(mov, p + a1) - g)), dot(w, abs(quadAt(mov, p + a2) - g)));
                }
            part[i] = s.x, part[72 + i] = s.y, part[144 + i] = s.z;
            barrier();
            if (i == 0) {
                s = vec3(0);
                for (int j = 0; j < 32; ++j) s += vec3(part[j], part[72 + j], part[144 + j]);
                ivec2 d1 = a1 - a0, d2 = a2 - a0;
                int a = s.y < s.x ? 1 : 0;
                if (s.z < min(s.x, s.y)) a = 2;
                if (pc.gate != 0) {
                    float lim = limit(min(min(s.x, s.y), s.z), 3, area(q), 1, nz, pc.q3);
                    int e1 = d1.x * d1.x + d1.y * d1.y, e2 = d2.x * d2.x + d2.y * d2.y;
                    a = 0;
                    if (s.x > lim) {
                        bool o1 = s.y <= lim, o2 = s.z <= lim;
                        a = o1 && (!o2 || e1 < e2 || (e1 == e2 && s.y <= s.z)) ? 1 : 2;
                    } else if (s.y <= lim && e1 == 0 && s.y < s.x) a = 1;
                }
                U0 = a == 0 ? a0 : (a == 1 ? a1 : a2);
            }
        }
    }
    barrier();
    ivec2 u0 = U0;
    q = common_(tr, u0 - pc.r, u0 + pc.r);
#ifdef QCOM_BM
    // Adreno texture-unit block matching (VK_QCOM_image_processing), same candidates and region: where every candidate block of
    // the moving level lies inside the image (the extension's reference reads must), uniform per workgroup; else the shader sums.
    bool hw = pc.zeroEdge == 0 && area(q) > 0 && all(greaterThanEqual(q.xy + u0 - pc.r, ivec2(0))) && all(lessThanEqual(q.zw + u0 + pc.r, ivec2(pc.W, pc.H)));
    if (hw) {
        for (int k = i; k < 81; k += 72) {
            ivec2 d = ivec2(k % 9, k / 9) - 4;
            float s = 1e30;
            if (max(abs(d.x), abs(d.y)) <= pc.r) {
                s = 0.0;
                ivec2 bw = ivec2(pc.taps[0], pc.taps[1]);
                for (int by = q.y; by < q.w; by += bw.y)
                    for (int bx = q.x; bx < q.z; bx += bw.x) {
                        uvec2 sz = uvec2(min(bw, q.zw - ivec2(bx, by)));
                        s += (pc.norm == 2 ? BM_SSD(uvec2(bx, by), uvec2(ivec2(bx, by) + u0 + d), sz) : BM_SAD(uvec2(bx, by), uvec2(ivec2(bx, by) + u0 + d), sz)).x;
                    }
                s *= pc.norm == 2 ? pc.taps[3] : pc.taps[2];      // hardware units -> decoded grey (probe: fa_bmprobe.comp)
            }
            D[k] = s;
        }
    } else {
#endif
    int dy = i % 9 - 4;
    float s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0, s6 = 0.0, s7 = 0.0, s8 = 0.0;
    if (abs(dy) <= pc.r)
        for (int y = q.y + 2 * (i / 9); y < q.w; y += 16) {
            ivec2 m = ivec2(q.x + u0.x - 4, y + u0.y + dy);
            vec4 m0 = quadAt(mov, m), m1 = quadAt(mov, m + ivec2(2, 0)), m2 = quadAt(mov, m + ivec2(4, 0)), m3 = quadAt(mov, m + ivec2(6, 0)), m4;
            for (int x = q.x; x < q.z; x += 2) {
                m4 = quadAt(mov, ivec2(x + u0.x + 4, m.y));
                vec4 w = maskOf(x, y, q), g = quadAt(ref, ivec2(x, y));
                s0 += COST(w, m0), s2 += COST(w, m1), s4 += COST(w, m2), s6 += COST(w, m3), s8 += COST(w, m4);
                s1 += COST(w, mid(m0, m1)), s3 += COST(w, mid(m1, m2)), s5 += COST(w, mid(m2, m3)), s7 += COST(w, mid(m3, m4));
                m0 = m1, m1 = m2, m2 = m3, m3 = m4;
            }
        }
    int o = 9 * i;
    part[o] = s0, part[o + 1] = s1, part[o + 2] = s2, part[o + 3] = s3, part[o + 4] = s4, part[o + 5] = s5, part[o + 6] = s6, part[o + 7] = s7, part[o + 8] = s8;
    barrier();
    for (int k = i; k < 81; k += 72) {
        ivec2 d = abs(ivec2(k % 9, k / 9) - 4);
        float s = 1e30;
        if (max(d.x, d.y) <= pc.r) {
            s = 0.0;
            for (int j = 0; j < 8; ++j) s += part[81 * j + k];
        }
        D[k] = s;
    }
#ifdef QCOM_BM
    }
#endif
    barrier();
    // Parallel choice, same result as the serial scans (a single thread reading 81 shared values two or three times was load-bound
    // on Mali). Key (e, D, k), smallest wins: gate: e = squared offset among D <= lim, k = index; no gate: e = 0, k = index with the
    // prediction (40) first, so ties keep it as the serial "D[k] < D[a]" from a = 40 did.
    int K = (2 * pc.r + 1) * (2 * pc.r + 1);
    bool gate = pc.gate != 0 && (pc.mode & 1) == 0;
    float lim = 0.0;
    if (gate) {
        if (i < 64) RD[i] = i + 64 < 81 ? min(D[i], D[i + 64]) : D[i];
        barrier();
        for (int m = 32; m > 0; m >>= 1) { if (i < m) RD[i] = min(RD[i], RD[i + m]); barrier(); }
        lim = limit(RD[0], K, area(q), pc.norm, nz, pc.qk);
        barrier();
    }
    if (i < 64) {
        int ea, ka, eb, kb; float da, db;
        keyOf(i, gate, lim, ea, da, ka);
        if (i + 64 < 81) { keyOf(i + 64, gate, lim, eb, db, kb); if (less(eb, db, kb, ea, da, ka)) ea = eb, da = db, ka = kb; }
        RE[i] = ea, RD[i] = da, RK[i] = ka;
    }
    barrier();
    for (int m = 32; m > 0; m >>= 1) {
        if (i < m && less(RE[i + m], RD[i + m], RK[i + m], RE[i], RD[i], RK[i])) RE[i] = RE[i + m], RD[i] = RD[i + m], RK[i] = RK[i + m];
        barrier();
    }
    if (i != 0) return;
    int a = RE[0] >= 0x100000 ? 40 : (RK[0] < 0 ? 40 : RK[0]);
    ivec2 u = u0 + ivec2(a % 9, a / 9) - 4;
    flow[2 * id] = u.x, flow[2 * id + 1] = u.y;
}

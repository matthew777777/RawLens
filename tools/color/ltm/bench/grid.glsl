// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// GPU version of Ltm.solve in three passes (PASS 0 blur x + histograms, 1 blur y + a,b, 2 curve).
// One body for GLES 3.1 and Vulkan. GW, GH, R, SIGMA, PASS, AB_LAYOUT come from the build.
precision highp float;
precision highp int;
precision highp image2D;
const int N = GW * GH;
const float BLO = -12.0, BINS_PER_EV = 64.0;            // base histogram: 1024 bins over 16 EV
layout(std430, binding = 0) readonly buffer In { vec2 cell[]; };                 // L, noise
layout(std430, binding = 1) buffer Tmp { vec2 tmp[]; };
layout(std430, binding = 2) buffer Hist { uint joint[4096]; uint base[1024]; };  // L bin x noise bin
layout(std430, binding = 3) buffer Curve { float ch, cs, cap, contrast, lo, hi, noise, pad; };
layout(std430, binding = 4) readonly buffer Win { float low, high, strengthH, strengthS; float slope[]; };
#if PASS == 0
layout(local_size_x = 64) in;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= GW || p.y >= GH) return;
    vec2 s = vec2(0.0); float t = 0.0;
    for (int j = -R; j <= R; ++j) {
        float k = exp(-float(j * j) / (2.0 * SIGMA * SIGMA));
        float l = cell[p.y * GW + clamp(p.x + j, 0, GW - 1)].x;
        s += k * vec2(l, l * l); t += k;
    }
    tmp[p.y * GW + p.x] = s / t;
    vec2 c = cell[p.y * GW + p.x];
    int lb = clamp(int((c.x + 12.0) * 4.0), 0, 63);
    int nb = clamp(int(sqrt(max(c.y, 0.0)) * 64.0), 0, 63);
    atomicAdd(joint[lb * 64 + nb], 1u);
}
#elif PASS == 1
layout(local_size_x = 64) in;
layout(AB_LAYOUT) writeonly uniform highp image2D ab;
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    if (p.x >= GW || p.y >= GH) return;
    vec2 s = vec2(0.0); float t = 0.0;
    for (int j = -R; j <= R; ++j) {
        float k = exp(-float(j * j) / (2.0 * SIGMA * SIGMA));
        s += k * tmp[clamp(p.y + j, 0, GH - 1) * GW + p.x]; t += k;
    }
    s /= t;
    float v = max(s.y - s.x * s.x, 0.0);
    float a = v / (v + 0.5), b = (1.0 - a) * s.x;
    imageStore(ab, p, vec4(a, b, 0.0, 1.0));
    atomicAdd(base[clamp(int((a * cell[p.y * GW + p.x].x + b - BLO) * BINS_PER_EV), 0, 1023)], 1u);
}
#else
layout(local_size_x = 1) in;
float quantile(float q) {
    uint want = uint(q * float(N)), c = 0u;
    for (int i = 0; i < 1024; ++i) { c += base[i]; if (c > want) return BLO + (float(i) + 0.5) / BINS_PER_EV; }
    return 4.0;
}
float side(float span, float room, float amount) {
    if (span <= room || amount <= 0.0) return 0.0;
    return min((1.0 / room - 1.0 / span) * amount, (1.0 / sqrt(0.4) - 1.0) / span);
}
void main() {
    lo = quantile(0.005); hi = quantile(0.995);
    uint c = 0u, dark = 0u; int last = 63;
    for (int i = 0; i < 64; ++i) {
        for (int j = 0; j < 64; ++j) c += joint[i * 64 + j];
        if (c >= uint(N) / 4u) { last = i; dark = c; break; }
    }
    uint n = 0u; noise = 1.0;
    for (int j = 0; j < 64; ++j) {
        for (int i = 0; i <= last; ++i) n += joint[i * 64 + j];
        if (n >= dark / 4u) { float r = (float(j) + 0.5) / 64.0; noise = r * r; break; }
    }
    ch = side(max(hi, 0.0), high, strengthH);
    cs = side(max(-lo, 0.0), -low, strengthS);
    cap = 0.0; contrast = 0.0;
    if (cs > 0.0) {
        float lift = -lo;
        for (int i = 0; i < 901; ++i) {
            float ev = -9.0 + float(i) * 0.01;
            if (ev >= lo && slope[i] * noise > 0.012) { lift = ev - lo; break; }
        }
        cap = min(min(lift, 2.0), cs * lo * lo / (1.0 - cs * lo));
        cs = cap / (-lo * max(-lo - cap, 1e-3));
    }
}
#endif

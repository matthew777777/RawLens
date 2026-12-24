// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Shared local tone mapping grid (GlesLtm.kt; CPU twin and documentation: Ltm.kt).
// LTM_PASS 0 reduce: one workgroup of 16 taps per cell -> mean L, noise, and the taps splatted into
//              Z_BINS light bins (bilateral grid: weight, weight * L). The source is the photo's scene
//              image or, with LTM_SOURCE_CUSTOM, the host's ltm_scene(ivec2) (RAW viewfinder).
// LTM_PASS 1 blur along x (one invocation per cell and bin) + histogram of cell L x noise.
// LTM_PASS 4 blur along light.
// LTM_PASS 2 blur along y -> 3D RGBA16F grid (weight, sum) + histogram of the base at the cell mean.
// LTM_PASS 3 curve (one invocation) -> SSBO and a 2 x 1 RGBA32F texture the apply step fetches.
precision highp float;
precision highp int;
precision highp image2D;
precision highp image3D;

const float LTM_FLOOR = 1.0 / 16384.0;
const float LTM_GREY_LOG2 = -2.4739312;
const vec3 LTM_Y = vec3(0.2722287, 0.6740818, 0.0536895);
const float CELL_LO = -12.0;
const int CELL_BINS = 64;
const int NOISE_BINS = 256;
const int BASE_BINS = 1024;
const float BASE_PER_EV = 64.0;
const float Z_LO = -12.0;
const int Z_BINS = 24;
const int RANGE_RADIUS = 4;
const float RANGE_SUM = 3.751501;
const float SUPPORT_EPS = 1e-3;
float rangeK(int d) {
    return d == 0 ? 1.0 : d == 1 ? 0.8007374 : d == 2 ? 0.4111123 : d == 3 ? 0.1353353 : 0.0285655;
}

uniform highp ivec2 u_grid;     // cells
uniform highp int u_cell;       // px per cell
uniform highp int u_box;        // px per noise box
uniform highp int u_radius;     // blur taps per side
uniform highp float u_sigma;    // blur sigma, cells

layout(std430, binding = 0) buffer Cells { vec4 cell[]; };          // mean, 0, noise, 0
// Two regions of n * Z_BINS, index (z * gh + y) * gw + x: splats (0) -> x blur (1) -> light blur (0) -> y blur (image).
layout(std430, binding = 1) buffer Tmp { vec2 tmp[]; };
// zRange: light bins that hold taps, kept as (Z_BINS - 1 - lowest, highest) so the zeroed buffer means empty;
// written by the reduce, read by the blurs to skip empty bins. Zeroed at allocation, then by the curve pass.
layout(std430, binding = 2) buffer Hist { uint joint[CELL_BINS * NOISE_BINS]; uint baseHist[BASE_BINS]; uint zRange[2]; };
int zLow() { return Z_BINS - 1 - int(zRange[0]); }
int zHigh() { return int(zRange[1]); }
layout(std430, binding = 3) buffer Curve { vec4 curve0; vec4 curve1; };  // ch cs cap contrast | lo hi noise valid
layout(std430, binding = 4) readonly buffer Win { float winLow; float winHigh; float winPad0; float winPad1; float slope[]; };

float ltm_light_of(float y) { return (y > 0.0 ? log2(y + LTM_FLOOR) : -14.0) - LTM_GREY_LOG2; }
float ltm_luma(vec3 c) { float y = dot(c, LTM_Y); return y > 0.0 ? y : 0.0; }   // NaN counts as black

#if LTM_PASS == 0
#ifndef LTM_SOURCE_CUSTOM
layout(binding = 0, rgba16f) readonly uniform highp image2D img_scene;
uniform highp ivec2 u_ltm_size;
vec3 ltm_scene(ivec2 p) { return imageLoad(img_scene, p).rgb; }
#endif
layout(local_size_x = 16) in;
shared float shL[16];
shared float shD[16];
shared float shT[16];
float box(ivec2 p) {
    float sum = 0.0;
    for (int v = 0; v < u_box; ++v)
        for (int u = 0; u < u_box; ++u) sum += ltm_luma(ltm_scene(min(p + ivec2(u, v), u_ltm_size - 1)));
    return ltm_light_of(sum / float(u_box * u_box));
}
void main() {
    ivec2 c = ivec2(gl_WorkGroupID.xy);
    int n = int(gl_LocalInvocationIndex);
    int s = u_cell, b = u_box, shift = max(s / 4 - 2 * b, 0);
    ivec2 t = c * s + ivec2((n % 4) * s / 4 + ((n / 4) & 1) * shift, (n / 4) * s / 4 + ((n % 4) & 1) * shift);
    float q0 = box(t), q1 = box(t + ivec2(b, 0)), q2 = box(t + ivec2(0, b)), q3 = box(t + ivec2(b));
    shL[n] = (q0 + q1 + q2 + q3) * 0.0625;
    shD[n] = abs(q0 - q1 - q2 + q3);
    shT[n] = (q0 + q1 + q2 + q3) * 0.25;
    barrier();
    // Linear splat of the 16 taps (weight 1/16 each): invocation n owns bins n and n + 16.
    int cells = u_grid.x * u_grid.y, ci = c.y * u_grid.x + c.x;
    for (int z = n; z < Z_BINS; z += 16) {
        vec2 acc = vec2(0.0);
        for (int i = 0; i < 16; ++i) {
            float t = shT[i];
            float zt = clamp(t - Z_LO, 0.0, float(Z_BINS - 1));
            int z0 = min(int(zt), Z_BINS - 2);
            float f = zt - float(z0);
            float w = z == z0 ? 1.0 - f : z == z0 + 1 ? f : 0.0;
            acc += vec2(w, w * t) * 0.0625;
        }
        tmp[z * cells + ci] = acc;
    }
    if (n != 0) return;
    float tLo = shT[0], tHi = shT[0];
    for (int i = 1; i < 16; ++i) { tLo = min(tLo, shT[i]); tHi = max(tHi, shT[i]); }
    int zl = min(int(clamp(tLo - Z_LO, 0.0, float(Z_BINS - 1))), Z_BINS - 2);
    int zh = min(int(clamp(tHi - Z_LO, 0.0, float(Z_BINS - 1))), Z_BINS - 2) + 1;
    atomicMax(zRange[0], uint(Z_BINS - 1 - zl));
    atomicMax(zRange[1], uint(zh));
    vec4 sub = vec4(0.0);
    float diff = 0.0;
    for (int i = 0; i < 16; ++i) {
        int k = (i / 8) * 2 + (i % 4) / 2;
        sub[k] += shL[i];
        diff += shD[i];
    }
    cell[ci] = vec4((sub.x + sub.y + sub.z + sub.w) * 0.25, 0.0, diff * 0.0625 * 0.62665, 0.0);
}

#elif LTM_PASS == 1
layout(local_size_x = 64) in;
void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    if (p.x >= u_grid.x || p.y >= u_grid.y) return;
    if (p.z == 0) {
        vec4 c = cell[p.y * u_grid.x + p.x];
        int lb = clamp(int((c.x - CELL_LO) * 4.0), 0, CELL_BINS - 1);
        int nb = clamp(int(sqrt(max(c.z, 0.0)) * float(NOISE_BINS)), 0, NOISE_BINS - 1);
        atomicAdd(joint[lb * NOISE_BINS + nb], 1u);
    }
    if (p.z < zLow() || p.z > zHigh()) return;     // all-zero splats: nothing reads this bin's blur
    int cells = u_grid.x * u_grid.y;
    vec2 s = vec2(0.0);
    float t = 0.0;
    for (int j = -u_radius; j <= u_radius; ++j) {
        float k = exp(-float(j * j) / (2.0 * u_sigma * u_sigma));
        s += k * tmp[p.z * cells + p.y * u_grid.x + clamp(p.x + j, 0, u_grid.x - 1)];
        t += k;
    }
    tmp[(Z_BINS + p.z) * cells + p.y * u_grid.x + p.x] = s / t;
}

#elif LTM_PASS == 2
layout(local_size_x = 64) in;
layout(binding = 0, rgba16f) writeonly uniform highp image3D img_grid;
vec2 blurY(ivec2 p, int z) {
    int cells = u_grid.x * u_grid.y;
    vec2 s = vec2(0.0);
    float t = 0.0;
    for (int j = -u_radius; j <= u_radius; ++j) {
        float k = exp(-float(j * j) / (2.0 * u_sigma * u_sigma));
        s += k * tmp[z * cells + clamp(p.y + j, 0, u_grid.y - 1) * u_grid.x + p.x];
        t += k;
    }
    return s / t;
}
void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    if (p.x >= u_grid.x || p.y >= u_grid.y) return;
    bool reached = p.z >= zLow() - RANGE_RADIUS && p.z <= zHigh() + RANGE_RADIUS;
    imageStore(img_grid, p, vec4(reached ? blurY(p.xy, p.z) : vec2(0.0), 0.0, 1.0));
    if (p.z != 0) return;
    // Base at the cell centre for the cell's mean light: what the curve's scene range is taken from.
    float m = cell[p.y * u_grid.x + p.x].x;
    float zf = clamp(m - Z_LO, 0.0, float(Z_BINS - 1));
    int z0 = min(int(zf), Z_BINS - 2);
    vec2 v = mix(blurY(p.xy, z0), blurY(p.xy, z0 + 1), zf - float(z0));
    float base = (v.y + SUPPORT_EPS * m) / (v.x + SUPPORT_EPS);
    atomicAdd(baseHist[clamp(int((base - CELL_LO) * BASE_PER_EV), 0, BASE_BINS - 1)], 1u);
}

#elif LTM_PASS == 4
layout(local_size_x = 64) in;
void main() {
    ivec3 p = ivec3(gl_GlobalInvocationID);
    if (p.x >= u_grid.x || p.y >= u_grid.y) return;
    int lo = zLow(), hi = zHigh();
    if (p.z < lo - RANGE_RADIUS || p.z > hi + RANGE_RADIUS) return;
    int cells = u_grid.x * u_grid.y, i = p.y * u_grid.x + p.x;
    vec2 s = vec2(0.0);
    for (int d = -RANGE_RADIUS; d <= RANGE_RADIUS; ++d) {
        int z = p.z + d;
        if (z >= lo && z <= hi) s += rangeK(abs(d)) * tmp[(Z_BINS + z) * cells + i];
    }
    tmp[p.z * cells + i] = s / RANGE_SUM;
}

#else
// One workgroup of 256: the same answers as the serial scans (Ltm.solve), found with prefix sums.
layout(local_size_x = 256) in;
layout(binding = 1, rgba32f) writeonly uniform highp image2D img_curve;
uniform highp float u_amount_h;     // strength * highlights
uniform highp float u_amount_s;     // strength * shadows * (1 - night)
uniform highp float u_contrast;
uniform highp float u_noise;        // >= 0: replaces the measured shadow noise
uniform highp float u_blend;        // < 1: ease from the previous curve
const float MIN_SLOPE = 0.4, MAX_LIFT = 2.0, NOISE_VISIBLE = 0.012, RAMP_LO = -9.0, RAMP_STEP = 0.01;
const int RAMP_SIZE = 1701;
shared uint scan[256];
shared int found[4];                // base low bin, base high bin, shadow row, noise column
shared uint darkCount;
shared int liftAt;
// Inclusive prefix sum of v over the workgroup (all invocations call it).
uint prefix(uint v, int t) {
    scan[t] = v;
    barrier();
    for (int o = 1; o < 256; o <<= 1) {
        uint add = t >= o ? scan[t - o] : 0u;
        barrier();
        scan[t] += add;
        barrier();
    }
    return scan[t];
}
float side(float span, float room, float amount) {
    if (span <= room || amount <= 0.0) return 0.0;
    return min((1.0 / room - 1.0 / span) * amount, (1.0 / sqrt(MIN_SLOPE) - 1.0) / span);
}
void main() {
    int t = int(gl_LocalInvocationIndex);
    uint n = uint(u_grid.x * u_grid.y);
    if (t < 4) found[t] = -1;
    if (t == 0) { darkCount = n; liftAt = RAMP_SIZE; }
    // Base quantiles 0.5 % and 99.5 %: first bin whose running count passes want. Invocation t owns bins 4t..4t+3.
    uint b0 = baseHist[4 * t], b1 = baseHist[4 * t + 1], b2 = baseHist[4 * t + 2], b3 = baseHist[4 * t + 3];
    uint c = prefix(b0 + b1 + b2 + b3, t) - (b0 + b1 + b2 + b3);
    uint want0 = uint(0.005 * float(n)), want1 = uint(0.995 * float(n));
    uint bins[4] = uint[4](b0, b1, b2, b3);
    for (int k = 0; k < 4; ++k) {
        uint before = c;
        c += bins[k];
        if (c > want0 && before <= want0) found[0] = 4 * t + k;
        if (c > want1 && before <= want1) found[1] = 4 * t + k;
    }
    // Shadow noise, step 1: running count over cell-L rows; the darkest quarter ends at the first row reaching n / 4.
    int row = t >> 2, part = t & 3;
    uint r = 0u;
    for (int j = 0; j < 64; ++j) r += joint[row * NOISE_BINS + part * 64 + j];
    uint through = prefix(r, t);
    if (part == 3 && through >= n / 4u && (row == 0 || scan[t - 4] < n / 4u)) { found[2] = row; darkCount = through; }
    barrier();
    int last = found[2] >= 0 ? found[2] : CELL_BINS - 1;
    uint dark = darkCount;
    // Step 2: per noise column over those rows; the lower quartile of the noise is the first column reaching dark / 4.
    uint col = 0u;
    for (int i = 0; i <= last; ++i) col += joint[i * NOISE_BINS + t];
    uint m = prefix(col, t);
    if (m >= dark / 4u && (t == 0 || scan[t - 1] < dark / 4u)) found[3] = t;
    barrier();
    float sigma;
    if (u_noise >= 0.0) sigma = u_noise;
    else if (found[3] >= 0) { float q = (float(found[3]) + 0.5) / float(NOISE_BINS); sigma = q * q; }
    else sigma = 1.0;
    float lo = found[0] >= 0 ? CELL_LO + (float(found[0]) + 0.5) / BASE_PER_EV : CELL_LO + float(BASE_BINS) / BASE_PER_EV;
    float hi = found[1] >= 0 ? CELL_LO + (float(found[1]) + 0.5) / BASE_PER_EV : CELL_LO + float(BASE_BINS) / BASE_PER_EV;
    // Noise-capped lift: the first ramp step at or above -lo, up to grey, where the display would show the noise.
    float x = max(-lo, 0.0);
    for (int i = t; i < RAMP_SIZE; i += 256) {
        float ev = RAMP_LO + float(i) * RAMP_STEP;
        if (ev <= 0.0 && ev >= -x && slope[i] * sigma > NOISE_VISIBLE) atomicMin(liftAt, i);
    }
    barrier();
    // Everything is read: leave the histograms and the light range empty for the next reduce (no CPU upload).
    for (int i = t; i < CELL_BINS * NOISE_BINS; i += 256) joint[i] = 0u;
    for (int i = t; i < BASE_BINS; i += 256) baseHist[i] = 0u;
    if (t < 2) zRange[t] = 0u;
    if (t != 0) return;
    float ch = side(max(hi, 0.0), winHigh, u_amount_h);
    float cs = side(max(-lo, 0.0), -winLow, u_amount_s);
    float cap = 0.0;
    if (cs > 0.0) {
        float lift = liftAt < RAMP_SIZE ? RAMP_LO + float(liftAt) * RAMP_STEP + x : x;
        cap = min(min(lift, MAX_LIFT), cs * lo * lo / (1.0 - cs * lo));
        cs = cap / (-lo * max(-lo - cap, 1e-3));
    }
    if (curve1.w == 1.0 && u_blend < 1.0) {
        float k = clamp(u_blend, 0.0, 1.0);
        ch = curve0.x + (ch - curve0.x) * k;
        cs = curve0.y + (cs - curve0.y) * k;
        cap = curve0.z + (cap - curve0.z) * k;
    }
    curve0 = vec4(ch, cs, cap, u_contrast);
    curve1 = vec4(lo, hi, sigma, 1.0);
    imageStore(img_curve, ivec2(0, 0), curve0);
    imageStore(img_curve, ivec2(1, 0), curve1);
}
#endif

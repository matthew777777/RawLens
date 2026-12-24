// SPDX-License-Identifier: Apache-2.0
// D110 motion followed through the burst (src/main/cpp/tools/track.hpp is the CPU twin and explains it). Vectors: half-size px, 2 x int16.
layout(push_constant) uniform P {
    int W, H, w, h, nx, ny, m, M;                          // RAW size, half size, tiles, frame (of the M followed ones)
    float gain, black, scale, a, b, kGrad, ks;
    float s1, s2;                                          // time ratios of the proposals: constant velocity, scaled neighbour
    int mode, from;                                        // from: neighbour frame of the scaled proposal
    float steadyPx, sure, sureBy;
    int sweep, last;                                       // number of this search; of the previous one of this frame in this direction, or -1
} pc;
ivec2 unp(uint v) { return ivec2(int(v << 16) >> 16, int(v) >> 16); }
uint pck(ivec2 v) { return (uint(v.x) & 0xffffu) | (uint(v.y) << 16); }
int at(int t, int i, int j) { return clamp(t / pc.nx + j, 0, pc.ny - 1) * pc.nx + clamp(t % pc.nx + i, 0, pc.nx - 1); }
#ifdef COST
const float kCap = 40.0;
const float kW[8] = float[8](0.24935221, 0.47382673, 0.73899130, 0.94595947, 0.99384617, 0.85699689, 0.60653066, 0.35232195);   // exp(-(2 i - 7.5)^2 / 40.5)
// mean misfit of tile t at vector f in noise variances; stops once it is above `most`. A window is 8 x 8 samples, every second px. ref holds
// just those (even px): brightness and 1 / expected squared misfit. mov has one layer per phase (x & 1, y & 1), so a window is an 8 x 8 texel
// block of one layer and a gather reads four samples.
float cost(int t, ivec2 f, float most) {
    ivec2 o = ivec2(t % pc.nx, t / pc.nx) * 8 - 4, q = o + f, b = q >> 1;
    vec2 one = 1.0 / vec2(textureSize(ref, 0)), r0 = (vec2(o >> 1) + 1.0) * one;
    vec3 m0 = vec3((vec2(b) + 1.0) / vec2(textureSize(mov, 0).xy), float((q.y & 1) * 2 + (q.x & 1)));
    vec2 step2 = 2.0 / vec2(textureSize(mov, 0).xy);
    bool inside = q.x >= 0 && q.y >= 0 && q.x + 14 < pc.w && q.y + 14 < pc.h;
    float s = 0.0, lim = most * pc.ks;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            vec2 k = vec2(i, j), rp = r0 + 2.0 * k * one;
            vec4 d = textureGather(mov, vec3(m0.xy + k * step2, m0.z)) - textureGather(ref, rp, 0);   // samples (0,1) (1,1) (1,0) (0,0)
            vec4 e = min(vec4(kCap), d * d * textureGather(ref, rp, 1));
            if (!inside) {
                ivec4 x = q.x + 4 * i + ivec4(0, 2, 2, 0), y = q.y + 4 * j + ivec4(2, 2, 0, 0);
                e = mix(e, vec4(kCap), bvec4(uvec4(lessThan(x, ivec4(0))) | uvec4(greaterThanEqual(x, ivec4(pc.w))) | uvec4(lessThan(y, ivec4(0))) | uvec4(greaterThanEqual(y, ivec4(pc.h)))));
            }
            s += dot(e, vec4(kW[2 * i], kW[2 * i + 1], kW[2 * i + 1], kW[2 * i]) * vec4(kW[2 * j + 1], kW[2 * j + 1], kW[2 * j], kW[2 * j]));
        }
        if (s > lim) return 1e9;
    }
    return s / pc.ks;
}
#endif

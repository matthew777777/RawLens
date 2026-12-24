// SPDX-License-Identifier: Apache-2.0
// D108, one 8 x 8 block per workgroup. Default: pilot (coefficients below the noise threshold dropped). WIENER: every coefficient scaled by
// E / (E + noise), E = energy of the pilot image's block.
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, binding = 0) readonly buffer I { float rgb[]; };
layout(std430, binding = 1) readonly buffer C { float Rc[]; };         // frames merged besides the reference, raw resolution
layout(binding = 2, r32f) writeonly uniform image2DArray dst;
layout(std430, binding = 3) writeonly buffer O { float wOut[]; };
#ifdef WIENER
layout(binding = 4) uniform sampler2DArray src;
layout(std430, binding = 5) readonly buffer T { float wt[]; };
#define GATHER
#endif
#include "ld.glsl"
#ifdef WIENER
#define V vec2                                                          // x: image, y: pilot
#else
#define V float
#endif
shared V b[64];
shared V c[64];
shared vec4 acc[8];
shared vec4 mean[64];                                                  // colour, frames merged
const float PI16 = 0.19634954084936207;
float basis(int k, int n) { return (k == 0 ? 0.35355339059327379 : 0.5) * cos(float((2 * n + 1) * k) * PI16); }
void main() {
    ivec2 B = ivec2(gl_WorkGroupID.xy), u = ivec2(gl_LocalInvocationID.xy), t = 4 * (B - 1) + u;
    int k = u.y * 8 + u.x;
    ivec2 q = ivec2(reflectI(t.x, pc.W), rowOf(t.y));
    int j = 3 * (q.y * pc.W + q.x);
    vec3 col = vec3(rgb[j], rgb[j + 1], rgb[j + 2]);
    float Y = dot(col, vec3(0.25, 0.5, 0.25));
    mean[k] = vec4(col, Rc[(q.y / pc.s) * (pc.W / pc.s) + q.x / pc.s]);
#ifdef WIENER
    b[k] = vec2(Y, gatherBlocks(q));
#else
    b[k] = Y;
#endif
    barrier();
    if (u.x == 0) {                                                     // block means: colour, frames
        vec4 s = vec4(0);
        for (int i = 0; i < 8; ++i) s += mean[k + i];
        acc[u.y] = s;
    }
    barrier();
    vec4 m = vec4(0);
    for (int i = 0; i < 8; ++i) m += acc[i];
    m /= 64.0;
    float noise = max(dot(vec3(pc.q[0], pc.q[1], pc.q[2]), max(m.xyz, 0.0)) + pc.b, 1e-12) / (1.0 + m.w) * pc.p[u.x] * pc.p[u.y];
    V v = V(0);
    for (int i = 0; i < 8; ++i) v += basis(u.x, i) * b[u.y * 8 + i];     // rows
    barrier();
    c[k] = v;
    barrier();
    v = V(0);
    for (int i = 0; i < 8; ++i) v += basis(u.y, i) * c[i * 8 + u.x];     // columns: coefficient (u.y, u.x)
#ifdef WIENER
    float g = k == 0 ? 1.0 : v.y * v.y / (v.y * v.y + pc.wien * noise), x = v.x * g, e = g * g;
#else
    float g = k == 0 || v * v > pc.thr * noise ? 1.0 : 0.0, x = v * g, e = g;
#endif
    barrier();
    c[k] = V(x);
#ifdef WIENER
    b[k] = vec2(e);
#else
    b[k] = e;
#endif
    barrier();
    if (u.x == 0) {
        float s = 0.0;
#ifdef WIENER
        for (int i = 0; i < 8; ++i) s += b[k + i].x;
#else
        for (int i = 0; i < 8; ++i) s += b[k + i];
#endif
        acc[u.y].x = s;
    }
    barrier();
    if (k == 0) {
        float s = 0.0;
        for (int i = 0; i < 8; ++i) s += acc[i].x;
        wOut[B.y * pc.BX + B.x] = 1.0 / s;
    }
    v = V(0);
    for (int i = 0; i < 8; ++i) v += basis(i, u.y) * c[i * 8 + u.x];
    barrier();
    b[k] = v;
    barrier();
    v = V(0);
    for (int i = 0; i < 8; ++i) v += basis(i, u.x) * b[u.y * 8 + i];
#ifdef WIENER
    float o = v.x;
#else
    float o = v;
#endif
    imageStore(dst, ivec3(t + 4, (B.x & 1) + 2 * (B.y & 1)), vec4(o));
}

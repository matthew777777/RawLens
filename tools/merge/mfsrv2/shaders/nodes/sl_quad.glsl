// SPDX-License-Identifier: Apache-2.0
// sl_quad.comp (1x) and s2_quad.comp (2x, S2 defined)
layout(local_size_x = 8, local_size_y = 8) in;
#include "sl.glsl"

layout(std430, binding = 0) readonly buffer M_ { float merged[]; };
layout(std430, binding = 1) readonly buffer C_ { float clean[]; };
layout(std430, binding = 2) readonly buffer R_ { uint raw[]; };
layout(binding = 3, rgba16f) writeonly uniform image2D Q0;     // checker, mean d^2 (scaled by 1 / noise)
layout(binding = 4, rgba16f) writeonly uniform image2D Q1;     // zipper x, mean |d|
layout(binding = 5, rgba16f) writeonly uniform image2D Q2;     // zipper y, brightness of C
layout(binding = 6, rgba32f) writeonly uniform image2D Q3;     // RAW mean, mean square
#ifdef S2
layout(binding = 7) uniform sampler2D CI;                       // variance inside the raw pixels (s2_prep.comp)
#endif
#include "sl_raw.glsl"
void main() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    if (q.x >= QW() || q.y >= QR()) return;
    vec3 D[4];
    float yc = 0.0, d2 = 0.0, d1 = 0.0, m = 0.0, m2 = 0.0, e = 0.0;
    for (int k = 0; k < 4; ++k) {
        ivec2 t = 2 * q + ivec2(k & 1, k >> 1);
        int i = 3 * (t.y * pc.W + t.x);
        vec3 c = vec3(clean[i], clean[i + 1], clean[i + 2]);
        D[k] = vec3(merged[i], merged[i + 1], merged[i + 2]) - c;
        float d = lum(D[k]), r = rawAt(t.x, t.y);
        yc += 0.25 * lum(c), d2 += 0.25 * d * d, d1 += 0.25 * abs(d), m += 0.25 * r, m2 += 0.25 * r * r;
#ifdef S2
        e += 0.25 * texelFetch(CI, t, 0).w;
#endif
    }
    imageStore(Q0, q, vec4(0.25 * (D[0] - D[1] - D[2] + D[3]), min(d2 / noiseOf(yc), 6e4)));
    imageStore(Q1, q, vec4(0.25 * (D[0] - D[1] + D[2] - D[3]), d1));
    imageStore(Q2, q, vec4(0.25 * (D[0] + D[1] - D[2] - D[3]), yc));
    imageStore(Q3, q, vec4(m, m2, e, 0));
}

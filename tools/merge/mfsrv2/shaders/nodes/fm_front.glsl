// SPDX-License-Identifier: Apache-2.0
// Body of fm_front.comp / fm_front_g.comp.
layout(local_size_x_id = 0, local_size_y_id = 1, local_size_z = 1) in;
#include "strip.glsl"
layout(std430, binding = 0) readonly buffer A { uint raw[]; };       // two samples per word, row ry first
layout(binding = 1, rgba16) writeonly uniform image2D quads;
layout(binding = 2, r32f) writeonly uniform image2D z;
#ifdef GREY
layout(binding = 3, r16) writeonly uniform image2D grey;             // quad brightness for the clean mosaic (greyCode in strip.glsl)
#endif
vec4 gat0(vec4 j, vec4 a, vec4 b) {                                  // see gat_quad.comp
    vec4 c = 0.375 * a * a + b, lo = mix(vec4(-1e30), -c / max(a, vec4(1e-30)), greaterThan(a, vec4(0))), j0 = max(lo, vec4(0));
    j = max(j, lo);
    return 2.0 * (j - j0) / max(sqrt(max(mix(c, a * (j - lo), greaterThan(a, vec4(0))), vec4(0))) + sqrt(max(c, vec4(0))), vec4(1e-20));
}
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    int QW = pc.W >> 1;
    if (p.x >= QW || p.y >= (pc.rh >> 1)) return;
    uint u = raw[2 * p.y * QW + p.x], d = raw[(2 * p.y + 1) * QW + p.x];
    vec4 q = vec4(u & 0xffffu, u >> 16, d & 0xffffu, d >> 16) / 65535.0;
    imageStore(quads, p, q);
#ifdef GREY
    imageStore(grey, p, vec4(greyCode(q)));
#endif
    vec4 g = gat0(norm(q), vec4(pc.a0, pc.a1, pc.a1, pc.a2), vec4(pc.b0, pc.b1, pc.b1, pc.b2));
    imageStore(z, p, vec4(0.25 * (g.x + g.y + g.z + g.w)));
}

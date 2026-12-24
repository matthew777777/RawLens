// SPDX-License-Identifier: Apache-2.0
// D122: the kernel change of KernelNet at the output position (raw coordinates p + o of the reference): Omega -> M Omega M^T, M = [[m11, 0], [m21, m22]].
vec3 netAt(ivec2 p, vec2 o) {
    vec3 m = textureLod(netM, ((vec2(p) + o - 0.5) * 0.5 + 0.5) / vec2(textureSize(netM, 0)), 0.0).xyz;
    return vec3(exp(m.x), m.y, exp(m.z));
}
vec3 netOmega(vec3 m, vec3 o) {
    vec3 r = vec3(m.x * m.x * o.x, m.x * (m.y * o.x + m.z * o.y), m.y * m.y * o.x + 2.0 * m.y * m.z * o.y + m.z * m.z * o.z);
    return r;
}

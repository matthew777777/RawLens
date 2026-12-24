// SPDX-License-Identifier: Apache-2.0
vec4 gat0(vec4 j, vec4 a, vec4 b) {                                  // see gat_quad.comp
    vec4 c = 0.375 * a * a + b, lo = mix(vec4(-1e30), -c / max(a, vec4(1e-30)), greaterThan(a, vec4(0))), j0 = max(lo, vec4(0));
    j = max(j, lo);
    return 2.0 * (j - j0) / max(sqrt(max(mix(c, a * (j - lo), greaterThan(a, vec4(0))), vec4(0))) + sqrt(max(c, vec4(0))), vec4(1e-20));
}

// SPDX-License-Identifier: Apache-2.0
vec2 vecUp(ivec2 q) {                                             // refined motion at quad q of the maps, bilinear
    ivec2 h = q >> 1, d = 2 * (q & 1) - 1;
    return mix(mix(vecAt(h), vecAt(h + ivec2(d.x, 0)), 0.25), mix(vecAt(h + ivec2(0, d.y)), vecAt(h + d), 0.25), 0.25);
}

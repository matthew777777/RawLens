// SPDX-License-Identifier: GPL-3.0-or-later
// Frame quads: from hp_load's image, or -DRAW straight from the mapped RAW16 upload (measured noise: a companion is
// read twice, by its pyramid and its warp, so unpacking it into an image first costs more than it saves).
#ifdef RAW
layout(std430, set = 0, binding = 0) readonly buffer Raw { uint w[]; } raw;  // two codes per word
vec4 quadAt(ivec2 c, ivec2 cells, vec4 black, vec4 offset, float gain, float scale) {  // hp_load's conversion
    int i = 2 * c.y * cells.x + c.x;
    uint a = raw.w[i], b = raw.w[i + cells.x];
    vec4 v = vec4(a & 0xffffu, a >> 16, b & 0xffffu, b >> 16);
    return clamp(((v - black) * gain + black + offset) * scale, vec4(0.0), vec4(65535.0));
}
#endif

// SPDX-License-Identifier: Apache-2.0
vec2 blkAt(ivec2 h) {                                          // block motion (quad px) of half texel h of the maps
    ivec2 n = ivec2(pc.W, pc.H) >> 2, b = clamp(h + ivec2(0, pc.sy >> 2), ivec2(0), n - 1);
    return texelFetch(blkT, ivec3(b, pc.frame), 0).xy * 0.5;
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
// Tiled RCD: copy one tile's inner (halo-free) rectangle into the full-frame RGB.
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp image2D;
layout(local_size_x = 8, local_size_y = 8) in;
uniform sampler2D u_rgb;     // tile RGB (EGL import)
uniform ivec2 u_src;         // inner rectangle origin inside the tile
uniform ivec2 u_dst;         // same rectangle in the full frame
uniform ivec2 u_size;        // rectangle size
layout(binding = 0, rgba16f) writeonly uniform highp image2D img_out;
// Lens shading folded in here, once per pixel (u_rgb_lens), instead of in every
// rcd_final neighbourhood fetch (chroma cleanup reads up to 25 neighbours).
uniform int u_rgb_lens;
#import luma
void main() {
    ivec2 q = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(q, u_size))) return;
    highp vec4 rgb = texelFetch(u_rgb, u_src + q, 0);
    if (u_rgb_lens != 0) rgb.rgb *= luma_lens_gain(u_dst + q);
    imageStore(img_out, u_dst + q, rgb);
}

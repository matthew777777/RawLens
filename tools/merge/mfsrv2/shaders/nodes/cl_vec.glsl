// SPDX-License-Identifier: Apache-2.0
#include "cl_blk.glsl"
vec2 vecAt(ivec2 h) { return texelFetch(v, clamp(h, ivec2(0), HN() - 1), 0).xy; }

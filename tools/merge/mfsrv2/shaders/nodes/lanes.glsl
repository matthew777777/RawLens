// SPDX-License-Identifier: Apache-2.0
// Tiles of 16 threads. Narrow: one tile per group (subgroups of 16, Mali). WIDE: four tiles per group of 64 for GPUs whose subgroups are that
// wide (Adreno), where a group of 16 leaves three quarters of the lanes empty; every tile sums its own 16 lanes. Same sums but for the order of adding.
// The sums exchange halves inside each 16 lanes: faster than clustered sums on Adreno 840, and Adreno 830 has no clustered ones.
#ifdef WIDE
layout(local_size_x = 64) in;
#define LANE int(gl_LocalInvocationIndex & 15u)
#define GROUP ivec2(int(gl_WorkGroupID.x) * 4 + int(gl_LocalInvocationIndex >> 4), int(gl_WorkGroupID.y))
#extension GL_KHR_shader_subgroup_shuffle : require
#define SUM_OF(T) T SUM16(T x) { x += subgroupShuffleXor(x, 1u); x += subgroupShuffleXor(x, 2u); x += subgroupShuffleXor(x, 4u); return x + subgroupShuffleXor(x, 8u); }
int MAX16(int x) { for (uint k = 1u; k < 16u; k <<= 1) x = max(x, subgroupShuffleXor(x, k)); return x; }
SUM_OF(float)
SUM_OF(vec2)
SUM_OF(vec3)
SUM_OF(vec4)
SUM_OF(uvec4)
#else
layout(local_size_x = 16) in;
#define LANE int(gl_LocalInvocationIndex)
#define GROUP ivec2(gl_WorkGroupID.xy)
#define SUM16(x) subgroupAdd(x)
#define MAX16(x) subgroupMax(x)
#endif

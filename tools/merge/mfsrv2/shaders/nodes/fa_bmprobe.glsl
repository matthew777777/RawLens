// SPDX-License-Identifier: Apache-2.0
// Body of fa_bmprobe.comp / fa_bmprobes.comp.
#extension GL_QCOM_image_processing : require
layout(local_size_x = 1) in;
#ifdef SEP
layout(binding = 0) uniform texture2D bmRefT;
layout(binding = 1) uniform texture2D bmMovT;
layout(binding = 2) uniform sampler bmS;
#define BR sampler2D(bmRefT, bmS)
#define BMV sampler2D(bmMovT, bmS)
#define B0 3
#else
layout(binding = 0) uniform sampler2D bmRef;
layout(binding = 1) uniform sampler2D bmMov;
#define BR bmRef
#define BMV bmMov
#define B0 2
#endif
layout(binding = B0) uniform sampler2D ref;
layout(binding = B0 + 1) uniform sampler2D mov;
layout(std430, binding = B0 + 2) writeonly buffer O { float o[]; };
void main() {
    uvec2 a = uvec2(8, 8), b = uvec2(9, 9), n = uvec2(16, 16);
    float sad = 0.0, ssd = 0.0;
    for (int y = 0; y < 16; ++y)
        for (int x = 0; x < 16; ++x) {
            float d = texelFetch(ref, ivec2(a) + ivec2(x, y), 0).r - texelFetch(mov, ivec2(b) + ivec2(x, y), 0).r;
            sad += abs(d), ssd += d * d;
        }
    o[0] = textureBlockMatchSADQCOM(BR, a, BMV, b, n).x, o[1] = sad;
    o[2] = textureBlockMatchSSDQCOM(BR, a, BMV, b, n).x, o[3] = ssd;
}

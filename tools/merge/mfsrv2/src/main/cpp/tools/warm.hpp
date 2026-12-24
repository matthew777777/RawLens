// SPDX-License-Identifier: Apache-2.0
// A small made-up burst with everything the merge branches on: texture finer than half size, edges, flat areas, clipped light, an object that
// moves against the camera, noise. Merged once after an install, it leaves the compiled shaders in the pipeline cache for the first photo.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mfsrv2 {
constexpr int kWarmFrames = 4, kWarmSize = 1024;

inline std::vector<uint16_t> warmBurst(const float black[4], float white) {
    const int N = kWarmSize;
    std::vector<uint16_t> r((size_t)kWarmFrames * N * N);
    uint32_t s = 1;
    auto rnd = [&] { s ^= s << 13, s ^= s >> 17, s ^= s << 5; return (float)(s >> 8) / 16777216.0f - 0.5f; };
    for (int n = 0; n < kWarmFrames; ++n)
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) {
                float X = x + 1.3f * n, Y = y - 0.8f * n;
                if (std::abs(x - 700) < 90 && std::abs(y - 300) < 90) X += 4.6f * n, Y += 3.1f * n;
                float v = 0.05f + 0.10f * Y / N;                                                    // flat, slowly brighter
                const int cell = ((int)X / 256 & 3) + 4 * ((int)Y / 256 & 3);
                if (cell % 5 == 0) v += 0.05f * std::sin(2.6f * X + 0.4f * Y);                       // too fine for half size
                else if (cell % 5 == 1) v += 0.06f * std::sin(0.35f * X) * std::sin(0.27f * Y);
                else if (cell % 5 == 2) v += std::fmod(X + 0.3f * Y, 64.0f) < 32 ? 0.12f : 0.0f;      // edges
                else if (cell == 8) v = 1.4f;                                                       // clipped
                const int c = 2 * (y & 1) + (x & 1);
                v *= c == 0 ? 0.6f : c == 3 ? 0.5f : 1.0f;
                v += (rnd() + rnd() + rnd()) * 2 * std::sqrt(std::max(v, 0.0f) * 2e-4f + 1e-6f);
                r[((size_t)n * N + y) * N + x] = (uint16_t)std::clamp(black[c] + v * (white - black[c]) + 0.5f, 0.0f, white);
            }
    return r;
}
}  // namespace mfsrv2

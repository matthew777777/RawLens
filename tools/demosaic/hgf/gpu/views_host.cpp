// SPDX-License-Identifier: Apache-2.0
// Host test of hgfu/views.h: views_host IN.f32 W H GREEN_FIRST A B OUT.f32 (balanced samples, >= 1.4 = clipped; W = H)
#include "../../../../app/src/main/cpp/hgfu/views.h"
#include <cstdio>
#include <cstdlib>
int main(int c, char** v) {
    if (c < 8) return 2;
    const int w = atoi(v[2]), h = atoi(v[3]); const bool green = atoi(v[4]);
    if (w != h) return 2;
    std::vector<float> s(size_t(w) * h);
    FILE* f = fopen(v[1], "rb"); if (!f || fread(s.data(), 4, s.size(), f) != s.size()) return 1; fclose(f);
    for (auto& x : s) if (x >= 1.4f) x = hgfu::kClipped;
    const auto map = hgfu::measureViews(w, h, green, float(atof(v[5])), float(atof(v[6])), [&] { return [&](int y, float* out) { std::copy_n(s.data() + size_t(y) * w, w, out); }; });
    hgfu::turnBlocks(map, s.data(), w, 0, 0);
    f = fopen(v[7], "wb"); fwrite(s.data(), 4, s.size(), f); fclose(f);
}

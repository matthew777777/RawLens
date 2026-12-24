// SPDX-License-Identifier: GPL-3.0-or-later
// Host / adb test of the app engine: app_host IN.u16 W H BLOCK ORDER BLACK WHITE HALF OUT.u16 [REPEATS]. Output on the source code scale.
// NO_GAIN=1, NO_VIEWS=1 switch those corrections off; NOISE_SCALE=2: stronger noise removal. RGB_OUT=file: also the one-step RGB (11/11/10-bit sqrt words, hgfu.h).
#include "../../../../app/src/main/cpp/hgfu/hgfu.h"
#include "../../../../app/src/main/cpp/common/block_gain_flatten.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c, char** v) {
    if (c < 10) return 2;
    hgfu::Job j; j.width = atoi(v[2]); j.height = atoi(v[3]); j.stride = j.width; j.block = atoi(v[4]); j.order = atoi(v[5]);
    j.black = j.outBlack = atof(v[6]); j.white = j.outWhite = atof(v[7]); j.half = atoi(v[8]);
    std::vector<uint16_t> s(size_t(j.width) * j.height), d(s.size() / (j.half ? 4 : 1));
    FILE* f = fopen(v[1], "rb"); if (!f || fread(s.data(), 2, s.size(), f) != s.size()) return 1; fclose(f);
    j.src = s.data(); j.dst = d.data();
    const char* rgbOut = getenv("RGB_OUT"); std::vector<uint32_t> rgb(rgbOut ? d.size() : 0); if (rgbOut) j.rgb = rgb.data();
    if (getenv("NO_VIEWS")) j.views = false;
    if (const char* k = getenv("NOISE_SCALE")) j.noiseScale = float(atof(k));
    const auto g0 = std::chrono::steady_clock::now();
    const auto g = rawlens::measureBlockGainMap(s.data(), j.width, j.height, j.block, j.black, j.white);  // as the app
    if (g.flatTiles && !getenv("NO_GAIN")) { j.gain = g.gain.data(); j.gainCols = g.cols; j.gainRows = g.rows; }
    printf("sub-pixel gain: %d flat tiles, order %d, p-p %.1f %%, %.0f ms\n", g.flatTiles, g.order, g.peakToPeak * 100, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count());
    for (int i = c > 10 ? atoi(v[10]) : 1; i-- > 0;) {
        hgfu::Report r; const bool ok = hgfu::remosaic(j, r);
        printf("%s a=%.3g b=%.3g gainR=%.3f gainB=%.3f %.0f ms %.1f ms/MP reversed %.2f\n", ok ? "ok" : r.error, r.noiseA, r.noiseB, r.gainR, r.gainB, r.ms, r.ms / (s.size() * 1e-6), r.reversed); if (!ok) return 1;
    }
    f = fopen(v[9], "wb"); fwrite(d.data(), 2, d.size(), f); fclose(f);
    if (rgbOut) { f = fopen(rgbOut, "wb"); fwrite(rgb.data(), 4, rgb.size(), f); fclose(f); }
}

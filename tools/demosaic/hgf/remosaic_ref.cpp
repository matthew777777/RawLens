// SPDX-License-Identifier: GPL-3.0-or-later
// Reference for eval_remosaic.py: the app's previous block-CFA remosaic (rawr, GPL-3.0). In place on u16.
#include "../../../app/src/main/cpp/common/block_gain_flatten.h"
#include "../../../app/src/main/cpp/vivo_raw/CfaRemosaic.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
int main(int c, char** v) {  // FILE W H BLOCK ORDER QUALITY(0 standard, 1 detail, 2 high) [BLACK WHITE: flatten sub-pixel gains first, as the app]
    if (c < 7) return 2;
    const uint32_t w = atoi(v[2]), h = atoi(v[3]); std::vector<uint16_t> d(size_t(w) * h);
    FILE* f = fopen(v[1], "rb"); if (!f || fread(d.data(), 2, d.size(), f) != d.size()) return 1; fclose(f);
    if (c > 8) {
        rawlens::flattenBlockGain(d.data(), int(w), int(h), atoi(v[4]), atof(v[7]), atof(v[8]));
    }
    using Q = rawrcam::imaging::CfaRemosaicQuality; const int q = atoi(v[6]);
    rawrcam::imaging::remosaicBlockCfa(d.data(), w, h, atoi(v[4]), atoi(v[5]), 4, q == 2 ? Q::High : q ? Q::Detail : Q::Standard, 1.0f);
    f = fopen(v[1], "wb"); fwrite(d.data(), 2, d.size(), f); fclose(f);
}

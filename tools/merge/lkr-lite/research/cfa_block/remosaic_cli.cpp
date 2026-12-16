// SPDX-License-Identifier: GPL-3.0-or-later
// rawr block-CFA remosaic on a raw uint16 file (research harness): in out w h block order quality
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../../../../../app/src/main/cpp/vivo_raw/CfaRemosaic.h"
int main(int argc, char** argv) {
  if (argc != 8) { std::fprintf(stderr, "usage: in out w h block order quality(0 fast 1 std 2 high 3 detail)\n"); return 2; }
  const unsigned w = std::atoi(argv[3]), h = std::atoi(argv[4]), n = std::atoi(argv[5]), order = std::atoi(argv[6]);
  const auto q = static_cast<rawrcam::imaging::CfaRemosaicQuality>(std::atoi(argv[7]));
  std::vector<uint16_t> px(size_t(w) * h);
  FILE* f = std::fopen(argv[1], "rb"); if (!f || std::fread(px.data(), 2, px.size(), f) != px.size()) return 1; std::fclose(f);
  rawrcam::imaging::remosaicBlockCfa(px.data(), w, h, n, order, 8, q, 1.0f);
  f = std::fopen(argv[2], "wb"); std::fwrite(px.data(), 2, px.size(), f); std::fclose(f);
  return 0;
}

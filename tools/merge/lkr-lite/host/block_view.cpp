// SPDX-License-Identifier: GPL-3.0-or-later
// Research CLI only: Bayer view of a block-CFA frame with rawr's remosaic (app/src/main/cpp/vivo_raw/CfaRemosaic.h,
// GPL-3.0). Used for alignment / noise fit / start image; the merge fits the original samples.
#include <algorithm>
#include <cstdint>
#include <thread>
#include "../../../../app/src/main/cpp/vivo_raw/CfaRemosaic.h"

void BlockBayerView(uint16_t* px, int w, int h, int block, int order) {
  const uint32_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
  rawrcam::imaging::remosaicBlockCfa(px, uint32_t(w), uint32_t(h), uint32_t(block), uint32_t(order), threads,
                                     block == 2 ? rawrcam::imaging::CfaRemosaicQuality::Detail
                                                : rawrcam::imaging::CfaRemosaicQuality::High, 1.0f);
}

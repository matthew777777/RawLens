// SPDX-License-Identifier: Apache-2.0
//
// Decoder for .CRAW frame payloads: 1 Balanced, 2 Live v1 — Legacy, 3 Live v2,
// 4 Compact, 6 Live VL (SPEC.md section 3).
// Treats input as untrusted: every length and offset is bounds-checked.
#pragma once

#include <craw/CodecNames.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace craw {

// RGB (SPEC 3.8): cell frame carrying a half-size RGB image (codecs 2, 3 and 4).
#ifndef CRAW_CFA_DEFINED
#define CRAW_CFA_DEFINED
enum class Cfa : uint8_t { RGGB = 0, GRBG = 1, GBRG = 2, BGGR = 3, RGB = 4 };
#endif

struct FrameInfo {
    uint32_t width = 0, height = 0;
    uint8_t bitDepth = 0;
    Cfa cfa = Cfa::RGGB;
    uint16_t tile = 0, riceInit = 0;
    uint32_t crc = 0;
    uint8_t codec = 1;    // 1 Fast, 2 Live, 3 Live, 4 Compact — Offline, 6 Live VL (lossy)
    bool hasCrc = true;   // frame CRC present (header flags bit 0 clear)
};

struct DecodeError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Parses only the payload header.
FrameInfo probeFrame(const uint8_t* payload, size_t size);

// Decodes into `out` (width * height samples, row-major) and verifies the
// frame CRC (codec 6: CRC of the decoded samples, which differ from the
// sensor samples by design). Throws DecodeError on malformed or corrupt input.
// threads > 1 decodes tiles in parallel on a process-wide pool of workers that
// stay alive between frames (a call that finds the pool busy starts its own
// threads); the frame CRC is then checksummed in parallel bands too.
FrameInfo decodeFrame(const uint8_t* payload, size_t size, std::vector<uint16_t>& out,
                      unsigned threads = 1);

}  // namespace craw

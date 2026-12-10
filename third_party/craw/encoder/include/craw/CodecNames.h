// SPDX-License-Identifier: Apache-2.0
#ifndef CRAW_CODEC_NAMES_H
#define CRAW_CODEC_NAMES_H
#include <cstdint>
namespace craw {
struct CodecInfo {
    const char* name;  // UTF-8, for display
    uint8_t id;        // FrameDesc::codec / FrameInfo::codec
    bool lossless;
};

// The codecs to offer for new recordings, fastest encoder first. Each lossless
// entry is slower than the one before it and makes smaller files; a codec that
// is beaten by another moves to kDeprecatedCodecs. Build menus from this array
// and they follow the library:
//   for (const craw::CodecInfo& c : craw::kCodecs) menu.add(c.name, c.id);
// Save the id, never the name or the position: ids are permanent, names and
// order may change. When a saved id is no longer listed, use kDefaultCodec.
inline constexpr CodecInfo kCodecs[] = {
    {"CRAW Live", 3, true},
    {"CRAW Dense", 5, true},
    {"CRAW Live VL — Visually Lossless", 6, false},
};
inline constexpr uint8_t kDefaultCodec = 3;

// Still decoded, and still encoded when asked for by id, so old takes and apps
// keep working. Do not offer them for new recordings:
//   Live v1   larger files than Live for about 15 % more speed
//   Balanced  no smaller than Live, about twice the encode and four times the decode time
//   Compact   larger files than Dense, about three times the encode time
inline constexpr CodecInfo kDeprecatedCodecs[] = {
    {"CRAW Live v1 — Legacy", 2, true},
    {"CRAW Balanced — Legacy", 1, true},
    {"CRAW Compact — Legacy", 4, true},
};

// Menu entry for automatic selection. Not a codec and never stored in a file:
// resolve it with the Encoder's chooseCodec() (craw/AutoCodec.h) before encoding.
inline constexpr CodecInfo kAutoCodec = {"CRAW Auto", 0, true};

// Display only: never use these labels to select a decoder or rewrite metadata.
// IDs and historical names (Fast, Live v1, Live v2, Compact) remain compatible.
constexpr const char* codecDisplayName(uint8_t codec) {
    for (const CodecInfo& c : kCodecs)
        if (c.id == codec) return c.name;
    for (const CodecInfo& c : kDeprecatedCodecs)
        if (c.id == codec) return c.name;
    return "Unknown CRAW codec";
}
} // namespace craw
#endif

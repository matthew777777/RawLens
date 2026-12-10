// SPDX-License-Identifier: Apache-2.0
#ifndef CRAW_CODEC_NAMES_H
#define CRAW_CODEC_NAMES_H
#include <cstdint>
namespace craw {
struct CodecInfo {
    const char* name;  // UTF-8, for display
    uint8_t id;        // FrameDesc::codec / FrameInfo::codec
};

// Every codec of this library version, by ID. Build menus from this array and
// they follow the library:
//   for (const craw::CodecInfo& c : craw::kCodecs) menu.add(c.name, c.id);
// Save the id, never the name or the position: ids are permanent, names may change.
inline constexpr CodecInfo kCodecs[] = {
    {"CRAW Balanced", 1},
    {"CRAW Live v1 — Legacy", 2},
    {"CRAW Live", 3},
    {"CRAW Compact — Offline", 4},
    {"CRAW Dense", 5},
    {"CRAW Live VL — Visually Lossless", 6},  // lossy
};

// Display only: never use these labels to select a decoder or rewrite metadata.
// IDs and historical names (Fast, Live v1, Live v2, Compact) remain compatible.
constexpr const char* codecDisplayName(uint8_t codec) {
    for (const CodecInfo& c : kCodecs)
        if (c.id == codec) return c.name;
    return "Unknown CRAW codec";
}
} // namespace craw
#endif

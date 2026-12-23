// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// HDR+ burst merge on Vulkan: a port of Burst Photo (martin-marek/hdr-plus-swift, GPL-3.0), checked against the
// original's own code by tools/merge/hdrplus-oracle. Parity, speed and memory: PARITY.md.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HdrPlusContext HdrPlusContext;

// Number of compute programs.
int hdrplus_shader_count(void);
// Manifest entry i (0-based), e.g. "hp_load". NULL when out of range.
const char* hdrplus_shader_name(int i);

// Creates instance + device + compute queue + command pool.
HdrPlusContext* hdrplus_create(char* errmsg, size_t errmsg_len);
// Persistence path for the process pipeline cache (e.g. the app cache
// dir's hdrplus.bin). Call before hdrplus_load_shaders for a warm start;
// null/empty keeps an in-memory-only cache.
void hdrplus_set_pipeline_cache_path(HdrPlusContext* ctx, const char* path);
// Loads every manifest shader from "spirv/hdrplus/<name>.spv" via assetMgr
// (AAssetManager* on Android, base-dir path as const char* on desktop)
// and creates the compute pipelines. Returns the loaded count, or -1
// with errmsg set.
int hdrplus_load_shaders(HdrPlusContext* ctx, void* assetMgr, char* errmsg, size_t errmsg_len);
int hdrplus_loaded_shader_count(const HdrPlusContext* ctx);
void hdrplus_destroy(HdrPlusContext* ctx);

// Merge parameters.
typedef struct HdrPlusParams {
    float strength;       // upstream "noise reduction" slider, 1..22 (default 13)
    uint32_t tile_size;   // 16 or 32 (64 unsupported upstream)
    uint32_t search_distance;  // 32, 64 or 128 (default 64)
    int high_quality;     // 0 = spatial ("Fast"), nonzero = frequency ("Higher quality")
    // Upstream "exposure control": nonzero (upstream's default) = black levels and colour factors are used;
    // 0 = "Off", which treats them as unknown. The output gain of that option is not applied.
    int exposure_control;
    // Nonzero: upstream's bracketed merge when iso_time differs between frames (the darkest frame becomes the
    // reference, the others are scaled to it). 0 (default): every burst merges as uniform.
    int brackets;
    // RawLens motion gate for uniform bursts (HQ after rawr, Fast = hp_fuse): nonzero noise_offset (or slope) = the burst's
    // own noise decides what merges, tile by tile, and strength / frame_strengths / strength_maps are ignored. Variance
    // of a raw code = noise_slope * (code - black) + noise_offset. Needs iso_time to even out exposure drift.
    // Both 0 (default) = upstream's strength.
    float noise_slope, noise_offset;
    const float* iso_time;       // NULL or frame_count values ISO * seconds; also sets the hot-pixel strength
    const float* color_factors;  // NULL or frame_count * (R, G, B) as-shot neutral, for the alignment pyramid
    // Optional per-frame strengths (RawLens extension, step 4): one float per
    // input frame, each 1..22 like strength; the reference entry is validated
    // but unused (the reference adds unweighted). NULL (default) merges every
    // companion at strength.
    const float* frame_strengths;  // NULL or frame_count floats, 1..22 each
    // Optional per-frame strength maps (RawLens extension, step-4 maps,
    // both paths): N concatenated row-major mw*mh 1..22 strength maps
    // (mw/mh from hdrplus_strength_map_cells), the reference slice
    // validated but unused. NULL (default) keeps the upstream merge
    // path. A present map supersedes frame/global strength per block
    // (Fast: robustness map; HQ: Wiener-norm triples).
    const float* strength_maps;  // NULL or N*mw*mh floats, 1..22 each
    // Optional output sink (RawLens): with out == NULL, the merged normalized floats go here instead,
    // only after every image and scratch buffer of the merge is freed, so the caller's output array
    // never coexists with the GPU peak. Called with consecutive row ranges in order
    // (first_float = offset into the W*H plane); nonzero return fails the merge.
    int (*write_output)(void* user, const float* src, size_t first_float, size_t count);
    void* write_output_user;
} HdrPlusParams;

// Strength-map grid (step-4 maps): one strength per HDRPLUS_MAP_BLOCK_PX
// block covering the unpadded frame. Must match
// HdrPlusAutoTuning.MAP_BLOCK_PX and the shader's q>>4 lookup.
#define HDRPLUS_MAP_BLOCK_PX 32
static inline void hdrplus_strength_map_cells(int width, int height, int* mw, int* mh) {
    if (mw != 0) *mw = (width + HDRPLUS_MAP_BLOCK_PX - 1) / HDRPLUS_MAP_BLOCK_PX;
    if (mh != 0) *mh = (height + HDRPLUS_MAP_BLOCK_PX - 1) / HDRPLUS_MAP_BLOCK_PX;
}

void hdrplus_default_params(HdrPlusParams* p);

// Full burst merge. Frames are W*H uint16 RAW samples each (row-major,
// even W/H, 2..64 frames); black_by_phase holds 4 floats per frame in
// (y&1)*2+(x&1) order with phase 0 at the frame's (0,0); white holds one
// float per frame. Hot pixels are found in the burst itself.
// Output is the merged normalized CFA (W*H floats, same geometry as the
// inputs). Returns 0 on success. Single-threaded per context.
int hdrplus_merge(HdrPlusContext* ctx, const uint16_t* const* frames, const float* black_by_phase,
                  const float* white, int frame_count, int width, int height, int ref_index,
                  const HdrPlusParams* params, float* out,
                  char* errmsg, size_t errmsg_len);

// Timestamp-derived GPU time (ms) of the last hdrplus_merge run.
double hdrplus_last_gpu_ms(const HdrPlusContext* ctx);

#ifdef __cplusplus
}  // extern "C"
#endif

# HDR+ merge parity runner (desktop Vulkan)

> See [current repository state](../../../docs/CURRENT_STATE.md) for app integration, current merge names, build requirements and the scope of historical evidence.

Runs the exact host + recorder sources the app ships
(`app/src/main/cpp/hdrplus/`, minus JNI) on desktop Vulkan
(KosmicKrisp on macOS) and checks both merge paths on synthetic bursts:

- **identity**: N identical frames merge back to the input —
  float-rounding only for spatial (~140 dB expected, bar 80 dB),
  plus mild deconvolution gain for frequency (bar 50 dB);
- **denoise**: noisy bursts merge closer to clean than any single
  frame (bar: +2 dB gain, 45 dB absolute);
- **determinism**: repeated runs are bit-identical;
- **shift**: a translated alternate still merges (exercises tile
  alignment + warp end to end);
- every output sample is finite.

These are sanity checks. The comparison with Burst Photo itself is `../hdrplus-oracle`.

## Build and run

```
cmake -S tools/merge/hdrplus-parity -B build/hdrplus-parity -DCMAKE_BUILD_TYPE=Release
cmake --build build/hdrplus-parity
./build/hdrplus-parity/hdrplus_parity app/src/main/assets
```

macOS uses the LunarG Vulkan SDK with the KosmicKrisp driver (`$VULKAN_SDK`, else the newest `~/VulkanSDK`), set up
in `../hdrplus-vulkan.cmake`. Linux uses `find_package(Vulkan)`.

Exit 0 iff every check passes. GPU milliseconds print per run
for information only (device-dependent, not asserted).

A second argument restricts the run for debugging: `fast`, `hq`,
`shift-fast`, or `shift-hq`. With `HDRPLUS_DUMP_DIR` set to a directory,
each merge also writes raw intermediate dumps (`hdrp_align_a`,
`hdrp_aligned`, `hdrp_weight`, `hdrp_tile_cost`, level images, padded
frames — whichever the path's layout holds) from the last merge:

```
HDRPLUS_DUMP_DIR=/tmp/hdrdump ./build/hdrplus-parity/hdrplus_parity \
    app/src/main/assets shift-fast
```

Reference numbers (Apple M1, 2026-10-06, earlier port): Fast identity 159.7 dB,
Fast denoise +5.8 dB, HQ identity 56.0 dB, HQ denoise +5.3 dB,
Fast shift 159.8 dB (center crop), HQ shift 55.6 dB,
HQ-perpass identity 56.0 dB, HQ-perpass shift 55.6 dB.

## Sensor-resolution memory regression

The `sensor` argument merges eight distinct synthetic 4208×3120 frames
(the Xiaomi M2004J19C geometry) through Fast and HQ, checking finite,
nonempty results. This allocates production-size resources; use a machine
with sufficient free memory.

```
./build/hdrplus-parity/hdrplus_parity app/src/main/assets sensor
```

For exact comparisons, `HDRPLUS_PARITY_OUTPUT=/tmp/fixed.bin` appends every
successful merge's normalized float CFA to that file. Use a fresh output
path for each run, run the HEAD and changed executables with identical
arguments and assets on the same GPU, then compare the files with `cmp`.
This checks the complete output rather than just the reported PSNR.

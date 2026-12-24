# LK-R Lite v2

The LK-R merge of the RawLens app since 2026-12-21, at 1x and 2x: burst RAW frames in, one linear RGB image out, on Vulkan
(Mali, Adreno; KosmicKrisp on a Mac). It replaces the tile solver of LK-R Lite and keeps that engine's front end
(`../lkr-lite`: noise fit, alignment, tiling, blending, DNG I/O, JNI).

| Name | Where |
|---|---|
| LK-R Lite v2 | full name: Settings, Lab, photo info, documents |
| LK-R v2 | short name: quick tile, status line, zoom chip, Merges screen |
| LK-R Lite | the old solver: desktop reference and fallback only |
| `_LK-R` | file name suffix, unchanged so older photos are still recognised |

## Steps of a tile

1. Start image from the learned demosaic of the reference frame (`lkr_v2*.hgf.bin`), the only network.
2. Data steps over all frames, with sub-pixel motion refined in between (`host/v2_pipeline.cpp`, schedule in `lkr_v2*.txt`).
3. Frame check: each frame against the solve and the reference, limits from the measured noise (`host/nodes/frame_check.cpp`);
   an exception for patterns as fine as the pixels (`host/nodes/fine_pattern.cpp`). Exposure brackets keep the older per-sample test (`bracket_check.cpp`).
4. Checker cut (`nodes/top_cut.cpp`), noise removal per detail size (`nodes/shrink.cpp`), fine contrast, finishing (`host/finish/`).

## Code

| File | What |
|---|---|
| `host/v2_hook.cpp` | the entry the front end calls: model per scale, one tile in, one tile out |
| `host/v2_config.h` | every `LKRV2_*` switch, read once, with its default per scale |
| `host/v2_state.h` | `TileState`: what the steps of one tile share (sizes, noise, motion, named GPU buffers) |
| `host/v2_pipeline.h` | the order of the steps, their timing and dumps |
| `host/nodes/` | one step per file; image steps on the CPU in `image_nodes.h` |
| `host/finish/` | the finish, in the order of `finish.cpp` |
| `shaders.cmake`, `params.cmake` | shader variants; the C++ struct of a shader's parameters is generated from its GLSL block |
| `sources.cmake` | the one list of host files, for the app, the command line and the test tools |

A new step: a file in `host/nodes/`, a line in `v2_pipeline.cpp`, its file in `sources.cmake`, its shader in `shaders.cmake`.

Python: `python/lkr/v2/steps_v2.py` holds the frame check, restart, fine pattern, checker cut, noise removal and contrast as plain NumPy;
`steps_parity.py` compares them with the shipped code (target `v2_steps`).

## Command line

```bash
cmake -S tools/merge/lkr-v2 -B tools/merge/lkr-v2/build/current -DCMAKE_BUILD_TYPE=Release
cmake --build tools/merge/lkr-v2/build/current --target lkrv2_full_run -j 4
tools/merge/lkr-v2/build/current/lkrv2_full_run BURST_FOLDER out.dng --s 2
```

It uses the app's model files and defaults. `LKRV2_MODEL=lite` runs the old solver for comparison.
`--tune INDEX=VALUE` sets an entry of the app's Lab table (`../lkr-lite/src/main/cpp/lkrl_tuning.h`):

| Index | Lab name |
|---|---|
| 28, 29, 30 | noise removal brightness, colour; grain kept (x automatic) |
| 31 | fine contrast (x default) |
| 32, 33 | motion tolerance, fine pattern tolerance (x automatic) |
| 5, 6 | look: day grain, night grain |
| 14, 17, 21, 22 | local motion, per-tile alignment, Bayer pattern filter, clipped level |
| 25, 26 | tile overlap, parallel tiles |

The other entries steer LK-R Lite's solver and change nothing here.

## In the app

`app.cmake` links the solver into `liblkrpipeline.so`; `LkrMerge.configureV2` installs both scales before the first merge.
On a phone, `adb shell setprop debug.lkr.v2 0` (before the app starts) selects the old solver, and
`debug.lkr.env LKRV2_X=1` passes research switches.

## Standalone copy

`export/export_repo.py OUT_DIR` writes this solver as its own Apache-2.0 repository (README, `run.sh`, Python version, tests from
`export/repo/`), checks licences and private paths, builds it and, with `--parity BURST ...`, compares its output with this one bit for bit.
RawLens stays the source: change things here and run it again. It replaces only the exported files.

# HDR+ parity: RawLens Vulkan port vs Burst Photo (hdr-plus-swift)

Upstream: https://github.com/martin-marek/hdr-plus-swift at `69cb0572bb6712e160c448260125cb6099bdfd87`, GPL-3.0.

Since 2026-12-23 the merge is ported straight from the Swift + Metal sources (`hp_*` shaders, `hdrplus_run.cpp`),
not through rawr. Parity is measured, not argued: `tools/merge/hdrplus-oracle` builds upstream's own code headless and
`compare.py` takes the difference in raw codes (DN).

## Measured (Mac M1, KosmicKrisp, 2048x1536 crops, 8 frames, upstream's default "Linear (full bit range)")

| burst | Fast | HQ |
|---|---|---|
| dim | 112.5 dB | 100.6 dB |
| sun | 116.4 dB | 123.2 dB |
| drift (exposure drift, `brackets` on) | 86.5 dB | 86.9 dB |

On `drift` 0.01 % of pixels differ by more than 1 DN. The previous port measured 48-74 dB (about 33 dB on `drift`).
Mali-G615 against the Mac, 4080x3060 x 8: Fast 96.4 dB, HQ 97.6 dB.

"Exposure control: Off" (`exposure_control = 0`, not used by the app) is less exact: 80-122 dB on uniform bursts and
only 62-64 dB on the bracketed one.

## What is ported

Burst hot-pixel detector, colour-normalised level 0, four alignment passes in HQ, tile-border repair with the real
black levels, and the exposure-bracket path (darkest frame as reference). Brackets run only with
`HdrPlusParams.brackets` / the "Merge exposure brackets" setting, **off by default**; without it a burst of mixed
exposures merges as one exposure, which upstream would not do.

Metal truncates when it writes a half-float texture, GLSL's `packHalf2x16` rounds. The shaders truncate by bit mask;
that alone was worth 25-45 dB.

## Known differences

- Output is normalised float; upstream's final full-range gain is left to the app's own exposure.
- Samples are stored as 16-bit codes scaled to the full range, not as fp32.
- Frames with different black levels are moved to the reference's black level.
- Strip merges (low memory) find hot pixels per strip.
- Cross-correlation shift search and register FFTs instead of upstream's loops: same maths, other rounding.
- Upstream's X-Trans kernels, tone-mapped exposure modes and strength 23 (plain average) are not ported.

## Speed and memory (Mali-G615, 4080x3060 x 8, GPU time)

| | before the direct port | exact port | by measured noise (what the app runs) |
|---|---|---|---|
| Fast | 1.48 s, 479 MB | 0.47-0.61 s, 222 MB | 0.23 s, 169 MB |
| HQ | 3.20 s (one alignment pass), 601 MB | 1.9-2.3 s (four passes), 239 MB | 0.46-0.47 s, 217 MB |

The whole call takes about 0.08 s longer (first upload, copying the result out): 0.55 s HQ, 0.30 s Fast.

Phone numbers vary with heat. How it got there: frames are read from the camera buffers and uploaded through two
mapped slots that also receive the output; one companion is on the GPU at a time, as packed Bayer quads; a tile's
whole alignment step is one workgroup; 8-point FFTs run in registers; the running spectrum keeps only its Hermitian
half. `HDRPLUS_PROFILE=1` (desktop) or `debug.rawlens.hdrp_prof=1` prints the time per shader.

### What made the measured-noise merge faster (2026-12-23)

Only this path changed; the exact port above keeps its shaders and its numbers.

- HQ aligns and warps each companion once for all four half-tile shifted passes (`Merge::frequencyByNoise`). Upstream
  repeats it per pass. Each pass keeps only what the companions change (`hp_wiener`), which half floats hold.
- Companions are read straight from the mapped RAW upload by the pyramid and the warp (`hp_raw.glsl`), with hot pixels
  patched during the copy. No unpacked image: 25 MB and one pass over the frame less.
- Fast computes the soft part on a grid of half the size with plain fetches (`hp_soft`), the fine part per quad (`hp_fine`).
- Alignment (`hp_align -DQUICK`): tiles of 32 compare every other pair of rows; the finest level searches 3x3, and once
  more where the best lies on the edge.
- Measured on the phone, against what malioc suggests: shared memory is what costs on Mali. The same merge with four
  tiles of floats per workgroup took 860 ms, with one tile of halves 528 ms. Joining companions in pairs (24 lanes, so
  two warps per tile) was slower, 470 instead of 339 ms. Half-precision samplers changed nothing.
- Halves overflow at 65504. A transform adds sixteen full-range samples, so `hp_wiener` stores codes / 32 (`STORED`) and
  the warp clamps; without that one 14-bit burst of the fifty came out with dark tiles.
- `hp_wiener_s` sums over a subgroup where one holds the workgroup; other GPUs get `hp_wiener`.

### Second speed round (2026-12-25)

Profiled with the Streamline command line tool and malioc, on the same phone and burst. Alternating runs, median of the
whole call: HQ 741 -> 546 ms, Fast 355 -> 303 ms. GPU time only: HQ 646 -> 467 ms, Fast 252 -> 230 ms. Fast needs 9 MB
more. Again only the measured-noise path; the exact port gives the same bits as before.

| step | before | after | what changed |
|---|---|---|---|
| HQ merge (`hp_wiener`) | 362 ms | 226 ms | each shared-memory access moves four channels; eight lanes transform, all sixteen do the bins; the four shifted passes of a tile run next to each other |
| HQ way back (`hp_inverse`) | 76 ms | 42 ms | two passes per workgroup, 1 KB of shared memory; the tile-border step moved to `hp_output -DDELTA`, which has that pixel anyway |
| HQ warp + block sums | 83 ms | 60 ms | one pass (`hp_join`) instead of two |
| Fast warp + soft part | 104 ms | 74 ms | `hp_join -DCHANGE` leaves means of 2x2 quads, so `hp_soft` reads 9 values instead of 36 |
| alignment, both | 77 ms | 64 ms | differences in 16 bits |
| outside the GPU, both | about 100 ms | about 80 ms | the hot-pixel search runs beside the image allocations; copies use four threads |

`hp_join` follows an idea seen in PhotonCamera (`dev`): do a frame's test and its accumulation while it is being read.

What did not work, so nobody has to try again:

- Subgroup shuffles instead of shared memory: 2 to 4 times slower.
- Three companions per round: 1.1 times slower than one with a shader built for one, and 51 MB more.
- One lane per block in `hp_join`, without shared memory: 70 % slower.
- Always reading a clamped position in `hp_wiener`: malioc likes it (no spilled registers), the phone took 1.8 times as long.
- malioc's `stack_spill_bytes` was the best warning sign: hundreds of bytes made a shader several times slower.

Qualcomm GPUs get builds without 16-bit arithmetic (`_f`): their 600 and 700 series drivers got it wrong in MFSRv2.
Checked with Qualcomm's offline compiler (AOC 7.1.0) for Adreno 650, 660, 740, 750 and 840, old shaders against new.
It gives no milliseconds, only signs of trouble:

- `hp_wiener` with four channels per lane needed 33 registers there instead of 19, so a chip keeps far fewer threads
  busy. The `_f` builds therefore use `-DPAIRS`: all sixteen lanes transform two channels each. 19 registers again, and
  about 8 % fewer instructions than the old shader.
- `hp_join` was unrolled by Qualcomm's compiler: 27 registers. With `dont_unroll` 7. No change in picture or time on Mali.
- `hp_inverse_f` runs an eighth of the threads per tile and pass, at about the same length and a few registers more.
- `hp_align_quick` and `hp_align_finest`, old and new, stop the Adreno 840 compiler with an internal error. That says
  nothing certain about the real driver.

**Not run on any Adreno phone yet**, so neither the speed nor the picture there is confirmed.

Checked old against new: 32 real bursts in HQ and Fast, each also with two frames only (worst case 85 dB, one burst in
Fast; all others above 105 dB), synthetic bursts with known truth (same error to two decimals), and the exact port
(identical bits on all 32).

## Motion gate instead of strength (HQ, 2026-12-23)

After rawr (`merge_hdrplus`, commit `882e1132`): the app's HQ merge ignores the strength and weighs frames by the noise
measured in the burst. It is not Burst Photo behaviour; `noise_slope = noise_offset = 0` gives the exact port, which is
what the parity numbers above use.

- Still tiles: the Wiener noise term is 16 x the real noise power of a bin, at every ISO.
- A tile where a frame moved (block mean or energy difference beyond the noise): each frequency still merges while its
  difference stays within 2 x its noise power, so the area is denoised without ghosts.
- Different from rawr: the statistic is computed once per 4x4 block and shared by all tiles over it in all four passes
  (`hp_join`, `hp_moved`), the sub-pixel shift is a least-squares slope of the phase difference and also runs in moved
  tiles, and exposure drift counts in the noise.
- `hp_inverse` takes a little off bins at the level of the noise that is left (`SHRINK` 0.15). More gives less noise but
  costs detail in night bursts: 0.4 took the detail measure of one from 0.43 to 0.38.
- Checked on all 50 local bursts against the four-pass version: median noise 0.400 (was 0.425) HQ, 0.365 (0.385) Fast,
  no ghosts, no bias. In noisy bursts of few frames the detail measure falls (0.88 to 0.77 at worst), but it picks its
  tiles in the noisy frame and so rewards noise; against known truth the error in textured tiles went down.
- Without a noise model, and for brackets, the merge uses upstream's weights at upstream's default strength, 13.

Synthetic bursts with known truth (8 frames, moving textured and faint objects), RMS error in raw codes:

| | low noise: still / object / trail | high noise: still / object / trail |
|---|---|---|
| one frame | 4.00 / 3.11 / 4.04 | 16.17 / 12.55 / 16.20 |
| strength 3 (app default until then) | 3.04 / 2.31 / 3.19 | 16.45 / 12.58 / 16.48 |
| strength 13 | 1.49 / 1.53 / 2.22 | 7.72 / 5.71 / 7.90 |
| strength 22 | 1.75 / 2.67 / 4.63 | 5.07 / 4.98 / 6.61 |
| motion gate, four alignments | 1.46 / 1.40 / 1.78 | 5.27 / 4.82 / 5.85 |
| motion gate, one alignment (now) | 1.44 / 1.39 / 1.78 | 5.21 / 4.65 / 5.97 |

The app has no strength setting any more.

### Fast by measured noise (`hp_soft` + `hp_fine`, RawLens's own)

With a noise model Fast replaces `hp_blur_weight` + `hp_accum`. The difference companion - reference is split into a soft
part (6x6-quad blur at half the size) and the fine rest. Each part's power is compared with what noise alone gives; it joins fully
up to 2 / 1.3 times that and not at all from 4 / 3 times (soft / fine). `hp_output_fuse` divides each part by the weight
that joined, so rejected frames do not bring reference noise back. Without a noise model, for brackets and for the
parity numbers above, Fast is the exact port.

Same bursts as above, then bursts with fractional handheld shifts (RMS error in raw codes, still / object / trail):

| | HQ motion gate | Fast, strength 13 | Fast by noise |
|---|---|---|---|
| whole shifts, low noise | 1.44 / 1.39 / 1.78 | 1.54 / 1.58 / 2.20 | 1.34 / 1.34 / 1.76 |
| whole shifts, high noise | 5.21 / 4.65 / 5.97 | 7.05 / 6.00 / 7.95 | 4.85 / 4.39 / 5.53 |
| fractional, low noise | 1.46 / 1.65 / 1.83 | 1.83 / 2.00 / 2.69 | 1.43 / 1.74 / 1.95 |
| fractional, mid noise | 2.71 / 2.70 / 3.24 | 3.67 / 3.48 / 4.84 | 2.56 / 2.77 / 3.09 |
| fractional, high noise | 5.30 / 4.91 / 5.80 | 7.60 / 6.32 / 8.62 | 4.89 / 4.69 / 5.51 |

The cut-offs came from a sweep of nine settings on these five bursts, also with the noise estimate 25 % too low.
Phone vs Mac: 96 dB (Fast), 97 dB (HQ). `hdrplus_burst [--hq] --noise a,b` runs this path.

### Found by running every local burst (50, HQ and Fast, 2026-12-23)

32 real bursts (2-30 frames, day, night, mixed exposure) and 18 synthetic ones, full size, against their own reference
frame: no invalid pixels, no ghosts in the worst spots looked at, noise x0.18-0.96 of one frame. Fixed on the way, all only
with a noise model (without one the merge stays the exact port):

- Frames darker than the reference are brightened to match it, and their noise with them. They now count by reference
  noise / own noise; before, mixed-exposure bursts came out up to 5 times noisier than one frame, now x0.31-0.57.
- Dark frames: `RawSceneNoise` skipped samples below black and read far too little read noise. It keeps them for HDR+.
- Bright bursts at base ISO, where some levels show no noise at all in whole codes, get a noise model from the rest.
- Hot pixels must also stand 5 sigma out of the burst average. Upstream's ratio test took a tenth of a very dark frame
  for hot pixels and darkened it by 2-6 %; now about 1 %, the light of the real hot pixels.

## RawLens extensions

Per-frame strengths and per-block strength maps (`frame_strengths`, `strength_maps`), used without a noise model. NULL
keeps upstream's computation.

---

## History: the earlier port through rawr (2026-10-06 to 2026-12-22)

Superseded. The shaders named below (`hdrp_*`, `hdrq_*`) were removed.

Upstream: https://github.com/martin-marek/hdr-plus-swift at
`69cb0572bb6712e160c448260125cb6099bdfd87` (2024-08-24), GPL-3.0.
Intermediate: the `merge_hdrplus` port at `f41e6c2c493cb2ebfe37ca7dcb98a6e38a5d40a5`
(GPL-3.0-only), which ported Burst Photo's merge to GLSL compute.

### Claim

The RawLens HDR+ merge (`app/src/main/cpp/hdrplus/`, shaders in
`app/src/main/assets/spirv/hdrplus/`) reproduces Burst Photo's merge on the
path our app can execute — uniform-exposure Bayer bursts, "Medium" tile 32 /
search 64, strength 1..22 — with the exposure-control-off behavior upstream
selects for that path (plain pyramid, no black/WB normalization, no tone
mapping, tile-border repair skipped). Every kernel and every dispatch step
was compared line-by-line against the Swift/Metal original; gratuitous
deviations were fixed (see "Fixes applied"), and the remaining differences
are performance-motivated reformulations with identical real-number math
(see "Remaining deviations"). The intermediate port measured ~80 dB PSNR vs
the Metal original on RZSL bursts for the Fast path; our port is bit-exact
vs the intermediate port except for the documented upstream-parity patches
below.

Two deliberate scope boundaries (not bugs):

- The app only produces uniform-exposure Bayer ZSL bursts, so X-Trans
  kernels, bracketed-exposure branches, exposure-control tone mapping, the
  strength-23 temporal-average mode and the DNG/CLI tooling are not ported.
- HQ defaults to the intermediate port's align-once mode (align pass 0 only,
  continuous warp weights). The upstream-exact schedule is `frequency_align_once = 0`
  (per-pass alignment, upstream warp weights); the parity runner covers both
  modes and both clear the same bars.

Assumption used throughout: a Metal `texture.read` outside the texture
returns zero. Burst Photo relies on safe out-of-bounds reads (its
`correct_upsampling_error` multiplies them by zero), and the intermediate
port's stable ~80 dB measurement implies deterministic zeros rather than
undefined values.

### Method

1. Read all 6161 lines of the Swift/Metal merge (`burstphoto/align`,
   `burstphoto/merge`, `burstphoto/texture`, `burstphoto/exposure`,
   `denoise.swift` driver).
2. Verified the 28 vendored `.comp` shaders + `RawMergeHdrPlusGpu.h` were
   byte-identical to the intermediate port (pre-patch md5s in UPSTREAM.md),
   then compared each shader's math, loop bounds, index expressions and
   accumulation order against its Metal kernel, and each push constant /
   binding / group count / barrier in `hdrplus_run.cpp` against the
   intermediate port's `HdrPlusRecorder.cpp` and
   `AndroidBurstCoordinator.cpp` drive loops (which were themselves checked
   against the Swift dispatch sequence).
3. Fixed every deviation that costs nothing (wrong values, wrong order, wrong
   edge rule), rebuilt the SPIR-V with the documented recipe, and re-ran the
   parity runner plus the repo gates.

### Kernel verdicts (Fast / spatial path)

| Shader | Metal original | Verdict |
|---|---|---|
| `hdrp_prepare` | `prepare_texture_bayer` | MATCH (uniform black; rebase onto ref black is a no-op for equal blacks; empty hot-pixel list is a no-op; sensor-list concealment replaces the burst detector by intermediate design) |
| `hdrp_hot_pixel` | `find_hotpixels_*` + conceal | DOCUMENTED SUBSET (sensor list + median-of-4; see deviations) |
| `hdrp_avg_pool` | `avg_pool` scale 2, black 0 | MATCH (incl. fp16-quantize emulation and `/4` vs `*0.25`, both exact) |
| `hdrp_blur` | `blur_mosaic_texture` k2/k16 | MATCH (binomial tables, truncation, border renormalization, fp16 rule) |
| `hdrp_upsample_align` | `upsample_nearest_int` | FIXED then MATCH (was clamp, now zero past the edge like Metal) |
| `hdrp_correct_upsampling` | `correct_upsampling_error` uniform | MATCH except parallel summation order; out-of-frame cost +inf replicated from upstream's half overflow |
| `hdrp_tile_diff` | `compute_tile_differences25` | MATCH except half-vs-float staging and summation order (see deviations); displacement layout, OOB loss `-131008`, L1/L2 rule exact |
| `hdrp_best_tile` | `find_best_tile_alignment` | MATCH (first-minimum scan, `downscale*prev + disp`) |
| `hdrp_warp` | `warp_texture_bayer` | MATCH (grid math, `+0.1` index rule, weights, accumulation order; OOB reads zero) |
| `hdrp_color_diff` | `color_difference` | MATCH (loop order, offsets) |
| `hdrp_column_sum` + `hdrp_mean` | `texture_mean` (single value) | FIXED then MATCH (phase-grouped order, exact) |
| `hdrp_merge_weight` | `compute_merge_weight` | MATCH (incl. robustness-0 bypass) |
| `hdrp_accumulate` | upsample bilinear + `add_texture_weighted` + `add_texture` | FIXED then MATCH (zero past the edge, divide by N, frame-order accumulation over a cleared accumulator) |
| `hdrp_finalize` | `convert_float_to_uint16` role | DOCUMENTED: normalized-float CFA output + app DNG writer instead of upstream's raw-units DNG projection (affine map, tested separately); unused RGBA16F twin removed, CFA expression unchanged |

### Kernel verdicts (HQ / frequency path)

| Shader | Metal original | Verdict |
|---|---|---|
| `hdrq_to_rgba` | `convert_to_rgba` | MATCH in per-pass mode (align-once adds a pass-0 offset by intermediate design) |
| `hdrq_warp_rgba` | warp + `convert_to_rgba` fused | MATCH in per-pass mode (`continuous=0`); `continuous=1` is the align-once variant |
| `hdrq_rms` | `calculate_rms_rgba` | MATCH (loop order, `0.25*sqrt/8`) |
| `hdrq_mismatch` | `calculate_abs_diff_rgba` + `calculate_mismatch_rgba` | MATCH except tree-reduction order; the `width-1` end quirk replicated |
| `hdrq_region_mean` | `texture_mean` on the shift-cropped mismatch | FIXED then MATCH (exact association) |
| `hdrq_mismatch_norm` | `normalize_mismatch` + `add_texture` | FIXED then MATCH (divide by N) |
| `hdrq_shift_table` | shift-coefficient preamble of `merge_frequency_domain` | MATCH (same expression, precomputed) |
| `hdrq_merge` | `merge_frequency_domain` uniform | MATCH given the same best shift; shift search is a cross-correlation argmax (same argmin in real arithmetic, see deviations); Wiener weight, magnitude/motion norms, merge update exact |
| `hdrq_deconvolute` | `deconvolute_frequency_domain` tile 8 | MATCH (gain table, weight, update) |
| `hdrq_forward_dft` | `forward_dft` | MATCH (the intermediate port takes the DFT reference where upstream dispatches its hand FFT — same transform up to rounding; twiddle association fixed) |
| `hdrq_backward_dft` | `backward_dft` | MATCH (same FFT-vs-DFT note; `/N/64` normalization exact) |
| `hdrq_border` | `reduce_artifacts_tile_border` | FIXED by removal: upstream-off skips it (black `-1`); it is vendored but undispatched |
| `hdrq_accumulate` | `convert_to_bayer` + crop + `add_texture` | MATCH (phase unpack, offsets, pass order, `/1` exact) |

### Host sequence verdicts

- Pyramid/padding geometry (`RawMergeHdrPlusGpu.h`): MATCH — level counts,
  tile sizes, search radii, symmetric even padding, frequency pads/crops/
  tile grid, 4-pass shift pattern, mismatch-crop region.
- `robustness` / `frequencyNorms`: MATCH — same formulas (uniform-exposure
  reduction of the exposure corrections: corr1 = corr2 = 1).
- Dispatch values, bindings, group counts, barriers, pass/companion/level
  order, align-slot copy, mismatch clear: MATCH vs the intermediate recorder,
  which matches the Swift sequence step-for-step (verified: prepare → pyramid →
  align levels coarse-to-fine → warp → merge → accumulate → finalize;
  frequency: rgba → rms → forward → per-companion warp/mismatch/mean/norm/
  merge → deconvolve → backward → accumulate ×4 → finalize).
- Driver mapping: reference = middle frame, strength 13, tile 32, search 64:
  MATCH. Strength 23 (plain average) is intentionally not exposed.

### Fixes applied (this audit)

Deviations from Burst Photo that cost nothing to fix were fixed; each
breaks intermediate byte-identity for that file on purpose (pre-patch md5s,
equal to `f41e6c2`, are listed in `spirv/hdrplus/UPSTREAM.md`):

1. HQ tile-border pass skipped (`hdrplus_run.cpp` `recordPassFinish`):
   upstream `reduce_artifacts_tile_border` returns early for unknown black
   (`-1`), i.e. always on the exposure-off path. Running it with a
   synthetic `-2` floor blended every tile border away from upstream.
   The effect is mild in practice (both blend terms carry the raised-cosine
   window, so it is ~identity where the merge already matches the ref),
   but skipping is the upstream-exact behavior.
2. `hdrp_upsample_align`: out-of-range source indices yield zero instead of
   the clamped edge tile (Metal OOB reads are zero; upstream hits this at
   the last row/column of levels below the tile-8 floor).
3. `hdrp_accumulate`: weight samples past the cell grid read zero instead of
   clamping (Metal OOB rule at the last output row/column).
4. Frame-count division: `hdrp_accumulate` and `hdrq_mismatch_norm` divide
   by N like `add_texture` instead of multiplying by a reciprocal.
5. Reference accumulated in frame order over a cleared `hdrp_accum`
   (`run_spatial`), matching upstream's zero-filled final texture and
   frame loop (same association).
6. Noise/mismatch means use upstream's exact phase-grouped association
   (`hdrp_column_sum` now emits even/odd column sums, `hdrp_mean` and
   `hdrq_region_mean` group by 2x2 phase and add phases in order).
7. DFT twiddle arguments associate left-to-right (`angle*dm*dx`) as in the
   Metal kernels.

### Remaining deviations (accepted, quantified)

- Half-vs-float alignment costs: upstream stages comparison samples in
  fp16 (`0.5×` in half); we compute in float from fp16-quantized inputs.
  ~2^-11 relative cost noise; can flip integer vectors on near-ties.
- Parallel summation orders in tile costs, upsampling correction and the
  mismatch window (serial upstream). Rounding-level; can flip near-ties.
- FFT-vs-DFT: upstream dispatches its hand-rolled FFT for 8x8 tiles; the
  intermediate port takes the DFT reference — both approximate.
  Rounding-level (~1e-7).
- Shift-search reformulation: cross-correlation argmax instead of
  least-squares argmin — the same argmin in real arithmetic (rotation
  preserves magnitude), possibly different float rounding on near-ties.
- Transcendentals (`cos`/`sin`/`pow`) and host `pow` may differ ~1ulp
  between Metal and Vulkan/libm drivers. Inherent to any port.
- `sqrt` is correctly rounded (identical); fp16 quantization matches
  (round-to-nearest-even both sides); int/float conversions exact.
- Hot pixels: sensor list + median-of-4 concealment instead of the
  burst-average detector (intermediate design; empty list = no-op; Camera2
  wiring pending). Black rebase onto the reference is a no-op for equal
  blacks.
- Align-once HQ (default) vs per-pass HQ (upstream-exact): documented mode,
  both covered by the parity runner.
- Output convention: normalized float CFA + app 16-bit DNG writer vs
  upstream raw-units projection (affine map; writer covered by unit tests).

### Evidence

- `tools/merge/hdrplus-parity` (shipped host + recorder on desktop Vulkan,
  Apple M1, 2026-10-06): ALL CHECKS PASSED — Fast identity 159.7 dB,
  denoise +5.8 dB, shift 159.8 dB; HQ identity 56.0 dB, denoise +5.3 dB,
  shift 55.6 dB; HQ-perpass identity 56.0 dB, shift 55.6 dB;
  bit-identical determinism on both paths.
- `:app:buildCMakeDebug` green: `libhdrplus.so` for all 4 ABIs with the
  patched host.
- Unit gate `:app:testDebugUnitTest`: NOT re-run — blocked by a pre-existing
  compile error in a peer session's untracked file
  (`EncodedVideoRecorder.kt:1293`, `riparms` typo, not part of this change).
  Last green before this audit: HdrPlusSettings 6/6, HdrPlusDngWriter 2/2,
  DngExif 8/8, full suite 1129/1130 (1 pre-existing HdrTileDeghost failure).
  No Kotlin file was touched by this audit, so those results still stand.

### RawLens host extensions (not upstream deviations)

- Per-frame strengths (`HdrPlusParams.frame_strengths`, step 4): the
  merge-weight push constants were already dispatched per companion
  (`WeightPc.robustness` / `FreqMergePc` norms), so the host can push a
  different strength per frame with zero shader changes. NULL (default)
  keeps the exact upstream dispatches; a uniform array records
  bit-identical command buffers (verified: byte-identical DNGs vs NULL
  on both paths). Non-uniform arrays are an intentional auto-mode
  behavior (clean frames merge hard, shaky ones faintly), out of scope
  for the 1:1 parity claim above by design.
- Per-block strength maps (`HdrPlusParams.strength_maps`, step-4 maps,
  both paths — the deliberate shader stages): `hdrp_merge_weight`
  carries marked extension patch #9 (robustness-map binding + mapOffset
  push) and `hdrq_merge` patch #10 (Wiener-triple binding + offset /
  origin / dims push; see UPSTREAM.md). A negative offset keeps the
  upstream computation — verified <=1 DN @16-bit rescheduling dust vs
  the pre-patch Fast shader on a 30-frame burst crop (mean 0.0000;
  optimizer reassociation around the added branch, not a semantic
  change) and bit-identical on HQ. Uniform maps are byte-identical to
  the no-map path on both paths. Non-uniform maps are the intended auto
  behavior (still regions merge hard, moving ones faintly, inside one
  frame); the earlier "no shader stage" note stands for the temporal
  (per-frame) half, superseded here for the spatial half the host
  provably cannot express.

### RawLens mobile variants (2026-11-26, bit-exact)

Mobile-GPU rewrites that produce the **same float bits** as the ported
shaders (md5 of the Fast and HQ float outputs identical to the pre-change
build on the 12.5 MP 8-frame test burst, Mali-G615). The originals stay in
the asset folder and are still used wherever a variant's preconditions fail.
Every variant keeps each sum's order and every per-element expression; it
changes only where data comes from (sampled images / texture unit, shared
staging) and how threads split the work.

| variant | replaces | when | why |
|---|---|---|---|
| `hdrp_blur16` | `hdrp_blur` k16 stride 2 | even region | textureGather Bayer quads, shared x→y |
| `hdrp_correct_upsampling2` | `hdrp_correct_upsampling` | tile ≤32, 64 % tile = 0 | texelFetch, lane-split partials in k order |
| `hdrp_tile_diff2` | `hdrp_tile_diff` | same | texelFetch row windows |
| `hdrq_merge2` | `hdrq_merge` | always | sampled spectra; shift table as RGBA32F texture (`hdrq_shift_tex`) |
| `hdrq_warp_rgba2` | `hdrq_warp_rgba` | aligning pass | gathers, per-pixel fallback on odd cells |
| `hdrq_warp_rgba_raw` | prepare + `hdrq_warp_rgba` | non-aligning HQ pass, no hot pixels, even crop/tile | reads R16 raw and applies the prepare mapping inline (removes 21 re-prepares) |
| `hdrq_region_mean2` | `hdrq_region_mean` | always (falls back inside if a column > 2048 px) | other lanes stage chunks in shared memory; lane 0 sums in upstream order |
| `hdrq_forward_dft2`, `hdrq_mismatch2` | originals | always | sampled inputs |

Host: companion frames stream double-buffered (two slots + two staging
buffers, ≤64 MB frames) so the CPU copy overlaps GPU work; submit
boundaries only change scheduling, not results.

Mali-G615 (Redmi), 4080×3060, 8 frames, GPU time: Fast 3.15 s → ~1.25 s,
HQ 6.1 s → ~3.7–3.9 s; native heap unchanged (~259 MB). Analysis reports:
`build/shader-analysis/hdrp-before`, `hdrp-after` (A750, A740, G615,
G720: 112/112 and 148/148 compile, no A740 compiler assertions).

# MFSRv2 M0.2: current-MFSR black-box baseline

## Setup

- **Device:** Redmi 25080RABDG "lapis" (MT6878, Mali-G615, 7.6 GB RAM, HyperOS 3.0.305, Android 16).
  Battery 80 %, temperature 26.5 → 30.6 °C over the session.
- **Build:** `-PmfsrBench -PfreezeVersion`, app 2.4.69, main tree at `b7dae4dd` + the uncommitted working tree
  as of 2026-12-16 07:35. Default MFSR settings: GPU aligner, KernelNet on, Halide off.
- **Harness:** `MergeMemoryDeviceTest#mergeFootprint`, run by `run_baseline.sh`. Black box: the MFSR code was not
  read; only the harness arguments and its log lines were used.
- **Input:** `IMG_20261112_100411_418_BURST.craw`, 16 frames, 4080×3060 (12.5 MP).
- **Method:** 60 s cool-down between configurations. Run 1 of each configuration includes pipeline creation.
- **Memory columns:** "PSS +" is the peak process PSS above the pre-merge level; "gfx" is the peak graphics memory.

## Production path (async), wall time per merge

| Config | run 1 (cold) | run 2 | run 3 | PSS + (peak) | gfx peak | output |
|---|---|---|---|---|---|---|
| 1× N=8 | 8.24 s | 8.36 s | 8.04 s | 1.13 GB | 0.90 GB | 4080×3060 |
| 2× N=8 | 13.52 s | 14.23 s | 13.23 s | 1.77 GB | 1.47 GB | 8160×6120 |
| 1× N=16 | 14.27 s | 12.60 s | 12.31 s | 1.12 GB | 0.87 GB | 4080×3060 |
| 2× N=16 | 24.65 s | 23.02 s | 21.30 s | 1.77 GB | 1.47 GB | 8160×6120 |

- **Sustained (6 back-to-back 2× N=16 merges, 2 min 4 s):** 21.5, 20.8, 20.3, 20.1, 20.5, 19.6 s.
  No thermal slowdown: later runs were *faster* (warm caches/clocks). PSS was stable at +1.68–1.74 GB.
- **Determinism:** the output hash is identical across runs and across the profiled/sync mode
  (1× N=8 `786d75b0…`, 2× N=8 `cf8474e5…`).
- **Per-frame cost:** 1× ≈ (12.3 − 8.1)/8 ≈ **0.53 s per extra frame**, or **42 ms/MP/frame**. 2× ≈ 1.0 s/frame.
  The fixed part is about 3.9 s at 1×.
- **Paper anchor (§16 P7, Adreno 630, 2019):** 7.8 ms/MP/frame + 15.4 ms fixed. The current MFSR on G615 costs about
  5× the paper per frame and about 250× its fixed part. The paper's number excludes the finishing stages
  (KernelNet, greenFit, CA, Rexturation), so this is context, not a like-for-like comparison.

## Per-stage (profiled sync mode: serialised GPU passes)

The sync totals are 10.2 s (1× N=8) and 14.7 s (2× N=8). The CPU stages overlap the GPU in the production path,
and the `kn_*` lines appear to be sub-passes of `kernelNet`, so the groups do not add up to the wall time.
Full tables: `g615-lapis-2026-12-16.p{1,2}x8.stages.txt`.

| Group (stages) | 1× N=8 | 2× N=8 |
|---|---|---|
| Alignment (flow_cand, ica, align_l1/l2(+tie), pyr*, grey_fir, hess, flow_up) | 3.46 s | 4.07 s |
| Merge (merge_app, divide, rexture_fit, colour_diff, raw_image, blend_floor) | 2.15 s | 4.66 s |
| Robustness (rob_*, unblocker, zip_gate, fallback, motion_field, noise_acc, ref_stats/hf) | 1.85 s | 2.11 s |
| KernelNet (total) | 1.49 s | 1.48 s |
| Finish (greenFit/Solve, lateral CA, caWarp, finish, download) | 0.75 s | 0.62 s |
| CPU (decode, pack, sharpness, pedestal, waitDecode) | 1.97 s | 1.45 s |

Largest single passes:
- 1×: merge_app 1.41 s, decode 0.95, kernelNet 0.91, flow_cand 0.71, pack 0.56, rob_test 0.50, ica 0.44,
  rexture_fit 0.37.
- 2×: merge_app 4.18 s, kernelNet 1.56, decode 0.87, flow_cand 0.79.

## What this re-bases (plan §11 provisional targets)

- **"≤ current-MFSR wall time at equal quality on Mali-G615":** the numbers to beat are 8.0 s (1×8), 13.2 s (2×8),
  12.3 s (1×16) and 21.3 s (2×16), at peak PSS +1.13 GB (1×) and +1.77 GB (2×).
- **Paper-class stretch:** analytic MFSRv2 core (alignment + kernel + robustness + gather + divide) at ≤ 50 ms/MP/frame
  on G615 would already match the current per-frame cost. The fixed part (~3.9 s now) is where the paper's design
  (no finishing stages in the core) should win most.
- On this burst the current MFSR logged `noise: source=estimated (model untrained)`. That is a property of the current
  pipeline; MFSRv2 follows §8 independently.

## Not covered

- **Adreno-730-class phone:** not connected, so this baseline is still open for the second device class.
- **Mac host CLI reference:** optional, not run.
- **Energy:** not measured (no power-rail access). The sustained runs give only a thermal-throttling check.

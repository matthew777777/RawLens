# PhotonCamera fork study (MFSRv2 M0.5, formerly S5 + the S3 asset audit)

- Source: the eszdman PhotonCamera fork, pinned at `b7298e0` (2026-12-12, "Bump version"),
  read from a local worktree outside this repo. Licence GPL-3.0 (LICENSE file at the pin).
- Rule (plan §1): **notes only, no code copied.** Model `.param` files were read as data
  (graph shapes); weights were not extracted or run.
- Date: 2026-12-16. Files read: `esd4d/README.md`, `nodes/{KernelMap,KernelMapNcnn,EstimateNoise,Alignment}.cpp`,
  `MergeQueue.hpp`, `shaders/esd4d/combine_pooled.comp`, `include/gather_cfa.glsl`,
  `halide/align_pipeline.h` (header comment), `framework/kompute/PipelineCache.hpp`,
  `noise/ImageNoise.hpp` (comments), the model `.param` files, and the `b7298e0..7fd91a8` log and diffstat.

Verdicts: **adopt** (take the idea as-is into our own spec), **adapt** (take it, changed to fit
our contracts), **reject** (do not use, with the reason). Every adopt/adapt item still goes
through Python draft → native → §11/MF gates.

## 1. What ESD4D is, in one paragraph

It is not a Wroński gather. Each alternate frame is **warped onto the reference quad lattice**
(`warp` + `gather_cfa`), then **temporally combined at 1×** into a running mean
(`combine_pooled`, `mix(base, frame, accept/updated)`) with a per-quad accepted-count support map.
KernelNet supplies an ellipse (σ1, σ2, ρ) per half-res pixel. That ellipse is used **only to pool
residual statistics** for the accept test, not as a reconstruction kernel at an s× output grid.
The output is a sensor-sized normalised FP16 Bayer plane, and the kernel map and noise go downstream to
post. So the warp+combine core falls under §10.5 (excluded), as the plan already says. What carries over
is the statistics, contracts and engineering patterns below.

## 2. Model asset contracts (S3 audit, read as data)

| Asset | Graph (from `.param`) | Inputs → outputs | Conditioning | Verdict |
|---|---|---|---|---|
| `kernelnet_v3_params` (57,648 B ≈ 28.8 k fp16 weights) | concat(in0,in1) → conv3 16 s2 → conv3 24 s2 → 2 residual blocks (24) → 1×1 64 → PixelShuffle ×2; skip branch conv3 16 on the s2 features; add → ReLU → 1×1 3 → sigmoids | in0 = half-res √-quad luma guide, in1 = constant σ plane → (σ1, σ2) = 2·sigmoid ∈ (0,2), ρ = 2·sigmoid−1 ∈ (−1,1) at ½ of the guide (¼ raw) | **noise σ only** (one scalar broadcast). No scale, no frame count, no coverage/n_eff, no robustness features | **Reject reuse** of the weights or init. The contract misses every §7 conditioning input, and it is free-form (σ1,σ2,ρ) regression, not basis-primary. **Adopt** the output parameterisation as the §7 free-form *comparison* experiment (bounded sigmoids avoid the angle-wrap problem). It runs CPU ncnn fp16 with padded 32-aligned tiles, plus a warm-up inference at camera open: **adopt** the warm-up pattern (§9). |
| GPU KernelMap path (`KernelMap.cpp`) | 6 conv layers 2→16 (s2), 4× 16→16, 16→3 1×1; FP16 weights tag `0x01306b47`, weights interleaved per vec4 for the shader | same in/out | same | Loads `kernelnet_aniso_v2_2_params.ncnn.bin`, which **is not shipped** at the pin (the assets have only v3), so it looks like a dormant path. **Adopt** the layout trick (interleave four output channels per tap so one aligned vec4 load feeds four MACs): relevant to the Mali LS-bound finding on our `rep_conv_fp16` (weights loaded per tap). |
| `kernel_mixture_v3.bin` (32,144 B) | consumed by `postpipeline/tools/compile_kernel_mixture.py` | post-processing | — | Out of merge scope; **reject** for MFSRv2. |
| `refineNet` (1,944 B, ~470 params) | 1×1 conv 16→16 (leaky 0.125) → depthwise 3×3 16 (leaky) → residual add → 1×1 → 3 | 16-channel features on the raw/2 guide → 3 outputs (flow correction + one more channel, likely confidence) | input features not documented in the files read | **Adapt** as the architecture *class* for the §6 optional refine node (train our own; output clamped to seed ±0.25 px). The input feature definition is unknown and was not reverse-engineered. |
| `noise_estimator_image` (23,948 B) | features(57) − centre / scale → FC 64 → FC 32 → FC 2 (log shot, log read); separate quality head FC 7→1 logit; 3-value config | 57 image features sampled on four sparse grids of the reference √-guide → (shot, read, confidence) | image-only | **Adapt the interface, not the model**: §8 source (1) stays the learned RawLens model. Take from it the return shape `{a, b, confidence, eligibleForMemory}` and the per-camera **noise memory** (commit only at confidence ≥ 0.80, reuse the stored estimate below that). That fits "learned first, burst-fit fallback, blend by evidence". |
| `flownet_flat` (43 MB) | — | dense flow, CPU ncnn | — | **Reject** (§6: FlowNet-class not in v2 scope; 43 MB). |

**Licence:** the assets are inside a GPL-3.0 repository, and no separate model licence was found. Moot
for the weights (rejected); recorded for completeness.

## 3. Noise path

- `EstimateNoise`: predicts (shot, read) from the guide. If the prediction is not usable it falls back to
  `opt.sensorNoise`, which Java fills through `NoiseModeler` from **`CaptureResult.SENSOR_NOISE_PROFILE`**
  (`Parameters.java`, `PreviewParameters.java`). The stored per-camera calibration overrides both when present.
- **Reject the fallback**: it is exactly the source §8 forbids. Our fallback is the burst fit (flat
  patches + frame-pair differences), never the Camera2/DNG profile.
- **Adopt:** the noise is resolved **once per burst before** the kernel map and robustness consume it, and
  the same values feed both (one source of truth). This matches our §8 interface, where σ planes feed the
  robustness term, the MC LUT and KernelNet.
- Variance used in the combine: `(μ·s + o)·(1 + 1/n_accepted)`. That is the residual variance between a frame and
  a running mean of n frames. **Adopt** the (1+1/n) term into the B6 prototype; IPOL's d_t/σ_t MC LUT handles
  the pair-statistics equivalent for the analytic path.

## 4. `gather_cfa` (warp onto the reference lattice)

- Per quad lane: a Gaussian-weighted 5×5 same-phase gather at the fractional source position. Greens pool both
  green phases. σ is set by a local CFA-detail score: a smoothstep of same-phase contrast² in noise units on the
  running accumulator, 1→4. Green σ goes 0.95→0.34, R/B 1.2→0.55. Mass is normalised by the expected same-colour
  density (π σ² for G, π/2 σ² for R/B) and stored as **coverage**. An optional gyro homography is applied per sample.
- **Reject** as the reconstruction (it is a warp-then-combine resample, §10.5).
- **Adapt for B6 only:** the expected-mass normalisation is a clean definition of per-site coverage / n_eff, which
  §7 wants as a KernelNet conditioning plane. In our gather the equivalent is Σw per channel against the
  expected Σw for a fully covered site; that drops out of the accumulators for free.
- **Adopt** the gyro contract as the A6 seed interface: a per-frame homography, column-major, in raw-pixel
  coordinates.

## 5. `combine_pooled` (robust combine), maps to B6

Statistics, per quad, kernel-weighted over an **11×11-quad** window (±5) using the KernelNet ellipse
`w = exp(−q)`, `q` = the inverse-covariance quadratic form from (σ1,σ2,ρ):

- residual `r = aligned − base`, three z-scores against the noise model:
  `t_abs = (mean|r| − √(2/π)σ) / (√(1−2/π)·σ·invEff)`,
  `t_signed = (|mean r| − √(2/π)σ·invEff) / (…)`,
  `t_energy = (mean r² − σ²) / (√2·σ²·invEff)`,
  with `invEff = √Σw² / Σw` (effective sample count), so the same test is calibrated at any kernel size.
- `t = max(0, t_abs, t_signed, t_energy)`; `accept = c/(t²+c)`, `c = 2.5²` (rational, never exactly 0).
- Overexposure: accept = 0 if the frame > 0.8·exposure (bracketed shorts only).
- The fast interior path replaces the ellipse with an **area-preserving isotropic separable** Gaussian
  (`k = 1/(σ1σ2√(1−ρ²))`) over a shared-memory tile with a 5-quad halo. The exact ellipse is used only on borders.
- CFA-coverage mode: per-lane rescue/reject using 3×3 min/max envelopes of ref and alt.

Verdicts:
- **Adopt into the B6 Python prototype:** the three-statistic t-test with effective-count normalisation, as an
  alternative R̂ ∈ (0,1] behind the same R̂ buffer contract. It is calibrated directly by our noise model,
  which suits "no hardcoded thresholds" (the only constant is the gate sensitivity c, a test level in σ units,
  not a scene threshold). A/B against IPOL `clamp(s·exp(−d²/σ²)−t)` on the corruption tests (paper §6.2).
- **Reject:** the running-mean accumulation (`mix(base, frame, accept/updated)`). That is a 1× temporal mean; our
  accumulators are gather num/den.
- **Record for §5 / the tile matrix:** the 11×11 pooling window spans tiles by construction. That is the same
  anti-seam mechanism the plan attributes to Wroński's robustness + erosion (H4).
- **Record for §9 perf:** the shared-memory guide tile (4 floats per quad: mean base, mean r, mean |r|, mean r²)
  turns 121 image loads × 2 into one cooperative load. This is a candidate pattern for our robustness local-stats
  pass on LS-bound Mali.

## 6. Halide matcher, maps to §6

From the `align_pipeline.h` header and `Alignment.cpp`:

- Grey = 2×2 quad average. The default is u8 **√-encoded** (variance-stabilising: quantisation step ∝ shot σ).
  The "precise" recipe uses fp16/Q3 u16 with a [1 4 6 4 1]/16 pyramid.
- 5 levels. The coarsest level is an exhaustive saturating-L1 search; finer levels search 3×3 around the ×2 upsampled
  vector, with an optional wider recovery search; the precise mode adds half-texel coarse candidates.
- **Overlapping tiles:** 16 texels every 8 (50 %), so the merge can blend a 2×2 tile neighbourhood.
- Finest-level subpixel is a "bounded coupled squared-error fit" (not ICA). A 3×3 vector **median field** is applied
  after matching. Noise (s, o) and an optional coarse global seed are inputs.
- AOT Halide kernels run on an async worker, so alignment starts **before** KernelNet runs.

Verdicts:
- **Adapt √-encoding** as a fourth grey variant in ledger D6, next to the GAT. √ is the cheap GAT approximation;
  the M1.4 EPE harness decides.
- **Overlap vs IPOL's non-overlapping tiles:** this is a §5 tile-matrix axis. Add *H6 tile overlap
  {none (IPOL), 50 %}* to the matrix. Our owner prior stays tile-constant, non-interpolated flow; overlap only if it wins.
- **Median field:** a §5 RegularizeFlow candidate. Add *H7 3×3 vector median {off, on}*.
- **Subpixel:** the paper rejected quadratic peak fits. PC's bounded squared-error fit goes into B8 next to ICA /
  inverse-compositional / Shimizu–Okutomi, judged by EPE + pixel-locking histogram.
- **Adopt** the async-worker overlap (alignment ‖ kernel map) for M2.4, with our own generator (PC pattern only).

## 7. Engineering patterns, maps to §9

- **MergeQueue:** two upload slots. The CPU packs frame n+1 while the GPU warps and combines frame n; reusing a slot
  waits on its fence; one command sequence per alternate; the final read-back drains the queue. Staging buffers go
  to images, never bound as storage. **Adopt** the double-buffered upload for our M2 graph (paper Table 3: per-frame
  cost dominates, so CPU/GPU overlap is the main fixed-latency lever).
- **Pipeline cache:** `--prepare-pipelines` warm-up compares each module's binary *and pipeline layout*. It creates
  only missing or changed pipelines without dispatch and saves atomically. Driver/GPU/ABI change → fresh cache;
  corrupt → rebuild. Our parked `vk_context` keys by vendor/device/driver/UUID with an atomic save but has **no
  per-module hash/layout key**. **Adopt:** add module-hash + layout keys at M2.1.
- **spirv-opt finding:** a general `-O` changed FP16 results (AMaZE, steered filter) on Adreno 740, and the tone pass
  drifted on RADV. They optimise opt-in only, with a byte-compare replay of optimised vs unoptimised output.
  **Adopt** into §9: every optimisation pass gets an output parity check on device, not only a SPIR-V validation.
- **Workgroup shape per device ID:** 64×1 for KernelNet on Adreno 740 and RX 9070 XT, 8×8 elsewhere. **Adopt** a
  per-device workgroup table, filled from our own malioc/AOC + timing data.
- **Replay manifest** (width, height, CFA, white, 4 blacks, noise, matcher; then frame lines with exposure + ISO):
  **adapt** as the M1/M2 fixture-replay format. Our noise columns come from our model; there is no DNG profile field.
- **Tunables via Clang-discovered annotated fields:** **reject** (heavy build machinery). Our CLI flags in
  `mfsrv2.py` (M1.8) define the tunable set, and native mirrors them.
- **Combine layout needs 8 storage-image descriptors + 2D images that fit the frame:** note as a device-capability
  gate (same class of limit as our Adreno 128/192 MiB SSBO range issues).

## 8. `b7298e0..7fd91a8` (15 commits, fork tip 2026-12-14): disposition

The merge-relevant diffstat is 33 files, +2,327/−422:

- `fb01b5b` **Rapid and Phased burst merging**: new `rapid*.comp` (16×8 WG, radius-6 halo, shared-mem proxies with
  an atomic "needed rows" mask), `phased_{detail,guard,select}.comp`, `reconstruct_cfa.glsl`. `MergeType` aliases
  map `tangent→rapid` and `hybrid→phased`.
  **Disposition:** stay pinned at `b7298e0` for M0–M2. Rapid/Phased are new merge *variants* of the same
  warp-then-combine core (§10.5). Re-study only if B6 wins and we want their perf patterns (M2.6+).
  The halo-on-demand shared-memory trick is noted for §9.
- `0eed842` hot-pixel verification across exposures + persistent sensor-specific repair maps. **Reject** for MFSRv2:
  RawLens already has its own hot-pixel map (§13 inventory).
- `14d06df` shared kernel precision across pooled merge paths (combine_pooled −72 lines). Only refines §5 above;
  no change to the verdicts.
- `7e56d77` reproducible ncnn library for IzzyOnDroid. Not relevant.
- Others: version bumps, docs, Android logging patch for Kompute (Kompute is rejected for MFSRv2 anyway).

## 9. Additions this study makes to the plan

1. §5 tile matrix gains **H6 tile overlap** and **H7 3×3 vector-median field**.
2. Ledger D6 gains the **√-encoded quad grey** variant.
3. B6 scope gets a concrete definition: three-statistic, effective-count t-test → rational R̂, with the (1+1/n)
   variance term, behind the R̂ contract; A/B on the §6.2 corruption tests + gate set.
4. The §7 free-form comparison gets a concrete parameterisation: bounded sigmoids for (σ1, σ2, ρ).
5. The §8 noise interface gains the `confidence` + `eligibleForMemory` fields and a per-camera noise memory
   (commit threshold from evidence, not copied as 0.80 without our own calibration).
6. §9: module-hash/layout cache keys, the device parity check for spirv-opt, a per-device workgroup table, and
   double-buffered upload.

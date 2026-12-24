# Current repository state

This overview describes the source on `main` reviewed against the code on 2026-12-11
(version 2.4.69 in progress). The generated app version belongs in `app/version.properties`, release metadata
and tags. It is intentionally not repeated in the README.

## App behavior

- Camera2 RAW capture from Android 10 (minSdk 29). The mode wheel offers AUTO,
  PROGRAM, shutter priority (S), ZSL and MANUAL (`CaptureExposureMode`); the
  Photo / Video / Night switcher adds **Night**, which meters with its own
  profile and splits stills on a Night Sight style schedule (`NightExposure`).
- Exposure brightness comes from a small learned model (`SceneExposureModel`);
  `AwbNet` replaces the white-balance fallback when a lens reports no AWB, and an
  auto white balance taste (warmth, tint, keep warm light) applies on top.
- Photo output: DNG, JPEG, JPEG XL and Ultra HDR. Tone mappers are Sigmoid
  (default), AgX (Base / Punchy), ACES 2.0 and OpenDRT (`PhotoToneMapper`);
  still demosaic is AMaZE (default) or RCD. B&W offers Off, Clean and Detail.
  Crop mode frames a lens as 28–75 mm (`OutputCrop`); JPEG / JXL are cropped,
  DNGs keep the full sensor with DefaultCrop. Frames and info cards are optional.
- **MFSR** (SABRE 2.0, `MfsrMerge`) uses learned KernelNet merge kernels by
  default, with zipper correction, Rexturation and green fit at 1×, optional green fit at
  2×, S.3 rejection and a learned noise model; buffers are half precision and
  optional stages are dropped when memory is low. AlignNet is built in but off.
- **LK-R** (`LkrMerge`, `tools/merge/lkr-v2` on the front end of `tools/merge/lkr-lite`)
  runs on Vulkan from a learned demosaic start image (no NPU), with highlight rebuild,
  Quad / 4×4 original-sample merges, optional exposure bracketing (HDR, Off by
  default) and full-size 50 MP merges that queue to storage and run in the
  background. HDR+ remains a separate option; it weighs frames by the noise measured in the burst.
- The default ZSL buffer is 16 frames (`MainActivity.DEFAULT_RAW_ZSL_FRAME_COUNT`).
- Settings is a page list (`SettingsDialog`): Photo, Video, Exposure, Multi-frame,
  Noise & detail, Burst & ZSL, Lenses, General, Advanced and About. RAW denoise
  offers Classic and Classic v1 (film grain) GPU engines with automatic strength.
- Vignetting (lens shading) has a 0–150 % strength, per-lens pre-shaded
  detection, and maps scaled below 1 are rescaled instead of dropped.
- RAW Video uses `.craw`: CRAW Auto (default) picks Dense (codec 5) or Live
  (codec 3) per take from the measured encode speed; low-end phones (fewer than four
  fast cores, or a listed chip such as Exynos 1380) always record Live; CRAW Live VL (codec 6) rounds by noise measured during the
  take (`CrawNoiseTracker`). Encoded Video records HEVC 8/10-bit, H.264 or APV
  4:2:2 10-bit on its own Vulkan device, with DualGreen demosaic by default (MHC
  and Super pixel remain) and Rec.709, S-Log3, HLG and ACES profiles.
- Gyro stabilization v2 implements L1 camera-path smoothing and self-calibration;
  `.craw` takes also get a Gyroflow `.gcsv`.

## Desktop and research tools

| Component | Current role |
|---|---|
| [sr-pipeline](../tools/merge/sr-pipeline/README.md) | JVM MFSR CLI, CPU and Vulkan; `run.sh` builds the required components. DNGs without NoiseProfile use a scene-noise estimate. |
| [lkr-lite](../tools/merge/lkr-lite/README.md) | LK-R engine (LK-R Lite), host CLI and app native integration (liblkrpipeline.so). |
| [Tools index](../tools/README.md) | Shader builders, format checks, numerical oracles and device validation utilities. |

Mobile MFSR optimizations, guide-based LK-R rejection and foliage experiments
are recorded under [performance](performance/). Timings and image-quality numbers
apply to the stated hardware, datasets and flags. The unused experimental `rawdn`
denoiser and GALOSH comparison prototypes were removed; the
[archive guide](refactor/README.md) identifies their Git revision.

## Build and validation

The pinned Gradle daemon uses JDK 27 (`gradle/gradle-daemon-jvm.properties`);
compilation targets Java 21. The repository pins Gradle 9.9.4, AGP 9.5.3,
Kotlin 2.5.0, compile SDK 37, target SDK 37, NDK 30.0.16248370 and CMake 4.4.5.
Initialize submodules before building. GitHub and F-Droid are separate distribution
flavors; the latter disables the updater. See [build instructions](DEVELOPMENT.md#build-from-source)
and [F-Droid documentation](fdroid.md).

Use `-PfreezeVersion` when a verification build must not advance the generated
version. Relevant checks include `:app:testGithubDebugUnitTest` and
`:tools:sr-pipeline:test`; camera, GPU and stabilization changes also need the
corresponding physical-device checks. This documentation refresh does not claim
new APK, device, numerical-parity or performance test results.

## Reading the documentation

The README, contribution guide, tools index and this overview describe current
entry points. Dated audits, research plans, benchmark summaries and release notes
preserve evidence from their original revision. Raw logs, media and obsolete session
handoffs are available through the [archive guide](refactor/README.md).
Their old defaults, pending tasks and version numbers are historical; consult
this overview and the relevant implementation before treating them as current.
Upstream README files, licenses, notices and provenance records retain their
original attribution and scope. Standalone export templates describe the package
they generate rather than this Android checkout.

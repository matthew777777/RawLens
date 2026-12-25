# Third-party notices

## Licensing model (read first)

- RawLens's own code is **GPL-3.0-or-later** (`SPDX-License-Identifier` in each file).
  `tools/merge/sr-pipeline` and `tools/merge/lkr-lite` are **Apache-2.0** RawLens code, except where a
  file's SPDX header names another licence (see their `NOTICE` files).
- The app as distributed links **GPL-3.0-only** code from rawr and an **AGPL-3.0** port from
  RapidRAW. The combined work is therefore distributed under **GPL-3.0**, with the
  **AGPL-3.0 section 13** terms applying to the RapidRAW-derived code
  (`CameraToneBalance.kt`). GPL-3.0 section 13 and AGPL-3.0 section 13 allow that combination.
- Full licence texts: [`LICENSES/`](LICENSES) (REUSE layout). Files without an inline header
  are annotated in [`REUSE.toml`](REUSE.toml).
- The in-app list (Settings → About → Open-source notices) is generated from
  `app/src/main/assets/licenses/index.json`. The `checkThirdPartyLicenses` Gradle task
  fails release builds when a runtime dependency has no entry there.
- Corresponding source: every GitHub release is built from the matching tag of
  https://github.com/matthew777777/RawLens, with submodules (`third_party/libjxl`) at the
  pinned commits. See [`docs/release-source.md`](docs/release-source.md).

Upstream authors provide their work without endorsing RawLens. Existing upstream copyright
and licence notices stay attached to any copied or modified source.

## RapidRAW (AGPL-3.0)

`CameraToneBalance.kt` (Kotlin and its embedded GLSL) ports RapidRAW 1.7's
`highlight_shift` highlight recovery and near-white neutralisation from
https://github.com/CyberTimon/RapidRAW (`src-tauri` `shader.wgsl`), Copyright Timon Käch and
contributors. That file is AGPL-3.0-only. The licence is bundled as
`app/src/main/assets/licenses/AGPL-3.0-RapidRAW.txt`. RapidRAW's local detail base is not ported.
The earlier `rapidraw_cleanup` chroma/detail port (commit `1a39ae4e`) has been removed.

## rawr (GPL-3.0-only)

https://github.com/adityawarmanfw/rawr, Copyright (C) 2026 adityawarmanfw. GPL-3.0-only.
The individual imports are described in the "RAWR merge_hdrplus", "RAWR Capture Sharpening"
and "rawr Hexadeca" sections below. In addition:

- `tools/merge/sr-pipeline/src/main/cpp/shaders/rexture_fit.comp` ports rawr's `rx_fit.comp`
  (Rexturation), and `merge_app.comp` carries rawr's Rexture-style green kernel regression
  and frame normalisation. Both files are GPL-3.0-only inside the otherwise Apache-2.0 module.
- `DeviceLensProfiles.kt` carries camera IDs, stream sizes and vendor keys from rawr's device
  profiles. The Galaxy S26 Ultra profile and its 50 MP photo session (`RawCameraController.kt`)
  follow the rawr fork patch `rawr-s26-ultra-on-debug-88d77f5b`. The Galaxy front cameras, the check for
  ignored manual exposure and the 16-column check of 200 MP photos in RawLens Probe follow `rawr-galaxy-v7.5`.
- Ideas only, no code copied: the packed fp16 accumulators (`MobileMerge.kt`), digital gain
  past the maximum ISO and the residual clamp (`DigitalGain.kt`), and grain evening
  (`tools/merge/lkr-lite/.../lkrl_solver.cpp`, after `rx_even`).

## SCAMERA (GPL-3.0)

- Project: SCAMERA (a PhotonCamera derivative), GPL-3.0-or-later.
- Camera client-package spoofing (`PackageSpoof.kt`, `cpp/hidden_api_jni.cpp`) ports SCAMERA's
  `capture/spoof` package: the `OplusCameraManager.saveOpPackageName`/`setPackageName` vendor
  call, the `CameraManager.mContext` wrapper reporting the spoofed package, the raw
  `ICameraService` Binder transaction-Parcel string rewrite (after `BinderCameraPackageSpoof`,
  itself equivalent to ChickenHook's `FakeBinder`), and the JNI
  `VMRuntime.setHiddenApiExemptions` call (after `native-engine.cpp`). Not ported: SCAMERA's
  typed `AttributionSource` proxy (its own notes record it broke every camera under a package
  spoof). Lets RawLens unlock OEM camera modes gated on the stock-camera package (e.g. Xiaomi
  full-resolution RAW) without root or renaming the app.

## PhotonCamera

- Project: https://github.com/eszdman/PhotonCamera, Copyright (C) 2020-2022 Eszdman and
  contributors, GPL-3.0-or-later.
- GLES 3.1 AMaZE demosaic (`assets/shaders/amaze/*.glsl`, `shaders/utils/import_amaze.glsl`)
  derives from `postpipeline/Amaze.java`, `assets/shaders/amaze/*.glsl` and
  `assets/shaders/utils/import_amaze.glsl` at `dev` commit
  `54d9febc596b34376b8be242a388f386d97e8f5d`. PhotonCamera introduced that dependency closure in
  `eba655ac94a0c7b5bd25398aa3256f24dd14813f` and `a1a86e550758d6058217851a2272e8e676298ca8`.
  RawLens keeps the 13-pass math and tiled skirt, uploads an unbounded `R32F` CFA, passes the
  actual Bayer phase, and defers clipping to the output transform. The underlying AMaZE
  algorithm is by Emil Martinec (RawTherapee, see below).
- Quad-Bayer green/colour reconstruction (`assets/shaders/quad/`, `assets/spirv/{color,green}.*.glsl`)
  adapts `demosaicp0quad.glsl`, `demosaicp12quad.glsl` and `demosaicp2quad.glsl` at commit
  `4ee108e169496f429c0afa0cc33e57bb6b2ec724`.
- CPU tile aligner of the desktop sr-pipeline tool (not in the app): the Halide `alignburst_*` / `alignflow_*` generators in
  `tools/gpu/halide/generators/photon_align/` are vendored unmodified from
  `app/src/main/cpp/esd4d/halide/` at commit `c6e71a2`.
- Histogram scope look (`ScopeStyle.kt`, `ScopePlate.kt`, `HistogramView.kt`): colours, additive
  fills and thirds frame after `gallery/views/Histogram.java` (`dev` branch, 2026-12-22).
- Research references, no code copied: the PROGRAM shutter-first exposure policy (change
  `5bb9cf47fa9313abb00f1eb594b647e0553fd866`), the RAW ZSL lifecycle (`capture/CaptureController.java`,
  `control/Gyro.java`), and the learned noise model idea (`cpp/noise/noise_model.h`, after
  NoiseModeler/DynamicNoise).
- Quad Resolution RAW route (`QualcommQuadRes.kt`) follows PhotonCamera's Quad Res path at `dev`
  commit `b2eff82` (`capture/CaptureController.java` size lookup and session type,
  `api/VendorTagUtils.java` tunable keys); the OnePlus 13 values come from a user's settings.
- Burst CRAW fields follow PhotonCamera `dev` commit `4f7685a9`: gyroscope and accelerometer samples
  around the shot (`BurstMotionLog.kt`, after its `CrawImuRecorder`), the camera's hot-pixel list and
  the frame layers (`PhotonBurstFields.kt`, `BurstCrawStore.kt`).
- The FlowNet-v2/NCNN bracket alignment that was once vendored from PhotonCamera has been removed.

## RawTherapee

https://github.com/RawTherapee/RawTherapee, GPL-3.0-or-later.

- `rawTherapeeAmaze` native library: built from the checksum-verified
  `references/RawTherapee/amaze_demosaic_RT.cc` (Copyright (c) 2008-2010 Emil Martinec)
  by `tools/demosaic/build_amaze_reference.py`.
- RCD demosaic (`assets/shaders/vf/vf_rcd*.comp`, `cpp/photo_rcd/`, `RcdReference.kt`, `VfRcd.kt`,
  `tools/merge/lkr-lite/.../rcd_start.comp`, and shaders generated from `tools/demosaic/photo-rcd`):
  `rtengine/rcd_demosaic.cc` at `b2ee504c47e5e6d5e054395aa12bf1fe43bd1c3c`, Copyright (c)
  2017-2020 Luis Sanz Rodriguez and Ingo Weyrich, plus the original RCD 2.3
  (https://github.com/LuisSR/RCD-Demosaicing, GPL-3.0). See `tools/demosaic/photo-rcd/NOTICE.txt`.
- Waveform scope drawing (`ScopeStyle.kt`): `HistogramArea::drawWaveform` in
  `rtgui/histogrampanel.cc`, Copyright (c) 2004-2010 Gabor Horvath and RawTherapee contributors.
- Highlight reconstruction / colour propagation (`shaders/hl/hlrecon.glsl`, `spirv/hlrecon.vk.glsl`,
  `RtColorPropagation.kt`, `RtHighlightMap.kt`): `rtengine/hilite_recon.cc`, Copyright (c)
  2008-2011 Emil Martinec and (c) 2019 Ingo Weyrich.
- Capture Sharpening (`RtCaptureSharpenVulkan.kt`, `spirv/rtcs.vk.glsl`,
  `tools/merge/sr-pipeline/.../RtCaptureSharpen.kt`, `RtBoxBlur.kt`, `RtGuidedFilter.kt`, `RtFastMath.kt`):
  `rtengine/capturesharpening.cc`, `rt_algo.cc` and `boxblur.cc`, Copyright (c) 2019 Ingo
  Weyrich and Jacques Desmis. `RtCaptureSharpen.kt` is GPL-3.0-or-later inside the Apache-2.0
  sr-pipeline module.

## Handheld Multi-Frame Super-Resolution (MIT) and colour-demosaicing (BSD-3-Clause)

The MFSR stages in `tools/merge/sr-pipeline` (Kotlin `stages/*.kt` and the `align`, `gat`, `ica`,
`kernels`, `merge_splat`, `robustness` and `demosaic` shaders) are ports of
`handheld_super_resolution/*.py` from https://github.com/Jamy-L/Handheld-Multi-Frame-Super-Resolution
(the IPOL 2023 transcription of Wronski et al., SIGGRAPH 2019), Copyright (c) 2023 Jamy
Lafenetre, MIT License. The Menon 2007 DDFAPD grey path (`stages/Demosaic.kt`,
`shaders/demosaic.comp`, the decision kernel in `srp_pipeline.cpp`) ports
`colour_demosaicing` `menon2007.py`, Copyright 2015 Colour Developers, BSD-3-Clause. Those files
carry `Apache-2.0 AND MIT` (and `AND BSD-3-Clause`). The MIT and BSD texts with the upstream
copyright lines are bundled in `assets/licenses/`.

## OpenDRT

`OpenDrt.kt` ports OpenDRT v1.1.0 by Jed Smith (https://github.com/jedypod/open-display-transform,
GPL-3.0): the `OpenDRT.dctl` `transform()`, its parameters and its presets, loaded verbatim.

## ACES 2.0 output transform LUTs

Generated with OpenColorIO 2.6.0's ACES 2.0 built-in transforms (aces-core, Apache-2.0).
Details and RawLens changes are in `assets/licenses/aces2-NOTICE.txt`.

## Native libraries built into the APK

- **libjxl** v0.13.0 (`5a7da83`, submodule `third_party/libjxl`), BSD-3-Clause, plus its PATENTS
  grant. Built encoder-only (`app/src/main/cpp/CMakeLists.txt`), with bundled **Highway**
  1.2.0 (used under its BSD-3-Clause option), **Brotli** (MIT) and **skcms** (BSD-3-Clause).
  The encoder option mapping follows darktable's `src/imageio/format/jxl.c`; no darktable
  code is copied.
- **libjpeg-turbo** 3.2.0 (`LIBJPEG_TURBO_VERSION`, SHA-256 pinned in CMake). IJG licence,
  BSD-3-Clause and zlib. *This software is based in part on the work of the Independent JPEG Group.*
- **TinyDNG** (MIT, see the TinyDNG section) with **miniz** (MIT).
- **Halide runtime** (MIT), embedded in the prebuilt filter archives (see the Halide section).
- **CRAW** encoder/decoder (Apache-2.0, see below).

## Java/Kotlin libraries

Apache-2.0: AndroidX, Material Components, Media3 muxer, Kotlin stdlib, kotlinx.coroutines,
JetBrains annotations, Guava (transitive), Error Prone annotations, JSpecify, and Apache Commons
Math 3.5 (its NOTICE is bundled). BSD-2-Clause: JTransforms 3.1 (Piotr Wendykier) and JLargeArrays 1.5 (ICM, University
of Warsaw). The exact list is enforced by `checkThirdPartyLicenses`.

## Models

- `tools/models/portrait-models/*.tflite` (Depth Anything V2 Small, Apache-2.0; MiDaS, MIT; MediaPipe
  selfie segmentation, Apache-2.0) are research files and are **not** packaged in the
  app (Portrait mode was removed for a rewrite). Before shipping them, add `index.json` entries and keep the
  Small variant: Depth Anything V2 Base and Large are CC BY-NC 4.0.

## Camera shutter sound

`res/raw/film_slr_shutter.mp3`: "Camera shutter analogue film SLR 1/4 01" by cabled_mess
(Freesound 338220), CC0 1.0. See `assets/licenses/film-slr-shutter-NOTICE.txt`.

## Google Filament AgX

RawLens's SDR display transform is a Kotlin/GLSL adaptation of the AgX Base implementation in
Google Filament:

- Project: Google Filament
- Repository: https://github.com/google/filament
- Referenced commit: `2a8018f54d5154ceb1bf7005c6c01b13aa70e7ad`
- Primary source: `filament/src/ToneMapper.cpp`
- Source SHA-256: `1e3212b67f2954721a4336c68fef1904204873835896e25c9ba77f9030aa42cd`
- License: Apache License 2.0

RawLens uses the pinned AgX inset, log2 exposure range, polynomial contrast curve, Base view
outset, and display-linear 2.2 conversion. Because Filament's implementation operates in linear
Rec.2020, RawLens explicitly converts scene-linear ACEScg/AP1 D60 to Rec.2020 D65 before AgX and
converts the result to output-linear sRGB or Display P3 afterward. The JPEG output tab keeps the
official Base result at its defaults and adds optional contrast, saturation,
purity, hue preservation, adjustable tone-range limits, and bounded gamut compression. RawLens then
performs the sRGB OETF and encoded-space dithering.

RawLens also provides an optional adaptive development-exposure stage before AgX. It uses a trimmed
log-luminance analysis of the corrected RAW CFA, protects the upper percentile, clamps correction to
plus or minus 1.5 EV, and shares one correction across each logical burst/ZSL selection. This is a
RawLens development feature and does not alter DNG pixels or frozen Camera2 capture metadata.

## TinyDNG and historical PhotonCamera DNG integration

The active TinyDNG DNG backend compiles the checked-in C11 v3 sources under
`app/src/main/cpp/deps/tinydng`, synchronized with
https://github.com/matthew777777/tinydng at `4df281b`.
TinyDNG is Copyright (c) 2016-present Syoyo Fujita and contributors and is
licensed under MIT; its license is retained in the vendor directory.
`UPSTREAM.json` records the original `1f18169` source hashes, and `rawlens.patch`
reproduces the current writer/header from that base. The Android DNG build
compiles out ZIP, baseline JPEG, PSD and multi-threaded decode.

RawLens supplies Camera2 metadata while TinyDNG handles checked TIFF fields,
EXIF/GPS directories, opcode payload transport and optional lossless JPEG XL.
The DNG encoder links libjxl through TinyDNG, rather than a separate JNI codec.
PhotonCamera's earlier DNG integration is no longer the active writer; its
historical attribution and retained source licenses remain applicable.

## darktable

`SigmoidDisplayTransform.kt` implements darktable 5.6's sigmoid tone mapper
(`src/iop/sigmoid.c`, Jakob Andrén and contributors, GPL-3.0-or-later).

RawLens's CPU reference implementation of pre-demosaic inpaint-opposed highlight
reconstruction is a Kotlin port and adaptation of darktable:

- Project: darktable
- Repository: https://github.com/darktable-org/darktable
- Referenced commit: `0156c6e156f40c54a98f67c0be9c96db61487386`
- License: GNU General Public License version 3 or later
- Primary source: `src/iop/hlreconstruct/opposed.c`
- Shared reference helper: `src/iop/hlreconstruct/segbased.c::_calc_refavg`
- Clip constant: `src/iop/highlights.c::highlights_clip_magics[DT_IOP_HIGHLIGHTS_OPPOSED]`

The port retains the upstream algorithm's opposing-channel cube-root reference,
block mask, dilation footprint, near-clip chrominance sampling, and clip multiplier.
RawLens adapts the scalar clipping threshold to a spatial saturation map because
lens-shading correction occurs before highlight reconstruction. The adapted source
remains licensed under GPL-3.0-or-later; darktable and its contributors do not endorse
RawLens.

The active Vulkan Bayer opposed port and its Kotlin fallback reference darktable
commit `891e46cd57b64d67dbde183d5d3c0e430edd11d6`, particularly
`data/kernels/basic.cl::{_calc_refavg,highlights_initmask,highlights_dilatemask,highlights_chroma,highlights_opposed}`
and `src/iop/hlreconstruct/opposed.c::process_opposed_cl`. Pinned source excerpts
are in `docs/refactor/upstream/darktable-opposed.{c,cl}`. The Vulkan translation
uses storage images in place of planar masks, preserves row reduction order,
and implements binary32 cube-root rounding with integer midpoint comparisons.
Lens-shading correction is undone for reconstruction math and restored on changed
photosites. This port and the source-derived oracle remain GPL-3.0-or-later.

RawLens's exposure-bracket radiance merge is additionally adapted from darktable commit
`52435b9a0c6bcf470f683e0c4455ecd321b9aec5`, primarily
`src/control/jobs/control_jobs.c::_control_merge_hdr_process()` and `_envelope()`. It retains the
exposure/aperture/ISO calibration, photon-count weighting, highlight envelope, clipped-pixel
fallback, and final white-level normalization, with FlowNet registration replacing darktable's
desktop OpenCV alignment. `FloatCfaDngWriter` adapts `src/imageio/imageio_dng.c`'s
`dt_imageio_dng_write_float()` layout: uncompressed little-endian TIFF/DNG, one 32-bit IEEE-float
CFA sample per pixel, `SampleFormat=3`, normalized black level zero, and white level one.


## Burst-reconstruction rewrite references (research-only, not shipped)

The following checkouts live in git-ignored `references/upstream/` and were
study references for the retired desktop rewrite.
No upstream code is copied into RawLens; algorithms are reimplemented
clean-room in stdlib-only Kotlin/JVM. Pinned HEADs as cloned 2026-09-23
(`--depth 1`); cite hashes, not branches.

- timothybrooks/hdr-plus — https://github.com/timothybrooks/hdr-plus —
  HEAD `ef4dd2ca53a51e105ed923557c726b253f05c13b` (2026-01-12) — MIT
  (Copyright (c) 2017 Tim Brooks). Reference for FFT-based tile alignment
  and pairwise Wiener temporal merge with calibrated noise thresholds.
- martin-marek/hdr-plus-pytorch — https://github.com/martin-marek/hdr-plus-pytorch —
  HEAD `e7091c33b0e3417f84e72d70ad2081b66daee56d` (2024-09-08) — MIT
  (Copyright (c) 2021 Martin Marek). Reference for vectorized HDR+
  align-and-merge structure.
- amonod/hdrplus-python — https://github.com/amonod/hdrplus-python —
  HEAD `98ebf1724196bc070c1248e0f8efa2df6c18b8ef` (2022-06-27) —
  GNU AGPL-3.0. Ideas only; do not copy code into RawLens (AGPL copyleft).
  Reference for HDR+ stage decomposition and test bursts.
- GuoShi28/GCP-Net — https://github.com/GuoShi28/GCP-Net —
  HEAD `cef7513fa242343055af64e612429e4384d3c1d7` (2021-08-09) — Apache-2.0.
  Reference for green-channel-prior guided joint denoising/demosaicking
  (GCP-Net, TIP 2021); classical reimplementation only, no model weights.
- GuoShi28/2StageAlign — https://github.com/GuoShi28/2StageAlign —
  HEAD `f39218a0be26f1de9e75021acef6c4ab3bdf8b06` (2022-12-08) — MIT
  (Copyright (c) 2022 Shi Guo). Reference for coarse patch-level plus
  refined pixel-level alignment scheme (CVPR 2022); classical port, no ML.
- goutamgmb/deep-rep — https://github.com/goutamgmb/deep-rep —
  HEAD `154c51ed4075880eb814df84d863614aa3922ae1` (2021-10-22) —
  CC BY-NC-SA 4.0 (Huawei). Ideas and BurstSR eval/synthetic-data protocol
  only; do not copy code (NonCommercial, incompatible with redistribution).
- Pre-existing: Jamy Lafenetre Handheld-Multi-Frame-Super-Resolution
  (`references/Handheld-Multi-Frame-Super-Resolution-Jamy-L`, HEAD `07bc3f2`,
  MIT) — core Wronski SIGGRAPH 2019 steerable-kernel merge + robustness
  model reference (see existing section above); ImageStackAlignator
  (`b12e86e`) — global NCC pre-align reference.

Upstream authors provide their work without endorsement of RawLens.

## Burst Photo / hdr-plus-swift (HDR+ port)

- Repository: https://github.com/martin-marek/hdr-plus-swift, GPL-3.0
- Pinned commit: `69cb0572bb6712e160c448260125cb6099bdfd87` (2024-08-24)
- Ported to GLSL / C++: `app/src/main/assets/spirv/hdrplus/hp_*` and `app/src/main/cpp/hdrplus/hdrplus_run.cpp`

## RAWR merge_hdrplus (vendored shaders + header, HDR+ port)

_Since 2026-12-23 only the header is used; the `hdrp_*` / `hdrq_*` shaders below were removed._

_The HQ motion gate (`-DGATE` parts of `hp_warp`, `hp_mismatch`, `hp_merge`) follows `hdrq_mismatch.comp` and
`hdrq_merge.comp` at commit `882e1132663afb75d0b76c4aa2c560cbb482e6ad`, GPL-3.0-only._

- Project: Rawr (Android RAW camera)
- Repository: https://github.com/adityawarmanfw/rawr
- Pinned commit: `f41e6c2c493cb2ebfe37ca7dcb98a6e38a5d40a5` (2026-10-06)
- License: GNU General Public License version 3 only (compatible with
  RawLens GPL-3.0-or-later)
- Upstream-of-upstream: Burst Photo (https://github.com/martin-marek/hdr-plus-swift,
  GPL-3.0) at `69cb0572bb6712e160c448260125cb6099bdfd87` (2024-08-24), which
  RAWR ported to GLSL/Vulkan (see RAWR's `merge_hdrplus/UPSTREAM.md`).
- Vendored files (unmodified): the 28 merge kernels `hdrp_*.comp` (spatial
  "Fast" merge) and `hdrq_*.comp` (frequency "Higher quality" merge) under
  `app/src/main/assets/spirv/hdrplus/` plus the geometry/robustness header
  `RawMergeHdrPlusGpu.h` at `app/src/main/cpp/hdrplus/`, with SPIR-V rebuilt
  via `glslangValidator -V --target-env=vulkan1.2` + `spirv-opt -O` +
  `spirv-val` (see the assets README.md for the exact command and
  UPSTREAM.md for the full provenance chain).
- RawLens host (`app/src/main/cpp/hdrplus/`, `HdrPlusVulkan.kt`,
  `HdrPlusMerge.kt`) is RawLens's own code under the repository license;
  its dispatch sequence, bindings, push constants, barriers, and pass
  order are a 1:1 translation of RAWR's `HdrPlusRecorder.cpp` and the
  `runHdrPlus`/`runHdrPlusFrequency` drive loops, so shader-visible
  behavior (and output bits) match RAWR. Host-only differences: run-scoped
  allocation instead of RAWR's aliasing arena, one submission instead of
  interleaved chunks, and whole-run GPU timestamps.

## Halide (AOT filters for the BGU viewfinder)

- Project: Halide
- Repository: https://github.com/halide/Halide
- Host toolchain pinned: 21.0.0 (Homebrew 21.0.0_2) on arm64 macOS, C++17,
  per `tools/gpu/halide/build_aot.sh`
- License: MIT License
- The AOT archives under `app/src/main/cpp/halide/filters/` (one per Android
  ABI for `bgu_spike_downsample`, `bgu_look`, `bgu_fit`, `hdrplus_meter`, `scope_meter`) embed the Halide
  runtime and ship in the APK. The generator sources under
  `tools/gpu/halide/generators/` are RawLens's own code under the repository
  license (two adapt google/bgu generator structure, see below); the script
  plus sources are the audit/regen path for the checked-in archives.

## google/bgu (bilateral-grid research reference + adapted stages)

- Project: google/bgu — Bilateral Guided Upsampling (J. Chen, A. Adams,
  N. Wadhwa, S. Hasinoff, SIGGRAPH Asia 2016)
- Repository: https://github.com/google/bgu
- Pinned commit: `f2d6f2d` (depth-1 clone at research time, 2026-10-04)
- License: Apache License, Version 2.0
- Adapted (not vendored) into RawLens's own Halide generators and shaders:
  `bgu_spike_downsample` adapts `src/halide/box_downsample_generator.cpp`,
  `bgu_fit` adapts `src/halide/fit_and_slice_3x4.cpp` (2016 gain prior)
  and `src/halide/fit_and_slice_affine_grid_halide.cpp` (Generator structure;
  f32 I/O, fit-only, BGU luma weights), and the GPU slice shader ports
  `apply_local_curves.fs.glsl` to hand-written OpenGL ES 3.00. The paper's
  fit/slice split (§4–§5) shapes the whole viewfinder engine; the engine,
  JNI bridges, and schedules are RawLens's own work.

## Magic Lantern RAW exposure assist

F1/F2 port RAW zebra colour classification, RAW EV conversion and spot-region
averaging from `reticulatedpines/magiclantern_simplified` commit
`142472e95054d73640f50789ac0fd66325499d82`, `src/zebra.c` and `src/raw.c`.
Copyright (C) 2009 Trammell Hudson; Copyright (C) 2013 Magic Lantern Team.
These source files are GPL-2.0-or-later; the combined application uses GPL-3.0-or-later.
The Kotlin port retains upstream attribution in `MagicLanternRawExposure.kt`.
Platform adaptations and exact source ranges are documented in
`docs/refactor/raw-exposure-assist-audit.md`; original excerpts are retained
under `docs/refactor/upstream/`. No Canon firmware or profiles are bundled.

RawLens's ETTR (`MagicLanternEttr.kt`) ports `auto_ettr_get_correction` from
`modules/ettr/ettr.c` at the same commit (single-ISO path: percentile
targets, overexposure extrapolation, SNR limits). GPL-2.0-or-later,
Copyright (C) Magic Lantern Team.

## libcamera (Raspberry Pi AGC)

PROGRAM auto exposure (`ProgramAgc.kt`, `ProgramAeLoop.kt`) ports the
Raspberry Pi AGC channel and histogram helpers from libcamera commit
`0bf3fc5` (`src/ipa/rpi/controller/rpi/agc_channel.cpp`,
`src/ipa/libipa/histogram.cpp`) with the imx477 default tuning values.
Copyright (C) 2019, 2023 Raspberry Pi Ltd, BSD-2-Clause; license text bundled
as `app/src/main/assets/licenses/BSD-2-Clause-libcamera.txt`.
https://gitlab.freedesktop.org/camera/libcamera

## Open Camera (flash precapture)

The flash precapture wait (`FlashPrecapture.kt`: AE must enter PRECAPTURE
within 2 s, then leave it within 3 s) follows Open Camera's
`CameraController2` at commit `0dd4cbe`. Open Camera, Copyright Mark Harman,
GPL-3.0-or-later. https://sourceforge.net/projects/opencamera/

## BakingLab ACES fit (Encoded Video ACES profile)

The Encoded Video ACES look (`VfVideoGrade.kt` and the direct-video grade
shaders) uses Stephen Hill's fitted ACES RRT/ODT from TheRealMJP/BakingLab
`ACES.hlsl`. Copyright (c) 2016 MJP, MIT License; license text bundled as
`app/src/main/assets/licenses/bakinglab-aces.txt`.

## Google Turbo colormap

`TurboColormap.kt` ports the GLSL polynomial approximation by Anton Mikhailov
and Ruofei Du, Copyright 2019 Google LLC., Apache-2.0, from
https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7
revision `f0b77bf03aa5fce5a3ebe25988fef36ec43f5096`.
RawLens precomputes ARGB8 entries and supplies RAW EV rather than processed luma.
Bundled notices and license texts: `app/src/main/assets/licenses/`.

## Cinematic RAW Studio (.CRAW) encoder and decoder

`third_party/craw/{encoder,decoder}` vendor the Cinematic RAW Studio encoder
and decoder (Apache License 2.0; LICENSE and NOTICE files alongside, commit
pins in `third_party/craw/SOURCE.md`). They are linked into the separate
`rawLensCraw` and `rawLensCrawReader` native libraries through RawLens'
GPL-3.0-or-later JNI bridges (`craw_writer_jni.cpp`, `craw_reader_jni.cpp`).

## Retired video RCD dependency

The Unspektrawesome-derived packed-ratio video RCD implementation and its
runtime shaders, generated binaries, native backend, test references and
build tools were removed on 2026-11-01 in response to
https://github.com/matthew777777/RawLens/issues/1. Encoded Video now offers
MHC and Super pixel; saved RCD video selections migrate to MHC. Still-photo
RCD is a separate implementation. Removal does not determine ownership,
validate the archive publisher's licensing authority, or settle historical
distribution claims. Future packed-photo-RCD work requires the recorded
provenance and validation gates.

## RAWR Capture Sharpening

`app/src/main/cpp/capture_sharpening/capture_sharpening` is copied from
adityawarmanfw/rawr commit `537852ec0e109f78fb4ed54bc6a692d9c7cfca92`, including
its shaders, native implementation, validation tools and NOTICE.md. It is
RAWR's GPL-3.0-only GPU port of RawTherapee Capture Sharpening (2019 Ingo Weyrich
and RawTherapee contributors, GPL-3.0-or-later). The accompanying `vk_common`
helpers and `shader_common/shaders/cfa_common.glsl` come from the same commit.
The upstream module notice and RAWR license are retained beside the code.
A typed null handle in DeviceObjects.h is the sole portability adaptation,
needed for Android armeabi-v7a; sharpening arithmetic is unchanged.

## VidUltra (stabilization model)

`StabPlanner.kt` follows the gyro stabilization model of Pixelgamer4k/VidUltra
(`app/src/main/java/dev/vidultra/proto/Stabilizer.java`, GPL-3.0): quaternion
camera orientation, rolling-shutter row timing evaluated in row bands, the
virtual-camera projection with Brown lens distortion, and the border-point fit
test. The implementation is a Kotlin rewrite. RawLens replaces VidUltra's causal
smoothing and margin easing with a whole-take L1 path optimization
(`StabPathSolver.kt`, after Grundmann, Kwatra & Essa, CVPR 2011) and adds
self-calibration (`StabCalib.kt`, after Karpenko et al., 2011). No VidUltra source
file is copied. Reviewed at commit `25674ef`.

## Basic Neutral v2

Highlight compression adapted from KhronosGroup/ToneMapping, copyright 2024 The
Khronos Group, Inc., Apache-2.0. Reference and modifications are documented in
`docs/rendering/basic-neutral-replacement.md`; bundled notice and license in
`app/src/main/assets/licenses/khronos-neutral-NOTICE.txt` and `Apache-2.0.txt`.

## rawr Hexadeca reduced RAW

The 200→50 MP CFA route uses unmodified `CfaRemosaic.h` and `PhaseFit.h` from
adityawarmanfw/rawr, commit `49b013db3914927aef81969451db084c1ec3c2dd`.
Copyright (C) 2026 adityawarmanfw. GPL-3.0-only.
The upstream LICENSE and NOTICE accompany the headers in
`app/src/main/cpp/hexa/third_party/rawr/`.
RawLens calls the CPU reference: optional phase fit (stride 3), 2×2 same-colour
sums, then Quad Detail remosaic with codesPerDn=4. No RGB intermediate.

## RawLUX

From koboltzz/RawLUX R1.0, commit `ce80214`, a fork of RawLens 2.4.67:
the capture gate of the LK-R merge (`lkrl_capture_gate.h`, from `x9u_capture.h`, Apache-2.0)
and the Find X9 Ultra PROGRAM exposure values in `DeviceLensProfiles.kt` (GPL-3.0-or-later).
The lens-shading row cache follows the same idea; its code is RawLens's own.
So do the tile progress of the merge ring (`lkrl_progress.h`), the disk-backed merge queue
(`MergeSpool.kt`), the whole-frame outlier check (`BurstOutliers.kt`) and the LK-R battery saver
(one tile worker with short pauses while the phone's Battery Saver is on).

From RawLUX R2.0, commit `e25fe9a`: LK-R tiles that follow each frame's shift (`lkrl_tile_window.h`,
from `lux_window.h`, Apache-2.0), and in `RawCameraController.kt` and `HotPixelMap.kt` (GPL-3.0-or-later)
reopening the camera when a lost preview surface returns, switching the meters back on after a shot,
dropping meter readings from before a shot, and the faster hot-pixel list.
Also from R2.0 (GPL-3.0-or-later): the idea and waits of the watch on a camera that never answers
(`CameraAnswerWatch.kt`), the settings search (`SettingsSearch.kt`) and the noise check of focus peaking
(`focus_peaking_jni.cpp`), adapted to RawLens; ending a merge burst with a second tap (`BurstWindow.kt`),
cancelling merges (`MergeCancel.kt`), short frames from the light meter's reading (`HighlightFrames.kt`), and,
under Apache-2.0, the limits in `lkrl_lfc.cpp` and the check for impossible values (`lkrl_range_check.h`).
Also adapted from R2.0 (GPL-3.0-or-later): the steady viewfinder (`SteadyView.kt`, from `LuxSteadyPreview.kt`), the shake hint
(`ShakeHint.kt` and `CameraMotionTracker.jitter`, from `LuxShakeNotice.kt`), and the ideas of sampling a zoomed viewfinder from
the RAW frame (`VfView.kt`), of drawing focus peaking in the viewfinder's own picture (`SurfacePeaking.kt`) and of taking back a settings import that fails halfway (`StoreSwap.kt`).

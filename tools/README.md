# tools/

> See [current repository state](../docs/CURRENT_STATE.md) for app integration, current merge names, build requirements and the scope of historical evidence.

Build inputs, desktop launchers, oracles and device checks, grouped by area.
Device probes and Android benchmarks need a connected phone; host tools state
their own dependencies. Write reports, compiler output, media and temporary
models under ignored `build/` or `output/` folders, and keep findings in `docs/`.

**Build inputs** (marked ★) are read by Gradle or CMake. Move them only together
with `app/build.gradle.kts`, `app/src/main/cpp/CMakeLists.txt` and
`settings.gradle.kts`, and update the F-Droid recipe (`docs/fdroid.md`).

## merge/ — multi-frame merges

| Path | What |
|---|---|
| ★ `sr-pipeline/` | MFSR engine: app native library, shaders, and the desktop JVM CLI (Gradle project `:tools:sr-pipeline`). [README](merge/sr-pipeline/README.md); parity envelopes in `PARITY.md`. |
| ★ `sr-vulkan/src/main/cpp` | MFSR Vulkan sources compiled into the app by path. |
| ★ `lkr-lite/` | LK-R front end (alignment, tiling, file I/O, JNI) of the app's `liblkrpipeline.so`; its own solver, LK-R Lite, is the desktop reference and the fallback. Its `src/main/resources/prior` is stripped by the F-Droid recipe. |
| ★ `lkr-v2/` | LK-R Lite v2: the app's LK-R tile solver at 1x and 2x (`app.cmake`) and its CLI `lkrv2_full_run`. [README](merge/lkr-v2/README.md) |
| ★ `mfsrv2/` | MFSR v2: the multi-frame super-resolution engine, its Python reference and training. |
| `hdrplus-burst/`, `hdrplus-parity/` | HDR+ merge on desktop Vulkan and its parity checks. |
| `hdrplus-oracle/` | Burst Photo's own code, headless, as the reference for the HDR+ port. |
| `hdrplus-auto/` | Opt-in HDR+ local burst fixture (`HdrPlusLocalBurstTest`). |
| `jamy_parity_oracle.py` | NumPy transcription of the Jamy-L SR core; writes golden files. |

```bash
./gradlew :tools:sr-pipeline:installDist :tools:sr-pipeline:test
tools/merge/sr-pipeline/run.sh --in BURST_DIR --out OUTPUT_DIR
```

## demosaic/

| Path | What |
|---|---|
| ★ `photo-rcd/` | RCD shader generators, pinned RawTherapee source/licence, oracles and benchmarks. |
| ★ `rcd-baseline/` | Measured VF RCD shader input and recorded baselines. |
| ★ `mhc-highlights/embed_spirv.py` | Embeds the MHC green / DualGreen shaders in the native build. |
| ★ `build_amaze_reference.py`, `amaze_reference_host.cpp` | Pinned scalar AMaZE reference (compiled by CMake) and its host build. |
| `generate_amaze_fixtures.py`, `generate_amaze_gles_reference.py`, `verify_amaze_scalar.py` | AMaZE oracle fixtures, ordered GLES reference, scalar snippet checks. |
| `dualgreen-proto/` | DualGreen video demosaic prototype and guard numbers. |

## highlights/

| Path | What |
|---|---|
| `build_opposed_shader.sh`, `verify_opposed_reference.py`, `hl_oracle/`, `hlrecon_transform.py` | darktable inpaint-opposed reconstruction: shader build, host oracle, Vulkan transform. |
| `hlmeasure/` | Highlight-reconstruction timing harness. |
| `verify_highlights.py` | Highlight handling on a DNG + JPEG pair. |

## denoise-sharpen/

| Path | What |
|---|---|
| `wavelet-parity/` | Parity gate for the vendored wavelet `raw_denoise` core (macOS + MoltenVK). |
| `noise-model-validation/` | Noise model / estimate checks. |
| `capture-sharpening-parity/` | RawTherapee capture sharpening parity. |

## models/ — trained parts

| Path | What |
|---|---|
| `awb-net/` | Learned white balance; exports `AwbNetWeights.kt`. |
| `scene-ae/` | Learned scene exposure; exports `SceneExposureWeights.kt`. |
| `raw-denoise/` | RAW denoiser training and `rawdn` SPIR-V build. |
| `portrait-models/` | Portrait mode models (feature removed 2026-12-23, kept for the rewrite). |

## color/

| Path | What |
|---|---|
| `aces2/` | ACES 2.0 LUT bake. |
| `rapidraw-develop/` | RapidRAW develop shader checks. |
| `parity/` | Saved-JPEG vs viewfinder colour A/B. |
| `preview-efficiency/`, `vf-precision/` | Preview performance, LUT and sensor-precision checks. |

## video/

| Path | What |
|---|---|
| ★ `apv-vk/` | APV 4:2:2 Vulkan encoder, compiled into the app by path. |
| `build_record_cube_shaders.sh` | `*_cube.spv` record shaders that apply a 3D LUT. |
| `check_encoded_video_lut.py` | `EncodedVideoLutDeviceTest` vs FFmpeg `lut3d`. |
| `generate_sgamut3_cine.py` | D65 linear sRGB → S-Gamut3.Cine matrix. |
| `direct-recording/` | Host `.craw` file-descriptor smoke check. |
| `sync_craw.sh` | Refresh the vendored Cinematic RAW Studio codec in `third_party/craw`. |

## dng/

| Path | What |
|---|---|
| ★ `build_dng_native.sh` | Host `librawLensDng` for JVM tests and the desktop CLI. |
| `tinydng_roundtrip.c`, `verify_tinydng.py` | TinyDNG writer regression. |
| `verify_dng_gainmap.py` | OpcodeList2 GainMap check. |
| `jxl_proof/` | Host check of the on-device JPEG XL proof set. |

## gpu/

| Path | What |
|---|---|
| ★ `halide/` | Halide AOT filters (checked-in builds) and BGU checks. |
| `shader-analysis/` | Mali / Adreno offline compiler reports; `build_vf_spv.sh` rebuilds VF SPIR-V. |
| `fp_sweep.py` | Mali-G615 float rounding vs host. |

## device/

| Path | What |
|---|---|
| `camera-probe/` | RawLens Probe: separate app that scans and tries hidden camera modes on any phone. [README](device/camera-probe/README.md) |
| `autofocus-probe/`, `lapis-profile/` | Autofocus and sensor/firmware investigations. |

## release/

| Path | What |
|---|---|
| ★ `make_source_release.sh` | Source release tarball. |
| `fdroid/` | F-Droid reference signing (`sign-reference.sh`). |
| `vendor_release_smoke.py` | Black-box checks of the release APK on a device. |
| `render_user_guide.py` | Printable user guide. |

Removed on 2026-12-16 (in Git history): `amaze-direct-fetch`, `chroma-cleanup-bench`,
`parallel-jpeg`, `rt-fringe` (never enabled), empty `vflevels`.

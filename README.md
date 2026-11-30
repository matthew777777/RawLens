# RawLens

RawLens is an open-source Android camera built around a scene-referred RAW pipeline, with direct exposure controls, RAW photo development, burst merging and video recording.

[Telegram](https://t.me/RawLensDev) · [Download releases](https://github.com/matthew777777/RawLens/releases) · [User guide](docs/user-guide/user-guide.md) · [Changelog](CHANGELOG.md)

## Features

- **RAW photos:** DNG, JPEG, JPEG+DNG, JPEG XL and Ultra HDR, with AMaZE / RCD demosaic, AgX looks, highlight reconstruction and denoise.
- **Exposure controls:** AUTO, PROGRAM, ZSL and MANUAL modes, ETTR, RAW metering, zebras, false colour and focus peaking.
- **Burst merging:** Vulkan MFSR and LK-R (powered by LK-R Lite), plus HDR+, with zero-shutter-lag capture and offline merges of saved bursts.
- **RAW Video:** lossless `.craw` recording with audio and motion metadata.
- **Encoded Video:** Rec.709, S-Log3 / S-Gamut3.Cine, HLG and ACES profiles, custom LUTs and gyro stabilization.
- **Viewfinder:** histogram / waveform scopes, lens selection, manual controls and optional ISP preview.
- **Lens profiles:** export and import ZIP files with vendor keys and lens settings.

See the [feature and controls reference](docs/FEATURES.md) for details.

## Multi-frame RAW reconstruction

RawLens offers two distinct approaches to reconstructing full RGB images directly from Bayer RAW bursts. Both support native-resolution (1×) and 2× linear-resolution output, subject to device memory and capture settings.

| | MFSR | LK-R (LK-R Lite) |
|---|---|---|
| Reconstruction | Adaptive spatial kernel fusion | Iterative sensor-model fitting |
| Motion | Regularized continuous flow and soft rejection | Affine and local subpixel refinement |
| GPU | Vulkan | Vulkan |

### MFSR

Based on Wronski et al. (2019), with a Jamy-L-derived steerable-kernel implementation. The Android merge uses noise-adaptive Wronski kernels, continuous motion estimation, smooth robustness sampling and soft motion rejection. Colour-difference reconstruction helps suppress Bayer zipper artifacts; optional two-band reconstruction and native-resolution retexturing provide additional detail controls. The desktop CLI exposes additional experimental reconstruction variants; KernelNet has been removed.

[Android implementation](app/src/main/java/com/matthew/rawlens/MfsrMerge.kt) · [Desktop MFSR CLI](tools/sr-pipeline/README.md)

### LK-R (LK-R Lite)

Inspired by Lucas–Kanade Reloaded (Lecouat, Ponce and Mairal, ICCV 2021). RawLens uses its own standalone, mobile-oriented Vulkan solver rather than the earlier full LK-R engine. It fits an RGB image to the RAW measurements using a sensor forward model, affine and local motion refinement, and robust iterative reconstruction. The 2× path supports phase-correlation initialization. Independent zoom controls allow centre-crop reconstruction at 2× while retaining sensor-sized output.

Denoising is separate from the core reconstruction: colour DCT, optional shadow-luma DCT and learned denoising with NPU support are available, as is a no-denoising mode.

[Interactive research comparisons](https://matthew777777.github.io/RawLens/) · [LK-R Lite implementation and CLI](tools/lkr-lite/README.md) · [Android integration](app/src/main/java/com/matthew/rawlens/LkrMerge.kt) · [Original research](https://bruno-31.github.io/lkburst2/index.html)

## Requirements

Android 11 or newer and a camera exposing Camera2 RAW support. GPU video recording requires Android 13 or newer. Lens availability, capture modes and recording performance depend on the device.

RawLens processes media locally, with no accounts, advertising or analytics. GitHub builds offer an optional update check; F-Droid builds disable it. See [Privacy](PRIVACY.md).

## Build from source

Install JDK 27 for the Gradle daemon, Android SDK 37, NDK 27.0.12077973 and CMake 3.22.1. The compilation target is Java 21.

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git
cd RawLens
./gradlew assembleGithubDebug -PfreezeVersion
```

The APK is written to `app/build/outputs/apk/github/debug/`. For an existing checkout, initialize dependencies with `git submodule update --init --recursive`.

See the [development guide](docs/DEVELOPMENT.md) for build options, architecture and release steps, or [F-Droid instructions](docs/fdroid.md) for that distribution.

## Documentation

- [Documentation index](docs/README.md)
- [Current repository state](docs/CURRENT_STATE.md)
- [Desktop super-resolution CLI](tools/sr-pipeline/README.md) and [host tools](tools/README.md)
- [Contributing](CONTRIBUTING.md)

## License

GNU GPL version 3 or later. See [LICENSE](LICENSE), [third-party notices](NOTICE.md) and [research acknowledgements](references/README.md).

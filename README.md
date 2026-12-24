# RawLens

RawLens is an open-source Android camera built around a scene-referred RAW pipeline, with direct exposure controls, RAW photo development, burst merging and video recording.

[Telegram](https://t.me/RawLensDev) · [Download releases](https://github.com/matthew777777/RawLens/releases) · [User guide](docs/user-guide/user-guide.md) · [Changelog](CHANGELOG.md)

## Features

- **RAW photos:** DNG, JPEG, JPEG+DNG, JPEG XL and Ultra HDR, with HGF-U (own network, default) / AMaZE / RCD demosaic, Sigmoid (default), AgX, ACES 2.0 and OpenDRT tone mappers, highlight reconstruction, RAW denoise and B&W photosite mode.
- **Exposure controls:** AUTO, PROGRAM, shutter priority (S), ZSL and MANUAL modes plus a Night mode, learned scene exposure and white balance, ETTR, RAW metering, zebras, false colour and focus peaking.
- **Burst merging:** MFSR v2 (multi-frame super-resolution with a learned guard against false patterns), LK-R Lite v2 (sensor-model fitting from a learned demosaic start, on the GPU), and HDR+; zero-shutter-lag capture, background 50 MP merges and offline merges of saved bursts.
- **RAW Video:** `.craw` recording with audio and motion metadata: CRAW Auto (default), Live and Dense are lossless, CRAW Live VL (codec 6) is visually lossless.
- **Encoded Video:** HEVC (8/10-bit), H.264 and APV 4:2:2 10-bit; Rec.709, S-Log3 / S-Gamut3.Cine, HLG and ACES profiles; DualGreen demosaic, custom LUTs and gyro stabilization.
- **Viewfinder:** histogram / waveform scopes, composition guides, per-lens crop mode (28–75 mm), lens selection, manual controls and optional ISP preview.
- **Lens profiles:** export and import ZIP files with vendor keys and lens settings.

See the [feature and controls reference](docs/FEATURES.md) for details.

## Requirements

Android 10 or newer (API 29) and a camera exposing Camera2 RAW support. GPU video recording requires Android 13 or newer. Lens availability, capture modes and recording performance depend on the device.

RawLens processes media locally, with no accounts, advertising or analytics. GitHub builds offer an optional update check; F-Droid builds disable it. See [Privacy](PRIVACY.md).

## Build from source

Install JDK 27 for the Gradle daemon, Android SDK 37, NDK 30.0.16248370 and CMake 4.4.5. The compilation target is Java 21.

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git
cd RawLens
./gradlew assembleGithubDebug -PfreezeVersion
```

The APK is written to `app/build/outputs/apk/github/debug/`. For an existing checkout, initialize dependencies with `git submodule update --init --recursive`.

See the [development guide](docs/DEVELOPMENT.md) for build options, architecture and release steps, or [F-Droid instructions](docs/fdroid.md) for that distribution.

## Documentation

- [Documentation index](docs/README.md)
- [Multi-frame RAW reconstruction (MFSR and LK-R Lite v2)](docs/BURST_RECONSTRUCTION.md)
- [Current repository state](docs/CURRENT_STATE.md)
- [Desktop super-resolution CLI](tools/merge/sr-pipeline/README.md) and [host tools](tools/README.md)
- [Contributing](CONTRIBUTING.md)

## License

GNU GPL version 3 or later. See [LICENSE](LICENSE), [third-party notices](NOTICE.md) and [research acknowledgements](references/README.md).

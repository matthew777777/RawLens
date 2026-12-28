# RawLens

RawLens is an open-source Android camera with a RAW-first capture and image-processing pipeline.

It captures sensor data, processes single frames or bursts, and develops photos on the device. The processing pipeline includes demosaicing, noise reduction, highlight reconstruction, colour transforms and tone mapping. RawLens also supports encoded video and a separate RAW video format.

## Main features

- **RAW capture:** DNG output, manual exposure and focus controls, zero-shutter-lag capture and configurable bursts.
- **Burst reconstruction:** HDR+, MFSR v2 and LK-R v2 combine multiple frames to reduce noise or recover detail.
- **RAW development:** HGF-U, AMaZE and RCD demosaicing; AgX, ACES 2.0, OpenDRT and Sigmoid tone mapping; custom LUTs and local tone mapping.
- **Exposure tools:** raw-data histogram and waveform, zebras, false colour and metering overlays.
- **Photo formats:** DNG, JPEG, JPEG XL and Ultra HDR, subject to device and Android support.
- **Video:** HEVC, H.264, APV and CineForm, as well as RAW recording to the `.craw` format.

RawLens is free software. It has no ads, accounts or tracking. Photos are processed and stored on the device.

[Download](https://github.com/matthew777777/RawLens/releases) · [User guide](docs/user-guide/user-guide.md) · [Discussions](https://github.com/matthew777777/RawLens/discussions) · [Telegram group](https://t.me/RawLensDev) · [What's new](CHANGELOG.md)

## Photo capture

RawLens supports automatic exposure, program mode, shutter priority and manual exposure. Zero-shutter-lag capture keeps a configurable number of RAW frames in memory, subject to the limits imposed by the device. Night mode captures a sequence for merging. Panorama mode combines multiple RAW shots.

Output options include DNG, JPEG, JPEG XL and Ultra HDR. Some formats and resolutions require specific Android versions or device capabilities.

## Burst reconstruction

A burst can be processed with one of three methods:

- **HDR+:** combines frames to reduce noise.
- **MFSR v2:** reconstructs detail and reduces noise, with normal-size and 2× output options.
- **LK-R v2:** combines alignment and reconstruction, with selectable output scaling and additional highlight-recovery options.

You can also save a burst as a `.craw` file and process it later. Results depend on the source frames, camera pipeline and device.

## Photo development

The RAW development pipeline offers HGF-U, AMaZE and RCD demosaicing; several tone-mapping operators; white-balance and colour controls; custom `.cube` LUTs; noise reduction; sharpening; and highlight reconstruction.

The [feature list](docs/FEATURES.md) records the available options and known constraints.

## Video

RawLens records encoded video using supported device codecs, including HEVC and H.264. APV and CineForm availability depends on the Android version and device encoder. Video profiles include Rec.709, S-Log3 and HLG.

RAW video is recorded separately in the open `.craw` format. See the [feature list](docs/FEATURES.md) and [user guide](docs/user-guide/user-guide.md) for format and recording details.

## Device support

RawLens requires Android 10 or newer and a camera device that exposes RAW sensor output through Android Camera2. Encoded video features require Android 13 or newer. Individual lenses, resolutions, frame rates, codecs and manual controls vary by manufacturer and device.

If a lens or feature is unavailable, check the device-specific notes or ask in [Discussions](https://github.com/matthew777777/RawLens/discussions).

## Installing

Download the APK from the [releases page](https://github.com/matthew777777/RawLens/releases) and install it on your phone. The GitHub build can check for updates if you allow it. The F-Droid build leaves update handling to F-Droid and does not connect to the network. See the [privacy page](PRIVACY.md) for details.

For automatic updates from GitHub, add `https://github.com/matthew777777/RawLens` to [Obtainium](https://github.com/ImranR98/Obtainium). Choose the APK variant that matches your device architecture.

## Building from source

Install JDK 27, Android SDK 37, NDK 30.0.16248370 and CMake 4.4.5. Then run:

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git
cd RawLens
./gradlew assembleGithubDebug -PfreezeVersion
```

The APK is written to `app/build/outputs/apk/github/debug/`. If you cloned the repository without submodules, initialise them with:

```bash
git submodule update --init --recursive
```

The [development guide](docs/DEVELOPMENT.md) describes the project structure, build variants, tests and release process. See [Contributing](CONTRIBUTING.md) before submitting a change. The [documentation index](docs/README.md) lists the remaining guides and engineering notes.

## Licence and acknowledgements

RawLens is free software under the GNU General Public License, version 3 or later. The project uses and adapts work from other projects and published research. See [NOTICE.md](NOTICE.md) and the [research and references index](references/README.md) for acknowledgements and source material.

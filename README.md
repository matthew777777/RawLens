# RawLens

**Redefining photography and videography on Android.**

RawLens is an open-source camera built around its own scene-referred RAW pipeline. Every photo starts with the pure sensor data, and RawLens does the rest: burst merging, learned demosaic, highlight recovery and film-like tone mapping, all running on your phone.

- **Burst merging from the research labs.** LK-R v2, MFSR v2 and HDR+ turn a burst into one photo with more detail and less noise.
- **A darkroom under your thumb.** AgX, ACES 2.0, OpenDRT and Sigmoid, your own LUTs and local tone mapping, with a live preview.
- **Serious video.** Lossless RAW video, plus APV, CineForm and HEVC in 10-bit, with log profiles and stabilization.
- **Full control.** Manual exposure, focus peaking, and scopes and zebras that read the sensor itself.

Free and open source. No ads, no accounts, no tracking. Your photos stay on your phone.

[Download](https://github.com/matthew777777/RawLens/releases) · [User guide](docs/user-guide/user-guide.md) · [Discussions](https://github.com/matthew777777/RawLens/discussions) · [Telegram group](https://t.me/RawLensDev) · [What's new](CHANGELOG.md)

## What you can do with it

**Take photos your way.** Let the app choose the exposure, set only the shutter time, or control everything yourself. Night mode takes a series of photos and merges them. Panorama joins several raw shots into one wide picture.

**Save the file you need.** DNG for editing, JPEG for sharing, JPEG XL or Ultra HDR if your screen and apps support them.

**Get more from a small sensor.** RawLens can merge a burst into one photo with less noise and more detail. There are three methods: HDR+, MFSR v2 and LK-R v2. You can also save the burst and merge it later.

**Choose the look.** Four tone mappers (Sigmoid, AgX, ACES 2.0 and OpenDRT), your own LUTs, black and white made directly from the sensor data, and frames with the camera settings.

**Judge exposure properly.** Histogram, waveform, zebras and false colour read the raw sensor data instead of the picture on the screen.

**Record video.** HEVC, H.264, APV or CineForm, in a ready-to-share or a flat log profile, with stabilization. Or record raw video in the open `.craw` format.

The [feature list](docs/FEATURES.md) has every option and its limits.

## Will it work on my phone?

You need Android 10 or newer and a phone that lets apps read raw data from the camera. Many phones do, but some allow it only for certain lenses. RawLens checks this the first time it starts. Encoded video needs Android 13.

How many lenses you get, whether 50 MP works and how fast video can go depends on the phone maker. If something is missing on your phone, ask in [Discussions](https://github.com/matthew777777/RawLens/discussions) or the Telegram group; there is often a way.

## Installing

Download the APK from the [releases page](https://github.com/matthew777777/RawLens/releases) and open it on your phone. This version can check for updates if you allow it. The F-Droid version leaves updates to F-Droid and never goes online. The [privacy page](PRIVACY.md) explains exactly what the app does with your data.

Prefer automatic updates from GitHub? Add `https://github.com/matthew777777/RawLens` to [Obtainium](https://github.com/ImranR98/Obtainium). If it asks which file you want, take `arm64-v8a`; it fits almost every phone.

## Building it yourself

Install JDK 27, Android SDK 37, NDK 30.0.16248370 and CMake 4.4.5. Then:

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git
cd RawLens
./gradlew assembleGithubDebug -PfreezeVersion
```

The APK appears in `app/build/outputs/apk/github/debug/`. If you cloned without submodules, run `git submodule update --init --recursive` first.

The [development guide](docs/DEVELOPMENT.md) explains how the code is organised, and [Contributing](CONTRIBUTING.md) how to send a change. All other documents are listed in the [documentation index](docs/README.md).

## Licence

RawLens is free software under the GNU General Public License, version 3 or later. It builds on the work of many other projects. They are credited in [NOTICE.md](NOTICE.md) and in the [list of research and references](references/README.md).

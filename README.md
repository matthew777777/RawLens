# RawLens
<img width="1920" height="1080" alt="12-end-screen-landscape" src="https://github.com/user-attachments/assets/7b791204-84d4-4e93-b8a7-0e2b7f52f3c1" />

RawLens is a free, open-source camera for Android. It works from the raw data of the sensor, before the phone sharpens and brightens it for you. You can save that data as a DNG, let RawLens turn it into a finished photo on the phone, or do both with one press.

Free and open source. No ads, no accounts, no tracking. Your photos stay on your phone.

[Download](https://github.com/matthew777777/RawLens/releases) · [User guide](docs/user-guide/user-guide.md) · [Discussions](https://github.com/matthew777777/RawLens/discussions) · [Telegram group](https://t.me/RawLensDev) · [What's new](CHANGELOG.md)

## Will it work on my phone?

You need Android 10 or newer, and a phone that lets apps read raw data from the camera. Many phones do, but some allow it only for certain lenses. RawLens checks this the first time it starts. Encoded video needs Android 13 or newer.

What you get after that depends on the phone maker: which lenses appear, whether a 50 MP mode works, how fast video can go. If a lens you expect is missing, ask in [Discussions](https://github.com/matthew777777/RawLens/discussions) or the Telegram group. There is often a way to get it working.

## Photos

Let the app choose the exposure in AUTO, set only the shutter time in S, or control everything yourself in MANUAL. Night mode takes a series of photos and merges them. Panorama joins raw shots taken on guide dots, on the back camera and on 64-bit phones only.

Zero shutter lag keeps 1 to 59 raw frames in memory (16 unless you change it; the phone may allow fewer), so the photo you asked for is already there when you press the button.

There are three ways to merge a burst into one photo with less noise or more detail. HDR+ measures noise and movement itself, so there is no strength to set. MFSR v2 gives more detail at normal size or 2×, and needs a 64-bit phone. LK-R v2 gives more detail at 1×, 1.5× or 2×, with highlight rebuilding and optional HDR brackets. You can also save the burst as a `.craw` file and merge it later, with any method.

Developing happens on the phone: HGF-U (the default, a small neural network), AMaZE or RCD demosaicing; Sigmoid (the default), AgX, ACES 2.0 or OpenDRT tone mapping; your own `.cube` LUTs and local tone mapping, with a live preview. The histogram, waveform, zebras and false colour read the raw sensor data, not the picture on the screen.

Save a DNG for editing, a JPEG for sharing, or JPEG XL and Ultra HDR if your phone and apps support them. Ultra HDR needs Android 14 or newer. The [feature list](docs/FEATURES.md) has every option and its limits.

## Video

Encoded Video makes a normal MP4 you can share: HEVC (the default, small files), H.264, and APV or CineForm for editing where the phone's encoder supports them. The phone's own APV encoder needs Android 16. Profiles are Rec.709, which looks finished, S-Log3, which looks flat and grey until you grade it, and HLG.

RAW Video is separate. It saves the raw data of every frame as a `.craw` file. The files are very large and you need desktop software to develop them. CRAW Auto chooses Live or Dense for each recording; both are lossless. Live VL makes smaller files and is visually lossless.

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

The [development guide](docs/DEVELOPMENT.md) explains how the code is organised, how to test, and how a release is made. [Contributing](CONTRIBUTING.md) says what to check before you send a change. All other documents are listed in the [documentation index](docs/README.md).

## Licence

RawLens is free software under the GNU General Public License, version 3 or later. It builds on the work of many other projects. They are credited in [NOTICE.md](NOTICE.md) and in the [list of research and references](references/README.md).

# Development guide

This guide takes you from a fresh copy of the code to a tested build. Read [how the app is put together](CURRENT_STATE.md) first if you want the big picture.

## What you need

| Tool | Version |
|---|---|
| JDK | 27 runs Gradle; the app itself is compiled for Java 21 |
| Android SDK | 37 |
| NDK | 30.0.16248370 |
| CMake | 4.4.5 |
| Python | 3, for scripts that run during the build |

Gradle 9.9.4, the Android plugin 9.5.3 and Kotlin 2.5.0 are downloaded for you.

You can build and run the unit tests without a phone. To work on the camera you need a real one that offers raw data. The app runs on Android 10 (API 29) and newer.

## Build

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git
cd RawLens
./gradlew assembleGithubDebug -PfreezeVersion
```

The APK is in `app/build/outputs/apk/github/debug/`. If you already have a copy without submodules, run `git submodule update --init --recursive`.

The first build takes a while, because it also compiles the native libraries and shaders.

| Option | What it does |
|---|---|
| `-PfreezeVersion` | Keeps the version number. Without it, every build raises the number in `app/version.properties` |
| `-Parm64Only` | Builds only for 64-bit ARM phones, which is quicker for testing |
| `-PdisableJxl` | Leaves out JPEG XL, for quicker or offline builds |
| `-PjxlSourceDir=<folder>` | Uses your own copy of libjxl |

There are two editions. `github` can check for updates. `fdroid` is built only from source and never uses the internet; see [Building for F-Droid](fdroid.md).

## Test

```bash
./gradlew :app:testGithubDebugUnitTest -PfreezeVersion     # app logic, no phone needed
./gradlew :tools:sr-pipeline:test                          # the desktop merge tool
```

On a brand-new copy, run the app tests twice. The first run builds a helper library that a few DNG tests need, and only the second run finds it.

Tests in `app/src/androidTest` need a connected phone. After a change to the camera, GPU code or video, also try these by hand: AUTO, PROGRAM and MANUAL photos, a burst, ZSL if the phone has it, and both kinds of video.

## Source layout

The Kotlin code is in `app/src/main/java/com/matthew/rawlens/`, with one folder for each area. The
folders are only there to help you find things: every file has the same package,
`com.matthew.rawlens`. Put a test in the same folder as the class it tests.

| Folder | Contents |
|---|---|
| `app/` | activities, start-up, updates, logging |
| `burst/` | burst queue, ZSL ring, sidecars |
| `camera/` | Camera2 session, stream plan, RAW formats, still capture |
| `color/` | white balance, colour matrices, B&W |
| `craw/` | `.craw` container |
| `demosaic/` | AMaZE, RCD, HGF, quad preparation |
| `denoise/` | noise model, RAW denoisers, hot pixels |
| `develop/` | RAW to JPEG / JPEG XL / Ultra HDR, develop queue |
| `dng/` | DNG writers and importer |
| `exposure/` | metering, PROGRAM, ETTR, flash, night exposure |
| `focus/` | autofocus, faces, peaking |
| `gpu/` | shared Vulkan helpers |
| `highlights/` | highlight reconstruction |
| `lapis/` | one phone's root sensor modes |
| `lens/` | lens list, profiles, vendor keys, high-resolution modes |
| `location/` | GPS |
| `merge/` | merge queue and brackets; `hdrplus/`, `lkr/`, `mfsr/` per engine |
| `panorama/` | RAW panorama |
| `probe/` | hidden sensor mode scan |
| `scopes/` | histogram and waveform |
| `settings/` | settings pages |
| `stabilization/` | gyro and picture stabilization |
| `tone/` | tone mappers, LTM, LUTs, sliders |
| `ui/` | camera screen controls |
| `video/` | RAW and encoded recording; `encoder/`, `ui/` |
| `viewfinder/` | live RAW preview |

The two `Lapis*.java` files stay beside the folders because the Kotlin compiler finds Java sources by
package path.

Native code in `app/src/main/cpp/` follows the same idea: one folder per library or engine, with
shared helpers in `common/`. Engines that also run on a desktop live under [`tools/`](../tools/README.md).

## Where to start reading

| If you want to change | Start with |
|---|---|
| The camera screen | `app/MainActivity.kt`, then `ui/` |
| A settings page | `settings/`, one file for each page |
| How the camera is opened | `camera/RawCameraController.kt`, `camera/SessionLadder.kt` |
| Automatic exposure | `exposure/ProgramAeLoop.kt`, `exposure/EttrLoop.kt`, `exposure/NightExposure.kt` |
| How a photo is developed | `develop/RawDevelopmentCoordinator.kt` |
| DNG files | `dng/DngSaver.kt`, `dng/TinyDngImageWriter.kt` |
| Burst merging | `merge/BurstMergeRunner.kt`, then `merge/hdrplus/`, `merge/mfsr/` or `merge/lkr/` |
| RAW Video | `video/RawVideoRecorder.kt`, `craw/CrawWriter.kt` |
| Encoded Video | `video/EncodedVideoRecorder.kt` |
| Texts and translations | [Translating RawLens](../tools/i18n/README.md) |

The merges also run on a computer, which is the fastest way to try an idea: see [tools](../tools/README.md).

Two libraries are kept as copies in this repository. DNG files are written by TinyDNG ([details](tinydng-integration.md)). The `.craw` code comes from Cinematic RAW Studio and is refreshed with `tools/video/sync_craw.sh`.

## Making a release

1. Set `VERSION_NAME` and `VERSION_CODE` in `app/version.properties`. Use `-PfreezeVersion` from now on.
2. Update `CHANGELOG.md`, the release notes and `fastlane/metadata/android/en-US/changelogs/<VERSION_CODE>.txt`. Check that they describe what is really in the build.
3. Run `./gradlew clean test assembleGithubDebug assembleFdroidRelease` and try the app on at least one phone.
4. Build with `./gradlew assembleGithubRelease -PfreezeVersion` and sign it with your own key. Never commit a key or password.
5. Tag the exact commit you built, for example `3.0.0`.
6. Publish the APK, its checksum, the R8 mapping file, the release notes and the source together. [Source code for releases](release-source.md) explains what the licence asks for.

## License and acknowledgements

RawLens is licensed under the GNU General Public License, version 3 or later. See [LICENSE](../LICENSE).

RawLens ports or follows published work from libcamera (PROGRAM AGC), Magic Lantern (ETTR, RAW zebras), Open Camera (flash precapture), darktable (inpaint-opposed highlights, JPEG XL export options), RawTherapee (AMaZE), the Wronski et al. / IPOL MFSR reference, Stephen Hill's BakingLab ACES fit, Sony's S-Log3 / S-Gamut3.Cine specification, and Cinematic RAW Studio (`.craw`).

RAW ZSL lifecycle research also used PhotonCamera's pinned `dev` source as a reference, especially its continuous RAW ownership and request-transition draining patterns. RawLens's PROGRAM shutter-first exposure policy acknowledges the related work in commit [`5bb9cf4`](https://github.com/eszdman/PhotonCamera/commit/5bb9cf47fa9313abb00f1eb594b647e0553fd866), authored by `matthew777777`. PhotonCamera is distributed under the GNU GPL. See [NOTICE.md](../NOTICE.md) and [references/README.md](../references/README.md) for attribution and the exact reference revisions.

RawLens is an independent project and is not endorsed by camera manufacturers, Sony, Adobe, or the PhotonCamera maintainers.

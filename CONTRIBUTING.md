# Contributing to RawLens

> See [current repository state](docs/CURRENT_STATE.md) for app integration, current merge names, build requirements and the scope of historical evidence.

Thank you for helping improve RawLens. By submitting a contribution, you agree that it may be distributed under the project's GPL-3.0-or-later license.

## Development setup

Use JDK 27 for the pinned Gradle daemon (Java 21 compilation target) and install Android SDK 37, NDK 27.0.12077973 and CMake 3.22.1. Check out the libjxl submodule, then build from the repository root:

```bash
git submodule update --init --recursive
./gradlew assembleGithubDebug -PfreezeVersion
```

Camera behavior varies significantly across Android devices, so camera-pipeline changes should also be tested on physical RAW-capable hardware.

The current activity is portrait-locked in the source manifest. Preview and control positioning still account for sensor/display rotation, but contributions should not assume that the activity can rotate into a separate landscape layout.

The app currently supports AUTO, PROGRAM (libcamera AGC port), shutter priority, ZSL, MANUAL and Night exposure modes with ETTR and Active D-Lighting; single-frame and six-frame forward capture; optional 1–59-frame ZSL output targeting up to 30 FPS; MFSR (SABRE 2.0), LK-R, HDR+, HDR bracket, background 50 MP and offline burst merges; JPEG, JPEG XL, Ultra HDR and (optionally JXL-compressed) DNG output; `.craw` RAW video (codecs 3, 5 and 6) and Encoded Video (HEVC, H.264, APV) with user LUTs; GPU RAW denoise and learned LK-R denoise; per-lens PROGRAM AE profiles and vendor keys; and per-camera DNG metadata overrides. Changes to these behaviors should update current-state documentation and include the relevant fallback behavior.

## Pull requests

- Keep changes focused and explain the user-visible behavior.
- Preserve existing copyright, attribution, and SPDX notices.
- Identify copied or adapted third-party code and confirm that its license is GPLv3-compatible.
- Update all affected project documentation (`README.md`, `CHANGELOG.md`, `PRIVACY.md`, `NOTICE.md`, and `references/README.md`) when behavior, requirements, data handling, or research references change.
- Do not commit keystores, signing passwords, local SDK paths, captured DNG files, or device logs containing personal data.
- Include device model, Android version, Camera2 ID, and reproduction steps for camera-specific fixes.

## Commit and release hygiene

A released APK must correspond to a reproducible source tag. Build scripts and other material required to produce the application are part of the GPL Corresponding Source and should remain in the repository.

Keep current behavior in [docs/CURRENT_STATE.md](docs/CURRENT_STATE.md) and the user-facing guides. Preserve dated research and release evidence as history. Do not put the current generated app version in the README; use `app/version.properties` and release metadata. Documentation-only changes do not require an APK build.

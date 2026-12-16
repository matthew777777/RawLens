# F-Droid submission guide

> See [current repository state](CURRENT_STATE.md) for app integration, current merge names, build requirements and the scope of historical evidence.

RawLens is prepared for inclusion in the official F-Droid catalog
(`f-droid.org`). This file is the checklist, the build recipe, and the
step-by-step submission process.

## What the F-Droid build is

The F-Droid build is the `fdroid` product flavor (dimension `distribution`;
`github` is the default flavor). `./gradlew :app:assembleFdroidRelease`
produces a **source-only** build:

- The Halide `.a` archives and other prebuilt native code are not used
  (`-DRAWLENS_PREBUILT_NATIVE=OFF`, set by the flavor). ncnn is no longer part
  of RawLens.
- LiteRT (the LK-R UNet on the NPU) and the Hexagon QNN downloader are
  `github`-only dependencies (`githubImplementation`, `src/githubqnn`), so the
  F-Droid build contains no Google AI Edge libraries.
- JPEG XL is built from the `third_party/libjxl` git submodule (libjxl
  v0.12.0, BSD-3-Clause), so the recipe needs `submodules: true`; no
  configure-time download is involved.
- The Halide AOT `.a` filters are ignored. `rawLensBgu` is built from the
  portable C++ BGU filters instead (`bgu_cpu.cpp`, Halide parity checked by
  `tools/gpu/halide/check_bgu_cpu.sh`), so the BGU viewfinder works there too.
  `rawLensHdrMeter` and `rawLensScopeMeter` are not built; the HDR/scope
  meters use their Kotlin fallbacks.
- The in-app GitHub update check is compiled out (`BuildConfig.ENABLE_UPDATE_CHECK
  == false` in the fdroid flavor); Settings → About shows no updater UI. Its
  `INTERNET` and `REQUEST_INSTALL_PACKAGES` permissions and its
  `FileProvider` are declared only in `app/src/github/AndroidManifest.xml`,
  so they never enter the fdroid manifest; the `checkFdroidPermissions` task
  fails the build if they ever do. The fdroid APK requests no network access.
- Any requested `fdroid` task freezes the version from
  `app/version.properties` (no auto-bump), so the built APK matches the
  tagged release, and disables ABI splits, so exactly one universal APK lands
  in `app/build/outputs/apk/fdroid/release/` (fdroidserver rejects more).
- Only `arm64-v8a` + `armeabi-v7a` are packaged; the x86/x86_64 emulator
  ABIs stay local-only.

Everything else (capture, DNG / JPEG / JPEG XL output, HDR+, MFSR, RAW
denoise, RAW and Encoded Video) is the same as the GitHub build. The only
build-time downloads are Maven Central / Google Maven artifacts and the
pinned libjpeg-turbo source tarball (SHA-256 verified in CMake).

## Pre-submission checklist

1. Commit everything, including `app/version.properties` (F-Droid reads the
   version from it) and the `third_party/libjxl` submodule pointer.
2. Make sure the tagged tree builds from a clean clone with submodules (clone to /tmp and run
   the command above).
3. Tag the release with a plain version tag matching `VERSION_NAME`, e.g.
   `2.4.69` (the in-app updater and F-Droid auto-update both expect this
   scheme; never reuse or move a tag after pushing).
4. Push the tag. `UpdateCheckMode: Tags` picks up future releases
   automatically once the metadata below is merged.
5. Optional but recommended: add phone screenshots under
   `fastlane/metadata/android/en-US/images/phoneScreenshots/` (F-Droid shows
   them on the listing page). Also add a per-release changelog file
   `fastlane/metadata/android/en-US/changelogs/<VERSION_CODE>.txt` — the
   filename must equal the tagged `VERSION_CODE`.
## fdroiddata recipe

File: `metadata/com.matthew.rawlens.yml` in a fork of
`https://gitlab.com/fdroid/fdroiddata`. `commit` is the full hash the
release tag points to on GitHub (`git ls-remote --tags origin 2.4.69`; never
the local tag). This is the recipe in the open merge request
[!60393](https://gitlab.com/fdroid/fdroiddata/-/merge_requests/60393)
(2.4.69, still waiting for review). `Binaries:` and
`AllowedAPKSigningKeys:` are added back after the signed reference APK is
uploaded (see the last section):

```yaml
Categories:
  - Camera
License: GPL-3.0-or-later
AuthorName: matthew777777
SourceCode: https://github.com/matthew777777/RawLens
IssueTracker: https://github.com/matthew777777/RawLens/issues
Changelog: https://github.com/matthew777777/RawLens/releases

AutoName: RawLens

RepoType: git
Repo: https://github.com/matthew777777/RawLens.git

Builds:
  - versionName: 2.4.69
    versionCode: 2469
    commit: 4573dae51c493952c29f5b1179714c912b662f74
    timeout: 10800
    subdir: app
    submodules: true
    gradle:
      - fdroid
    scanignore:
      - app/src/main/assets/models
      - tools/merge/lkr-lite/src/main/resources/prior
    scandelete:
      - app/src
      - python
      - tools
      - third_party
    ndk: 27.0.12077973

AutoUpdateMode: Version
UpdateCheckMode: Tags
UpdateCheckData: app/version.properties|VERSION_CODE=(\d+)|.|VERSION_NAME=(.+)
CurrentVersion: 2.4.69
CurrentVersionCode: 2469
```

`gradle: [fdroid]` makes fdroidserver run `assembleFdroidRelease`; with
`subdir: app` and no `output` it picks the single APK from
`app/build/outputs/apk/fdroid/release/`. Verify recipe changes with
`fdroid rewritemeta`, `fdroid lint` and `fdroid scanner` before pushing.
Every `scandelete` / `scanignore` entry must match something the scanner
flags as an error: unused entries fail the F-Droid build (scanner warnings,
such as lcms's `.icc` test profiles, do not count).

What the scan entries are:

- `scanignore` (shipped, loaded at runtime): trained network weights (data,
  not code) in `app/src/main/assets/models` (LK-R UNet and rejection net) and
  the LK-R Lite prior under `tools/merge/lkr-lite`.
- `scandelete`: binaries the scanner flags under `app/src`, `python`, `tools`
  and `third_party` that the fdroid build does not need (prebuilt archives,
  test fixtures, training data, libjxl / brotli test corpora).

Notes for reviewers (also useful in the merge-request description):

- License is GPL-3.0-or-later (`LICENSE`); third-party notices in `NOTICE.md`.
- No proprietary dependencies: AndroidX + JUnit/Mockito only; no Play
  Services, Firebase, ads, or analytics.
- The GitHub updater exists only in the `github` flavor; the `fdroid` APK
  has no `INTERNET` permission, so no network Anti-Feature applies.

## Submission steps

The actual submission needs a GitLab account, so it is a manual step:

1. Create an account at `https://gitlab.com` if needed.
2. **Fast path (recommended):** fork `fdroid/fdroiddata`, add the file above
   as `metadata/com.matthew.rawlens.yml`, push, and open a merge request
   against `fdroid/fdroiddata@master`. Title it `New App: RawLens`.
3. **Slow path:** file a "Request For Packaging" issue at
   `https://gitlab.com/fdroid/fdroiddata/-/issues` (template: RFP) with the
   SourceCode URL. A maintainer writes the metadata instead — this can take
   much longer.
4. A maintainer reviews, runs a test build, and merges. Expect questions and
   a wait of days to weeks. The F-Droid client shows the app after the next
   index update once merged.

After merge, each new version tag with a bumped `VERSION_CODE` in
`app/version.properties` is picked up automatically (`AutoUpdateMode:
Version`). Keep `fastlane/.../changelogs/<VERSION_CODE>.txt` current so the
listing shows release notes.

## Local verification

```bash
git clone --recurse-submodules https://github.com/matthew777777/RawLens.git /tmp/rawlens-fdroid
cd /tmp/rawlens-fdroid
git checkout 2.4.69  # the release tag
git submodule update --init --recursive
./gradlew :app:assembleFdroidRelease
```

Expected: exactly one APK, `app/build/outputs/apk/fdroid/release/RawLens-2.4.69-release.apk`,
with `versionCode` equal to the tagged `VERSION_CODE`, no `INTERNET` /
`REQUEST_INSTALL_PACKAGES` permission, `librawLensBgu.so` present (C++ filters),
no `rawLensHdrMeter` / `rawLensScopeMeter` `.so` files and no LiteRT libraries.
`aapt2 dump badging` on the APK confirms the versions and permissions.

## Reproducible build (Binaries: / AllowedAPKSigningKeys:)

The recipe can list our signed APK so F-Droid publishes it with our
signature (`AllowedAPKSigningKeys: cf7fbdb8…a769`). F-Droid then rebuilds
from source and requires the APK to match ours byte for byte apart from the
signature. 2.4.65 failed this because the reference was built on macOS
from the full tree:

- fdroidserver's scanner deletes `.gz` archives and `.bin` files before
  building. The ACES tables are therefore stored raw
  (`app/src/main/resources/aces2/*.rgb`; before 2.4.66 F-Droid builds
  shipped **without** them), and the Lapis root hooks live in the github
  flavor (`app/src/github/assets/device-profiles/`), since root mode is not
  part of the F-Droid build.
- The NDK's macOS and Linux host compilers are different builds (even
  `glslc` reports `ndk-r27-rc1` vs `ndk-r26c`), so native libraries never
  match across hosts. CMake maps the repo and NDK paths out of the
  binaries (`-ffile-prefix-map`), but the host compiler difference stays.

So the reference APK is **F-Droid's own build**, signed by us:

1. Tag and push the release, then open or update the fdroiddata MR
   **without** the `Binaries:` line. CI builds the unsigned APK.
2. `RAWLENS_KEYSTORE=… RAWLENS_KEY_ALIAS=… tools/release/fdroid/sign-reference.sh <job id> <versionName> <versionCode>`
   (job id of the MR's "fdroid build" job). It signs the artifact
   unchanged (v2 only) and checks the certificate.
3. `gh release upload <tag> RawLens-<v>-fdroid.apk --clobber`, then add
   `Binaries:` + `AllowedAPKSigningKeys:` to the recipe. The next CI run
   compares against it.

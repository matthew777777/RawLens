# DNG files and TinyDNG

RawLens writes its DNG files with [TinyDNG](https://github.com/matthew777777/tinydng), a small library in C. This page is for people who work on that part of the app: who does what, how pixels reach the file, and which details are easy to get wrong.

TinyDNG is the default. **AUTO** in the settings tries Android's own writer first and uses TinyDNG if that fails. Choosing JPEG XL compression always uses TinyDNG.

## Who does what

- **RawLens** turns the camera's information into DNG values: colour matrices, black and white levels, crop, orientation and lens shading.
- **TinyDNG** takes care of the file itself: layout, tags, offsets and compression.

A copy of TinyDNG is in `app/src/main/cpp/deps/tinydng/`, so the build downloads nothing. Its 13 shared files match TinyDNG commit `4df281b`, with one addition described below. `UPSTREAM.json` lists the checksums of the older starting point, `1f18169`, and `rawlens.patch` leads from there to the current files.

The addition: when reading a DNG, black levels are also kept as exact fractions in `raw.black_level_precise`, one for each cell of the colour pattern. Rounding them gave dark shadows a magenta tint in merges.

TinyDNG refuses bad input instead of guessing. It accepts up to 64 main tags, 256 KiB of extra data and 128 fields in each EXIF or GPS block, and reports an error for wrong lengths, duplicate tags and combinations it doesn't support.

## How pixels get into the file

| Kind of photo | Class | How it is written |
|---|---|---|
| Single photo | `NativeDngWriter` | Rows are packed without changing values. The finished file is built in memory, then saved |
| Merged photo, linear RGB, float | `TinyDngImageWriter` | The header goes first, then the picture strip by strip, so memory use stays low |
| Merged HDR+ with JPEG XL | `TinyDngImageWriter` | Compressed in one step |

If writing fails, the unfinished file is removed. Float and packed files are always saved uncompressed.

## JPEG XL inside DNG

JPEG XL needs DNG version 1.7, which TinyDNG sets by itself. Compression is lossless, with effort 3. RawLens hands over ordinary 16-bit pixels; no compressed copy is needed. TinyDNG can write these files but not read them back.

The app builds libjxl from the `third_party/libjxl` submodule, version 0.13.0. Use `-PjxlSourceDir=<folder>` for another copy, or `-PdisableJxl` to leave it out. Without it, all other DNG files still work.

On a computer, `tools/dng/build_dng_native.sh` looks for libjxl 0.8 or newer with pkg-config. Set `PKG_CONFIG_PATH` if yours is in an unusual place.

## Details that are easy to get wrong

**Colour matrices.** Camera2 returns them column by column, TIFF wants them row by row, so they are turned around. Values typed by the user in the lens settings are already in DNG order and must not be turned.

**Noise profile.** DNG wants six numbers, two each for red, green and blue. Camera2 gives eight, because it counts green twice. The green pair with the steeper slope is used, as [Android does](https://android.googlesource.com/platform/frameworks/base/+/3542f7d/core/jni/android_hardware_camera2_DngCreator.cpp). The numbers describe a signal from 0 to 1, so they are not scaled to 16 bits. Impossible values are left out, and nothing is invented when the camera reports none.

**Lens shading.** It is stored as four gain maps, one for each colour cell. Their positions count from the active area of the sensor, and the last row and column are not included. An odd offset swaps the two greens. If the camera has already corrected the shading, no map is written; otherwise it would be corrected twice.

## Checking a change

```sh
./gradlew :app:testGithubDebugUnitTest \
  --tests 'com.matthew.rawlens.NativeJxlDngWriterTest' \
  --tests 'com.matthew.rawlens.LinearRgbDngWriterTest' \
  --tests 'com.matthew.rawlens.FloatCfaDngWriterTest' \
  --tests 'com.matthew.rawlens.HdrPlusDngWriterTest' \
  --tests 'com.matthew.rawlens.GpsDngWriterTest' \
  --tests 'com.matthew.rawlens.DngCompressionTest' \
  --tests 'com.matthew.rawlens.DngExifDirectoryTest' \
  --tests 'com.matthew.rawlens.TinyDngMetadataTest'
python3 tools/dng/verify_tinydng.py
```

`NativeJxlDngWriterTest` needs libjxl on your computer and is skipped without it.

These tests prove that the files are correct. They don't show how a photo looks in Lightroom or darktable, or whether saving works on a phone, so open a real photo in an editor after bigger changes.

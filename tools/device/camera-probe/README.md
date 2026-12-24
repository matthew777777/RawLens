# RawLens Probe

A small separate app that looks for hidden camera modes on any phone, with or without root,
and saves two ZIPs. It installs beside RawLens as `com.matthew.rawlens.probe` and has no internet permission.

```bash
./gradlew :tools:camera-probe:assembleRelease
adb install -r tools/device/camera-probe/build/outputs/apk/release/camera-probe-release.apk
```

Press **Run**, keep the app on screen and leave the lens uncovered: a black frame counts as no picture.

1. **Camera2 scan:** every camera id from 0 to 200 plus physical ids. Vendor tags are also read by name when the
   camera does not list them, and by number through the NDK, so hidden RAW sizes and mode tables show up without root.
2. **System:** hardware, GPU, codecs, camera apps, readable camera files, Camera2 extensions, old Camera API parameters.
3. **Root scan**, when `su` answers: kernel sensor drivers, `dumpsys media.camera`, sensor modules, camera files on every
   partition, calibration (EEPROM) files, camera nodes of the device tree, camera lines of the kernel log.
   It only reads. KernelSU and APatch hide `su` until the app is allowed in their manager.
4. **Tests on each open camera:** vendor defaults of the request templates, stream combinations (hidden sizes included),
   vendor keys in live results, RAW buffer layout and real bit depth, how many RAW / RAW10 / YUV frames can be held and
   the frame rate meanwhile. Never more than 60 buffers or half of the free memory.
5. **Probe:** opens the camera with each no-root route and checks the size, picture, code range, frame rate and reported
   mode. Without a mode table, mode numbers 0 to 23 are tried blindly on phones that accept one.
   Root-only switches are listed in the report and never applied.

Saved in `Download/RawLens/probe/`:

| File | What |
|---|---|
| `<phone>-<time>-logs.zip` | Console, report, probe results, one text file per camera, root scan files |
| `<phone>-<time>-lens-profile.zip` | Lenses that worked, for RawLens's lens profile import. When nothing was proven, unconfirmed lenses marked `?`. Missing when no route answered |

Importing a lens profile **replaces** the current lens setup in RawLens, which then asks to pick lenses again.

The logs ZIP describes one phone in detail: build fingerprint, camera calibration data and kernel log lines. It holds no
photos and no full property list (serial numbers).

The scan, probe and lens store code is compiled from `app/src/main/java` (`sharedSources` in `build.gradle.kts`).
Keep those files free of `MainActivity`.

## Qualcomm

- With root, `*sensormodule*.bin` files are decoded (`QcomSensorModule`): bit depth, crop, binning and stream count per mode.
  Without root the app tries to read the same files, then falls back to the HAL's `SensorModeTable`.
- A mode with the same size and speed as an earlier one is a candidate too: DCG, zoom-crop and low-noise modes look like that.
- Routes: `current_mode`, `HDRFeatureMode`, `EnableIdealRAW`, `vivo.control.forceSensorMode`,
  the OPLUS engineer key and Xiaomi session type 0x9004. Each is tried only when the phone defines the tag.

## Features asked by key (both makers)

`RootSensorScan.featureCandidates`: DCG from the camera's own `HDRDCGModes` list, LOFIC, low noise, MediaTek sensor HDR and
scenarios, and in-sensor zoom (ISZ) by vendor key, plain zoom or Android 14's CROPPED_RAW stream. DSG has no known key: it is a mode number.

Proof: a 96x72 thumbnail is compared with the normal picture. Showing only its centre = sensor zoom (2x / 4x).
Finer or deeper codes = DCG / DSG or another deep readout. Dark, flat or moving scenes give no answer.

## How a run decides (1.5)

1. Light: waits up to about half a minute for a scene with visible detail, because pictures are the proof.
2. Opening: every camera directly, as the vendor's own `0-5` / `0/5` camera, and as sensor 5 behind camera 0, like RawLens.
   Pixels and Galaxies refuse hidden ids directly; a Motorola Signature gives 50 MP only on the direct id.
3. Routes: skipped when the mode was already reached, the same session was refused, or the request crashed the camera service.
4. Proof: `com.qti.sensorbps.mode_index` in the results (the mode the sensor ran), the same scene as the normal picture for a new
   size, its centre for sensor zoom, finer codes, frame rate. 2x2, 3x3 and 4x4 colour blocks are measured: those need a remosaic.
5. The lens profile holds everything RawLens can use, also full-size photos, photos beside a preview or video stream and Quad (2x2) sensor zoom. Only reported: stream use cases on the live view, bigger colour blocks than 2x2, and zoomed photos without a matching live view.

`ProbeCoverageTest` shows every phone of `DeviceLensProfiles` to the probe as a stranger and checks that its working recipes are
tried. `RAWR_PROFILES=<rawr>/app/src/main/cpp/camera/profiles` does the same with rawr's files (GPL-3.0). Add a recipe there first.

## Speed (1.6)

Consecutive tries share one open camera; it is reopened only after something changed or failed. A stream ends as soon as the
sensor has reported its normal mode for 8 frames. The burst depth tests took most of a run: they now come after the lens
search, and start with 32 held frames, going down only when that is too slow.

## Crashes (1.7)

The app keeps RawLens's own session log (`LogcatFileWriter`, mirrored to Download/RawLens/logs) and its crash handler. Results and the
lens profile are saved after every answer. When a run did not finish, opening the app again exports `...-interrupted-logs.zip` (console,
results, log, Android's exit reasons, native tombstone on Android 12+) and `...-interrupted-lens-profile.zip`. `trying.txt` names the step that
ran; the next run leaves it out until the app is updated. Update over the old version: uninstalling deletes all of this.

## Sizes that restart the phone (1.26)

A Galaxy M35 restarted completely at a guessed 8160x6120 RAW, alone (1.23) and beside a preview (1.24). Guessed sizes are no longer
tried on Samsung cameras that hide their RAW. On any phone, a size that restarted it is left out in every form, also after an update.

## Two ways into one camera (1.25)

A Xiaomi 15 gives RAW alone only through 0/2, and full 50 MP only on camera 2 itself beside a preview. Photos beside a preview are
now tried on the second way, everything else on the first. A lens on a camera that needs the preview says so (`companion`), so
RawLens runs one too.

## Session types and the real sensor mode (1.24)

Some Xiaomi DCG modes give frames only in session type 37379 (0x9203); every other request crashes the camera service. The type is
tried on Xiaomi phones, and with root it is read from the camera software's own log (`/data/vendor/camera/ipadumpfile`), together
with any other type that ran a sensor mode. With root the kernel log is followed during the tests: it names the mode the sensor was
really set to and its features, while the HAL's number can simply repeat the request. A camera that gives RAW both alone and beside a
preview is opened the first way. The camera extensions step stops after 15 s.

A Galaxy restarted completely during 1.23. Buffers are now asked for only as far as memory reaches (12 at most for RAW the phone does
not list), unlisted sizes on such cameras come last, and the console is also written to `<name>-running.txt` in Downloads while the
test runs. After a restart of the whole phone the next run leaves out the step it was in, on every camera.

## Cameras that list no RAW (1.23)

A Galaxy M35 lists no RAW, so the probe tried nothing, while RawLens shoots RAW there. The probe now does the same as RawLens
(`SamsungRawCompatibility` size, reader usage 0x100000), on every brand, and then runs its normal tests on that camera.
A camera that refuses RAW alone (POCO F7 ultra-wide) is tried again with a preview running, and its modes too.

## Half-empty frames (1.21, 1.22)

The Unihertz Titan 2 answers an 8192x6144 request with its 4096x3072 picture in the top left corner. 1.19 saw that and still saved a
"?50MP" lens. An unlisted size whose buffer is only partly filled now fails.
1.22 also counts any other empty part: on the POCO F7 `current_mode [0]` alone left the lower half empty, passed because the sensor did
run its 50 MP mode, and so the use case 0x80103 + remosaic route that RawLens uses there was never tried.

## vivo X200 Ultra (1.20)

The X200 Ultra run of 1.19 proved real 50 MP on every lens (front too) and 200 MP on the tele, through `forceSensorMode` alone plus
vivo's permission. Then the app crashed: in the 120 fps mode the phone reports a range with lower > upper, and Android throws an
Error while listing the result's keys. The probe now falls back to the camera's own key list; RawLens guards the same reads.
On vivo the full sizes come first, the mode key alone before the routes beside a preview (those took the camera service down in
nearly every try). A route after which the service stops is no longer saved as a lens. 200 MP photos in 4x4 colour blocks are.

## vivo permission after a crash (1.19)

The X100 Ultra run of 1.18: with the permission a 50 MP session opened for the first time, the next try crashed the camera service, and the
permission was gone with it, so all later sizes were refused. It is now taken again after a restart, routes that name a sensor
mode go first, and each photo carries vivo's ids. **Full-size results of 1.18 on vivo say nothing.** The VCF round is left out where that value is already set.

## vivo full size (1.18)

A vivo X100 Ultra refused every size it does not list (50 and 200 MP). vivo keeps those for its own camera app, so the probe now holds
that permission (`VivoCameraGate`, as RawLens does) while it asks for them again, first plain, then with the VCF value. This is a
system-wide value: it is noted first, put back after the tries, or at the next start when the app was killed.
On vivo the `forceSensorMode` key is tried before the session type. A camera that saw too little light is named at the end.
Quad pixels in a frame of the binned size are saved as "ISZ 2x?": most likely a 2x sensor zoom, not proven by the picture.

## Repeating 50 MP on Xiaomi (1.17)

Xiaomi's ManualSuperHD session, found in the rawr X14U fork (apos-fandango/rawr-xiaomi14u): the full-size stream repeats beside an
unused preview stream. It is tried even when a single full-size photo already worked, and reports its frame rate.

## Older MediaTek phones (1.16)

From a TECNO KL7 (Helio G99, 108 MP main camera): phones without `forceSensorMode` now also get the older MediaTek full-size and
sensor-zoom keys, 3x sensor zoom, and the TECNO/Infinix mode key. With root, `imgsensor*.ko` is always saved in the logs.

## Android 17 key lookup (1.15)

On a POCO F7 with Android 17 every key the phone does not list was taken for missing, so `current_mode` and the Xiaomi 50 MP photo
routes were never tried. The camera is now asked by name. Runs of 1.14 and older without root on Android 17 should be repeated.
60 fps modes that need a video stream are reported, not saved as photo lenses.

## Complete lens profiles (1.14)

The ZIP states how each lens takes its picture (`LensRecipe` in RawLens), so Quad zoom and full-size photo lenses work after the
import. An older RawLens does not show those lenses; the others import as before.

## 14-bit test (1.13, Motorola Signature only)

A normal run changes nothing on that phone. This button, shown only on that phone, sets one non-persistent debug property as
root, restarts the camera provider and looks at the main camera. A helper outside the app puts the property back when the
test ends, when the app is gone or after two minutes. See `ForcedMode.kt`.

## What the pixels look like (1.12)

`probe-results.txt` has a `pixels:` line for every try, also for fake sizes: code range, colour blocks, and whether a big
buffer is full or holds a small frame. Shots beside a video stream wait for the exposure first.

## Xiaomi 14 Ultra sensor files (1.11)

Parser V3.6.2 files are read too (76-byte streams). A mode is only called "60FPS" when it really ran that fast.

## Real or fake full size (1.10)

A HAL may fill a big buffer from a small sensor mode (Motorola Signature: "8000x6000" from a 4000x3000 mode). `checkSize` compares the mode the
sensor ran with the phone's mode list; with root the sensor module files add the bit depth. Quad pixel finds are reported, not put in the ZIP.

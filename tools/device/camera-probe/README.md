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

## From a Xiaomi 14 run (1.29)

A mode that gives a picture and then stops is not saved as a lens. `pixels:` also names the black and white level the phone
reports for those frames; a 10-bit mode still labelled with 14-bit levels gets its own in the lens profile. A camera that the
phone closed gets its burst test once more. Full sizes that work already are not asked for again under other app names.

## Fewer false finds (1.27)

A mode listed as 60 fps that runs at 30 is not proven by its number alone. A combined camera that repeats another lens is not
saved as a lens. Hidden cameras that never opened get no burst test. The burst test uses more of a nearly full memory and says how
much was free. Qualcomm phones other than Xiaomi and vivo also try full size with the mode set on the photo alone.

## A second DCG session type (1.28)

Xiaomi's CamX opcode table lists 0x8031 behind the same HDR/DCG check as the known 0x9203. The main-camera DCG modes are now
tried in 0x8031 too, after 0x9203, so a Xiaomi whose DCG does not answer on 0x9203 still gets a second chance.

## Opening the camera as another app (1.27)

Some phones give lenses and sizes only to their own camera app or to apps on a list. After the normal search the probe reads those
lists from the phone (system properties, camera config files; with root all of them), then opens the cameras under up to six such
names and tries what was refused before. A find carries the name (`callerPackage`), and RawLens uses it for that lens only.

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

## Slow full-size modes (1.62)

Some full-size modes run at 10 fps at most, such as the 50 MP mode of the Xiaomi 15 ultra-wide. The frame rate now goes into the session
itself, and the exposure is set by hand, as the two apps that get these photos do. Until 1.60 only the photo named the frame rate: the
sensor changed to the 50 MP mode, but no picture came.

## RawLens check (1.61)

The button shows up on phones RawLens has ready-made lens settings for. It uses the same settings file as RawLens and asks the camera for
the same things in the same order: viewfinder, focus, photo session, photo. Every lens takes a photo and a short burst.

A lens passes only when all photos arrive, are filled to the edges, have the expected colour pattern and fit the black and white level
RawLens would use. The full photos go to `Download/RawLens/…-rawlens-check-photos/`, the centre of each one into the log ZIP, next to
`rawlens-check.txt`.

What it cannot tell: it does not run RawLens itself, so its recovery steps, merging and developing are not tested. Colours and sharpness
need a look at the photos.

## 14-bit video test (1.35, Motorola Signature)

"Video test", no root: can the 14-bit DCG modes run as video? First 8000x6000 with mode 4 (4:3, known from photos), then 16:9 at 30 fps
(mode 5) and at 60 fps (mode 8) in several sessions. Each session starts without a mode number, to see which pair the phone prepared;
a mode outside that pair crashes the camera service, so it is asked for only once per frame rate, when no session prepared it. Each try
counts frames for 5 s and then copies every frame to memory for 5 s. Works = right mode, 14-bit codes, 97 % of the rate, at most 1 %
lost, both times. `video-modes.txt` lists every try, with one DNG each. See `ModeVideo.kt`.

Since 1.64 the first try is also really recorded for 20 s, as RawLens would: RawLens's own lossless encoder (CRAW Live, three threads) and
one thread writing to storage. Works = nothing lost, every frame in a whole file, and no 5 s slower than 97 % of the rate. The file is
deleted afterwards. Less than about 6 GB of free storage leaves the recording out. See `ModeRecord.kt`.

## Hidden OPPO cameras and named zoom (1.66)

Cameras that appear only under another app's name are now also tried in their other sensor modes of the normal size (OPPO, OnePlus, realme). When
the picture is too dark to show an in-sensor zoom, the phone's own mode data decides, and the result says so.

## Exposure of the vivo X300's 50 MP main camera (2.14)

With vivo's 50 MP permission the main camera's own exposure stopped at 66 us, ISO 50 in a dim room and the photo came out black. H1x now
keeps a small preview running, which helped on the X100 Ultra. When an exposure still gets stuck far too dark, the check says so, measures
the light from the RAW as RawLens does, and takes the photo with that.

## Full size on Pixels (2.14)

A Pixel 8 Pro lists its 50 MP sizes only as RAW10, a packed format. The probe asked for ordinary RAW, and Android refused before the camera
was even asked. It now asks in the format the phone lists. Hidden cameras that open only through the main camera (the ultra-wide is 0/3) are
now asked for their full size that way too.

## Main camera of the Galaxy A13 (2.13)

The Galaxy A13 lists no RAW, so the probe and RawLens have to guess the size. They only looked at the sizes Android calls quick, found
2400x1080 and were refused. The whole sensor, 4080x3060, is in the list of slow sizes and is asked for now.

## Focus of full-size photos, sensor modes that do not start (2.12)

2.11 made the 14 Ultra's tele lenses sharp. Its 50 MP tele photos were still soft: the lens had not reached the asked distance yet. More
frames now pass before the photo, and the check lists the focus of every photo. The check also waits up to 5 s for the focus, and says so
when a lens asks for a sensor mode and the phone stays in another one. That is how the 14 Ultra's 10x lens was found out: it was the 5x picture.

## Focus and aperture in "RawLens check", vivo X300 (2.11)

A Xiaomi 14 Ultra passed the check with blurred tele photos: opened directly, those cameras do not focus beside RAW alone. Its lenses now
run a small preview as well. The check warns when autofocus did nothing, and a lens that asks for an f-number fails when the phone reports
another one. That phone's f2.8 and f4 lenses changed nothing and are gone.

The vivo X300 has a profile: the X300 Pro's request gives full 50 MP photos on its main camera and its tele.

## Motorola: full size is blocked until a restart (2.10)

On the Motorola Signature all 11 lenses work after a restart. Once Motorola's own camera has been open, even at 1x, 48MP and H3x fill
only a quarter of the photo until the phone restarts. The check now says so. RawLens shows a message as well and suggests H1x (36 MP).

## Full-size RAW in Android's list of slow sizes (2.09)

Android keeps sizes that run under 20 fps in a separate list. A Zenfone 9 has a hidden camera whose only RAW, 8192x6144 at 10 fps, is in
that list. The probe read only the normal list, took the camera for one without RAW, asked for a guessed 4096x3072 and was refused. RAW
sizes now come from both lists.

## vivo X100 Pro: first profile (2.08)

A run of 1.89 on a V2324A found RAW on all three rear cameras (hidden ids 4, 2 and 3) and a 50 MP photo on each of them with vivo's
permission, without root: ultra-wide 8160x6120 and tele 8192x6144 in the sensor's own 2x2 colour blocks, main 8192x6144 as plain Bayer. The
room was dim and the run was stopped early, so nobody has looked at the pictures yet. "RawLens check" now tries the six lenses. The front camera
refuses RAW, and 200 MP crashes the camera service.

## vivo X300 Pro: autofocus stays on (2.07)

With 2.05 both 50 MP lenses were full in both checks, up to ISO 983, but still a little soft. The new `focus:` line shows why: a focus
distance asked for by number lands a fixed step too near, +0.432 on the main camera and +0.042 on the tele, the same in both checks.
"50 MP test" never names a distance and its photos are sharp. So the photo session now leaves autofocus on, waits for ten frames in a row
that are in focus with the lens at rest and the low ISO, and the photo leaves it on too. The report has a `photo session:` line for it.

The ordinary lenses sometimes lost one photo of a burst on this phone. The check could overlook a picture that came before the phone said its
photo had begun; that is fixed, and a `missing photo:` line now says what did arrive.

## Motorola Signature: the zoom switch breaks full size (2.06)

Version 2.04 ran on a phone that had been restarted six minutes before. 48MP and H3x came out full, 6x did not zoom. Then the check
turned on Motorola's zoom switch `com.lenovo.moto.in_sensor_crop.enable`: 6x zoomed, and from then on 48MP and H3x filled only a
quarter of the photo, on both cameras. Setting the switch to 0 did not help. It stays that way until the camera service restarts.

- RawLens no longer has a 6x lens for this phone. H3x takes the same part of the picture with the same pixels.
- "Run" no longer sends the switch on this phone, and "RawLens check" no longer tests it.
- When a full-size photo is only a quarter full, the check says that the phone should be restarted.
- Not known yet: whether Motorola's own camera turns the switch on too.

## vivo X300 Pro: sharp 50 MP photos (2.05)

A tester's 2.01 runs showed that both 50 MP lenses work and come out as bright as the normal photos. Two things still went wrong in
"RawLens check":

- The tele photo was only a quarter full when the room needed ISO 596 or 711, and full at ISO 414. That fits the preview rule
  described for 2.04, which this version already follows.
- The main camera's 50 MP photo was blurred although the viewfinder was sharp. The photo session focused again from scratch. Now it
  keeps the viewfinder's focus and waits until the lens is still and the low ISO has arrived.

The report of every lens now has a `focus:` line: the distance of the viewfinder, the one asked for, the one the photo reports, and
whether the lens was still.

## vivo X300 Pro: the preview's ISO decides (2.04)

The public test notes of [rawr-x300Pro](https://github.com/PredatorWoah/rawr-x300Pro/blob/main/docs/vivo-x300-pro.md) (V2514) agree with our
50 MP run and add what we were missing: the phone looks at the ISO of the preview right before the photo. Above 500 only a quarter of the
photo is filled; after a preview at ISO 100 a photo at ISO 640 was full. "RawLens check" and RawLens now hold that preview at ISO 100. They found no
200 MP RAW either. Only their notes were read, not their code.

## Motorola Signature: the zoom switch (2.03)

48MP / H3x and the 6x zoom never worked in the same "RawLens check". The full run sends `com.lenovo.moto.in_sensor_crop.enable` 1 and nothing
turned it off again: in all three checks after such a run 6x zoomed and the full-size photos were a quarter, and in the check after the
camera service had restarted it was the other way round. So the check now ends with these lenses once more, the switch on and off, and
prints what is expected if the switch is the reason. RawLens itself does not send it before that is known.

## Camera driver log in "RawLens check" (2.02, root)

On a rooted phone "RawLens check" also saves `driver-log.txt`: the camera lines of the system log and the kernel log, read as root. It is there
for the Motorola Signature, where the same 48 MP and 50 MP request gives a full photo at one time and a quarter of one at another. Without
root the check is the same as before.

## vivo X300 Pro: rear 50 MP works (2.01)

"50 MP test" 2.00 gave the first real rear 50 MP RAWs on this phone: main 8192x6144 and tele 8160x6144, 3 of 3 each, plain Bayer, black 64,
white 1023. It takes vivo's own request, and a photo reader without any usage flag; with CPU read the session is refused. 200 MP stays empty.
All of them ran at 10 ms, ISO 100, whatever the light. So the test now names the exposure itself after the first photos, from ISO 100 to 6400
at the same brightness, and logs the sensor mode of each: vivo's own camera falls back to 12 MP in the dark.

RawLens has the two lenses (H1x and H3.5x, `JpegBeside`), so "RawLens check" tries them with the same outputs and keys.

## vivo X300 Pro: SuperRAW recorded (2.00)

A second recording of vivo's own camera, this time SuperRAW with 50 MP on the tele, twice. In a dark room (ISO 8076) the phone
reported sensorMode 0 and saved a 4080x3072 DNG; in better light (ISO 398), with the same keys, sensorMode 1 and a real 8160x6144 DNG. So the phone
seems to choose by the light, and this test needs a bright scene: look for sensorMode 1 in the log. Both DNGs are denoised. Android counted no picture on any of the three photo outputs, so vivo's app gets it another way that other apps
do not see. It also showed three keys that the first recording did not watch: `is_pro_mode` 1, `isCapture` 0, `currentModeEx` 256. The
"50 MP test" now sends them with vivo's normal 50 MP request, and tries SuperRAW once at the end.

## Settings named by phone owners (1.99)

`ReportedSettings` holds settings without root that owners describe and the general search missed: Xiaomi session types 0x9008, 0x9002, 0x900b and
0x900d (Snapdragon) and 0x900c (MediaTek), Xiaomi's f-number, Samsung's 60 fps key, Motorola's own mode beside an unused video stream, and the
Pixel 11 Pro tele with its exact set of streams. OPPO, OnePlus and realme are also asked for modes 33, 34 and 42, vivo for 32. None of it was proven
here before: the picture, or for the aperture the f-number the lens reports, decides. The Pixel try comes last because a wrong set of streams
stops the camera service. Only setting names and numbers were taken over, no code or files.

New for every camera: the black level is measured with the shortest exposure and compared with what the phone says. Sony phones also show the
sensor's name and are asked for 0.5 s and 2 s, with and without Sony's own key.

The "50 MP test" on vivo starts with the photo request of vivo's own camera on an X300 Pro, as its camera service listed it: preview, full RAW,
full JPEG and normal RAW, the preview never stopping. The log says for each photo whether the RAWs and the JPEG hold a picture.

## vivo X200 Pro and X300 Pro: vivo's own request (1.98)

Before the blind numbers of 1.97 the "50 MP test" now sends what vivo's own camera sends for a full-size RAW on an X300 Ultra, as recorded by
rawr (GPL-3.0, `docs/vivo-fullres.md`): `echo.mode`, `uiSwitch_state`, `streamsUsage`, module 74 on every request, and as outputs a preview, the
full RAW without buffer flags, a full-size YUV and the normal RAW. Then the same with another buffer flag, without the YUV, and rawr's
`advance_fullsize` set. The X300 Ultra has a Qualcomm chip, these two MediaTek's, so it is a try.

## vivo X200 Pro and X300 Pro: three untried settings (1.97)

Both phones give empty 50 / 200 MP photos on the tele whatever the buffer flags (X200 Pro: the main crashes instead). They list
`vivo.control.advance_fullsize`, `vivo.control.raw_capture_type` (0 in normal photos) and `vivo.parameter.highResolutionDngType`, values
unknown. On these two the "50 MP test" tries only them, alone with small numbers and together; other vivos get them after the old ways.
`full-size.txt` now says which settings the phone did not take, its mode values, and whether the normal RAW beside a photo held pixels.

## 50 MP test on vivo (1.34, 1.36)

Own button on phones with vivo's camera permission. The 1.34 run of an X300 Pro: the X300 Ultra way as RawLens takes it (reader usage
GPU_DATA_BUFFER, normal RAW in the same session, a decision frame before the photo) gives full-size photos on the main (50 MP) and tele
(50 and 200 MP) in which every pixel is 0; `forceSensorMode` 0, 1, 4, 13 and plain full size on the photo alone crash the camera service,
and on the ultra-wide everything does. Since 1.36 `VivoShot.kt` tries only that one way, on the main and tele, with other reader usages
(0x100000 first, which gives 50 MP on the front camera) and once without the ProRaw key, three photos each. A teleconverter entry (same
sensor) is not tried. Works = buffer full and the same view as the normal photo. The DNGs hold the centre 2048x2048 of a photo and the
same part of the normal one; `full-size.txt` lists every try.

## 64 MP on the Galaxy S21+: JPEG comes, RAW hangs (1.50)

With Samsung's outputs and `cameraClient` 4 the S21+ gave another app its 9248x6936 JPEG. With a RAW of that size in the session the photo
never came and the camera hung, which spoiled the later lines of 1.49. 1.50 opens the camera again after a hang, tries the other RAW formats
and the normal RAW beside the JPEG, and keeps the JPEG in the logs ZIP (`camera2/camera-50-9248x6936.jpg`).

## The Galaxy S21+ 64 MP session opens (1.49)

`samsung.android.control.cameraClient` 4 is the first setting with which that phone accepts a session with RAW 9248x6936, but no photo
came within 6 seconds. 1.49 builds on it: the key on the preview too, a longer wait, a JPEG taken along. A failed photo
now tells what did arrive. A dump of Samsung's own camera in its 64 MP mode shows a normal session with five marked outputs: preview
1440x1080 for the screen and as YUV, JPEG and YUV 9248x6936, YUV 320x240 as thumbnail. The same set is tried, with the RAW added or in
place of one of them. Samsung itself takes no RAW there. The `session ...` lines take a photo too when the session opens with that key.

## Samsung's output marks (1.48)

The class list of 1.47 showed that Samsung's Android can mark an output as preview or picture (`semCreateOutputConfiguration`). The 64 MP
tries now come with those marks too. RawLens cannot use such a route yet, so a find is offered as a photo, not as a lens.
For each camera with sizes only on the maker's list, `camera: session ...` lines tell which part of a full-size photo is refused.

## Refused sessions (1.47)

A session refused once is not asked for again. The comparison left out the preview's kind and the full-size JPEG, so on the Galaxy S21+
1.45 and 1.46 skipped five of the new ways to 64 MP. Session types 0x8000 to 0x801f are tried there too, and `system/camera-classes.txt`
lists the members of Android's camera classes, with whatever the maker added to them.

## Photos and a choice of lenses (1.46)

After a run, "Lenses" lists what was found. "Take photos" saves one DNG per ticked lens in `Download/RawLens/probe/<run>-photos/`; file and
lens carry the same number (`07_23mm_50MP_cam2_8192x6144.dng` = `23mm · 50MP 7`). "Save profile" writes a profile with the ticked lenses only.
Every photo is checked: when part of it is empty, its name ends in `_NOT-FULL` and its lens is marked PROBLEM and unticked. A photo that fails is tried up to 3 times.
Since 1.65 it waits up to 3 s for focus, and for the phone's own data about the photo; without that data the brightness levels follow the pixels.
Big frames that were only partly filled are listed unticked: they can be photographed to see for oneself, but never become lenses.
The list is gone when the app is closed. Lenses that need vivo's own permission are left to the "50 MP test".

## Samsung's own size list (1.45)

Camera 50 of a Galaxy S21+ lists RAW 9248x6936 only in a vendor tag without a name. The probe now reads such lists, and asks for the
size in many kinds of session: beside a screen preview, with a full-size JPEG, without Qualcomm's cost check, and in every shooting mode.

## Samsung name (1.44)

`-PsamsungName` builds the same probe as `com.samsung.rawlens.probe`, installed beside the normal one. A Galaxy S21+ (Android 14) hid
cameras 20, 21, 23, 50 and 52 from the normal probe, while an app called `com.samsung.rawr` had used 52. Android also refused the
probe's own name change there and the log still said the camera opened under Samsung's name; both are fixed, and a refused change is now named.

## 64 MP sensors (1.43)

9248x6936, 9248x6944 and 9216x6912 are tried where the normal RAW is half as wide and high. A camera that only shows up under another
app's name (Samsung's own camera app) is now asked for its full size too, not only for a normal photo. Exynos Galaxies still get no guesses.

## Xiaomi 14-bit modes on the sensor itself (1.42)

Xiaomi's 14-bit session types were only tried on the camera id that gave ordinary RAW, on a 15 Ultra 0/2, and refused there. The rawr
utalpt fork runs one of them on camera 2 opened directly. The probe now tries them there too.

## Video test at 60 fps (1.41)

The Signature's own exposure control went to 30 ms at 60 fps in the 14-bit mode 8, so the test counted 33 fps and blamed the mode. The test
now sets a shutter time that fits the frame rate. New first try for 16:9 at 30 fps: mode 8 in a 60 fps session, slowed down to 30 fps.

## Sizes listed for the maximum resolution only (1.40)

A size in the phone's maximum-resolution list was left out when the phone also has a sensor mode table: a Sharp SH-51D lists 7936x5952 and
was never asked for it. It is now tried the standard Android way, on the camera that lists it.

## Galaxies with a 200 MP sensor (1.39)

The 1.38 run of an S24 Ultra called its 200 MP photo a working lens, but half of its columns were 0. Such a frame now fails, and the same
photo is tried as RAW10. The check of 1.39 looked for empty odd columns and missed the real pattern, 8 empty ones in every 16 (as found by
the rawr Galaxy fork); 1.40 looks at 16 neighbouring columns, also in RAW10. The 50 MP mode of a 200 MP sensor gets all full-size ways too; before, only
the largest mode did, so the S24 Ultra's main 50 MP was never tried.

## Exynos Galaxies (1.38)

Guessed RAW sizes are never tried there: 8160x6120 restarted a whole Galaxy M35 and a Galaxy S24, and every other guess was refused. On
any phone a size that restarted it is left out on all cameras, since several ids can lead to one sensor (S24: 0 and 0/5).

## Cooling breaks (1.37, only when warm since 1.56)

A cool phone gets none. Once the battery reaches 40 °C or Android reports heat level 2 (or the phone hides its temperature), after every
5 minutes: at least one minute with every camera closed and the screen dark, between two tests (`CoolDown.kt`).
After 1 minute already when Android reports heat level 3 or the battery reaches 43 °C, and longer, up to 3 minutes, until it is at most 41 °C. The log
names both. Stop works during a break; leaving the app still ends the run, and Continue goes on from there.

## Continue a stopped run (1.33)

Every answer is written to a journal (`RunJournal.kt`) at once. After Stop, a crash or a phone restart, Run offers Continue or Start over.
Continue reads the cameras again (short), takes the known answers as they are and tries only the rest; the ZIP also holds the earlier
run's texts in `before-<time>/`. It needs the same probe version and the same phone software. A finished run leaves nothing to continue.

## Choose cameras (1.33)

"Cameras" lists every camera number with tick boxes, without opening any. A run does not touch an unticked one. A number that ends the
app while it is read is noted on disk first, so the next list or run leaves it out by itself; ticking it tries it again.

Since 1.54 an unticked public camera is still used as the way in to hidden cameras on the same side (0 for "0/5"), but is not tested.
On a Galaxy S26 Ultra camera 0 was unticked, and the main and both tele lenses behind it never opened.

## Makers' own full-size keys (1.57)

Added from public projects: Xiaomi session types 0x900E / 0x9007 / 0x9004 with stream use cases 0x80103 / 0x80106 and `isSuperRemosaic`
([OpenCamSilicon](https://github.com/bitz010/OpenCamSilicon)), Motorola `do_remosaic` with `session_mode` 2
([xpeng device tree](https://github.com/Davi0293/android_device_motorola_xpeng)), Huawei `professionalMode` and `cameraSaveRawMode`
([FreeDcam](https://github.com/KillerInk/FreeDcam)). Names and numbers only, no code.

For every other maker the probe goes by name: a key on the phone that sounds like a full-size switch (remosaic, quad CFA, high pixel ...) is
set to 1 for a full-size photo, at most 12 of them. Keys that only state a fact (supported, sizes, status ...) are left alone. The value 1 is
a guess, so "no change" does not prove that such a key is useless.

Since 1.58 the same goes for sensor features at the normal size: DCG, LOFIC, HDR, low noise, bit depth, sensor zoom (with 2x zoom) and mode
numbers, at most 16 tries per camera. Only the picture proves them (deeper codes, a zoomed view, another mode number), never the key alone.

Since 1.59 a Xiaomi full-size photo is also asked for the way two other apps get it from a Xiaomi 15 ultra-wide. 1.59 copied them wrongly; 1.60
follows their public sources: the full-size RAW as a running stream with a small preview and a full-size JPEG output next to it, 15 fps
(Unspektrawesome), and a photo after the normal RAW at 10 fps (rawr). These two, and one plain photo, are sent without Xiaomi's own app name,
which every other Xiaomi try carries. RawLens cannot take the running-stream way yet, so it is reported but not saved as a lens. Lenses that list no RAW are asked for their sensor's own size (not on Samsung), and
Huawei phones without a professionalMode key still get their cameraSaveRawMode tried.

## Full size on MediaTek phones (1.55)

A full-size request alone can come back with the normal picture in a corner, because the sensor kept its mode. 1.55 asks for the size and
the mode together: "full cell", remosaic, mode numbers 1-15, and MediaTek scenarios 1-5 on both the session and the photo.

## 14-bit test on the Xiaomi 14 (1.30)

Same button, no root: its main camera takes `current_mode` 5, 20 (4096x3072), 14 and 27 (4096x2304) by plain request. Each gives a
DNG and a dark frame next to the normal mode, plus Qualcomm's `capability` number, to see which modes are DCG and really cleaner.

## 14-bit test (1.13, 1.29, Motorola Signature)

Part 3 (1.32), last because it may crash the camera service: without root, a 36 MP picture (mode 9) and 8000x6000 with `current_mode` 0,
both beside a 1080p video stream. That 8000x6000 session already runs the sensor's 8000-wide mode 9, so mode 0 may be allowed there.

Part 1 needs no root. An ordinary 4000x3000 session is prepared for the 10-bit modes 1 and 2, so asking it for mode 3 or 4
crashes the camera service. An 8000x6000 session is prepared for the 14-bit modes 3 and 4: the test asks for mode 4 (DCG) there.

Part 2 sets one non-persistent debug property as root, restarts the camera provider and looks at modes 4, 3, 5 and 0. A helper
outside the app puts the property back when the test ends, when the app is gone or after four minutes. See `ForcedMode.kt`.

Every mode gives a picture (DNG, except mode 3) and a dark frame at the same ISO: the shortest exposure stands in for a
covered lens. `forced-modes.txt` lists per colour: min, 0.1 %, <middle>, 99.9 %, max. See `ModeShot.kt`.

## What the pixels look like (1.12)

`probe-results.txt` has a `pixels:` line for every try, also for fake sizes: code range, colour blocks, and whether a big
buffer is full or holds a small frame. Shots beside a video stream wait for the exposure first.

## Xiaomi: 50 MP beside the normal RAW, and raw pixels (1.68)

Two more ways to a full-size photo on Xiaomi phones. Session type 0x80F3 (33011) runs the normal RAW and the full-size photo together, so
focus keeps working; the number comes from the public Rawr X14U fork (apos-fandango, GPL-3.0), which credits the Unspektrawesome app. The
second way asks for the full-size sensor modes other than 0 inside that session and inside 0x9007, with the remosaic off. In the 14 Ultra's
sensor files those modes exist on the main camera (47, 52, 53), the 3.2x (8, 10) and the 5x (12, 14), but not on the ultra-wide. The 3.2x has
no in-sensor zoom mode; the main camera (6, 8) and the 5x (3, 16) have one.

## vivo X100 Ultra: without Q3.7 (1.96)

Check 1.92 found all 12 lenses right, the white photos gone. Q3.7 was H3.7 with more grain and is no lens any more.

## Galaxy M35: RawLens check with the 50 MP lens (1.95)

The 50 MP test gave 10 of 10 photos on an SM-M356B, five under a Samsung name and five without. RawLens now has the lens (H1x), and
"RawLens check" takes three photos with the same code (`SamsungShot.kt`), the RAW viewfinder back in between: that change is what the test did
not cover. Passed on 2026-12-26: 0.6x 5 of 5, 1x 5 of 5, H1x 3 of 3.

## Galaxy M35: 50 MP test (1.94)

Own button on the SM-M356 only, because it can restart the phone. It repeats the one request that gave a real 8160x6120 RAW: camera 0,
Samsung's marked outputs, `cameraClient` 4, `dynamicShotHint` 8, preview stopped, RAW and JPEG in one photo. Five photos, and it stops at the first
failure. If the phone restarts, the test is never offered a second try there. Use the normal APK first: RawLens has no
Samsung name either. The first RAW is in the logs ZIP as `camera2/camera-0-8160x6120.raw16`.

## Galaxy M35: no more full-size RAW beside a JPEG (1.93)

The camera tests asked every Galaxy for a full-size RAW together with a JPEG. On a Galaxy M35 that gave a real 8160x6120 RAW on camera 0, but
the same request on camera 23 restarted the whole phone. Galaxies with Samsung's own chip are no longer asked.

## vivo X100 Ultra: white photos (1.92)

While only RAW is running, this phone keeps one exposure and still reports it as ready. In daylight its six normal lenses came out white. The
profile now keeps a small preview running for them, as on the Sharp. "RawLens check" also reports a fault now when a photo
is mostly white and the exposure never moved.

## Galaxy S24 Ultra: tele modes by the right camera (1.91)

Under a Samsung app name the phone also opens its tele cameras as 52 and 54, but there they refuse the 60 fps and 12-bit modes. The profile now
always takes these modes from 0/6 and 0/7, where they work.

## vivo X100 Ultra: 50 MP and 14-bit (1.91)

A full run found real 50 MP photos on all four cameras and a 14-bit mode on the main one. They are in the phone's profile now, so "RawLens check"
tries them and saves a DNG of each.

## Sharp: a preview keeps running (1.90)

On the Sharp AQUOS R8 pro the phone does not measure the light while only RAW is running: every check ended at 269 us, ISO 50.
Its profile now keeps a small preview running beside the RAW. "RawLens check" also stops calling such photos good:
if the exposure never settles and most of the picture is black, the lens gets a fault, even with a bright lamp in view.

## More key names and size lists (1.89)

Two gaps found by reading public camera projects (Fasticamera, PhotonCamera, FreeDcam). Neither is proven to open a new phone yet.

- **Key names:** a full-size switch was only found when the last two parts of its name said so. Now the whole name counts, so
  `com.oplus.ultra.resolution.mode` is tried too. Keys found the old way still come first, and there are at most 12.
- **Size lists:** Huawei, vivo and OPPO have lists of their own, which are now read. When a phone names a big size only for photos or YUV, or
  as a plain width and height, the probe tries it as RAW, if it is 2, 3 or 4 times the normal RAW size. The report says "size named by ...".

## The lens search takes the photo itself (1.88)

The copy failed too, so on the Motorola Signature the request is probably not the reason. When no way brings the full size, the check now lets the code
of "Run" take the photo: once alone, and once after a try that came shortly before each of its successes (session type 32777). The report names the
battery temperature, and on a Motorola the camera's own light and heat values.

## An exact copy of the lens search (1.87)

1.86 did not bring the full size on the Motorola Signature, and its "as in the lens search" was not an exact copy: it still set the focus, the
shot type and the frame time, and waited longer before the photo. Now it is the same request at the same moment. When that works, the check
tries one difference at a time, and if none is enough, everything but one. On a Motorola the photo's line also names the camera's light index.

## Motorola Signature: full size (1.86)

48MP and H3x came out a quarter filled in "RawLens check", also in good light, while "Run" got the whole picture with the same keys minutes
earlier. The small preview beside the photo now runs without the photo's keys, as in "Run". When a full-size photo is still only partly filled,
the check takes it the way "Run" does and then tries one difference at a time ("another way N"). This replaces the two "dark tries". For
lenses that take a burst in one session the check now also wants the viewfinder back afterwards.

## A quicker way back to the viewfinder (1.85)

The check with 1.84 showed what helps on the Xiaomi 15: throwing the waiting frames away after the photo (3 of 3 photos on both lenses). RawLens
and the check do that now, but it takes 5 seconds. So on these lenses "RawLens check" also tries two quicker ways, even when the lens works:
the small preview is never started, or all photos of a burst are taken in one session. The report lists them as "way back 1" and "way back 2".

A full-size photo that is almost black because its mode stops at a low ISO in a dark room no longer counts as a fault.

## Back to the viewfinder after a photo (1.84)

With 1.83 both photos arrived on the Xiaomi 15, but then the camera waited for preview frames that never came and refused the viewfinder. When
that happens, the check tries three ways back, each with three photos: stop the preview before the photo, throw its waiting frames away after
it, or both. The report lists them as "way back" with the time each took. The verdict of the lens stays "FAILED".

## Xiaomi 15: 14 mm 50 MP and front 32 MP (1.83)

The tries of 1.81 found the reason: the small preview beside the photo must not carry the photo's keys on these two fixed-focus cameras. Their
lenses in RawLens's profile say so now, and lens ZIPs from "Run" carry the same setting. Make a ZIP with such photos again with 1.83.

## "RawLens check" at 60 fps and in the dark (1.82)

The check asked the 60 fps lenses for a photo without naming their frame rate, and the OnePlus 13's camera service stopped each time. RawLens
names the rate on every request; the check does too now. A photo that is almost black at a long, sensitive exposure is no longer a failure:
the room is dark, and the report says so.

## "RawLens check" looks for the reason itself (1.81)

On a Xiaomi 15 the 14 mm 50 MP photo and the 32 MP front photo came in "Run", but not in "RawLens check". Both cameras have a fixed focus. When
a full-size photo with a session of its own never arrives, the check now takes it once exactly as "Run" does. If that works, it changes one
thing at a time, to find which difference matters. The verdict of the lens stays "FAILED"; the report lists the tries as "another way".

## Full-size photos wait for the exposure (1.80)

On a POCO X8 Pro the 50 MP DNG from "Lenses" was burnt out: it was taken right after the camera opened. The RAW stream now runs first, and the
photo follows when exposure and focus are ready. This is for sizes the phone lists itself and that have no preview beside them.

## "RawLens check" measures the light (1.78)

On the Sharp AQUOS R8 pro the check said "WORKS", but its photos were almost black: exposure stood at 269 us, ISO 50. The check now writes
down whether the phone's own exposure runs beside the RAW. If it does not, the check measures the light from the RAW, as RawLens does. An
almost black photo is no longer a pass.

Since 1.79 the check also notices a white level that is too low when only a few bright spots show it (Xiaomi 17 Ultra, 0.6D).

## Sharp AQUOS R8 pro at full size (1.77)

Run 1.76 got a full 7936x5952 frame, but called it "no lens": one photo counted as a stream that stops. It is now a photo lens, can be
photographed from "Lenses", and "RawLens check" tries it on this phone. Some app names were refused only because their length did not fit the
message to the camera service; that is corrected.

## Choosing app names (1.76)

A run also opens the cameras under the names of apps the phone may trust. "App names" lists them with tick boxes, all ticked at first. An
unticked name is not used in a run, and the log names it. With none ticked that part is left out. "RawLens check" is not affected: it uses
the name its lens profile needs.

## Full size beside a preview (1.75)

Phones that list a full-size RAW the official Android way (Sharp AQUOS R8 pro) were asked for the photo right after opening, before the
exposure had settled. The probe now runs a small preview first and then takes the photo with the full-size stream alone.

## Quad photos saved as Bayer (1.72)

Some sensor modes, such as the 2x zoom of the Motorola Signature, give 2x2 pixels of one colour next to each other. Photo programs do not
know that layout and showed wrong colours. The probe now swaps neighbouring pixels so the DNG is ordinary Bayer. No value is changed, but
fine edges can look a little jagged; RawLens uses a better conversion. The DNG's description says "colour blocks rearranged to Bayer", and
`PlainDng.bayerFrom` tells where each pixel came from.

## Xiaomi 14 Ultra sensor files (1.11)

Parser V3.6.2 files are read too (76-byte streams). A mode is only called "60FPS" when it really ran that fast.

## Real or fake full size (1.10)

A HAL may fill a big buffer from a small sensor mode (Motorola Signature: "8000x6000" from a 4000x3000 mode). `checkSize` compares the mode the
sensor ran with the phone's mode list; with root the sensor module files add the bit depth. Quad pixel finds are reported, not put in the ZIP.

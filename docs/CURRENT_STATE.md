# How the app is put together

This page gives you the big picture before you read the code. It says which parts do the work and what is used by default. For building and testing, see the [development guide](DEVELOPMENT.md).

## From sensor to photo

1. **Camera.** `RawCameraController` opens the camera and asks for raw frames. Phones often refuse a combination of streams, so `SessionLadder` tries simpler ones until one works.
2. **Viewfinder.** Raw frames are drawn on the GPU with the same white balance and tone settings as the saved photo. If the phone can't do that, RawLens uses a simpler path or the phone's own preview.
3. **Shutter.** Each frame is matched with its exact ISO, shutter time and white balance. With zero shutter lag, the frames were already waiting in memory.
4. **Merge, if one is on.** HDR+, MFSR v2 or LK-R v2 turn the burst into one frame.
5. **Development.** `RawDevelopmentCoordinator` repairs highlights, builds the full colours, sets the brightness and applies the look.
6. **Saving.** The DNG, JPEG or JPEG XL writer adds the capture details, and Android's media store publishes the file.

Settings are copied at the moment you press the shutter. Changing one afterwards doesn't affect photos that are still being saved.

## What is used by default

| Step | Default | Alternatives |
|---|---|---|
| Demosaic, photos | HGF-U; AMaZE if the GPU can't run it | AMaZE, RCD |
| Demosaic, Encoded Video | DualGreen | MHC, Super pixel |
| Tone mapper | Sigmoid | AgX, ACES 2.0, OpenDRT |
| DNG writer | TinyDNG | Android's writer, automatic fallback |
| Burst length | 16 frames | 1 to 59 |
| MFSR v2 output | Auto | RGB, CFA RAW |
| RAW Video | CRAW Auto | Live, Dense, Live VL |
| Encoded Video | HEVC | H.264, APV, CineForm |

Phones with few fast processor cores always record RAW Video with CRAW Live.

## Neural networks

RawLens uses a few small networks. All of them run on the phone.

| Network | Job |
|---|---|
| HGF-U | Builds full colour from the sensor's pattern, including Quad Bayer and 200 MP sensors |
| LK-R v2 start image | Gives the merge its first picture |
| MFSR v2 guard | Spots fine patterns that would turn into a false checkerboard |
| Scene meter | Chooses the brightness of automatic exposures |
| White balance | Steps in when the camera reports none |

Training code is in [`tools/`](../tools/README.md).

## Two editions

The `github` edition can check for updates and includes prebuilt Halide filters. The `fdroid` edition is built only from source, has no internet permission and uses portable versions of those filters.

## Phones that need special care

`DeviceLensProfiles` knows the hidden lenses and modes of particular phones. A user can add the same information with a lens profile ZIP, so a new phone doesn't always need a new version of the app. The Redmi Note 15 Pro 5G has extra sensor modes that need root; that code is in `lapis/`, after the phone's code name.

The separate app [RawLens Probe](../tools/device/camera-probe/README.md) searches a phone for such modes.

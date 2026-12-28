# Feature list

Everything RawLens can do, with its limits. The [user guide](user-guide/user-guide.md) explains how to use it. What you actually get depends on your phone, because every maker opens a different part of the camera to apps. A feature below can be missing on your lens even though it is listed here.

## Photos

| Feature | Details |
|---|---|
| File types | DNG, JPEG, JPEG XL, or DNG together with a developed photo |
| Exposure modes | AUTO, PROGRAM, shutter priority (S), ZSL, MANUAL, and Night |
| Zero shutter lag | Keeps 1 to 59 raw frames in memory, 16 unless you change it. The phone may allow fewer |
| Panorama | Raw shots taken on guide dots and joined in the background. Back camera and 64-bit phones only |
| Burst | Hold the shutter for a series of separate photos |
| Exposure brackets | Three DNG files, ±2 or ±4 EV |
| Crop | Frames a lens as 28, 35, 40, 50 or 75 mm. DNG files keep the full picture |
| High resolution | 50 MP and 200 MP on phones where RawLens knows how to reach them |
| Binning | Half the width and height, with less noise |
| Black and white | Built from the sensor data without colour interpolation: Clean (half size) or Detail (full size) |
| Flash | Off or on, with a metering flash first. Merges don't use flash |
| Timer | 2 or 5 seconds |

## Merging bursts

| Feature | Details |
|---|---|
| HDR+ | Less noise. Measures noise and movement itself, so there is no strength to set |
| MFSR v2 | More detail and less noise, at normal size or 2×. Needs a 64-bit phone |
| LK-R v2 | More detail and less noise, with 1×, 1.5× or 2× output, highlight rebuilding and optional HDR brackets |
| Full-size merges | 50 MP bursts are merged in the background while you keep shooting |
| Merge later | Save a burst as a `.craw` file and merge it at any time, with any method |

## Developing

| Feature | Details |
|---|---|
| Demosaic | HGF-U (default, a small neural network), AMaZE, RCD |
| Tone mappers | Sigmoid (default), AgX Base and Punchy, ACES 2.0, OpenDRT |
| Light | Local tone mapping, D-Lighting, learned scene brightness, sky protection, a separate look for night photos |
| Colour | Presets, kelvin and tint, a personal shift for automatic white balance, Display P3, `.cube` LUTs |
| Cleaning | Raw noise removal, capture sharpening, false colour and purple fringe removal, highlight reconstruction, hot pixel maps |
| Ultra HDR | JPEG with a gain map. Android 14 or newer |
| JPEG XL | 8 to 32 bit, lossy or lossless, normal range or HDR PQ |
| Frames | Border, info strip, gallery, postcard, or text on the photo |
| Develop queue | Import DNG files from anywhere and export them with one look |

## Exposure and focus help

| Feature | Details |
|---|---|
| PROGRAM | Works from raw data. Limits, metering, bias and priority are saved for each lens. Needs a camera with manual control |
| ETTR | As bright as the highlights allow, with 0.5 to 2 EV of safety |
| Digital gain | Brightens beyond the highest ISO |
| Scopes | Histogram and waveform |
| RAW overlays | Zebras, false colour, and a spot or average meter in MANUAL |
| Focus | Tap, continuous or locked; face priority; peaking; 4× magnifier; manual focus |
| Framing | Thirds, 4×4 to 8×8 grids, centre cross, golden ratio, diagonals, spirals, level |

## Encoded video

Needs Android 13 or newer.

| Feature | Details |
|---|---|
| Codecs | HEVC 8 or 10-bit, H.264, APV 4:2:2 10-bit, CineForm 4:2:2 10-bit. The phone's own APV encoder needs Android 16 |
| Resolution | 1080p, 1440p, 4K |
| Profiles | Rec.709, ACES look in Rec.709, S-Log3 in S-Gamut3.Cine, HLG |
| Demosaic | DualGreen (default), MHC, Super pixel |
| LUTs | Up to 16 of your own, to watch while recording or to save into the video |
| Stabilization | Live, or a second file after recording |
| Sound | AAC or uncompressed 48 kHz 16-bit stereo |

## RAW video

| Feature | Details |
|---|---|
| Format | `.craw`, an open format. Sound, motion data and lens shading are inside the file |
| Compression | CRAW Auto picks Live or Dense for each recording. Both are lossless. Live VL is visually lossless |
| Size | Full sensor, 16:9, 2.39:1 or 2.00:1, with optional half-size recording in colour or as a raw mosaic |
| Extras | Optional noise removal, a `.gcsv` file for Gyroflow, playable up to the last saved frame after a crash |

While recording either kind of video you can lock exposure, white balance or focus, move focus between two marks, and turn the preview off to save power.

## Lenses and the camera

- Finds every lens that can deliver raw data and groups duplicates.
- Lets you choose, order and name the lens buttons.
- Saves RAW size, format, exposure limits, vignetting correction and DNG calibration for each lens.
- Can set hidden options from the phone maker ("vendor keys").
- Exports all of this as one ZIP file for another phone of the same model.
- Offers a viewfinder drawn from raw data, and two that use less power.

## CRAW codec numbers

You may see a codec number in a file or a report. RawLens can open all of them. It records with 3, 5 and 6.

| Number | Name | Notes |
|---:|---|---|
| 1 | CRAW Balanced | Old |
| 2 | CRAW Live v1 | Old |
| 3 | CRAW Live | Lossless, fastest |
| 4 | CRAW Compact | Old, made on computers only |
| 5 | CRAW Dense | Lossless, smallest |
| 6 | CRAW Live VL | Visually lossless |

Speed and size measurements are in the [format's own documentation](https://github.com/matthew777777/CinematicRAWStudio-Spec/blob/main/BENCHMARKS.md).

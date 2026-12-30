# Feature reference

This document lists the features exposed by RawLens and notes important constraints. The [user guide](user-guide/user-guide.md) explains how to use them.

Feature availability depends on the phone's camera hardware, Android version and manufacturer implementation. A feature listed here may be unavailable for a particular lens or device.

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

## Burst reconstruction

| Feature | Details |
|---|---|
| HDR+ | Reduces noise. The method estimates noise and motion; there is no user-adjustable strength setting |
| MFSR v2 | Reconstructs detail and reduces noise, at normal size or 2×. Needs a 64-bit phone |
| LK-R v2 | Reconstructs detail and reduces noise, with 1×, 1.5× or 2× output, highlight rebuilding and optional HDR brackets |
| Full-size merges | 50 MP bursts are merged in the background while you keep shooting |
| Merge later | Save a burst as a `.craw` file and merge it later with a selected method |

## RAW development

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

## Exposure and focus tools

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

Encoded video requires Android 13 or newer.

| Feature | Details |
|---|---|
| Codecs | HEVC 8 or 10-bit, H.264, APV 4:2:2 10-bit, CineForm 4:2:2 10-bit. The phone's own APV encoder needs Android 16 |
| Resolution | 1080p, 1440p, 4K |
| Profiles | Rec.709, ACES look in Rec.709, S-Log3 in S-Gamut3.Cine, HLG |
| Demosaic | DualGreen (default), MHC, Super pixel |
| LUTs | Up to 16 of your own, to monitor while recording or to save into the video |
| Stabilization | Live, or a second file after recording |
| Sound | AAC or uncompressed 48 kHz 16-bit stereo |

## RAW video

| Feature | Details |
|---|---|
| Format | `.craw`, an open format. Sound, motion data and lens shading are inside the file |
| Compression | CRAW Auto selects Live or Dense for each recording. Both are lossless. Live VL is visually lossless |
| Size | Full sensor, 16:9, 2.39:1 or 2.00:1, with optional half-size recording in colour or as a raw mosaic |
| Extras | Optional noise removal, a `.gcsv` file for Gyroflow, playable up to the last saved frame after a crash |

During either type of video recording, you can lock exposure, white balance or focus, move focus between two marks, and turn off the preview to save power.

## Lenses and camera configuration

- Detects lenses that expose RAW output and groups duplicates.
- Lets you choose, order and name the lens buttons.
- Saves RAW size, format, exposure limits, vignetting correction and DNG calibration for each lens.
- Can set manufacturer-specific camera options ("vendor keys").
- Exports these settings as a ZIP file for use on another phone of the same model.
- Provides a RAW-based viewfinder and two lower-power viewfinder modes.

## CRAW codec identifiers

Codec identifiers may appear in a file or diagnostic report. RawLens can open all listed versions and records using versions 3, 5 and 6.

| Number | Name | Notes |
|---:|---|---|
| 1 | CRAW Balanced | Old |
| 2 | CRAW Live v1 | Old |
| 3 | CRAW Live | Lossless, fastest |
| 4 | CRAW Compact | Old, made on computers only |
| 5 | CRAW Dense | Lossless, smallest |
| 6 | CRAW Live VL | Visually lossless |

Speed and file-size measurements are maintained in the [CRAW format benchmarks](https://github.com/matthew777777/CinematicRAWStudio-Spec/blob/main/BENCHMARKS.md).

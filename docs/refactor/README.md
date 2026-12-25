# Studies

These notes show how RawLens got to where it is: what was compared, what was measured, and what was thrown away. They are most useful when you are about to change something and wonder whether it was tried before.

Two things to know before you read one:

- **Each note describes the code on its date.** Files have moved and defaults have changed since then. [How the app is put together](../CURRENT_STATE.md) describes the app today.
- **They are working notes.** Some are short, some are long and very technical. The title and first paragraph tell you whether you need the rest.

Letters and numbers such as A5, F14 or C9 refer to lines in the [2.0 checklist](release-2.0-checklist.md).

## Camera, focus and exposure

| Note | What it is about |
|---|---|
| [session-study](session-study.md) | Opening the camera and setting up its streams |
| [capture-study](capture-study.md) | Matching each raw frame with its settings |
| [still-chain-study](still-chain-study.md) | Taking several photos in a row |
| [zsl-study](zsl-study.md) | The frame buffer behind zero shutter lag |
| [save-writers-study](save-writers-study.md) | Saving photos in the background |
| [controller-remaining-plan](controller-remaining-plan.md) | Splitting up the large camera controller class |
| [exposure-study](exposure-study.md), [exposure-audit](exposure-audit.md) | PROGRAM and ETTR, compared with their sources |
| [ettr-development-audit](ettr-development-audit.md) | Why ETTR photos were developed too dark |
| [metering-frame-baseline-and-brightness](metering-frame-baseline-and-brightness.md) | Which frame the meter reads, and scene brightness |
| [nikon-metering-audit](nikon-metering-audit.md) | Highlight metering and Active D-Lighting |
| [scene-ae-v2](scene-ae-v2.md) | The learned scene meter |
| [ml-focus-ettr-audit](ml-focus-ettr-audit.md), [raw-exposure-assist-audit](raw-exposure-assist-audit.md) | Peaking, ETTR and zebras, compared with Magic Lantern |
| [raw-average-meter-audit](raw-average-meter-audit.md) | The RAW meter for the whole picture |
| [focus-peaking-rework](focus-peaking-rework.md) | The current focus peaking |
| [photo-autofocus](photo-autofocus.md) | The current photo autofocus |
| [autofocus-research-plan](autofocus-research-plan.md), [autofocus-recovery](autofocus-recovery-2026-11-15.md) | Research before it, and a phone where focus got stuck |
| [custom-afc-plan](custom-afc-plan.md), [custom-afc-research-review](custom-afc-research-review.md) | An own continuous autofocus: design only |
| [flash-study](flash-study.md) | Flash and torch |
| [vendor-keys-study](vendor-keys-study.md) | Hidden settings from phone makers |
| [camera-result-diagnostics](camera-result-diagnostics.md) | What the camera log lines mean |

## Developing photos

| Note | What it is about |
|---|---|
| [jpeg-pipeline-study](jpeg-pipeline-study.md) | The way from raw to JPEG, and where the time goes |
| [jxl-study](jxl-study.md) | JPEG XL for photos and DNG files |
| [opposed-highlights](opposed-highlights.md) | Highlight reconstruction, after darktable |
| [mgc-raw-finish-audit](mgc-raw-finish-audit.md) | A design for finishing photos on the GPU |
| [rapidraw-jpeg-cleanup](rapidraw-jpeg-cleanup.md) | Colour noise and fine detail, after RapidRAW |
| [capture-sharpening-rawtherapee-comparison](capture-sharpening-rawtherapee-comparison.md), [capture-sharpening-rawr-parity](capture-sharpening-rawr-parity.md) | Capture sharpening, compared with its sources |
| [wavelet-rawr-parity](wavelet-rawr-parity.md), [wavelet-rawlens-wiener](wavelet-rawlens-wiener.md), [denoise-source-reaudit](denoise-source-reaudit-2026-11-02.md) | Noise removal |
| [noise-model-photon-audit](noise-model-photon-audit-2026-11-04.md) | Estimating noise, compared with PhotonCamera |

## Merging bursts

| Note | What it is about |
|---|---|
| [hdrplus-parity-todo](hdrplus-parity-todo.md), [hdrplus-scene-auto](hdrplus-scene-auto.md) | HDR+: differences from its source, and automatic strength |
| [hdr-bracket-merge-study](hdr-bracket-merge-study.md) | Merging three exposures |
| [photo-merge-photon](photo-merge-photon-2026-11-04.md) | Merging outside zero shutter lag |
| [mfsr-paper-gaps](mfsr-paper-gaps.md), [mfsr-c9-reference-parity](mfsr-c9-reference-parity.md) | The earlier MFSR, compared with the paper and its reference code |
| [mfsr-wronski-2](mfsr-wronski-2.md) | Attempts to improve on the paper |
| [mfsr-performance](mfsr-performance.md) | Speed and memory |
| [mfsr-exposure-audit](mfsr-exposure-audit.md) | Brightness of merged photos |
| [mfsr-kernelnet](mfsr-kernelnet.md), [tile seams](mfsr-kernelnet-tile-seams-2026-11-15.md), [softness](mfsr-detail-bandwidth-2026-11-15.md) | A neural network that shapes the merge |
| [mfsr-s3](mfsr-s3.md) | Suppressing errors in fine repeating patterns |
| Zipper patterns: [one](mfsr-green-lattice-zipper-2026-11-15.md), [two](mfsr-axis-edge-zipper-2026-11-16.md) | Dotted edges, their cause and the fix |
| [natural texture](mfsr-natural-texture-2026-11-16.md), [sensor grain](mfsr-uniform-sensor-grain-2026-11-15.md) | Keeping the result from looking over-processed |
| [mfsr-polynomial-study](mfsr-polynomial-study-2026-11-18.md) | An experiment with another reconstruction |

The merge that the app uses today, MFSR v2, has its own notes in [`tools/merge/mfsrv2`](../../tools/merge/mfsrv2/README.md).

## Viewfinder and video

| Note | What it is about |
|---|---|
| [vf-native-study](vf-native-study.md), [bgu-study](bgu-study.md) | The Vulkan viewfinder, and an alternative one |
| [shader-optimization/catalog](shader-optimization/catalog.md) | Every GPU shader, with its measured cost |
| [video-study](video-study.md), [raw-video-improvement-research](raw-video-improvement-research-2026-11-01.md) | Both recorders, and ideas for RAW Video |
| [craw-recording-performance](craw-recording-performance.md) | How fast `.craw` files are written |
| [sony-encoded_video-audit](sony-encoded_video-audit.md) | S-Log3 and S-Gamut3.Cine colours |
| [mhc-highlights](mhc-highlights-2026-11-01/README.md) | Cleaner colours around bright reflections |
| [encoded-video-diagnostics](encoded-video-diagnostics.md), [encoded-video-stop](encoded-video-stop.md), [encoded-video-namespace](encoded-video-namespace.md) | Diagnostics, a fix for stopping, and naming |
| [stabilization-replacement-plan](stabilization-replacement-plan-2026-11-13.md) | The plan behind today's stabilization |
| [rawrec-vidultra-study](rawrec-vidultra-study-2026-10-31.md) | What two other video apps do |

## Problems on single phones

- Motorola: [DCG frame rate](motorola-dcg-raw-fps.md), [DCG colours](motorola-20261101-dcg-color.md), [shutter](motorola-20261101-shutter-recovery.md), [capture](motorola-20261101-174213-capture.md)
- vivo: [stripes in video](vivo-encoded-video-raw-pitch.md), [RCD in video](vivo-rcd-portable.md)
- Xiaomi: [memory warnings](xiaomi-20261101-memory-investigation.md), [saving and recording](xiaomi-20261101-save-recording-fixes.md), [a follow-up](xiaomi-20261101-123748-followup.md), [black preview](xiaomi-20261102-encoded-import.md)

## Where the RCD code comes from

An early version of the RCD demosaic was replaced after its origin was questioned in [issue 1](https://github.com/matthew777777/RawLens/issues/1). These notes are kept as the record of that work.

- [Source provenance](rcd-replacement/provenance.md): which public code the replacement is based on.
- [What was removed](issue1-removal.md).
- Plans: [public reference](rcd-public-reference-replacement-plan.md), [independent version](independent-packed-photo-rcd-plan.md).
- The work itself: [log](rcd-replacement/execution-log.md), [design](rcd-replacement/design.md), [correctness](rcd-replacement/correctness.md), [speed](rcd-replacement/performance.md), [result](rcd-replacement/completion.md). The other notes and test data are in the [same folder](rcd-replacement/).
- Later: [recording speed](rcd-recording-performance.md), [an error in saved photos](rcd-saved-photo-trace.md).

## The 2.0 rewrite

[AUDIT](AUDIT.md) lists every change made for version 2.0 and how it was checked. The [checklist](release-2.0-checklist.md) shows what was planned. Test reports are in [`results/`](results/).

## Older files

Large logs, screenshots and some abandoned experiments were removed to keep the repository small. They are still in the Git history, at [`16f1a03`](https://github.com/matthew777777/RawLens/tree/16f1a03acc51a9246e905f1a5bbf320316f670e0/docs/refactor). To get one file back:

```sh
git show 16f1a03acc51a9246e905f1a5bbf320316f670e0:docs/refactor/<path> > <where to save it>
```

# awb-net: learned white balance for frames without camera AWB

Some lenses report no white balance, so photos would come out green or orange. This small network guesses the colour of the light instead.

Own implementation of the time-aware AWB idea (Afifi et al., ICCV 2025): a
~10k-parameter network on log-chroma histograms (cells + gray-edge) plus
capture metadata (EV100, local hour, day of year, flash, the camera's AWB when
present). Their code, weights and S24 dataset are CC BY-NC-SA and are NOT used.
App side: `AwbNet.kt` (+ `AwbNetWeights.kt`), called from
`RawWhiteBalanceFallback.estimateDetailed` when the HAL reports no AWB
(aux lenses, unsettled stills, RAW viewfinder, RAW video); the hand-tuned
posterior stays as the backup and behind Settings > Learned white balance.

Python: `mfsr-refs/venv` (numpy, torch, rawpy, tifffile). darktable-cli for labels.

## Labels (the maintainer's darktable white balance, measured by darktable)
darktable's colour-calibration illuminant xy does not follow the DNG-matrix
convention, so it is not converted. `dt_wb_labels.py` renders every edited DNG
twice (the maintainer's sidecar, and the same sidecar with the illuminant set to
"as shot"); the per-channel ratio is the maintainer's change to the camera AWB.
iPhone 11 DNGs are excluded: darktable's "as shot" fails there (absurd ratios).

    P=../../../mfsr-refs/venv/bin/python; W=/tmp/awb
    # labels.tsv: path, illuminant, x, y, T from the xmp scan (see dt_wb_labels.py doc)
    $P dt_wb_labels.py $W $W/labels.tsv            # ~7 s per render, 3 workers
    cut -f1 $W/dtwb_ratio.tsv > $W/labelled.txt
    $P extract.py $W/lab.pkl $W/labelled.txt
    $P train.py $W/lab.pkl $W/dtwb_ratio.tsv $W/awb.pt --folds 5 --epochs 40 --exclude iPhone --dump $W/cv.tsv
    $P export_kotlin.py $W/awb.pt ../../../app/src/main/java/com/matthew/rawlens/color/AwbNetWeights.kt \
       ../../../app/src/test/resources/awb-net $W/rawdump/manifest.tsv

## Benchmark vs the app's posterior (same photos, Kotlin)
    grep -v iPhone $W/labelled.txt > $W/redmi.txt
    $P dump_raw.py $W/rawdump $W/redmi.txt          # half-size mosaics, Camera2 matrix layout
    WB_DUMP_DIR=$W/rawdump ./gradlew :app:testGithubDebugUnitTest --rerun \
       --tests com.matthew.rawlens.RawWhiteBalanceDumpBenchmarkTest    # AwbNet.enabled decides which
    $P compare.py $W/lab.pkl $W/dtwb_ratio.tsv $W/rawdump/fallback.tsv $W/cv.tsv

## Results (2026-12-09, Redmi Note 15 Pro, 465 labels, 28 folders, folder-held-out)
| angular error vs user | camera AWB | old posterior | net, no camera AWB |
|---|---|---|---|
| all | 1.91 mean / 0.59 med | 7.72 / 5.77 | 3.67 / 2.51 |
| user-corrected (242) | 3.65 / 1.38 | 8.32 / 6.67 | 4.24 / 2.96 |
| night EV100<6 (30) | 0.84 / 0.00 | 15.39 / 15.94 | 5.64 / 4.61 |
The camera's own AWB already matches the maintainer's edits best, so it is kept
whenever present; the net replaces only the posterior. Night data is thin (30).

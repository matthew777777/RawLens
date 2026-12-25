# DualGreen video demosaic prototype (numpy)

DualGreen turns raw frames into colour video. This folder holds the Python version that the shader was developed from.

Reference maths for `app/src/main/assets/shaders/vf/vf_dualgreen.comp` and the
DG_DELTA path in `vf_mhcyuv.comp`, plus the colour-moire guard prototype.

- `proto.py` RCD (RawTherapee algorithm) + MHC helpers, GT = real RAW binned 2x2.
- `app_path.py` the app's current MHC (coherent green `app_green` + `app_chroma`).
- `green4.py` `eg()` = DualGreen luma green, `x2()` = DualGreen output.
- `video.py` video metric: Y full res + CbCr 4:2:0, luma zipper %.
- `down.py` 1440p / 1080p downscale evaluation.
- `guard.py` moire guard; `sguard(c, 0.08, 3, 5)` = chosen CFA-only variant.
- `bench.py`, `run2.py`, `run8.py` zone plates + Pixel panel + test-RAW bench.
- `render2.py` DNG -> PNG with mhc / dualgreen / dualgreen_guard / rcd.

Scripts expect the test PGMs/DNGs at the paths inside them (local data, not in git).

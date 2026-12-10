# Block-CFA burst merge: original samples vs remosaic first (2026-12-08)

Question: for Quad (2x2) and Hexadeca (4x4) sensors, should MFSR / LK-R Lite merge the
original block-CFA samples, or remosaic every frame to Bayer first (rawr `CfaRemosaic.h`)?

`synth_compare.py`: procedural linear-RGB ground truth (band-limited zone plate, colour texture,
sharp-edged colour patches with fine luma bars) at 4x oversampling; frames = known quarter-pixel
shifts (up to 1.5 px), box-integrated, CFA-sampled, Poisson-Gaussian noise. Every method uses the same
regularised least-squares merge with the known motion (bilinear warp model) at 1x (sensor grid);
regularisation swept per method, best shown. `remosaic_cli.cpp` = rawr's remosaic (Detail for quad,
High for 4x4) on each frame, then read as RGGB.

```
c++ -std=c++17 -O2 -pthread remosaic_cli.cpp -o remosaic_cli
python -I synth_compare.py ./remosaic_cli --size 160 --frames 1,4,8
```

PSNR (dB) vs ground truth, size 160:

| frames | Bayer sensor | Quad direct | Quad remosaic->Bayer | 4x4 direct | 4x4 remosaic->Bayer |
|---|---|---|---|---|---|
| 1 | 20.57 | 19.44 | 17.16 | 19.27 | 15.52 |
| 4 | 25.46 | 23.66 | 19.10 | 21.14 | 16.66 |
| 8 | 26.67 | 26.26 | 19.98 | 24.02 | 17.50 |

- Direct merge wins at every frame count; with 8 frames Quad direct is within 0.4 dB of a true
  Bayer sensor, 4x4 within 2.7 dB.
- Remosaic first caps the merge: the remosaic itself matches the ideal Bayer samples to only
  17.9 dB (quad) / 15.5 dB (4x4) on this content, and that error is scene-dependent (identical in
  every frame), so merging cannot average it away. More frames barely help (+2.8 dB from 1 to 8).
- Absolute numbers are low because the single-frame regulariser is a weak demosaicer; only the
  comparison matters. Motion is known here: alignment on block-CFA data is still to be tested.

Real data: `LapisRootCameraWorker` debug `burst200-request` (N) keeps N+1 original 200 MP
frames (`burst200_XX.raw16`, 16320x12240 LE uint16, GBRG 4x4, + json). First burst (2026-12-08)
was dark and static -> deleted; needs a bright handheld scene.

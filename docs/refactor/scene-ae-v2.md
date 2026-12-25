# Scene-referred auto exposure v2 (learned, 2026-12-08)

Replaces the percentile heuristics in `AdaptiveDevelopmentExposure` (2.4.67:
p5–p95 log average, p99/p95 highlight guards, low-key x0.25 damping, night
tier, HDR-scene detector, ISO 12232 SNR gate). Same entry points, new core:
`SceneExposureModel` (features + 115→48→32→1 MLP, pure Kotlin, ~7k weights).

## What "scene-referred" exposure means here

The develop multiplies normalised camera-linear RAW by `2^EV` before the
display transform (Sigmoid/AgX/ACES/OpenDRT). The meter decides that EV. It
runs for single frames, both viewfinders, HDR+/MFSR/LK-R merges and HDR
brackets, so VF == photo by construction.

## Research notes

| Source | Domain | Idea | Kept |
|---|---|---|---|
| PhotonCamera `AutoExposureCurve` | display-referred | fill-weighted average gain, noise/max gain clamps, Reinhard + top-0.5 % white point, adaptive knee from clipped fraction | clipped fraction as a feature; no display-domain gain |
| PhotonCamera `LinearExposure` (motion v2) | linear | gain = sqrt(max(1,mid/p50)·max(1,hi/p90)) | percentiles as features |
| rawr `RawrAutoExposure.h` | scene-referred capture loop | meters level − log2(realised exposure) = absolute scene level; night key offset smoothstep EV100 7→0 down to −1.7 EV; outdoor highlight headroom | **absolute EV100 input; night key offset in the oracle** |
| HDR+ (Hasinoff et al. 2016) | capture AE | learned from ~5k hand-tuned scenes (nearest neighbour on features), tone mapping does the rest | learned mapping features→EV |
| Night Sight (Liba et al. 2019) | low light | brighten night scenes but keep them looking like night; brightness rises with scene lux | night intent in the oracle |
| Onzon, Mannan, Heide, CVPR 2021 "Neural Auto-Exposure" | HDR capture | small network on multi-scale histograms predicts exposure, trained end-to-end through a simulated sensor | histogram + zone features, sensor simulation |
| Classic photography (incident metering, ISO 2720 K=12.5, ISO 2720/12232) | — | a reflected meter confuses snow with grey and a black cat with grey; an incident reading under the subject's light does not | **oracle = incident reading** |

The key gap in 2.4.67: the meter only saw *relative* levels, so it could not
tell a dark room from a dark object, a snow field from a grey wall, or night
from a low-key day frame. It guessed with histogram shape plus the SNR gate.
Every capture carries its absolute exposure (ISO, shutter, f-number), so
v2 gives the meter the frame's absolute level, EV100.

## Data: synthetic, physically scaled scenes (`tools/models/scene-ae`)

* `scenes.py`: 20 scene types: sunny, overcast, backlit, snow/beach, low-key
  day, shade portrait, indoor bright/dim/window, dusk, sunset, night street,
  night dark, neon, stage, fog/flat, document, sky-heavy, black-on-white,
  white-on-black, sun/glare in frame and indoor with large clipped
  fixtures. The last two were added after a data gap: in the first set,
  almost every frame with 1–5 % clipping was a genuinely overexposed one
  (neon, white subject, stage). The model therefore learned "clipped
  means overexposed" and pulled a well-exposed dim day frame with a clipped
  sun down 1.4 EV. Its labels were right; the frames it needed were
  missing. Each one is built in grey-card units with an absolute key
  EV100 range, reflectance textures, illumination fields (sun/shade, lamp
  pools, window falloff), emitters (lamps, sun, moon, neon, windows, sky) and
  subject masks. About 30 % are portrait compositions, and half are
  mirrored.
* `camera.py`: the phone capture. A device calibration scatter of ±0.35 EV;
  an imperfect capture AE: mean-target; 15 % highlight-protecting;
  12 % RawLens-style ETTR (p99.5 to 0.8–0.95, up *or* down, so
  low-contrast scenes land bright); 12 % gross error −3…+2.5 EV; a
  shutter/ISO program with handheld/night caps; illuminant CCT → raw RGB;
  Bayer RGGB; shot + read noise; 10/12-bit quantisation. 40 % are burst
  merges (noise/√N, fractional precision) and 12 % HDR merges (clip ceiling
  2–16×).
* `make_dngs.py` writes real DNGs (libraw-readable, with ISO, shutter,
  f-number and AsShotNeutral) plus `labels.csv` with the oracle EV. They are
  for the in-app DNG import, darktable, or any other develop.

### Oracle (the "taste", in one place: `camera.oracle_ev`)

`EV* = argmin_EV (EV − EV_key)² + 4·Ō(EV) + 1·Ū(EV)`

* `EV_key = log2(0.18 / grey_raw) + night(key EV100)`: an incident reading.
  The grey card under the key illuminant lands on middle grey.
  With a focus point (a tap, or the centre when centre weighting is on),
  the tap decides 75 %. Its target is half a spot reading (the tapped
  ±0.15 window's median to middle grey, the phone convention) and half
  the incident reading of the light at the tap, so tapped snow is not
  greyed. Training taps fall on the subject (50 %), the centre, or random
  spots. v1 only tapped the subject, which usually shares the scene's
  light, so the model learned to ignore taps.
* `night(E) = −0.75·smoothstep((8 − E)/10)`: nothing changes at EV100 ≥ 8,
  −0.75 at EV100 ≤ −2 (rawr / Night Sight intent). It was −1.5 until the
  real-photo check showed the maintainer lifts night shots more (below).
* `Ō` is the mean overshoot in stops above diffuse white (scene-linear 1.0)
  of every non-point-emitter pixel (sky and windows included). Broad skies
  pull exposure down, while lamps, the sun and neon may clip. Pixels **the
  capture already clipped** are excluded, because darkening cannot bring
  them back and only greys them. v1 of the oracle missed this: in a dim day
  frame, 3 % of clipped sun cut the lift from +1.9 to +0.1 EV, the same
  "too dark with strong highlights" failure testers reported on 2026-12-05.
  `ToneLookTest.smallClippedSunDoesNotVetoTheLift` pins it.
* `Ū` is the subject's mean undershoot below 0.02, weighted by
  √(subject area).

**Sky-protection bias (user slider, 0.60–1.00, default 0.85).** Each
training scene draws a slider value `s` (40 % at the default). The oracle
then uses diffuse white `1.0·s/0.85` and highlight weight `4·(0.85/s)^4`. The
model gets `log2(0.85/s)` as one extra input, so the slider tells the meter
how hard to hold broad highlights. At the default, labels equal the
unbiased oracle; frames without broad highlights barely move at any value.
Example labels for 0.60 / 0.75 / 0.85 / 1.00: backlit +0.52 / +0.90 /
+1.10 / +1.32; indoor window +2.78 / +4.30 / +4.72 / +5.02; a sky-heavy
frame whose sky already fits stays at +0.50…+0.56.

The meter sees only what the app sees: the noisy, clipped, quantised CFA,
capture EV100 (hidden 15 % of the time, because some paths lack metadata)
and the focus point.

## Features (`features.py` == `SceneExposureModel.features`)

48-bin log2 histogram [−14, 4), 8×6 zone log means relative to the frame
mean, frame log mean and geometric mean, 8 log percentiles, clipped fraction
and log2 ceiling, absolute EV100 of the geometric mean (+ known flag), and
the focus flag/x/y/zone level, and the sky-protection bias. Total: 115. Kotlin parity is tested against
a Python fixture.

## Model

MLP 115→48→32→1, SiLU, dropout 0.1, AdamW wd 1e-3, Huber(0.5), 80 epochs,
7,169 weights (28 KB). It predicts a **residual on "geometric mean to middle
grey"** (weight blob `SAE2`), so the exposure-follows-level part is exact by
construction. Without it, flat frames out of distribution were not
monotonic: code 120 → +0.26 and code 237 → +0.64.

## Results (2026-12-08)

Shipped weights `SceneExposureWeights.kt` sha 760d8e6576fd4ba7 (`sae5`):
41k synthetic captures plus 448 user-labelled real captures with 1,317
exposure-shifted copies (weight 20). On 6.6k held-out synthetic captures:
MAE 0.57, misses > 1 EV 16.6 %. The old meter scores MAE 1.19 and 40.5 %.
Per type (new / old): sun-glare 0.50 / 3.11, indoor window 0.90 / 2.42,
snow 0.34 / 0.78, night dark 0.51 / 1.48, stage 1.38 / 1.87 (still
+1.0 too bright). The older synthetic-only numbers below are kept for
history.

Training used 41k synthetic captures at 256×192; validation used 6.6k
held-out captures (different seeds).

| | MAE | RMSE | \|err\| > 0.5 EV | \|err\| > 1 EV |
|---|---|---|---|---|
| old 2.4.67 meter (replica, given true noise) | 1.19 | 1.69 | 66 % | 41 % |
| new learned meter | 0.50 | 0.70 | 38 % | 12 % |

Per type (MAE new / old): snow 0.28 / 0.77, indoor window 0.79 / 2.42,
stage 1.04 / 1.76, sun-glare 0.47 / 3.24, indoor lamp 0.42 / 1.10, black on
white 0.24 / 1.09, white on black 0.55 / 1.06, night dark 0.50 / 1.41,
night street 0.56 / 0.94, plain surface 0.85 / 1.04 (inherently ambiguous).

Remaining weak spots: stage (+0.59 bias, too bright), low-key day (+0.53),
indoor window (−0.62), plain surfaces, and a small dark-end dip on perfectly
flat frames (code 80 → +1.39, code 100 → +1.91). A fully clipped frame gets
+1.35; it renders white at any EV.

Real DNGs (no labels, eyeballed): night street 194618 (scene EV100 −0.9)
goes to −0.42 (blue-hour look; the app's old meter gave about +0.33 with
its noise gate). Daylight frames get +0.9…+2.7, close to the old values
where the old 1.5 cap did not bind.

Iteration log, each round found by a test:
1. Labels v1 penalised already-clipped pixels, which made dim frames with a
   clipped sun dark. Fixed in the oracle.
2. Data gap: clipped frames were almost always overexposed ones. Added
   sun_glare and indoor_lamp.
3. Taps were only ever on the subject. Taps now land on random spots, with
   spot + incident semantics.
4. Flat frames were non-monotonic. Switched to the residual target and
   added plain_surface.

## Real-photo check against the maintainer's own edits (2026-12-08)

`tools/models/scene-ae`: `eval_all.py` measured 1,538 real captures on the Mac
(Redmi Note 15 Pro, iPhone 11, Pixel 4a, Galaxy S8, HDR+ set, RawLens
bursts), one frame each. Labels come from the maintainer's darktable work. The
`.dng.xmp` sidecars (`xmp_labels.py`) list each edit, and darktable-cli
renders it small. `dt_labels.py` then finds the correction EV at which the
app's default Sigmoid curve (`app_sigmoid_curve.tsv`, from
`AgxDisplayTransform.scopeCurve`) reaches the same median display
brightness. That gives 448 labelled captures in 45 shooting folders. The
darktable exposure slider alone is **not** a usable label. It correlates
only 0.39 with the final brightness, because AgX, the tone equaliser and
levels also move it.

Scored with whole folders held out (`train.py --real ... --real-folds 5`):

| meter | MAE | \|err\| > 1 EV | Android only |
|---|---|---|---|
| old 2.4.67 meter | 0.70 | 13 % | 0.64 |
| synthetic-only learned | 0.84 | 43 % | 0.71 |
| + user labels | 0.74 | 22 % | 0.65 |
| + user labels, exposure-shifted copies, night halved | 0.74 | 21 % | 0.64 |
| **shipped**: ETTR-aware data + all of the above | 0.76 | 23 % | 0.68 |

Findings, each fixed in the data:
* **Night:** the maintainer lifts night shots +1.8 EV, and the −1.5 EV night key
  left them 1.0 EV darker. Halved to −0.75; night error is now −0.19.
* **Labels alone teach the net to ignore exposure.** A user label is a
  final brightness, not a capture level. `real_aug.py` adds each labelled
  capture at −2, −1 and +1 EV (values × 2^s clipped at white,
  EV100 − s, label − s).
* **Bright plain frames:** a flat frame at 60 % of white got +0.75, against
  −2.5 for its neighbours. The simulated "ETTR" only ever lowered
  exposure. RawLens ETTR raises it until p99.5 reaches about 0.9, so
  low-contrast ETTR frames were missing from the data.
* Final: night error −0.12 EV (old −0.21). The bright plain-frame glitch is
  gone; plain frames now get steadily less lift as they get brighter.
  Bright day frames still come out +0.52 EV brighter than the maintainer's edits.
* Taste differences that held across folders still remain. Bright day
  frames (EV100 ≥ 13) come out +0.5 EV brighter than the maintainer's edits, the
  same as the old meter. Low-contrast frames come out brighter too. A
  4-parameter taste calibration did not generalise across held-out folders.

The decision (2026-12-08) was to ship the learned meter retrained with these
labels, not the old meter or a 50/50 blend (blend MAE 0.69, Android 0.59).

### Highlight threshold sweep (rejected, 2026-12-08)

The DCG palm frame 133858 (bright clouds over grass) gets +0.46 EV; by
eye, +1.0…+1.3 looks right. The idea tested: let broad highlights cost
only above 1.5× or 2× diffuse white, since the Sigmoid still renders
detail there. The same scenes were relabelled (`gen.py` `yw` columns,
`train.py --label-col`) and scored against the maintainer's edits with folders
held out:

| white threshold | real MAE | \|err\| > 1 EV | palm 133858 |
|---|---|---|---|
| 1.0× (shipped) | 0.76 | 23 % | +0.46 |
| 1.5× | 0.80 | 33 % | +0.60 |
| 2.0× | 0.79 | 32 % | +0.66 |

Both match the maintainer's edits worse and fix the palm by only +0.2 EV, so 1.0
stays. The palm miss lies elsewhere; it is still open.

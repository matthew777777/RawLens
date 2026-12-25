# PROGRAM AE and ETTR: reference audit (2026-10-22)

Historical A1/A2 baseline. For the 2026-10-25 F15 source recheck, current
working-tree default, explicit approximations and minimum-channel extension,
see [the F14/F15 audit](ml-focus-ettr-audit.md). Its findings supersede the
older ETTR parity/default claims below.

Every number and heuristic in the PROGRAM loop (RawProgramMeter,
ProgramAeSolver, AutoExposureBalance, controller loop) and ETTR (RawEttr,
EttrLoop) checked against non-AI references.

## References (pinned)
| Ref | Revision |
|---|---|
| libcamera Raspberry Pi AGC: `src/ipa/rpi/controller/rpi/agc_channel.cpp` + tuning `vc4/data/imx477.json` (BSD-2-Clause / LGPL) | `0bf3fc5` (2026-10-15) |
| Magic Lantern `modules/ettr/ettr.c` | `142472e` (2026-09-16) |
| PhotonCamera `IsoExpoSelector.java` | `b2eff821` (earlier study) |
| ISO 12232:2019 (saturation-based speed: H_sat = 78/S; standard output: mid-grey H = 10/S) | standard |

## PROGRAM

| Item | RawLens | Reference | Verdict |
|---|---|---|---|
| Brightness signal | pooled-green mean of RAW mosaic (centre/avg/spot) | libcamera: Rec.601 Y from region RGB sums, AWB-corrected, **iterated** with saturation modelled (`computeInitialY`, 8 passes) | partial: green-only mean ignores saturation non-linearity |
| Target | 0.18 linear x 2^bias, default bias **+0.5 EV** (0.255) | libcamera y_target 0.16-0.17 (lux-dependent); ISO 12232 saturation-based mid-grey = 10/78 = 0.128 of clip | **unreferenced**: +0.5 EV default rests on "stock runs dark" |
| Highlight protection | `HIGHLIGHT_GUARD` 0.9 on hottest channel, brighten-only cap | libcamera constraint modes: inter-quantile mean of Y over q 0.98-1.0 vs y_target (LOWER 0.3 normal; UPPER 0.8 in "highlight" mode) | **unreferenced number**; reference has a defined percentile-band constraint |
| Step caps | MAX_STEP 2 EV (fast start), 1 EV (tracking), converged tol 0.12 EV | libcamera: one-shot gain to target (capped x10 per pass), startup_frames=10 at speed 1; stable_region | step caps unreferenced |
| Smoothing | EMA alpha 0.5 on brightness **plus** 10 Hz glide (40 % per tick, max 1/8 EV, snap 1/24 EV) **plus** step cap | libcamera: one filter on total exposure, speed 0.2, sqrt(speed) within +-20 % of target, fast desaturate (x0.4) when clipped | **three stacked unreferenced dampers**; reference uses one filter with a defined fast-reduce path |
| Fast start | first sample jumps with full 2 EV authority | libcamera: speed 1.0 for startup_frames (10) | same idea, different numbers |
| Cadence | 250 ms tracking / 1000 ms converged, doubled when sampling is slow | libcamera: every frame | RawLens-specific (CPU sampling cost); acceptable, measured |
| Shutter/ISO split | PhotonCamera handheld curve (1/30 -> 1/15 s) + balance slider + focal scaling | libcamera exposure modes (shutter/gain stage tables, flicker periods) | 1/30 & 1/15 referenced; balance multiplier, focal scaling, PHOTON_CAP_RAMP_STOPS 4.0 unreferenced |
| Flicker avoidance | none | libcamera rounds shutter to flicker periods | **gap** |
| Clipped frame recovery | darkening limited to the step cap | libcamera desaturate: exposure x0.4 at once when target unreachable | **gap** |

## ETTR

| Item | RawLens | Magic Lantern | Verdict |
|---|---|---|---|
| Percentile / channel | 99.9 %, max RGB | `1000 - ignore`, ignore=1; GRAY_PROJECTION_MAX_RGB | matches |
| Target | 0.3 EV below clip (0-2) | `MIN(level, -0.5)`, default level -1 EV | **E1 (open)**: more aggressive than ML allows |
| Clipped frames | -headroom per update (-0.3 EV) | 12 lower percentiles + previous-frame differences extrapolate the true overshoot, up to -10 EV | **E2 (open)**: slow recovery |
| Step clamp | 2 EV per update; converged 0.15 EV | ML applies the full correction (single shot) | unreferenced clamp |
| Shutter/ISO priority | longest safe shutter at min ISO, then ISO | ML: shutter up to `auto.ettr.max.tv`, then ISO (same order) | matches in order |
| Handheld limit | gyro: 0.006 rad x 24/f_eq, x2 with OIS, 0.01 rad/s deadband | ML: user shutter limit (default ~1/30 s-class), no gyro | RawLens extension; blur-angle constants unreferenced |
| Noise floor | none | midtone SNR >= 6 EV, shadow SNR >= 2 EV limits (allow some clipping rather than noisy mids) | **gap** |

## Proposed (behaviour changes)
1. PROGRAM: replace the EMA + glide + step-cap stack with libcamera's
   single total-exposure filter (speed 0.2, sqrt near target, startup
   frames at 1.0, desaturate x0.4), and its Y-target + q0.98-1.0 highlight
   constraint instead of HIGHLIGHT_GUARD 0.9. Default target from the
   reference (0.16-0.17 Y), i.e. drop the +0.5 EV default bias unless the maintainer wants it as a look.
2. PROGRAM: add flicker-period rounding (libcamera divideUpExposure).
3. ETTR: Magic Lantern target clamp (<= -0.5 EV), the multi-percentile
   overexposure extrapolation (E2), single-shot correction, and the
   midtone/shadow SNR limits.
4. Keep, documented as RawLens extensions: gyro handheld ceiling, sampling
   cadence back-off.

## Done: PROGRAM on libcamera RPi AGC (A1, 2026-10-22)
Decision: no +0.5 EV default (the profile default was already 0.0; only a
stale doc said +0.5). `ProgramAgc` ports computeGain (Y target 0.16,
8 iterations, x10 cap, saturation modelled on the frame green histogram),
the constraint modes (NORMAL default: lower bound q0.98-1.0 >= 0.3;
HIGHLIGHT adds the 0.8 upper bound), filterExposure (speed 0.2 per frame,
sqrt near target, 2 % stable region, 10 startup frames at speed 1), the
x0.4 desaturate step, and flicker rounding from Camera2 scene flicker.
Removed with no reference: brightness EMA, 2/1 EV step caps, glide
(0.4 / 1/8 EV / 1/24 EV), HIGHLIGHT_GUARD 0.9. Kept: PhotonCamera ISO /
shutter curve, profile balance/locks, metering zones. SPOT/CENTER samples
now carry a 16k-sample full-frame histogram for the constraints.
Device verification pending (phone disconnected at commit time).

Changed 2026-12-23 (brightness flickered in P, S and Night):
filterExposure, its startup frames and the x0.4 desaturate step are replaced
by `ProgramExposureGlide` (critically damped in EV, hold band at rest).
Constants are ours, not tuned on a phone yet.

Added 2026-12-23 (not built or phone-tested yet):
- Subject metering: tapped point, else tracked face. SPOT follows it, CENTER and
  AVERAGE give it half the say in EV, HIGHLIGHT ignores it. P, S and Night.
- `ExposureQuality` ("Smart exposure" in the PROGRAM panel, per lens, default on):
  shutter / ISO in P, and up to 1 EV highlight headroom in P and S, from our noise
  fit, the night motion meter and the merge length. Night keeps its own schedule.
- PROGRAM reads every 100 ms while the light changes, 250 ms at rest.
Ours, no reference: the information score, CLIPPED_TAIL_EV 2, NOISE_KNEE_ISO 400,
SWITCH_GAIN 0.05. Checked only in a Python closed-loop simulation.
- Flash fix, same day (Redmi DCG14 logs 19:03 / 19:08: sensor lines 3345 -> 2243 -> 2677 on
  consecutive frames): the smart shutter and the HAL's 60 Hz reading swapped shutter for ISO in one
  frame, several times a second. Now a shutter cap needs 0.5 EV and 2 (shorter) / 5 (longer) agreeing
  readings, a lamp period 6, and the shutter moves at most 0.06 EV per frame with ISO making up the
  rest. That one part arrives a frame before the other is assumed, not proven; `VF flash:` in the log
  lists the frames of any flash that is left.

## Done: ETTR on Magic Lantern auto ETTR (A2, 2026-10-22)
`MagicLanternEttr` ports auto_ettr_get_correction (single-ISO path):
99.9 % percentile of per-pixel max(RGB) (new Bayer-quad sampler, 1/64 EV
log histogram, ~21.6k quads), target min(level, -0.5 EV) with default
level -1 EV (setting floor 0.5 EV, values 0.5/1/1.5/2), full correction
(the +-2 EV clamp is gone), overexposed-frame extrapolation from the 12
lower percentiles of the last good frame with ML's sanity checks and the
-log2(1 + p^2) fallback (>= -10 EV), midtone 6 EV / shadow 2 EV SNR
limits with DR = -1/2 log2(O) from the Camera2 noise profile (ML uses the
DxO DR table). Closes E1 and E2. Kept, RawLens-specific: shutter-first /
ISO split, gyro handheld ceiling, converged tolerance (cadence only).
Device verification pending (phone disconnected at commit time).

## Hand shake moved the brightness (2026-12-24)

Log 2026-12-24 02:17, PROGRAM, dark room: the shutter swung 66.7 <-> 14.0 ms several times in 5 s. 14.0 ms is
1/15 s x 2^-2.25, the floor of PhotonCamera's hand-shake factor. Three faults together:

- `CameraMotionTracker.filteredShakiness` spans about five gyro samples, and went straight into
  `ExposureBalanceLimits.shutterMaxNanos`. Live limits now use `steadyShakiness` (1 s) through
  `PhotonExposureRules.FactorHold` (follows changes of 0.5 EV or more).
- The largest total exposure was ISO max x that shutter, so in the dark each tremor changed the brightness by up
  to 2.25 EV. It is now counted with `darkShutterNanos`, the limit without shake. Shake and motion shorten the
  shutter only while ISO can make up for it, never into digital gain: develop meters the plain RAW and adds the
  gain on top, so that would brighten the picture. The price: more motion blur in the dark, most of all in
  DCG14, where the ISO runs out early.
- `ProgramAeLoop.slew` ended by clamping to the shaking limit, and `retune` skipped it. Both now keep the
  0.06 EV per frame, except where the light itself needs a longer shutter at once.

The viewfinder also drew an image with the previous frame's ISO and shutter when its own result was not in yet
(one dark, then one bright frame). It now takes the matching result, else the exposure the frame was started with
(`onCaptureStarted`), as long as the camera reports what it was asked for. DCG14 sets exposure outside the request,
so there it still uses the newest result.

Python simulation, 20 runs of 60 s with random tremor: brightness swing 2.25 EV before, 0.00 after; largest shutter
step 2.25 EV per frame before, 0.06 after. A model, not the Kotlin code; the unit tests have not been run and no
phone has seen it.

## ISO too high in PROGRAM (2026-12-25)

Redmi log 18:19-18:27, Smart exposure on: 1/100 s at ISO 4500-6500 for seconds, at the right brightness. Two faults
in the split, both in `ExposureQuality`:

- Hand shake counted twice: it lowered `shutterMaxNanos`, and that lower limit was then also read as motion. Measured
  motion (picture flow and gyroscope) now decides alone, up to `darkShutterNanos` (the lens limit, at most 1/15 s).
  A scene measured as still gets that limit in full. Without a motion reading the shake limit still applies.
- The lamp rounding came after the choice, so 19 ms became 10 ms at twice the ISO. Only whole lamp periods are
  compared now.

Shake is halved for OIS only when the stabiliser really runs: with OIS on "Auto" this phone reports it off.
`PROGRAM split` in the log gives motion, limits and lamp period every 2 s. Checked with unit tests, not on a phone.

# POCO F7 (onyx) full-resolution and 60 fps modes

> Repository context: [current source state](../CURRENT_STATE.md). Unverified on hardware at
> the time of writing: every claim below about the HAL accepting these routes needs an
> on-device capture before it counts as proven.

Input: `f7_cam0_values.txt`, a cam0 `CameraCharacteristics` dump from a POCO F7.

Sources read for the unlock recipe: MiCode `vendor_qcom_opensource_camera-kernel`
(branch `onyx-v-oss`) and the `xiaomi-onyx-dev/android_kernel_xiaomi_sm8735` trees
(the modern QCOM camera kernel is generic — sensor register tables live in userspace
HAL config, so the load-bearing evidence is in other apps' Xiaomi implementations):
PhotonCamera (bjzhou) `UltraHighResolutionProfiles.kt` — its Xiaomi 17 Ultra Ultra-HD
profile — and rawr's `xiaomi_17_ultra.json` / `xiaomi_15_ultra.json` device profiles.
Both use the identical recipe below; the kernel trees confirm the sensor is a
generic-ioctl-driven IMX882 (8192×6144 Quad Bayer, full-res readout 15 fps class),
which matches the dump's mode rows 0/1 @15.

## What the dump proves

- Sensor-mode table (`org.quic.camera2.sensormode.info.SensorModeTable`, stride 3):
  modes 0/1 are 8192×6144 @15 (the two 50 MP rows), mode 5 is 8192×4608 @15, modes 2–4 are
  the binned 4096×3072 @30 family, modes 6–8 are 4096×2304 @30, mode 9 is 4096×2304 @60,
  modes 10–12 are 4096×2560 (30/30/60), modes 13/14 are 1920×1080 @120/@240.
- Advertised RAW streams (`xiaomi.scaler.availableRawStreamConfigurations`) stop at the
  binned sizes: 4096×3072, 4096×2304, 3264×2448, 3264×1836 (RAW10/RAW_SENSOR/RAW12).
  No RAW table offers 8192×6144 or a 60 fps-only size, while HEIC lists 8192×6144 —
  the stock 50 MP photo path exists in the HAL, just not as an app RAW stream.
- 60 fps is a first-class sensor mode, not a video-only crop: `StreamBasedFPSTable` lists
  4096×2304 at 60, `CustomHFRFpsTable` heads at 4096×2304/3840×2160 @60, and
  `com.xiaomi.camera.dynamicFps` includes 60. The 60 fps video rows read the
  4096×2560 sensor crop (`VideoConfigurationsTable`).

## Routes added

1. **Device profile `poco_f7`** (Settings → Lenses → Load device profile), main camera only:
   - `1x` — cam0 at the advertised binned 4096×3072.
   - `H1x` — the PhotonCamera/rawr Xiaomi recipe in a session of its own
     (`separateSession=true`, block 1 = HAL-remosaiced Bayer): operating mode 0, photo stream
     use case `0x80103`, a small drained companion stream repeating beside the photo output
     during the settle, and on the still:
     `org.codeaurora.qcamera3.sensor_meta_data.current_mode = [0]` (int32 array — row 0 of
     the dump's sensor-mode table, 8192×6144@15) plus `xiaomi.remosaic.enabled = 1` (byte).
     Mode 0 without the row key configured the stream but left the sensor binned
     (2026-12-13 device screenshot: the picture in one quadrant). Logcat 2026-12-13 also
     showed the mixed-session variant starving the binned preview after the still (sensor
     latched in row 0, camera error 4) — hence PhotonCamera's separate session. Focus must
     converge *inside* that session: holding the viewfinder's dioptre value across the
     teardown left the lens moving at exposure (`lensState=1`, uniformly soft stills), so
     the settle preview runs AF with a trigger, fires early on `PASSIVE_FOCUSED`, and the
     still holds that session's converged distance (1500 ms max wait).
     `FullSizeBinnedGuard` is armed (`binnedGuard`) and handles both binned layouts
     (tight-packed and quadrant), saving the frame at its real 12.5 MP size with a status
     line instead of a fake 50 MP while the mode is being sorted out.
   - `60fps` — cam0 at the advertised 4096×2304 with `rawPreviewFps = 60`, which selects
     sensor mode 9 through the advertised `[60,60]` AE range.
   Matching is by model (`25053PCD1G`/`25053PCD1I`) or by `Build.DEVICE = onyx`.
   The profile leaves the RAW format on Auto (RAW_SENSOR); RAW12 is a per-lens choice in the
   lens picker (the dump lists it at every binned size) and applies to the live binned
   stream — the 50 MP still reader stays RAW_SENSOR. Whether the HAL delivers true 12-bit
   codes or 10-bit data in a 12-bit container is unverified on device.
2. **`XiaomiUltraRaw50` extended to onyx**: the Settings → Photo "50 MP RAW" toggle now
   appears on the F7. It is the 14 Ultra *shape* (still-only session) at operating mode 0
   with the generic Qualcomm keys plus the same `current_mode = [0]` still key, with one
   guard: the 8192×6144 fallback
   size is only taken when the lens's own sensor-mode table lists a ≥30 MP mode, so the
   8 MP ultra-wide keeps its normal session. A profile H lens open takes precedence over
   the toggle reader (`xiaomiRaw50Size` returns null while a photo lens is open).

### Native Quad probe (on profile load)

Loading the profile also probes the second full-res row rootlessly: one unsaved still with
`current_mode = [1]` and no remosaic key, judged by `NativeQuadProbe` — within each aligned
2×2 block a Quad mosaic carries one colour (median within-block deviation < 8% of block
mean) while a HAL-remosaiced Bayer frame carries R,G,G,B (deviation > 15%); flat or dark
frames are inconclusive. Only a Quad verdict adds the `H1xQ` lens (50 MP without remosaic,
block=2, app remosaics / merges fit the Quad samples); Bayer or inconclusive leaves the
profile as loaded and says so on the status line. Re-loading the profile re-probes (the
static apply deletes profile virtuals first).

## Merges at 50 MP

- **LK-R**: the existing full-size burst (`FullSizeBurst`) collects H-stills one after
  another and merges them whenever the engine is on — there is no separate 50 MP merge
  switch; on the F7's Bayer frames it takes `mergeBayerFrames`.
- **Classic MFSR**: now joins the full-size burst on already-Bayer frames (block 1 only)
  via `MfsrMerge.prepareDecoded`/`mergeDecoded` — the same decoded engine the offline-take
  path uses — with the linear-RGB DNG/JPEG tail shared with LK-R.
- **HDR+**: still single stills on full-size lenses. Its live tail
  (`HdrPlusZslSaveJob`) consumes Camera2 `Image`s, and full-size stills arrive as
  app-owned copies with no Image left; the shutter log line says so.
- The toggle route (route 2) is single-still: discrete stills against its 8192×6144
  repeating reader are the proven shape only as singles. H1x is the merge route.
- Photo binning still applies to single H stills when enabled; merge bursts keep the
  full sensor frames.

## On-device checks still needed

- H1x: does the still come back genuinely 8192×6144 Bayer with `current_mode = [0]` on it
  (logcat `Full-size still keys applied=[..., org.codeaurora.qcamera3.sensor_meta_data.current_mode, ...]`)?
  Mode 0 alone is proven to stay binned (2026-12-13 screenshot: picture in one quadrant; the
  guard now saves that at 12.5 MP with `SENSOR STAYED BINNED` instead of the broken quadrant
  frame). Does focus/AE from the viewfinder carry? Does the decision frame + companion
  behave (no `full-size session keys rejected`)?
- If row 0 also comes back binned, try row 1 (the dump's second 8192×6144 row), then the
  13 Ultra's module key (`xiaomi.app.module = 65535`), then `xiaomi.quadcfa.enabled`.
- 60fps: `RAW_FPS_SELECTION` log line must show the `[60,60]` range applied, and the
  measured RAW fps diagnostic should hold ~60.
- Toggle route: `READY • 50 MP RAW` with the same `current_mode` still key and the same
  quadrant-guard outcome while the sensor stays binned.
- Merges: LK-R and MFSR presses on H1x log `Full-size <engine> burst saved` with the
  merged dimensions; memory refusals degrade to a single still by design.

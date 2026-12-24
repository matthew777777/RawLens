# Low-power viewfinder plan (2026-12-22)

Status: plan only. No code written and no power measured yet.

## Built (2026-12-22, opt-in, phone untested)

Settings > General > Viewfinder. The default is unchanged.

- **ISP with the RAW look** (`LowPowerVf.FITTED`): `IspLookRenderer` draws the preview stream in one GL pass.
  This replaces the 17^3 LUT / BGU grid of tier B below. We set the ISP's tone curve (`IspCurve`, log-like), so the
  shader undoes it exactly; `IspLookFit` learns a 3x3 matrix and a smooth curve correction from RAW samples of the same
  frame; then the real tone LUT, LTM and photo LUT run. EV follows each frame's own exposure.
- **ISP direct** (`LowPowerVf.DIRECT`): no GPU work. The ISP gets our look on the grey axis as its tone curve.
  Brightness and contrast follow our look; colour does not.
- **RAW rest** (`RawDutyCycle`): 1 RAW frame in 10 after 5 s without touch, focus or motion. The ZSL ring empties at
  rest and refills on wake.
- **One-pass RAW fallback**: `RawViewfinder.setOnePassFirst` tries the existing Bayer program before the Vulkan tiers;
  a refused import or a black picture falls back to two passes for good. A driver that reads wrong but not black
  is not detected. MT6878 refused this import before, so it gains nothing there.
- A lens that starves with RAW + preview, or whose fit stays above 0.35 EV, uses the RAW viewfinder.

Not measured yet: power, frame rate and colour match on a phone.

## Position

A GPU or CPU viewfinder that reads a 12 MP RAW buffer will not beat the ISP on
power. The ISP is fixed-function hardware and writes only a small frame. So the
ISP should do the pixels, and RawLens should control how it does them:

1. The ISP does demosaic, scaling, lens shading and noise.
2. We program its tone curve (and its matrix where allowed) with our look.
3. A few small RAW samples per second measure how far the ISP is from our RAW
   look. A tiny correction, fitted from them, closes the gap.
4. The RAW stream runs at full rate only when something needs it (ZSL ring).

The RAW viewfinder stays as the fallback, made cheaper, because some HALs cannot
stream RAW + preview (realme RMX5011 camera 4, some Xiaomi aux lenses).

## Memory traffic (calculated, 30 fps, 4080x3060 sensor)

| Item | MB/s |
|---|---:|
| RAW16 written by the camera | 749 |
| RAW10 packed instead | 468 |
| VF reads RAW at step 4 (half the rows, whole cache lines) | up to 375 |
| Vulkan RGBA8 export 1020x765, write + GL read | 187 |
| Present surface 723x1080 RGBA8, write | 94 |
| **RAW VF total on top of the RAW stream** | **~656** |
| ISP 1440x1080 4:2:0 frame, write | 70 |

Arm's old rule of thumb is ~120 mW per GB/s of DRAM traffic. It is dated and
system-dependent, so use it only for ranking: RAW16 stream ~90 mW, RAW VF ~80 mW
plus GPU clocks, ISP frame ~8 mW plus ISP. ISP-internal traffic is not counted.

## Waste in today's code

- `RawViewfinder.gpuDraw`: Vulkan compute, CPU wait, RGBA8 export, GL tone pass,
  `glFinish()`, swap. Two APIs, two passes and two CPU waits per frame.
- No `setFrameRate` call anywhere: a 120 Hz panel is never told the VF is 30 fps.
- `RAW_ZSL_REQUEST_PERIOD = 1`: every repeating request carries full RAW.
- "Always ISP viewfinder" still attaches RAW to every request whenever a RAW
  consumer is on, so it can cost ISP + RAW. It sets NR/edge off but not our look.

## Design

### Tier A: ISP direct (target: same power as a plain preview)
- Preview stream goes straight to a SurfaceView, so the display hardware can
  compose it. No app GPU work per frame. The app has no TextureView left, so this
  path exists already; check in SurfaceFlinger that it really gets an overlay.
- `TONEMAP_MODE_CONTRAST_CURVE`: our tone curve, with preview EV and black point
  folded in. lapis: 101 points, modes 0/1/2, PER_FRAME_CONTROL on all lenses.
- `COLOR_CORRECTION_TRANSFORM_MATRIX` only when AWB is off (it is ignored while
  AWB runs). With AWB on, leave the HAL matrix and let the fit absorb it.
- Limit: matrix + per-channel curve cannot express AgX's output matrix, hue
  controls, photo LUTs or LTM. Those looks need tier B.

### Tier B: ISP + RAW-fitted correction (the new part)
- The ISP gets a fixed log-like curve instead, to keep highlights and avoid
  banding (P010 where offered, otherwise 8-bit).
- 2-5 times a second take one RAW frame and the ISP frame with the same
  timestamp. Sample ~128x96 points from each. Run our real look on the RAW points
  (this exists: `BguSample` + `BguTone`), then fit ISP -> look.
- Global looks: fit a 17^3 LUT. LTM looks: fit the existing BGU grid. (Superseded, see Built.)
- Draw: ONE fragment pass, external YUV -> LUT or grid -> screen. No export, no
  second API, no glFinish. Ease the fit over time to avoid flicker.
- Difference from today's BGU: the guide is the ISP frame, not a GPU-made RAW
  superpixel, and the fit runs at 2-5 Hz, not every frame.
- API 36+ may hand the LUT to the display (`SurfaceControl setLuts`), if
  `LutProperties` reports support. lapis shows none in SurfaceFlinger, so this is a bonus.

### Tier C: cheaper RAW viewfinder (fallback)
- One Vulkan render pass, RAW image -> swapchain: fetch the quad, black/WB/shading,
  baked `VfToneLut`, done. Removes the export, GL, and both waits.
- Pick the sample step from the real present size. NEON stays the last resort.

### RAW duty cycle (all tiers)
- Resting: RAW at 2-5 fps for AE, scopes and the fit.
- Armed: full-rate RAW + ZSL ring on touch, focus, half-press or handling motion.
- Cost: a cold shutter press has no ring behind it. Setting: "ZSL always" / "Smart".
- Prefer RAW10 for the ring where the lens passes the existing format checks.

### Cheap wins (independent)
- `Surface.setFrameRate(30)` on the VF surface.
- Lower fps when phone and scene are still (15 fps), full rate on motion.
- Scopes and peaking on the small sample, only while visible.

## Steps and gates

- **P0 measure (decides everything).** Unplugged, wireless adb, fixed brightness,
  same scene, 5 min each, 3 repeats in mixed order; charge counter + GPU/DRAM
  frequency. Cases: app open with camera off; ISP only; RAW only without VF;
  RAW + ISP; RAW + today's GPU VF; + BGU; + NEON; each at 120 and 60 Hz.
  If RAW-only without VF already costs most, duty cycle comes first.
  If ISP + RAW costs more than RAW + GPU VF, tier A/B needs the duty cycle to win.
- **P1 cheap wins**: frame rate hint, then re-measure.
- **P2 tier A**: debug switch. Gate: within 10 % of the plain ISP case.
- **P3 duty cycle**: gate: no preview hitch when RAW joins; AE as steady as now;
  armed-to-full-ring time logged.
- **P4 tier B**: first offline on paired RAW + YUV frames. Gate: median error <= 2
  and p95 <= 5 dE against our RAW look in day, night, mixed light and clipped sun;
  then on phone: total <= plain ISP + 15 %.
- **P5 tier C**: same look as today (<= 2 codes), lower power than today.
- **P6 routing**: per-lens choice A/B -> C -> NEON with stored verdicts, reusing
  the forced-ISP and stillborn checks. Check Adreno as well as Mali.

## Risks

- ISP local tone mapping or vendor "AI" processing may ignore CONTRAST_CURVE. Test
  with two very different curves per lens and drop to B or C if it does.
- The ISP clips after WB/matrix, so clipped colours can differ from RAW.
- RAW joining the request may stall some HALs. Verdict per lens, fallback C.
- ISP crop, distortion correction and frame pairing must match RAW before fitting.

## Sources

- Bilateral Guided Upsampling: https://research.google/pubs/bilateral-guided-upsampling/
- Live HDR+: https://research.google/blog/live-hdr-and-dual-exposure-controls-on-pixel-4-and-4a/
- Euphrates, ISCA 2018 (ISP 153 mW, sensor 180 mW, 1080p60): https://horizon-lab.org/pubs/isca18.pdf
- Sensor energy, MobiSys 2013: https://www.microsoft.com/en-us/research/blog/continuous-mobile-vision-takes-a-step-forward/
- Arm DRAM rule of thumb: https://developer.arm.com/community/arm-community-blogs/b/mobile-graphics-and-gaming-blog/posts/saving-system-power-with-arm-multimedia-ip
- SurfaceView overlays: https://source.android.com/docs/core/graphics/arch-sv-glsv
- Frame rate API: https://developer.android.com/media/optimize/performance/frame-rate
- Display LUTs: https://developer.android.com/reference/android/hardware/DisplayLuts

## Packed RAW read in place (2026-12-23, phone untested)

Both viewfinders used to unpack every RAW10/12/14 frame into RAW16 on the CPU. The per-frame samplers
(`VfCpuNeon.copy(packed=)`, `BguSample.sampleLowFramePacked`) now decode only the shown samples from the
camera's rows; the slow meters get a RAW16 copy only when one asks. Quad crop lenses keep the full copy.
Calculated for 4080x3060 RAW10 at 30 fps: ~2060 -> ~780 MB/s (RAW16: ~1120). Default RAW formats unchanged.

lapis lists RAW16 only, one size per lens (no RAW10, no smaller RAW, no cropped-RAW use case), so neither
packing nor a smaller stream helps its normal photo mode; there the RAW rest (1 in 10) is the saving.

## Cheaper default viewfinder (2026-12-23, phone untested, power not measured)

These apply without choosing a low-power mode:

- **Rest at 15 fps** (`RawDutyCycle`, `applySlowRest`): after 5 s without touch and with the phone nearly still
  (< 0.1 rad/s) the camera slows to 15 fps; the ring is kept. App-driven exposure uses the frame duration, automatic
  exposure the [15, 15] range, only below 20 ms and only where that range is no session key. If the exposure rises
  above 20 ms at rest, the session stays at full rate. Not in Night, compat, pinned, 50 MP or fixed-fps routes.
- **One pass where proven** (`tryOnePass`, `OnePassCheck`): the Bayer program now smooths like the two-pass path. It takes
  over only after it drew the same picture from the same frame; a driver crash during the test is remembered.
  malioc G615, longest path: 4.4 cycles instead of 2.4 + 6.0, and no RGBA8 export. MT6878 refused the import before.
- **30 fps hint** on the RAW and BGU viewfinder surfaces.
- **UI redraws**: bar blur 10 per second (was 30), level line in 0.3 degree steps (was 0.05).
- **Burst motion log**: 200 Hz on its own thread (was 400 Hz on the camera thread).
- **RAW10 on the GPU** (`vf_superpixel_raw10`, `computeRaw10Native`): OPPO, OnePlus and realme stream packed RAW10 on Auto,
  which only the CPU sampler could show (4 threads, 4-6 ms a frame at 512x384 on a CPH2841). The GPU now reads the
  camera's rows in place, at the full viewfinder size setting. The session and its CPU-only reader do not change. Five
  frames a session are compared with the CPU's reading (`checkRaw10Native`); a mismatch or a failed import goes back to
  the CPU. RAW12, RAW14, Quad crop lenses and the BGU viewfinder stay on the CPU. Mac: bit-exact with the RAW16 shader
  (`superpixel_parity --raw10`). malioc G615: same load/store bound as RAW16 (6.0).
- **Two quads averaged** (`PAIRS` in `vf_superpixel_linear` / `_raw10`, the same rule in `_img_linear` and the one-pass GL
  shader): where the step is a multiple of 4 (the 1080 and 640 settings on 12 MP) each shown quad is averaged with the skipped
  one beside it, which lies in the bytes read anyway. Both geometries start the crop on a multiple of 4 so a zoom does not
  switch it. Steps 2, 6 and 10 and the CPU / upload fallbacks show single quads as before. On three real DNGs: 3.8-4.7 dB
  closer to using every pixel, fine noise -25..-36 %, colour fringes -14..-27 % (`rows 1+2`; rows 1+4 gave coloured edges).
  malioc G615 load/store: RAW16 4.0 and RAW10 6.0, both unchanged; one-pass GL 4.4 -> 5.3 (arithmetic). Mac:
  `superpixel_parity --pairs` matches plain CPU maths for 4 CFAs, 10-16 bit; single-quad paths stay bit-exact.
  Adreno (AOC): memory reads unchanged on a750 (RAW16 2, RAW10 4) and for RAW10 on a650 (4); RAW16 on a650 3 -> 5 texture reads
  (one is shading); the sampled-image tier fetches 8 texels instead of 4 on both.
- **One pass from a storage buffer** (`bindRawBuffer`, `gpuFragmentShader(fromBuffer = true)`): Mali makes no EGLImage of a
  RAW16 buffer, but GLES 3.1 reads its memory through `GL_EXT_external_buffer`. RAW16 and packed RAW10 go from the camera's
  buffer to the screen in one GL draw: no Vulkan dispatch, no CPU wait for it, no RGBA8 picture in between. Tone, LUTs, lens
  shading and local contrast are the same shader source. Reading four quads per pixel would cost more than two passes, so it
  reads one: the surface takes the frame's size (`VfPresentSize.forFrame`, 764x1020 instead of 810x1080 on 12 MP) and the
  display scales it. The size is remembered for the next start.
  Two passes stay for a zoom whose frame has another size, a layout of another shape than the sensor (16:9), lens distortion
  correction and the video look. `tryOnePass` still has to see the same picture first; a refusal goes back to the texture program.
  malioc G615, longest path per pixel: RAW16 3.0, RAW10 4.0 (two passes: 4.0 + 2.4 and 6.0 + 2.4). AOC a750 / a650: buffer
  reads 2 (RAW16) and 4 (RAW10), ALU 511-544 against 437 in today's tone pass alone. Lapis GPU, headless: the RAW read equals
  CPU maths in 128 cases (4 CFAs, steps 2-8, both formats). Power not measured.
  The RAW rows sit in storage slot 5: slot 0 is also local contrast's, and sharing it made every draw fail on lapis and
  stalled the whole phone (2026-12-23). The trial now clears the picture first, and one failed draw ends the route for good.
- **Reader usage for the GPU** (`SessionRecoveryPolicy.DATA_READER_USAGE`, CPU_READ_OFTEN | GPU_DATA_BUFFER): Adreno's GLES
  takes a camera buffer as a storage buffer only with this bit. `RawGpuRouteProbeDeviceTest`, live frames against the CPU's
  view, Test Lab 2026-12-23: with the bit, RAW16 exact on Adreno 750, 830, 840 and PowerVR D (Pixel 10), RAW10 exact on
  750, 830 and PowerVR D (840 offers none). Without it all three Adrenos refuse. EGLImage of RAW16 is exact on Adreno and
  WRONG on PowerVR, so the storage buffer is the common route. GPU_SAMPLED_IMAGE with RAW10 gives no frames on Adreno 830.
  The app asks the allocator first (lapis refused the sampled-image usage and reads CPU-only buffers anyway); a session
  without images goes back to the older reader and remembers it.
  In the app: Galaxy S24 Ultra runs one pass with this reader; Pixel 9 Pro ran one pass before the reader change.
  PowerVR draws two passes only (`VfGpuImport.onePassSafe`): on a Pixel 10 the driver (25.1) crashed on a null pointer in
  glDrawArrays at the first one-pass draw. With the guard it ran 45 s on two passes (2026-12-24). The same shader and
  camera buffer draw fine alone in 12 variants (`RawGpuDrawProbeDeviceTest`, needs the test orchestrator), so the cause is
  some state of the full app; not found.
  Before gralloc 4.1 (Galaxy S22, OnePlus Nord CE 3 Lite) Android refuses GPU_DATA_BUFFER on every RAW format, whatever the
  GPU: "non-BLOB pixel format with GPU_DATA_BUFFER usage is not supported prior to gralloc 4.1". RAW16 then falls back to
  the texture program; RAW10 that Vulkan cannot import either (Adreno 619) is copied into a BLOB buffer (`copyRaw10`)
  instead of leaving for the half-size CPU viewfinder.
  Galaxy S25 (Adreno 830, 0800.40.1): Vulkan refuses to import the camera buffer with every usage, also CPU-only
  (VK_ERROR_INVALID_EXTERNAL_HANDLE), so two passes copy on the CPU there; GLES reads the same buffers exactly. One pass is
  the only zero-copy route on it. Its trial failed in the dark only because the copy tier averages no pairs (simulated 7 of
  255, measured 8-9); the trial now draws single quads against that tier.
  Test Lab 2026-12-24, in the app: one pass on Galaxy S26 and Xiaomi 14 (30 fps); Nord CE 3 Lite 1000x750 at 15 fps with
  RAW10 copies (was 500x374 at 7-9). Open: S25 with the fair trial, S22 texture route, OnePlus 11 (device never came up),
  colours in a lit scene, power.
- **Local contrast scene target 1024 -> 512** (`LTM_TARGET_EDGE`, same 128 grid): this pass draws the picture a second time and,
  on the one-pass route, reads the RAW again (malioc G615: 2.0 cycles per pixel RAW16, 4.0 RAW10). Estimated drawing cost per
  frame with local contrast, M cycles: RAW16 5.0 two passes, 3.3 one pass, 2.1 with 512; RAW10 6.6, 6.3, 3.9. The grid passes
  come on top and did not change. 13 real DNGs, `ltm.py`, AgX: mean difference to 1024 at most 0.21 of 255, 99.9 % of
  pixels within 3; the largest single one 9, in a dark scene with a 3 EV lift. Moving the crop by 1-3 quads changes the gain about
  as much as before. Phone look and power not measured.

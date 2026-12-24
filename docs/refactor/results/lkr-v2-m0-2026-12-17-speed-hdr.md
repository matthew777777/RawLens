# LK-R Lite v2: under 12 s, exact gather, HDR brackets, audit closed (2026-12-17, later)

Uncommitted. Builds on `lkr-v2-m0-2026-12-17-ghost3.md`. v2 stays opt-in.

## Phone time (lapis, car, 8 frames, 2x, 35 tiles, 3 workers)
Alternating runs of the same session: before 12.14 / 12.09 / 12.55 / 12.39 s, after **10.65 / 10.73 / 12.19 / 11.09 s** (median 12.3 -> 10.9; limit 12).
The new alignment pass (below) is not in these numbers: the phone dropped off USB before it could be timed.
CORRECTION: the prior ran on LiteRT **GPU** in all of today's runs, not on the NPU. The phone's NPU driver is out of device address space
("memMapDeviceVa Out of memory", p13 fails too, it compiled before), the code falls back silently. Very likely also true for the 12.3 s
reported earlier today as NPU. A phone reboot should clear it (not done).
`LKRV2_PROF=1` prints GPU ms per pass. Per pass, 1 worker, sum over 35 tiles (clock drifts up to 1.4x between runs; compare within a run):
| pass | before | after | how |
|---|---|---|---|
| spread step | 1.74 s | 0.90 s | `v2q_cdv.comp`: separable window sums, half precision |
| self-check | 0.50 s | 0.09 s | `v2q_gateq.comp`: one thread per 2 x 2 samples |
| rejection | 0.45-0.50 s | 0.17 s | `v2q_rboxq.comp`: same, and writes the next step's residual (one camera pass less) |
| both residuals of the self-check | 2 passes | 1 | `v2q_data.comp` VAR 3 |
| gather | 2.5 s | 2.5 s | now exact (below); coverage + residual in one pass where both are ready |
| fine alignment | 0.8 s | not timed | `v2q_flk.comp`: 4 loads per sample instead of 16 |
Reference paths: `LKRV2_REJFAST=0`, `LKRV2_VECFAST=0|1|2`, `LKRV2_FLKFAST=0`.

## The gather lost samples where things move
Where blocks have their own motion, the inverse-warp search looked into the wrong cell: up to **12 % of the merged weight** was lost per
tile on 095223 (`LKRV2_ADJ_TEST=1`: GPU against an exact CPU scatter). Now each torn 8 x 8 output block carries the list of cells that
land on it (`Graph::buildLanding`): loss 0.06 % there, rms 1e-5 to 4e-4 on 133623. Quality: equal within noise (error 1.07 -> 1.01 %).
Tried and dropped: a cheaper product form of the tap weights on near-shift blocks (branching cost more than it saved on the Mali).

## Brackets (HDR1-3, real): all new parts now ON (`kHdrParts = 31`)
- Found: a moving van in HDR3 came out purple in v2 (clean in Lite). The first two Z steps ran without rejection, so the clipped van of the
  +1.5 EV frame (weight e^2) got in and stayed. Fix: rejection from the first step on brackets (`rob0 = 1`). On normal bursts the same
  change is worse (error 1.01 -> 1.84 %, scenes -0.12 dB), so it is bracket-only.
- The self-check skips the reference's clipped samples (there the other exposures know better).
- Hold-out f3 / f5, v2 vs Lite: HDR1 5.6 / 0.347 vs 6.2 / 0.357, HDR2 5.8 / 0.337 vs 6.1 / 0.342, HDR3 10.3 / 0.858 vs 11.1 / 0.867. f3 was lower
  before the parts (3.9-9.5), but that frame has moving cars, so a ghost-free merge must differ from it; medians unchanged.
- Pictures: Lite's smear beside a moving car, green lines along bright cables, coloured specks on road markings are gone in v2.
- Flat noise vs Lite: chroma 3.1x -> 1.4-1.6x, luma 1.7x -> 1.35-1.5x. Still noisier than Lite on brackets (normal bursts: 0.6x). Training item.
- Synthetic hdr_motion: 30.93 / 45.6 vs Lite 30.94 / 45.8.

## Audit list closed
- NaN net, white fill of lamps no frame captured, lower bound in clipped areas: Lite's code moved into `SolveSafety` / `HdrStart`
  (lkrl_solver.cpp), used by both. Lite byte-identical (HDR3 and 133623 crops); injected NaNs are repaired. No lamp bracket is on this Mac, so
  the lamp part is untested on a real one.
- Deep-shadow 9 x 15 window: not needed. night_motion v2 42.74 / 41.4 vs Lite 41.61 / 38.4.
- hyb chroma blur: not needed. Flat chroma on railing / palm 0.64 / 0.62 x Lite.

## Regression of the final build
Ghosts 0.1 %, error 1.01 %, detail 1.01 / 0.98; scenes 43.77 dB, slope 0.653; cyclist teeth 37.4 (Lite 37.9). Ground 48.99 (Lite 49.46) still open.

## Rejection network (plan P3b): trained, tested, dropped (2026-12-17 evening)
2173 parameters, 160 synthetic training scenes, three ghost penalties. It predicted the truth-based weights twice as well as today's rules
(test MSE 0.0330 -> 0.0177 / 0.0157 / 0.0152), but inside v2 (CPU reference `host/v2_rejnet.h`, `LKRV2_REJNET`, `LKRV2_REJNET_MODE`; off) pictures did not improve:
| | today | cautious | cautious + strict check | middle | middle + strict check |
|---|---|---|---|---|---|
| 18 scenes, dB | 43.77 | 43.76 | 43.77 | 43.75 | 43.76 |
| ground | 48.99 | 48.94 | 48.90 | 49.05 | 48.97 |
| ghosts / error, 11 bursts | 0.1 / 1.01 % | 0.6 / 3.10 | 0.1 / 1.50 | 2.7 / 4.48 | 0.2 / 1.89 |
CORRECTION of the ceiling (mean 44.20 with truth weights): very likely inflated. The truth residual contains each sample's own NOISE, so those weights also
throw out noisy samples, which no real method can know. Sign of it: still scenes gained as much (night +0.96, weak +0.58, planar +0.15). Not separately measured.
Ground stays 0.5 dB behind Lite; the legitimate gain there is the static samples the strict check rejects (no rejection at all: 50.00, with ghosts elsewhere).
Data deleted; regenerate with ~/RawLens-prior/rejv2/gen.sh (networks and scripts kept).

## Against the 2022 paper and the desktop repo: false rejection on fine static detail (OPEN, found by the user)
133623 perforated panel (20 frames, 2x): v2 shows blue / yellow blotches the paper does not. Cause: static frames partly rejected. CORRECTION: the audit's
"rescue: own" was wrong. Numbers (hole contrast / false colour): v2 0.148 / 0.048, Lite 0.192 / 0.034, desktop 0.126 / 0.089, no rejection 0.207 / 0.013,
legacy (no check, no fine alignment) 0.211 / 0.020. ghost2.py cannot see this fault: add a panel score to the gates.
- Both the strict self-check and the fine alignment contribute. The burst's noise fit varies with the crop (a 0.00077 panel only, 0.00028 larger crop);
  at the low value the normal misfit on the panel (about 1/4 of its contrast) reads as motion.
- Tried: rescue from v2's own unrejected first steps (`LKRV2_RESCUE="lim,snr,mean,fine"`, CPU prototype, off): lim 20 cures the panel (0.193 / 0.020) but ghosts
  0.1 -> 47 %; lim 8 24 %. With a mean-residual or fine-texture condition it no longer reaches the panel. Looser rules: panel 0.165 / 0.030, 133623 ghosts 2-7 %.
- Likely next cure: where the check fires, frames must match the RCD image of the reference, and that image itself has the blue / yellow moire. The learned
  demosaic has almost none on this panel, so test it as v2's start and reference image first.

## 2026-12-18 evening: final network check, desktop comparison, clip floor

- Final network `final1` (Open Images only, 8000 steps from scratch): weak texture 46.50 dB vs 48.27 (m_mid4).
  Not the schedule (old mu/eta/alpha/gamma on final1 weights: 46.23; old gamma only: 46.35); it is the weights:
  final1 leaves ~2x the mid-band luma noise on flat areas. Real bursts agree: noise vs desktop up to +30 %
  (still below desktop everywhere), detail a little higher. Fine-tune `s2_final2` (init final1, lr 1e-4, 6000 steps,
  same data) running; script ~/RawLens-prior/auto/ft2.sh, scores in auto/final2_scenes.txt.
  (Half-size decode, oi10k:4, fails: OI images too small for the ms 4 crop.)
- Desktop comparison rerun with final1 (`CMP_MODEL=final1 compare.py`, desktop renders now cached in cmp/deskcache):
  detail 1.00-1.55x desktop on every burst; lost tiles unchanged (184641 4 %, 153213 3 %, 185731 2 %) = not the network.
  By eye: 184641 / 153213 "lost" tiles are desktop noise, maze crosshatch and zipper speckle counted as detail;
  v2 keeps the same sticks / pebbles / blades clean. Not a v2 loss.
- 185731 (sky clipped in all channels in all 8 frames): v2 developed with a ring of pink dots at the clip's edge.
  Cause: clipped samples are censored, the prior guesses 0.75x-7x white there; low guesses -> pink after WB.
  Lite is worse (whole sky pink block, hard tile edge). Fix: per-channel clip floor in v2_hook.cpp after SolveSafety
  (LKRV2_CLIPFLOOR, default on; LKRV2_CLIP_LOG): each channel >= clip x share of its same-colour reference samples
  clipped in the 3x3 LR neighbourhood. Pink pixels 12675 -> 0; elsewhere a 0.01 % global scale only; 18 scenes 43.902
  (43.90 before). New Mac binary in auto/bin_mac (old kept as bin_mac_2026-12-17). Android build still to rebuild.

## 2026-12-18 night: GPU learned demosaic, phone timing, Firebase wrapper

- Learned demosaic on the GPU (shaders/v2q_hgf.comp, Graph::hgf): == CPU form within 2e-6; default = <model>.hgf.bin beside the network.
- lapis (MT6878, Mali), car 184641 8 frames 2x 2040x1530, final1 on LiteRT NPU, medians of 4: classic start 11.37 s, learned demosaic 11.36 s,
  + LKRV2_SPLIT 11.34 s (limit 12). Through the Firebase wrapper: NPU 11.5-11.8 s, LiteRT GPU fallback 12.0-13.0 s (over the limit on
  no-NPU phones), split 11.3-12.1 s; peak RSS ~0.97 GB (GPU fallback 1.06 GB); first run 19.5 s (NPU compile, app prewarm covers it).
  Phone vs Mac picture, same crop: 97.0 dB.
- Firebase wrapper: tools/merge/lkr-v2/firebase (test-only APK runs device/run.sh as the shell user; pack ~/RawLens-prior/fbpack.zip 171 MB =
  binary, LiteRT libs, QNN 2.52.0 Htp + V73-V85, final1 network, 8 car frames). run_firebase.sh <project> [model ids]. Verified on lapis via adb.

## 2026-12-18 late: speed / memory pass on the phone (lapis)
- Single-worker GPU profile, 16 tiles: cdv 640, gatherv2 628, gatherv 588, data0 326, jac 273, data3 254 ms (all LS-bound, 64 registers = 50 % occupancy).
- Texture-unit reads (R / R2 as uniform texel buffers, the "faster Vulkan reads" idea): no gain (gather 641-690 vs 624-674 ms); reverted.
- Spread step only from Z step n (LKRV2_CD_FROM, kept off): n=2 43.87, 4 43.82, 6 43.73 vs 43.902; saves ~2 % -> rejected.
- Workers: 2 = +0.5-2.4 s, -180 MB; 4 = same time, +170 MB; 3 stays.
- Vulkan prior buffers allocated only when the prior runs on Vulkan (Graph::ensureLv): GPU allocs 390 -> 355 MiB, RSS -30 MB,
  byte-identical (Mac and phone), time unchanged.
- Gather registers: 64 even with a trivial inner loop (outer cell/search state); < 32 needs a two-pass split (not done).
- Full frame 2x = 51 s (4x the 2x-mode crop, expected); full frame 1x runs Lite (v2 has no 1x network yet).

## 2026-12-19 early: v2 in the app (plan step 8, uncommitted)

Wiring: `tools/merge/lkr-v2/app.cmake` builds `lkrv2_core` into `liblkrpipeline.so` (both ABIs); shader generation moved to
`tools/merge/lkr-v2/shaders.cmake` (shared with the CLI build). `LkrBridge.nativeSetV2(model, tflite)` -> `lkrv2::Install`
(`InstallFromEnv` wraps it for the CLI). The NPU dispatch folder comes from Lite's per-vendor link folder
(`lkrl::UnetDispatchDir`, factored out of the UNet loader, QNN links included). `LkrMerge.configureUnet` copies
`models/lkr_v2.{txt,f32,hgf.bin}` (all builds, Vulkan prior) and `github/.../lkr_v2.tflite` (LiteRT). Assets = final1.
`adb shell setprop debug.lkr.v2 0` = Lite's 2x solver (A/B). 1x, HDR brackets with a non-HDR model, and odd tiles still go to
Lite (the hook declines), so Lite's host, 1x and fallback code stay.

Phone (lapis, `-PlkrCheck` deviceTest, LkrPipelineDeviceTest, prewarm on, warm pipeline cache):

| burst (frames) | Lite zoom2 | v2 zoom2 |
|---|---|---|
| night (8) | 10.3 s | 11.2-11.3 s |
| day (8) | - | 12.3 s (phone warm after back-to-back runs) |
| sam (8) | - | 11.9 s |
| b33 (8) | - | 12.2 s |
| street (16) | - | 17.4 s |

- First 2x merge after install: crop2x 4.9 s vs 2.0 s warm (v2 pipelines compile once into the persistent cache).
- App peak RSS, night zoom2: v2 856 MB, Lite 1123 MB. GPU summed peaks 236 MiB vs 528 MiB.
- night crop2x v2 vs Lite: 41.0 dB, same colour means, no NaN; v2 has less high-frequency noise.

### Network final2 and the gates (2026-12-19 night)

ft2 (final1 fine-tuned on Open Images half size, 6000 steps; resumed at 4000 after the Mac rebooted) -> `auto/final2`.
`gates.py` (Mac), grain default 0.2:

| gate | limit | final1 | final2 |
|---|---|---|---|
| panel contrast | >= 0.1354 | 0.1382 | 0.1363 |
| panel false colour | <= 0.0190 | 0.0180 | 0.0184 |
| ghost mean / worst % | <= 0.3 / 1.5 | 0.109 / 0.9 | 0.064 / 0.5 |
| scenes mean dB | >= 43.811 | 43.902 | 43.872 |
| worst scene drop dB | >= -1.0 | -1.77 (weak) | **-1.55 (weak)** FAIL |
| desktop detail min | >= 0.97 | 1.00 | 0.99 |
| desktop lost tiles max | <= 5 % | 3.8 | 2.7 |

Only the synthetic weak-texture scene fails. Texture add-back tests (final2):
- plain g 0.3/0.4/0.6/0.8: weak -1.40/-1.27/-1.07/-0.98, night falls (-0.82 at 0.8), mean 43.79 at 0.8.
- New Wiener add-back (`LKRV2_GRAIN=g,1,1[,g0[,band]]`, gain = g x max(0, E - N) / E with N from the burst's noise fit):
  g 0.6 scenes pass (mean 43.921, worst -0.82), g 0.8 mean 43.891 / worst -0.56; but real bursts lose: panel 0.126,
  desktop detail 0.90. With the 0.2 floor still panel 0.126; with a band limit the weak gain is gone (-1.51 / -1.41).
- Conclusion: the weak scene wants the same add-back that lowers the panel's hole contrast; not fixable by add-back strength.
  Default unchanged (0.2,1); Wiener stays as an option. App assets = final2.

Phone, app path, final2: night zoom2 11.4 s, crop2x 2.1 s; day zoom2 after cool-down Lite 10.8 s, v2 12.1 s (limit 12 s).
Block-CFA (Quad) tiles now decline to Lite (`LKRV2_BLOCK=1` lets v2 try). App prewarm builds v2's pipelines (first 2x merge after
install 4.9 -> 2.0 s). Firebase pack (`~/RawLens-prior/fbpack.zip`) now has final2 + this binary; `device/run.sh` uses final2.

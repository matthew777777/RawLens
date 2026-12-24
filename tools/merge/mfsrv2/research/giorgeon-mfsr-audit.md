# Audit: Giorgeon/Multiframe-Superresolution ("MFSR", Windows) vs MFSRv2

Source: github.com/Giorgeon/Multiframe-Superresolution @ 6fd53eb (2026-11-09). Own code (`arwsr/`) MIT,
core (`hmfsr/`) = Jamy-L Handheld-Multi-Frame-Super-Resolution @ 27c4655, MIT. Read 2026-12-20, every
pipeline file (GUI, batch, packaging, report files skimmed only). Rule for MFSRv2: ideas only, no constants
copied (same treatment as the Jamy-L core). Runs only on NVIDIA (Numba CUDA): compared here on the CPU
(Jamy-L CPU fork + their `arwsr` steps, harness outside the repo).

## Pipeline order (arwsr/cli.py `run`)

1. load burst, per-frame sharpness, drop blurred frames (< 75 % of median sharpness), provisional reference
   = sharpest not-suspicious frame (arw_loader.py)
2. noise from the reference frame alone (noise_estimate.py)
3. SIFT + RANSAC homography per frame (motion.py), sub-pixel phase coverage report
4. reference re-chosen from the middle of the group, frames with other framing dropped (reference.py)
5. per-frame per-channel exposure gains on the overlap (exposure.py)
6. SNR, robustness noise LUT (Monte-Carlo, cached per alpha/beta)
7. Jamy-L core merge, with `ALIGNMENT_HOOK` = flow guard (flow_guard.py)
8. single-frame fallback blend (fallback.py), optional "keep moving things sharp"
9. chroma fringe clean (chroma.py)
10. optional deconvolution (deconv.py)
11. linear DNG / TIFF / JPEG export

## Core changes (hmfsr/VERSION.txt, verified by diff against upstream 27c4655)

| File | Change | Algorithmic? |
|---|---|---|
| super_resolution.py | `ALIGNMENT_HOOK` after each frame's alignment | no (hook) |
| alignment.py, block_matching.py, gpu_ops.py | PyTorch -> Numba CUDA (pyramid blur, pad, gradients, flow upscale, FFT L2 BM) | no |
| utils_image.py | grey low-pass: 65-tap half-band FIR instead of FFT brick wall | small (~1 %); MFSRv2 already uses its own FIR grey (D-ledger) |
| kernels.py, ICA.py | gradients via Numba kernels | no |

So their merge is the paper as Jamy-L wrote it, including the bugs our parity work found in that code
(CUDA 64 px L1 search, ICA kernels; see memory mfsr-reference-parity-chain). MFSRv2 is ahead there.

## arwsr, file by file

| File | What it does | MFSRv2 today | Verdict | Mali cost |
|---|---|---|---|---|
| noise_estimate.py | one frame, 4 planes, 3x3 high-pass (kills linear shading), blocks of 12, low-variance blocks per brightness bin, upward sigma-clip, weighted LS | stage 1 spatial fit + stage 2 frame-pair temporal fit + D90 learned prior | have better (temporal + learned) | - |
| arw_loader.py | sharpness per frame; drops frames < 75 % of median; provisional ref = sharpest, not > 1.2x median | reference = first frame (the app's pick) | **idea to test**: blurred-frame drop + sharpest reference; cheap (one gradient pass per frame at 1/4 res) | < 20 ms |
| motion.py | SIFT 8000 + RANSAC homography per frame; phase-coverage histogram; warnings | tile flow only; no global model | idea: phase-coverage number is a cheap honest "will SR help" signal; SIFT itself too slow for 3-4 s | SIFT: no; coverage from our flow: ~0 |
| reference.py | median position/rotation of the group, outliers (rotation > 2.5 deg, shift > max(400 px, 4 x spread)), reference = sharpest among the central half | no | idea, with our flow means instead of SIFT; matters for long bursts | ~0 |
| exposure.py | per-frame per-channel gain = median ratio on well-exposed overlap; clipped stays clipped | D34 per-frame gain in the aligner (one gain) | have (one gain); per-channel gain = small idea (flicker colour shifts) | ~0 |
| flow_guard.py | per tile: tile flow vs homography flow vs 3x3 median; keep own if within 0.5 px of homography or < 0.8 x best alternative's tile error | consensus / camera_prior (off), D57-59 fallback | idea for periodic patterns (fences, text); needs a global model: our own robust global fit from the tile flows instead of SIFT | one extra tile-error pass: ~10-20 ms |
| fallback.py `fallback_weight` | N_eff = 1 + (N-1) r, ramp 1..3, Gaussian sigma 4 (half res) | D85/D86 fallback from Neff of the kernel weights, range 3..6 | have; their 1..3 range tested here before and lost (motion day -0.51 dB) | - |
| fallback.py `blend_smart` | colour always from the merge; luma: single - merged split by a local Wiener gain against a noise curve MEASURED on the image (low 20 % quantile of local variance per brightness bin, in sqrt-luma); brightness ratio applied to RGB | our fallback replaces the whole pixel (colour too) | **take the idea**: noise-aware luma-only take-over. Fixes "fallback = full single-frame noise". Our noise model replaces their measured curve | one 7x7 box pass: ~5-10 ms |
| fallback.py moving-sharp | blend_smart everywhere, threshold 3x noise where frames were kept, 1x where rejected | nothing: the merge's smear stays | **test for 33TJ smear** (asphalt, people) | same pass |
| chroma.py | luma-guided filter on brightness-normalised chroma; next to strong luma edges only, small isolated chroma pulled to the flat surroundings' colour; luma bit-exact | D80/D81 chroma steps, colour low-pass | idea to test against D80/D81 on text/fringes; by design leaves foliage colour alone (not a grass fix) | guided filter r 4 + boxes r 12: ~15-25 ms |
| deconv.py | blur sigma from 10-90 % widths of the sharpest straight edges (20th percentile), Gaussian Wiener on luma (K 0.02), clamp to local min/max +- 2 %, only on sharp edges (fine/coarse gradient ratio mask) | none (sharpening is later work) | **model for our sharpening step** (edge-measured sigma, halo clamp, edge mask) | FFT tiles on GPU: ~30-60 ms; separable approximations cheaper |
| median_stack.py | per-frame AHD, homography warp, per-pixel median: a same-rendering baseline | bench vs sr-pipeline / fallback | idea for the bench (honest extra baseline) | bench only |
| compare.py, analysis.py | crops picked by detail and rejection; "detail vs 1 frame" figure (their roadmap admits it is confounded by noise) | our bench_util metrics | skip | - |
| export.py, dng_meta.py | linear DNG with camera tags, orientation | app has its own DNG writer | skip | - |
| gui/, batch.py, job.py, workdir.py, gpu_*.py, selfcheck.py | app shell | - | skip | - |

## Found problems in their code (for our notes, not fixes for them)

- fallback.py: `fallback_weight` uses the core's ACCUMULATED robustness / (N-1) as "share of frames used";
  the paper's robustness is per frame and per pixel, so a pixel with one perfect frame and the rest
  rejected counts like a pixel where every frame is half kept.
- fallback.py: the noise curve is taken where the single frame is used (alpha > 0.9) from the variance
  of (single - merged); in moving areas that variance includes real motion, so the floor can be high
  (the 20 % quantile limits it).
- flow_guard.py: tile errors are mean |ref - warped| without noise normalisation; dark tiles always look
  better than bright ones (only matters for the relative 0.8 test within one tile, fine).
- reference.py: "1 degree ~ 30 px" fixed weight regardless of resolution.
- deconv.py: sigma clipped to 0.4..1.2 x scale: constants, measured on their camera (ZV-E10).

## What MFSRv2 takes (ideas, own code, D-tagged when done)

1. noise-aware luma-only fallback take-over (blend_smart idea) on top of our fallback -> test on sea, water
   bay, 33TJ people; Python twin then GPU pass in the fm_final tail.
2. keep-moving-sharp test on 33TJ asphalt/people.
3. blurred-frame drop + sharpest-central reference (cheap; app may already choose).
4. global-motion flow guard from our own tile flows (no SIFT) for periodic patterns.
5. their deconvolution design as the starting point of the sharpening work.
6. median-stack baseline in the bench.

Budget check: 1-4 together are < 50 ms on the G615 by the estimates above; the 3-4 s target holds if the
merge itself meets it (current measured state: see mfsrv2-m0 memory).

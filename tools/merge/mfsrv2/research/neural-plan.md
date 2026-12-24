# Plan: small networks for MFSRv2 (owner request 2026-12-22)

Start after the checker / zipper work (D112) is settled. One network at a time; each replaces a hand rule and ships only if it passes its gate.

## Size targets (counted from PhotonCamera's model files; ideas only, GPL: no code, no weights)

| Network | PhotonCamera | Ours |
|---|---|---|
| Kernel network | 28,587 weights, half-resolution grey + noise in, 3 kernel numbers out | <= 30k weights, one for 1x and one for 2x |
| Motion refiner | 483 weights, 6 match features in, 3 numbers out, one vector per 16 px | 0.5k-10k weights, per pixel or per 4 px |
| Noise estimator | about 24 KB file | not needed, ours is fitted per burst |

## What earlier attempts showed

| Attempt | Result | Lesson |
|---|---|---|
| pkn v1 / v2, 1x and 2x | 2x +0.70 dB, 1x +0.24 dB, but flat grain fell to 0.60 / 0.63 | PSNR alone rewards smearing |
| pkn v3 (16k weights, sharpen-only polynomial) | +0.5 to +0.7 dB during training, stopped at step 7,000 of 20,000 | unfinished, best starting point |
| D93 learned kernel width | better on truth bursts, asphalt worse in the full pipeline | train through the full pipeline with real alignment errors |
| D114 hand rule | leaves better, daylight text -3.7 dB | only a learned rule can tell leaves from strokes |

## Steps

1. **Data.** OI10k only (the Zurich set does not allow commercial use). Only the list and 36 tiles are on disk, so OI10k must be downloaded again. Bursts are made by our generator with
   measured noise, hand shake, wind, moving objects, tile-motion errors and long frames; some scenes held out.
2. **Kernel network, 1x and 2x.** Input: reference grey, noise level, frames, exposure mix. Output: kernel width, stretch and direction. Trained through today's merge, colour and texture steps.
   Loss: error against truth + checker carriers (as in D112) + "do no harm" against today + grain spectrum, so it cannot win by smearing.
3. **Polynomial kernels.** Keep the sharpen-only polynomial of v3 (its response is never below 1) as the last layer, driven by the same network.
4. **Kernel denoiser.** Predicts one small filter per pixel, applied to the merged image, knowing the noise left there (Rc from D113). Filters sum to 1 and brightness and colour are separate, so
   natural fine grain stays. It would replace the guided colour filter and the texture step.
5. **Pixel motion network.** Refines the tile / tracked motion from match costs around it and gives a confidence. Trained on true motion plus the merge error. Aims at the sub-pixel errors on
   grass and sea behind the checker; the confidence can replace part of the rejection.
6. **Phone.** 8-bit or 16-bit weights in compute shaders, malioc and AOC per shader, Mali and Adreno, 1x and 2x, then one Firebase Test Lab run.

## Gates

- Truth: mean not lower, no scene class worse than -0.1 dB, 1x and 2x, day / dusk / night, with and without a long frame.
- Real bursts (33TJ, car plate and mirror, grass, sea, balcony): checker not higher, fine detail >= 1.0 and flat grain >= 0.9 of today's.
- Side by side with rawr and PhotonCamera, judged by the owner.
- Whole merge still under the 4 s goal (car, 16 frames, Mali-G615).

Order: 1 -> 2 + 3 -> 5 -> 4. Motion comes before the denoiser, because a denoiser trained on misaligned merges would learn to hide the checker.

## Output setting until the checker is fixed (owner, 2026-12-22; not built)

Auto / RGB (most detail) / CFA RAW (safest). CFA = the burst merged per Bayer site into a normal 1x Bayer RAW, demosaiced afterwards;
2x stays RGB. Auto picks CFA for scenes at risk (grass, sea), RGB otherwise. The merge itself exists as the D112 clean candidate (Python
prototype `cfad.py`): averaging aligned CFA planes per site cannot print the checker; real crops come down to about the level of a single frame
(grass .0247 -> .0105, sea .0040 -> .0026, plate .0114 -> .0034), while still parts lose super-resolution detail. Open: full-size images, GPU
port, writing the Bayer DNG, the Auto rule (the D112 selector, per image instead of per place), app integration.

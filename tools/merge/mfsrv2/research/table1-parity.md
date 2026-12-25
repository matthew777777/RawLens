# Table 1 parity: status 2026-12-16

Target (Wroński 2019, Table 1): Kodak 42.86 dB / 0.996, McMaster 41.26 dB / 0.993, within ±0.3 dB on both.
**Not met; gap accepted by the maintainer 2026-12-16** (new gate: plan §11). Seed 1 only so far; `python/bench/table1_parity.py`, protocol pins P1–P6, headline = whole image.

| 42 images, seed 1 | Kodak, whole image | Kodak, 8 px border off | McMaster, whole image | McMaster, 8 px border off |
|---|---|---|---|---|
| pure mode (IPOL, FFT grey) | 37.51 | 41.26 | 41.77 | 42.59 |
| MFSRv2 defaults | 39.89 | 42.64 | 43.86 | 44.05 |
| MFSRv2, exact flow | 40.21 | 42.87 | 44.84 | 45.00 |
| paper | 42.86 | not stated | 41.26 | not stated |

## What each factor does (14 images, every third; pure mode, change in dB with 8 px border off)

| Change | Kodak | McMaster | Reading |
|---|---|---|---|
| masked borders | +0.2 | +0.3 | |
| second search chain (D35) | +1.7 | +1.1 | pure mode jumps periods; kodim19 (picket fence) 33.2 → 40.6 |
| no robustness, no Rc rule | −0.2 | −0.4 | |
| linear light, scored in sRGB | −0.2 | −0.6 | not the explanation |
| exact flow | +2.2 | +2.3 | |
| exact flow, paper's raw-unit Dth/Dtr | +2.2 | +2.1 | units do not matter here |
| exact flow, assumed noise std 0.005 | +2.0 | +1.4 | noise floor (P4) matters little |
| exact flow, linear law (Eq.14) | −1.6 | −1.8 | |
| exact flow, no stretch/shrink | +25 | +40 | 66 / 82 dB: near-perfect reconstruction |

## Conclusions

1. The merge itself is not the problem: with exact flow and round kernels it returns the original image
   (66 and 82 dB). On this protocol the shifts are whole pixels, so almost every colour is sampled exactly.
2. The score therefore measures alignment plus the blur of the edge-stretched kernels (k_stretch = 4), not
   super-resolution. Both are fixed by the published parameters.
3. The paper has Kodak 1.6 dB above McMaster. Every variant tried has McMaster above Kodak, exact flow
   included, so no tried setting can meet both targets. What differs is unknown: candidates are details the
   paper does not give (25 vs 24 Kodak images, border treatment, colour handling, kernel details at Google).
4. Borders cost 2.7 dB on Kodak even with exact flow: samples outside the moving frames do not exist there.

Finished 2026-12-17 (paper mode, whole image, Kodak / McMaster dB):

| Run | Kodak | McMaster |
|---|---|---|
| seed 1 / 2 / 3, all images | 37.51 / 38.15 / 37.89 | 41.77 / 41.98 / 41.96 |
| default protocol, 8 + 6 images, seed 1 | 37.98 | 41.65 |
| P2 reference frame shifted too, same images | 39.52 | 41.88 |
| P3 bilinear shifts, same images | 34.74 | 36.71 |
| P4 8-bit noise floor, same images | 37.99 | 41.64 |

No variant explains the Kodak gap; only P2 narrows it (+1.5 dB). Data: `data/table1_*_2026-12-17.csv`.

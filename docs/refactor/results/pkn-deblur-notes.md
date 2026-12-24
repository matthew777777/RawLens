# Wronski, "Procedural Kernel Networks" (arXiv 2112.09318v1, 2021): notes for v2's deblur finish (plan step 9)

Read 2026-12-18 at source (HTML v1; sections 5.4-7 only summarised, the PDF figure of the network was not readable). Paper CC BY 4.0, no code found.

- Idea: a small CNN on a LOWER-resolution image predicts per-area parameters of a classic filter; the filter runs at full resolution. Under 20k
  parameters (stated for the denoising net, same architecture for all tasks); 3x3 convs, then a 1x1 conv giving N parameters, each squashed by a sigmoid.
- Deblur (section 4.2) = Polyblur's polynomial per pixel: out = a I + b B + c B^2 + d B^3 (B = a small blur), a = 1 - (b + c + d); the net predicts
  b, c, d in [-4, 4]. Same net sharpens edges where blur is present and blurs where noise dominates. Training: L2 loss. No numbers for deblur, no Polyblur
  baseline; only pictures.
- Other kernels shown: anisotropic Gaussian (two sigmas + correlation), upsampling with the covariance predicted at half resolution.
- Denoising (the only table, Kodak): net within 0.3-0.9 dB of per-image optimal sigma tuning, local oracle 1+ dB better. Trained on 10k Open Images,
  under 10 minutes on one GPU. Authors claim no state of the art.
- Left open by the paper (our choices, each to test against the plain paper version): blur B's size (Polyblur estimates it; PKN fixed?), network width /
  depth, input resolution, our extra inputs (v2's frame count and noise maps), training pairs (we can make sharp-vs-blurred from our own merges and
  Open Images; Zurich is non-commercial).
Plan: follow 4.2 exactly first (fixed B, predicted b, c, d, L2, Open Images), then the extras; judge by eye on landscapes, desktop LK-R detail as the bar.

## First test (2026-12-18, palm burst, v2 output, plain polynomial p(B) = 4I - 6B + 4B^2 - B^3 on luma, halo clamp to the 3x3 range + 0.03)
sigma 0.6 gentle and clean, 0.9 crispest without side effects, 1.2 crunchy grass. User's choice: **0.6 as the base, plus the network** (PKN 4.2: per-area
b, c, d; start the network at the sigma-0.6 polynomial so an untrained net = today's look). Prototype: ~/RawLens-prior/deblur/polyblur.py.
CORRECTION: the coloured specks on the bright windows were the preview (brightened, then each channel clipped), not v2: the data is clean (max 0.83, no
negative / non-finite values, Lite the same). Preview now dims over-range pixels as a whole.

User 2026-12-18 (after the fixed preview): base stays 0.6; 0.9 is the look to aim for, but only where the network finds it safe (not too much everywhere).

## 2026-12-19: network, lens profile, GPU (uncommitted)
- v2's own softness vs truth (18 test scenes, 2x, luma Gaussian fit): median sigma 0.55 output px (0.4-0.7; the two HDR scenes read 2.0 = level mismatch).
- python/lkr/v2/deblur_train.py: PKN 4.2 polynomial, B = Gaussian 0.9, b/c/d in [-8, 8] (the sigma-0.6 start needs -5.6, 6.6, -2.8: least-squares fit
  of 4 - 6g + 4g^2 - g^3, g = sigma 0.6), luma only, 3 x 3 halo clamp + 3 %. Inputs: half-res luma / block mean, noise std / mean, r, cos, sin, lens sigma
  (per-lens profile; 0 = unknown, 20 % of training). 7.7k parameters. Pairs: Open Images half size, lens blur (tangential 1, sagittal 0.6 x, growing r^2,
  random strength 0-1.4 px), v2 blur 0.4-0.8, smoothed noise. Run runs/db1 (20k steps).
- python/lkr/v2/lens_profile.py: blind Polyblur edge rule per radius ring (sharpest quarter of patches), calibrated on Open Images with known blur
  (est^2 - est0^2 = 1.9 extra^2, half-size px). Redmi main (14 frames): sagittal +0.6-0.9 sensor px from r 0.3 out, tangential only at the corner (0.8).
  Needs many frames per lens (rings scatter +-0.15 px); HDR+ folder mixes 7 phones = unusable. Lateral CA of the Redmi main: blue +0.06 half px at r 0.7,
  red 0: not worth correcting.
- GPU: lkrl::SetImageFinishHook (new, after LowFreqChroma) runs host/v2_deblur.cpp + shaders/v2q_db.comp over the image in 256 px blocks (24 px margin,
  strip buffers). GPU == Python: start constants max 9e-7, trained net + lens profile max 4e-5 (changes 3.5e-3). Weights <model>.deblur.bin
  (deblur_train.py --export), LKRV2_DEBLUR=off|path, LKRV2_LENS=r:s,... Without a file the fixed sigma-0.6 polynomial runs (on by default now).
- db1 finished (20k): Open Images eval net 38.35-38.65 vs sigma-0.6 base 38.27 vs input 36.38 (noisy from step to step).
  On the v2 test scenes (truth has no lens blur) both lose: 2x foliage off 45.01 / base 44.28 / db1 44.70, planar 50.83 / 48.62 / 49.76,
  weak 46.72 / 45.07 / 47.57; 1x quick gates (final1x): off panel 0.0953 scenes 44.38, base 0.1343 / 40.28, db1 0.0952 / 42.42 (Lite 0.1149 / 43.18).
  db1 barely sharpens the real panel; the base over-sharpens at 1x (v2 1x is not sigma 0.6 soft). Deblur made opt-in (LKRV2_DEBLUR=on|path).

# Polykernels study (M3b step 1), 2026-12-17

Read in full: Wroński, *Procedural Kernel Networks* (PKN, arXiv:2112.09318, 11 pages). Read, method part (sections III–V): Delbracio et al.,
*Polyblur* (arXiv:2012.09322). **Not read:** Wroński's 2022 article and patent US 12,670,562 (scan) — open before a public release.

## What PKN says
- A network of < 20k parameters on image + noise std, output at half resolution, predicts the settings of a classical filter. Same network for every task.
- Anisotropic Gaussians: predict σ1, σ2 (multipliers 0–4) and ρ in [−1, 1]; predicting matrix entries directly gave invalid matrices and unstable training.
- Deblurring (4.2): `W = aI + bB + cB² + dB³`, a = 1 − (b + c + d), b, c, d in [−4, 4] by a sigmoid, L2 loss. Flat noisy areas get a plain blur, structure gets an inverse.
- Data of the denoising experiment: 10k random Open Images, noise std 0.05–0.1, Kodak for validation. **Deblur training data, the blur B and halos are not described.**
- Section 4.3 names our exact case: predict the kernels of the 2019 multi-frame merge instead of its hand-tuned structure-tensor rules.

## What Polyblur adds
- `1/K = Σ (I − K)^i`; order 3 is the lowest with control of both mid-frequency gain (α) and gain of fully lost frequencies (b = p(0)). Valid for symmetric
  kernels with non-negative spectrum: a Gaussian needs no phase correction.
- Cheap form: `v_i = K v_{i−1} + a_{d−i} v`, three blurs. 12 MP in 0.6 s on a Snapdragon 855, half of it blur estimation, which we do not need.
- Halos = reversed gradients; blend back by z = M / (|∇v|² + M), M = −∇v · ∇v̄.

## Decisions for MFSRv2
1. Our blur is known: merge kernel plus pixel aperture. Measured on 8 scenes per noise level (leave one out, one radial filter): 2x +1.5 / +1.1 / +0.9 dB (day / dusk / night),
   fine detail 69 → 90 % / 65 → 85 % / 61 → 81 % of the truth; 1x only +0.1…0.2 dB.
2. B = one Gaussian per scale, its width learned; coefficients = a learned constant + the network's local change.
3. One network for kernels and deblurring, trained together through the real merge, because the kernel decides the blur. Input: reference burst frame at quad
   resolution, its local noise, our analytic kernels and the number of accepted frames.
4. Kernels as a bounded change of the analytic Ω: `Ω' = M Ω Mᵀ`, M triangular (always valid, no angles, M = I is the analytic law). **Differs from plan section 7
   ("basis-primary")**: same aim (no angle wrap, fallback to the analytic law) with 3 numbers instead of 8.
5. Must beat the fixed polynomial, otherwise the fixed polynomial ships.

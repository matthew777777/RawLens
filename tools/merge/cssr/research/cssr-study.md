# CSSR study (R0): covariance splat multi-frame super resolution

Date: 2026-12-20. Licence of this folder: Apache-2.0. Clean room: no Jamy-L code, no PhotonCamera (GPL) code;
PhotonCamera shaders were read for ideas only and nothing below is copied from them.

## 1. Problem we are solving

MFSRv2 (Wroński 2019 / IPOL 2023 rewrite, `tools/merge/mfsrv2`) is our current kernel-regression merge. Its ledger
(`python/DEVIATIONS.md`, "Root cause of the grass / water checker", 2026-12-19) shows:

- alignment on static texture is already ~0.03 px (synthetic EPE), so global and tile motion are solved;
- the leftover checker / zipper on grass and water comes from **accepted samples that are misregistered by
  non-rigid motion** (wind): median 0.24 px, p90 0.69 px on real foliage;
- Wroński robustness (local-std threshold) accepts them by design (texture has a large local std);
- rejecting them exactly (oracle) removes the checker, but every *estimated* yes/no test so far failed:
  dense per-pixel LK flow -1.6 dB on truth, chi^2 rejection on the aligned residual -8.3 dB on aliased day
  scenes, because **aliasing looks like a residual** (residual measure reads ~2x the true error on aliased texture).

CSSR asks a different question: not "is this sample wrong?" but "how much intensity error does this sample's
*expected* misregistration cause here?" and lets that set both its weight and its footprint.

## 2. Equations

Notation: reference frame raw grid; frame n with flow estimate u_n(x) (raw px); true flow u*_n; error
δ_n = u_n - u*_n, modelled as δ_n ~ N(b, Σ_n(x)) (b ≈ 0 after a good aligner).

**2.1 Propagated intensity error.** A sample of channel c taken at x + u_n sees I_c(x + u*_n + δ) ≈
I_c(x + u*_n) + g_c^T δ, with g_c = ∇I_c. Its total error variance is

    v_n(x) = σ_c^2(I) + g_c^T Σ_n g_c                    (noise + registration)

and the inverse-variance (BLUE) weight relative to a perfectly registered sample is

    w_n(x) = σ_c^2 / (σ_c^2 + g_c^T Σ_n g_c)  ∈ (0, 1].

Flats (g ≈ 0) keep every frame at full weight (maximum denoising); edges / texture keep a frame only as far as
its registration is good there. The reference has Σ = 0, so w = 1.

**2.2 Footprint (covariance splat).** Kernel regression weights a sample at offset d by exp(-½ d^T K^-1 d),
K = the steered kernel covariance (Wroński Ω). A misregistered sample's true position is uncertain by Σ_n;
marginalising the Gaussian kernel over δ gives K' = K + Σ_n (convolution of Gaussians). Uncertain samples
therefore spread their mass over a wider area instead of printing a sharp but displaced value (the checker).
A coverage term K'' = K' + κ(n_acc) I widens kernels where few frames were accepted (MFSRv2 D86: sparse thin
kernels with 2-4 moving frames print a near-Nyquist checker).

**2.3 Σ_n without the image residual.** Two parts:

    Σ_n = σ_g^2 H^-1 + Σ_nr

- σ_g^2 H^-1 is the Cramér-Rao bound of translation registration (Robinson & Milanfar 2004): H = Σ_window ∇G ∇G^T
  of the grey guide, σ_g^2 its noise variance. It is exactly the LK normal-equation matrix, already computed by
  MFSRv2 (`align.tile_hessian`). It is the floor (noise-limited precision).
- Σ_nr is the non-rigid share: motion the tile flow cannot represent. Candidate estimators, none based on the
  raw residual energy: (a) disagreement of the tile vector with the local affine / camera-prior model;
  (b) frame-to-frame roughness of the flow (hand shake is low-pass in time; wind is not);
  (c) the spread of a gated local LK correction around the tile vector, minus its own CRLB.
  Each must be calibrated on synthetic truth with wind and aliasing (P0 step 2): the residual-based
  measure's 2x aliasing bias is exactly what the calibration must not inherit.

**2.4 Solve.** Accumulate per output pixel and channel the weighted moments (Σw, Σw v for order 0;
plus Σw d, Σw d d^T, Σw v d for order 1). Order 0 by default; order 1 only where n_eff and the moment-matrix
conditioning are high, blended by Tikhonov regularisation λ toward order 0 (Pham 2006 adaptive normalised
convolution; Takeda 2007). MFSRv2 D48/F29: order 1 gained 0.1-0.4 dB on synthetic but raised real-photo noise
and line patterns, so order 1 must pass the real-burst eye check.

**2.5 Effective count and noise output.** n_eff = (Σw)^2 / Σw^2 (Kish). Output noise variance per pixel
≈ σ^2 Σw^2 / (Σw)^2 is handed to the downstream denoiser together with n_eff.

## 3. Prior art (honest novelty)

- Registration-error-aware SR is known: Lee & Kang, IEEE TIP 12(7) 2003 (per-channel regularisation from
  registration error); Liu, Yan & Sun, IEICE 2009 (per-pixel); Omer & Tanaka 2009 (region-based);
  Pickup et al. 2007 (Bayesian SR marginalising registration).
- Registration CRLB and its bias on aliased content: Robinson & Milanfar, IEEE TIP 2004.
- Adaptive normalised convolution for irregular samples: Pham, van Vliet & Schutte, EURASIP 2006.
- Steering kernel regression: Takeda, Farsiu & Milanfar 2007. Handheld CFA SR: Wroński et al. 2019;
  IPOL re-implementation and analysis: Lafenetre et al. 2023. Robust shift-and-add / CFA SR: Farsiu 2004/2006.
- Optical-flow uncertainty: Simoncelli 1991 (Bayesian LK covariance), Kybic & Nieuwenhuis (bootstrap).
- Learned burst SR (reference only, not used): DBSR / deep reparametrisation (Bhat 2021), BurstM 2024,
  SuperF 2025 (implicit fields, test-time optimisation), GenMFSR 2026 (diffusion).

**What is ours:** the per-sample propagated variance g^T Σ g with a residual-free Σ (CRLB + calibrated
non-rigid term), used for both the weight and the kernel footprint, inside a streaming CFA kernel splat built
for mobile GPUs, plus the coverage-adaptive kernel and the n_eff/noise hand-off. Not claimed: the general
idea of weighting by registration error.

## 4. PhotonCamera ESD4D (dev @4f7685a, 2026-12-18), verdicts

Read: `esd4d/README.md`, `nodes/MergeFrames.cpp` (mode selection), shaders `rapid*.comp`, `phased_*.comp`,
`include/{rapid_stencil,reconstruct_cfa,motion}.glsl`. Default merge type = **Phased**.

| Idea | What it does | Verdict |
|---|---|---|
| Rapid direct CFA gather | per reference quad, 4 bilinear CFA corners of the warped alternate, anisotropic Gaussian site weight (structure-tensor steered, taper), recursive weighted mean; 1x only | **reject** as core (1x, no SR); our splat is at s x |
| Three-statistic motion test | signed z vs a bilateral-smoothed reference, absolute z and energy z vs the running mean, normalised by half-normal moments (0.798, 0.603) and χ² (√2) over an edge-aware stencil (ring + ray); soft weight 6.25/(6.25+t²); dead band | **adapt** as CSSR guard (multiplied into w), with the dead band set above our aliasing floor |
| Prior-aware variance | σ² (1 + 1/prior): the running mean's own noise enters the test | **adopt** (correct statistics for recursive tests) |
| Phased blend | stable running mean vs direct reconstruction by Laplacian SNR and Kish n_eff | **adapt** as the stable/detail decision in §2.5 outputs |
| Guided flow upsampling | 5x5 guided filter of the low-res flow on the full-res guide | candidate for the gated dense correction (P1) |
| FP16 rounding care | explicit packHalf round trip so GPUs that truncate image stores agree | **adopt** for V1 |
| Integer-coded stencil | 4 x 24-bit ints in RGBA32F for the tap weights | engineering pattern, decide in V1 |

## 5. P0 test design (feasibility gate)

Harness: MFSRv2 Python (`tools/merge/mfsrv2/python`) and its synthetic generator (`gen/honest.py`), plus a new
**wind** generator (smooth random non-rigid displacement per frame in scene coordinates, exact flow labels).
Variants, all on today's MFSRv2 merge with only the weight changed:

1. base: MFSRv2 robustness r;
2. oracle reject: r = 0 where |δ| > 0.35 px (true δ);
3. oracle propagated: r · w with Σ = δ δ^T (true δ), g from the clean scene;
4. estimated propagated (step 2): r · w with Σ = CRLB + Σ_nr estimate, g from the noisy reference.

Metrics: PSNR vs truth, checker and zipper energy (`bench_util.chk` on the error), fraction of weight kept.
Gate: (3) must beat (1) and come close to or beat (2); then (4) must beat (1) on wind without losing on the
aliased static scenes (castle, foliage, slowfoliage day) by more than 0.1 dB.

## 6. P0 step 1 results (2026-12-20, `python/p0/oracle.py`, log `python/p0/out/oracle_s1.txt`)

Wind bursts: 256², 12 frames, 1x, wind rms 0.4 px per axis, correlation 3 px, bottom half only (top = static control).
Wind-half PSNR change vs today's MFSRv2 (base), all with the TRUE alignment error known:

| scene / noise | true flow | oracle reject | prop (noise-only weight) | prop_loc | splat_pt | splat_loc |
|---|---|---|---|---|---|---|
| texture day | **+3.36** | -0.15 | -1.17 | -1.59 | -1.43 | -1.78 |
| texture dusk | **+1.70** | -1.65 | +0.13 | +0.05 | -0.09 | -0.13 |
| foliage day | **+4.84** | +0.00 | -1.86 | -2.11 | -1.20 | -1.30 |
| foliage dusk | **+4.14** | -0.60 | +0.98 | +0.51 | -0.99 | -1.14 |
| castle day | **+5.06** | +1.22 | +0.13 | +0.21 | -1.41 | -1.58 |
| castle dusk | **+4.54** | +0.86 | +1.43 | +0.78 | -1.22 | -1.39 |

Static half: within ±0.1 dB for all except prop on castle/foliage day (-0.3).

Findings:
1. **The headroom is in the flow, not in the weights.** Merging with the true non-rigid flow gains +1.7 to +5.1 dB
   where the wind blows; the best any weighting or rejection reaches, even with the true error, is +1.4 dB.
2. **Covariance splat (K + Σ) is rejected**: it always loses (-0.1 to -1.8 dB) and raises the zipper; widening the
   kernel blurs detail more than it removes misregistration error.
3. **Noise-only propagated weight is rejected as written**: it helps at dusk (+0.1 to +1.4) but loses by day
   (-1.2 to -1.9), because dropping a frame is not free: the reference-only reconstruction has interpolation /
   aliasing error that σ² alone ignores. A corrected form w = (σ² + ε²)/(σ² + ε² + gᵀΣg) with ε² = the
   fallback's interpolation error is possible but capped near +1 dB, below what flow correction offers.
4. Oracle yes/no rejection is inconsistent (-1.65 to +1.22).

Decision for the plan: component C keeps the existing candidates (Wroński / Rapid statistics / learned rejection);
the main effort moves to component A, **estimating the non-rigid flow** (dense correction where the tile flow
cannot follow), with the true-flow result as the target. MFSRv2's dense LK against the noisy, aliased reference
lost -1.6 dB, so the next test (P0c) aligns against cleaner targets: the merged image (EM / LK-R style), gated,
and compares with the true-flow upper bound.

## 7. Ground-truth check of MFSRv2 itself + first flow estimate (2026-12-20)

Question: could MFSRv2 itself be wrong? It was checked against ground truth. `python/p0/baselines.py` (independent code, no MFSRv2
merge), log `python/p0/out/baselines.txt`, absolute PSNR vs ground truth, wind 0.4 px / corr 3, 1x:

- MFSRv2 is a sound reference on these scenes: with the same flow it beats a plain Gaussian shift-and-add by
  +3 to +6 dB by day and by ~+0.4 dB on dusk texture (static half 37.7 vs 37.3), and beats bilinear by 5-10 dB.
  The dusk margin is small: low-SNR denoising is a component to improve (B/F), not assumed solved.
- Generator consistency: the true flow helps only the wind half (static ±0.1 dB) for MFSRv2 and the plain
  merge alike; ground truth and flow labels agree.
- Caveat: the plain merge's kernel sweep (0.5 / 0.7 / 1.0 px) peaked at the smallest value; a thinner kernel
  may narrow the day gap. The bench must keep independent baselines next to every MFSRv2 number.

P0c (`python/p0/p0c.py`, castle day, log `out/p0c_try.log`): dense LK correction of the tile flow with a
noise-significance gate, flow error in the wind half 0.42 -> 0.24 px:
- d_ref (align to the reference frame): wind **+4.11 dB** of the +5.06 possible, but static -0.41 dB (gate too loose;
  the box2 grey's noise is spatially correlated, so the window has ~7x fewer independent samples than assumed).
- d_mrg (align to today's merged image): +3.00 / static -0.93; two rounds +2.87 / -1.52. A raw frame and a merged
  image have different blur and spectrum, so this target needs a matched degradation model first (rejected as written).
Gate sweep with wind-free scenes running (`out/sweep.txt`).

## 8. MFSRv2 noise fit vs ground truth + gate sweep (2026-12-20, `python/p0/out/sweep2.txt`)

**MFSRv2's burst noise fit is wrong on these 256² synthetic crops** (`noise_truth.py`): the shot coefficient a is
0 on 10 of 12 bursts (D42 constrains a >= 0, the fit collapses to a constant), b is often negative; variance at
mid-grey is 2-37x the truth by day (sometimes negative), 1.1-2.9x at dusk. Caveat: the MFSRv2 CLI measures noise on
>= 1024 px, and these crops are 256 px with no flat areas, so full-size real bursts may be better, but this must be
checked against truth at full size: component B (noise) is now a priority, not a solved part.
The P0c LK prior also needed a variance floor because of b < 0 (NaN flow crash on wind-free bursts, fixed).

Gate sweep, d_ref (align to the reference), sigma_w 2, with the (wrong) fitted noise:
- gate 8: wind-free scenes -0.10 dB worst (castle day), otherwise ±0.03; wind gains castle day +4.00,
  foliage day +1.34, texture day +0.52, dusk ~0 (gate keeps 0-1 %).
- gate 6: castle day +4.08 but wind-free castle -0.23 / foliage -0.11; foliage day +2.00, texture day +1.17.
Uneven gains track the noise-fit error (the gate is scaled by it). Re-run with the true noise: `out/sweep3.txt`.

## 9. True-noise sweep (2026-12-20, `python/p0/out/sweep3.txt`)

- MFSRv2's own merge is robust to its wrong noise fit: base PSNR with the true noise within ±0.2 dB of the fitted
  one on all 12 bursts. The fit still matters for any component that uses the noise directly (this gate, future
  weights / denoiser hand-off), so component B stays a priority.
- With the right noise the noise-scaled gate is too LOOSE by day (wind-free foliage -1.06 dB, castle -0.36) and
  keeps ~nothing at dusk. By day the LK error is dominated by aliasing (bias, Robinson & Milanfar 2004), not
  noise; at dusk a single frame cannot resolve 0.4 px wind in a 2 px window (CRLB), so per-frame LK is the wrong
  tool there (joint / multi-frame or learned flow needed: AlignNet v2, or alignment to a degradation-matched merge).
- Fixes under test (`out/sweep4.txt`): Gaussian anti-alias pre-blur of both greys; the gate's noise now counts the
  filtered grey's correlation area (it overstated the independent samples ~7x).

## 10. Anti-alias pre-blur fails; merge-validated corrections pass (2026-12-20, `out/sweep4.txt`, `out/sweep5*.txt`)

Sweep 4 (pre-blur 0.7 / 1.2 x gate 3 / 5, true noise, day): no setting keeps wind-free scenes within -0.05 dB
(best foliage -0.73). More blur only lowers the wind gain. Aliasing is a bias, so no noise-scaled gate can stop it.

New test `d_val` (ours): the LK candidate (loose gate 1) is kept only where the merged image (full band, so aliasing
is part of the prediction) predicts the frame's own RAW samples better at the corrected position than at the tile
flow: D = window sum (r_t^2 - r_c^2) against sd = 2 sqrt(sum w^2 s^2 (P_c - P_t)^2).
The variance s^2 decides everything (castle day, wind-free dB / wind dB):
- noise only: -0.17 / +2.99 (the merge's own prediction error passes as evidence);
- max(noise, local r_t^2): 0.00 / +0.60 (the misalignment under test counts as error: too strict);
- max(noise, local r_c^2), the error left after the correction: k 2: 0.00 / +1.38, **k 1: -0.05 / +2.15**, k 0.5: -0.11 / +2.62.
k 1, true noise: foliage -0.05 / +1.50 (oracle +4.84), texture -0.02 / +1.78 (oracle +3.36). First setting that is
safe on every day scene, but it reaches only 30-55 % of the oracle. Fitted-noise run: `out/sweep5d.txt`.

Owner (2026-12-20): yes to the learned head; the oracle is the yardstick (scored as % of oracle; not fully reachable at
dusk: noise limit). Next: a tiny learned
"accept + correct" head (PhotonCamera refineNet pattern, idea only: cheap measured features -> ~500-weight net)
fed with our LK solves, the d_val statistics and structure features, trained on synthetic wind with true flow.
Fitted noise (as a real run, `out/sweep5d.txt`), k 1: castle -0.04 / +2.10, foliage -0.04 / +1.60, texture -0.01 / +1.77.
Safe with the burst's own (wrong) noise fit too: the r_c^2 term dominates the variance.

## 11. Tiny learned motion head (2026-12-20, `python/p0/mhead.py`, `out/mhead_eval1.txt`)

15 features per raw pixel (two LK candidates, sigma_w 2 / 4, each with its d_val statistics; tile-flow residual;
structure; noise), ~1.5k-weight net (1x1 -> 2 depthwise-3x3 residual blocks -> 1x1), label = true flow - tile
flow, loss = (g . e)^2 + 0.1 |e|^2 (g = clean grey gradient). Data: 102 synthetic wind bursts on random OI photos
(gate photos excluded), day/dusk/night, 20 % wind-free. Val loss 0.0205 vs tile flow 0.0403.
Held-out gate scenes, wind dB (% of oracle) / wind-free dB, fitted noise:
- castle day +4.03 (80 %) / -0.44; dusk +3.29 (73 %) / -0.31
- foliage day +3.09 (64 %) / -0.61; dusk +2.51 (60 %) / -0.39
- texture day +2.62 (78 %) / -0.11; dusk +0.83 (49 %) / -0.12
Twice the hand-set d_val share by day, and dusk works (d_val ~0 there). Fails the wind-free bar: small false
corrections (static EPE 0.05 vs tile 0.025). Fixes under test (`out/mhead_eval2.txt`): soft threshold 0.05 px;
d_val check on the head's correction (k 1, 0.5).

Bolt-on fixes on the MSE head (`out/mhead_eval2.txt`, castle + foliage, day + dusk): wind % of oracle / worst wind-free:
soft threshold 0.05: 58-79 % / -0.28; d_val k 0.5: 52-60 % / -0.17; d_val k 1: 47-50 % / -0.11 (castle passes,
foliage not). Bolt-on checks trade gain for safety.
Retrained with a PSNR-like loss, log(patch error + 1e-4) (`out/mhead_eval3.txt`): plain 51-77 % / -0.20;
with soft threshold 0.03: castle day 77 % / -0.05, castle dusk 61 % / -0.02, foliage day 60 % / -0.10,
foliage dusk 48 % / -0.03. Only foliage day still fails the bar. Next: trust output (correction x sigmoid(trust)),
`out/mhead_eval4.txt`.
Trust output (`out/mhead_eval4.txt`), + soft threshold 0.03: castle day 78 % / -0.05, dusk 67 % / -0.03; foliage day
62 % / -0.12, dusk 52 % / -0.03. Foliage day wind-free: median EPE equal to the tile flow (0.025 vs 0.023) but
p99 0.15 vs 0.09, p99.9 0.25 vs 0.12; 41 % of the intensity error sits in the worst 1 % of pixels (rare big false
corrections on leaf edges). A tail term (worst 2 % per patch) did not help (`out/mhead_eval5.txt`: foliage day -0.13,
castle day -0.04, gains unchanged). Next: 40 more bursts, 50 % wind-free, 70 % day (data_5/6).
v2 head (142 bursts incl. 40 mostly wind-free day, log loss + trust output, train peak 415 MB after the 8 GB Mac
OOM-kill fix), soft threshold 0.03 (`out/mhead_eval6.txt`), wind % of oracle / wind-free dB:
- foliage day 62 % / -0.07, dusk 54 % / -0.02
- castle day 77 % / -0.03, dusk 65 % / -0.01
- texture day 77 % / -0.00, dusk 29 % / -0.00 (texture dusk fell from 49 %)
Only foliage day misses the -0.05 bar (by 0.02). Next: d_val check on corrections > 0.1 px only (`out/mhead_eval7.txt`).
d_val check on corrections > 0.1 px only (`out/mhead_eval7.txt`): foliage day wind-free -0.06 (from -0.07), but wind
gains drop to 45-58 % (castle day 77 % -> 49 / 58 %). Rejected: the last loss is not in the big corrections.
Gains have flattened on foliage day across five fixes (-0.12 -> -0.07). Candidate motion stage = v2 head + soft
threshold 0.03: 54-77 % of oracle on 5 of 6 wind cases (texture dusk 29 %), wind-free >= -0.07 everywhere
(plan target worst >= -0.1). Not yet checked on real bursts.

## 12. Real bursts: the head's flow never reached the rejection (2026-12-21, `python/p0/realcheck.py`)

Real crops (MFSRv2 checker set: grass foliage_field_153213, sea_rocks_sea, water_bay_115802), v2 head through the
Hook (gather only): checker 0.0088 -> 0.0084 grass, 0.0086 -> 0.0083 bay, sea unchanged; detail equal; images look
the same, although corrections are large on the sea (p50 0.21, p90 0.83 px). Cause: MFSRv2 computes its robustness
from its own tile flow before the hooked gather (r_mean 0.769 in both runs), so moving samples it rejected stay
rejected. The synthetic wind (0.4 px) was mostly accepted, real grass / sea motion is not.
Fix: `common.Dense` hands our per-pixel field to MFSRv2 right after its fine_motion step (tile = 1 raw px; block
span kept as the motion prior; D44 cross-tile off), so robustness, edge test, colour steps and gather all use it.
Synthetic control (MFSRv2's own field per pixel) + head in dense mode: `out/mhead_eval8.txt`.

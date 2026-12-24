# Early audit: motion and rejection ideas (owner decision 2026-12-16, plan §15 item 23)

Scope: motion and rejection only. Read: LK-R Lite shaders (`tools/merge/lkr-lite/src/main/cpp/shaders`: jacblk,
solveblk, resid, werr, wavg, wguide, gstats, wminh, wvalid, rescue_e, rescue_apply, wnet_feat, wnet_floor, finelk,
local_search, edgeshift; header comments, two read in full), PhotonCamera `eszdman/dev` at 7fd91a8 (2026-12-14, still the
tip after a fetch today): `esd4d/phased_guard.comp`, `rapid.comp` (main loop), comments of `phased_select`,
`phased_detail`, `rapid_support`. LK-R Lite v2 not read yet (its motion front end is Lite's).

Rules: ideas only, written in our words; every one re-derived and coded from scratch in `tools/merge/mfsrv2`
(Apache-2.0). PhotonCamera is GPL-3.0: nothing copied. Pure mode (`--analytic-wronski`) does not change.

## Ideas, with the open problem each could address

| # | Idea (source) | What it is | For | Status |
|---|---|---|---|---|
| A | Camera motion as a prior (Lite: affine + local block translations clamped to ±1 px, neighbour smoothing) | Wroński's tiles are free; Lite's local motion is a small correction around one global model, so a tile cannot jump a period | F24 fence | **adopted as D45**: fit fine, but the test must use a blurred grey and the unrefined model vector (F25); fence +1.75 dB |
| B | Noise-calibrated multi-statistic test (PhotonCamera) | Residuals over a neighbourhood scored as three z-values with known null distributions: signed mean, mean absolute value, energy; plus a shared-shift test over the colour lanes; accept = 1 / (1 + (worst / 2.5)²) | rejection without hand thresholds (plan "auto, no hardcoded thresholds") | candidate A/B against Wroński's d / σ, M1.9 or M2a |
| C | Structure-adaptive stencil (PhotonCamera) | Neighbourhood laid along the local edge direction; stricter on coherent contours (misregistration shows there), looser on isotropic texture | false rejection of texture, ghosts on thin lines | candidate |
| D | Aliasing allowance (Lite werr) | Noise term of the residual test plus (τ · local same-colour gradient)²: aliased static detail is not mistaken for motion | over-rejection of fine static detail | candidate; Wroński's noise correction has no such term |
| E | Rescue (Lite rescue_e / rescue_apply) | Second pass: a frame rejected where a merge WITHOUT rejection fits all samples within the noise gets its weight back; a median texture gate so one flat tap does not veto | over-rejection (aliased panels) | candidate; needs a no-rejection merge pass (cost) |
| F | Lost-frame colour cleanup (Lite) | Colour-only denoise where frames were lost | the D44 trade-off: more reference-only area, more noise | candidate; check first whether Wroński's Rc rule (C·Ω on 5×5) is already enough |
| G | Significance test before refitting (Lite finelk: Δχ² > 4 / AIC, BIC) | Keep a block's motion unless the refit explains more than its own parameters | confirms D43's approach (precision weighting) | no action |
| H | Dark-surface floor (Lite wnet_floor) | A residual beyond 3 σ and beyond the predicted value itself drops the weight to 0: bright background cannot leak into dark hair | ghost leaks the robustness 5×5 minimum misses | candidate |
| I | Bracket weighting (Lite wvalid) | Inverse-variance weight by exposure ratio; reference cannot judge where it clips | D41 exposure handling | later (HDR not in M1) |

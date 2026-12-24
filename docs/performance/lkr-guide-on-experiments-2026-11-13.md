# LK-R with the reference guide on: repair experiments, 2026-11-13

> Repository context: [current source state](../CURRENT_STATE.md). This note records its original scope; it does not describe current app behavior.

Goal: keep the reference-guide confidence on, remove the foliage checkerboard and coloured dots,
keep static detail and add no motion ghosts. None of the candidates below reached it. Paths under
`/tmp` name the original runs and are not kept.

## Best lead: covariance-supported detail

The best current lead is **covariance-supported detail from a clean reconstruction**, not stronger zero-centered smoothing. A small exact experiment works better than the failed broad priors:

- Script: `/tmp/lkr-conditioning-20261113/supported-anchor.py`.
- Results: `supported-anchor/results.json`, `supported-anchor/native.png` (columns: guide, strong smoothing, supported full detail, supported highpass detail, clean residual baseline).
- Inputs: frozen 16-frame foliage, fixed geometry, 2×, exact per-color local forward operator, residual-baseline confidence and sensor noise.
- It computes local Gram eigensystems and coefficient SNR `eigenvalue * coefficient²`, then positive-part Wiener retention. It restores measured detail from the old residual reconstruction into the cleaned guide result, while rejecting unobserved modes.
- Scored **96×96 interior of a 128×128 native HR ROI**, not the full 512-sensor crop: guide checker/detail **0.019608 / 0.239657**; strong smoothing **0.002540 / 0.069902**; clean residual **0.008036 / 0.185231**; supported-full **0.004438 / 0.136167**; supported-highpass **0.003353 / 0.108487**.
- Promising but **not yet a full-crop visual pass, not integrated into the solver, and not phone-ready**. Test a larger/native crop and inspect real leaf structure before implementing it.
- Exact dense 16×16-pixel eigensystems at stride 8 are expensive. Possible approximations to test against this oracle: smaller blocks/halo, reuse covariance within existing local-motion blocks when warp variation permits, or a DCT/polyphase approximation using actual information (not merely accepted-frame counts). These are suggestions, not implemented or verified.
- A further idea considered but **NOT coded or tested** was an anchored frequency prior with per-coefficient guide/model uncertainty and clean-anchor uncertainty, preserving reliable anchor coefficients instead of shrinking all uncertain structure to zero. Avoid presenting this as existing functionality.

## Results and rejected candidates

1. **Selective DCT prior, guide ON:** `model-error-tolerant-strong/`. At strength 64, full-crop 2× foliage checker **0.006212** and static building detail **0.078351** versus **0.078366** baseline; guide/temporal weights unchanged. However, native foliage becomes visibly waxy/blobby. **Rejected visually.** See `/tmp/lkr-conditioning-20261113/field-three-way.png` (guide / old residual / selective prior). Do not call a metric pass a quality pass.
2. **Same-CFA cycle-spun Haar confidence in the data term:** implemented as `--bands 1`, optional `--bk`, with external `--model-error`. Valid frozen-16 results are in `bands16/results.json`: 2× foliage baseline **0.010064**, bands **0.009166**, bands at k=.5 **0.008875**, bands plus aperture prior 1 **0.007628**, plus prior 4 **0.007121**. Static detail is essentially unchanged. **Insufficient on its own.** Raw sensor frequency bands do not correspond directly to reconstructed HR alias bands.
3. **Longer solve (64 iterations):** reduces residual but increases checker energy. Not a fix. See `convergence-summary.json`.
4. Simple final notches, flat covariance priors, and reference detail reinjection have tradeoffs/failures; details below. No new neural model was integrated.
5. Shadow-chroma finishing was isolated using `--sc 0`; its effect is small here, so it does not explain the bulk of the DCT static softening.

## Ground truth for motion

The "person behind railings" named in an earlier note is a static bicycle/balcony detail. Verified motion cases are the pedestrian/taxis in `33TJ_20150612_201525_012` and the car in `IMG_20260919_184641_979`.

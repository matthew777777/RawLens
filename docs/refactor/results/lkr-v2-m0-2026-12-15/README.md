# LK-R Lite v2 — M0 report (2026-12-15)

Plan: `~/.opencode/plan/lkr-lite-v2-final-plan.md` (v2.1). This page = M0 step only (§6 step 0).
Everything below was rechecked today at source (§0.5): papers fetched from arXiv HTML
(2104.06191v2, 2207.14671v1), fork read at `matthew777777/PhotonCamera@b7298e0` (git objects,
not the moved `dev` head 7fd91a8), app/Lite numbers with file:line.

## 1. Python oracle parity (done, Mac, float64)

Code: `python/lkr/v2/ops_v2.py` (operator + tap cache, block CFA, gain, local field, feature LK,
k0, Eq.7/12 base weights), `python/lkr/v2/hqs_v2.py` (paper/lite/HDR loop),
`python/lkr/v2/m0_parity.py` (gate). Run:
`~/AndroidStudioProjects/mfsr-refs/venv/bin/python python/lkr/v2/m0_parity.py [--freeze]`
(torch 2.15.0, ~15 s CPU). Result JSON: `python/lkr/v2/results/m0_parity.json`.
**39/39 checks pass.**

| Check | Measured | Gate |
|---|---:|---:|
| Adjoint dot-test, 336 cases: s∈{1,2} × cfa_block∈{1,2,4} × every (dx,dy) phase × {affine; affine+field+gain} | 3.1e-14 rel | 1e-10 |
| adj vs autograd VJP of fwd | 0 abs | 1e-12 |
| Jacobian (6 affine) vs autograd | 5.3e-15 rel | 1e-7 |
| Jacobian vs central FD (ε=1e-6, same-cell samples) | 1.4e-10 rel | 1e-7 |
| Local-field Jacobian vs autograd | 1.1e-16 rel | 1e-7 |
| OpsV2 (block 1) vs `lkr_torch.Ops` fwd / adj / valid | ≤5.2e-15 | 1e-12 |
| OpsV2 vs `lkr.FrameOp` (numpy) fwd / Jacobian / valid | 0 | 1e-12 |
| `unrolled_v2` paper config vs `lkr_torch.unrolled`, x | 1.3e-13 (s2) | 1e-10 |
| same, motion p | 3.4e-10 px (s2) | 1e-8 (plan GN gate 1e-5 px) |
| TOG'22 Eq.9 step vs `hdr_hqs.py` formula | 1.0e-15 | 1e-12 |
| Eq.9: w² inside adjoint = ∇ of Eq.8 weighted energy | 8.9e-16 | 1e-12 |
| Eq.7/12 base weights vs `hdr_hqs.py:75-79` | 0 | 0 |
| Block contract: dataChannel + `lkrl_full.cpp:405-408,991-993` phase vs true sensor colour, 4 CFA orders × block 2/4 × grid origins × tile offsets | 0 / 433,920 wrong | 0 |
| dataChannel table vs literal GLSL transliteration (all phases) | 0 wrong | 0 |
| Leakage: one sample's adjoint stays in its block colour plane | 0 | 0 |
| Leakage: data gradient depends on originals, not on Bayer view | yes / no | — |
| Feature-LK Jacobian vs autograd / FD | 7.2e-15 / 1.7e-10 rel | 1e-7 |
| Feature LK 4 levels × 3 iters, 2 px start: corner error | 3.1e-14 px | 1e-2 |
| Gradient reaches features through the LK solve | max\|g\| 0.16 | >0 |
| k0 rule incl. app bracket patterns; metered override | 7/7, ok | — |

Pinned GLSL (sha256/16 of function bodies in the JSON): `lite_common.glsl` dataChannel +
bayerChannel, `lkr/lkr_common.glsl` dataChannel. A change to either flips the contract test.

Fixtures frozen for step 1 (Vulkan adjoint prototype): `python/lkr/v2/fixtures/` — 12 npz
(s∈{1,2} × block∈{1,2,4} × {affine, affine+field}, 48×64 LR, K=4; z float32-exact), each with
fwd/adj/valid/Jacobian/coverage; sha256 in `MANIFEST.json` (12 MB, not yet committed).

### Findings in the old Python drafts
- **No equation bug in `lkr_torch.py`/`lkr.py`/`hdr_hqs.py`.** The one mismatch: at an exact
  cell-edge tie (q−0.5 integer, e.g. the identity reference at s=1) `lkr_torch.Ops.jacobian` gets
  the other one-sided slope (its grid normalise/unnormalise round trip lands on either side). The
  reference frame is never updated, so trajectories agree (above). OpsV2 = Lite GLSL = `lkr.py`
  convention (floor of exact q−0.5).
- `hdr_hqs.py` gaps (§8.4) closed in the v2 draft: block-parameterised mask (OpsV2 is shared),
  k0 selection (`select_k0`, see §3 below), feature-Jacobian ops + differentiable multi-scale
  forward-additive feature LK (`FeatureWarp`, `feature_lk`). Still open: confidence once vs per
  stage (lite choice, training-time), FFT/MTB init candidate.
- **Plan §1 Jacobi formula corrected in code:** `z -= D⁻¹η[…]` freezes HR pixels that no sample
  covers (D=0: the prior pull is multiplied by 0). v2 uses `(D+μ_t)⁻¹`, D = UᵀW1 (Schur row-sum
  scaling of UᵀWU + μI, stable for η<2).

## 2. §8.7 completeness table — M0 run (every element dispositioned)

A adopted · P paper-mode only · R rejected (reason) · O open. "Δ" = changed today vs plan text.

| Paper element (rechecked) | Status |
|---|---|
| '21 Eq.1–2 `y=DBWx+ε`, B box ("simple averaging", Gaussian tried §3.4), D RGGB, W 6-param affine | A (OpsV2; block CFA = lite deviation 3) |
| '21 Eq.3 unweighted; '22 Eq.6 weighted `½Σ‖w⊙(y−Az)‖²` | P / A |
| '21 Eq.4 HQS, μ "increasing at each iteration", learned; no monotonic constraint stated | A (learned schedules) |
| '21 Eq.5 one plain GD step (CG named, not used); '22 Eq.9 "a few steps", **count not stated** Δ | P 1 step / A Jacobi 2 steps |
| '21 Eq.7 GN, r = U_{p^{t−1}}z^t − y, J=(∂U/∂p)z^t, "for each k" | P; **Δ reference fixed = our gauge choice** (paper updates all k; authors' code `github.com/bruno-31/lkburst` 404 today, cannot check) |
| '21 x-step prox CNN = ResUNet 4 scales (widths **not stated** in '21); '22 widths 32/64/128/128, 2 resblocks/scale, tiny 16 / small 32 | P / A tiny 3-scale |
| '21 T **not stated** (confirmed) | P `T=8` = our reference config (plan §0 ✓) |
| '21 Eq.8 L1 "slightly better" than L2 | A |
| '21 §3.4 init FA-LK on bilinear-grey; ×16 coarse-to-fine only via lower-factor model | P / R for scope (s≤2) |
| '21 training: Zurich via Bhat'21 code, Brooks inverse, Euclidean, bilinear downscale, Adam 100k b10 K14 lr 3e-5 ½@50k, 1.5 d Titan RTX; crops 96² | P-protocol ✓ |
| '21 crops >200 px register better (Fig.5 values only in plot) | A (≥128 LR, fine-tune 256+) |
| '21 Table 1: no-refine 40.38/0.55, refine 41.30/0.32, known-p 42.41/0.00 (266 Zurich, K=14); geom units "pixels", definition only by citation | A as targets; O metric (below) |
| '22 Eq.2 `σ²=αy+β` (empirical per-ISO, Fig.3); Eq.4 `y_k=S(A_kx+ε)`, `A_k=Δt_k C D_s B W_k` | A |
| '22 Eq.7 `w_k = Δt m / ΣΔt m ⊙ g(y_k, W_k y_1)`; Eq.12 same with `y_{k0}` and `m(y,c)` (c undefined) Δ | A (k0 form; per-sample mask = per CFA channel) |
| '22 uniform fallback where all frames clip (text after Eq.7) | A (tested) |
| '22 Eq.8/9 penalty η, step δ, w² in adjoint | A (tested, Eq.9) |
| '22 Eq.10–11 `x=G_ω(z,γ)`, γ trainable 4th channel | A |
| '22 T=3 stages | A (HDR) |
| '22 §4.2 init: sub-pixel FFT (Anuta) on Ward MTB → LK; z0 = Δ_k/ΣΔ_j average of bilinear-demosaiced warped frames, bilinear ×s | A as candidate (O: not coded yet) |
| '22 §4.2: the '21 LK = **200×200 tiles, 4-level Gaussian pyramid, 3 LK stages/level** Δ | A (feature_lk 4×3; box pyramid = labelled) |
| '22 §4.3 1-ch learned features per raw frame, FA-LK 3 iters/scale; **"computed once" not stated** Δ | A lite choice (once) |
| '22 §4.3 confidence g_ρ tiny UNet, 6 ch (bilinear RGB y_k ⊕ W_k y_{k0}) | Phase-2, handcrafted first |
| '22 piecewise affine ~200×200 tiles | O tile-size recheck (not run today) |
| '22 §4.4 lr **1e-4**, App.B lr **1e-5**, both 400k, ½ every 100k; App.B ~2 d Titan RTX; §4.4 no time | O: inconsistency confirmed, lite lr validated independently |
| '22 L1 Eq.13; μ-law "only marginally improved"; Table 7 log ε=1e-2 best μ-PSNR 38.70, **ε=1e-3 collapses (13.74 dB)** Δ | O lite loss ablation (avoid ε≤1e-3) |
| '22 App.B: 11 frames 256², ±6 px / ±1°, bilinear, GT gain ±5 EV, per-frame ±3 EV (independent sampling implied, not stated) Δ | P-protocol |
| '22 Table 1 (×4): Lecouat'21 41.45/2.56, ours 42.42/0.80 → **3.2× smaller** geom (text says "four times") Δ | A as evidence |
| '22 Table 3 HR px mean (median): ×1+noise MTB+phase 3.58 (2.99), 3 PLK 2.77 (2.40), 3 PLK+deep 1.25 (0.95); ×4+noise 5.93 / 3.82 / 2.04 | A as targets |
| '22 Table 4 (K=9 per A.1): none 26.15 / TV 26.51 / tiny 30k 30.71 / small 300k 32.56 / large 3M 34.18; **Table 6 says very-small 60k / small 250k** Δ | A (tiny-prior gap explicit) |
| '22 Table 5 (×4, K=11): 28.50 / 29.28 / 29.77 / 31.42 deep-LK / 34.18 oracle | A (registration first) |
| '22 Table 2 K=11: 37.83 / 39.22 / 0.964 / 0.971 / 65.44 vs Hasinoff+MTB 29.54 / 30.96 / … / 62.07 | A as HDR targets |
| '22 Table 6 Titan RTX K=14 12 MP: ×4 13.4 s (60k) … 38.2 s (3M); **×2 4.7 s … 10.7 s** Δ | A as mobile warning |
| '22 A.3 frames: 28.6 dB @3, +4 dB by 11, ~+1 dB >20, no falloff | A |
| '22 A.5 non-rigid worse, saturated halos, hot pixels upstream | A report-not-hide |
| '22 A.7 no-motion margin ~1 vs ~3 points with motion | A (alignment ≫ fusion) |
| '22 Fig.7 "We do not present HDR results in this figure" (SR-only, K=20/30, ×4) | A ✓ plan §4 |
| Geometric error: '22 §5.4 = mean Euclidean corner distance, HR px (Sanchez'16) | O→rule: report our motion error in both forms on the same fixture (LR-px per-pixel EPE for §5 gates; HR-px corner distance = s × LR corner distance for paper comparisons); never compare across forms |
| Notation μ/η ('21) vs η/δ/γ ('22) vs `hdr_hqs.py` log_penalty/log_step/gamma | **Closed**: v2 code uses '21 names, map in `hqs_v2.py` docstring |
| MFIR certainty (arXiv:2108.08286 §3.3/§4.1) | A-lite (A3b), not rechecked today (Phase 2) |

## 3. D-HDR1 — capture patterns from app code (rechecked)

- LK-R HDR burst (`LkrHdrDecision.kt:30-31,54-73`): ZSL 0 EV frames + shorts **−3, −6 EV** when a
  clip plateau is measured, + one long **+1.5 EV** when shadows are read-noise limited and
  ≤1/8 s (`RawCameraController.kt:11988`); ≥2 frames at 0 EV; K = the user's frame count
  (bracket frames replace the oldest ZSL frames). Debug bracket `[0×5, −3, −6, +1.5]`
  (`RawCameraController.kt:11978`).
- **Not shutter-only:** a −6 EV short below the sensor's fastest shutter takes the rest from ISO
  (`RawCameraController.kt:5456-5457`; merge reads ExposureTime×ISO per frame) ⇒ per-frame
  (α_k, β_k) needed in that case, not one fit.
- Reference = the 0 EV ZSL frame (F00). The paper's "central" rule picks a **−3 EV** frame for
  K=4 `[0,0,−3,−6]` (measured, JSON `G k0 …`) ⇒ v2 uses the metered frame, central-by-value only
  as fallback.
- Separate (non-merge) bracket DNG modes: ±2 / ±4 EV 3-frame, shutter-only
  (`HdrBracketConfig.kt`), never merged in-app.
- ⇒ plan §8.4 "capture-matched sorted brackets, EV steps ⅓–⅔, K=3–18" is **contradicted**;
  lite-protocol synthesis must use {0 EV ×(K−2..K−3), −3, −6, optional +1.5}, ISO top-up case.

## 4. Speed vs locked budgets (≤8 s 1×, ≤12 s 2× SDR) — recorded data only

**No device was attached today (`adb devices` empty): no new sustained profile was run.** Recorded
Mali-G615 MC2 (Redmi lapis) numbers:

| Case | Time | Source |
|---|---:|---|
| Lite 1× car 8 fr, default | 13.2–13.9 s | memory lkr-speed-2026-11-26 (phone) |
| Lite 1× car 8 fr, fast switches (LK_TOL/LK_IT/NE; eye check pending) | 10.1–10.5 s | same |
| Lite 2× zoom crop car 8 fr | ~10.5–10.8 s quiet | same |
| Lite production 2026-12-03, 133623 20 fr: full 1× / zoom2 / full 2× | 18.1 / 16.8 / 65.7 s | memory lkr-phone-bench-2026-12-03 |
| Same, Samsung 14 fr | 14.2 / 13.1 / 51.2 s | same |
| GPU (1 worker) fast config | ~8.0 s; nes 1.3, rescue_e 0.8, fin 0.67, rcd_start 0.47, weight chain ~1.9, post ~0.65, non-shader ~2.6 s | lkr-speed-2026-11-26 |
| Full LK-R (not Lite) Lapis stage profile | 41.98 s, resid/adj 46.7 %, robust weights 40.7 %, motion 12.7 % of shader time | `docs/performance/lkr-full-lapis-stage-profile-2026-11-22/README.md` |

- Plan §0's "current Lite 18–24 s (8 fr)" is the 2026-11-13 historical table
  (`tools/merge/lkr-lite/README.md:166`); it is stale.
- Feasibility: at **8 frames**, 1× needs −23 % (fast config) to −42 % (default); 2× crop already meets
  ≤12 s. At **14–20 frames** 1× needs −44 % to −56 %. The plan does not say at which K the budget
  holds. That is an owner decision (below), not a re-base.
- Peak memory: 2026-12-03 PSS 1.05–1.78 GB vs the 768 MB solver budget.

## 5. Spikes — facts pinned today (measurements need the device)

- **S1 / D-host:** `KomputePipeline<State>` = sequential node list (`runAll` loops nodes,
  `KomputePipeline.hpp`); nodes register via `PHOTON_NODE(Name, Params)` + CMake catalog
  (`framework/tuning/NodeDeclaration.cmake`, requires `#ifndef PHOTON_DISCOVER_TUNABLES`);
  `TensorPass<ShaderLibrary>` statically checks port binding. **`FramePasses` exists**
  (`postpipeline/PostPass.hpp`, `PostState.hpp`, used by Bayer2Float/ESD3D2/… nodes) and
  **`inspectMotion` exists** (`esd4d/Burst.hpp`, `nodes/MergeFrames.cpp`). Plan §0 row "not verified
  by name" is wrong. Kompute is built with 10 local patches (`esd4d/cmake/kompute-*.patch`). RawLens
  has **no Kompute today** (no CMake/gradle reference). So RawLens-module hosting = vendoring
  `framework/kompute` + patched Kompute + tuning codegen; fork-side hosting = the nodes live in the
  fork and RawLens consumes them. Decision left to the maintainer.
- **S2 motion solve:** current Lite already uses option (b): affine GN sums on GPU (`jac.comp`),
  host `solve6` (`lkrl_solver.cpp:484,2159`) per tile, latency hidden by 3 workers; the local
  field is solved on GPU (`solveblk.comp`, no readback). The fork's `runAll` has no async hook, so
  (b) in the fork means one readback per tile-iteration round. Stall times: need the device.
- **S5 prior backend:** Lite `unet_conv.comp` / `prior_conv.comp` exist; ESD4D has ncnn
  (`esd4d/cmake/Ncnn.cmake`). The timing comparison needs the device.
- **Quad contract capture:** done in Python (§1): mapping + phase formula + GLSL hash pinned.
  Lite-binary Quad fixtures (app-path originals, `--bin-quad`, `out_div=2`) not yet dumped.

---

# Follow-up 2026-12-15 (phone connected): M0 device baseline + step 1 adjoint prototype

Owner answers (2026-12-15): budgets → **as fast as possible** (no fixed K); hosting → **everything in
RawLens `tools/` like current LK-R Lite** (`tools/merge/lkr-v2`, Lite's `lkrl::Gpu` Vulkan host as the device
layer; no Kompute vendoring); rest = my choice → HDR training follows the app capture pattern (§3).

## M0 sustained baseline, current Lite (lapis 25080RABDG, MT6878, Mali-G615 MC2)

Build: `tools/merge/lkr-lite/build/android` (`-DLKRL_ANDROID_CLI=ON`, NDK 27.0.12077973), today's tree; run
from `/data/local/tmp/lkrbin` with app models (NPU), car burst 8 frames, `--hdr 0`, 3 workers.
Three alternating runs (CPU big cores ~52 °C):

| Case | run 1 | run 2 | run 3 |
|---|---:|---:|---:|
| 1× full frame 4080×3060 (80 tiles) | 13.75 s | 14.04 s | 13.88 s |
| 2× zoom crop 2040×1530 (35 tiles) | 15.01 s | 14.34 s | 13.03 s |

Per-dispatch, 1 worker (`--workers 1 LKRL_PROF_N=1`; GPU sum 10.4 s at 2×, 11.1 s at 1×):

| 2× | ms/call | | 1× | ms/call |
|---|---:|---|---|---:|
| adj_s2 (fused resid + weighted adjoint) | 10.69 | | nes (normal-equation build) | 11.26 |
| unet_conv | 10.21 | | rescue_e | 10.61 |
| rescue_e | 7.97 | | lkr_weight_th | 6.42 |
| jac | 4.68 | | lkr_weight_t | 4.96 |
| jacblk | 4.50 | | lkr_resid | 4.33 |
| resid | 3.00 | | jac | 4.20 |
| cdupd | 2.82 | | ne_zupd (per step) | 1.86 |

The largest GPU consumers besides the solve are rejection/weights/finish (`rescue_e`, `lkr_weight_*`,
`fin` 1360 calls at 1×), i.e. the passes v2's single fused weights shader replaces (§3 plan).

## Step 1: Vulkan operator/adjoint prototype (`tools/merge/lkr-v2`)

New: `shaders/v2_common.glsl`, `v2_resid.comp` (fused fwd + residual + weighting), `v2_adj_gather.comp`
(atomic-free, 1 HR px/thread), `v2_adj_gather4.comp` (atomic-free, 2×2 HR px/thread), `v2_adj_scatter.comp`
+ `v2_fix2f.comp` (Lite-style int32 fixed-point scatter, reference A/B), `v2_jac.comp` (Eq.7 normal
equations, 27 sums), `host/v2_adjoint_check.cpp`. `cfa_block ∈ {1,2,4}` through spec constants 900–902,
S ∈ {1,2} compile-time, local field and exposure gain on the same path.

**Gather adjoint = exact transpose:** each HR location gathers the sub-samples whose taps can reach it:
the affine inverse plus one field fixed-point step, then a band of ±0.1 grid units around the exact tap
band. The taps are recomputed with the same `warpQ/subPos/taps` code as the forward pass. That gives
exactly the same float taps, so no fixed point and a deterministic order.

### Parity vs frozen oracle fixtures (12: s × block × {affine, affine+field}), Mali-G615 and Mac (MoltenVK) identical verdicts

| quantity | worst over 12 | gate |
|---|---:|---:|
| fwd (rel) | 9.1e-7 | 1e-5 |
| adjoint gather (rel) | 1.1e-5 | 3e-5 |
| adjoint gather 2×2 (rel) | 1.1e-5 | 3e-5 |
| adjoint scatter (rel) | 1.1e-5 | 1e-4 |
| GPU dot-test ⟨Uz,r⟩ vs ⟨z,Uᵀr⟩ (gather) | 1.6e-6 | 1e-5 |
| per-sample Jacobian (rel) | 1.8e-6 | 1e-4 |
| JᵀJ / Jᵀr sums (rel) | 1.3e-7 / 3.7e-6 (no ties) | 1e-4 |
| coverage Uᵀ1 (rel) | 1.1e-5 | 3e-5 |
| validity mismatches | 0 | 0 |

One fixture (s2_b1_field) has 1 sample on an fp32-vs-fp64 cell-edge tie: the Jacobian takes the
other one-sided slope there, so its JᵀJ is off by 4e-5. Values are continuous, so fwd/adj are
unaffected. It is counted (`jtie`), not hidden.

### Timing, Mali-G615, 1 process alone, 30 iterations, K = 8 (ms per dispatch)

| s, tile (LR) | field | resid | gather 1px | **gather 2×2** | scatter + fix2f | jac |
|---|---|---:|---:|---:|---:|---:|
| 1, 320 | off | 1.4–1.9 | 1.9–2.4 | **1.1–1.4** | 3.1–4.4 | 5.9–6.7 |
| 1, 320 | on | 1.6–1.7 | 3.0–3.2 | **1.5–1.8** | 3.2–4.1 | 6.0–6.6 |
| 2, 320 | off | 3.4–3.9 | 8.4–9.0 | **4.9–5.8** | 11.3–12.0 | 8.1–11.8 |
| 2, 320 | on | 3.6–3.8 | 11.9–13.4 | **6.3–7.4** | 11.8–16.4 | 8.3–11.7 |
| 1, 416 | on | 3.7 | 5.7 | **3.0** | 7.2 | 11.9 |
| 2, 416 | on | 7.4 | 19.8 | **10.9** | 20.2 | 15.7 |

- **The 2×2 gather is the adjoint to use:** 1.8–2.3× faster than fixed-point scatter in the same
  harness, float-exact, no atomics. Plan §1 "Adjoint: SSBO scatter, single path" is replaced by gather;
  scatter stays as the A/B reference.
- **Against Lite at 2× (1 worker):** v2 resid + gather 2×2 = 10.0–11.1 ms vs Lite `adj_s2` (fused) 10.69 ms.
  Per z-step that is **parity, not a win.** v2's speed has to come from the graph: Jacobi steps
  (fewer z-steps), one fused weights shader instead of the rescue/weight chain (≥4 s summed at 1×),
  no DCT/finish chain, NE-style fixed-weight steps at 1× (Lite `ne_zupd` 1.86 ms/step beats any
  resid+adjoint pair).
- `v2_jac` is slow (6–12 ms, 64 registers / 50 % occupancy). Samples per lane 8→32 changed nothing,
  so it is not the reduction. It is open, but it runs once per GN step, not per z-step.
- malioc (G615): all v2 passes LS-bound; resid 32 regs (s1) / 52 (s2), gather 1px 54/56, gather 2×2 64/64 (50 % occupancy: next lever), scatter 22/41,
  jac 64. Hoisting the affine/field loads out of the sub-sample loop did not change LS or timing
  (the compiler already shared the loads).

---

# Steps 2–3 (2026-12-15, in progress): lite-protocol training + tile graph + NPU prior

## Step 2: lite-protocol training (python/lkr/v2: lite_model.py, lite_train.py)

- **One schedule string drives training and inference** (`ZZM|ZZMP|ZZP` = 6 Jacobi z-steps, 2 in-loop GN motion
  steps, 2 bounded prior pulls). Per-token mu/eta/alpha/gamma are learned; the solver is unrolled through the exact
  inference ops (OpsV2, M0-verified).
- **Prior = bias-free packed ResUNet restricted to Lite's `unet_conv.comp` ops** (3×3 conv s1/s2, 2×2 tconv,
  skip-add, ReLU; width 16, 3 scales, 34k params). It is packed 2×2 like Lite's UNet: 20 channels in
  ([z/m, γσ/m, coverage·s²/K] unshuffled), 12 out. The shuffles live in the GPU pack/pull shaders, so the NPU
  graph has no DEPTH_TO_SPACE.
- **Synthesis (no inverse crime)**:
  - Zurich Canon full-resolution JPEGs (168, re-downloaded, last 16 held out), half-res DCT decode, linearised.
  - Each LR sample = box integral over the frame's true warped footprint, at 4× the HR grid (≠ the solver's
    bilinear-at-s² operator). GT = HR box average.
  - Block CFA 1/2/4 with random phase.
  - Noise: shot gain a = base ISO…ISO ~8000, read b ≤ a/30. Scene level 0.04–0.25 after AE; top 0.1 % at 0.6–1.4 × white.
  - Moving occluders in 30 % of bursts. Coarse-motion error 0.3 px. ±10 % noise-fit error.
  - Clip mask = `y < 1` (the deployable rule; an earlier oracle clip from the clean signal was a train/inference
    mismatch, found by the GPU parity check, fixed).
- **Two GPU-cost choices folded into the model**: one normaliser per tile (m = mean z0) for the weights and the
  prior input (no per-iteration reductions on the GPU), and the packed prior (4× fewer conv pixels).
- **First eval, step 1000 of 8000** (synthetic held-out 2×, 24 bursts): prior +0.9 dB over the no-prior solve,
  dark-flat error −23 %, HF slope 0.41 → 0.43. Final numbers pending.
- No-prior check: 6 → 12 → 24 z-steps do not sharpen (HF slope 0.26 → 0.24): the box+bilinear operator's HF
  null space, so the deblur is the prior's job (the paper's design), not more steps.

## Step 3: tile graph (tools/merge/lkr-v2: host/v2_tile.cpp, v2_litert.{h,cpp}, shaders v2_ppack/v2_pull, gather4 ZUPD)

| token | GPU passes |
|---|---|
| Z | `v2_resid` (R = valid·W·(Uz−y)) + `v2_adj_gather4` ZUPD (z −= η(UᵀR + μ(z−x))/(D+μ), fused) |
| M | `v2_resid` + `v2_jac` → host 6×6 solves (ridge 1e-6, k0 fixed) → weights + coverage |
| P | `v2_ppack` → prior (LiteRT NPU, or Lite `unet_conv` ×16 on Vulkan) → `v2_pull` |
| (W, D) | `v2_resid` MODE_WEIGHTS (inverse variance × clip × Cauchy) + `v2_adj_gather4` of W |

**Parity vs PyTorch, whole schedule** (6 cases: s ∈ {1,2} × block ∈ {1,2,4}; Mac MoltenVK and Mali-G615 identical
verdicts):

| | worst x rel RMS (vs m) | worst x max/max | worst motion |
|---|---:|---:|---:|
| no prior (fp32 GPU) | 1.3e-5 | 7.4e-5 | 1.7e-3 px |
| prior on Vulkan (fp16 unet_conv) | 7.8e-5 | 1.6e-4 | 1.7e-3 px |
| prior on NPU (LiteRT f32 model) | 8.1e-5 | 1.7e-4 | 1.7e-3 px |

**Prior backend (spike S5), MT6878, 2× tile (packed 320×320×20)**:

| backend | per pull |
|---|---:|
| Vulkan, Lite `unet_conv` (16 dispatches) | 189 ms |
| LiteRT NPU, a16w8 | 6.1 ms native / 10.5 ms wall |
| **LiteRT NPU, f32 model** (all 25 ops on NPU, 1 partition) | **7.6–8.2 ms native / 14–15 ms wall** |

f32-on-NPU vs TFLite CPU: 7e-4 relative RMS, so no QAT is needed (Lite's 2026-12-04 note "float TRANSPOSE_CONV
fails" does not hold for this graph). Wall includes 8 MB of host copies per pull; AHB zero-copy removes them.

**Graph timing, Mali-G615 + NPU, K = 8, random data (compute-equivalent), full frame of tiles:**

| | tile | 1 worker | 2 workers | 3 workers | Lite today (whole pipeline) |
|---|---|---:|---:|---:|---:|
| 2× (35 tiles) | 320 LR | 6.12 s | **4.60 s** | 5.34 s | 13.0–15.0 s |
| 1× (80 tiles) | 416 LR | 10.30 s | 7.48 s | **6.71 s** | 13.8–14.0 s |

Single-tile profile (2×, 1 worker): GPU 108 ms (resid 39, z-step gather 34, weights gather 16, jac 15, pack+pull
4), NPU 2×15 ms wall, ~34 ms submit/sync. With the prior on Vulkan the tile is 492 ms (conv 377 ms): the Vulkan
prior is only the no-NPU fallback.

Not yet included (integration step): front end (coarse align, seed demosaic), tile assembly/finish. Real-burst
quality vs Lite is the release gate and is not measured yet.

## Integration behind a switch (plan step 6, opt-in) and first real-burst result

- **Lite seam:** `lkrl::SetTileSolverHook` (`lkrl_api.h`, `lkrl_adapter.cpp`). Default nullptr, so the app and
  Lite are unchanged. A hooked tile skips Lite's DCT / UNet / post-fit prior / lost-frame chroma and gets the
  same finish. `lkrv2_full_run` = Lite's own `lkrl_full_run.cpp` (same front end, tiling, noise fit, coarse/tile
  LK, block search, finish, DNG) + `tools/merge/lkr-v2/host/v2_hook.cpp` (`LKRV2_MODEL`, `LKRV2_NPU`, `LKRV2_NPU_DIR`).
  Declined to Lite: other scale, HDR brackets, tile size not a multiple of 16 (car 2×: 35/35 accepted).
- **Same session, phone, car 8 frames, 2× (2040×1530 → 4080×3060), `--hdr 0`, full merge:**

| | run 1 | run 2 |
|---|---:|---:|
| Lite (default, NPU UNet) | 14.30 s | 13.64 s |
| **v2 (NPU prior), 3 workers** | **9.09 s** | **8.19 s** |
| v2, 2 workers | 9.20 s | 8.15 s |

- **Quality, same burst (step-1000 and step-2000 checkpoints, identical):** colour means within 0.6 %, no tile
  or colour defects; but **v2 is visibly softer** in foliage / rock texture. HF energy (5-tap binomial
  high-pass, centre 2048×3072) = 0.60 of Lite's, HF correlation 0.88. Hold-out frame (residual / noise, lower
  better): frame 3 Lite 1.43 vs v2 1.62, frame 6 Lite 2.81 vs v2 2.56; block p50 0.51 vs 0.56 and 0.59 vs 0.64.
  **Quality gate not met** (parity at best, softer).
- **Diagnosis:** training to step 2000 did not change the real-burst HF (0.604 → 0.606), so more steps of the
  same setup will not fix it. The softness is structural:
  1. The bilinear seed plus 6 Jacobi steps leaves the HR high frequencies unconverged (synthetic no-prior HF
     slope 0.26–0.41, flat in step count). Lite starts from an RCD/MHC image and runs 24 LK-R-response
     data steps.
  2. The 34k prior trained on half-decoded DSLR JPEG scenes with L1 is a smooth denoiser, not a deblurrer.
  3. Lite's local motion field (dloc) is not used by v2 yet.
- **Next (quality before more speed):**
  - (a) Lite's sharp start image as the seed, trained with the same seed.
  - (b) A schedule with more data work: Z is only ~9 ms per 2× tile, so 12–16 z-steps cost ~0.5 s per frame.
  - (c) HF-aware loss and sharper GT (full-resolution decode, a box-integrated scene at higher M).
  - (d) Local field in the graph (the operators already support it, M0/step 1).
  Gate each change on the hold-out ratio + HF vs Lite on car, 133623, night.

## RCD seed (fix 1) and owner decisions
- Seed = Lite's CPU `RcdRggb` + `UpsampleBilinear` (`tools/merge/lkr-v2/host/v2_seed.cpp`). The hook and Python
  training (ctypes `libv2_seed`) run the same code. Model `.txt` ends with `seed rcd`.
- Phone, car 2×, v2 vs Lite (detail = HF energy vs Lite; hold-out residual/noise, lower is better; Lite f3 1.43 / f6 2.81):
  - bilinear + prior: 0.61, 1.62 / 2.56
  - bilinear, no prior: 0.51, 1.89 / 2.70
  - RCD, no prior: 0.68, 1.48 / 2.54
  - RCD + bilinear-trained prior: 0.79, 1.43 / 2.58
- Synthetic 2× (no prior): 6 → 24 z-steps adds little HF and costs about 0.45 dB (noise), so fix 2 was dropped.
- Fine-tune with the RCD seed (`runs/s2_rcd`, 3000 steps from s2_b@2000), held-out synthetic, prior on:
  psnr_rel 15.25 (s2_b@2000 14.93), HF slope 0.506 (0.412), dark-flat 0.0395 (0.0436). Eval noise between
  checkpoints is about ±0.5 dB (step 2000 15.82). Exported to `python/lkr/v2/runs/s2_rcd/lkrv2_s2_rcd`. **Real-burst
  gate not run yet.**
- Phone froze during a Lite 20-frame 133623 hold-out run. Work is Mac-only now.
- Owner decisions: v2 replaces Lite after the gates pass (plan §0.7); lite mode follows Lecouat 2021 + 2022
  more closely, P1–P5 (plan §0.8).

## First Mac gate (RCD-seed model `s2_rcd`), 2×, Lite vs v2 (same binary, hook off = Lite)

| burst | Lite hold-out f3 / f6 | v2 f3 / f6 | detail vs Lite | Lite s | v2 s |
|---|---|---|---:|---:|---:|
| car 8 f | 1.43 / 2.81 | **1.38 / 2.51** | 0.77 | 5.5 | **2.7** |
| 133623 20 f | 1.15 / 1.18 | **1.03 / 1.05** | 1.02 | **4.5** | 5.3 |
| night 8 f | 1.07 / 1.07 | **1.04 / 1.04** | 0.59 | 3.0 | **2.6** |

Mac times use the Vulkan conv prior (no NPU), so they are not phone numbers.

Visual defects the hold-out number misses:
1. **Night tile seam.** Denoise strength jumps at a tile edge. Cause, confirmed with `LKRV2_WLEVEL` (seam
   gone at a fixed level): data weights were normalised by the tile mean (`a·m+b`). Fix: one level per image,
   the reference median (`FullStats::median_level` → `SolveParams::image_level`), the same rule in training
   (`--wlevel image`, patch reference median). Retraining as `runs/s2_rcdw`.
2. **Coloured single-pixel dots on night.** Overall v2 has fewer isolated outliers than Lite (night 4.7k vs
   11.8k, car 4.2k vs 19.5k). The visible ones are reference-frame outliers carried by the single-frame seed.
   Expected fix: P1 multi-frame seed.
3. **No night grain** (detail 0.59 is mostly removed noise). The night look is a §0.7 item.
4. **Car: wind-moving tree smeared.** Needs the local warp field (§0.7).

## P1 + P2 code (plan §0.8), parity-checked
- **P1 seed** (`lite_train.avg_seed`, `--seed avg`; GPU `v2_resid` MODE_SEED + gather4 + `v2_seedavg.comp`,
  `Graph::seedAvg`). Per-pixel least squares over all unclipped samples, U^T(g y) / U^T(g²), with the exact
  operator and the coarse motion: Lecouat 2022 §4.2's exposure-normalised align-and-average. The reference RCD
  fills thin coverage (κ = 0.25 × mean coverage), and only where the RCD is below the clip.
- **P2 exposure:** `gain` = exposure / reference in the forward model, Jacobian and coverage (gain² W via
  MODE_WGAIN, `Graph::setExposure`). The hook accepts bracket tiles from a model exported with `hdr 1`.
- **Censored clip** (`--censor`): a clipped sample counts with weight σ((1−ŷ)/τ), τ = √(a+b). It acts as a
  lower bound where the model predicts below white. This replaces 2022's "uniform weights where all frames
  saturate", which pulls towards the clip. A hard ŷ<1 switch broke GPU/CPU parity (s2 b4 7.6e-3), the soft one passes.
- **Bracket synthesis** (`--hdr P`): half the bursts use the app's pattern (0 EV + −3/−6 EV shorts), half use
  per-frame −3…0 EV. Highlights 1.5–8× white, the reference clips, GT = irradiance masked where every frame clips.
  Eval reports same-exposure and `hdr_*` sets separately.
- **Parity** (random-weight models, s1/s2 × block 1/2/4, bracket + P1 seed + image level + censor):
  18/18 PASS. Seed ≤ 3.6e-7, no-prior ≤ 7.9e-6 (rms/m ≤ 1.1e-5), prior rms/m ≤ 4.4e-4, motion ≤ 9.4e-4 px.
  Same-exposure cases unchanged (PASS).

## Seam fix result (`s2_rcdw`, per-image weight level)
- Synthetic: psnr_rel 15.24 (s2_rcd 15.25), HF slope 0.514 (0.506), dark-flat 0.0357 (0.0395).
- Mac gate hold-out f3 / f6: car 1.36 / 2.51, 133623 1.04 / 1.06, night 1.05 / 1.06. All still beat Lite.
- Night tile seam: **gone** (visual). Coloured single-pixel dots remain, the P1 target.

## P1 vs RCD seed (synthetic 2×, 16 bursts per set, untrained schedule, prior off)

| set | metric | RCD | P1 avg |
|---|---|---:|---:|
| same exposure | seed alone, psnr_rel | 8.64 | **11.09** |
| same exposure | after 6 z, psnr_rel | 10.13 | **10.82** |
| same exposure | after 6 z, dark-flat error | 0.50 | **0.10** |
| brackets | after 6 z | 5.06 | **7.01** |
| brackets | after 6 z, censored clip | 5.10 | **7.41** |

Training P1 + P2 together: `runs/s2_p12` (`--seed avg --wlevel image --censor --hdr 0.3`, from `s2_rcdw`).

## P5 code (plan §0.8), not trained yet
`--unprocess brooks` follows google-research `unprocessing/unprocess.py` (Apache-2.0, rechecked 2026-12-15;
own implementation):
- **Scenes:** inverse smoothstep → gamma 2.2 expansion → random rgb2cam (4 XYZ→cam matrices, U[1e-8, 1e8)
  weights, rows sum to 1) → highlight-safe inverse gains (rgb 1/N(0.8, 0.1), red U[1.9, 2.4), blue U[1.5, 1.9),
  mask ((gray − 0.9)/0.1)² above 0.9) → clip.
- **Noise:** shot log-U[1e-4, 0.012), read = exp(2.18 ln shot + 1.20 + N(0, 0.26)).
- **Motion:** 2022 App. B ±6 px, ±1° (App. B was read as summary only), margin 12.

Synthetic numbers across protocols are not comparable, so P5 is judged on the real-burst gate.
**Real HDR brackets are missing on the Mac** (`~/Downloads/HDR 1/2/3` from memory are gone). P2 can only be
gated on synthetic brackets until a new real bracket burst is available.

## P1 + P2 model `s2_p12` (P1 seed, censor, 30 % brackets): mixed, two seed defects found
- Synthetic same-exposure psnr_rel **16.01** (rcdw 15.24), HF 0.526. Brackets 10.51 with the prior (7.00 without).
- Mac hold-out f3 / f6: car 1.53 / **2.24** (rcdw 1.36 / 2.51, Lite 1.43 / 2.81); 133623 1.04 / 1.06; night
  **1.04 / 1.05**. Slower: P1 seed = 2 submits + a host reduction (car 3.7 s, 133623 7.1 s on Mac).
- Defects:
  1. **Fully clipped lamps turn into magenta garbage** (night HF 4.07× Lite). Where every sample clips,
     coverage = 0 and the RCD fill was off (RCD clipped) → 0/0. Fix: the fill keeps 1e-3 weight where clipped.
  2. **Wind-moving tree ghosted more** (car f3, crop 2). The plain average carries the motion into z, and the
     robust weights then protect the ghost. Fix: robust P1 average. Each sample is weighted by Cauchy agreement
     (k = 2σ) with the reference-RCD prediction, one-sided where that prediction is clipped, so bracket shorts
     still fill highlights.
  3. Training bug, fixed: the seed used the true noise a, b. It now uses the ±10 % fitted ones, as the device does.
- After the fixes: parity 18/18 PASS (seed ≤ 3.7e-7). Retraining as `runs/s2_p12r`.
- Open, seen on car crop 4 in both rcdw and p12: a faint grid / hatching texture in a sunlit foliage patch.
  Not in Lite's crop. Likely aliasing / zipper, which is Lite's zipper-fix territory (§0.7).

## P3 first check (2022 feature-pyramid LK, token `L`, untrained)
`LiteV2(schedule with L, feat=C)`. The grey is CFA-free: a 2B×2B box over unclipped samples always holds
R:G:B = 1:2:1, divided by gain and image level. An optional tiny U-Net turns it into C feature channels.
Forward-additive multi-scale LK runs 3 iterations per scale (`feature_lk` from M0; `feature_lk_multi` adds channels).
Motion error over 8 synthetic 2× bursts (128 px, px mean displacement):

| | mean | median |
|---|---:|---:|
| coarse p0 | 0.349 | 0.345 |
| GN on the image model (M, current) | 0.144 | 0.126 |
| LK on grey, 4 levels | 0.144 | 0.079 |
| **LK on grey, 3 levels** | **0.105** | **0.079** |
| LK on grey, 2 levels | 0.108 | 0.079 |

There is one outlier burst (0.35 px): no robust weighting in LK yet. Next: robust IRLS inside LK, then train the
feature net end to end, then the GPU twin.
- Robust IRLS in LK (noise-model σ, Cauchy k 3 / 2): median 0.079 → 0.071 / 0.069, but the Quad outlier got
  worse (0.35 → 0.50). On Quad the 4×4-box grey is a strong low-pass, so LK loses precision there (GN 0.19).
- Schedules, 12 synthetic 2× bursts, untrained, prior off:

| schedule | motion mean | median | Bayer | block | psnr_rel |
|---|---:|---:|---:|---:|---:|
| ZZM\|ZZMP\|ZZP (current) | 0.166 | 0.183 | 0.166 | 0.166 | 13.18 |
| ZZL\|ZZLP\|ZZP | 0.109 | 0.079 | 0.067 | 0.168 | 13.51 |
| **ZZL\|ZZMP\|ZZP** (LK, then GN) | **0.089** | **0.061** | **0.065** | **0.123** | **13.52** |
| ZZLM\|ZZMP\|ZZP | 0.122 | 0.113 | 0.115 | 0.132 | 13.36 |

  P3 step 1 = schedule ZZL|ZZMP|ZZP: LK on grey brings range and robustness, GN on the image model the
  final precision. Next: train with it (prior fine-tune), the GPU twin of L (grey, pyramid, LK sample /
  Jacobian reductions), then learned features (ablation-gated, expected to help block CFA most).
- **GPU token L** (`v2_grey.comp` grey + 2×2 pyramid, `v2_lkjac.comp` per-workgroup 27 sums,
  `Graph::lkMotion`: host 6×6 + ridge 1e-6, 3 levels × 3 iterations = 9 small submits; model line `lk L I`).
  Parity on 128 px random-weight models, schedule ZZL|ZZMP|ZZP, s1/s2 × block 1/2/4 with P1 seed, level and
  censor: 17/18 PASS (no-prior motion ≤ 4.9e-4 px). The fail is s2 / block 4: motion 2.18e-3 px against a
  2e-3 gate, rms/m 3.3e-4. Three more block-4 seeds pass (≤ 5.6e-4 px), so it is fp32 summation order on an
  ill-conditioned burst (the 8×8-box grey of a 4×4 CFA). Fix before release: LK about the tile centre on
  both sides. The case stays as a regression test.
- LK about the level centre (q = A(u−c) + c + t′, update t += dt′ − dA·c; Python and GPU): s2 / block 4 parity
  2.18e-3 → **1.97e-4 px**. Now 18/18 PASS, motion ≤ 2.7e-4 px.

## Robust P1 + P2 model `s2_p12r` = new base
- Synthetic same-exposure psnr_rel **16.09**, HF 0.525, dark-flat 0.0346. Brackets 11.78 (8.77 without prior).
- Mac hold-out f3 / f6: car **1.34 / 2.51**, 133623 1.06 / 1.08, night **1.03 / 1.04**. All six beat Lite
  (1.43 / 2.81, 1.15 / 1.18, 1.07 / 1.07). Detail vs Lite: car 0.88, night 0.63.
- Visual: the clipped-lamp garbage is **gone**. No extra wind ghost on the car tree compared with rcdw. The
  car crop-4 grid texture remains.
- Night coloured dots, raw check (`hotpix.py`, sensor ~(815, 1355), 8 frames): **not hot pixels**. Bright points
  move between neighbouring sites and change 0.03–0.18 across frames (flicker / leaves). The point is sampled at
  a different CFA colour in each frame, which gives false colour. Fix category: flickering / moving point lights
  in the training synthesis (none today) + the learned rejection (P3b) + isolated-point chroma handling.
  Lite covers this with its temporal guide / lost-frame chroma cleanup.

Fine-tune with the LK schedule `ZZL|ZZMP|ZZP` from `s2_p12r` running: `runs/s2_p3a`.

## P3 step 1 on real bursts (Mac, hold-out f3 / f6, merge ms)
L and M carry no learned parameters, so schedules can be swapped on the same weights (p12r) to isolate them.
Robust LK = Cauchy IRLS, k 3 noise σ, σ per level from that level's grey (Python == GPU, 12/12 PASS).

| model / schedule | car | 133623 | night | ms car / 133623 / night |
|---|---|---|---|---|
| Lite | 1.43 / 2.81 | 1.15 / 1.18 | 1.07 / 1.07 | 5500 / 4500 / 3000 |
| p12r ZZM\|ZZMP\|ZZP | 1.339 / 2.507 | **1.059 / 1.079** | **1.034 / 1.040** | 3537 / 6951 / 3276 |
| p3a (fine-tuned) ZZL\|ZZMP\|ZZP, plain LK | 1.342 / 2.538 | 1.086 / 1.093 | 1.034 / 1.040 | 3523 / 6939 / 3385 |
| p12r ZZL\|ZZMP\|ZZP, plain LK | 1.352 / 2.541 | 1.087 / 1.095 | 1.035 / 1.042 | 3633 / 7125 / 3487 |
| p12r ZZL\|ZZMP\|ZZP, robust LK | 1.333 / 2.502 | 1.087 / 1.095 | 1.035 / 1.041 | 3601 / 7250 / 3453 |
| p12r ZZLM\|ZZMP\|ZZP, robust 3×3 | **1.329 / 2.497** | 1.062 / 1.080 | 1.034 / 1.040 | 3944 / 8193 / 3773 |
| p12r ZZLM\|ZZMP\|ZZP, robust 2×2 | 1.331 / 2.498 | 1.062 / 1.080 | 1.034 / 1.040 | 3804 / 7863 / 3706 |

- On real tiles the motion already comes from Lite's front end (coarse + patch seed + local), so the
  synthetic gain (motion error −46 %, from random-init bursts) mostly disappears.
- Replacing M with L costs precision (133623 +0.03). Robust weighting helps where there is wind (car).
- L + M: car −0.7 % / −0.4 %, the others neutral, time +8–13 % (2×2) on the Mac.
- **Decision: not adopted yet** (gain below the noise of three bursts, real time cost). The code stays (GPU
  + parity). It is re-tested with (a) learned features (the 2022 module itself, feat > 0), (b) real
  large-motion / parallax bursts (motion category gate), and (c) phone timing.

## P5 (Brooks 2019 unprocessing, paper protocol) = `s2_p5`, fine-tune from p12r, 3000 steps
Cross-protocol eval (`xeval.py`, same 16 val images and seed; psnr_rel same exposure / brackets):

| model | eval ours | eval Brooks | real hold-out car / 133623 / night (f3) |
|---|---|---|---|
| p12r (lite protocol) | **15.51 / 12.16** | 16.54 / 14.55 | **1.339** / 1.059 / 1.034 |
| p5 (paper protocol) | 15.18 / 11.56 | **16.82 / 15.60** | 1.394 / 1.061 / 1.036 |

Each wins on its own protocol. The real bursts agree with ours (car −4 % for Brooks, the others tied).
So p5 is the **paper-protocol model** (label `protocol=paper-brooks`, for the paper benchmark and comparison)
and the release line stays on our synthesis, as plan §0.8 / P5 asks: report both, ship by the real gate.

## Flickering point-light synthesis (`--points 0.25`, `s2_pts`, fine-tune from p12r)
Hold-out: car 1.331 / 2.515, 133623 1.063 / 1.086, night **1.028 / 1.033** (p12r 1.034 / 1.040). Night isolated
outliers unchanged (1330 / 2388 / 2175 vs 1308 / 2260 / 2143), and the orange dot in crop 3 is still there.
Training data alone cannot fix it: the solver has no per-frame rejection beyond the fixed Cauchy k = 2. The
synthesis stays for P3b (learned g_ρ rejection). Base stays p12r.

## New real bursts 2026-12-15 (Mac, `gate_new.sh`; ~/Downloads/My/Bursts-2026-12-15)
HDR1/2/3: 8 frames, 5 × 0 EV, −3 EV, −3.8 EV (1/10000 cap), +1.5 EV; sunlit sky, deep shadow, moving cars.
Railing (160624, 16 f): near/far parallax. Palm (160700, 16 f, gyro): wind.

- **Lite CLI: hold-out + HDR enabled** (was refused). The exposures rotate with the frames, the held-out
  frame's exposure is dropped from the merge (adapter) and used for its noise variance, as before.
- **v2 hook HDR bug fixed.** Lite HDR tiles arrive in reference units (× 1/e_k) with clips marked at
  ≥ hdr_clip (≈ 14 here). The hook copied them raw and applied e_k again, so the gain was applied twice and
  the clip marks read as 14× white signal. It now converts to own units (clip → 1) and seeds from the
  converted reference. Same-exposure bursts are unaffected (copied as before). Before the fix: HDR1 f3 28.9.

| hold-out (residual / noise) | Lite f3 / short f5 | v2 p12r f3 / f5 | merge ms Lite / v2 |
|---|---|---|---|
| HDR1 | 6.23 / 0.357 | **5.03 / 0.342** | 3222 / 3639 |
| HDR2 | 6.12 / 0.342 | **5.46 / 0.332** | 3454 / 3708 |
| HDR3 | 11.08 / 0.867 | **10.00 / 0.837** | 2920 / 3745 |
| railing f3 / f8 | **1.839** / 3.484 | 1.965 / **3.040** | 4484 / 5753 |
| palm f3 / f8 | 4.536 / 7.615 | **4.379 / 6.352** | 4797 / 5880 |

- HDR: v2 wins all six. Large f3 values = moving cars (motion is not rejected well by either).
- Railing f3 is the **one loss** (parallax: Lite's local field). It is evidence for P6 / the local field.
- Detail vs Lite: HDR1 1.22 (partly shadow grain), railing 0.94, palm 0.89. The images look alike.
- Speed: v2 is slower than Lite on the Mac at 16 frames and on HDR (+13–28 %). Must flip (phone first).

## Per-category truth gate (18 synthetic 3D scenes, `align_bench/scenes.py` seed 902, ~/RawLens-prior/v2cat/s902)
Protocol = the Lite rejection work's `orc.py`: 2×, crop 512 at 64, one 512 tile, PSNR vs GT (whole / moving
pixels). Script `catscore.py`. **This changes the picture:** the real hold-out only scores against a noisy
held-out frame, so it sees alignment / rejection but not denoising or colour truth.

| | Lite | v2 p12r | p12r + lowlock 16 (no retrain) |
|---|---:|---:|---:|
| mean of 18 | **43.36** | 40.72 | 41.08 |
| weak | **47.23** | 37.19 | 41.75 |
| night | **42.92** | 36.38 | 36.46 |
| repeat | **33.58** | 28.52 | 28.45 |
| parallax | **49.24** | 45.79 | 45.92 |
| blur | **44.98** | 40.78 | 41.56 |
| person / vehicle moving px | 47.1 / 46.2 | 39.8 / 39.9 | – |
| hdr / hdr_motion | 19.61 / 30.94 | 19.62 / 30.99 | – |

Diagnosis (weak, planar, night):
1. **The prior adds a low-frequency colour cast** on colours unlike the training data: weak green +1.5 %,
   low-frequency error 0.00246 vs 0.00021 without the prior. Fix = `lowlock B`: the prior's change minus the
   bilinear of its B × B block means (`v2_nlow.comp` + `v2_pull`, Python `low_pass`; parity PASS), plus wide /
   neutral WB in training (`--wide-wb`).
2. **v2 barely denoises:** with the lock, weak = no-prior (41.75 / 41.93), and high-frequency error is 2× Lite's
   on weak and night. Lite's 2× UNet (lkr_unet.bin 138 KB) is the same size as the v2 prior (137 KB), so
   capacity is not the issue. Training is: batch 1, 3000-step fine-tunes, noise a ≥ 1.6e-4 (scenes go to 2e-5),
   only 2 P steps.
   - LKRV2_POSTDCT diagnostic: Lite's DCT is off at 2× anyway (the UNet is Lite's denoiser), so it is no shortcut.

Run `s2_dn1`: schedule ZZMP|ZZMP|ZZP (3 P), batch 4 (grad accumulation), noise a from 1e-5, local-motion layers
0.4 (objects / wind / parallax, soft irregular masks, exact reference composite), wide WB 0.3, points 0.15,
HDR 0.3, lowlock 16; fine-tune from p12r, 3000 steps. Then the category and real gates.

## P3b learned rejection, code (training after s2_dn1)
- `lite_model.RejNet` (889 params at C = 8): conv3×3 4→8, dilated conv3×3 8→8, 1×1 → logit correction of the
  Cauchy weight, zero-init (= today's solver exactly, checked 6e-8). Features (detached): log1p(r²/var), its
  mean over frames (aliasing shows in all frames, motion in some), log1p(texture/var) (same-colour steps of the
  prediction, CFA period), clipped. The reference frame keeps the Cauchy weight. End-to-end gradient through
  the Z steps and coverage. The GN motion step now uses W.detach() (sqrt(W) had an inf gradient at W = 0;
  the weights are constants there, as on the GPU).
- Synthesis for it: `--local P` layers (object / wind / parallax, soft masks, exact reference composite, GT =
  reference view, verified 6e-7) and the eval set `loc_*`; `--points`.
- GPU: `v2_rejf` (features), `v2_reja` (conv a), `v2_rejb` (conv b + c, factor on Wt and the HDR Wg), model line
  `rej C offset` (fp32 after the prior). **Parity 16/16 PASS** with random non-zero weights: s1/s2 × Bayer,
  Quad, 4×4, HDR bracket, no-prior x ≤ 1.2e-5, prior ≤ 6.4e-4, motion ≤ 1.6e-4 px.

## Paper benchmark (owner 2026-12-15: "with noise / SNR we should match the 2022 paper or better")
Rechecked at source today (arXiv 2207.14671v1 HTML; Bhat deep-burst-sr + NTIRE21_BURSTSR READMEs and generator):
- **Table 1** (SR only, ×4): SyntheticBurst validation (Bhat 2021a): 2022 **42.42 dB** (3M params), 2021 41.45,
  DBSR 40.76, Luo 43.35. **Table 2** (HDR only, μ-law PSNR, 266 own Zurich bursts, not public): K = 11
  37.83, K = 3 33.75. **Table 4** (prior size, ×4 HDR + SR): 30k 30.71 / 300k 32.56 / 3M 34.18, so the headline
  is a 3M model. Our prior is 34k (= Lite). The paper reports no per-noise-level results.
- SyntheticBurst val: 300 bursts × 14 RAW (packed RGGB 48×48×4), GT linear sensor RGB 384² (×4), /2^14.
  Generator: frame 0 shifted 1.5 HR px, frames warpAffine bilinear (±24 HR px, ±1°), **uint8-quantised**, then
  cv2.resize INTER_LINEAR ¼ = **point samples at HR px 4i** (measured: best shift −1.5 px both axes), RGGB
  mosaic on the LR RGB, Brooks noise (shot log-U[1e-4, 0.012], read = exp(2.18 ln shot + 1.20 + N(0, 0.26))),
  clamp. Score: linear PSNR, clamp [0, 1], 14-bit quantise, 40 px border ignored.
- Licence: Bhat code CC BY-NC-SA 4.0 (academic) → own scorer `~/RawLens-prior/bench/tools/synburst_eval.py`
  written to the definition. No dataset licence stated: internal benchmark only, nothing redistributed.
  `meta_info.pkl` is read by a restricted unpickler (3 allowed globals, `synburst_meta.py`), never plain pickle.
- Baseline check: frame-0 bilinear demosaic + bilinear ×4 = 26.92 dB (300 bursts).
- Plan: paper-protocol ×4 model = point-sample forward (Python ops option, benchmark only; the product stays
  box = real sensors), Bhat-style synthesis, motion from identity with token L (the 2022 module: ±6 LR px), and
  training sources outside Zurich, so no test-split overlap is possible. Report at our size (34k) and also at a
  large size to separate algorithm from capacity. Product ×2 target: PSNR vs SNR curve, Lite vs v2, every bin.

## Owner decisions (plan §0.9) and the flat-noise gate
Prior stays mobile size (~34k). Look target = the 2022 paper, not Lite ("Lite was too noisy"). Gate: v2 flat-area
noise < Lite on every real gate burst, detail ≥ Lite, truth PSNR ≥ Lite per category.
`flatnoise.py` (flat mask from both images' mean, luma / chroma high-pass relative to the local level), p12r vs Lite:

| v2 / Lite | car | 133623 | night | HDR1 | HDR2 | HDR3 | railing | palm |
|---|---|---|---|---|---|---|---|---|
| luma | 0.69 | 0.46 | 0.43 | 1.10 | 1.08 | 1.05 | 0.50 | 0.51 |
| chroma | 1.37 | 2.33 | 2.72 | 4.09 | 4.26 | 4.29 | 1.88 | 1.85 |

v2 luma is already ~half of Lite's (Lite adds look grain). **Colour noise is v2's problem**: 1.4–5× Lite.
Lite has dedicated chroma passes (lost-frame chroma, DCT chroma k2, night low-frequency chroma); v2's prior is
trained with per-channel RGB L1, which under-weights chroma blotches. Next fix after s2_dn1: a loss in
luma / chroma space with chroma weight > 1 (+ a low-pass chroma term), then remeasure; HDR first (worst).

## s2_dn1 (denoise retrain) result: rejected
3000 unrolled steps from p12r, batch 4, schedule ZZMP|ZZMP|ZZP, lowlock 16, noise down to a = 1e-5, local 0.4.
Category mean 40.48 (p12r 40.72, p12r + lowlock 41.08, Lite 43.36). Static scenes up (night 37.56 vs 36.38,
repeat 29.36 vs 28.52, ground 49.34 vs 48.29), motion much worse (moving px: vehicle 30.7 vs 39.9, person 34.5 vs
39.8, blur 38.2 vs 46.5, multi 41.2 vs 45.8). Real hold-out: car 1.237/2.394 (p12r 1.339/2.507), 133623
1.041/1.056 (1.059/1.079), night 1.038/1.047 (1.034/1.040). Not adopted.
Diagnosis: v2's prior never got a real denoiser training. Lite's UNet: 30k stand-alone steps, batch 12, on (merged,
truth) pairs, sqrt-domain L1 + 2 HP + 2 LF chroma. v2: ≤ 3k unrolled steps at 3 s each.
Next (running): `prior_pretrain.py`: harvest the exact P-step inputs of p12r on 2000 synthetic bursts
(~/RawLens-prior/v2pp/h1), train the prior alone 30k steps (0.1 s/step, Lite's loss + chroma weight 2), from scratch,
then the same gates. Data note: training images are the 168 Zurich Canon frames (same pool Lite used); more,
permissively licensed images (Open Images, CC BY) are the next lever, and needed anyway for the ×4 benchmark
(Zurich is that benchmark's source).

## Training data + device (2026-12-15 night)
- Scene pools: Zurich Canon 168 (MS 4, half decode) + Open Images 10k (maintainer's ID list, official anonymous-S3
  downloader; ~1024 px, so MS 2 = no upscaling). Screen (`~/RawLens-prior/v2pp/scripts/oi_screen.py`):
  Immerkær noise σ on flat pixels ≤ 1.2 (8-bit), ≥ 0.1 (graphics), min side ≥ 600. Same synthesis + our noise
  for both (sRGB → linear, WB / exposure / HDR, motion + local layers, CFA, shot + read noise, ±10 % fitted noise).
  `lite_train.pool_scenes('DIR_OR_LIST[:MS[:W]],...')`, `MixedScenes` (per-burst pool pick sets `MS`).
- Device, measured on M1: unrolled solver training **CPU 2.02 s/step vs MPS 2.68** (batch 4) → default now cpu
  (earlier runs had defaulted to MPS). Stand-alone prior training **MPS 0.033 vs CPU 0.073 s/step** → MPS.
- pp2 pipeline (`run_pp2.sh`): harvest 3000 bursts (0.52 s/burst) → prior 40k steps batch 16 MPS → gates.

## Lite's in-tile fixes on v2 tiles (code, gate after the new prior)
Before: a v2 tile skipped RefFallback (2x few-frame speckle), LostFrameChroma and had no noise map (finish grain /
evening). Now the hook returns per-frame weights in Lite's convention (W var / fixscale = act × Cauchy × learned
factor, × e_k²/max e² on brackets; graph copies Wt / fwd to host buffers at the end of run()), the adapter builds
ns = sqrt(0.8 / kept fraction) (non-bracket tiles) and runs RefFallback + LostFrameChroma. `LKRV2_LITEFIX=0` = old
behaviour for A/B. Built in `tools/merge/lkr-v2/build/next` (build/host left for the running gates). 33TJ 2040×1530 crop,
p12r: 35/35 tiles by v2, on vs off mean |Δ| 2.5e-4, 54 % px changed (noise map → finish), max 0.03.
Licence: RCD's CPU twin split from lkrl_mhc.cpp (Apache-2.0) into lkrl_rcd.cpp (GPL-3.0-or-later), NOTICE updated.

## Local field step 1: Lite's front-end field into v2 (2026-12-15 night)
v2_common already had the 16 px block field (same bilinear-between-centres math as lite_common) but it was never
fed. `Graph::setField(prm.local_init)` (block search / sub-tile parallax start), `LKRV2_FIELD=0` = rigid.
Railing (parallax), p12r, hold-out noise ratio f3 / f8 (Lite 1.839 / 3.484):

| field | Lite fixes | f3 | f8 |
|---|---|---|---|
| off | off | 1.965 | 3.040 |
| on | off | 1.935 | 3.057 |
| off | on | 2.017 | 3.062 |
| on | on | 1.987 | 3.079 |

Field: f3 −1.5 %, f8 +0.6 %: the fixed front-end field helps only a little; Lite refines it in the solver (jacblk
per-block GN, finelk 8 px). Lite fixes cost hold-out (RefFallback blends toward the one-frame demosaic: the hold-out
metric reads that as lost detail; their purpose is speckle, so they are judged on the truth categories, not here).
Next: v2 per-block GN refinement of the field (token B: 5 sums per 16 px block per frame, smoothness-regularised host
solve), Python oracle + GPU parity, then railing / palm / categories.
(Bug found and fixed during this: an edit had commented out the gain buffer allocation → crash in hold-out runs.)

## Token B: v2 refines the local field (per-block Gauss-Newton), 2026-12-15 night
`lite_model.LiteV2.block_step` (oracle) + `v2_jacblk.comp` + `Graph::blockStep` (host 2×2 solves). One lumped GN step
of the 16 px block field: H_b = Σ W w_b(u_i) g gᵀ, r_b = Σ W w_b(u_i) g r (g = translation Jacobian, w_b = clamped
bilinear block weight at the sample centre), ridge 0.1 × mean block trace / 2, step ≤ 1 LR px, reference frame fixed.
No learned parameters: schedules with B run with existing weights. Model line `field R MAX`.
Parity (export_tile_case, schedule ZZMB|ZZBMP|ZZBP, p12r weights): 4/4 PASS (Bayer ×2, Quad, 4×4 K 15), no prior
x ≤ 2.2e-5, prior ≤ 5.2e-4, motion ≤ 1.2e-4 px; the field moved up to 0.35 px and changed x by up to 7.6 % (real test).
Synthetic local-layer bursts (Python, 10): +0.03 dB (layers move several px; B starts from zero there).
Real hold-out, front-end field + B (ZZMB|ZZBMP|ZZBP, ridge 0.1), Lite fixes off:

| burst | Lite | v2 p12r | + field | + field + B |
|---|---|---|---|---|
| railing f3 / f8 | 1.839 / 3.484 | 1.965 / 3.040 | 1.935 / 3.057 | 1.919 / 3.056 |
| palm f3 / f8 | 4.536 / 7.615 | 4.379 / 6.352 | – | 4.259 / 6.313 |
| car f3 / f6 | 1.43 / 2.81 | 1.339 / 2.507 | – | 1.253 / 2.486 |
| 133623 f3 / f6 | 1.15 / 1.18 | 1.059 / 1.079 | – | 1.052 / 1.075 |
| night f3 / f6 | 1.07 / 1.07 | 1.034 / 1.040 | – | 1.034 / 1.039 |

Ridge 0.02 = same; 2 or 3 B per iteration: railing f3 1.913 / 1.910 (diminishing); B only in later iterations worse.
Adopted for the next models: B once per iteration. Railing f3 still 4 % behind Lite: re-test with the pp2 prior;
remaining candidates = Lite's 8 px fine field (finelk) and occlusion handling in RejNet.

## s2_pp2: stand-alone prior pretraining on Zurich + OI10k (6970 clean OI images), 2026-12-16 — REJECTED
3000 harvested bursts (p12r frozen), 40k steps MPS, val loss 0.537 -> 0.377 (rel-PSNR 13.06 -> 13.52).
Truth categories mean 41.65 (p12r 40.72, p12r+lowlock 41.08, Lite 43.36): weak 37.2 -> 43.3, blur 40.8 -> 44.6,
repeat 28.5 -> 30.3, planar 50.01 (beats Lite 49.87). Still far behind: night 36.5 (Lite 42.9), parallax 46.6 (49.2),
moving vehicle / person / night_motion unchanged (the motion side, not the prior).
Real bursts regress vs p12r: hold-out car 1.374 / 2.552 (p12r 1.339 / 2.507), 133623 1.104 / 1.107 (1.059 / 1.079),
night 1.061 / 1.070 (1.034 / 1.040), railing 2.218 / 3.280 (1.965 / 3.040), palm 4.927 / 6.834 (4.379 / 6.352).
Flat noise v2/Lite luma 1.03-2.95, chroma 1.7-7.9 (p12r luma 0.43-1.10, chroma 1.4-4.3): pp2 denoises much less on
real tiles. Scaling its noise input (gamma x2/x4/x8 on car): chroma 1.61/1.17/1.11 but hold-out 1.396/1.511/2.056,
so it is not a noise-level scale error: the pretrained prior trades detail for noise worse on real data.
Car with build/next (front-end field + Lite fixes): pp2 1.296 / 2.527, chroma 1.44 (fixes off 1.76); + B 1.294.
Reading: synthetic gains do not transfer; the gap is the synthetic-vs-real domain (noise / pipeline statistics),
and the unrolled end-to-end p12r is still the best real model. Next: measure real-vs-harvest prior input
statistics (sig, cov, residual spectra) per burst before any more prior training.

## Real vs synthetic bursts (step 1), 2026-12-16
Tool: `LKRV2_DUMP_DIR=DIR lkrv2_full_run ... --holdout k` writes every v2 tile's exact graph inputs (y, p0, field,
z0 after seedAvg, m, a, b, level, exposures), its output and the held-out frame (raw, affine, local field);
`python/lkr/v2/real_tiles.py stats` measures noise vs level from the held-out residual on flat areas (an upper
bound: it includes the merge's own error), lag-2 residual correlation and high-passed row / column banding.
`LKRL_NOISE_AB=a,b` (diagnostic) forces the front end's noise model. Tiles must be multiples of 16 (`--tile 320`).

| burst | dark var / Lite model | measured a | lag-2 corr h / v | row / col banding (white 1) |
|---|---|---|---|---|
| night 194618 | 0.9-1.0 | 1.33e-3 | 0.01 / 0.01 | 1.4 / 1.2 |
| 133623 | 0.35-0.5 | 2.1e-4 | 0.05 / 0.05 | 1.7 / 2.0 |
| car 184641 | 0.13-0.2 | 2.0e-5 | 0.10 / 0.04 | 1.6 / 1.9 |
| railing | 0.4-0.55 | 1.8e-5 | 0.10 / 0.14 | 5.2 / 6.3 (parallax error mixed in) |
| palm | 0.3-0.4 | 2.9e-5 | 0.08 / 0.06 | 2.2 / 2.3 |

- Lite's flat-block noise fit (NoiseAB on the crop) overestimates dark noise 2-8x on every daylight burst; car on
  the 2040x1530 gate crop fits a = 0 (on 1024 / 512 crops a = 2.5e-4 / 4.8e-4: crop-dependent).
- Daylight a (2-3e-5) is ~8x below the synthetic training range (a in [1.6e-4, 1.3e-2], --noise-lo -3.8).
- Daylight residuals are spatially correlated (lag 2 +0.05..0.14) with row / column structure; night is white.
- Car with the measured model (LKRL_NOISE_AB=2.02e-5,9.13e-7), p12r: hold-out rms / fixed noise 1.865 -> 2.038,
  flat chroma vs Lite 1.18 -> 1.70: the overestimated model was making v2 denoise harder. The gap is the noise
  SHAPE the prior never saw (correlated, very low level), not just the level.
Next for synthesis: noise-lo down to -5, a correlated / banded noise component at the measured strength, and a
better front-end noise estimate (temporal, from the aligned frames) once training reads it.

## Real-burst self-supervised fine-tuning (step 2), 2026-12-16
`real_tiles.py train`: Noise2Noise on the held-out frame (loss |y_hold - D B W x|^2 / burst noise, clamped at 16,
8 px border off), the held-out frame's affine refined on x.detach() (3 GN steps) so a misaligned target does not
reward blur; x = the full unrolled LiteV2 (all params) on random 128 px 16-aligned crops of dumped tiles.
Data: 15 bursts dumped (HDR+ subset 9, own 6; 8 frames, 1280x960 crop, tile 320, one random held-out frame);
train 11 (220 tiles), val 0009 + 153213 (40 tiles); excluded 095223 / 125318 (hold-out residual 38 / 81: motion).
Tests stay out: car, night, 133623, railing, palm, HDR1-3, 33TJ, Samsung. Trial 40 steps: val 1.845 -> 1.821.
Result s2_ss1 (1500 steps batch 4, best val 1.207 -> 1.176 at step 700), same binary as p12r:
- Hold-out better on every real burst: car 1.339/2.507 -> 1.289/2.458, 133623 1.059/1.079 -> 1.001/1.015,
  railing 1.965/3.040 -> 1.905/2.971, palm 4.379/6.352 -> 4.227/6.159, HDR1-3 slightly, night equal.
- Synthetic categories 40.72 -> 41.01 (blur +2.8, weak +0.8, planar / shake / rolling +0.2-0.3, no category worse > 0.05).
- REJECTED on the look gate: flat noise v2/Lite luma 0.43-1.10 -> 0.84-5.2, chroma 1.4-4.3 -> 2.1-11.5.
Reading: Noise2Noise on a held-out frame is MSE to the clean signal, and so is the hold-out score: both reward
detail and barely punish leftover noise (output noise 0.3 sigma adds ~0.09 to r^2). The 2022 look (§0.9) is
cleaner than MSE-optimal, so real self-supervision needs an explicit noise term, and the hold-out gate must be
read together with the flat-noise gate, never alone. Next: N2N + flat-area noise penalty (chroma weighted),
anchored with the synthetic loss, lambda chosen so chroma <= Lite and hold-out >= p12r.

## Noise penalty sweep + gate build fix, 2026-12-16
- `real_tiles.py train --pen-l --pen-c`: flat-area high-pass energy of the output (sigma 1.5, flat = lowest 40 %
  smoothed-luma gradient) over the burst noise variance; best checkpoint on hold-out + penalty.
- ss2a (1 / 4): val flat luma 0.75 -> 0.22, chroma 1.04 -> 0.21 but hold-out 1.207 -> 1.327; gates: car hold-out
  2.90, palm 12.3, categories 38.84: REJECTED (detail destroyed). ss2c (0.25 / 1) val hold-out 1.26: still too strong.
- Lite's hybrid chroma (mode 5: luma from the fit, chroma from the all-frame average) on v2 tiles, from v2's seedAvg
  average: chroma WORSE on all three bursts (133623 0.86 -> 1.46, night 0.95 -> 1.98) and hold-out worse: removed.
- Gate build: gate_mac / gate_new / catscore ran tools/merge/lkr-v2/build/host (no front-end field, no Lite fixes on v2
  tiles). On build/next p12r is already at Lite's noise: flat luma 0.44-0.72, chroma 0.86 (133623), 0.95 (night),
  1.18 (car) vs 2.3-2.7 on build/host. All gate scripts now use build/next; p12r / ss1 re-gated there.
Current-build gates (build/next), hold-out ho3 car / 133623 / railing / palm, flat luma / chroma vs Lite (car, 133623, night, railing, palm), categories:

| model | car | 133623 | railing | palm | luma | chroma | cat |
|---|---|---|---|---|---|---|---|
| p12r | 1.253 | 1.058 | 1.987 | 4.369 | 0.44-0.72 | 0.86-1.18 | 41.26 |
| ss1 | 1.209 | 1.001 | 1.926 | 4.214 | 0.89-2.62 | 1.87-5.28 | 41.60 |
| ss2e (0.05/0.25) | 1.327 | 1.142 | 2.092 | 4.908 | 0.63-1.08 | 1.04-2.16 | 41.62 |
| ss2f (0.1/0.5) | 1.423 | 1.226 | 2.233 | 5.359 | 0.61-0.86 | 0.98-1.55 | 41.47 |
| ss2c (0.25/1) | 1.649 | 1.408 | 2.570 | 6.476 | 0.60-0.78 | 0.93-1.27 | 41.00 |
| mix 25 % ss1 | 1.225 | 1.031 | – | – | 0.56-0.80 | 1.16-1.30 | – |
| mix 50 % ss1 | 1.211 | 1.014 | – | – | 0.74-0.91 | 1.48-1.78 | – |

The flat-area penalty is dominated by p12r (worse hold-out AND no cleaner): rejected. Weight blends sit between
p12r and ss1. HDR1-3 stay at chroma ~4x Lite on every model (bracketed tiles skip the noise-map fix): open.
Next ss3: luma-only Noise2Noise (2x2 quad sums of the held-out frame) + chroma distillation to frozen p12r.
ss3 (luma-only N2N on quad sums + chroma distillation x4 to frozen p12r, 1000 steps, best at 300): 133623 1.058 ->
1.032, car 1.253 / 2.474 -> 1.259 / 2.454, railing 1.987 -> 2.004, palm 4.369 -> 4.423; categories 41.26 -> 41.41
(blur +2.4, weak -1.1); flat noise up (railing / palm chroma 1.09 -> 1.59, luma 0.52 -> 0.79). Not a clean win:
REJECTED. Summary of real-burst fine-tuning (ss1, ss2a-f, blends, ss3): no variant beats p12r on detail AND noise
with 11 real bursts; p12r stays the v2 model. Kept: the real-tile dump + real_tiles.py (stats / score / train) as
the measurement tool and for a later, larger real set. Remaining gaps: categories 41.26 vs Lite 43.36 (night_902
36.5 vs 42.9, weak 37.4 vs 47.2, repeat 30.9 vs 33.6, parallax 47.6 vs 49.2), HDR chroma ~4x, railing 1.987 vs 1.839.

## HDR colour noise (item 1), 2026-12-16
Diagnosis on HDR1 (8 frames: 5 x 0 EV, 0.12, 0.07, 2.82): measured exposure ratios match the metadata (long
1.001, shorts 0.994 / 0.952); per-frame temporal residual vs the merge is the same for all frames (no per-frame
noise-model error); in Python on the dumped tiles the bracket frames do NOT add colour noise to the v2 solve
(final flat chroma 0.151 without, 0.146 with). Cause: the adapter built no noise map for bracketed v2 tiles, so
FinishLook / LostFrameChroma got nothing (Lite builds one for its own HDR tiles). Fix (lkrl_adapter.cpp): the
Lite solve's hdr branch on v2 tiles, inf = mean over unclipped samples of wt_k x max e^2, ns = clamp(sqrt(0.8 / inf),
0.3, 2 sqrt K). p12r, flat v2/Lite chroma 4.12 / 4.26 / 4.32 -> 2.38 / 2.39 / 2.39 (HDR1 / 2 / 3), luma 1.11 -> 1.15,
hold-out ho3 / ho5 unchanged (5.03 -> 5.08, 0.342 -> 0.344). Normal bursts unaffected (bracketed tiles only).
Left: HDR chroma 2.4x and luma 1.15x vs Lite (normal bursts: 0.86-1.18 / 0.44-0.72), i.e. v2 under-denoises
bracketed tiles; next look at the prior's noise input on HDR tiles (gains in the P-step noise map) and at real
brackets in training (HDR_P 0.3 is synthetic only).
HDR follow-up: the prior's coverage input includes gain^2 (ops_v2.coverage), so v2 is told about the long frame;
on HDR v2's hold-out beats Lite on all three sets (HDR1 5.08 / 0.344 vs Lite 6.23 / 0.357, HDR2 5.54 / 0.333 vs
6.12 / 0.342, HDR3 10.12 / 0.849 vs 11.08 / 0.867). The 2.4x flat chroma is Lite smoothing colour harder in HDR
mode (a look / strength choice), not lost information.

## Category gaps (item 2), 2026-12-16
Error decomposition vs truth (catscore protocol, p12r on build/next):
- weak_902 37.4 (Lite 47.2): 61 % of v2's error is a global green gain 1.019 (R 0.996, B 1.000). Without the prior
  v2's gains are exact and PSNR 43.35. The scene's noise a = 2.05e-5 (true) is below the training range (a >= 1.6e-4):
  the prior shifts colour out of range. Real daylight bursts (a ~2e-5) show only <= 0.3 % shift (car, railing, 133623).
- night_902 36.5 (Lite 42.9): same error bands as Lite, but v2 keeps 6x more non-truth HF (noise 3.2 vs Lite 0.5,
  no prior 5.9; truth detail kept 0.45 vs 0.48): the prior barely denoises. Scene median 0.018 of white, below the
  training levels (median 0.04-0.25); fitted noise matches the truth (1.4e-3 vs 1.2e-3).
- repeat / parallax / planar: smaller, mixed (repeat has a gain error in both Lite and v2).
Both large gaps are training-distribution gaps. lite_train.py --level-lo (new, default 0.04). Run s2_p13: init p12r,
3000 steps, lr 1e-4, batch 4, Zurich + OI10k, --noise-lo -4.9 --level-lo 0.008, other settings as p12r.

## Night gap = RCD seed outliers (fixed), 2026-12-16
CORRECTION of the night_902 entry above: the gap was not the training levels, and v2 did not lose frames (97 % of samples
kept). RCD uses colour ratios, which blow up in noisy darks near / below 0: in the flattest, darkest areas its error was
4.26 x the noise variance vs ~0.5 elsewhere. The robust seed average then rejected good frames against those outliers.
Fix: `lkrv2_seed_rcd_noise` (v2_seed.cpp, hook + training): + 4 sigma (fitted a, b at the view mean) before RCD, - after.
Flat from 1 to 16 sigma; 64 costs up to 0.3 dB on vehicle / foliage.
GPU gates: night_902 p13 36.68 -> 43.45, p12r 36.47 -> 43.36 (Lite 42.92); night_motion p13 39.94/36.9 -> 42.32/39.8
(Lite 41.97/38.42); category mean p13 41.81 -> 42.35; real hold-outs unchanged; real night flat noise L 0.42 -> 0.46,
C 0.91 -> 1.00 of Lite. Rejected on the way: plain averaging (ghosts: foliage -5, person moving -6.6 dB) and a
neighbourhood-energy weight (no night gain; person moving +1.5, vehicle -1).

## Weak texture: prior edits clean merges
p13 python solve: weak_902 38.35 with the prior, 40.98 without; planar_902 47.84 vs 49.17. Low-pass lock only +0.7 dB.
Cause candidate: loss = error / scene mean, so noisy bursts dominate. lite_train.py --loss-norm (burst loss / its own
no-prior error). Run s2_p14: init p13, 3000 steps, fixed seed, otherwise p13's settings.

## Speed pass 1 (2026-12-16): fused data passes, same image
Phone (lapis, per 2x tile, 320 LR, K 8, NPU prior): 1 worker 269.6 -> 245.0 ms, 3 workers 175.5 -> 157.4 ms. Superseded by pass 2. Build folders: `tools/merge/lkr-v2/build/speed` (Mac), `build/aspeed` (Android); the quality gates keep
using `build/next` (old code) until p14 is judged.
- 14 data projections per 2x tile -> 9 (p13 schedule `ZZM|ZZMP|ZZP`, avg seed): the weights pass also writes the next Z step's R
  (3 saved), the seed is one pass instead of three (`v2_data.comp` VAR 0 / 1 / 2); seed gathers 2 -> 1 (two right-hand sides).
- 2x: 9 unique taps per sample instead of 16 (near-identity warp; other warps take the general path); the local field cell is read
  once per LR pixel (cell borders lie on whole pixels); affine = 3 vec2 loads; gather reads R once per LR sample.
- Channel means on the GPU (`v2_mean.comp`): no host read-back of the 3 x 640 x 640 planes after the seed; D and z are no longer host-cached.
- malioc Mali-G615, s 2, longest path LS cycles: data pass 39 -> 26; jac 1860 -> 1420 (per 32 samples); jacblk 152 -> 104.
  Still 64 registers / 50 % occupancy: next lever, with the gather and the prior conv (95.6 LS, spills 56 B).
- Parity new vs old build, 15 real tiles (car / HDR+ / phone bursts, K 6-7), with and without the seed: rms <= 1.7e-4 of the mean level,
  max <= 5.2e-4 of the maximum, motion <= 2.9e-5 px. The tile's `fwd` copy for Lite's finish now comes from the last weights pass (the
  z the weights were computed at) instead of the last Z step; full-burst gate still to run.
- Mac bench (shared machine, noisy), p13, 320 LR, K 8: 129-133 -> 114-116 ms median per tile.

## Speed pass 2 (2026-12-16): quad-packed data, then the host code around v2
Whole photo on lapis (Mali-G615; car burst, 8 frames, 2x, 2040 x 1530 crop, 35 tiles, 3 workers, p13, NPU prior), alternating runs:
original 12.6 / 12.1 / 12.5 s -> **7.9 / 8.1 / 7.8 s**. Peak process memory 1047 -> 854 MiB (one run each, sampled at 10 Hz).
Lite with the same command line (tool defaults, not the app's settings): 12.4 / 12.1 / 12.0 s.

Shaders (`v2q_*`; the original `v2_*` shaders stay as the reference of `v2_adjoint_check`):
- HR planes and R / W stored as vec4 per 2 x 2 pixels (Mali: a vec4 load costs the same as a float load); affine + block field in one
  table of bilinear cells built on the host; the motion passes compute the residual themselves. Dispatches per tile, NPU prior: 224 -> 203.
- Gather: one fp32 warp per LR sample, tap weights in fp16 from the local Jacobian. Two gathers for the seed (the fused one gave nothing).
- Search window of the gather from the local stretch of the field, capped at 2.5 HR px. Uncapped, one tile with a torn field took 5.8 s.
- Per tile, before the cap: 266.8 -> 216.1 ms (1 worker), 3 workers 173.5 -> 139.9 ms.

Host (found by timing the stages of a whole photo; worker time summed over 35 tiles):
- `LostFrameChroma` (shared with Lite): 8.6 -> 1.3 s. Streams rows instead of ~25 planes of doubles. Bit-identical (8 sizes, Mac and phone).
- NPU model compiled once in the background at install and shared (`Npu::share`): setup 5.1 -> 0.25 s. It was compiled per worker, under a lock.
- Both host fixes together: output file byte-identical to the build before them.
- Stage timers: printed by the v2 hook at exit; `LKRL_STAGE_MS=1` for the Lite side.

Same image? Not byte-identical to the original code (positions round differently):
- 15 real tiles: the 7 where the original search missed nothing differ by rms <= 1.8e-4 of the mean. On the other 8 both versions were
  compared with the original run with a wide search: new is closer on 4, about equal on 3 (0006_095223 2.7 % vs 2.8 %, 0030 1.3 % both,
  1010_115802), worse on IMG_20260917 (0.85 % vs 0.53 %).
- Whole car photo (with the window cap; the host fixes after it changed no byte): 65 dB against the original, means equal.
- Python cases: 19 of 20 pass. case_s2_b4 without the prior is just over its limit (3.7e-4 vs 2e-4; motion 2.0e-3 px). Cause: a sample
  within ~6e-6 px of a pixel border, where the gradient jumps. The original code gives the same numbers (3.67e-4, 2.3e-3 px) when its start
  motion is nudged by 6e-6 px.
- NOT done: hold-out / category gates on the new build (after p14); 1x on the phone; Adreno; HDR and Quad bursts on the phone.

Quality lead: 3 of 15 tiles have local fields that jump 60-90 HR px between neighbouring 16 px blocks (up to 269 folds in one tile). The
data step is not exact there in any version. Check the block search's outliers when working on motion.

Next for speed: graph 10.5 s, finish ~2.3 s, seed GPU 1.9 s, start image on the CPU 1.0 s, RefFallback 0.8 s (worker sums); then the conv
prior without NPU (~300 ms per tile), NPU zero copy, Adreno.

Mac drivers (Vulkan SDK 1.4.370, M1): KosmicKrisp runs the tile bench in 64-65 ms against 106-109 ms on MoltenVK (both the SDK's and
Homebrew's); same image to 1.2e-4 rms. Select with VK_DRIVER_FILES=.../icd.d/libkosmickrisp_icd.json. The Khronos validation layer loads with both
and reports no errors or warnings on one real 2x tile (no NPU, no field). p14's gates stay on MoltenVK, to compare with earlier numbers.

## Motion + prior pass (2026-12-16 evening, phone, synthetic categories s902, 512 crop, one tile, p13)
Release checklist from the maintainer: plan §0.15. Scores whole / moving dB; Lite = same tool, same crop.
- Real tiles' local fields: of 27k moved 16 px blocks, ~8 % jump > 4 px from every neighbour; with the field applied a
  third still do not explain the data (chi2 > 2). Bad matches are real, but they are not what costs v2 the motion scenes:
- Truth tests (diagnostic switches LKRV2_ORACLE_Z = truth image for the weights, LKRV2_ORACLE_MOTION = truth motion per
  16 or 8 px block): truth motion alone gains little; truth weights gain most (person moving 44.3 -> 46.8). With both,
  foliage 43.6 / 44.2 and vehicle 46.3 / 45.8 still trail Lite (44.0 / 44.8, 46.5 / 46.3): the rest is the prior.
- Motion cells are now 8 px (table exact for affine + block field) and carry Lite's 8 px own-motion field (PatchSeedFine);
  LKRV2_FINE=0 = without. Person moving 44.28 -> 45.21; others +-0.05. Free on the phone.
- lowlock 8 (model line): every scene but water (-0.02) gains; mean 44.56 -> 44.78. Free on the phone. Use it from now on.
- Token B (block-field GN) +0.08 dB but +2 s per photo (host round trips): off until its 2 x 2 solves move to the GPU.
- Prior strength: alpha x0.5 gains static scenes (weak +3.3, planar +1.4, parallax +0.75) and loses motion; per-pixel
  pull by merged-frame coverage (LKRV2_ACOV, research) only +0.1 dB and hurts night: not adopted.
- **Weak texture (40.5 vs Lite 47.2): the solve and the prior sharpen noise.** Texture std 2e-4; leftover fine noise
  1.68e-3 with the prior, 1.18e-3 without, Lite 0.70e-3. Lite's DCT on top: 42.0. Needs the prior retrain (noise penalty,
  p14), checked on weak first.
- Detail (high-pass gain vs truth, 9 scenes): v2 0.689-0.690, Lite 0.677: v2 already resolves more real detail.
- Paper burst for the visual comparison: IMG_20210228_133623 (Pixel 4a, INRIA "friant", 20 frames) is the burst in Jamy-L's
  release from Lecouat'22; our ~/Downloads/hdrplus_subset copy is byte-identical (frame 01 md5).

## Phones without an NPU (2026-12-16)
The same LiteRT prior model on the GPU (OpenCL / GL accelerator) instead of the Vulkan conv. Order in the hook: NPU, then
LiteRT GPU, then Vulkan conv (LKRV2_ACC=npu|gpu forces one). lapis, p13's prior exported with export_tflite_v2.py:
- Per 2x tile, 3 workers: NPU 146 ms, LiteRT GPU 163 ms, Vulkan conv 526 ms.
- Whole car photo (8 frames, 2x, 35 tiles): NPU 7.9-8.3 s, LiteRT GPU 8.7-9.2 s, Vulkan conv 22.2-22.8 s.
- Image vs the fp32 Vulkan conv: NPU 97 dB, LiteRT GPU 79 dB (fp16), max difference 0.2 % of white.
- Note: /data/local/tmp/lkrv2/int/p2000.tflite (used for the earlier photo timings) is NOT p13's prior; timing only.
Adreno: not measured. No Adreno phone here; the Adreno offline compiler needs the Colima VM (after p14's training).

## Paper burst + ghosting (2026-12-16 night)
- Both papers show IMG_20210228_133623: Lecouat'22 Fig. 7 row 1 (perforated balcony panel, x4, K=20) and Lecouat'21 Fig. A2
  rows 2-3. Side by side (~/RawLens-prior/paperfig/cmp_panel.png): our Lite and v2 at x2 show no moire on the panel, like the
  papers' x4; detail looks comparable at matched size.
- **Tile shape bug fixed:** Lite's automatic tiles (AutoTileSize) gave 332 px on a 1536 x 1280 crop (and 314 on a 4000 x 3000
  sensor at 2x); v2 needs multiples of 16, so it declined every tile and Lite solved the photo silently. The hook now sets the
  tiler to 320 px at its scale (lkrl::SetTileSolverShape, LKRV2_TILE), which is also the NPU prior's size. lapis car: 35 tiles,
  all v2 + NPU, as before.
- **Ghost found on the real burst:** v2 averaged the moving cyclist into a faded head + trail; Lite (learned weights
  + rescue; checked 2026-12-16: the host tool loads lkr_wnet.bin by default, so every Lite baseline here has them) keeps him. Cause: v2 measures each frame against the current merge, which already holds
  the averaged mover, so the per-sample Cauchy weight stays ~0.2 for 19 frames. Tried:
  - weights against the reference-only image (2022 Eq. 12 style, LKRV2_REFW=1): ghost gone, but the reference's moire comes
    back on the panel (low-pass false colour 6.7 -> 8.4 %, detail -25 %). Rejected.
  - robust_k 2 -> 0.7: no help.
  - **local-mean rejection (v2q_rbox.comp, now default):** Cauchy factor on the 5 x 5 mean residual of each frame against
    its noise, plus 0.2 x the patch's contrast (Wronski 2019 robustness idea). Ghost gone, panel colour unchanged, panel
    detail -2 %. Mac s902 (18 scenes): mean 42.45 -> 42.52, person moving 45.3 -> 45.9, night_motion 40.1 -> 40.5,
    repeat 31.81 -> 32.34; worst blur -0.04, ground -0.02. lapis car 8.0 -> 8.2 s.
- Still behind Lite on the Mac s902 set: mean 42.52 vs 43.36, detail slope 0.632 vs 0.655, weak 40.4 vs 47.2 (prior, p14).

## Lite's solver fixes on v2 + rejection v2 (2026-12-16 late)
- Lite's finish (Solver::solveEnd) already runs on v2 tiles: notch, grain, noise equalisation, highlight desat + recovery,
  shadow boost / chroma (lkrl_finish.cpp). LostFrameChroma also runs on v2 tiles (adapter: `unet_on || v2`); RefFallback
  uses v2's weights. The hook header line "skips lost-frame chroma" was stale.
- **Paper mode wired:** SolveParams::paper_parity (set by MergeFull's --paper block) makes the hook drop robust / local-mean
  weights, censoring and lowlock; the local field is already off there (local_block 0). lapis car --paper: 35 v2 tiles,
  26 % of pixels differ from v2 lite mode, 40 dB from Lite's paper mode.
- **False rejection on static aliasing found:** on the 133623 panel, v2 without any rejection resolves the holes far better
  (detail 0.0398 vs 0.0295 with rejection; Lite 0.0324). The cause is the per-sample Cauchy (alone 0.0302); the local-mean
  test alone keeps 0.0394 but lets the cyclist ghost back (ghost score vs Lite 3.36 % vs 1.97 %).
- **Fix (default):** the per-sample Cauchy moved into v2q_rbox with the same contrast tolerance,
  t_s = r / (2 sqrt(var) + 0.3 sd), and the local-mean tolerance 0.2 -> 0.1 sd. Panel detail 0.0354 (+20 %, Lite +9 %),
  ghost 1.98 % (= before). Mac s902 18 scenes: mean 42.52 -> 42.64; detail slope 0.632 -> 0.674 (Lite 0.655, now above);
  blur 45.18 and fence 45.22 now beat Lite; vehicle 45.57 -> 46.18 (Lite 46.45); foliage +0.26; planar -0.12, parallax -0.09.
  LKRV2_RS_K=0 = the old per-sample test. This is Lite's rejection rescue's job done in the weights (no rescue pass).
- Still open vs Lite: weak (prior, p14), planar / parallax / ground ~0.1-1 dB, person moving 46.0 vs 47.1, foliage 43.1 vs 44.1,
  a faint head trail on the cyclist (ghost score 2 % vs Lite). Next: P3b learned rejection, temporal guide.
- Phone note: lapis showed a black screen during 20-frame 640 crop runs (98 MB free, 1.8 GB swap, our process 1.4 GB, load 31):
  check MemAvailable before 20-frame phone runs.

## Ghost gate, reference self-check, two-pixel grid (2026-12-16 night)
CORRECTION: the sections above that call the cyclist ghost gone / "ghost 2 %" used a score against Lite that was too weak. The gate
now is `~/RawLens-prior/v2pp/scripts/ghost.py` (A z vs the reference raw frame on 11 real bursts; ghost = % of moving blocks over
5 sigma and 3 %; blocks that fail even with every frame tied to the reference are left out). On it the old default has 24.7 %, Lite 1.1 %.
- Self-check (LKRV2_ANCHOR, v2q_gate + v2q_rbox): the merge must reproduce the reference raw frame; where it fails, frames must agree
  with the reference. `2,0.1,1,2,0.2`: 4.9 %. Strict `2,0.05,0.5,1.5,0.1,3` (reference x3 there) + Lite's wnet (LKRV2_WNET): 1.6 %,
  8 of 11 bursts 0.0 %, car 0.0 (Lite 1.7); above Lite on 154921 (3.0 vs 0.4) and 133623 (13.6 vs 4.5). Detail static / moving 1.00 / 0.96
  (Lite 0.97 / 0.92). Synthetic mean 42.63 with wnet, 42.66 without (before 42.64); ground -0.7 to -0.8 and vehicle -0.3 to -0.4 dB vs the old default.
- With the prior off those two bursts score 0.2 / 0.0 %: the rest there is the prior changing values, not frames leaking in.
- Two-pixel grid in v2's output (154921 grass; gridscore.py 0.75 vs Lite 0.38): the 2x2 box camera model does not see period-2
  patterns, so the data cannot remove them and p13 only partly does. A shifted second prior pass (LKRV2_SHIFT) does NOT help: rejected.
  Test filter 1 - sin^8 per axis on the output (offline, not in the solver yet): grid 0.75 -> 0.03, every scene equal or better, mean 42.66 -> 42.99,
  weak +1.5, planar +1.1, detail slope 0.658 -> 0.651 (Lite 0.655).
- Open: saw teeth on the cyclist's outline (about one raw pixel wide; the filter does not remove them); phone timing of all of this.

## Finish passes: grid, line fixes, saw teeth (2026-12-17)

All opt-in through `LKRV2_FIN` (bits: 1 two-pixel grid, 2 dln, 4 axn, 8 le, 16 gcf, 32 few-frame edge pass, 64 edge smoothing checked
against the raw samples, `edgeNull()` in `host/v2_graph.h`). Default is still 0. Base: p13L8n + strict self-check, no wnet.

Saw-tooth score on the moving edges of 133623 (lower is better):

| Version | Score | Perforated panel |
|---|---|---|
| Lite | 37.9 | clean |
| grid filter only (`FIN=1`) | 43.2 | clean |
| reference fallback without SNR gate (r1 / r2) | 41.9 / 39.8 | r2 adds coloured speckle |
| idea 1, `FIN=65 EDGE=1000,0.3,0.6,3 NSP=4,3,0.01` (n3) | 40.7 | holes kept |
| idea 1, `EDGE=1000,0.1,0.3,6`, default NSP / `NSP=4,3,0.01` (n1 / n2) | 39.4 / 39.2 | holes start to join into stripes |
| idea 1, same with `NSP=4,1,0.1` (n4) | 37.1 | striped, rejected |

Colour steps on the cyclist's lower arm remain in every version. By eye, three spots per burst: the car burst's poles show dots again in
v2 without the finish, and are clean with `FIN=31` and `FIN=95` (n3 settings); birch twigs (133623) are smoother than Lite with both.
Not tested yet: all 11 bursts, phone timing. Synthetic scenes: see `~/RawLens-prior/ghost/mcat_fin.txt` when that run has finished.

Synthetic result (18 scenes, mean dB / detail slope): Lite 43.36 / 0.655, `FIN=1` 43.02 / 0.651, `FIN=31` 43.09 / 0.650, n3 **42.80 / 0.613**.
n3 is rejected as tested: without a frame-count limit it costs foliage 2.0 dB (43.48 -> 41.49), ground, vehicle and fence 0.7-0.8 dB
against `FIN=31`. `FIN=31` is the best so far. The version limited to few-frame areas (g4 / g10, `EDGE=4|10,0.3,0.6,3`) was started
2026-12-17: synthetic scores in `~/RawLens-prior/ghost/mcat_gated.txt`.

Result of the limited version: g4 42.97 / 0.642, g10 42.83 / 0.619; foliage 42.36 / 41.50, vehicle 45.90 / 45.30, ground 48.54 / 47.97. Both are
below `FIN=31` (43.09 / 0.650), so idea 1 is not a default in this form: the few-frame limit also fires on leaves, where the filter removes real
detail that the few merged samples cannot defend. `FIN=31` stays the best finish. Teeth scores: rerun `teeth.py ... lite f1 g4 g10` (images kept).

## Saw teeth fixed inside the merge: spread data step, p14, fine alignment (2026-12-17)

Audit of Lite and the old LK-R repo on top of paper mode: `lite-audit.md` (this folder). Base for all rows: strict self-check,
`LKRV2_FIN=31`. 18 synthetic scenes (mean dB / detail slope), Lite 43.36 / 0.655; cyclist saw teeth (133623 moving edges), Lite 37.9.

- **Spread data step** (`shaders/v2q_cd.comp`, `LKRV2_CD="r,kr,T,6"`): the z-step of each colour becomes
  (g + T <g>/<D>) / (D + T + mu), <.> = a window that follows the prior image's luma (corrections spread along an edge, not across).
  A pixel with many samples of its own keeps its step; one without takes its neighbours'. The fixed point is unchanged (every raw
  sample is still fitted); only what the samples do not pin down changes, which is exactly where the teeth live.
  - T 8 / 16 / 24 / 40: 43.45 / 43.49 / 43.52 / 43.52 dB, teeth 37.4 / 36.2 / 35.8 / 35.0, detail 0.67. Panel holes kept by eye.
  - Rejected variants: colour-difference coupling (Lite's cdupd, with a local colour ratio) 42.90 and more teeth; a hard frame-count
    limit instead of T: <= 43.14; damping the spread where samples were rejected: 43.45-43.66, more ghosts.
- **p14** (training done, 3000 steps): with the spread step 43.70 dB, weak texture **48.06** (Lite 47.23, p13 45.1).
- **Lite's fine alignment** (finelk.comp unchanged, `LKRV2_FLK=1`, `Graph::fineLk`): 43.81 dB; foliage 44.28 / 45.4 moving
  (Lite 44.05 / 44.8), person 44.16 / 47.3 (Lite 43.80 / 47.1), fence 46.39. Only ground is still behind Lite (49.11 vs 49.46).
  Continuous own-motion cells (`LKRV2_FCONT`): worse, off.
- Ghost gate, 11 bursts, p14 + spread, no wnet: mean 3.0 % (Lite 1.1); 133623 16.7, 154921 8.8, 095223 3.6, 155201 2.7, rest <= 0.3.
  Four worst bursts (095223 / 154921 / 133623 / 155201): + wnet + finelk 3.0 / 4.7 / 1.5 / 2.3; wnet + finelk without the spread
  step 1.7 / 2.4 / 3.0 / 0.1. The spread step lets a little of a mover's neighbourhood back in on two bursts: next to fix.
- Candidate default (all bursts, scenes, cyclist running): p14 + strict self-check + FIN 31 + CD 2,0.15,24,6 + FLK + wnet.
- **Candidate result** (p14 + strict self-check + FIN 31 + CD 2,0.15,24,6 + FLK + wnet), vs Lite:
  - 18 scenes 43.80 vs 43.36 dB, detail 0.653 vs 0.655; behind Lite only on ground (49.04 vs 49.46) and night_motion whole-image 0.0.
  - Cyclist saw teeth 36.0 vs 37.9.
  - Ghost gate, 11 bursts: mean 1.1 % = Lite 1.1 %, detail static / moving 1.01 / 0.97 vs 0.97 / 0.92. Better than Lite on 8 bursts
    (133623 1.5 vs 4.5, car 0.2 vs 1.7), worse on 3: 154921 4.7 vs 0.4, 095223 3.0 vs 1.6, 155201 2.3 vs 0.7. Those three are next.
  - Not timed on a phone yet (spread step: one extra gather + a 5 x 5 pass per z-step; finelk: one pass per tile).

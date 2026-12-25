# MFSRv2 M1 manifest (prepared at M0.6, 2026-12-16; becomes binding when the maintainer approves M0)

M1 = complete NumPy reference, float64, LK-R style (full drafts + `benchmark_*` harnesses + labelled generator).
Mac only. Clean room: sources are only the Wroński v1/v2 text, IPOL'23 text, plan §16, and our own notes.
No Jamy-L code, no current RawLens MFSR code.

## 1. Layout

```
tools/merge/mfsrv2/python/
  mfsrv2/                  package (one module per node group)
    coords.py   cfa.py   noise.py   align.py   kernel.py   robust.py   merge.py   pipeline.py
  gen/                     synthetic generators (M1.2)
    table1.py  honest.py
  mfsrv2.py                composed CLI (M1.8)
  benchmark_table1.py  benchmark_honest.py  benchmark_tiles.py  benchmark_align.py
  tests/                   one test file per node; run with the venv python -m pytest
  fixtures/                golden .npy (git-ignored if > 1 MB each; manifest + hashes committed)
  DEVIATIONS.md            ledger (format §4)
```

## 2. Node list (pipeline order; each node = a pure function plus a unit check before the next)

| # | Node | In → out | Unit check (must pass before the next step) | Step |
|---|---|---|---|---|
| N1 | `normalize` | raw u16, black[4], white → float [0,1] RGGB-normalised CFA + phase offset | odd-crop phase rotation round-trips; black per site | M1.1 |
| N2 | `coords` | output (x,y), s, phase → reference coarse coords (D10) and back | s=1 identity; s=2 centre alignment; 0.25 px × 4 phases | M1.1 |
| N3 | `noise_model` | (a,b) source ∈ {learned table, burst fit} → σ²(y) | burst fit recovers simulated (a,b) within 3 % on flat synthetic | M1.3 |
| N4 | `mc_lut` | σ²(y) → σ_t(µ), d_t(µ) per channel (IPOL Alg.10) | MC converges (2 seeds agree ≤1 %); clipping at 0/1 visible | M1.3 |
| N5 | `snr_schedule` | J1, σ_t → SNR (IPOL Eq.22) → {k_detail, k_denoise, Dth, Dtr, T} (Eq.24) | endpoints at SNR 6/30 equal §16 D3/D5 tables | M1.3 |
| N6 | `gat` | CFA, (a,b) → variance-stabilised CFA (IPOL Eq.11) | flat noise → unit variance ±2 % | M1.3 |
| N7 | `grey_align` | CFA → alignment grey {quad-avg, FFT ½-band, FIR ½-band, √-quad (PC study)} (D6) | each variant's frequency response matches its definition | M1.4 |
| N8 | `block_match` | grey pyramid (4 levels), T → integer tile flow (ℓ2 coarse / ℓ1 finest, 3-candidate up) | recovers integer shifts exactly on textured synthetic | M1.4 |
| N9 | `ica` | grey, tile flow → refined flow, 3 iterations finest level (D13) | EPE median ≤ 0.05 px on planar textured synthetic | M1.4 |
| N10 | `structure_tensor` | GAT grey of frame n → λ1, λ2, B (IPOL Alg.5, D1) | edge: λ1≫λ2 with B ⟂ edge; flat: λ1≈λ2≈noise | M1.5 |
| N11 | `kernel_law` | λ, B, SNR params → Ωₙ per grey pixel (D2: corrected Eq.15 default; Eq.14; paper-as-printed) | A=1 isotropic; A=2 → k1=k_detail/k_shrink, k2=k_detail·k_stretch; flat → k_denoise | M1.5 |
| N12 | `guide` | CFA → half-res RGB guide (R, mean G, B) (IPOL Alg.7) | exact on constant colour patches | M1.6 |
| N13 | `local_stats` | guide → 3×3 µ, σ per channel (Alg.8) | matches brute force | M1.6 |
| N14 | `robustness` | guides ref/frame n, flow, σ_t/d_t → rₙ ∈ [0,1] full raw res (D4, D7, D11): noise correction, ×2 up + Dodgson 3×3 warp, motion prior M → s ∈ {2,12}, clamp, 5×5 min | static noise-only pair → r≈1; moved object → r≈0; §6.2 corruption curve monotone | M1.6 |
| N15 | `accumulate` | frame n CFA, flow, Ωₙ, rₙ, s → num/den per channel (Alg.4) | loop version == vectorised version (≤1e-12) | M1.7 |
| N16 | `accumulate_reference` | reference, Rc=Σrₙ → merged-last with Ω×C on 5×5 where Rc<Rmax (Alg.11, D8) | Rc ≥ Rmax: plain add; Rc=0: equals single-frame kernel regression | M1.7 |
| N17 | `divide` | num/den → linear RGB (den floor stated) | constant input → constant output | M1.7 |
| N18 | `s3_hf_reject` (toggle, off in pure mode) | per-tile variance loss + flow variation → r override (D9, MFSRv2-choice) | off == bit-identical to without | M1.6 |

## 3. Fixtures and tolerances (M1.10 freezes them; numbers pinned here)

- Fixture inputs: 3 synthetic bursts (flat+edge chart, textured planar, local-motion) at 256×256 RAW,
  8 frames, fixed seeds; plus 2 real-burst crops (`wall_buildings_133623`, `night_building_033221`, 512² centre
  crops from `gate-set/manifest.json`).
- One `.npy` per node output per fixture, float64 from the draft. The native target is float32.

| Quantity | Native-vs-draft tolerance (FP32 parity mode) | Reason |
|---|---|---|
| flow (N8 integer) | exact | integer search |
| flow (N9 ICA) | ≤ 0.01 px abs | §11 default |
| λ, A, D, k1, k2, Ω entries | ≤ 1e-3 rel (abs 1e-6 near 0) | §11 default |
| guide, µ, σ, d | ≤ 1e-4 rel | short sums |
| rₙ | ≤ 1e-3 abs; the 5×5 min may flip ≤ 0.1 % of pixels at ties (reported) | exp + min |
| num, den | ≤ 1e-4 rel | FP32 accumulation over ≤ 30 frames |
| final RGB | ≤ 1e-4 abs on [0,1], PSNR(native, draft) ≥ 80 dB | end-to-end |
| FP16 mode (only where probed) | per-node budget recorded in the ledger before use | §9 |

Looser tolerances need a ledger entry with the reason.

**Frozen at M1.10 (2026-12-16):** `fixtures/make_fixtures.py` writes `fixtures/data/{name}_{pure|mfsrv2}.npz` (10
files, ~1 GB, git-ignored) and `fixtures/manifest.json` (committed: options, shapes, SHA-256, tolerance per array).
One `.npz` per fixture and mode instead of one `.npy` per node. Per-frame nodes are kept for frames 1, 4 and 7; flows,
gains and r means for all frames. The replay is checked bit for bit against `pipeline.merge_burst` before anything is
written (`tests/test_m1_10_fixtures.py`). Real crops: the noise model is fitted on the centre 2048² of the first 6
frames (stored as `raw_noise_area`): the 512² night crop alone has too few flat patches. Per-site black levels are
equal on both bursts (63 / 64). `--check` recomputes and compares the hashes.

## 4. Deviation-ledger format (`DEVIATIONS.md`)

One row per decision; an untagged row blocks M1 exit.

| ID | Node | Sources say (cite section/eq.) | Draft does | Toggle (CLI flag) | Tag | Evidence (benchmark + number) |
|---|---|---|---|---|---|---|

- Tags: `paper-specified`, `IPOL-corrected`, `MFSRv2-choice`, and (from M2a only) `post-IPOL`.
- Seeded from plan §16 D1–D15 + P1–P7. New rows from this study: D6 gains √-quad grey (PC study), and §5 gains
  H6/H7. The evidence column is filled at M1.9.

## 5. Synthetic generators (M1.2)

**(a) `gen/table1.py`: paper Table-1 protocol (parity only, never training).** Per §16 P1–P6:
- Kodak 24 + McMaster 18 from `gate-set/manifest.json` (hash-checked at load).
- 15 frames; dx, dy ~ N(0, 2²) per frame; reference offset 0.
- NN at native resolution (integer shifts), edge clamp. RGGB mosaic by discarding channels.
- No noise; the (α, β) floor is a CLI value.
- Seeds {1, 2, 3}. Metric: PSNR on [0,1] vs the 8-bit GT, mean of channels, border crop {0, 8, 16}; SSIM per
  channel and on Y.
- Variants reported: P3 bilinear (labelled non-protocol), P4 floor sweep.

**(b) `gen/honest.py`: aperture-integrated bursts with known truth.**
- HR content: Open Images filtered pool (datasets doc §3) or procedural charts (zone plate, Siemens star, slanted
  edge, text, random-phase noise texture).
- Flow: continuous trajectories (hand-tremor AR(1) in x, y, small roll ≤0.2°) + up to 2 local-motion objects with
  their own flow + occlusion.
- Sampling: box integration over the LR pixel aperture (fill factor 1.0, option 0.8) by supersampling ×8.
  CFA RGGB; optional OLPF blur σ 0.3 px.
- Noise: Poisson–Gaussian, (a,b) drawn from the learned RawLens model's range (ISO 50–6400 equivalents); clip
  at white; optional row noise.
- Exposure jitter ±3 %.
- Labels saved: GT linear RGB at s×, per-frame flow field, occlusion mask, (a,b).
- Scene classes are labelled for per-class reporting: flat, edge, texture, repetitive, foliage-like, motion.

## 6. §5 tile-boundary matrix (M1.9 runs it; RegularizeFlow is locked from the verdict)

Same frames/flow per cell; vary one axis at a time from the pure-mode base.

| Axis | Values | Base |
|---|---|---|
| H1 shared field | one field for merge, d, M, S.3 · per-stage recompute | shared |
| H2 flow at merge | tile-constant · bilinear · per-pixel ICA | tile-constant |
| H3 kernel field | bilinear-upsampled Ω · tile-constant Ω | bilinear |
| H4 stats window | as IPOL · window clipped at tile borders | IPOL |
| H5 alignment edges | zero-pad · edge-extend | IPOL |
| H6 tile overlap (PC study) | none · 50 % with 2×2 tile blend | none |
| H7 vector median (PC study) | off · 3×3 | off |

Metrics per cell, on honest synthetic (wall/texture/diagonal classes) + 3 real crops (wall, foliage, railing):
- seam energy = mean |∇| on tile-boundary lines ÷ interior mean |∇|, per T
- stair-step score on slanted edges = RMS deviation from the fitted edge line
- HF artefact score on the repetitive class
- PSNR / detail-SNR

Verdict rule: the base wins unless an alternative lowers seam energy ≥ 10 % with no PSNR/detail-SNR loss
> 0.05 dB. Bilinear flow ships only if it wins (owner prior).

## 7. B7 / B8 / B9 Python scopes (time-boxed inside M1.9; each a function behind a flag, off by default)

- **B7 order-1 gather** (`--gather-order 1`, 2 days): accumulate Σw, Σw·d, Σw·ddᵀ, Σw·y, Σw·d·y per output pixel
  per channel; ridge λ = κ·σ²/n_eff; order-0 fallback at cond > 1e4. Sub-toggles: (b) equivalent-filter
  sharpening, (c) one robust reweight.
  Report: detail-SNR + PSNR against order-0 on honest synthetic by class, and the moment count per pixel
  (register-budget proxy for MF).
- **B8 alignment variants** (`--align-subpixel {ica, ic-ica, so-eec, dft}`, 2 days): inverse-compositional ICA;
  Shimizu–Okutomi on the BM peak; DFT-upsampled xcorr (Guizar) as an oracle seed; plus PC's bounded squared-error
  fit (study §6).
  Report: EPE median/p95 by class, pixel-locking histogram (fractional-part KS distance from uniform), and
  iteration count.
- **B9 SURE / LOO bandwidth** (`--bandwidth {law, sure, loo}`, 2 days): per tile, choose a kernel-scale
  multiplier m ∈ {0.5…2} (9 log steps) minimising SURE (σ from N3) or the closed-form LOO, using host-side tile
  sums only.
  Report: the honest-synthetic detail-SNR vs flat-noise frontier against the law, and the m histogram per class
  (later KernelNet labels).

## 8. M1 exit checklist

- All N1–N18 unit checks green.
- Table-1 (all P variants) reported, ±0.3 dB on both sets, or the documented gap.
- Honest-synthetic baselines per class.
- §5 verdict + RegularizeFlow contract written.
- B7/B8/B9 results (win/lose, numbers).
- Fixtures frozen with hashes.
- `DEVIATIONS.md` has no untagged rows.
- Then the maintainer approves.

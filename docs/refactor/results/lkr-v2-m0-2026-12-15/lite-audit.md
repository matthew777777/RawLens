# Deep audit: everything Lite and the old LK-R repo do on top of paper mode, and v2's status (2026-12-17)

Read at source: `lkrl_full.cpp` (front end), `lkrl_adapter.cpp` (tile flow), `lkrl_solver.cpp` (every dispatch), `lkrl_finish.cpp`,
every `shaders/*.comp` header; old repo `~/LK-Reloaded-Super-Resolution`: `lkr_full.cpp`, `lkr_solver.cpp`, `weight*.comp`,
`lkr_colour_guard.h`, `docs/METHOD.md`.

How a v2 tile runs: Lite's front end, then the v2 hook replaces **only** `LiteSolver::solve`; afterwards the adapter still runs the
noise map, RefFallback, the solve colour check, LostFrameChroma, the GPU finish and the deringing. So everything inside Lite's solver
is missing on v2 tiles unless v2 has its own version. That is where every gap so far came from.

Status: **have** = runs on v2 tiles unchanged; **own** = v2 has its own version (tested); **ported** = Lite code brought into v2
(opt-in switch); **missing** = not yet; **no** = not worth porting (reason given).

## Front end (lkrl_full.cpp) — all **have**
Sharpest reference, full-sensor coarse LK + phase multi-peak search, per-frame exposure gain, tile LK, quadrant (sub-tile) LK,
patch seed (8 px own motion), green balance map, own noise fit, highlight ratios, bracket ratio measurement, auto look / lambda.

## Tile flow after the solve (lkrl_adapter.cpp, solveEnd) — all **have**
Noise map (sqrt(0.8 / kept)), RefFallback, solve colour check, LostFrameChroma, GPU finish (notch, grain, equalise, highlight desat +
recovery), normal + HDR deringing.

## Inside Lite's solver — the list that matters

| Lite part | What it is for | v2 |
|---|---|---|
| RCD start image | start | own: multi-frame average filled by RCD |
| `werr` + `wavg`: per-sample e with edge tolerance (tau x gradient), 3x3 mean, one decision per Bayer area | rejection | own: `v2q_rbox` local-mean + per-sample test with contrast tolerance |
| `wminh/wminv`: min filter radius 3 of the weights (Wronski) | a rejected sample rejects its neighbours | **ported today** (`v2q_wmin.comp`, `LKRV2_SPREAD=3`): ghost error 6.2 -> 5.7 % (095223), 7.2 -> 6.6 % (154921), detail up |
| `wguide` + `gstats`: reference-only sqrt-RGB guide, 3x3 quads | static aliasing kept, movers out | own: reference self-check (`v2q_gate`, `LKRV2_ANCHOR`) |
| `weight_th/t`: temporal test vs the reference-only image, **mean AND energy** over 5x5, model-error tolerance (min Laplacian energy of frame and prediction) | moved fine structure (opposite-sign residuals cancel in a mean) | **missing**: v2 tests the mean only. Likely the rest of 154921 (moving grass) |
| `weight_tv/td`: 9 x 15 window in deep shadow | dark movers differ from dark background by ~the noise | **missing**. Likely the rest of 095223 (dark foliage) |
| `rescue_e/apply`: probe with a no-rejection 1x merge, restore static aliasing | false rejection | own: contrast tolerance in the weights (panel detail +20 %) |
| learned wnet + `wnet_floor` | learned rejection | have (`LKRV2_WNET`, floor ported) |
| `finelk`: 8 px sub-pixel fit vs the start | trees, background behind leaves | **ported today** (`LKRV2_FLK=1`): foliage 43.48 -> 44.28 dB |
| `perpix`, `local_search`, cubic warp, `edgeshift` | experiments, off in Lite | no |
| `jac/jacblk/solveblk`: affine + block GN | motion refinement | own: tokens M, B |
| `cdupd`: colour-difference data step at 2x | 2x zipper | own, better: spread data step (`v2q_cd.comp`); Lite's form tested, worse |
| `cdupd` support-adaptive green step | combs where few frames | own: spread step (T term) |
| red / blue in the spread | (Lite: R, B = G + D) | **fixed today**: R/B follow green's correction (mode bit 12). Plain R/B spread raised R and B +2.3 % on moving water = magenta (155201) |
| `hyb`: fit chroma, binomial r2 at 2x, guided by the average's colour edges | chroma zipper | partly: `gcf` in the finish; to test |
| `le / dln / axn / gcf` | lines, dashes, poles, luma-guided chroma | ported (`LKRV2_FIN`), + two-pixel grid filter |
| `canc`: local colour to the reference's where most frames were lost | teal trunk | **ported today** (`LKRV2_CANC`): no effect on the three bursts, off; check on the car trunk |
| in-loop UNet / DCT, `hqs` pull, `mean_preserve` 8 | prior | own: trained prior, lowlock 8 |
| NaN safety net, HDR lower bound, highlight lift below clip | safety / HDR | **missing** in the v2 graph (HDR tiles: check with the HDR gate) |
| `nes / ne_*`, over-relaxation | 1x speed | no (v2 own schedule) |

## Old LK-R repo (desktop)
Its paper-mode switches are a subset of Lite's. Extra: `lkr_colour_guard.h` GuardPhotoChroma (keeps the first pass's broad colour,
filters only the correction) — the same job as `canc`; `weight_*` = the temporal set above (Lite has them). Nothing else missing.

## Order of work
1. Temporal mean + energy test against the reference-only image, with the model-error tolerance (154921 grass).
2. Deep-shadow wide window (095223).
3. hyb-style fit chroma blur; NaN / HDR safety in the v2 graph.

## Status after testing (later 2026-12-17; replaces the notes above where they differ)
Rejection spread, colour anchor, temporal mean + energy test, latch: ported, tested, OFF (teeth 40 -> 48 for the spread; no effect for the rest). Learned wnet: dropped.
Spread data step, half green-guided R / B, finelk, line passes, texture add-back: ON by default at 2x. Still open: deep-shadow window, hyb chroma blur, NaN / HDR safety.
Details: ../lkr-v2-m0-2026-12-17-ghost3.md.

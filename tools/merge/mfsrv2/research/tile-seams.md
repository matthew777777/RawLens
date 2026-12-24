# Tile boundaries: verdict 2026-12-16 (plan section 5)

Question: can one constant motion vector per tile, shared by merge and robustness, avoid visible tile steps?
**Yes, once directions a tile cannot measure are taken from its neighbours (D43), and both tiles at a border
make the same rejection decision (D44), and fine repeats are aligned with the camera motion as the tie-break (D45).
No flow blending needed.**

Harness `python/bench/tile_seams.py`: 10 synthetic scenes (0.3° roll in most), 4 real crops, 8 frames, 2x.
Data `data/tile_seams_2026-12-16.csv` (axes, 2 seeds), `data/tile_seams_fix_2026-12-16.csv` (fixes, 3 seeds).
Step = mean jump across tile borders / across other pixel borders; on real photos it includes scene content.

## Cause

On a straight edge the motion along the edge is unobservable (aperture problem). Tiles slide along it by different
amounts. Two effects:
1. Where neighbours disagree, the merged image steps at the border (real photos 1.12–1.52).
2. On a synthetic edge the search prefers the slide where the pixel grid repeats: every frame then samples the edge like the reference and the
   burst adds no resolution. Day, 8 frames 38.9 dB, 1 frame 38.0, exact flow 46.7. Not removed by lens
   blur up to 0.7 px, nor at dusk (`data/edge_slide_blur_2026-12-16.txt`). On real bursts edge vectors slide
   (0–90 % of edge tiles > 1 px) but are not locked to whole pixels.

## Axes (change in PSNR against tile-constant flow, mean over seeds; worst scene)

| Axis | Result | Verdict |
|---|---|---|
| H2 bilinear flow | steps mostly gone, but −0.9 dB fence, −1.5 edge, −0.6 moving object | rejected |
| H2 per-pixel refinement | −0.6 dB moving object, +0.25 edge; per-pixel cost | rejected |
| H1 separate fields (merge bilinear / robustness before ICA) | no gain, −1.8 / −0.06 dB worst | one shared field |
| H3 kernel per tile | −1.2 dB bricks, −2.5 houses | per-pixel kernel field stays |
| H4 no erosion / erosion stops at tiles / no motion prior | synthetic ~0 (object −0.2); steps on water and rock photos 1.5 → 1.7–1.8 | keep both, across tiles |
| H5 border extend / zero | −0.3 dB on text or zone plate | masked borders stay (D29) |
| H6 50 % overlap | −0.08 (text) to +0.4 dB (edge), steps mostly gone; about 4x align + merge work | rejected for cost |
| H7 3x3 vector median | fence +1.9 dB, edge −0.4; building photo: a wrong one-tile line | rejected |
| **D43 consensus** | edge +5.4 dB, fence +0.3, all others ≥ 0; building 1.31 → 0.96, hedge 1.12 → 1.05 | **adopted** |
| D43 after the median | best step score (building 0.89) but a visible one-tile line on the building | rejected by eye |
| D43 + checked neighbour candidate (fence) | fence +0.13 dB only; edge −0.3 to −1.8 dB with looser checks | rejected (F24) |
| D43 + **D44 border check** | water 1.44 → 1.33, person 1.41 → 1.24, PSNR ±0.04; by eye the water's block cuts mostly go | **adopted** |
| D43 + global affine tie-break at full resolution | fence +0.14, edge +0.95 | rejected: aliasing fools the full-res test (F25) |
| **D45 camera prior, blurred check (σ 3)** | fence **+1.75**, edge +0.33, others −0.01…+0.03; building steps 0.95 → 0.88 | **adopted** |
| D43 + blended Rc rule / S.3 / stricter rejection | ~0 / −0.4 dB fence / keeps only 33 % on water | rejected |

## RegularizeFlow contract (for M2)

1. Input: tile vectors after ICA and the D35 choice, the reference grey, its noise variance.
   D45 first: robust affine fit (precision-weighted), blurred check, model vector where it fits better (> 0.5 px apart).
2. Per tile: structure matrix of the reference grey minus the noise share (computed once per burst).
3. `align.consensus`: eps 0.05 px, smooth 0.1 px, far 4 px, 40 damped iterations over 8 neighbours, tile grid only.
4. Robustness: the 5x5 minimum and motion prior as IPOL, then D44: r near a border = blend towards min(own r,
   r with the neighbouring tile's vector), hat weight 1 at the border, 0 at the tile centre.
5. Output: one vector per tile. The same buffer goes to merge, guide difference and motion prior. No interpolation.
6. `--analytic-wronski`: D43, D44 and D45 off.

## Open

- Moving water and person: cause confirmed (F23); after D44 steps 1.33 / 1.24 remain, and more of the moving area
  is reference-only (water 53 %): noisier there, worth a check on a night burst.
- Fence period jumps: solved for the most part by D45 (+1.75 of +2.19 dB). Scenes with strong depth (parallax) are not
  affine; the blurred check keeps their own vectors, untested on a real parallax burst.
- eps and smooth are first guesses that worked, checked at 0.05/0.1 and 0.03/0.1 only.
- Phone cost not measured; D44 adds two robustness evaluations per frame.

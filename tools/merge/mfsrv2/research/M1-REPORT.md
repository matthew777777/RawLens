# MFSRv2 M1 report (2026-12-17)

The Python reference is complete: RAW burst in, linear RGB out at 1x or 2x, with a permanent paper mode (`--analytic-wronski`).
The maintainer approved the move to M2 (Vulkan) on 2026-12-17, before this report was written.

## Exit checklist

| Condition (M1 manifest section 8) | State |
|---|---|
| Unit checks of all nodes | 92 of 92 tests pass on the final code |
| Table 1 reported | done; the accepted gap remains (below) |
| Quality on honest synthetic scenes | done, plus a check on seeds never used for tuning |
| Tile-edge verdict | done: one motion vector per tile, no blending (`tile-seams.md`) |
| B7 / B8 / B9 experiments | done in reduced scope (below) |
| Fixtures frozen | 10 sets; multi-frame sums added later (F32) |
| Ledger without untagged rows | 49 method rows, all tagged |

## Quality: 108 synthetic scenes with known truth, 12 frames

Nine scene types, day / dusk / night noise, 1x and 2x, two seeds. PSNR difference, dB.

| | Seeds used while tuning (41, 42) | **Unused seeds (61, 62)** |
|---|---|---|
| ours − paper mode, mean (median) | +1.19 (+0.36) | **+1.29 (+0.39)** |
| better than paper mode | 101 of 108 | **104 of 108** |
| worst scene | −0.71 | −0.41 |
| ours − one frame, mean | +4.01 | **+4.34** |
| better than one frame | 105 of 108 | **108 of 108** |

By scene type on the unused seeds: straight edge +6.6, colour patches +1.4, photos +0.8, text +0.7, moving object +0.6,
texture +0.3, fine rings +0.3, star +0.1. **The mean is carried by the straight edge; the median, about +0.4 dB, is the
fairer summary.** The unused seeds change noise, motion and chart content, not the scene types or the two photos.

## Table 1 of the paper

Not matched; the gap was accepted on 2026-12-16 and is no longer a gate. Whole image, dB.

| | Kodak | McMaster |
|---|---|---|
| paper | 42.86 | 41.26 |
| paper mode, seeds 1 / 2 / 3 | 37.51 / 38.15 / 37.89 | 41.77 / 41.98 / 41.96 |
| our defaults, seeds 2 / 3 | 40.83 / 41.08 | 45.16 / 44.98 |
| P2: reference frame shifted too (14 images, seed 1): paper mode | 39.52 (37.98 = default protocol, same images) | 41.88 (41.65) |
| P3: bilinear shifts, not the paper's protocol (same 14): paper mode | 34.74 (37.98) | 36.71 (41.65) |
| P4: 8-bit noise floor (same 14): paper mode | 37.99 (37.98) | 41.64 (41.65) |

The spread between seeds (0.6 dB) is small against the Kodak gap of about 5 dB. No variant has Kodak above McMaster, as the
paper does. Details: `table1-parity.md`.

## Decisions taken in M1.9

- **Alignment in blank and one-directional areas (D47):** a tile leaves its prediction only for a clearly better match. Straight edge by day +8.5 dB.
- **Neighbour agreement (D43) stays.** It costs 0.2–1.4 dB on hard-edged colour patches, but without it the tile steps on the building photo return.
- **Camera-motion prior (D45):** repeated patterns such as a picket fence, +1.75 dB.
- **Sharper merge (B7) and narrower kernels (B9): off, kept as options.** They win on synthetic scenes (about +0.1 to +0.6 dB each) but on real photos add 6–31 % flat-area noise (kernel) and stronger line patterns.
- **Other fine-alignment methods (B8): no useful gain.**
- **Variance-loss rejection (paper supplement S.3): off.** It costs about 0.4 dB on the fence and does not remove tile steps.
- **Border check (D44) at night:** no visible noise cost (mean +0.03 dB, flat-area noise unchanged).

Planned but not run: the B7 sharpening and robust-reweight variants, the leave-one-out variant of B9, SSIM on Y, and reference-only
kernels (D14). None blocks M2.

## Known limits

- Colour patches: up to 0.7 dB below paper mode at 1x, with more colour fringe there. Fringe is lower than paper mode in 92 of 108 scenes.
- The noise estimate on frames full of text is far too high and costs about 1.8 dB there.
- Moving water and people: mild tile steps remain, and large parts fall back to one frame (water about half).
- Strong depth (parallax) is untested. Real photos were judged on a few crops, by eye and with the tile-step score.
- Synthetic alignment is easier than real: B7 / B9 won there and lost on real photos.

## Data

`data/honest_final_2026-12-17.csv`, `data/honest_heldout_2026-12-17.csv`, `data/table1_*`, `data/b8_subpixel_2026-12-17.txt`;
ledger `python/DEVIATIONS.md`; fixtures `python/fixtures/manifest.json`.

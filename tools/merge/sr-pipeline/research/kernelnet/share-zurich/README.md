# Zurich synthetic bursts for KernelNet / LK-R training

A shareable recipe: the synthetic-burst generator, **not** the images — same deal as the
OpenImages-10k gift (an ID list + downloader). You download the dataset yourself, then
generate labelled RAW bursts on the fly.

## Provenance & license

- Generator extracted from RawLens `python/lkr/train_2021.py:sample()` (GPL-3.0-or-later,
  keep the SPDX header) implementing the training protocol of Lecouat, Ponce & Mairal,
  *Lucas-Kanade Reloaded: End-to-End Super-Resolution from Raw Image Bursts* (ICCV 2021,
  arXiv:2104.06191): Zurich RGB crops, WB-gain division `[1.8, 1, 1.5]`, exposure scaling,
  random affine frame motion, pixel integration, RGGB mosaicing, shot/read noise
  (`shot = 10^U(-4.3,-2.65)`, `read = 10^U(-6.5,-4.5)`).
- Images: **Zurich RAW-to-RGB dataset** (Ignatov et al., CVPRW 2019) — you need
  `full_resolution/canon/*.jpg` (168 Canon frames, 6720×4480). Unlike OpenImages there is
  no public per-image bucket: the authors distribute it via a request form (unofficial
  Baidu/TeraBox mirrors are listed in the ICCV2021 RAW-to-sRGB repo). Run
  `python fetch_zurich.py` for the links; with a direct archive URL from the form/mirror,
  `python fetch_zurich.py --url <url> --out zurich_data` downloads, extracts, and locates
  the Canon folder for you. The dataset has its own terms from the authors; no images are
  included in this bundle, please don't redistribute theirs either — share this recipe instead.

## Requirements

Python 3, torch, numpy, Pillow. Nothing else (the `lkr_torch.Ops` dependency is inlined
and verified bit-equivalent at scales 1–2).

## Usage

LK-R format (as in the paper pilot):

```python
import torch
from zurich_sample import image_paths, sample

paths = image_paths('full_resolution/canon')
rng = torch.Generator().manual_seed(0)
b = sample(paths, rng, size=128, frames=8, scale=1)
b['raw']      # (8,128,128) noisy RGGB bursts
b['motion']   # (8,6) affine per frame, frame 0 = identity
b['truth']    # (3,128,128) clean linear RGB ground truth
b['shot'], b['read']
```

KernelNet format (drop-in for a `kn.merge_s`-style differentiable merge):

```python
from zurich_sample import sample_for_kernelnet

k = sample_for_kernelnet(paths, rng, sensor_size=128, scale=2)
k['cfa']    # (K,128,128) bursts        k['flow']  # (K,128,128,2) sensor px, +0.5 centres
k['vis']    # (K,128,128)               k['noise'] # (shot, read) = (a, b) for the sigma input
k['target'] # (128,128,3) sensor-res clean   k['target_hr'] # (256,256,3) 2x truth
```

Smoke test: `python zurich_sample.py full_resolution/canon --size 64 --scale 2`

## Notes / differences from our full KernelNet trainer

RawLens's `tools/merge/sr-pipeline/research/kernelnet/oi10k.py --zurich` trains the production
KernelNet on this protocol plus: random WB gains (R U(1.8,2.4), B U(1.4,1.9) as in
`lkr_synth_burst.unprocess`), lens blur σ=0.35 + 2×2 integration, per-tile alignment
error/rejection matched to the production tile-flow merge, and image-level held-out
splits. This bundle isolates the original paper sampler; add those if you train a
merge kernel that consumes tile flow.

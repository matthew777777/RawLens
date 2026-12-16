# SPDX-License-Identifier: GPL-3.0-or-later
"""Zurich synthetic-burst sampler (Lecouat et al., Lucas-Kanade Reloaded, ICCV 2021).

Standalone extraction of `sample()` from RawLens `python/lkr/train_2021.py`, with the
`lkr_torch.Ops` forward operator inlined, so it runs with only torch/numpy/Pillow.

Protocol (paper): random Zurich RGB crop -> sRGB-linearise -> divide WB gains
[1.8, 1, 1.5] -> exposure x U(0.25, 0.95) -> K frames under random affine motion
(shift U(+-1.25) px, rotation U(+-0.008) rad; frame 0 = identity) -> bilinear warp,
pixel integration (avg-pool by SR scale), RGGB mosaicing -> Poisson-Gaussian noise
var = shot*y + read, shot = 10^U(-4.3, -2.65), read = 10^U(-6.5, -4.5), clamped [0,1].

Data (not included): Zurich RAW-to-RGB full-resolution Canon JPGs, see README.md.
Generate on CPU (torch.Generator convention of the original); move tensors yourself.
"""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def bayer_mask(h, w, dev):
    m = torch.zeros(3, h, w, device=dev)
    m[0, 0::2, 0::2] = 1
    m[1, 0::2, 1::2] = 1
    m[1, 1::2, 0::2] = 1
    m[2, 1::2, 1::2] = 1
    return m


def image_paths(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))


def load_truth(path, size, rng):
    """Random `size`x`size` crop, linearised and WB/exposure-adjusted. (3,H,W) float CPU."""
    with Image.open(path) as image:
        w, h = image.size
        x = int(torch.randint(w - size + 1, (), generator=rng))
        y = int(torch.randint(h - size + 1, (), generator=rng))
        srgb = torch.from_numpy(np.array(image.crop((x, y, x + size, y + size)).convert('RGB')))
    srgb = srgb.permute(2, 0, 1).float() / 255
    truth = torch.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055).pow(2.4))
    gains = torch.tensor([1.8, 1., 1.5])[:, None, None]
    return truth / gains * (.25 + .7 * torch.rand((), generator=rng))


def random_motion(rng, frames, size, shift=1.25, angle=0.008):
    """(K,6) affines [a,b,tx, c,d,ty]; frame 0 identity (paper: 7 moving frames)."""
    n = frames - 1
    ang = (2 * angle) * torch.rand(n, generator=rng) - angle
    sh = 2 * shift * torch.rand(n, 2, generator=rng) - shift
    c, s = ang.cos(), ang.sin()
    mid = size / 2
    moving = torch.stack((c, -s, sh[:, 0] + mid * (1 - c + s),
                          s, c, sh[:, 1] + mid * (1 - c - s)), 1)
    return torch.cat((torch.tensor([[1., 0., 0., 0., 1., 0.]]), moving))


def _grids(motion, lr_h, lr_w, scale):
    """HR sampling grids + validity, replicating lkr_torch.Ops.setup."""
    H, W = lr_h * scale, lr_w * scale
    ux = (torch.arange(W) + 0.5) / scale
    uy = (torch.arange(H) + 0.5) / scale
    uy_g, ux_g = torch.meshgrid(uy, ux, indexing='ij')
    a = motion[:, :, None, None]
    qx = scale * (a[:, 0] * ux_g + a[:, 1] * uy_g + a[:, 2])
    qy = scale * (a[:, 3] * ux_g + a[:, 4] * uy_g + a[:, 5])
    grid = torch.stack([2 * qx / W - 1, 2 * qy / H - 1], -1)
    ok = ((qx >= 0.5) & (qy >= 0.5) & (qx < W - 0.5) & (qy < H - 0.5)).float()
    valid = -F.max_pool2d(-ok[:, None], scale)[:, 0] if scale > 1 else ok
    return grid, valid


def ops_fwd(truth, motion, scale=1):
    """(3,sH,sW) HR truth -> (K,H,W) mosaiced raw + (K,H,W) valid mask. (= lkr_torch.Ops.fwd)"""
    _, H, W = truth.shape
    grid, valid = _grids(motion, H // scale, W // scale, scale)
    b = F.avg_pool2d(
        F.grid_sample(truth[None].expand(len(motion), -1, -1, -1), grid,
                      mode='bilinear', padding_mode='border', align_corners=False), scale)
    raw = (b * bayer_mask(H // scale, W // scale, truth.device)).sum(1)
    return raw, valid


def sample(paths, rng, size, frames=8, scale=1):
    """One synthetic burst. Defaults reproduce train_2021.sample exactly.

    Returns dict(raw (K,H,W), motion (K,6), initial_motion (perturbed, as in the
    original), valid, shot, read, truth (3,sH,sW)).
    """
    path = paths[int(torch.randint(len(paths), (), generator=rng))]
    truth = load_truth(path, size, rng)
    motion = random_motion(rng, frames, size // scale)
    signal, valid = ops_fwd(truth, motion, scale)
    shot = 10 ** (-4.3 + torch.rand((), generator=rng) * 1.65)
    read = 10 ** (-6.5 + torch.rand((), generator=rng) * 2)
    raw = (signal + torch.randn(signal.shape, generator=rng) * (shot * signal + read).sqrt()).clamp(0, 1)
    initial = motion.clone()
    initial[1:, (2, 5)] += .35 * torch.randn(frames - 1, 2, generator=rng)
    return dict(raw=raw, motion=motion, initial_motion=initial, valid=valid.bool(),
                shot=float(shot), read=float(read), truth=truth)


def flow_and_vis(motion, lr_h, lr_w, scale=1):
    """Per-pixel sample positions for a kernel-regression merge (e.g. kn.merge_s).

    flow[k,i,j] = affine image of pixel centre (j+.5, i+.5), in sensor px with
    +0.5 centres -- the convention kn.merge_s expects. vis = all SR sub-samples inside.
    """
    uy, ux = torch.meshgrid(torch.arange(lr_h).float() + 0.5, torch.arange(lr_w).float() + 0.5, indexing='ij')
    a = motion[:, :, None, None]
    flow = torch.stack([a[:, 0] * ux + a[:, 1] * uy + a[:, 2],
                        a[:, 3] * ux + a[:, 4] * uy + a[:, 5]], -1)
    _, valid = _grids(motion, lr_h, lr_w, scale)
    return flow, valid.bool()


def sample_for_kernelnet(paths, rng, sensor_size, scale=1, frames=8):
    """KernelNet-ready burst: dict(cfa, flow, vis, noise=(a,b), frames, target, target_hr).

    target = clean sensor-res RGB (H,W,3); target_hr = full-res truth (sH,sW,3).
    """
    s = sample(paths, rng, sensor_size * scale, frames, scale)
    flow, vis = flow_and_vis(s['motion'], sensor_size, sensor_size, scale)
    hr = s['truth'].permute(1, 2, 0)
    tgt = hr if scale == 1 else F.avg_pool2d(s['truth'][None], scale)[0].permute(1, 2, 0)
    return dict(cfa=s['raw'], flow=flow, vis=vis, noise=(s['shot'], s['read']),
                frames=len(s['motion']), target=tgt, target_hr=hr, n=sensor_size)


if __name__ == '__main__':
    import argparse, glob

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', help='folder of Zurich JPGs (e.g. full_resolution/canon)')
    ap.add_argument('--size', type=int, default=64, help='HR truth crop size')
    ap.add_argument('--scale', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    paths = sorted(glob.glob(f'{a.folder}/*.jpg'))
    if not paths:
        raise SystemExit(f'no JPGs in {a.folder}')
    rng = torch.Generator().manual_seed(a.seed)
    b = sample(paths, rng, a.size, scale=a.scale)
    print(f"raw {tuple(b['raw'].shape)} truth {tuple(b['truth'].shape)} "
          f"shot {b['shot']:.2e} read {b['read']:.2e} valid {float(b['valid'].float().mean()):.3f}")
    k = sample_for_kernelnet(paths, rng, a.size // a.scale, scale=a.scale)
    print(f"kernelnet: cfa {tuple(k['cfa'].shape)} flow {tuple(k['flow'].shape)} noise {k['noise']}")

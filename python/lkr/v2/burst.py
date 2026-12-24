#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R v2 in Python: the merge of one part of a burst, written to be read.

  python burst.py BURST_DIR -s 2 --crop 1200,800,192,192 -o out      DNG files, crop = x,y,width,height in sensor pixels
  python burst.py --synthetic -s 2 -o out                            no photos needed; prints the error against the truth

Writes out.npy (linear camera RGB, height x width x 3), out.png and out_one_frame.png (the reference frame alone).

Same schedule, step sizes, frame check, noise removal and contrast as the Vulkan version. Left out to stay short: local motion inside the
crop, exposure brackets, Quad sensors, the reference self-check and the last clean-up filters.
The pictures are therefore close, not equal."""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import steps_v2 as steps
from ops_v2 import OpsV2, _downsample2, feature_lk, gn_step

HERE = Path(__file__).resolve().parent
# per scale: steps of the solve, step size of each Z, limits of the frame check per round, contrast (v2_pipeline.cpp, v2_config.cpp)
SCHEDULE = {1: 'ZRZP', 2: 'ZMZZRZRZRZZPZP'}
ETA = {1: (1, 1.5), 2: (1, 1.8, 1.8, 1.8, 1.8, 1, 1.9, 1)}
TAU = {1: (2,), 2: (24, 8, 4, 2)}
CONTRAST = {1: dict(g=.2, sigma=1., q=0., kn=.2), 2: dict(g=.9, sigma=.85, q=0., kn=.2)}


def noise_model(frame):
    """variance = a x signal + b, measured from the RAW frame itself (values stored in the files are ignored)."""
    level, var = [], []
    for i in (0, 1):
        for j in (0, 1):
            p = frame[i::2, j::2]
            p = p[:p.shape[0] // 2 * 2, :p.shape[1] // 2 * 2]
            d = (p[:-2, :-2] + p[2:, :-2] + p[:-2, 2:] + p[2:, 2:] - 2 * (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]) + 4 * p[1:-1, 1:-1]) / 6
            blocks = lambda q: q[:q.shape[0] // 8 * 8, :q.shape[1] // 8 * 8].reshape(q.shape[0] // 8, 8, -1, 8).mean((1, 3)).ravel()
            level.append(blocks(p[1:-1, 1:-1])); var.append(blocks(d * d))
    level, var = np.concatenate(level), np.concatenate(var)
    ok = level < .9
    level, var = level[ok], var[ok]
    edges = np.unique(np.quantile(level, np.linspace(0, 1, 17)))
    x, y = [], []
    for lo, hi in zip(edges, edges[1:]):
        m = (level >= lo) & (level <= hi)
        if m.sum() >= 50:                                      # the smoothest tenth of the blocks; .68 = that tenth in pure noise
            x.append(np.median(level[m])); y.append(np.quantile(var[m], .1) / .68)
    x, y = np.array(x), np.array(y)
    A = np.stack([x, np.ones_like(x)], 1) / y[:, None]         # relative errors
    a, b = np.linalg.lstsq(A, np.ones_like(y), rcond=None)[0]
    if b < 0: a, b = np.sum(x / y) / np.sum((x / y) ** 2), 1e-7
    if a < 0: a, b = 1e-7, float(np.median(y))
    return float(a), float(b)


def demosaic(raw, weights):
    """The learned demosaic of one RGGB frame (the only network): square root, 3 x 3 convolutions on 2 x 2 cells, square."""
    v = np.fromfile(weights, '<f4')
    w, depth = (int(q) for q in v[:2].view('<i4'))
    at = 2

    def take(*shape):
        nonlocal at
        n = int(np.prod(shape)); at += n
        return torch.from_numpy(v[at - n:at].reshape(shape).copy())
    gate = lambda x, g: torch.where(x > 0, x, x * g[:, None, None])
    head, head_gate = take(w, 4, 3, 3), take(w)
    blocks = [(take(w, 4, 3, 3), take(w, w, 1, 1), take(w)) for _ in range(depth)]
    tail, skip = take(8, w, 1, 1), take(8, 4, 3, 3)
    y = torch.from_numpy(raw.astype(np.float32))
    cells = F.pixel_unshuffle(F.pad(y[None, None], (40, 40, 40, 40), mode='reflect'), 2)
    cells = cells.sign() * cells.abs().sqrt()
    x = gate(F.conv2d(cells, head, padding=1), head_gate)
    for a, b, g in blocks:
        x = gate(x + F.conv2d(F.conv2d(x, a, padding=1, groups=w // 4), b), g)
    out = (F.conv2d(x, tail) + F.conv2d(cells, skip, padding=1)).clamp_min(0)[0, :, 20:-20, 20:-20] ** 2
    rgb = torch.zeros(3, *y.shape)
    for p, c in enumerate((0, 1, 1, 2)):                       # measured samples stay
        rgb[c, p >> 1::2, p & 1::2] = y[p >> 1::2, p & 1::2]
    for q, (p, c) in enumerate(((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 1))):
        rgb[c, p >> 1::2, p & 1::2] = out[q]
    return rgb


def shift_origin(p, x, y):
    """The same motions, with coordinates counted from pixel (x, y)."""
    p = p.clone()
    p[:, 2] += (p[:, 0] - 1) * x + p[:, 1] * y
    p[:, 5] += p[:, 3] * x + (p[:, 4] - 1) * y
    return p


def align(frames, p, halvings, levels):
    """Lucas-Kanade: one affine motion per frame. p[k] takes a pixel of frame k to its place in frame 0."""
    g = torch.from_numpy(np.sqrt(np.maximum(frames, 0) + 1e-3))
    for _ in range(halvings):                                  # the first one averages each 2 x 2 colour cell to a grey pixel
        g = _downsample2(g)
    f = 2.0 ** halvings
    scale = torch.tensor([1, 1, f, 1, 1, f], dtype=g.dtype)
    q = feature_lk(g[0], g[1:], p[1:] / scale, levels=levels, iters=5)
    return torch.cat([p[:1], q * scale])


def image_step(z, guide, g, cov, s, a, b, level, eta, edge=.15, frames=24., green=.5):
    """z minus eta x (gradient g / coverage), where the neighbours of a pixel count for `frames` frames of its own: a pixel with few samples
    follows its surroundings instead of its own noise. Neighbours across an edge of the guide image do not count. Red and blue follow green
    by half, in the ratio of the local colour. level = noise variance the data weights are scaled to (v2q_cdv.comp)."""
    H, W = z.shape[1:]
    L = steps.luma(guide)
    offsets = [(dy, dx, (3 - abs(dy)) * (3 - abs(dx)) / 9) for dy in range(-2, 3) for dx in range(-2, 3)]
    pad = lambda q: np.pad(q, [(0, 0)] * (q.ndim - 2) + [(2, 2), (2, 2)])
    inside, Lp, gp, dp, guide_p = pad(np.ones((H, W))), pad(L), pad(g), pad(cov), pad(guide)
    at = lambda q, dy, dx: q[..., 2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
    n = sum(w * at(inside, dy, dx) for dy, dx, w in offsets)
    mean = sum(w * at(Lp, dy, dx) for dy, dx, w in offsets) / n
    var = sum(w * at(Lp * Lp, dy, dx) for dy, dx, w in offsets) / n - mean ** 2
    colour = sum(w * at(guide_p, dy, dx) for dy, dx, w in offsets) / n
    inv = 1 / (edge * np.maximum(var, 0) + a * np.maximum(L, 0) + b)
    gs, ds, ws = np.zeros_like(z), np.zeros_like(z), np.zeros((H, W))
    for dy, dx, w in offsets:
        w = w * at(inside, dy, dx) * np.exp(-(at(Lp, dy, dx) - L) ** 2 * inv)
        gs += w * at(gp, dy, dx); ds += w * at(dp, dy, dx); ws += w
    near = gs / np.maximum(ds, np.maximum(1e-3 * ws, 1e-4))
    for c in (0, 2):
        near[c] = (1 - green) * near[c] + green * np.clip(colour[c] / np.maximum(colour[1], 1e-3), .05, 8) * near[1]
    T = frames * level / (a * np.maximum(mean, 0) + b) / s ** 2
    return eta * (g + T * near), cov + T


def merge(y, p, s, a, b, weights, sharpen=True):
    """y: K RGGB frames, 0 = black, 1 = white, frame 0 = the reference; p: motions. Returns (image, start image), 3 x sH x sW."""
    K, h, w = y.shape
    y = torch.from_numpy(y)
    one = demosaic(y[0].numpy(), weights)
    ref = F.interpolate(one[None], scale_factor=s, mode='bilinear', align_corners=False)[0].to(y.dtype) if s > 1 else one.to(y.dtype)
    fine = steps.fine_map(one.numpy().astype(float), a, b, 6., 12.)          # patterns as fine as the raw pixels get a looser check
    level = float(y[0].median())
    white_noise = (a + b) ** .5
    ops = OpsV2(h, w, s, dtype=y.dtype)
    ops.setup(p)
    ii, jj = np.mgrid[:h, :w]
    num = lambda t: t.numpy().astype(float)
    rounds, restarted = 0, False

    def noise_weights(predicted):
        return ops.valid * (a * level + b) / (a * predicted.clamp_min(0) + b)

    # start: every raw sample to the output pixels it covers, averaged; the demosaic fills the gaps
    predicted = ops.fwd(ref)
    W = noise_weights(predicted) / (1 + (predicted - y * ops.valid) ** 2 / (4 * (a * predicted.clamp_min(0) + b)))
    D = ops.coverage(W)
    fill = .25 * D.mean((1, 2), keepdim=True) * torch.where(ref < .98, 1., 1e-3)
    z = (ops.adj(W * y) + fill * ref) / (D + fill)

    def check(z):
        """Weight of every raw sample: the noise at its level, then how well its frame agrees with the solve and with the reference."""
        nonlocal rounds
        predicted = ops.fwd(z)
        r = predicted - y * ops.valid
        W = noise_weights(predicted)
        W = W * torch.where(y >= 1, torch.sigmoid((1 - predicted) / white_noise), torch.ones_like(y))   # clipped: only a lower bound
        n = len(TAU[s])
        i = min(rounds, n)
        tau = TAU[s][i - 1] if i else 0
        ease = tau / TAU[s][-1] if i else 1
        q = p.numpy()
        cx, cy = jj // 2 * 2 + 1, ii // 2 * 2 + 1
        pos = [(np.clip(np.floor(q[k, 3] * cx + q[k, 4] * cy + q[k, 5]), 0, h - 1).astype(int),
                np.clip(np.floor(q[k, 0] * cx + q[k, 1] * cy + q[k, 2]), 0, w - 1).astype(int)) for k in range(K)]
        rr = ops.fwd(ref) - y * ops.valid
        W, _ = steps.frame_check(num(W), num(r), num(predicted), num(rr), np.zeros((h, w)), pos, 0, a, b, boost=1. if rounds >= n else 3., tau=tau,
                                 c2=.01, limit=2.5 * ease, cr=.05 * ease, wide=max(3., .05 * ease), fine=fine, fine_c=1.5)
        rounds += 1
        W = torch.from_numpy(W).to(y.dtype)
        return W, ops.coverage(W)

    W, D = check(z)
    guide = z
    n_z = 0
    for step in SCHEDULE[s]:
        if step == 'Z':                                        # image: weighted gradient over the summed weights of each pixel
            g = num(ops.adj((ops.fwd(z) - y * ops.valid) * W))
            Z, R, cov, v0 = num(z), num(ref), num(D), a * level + b
            eta = ETA[s][min(n_z, len(ETA[s]) - 1)]
            n_z += 1
            if rounds <= len(TAU[s]):                          # frame checks still to come
                g, d = image_step(Z, num(guide), g, cov, s, a, b, v0, eta)
                Z = Z - g / d
            else:                                              # after the last one: where hardly a frame is left, back to the reference
                every = num(ops.coverage())                    # coverage if every frame counted fully
                if s == 2 and not restarted:
                    Z = steps.restart(Z, R, cov, every, K, a, b, v0, 2., 1)
                g, d = image_step(Z, R, g, cov, s, a, b, v0, eta)
                noise = (a * np.maximum(steps.luma(R), 0) + b) / v0
                kept = K * (cov / np.maximum(every, 1e-6)).min(0) * noise
                few = np.clip((1.5 - kept) / .5, 0, 1)
                pull = 3 / K * every[1] / np.maximum(noise, 1e-3) * few ** 2
                Z = Z - (g + eta * pull * (Z - R)) / (d + pull)
                if not restarted:
                    Z = Z + few * (R - Z)
                restarted = True
            z = torch.from_numpy(Z).to(y.dtype)
        elif step == 'P':
            guide = z
        elif step == 'M':                                      # motion: one Gauss-Newton step per frame
            sw = W.reshape(K, -1).sqrt()
            dp = gn_step(ops.jacobian(z) * sw[..., None], (ops.fwd(z) - y * ops.valid).reshape(K, -1) * sw, ridge=1e-6)
            dp[0] = 0
            p = p - dp
            ops.setup(p)
            W, D = check(z)
        elif step == 'R':
            W, D = check(z)
    z, cov, level = num(z), num(D), a * level + b
    z = steps.top_cut(z, s)
    z = steps.shrink(z, cov, s, K, a, b, (level - b) / a)
    return steps.contrast(z, cov, s, a, b, **CONTRAST[s]) if sharpen else z, num(ref)


def black_levels(path, fallback):
    """The file's black level per colour cell; rawpy rounds it, which tints the shadows."""
    import tifffile
    with tifffile.TiffFile(path) as t:
        for page in [q for top in t.pages for q in (top, *(top.pages or ()))]:
            tag = page.tags.get(50714)
            if tag is None: continue
            v = np.array(tag.value, float).ravel()
            v = v[::2] / v[1::2] if tag.dtype in (5, 10) else v
            if v.size in (1, 4): return np.broadcast_to(v, 4).reshape(2, 2).astype(np.float32)
    return fallback


def read_burst(folder, crop, count, reference):
    import rawpy
    if not Path(folder).is_dir():
        sys.exit(f'no folder {folder}')
    files = sorted(f for f in Path(folder).iterdir() if f.suffix.lower() == '.dng')
    if len(files) < 2:
        sys.exit(f'{folder}: {len(files)} DNG file(s), a burst needs at least 2')
    if not 0 <= reference < len(files):
        sys.exit(f'--ref {reference}: the burst has {len(files)} frames')
    files.insert(0, files.pop(reference))
    frames, meta = [], None
    for f in files[:count or None]:
        with rawpy.imread(str(f)) as r:
            if r.raw_pattern is None or r.raw_pattern.shape != (2, 2):
                sys.exit(f'{f.name}: not a Bayer RAW file')
            raw = r.raw_image_visible
            if meta is None:
                ry, rx = np.argwhere(r.raw_pattern == 0)[0]
                meta = dict(wb=np.array(r.camera_whitebalance[:3]), matrix=r.rgb_xyz_matrix[:3].copy(), red=(int(ry), int(rx)), shape=raw.shape)
            elif raw.shape != meta['shape']:
                sys.exit(f'{f.name}: other size than the first frame')
            ry, rx = meta['red']
            h, w = (raw.shape[0] - ry) // 2 * 2, (raw.shape[1] - rx) // 2 * 2
            q = raw[ry:ry + h, rx:rx + w].astype(np.float32)   # starts at a red pixel: always RGGB
            rounded = np.array(r.black_level_per_channel, np.float32)[r.raw_colors_visible[:2, :2]]
            black = np.roll(black_levels(f, rounded), (-ry, -rx), (0, 1))
            for i in (0, 1):
                for j in (0, 1):
                    q[i::2, j::2] = (q[i::2, j::2] - black[i, j]) / (r.white_level - black[i, j])
            frames.append(np.minimum(q, 1))
    frames = np.stack(frames)
    h, w = frames.shape[1:]
    cw, ch = (min(crop[2], w), min(crop[3], h)) if crop else (min(w, 256), min(h, 256))
    cw, ch = cw // 32 * 32, ch // 32 * 32
    if not cw or not ch:
        sys.exit('--crop: at least 32 x 32 pixels')
    x, y = (crop[0], crop[1]) if crop else ((w - cw) // 2, (h - ch) // 2)
    x, y = min(max(x, 0), w - cw) // 2 * 2, min(max(y, 0), h - ch) // 2 * 2
    p = torch.tensor([[1., 0, 0, 0, 1, 0]]).repeat(len(frames), 1)
    p = align(frames, p, halvings=3, levels=5)                 # whole frame first, then the crop
    a, b = noise_model(frames[0])
    part = frames[:, y:y + ch, x:x + cw].copy()
    p = align(part, shift_origin(p, x, y), halvings=1, levels=2)
    return part, p, a, b, meta


def synthetic(s, K=12, n=128, seed=1):
    """A drawn scene, box-sampled on moved Bayer grids, with noise. Returns frames, motions, a, b, truth."""
    rng = np.random.default_rng(seed)
    a, b = 4e-4, 2e-6
    over = 4                                                   # points per output pixel edge

    def scene(x, y):
        r = np.hypot(x - n / 2, y - n / 2)
        t = np.arctan2(y - n / 2, x - n / 2)
        g = .25 + .15 * np.sign(np.sin(24 * t)) * (r > 14) * (r < 50) + .12 * ((x // 9 + y // 13) % 2) * (r >= 50)
        return np.stack([g * .7, g, g * (.6 + .3 * (x > n / 2))])

    def sample(count, move):
        o = (np.arange(count * over) + .5) * n / (count * over)
        x, y = np.meshgrid(o, o)
        fine = scene(move[0] * x + move[1] * y + move[2], move[3] * x + move[4] * y + move[5])
        return steps.gauss(fine, .6 * over * count / n).reshape(3, count, over, count, over).mean((2, 4))   # lens blur, .6 sensor pixels
    p = np.tile([1., 0, 0, 0, 1, 0], (K, 1))
    p[1:, [2, 5]] = rng.uniform(-2, 2, (K - 1, 2))
    p[1:, 1] = rng.uniform(-.004, .004, K - 1); p[1:, 3] = -p[1:, 1]
    i, j = np.mgrid[:n, :n]
    clean = np.stack([np.take_along_axis(sample(n, q), ((i & 1) + (j & 1))[None], 0)[0] for q in p])
    y = clean + rng.normal(size=clean.shape) * np.sqrt(a * clean + b)
    truth = sample(n * s, p[0])
    y = np.minimum(y, 1).astype(np.float32)
    start = torch.tensor([[1., 0, 0, 0, 1, 0]]).repeat(K, 1)
    return y, align(y, start, halvings=1, levels=4), a, b, truth


def psnr(x, truth, m=12):
    e = (x - truth)[:, m:-m, m:-m]
    return float(10 * np.log10(truth.max() ** 2 / np.mean(e ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('burst', nargs='?'); ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('-s', '--scale', type=int, choices=(1, 2), default=1)
    ap.add_argument('--crop', help='x,y,width,height; default: the middle 256 x 256 pixels')
    ap.add_argument('--frames', type=int, default=0, help='use only the first N frames'); ap.add_argument('--ref', type=int, default=0)
    ap.add_argument('-o', '--out', default='out')
    ap.add_argument('--weights', help='demosaic weights, default: models/lkr_v2.hgf.bin')
    o = ap.parse_args()
    if bool(o.burst) == o.synthetic:
        ap.error('give a burst folder or --synthetic')
    weights = o.weights or next((f for f in (HERE.parent / 'models/lkr_v2.hgf.bin', HERE.parents[2] / 'app/src/main/assets/models/lkr_v2.hgf.bin') if f.exists()), None)
    if not weights:
        ap.error('no models/lkr_v2.hgf.bin; give --weights')
    if o.synthetic:
        y, p, a, b, truth = synthetic(o.scale)
        meta = None
    else:
        crop = [int(v) for v in o.crop.split(',')] if o.crop else None
        if crop and len(crop) != 4:
            ap.error('--crop x,y,width,height')
        y, p, a, b, meta = read_burst(o.burst, crop, o.frames, o.ref)
    z, one = merge(y, p, o.scale, a, b, weights, sharpen=not o.synthetic)   # the contrast step is a look: it moves away from the truth
    print(f'{len(y)} frames {y.shape[2]}x{y.shape[1]} -> {z.shape[2]}x{z.shape[1]}, noise a {a:.3g} b {b:.3g}')
    if o.synthetic:
        print(f'error against the truth: one frame {psnr(one, truth):.2f} dB, merged {psnr(z, truth):.2f} dB')
    from preview import save_png
    out = Path(o.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(f'{out}.npy', z.transpose(1, 2, 0).astype(np.float32))
    gain = save_png(z.transpose(1, 2, 0), f'{out}.png', meta)
    save_png(one.transpose(1, 2, 0), f'{out}_one_frame.png', meta, gain)
    print(f'wrote {out}.npy, {out}.png, {out}_one_frame.png')


if __name__ == '__main__':
    main()

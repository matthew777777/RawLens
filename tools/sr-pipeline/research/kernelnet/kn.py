# SPDX-License-Identifier: Apache-2.0
"""Learned merge-kernel research (KernelNet-style) against tuned Wronski, on align_bench synthetic bursts.

Differentiable 1x kernel-regression merge: every frame sample s (CFA value v, channel c, true reference position q from
the scene's flow, visible-in-reference only = oracle robustness) adds w = exp(-1/2 d^T C^-1 d) to the output pixels p
within +-2 px, d = p_centre - q, C = the kernel covariance at p (sensor px^2; one per half-res Bayer cell, bilinear).
out_c = sum w v / sum w. Alignment and rejection are perfect, so the only difference between runs is the kernel.

Kernels: wronski(params) = the app's kern_cov formula on the reference half-res grey; net = a v3-sized conv net
(grey + noise sigma -> s1, s2, rho per half-res cell).
"""
import glob, math, os, sys, time
import numpy as np
import rawpy
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
R = 2   # scatter radius (output px)


def load_scene(d):
    lab = np.load(f'{d}/labels.npz')
    K, S = lab['flow'].shape[:2]
    ev = lab['ev'] if 'ev' in lab else np.zeros(K)
    cfa = np.stack([(rawpy.imread(f'{d}/f{k:03}.dng').raw_image_visible.astype(np.float32) - 64.0) / 959.0 / 2.0 ** ev[k]
                    for k in range(K)])
    return dict(name=os.path.basename(d.rstrip('/')), cat=os.path.basename(d.rstrip('/')).rsplit('_', 1)[0],
                cfa=torch.from_numpy(cfa.astype(np.float16)), flow=torch.from_numpy(lab['flow'].astype(np.float16)),
                vis=torch.from_numpy(lab['vis']), target=torch.from_numpy(lab['gt'].reshape(S, 2, S, 2, 3).mean((1, 3))),
                target2=torch.from_numpy(lab['gt'].astype(np.float16)),
                noise=tuple(float(x) for x in lab['noise']), S=S)


def crop(sc, y0, x0, n):
    """Crop (even origin) of a scene: tensors on DEV, flow made crop-relative."""
    sl = (slice(y0, y0 + n), slice(x0, x0 + n))
    f = sc['flow'][:, sl[0], sl[1]].float().clone()
    f[..., 0] -= x0; f[..., 1] -= y0
    return dict(cfa=sc['cfa'][:, sl[0], sl[1]].float().to(DEV), flow=f.to(DEV), vis=sc['vis'][:, sl[0], sl[1]].to(DEV),
                target=sc['target'][sl[0], sl[1]].to(DEV), noise=sc['noise'], n=n, y0=y0, x0=x0,
                target2=sc['target2'][2 * y0:2 * (y0 + n), 2 * x0:2 * (x0 + n)].float().to(DEV) if 'target2' in sc else None)


def channel_map(n, device):
    y, x = torch.meshgrid(torch.arange(n, device=device), torch.arange(n, device=device), indexing='ij')
    return (y % 2) + (x % 2)   # RGGB: 0 = R, 1 = G, 2 = B


def half_grey(cfa0):
    n = cfa0.shape[-1]
    return cfa0.reshape(n // 2, 2, n // 2, 2).mean((1, 3))


def merge(c, cov_half):
    """c = crop dict, cov_half (n/2, n/2, 3) = (xx, xy, yy) in sensor px^2 -> (n, n, 3) merged RGB, weight sum."""
    n = c['n']; dev = c['cfa'].device
    cov = F.interpolate(cov_half.permute(2, 0, 1)[None], size=(n, n), mode='bilinear', align_corners=False)[0]
    xx, xy, yy = cov[0].clamp_min(1e-4), cov[1], cov[2].clamp_min(1e-4)
    det = (xx * yy - xy * xy).clamp_min(1e-8)
    ixx, ixy, iyy = (yy / det).flatten(), (-xy / det).flatten(), (xx / det).flatten()
    ch = channel_map(n, dev).flatten()
    num = torch.zeros(3 * n * n, device=dev); den = torch.zeros(3 * n * n, device=dev)
    for k in range(c['cfa'].shape[0]):
        q = c['flow'][k].reshape(-1, 2) - 0.5                 # reference position in pixel-index units
        m = c['vis'][k].flatten() & (q[:, 0] > -1) & (q[:, 1] > -1) & (q[:, 0] < n) & (q[:, 1] < n)
        q = q[m]; v = c['cfa'][k].flatten()[m]; cc = ch[m]
        base = torch.floor(q).long()
        for oy in range(-R + 1, R + 1):
            for ox in range(-R + 1, R + 1):
                p = base + torch.tensor([ox, oy], device=dev)
                ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < n) & (p[:, 1] < n)
                pi = (p[:, 1] * n + p[:, 0]).clamp(0, n * n - 1)
                d = p.float() - q
                e = ixx[pi] * d[:, 0] ** 2 + 2 * ixy[pi] * d[:, 0] * d[:, 1] + iyy[pi] * d[:, 1] ** 2
                w = torch.exp(-0.5 * e) * ok
                idx = cc * n * n + pi
                num = num.index_add(0, idx, w * v); den = den.index_add(0, idx, w)
    out = (num / (den + 1e-4)).reshape(3, n, n).permute(1, 2, 0)
    return out, den.reshape(3, n, n).permute(1, 2, 0)


def wronski_cov(grey, kd, kn, dth, dtr, kst, ksh, kmin, unit):
    """App kern_cov (linear law, no weak-edge noise) on half-res grey -> (h, w, 3) covariance in sensor px^2."""
    g = F.pad(grey[None, None], (1, 1, 1, 1), mode='replicate')[0, 0]
    gx = 0.5 * ((g[1:-1, 2:] - g[1:-1, :-2]))
    gy = 0.5 * ((g[2:, 1:-1] - g[:-2, 1:-1]))
    box = lambda t: F.avg_pool2d(F.pad(t[None, None], (1, 0, 1, 0), mode='replicate'), 2, 1)[0, 0] * 4
    t00, t01, t11 = box(gx * gx), box(gx * gy), box(gy * gy)
    tr = t00 + t11; dd = torch.sqrt(((t00 - t11) / 2) ** 2 + t01 ** 2)
    l1 = tr / 2 + dd; l2 = (tr / 2 - dd).clamp_min(0)
    th = 0.5 * torch.atan2(2 * t01, t00 - t11)   # e1 = dominant gradient direction
    e1 = torch.stack([torch.cos(th), torch.sin(th)], -1); e2 = torch.stack([-torch.sin(th), torch.cos(th)], -1)
    A = 1 + torch.sqrt((l1 - l2).clamp_min(0) / (l1 + l2).clamp_min(1e-30))
    D = (1 - torch.sqrt(l1.clamp_min(0)) / dtr + dth).clamp(0, 1)
    k1s = (2 - A) + (A - 1) / ksh; k2s = (2 - A) + (A - 1) * kst
    k1 = (kd * ((1 - D) * k1s + D * kn)).clamp_min(kmin) * unit
    k2 = (kd * ((1 - D) * k2s + D * kn)).clamp_min(kmin) * unit
    a, b = k1 ** 2, k2 ** 2
    return torch.stack([a * e1[..., 0] ** 2 + b * e2[..., 0] ** 2, a * e1[..., 0] * e1[..., 1] + b * e2[..., 0] * e2[..., 1],
                        a * e1[..., 1] ** 2 + b * e2[..., 1] ** 2], -1)


class KernelNet(nn.Module):
    """v3-sized: grey + noise sigma (half res) -> covariance (half res). Context branch at 1/4, fine branch at 1/2."""
    def __init__(self, c1=16, c2=24, cin=3, s0=1):
        super().__init__()
        self.cin = cin; self.s0 = s0   # s0 = 2: PhotonCamera v3 layout, whole net + output on the quarter-res grid (4x cheaper)
        self.c0 = nn.Conv2d(cin, c1, 3, s0, 1)   # grey, noise sigma, frame count / 8 (, output scale - 1)
        self.down = nn.Conv2d(c1, c2, 3, 2, 1)
        self.r = nn.ModuleList([nn.Conv2d(c2, c2, 3, 1, 1) for _ in range(4)])
        self.up = nn.Conv2d(c2, 4 * c1, 1)
        self.fine = nn.Conv2d(c1, c1, 3, 1, 1)
        self.head = nn.Conv2d(c1, 3, 1)
        self.smax = 3.0

    def forward(self, grey, sigma, frames=8, scale=1):
        planes = [grey, sigma, torch.full_like(grey, frames / 8.0)]
        if self.cin > 3: planes.append(torch.full_like(grey, float(scale - 1)))
        x = torch.stack(planes, 0)[None]
        x0 = F.relu(self.c0(x))
        y = F.relu(self.down(x0))
        for i in range(0, 4, 2):
            y = F.relu(y + self.r[i + 1](F.relu(self.r[i](y))))
        y = F.pixel_shuffle(self.up(y), 2)[..., :x0.shape[-2], :x0.shape[-1]]
        h = self.head(F.relu(self.fine(x0) + y))[0]
        s1 = self.smax * torch.sigmoid(h[0]) + 0.25; s2 = self.smax * torch.sigmoid(h[1]) + 0.25
        rho = 0.98 * torch.tanh(h[2])
        return torch.stack([s1 * s1, rho * s1 * s2, s2 * s2], -1)


def net_inputs(c):
    g = half_grey(c['cfa'][0])
    a, b = c['noise']
    sig = torch.sqrt(a * g.clamp_min(0) + b)
    sc = g.mean().clamp_min(1e-3)
    return torch.sqrt(g.clamp_min(0) / sc), sig / torch.sqrt(sc) * 10


def loss_fn(out, den, target, border=4):
    sl = (slice(border, -border), slice(border, -border))
    # Every pixel counts: one the kernels leave without weight reads ~0 and costs its full error (a mask let the net
    # shrink kernels until whole channels dropped out of the loss).
    o = (out[sl].clamp_min(0) + 1e-6) ** (1 / 2.2); t = (target[sl].clamp_min(0) + 1e-6) ** (1 / 2.2)
    return (o - t).abs().mean(), None


def psnr(out, den, target, border=8):
    sl = (slice(border, -border), slice(border, -border))
    e = ((out[sl].clamp(0, 1) - target[sl].clamp(0, 1)) ** 2).mean()
    return float(-10 * torch.log10(e))


def psnr_textured(out, target, border=8, frac=0.3):
    """PSNR on the top `frac` of pixels by local high-pass energy of the truth (detail, not flat-area denoising)."""
    sl = (slice(border, -border), slice(border, -border))
    t = target[sl].clamp(0, 1); o = out[sl].clamp(0, 1)
    g = t.mean(-1)[None, None]
    hp = (g - F.avg_pool2d(F.pad(g, (2, 2, 2, 2), mode='replicate'), 5, 1)) ** 2
    en = F.avg_pool2d(F.pad(hp, (2, 2, 2, 2), mode='replicate'), 5, 1)[0, 0]
    m = en >= torch.quantile(en.flatten()[::7], 1 - frac)
    e = ((o - t) ** 2).mean(-1)[m].mean()
    return float(-10 * torch.log10(e))


def degrade(c, rng, frames=None, err=None, tail=0.12, tail_err=0.9, drop=0.08, tile=16, gain=None):
    """Realistic merge inputs: frames 3..8 (reference kept), per-frame per-tile alignment error (smooth, bilinear between
    16 px tiles: most tiles ~err px, a `tail` share up to tail_err px, like a block-matching aligner's misses) and a
    `drop` share of tiles rejected (robustness 0) at random. Flow error is applied to the sample positions only, so the
    merge places those samples at the wrong spot, as a real misalignment does."""
    K = c['cfa'].shape[0]; n = c['n']; dev = c['cfa'].device
    k = int(frames or rng.integers(3, K + 1))
    err = float(rng.uniform(0.05, 0.3)) if err is None else err
    gain = float(np.exp(rng.uniform(0, np.log(4)))) if gain is None else gain   # extra noise: ISO x1..x4
    keep = [0] + sorted(rng.choice(np.arange(1, K), k - 1, replace=False).tolist())
    t = n // tile + 2
    e = rng.normal(0, err, (k, t, t, 2))
    big = rng.random((k, t, t)) < tail
    e[big] = rng.uniform(-tail_err, tail_err, (int(big.sum()), 2))
    e[0] = 0
    er = torch.from_numpy(e.astype(np.float32)).permute(0, 3, 1, 2).to(dev)
    er = F.interpolate(er, size=(n + 2 * tile, n + 2 * tile), mode='bilinear', align_corners=False)[..., tile // 2:tile // 2 + n, tile // 2:tile // 2 + n]
    rej = torch.from_numpy(rng.random((k, t, t)) < drop).to(dev); rej[0] = False
    rej = rej.repeat_interleave(tile, 1).repeat_interleave(tile, 2)[:, :n, :n]
    d = dict(c)
    cfa = c['cfa'][keep]
    if gain > 1.0:
        a, b = c['noise']
        g = torch.Generator(device='cpu').manual_seed(int(rng.integers(1 << 30)))
        z = torch.randn(cfa.shape, generator=g).to(dev)
        cfa = cfa + z * torch.sqrt((gain ** 2 - 1) * (a * cfa.clamp(0, 1) + b))
        d['noise'] = (a * gain ** 2, b * gain ** 2)
    d['cfa'] = cfa; d['flow'] = c['flow'][keep] + er.permute(0, 2, 3, 1); d['vis'] = c['vis'][keep] & ~rej
    d['frames'] = k
    return d


def burst_snr(c):
    """Global relative noise of the merge input: median sigma / median level of the reference, / sqrt(frames)."""
    g = half_grey(c['cfa'][0]).clamp_min(0)
    a, b = c['noise']
    m = g.median().clamp_min(1e-4)
    return float(torch.sqrt(a * m + b) / m) / math.sqrt(c.get('frames', c['cfa'].shape[0]))


def merge_s(c, cov_half, scale=1, vis_key='vis'):
    """kn.merge at output scale 1 or 2 (merge_app geometry): output pixel o has sensor centre (o + 0.5) / scale; a sample at
    reference position q (sensor px, +0.5 centres) adds exp(-1/2 d^T C^-1 d) with d in SENSOR px to output pixels within
    R sensor px. Channel = the sample's Bayer channel. Returns (N, N, 3) RGB and weight sums, N = n * scale."""
    n = c['n']; N = n * scale; dev = c['cfa'].device
    cov = F.interpolate(cov_half.permute(2, 0, 1)[None], size=(N, N), mode='bilinear', align_corners=False)[0]
    xx, xy, yy = cov[0].clamp_min(1e-4), cov[1], cov[2].clamp_min(1e-4)
    det = (xx * yy - xy * xy).clamp_min(1e-8)
    ixx, ixy, iyy = (yy / det).flatten(), (-xy / det).flatten(), (xx / det).flatten()
    ch = channel_map(n, dev).flatten()
    num = torch.zeros(3 * N * N, device=dev); den = torch.zeros(3 * N * N, device=dev)
    Ro = R * scale
    offs = torch.stack(torch.meshgrid(torch.arange(-Ro + 1, Ro + 1, device=dev), torch.arange(-Ro + 1, Ro + 1, device=dev),
                                      indexing='xy'), -1).reshape(-1, 2)
    for k in range(c['cfa'].shape[0]):
        q = c['flow'][k].reshape(-1, 2)                      # sensor px, +0.5 centres
        m = c[vis_key][k].flatten() & (q[:, 0] > -1) & (q[:, 1] > -1) & (q[:, 0] < n + 1) & (q[:, 1] < n + 1)
        q = q[m]; v = c['cfa'][k].flatten()[m]; cc = ch[m]
        qo = q * scale - 0.5                                 # output index units
        base = torch.floor(qo).long()
        for o in offs:
            p = base + o
            ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < N) & (p[:, 1] < N)
            pi = (p[:, 1] * N + p[:, 0]).clamp(0, N * N - 1)
            d = ((p.float() + 0.5) / scale) - q
            e = ixx[pi] * d[:, 0] ** 2 + 2 * ixy[pi] * d[:, 0] * d[:, 1] + iyy[pi] * d[:, 1] ** 2
            w = torch.exp(-0.5 * e) * ok
            idx = cc * N * N + pi
            num = num.index_add(0, idx, w * v); den = den.index_add(0, idx, w)
    out = (num / (den + 1e-4)).reshape(3, N, N).permute(1, 2, 0)
    return out, den.reshape(3, N, N).permute(1, 2, 0)


def sharp_loss(out, target, border=4, lam=1.0):
    """L1 in gamma space + lam * L1 of the image GRADIENTS: blur loses gradient energy, noise adds false gradient, so
    neither a soft nor a noisy answer is cheap (plain L1/PSNR let the net buy noise with softness)."""
    sl = (slice(border, -border), slice(border, -border))
    o = (out[sl].clamp_min(0) + 1e-6) ** (1 / 2.2); t = (target[sl].clamp_min(0) + 1e-6) ** (1 / 2.2)
    gx = lambda a: a[:, 1:] - a[:, :-1]
    gy = lambda a: a[1:] - a[:-1]
    return (o - t).abs().mean() + lam * ((gx(o) - gx(t)).abs().mean() + (gy(o) - gy(t)).abs().mean())


def sharpness_ratio(out, target, border=8):
    """Mean |gradient| of output / of truth on the truth's top-30 % texture: < 1 = softer than truth, > 1 = noisier/oversharp."""
    sl = (slice(border, -border), slice(border, -border))
    o = out[sl].clamp(0, 1).mean(-1); t = target[sl].clamp(0, 1).mean(-1)
    g = lambda a: (a[1:, 1:] - a[:-1, 1:]).abs() + (a[1:, 1:] - a[1:, :-1]).abs()
    go, gt = g(o), g(t)
    m = gt >= torch.quantile(gt.flatten()[::7], 0.7)
    return float(go[m].mean() / gt[m].mean().clamp_min(1e-9))


def load_widened(path, cin=4, s0=1):
    """A 3-input KernelNet checkpoint into a cin-input net: the extra input planes start with zero weights (same outputs)."""
    sd = torch.load(path, map_location='cpu')
    w = sd['c0.weight']
    if w.shape[1] < cin:
        sd['c0.weight'] = torch.cat([w, torch.zeros(w.shape[0], cin - w.shape[1], *w.shape[2:])], 1)
    net = KernelNet(cin=cin, s0=s0); net.load_state_dict(sd)
    return net

# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite 2x prior v3: a small U-Net for the HQS x-step (Lecouat 2021 style, phone-cheap).

Built only from ops the Vulkan / NNAPI runtimes have: 3x3 conv + ReLU, stride-2 3x3 conv (down), 2x2 stride-2
transposed conv (up), add (skips), space-to-depth at the input / depth-to-space at the output (CPU or shader).
  in : sqrt RGB (centred) packed 2x2 (12 ch) + 100 sigma (1 ch), at H/2 x W/2
  L0 : C0 ch at H/2 ; L1 : C1 ch at H/4 ; L2 : C2 ch at H/8 (receptive field ~ 70+ px of the 2x image)
  out: 12 ch residual at H/2 -> depth-to-space, added to the input.
Target = clean truth (pairs with a 'c' plane: gen_pairs 2x), loss L1 + 2 HP L1 (sqrt) + lfc x LF chroma.

  train_unet2x.py PAIRS_DIRS OUT.pt [--c 24,48,64] [--steps 30000]
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_pairs, highpass
from train_dn2 import batch, lf_chroma, metrics


def conv(ci, co, stride=1):
    return nn.Conv2d(ci, co, 3, stride=stride, padding=1)


class UNet2x(nn.Module):
    def __init__(self, c=(24, 48, 64)):
        super().__init__()
        c0, c1, c2 = c
        self.e0 = nn.Sequential(conv(13, c0), nn.ReLU(), conv(c0, c0), nn.ReLU())
        self.d1 = nn.Sequential(conv(c0, c1, 2), nn.ReLU(), conv(c1, c1), nn.ReLU())
        self.d2 = nn.Sequential(conv(c1, c2, 2), nn.ReLU(), conv(c2, c2), nn.ReLU(), conv(c2, c2), nn.ReLU())
        # Upsampling = 2x2 stride-2 transposed conv (== 1x1 conv + depth-to-space): the MediaTek NPU compiles
        # TRANSPOSE_CONV (int8) but never DEPTH_TO_SPACE (LiteRT phone test 2026-12-04).
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2)   # -> c1 at H/4
        self.m1 = nn.Sequential(conv(c1, c1), nn.ReLU())
        self.u1 = nn.ConvTranspose2d(c1, c0, 2, stride=2)   # -> c0 at H/2
        self.m0 = nn.Sequential(conv(c0, c0), nn.ReLU(), conv(c0, 12))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)): nn.init.kaiming_normal_(m.weight, nonlinearity='relu'); nn.init.zeros_(m.bias)
        nn.init.zeros_(self.m0[-1].weight); nn.init.zeros_(self.m0[-1].bias)

    def forward(self, x, sigma):   # x: B x 3 x H x W sqrt space (H, W multiple of 8)
        xp = F.pixel_unshuffle((x - 0.5) * 4.0, 2)
        sp = F.avg_pool2d(sigma, 2) * 100.0
        f0 = self.e0(torch.cat([xp, sp], 1))
        f1 = self.d1(f0)
        f2 = self.d2(f1)
        g1 = self.m1(self.u2(f2) + f1)
        g0 = self.m0(self.u1(g1) + f0)
        return x + 0.1 * F.pixel_shuffle(g0, 2)


def macs_per_px(m):
    """multiply-adds per output (2x image) pixel."""
    tot = 0
    for name, l in m.named_modules():
        if isinstance(l, (nn.Conv2d, nn.ConvTranspose2d)):
            res = {'e0': 4, 'd1': 16, 'd2': 64, 'u2': 64, 'm1': 16, 'u1': 16, 'm0': 4}[name.split('.')[0]]
            if name == 'd1.0': res = 16
            if name == 'd2.0': res = 64
            tot += l.weight.numel() / res
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs'); ap.add_argument('out')
    ap.add_argument('--c', default='24,48,64'); ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--batch', type=int, default=12); ap.add_argument('--patch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--lfc', type=float, default=2.0)
    ap.add_argument('--val', type=int, default=40); ap.add_argument('--init', default=None)
    ap.add_argument('--inloop', type=float, default=0.0, help='min noise share t: input = y + t (x - y), sigma x t, t ~ U(min, 1)'
                    ' (HQS iterates are multi-frame merges, cleaner than the hybrid; 2026-12-05 sigma x0.5 in-loop +0.3 dB)')
    ap.add_argument('--edge', type=float, default=0.0, help='edge weight k: detail loss x (1 + k |grad truth| / mean)')
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    pairs = []
    for d in a.pairs.split(','):
        pp = load_pairs(d, clean=True); pairs += pp
        print(d, len(pp), 'pairs with truth', flush=True)
    pairs = [pairs[i] for i in np.random.default_rng(7).permutation(len(pairs))]
    val, tr = pairs[:a.val], pairs[a.val:]
    vb = [batch(val, np.random.default_rng(123), 8, 256, dev, 0.0) for _ in range(6)]
    m = UNet2x(tuple(int(v) for v in a.c.split(','))).to(dev)
    if a.init: m.load_state_dict(torch.load(a.init, map_location='cpu')['state'])
    print(f'{len(tr)} train / {len(val)} val, params {sum(p.numel() for p in m.parameters())}, '
          f'MAC per 2x px ~{macs_per_px(m):.0f}', flush=True)

    def evaluate(fn):
        with torch.no_grad(): return np.array([metrics(fn(x, s), y) for x, y, s in vb]).mean(0)
    base = evaluate(lambda x, s: x)
    print(f'val Lite {base[0]:.2f} dB lfc {base[1]:.2e}', flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    rng = np.random.default_rng(0); t0 = time.time(); best = -1e9
    for it in range(1, a.steps + 1):
        x, y, s = batch(tr, rng, a.batch, a.patch, dev, 0.0)
        if a.inloop > 0:
            t = torch.empty(x.shape[0], 1, 1, 1, device=dev).uniform_(a.inloop, 1.0)
            x = y + t * (x - y); s = s * t
        o = m(x, s)
        if a.edge > 0:   # sharpness (real twigs came out hazy, 2026-12-05): detail errors on edges count more
            L = y.mean(1, keepdim=True)
            g = (L[..., 1:, 1:] - L[..., :-1, 1:]).abs() + (L[..., 1:, 1:] - L[..., 1:, :-1]).abs()
            g = F.pad(g, (1, 0, 1, 0), mode='replicate'); w = 1 + a.edge * g / g.mean((2, 3), keepdim=True).clamp_min(1e-4)
            hp = lambda v: highpass(v)
            o2, y2 = F.avg_pool2d(o, 2), F.avg_pool2d(y, 2)
            det = (w * (hp(o) - hp(y)).abs()).mean() + (F.avg_pool2d(w, 2) * (hp(o2) - hp(y2)).abs()).mean()
            loss = (w * (o - y).abs()).mean() + 2.0 * det + a.lfc * F.l1_loss(lf_chroma(o), lf_chroma(y))
        else:
            loss = F.l1_loss(o, y) + 2.0 * F.l1_loss(highpass(o), highpass(y)) + a.lfc * F.l1_loss(lf_chroma(o), lf_chroma(y))
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)): opt.zero_grad(); sched.step(); continue
        opt.step(); sched.step()
        if it % 1000 == 0 or it == a.steps:
            r = evaluate(m)
            print(f'step {it} loss {loss.item():.5f} | unet {r[0]:.2f} dB lfc {r[1]:.2e} | {time.time() - t0:.0f} s', flush=True)
            score = r[0] - 10 * np.log10(r[1] / base[1])
            if score > best:
                best = score
                torch.save({'state': m.state_dict(), 'c': a.c, 'step': it}, a.out)


if __name__ == '__main__':
    main()

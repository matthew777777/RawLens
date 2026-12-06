# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite denoiser v2 ("dn2"): Lecouat 2021 style learned prior on Lite's fit, made cheap.

Same runtime contract as the shipped NPU denoiser (pure 3x3 CONV_2D + ReLU stack, NNAPI / Vulkan fallback),
but the network runs on 2x2-packed pixels (space-to-depth done on the CPU while building the NHWC input):
  in  = 12 ch (sqrt RGB of 4 sub-pixels, centred) + 1 ch (100 * sigma, mean of the 2x2 block)
  out = 12 ch residual -> depth-to-space, added to the input (identity at init).
Half resolution = 2x the receptive field per layer and 1/4 of the pixels, so 24 ch costs ~3x the 8 ch
full-resolution denoiser while seeing ~26 px (night chroma blotches, lost-frame areas via the ns map).

Target: clean truth + G x Lite's own LUMA grain (organic grain, no colour noise), G fixed (--grain).
Loss: L1 + 2 HP L1 (sqrt space) + --lfc x L1 of low-frequency chroma (R-G, B-G box 8, blotches).

  train_dn2.py PAIRS_DIRS OUT.pt [--ch 24] [--layers 6] [--steps 40000]
  train_dn2.py --eval-only PAIRS_DIRS OUT.pt   # also scores the shipped denoiser.bin on the same val crops
"""
import argparse, os, struct, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_pairs, highpass

HERE = os.path.dirname(os.path.abspath(__file__))
SHIPPED = os.path.join(HERE, '..', '..', 'src', 'main', 'resources', 'prior', 'denoiser.bin')


class PackedPrior(nn.Module):
    def __init__(self, ch=24, layers=6):
        super().__init__()
        seq = [nn.Conv2d(13, ch, 3, padding=1), nn.ReLU()]
        for _ in range(layers - 2):
            seq += [nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU()]
        seq += [nn.Conv2d(ch, 12, 3, padding=1)]
        self.net = nn.Sequential(*seq)
        for l in self.net[:-1]:
            if isinstance(l, nn.Conv2d): nn.init.kaiming_normal_(l.weight, nonlinearity='relu'); nn.init.zeros_(l.bias)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, sigma):   # x: B x 3 x H x W sqrt space; sigma: B x 1 x H x W
        xp = F.pixel_unshuffle((x - 0.5) * 4.0, 2)
        sp = F.avg_pool2d(sigma, 2) * 100.0
        return x + 0.1 * F.pixel_shuffle(self.net(torch.cat([xp, sp], 1)), 2)


def load_bin(path):
    b = open(path, 'rb').read(); n = struct.unpack('<I', b[:4])[0]; o = 4; L = []
    for _ in range(n):
        ci, co, k, r = struct.unpack('<4I', b[o:o + 16]); o += 16
        w = np.frombuffer(b, np.float32, co * k * k * ci, o).reshape(co, k, k, ci); o += w.nbytes
        bb = np.frombuffer(b, np.float32, co, o); o += bb.nbytes
        L.append((torch.from_numpy(w.transpose(0, 3, 1, 2).copy()), torch.from_numpy(bb.copy()), bool(r)))
    return L


def run_bin(L, x, sigma):   # shipped folded graph: input [sqrt rgb, 100 sigma], output x + net
    h = torch.cat([x, sigma * 100.0], 1)
    for W, b, relu in L:
        h = F.conv2d(h, W.to(x.device), b.to(x.device), padding=W.shape[-1] // 2)
        if relu: h = torch.relu(h)
    return x + h


def batch(pairs, rng, n, p, dev, grain, w=None):
    xs, ys, ss = [], [], []
    for _ in range(n):
        x, y, s, _, c, ns = pairs[rng.choice(len(pairs), p=w) if w is not None else rng.integers(len(pairs))]
        H = x.shape[0]
        i = int(rng.integers(32, H - 32 - p) // 4 * 4); j = int(rng.integers(32, H - 32 - p) // 4 * 4)
        a = np.sqrt(np.clip(x[i:i + p, j:j + p].astype(np.float32), 0, None))
        if c is None:   # 2x pairs without a clean plane: target = truth + Lite's own grain (keeps twigs natural)
            b = np.sqrt(np.clip(y[i:i + p, j:j + p].astype(np.float32), 0, None))
        else:
            cl = c[i:i + p, j:j + p].astype(np.float32)
            gr = y[i:i + p, j:j + p].astype(np.float32) - cl
            b = np.sqrt(np.clip(cl + grain * gr.mean(-1, keepdims=True), 0, None))
        sm = s * (np.asarray(ns[i:i + p, j:j + p], np.float32) if ns is not None else np.ones((p, p), np.float32))
        k = int(rng.integers(4)); a, b, sm = np.rot90(a, k), np.rot90(b, k), np.rot90(sm, k)
        if rng.random() < 0.5: a, b, sm = a[:, ::-1], b[:, ::-1], sm[:, ::-1]
        xs.append(np.ascontiguousarray(a).transpose(2, 0, 1)); ys.append(np.ascontiguousarray(b).transpose(2, 0, 1))
        ss.append(np.ascontiguousarray(sm)[None])
    f = lambda v: torch.from_numpy(np.stack(v)).to(dev)
    return f(xs), f(ys), f(ss)


def lf_chroma(t, r=8):
    lin = t.clamp_min(0).square()
    ch = torch.cat([lin[:, :1] - lin[:, 1:2], lin[:, 2:3] - lin[:, 1:2]], 1)
    return F.avg_pool2d(ch, r)


def metrics(o, y):
    """display-ish PSNR (sqrt space ~ gamma) and LF chroma error (linear)."""
    mse = F.mse_loss(o, y).item()
    return 10 * np.log10(1.0 / max(mse, 1e-12)), F.l1_loss(lf_chroma(o), lf_chroma(y)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pairs'); ap.add_argument('out')
    ap.add_argument('--ch', type=int, default=24); ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--steps', type=int, default=40000); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--patch', type=int, default=128); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--grain', type=float, default=0.3, help='share of Lite luma grain kept in the target')
    ap.add_argument('--lfc', type=float, default=20.0, help='weight of the low-frequency chroma loss')
    ap.add_argument('--val', type=int, default=40)
    ap.add_argument('--init', default=None)
    ap.add_argument('--sat', type=float, default=0.0, help='penalty on lost chroma strength (pale sky)')
    ap.add_argument('--eval-only', action='store_true')
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    pairs = []
    wts = []
    for d in a.pairs.split(','):
        name, _, boost = d.partition('=')
        pp = load_pairs(name, clean=True) or load_pairs(name, clean=False)   # clean plane when the dir has one
        pairs += pp; wts += [float(boost or 1)] * len(pp)
    order = np.random.default_rng(7).permutation(len(pairs))
    pairs = [pairs[i] for i in order]; wts = np.array(wts)[order]
    val, tr = pairs[:a.val], pairs[a.val:]
    tw = wts[a.val:] / wts[a.val:].sum()
    print(f'{len(tr)} train / {len(val)} val pairs, device {dev}', flush=True)
    vrng = np.random.default_rng(123)
    vb = [batch(val, vrng, 16, 256, dev, a.grain) for _ in range(6)]
    shipped = load_bin(SHIPPED)

    def evaluate(fn):
        r = np.array([metrics(fn(x, s), y) for x, y, s in vb]); return r.mean(0)

    with torch.no_grad():
        base = evaluate(lambda x, s: x); ship = evaluate(lambda x, s: run_bin(shipped, x, s))
    print(f'val Lite {base[0]:.2f} dB lfc {base[1]:.2e} | shipped denoiser {ship[0]:.2f} dB lfc {ship[1]:.2e}', flush=True)

    torch.manual_seed(2021)
    m = PackedPrior(a.ch, a.layers).to(dev)
    if a.init or a.eval_only:
        m.load_state_dict(torch.load(a.init or a.out, map_location='cpu')['state'])
    print('parameters', sum(p.numel() for p in m.parameters()),
          f'MAC/px ~{sum(p.numel() for n, p in m.named_parameters() if n.endswith("weight")) / 4:.0f}', flush=True)
    if a.eval_only:
        with torch.no_grad(): r = evaluate(m)
        print(f'dn2 {r[0]:.2f} dB lfc {r[1]:.2e}'); return
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    rng = np.random.default_rng(0); t0 = time.time(); best = -1e9
    for it in range(1, a.steps + 1):
        x, y, s = batch(tr, rng, a.batch, a.patch, dev, a.grain, tw)
        o = m(x, s)
        loss = F.l1_loss(o, y) + 2.0 * F.l1_loss(highpass(o), highpass(y)) + a.lfc * F.l1_loss(lf_chroma(o), lf_chroma(y))
        if a.sat > 0:   # mean chroma magnitude (box 8) must not drop below the target's: no washed-out sky
            co, cy = lf_chroma(o).abs(), lf_chroma(y).abs()
            loss = loss + a.sat * F.relu(cy - co).mean()
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)): opt.zero_grad(); sched.step(); continue
        opt.step(); sched.step()
        if it % 1000 == 0 or it == a.steps:
            with torch.no_grad(): r = evaluate(m)
            score = r[0] - 10 * np.log10(r[1] / ship[1])   # dB, LF chroma counted like a PSNR term
            print(f'step {it} loss {loss.item():.5f} | dn2 {r[0]:.2f} dB lfc {r[1]:.2e} | {time.time() - t0:.0f} s', flush=True)
            if score > best:
                best = score
                torch.save({'state': m.state_dict(), 'ch': a.ch, 'layers': a.layers, 'packed': 2, 'grain': a.grain, 'step': it}, a.out)


if __name__ == '__main__':
    main()

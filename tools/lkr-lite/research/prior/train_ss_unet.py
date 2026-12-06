# SPDX-License-Identifier: Apache-2.0
"""Fine-tune the in-loop UNet (UNet2x, 1x or 2x) on REAL bursts, self-supervised (held-out frame), 2026-12-06.

Why: on real bursts the synthetic-trained UNets predicted frames the merge never saw ~8-9 % worse than the DCT prior
(holdout.py, car / b125 / b141 / night / paris / b153) although they won on synthetic scenes.

Data (~/RawLens-prior/ss/gen.sh): per real tile, the UNet's own in-loop inputs z (LKRL_UNET_IN_DUMP, production
schedule) + the held-out frame's raw samples and motion. Loss: UNet(z) re-sampled at the held-out frame's positions /
Bayer pattern (selfsup.project = Lite's forward model) against its raw samples, normalised by the noise
(Noise2Self-style: frame k never entered z, so E|pred - raw|^2 = |pred - truth|^2 + noise var: an unbiased MSE).
Samples Lite's own z cannot explain (> 6 sigma: motion / occlusion) are left out. Anchor: the original synthetic
clean-truth loss (train_unet2x), so the network keeps what it learned there.

  train_ss_unet.py TILES_DIR PAIRS_DIRS INIT.pt OUT.pt [--steps 6000] [--w_syn 30] [--inloop 0.3 --edge 2]
"""
import argparse, glob, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_pairs, highpass
from train_dn2 import batch, lf_chroma, metrics
from train_unet2x import UNet2x
from selfsup import sample_positions, project


def load_tiles(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        try:
            q = np.load(f)
            h, w, s, LB = [int(v) for v in q['hwsl']]
            D = q['D'].reshape((h + LB - 1) // LB, (w + LB - 1) // LB, 2) if LB and q['D'].size else None
            t = dict(h=h, w=w, s=s, LB=LB, A=q['A'], D=D)
            pos, ch = sample_positions(t)
            out.append(dict(name=os.path.basename(f), z=q['z'], meta=q['meta'], raw=q['raw'], pos=pos, ch=ch, h=h, w=w, s=s))
        except Exception as e:
            print('skip', f, e, flush=True)
    return out


def real_loss(m, r, rng, dev, win=96, which=None):
    h, w, s = r['h'], r['w'], r['s']; H, W = s * h, s * w
    i0 = int(rng.integers(8, h - win - 8)) // 2 * 2; j0 = int(rng.integers(8, w - win - 8)) // 2 * 2
    pos = r['pos'][:, i0:i0 + win, j0:j0 + win].to(dev); ch = r['ch'][i0:i0 + win, j0:j0 + win].to(dev)
    y = torch.from_numpy(np.ascontiguousarray(r['raw'][i0:i0 + win, j0:j0 + win])).to(dev)
    x0 = int(max(0, np.floor(pos[..., 0].min().item()) - 24)); y0 = int(max(0, np.floor(pos[..., 1].min().item()) - 24))
    x1 = int(min(W, np.ceil(pos[..., 0].max().item()) + 24)); y1 = int(min(H, np.ceil(pos[..., 1].max().item()) + 24))
    # UNet needs multiples of 8: shrink toward the inside of the image, grow if room
    wd, ht = (x1 - x0) // 8 * 8, (y1 - y0) // 8 * 8
    if wd < 64 or ht < 64: return None
    x1, y1 = x0 + wd, y0 + ht
    k = int(rng.integers(len(r['z']))) if which is None else which
    a, ss = float(r['meta'][k][0]), float(r['meta'][k][1])
    zw = torch.from_numpy(r['z'][k][:, y0:y1, x0:x1].astype(np.float32)).to(dev)
    sig = torch.full((1, 1, ht, wd), float(np.sqrt(max(a, 1e-9) * 0.18)) * ss, device=dev)
    out = m(torch.sqrt(zw.clamp(min=0))[None], sig)[0].clamp(min=0) ** 2
    p = pos.clone(); p[..., 0] -= x0; p[..., 1] -= y0
    pred, ok = project(out, p, ch, ht, wd)
    with torch.no_grad():
        pz, _ = project(zw, p, ch, ht, wd)
        var = (a * y.clamp(min=0) + a * 0.05).clamp(min=1e-10)
        use = (ok & ((pz - y).abs() < 6 * var.sqrt())).float()
    e = ((pred - y) ** 2 / var).clamp(max=25.0)   # same cap as holdout.py: a few bad samples must not steer it
    return (e * use).sum() / use.sum().clamp(min=1), ((((pz - y) ** 2 / var).clamp(max=25.0)) * use).sum() / use.sum().clamp(min=1)


def real_eval(m, tiles, dev, n=6):
    rng = np.random.default_rng(99); tot = base = 0.0; c = 0
    with torch.no_grad():
        for r in tiles:
            for _ in range(n):
                for k in range(len(r['z'])):
                    v = real_loss(m, r, rng, dev, win=128, which=k)
                    if v is None: continue
                    tot += v[0].item(); base += v[1].item(); c += 1
    return tot / max(c, 1), base / max(c, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tiles'); ap.add_argument('pairs'); ap.add_argument('init'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--w_syn', type=float, default=30.0); ap.add_argument('--real_per_step', type=int, default=6)
    ap.add_argument('--inloop', type=float, default=0.0); ap.add_argument('--edge', type=float, default=0.0)
    ap.add_argument('--val_frac', type=float, default=0.15)
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    ck = torch.load(a.init, map_location='cpu'); c = tuple(int(v) for v in ck['c'].split(','))
    m = UNet2x(c); m.load_state_dict(ck['state']); m.to(dev)
    m0 = UNet2x(c); m0.load_state_dict(ck['state']); m0.to(dev).eval()
    tiles = load_tiles(a.tiles)
    # validation by BURST (no tile of a val burst in training)
    bursts = sorted({t['name'].rsplit('_x', 1)[0] for t in tiles}); rs = np.random.default_rng(5).permutation(len(bursts))
    vb_names = {bursts[i] for i in rs[:max(2, int(len(bursts) * a.val_frac))]}
    val = [t for t in tiles if t['name'].rsplit('_x', 1)[0] in vb_names]; tr = [t for t in tiles if t not in val]
    pairs = []
    for d in a.pairs.split(','): pairs += load_pairs(d, clean=True)
    pairs = [pairs[i] for i in np.random.default_rng(7).permutation(len(pairs))]
    sval, strn = pairs[:40], pairs[40:]
    vbs = [batch(sval, np.random.default_rng(123), 8, 256, dev, 0.0) for _ in range(6)]
    synv = lambda f: np.array([metrics(f(x, s), y) for x, y, s in vbs]).mean(0)
    with torch.no_grad(): s0 = synv(m0); r0 = real_eval(m0, val, dev)
    print(f'{len(tr)} train / {len(val)} val real tiles (val bursts {sorted(vb_names)}), {len(strn)} synthetic pairs, {dev}', flush=True)
    print(f'start: real val err {r0[0]:.4f} (Lite z without UNet {r0[1]:.4f}) | synthetic {s0[0]:.2f} dB', flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr); rng = np.random.default_rng(0)
    best = r0[0]; t0 = time.time(); acc = np.zeros(2)
    torch.save({'state': {k: v.cpu() for k, v in m.state_dict().items()}, 'c': ck['c'], 'step': 0}, a.out)
    for it in range(1, a.steps + 1):
        x, y, s = batch(strn, rng, 8, 128, dev, 0.0)
        if a.inloop > 0:
            t = torch.empty(x.shape[0], 1, 1, 1, device=dev).uniform_(a.inloop, 1.0); x = y + t * (x - y); s = s * t
        o = m(x, s)
        ls = F.l1_loss(o, y) + 2.0 * F.l1_loss(highpass(o), highpass(y)) + 2.0 * F.l1_loss(lf_chroma(o), lf_chroma(y))
        lr_ = torch.zeros((), device=dev); n = 0
        for _ in range(a.real_per_step):
            v = real_loss(m, tr[rng.integers(len(tr))], rng, dev)
            if v is None: continue
            lr_ = lr_ + v[0]; n += 1
        lr_ = lr_ / max(n, 1)
        loss = lr_ + a.w_syn * ls
        opt.zero_grad(); loss.backward(); gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)): opt.zero_grad(); continue
        opt.step(); acc += [lr_.item(), ls.item()]
        if it % 500 == 0 or it == a.steps:
            with torch.no_grad(): sv = synv(m); rv = real_eval(m, val, dev)
            tag = ''
            if rv[0] < best and sv[0] > s0[0] - 0.3:   # better on real val bursts, synthetic within 0.3 dB
                best = rv[0]; tag = ' *saved'
                torch.save({'state': {k: v.cpu() for k, v in m.state_dict().items()}, 'c': ck['c'], 'step': it}, a.out)
            print(f'step {it} train real {acc[0] / 500:.4f} syn {acc[1] / 500:.5f} | real val {rv[0]:.4f} (start {r0[0]:.4f}) '
                  f'synthetic {sv[0]:.2f} dB (start {s0[0]:.2f}) | {time.time() - t0:.0f} s{tag}', flush=True)
            acc[:] = 0


if __name__ == '__main__':
    main()

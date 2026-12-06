# SPDX-License-Identifier: Apache-2.0
"""LK-R 2x artefact network (bead dots on twigs, false colour on water / fences) on real-burst pairs from
make_bin_pairs.py. Same packed conv stack as dn2 (lkrl_prior.cpp runtime). Target = 1x full-res merge blurred
by --tblur px (the binned input cannot hold that detail: the net removes artefacts, it does not invent twigs).
Loss: L1 + 2 HP L1 (sqrt space) + --chroma x L1 of chroma (R-G, B-G, sqrt space).

  train_art.py PAIRS_DIR OUT.pt [--val IMG_20210228_133623] [--steps 15000]
"""
import argparse, glob, os, re, sys, time
import numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import gaussian_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_dn2 import PackedPrior
from train import highpass


def chroma(t): return torch.cat([t[:, :1] - t[:, 1:2], t[:, 2:3] - t[:, 1:2]], 1)


def load(d, tblur):
    out = {}
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        n = os.path.basename(f)[:-4]; z = np.load(f)
        m = re.search(r' a ([0-9.e+-]+) b', open(os.path.join(d, n + '.x.log')).read())
        a = float(m.group(1)) if m else 1e-4
        x = np.sqrt(np.clip(z['x'].astype(np.float32), 0, None))
        y = z['y'].astype(np.float32)
        y = np.sqrt(np.clip(gaussian_filter(y, (0, tblur, tblur, 0)) if tblur > 0 else y, 0, None))
        sc = 0.5 / max(float(np.median(y[..., 1])), 1e-4)   # normalise brightness (sqrt space ~0.5 mid)
        out[n] = (x * sc, y * sc, float(np.sqrt(0.18 * a)) * sc)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pairs'); ap.add_argument('out')
    ap.add_argument('--val', default='IMG_20210228_133623'); ap.add_argument('--steps', type=int, default=15000)
    ap.add_argument('--tblur', type=float, default=0.7); ap.add_argument('--chroma', type=float, default=2.0)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--ch', type=int, default=24); ap.add_argument('--layers', type=int, default=6)
    a = ap.parse_args(); dev = 'mps'
    D = load(a.pairs, a.tblur)
    val = {k: v for k, v in D.items() if k == a.val}; tr = [v for k, v in D.items() if k != a.val]
    print(f'{len(tr)} train bursts ({sum(len(v[0]) for v in tr)} crops), val {list(val)}', flush=True)
    m = PackedPrior(a.ch, a.layers).to(dev)
    opt = torch.optim.Adam(m.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    rng = np.random.default_rng(0); p = 128; t0 = time.time(); best = 1e9
    T = lambda v: torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2).to(dev)
    def score(x, y, s):
        with torch.no_grad():
            o = m(x, s); return (F.l1_loss(o, y).item(), F.l1_loss(chroma(o), chroma(y)).item(),
                                 F.l1_loss(x, y).item(), F.l1_loss(chroma(x), chroma(y)).item())
    if val:
        vx, vy, vs = next(iter(val.values())); VX, VY = T(vx[:, :256, :256]), T(vy[:, :256, :256])
        VS = torch.full((VX.shape[0], 1, 256, 256), vs, device=dev)
    for it in range(1, a.steps + 1):
        xs, ys, ss = [], [], []
        for _ in range(16):
            x, y, s = tr[rng.integers(len(tr))]; c = rng.integers(len(x))
            i, j = (int(rng.integers(0, x.shape[1] - p)) // 2 * 2 for _ in range(2))
            u, v = x[c, i:i + p, j:j + p], y[c, i:i + p, j:j + p]
            k = int(rng.integers(4)); u, v = np.rot90(u, k), np.rot90(v, k)   # rot / flip by 2 px blocks keep CFA phase? output grid: fine
            if rng.random() < .5: u, v = u[:, ::-1], v[:, ::-1]
            xs.append(u); ys.append(v); ss.append(s)
        x, y = T(np.stack(xs)), T(np.stack(ys)); s = torch.tensor(ss, device=dev).view(-1, 1, 1, 1).expand(-1, 1, p, p)
        o = m(x, s)
        loss = F.l1_loss(o, y) + 2 * F.l1_loss(highpass(o), highpass(y)) + a.chroma * F.l1_loss(chroma(o), chroma(y))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        if it % 1000 == 0 or it == a.steps:
            r = score(VX, VY, VS) if val else (0, 0, 0, 0)
            print(f'step {it} loss {loss.item():.4f} | val L1 {r[2]:.4f} -> {r[0]:.4f}, chroma {r[3]:.4f} -> {r[1]:.4f} | {time.time() - t0:.0f} s', flush=True)
            if r[0] + a.chroma * r[1] < best:
                best = r[0] + a.chroma * r[1]
                torch.save({'state': m.state_dict(), 'ch': a.ch, 'layers': a.layers, 'packed': 2, 'step': it}, a.out)


if __name__ == '__main__':
    main()

# SPDX-License-Identifier: Apache-2.0
"""Noise2Noise fine-tune of the packed LK-R denoiser on REAL bursts: Lite merges of disjoint frame subsets
(same fixed reference) are each other's targets. Right third of the frame held out; eval target = the other
subset (noisy target ranks methods like a clean one: E|o-B|^2 = |o-clean|^2 + var_B).

  train_n2n.py DIR INIT.pt OUT.pt [--steps 8000] [--a 0.0013]
DIR holds {A,B,C,E}_raw.dng.f32 (4080x3060x3) and A_dct.dng.f32.
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_dn2 import PackedPrior, lf_chroma

H, W = 3060, 4080; XH = 2720   # x >= XH held out

def ld(d, n): return np.sqrt(np.clip(np.fromfile(f'{d}/{n}.dng.f32', np.float32).reshape(H, W, 3), 0, None))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('init'); ap.add_argument('out')
    ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--a', type=float, default=0.0013)
    ap.add_argument('--lfc', type=float, default=20.0); ap.add_argument('--lr', type=float, default=2e-4)
    a = ap.parse_args(); dev = 'mps'
    im = {k: ld(a.dir, k + '_raw') for k in 'ABCE'}
    pairs = [('A', 'B'), ('B', 'A'), ('C', 'E'), ('E', 'C')]
    sig = float(np.sqrt(0.18 * a.a))
    m = PackedPrior(24, 6).to(dev); m.load_state_dict(torch.load(a.init, map_location='cpu')['state'])
    opt = torch.optim.Adam(m.parameters(), a.lr); rng = np.random.default_rng(0); p = 128
    t = lambda v: torch.from_numpy(np.ascontiguousarray(v)).permute(2, 0, 1)
    def hold(img):   # held-out region as one batch of 256 tiles
        return torch.stack([t(img[y:y + 256, x:x + 256]) for y in range(16, H - 272, 256) for x in range(XH + 16, W - 272, 256)]).to(dev)
    vA, vB, vD = hold(im['A']), hold(im['B']), hold(ld(a.dir, 'A_dct'))
    vs = torch.full((vA.shape[0], 1, 256, 256), sig, device=dev)
    def score(o):
        mse = F.mse_loss(o, vB).item(); return 10 * np.log10(1 / mse), F.mse_loss(lf_chroma(o), lf_chroma(vB)).item()
    def report(tag):
        with torch.no_grad(): r = score(m(vA, vs))
        print(f'{tag}: raw {score(vA)[0]:.3f} dB lfc {score(vA)[1]:.3e} | DCT {score(vD)[0]:.3f} / {score(vD)[1]:.3e} | net {r[0]:.3f} / {r[1]:.3e}', flush=True)
        return r
    report('start'); t0 = time.time()
    for it in range(1, a.steps + 1):
        xs, ys = [], []
        for _ in range(16):
            i, o = pairs[rng.integers(4)]
            y = int(rng.integers(0, H - p) // 2 * 2); x = int(rng.integers(0, XH - p - 16) // 2 * 2)
            u, v = im[i][y:y + p, x:x + p], im[o][y:y + p, x:x + p]
            k = int(rng.integers(4)); u, v = np.rot90(u, k), np.rot90(v, k)
            if rng.random() < .5: u, v = u[:, ::-1], v[:, ::-1]
            xs.append(t(u)); ys.append(t(v))
        x = torch.stack(xs).to(dev); y = torch.stack(ys).to(dev)
        out = m(x, torch.full((16, 1, p, p), sig, device=dev))
        loss = F.mse_loss(out, y) + a.lfc * F.mse_loss(lf_chroma(out), lf_chroma(y))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 1000 == 0:
            report(f'step {it} ({time.time() - t0:.0f} s)')
            torch.save({'state': m.state_dict(), 'ch': 24, 'layers': 6, 'packed': 2, 'step': it}, a.out)

if __name__ == '__main__': main()

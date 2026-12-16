# SPDX-License-Identifier: Apache-2.0
"""Train / score the MFSR tile alignment refinement network (AlignNet).

Input: 2 x 24 x 24 (reference grey patch, frame grey patch at ref + coarse flow), normalised by the
reference patch's mean and contrast. Output: residual flow (dx, dy) in sensor px. Applied iteratively at
inference (re-sample the frame patch at the refined flow, run again).

Small and hand-writable as a Vulkan compute shader: 5 convs (3x3) + one 2-output dense layer, ReLU.

usage: train.py train TRAIN.npz TEST.npz OUT.pt [--epochs 40]
       train.py score TEST.npz OUT.pt
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn as nn

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'


def normalise(x):
    """x (N, 2, P, P) -> zero mean / unit contrast of the reference patch, same transform on both."""
    m = x[:, :1].mean((2, 3), keepdims=True)
    s = x[:, :1].std((2, 3), keepdims=True) + 1e-3
    return (x - m) / s


class AlignNet(nn.Module):
    def __init__(self, c=(24, 32, 48)):
        super().__init__()
        a, b, d = c
        self.f = nn.Sequential(
            nn.Conv2d(2, a, 3, padding=1), nn.ReLU(),          # 24
            nn.Conv2d(a, a, 3, padding=1), nn.ReLU(),
            nn.Conv2d(a, b, 3, stride=2, padding=1), nn.ReLU(),  # 12
            nn.Conv2d(b, b, 3, padding=1), nn.ReLU(),
            nn.Conv2d(b, d, 3, stride=2, padding=1), nn.ReLU(),  # 6
        )
        self.head = nn.Linear(d * 36, 2)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


class AlignNetV2(nn.Module):
    """40 x 40 input (12 px context), outputs (dx, dy, log b): b = Laplace scale of its own error (confidence)."""
    def __init__(self, c=(24, 32, 48, 64)):
        super().__init__()
        a, b, d, e = c
        self.f = nn.Sequential(
            nn.Conv2d(2, a, 3, padding=1), nn.ReLU(),            # 40
            nn.Conv2d(a, a, 3, padding=1), nn.ReLU(),
            nn.Conv2d(a, b, 3, stride=2, padding=1), nn.ReLU(),  # 20
            nn.Conv2d(b, b, 3, padding=1), nn.ReLU(),
            nn.Conv2d(b, d, 3, stride=2, padding=1), nn.ReLU(),  # 10
            nn.Conv2d(d, d, 3, padding=1), nn.ReLU(),
            nn.Conv2d(d, e, 3, stride=2, padding=1), nn.ReLU(),  # 5
        )
        self.head = nn.Linear(e * 25, 3)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


class AlignNetS(nn.Module):
    """Student (2026-12-05): v2's input / output (40 x 40, dx dy log b) at ~1/16 of its cost (1.2 M MAC per tile):
    the first conv already strides 2, narrow channels, same 5 x 5 head."""
    def __init__(self, c=(8, 16, 24)):
        super().__init__()
        a, b, d = c
        self.f = nn.Sequential(
            nn.Conv2d(2, a, 3, stride=2, padding=1), nn.ReLU(),  # 20
            nn.Conv2d(a, b, 3, padding=1), nn.ReLU(),
            nn.Conv2d(b, b, 3, stride=2, padding=1), nn.ReLU(),  # 10
            nn.Conv2d(b, b, 3, padding=1), nn.ReLU(),
            nn.Conv2d(b, d, 3, stride=2, padding=1), nn.ReLU(),  # 5
            nn.Conv2d(d, d, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Linear(d * 25, 3)

    def forward(self, x):
        return self.head(self.f(x).flatten(1))


def make(arch):
    return AlignNetV2() if arch == 'v2' else AlignNetS() if arch == 's1' else AlignNet()


def load_net(path):
    sd = torch.load(path, map_location=DEV)
    arch = ('s1' if sd['f.0.weight'].shape[0] == 8 else 'v2') if sd['head.weight'].shape[0] == 3 else 'v1'
    net = make(arch).to(DEV); net.load_state_dict(sd); net.eval()
    return net


def load(path, frac=1.0, seed=0):
    """Low-memory load (8 GB Macs): x.npy is unpacked once next to the npz and memory-mapped, an optional random
    subset is normalised in chunks and kept as float16 (the float32 copy of the whole set peaked ~9 GB)."""
    import zipfile
    d = np.load(path); y, cat = d['y'], d['cat']
    xf = path[:-4] + '.x.npy'
    if not os.path.exists(xf):
        with zipfile.ZipFile(path) as z, z.open('x.npy') as src, open(xf + '.tmp', 'wb') as dst:
            while True:
                b = src.read(1 << 24)
                if not b: break
                dst.write(b)
        os.replace(xf + '.tmp', xf)
    xm = np.load(xf, mmap_mode='r')
    idx = np.arange(len(xm))
    if frac < 1.0: idx = np.sort(np.random.default_rng(seed).choice(len(xm), int(len(xm) * frac), replace=False))
    out = np.empty((len(idx),) + xm.shape[1:], np.float16)
    for i in range(0, len(idx), 8192):
        j = idx[i:i + 8192]; out[i:i + len(j)] = normalise(np.asarray(xm[j], np.float32))
    return out, y[idx], cat[idx]


def epe(p, y):
    return np.linalg.norm(p - y, axis=1)


def report(tag, err, cat):
    cats = sorted(set(cat))
    worst = sorted(((err[cat == c].mean(), c) for c in cats), reverse=True)[:4]
    print(f'{tag}: mean {err.mean():.4f}  median {np.median(err):.4f}  p95 {np.percentile(err, 95):.4f}  '
          f'worst {", ".join(f"{c} {v:.3f}" for v, c in worst)}', flush=True)


def predict(net, x, bs=4096):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            out.append(net(torch.from_numpy(np.ascontiguousarray(x[i:i + bs])).to(DEV).float()).cpu().numpy())
    return np.concatenate(out)


def lk_baseline(x, iters=5):
    """Iterative Lucas-Kanade on the normalised patches (inverse compositional, whole patch, bilinear)."""
    from scipy.ndimage import map_coordinates, sobel
    out = np.zeros((len(x), 2), np.float32)
    P = x.shape[-1]
    yy, xx = np.mgrid[0:P, 0:P].astype(np.float32)
    for n in range(len(x)):
        r, m = x[n, 0].astype(np.float64), x[n, 1].astype(np.float64)
        gx, gy = sobel(r, 1) / 8, sobel(r, 0) / 8
        c = (slice(4, -4), slice(4, -4)); ix, iy = gx[c], gy[c]
        A = np.array([[(ix * ix).sum(), (ix * iy).sum()], [(ix * iy).sum(), (iy * iy).sum()]])
        if abs(np.linalg.det(A)) < 1e-9:
            continue
        Ai = np.linalg.inv(A); d = np.zeros(2)
        for _ in range(iters):
            w = map_coordinates(m, [yy + d[1], xx + d[0]], order=1, mode='nearest')
            e = (w - r)[4:-4, 4:-4]
            b = np.array([(ix * e).sum(), (iy * e).sum()])
            d = d - Ai @ b
        out[n] = d
    return out


def train(a):
    x, y, _ = load(a.train, a.frac)
    xt, yt, ct = load(a.test, a.test_frac, 1)
    print(f'train {len(x)}  test {len(xt)}  device {DEV}', flush=True)
    report('test, no refinement', epe(np.zeros_like(yt), yt), ct)
    net = make(a.arch).to(DEV)
    print('params', sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(x) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    N = len(x)
    X = torch.from_numpy(x.astype(np.float16, copy=False)).to(DEV); Y = torch.from_numpy(y).to(DEV)   # fp16 on device (MPS buffer cap)
    del x
    for ep in range(a.epochs):
        net.train(); t0 = time.time(); perm = torch.randperm(N, device=DEV); tot = 0.0
        for i in range(0, N - a.bs + 1, a.bs):
            idx = perm[i:i + a.bs]; xb = X[idx].float()
            if True:   # augmentation: random 90-degree rotations / flips (flow transforms with them)
                k = np.random.randint(4); fl = np.random.rand() < 0.5
                yb = Y[idx].clone()
                if fl: xb = xb.flip(3); yb[:, 0] = -yb[:, 0]
                for _ in range(k): xb = xb.rot90(1, (2, 3)); yb = torch.stack([yb[:, 1], -yb[:, 0]], 1)
            out = net(xb)
            err = (out[:, :2] - yb).norm(dim=1)
            if out.shape[1] == 3:   # Laplace NLL on the EPE: |e| / b + log b (b = exp(s)), EPE term keeps it honest
                sb = out[:, 2].clamp(-6, 3)
                loss = (err * torch.exp(-sb) + sb).mean() + 0.5 * err.mean()
            else:
                loss = err.mean()   # EPE loss
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if ep % 5 == 4 or ep == a.epochs - 1:
            report(f'ep {ep + 1:3d} train {tot / (N // a.bs):.4f} {time.time() - t0:.0f}s  test', epe(predict(net, xt)[:, :2], yt), ct)
            torch.save(net.state_dict(), a.out)   # survive restarts
    torch.save(net.state_dict(), a.out)


def score(a):
    xt, yt, ct = load(a.test)
    report('no refinement', epe(np.zeros_like(yt), yt), ct)
    sub = slice(0, min(len(xt), 4000))
    report('LK baseline (4000)', epe(lk_baseline(xt[sub]), yt[sub]), ct[sub])
    if a.net:
        net = load_net(a.net)
        report('AlignNet', epe(predict(net, xt)[:, :2], yt), ct)


def main():
    ap = argparse.ArgumentParser(description=__doc__); sp = ap.add_subparsers(dest='cmd', required=True)
    t = sp.add_parser('train'); t.add_argument('train'); t.add_argument('test'); t.add_argument('out')
    t.add_argument('--epochs', type=int, default=40); t.add_argument('--arch', default='v1'); t.add_argument('--bs', type=int, default=512)
    t.add_argument('--frac', type=float, default=1.0); t.add_argument('--test-frac', type=float, default=1.0)
    s = sp.add_parser('score'); s.add_argument('test'); s.add_argument('net', nargs='?')
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else score(a)


if __name__ == '__main__':
    sys.exit(main())

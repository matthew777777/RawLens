# SPDX-License-Identifier: Apache-2.0
"""Step 1 (2026-12-09): bias-free in-loop UNet with a per-pixel noise input, trained on Zurich synthetic truth
(gen_pairs_v2.py) + real bursts (self-supervised held-out frame, ~/RawLens-prior/bf/gen_real.sh).

Same topology and ops as UNet2x (NPU-friendly: 3x3 conv + ReLU, stride-2 conv, 2x2 transposed conv, add), but
  - no biases and no input offset: in = 2x2 space-to-depth of sqrt(z) * 4 + 100 sigma. A ReLU net without biases is
    positively homogeneous: UNet(a x, a sigma) = a UNet(x, sigma). In sqrt space a gain change g scales x and the
    noise sigma both by sqrt(g), so the denoising is identical at every brightness / ISO (Mohan et al. 2020).
  - sigma is per pixel: sqrt(0.18 a) x ns, ns = the merge's noise scale where the rejection dropped frames (the
    in-loop map the solver dumps / the pack shader computes), so moving areas are cleaned more, static ones less.
Inputs are the real in-loop z of the production schedule (not the hybrid), so no 'inloop' mixing is needed.
Weights export as 'UNT2' (unet_bin_bf.py): zero biases, same layout; the app reads the version from the magic.

  train_unet_bf.py --scale 2 --pairs DIR --real DIR --init V1.pt --out OUT.pt [--steps 20000]
"""
import argparse, copy, glob, os, sys, time, zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import highpass
from train_dn2 import lf_chroma
from train_unet2x import UNet2x
from selfsup import sample_positions, project


def conv(ci, co, stride=1):
    return nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False)


class UNetBF(nn.Module):
    def __init__(self, c=(24, 48, 64)):
        super().__init__()
        c0, c1, c2 = c
        self.c = c
        self.e0 = nn.Sequential(conv(13, c0), nn.ReLU(), conv(c0, c0), nn.ReLU())
        self.d1 = nn.Sequential(conv(c0, c1, 2), nn.ReLU(), conv(c1, c1), nn.ReLU())
        self.d2 = nn.Sequential(conv(c1, c2, 2), nn.ReLU(), conv(c2, c2), nn.ReLU(), conv(c2, c2), nn.ReLU())
        self.u2 = nn.ConvTranspose2d(c2, c1, 2, stride=2, bias=False)
        self.m1 = nn.Sequential(conv(c1, c1), nn.ReLU())
        self.u1 = nn.ConvTranspose2d(c1, c0, 2, stride=2, bias=False)
        self.m0 = nn.Sequential(conv(c0, c0), nn.ReLU(), conv(c0, 12))

    def forward(self, x, sigma):   # x: B x 3 x H x W sqrt space; sigma: B x 1 x H x W (per pixel)
        xp = F.pixel_unshuffle(x * 4.0, 2)
        sp = F.avg_pool2d(sigma, 2) * 100.0
        f0 = self.e0(torch.cat([xp, sp], 1))
        f1 = self.d1(f0)
        f2 = self.d2(f1)
        g1 = self.m1(self.u2(f2) + f1)
        g0 = self.m0(self.u1(g1) + f0)
        return x + 0.1 * F.pixel_shuffle(g0, 2)


def from_v1(ck):
    """UNet2x checkpoint -> UNetBF (weights kept, biases and the input offset dropped: a warm start)."""
    c = tuple(int(v) for v in ck['c'].split(','))
    m = UNetBF(c)
    st = {k: v for k, v in ck['state'].items() if not k.endswith('.bias')}
    m.load_state_dict(st)
    return m


# ---------------- data ----------------
def load_pairs(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, 'pair_*.meta.npy'))):
        b = f[:-len('.meta.npy')]
        try:
            out.append(dict(z=np.load(b + '.z.npy', mmap_mode='r'), ns=np.load(b + '.ns.npy', mmap_mode='r'),
                            c=np.load(b + '.c.npy', mmap_mode='r'), meta=np.load(f)))
        except Exception as e:
            print('skip', b, e, flush=True)
    return out


def batch_syn(pairs, rng, n, p, dev):
    xs, ys, ss, inf = [], [], [], []
    for _ in range(n):
        q = pairs[rng.integers(len(pairs))]
        S, _, H, W = q['z'].shape
        j = int(rng.integers(S))
        i0 = int(rng.integers(32, H - 32 - p) // 4 * 4); j0 = int(rng.integers(32, W - 32 - p) // 4 * 4)
        a = np.sqrt(np.clip(q['z'][j, :, i0:i0 + p, j0:j0 + p].astype(np.float32), 0, None))
        b = np.sqrt(np.clip(q['c'][i0:i0 + p, j0:j0 + p].astype(np.float32), 0, None)).transpose(2, 0, 1)
        s = np.sqrt(0.18 * float(q['meta'][0])) * q['ns'][j, i0:i0 + p, j0:j0 + p].astype(np.float32)
        inf.append([np.sqrt(0.18 * float(q['meta'][0])), float(q['meta'][1])])
        k = int(rng.integers(4)); flip = rng.random() < 0.5
        def aug(t):
            t = np.rot90(t, k, axes=(-2, -1))
            return t[..., ::-1] if flip else t
        xs.append(np.ascontiguousarray(aug(a))); ys.append(np.ascontiguousarray(aug(b))); ss.append(np.ascontiguousarray(aug(s))[None])
    t = lambda v: torch.from_numpy(np.stack(v).astype(np.float32)).to(dev)
    return t(xs), t(ys), t(ss), torch.tensor(inf, dtype=torch.float32, device=dev)


def npz_mmap(f):
    """np.savez members are stored uncompressed: map them read-only instead of loading (116 tiles = 3 GB in RAM)."""
    out = {}
    with zipfile.ZipFile(f) as z, open(f, 'rb') as fh:
        for i in z.infolist():
            if i.compress_type != zipfile.ZIP_STORED: raise ValueError('compressed npz')
            fh.seek(i.header_offset); hd = fh.read(30)
            fh.seek(i.header_offset + 30 + int.from_bytes(hd[26:28], 'little') + int.from_bytes(hd[28:30], 'little'))
            v = np.lib.format.read_magic(fh)
            shape, fo, dt = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
            out[i.filename[:-4]] = (np.memmap(f, dt, 'r', fh.tell(), shape, 'F' if fo else 'C') if np.prod(shape) > 4096
                                    else np.fromfile(fh, dt, int(np.prod(shape))).reshape(shape))
    return out


def load_tiles(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, '*.npz'))):
        try:
            q = npz_mmap(f)
            h, w, s, LB = [int(v) for v in q['hwsl']]
            D = q['D'].reshape((h + LB - 1) // LB, (w + LB - 1) // LB, 2) if LB and q['D'].size else None
            out.append(dict(name=os.path.basename(f), z=q['z'], ns=q['ns'], meta=q['meta'], raw=q['raw'], A=q['A'], D=D, LB=LB, h=h, w=w, s=s))
        except Exception as e:
            print('skip', f, e, flush=True)
    return out


def real_loss(fwd, r, rng, dev, win=96, which=None):
    """Held-out frame loss (train_ss_unet.real_loss) with the per-pixel noise map. fwd(x_sqrt, a, ns) -> x_sqrt."""
    h, w, s = r['h'], r['w'], r['s']; H, W = s * h, s * w
    i0 = int(rng.integers(8, h - win - 8)) // 2 * 2; j0 = int(rng.integers(8, w - win - 8)) // 2 * 2
    pos, ch = sample_positions(r, win=(i0, i0 + win, j0, j0 + win)); lo, hi = pos.amin((0, 1, 2)), pos.amax((0, 1, 2))
    y = torch.from_numpy(np.ascontiguousarray(r['raw'][i0:i0 + win, j0:j0 + win])).to(dev)
    # one fixed crop size per window: every new tensor shape costs the MPS allocator / graph cache memory (8.5 GB)
    P = (s * win + 48) // 8 * 8
    if P > min(H, W): return None
    x0 = int(min(max(0.5 * float(lo[0] + hi[0]) - P / 2, 0), W - P)) // 2 * 2; y0 = int(min(max(0.5 * float(lo[1] + hi[1]) - P / 2, 0), H - P)) // 2 * 2
    x1, y1, wd, ht = x0 + P, y0 + P, P, P
    pos, ch = pos.to(dev), ch.to(dev)
    k = int(rng.integers(len(r['z']))) if which is None else which
    a = float(r['meta'][k][0])
    zw = torch.from_numpy(r['z'][k][:, y0:y1, x0:x1].astype(np.float32)).to(dev)
    nsw = torch.from_numpy(r['ns'][k][y0:y1, x0:x1].astype(np.float32)).to(dev)
    out = fwd(torch.sqrt(zw.clamp(min=0))[None], a, nsw[None, None])[0].clamp(min=0) ** 2
    p = pos.clone(); p[..., 0] -= x0; p[..., 1] -= y0
    pred, ok = project(out, p, ch, ht, wd)
    with torch.no_grad():
        pz, _ = project(zw, p, ch, ht, wd)
        var = (a * y.clamp(min=0) + a * 0.05).clamp(min=1e-10)
        use = (ok & ((pz - y).abs() < 6 * var.sqrt())).float()
    e = ((pred - y) ** 2 / var).clamp(max=25.0)
    base = ((((pz - y) ** 2 / var).clamp(max=25.0)) * use).sum() / use.sum().clamp(min=1)
    return (e * use).sum() / use.sum().clamp(min=1), base


def real_eval(fwd, tiles, dev, n=4):
    """Geometric mean over tiles of error / error of the untouched z (tile chi2 runs 0.1 .. 12: a plain mean is a
    vote of the few tiles with motion or glare). Returns (ratio, 1.0)."""
    rng = np.random.default_rng(99); lr = []
    with torch.no_grad():
        for r in tiles:
            tot = base = 0.0
            for _ in range(n):
                for k in range(len(r['z'])):
                    v = real_loss(fwd, r, rng, dev, win=128, which=k)
                    if v is None: continue
                    tot += v[0].item(); base += v[1].item()
            if base > 0: lr.append(np.log(max(tot, 1e-6) / base))
    return (float(np.exp(np.mean(lr))) if lr else 1.0), 1.0


def syn_loss(o, y, edge):
    L = y.mean(1, keepdim=True)
    g = (L[..., 1:, 1:] - L[..., :-1, 1:]).abs() + (L[..., 1:, 1:] - L[..., 1:, :-1]).abs()
    g = F.pad(g, (1, 0, 1, 0), mode='replicate'); w = 1 + edge * g / g.mean((2, 3), keepdim=True).clamp_min(1e-4)
    o2, y2 = F.avg_pool2d(o, 2), F.avg_pool2d(y, 2)
    det = (w * (highpass(o) - highpass(y)).abs()).mean() + (F.avg_pool2d(w, 2) * (highpass(o2) - highpass(y2)).abs()).mean()
    return (w * (o - y).abs()).mean() + 2.0 * det + 2.0 * F.l1_loss(lf_chroma(o), lf_chroma(y))


def psnr(o, y):
    return 10 * np.log10(1.0 / max(F.mse_loss(o, y).item(), 1e-12))


def detail_ratio(o, y):
    """fine-scale luma energy out / truth (1 = as sharp as the truth, < 1 = smoothed)."""
    lo, ly = highpass(o.mean(1, keepdim=True)), highpass(y.mean(1, keepdim=True))
    return (lo.square().mean() / ly.square().mean().clamp_min(1e-12)).sqrt().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', type=int, required=True); ap.add_argument('--pairs', required=True)
    ap.add_argument('--real', default=''); ap.add_argument('--init', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--c', default='', help='channels when not from --init, e.g. 24,48,64')
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch', type=int, default=12); ap.add_argument('--patch', type=int, default=128)
    ap.add_argument('--edge', type=float, default=2.0); ap.add_argument('--w_real', type=float, default=0.03)
    ap.add_argument('--real_per_step', type=int, default=4); ap.add_argument('--real_from', type=int, default=4000)
    ap.add_argument('--val', type=int, default=16)
    ap.add_argument('--v1', default='', help='shipped v1 .pt for the printed baseline when --init is a bias-free .pt')
    ap.add_argument('--select', default='real', help="checkpoint rank: 'real' (held-out real frames first) or 'mix'")
    a = ap.parse_args()
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    if dev == 'mps': torch.mps.set_per_process_memory_fraction(0.5)   # fail loudly rather than swap the Mac
    torch.manual_seed(2026)
    v1 = None
    if a.init:
        ck = torch.load(a.init, map_location='cpu')
        m = from_v1(ck) if any(k.endswith('.bias') for k in ck['state']) else UNetBF(tuple(int(v) for v in ck['c'].split(',')))
        if not any(k.endswith('.bias') for k in ck['state']): m.load_state_dict(ck['state'])
        else:   # the v1 model itself = the baseline it must beat
            v1 = UNet2x(tuple(int(v) for v in ck['c'].split(','))); v1.load_state_dict(ck['state']); v1.to(dev).eval()
    else:
        m = UNetBF(tuple(int(v) for v in a.c.split(',')))
    if a.v1:
        ck = torch.load(a.v1, map_location='cpu'); v1 = UNet2x(tuple(int(v) for v in ck['c'].split(','))); v1.load_state_dict(ck['state']); v1.to(dev).eval()
    m.to(dev); ema = copy.deepcopy(m).eval()   # averaged weights: what is validated and saved
    cstr = ','.join(str(v) for v in m.c)
    pairs = load_pairs(a.pairs)
    pairs = [pairs[i] for i in np.random.default_rng(7).permutation(len(pairs))]
    sval, strn = pairs[:a.val], pairs[a.val:]
    vb = [batch_syn(sval, np.random.default_rng(123 + i), 8, 256, dev) for i in range(6)]
    tiles = [t for d in a.real.split(',') if d for t in load_tiles(d)]
    bursts = sorted({t['name'].rsplit('_x', 1)[0] for t in tiles})
    rs = np.random.default_rng(5).permutation(len(bursts))
    vnames = {bursts[i] for i in rs[:max(2, len(bursts) // 5)]} if bursts else set()
    rval = [t for t in tiles if t['name'].rsplit('_x', 1)[0] in vnames]; rtr = [t for t in tiles if t not in rval]
    print(f'scale {a.scale}: {len(strn)} train / {len(sval)} val synthetic pairs, {len(rtr)} / {len(rval)} real tiles '
          f'(val bursts {sorted(vnames)}), params {sum(p.numel() for p in m.parameters())}, {dev}', flush=True)

    fwd_bf = lambda mm: (lambda x, aa, ns: mm(x, torch.sqrt(torch.tensor(0.18 * aa, device=x.device)) * ns))
    def v1_ss(nb):   # the app's hand factor for the v1 networks (lkrl_solver UnetSigmaScale)
        if a.scale == 1: return 1.2
        t = min(max((nb - 2e-6) / 6e-6, 0.0), 1.0); t = t * t * (3 - 2 * t); return 0.5 + 0.3 * t
    fwd_v1 = (lambda x, aa, ns: v1(x, torch.full_like(ns, float(np.sqrt(0.18 * aa)) * v1_ss(aa * 0.05)))) if v1 is not None else None   # real: b ~ 0.05 a

    def syn_eval(f):
        with torch.no_grad():
            r = [(psnr(f(x, s, i), y), detail_ratio(f(x, s, i), y)) for x, y, s, i in vb]
        return np.array(r).mean(0)
    with torch.no_grad():
        s_in = syn_eval(lambda x, s, i: x)
        print(f'val synthetic: in-loop z {s_in[0]:.2f} dB (detail {s_in[1]:.3f})', flush=True)
        if v1 is not None:
            # v1 sees a constant sigma (the app's factor), as it runs today
            def f1(x, s, i):   # constant sigma x the app's factor, per sample
                sc = torch.tensor([float(i[b, 0]) * v1_ss(float(i[b, 1])) for b in range(len(i))], device=x.device)
                return v1(x, torch.ones_like(s) * sc.view(-1, 1, 1, 1))
            s_v1 = syn_eval(f1)
            print(f'val synthetic: v1 shipped {s_v1[0]:.2f} dB (detail {s_v1[1]:.3f})', flush=True)
            if rval:
                r_v1 = real_eval(fwd_v1, rval, dev)
                print(f'val real: v1 shipped {r_v1[0]:.4f} (z alone {r_v1[1]:.4f})', flush=True)
        s0 = syn_eval(lambda x, s, i: m(x, s)); print(f'val synthetic: bias-free start {s0[0]:.2f} dB (detail {s0[1]:.3f})', flush=True)
        r0 = real_eval(fwd_bf(m), rval, dev) if rval else (0.0, 0.0)
        if rval: print(f'val real: bias-free start {r0[0]:.4f}', flush=True)
    opt = torch.optim.Adam(m.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.03)
    rng = np.random.default_rng(0); t0 = time.time(); best = -1e9; acc = np.zeros(2)
    for it in range(1, a.steps + 1):
        x, y, s, _ = batch_syn(strn, rng, a.batch, a.patch, dev)
        loss_s = syn_loss(m(x, s), y, a.edge)
        loss_r = torch.zeros((), device=dev)
        if rtr and it >= a.real_from:
            nr = 0
            for _ in range(a.real_per_step):
                v = real_loss(fwd_bf(m), rtr[rng.integers(len(rtr))], rng, dev)
                if v is None: continue
                loss_r = loss_r + v[0] / v[1].clamp(min=0.05); nr += 1
            loss_r = loss_r / max(nr, 1)
        loss = loss_s + a.w_real * loss_r
        opt.zero_grad(); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(gn)): opt.zero_grad(); sched.step(); continue
        opt.step(); sched.step()
        with torch.no_grad():
            d = min(0.999, it / (it + 10.0))
            for pe, pm in zip(ema.parameters(), m.parameters()): pe.lerp_(pm, 1 - d)
        acc += [loss_s.item(), loss_r.item()]
        if it % 200 == 0 and dev == 'mps': torch.mps.empty_cache()
        if it % 1000 == 0 or it == a.steps:
            with torch.no_grad():
                sv = syn_eval(lambda x, s, i: ema(x, s))
                rv = real_eval(fwd_bf(ema), rval, dev) if rval else (0.0, 0.0)
            # rank: synthetic dB, minus real held-out error (relative, 1 % = 0.1 dB) once real data is in
            score = sv[0] - (10.0 * (rv[0] / r0[0] - 1.0) if rval and r0[0] > 0 else 0.0)
            if a.select == 'real' and rval and r0[0] > 0: score = -100.0 * (rv[0] / r0[0] - 1.0) + 0.1 * sv[0]   # real first, 1 dB syn = 0.1 % real
            tag = ''
            if score > best:
                best = score; tag = ' *saved'
                torch.save({'state': {k: v.cpu() for k, v in ema.state_dict().items()}, 'c': cstr, 'step': it, 'bf': 1}, a.out)
            print(f'step {it} loss syn {acc[0] / 1000:.5f} real {acc[1] / 1000:.4f} | val syn {sv[0]:.2f} dB detail {sv[1]:.3f}'
                  + (f' | real {rv[0]:.4f} (start {r0[0]:.4f})' if rval else '') + f' | {time.time() - t0:.0f} s{tag}', flush=True)
            acc[:] = 0
    # gain equivariance check (float): UNet(g x, g s) == g UNet(x, s)
    m.eval(); x, y, s, _ = vb[0]
    with torch.no_grad():
        for g in (0.5, 2.0):
            e = ((m(g * x, g * s) - g * m(x, s)).abs().max() / (g * m(x, s)).abs().max()).item()
            print(f'equivariance x{g}: max rel err {e:.2e}', flush=True)
    print('TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()

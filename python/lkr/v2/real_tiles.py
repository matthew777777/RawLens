# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Real-burst tiles for LK-R Lite v2: load the v2 hook's per-tile dumps (lkrv2_full_run with LKRV2_DUMP_DIR=DIR and
--holdout k) and measure them against the synthetic training bursts.

Per tile (prefix DIR/tile_X_Y): -v2in.txt (h w s K a b wlevel m fieldmode / exposures), -v2y.f32 (K,h,w) graph input,
-v2p0.f32 (K,6), -v2z0.f32 (3,sh,sw) seed after seedAvg, -v2fld.f32 (K,nby,nbx,2) optional, -v2x.f32 / -v2p.f32 the
GPU result, -holdout-raw.f32 (h,w), -holdout-affine.f32 (6), -holdout-local.f32 (nby,nbx,2) optional.

  python real_tiles.py stats DIR [DIR ...]      noise vs level from the held-out frame, residual correlation, banding
  python real_tiles.py score A B DIR [DIR ...]  hold-out rms / noise with one fixed reference noise model
  python real_tiles.py train SRC.pt DST --train DIR,DIR.. --val DIR,DIR..   self-supervised fine-tune (Noise2Noise on
      the held-out frame: loss = |y_hold - D B W x|^2 / burst noise, its motion refined on x first, so a misaligned
      target does not reward blur); x from the full unrolled LiteV2 on random 16-aligned crops of the real tiles
"""
import argparse
import glob
import math
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import torch

from ops_v2 import OpsV2


def load(prefix):
    t = open(prefix + '-v2in.txt').read().split('\n')
    h, w, s, K = (int(v) for v in t[0].split()[:4])
    a, b, wlevel, m = (float(v) for v in t[0].split()[4:8])
    fmode = int(t[0].split()[8])
    e = [float(v) for v in t[1].split()]
    rd = lambda tag, shape: torch.from_numpy(np.fromfile(f'{prefix}-{tag}.f32', '<f4').reshape(shape).astype(np.float64))
    nby, nbx = (h + 15) // 16, (w + 15) // 16
    d = dict(prefix=prefix, h=h, w=w, s=s, K=K, a=a, b=b, wlevel=wlevel, m=m, gain=torch.tensor(e, dtype=torch.float64),
             y=rd('v2y', (K, h, w)), p0=rd('v2p0', (K, 6)), z0=rd('v2z0', (3, s * h, s * w)), x=rd('v2x', (3, s * h, s * w)),
             p=rd('v2p', (K, 6)))
    d['field'] = rd('v2fld', (K, nby, nbx, 2)) if fmode and os.path.exists(prefix + '-v2fld.f32') else None
    if os.path.exists(prefix + '-holdout-raw.f32'):
        d['hy'] = rd('holdout-raw', (h, w))
        d['hp'] = rd('holdout-affine', (1, 6))
        d['hfield'] = rd('holdout-local', (1, nby, nbx, 2)) if os.path.exists(prefix + '-holdout-local.f32') else None
    return d


def tiles(dirs):
    out = []
    for dd in dirs:
        out += sorted(f[:-len('-v2in.txt')] for f in glob.glob(os.path.join(dd, '*-v2in.txt')))
    return out


def holdout_pred(d, x=None):
    """The merged image seen by the held-out frame (its affine + front-end field): (h, w) prediction, valid mask."""
    ops = OpsV2(d['h'], d['w'], d['s']).setup(d['hp'], field=d['hfield'])
    f = ops.fwd(d['x'] if x is None else x)[0]
    return f, ops.valid[0] > 0


def stats(dirs):
    """Held-out residual r = y_hold - D B W x: var(r) = true noise + the merge's own error (small where flat), so a
    robust per-level variance is an upper bound of the real temporal noise curve; compared with the tile's a, b."""
    edges = np.geomspace(1e-3, 1.0, 25)
    for dd in dirs:
        acc = [[] for _ in edges]
        corr, band, ab, nt = [], [], [], 0
        for pre in tiles([dd]):
            d = load(pre)
            if 'hy' not in d:
                continue
            nt += 1
            ab.append((d['a'], d['b']))
            f, v = holdout_pred(d)
            y = d['hy']
            ok = v & (y < 0.98) & (f > 0)
            r = (y - f)
            # flat mask: low local gradient of the prediction (merge error small there)
            g = torch.zeros_like(f)
            g[2:-2, 2:-2] = (f[2:-2, 4:] - f[2:-2, :-4]).abs() + (f[4:, 2:-2] - f[:-4, 2:-2]).abs()
            flat = ok & (g < torch.quantile(g[ok], 0.3)) if ok.sum() > 100 else ok
            fl, rl = f[flat].numpy(), r[flat].numpy()
            idx = np.digitize(fl, edges)
            for i in range(len(edges)):
                sel = rl[idx == i]
                if sel.size:
                    acc[i].append(sel)
            # residual spatial correlation (same CFA colour = lag 2) and row / column banding, normalised residual
            sd = torch.sqrt((d['a'] * f.clamp_min(0) + d['b']).clamp_min(1e-12))
            rn = torch.where(ok, r / sd, torch.zeros_like(r))
            mk = ok.double()
            for lag, dim in ((2, 1), (2, 0)):
                a0 = rn.narrow(dim, 0, rn.shape[dim] - lag); a1 = rn.narrow(dim, lag, rn.shape[dim] - lag)
                m0 = mk.narrow(dim, 0, mk.shape[dim] - lag) * mk.narrow(dim, lag, mk.shape[dim] - lag)
                corr.append(float((a0 * a1 * m0).sum() / ((a0 ** 2 * m0).sum() * (a1 ** 2 * m0).sum()).sqrt().clamp_min(1e-12)))
            # banding on the high-passed residual (minus a 33 px box mean): what is left is row / column structure
            import torch.nn.functional as F
            k = 33
            box = lambda t: F.avg_pool2d(t[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
            rh = torch.where(ok, rn - box(rn * mk) / box(mk).clamp_min(1e-6), torch.zeros_like(rn))
            for dim in (1, 0):   # var of row (dim 1 mean) / column means vs white-noise expectation
                n = mk.sum(dim).clamp_min(1)
                mu = (rh * mk).sum(dim) / n
                vv = (rh ** 2 * mk).sum() / mk.sum()
                band.append(float((mu ** 2 * n).mean() / vv))
        if not nt:
            print(dd, 'no hold-out tiles'); continue
        lv, var = [], []
        for i in range(1, len(edges)):
            if not acc[i]:
                continue
            q = np.concatenate(acc[i])
            if q.size < 400:
                continue
            mad = np.median(np.abs(q - np.median(q))) * 1.4826
            lv.append(math.sqrt(edges[i - 1] * edges[i])); var.append(mad ** 2)
        lv, var = np.array(lv), np.array(var)
        A = np.stack([lv, np.ones_like(lv)], 1)
        wts = 1 / var
        sol = np.linalg.lstsq(A * wts[:, None], var * wts, rcond=None)[0]
        a_t, b_t = np.median([q[0] for q in ab]), np.median([q[1] for q in ab])
        print(f'== {dd}  tiles {nt}  tile fit a {a_t:.3g} b {b_t:.3g}  hold-out fit a {sol[0]:.3g} b {sol[1]:.3g}')
        print('   level   var(meas)   var(tile a,b)  ratio')
        for l_, v_ in zip(lv, var):
            vt = a_t * l_ + b_t
            print(f'   {l_:.4f}  {v_:.3e}   {vt:.3e}     {v_ / vt:.2f}')
        c = np.array(corr).reshape(-1, 2); bd = np.array(band).reshape(-1, 2)
        print(f'   lag-2 corr horiz {np.median(c[:, 0]):+.3f} vert {np.median(c[:, 1]):+.3f}   '
              f'high-passed row-mean var / white {np.median(bd[:, 0]):.2f}  col-mean var / white {np.median(bd[:, 1]):.2f}  (white = 1)')


def score(dirs, a_ref, b_ref):
    """Hold-out residual / noise with ONE reference noise model for all runs (Lite's own score uses each run's fit)."""
    for dd in dirs:
        num = den = 0.0
        for pre in tiles([dd]):
            d = load(pre)
            if 'hy' not in d:
                continue
            f, v = holdout_pred(d)
            ok = v & (d['hy'] < 0.98) & (f > 0)
            r2 = (d['hy'] - f) ** 2 / (a_ref * f.clamp_min(0) + b_ref)
            num += float(r2[ok].sum()); den += float(ok.sum())
        print(f'{dd}: hold-out rms / noise(a {a_ref:.3g}, b {b_ref:.3g}) = {math.sqrt(num / max(den, 1)):.4f}')


def noise_ref(dd):
    """Per-burst reference noise (a, b) from the held-out residual on flat areas (stats), cached in DIR/noise_ref.txt."""
    fn = os.path.join(dd, 'noise_ref.txt')
    if os.path.exists(fn):
        return tuple(float(v) for v in open(fn).read().split())
    edges = np.geomspace(1e-3, 1.0, 25)
    acc = [[] for _ in edges]
    for pre in tiles([dd]):
        d = load(pre)
        if 'hy' not in d:
            continue
        f, v = holdout_pred(d)
        ok = v & (d['hy'] < 0.98) & (f > 0)
        g = torch.zeros_like(f)
        g[2:-2, 2:-2] = (f[2:-2, 4:] - f[2:-2, :-4]).abs() + (f[4:, 2:-2] - f[:-4, 2:-2]).abs()
        if ok.sum() < 100:
            continue
        flat = ok & (g < torch.quantile(g[ok], 0.3))
        fl, rl = f[flat].numpy(), (d['hy'] - f)[flat].numpy()
        idx = np.digitize(fl, edges)
        for i in range(len(edges)):
            if (idx == i).any():
                acc[i].append(rl[idx == i])
    lv, var = [], []
    for i in range(1, len(edges)):
        if acc[i] and sum(q.size for q in acc[i]) >= 400:
            q = np.concatenate(acc[i])
            lv.append(math.sqrt(edges[i - 1] * edges[i])); var.append((np.median(np.abs(q - np.median(q))) * 1.4826) ** 2)
    lv, var = np.array(lv), np.array(var)
    A = np.stack([lv, np.ones_like(lv)], 1) / var[:, None]
    a_, b_ = np.linalg.lstsq(A, np.ones_like(var), rcond=None)[0]
    a_, b_ = max(float(a_), 1e-7), max(float(b_), 1e-8)
    open(fn, 'w').write(f'{a_:.6g} {b_:.6g}\n')
    return a_, b_


class RealCrops:
    """Random 16-aligned LR crops of dumped real tiles (memory-mapped: only the crop is read)."""

    def __init__(self, dirs, c=128, seed=0):
        self.items = []
        for dd in dirs:
            ab = noise_ref(dd)
            self.items += [(pre, ab) for pre in tiles([dd]) if os.path.exists(pre + '-holdout-raw.f32')]
        self.c, self.rng = c, np.random.default_rng(seed)
        print(f'real crops: {len(self.items)} tiles from {len(dirs)} bursts', flush=True)

    def get(self, i=None, off=None):
        pre, (ar, br) = self.items[self.rng.integers(len(self.items)) if i is None else i]
        t = open(pre + '-v2in.txt').read().split('\n')
        h, w, s, K = (int(v) for v in t[0].split()[:4])
        a, b, wlevel = (float(v) for v in t[0].split()[4:7])
        fmode = int(t[0].split()[8])
        gain = torch.tensor([float(v) for v in t[1].split()])
        c = min(self.c, h, w) // 16 * 16
        if off is None:
            oy = int(self.rng.integers((h - c) // 16 + 1)) * 16; ox = int(self.rng.integers((w - c) // 16 + 1)) * 16
        else:
            oy, ox = off
        mm = lambda tag, shape: np.memmap(f'{pre}-{tag}.f32', '<f4', 'r', shape=shape)
        T = lambda q: torch.from_numpy(np.ascontiguousarray(q)).float()
        y = T(mm('v2y', (K, h, w))[:, oy:oy + c, ox:ox + c])
        z0 = T(mm('v2z0', (3, s * h, s * w))[:, s * oy:s * (oy + c), s * ox:s * (ox + c)])
        def shift(p):   # r = A u + t in full-tile coords -> crop coords (frame and reference cropped alike)
            p = p.clone()
            p[:, 2] += p[:, 0] * ox + p[:, 1] * oy - ox
            p[:, 5] += p[:, 3] * ox + p[:, 4] * oy - oy
            return p
        p0 = shift(T(mm('v2p0', (K, 6))))
        nby, nbx = (h + 15) // 16, (w + 15) // 16
        crop_f = lambda q: T(q[:, oy // 16:(oy + c) // 16, ox // 16:(ox + c) // 16])
        field = crop_f(mm('v2fld', (K, nby, nbx, 2))) if fmode and os.path.exists(pre + '-v2fld.f32') else None
        hy = T(mm('holdout-raw', (h, w))[oy:oy + c, ox:ox + c])
        hp = shift(T(mm('holdout-affine', (1, 6))))
        hf = crop_f(mm('holdout-local', (1, nby, nbx, 2))) if os.path.exists(pre + '-holdout-local.f32') else None
        return dict(y=y, p0=p0, z0=z0, field=field, a=a, b=b, level=wlevel, gain=gain, s=s, hy=hy, hp=hp, hf=hf,
                    ar=ar, br=br, c=c)


def holdout_loss(x, cr, refine=3, border=8, luma=False):
    """Noise-normalised squared residual of the held-out frame (expected value 1 + error^2 / noise), its affine
    refined on x.detach() first (Gauss-Newton, LK on the merged image)."""
    from ops_v2 import gn_step
    c, s = cr['c'], cr['s']
    hp = cr['hp'].double()
    xd = x.detach().double()
    hy = cr['hy'].double()
    hf = None if cr['hf'] is None else cr['hf'].double()
    ops = OpsV2(c, c, s)
    for _ in range(refine):
        ops.setup(hp, field=hf)
        f = ops.fwd(xd)[0]
        ok = (ops.valid[0] > 0) & (hy < 0.98)
        sw = (ok.double() / (cr['ar'] * f.clamp_min(0) + cr['br'])).sqrt().reshape(1, -1)
        rr = (f - hy * ops.valid[0]).reshape(1, -1)
        J = ops.jacobian(xd)
        hp = hp - gn_step(J * sw[..., None], rr * sw, ridge=1e-6)
    ops = OpsV2(c, c, s, dtype=x.dtype).setup(hp.to(x.dtype), field=None if hf is None else hf.to(x.dtype))
    f = ops.fwd(x)[0]
    hyx = cr['hy'].to(x.dtype)
    ok = (ops.valid[0] > 0) & (hyx < 0.98) & (f.detach() > 0)
    ok[:border] = False; ok[-border:] = False; ok[:, :border] = False; ok[:, -border:] = False
    var = cr['ar'] * f.detach().clamp_min(0) + cr['br']
    if luma:   # 2x2 Bayer quad sums: brightness only (chroma is left to the teacher, see train --luma-n2n)
        import torch.nn.functional as F
        q = lambda t: F.avg_pool2d(t[None, None], 2)[0, 0] * 4
        okq = F.avg_pool2d(ok.to(x.dtype)[None, None], 2)[0, 0] > 0.999
        r2 = (q(hyx) - q(f)) ** 2 / q(var)
        return r2.clamp(max=16.0)[okq].mean(), int(okq.sum())
    r2 = (hyx - f) ** 2 / var
    # outliers (motion the held-out frame has and the merge must not follow, occlusions): no gradient past 4 sigma
    r2 = r2.clamp(max=16.0)
    return r2[ok].mean(), int(ok.sum())


def _blur(q, sig):
    """Separable Gaussian blur of (C, H, W), reflect padding."""
    import torch.nn.functional as F
    r = max(1, int(3 * sig))
    t = torch.arange(-r, r + 1, dtype=q.dtype)
    k = torch.exp(-0.5 * (t / sig) ** 2); k = k / k.sum()
    C = q.shape[0]
    q = F.pad(q[None], (r, r, 0, 0), mode='reflect')
    q = F.conv2d(q, k.view(1, 1, 1, -1).expand(C, 1, 1, -1), groups=C)
    q = F.pad(q, (0, 0, r, r), mode='reflect')
    return F.conv2d(q, k.view(1, 1, -1, 1).expand(C, 1, -1, 1), groups=C)[0]


def noise_penalty(x, cr, sig=1.5, flat_q=0.4, border=16):
    """Leftover noise in flat areas (no ground truth on real crops): high-pass energy of the output where the
    smoothed luma is flat, in units of the burst's input noise variance at that level. Returns (luma, chroma)."""
    L = x.mean(0, keepdim=True)
    C = torch.stack([x[0] - x[1], x[2] - x[1]])
    with torch.no_grad():
        Ls = _blur(L, 3.0)[0]
        g = torch.zeros_like(Ls)
        g[1:-1, 1:-1] = (Ls[1:-1, 2:] - Ls[1:-1, :-2]).abs() + (Ls[2:, 1:-1] - Ls[:-2, 1:-1]).abs()
        inner = torch.zeros_like(g, dtype=torch.bool); inner[border:-border, border:-border] = True
        flat = inner & (g <= torch.quantile(g[inner], flat_q))
        var = cr['ar'] * Ls.clamp_min(0) + cr['br']
    hl = (L - _blur(L, sig))[0] ** 2 / var
    hc = ((C - _blur(C, sig)) ** 2).sum(0) / var
    return hl[flat].mean(), hc[flat].mean()


def train(a):
    import json
    import shutil
    from lite_model import LiteV2
    run = os.path.dirname(a.src)
    meta = json.load(open(os.path.join(run, 'meta.json')))
    m = LiteV2(meta['schedule'], meta['width'], meta['levels'], censor=bool(meta.get('censor', False)),
               lk_robust=float(meta.get('lk_robust', 0.0)), lowlock=int(meta.get('lowlock', 0)), rej=int(meta.get('rej', 0)),
               field_ridge=float(meta.get('field_ridge', 0.1)), field_max=float(meta.get('field_max', 1.0)))
    m.load_state_dict(torch.load(a.src, map_location='cpu')['model'])
    if a.schedule:
        m2 = LiteV2(a.schedule, meta['width'], meta['levels'], censor=bool(meta.get('censor', False)),
                    lk_robust=float(meta.get('lk_robust', 0.0)), lowlock=int(meta.get('lowlock', 0)), rej=int(meta.get('rej', 0)))
        m2.load_state_dict(m.state_dict(), strict=False); m = m2; meta['schedule'] = a.schedule
    params = [q for n_, q in m.named_parameters() if a.what == 'all' or n_.startswith('prior.')]
    teacher = None
    if a.distill_c > 0:   # frozen copy of the source model: chroma target (its synthetic-trained colour denoise)
        import copy
        teacher = copy.deepcopy(m).eval()
        for q in teacher.parameters():
            q.requires_grad_(False)
    opt = torch.optim.Adam(params, lr=a.lr)
    tr = RealCrops(a.train.split(','), a.crop, seed=1)
    va = RealCrops(a.val.split(','), a.crop, seed=2)
    vset = [(i, (int(va.rng.integers(0, 2)) * 16 * 4, int(va.rng.integers(0, 2)) * 16 * 4)) for i in range(0, len(va.items), max(1, len(va.items) // a.val_n))][:a.val_n]
    os.makedirs(a.dst, exist_ok=True)
    def run_crop(cr, grad):
        with torch.set_grad_enabled(grad):
            x = m(cr['y'], cr['p0'], cr['z0'], cr['s'], cr['a'], cr['b'], (1, 0, 0), (cr['y'] < 1).float(), use_prior=True,
                        level=cr['level'], gain=cr['gain'], field=cr['field'])
        return x
    def validate():
        m.eval()
        num = den = pl = pc = 0.0
        with torch.no_grad():
            for i, off in vset:
                cr = va.get(i, off)
                x = run_crop(cr, False)
                l_, n_ = holdout_loss(x, cr, luma=a.luma_n2n)
                q1, q2 = noise_penalty(x, cr)
                num += float(l_) * n_; den += n_; pl += float(q1); pc += float(q2)
        m.train()
        n = max(len(vset), 1)
        ho, pl, pc = num / max(den, 1), pl / n, pc / n
        return ho + a.pen_l * pl + a.pen_c * pc, math.sqrt(ho), pl, pc
    best, ho0, pl0, pc0 = validate()
    print(f'step 0 val total {best:.5f} hold-out rms {ho0:.5f} flat noise luma {pl0:.4f} chroma {pc0:.4f}', flush=True)
    import time
    t0 = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad()
        tot = 0.0
        for _ in range(a.batch):
            cr = tr.get()
            x = run_crop(cr, True)
            l_, _ = holdout_loss(x, cr, luma=a.luma_n2n)
            if teacher is not None:
                with torch.no_grad():
                    xt = teacher(cr['y'], cr['p0'], cr['z0'], cr['s'], cr['a'], cr['b'], (1, 0, 0), (cr['y'] < 1).float(),
                                 use_prior=True, level=cr['level'], gain=cr['gain'], field=cr['field'])
                ch = lambda t: torch.stack([t[0] - t[1], t[2] - t[1]])
                vv = cr['ar'] * xt.mean(0).clamp_min(0) + cr['br']
                l_ = l_ + a.distill_c * ((ch(x) - ch(xt)) ** 2 / vv).mean()
            if a.pen_l > 0 or a.pen_c > 0:
                q1, q2 = noise_penalty(x, cr)
                l_ = l_ + a.pen_l * q1 + a.pen_c * q2
            (l_ / a.batch).backward()
            tot += float(l_.detach()) / a.batch
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 20 == 0:
            print(f'step {step} loss {tot:.5f} {(time.time() - t0) / step:.2f} s/step', flush=True)
        if step % a.val_every == 0 or step == a.steps:
            v, ho, pl, pc = validate()
            tag = ''
            if v < best:
                best = v; tag = ' best'
                torch.save({'model': m.state_dict()}, os.path.join(a.dst, 'last.pt'))
                meta2 = dict(meta); meta2['selfsup'] = dict(src=a.src, train=a.train, val=a.val, steps=step, lr=a.lr, what=a.what, crop=a.crop,
                                                            pen_l=a.pen_l, pen_c=a.pen_c, luma_n2n=a.luma_n2n, distill_c=a.distill_c, val_total=v, val_rms=ho, val_flat_l=pl, val_flat_c=pc)
                json.dump(meta2, open(os.path.join(a.dst, 'meta.json'), 'w'), indent=1)
            print(f'step {step} val total {v:.5f} hold-out rms {ho:.5f} flat noise luma {pl:.4f} chroma {pc:.4f}{tag}', flush=True)
    if not os.path.exists(os.path.join(a.dst, 'last.pt')):
        print('no improvement over the source model')


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    s1 = sp.add_parser('stats'); s1.add_argument('dirs', nargs='+')
    s2 = sp.add_parser('score'); s2.add_argument('a', type=float); s2.add_argument('b', type=float); s2.add_argument('dirs', nargs='+')
    s3 = sp.add_parser('train'); s3.add_argument('src'); s3.add_argument('dst')
    s3.add_argument('--train', required=True); s3.add_argument('--val', required=True)
    s3.add_argument('--steps', type=int, default=600); s3.add_argument('--batch', type=int, default=4)
    s3.add_argument('--crop', type=int, default=128); s3.add_argument('--lr', type=float, default=5e-5)
    s3.add_argument('--what', default='all', choices=['all', 'prior']); s3.add_argument('--schedule', default='')
    s3.add_argument('--pen-l', type=float, default=0.0, help='flat-area luma noise penalty weight (noise_penalty)')
    s3.add_argument('--pen-c', type=float, default=0.0, help='flat-area chroma noise penalty weight')
    s3.add_argument('--luma-n2n', action='store_true', help='hold-out loss on 2x2 quad sums (brightness only)')
    s3.add_argument('--distill-c', type=float, default=0.0, help='chroma distillation weight towards the frozen source model')
    s3.add_argument('--val-n', type=int, default=24); s3.add_argument('--val-every', type=int, default=100)
    a = ap.parse_args()
    if a.cmd == 'train':
        torch.set_num_threads(4)
        train(a)
    elif a.cmd == 'stats':
        stats(a.dirs)
    elif a.cmd == 'score':
        score(a.dirs, a.a, a.b)


if __name__ == '__main__':
    main()

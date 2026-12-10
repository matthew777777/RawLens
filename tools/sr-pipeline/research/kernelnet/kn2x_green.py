# SPDX-License-Identifier: Apache-2.0
"""KernelNet (q layout, s0 = 2) trained THROUGH the production 2x kernel-regression green (kgreen.py = merge_app / merge_app_ref
replica, CLI-checked at 77-81 dB) against the synthetic 2x truth (research, 2026-12-09). Data = kn2x packs (frames.npy, flows,
r.npy, gt.npy, meta.txt, log.txt). Loss: sqrt-domain L1 + 0.5 gradient L1 on green over random 2x output crops.
usage: kn2x_green.py TRAIN_DIR TEST_DIR OUT [--init PT] [--steps N] [--eval-only] [--lr X]"""
import argparse, glob, os, re, time
import numpy as np, torch, torch.nn.functional as F
import kn, kgreen, kcompare, ss2
torch.set_grad_enabled(True)

EPS = 1e-3
sq = lambda x: torch.sqrt(x.clamp_min(0) + EPS)
DEV = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')


class KernelNetB(kn.KernelNet):
    """KernelNet + a blend head (1x1 conv on the head features): a = sigmoid, merge_app mixes kernel green -> interpolated green
    by a (cov.w). Exported after 'head' as 'blend' (weights then bias), so old offsets stay valid."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.blend = torch.nn.Conv2d(16, 1, 1)
        torch.nn.init.zeros_(self.blend.weight); torch.nn.init.constant_(self.blend.bias, -3.0)

    def forward(self, grey, sigma, frames=8, scale=1):
        planes = [grey, sigma, torch.full_like(grey, frames / 8.0)]
        if self.cin > 3: planes.append(torch.full_like(grey, float(scale - 1)))
        x = torch.stack(planes, 0)[None]
        x0 = F.relu(self.c0(x))
        y = F.relu(self.down(x0))
        for i in range(0, 4, 2):
            y = F.relu(y + self.r[i + 1](F.relu(self.r[i](y))))
        y = F.pixel_shuffle(self.up(y), 2)[..., :x0.shape[-2], :x0.shape[-1]]
        hf = F.relu(self.fine(x0) + y)
        h = self.head(hf)[0]
        s1 = self.smax * torch.sigmoid(h[0]) + 0.25; s2 = self.smax * torch.sigmoid(h[1]) + 0.25
        rho = 0.98 * torch.tanh(h[2])
        a = torch.sigmoid(self.blend(hf)[0, 0])
        return torch.stack([s1 * s1, rho * s1 * s2, s2 * s2, a], -1)


def load_b(path):
    sd = torch.load(path, map_location='cpu')
    if sd['c0.weight'].shape[1] < 4:
        w = sd['c0.weight']; sd['c0.weight'] = torch.cat([w, torch.zeros(w.shape[0], 4 - w.shape[1], *w.shape[2:])], 1)
    net = KernelNetB(cin=4, s0=2); missing = net.load_state_dict(sd, strict=False)
    return net


def load(d):
    m = dict(l.split(None, 1) for l in open(f'{d}/meta.txt').read().strip().split('\n'))
    w, h, T, ftx, fty = (int(m[k]) for k in ('w', 'h', 'tile', 'ftx', 'fty'))
    fr = np.load(f'{d}/frames.npy', mmap_mode='r'); K = fr.shape[0]
    flows = np.stack([np.fromfile(f'{d}/flow_{k:02}_{ftx}x{fty}.f32', np.float32).reshape(fty, ftx, 2) for k in range(K - 1)])
    r = np.load(f'{d}/r.npy', mmap_mode='r')
    blur = [float(x) for x in re.findall(r'-> weight ([0-9.]+)', open(f'{d}/log.txt').read())][:K - 1]
    blur += [1.0] * (K - 1 - len(blur))
    wbm = re.search(r'colour-difference reconstruction \[([0-9.]+), ([0-9.]+)\]', open(f'{d}/log.txt').read())
    wb = (float(wbm.group(1)), float(wbm.group(2))) if wbm else (2.0, 1.6666666)
    a = float(m['alpha'].split()[1]); b = float(m['beta'].split()[1])
    gt = np.load(f'{d}/gt.npy', mmap_mode='r')
    # truth green -> frame units: LS gain between the truth (2x2 box = sensor px) at green sites and frame 0's greens
    g = np.asarray(gt[..., 1], np.float32); lr = g.reshape(h, 2, w, 2).mean((1, 3)); f0 = np.asarray(fr[0], np.float32)
    msk = np.zeros((h, w), bool); msk[0::2, 1::2] = True; msk[1::2, 0::2] = True; msk[:8] = msk[-8:] = False; msk[:, :8] = msk[:, -8:] = False
    t, f = lr[msk], f0[msk]; ok = (f < 0.9) & (t > 0)
    gain = float((t[ok] * f[ok]).sum() / max((t[ok] ** 2).sum(), 1e-12))
    return dict(name=os.path.basename(d.rstrip('/')), d=d, wb=wb, w=w, h=h, T=T, K=K, a=a, b=b, gain=gain, blur=blur, flows=flows, fr=fr, r=r, gt=gt)


def truth_classes(s):
    """kcompare.reference rules on the clean truth instead of a burst average: half-res grey (frame units), single-frame noise
    energy from the scene's noise model. Returns (cls, tangent) on the half-res grid (flat 0, edge 1, detail 2, unsure -1)."""
    g = torch.from_numpy(np.asarray(s['gt'][..., 1], np.float32) * s['gain'])
    h2 = g.shape[0] // 4; clean = g[:h2 * 4, :h2 * 4].reshape(h2, 4, h2, 4).mean((1, 3))
    hp = clean - kcompare.gauss_blur(clean, 4.0)
    l1, l2, ang = kcompare.eig2(*kcompare.tensor(hp))
    gen = torch.Generator().manual_seed(7)
    nz = torch.randn(clean.shape, generator=gen) * torch.sqrt(s['a'] * clean.clamp_min(0) + s['b']) / 2
    Tn = kcompare.tensor(nz, 1.0, 4.0); nen = Tn[0] + Tn[2]
    en = l1 + l2; coh = (l1 - l2) / (l1 + l2 + 1e-12)
    cls = torch.full(clean.shape, -1, dtype=torch.long)
    cls[en < 0.5 * nen] = 0; strong = en > 3 * nen
    cls[strong & (coh > 0.6)] = 1; cls[strong & (coh < 0.4)] = 2
    return cls.to(DEV), (ang + np.pi / 2).to(DEV)


def struct_loss(cov, t):
    cv = kcompare.to_half(cov[..., :3], tuple(t['cls'].shape))
    zf, zo, ze = ss2.struct_terms(cv, t['cls'], t['tan'])
    return STRUCT[0] * zf + STRUCT[1] * zo + STRUCT[2] * ze, (float(zf), float(zo), float(ze))


def tensors(s):
    fr = torch.from_numpy(np.asarray(s['fr'], np.float32)).to(DEV)
    r = torch.from_numpy(np.asarray(s['r'], np.float32)).to(DEV)
    cls, tan = truth_classes(s) if STRUCT[0] + STRUCT[1] + STRUCT[2] > 0 else (None, None)
    return dict(cls=cls, tan=tan, fr=fr, flows=[torch.from_numpy(f).to(DEV) for f in s['flows']], r=[x for x in r], cover=r.sum(0),
                beta=kgreen.luma_frame_weights(s['K']), cdf=[kgreen.colour_diff(fr[k], s['wb']) for k in range(s['K'])],
                floors=kgreen.floor_cells(s['flows'], s['T'], (s['h'] // 2 + 1) // 2, (s['w'] // 2 + 1) // 2, coverage=r.sum(0)) if FLOOR else None)


def net_cov(net, t, s):
    g = kn.half_grey(t['fr'][0]); sc = g.mean().clamp_min(1e-3)
    return net(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(s['a'] * g.clamp_min(0) + s['b']) / torch.sqrt(sc) * 10, s['K'], 2)


def merge(t, s, cov, y0, x0, n):
    if cov.shape[-1] == 4:
        g, _, den = kgreen.merge_green_blend(t['fr'], t['flows'], t['r'], s['blur'], t['beta'], cov, t['cover'], s['T'], s['wb'],
                                             y0=y0, x0=x0, oh=n, ow=n, cdf=t['cdf'], floors=t['floors'])
    else:
        g, _, den = kgreen.merge_green(t['fr'], t['flows'], t['r'], s['blur'], t['beta'], cov, t['cover'], s['T'], y0=y0, x0=x0, oh=n, ow=n)
    return g, den


def truth(s, y0, x0, n):
    return torch.from_numpy(np.asarray(s['gt'][y0:y0 + n, x0:x0 + n, 1], np.float32) * s['gain']).to(DEV)


def zipper(p, g):
    """Zipper excess: per-pixel 2nd differences along x and y beyond the truth's (alternating +-1 px beads along edges),
    weighted by the truth gradient (edges). Night 194618 frame-edge beads = kernel green; this pushes the blend to interp."""
    d2x = lambda x: x[1:-1, :-2] - 2 * x[1:-1, 1:-1] + x[1:-1, 2:]; d2y = lambda x: x[:-2, 1:-1] - 2 * x[1:-1, 1:-1] + x[2:, 1:-1]
    e = (g[1:-1, 2:] - g[1:-1, :-2]).abs() + (g[2:, 1:-1] - g[:-2, 1:-1]).abs()
    w = e / e.mean().clamp_min(1e-6)
    ex = F.relu(d2x(p).abs() - d2x(g).abs()) + F.relu(d2y(p).abs() - d2y(g).abs())
    return (w * ex).mean()


ZIP_W = 0.0
BAND_W = 0.0   # --band: relative spectral error in the beyond-1x band (diag_sr: the SR band production loses)


def _spec(p, g, lo, hi):
    n = min(p.shape); w = torch.hann_window(n, device=p.device)
    w = w[:, None] * w[None]
    P = torch.fft.fft2((p[:n, :n] - p[:n, :n].mean()) * w); G = torch.fft.fft2((g[:n, :n] - g[:n, :n].mean()) * w)
    f = torch.fft.fftfreq(n, device=p.device) * 2; r = torch.sqrt(f[:, None] ** 2 + f[None] ** 2)
    m = (r >= lo) & (r < hi)
    return P[m], G[m]


def band_loss(p, g):
    """|P - G|^2 / |G|^2 over 0.55-0.95 of 2x Nyquist: rewards real beyond-1x detail, charges noise / aliasing there."""
    P, G = _spec(p, g, 0.55, 0.95)
    return (P - G).abs().pow(2).sum() / G.abs().pow(2).sum().clamp_min(1e-12)


TBAND_W = 0.0   # --tband: (1 - coherent SR transfer)^2; rewards real beyond-1x detail, noise left to the L1 term


def tband_loss(p, g):
    P, G = _spec(p, g, 0.55, 0.75)
    t = (P * G.conj()).real.sum() / G.abs().pow(2).sum().clamp_min(1e-12)
    return (1 - t.clamp(max=1.0)) ** 2


WBAND_W = 0.0   # --wband: per-window SR transfer pulled to the Wiener target S/(S+N) (detail only where frames carry it)


def wband_loss(p, g, s, win=124):
    """Per win x win window: coherent transfer T in 0.55-0.75 vs T* = S/(S+N); S = truth band power, N = white input noise
    (variance (a*mean+b)*8/K per output px: K frames x 1/2 green samples spread over 4 output px) through the same window."""
    w1 = torch.hann_window(win, device=p.device); w2 = (w1[:, None] * w1[None]); ww = float((w2 ** 2).sum())
    f = torch.fft.fftfreq(win, device=p.device) * 2; r = torch.sqrt(f[:, None] ** 2 + f[None] ** 2); m = (r >= 0.55) & (r < 0.75)
    nb = int(m.sum()); out = []
    for y in range(0, p.shape[0] - win + 1, win):
        for x in range(0, p.shape[1] - win + 1, win):
            pp, gg = p[y:y + win, x:x + win], g[y:y + win, x:x + win]
            P = torch.fft.fft2((pp - pp.mean()) * w2)[m]; G = torch.fft.fft2((gg - gg.mean()) * w2)[m]
            S = G.abs().pow(2).sum(); v = (s['a'] * gg.mean().clamp_min(0) + s['b']) * 8.0 / s['K']
            ts = (S / (S + v * ww * nb)).detach()
            t = (P * G.conj()).real.sum() / S.clamp_min(1e-12)
            out.append((t - ts) ** 2)
    return torch.stack(out).mean()


def sr_transfer(p, g):
    P, G = _spec(p, g, 0.55, 0.75)
    return float((P * G.conj()).real.sum() / G.abs().pow(2).sum().clamp_min(1e-12))
STRUCT = (0.0, 0.0, 0.0)   # --struct lf,lo,le: ss2.struct_terms on truth-derived classes (flat round, edge axes, edge elongation)
FLOOR = False   # --floor: blend_floor.comp sub-pixel coverage floor in the merge (kgreen.floor_cells)


def loss_fn(p, g, b=4):
    p, g = sq(p)[b:-b, b:-b], sq(g)[b:-b, b:-b]
    l = (p - g).abs().mean()
    gx = lambda x: x[:, 1:] - x[:, :-1]; gy = lambda x: x[1:] - x[:-1]
    l = l + 0.5 * ((gx(p) - gx(g)).abs().mean() + (gy(p) - gy(g)).abs().mean())
    if ZIP_W > 0: l = l + ZIP_W * zipper(p, g)
    return l


def scores(p, g, b=32):
    p, g = p[b:-b, b:-b], g[b:-b, b:-b]
    psnr = 10 * torch.log10(g.max() ** 2 / ((p - g) ** 2).mean())
    lap = lambda x: x[1:-1, 1:-1] * 4 - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
    lg, lp = lap(g), lap(p); m = lg.abs() >= lg.abs().flatten().quantile(0.7)
    return float(psnr), float((lp[m] ** 2).mean() / (lg[m] ** 2).mean()), float(zipper(sq(p), sq(g)) * 1e3), sr_transfer(p, g)


@torch.no_grad()
def evaluate(nets, scenes):
    res = {k: [] for k in nets}
    for s in scenes:
        t = tensors(s); g = truth(s, 0, 0, 2 * s['h'])
        for k, net in nets.items():
            cov = net_cov(net, t, s)
            p, _ = merge(t, s, cov, 0, 0, 2 * s['h'])
            res[k].append(scores(p, g))
        print(s['name'], ' '.join(f'{k} {res[k][-1][0]:.2f}/{res[k][-1][1]:.3f}/z{res[k][-1][2]:.2f}/sr{res[k][-1][3]:.3f}' for k in nets), flush=True)
    for k in nets:
        a = np.array(res[k]); print(f'== {k}: PSNR {a[:, 0].mean():.3f}  detail {a[:, 1].mean():.3f}  zipper {a[:, 2].mean():.3f}  sr {a[:, 3].mean():.3f}', flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('train', help='comma-separated pack dirs'); ap.add_argument('test'); ap.add_argument('out')
    ap.add_argument('--init', default=os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'))
    ap.add_argument('--steps', type=int, default=6000); ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--crop', type=int, default=256); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--blend', action='store_true', help='train the blend head (kernel green -> interpolated green)')
    ap.add_argument('--floor', action='store_true', help='train / evaluate with the sub-pixel coverage floor')
    ap.add_argument('--zip', type=float, default=0.0, help='zipper-excess loss weight (zipper())')
    ap.add_argument('--struct', default='0,0,0', help='lf,lo,le structure regulariser weights (ss2.struct_terms, truth classes)')
    ap.add_argument('--band', type=float, default=0.0, help='SR-band spectral loss weight (band_loss())')
    ap.add_argument('--tband', type=float, default=0.0, help='SR coherent-transfer loss weight (tband_loss())')
    ap.add_argument('--wband', type=float, default=0.0, help='Wiener-target SR transfer loss weight (wband_loss())')
    ap.add_argument('--night-x', type=int, default=1, help='repeat night training scenes this many times')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    global ZIP_W, FLOOR, STRUCT, BAND_W; ZIP_W = a.zip; BAND_W = a.band; global TBAND_W, WBAND_W; TBAND_W = a.tband; WBAND_W = a.wband; FLOOR = a.floor; STRUCT = tuple(float(x) for x in a.struct.split(','))
    test = [load(d) for d in sorted(glob.glob(f'{a.test}/*/'))]
    shipped = kn.load_widened(os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'), cin=4, s0=2).to(DEV).eval()
    def with_a(net, val):
        def f(*x):
            c = net(*x); return torch.cat([c[..., :3], torch.full_like(c[..., :1], val)], -1)
        return f
    nets = {'production': with_a(shipped, 1.0), 'shipped_kg': shipped}
    if a.eval_only:
        for nm in ('kn2x_green.pt',):
            if not os.path.exists(f'{a.out}/{nm}'): continue
            sd = torch.load(f'{a.out}/kn2x_green.pt', map_location='cpu')
            n2 = (KernelNetB(cin=4, s0=2) if 'blend.weight' in sd else kn.KernelNet(cin=4, s0=2)); n2.load_state_dict(sd); nets['trained'] = n2.to(DEV).eval()
        evaluate(nets, test); return
    train = [load(d) for t in a.train.split(',') for d in sorted(glob.glob(f'{t}/*/'))]
    train += [s for s in train if s['name'].startswith('night')] * (a.night_x - 1)
    print(f'{len(train)} train, {len(test)} test scenes on {DEV}', flush=True)
    net = (load_b(a.init) if a.blend else kn.load_widened(a.init, cin=4, s0=2)).to(DEV).train()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    rng = np.random.default_rng(1); t0 = time.time(); run = 0.0; start = 0
    ck = f'{a.out}/ckpt.pt'
    if os.path.exists(ck):
        st = torch.load(ck, map_location='cpu'); net.load_state_dict(st['net']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']
        print('resumed at', start, flush=True)
    cache = {}
    for step in range(start, a.steps):
        s = train[rng.integers(len(train))]
        if s['name'] not in cache:
            if len(cache) > 24: cache.pop(next(iter(cache)))
            cache[s['name']] = tensors(s)
        t = cache[s['name']]
        n = a.crop; H = 2 * s['h']
        y0 = int(rng.integers(16, H - n - 16)); x0 = int(rng.integers(16, H - n - 16))
        cov = net_cov(net, t, s)
        p, den = merge(t, s, cov, y0, x0, n)
        gt_c = truth(s, y0, x0, n); loss = loss_fn(p, gt_c)
        if WBAND_W > 0: loss = loss + WBAND_W * wband_loss(p[4:-4, 4:-4], gt_c[4:-4, 4:-4], s)
        if TBAND_W > 0: loss = loss + TBAND_W * tband_loss(p[4:-4, 4:-4], gt_c[4:-4, 4:-4])
        if BAND_W > 0: loss = loss + BAND_W * band_loss(p[4:-4, 4:-4], gt_c[4:-4, 4:-4])
        if t['cls'] is not None:
            ls, zs = struct_loss(cov, t); loss = loss + ls
            zrun = zs if step == start else tuple(0.98 * u + 0.02 * v for u, v in zip(zrun, zs))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss.detach()) if step > start else float(loss.detach())
        if step % 100 == 0: print(f'step {step} loss {run:.5f} {time.time() - t0:.0f}s' + (' flat %.4f orient %.4f elong %.4f' % zrun if t['cls'] is not None else ''), flush=True)
        if step % 500 == 499 or step == a.steps - 1:
            torch.save(net.state_dict(), f'{a.out}/kn2x_green.pt')
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1), ck)
    net.eval(); nets['trained'] = net; evaluate(nets, test)


if __name__ == '__main__':
    main()

# SPDX-License-Identifier: Apache-2.0
"""Where does the 2x super-resolution band die? (research 2026-12-09, outside review: "low resolution passes through").
Green of the kgreen replica on the kn2x synthetic test packs, centre crop of the 2x grid, scored against the truth green:
coherent transfer per radial band (1.0 = 2x Nyquist; 0.5 = 1x Nyquist): T = Re<P, G> / <G, G>, plus PSNR.
Variants: production (interpolated green, a = 1), kernel green (a = 0) at kernel scales, the 2x net (learned a + floor),
and the same with ORACLE tile flows (per tile, per frame sub-pixel offset fitted against the truth: what perfect alignment gives).
usage: diag_sr.py TEST_DIR OUT_TXT [--crop 512] [--names ...]"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn.functional as F
import kn, kgreen
import kn2x_green as K2
torch.set_grad_enabled(False)
DEV = K2.DEV
BANDS = ((0.1, 0.4), (0.55, 0.75), (0.75, 0.95))


def transfer(p, g):
    p = p.float().cpu().numpy().astype(np.float64); g = g.float().cpu().numpy().astype(np.float64); n = min(p.shape)
    w = np.outer(np.hanning(n), np.hanning(n))
    P = np.fft.fft2((p[:n, :n] - p.mean()) * w); G = np.fft.fft2((g[:n, :n] - g.mean()) * w)
    f = np.fft.fftfreq(n) * 2; r = np.sqrt(f[:, None] ** 2 + f[None] ** 2)
    return [float(np.real((P[m] * np.conj(G[m])).sum()) / (np.abs(G[m]) ** 2).sum()) for m in ((r >= lo) & (r < hi) for lo, hi in BANDS)]


def psnr(p, g):
    return float(10 * torch.log10(g.max() ** 2 / ((p - g) ** 2).mean()))


def oracle_flows(s, t):
    """Per tile, per frame: the tile flow + the sub-pixel delta that best predicts the frame's green samples from the truth
    (2x2-box truth = one sensor px aperture, LS gain + offset per tile so exposure/brightness do not matter)."""
    gt = torch.from_numpy(np.asarray(s['gt'][..., 1], np.float32)).to(DEV)
    gbox = F.avg_pool2d(gt[None, None], 2, stride=1)[0, 0]            # index y averages hr y..y+1 -> sensor centre (y + 1) / 2
    T = s['T']; h, w = s['h'], s['w']; out = []
    ii, jj = torch.meshgrid(torch.arange(T, device=DEV), torch.arange(T, device=DEV), indexing='ij')
    grn = ((ii + jj) & 1) == 1
    for k in range(1, s['K']):
        fl = t['flows'][k - 1].clone(); fty, ftx = fl.shape[:2]; fr = t['fr'][k]
        for ty in range(fty):
            for tx in range(ftx):
                y0, x0 = ty * T, tx * T
                if y0 + T > h or x0 + T > w: continue
                my = (y0 + ii[grn]).float() + 0.5; mx = (x0 + jj[grn]).float() + 0.5     # frame green sample centres
                v = fr[y0 + ii[grn], x0 + jj[grn]]
                base = fl[ty, tx]
                best = None
                for rad, step in ((0.6, 0.1), (0.1, 0.02)):
                    c0 = base if best is None else best
                    d = torch.arange(-rad, rad + 1e-6, step, device=DEV)
                    dy, dx = torch.meshgrid(d, d, indexing='ij'); cand = torch.stack([dx.flatten(), dy.flatten()], -1) + c0
                    lx = mx[None] - cand[:, 0:1]; ly = my[None] - cand[:, 1:2]         # ref position seen by each sample
                    ok = (lx > 1) & (ly > 1) & (lx < w - 1) & (ly < h - 1)
                    pr = kgreen.bilin_clamped(gbox, 2 * lx - 1, 2 * ly - 1)
                    # LS fit v ~ a pr + b per candidate
                    n_ = ok.sum(1).clamp_min(1); pm = (pr * ok).sum(1) / n_; vm = (v[None] * ok).sum(1) / n_
                    cpv = (((pr - pm[:, None]) * (v[None] - vm[:, None])) * ok).sum(1); cpp = (((pr - pm[:, None]) ** 2) * ok).sum(1)
                    a = cpv / cpp.clamp_min(1e-12)
                    res = (((v[None] - vm[:, None]) - a[:, None] * (pr - pm[:, None])) ** 2 * ok).sum(1) / n_
                    res = torch.where(cpp > 1e-8, res, torch.full_like(res, 1e9))
                    best = cand[int(res.argmin())]
                fl[ty, tx] = best
        out.append(fl)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('test'); ap.add_argument('out'); ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--names', nargs='*'); ap.add_argument('--new', default=os.path.expanduser('~/RawLens-prior/kn2x_floor/kn2x_green.pt'))
    a = ap.parse_args()
    K2.FLOOR = True
    shipped = kn.load_widened(os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'), cin=4, s0=2).to(DEV).eval()
    new = K2.load_b(a.new).to(DEV).eval()
    dirs = sorted(glob.glob(f'{a.test}/*/'))
    if a.names: dirs = [d for d in dirs if any(n in d for n in a.names)]
    log = open(a.out, 'w')
    def say(m): print(m, flush=True); log.write(m + '\n'); log.flush()
    say('band transfer of green vs truth (low 0.1-0.4 | SR 0.55-0.75 | 0.75-0.95 of 2x Nyquist; 1x Nyquist = 0.5), PSNR dB')
    acc = {}; t0 = time.time()
    for d in dirs:
        s = K2.load(d); t = K2.tensors(s)
        n = a.crop; H = 2 * s['h']; y0 = x0 = (H - n) // 2
        g = K2.truth(s, y0, x0, n)
        cs = K2.net_cov(shipped, t, s)[..., :3]
        cn = K2.net_cov(new, t, s)
        def run(cov3, aval=None, cov4=None, flows=None, floors=None, ksc=1.0):
            c4 = cov4 if cov4 is not None else torch.cat([cov3 * ksc * ksc, torch.full_like(cov3[..., :1], aval)], -1)
            fl = flows if flows is not None else t['flows']
            p, _, _ = kgreen.merge_green_blend(t['fr'], fl, t['r'], s['blur'], t['beta'], c4, t['cover'], s['T'], s['wb'],
                                               y0=y0, x0=x0, oh=n, ow=n, cdf=t['cdf'], floors=floors)
            return p
        # 1x reference: truth 2x2 box down, bicubic up (a perfect 1x camera)
        lo = F.avg_pool2d(g[None, None], 2); up = F.interpolate(lo, scale_factor=2, mode='bicubic', align_corners=False)[0, 0]
        V = {'ideal_1x_bicubic': up,
             'prod_interp_green': run(cs, 1.0),
             'kgreen_shipped': run(cs, 0.0),
             'kgreen_shipped_k0.7': run(cs, 0.0, ksc=0.7),
             'kgreen_shipped_k0.5': run(cs, 0.0, ksc=0.5),
             'kgreen_shipped_k0.35': run(cs, 0.0, ksc=0.35),
             'kgreen_shipped_k0.25': run(cs, 0.0, ksc=0.25),
             'new2x_default': run(None, cov4=cn, floors=t['floors']),
             'new2x_a0': run(cn[..., :3], 0.0)}
        of = oracle_flows(s, t)
        V['ORACLE_prod_interp'] = run(cs, 1.0, flows=of)
        V['ORACLE_kgreen_shipped'] = run(cs, 0.0, flows=of)
        V['ORACLE_kgreen_k0.5'] = run(cs, 0.0, flows=of, ksc=0.5)
        V['ORACLE_new2x_default'] = run(None, cov4=cn, flows=of, floors=t['floors'])
        am = float(cn[..., 3].mean())
        dfl = float(torch.stack([(o - f).norm(dim=-1).median() for o, f in zip(of, t['flows'])]).median())
        say(f"{s['name']}  (new2x mean blend a {am:.2f}, oracle flow correction median {dfl:.3f} px, {time.time() - t0:.0f}s)")
        for k, p in V.items():
            b = transfer(p, g); q = psnr(p, g); acc.setdefault(k, []).append(b + [q])
            say(f"   {k:24s} {b[0]:5.2f} | {b[1]:5.2f} | {b[2]:5.2f}   {q:6.2f}")
    say('MEAN over scenes')
    for k, v in acc.items():
        m = np.mean(v, 0); say(f"   {k:24s} {m[0]:5.2f} | {m[1]:5.2f} | {m[2]:5.2f}   {m[3]:6.2f}")


if __name__ == '__main__':
    main()

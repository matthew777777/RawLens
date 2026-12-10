# SPDX-License-Identifier: Apache-2.0
"""Back to basics (2026-12-10): Wronski 2019 / IPOL 2023 merge vs our 2x green, one change at a time, on the synthetic scenes.
Green, centre crop of the 2x grid. Per radial band (fractions of 2x Nyquist, 0.5 = 1x Nyquist):
  T = Re<P,G>/<G,G>            strength of the true detail (what diag_sr measured)
  C = |<P,G>|^2/(<P,P><G,G>)   coherence: share of the output's energy there that IS the truth. Real detail that is only faint
                               (kernel blur) keeps C high and can be sharpened back; noise, beads and aliasing lower C.
wien = PSNR after the best per-band gain (8 rings): fair comparison after ideal sharpening. zip = kn2x_green.zipper x 1e3.
Rows: REPO = Jamy-L's code end to end (CPU port, its own alignment/kernels/robustness, no sharpening); P* = paper eq. 1-4 here;
each next row adds one of OUR deviations. '+tf' = true dense motion instead of our tile motion.
usage: ref_study.py OUT [--names ...] [--crop 512] [--no-repo]"""
import argparse, os, sys, time
import numpy as np, torch
import kn, kgreen as kg, kn2x_green as K2
torch.set_grad_enabled(False)
DEV = K2.DEV; H_ = os.path.expanduser('~'); PACK = H_ + '/RawLens-prior/kn2x/test'; DNG = H_ + '/RawLens-prior/alignnet/test'
sys.path.insert(0, H_ + '/AndroidStudioProjects/mfsr-refs/fork')


def spec(p, g):
    p = p.float().cpu().numpy().astype(np.float64); g = g.float().cpu().numpy().astype(np.float64); n = min(p.shape)
    w = np.outer(np.hanning(n), np.hanning(n)); P = np.fft.fft2((p - p.mean()) * w); G = np.fft.fft2((g - g.mean()) * w)
    f = np.fft.fftfreq(n) * 2; r = np.hypot(f[:, None], f[None]); out = []
    for lo, hi in ((0.1, 0.4), (0.4, 0.55), (0.55, 0.75)):
        m = (r >= lo) & (r < hi); x = (P[m] * np.conj(G[m])).sum(); pp = (abs(P[m]) ** 2).sum(); gg = (abs(G[m]) ** 2).sum()
        out += [x.real / gg, abs(x) ** 2 / (pp * gg)]
    P2 = np.fft.fft2(p - p.mean()); G2 = np.fft.fft2(g - g.mean()); e = 0.0
    edges = [0, .1, .2, .3, .4, .5, .6, .75, 1.5]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi); a = (P2[m] * np.conj(G2[m])).sum().real / max((abs(P2[m]) ** 2).sum(), 1e-30)
        e += (abs(a * P2[m] - G2[m]) ** 2).sum()
    pk = g.max() ** 2
    return out + [10 * np.log10(pk / ((p - g) ** 2).mean()), 10 * np.log10(pk / (e / n ** 4))]


def true_offsets(lab, k, lx, ly):
    """reference position -> offset into frame k (inverse of labels flow: frame px -> reference px)."""
    U = torch.from_numpy(lab['flow'][k]).to(DEV); S = U.shape[0]
    yy, xx = torch.meshgrid(torch.arange(S, device=DEV) + 0.5, torch.arange(S, device=DEV) + 0.5, indexing='ij')
    D = U - torch.stack([xx, yy], -1)
    o = torch.zeros(*lx.shape, 2, device=DEV)
    for _ in range(12): o = -kg.bilin_clamped(D, lx + o[..., 0] - 0.5, ly + o[..., 1] - 0.5)
    return o


def merge(t, s, off, cov, cdiv, R, gamma, beta, use_r, y0, x0, n, order=0, frames=None):
    """Nadaraya-Watson (order 0) or local linear (order 1) green regression. cov (h, w, 3) at cdiv sensor px per cell."""
    K, h, w = t['fr'].shape
    hy, hx = torch.meshgrid(torch.arange(y0, y0 + n, device=DEV, dtype=torch.float32), torch.arange(x0, x0 + n, device=DEV, dtype=torch.float32), indexing='ij')
    lx = (hx + 0.5) / 2; ly = (hy + 0.5) / 2
    c = kg.cov_lookup(cov, lx, ly, cdiv); det = c[..., 0] * c[..., 2] - c[..., 1] ** 2
    ixx, ixy, iyy = c[..., 2] / det, -c[..., 1] / det, c[..., 0] / det
    S = [torch.zeros_like(lx) for _ in range(9)]     # w, wx, wy, wxx, wxy, wyy, wv, wxv, wyv
    for k in range(K if frames is None else frames):
        rk = torch.ones_like(lx) if k == 0 or not use_r else kg.bilin_clamped(t['r'][k - 1] * s['blur'][k - 1], lx * .5 - .5, ly * .5 - .5)
        o = off(k, lx, ly); mx = lx + o[..., 0]; my = ly + o[..., 1]
        ok0 = (mx >= 0) & (mx < w) & (my >= 0) & (my < h)
        mx = mx.clamp(0, w - 1e-3); my = my.clamp(0, h - 1e-3); cj = mx.long(); ci = my.long()
        Q = [torch.zeros_like(lx) for _ in range(9)]
        for di in range(-R, R + 1):
            for dj in range(-R, R + 1):
                i = ci + di; j = cj + dj; ok = ok0 & (((i + j) & 1) == 1) & (i >= 0) & (i < h) & (j >= 0) & (j < w)
                dx = j + 0.5 - mx; dy = i + 0.5 - my
                ww = torch.exp(-0.5 * (ixx * dx * dx + 2 * ixy * dx * dy + iyy * dy * dy).clamp_min(0)) * ok
                v = t['fr'][k][i.clamp(0, h - 1), j.clamp(0, w - 1)]
                for q, x in enumerate((ww, ww * dx, ww * dy, ww * dx * dx, ww * dx * dy, ww * dy * dy, ww * v, ww * dx * v, ww * dy * v)): Q[q] = Q[q] + x
        m = rk * (beta[k] if beta is not None else 1.0)
        if gamma > 0: m = m * (1 / Q[0].clamp_min(0.1)) ** gamma
        for q in range(9): S[q] = S[q] + m * Q[q]
    g0 = S[6] / S[0].clamp_min(1e-20)
    if order == 0: return g0
    W, X, Y, XX, XY, YY = (S[q] / S[0].clamp_min(1e-20) for q in range(6)); XV = S[7] / S[0].clamp_min(1e-20); YV = S[8] / S[0].clamp_min(1e-20)
    a = XX - X * X; b = XY - X * Y; d = YY - Y * Y; e = XV - X * g0; f = YV - Y * g0
    lam = 2e-3                                        # px^2 ridge: too few samples around the pixel -> order 0
    a = a + lam; d = d + lam; D = a * d - b * b
    return g0 - ((d * e - b * f) / D) * X - ((a * f - b * e) / D) * Y


def repo_cfg(s):
    from handheld_super_resolution.config import Config
    from handheld_super_resolution import utils_dng
    if not hasattr(utils_dng.exifread, '_iso'):      # the synthetic DNGs carry no ISO tag (the repo only prints it)
        utils_dng.exifread._iso = utils_dng.exifread.process_file
        utils_dng.exifread.process_file = lambda f, *x, **k: {'Image ISOSpeedRatings': '100', **utils_dng.exifread._iso(f, *x, **k)}
    utils_dng.noise_profile_from_tags = lambda tags: ((1e-4,) * 4, (1e-6,) * 4)   # unused: alpha / beta are given below
    c = Config(); c.scale = 2; c.noise_model.alpha = (max(s['a'], 1e-6),) * 4; c.noise_model.beta = (max(s['b'], 1e-9),) * 4
    return c


def paper_cov(s):
    """Jamy-L's estimate_kernels on the reference (paper S.1 as corrected by IPOL eq. 13-14): (h / 2, w / 2, 3) in sensor px^2."""
    from handheld_super_resolution.params import runtime_config, update_snr_config
    from handheld_super_resolution.kernels import estimate_kernels
    from handheld_super_resolution.utils_image import estimate_image_snr
    c = runtime_config(repo_cfg(s)); f = np.ascontiguousarray(np.asarray(s['fr'][0], np.float32))
    import warnings; warnings.simplefilter('ignore')
    update_snr_config(c, float(estimate_image_snr(f, c.noise_model.alpha, c.noise_model.beta)))
    v = np.asarray(estimate_kernels(f, c), np.float32)
    return torch.from_numpy(np.stack([v[..., 0, 0], v[..., 0, 1], v[..., 1, 1]], -1)).to(DEV)


def repo(name, s, robust):
    from handheld_super_resolution.super_resolution import process
    c = repo_cfg(s); c.verbose = 0; c.postprocessing.enabled = False; c.robustness.enabled = robust; c.robustness.noise_correction = False
    o, _ = process(f'{DNG}/{name}', c)
    return torch.from_numpy(np.asarray(o[..., 1], np.float32))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--names', nargs='*'); ap.add_argument('--crop', type=int, default=512); ap.add_argument('--no-repo', action='store_true')
    a = ap.parse_args(); K2.FLOOR = True; new = K2.load_b(H_ + '/RawLens-prior/kn2x_floor/kn2x_green.pt').to(DEV).eval()
    log = open(a.out, 'w'); acc = {}
    def say(m): print(m, flush=True); log.write(m + '\n'); log.flush()
    head = f"   {'':26s}  low T  C   | 1xNyq T  C  |  SR  T   C   |  PSNR   wien   zip"; t0 = time.time()
    for name in a.names or sorted(os.listdir(PACK)):
        s = K2.load(f'{PACK}/{name}'); t = K2.tensors(s); lab = np.load(f'{DNG}/{name}/labels.npz'); lab = dict(flow=lab['flow'])
        n = a.crop; y0 = x0 = (2 * s['h'] - n) // 2; g = K2.truth(s, y0, x0, n)
        wc = torch.from_numpy(np.fromfile(f"{s['d']}/wronski_cov.f32", np.float32).reshape(3, s['h'] // 2, s['w'] // 2).transpose(1, 2, 0).copy()).to(DEV)
        cn = K2.net_cov(new, t, s); cnet = cn[..., :3]
        iso = lambda sd: torch.tensor([sd * sd, 0., sd * sd], device=DEV).expand(s['h'] // 2, s['w'] // 2, 3)
        tile = lambda k, lx, ly: torch.zeros(*lx.shape, 2, device=DEV) if k == 0 else kg.tile_flow(t['flows'][k - 1], lx, ly, s['T'])
        cache = {}
        def tf(k, lx, ly):
            if k not in cache: cache[k] = torch.zeros(*lx.shape, 2, device=DEV) if k == 0 else true_offsets(lab, k, lx, ly)
            return cache[k]
        M = lambda off, cov, cd, R, gm=0., b=None, ur=True, order=0: merge(t, s, off, cov, cd, R, gm, b, ur, y0, x0, n, order)
        V = {}
        if not a.no_repo:
            try: V['REPO'] = repo(name, s, True)[y0:y0 + n, x0:x0 + n].to(DEV); V['REPO no robustness'] = repo(name, s, False)[y0:y0 + n, x0:x0 + n].to(DEV)
            except Exception as ex: say(f'   REPO failed: {type(ex).__name__}: {str(ex)[:200]}')
        pc = paper_cov(s)
        V['P paper kern 3x3'] = M(tile, pc, 2., 1)
        V['P +tf'] = M(tf, pc, 2., 1)
        V['P LINEAR'] = M(tile, pc, 2., 2, order=1)
        V['P + gamma 0.5 norm'] = M(tile, pc, 2., 1, .5)
        V['P + frame weights'] = M(tile, pc, 2., 1, 0., t['beta'])
        V['our mobile Wronski kern'] = M(tile, wc, 2., 2)
        V['our net kern, no gamma'] = M(tile, cnet, 4., 2)
        V['our net kern + gamma'] = M(tile, cnet, 4., 2, .5, t['beta'])
        V['OURS shipped (+blend)'] = kg.merge_green_blend(t['fr'], t['flows'], t['r'], s['blur'], t['beta'], cn, t['cover'], s['T'], s['wb'], y0=y0, x0=x0, oh=n, ow=n, cdf=t['cdf'], floors=t['floors'])[0]
        V['1x-style interp green (a=1)'] = kg.merge_green_blend(t['fr'], t['flows'], t['r'], s['blur'], t['beta'], torch.cat([cnet, torch.ones_like(cnet[..., :1])], -1), t['cover'], s['T'], s['wb'], y0=y0, x0=x0, oh=n, ow=n, cdf=t['cdf'])[0]
        for sd in (0.25, 0.35, 0.5):
            V[f'iso {sd} order0 +tf'] = M(tf, iso(sd), 2., 2); V[f'iso {sd} LINEAR +tf'] = M(tf, iso(sd), 2., 2, order=1)
        V['iso 0.35 LINEAR'] = M(tile, iso(.35), 2., 2, order=1); V['iso 0.5 LINEAR'] = M(tile, iso(.5), 2., 2, order=1)
        V['our net kern LINEAR'] = M(tile, cnet, 4., 2, order=1)
        say(f'{name}  ({time.time() - t0:.0f}s)\n' + head)
        for k, p in V.items():
            p = torch.nan_to_num(p); p = p * ((p * g).sum() / (p * p).sum()); q = spec(p, g) + [float(K2.zipper(K2.sq(p), K2.sq(g)) * 1e3)]; acc.setdefault(k, []).append(q)
            say(f"   {k:26s} {q[0]:5.2f} {q[1]:4.2f} | {q[2]:5.2f} {q[3]:4.2f} | {q[4]:5.2f} {q[5]:5.3f} | {q[6]:6.2f} {q[7]:6.2f} {q[8]:6.2f}")
    say('MEAN\n' + head)
    for k, v in acc.items():
        q = np.mean(v, 0); say(f"   {k:26s} {q[0]:5.2f} {q[1]:4.2f} | {q[2]:5.2f} {q[3]:4.2f} | {q[4]:5.2f} {q[5]:5.3f} | {q[6]:6.2f} {q[7]:6.2f} {q[8]:6.2f}  (n {len(v)})")


if __name__ == '__main__': main()

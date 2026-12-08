# SPDX-License-Identifier: Apache-2.0
"""Wronski (analytic structure tensor) vs KernelNet (shipped ss weights) merge kernels on REAL burst dumps (ssd.sh crops).
1) Structure-detection metrics against a burst-averaged reference structure tensor:
   flat px (reference gradient energy < 2x noise energy)   -> false-structure rate = kernel anisotropy > 2
   edge px (strong, coherence > 0.6)                         -> orientation error of kernel long axis vs edge tangent
   detail px (strong, coherence < 0.4)                       -> kernel size (smaller = more resolution)
2) Sabre (Wronski et al. 2019) Fig. 6 style render: every frame's half-res RGB sample splatted with its exaggerated-sharp
   kernel (same exaggeration for both methods) + ellipse overlays coloured by reference class.
usage: kcompare.py DATA_DIR OUT_DIR [--weights PT] [--names SUBSTR...]"""
import argparse, glob, os, math
import numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import kn, ss

torch.set_grad_enabled(False)


def gauss_blur(x, s):
    r = int(3 * s + 1); t = torch.arange(-r, r + 1, dtype=torch.float32); g = torch.exp(-t * t / (2 * s * s)); g /= g.sum()
    x = x[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), g.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), g.view(1, 1, -1, 1))
    return x[0, 0]


def tensor(g, sd=1.0, si=1.5):
    g = gauss_blur(g, sd)
    gx = torch.zeros_like(g); gy = torch.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2; gy[1:-1] = (g[2:] - g[:-2]) / 2
    return gauss_blur(gx * gx, si), gauss_blur(gx * gy, si), gauss_blur(gy * gy, si)


def eig2(a, b, c):
    """symmetric [[a b][b c]]: l1 >= l2, angle of l1's eigenvector."""
    tr = a + c; d = torch.sqrt(((a - c) / 2) ** 2 + b * b)
    return tr / 2 + d, (tr / 2 - d).clamp_min(1e-12), 0.5 * torch.atan2(2 * b, a - c)


def half_rgb(cfa):
    return torch.stack([cfa[0::2, 0::2], (cfa[0::2, 1::2] + cfa[1::2, 0::2]) / 2, cfa[1::2, 1::2]], 0)


def warp_to_ref(img, field):
    """img (C, h, w) half-res of frame k; field (H, W, 2) full-res: ref q -> frame q + F(q)."""
    h, w = img.shape[-2:]
    fh = field.reshape(h, 2, w, 2, 2).mean((1, 3))           # half-res field, full-res px units
    yy, xx = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing='ij')
    gx = (xx + fh[..., 0] / 2) / w * 2 - 1; gy = (yy + fh[..., 1] / 2) / h * 2 - 1
    return F.grid_sample(img[None], torch.stack([gx, gy], -1)[None], mode='bilinear', align_corners=False, padding_mode='border')[0]


def reference(s):
    K = s['K']; fr = s['fr']
    greys = torch.stack([warp_to_ref(kn.half_grey(fr[k])[None], s['field'][k])[0] for k in range(K)])
    ok = (s['r'] > 0.8).all(0)                                 # all frames accepted: reference trustworthy
    clean = greys.mean(0)
    diff = (greys[0::2].mean(0) - greys[1::2].mean(0)) / 2     # same noise variance as the 8-frame mean, no signal
    hp = clean - gauss_blur(clean, 4.0)                        # drop slow shading/sky gradients
    T = tensor(hp); Tn = tensor(diff, 1.0, 4.0)
    l1, l2, ang = eig2(*T)
    energy = l1 + l2; nenergy = (Tn[0] + Tn[2]) * K          # single-frame noise energy (what one frame's estimator sees)
    coh = (l1 - l2) / (l1 + l2 + 1e-12)
    cls = torch.full(clean.shape, -1, dtype=torch.long)
    cls[energy < 0.5 * nenergy] = 0                              # flat
    strong = energy > 3 * nenergy
    cls[strong & (coh > 0.6)] = 1                              # edge
    cls[strong & (coh < 0.4)] = 2                              # detail
    cls[~ok] = -1
    edge_tangent = ang + math.pi / 2                           # gradient dir + 90 deg
    return dict(clean=clean, cls=cls, tangent=edge_tangent, coh=coh)


def to_half(cv, shape):
    if tuple(cv.shape[:2]) == tuple(shape): return cv
    return F.interpolate(cv.permute(2, 0, 1)[None], size=tuple(shape), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)


def kn_cov(s, net):
    g = kn.half_grey(s['fr'][0]); an, bn = s['noise']; sc = g.mean().clamp_min(1e-3)
    return to_half(net(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(an * g.clamp_min(0) + bn) / torch.sqrt(sc) * 10, s['K'], 1), g.shape)


def kstats(cov):
    l1, l2, ang = eig2(cov[..., 0], cov[..., 1], cov[..., 2])
    return dict(aniso=torch.sqrt(l1 / l2), long=ang, size=(l1 * l2) ** 0.25, smin=torch.sqrt(l2), smax=torch.sqrt(l1))


def metrics(ref, st):
    cls = ref['cls']; m = {}
    f = cls == 0; e = cls == 1; d = cls == 2
    m['flat_false_struct'] = float((st['aniso'][f] > 2).float().mean())
    m['flat_aniso_med'] = float(st['aniso'][f].median())
    m['flat_size'] = float(st['size'][f].median())
    de = torch.abs(torch.remainder(st['long'][e] - ref['tangent'][e] + math.pi / 2, math.pi) - math.pi / 2) * 180 / math.pi
    sig = st["aniso"][e] > 1.1                                  # orientation only meaningful where the kernel is anisotropic
    m['edge_aniso_med'] = float(st['aniso'][e].median())
    m['edge_no_struct'] = float((~sig).float().mean())          # missed edge (kernel ~round)
    m['edge_angle_med'] = float(de[sig].median()) if sig.any() else float('nan')
    m['edge_wrong20'] = float((de[sig] > 20).float().mean()) if sig.any() else float('nan')
    m['edge_across'] = float(st['smin'][e].median())            # width across the edge (smaller = sharper edge)
    m['detail_size'] = float(st['size'][d].median())
    m['n'] = (int(f.sum()), int(e.sum()), int(d.sum()))
    return m


def splat(s, cov, y0, x0, n, S, f, Rh=1.5):
    """Fig. 6: every frame's half-res RGB sample, Gaussian weight with the (exaggerated, x f^2) kernel at the output pixel."""
    K = s['K']; dev = 'cpu'
    num = torch.zeros(3, n * S, n * S); den = torch.zeros(n * S, n * S)
    covh = cov[y0:y0 + n, x0:x0 + n] / 4 * f * f                # full-res px^2 -> half-res px^2, exaggerated
    covo = F.interpolate(covh.permute(2, 0, 1)[None], scale_factor=S, mode='nearest')[0]
    xx, xy, yy = covo[0], covo[1], covo[2]
    det = (xx * yy - xy * xy).clamp_min(1e-10); ixx, ixy, iyy = yy / det, -xy / det, xx / det
    r = int(math.ceil(Rh * S)); ar = torch.arange(-r, r + 1)
    oy, ox = torch.meshgrid(ar, ar, indexing='ij'); oy = oy.flatten(); ox = ox.flatten()
    for k in range(K):
        rgb = half_rgb(s['fr'][k])
        pos = s['pos'][k]; H, W = pos.shape[:2]
        ph = pos.reshape(H // 2, 2, W // 2, 2, 2).mean((1, 3)) / 2        # half-res ref coords (+0.5 centres)
        rk = s['r'][k] if k else torch.ones(H // 2, W // 2)
        q = ph.reshape(-1, 2); v = rgb.reshape(3, -1); rw = rk.reshape(-1)
        qx = q[:, 0] - x0; qy = q[:, 1] - y0
        m = (qx > -2) & (qy > -2) & (qx < n + 2) & (qy < n + 2) & (rw > 0.05)
        qx, qy, v, rw = qx[m], qy[m], v[:, m], rw[m]
        bx = torch.floor(qx * S).long(); by = torch.floor(qy * S).long()
        px = bx[:, None] + ox[None]; py = by[:, None] + oy[None]
        ok = (px >= 0) & (py >= 0) & (px < n * S) & (py < n * S)
        pxc = px.clamp(0, n * S - 1); pyc = py.clamp(0, n * S - 1)
        dx = (pxc.float() + 0.5) / S - qx[:, None]; dy = (pyc.float() + 0.5) / S - qy[:, None]
        e = ixx[pyc, pxc] * dx * dx + 2 * ixy[pyc, pxc] * dx * dy + iyy[pyc, pxc] * dy * dy
        w = torch.exp(-0.5 * e) * ok * rw[:, None]
        d2 = dx * dx + dy * dy                                   # weak isotropic fill so holes of tiny kernels stay grey-free
        w = w + 1e-4 * torch.exp(-0.5 * d2 / 0.36) * ok * rw[:, None]
        idx = (pyc * n * S + pxc).flatten(); wf = w.flatten()
        den.view(-1).index_add_(0, idx, wf)
        for c in range(3):
            num[c].view(-1).index_add_(0, idx, (wf * v[c][:, None].expand_as(w).flatten()))
    return num / (den + 1e-12)


def tone(rgb, wb):
    x = (rgb / wb[:, None, None]).clamp_min(0)
    x = x / torch.quantile(x.flatten()[::5], 0.995)
    return (x.clamp(0, 1) ** (1 / 2.2)).permute(1, 2, 0).numpy()


def pick_window(cls, n):
    best, bp = -1, (0, 0)
    H, W = cls.shape
    for y in range(16, H - n - 16, 16):
        for x in range(16, W - n - 16, 16):
            c = cls[y:y + n, x:x + n]
            sc = min(int((c == 0).sum()), int((c == 1).sum()), int((c == 2).sum()))
            if sc > best: best, bp = sc, (y, x)
    return bp


def ellipses(ax, ref, stw, y0, x0, n, step, scale, title):
    col = {0: '#4a7fe0', 1: '#f0a030', 2: '#40c040', -1: '#999999'}
    ax.imshow(ref['clean'][y0:y0 + n, x0:x0 + n].clamp_min(0) ** (1 / 2.2), cmap='gray', interpolation='nearest')
    for y in range(step // 2, n, step):
        for x in range(step // 2, n, step):
            yy, xx = y0 + y, x0 + x
            a = float(stw['smax'][yy, xx]) / 2 * scale; b = float(stw['smin'][yy, xx]) / 2 * scale
            ang = float(stw['long'][yy, xx]) * 180 / math.pi
            ax.add_patch(Ellipse((x, y), 2 * a, 2 * b, angle=ang, fill=False, lw=0.8, ec=col[int(ref['cls'][yy, xx])]))
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--weights', default=os.path.expanduser('~/RawLens-prior/kernelnet/ss/kernelnet_ss.pt'))
    ap.add_argument('--names', nargs='*', default=None); ap.add_argument('--s0', type=int, default=1); ap.add_argument('--win', type=int, default=64)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    net = kn.load_widened(a.weights, s0=a.s0).eval()
    dirs = sorted(d for d in glob.glob(f'{a.data}/*') if os.path.exists(f'{d}/wronski_cov.f32'))
    if a.names: dirs = [d for d in dirs if any(t in d for t in a.names)]
    keys = ['flat_false_struct', 'flat_aniso_med', 'flat_size', 'edge_aniso_med', 'edge_no_struct', 'edge_angle_med', 'edge_wrong20', 'edge_across', 'detail_size']
    rows = []
    for d in dirs:
        s = ss.load(d); name = s['name']
        ref = reference(s)
        cw = s['cov']; ck = kn_cov(s, net)
        sw, sk = kstats(cw), kstats(ck)
        mw, mk = metrics(ref, sw), metrics(ref, sk)
        rows.append((name, mw, mk)); print(name, mw['n'], flush=True)
        # figure
        n = a.win; y0, x0 = pick_window(ref['cls'], n)
        f = 0.25 / float(sw['size'][ref['cls'] >= 0].median())  # same exaggeration for both, Wronski median -> 0.25 half px
        S = 6
        wb = half_rgb(s['fr'][0]).reshape(3, -1).mean(1)
        iw = tone(splat(s, cw, y0, x0, n, S, f), wb); ik = tone(splat(s, ck, y0, x0, n, S, f), wb)
        r0 = tone(F.interpolate(half_rgb(s['fr'][0])[None, :, y0:y0 + n, x0:x0 + n], scale_factor=S, mode='nearest')[0], wb)
        fig, ax = plt.subplots(2, 3, figsize=(15, 10.4))
        ax[0, 0].imshow(r0); ax[0, 0].set_title(f'{name}: reference frame (half-res RGB), window {x0},{y0} {n}px', fontsize=9)
        ax[0, 1].imshow(iw); ax[0, 1].set_title(f'Wronski kernels, sparse splat x{f:.2f} (Fig. 6 style)', fontsize=9)
        ax[0, 2].imshow(ik); ax[0, 2].set_title(f'KernelNet kernels, same exaggeration x{f:.2f}', fontsize=9)
        for x in ax[0]: x.set_xticks([]); x.set_yticks([])
        cm = np.zeros((n, n, 3)); c = ref['cls'][y0:y0 + n, x0:x0 + n].numpy()
        for k, rgb in {0: (.29, .5, .88), 1: (.94, .63, .19), 2: (.25, .75, .25), -1: (.5, .5, .5)}.items(): cm[c == k] = rgb
        ax[1, 0].imshow(cm, interpolation='nearest'); ax[1, 0].set_title('burst-reference class: blue flat, orange edge, green detail, grey unsure/motion', fontsize=9)
        ax[1, 0].set_xticks([]); ax[1, 0].set_yticks([])
        ellipses(ax[1, 1], ref, sw, y0, x0, n, 4, 1.2, 'Wronski kernel ellipses (1 std, colour = true class)')
        ellipses(ax[1, 2], ref, sk, y0, x0, n, 4, 1.2, 'KernelNet kernel ellipses (1 std, colour = true class)')
        txt = ' | '.join(f'{k}: W {mw[k]:.3g} / KN {mk[k]:.3g}' for k in keys[:4]) + '\n' + ' | '.join(f'{k}: W {mw[k]:.3g} / KN {mk[k]:.3g}' for k in keys[4:])
        fig.suptitle(txt, fontsize=8); fig.tight_layout()
        fig.savefig(f'{a.out}/{name}.png', dpi=110); plt.close(fig)
    with open(f'{a.out}/metrics.txt', 'w') as fo:
        hdr = f'{"burst":44s}' + ''.join(f'{k[:14]:>16s}' for k in keys)
        fo.write('rows: W = Wronski, K = KernelNet\n' + hdr + '\n')
        for name, mw, mk in rows:
            fo.write(f'{name[:40]:40s} W  ' + ''.join(f'{mw[k]:16.3f}' for k in keys) + '\n')
            fo.write(f'{"":40s} K  ' + ''.join(f'{mk[k]:16.3f}' for k in keys) + '\n')
        for tag, i in (('MEAN W', 1), ('MEAN K', 2)):
            fo.write(f'{tag:43s}' + ''.join(f'{np.nanmean([r[i][k] for r in rows]):16.3f}' for k in keys) + '\n')
    print(open(f'{a.out}/metrics.txt').read())

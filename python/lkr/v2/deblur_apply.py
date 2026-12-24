# SPDX-License-Identifier: Apache-2.0
"""Run the v2 deblur network (deblur_train.py) on a v2 render, for side-by-sides (plan B11, 2026-12-19).
  deblur_apply.py CKPT IN.f32 W H OUT.png --at X0 Y0 --sensor SW SH --s 2 --noise A B --K 8 [--profile lens.json] [--crop x y w h]
IN.f32 = lkrv2_full_run's float RGB (W x H x 3, linear); X0 / Y0 = the crop's top-left in sensor px. OUT.png: input | sigma-0.6
polynomial | network | network strength map (sum of |b, c, d| change from the start), display-encoded. Also writes OUT.png.f32 (network)."""
import argparse, json, math, numpy as np, cv2, torch
import deblur_train as D


def lens_at(profile, r):
    if not profile: return 0.0
    rg = profile['rings']; rs = [q['r'] for q in rg]; v = [max(q.get('sag_extra') or 0, q.get('tan_extra') or 0) for q in rg]
    return float(np.interp(r, rs, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('inp'); ap.add_argument('W', type=int); ap.add_argument('H', type=int); ap.add_argument('out')
    ap.add_argument('--at', type=int, nargs=2, default=[0, 0]); ap.add_argument('--sensor', type=int, nargs=2, required=True)
    ap.add_argument('--s', type=int, default=2); ap.add_argument('--noise', type=float, nargs=2, default=[1e-4, 1e-6]); ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--profile', default=''); ap.add_argument('--crop', type=int, nargs=4, default=None); ap.add_argument('--block', type=int, default=256)
    a = ap.parse_args()
    x = np.fromfile(a.inp, np.float32).reshape(a.H, a.W, 3)
    prof = json.load(open(a.profile)) if a.profile else None
    net = D.Net(); net.load_state_dict(torch.load(a.ckpt, map_location='cpu')['net']); net.eval(); base = D.Net().eval()
    sw, sh = a.sensor; cy, cx, hd = sh / 2, sw / 2, math.hypot(sw / 2, sh / 2)
    outs = {'net': np.zeros_like(x), 'base': np.zeros_like(x)}; strength = np.zeros(x.shape[:2], np.float32)
    B, M = a.block, 24
    for y0 in range(0, a.H, B):
        for x0 in range(0, a.W, B):
            ya, xa, yb, xb = max(y0 - M, 0), max(x0 - M, 0), min(y0 + B + M, a.H), min(x0 + B + M, a.W)
            ya, xa = ya - (yb - ya) % 2 * (ya > 0), xa - (xb - xa) % 2 * (xa > 0)
            t = torch.tensor(x[ya:yb, xa:xb]).permute(2, 0, 1)[None]
            py, px = a.at[1] + (ya + yb) / 2 / a.s, a.at[0] + (xa + xb) / 2 / a.s
            dy, dx = py - cy, px - cx; r = math.hypot(dy, dx) / hd; th = math.atan2(dy, dx)
            L = D.luma(t); level = float(L.mean()); nsd = math.sqrt(max(a.noise[0] * level + a.noise[1], 0) / a.K)
            pos = torch.tensor([[r, math.cos(th), math.sin(th), lens_at(prof, r) * a.s]], dtype=torch.float32)
            N = torch.tensor(nsd).view(1, 1, 1, 1)
            with torch.no_grad():
                for k, m in (('net', net), ('base', base)):
                    c = m.coeffs(L, N, pos); o = t + (D.apply(L, c) - L)
                    sy, sx = y0 - ya, x0 - xa; hh, ww = min(B, a.H - y0), min(B, a.W - x0)
                    outs[k][y0:y0 + hh, x0:x0 + ww] = o[0].permute(1, 2, 0).numpy()[sy:sy + hh, sx:sx + ww]
                    if k == 'net':
                        c0 = base.coeffs(L, N, pos); strength[y0:y0 + hh, x0:x0 + ww] = (c - c0).abs().sum(1)[0].numpy()[sy:sy + hh, sx:sx + ww]
    outs['net'].astype(np.float32).tofile(a.out + '.f32')
    cx0, cy0, cw, ch = a.crop if a.crop else (0, 0, a.W, a.H)
    sc = np.percentile(x, 99.5)
    enc = lambda v: (np.clip(v[cy0:cy0 + ch, cx0:cx0 + cw] / sc, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1]
    smap = cv2.applyColorMap((np.clip(strength[cy0:cy0 + ch, cx0:cx0 + cw] / 4, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(a.out, np.hstack([enc(x), enc(outs['base']), enc(outs['net']), smap]))


if __name__ == '__main__':
    main()

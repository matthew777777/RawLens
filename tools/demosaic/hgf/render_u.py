# SPDX-License-Identifier: Apache-2.0
"""Real Bayer DNG crops, AMaZE (external program) left, HGF-U right; same colour, no sharpening. Weights chosen by the
noise measured in the photo, as the apps do.  render_u.py OUT.png DNG:x,y[:x,y...] ... [--size 200] [--zoom 3]"""
import argparse, os
import cv2, numpy as np, rawpy, torch
from common import to_srgb
from evaluate import amaze
from unified import demosaic_u, load_u

D = os.path.expanduser("~/RawLens-prior/data/hgf/")
N, CLEAN, NOISY = [0, 1e-5, 3e-5, 1e-4, 3e-4], [39.14, 38.99, 38.71, 37.91, 36.32], [39.04, 38.96, 38.77, 38.26, 37.29]


def noise(v):  # variance = a * value + b on green, diagonal detail of four same-colour neighbours (as hgf.rs)
    g = v[0::2, 1::2]; h, w = [n // 32 * 32 for n in g.shape]; g = g[:h, :w]
    d = .5 * (g[:-1, :-1] - g[:-1, 1:] - g[1:, :-1] + g[1:, 1:]); d = np.pad(d, ((0, 1), (0, 1)), mode="edge")
    t = lambda a: a.reshape(h // 32, 32, w // 32, 32).swapaxes(1, 2).reshape(-1, 1024)
    G, Q = t(g), t(d); ok = G.max(1) < .99; G, Q = G[ok], Q[ok]
    m = G.mean(1); s2 = (1.4826 * np.median(np.abs(Q - np.median(Q, 1, keepdims=True)), 1)) ** 2; o = np.argsort(m); X, Y = [], []
    for b in np.array_split(o, 16): X.append(m[b].mean()); Y.append(1.07 * np.percentile(s2[b], 30))
    X, Y = np.array(X), np.array(Y); w = 1 / np.maximum(Y ** 2, 1e-16); a, b = np.linalg.solve([[(w * X * X).sum(), (w * X).sum()], [(w * X).sum(), w.sum()]], [(w * X * Y).sum(), (w * Y).sum()])
    if a < 0: a, b = 0, (w * Y).sum() / w.sum()
    elif b < 0: a, b = (w * X * Y).sum() / (w * X * X).sum(), 0
    return max(a, 0), max(b, 0)


def crops(v, wb, M, pts, size, zoom):  # v: RGGB, black subtracted, 1 = white, not white balanced
    a, b = noise(v); n = (a * .18 + b) / .19; x = np.log(np.array(N) + 1e-5); at = lambda t: np.interp(np.log(n + 1e-5), x, t)
    noisy = at(NOISY) > at(CLEAN); net = load_u(D + ("u7_w28.pt" if noisy else "u8_w28c.pt")); wb = np.array(wb, np.float32)
    v = v.copy(); v[0::2, 0::2] *= wb[0]; v[1::2, 1::2] *= wb[2]; v = np.clip(v, -.05, 1); rows = []
    for x, y in pts:
        P = 32; x, y = x // 2 * 2, y // 2 * 2; c = v[y - P:y + size + P, x - P:x + size + P].copy(); ims = [amaze(D + "amaze", c), demosaic_u(net, torch.from_numpy(c), 1, a=float(a), b=float(b)).detach().numpy()]
        ims = [i[P:-P, P:-P] @ M.T.astype(np.float32) for i in ims]; g = .8 / max(np.percentile(ims[0], 97), 1e-3)
        ims = [cv2.resize((np.clip(to_srgb(np.clip(i * g, 0, 1)), 0, 1) * 255).astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST) for i in ims]
        rows.append(np.hstack([ims[0], np.full((size * zoom, 6, 3), 255, np.uint8), ims[1]]))
    return rows, f"noise a={a:.2e} b={b:.2e}, {'noisy' if noisy else 'clean'} weights"


def save(out, rows): cv2.imwrite(out, np.vstack([np.vstack([r, np.full((6, r.shape[1], 3), 255, np.uint8)]) for r in rows])[:, :, ::-1])


def read(path):
    with rawpy.imread(path) as r:
        v = r.raw_image_visible.astype(np.float32); pat, col, desc = r.raw_pattern, r.raw_colors_visible, r.color_desc; bl = np.array(r.black_level_per_channel, np.float32)
        wb = np.array(r.camera_whitebalance[:3], np.float32); v = (v - bl[col]) / (r.white_level - bl.mean()); cm = r.color_matrix[:, :3].copy()
    y0, x0 = [(y, x) for y in range(2) for x in range(2) if chr(desc[pat[y, x]]) == "R"][0]; v = v[y0:, x0:]
    return v[:v.shape[0] // 2 * 2, :v.shape[1] // 2 * 2], wb / wb[1], cm / cm.sum(1, keepdims=True) if np.any(cm) else np.eye(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("out"); p.add_argument("shots", nargs="+"); p.add_argument("--size", type=int, default=200); p.add_argument("--zoom", type=int, default=3); p = p.parse_args()
    torch.set_num_threads(3); rows = []
    for s in p.shots:
        f, *at = s.split(":"); r, info = crops(*read(f), [tuple(map(int, t.split(","))) for t in at], p.size, p.zoom); rows += r; print(os.path.basename(f), info, flush=True)
    save(p.out, rows)

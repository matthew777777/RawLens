# SPDX-License-Identifier: Apache-2.0
"""Black dots in dark areas and the dotted pattern beside clipped highlights.
dots = % of pixels whose green is below 20 % of its 5x5 median: dark crops of a real Quad photo (quad only), and dimmed
test photos with noise (minus what the truth has). edge = rms error on the sqrt scale within 6 px of clipped areas, in
over-exposed test photos clipped at 1; rest = the same elsewhere.   dots_u.py NAME=CKPT ... [--kind quad]"""
import argparse, os
import cv2, numpy as np, torch
from common import test_set
from unified import KINDS, cfa_index, demosaic_u, load_u

p = argparse.ArgumentParser(); p.add_argument("nets", nargs="+"); p.add_argument("--kind", default="quad"); p.add_argument("--limit", type=int, default=6); p = p.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"; torch.set_grad_enabled(False); blk = KINDS[p.kind]
nets = [(n.split("=")[0], load_u(n.split("=")[1], dev)) for n in p.nets]
S = np.s_[32:-32, 32:-32]
dots = lambda y: 100 * float((y[S] < .2 * cv2.medianBlur(y.astype(np.float32), 5)[S]).mean())
grain = lambda y: 100 * float(np.std((y - cv2.medianBlur(y.astype(np.float32), 5))[S]) / y[S].mean())  # detail counts too: compare networks only
run = lambda n, c, a, b: demosaic_u(n, torch.from_numpy(c.astype(np.float32)).to(dev), blk, a=a, b=b).cpu().numpy()
z = np.load(os.path.expanduser("~/RawLens-prior/data/hgf/quad_real_crops.npz")); it = test_set("real"); it = it[::max(1, len(it) // p.limit)][:p.limit]; im = []
for f, ld in it:
    g = ld(f)[:768, :768]; im.append(g[:g.shape[0] // 24 * 24, :g.shape[1] // 24 * 24].astype(np.float32))
def lock(y):
    """Part of the fine detail that repeats with the 4x4 colour grid, 32 px windows, relative to brightness."""
    y = np.sqrt(np.clip(y[S], 0, None)); h, w = [n // 32 * 32 for n in y.shape]; y = y[:h, :w]; d = (y - cv2.blur(y, (5, 5))).reshape(h // 32, 8, 4, w // 32, 8, 4).mean((1, 4)).transpose(0, 2, 1, 3)
    return 100 * float(np.percentile(d.std((2, 3)) / np.sqrt(cv2.resize(y, (w // 32, h // 32), interpolation=cv2.INTER_AREA) ** 2 + 1e-4), 90))


def parallax(g, k):  # as train_u.py --parallax: in-block step k, picture = mean of the four views
    s = (k - 1) / 2; m = np.empty_like(g); t = 0; h, w = g.shape[:2]
    for a in (0, 1):
        for b in (0, 1):
            v = cv2.warpAffine(g, np.float32([[1, 0, s * (2 * b - 1)], [0, 1, s * (2 * a - 1)]]), (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).clip(0, 1); t = t + v / 4; m[a::2, b::2] = v[a::2, b::2]
    return m, t


for k, n in nets:
    out = []
    if blk == 2:
        for c in ("jacket", "seat"):
            v = (z[c].astype(np.float32) - z["black"]) / (z["white"] - z["black"]); y = run(n, v * z["wb"][cfa_index(*v.shape, 2)], float(z["a"]), float(z["b"]))[..., 1]; out.append(f"{c} {dots(y):.2f} (grain {grain(y):.1f})")
        v = (z["roof"].astype(np.float32) - z["black"]) / (z["white"] - z["black"]); out.append(f"| grid real roof {lock(run(n, v * z['wb'][cfa_index(*v.shape, 2)], float(z['a']), float(z['b']))[..., 1]):.2f}")
        for q in (0, -1):
            L = []
            for g in im: m, t = parallax(g, q); o = run(n, np.take_along_axis(m, cfa_index(*g.shape[:2], blk)[..., None], 2)[..., 0], 0, 0); L.append((lock(o[..., 1]), lock(t[..., 1])))
            out.append("step %d %.2f (truth %.2f)" % (q, *np.mean(L, 0)))
        out.append("|")
    d, e, r = [], [], []; rng = np.random.default_rng(1)
    for g in im:
        idx = cfa_index(*g.shape[:2], blk)[..., None]; t = g * .03 / max(g.mean(), 1e-3); m = np.take_along_axis(t, idx, 2)[..., 0]
        m = np.round((m + rng.standard_normal(m.shape) * np.sqrt(6e-4 * m + 1e-6)) * 960) / 960; d.append(dots(run(n, m, 6e-4, 1e-6)[..., 1]) - dots(t[..., 1]))
        t = np.minimum(g * 1.5 / np.percentile(g, 90), 1); m = np.take_along_axis(t, idx, 2)[..., 0]; q = ((np.sqrt(np.clip(run(n, m, 0, 0), 0, 1)) - np.sqrt(t)) ** 2).mean(2)[S]
        cl = (t.max(2) >= 1).astype(np.uint8); near = (cv2.dilate(cl, np.ones((13, 13))) > 0)[S]; e.append(q[near].mean()); r.append(q[~near].mean() if (~near).any() else np.nan)
    print(f"{p.kind} {k:10s} dots % {' '.join(out)} dim photos {np.mean(d):.2f} | error by clipped {1e3 * np.sqrt(np.mean(e)):.1f}, elsewhere {1e3 * np.sqrt(np.nanmean(r)):.1f} (x1e-3)", flush=True)

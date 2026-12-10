# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Score meters on real captures against the user's darktable exposure.

usage: python -I score_real.py REAL.npz XMP.tsv WEIGHTS.bin [SHEET_PREFIX]
REAL.npz from eval_all.py, XMP.tsv from xmp_labels.py.
Labels: sidecars whose exposure the user changed (edited=1). darktable
exposure acts on normalised RAW like RawLens' correction EV.
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_np import load, predict  # noqa: E402


def labels(tsv):
    out = {}
    for line in open(tsv):
        p, ev, ed, n, tones = (line.rstrip("\n").split("\t") + [""] * 5)[:5]
        if ev == "ERR":
            continue
        dng = p[:-4] if p.lower().endswith(".xmp") else p
        out[dng] = (float(ev), ed == "1", int(n), tones)
    return out


def stats(name, pred, y):
    e = pred - y
    off = np.median(e)
    print(f"{name:10s} n={len(y):4d}  MAE {np.abs(e).mean():.3f}  bias {e.mean():+.3f}  "
          f"|e|>1 {np.mean(np.abs(e) > 1) * 100:4.1f}%  | after global offset {off:+.2f}: "
          f"MAE {np.abs(e - off).mean():.3f}  |e|>1 {np.mean(np.abs(e - off) > 1) * 100:4.1f}%  corr {np.corrcoef(pred, y)[0, 1]:.2f}")


def render(thumb, ev):
    y = np.nan_to_num(thumb.astype(np.float32)) * 2.0 ** ev
    y = np.maximum(y, 0)
    d = np.clip(y / (1 + y) * 1.25, 0, 1) ** (1 / 2.2)
    return (d * 255).astype(np.uint8)


def sheet(path, idxs, d, cols, title_fn):
    tiles = []
    for i in idxs:
        th = d["thumb"][i]
        row = [render(th, ev) for _, ev in cols(i)]
        sep = np.full((th.shape[0], 3, 3), 255, np.uint8)
        im = np.concatenate(sum([[r, sep] for r in row], [])[:-1], 1)
        tiles.append((Image.fromarray(im), title_fn(i)))
    W = max(t[0].width for t in tiles)
    H = sum(t[0].height + 14 for t in tiles)
    s = Image.new("RGB", (W, H))
    yy = 0
    for img, txt in tiles:
        ImageDraw.Draw(s).text((2, yy + 1), txt, fill=(255, 255, 0))
        s.paste(img, (0, yy + 14))
        yy += img.height + 14
    s.save(path)


def main():
    z = np.load(sys.argv[1])
    d = {k: z[k] for k in z.files}  # load once (npz members decompress per access)
    lab = labels(sys.argv[2])
    L = load(sys.argv[3])
    prefix = sys.argv[4] if len(sys.argv) > 4 else None
    new = predict(L, d["x"])
    old = d["old"]
    paths = d["path"]
    dev = d["dev"]
    print("captures", len(paths))
    for k in sorted(set(dev)):
        m = dev == k
        if m.sum() >= 5:
            print(f"  {k[:30]:30s} n={m.sum():4d}  new mean {new[m].mean():+.2f}  old mean {old[m].mean():+.2f}  "
                  f"|new-old| {np.abs(new[m] - old[m]).mean():.2f}")
    li = np.array([i for i, p in enumerate(paths) if p in lab and lab[p][1]])
    if len(li):
        y = np.array([lab[paths[i]][0] for i in li])
        print("\nuser darktable exposure (edited sidecars):")
        stats("NEW", new[li], y)
        stats("OLD", old[li], y)
        stats("darktable+0.7", np.full(len(li), 0.7), y)
        ev100 = d["ev100"][li]
        sc = ev100 + d["x"][li, 97] + 2.977
        for lo, hi, nm in ((-9, 5, "night/dim (scene EV100<5)"), (5, 10, "indoor/dusk 5-10"), (10, 20, "day >=10")):
            m = (sc >= lo) & (sc < hi)
            if m.sum() >= 3:
                stats(nm[:10], new[li][m], y[m]); stats("  old", old[li][m], y[m])
        if prefix:
            e = new[li] - y
            worst = li[np.argsort(-np.abs(e))[:24]]
            sheet(prefix + "_worst.png", worst, d,
                  lambda i: [("user", lab[paths[i]][0]), ("new", new[i]), ("old", old[i])],
                  lambda i: f"{os.path.basename(paths[i])[:28]} sceneEV {d['ev100'][i] + d['x'][i, 97] + 2.977:.1f}  "
                            f"user {lab[paths[i]][0]:+.2f} | new {new[i]:+.2f} | old {old[i]:+.2f}")
    if prefix:
        # unlabelled extremes: biggest new-vs-old disagreements
        ui = np.array([i for i, p in enumerate(paths) if not (p in lab and lab[p][1])])
        dis = ui[np.argsort(-np.abs(new[ui] - old[ui]))[:24]]
        sheet(prefix + "_disagree.png", dis, d, lambda i: [("new", new[i]), ("old", old[i])],
              lambda i: f"{os.path.basename(paths[i])[:30]} {dev[i][:18]} sceneEV {d['ev100'][i] + d['x'][i, 97] + 2.977:.1f}  new {new[i]:+.2f} | old {old[i]:+.2f}")
    np.save(sys.argv[1] + ".new.npy", new)


if __name__ == "__main__":
    main()

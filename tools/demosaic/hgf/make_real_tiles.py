# SPDX-License-Identifier: Apache-2.0
"""Real-sensor truth from Bayer DNGs: each 4x4 block averaged per colour (4 R, 8 G, 4 B samples) is one measured
RGB pixel of that sensor and lens, white-balanced by the camera's own gains. No demosaic is involved anywhere.
  make_real_tiles.py INDEX.tsv OUT.npy   (INDEX = exiftool -T Model Photometric ISO Date SubSec FilePath)
Split by file name hash like common.split: 0 -> held-out test list OUT.test.txt, 1 -> unused, 2..9 -> tiles."""
import sys, datetime
import numpy as np, rawpy
from common import split, to_srgb

T, EXCLUDE = 192, ("105601_856", "105822_799", "20210228_133623", "20261213_033027")
REDMI = ("25080RABDG",)


def binned(path):
    with rawpy.imread(path) as r:
        if r.raw_pattern is None or r.raw_pattern.shape != (2, 2): return None
        v = r.raw_image_visible.astype(np.float32); col = r.raw_colors_visible.copy(); desc = r.color_desc.decode()
        bl = np.array(r.black_level_per_channel, np.float32); wb = np.array(r.camera_whitebalance[:3], np.float32); wl = float(r.white_level)
    c = np.array([desc[i] for i in range(len(desc))])[col]  # 'R' 'G' 'B' per sample
    v = (v - bl[col]) / (wl - bl.mean()); clip = v > .95
    h, w = v.shape[0] // 4, v.shape[1] // 4; v, c, clip = v[:4 * h, :4 * w], c[:4 * h, :4 * w], clip[:4 * h, :4 * w]
    r4 = lambda a: a.reshape(h, 4, w, 4).swapaxes(1, 2).reshape(h, w, 16)
    V, C, K = r4(v), r4(c), r4(clip).any(2)
    rgb = np.stack([(V * (C == k)).sum(2) / np.maximum((C == k).sum(2), 1) for k in "RGB"], 2)
    if wb[1] <= 0 or not np.all(wb > 0): return None
    return rgb * (wb / wb[1]), K


def main(index, out):
    rows, last = [], {}
    for line in sorted(open(index)):
        f = line.rstrip("\n").split("\t")
        if len(f) < 6 or f[1] != "Color Filter Array" or any(e in f[5] for e in EXCLUDE): continue
        try: iso = float(f[2])
        except ValueError: iso = 100
        if iso > 400: continue
        try: t = datetime.datetime.strptime(f[3][:19], "%Y:%m:%d %H:%M:%S").timestamp()
        except ValueError: t = None
        if t is not None and abs(t - last.get(f[0], -1e9)) < 4: continue  # one frame per burst
        last[f[0]] = t if t is not None else -1e9; rows.append((f[0], f[5]))
    rng = np.random.default_rng(4); ip = [r for r in rows if r[0] == "iPhone 11"]; rng.shuffle(ip)
    rows = [r for r in rows if r[0] != "iPhone 11"] + ip[:250]
    test = [p for _, p in rows if split(p) == 0]; train = [(m, p) for m, p in rows if split(p) >= 2]
    open(out[:-4] + ".test.txt", "w").write("\n".join(test) + "\n")
    print("files", len(rows), "train", len(train), "test", len(test), flush=True)
    A = np.lib.format.open_memmap(out, "w+", np.uint8, (len(train) * 8, T, T, 3)); n = 0
    for i, (m, p) in enumerate(train):
        try: b = binned(p)
        except Exception as e: print("skip", p, e); continue
        if b is None: continue
        x, K = b; h, w = x.shape[:2]
        if h < T or w < T: continue
        x = x / max(np.percentile(x, 99.5), 1e-3) * .8; c = []
        for _ in range(40):
            a, q = rng.integers(0, h - T + 1), rng.integers(0, w - T + 1)
            if K[a:a + T, q:q + T].mean() > .002: continue
            t = to_srgb(np.clip(x[a:a + T, q:q + T], 0, 1)); g = t.mean(2)
            c.append((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean(), t))
        k = 8 if any(r in m for r in REDMI) else 4
        pick = sorted(c, key=lambda v: -v[0]); pick = pick[:k // 2] + [pick[j] for j in rng.permutation(len(pick))[:k - k // 2]] if pick else []
        for _, t in pick:
            A[n] = (t * 255 + .5).astype(np.uint8); n += 1
        if i % 50 == 0: print(i, n, flush=True)
    A.flush(); open(out + ".n", "w").write(str(n)); print("tiles", n)


if __name__ == "__main__": main(*sys.argv[1:])

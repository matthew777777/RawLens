# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batch-measure real DNGs once: features, EV100, old-meter EV, device, and a
small linear RGB thumbnail, so any retrained model can be re-scored without
re-reading the raw files.

usage: python -I eval_all.py OUT.npz LIST.txt [--workers 4]
LIST.txt: one DNG path per line (one frame per capture).
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import rawpy
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import exif  # noqa: E402
from features import features  # noqa: E402
from old_meter import analyze  # noqa: E402

TW, TH = 192, 144


def device(path):
    try:
        with tifffile.TiffFile(path) as tf:
            t = tf.pages[0].tags
            mk = str(t[271].value).strip() if 271 in t else "?"
            md = str(t[272].value).strip() if 272 in t else "?"
            return f"{mk} {md}"
    except Exception:
        return "? ?"


def one(path):
    try:
        with rawpy.imread(path) as r:
            raw = r.raw_image_visible.astype(np.float32)
            pattern = r.raw_pattern
            blacks = np.array(r.black_level_per_channel, np.float32)
            white = float(r.white_level)
            wb = np.array(r.camera_whitebalance[:3], np.float32)
    except Exception as e:  # noqa: BLE001
        return path, None, f"read: {e}"
    if raw.ndim != 2 or pattern is None:
        return path, None, "not CFA"
    h, w = raw.shape
    h -= h % 2
    w -= w % 2
    raw = raw[:h, :w]
    chan = np.empty((h, w), np.int64)
    for dy in range(2):
        for dx in range(2):
            chan[dy::2, dx::2] = pattern[dy, dx]
    norm = (raw - blacks[chan]) / (white - blacks[chan])
    e = exif(path)
    ev100 = float("nan")
    if e.get("t") and e.get("iso"):
        ev100 = math.log2((e.get("f") or 1.8) ** 2 / e["t"]) - math.log2(e["iso"] / 100.0)
    stride = max(1, norm.size // 65536) | 1
    flat = norm.reshape(-1)
    idx = np.arange(0, flat.size, stride)
    vals = flat[idx].astype(np.float32)
    xs = ((idx % w + 0.5) / w).astype(np.float32)
    ys = ((idx // w + 0.5) / h).astype(np.float32)
    f = features(vals, xs, ys, ev100=None if math.isnan(ev100) else ev100, focus=None)
    old = analyze(vals.copy(), None, True)
    rgb = np.zeros((h // 2, w // 2, 3), np.float32)
    cnt = np.zeros(3, np.float32)
    for dy in range(2):
        for dx in range(2):
            c = pattern[dy, dx] % 3 if pattern[dy, dx] != 3 else 1
            rgb[..., c] += norm[dy::2, dx::2]
            cnt[c] += 1
    rgb /= cnt
    rgb *= (wb / wb[1])[None, None, :] if wb[1] > 0 else 1
    # area-average thumbnail (landscape or portrait kept as is, padded to TWxTH box)
    hh, ww = rgb.shape[:2]
    s = max(1, int(math.ceil(max(hh / TH, ww / TW))))
    hh2, ww2 = hh // s * s, ww // s * s
    th = rgb[:hh2, :ww2].reshape(hh2 // s, s, ww2 // s, s, 3).mean((1, 3))
    box = np.full((TH, TW, 3), np.nan, np.float16)
    box[:th.shape[0], :th.shape[1]] = th[:TH, :TW]
    meta = dict(ev100=ev100, iso=e.get("iso") or 0, t=e.get("t") or 0, dev=device(path), w=w, h=h)
    return path, (f, old, box, meta), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("list")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    paths = [p.strip() for p in open(a.list) if p.strip()]
    rows = []
    with Pool(a.workers) as pool:
        for i, (p, res, err) in enumerate(pool.imap(one, paths, chunksize=2)):
            if err:
                print("skip", err, p, flush=True)
                continue
            rows.append((p, *res))
            if i % 50 == 0:
                print(i, len(paths), flush=True)
    np.savez_compressed(
        a.out,
        path=np.array([r[0] for r in rows]),
        x=np.stack([r[1] for r in rows]),
        old=np.array([r[2] for r in rows]),
        thumb=np.stack([r[3] for r in rows]),
        ev100=np.array([r[4]["ev100"] for r in rows]),
        iso=np.array([float(r[4]["iso"]) for r in rows]),
        t=np.array([float(r[4]["t"]) for r in rows]),
        dev=np.array([r[4]["dev"] for r in rows]),
    )
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()

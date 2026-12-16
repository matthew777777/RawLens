# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""New (learned) vs old (2.4.67) meter on real DNGs, plus a contact sheet.

usage: python -I eval_real.py WEIGHTS.bin SHEET.png a.dng b.dng ...
Real captures have no oracle; the sheet is for eyes. Left = new, right = old.
Develop for the sheet: half-size RGB, AsShotNeutral WB, x/(1+x) shoulder,
sRGB-ish gamma (not the app's tone mapper, so judge placement, not look).
"""
import math
import os
import sys

import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import features  # noqa: E402
from model_np import load, predict  # noqa: E402
from old_meter import analyze  # noqa: E402


def exif(path):
    out = {}
    with tifffile.TiffFile(path) as tf:
        pages = [tf.pages[0]]
        for page in pages:
            tags = page.tags
            for code, key in ((33434, "t"), (34855, "iso"), (33437, "f")):
                if code in tags:
                    out[key] = tags[code].value
            if 34665 in tags:  # EXIF IFD
                e = tags[34665].value
                for name, key in (("ExposureTime", "t"), ("ISOSpeedRatings", "iso"), ("FNumber", "f")):
                    if name in e:
                        out[key] = e[name]

    def num(v):
        if isinstance(v, (tuple, list)):
            if len(v) == 2 and all(isinstance(a, int) for a in v):
                return v[0] / v[1] if v[1] else None
            return num(v[0])
        return float(v)
    return {k: num(v) for k, v in out.items()}


def main():
    layers = load(sys.argv[1])
    sheet_path = sys.argv[2]
    tiles = []
    print(f"{'file':40s} {'EV100':>6s} {'scene':>6s} {'new':>6s} {'old':>6s}")
    for path in sys.argv[3:]:
        with rawpy.imread(path) as r:
            raw = r.raw_image_visible.astype(np.float32)
            pattern = r.raw_pattern
            blacks = np.array(r.black_level_per_channel, np.float32)
            white = float(r.white_level)
            wb = np.array(r.camera_whitebalance[:3], np.float32)
        if raw.ndim != 2:
            print(f"skip (not CFA): {path}")
            continue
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
        ev100 = None
        if e.get("t") and e.get("iso"):
            ev100 = math.log2((e.get("f") or 1.8) ** 2 / e["t"]) - math.log2(e["iso"] / 100.0)
        stride = max(1, norm.size // 65536) | 1
        flat = norm.reshape(-1)
        idx = np.arange(0, flat.size, stride)
        vals = flat[idx]
        xs = (idx % w + 0.5) / w
        ys = (idx // w + 0.5) / h
        f = features(vals, xs, ys, ev100=ev100, focus=None)
        new = float(predict(layers, f))
        old = analyze(vals.copy(), None, True)
        scene = (ev100 + f[97] - math.log2(0.127)) if ev100 is not None else float("nan")
        name = os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path)
        print(f"{name[-40:]:40s} {ev100 if ev100 is not None else float('nan'):6.2f} {scene:6.2f} {new:+6.2f} {old:+6.2f}")
        # half-size develop
        rgb = np.zeros((h // 2, w // 2, 3), np.float32)
        cnt = np.zeros(3, np.float32)
        for dy in range(2):
            for dx in range(2):
                c = pattern[dy, dx] % 3 if pattern[dy, dx] != 3 else 1
                rgb[..., c] += norm[dy::2, dx::2]
                cnt[c] += 1
        rgb /= cnt
        rgb *= (wb / wb[1])[None, None, :]

        def render(ev):
            y = np.maximum(rgb * 2.0 ** ev, 0)
            d = np.clip(y / (1 + y) * 1.25, 0, 1) ** (1 / 2.2)
            return (d * 255).astype(np.uint8)
        im = np.concatenate([render(new), np.full((h // 2, 6, 3), 255, np.uint8), render(old)], 1)
        img = Image.fromarray(im)
        img.thumbnail((900, 400))
        tiles.append((img, f"{name[-38:]} EV100 {scene:.1f}  new {new:+.2f}  old {old:+.2f}"))
    W = max(t[0].width for t in tiles)
    H = sum(t[0].height + 16 for t in tiles)
    sheet = Image.new("RGB", (W, H), (0, 0, 0))
    y = 0
    for img, txt in tiles:
        ImageDraw.Draw(sheet).text((4, y + 2), txt, fill=(255, 255, 0))
        sheet.paste(img, (0, y + 16))
        y += img.height + 16
    sheet.save(sheet_path)


if __name__ == "__main__":
    main()

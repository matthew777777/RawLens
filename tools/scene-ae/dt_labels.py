# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Taste labels from the user's darktable renders.

For each DNG measured by eval_all.py that has a darktable render of the
user's edit (darktable-cli, small JPEG), find the correction EV at which a
neutral scene-referred develop of the RAW reaches the same median display
luminance. Both tone mappers place scene 0.18 near display 0.18, so the
label is in RawLens correction-EV units (noise about +-0.3 EV from local
tone edits and curve differences).

The curve is the app's default Sigmoid neutral curve
(app_sigmoid_curve.tsv: scene-linear -> sRGB-encoded, from
AgxDisplayTransform.scopeCurve). Since it is monotonic, the label is
log2(curve^-1(median display) / median scene luminance).

usage: python -I dt_labels.py REAL.npz RENDER_DIR OUT.tsv
Render names: md5(dng path)[:16].jpg (see the scratch render script).
"""
import hashlib
import math
import os
import sys

import numpy as np
from PIL import Image


def srgb_to_linear(v):
    v = v / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


_C = np.loadtxt(os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_sigmoid_curve.tsv"))


def inverse_curve(display_encoded):
    """Scene-linear input that the app curve maps to this sRGB-encoded value."""
    return float(np.exp(np.interp(display_encoded, _C[:, 1], np.log(_C[:, 0]))))


def main():
    z = np.load(sys.argv[1])
    d = {"path": z["path"], "thumb": z["thumb"]}  # load once (npz members decompress per access)
    rdir = sys.argv[2]
    out = open(sys.argv[3], "w")
    n = 0
    for i, p in enumerate(d["path"]):
        jp = os.path.join(rdir, hashlib.md5(str(p).encode()).hexdigest()[:16] + ".jpg")
        if not os.path.exists(jp):
            continue
        img = srgb_to_linear(np.asarray(Image.open(jp).convert("RGB"), np.float64))
        yd = img @ np.array([0.2126, 0.7152, 0.0722])
        target = float(np.median(yd))
        enc = target * 12.92 if target <= 0.0031308 else 1.055 * target ** (1 / 2.4) - 0.055
        th = d["thumb"][i].astype(np.float64)
        ok = np.isfinite(th).all(-1)
        ys = np.maximum(th[ok] @ np.array([0.25, 0.5, 0.25]), 0)
        m = float(np.median(ys)) if ys.size >= 100 else 0.0
        if m <= 0 or not (_C[0, 1] < enc < _C[-1, 1]):
            continue
        ev = math.log2(inverse_curve(enc) / m)
        out.write(f"{p}\t{ev:+.3f}\t{target:.4f}\n")
        n += 1
    print("labels", n)


if __name__ == "__main__":
    main()

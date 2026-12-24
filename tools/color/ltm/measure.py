# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Halo on a synthetic 6 EV edge, texture kept, hue shift, and distance to the local Laplacian reference.
usage: python measure.py LUT_DIR SCENE_DIR SCENE..."""
import sys

import cv2
import numpy as np

import ltm

VARIANTS = {"default": {}, "r .02": dict(radius=.02), "r .08": dict(radius=.08)}


def step(angle=.1):
    h, w = 1500, 2000
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = (x - w / 2) + angle * (y - h / 2)
    L = np.where(d < 0, -4.0, 2.0).astype(np.float32)
    L += .15 * np.sin(x * .9) * np.sin(y * .7)          # fine texture
    return np.repeat((.18 * 2 ** L)[..., None], 3, 2), d, L


def main():
    lut = ltm.load_lut(f"{sys.argv[1]}/SIGMOID.f32")
    win = ltm.window(lut)
    rgb, d, L = step()
    # The two flats must keep one gain each: spread of the gain inside 300 px of the edge, EV.
    print(f"{'variant':14s} halo dark/bright EV  texture: dark near edge, dark far, bright near | rms to reference, 8-bit codes")
    refs = {}
    for n in sys.argv[3:]:
        s = np.load(f"{sys.argv[2]}/{n}.npy").astype(np.float32)[::2, ::2]
        refs[n] = s, ltm.tone(lut, ltm.apply_llf(s, win))
    grids = [("", 256), (" g512", 512)]
    for tag, g in grids:
        ltm.GRID = g
        for k, v in VARIANTS.items():
            if tag and k != "default":
                continue
            p, i = ltm.Params(**v), {}
            ltm.apply(rgb, win, p, i)
            e = i["ev"]
            hal = []
            for side in (-1, 1):
                prof = [np.mean(e[(d * side > a) & (d * side <= a + 10)]) for a in range(4, 900, 10)]
                hal.append(np.max(np.abs(np.array(prof) - prof[-1])))
            hp = lambda x: x - cv2.blur(x, (21, 21))
            t = [hp(L + e)[m].std() / hp(L)[m].std() for m in ((d < -15) & (d > -60), d < -400, (d > 15) & (d < 60))]
            diff = [np.sqrt(np.mean((ltm.tone(lut, ltm.apply(s, win, p)) - r) ** 2)) * 255 for s, r in refs.values()]
            print(f"{k + tag:20s} {hal[0]:.2f} / {hal[1]:.2f}   {t[0]:.3f} {t[1]:.3f} {t[2]:.3f} | " + " ".join(f"{x:5.2f}" for x in diff), flush=True)
    ltm.GRID = 256
    for n, (s, _) in refs.items():
        o = ltm.apply(s, win)
        a, b = s / np.maximum(s.sum(-1, keepdims=True), 1e-6), o / np.maximum(o.sum(-1, keepdims=True), 1e-6)
        print(n, "max chromaticity change in scene light", float(np.abs(a - b).max()))


if __name__ == "__main__":
    main()

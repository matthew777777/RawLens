# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Golden numbers for LtmTest.matchesThePythonReference. usage: python fixture.py LUT_DIR"""
import sys

import numpy as np

import ltm

h, w = 480, 640
y, x = np.mgrid[0:h, 0:w].astype(np.float64)
L = np.where(x + .2 * y < 330, -4.2 + y / 400, 2.6 - y / 900) + .2 * np.sin(x * .9) * np.sin(y * .7)
rgb = (.18 * 2 ** L)[..., None].repeat(3, 2).astype(np.float32)
for m in ("AGX", "SIGMOID", "ACES_2", "OPENDRT"):
    lut = ltm.load_lut(f"{sys.argv[1]}/{m}.f32")
    win, i = ltm.window(lut), {}
    ltm.apply(rgb, win, ltm.Params(strength=ltm.AUTO_STRENGTH[m]), i)
    pts = [i["ev"][b, a] for a, b in ((20, 20), (250, 300), (270, 300), (280, 300), (600, 100))]
    print(f"{m} win {win[0]:.2f} {win[1]:.2f} | ch {i['ch']:.5f} cs {i['cs']:.5f} cap {i['cap']:.4f} lo {i['lo']:.4f} hi {i['hi']:.4f}"
          f" sigma {i['sigma']:.4f} | " + ", ".join(f"{p:.4f}" for p in pts))

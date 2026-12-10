# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dump labelled DNGs for the Kotlin RawWhiteBalanceFallback benchmark.

Each DNG becomes a half-size Bayer mosaic (every other 2x2 quad, same CFA),
16-bit little-endian, plus one manifest line: file, width, height, Camera2
CFA code, 4 blacks, white, ColorMatrix1/2, CameraCalibration1/2, illuminants,
EV100. usage: dump_raw.py OUTDIR LIST.txt
"""
import os
import sys

import numpy as np
import rawpy
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dng_io  # noqa: E402

CFA = {"RGGB": 0, "GRBG": 1, "GBRG": 2, "BGGR": 3}


def main():
    out, lst = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    man = open(os.path.join(out, "manifest.tsv"), "w")
    for i, path in enumerate(l.strip() for l in open(lst) if l.strip()):
        try:
            tg = dng_io.tags(path)
            with tifffile.TiffFile(path) as tf:
                t = tf.pages[0].tags
                cal = [np.array(dng_io._rationals(t[c].value)) if c in t else np.eye(3).ravel() for c in (50723, 50724)]
            with rawpy.imread(path) as r:
                raw = r.raw_image_visible
                pat = "".join(r.color_desc.decode()[c] for c in r.raw_pattern.ravel())
                black = list(r.black_level_per_channel)
                white = r.white_level
            if pat not in CFA or tg["cm1"] is None:
                continue
            h, w = raw.shape
            h -= h % 4
            w -= w % 4
            q = raw[:h, :w].reshape(h // 2, 2, w // 2, 2)[::2, :, ::2, :].reshape(h // 2, w // 2)
            name = f"{i:04d}.bin"
            q.astype("<u2").tofile(os.path.join(out, name))
            ev, _, _, _ = dng_io.meta(tg)
            cm2 = tg["cm2"] if tg["cm2"] is not None else tg["cm1"]
            # Camera2 layout (the app's camera2MatrixOrNull): transpose of the DNG row-major matrix.
            f = lambda a: ",".join(f"{x:.6f}" for x in np.ravel(np.reshape(a, (3, 3)).T))  # noqa: E731
            man.write("\t".join([path, name, str(w // 2), str(h // 2), str(CFA[pat]), ",".join(f"{x:.6f}" for x in black), str(white),
                                 f(tg["cm1"]), f(cm2), f(cal[0]), f(cal[1]), str(tg["il1"] or 21),
                                 str(tg["il2"] or tg["il1"] or 21), "nan" if ev is None else f"{ev:.4f}"]) + "\n")
        except Exception as e:  # noqa: BLE001
            print("skip", path, e, file=sys.stderr)
    man.close()


if __name__ == "__main__":
    main()

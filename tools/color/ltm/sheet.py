# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contact sheets: one row per scene.
usage: python sheet.py LUT_DIR SCENE_DIR OUT.jpg MAPPER[,..] MODE[,..] SCENE[:x,y,size]...
With x,y,size (shares of width and height, pixels) the tile is a 1:1 crop of the developed scene."""
import sys

import cv2
import numpy as np

import ltm


def main():
    luts, scenes, out, mappers, modes = sys.argv[1:6]
    rows = []
    for arg in sys.argv[6:]:
        name, _, crop = arg.partition(":")
        rgb = np.load(f"{scenes}/{name}.npy").astype(np.float32)
        night = float(np.load(f"{scenes}/{name}_night.npy"))
        tiles = []
        for m in mappers.split(","):
            lut = ltm.load_lut(f"{luts}/{m}.f32")
            win = ltm.window(lut)
            for mode in modes.split(","):
                info = {}
                x = {"off": lambda: rgb, "ltm": lambda: ltm.apply(rgb, win, ltm.Params(night=night), info),
                     "half": lambda: ltm.apply(rgb, win, ltm.Params(night=night, strength=.5), info),
                     "cpu": lambda: np.fromfile(f"{scenes}/{name}.cpu", np.float32).reshape(rgb.shape),
                     "noavg": lambda: ltm.apply(rgb, win, ltm.Params(night=night, average=False), info),
                     "llf": lambda: ltm.apply_llf(rgb, win, ltm.Params(night=night))}[mode]()
                if crop:
                    cx, cy, cs = (float(v) for v in crop.split(","))
                    n = int(cs)
                    x0, y0 = int(cx * rgb.shape[1]), int(cy * rgb.shape[0])
                    x = x[y0:y0 + n, x0:x0 + n]
                im = (ltm.tone(lut, x)[..., ::-1] * 255 + .5).astype(np.uint8)
                if name in ("hdr1", "hdr2", "hdr3", "p1022d", "n1213", "b0919"):      # portrait shots
                    im = np.ascontiguousarray(np.rot90(im, -1))
                if not crop:
                    im = cv2.resize(im, (round(480 * im.shape[1] / im.shape[0]), 480), interpolation=cv2.INTER_AREA)
                t = f"{name} {m} {mode}"
                if info:
                    t += f" lo{info['lo']:.1f} hi{info['hi']:.1f} g[{info['ev'].min():.1f},{info['ev'].max():.1f}] n{night:.1f} s{info['sigma']:.2f}"
                cv2.putText(im, t, (5, 15), 0, .42, (0, 0, 0), 3)
                cv2.putText(im, t, (5, 15), 0, .42, (0, 255, 255), 1)
                tiles.append(im)
        rows.append(np.concatenate(tiles, 1))
    wide = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, wide - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    cv2.imwrite(out, np.concatenate(rows, 0), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()

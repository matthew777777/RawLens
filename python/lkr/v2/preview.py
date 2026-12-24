# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""A plain sRGB picture of a merge result (no sharpening, no tone curve besides sRGB's).

  python preview.py merged.dng merged.png      a linear RGB DNG as written by lkrv2_run"""
import sys

import numpy as np
from PIL import Image


def save_png(rgb, path, meta=None, gain=None):
    """rgb: linear camera RGB, H x W x 3. meta: white balance and matrix of the photo. Returns the brightness used."""
    x = np.asarray(rgb, np.float64)
    if meta is not None:
        wb = meta['wb'] / meta['wb'][1]
        x = np.minimum(np.maximum(x, 0) * wb, wb.min())                        # clipped highlights stay white
        srgb_to_xyz = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
        m = meta['matrix'] @ srgb_to_xyz
        if abs(np.linalg.det(m)) > 1e-6:
            x = x @ np.linalg.inv(m / m.sum(1, keepdims=True)).T
    if gain is None:
        gain = .9 / max(float(np.quantile(x[::4, ::4], .995)), 1e-6)
    x = np.clip(x * gain, 0, 1)
    x = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    Image.fromarray((x * 255 + .5).astype(np.uint8)).save(path)
    return gain


if __name__ == '__main__':
    import rawpy
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with rawpy.imread(sys.argv[1]) as r:
        Image.fromarray(r.postprocess(use_camera_wb=True)).save(sys.argv[2])

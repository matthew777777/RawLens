# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""NumPy twin of SceneExposureModel.predict over the exported SAE1 weight blob."""
import struct

import numpy as np

EV_MIN, EV_MAX = -5.0, 6.0


def load(path):
    data = open(path, "rb").read()
    assert data[:4] == b"SAE2"
    n_in, n = struct.unpack_from("<ii", data, 4)
    off, layers = 12, []
    for _ in range(n):
        rows, cols = struct.unpack_from("<ii", data, off)
        off += 8
        w = np.frombuffer(data, "<f4", rows * cols, off).reshape(rows, cols).astype(np.float64)
        off += 4 * rows * cols
        b = np.frombuffer(data, "<f4", rows, off).astype(np.float64)
        off += 4 * rows
        layers.append((w, b))
    assert off == len(data)
    return layers


GEO_INDEX = 97
MIDDLE_GREY_LOG2 = -2.473931188332412


def predict(layers, x):
    x = np.asarray(x, np.float64)
    base = MIDDLE_GREY_LOG2 - x[..., GEO_INDEX]
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = x / (1.0 + np.exp(-x))
    return np.clip(x[..., 0] + base, EV_MIN, EV_MAX)

# SPDX-License-Identifier: Apache-2.0
"""Data split, truth images, CFA sampling and metrics shared by training and evaluation."""
import glob, hashlib, os
import cv2
import numpy as np

HOME = os.path.expanduser("~")
OI_LIST = os.environ.get("HGF_OI_LIST", f"{HOME}/RawLens-prior/data/oi10k_clean.txt")
GATES = os.environ.get("HGF_GATES", f"{HOME}/AndroidStudioProjects/mfsrv2-data")
BORDER = 12


def to_linear(x):
    return np.where(x <= .04045, x / 12.92, ((np.maximum(x, 0) + .055) / 1.055) ** 2.4).astype(np.float32)


def to_srgb(v):
    return np.where(v <= .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055).astype(np.float32)


def load(path):
    return to_linear(cv2.imread(path)[:, :, ::-1].astype(np.float32) / 255)


def truth_half(path):
    """2x2 area mean in linear light: removes JPEG blocks and the source camera's own demosaic traces."""
    x = load(path)
    h, w = x.shape[0] // 4 * 2, x.shape[1] // 4 * 2
    return x[:2 * h, :2 * w].reshape(h, 2, w, 2, 3).mean((1, 3)).astype(np.float32)


def truth_full(path):
    x = load(path)
    return x[:x.shape[0] // 2 * 2, :x.shape[1] // 2 * 2]


def truth_real(path):
    from make_real_tiles import binned
    x = binned(path)[0]; x = x / max(np.percentile(x, 99.5), 1e-3) * .8; h, w = x.shape[:2]; s = min(1024, h, w) // 2 * 2
    return np.clip(x[(h - s) // 2 // 2 * 2:][:s, (w - s) // 2 // 2 * 2:][:, :s], 0, 1).astype(np.float32)


def split(path):  # 0 = test, 1 = validation, 2..9 = training
    return int(hashlib.sha1(os.path.basename(path).encode()).hexdigest(), 16) % 10


def oi(which):
    fs = [l.strip() for l in open(OI_LIST) if l.strip()]
    if which == "train":
        return [f for f in fs if split(f) >= 2]
    return sorted(f for f in fs if split(f) == {"test": 0, "val": 1}[which])


def test_set(name):
    """(path, loader) pairs. oi = the fixed 150 held-out images."""
    if name == "oi":
        t = oi("test")
        return [(t[i], truth_half) for i in np.random.default_rng(7).choice(len(t), 150, False)]
    if name == "val":
        return [(f, truth_half) for f in oi("val")[:40]]
    if name == "real":  # held-out own DNGs, 4x4-binned real-sensor truth (make_real_tiles.py), centre 1024 x 1024
        f = os.path.expanduser("~/RawLens-prior/data/hgf/real_tiles.test.txt")
        return [(p, truth_real) for p in open(f).read().splitlines() if p]
    pat = {"kodak": "kodak/*.png", "mcm": "mcmaster/McM/*.tif"}[name]
    return [(f, truth_full) for f in sorted(glob.glob(f"{GATES}/{pat}"))]


def mosaic(rgb):  # RGGB
    c = np.empty(rgb.shape[:2], np.float32)
    c[0::2, 0::2] = rgb[0::2, 0::2, 0]; c[0::2, 1::2] = rgb[0::2, 1::2, 1]
    c[1::2, 0::2] = rgb[1::2, 0::2, 1]; c[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return c


def metrics(x, g):
    """dB: lin, srgb, luma, chroma (both in sRGB values), hard = sRGB on the 10 % most textured 16x16 tiles."""
    x = np.clip(x, 0, 1)[BORDER:-BORDER, BORDER:-BORDER]; g = np.clip(g, 0, 1)[BORDER:-BORDER, BORDER:-BORDER]
    s = to_srgb(g); es = to_srgb(x) - s
    ey = es @ np.array([.2126, .7152, .0722], np.float32); ec = es - ey[..., None]
    y = s.mean(2); h, w = y.shape[0] // 16 * 16, y.shape[1] // 16 * 16
    t = y[:h, :w].reshape(h // 16, 16, w // 16, 16).std((1, 3))
    hard = np.kron(t >= np.quantile(t, .9), np.ones((16, 16))) > 0
    m = [((x - g) ** 2).mean(), (es ** 2).mean(), (ey ** 2).mean(), (ec ** 2).mean(),
         (es[:h, :w] ** 2).mean(2)[hard].mean()]
    return -10 * np.log10(np.maximum(np.array(m, np.float64), 1e-12))


NAMES = ("lin", "srgb", "luma", "chroma", "hard")

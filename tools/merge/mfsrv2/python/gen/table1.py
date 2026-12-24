# SPDX-License-Identifier: Apache-2.0
"""M1.2a: Wronski 2019 Table-1 synthetic protocol (parity benchmark only, never training).

Paper section 6.1: "15 frames ... random offsets (bivariate Gaussian, standard deviation 2 pixels),
resampled using nearest neighbour, Bayer mosaic by discarding two of three channels; compared
against the original image." Blanks pinned in ledger P1-P6:
  P1 Kodak 24 + McMaster 18 (hash-checked against gate-set/manifest.json)
  P2 15 frames, offsets ~ N(0, 2^2) per axis, reference frame 0 has offset 0
  P3 NN at native resolution: frame_n(x) = gt(round(x - t_n)), edges clamped -> integer shifts
     (variant "bilinear", labelled non-protocol)
  P4 no noise; the algorithm's noise floor (alpha, beta) is a caller parameter
  P6 seeds {1, 2, 3}; rng = default_rng([seed, image_index])

Flow labels use the coords.py sampling convention: v_n = applied shift (round(t_n) for NN).
"""
import hashlib
import json
import os
import pathlib

import numpy as np
from PIL import Image

from mfsrv2 import cfa

MANIFEST = pathlib.Path(__file__).resolve().parents[2] / "gate-set" / "manifest.json"
N_FRAMES = 15
SIGMA_PX = 2.0
SEEDS = (1, 2, 3)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dataset(name, verify=True):
    """List of (path, image_index) for 'kodak' or 'mcmaster', checked against the manifest."""
    m = json.load(open(MANIFEST))
    root = os.path.expanduser(m["roots"]["data"])
    out = []
    for i, f in enumerate(m["paper_parity"][name]["files"]):
        p = os.path.join(root, f["path"])
        if verify and _sha256(p) != f["sha256"]:
            raise RuntimeError(f"gate-set file changed: {p}")
        out.append((p, i))
    return out


def load_rgb(path):
    """8-bit RGB -> float64 [0, 1] (h, w, 3). The 8-bit values are the ground truth (P5)."""
    im = Image.open(path).convert("RGB")
    return np.asarray(im, dtype=np.float64) / 255.0


def offsets(seed, image_index, n=N_FRAMES, sigma=SIGMA_PX):
    """(n, 2) continuous offsets t_n = (tx, ty); t_0 = 0 (reference)."""
    rng = np.random.default_rng([seed, image_index])
    t = rng.normal(0.0, sigma, size=(n, 2))
    t[0] = 0.0
    return t


def shift_nn(gt, t):
    """frame(x) = gt(round(x - t)), edges clamped. Returns (frame, applied integer shift)."""
    h, w, _ = gt.shape
    s = np.round(np.asarray(t, dtype=np.float64)).astype(np.int64)
    ys = np.clip(np.arange(h) - s[1], 0, h - 1)
    xs = np.clip(np.arange(w) - s[0], 0, w - 1)
    return gt[ys[:, None], xs[None, :]], s.astype(np.float64)


def shift_bilinear(gt, t):
    """Non-protocol variant: frame(x) = gt(x - t), bilinear, edges clamped."""
    h, w, _ = gt.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    sx, sy = np.clip(xx - t[0], 0, w - 1), np.clip(yy - t[1], 0, h - 1)
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (sx - x0)[..., None], (sy - y0)[..., None]
    top = gt[y0, x0] * (1 - fx) + gt[y0, x1] * fx
    bot = gt[y1, x0] * (1 - fx) + gt[y1, x1] * fx
    return top * (1 - fy) + bot * fy, np.asarray(t, dtype=np.float64)


def make_burst(gt, seed, image_index, resample="nn", n=N_FRAMES, sigma=SIGMA_PX):
    """Returns dict: frames (n, h, w) RGGB mosaics in [0, 1], flows (n, 2) applied shifts
    (sampling convention: reference point p is at p + v_n in frame n), offsets (n, 2) drawn."""
    t = offsets(seed, image_index, n, sigma)
    fn = shift_nn if resample == "nn" else shift_bilinear if resample == "bilinear" else None
    if fn is None:
        raise ValueError("resample must be 'nn' or 'bilinear'")
    frames, flows = [], []
    for k in range(n):
        f, v = fn(gt, t[k])
        frames.append(cfa.mosaic(f, "RGGB"))
        flows.append(v)
    return {"frames": np.stack(frames), "flows": np.stack(flows), "offsets": t,
            "pattern": "RGGB", "protocol": "paper-P1..P6" if resample == "nn" else "bilinear (non-protocol)"}

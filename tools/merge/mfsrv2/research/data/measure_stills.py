# SPDX-License-Identifier: Apache-2.0
"""MFSRv2 M0.4: measure HR-stills pools before any mix ratio is chosen (plan section 7).

Per image: size, JPEG quality estimate (from the luma quantisation table vs the IJG standard
table), sharpness (variance of the Laplacian of luma at native resolution, and the fraction of
spectral energy above half-Nyquist — the band the simulator's 2x targets need), and a
"usable for 2x HR" flag. Output: CSV + a JSON summary. Images are read only; nothing is copied.

  python measure_stills.py DIR [DIR...] --sample 600 --seed 1 --out OUT_PREFIX
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
from PIL import Image

# IJG standard luminance quantisation table (JPEG Annex K), natural order.
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def jpeg_quality(im):
    q = getattr(im, "quantization", None)
    if not q:
        return None
    t = np.array(q[0], dtype=np.float64)
    if t.size != 64:
        return None
    # PIL returns the table in zigzag order; compare sums (order-independent) to the IJG scale.
    scale = 100.0 * t.sum() / STD_LUMA.sum()
    qual = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return float(np.clip(qual, 1, 100))


def luma(im):
    a = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def sharpness(y):
    lap = (-4 * y[1:-1, 1:-1] + y[:-2, 1:-1] + y[2:, 1:-1] + y[1:-1, :-2] + y[1:-1, 2:])
    # centre crop up to 1024^2 keeps the FFT cheap and avoids frame borders
    h, w = y.shape
    c = y[max(0, h // 2 - 512):h // 2 + 512, max(0, w // 2 - 512):w // 2 + 512]
    c = c - c.mean()
    win = np.outer(np.hanning(c.shape[0]), np.hanning(c.shape[1]))
    p = np.abs(np.fft.fftshift(np.fft.fft2(c * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(c.shape[0]))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(c.shape[1]))[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    hi = p[r > 0.25].sum() / max(p[r > 0.02].sum(), 1e-12)  # energy above half-Nyquist
    return float(lap.var()), float(hi)


def measure(path):
    im = Image.open(path)
    w, h = im.size
    q = jpeg_quality(im) if im.format == "JPEG" else None
    lv, hi = sharpness(luma(im))
    return dict(file=os.path.basename(path), dir=os.path.basename(os.path.dirname(path)), w=w, h=h,
                short=min(w, h), long=max(w, h), fmt=im.format, jpeg_q=q, lapvar=lv, hf_frac=hi)


def summarise(rows):
    out = {}
    for d in sorted({r["dir"] for r in rows}):
        rs = [r for r in rows if r["dir"] == d]
        lv = np.array([r["lapvar"] for r in rs])
        hf = np.array([r["hf_frac"] for r in rs])
        qs = np.array([r["jpeg_q"] for r in rs if r["jpeg_q"] is not None])
        lo = np.array([r["long"] for r in rs])
        sh = np.array([r["short"] for r in rs])
        out[d] = dict(
            n=len(rs),
            long_side=dict(min=int(lo.min()), p50=int(np.median(lo)), max=int(lo.max()),
                           frac_eq_1024=float(np.mean(lo == 1024))),
            short_side_p50=int(np.median(sh)),
            jpeg_quality=None if qs.size == 0 else dict(p10=float(np.percentile(qs, 10)),
                                                         p50=float(np.median(qs)),
                                                         frac_ge_90=float(np.mean(qs >= 90))),
            lapvar=dict(p10=float(np.percentile(lv, 10)), p50=float(np.median(lv)), p90=float(np.percentile(lv, 90))),
            hf_frac=dict(p10=float(np.percentile(hf, 10)), p50=float(np.median(hf)), p90=float(np.percentile(hf, 90))),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--sample", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for d in a.dirs:
        d = os.path.expanduser(d)
        fs = sorted(os.path.join(dp, f) for dp, _, fn in os.walk(d) for f in fn
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))
        if len(fs) > a.sample:
            fs = rng.sample(fs, a.sample)
        for i, f in enumerate(fs):
            try:
                r = measure(f)
                r["dir"] = os.path.basename(d.rstrip("/"))
                rows.append(r)
            except Exception as e:  # unreadable file is itself a finding
                print("skip", f, e, file=sys.stderr)
            if (i + 1) % 100 == 0:
                print(d, i + 1, "/", len(fs), flush=True)
    with open(a.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    s = summarise(rows)
    json.dump(s, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    sys.exit(main())

# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""White balance labels from the user's darktable edits, measured by darktable.

darktable's colour-calibration illuminant xy does not follow a simple
DNG-matrix convention, so it is not converted. Instead every edited DNG is
rendered twice by darktable-cli: with the user's sidecar, and with the same
sidecar whose colour-calibration illuminant is switched to "as shot in
camera". Grading, tone mapping and everything else are identical, so the
per-channel ratio between the two (linear sRGB, unclipped mid tones) is the
user's white balance change relative to the camera's as-shot neutral:
label = as_shot / ratio (canonical RGB, see dng_io).

usage: dt_wb_labels.py WORKDIR LABELS.tsv   (LABELS: xmp scan, path first)
writes WORKDIR/dtwb/*.jpg and WORKDIR/dtwb_ratio.tsv (path, r, g, b, pixels)
"""
import base64
import hashlib
import os
import re
import struct
import subprocess
import sys
import zlib
from multiprocessing import Pool

import numpy as np

DT = "/Applications/darktable.app/Contents/MacOS/darktable-cli"
ILLUMINANT_OFFSET = 120  # dt_iop_channelmixer_rgb_params_t.illuminant
CAMERA = 10  # DT_ILLUMINANT_CAMERA


def decode(p):
    if p.startswith("gz"):
        return zlib.decompress(base64.b64decode(p[4:]))
    return bytes.fromhex(p)


def as_shot_xmp(text):
    """Sidecar text with the active colour-calibration instance set to as shot."""
    end = re.search(r'darktable:history_end="(\d+)"', text)
    end = int(end.group(1)) if end else 10 ** 9
    best = None
    for m in re.finditer(r"<rdf:li\b(.*?)/>", text, re.S):
        it = m.group(1)
        if 'darktable:operation="channelmixerrgb"' not in it:
            continue
        num = int(re.search(r'darktable:num="(\d+)"', it).group(1))
        mi = re.search(r'darktable:multi_priority="(\d+)"', it)
        if num >= end or (mi and mi.group(1) != "0"):
            continue
        best = m
    if best is None:
        return None
    it = best.group(1)
    pa = re.search(r'darktable:params="([^"]+)"', it)
    raw = bytearray(decode(pa.group(1)))
    struct.pack_into("<i", raw, ILLUMINANT_OFFSET, CAMERA)
    new_it = it[:pa.start(1)] + raw.hex() + it[pa.end(1):]
    return text[:best.start(1)] + new_it + text[best.end(1):]


def key(dng):
    return hashlib.md5(dng.encode()).hexdigest()[:16]


def render(job):
    dng, xmp, out, cfg = job
    if os.path.exists(out):
        return
    os.makedirs(cfg, exist_ok=True)
    subprocess.run(["nice", "-n", "15", DT, dng, xmp, out, "--width", "256", "--height", "256", "--hq", "false",
                    "--apply-custom-presets", "false", "--core", "--configdir", cfg, "--library", ":memory:"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)


def linear(path):
    from PIL import Image
    v = np.asarray(Image.open(path).convert("RGB"), np.float64) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def ratio(a_path, b_path):
    a, b = linear(a_path), linear(b_path)
    if a.shape != b.shape:
        return None
    ok = (a.max(-1) < 0.9) & (b.max(-1) < 0.9) & (a.min(-1) > 0.01) & (b.min(-1) > 0.01)
    if ok.sum() < 500:
        return None
    r = a[ok].sum(0) / b[ok].sum(0)
    return r / r[1], int(ok.sum())


def main():
    work, labels = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(work, "dtwb"), exist_ok=True)
    os.makedirs(os.path.join(work, "dtwb_xmp"), exist_ok=True)
    jobs, pairs = [], []
    for line in open(labels):
        dng = line.split("\t")[0]
        xmp = dng + ".xmp"
        if not os.path.exists(xmp):
            continue
        alt = as_shot_xmp(open(xmp, encoding="utf-8", errors="replace").read())
        if alt is None:
            continue
        k = key(dng)
        alt_path = os.path.join(work, "dtwb_xmp", k + ".xmp")
        open(alt_path, "w", encoding="utf-8").write(alt)
        user_out = os.path.join(work, "dtwb", k + "_user.jpg")
        shot_out = os.path.join(work, "dtwb", k + "_shot.jpg")
        cfg = os.path.join(work, "dtcfg", k[:1])
        jobs += [(dng, xmp, user_out, cfg + "u"), (dng, alt_path, shot_out, cfg + "s")]
        pairs.append((dng, user_out, shot_out))
    n = int(os.environ.get("DT_N", "0")) or len(jobs)
    with Pool(3) as p:
        for i, _ in enumerate(p.imap_unordered(render, jobs[:n])):
            if i % 50 == 0:
                print("rendered", i, "/", n, flush=True)
    with open(os.path.join(work, "dtwb_ratio.tsv"), "w") as f:
        for dng, u, s in pairs:
            if os.path.exists(u) and os.path.exists(s):
                got = ratio(u, s)
                if got:
                    r, px = got
                    f.write(f"{dng}\t{r[0]:.5f}\t{r[1]:.5f}\t{r[2]:.5f}\t{px}\n")
    print("done")


if __name__ == "__main__":
    main()

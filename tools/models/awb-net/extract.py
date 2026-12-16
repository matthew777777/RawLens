# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""DNGs (+ optional darktable labels) -> one npz of cell grids and metadata.

usage: extract.py OUT.pkl LIST.txt [LABELS.tsv]
LIST: one DNG path per line. LABELS: path, illuminant enum, x, y, T (xmp scan).
"""
import multiprocessing as mp
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dng_io  # noqa: E402


def one(path):
    try:
        tg = dng_io.tags(path)
        cm = dng_io.d65_matrix(tg)
        if cm is None:
            return None
        got = dng_io.cells(path)
        if got is None:
            return None
        cam, clipped = got
        m = dng_io.cam_to_canonical(cm)
        canon = cam @ m.T
        ev, hour, doy, flash = dng_io.meta(tg)
        asn = tg.get("as_shot")
        as_canon = (m @ asn) if asn is not None else None
        return dict(path=path, canon=canon, clipped=clipped, cm=cm, ev=ev, hour=hour, doy=doy, flash=flash,
                    as_shot=as_canon)
    except Exception as e:  # noqa: BLE001
        print("skip", path, e, file=sys.stderr)
        return None


def main():
    out, lst = sys.argv[1], sys.argv[2]
    labels = {}
    if len(sys.argv) > 3:
        for line in open(sys.argv[3]):
            p, il, x, y, t = line.rstrip("\n").split("\t")
            labels[p] = dng_io.xy_to_canonical(float(x), float(y))
    paths = [l.strip() for l in open(lst) if l.strip()]
    with mp.Pool(max(1, os.cpu_count() // 2)) as pool:
        rows = [r for r in pool.imap(one, paths, chunksize=4) if r is not None]
    for r in rows:
        r["label"] = labels.get(r["path"])
    with open(out, "wb") as f:
        pickle.dump(rows, f, protocol=4)
    print("wrote", out, len(rows), "images,", sum(r["label"] is not None for r in rows), "labelled")


if __name__ == "__main__":
    main()

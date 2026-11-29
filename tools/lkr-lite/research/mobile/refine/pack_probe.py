# SPDX-License-Identifier: Apache-2.0
"""Pack a Bayer-cell NPZ from refine_exported_motion.py for the residual probe.

The initial field is the reference-to-moving displacement supplied to the
residual stage, after any coarse matching and variational refinement.
"""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from refine_exported_motion import features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.input) as data:
        a, b, flow = (np.asarray(data[key], dtype=np.float32)
                      for key in ("reference", "moving", "initial"))
    h, w = flow.shape[:2]
    if (flow.shape != (h, w, 2) or a.shape != (h, w, 4) or b.shape != a.shape
            or (h | w) & 1 or min(h, w) < 16 or max(h, w) > 4096
            or not all(np.isfinite(z).all() for z in (a, b, flow))):
        parser.error("expected finite CFA quads and flow on an even 16–4096 cell grid")
    with args.output.open("wb") as f:
        np.asarray((w, h), dtype="<i4").tofile(f)
        for quad in (a, b):
            np.pad(features(quad), ((0, 0), (0, 0), (0, 1))).astype("<f4").tofile(f)
        flow.astype("<f4", copy=False).tofile(f)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
"""Pre-extract random square tiles from the Zurich Canon JPGs so KernelNet training
(oi10k.py --zurich) never decodes a 30 MP JPEG per step.

usage: zurich_tiles.py SRC_DIR OUT [--tiles 10] [--size 768] [--seed 7] [--quality 92]
Tile files are <stem>_<i>.jpg; oi10k --zurich groups by <stem> for the image-level split.
"""
import argparse, glob, os, time

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--tiles', type=int, default=10)
    ap.add_argument('--size', type=int, default=768)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--quality', type=int, default=92)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, '**', '*.jpg'), recursive=True))
    print(f'{len(files)} source images', flush=True)
    t0 = time.time(); done = 0
    for idx, f in enumerate(files):
        stem = os.path.splitext(os.path.basename(f))[0]
        rng = np.random.default_rng(a.seed * 100000 + idx)
        with Image.open(f) as im:
            w, h = im.size
            if min(w, h) < a.size:
                continue
            for i in range(a.tiles):
                dst = os.path.join(a.out, f'{stem}_{i}.jpg')
                if os.path.exists(dst):
                    continue
                x0 = int(rng.integers(0, w - a.size + 1)); y0 = int(rng.integers(0, h - a.size + 1))
                im.crop((x0, y0, x0 + a.size, y0 + a.size)).convert('RGB').save(
                    dst, quality=a.quality)
                done += 1
        if idx % 20 == 0 or idx == len(files) - 1:
            print(f'{idx + 1}/{len(files)} images, {done} tiles written, {time.time() - t0:.0f}s', flush=True)
    print(f'done: {done} tiles in {time.time() - t0:.0f}s -> {a.out}')


if __name__ == '__main__':
    main()

# SPDX-License-Identifier: Apache-2.0
"""D130: pixels stuck bright or dark, found in the burst itself and repaired before the merge.
A defect stands out from its 8 same-colour neighbours at the same sensor position in (nearly) every frame, and the 4 pixels next to it, of other
colours, show nothing: the lens spreads every real point of light over more than one pixel."""
import numpy as np

SHARE, SIGMAS, STEP, SPILL = 0.8, 6.0, 4.0, 0.15        # share of the frames; noise sigmas and least step (raw codes); light allowed next to it


def _ring(p):
    q = np.pad(p, 1, mode="reflect")
    h, w = p.shape
    return np.stack([q[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])


def find(raw, frames=8):
    """raw (F, H, W) Bayer codes -> sorted (y, x) of the defects. Frames spread over the burst."""
    idx = np.unique(np.linspace(0, len(raw) - 1, min(frames, len(raw))).astype(int))
    if len(idx) < 3:
        return np.zeros((0, 2), int)
    mean = np.zeros(raw.shape[1:], np.float32)
    for i in idx:
        mean += raw[i]
    mean /= len(idx)
    out = []
    for oy in (0, 1):
        for ox in (0, 1):
            p = mean[oy::2, ox::2]
            r = np.sort(_ring(p), 0)
            med, spread = (r[3] + r[4]) / 2, r[6] - r[1]
            over = np.maximum(p - r[7], r[0] - p)
            ys, xs = np.nonzero((over > STEP) & (np.abs(p - med) > 2.0 * spread + STEP))      # candidates from the mean; the rest is checked per frame
            for y, x in zip(ys, xs):
                Y, X = 2 * y + oy, 2 * x + ox
                if not (3 <= Y < raw.shape[1] - 3 and 3 <= X < raw.shape[2] - 3):
                    continue
                w = raw[idx, Y - 2:Y + 3:2, X - 2:X + 3:2].reshape(len(idx), 9).astype(np.float32)
                n = np.delete(w, 4, 1)
                sd = max(float(np.median(n.std(0, ddof=1))), 0.5)
                d = w[:, 4] - np.median(n, 1)
                s = np.sign(d.mean())
                least = max(SIGMAS * sd * (1.0 / len(idx) + 0.2 / len(idx)) ** 0.5, STEP)               # noise of the mean, and of the mean of its ring
                if s * d.mean() < least or (s * d > 0.3 * s * d.mean()).mean() < SHARE:
                    continue
                m = mean[Y - 3:Y + 4, X - 3:X + 4]
                side = [m[2, 3] - (m[0, 3] + m[2, 1] + m[2, 5]) / 3, m[4, 3] - (m[6, 3] + m[4, 1] + m[4, 5]) / 3,
                        m[3, 2] - (m[3, 0] + m[1, 2] + m[5, 2]) / 3, m[3, 4] - (m[3, 6] + m[1, 4] + m[5, 4]) / 3]
                if s * float(np.median(side)) > SPILL * s * d.mean():                              # light on the neighbours: a real point
                    continue
                out.append((Y, X))
    return np.array(sorted(out), int).reshape(-1, 2)


def repair(raw, at):
    """in place: median of the sound same-colour neighbours, per frame"""
    bad = {tuple(q) for q in at}
    H, W = raw.shape[1:]
    for y, x in at:
        n = [(y + dy, x + dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2) if (dy or dx) and 0 <= y + dy < H and 0 <= x + dx < W and (y + dy, x + dx) not in bad]
        if len(n) > 1:
            raw[:, y, x] = np.round(np.median(np.stack([raw[:, a, b] for a, b in n]), 0)).astype(raw.dtype)
    return raw

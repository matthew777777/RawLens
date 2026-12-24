# SPDX-License-Identifier: Apache-2.0
"""N2: coordinate conventions (M1.1, ledger D10 = MFSRv2-choice; equal to IPOL at s = 1).

Every module uses these functions; nothing else converts coordinates.

Raw grid (phase-normalised RGGB image, cfa.to_rggb):
    pixel (x, y) has its centre at the integer coordinate (x, y) and covers [x-1/2, x+1/2).
    x = column, y = row. Arrays are indexed [y, x].

Output grid at scale s (s = 1 or 2):
    output pixel (u, v) has its centre at raw coordinate ((u+1/2)/s - 1/2, (v+1/2)/s - 1/2).
    The output covers exactly the raw extent [-1/2, W-1/2) for any s (centre-aligned).

Quad grid (2x2-quad grey and half-res guide):
    quad (i, j) = raw pixels {2i, 2i+1} x {2j, 2j+1}; its centre is raw (2i+1/2, 2j+1/2) and it
    covers raw [2i-1/2, 2i+3/2). In RGGB, R sits at (2i, 2j), B at (2i+1, 2j+1).

Flow (sampling convention, used by alignment, robustness and merge alike):
    v_n(p) = the displacement such that the scene point seen at reference raw coordinate p is
    seen in frame n at p + v_n(p). Units: raw pixels. A frame whose content is translated by t
    (frame_n(x) = scene(x - t)) has v_n = t.

Gather (IPOL Alg.4 / Eq.6): output pixel -> p (reference raw coords) -> q = p + v_n(p) on frame
    n's own raw grid; the 3x3 nearest frame-n pixels around round(q) are the candidates, and
    their offset d = pixel - q is measured in frame-n coordinates.

Tiles (alignment): non-overlapping T x T tiles on the alignment grid. The alignment grid is the
    quad grid (grey_step 2, quad-average grey) or the raw grid (grey_step 1, full-res grey).
"""
import numpy as np


def out_to_raw(u, s):
    """Output-grid index/coordinate u at scale s -> raw coordinate."""
    return (np.asarray(u, dtype=np.float64) + 0.5) / s - 0.5


def raw_to_out(x, s):
    """Raw coordinate -> output-grid coordinate at scale s."""
    return s * (np.asarray(x, dtype=np.float64) + 0.5) - 0.5


def out_grid(h, w, s):
    """Raw coordinates (x, y), each (h*s, w*s), of all output pixel centres."""
    ys = out_to_raw(np.arange(h * s), s)
    xs = out_to_raw(np.arange(w * s), s)
    y, x = np.meshgrid(ys, xs, indexing="ij")
    return x, y


def raw_to_quad(x):
    """Raw coordinate -> continuous quad coordinate (quad centres at integers)."""
    return (np.asarray(x, dtype=np.float64) - 0.5) / 2.0


def quad_to_raw(q):
    """Quad coordinate -> raw coordinate of that point."""
    return 2.0 * np.asarray(q, dtype=np.float64) + 0.5


def quad_index(x):
    """Index of the quad whose area contains raw coordinate x."""
    return np.floor((np.asarray(x, dtype=np.float64) + 0.5) / 2.0).astype(np.int64)


def nearest_index(x):
    """Index of the raw pixel whose area [k-1/2, k+1/2) contains x (ties go up)."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5).astype(np.int64)


def tile_index(x, tile, grey_step):
    """Tile index along one axis for raw coordinate x; grey_step = 2 (quad grid) or 1 (raw)."""
    if grey_step == 2:
        g = quad_index(x)
    elif grey_step == 1:
        g = nearest_index(x)
    else:
        raise ValueError("grey_step must be 1 or 2")
    return g // tile


def tile_count(n_raw, tile, grey_step):
    """Number of tiles along an axis of n_raw raw pixels. A partial last tile counts (IPOL)."""
    g = n_raw // grey_step
    return -(-g // tile)


def nearest_3x3(qx, qy):
    """Candidates of the gather around frame-n coordinates (qx, qy) (same shapes).

    Returns (ix, iy, dx, dy), each with a trailing axis of 9: integer pixel indices of the 3x3
    neighbourhood centred on the nearest pixel, and d = pixel - q in frame-n coordinates.
    Indices may fall outside the image; the caller masks them.
    """
    cx = nearest_index(qx)[..., None]
    cy = nearest_index(qy)[..., None]
    oy, ox = np.divmod(np.arange(9), 3)
    ix = cx + (ox - 1)
    iy = cy + (oy - 1)
    dx = ix - np.asarray(qx, dtype=np.float64)[..., None]
    dy = iy - np.asarray(qy, dtype=np.float64)[..., None]
    return ix, iy, dx, dy

# SPDX-License-Identifier: Apache-2.0
"""N1: CFA layout and RAW normalisation (M1.1).

Conventions (ledger D10, MFSRv2-choice):
- A CFA pattern is a 4-letter string in raster order of the 2x2 cell at sensor (0, 0):
  "RGGB" means (0,0)=R, (1,0)=G, (0,1)=G, (1,1)=B with (x, y) = (column, row).
- Channels: 0 = R, 1 = G, 2 = B. The two greens are told apart by *site*:
  site = 2*(y % 2) + (x % 2) in the coordinates of the image being described.
- Phase normalisation never flips or resamples: it crops at most one leading row and one
  leading column so the result starts on R ("RGGB"). The crop offset (ox, oy) is returned and
  every coordinate in the pipeline is relative to the normalised image; add (ox, oy) to get
  back to the input image. A crop of an image moves its phase the same way.
- Black levels are given per site of the *input* image's own 2x2 cell (DNG BlackLevel with
  BlackLevelRepeatDim 2x2), so they are looked up with input coordinates.
"""
import numpy as np

CHANNEL = {"R": 0, "G": 1, "B": 2}
PATTERNS = ("RGGB", "GRBG", "GBRG", "BGGR")


def check_pattern(pattern):
    if pattern not in PATTERNS:
        raise ValueError(f"unsupported CFA pattern {pattern!r}; expected one of {PATTERNS}")
    return pattern


def site_index(x, y):
    """2x2 site of pixel (x, y): 0 = top-left, 1 = top-right, 2 = bottom-left, 3 = bottom-right."""
    return 2 * (np.asarray(y) % 2) + (np.asarray(x) % 2)


def crop_pattern(pattern, x0, y0):
    """Pattern of the image that starts at (x0, y0) of an image with `pattern`."""
    check_pattern(pattern)
    cell = [[pattern[2 * ((y0 + j) % 2) + ((x0 + i) % 2)] for i in range(2)] for j in range(2)]
    return cell[0][0] + cell[0][1] + cell[1][0] + cell[1][1]


def rggb_offset(pattern):
    """(ox, oy) in {0,1}^2 such that the image starting at (ox, oy) is RGGB."""
    check_pattern(pattern)
    for oy in (0, 1):
        for ox in (0, 1):
            if crop_pattern(pattern, ox, oy) == "RGGB":
                return ox, oy
    raise AssertionError("unreachable")


def channel_map(pattern, h, w):
    """(h, w) int array of channel indices (0 R, 1 G, 2 B) for an image with `pattern`."""
    check_pattern(pattern)
    lut = np.array([CHANNEL[c] for c in pattern])
    yy, xx = np.mgrid[0:h, 0:w]
    return lut[site_index(xx, yy)]


def channel_masks(pattern, h, w):
    """(3, h, w) bool masks for R, G, B."""
    cm = channel_map(pattern, h, w)
    return np.stack([cm == c for c in range(3)])


def to_rggb(raw, pattern):
    """Crop `raw` (h, w) so it starts on R. Returns (view, (ox, oy)); dimensions are made even.

    Even dimensions keep every 2x2 quad complete (quad/half-res maps, coords.py).
    """
    ox, oy = rggb_offset(pattern)
    h, w = raw.shape
    h2 = (h - oy) // 2 * 2
    w2 = (w - ox) // 2 * 2
    return raw[oy:oy + h2, ox:ox + w2], (ox, oy)


def normalize(raw, black, white, offset=(0, 0), clip=False):
    """N1: RAW counts -> float64 in units of (white - black), black subtracted per site.

    raw:    (h, w) integer or float array (already phase-normalised or not; see `offset`).
    black:  scalar or 4 values per site of the *input* sensor cell (raster order).
    white:  scalar white level (same for all sites).
    offset: (ox, oy) of `raw` inside the input image (from to_rggb), so black sites match.
    clip:   clip to [0, 1]. Default False: below-black noise is kept for statistics; use the
            masks to exclude saturated / black-clipped samples instead of clipping them.

    Returns (img, saturated, black_clipped) where the masks are bool (h, w).
    """
    raw = np.asarray(raw)
    black = np.broadcast_to(np.asarray(black, dtype=np.float64).ravel(), (4,)) \
        if np.size(black) in (1, 4) else None
    if black is None:
        raise ValueError("black must be a scalar or 4 per-site values")
    h, w = raw.shape
    ox, oy = offset
    yy, xx = np.mgrid[0:h, 0:w]
    b = black[site_index(xx + ox, yy + oy)]                 # per-pixel black of its sensor site
    scale = float(white) - b
    if np.any(scale <= 0):
        raise ValueError("white level must exceed every black level")
    rawf = raw.astype(np.float64)
    img = (rawf - b) / scale
    saturated = rawf >= float(white)
    # Black-clipped = at the sensor's hard floor, NOT "at or below black": below-black values are valid
    # noisy data (D16/D32). The floor is measured: the minimum raw value of each CFA site in this frame.
    # Clamping sensors pile up there (all clamped samples flagged); unclamped ones flag only the few
    # lowest noise samples; a floor above black (no dark content) flags nothing.
    site = site_index(xx + ox, yy + oy)
    floor = np.full(4, np.inf)
    for k in range(4):
        v = rawf[site == k]
        if v.size:
            floor[k] = v.min()
    black_clipped = (rawf <= floor[site]) & (floor[site] <= b)    # a floor above black is content, not clipping
    if clip:
        img = np.clip(img, 0.0, 1.0)
    return img, saturated, black_clipped


def mosaic(rgb, pattern="RGGB"):
    """Keep one channel per pixel of an (h, w, 3) image (paper Table-1 'discard 2 of 3')."""
    h, w, _ = rgb.shape
    cm = channel_map(pattern, h, w)
    return np.take_along_axis(rgb, cm[..., None], axis=2)[..., 0]

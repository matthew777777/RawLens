# SPDX-License-Identifier: Apache-2.0
"""DNG/RAW input for the reference (rawpy / LibRaw).

Reads only the CFA samples, CFA layout, black and white levels. Noise metadata (DNG NoiseProfile,
Camera2 SENSOR_NOISE_PROFILE) is never read: plan section 8 / ledger D15.
"""
import numpy as np
import rawpy

from . import cfa


class RawFrame:
    """One Bayer frame: raw counts (h, w), pattern string, per-site black (4), white."""

    def __init__(self, raw, pattern, black, white, path=None):
        self.raw, self.pattern, self.black, self.white, self.path = raw, pattern, black, white, path

    def normalized(self, clip=False):
        """Phase-normalised RGGB float image + masks + (ox, oy) offset (cfa.to_rggb)."""
        img, off = cfa.to_rggb(self.raw, self.pattern)
        n, sat, blk = cfa.normalize(img, self.black, self.white, offset=off, clip=clip)
        return n, sat, blk, off


def tag_black(path):
    """DNG BlackLevel of the CFA image as written, per site of its 2x2 cell in raster order; None when absent. LibRaw cuts it to whole
    counts: 63.93 read as 63 leaves 0.93 counts in every channel, which white balance turns into purple shadows (D100)."""
    import tifffile
    try:
        with tifffile.TiffFile(str(path)) as t:
            for p in t.pages:
                for q in [p] + list(p.pages or []):
                    if 50714 not in q.tags or 262 not in q.tags or int(q.tags[262].value) != 32803:
                        continue
                    v = np.atleast_1d(np.asarray(q.tags[50714].value, dtype=np.float64))
                    if int(q.tags[50714].dtype) in (5, 10):         # rational: numerator, denominator pairs
                        v = v[0::2] / v[1::2]
                    rep = tuple(np.atleast_1d(q.tags[50713].value)) if 50713 in q.tags else (1, 1)
                    if v.size == 1:
                        return np.full(4, v[0])
                    return v if v.size == 4 and rep == (2, 2) else None
    except (tifffile.TiffFileError, ValueError, ZeroDivisionError):
        pass                                                       # not a TIFF-based RAW: LibRaw's value stays
    return None


def read_raw(path):
    with rawpy.imread(str(path)) as r:
        desc = r.color_desc.decode()               # e.g. "RGBG"; raw_pattern indexes into it
        pat = np.asarray(r.raw_pattern)
        if pat.shape != (2, 2):
            raise ValueError(f"{path}: not a 2x2 Bayer CFA (pattern {pat.shape})")
        letters = "".join(desc[i] for i in (pat[0, 0], pat[0, 1], pat[1, 0], pat[1, 1]))
        cfa.check_pattern(letters)
        per_index = np.asarray(r.black_level_per_channel, dtype=np.float64)
        black = np.array([per_index[pat[0, 0]], per_index[pat[0, 1]], per_index[pat[1, 0]], per_index[pat[1, 1]]])
        raw = np.array(r.raw_image_visible, dtype=np.uint16, copy=True)
        white = float(r.white_level)
    exact = tag_black(path)
    if exact is not None and np.all(np.isfinite(exact)) and np.all(np.abs(exact - black) < 1.0):      # the same level, not rounded (D100)
        black = exact
    return RawFrame(raw, letters, black, white, path)


def read_colour(path):
    """As-shot white balance, colour matrix and rotation, for the 8-bit preview only (never for merging)."""
    with rawpy.imread(str(path)) as r:
        wb = np.asarray(r.camera_whitebalance, dtype=np.float64)[:3]
        ok = np.all(np.isfinite(wb)) and np.all(wb > 0)
        return {"wb": wb if ok else None, "cam_from_xyz": np.asarray(r.rgb_xyz_matrix)[:3], "flip": int(r.sizes.flip)}

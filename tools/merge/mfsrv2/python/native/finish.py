# SPDX-License-Identifier: Apache-2.0
"""After the merge: clipped highlights (D85), lens shading (D63, D65), linear DNG and JPEG preview, in strips. A 2x image of a 12.5 MP
burst is 50 MP; whole-image float64 arrays needed several times 1.2 GB there and pushed an 8 GB Mac into swap until it seemed to hang."""
import os

import numpy as np
import tifffile
from scipy.ndimage import binary_dilation

import pixel_colour
from mfsrv2 import cfa, imageio, opcodes, rawio, single

BLACK = 4096                     # F58: like a real RAW, black above zero so that noise below it is not cut off (black specks)
COPY = (271, 272, 274, 50708, 50721, 50722, 50723, 50724, 50778, 50779, 50728, 50964, 50965, 50730, 50727, 50729,
        33434, 33437, 34855)   # camera colour and orientation; shutter, aperture, ISO (readers meter night scenes with them)
EXIF = {"ExposureTime": (33434, 5, 1), "FNumber": (33437, 5, 1), "ISOSpeedRatings": (34855, 3, 1), "PhotographicSensitivity": (34855, 3, 1)}
ROWS = 256


def source_tags(path):
    got, exif = {}, {}
    with tifffile.TiffFile(path) as t:
        for p in t.pages:
            for q in [p] + list(p.pages or []):
                for tag in q.tags.values():
                    if tag.code in COPY and tag.code not in got:
                        v = tag.value
                        if isinstance(v, (tuple, list)) and v and isinstance(v[0], (tuple, list)):
                            v = tuple(x for pair in v for x in pair)
                        if tag.dtype in (5, 10) and not isinstance(v, (tuple, list)):
                            v = tuple(v)
                        got[tag.code] = (tag.code, tag.dtype, tag.count, v, True)
                    elif tag.code == 34665 and isinstance(tag.value, dict):       # most cameras keep the exposure in the EXIF block
                        for name, (code, dtype, count) in EXIF.items():
                            v = tag.value.get(name)
                            if v is not None:
                                v = v[0] if dtype == 3 and isinstance(v, (tuple, list)) else v
                                exif.setdefault(code, (code, dtype, count, v, True))
    return {**exif, **got}


def _ratios(tag):
    return np.array(tag[3][0::2], float) / np.array(tag[3][1::2], float)


class Finisher:
    """rgb: (H s, W s, 3) merge, may be a memory map. src: the reference DNG. shading: gain grid undone before the merge (D63) or None."""

    def __init__(self, rgb, s, src, shading=None, reference=None, highlights=True):
        self.rgb, self.s, self.tags, self.sh = rgb, s, pixel_colour.repair(source_tags(src)), shading
        H, W = rgb.shape[:2]
        fr = rawio.read_raw(src)
        off = cfa.to_rggb(fr.raw, fr.pattern)[1]
        g = opcodes.bayer_gains(src, H // s, W // s, off)            # D65: the camera's lens-shading map (F56: its RAW is unshaded)
        self.lens = None if g is None else g.astype(np.float32)
        self.wb = _ratios(self.tags[50728]) if 50728 in self.tags else None                          # AsShotNeutral
        w = (self.wb[1] / self.wb[0], self.wb[1] / self.wb[2]) if self.wb is not None else single.white_balance(reference())
        self.k = np.array([w[0], 1.0, w[1]])
        self.chroma = self._rim_chroma() if highlights else None

    def _undone(self, ys, xs):
        f = 2 * self.s
        return self.sh[np.ix_(ys // f, xs // f)][..., None].astype(float)

    def _clipped(self, ys, xs):
        w = self.rgb[ys[0]:ys[-1] + 1:max(ys[1] - ys[0], 1) if len(ys) > 1 else 1][:, xs].astype(np.float64) * self.k
        cl = self.k if self.sh is None else self.k / self._undone(ys, xs)    # D63 divided the RAW by the brightening: clip = 1 / it
        return w, np.clip((w / cl - single.CLIP_LO) / (single.CLIP_HI - single.CLIP_LO), 0.0, 1.0)

    def _rim_chroma(self):
        """D85 statistics (single.highlight_opposed): mean colour offset on the rim of the clipped areas; None when nothing is clipped."""
        H, W = self.rgb.shape[:2]
        xs, tot, n, found = np.arange(W), np.zeros(3), 0, False
        for y in range(0, H, ROWS):
            y1 = min(y + ROWS, H)
            a, b = max(y - 3, 0), min(y1 + 3, H)
            w, u = self._clipped(np.arange(a, b), xs)
            c = (u > 0).any(-1)
            found |= bool(c[y - a:y1 - a].any())
            if not c.any():
                continue
            ring = (binary_dilation(c, iterations=3) & ~binary_dilation(c, iterations=1))[y - a:y1 - a]
            v = w[y - a:y1 - a][ring]
            tot, n = tot + (v - (v.sum(-1, keepdims=True) - v) / 2).sum(0), n + len(v)
        return tot / max(n, 1) if found else None

    def rows(self, ys, xs):
        """Finished linear values at rows ys (evenly spaced) and columns xs."""
        if self.chroma is None:
            o = self.rgb[ys[0]:ys[-1] + 1:max(ys[1] - ys[0], 1) if len(ys) > 1 else 1][:, xs].astype(np.float64)
        else:
            w, u = self._clipped(ys, xs)
            o = (w + u * np.maximum((w.sum(-1, keepdims=True) - w) / 2 + self.chroma - w, 0.0)) / self.k
        if self.sh is not None:
            o *= self._undone(ys, xs)
        if self.lens is not None:
            o *= self.lens[np.ix_(ys // self.s, xs // self.s)]
        return o

    def write(self, dng, jpg=None):
        H, W = self.rgb.shape[:2]
        xs, sub = np.arange(W), self.rows(np.arange(0, H, 4), np.arange(0, W, 4))
        k = max(1.0, float(np.quantile(sub.max(-1), 0.9999)) / 0.98)         # headroom for the lens map; told to the reader below
        cm = _ratios(self.tags[50721]).reshape(3, 3) if 50721 in self.tags else None
        wb = 1.0 / self.wb if self.wb is not None else None
        look = lambda v, e: imageio.preview(v, wb, cm, exposure=e)
        ev = imageio.preview_exposure(sub, wb, cm)
        a, p = np.empty((H, W, 3), "<u2"), np.empty((H, W, 3), np.uint8) if jpg else None
        for y in range(0, H, ROWS):
            ys = np.arange(y, min(y + ROWS, H))
            v = self.rows(ys, xs)
            a[ys] = np.round(np.clip(BLACK + v / k * (65535.0 - BLACK), 0.0, 65535.0))     # F58: noise below black is kept
            if jpg:
                p[ys] = look(v, ev)
        tags = dict(self.tags)
        if k > 1.0:
            old = tags.get(50730)
            e = (old[3][0] / old[3][1] if old and isinstance(old[3], (tuple, list)) else 0.0) + np.log2(k)
            tags[50730] = (50730, 10, 1, (int(round(e * 1000)), 1000), True)
        extra = [(50706, 1, 4, (1, 4, 0, 0), True), (50707, 1, 4, (1, 1, 0, 0), True), (50717, 4, 3, (65535,) * 3, True),
                 (50714, 3, 3, (BLACK,) * 3, True), (50708, 2, 0, tags.pop(50708)[3] if 50708 in tags else "MFSRv2", True)]
        part = dng + ".part"                                                     # never leave half a DNG under the final name
        tifffile.imwrite(part, a, photometric=34892, planarconfig="contig", subfiletype=0, software="MFSRv2", extratags=extra + list(tags.values()), metadata=None)
        os.replace(part, dng)
        del a
        if jpg:
            from PIL import Image
            Image.fromarray(np.ascontiguousarray(imageio.rotate(p, self.tags.get(274, (0, 0, 0, 1))[3]))).save(jpg, quality=92)

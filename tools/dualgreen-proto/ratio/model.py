import sys, inspect, numpy as np
import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import proto as P, app_path as A, green4 as G4
S = P.S

def load(dng):
    import rawpy
    with rawpy.imread(dng) as r:
        raw = r.raw_image_visible.astype(np.float32); cols = r.raw_colors_visible.copy()
        bl = np.array(r.black_level_per_channel, np.float32); wh = float(r.white_level)
        wb = np.array(r.camera_whitebalance[:3], np.float32)
    h, w = raw.shape
    c = np.clip((raw - np.take(bl, cols)) / (wh - bl.mean()), 0, 1)
    oy, ox = [(y, x) for y in (0, 1) for x in (0, 1) if cols[y, x] == 0][0]
    c = c[oy:h - 2 + oy, ox:w - 2 + ox]
    gains = wb / wb[1] if wb[1] > 0 else np.array([2, 1, 1.6], np.float32)
    return c.astype(np.float32), gains.astype(np.float32)

_s = inspect.getsource(A.app_chroma).replace('def app_chroma(', 'def app_chroma_noclip(') \
    .replace('np.clip(np.stack([r,g,b],-1),0,1)', 'np.clip(np.stack([r,g,b],-1),0,4)')
_ns = dict(A.__dict__); exec(_s, _ns); app_chroma_noclip = _ns['app_chroma_noclip']

def mhc(c): return app_chroma_noclip(c, A.app_green(c))

def cd_bil(c, g):
    h, w = c.shape; R, B, G = P.masks(h, w)
    out = [None, g, None]
    for i, M in ((0, R), (2, B)):
        d = np.where(M, c - g, 0.0)
        d = 0.5 * S(d, 0, -1) + d + 0.5 * S(d, 0, 1); d = 0.5 * S(d, -1, 0) + d + 0.5 * S(d, 1, 0)
        out[i] = g + d
    return np.clip(np.stack(out, -1), 0, 4)

def dg(c): return cd_bil(c, G4.eg(c))

def desat(rgb, gains, lo=0.70, hi=0.99):
    neutral = gains.min() / gains
    t = np.clip((rgb - lo) / (hi - lo), 0, 1); wb = t * t * (3 - 2 * t)
    bl = wb.max(-1)[..., None]
    return rgb * (1 - bl) + neutral * bl

def show(rgb, gains, ev=0.0):
    lin = np.clip(rgb * gains * 2 ** ev, 0, 1)
    s = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(lin, 1 / 2.4) - 0.055)
    return (s * 255 + 0.5).astype(np.uint8)
def dgr(c):
    import fixes as F; return F.dg_ratio(c)

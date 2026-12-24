#!/usr/bin/env python3
"""numpy model of our CFHD intra forward transform (YUV 4:2:2, 10-bit).
Matches the CineForm SDK maths: level 1 spatial 2/6 (tagged frame wavelet), level 2 spatial with the 10-bit prescale (>>2), level 3 spatial.
Used to check our understanding against SDK streams (cfhd_parse.py)."""
import numpy as np

def dbs(x, s):  # border rounding: floor, as the SDK's SSE paths do (0 mismatches)
    return x >> s

def filt26(x, pre=False):
    """2/6 analysis along the last axis -> (low, high). pre = 10-bit prescale."""
    x = x.astype(np.int64)
    if pre:
        low = (x[..., 0::2] + x[..., 1::2] + 3) >> 2
        x = (x + 3) >> 2
    else:
        low = x[..., 0::2] + x[..., 1::2]
    e, o = x[..., 0::2], x[..., 1::2]
    n = e.shape[-1]
    high = np.empty_like(e)
    # interior: floor((-l[i-1] + l[i+1] + 4) / 8) + e - o, with l = pair sums
    l = e + o
    high[..., 1:n - 1] = ((-l[..., 0:n - 2] + l[..., 2:n] + 4) >> 3) + e[..., 1:n - 1] - o[..., 1:n - 1]
    high[..., 0] = dbs(5 * x[..., 0] - 11 * x[..., 1] + 4 * x[..., 2] + 4 * x[..., 3] - x[..., 4] - x[..., 5] + 4, 3)
    m = x.shape[-1] - 2
    high[..., n - 1] = dbs(11 * x[..., m] - 5 * x[..., m + 1] - 4 * x[..., m - 1] - 4 * x[..., m - 2]
                           + x[..., m - 3] + x[..., m - 4] + 4, 3)
    return low, high

def vfilt26(x):
    l, h = filt26(np.swapaxes(x, -1, -2))
    return np.swapaxes(l, -1, -2), np.swapaxes(h, -1, -2)

def quant(v, q, mid):
    if q <= 1: return v.astype(np.int64)
    mult = (1 << 16) // q
    a = np.abs(v).astype(np.int64)
    r = ((a + mid) * mult) >> 16
    return np.where(v < 0, -r, r)

def forward(plane, quants, mid_fn=lambda q: q // 2 - 1 if q // 2 else 0):
    """plane: 2-D int array (10-bit). quants: {subband: q}. Returns dict."""
    p = plane.astype(np.int64)
    out = {}
    # level 1 (tagged as the frame wavelet, type 5): for progressive input the
    # SDK runs the same spatial 2/6 as the other levels, without prescale
    lo, hi = filt26(p)
    ll1, hl1 = vfilt26(lo)
    lh1, hh1 = vfilt26(hi)
    out[7], out[8], out[9] = lh1, hl1, hh1
    # level 2: horizontal with prescale, then vertical
    lo, hi = filt26(ll1, pre=True)
    ll2, hl2 = vfilt26(lo)          # vertical high of horizontal low = band 2
    lh2, hh2 = vfilt26(hi)          # vertical low of horizontal high = band 1
    out[4], out[5], out[6] = lh2, hl2, hh2
    lo, hi = filt26(ll2)
    ll3, hl3 = vfilt26(lo)
    lh3, hh3 = vfilt26(hi)
    out[1], out[2], out[3] = lh3, hl3, hh3
    out[0] = ll3
    q = {k: quant(v, quants[k], mid_fn(quants[k])) if k else v for k, v in out.items()}
    return q

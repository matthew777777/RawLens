# SPDX-License-Identifier: Apache-2.0
"""Per-lens softness profile for the v2 deblur network (plan B9, 2026-12-19).

Blind, from ordinary photos (no chart): each raw frame's green (2 x 2 Bayer average, half size) is cut into patches; in each patch
the blur along the radial and the tangential direction (relative to the image centre) is estimated with Polyblur's edge rule
(Delbracio et al. 2021, section 4: sigma^2 = c^2 / f^2 - b^2, f = the strongest normalised directional gradient, c 0.362, b 0.468),
using a high percentile instead of the maximum against noise. Patches without strong edges are skipped. Per radius ring the
median over all patches of all frames of one lens is kept. The lens's extra softness (sharpest quarter of patches per ring, calibrated: est^2 - est0^2 = 1.9 extra^2) in
sensor px, sagittal (radial) and tangential. The deblur network reads it (x output scale) as its lens input.
  lens_profile.py OUT.json DIR_OR_DNG [...]       (one lens per call: same camera model and focal length)
"""
import sys, json, glob, os, math
import numpy as np, rawpy, cv2

C, B = 0.362, 0.468
RINGS = np.linspace(0, 1, 6)          # ring edges in r = distance / half diagonal


def green(path):
    with rawpy.imread(path) as r:
        raw = r.raw_image_visible.astype(np.float32); col = r.raw_colors_visible
        bl = float(np.mean(r.black_level_per_channel)); wl = float(r.white_level)
    h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2; raw = (raw[:h, :w] - bl) / (wl - bl); col = col[:h, :w]
    g = (np.where((col == 1) | (col == 3), raw, 0).reshape(h // 2, 2, w // 2, 2).sum((1, 3)) / 2.0).astype(np.float32)
    return np.clip(g, 0, 1)


def sigma_dir(p, ux, uy):
    gx = cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3) / 8
    f = np.percentile(np.abs(gx * ux + gy * uy), 99.7)
    return math.sqrt(max(C * C / max(f, 1e-6) ** 2 - B * B, 0.0)) if f > 0 else float('nan')


def measure(paths, P=96):
    rows = []
    for path in paths:
        g = green(path); g = (cv2.GaussianBlur(g, (0, 0), 0.5) ** (1 / 2.2)).astype(np.float32)   # light noise guard, perceptual-ish levels
        H, W = g.shape; cy, cx = H / 2, W / 2; hd = math.hypot(cy, cx)
        for y in range(0, H - P, P):
            for x in range(0, W - P, P):
                p = g[y:y + P, x:x + P]; lo, hi = np.percentile(p, (1, 99))
                if hi - lo < 0.15: continue                                   # no strong edge
                p = np.clip((p - lo) / (hi - lo), 0, 1).astype(np.float32)
                dy, dx = y + P / 2 - cy, x + P / 2 - cx; r = math.hypot(dy, dx) / hd
                ux, uy = (dx / max(math.hypot(dx, dy), 1e-6), dy / max(math.hypot(dx, dy), 1e-6)) if r > 0.02 else (1.0, 0.0)
                rows.append((r, sigma_dir(p, ux, uy), sigma_dir(p, -uy, ux)))
    return np.array(rows)


def main():
    out = sys.argv[1]; paths = []
    for a in sys.argv[2:]: paths += sorted(glob.glob(os.path.join(a, '*.dng'))) if os.path.isdir(a) else [a]
    def flat(f):
        try:
            with rawpy.imread(f) as r: return r.raw_image_visible.ndim == 2 and r.raw_colors_visible is not None
        except Exception: return False
    paths = [f for f in paths if flat(f)]
    R = measure(paths); prof = []
    for lo, hi in zip(RINGS[:-1], RINGS[1:]):
        m = (R[:, 0] >= lo) & (R[:, 0] < hi)
        q25 = lambda v: float(np.nanpercentile(v, 25))   # sharpest quarter: the lens's limit, not defocused backgrounds
        prof.append({'r': round(float((lo + hi) / 2), 2), 'n': int(m.sum()), 'sag': q25(R[m, 1]) if m.any() else None,
                     'tan': q25(R[m, 2]) if m.any() else None})
    c = prof[0]; s0 = min(c['sag'], c['tan'])
    for q in prof:
        for k in ('sag', 'tan'):   # calibrated on Open Images with known blur: est^2 - est0^2 = 1.9 x extra^2 (half-size px); x 2 = sensor px
            q[k + '_extra'] = round(2 * math.sqrt(max(q[k] ** 2 - s0 ** 2, 0) / 1.9), 3) if q[k] is not None else None
    json.dump({'frames': len(paths), 'rings': prof}, open(out, 'w'), indent=1)
    for q in prof: print(q)


if __name__ == '__main__':
    main()

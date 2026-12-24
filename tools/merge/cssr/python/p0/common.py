# SPDX-License-Identifier: Apache-2.0
"""CSSR P0 harness: synthetic bursts with non-rigid "wind" motion and exact flow labels, plus a hook that
multiplies a per-frame weight into today's MFSRv2 merge (merge.accumulate). Uses the MFSRv2 Python package
(tools/merge/mfsrv2/python) as the shared front end; nothing else is changed in it.
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

MF = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../mfsrv2/python"))
sys.path[:0] = [MF, MF + "/bench", MF + "/bench/out/m2a-prototypes"]
from gen import honest                                   # noqa: E402
from mfsrv2 import cfa, coords, merge, metrics, noise, pipeline, robust   # noqa: E402
import bench_util                                        # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
CACHE = os.path.join(OUT, "bursts")
OI = os.environ.get("OI10K_DIR", os.path.expanduser("~/RawLens-prior/data/oi10k"))
PHOTOS = {"foliage": "99c364f9e4d8568d", "castle": "3fde41c4a96fb79b", "boards": "5956ac9691ffc8ef",
          "market": "0609190cd084ede9", "print": "1bc332d93a2993fc", "bicycle": "7c633886e0af1bf4"}
NOISE = {"day": "lapis_day", "dusk": "lapis_dusk", "night": "lapis_night"}


# ---------------------------------------------------------------- wind field

class Wind:
    """Per-frame smooth random displacement d_k(p) in scene (reference raw) coordinates, inside a soft mask.

    amp: rms displacement (raw px) where the mask is 1; corr: spatial correlation (raw px, Gaussian sigma);
    frame 0 has none. Temporally independent per frame (gusts), the case tile flow + time smoothing cannot follow.
    """

    def __init__(self, n, h, w, amp, corr, seed, mask="lower", pad=24):
        rng = np.random.default_rng(seed + 1000)
        self.pad = pad
        H, W = h + 2 * pad, w + 2 * pad
        y, x = np.mgrid[:H, :W].astype(float) - pad
        if mask == "lower":                              # static top, wind bottom, soft 24 px band at the middle
            m = np.clip((y - h * 0.5) / 24.0 + 0.5, 0.0, 1.0)
        elif mask == "all":
            m = np.ones((H, W))
        else:
            raise ValueError(mask)
        self.f = np.zeros((n, 2, H, W))
        for k in range(1, n):
            for c in range(2):
                z = gaussian_filter(rng.normal(size=(H, W)), corr, mode="wrap")
                self.f[k, c] = amp * m * z / z.std()

    def at(self, k, px, py):
        if k == 0:
            return np.zeros(px.shape), np.zeros(py.shape)
        c = [py + self.pad, px + self.pad]
        return (map_coordinates(self.f[k, 0], c, order=1, mode="nearest"),
                map_coordinates(self.f[k, 1], c, order=1, mode="nearest"))


def _render(scene, params, centre, wind, k, xs, ys, pixel, S):
    ox, oy = honest._subsample(S, 1.0)
    X, Y = xs[..., None] + pixel * ox, ys[..., None] + pixel * oy
    qx, qy = honest.inverse(params, centre, X, Y)
    px, py = qx.copy(), qy.copy()
    for _ in range(3):                                   # p + d(p) = q, fixed point (smooth, small d)
        dx, dy = wind.at(k, px, py)
        px, py = qx - dx, qy - dy
    return scene.sample(px, py).mean(axis=-2)


def wind_burst(hr, K, h, w, n, seed, s, nz, amp, corr, mask="lower", sigma_px=1.5, roll_deg=0.3, S=4):
    """Like honest.make_burst (RGGB, Poisson-Gauss noise, exposure jitter 3 %) with a Wind field."""
    rng = np.random.default_rng(seed)
    margin = honest.required_margin(h, w, K, 4 * sigma_px + np.deg2rad(roll_deg) * 4 * np.hypot(h, w) / 2 + 4 * amp + 2)
    need = (h * K + 2 * margin, w * K + 2 * margin)
    y0, x0 = (hr.shape[0] - need[0]) // 2, (hr.shape[1] - need[1]) // 2
    if y0 < 0 or x0 < 0:
        raise ValueError("HR content too small")
    scene = honest.Scene(hr[y0:y0 + need[0], x0:x0 + need[1]], K, margin)
    params = honest.trajectory(n, rng, sigma_px, 0.7, roll_deg)
    centre = ((w - 1) / 2.0, (h - 1) / 2.0)
    a, b = honest.NOISE_PRESETS[NOISE[nz]]
    gains = np.ones(n)
    gains[1:] = 1 + rng.uniform(-0.03, 0.03, n - 1)
    wind = Wind(n, h, w, amp, corr, seed, mask)
    yy, xx = np.mgrid[:h, :w].astype(float)
    cm = cfa.channel_map("RGGB", h, w)
    raws, flows = [], []
    for k in range(n):
        rgb = _render(scene, params[k], centre, wind, k, xx, yy, 1.0, S)
        sig = np.take_along_axis(rgb, cm[..., None], axis=2)[..., 0] * gains[k]
        y = a * rng.poisson(np.maximum(sig, 0) / a) + rng.normal(0, np.sqrt(b), sig.shape)
        raws.append(np.clip(np.round(64 + y * 959), 0, 1023).astype(np.uint16))
        dx, dy = wind.at(k, xx, yy)                      # reference pixel p = x0 lands at M_k(p + d_k(p))
        mx, my = honest.forward(params[k], centre, xx + dx, yy + dy)
        flows.append(np.stack([mx - xx, my - yy], -1))
    gx, gy = coords.out_grid(h, w, s)
    gt = _render(scene, (0.0, 0.0, 0.0), centre, wind, 0, gx, gy, 1.0 / s, S)
    clean0 = _render(scene, (0.0, 0.0, 0.0), centre, wind, 0, xx, yy, 1.0, S)   # reference RGB at raw pixels (for oracle g)
    return dict(raw=np.stack(raws), flows=np.stack(flows).astype(np.float32), gt=gt.astype(np.float32),
                clean0=clean0.astype(np.float32), noise=np.array([a, b]))


def scene_burst(name, nz, s, amp, corr, mask="lower", seed=71, N=256, F=12):
    """Cached wind burst of a gate scene: photos (K=2) or charts (K=4) as MFSRv2's vs.py uses them."""
    os.makedirs(CACHE, exist_ok=True)
    p = f"{CACHE}/W_{name}_{nz}_{s}_{amp}_{corr}_{mask}_{seed}.npz"
    if os.path.exists(p):
        z = np.load(p)
        return {k: z[k] for k in z.files}
    if name in PHOTOS:
        hr, K = honest.load_still(f"{OI}/{PHOTOS[name]}.jpg"), 2
    else:
        kind = {"texture": "noise_texture", "edge": "slanted_edge", "star": "siemens", "flat": "colour_patches"}[name]
        K = 4
        m = 2 * honest.required_margin(N, N, K, 20)
        hr = honest.chart(kind, N * K + m, N * K + m, seed=seed)
    z = wind_burst(hr, K, N, N, F, seed, s, nz, amp, corr, mask)
    np.savez_compressed(p, **z)
    return z


def normalised(raw):
    return [(q.astype(float) - 64) / 959 for q in raw]


def noise_model(J, raw):
    return pipeline.estimate_noise(J, [(q > 0) & (q < 1023) for q in raw], noise.quantisation_floor(1023, 64))


# ---------------------------------------------------------------- merge hook

class Hook:
    """merge.accumulate wrapper: r -> r * weight_fn(k, v) for moving frame k (1-based), v = the flow used (raw px)."""

    def __init__(self):
        self.fn, self.sig, self.flow, self.k, self.kept, self.used = None, None, None, 0, [], {}

    def __enter__(self):
        self._orig = merge.accumulate
        hook = self

        def acc(a, Jm, tf, om, r, **kw):
            hook.k += 1
            if hook.fn is not None:
                H, W = r.shape
                y, x = np.mgrid[:H, :W].astype(float)
                v = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
                r = r * hook.fn(hook.k, v, r)
            hook.kept.append(float(r.mean()))
            if hook.sig is None and hook.flow is None:
                return hook._orig(a, Jm, tf, om, r, **kw)
            H, W = r.shape
            y, x = np.mgrid[:H, :W].astype(float)
            vt = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
            Sg = hook.sig(hook.k, vt) if hook.sig else np.zeros((H, W, 3))
            fields = hook.flow if not callable(hook.flow) else {hook.k: hook.flow(hook.k, vt, tf, Jm)}
            if callable(hook.flow):
                hook.used[hook.k] = fields[hook.k]
            from mfsrv2 import kernel
            fetch0 = kernel.fetch
            for sl, xo, yo in merge._chunks(H, W, a.s):
                vv = robust.at_tiles(tf.flow, xo, yo, tf.tile, tf.grey_step)
                if hook.flow is not None:                   # per-pixel flow at the output pixel's reference position
                    fk = fields[hook.k]
                    vv = np.stack([merge._nearest(fk[..., c], xo, yo) for c in range(2)], -1)
                add = np.stack([merge._nearest(Sg[..., c], xo, yo) for c in range(3)], -1)
                kernel.fetch = lambda om_, xn, yn, interp="bilinear", _a=add: fetch0(om_, xn, yn, interp) + _a
                try:
                    merge._gather(a.num[sl], a.den[sl], Jm, om, xo + vv[..., 0], yo + vv[..., 1], merge._nearest(r, xo, yo))
                finally:
                    kernel.fetch = fetch0
            a.Rc += r
        merge.accumulate = acc
        return self

    def __exit__(self, *e):
        merge.accumulate = self._orig

    def run(self, J, m, s, fn=None, sig=None, flow=None):
        self.fn, self.sig, self.flow, self.k, self.kept, self.used = fn, sig, flow, 0, [], {}
        out, info = pipeline.merge_burst(J, m, pipeline.mfsrv2(s))
        return out, info, float(np.mean(self.kept))


def scores(out, gt, split=None, border=16):
    """PSNR overall, PSNR of the static top / wind bottom halves (split = row on the output grid), checker / zipper energy
    of the error (bench_util.chk on out - gt, as the MFSRv2 ledger reports it)."""
    e = out - gt
    b = border
    ps = lambda z: 10 * np.log10(1.0 / max(float(np.mean(z ** 2)), 1e-20))
    res = dict(psnr=ps(e[b:-b, b:-b]))
    if split is not None:
        res["static"] = ps(e[b:split - b, b:-b])
        res["wind"] = ps(e[split + b:-b, b:-b])
    res["chk"], res["zip"] = checker(e)
    if split is not None:
        res["chk_wind"], res["zip_wind"] = checker(e[split:])
    return res


def checker(e, b=8):
    """Absolute checker / zipper amplitude of an error image (x1000): demodulate at (pi, pi) and at (pi, 0) / (0, pi),
    low-pass (sigma 1.5), mean magnitude. bench_util.chk divides by the local level, which is ~0 for an error image."""
    H, W = e.shape[:2]
    y, x = np.mgrid[:H, :W]
    dem = lambda m: float(np.mean(np.abs(np.stack([gaussian_filter(e[..., c] * m, 1.5) for c in range(e.shape[-1])], -1))[b:-b, b:-b])) * 1e3
    return dem((-1.0) ** (x + y)), max(dem((-1.0) ** x), dem((-1.0) ** y))


# ---------------------------------------------------------------- dense mode: our flow drives the whole MFSRv2 frame step

class Dense:
    """Replaces MFSRv2's motion after its own fine_motion step with a per-pixel field (tile = 1 raw px), so the
    rejection (robustness, edge test), colour steps and gather all use it, not just the gather (Hook).
    fn(k, vt, tf, Gn) -> (H, W, 2) raw-px field, k = 1-based moving frame, vt = MFSRv2's own field per pixel.
    The block span (motion prior) stays MFSRv2's, expanded per pixel. D44 cross-tile check off (no tiles)."""

    def __init__(self, fn):
        self.fn, self.k, self.used = fn, 0, {}

    def __enter__(self):
        from mfsrv2 import align
        self._orig, self._align = align.fine_motion, align
        me = self

        def fm(tf, span, G1, Gn, nv):
            tf, span = me._orig(tf, span, G1, Gn, nv)
            me.n += 1
            me.k = (me.n - 1) % (me.frames - 1) + 1          # D64b runs the frame loop twice: same frames again
            H, W = me.shape
            y, x = np.mgrid[:H, :W].astype(float)
            vt = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
            sp = robust.at_tiles(span, x, y, tf.tile, tf.grey_step)
            v = me.used[me.k] if me.k in me.used else me.fn(me.k, vt, tf, Gn)
            me.used[me.k] = v
            from dataclasses import replace
            return replace(tf, flow=v, tile=1, grey_step=1), sp
        align.fine_motion = fm
        return self

    def __exit__(self, *e):
        self._align.fine_motion = self._orig

    def run(self, J, m, s):
        self.k, self.n, self.used, self.shape, self.frames = 0, 0, {}, J[0].shape, len(J)
        from dataclasses import replace
        out, info = pipeline.merge_burst(J, m, replace(pipeline.mfsrv2(s), cross_check=False))
        return out, info

# SPDX-License-Identifier: Apache-2.0
"""M1.2b: aperture-integrated ("honest") synthetic bursts with known truth.

Unlike the Table-1 protocol (integer NN shifts), every frame here integrates a continuous scene
over each sensor pixel's aperture at a fractional, per-frame camera pose, so SR has to be earned.

Scene: a linear-RGB HR image with pitch 1/K raw pixel. The continuous scene is its bilinear
    interpolant; scene coordinate p (reference raw coordinates, coords.py) maps to HR coordinate
    coords.raw_to_out(p, K) + margin.
Camera: frame n maps a reference point p to frame coordinates x = M_n(p) = R(theta_n)(p - c) + c + t_n
    (hand-tremor AR(1) translation + small roll). Frame 0 is the reference: M_0 = identity.
Objects: discs that move in scene coordinates by o_n (frame 0: o_0 = 0) and occlude the background.
Pixel value: mean over an S x S grid of points of the pixel's aperture (fill factor f) in frame
    coordinates, each mapped back to the scene; optional OLPF = Gaussian blur of the HR scene.
Flow label (sampling convention): v_n(p) = M_n(p + o_n [p on an object]) - p at reference pixel centres.
Noise (normalised units): y = g_n * signal; y_noisy = a * Poisson(y / a) + N(0, b) [+ row offsets];
    raw = round(black + y_noisy * (white - black)), clipped to [0, white]. g_n = exposure jitter.
    The (a, b) used here are *generator* settings (noise_for_iso is provisional until the M1.3
    burst fit on the gate set); the pipeline never reads them, it estimates its own (plan §8).
GT at scale s: the reference scene (objects at frame 0) integrated over each output pixel (pitch 1/s,
    fill 1), full RGB, no OLPF.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from mfsrv2 import cfa, coords


# ---------------------------------------------------------------- scene

class Scene:
    def __init__(self, hr, K, margin_hr):
        """hr: (H, W, 3) linear RGB; K: HR pixels per raw pixel; margin_hr: HR pixels before raw 0."""
        self.hr = np.asarray(hr, dtype=np.float64)
        self.K = K
        self.margin = margin_hr
        self.clamped = 0

    def sample(self, px, py):
        """Bilinear scene value at reference raw coordinates (any shape) -> (..., 3)."""
        H, W, _ = self.hr.shape
        hx = coords.raw_to_out(px, self.K) + self.margin
        hy = coords.raw_to_out(py, self.K) + self.margin
        out = (hx < 0) | (hy < 0) | (hx > W - 1) | (hy > H - 1)
        self.clamped += int(out.sum())
        hx, hy = np.clip(hx, 0, W - 1), np.clip(hy, 0, H - 1)
        x0, y0 = np.minimum(np.floor(hx).astype(np.int64), W - 2), np.minimum(np.floor(hy).astype(np.int64), H - 2)
        fx, fy = (hx - x0)[..., None], (hy - y0)[..., None]
        a, b = self.hr[y0, x0], self.hr[y0, x0 + 1]
        c, d = self.hr[y0 + 1, x0], self.hr[y0 + 1, x0 + 1]
        return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def required_margin(h, w, K, max_shift_px):
    """HR margin (pixels) so that frames of h x w raw pixels moving by <= max_shift_px stay inside."""
    return int(np.ceil((max_shift_px + 2) * K))


# ---------------------------------------------------------------- motion

def trajectory(n, rng, sigma_px=2.0, rho=0.7, roll_deg=0.0):
    """Per-frame (tx, ty, theta). AR(1) hand tremor scaled to stationary std sigma_px; frame 0 = identity."""
    step = sigma_px * np.sqrt(1 - rho ** 2)
    t = np.zeros((n, 2))
    th = np.zeros(n)
    cur = rng.normal(0, sigma_px, 2)
    cur_th = rng.normal(0, np.deg2rad(roll_deg)) if roll_deg > 0 else 0.0
    base, base_th = cur.copy(), cur_th
    for k in range(n):
        if k:
            cur = rho * cur + rng.normal(0, step, 2)
            if roll_deg > 0:
                cur_th = rho * cur_th + rng.normal(0, np.deg2rad(roll_deg) * np.sqrt(1 - rho ** 2))
        t[k], th[k] = cur - base, cur_th - base_th
    return np.column_stack([t, th])


def forward(params, centre, px, py):
    """x = M(p) = R(theta)(p - c) + c + t."""
    tx, ty, th = params
    cs, sn = np.cos(th), np.sin(th)
    dx, dy = px - centre[0], py - centre[1]
    return cs * dx - sn * dy + centre[0] + tx, sn * dx + cs * dy + centre[1] + ty


def inverse(params, centre, x, y):
    """p = M^-1(x) = R(-theta)(x - c - t) + c."""
    tx, ty, th = params
    cs, sn = np.cos(th), np.sin(th)
    dx, dy = x - centre[0] - tx, y - centre[1] - ty
    return cs * dx + sn * dy + centre[0], -sn * dx + cs * dy + centre[1]


# ---------------------------------------------------------------- rendering

def _subsample(S, fill):
    o = fill * ((np.arange(S) + 0.5) / S - 0.5)
    oy, ox = np.meshgrid(o, o, indexing="ij")
    return ox.ravel(), oy.ravel()


def render(scene, objects, params, centre, obj_disp, xs, ys, pixel, S=8, fill=1.0, field=None):
    """Mean scene radiance over the aperture of pixels centred at frame coords (xs, ys) (same shape).

    pixel: pixel pitch in frame coordinates (1 for sensor pixels, 1/s for GT output pixels).
    objects: list of dicts {centre: (x, y), radius, scene: Scene-like, gain: (3,)}; obj_disp: (n_obj, 2).
    """
    ox, oy = _subsample(S, fill)
    X = xs[..., None] + pixel * ox
    Y = ys[..., None] + pixel * oy
    if field is not None:                    # non-rigid scene motion (wind, ripples): frame-coordinate displacement (2, h, w)
        from scipy.ndimage import map_coordinates
        c = [np.clip(Y, 0, field.shape[1] - 1), np.clip(X, 0, field.shape[2] - 1)]
        X = X + map_coordinates(field[0], c, order=1, mode="nearest")
        Y = Y + map_coordinates(field[1], c, order=1, mode="nearest")
    px, py = inverse(params, centre, X, Y)
    val = scene.sample(px, py)
    for o, d in zip(objects, obj_disp):
        qx, qy = px - d[0], py - d[1]
        inside = (qx - o["centre"][0]) ** 2 + (qy - o["centre"][1]) ** 2 < o["radius"] ** 2
        if inside.any():
            val[inside] = o["scene"].sample(qx[inside], qy[inside]) * np.asarray(o["gain"])
    return val.mean(axis=-2)


# Measured on the gate set (spatial stage-1 fit, mosaic-average (a, b), normalised units; 2026-12-16,
# research/data/noise_spatial_gate_2026-12-16.txt). Use these instead of an ISO formula: EXIF ISO does not
# track the measured gain (lapis ISO 1113 night a = 3.3e-3 > ISO 4653 dusk a = 1.3e-3).
NOISE_PRESETS = {
    "pixel_day": (1.6e-4, 5e-7),         # HDR+ subset, ISO 40-100 (9 bursts: a 1.1-2.3e-4)
    "lapis_day": (1.5e-5, 5e-7),         # Redmi lapis binned 12.5 MP, ISO 50 (9 bursts: a 0.6-2.2e-5)
    "lapis_dusk": (1.3e-3, 6e-6),        # dusk_road_194618, ISO 4653
    "lapis_night": (3.3e-3, 1e-6),       # night_building_0332xx, ISO 1113, 1/14 s
}


def noise_for_iso(iso):
    """Provisional generator noise (normalised units): a ~ ISO, b ~ ISO^1.2; ISO 50 = (2.5e-5, 5e-7).

    Replace with the gate-set burst-fit table from M1.3 (recorded in DEVIATIONS.md).
    """
    r = iso / 50.0
    return 2.5e-5 * r, 5e-7 * r ** 1.2


def make_burst(hr, h, w, n, seed, K=4, s=2, sigma_px=2.0, rho=0.7, roll_deg=0.0, objects=(),
               obj_velocity=(), iso=None, noise=None, exposure_jitter=0.03, olpf_sigma=0.0,
               row_noise=0.0, fill=1.0, S=8, black=64, white=1023, label="", margin=None, wind=None):
    """Render an n-frame RGGB burst of h x w raw pixels from HR linear-RGB content `hr`.

    objects: list of {centre, radius, content (HR array, same K), gain}; obj_velocity: per object
    (vx, vy) raw px per frame in scene coordinates. margin: HR pixels of `hr` before raw coordinate
    -1/2 (default: the minimum for the motion). Returns a dict with raw frames (u16), labels and GT.
    """
    rng = np.random.default_rng(seed)
    hr = np.asarray(hr, dtype=np.float64)
    if olpf_sigma > 0:
        hr = gaussian_filter(hr, sigma=(olpf_sigma * K, olpf_sigma * K, 0), mode="nearest")
    max_shift = 4 * sigma_px + abs(np.deg2rad(roll_deg) * 4) * np.hypot(h, w) / 2 \
        + (max((np.hypot(*v) for v in obj_velocity), default=0.0) * n)
    need_margin = required_margin(h, w, K, max_shift)
    if margin is None:
        margin = need_margin
    elif margin < need_margin:
        raise ValueError(f"margin {margin} < required {need_margin} HR px for this motion")
    need = (h * K + 2 * margin, w * K + 2 * margin)
    if hr.shape[0] < need[0] or hr.shape[1] < need[1]:
        raise ValueError(f"HR content {hr.shape[:2]} too small, need {need}")
    hr = hr[:need[0], :need[1]]
    scene = Scene(hr, K, margin)
    objs = []
    for o in objects:
        c = np.asarray(o["content"], dtype=np.float64)[:need[0], :need[1]]
        objs.append({"centre": o["centre"], "radius": o["radius"], "scene": Scene(c, K, margin),
                     "gain": o.get("gain", (1.0, 1.0, 1.0))})
    vel = np.asarray(obj_velocity, dtype=np.float64).reshape(-1, 2) if len(objects) else np.zeros((0, 2))
    disp = np.arange(n)[:, None, None] * vel[None]                  # (n, n_obj, 2), o_0 = 0
    params = trajectory(n, rng, sigma_px, rho, roll_deg)
    centre = ((w - 1) / 2.0, (h - 1) / 2.0)
    if isinstance(noise, str):
        noise = NOISE_PRESETS[noise]
    if noise is None and iso is not None:
        noise = noise_for_iso(iso)
    gains = np.ones(n)
    if exposure_jitter > 0:
        gains[1:] = 1 + rng.uniform(-exposure_jitter, exposure_jitter, n - 1)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cm = cfa.channel_map("RGGB", h, w)
    fields = wind_fields(h, w, n, rng, **wind) if wind else [None] * n
    raws, clean, flows, occl = [], [], [], []
    on_obj_ref = np.zeros((h, w), bool)
    for o in objs:
        on_obj_ref |= (xx - o["centre"][0]) ** 2 + (yy - o["centre"][1]) ** 2 < o["radius"] ** 2
    for k in range(n):
        rgb = render(scene, objs, params[k], centre, disp[k], xx, yy, 1.0, S, fill, field=fields[k])
        sig = np.take_along_axis(rgb, cm[..., None], axis=2)[..., 0] * gains[k]
        clean.append(sig)
        if noise is not None:
            a, b = noise
            y = a * rng.poisson(np.maximum(sig, 0) / a) + rng.normal(0, np.sqrt(b), sig.shape)
            if row_noise > 0:
                y = y + rng.normal(0, row_noise, (h, 1))
        else:
            y = sig
        raws.append(np.clip(np.round(black + y * (white - black)), 0, white).astype(np.uint16))
        # flow labels at reference pixel centres
        fx, fy = xx.copy(), yy.copy()
        for o, d in zip(objs, disp[k]):
            m = (xx - o["centre"][0]) ** 2 + (yy - o["centre"][1]) ** 2 < o["radius"] ** 2
            fx[m] += d[0]
            fy[m] += d[1]
        if fields[k] is not None:
            fx, fy = fx + fields[k][0], fy + fields[k][1]
        mx, my = forward(params[k], centre, fx, fy)
        flows.append(np.stack([mx - xx, my - yy], axis=-1))
        occ = np.zeros((h, w), bool)
        for o, d in zip(objs, disp[k]):
            occ |= ~on_obj_ref & ((xx - d[0] - o["centre"][0]) ** 2 + (yy - d[1] - o["centre"][1]) ** 2 < o["radius"] ** 2)
        occl.append(occ)

    gx, gy = coords.out_grid(h, w, s)
    gt = render(scene, objs, (0.0, 0.0, 0.0), centre, disp[0], gx, gy, 1.0 / s, S, 1.0)
    return {
        "raw": np.stack(raws), "clean": np.stack(clean), "flows": np.stack(flows), "occlusion": np.stack(occl),
        "on_object": on_obj_ref, "gt": gt, "scale": s, "params": params, "gains": gains,
        "noise": noise, "black": np.full(4, float(black)), "white": float(white), "pattern": "RGGB",
        "label": label, "clamped_lookups": scene.clamped,
        "wind_mask": (np.hypot(*np.max(np.abs(np.stack([f for f in fields if f is not None])), 0)) > 0.05) if wind else np.zeros((h, w), bool),
    }


def wind_fields(h, w, n, rng, amp=0.8, scale=4.0, rho=0.6, cover=0.5, ripple=False):
    """Per-frame non-rigid displacement fields (2, h, w), frame 0 = 0 (the reference defines the truth).

    Leaves / grass: isotropic random field, correlation length `scale` raw px; ripples: travelling waves along a random
    direction with wavelength ~ 4 * scale. Amplitude `amp` raw px (rms over the moving region), AR(1) over frames with `rho`,
    confined to random blobs covering ~`cover` of the frame (soft edge), so rigid and moving content share one burst.
    """
    from scipy.ndimage import gaussian_filter
    blob = gaussian_filter(rng.normal(size=(h, w)), max(h, w) / 10)
    mask = np.clip((blob - np.quantile(blob, 1 - cover)) / (blob.std() * 0.15 + 1e-9), 0, 1)
    def one():
        if ripple:
            th = rng.uniform(0, np.pi); lam = 4 * scale * rng.uniform(0.7, 1.4)
            yy, xx = np.mgrid[0:h, 0:w]; ph = (np.cos(th) * xx + np.sin(th) * yy) * 2 * np.pi / lam + rng.uniform(0, 2 * np.pi)
            env = 1 + 0.5 * gaussian_filter(rng.normal(size=(h, w)), 3 * scale)
            f = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph)]) * env
        else:
            f = np.stack([gaussian_filter(rng.normal(size=(h, w)), scale) for _ in range(2)])
        return f / max(float(np.sqrt((f ** 2).sum(0).mean())), 1e-9)
    cur, out = one(), [np.zeros((2, h, w))]
    for _ in range(1, n):
        cur = rho * cur + np.sqrt(1 - rho ** 2) * one()
        out.append(cur * amp * mask)
    return out


# ---------------------------------------------------------------- procedural HR content (linear RGB)

def _aa(fn, H, W, ss=4):
    """Anti-aliased evaluation of fn(x, y) -> (..., 3) on an H x W HR grid, ss x ss supersampling."""
    o = (np.arange(ss) + 0.5) / ss - 0.5
    acc = np.zeros((H, W, 3))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    for dy in o:
        for dx in o:
            acc += fn(xx + dx, yy + dy)
    return acc / ss ** 2


def chart(kind, H, W, seed=0):
    """HR linear-RGB test content: zoneplate, siemens, slanted_edge, noise_texture, colour_patches, text."""
    rng = np.random.default_rng(seed)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    if kind == "zoneplate":
        k = np.pi / max(H, W)          # local frequency reaches HR Nyquist at the half-diagonal
        f = lambda x, y: np.repeat((0.35 + 0.3 * np.cos(k * ((x - cx) ** 2 + (y - cy) ** 2)))[..., None], 3, -1)
        return _aa(f, H, W)
    if kind == "siemens":
        def f(x, y):
            th = np.arctan2(y - cy, x - cx)
            v = 0.3 + 0.25 * np.sign(np.sin(36 * th))
            return np.stack([v * 0.9, v, v * 0.8], -1)
        return _aa(f, H, W)
    if kind == "slanted_edge":
        a = np.deg2rad(5.0)
        def f(x, y):
            side = (np.cos(a) * (x - cx) + np.sin(a) * (y - cy)) > 0
            return np.where(side[..., None], [0.55, 0.6, 0.5], [0.08, 0.1, 0.12])
        return _aa(f, H, W)
    if kind == "noise_texture":
        fy = np.fft.fftfreq(H)[:, None]
        fx = np.fft.fftfreq(W)[None, :]
        amp = 1.0 / np.maximum(np.hypot(fx, fy), 1.0 / max(H, W))
        out = np.empty((H, W, 3))
        base = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((H, W)))))
        for c in range(3):
            tint = np.real(np.fft.ifft2(amp * np.exp(2j * np.pi * rng.random((H, W)))))
            v = base + 0.3 * tint
            out[..., c] = (v - v.mean()) / (4 * v.std())
        return np.clip(0.3 + 0.25 * out, 0.01, 0.95)
    if kind == "colour_patches":
        cols = np.array([[0.7, 0.05, 0.05], [0.05, 0.6, 0.08], [0.05, 0.08, 0.7], [0.75, 0.65, 0.04],
                         [0.6, 0.05, 0.55], [0.04, 0.55, 0.6], [0.02, 0.02, 0.02], [0.85, 0.85, 0.85]])
        n = 4
        iy = (np.arange(H)[:, None] * n // H)
        ix = (np.arange(W)[None, :] * n // W)
        return cols[(iy * n + ix) % len(cols)]
    if kind == "text":
        from PIL import Image, ImageDraw, ImageFont
        im = Image.new("L", (W, H), 220)
        d = ImageDraw.Draw(im)
        try:
            font = ImageFont.load_default(size=max(8, H // 40))
        except TypeError:
            font = ImageFont.load_default()
        words = "MFSRv2 handheld burst super resolution 0123456789 Wronski IPOL kernel robustness"
        y = 2
        step = max(10, H // 30)
        while y < H - step:
            d.text((2, y), words[rng.integers(0, 20):] + " " + words, fill=int(rng.integers(10, 80)), font=font)
            y += step
        v = (np.asarray(im, dtype=np.float64) / 255.0) ** 2.2
        return np.stack([v, v, v], -1)
    raise ValueError(f"unknown chart {kind!r}")


def srgb_to_linear(v):
    v = np.asarray(v, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def load_still(path):
    """8-bit sRGB still (e.g. Open Images) -> linear RGB float64 HR content."""
    from PIL import Image
    return srgb_to_linear(np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0)

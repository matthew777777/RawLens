# SPDX-License-Identifier: Apache-2.0
"""Exact torch replica of MobileMerge's 2x KERNEL-REGRESSION GREEN (merge_app.comp pad[4] = 1, KernelNet map pad[6] = 2), for
training KernelNet through the path production actually runs (research, 2026-12-09).

Per output pixel hr (2w x 2h), lr = (hr + 0.5) / 2:
  comparison frame k (merge_app):  local_r = bilinear(r_k * blur_k on the gw grid, clamp(lr / 2 - 0.5)); F = cubic B-spline
    (flowWeights) of the tile flow at lr / tile - 0.5; mov = lr + F (out of the frame -> nothing). Covariance: the KernelNet map
    looked up at lr (cdiv 4, quarter grid, int() truncation as GLSL). Green taps: the 5 x 5 green sites around floor(mov),
    w = exp(-0.5 d' C^-1 d) local_r beta_k; then the rawr normalisation sc = (1 / max(sum w / (local_r beta_k), 0.1))^0.5.
  reference, frame weight != 1 (merge_app, mode 3): as above with F = 0, local_r = 1, beta_0, fallback (C x 2) where the
    accumulated coverage < 4.
  reference, frame weight == 1 (merge_app_ref): 7 x 7 window, all green sites, w = exp(-0.5 z) fade(dx) fade(dy), fallback as above.
G = sum num / sum den.
Blend (cov.w = a, the learned weight or the period guard): merge_app mixes each frame's kernel green toward the INTERPOLATED green
(interpolateGreen: guarded rotated-lattice cubic + directional full-green cubic, the cubic path production runs without kernel
green), numerator and weight together: accI = pi sqrt(det) local_r beta, valI = accI interp(mov). a = 1 everywhere = production.
"""
import numpy as np, torch, torch.nn.functional as F


def flow_weights(t):
    u = 1 - t
    return torch.stack([u ** 3, 4 - 6 * t * t + 3 * t ** 3, 1 + 3 * t + 3 * t * t - 3 * t ** 3, t ** 3], -1) / 6


def fade(x):
    a = x.abs(); t = ((a - 2.5) / 1.0).clamp(0, 1)
    return 1 - t * t * (3 - 2 * t)


def bilin_clamped(img, qx, qy):
    """GLSL-style bilinear with q clamped to [0, size - 1] (merge_app local_r / needsFallback). img (H, W[, C])."""
    H, W = img.shape[:2]
    qx = qx.clamp(0, W - 1); qy = qy.clamp(0, H - 1)
    x0 = qx.long().clamp(max=W - 1); y0 = qy.long().clamp(max=H - 1)
    x1 = (x0 + 1).clamp(max=W - 1); y1 = (y0 + 1).clamp(max=H - 1)
    fx = qx - x0; fy = qy - y0
    if img.dim() == 3: fx = fx[..., None]; fy = fy[..., None]
    a = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    b = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return a * (1 - fy) + b * fy


def cov_lookup(cov, lx, ly, cdiv):
    """merge_app's covariance fetch: kj = c / cdiv - 0.5, fx = kj - int(kj) (truncation), x0 = max(int(kj), 0), x1 = min(x0 + 1, cgw - 1)."""
    H, W = cov.shape[:2]
    kj = lx / cdiv - 0.5; ki = ly / cdiv - 0.5
    tj = torch.trunc(kj); ti = torch.trunc(ki)
    fx = (kj - tj)[..., None]; fy = (ki - ti)[..., None]
    x0 = tj.long().clamp(min=0); y0 = ti.long().clamp(min=0)
    x0c = x0.clamp(max=W - 1); y0c = y0.clamp(max=H - 1)
    x1 = (x0 + 1).clamp(max=W - 1); y1 = (y0 + 1).clamp(max=H - 1)
    a = cov[y0c, x0c] * (1 - fx) + cov[y0c, x1] * fx
    b = cov[y1, x0c] * (1 - fx) + cov[y1, x1] * fx
    return a * (1 - fy) + b * fy


def tile_flow(flow, lx, ly, T):
    """merge_app's F: 4 x 4 cubic B-spline over the tile flow grid (fty, ftx, 2) at g = lr / T - 0.5."""
    fty, ftx = flow.shape[:2]
    gx = lx / T - 0.5; gy = ly / T - 0.5
    bx = torch.floor(gx).long(); by = torch.floor(gy).long()
    wx = flow_weights(gx - bx); wy = flow_weights(gy - by)
    out = torch.zeros(*lx.shape, 2, dtype=lx.dtype, device=lx.device)
    for y in range(4):
        row = (by + y - 1).clamp(0, fty - 1)
        for x in range(4):
            col = (bx + x - 1).clamp(0, ftx - 1)
            out = out + (wx[..., x] * wy[..., y])[..., None] * flow[row, col]
    return out


def green_taps(cfa, mx, my, ixx, ixy, iyy, R, parity_window):
    """(sum w v, sum w) over green sites around floor(mov). parity_window: merge_app's 5 x 5 stride-2 walk; else merge_app_ref's
    full 7 x 7 window with the fade weights."""
    H, W = cfa.shape
    cj = mx.long(); ci = my.long()                      # int() of a non-negative float = floor
    mj = mx - 0.5; mi = my - 0.5
    num = torch.zeros_like(mx); den = torch.zeros_like(mx)
    for di in range(-R, R + 1):
        i2 = ci + di
        dy = i2.to(mx.dtype) - mi
        oky = (i2 >= 0) & (i2 < H)
        for dj in range(-R, R + 1):
            j = cj + dj
            green = ((j + i2) & 1) == 1
            ok = oky & green & (j >= 0) & (j < W)
            dx = j.to(mx.dtype) - mj
            z = (ixx * dx * dx + 2 * ixy * dx * dy + iyy * dy * dy).clamp_min(0)
            w = torch.exp(-0.5 * z)
            if not parity_window: w = w * fade(dx) * fade(dy)
            w = w * ok
            v = cfa[i2.clamp(0, H - 1), j.clamp(0, W - 1)]
            num = num + w * v; den = den + w
    return num, den


def merge_green(frames, flows, r, blur, beta, cov, coverage, T, cdiv=4.0, scale=2, ref_narrow=None, y0=0, x0=0, oh=None, ow=None):
    """frames (K, h, w) with frames[0] = reference; flows: K-1 tile flows (fty, ftx, 2); r: K-1 maps (gh, gw) BEFORE the blur
    weight; blur (K-1,), beta (K,) frame weights; cov: KernelNet map (cgh, cgw, 3); coverage (gh, gw). Output crop [y0:y0+oh,
    x0:x0+ow] of the 2x grid. Returns (G, num, den)."""
    K, h, w = frames.shape
    dev = frames.device; dt = frames.dtype
    oh = oh or h * scale; ow = ow or w * scale
    hy, hx = torch.meshgrid(torch.arange(y0, y0 + oh, device=dev, dtype=dt), torch.arange(x0, x0 + ow, device=dev, dtype=dt), indexing='ij')
    lx = (hx + 0.5) / scale; ly = (hy + 0.5) / scale
    c = cov_lookup(cov, lx, ly, cdiv)
    det = c[..., 0] * c[..., 2] - c[..., 1] ** 2
    num = torch.zeros_like(lx); den = torch.zeros_like(lx)
    for k in range(1, K):
        rk = bilin_clamped(r[k - 1] * blur[k - 1], lx * 0.5 - 0.5, ly * 0.5 - 0.5)
        Fk = tile_flow(flows[k - 1], lx, ly, T)
        mx = lx + Fk[..., 0]; my = ly + Fk[..., 1]
        inside = (mx >= 0) & (mx < w) & (my >= 0) & (my < h) & (rk > 0)
        inv = 1.0 / det
        ixx, ixy, iyy = inv * c[..., 2], -inv * c[..., 1], inv * c[..., 0]
        gn, gd = green_taps(frames[k], mx.clamp(0, w - 1e-3), my.clamp(0, h - 1e-3), ixx, ixy, iyy, 2, True)
        rb = rk * beta[k]
        gn = gn * rb; gd = gd * rb
        sc = (1.0 / (gd / rb.clamp_min(1e-30)).clamp_min(0.1)) ** 0.5
        num = num + gn * sc * inside; den = den + gd * sc * inside
    # reference: last (mode 3)
    narrow = (beta[0] == 1.0) if ref_narrow is None else ref_narrow
    fb = bilin_clamped(coverage, lx * 0.5 - 0.5, ly * 0.5 - 0.5) < 4.0
    inv = torch.where(fb, 0.5, 1.0) / det
    ixx, ixy, iyy = inv * c[..., 2], -inv * c[..., 1], inv * c[..., 0]
    if narrow:
        gn, gd = green_taps(frames[0], lx, ly, ixx, ixy, iyy, 3, False)
    else:
        gn, gd = green_taps(frames[0], lx, ly, ixx, ixy, iyy, 2, True)
        b0 = beta[0]
        gn = gn * b0; gd = gd * b0
        sc = (1.0 / (gd / b0).clamp_min(0.1)) ** 0.5
        gn = gn * sc; gd = gd * sc
    num = num + gn; den = den + gd
    return num / den.clamp_min(1e-30), num, den


def luma_frame_weights(frames, retention=0.5):
    """LumaFrameWeights.forBurst."""
    kept = min(frames, 6); sel = [False] * frames
    if kept == 1: sel[0] = True
    else:
        for i in range(kept): sel[int(np.floor(i * (frames - 1) / (kept - 1) + 0.5))] = True
    return [1 - retention + (retention * frames / kept if s else 0.0) for s in sel]


def colour_diff(cfa, wb):
    """colour_diff.comp: (cd, full green). cd = raw at green sites, (row even ? wbR : wbB) raw - g_HA at R/B sites; full green =
    raw at green sites, dirGreen of the 4 axial neighbours (mirrored at the frame edge) elsewhere."""
    H, W = cfa.shape
    P = F.pad(cfa[None, None], (2, 2, 2, 2), mode='reflect')[0, 0]
    at = lambda dy, dx: P[2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
    l, r, u, d = at(0, -1), at(0, 1), at(-1, 0), at(1, 0)
    dh, dv = (l - r).abs(), (u - d).abs()
    wh, wv = 1 / (1e-8 + dh * dh), 1 / (1e-8 + dv * dv)
    full_rb = (wh * (l + r) + wv * (u + d)) / (2 * (wh + wv))
    lapH = 2 * cfa - at(0, -2) - at(0, 2); lapV = 2 * cfa - at(-2, 0) - at(2, 0)
    gh = (l + r) / 2 + lapH / 4; gv = (u + d) / 2 + lapV / 4
    eh = dh + lapH.abs(); ev = dv + lapV.abs()
    g = torch.where(eh < ev, gh, torch.where(ev < eh, gv, (gh + gv) / 2))
    yy, xx = torch.meshgrid(torch.arange(H, device=cfa.device), torch.arange(W, device=cfa.device), indexing='ij')
    rb = ((xx + yy) & 1) == 0
    wbm = torch.where((yy & 1) == 0, wb[0], wb[1])
    cd = torch.where(rb, wbm * cfa - g, cfa)
    full = torch.where(rb, full_rb, cfa)
    return cd, full


def green_cubic(t):
    a = -1.5
    n0, n1 = t, 1 - t; f0, f1 = 1 + t, 2 - t
    n0 = ((a + 2) * n0 - (a + 3)) * n0 * n0 + 1; n1 = ((a + 2) * n1 - (a + 3)) * n1 * n1 + 1
    f0 = ((a * f0 - 5 * a) * f0 + 8 * a) * f0 - 4 * a; f1 = ((a * f1 - 5 * a) * f1 + 8 * a) * f1 - 4 * a
    return torch.stack([f0, n0, n1, f1], -1)


def interp_green(cd, full, px, py):
    """merge_app interpolateGreen at positions (px, py) (+0.5 centres). cd = the merge's comp_ image, full = green_."""
    H, W = cd.shape
    def sensor(j, i):   # sensorGreen: parity-preserving clamp
        jp, ip = j & 1, i & 1
        return cd[torch.minimum(torch.maximum(i, ip), H - 2 + ip), torch.minimum(torch.maximum(j, jp), W - 2 + jp)]
    def anyg(j, i):
        jc = j.clamp(0, W - 1); ic = i.clamp(0, H - 1)
        inside = (j >= 0) & (j < W) & (i >= 0) & (i < H)
        g = ((j + i) & 1) == 1
        dg = (lambda l, r, u, d: (lambda dh, dv: ((1 / (1e-8 + dh * dh)) * (l + r) + (1 / (1e-8 + dv * dv)) * (u + d)) /
              (2 * (1 / (1e-8 + dh * dh) + 1 / (1e-8 + dv * dv))))((l - r).abs(), (u - d).abs()))(
              sensor(j - 1, i), sensor(j + 1, i), sensor(j, i - 1), sensor(j, i + 1))
        return torch.where(inside, full[ic, jc], torch.where(g, sensor(j, i), dg))
    nx = torch.floor(px).long(); ny = torch.floor(py).long()
    nx = nx - ((nx + ny) & 1)
    dx = (sensor(nx - 1, ny) - sensor(nx + 1, ny)).abs(); dy = (sensor(nx, ny - 1) - sensor(nx, ny + 1)).abs()
    strong = torch.maximum(dx, dy)
    axial = 1 - torch.minimum(dx, dy) / strong.clamp_min(1e-8)
    ss = lambda e0, e1, x: (lambda t: t * t * (3 - 2 * t))(((x - e0) / (e1 - e0)).clamp(0, 1))
    guard = ss(0.01, 0.05, strong) * ss(0.35, 0.65, axial)
    sx, sy = px - 0.5, py - 0.5
    # measured: rotated green lattice
    qx = 0.5 * (sx + sy - 1); qy = 0.5 * (sx - sy - 1)
    bx = torch.floor(qx).long(); by = torch.floor(qy).long()
    wx = green_cubic(qx - bx); wy = green_cubic(qy - by)
    meas = torch.zeros_like(px); lo = torch.full_like(px, 3.4e38); hi = torch.full_like(px, -3.4e38)
    for y in range(4):
        for x in range(4):
            sxl = bx + x - 1; syl = by + y - 1
            c = sensor(sxl + syl + 1, sxl - syl)
            meas = meas + wx[..., x] * wy[..., y] * c; lo = torch.minimum(lo, c); hi = torch.maximum(hi, c)
    meas = torch.minimum(torch.maximum(meas, lo), hi)
    bx = torch.floor(sx).long(); by = torch.floor(sy).long()
    wx = green_cubic(sx - bx); wy = green_cubic(sy - by)
    val = torch.zeros_like(px); lo = torch.full_like(px, 3.4e38); hi = torch.full_like(px, -3.4e38)
    for y in range(4):
        for x in range(4):
            c = anyg(bx + x - 1, by + y - 1)
            val = val + wx[..., x] * wy[..., y] * c; lo = torch.minimum(lo, c); hi = torch.maximum(hi, c)
    val = torch.minimum(torch.maximum(val, lo), hi)
    return torch.where(guard >= 1, val, meas + (val - meas) * guard)


def floor_cells(flows, T, cgh, cgw, h0=0.62, h1=0.75, mode='prefix', coverage=None):
    """blend_floor.comp: per frame (index 0 = reference, then comparison frames) a quarter-grid floor on cov.w from the sub-pixel
    hole (hole.py) of the reference + frames merged so far (prefix; 'full' = all frames, oracle). Reference: all frames, and
    1 - smoothstep(1, 3, coverage) (only the reference left -> interpolated green)."""
    import hole
    fl = [f.detach().cpu().numpy() if torch.is_tensor(f) else f for f in flows]
    ty, tx = fl[0].shape[:2]
    jj = np.minimum((4 * np.arange(cgw) + 2) // T, tx - 1); ii = np.minimum((4 * np.arange(cgh) + 2) // T, ty - 1)
    F = np.stack([f.reshape(-1, 2) for f in fl], 1)
    S = np.concatenate([np.zeros((F.shape[0], 1, 2)), F], 1)
    def cells(n):
        h = hole.hole(S[:, :n + 1]).reshape(ty, tx); return hole.floor_of(h, h0, h1)[ii][:, jj]
    K = len(fl) + 1
    out = [None] * K
    full = cells(K - 1)
    for k in range(1, K): out[k] = full if mode == 'full' else cells(k)
    ref = full
    if coverage is not None:
        c = coverage.detach().cpu().numpy() if torch.is_tensor(coverage) else coverage   # half-res
        H2, W2 = c.shape
        cc = c[np.minimum(2 * ii[:, None] + 1, H2 - 1), np.minimum(2 * jj[None, :] + 1, W2 - 1)]
        ref = np.maximum(ref, 1 - hole.floor_of(cc, 1.0, 3.0))
    out[0] = ref
    return out


def merge_green_blend(frames, flows, r, blur, beta, cov4, coverage, T, wb, cdiv=4.0, scale=2, y0=0, x0=0, oh=None, ow=None, cdf=None,
                      floors=None):
    """merge_green with the per-pixel blend a = cov4[..., 3] toward interpolateGreen (merge_app pad[7]/cov.w). cdf: optional
    precomputed [(cd, full)] per frame."""
    K, h, w = frames.shape
    dev = frames.device; dt = frames.dtype
    oh = oh or h * scale; ow = ow or w * scale
    hy, hx = torch.meshgrid(torch.arange(y0, y0 + oh, device=dev, dtype=dt), torch.arange(x0, x0 + ow, device=dev, dtype=dt), indexing='ij')
    lx = (hx + 0.5) / scale; ly = (hy + 0.5) / scale
    c = cov_lookup(cov4, lx, ly, cdiv)
    a = c[..., 3]
    def a_of(k):   # cov.w after blend_floor for frame k: max(network a, floor) at the cell level, then bilinear
        if floors is None: return a
        fk = torch.as_tensor(floors[k], device=dev, dtype=cov4.dtype)
        return cov_lookup(torch.cat([cov4[..., :3], torch.maximum(cov4[..., 3:], fk[..., None])], -1), lx, ly, cdiv)[..., 3]
    det = c[..., 0] * c[..., 2] - c[..., 1] ** 2
    sdet = torch.sqrt(det.clamp_min(0)) * np.pi
    if cdf is None: cdf = [colour_diff(frames[k], wb) for k in range(K)]
    num = torch.zeros_like(lx); den = torch.zeros_like(lx)
    def blend(k, mx, my, gn, gd, rb):
        accI = sdet * rb
        valI = accI * interp_green(cdf[k][0], cdf[k][1], mx, my)
        ak = a_of(k)
        return gn + (valI - gn) * ak, gd + (accI - gd) * ak
    for k in range(1, K):
        rk = bilin_clamped(r[k - 1] * blur[k - 1], lx * 0.5 - 0.5, ly * 0.5 - 0.5)
        Fk = tile_flow(flows[k - 1], lx, ly, T)
        mx = lx + Fk[..., 0]; my = ly + Fk[..., 1]
        inside = (mx >= 0) & (mx < w) & (my >= 0) & (my < h) & (rk > 0)
        mxc, myc = mx.clamp(0, w - 1e-3), my.clamp(0, h - 1e-3)
        inv = 1.0 / det
        gn, gd = green_taps(cdf[k][0], mxc, myc, inv * c[..., 2], -inv * c[..., 1], inv * c[..., 0], 2, True)
        rb = rk * beta[k]
        gn = gn * rb; gd = gd * rb
        sc = (1.0 / (gd / rb.clamp_min(1e-30)).clamp_min(0.1)) ** 0.5
        gn, gd = blend(k, mxc, myc, gn * sc, gd * sc, rb)
        num = num + gn * inside; den = den + gd * inside
    narrow = beta[0] == 1.0
    fb = bilin_clamped(coverage, lx * 0.5 - 0.5, ly * 0.5 - 0.5) < 4.0
    inv = torch.where(fb, 0.5, 1.0) / det
    ixx, ixy, iyy = inv * c[..., 2], -inv * c[..., 1], inv * c[..., 0]
    if narrow:   # merge_app_ref: no kernel green, no blend
        gn, gd = green_taps(cdf[0][0], lx, ly, ixx, ixy, iyy, 3, False)
    else:
        gn, gd = green_taps(cdf[0][0], lx, ly, ixx, ixy, iyy, 2, True)
        b0 = beta[0]
        gn = gn * b0; gd = gd * b0
        sc = (1.0 / (gd / b0).clamp_min(0.1)) ** 0.5
        gn, gd = blend(0, lx, ly, gn * sc, gd * sc, torch.full_like(lx, b0))
    num = num + gn; den = den + gd
    return num / den.clamp_min(1e-30), num, den

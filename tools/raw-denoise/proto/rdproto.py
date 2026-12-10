# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""rawdn core rebuild prototype: the v1 pipeline (GAT, Y/Ca/Cb/D half-res planes, guided chroma) with a
swappable denoising core, to replace the 8x8 sliding DCT (H/V stair steps and crosshatch at high noise).
Cores (plane u in GAT units, white noise variance var):
  dct   : v1 two-stage sliding DCT (hard pilot -> Wiener) in a 3-level pyramid (baseline)
  steer : undecimated complex steerable pyramid, K orientations; hard-threshold pilot -> Wiener on |c|
  nlm   : pixel non-local means, weights from a pilot (steer), averages the noisy pixels
"""
import numpy as np, cv2, scipy.fft as sfft, math
F = np.float32
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'v1'))
import rd2

def gat(x, a, b): return (2 / a) * np.sqrt(np.maximum(a * x + 0.375 * a * a + b, 0))
igat = rd2.igat

# ---------- steerable pyramid (frequency domain, undecimated) ----------
_bank = {}
def bank(H, W, J, K):
    key = (H, W, J, K)
    if key in _bank: return _bank[key]
    wy = np.fft.fftfreq(H)[:, None] * 2 * np.pi; wx = np.fft.fftfreq(W)[None, :] * 2 * np.pi
    r = np.sqrt(wx * wx + wy * wy); th = np.arctan2(wy, wx)
    def Hf(x):   # radial high-pass, log raised cosine pi/4..pi/2
        t = np.clip(np.log2(np.maximum(x, 1e-12) / (np.pi / 4)), 0, 1)
        return np.sin(np.pi / 2 * t)
    def Lf(x): return np.sqrt(np.maximum(1 - Hf(x) ** 2, 0))
    rad = []; low = np.ones_like(r)
    for j in range(J):
        rad.append(Hf(r * 2 ** j) * low); low = low * Lf(r * 2 ** j)
    alpha = 2 ** (K - 1) * math.factorial(K - 1) / math.sqrt(K * math.factorial(2 * (K - 1)))
    ang = []
    for k in range(K):
        d = np.angle(np.exp(1j * (th - np.pi * k / K)))          # -pi..pi
        c = np.cos(d) ** (K - 1)
        one = np.where(np.abs(d) < np.pi / 2, 2 * alpha * c, 0.0)  # analytic (one half-plane), Re = real band
        one[0, 0] = 0
        ang.append((one, alpha * np.abs(c)))   # Re(analytic band) = band with the even filter alpha|cos|^(K-1)
    _bank[key] = (rad, low, ang)
    return _bank[key]

def steer(u, var, K=6, J=4, lam=3.0, wm=1.0, smooth=1, pilot_only=False, ret_pilot=False):
    """Two stages: hard threshold on |c| -> pilot; Wiener gains from the pilot's local energy."""
    pad = 2 ** J * 2
    h0, w0 = u.shape   # odd padded size: even FFT sizes break the analytic split at the Nyquist row/column
    up = np.pad(u, ((pad, pad + 1 - (h0 & 1)), (pad, pad + 1 - (w0 & 1))), mode='reflect').astype(np.float64); H, W = up.shape
    rad, low, ang = bank(H, W, J, K)
    X = sfft.fft2(up, workers=8)
    wm = np.broadcast_to(np.asarray(wm, np.float64), (J,))
    out1 = np.real(sfft.ifft2(X * low * low, workers=8))   # low residual kept
    out2 = out1.copy()
    for j in range(J):
        for k in range(K):
            fc, fr = ang[k]
            Fc = fc * rad[j]
            c = sfft.ifft2(X * Fc, workers=8)
            nv = var * wm[j] * float(np.mean(np.abs(Fc) ** 2))     # complex coefficient noise variance
            m2 = np.abs(c) ** 2
            keep = m2 > lam * lam * nv
            p = c * keep
            g = 1.0
            if not pilot_only:
                e = np.abs(p) ** 2
                if smooth: e = cv2.blur(e, (2 * smooth + 1, 2 * smooth + 1), borderType=cv2.BORDER_REFLECT)
                g = e / (e + nv)
            Fr = fr * rad[j]
            out1 += np.real(sfft.ifft2(sfft.fft2(np.real(p), workers=8) * np.conj(Fr), workers=8))
            if not pilot_only:
                out2 += np.real(sfft.ifft2(sfft.fft2(np.real(c * g), workers=8) * np.conj(Fr), workers=8))
    o = out1 if pilot_only else out2
    o = o[pad:pad + h0, pad:pad + w0].astype(F)
    if ret_pilot: return o, out1[pad:pad + h0, pad:pad + w0].astype(F)
    return o

# ---------- pixel NLM with pilot weights ----------
def nlm(u, var, pilot, R=4, P=2, hk=0.6, wm=1.0):
    """out = sum w * u_shift / sum w, w = exp(-|patch(pilot) - patch(pilot_shift)|^2 / (hk^2 var wm))."""
    pp = np.pad(pilot, R, mode='reflect'); upd = np.pad(u, R, mode='reflect')
    H, W = u.shape; num = np.zeros((H, W), F); den = np.zeros((H, W), F); wmax = np.zeros((H, W), F)
    h2 = hk * hk * var * wm
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dy == 0 and dx == 0: continue
            ps = pp[R + dy:R + dy + H, R + dx:R + dx + W]
            d = cv2.blur((pilot - ps) ** 2, (2 * P + 1, 2 * P + 1), borderType=cv2.BORDER_REFLECT)
            w = np.exp(-d / h2).astype(F)
            num += w * upd[R + dy:R + dy + H, R + dx:R + dx + W]; den += w; wmax = np.maximum(wmax, w)
    wc = np.maximum(wmax, 1e-3)
    return ((num + wc * u) / (den + wc)).astype(F)

def hard_dct(u, var, s=8, lam=2.7, n=8):
    """One-stage hard-threshold sliding DCT (cheap pilot), stride s, 1/kept weights."""
    from numpy.lib.stride_tricks import sliding_window_view as swv
    D = rd2.D; H, W = u.shape; p = n // 2
    ph = (-(H + 2 * p - n)) % s; pw = (-(W + 2 * p - n)) % s
    up = np.pad(u, ((p, p + ph), (p, p + pw)), mode='reflect')
    X = np.einsum('ki,yxij,lj->yxkl', D, swv(up, (n, n))[::s, ::s], D, optimize=True)
    keep = X * X > lam * lam * var; keep[..., 0, 0] = True
    est = np.einsum('ki,yxkl,lj->yxij', D, X * keep, D, optimize=True)
    return rd2.agg(est, 1 / keep.sum((-1, -2)).astype(F), *up.shape, s)[p:p + H, p:p + W]

def nlm_joint(us, pilot, R, P, h2, cw=None, csel=None, ss=0.0):
    """Weights from one pilot (luma), applied to every plane in us."""
    pp = np.pad(pilot, R, mode='reflect'); H, W = pilot.shape
    ups = [np.pad(u, R, mode='reflect') for u in us]
    num = [np.zeros((H, W), F) for _ in us]; den = np.zeros((H, W), F); wmax = np.zeros((H, W), F)
    denc = np.zeros((H, W), F); wmaxc = np.zeros((H, W), F); sq2 = np.zeros((H, W), F)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dy == 0 and dx == 0: continue
            ps = pp[R + dy:R + dy + H, R + dx:R + dx + W]
            d = (pilot - ps) ** 2 if P == 0 else cv2.blur((pilot - ps) ** 2, (2 * P + 1, 2 * P + 1), borderType=cv2.BORDER_REFLECT)
            w = np.exp(-d / h2).astype(F)
            if ss > 0: w = w * np.float32(np.exp(-(dx * dx + dy * dy) / (2 * ss * ss)))
            wcol = w if cw is None else np.exp(-d / (cw * h2)).astype(F)
            usec = csel is None or csel(dy, dx)    # colour planes only on a subset of offsets
            for i, u in enumerate(ups):
                if i == 0 or usec: num[i] += (w if i == 0 else wcol) * u[R + dy:R + dy + H, R + dx:R + dx + W]
            den += w; wmax = np.maximum(wmax, w)
            if cw is not None and usec: denc += wcol; wmaxc = np.maximum(wmaxc, wcol); sq2 += wcol * wcol
    wc = np.maximum(wmax, 1e-3)
    if cw is None: return [((n + wc * u) / (den + wc)).astype(F) for n, u in zip(num, us)]
    wcc = np.maximum(wmaxc, 1e-3)
    nlm_joint.rv = (sq2 + wcc * wcc) / (denc + wcc) ** 2   # share of a colour plane's noise variance left
    return [((num[0] + wc * us[0]) / (den + wc)).astype(F)] + [((n + wcc * u) / (denc + wcc)).astype(F) for n, u in zip(num[1:], us[1:])]

def jmnlm(planes, vars_, prm, lev):
    """Joint multiscale NLM: luma pilot (Gaussian, then pass 1 on luma), one weight set for all planes."""
    R, P, hk = prm.get('R', 4), prm.get('P', 1), prm.get('hk', 0.6)
    def one(ps, vs):
        Y = ps[0]; h2 = hk * hk * vs[0]
        pil = cv2.GaussianBlur(Y, (0, 0), prm.get('gs', 0.5))
        if prm.get('passes', 2) > 1: pil = nlm_joint([Y], pil, R, P, h2)[0]
        cs = {None: None, 'step2': lambda y, x: y % 2 == 0 and x % 2 == 0, 'chk': lambda y, x: (y + x) % 2 == 0,
              'r3': lambda y, x: abs(y) <= 3 and abs(x) <= 3}[prm.get('csel')]
        o = nlm_joint(ps, pil, prm.get('R2', R), prm.get('P2', P), prm.get('hk2', hk) ** 2 * vs[0], prm.get('cw'), cs, prm.get('ss', 0.0))
        if '_out' in prm: prm['_out']['rv'] = getattr(nlm_joint, 'rv', None)
        return o
    if lev == 0 or min(planes[0].shape) < 32: return one(planes, vars_)
    cp = dict(prm)
    if 'cR' in prm: cp['R'] = cp['R2'] = prm['cR']            # coarse levels: own search radius
    if 'cpasses' in prm: cp['passes'] = prm['cpasses']
    top = planes[:3] if prm.get('dtop') else planes   # dtop: green difference only at the finest level (as the GPU)
    c = jmnlm([rd2.down(u) for u in top], [v / 4 for v in vars_[:len(top)]], cp, lev - 1)
    f = one(planes, vars_)
    return [fi + rd2.up2(ci - rd2.down(fi), fi.shape) for fi, ci in zip(f, c)] + f[len(c):]

# ---------- cores ----------
def core(name, u, var, wm, prm):
    if name == 'dct':
        return rd2.ms(u, var, 2, wm, prm.get('lam', 2.7), wm)
    if name == 'steer':
        return steer(u, var, prm.get('K', 6), prm.get('J', 4), prm.get('lam', 3.0), wm, prm.get('smooth', 1))
    if name == 'nlm':
        pk = prm.get('pilot', 'steer')
        if pk == 'steer': pil = steer(u, var, prm.get('K', 6), prm.get('J', 4), prm.get('lam', 3.0), wm, prm.get('smooth', 1))
        elif pk == 'dct': pil = rd2.ms(u, var, 2, wm, 2.7, wm)
        elif pk == 'hard': pil = hard_dct(u, var * wm, prm.get('ps', 8), prm.get('plam', 2.7))
        elif pk == 'gauss': pil = cv2.GaussianBlur(u, (0, 0), prm.get('gs', 1.0))
        else: raise ValueError(pk)
        o = nlm(u, var, pil, prm.get('R', 4), prm.get('P', 2), prm.get('hk', 0.6), wm)
        # NLM only reaches the search radius: coarse noise from the pilot's low band
        if prm.get('lowfix', True):
            s = prm.get('lows', 4.0)
            o = o - cv2.GaussianBlur(o, (0, 0), s) + cv2.GaussianBlur(pil, (0, 0), s)
        return o
    if name == 'mnlm':
        return mnlm(u, var, wm, prm, prm.get('lev', 2))
    raise ValueError(name)

def mnlm(u, var, wm, prm, lev):
    """Multiscale pixel NLM: coarse level first, fine level keeps its detail band over the coarse result.
    Pilot per level: Gaussian of the level (gs), then optionally the first pass (passes=2)."""
    R, P, hk = prm.get('R', 4), prm.get('P', 2), prm.get('hk', 0.6)
    def one(v, vv):
        pil = cv2.GaussianBlur(v, (0, 0), prm.get('gs', 1.0))
        o = nlm(v, vv, pil, R, P, hk, wm)
        for _ in range(prm.get('passes', 1) - 1): o = nlm(v, vv, o, R, P, prm.get('hk2', hk), wm)
        wr = prm.get('wr', 0)
        if wr > 0:   # pixel LMMSE on the residual: detail back where it is stronger than the noise
            d = v - o; nv = vv * wm * prm.get('wk', 1.0)
            e = cv2.blur(d * d, (2 * wr + 1, 2 * wr + 1), borderType=cv2.BORDER_REFLECT)
            sv = np.maximum(e - nv, 0); o = o + d * (sv / (sv + nv))
        return o
    if lev == 0 or min(u.shape) < 32: return one(u, var)
    c = mnlm(rd2.down(u), var / 4, wm * prm.get('cwm', 1.0), prm, lev - 1)
    f = one(u, var)
    return f + rd2.up2(c - rd2.down(f), f.shape)

def denoise(x, a, b, wb, cname='steer', prm=None, chroma=4.0, grain=0.0):
    """x: CFA (RGGB-aligned, normalised 0..1 above black). wb (r, g, b). Returns CFA."""
    prm = dict(prm or {}); grain = prm.pop('grain', grain)
    H, W = x.shape
    s = np.sqrt(np.array([wb[0], wb[1], wb[1], wb[2]]) / wb[1])
    g = np.tile(np.array([[s[0], s[1]], [s[2], s[3]]], F), (H // 2, W // 2))
    z = (gat(x.astype(np.float64), a, b) * g).astype(F)
    r, g1, g2, bb = z[0::2, 0::2], z[0::2, 1::2], z[1::2, 0::2], z[1::2, 1::2]
    Y = (r + g1 + g2 + bb) / 4; Ca = (r - bb) / 2; Cb = (r + bb - g1 - g2) / 4; Dd = (g1 - g2) / 2
    sr, sg, sb = s[0] ** 2, s[1] ** 2, s[3] ** 2
    vY = (sr + 2 * sg + sb) / 16; vA = (sr + sb) / 4; vB = (sr + sb + 2 * sg) / 16; vD = sg / 2
    ly = prm.get('ywm', 1.0)
    if cname == 'jmnlm':
        prm = dict(prm); prm['_out'] = {}
        Yd, Ad, Bd, Dn = jmnlm([Y, Ca, Cb, Dd], [vY, vA, vB, vD], prm, prm.get('lev', 2))
        if prm.get('dsig'): Dn = Dn - cv2.GaussianBlur(Dn, (0, 0), prm['dsig'])     # coarse Gr-Gb is noise / imbalance
        if prm.get('dgate'):   # keep Gr-Gb only where its local energy beats the noise the average left
            rvD = prm['_out']['rv'] * vD; e = cv2.blur(Dn * Dn, (5, 5), borderType=cv2.BORDER_REFLECT)
            Dn = Dn * np.maximum(e - prm['dgate'] * rvD, 0) / np.maximum(e, 1e-12)
        e = 2.0 * vY
        if prm.get('guided', True): Ad = rd2.guided(Yd, Ad, 3, e); Bd = rd2.guided(Yd, Bd, 3, e)
        return finish(z, g, Y, Yd, Ad, Bd, Dn, grain, a, b)
    Yd = core(cname, Y, vY, ly, prm)
    cprm = dict(prm); cprm.update(prm.get('cprm', {}))
    cc = cprm.get('cname', cname)
    Ad = core(cc, Ca, vA, chroma, cprm); Bd = core(cc, Cb, vB, chroma, cprm)
    Dn = core(cc, Dd, vD, chroma, cprm)
    e = 2.0 * vY
    Ad = rd2.guided(Yd, Ad, 3, e); Bd = rd2.guided(Yd, Bd, 3, e)
    return finish(z, g, Y, Yd, Ad, Bd, Dn, grain, a, b)

def finish(z, g, Y, Yd, Ad, Bd, Dn, grain, a, b):
    Yo = Yd + grain * (Y - Yd)
    out = np.empty_like(z)
    out[0::2, 0::2] = Yo + Bd + Ad; out[1::2, 1::2] = Yo + Bd - Ad
    out[0::2, 1::2] = Yo - Bd + Dn; out[1::2, 0::2] = Yo - Bd - Dn
    return igat((out / g).astype(np.float64), a, b).astype(F)

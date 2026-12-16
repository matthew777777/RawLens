"""Demosaic prototype: RCD vs MHC vs own single-pass candidates.

Ground truth: real RAW binned 2x2 (R, mean G, B) -> half-res RGB with no
interpolation; re-mosaic as RGGB, demosaic, compare (gamma 1/2.2 CPSNR,
8 px border excluded).
"""
import sys, numpy as np

EPS = 1e-5
EPSSQ = 1e-10


def load_pgm(p):
    with open(p, 'rb') as f:
        data = f.read()
    parts = data.split(b'\n', 3)
    w, h = map(int, parts[1].split()); mx = int(parts[2])
    a = np.frombuffer(parts[3][:w * h * 2], dtype='>u2').reshape(h, w).astype(np.float32)
    return a, mx


def make_gt(path, black, white):
    a, _ = load_pgm(path)
    # GBRG: (0,0)=G (0,1)=B (1,0)=R (1,1)=G
    a = np.clip((a - black) / (white - black), 0, 1)
    h, w = a.shape; h -= h % 2; w -= w % 2; a = a[:h, :w]
    g = 0.5 * (a[0::2, 0::2] + a[1::2, 1::2]); b = a[0::2, 1::2]; r = a[1::2, 0::2]
    rgb = np.stack([r, g, b], -1)
    m = rgb.reshape(-1, 3).mean(0); rgb = rgb * (m[1] / m)  # gray-world WB
    s = np.percentile(rgb, 99.5); rgb = np.clip(rgb / s, 0, 1)
    return rgb.astype(np.float32)


def mosaic(rgb):  # RGGB
    h, w, _ = rgb.shape
    cfa = np.empty((h, w), np.float32)
    cfa[0::2, 0::2] = rgb[0::2, 0::2, 0]; cfa[0::2, 1::2] = rgb[0::2, 1::2, 1]
    cfa[1::2, 0::2] = rgb[1::2, 0::2, 1]; cfa[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return cfa


def masks(h, w):
    y, x = np.mgrid[0:h, 0:w]
    R = (y % 2 == 0) & (x % 2 == 0); B = (y % 2 == 1) & (x % 2 == 1)
    return R, B, ~(R | B)


def S(a, dy, dx):  # S(a,dy,dx)[y,x] = a[y+dy, x+dx] (wraps; borders excluded later)
    return np.roll(a, (-dy, -dx), (0, 1))


# ---------------- bilinear / MHC ----------------
def conv(a, k):
    k = np.asarray(k, np.float32); r = k.shape[0] // 2; o = np.zeros_like(a)
    for i in range(k.shape[0]):
        for j in range(k.shape[1]):
            if k[i, j]: o += k[i, j] * S(a, i - r, j - r)
    return o


def mhc(cfa):
    h, w = cfa.shape; R, B, G = masks(h, w)
    y, x = np.mgrid[0:h, 0:w]
    Gr = G & (y % 2 == 0); Gb = G & (y % 2 == 1)
    kG = np.array([[0,0,-1,0,0],[0,0,2,0,0],[-1,2,4,2,-1],[0,0,2,0,0],[0,0,-1,0,0]]) / 8
    kRow = np.array([[0,0,.5,0,0],[0,-1,0,-1,0],[-1,4,5,4,-1],[0,-1,0,-1,0],[0,0,.5,0,0]]) / 8
    kCol = kRow.T
    kDiag = np.array([[0,0,-1.5,0,0],[0,2,0,2,0],[-1.5,0,6,0,-1.5],[0,2,0,2,0],[0,0,-1.5,0,0]]) / 8
    g = np.where(G, cfa, conv(cfa, kG))
    cr, cc, cd = conv(cfa, kRow), conv(cfa, kCol), conv(cfa, kDiag)
    r = np.where(R, cfa, np.where(Gr, cr, np.where(Gb, cc, cd)))
    b = np.where(B, cfa, np.where(Gb, cr, np.where(Gr, cc, cd)))
    return np.clip(np.stack([r, g, b], -1), 0, 1)


# ---------------- RCD (RawTherapee algorithm, numpy) ----------------
def rcd(cfa, lite=None):
    lite = lite or {}
    h, w = cfa.shape; R, B, G = masks(h, w); RB = R | B
    c = cfa
    # 1. V/H discrimination
    if lite.get('short_hp'):
        hpV = (S(c,-2,0) + S(c,2,0) - 2*c)
        hpV = (hpV + 0.5*(S(c,-1,0)-S(c,1,0))*0)  # 5-tap (reach 2)
        hpH = (S(c,0,-2) + S(c,0,2) - 2*c)
        bV, bH = hpV**2, hpH**2
    else:
        bV = ((S(c,-3,0) - S(c,-1,0) - S(c,1,0) + S(c,3,0)) - 3*(S(c,-2,0) + S(c,2,0)) + 6*c) ** 2
        bH = ((S(c,0,-3) - S(c,0,-1) - S(c,0,1) + S(c,0,3)) - 3*(S(c,0,-2) + S(c,0,2)) + 6*c) ** 2
    Vs = np.maximum(EPSSQ, S(bV,-1,0) + bV + S(bV,1,0))
    Hs = np.maximum(EPSSQ, S(bH,0,-1) + bH + S(bH,0,1))
    VH = Vs / (Vs + Hs)
    # 2. low-pass at all sites (used at R/B and +-2)
    lpf = c + 0.5*(S(c,-1,0)+S(c,1,0)+S(c,0,-1)+S(c,0,1)) + 0.25*(S(c,-1,-1)+S(c,-1,1)+S(c,1,-1)+S(c,1,1))
    # 3. green at R/B
    if lite.get('short_grad'):
        Ng = EPS + abs(S(c,-1,0)-S(c,1,0)) + abs(c-S(c,-2,0))
        Sg = EPS + abs(S(c,-1,0)-S(c,1,0)) + abs(c-S(c,2,0))
        Wg = EPS + abs(S(c,0,-1)-S(c,0,1)) + abs(c-S(c,0,-2))
        Eg = EPS + abs(S(c,0,-1)-S(c,0,1)) + abs(c-S(c,0,2))
    else:
        Ng = EPS + abs(S(c,-1,0)-S(c,1,0)) + abs(c-S(c,-2,0)) + abs(S(c,-1,0)-S(c,-3,0)) + abs(S(c,-2,0)-S(c,-4,0))
        Sg = EPS + abs(S(c,-1,0)-S(c,1,0)) + abs(c-S(c,2,0)) + abs(S(c,1,0)-S(c,3,0)) + abs(S(c,2,0)-S(c,4,0))
        Wg = EPS + abs(S(c,0,-1)-S(c,0,1)) + abs(c-S(c,0,-2)) + abs(S(c,0,-1)-S(c,0,-3)) + abs(S(c,0,-2)-S(c,0,-4))
        Eg = EPS + abs(S(c,0,-1)-S(c,0,1)) + abs(c-S(c,0,2)) + abs(S(c,0,1)-S(c,0,3)) + abs(S(c,0,2)-S(c,0,4))
    Ne = S(c,-1,0) * 2*lpf / (EPS + lpf + S(lpf,-2,0))
    Se = S(c,1,0) * 2*lpf / (EPS + lpf + S(lpf,2,0))
    We = S(c,0,-1) * 2*lpf / (EPS + lpf + S(lpf,0,-2))
    Ee = S(c,0,1) * 2*lpf / (EPS + lpf + S(lpf,0,2))
    Ve = (Sg*Ne + Ng*Se) / (Ng + Sg); He = (Wg*Ee + Eg*We) / (Eg + Wg)
    if lite.get('no_nbhd'):
        VHd = VH
    else:
        nb = 0.25*(S(VH,-1,-1)+S(VH,-1,1)+S(VH,1,-1)+S(VH,1,1))
        VHd = np.where(abs(0.5-VH) < abs(0.5-nb), nb, VH)
    g = np.where(RB, np.clip(VHd*He + (1-VHd)*Ve, 0, 1), c)
    if 'g_override' in lite: g = lite['g_override'].copy()
    r = np.where(R, c, 0.0); b = np.where(B, c, 0.0)
    # 4.1 P/Q
    if lite.get('cd_bilinear'):
        # simple colour-difference: R/B at B/R sites = mean of 4 diag (C-G); G sites = mean of 2 (C-G)
        for ch, M in ((r, R), (b, B)):
            d = np.where(M, ch - g, 0.0)
            dd = 0.25*(S(d,-1,-1)+S(d,-1,1)+S(d,1,-1)+S(d,1,1))
            other = B if M is R else R
            ch[other] = np.clip(g + dd, 0, 1)[other]
            d = np.where(M | other, ch - g, 0.0)
            dv = 0.5*(S(d,-1,0)+S(d,1,0)); dh = 0.5*(S(d,0,-1)+S(d,0,1))
            # at G sites exactly one of dv/dh has R(or B) samples of both kinds; sum covers it
            gh = abs(S(g,0,-1)-S(g,0,1)); gv = abs(S(g,-1,0)-S(g,1,0))
            wv = gh + EPS; wh = gv + EPS
            val = (wv*dv + wh*dh) / (wv + wh)
            ch[G] = np.clip(g + val, 0, 1)[G]
        return np.stack([r, g, b], -1)
    if lite.get('pq_from_vh'):
        PQ = None
    else:
        if lite.get('short_hp'):
            bP = (S(c,-2,-2) + S(c,2,2) - 2*c) ** 2
            bQ = (S(c,-2,2) + S(c,2,-2) - 2*c) ** 2
        else:
            bP = ((S(c,-3,-3) - S(c,-1,-1) - S(c,1,1) + S(c,3,3)) - 3*(S(c,-2,-2) + S(c,2,2)) + 6*c) ** 2
            bQ = ((S(c,-3,3) - S(c,-1,1) - S(c,1,-1) + S(c,3,-3)) - 3*(S(c,-2,2) + S(c,2,-2)) + 6*c) ** 2
        Ps = np.maximum(EPSSQ, S(bP,-1,-1) + bP + S(bP,1,1))
        Qs = np.maximum(EPSSQ, S(bQ,-1,1) + bQ + S(bQ,1,-1))
        PQ = Ps / (Ps + Qs)
        nb = 0.25*(S(PQ,-1,-1)+S(PQ,-1,1)+S(PQ,1,-1)+S(PQ,1,1))
        PQd = PQ if lite.get('no_nbhd') else np.where(abs(0.5-PQ) < abs(0.5-nb), nb, PQ)
    # 4.2 R at B, B at R
    for ch, other in ((r, B), (b, R)):
        k3 = 0.0 if lite.get('short_chroma') else 1.0
        NWg = EPS + abs(S(ch,-1,-1)-S(ch,1,1)) + k3*abs(S(ch,-1,-1)-S(ch,-3,-3)) + abs(g-S(g,-2,-2))
        NEg = EPS + abs(S(ch,-1,1)-S(ch,1,-1)) + k3*abs(S(ch,-1,1)-S(ch,-3,3)) + abs(g-S(g,-2,2))
        SWg = EPS + abs(S(ch,1,-1)-S(ch,-1,1)) + k3*abs(S(ch,1,-1)-S(ch,3,-3)) + abs(g-S(g,2,-2))
        SEg = EPS + abs(S(ch,1,1)-S(ch,-1,-1)) + k3*abs(S(ch,1,1)-S(ch,3,3)) + abs(g-S(g,2,2))
        d = ch - g
        NWe, NEe, SWe, SEe = S(d,-1,-1), S(d,-1,1), S(d,1,-1), S(d,1,1)
        Pe = (NWg*SEe + SEg*NWe) / (NWg + SEg); Qe = (NEg*SWe + SWg*NEe) / (NEg + SWg)
        val = np.clip(g + (1-PQd)*Pe + PQd*Qe, 0, 1)
        ch[other] = val[other]
    # 4.3 R,B at G
    nb = 0.25*(S(VH,-1,-1)+S(VH,-1,1)+S(VH,1,-1)+S(VH,1,1))
    VHg = VH if lite.get('no_nbhd') else np.where(abs(0.5-VH) < abs(0.5-nb), nb, VH)
    k3 = 0.0 if lite.get('short_chroma') else 1.0
    for ch in (r, b):
        Ng_ = EPS + abs(g-S(g,-2,0)) + abs(S(ch,-1,0)-S(ch,1,0)) + k3*abs(S(ch,-1,0)-S(ch,-3,0))
        Sg_ = EPS + abs(g-S(g,2,0)) + abs(S(ch,1,0)-S(ch,-1,0)) + k3*abs(S(ch,1,0)-S(ch,3,0))
        Wg_ = EPS + abs(g-S(g,0,-2)) + abs(S(ch,0,-1)-S(ch,0,1)) + k3*abs(S(ch,0,-1)-S(ch,0,-3))
        Eg_ = EPS + abs(g-S(g,0,2)) + abs(S(ch,0,1)-S(ch,0,-1)) + k3*abs(S(ch,0,1)-S(ch,0,3))
        d = ch - g
        Ne_, Se_, We_, Ee_ = S(d,-1,0), S(d,1,0), S(d,0,-1), S(d,0,1)
        Ve_ = (Ng_*Se_ + Sg_*Ne_) / (Ng_ + Sg_); He_ = (Eg_*We_ + Wg_*Ee_) / (Eg_ + Wg_)
        val = np.clip(g + (1-VHg)*Ve_ + VHg*He_, 0, 1)
        ch[G] = val[G]
    return np.stack([r, g, b], -1)


def cpsnr(a, b, border=8):
    a = a[border:-border, border:-border] ** (1/2.2); b = b[border:-border, border:-border] ** (1/2.2)
    return 10*np.log10(1 / np.mean((a - b) ** 2))


def zipper(a, gt, border=8):
    """Share of pixels whose local horizontal/vertical alternation (zipper/maze)
    exceeds the GT's by a visible margin, in gamma space."""
    a = a[border:-border, border:-border] ** (1/2.2); gt = gt[border:-border, border:-border] ** (1/2.2)
    def alt(x):
        return np.maximum(abs(2*x[1:-1, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]),
                          abs(2*x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1])).max(-1)
    return float(np.mean(alt(a) - alt(gt) > 0.04)) * 100


METHODS = {
    'MHC (now)': mhc,
    'RCD': rcd,
    'A short grad': lambda c: rcd(c, {'short_grad': 1}),
    'B A + no-nbhd': lambda c: rcd(c, {'short_grad': 1, 'no_nbhd': 1}),
    'C A + cd-bilinear chroma': lambda c: rcd(c, {'short_grad': 1, 'cd_bilinear': 1}),
    'D A + short HP': lambda c: rcd(c, {'short_grad': 1, 'short_hp': 1}),
    'E ours (A+B+D+short chroma)': lambda c: rcd(c, {'short_grad': 1, 'no_nbhd': 1, 'short_hp': 1, 'short_chroma': 1}),
}

if __name__ == '__main__':
    imgs = [('REDMI 14-bit', 'IMG_20261204_101655_613.dng.pgm', 1024, 16383),
            ('REDMI 10-bit', 'IMG_20261202_161541_114.dng.pgm', 64, 1023),
            ('OnePlus', 'IMG_20261204_153505_038.dng.pgm', 95.5, 1023)]
    res = {}
    for name, p, bl, wh in imgs:
        a, mx = load_pgm(p)
        if name == 'OnePlus': wh = float(a.max())
        gt = make_gt(p, bl, wh)
        cfa = mosaic(gt)
        for m, f in METHODS.items():
            out = f(cfa)
            res.setdefault(m, []).append((cpsnr(out, gt), zipper(out, gt)))
            np.save(f'out_{name.split()[0]}_{m.split()[0]}.npy', out[:600, :800]) if name.startswith('REDMI 14') else None
        np.save('gt_crop.npy', gt[:600, :800]) if name.startswith('REDMI 14') else None
        print(name, 'done', gt.shape, flush=True)
    print(f"{'method':28s}" + ''.join(f'{n:>22s}' for n, *_ in imgs) + '   mean dB')
    for m, v in res.items():
        print(f'{m:28s}' + ''.join(f'{d:9.2f} dB {z:6.2f}%z' for d, z in v) + f'   {np.mean([d for d, _ in v]):.2f}')

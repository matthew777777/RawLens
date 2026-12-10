# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Score rdproto cores on real burst pairs (make_burst_pairs.py npz): PSNR vs burst mean in display domain
(clean 99th pct = 1, gamma 1/2.2, burst mask) and 'hv' = share of residual energy within +-7.5 deg of the
H/V axes over what an isotropic residual would have (1 = no directional pattern; DCT stairs push it up).
  eval_cores.py PAIRS.npz CORE[:k=v,...] ...  [--every N]"""
import argparse, json, numpy as np, time, rdproto, cv2
ap = argparse.ArgumentParser(); ap.add_argument('pairs'); ap.add_argument('cores', nargs='+')
ap.add_argument('--every', type=int, default=3); ap.add_argument('--chroma', type=float, default=4.0)
A = ap.parse_args()
P = np.load(A.pairs); N, C, M, AB, ID, names = P['noisy'], P['clean'], P['mask'], P['ab'], P['burst'], P['dirs']
def cfa(p):
    h, w = p.shape[1] * 2, p.shape[2] * 2; c = np.empty((h, w), np.float32)
    c[0::2, 0::2], c[0::2, 1::2], c[1::2, 0::2], c[1::2, 1::2] = p; return c
def planes(c): return np.stack([c[0::2, 0::2], c[0::2, 1::2], c[1::2, 0::2], c[1::2, 1::2]])
def disp(x, e): return np.clip(x * e, 0, 1) ** (1 / 2.2)
n = 256; fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None]
rr = np.hypot(fx, fy); th = np.degrees(np.arctan2(fy, fx)) % 90
ann = (rr > 0.06) & (rr < 0.45); cone = ann & ((th < 7.5) | (th > 82.5)); iso = cone.sum() / ann.sum()
def hv(res):
    S = sum(np.abs(np.fft.fft2(r - r.mean())) ** 2 for r in res)
    return float(S[cone].sum() / S[ann].sum() / iso)
specs = []
for s in A.cores:
    name, _, kv = s.partition(':'); prm = {}
    for t in filter(None, kv.split(',')):
        k, v = t.split('='); v = json.loads(v)
        if k.startswith('c.'): prm.setdefault('cprm', {})[k[2:]] = v   # chroma-only override
        else: prm[k] = v
    specs.append((s, name, prm))
import subprocess, tempfile
TMP = tempfile.mkdtemp()
def host(c, a, b, prm):
    """GPU rawdn host binary (host:bin="...",spv="..."), grain 0, rawdn output encoding."""
    h, w = c.shape; BK, WH = 1000.0, 61000.0
    np.clip(np.round(c * (WH - BK) + BK), 0, 65535).astype('<u2').tofile(TMP + '/i.u16')
    r = subprocess.run([prm['bin'], prm['spv'], TMP + '/i.u16', str(w), str(h), '0', str(BK), str(WH), '2.0', '1.8', TMP + '/o.u16',
                        repr(a), repr(b), '0'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    return (np.fromfile(TMP + '/o.u16', '<u2').reshape(h, w).astype(np.float32) / 65535.0 - 1.0 / 16) * 16.0 / 15
res = {}
for bi in np.unique(ID):
    idx = np.where(ID == bi)[0][::A.every]
    e = 1.0 / max(np.percentile(C[np.where(ID == bi)[0]].astype(np.float32), 99), 1e-4)
    for s, name, prm in specs:
        mse, hvs, t0 = [], [], time.time()
        for i in idx:
            x, t, m = N[i].astype(np.float32), C[i].astype(np.float32), M[i].astype(bool)
            a, b = float(AB[i, 0]), float(AB[i, 1])
            if name == 'noisy': o = x
            elif name == 'host':
                o = planes(host(cfa(x), a, b, prm))
                if prm.get('dpost'):   # Gr - Gb post: 'zero' all, or Gaussian sigma = coarse part removed
                    d = (o[1] - o[2]) / 2; mm = (o[1] + o[2]) / 2
                    def dn(u): return 0.25 * (u[0::2, 0::2] + u[0::2, 1::2] + u[1::2, 0::2] + u[1::2, 1::2])
                    def upb(u, sh):   # rawdn_fin: bilinear 2x, centre-aligned (9/16 3/16 3/16 1/16)
                        return cv2.resize(u, (sh[1], sh[0]), interpolation=cv2.INTER_LINEAR)
                    if prm['dpost'] == 'zero': dl = d
                    elif prm['dpost'] == 'pyr': dl = upb(dn(d), d.shape)
                    elif prm['dpost'] == 'pyr2': dl = upb(upb(dn(dn(d)), (d.shape[0] // 2, d.shape[1] // 2)), d.shape)
                    else: dl = cv2.GaussianBlur(d, (0, 0), float(prm['dpost']))
                    o = o.copy(); o[1] = mm + d - dl; o[2] = mm - (d - dl)
            else: o = planes(rdproto.denoise(cfa(x), a, b, (2.0, 1.0, 1.8), name, prm, A.chroma))
            d = disp(o, e) - disp(t, e)
            mse.append(float((d ** 2)[:, m].mean())); hvs.append(hv(d))
        res.setdefault(str(names[bi]), {})[s] = (-10 * np.log10(np.mean(mse)), np.mean(hvs), (time.time() - t0) / len(idx))
for nm, r in res.items():
    print(nm)
    for s, (p, h, t) in r.items(): print('  %-40s psnr %6.2f  hv %5.2f  %5.2fs' % (s[:40], p, h, t))

# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-frame noise estimator (app: rawdn_estimate_noise) vs a burst reference.
Reference per burst: var = a x + b from robust per-intensity variance of (frame_k - frame_0) / sqrt(2), all frames, globally
aligned (make_burst_pairs.fit_noise, millions of samples down to near black). The estimator sees frame 0 only.
  noise_est_bench.py EST_HOST BURST_DIR [...]
Prints a, b for both, the ratio, and the noise std each predicts at x = 0.01 / 0.1 (what the denoiser feels)."""
import sys, os, glob, subprocess, tempfile, numpy as np, rawpy, cv2
host, dirs = sys.argv[1], sys.argv[2:]
CODE = {'RGGB': 0, 'GRBG': 1, 'GBRG': 2, 'BGGR': 3}
def load(f):
    r = rawpy.imread(f); x = r.raw_image_visible.astype(np.float32); pat = r.raw_pattern; desc = r.color_desc.decode()
    bl = np.array(r.black_level_per_channel, np.float32); wl = float(r.white_level)
    order = ''.join(desc[pat[i, j]] for i in range(2) for j in range(2)).replace('G', 'G')
    return x, bl, wl, order
def pack(x, bl, wl):
    p = np.stack([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]])
    p = p[:, : p.shape[1], : p.shape[2]]
    return (p - bl.mean()) / (wl - bl.mean())
def ref_fit(P):
    ref = P[0]; rg = 0.5 * (ref[1] + ref[2]); xs, vs = [], []
    lv = [cv2.blur(ref[c], (5, 5)) for c in range(4)]
    for p in P[1:]:
        (dx, dy), _ = cv2.phaseCorrelate(rg.astype(np.float64), (0.5 * (p[1] + p[2])).astype(np.float64))
        q = np.roll(p, (-int(round(dy)), -int(round(dx))), (1, 2)); d = (q - ref) / np.sqrt(2.0)
        for c in range(4):
            for lo in np.geomspace(0.0005, 0.7, 48):
                sel = (lv[c] > lo) & (lv[c] < lo * 1.15)
                if sel.sum() < 3000: continue
                v = d[c][sel]; mad = np.median(np.abs(v - np.median(v))) * 1.4826
                xs.append(float(lv[c][sel].mean())); vs.append(mad * mad)
    xs, vs = np.array(xs), np.array(vs)
    a, b = np.polyfit(xs, vs, 1, w=1.0 / np.maximum(vs, 1e-14))
    return float(a), float(b), float(xs.min())
print('%-28s %10s %10s | %10s %10s | %6s %6s | std@.01 ref/est  std@.1 ref/est' % ('burst', 'ref a', 'ref b', 'est a', 'est b', 'a r', 'b r'))
with tempfile.TemporaryDirectory() as tmp:
    for d in dirs:
        fs = sorted(glob.glob(os.path.join(d, '*.dng')) + glob.glob(os.path.join(d, '*.DNG')))[:12]
        if len(fs) < 4: continue
        try: L = [load(f) for f in fs]
        except Exception: continue
        x0, bl, wl, order = L[0]
        if order not in CODE: continue
        P = [pack(x, bl, wl) for x, _, _, _ in L]
        if any(p.shape != P[0].shape for p in P): continue
        ra, rb, xmin = ref_fit(P)
        h, w = x0.shape[0] & ~1, x0.shape[1] & ~1
        np.clip(x0[:h, :w], 0, 65535).astype('<u2').tofile(tmp + '/i.u16')
        n, ea, eb, bf, bs = subprocess.run([host, tmp + '/i.u16', str(w), str(h), str(CODE[order]), str(bl.mean()), str(wl)], capture_output=True, text=True).stdout.split()
        ea, eb = float(ea), float(eb)
        sd = lambda a, b, x: np.sqrt(max(a * x + b, 0))
        print('%-28s %10.3e %10.3e | %10.3e %10.3e | %6.2f %6.2f | %.2e/%.2e %.2e/%.2e  bins %s xmin %.4f  bFit %s bSe %s %s' % (
            os.path.basename(d.rstrip('/'))[:28], ra, rb, ea, eb, ea / ra, eb / rb if rb > 0 else float('nan'),
            sd(ra, rb, .01), sd(ea, eb, .01), sd(ra, rb, .1), sd(ea, eb, .1), n, xmin, bf, bs, 'MEASURED' if float(bf) > 0 and float(bs) < 0.5 * float(bf) else 'unidentified'), flush=True)

# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Real raw denoise pairs from the HDR+ burst dataset (hdrplusdata.org, CC BY-SA 4.0), streamed burst by burst.
  make_hdrp_pairs.py OUT_DIR [--local DIR ...] [--remote 20171106_subset] [--limit N] [--crops 12] [--refs 2]
Per burst (2..10 handheld frames):
  * DNG -> packed RGGB (4, H/2, W/2) / (white - black); noise var = a x + b estimated by us from frame differences
    (never the DNG NoiseProfile)
  * noisy = one frame (the sharpest, plus --refs - 1 more); clean = robust mean of the OTHER frames aligned to it.
    The noisy frame is left out of its own target: with 10 frames, a target that contains it is 10 % input and teaches
    the network to copy noise. Target noise left is independent of the input, so L1/L2 training stays unbiased.
  * alignment per crop: sub-pixel phase correlation on packed green, Fourier shift of all 4 planes (no interpolation
    blur); per-pixel weight from the 8x8 residual against the noisy frame in noise units (moving content drops out)
  * crops dropped where < 60 % of the other frames survive or the target lost detail (high-pass energy check)
Writes OUT_DIR/<burst>.npz: noisy, clean (fp16, N x 4 x C x C), mask (u8), ab (N x 2), nf (frames in target)."""
import argparse, os, glob, json, tempfile, shutil, urllib.request, numpy as np, rawpy, cv2

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--local', nargs='*', default=[])
ap.add_argument('--remote', default=None); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--skip', type=int, default=0)
ap.add_argument('--crop', type=int, default=256); ap.add_argument('--crops', type=int, default=12); ap.add_argument('--refs', type=int, default=2)
ap.add_argument('--tiles', type=int, default=0)   # per-tile refinement: no gain on HDR+ (texture residual is aliasing)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
GCS = 'https://storage.googleapis.com/'

def load(f):
    r = rawpy.imread(f)
    x = r.raw_image_visible.astype(np.float32); pat = r.raw_pattern; desc = r.color_desc.decode()
    bl = np.array(r.black_level_per_channel, np.float32); wl = float(r.white_level)
    blk = np.zeros_like(x)
    for i in range(2):
        for j in range(2): blk[i::2, j::2] = bl[pat[i, j]]
    x = (x - blk) / (wl - float(bl.mean()))
    col = [[desc[pat[i, j]] for j in range(2)] for i in range(2)]
    oy, ox = [(i, j) for i in range(2) for j in range(2) if col[i][j] == 'R'][0]
    x = x[oy:, ox:]; x = x[: x.shape[0] & ~1, : x.shape[1] & ~1]
    return np.stack([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]])   # R Gr Gb B

def fit_noise(fr):
    """var(x) = a x + b: robust (MAD) variance of half frame differences per intensity bin, then a line fit."""
    g = [0.5 * (f[1] + f[2]) for f in fr]; xs, vs = [], []
    def sh(k):
        (dx, dy), _ = cv2.phaseCorrelate(g[0].astype(np.float64), g[k].astype(np.float64))
        return np.roll(fr[k], (-int(round(dy)), -int(round(dx))), (1, 2))
    f1 = sh(1); f2 = sh(2)   # noise from frames 0 - 1; flatness from frame 2 (independent noise, else the pick is biased low)
    for c in range(4):
        d = (f1[c] - fr[0][c])[16:-16, 16:-16]; m = (0.5 * (f1[c] + fr[0][c]))[16:-16, 16:-16]
        sm = cv2.GaussianBlur(f2[c], (0, 0), 2.0)[16:-16, 16:-16]
        e = cv2.blur(np.abs(cv2.Laplacian(sm, cv2.CV_32F)) + np.abs(sm - cv2.GaussianBlur(sm, (0, 0), 4.0)), (9, 9))
        lvl = np.digitize(sm, np.quantile(sm, np.linspace(0, 1, 9)[1:-1]))
        ok = np.zeros_like(e, bool)
        for q in range(8):   # flattest third per brightness band (bright areas are rarely the flattest overall)
            s_ = lvl == q
            if s_.any(): ok |= s_ & (e <= np.percentile(e[s_], 33))
        xs.append(m[ok]); vs.append(d[ok])
    x = np.concatenate(xs); d = np.concatenate(vs)
    edges = np.quantile(x, np.linspace(0.01, 0.97, 25)); X, V = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (x >= lo) & (x < hi)
        if s.sum() < 2000: continue
        dd = d[s]; mad = np.median(np.abs(dd - np.median(dd))) * 1.4826
        X.append(x[s].mean()); V.append(mad * mad / 2)
    a, b = np.polyfit(X, V, 1)
    return max(a, 1e-6), max(b, 1e-9)

def fshift(p, dy, dx):
    """Sub-pixel circular shift of each plane by (-dy, -dx) via the Fourier shift theorem (crop has a margin)."""
    H, W = p.shape[1:]; ky = np.fft.fftfreq(H)[:, None]; kx = np.fft.fftfreq(W)[None, :]
    ph = np.exp(2j * np.pi * (ky * dy + kx * dx))
    return np.real(np.fft.ifft2(np.fft.fft2(p, axes=(1, 2)) * ph, axes=(1, 2))).astype(np.float32)

def local_align(ref_m, fk_m, M, C, T=64, E=8):
    """Per-tile refinement of an already crop-aligned frame: tiles T (stride T/2), sub-pixel phase correlation on
    green, Fourier shift of the tile with an E px margin, cos^2 blend. ref_m, fk_m: (4, C+2M, C+2M)."""
    acc = np.zeros((4, C, C), np.float32); wsum = np.zeros((C, C), np.float32)
    h = np.sin(np.pi * (np.arange(T) + 0.5) / T) ** 2; W2 = np.outer(h, h).astype(np.float32) + 1e-3
    hw = np.outer(np.hanning(T + 2 * E), np.hanning(T + 2 * E))
    starts = list(range(0, C - T + 1, T // 2))
    for ty in starts:
        for tx in starts:
            sl = (slice(None), slice(M + ty - E, M + ty + T + E), slice(M + tx - E, M + tx + T + E))
            rt, ft = ref_m[sl], fk_m[sl]
            (dx, dy), resp = cv2.phaseCorrelate((0.5 * (rt[1] + rt[2]) * hw).astype(np.float64), (0.5 * (ft[1] + ft[2]) * hw).astype(np.float64))
            if resp < 0.1 or abs(dx) > E / 2 or abs(dy) > E / 2: dx = dy = 0.0
            t = fshift(ft, dy, dx)[:, E:E + T, E:E + T]
            acc[:, ty:ty + T, tx:tx + T] += W2 * t; wsum[ty:ty + T, tx:tx + T] += W2
    return acc / wsum

def hp(u): return u - cv2.GaussianBlur(u, (0, 0), 1.0)

def burst_pairs(frames, rng):
    a, b = fit_noise(frames); C = A.crop; M = 24; Hh, Wh = frames[0].shape[1:]
    sharp = [float(np.var(cv2.Laplacian(cv2.GaussianBlur(0.5 * (f[1] + f[2]), (0, 0), 1.0), cv2.CV_32F))) for f in frames]
    refs = list(np.argsort(sharp)[::-1][:A.refs])
    ys = np.arange(M, Hh - C - M, C // 2); xs = np.arange(M, Wh - C - M, C // 2)
    cand = [(y, x) for y in ys for x in xs]; rng.shuffle(cand)
    out = {k: [] for k in ('noisy', 'clean', 'mask', 'ab', 'nf', 'pos')}
    for r in refs:
        others = [k for k in range(len(frames)) if k != r]; got = 0
        # global shift of each other frame first (handheld drift can exceed the crop margin)
        G = 0.5 * (frames[r][1] + frames[r][2])
        gsh = {k: cv2.phaseCorrelate(G.astype(np.float64), (0.5 * (frames[k][1] + frames[k][2])).astype(np.float64))[0] for k in others}
        for (y, x) in cand:
            if got >= A.crops: break
            ref = frames[r][:, y:y + C, x:x + C]
            var = np.maximum(a * np.maximum(ref, 0) + b, 1e-9)
            win = np.outer(np.hanning(C + 2 * M), np.hanning(C + 2 * M))
            rg = 0.5 * (frames[r][1] + frames[r][2])[y - M:y + C + M, x - M:x + C + M]
            num = np.zeros_like(ref); den = np.zeros_like(ref[0]); used = 0
            for k in others:
                dx0, dy0 = gsh[k]   # then sub-pixel on the crop
                iy, ix = int(round(dy0)), int(round(dx0))
                y0, x0 = y - M + iy, x - M + ix
                if y0 < 0 or x0 < 0 or y0 + C + 2 * M > Hh or x0 + C + 2 * M > Wh: continue
                fk = frames[k][:, y0:y0 + C + 2 * M, x0:x0 + C + 2 * M]
                (dx, dy), resp = cv2.phaseCorrelate((rg * win).astype(np.float64), ((0.5 * (fk[1] + fk[2])) * win).astype(np.float64))
                if resp < 0.05 or abs(dx) > M / 2 or abs(dy) > M / 2: continue
                al_m = fshift(fk, dy, dx)
                al = local_align(frames[r][:, y - M:y + C + M, x - M:x + C + M], al_m, M, C) if A.tiles else al_m[:, M:M + C, M:M + C]
                # motion / misalignment weight: 8x8 mean residual in noise units (2 frames' noise -> var 2 var / 64)
                z = cv2.blur(((al - ref) / np.sqrt(2 * var)).mean(0), (8, 8)) * 16   # 8x8x4 mean -> ~N(0, 1) when consistent
                w = np.clip((4.0 - np.abs(z)) / 2.0, 0, 1).astype(np.float32)   # full weight to |z| 2, none past 4
                if w.mean() < 0.5: continue
                num += w[None] * al; den += w; used += 1
            if used < max(1, int(0.6 * len(others))): continue
            ok = den >= 0.6 * used
            clean = num / np.maximum(den, 1e-6)[None]
            # detail check: target high-pass energy vs the noisy frame's minus its noise; soft targets teach blur
            e_t = np.mean(hp(clean[1]) ** 2 + hp(clean[2]) ** 2) - 2 * np.mean(var[1] / max(used, 1)) * 0.35
            e_n = np.mean(hp(ref[1]) ** 2 + hp(ref[2]) ** 2) - 2 * np.mean(var[1]) * 0.35
            if e_n > 4 * np.mean(var[1]) * 0.35 and e_t < 0.8 * e_n: continue
            out['noisy'].append(ref.astype(np.float16)); out['clean'].append(clean.astype(np.float16))
            out['mask'].append(ok.astype(np.uint8)); out['ab'].append((a, b)); out['nf'].append(used); out['pos'].append((r, y, x))
            got += 1
    return out, a, b

def remote_bursts(prefix):
    import urllib.parse
    items, tok = [], None
    while True:
        u = (f'{GCS}storage/v1/b/hdrplusdata/o?prefix={prefix}/bursts/&maxResults=1000&fields=items(name),nextPageToken'
             + (f'&pageToken={tok}' if tok else ''))
        j = json.load(urllib.request.urlopen(u, timeout=60)); items += [i['name'] for i in j.get('items', [])]; tok = j.get('nextPageToken')
        if not tok: break
    bursts = {}
    for n in items:
        if n.endswith('.dng') and 'payload_N' in n: bursts.setdefault(n.split('/')[2], []).append(n)
    return sorted(bursts.items())

def run(name, files, rng):
    dst = os.path.join(A.out, name + '.npz')
    if os.path.exists(dst): return
    if shutil.disk_usage(A.out).free < 2.5e9: raise SystemExit('stopping: less than 2.5 GB free on disk')
    frames = [load(f) for f in sorted(files)]
    if len(frames) < 3: print(name, 'skip: <3 frames'); return
    o, a, b = burst_pairs(frames, rng)
    if not o['noisy']: print(name, 'no crops'); np.savez(dst, empty=1); return
    np.savez_compressed(dst, noisy=np.stack(o['noisy']), clean=np.stack(o['clean']), mask=np.stack(o['mask']),
                        ab=np.array(o['ab'], np.float32), nf=np.array(o['nf'], np.int16), pos=np.array(o['pos'], np.int32))
    print(f'{name}: {len(frames)} frames a={a:.3g} b={b:.3g} crops {len(o["noisy"])} mean frames {np.mean(o["nf"]):.1f}', flush=True)

rng = np.random.default_rng(7)
for d in A.local:
    fs = glob.glob(os.path.join(d, '**', '*payload_N*.dng'), recursive=True)
    run(os.path.basename(os.path.normpath(d)), fs, rng)
if A.remote:
    bl = remote_bursts(A.remote)[A.skip:]
    if A.limit: bl = bl[:A.limit]
    for name, objs in bl:
        if os.path.exists(os.path.join(A.out, name + '.npz')): continue
        tmp = tempfile.mkdtemp(prefix='hdrp_')
        try:
            fs = []
            for o in objs:
                f = os.path.join(tmp, os.path.basename(o)); urllib.request.urlretrieve(GCS + 'hdrplusdata/' + o, f); fs.append(f)
            run(name, fs, rng)
        except SystemExit: raise
        except Exception as e: print(name, 'error', e, flush=True)
        finally: shutil.rmtree(tmp, ignore_errors=True)

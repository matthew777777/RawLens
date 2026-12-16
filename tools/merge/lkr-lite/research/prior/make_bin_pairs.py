# SPDX-License-Identifier: Apache-2.0
"""Real-data training pairs for LK-R 2x artefacts (bead dots on twigs, false colour on water / fences):
scale-down self-supervision on REAL bursts.

  input  = Lite 2x merge of the burst 2x2-binned (same-colour box bin -> half-size Bayer), sensor-size output
  target = Lite 1x merge of the full-resolution burst (natively sampled: no 2x reconstruction artefacts)
Both cover the same scene at the same pixel grid; the target is registered to the input (phase correlation,
then +-1 px search in 1/4 steps on green). Real optics, real noise, real Lite artefacts.

The binned frame is written into the top-left quarter of a copy of each source DNG (same metadata); the rest
holds 2 x 2 copies of it (median code at odd borders); Lite merges only that quarter (--crop).

  make_bin_pairs.py OUT_DIR BURST_DIR [BURST_DIR ...] [--crops 24] [--size 384] [--frames 16]
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile
import numpy as np
import tifffile
from scipy.ndimage import shift as ndshift

HERE = os.path.dirname(os.path.abspath(__file__))
LITE = os.path.join(HERE, '..', '..', 'build', 'host', 'lkrl_full_run')


def bin_bayer(raw):
    H, W = raw.shape[0] // 4 * 4, raw.shape[1] // 4 * 4
    r = raw[:H, :W].astype(np.float32)
    out = np.empty((H // 2, W // 2), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            p = r[dy::2, dx::2]
            out[dy::2, dx::2] = p.reshape(H // 4, 2, W // 4, 2).mean((1, 3))
    return out


STRUCT = {254, 256, 257, 258, 259, 262, 273, 277, 278, 279, 284, 322, 323, 324, 325, 330}


def cfa_page(t):
    for p in t.pages:
        for q in [p] + list(getattr(p, 'pages', None) or []):
            pi = q.tags.get('PhotometricInterpretation')
            if pi is not None and pi.value == 32803: return q, p
    # fallback: the largest single-channel 16-bit image (CFA without a readable PhotometricInterpretation)
    best = None
    for p in t.pages:
        for q in [p] + list(getattr(p, 'pages', None) or []):
            if len(q.shape) == 2 and q.dtype == np.uint16 and (best is None or q.size > best[0].size): best = (q, p)
    if best: return best
    raise ValueError('no CFA image')


def read_cfa(f):
    with tifffile.TiffFile(f) as t:
        q, _ = cfa_page(t); return q.asarray()


def write_cfa_dng(src, dst, arr):
    """Uncompressed single-IFD DNG: the CFA plus every non-structural tag of the source (IFD0 + CFA IFD)."""
    with tifffile.TiffFile(src) as t:
        q, p0 = cfa_page(t)
        tags = {}
        for page in (p0, q):
            for tg in page.tags.values():
                if tg.code in STRUCT or tg.code == 330: continue
                tags[tg.code] = tg
        extra = []
        for code, tg in sorted(tags.items()):
            v, n = tg.value, tg.count
            if isinstance(v, str):   # ASCII tags: drop non-ASCII characters (vendor strings)
                v = v.encode('ascii', 'ignore').decode(); n = len(v) + 1
            elif isinstance(v, bytes) and int(tg.dtype) == 2:
                v = v.decode('latin-1').encode('ascii', 'ignore').decode(); n = len(v) + 1
            try: extra.append((code, tg.dtype, n, v, True))
            except Exception: pass
    with tifffile.TiffWriter(dst) as w:
        w.write(arr, photometric=32803, compression=None, subfiletype=0, extratags=extra, metadata=None)


def run(args, log):
    r = subprocess.run(args, capture_output=True, text=True)
    open(log, 'w').write(r.stdout + r.stderr)
    return r.returncode == 0


def register(x, y):
    """shift (dy, dx) that maps target y onto input x (green, central region)."""
    H, W = x.shape[:2]
    c = (slice(H // 4, 3 * H // 4), slice(W // 4, 3 * W // 4))
    a, b = np.sqrt(np.clip(x[c][..., 1], 0, None)), np.sqrt(np.clip(y[c][..., 1], 0, None))
    a, b = a - a.mean(), b - b.mean()
    F = np.fft.fft2(a) * np.conj(np.fft.fft2(b)); F /= np.abs(F) + 1e-9
    cc = np.real(np.fft.ifft2(F)); iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    dy0 = iy - cc.shape[0] if iy > cc.shape[0] // 2 else iy; dx0 = ix - cc.shape[1] if ix > cc.shape[1] // 2 else ix
    best = None
    s = (slice(H // 2 - 256, H // 2 + 256), slice(W // 2 - 256, W // 2 + 256))
    for dy in np.arange(dy0 - 1, dy0 + 1.01, 0.25):
        for dx in np.arange(dx0 - 1, dx0 + 1.01, 0.25):
            g = ndshift(y[s][..., 1], (dy, dx), order=1)
            e = float(((x[s][16:-16, 16:-16, 1] - g[16:-16, 16:-16]) ** 2).mean())
            if best is None or e < best[0]: best = (e, dy, dx)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('bursts', nargs='+')
    ap.add_argument('--crops', type=int, default=24); ap.add_argument('--size', type=int, default=384)
    ap.add_argument('--frames', type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(5)
    for bd in a.bursts:
        try: one(a, bd, rng)
        except Exception as e: print(os.path.basename(os.path.normpath(bd)), 'skip:', e, flush=True)


def one(a, bd, rng):
    if True:
        name = os.path.basename(os.path.normpath(bd))
        dst = os.path.join(a.out, name + '.npz')
        if os.path.exists(dst): return
        src = sorted(glob.glob(os.path.join(bd, '*.dng')) + glob.glob(os.path.join(bd, 'in', '*.dng')))[:a.frames]
        if len(src) < 3: print(name, 'skip: < 3 frames'); return
        with tempfile.TemporaryDirectory(dir=a.out) as td:
            full, binned = os.path.join(td, 'full'), os.path.join(td, 'bin')
            os.makedirs(full); os.makedirs(binned)
            for i, f in enumerate(src):
                os.symlink(f, os.path.join(full, f'f{i:03}.dng'))
                raw = read_cfa(f)
                b = bin_bayer(raw)
                # 2 x 2 copies of the binned frame: the whole sensor moves together (a constant fill made the
                # full-sensor coarse alignment see no motion)
                t = np.full(raw.shape, np.median(b), np.float32)
                tt = np.tile(b, (2, 2)); hh, ww = min(tt.shape[0], t.shape[0]), min(tt.shape[1], t.shape[1])
                t[:hh, :ww] = tt[:hh, :ww]
                write_cfa_dng(f, os.path.join(binned, f'f{i:03}.dng'), np.round(t).astype(np.uint16))
            bh, bw = b.shape
            ok = run([LITE, binned, os.path.join(td, 'x.dng'), '--s', '2', '--crop', str(bw), str(bh), '--at', '0', '0',
                      '--fixed-reference'], os.path.join(a.out, name + '.x.log'))
            ok = ok and run([LITE, full, os.path.join(td, 'y.dng'), '--s', '1', '--crop', str(2 * bw), str(2 * bh), '--at', '0', '0',
                             '--fixed-reference'], os.path.join(a.out, name + '.y.log'))
            if not ok: print(name, 'lite failed'); return
            x = np.fromfile(os.path.join(td, 'x.dng.f32'), np.float32).reshape(2 * bh, 2 * bw, 3)
            y = np.fromfile(os.path.join(td, 'y.dng.f32'), np.float32).reshape(2 * bh, 2 * bw, 3)
        dy, dx = register(x, y)
        y = np.stack([ndshift(y[..., c], (dy, dx), order=3) for c in range(3)], -1)
        k = float(np.median(x[64:-64, 64:-64, 1]) / max(np.median(y[64:-64, 64:-64, 1]), 1e-6))
        S = a.size; H, W = x.shape[:2]
        xs, ys, at = [], [], []
        for _ in range(a.crops):
            i = int(rng.integers(32, H - 32 - S)) // 2 * 2; j = int(rng.integers(32, W - 32 - S)) // 2 * 2
            xs.append(x[i:i + S, j:j + S]); ys.append(y[i:i + S, j:j + S] * k); at.append((i, j))
        np.savez(dst, x=np.array(xs, np.float16), y=np.array(ys, np.float16), at=np.array(at), shift=(dy, dx), gain=k,
                 hw=(H, W))
        print(f'{name}: {len(src)} frames, shift ({dy:+.2f}, {dx:+.2f}) gain {k:.3f}, {a.crops} crops', flush=True)


if __name__ == '__main__':
    main()

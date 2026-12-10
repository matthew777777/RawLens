# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Real noisy/clean pairs from raw bursts (dn3): noisy = the reference frame, clean = motion-robust mean of the whole
burst aligned to it. Real sensor noise (row, chroma LF, hot pixels, black drift) is in the input, unlike synthesis.
  make_burst_pairs.py OUT.npz BURST_DIR [BURST_DIR ...] [--crop 256]
Per burst:
  * every DNG -> packed RGGB (4, H/2, W/2), black-subtracted, / (white - black) (rawpy, any CFA order)
  * global integer shift of each frame to frame 0 (phase correlation on packed green): the CFA phase is kept
  * noise var = a*x + b estimated by us (never the DNG NoiseProfile): robust per-intensity variance of (frame - ref) / 2
  * per-pixel weight from the 8x8-box difference in noise units: moving content falls back to fewer frames
  * crops (packed 256 = 512 CFA px) kept where >= 90 % of pixels averaged >= 75 % of the frames
Stored: noisy, clean (fp16), mask (u8: pixels whose target is a real average), a, b, n (frames), burst id."""
import argparse, os, glob, numpy as np, rawpy, cv2
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('dirs', nargs='+'); ap.add_argument('--crop', type=int, default=256)
ap.add_argument('--max-frames', type=int, default=16)
A = ap.parse_args()

def load(f):
    r = rawpy.imread(f)
    x = r.raw_image_visible.astype(np.float32)
    pat = r.raw_pattern; desc = r.color_desc.decode()
    bl = np.array(r.black_level_per_channel, np.float32); wl = float(r.white_level)
    blk = np.zeros_like(x)
    for i in range(2):
        for j in range(2): blk[i::2, j::2] = bl[pat[i, j]]
    x = (x - blk) / (wl - float(bl.mean()))
    # colour of each 2x2 position: 0 R, 1 G, 2 B (rawpy desc e.g. 'RGBG')
    col = [[desc[pat[i, j]] for j in range(2)] for i in range(2)]
    oy, ox = [(i, j) for i in range(2) for j in range(2) if col[i][j] == 'R'][0]
    x = x[oy:, ox:]; x = x[: x.shape[0] & ~1, : x.shape[1] & ~1]
    return np.stack([x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]])

def shift_to(ref_g, g):
    (dx, dy), _ = cv2.phaseCorrelate(ref_g.astype(np.float64), g.astype(np.float64))
    return int(round(dy)), int(round(dx))

def roll(p, dy, dx): return np.roll(p, (-dy, -dx), (1, 2))

def fit_noise(ref, frames):
    """var(x) = a x + b from robust (median) variance of frame differences per intensity bin."""
    xs, vs = [], []
    m = cv2.blur(ref.mean(0), (5, 5))
    for f in frames[:4]:
        d = (f - ref) / np.sqrt(2.0)
        for c in range(4):
            lv = cv2.blur(ref[c], (5, 5)); dc = d[c]
            for lo in np.linspace(0.002, 0.8, 40):
                sel = (lv > lo) & (lv < lo * 1.15 + 0.002) & (m < 0.9)
                if sel.sum() < 4000: continue
                v = dc[sel]; mad = np.median(np.abs(v - np.median(v))) * 1.4826
                xs.append(float(lv[sel].mean())); vs.append(mad * mad)
    xs, vs = np.array(xs), np.array(vs)
    a, b = np.polyfit(xs, vs, 1, w=1.0 / np.maximum(vs, 1e-12))
    return max(float(a), 1e-7), max(float(b), 1e-10)

N, C, M, AB, ID = [], [], [], [], []
for bi, d in enumerate(A.dirs):
    fs = sorted(glob.glob(os.path.join(d, '*.dng')) + glob.glob(os.path.join(d, '*.DNG')))[: A.max_frames]
    if len(fs) < 4: print('skip', d, len(fs)); continue
    try: P = [load(f) for f in fs]
    except Exception as e: print('skip', d, e); continue
    if any(p.shape != P[0].shape for p in P): print('skip size', d); continue
    ref = P[0]; rg = 0.5 * (ref[1] + ref[2])
    al = [ref]
    for p in P[1:]:
        dy, dx = shift_to(rg, 0.5 * (p[1] + p[2])); al.append(roll(p, dy, dx))
    a, b = fit_noise(ref, al[1:])
    H, W = ref.shape[1:]; c = A.crop; k0 = len(N); g = c // 4
    for y in range(g + 16, H - c - g - 16, c // 2):
        for x in range(g + 16, W - c - g - 16, c // 2):
            r = ref[:, y:y + c, x:x + c]
            if r.max() >= 0.95: continue
            var = np.maximum(a * np.clip(cv2.blur(r.mean(0), (5, 5)), 0, None) + b, 1e-10)
            rgc = 0.5 * (r[1] + r[2]); acc = r.copy(); wsum = np.ones((c, c), np.float32)
            for p in al[1:]:
                # local translation of this crop (integer packed px = 2 CFA px, keeps the CFA phase), search +-g
                win = p[:, y - g:y + c + g, x - g:x + c + g]; wg = 0.5 * (win[1] + win[2])
                best, by, bx = 1e30, 0, 0
                (dx, dy), _ = cv2.phaseCorrelate(rgc.astype(np.float64), wg[g:g + c, g:g + c].astype(np.float64))
                for sy in range(int(round(dy)) - 1, int(round(dy)) + 2):
                    for sx in range(int(round(dx)) - 1, int(round(dx)) + 2):
                        if abs(sy) > g or abs(sx) > g: continue
                        e = float(np.abs(wg[g + sy:g + sy + c, g + sx:g + sx + c] - rgc).mean())
                        if e < best: best, by, bx = e, sy, sx
                q = win[:, g + by:g + by + c, g + bx:g + bx + c]
                dd = cv2.blur((q - r).mean(0), (8, 8))
                z = np.abs(dd) / np.sqrt(2 * var / 4 / 64)
                w = np.clip(1.0 - (z - 2.0) / 2.0, 0, 1).astype(np.float32)
                acc += w[None] * q; wsum += w
            mk = wsum >= 0.6 * len(al)
            if mk.mean() < 0.6: continue
            N.append(r.astype(np.float16)); C.append((acc / wsum[None]).astype(np.float16))
            M.append(mk.astype(np.uint8)); AB.append((a, b, len(al))); ID.append(bi)
    print('%-40s frames %2d a %.2e b %.2e b/a %.3f crops %d' % (os.path.basename(d.rstrip('/')), len(al), a, b, b / a, len(N) - k0), flush=True)
np.savez(A.out, noisy=np.stack(N), clean=np.stack(C), mask=np.stack(M), ab=np.array(AB, np.float32), burst=np.array(ID),
         dirs=np.array([os.path.basename(d.rstrip('/')) for d in A.dirs]))
print('wrote', A.out, len(N), 'pairs')

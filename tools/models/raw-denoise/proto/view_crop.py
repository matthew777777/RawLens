# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Side-by-side of rdproto cores (+ optional GPU rawdn host) on a crop of a raw u16 frame, simple develop.
  view_crop.py RAW.u16 W H X Y SIZE BLACK WHITE WBR WBB A B OUT.png CORE[:k=v] ... [--host BIN --spv DIR] [--rot 90]
X,Y must put an R pixel at the crop origin (RGGB crop)."""
import argparse, json, subprocess, tempfile, os, numpy as np, cv2, rdproto
ap = argparse.ArgumentParser()
for k in ['raw', 'W', 'H', 'X', 'Y', 'S', 'black', 'white', 'wbr', 'wbb', 'a', 'b', 'out']: ap.add_argument(k)
ap.add_argument('cores', nargs='+'); ap.add_argument('--host'); ap.add_argument('--spv'); ap.add_argument('--rot', type=int, default=0)
ap.add_argument('--zoom', type=int, default=2); ap.add_argument('--chroma', type=float, default=4.0); ap.add_argument('--grain', type=float, default=0.0)
A = ap.parse_args()
W, H, X, Y, S = map(int, (A.W, A.H, A.X, A.Y, A.S)); bk, wh = float(A.black), float(A.white)
wb = (float(A.wbr), 1.0, float(A.wbb)); a, b = float(A.a), float(A.b)
raw = np.fromfile(A.raw, '<u2').reshape(H, W)[Y:Y + S, X:X + S].astype(np.float32)
x = (raw - bk) / (wh - bk)
outs = [('noisy', x)]
if A.host:
    with tempfile.TemporaryDirectory() as t:
        raw.astype('<u2').tofile(t + '/i.u16')
        r = subprocess.run([A.host, A.spv, t + '/i.u16', str(S), str(S), '0', str(bk), str(wh), A.wbr, A.wbb, t + '/o.u16',
                            repr(a), repr(b), '0'], capture_output=True, text=True)
        if r.returncode: raise SystemExit(r.stdout + r.stderr)
        o = (np.fromfile(t + '/o.u16', '<u2').reshape(S, S).astype(np.float32) / 65535.0 - 1.0 / 16) * 16.0 / 15
        outs.append(('GPU classic now', o))
for s in A.cores:
    name, _, kv = s.partition(':'); prm = {}
    for tk in filter(None, kv.split(',')):
        k, v = tk.split('='); v = json.loads(v)
        if k.startswith('c.'): prm.setdefault('cprm', {})[k[2:]] = v   # chroma-only override
        else: prm[k] = v
    outs.append((s, rdproto.denoise(x, a, b, wb, name, prm, A.chroma, A.grain)))
def develop(c):
    c = np.clip(c, 0, None)
    rgb = np.stack([c[0::2, 0::2] * wb[0], (c[0::2, 1::2] + c[1::2, 0::2]) / 2, c[1::2, 1::2] * wb[2]], -1)
    return rgb
ref = develop(x); lo, hi = np.percentile(develop(outs[-1][1]), 0.5), np.percentile(develop(outs[-1][1]), 99.5)
tiles = []
for n, c in outs:
    v = np.clip((develop(c) - lo) / (hi - lo), 0, 1) ** (1 / 2.2)
    v = (v[..., ::-1] * 255).astype(np.uint8)
    v = cv2.resize(v, None, fx=A.zoom, fy=A.zoom, interpolation=cv2.INTER_CUBIC)
    if A.rot == 90: v = cv2.rotate(v, cv2.ROTATE_90_CLOCKWISE)
    cv2.rectangle(v, (0, 0), (v.shape[1], 22), (0, 0, 0), -1); cv2.putText(v, n, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    tiles.append(v)
cols = min(len(tiles), 3); rows = (len(tiles) + cols - 1) // cols; th, tw = tiles[0].shape[:2]
img = np.full((rows * (th + 6), cols * (tw + 6), 3), 255, np.uint8)
for i, t in enumerate(tiles): r, c = divmod(i, cols); img[r * (th + 6):r * (th + 6) + th, c * (tw + 6):c * (tw + 6) + tw] = t
cv2.imwrite(A.out, img); print('wrote', A.out, img.shape)

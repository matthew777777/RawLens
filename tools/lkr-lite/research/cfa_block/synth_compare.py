# SPDX-License-Identifier: Apache-2.0
"""Block-CFA burst merge: direct (original samples) vs remosaic-to-Bayer first vs a true Bayer sensor.

Ground truth: procedural linear RGB at 4x oversampling. Each frame = GT shifted by a known
quarter-pixel offset, box-integrated to the sensor grid, sampled through the CFA (Bayer, Quad
block 2, Hexadeca block 4), Poisson-Gaussian noise. Every method reconstructs the 1x (sensor grid)
RGB image by the same regularised least squares with the known motion (bilinear warp model), so the
only difference is what the merge is fed: original block-CFA samples, or rawr's remosaic of each frame
read as Bayer. PSNR against the box-integrated reference-frame GT.

usage: python -I synth_compare.py REMOSAIC_CLI [--size 256] [--frames 1,4,8]
"""
import argparse, os, subprocess, tempfile
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

OS = 4  # GT oversampling


def gt_image(n, seed=1):
    rng = np.random.default_rng(seed)
    N = n * OS
    y, x = np.mgrid[0:N, 0:N].astype(np.float64) / OS
    r2 = (x - n / 2) ** 2 + (y - n / 2) ** 2
    zone = 0.5 + 0.5 * np.cos(np.pi * r2 / (n * 1.6))  # up to ~0.44 cycles/px at the quadrant corners (below Nyquist)
    # band-limited colour texture
    def blob(scale):
        f = rng.normal(size=(N // scale + 2, N // scale + 2))
        from scipy.ndimage import zoom
        return zoom(f, scale, order=3)[:N, :N]
    tex = [blob(6) * 0.15 + blob(2) * 0.08 for _ in range(3)]
    img = np.zeros((3, N, N))
    q = n // 2 * OS
    # quadrants: zone plate grey | colour zone | colour texture | sharp colour edges + text-like bars
    img[:, :q, :q] = zone[:q, :q]
    # tinted zone plate: fine luma detail, constant hue
    for c, t in enumerate((0.95, 0.75, 0.5)): img[c, :q, q:] = 0.05 + t * zone[:q, q:]
    for c in range(3): img[c, q:, :q] = 0.45 + tex[c][q:, :q]
    yy, xx = y[q:, q:], x[q:, q:]
    # sharp-edged colour patches (12 px) carrying fine luma bars (3 px period) and rings
    pid = (np.floor(xx / 12) * 7 + np.floor(yy / 12) * 3) % 5
    hues = np.array([[0.9, 0.3, 0.2], [0.2, 0.7, 0.3], [0.25, 0.35, 0.9], [0.85, 0.8, 0.3], [0.6, 0.6, 0.6]])
    luma = 0.35 + 0.5 * ((np.floor(xx / 3.0) + np.floor(yy / 7)) % 2) * (np.hypot(xx - xx.mean(), yy - yy.mean()) % 9 > 3)
    for c in range(3): img[c, q:, q:] = hues[pid.astype(int), c] * luma
    return np.clip(img, 0.02, 1.0) * 0.8


def integrate(gt, sy, sx, n):
    """Shift GT by (sy, sx) quarter-px (OS units) and box-integrate to the sensor grid."""
    g = np.roll(gt, (-sy, -sx), axis=(1, 2))
    return g.reshape(3, n, OS, n, OS).mean((2, 4))


def cfa_map(n, block, order=0):
    """Colour index per pixel (0 R, 1 G, 2 B) for a Bayer pattern of block x block same-colour cells."""
    i, j = np.mgrid[0:n, 0:n]
    bi, bj = (i // block) & 1, (j // block) & 1
    bay = np.array([[0, 1], [1, 2]])  # RGGB
    return bay[bi, bj]


def sample(rgb, cmap):
    return np.take_along_axis(rgb, cmap[None], 0)[0]


def warp_matrix(n, dy, dx):
    """Bilinear sampling: frame pixel p reads z at p + (dy, dx) (sensor px). n*n x n*n."""
    i, j = np.mgrid[0:n, 0:n]
    fy, fx = i + dy, j + dx
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    wy, wx = fy - y0, fx - x0
    rows, cols, vals = [], [], []
    for oy, ox, w in ((0, 0, (1 - wy) * (1 - wx)), (0, 1, (1 - wy) * wx), (1, 0, wy * (1 - wx)), (1, 1, wy * wx)):
        yy, xx = np.clip(y0 + oy, 0, n - 1), np.clip(x0 + ox, 0, n - 1)
        rows.append((i * n + j).ravel()); cols.append((yy * n + xx).ravel()); vals.append(w.ravel())
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))


def grad_ops(n):
    e = np.ones(n)
    d = sp.diags([-e, e[:-1]], [0, 1], shape=(n, n)).tolil(); d[-1, -1] = 0
    d = d.tocsr(); I = sp.identity(n)
    return sp.kron(I, d), sp.kron(d, I)


def reconstruct(frames, shifts, cmaps, n, lam_l, lam_c):
    """min sum_k |S_k W_k z - y_k|^2 + lam_l |grad Y|^2 + lam_c |grad (R-G, B-G)|^2, z = RGB planes."""
    P = n * n
    blocks, ys = [], []
    for y, (dy, dx), cm in zip(frames, shifts, cmaps):
        Wk = warp_matrix(n, dy, dx)
        sel = [sp.diags((cm.ravel() == c).astype(float)) @ Wk for c in range(3)]
        blocks.append(sp.hstack(sel)); ys.append(y.ravel())
    A = sp.vstack(blocks).tocsr(); b = np.concatenate(ys)
    gx, gy = grad_ops(n)
    I = sp.identity(P)
    L = sp.hstack([I / 4, I / 2, I / 4]); Cr = sp.hstack([I, -I, 0 * I]); Cb = sp.hstack([0 * I, -I, I])
    R = [np.sqrt(lam_l) * g @ L for g in (gx, gy)] + [np.sqrt(lam_c) * g @ C for g in (gx, gy) for C in (Cr, Cb)]
    M = (A.T @ A + sum(r.T @ r for r in R)).tocsr()
    # start: per-channel normalised scatter (coverage-weighted mean), then CG to convergence
    cov = np.asarray(A.sum(0)).ravel(); x0 = (A.T @ b) / np.maximum(cov, 1e-6)
    x0 = np.where(cov > 1e-6, x0, np.repeat(np.array([np.mean(b)]), 3 * P))
    z, info = sla.cg(M, A.T @ b, x0=x0, maxiter=4000, rtol=1e-9)
    return z.reshape(3, n, n)


def psnr(a, b, border=8):
    s = (slice(None), slice(border, -border), slice(border, -border))
    return 10 * np.log10(0.8 ** 2 / np.mean((a[s] - b[s]) ** 2))


def remosaic(raw, n, block, cli):
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "i"), os.path.join(d, "o")
        np.clip(np.round(raw * 1023), 0, 1023).astype("<u2").tofile(src)
        q = "3" if block == 2 else "2"
        subprocess.run([cli, src, dst, str(n), str(n), str(block), "0", q], check=True)
        return np.fromfile(dst, "<u2").reshape(n, n).astype(np.float64) / 1023


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--frames", default="1,4,8")
    ap.add_argument("--iso", type=float, default=1.0, help="noise scale (1 = bright daylight-ish)")
    a = ap.parse_args()
    n = a.size
    rng = np.random.default_rng(7)
    gt = gt_image(n)
    ref = integrate(gt, 0, 0, n)
    Ks = [int(k) for k in a.frames.split(",")]
    kmax = max(Ks)
    sh = [(0, 0)] + [tuple(rng.integers(-6, 7, 2)) for _ in range(kmax - 1)]  # quarter px, up to +-1.5 px
    clean = [integrate(gt, sy, sx, n) for sy, sx in sh]
    shifts = [(sy / OS, sx / OS) for sy, sx in sh]
    def noisy(x):
        sig = np.sqrt(a.iso * (0.0008 * x + 0.00002))
        return x + rng.normal(size=x.shape) * sig
    lams = [(l, 10 * l) for l in (1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3)]
    print(f"size {n}, iso x{a.iso}, shifts(px) {shifts[1:5]}...")
    for K in Ks:
        for label, block in (("bayer sensor", 1), ("quad", 2), ("hexadeca 4x4", 4)):
            cm = cfa_map(n, block)
            raws = [noisy(sample(c, cm)) for c in clean[:K]]
            res = {}
            best = max((psnr(reconstruct(raws, shifts[:K], [cm] * K, n, *l), ref), l) for l in lams)
            res["direct"] = best
            if block > 1:
                bay = cfa_map(n, 1)
                rem = [remosaic(r, n, block, a.cli) for r in raws]
                res["remosaic->bayer"] = max((psnr(reconstruct(rem, shifts[:K], [bay] * K, n, *l), ref), l) for l in lams)
            print(f"K={K:2d} {label:13s} " + "  ".join(f"{k} {v[0]:.2f} dB (lam {v[1][0]:g})" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()

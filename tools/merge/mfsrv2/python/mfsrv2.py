# SPDX-License-Identifier: Apache-2.0
"""MFSRv2 Python reference: RAW burst in, one clean linear RGB image out, at 1x or 2x.

  python mfsrv2.py BURST_DIR -o out                         # out.tif (linear, 16 bit) + out.png (preview)
  python mfsrv2.py a.dng b.dng c.dng -s 2 --crop 1000,800,1024,1024 -o crop
  python mfsrv2.py BURST_DIR --analytic-wronski -o pure     # published method only (Wronski'19 / IPOL'23)
  python mfsrv2.py --synthetic siemens -s 2 -o star         # known scene, prints PSNR/SSIM

The first file (by name) is the reference unless --ref says otherwise. Noise is always estimated from the
burst itself; noise metadata in the files is ignored. This is a reference, not a fast program: use --crop.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mfsrv2 import grey, imageio, kernel, merge, metrics, noise, pipeline  # noqa: E402

RAW_EXT = (".dng", ".arw", ".cr2", ".cr3", ".nef", ".raf", ".rw2", ".orf", ".pef")
SWITCHES = {            # flag -> (Options field, help); every MFSRv2 choice can be switched separately
    "exposure": ("exposure", "match frame brightness (D34, D38, D41)"),
    "dual-search": ("dual", "second near-motion search chain (D35)"),
    "consensus": ("consensus", "directions a tile cannot measure come from its neighbours (D43)"),
    "noise-gate": ("noise_gate", "block matching leaves its predicted motion only beyond the noise (D47)"),
    "camera-prior": ("camera_prior", "global camera motion settles period jumps on fine repeats (D45)"),
    "cross-check": ("cross_check", "near tile borders also test the neighbouring tile's motion (D44)"),
    "per-channel-noise": ("per_channel", "noise model per colour instead of one for the mosaic (D24)"),
    "scaled-rmax": ("rmax_scaled", "scale the few-frames threshold with the burst length (D40)"),
    "fine-motion": ("fine_motion", "4 px blocks choose among the neighbouring tiles' motion (D57)"),
    "flow-median": ("flow_median", "3x3 median of the block motion (D58)"),
    "edge-reject": ("edge_reject", "reject frames shifted across an edge (D59)"),
    "demosaic-fallback": ("demosaic", "demosaic the reference where the burst is rejected, blended softly (D60, D61)"),
    "robustness": ("robustness", "ghost rejection"),
    "motion-prior": ("prior", "stricter rejection where neighbouring tiles disagree"),
    "few-frames-rule": ("rc_rule", "use the reference alone where few frames agree (D8)"),
    "s3": ("s3", "supplement S.3 rejection of very fine patterns (D39)"),
}


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="*", help="burst folder or RAW files")
    ap.add_argument("-o", "--out", default="mfsrv2_out", help="output path without extension")
    ap.add_argument("-s", "--scale", type=int, choices=(1, 2), default=1)
    ap.add_argument("--analytic-wronski", action="store_true", help="pure mode: every MFSRv2 choice off")
    ap.add_argument("--frames", type=int, help="use the first N frames")
    ap.add_argument("--ref", type=int, default=0, help="index of the reference frame")
    ap.add_argument("--crop", help="x,y,w,h in raw pixels (made even)")
    ap.add_argument("--learned-noise", help="a,b[,samples]: learned per-device green noise prior at this ISO (D90); the burst fit checks it")
    ap.add_argument("--noise", help="a,b: set var = a*signal + b instead of estimating it (tests only)")
    ap.add_argument("--tile", type=int, choices=(16, 32, 64), help="alignment tile in raw pixels (default: from SNR)")
    ap.add_argument("--grey", choices=grey.VARIANTS, help="alignment grey")
    ap.add_argument("--kernel-law", choices=(*kernel.LAWS, kernel.CONTEXT), help="context = D56, the fast path's law")
    ap.add_argument("--borders", choices=("mask", "extend", "zero"), help="alignment at the image border (D29)")
    for f, (_, h) in SWITCHES.items():
        ap.add_argument(f"--{f}", action=argparse.BooleanOptionalAction, default=None, help=h)
    ap.add_argument("--synthetic", metavar="SCENE", help="zoneplate, siemens, slanted_edge, noise_texture, colour_patches or text")
    ap.add_argument("--synthetic-noise", default="lapis_day", help="lapis_day, lapis_dusk, lapis_night or pixel_day")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--npy", action="store_true", help="also write the float64 result as .npy")
    a = ap.parse_args(argv)
    if bool(a.input) == bool(a.synthetic):
        ap.error("give either a burst or --synthetic SCENE")
    return a


def options(a):
    """Options from the flags; explicit flags win over the mode. Returns (options, changed field names)."""
    base = pipeline.pure(s=a.scale) if a.analytic_wronski else pipeline.mfsrv2(s=a.scale)
    ch = {"grey": a.grey, "law": a.kernel_law, "edge": a.borders}
    ch.update({field: getattr(a, flag.replace("-", "_")) for flag, (field, _) in SWITCHES.items()})
    ch = {k: v for k, v in ch.items() if v is not None and v != getattr(base, k)}
    return replace(base, **ch), sorted(ch)


NOISE_AREA = 1024


def _widen(start, size, full):
    """Even range of at least NOISE_AREA around [start, start + size), inside [0, full)."""
    size2 = min(max(size, NOISE_AREA), full) // 2 * 2
    lo = min(max(start + size // 2 - size2 // 2, 0), full - size2) // 2 * 2
    return lo, lo + size2


def load(a):
    """Returns (frames, masks, variance floor, preview metadata, names, (frames, masks) for the noise estimate).

    With --crop the noise is measured on at least NOISE_AREA px around the crop: a small crop may be all texture.
    """
    from mfsrv2 import rawio
    files = []
    for p in a.input:
        files += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(RAW_EXT)) if os.path.isdir(p) else [p]
    files = files[:a.frames]
    if not files:
        raise SystemExit("no RAW files found")
    if not 0 <= a.ref < len(files):
        raise SystemExit(f"--ref {a.ref} but the burst has {len(files)} frames")
    files.insert(0, files.pop(a.ref))
    J, M, NJ, NM, floor = [], [], [], [], 0.0
    for f in files:
        fr = rawio.read_raw(f)
        n, sat, blk, _ = fr.normalized()
        if a.crop:
            x, y, w, h = (int(v) // 2 * 2 for v in a.crop.split(","))
            if x < 0 or y < 0 or w < 64 or h < 64 or y + h > n.shape[0] or x + w > n.shape[1]:
                raise SystemExit(f"--crop {a.crop} does not fit a {n.shape[1]}x{n.shape[0]} frame (minimum 64x64)")
            (y0, y1), (x0, x1) = _widen(y, h, n.shape[0]), _widen(x, w, n.shape[1])
            NJ.append(n[y0:y1, x0:x1].copy())
            NM.append(~(sat | blk)[y0:y1, x0:x1])
            n, sat, blk = (v[y:y + h, x:x + w].copy() for v in (n, sat, blk))
        if J and n.shape != J[0].shape:
            raise SystemExit(f"{f}: {n.shape[1]}x{n.shape[0]} does not match the reference")
        J.append(n)
        M.append(~(sat | blk))
        floor = max(floor, noise.quantisation_floor(fr.white, float(np.mean(fr.black))))
    return J, M, floor, rawio.read_colour(files[0]), [os.path.basename(f) for f in files], (NJ or J, NM or M)


def synthetic(a):
    from gen import honest
    size, n = 256, a.frames or 8
    hr = honest.chart(a.synthetic, size * 4 + 400, size * 4 + 400, seed=a.seed)
    b = honest.make_burst(hr, size, size, n, a.seed, K=4, s=a.scale, noise=a.synthetic_noise, S=4)
    J = [(r.astype(float) - b["black"][0]) / (b["white"] - b["black"][0]) for r in b["raw"]]
    M = [(r > 0) & (r < b["white"]) for r in b["raw"]]
    return J, M, noise.quantisation_floor(b["white"], b["black"][0]), b


def run(a, log=print):
    opt, changed = options(a)
    mode = "pure (Wronski'19 / IPOL'23)" if a.analytic_wronski else "MFSRv2"
    log(f"mode: {mode}" + (f", changed: {', '.join(changed)}" if changed else ""))
    truth, colour = None, {}
    if a.synthetic:
        J, M, floor, truth = synthetic(a)
        names, noise_from = [a.synthetic], (J, M)
    else:
        J, M, floor, colour, names, noise_from = load(a)
    log(f"{len(J)} frames, {J[0].shape[1]}x{J[0].shape[0]}, reference {names[0]}, {a.scale}x")
    if opt.rc_rule and not opt.rmax_scaled and 1 < len(J) <= merge.RMAX_IPOL + 1:
        log(f"WARNING: the published few-frames rule needs more than {merge.RMAX_IPOL + 1:.0f} frames; with {len(J)} the "
            "result is the reference frame alone. Use more frames, --scaled-rmax or --no-few-frames-rule.")
    t0 = time.time()
    if a.noise:
        na, nb = (float(v) for v in a.noise.split(","))
        model = noise.NoiseModel([na] * 3, [nb] * 3, "given", floor=floor)
    else:
        model = pipeline.estimate_noise(*noise_from, floor, learned=tuple(float(v) for v in a.learned_noise.split(",")) if a.learned_noise else None)
    log(f"noise ({model.source}): a {' '.join(f'{v:.2e}' for v in model.a)}, b {' '.join(f'{v:.1e}' for v in model.b)}")
    rgb, info = pipeline.merge_burst(J, model, opt, tile=a.tile)
    log(f"SNR {info['snr']:.1f}, tile {info['T']} px, weight kept {np.mean(info['r_mean']) if info['r_mean'] else 1:.3f}, "
        f"reference only on {100 * info['fallback'].mean():.1f} % of the image, {time.time() - t0:.0f} s")
    report = {"mode": mode, "changed": changed, "options": asdict(opt), "frames": names, "snr": info["snr"], "tile": info["T"],
              "noise": {"a": model.a.tolist(), "b": model.b.tolist(), "source": model.source}, "weight_kept": info["r_mean"],
              "reference_only": float(info["fallback"].mean())}
    if truth is not None:
        m = 8 * a.scale
        report["psnr"], report["ssim"] = metrics.psnr(rgb, truth["gt"], border=m), metrics.ssim(rgb, truth["gt"], border=m)
        log(f"against the true scene: PSNR {report['psnr']:.2f} dB, SSIM {report['ssim']:.4f} (border {m} px left out)")
    return rgb, report, colour


def main(argv=None):
    a = parse(argv)
    rgb, report, colour = run(a)
    from PIL import Image
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    imageio.write_tiff16(a.out + ".tif", rgb)
    Image.fromarray(imageio.preview(rgb, **colour)).save(a.out + ".png")
    if a.npy:
        np.save(a.out + ".npy", rgb)
    with open(a.out + ".json", "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"wrote {a.out}.tif, .png, .json" + (", .npy" if a.npy else ""))


if __name__ == "__main__":
    main()

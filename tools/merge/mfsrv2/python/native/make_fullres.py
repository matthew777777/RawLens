# SPDX-License-Identifier: Apache-2.0
"""A whole real burst in the runner's input layout, for timing runs (mfsrv2_nodes --native --no-dump): RAW, black, white and
the option set of an MFSRv2 fixture; everything else (noise model, tables, parameters, flow) the runner computes itself.
There is no reference output: these runs measure time and memory, the fixtures measure parity.

  python native/make_fullres.py NAME OUT_DIR [--frames 8] [--s 1] [--crop N | HxW]   # NAME from gate-set/manifest.json
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_nodes  # noqa: E402
import defects                                                               # noqa: E402
from mfsrv2 import noise, rawio  # noqa: E402


def prepare(paths, out, s=1, deshade=False, crop=""):
    """Frames `paths` (the first one is the reference) in the runner's input layout, written to folder `out`."""
    raws = []
    for f in paths:
        fr = rawio.read_raw(f)
        img, (ox, oy) = rawio.cfa.to_rggb(fr.raw, fr.pattern)
        h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
        if crop:
            ch, cw = (int(x) for x in (crop.split("x") if "x" in crop else (crop, crop)))
            y, x = (h - ch) // 4 * 2, (w - cw) // 4 * 2
            img = img[y:y + ch, x:x + cw]
        if raws and raws[0].shape != (img.shape[0] // 2 * 2, img.shape[1] // 2 * 2):
            raise ValueError(f"{f}: size differs from the first frame")
        raws.append(img[:h, :w].astype("<u2"))
        black, white = float(np.mean(fr.black)), float(fr.white)
        site = [float(np.asarray(fr.black)[2 * ((y + oy) & 1) + ((x + ox) & 1)]) for y in (0, 1) for x in (0, 1)]    # R, G, G, B (D100)
    raw = np.stack(raws)
    if not os.environ.get("MFSRV2_NO_DEFECTS"):    # D130
        bad = defects.find(raw)
        defects.repair(raw, bad)
        print(f"stuck pixels repaired: {len(bad)}")
    from mfsrv2 import opcodes
    gm = opcodes.bayer_gains(paths[0], raw.shape[1], raw.shape[2])
    if deshade and gm is not None and gm.max() > 1.2:
        print("camera ships a lens-shading map: its RAW is not pre-shaded, nothing to undo (F56)")
    elif deshade:                                  # D63: undo a gain the camera applied towards the corners; render_full puts it back
        bl, frames = black, [(f.astype(np.float64) - black) / (white - black) for f in raw]
        g = noise.shading_gain(frames, [(f > 0) & (f < white) for f in raw], noise.quantisation_floor(white, black))
        if g is not None:
            G = np.repeat(np.repeat(g, 2, 0), 2, 1)[: raw.shape[1], : raw.shape[2]]
            K = max(1, min(32, 65535 // int(white + 1)))     # more levels first: dividing whole counts by up to 3 made bands (F53)
            S4 = np.tile(np.array(site).reshape(2, 2), (raw.shape[1] // 2, raw.shape[2] // 2))
            raw = np.clip(np.round(K * (bl + (raw - S4) / G)), 0, K * white).astype("<u2")
            black, white, site = K * black, K * white, [K * black] * 4    # written around the mean black above
            os.makedirs(out, exist_ok=True)
            np.save(os.path.join(out, "shading.npy"), g.astype(np.float32))
            print("shading undone, largest gain %.2f" % g.max())
    # option set and constants from the fixture of the same mode, with this burst's levels
    key = "wall_buildings_133623_mfsrv2"
    entry = json.load(open(os.path.join(check_nodes.ROOT, "fixtures/manifest.json")))["fixtures"][key]
    z = np.load(os.path.join(check_nodes.ROOT, "fixtures/data", key + ".npz"))
    z = {k: z[k] for k in z.files if k != "raw_noise_area"}
    z["raw"], z["J"] = raw, raw[:1].astype(np.float64)          # J only feeds the exported grey constants
    entry = dict(entry, black=black, white=white, options=dict(entry["options"], s=s))
    os.makedirs(out, exist_ok=True)
    check_nodes.export(z, entry, out)
    kv = dict(l.split() for l in open(os.path.join(out, "params.txt")))
    kv["floor"] = repr(noise.quantisation_floor(white, black))
    kv.update({f"black{i}": repr(b) for i, b in enumerate(site)})
    with open(os.path.join(out, "params.txt"), "w") as fh:
        fh.writelines(f"{k} {v}\n" for k, v in kv.items())
    print(out, raw.shape, f"black {black} white {white}", os.path.getsize(os.path.join(out, "raw.npy")) >> 20, "MiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--deshade", action="store_true", help="measure and undo a gain the camera applied towards the corners (D63)")
    ap.add_argument("--crop", default="", help="centre crop in raw px: N or HxW (default: whole frame)")
    a = ap.parse_args()
    m = json.load(open(os.path.join(os.path.dirname(check_nodes.ROOT), "gate-set/manifest.json")))
    burst = next(z for z in m["real_bursts"] if z["name"] == a.name)
    root = os.path.expanduser(m["roots"]["bursts"])
    prepare([os.path.join(root, f["path"]) for f in burst["files"][:a.frames]], a.out, a.s, a.deshade, a.crop)


if __name__ == "__main__":
    main()

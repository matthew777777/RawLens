# SPDX-License-Identifier: Apache-2.0
"""MFSRv2 on one burst: a folder of DNG frames in, one linear DNG and a JPEG preview out. Usually started by ../../run.sh.

  python native/burst.py --in BURST_DIR --out OUT_DIR [--scale 1|2] [--ref N] [--limit N] [--name NAME]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_nodes                                                           # noqa: E402
import finish                                                                # noqa: E402
import make_fullres                                                          # noqa: E402


def driver_env():
    """KosmicKrisp where installed, else the loader's own choice; VK_DRIVER_FILES / VK_ICD_FILENAMES set by the user win."""
    env, icd = dict(os.environ), check_nodes.ICD["kosmickrisp"]
    if not env.get("VK_DRIVER_FILES") and not env.get("VK_ICD_FILENAMES") and os.path.exists(icd):
        env["VK_DRIVER_FILES"] = icd
    return env


def select_env(env, s):
    """D112, the checker / zipper selector: on by default (needs 3 frames, else the merge skips it). MFSRV2_NO_SELECT=1 = off, MFSRV2_SELECT = other weights."""
    if env.pop("MFSRV2_NO_SELECT", ""):
        env.pop("MFSRV2_SELECT", None)
    else:
        env.setdefault("MFSRV2_SELECT", os.path.join(os.path.dirname(HERE), "mfsrv2", "select2x.bin" if s == 2 else "select.bin"))
    # D122 / D125, KernelNet: on where weights exist for the scale (1x now). MFSRV2_NO_KERNELNET=1 = off, MFSRV2_KERNELNET = other weights.
    net = os.path.join(os.path.dirname(HERE), "mfsrv2", "kernelnet2x.bin" if s == 2 else "kernelnet.bin")
    if os.path.exists(net):
        env.setdefault("MFSRV2_KERNELNET", net)
    return env


def merge(paths, dng, jpg=None, s=1, say=print):
    """Merge frames `paths` (first = reference) and write the files. Temporary files live next to the result and are always removed."""
    t0, step = time.time(), lambda m: say(f"[{time.time() - t0:5.1f} s] {m}")
    tmp = tempfile.mkdtemp(prefix=".mfsrv2-", dir=os.path.dirname(os.path.abspath(dng)))
    try:
        step(f"reading {len(paths)} frames")
        make_fullres.prepare(paths, tmp + "/in", s, deshade=True)
        step(f"merging at {s}x on the GPU")
        r = subprocess.run([check_nodes.BUILD + "/mfsrv2_nodes", "--fixture", tmp + "/in", "--out", tmp, "--backend", "vk", "--spv", check_nodes.BUILD + "/spv",
                            "--native", "--fast", "--no-dump", "--rgb-only"], env=select_env(driver_env(), s), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            raise RuntimeError(f"merge failed (exit {r.returncode}):\n{r.stdout[-1500:]}")
        rgb = np.load(tmp + "/rgb.npy", mmap_mode="r")
        bad = re.search(r"non-finite (\d+)", r.stdout)
        if bad and int(bad[1]):
            say(f"warning: {bad[1]} values of the merge are not finite")
        kv = dict(l.split() for l in open(tmp + "/in/params.txt"))
        bl, wh = float(kv["black0"]), float(kv["white"])
        first = lambda: (np.load(tmp + "/in/raw.npy", mmap_mode="r")[0].astype(np.float64) - bl) / (wh - bl)
        sh = tmp + "/in/shading.npy"
        step("highlights, lens shading, DNG" + (" and preview" if jpg else ""))
        finish.Finisher(rgb, s, paths[0], np.load(sh) if os.path.exists(sh) else None, first, not os.environ.get("MFSRV2_NO_HL")).write(dng, jpg)
        step(f"done: {rgb.shape[1]} x {rgb.shape[0]}  {dng}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="folder with the DNG frames of one burst")
    ap.add_argument("--out", required=True, help="output folder (created when missing)")
    ap.add_argument("--scale", type=int, default=1, choices=(1, 2))
    ap.add_argument("--ref", type=int, default=0, help="index of the reference frame, in name order")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N frames (0 = all)")
    ap.add_argument("--name", default="", help="file name without extension (default: merged_1x / merged_2x)")
    ap.add_argument("--no-preview", action="store_true", help="write the DNG only")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        ap.error(f"no such folder: {a.src}")
    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith(".dng") and not f.startswith("."))
    if not 0 <= a.ref < max(len(files), 1):
        ap.error(f"--ref {a.ref}: the folder has {len(files)} frames")
    if len(files) < 2 or a.limit == 1 or a.limit < 0:
        ap.error(f"a merge needs at least 2 frames ({len(files)} DNG files in {a.src})")
    files = [files[a.ref]] + files[:a.ref] + files[a.ref + 1:]
    files = files[:a.limit] if a.limit else files
    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, a.name or f"merged_{a.scale}x")
    try:
        merge([os.path.join(a.src, f) for f in files], base + ".dng", None if a.no_preview else base + ".jpg", a.scale, lambda m: print(m, flush=True))
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit(f"mfsrv2: {e}")


if __name__ == "__main__":
    main()

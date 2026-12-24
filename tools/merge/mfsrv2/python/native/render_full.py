# SPDX-License-Identifier: Apache-2.0
"""Full-resolution renders of the gate-set bursts with the native fast merge: linear DNG (camera colours) + sRGB JPEG preview.
One burst from a folder: burst.py / run.sh.

  python native/render_full.py OUT_DIR [--s 1] [--frames 0 = all] [--only NAME ...]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import burst                                                                 # noqa: E402
import check_nodes                                                           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    m = json.load(open(os.path.join(os.path.dirname(check_nodes.ROOT), "gate-set/manifest.json")))
    root = os.path.expanduser(m["roots"]["bursts"])
    os.makedirs(a.out, exist_ok=True)
    for b in m["real_bursts"]:
        base = os.path.join(a.out, f"{b['name']}_{a.s}x")
        if a.only and b["name"] not in a.only or os.path.exists(base + ".dng"):
            continue
        files = [os.path.join(root, f["path"]) for f in b["files"]][:a.frames or None]
        try:
            burst.merge(files, base + ".dng", base + ".jpg", a.s, lambda t: print(b["name"], t, flush=True))
        except (RuntimeError, ValueError, OSError) as e:
            print(b["name"], "failed:", e, flush=True)


if __name__ == "__main__":
    main()

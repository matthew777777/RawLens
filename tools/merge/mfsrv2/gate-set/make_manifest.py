# SPDX-License-Identifier: Apache-2.0
"""MFSRv2 gate set (plan rev 2, M0.3): write gate-set/manifest.json with per-file SHA-256.

Images are never committed; the manifest pins exactly which local files the gates use, so a
changed or missing file is detected before any number is quoted.

  python make_manifest.py [--data ~/AndroidStudioProjects/mfsrv2-data] [--bursts ~/Downloads]
                          [--out manifest.json] [--verify]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

# Real-burst slices (plan section 11). Category chosen from a first-frame contact sheet on
# 2026-12-16; "notes" says what each burst is meant to exercise.
REAL_BURSTS = [
    ("wall_buildings_133623", "hdrplus_subset/IMG_20210228_133623", "wall", "facades, windows, sky; 20 frames; known panel/sky-dot cases"),
    ("street_samsung", "hdrplus_subset/Samsung", "wall", "street, building, parked car, foliage; 14 frames"),
    ("skyline_0543", "hdrplus_subset/0543_20150918_185854_904", "edges", "sunset skyline edges, dark foreground; 8 frames"),
    ("road_rock_184641", "My/Bursts/IMG_20260919_184641_979", "edges", "road, rock face, guard rail (rotated)"),
    ("foliage_field_153213", "My/Bursts/IMG_20261112_153213_172", "foliage", "grass/bush field, sky"),
    ("foliage_hedge_125318", "My/Bursts/IMG_20261112_125318_179", "foliage", "hedge, palm, clouds (rotated)"),
    ("tree_coast_5a9e", "hdrplus_subset/5a9e_20150328_160520_398", "foliage", "tree silhouette, sea, person far"),
    ("water_rocks_141353", "My/Bursts/IMG_20260917_141353_404", "water", "sea surface + rocks"),
    ("water_rocks_155201", "My/IMG_20261011_155201_466", "water", "waves on rocks, overcast; 12 frames"),
    ("water_bay_115802", "My/Bursts/IMG_20261010_115802_466", "water", "bay, dry grass, sky; 12 frames"),
    ("night_building_033221", "IMG_20261213_033221_burst", "night", "night facade, lit windows; 15 frames"),
    ("night_building_033211", "IMG_20261213_033211_burst", "night", "night, very dark, light strip; 15 frames"),
    ("dusk_road_194618", "My/IMG_20260921_194618_520", "night", "dusk street, lamps; 30 frames"),
    ("dusk_taxis_33TJ", "hdrplus_subset/33TJ_20150612_201525_012", "night", "dusk, taxis, backlit sky"),
    ("railing_160624", "My/Bursts-2026-12-15/new/IMG_20261215_160624_362", "repetitive", "wooden railing slats (rotated); real-burst stand-in for a test chart"),
    ("promenade_160700", "My/Bursts-2026-12-15/new/IMG_20261215_160700_466", "repetitive", "palm, promenade, dark foreground (rotated)"),
    ("sunflower_0030", "hdrplus_subset/0030_20151214_101221_477", "saturated", "saturated yellow/green, dark background"),
    ("person_rock_0039", "hdrplus_subset/0039_20141007_135645_851", "motion", "person close-up + rock; local motion"),
    ("museum_0009", "hdrplus_subset/0009_20160702_154921_383", "lowlight_indoor", "indoor machine, glass case; 7 frames"),
    ("plain_161912", "My/Bursts/IMG_20261110_161912_300", "flat", "overcast plain + hill; flat-noise PSD slice"),
]

FRAME_RE = re.compile(r"(payload_N\d+|_F\d+|_BURST_\d+|_burst_\d+|_\d\d|^im_\d+)\.dng$", re.I)


def sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def entry(path, root):
    return {"path": os.path.relpath(path, root), "bytes": os.path.getsize(path), "sha256": sha256(path)}


def build(args):
    data, bursts = os.path.expanduser(args.data), os.path.expanduser(args.bursts)
    m = {
        "schema": "mfsrv2-gate-set/1",
        "created": time.strftime("%Y-%m-%d"),
        "plan": "rawlens-mfsrv2-plan.md rev 2, section 11 + 16 (P1-P6)",
        "roots": {"data": args.data, "bursts": args.bursts},
        "paper_parity": {
            "kodak": {
                "source": "https://r0k.us/graphics/kodak/ (Kodak PhotoCD set, kodim01-24)",
                "note": "paper says 'Kodak (25 images)'; the standard set has 24 (P1)",
                "files": [entry(os.path.join(data, "kodak", f), data)
                          for f in sorted(os.listdir(os.path.join(data, "kodak"))) if f.endswith(".png")],
            },
            "mcmaster": {
                "source": "https://web.comp.polyu.edu.hk/cslzhang/CDM_Dataset.htm (McM.zip)",
                "licence": "free for research; cite Zhang, Wu, Buades, Li, JEI 20(2) 023016, 2011",
                "files": [entry(os.path.join(data, "mcmaster", "McM", f), data)
                          for f in sorted(os.listdir(os.path.join(data, "mcmaster", "McM")),
                                          key=lambda s: int(s.split(".")[0])) if f.endswith(".tif")],
            },
        },
        "real_bursts": [],
        "honest_synthetic": {
            "status": "generator spec in M1.2; seeds frozen here when the generator lands",
            "seeds": [],
        },
    }
    for name, rel, cat, notes in REAL_BURSTS:
        d = os.path.join(bursts, rel)
        frames = sorted(f for f in os.listdir(d) if FRAME_RE.search(f))
        m["real_bursts"].append({
            "name": name, "category": cat, "dir": rel, "notes": notes, "frames": len(frames),
            "files": [entry(os.path.join(d, f), bursts) for f in frames],
        })
        print(f"{name:26s} {cat:15s} {len(frames):3d} frames", flush=True)
    for k in ("kodak", "mcmaster"):
        print(f"{k:26s} {len(m['paper_parity'][k]['files'])} images")
    with open(args.out, "w") as fh:
        json.dump(m, fh, indent=1)
    print("wrote", args.out)


def verify(args):
    m = json.load(open(args.out))
    bad = 0
    groups = [(os.path.expanduser(m["roots"]["data"]), g["files"]) for g in m["paper_parity"].values()]
    groups += [(os.path.expanduser(m["roots"]["bursts"]), b["files"]) for b in m["real_bursts"]]
    for root, files in groups:
        for f in files:
            p = os.path.join(root, f["path"])
            if not os.path.exists(p) or sha256(p) != f["sha256"]:
                print("MISMATCH", p)
                bad += 1
    print("verify:", "OK" if bad == 0 else f"{bad} mismatches")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/AndroidStudioProjects/mfsrv2-data")
    ap.add_argument("--bursts", default="~/Downloads")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json"))
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        return verify(a)
    build(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

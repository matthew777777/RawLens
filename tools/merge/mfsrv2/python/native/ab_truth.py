# SPDX-License-Identifier: Apache-2.0
"""A/B of one native build under two environment settings, scored against the truth of bench/honest_baseline.py's scenes.
Used for speed changes that move pixels (search radius, reduced resolution): B is kept only if it is not worse.

  python native/ab_truth.py --b MFSRV2_FINE_R=1 [--a VAR=VAL,...] [--classes a,b] [--noise day,dusk,night] [--scales 1] [--seeds 41]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "bench")]
import check_nodes  # noqa: E402
import honest_baseline as hb  # noqa: E402
from mfsrv2 import noise  # noqa: E402


def env_of(s):
    return dict(kv.split("=", 1) for kv in s.split(",") if kv)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="")
    ap.add_argument("--b", required=True)
    ap.add_argument("--classes", default=",".join(hb.CLASSES))
    ap.add_argument("--noise", default="day,dusk,night")
    ap.add_argument("--scales", default="1")
    ap.add_argument("--seeds", default="41")
    a = ap.parse_args()
    key = "edge_mfsrv2"
    entry = json.load(open(os.path.join(check_nodes.ROOT, "fixtures/manifest.json")))["fixtures"][key]
    z = np.load(os.path.join(check_nodes.ROOT, "fixtures/data", key + ".npz"))
    z = {k: z[k] for k in z.files}
    base = dict(os.environ, VK_DRIVER_FILES=check_nodes.ICD["kosmickrisp"])
    rows = []
    for cls in a.classes.split(","):
        for nz in a.noise.split(","):
            for s in (int(x) for x in a.scales.split(",")):
                for seed in (int(x) for x in a.seeds.split(",")):
                    b = hb.burst(cls, nz, s, seed)
                    zz = dict(z, raw=b["raw"].astype(np.uint16), J=b["raw"][:1].astype(np.float64))
                    e = dict(entry, black=64.0, white=1023.0, options=dict(entry["options"], s=s))
                    sc = {}
                    with tempfile.TemporaryDirectory() as t:
                        os.mkdir(t + "/fx")
                        check_nodes.export(zz, e, t + "/fx")
                        kv = dict(line.split() for line in open(t + "/fx/params.txt"))
                        kv["floor"] = repr(noise.quantisation_floor(1023, 64))
                        kv["r_max"] = repr(8.0 * (12 - 1) / 19)
                        open(t + "/fx/params.txt", "w").writelines(f"{k} {v}\n" for k, v in kv.items())
                        for w, ev in (("a", a.a), ("b", a.b)):
                            os.mkdir(f"{t}/{w}")
                            r = subprocess.run([check_nodes.BUILD + "/mfsrv2_nodes", "--fixture", t + "/fx", "--out", f"{t}/{w}", "--backend", "vk",
                                                "--spv", check_nodes.BUILD + "/spv", "--native", "--fast", "--no-dump", "--rgb-only"],
                                               env=dict(base, **env_of(ev)), capture_output=True, text=True)
                            if r.returncode:
                                raise SystemExit(f"{cls} {nz} {w}: exit {r.returncode}\n{(r.stdout + r.stderr)[-800:]}")
                            rgb = np.load(f"{t}/{w}/rgb.npy").astype(np.float64)
                            sc[w] = hb.scores(rgb, b["gt"].astype(np.float64), rgb, s)
                    d = sc["b"]["psnr"] - sc["a"]["psnr"]
                    rows.append((cls, nz, s, d, sc["b"]["detail"] - sc["a"]["detail"]))
                    print(f"{cls:11s} {nz:5s} {s}x: A {sc['a']['psnr']:.2f} dB, B {d:+.3f}, detail {rows[-1][4]:+.3f}", flush=True)
    d = np.array([r[3] for r in rows])
    print(f"{len(rows)} scenes: B - A mean {d.mean():+.4f} dB, worst {d.min():+.3f}, best {d.max():+.3f}")


if __name__ == "__main__":
    main()

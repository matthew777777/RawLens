# SPDX-License-Identifier: Apache-2.0
"""Speed work against the truth: the synthetic scenes of bench/honest_baseline.py through the frozen and the --fast build, scored
against the known image. Where the motion cannot be seen (along a straight edge, in flat areas) any rounding picks another equally
good vector and speed_check.py sees a difference; this tells whether the image got worse.
Limits: mean PSNR loss <= MEAN dB, no scene worse by more than WORST dB, mean fringe not up by more than 2 %.

  python native/quality_check.py [--classes a,b] [--noise day,dusk,night] [--scales 1,2] [--seeds 41]
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "bench")]
import check_nodes  # noqa: E402
import honest_baseline as hb  # noqa: E402
import speed_check  # noqa: E402
from mfsrv2 import noise  # noqa: E402

MEAN, WORST = 0.02, 0.20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", default=",".join(hb.CLASSES))
    ap.add_argument("--noise", default="day,dusk,night")
    ap.add_argument("--scales", default="1,2")
    ap.add_argument("--seeds", default="41")
    ap.add_argument("--driver", default="kosmickrisp")
    a = ap.parse_args()
    key = "edge_mfsrv2"                                    # option set and grey constants; the rest is computed from the RAW
    entry = json.load(open(os.path.join(check_nodes.ROOT, "fixtures/manifest.json")))["fixtures"][key]
    z = np.load(os.path.join(check_nodes.ROOT, "fixtures/data", key + ".npz"))
    z = {k: z[k] for k in z.files}
    rows = []
    for cls in a.classes.split(","):
        for nz in a.noise.split(","):
            for s in (int(x) for x in a.scales.split(",")):
                for seed in (int(x) for x in a.seeds.split(",")):
                    b = hb.burst(cls, nz, s, seed)
                    zz = dict(z, raw=b["raw"].astype(np.uint16), J=b["raw"][:1].astype(np.float64))
                    e = dict(entry, black=64.0, white=1023.0, options=dict(entry["options"], s=s))
                    with tempfile.TemporaryDirectory() as t:
                        os.mkdir(t + "/fx")
                        check_nodes.export(zz, e, t + "/fx")
                        kv = dict(line.split() for line in open(t + "/fx/params.txt"))
                        kv["floor"] = repr(noise.quantisation_floor(1023, 64))
                        n = 12
                        kv["r_max"] = repr(8.0 * (n - 1) / 19)
                        open(t + "/fx/params.txt", "w").writelines(f"{k} {v}\n" for k, v in kv.items())
                        sc = {}
                        for w in ("frozen", "fast"):
                            os.mkdir(f"{t}/{w}")
                            code, log = speed_check.run(w, t + "/fx", f"{t}/{w}", a.driver, True)
                            if code:
                                raise SystemExit(f"{cls} {nz} {s}x {w}: exit {code}\n{log[-800:]}")
                            rgb = np.load(f"{t}/{w}/rgb.npy").astype(np.float64)
                            sc[w] = hb.scores(rgb, b["gt"].astype(np.float64), rgb, s)
                    d = {k: sc["fast"][k] - sc["frozen"][k] for k in sc["fast"]}
                    rows.append((cls, nz, s, seed, sc["frozen"]["psnr"], d["psnr"], sc["fast"]["fringe"] / sc["frozen"]["fringe"], d["detail"]))
                    if abs(d["psnr"]) > 0.05:
                        print(f"{cls:10s} {nz:5s} {s}x seed {seed}: frozen {sc['frozen']['psnr']:.2f} dB, fast {d['psnr']:+.3f}, detail {d['detail']:+.3f} dB", flush=True)
    d = np.array([r[5] for r in rows])
    f = np.array([r[6] for r in rows])
    print(f"{len(rows)} scenes: fast - frozen PSNR mean {d.mean():+.4f} dB, worst {d.min():+.3f}, best {d.max():+.3f}; detail mean {np.mean([r[7] for r in rows]):+.4f} dB; fringe x{f.mean():.4f}")
    ok = d.mean() >= -MEAN and d.min() >= -WORST and f.mean() <= 1.02
    print("quality within the limits" if ok else "quality NOT within the limits")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

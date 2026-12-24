# SPDX-License-Identifier: Apache-2.0
"""Speed work against the M2 freeze: the frozen build (host/frozen, tag mfsrv2-m2-freeze) and the current one with --fast run on
the same RAW; reports the image difference, the times and the peak memory. Limits :
RGB >= LIMIT_DB against the frozen output and at most LIMIT_SHARE of the values off by more than one 10-bit step. The owner asked for an
error limit; the numbers are ours. Control for LIMIT_SHARE: on the 1024^2 night crop the frozen build itself changes 2.7e-3 of its values
when its noise model moves by 0.1-0.3 %, a tenth of that estimate's standard error. Scenes with unobservable motion (edge) are judged
against the truth by quality_check.py.

  python native/speed_check.py [--driver kosmickrisp|android] [--only NAME] [--dirs DIR ...] [--runs 1]
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_nodes  # noqa: E402

HOST = os.path.dirname(check_nodes.BUILD)
LIMIT_DB, LIMIT_SHARE = 70.0, 5e-3
PHONE = "/data/local/tmp/mfsrv2-speed"


def builds(android):
    sub = "build-android" if android else "build"
    return {"frozen": os.path.join(HOST, "frozen/host", sub), "fast": os.path.join(HOST, sub)}


def run(which, fx, out, driver, dump):
    b = builds(driver == "android")[which]
    tail = ["--backend", "vk", "--native"] + (["--fast"] if which == "fast" else [])
    tail += (["--no-dump", "--rgb-only"] if which == "fast" else []) if dump else ["--no-dump"]
    if driver != "android":
        r = subprocess.run([b + "/mfsrv2_nodes", "--fixture", fx, "--out", out, "--spv", b + "/spv", *tail], capture_output=True, text=True,
                           env=dict(os.environ, VK_DRIVER_FILES=check_nodes.ICD[driver]))
        return r.returncode, r.stdout + r.stderr
    sh = lambda *c: subprocess.run(["adb", *c], capture_output=True, text=True)
    r = sh("shell", f"cd {PHONE} && rm -rf o && mkdir o && {which}/mfsrv2_nodes --fixture fx --out o --spv {which}/spv {' '.join(tail)}")
    if dump and r.returncode == 0:
        sh("pull", f"{PHONE}/o/rgb.npy", out)
    return r.returncode, r.stdout + r.stderr


def times(log):
    g = lambda p: sum(float(x) for x in re.findall(p, log))
    return {"noise fit": g(r"noise fit ms: ([\d.]+)"), "tables": g(r"^noise ms: ([\d.]+)") or g(r"\nnoise ms: ([\d.]+)"), "align": g(r"align ms: ([\d.]+)"),
            "merge": g(r"merge ms: ([\d.]+)"), "total": g(r"total ms: ([\d.]+)"), "MB": g(r"VmHWM\):\s+([\d.]+)") / 1024}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--driver", default="kosmickrisp")
    ap.add_argument("--only", default="")
    ap.add_argument("--dirs", nargs="*", default=[], help="inputs of make_fullres.py instead of the fixtures")
    ap.add_argument("--runs", type=int, default=1, help="timing runs per build, interleaved; the best is reported")
    ap.add_argument("--pulled", help="compare images pulled from a phone (android/run_speed.sh): DIR/<input>/{frozen,fast}/rgb.npy")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    man = json.load(open(os.path.join(check_nodes.ROOT, "fixtures/manifest.json")))["fixtures"]
    inputs = a.dirs or [k for k in man if a.only in k]
    bad = 0
    if a.pulled:
        for k in sorted(d for d in os.listdir(a.pulled) if os.path.isdir(os.path.join(a.pulled, d))):
            f = [os.path.join(a.pulled, k, w, "rgb.npy") for w in ("frozen", "fast")]
            if not all(map(os.path.exists, f)):
                bad += 1
                print(f"{k:32s} MISSING")
                continue
            x, y = (np.load(p).astype(np.float64) for p in f)
            e = np.abs(x - y)
            db, far = 10 * np.log10(1 / max((e * e).mean(), 1e-300)), float((e > 1 / 1023).mean())
            ok = db >= LIMIT_DB and far <= LIMIT_SHARE
            bad += not ok
            print(f"{k:32s} {'OK  ' if ok else 'FAIL'} {db:.1f} dB, largest {e.max():.1e}, over one step {far:.1e}")
        print("all within the limits" if not bad else f"{bad} NOT within the limits")
        return 1 if bad else 0
    if a.driver == "android":
        for w, b in builds(True).items():
            subprocess.run(["adb", "shell", f"mkdir -p {PHONE}/{w}"], check=True)
            subprocess.run(["adb", "push", "-q", b + "/mfsrv2_nodes", b + "/spv", f"{PHONE}/{w}/"], check=True)
            subprocess.run(["adb", "shell", f"chmod +x {PHONE}/{w}/mfsrv2_nodes"], check=True)
    for k in inputs:
        with tempfile.TemporaryDirectory() as tmp:
            fx = k
            if k in man:
                z = np.load(os.path.join(check_nodes.ROOT, "fixtures/data", k + ".npz"))
                fx = os.path.join(tmp, "fx")
                os.makedirs(fx)
                check_nodes.export({q: z[q] for q in z.files}, man[k], fx)
            if a.driver == "android":
                subprocess.run(["adb", "shell", f"rm -rf {PHONE}/fx"], check=True)
                subprocess.run(["adb", "push", "-q", fx, f"{PHONE}/fx"], check=True)
            rgb, best, failed = {}, {}, False
            for w in ("frozen", "fast"):
                out = os.path.join(tmp, w)
                os.makedirs(out)
                code, log = run(w, fx, out, a.driver, True)
                if code or not os.path.exists(out + "/rgb.npy"):
                    print(f"{os.path.basename(k):32s} {w}: RUN FAILED (exit {code}) {log.strip().splitlines()[-1] if log.strip() else ''}")
                    bad, failed = bad + 1, True
                    break
                rgb[w] = np.load(out + "/rgb.npy").astype(np.float64)
            if failed:
                continue
            for _ in range(a.runs):
                for w in ("frozen", "fast"):
                    code, log = run(w, fx, os.path.join(tmp, w), a.driver, False)
                    if code:
                        continue
                    t = times(log)
                    if w not in best or t["total"] < best[w]["total"]:
                        best[w] = dict(t, gpu=[x for x in log.splitlines() if "gpu" in x])
            e = np.abs(rgb["fast"] - rgb["frozen"])
            db, far = 10 * np.log10(1 / max((e * e).mean(), 1e-300)), float((e > 1 / 1023).mean())
            ok = db >= LIMIT_DB and far <= LIMIT_SHARE
            bad += not ok
            print(f"{os.path.basename(k):32s} {a.driver:11s} {'OK  ' if ok else 'FAIL'} {db:.1f} dB, largest {e.max():.1e}, over one step {far:.1e}", flush=True)
            for w, t in best.items():
                print(f"    {w:7s}" + "  ".join(f"{n} {t[n]:.0f}" for n in ("noise fit", "tables", "align", "merge", "total")) + " ms" + (f", {t['MB']:.0f} MB" if t["MB"] else ""))
                if a.verbose:
                    print("\n".join("            " + x[:260] for x in t["gpu"]))
    if a.driver == "android":
        subprocess.run(["adb", "shell", f"rm -rf {PHONE}"])
    print("all within the limits" if not bad else f"{bad} NOT within the limits")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

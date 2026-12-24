#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mali offline-compiler table of every node shader (plan section 9). Workgroup 8x8 where the shader leaves it open, as in the runner.

  python3 host/malioc_report.py [--cores Mali-G615,Mali-G720,Immortalis-G925] [--out research/shader-reports/nodes-mali.md]
"""
import argparse
import glob
import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="Mali-G615,Mali-G720,Immortalis-G925")
    ap.add_argument("--spv", default=os.path.join(HERE, "build-android/spv"))
    ap.add_argument("--out")
    a = ap.parse_args()
    tool = os.environ.get("MALIOC") or sorted(glob.glob("/Applications/Arm Performance Studio */mali_offline_compiler/malioc"))[-1]
    nodes = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(HERE, "../shaders/nodes/*.comp")))
    lines, bad = [], []
    for core in a.cores.split(","):
        lines += [f"## {core}", "", "| Shader | Work registers | Stack / spill (bytes) | Arithmetic | Load/store | Texture | Bound by |", "|---|---|---|---|---|---|---|"]
        for n in nodes:
            src = open(os.path.join(HERE, "../shaders/nodes", n + ".comp")).read()
            size = ["-S", "0=8", "-S", "1=8"] if "local_size_x_id" in src or '"node.glsl"' in src or '"gather.glsl"' in src or "local_size_x_id" in src else []
            r = subprocess.run([tool, "--core", core, "--vulkan", "--format", "json", *size, f"{a.spv}/{n}.spv"],
                               capture_output=True, text=True, check=True)
            v = json.loads(r.stdout)["shaders"][0]["variants"][0]
            prop = {p["name"]: p["value"] for p in v["properties"]}
            perf = v["performance"]
            cyc = dict(zip(perf["pipelines"], perf["total_cycles"]["cycle_count"]))
            stack, spill = prop.get("stack_size", 0) or 0, prop.get("stack_spill_bytes", prop.get("stack_spilling", 0)) or 0
            if stack or spill:
                bad.append(f"{core} {n}")
            ls, tx = cyc.get("load_store", 0), cyc.get("texture", 0)
            ar = cyc.get("arith_total", 0)
            lines.append(f"| {n} | {prop.get('work_registers_used')} | {stack} / {spill} | {ar:.2f} | {ls:.2f} | {tx:.2f} | "
                         f"{', '.join(x for x in perf['total_cycles']['bound_pipelines'] if x)} |")
        lines.append("")
    ver = subprocess.run([tool, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    text = f"# Mali reports of the M2.3 node shaders\n\n{ver}; total cycles per thread (loops counted once, so al_* per-tile shaders read too low); parity version (FP32 buffers, not tuned).\n\n" + "\n".join(lines)
    print(text)
    print("stack memory used by: " + ", ".join(bad) if bad else "no shader uses stack memory")
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Adreno offline-compiler table of the node shaders, from the output of RawLens tools/gpu/shader-analysis/analyze.py
--backend adreno run on host/build-android/spv-baked (workgroup size 8 x 8 baked in with spirv-opt
--set-spec-const-default-value "0:8 1:8": that tool does not pass specialisation constants).

  python3 host/aoc_report.py AOC_OUT_DIR [--out research/shader-reports/nodes-adreno.md]
"""
import argparse
import glob
import json
import os

COLS = [("Total instruction count", "instructions"), ("ALU instruction count - 32 bit", "ALU 32"),
        ("Memory read instruction count", "memory reads"), ("Memory write instruction count", "memory writes"),
        ("Full precision register footprint per shader instance", "registers"),
        ("Scratch memory usage per shader instance", "scratch"), ("ALU fiber occupancy percentage", "occupancy %")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    lines, bad, ver = [], [], ""
    for core in sorted(os.listdir(os.path.join(a.dir, "adreno"))):
        lines += [f"## {core}", "", "| Shader | " + " | ".join(c for _, c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for d in sorted(glob.glob(os.path.join(a.dir, "adreno", core, "*"))):
            name = os.path.basename(d).rsplit("-", 1)[0]
            r = json.load(open(os.path.join(d, "result.json")))
            try:
                v = json.loads(r["stdout"].split("}FATAL")[0] + ("}" if "}FATAL" in r["stdout"] else ""))
            except ValueError:
                v = {}
            ver = ver or v.get("producer", {}).get("compiler_version", "")
            main_ = next((s for s in v.get("shader_info", []) if s.get("name") == "main_stats"), None)
            if r["returncode"] or main_ is None:
                bad.append(f"{core} {name}")
                lines.append(f"| {name} | " + " | ".join(["compiler failed"] + [""] * (len(COLS) - 1)) + " |")
                continue
            st = {s["name"]: s["value"] for s in main_["stats"]}
            if st.get("Scratch memory usage per shader instance", "0") != "0":
                bad.append(f"{core} {name} (scratch)")
            lines.append(f"| {name} | " + " | ".join(st.get(k, "") for k, _ in COLS) + " |")
        lines.append("")
    text = (f"# Adreno reports of the M2 node shaders\n\nAOC 7.0.26, compiler {ver}; parity version (FP32 buffers, not tuned).\n\n"
            + "\n".join(lines) + ("\nProblems: " + ", ".join(bad) + "\n" if bad else "\nNo compiler failure, no scratch memory.\n"))
    print(text)
    if a.out:
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Push the Android S1 spike + SPIR-V + fixtures to a phone, run, pull dumps, check vs NumPy.
#   run_device_s1.sh FIXTURE_DIR OUT_DIR [adb serial]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
fx="$1"; out="$2"; ser="${3:-}"
adb=(adb); [ -n "$ser" ] && adb=(adb -s "$ser")
py="${PY:-$HOME/AndroidStudioProjects/mfsr-refs/venv/bin/python}"
d=/data/local/tmp/mfsrv2-s1
"${adb[@]}" shell "rm -rf $d && mkdir -p $d/spv $d/fx $d/out $d/cache"
"${adb[@]}" push -q "$here/build-android/mfsrv2_s1" $d/
"${adb[@]}" push -q "$here/build-android/spv/." $d/spv/
"${adb[@]}" push -q "$fx/raw.npy" "$fx/params.txt" $d/fx/
"${adb[@]}" shell "getprop ro.product.model; getprop ro.hardware.vulkan; getprop ro.soc.model"
"${adb[@]}" shell "cd $d && chmod +x mfsrv2_s1 && ./mfsrv2_s1 --spv spv --fixtures fx --out out --runs 30 --cache cache"
mkdir -p "$out"
"${adb[@]}" pull -q $d/out/. "$out/"
"$py" "$here/../python/spike/s1_fixtures.py" check "$fx" "$out"

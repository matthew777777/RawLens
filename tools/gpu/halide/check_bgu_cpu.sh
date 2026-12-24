#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Parity check: portable C++ BGU filters vs Halide AOT (host target).
# Env: HALIDE_PREFIX (default /opt/homebrew/opt/halide), WORK (default mktemp).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HALIDE="${HALIDE_PREFIX:-/opt/homebrew/opt/halide}"
GEN="$ROOT/tools/gpu/halide/generators"
WORK="${WORK:-$(mktemp -d)}"
mkdir -p "$WORK/host"
for name in bgu_spike_downsample bgu_fit bgu_look; do
    c++ -std=c++17 -O2 -fno-rtti -I "$HALIDE/include" "$GEN/$name.cpp" \
        "$HALIDE/lib/libHalide_GenGen.a" -L "$HALIDE/lib" -lHalide -lpthread -ldl \
        -o "$WORK/gen-$name"
    rt=-no_runtime
    [ "$name" = bgu_spike_downsample ] && rt=
    "$WORK/gen-$name" -g "$name" -o "$WORK/host" -e static_library,h "target=host$rt"
done
c++ -std=c++17 -O2 -I "$HALIDE/include" -I "$WORK/host" -I "$ROOT/app/src/main/cpp/bgu" \
    "$ROOT/tools/gpu/halide/bgu_cpu_parity.cpp" "$ROOT/app/src/main/cpp/bgu/bgu_cpu.cpp" \
    "$WORK/host/bgu_spike_downsample.a" "$WORK/host/bgu_fit.a" "$WORK/host/bgu_look.a" \
    -lpthread -ldl -o "$WORK/bgu_cpu_parity"
"$WORK/bgu_cpu_parity"

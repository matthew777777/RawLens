#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Host (macOS/Linux) build of the MFSR Halide tile aligner for the sr-pipeline CLI:
# same generators and recipes as the app's arm64 archives (build_aot.sh photon_align).
# Usage: tools/gpu/halide/build_host_aligner.sh [OUT_DIR]   (default tools/merge/sr-pipeline/build/halide-align)
# Env:   HALIDE_PREFIX (default /opt/homebrew/opt/halide), JAVA_HOME
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HALIDE="${HALIDE_PREFIX:-/opt/homebrew/opt/halide}"
OUT="${1:-$ROOT/tools/merge/sr-pipeline/build/halide-align}"
SRC="$ROOT/tools/gpu/halide/generators/photon_align"
JAVA_HOME="${JAVA_HOME:-$(/usr/libexec/java_home 2>/dev/null || dirname "$(dirname "$(readlink -f "$(command -v javac)")")")}"
mkdir -p "$OUT/gen"
c++ -std=c++17 -O2 -fno-rtti -I "$HALIDE/include" -I "$SRC" "$SRC/generator.cpp" "$HALIDE/lib/libHalide_GenGen.a" \
    -L "$HALIDE/lib" -lHalide -lpthread -ldl -Wl,-rpath,"$HALIDE/lib" -o "$OUT/gen/gen-photon_align"
g="$OUT/gen/gen-photon_align"; t=host-no_runtime
"$g" -g alignburst_base_f16 -f alignburst_base_f16 -o "$OUT/gen" -e static_library,h target=$t
"$g" -g alignburst_f16 -f alignburst_f16_global -o "$OUT/gen" -e static_library,h target=$t coarse_prior=256
"$g" -g alignburst_f16 -f alignburst_f16_l0 -o "$OUT/gen" -e static_library,h target=$t export_l0=true
"$g" -g alignflow_base -f alignflow_base -o "$OUT/gen" -e static_library,h target=$t
"$g" -g alignflow_f16 -f alignflow_f16 -o "$OUT/gen" -e static_library,h target=$t
"$g" -r halide_runtime_photon_align -o "$OUT/gen" -e static_library target=host
case "$(uname)" in Darwin) ext=dylib; jos=darwin ;; *) ext=so; jos=linux ;; esac
c++ -O3 -std=c++17 -shared -fPIC -I "$OUT/gen" -I "$SRC" -I "$HALIDE/include" \
    -I "$JAVA_HOME/include" -I "$JAVA_HOME/include/$jos" "$ROOT/tools/gpu/halide/burst_alignment_probe.cpp" \
    "$OUT/gen/alignburst_base_f16.a" "$OUT/gen/alignburst_f16_global.a" "$OUT/gen/alignburst_f16_l0.a" "$OUT/gen/alignflow_base.a" \
    "$OUT/gen/alignflow_f16.a" "$OUT/gen/halide_runtime_photon_align.a" -lpthread -ldl \
    -o "$OUT/librawlens_halide_align.$ext"
echo "$OUT/librawlens_halide_align.$ext"

#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 PHOTON_HALIDE_DIR ANDROID_CLANGXX OUTPUT_JNI_DIR" >&2
    exit 2
fi
halide=$1
compiler=$2
output=$3/arm64-v8a
source_dir=$(cd "$(dirname "$0")" && pwd)
archives="$halide/arm64-v8a"
mkdir -p "$output"
"$compiler" -O3 -std=c++17 -shared -static-libstdc++ -fPIC \
    -DRAWLENS_HALIDE_ONLY="${RAWLENS_HALIDE_ONLY:-0}" -I"$archives" -I"$halide/include" "$source_dir/burst_alignment_probe.cpp" \
    "$archives/alignburst_base_f16.a" "$archives/alignburst_f16_global.a" \
    "$archives/alignflow_base.a" "$archives/alignflow_f16.a" "$archives/libhalide_runtime_android.a" \
    -llog -Wl,--no-undefined -o "$output/librawlens_halide_probe.so"

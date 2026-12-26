#!/bin/bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# Rebuilds every committed app/src/main/assets/shaders/vf/*.spv from its .comp and
# records the source hashes in vf_spv_manifest.txt. Run it after editing any vf shader:
# the app loads the .spv, not the .comp. VfSpirvFreshTest fails when they disagree.
# (Found the hard way: vf_dualgreen is compiled by CMake, its reader vf_mhcyuv is
# not, so a plane format change shipped half-applied and videos turned purple.)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../../../app/src/main/assets/shaders/vf"
manifest="$here/vf_spv_manifest.txt"
: > "$manifest.tmp"
for spv in *.spv; do
    name="${spv%.spv}"; src="$name"; def=()
    case "$src" in *_nv12) src="${src%_nv12}"; def+=(-DOUT8) ;; esac
    case "$src" in *_cube) src="${src%_cube}"; def+=(-DRECORD_CUBE) ;; esac
    glslangValidator -V --target-env vulkan1.1 ${def[@]+"${def[@]}"} "$src.comp" -o "$spv" > /dev/null
    deps=("$src.comp")
    case "${def[*]-}" in *RECORD_CUBE*) deps+=("../record_cube.glsl") ;; esac
    echo "$spv $(shasum -a 256 "$spv" | cut -d' ' -f1) $(cat "${deps[@]}" | shasum -a 256 | cut -d' ' -f1) ${deps[*]}" >> "$manifest.tmp"
done
mv "$manifest.tmp" "$manifest"

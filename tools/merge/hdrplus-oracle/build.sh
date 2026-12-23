#!/bin/sh
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the HDR+ oracle: Burst Photo's own Swift + Metal at the pinned commit, headless.
#   build.sh <build-dir> [existing hdr-plus-swift checkout]
# Upstream is fetched, not vendored. The only edits: the DNG layer is io_stub.swift, and the Metal library is
# compiled at run time (no Xcode needed).
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=$1; src=$2
rev=69cb0572bb6712e160c448260125cb6099bdfd87
mkdir -p "$out"
if [ -z "$src" ]; then
  src="$out/hdr-plus-swift"
  [ -d "$src" ] || git clone -q https://github.com/martin-marek/hdr-plus-swift "$src"
fi
[ "$(git -C "$src" rev-parse HEAD)" = "$rev" ] || git -C "$src" checkout -q "$rev"
b="$src/burstphoto"
sed 's/device.makeDefaultLibrary()!/makeOracleLibrary()/' "$b/denoise.swift" > "$out/denoise.swift"
grep -q 'makeOracleLibrary()' "$out/denoise.swift"
{ cat "$b/misc/constants.h"
  cat "$b/align/align.metal" "$b/merge/spatial.metal" "$b/merge/frequency.metal" "$b/texture/texture.metal" "$b/exposure/exposure.metal" |
    grep -vE '^#include|^using namespace metal'; } > "$out/oracle.metal"
swiftc -O -o "$out/hdrplus_oracle" "$here/main.swift" "$here/io_stub.swift" "$out/denoise.swift" "$b/misc/helpers.swift" \
  "$b/align/align.swift" "$b/merge/spatial.swift" "$b/merge/frequency.swift" "$b/texture/texture.swift" "$b/exposure/exposure.swift"
echo "built $out/hdrplus_oracle (run with HDRP_ORACLE_METAL=$out/oracle.metal)"

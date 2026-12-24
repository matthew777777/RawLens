#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Rebuild the app's CineForm SPIR-V assets (app/src/main/assets/spirv/cfhd).
set -e
here=$(cd "$(dirname "$0")" && pwd)
dst="$here/../../../app/src/main/assets/spirv/cfhd"
tmp=$(mktemp -d)
"$here/build_spv.sh" "$tmp"
mkdir -p "$dst"
for s in wavelet_p210 count scan zero lowpass write; do cp "$tmp/cfhd_$s.spv" "$dst/$s.spv"; done
rm -rf "$tmp"
ls -la "$dst"

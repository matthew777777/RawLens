#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Rebuild the app's APV SPIR-V assets (app/src/main/assets/spirv/apv).
set -e
here=$(cd "$(dirname "$0")" && pwd)
dst="$here/../../../app/src/main/assets/spirv/apv"
tmp=$(mktemp -d)
"$here/build_spv.sh" "$tmp"
mkdir -p "$dst"
for s in dct_quant_p010 dct_quant_p210 entropy_count layout entropy_write entropy_zero; do cp "$tmp/$s.spv" "$dst/"; done
rm -rf "$tmp"
ls -la "$dst"

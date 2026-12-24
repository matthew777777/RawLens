#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compile the CFHD encoder shaders to SPIR-V (Vulkan 1.1). usage: build_spv.sh outDir
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?outDir}
mkdir -p "$out"
v() { glslangValidator -V --target-env vulkan1.1 "$@" >/dev/null 2>&1 || glslangValidator -V --target-env vulkan1.1 "$@"; }
v -o "$out/cfhd_wavelet.spv" "$here/wavelet.comp"
v -DINPUT_P210 -o "$out/cfhd_wavelet_p210.spv" "$here/wavelet.comp"
for m in count scan zero lowpass write; do
  M=$(echo $m | tr a-z A-Z)
  v -DMODE_$M -o "$out/cfhd_$m.spv" "$here/entropy.comp"
done

#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compile the APV encoder shaders (one pass: encode*; two passes: dct* + code*) to SPIR-V (Vulkan 1.1). usage: build_spv.sh outDir
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?outDir}
mkdir -p "$out"
v() { glslangValidator -V --target-env vulkan1.1 "$@" >"$out/glslang.log" || { cat "$out/glslang.log"; exit 1; }; }
v -o "$out/encode.spv" "$here/encode.comp"
v -DINPUT_P010 -o "$out/encode_p010.spv" "$here/encode.comp"
v -DINPUT_P010 -DINPUT_P210 -o "$out/encode_p210.spv" "$here/encode.comp"
for i in "" "_p010 -DINPUT_P010" "_p210 -DINPUT_P010 -DINPUT_P210"; do
  set -- $i
  case "$1" in _*) n=$1; shift ;; *) n= ;; esac
  v "$@" -o "$out/dct$n.spv" "$here/dct_quant.comp"
  v -DLEVELS_IN "$@" -o "$out/code$n.spv" "$here/encode.comp"
done

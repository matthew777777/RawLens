#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Compile the APV encoder shaders to SPIR-V (Vulkan 1.1). usage: build_spv.sh outDir
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?outDir}
mkdir -p "$out"
v() { glslangValidator -V --target-env vulkan1.1 "$@" >/dev/null || glslangValidator -V --target-env vulkan1.1 "$@"; }
v -o "$out/dct_quant.spv" "$here/dct_quant.comp"
v -DINPUT_P010 -o "$out/dct_quant_p010.spv" "$here/dct_quant.comp"
v -DINPUT_P010 -DINPUT_P210 -o "$out/dct_quant_p210.spv" "$here/dct_quant.comp"
v -DMODE_COUNT -o "$out/entropy_count.spv" "$here/entropy.comp"
v -DMODE_WRITE -o "$out/entropy_write.spv" "$here/entropy.comp"
v -DMODE_ZERO -o "$out/entropy_zero.spv" "$here/entropy.comp"
v -o "$out/layout.spv" "$here/layout.comp"

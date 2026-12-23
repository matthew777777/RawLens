#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Rebuilds every hp_*.spv next to its source (glslangValidator + SPIRV-Tools on PATH, or $VULKAN_SDK/bin).
set -e
cd "$(dirname "$0")"
[ -n "$VULKAN_SDK" ] && PATH="$VULKAN_SDK/bin:$PATH"
one() {  # one <source> <output> [defines]
  src=$1; out=$2; shift 2
  glslangValidator -V --quiet --target-env vulkan1.1 "$@" "$src.comp" -o "$out.spv"
  spirv-opt -O "$out.spv" -o "$out.spv"
  spirv-val --target-env vulkan1.1 "$out.spv"
}
one hp_load hp_load;  one hp_hot hp_hot
one hp_level0 hp_level0 -DLEVEL_FORMAT=r32f;  one hp_level0 hp_level0_h -DLEVEL_FORMAT=r16f
one hp_down hp_down -DLEVEL_FORMAT=r32f;      one hp_down hp_down_h -DLEVEL_FORMAT=r16f
one hp_align hp_align;    one hp_align hp_align_ev -DBRACKET
one hp_warp hp_warp;      one hp_warp hp_warp_diff -DDIFF
one hp_warp hp_warp_gate -DDIFF -DGATE;  one hp_mismatch hp_mismatch_gate -DGATE;  one hp_merge hp_merge_gate -DGATE
one hp_mismatch hp_mismatch;  one hp_mean hp_mean;  one hp_ref hp_ref
one hp_merge hp_merge;    one hp_merge hp_merge_ev -DBRACKET
one hp_finish hp_finish
one hp_blur hp_blur_ref -DREF;  one hp_blur hp_blur_weight
one hp_accum hp_accum;    one hp_output hp_output
one hp_fuse hp_fuse;    one hp_output hp_output_fuse -DFUSE

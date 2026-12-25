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
one hp_align hp_align;    one hp_align hp_align_ev -DBRACKET;  one hp_align hp_align_quick -DQUICK;  one hp_align hp_align_finest -DQUICK -DFINEST
one hp_level0 hp_level0_raw -DRAW -DLEVEL_FORMAT=r32f;  one hp_level0 hp_level0_raw_h -DRAW -DLEVEL_FORMAT=r16f
one hp_warp hp_warp;      one hp_warp hp_warp_diff -DDIFF;  one hp_join hp_join;  one hp_join hp_join_raw -DRAW
one hp_join hp_join_change -DCHANGE;  one hp_join hp_join_change_raw -DCHANGE -DRAW
one hp_rms hp_rms;  one hp_moved hp_moved;  one hp_wiener hp_wiener;  one hp_wiener hp_wiener_s -DSUBGROUP;  one hp_inverse hp_inverse
# The same without 16-bit arithmetic, for Qualcomm.
F=-Dmediump=highp
one hp_align hp_align_quick_f -DQUICK $F;  one hp_align hp_align_finest_f -DQUICK -DFINEST $F
one hp_wiener hp_wiener_f -DPAIRS $F;  one hp_wiener hp_wiener_s_f -DPAIRS -DSUBGROUP $F;  one hp_inverse hp_inverse_f $F
one hp_mismatch hp_mismatch;  one hp_mean hp_mean;  one hp_ref hp_ref
one hp_merge hp_merge;    one hp_merge hp_merge_ev -DBRACKET
one hp_finish hp_finish
one hp_blur hp_blur_ref -DREF;  one hp_blur hp_blur_weight
one hp_accum hp_accum;    one hp_output hp_output
one hp_soft hp_soft;    one hp_soft hp_soft_ref -DREF;  one hp_fine hp_fine;  one hp_output hp_output_fuse -DFUSE;  one hp_output hp_output_delta -DDELTA

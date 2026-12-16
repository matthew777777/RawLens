#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
# Build the desktop CLI, JNI library and shaders, then forward CLI arguments.
set -euo pipefail
module_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$module_dir/../../.." && pwd)"

if [[ $# == 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
Usage: tools/merge/sr-pipeline/run.sh --in BURST_DIR --out OUTPUT_DIR [options]

Defaults: RawLens MFSR (Vulkan, Wronski, 1×, FIR7, automatic noise LUT).
Builds the desktop CLI, native DNG/Vulkan library and shaders automatically.
Additional sr-pipeline options (e.g. --ref, --crop, --limit) are forwarded.
Requires JDK 21+, CMake, Vulkan headers/loader, glslangValidator and a Vulkan
driver. On macOS the driver is MoltenVK. See tools/merge/sr-pipeline/README.md.
JAVA_OPTS defaults to -Xmx6g; set it to override the desktop JVM heap.
HELP
    exit 0
fi

for tool in cmake java; do
    command -v "$tool" >/dev/null || { echo "Missing $tool; see $module_dir/README.md" >&2; exit 1; }
done
if [[ -z ${JAVA_HOME:-} ]]; then
    if [[ $(uname -s) == Darwin ]]; then
        export JAVA_HOME="$(/usr/libexec/java_home)"
    else
        java_bin="$(readlink -f "$(command -v java)")"
        export JAVA_HOME="$(dirname "$(dirname "$java_bin")")"
    fi
fi
native_dir="$module_dir/build/host"
cmake -S "$module_dir/host" -B "$native_dir" -DCMAKE_BUILD_TYPE=Release \
    "-DSRP_JAVA_HOME=$JAVA_HOME"
# Only build the CLI's library and shader targets, not the proof executables.
targets=(srpipeline_jni)
for shader in merge_accumulate gat align corr fft ica demosaic grad kernels divide robustness merge_splat green_residual green_normal_solve green_normal_resident merge_polynomial grey_fft corr_direct ica_wg noise_even noise_acc ca_warp grey_fir pyr_down flow_pick merge_twoband twoband_resolve twoband_dct twoband_tensor rob_feather; do
    targets+=("srp_${shader}_spv")
done
# The app's Vulkan path also uses these image-backed shaders and storage variants.
for shader in raw_image colour_diff kern_pre kern_cov ref_stats ref_hf motion_field rob_means rob_test unblocker rob_window noise_acc_img grey_fir_img green_gather green_gather2x merge_app merge_app_ref mfsr_finish mfsr_divide img_dump pyr_img hess_img flow_up flow_cand grey_half_img align_l2_img align_l2_tie align_l2_tie64 align_l1_img align_l1_tie ica_img rexture_fit zip_gate zip_gate_b pyr_even pyr_even_cells pyr_even_down pyr_even_gain pyr_even_up ref_fallback ref_fallback_demosaic ref_fallback_blend alignnet_in alignnet_conv alignnet_head kn_in kn_conv kn_conv4 kn_out kn_out4 period_guard blend_floor rob_window2d rob_window2d_h align_wg corr_argmin_wg corr_l2_fused raw_image_h colour_diff_h grey_fir_img_h pyr_img_h grey_half_img_h kern_pre_h kern_cov_h ref_stats_h ref_hf_h rob_means_h rob_test_h rob_window_h merge_app_a merge_app_ref_a mfsr_divide_a pyr_even_i pyr_even_cells_i pyr_even_down_i pyr_even_gain_i pyr_even_up_i ref_fallback_i ref_fallback_demosaic_i ref_fallback_blend_i mfsr_divide_i mfsr_finish_i noise_even_i ca_warp_i zip_gate_i merge_app_i merge_app_ref_i merge_app_ai merge_app_ref_ai mfsr_divide_ai rexture_fit_i; do
    targets+=("srp_${shader}_spv")
done
cmake --build "$native_dir" --parallel 8 --target "${targets[@]}"
(cd "$repo_dir" && ./gradlew :tools:sr-pipeline:installDist --console=plain)
case "$(uname -s)" in
    Darwin) native_lib="$native_dir/libsrpipeline_jni.dylib" ;;
    Linux) native_lib="$native_dir/libsrpipeline_jni.so" ;;
    *) echo "Unsupported host; use the manual build instructions." >&2; exit 1 ;;
esac
export JAVA_OPTS="${JAVA_OPTS:--Xmx6g}"
exec "$module_dir/build/install/sr-pipeline/bin/sr-pipeline" \
    --lib "$native_lib" --spv-dir "$native_dir" "$@"

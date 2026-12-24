#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Build the APV CPU reference + Vulkan encoder and check, for both shapes of
# the encoder (APV_PASSES 1 and 2):
#   1. GPU .apv == CPU .apv (byte-identical)
#   2. ffmpeg's APV decoder output == our RFC 9924 reconstruction (bit-exact)
# usage: tools/video/apv-vk/check.sh [outDir]
set -e
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-${TMPDIR:-/tmp}/apv-vk}
mkdir -p "$out"
"$here/build_spv.sh" "$out"
c++ -O2 -std=c++17 -o "$out/apv_ref" "$here/apv_ref.cpp"
# Mac driver: KosmicKrisp from the LunarG SDK when installed, else MoltenVK (Homebrew).
sdk=${VULKAN_SDK_MAC:-$(ls -d "$HOME"/VulkanSDK/*/macOS 2>/dev/null | tail -1)}
if [ -f "$sdk/share/vulkan/icd.d/libkosmickrisp_icd.json" ]; then
  export VK_DRIVER_FILES="$sdk/share/vulkan/icd.d/libkosmickrisp_icd.json"
else
  sdk=/opt/homebrew
fi
c++ -O2 -std=c++17 -I"$sdk/include" -L"$sdk/lib" -lvulkan \
  -Wl,-rpath,"$sdk/lib" -o "$out/apv_vk" "$here/apv_vk.cpp" "$here/apv_encoder.cpp"
W=1918 H=1082
ffmpeg -v error -y -f lavfi -i "testsrc2=size=${W}x${H}:rate=30" -frames:v 3 \
  -pix_fmt yuv422p10le -f rawvideo "$out/in.yuv"
for passes in 1 2; do
export APV_PASSES=$passes
for q in 12 30 50; do
  "$out/apv_ref" "$out/in.yuv" $W $H 3 $q "$out/ref.apv" "$out/rec.yuv"
  "$out/apv_vk" "$out/in.yuv" $W $H 3 $q "$out/vk.apv" "$out"
  cmp "$out/vk.apv" "$out/ref.apv"
  ffmpeg -v error -y -i "$out/vk.apv" -f rawvideo -pix_fmt yuv422p10le "$out/dec.yuv"
  cmp "$out/dec.yuv" "$out/rec.yuv"
  echo "$passes pass(es), qp $q: GPU == CPU, ffmpeg decode bit-exact"
done
# camera P010 input (app path): 4:2:0 -> 4:2:2 by row repeat, same bytes as CPU
ffmpeg -v error -y -f lavfi -i "testsrc2=size=1920x${H}:rate=30" -frames:v 2 \
  -pix_fmt p010le -f rawvideo "$out/in_p010.yuv"
"$out/apv_ref" "$out/in_p010.yuv" 1920 $H 2 24 "$out/ref_p010.apv" "$out/rec_p010.yuv" p010
"$out/apv_vk" "$out/in_p010.yuv" 1920 $H 2 24 "$out/vk_p010.apv" "$out" 1 p010
cmp "$out/vk_p010.apv" "$out/ref_p010.apv"
ffmpeg -v error -y -i "$out/vk_p010.apv" -f rawvideo -pix_fmt yuv422p10le "$out/dec_p010.yuv"
cmp "$out/dec_p010.yuv" "$out/rec_p010.yuv"
echo "$passes pass(es), p010 input: GPU == CPU, ffmpeg decode bit-exact"
# true 4:2:2 semi-planar input (APV takes: record shader writes one UV row per luma row)
ffmpeg -v error -y -f lavfi -i "testsrc2=size=1920x${H}:rate=30" -frames:v 2 \
  -pix_fmt p210le -f rawvideo "$out/in_p210.yuv"
"$out/apv_ref" "$out/in_p210.yuv" 1920 $H 2 24 "$out/ref_p210.apv" "$out/rec_p210.yuv" p210
"$out/apv_vk" "$out/in_p210.yuv" 1920 $H 2 24 "$out/vk_p210.apv" "$out" 1 p210
cmp "$out/vk_p210.apv" "$out/ref_p210.apv"
ffmpeg -v error -y -i "$out/vk_p210.apv" -f rawvideo -pix_fmt yuv422p10le "$out/dec_p210.yuv"
cmp "$out/dec_p210.yuv" "$out/rec_p210.yuv"
echo "$passes pass(es), p210 input: GPU == CPU, ffmpeg decode bit-exact"
done

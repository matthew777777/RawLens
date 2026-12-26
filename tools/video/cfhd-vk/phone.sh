#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Headless CFHD encoder run on an adb phone: NDK build of cfhd_vk, push,
# GPU samples == Mac CPU reference (cfhd_cli, chunk 4096), then GPU timing.
# usage: [ANDROID_SERIAL=...] tools/video/cfhd-vk/phone.sh [workDir] [repeats]
# Needs the Android NDK (ANDROID_NDK or the newest under ~/Library/Android/sdk/ndk).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:-${TMPDIR:-/tmp}/cfhd-phone}"
REP="${2:-10}"
D=/data/local/tmp/cfhdvk
NDK="${ANDROID_NDK:-$(ls -d ~/Library/Android/sdk/ndk/* | sort -V | tail -1)}"
CXX="$NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android29-clang++"
mkdir -p "$W"
"$HERE/build_spv.sh" "$W"
nice "$CXX" -O2 -std=c++17 -static-libstdc++ -o "$W/cfhd_vk_android" \
  "$HERE/cfhd_vk.cpp" "$HERE/cfhd_encoder.cpp" "$HERE/cfhd_ref.cpp" -lvulkan -landroid
nice clang++ -O2 -std=c++17 -o "$W/cfhd_cli" "$HERE/cfhd_ref.cpp" "$HERE/cfhd_cli.cpp"

gen() { [[ -f "$W/$2" ]] || ffmpeg -v error -y -f lavfi -i "$1" -frames:v 1 -f rawvideo "$W/$2"; }
gen "testsrc2=s=1920x1080,format=yuv422p10le" t1080.yuv
gen "testsrc2=s=272x200,format=yuv422p10le" e272.yuv
gen "cellauto=s=3840x2160:rule=110,format=yuv422p10le" n4k.yuv
gen "testsrc2=s=3840x2160,format=p210le" t4k_p210.yuv
gen "testsrc2=s=4080x3072,format=yuv422p10le" w4080.yuv

adb shell mkdir -p $D
adb push -q "$W"/*.spv "$W/cfhd_vk_android" "$W"/t1080.yuv "$W"/e272.yuv "$W"/n4k.yuv "$W"/t4k_p210.yuv "$W"/w4080.yuv $D/
adb shell chmod +x $D/cfhd_vk_android

fail=0
cases=("t1080.yuv 1920 1080" "e272.yuv 272 200" "n4k.yuv 3840 2160" "w4080.yuv 4080 3072")
for c in "${cases[@]}"; do
  read -r f w h <<<"$c"
  for q in 1 4 6; do
    adb shell "cd $D && ./cfhd_vk_android $f $w $h $q o.cfhd . 1" >/dev/null 2>&1
    adb pull -q $D/o.cfhd "$W/gpu.cfhd" >/dev/null
    "$W/cfhd_cli" enc "$W/$f" $w $h $q 4096 "$W/ref.cfhd" >/dev/null
    if cmp -s "$W/gpu.cfhd" "$W/ref.cfhd"; then echo "phone $f q$q: identical"; else echo "phone $f q$q: DIFFERENT"; fail=1; fi
  done
done
adb shell "cd $D && ./cfhd_vk_android t4k_p210.yuv 3840 2160 4 o.cfhd . 1 1 p210" >/dev/null 2>&1
adb pull -q $D/o.cfhd "$W/gpu.cfhd" >/dev/null
"$W/cfhd_cli" enc "$W/t4k_p210.yuv" 3840 2160 4 4096 "$W/ref.cfhd" p210 >/dev/null
if cmp -s "$W/gpu.cfhd" "$W/ref.cfhd"; then echo "phone p210 4K q4: identical"; else echo "phone p210 4K q4: DIFFERENT"; fail=1; fi

echo "timing ($REP repeats, first dropped, ms/frame):"
adb shell "cd $D && for r in 1 2 3; do
  echo '4K testsrc2 P210 q4:'; ./cfhd_vk_android t4k_p210.yuv 3840 2160 4 o.cfhd . $REP 1 p210 2>&1 | tail -2
  echo '4K noise q4:'; ./cfhd_vk_android n4k.yuv 3840 2160 4 o.cfhd . $REP 2>&1 | tail -2
  echo '1080p q4:'; ./cfhd_vk_android t1080.yuv 1920 1080 4 o.cfhd . $REP 2>&1 | tail -2
done" | grep -v '^GPU:'
[[ $fail == 0 ]] && echo "PHONE PARITY OK" || { echo "PHONE PARITY FAILED"; exit 1; }

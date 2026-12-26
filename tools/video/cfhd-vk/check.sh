#!/bin/bash
# Checks for the CFHD CPU reference and the Vulkan encoder (Mac).
#  1. our channel data == CineForm SDK channel data, byte for byte (needs the
#     SDK built for x86_64: CFHD_SDK=<clone> CFHD_SDK_BUILD=<build dir>; skipped otherwise)
#  2. ffmpeg decodes our .mov; chunked runs decode bit-identical to whole-band runs
#  3. PSNR floor per quality
#  4. Vulkan (KosmicKrisp, Vulkan SDK) sample == CPU sample at chunk 4096, byte for byte, and
#     ffmpeg decodes a GPU .mov (skip with CFHD_NO_GPU=1)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${WORK:-$(mktemp -d)}"
PY=/usr/bin/python3   # needs numpy
nice clang++ -O2 -std=c++17 "$HERE/cfhd_ref.cpp" "$HERE/cfhd_cli.cpp" -o "$W/cfhd_cli"
fail=0

frames=("testsrc2=s=1920x1080" "mandelbrot=s=1280x720" "testsrc=s=512x256" "cellauto=s=3840x2160:rule=110" "testsrc2=s=272x200"
        "testsrc2=s=1440x1080" "mandelbrot=s=1904x1080" "mandelbrot=s=2704x1520" "testsrc2=s=4080x3072" "testsrc2=s=48x48")
names=(t1080 m720 s256 n4k e272 w1440 w1904 w2704 w4080 e48)
sdkNames=(t1080 m720 s256 n4k e272 w1440 w1904 w2704 w4080)
for i in "${!frames[@]}"; do
  ffmpeg -v error -y -f lavfi -i "${frames[$i]},format=yuv422p10le" -frames:v 1 -f rawvideo "$W/${names[$i]}.yuv"
done
size() { case $1 in t1080) echo "1920 1080";; m720) echo "1280 720";; s256) echo "512 256";; n4k) echo "3840 2160";; e272) echo "272 200";;
  w1440) echo "1440 1080";; w1904) echo "1904 1080";; w2704) echo "2704 1520";; w4080) echo "4080 3072";; e48) echo "48 48";; esac; }

chdata() {  # print offset of the first channel marker (tag 4 = 0x1A4A)
  $PY -c "
import struct,sys
d=open(sys.argv[1],'rb').read(); i=0
while True:
    t,v=struct.unpack('>hH',d[i:i+4])
    if t==4 and v==0x1A4A: print(i); break
    i+=4+(v*4 if abs(t)>=0x4000 else 0)" "$1"
}

if [[ -n "${CFHD_SDK_BUILD:-}" ]]; then
  nice clang++ -arch x86_64 -O2 -std=c++17 -I"$CFHD_SDK/Common" "$HERE/sdk_tool.cpp" "$CFHD_SDK_BUILD/libCFHDCodec.a" -o "$W/sdk_tool"
  for n in "${sdkNames[@]}"; do
    read -r w h <<<"$(size $n)"
    qs="1 2 3 4 5 6"; [[ $n == n4k || $n == w* ]] && qs="1 4 6"
    for q in $qs; do
      "$W/sdk_tool" enc "$W/$n.yuv" $w $h $q "$W/sdk.cfhd" >/dev/null
      "$W/cfhd_cli" enc "$W/$n.yuv" $w $h $q 0 "$W/our.cfhd" >/dev/null
      a=$(chdata "$W/sdk.cfhd"); b=$(chdata "$W/our.cfhd")
      if cmp -s <(tail -c +$((a+1)) "$W/sdk.cfhd") <(tail -c +$((b+1)) "$W/our.cfhd"); then echo "SDK parity $n q$q: identical"
      else echo "SDK parity $n q$q: DIFFERENT"; fail=1; fi
    done
  done
else
  echo "SDK parity: skipped (set CFHD_SDK and CFHD_SDK_BUILD)"
fi

floor=(0 45 50 52 55 58 60)
# w*: widths whose band rows are padded (not a multiple of 64)
for n in t1080 m720 s256 n4k w1440 w1904 w2704 w4080; do
  read -r w h <<<"$(size $n)"
  for q in 1 4 6; do
    "$W/cfhd_cli" mov "$W/$n.yuv" $w $h $q 0 1 "$W/a.mov" >/dev/null
    "$W/cfhd_cli" mov "$W/$n.yuv" $w $h $q 4096 1 "$W/b.mov" >/dev/null
    ffmpeg -v error -y -i "$W/a.mov" -f rawvideo -pix_fmt yuv422p10le "$W/a.yuv"
    ffmpeg -v error -y -i "$W/b.mov" -f rawvideo -pix_fmt yuv422p10le "$W/b.yuv"
    same=$(cmp -s "$W/a.yuv" "$W/b.yuv" && echo same || echo DIFF)
    p=$($PY -c "
import numpy as np,sys
a=np.fromfile(sys.argv[1],'<u2').astype(np.int64); b=np.fromfile(sys.argv[2],'<u2').astype(np.int64)
d=a-b; m=(d*d).mean(); print(round(10*np.log10(1023**2/m),2) if m else 99)" "$W/$n.yuv" "$W/a.yuv")
    f=${floor[$q]}; [[ $n == n4k ]] && f=40   # full-swing binary noise: stress case
    ok=$($PY -c "print('ok' if $p >= $f else 'LOW')")
    echo "ffmpeg $n q$q: psnr $p ($ok), chunked decode $same, sizes $(stat -f %z "$W/a.mov")/$(stat -f %z "$W/b.mov")"
    [[ $same == same && $ok == ok ]] || fail=1
  done
done
if [[ -z "${CFHD_NO_GPU:-}" ]]; then
  # Vulkan SDK loader + KosmicKrisp driver (not MoltenVK); VULKAN_SDK overrides.
  VKSDK=${VULKAN_SDK:-$HOME/VulkanSDK/1.4.370.0/macOS}
  export VK_DRIVER_FILES=${VK_DRIVER_FILES:-$VKSDK/share/vulkan/icd.d/libkosmickrisp_icd.json}
  export PATH="$VKSDK/bin:$PATH"
  "$HERE/build_spv.sh" "$W"
  nice clang++ -O2 -std=c++17 -I"$VKSDK/include" -L"$VKSDK/lib" -lvulkan -Wl,-rpath,"$VKSDK/lib" \
    "$HERE/cfhd_vk.cpp" "$HERE/cfhd_encoder.cpp" "$HERE/cfhd_ref.cpp" -o "$W/cfhd_vk"
  for n in "${names[@]}"; do
    read -r w h <<<"$(size $n)"
    for q in 1 4 6; do
      "$W/cfhd_cli" enc "$W/$n.yuv" $w $h $q 4096 "$W/ref.cfhd" >/dev/null
      "$W/cfhd_vk" "$W/$n.yuv" $w $h $q "$W/vk.cfhd" "$W" 2 2>"$W/vk.log" || { cat "$W/vk.log"; exit 1; }  # 2 runs: re-use of buffers
      if cmp -s "$W/vk.cfhd" "$W/ref.cfhd"; then echo "GPU $n q$q: identical ($(stat -f %z "$W/vk.cfhd") bytes, $(grep -o 'GPU [0-9.]* ms' "$W/vk.log"))"
      else echo "GPU $n q$q: DIFFERENT ($(cmp "$W/vk.cfhd" "$W/ref.cfhd" 2>&1 | head -1))"; fail=1; fi
    done
  done
  # P210 input (the app's staging format): GPU reads it directly, CPU converts to planar
  for f in "testsrc2=s=1920x1080" "cellauto=s=3840x2160:rule=110" "testsrc2=s=1904x1080"; do
    read -r w h <<<"$(echo "$f" | sed 's/.*s=\([0-9]*\)x\([0-9]*\).*/\1 \2/')"
    ffmpeg -v error -y -f lavfi -i "$f,format=p210le" -frames:v 1 -f rawvideo "$W/p210.yuv"
    for q in 1 6; do
      "$W/cfhd_cli" enc "$W/p210.yuv" $w $h $q 4096 "$W/ref.cfhd" p210 >/dev/null
      "$W/cfhd_vk" "$W/p210.yuv" $w $h $q "$W/vk.cfhd" "$W" 1 1 p210 2>/dev/null
      if cmp -s "$W/vk.cfhd" "$W/ref.cfhd"; then echo "GPU p210 ${w}x$h q$q: identical"
      else echo "GPU p210 ${w}x$h q$q: DIFFERENT"; fail=1; fi
    done
    # P010 (4:2:0 staging of non-fused takes): chroma rows repeated on the GPU
    ffmpeg -v error -y -f lavfi -i "$f,format=p010le" -frames:v 1 -f rawvideo "$W/p010.yuv"
    "$W/cfhd_cli" enc "$W/p010.yuv" $w $h 4 4096 "$W/ref.cfhd" p010 >/dev/null
    "$W/cfhd_vk" "$W/p010.yuv" $w $h 4 "$W/vk.cfhd" "$W" 1 1 p010 2>/dev/null
    if cmp -s "$W/vk.cfhd" "$W/ref.cfhd"; then echo "GPU p010 ${w}x$h q4: identical"
    else echo "GPU p010 ${w}x$h q4: DIFFERENT"; fail=1; fi
  done
  # output larger than the starting capacity: buffer grows, frame encoded again
  "$W/cfhd_cli" enc "$W/n4k.yuv" 3840 2160 6 4096 "$W/ref.cfhd" >/dev/null
  # CFHD_CLOBBER: input overwritten once read (app slot recycling); the grow re-run must not read it
  CFHD_CLOBBER=1 CFHD_CAP=1000000 "$W/cfhd_vk" "$W/n4k.yuv" 3840 2160 6 "$W/vk.cfhd" "$W" 1 2>"$W/vk.log"
  if cmp -s "$W/vk.cfhd" "$W/ref.cfhd" && grep -q "grew 1 time" "$W/vk.log"; then echo "GPU grow path: identical after 1 grow"
  else echo "GPU grow path: FAILED ($(grep grew "$W/vk.log"))"; fail=1; fi

  "$W/cfhd_vk" "$W/t1080.yuv" 1920 1080 4 "$W/vk.mov" "$W" 1 3 2>/dev/null
  "$W/cfhd_cli" mov "$W/t1080.yuv" 1920 1080 4 4096 3 "$W/ref.mov" >/dev/null
  ffmpeg -v error -y -i "$W/vk.mov" -f rawvideo -pix_fmt yuv422p10le "$W/vk.yuv"
  ffmpeg -v error -y -i "$W/ref.mov" -f rawvideo -pix_fmt yuv422p10le "$W/ref.yuv"
  if cmp -s "$W/vk.yuv" "$W/ref.yuv"; then echo "GPU .mov (3 frames): ffmpeg decode == CPU .mov decode"
  else echo "GPU .mov: decode DIFFERENT"; fail=1; fi
fi

[[ $fail == 0 ]] && echo "ALL OK" || { echo "FAILED"; exit 1; }

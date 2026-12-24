#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds the LTM route benchmark into $1 (dex, libroute.so, shaders). Needs compiled app classes (githubDebug).
set -euo pipefail
cd "$(dirname "$0")/../../../.."; O=$1; B=tools/color/ltm/bench; SDK=$HOME/Library/Android/sdk; mkdir -p "$O/cls"
NDK=$(ls -d "$SDK"/ndk/* | tail -1)/toolchains/llvm/prebuilt/darwin-x86_64/bin
K=$(ls ~/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/kotlin-stdlib/2.4.10/*/kotlin-stdlib-2.4.10.jar)
C=app/build/intermediates/built_in_kotlinc/githubDebug/compileGithubDebugKotlin/classes
for s in 4080x3060:12 8160x6120:50; do d=${s%:*}; w=${d%x*}; h=${d#*x}; c=$(((w+255)/256)); gw=$((w/c)); gh=$((h/c)); mkdir -p "$O/${s#*:}"
  sg=$(python3 -c "print(.04*$gw/2)"); r=$(python3 -c "import math;print(math.ceil(3*$sg))")
  for p in 0 1 2; do glslangValidator -V --target-env vulkan1.1 -S comp --glsl-version 450 -DGW=$gw -DGH=$gh -DR=$r -DSIGMA=$sg -DPASS=$p "-DAB_LAYOUT=rgba16f,binding=5" -o "$O/${s#*:}/grid$p.spv" $B/grid.vk.comp -I$B >/dev/null; done; cp $B/grid.glsl "$O/${s#*:}/"; done
"$NDK/aarch64-linux-android29-clang++" -O2 -std=c++17 -shared -fPIC -static-libstdc++ $B/route.cpp -o "$O/libroute.so" -landroid -lnativewindow -lvulkan -lEGL -lGLESv3
for d in 12 50; do cp "$O/libroute.so" "$O/$d/"; done
javac -nowarn -cp "$C:$K:$SDK/platforms/android-36/android.jar" -d "$O/cls" $B/LtmRouteBench.java
(cd "$C" && jar cf "$O/app.jar" com/matthew/rawlens/*.class); (cd "$O/cls" && jar cf "$O/bench.jar" .)
"$SDK/build-tools/36.1.0/d8" --min-api 29 --release --lib "$SDK/platforms/android-36/android.jar" --output "$O/ltmbench.jar" "$O/bench.jar" "$O/app.jar" "$K" 2>&1 | grep -v -i warning | head -5
(cd app/src/main/resources && zip -qr "$O/ltmbench.jar" aces2)

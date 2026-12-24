#!/usr/bin/env bash
# Android arm64 CLI build of the same sources (NDK, API 29, links the system libvulkan).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ndk="${ANDROID_NDK:-$HOME/Library/Android/sdk/ndk/30.0.16248370}"
out="${1:-$here/build-android}"
nice -n 15 cmake -S "$here" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE="$ndk/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-29 >/dev/null
nice -n 15 cmake --build "$out" -j 4
echo "built: $out/mfsrv2_s1  spv: $out/spv"

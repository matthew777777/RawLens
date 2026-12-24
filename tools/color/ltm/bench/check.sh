#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Headless phone check of GlesLtm: usage check.sh BUILD_DIR SCENE_DIR SCENE:NIGHT...
# SCENE_DIR holds SCENE.f16 (2040x1530 RGBA16F). Needs compiled app classes (githubDebug). No app, no window.
set -euo pipefail
cd "$(dirname "$0")/../../../.."; O=$1; SC=$2; shift 2; B=tools/color/ltm/bench; SDK=$HOME/Library/Android/sdk; mkdir -p "$O/cls"
K=$(ls ~/.gradle/caches/modules-2/files-2.1/org.jetbrains.kotlin/kotlin-stdlib/2.4.10/*/kotlin-stdlib-2.4.10.jar)
C=app/build/intermediates/built_in_kotlinc/githubDebug/compileGithubDebugKotlin/classes
javac -nowarn -cp "$C:$K:$SDK/platforms/android-36/android.jar" -d "$O/cls" $B/LtmGlesCheck.java
(cd "$C" && jar cf "$O/app.jar" $(ls com/matthew/rawlens/*.class | grep -v TinyDngImageWriter)); (cd "$O/cls" && jar cf "$O/check.jar" .)
"$SDK/build-tools/36.1.0/d8" --min-api 29 --lib "$SDK/platforms/android-36/android.jar" --output "$O/ltmcheck.jar" "$O/check.jar" "$O/app.jar" "$K" 2>&1 | grep -v -i "warning\|Info:" | head -5 || true
(cd app/src/main/resources && zip -qr "$O/ltmcheck.jar" aces2)
T=/data/local/tmp/ltmcheck; adb shell "mkdir -p $T"
adb push -q "$O/ltmcheck.jar" app/src/main/assets/shaders/ltm/ltm.glsl app/src/main/assets/shaders/display/agx_srgb8.glsl $T/
for s in "$@"; do adb push -q "$SC/${s%%:*}.f16" $T/; done
adb shell "chmod 444 $T/ltmcheck.jar; cd $T; CLASSPATH=$T/ltmcheck.jar app_process -Xmx400m $T com.matthew.rawlens.LtmGlesCheck $T $* 2>&1"
adb shell "rm -rf $T"

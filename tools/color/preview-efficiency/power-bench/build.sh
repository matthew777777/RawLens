#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Usage: build.sh OUT_DIR   -> OUT_DIR/vfpower.apk
set -eu
here=$(cd "$(dirname "$0")" && pwd); out=$1; mkdir -p "$out/cls"
sdk="$HOME/Library/Android/sdk"; bt="$sdk/build-tools/36.1.0"; jar="$sdk/platforms/android-36/android.jar"
javac -nowarn --release 11 -cp "$jar" -d "$out/cls" "$here"/src/com/matthew/vfpower/*.java
"$bt/d8" --min-api 30 --lib "$jar" --output "$out" $(find "$out/cls" -name '*.class' | sed 's/\$/\\$/g' | xargs -I{} echo {})
"$bt/aapt2" link -I "$jar" --manifest "$here/AndroidManifest.xml" -o "$out/u.apk"
(cd "$out" && zip -q u.apk classes.dex)
"$bt/zipalign" -f 4 "$out/u.apk" "$out/vfpower.apk"
"$bt/apksigner" sign --ks "$HOME/.android/debug.keystore" --ks-pass pass:android "$out/vfpower.apk"

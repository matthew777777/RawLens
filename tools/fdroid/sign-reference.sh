#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Sign F-Droid's own unsigned build of RawLens with the release key, giving
# the reference APK for the recipe's Binaries: line. F-Droid's CI built the
# file itself, so the APKs match by construction (same image, same scanner
# deletions, same NDK host binaries). A local Mac build cannot match.
#
# Usage: tools/fdroid/sign-reference.sh <fdroiddata job id> <versionName> <versionCode>
#   job id: the "fdroid build" job of the fdroiddata MR pipeline (its
#   artifacts keep tmp/com.matthew.rawlens_<code>.apk or unsigned/...).
# Env: RAWLENS_KEYSTORE, RAWLENS_KEY_ALIAS (apksigner prompts for passwords).
# Output: RawLens-<versionName>-fdroid.apk, ready to upload to the GitHub release.
set -euo pipefail
job=$1; name=$2; code=$3
expected=cf7fbdb85442b6b73a17f729d7ce2cff974e9b31641ce979611e86e6bea9a769
sdk=${ANDROID_HOME:-$HOME/Library/Android/sdk}
apksigner=$(ls -d "$sdk"/build-tools/*/ | sort -V | tail -1)apksigner
base="https://gitlab.com/matthew777777/fdroiddata/-/jobs/$job/artifacts/raw"
unsigned=$(mktemp -t rawlens-unsigned).apk
for path in "tmp/com.matthew.rawlens_$code.apk" "unsigned/com.matthew.rawlens_$code.apk"; do
    if curl -fsL -o "$unsigned" "$base/$path"; then echo "fetched $path"; break; fi
done
test -s "$unsigned" || { echo "no unsigned APK in job $job artifacts" >&2; exit 1; }
out="RawLens-$name-fdroid.apk"
# Same schemes as earlier releases: v2 only. No zipalign: F-Droid's output
# is already aligned and any rewrite would change the compared bytes.
"$apksigner" sign --ks "${RAWLENS_KEYSTORE:?}" --ks-key-alias "${RAWLENS_KEY_ALIAS:?}" \
    --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled false \
    --out "$out" "$unsigned"
got=$("$apksigner" verify --print-certs "$out" | sed -n 's/.*certificate SHA-256 digest: //p' | head -1)
[ "$got" = "$expected" ] || { echo "signed with $got, recipe expects $expected" >&2; exit 1; }
echo "$out OK ($got). Upload: gh release upload $name $out --clobber"

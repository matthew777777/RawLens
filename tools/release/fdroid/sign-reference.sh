#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Sign F-Droid's own unsigned build of RawLens with the release key, giving
# the reference APK for the recipe's Binaries: line. F-Droid's CI built the
# file itself, so the APKs match by construction (same image, same scanner
# deletions, same NDK host binaries). A local Mac build cannot match.
#
# Usage: tools/release/fdroid/sign-reference.sh <fdroiddata job id> <versionName> <versionCode>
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
# Same schemes as earlier releases: v2 only. --alignment-preserved: without
# it apksigner re-pads local file headers (baseline.prof 2 -> 6 bytes in
# 2.4.66), so F-Droid's copied signature no longer fits its own build
# ("CHUNKED_SHA256 digest mismatch"). The entries must stay byte-identical.
"$apksigner" sign --ks "${RAWLENS_KEYSTORE:?}" --ks-key-alias "${RAWLENS_KEY_ALIAS:?}" \
    --alignment-preserved \
    --v1-signing-enabled false --v2-signing-enabled true --v3-signing-enabled false \
    --out "$out" "$unsigned"
got=$("$apksigner" verify --print-certs "$out" | sed -n 's/.*certificate SHA-256 digest: //p' | head -1)
[ "$got" = "$expected" ] || { echo "signed with $got, recipe expects $expected" >&2; exit 1; }
# Everything before the signing block must be F-Droid's bytes, unchanged.
python3 - "$unsigned" "$out" <<'PY' || { echo "$out: ZIP entries differ from F-Droid's build" >&2; exit 1; }
import struct, sys
u = open(sys.argv[1], "rb").read(); s = open(sys.argv[2], "rb").read()
e = u.rfind(b"PK\x05\x06"); cd = struct.unpack("<I", u[e + 16:e + 20])[0]
sys.exit(0 if u[:cd] == s[:cd] else 1)
PY
echo "$out OK ($got). Upload: gh release upload $name $out --clobber"

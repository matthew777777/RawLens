#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
#
# Builds the complete corresponding source archive for a release tag:
#   RawLens-<tag>-source.tar.gz
# GitHub's automatic tag archives omit submodules (third_party/libjxl and its
# nested third_party/*), so attach this archive to each GitHub release.
# It contains the tag's tree, every submodule at its pinned commit, and the
# libjpeg-turbo tarball CMake builds from.
#
# Usage: tools/release/make_source_release.sh <tag> [output-dir]
set -euo pipefail

tag="${1:?usage: $0 <tag> [output-dir]}"
out="${2:-$PWD}"
repo="$(git rev-parse --show-toplevel)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

git -C "$repo" rev-parse --verify --quiet "refs/tags/$tag^{commit}" >/dev/null \
  || { echo "no such tag: $tag" >&2; exit 1; }

name="RawLens-$tag"
git clone --quiet --no-local "$repo" "$work/$name"
git -C "$work/$name" checkout --quiet "refs/tags/$tag"
git -C "$work/$name" submodule update --init --recursive --quiet

jpeg="$work/$name/third_party/libjpeg-turbo"
ver="$(sed -n 's/^set(LIBJPEG_TURBO_VERSION "\(.*\)")/\1/p' "$work/$name/app/src/main/cpp/CMakeLists.txt")"
hash="$(sed -n 's/.*URL_HASH "SHA256=\([0-9a-f]*\)".*/\1/p' "$work/$name/app/src/main/cpp/CMakeLists.txt")"
if [ ! -f "$jpeg/libjpeg-turbo-$ver.tar.gz" ]; then
  mkdir -p "$jpeg"
  curl -sSfL -o "$jpeg/libjpeg-turbo-$ver.tar.gz" \
    "https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/$ver/libjpeg-turbo-$ver.tar.gz"
fi
echo "$hash  $jpeg/libjpeg-turbo-$ver.tar.gz" | shasum -a 256 -c --quiet

# Record exactly what went in.
{
  echo "tag: $tag"
  echo "commit: $(git -C "$work/$name" rev-parse HEAD)"
  echo "libjpeg-turbo: $ver sha256 $hash"
  git -C "$work/$name" submodule status --recursive
} > "$work/$name/SOURCE-MANIFEST.txt"

find "$work/$name" -name .git -prune -exec rm -rf {} +
mkdir -p "$out"
tar -C "$work" -czf "$out/$name-source.tar.gz" "$name"
shasum -a 256 "$out/$name-source.tar.gz"

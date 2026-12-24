#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
# LK-R v2 in one command: builds the Vulkan program once, then merges a burst folder.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'HELP'
Usage: ./run.sh --in BURST_DIR --out OUTPUT_DIR [options]

  --scale 1|2      output size (default 1)
  --frames N       use only the first N frames (default: all)
  --ref N          reference frame, counted from 0 in name order (default: the sharpest)
  --crop W H X Y   merge only this part, in sensor pixels
  --name NAME      output file name (default merged_1x / merged_2x)

Writes NAME.dng (linear RGB, for any RAW editor); an existing file of that name is replaced.
Needs cmake, a C++17 compiler, glslc, and Vulkan headers, loader and driver. See README.md.
HELP
}
need() { [[ $1 -ge $2 ]] || { echo "$3 needs $(($2 - 1)) value(s)" >&2; exit 2; }; }

in="" out="" scale=1 name="" args=()
[[ $# -gt 0 ]] || { usage; exit 0; }
while [[ $# -gt 0 ]]; do
    case $1 in
        --in) need $# 2 "$1"; in=$2; shift 2 ;;
        --out) need $# 2 "$1"; out=$2; shift 2 ;;
        --scale) need $# 2 "$1"; scale=$2; shift 2 ;;
        --name) need $# 2 "$1"; name=$2; shift 2 ;;
        --frames) need $# 2 "$1"; args+=(--frames "$2"); shift 2 ;;
        --ref) need $# 2 "$1"; args+=(--reference "$2" --fixed-reference); shift 2 ;;
        --crop) need $# 5 "$1"; args+=(--crop "$2" "$3" --at "$4" "$5"); shift 5 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n $in && -n $out ]] || { echo "--in and --out are needed" >&2; exit 2; }
[[ $scale == 1 || $scale == 2 ]] || { echo "--scale is 1 or 2" >&2; exit 2; }
[[ -d $in ]] || { echo "No folder $in" >&2; exit 1; }
shopt -s nullglob
files=("$in"/*.dng)
[[ ${#files[@]} -ge 2 ]] || { echo "$in: ${#files[@]} .dng file(s), a burst needs at least 2 (names must end in .dng)" >&2; exit 1; }

build="$here/vulkan/build"
log="$(mktemp -t lkr-build.XXXXXX)"
trap 'rm -f "$log"' EXIT
if ! { cmake -S "$here/vulkan" -B "$build" && cmake --build "$build" --target lkrv2_run -j 4; } >"$log" 2>&1; then
    echo "Build failed:" >&2; tail -30 "$log" >&2; exit 1
fi

mkdir -p "$out"
result="$out/${name:-merged_${scale}x}.dng"
rm -f "$result"
if ! "$build/lkrv2_run" "$in" "$result" --s "$scale" ${args[@]+"${args[@]}"} >"$log" 2>&1 || [[ ! -s $result ]]; then
    echo "Merge failed:" >&2; tail -20 "$log" >&2; exit 1
fi
rm -f "$result.f32"   # the same pixels as raw floats, for the tests
grep -E '^(device:|[0-9]+ frames)' "$log" || true
sed -n 's/.*TOTAL(merge) \([0-9]*\).*/merge time: \1 ms/p' "$log"
echo "wrote $result"

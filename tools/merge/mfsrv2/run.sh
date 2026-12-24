#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# MFSRv2 in one command: builds the native merge and its shaders, prepares Python once, then merges a burst folder.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# == 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    cat <<'HELP'
Usage: tools/merge/mfsrv2/run.sh --in BURST_DIR --out OUTPUT_DIR [options]

  --scale 1|2    output size (default 1)
  --ref N        reference frame, counted from 0 in name order (default 0)
  --limit N      use only N frames, the reference included (default: all)
  --name NAME    output file name (default merged_1x / merged_2x)
  --no-preview   write the DNG only

Writes NAME.dng (linear RGB) and NAME.jpg (preview); existing files of that name are replaced.
Needs cmake, ninja, glslangValidator, Vulkan headers, loader and driver, Python 3.10+. See tools/merge/mfsrv2/README.md.
MFSRV2_PYTHON=/path/to/python picks another Python (numpy, scipy, rawpy, tifffile, pillow).
HELP
    exit 0
fi

for tool in cmake ninja glslangValidator; do
    command -v "$tool" >/dev/null || { echo "Missing $tool; see $here/README.md" >&2; exit 1; }
done

has_modules() { "$1" -c 'import numpy, scipy, rawpy, tifffile, PIL' >/dev/null 2>&1; }
py="${MFSRV2_PYTHON:-}"
if [[ -z $py ]]; then
    for c in "$here/.venv/bin/python" "$here/../../../.venv-mfsrv2/bin/python"; do
        if [[ -x $c ]] && has_modules "$c"; then py="$c"; break; fi
    done
fi
if [[ -z $py ]]; then
    echo "First run: installing the Python packages into $here/.venv"
    python3 -m venv "$here/.venv"
    "$here/.venv/bin/python" -m pip install --quiet -r "$here/python/requirements.txt"
    py="$here/.venv/bin/python"
fi
has_modules "$py" || { echo "$py lacks numpy, scipy, rawpy, tifffile or pillow" >&2; exit 1; }

log="$(mktemp -t mfsrv2-build.XXXXXX)"
trap 'rm -f "$log"' EXIT
if ! bash "$here/host/build_host.sh" >"$log" 2>&1; then
    echo "Build failed:" >&2; tail -30 "$log" >&2; exit 1
fi
nice -n 10 "$py" "$here/python/native/burst.py" "$@"

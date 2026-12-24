#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
# Builds and runs the panorama stitcher check. Usage: run.sh [frame width] [case]; PANO_OUT=dir keeps pictures.
set -e
cd "$(dirname "$0")"
B="${TMPDIR:-/tmp}/rawlens-pano-check"
c++ -std=c++17 -O3 -Wall -Wextra -o "$B" pano_check.cpp ../../../app/src/main/cpp/pano/pano.cpp
exec nice -n 10 "$B" "$@"

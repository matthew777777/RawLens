#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# usage: run.sh BUILD_DIR MP(12|50) FRAMES PAUSE_MS. Headless: runs from the shell, no app, no window.
set -e
T=/data/local/tmp/ltmbench
case $2 in 12) D="-Dw=4080 -Dh=3060";; 50) D="-Dw=8160 -Dh=6120";; esac
adb shell "mkdir -p $T"; adb push -q "$1/$2" "$1/ltmbench.jar" $T/ >/dev/null 2>&1 || adb push "$1/$2" "$1/ltmbench.jar" $T/ >/dev/null
adb shell "chmod 444 $T/ltmbench.jar; cd $T; CLASSPATH=$T/ltmbench.jar app_process $D $T com.matthew.rawlens.LtmRouteBench $T/$2 $3 $4 2>&1"

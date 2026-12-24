#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# DCG 16:9 RAW14 probe: sensor mode 16 (4x crop), 10 (full field) or 19 (full field, 9216-row readout).
# Same recipe as 2xdsg14 (mode 13) plus the sensor-mode-helper kBinMode skip. Restores everything on exit.
set -eu
[ "$(id -u)" = 0 ]
[ "$(getenforce)" = Enforcing ]
test ! -e /data/adb/rawlens-lapis/lease
MODE=$1; FRAMES=${2:-60}
case "$MODE" in 10|16|19|13) ;; *) exit 2;; esac
BASE=/data/local/tmp/rawlens-dcg169-m$MODE${DCG_TAG:-}
mkdir -p "$BASE"; chmod 700 "$BASE"
META=/vendor/lib64/mt6878/libmtkcam_metastore.so
CORE=/vendor/lib64/mt6878/libmtkcam_hal_core_utils.so
SMH=/vendor/lib64/mt6878/libcam.sensor_mode_helper.so
META_SHA=95eded2eef1767fdb07f74d31a4ef1a9b40668e6d5984d30444e0165a489a7dc
CORE_SHA=287418474d0ddb781e5c6c33f4c38367e690061617a0bb599ddedb836a8bd8cc
SMH_SHA=ec0224cf5054e8ed100d024cbbb6150cd64944a0e26b9377586f0e5971e639a1
for f in "$META:$META_SHA" "$CORE:$CORE_SHA" "$SMH:$SMH_SHA"; do [ "$(sha256sum "${f%%:*}" | cut -d ' ' -f1)" = "${f##*:}" ]; done
PROPS='vendor.debug.cameng.force_sensormode vendor.debug.vhdr.strategy.config.force vendor.debug.vhdr.strategy.force vendor.debug.camera.start.sensorScenario vendor.debug.camera.start.forceSensorMode'
for prop in $PROPS; do printf '%s|%s\n' "$prop" "$(getprop "$prop")"; done > "$BASE/previous.properties"
MOUNTS=''
cleanup() {
 rc=$?
 trap - EXIT
 set +e
 for m in $MOUNTS; do umount -l "$m"; done
 while IFS='|' read -r prop value; do setprop "$prop" "$value"; done < "$BASE/previous.properties"
 setprop ctl.restart camerahalserver; setprop ctl.restart cameraserver; sleep 9
 while IFS='|' read -r prop value; do [ "$(getprop "$prop")" = "$value" ] || rc=74; done < "$BASE/previous.properties"
 for f in "$META:$META_SHA" "$CORE:$CORE_SHA" "$SMH:$SMH_SHA"; do [ "$(sha256sum "${f%%:*}" | cut -d ' ' -f1)" = "${f##*:}" ] || rc=74; done
 grep -q -e metastore -e hal_core_utils -e sensor_mode_helper /proc/mounts && rc=74
 [ "$(getenforce)" = Enforcing ] || rc=74
 echo "FINAL_STATUS=$rc"; echo "$rc" > "$BASE/status"; exit "$rc"
}
trap cleanup EXIT
trap 'exit 124' HUP INT TERM
bind() { chmod 644 "$1"; chcon u:object_r:vendor_file:s0 "$1"; mount -o bind "$1" "$2"; MOUNTS="$MOUNTS $2"; }
bind /data/local/tmp/rawlens-dsg-core.so "$CORE"
bind /data/local/tmp/rawlens-dsg-video-metastore.so "$META"
[ "$MODE" = 13 ] || bind /data/local/tmp/rawlens-hs-smh${SMH_V-2}.so "$SMH"
setprop vendor.debug.cameng.force_sensormode "$MODE"
setprop vendor.debug.vhdr.strategy.config.force 2
setprop vendor.debug.vhdr.strategy.force 64
setprop vendor.debug.camera.start.sensorScenario ''
setprop vendor.debug.camera.start.forceSensorMode ''
setprop ctl.restart camerahalserver; setprop ctl.restart cameraserver; sleep 9
pid=$(getprop init.svc_debug_pid.camerahalserver)
logcat -b all --pid="$pid" -v threadtime > "$BASE/hal.log" &
logger=$!
set +e
CLASSPATH=/data/local/tmp/rawlens-isz-ab-probe.jar timeout -s KILL 40 app_process /system/bin RootRawProbe capture=true auto=true fps=30 frames="$FRAMES" repeat=true template=3 width=4080 height=2304 hdr=3 sessionHdr=3 force="$MODE" configScenario=12 scenario=12 ${DCG_EXTRA:-} output="$BASE/frame.raw16" > "$BASE/result.log" 2>&1
echo "PROBE_RC=$?"
kill "$logger" 2>/dev/null
grep -E 'IMAGE|CADENCE|RESULT|DRIVER|Exception' "$BASE/result.log"
grep -E ' (E|F) (SensorModeHelper|libc) ' "$BASE/hal.log" | head -3
exit 0

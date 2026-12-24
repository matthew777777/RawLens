#!/system/bin/sh
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
# 120/240 fps RAW probe: sensor mode 14 (120) or 3 (240), 1920x1080 RAW via the HS metastore wrapper.
# Usage: test-hs.sh <14|3> [frames] [buffers]. Restores props + mounts on exit; no reboot.
set -eu
[ "$(id -u)" = 0 ]
[ "$(getenforce)" = Enforcing ]
test ! -e /data/adb/rawlens-lapis/lease
MODE=$1; FRAMES=${2:-600}; BUFFERS=${3:-8}
case "$MODE" in 14) FPS=120;; 3) FPS=240;; *) exit 2;; esac
BASE=/data/local/tmp/rawlens-hs-m$MODE-n$FRAMES-b$BUFFERS${HS_TAG:-}
mkdir -p "$BASE"; chmod 700 "$BASE"
META=/vendor/lib64/mt6878/libmtkcam_metastore.so
META_SHA=95eded2eef1767fdb07f74d31a4ef1a9b40668e6d5984d30444e0165a489a7dc
[ "$(sha256sum "$META" | cut -d ' ' -f1)" = "$META_SHA" ]
PROPS='vendor.debug.cameng.force_sensormode vendor.debug.vhdr.strategy.config.force vendor.debug.vhdr.strategy.force vendor.debug.camera.start.sensorScenario vendor.debug.camera.start.forceSensorMode'
for prop in $PROPS; do printf '%s|%s\n' "$prop" "$(getprop "$prop")"; done > "$BASE/previous.properties"
META_MOUNT=0; SMH_MOUNT=0
SMH=/vendor/lib64/mt6878/libcam.sensor_mode_helper.so
SMH_SHA=ec0224cf5054e8ed100d024cbbb6150cd64944a0e26b9377586f0e5971e639a1
[ "$(sha256sum "$SMH" | cut -d ' ' -f1)" = "$SMH_SHA" ]
cleanup() {
 rc=$?
 trap - EXIT
 set +e
 [ "$META_MOUNT" = 1 ] && umount -l "$META"
 [ "$SMH_MOUNT" = 1 ] && umount -l "$SMH"
 while IFS='|' read -r prop value; do setprop "$prop" "$value"; done < "$BASE/previous.properties"
 setprop ctl.restart camerahalserver; setprop ctl.restart cameraserver; sleep 9
 while IFS='|' read -r prop value; do [ "$(getprop "$prop")" = "$value" ] || rc=74; done < "$BASE/previous.properties"
 [ "$(sha256sum "$META" | cut -d ' ' -f1)" = "$META_SHA" ] || rc=74
 grep -q " $META " /proc/mounts && rc=74
 grep -q "sensor_mode_helper.so " /proc/mounts && rc=74
 [ "$(sha256sum "$SMH" | cut -d ' ' -f1)" = "$SMH_SHA" ] || rc=74
 [ "$(getenforce)" = Enforcing ] || rc=74
 echo "FINAL_STATUS=$rc"; echo "$rc" > "$BASE/status"; exit "$rc"
}
trap cleanup EXIT
trap 'exit 124' HUP INT TERM
P=/data/local/tmp/rawlens-hs-metastore.so
chmod 644 "$P"; chcon u:object_r:vendor_file:s0 "$P"
mount -o bind "$P" "$META"; META_MOUNT=1
# Sensor-mode helper: skip only the kBinMode classification (modes 14/3 are binned but not flagged).
H=/data/local/tmp/rawlens-hs-smh.so
chmod 644 "$H"; chcon u:object_r:vendor_file:s0 "$H"
mount -o bind "$H" "$SMH"; SMH_MOUNT=1
setprop vendor.debug.cameng.force_sensormode "$MODE"
setprop vendor.debug.vhdr.strategy.config.force ''
setprop vendor.debug.vhdr.strategy.force ''
setprop vendor.debug.camera.start.sensorScenario ''
setprop vendor.debug.camera.start.forceSensorMode ''
setprop ctl.restart camerahalserver; setprop ctl.restart cameraserver; sleep 9
pid=$(getprop init.svc_debug_pid.camerahalserver)
logcat -b all --pid="$pid" -v threadtime > "$BASE/hal.log" &
logger=$!
set +e
CLASSPATH=/data/local/tmp/rawlens-raw60-probe.jar timeout -s KILL 40 app_process /system/bin RootRawProbe capture=true auto=true fps="$FPS" frames="$FRAMES" buffers="$BUFFERS" repeat=true template=3 width=1920 height=1080 force="$MODE" hdr=0 sessionHdr=0 nr=0 edge=0 warmup=60 imageTimeout=30 processRaw=0 ${HS_EXTRA:-} output="$BASE/frame.raw16" > "$BASE/result.log" 2>&1
prc=$?
kill "$logger" 2>/dev/null
grep -v -e tipclose -e ClassNotFound -e '	at ' "$BASE/result.log"
echo "PROBE_RC=$prc"
exit 0

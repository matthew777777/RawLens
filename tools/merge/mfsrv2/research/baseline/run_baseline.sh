#!/usr/bin/env bash
# MFSRv2 M0.2: black-box timing of the current MFSR (MergeMemoryDeviceTest, mfsrbench build).
# Usage: run_baseline.sh OUTDIR [serial]
set -u
OUT=$1; SER=${2:-}; A="adb ${SER:+-s $SER}"
TAKE=/data/local/tmp/merge-mem/IMG_20261112_100411_418_BURST.craw
RUNNER=com.matthew.rawlens.mfsrbench.test/androidx.test.runner.AndroidJUnitRunner
mkdir -p "$OUT"
info() { $A shell 'echo "temp=$(dumpsys battery | grep temperature | tr -d " ") batt=$(dumpsys battery | grep "  level" | tr -d " ")"; for z in /sys/class/thermal/thermal_zone*/; do t=$(cat $z/type); case $t in *gpu*|*soc*|*cpu-little*|*mtktscpu*) echo "$t=$(cat $z/temp)";; esac; done 2>/dev/null | head -6 | tr "\n" " "'; }
busy() { $A shell 'ps -A -o NAME' | grep -E 'lkrcheck|mfsrbench|com.matthew.rawlens$' | grep -v mfsrbench.test; }
run() { # name scale frames runs [extra -e args...]
  local n=$1 s=$2 f=$3 r=$4; shift 4
  while busy >/dev/null; do echo "waiting: other RawLens process on phone"; sleep 20; done
  echo "== $n $(date +%T) $(info)" | tee -a "$OUT/summary.txt"
  $A logcat -c
  # stream to the host: the phone's ring buffer overflows during a merge and drops the first runs
  $A logcat -v time > "$OUT/$n.logcat.txt" 2>/dev/null & local lp=$!
  $A shell am instrument -w -e class com.matthew.rawlens.MergeMemoryDeviceTest#mergeFootprint \
    -e mergeMem mfsr -e mergeTake $TAKE -e mergeFrames $f -e mergeScale $s -e mergeRuns $r \
    -e mergeDump false "$@" $RUNNER > "$OUT/$n.inst.txt" 2>&1
  sleep 2; kill $lp 2>/dev/null; wait $lp 2>/dev/null
  grep -E 'MERGEMEM\[' "$OUT/$n.logcat.txt" | sed 's/.*MERGEMEM/MERGEMEM/' | tee -a "$OUT/summary.txt"
  grep -E 'OK \(|FAIL|Error' "$OUT/$n.inst.txt" | head -3 | tee -a "$OUT/summary.txt"
  sleep 60   # cool down between configurations
}
# async (production) wall time, 3 runs: run 1 = cold pipeline creation
run a1x8  1 8  3
run a2x8  2 8  3
run a1x16 1 16 3
run a2x16 2 16 3
# per-stage profile (sync = true per-pass GPU ms; not the production wall time)
run p1x8  1 8  2 -e mergeProfile true -e mergeSync true
run p2x8  2 8  2 -e mergeProfile true -e mergeSync true
# sustained: 6 back-to-back 2x16 merges (>30 s)
run soak2x16 2 16 6
echo "done $(date +%T) $(info)" | tee -a "$OUT/summary.txt"

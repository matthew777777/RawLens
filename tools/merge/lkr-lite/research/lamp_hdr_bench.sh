#!/bin/zsh
# SPDX-License-Identifier: Apache-2.0
# Lamp / HDR bracket bench: lamp_hdr_bench.sh WORK_DIR NAME "EVS" [synth args]  e.g. "0 0 0 0 0 0 -3 -6" --lamp 0.85 0.15 0.05 6 --no-person
set -e
H=$1; shift
T=${LAMP_TEMPLATE:-$HOME/Downloads/My/Bursts/IMG_20260919_184641_979/IMG_20260919_184641_979_F00.dng}
SYN=${0:A:h}/lkr_synth_burst.py
LITE=${0:A:h}/../build/host/lkrl_full_run
name=$1; evs=$2; shift 2
d=$H/b_$name
rm -rf $d; nice -n 15 /usr/bin/python3 $SYN $T $T $d --frames ${#${(z)evs}} --size 512 --ev ${(z)evs} --seed 3 "$@" > $d.synlog 2>&1
log=$(nice -n 15 $LITE $d $d.dng --s 1 --crop 512 512 --at 1536 1024 --fixed-reference 2>&1)
echo "$log" > $d.runlog
hw=$(echo "$log" | sed -n 's/^HDR white \([0-9.]*\).*/\1/p'); hw=${hw:-1}
echo "$name: $(/usr/bin/python3 ${0:A:h}/lamp_hdr_score.py $d.dng.f32 $d $hw)"

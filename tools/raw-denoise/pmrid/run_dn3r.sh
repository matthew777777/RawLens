#!/bin/zsh
# dn3r: classic rawdn + learned plain-conv correction. Resumable: re-run after a reboot/kill.
D=${0:A:h}; R=~/Downloads/dn3
pgrep -f "train_dn3r.py.*dn3r.pt" >/dev/null && { echo already running; exit 1 }
nice -n 15 env OMP_NUM_THREADS=2 ~/AndroidStudioProjects/mfsr-refs/venv/bin/python -I $D/train_dn3r.py $R/dn3r.pt \
  --train $R/cset_train --eval $R/cset_eval --steps 30000 --resume >>$R/dn3r.log 2>&1 &
caffeinate -i -w $! &

#!/bin/zsh
# dn3 student trained directly (no teacher yet): real burst pairs + synthetic. Resumable: re-run after a reboot/kill.
D=${0:A:h}; R=~/Downloads/dn3
pgrep -f "train_dn3.py.*dn3s.pt" >/dev/null && { echo already running; exit 1 }
nice -n 15 env OMP_NUM_THREADS=2 ~/AndroidStudioProjects/mfsr-refs/venv/bin/python -I $D/train_dn3.py $R/dn3s.pt --arch student \
  --cache $R/cache_v4 --pairs $R/pairs_train.npz --steps 30000 --resume >>$R/dn3s.log 2>&1 &
caffeinate -i -w $! &

#!/bin/zsh
# LK-R v2 headless bench on Firebase Test Lab (Adreno + Hexagon), 2026-12-18. Needs: gcloud auth login, a Firebase project with Test Lab.
#   ./run_firebase.sh <gcp-project-id> [model ids...]     (no model ids = list the Samsung models with their ids and stop)
# Same pack and script as the adb run (~/RawLens-prior/fbpack.zip, device/run.sh); results land in the bucket and in ./results/<model>/.
set -e
P=$1; shift || true
[ -z "$P" ] && { echo "usage: $0 <gcp-project-id> [model ids]"; exit 1; }
gcloud config set project "$P" >/dev/null
if [ $# -eq 0 ]; then gcloud firebase test android models list --filter="brand=samsung AND form=PHYSICAL" --format="table(id,name,supportedVersionIds.list())" | grep -iE "id|S25|S26|SM-S9[34]"; exit 0; fi
H=${0:A:h}; A=$H/app/build/outputs/apk
devs=(); for m in "$@"; do devs+=(--device "model=$m"); done
gcloud firebase test android run --type instrumentation \
  --app $A/debug/app-debug.apk --test $A/androidTest/debug/app-debug-androidTest.apk \
  --test-targets "class org.rawlens.lkrv2bench.V2BenchTest" \
  --other-files "/data/local/tmp/lkrv2fb/pack.zip=$HOME/RawLens-prior/fbpack.zip,/data/local/tmp/lkrv2fb/run.sh=$H/device/run.sh" \
  --directories-to-pull /sdcard/lkrv2fb_out --timeout 30m --no-record-video --no-performance-metrics \
  "${devs[@]}" 2>&1 | tee $H/last_run.txt
B=$(grep -oE "gs://[^ ]+" $H/last_run.txt | head -1 | sed 's#/*$##')
[ -n "$B" ] && mkdir -p $H/results && gsutil -m cp -r "$B" $H/results/ && find $H/results -name results.txt -exec sh -c 'echo "== $1"; cat "$1"' _ {} \;

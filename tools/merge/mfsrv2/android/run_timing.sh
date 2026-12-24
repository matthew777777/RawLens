# SPDX-License-Identifier: Apache-2.0
# Timing runs (python/native/make_fullres.py inputs, no image dumps). Pushed as run.sh; memory guard active.
D=/data/local/tmp/mfsrv2
OUT=/sdcard/mfsrv2-out
rm -rf $D/b $OUT && mkdir -p $D/b $OUT && cd $D/b && tar -xf $D/bundle.tar && chmod +x mfsrv2_nodes || { echo "unpack failed"; exit 1; }
rm -f $D/bundle.tar
echo "$(getprop ro.product.model) $(getprop ro.soc.model) Android $(getprop ro.build.version.release)" | tee $OUT/device.txt
grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a $OUT/device.txt
for k in $(cat order.txt); do
    mkdir -p o
    { echo "== $k"; ./mfsrv2_nodes --fixture in/$k --out o --backend vk --spv spv --native --no-dump 2>&1; echo "exit $?"; } | tee -a $OUT/timing.txt
    sleep 15
done
echo done | tee -a $OUT/timing.txt

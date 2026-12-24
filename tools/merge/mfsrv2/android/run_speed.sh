# SPDX-License-Identifier: Apache-2.0
# Speed work on a test phone (pushed as run.sh): images of the frozen and the fast build for python/native/speed_check.py --pulled,
# then full-frame timings. Memory guard active in both builds.
D=/data/local/tmp/mfsrv2
OUT=/sdcard/mfsrv2-out
rm -rf $D/b $OUT && mkdir -p $D/b $OUT && cd $D/b && tar -xf $D/bundle.tar && chmod +x frozen/mfsrv2_nodes fast/mfsrv2_nodes || { echo "unpack failed"; exit 1; }
rm -f $D/bundle.tar
mkdir -p o cache
echo "$(getprop ro.product.model) $(getprop ro.soc.model) Android $(getprop ro.build.version.release)" | tee $OUT/device.txt
grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a $OUT/device.txt
for k in $(cat image.txt); do
    for w in frozen fast; do
        x=""; [ $w = fast ] && x="--fast --no-dump --rgb-only --strip 128"
        rm -rf o/*; mkdir -p $OUT/$k/$w
        ./$w/mfsrv2_nodes --fixture in/$k --out o --backend vk --spv $w/spv --native $x > $OUT/$k/$w/log.txt 2>&1
        echo "$k $w exit $?" | tee -a $OUT/summary.txt
        cp o/rgb.npy $OUT/$k/$w/
    done
done
t() { echo "== $*" | tee -a $OUT/timing.txt; k=$1; w=$2; shift 2; ./$w/mfsrv2_nodes --fixture in/$k --out o --backend vk --spv $w/spv --native --no-dump "$@" 2>&1 | grep -v "^device=" | tee -a $OUT/timing.txt; sleep 10; }
for k in $(cat time.txt); do for i in 1 2; do t $k fast --fast --strip 128 --cache cache; done; done
# the viewfinder stand-in during a merge: default (low priority), no measures at all, short submissions only, high-priority viewfinder
for i in 1 2; do
    t night_full_s2 fast --fast --strip 128 --cache cache --vf 0
    t night_full_s2 fast --fast --strip 128 --cache cache --vf 0 --priority 0 --nice 0
    t night_full_s2 fast --fast --strip 128 --cache cache --vf 0 --priority 0 --slice 4
    t night_full_s2 fast --fast --strip 128 --cache cache --vf 1 --priority 0
done
echo done | tee -a $OUT/summary.txt

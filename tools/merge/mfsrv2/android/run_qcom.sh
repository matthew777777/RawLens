# SPDX-License-Identifier: Apache-2.0
# VK_QCOM_image_processing block matching on a test phone (pushed as run.sh): plain matcher vs texture-unit matcher (combined /
# separate descriptors, coarse levels / all levels), 1x and 2x, warm shader cache. Images for parity, logs for timing.
D=/data/local/tmp/mfsrv2
OUT=/sdcard/mfsrv2-out
rm -rf $D/b $OUT && mkdir -p $D/b $OUT && cd $D/b && tar -xf $D/bundle.tar && chmod +x mfsrv2_nodes || { echo "unpack failed"; exit 1; }
rm -f $D/bundle.tar
mkdir -p o cache
echo "$(getprop ro.product.model) $(getprop ro.soc.model) Android $(getprop ro.build.version.release)" | tee $OUT/device.txt
grep -E "MemTotal|MemAvailable" /proc/meminfo | tee -a $OUT/device.txt
run() {   # fixture label env...
    k=$1; v=$2; shift 2
    mkdir -p $OUT/$k/$v
    for i in 1 2; do
        rm -rf o/*
        env "$@" ./mfsrv2_nodes --fixture in/$k --out o --backend vk --spv spv --native --fast --no-dump --rgb-only --cache cache > $OUT/$k/$v/log$i.txt 2>&1
        echo "$k $v run $i exit $?" | tee -a $OUT/summary.txt
        sleep 5
    done
    cp o/rgb.npy $OUT/$k/$v/ 2>/dev/null
    grep -E "qcom|align ms|total ms" $OUT/$k/$v/log2.txt | cut -c1-400 | tee -a $OUT/summary.txt
}
for k in car8 car8s2; do
    run $k plain MFSRV2_NO_QCOM=1
    run $k qcom X=1
    run $k qcomfine MFSRV2_QCOM_FINE=1
    run $k plain2 MFSRV2_NO_QCOM=1
    run $k qcom2 X=1
done
echo done | tee -a $OUT/summary.txt

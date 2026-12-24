# SPDX-License-Identifier: Apache-2.0
# On the phone, as the shell user: unpack bundle.tar (python/native/ftl_bundle.py) and run every fixture.
D=/data/local/tmp/mfsrv2
OUT=/sdcard/mfsrv2-out
rm -rf $D/b $OUT && mkdir -p $D/b $OUT && cd $D/b && tar -xf $D/bundle.tar && chmod +x mfsrv2_nodes || { echo "unpack failed"; exit 1; }
echo "$(getprop ro.product.model) $(getprop ro.soc.model) Android $(getprop ro.build.version.release)" > $OUT/device.txt
cat $OUT/device.txt
for fx in fx/*; do
    k=${fx#fx/}
    for b in vk alignvk native; do
        o=$OUT/$k/$b
        mkdir -p $o
        if [ $b = native ]; then ./mfsrv2_nodes --fixture $fx --out $o --backend vk --spv spv --native > $o/log.txt 2>&1
        else ./mfsrv2_nodes --fixture $fx --out $o --backend $b --spv spv > $o/log.txt 2>&1; fi
        echo "$k $b exit $?" | tee -a $OUT/summary.txt
    done
done
echo done | tee -a $OUT/summary.txt

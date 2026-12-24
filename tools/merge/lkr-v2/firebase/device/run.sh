#!/system/bin/sh
# LK-R v2 headless bench (Firebase Test Lab or adb), run as the shell user by V2BenchTest. Pack = pack.zip unzipped here.
# Writes $O/results.txt (+ logs, parity crop). Cases: NPU (default accelerator ladder), LiteRT GPU forced, short submissions.
D=/data/local/tmp/lkrv2fb; O=/sdcard/lkrv2fb_out
mkdir -p $O; cd $D || exit 1
if [ -f pack.zip ]; then unzip -oq pack.zip && rm -f pack.zip; fi
chmod 755 full_v2
SOC=$(getprop ro.soc.manufacturer); R=$O/results.txt
echo "device $(getprop ro.product.manufacturer) $(getprop ro.product.model) soc $SOC $(getprop ro.soc.model) sdk $(getprop ro.build.version.sdk)" > $R
V=$D/vend; rm -rf $V; mkdir -p $V
case "$SOC" in
  QTI|Qualcomm) ln -s $D/lib/libLiteRtDispatch_Qualcomm.so $D/lib/libLiteRtCompilerPlugin_Qualcomm.so $V/; for f in $D/qnn/*.so; do ln -s $f $V/; done
                export ADSP_LIBRARY_PATH="$V;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp";;
  Mediatek|MediaTek) ln -s $D/lib/libLiteRtDispatch_MediaTek.so $D/lib/libLiteRtCompilerPlugin_MediaTek.so $V/;;
esac
export LD_LIBRARY_PATH=$D/lib:$V LKRV2_NPU_DIR=$V LKRV2_NPU=$D/m/final2_f32.tflite LKRV2_MODEL=$D/m/final2 LKRL_PCACHE=$D/pc.bin
memav() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
run() {   # tag, crop args, env...
  tag=$1; crop=$2; shift 2
  env "$@" ./full_v2 $D/car $D/o.dng --frames 8 --s 2 $crop --hdr 0 > $O/$tag.log 2>&1 &
  pid=$!; hwm=0; low=$(memav)
  while kill -0 $pid 2>/dev/null; do
    h=$(awk '/VmHWM/{print int($2/1024)}' /proc/$pid/status 2>/dev/null); [ -n "$h" ] && [ "$h" -gt "$hwm" ] && hwm=$h
    a=$(memav); [ "$a" -lt "$low" ] && low=$a; sleep 0.2
  done
  wait $pid; rc=$?
  t=$(grep -oE "TOTAL.merge. [0-9]+" $O/$tag.log | grep -oE "[0-9]+$"); acc=$(grep -oE "prior on LiteRT [a-z]+" $O/$tag.log | head -1)
  echo "$tag rc $rc merge_ms ${t:-none} peak_rss_mb $hwm min_memavail_mb $low ${acc:-prior not on LiteRT}" >> $R
}
echo "memavail_start_mb $(memav)" >> $R
run warmup "--crop 2040 1530"
for i in 1 2 3; do run npu$i "--crop 2040 1530"; run gpu$i "--crop 2040 1530" LKRV2_ACC=gpu; run split$i "--crop 2040 1530" LKRV2_SPLIT=1; done
run parity "--crop 1024 1024 --at 1528 1018" && cp $D/o.dng.f32 $O/parity_1024.f32
rm -f $D/o.dng $D/o.dng.f32
echo DONE >> $R
cat $R

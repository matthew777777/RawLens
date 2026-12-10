// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import android.os.Debug
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Measured merge footprint (MFSR sharp merge / HDR+) on a real burst take,
 * for the low-memory redesign: peak RSS, PSS and graphics above the
 * pre-merge baseline, sampled every 50 ms, plus a SHA-256 and a dump of the
 * merged output for host-side parity.
 *
 * Opt-in: `-e mergeMem mfsr|hdrplus -e mergeTake /data/local/tmp/merge-mem/X_BURST.craw`
 * (`-e mergeFrames N` limits the pool, `-e mergeDump false` skips the dump).
 */
@RunWith(AndroidJUnit4::class)
class MergeMemoryDeviceTest {
    private data class Peak(var rssKb: Long = 0, var pssKb: Long = 0, var gfxKb: Long = 0, var nativeKb: Long = 0)

    private fun rssKb(): Long = File("/proc/self/status").readLines()
        .firstOrNull { it.startsWith("VmRSS:") }?.split(Regex("\\s+"))?.get(1)?.toLong() ?: -1

    private fun sample(peak: Peak, full: Boolean) {
        peak.rssKb = maxOf(peak.rssKb, rssKb())
        peak.nativeKb = maxOf(peak.nativeKb, Debug.getNativeHeapAllocatedSize() / 1024)
        if (full) {
            val info = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
            peak.pssKb = maxOf(peak.pssKb, info.totalPss.toLong())
            val gfx = info.getMemoryStat("summary.graphics")?.toLongOrNull() ?: 0
            peak.gfxKb = maxOf(peak.gfxKb, gfx)
        }
    }

    private fun <T> measured(label: String, block: () -> T): T {
        System.gc(); Thread.sleep(300)
        val base = Peak().also { sample(it, true) }
        val peak = base.copy()
        val running = java.util.concurrent.atomic.AtomicBoolean(true)
        var tick = 0
        val sampler = Thread {
            while (running.get()) {
                // Debug.getMemoryInfo is ~30-80 ms; RSS every tick, full every 4th.
                sample(peak, tick++ % 4 == 0)
                Thread.sleep(50)
            }
        }.apply { start() }
        val t0 = System.nanoTime()
        try {
            return block()
        } finally {
            running.set(false)
            sampler.join()
            sample(peak, true)
            val ms = (System.nanoTime() - t0) / 1_000_000
            Log.i(TAG, "MERGEMEM[$label] wall=${ms}ms " +
                "rss ${base.rssKb / 1024}->${peak.rssKb / 1024}MB (+${(peak.rssKb - base.rssKb) / 1024}) " +
                "pss ${base.pssKb / 1024}->${peak.pssKb / 1024}MB (+${(peak.pssKb - base.pssKb) / 1024}) " +
                "gfx ${base.gfxKb / 1024}->${peak.gfxKb / 1024}MB (+${(peak.gfxKb - base.gfxKb) / 1024}) " +
                "native ${base.nativeKb / 1024}->${peak.nativeKb / 1024}MB (+${(peak.nativeKb - base.nativeKb) / 1024})")
        }
    }

    private fun digest(bytes: ByteBuffer): String {
        val md = MessageDigest.getInstance("SHA-256")
        val dup = bytes.duplicate().apply { rewind() }
        val chunk = ByteArray(1 shl 20)
        while (dup.hasRemaining()) {
            val n = minOf(chunk.size, dup.remaining())
            dup.get(chunk, 0, n); md.update(chunk, 0, n)
        }
        return md.digest().joinToString("") { "%02x".format(it) }.take(16)
    }

    private fun dump(name: String, bytes: ByteBuffer, header: IntArray) {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val out = File(ctx.getExternalFilesDir(null), name)
        out.outputStream().channel.use { ch ->
            val h = ByteBuffer.allocate(4 * header.size).order(ByteOrder.LITTLE_ENDIAN)
            header.forEach { h.putInt(it) }; h.flip(); ch.write(h)
            ch.write(bytes.duplicate().apply { rewind() })
        }
        Log.i(TAG, "dumped ${out.absolutePath}")
    }

    @Test fun mergeFootprint() {
        val args = InstrumentationRegistry.getArguments()
        val mode = args.getString("mergeMem")
        assumeTrue("pass -e mergeMem mfsr|hdrplus", mode == "mfsr" || mode == "hdrplus")
        val take = File(args.getString("mergeTake") ?: "")
        assumeTrue("pass -e mergeTake <readable _BURST.craw>", take.canRead())
        val maxFrames = args.getString("mergeFrames")?.toIntOrNull() ?: 16
        val doDump = args.getString("mergeDump") != "false"
        val context = InstrumentationRegistry.getInstrumentation().targetContext

        // `-e mergeMobile false` runs the staged MFSR path.
        System.setProperty("srpipeline.mobile", args.getString("mergeMobile") ?: "true")
        // `-e mergeProfile true` prints MobileMerge's per-stage clock; `-e mergeScale 2` = 2x MFSR;
        // `-e mergeRuns N` repeats the merge (first run includes pipeline creation).
        if (args.getString("mergeProfile") == "true") System.setProperty("srpipeline.profile", "true")
        // `-e srpProps a=1,b=2` sets srpipeline.a / srpipeline.b system properties (A/B switches without a rebuild).
        args.getString("srpProps")?.split(',')?.filter { '=' in it }?.forEach { kv ->
            System.setProperty("srpipeline." + kv.substringBefore('='), kv.substringAfter('='))
        }
        if (args.getString("mergeSync") == "true") System.setProperty("srpipeline.sync", "true")
        args.getString("mergeAlignNet")?.let { System.setProperty("srpipeline.alignnet", it) }
        val mfsrSettings = MfsrSettings(mfsrFullRes = args.getString("mergeScale") == "2",
            kernelNet = args.getString("mergeKernelNet") != "false")
        // `-e mergeHalide true`: Halide CPU aligner (opt-in; the GPU aligner is the default).
        System.setProperty("srpipeline.halide", if (args.getString("mergeHalide") == "true") "1" else "0")
        val runs = args.getString("mergeRuns")?.toIntOrNull() ?: 1

        val handle = CrawReader.open(take.absolutePath)
        val nativeBufs = ArrayList<ByteBuffer>()
        try {
            val timestamps = checkNotNull(CrawReader.frameTimestamps(handle)).take(maxFrames)
            val containerJson = checkNotNull(CrawReader.containerMetadata(handle))
            val frames = timestamps.mapIndexed { i, ts ->
                val json = org.json.JSONObject(checkNotNull(CrawReader.frameMetadata(handle, ts)))
                val w = json.getInt("width"); val h = json.getInt("height")
                val buf = HdrPlusVulkan.allocBuffer(w.toLong() * h * 2).order(ByteOrder.nativeOrder())
                nativeBufs += buf
                val off = buf.position()
                val written = CrawReader.decodeFrame(handle, ts, buf, off, buf.remaining())
                check(written >= 0) { "decode failed $written" }
                BurstMergeRunner.prepareDecodedPixels(buf, off, written, w.toLong() * h * 2)
                val metadata = OfflineBurstMetadata.synthesize(containerJson, json.toString(), i)
                OfflineBurstFrame(buf, w, h, w * 2, ts, metadata.exposureTimeNanos ?: 0L,
                    metadata.sensitivityIso ?: 0, metadata, OfflineBurstMetadata.normalizationFor(metadata))
            }
            Log.i(TAG, "take ${take.name}: ${frames.size} frames ${frames[0].width}x${frames[0].height}")
            when (mode) {
                "mfsr" -> {
                    val ordered = checkNotNull(MfsrMerge.prepareDecoded(frames))
                    for (run in 1 until runs) measured("mfsr warm$run ${frames[0].width}x${frames[0].height} N=${ordered.size} 2x=${mfsrSettings.mfsrFullRes}") {
                        MfsrMerge.mergeDecoded(context, ordered, mfsrSettings)
                    }?.release()
                    val merged = measured("mfsr ${frames[0].width}x${frames[0].height} N=${ordered.size} 2x=${mfsrSettings.mfsrFullRes}") {
                        MfsrMerge.mergeDecoded(context, ordered, mfsrSettings)
                    }
                    checkNotNull(merged) { "MFSR merge returned null" }
                    try {
                        Log.i(TAG, "MERGEMEM[mfsr] sha=${digest(merged.rgb)} ${merged.width}x${merged.height}")
                        if (doDump) dump("mergemem-mfsr.f32", merged.rgb, intArrayOf(merged.width, merged.height, 3))
                    } finally { merged.release() }
                }
                "hdrplus" -> {
                    val processor = HdrPlusMerge(context)
                    val inputs = frames.map { frame ->
                        HdrPlusMerge.FrameInput(
                            image = null,
                            layout = RawPlaneLayout(frame.width, frame.height, frame.rowStride, 2, 0, 0),
                            crop = RawCrop(0, 0, frame.width, frame.height),
                            normalization = frame.normalization,
                            timestampNanos = frame.timestampNanos,
                            gyroRadiansPerSecond = Float.NaN,
                            sensitivityIso = frame.sensitivityIso,
                            pixels = frame.pixels
                        )
                    }
                    val ref = inputs.size / 2
                    val merged = measured("hdrplus ${frames[0].width}x${frames[0].height} N=${inputs.size}") {
                        processor.merge(inputs, ref, HdrPlusSettings(),
                            noiseSource = RawNoiseModel.Source.of(frames[ref].metadata))
                    }
                    checkNotNull(merged) { "HDR+ merge returned null" }
                    val bb = ByteBuffer.allocateDirect(merged.values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
                    bb.asFloatBuffer().put(merged.values)
                    Log.i(TAG, "MERGEMEM[hdrplus] sha=${digest(bb)} ${merged.width}x${merged.height} " +
                        "decision=${processor.lastDecision?.logLine(inputs.size)}")
                    if (doDump) dump("mergemem-hdrplus.f32", bb, intArrayOf(merged.width, merged.height, 1))
                }
            }
        } finally {
            nativeBufs.forEach { runCatching { HdrPlusVulkan.freeBuffer(it) } }
            runCatching { CrawReader.closeReader(handle) }
        }
    }

    /**
     * Several MFSR runs in one instrumentation (one Test Lab device run): `-e mergeVariants "base;halfAcc=0;lowMem=0"`,
     * each variant a comma list of srpipeline.* properties set for that run only. Logs per variant how much of the
     * output is finite and non-zero, by thirds of the height (Adreno 2x black, 2026-12-09).
     * The take is copied through the shell when the app cannot read it (Test Lab --other-files).
     */
    @Test fun mfsrVariants() {
        val args = InstrumentationRegistry.getArguments()
        val variants = args.getString("mergeVariants")
        assumeTrue("pass -e mergeVariants", !variants.isNullOrEmpty())
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        var take = File(args.getString("mergeTake") ?: "")
        if (!take.canRead()) {
            val copy = File(context.cacheDir, take.name)
            instrumentation.uiAutomation.executeShellCommand("cat ${take.absolutePath}").use { pfd ->
                android.os.ParcelFileDescriptor.AutoCloseInputStream(pfd).use { input -> copy.outputStream().use { input.copyTo(it) } }
            }
            Log.i(TAG, "VARIANT copied ${take.absolutePath} -> ${copy.absolutePath} (${copy.length()} B)")
            take = copy
        }
        check(take.canRead() && take.length() > 0) { "take unreadable: $take" }
        val maxFrames = args.getString("mergeFrames")?.toIntOrNull() ?: 8
        val scale2 = args.getString("mergeScale") != "1"
        System.setProperty("srpipeline.mobile", "true")
        System.setProperty("srpipeline.halide", "0")
        val handle = CrawReader.open(take.absolutePath)
        val nativeBufs = ArrayList<ByteBuffer>()
        try {
            val timestamps = checkNotNull(CrawReader.frameTimestamps(handle)).take(maxFrames)
            val containerJson = checkNotNull(CrawReader.containerMetadata(handle))
            val frames = timestamps.mapIndexed { i, ts ->
                val json = org.json.JSONObject(checkNotNull(CrawReader.frameMetadata(handle, ts)))
                val w = json.getInt("width"); val h = json.getInt("height")
                val buf = HdrPlusVulkan.allocBuffer(w.toLong() * h * 2).order(ByteOrder.nativeOrder())
                nativeBufs += buf
                val off = buf.position()
                val written = CrawReader.decodeFrame(handle, ts, buf, off, buf.remaining())
                check(written >= 0) { "decode failed $written" }
                BurstMergeRunner.prepareDecodedPixels(buf, off, written, w.toLong() * h * 2)
                val metadata = OfflineBurstMetadata.synthesize(containerJson, json.toString(), i)
                OfflineBurstFrame(buf, w, h, w * 2, ts, metadata.exposureTimeNanos ?: 0L,
                    metadata.sensitivityIso ?: 0, metadata, OfflineBurstMetadata.normalizationFor(metadata))
            }
            val ordered = checkNotNull(MfsrMerge.prepareDecoded(frames))
            Log.i(TAG, "VARIANT gpu=${android.os.Build.HARDWARE} ${android.os.Build.MODEL} frames=${ordered.size} 2x=$scale2")
            // Test Lab accepts only [A-Za-z0-9_-] in values: "base__lowMem-0__halfAcc-0_fb-0" = variants split by "__",
            // properties by '_', name-value by '-'. Locally "base;lowMem=0,halfAcc=0" also works.
            val testLab = "__" in variants!!
            for (variant in variants.split(if (testLab) "__" else ";").map { it.trim() }.filter { it.isNotEmpty() }) {
                val props = (if (testLab) variant.split('_').map { it.replaceFirst('-', '=') } else variant.split(','))
                    .filter { '=' in it }.map { "srpipeline." + it.substringBefore('=') to it.substringAfter('=') }
                // Pseudo-properties: kn=0 = Wronski kernels instead of KernelNet, x=1 / x=2 = scale for this variant.
                val kn = props.firstOrNull { it.first == "srpipeline.kn" }?.second != "0"
                val x2 = props.firstOrNull { it.first == "srpipeline.x" }?.second?.let { it == "2" } ?: scale2
                // noncoherent=1: native SRP_HOST_NONCOHERENT (old output memory type) for this variant.
                val nonCoherent = props.firstOrNull { it.first == "srpipeline.noncoherent" }?.second == "1"
                if (nonCoherent) android.system.Os.setenv("SRP_HOST_NONCOHERENT", "1", true)
                else android.system.Os.unsetenv("SRP_HOST_NONCOHERENT")
                props.forEach { (k, v) -> System.setProperty(k, v) }
                try {
                    val t0 = System.nanoTime()
                    val merged = runCatching { MfsrMerge.mergeDecoded(context, ordered, MfsrSettings(mfsrFullRes = x2, kernelNet = kn)) }
                        .onFailure { Log.e(TAG, "VARIANT[$variant] failed", it) }.getOrNull()
                    val ms = (System.nanoTime() - t0) / 1_000_000
                    if (merged == null) { Log.i(TAG, "VARIANT[$variant] null in ${ms}ms"); continue }
                    try {
                        val f = merged.rgb.duplicate().order(ByteOrder.nativeOrder()).apply { rewind() }.asFloatBuffer()
                        val w = merged.width; val h = merged.height
                        val parts = (0 until 3).map { third ->
                            var finite = 0L; var nonZero = 0L; var sum = 0.0; var n = 0L
                            for (y in h * third / 3 until h * (third + 1) / 3 step 7) for (x in 0 until w step 7) for (c in 0..2) {
                                val v = f.get(3 * (y * w + x) + c); n++
                                if (v.isFinite()) { finite++; sum += v; if (v != 0f) nonZero++ }
                            }
                            "finite=%.3f nonzero=%.3f mean=%.5f".format(finite.toDouble() / n, nonZero.toDouble() / n, sum / maxOf(1L, finite))
                        }
                        Log.i(TAG, "VARIANT[$variant] ${w}x$h ${ms}ms sha=${digest(merged.rgb)} top[${parts[0]}] mid[${parts[1]}] bottom[${parts[2]}]")
                    } finally { merged.release() }
                } finally { props.forEach { (k, _) -> System.clearProperty(k) } }
            }
        } finally {
            nativeBufs.forEach { runCatching { HdrPlusVulkan.freeBuffer(it) } }
            runCatching { CrawReader.closeReader(handle) }
        }
    }

    private companion object { const val TAG = "MergeMemDevice" }
}

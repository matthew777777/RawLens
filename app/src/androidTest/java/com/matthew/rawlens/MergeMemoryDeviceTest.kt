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
 * Measured merge footprint (MFSR v2 sharp merge / HDR+) on a real burst take,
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

        // `-e mergeScale 2` = 2x MFSR v2; `-e mergeRuns N` repeats the merge (the first run creates the pipelines).
        val mfsrSettings = MfsrSettings(mfsrFullRes = args.getString("mergeScale") == "2")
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
                    // `-e mergeLab GUARD=0,K_DETAIL=1.5`: lab values, reset afterwards.
                    val lab = Mfsrv2Tuning.prefs(context)
                    Mfsrv2Tuning.resetAll(lab)
                    args.getString("mergeLab")?.split(',')?.forEach { kv ->
                        Mfsrv2Tuning.set(lab, Mfsrv2Tuning.Entry.valueOf(kv.substringBefore('=')), kv.substringAfter('=').toFloat())
                    }
                    // `-e mergeV2 AUTO,RGB,CFA_RAW`: one merge per output, without the LK-R fallback.
                    for (o in (args.getString("mergeV2") ?: "AUTO").split(',').map(Mfsrv2Output::valueOf)) repeat(runs) { run ->
                        val m = measured("mfsrv2 $o ${frames[0].width}x${frames[0].height} N=${ordered.size} 2x=${mfsrSettings.mfsrFullRes} run=$run") {
                            Mfsrv2Merge.mergeDecoded(context, ordered, mfsrSettings.copy(mfsrv2Output = o), allowCfa = true)
                        }
                        checkNotNull(m) { "MFSRv2 $o returned null" }
                        try {
                            val cfa = m.cfa
                            val bytes = if (cfa == null) m.rgb else ByteBuffer.allocateDirect(cfa.values.size * 4)
                                .order(ByteOrder.LITTLE_ENDIAN).also { it.asFloatBuffer().put(cfa.values) }
                            Log.i(TAG, "MERGEMEM[mfsrv2 $o] sha=${digest(bytes)} ${m.width}x${m.height} frames=${m.keptCount}")
                            if (doDump) dump("mergemem-mfsrv2-$o.f32", bytes, intArrayOf(m.width, m.height, if (cfa == null) 3 else 1))
                        } finally { m.release() }
                    }
                    Mfsrv2Tuning.resetAll(lab)
                    // `-e mergeFallback true`: what a burst MFSR v2 cannot merge gets (LK-R v2).
                    if (args.getString("mergeFallback") == "true") {
                        Mfsrv2Merge.refuseForTest = true
                        val m = try { checkNotNull(measured("fallback") { MfsrMerge.mergeDecoded(context, ordered, mfsrSettings) }) }
                            finally { Mfsrv2Merge.refuseForTest = false }
                        try { check(m.lkrFallback); Log.i(TAG, "MERGEMEM[fallback] ${m.width}x${m.height}") } finally { m.release() }
                    }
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

    private companion object { const val TAG = "MergeMemDevice" }
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.rawlens.srpipeline.SrpBridge
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** What an MFSRv2 merge gives (Settings -> Merge). */
enum class Mfsrv2Output(val label: String, internal val code: Int) {
    /** Linear RGB; a small network swaps in the safe merge wherever the detailed one shows a checker or zipper. */
    AUTO("Auto", 0),
    /** Linear RGB, the detailed merge everywhere. */
    RGB("RGB", 1),
    /** The burst averaged per Bayer site: a normal, cleaner 1x Bayer RAW, demosaiced afterwards. */
    CFA_RAW("CFA RAW", 2)
}

/** tools/merge/mfsrv2 (libmfsrv2.so). */
internal object Mfsrv2Bridge {
    val available: Boolean by lazy {
        try {
            SrpBridge.loadLibrary()             // frees the results
            System.loadLibrary("mfsrv2"); true
        } catch (e: UnsatisfiedLinkError) {
            Log.w("RawLensCamera", "libmfsrv2.so unavailable: ${e.message}"); false
        }
    }

    /** Float32 RGB (scale x size) or, for [output] 2, one float per Bayer site; free with SrpBridge.nativeFreeDirect. Null: [nativeLastError]. */
    @JvmStatic external fun nativeMerge(
        frames: Array<ByteBuffer>, width: Int, height: Int, stridePx: Int, flipX: Int, flipY: Int,
        black: FloatArray, white: Float, scale: Int, output: Int, workDir: String, weights: String, cacheDir: String,
        /** [Mfsrv2Tuning.switches]. */
        lab: Array<String>
    ): ByteBuffer?
    /** Merges a small made-up burst so that the shaders of these settings are compiled and cached. */
    @JvmStatic external fun nativePrewarm(scale: Int, output: Int, workDir: String, weights: String, cacheDir: String, lab: Array<String>): Boolean
    @JvmStatic external fun nativeLastError(): String
    /** The noise the last merge measured or used, for [Mfsrv2Noise.after]. */
    @JvmStatic external fun nativeNoiseReport(): String
}

/** The MFSR merge ([MfsrMerge]). Reads the frames without closing them, so when this returns null the caller can still merge them another way. */
internal object Mfsrv2Merge {
    private const val LOG_TAG = "RawLensCamera"
    /** Device test of the LK-R fallback: refuse every burst. */
    @Volatile internal var refuseForTest = false

    /** Mirror (x, y) that puts red on the first sample, from red's place in the 2 x 2 cell. */
    internal fun flips(pattern: BayerPattern): Pair<Int, Int> {
        val red = pattern.cellOrdinals.indexOf(CfaColor.RED.ordinal)
        return (red and 1) to (red shr 1)
    }

    /**
     * Peak bytes of one merge, 10 % above the fit to a Mali-G615 at 12.5 MP. GPU: 511 MiB with 8 frames, 607 with 16 (1x), 737 with 8 at 2x.
     * The learned kernels add 66 MiB (1x, measured), not used for CFA RAW.
     * Whole process: +0.98 GB (1x) and +1.93 GB (2x) in the app, 8 frames.
     */
    internal fun estimateBytes(pixels: Long, frames: Int, scale: Int, cfa: Boolean): Long {
        val out = pixels * scale * scale
        val gpu = pixels * (if (cfa) 36 else 42) + pixels * frames + (out - pixels) * 6
        val images = pixels * 18 + if (cfa) pixels * 8 else out * 12        // clean image, stage copies; the result (CFA: native and Java copy)
        return (pixels * 2 * frames + gpu + images) * 11 / 10
    }

    fun merge(context: Context, kept: List<MfsrMerge.MfsrFrame>, settings: MfsrSettings): MfsrMerge.MfsrResult? {
        val ref = kept[0]
        val w = ref.metadata.imageWidth
        val h = ref.metadata.imageHeight
        val planes = kept.map { it.frame.view() }
        val packed = PackedRawFormat.ofInt(planes[0].format)
        if (planes.any { it.width != w || it.height != h || it.buffer == null || it.format != planes[0].format ||
                (packed == null && (it.pixelStride != 2 || it.rowStride != planes[0].rowStride)) }) {
            Log.w(LOG_TAG, "mfsrv2: mixed or unsupported RAW layouts")
            return null
        }
        val decoded = ArrayList<ByteBuffer>()
        try {
            val frames = if (packed == null) planes.map { requireNotNull(it.buffer).duplicate().also { b -> b.rewind() } }
                else planes.map { it.unpackPackedForMerge(packed).also(decoded::add) }
            return run(context, frames, w, h, if (packed == null) planes[0].rowStride / 2 else w,
                ref.norm, ref.metadata, ref.frame.result, settings, rememberNoise = true)
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "mfsrv2: merge failed", failure)
            return null
        } finally {
            decoded.forEach(SrpBridge::nativeFreeDirect)
        }
    }

    /** Offline takes (reference first). They are saved as RGB: CFA RAW counts as Auto here. */
    fun mergeDecoded(context: Context, kept: List<MfsrMerge.MfsrDecodedFrame>, settings: MfsrSettings,
                     allowCfa: Boolean = false): MfsrMerge.MfsrResult? {
        val ref = kept[0].source
        if (kept.any { it.source.width != ref.width || it.source.height != ref.height || it.source.rowStride != ref.rowStride }) return null
        val auto = if (settings.mfsrv2Output == Mfsrv2Output.CFA_RAW && !allowCfa) settings.copy(mfsrv2Output = Mfsrv2Output.AUTO) else settings
        return try {
            run(context, kept.map { it.source.pixels.duplicate().also { b -> b.rewind() } }, ref.width, ref.height, ref.rowStride / 2,
                ref.normalization, ref.metadata, null, auto)
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "mfsrv2: merge failed", failure)
            null
        }
    }

    /** Scale and frame count that fit [budget] (null: unknown, all): 2x only with every frame, then 1x with as many as fit; null when not even two do. */
    internal fun plan(pixels: Long, frames: Int, twoTimes: Boolean, cfa: Boolean, budget: Long?): Pair<Int, Int>? {
        fun fits(n: Int, s: Int) = budget == null || estimateBytes(pixels, n, s, cfa) <= budget
        if (twoTimes && !cfa && fits(frames, 2)) return 2 to frames
        return (frames downTo MfsrSettings.MIN_MERGE_FRAMES).firstOrNull { fits(it, 1) }?.let { 1 to it }
    }

    private fun run(
        context: Context, burst: List<ByteBuffer>, w: Int, h: Int, stridePx: Int, norm: RawNormalization,
        metadata: RawFrameMetadata, result: android.hardware.camera2.CaptureResult?, settings: MfsrSettings,
        /** Photos only: takes may hold frames that were packed or compressed, with another noise. */
        rememberNoise: Boolean = false
    ): MfsrMerge.MfsrResult? {
        if (refuseForTest || !Mfsrv2Bridge.available) return null
        val cfa = settings.mfsrv2Output == Mfsrv2Output.CFA_RAW
        val (scale, count) = plan(w.toLong() * h, burst.size, settings.mfsrFullRes, cfa, MergeMemoryBudget.mergeRunHeadroomBytes(context)) ?: run {
            Log.w(LOG_TAG, "mfsrv2: ${w}x$h does not fit memory")
            return null
        }
        if (settings.mfsrFullRes && !cfa && scale == 1) Log.w(LOG_TAG, "mfsrv2: 2x does not fit memory, merging at 1x")
        if (count < burst.size) Log.w(LOG_TAG, "mfsrv2: memory for $count of ${burst.size} frames")
        val frames = burst.take(count)              // reference first, then sharpest first
        val (flipX, flipY) = flips(norm.sensorPattern)
        val work = File(context.cacheDir, "mfsrv2").apply { mkdirs() }
        val weights = stored(context, if (scale == 2) "select2x.bin" else "select.bin")
        val kernels = kernels(context, scale)
        val lab = Mfsrv2Tuning.switches(context)
        val black = FloatArray(4) { norm.blackAt(it and 1, it shr 1) }
        val noise = if (rememberNoise) Mfsrv2Noise.Entry.of(context, metadata, black, norm.whiteLevel) else null
        val known = noise?.known()?.let { "MFSRV2_KNOWN_NOISE=$it" }
        val t0 = SystemClock.elapsedRealtime()
        hurryPrewarm()
        val out = Mfsrv2Bridge.nativeMerge(frames.toTypedArray(), w, h, stridePx, flipX, flipY,
            black, norm.whiteLevel, scale, settings.mfsrv2Output.code,
            work.absolutePath, weights.absolutePath, context.codeCacheDir.absolutePath, (listOfNotNull(kernels, known) + lab).toTypedArray())   // the lab comes last and wins
        if (out == null) {
            Log.w(LOG_TAG, "mfsrv2: ${Mfsrv2Bridge.nativeLastError()}")
            return null
        }
        out.order(ByteOrder.nativeOrder())
        val mergeMs = SystemClock.elapsedRealtime() - t0
        noise?.after(Mfsrv2Bridge.nativeNoiseReport())
        Log.i(LOG_TAG, "mfsrv2 ${settings.mfsrv2Output.label} ${w * scale}x${h * scale} frames=${frames.size} merge $mergeMs ms")
        if (cfa) {
            // Same hand-over as the HDR+ merge: lens shading and highlights are the Bayer tail's work.
            val values = try {
                FloatArray(w * h).also { out.asFloatBuffer().get(it) }
            } finally {
                SrpBridge.nativeFreeDirect(out)
            }
            return MfsrMerge.MfsrResult(ByteBuffer.allocateDirect(0), w, h, frames.size, mergeMs, metadata, result, mergeDetails = labText(lab),
                cfa = UnpackedRawCfa(w, h, norm.sensorPattern, values, RawCrop(0, 0, w, h)))
        }
        val neutral = MfsrMerge.wbGains(metadata.neutralColorPoint?.toDoubleArray())
        val ow = w * scale
        val oh = h * scale
        val wb = floatArrayOf(neutral[0], 1f, neutral[1])
        val rebuilt = HighlightNet.load(context) && HighlightNet.rgb(out, ow, oh, wb, MfsrMerge.HIGHLIGHT_CLIP) != null
        RawPreDemosaicPipeline.lensShadingModel(metadata)?.let {
            val geo = MfsrMerge.shadingGeometry(metadata, w, h)
            MfsrMerge.applyShadingMapped(out.asFloatBuffer(), ow, oh, it, geo[0].toInt(), geo[1].toInt(),
                geo[2] / scale, geo[2] / scale, highlightWb = wb.takeUnless { rebuilt })
        }
        out.rewind()
        // Rebuilt and shaded highlights lie above 1: the DNG scales to this level instead of cutting them.
        val white = if (rebuilt) HighlightNet.whiteOf(out.asFloatBuffer(), ow * oh * 3) else 1f
        return MfsrMerge.MfsrResult(out, ow, oh, frames.size, mergeMs, metadata, result, mergeDetails = labText(lab),
            hdrWhite = white, highlightsRebuilt = rebuilt)
    }

    private val warming = java.util.concurrent.atomic.AtomicBoolean(false)

    /** Thread that compiles the shaders, 0 when none does. */
    @Volatile private var warmThread = 0

    /** A photo waits for the shaders now: finish them at normal speed. */
    private fun hurryPrewarm() {
        val id = warmThread
        if (id != 0) runCatching { android.os.Process.setThreadPriority(id, android.os.Process.THREAD_PRIORITY_DEFAULT) }
    }

    /** Names the shaders a merge of [settings] needs; a system update (new GPU driver) or an app update makes them stale. */
    internal fun warmKey(settings: MfsrSettings, lab: List<String>): String {
        val cfa = settings.mfsrv2Output == Mfsrv2Output.CFA_RAW
        val scale = if (settings.mfsrFullRes && !cfa) 2 else 1
        return "$scale ${settings.mfsrv2Output.code} ${lab.sorted().joinToString(" ")}"
    }

    /**
     * Compiles the merge's shaders once after an install, on a quiet thread while the camera is idle. Without it the
     * first photo waited about 5 s for them and the viewfinder stuttered (Lapis, 2026-12-23). A photo taken meanwhile
     * waits for the rest, which it would have had to compile itself.
     */
    fun prewarm(context: Context, settings: MfsrSettings) {
        if (!settings.enabled || settings.engine != MfsrEngine.MFSR || !warming.compareAndSet(false, true)) return
        val app = context.applicationContext
        Thread({
            try {
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                warmThread = android.os.Process.myTid()
                val lab = Mfsrv2Tuning.switches(app)
                val key = warmKey(settings, lab) + " " + android.os.Build.FINGERPRINT
                val done = File(app.codeCacheDir, "mfsrv2_warm")        // emptied with every app update, like the shader cache itself
                if (done.exists() && key in done.readLines()) return@Thread
                Thread.sleep(PREWARM_DELAY_MS)                          // let the camera start first
                if (!Mfsrv2Bridge.available) return@Thread
                val cfa = settings.mfsrv2Output == Mfsrv2Output.CFA_RAW
                val scale = if (settings.mfsrFullRes && !cfa) 2 else 1
                val t0 = SystemClock.elapsedRealtime()
                val ok = Mfsrv2Bridge.nativePrewarm(scale, settings.mfsrv2Output.code,
                    File(app.cacheDir, "mfsrv2").apply { mkdirs() }.absolutePath,
                    stored(app, if (scale == 2) "select2x.bin" else "select.bin").absolutePath, app.codeCacheDir.absolutePath,
                    (listOfNotNull(kernels(app, scale)) + lab).toTypedArray())
                if (ok) done.appendText(key + "\n")
                Log.i(LOG_TAG, "mfsrv2 prewarm ${if (ok) "done" else "failed: ${Mfsrv2Bridge.nativeLastError()}"} in ${SystemClock.elapsedRealtime() - t0} ms")
            } catch (failure: Throwable) {
                Log.w(LOG_TAG, "mfsrv2 prewarm failed; the first merge compiles its shaders", failure)
            } finally {
                warmThread = 0
                warming.set(false)
            }
        }, "mfsrv2-prewarm").apply { isDaemon = true; start() }
    }
    private const val PREWARM_DELAY_MS = 2500L

    /** The learned kernels' switch. Without the file (or when it cannot be stored) the merge uses its fixed kernel rule. */
    private fun kernels(context: Context, scale: Int): String? =
        runCatching { "MFSRV2_KERNELNET=" + stored(context, if (scale == 2) "kernelnet2x.bin" else "kernelnet.bin").absolutePath }
            .onFailure { Log.w(LOG_TAG, "mfsrv2: no learned kernels: ${it.message}") }.getOrNull()

    /** A weights file of the assets as a file. codeCacheDir is emptied when the app is updated, so new weights always replace old ones. */
    @Synchronized private fun stored(context: Context, name: String): File {
        val file = File(context.codeCacheDir, "mfsrv2_$name")
        if (!file.exists()) {
            val part = File(context.codeCacheDir, "mfsrv2_$name.part")
            context.assets.open("models/mfsrv2/$name").use { input -> part.outputStream().use { input.copyTo(it) } }
            check(part.renameTo(file)) { "cannot store $name" }
        }
        return file
    }

    /** Changed lab values, for the DNG / JPEG description. */
    private fun labText(lab: List<String>) = if (lab.isEmpty()) "" else "- MFSR v2 Lab: ${lab.joinToString { it.removePrefix("MFSRV2_") }}\n"
}

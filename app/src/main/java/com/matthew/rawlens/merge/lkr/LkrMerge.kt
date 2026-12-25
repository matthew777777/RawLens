// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.os.SystemClock
import com.rawlens.srpipeline.SrpBridge
import java.nio.ByteOrder

/**
 * LK-R Lite v2, the LK-Reloaded burst merge (third method next to MFSR and HDR+), offline
 * over decoded takes. Frames go to native as the runner's direct uint16
 * buffers (no Java-heap unpack); the result reuses [MfsrMerge.MfsrResult]
 * so the DNG / JPEG / JXL tail is shared with MFSR.
 *
 * Noise is estimated natively from the burst (never the Camera2/DNG
 * NoiseProfile). Reference = first frame of [frames].
 */
internal object LkrMerge {
    private const val LOG_TAG = "RawLensCamera"
    private val prewarmed = java.util.concurrent.atomic.AtomicBoolean(false)

    /** Thread that prepares the pipelines, 0 when none does. */
    @Volatile private var warmThread = 0

    /**
     * Compiles LK-R's Vulkan pipelines into the persistent cache on a low-priority daemon thread,
     * once per process, so the first merge does not pay pipeline creation (4.8 s cold on Mali for
     * 3 workers, 27 ms warm). Background priority keeps it off the viewfinder's way.
     */
    fun prewarm(context: Context) {
        if (!prewarmed.compareAndSet(false, true)) return
        val dir = context.codeCacheDir.absolutePath
        Thread({
            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
            warmThread = android.os.Process.myTid()
            // Versions up to 2.4.x downloaded Qualcomm's NPU runtime here (~43 MB); nothing uses it any more.
            java.io.File(context.filesDir, "qnn").deleteRecursively()
            try {
                LkrBridge.nativeSetCacheDir(dir)
                configureV2(context)
                val ms = LkrBridge.nativePrewarm(dir)
                Log.i(LOG_TAG, "LK-R prewarm: pipelines cached in $ms ms")
            } catch (failure: Throwable) {
                prewarmed.set(false)
                Log.w(LOG_TAG, "LK-R prewarm failed; the first merge builds its pipelines", failure)
            } finally {
                warmThread = 0
            }
        }, "lkr-prewarm").apply { isDaemon = true; start() }
    }
    private var v2Configured = false

    /** Scales (1, 2) whose v2 solver is installed; any other scale merges with Lite's plain solver. */
    private val v2Scales = java.util.concurrent.CopyOnWriteArraySet<Int>()

    /** LK-R Lite v2 model files (assets/models) copied to app files once, then installed in the native merge (see below).
     *  Every merge calls this; one that starts during the prewarm waits for it, so no photo falls back to Lite's solver. */
    @Synchronized fun configureV2(context: Context) {
        if (v2Configured) return
        v2Configured = true
        fun copy(name: String): String? = try {
            val out = java.io.File(context.filesDir, name)
            context.assets.open("models/$name").use { input ->
                val bytes = input.readBytes()
                if (!out.isFile || out.length() != bytes.size.toLong() || !out.readBytes().contentEquals(bytes)) out.writeBytes(bytes)
            }
            out.absolutePath
        } catch (_: java.io.IOException) { null }
        // LK-R Lite v2 (2026-12-21, user: v2 is the merge at 1x and 2x, learned demosaic only; Lite's solver, UNet, DCT prior, learned
        // rejection and its Hexagon runtime left the app, Lite stays a desktop reference in tools/merge/lkr-lite). <name>.txt = the
        // step schedule (no network layers: the P steps keep the data image), <name>.hgf.bin = the learned demosaic start image.
        // A scale whose files are missing or fail to load falls back to Lite's plain solver (logged).
        for ((name, scale) in listOf("lkr_v2" to 2, "lkr_v2_1x" to 1)) {
            val v2 = copy("$name.txt")
            if (v2 == null || copy("$name.hgf.bin") == null) { Log.w(LOG_TAG, "LK-R Lite v2 ${scale}x: model missing, Lite solver"); continue }
            val ok = LkrBridge.nativeSetV2(v2.removeSuffix(".txt"))
            if (ok) v2Scales += scale
            Log.i(LOG_TAG, "LK-R Lite v2 ${scale}x solver: ${if (ok) "on (learned demosaic, no prior)" else "failed, Lite solver"}")
        }
    }

    /** Sensors deeper than this are staged as plain 16-bit: packing 14 bits saves only an eighth. */
    private const val MAX_PACKED_BITS = 12

    data class Settings(
        val scale: Int = 1,
        /** LR tile edge; 0 = native auto (416 at 1x, 320 at 2x: fastest on Mali-G615). */
        val tile: Int = 0,
        val overlap: Int = 32,
        /** Regularise with the Vulkan sliding-DCT x-step; false = no prior. */
        val dctPrior: Boolean = false,
        /** Learned post-fit network on the NPU (Settings -> Merge -> "Network"). */
        val network: Boolean = false,
        /** Sensor sub-rectangle `[x, y, w, h]`, or null for full frame. */
        val crop: IntArray? = null,
        /** LK-R Lite v2 Lab overrides (Settings -> Merge), NaN = code default; null = all defaults. */
        val tuning: FloatArray? = null,
        /** Zoom: 1.5x / 2x solve the centre crop at x2; output stays the sensor size. Overrides scale / crop. */
        val zoom: LkrZoom = LkrZoom.X1,
        /** Keep the x2 solve: 1x -> whole frame at x2; 1.5x / 2x -> crop at x2, no downsample. */
        val fullRes: Boolean = false,
        /** The frames are an LK-R HDR capture (0 EV reference first, then short / long frames). */
        val hdrBracket: Boolean = false,
        val npuDenoise: Boolean = false,
        /** The merge fails: hand back the reference frame alone, so the shot is not lost ([MfsrMerge.MfsrResult.cfa]). */
        val keepReference: Boolean = false,
        val noPrior: Boolean = false,
        /** Rebuild clipped highlights from the unclipped neighbours' local colour (Settings -> Merge). */
        val highlightRecovery: Boolean = true,
        val denoiseStrength: Float = 0.6f,
        /** Quad / 4x4 frames carrying their originals ([RawImageView.original]): fit those (Settings -> Merge). */
        val blockCfa: Boolean = true
    )

    fun mergeDecoded(
        context: Context,
        frames: List<OfflineBurstFrame>,
        settings: Settings = Settings(),
        stats: FloatArray = FloatArray(LkrBridge.STATS_SIZE)
    ): MfsrMerge.MfsrResult? {
        if (frames.size < 2) return null
        val ref = frames[0]
        if (frames.any { it.width != ref.width || it.height != ref.height || it.rowStride != ref.rowStride }) {
            Log.w(LOG_TAG, "mixed frame geometries, aborting")
            return null
        }
        return mergeBuffers(context, frames.map { it.pixels.duplicate().also { b -> b.rewind() } },
            ref.width, ref.height, ref.rowStride, ref.normalization, ref.metadata, null, settings, stats)
    }

    /**
     * Block-CFA burst (reference first): [views] are tight RAW16 Bayer views of [originals], the sensor's own
     * [block] x [block] same-colour samples (2 Quad, 4 = 4x4), same size and layout. LK-R fits the originals;
     * alignment, noise and the start image use the views. Used by the Redmi 200 MP burst (LapisBlockMerge).
     */
    fun mergeBlockFrames(
        context: Context,
        views: List<java.nio.ByteBuffer>,
        originals: List<java.nio.ByteBuffer>,
        block: Int,
        w: Int, h: Int,
        norm: RawNormalization,
        metadata: RawFrameMetadata,
        settings: Settings = Settings(),
        stats: FloatArray = FloatArray(LkrBridge.STATS_SIZE)
    ): MfsrMerge.MfsrResult? {
        require(views.size >= 2 && views.size == originals.size && block in intArrayOf(2, 4))
        return mergeBuffers(context, views.map { it.duplicate().also { b -> b.rewind() } }, w, h, w * 2, norm, metadata,
            null, settings, stats, block = if (settings.blockCfa) block else 1,
            originals = originals.map { it.duplicate().also { b -> b.rewind() } })
    }

    /** Bayer burst already in app-owned RAW16 buffers (reference first), e.g. full-size stills. */
    fun mergeBayerFrames(
        context: Context,
        frames: List<java.nio.ByteBuffer>,
        w: Int, h: Int, rowStrideBytes: Int,
        norm: RawNormalization,
        metadata: RawFrameMetadata,
        settings: Settings = Settings(),
        stats: FloatArray = FloatArray(LkrBridge.STATS_SIZE)
    ): MfsrMerge.MfsrResult? {
        require(frames.size >= 2)
        return mergeBuffers(context, frames.map { it.duplicate().also { b -> b.rewind() } }, w, h, rowStrideBytes,
            norm, metadata, null, settings, stats)
    }

    /**
     * Live ZSL / burst merge over Camera2 RAW frames (reference first, as
     * [MfsrMerge.prepare] orders them). Reads each Image plane in place;
     * the caller releases the Images after this returns.
     *
     * With [releaseInputs] the frames are first copied into native memory, packed
     * losslessly at the sensor's bit depth when that is 12 bits or less (10-bit
     * sensor: 1.25 instead of 2 bytes per sample), and [releaseInputs] is called
     * before the merge starts: the camera gets its buffers back for the whole
     * merge instead of after it. The merge reads the same sample values, so the
     * result is bit-identical. If staging fails the Images are merged in place.
     */
    fun mergeLive(
        context: Context,
        ordered: List<MfsrMerge.MfsrFrame>,
        settings: Settings = Settings(),
        stats: FloatArray = FloatArray(LkrBridge.STATS_SIZE),
        releaseInputs: (() -> Unit)? = null
    ): MfsrMerge.MfsrResult? {
        if (ordered.size < 2) return null
        val ref = ordered[0]
        val w = ref.metadata.imageWidth
        val h = ref.metadata.imageHeight
        val planes = ordered.map { it.frame.view() }
        val stride = planes[0].rowStride
        val format = planes[0].format
        val packed = PackedRawFormat.ofInt(format)
        if (planes.any { it.width != w || it.height != h || it.format != format || it.buffer == null } ||
            packed == null && planes.any { it.rowStride != stride || it.pixelStride != 2 }) {
            Log.w(LOG_TAG, "live merge: mixed or unsupported RAW layouts, aborting")
            return null
        }
        // Only an HDR capture merges with exposures: a normal burst stays bit-identical even if AE drifted.
        val exposures = if (settings.hdrBracket) hdrExposures(ordered.map { it.metadata }) else null
        if (packed != null) {
            val decoded = ArrayList<java.nio.ByteBuffer>(planes.size)
            try {
                planes.forEach { decoded += it.unpackPackedForMerge(packed) }
                releaseInputs?.invoke()
                return mergeBuffers(context, decoded, w, h, w * 2, ref.norm, ref.metadata,
                    ref.frame.result, settings, stats, packedBits = 0, exposures = exposures)
            } finally {
                decoded.forEach(SrpBridge::nativeFreeDirect)
            }
        }
        val sources = planes.map { requireNotNull(it.buffer).duplicate().also { b -> b.rewind() } }
        // Already staged at the shutter (tight RAW16 native copies): merge them
        // directly; the caller frees them after this returns.
        if (ordered.all { it.frame.staged != null }) {
            val views = ordered.map { it.frame.staged!! }
            val block = views[0].cfaBlock
            val originals = if (settings.blockCfa && block > 1 && views.all { it.cfaBlock == block && it.original != null })
                views.map { it.original!!.duplicate().also { b -> b.rewind() } } else null
            return mergeBuffers(context, sources, w, h, w * 2, ref.norm, ref.metadata,
                ref.frame.result, settings, stats, packedBits = 0, exposures = exposures,
                block = if (originals != null) block else 1, originals = originals)
        }
        if (releaseInputs != null) {
            val t0 = SystemClock.elapsedRealtime()
            val staged = stageFrames(sources, w, h, stride / 2, stageBits(ref.norm.whiteLevel))
            if (staged != null) {
                Log.i(LOG_TAG, "lkr staged ${staged.buffers.size} frames at ${staged.bits} bits, " +
                    "${staged.buffers.sumOf { it.capacity().toLong() } / (1024 * 1024)} MB in " +
                    "${SystemClock.elapsedRealtime() - t0} ms; camera buffers released")
                releaseInputs()
                try {
                    return mergeBuffers(context, staged.buffers, w, h, w * 2, ref.norm, ref.metadata,
                        ref.frame.result, settings, stats, packedBits = if (staged.bits < 16) staged.bits else 0,
                        exposures = exposures)
                } finally {
                    staged.buffers.forEach(SrpBridge::nativeFreeDirect)
                }
            }
            Log.w(LOG_TAG, "lkr staging failed; merging the camera buffers in place")
        }
        return mergeBuffers(context, sources,
            w, h, stride, ref.norm, ref.metadata, ref.frame.result, settings, stats, exposures = exposures)
    }

    /**
     * Raw-domain exposure (ExposureTime x ISO) of each frame from its own capture result, for an HDR
     * bracket (reference first); null when every frame has the reference's exposure (a normal burst) or a
     * result lacks the values. "Same" = within one ISO step's rounding (the HAL reports what it applied).
     */
    internal fun hdrExposures(frames: List<RawFrameMetadata>): FloatArray? {
        // The metadata has the values of the physical sensor the RAW came from (and the real ISO of a DCG mode);
        // the bare capture result describes the logical camera.
        val ex = FloatArray(frames.size)
        for ((i, f) in frames.withIndex()) {
            val t = f.exposureTimeNanos ?: return null
            val iso = f.sensitivityIso ?: return null
            if (t <= 0L || iso <= 0) return null
            ex[i] = (t.toDouble() * iso / 1e9).toFloat()
        }
        return if (isBracket(ex)) ex else null
    }

    /** True when some exposure differs from the reference's (frame 0) by more than the HAL's rounding. */
    internal fun isBracket(exposures: FloatArray): Boolean =
        exposures.size >= 2 && exposures.all { it > 0f } &&
            exposures.any { kotlin.math.abs(kotlin.math.ln(it / exposures[0])) > BRACKET_LOG_TOLERANCE }

    /** |ln ratio| above which two exposures count as different: 1/6 EV, far above HAL rounding, far below a bracket step. */
    private val BRACKET_LOG_TOLERANCE = kotlin.math.ln(2.0).toFloat() / 6f

    private class Staged(val buffers: List<java.nio.ByteBuffer>, val bits: Int)

    /**
     * Bits per sample for staging: what the white level needs, when that is at most
     * [MAX_PACKED_BITS] (above it packing saves little); otherwise plain 16.
     */
    internal fun stageBits(whiteLevel: Float): Int {
        val white = whiteLevel.toInt()
        if (white <= 0) return 16
        val bits = 32 - Integer.numberOfLeadingZeros(white)
        return if (bits <= MAX_PACKED_BITS) bits else 16
    }

    /** All frames at [bits]; if a sample does not fit (or memory is short) once more at 16; else null. */
    private fun stageFrames(sources: List<java.nio.ByteBuffer>, w: Int, h: Int, stridePx: Int, bits: Int): Staged? {
        for (attempt in if (bits < 16) listOf(bits, 16) else listOf(16)) {
            val out = ArrayList<java.nio.ByteBuffer>(sources.size)
            for (src in sources) {
                val staged = LkrBridge.nativeStage(src, w, h, stridePx, attempt) ?: break
                out.add(staged)
            }
            if (out.size == sources.size) return Staged(out, attempt)
            out.forEach(SrpBridge::nativeFreeDirect)
        }
        return null
    }

    /** One frame as [mergeBuffers] gets it, black at 0 and white at 1; [packedBits] 0 = 16-bit rows (lkrl_pack.h has the packed form). */
    internal fun referenceCfa(frame: java.nio.ByteBuffer, w: Int, h: Int, rowStrideBytes: Int, packedBits: Int, norm: RawNormalization): UnpackedRawCfa {
        val raw = frame.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        val values = FloatArray(w * h)
        val rowBytes = if (packedBits > 0) (w * packedBits + 7) / 8 else rowStrideBytes
        val mask = (1 shl packedBits) - 1
        java.util.stream.IntStream.range(0, h).parallel().forEach { y ->
            val row = y * rowBytes
            for (x in 0 until w) {
                val sample = if (packedBits > 0) {
                    val bit = x * packedBits
                    raw.getInt(row + (bit shr 3)) ushr (bit and 7) and mask
                } else raw.getShort(row + x * 2).toInt() and 0xffff
                val black = norm.blackAt(x, y)
                values[y * w + x] = (sample - black) / (norm.whiteLevel - black)
            }
        }
        return UnpackedRawCfa(w, h, norm.sensorPattern, values, RawCrop(0, 0, w, h))
    }

    /** A native merge is running, so a new capture has something to pause ([LkrBridge.nativeBeginShot]). */
    @Volatile private var tilesRunning = false
    @Volatile internal var failForTest = false

    /** Pauses the running merge for a photo capture; 0 = nothing to pause. */
    fun beginShot(): Long = if (tilesRunning) LkrBridge.nativeBeginShot() else 0L

    /** Finished part of the running merge's tiles, 0..1; null before the first tile and when none runs. */
    fun tileProgress(): Float? =
        if (!tilesRunning) null else LkrBridge.nativeTilePercent().takeIf { it >= 0 }?.let { it / 100f }

    fun endShot(token: Long) {
        if (token != 0L) LkrBridge.nativeEndShot(token)
    }

    private fun mergeBuffers(
        context: Context,
        buffers: List<java.nio.ByteBuffer>,
        w: Int, h: Int, rowStrideBytes: Int,
        norm: RawNormalization,
        metadata: RawFrameMetadata,
        result: android.hardware.camera2.CaptureResult?,
        requested: Settings,
        stats: FloatArray,
        packedBits: Int = -1,
        exposures: FloatArray? = null,
        /** Block-CFA merge: [buffers] are Bayer views of [originals] (block 2 / 4); 1 = off. */
        block: Int = 1,
        originals: List<java.nio.ByteBuffer>? = null
    ): MfsrMerge.MfsrResult? {
        // Zoom: centre crop solved at x2; the native side area-resamples the
        // solve to the sensor size (1.5x), 2x already lands on it.
        val zoomed = requested.zoom == LkrZoom.X1_5 || requested.zoom == LkrZoom.X2
        val settings = when {
            zoomed -> requested.copy(scale = 2, crop = requested.zoom.crop(w, h))
            requested.zoom == LkrZoom.FULL_2X || requested.fullRes -> requested.copy(scale = 2, crop = null)
            else -> requested
        }
        val outW = if (zoomed && !requested.fullRes) w else 0
        val outH = if (zoomed && !requested.fullRes) h else 0
        val cfa = MfsrMerge.dngCodesFor(norm.sensorPattern)
        val neutral = metadata.neutralColorPoint?.toDoubleArray()
        val wb = if (neutral != null && neutral.size == 3 && neutral[0] > 0 && neutral[2] > 0)
            floatArrayOf((neutral[1] / neutral[0]).toFloat(), 1f, (neutral[1] / neutral[2]).toFloat())
        else floatArrayOf(1f, 1f, 1f)
        // a photo waits now: a prewarm still running goes on at normal speed
        warmThread.let { if (it != 0) runCatching { android.os.Process.setThreadPriority(it, android.os.Process.THREAD_PRIORITY_DEFAULT) } }
        LkrBridge.nativeSetCacheDir(context.codeCacheDir.absolutePath)
        configureV2(context)
        // Learned per-device noise model as prior for the burst's own fit (as HDR+);
        // the native side declines when it is untrained for this ISO.
        val noiseSource = RawNoiseModel.Source.of(metadata)
        LkrBridge.nativeSetNoiseModel(
            noiseSource?.let { RawNoiseModel.storePath(RawNoiseModel.noiseDir(context), it) },
            noiseSource?.iso?.toFloat() ?: 0f)
        // Lite's networks and denoisers are not used by v2: always off (they would only touch the Lite fallback).
        LkrBridge.nativeSetPrior(false)
        LkrBridge.nativeSetNpuDenoise(settings.npuDenoise, settings.noPrior)
        // The merge works tile by tile and cannot see the edge of a large highlight: it leaves clipped pixels alone and
        // the whole picture is rebuilt afterwards.
        val wholePicture = settings.highlightRecovery && HighlightNet.load(context)
        LkrBridge.nativeSetHighlightRecovery(settings.highlightRecovery)
        LkrBridge.nativeSetHighlightLater(wholePicture)
        // Follows the phone's own Battery Saver, read at the start of each merge.
        val batterySaver = context.getSystemService(android.os.PowerManager::class.java)?.isPowerSaveMode == true
        LkrBridge.nativeSetBatterySaver(batterySaver)
        if (batterySaver) Log.i(LOG_TAG, "lkr battery saver: one worker with pauses")
        LkrBridge.nativeSetDenoiseStrength(settings.denoiseStrength)
        LkrBridge.nativeSetExposures(exposures)
        LkrBridge.nativeSetCfaBlock(block, originals?.takeIf { block > 1 }?.toTypedArray())
        if (block > 1 && originals != null) Log.i(LOG_TAG, "lkr block CFA $block: merging the sensor's own samples")
        if (exposures != null) Log.i(LOG_TAG, "lkr HDR bracket exposures (ref first): ${exposures.joinToString { "%.4g".format(it) }}")
        val t0 = SystemClock.elapsedRealtime()
        // packedBits >= 0: frames from LkrBridge.nativeStage (tight rows, packed when > 0).
        val diagnostics = LkrMergeDiagnostics(context)
        val rgb = try {
            LkrBridge.nativeStopMerge(false)
            tilesRunning = true
            MergeCancel.check()   // after the line above: a cancel before it is seen here, a later one by the tiles
            if (failForTest) null else if (packedBits >= 0) LkrBridge.nativeMergeStaged(
                buffers.toTypedArray(), w, h, packedBits, cfa, norm.blackLevels.toFloatArray(),
                norm.whiteLevel, wb, settings.scale, settings.tile, settings.overlap, settings.crop,
                settings.dctPrior,
                stats,
                settings.tuning,
                outW, outH
            ) else LkrBridge.nativeMerge(
                buffers.toTypedArray(), w, h, rowStrideBytes / 2, cfa, norm.blackLevels.toFloatArray(),
                norm.whiteLevel, wb, settings.scale, settings.tile, settings.overlap, settings.crop,
                settings.dctPrior,
                stats,
                settings.tuning,
                outW, outH
            )
        } finally {
            tilesRunning = false
            diagnostics.close()
            LkrBridge.nativeLastProfile().lineSequence().filter { it.isNotBlank() }.forEach {
                Log.i(LOG_TAG, "LK-R native: $it")
            }
        } ?: run {
            MergeCancel.check()
            if (!requested.keepReference) return null
            Log.e(LOG_TAG, "LK-R merge failed; saving the reference frame alone")
            val alone = try { referenceCfa(buffers[0], w, h, rowStrideBytes, maxOf(packedBits, 0), norm) }
                catch (_: OutOfMemoryError) { return null }
            return MfsrMerge.MfsrResult(java.nio.ByteBuffer.allocateDirect(0), w, h, 1, SystemClock.elapsedRealtime() - t0, metadata, result,
                mergeDetails = "- The merge failed on this phone: this is the reference frame alone\n", cfa = alone)
        }
        val mergeMs = SystemClock.elapsedRealtime() - t0
        // All of the merge's GPU devices are gone here: graphics memory still above the start is held by the driver
        // (Pixel 8 Pro 2026-12-17: 77 -> 618 MB, first visible only after the develop).
        MemoryLeakDiagnostics.sampleAsync("lkr-merge-done", "${w}x$h N=${buffers.size}")
        rgb.order(ByteOrder.nativeOrder())
        val ow = stats[LkrBridge.STAT_OUT_W].toInt()
        // > 1: HDR bracket merge, or highlight reconstruction rebuilt clipped channels above the clip.
        val mergeWhite = stats[LkrBridge.STAT_HDR_WHITE].takeIf { it.isFinite() && it > 1f } ?: 1f
        val oh = stats[LkrBridge.STAT_OUT_H].toInt()
        val rebuilt = wholePicture && HighlightNet.rgb(rgb, ow, oh, wb, MfsrMerge.HIGHLIGHT_CLIP * mergeWhite) != null
        // Lens shading on the merged RGB, as MFSR does (sensor-resolution maps); blown highlights stay white
        // through the gains (the merge made them neutral; see MfsrMerge.shadePixel).
        // Zoomed output maps each pixel back to its sensor position in the crop.
        val region = settings.crop ?: intArrayOf(0, 0, w, h)
        RawPreDemosaicPipeline.lensShadingModel(metadata)?.let {
            // Output pixel -> RAW buffer position -> sensor position (buffer origin on the sensor + binning scale,
            // as the single-frame develop does; 2026-12-05 white-corner fix for cropped / binned RAW readouts).
            val (ox, oy) = RawPreDemosaicPipeline.shadingOrigin(metadata)
            val k = RawPreDemosaicPipeline.shadingScale(metadata, w, h)
            Log.i(LOG_TAG, "lkr lens shading: origin $ox,$oy scale $k buffer ${w}x$h active ${metadata.activeArray?.width}x${metadata.activeArray?.height}")
            MfsrMerge.applyShadingMapped(rgb.asFloatBuffer(), ow, oh, it,
                ox + (region[0] * k).toInt(), oy + (region[1] * k).toInt(),
                region[2] * k / ow, region[3] * k / oh, highlightWb = wb.takeUnless { rebuilt }, white = mergeWhite)
        }
        rgb.rewind()
        val hdrWhite = if (rebuilt) maxOf(mergeWhite, HighlightNet.whiteOf(rgb.asFloatBuffer(), ow * oh * 3)) else mergeWhite
        Log.i(LOG_TAG, "lkr ${ow}x$oh s=${settings.scale} K=${buffers.size} tiles=${stats[LkrBridge.STAT_TILES].toInt()} " +
            "sigma=%.5f merge %d ms (coarse %.0f tiles %.0f gpu %.0f prior %.0f)".format(
                stats[LkrBridge.STAT_SIGMA], mergeMs, stats[LkrBridge.STAT_MS_COARSE],
                stats[LkrBridge.STAT_MS_TILES], stats[LkrBridge.STAT_MS_GPU], stats[LkrBridge.STAT_MS_PRIOR]))
        return MfsrMerge.MfsrResult(rgb, ow, oh, buffers.size, mergeMs, metadata, result,
            buildString {
                append("- Tile size: ${if (settings.tile > 0) settings.tile.toString() else "auto"}, overlap: ${settings.overlap}\n")
                append("- Tiles: ${stats[LkrBridge.STAT_TILES].toInt()}\n")
                append("- Solver: ${if (settings.scale in v2Scales) "LK-R Lite v2, learned demosaic start image" else "LK-R Lite (v2 not available)"}\n")
                if (block > 1 && originals != null) append("- Sensor samples: ${if (block == 2) "Quad" else "4x4"} originals (no remosaic in the fit)\n")
                append("- Crop (x, y, width, height): ${region.joinToString()}\n")
                append("- Noise sigma: ${stats[LkrBridge.STAT_SIGMA]}\n")
                append("- Coarse alignment: ${stats[LkrBridge.STAT_MS_COARSE]} ms\n")
                append("- Tile processing: ${stats[LkrBridge.STAT_MS_TILES]} ms\n")
                append("- GPU: ${stats[LkrBridge.STAT_MS_GPU]} ms\n")
                append("- Prior time: ${stats[LkrBridge.STAT_MS_PRIOR]} ms\n")
                if (hdrWhite > 1f) append("- HDR white (bracket / highlight reconstruction): ${"%.2f".format(hdrWhite)}x the reference clip\n")
            }, hdrWhite = hdrWhite, highlightsRebuilt = rebuilt, hdrBracket = exposures != null)
    }
}

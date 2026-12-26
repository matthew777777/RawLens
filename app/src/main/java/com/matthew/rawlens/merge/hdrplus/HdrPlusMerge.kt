// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.media.Image
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * HDR+ merge bridge: ZSL [Image] frames in, merged [UnpackedRawCfa] out
 * over the HDR+ Vulkan pipeline ([HdrPlusVulkan]). Returns the merged CFA (same dims/pattern
 * crop as the inputs) or null when the merge is unavailable — failure,
 * OOM, and unsupported geometry all fall back to the caller's error
 * path. Never throws for HDR+ reasons; callers map null to HDR+ ERROR.
 *
 * Frames upload as raw uint16 codes (never normalized on the host), so
 * the GPU sees bit-identical input to the upstream ring views; per-frame
 * black/white travel alongside for the in-shader normalization. Packed
 * frames and the merge output live in malloc-backed native buffers
 * ([HdrPlusVulkan.allocBuffer]) freed per merge — ART direct buffers
 * are charged to the Java heap and OOM past ~12 frames at 12MP. The
 * Vulkan handle is process-lifetime (pipeline creation is too slow per
 * capture) and [merge] is synchronized: one in-flight run at a time.
 */
class HdrPlusMerge(context: Context) {
    private val assets = context.applicationContext.assets
    private val appContext = context.applicationContext

    @Volatile private var handle = 0L

    private fun initVulkan(): Long {
        val cache = VulkanPipelineCache.file(appContext.cacheDir, VulkanPipelineCache.HOST_HDRPLUS)
        return HdrPlusVulkan.init(assets, cache)
    }

    /** Per-run cost of the last [merge] call (any thread). */
    data class Timings(val packMs: Long, val gpuMs: Double, val unpackMs: Long)
    @Volatile var lastTimings = Timings(0, 0.0, 0)
        private set
    /** Motion metering of the last [merge] call (any thread). */
    @Volatile var lastMotion: HdrPlusMotionMeter.MotionSummary? = null
        private set
    /** Auto decision of the last [merge] call (any thread). */
    @Volatile var lastDecision: HdrPlusAutoDecision? = null
        private set

    /** One owned input frame with its frozen unpack geometry. */
    data class FrameInput(
        /**
         * Live gralloc frame; null offline, where [pixels] carries the
         * decoded uint16 Bayer plane instead. Exactly one must be set.
         */
        val image: Image?,
        val layout: RawPlaneLayout,
        val crop: RawCrop,
        val normalization: RawNormalization,
        /** Sensor capture timestamp (ns, boot clock); 0 = unknown. */
        val timestampNanos: Long = 0L,
        /** Gyro ego-motion (rad/s) during this frame; NaN = unreported. */
        val gyroRadiansPerSecond: Float = Float.NaN,
        /** Sensor sensitivity for the darkness term; 0 = unknown. */
        val sensitivityIso: Int = 0,
        /** Decoded offline pixels (row-major uint16, native order), or a staged copy. */
        val pixels: ByteBuffer? = null,
        /**
         * [pixels] is a packed staged copy ([MergeInputStaging], MIPI RAW10/RAW12, tight rows of
         * [PackedRawFormat.packedRowBytes]); null = uint16. [layout] still describes the unpacked plane.
         */
        val pixelsPacked: PackedRawFormat? = null,
        /** Exposure time (ns); 0 = unknown. */
        val exposureTimeNanos: Long = 0L,
        /** As-shot neutral RGB ([RawFrameMetadata.neutralColorPoint]); null = unknown. */
        val neutral: ImmutableDoubleValues? = null
    ) {
        /** ISO x exposure seconds, upstream's measure of a frame's light; 0 = unknown. */
        val isoTime: Float get() = (sensitivityIso * (exposureTimeNanos / 1e9)).toFloat()

        init {
            require((image != null) != (pixels != null)) {
                "HDR+ FrameInput needs exactly one of image or pixels"
            }
        }
    }

    /**
     * Creates the Vulkan device + loads all SPIR-V modules on a background
     * thread so the first capture's [merge] does not pay that cost.
     * Safe to call repeatedly; the handle is created once.
     */
    fun prewarm() {
        if (handle != 0L) return
        Thread {
            try {
                synchronized(this) {
                    if (handle == 0L) handle = initVulkan()
                }
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "HDR+ prewarm failed, first capture will init lazily", failure)
            }
        }.apply { isDaemon = true; start() }
    }

    @Synchronized
    fun merge(
        frames: List<FrameInput>,
        preferredRef: Int,
        settings: HdrPlusSettings,
        tileSize: Int = HdrPlusSettings.TILE_SIZE,
        searchDistance: Int = HdrPlusSettings.SEARCH_DISTANCE,
        /** Reference frame's key into the learned per-device noise model; null = burst estimate only. */
        noiseSource: RawNoiseModel.Source? = null,
        /** Internal: the plan [memoryPlan] already made for this call (strip rows are sized after the decision). */
        planned: MemoryPlan? = null
    ): UnpackedRawCfa? {
        try {
            require(frames.size in 2..MAX_NATIVE_FRAMES) {
                "HDR+ needs 2..$MAX_NATIVE_FRAMES frames, got ${frames.size}"
            }
            require(preferredRef in frames.indices) { "HDR+ refIndex $preferredRef out of range" }
            // Exposure brackets (off by default) merge onto the darkest frame, like upstream.
            val brackets = settings.brackets && isBracketed(frames)
            val refIndex = if (brackets) frames.indices.minBy { frames[it].isoTime } else preferredRef
            val first = frames.first()
            val width = first.crop.width
            val height = first.crop.height
            require(width >= 16 && height >= 16 && width % 2 == 0 && height % 2 == 0) {
                "HDR+ needs an even crop of at least 16x16"
            }
            frames.forEachIndexed { index, frame ->
                require(frame.crop.width == width && frame.crop.height == height) {
                    "HDR+ frame $index crop ${frame.crop.width}x${frame.crop.height} != ${width}x$height"
                }
            }
            if (handle == 0L) handle = initVulkan()
            if (HdrPlusVulkan.loadedShaderCount(handle) != HdrPlusVulkan.expectedShaderCount()) {
                Log.w(LOG_TAG, "HDR+ shader modules incomplete, aborting merge")
                return null
            }
            var plan = planned
            if (plan == null) {
                plan = memoryPlan(width, height, frames.size, refIndex, settings,
                    copiedShare = frames.count { borrowFrame(it) == null }.toDouble() / frames.size)
                    ?: return null
                if (plan.window.first != 0 || plan.window.last != frames.lastIndex || plan.forceFast) {
                    return mergeWithinBudget(plan, frames, refIndex, settings, tileSize,
                        searchDistance, noiseSource)
                }
            }
            val nativeBefore = MemoryLeakDiagnostics.nativeBufferOutstandingBytes()
            MemoryLeakDiagnostics.sample(
                "hdrplus-merge-start",
                extra = "N=${frames.size} ref=$refIndex ${width}x$height"
            )
            var t = System.nanoTime()
            // Packed frames live in malloc-backed native buffers (never ART
            // direct buffers: those are charged to the 512MB Java heap and
            // OOM past ~12 frames at 12MP). The finally below frees every
            // packed frame even when a later pack/meter/merge step throws.
            val packed = ArrayList<ByteBuffer>(frames.size)
            // Zero-copy frames (views of camera / staged buffers): never freed here, see [borrowFrame].
            val borrowed = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<ByteBuffer, Boolean>())
            var keptCount = 0
            val result = try {
                frames.forEachIndexed { index, frame ->
                    packed += borrowFrame(frame)?.also { borrowed += it } ?: packFrame(frame, index)
                }
                if (borrowed.isNotEmpty()) Log.i(LOG_TAG, "HDR+ ${borrowed.size}/${frames.size} frames read in place (no packed copy)")
                val blacks = FloatArray(frames.size * 4)
                val whites = FloatArray(frames.size)
                frames.forEachIndexed { index, frame ->
                    rotatedBlacks(frame, blacks, index * 4)
                    whites[index] = frame.normalization.whiteLevel
                }
                // Meter first: the auto brain picks strength/path/frames/ref
                // from read-only views of the packed buffers. Scores travel in
                // locals, so the decision can never observe a stale volatile.
                val metering = meterMotion(frames, packed, blacks, whites, width, height,
                    !brackets && settings.autoQuality, !brackets,
                    refIndex, learnedPrior(noiseSource))
                // The motion measures compare codes of one exposure, so a bracket keeps every frame.
                val planned = if (brackets) HdrPlusAutoSelect.keepAll(
                    frames.size, refIndex,
                    settings.highQuality.takeIf { !settings.autoQuality }
                ) else HdrPlusAutoSelect.select(
                    metering = metering,
                    frameCount = frames.size,
                    sensitivityIso = frames[refIndex].sensitivityIso,
                    manualQuality = settings.highQuality.takeIf { !settings.autoQuality },
                    preferredRef = refIndex
                )
                // Both merges weigh the frames by the measured noise (HQ: rawr's motion gate, Fast: hp_soft); no strength.
                val gateNoise = metering.gateNoise?.takeIf { !brackets }
                val gateRange = metering.codeRange
                val noiseSlope = gateNoise?.let { (it.a * gateRange).toFloat() } ?: 0f
                val noiseOffset = gateNoise?.let { (it.b * gateRange * gateRange).toFloat() } ?: 0f
                val decision = if (gateNoise == null) planned
                    else planned.copy(frameStrengths = null, strengthMaps = null, motionGate = true)
                val keptPacked = decision.keepIndices.map { packed[it] }.toTypedArray()
                val keptBlacks = FloatArray(decision.keepIndices.size * 4)
                val keptWhites = FloatArray(decision.keepIndices.size)
                decision.keepIndices.forEachIndexed { keptPos, srcPos ->
                    blacks.copyInto(keptBlacks, keptPos * 4, srcPos * 4, srcPos * 4 + 4)
                    keptWhites[keptPos] = whites[srcPos]
                }
                val keptFrames = decision.keepIndices.map { frames[it] }
                val keptIsoTime = FloatArray(keptFrames.size) { keptFrames[it].isoTime }
                    .takeIf { v -> v.all { it > 0f } }
                val keptNeutrals = neutrals(keptFrames)
                val packedAt: Long
                var gpuMs = 0.0
                val values: FloatArray
                run {
                    packedAt = System.nanoTime()
                    val frameStrengths = decision.frameStrengths?.toFloatArray()
                    require(frameStrengths == null || frameStrengths.size == keptPacked.size) {
                        "HDR+ frame strengths ${frameStrengths?.size} != kept ${keptPacked.size}"
                    }
                    val maps = decision.strengthMaps
                    val flatMaps = maps?.let { list ->
                        require(list.size == keptPacked.size) {
                            "HDR+ strength maps ${list.size} != kept ${keptPacked.size}"
                        }
                        val cells = metering.mapCellsX * metering.mapCellsY
                        require(cells > 0 && list.all { it.size == cells }) {
                            "HDR+ strength maps must each hold ${metering.mapCellsX}x${metering.mapCellsY}"
                        }
                        FloatArray(list.size * cells) { i -> list[i / cells][i % cells] }
                    }
                    val rows = plan.stripRows(width, height, keptPacked.size, decision.highQuality)
                    val strips = HdrPlusStrips.windows(height, rows)
                    if (strips.size == 1) {
                        // The float[] is created natively after the merge's GPU memory is freed.
                        values = HdrPlusVulkan.mergeToArray(
                            handle, keptPacked, keptBlacks, keptWhites, decision.refIndex,
                            keptIsoTime, keptNeutrals, brackets, noiseSlope, noiseOffset, decision.strength, frameStrengths, flatMaps, tileSize, searchDistance,
                            decision.highQuality, width, height
                        )
                        gpuMs = HdrPlusVulkan.lastGpuMs(handle)
                    } else {
                        // rawr-style strip merge: each window reads row slices of the same frames (no copies).
                        Log.i(LOG_TAG, "HDR+ strip merge ${width}x$height: ${strips.size} windows of " +
                            "${strips.joinToString(",") { "${it.y0}+${it.rows}" }} rows (memory budget)")
                        var mw = 0
                        var mh = 0
                        if (flatMaps != null) {
                            mw = (width + HdrPlusAutoTuning.MAP_BLOCK_PX - 1) / HdrPlusAutoTuning.MAP_BLOCK_PX
                            mh = (height + HdrPlusAutoTuning.MAP_BLOCK_PX - 1) / HdrPlusAutoTuning.MAP_BLOCK_PX
                        }
                        values = FloatArray(width * height)
                        for (w in strips) {
                            val rowBytes = width * U16_BYTES.toInt()
                            val slices = Array(keptPacked.size) { k ->
                                val view = keptPacked[k].duplicate()
                                view.limit((w.y0 + w.rows) * rowBytes)
                                view.position(w.y0 * rowBytes)
                                view.slice().order(ByteOrder.nativeOrder())
                            }
                            val stripMaps = flatMaps?.let {
                                HdrPlusStrips.sliceMaps(it, keptPacked.size, mw, mh, w, HdrPlusAutoTuning.MAP_BLOCK_PX)
                            }
                            val part = HdrPlusVulkan.mergeToArray(
                                handle, slices, keptBlacks, keptWhites, decision.refIndex,
                                keptIsoTime, keptNeutrals, brackets, noiseSlope, noiseOffset, decision.strength, frameStrengths, stripMaps, tileSize, searchDistance,
                                decision.highQuality, width, w.rows
                            )
                            gpuMs += HdrPlusVulkan.lastGpuMs(handle)
                            HdrPlusStrips.write(values, width, w, part)
                        }
                    }
                    lastTimings = Timings((packedAt - t) / 1_000_000, gpuMs, 0)
                }
                val sensorCropX = first.layout.sensorOriginX + first.crop.left
                val sensorCropY = first.layout.sensorOriginY + first.crop.top
                lastMotion = metering
                lastDecision = decision
                Log.i(LOG_TAG, "HDR+ merge ${width}x$height N=${keptPacked.size}/${frames.size} " +
                    "ref=${decision.refIndex} " +
                    "gpu=${"%.1f".format(gpuMs)}ms " + (if (decision.motionGate) "motion gate" else "strength=${decision.strength}") +
                    (if (decision.highQuality) " HQ" else " fast"))
                Log.i(LOG_TAG, metering.logLine(frames.size))
                Log.i(LOG_TAG, decision.logLine(frames.size))
                keptCount = keptPacked.size
                UnpackedRawCfa(
                    width, height,
                    first.normalization.sensorPattern.shifted(sensorCropX, sensorCropY),
                    values, first.crop, sensorCropX, sensorCropY
                )
            } finally {
                packed.forEach { if (it !in borrowed) runCatching { HdrPlusVulkan.freeBuffer(it) } }
            }
            // Packed frames and the merge output are freed by the finally
            // above, so the balance check and done-sample below observe the
            // true post-merge state (sampling before it false-alarms every
            // merge, logcat 2026-10-12).
            MemoryLeakDiagnostics.hdrMerge()
            checkNativeBalance(nativeBefore, "merge")
            MemoryLeakDiagnostics.sample(
                "hdrplus-merge-done",
                extra = "N=$keptCount/${frames.size} ${width}x$height"
            )
            return result
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "HDR+ merge failed", failure)
            MemoryLeakDiagnostics.sample("hdrplus-merge-failed", extra = failure.javaClass.simpleName)
            return null
        } catch (oom: OutOfMemoryError) {
            Log.w(LOG_TAG, "HDR+ merge OOM", oom)
            MemoryLeakDiagnostics.sample("hdrplus-merge-failed", extra = "OOM")
            return null
        }
    }

    /**
     * Packed/output native buffers are freed by the merge finally-blocks, so the process-wide
     * outstanding total must be unchanged afterwards (merges are single-flight). Any delta is
     * a per-merge native leak, surfaced here instead of hiding inside the PSS trend.
     */
    private fun checkNativeBalance(before: Long, where: String) {
        val after = MemoryLeakDiagnostics.nativeBufferOutstandingBytes()
        if (after != before) {
            Log.w(LOG_TAG, "HDR+ native-buffer imbalance after $where: " +
                "before=${before / 1024 / 1024}MB after=${after / 1024 / 1024}MB")
        }
    }

    /**
     * Read-only metering over the packed buffers: per-pair difference +
     * local-motion scores plus per-frame brightness/texture, all bounded
     * (~48k samples per pair at 12 MP). Runs before the native call so
     * the auto brain can decide strength/path/frames/ref.
     */
    private fun meterMotion(
        frames: List<FrameInput>,
        packed: List<ByteBuffer>,
        blacks: FloatArray,
        whites: FloatArray,
        width: Int,
        height: Int,
        measureNoise: Boolean,
        /** Only the noise model is needed (motion gate): every frame is kept. */
        gateNoise: Boolean,
        refIndex: Int,
        prior: RawNoisePrior?
    ): HdrPlusMotionMeter.MotionSummary {
        val ranges = DoubleArray(frames.size) { i ->
            val blackMean = (blacks[i * 4] + blacks[i * 4 + 1] +
                blacks[i * 4 + 2] + blacks[i * 4 + 3]) / 4.0
            whites[i].toDouble() - blackMean
        }
        val stats = frames.indices.map { i ->
            HdrPlusMotionMeter.frameStats(
                packed[i], width, height, normalizationRange = ranges[i]
            )
        }
        val deltas = ArrayList<Double>(frames.size - 1)
        val hots = ArrayList<Double>(frames.size - 1)
        val prevTs = ArrayList<Long>(frames.size - 1)
        val currTs = ArrayList<Long>(frames.size - 1)
        val gyros = ArrayList<Double>(frames.size - 1)
        val ratios = ArrayList<DoubleArray>(frames.size - 1)
        val madDense = ArrayList<DoubleArray>(frames.size - 1)
        val texDense = ArrayList<DoubleArray>(frames.size - 1)
        // One native call per pair replaces the two Kotlin map passes
        // (bitwise identical, host-gated) and adds the dense maps; the
        // scratch is reused across pairs (overwritten every call).
        val nativeScratch = HdrPlusMeterNative.Scratch(width, height)
            .takeIf { HdrPlusMeterNative.available }
        if (nativeScratch == null) {
            Log.w(LOG_TAG, "HDR+ native meter unavailable, Kotlin fallback (strength maps off)")
        }
        for (i in 1 until frames.size) {
            deltas += HdrPlusMotionMeter.meanAbsDiffNormalized(
                packed[i - 1], packed[i], width * height,
                normalizationRange = ranges[i]
            )
            val native = nativeScratch?.let {
                HdrPlusMeterNative.meterPair(
                    packed[i - 1], packed[i], width, height, ranges[i],
                    HdrPlusAutoTuning.HOT_RATIO, it
                )
            }
            if (native != null) {
                hots += native.hot
                ratios += native.ratio
                madDense += native.madDense
                texDense += native.texDense
            } else {
                hots += HdrPlusMotionMeter.blockHotFraction(
                    packed[i - 1], packed[i], width, height,
                    normalizationRange = ranges[i],
                    hotRatio = HdrPlusAutoTuning.HOT_RATIO
                )
                HdrPlusMotionMeter.blockMismatchRatios(
                    packed[i - 1], packed[i], width, height,
                    normalizationRange = ranges[i]
                )?.let { ratios += it }
            }
            prevTs += frames[i - 1].timestampNanos
            currTs += frames[i].timestampNanos
            val gyro = frames[i].gyroRadiansPerSecond
            gyros += if (gyro.isFinite()) gyro.toDouble() else Double.NaN
        }
        // Ratio grids ride along only when every pair measured one (else
        // the map builder would mix resolutions); the brain treats a
        // partial set as missing and falls back to frame strengths.
        // Dense grids follow the same all-or-nothing discipline (the
        // danger term stays off unless every pair measured dense).
        val fullRatios = ratios.takeIf { it.size == frames.size - 1 } ?: emptyList()
        val fullMadDense = madDense.takeIf { it.size == frames.size - 1 } ?: emptyList()
        val fullTexDense = texDense.takeIf { it.size == frames.size - 1 } ?: emptyList()
        val (mapX, mapY) = if (fullRatios.isEmpty()) (0 to 0)
        else HdrPlusMotionMeter.mapCells(width, height)
        // Noise: one model for the burst (blind estimate over every frame,
        // refined by the learned per-device prior), then the noise each
        // frame is expected to show on the meter's own sample grids.
        fun black(i: Int) = FloatArray(4) { blacks[i * 4 + it] }
        val fitted = if (!measureNoise && !gateNoise) null else RawSceneNoise.fit(
            frames.indices.map { i -> RawSceneNoise.sample(packed[i], width, height, black(i), whites[i]) },
            prior,
            // quantization floor for b (bright bursts: the fit's intercept is not measurable, see RawSceneNoise.fit)
            (whites[0] - black(0).average()).let { r -> if (r > 0) 1.0 / (12.0 * r * r) else 0.0 }
        )
        val noise = fitted?.takeIf { measureNoise }
        val sigmas = if (noise == null) emptyList() else frames.indices.map { i ->
            RawSceneNoise.frameSigma(packed[i], width, height, black(i), ranges[i], noise)
        }
        val cellSigmas = if (noise == null || fullMadDense.isEmpty()) emptyList()
        else frames.indices.mapNotNull { i ->
            RawSceneNoise.cellSigma(packed[i], width, height, black(i), ranges[i], noise)
        }.takeIf { it.size == frames.size } ?: emptyList()
        if (fitted != null) Log.i(LOG_TAG, String.format(java.util.Locale.US,
            "HDR+ noise: a=%.3g b=%.3g bins=%d learnedPrior=%s", fitted.a, fitted.b, fitted.bins,
            if (prior == null) "none" else "offered"))
        return HdrPlusMotionMeter.summarize(
            deltas, prevTs, currTs, gyros, hots,
            stats.map { it.meanLevel }, stats.map { it.sharpness },
            fullRatios, mapX, mapY, fullMadDense, fullTexDense,
            noise, ranges[refIndex], sigmas, cellSigmas,
            if (noise == null) Double.NaN else RawSceneNoise.spatialNoiseReference(
                packed[refIndex], width, height, ranges[refIndex])
        ).copy(gateNoise = fitted.takeIf { gateNoise }, codeRange = ranges[refIndex])
    }

    /**
     * The learned per-device noise model (shared store with the RAW
     * stage and MFSR) as prior for the burst's own estimate. Null when the
     * source is unknown; the prior itself declines when untrained for the ISO.
     */
    private fun learnedPrior(source: RawNoiseModel.Source?): RawNoisePrior? {
        val path = source?.let { RawNoiseModel.storePath(RawNoiseModel.noiseDir(appContext), it) }
            ?: return null
        return RawNoisePrior { a, b, bins ->
            RawNoiseModel.combineNoise(path, source.iso.toFloat(), a.toFloat(), b.toFloat(), bins)
                ?.let { it[0].toDouble() to it[1].toDouble() }
        }
    }

    /**
     * Tight-packs the frame's crop as uint16 codes (native order) into a
     * malloc-backed native buffer ([HdrPlusVulkan.allocBuffer], freed by
     * the caller — never an ART direct buffer, which is charged to the
     * Java heap). Row strides are honored; no normalization is applied
     * (black/white travel separately, exactly like the upstream ring views).
     */
    /**
     * The frame itself when it already is the packed u16 crop the merge reads (unpacked RAW16 with tight rows over
     * the full width, the common case: Redmi 9 rowStride 8416 = 4208 x 2): a view from the crop's first row, no copy.
     * Every frame stays held (camera or staged buffer) until the merge returns, and the merge and metering only read,
     * so the 2 B/px copy per frame (~26 MB each at 13 MP) is dropped (PhotonCamera ESD4D reads its frames in place
     * the same way). Null = pack a copy as before.
     */
    private fun borrowFrame(frame: FrameInput): ByteBuffer? {
        val image = frame.image
        if (image != null && PackedRawFormat.ofInt(image.format) != null) return null
        if (frame.pixelsPacked != null) return null
        val source = frame.pixels ?: image?.planes?.singleOrNull()?.buffer ?: return null
        if (!source.isDirect) return null
        val layout = frame.layout
        val crop = frame.crop
        val rowBytes = crop.width * U16_BYTES.toInt()
        if (layout.pixelStride != U16_BYTES.toInt() || layout.rowStride != rowBytes || crop.left != 0) return null
        val first = source.position() + crop.top * layout.rowStride
        val end = first.toLong() + crop.height.toLong() * rowBytes
        if (end > source.limit()) return null
        val view = source.duplicate()
        view.limit(end.toInt())
        view.position(first)
        return view.slice().order(ByteOrder.nativeOrder())
    }

    private fun packFrame(frame: FrameInput, index: Int): ByteBuffer {
        val plane = frame.image?.planes?.single()
        val planeBuffer = frame.pixels ?: plane?.buffer
            ?: throw IllegalStateException("HDR+ frame $index has no pixels")
        val input = planeBuffer.duplicate().order(ByteOrder.nativeOrder())
        val dataOrigin = input.position()
        val layout = frame.layout
        val crop = frame.crop
        val packed = frame.pixelsPacked ?: frame.image?.let { PackedRawFormat.ofInt(it.format) }
        if (packed != null) {
            val packedRowStride = if (frame.pixelsPacked != null) packed.packedRowBytes(layout.width)
                else requireNotNull(plane).rowStride
            val out = HdrPlusVulkan.allocBuffer(crop.width.toLong() * crop.height * U16_BYTES)
            try {
                RawPackedUnpacker.unpackNativeCodes(input, layout.width, layout.height,
                    packedRowStride, packed, out, crop)
                return out
            } catch (failure: Throwable) {
                HdrPlusVulkan.freeBuffer(out)
                throw failure
            }
        }
        val lastIndex = dataOrigin +
            (crop.top + crop.height - 1).toLong() * layout.rowStride +
            (crop.left + crop.width - 1).toLong() * layout.pixelStride
        require(lastIndex + U16_BYTES <= input.limit().toLong()) {
            "HDR+ frame $index buffer is truncated for its stride and crop"
        }
        val out = HdrPlusVulkan.allocBuffer(crop.width.toLong() * crop.height * U16_BYTES)
            .order(ByteOrder.nativeOrder())
        if (layout.pixelStride == U16_BYTES.toInt()) {
            val rowBytes = crop.width * U16_BYTES.toInt()
            val firstByte = dataOrigin + crop.top * layout.rowStride +
                crop.left * layout.pixelStride
            if (layout.rowStride == rowBytes) {
                input.limit(firstByte + crop.height * rowBytes)
                input.position(firstByte)
                out.put(input)
            } else {
                for (y in 0 until crop.height) {
                    val rowStart = firstByte + y * layout.rowStride
                    input.limit(rowStart + rowBytes)
                    input.position(rowStart)
                    out.put(input)
                }
            }
        } else {
            for (y in 0 until crop.height) {
                val rowStart = dataOrigin + (crop.top + y) * layout.rowStride +
                    crop.left * layout.pixelStride
                for (x in 0 until crop.width) {
                    out.putShort(input.getShort(rowStart + x * layout.pixelStride))
                }
            }
        }
        out.rewind()
        return out
    }

    /**
     * Rotates the frame's camera2-order black levels so phase 0 sits at the
     * uploaded crop's (0,0): native indexes phases as (y&1)*2+(x&1) over
     * uploaded coordinates, while [RawNormalization.blackLevels] is in
     * sensor coordinates.
     */
    /**
     * Contiguous frame window (original indices) and path the memory budget allows. [budget] (null = unknown, no
     * limit) sizes the strip windows once the auto decision has fixed the path and frame count.
     */
    data class MemoryPlan(
        val window: IntRange, val forceFast: Boolean, val budget: Double? = null, val copiedShare: Double = 1.0
    ) {
        /** Peak bytes of a merge over [rows] of [height] rows (strips keep the full float output alive). */
        fun bytes(width: Int, height: Int, rows: Int, frames: Int, hq: Boolean): Double {
            val px = width.toDouble() * height
            val frac = rows.toDouble() / height
            return px * (frac * (if (hq) HQ_BYTES_PER_PX else FAST_BYTES_PER_PX) +
                frames * PER_FRAME_BYTES_PER_PX * copiedShare +
                (if (rows < height) STRIP_OUTPUT_BYTES_PER_PX else 0.0)) * MergeMemoryBudget.ESTIMATE_MARGIN
        }

        /** Window rows for the decided merge: the frame height when it fits whole (or the budget is unknown). */
        fun stripRows(width: Int, height: Int, frames: Int, hq: Boolean): Int {
            val b = budget ?: return height
            return HdrPlusStrips.fitRows(height, b) { bytes(width, height, it, frames, hq) }
                ?: minOf(height, HdrPlusStrips.MIN_ROWS)   // planned to fit at MIN_ROWS; best effort past that
        }
    }

    /**
     * Sizes the merge to what the device can hold right now. HDR+ has no
     * tiling: every byte below is live at the GPU peak, and on unified
     * memory it competes with the whole system — an unbounded 50 MP x8 HQ
     * merge (~5 GB) drove lmkd to kill launcher, SystemUI and then RawLens
     * (logcat 2026-11-12, RawLens RSS 3.3 GB at kill). The budget is the
     * measured headroom above the kernel's kill threshold, never a constant.
     * Degrades HQ -> fast, then trims frames around the reference; returns
     * null (caller's HDR+ ERROR path) if even a 2-frame fast merge won't fit.
     */
    private fun memoryPlan(
        width: Int, height: Int, frameCount: Int, refIndex: Int, settings: HdrPlusSettings,
        copiedShare: Double = 1.0
    ): MemoryPlan? {
        val budget = MergeMemoryBudget.mergeRunHeadroomBytes(appContext)?.toDouble()
            ?: return MemoryPlan(0 until frameCount, false)
        val probe = MemoryPlan(0 until frameCount, false, budget, copiedShare)
        // Smallest footprint of a path: whole frame, else the shortest strip window (rawr strip merge).
        fun bytes(n: Int, hq: Boolean): Double =
            minOf(probe.bytes(width, height, height, n, hq),
                probe.bytes(width, height, minOf(height, HdrPlusStrips.MIN_ROWS), n, hq))
        val wantsHq = if (settings.autoQuality) true else settings.highQuality
        // The requested path at full count (Fast requests were never checked before: a short phone skipped nothing).
        if (bytes(frameCount, wantsHq) <= budget) return probe
        // Fast at full count, else the largest count that fits.
        var n = frameCount
        while (n >= HdrPlusSettings.MIN_MERGE_FRAMES && bytes(n, false) > budget) n--
        val mb = MergeMemoryBudget::mb
        if (n < HdrPlusSettings.MIN_MERGE_FRAMES) {
            Log.e(LOG_TAG, "HDR+ skipped: ${width}x$height needs " +
                "${mb(bytes(HdrPlusSettings.MIN_MERGE_FRAMES, false))}MB, budget ${mb(budget)}MB " +
                "(${MergeMemoryBudget.describeSystem(appContext)})")
            return null
        }
        val start = (refIndex - n / 2).coerceIn(0, frameCount - n)
        Log.w(LOG_TAG, "HDR+ memory budget ${mb(budget)}MB: " +
            "${if (wantsHq) "HQ->fast, " else ""}frames $frameCount->$n " +
            "(est ${mb(bytes(n, false))}MB, HQ x$frameCount would need ${mb(bytes(frameCount, true))}MB)")
        return MemoryPlan(start until start + n, forceFast = wantsHq, budget = budget, copiedShare = copiedShare)
    }

    /** Runs the budgeted merge and maps its decision back to the caller's indices. */
    private fun mergeWithinBudget(
        plan: MemoryPlan, frames: List<FrameInput>, refIndex: Int, settings: HdrPlusSettings,
        tileSize: Int, searchDistance: Int,
        noiseSource: RawNoiseModel.Source?
    ): UnpackedRawCfa? {
        val offset = plan.window.first
        val sub = frames.subList(plan.window.first, plan.window.last + 1)
        val subSettings = if (plan.forceFast) settings.copy(highQuality = false, autoQuality = false)
        else settings
        val out = merge(sub, (refIndex - offset).coerceIn(sub.indices), subSettings, tileSize,
            searchDistance, noiseSource, planned = plan) ?: return null
        lastDecision = lastDecision?.let { d ->
            val outside = frames.indices.filter { it !in plan.window }
            d.copy(
                keepIndices = d.keepIndices.map { it + offset },
                droppedIndices = (d.droppedIndices.map { it + offset } + outside).sorted()
            )
        }
        // Pair deltas are indexed by the sub-window; drop rather than misattribute.
        lastMotion = null
        return out
    }

    /** 3 neutral values per frame, or null unless every frame has them. */
    private fun neutrals(frames: List<FrameInput>): FloatArray? {
        val values = frames.map { f ->
            f.neutral?.takeIf { n -> n.size == 3 && (0 until 3).all { n[it].isFinite() && n[it] > 0.0 } } ?: return null
        }
        return FloatArray(values.size * 3) { values[it / 3][it % 3].toFloat() }
    }

    private fun rotatedBlacks(frame: FrameInput, out: FloatArray, offset: Int) {
        val norm = frame.normalization
        val ox = frame.layout.sensorOriginX + frame.crop.left
        val oy = frame.layout.sensorOriginY + frame.crop.top
        out[offset] = norm.blackAt(ox, oy)
        out[offset + 1] = norm.blackAt(ox + 1, oy)
        out[offset + 2] = norm.blackAt(ox, oy + 1)
        out[offset + 3] = norm.blackAt(ox + 1, oy + 1)
    }

    companion object {
        private var offlineMerger: HdrPlusMerge? = null

        /** The one merger of all offline merges: each instance keeps its own Vulkan device until the app ends. */
        @Synchronized
        fun offline(context: Context): HdrPlusMerge =
            offlineMerger ?: HdrPlusMerge(context).also { offlineMerger = it }

        private const val LOG_TAG = "HdrPlusMerge"
        private const val U16_BYTES = 2L
        /** Upstream kMaxFrequencyFrames (align-store slots); spatial allows more. */
        const val MAX_NATIVE_FRAMES = 64
        /** Every exposure known, and at least two of them different. */
        internal fun isBracketed(frames: List<FrameInput>): Boolean {
            val light = frames.map { it.isoTime }
            return light.all { it > 0f && it.isFinite() } && light.max() - light.min() > 1e-6f * light.max()
        }

        // Peak bytes per CFA pixel of the merged window, everything native (hdrplus_run.cpp peak log, 194618 x8,
        // 2026-12-23: Fast 18.7, HQ 20.0 whole; 1152-row strip windows 18.6 / 20.3, brackets 20.7): two upload slots that also
        // receive the output, the reference and one companion on the GPU, pyramids and accumulator. Frames past the
        // slots stay in the camera buffers; the float[] is created after the GPU memory is freed.
        // per frame = packed u16 copy 2, only for frames not read in place ([borrowFrame], copiedShare);
        // strip merge: the full float[] output 4 stays alive across the windows.
        private const val FAST_BYTES_PER_PX = 19.0
        private const val HQ_BYTES_PER_PX = 21.0
        private const val PER_FRAME_BYTES_PER_PX = 2.0
        private const val STRIP_OUTPUT_BYTES_PER_PX = 4.0
    }
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import com.rawlens.srpipeline.SrpBridge
import java.nio.ByteBuffer

/**
 * The sharp merges' shared front and back: picks and orders the frames (sharpest first), runs MFSRv2
 * ([Mfsrv2Merge]) and shades the merged RGB. LK-R uses the same frame selection, shading and result.
 */
internal object MfsrMerge {
    /** One selected frame; its samples stay in the camera or staging buffer. */
    data class MfsrFrame(
        val frame: BufferedRawFrame,
        val metadata: RawFrameMetadata,
        val norm: RawNormalization
    )

    data class MfsrResult(
        /** Merged linear RGB in original sensor coordinates, top-down, NaN-free. */
        val rgb: ByteBuffer,
        val width: Int,
        val height: Int,
        val keptCount: Int,
        val mergeMs: Long,
        /** Sharpest frame's metadata (DNG tags + provenance). */
        val refMetadata: RawFrameMetadata,
        /**
         * Live reference result for the JPEG EXIF tail; null for offline
         * takes, which carry no Camera2 result (the no-result [JpegSaver]
         * overload covers that tail).
         */
        val refResult: android.hardware.camera2.CaptureResult?,
        val mergeDetails: String = "",
        /** MFSRv2 could not merge this burst, so LK-R v2 did: name and describe the photo as LK-R. */
        val lkrFallback: Boolean = false,
        /** LK-R HDR bracket: level of the sensor clip in [rgb] (reference units, > 1); 1 = normal merge. */
        val hdrWhite: Float = 1f,
        /** [HighlightNet] rebuilt the clipped channels: the develop must not fade bright pixels to white again. */
        val highlightsRebuilt: Boolean = false,
        /** Merged from an exposure bracket (LK-R HDR On / Auto that triggered): the DNG is 32-bit float. */
        val hdrBracket: Boolean = false,
        /** MFSRv2 CFA RAW: the merged Bayer frame; [rgb] is empty then. */
        val cfa: UnpackedRawCfa? = null
    ) {
        private val released = java.util.concurrent.atomic.AtomicBoolean(false)

        /**
         * Frees [rgb] (native memory, outside the Java heap). Call exactly
         * when the DNG/JPEG tail is done with it; later calls are no-ops.
         */
        fun release() {
            if (cfa == null && released.compareAndSet(false, true)) SrpBridge.nativeFreeDirect(rgb)
        }
    }

    /**
     * One offline input: a decoded `_BURST.craw` frame plus its unpacked
     * CFA. Mirrors [MfsrFrame] without the live [BufferedRawFrame].
     */
    class MfsrDecodedFrame(
        val source: OfflineBurstFrame,
        val width: Int,
        val height: Int,
        val pattern: BayerPattern,
        private val unpack: () -> UnpackedRawCfa,
        /** [BurstSharpness.measure] of this frame, taken while it was unpacked for the geometry. */
        val sharpness: Double = 0.0
    ) {
        /**
         * Unpacks the normalised CFA now (50 MB of floats at 12.5 MP). Not kept: holding every frame
         * unpacked OOM'd the 512 MB Java heap at 16 frames; the merge decodes one frame at a time.
         */
        fun cfa(): UnpackedRawCfa = unpack()
    }

    /**
     * Unpacks + normalises every frame (capture order) and plans the merge
     * via [BurstSharpness] (HDR+: reference = sharpest of the newest three
     * at full resolution; blurred frames dropped). Returns the frames in
     * merge order, reference first, or null when no frame is usable.
     */
    fun prepare(
        frames: List<BufferedRawFrame>,
        middleReference: Boolean = false,
        nativeSharpness: Boolean = false,
        metadataOf: (BufferedRawFrame) -> RawFrameMetadata
    ): List<MfsrFrame>? {
        if (frames.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        val usable = dropOutliers(describe(frames, metadataOf))
        if (usable.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        val refOrder = selectSharpest(usable, middleReference, nativeSharpness) ?: return null
        return refOrder.map { usable[it] }
    }

    /** Without the frames that show another scene ([BurstOutliers]); every frame when that cannot be told. */
    private fun dropOutliers(frames: List<MfsrFrame>): List<MfsrFrame> = try {
        val grids = java.util.stream.IntStream.range(0, frames.size).parallel().mapToObj { i ->
            val f = frames[i]
            val pattern = f.norm.sensorPattern
            BurstOutliers.grid(f.metadata.imageWidth, f.metadata.imageHeight,
                BooleanArray(4) { pattern.colorAt(it and 1, it shr 1) == CfaColor.GREEN },
                FloatArray(4) { f.norm.blackAt(it and 1, it shr 1) }, f.frame.view().rowReader())
        }.toArray { arrayOfNulls<BurstOutliers.Grid>(it) }.map { it!! }
        val kept = BurstOutliers.keep(grids, MfsrSettings.MIN_MERGE_FRAMES)
        if (kept.size < frames.size) Log.i(LOG_TAG, "burst frames of another scene dropped: ${frames.indices - kept.toSet()}")
        kept.map { frames[it] }
    } catch (failure: Exception) {
        Log.w(LOG_TAG, "whole-frame check failed, keeping every frame", failure)
        frames
    }

    /** Metadata + normalisation per frame, capture order; unusable frames are dropped (logged). */
    fun describe(frames: List<BufferedRawFrame>, metadataOf: (BufferedRawFrame) -> RawFrameMetadata): List<MfsrFrame> =
        frames.mapIndexedNotNull { index, frame ->
            try {
                val metadata = metadataOf(frame)
                val norm = metadata.normalizationOrNull() ?: return@mapIndexedNotNull null
                frame.view().buffer ?: return@mapIndexedNotNull null
                MfsrFrame(frame, metadata, norm)
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "mfsr prepare: frame $index unusable", failure)
                null
            }
        }

    /**
     * HDR+ reference + blur rejection ([BurstSharpness]) over frames in
     * capture order: full-resolution green-gradient sharpness straight
     * from each RAW16 plane (black-subtracted), reference = sharpest of
     * the newest three, blurred frames dropped. Returns merge order.
     */
    private fun selectSharpest(frames: List<MfsrFrame>, middleReference: Boolean, nativeSharpness: Boolean): List<Int>? {
        return try {
            // Frames scored in parallel (independent readers; order kept).
            val sharpness = java.util.stream.IntStream.range(0, frames.size).parallel()
                .mapToObj { sharpnessOf(frames[it], nativeSharpness) }
                .toArray { arrayOfNulls<Double>(it) }.map { it!! }
            val plan = BurstSharpness.plan(sharpness, MfsrSettings.MIN_MERGE_FRAMES, middleReference)
            logPlan("ZSL", frames.map { it.frame.timestampNanos }, sharpness, plan)
            plan.order
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "sharp selection failed, keeping capture order", failure)
            frames.indices.toList()
        }
    }

    private fun sharpnessOf(sharp: MfsrFrame, nativeSharpness: Boolean): Double {
        val plane = sharp.frame.view()
        val pixels = requireNotNull(plane.buffer) { "MFSR frame has no readable RAW plane" }
        val pattern = sharp.norm.sensorPattern
        val norm = sharp.norm
        if (nativeSharpness && plane.format == android.graphics.ImageFormat.RAW_SENSOR && plane.pixelStride == 2) {
            val score = LkrBridge.nativeSharpness(pixels.duplicate().also { it.rewind() },
                sharp.metadata.imageWidth, sharp.metadata.imageHeight, plane.rowStride / 2,
                dngCodesFor(pattern), norm.blackLevels.toFloatArray())
            if (score.isFinite()) return score
        }
        // Row path (RAW10/12/14 and RAW16 without the native scorer): same score as
        // BurstSharpness.measure, ~3 s -> well under 1 s for 5 x 12 MP RAW10 (OnePlus 13).
        val green = BooleanArray(4) { pattern.colorAt(it and 1, it shr 1) == CfaColor.GREEN }
        val black = FloatArray(4) { norm.blackAt(it and 1, it shr 1) }
        return BurstSharpness.measureRows(sharp.metadata.imageWidth, sharp.metadata.imageHeight, green, black, plane.rowReader())
    }

    private fun logPlan(label: String, timestamps: List<Long>, sharpness: List<Double>, plan: BurstSharpness.Plan) {
        val newest = timestamps.maxOrNull() ?: 0L
        val ref = plan.order.first()
        Log.i(LOG_TAG, "$label MFSR plan: ref=F$ref merge=${plan.order.size}/${sharpness.size} " +
            "rejected=${plan.rejected.map { "F$it" }} | " +
            sharpness.indices.joinToString(" ") { i ->
                "F$i(${(newest - timestamps[i]) / 1_000_000}ms)=${"%.4f".format(sharpness[i])}" +
                    when (i) { ref -> "*"; in plan.rejected -> "x"; else -> "" }
            })
    }

    /**
     * DNG-LibRaw code array for the physical layout. The DNG GRBG/GBRG
     * labels are transposed vs the camera2 names ([DngRead.flipToRggb]
     * GRBG [[1,2],[0,1]] is physically GBRG), so the mapping keys off
     * the RED cell position, which is unambiguous: R top-left identity,
     * top-right horizontal flip, bottom-left vertical flip, bottom-right
     * both. The DNG leg is self-consistent (proven by the green gates);
     * this only aligns the live adapter with it.
     */
    fun dngCodesFor(pattern: BayerPattern): IntArray {
        return when (pattern.cellOrdinals.indexOf(0)) {
            0 -> intArrayOf(0, 1, 1, 2)
            1 -> intArrayOf(1, 0, 2, 1)
            2 -> intArrayOf(1, 2, 0, 1)
            else -> intArrayOf(2, 1, 1, 0)
        }
    }

    /** White-balance gains (R, B) relative to green, or (1, 1) when the frame has no usable neutral. */
    internal fun wbGains(neutral: DoubleArray?): FloatArray {
        if (neutral == null || neutral.size < 3 || neutral.any { !(it > 0.0) || !it.isFinite() }) return floatArrayOf(1f, 1f)
        return floatArrayOf((neutral[1] / neutral[0]).toFloat(), (neutral[1] / neutral[2]).toFloat())
    }

    /** RAW buffer origin on the sensor and binning scale, for the shading map. */
    internal fun shadingGeometry(m: RawFrameMetadata, w: Int, h: Int): FloatArray {
        val (ox, oy) = RawPreDemosaicPipeline.shadingOrigin(m)
        return floatArrayOf(ox.toFloat(), oy.toFloat(), RawPreDemosaicPipeline.shadingScale(m, w, h))
    }

    /** [shadePixel] on one pixel (tests). */
    internal fun shadeForTest(r: Float, g: Float, b: Float, gR: Float, gG: Float, gB: Float, wb: FloatArray?, white: Float): FloatArray {
        val px = java.nio.FloatBuffer.wrap(floatArrayOf(r, g, b))
        shadePixel(px, 0, gR, gG, gB, wb, white)
        return floatArrayOf(px.get(0), px.get(1), px.get(2))
    }

    /** Merge's raw clip level (lkrl SolveParams::clip): its highlight neutralise starts at 0.85 of it. */
    internal const val HIGHLIGHT_CLIP = 0.98f

    /**
     * Shading gains for one interleaved pixel. With [wb] (LK-R), blown highlights stay white: the merge
     * neutralised them at G = 1, but shading gains above 1 push G over the DNG's [0, 1] clamp, which cuts
     * G and leaves R / B -> pink (also bright unblown pixels pushed over 1 by the gain). Same rule as
     * lkrl FinishLook: smoothstep(0.85, 1) of the brightest channel (before shading against the raw clip,
     * after it against the file's 1.0), blend to neutral at the wb-space luma, capped at min(wb) so the
     * clamped file stays neutral. [white] = the clip level of an HDR merge (all levels scale with it).
     */
    private fun shadePixel(rgb: java.nio.FloatBuffer, i: Int, gR: Float, gG: Float, gB: Float, wb: FloatArray?, white: Float = 1f) {
        val r0 = rgb.get(i); val g0 = rgb.get(i + 1); val b0 = rgb.get(i + 2)
        var r = r0 * gR; var g = g0 * gG; var b = b0 * gB
        if (wb != null) {
            val v = maxOf(maxOf(r0, g0, b0) / HIGHLIGHT_CLIP, maxOf(r, g, b)) / white
            var m = ((v - 0.85f) / 0.15f).coerceIn(0f, 1f)
            m = m * m * (3f - 2f * m)
            if (m > 0f) {
                val lum = minOf(0.25f * wb[0] * r + 0.5f * wb[1] * g + 0.25f * wb[2] * b, minOf(wb[0], wb[1], wb[2]) * white)
                r += m * (lum / wb[0] - r); g += m * (lum / wb[1] - g); b += m * (lum / wb[2] - b)
            }
        }
        rgb.put(i, r); rgb.put(i + 1, g); rgb.put(i + 2, b)
    }

    /**
     * Lens shading for a merge of a sensor sub-region (LK-R zoom): output
     * pixel (x, y) sits at sensor (x0 + (x + 0.5) * sx, y0 + (y + 0.5) * sy).
     */
    internal fun applyShadingMapped(
        rgb: java.nio.FloatBuffer, w: Int, h: Int, model: LensShadingModel,
        x0: Int, y0: Int, sx: Float, sy: Float, highlightWb: FloatArray? = null, white: Float = 1f
    ) {
        if (model.alreadyApplied) return
        // Gains depend on the sensor position only. At 2x (sx = sy = 0.5) a sensor pixel covers a
        // 2x2 output block, so one gain row is computed per distinct sensor row and reused along x
        // and down the block: 4x fewer map lookups, same values (1.4 s at 50 MP on the OnePlus 13,
        // 2026-12-09). Also LK-R zoom / 2x.
        val sxOf = IntArray(w) { x -> (x0 + (x + 0.5f) * sx).toInt() }
        ShardWorkers.forEachShard(h) { ya, yb ->
            val gR = FloatArray(w); val gG = FloatArray(w); val gB = FloatArray(w)
            val gains = model.RowGains(sxOf)   // map rows interpolated along x once per map cell (idea: RawLUX R1.0)
            var cachedSy = Int.MIN_VALUE
            for (y in ya until yb) {
                val syy = (y0 + (y + 0.5f) * sy).toInt()
                if (syy != cachedSy) {
                    gains.seek(syy)
                    var lastSx = Int.MIN_VALUE
                    for (x in 0 until w) {
                        val sxx = sxOf[x]
                        if (sxx == lastSx) {
                            gR[x] = gR[x - 1]; gG[x] = gG[x - 1]; gB[x] = gB[x - 1]
                            continue
                        }
                        gR[x] = gains.at(x, 0)
                        gG[x] = 0.5f * (gains.at(x, 1) + gains.at(x, 2))
                        gB[x] = gains.at(x, 3)
                        lastSx = sxx
                    }
                    cachedSy = syy
                }
                for (x in 0 until w) shadePixel(rgb, 3 * (y * w + x), gR[x], gG[x], gB[x], highlightWb, white)
            }
        }
    }

    /**
     * Merges frames in merge order (reference first) with MFSRv2. It never closes the frames, so when it cannot
     * merge this burst (memory, 32-bit phone, GPU error), [fallback] gets the same frames and no photo is lost.
     */
    fun merge(
        context: Context, ordered: List<MfsrFrame>, settings: MfsrSettings, fallback: () -> MfsrResult?
    ): MfsrResult? {
        val kept = ordered.take(MfsrSettings.MAX_MERGE_FRAMES)
        if (kept.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        return Mfsrv2Merge.merge(context, kept, settings) ?: asFallback(fallback)
    }

    /** Offline twin of [merge]; falls back to LK-R itself. */
    fun mergeDecoded(context: Context, ordered: List<MfsrDecodedFrame>, settings: MfsrSettings): MfsrResult? {
        val kept = ordered.take(MfsrSettings.MAX_MERGE_FRAMES)
        if (kept.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        return Mfsrv2Merge.mergeDecoded(context, kept, settings) ?: asFallback {
            LkrMerge.mergeDecoded(context, kept.map { it.source }, LkrMerge.Settings(tuning = LkrTuning.overrides(context)))
        }
    }

    private fun asFallback(merge: () -> MfsrResult?): MfsrResult? {
        Log.w(LOG_TAG, "MFSR v2 did not merge this burst; using LK-R v2")
        return merge()?.copy(lkrFallback = true)
    }

    /**
     * Offline prepare: unpacks decoded frames and plans the merge with the
     * same [BurstSharpness] rule as the live path.
     */
    fun prepareDecoded(frames: List<OfflineBurstFrame>, keepOrder: Boolean = false): List<MfsrDecodedFrame>? {
        if (frames.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        val unpacked = frames.mapIndexedNotNull { index, frame ->
            try {
                val layout = RawPlaneLayout(
                    frame.width, frame.height, frame.rowStride, 2, 0, 0
                )
                val unpack = { RawSensorUnpacker.unpackNormalized(frame.pixels.duplicate(), layout, frame.normalization) }
                // Unpack once here only for the geometry and to fail early on an unusable frame.
                val probe = unpack()
                val sharp = BurstSharpness.measure(probe.width, probe.height,
                    { x, y -> probe.pattern.colorAt(x + probe.sensorCropLeft, y + probe.sensorCropTop) == CfaColor.GREEN }
                ) { x, y -> probe.values[y * probe.width + x] }
                MfsrDecodedFrame(frame, probe.width, probe.height, probe.pattern, unpack, sharp)
            } catch (failure: Exception) {
                Log.w(LOG_TAG, "sharp offline prepare: frame $index unusable", failure)
                null
            }
        }
        if (unpacked.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        // keepOrder: frames already arrive in the live merge order (reference first).
        if (keepOrder) return unpacked
        val refOrder = selectSharpestDecoded(unpacked) ?: return null
        // Lens shading is applied to the merged RGB, so the merge sees raw sensor noise.
        return refOrder.map { unpacked[it] }
    }

    /** Offline twin of [selectSharpest] on unpacked (normalized) CFAs. */
    private fun selectSharpestDecoded(frames: List<MfsrDecodedFrame>): List<Int>? {
        return try {
            val inTime = frames.indices.sortedBy { frames[it].source.timestampNanos }
            val sharpness = inTime.map { i -> frames[i].sharpness }
            val plan = BurstSharpness.plan(sharpness, MfsrSettings.MIN_MERGE_FRAMES)
            logPlan("offline", inTime.map { frames[it].source.timestampNanos }, sharpness, plan)
            plan.order.map { inTime[it] }
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "sharp offline selection failed, keeping take order", failure)
            frames.indices.toList()
        }
    }

    private const val LOG_TAG = "MfsrMerge"
}

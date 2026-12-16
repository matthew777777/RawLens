// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.content.Context
import android.hardware.camera2.CaptureResult
import android.os.SystemClock
import com.rawlens.srpipeline.SrpBridge
import com.rawlens.srpipeline.stages.GreenNormalTile
import com.rawlens.srpipeline.stages.AlignGpu
import com.rawlens.srpipeline.stages.BurstConfig
import com.rawlens.srpipeline.stages.DngRead
import com.rawlens.srpipeline.stages.HotPixels
import com.rawlens.srpipeline.stages.TwoBandReconstruction
import com.rawlens.srpipeline.stages.KernelParams
import com.rawlens.srpipeline.stages.NoiseLutGen
import com.rawlens.srpipeline.stages.PipelineConfig
import com.rawlens.srpipeline.stages.SceneNoise
import com.rawlens.srpipeline.stages.RobustnessParams
import com.rawlens.srpipeline.stages.RtCaptureSharpen
import com.rawlens.srpipeline.stages.VulkanPipeline
import java.io.File
import java.nio.ByteBuffer

/**
 * ZSL sharp-merge orchestration: sharpest-first burst merge at native
 * sensor resolution through the shared SR engine (tools/merge/sr-pipeline,
 * scale 1) instead of the HDR+ merge. HDR+ files are pattern reference
 * only (shutter discipline, settings shape, DNG/JPEG tail); nothing
 * HDR+ merges here.
 *
 * Input frames are live ZSL buffers (sensor order);
 * the engine ingests RGGB float rows, so decode flips + normalises
 * exactly like the DNG path ([DngRead.flipToRggb] index maps,
 * per-plane `(v - black) / (white - black)`). Live frames have no DNG
 * twins, so the live-adapter gate is: capture with [MfsrSettings]
 * .keepSourceBurst, run the same frames through the desktop CLI, and
 * census the pair (same envelope class as the crop gate).
 *
 * Noise model (SceneNoise / withLearnedGreen): our own estimate from the
 * reference frame, with green from the learned per-device model when trained
 * (switch: MfsrSettings.learnedNoise); never the vendor NoiseProfile. It
 * drives GAT, SNR -> tile/kernel params,
 * the in-app NoiseLutGen robustness LUT.
 * Before the merge: static hot/dead pixels (HotPixels, C18). In the merge:
 * colour-difference accumulation (Z1, MfsrSettings.zipperFix). After it:
 * lens shading on the merged RGB (C19).
 */
internal object MfsrMerge {
    /** Bench hook (MergeMemoryDeviceTest): CPU block matcher for the mobile path (Halide aligner probe); null = GPU. */
    @Volatile internal var cpuMatcherForTest: ((java.nio.ByteBuffer, Int, Int) -> com.rawlens.srpipeline.stages.MobileCpuMatcher?)? = null


    /**
     * One selected frame. The unpacked CFA is deliberately NOT retained:
     * 8 full-res CFAs (50 MB each) exceed the 512 MB heap before the
     * engine allocates; unpack runs just in time inside the decode thunk
     * (one live CFA at a time), cf. the OOM this ordering fixes.
     */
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
        /** Merge kernels the MFSR engine actually used ("KernelNet" / "Wronski"); null for LK-R. */
        val mergeKernel: String? = null,
        /** LK-R HDR bracket: level of the sensor clip in [rgb] (reference units, > 1); 1 = normal merge. */
        val hdrWhite: Float = 1f,
        /** Merged from an exposure bracket (LK-R HDR On / Auto that triggered): the DNG is 32-bit float. */
        val hdrBracket: Boolean = false
    ) {
        private val released = java.util.concurrent.atomic.AtomicBoolean(false)

        /**
         * Frees [rgb] (native memory, outside the Java heap). Call exactly
         * when the DNG/JPEG tail is done with it; later calls are no-ops.
         */
        fun release() {
            if (released.compareAndSet(false, true)) SrpBridge.nativeFreeDirect(rgb)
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
        val usable = describe(frames, metadataOf)
        if (usable.size < MfsrSettings.MIN_MERGE_FRAMES) return null
        val refOrder = selectSharpest(usable, middleReference, nativeSharpness) ?: return null
        return refOrder.map { usable[it] }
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
     * Decodes one unpacked frame to the engine's RGGB float rows (same
     * flip index maps as [DngRead.flipToRggb]; values arrive normalised
     * in sensor coordinates and even dims preserve the black planes
     * across the flip, same as the DNG leg).
     */
    fun decodeRows(cfa: UnpackedRawCfa): Array<FloatArray> {
        val w = cfa.width
        val h = cfa.height
        require(w % 2 == 0 && h % 2 == 0) { "sharp merge needs even dimensions, got ${w}x$h" }
        // Single-alloc rows straight from the unpacked raster (same
        // index map as DngRead.flipToRggb): the old flat-flip-then-wrap
        // held three full-frame float arrays per decode (150 MB at
        // full-res), which OOM'd the on-device merge inside the very
        // first frame decode. Values-identical by construction.
        val pixels = cfa.values
        require(pixels.size == w * h) { "sharp merge: raster size mismatch" }
        val codes = dngCodesFor(cfa.pattern)
        return Array(h) { y ->
            FloatArray(w) { x -> pixels[flipSrcIndex(y * w + x, w, h, codes)] }
        }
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

    /**
     * Flat destination index → source index for the RGGB flip (same
     * index maps as DngRead.flipToRggb; values already normalised).
     * Shared by [decodeRows], [restoreSensorCoordinates], the noise mapping and the hot-pixel verifiers.
     */
    private fun flipSrcIndex(i: Int, w: Int, h: Int, cfa: IntArray): Int {
        // Identity RGGB.
        if (cfa[0] == 0 && cfa[1] == 1 && cfa[2] == 1 && cfa[3] == 2) return i
        // BGGR: flip both axes. GBRG: flip horizontal. GRBG: flip vertical.
        if (cfa[0] == 2 && cfa[1] == 1 && cfa[2] == 1 && cfa[3] == 0) {
            return (h - 1 - i / w) * w + (w - 1 - i % w)
        }
        if (cfa[0] == 1 && cfa[1] == 0 && cfa[2] == 2 && cfa[3] == 1) {
            return (i / w) * w + (w - 1 - i % w)
        }
        if (cfa[0] == 1 && cfa[1] == 2 && cfa[2] == 0 && cfa[3] == 1) {
            return (h - 1 - i / w) * w + (i % w)
        }
        throw IllegalArgumentException("sharp merge: unsupported CFA pattern ${cfa.toList()}")
    }

    /**
     * Noise model (S, O) per engine plane, in the engine's R, G1, B, G2 order
     * (RGGB-normalised raster from [decodeRows]: R (0,0), G1 (0,1), B (1,1),
     * G2 (1,0); the order BurstConfig / GAT / NoiseLutGen expect).
     *
     * Camera2 SENSOR_NOISE_PROFILE lists one (S, O) pair per CFA channel "in
     * the same order as channels listed for the CFA layout key"
     * (AOSP metadata_definitions.xml, android.sensor.noiseProfile), i.e.
     * row-major over the sensor's 2x2 cell. Each engine phase is mapped back to
     * its sensor phase with the same [flipSrcIndex] map [decodeRows] uses
     * (even dims keep parity), so pixels and noise can never disagree.
     * Previously the 8 values were read as R,G1,B,G2 directly: on a GRBG
     * sensor that swapped red and green-1 (R got G's slope, ~half).
     *
     * 6 values: 3 planes R, G, B (DNG CFAPlaneColor order, e.g. a
     * DngCreator NoiseProfile or a user override) -> R, G, B, G.
     * 2 values: one plane for all. Anything else: null.
     */
    internal fun engineNoiseAlphaBeta(noise: DoubleArray?, pattern: BayerPattern): Pair<DoubleArray, DoubleArray>? {
        if (noise == null) return null
        val sensorCell: IntArray = when (noise.size) {
            8 -> {
                val codes = dngCodesFor(pattern)
                // engine cells in R, G1, B, G2 order -> 2x2 row-major index -> sensor cell
                val cells = intArrayOf(0, 1, 3, 2).map { flipSrcIndex(it, 2, 2, codes) }.toIntArray()
                check(pattern.cellOrdinals[cells[0]] == CfaColor.RED.ordinal &&
                    pattern.cellOrdinals[cells[2]] == CfaColor.BLUE.ordinal) {
                    "noise mapping: engine R/B do not land on sensor R/B for $pattern"
                }
                cells
            }
            6 -> intArrayOf(0, 1, 2, 1)
            2 -> intArrayOf(0, 0, 0, 0)
            else -> return null
        }
        if (noise.any { !it.isFinite() } || (0 until noise.size / 2).any { noise[2 * it] <= 0.0 }) return null
        return DoubleArray(4) { noise[2 * sensorCell[it]] } to DoubleArray(4) { noise[2 * sensorCell[it] + 1] }
    }

    /**
     * Learned per-device model (green a, b at this ISO; [learned] = predictNoise
     * output) as the level, the Camera2 profile ([profile], engine R,G1,B,G2) as
     * the per-channel shape: each plane keeps its profile ratio to the mean green.
     * The model is learned from green sites only (noise_estimate.h), so it
     * cannot say R/B on its own. No profile: green values for all planes.
     * Null when there is no learned model.
     */
    internal fun withLearnedGreen(
        profile: Pair<DoubleArray, DoubleArray>?, learned: FloatArray?
    ): Pair<DoubleArray, DoubleArray>? {
        if (learned == null || learned.size < 2 || !(learned[0] > 0f) || !(learned[1] >= 0f)) return null
        val aG = learned[0].toDouble(); val bG = learned[1].toDouble()
        if (profile == null) return DoubleArray(4) { aG } to DoubleArray(4) { bG }
        val (pa, pb) = profile
        val paG = (pa[1] + pa[3]) / 2; val pbG = (pb[1] + pb[3]) / 2
        val alpha = DoubleArray(4) { if (paG > 0) aG * pa[it] / paG else aG }
        val beta = DoubleArray(4) { if (pbG > 0) bG * pb[it] / pbG else bG }
        return alpha to beta
    }

    /**
     * Reads one live frame's raw plane at engine-rows coordinates (same flip
     * map as [decodeRows]), black-subtracted and normalised. Point reads only,
     * for HotPixels.confirm before the frame is decoded (no extra full decode).
     */
    private fun liveVerifier(sharp: MfsrFrame, w: Int, h: Int): (Int, Int) -> Float {
        // Point reads: the row-cached reader unpacked a whole 4096-px row on almost every read here
        // (y-2..y+2 evict its two-row cache) -> 4.2 s at ISO 6400 on the OnePlus 13 (2026-12-09).
        val codeAt = sharp.frame.view().pointReader()
        val norm = sharp.norm
        val codes = dngCodesFor(norm.sensorPattern)
        return { y, x ->
            val src = flipSrcIndex(y * w + x, w, h, codes)
            val sx = src % w; val sy = src / w
            val black = norm.blackAt(sx, sy)
            (codeAt(sx, sy) - black) / (norm.whiteLevel - black)
        }
    }

    /**
     * White-balance gains (1/neutral R, 1/neutral B, relative to G) for the Z1
     * colour-difference merge, or (1, 1) when the frame has no usable neutral
     * (the fix still removes the zipper; neutral just is not exactly 0).
     */
    internal fun zipperWb(neutral: DoubleArray?): FloatArray {
        if (neutral == null || neutral.size < 3 || neutral.any { !(it > 0.0) || !it.isFinite() }) return floatArrayOf(1f, 1f)
        return floatArrayOf((neutral[1] / neutral[0]).toFloat(), (neutral[1] / neutral[2]).toFloat())
    }

    /**
     * C19: lens shading on the merged RGB (sensor coordinates, interleaved,
     * top-down): R x gain(R), G x mean(gain(G even), gain(G odd)), B x
     * gain(B), same LensShadingModel.gainAt the still path uses. Identity
     * when the map is already applied.
     */
    /** [runEngine] shadingGeo: RAW buffer origin on the sensor and binning scale for the shading map. */
    internal fun shadingGeometry(m: RawFrameMetadata, w: Int, h: Int): FloatArray {
        val (ox, oy) = RawPreDemosaicPipeline.shadingOrigin(m)
        return floatArrayOf(ox.toFloat(), oy.toFloat(), RawPreDemosaicPipeline.shadingScale(m, w, h))
    }

    internal fun applyShadingAfterMerge(
        rgb: java.nio.FloatBuffer, w: Int, h: Int, model: LensShadingModel, scale: Int = 1,
        highlightWb: FloatArray? = null, white: Float = 1f, originX: Int = 0, originY: Int = 0
    ) {
        if (model.alreadyApplied) return
        ShardWorkers.forEachShard(h) { y0, y1 ->
            for (y in y0 until y1) for (x in 0 until w) {
                val i = 3 * (y * w + x)
                // 2x output: the map is in sensor pixels, sample it at the source position.
                val sx = originX + x / scale
                val sy = originY + y / scale
                val gG = 0.5f * (model.gainAt(sx, sy, CfaColor.GREEN, 0) + model.gainAt(sx, sy, CfaColor.GREEN, 1))
                shadePixel(rgb, i, model.gainAt(sx, sy, CfaColor.RED), gG, model.gainAt(sx, sy, CfaColor.BLUE), highlightWb, white)
            }
        }
    }

    /** [shadePixel] on one pixel (tests). */
    internal fun shadeForTest(r: Float, g: Float, b: Float, gR: Float, gG: Float, gB: Float, wb: FloatArray?, white: Float): FloatArray {
        val px = java.nio.FloatBuffer.wrap(floatArrayOf(r, g, b))
        shadePixel(px, 0, gR, gG, gB, wb, white)
        return floatArrayOf(px.get(0), px.get(1), px.get(2))
    }

    /** Merge's raw clip level (lkrl SolveParams::clip): its highlight neutralise starts at 0.85 of it. */
    private const val HIGHLIGHT_CLIP = 0.98f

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
            var cachedSy = Int.MIN_VALUE
            for (y in ya until yb) {
                val syy = (y0 + (y + 0.5f) * sy).toInt()
                if (syy != cachedSy) {
                    var lastSx = Int.MIN_VALUE
                    for (x in 0 until w) {
                        val sxx = sxOf[x]
                        if (sxx == lastSx) {
                            gR[x] = gR[x - 1]; gG[x] = gG[x - 1]; gB[x] = gB[x - 1]
                            continue
                        }
                        gR[x] = model.gainAt(sxx, syy, CfaColor.RED)
                        gG[x] = 0.5f * (model.gainAt(sxx, syy, CfaColor.GREEN, 0) + model.gainAt(sxx, syy, CfaColor.GREEN, 1))
                        gB[x] = model.gainAt(sxx, syy, CfaColor.BLUE)
                        lastSx = sxx
                    }
                    cachedSy = syy
                }
                for (x in 0 until w) shadePixel(rgb, 3 * (y * w + x), gR[x], gG[x], gB[x], highlightWb, white)
            }
        }
    }

    /**
     * [VulkanPipeline.nanToBlack] (a NaN channel blacks its whole pixel) followed by
     * [restoreSensorCoordinates], fused into one pass over row pairs on all cores. The RGGB
     * flips map row y to row y or h-1-y (and reverse x or not), so each worker owns a pair of
     * rows and nothing else touches them. Identical output.
     */
    internal fun cleanAndRestoreSensorCoordinates(rgb: java.nio.FloatBuffer, w: Int, h: Int, pattern: BayerPattern) {
        require(rgb.capacity() == w * h * 3)
        val codes = dngCodesFor(pattern)
        val flipY = flipSrcIndex(0, w, h, codes) / w != 0
        val flipX = flipSrcIndex(0, w, h, codes) % w != 0
        val rowLen = 3 * w
        val pairs = if (flipY) (h + 1) / 2 else h
        ShardWorkers.forEachShard(pairs) { p0, p1 ->
            val view = rgb.duplicate()
            val a = FloatArray(rowLen)
            val b = FloatArray(rowLen)
            fun read(y: Int, into: FloatArray) { view.position(y * rowLen); view.get(into, 0, rowLen) }
            fun write(y: Int, from: FloatArray) { view.position(y * rowLen); view.put(from, 0, rowLen) }
            fun clean(row: FloatArray) {
                var i = 0
                while (i < rowLen) {
                    if (row[i].isNaN() || row[i + 1].isNaN() || row[i + 2].isNaN()) { row[i] = 0f; row[i + 1] = 0f; row[i + 2] = 0f }
                    i += 3
                }
            }
            fun reverse(row: FloatArray) {
                var l = 0; var r = w - 1
                while (l < r) {
                    for (c in 0..2) { val t = row[3 * l + c]; row[3 * l + c] = row[3 * r + c]; row[3 * r + c] = t }
                    l++; r--
                }
            }
            for (p in p0 until p1) {
                val y = p
                val partner = if (flipY) h - 1 - y else y
                read(y, a); clean(a); if (flipX) reverse(a)
                if (partner == y) { write(y, a); continue }
                read(partner, b); clean(b); if (flipX) reverse(b)
                write(partner, a); write(y, b)
            }
        }
        rgb.rewind()
    }

    /** Undo decodeRows' spatial permutation on interleaved RGB, in place. */
    internal fun restoreSensorCoordinates(rgb: java.nio.FloatBuffer, w: Int, h: Int, pattern: BayerPattern) {
        require(rgb.capacity() == w * h * 3)
        val codes = dngCodesFor(pattern)
        for (dst in 0 until w * h) {
            val src = flipSrcIndex(dst, w, h, codes)
            if (src <= dst) continue
            for (channel in 0..2) {
                val a = dst * 3 + channel
                val b = src * 3 + channel
                val value = rgb.get(a)
                rgb.put(a, rgb.get(b))
                rgb.put(b, value)
            }
        }
        rgb.rewind()
    }


    /**
     * Merges sharpest-first frames at native resolution (scale 1) and
     * returns linear RGB. Decode thunks run just in time inside the
     * engine (one live frame at a time under memoryTight), mirroring
     * the CLI's decode-then-release discipline.
     */
    fun merge(
        context: Context,
        ordered: List<MfsrFrame>,
        settings: MfsrSettings,
        /** Runs when the engine failed before reading any frame (inputs still open). */
        fallback: (() -> MfsrResult?)? = null
    ): MfsrResult? {
        val count = minOf(ordered.size, MfsrSettings.MAX_MERGE_FRAMES)
        if (count < MfsrSettings.MIN_MERGE_FRAMES) return null
        val kept = ordered.take(count)
        val w = kept[0].metadata.imageWidth
        val h = kept[0].metadata.imageHeight
        if (kept.any { it.metadata.imageWidth != w || it.metadata.imageHeight != h }) {
            Log.w(LOG_TAG, "mfsr merge: mixed frame geometries, aborting")
            return null
        }
        // Just-in-time unpack inside the engine thunks (one live CFA at
        // a time): retaining all unpacked CFAs OOMs the 512 MB heap at
        // full-res before the engine allocates. Each thunk also releases
        // its source image and (via decodeSharp) applies that frame's
        // lens-shading map; post-merge reads need no Image.
        val shadingMaps = kept.count {
            it.metadata.lensShadingMap != null && !it.metadata.lensShadingAlreadyApplied
        }
        Log.i(LOG_TAG, "sharp merge lens shading: $shadingMaps/${kept.size} frames carry an unapplied map")
        //
        // Each source image is released right after its bytes are
        // unpacked: keeping all 8 RAW16 Images open pins ~200 MB of
        // registered native allocation against the same 512 MB ART
        // ceiling the engine allocates from, which OOM'd the on-device
        // merge inside the align loop. Registry-safe: release() marks
        // camera-released (the native close defers while a borrower
        // still holds the frame) and late duplicates no-op via the
        // completed set, so the job-finally release stays safe.
        // Post-merge code reads only merged.rgb + metadata/result, and
        // the kept source burst (when enabled) is already on disk
        // before merge runs — no post-merge Image reads exist.
        val consumed = java.util.concurrent.atomic.AtomicBoolean(false)
        val engine = runEngine(
            context, kept.map { sharp ->
                {
                    consumed.set(true)
                    decodeSharp(sharp).also {
                        RawImageOwnership.release(sharp.frame.image)
                    }
                }
            }, w, h,
            kept[0].metadata.noiseProfile?.toDoubleArray(), settings,
            kept[0].norm.sensorPattern, RawNoiseModel.Source.of(kept[0].metadata),
            kept[0].metadata.neutralColorPoint?.toDoubleArray(),
            RawPreDemosaicPipeline.lensShadingModel(kept[0].metadata),
            kept.drop(1).take(2).map { liveVerifier(it, w, h) },
            exposureGains(kept.map { it.metadata.exposureTimeNanos to it.metadata.sensitivityIso }),
            shadingGeometry(kept[0].metadata, w, h)
        ) ?: return if (!consumed.get() && fallback != null) fallback() else null
        return MfsrResult(engine.rgb, engine.width, engine.height, count,
            engine.mergeMs, kept[0].metadata, kept[0].frame.result, mergeKernel = engine.kernel)
    }

    /**
     * Offline merge over decoded takes: same engine as [merge], reference
     * metadata from the sharpest decoded frame, no Camera2 result.
     */
    fun mergeDecoded(
        context: Context,
        ordered: List<MfsrDecodedFrame>,
        settings: MfsrSettings
    ): MfsrResult? {
        val count = minOf(ordered.size, MfsrSettings.MAX_MERGE_FRAMES)
        if (count < MfsrSettings.MIN_MERGE_FRAMES) return null
        val kept = ordered.take(count)
        val w = kept[0].width
        val h = kept[0].height
        val engine = runEngine(
            context, kept.map { decoded -> { decodeRows(decoded.cfa()) } }, w, h,
            kept[0].source.metadata.noiseProfile?.toDoubleArray(), settings,
            kept[0].pattern, RawNoiseModel.Source.of(kept[0].source.metadata),
            kept[0].source.metadata.neutralColorPoint?.toDoubleArray(),
            RawPreDemosaicPipeline.lensShadingModel(kept[0].source.metadata),
            kept.drop(1).take(2).map { decoded ->
                val codes = dngCodesFor(decoded.pattern)
                val v = decoded.cfa().values
                val f: (Int, Int) -> Float = { y, x -> v[flipSrcIndex(y * w + x, w, h, codes)] }
                f
            },
            exposureGains(kept.map { it.source.exposureNanos to it.source.sensitivityIso }),
            shadingGeometry(kept[0].source.metadata, w, h)
        ) ?: return null
        return MfsrResult(engine.rgb, engine.width, engine.height, count,
            engine.mergeMs, kept[0].source.metadata, null, mergeKernel = engine.kernel)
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
        val ordered = refOrder.map { unpacked[it] }
        // C19: no lens shading here any more; it is applied to the merged
        // RGB (applyShadingAfterMerge), so the merge sees raw sensor noise.
        return ordered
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

    private data class EngineOut(
        val rgb: ByteBuffer,
        val width: Int,
        val height: Int,
        val mergeMs: Long,
        val kernel: String
    )

    /**
     * Unpacks + decodes one live frame to the engine's RGGB float rows.
     * Runs inside the decode thunk (one live CFA at a time, dead on
     * return), never retained across frames.
     */
    fun decodeSharp(sharp: MfsrFrame): Array<FloatArray> {
        val plane = sharp.frame.view()
        val pixels = requireNotNull(plane.buffer) { "MFSR frame has no readable RAW plane" }
        val packed = PackedRawFormat.ofInt(plane.format)
        val cfa = if (packed == null) {
            RawSensorUnpacker.unpackNormalized(pixels.duplicate(),
                RawPlaneLayout(plane.width, plane.height, plane.rowStride, plane.pixelStride), sharp.norm)
        } else {
            val decoded = plane.unpackPackedForMerge(packed)
            try {
                RawSensorUnpacker.unpackNormalized(decoded,
                    RawPlaneLayout(plane.width, plane.height, plane.width * 2, 2), sharp.norm)
            } finally {
                SrpBridge.nativeFreeDirect(decoded)
            }
        }
        // C19: lens shading is NOT applied per frame any more. Gains up to
        // 4x+ in the corners scaled noise variance by gain^2 while GAT, SNR
        // and the robustness LUT assumed raw sensor noise (corner frames got
        // rejected as "motion"). HDR+ (Hasinoff et al. 2016) merges raw and
        // shades in finishing; applyShadingAfterMerge does the same on the
        // merged RGB (the vignetting is still removed from both outputs).
        return decodeRows(cfa)
    }

    /**
     * Shared SR engine: native-resolution scale-1 merge over decode
     * thunks. Called by [merge] (live) and [mergeDecoded] (offline)
     * alike; thunks decode just in time (one live frame at a time under
     * memoryTight), mirroring the CLI's decode-then-release discipline.
     */
    /**
     * Gains that bring each comparison (frames 1..) to the reference's exposure (frame 0), exposure = time x ISO:
     * an AE step or a longer frame mid-burst otherwise misaligns (a 4x brighter frame's flow is garbage) and is
     * rejected. Null when every frame has the same exposure or any frame lacks the metadata.
     */
    internal fun exposureGains(exposures: List<Pair<Long?, Int?>>): FloatArray? {
        val e = exposures.map { (t, iso) -> if (t == null || iso == null || t <= 0L || iso <= 0) return null else t.toDouble() * iso }
        val gains = FloatArray(e.size - 1) { (e[0] / e[it + 1]).toFloat() }
        if (gains.none { kotlin.math.abs(it - 1f) > 1e-3f }) return null
        Log.i(LOG_TAG, "mfsr exposure gains to the reference: ${gains.joinToString { "%.3f".format(it) }}")
        return gains
    }

    private fun runEngine(
        context: Context,
        decoders: List<() -> Array<FloatArray>>,
        w: Int,
        h: Int,
        noise: DoubleArray?,
        settings: MfsrSettings,
        pattern: BayerPattern,
        noiseSource: RawNoiseModel.Source?,
        /** Reference AsShotNeutral (R, G, B) for the Z1 colour-difference merge. */
        neutral: DoubleArray?,
        /** Reference lens-shading model, applied to the merged RGB (C19). */
        shading: LensShadingModel?,
        /** Value accessors (engine rows coordinates, normalised) of two more frames, for HotPixels.confirm. */
        verifiers: List<(Int, Int) -> Float> = emptyList(),
        /** Per-comparison gain to the reference's exposure ([exposureGains]); null = all frames at one exposure. */
        exposureGains: FloatArray? = null,
        /** RAW buffer -> sensor for [shading]: origin x, y and binning scale ([shadingGeometry]). */
        shadingGeo: FloatArray = floatArrayOf(0f, 0f, 1f)
    ): EngineOut? {
        val count = decoders.size
        // MFSR resolution (viewfinder round button, like LK-R): 2x super-resolution
        // (12.5 -> 50 MP) instead of the sensor grid.
        var scale = if (settings.mfsrFullRes) 2 else 1
        // 2x needs ~4x the output buffers (POCO F7 12 MP: ~2.5 GB). Drop to the sensor grid
        // rather than saving nothing when only 1x fits.
        if (scale == 2 && planMemory(context, w, h, 2, rexturation = false, greenFit = settings.useGreenFit, lowMemoryOk = !settings.halideAlign) == null) {
            Log.w(LOG_TAG, "sharp merge: 2x does not fit memory, merging at 1x")
            scale = 1
        }
        val outW = w * scale
        val outH = h * scale
        // MFSR Lab (Settings -> Merge): code defaults + the user's overrides.
        val tuning = MfsrTuning.resolve(context)
        val memoryPlan = planMemory(context, w, h, scale, settings.rexturation && scale == 1, settings.useGreenFit,
            lowMemoryOk = !settings.halideAlign) ?: return null
        try {
            SrpBridge.loadLibrary()
        } catch (e: UnsatisfiedLinkError) {
            Log.w(LOG_TAG, "sharp merge: libsrpipeline.so unavailable: ${e.message}")
            return null
        }
        val handle = SrpBridge.nativeCreate()
        if (handle == 0L) {
            Log.w(LOG_TAG, "sharp merge: no Vulkan compute device")
            return null
        }
        // Output-sized buffers (12 B per output pixel) past maxStorageBufferRange: buffer device address, else
        // (Adreno 730 ASUS AI2202, driver 0615: 139 MiB > 128 MiB) MobileMerge's flat output images, whose
        // rows of up to maxImageDimension2D texels must hold them. Past that, fail here, before the first
        // decoder releases its frame, so the caller can fall back.
        val outBytes = 12L * (w.toLong() * scale) * (h.toLong() * scale)
        val maxDim = SrpBridge.nativeMaxImageDim(handle).toLong()
        if (outBytes > SrpBridge.nativeMaxStorageRange(handle) && !SrpBridge.nativeHasBda(handle) && outBytes / 4 > maxDim * maxDim) {
            Log.w(LOG_TAG, "sharp merge: ${outBytes shr 20} MiB output exceeds maxStorageBufferRange " +
                "(${SrpBridge.nativeMaxStorageRange(handle) shr 20} MiB) and $maxDim x $maxDim images without buffer device address")
            SrpBridge.nativeDestroy(handle)
            return null
        }
        var nativeOut: ByteBuffer? = null
        var greenFit: GreenNormalTile? = null
        try {
            // Same recipe as the desktop CLI / crop gate (BurstConfig SNR
            // scan sizes the tiles); scale 1 keeps the source grid.
            // First thunk decodes now (reference rows); the rest decode
            // just in time inside the engine, one frame at a time.
            val first = decoders[0]()
            // C18: static hot/dead pixels (HotPixels: darktable hotpixels rule,
            // confirmed at the same position in two more frames so moving
            // point lights survive), replaced in every frame before merging.
            val defects = if (verifiers.size < 2) IntArray(0) else {
                val t0 = SystemClock.elapsedRealtime()
                val cands = HotPixels.candidates(first)
                val t1 = SystemClock.elapsedRealtime()
                HotPixels.confirm(cands, h, w, verifiers.take(2)).also {
                    Log.i(LOG_TAG, "sharp merge defects: ${it.size} confirmed of ${cands.size} candidates " +
                        "(scan ${t1 - t0} ms, confirm ${SystemClock.elapsedRealtime() - t1} ms)")
                }
            }
            HotPixels.correct(first, defects)
            val twoBand = settings.twoBand && settings.zipperFix
            val opticsRadius = if (twoBand || settings.rtSharpen) {
                runCatching { RtCaptureSharpen.autoRadiusBayer(first) }.getOrDefault(Float.NaN)
            } else Float.NaN
            // Noise model: never the vendor NoiseProfile (owner rule). Our own
            // estimate from the reference frame (SceneNoise: same-CFA Haar
            // MADs per brightness bin, Poisson-Gaussian fit, all four planes);
            // the learned per-device model replaces green when trained, with
            // R/B scaled by the estimate's own ratios.
            val estimated = try { SceneNoise.estimate(first) } catch (e: IllegalArgumentException) {
                Log.w(LOG_TAG, "sharp merge: scene noise estimate failed: ${e.message}"); null
            }
            val learned = if (!settings.learnedNoise || noiseSource == null) null else
                RawNoiseModel.storePath(RawNoiseModel.noiseDir(context), noiseSource)
                    ?.let { RawNoiseModel.predictNoise(it, noiseSource.iso.toFloat()) }
            val (alpha, beta) = withLearnedGreen(estimated, learned)
                ?: estimated
                ?: (DoubleArray(4) { 1e-4 } to DoubleArray(4) { 1e-6 }).also {
                    Log.w(LOG_TAG, "sharp merge: no noise estimate, using constant fallback")
                }
            Log.i(LOG_TAG, "sharp merge noise: source=%s alpha=%s beta=%s".format(
                when {
                    learned != null && estimated != null -> "learned green(samples=${learned[2].toInt()} isos=${learned[3].toInt()}) + estimated R/B ratios"
                    learned != null -> "learned(samples=${learned[2].toInt()} isos=${learned[3].toInt()})"
                    estimated != null -> if (settings.learnedNoise) "estimated (model untrained)" else "estimated (learned off)"
                    else -> "fallback"
                },
                alpha.joinToString(",") { "%.3g".format(it) }, beta.joinToString(",") { "%.3g".format(it) }))
            val snr = BurstConfig.estimateSnr(first, alpha, beta)
            val fin = BurstConfig.finalize(snr)
            val alignV2 = BuildConfig.MFSR_ALIGNMENT_CHECK
            val levels = if (alignV2) BurstConfig.alignV2Levels(fin.tileSize, h, w)
                else BurstConfig.AlignLevels(listOf(1, 2, 4, 4), fin.tileSizes, List(4) { if (it == 0) 1 else 4 })
            BurstConfig.sanitize(scale.toFloat(), fin.tileSize, levels.factors, levels.tileSizes, h, w)
            // Robustness noise correction (Wronski 2019 Sec. 5.2.1): the
            // Monte Carlo noise LUT for our noise model, simulated and cached
            // per (alpha, beta) (NoiseLutGen); failure falls back to
            // uncorrected robustness.
            val curves = try {
                val t0 = SystemClock.elapsedRealtime()
                NoiseLutGen.cached(File(context.cacheDir, "noise_lut"), alpha, beta).also {
                    Log.i(LOG_TAG, "sharp merge: noise LUT ready in ${SystemClock.elapsedRealtime() - t0} ms")
                }
            } catch (e: Exception) {
                Log.w(LOG_TAG, "sharp merge: noise LUT failed, correction off: ${e.message}")
                null
            }
            val config = PipelineConfig(
                scale = scale.toFloat(), bayer = true, factors = levels.factors, tileSizes = levels.tileSizes,
                searchRadii = levels.searchRadii, alignV2 = alignV2,
                // Halide CPU tile aligner when enabled (srpipeline.halide=1, arm64); GPU alignment otherwise.
                mobileCpuMatcher = cpuMatcherForTest ?: run {
                    System.setProperty("srpipeline.halide", if (settings.halideAlign) "1" else "0")
                    com.rawlens.srpipeline.stages.HalideAligner.factoryOrNull()
                },
                // Mobile grey for alignment (perf 2026-11-14): half-band FIR,
                // known-truth flow error <= the IPOL FFT grey, ~8x cheaper on Mali.
                greyMethod = "FIR7",
                // SNR-tuned Wronski kernel params (update_snr_config) times the
                // MFSR Lab multipliers; kMin 0.64 default = the C26 checker fix.
                kernelParams = tuning.kernelParams(fin, scale.toFloat(), decoders.size),
                greenKernel = tuning.greenKernel(scale.toFloat()),
                kernelPreprocessing = "gat",
                kernelAlpha = FloatArray(4) { alpha[it].toFloat() },
                kernelBeta = FloatArray(4) { beta[it].toFloat() },
                robustnessParams = tuning.robustnessParams(haveNoiseLut = curves != null, s3 = settings.s3),
                robustnessEnabled = true,
                sigmaSqCurve = curves?.sigmaSq ?: floatArrayOf(0f, 0f),
                dSqCurve = curves?.dSq ?: floatArrayOf(0f, 0f),
                memoryTight = true,
                lowMemory = memoryPlan.lowMemory,
                colourDiff = if (!settings.zipperFix) null else zipperWb(neutral),
                // 2x zipper fix: R/B colour differences get a wider kernel than green.
                chromaScale = tuning.chromaScale(scale.toFloat()),
                icaIterations = tuning.icaIterations,
                // Continuous motion (regularized flow, smooth flow/robustness
                // sampling, soft rejection).
                continuousMotion = true,
                // Wide gather, green detail path and green frame weights for
                // Wronski's per-frame kernels.
                detailReconstruction = true,
                // Even noise where motion rejection kept fewer frames.
                noiseEvening = true,
                // Lateral CA fitted on the merged image, warped when visible.
                lateralCa = true,
                // Ghost mask: drop rejection speckles, grow motion blobs.
                ghostGrow = true,
                // Down-weight blurry frames (detail energy vs the reference).
                blurGamma = 1f,
                exposureGains = exposureGains,
                // Subtract a neutral black floor above the metadata black.
                blackPedestal = true,
                // Two-band reconstruction (needs colourDiff; ignored without it).
                twoBand = if (twoBand) TwoBandReconstruction.Params(
                    opticsSigma = if (opticsRadius.isFinite() && opticsRadius > 0f) minOf(opticsRadius.toDouble(), 0.6) else 0.5)
                    else null,
            )
            Log.i(LOG_TAG, "sharp merge ${w}x$h N=$count snr=%.2f tile=%d kernel=%s continuousMotion=on s3=%s zipperFix=%s twoBand=%s".format(snr, fin.tileSize, if (settings.kernelNet) "kernelnet" else "wronski", settings.s3, settings.zipperFix, twoBand))
            fun asset(name: String): ByteArray =
                context.assets.open("sr_spv/$name.spv").use { it.readBytes() }
            if (settings.useGreenFit) {
                // The memory plan already counted it (GREEN_BYTES_PER_PX) or dropped it.
                // 2x: the packed equations (8 B per output px) and the output must each fit one descriptor
                // (Adreno: 128 MiB maxStorageBufferRange; no device-address twin yet), else the 1x-only path stays.
                val fit2xBytes = 12L * w * h * scale * scale
                val fits = scale == 1 || SrpBridge.nativeMaxStorageRange(handle) >= fit2xBytes
                if (!fits) Log.i(LOG_TAG, "sharp merge: 2x green fit skipped (buffers beyond maxStorageBufferRange)")
                if (memoryPlan.greenFit && fits) {
                    greenFit = try {
                        GreenNormalTile.createResident(
                            handle, asset(if (scale == 2) "green_gather2x" else "green_residual"), asset("green_normal_resident"),
                            w, h, config.tileSizes.first(), count, scale,
                        )
                    } catch (failure: Exception) {
                        Log.w(LOG_TAG, "sharp merge: green fit initialization failed", failure)
                        null
                    }
                } else {
                    Log.i(LOG_TAG, "sharp merge: using standard 1× reconstruction within memory budget")
                }
            }
            Log.i(LOG_TAG, "sharp merge greenFit=${greenFit != null}")
            val fft = asset("fft")
            val t0 = System.nanoTime()
            // Output in native memory (see VulkanPipeline.run): released by
            // MfsrResult.release(), or below if the engine fails. Created by the engine only after
            // the merge has freed its working set, so it does not add to the peak.
            System.setProperty("srpipeline.rexture", if (memoryPlan.rexturation) "1" else "0")
            System.setProperty("srpipeline.kernelnet", if (settings.kernelNet) "1" else "0")
            val rgb = VulkanPipeline.run(
                { first },
                decoders.drop(1).map { decode ->
                    { _: ByteBuffer -> decode().also { HotPixels.correct(it, defects) } }
                },
                config, handle,
                AlignGpu.Spirvs(
                    align = asset("align"), corr = asset("corr"),
                    fft = fft, ica = asset("ica"), corrDirect = asset("corr_direct"), icaWg = asset("ica_wg"),
                    // Workgroup-per-tile L1 search and L2 argmin (perf 2026-11-14).
                    alignWg = asset("align_wg"), argminWg = asset("corr_argmin_wg"),
                    // Fused L2 per level (reordered sums, known-truth gated) (perf 2026-11-14).
                    l2Fused = asset("corr_l2_fused"),
                    flowPick = if (alignV2) asset("flow_pick") else null
                ),
                VulkanPipeline.Spirvs(
                    gat = asset("gat"), grad = asset("grad"),
                    kernels = asset("kernels"), divide = asset("divide"),
                    robust = asset("robustness"),
                    mergeSplat = asset("merge_splat"),
                    fft = fft, corr = asset("corr"), greyFft = asset("grey_fft"), greyFir = asset("grey_fir"),
                    // Resident grey + GPU moving pyramid (perf 2026-11-14).
                    pyrDown = asset("pyr_down"),
                    noiseAcc = asset("noise_acc"),
                    noiseEven = asset("noise_even"),
                    caWarp = asset("ca_warp"),
                    mergeTwoBand = asset("merge_twoband"),
                    twoBandResolve = asset("twoband_resolve"),
                    twoBandDct = asset("twoband_dct"),
                    twoBandTensor = asset("twoband_tensor"),
                    robFeather = asset("rob_feather"),
                    mobile = VulkanPipeline.MobileSpirvs.load(::asset),
                ),
                greenFit = greenFit,
                outputFactory = { n -> SrpBridge.nativeFloats(n).also { nativeOut = it } },
                // The decoders below ignore their staging argument.
                comparisonsUseStaging = false,
            )
            greenFit?.close()
            greenFit = null
            val mergeMs = (System.nanoTime() - t0) / 1_000_000
            // NaN -> black, then undo the RGGB normalisation (compute keeps the RGGB-normalised input
            // coordinates; the output tails expect sensor metadata / EXIF orientation): one parallel
            // row pass, same result as nanToBlack + restoreSensorCoordinates (two serial 50 MP passes).
            cleanAndRestoreSensorCoordinates(rgb.asFloatBuffer(), outW, outH, pattern)
            rgb.rewind()
            shading?.let { model ->
                val t0 = SystemClock.elapsedRealtime()
                // Buffer origin on the sensor + binning scale (white / uneven corners on cropped or binned RAW).
                val k = shadingGeo[2] / scale
                applyShadingMapped(rgb.asFloatBuffer(), outW, outH, model, shadingGeo[0].toInt(), shadingGeo[1].toInt(), k, k)
                rgb.rewind()
                Log.i(LOG_TAG, "sharp merge lens shading after merge in ${SystemClock.elapsedRealtime() - t0} ms")
            }
            if (settings.rtSharpen && opticsRadius.isFinite()) {
                applyRtSharpen(context, rgb, outW, outH, opticsRadius * scale, neutral)
            }
            Log.i(LOG_TAG, "sharp merge done ${outW}x$outH (x$scale) N=$count in ${mergeMs}ms kernel=${VulkanPipeline.lastKernel} tuning=$tuning")
            return EngineOut(rgb, outW, outH, mergeMs, VulkanPipeline.lastKernel)
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "sharp merge failed", failure)
            nativeOut?.let(SrpBridge::nativeFreeDirect)
            return null
        } catch (oom: OutOfMemoryError) {
            Log.w(LOG_TAG, "sharp merge OOM", oom)
            nativeOut?.let(SrpBridge::nativeFreeDirect)
            return null
        } finally {
            greenFit?.close()
            SrpBridge.nativeDestroy(handle)
        }
    }

    private fun applyRtSharpen(
        context: Context, rgb: ByteBuffer, width: Int, height: Int, radius: Float, neutral: DoubleArray?,
    ) {
        val (wbR, wbB) = RtCaptureSharpen.whiteBalance(neutral)
        val iterations = RtCaptureSharpen.MFSR_ITERATIONS
        val gpu = try {
            VulkanHub.openVulkan10()
        } catch (failure: Exception) {
            Log.w(LOG_TAG, "RT sharpening Vulkan unavailable", failure)
            null
        } catch (failure: LinkageError) {
            Log.w(LOG_TAG, "RT sharpening Vulkan unavailable", failure)
            null
        }
        val stats = gpu?.use { vk ->
            RtCaptureSharpenVulkan.apply(vk, { name ->
                context.assets.open("spirv/$name").use { it.readBytes() }
            }, rgb.asFloatBuffer(), width, height, radius, wbR, wbB, iterations)
        }
        if (stats != null) {
            Log.i(LOG_TAG, "RT sharpening: $stats")
        } else {
            val result = RtCaptureSharpen.apply(rgb.asFloatBuffer(), width, height, radius, wbR, wbB, iterations)
            Log.i(LOG_TAG, "RT sharpening CPU: $result")
        }
    }

    /**
     * rawr-style arena gate (its MergeArenaEstimate): the engine streams
     * frames just in time, so its footprint grows with geometry, not N —
     * and at 50 MP it is ~4 GB of GPU/native memory, enough for lmkd to
     * take the whole system down (logcat 2026-11-12 on the HDR+ twin).
     * Checked against measured headroom before any work, so an oversized
     * merge fails cleanly (caller's MFSR ERROR path) instead.
     */
    /** What [planMemory] lets the merge keep: Rexturation and the green fit are dropped first when short. */
    internal data class MemoryPlan(val rexturation: Boolean, val greenFit: Boolean, val lowMemory: Boolean = false)

    /**
     * Native GPU/host bytes of one merge: two peaks (packed fp16 accumulators), the frame loop (working set +
     * 12 B per extra output px) and the finish (loop freed; fp32 num + den per output px), plus the green fit
     * and Rexturation sums, which live through both. Measured with SRP_MEM_LOG=1 (sr-pipeline MobileMerge).
     */
    internal fun estimateNativeBytes(px: Double, scale: Int, rexturation: Boolean, greenFit: Boolean,
                                     lowMemory: Boolean = false): Double {
        val s2 = (scale * scale).toDouble()
        val loop = NATIVE_BYTES_PER_PX + ACC_BYTES_PER_PX * (s2 - 1) - (if (lowMemory) LOW_MEMORY_SAVING_BYTES_PER_PX else 0.0)
        val finish = FINISH_BYTES_PER_PX * s2 + FINISH_FIXED_BYTES_PER_PX
        val extra = (if (greenFit) (if (scale == 2) GREEN_2X_BYTES_PER_PX else GREEN_BYTES_PER_PX) else 0.0) +
            (if (rexturation) REX_BYTES_PER_PX else 0.0) + KERNELNET_BYTES_PER_PX
        return px * (maxOf(loop, finish) + extra) * MergeMemoryBudget.ESTIMATE_MARGIN
    }

    /**
     * rawr-style arena gate (its MergeArenaEstimate): the engine streams frames just in time, so its footprint
     * grows with geometry, not N, and at 50 MP it is GBs of GPU/native memory, enough for lmkd to take the whole
     * system down (logcat 2026-11-12 on the HDR+ twin). Checked against measured headroom before any work. When
     * the full merge does not fit, the optional stages go first (green fit, then Rexturation, then both) instead
     * of saving no merge at all (Mi 10 Ultra 2026-12-04: 1095 MB estimate vs 640 MB headroom -> MFSR skipped).
     * Null = not even the bare merge fits.
     */
    private fun planMemory(context: Context, w: Int, h: Int, scale: Int, rexturation: Boolean, greenFit: Boolean,
                           lowMemoryOk: Boolean): MemoryPlan? {
        val px = w.toDouble() * h
        val java = px * JAVA_BYTES_PER_PX * MergeMemoryBudget.ESTIMATE_MARGIN
        val systemBudget = MergeMemoryBudget.mergeRunHeadroomBytes(context)
        val javaBudget = MergeMemoryBudget.javaHeapHeadroomBytes()
        val mb = MergeMemoryBudget::mb
        val wanted = MemoryPlan(rexturation, greenFit, lowMemory = lowMemoryOk)
        // Low-memory mode on every rung when allowed: same output bytes, and since its next-frame decode overlaps the
        // merge (2026-12-09) the same speed (Mac 194618: 2.9-3.9 s normal vs 3.1-3.6 s low, noisy shared GPU), 6 B/px less.
        val ladder = listOf(wanted, MemoryPlan(rexturation, false), MemoryPlan(false, greenFit), MemoryPlan(false, false)).distinct()
            .map { if (lowMemoryOk) it.copy(lowMemory = true) else it }
        fun est(p: MemoryPlan) = estimateNativeBytes(px, scale, p.rexturation, p.greenFit, p.lowMemory)
        val plan = ladder.firstOrNull { systemBudget == null || est(it) <= systemBudget }
        val native = est(plan ?: ladder.last())
        Log.i(LOG_TAG, "sharp merge memory plan ${w}x$h x$scale: native est ${mb(native)}MB " +
            "(full ${mb(estimateNativeBytes(px, scale, rexturation, greenFit))}MB) budget ${systemBudget?.let { mb(it.toDouble()) } ?: "?"}MB, " +
            "java est ${mb(java)}MB budget ${mb(javaBudget.toDouble())}MB -> rexturation=${plan?.rexturation} greenFit=${plan?.greenFit} lowMemory=${plan?.lowMemory}")
        if (plan == null) {
            Log.e(LOG_TAG, "sharp merge skipped: ${w}x$h x$scale needs ~${mb(native)}MB even without Rexturation and green fit, " +
                "only ${mb(systemBudget!!.toDouble())}MB free above half the low-memory threshold " +
                "(${MergeMemoryBudget.describeSystem(context)})")
            return null
        }
        if (plan != wanted) Log.w(LOG_TAG, "sharp merge: memory short, dropping" +
            (if (wanted.greenFit && !plan.greenFit) " green fit" else "") + (if (wanted.rexturation && !plan.rexturation) " Rexturation" else ""))
        if (java > javaBudget) {
            Log.e(LOG_TAG, "sharp merge skipped: ${w}x$h needs ~${mb(java)}MB Java heap, " +
                "only ${mb(javaBudget.toDouble())}MB allocatable")
            return null
        }
        return plan
    }

    // Peak bytes per CFA pixel of the mobile path (tools/merge/sr-pipeline MobileMerge, SRP_MEM_LOG=1 on the Mac,
    // 12 MP bursts 0543 / 194618, 2026-12-04) with fp16 RAW images + upload buffers, fp16 alignment pyramid and
    // colour difference, fp16 quarter-res maps and packed fp16 accumulators (all current Adreno / Mali store
    // R16F/RGBA16F): frame loop at 1x without Rexturation / green fit 40.1 (was 47 with fp32 RAW + pyramid).
    // 2026-12-09: noise-evening sums packed fp16 (noise_acc_img.comp; 194618 vs fp32 sums 115 dB): -2 -> 38.5
    // (Mac low-memory loop 39.1 -> 37.1 measured).
    private const val NATIVE_BYTES_PER_PX = 38.5
    // Per extra OUTPUT pixel at scale > 1 during the frame loop: the packed accumulator (2x loop measured 76.1).
    private const val ACC_BYTES_PER_PX = 12.0
    // Per OUTPUT pixel in the finish: fp32 num + den (ping-pong for evening / CA / green fit) + kept sums;
    // 2x finish measured 104.8 per sensor pixel.
    private const val FINISH_BYTES_PER_PX = 25.0
    private const val FINISH_FIXED_BYTES_PER_PX = 5.0
    // Green fit (GreenNormalTile resident: packed equations 9 + robustness map 1 + flow grid / staging): 10.5 measured.
    private const val GREEN_BYTES_PER_PX = 11.0
    // 2x green fit: packed equations 8 B per OUTPUT px (32 per sensor px) + trust + flow grid; Mac 12 MP: 396 MiB = 34.3.
    private const val GREEN_2X_BYTES_PER_PX = 35.0
    // KernelNet (default on): rgba32f covariance image 1 + banded scratch (knIn / knX0 / 3 knY at 384-row bands,
    // 3.7 per px at 3060 rows) + weights. Measured 4.7 (SRP_MEM_LOG, 194618 12 MP, 2026-12-09: loop 45.2 with it,
    // 40.5 without); the 128-row low-memory bands are inside LOW_MEMORY_SAVING (39.1 measured = 40.5 - 6.1 + 4.7).
    // Counted always (conservative when switched off). Was 8.0: 3.3 B/px (~45 MB at 13 MP) over the real peak.
    private const val KERNELNET_BYTES_PER_PX = 4.7
    // Low-memory mode (one upload buffer + RAW image, 128-row KernelNet bands): Mac 12 MP 1x 45.2 -> 39.1 measured
    // (SRP_MEM_LOG, 194618, 2026-12-08), output byte-identical.
    private const val LOW_MEMORY_SAVING_BYTES_PER_PX = 6.0
    // Rexturation sums at 1x (four half2 planes + weight): 16.9 measured.
    private const val REX_BYTES_PER_PX = 17.0
    // Java heap rows: the decoded frame (4) + loop/grey rows (4) live together.
    private const val JAVA_BYTES_PER_PX = 8.0

    private const val LOG_TAG = "MfsrMerge"
}

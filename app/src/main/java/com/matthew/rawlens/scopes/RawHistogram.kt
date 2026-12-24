// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.hardware.camera2.CameraCharacteristics
import android.media.Image
import java.nio.ByteOrder
import kotlin.math.pow

data class RgbHistogram(
    val red: IntArray,
    val green: IntArray,
    val blue: IntArray,
    /** Rec.709 luminance over the same (optionally AgX-curved) channel values. */
    val luminance: IntArray,
    /** True when bins hold AgX display-encoded values (JPEG preview), false when linear RAW. */
    val agxApplied: Boolean
)

/**
 * Pure throttle decisions for the live RAW histogram, kept framework-free so the
 * sentinel/overflow edge cases stay covered by unit tests.
 *
 * [lastMs] uses Long.MIN_VALUE as "never sampled". Subtracting it from any real
 * timestamp overflows to a negative delta, so the sentinel must bypass the subtraction
 * instead of flowing through inline `now - last` arithmetic.
 */
object RawHistogramThrottle {
    fun shouldSample(nowMs: Long, lastMs: Long, intervalMs: Long, force: Boolean = false): Boolean {
        if (force) return true
        if (lastMs == Long.MIN_VALUE) return true
        return nowMs - lastMs >= intervalMs
    }

    fun isStalled(nowMs: Long, lastMs: Long, holdMs: Long): Boolean {
        if (lastMs == Long.MIN_VALUE) return true
        return nowMs - lastMs > holdMs
    }
}

/**
 * Samples the sensor mosaic without demosaicing; green combines both green CFA sites.
 *
 * Keep the live ZSL sampler deliberately sparse. This runs on the camera callback thread because
 * the Image must remain owned by the ZSL ring, so excessive sampling directly increases callback
 * latency. ~8k Bayer blocks (up to ~32k channel samples) is ample for a 64-bin live histogram
 * while leaving significantly more headroom for preview composition and RAW pairing.
 */
object RawHistogramSampler {
    private const val BIN_COUNT = 64

    /** Rec.709 luminance from linear channel values already normalized to 0..1. */
    internal fun luminanceOf(red: Double, green: Double, blue: Double): Double =
        0.2126 * red + 0.7152 * green + 0.0722 * blue

    /**
     * @param scopeLut AgX display curve from [AgxDisplayTransform.buildScopeLut], or null
     * for a linear-RAW histogram. A curved histogram predicts the developed JPEG; the
     * linear one matches the DNG data.
     */
    fun sample(
        image: Image,
        characteristics: CameraCharacteristics,
        scopeLut: FloatArray? = null,
        /**
         * Scene-referred adaptive exposure (EV) applied as a linear gain
         * BEFORE the AgX curve, mirroring develop's pre-tonemap exposureEv so
         * the JPEG scope predicts the saved file. Honored only with a LUT;
         * the linear-RAW (DNG) path ignores it, staying bit-exact.
         */
        exposureEv: Double = 0.0,
        dynamicBlack: IntArray? = null,
        dynamicWhite: Int? = null,
        /** The live picture's local tone mapping; used with a LUT only. */
        ltm: LtmLive? = null
    ): RgbHistogram? {
        val plane = image.planes.singleOrNull() ?: return null
        if (image.width < 2 || image.height < 2) return null
        if (plane.pixelStride < 2 && PackedRawFormat.ofInt(image.format) == null) return null
        val cfa = characteristics.get(CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT)
            ?: return null
        if (cfa !in 0..3) return null
        // Keep dynamic levels as values: constructing BlackLevelPattern is unavailable
        // on older Android runtimes (including Android 11).
        val black = dynamicBlack?.takeIf { it.size == 4 }
            ?: characteristics.get(CameraCharacteristics.SENSOR_BLACK_LEVEL_PATTERN)?.let { pattern ->
                IntArray(4) { i -> pattern.getOffsetForIndex(i % 2, i / 2) }
            }
        val white = (dynamicWhite?.takeIf { it > 0 }
            ?: characteristics.get(CameraCharacteristics.SENSOR_INFO_WHITE_LEVEL))
            ?.coerceAtLeast(1) ?: return null
        return sample(image, plane, cfa, black, white, scopeLut, exposureEv, ltm)
    }

    /**
     * Characteristics-free core: the static [CameraCharacteristics] keys are
     * null under plain unit tests (android.jar stubs), so every
     * framework-touching read stays in the outer overload and the pixel loop
     * — including the scene-referred EV gain — stays unit-covered.
     */
    internal fun sample(
        image: Image,
        plane: Image.Plane,
        cfa: Int,
        black: IntArray?,
        white: Int,
        scopeLut: FloatArray?,
        exposureEv: Double,
        ltm: LtmLive? = null
    ): RgbHistogram? {
        val buffer = plane.buffer.duplicate().order(ByteOrder.nativeOrder())
        val limit = buffer.limit()
        // Packed sessions sample native codes through a row-cached reader;
        // the black/white LUTs below are already native-scale, so the math
        // is identical. Bad geometry refuses the frame like before.
        val packedSampler = if (plane.pixelStride < 2) {
            val packed = PackedRawFormat.ofInt(image.format) ?: return null
            try {
                RawPackedUnpacker.PackedSampleReader(
                    buffer, image.width, image.height, plane.rowStride, 0, packed
                )
            } catch (_: IllegalArgumentException) {
                return null
            }
        } else null
        // Same bulk-row discipline as the ETTR sampler: one bounds-checked memcpy
        // per visited row, then LUT-indexed pixels. This runs on the camera thread
        // at ~4 Hz, so per-pixel divisions and framework calls stay out of the loop.
        val shortView = buffer.asShortBuffer()
        val shortCapacity = shortView.capacity()
        val bulkRows = plane.pixelStride == 2 && plane.rowStride % 2 == 0
        val rowEven = if (bulkRows) ShortArray(image.width) else null
        val rowOdd = if (bulkRows) ShortArray(image.width) else null
        val blackLut = IntArray(4) { i -> black?.getOrNull(i) ?: 0 }
        val invLut = DoubleArray(4) { i -> 1.0 / (white - blackLut[i]).coerceAtLeast(1) }
        val colorLut = IntArray(4) { i -> colorAt(cfa, i % 2, i / 2) }
        val channelLut = IntArray(4) { i -> channelAt(cfa, i % 2, i / 2) }
        // Hoisted out of the pixel loop: 2^EV is the scene-referred gain
        // develop applies pre-tonemap. Non-finite EV degrades to unity.
        val exposureGain = if (scopeLut != null && exposureEv.isFinite() && exposureEv != 0.0)
            2.0.pow(exposureEv) else 1.0
        val red = IntArray(BIN_COUNT)
        val green = IntArray(BIN_COUNT)
        val blue = IntArray(BIN_COUNT)
        val luminance = IntArray(BIN_COUNT)
        val blocksWide = image.width / 2
        val blocksHigh = image.height / 2
        val sites = RawPreviewGeometry.channels(cfa)
        val quad = DoubleArray(4)
        val local = if (scopeLut == null || ltm == null) null else ScopeLtm.build(ltm, blocksWide, blocksHigh) { qx, qy, out ->
            var complete = true
            for (c in 0..3) {
                val x = qx * 2 + (sites[c] and 1)
                val y = qy * 2 + (sites[c] shr 1)
                val offset = y * plane.rowStride + x * plane.pixelStride
                val code = if (packedSampler != null) packedSampler.codeAt(x, y)
                    else if (offset + 1 < limit) buffer.getShort(offset).toInt() and 0xffff else { complete = false; 0 }
                out[c] = ((code - blackLut[sites[c]]).coerceAtLeast(0) * invLut[sites[c]]).coerceIn(0.0, 1.0)
            }
            complete
        }
        val blockStep = meterGridStep(blocksWide.toLong() * blocksHigh, SCOPE_TARGET_BLOCKS)

        var blockY = 0
        while (blockY < blocksHigh) {
            // Bulk-fetch both Bayer rows for this block row once; pixels below
            // index the arrays instead of issuing checked reads one by one.
            var bulkEven: ShortArray? = null
            var bulkOdd: ShortArray? = null
            if (bulkRows && rowEven != null && rowOdd != null) {
                val y0 = blockY * 2
                val start0 = y0 * (plane.rowStride / 2)
                val start1 = start0 + plane.rowStride / 2
                if (start0 >= 0 && start1 + image.width <= shortCapacity) {
                    // Indexed bulk get needs ShortBufferCompat: the absolute
                    // overload is missing below newer runtimes (API 30 crash).
                    ShortBufferCompat.getBulk(shortView, start0, rowEven, 0, image.width)
                    ShortBufferCompat.getBulk(shortView, start1, rowOdd, 0, image.width)
                    bulkEven = rowEven
                    bulkOdd = rowOdd
                }
            }
            var blockX = 0
            while (blockX < blocksWide) {
                // One luminance sample per Bayer quad; the channel traces keep the
                // existing per-pixel binning untouched.
                var r = 0.0
                var gSum = 0.0
                var b = 0.0
                var quadSize = 0
                for (dy in 0..1) for (dx in 0..1) {
                    val x = blockX * 2 + dx
                    val y = blockY * 2 + dy
                    val phase = ((y and 1) shl 1) or (x and 1)
                    val row = if (dy == 0) bulkEven else bulkOdd
                    val value: Int = if (row != null) {
                        row[x].toInt() and 0xffff
                    } else if (packedSampler != null) {
                        packedSampler.codeAt(x, y)
                    } else {
                        val offset = y * plane.rowStride + x * plane.pixelStride
                        if (offset + 1 >= limit) { quad[phase] = Double.NaN; continue }
                        buffer.getShort(offset).toInt() and 0xffff
                    }
                    quad[phase] = ((value - blackLut[phase]).coerceAtLeast(0) * invLut[phase])
                        .coerceIn(0.0, 1.0)
                }
                // Local tone mapping scales the whole quad ahead of the curve, as in the picture.
                val gain = if (local == null) exposureGain else exposureGain * local.gain(blockX, blockY,
                    quad[sites[0]], (quad[sites[1]] + quad[sites[2]]) / 2, quad[sites[3]])
                for (phase in 0..3) {
                    if (quad[phase].isNaN()) continue
                    val curved = if (local == null) AgxDisplayTransform.scopeEncode(quad[phase], scopeLut, exposureGain)
                        else AgxDisplayTransform.scopeEncodeSmooth(quad[phase] * gain, scopeLut!!)
                    val bin = (curved * (BIN_COUNT - 1)).toInt().coerceIn(0, BIN_COUNT - 1)
                    when (colorLut[phase]) {
                        0 -> red[bin]++
                        1 -> green[bin]++
                        else -> blue[bin]++
                    }
                    // Accumulate in the same CFA order as the old quad arrays,
                    // without two short-lived allocations per sampled block.
                    when (channelLut[phase]) {
                        0 -> r = curved
                        1, 2 -> gSum += curved
                        else -> b = curved
                    }
                    quadSize++
                }
                if (quadSize == 4) {
                    val lumBin = (luminanceOf(r, gSum / 2.0, b) * (BIN_COUNT - 1))
                        .toInt().coerceIn(0, BIN_COUNT - 1)
                    luminance[lumBin]++
                }
                blockX += blockStep
            }
            blockY += blockStep
        }
        return RgbHistogram(red, green, blue, luminance, agxApplied = scopeLut != null)
    }

    private fun colorAt(cfa: Int, x: Int, y: Int): Int = when (cfa) {
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB ->
            if (y == 0) if (x == 0) 0 else 1 else if (x == 0) 1 else 2
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG ->
            if (y == 0) if (x == 0) 1 else 0 else if (x == 0) 2 else 1
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG ->
            if (y == 0) if (x == 0) 1 else 2 else if (x == 0) 0 else 1
        else -> if (y == 0) if (x == 0) 2 else 1 else if (x == 0) 1 else 0
    }

    /** Canonical R/Gr/Gb/B for one Bayer phase, matching the ETTR sampler. */
    private fun channelAt(cfa: Int, x: Int, y: Int): Int = when (cfa) {
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_RGGB ->
            if (y == 0) if (x == 0) 0 else 1 else if (x == 0) 2 else 3
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GRBG ->
            if (y == 0) if (x == 0) 1 else 0 else if (x == 0) 3 else 2
        CameraCharacteristics.SENSOR_INFO_COLOR_FILTER_ARRANGEMENT_GBRG ->
            if (y == 0) if (x == 0) 1 else 3 else if (x == 0) 0 else 2
        else -> if (y == 0) if (x == 0) 3 else 1 else if (x == 0) 2 else 0
    }
}

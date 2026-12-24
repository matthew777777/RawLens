// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import android.graphics.ImageFormat
import java.nio.ByteOrder

/**
 * Decides whether a full-size RAW buffer is the sensor's native Quad mosaic (pre-remosaic)
 * or an ordinary Bayer frame the HAL already remosaiced, for the POCO F7 profile-load probe.
 *
 * Within one aligned 2×2 block a Quad mosaic carries one colour, so the four codes agree to
 * within scene gradient and noise; a Bayer frame carries R,G,G,B in every block, whose code
 * ratios differ by tens of percent under any illuminant. The median within-block deviation
 * (normalised by the block mean, signal blocks only) separates the two by an order of
 * magnitude. Featureless scenes (flat quad) are inconclusive rather than a false positive.
 */
internal object NativeQuadProbe {
    private const val BLOCK_STEP = 32
    private const val MIN_BLOCKS = 200
    private const val MIN_MEAN_CODE = 200.0
    private const val QUAD_MAX_DEVIATION = 0.08
    private const val BAYER_MIN_DEVIATION = 0.15

    /** True = native Quad mosaic, false = Bayer, null = cannot tell from this frame. */
    fun isNativeQuad(view: RawImageView): Boolean? {
        if (view.format != ImageFormat.RAW_SENSOR || view.planeCount != 1 || view.pixelStride != 2) return null
        if (view.width < 64 || view.height < 64 || view.width % 4 != 0 || view.height % 4 != 0) return null
        if (view.rowStride < view.width * 2) return null
        val buffer = view.buffer ?: return null
        val pixels = buffer.duplicate().order(ByteOrder.nativeOrder())
        val origin = pixels.position()
        if (pixels.remaining().toLong() < view.rowStride.toLong() * (view.height - 1) + view.width * 2L) return null
        fun code(x: Int, y: Int) =
            pixels.getShort(origin + y * view.rowStride + x * 2).toInt() and 0xffff

        val deviations = ArrayList<Double>()
        val means = ArrayList<Double>()
        var y = 0
        while (y + 1 < view.height) {
            var x = 0
            while (x + 1 < view.width) {
                val v0 = code(x, y).toDouble()
                val v1 = code(x + 1, y).toDouble()
                val v2 = code(x, y + 1).toDouble()
                val v3 = code(x + 1, y + 1).toDouble()
                val mean = (v0 + v1 + v2 + v3) / 4.0
                if (mean >= MIN_MEAN_CODE) {
                    deviations += (Math.abs(v0 - mean) + Math.abs(v1 - mean) +
                        Math.abs(v2 - mean) + Math.abs(v3 - mean)) / 4.0 / mean
                    means += mean
                }
                x += BLOCK_STEP
            }
            y += BLOCK_STEP
        }
        if (deviations.size < MIN_BLOCKS) return null
        deviations.sort()
        val medianDeviation = deviations[deviations.size / 2]
        val meanOfMeans = means.average()
        val meanVariability = if (meanOfMeans > 0.0)
            kotlin.math.sqrt(means.sumOf { (it - meanOfMeans) * (it - meanOfMeans) } / means.size) / meanOfMeans
        else 0.0
        // A flat quad frame has neither within-block spread nor across-block variation:
        // nothing in it can distinguish quad from gray bayer, so do not guess.
        if (medianDeviation < 0.02 && meanVariability < 0.03) return null
        return when {
            medianDeviation < QUAD_MAX_DEVIATION -> true
            medianDeviation > BAYER_MIN_DEVIATION -> false
            else -> null
        }
    }
}

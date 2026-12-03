// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.log2

/**
 * Exposure ceiling for a merged HDR RGB frame before it is tone mapped to 8-bit.
 *
 * Unlike a single frame, a short-exposure bracket merge carries real radiance above the
 * reference clip: [LkrMerge]/[MfsrMerge] report that level as `hdrWhite` and the DNG keeps it
 * via BaselineExposure. The JPEG path has no such tag, so if the develop exposure is chosen
 * for midtone placement alone, the top of the merge saturates the display curve and the
 * picture looks blown. This guard measures the frame in scene-linear ACES and returns the
 * largest exposure that still keeps the broad highlight mass and the specular spike inside
 * the display white, independent of which tone mapper renders it.
 */
internal object MergedRgbExposureGuard {
    fun limitEv(
        rgb: ByteBuffer,
        width: Int,
        height: Int,
        cameraToAcescg: DoubleArray,
        broadTarget: Double,
        spikeTarget: Double,
    ): Double {
        require(cameraToAcescg.size == 9 && cameraToAcescg.all(Double::isFinite))
        val pixels = Math.multiplyExact(width, height)
        require(rgb.remaining() >= Math.multiplyExact(pixels, 12))
        val input = rgb.duplicate().order(ByteOrder.nativeOrder())
        val origin = input.position()
        val stride = maxOf(1, (pixels + 16383) / 16384)
        val values = FloatArray((pixels + stride - 1) / stride)
        var count = 0
        val camera = FloatArray(3)
        val aces = FloatArray(3)
        for (p in 0 until pixels step stride) {
            for (c in 0..2) camera[c] = input.getFloat(origin + p * 12 + c * 4)
            if (!camera.all(Float::isFinite)) continue
            for (r in 0..2) aces[r] = (0..2).sumOf { cameraToAcescg[r * 3 + it] * camera[it] }.toFloat()
            val peak = maxOf(aces[0], aces[1], aces[2])
            if (peak > 1e-6f && peak.isFinite()) values[count++] = peak
        }
        if (count == 0) return Double.POSITIVE_INFINITY
        java.util.Arrays.sort(values, 0, count)
        val broad = values[((count - 1) * 0.95).toInt()].toDouble()
        val spike = values[((count - 1) * 0.999).toInt()].toDouble()
        if (broad <= 0.0 || spike <= 0.0) return Double.POSITIVE_INFINITY
        return minOf(
            log2(broadTarget.coerceIn(0.5, 1.0) / broad),
            log2(spikeTarget.coerceIn(0.5, 1.5) / spike),
        )
    }
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Pixels up to the 7 series publish plain sRGB as the colour matrix of every lens; Google's own camera app corrects the
 * colours elsewhere. Used as they are, every photo comes out faded. The camera still reports the correction it really
 * uses with each frame (COLOR_CORRECTION_TRANSFORM), and on Pixels with real matrices (8 Pro) both agree.
 *
 * So live frames use their own ([frame]); [matrices] is for an opened DNG, which does not carry it.
 */
internal object PixelColour {
    /** White-balanced camera colour to linear sRGB, row by row, for lamp light and for daylight. */
    class Matrices(val lamp: DoubleArray, val daylight: DoubleArray)

    /** What the Pixel 9, 10 and 11 publish for their main camera; a Pixel 6 and 7 Pro frame is close to it. */
    private val MAIN = Matrices(
        doubleArrayOf(1.72, -0.52, -0.20, -0.34, 1.41, -0.07, -0.05, -1.00, 2.05),
        doubleArrayOf(1.77, -0.76, -0.01, -0.17, 1.18, -0.01, 0.06, -0.85, 1.79))

    /** Sony IMX363, the 12 MP camera from the Pixel 3 to the 6a: what a Pixel 5 reports with its frames. */
    private val IMX363 = doubleArrayOf(1.461, -0.398, -0.063, -0.147, 1.346, -0.199, 0.045, -0.701, 1.656)
        .let { Matrices(it, it) }

    private val WITH_IMX363 = Regex("Pixel (3|3 XL|3a|3a XL|4|4 XL|4a|4a \\(5G\\)|5|5a|6a)")

    fun matrices(model: String?, focalMm: Float?): Matrices? = when {
        model?.startsWith("Pixel") != true -> null
        WITH_IMX363.matches(model) && (focalMm == null || focalMm in 4.2f..4.6f) -> IMX363
        else -> MAIN
    }

    /** The frame's own correction, given as Camera2 stores it; null when it keeps white from being white or corrects nothing. */
    fun frame(transform: DoubleArray?): Matrices? {
        if (transform == null || transform.size != 9 || transform.any { !it.isFinite() }) return null
        val rows = DoubleArray(9) { transform[it % 3 * 3 + it / 3] }
        if ((0..2).any { r -> kotlin.math.abs(rows[r * 3] + rows[r * 3 + 1] + rows[r * 3 + 2] - 1) > 0.05 }) return null
        return if ((rows[0] + rows[4] + rows[8]) / 3 in 1.12..3.0) Matrices(rows, rows) else null
    }
}

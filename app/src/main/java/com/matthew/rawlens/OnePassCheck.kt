// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import java.nio.ByteBuffer
import kotlin.math.abs

/** Did the one-pass RAW viewfinder draw the same picture as the two-pass one? Coarse block means of both. */
internal object OnePassCheck {
    const val GRID = 24
    /** Codes of 255. Rounding and the LTM curve easing stay well below. */
    const val MAX_MEAN = 3f
    const val MAX_BLOCK = 14f

    /** [GRID] x [GRID] x RGB means of a tightly packed RGBA8 picture. */
    fun blocks(rgba: ByteBuffer, width: Int, height: Int): FloatArray {
        val sum = FloatArray(GRID * GRID * 3)
        val count = IntArray(GRID * GRID)
        for (y in 0 until height step 2) for (x in 0 until width step 2) {
            val block = y * GRID / height * GRID + x * GRID / width
            val at = (y * width + x) * 4
            for (c in 0..2) sum[block * 3 + c] += (rgba.get(at + c).toInt() and 255).toFloat()
            count[block]++
        }
        for (i in sum.indices) sum[i] /= count[i / 3].coerceAtLeast(1).toFloat()
        return sum
    }

    /** Device tests only: also judge a dark or flat view (Test Lab cameras see little). */
    @Volatile var judgeAnything = false

    /** Bright and varied enough that a wrong read would show. */
    fun telling(blocks: FloatArray): Boolean = judgeAnything || blocks.average() > 16 && blocks.max() - blocks.min() > 24

    fun difference(a: FloatArray, b: FloatArray): Float =
        a.indices.sumOf { abs(a[it] - b[it]).toDouble() }.toFloat() / a.size

    fun same(a: FloatArray, b: FloatArray): Boolean =
        difference(a, b) <= MAX_MEAN && a.indices.all { abs(a[it] - b[it]) <= MAX_BLOCK }
}

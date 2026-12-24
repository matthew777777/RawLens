// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** A LUT resampled to a small lattice: enough for a card thumbnail, about 60 KB instead of megabytes. */
internal class LutThumbnail(cube: CubeLut) {
    private val lattice = FloatArray(N * N * N * 3).also { out ->
        var o = 0
        for (b in 0 until N) for (g in 0 until N) for (r in 0 until N) {
            val v = cube.apply(floatArrayOf(r / (N - 1f), g / (N - 1f), b / (N - 1f)))
            for (c in 0..2) out[o++] = v[c].coerceIn(0f, 1f)
        }
    }

    /** Applies the LUT to opaque ARGB pixels (trilinear). */
    fun apply(pixels: IntArray): IntArray = IntArray(pixels.size) { i ->
        val p = pixels[i]
        val r = (p shr 16 and 255) * SCALE; val g = (p shr 8 and 255) * SCALE; val b = (p and 255) * SCALE
        val r0 = minOf(r.toInt(), N - 2); val g0 = minOf(g.toInt(), N - 2); val b0 = minOf(b.toInt(), N - 2)
        val fr = r - r0; val fg = g - g0; val fb = b - b0
        val base = ((b0 * N + g0) * N + r0) * 3
        var packed = 255
        for (c in 0..2) {
            fun line(offset: Int): Float {
                val a = lattice[base + offset + c]
                return a + (lattice[base + offset + 3 + c] - a) * fr
            }
            val low = line(0) + (line(N * 3) - line(0)) * fg
            val high = line(N * N * 3) + (line(N * N * 3 + N * 3) - line(N * N * 3)) * fg
            packed = packed shl 8 or ((low + (high - low) * fb) * 255f + .5f).toInt()
        }
        packed
    }

    private companion object {
        const val N = 17
        const val SCALE = (N - 1) / 255f
    }
}

// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.max

/**
 * What the live picture's local tone mapping ([Ltm]) works with right now, so the scopes can apply
 * the same one. [luma]: scene luminance of one unit of normalized camera R, G, B (white balance and
 * preview exposure included). [noise] NaN = not measured yet.
 */
class LtmLive internal constructor(
    internal val mapper: PhotoToneMapper,
    internal val settings: LtmSettings,
    internal val night: Float,
    internal val noise: Float,
    internal val luma: FloatArray,
) {
    internal companion object {
        /** [camToAces] is column-major. */
        fun luma(camToAces: FloatArray, exposureEv: Float): FloatArray {
            val gain = Math.pow(2.0, exposureEv.toDouble()).toFloat()
            return FloatArray(3) {
                (Ltm.YR * camToAces[it * 3] + Ltm.YG * camToAces[it * 3 + 1] + Ltm.YB * camToAces[it * 3 + 2]) * gain
            }
        }

        /** Shadows stay put until their noise is known: a lift that has to be taken back would flicker. */
        fun knownNoise(noise: Float): Float = if (noise.isFinite() && noise >= 0f) noise else 1f
    }
}

/**
 * [Ltm] for the histogram and the waveform: a coarse field from the RAW frame they sample, then a
 * gain per Bayer quad ahead of the tone curve. Runs on the scope thread a few times per second.
 * It sees the whole frame, so with digital zoom its curve can differ a little from the picture's.
 */
internal class ScopeLtm private constructor(private val field: Ltm.Field, private val luma: FloatArray) {
    /** Linear gain for the quad at [qx], [qy] with normalized camera [r], [g] (mean of both), [b]. */
    fun gain(qx: Int, qy: Int, r: Double, g: Double, b: Double): Double =
        gainAt(qx, qy, luminance(luma, r, g, b))

    fun gainAt(qx: Int, qy: Int, luminance: Float): Double =
        Math.pow(2.0, Ltm.gainAt(field, qx, qy, Ltm.light(luminance)).toDouble())

    fun luminanceOf(r: Float, g: Float, b: Float): Float = max(luma[0] * r + luma[1] * g + luma[2] * b, 0f)

    companion object {
        private const val CELLS = 64

        private fun luminance(luma: FloatArray, r: Double, g: Double, b: Double): Float =
            max((luma[0] * r + luma[1] * g + luma[2] * b).toFloat(), 0f)

        /**
         * [read] fills R, Gr, Gb, B (0..1) of the quad at x, y of the [quadsW] x [quadsH] frame and
         * says whether it could. Null when LTM would leave the frame as it is.
         */
        fun build(live: LtmLive, quadsW: Int, quadsH: Int, read: (Int, Int, DoubleArray) -> Boolean): ScopeLtm? {
            if (live.luma.none { it > 0f }) return null
            val s = max(1, (max(quadsW, quadsH) + CELLS - 1) / CELLS)
            val w = quadsW / s
            val h = quadsH / s
            if (w < 1 || h < 1) return null
            val grid = Ltm.Grid(w, h, s, FloatArray(w * h), FloatArray(w * h))
            val quad = DoubleArray(4)
            for (cy in 0 until h) for (ty in 0..1) for (cx in 0 until w) for (tx in 0..1) {
                if (!read(cx * s + s / 4 + tx * (s / 2), cy * s + s / 4 + ty * (s / 2), quad)) return null
                val l = Ltm.light(luminance(live.luma, quad[0], (quad[1] + quad[2]) / 2, quad[3]))
                grid.mean[cy * w + cx] += l / 4
                grid.splat(cy * w + cx, l, 0.25f)
            }
            val field = Ltm.solve(grid, Ltm.window(live.mapper),
                live.settings, live.night, LtmLive.knownNoise(live.noise))
            return if (field.active) ScopeLtm(field, live.luma) else null
        }
    }
}

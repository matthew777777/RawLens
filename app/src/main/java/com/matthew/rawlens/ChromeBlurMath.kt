// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pixel and placement math of the blurred bars. The look follows PhotonCamera (eszdman,
 * GPL-3.0; ViewfinderEdgeBlurController and edge_blur_fs.glsl): a 1/8 size blurred copy of
 * the preview, each bar showing the strip of picture next to it, under a dark scrim.
 * Written for RawLens; no code was copied.
 */
internal object ChromeBlurMath {
    private const val SCRIM = 0x111417
    private const val SCRIM_DARK = 0.40f
    /** Extra scrim on white, so white labels stay readable against a bright sky. */
    private const val SCRIM_BRIGHT_EXTRA = 0.30f

    /** Box radius whose three passes give about [sigma] px of gaussian blur. */
    fun boxRadius(sigma: Float): Int = ((sqrt(4f * sigma * sigma + 1f) - 1f) / 2f).roundToInt().coerceAtLeast(1)

    /** Blurs opaque [px] (w x h) in place with edge clamping, then lays the scrim over it. */
    fun blurAndScrim(px: IntArray, scratch: IntArray, w: Int, h: Int, radius: Int) {
        repeat(3) {
            pass(px, scratch, w, h, radius)   // horizontal, written transposed
            pass(scratch, px, h, w, radius)   // vertical, transposed back
        }
        for (i in 0 until w * h) px[i] = scrim(px[i])
    }

    private fun pass(src: IntArray, dst: IntArray, w: Int, h: Int, r: Int) {
        val n = 2 * r + 1
        for (y in 0 until h) {
            val row = y * w
            var red = 0; var green = 0; var blue = 0
            for (i in -r..r) {
                val c = src[row + i.coerceIn(0, w - 1)]
                red += c shr 16 and 255; green += c shr 8 and 255; blue += c and 255
            }
            for (x in 0 until w) {
                dst[x * h + y] = (255 shl 24) or ((red + r) / n shl 16) or ((green + r) / n shl 8) or ((blue + r) / n)
                val add = src[row + minOf(x + r + 1, w - 1)]
                val sub = src[row + maxOf(x - r, 0)]
                red += (add shr 16 and 255) - (sub shr 16 and 255)
                green += (add shr 8 and 255) - (sub shr 8 and 255)
                blue += (add and 255) - (sub and 255)
            }
        }
    }

    fun scrim(c: Int): Int {
        val r = c shr 16 and 255; val g = c shr 8 and 255; val b = c and 255
        val luma = (0.299f * r + 0.587f * g + 0.114f * b) / 255f
        val a = SCRIM_DARK + SCRIM_BRIGHT_EXTRA * luma
        fun mix(v: Int, s: Int) = (v * (1f - a) + s * a).roundToInt().coerceIn(0, 255)
        return (255 shl 24) or (mix(r, SCRIM shr 16 and 255) shl 16) or
            (mix(g, SCRIM shr 8 and 255) shl 8) or mix(b, SCRIM and 255)
    }

    class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
        val cx get() = (left + right) / 2f
        val cy get() = (top + bottom) / 2f
    }

    /**
     * Offset added to a screen point of [bar] to find the picture point it shows: the strip
     * of [picture] next to the bar, not mirrored. (0, 0) for a panel over the picture.
     */
    fun shift(bar: Box, picture: Box, rootW: Float, rootH: Float): Pair<Float, Float> = when {
        bar.cy < picture.top -> 0f to picture.top
        bar.cy > picture.bottom -> 0f to picture.bottom - rootH
        bar.cx < picture.left -> picture.left to 0f
        bar.cx > picture.right -> picture.right - rootW to 0f
        else -> 0f to 0f
    }
}

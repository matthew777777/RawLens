// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.max

/**
 * Which part of the picture the RAW viewfinder shows, and which part its frame was sampled from.
 *
 * All values are fractions of the full picture in sensor coordinates. Zoomed in, only the shown part (and a small
 * edge) is sampled, so the same number of samples shows more detail.
 */
internal data class VfView(
    /** 1 = the full picture, 2 = its middle half in each direction. */
    val zoom: Float = 1f,
    /** The shown part's centre, away from the middle of the picture. */
    val dx: Float = 0f,
    val dy: Float = 0f,
    /** Where the sampled frame lies. */
    val left: Float = 0f,
    val top: Float = 0f,
    val width: Float = 1f,
    val height: Float = 1f,
    /** Size of a frame with the full picture's shape; 0 = the frame itself has it. */
    val shapeWidth: Int = 0,
    val shapeHeight: Int = 0,
) {
    /** Full-picture place of a point of the shown part, both 0..1. */
    fun u(x: Float) = 0.5f + dx + (x - 0.5f) / zoom
    fun v(y: Float) = 0.5f + dy + (y - 0.5f) / zoom

    /** Full-picture place to a place in the sampled frame. */
    fun frameU(u: Float) = (u - left) / width
    fun frameV(v: Float) = (v - top) / height

    companion object {
        val FULL = VfView()

        /** Room around the shown part, so that its border has neighbours to blend with. */
        const val EDGE = 1.02f
        const val MAX_ZOOM = 16f
        /** The long side a zoomed frame may have: at 1.5x a 12 MP sensor then gives every colour group. */
        const val MAX_LONG_EDGE = 1440

        fun longEdge(edge: Int, zoom: Float, spare: Boolean): Int =
            if (zoom > 1f && spare) (edge * 4 / 3).coerceAtMost(max(edge, MAX_LONG_EDGE)) else edge

        /** The middle of [full] at [zoom], as left, top, right, bottom in sensor pixels. */
        fun crop(full: VfQuadGeometry, zoom: Float): IntArray {
            val w = full.width * full.step
            val h = full.height * full.step
            val cw = (w / zoom * EDGE).toInt().coerceIn(4, w)
            val ch = (h / zoom * EDGE).toInt().coerceIn(4, h)
            val l = full.left + (w - cw) / 2
            val t = full.top + (h - ch) / 2
            return intArrayOf(l, t, l + cw, t + ch)
        }

        /** The view of a frame sampled as [frame] out of the picture [full]. */
        fun of(full: VfQuadGeometry, frame: VfQuadGeometry, zoom: Float, dx: Float = 0f, dy: Float = 0f): VfView {
            val same = frame === full || frame == full
            if (same && zoom == 1f && dx == 0f && dy == 0f) return FULL
            val w = (full.width * full.step).toFloat()
            val h = (full.height * full.step).toFloat()
            return if (same) VfView(zoom, dx, dy, shapeWidth = full.width, shapeHeight = full.height)
            else VfView(zoom, dx, dy, (frame.left - full.left) / w, (frame.top - full.top) / h,
                frame.width * frame.step / w, frame.height * frame.step / h, full.width, full.height)
        }

        /**
         * The full picture on screen, as left, top, right, bottom: [cover] is where it lies at zoom 1, [zoom] and the
         * shift ([viewDx], [viewDy], fractions in screen directions) say what is shown. Overlays draw in it and taps are read in it.
         */
        fun onScreen(cover: FloatArray, zoom: Float, viewDx: Float, viewDy: Float): FloatArray {
            val w = cover[2] - cover[0]
            val h = cover[3] - cover[1]
            val l = (cover[0] + cover[2]) / 2 - (0.5f + viewDx) * zoom * w
            val t = (cover[1] + cover[3]) / 2 - (0.5f + viewDy) * zoom * h
            return floatArrayOf(l, t, l + zoom * w, t + zoom * h)
        }
    }
}

/** Takes the extra samples of a zoomed viewfinder away for a while when the phone cannot draw them in time. */
internal class VfZoomLoad {
    private var late = 0
    private var pauseMs = FIRST_PAUSE_MS
    @Volatile private var pausedUntil = 0L

    fun allows(nowMs: Long) = nowMs >= pausedUntil

    /** GL worker: a frame with extra samples was drawn in [drawMs]. */
    fun drawn(nowMs: Long, drawMs: Long) {
        late = if (drawMs >= LATE_MS) late + 1 else 0
        if (late < STRIKES) return
        late = 0
        pausedUntil = nowMs + pauseMs
        pauseMs = (pauseMs * 2).coerceAtMost(LAST_PAUSE_MS)   // or the picture would change its sharpness again and again
    }

    companion object {
        const val LATE_MS = 34L
        const val STRIKES = 5
        const val FIRST_PAUSE_MS = 10_000L
        const val LAST_PAUSE_MS = 160_000L
    }
}

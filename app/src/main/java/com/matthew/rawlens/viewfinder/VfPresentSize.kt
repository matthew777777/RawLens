// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

/** Shade at preview resolution; SurfaceView scales the buffer to its layout. */
internal object VfPresentSize {
    data class Size(val width: Int, val height: Int)

    fun forLayout(width: Int, height: Int, longEdge: Int): Size {
        require(width > 0 && height > 0 && longEdge > 0)
        val edge = maxOf(width, height)
        if (edge <= longEdge) return Size(width, height)
        // Round only the short edge. Preserve aspect/crop while never creating
        // a buffer larger than the view or the selected preview resolution.
        fun scaled(value: Int) = ((value.toLong() * longEdge + edge / 2) / edge).toInt().coerceAtLeast(1)
        return Size(scaled(width), scaled(height))
    }

    /**
     * The surface on which one RAW sample is one pixel: [frameW] x [frameH] turned by [rotation], when it has
     * the shape of the [viewW] x [viewH] layout (within 1 %) and is at most twice as large (the display shrinks it). Null: no such surface, keep [forLayout].
     */
    fun forFrame(viewW: Int, viewH: Int, frameW: Int, frameH: Int, rotation: Int): Size? {
        if (viewW <= 0 || viewH <= 0 || frameW <= 0 || frameH <= 0) return null
        val size = if (rotation % 180 == 0) Size(frameW, frameH) else Size(frameH, frameW)
        val ratio = size.width.toDouble() * viewH / (size.height.toDouble() * viewW)
        return size.takeIf { ratio in 0.99..1.01 && size.width <= viewW * 2 && size.height <= viewH * 2 }
    }

    /**
     * Can [frame] be drawn on [surface] with one sample per pixel? Up to 2 % larger is fine, the edge is cut:
     * lenses whose sizes differ by a few pixels then share a surface.
     */
    fun matches(surface: Size, frame: Size): Boolean =
        frame.width >= surface.width && frame.height >= surface.height &&
            frame.width * 50 <= surface.width * 51 && frame.height * 50 <= surface.height * 51
}

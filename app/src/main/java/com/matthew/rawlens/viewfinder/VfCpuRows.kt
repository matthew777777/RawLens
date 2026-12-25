// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Decides which RAW viewfinder frames carry their rows for the CPU.
 *
 * Asking an Image for its planes makes the driver flush the whole frame out of the CPU cache (25 MB at 12 MP), even
 * when only the GPU reads it. So once a zero-copy route has shown [SETTLED_FRAMES] frames, frames go without; a
 * step that turns out to need the rows calls [ask] and gets them with the next frame.
 */
internal class VfCpuRows {
    /** How the rows of a stream are laid out: the same for every frame of [stream]. */
    data class Layout(val stream: Any, val rowStride: Int, val pixelStride: Int)

    /** Camera thread only. */
    private var layout: Layout? = null
    /** GL worker writes, camera thread reads. */
    @Volatile private var shown = 0

    /** The layout of [stream], from [read] on its first frame. */
    fun layout(stream: Any, read: () -> Pair<Int, Int>): Layout =
        layout?.takeIf { it.stream == stream } ?: read().let { (row, pixel) -> Layout(stream, row, pixel) }.also { layout = it }

    val wanted get() = shown < SETTLED_FRAMES

    /** A frame reached the screen; [usedRows] when its route still reads or checks the rows. */
    fun shown(usedRows: Boolean) { shown = if (usedRows) 0 else minOf(shown + 1, SETTLED_FRAMES) }

    /** The next frames carry rows again. */
    fun ask() { shown = 0 }

    companion object { const val SETTLED_FRAMES = 30 }
}

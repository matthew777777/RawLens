// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

/**
 * Pure seating math for the shared histogram/waveform slot.
 *
 * The scope rotates as a whole view with the device. On a quarter turn its
 * visual height equals its measured width, so the slot needs an extra
 * `(width - height) / 2` lift or the rotated scope dips behind the capture
 * panel. The margin is recomputed idempotently from the base position every
 * time — never accumulated — so repeated rotations cannot drift.
 */
object ScopeSlot {
    /**
     * Size of the scope as the user sees it: the largest that fits the [cellWidth] x [cellHeight] thirds
     * cell it sits in. Always twice as wide as high; a small cell makes it smaller, never another shape.
     */
    fun size(cellWidth: Int, cellHeight: Int): Pair<Int, Int> {
        val height = minOf(cellWidth / 2, cellHeight).coerceAtLeast(0)
        return height * 2 to height
    }

    /**
     * Bottom margin seating the scope above the capture panel.
     *
     * @param quarterTurn true when the device is at 90/270 degrees.
     * @param widthPx heightPx seating sizes from [size].
     * @param basePx panel height + gap above the panel (+ floating-row lift).
     */
    fun bottomMarginPx(
        quarterTurn: Boolean,
        widthPx: Int,
        heightPx: Int,
        basePx: Int,
    ): Int {
        val inset = if (quarterTurn) (widthPx - heightPx) / 2 else 0
        return basePx + inset
    }

    /**
     * Side margin that puts the edge of the scope as drawn (turned on a quarter turn) [edgePx] from
     * the screen edge. Negative when the turned scope is narrower than its unturned bounds.
     */
    fun sideMarginPx(quarterTurn: Boolean, widthPx: Int, heightPx: Int, edgePx: Int): Int =
        if (quarterTurn) edgePx - (widthPx - heightPx) / 2 else edgePx
}

// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import kotlin.math.roundToInt

/**
 * Width fitting for the bottom camera chrome, so it is spaced the same on every screen.
 * [StableUiScale] already pins density and font scale and shrinks the whole UI below a
 * 360 x 640 dp design screen; this covers what that cannot:
 *
 *  - Wide screens (tablets, unfolded foldables): the bottom controls keep a phone-width
 *    column ([MAX_CONTENT_DP]) centred on the screen instead of stretching edge to edge.
 *  - The capture row between 360 and ~392 dp: shutter | LK-R / MFSR resolution chip | mode
 *    dial needed more than half the row, so the chip touched its neighbours. The chip and
 *    the dial shrink just enough to keep [MIN_GAP_DP] gaps.
 *
 * Pure integer math, unit-tested in ChromeFitTest.
 */
internal object ChromeFit {
    /** Side margin of the bottom chrome on phones. */
    const val EDGE_DP = 16
    /** Widest the bottom chrome column grows (a large phone held upright). */
    const val MAX_CONTENT_DP = 480
    /** Smallest gap between shutter, chip and dial. */
    const val MIN_GAP_DP = 8
    /** The chip and dial never shrink below this, so they stay easy to hit. */
    const val MIN_SCALE = 0.72f

    /** Side inset in px: [EDGE_DP], or more on wide screens to centre a [MAX_CONTENT_DP] column. */
    fun sideInsetPx(rootWidthPx: Int, density: Float): Int {
        val edge = (EDGE_DP * density).roundToInt()
        if (rootWidthPx <= 0) return edge
        val maxContent = (MAX_CONTENT_DP * density).roundToInt()
        return maxOf(edge, (rootWidthPx - maxContent) / 2)
    }

    /**
     * Scale for the chip and the dial so the half of the capture row right of the shutter
     * holds them with [MIN_GAP_DP] gaps: 1 when they already fit.
     *
     * @param rowWidthPx inner width of the capture row
     * @param chipPx resolution chip size, 0 when the chip is hidden
     */
    fun captureRowScale(rowWidthPx: Int, shutterPx: Int, chipPx: Int, dialPx: Int, density: Float): Float {
        if (rowWidthPx <= 0 || dialPx <= 0) return 1f
        val half = (rowWidthPx - shutterPx) / 2f
        val gaps = (if (chipPx > 0) 2 else 1) * MIN_GAP_DP * density
        val needed = chipPx + dialPx + gaps
        if (needed <= half) return 1f
        return ((half - gaps) / (chipPx + dialPx)).coerceIn(MIN_SCALE, 1f)
    }
}

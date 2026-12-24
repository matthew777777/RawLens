// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.*
import org.junit.Test

class ChromeFitTest {
    private val d = 3f

    @Test fun phoneKeepsSixteenDpEdge() {
        assertEquals(48, ChromeFit.sideInsetPx((392 * d).toInt(), d))
        assertEquals(48, ChromeFit.sideInsetPx((512 * d).toInt(), d))
    }

    @Test fun tabletCentresPhoneWidthColumn() {
        val root = (800 * d).toInt()
        val inset = ChromeFit.sideInsetPx(root, d)
        assertEquals((480 * d).toInt(), root - 2 * inset)
    }

    /** Row widths after the 16 dp edges, with the w360dp sizes: shutter 80, chip 48, compact dial 76. */
    private fun scale(screenDp: Int, chip: Boolean = true) = ChromeFit.captureRowScale(
        rowWidthPx = ((screenDp - 32) * d).toInt(),
        shutterPx = (80 * d).toInt(),
        chipPx = if (chip) (48 * d).toInt() else 0,
        dialPx = ((if (chip) 76 else 90) * d).toInt(),
        density = d,
    )

    @Test fun wideRowNeedsNoShrink() {
        assertEquals(1f, scale(412), 0f)
        assertEquals(1f, scale(360, chip = false), 0f)
    }

    @Test fun narrowRowKeepsMinimumGaps() {
        for (screenDp in listOf(360, 372, 384, 391)) {
            val s = scale(screenDp)
            assertTrue("$screenDp dp should shrink", s < 1f)
            val half = ((screenDp - 32) - 80) / 2f
            val used = (48 + 76) * s + 2 * ChromeFit.MIN_GAP_DP
            assertTrue("$screenDp dp: $used > $half", used <= half + 0.01f)
        }
    }

    @Test fun neverShrinksBelowFloor() {
        assertEquals(ChromeFit.MIN_SCALE, scale(250), 0f)
    }
}

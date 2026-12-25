// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LookPanelSwipeTest {
    @Test fun onlyAQuickVerticalFlickInTheRightDirectionCounts() {
        assertTrue(LookPanelSwipe.matches(5f, -50f, 40f, 120, up = true))
        assertTrue(LookPanelSwipe.matches(5f, 50f, 40f, 120, up = false))
        assertFalse(LookPanelSwipe.matches(0f, 50f, 40f, 120, up = true))
        assertFalse(LookPanelSwipe.matches(0f, -39f, 40f, 120, up = true))
        assertFalse(LookPanelSwipe.matches(40f, -50f, 40f, 120, up = true)) // lens strip scroll
        assertFalse(LookPanelSwipe.matches(0f, -50f, 40f, 900, up = true))
        assertTrue(LookPanelSwipe.matches(30f, -50f, 40f, 600, up = true)) // unhurried thumb arc
    }

    /** "Up" must agree with the panel swipes, which are read in the orientation the user is holding. */
    @Test fun dragUpIsUpHoweverThePhoneIsHeld() {
        for (degrees in listOf(0, 90, 180, 270)) for ((dx, dy) in listOf(0f to -100f, 0f to 100f, 100f to 0f, -100f to 0f)) {
            val expected = when (PreviewPanelSwipe.classify(dx, dy, 48f, degrees)) {
                PreviewPanelSwipe.Action.QUICK_CONTROLS -> 100f
                PreviewPanelSwipe.Action.SETTINGS -> -100f
                null -> 0f
            }
            assertEquals("$degrees $dx,$dy", expected, ToneDrag.up(dx, dy, degrees), 0f)
        }
    }

    @Test fun dragIsRelativeSteppedAndBounded() {
        assertEquals(.5f, ToneDrag.value(0f, 100f, 200f), 1e-6f)
        assertEquals(-.2f, ToneDrag.value(.3f, -100f, 200f), 1e-6f)
        assertEquals(1f, ToneDrag.value(.9f, 500f, 200f), 0f)
        assertEquals(-1f, ToneDrag.value(0f, -500f, 200f), 0f)
    }
}

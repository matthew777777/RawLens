// SPDX-License-Identifier: GPL-3.0-or-later
package com.matthew.rawlens

import com.matthew.rawlens.VideoHudModel as Hud
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VideoHudModelTest {
    @Test fun anglesMatchTheirExposureTimes() {
        assertEquals(20_000_000L, Hud.angleToNanos(172.8f, 24))
        assertEquals(16_666_667L, Hud.angleToNanos(180f, 30))
        for (fps in listOf(24, 30, 60)) for (angle in Hud.SHUTTER_ANGLES)
            assertTrue(Hud.sameAngle(Hud.nanosToAngle(Hud.angleToNanos(angle, fps), fps), angle))
        // Longer than a frame cannot happen on film.
        assertEquals(360f, Hud.nanosToAngle(100_000_000L, 30), 0f)
    }

    @Test fun neighbouringAnglesStayApart() = assertTrue(!Hud.sameAngle(172.8f, 180f) && !Hud.sameAngle(180f, 172.8f))

    @Test fun angleLabels() {
        assertEquals("180\u00b0", Hud.angleLabel(179.99f))
        assertEquals("172.8\u00b0", Hud.angleLabel(172.8f))
        assertEquals("3.6\u00b0", Hud.angleLabel(3.6f))
    }

    @Test fun timecodeCountsFramesAtTheRecordRate() {
        assertEquals("00:00:00:00", Hud.timecode(0, 24))
        assertEquals("00:00:00:12", Hud.timecode(500, 24))
        assertEquals("01:01:01:00", Hud.timecode(3_661_000, 30))
    }

    @Test fun mediaTime() {
        assertEquals(133L, Hud.minutesLeft(100_000_000_000L, 100_000_000L))
        assertNull(Hud.minutesLeft(100L, 0))
        assertNull(Hud.minutesLeft(null, 100))
        assertEquals("2h13", Hud.mediaLabel(133, 1))
        assertEquals("42 min", Hud.mediaLabel(42, 1))
        assertEquals("118 GB", Hud.mediaLabel(null, 118_400_000_000L))
        assertEquals("\u2014", Hud.mediaLabel(null, null))
    }

    @Test fun meterScale() {
        assertEquals(0f, Hud.meterFraction(-60f), 0f)
        assertEquals(0.75f, Hud.meterFraction(-12f), 1e-6f)
        assertEquals(1f, Hud.meterFraction(6f), 0f)
    }

    @Test fun rulerAndScopeSitOnThePhonesBottomEdge() {
        assertEquals(Hud.Insets(60, 0, 0, 0), Hud.insets(90, 60))
        assertEquals(Hud.Insets(0, 0, 60, 0), Hud.insets(270, 60))
        assertEquals(Hud.Insets(0, 0, 0, 0), Hud.insets(0, 60))
        assertEquals(Hud.Insets(0, 60, 0, 0), Hud.insets(180, 60))
        assertEquals(0 to 130, Hud.scopeReserve(270, 130))
        assertEquals(130 to 0, Hud.scopeReserve(90, 130))
    }
}

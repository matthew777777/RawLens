// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later

package com.matthew.rawlens

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TopInfoCellsTest {
    @Test fun everyBadgeGivesTheFormatOnly() {
        fun of(badge: String) = TopInfoCells.of(badge, "")
        assertEquals(TopInfoCells("JPEG", null), of("JPEG · DCG14"))
        assertEquals("JPEG+DNG", of("JPEG + DNG").format)
        assertEquals("JXL", of("DCG14 16:9 • AUTO AE • JXL").format)
        assertEquals("DNG", of("DNG · 200 → 50 MP").format)
        assertEquals("JXL+DNG", of("9.4 MP • RAW10 • JXL + DNG").format)
        assertEquals("RAW", of("2× · 200 MP").format)
    }

    @Test fun oneGoldCellCountsTheRest() {
        fun feature(tags: String) = TopInfoCells.of("JPEG", tags).feature
        assertEquals("HDR+", feature("HDR+"))
        assertEquals("LK-R +1", feature("LK-R · ETTR"))
        assertEquals("HDR+", feature("HDR+ · 3S"))
        assertEquals(null, feature("10S"))
        assertEquals(null, feature(""))
    }

    @Test fun longCaptionsShareTheRoom() {
        assertEquals(listOf(38f, 38f), TopInfoCells.widths(listOf(20f, 30f), 38f, 5f, 120f))
        val tight = TopInfoCells.widths(listOf(55f, 30f, 40f), 38f, 5f, 110f)
        assertEquals(110f, tight.sum(), 0.01f)
        assertTrue(tight[0] > tight[1])
    }
}
